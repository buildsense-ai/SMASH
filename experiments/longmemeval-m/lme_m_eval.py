"""LongMemEval-M (~500 sessions, ~1.5M tokens) 100% Unified Zero-Embedding $0-Write SMASH Evaluator.

Implements 3 paired zero-embedding, $0-write-time-LLM arms:
  Arm 0 (`flat_m0_fts5_16k`): Single-shot C-native SQLite FTS5 over all ~500 sessions + +-1 same-session
      neighbor packing up to 16,384 B, single-pass reader.
  Arm 1 (`smash_pull`): Scale-Branchless Unified SMASH Pull (byte-driven L1 <= 96,000 B inline vs
      compact SPINE FRAME + top-6 QUESTION FRAME, plus 4 in-loop tools up to 6 rounds with
      No-Step-0-Final: `search_m0`, `read_turns`, `scan_timeline`, `date_diff`).
  Arm 2 (`smash_pull_watchdog`): Off-loop Silence-by-Default Watchdog strictly over pinned M0 turns +
      question/question_date (<= 400 B 100%-verbatim-quote-verified delta card, silent on clear
      single-session hits; fires ONLY on multi-session enumeration gaps, multi-date knowledge-update
      chains, or false-premise abstention traps).

CLI usage ($0 dry mode by default; pass `--live` for Magpie API calls):
  python3 -I experiments/longmemeval-m/lme_m_eval.py extract
  python3 -I experiments/longmemeval-m/lme_m_eval.py stage1-dev --live
  python3 -I experiments/longmemeval-m/lme_m_eval.py stage2-holdout --live
  python3 -I experiments/longmemeval-m/lme_m_eval.py report
"""
from __future__ import annotations

import argparse
import bisect
import calendar
import collections
import concurrent.futures
import datetime as dt
import json
import math
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Callable

try:
    from . import lme_m_core as C
except ImportError:  # pragma: no cover - direct CLI invocation
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import importlib

    C = importlib.import_module("experiments.longmemeval-m.lme_m_core")  # type: ignore[assignment]

# --------------------------------------------------------------------------- Unified Budgets & Constants
VERSION = "smash-lme-m-v1"
FLAT_BUDGET_BYTES = 16_384
PAGE_TURNS = 24_000
CHUNK_OVER = 48_000
CHUNK_SIZE = 24_000
L1_INLINE_BUDGET = 96_000
SCAN_BUDGET = 32_000

SEARCH_M0_TOP = 16
FRAME_K = 6
FRAME_SNIP = 320
PREVIEW_BYTES = 260
SPINE_FRAME_TOP = 25
MAX_TOOL_ROUNDS = 6

DELTA_CARD_MAX_BYTES = 396  # Strictly <= 400 B contract
ABSTAIN_PREFIX = "I do not have information about"

TOOLS = frozenset({"search_m0", "read_turns", "scan_timeline", "date_diff"})
ACTIONS = TOOLS | {"final"}

UNIT_SPLIT_RE = re.compile(r"(\d)([A-Za-z]{1,6})\b")
YOU_ASST_RE = re.compile(
    r"\b(?:did|have|could|can|would|should)\s+you\b|\byou\s+(?:recommend|suggest|provid|mention|shar|"
    r"gav|list|explain|creat|wrote|design|propos|outlin|help)\b|"
    r"\b(?:our|my|the)\s+(?:previous|earlier)\s+(?:chat|conversation|discussion)\b|"
    r"\bprevious\s+chat\b|\bearlier\s+conversation\b|\bremind\s+me\b",
    re.I,
)
_STOP = frozenset(
    "the a an and or of to in on for with my i me you your was were is are did do does what when where which who "
    "how why that this it at by from as be been have has had about any there their they we our can could should "
    "would will into than then also just more most some such only over after before during between im ive id".split()
)
_TECH_2CHAR = frozenset(
    {"ms", "ui", "ci", "cd", "db", "rl", "qa", "go", "js", "py", "ts", "io", "os", "ip", "id", "3d", "5k", "uk", "us", "tv"}
)
_GENERIC_Q_WORDS = frozenset(
    {
        "say", "said", "mention", "mentioned", "first", "start", "starting", "started", "entire",
        "long", "much", "many", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "times", "time", "days", "weeks", "months", "years", "hours", "ago", "last", "past",
        "project", "projects", "using", "used", "use", "describe", "described", "confirm", "confirmed",
        "share", "shared", "provide", "provided", "tell", "give", "given", "specific", "specifically",
        "exact", "exactly", "initial", "initially", "current", "currently", "latest", "recent", "recently",
        "across", "total", "different", "distinct", "session", "sessions", "chat", "chats",
        "conversation", "conversations", "message", "messages", "made", "make", "making",
        "work", "working", "worked", "chose", "choose", "choosing", "chosen", "select", "selected",
        "decide", "decided", "decision", "plan", "planned", "planning", "include", "included",
        "including", "includes", "contain", "contains", "detail", "details", "detailed", "information",
        "recommend", "recommendations", "suggest", "suggestions", "advice", "tips", "help", "remind",
        "happened", "took", "place", "earlier", "previous", "check", "checking", "trying", "looking",
        "name", "called", "number", "amount", "count", "item", "items", "thing", "things", "one", "ones",
        "bought", "buy", "got", "get", "went", "visit", "visited", "attended", "attend", "completed",
        "brand", "color", "model", "type", "kind", "size", "price", "cost", "city", "country", "title",
        "hobby", "pet", "job", "tool", "language", "framework", "library", "store", "company", "school",
        "degree", "major", "place", "location", "event", "date", "month", "year", "day", "week",
        "new", "old", "take", "took", "spend", "spent", "previous", "before", "after", "many",
    }
)

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_MON_SHORT = {m[:3]: i for m, i in _MONTHS.items()}
_MON_RE = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_D1 = re.compile(_MON_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?")
_D2 = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON_RE + r"\b\.?(?:,?\s+(\d{4}))?")
_D3 = re.compile(r"\b(20\d\d|19\d\d)-(\d{2})-(\d{2})\b")

# --------------------------------------------------------------------------- System Prompts
FLAT_ANSWER_SYSTEM = (
    "You are an AI assistant with memory of past conversations with the user. "
    "Use ONLY the provided timestamped conversation excerpts to answer. "
    "Pay careful attention to the exact session dates and times to resolve temporal references. "
    "Answer concisely and directly. "
    "If the excerpts do not contain enough information to answer, say that you don't have that information "
    "rather than guessing."
)

SYSTEM_SMASH_PULL = """You answer a user's question about their own long history of chats with an assistant.
You are given a MAP of the history, not the complete evidence: either the full SESSION SPINE (when compact enough)
or a SPINE FRAME (date range across all sessions + top-25 query/date-matched session spine lines) plus the
QUESTION FRAME (top-6 FTS5 turns matching the question's words). The verbatim chat log (M0) is the evidence.

Reply with ONE JSON object per step. You MUST call at least one verification tool before emitting "final"
(action="final" is disallowed at step 0). You have at most 6 tool steps, then you must answer:
- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "all" (includes Assistant),
   "batch": null | <int>, "batch_range": null | [b_lo, b_hi],
   "date_from": null | "YYYY-MM-DD", "date_to": null | "YYYY-MM-DD"}
   -> top 16 matching turns with previews centered on the match and matched_in: user | asst_only.
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>",
   "include_session": false | true}
   -> whole verbatim turns (User + Assistant), up to 24,000 bytes per page; pass returned cursor for next page.
   Set include_session=true when you need all surrounding turns from the same session(s).
- {"action": "scan_timeline", "start_batch": null | <int>, "end_batch": null | <int>,
   "query": null | "<keywords>"}
   -> chronological user-turn & session-headline scan across batches (<= 32,000 B).
- {"action": "date_diff", "date_a": "YYYY-MM-DD", "date_b": "YYYY-MM-DD"}
   -> exact calendar interval in days, weeks, and calendar months+days.

Answer format:
{"action": "final", "mode": "direct" | "chronological_update" | "abstain",
 "supporting_turns": [<int>, ...], "response": "<concise direct answer>"}

Rules:
1. Verify in M0 with search_m0 / read_turns / scan_timeline before answering. Check BOTH User and Assistant turns
   when asked about assistant advice/recipes/guides/previous recommendations or user preferences.
2. Knowledge updates ("current", "latest", "now", or values that changed over time): search across the ENTIRE
   timeline (do not stop at the first match—check later sessions too) and give the latest updated value clearly.
3. Multi-session counts, totals, lists, or comparisons: locate EVERY matching session across the timeline via
   search_m0 / scan_timeline, read_turns on every distinct candidate, and sum/list carefully without double-counting.
4. Temporal reasoning: anchor relative phrases ("last week", "two weeks ago", "yesterday") to each turn's
   session_date and Current date; run date_diff(date_a, date_b) for interval questions.
5. Personalized preferences: recall the user's specific stated preferences, constraints, gear, or habits and
   tailor the answer to them.
6. Abstention / false-premise traps: if the asked entity, event, person, count, or attribute is NOT actually
   established in the chats—even if a similar or adjacent item IS mentioned (e.g., cat vs hamster, Korean vs
   Italian restaurant, fixing a fence vs buying cows)—do NOT substitute or guess. Use mode "abstain" and state
   clearly that the provided conversations do not contain that information."""

FORCE_FINAL = (
    'Tool budget reached. Return ONLY one JSON object with "action": "final", "mode", '
    '"supporting_turns", and "response".'
)

SYSTEM_PREMISE_WATCHDOG = """You are a Silence-by-Default Post-Pull Premise Watchdog auditing a draft answer over verbatim M0 chat turns.
Your default decision is KEEP (silent, 0 edits). Emit ABSTAIN ONLY when you prove with HIGH CONFIDENCE from the
verbatim M0 turns (User + Assistant) that the specific entity, event, action, person, or attribute asked by the
question was NEVER established in the conversation (e.g., a false-premise trap where only an adjacent entity exists,
such as asking about a hamster when only a cat was mentioned, asking about Italian restaurants when only Korean was
mentioned, or asking which of two tasks came first when only one task was ever discussed).

Rules:
- If ANY M0 turn (User, or Assistant when asking about assistant advice/preferences) explicitly provides or confirms
  the asked entity/fact/count/preference, you MUST return KEEP.
- If the question is a personalized preference / recommendation request ("can you recommend", "suggest") and the
  user's relevant interest/context IS in the chat, return KEEP.
- Whenever there is genuine ambiguity, return KEEP.

Reply with ONE JSON object:
- {"verdict": "KEEP", "confidence": "high" | "medium", "reason": "<brief proof>"}
- {"verdict": "ABSTAIN", "confidence": "high", "reason": "<brief proof>",
   "response": "I do not have information about <asked detail> in the provided conversations."}"""

SYSTEM_OMISSION_WATCHDOG = """You are a Silence-by-Default Post-Pull Omission Watchdog checking unread M0 turns that Main never read.
Your default decision is SILENT. Emit EMIT_DELTA ONLY when ALL hold with HIGH CONFIDENCE:
1. An unread M0 turn contains a genuine, verbatim factual update (superseding later value/date) OR a distinct
   additional qualifying item/session needed to answer the exact question (e.g., an unread session in a
   multi-session count/list, or a strictly later knowledge update).
2. That fact is genuinely MISSING from or stale in Main's DRAFT ANSWER.
3. The `verbatim_quote` MUST be copied character-for-character (exact substring, <= 160 chars) from the unread turn!

Reply with ONE JSON object:
- {"verdict": "SILENT", "confidence": "high", "reason": "<brief reason>"}
- {"verdict": "EMIT_DELTA", "confidence": "high", "turn_idx": <int>,
   "verbatim_quote": "<EXACT substring from the unread turn, <=160 chars>",
   "delta_summary": "<concise <=140 char factual update/item to incorporate>"}"""

SYSTEM_DELTA_REVISER = """You perform a minimal 1-step factual revision of a DRAFT ANSWER using a verified <= 400 B
Watchdog Quote-Pinned Delta Card from an unread M0 turn.
- If the question asks for a current/updated value and the delta card is from a strictly later session, update
  the answer to reflect the latest value clearly.
- If the question asks for a multi-session count, total, or list and the delta card adds a missed qualifying item,
  recalculate/update the count or list accurately.
Keep the answer concise and direct.
Reply with ONE JSON object: {"mode": "direct" | "chronological_update", "response": "<revised answer>"}."""


# --------------------------------------------------------------------------- Tokenization, Dates & Text Helpers
def _norm_u(s: str) -> str:
    """Normalize digit+unit tokens (`300ms` -> `300ms 300 ms`) and split punctuation-joined tokens for FTS5."""
    s_clean = str(s or "")
    ex = [f"{m.group(1)} {m.group(2)}" for m in UNIT_SPLIT_RE.finditer(s_clean)]
    return (s_clean + " " + " ".join(ex)) if ex else s_clean


def _tiered_toks(query: str, max_terms: int = 20) -> list[str]:
    raw = [w for w in re.findall(r"[a-z0-9]+", _norm_u(query).lower()) if len(w) >= 2]
    ns = list(
        dict.fromkeys(
            w
            for w in raw
            if (len(w) >= 3 or w.isdigit() or w in _TECH_2CHAR) and w not in (_STOP | {"per"})
        )
    )
    chosen = ns[:max_terms] if ns else list(dict.fromkeys(raw))[:max_terms]
    return [w.replace('"', "") for w in chosen]


def _hit(word: str, term: str) -> bool:
    return word == term or (len(term) >= 5 and len(word) >= 5 and word[:5] == term[:5])


def _mk_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def event_dates(text: str, session_iso: str) -> list[tuple[str, str]]:
    try:
        s = dt.date.fromisoformat(session_iso[:10])
    except ValueError:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(mon: str, day: str, year: str | None, raw: str) -> None:
        m, d = _MON_SHORT[mon[:3].lower()], int(day)
        if year:
            x = _mk_date(int(year), m, d)
        else:
            xs = [v for v in (_mk_date(s.year + k, m, d) for k in (-1, 0, 1)) if v]
            x = min(xs, key=lambda v: abs((v - s).days)) if xs else None
        if x and x.isoformat() not in seen:
            seen.add(x.isoformat())
            out.append((x.isoformat(), raw.strip()))

    for mt in _D1.finditer(text):
        add(mt.group(1), mt.group(2), mt.group(3), mt.group(0))
    for mt in _D2.finditer(text):
        add(mt.group(2), mt.group(1), mt.group(3), mt.group(0))
    for mt in _D3.finditer(text):
        x = _mk_date(int(mt.group(1)), int(mt.group(2)), int(mt.group(3)))
        if x and x.isoformat() not in seen:
            seen.add(x.isoformat())
            out.append((x.isoformat(), mt.group(0)))
    return out[:6]


def match_anchors(text: str, terms: list[str], dates: bool = True) -> list[tuple[int, int, object]]:
    an: list[tuple[int, int, object]] = []
    if terms:
        for m in re.finditer(r"[A-Za-z0-9]+", text):
            w = m.group(0).lower()
            for k, t in enumerate(terms):
                if _hit(w, t):
                    an.append((m.start(), m.end(), k))
                    break
    if dates:
        for rx in (_D1, _D2, _D3):
            an += [(m.start(), m.end(), "D") for m in rx.finditer(text)]
    return sorted(an, key=lambda a: a[0])


def center_clip(text: str, query: str, n_bytes: int, dates: bool = True) -> str:
    if n_bytes <= 0:
        return ""
    if C.nb(text) <= n_bytes:
        return text
    an = match_anchors(text, _tiered_toks(query, max_terms=24), dates)
    if not an:
        return C.clip_utf8(text, n_bytes)
    starts = [a[0] for a in an]
    best = None
    for s0, _, _ in an:
        lo = max(0, s0 - n_bytes // 3)
        hi = lo + n_bytes
        i, j = bisect.bisect_left(starts, lo), bisect.bisect_right(starts, hi)
        ks = {a[2] for a in an[i:j] if a[1] <= hi}
        sc = len([k for k in ks if k != "D"]) + (0.5 if "D" in ks else 0.0)
        if best is None or sc > best[0]:
            best = (sc, lo)
    lo = best[1]
    if lo > 0:
        sp = text.find(" ", lo)
        lo = sp + 1 if 0 <= sp < lo + 24 else lo
    body = text[lo:]
    pre = "..." if lo > 0 else ""
    return pre + C.clip_utf8(body, max(1, n_bytes - C.nb(pre)))


def date_diff(date_a: str, date_b: str) -> str:
    try:
        a = dt.date.fromisoformat(str(date_a).strip()[:10])
        b = dt.date.fromisoformat(str(date_b).strip()[:10])
    except ValueError:
        return "date_diff error: give both dates as YYYY-MM-DD."
    lo, hi = sorted((a, b))
    days = (hi - lo).days
    months = (hi.year - lo.year) * 12 + hi.month - lo.month
    if hi.day < lo.day:
        months -= 1
    ay = lo.year + (lo.month - 1 + months) // 12
    am = (lo.month - 1 + months) % 12 + 1
    anchor = dt.date(ay, am, min(lo.day, calendar.monthrange(ay, am)[1]))
    rem = (hi - anchor).days
    sign = "" if b >= a else " (date_b is before date_a)"
    return (
        f"{a.isoformat()} ({a:%A}) -> {b.isoformat()} ({b:%A}){sign}: "
        f"{days} days = {days // 7} weeks {days % 7} days; calendar: {months} months {rem} days"
    )


def _parse_batch_num(x) -> int | None:
    if x in (None, "", 0, False):
        return None
    m = re.fullmatch(r"\s*[Bb]?(\d+)\s*", str(x))
    return int(m.group(1)) if m else None


def _parse_batch_range(br) -> tuple[int, int] | None:
    if isinstance(br, (list, tuple)) and len(br) == 2:
        a, b = _parse_batch_num(br[0]), _parse_batch_num(br[1])
        if a is not None and b is not None:
            return (min(a, b), max(a, b))
    return None


def _clean_date(d) -> str | None:
    if not d:
        return None
    m = re.match(r"^\s*(\d{4}-\d{2}-\d{2})", str(d))
    return m.group(1) if m else None


# --------------------------------------------------------------------------- Lossless $0-Write LongMemEval Runtime
class LongMemEvalRuntime:
    """Zero-embedding, $0-write-time-LLM Scale-Branchless Runtime for LongMemEval (S or M).

    All adaptation is strictly driven by rendered byte budgets (`bytes(L1) <= 96,000 B`), never
    by session-count or benchmark-scale conditionals.
    """

    def __init__(self, item: dict):
        self.qid = str(item["question_id"])
        self.question_type = str(item["question_type"])
        self.question = str(item["question"])
        self.raw_question_date = str(item["question_date"])
        self.qdate = C.parse_lme_date(self.raw_question_date)
        self.qdate_str = self.qdate.strftime("%Y-%m-%d %H:%M")
        self.qdate_iso = self.qdate.strftime("%Y-%m-%d")
        self.answer_session_ids = list(item.get("answer_session_ids") or [])

        dates = item["haystack_dates"]
        sessions = item["haystack_sessions"]
        sids = item.get("haystack_session_ids") or [f"s{i}" for i in range(len(sessions))]
        rows = [
            (i, C.parse_lme_date(d), sid, sess)
            for i, (d, sid, sess) in enumerate(zip(dates, sids, sessions, strict=True))
        ]
        rows.sort(key=lambda r: (r[1], r[0]))

        self.turns: list[dict] = []
        self.batches: list[dict] = []
        self.turns_by_batch: dict[int, list[int]] = {}
        t_idx = 0

        for b_idx, (_, sdt, sid, sess) in enumerate(rows):
            b_num = b_idx + 1
            date_time = sdt.strftime("%Y-%m-%d %H:%M")
            iso_date = sdt.strftime("%Y-%m-%d")
            b_tis: list[int] = []
            user_snippets: list[str] = []
            full_sess_text_parts: list[str] = []

            i = 0
            while i < len(sess):
                m = sess[i]
                role = m.get("role", "user")
                if role == "user" and i + 1 < len(sess) and sess[i + 1].get("role") == "assistant":
                    u_txt = (m.get("content") or "").strip()
                    a_txt = (sess[i + 1].get("content") or "").strip()
                    i += 2
                else:
                    c_txt = (m.get("content") or "").strip()
                    u_txt = c_txt if role == "user" else ""
                    a_txt = c_txt if role != "user" else ""
                    i += 1

                if u_txt:
                    user_snippets.append(" ".join(u_txt.split()))
                    full_sess_text_parts.append(u_txt)
                if a_txt:
                    full_sess_text_parts.append(a_txt)

                self.turns.append(
                    {
                        "turn_idx": t_idx,
                        "batch_num": b_num,
                        "session_id": sid,
                        "date_time": date_time,
                        "iso_date": iso_date,
                        "ts": sdt.timestamp(),
                        "user_text": u_txt,
                        "asst_text": a_txt,
                    }
                )
                b_tis.append(t_idx)
                t_idx += 1

            headline_raw = " | ".join(user_snippets) if user_snippets else "(assistant-only session)"
            headline = C.clip_utf8(headline_raw, 280)
            self.turns_by_batch[b_num] = b_tis
            self.batches.append(
                {
                    "batch_num": b_num,
                    "session_id": sid,
                    "date_time": date_time,
                    "iso_date": iso_date,
                    "ts": sdt.timestamp(),
                    "turn_indices": b_tis,
                    "headline": headline,
                    "user_blob": " ".join(user_snippets),
                }
            )

        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self._chunks: dict[int, list[str]] = {}
        self._m0_df: dict[tuple[str, str], int] = {}

        self.db.execute(
            "CREATE VIRTUAL TABLE m0 USING fts5("
            "ti UNINDEXED, b_num UNINDEXED, iso_date UNINDEXED, user, asst, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO m0 (ti, b_num, iso_date, user, asst) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    t["turn_idx"],
                    t["batch_num"],
                    t["iso_date"],
                    _norm_u(t["user_text"]),
                    _norm_u(t["asst_text"]),
                )
                for t in self.turns
            ],
        )

        self.db.execute(
            "CREATE VIRTUAL TABLE sess_fts USING fts5("
            "b_num UNINDEXED, iso_date UNINDEXED, headline, user_blob, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO sess_fts (b_num, iso_date, headline, user_blob) VALUES (?, ?, ?, ?)",
            [
                (b["batch_num"], b["iso_date"], _norm_u(b["headline"]), _norm_u(b["user_blob"]))
                for b in self.batches
            ],
        )

        # $0 Deterministic L1 Session Spine (byte-driven inline <= 96,000 B vs SPINE FRAME)
        self.l1_spine = self.render_l1_spine()
        self.l1_bytes = C.nb(self.l1_spine)
        self.l1_inline = self.l1_bytes <= L1_INLINE_BUDGET

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> LongMemEvalRuntime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _fmt_session_line(self, b: dict) -> str:
        tis = b["turn_indices"]
        t_span = f"T{tis[0]}..T{tis[-1]}" if len(tis) > 1 else (f"T{tis[0]}" if tis else "T?")
        return f"B{b['batch_num']} [{b['iso_date']} | {t_span} | {len(tis)}t]: {b['headline']}"

    def render_l1_spine(self) -> str:
        lines = [self._fmt_session_line(b) for b in self.batches]
        hdr = f"=== L1 SESSION SPINE (all {len(lines)} sessions in chronological order) ==="
        return hdr + "\n" + "\n".join(lines)

    def timeline_header(self) -> str:
        if not self.batches:
            return f"Current date: {self.qdate_str} | 0 sessions"
        d0, d1 = self.batches[0]["iso_date"], self.batches[-1]["iso_date"]
        return (
            f"Current date: {self.qdate_str} | Timeline: {len(self.batches)} chronological sessions "
            f"(B1..B{len(self.batches)}, {d0} .. {d1}), {len(self.turns)} turns"
        )

    def _date_boost_by_batch(self, question: str) -> dict[int, float]:
        """$0 deterministic date-window affinity score per batch matching month/year/relative expressions."""
        q_low = question.lower()
        q_months = {_MONTHS[w] for w in re.findall(r"[a-z]+", q_low) if w in _MONTHS}
        q_years = set(re.findall(r"\b20\d{2}\b", q_low))

        window: tuple[float, float] | None = None
        m = re.search(
            r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|days|week|weeks|month|months)\s+ago",
            q_low,
        )
        if m:
            num_map = {
                "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            }
            num = num_map.get(m.group(1)) or int(m.group(1))
            mult = 1 if "day" in m.group(2) else (7 if "week" in m.group(2) else 30)
            center = self.qdate.timestamp() - num * mult * 86400
            window = (center, num * mult * 86400 * 0.75 + 4 * 86400)
        elif "last week" in q_low or "past week" in q_low:
            window = (self.qdate.timestamp() - 7 * 86400, 7 * 86400)
        elif "two weeks" in q_low or "2 weeks" in q_low:
            window = (self.qdate.timestamp() - 7 * 86400, 11 * 86400)
        elif "last month" in q_low or "past month" in q_low:
            window = (self.qdate.timestamp() - 28 * 86400, 21 * 86400)
        elif "yesterday" in q_low:
            window = (self.qdate.timestamp() - 86400, 3 * 86400)

        boosts: dict[int, float] = {}
        for b in self.batches:
            sc = 0.0
            bdt = dt.date.fromisoformat(b["iso_date"])
            mh = bdt.month in q_months if q_months else False
            yh = str(bdt.year) in q_years if q_years else False
            if mh and yh:
                sc += 1.5
            elif mh:
                sc += 1.0
            elif yh:
                sc += 0.4
            if window is not None:
                center, rad = window
                dist = abs(b["ts"] - center)
                if dist <= rad:
                    sc += max(0.2, 1.5 * (1.0 - dist / max(1.0, rad)))
            if sc > 0:
                boosts[b["batch_num"]] = sc
        return boosts

    def m0_term_df(self, term: str, scope: str = "user") -> int:
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        clean = term.replace('"', "").strip()
        if not clean:
            return 0
        key = (scope_eff, clean)
        with self.lock:
            if key not in self._m0_df:
                expr = f'user : "{clean}"' if scope_eff == "user" else f'"{clean}"'
                try:
                    self._m0_df[key] = int(
                        self.db.execute("SELECT count(*) FROM m0 WHERE m0 MATCH ?", (expr,)).fetchone()[0]
                    )
                except sqlite3.OperationalError:
                    self._m0_df[key] = 0
            return self._m0_df[key]

    def rank_m0(
        self,
        query: str,
        scope: str = "user",
        batch: int | None = None,
        batch_range: tuple[int, int] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 48,
        use_date_boost: bool = False,
    ) -> list[int]:
        """C-native SQLite FTS5 M0 ranking: user-weighted BM25 + per-term FTS5 IDF RRF + prefix fallback."""
        toks = _tiered_toks(query, max_terms=24)
        if not toks:
            return []
        scope_eff = "all" if str(scope).lower() == "all" else "user"

        filter_clauses: list[str] = []
        filter_params: list = []
        if batch is not None:
            filter_clauses.append("CAST(b_num AS INT) = ?")
            filter_params.append(batch)
        elif batch_range is not None:
            filter_clauses.append("CAST(b_num AS INT) BETWEEN ? AND ?")
            filter_params.extend([batch_range[0], batch_range[1]])
        if date_from:
            filter_clauses.append("iso_date >= ?")
            filter_params.append(date_from)
        if date_to:
            filter_clauses.append("iso_date <= ?")
            filter_params.append(date_to)
        filter_sql = (" AND " + " AND ".join(filter_clauses)) if filter_clauses else ""

        or_expr = " OR ".join(f'"{t}"' for t in toks)
        bm25_expr = f"user : ({or_expr})" if scope_eff == "user" else or_expr
        pool = max(48, int(limit))
        bm25_sql = (
            f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql} "
            f"ORDER BY bm25(m0, 0.0, 0.0, 0.0, 2.0, 1.0) LIMIT {pool}"
        )

        N = max(1, len(self.turns))
        idf_score: dict[int, float] = collections.defaultdict(float)
        with self.lock:
            bm25_hits = [
                int(r[0]) for r in self.db.execute(bm25_sql, tuple([bm25_expr] + filter_params)).fetchall()
            ]
            term_sql = f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql}"
            for t in toks:
                t_expr = f'user : "{t}"' if scope_eff == "user" else f'"{t}"'
                rows = [int(r[0]) for r in self.db.execute(term_sql, tuple([t_expr] + filter_params)).fetchall()]
                if not rows and len(t) >= 5:
                    # OR/prefix stem fallback when exact Porter stem doesn't hit
                    p_expr = f'user : {t}*' if scope_eff == "user" else f"{t}*"
                    try:
                        rows = [int(r[0]) for r in self.db.execute(term_sql, tuple([p_expr] + filter_params)).fetchall()]
                    except sqlite3.OperationalError:
                        rows = []
                df_key = (scope_eff, t)
                if df_key not in self._m0_df:
                    if not filter_params:
                        self._m0_df[df_key] = len(rows)
                    else:
                        self._m0_df[df_key] = int(
                            self.db.execute("SELECT count(*) FROM m0 WHERE m0 MATCH ?", (t_expr,)).fetchone()[0]
                        )
                df = max(1, self._m0_df[df_key])
                if not rows:
                    continue
                w = math.log((N + 1.0) / (df + 0.5))
                if scope_eff == "all":
                    u_rows = {
                        int(r[0])
                        for r in self.db.execute(term_sql, tuple([f'user : "{t}"'] + filter_params)).fetchall()
                    }
                    for ti in rows:
                        idf_score[ti] += w * (1.5 if ti in u_rows else 1.0)
                else:
                    for ti in rows:
                        idf_score[ti] += w

        rrf: dict[int, float] = collections.defaultdict(float)
        for r, ti in enumerate(bm25_hits):
            rrf[ti] += 1.0 / (50.0 + r + 1.0)
        idf_ranked = sorted(idf_score, key=lambda ti: (-idf_score[ti], ti))[:pool]
        for r, ti in enumerate(idf_ranked):
            rrf[ti] += 1.0 / (50.0 + r + 1.0)

        if use_date_boost:
            d_boost = self._date_boost_by_batch(query)
            if d_boost:
                for ti in list(rrf):
                    bn = self.turns[ti]["batch_num"]
                    if bn in d_boost:
                        rrf[ti] += 0.008 * d_boost[bn]

        return sorted(rrf, key=lambda ti: (-rrf[ti], -idf_score.get(ti, 0.0), ti))[: int(limit)]

    def spine_frame(self, question: str) -> tuple[str, list[int]]:
        """Compact SPINE FRAME (date range + top-25 query/date-matched session spine lines) when bytes(L1) > 96 KB."""
        toks = _tiered_toks(question, max_terms=24)
        sess_score: dict[int, float] = collections.defaultdict(float)

        if toks:
            or_expr = " OR ".join(f'"{t}"' for t in toks)
            with self.lock:
                rows = self.db.execute(
                    "SELECT b_num FROM sess_fts WHERE sess_fts MATCH ? "
                    "ORDER BY bm25(sess_fts, 0.0, 0.0, 1.5, 1.0) LIMIT 50",
                    (or_expr,),
                ).fetchall()
            for r, (bn,) in enumerate(rows):
                sess_score[int(bn)] += 1.0 / (40.0 + r + 1.0)

        # Also incorporate top M0 hits (covering assistant-only sessions for SSA questions)
        scope = "all" if YOU_ASST_RE.search(question) else "user"
        for r, ti in enumerate(self.rank_m0(question, scope=scope, limit=40, use_date_boost=True)):
            bn = self.turns[ti]["batch_num"]
            sess_score[bn] += 0.8 / (40.0 + r + 1.0)

        for bn, sc in self._date_boost_by_batch(question).items():
            sess_score[bn] += 0.015 * sc

        ranked_b = sorted(sess_score, key=lambda bn: (-sess_score[bn], bn))[:SPINE_FRAME_TOP]
        chosen_b = sorted(ranked_b)
        lines = [self._fmt_session_line(self.batches[bn - 1]) for bn in chosen_b]
        hdr = (
            f"=== SPINE FRAME (top {len(lines)} query/date-matched sessions out of {len(self.batches)} total; "
            f"full L1 spine {self.l1_bytes:,} B > {L1_INLINE_BUDGET:,} B; use search_m0 / scan_timeline to explore all) ==="
        )
        return hdr + "\n" + ("\n".join(lines) if lines else "(no matching sessions)"), chosen_b

    def turn_head(self, t: dict) -> str:
        ev = event_dates(t["user_text"], t["iso_date"])
        evs = ", ".join(f'{iso} ("{raw}")' for iso, raw in ev) if ev else "none"
        return (
            f"[Turn {t['turn_idx']} | Batch B{t['batch_num']} | session_id: {t['session_id']} | "
            f"session_date: {t['date_time']} | event_dates: {evs}]"
        )

    def render_turn(self, t: dict) -> str:
        parts = []
        if t["user_text"]:
            parts.append(f"User: {t['user_text']}")
        if t["asst_text"]:
            parts.append(f"Assistant: {t['asst_text']}")
        return f"{self.turn_head(t)}\n" + "\n".join(parts)

    def matched_in(self, t: dict, query: str) -> str:
        terms = _tiered_toks(query, max_terms=24)
        u = _norm_u(t["user_text"]).lower()
        return "user" if any(_hit(w, x) for w in re.findall(r"[a-z0-9]+", u) for x in terms) else "asst_only"

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        asst_q = bool(YOU_ASST_RE.search(question))
        scope = "all" if asst_q else "user"
        hits = self.rank_m0(question, scope=scope, limit=FRAME_K, use_date_boost=True)
        blocks = []
        for ti in hits:
            t = self.turns[ti]
            u_snip = center_clip(" ".join(t["user_text"].split()), question, 180 if asst_q else FRAME_SNIP)
            blk = f"{self.turn_head(t)}\nUser: {u_snip}" if u_snip else f"{self.turn_head(t)}"
            if asst_q and t["asst_text"]:
                a_snip = center_clip(" ".join(t["asst_text"].split()), question, 220)
                blk += f"\nAssistant: {a_snip}"
            blocks.append(blk)
        hdr = (
            "User+Assistant turns matching this assistant/preference query"
            if asst_q
            else "user turns matching the question's own words"
        )
        return (
            f"=== QUESTION FRAME (top {FRAME_K} {hdr}; previews clipped) ===\n"
            + ("\n\n".join(blocks) if blocks else "(no turn matches the question's words)")
        ), hits

    # ------------------------------------------------------------------ Tools
    def search_m0(
        self,
        query: str,
        scope: str = "user",
        batch=None,
        batch_range=None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> tuple[str, list[int]]:
        q = str(query or "").strip()
        if not q:
            return "search_m0 error: give a non-empty query.", []
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        b_one = _parse_batch_num(batch)
        b_rng = _parse_batch_range(batch_range)
        d_from = _clean_date(date_from)
        d_to = _clean_date(date_to)
        hits = self.rank_m0(
            q,
            scope=scope_eff,
            batch=b_one,
            batch_range=b_rng,
            date_from=d_from,
            date_to=d_to,
            limit=SEARCH_M0_TOP,
            use_date_boost=False,
        )
        if not hits:
            return "search_m0: no matching turns.", []
        out = []
        for ti in hits:
            t = self.turns[ti]
            u = center_clip(t["user_text"], q, PREVIEW_BYTES) if t["user_text"] else ""
            a = center_clip(t["asst_text"], q, PREVIEW_BYTES) if t["asst_text"] else ""
            blk = f"{self.turn_head(t)} matched_in: {self.matched_in(t, q)}"
            if u:
                blk += f"\nUser: {u}"
            if a:
                blk += f"\nAssistant: {a}"
            out.append(blk)
        return (
            f"search_m0 top {len(hits)} (previews are clipped around the match; read_turns gives whole turns):\n\n"
            + "\n\n".join(out)
        ), hits

    def units(self, ti: int) -> list:
        full = self.render_turn(self.turns[ti])
        if C.nb(full) <= CHUNK_OVER:
            return [ti]
        ch = self._chunks.setdefault(ti, C.chunk_utf8(full, CHUNK_SIZE))
        return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]

    def render_unit(self, u) -> str:
        if isinstance(u, int):
            return self.render_turn(self.turns[u])
        ti_s, kk = u.split("#")
        ti = int(ti_s)
        k, n = map(int, kk.split("/"))
        total_b = C.nb(self.render_turn(self.turns[ti]))
        return f"[Turn {ti} chunk {k}/{n} (turn is {total_b:,} B; byte-exact)]\n{self._chunks[ti][k - 1]}"

    @staticmethod
    def whole_turns(shown: list) -> list[int]:
        out: list[int] = []
        for u in shown:
            if isinstance(u, int):
                out.append(u)
            else:
                ti_s, kk = u.split("#")
                k, n = kk.split("/")
                if k == n:
                    out.append(int(ti_s))
        return out

    def page(self, kind: str, items: list, render: Callable, st: dict, page_bytes: int = PAGE_TURNS) -> tuple[str, list]:
        blocks, shown, used = [], [], 0
        for it in items:
            b = render(it)
            if blocks and used + C.nb(b) + 2 > page_bytes:
                break
            blocks.append(b)
            shown.append(it)
            used += C.nb(b) + 2
        rest = items[len(shown) :]
        cur = None
        if rest:
            st["n_cursor"] = st.get("n_cursor", 0) + 1
            cur = f"{kind}{st['n_cursor']}"
            st.setdefault("cursors", {})[cur] = (kind, rest)
        receipt = (
            f"[ReadReceipt delivered={json.dumps(shown)} whole={len(shown)}/{len(shown)} "
            f"bytes={used} pending={len(rest)} cursor={json.dumps(cur)}]"
        )
        return "\n\n".join(blocks + [receipt]), shown

    def read_turns(
        self,
        idxs,
        cursor: str | None,
        st: dict,
        include_session: bool = False,
    ) -> tuple[str, list[int]]:
        if cursor and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "t":
            want_u = st["cursors"].pop(cursor)[1]
            bad = []
        else:
            want, bad = [], []
            for x in idxs if isinstance(idxs, list) else []:
                try:
                    ti = int(x)
                except (TypeError, ValueError):
                    bad.append(x)
                    continue
                if 0 <= ti < len(self.turns):
                    if include_session:
                        bn = self.turns[ti]["batch_num"]
                        for s_ti in self.turns_by_batch.get(bn, ()):
                            if s_ti not in want:
                                want.append(s_ti)
                    elif ti not in want:
                        want.append(ti)
                else:
                    bad.append(x)
            want_u = [u for ti in sorted(want)[:40] for u in self.units(ti)]
        if not want_u:
            return f"read_turns error: give turn_indices in 0..{len(self.turns) - 1} (or a valid cursor).", []
        txt, shown = self.page("t", want_u, self.render_unit, st, page_bytes=PAGE_TURNS)
        if bad:
            txt += f"\n[invalid turn_indices ignored: {bad}]"
        return txt, self.whole_turns(shown)

    def scan_timeline(
        self,
        start_batch=None,
        end_batch=None,
        query: str | None = None,
        batch=None,
        batch_range=None,
    ) -> str:
        """Chronological user-turn / session-headline scan across the timeline (<= 32,000 B)."""
        b_one = _parse_batch_num(batch)
        b_rng = _parse_batch_range(batch_range)
        sb = _parse_batch_num(start_batch)
        eb = _parse_batch_num(end_batch)
        if b_rng is None and (sb is not None or eb is not None):
            lo = sb if sb is not None else 1
            hi = eb if eb is not None else len(self.batches)
            b_rng = (min(lo, hi), max(lo, hi))

        selected_batches = [
            b
            for b in self.batches
            if (b_one is None or b["batch_num"] == b_one)
            and (b_rng is None or (b_rng[0] <= b["batch_num"] <= b_rng[1]))
        ]
        if not selected_batches:
            return f"scan_timeline: no sessions in range ({start_batch!r}..{end_batch!r}, batch={batch!r})."

        q = str(query or "").strip()
        rank_pos: dict[int, int] = {}
        if q:
            hits = self.rank_m0(
                q,
                scope="user",
                batch=b_one,
                batch_range=b_rng,
                limit=max(500, len(self.turns)),
            )
            rank_pos = {ti: pos for pos, ti in enumerate(hits)}

        nbat = len(selected_batches)
        quota = max(1, 140 // nbat)
        picks: list[tuple[dict, list[dict]]] = []

        # If query is given over many batches, prioritize batches containing query matches while still sampling spread
        for b in selected_batches:
            ts = [self.turns[ti] for ti in b["turn_indices"]]
            if not ts:
                continue
            if q:
                matched_ts = sorted([t for t in ts if t["turn_idx"] in rank_pos], key=lambda t: rank_pos[t["turn_idx"]])
                if matched_ts:
                    picks.append((b, sorted(matched_ts[:quota], key=lambda t: t["turn_idx"])))
                elif nbat <= 60:
                    picks.append((b, [ts[0]]))
            else:
                if len(ts) <= quota:
                    picks.append((b, ts))
                elif quota == 1:
                    picks.append((b, [ts[0]]))
                else:
                    sel = sorted({round(k * (len(ts) - 1) / (quota - 1)) for k in range(quota)})
                    picks.append((b, [ts[k] for k in sel]))

        # Fallback if query matched 0 turns: sample evenly across selected_batches
        if q and not picks:
            step = max(1, nbat // 60)
            for b in selected_batches[::step]:
                ts = [self.turns[ti] for ti in b["turn_indices"]]
                if ts:
                    picks.append((b, [ts[0]]))

        hdr = (
            f"scan_timeline: {sum(len(ts) for _, ts in picks)} turns across {len(picks)}/{nbat} sessions "
            f"(query={q!r}); read_turns gives whole User+Assistant turns."
        )
        for snip in (180, 140, 100, 70, 45):
            lines = [hdr]
            for b, ts in picks:
                lines.append(f"=== B{b['batch_num']} ({b['date_time']} | {b['session_id']}) ===")
                for t in ts:
                    u = " ".join(t["user_text"].split())
                    s = center_clip(u, q, snip) if (q and u) else C.clip_utf8(u or t["asst_text"], snip)
                    lines.append(f"[T{t['turn_idx']}|{t['iso_date']}] {s}")
            txt = "\n".join(lines)
            if C.nb(txt) <= SCAN_BUDGET:
                return txt

        out: list[str] = []
        used = 0
        for ln in lines:
            if used + C.nb(ln) + 1 > SCAN_BUDGET - 45:
                out.append("[scan_timeline capped at 32,000 B]")
                break
            out.append(ln)
            used += C.nb(ln) + 1
        return "\n".join(out)

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        act = obj.get("action")
        if act == "search_m0":
            sc = "all" if st.get("default_scope") == "all" else (obj.get("scope") or "user")
            txt, _ = self.search_m0(
                obj.get("query"),
                sc,
                obj.get("batch"),
                obj.get("batch_range"),
                obj.get("date_from"),
                obj.get("date_to"),
            )
            return txt, []
        if act == "read_turns":
            return self.read_turns(
                obj.get("turn_indices"),
                obj.get("cursor"),
                st,
                bool(obj.get("include_session", False)),
            )
        if act == "scan_timeline":
            return (
                self.scan_timeline(
                    obj.get("start_batch"),
                    obj.get("end_batch"),
                    obj.get("query"),
                    obj.get("batch"),
                    obj.get("batch_range"),
                ),
                [],
            )
        if act == "date_diff":
            d1 = obj.get("date_a") or obj.get("d1")
            d2 = obj.get("date_b") or obj.get("d2")
            return date_diff(d1, d2), []
        return f"Unknown action {act!r}; use one of {sorted(ACTIONS)}.", []

    def sessions_for_turns(self, turn_indices: list[int]) -> list[str]:
        seen: list[str] = []
        s_set: set[str] = set()
        for ti in turn_indices:
            if 0 <= ti < len(self.turns):
                sid = self.turns[ti]["session_id"]
                if sid not in s_set:
                    s_set.add(sid)
                    seen.append(sid)
        return seen


# --------------------------------------------------------------------------- Arm 0: Flat M0 FTS5 16 KB
def build_flat_16k_context(rt: LongMemEvalRuntime, budget_bytes: int = FLAT_BUDGET_BYTES) -> tuple[str, dict]:
    """Pack C-native SQLite FTS5 hits + +-1 same-session neighbors chronologically up to `16,384 B`."""
    scope = "all" if YOU_ASST_RE.search(rt.question) else "user"
    hits = rt.rank_m0(rt.question, scope=scope, limit=40, use_date_boost=True)

    # Fallback if zero FTS hits: evenly spread a few sessions
    if not hits and rt.turns:
        step = max(1, len(rt.turns) // 16)
        hits = list(range(0, len(rt.turns), step))[:16]

    hit_set = set(hits)
    cand_set: set[int] = set()
    for ti in hits:
        cand_set.add(ti)
        bn = rt.turns[ti]["batch_num"]
        if ti - 1 >= 0 and rt.turns[ti - 1]["batch_num"] == bn:
            cand_set.add(ti - 1)
        if ti + 1 < len(rt.turns) and rt.turns[ti + 1]["batch_num"] == bn:
            cand_set.add(ti + 1)

    # Greedily select by rank priority (hits first, then +-1 neighbors) under budget, then render chronologically
    priority: list[int] = []
    for ti in hits:
        if ti not in priority:
            priority.append(ti)
        bn = rt.turns[ti]["batch_num"]
        for nb_ti in (ti - 1, ti + 1):
            if nb_ti in cand_set and rt.turns[nb_ti]["batch_num"] == bn and nb_ti not in priority:
                priority.append(nb_ti)

    def _fmt(t: dict, max_b: int | None = None) -> str:
        s = f"[{t['date_time']} | session {t['session_id']} | Turn {t['turn_idx']}]"
        body_parts = []
        if t["user_text"]:
            body_parts.append(f"User: {t['user_text']}")
        if t["asst_text"]:
            body_parts.append(f"Assistant: {t['asst_text']}")
        txt = s + "\n" + "\n".join(body_parts)
        if max_b is not None and C.nb(txt) > max_b:
            txt = C.clip_utf8(txt, max_b)
        return txt

    chosen_tis: list[int] = []
    used = 0
    clipped_single = False
    for ti in priority:
        rendered = _fmt(rt.turns[ti])
        b = C.nb(rendered) + (2 if chosen_tis else 0)
        if used + b <= budget_bytes:
            chosen_tis.append(ti)
            used += b
        elif not chosen_tis and ti in hit_set:
            # First ranked hit exceeds 16 KB (e.g. very long SSA assistant output) -> fit within budget
            chosen_tis.append(ti)
            clipped_single = True
            used = budget_bytes
            break

    chosen_tis.sort()
    if clipped_single and len(chosen_tis) == 1:
        ctx = _fmt(rt.turns[chosen_tis[0]], max_b=budget_bytes)
    else:
        ctx = "\n\n".join(_fmt(rt.turns[ti]) for ti in chosen_tis)
        if C.nb(ctx) > budget_bytes:
            ctx = C.clip_utf8(ctx, budget_bytes)

    deliv_sids = rt.sessions_for_turns(chosen_tis)
    gold_set = set(rt.answer_session_ids)
    return ctx, {
        "ctx_bytes": C.nb(ctx),
        "delivered_turns": chosen_tis,
        "delivered_session_ids": deliv_sids,
        "gold_any_hit": bool(gold_set & set(deliv_sids)),
        "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
    }


def answer_flat_m0_fts5_16k(
    rt: LongMemEvalRuntime,
    model_call: Callable[[list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    ctx, ctx_meta = build_flat_16k_context(rt, FLAT_BUDGET_BYTES)
    user_msg = (
        f"Conversation history excerpts (chronological):\n{ctx}\n\n"
        f"---\nCurrent date: {rt.qdate_str}\n"
        f"Question: {rt.question}\nAnswer:"
    )
    msgs = [
        {"role": "system", "content": FLAT_ANSWER_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    rec = model_call(msgs, lambda c: None if c.strip() else "empty")
    ans = str(rec.get("content") or "").strip()
    u = rec.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0
    return ans, {
        **ctx_meta,
        "steps": 1,
        "tool_calls": 0,
        "mode": "flat",
        "prompt_tokens": u.get("prompt_tokens", 0) or 0,
        "cached_tokens": cached,
        "completion_tokens": u.get("completion_tokens", 0) or 0,
        "usd": round(float(rec.get("usd") or 0.0), 8),
    }


# --------------------------------------------------------------------------- Arm 1: Unified Scale-Branchless SMASH Pull
def step0_messages_smash_pull(rt: LongMemEvalRuntime) -> tuple[list[dict], dict]:
    hdr = rt.timeline_header()
    qframe, frame_turns = rt.question_frame(rt.question)
    if rt.l1_inline:
        spine_block = rt.l1_spine
        spine_sessions = [b["batch_num"] for b in rt.batches]
    else:
        spine_block, spine_sessions = rt.spine_frame(rt.question)

    user_content = f"{hdr}\n\n{spine_block}\n\n{qframe}\n\n=== USER QUESTION ===\n{rt.question}"
    return (
        [
            {"role": "system", "content": SYSTEM_SMASH_PULL},
            {"role": "user", "content": user_content},
        ],
        {
            "l1_inline": rt.l1_inline,
            "l1_bytes": rt.l1_bytes,
            "spine_sessions": spine_sessions,
            "frame_turns": frame_turns,
            "step0_bytes": C.nb(user_content),
        },
    )


def make_smash_pull_validator(step: int) -> Callable[[str], str | None]:
    allowed = TOOLS if step == 0 else ACTIONS

    def _valid(content: str) -> str | None:
        try:
            o = C.parse_json_loose(content)
        except Exception as e:  # noqa: BLE001
            return f"json:{e}"[:80]
        if not isinstance(o, dict):
            return "not_dict"
        act = o.get("action")
        if step == 0 and act == "final":
            return "no_step0_final"
        if act not in allowed:
            return "bad_action"
        if act == "final" and not str(o.get("response") or "").strip():
            return "empty_final"
        return None

    return _valid


def answer_smash_pull(
    rt: LongMemEvalRuntime,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    st = {
        "default_scope": "all" if YOU_ASST_RE.search(rt.question) else "user",
        "question": rt.question,
    }
    msgs, s0_meta = step0_messages_smash_pull(rt)
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MAX_TOOL_ROUNDS + 1):
        validator = make_smash_pull_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = C.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        '(search_m0, read_turns, scan_timeline, or date_diff) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MAX_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": FORCE_FINAL}],
                make_smash_pull_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = C.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        delivered.extend(shown)
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": C.nb(obs),
                "turns": shown,
            }
        )
        left = MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    if mode not in ("direct", "chronological_update", "abstain"):
        mode = "direct"
    resp = str(final.get("response") or "").strip()

    deliv_sorted = sorted(set(delivered))
    deliv_sids = rt.sessions_for_turns(deliv_sorted)
    gold_set = set(rt.answer_session_ids)
    usage = [r.get("usage") or {} for r in recs]

    return resp, {
        **s0_meta,
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": deliv_sorted,
        "delivered_session_ids": deliv_sids,
        "gold_any_hit": bool(gold_set & set(deliv_sids)),
        "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
        "forced_final": forced,
        "mode": mode,
        "prompt_tokens": sum(u.get("prompt_tokens", 0) or 0 for u in usage),
        "cached_tokens": sum(
            ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
            for u in usage
        ),
        "completion_tokens": sum(u.get("completion_tokens", 0) or 0 for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 8),
    }


# --------------------------------------------------------------------------- Arm 2: Silence-by-Default Watchdog
ENUM_QUERY_RE = re.compile(
    r"\b(?:how\s+many|in\s+total|total\s+(?:number|amount|cost|time|hours|days|miles|books|items)|"
    r"all\s+(?:the|my)|every|each|list\s+all|both|combined|altogether)\b",
    re.I,
)
KU_QUERY_RE = re.compile(
    r"\b(?:current(?:ly)?|latest|now|most\s+recent|so\s+far)\b",
    re.I,
)
INITIAL_NON_UPDATE_RE = re.compile(
    r"\b(?:initial(?:ly)?|originally|previous(?:ly)?|before\s+i\s+updated|used\s+to|"
    r"first\s+(?:time|mentioned|bought|started|went)|when\s+i\s+first)\b",
    re.I,
)
PREFERENCE_OR_ADVICE_RE = re.compile(
    r"\b(?:can\s+you\s+recommend|could\s+you\s+recommend|would\s+you\s+(?:recommend|suggest)|"
    r"suggest\s+some|any\s+(?:recommendations|suggestions)|how\s+(?:should|can|could)\s+i)\b",
    re.I,
)
DRAFT_HEDGE_RE = re.compile(
    r"\b(?:do(?:es)?\s+not\s+(?:explicitly|mention|specify|state|contain)|"
    r"did\s+not\s+(?:explicitly|mention|specify|state)|"
    r"not\s+(?:explicitly\s+)?mentioned|no\s+(?:explicit\s+)?(?:mention|record|information)|"
    r"only\s+(?:mentioned|recorded)|never\s+(?:mentioned|stated))\b",
    re.I,
)
ABSTAIN_TEXT_RE = re.compile(
    r"\b(?:do\s+not\s+have\s+(?:enough\s+)?information|don't\s+have\s+(?:that|enough)\s+information|"
    r"not\s+mentioned\s+in|no\s+information\s+(?:about|related\s+to)|cannot\s+answer|unanswerable|"
    r"not\s+enough\s+information)\b",
    re.I,
)


def is_abstain_answer(ans: str, mode: str | None = None) -> bool:
    if mode == "abstain":
        return True
    s = str(ans or "").strip()
    return s.startswith(ABSTAIN_PREFIX) or bool(ABSTAIN_TEXT_RE.search(s[:220]))


def _extract_premise_probe_tokens(question: str) -> tuple[list[str], list[str]]:
    """Return `(named_entities, specific_content_tokens)` for false-premise detection."""
    q = str(question or "").strip()
    entities: list[str] = []
    words = re.findall(r"[A-Za-z0-9_.'/-]+", q)
    for idx, w in enumerate(words):
        clean = w.strip(".'/-_")
        if not clean or clean in ("I", "Im", "Ive", "Id", "Ill"):
            continue
        is_camel_or_acr = any(c.isupper() for c in clean[1:]) or (len(clean) >= 2 and clean.isupper())
        is_mid_proper = idx > 0 and clean[0].isupper() and len(clean) >= 3
        if is_camel_or_acr or is_mid_proper:
            for sub in _tiered_toks(clean, max_terms=4):
                if sub not in _GENERIC_Q_WORDS and not sub.isdigit():
                    entities.append(sub)
    specific = [t for t in _tiered_toks(q, max_terms=16) if t not in _GENERIC_Q_WORDS and not t.isdigit()]
    return list(dict.fromkeys(entities)), specific


def audit_watchdog_triggers(rt: LongMemEvalRuntime, pull_row: dict) -> dict:
    """Deterministic Silence-by-Default trigger router (`SILENT` | `PREMISE` | `OMISSION`).

    Fires ONLY on:
      1. False-premise abstention traps (ungrounded entity/subject or draft hedging)
      2. Multi-session enumeration gaps (unread FTS5-matching sessions on count/list/all queries)
      3. Multi-date knowledge-update chains (strictly-later unread FTS5-matching sessions)
    """
    ans = str(pull_row.get("answer") or "")
    mode = str(pull_row.get("mode") or "direct")
    if is_abstain_answer(ans, mode):
        return {"trigger": "SILENT", "reasons": [], "unread_turns": []}

    q = rt.question
    deliv = sorted(set(pull_row.get("delivered_turns") or []))
    deliv_set = set(deliv)
    deliv_batches = {rt.turns[ti]["batch_num"] for ti in deliv if 0 <= ti < len(rt.turns)}
    max_b = max(deliv_batches) if deliv_batches else 0

    if PREFERENCE_OR_ADVICE_RE.search(q):
        return {"trigger": "SILENT", "reasons": [], "unread_turns": []}

    # 1. False-premise abstention trap audit (skip assistant-recall / preference questions)
    is_enum = bool(ENUM_QUERY_RE.search(q))
    is_ku = bool(KU_QUERY_RE.search(q)) and not bool(INITIAL_NON_UPDATE_RE.search(q))

    if not YOU_ASST_RE.search(q):
        has_hedge = bool(DRAFT_HEDGE_RE.search(ans))
        entities, specific = _extract_premise_probe_tokens(q)
        zero_ent = [t for t in entities if rt.m0_term_df(t, scope="all") == 0]
        zero_spec = [t for t in specific if rt.m0_term_df(t, scope="all") == 0]
        # Trigger PREMISE only on draft hedging, ungrounded named entity across M0, or clear ungrounded subject
        ungrounded_fact = (
            len(zero_ent) >= 1
            or (len(zero_spec) >= 2 and not is_ku)
            or (len(zero_spec) == 1 and not is_ku and len(specific) <= 2)
        )
        if has_hedge or ungrounded_fact:
            reasons = []
            if has_hedge:
                reasons.append("draft_hedging")
            if zero_ent:
                reasons.append(f"zero_df_entity:{','.join(zero_ent[:3])}")
            elif zero_spec:
                reasons.append(f"zero_df_subject:{','.join(zero_spec[:3])}")
            return {"trigger": "PREMISE", "reasons": reasons, "unread_turns": []}

    # 2. Multi-session enumeration gap / knowledge-update chain audit
    if is_enum or is_ku:
        q_spec = [t for t in _tiered_toks(q, max_terms=16) if t not in _GENERIC_Q_WORDS]
        scope = "all" if YOU_ASST_RE.search(q) else "user"
        cand_hits = rt.rank_m0(q, scope=scope, limit=32, use_date_boost=False)
        unread_cands: list[int] = []
        reasons: list[str] = []

        for ti in cand_hits:
            if ti in deliv_set:
                continue
            t = rt.turns[ti]
            bn = t["batch_num"]
            if bn in deliv_batches:
                continue
            if is_ku and not is_enum and bn <= max_b:
                continue
            blob = f"{t['user_text']} {t['asst_text']}".lower()
            words = set(re.findall(r"[a-z0-9]+", _norm_u(blob)))
            shared = [tok for tok in q_spec if any(_hit(w, tok) for w in words)]
            min_shared = 1 if len(q_spec) <= 2 else 2
            if len(shared) >= min_shared:
                unread_cands.append(ti)

        if unread_cands:
            kind = "unread_enum_session" if is_enum else "unread_later_ku_session"
            reasons.append(f"{kind}:{len(unread_cands)}_turns")
            return {"trigger": "OMISSION", "reasons": reasons, "unread_turns": sorted(unread_cands)[:6]}

    return {"trigger": "SILENT", "reasons": [], "unread_turns": []}


def verify_verbatim_quote(turn: dict, quote: str) -> bool:
    """Strictly verify that `quote` appears verbatim (whitespace-normalized) inside `turn` M0 text."""
    q_norm = " ".join(str(quote or "").strip().strip('"').split()).lower()
    if len(q_norm) < 8:
        return False
    turn_blob = " ".join(f"{turn.get('user_text', '')} {turn.get('asst_text', '')}".split()).lower()
    return q_norm in turn_blob


def format_delta_card(rt: LongMemEvalRuntime, turn_idx: int, quote: str, summary: str) -> str:
    """Format a 100%-verbatim-quote-verified delta card guaranteed `<= 400 B` (`<= 396 B`)."""
    ti = turn_idx if 0 <= turn_idx < len(rt.turns) else 0
    dt_str = rt.turns[ti]["iso_date"] if rt.turns else "unknown"
    q_clean = " ".join(str(quote or "").strip().strip('"').split())
    s_clean = " ".join(str(summary or "").strip().split())
    prefix = f"[Watchdog Delta | T{ti} ({dt_str})]: "
    q_part = C.clip_utf8(q_clean, 150)
    rem = max(40, DELTA_CARD_MAX_BYTES - C.nb(prefix) - C.nb(q_part) - 8)
    s_part = C.clip_utf8(s_clean, rem)
    card = f'{prefix}"{q_part}" -> {s_part}'
    if C.nb(card) > DELTA_CARD_MAX_BYTES:
        card = C.clip_utf8(card, DELTA_CARD_MAX_BYTES)
    return card


def build_premise_scratchpad(rt: LongMemEvalRuntime, pull_row: dict) -> tuple[str, dict]:
    q = rt.question
    deliv = [ti for ti in (pull_row.get("delivered_turns") or []) if 0 <= ti < len(rt.turns)]
    fts_u = rt.rank_m0(q, scope="user", limit=8)
    fts_all = rt.rank_m0(q, scope="all", limit=8)
    ordered = list(dict.fromkeys(deliv[-6:] + fts_all[:6] + fts_u[:4]))
    selected = sorted(ordered[:10])
    blocks: list[str] = []
    for ti in selected:
        t = rt.turns[ti]
        u_clip = center_clip(" ".join(t["user_text"].split()), q, 1000) if t["user_text"] else ""
        a_clip = center_clip(" ".join(t["asst_text"].split()), q, 600) if t["asst_text"] else ""
        blk = rt.turn_head(t)
        if u_clip:
            blk += f"\nUser: {u_clip}"
        if a_clip:
            blk += f"\nAssistant: {a_clip}"
        blocks.append(blk)
    draft = str(pull_row.get("answer") or "")
    payload = (
        f"Current date: {rt.qdate_str}\n"
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== TOP-{len(selected)} VERBATIM M0 TURNS ===\n"
        f"{(chr(10) + chr(10)).join(blocks) if blocks else '(none)'}\n\n"
        f"=== MAIN DRAFT ANSWER ===\n{C.clip_utf8(draft, 1200)}"
    )
    return payload, {"bytes": C.nb(payload), "turns": selected}


def build_omission_scratchpad(rt: LongMemEvalRuntime, pull_row: dict, unread_turns: list[int]) -> tuple[str, dict]:
    q = rt.question
    blocks: list[str] = []
    for ti in unread_turns[:6]:
        if 0 <= ti < len(rt.turns):
            t = rt.turns[ti]
            u_clip = center_clip(" ".join(t["user_text"].split()), q, 1200) if t["user_text"] else ""
            a_clip = center_clip(" ".join(t["asst_text"].split()), q, 600) if t["asst_text"] else ""
            blk = rt.turn_head(t)
            if u_clip:
                blk += f"\nUser: {u_clip}"
            if a_clip:
                blk += f"\nAssistant: {a_clip}"
            blocks.append(blk)
    draft = str(pull_row.get("answer") or "")
    payload = (
        f"Current date: {rt.qdate_str}\n"
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== MAIN DRAFT ANSWER (read turns {pull_row.get('delivered_turns')}) ===\n"
        f"{C.clip_utf8(draft, 1200)}\n\n"
        f"=== UNREAD CANDIDATE M0 TURNS ===\n"
        f"{(chr(10) + chr(10)).join(blocks)}"
    )
    return payload, {"bytes": C.nb(payload), "unread_turns": unread_turns[:6]}


def _validate_premise_verdict(content: str) -> str | None:
    try:
        o = C.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or o.get("verdict") not in ("KEEP", "ABSTAIN"):
        return "bad_verdict"
    if o["verdict"] == "ABSTAIN" and not str(o.get("response") or "").strip():
        return "empty_abstain"
    return None


def _validate_omission_verdict(content: str) -> str | None:
    try:
        o = C.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or o.get("verdict") not in ("SILENT", "EMIT_DELTA"):
        return "bad_verdict"
    if o["verdict"] == "EMIT_DELTA":
        if not str(o.get("verbatim_quote") or "").strip() or not str(o.get("delta_summary") or "").strip():
            return "empty_delta"
    return None


def _validate_revision(content: str) -> str | None:
    try:
        o = C.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or not str(o.get("response") or "").strip():
        return "empty_revision"
    return None


def run_watchdog_on_probe(
    rt: LongMemEvalRuntime,
    pull_row: dict,
    model_call: Callable[[str, list[dict], Callable[[str], str | None]], dict],
) -> dict:
    """Execute Silence-by-Default Watchdog strictly over pinned M0 turns + question/question_date."""
    orig_ans = str(pull_row.get("answer") or "")
    orig_mode = str(pull_row.get("mode") or "direct")
    orig_turns = list(pull_row.get("delivered_turns") or [])
    audit = audit_watchdog_triggers(rt, pull_row)

    if audit["trigger"] == "SILENT":
        deliv_sids = rt.sessions_for_turns(orig_turns)
        gold_set = set(rt.answer_session_ids)
        return {
            "triggered": False,
            "trigger_type": "SILENT",
            "reasons": [],
            "action_taken": "SILENT",
            "answer": orig_ans,
            "mode": orig_mode,
            "edited": False,
            "injected_bytes": 0,
            "delta_card": None,
            "quote_verified": False,
            "delivered_turns": orig_turns,
            "delivered_session_ids": deliv_sids,
            "gold_any_hit": bool(gold_set & set(deliv_sids)),
            "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
            "usd": 0.0,
        }

    if audit["trigger"] == "PREMISE":
        payload, meta = build_premise_scratchpad(rt, pull_row)
        rec = model_call(
            "premise",
            [{"role": "system", "content": SYSTEM_PREMISE_WATCHDOG}, {"role": "user", "content": payload}],
            _validate_premise_verdict,
        )
        usd = float(rec.get("usd") or 0.0)
        try:
            obj = C.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}
        verdict = obj.get("verdict")
        conf = str(obj.get("confidence") or "").lower()
        resp = str(obj.get("response") or "").strip()
        merged_turns = sorted(set(orig_turns) | set(meta["turns"]))
        deliv_sids = rt.sessions_for_turns(merged_turns)
        gold_set = set(rt.answer_session_ids)
        if verdict == "ABSTAIN" and conf == "high" and resp:
            return {
                "triggered": True,
                "trigger_type": "PREMISE",
                "reasons": audit["reasons"],
                "action_taken": "VETO_ABSTAIN",
                "answer": resp,
                "mode": "abstain",
                "edited": resp != orig_ans,
                "injected_bytes": C.nb(resp),
                "delta_card": None,
                "quote_verified": False,
                "watchdog_reason": obj.get("reason"),
                "delivered_turns": merged_turns,
                "delivered_session_ids": deliv_sids,
                "gold_any_hit": bool(gold_set & set(deliv_sids)),
                "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
                "usd": round(usd, 8),
            }
        deliv_sids0 = rt.sessions_for_turns(orig_turns)
        return {
            "triggered": True,
            "trigger_type": "PREMISE",
            "reasons": audit["reasons"],
            "action_taken": "SILENT_KEEP",
            "answer": orig_ans,
            "mode": orig_mode,
            "edited": False,
            "injected_bytes": 0,
            "delta_card": None,
            "quote_verified": False,
            "watchdog_reason": obj.get("reason"),
            "delivered_turns": orig_turns,
            "delivered_session_ids": deliv_sids0,
            "gold_any_hit": bool(gold_set & set(deliv_sids0)),
            "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids0)),
            "usd": round(usd, 8),
        }

    # audit["trigger"] == "OMISSION"
    unread = audit["unread_turns"]
    payload, meta = build_omission_scratchpad(rt, pull_row, unread)
    rec1 = model_call(
        "omission",
        [{"role": "system", "content": SYSTEM_OMISSION_WATCHDOG}, {"role": "user", "content": payload}],
        _validate_omission_verdict,
    )
    usd = float(rec1.get("usd") or 0.0)
    try:
        obj1 = C.parse_json_loose(rec1.get("content") or "")
    except Exception:  # noqa: BLE001
        obj1 = {}
    obj1 = obj1 if isinstance(obj1, dict) else {}

    if obj1.get("verdict") == "EMIT_DELTA" and str(obj1.get("confidence") or "").lower() == "high":
        raw_ti = obj1.get("turn_idx")
        ti = int(raw_ti) if isinstance(raw_ti, int) and 0 <= raw_ti < len(rt.turns) else unread[0]
        quote = str(obj1.get("verbatim_quote") or "")
        # Strict 100% verbatim quote verification against unread turn
        if verify_verbatim_quote(rt.turns[ti], quote):
            card = format_delta_card(rt, ti, quote, str(obj1.get("delta_summary") or ""))
            rev_user = (
                f"Current date: {rt.qdate_str}\n"
                f"=== USER QUESTION ===\n{rt.question}\n\n"
                f"=== DRAFT ANSWER (mode={orig_mode}) ===\n{orig_ans}\n\n"
                f"=== VERIFIED QUOTE-PINNED DELTA CARD (<= 400 B) ===\n{card}"
            )
            rec2 = model_call(
                "revise",
                [{"role": "system", "content": SYSTEM_DELTA_REVISER}, {"role": "user", "content": rev_user}],
                _validate_revision,
            )
            usd += float(rec2.get("usd") or 0.0)
            try:
                obj2 = C.parse_json_loose(rec2.get("content") or "")
            except Exception:  # noqa: BLE001
                obj2 = {}
            obj2 = obj2 if isinstance(obj2, dict) else {}
            rev_resp = str(obj2.get("response") or "").strip()
            rev_mode = str(obj2.get("mode") or orig_mode)
            if rev_mode not in ("direct", "chronological_update"):
                rev_mode = orig_mode
            if rev_resp:
                merged_turns = sorted(set(orig_turns) | {ti})
                deliv_sids = rt.sessions_for_turns(merged_turns)
                gold_set = set(rt.answer_session_ids)
                return {
                    "triggered": True,
                    "trigger_type": "OMISSION",
                    "reasons": audit["reasons"],
                    "action_taken": "REVISED_DELTA",
                    "answer": rev_resp,
                    "mode": rev_mode,
                    "edited": rev_resp != orig_ans,
                    "injected_bytes": C.nb(card),
                    "delta_card": card,
                    "quote_verified": True,
                    "delivered_turns": merged_turns,
                    "delivered_session_ids": deliv_sids,
                    "gold_any_hit": bool(gold_set & set(deliv_sids)),
                    "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
                    "usd": round(usd, 8),
                }

    deliv_sids0 = rt.sessions_for_turns(orig_turns)
    gold_set = set(rt.answer_session_ids)
    return {
        "triggered": True,
        "trigger_type": "OMISSION",
        "reasons": audit["reasons"],
        "action_taken": "SILENT_KEEP",
        "answer": orig_ans,
        "mode": orig_mode,
        "edited": False,
        "injected_bytes": 0,
        "delta_card": None,
        "quote_verified": False,
        "watchdog_reason": obj1.get("reason"),
        "delivered_turns": orig_turns,
        "delivered_session_ids": deliv_sids0,
        "gold_any_hit": bool(gold_set & set(deliv_sids0)),
        "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids0)),
        "usd": round(usd, 8),
    }


# --------------------------------------------------------------------------- Live Execution & Resumable Runners
def _make_body(model: str, messages: list[dict], max_tokens: int = 2048, json_object: bool = False) -> dict:
    body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if model == C.DS:
        body["temperature"] = 0
        body["reasoning_effort"] = "low"
    elif model == C.GLM:
        body["max_tokens"] = max(1024, max_tokens)
        body["reasoning_effort"] = "low"
        body["thinking"] = {"type": "enabled"}
    elif model == C.JUDGE:
        body["temperature"] = 0
        body["max_tokens"] = 10
    if json_object and model != C.JUDGE:
        body["response_format"] = {"type": "json_object"}
    return body


def _load_jsonl_map(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["question_id"]] = r
    return out


def run_arm_on_split(
    split_name: str,
    arm: str,
    model: str,
    qids: list[str],
    items_by_id: dict[str, dict],
    ledger: C.Ledger,
    workers: int = C.WORKERS,
    pull_tag_for_wd: str | None = None,
) -> dict[str, dict]:
    """Run one arm (`flat_m0_fts5_16k`, `smash_pull`, or `smash_pull_watchdog`) over `qids` resumably."""
    m_slug = "ds" if model == C.DS else "glm"
    tag = f"{split_name}_{arm}_{m_slug}"
    pred_path = C.RUN_DIR / f"preds_{tag}.jsonl"
    preds = _load_jsonl_map(pred_path)
    pending = [q for q in qids if q not in preds]
    print(f"[{tag}] {len(preds)} cached, {len(pending)} pending", flush=True)

    pull_preds: dict[str, dict] = {}
    if arm == "smash_pull_watchdog":
        assert pull_tag_for_wd, "pull_tag_for_wd required for smash_pull_watchdog"
        pull_preds = _load_jsonl_map(C.RUN_DIR / f"preds_{pull_tag_for_wd}.jsonl")
        missing_pull = [q for q in qids if q not in pull_preds]
        if missing_pull:
            raise RuntimeError(f"Missing {len(missing_pull)} smash_pull rows for {pull_tag_for_wd}")

    if not pending:
        return preds

    ledger.phase = tag
    write_lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _run_one(qid: str) -> dict:
        item = items_by_id[qid]
        with LongMemEvalRuntime(item) as rt:
            if arm == "flat_m0_fts5_16k":
                def _mc(msgs, val):
                    b = _make_body(model, msgs, max_tokens=1536 if model == C.GLM else 512, json_object=False)
                    cp = C.CALLS_DIR / tag / f"{qid}_s0_{C.sha256_hex(json.dumps(b))[:16]}.json"
                    return C.call_llm(b, cache_path=cp, validator=val, ledger=ledger)

                ans, meta = answer_flat_m0_fts5_16k(rt, _mc)
                return {
                    "question_id": qid,
                    "question_type": item["question_type"],
                    "is_abs": "_abs" in qid,
                    "arm": arm,
                    "model": model,
                    "answer": ans,
                    **meta,
                }

            if arm == "smash_pull":
                def _mc(step, msgs, val):
                    b = _make_body(model, msgs, max_tokens=2048 if model == C.GLM else 1024, json_object=True)
                    cp = C.CALLS_DIR / tag / f"{qid}_s{step}_{C.sha256_hex(json.dumps(b))[:16]}.json"
                    return C.call_llm(b, cache_path=cp, validator=val, ledger=ledger)

                ans, meta = answer_smash_pull(rt, _mc)
                return {
                    "question_id": qid,
                    "question_type": item["question_type"],
                    "is_abs": "_abs" in qid,
                    "arm": arm,
                    "model": model,
                    "answer": ans,
                    **meta,
                }

            if arm == "smash_pull_watchdog":
                pr = pull_preds[qid]

                def _mc(subphase, msgs, val):
                    b = _make_body(model, msgs, max_tokens=1536 if model == C.GLM else 512, json_object=True)
                    cp = C.CALLS_DIR / tag / f"{qid}_{subphase}_{C.sha256_hex(json.dumps(b))[:16]}.json"
                    return C.call_llm(b, cache_path=cp, validator=val, ledger=ledger)

                wd_res = run_watchdog_on_probe(rt, pr, _mc)
                return {
                    "question_id": qid,
                    "question_type": item["question_type"],
                    "is_abs": "_abs" in qid,
                    "arm": arm,
                    "model": model,
                    "pull_usd": pr.get("usd", 0.0),
                    "total_usd": round(float(pr.get("usd") or 0.0) + wd_res["usd"], 8),
                    **wd_res,
                }

            raise ValueError(f"Unknown arm: {arm!r}")

    with pred_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one, q): q for q in pending}
        for fut in concurrent.futures.as_completed(futs):
            qid = futs[fut]
            rec = fut.result()
            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                preds[qid] = rec
                done += 1
                if done % 15 == 0 or done == len(pending):
                    print(
                        f"  [{tag}] {done}/{len(pending)} ({time.monotonic() - t0:.1f}s) "
                        f"settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return preds


def judge_predictions(
    split_name: str,
    arm: str,
    model: str,
    qids: list[str],
    items_by_id: dict[str, dict],
    preds: dict[str, dict],
    ledger: C.Ledger,
    workers: int = C.WORKERS,
) -> dict[str, dict]:
    """Judge predictions with the exact official pinned `openai/gpt-4o-2024-08-06` `evaluate_qa.py` judge."""
    m_slug = "ds" if model == C.DS else "glm"
    tag = f"{split_name}_{arm}_{m_slug}"
    grade_path = C.RUN_DIR / f"grades_{tag}.jsonl"
    grades = _load_jsonl_map(grade_path)
    todo = [q for q in qids if q not in grades]
    print(f"[judge {tag}] {len(grades)} cached, {len(todo)} pending", flush=True)
    if not todo:
        return grades

    ledger.phase = f"judge_{tag}"
    write_lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _judge_one(qid: str) -> dict:
        item = items_by_id[qid]
        pred_ans = str(preds[qid]["answer"])
        is_abs = "_abs" in qid
        prompt = C.get_anscheck_prompt(
            item["question_type"],
            item["question"],
            str(item["answer"]),
            pred_ans,
            abstention=is_abs,
        )
        body = _make_body(C.JUDGE, [{"role": "user", "content": prompt}], max_tokens=10, json_object=False)
        cp = C.CALLS_DIR / f"judge_{tag}" / f"{qid}_{C.sha256_hex(prompt)[:16]}.json"
        rec = C.call_llm(body, cache_path=cp, validator=lambda c: None if c.strip() else "empty", ledger=ledger)
        raw = str(rec.get("content") or "").strip()
        label = 1 if "yes" in raw.lower() else 0
        return {
            "question_id": qid,
            "question_type": item["question_type"],
            "is_abs": is_abs,
            "raw": raw[:50],
            "score": label,
            "judge_model": rec["model"],
            "usd": rec.get("usd", 0.0),
        }

    with grade_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_judge_one, q): q for q in todo}
        for fut in concurrent.futures.as_completed(futs):
            qid = futs[fut]
            rec = fut.result()
            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                grades[qid] = rec
                done += 1
                if done % 30 == 0 or done == len(todo):
                    print(
                        f"  [judge {tag}] {done}/{len(todo)} ({time.monotonic() - t0:.1f}s) "
                        f"settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return grades


# --------------------------------------------------------------------------- Aggregation, S->M Retention & Report
def summarize_arm(qids: list[str], preds: dict[str, dict], grades: dict[str, dict]) -> dict:
    n = len(qids)
    scores = {q: int(grades[q]["score"]) for q in qids}
    k = sum(scores.values())
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for q in qids:
        cat = "abstention" if "_abs" in q else grades[q]["question_type"]
        by_cat[cat].append(scores[q])

    cat_summary = {}
    for cat in (*C.QUESTION_TYPES, "abstention"):
        vals = by_cat.get(cat, [])
        if vals:
            ck = sum(vals)
            cn = len(vals)
            cat_summary[C.CAT_ABBREV[cat]] = {
                "category": cat,
                "k": ck,
                "n": cn,
                "acc": round(ck / cn, 4),
                "wilson95": C.wilson_ci(ck, cn),
            }

    gold_any = sum(1 for q in qids if preds[q].get("gold_any_hit"))
    gold_all = sum(1 for q in qids if preds[q].get("gold_all_hit"))
    non_abs = [q for q in qids if "_abs" not in q]
    gold_any_nonabs = sum(1 for q in non_abs if preds[q].get("gold_any_hit"))
    gold_all_nonabs = sum(1 for q in non_abs if preds[q].get("gold_all_hit"))

    out = {
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": C.wilson_ci(k, n),
        "by_category": cat_summary,
        "gold_session_any_recall": round(gold_any / n, 4) if n else 0.0,
        "gold_session_all_recall": round(gold_all / n, 4) if n else 0.0,
        "non_abs_gold_session_any_recall": round(gold_any_nonabs / len(non_abs), 4) if non_abs else 0.0,
        "non_abs_gold_session_all_recall": round(gold_all_nonabs / len(non_abs), 4) if non_abs else 0.0,
        "mean_prompt_tokens": round(sum(preds[q].get("prompt_tokens", 0) for q in qids) / max(1, n), 1),
        "mean_cached_tokens": round(sum(preds[q].get("cached_tokens", 0) for q in qids) / max(1, n), 1),
        "mean_completion_tokens": round(sum(preds[q].get("completion_tokens", 0) for q in qids) / max(1, n), 1),
    }
    if any("triggered" in preds[q] for q in qids):
        trig = sum(1 for q in qids if preds[q].get("triggered"))
        silent = n - trig
        edited = sum(1 for q in qids if preds[q].get("edited"))
        vetoed = sum(1 for q in qids if preds[q].get("action_taken") == "VETO_ABSTAIN")
        delta_rev = sum(1 for q in qids if preds[q].get("action_taken") == "REVISED_DELTA")
        out["watchdog"] = {
            "silent_count": silent,
            "silent_rate": round(silent / max(1, n), 4),
            "triggered_count": trig,
            "trigger_rate": round(trig / max(1, n), 4),
            "edited_count": edited,
            "veto_abstain_count": vetoed,
            "revised_delta_count": delta_rev,
        }
    if any("l1_inline" in preds[q] for q in qids):
        out["l1_inline_rate"] = round(sum(1 for q in qids if preds[q].get("l1_inline")) / max(1, n), 4)
        out["mean_tool_calls"] = round(sum(preds[q].get("tool_calls", 0) for q in qids) / max(1, n), 2)
    return out


def load_lme_s_baseline_scores(qids: list[str]) -> dict[str, dict[str, int]]:
    """Load official `gpt-4o-2024-08-06`-judged LongMemEval-S scores from `runs/official-parity/` (read-only)."""
    qset = set(qids)
    out: dict[str, dict[str, int]] = {}
    files = {
        "lme_s_e2_ds": C.ROOT / "runs" / "official-parity" / "grades_lme500_e2_ds.jsonl",
        "lme_s_opta_ds": C.ROOT / "runs" / "official-parity" / "grades_lme500_opta_ds.jsonl",
        "lme_s_e2_gpt4o": C.ROOT / "runs" / "official-parity" / "grades_lme500_e2_gpt4o.jsonl",
        "lme_s_opta_gpt4o": C.ROOT / "runs" / "official-parity" / "grades_lme500_opta_gpt4o.jsonl",
    }
    for key, p in files.items():
        if p.exists():
            sc: dict[str, int] = {}
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r["question_id"] in qset:
                        sc[r["question_id"]] = int(r["score"])
            out[key] = sc
    return out


def generate_freeze_json(
    splits: dict,
    geom: dict,
    dev_summaries: dict,
    dev_preds_wd: dict[str, dict],
    dev_grades_flat: dict[str, dict],
    dev_grades_pull: dict[str, dict],
    dev_grades_wd: dict[str, dict],
) -> dict:
    """Verify Stage 1 gate and write `experiments/longmemeval-m/freeze.json`."""
    dev_ids = splits["dev_15"]
    false_abs_regressions = [
        q
        for q in dev_ids
        if "_abs" not in q
        and dev_preds_wd[q].get("action_taken") == "VETO_ABSTAIN"
        and int(dev_grades_pull[q]["score"]) == 1
        and int(dev_grades_wd[q]["score"]) == 0
    ]
    acc_flat = dev_summaries["flat_m0_fts5_16k"]["accuracy"]
    acc_pull = dev_summaries["smash_pull"]["accuracy"]
    acc_wd = dev_summaries["smash_pull_watchdog"]["accuracy"]
    gate_pass = (acc_pull > acc_flat) and (acc_wd >= acc_pull) and (len(false_abs_regressions) == 0)

    freeze = {
        "schema": "longmemeval-m-freeze-v1",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "go_main_sha256": C.go_main_sha(),
        "go_main_intact": C.go_main_ok(),
        "code_hashes": {
            "lme_m_core.py": C.sha256_file(C.EXP_DIR / "lme_m_core.py"),
            "lme_m_eval.py": C.sha256_file(C.EXP_DIR / "lme_m_eval.py"),
            "test_lme_m.py": C.sha256_file(C.EXP_DIR / "test_lme_m.py"),
        },
        "data_hashes": {
            "lme_m_135.jsonl": geom["jsonl_sha256"],
            "split_135.json": C.sha256_file(C.SPLIT_FILE),
        },
        "stage1_dev15_gate": {
            "pass": gate_pass,
            "flat_m0_fts5_16k": dev_summaries["flat_m0_fts5_16k"],
            "smash_pull": dev_summaries["smash_pull"],
            "smash_pull_watchdog": dev_summaries["smash_pull_watchdog"],
            "watchdog_false_abstention_regressions": false_abs_regressions,
        },
    }
    (C.EXP_DIR / "freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    return freeze


def build_summary_report(ledger: C.Ledger) -> dict:
    """Build `experiments/longmemeval-m/reports/lme_m_unified_summary.json` from completed artifacts."""
    splits = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    geom = json.loads(C.GEOMETRY_FILE.read_text(encoding="utf-8"))
    freeze = json.loads((C.EXP_DIR / "freeze.json").read_text(encoding="utf-8"))

    holdout_120 = splits["holdout_120"]
    holdout_100 = splits["holdout_100_ids"]
    holdout_ss20 = splits["holdout_ss20_ids"]

    ds_arms = ("flat_m0_fts5_16k", "smash_pull", "smash_pull_watchdog")
    ds_preds = {a: _load_jsonl_map(C.RUN_DIR / f"preds_holdout120_{a}_ds.jsonl") for a in ds_arms}
    ds_grades = {a: _load_jsonl_map(C.RUN_DIR / f"grades_holdout120_{a}_ds.jsonl") for a in ds_arms}

    ds_summary_120 = {a: summarize_arm(holdout_120, ds_preds[a], ds_grades[a]) for a in ds_arms}
    ds_summary_100 = {a: summarize_arm(holdout_100, ds_preds[a], ds_grades[a]) for a in ds_arms}
    ds_summary_ss20 = {a: summarize_arm(holdout_ss20, ds_preds[a], ds_grades[a]) for a in ds_arms}

    ds_scores = {a: {q: int(ds_grades[a][q]["score"]) for q in holdout_120} for a in ds_arms}
    ds_paired = {
        "smash_pull_vs_flat_120": {
            "mcnemar": C.paired_mcnemar(ds_scores["smash_pull"], ds_scores["flat_m0_fts5_16k"]),
            "bootstrap": C.paired_bootstrap_ci(ds_scores["smash_pull"], ds_scores["flat_m0_fts5_16k"]),
        },
        "smash_pull_watchdog_vs_flat_120": {
            "mcnemar": C.paired_mcnemar(ds_scores["smash_pull_watchdog"], ds_scores["flat_m0_fts5_16k"]),
            "bootstrap": C.paired_bootstrap_ci(ds_scores["smash_pull_watchdog"], ds_scores["flat_m0_fts5_16k"]),
        },
        "smash_pull_watchdog_vs_smash_pull_120": {
            "mcnemar": C.paired_mcnemar(ds_scores["smash_pull_watchdog"], ds_scores["smash_pull"]),
            "bootstrap": C.paired_bootstrap_ci(ds_scores["smash_pull_watchdog"], ds_scores["smash_pull"]),
        },
    }

    # Exact 100-question LongMemEval-S (115K) vs LongMemEval-M (1.5M) retention comparison
    lme_s_100 = load_lme_s_baseline_scores(holdout_100)
    lme_s_120 = load_lme_s_baseline_scores(holdout_120)
    s_vs_m_100: dict[str, dict] = {}
    if "lme_s_e2_ds" in lme_s_100:
        s_e2_100 = lme_s_100["lme_s_e2_ds"]
        s_e2_k = sum(s_e2_100[q] for q in holdout_100)
        s_vs_m_100["lme_s_e2_ds_100"] = {
            "n": 100,
            "correct": s_e2_k,
            "accuracy": round(s_e2_k / 100, 4),
            "wilson95": C.wilson_ci(s_e2_k, 100),
            "note": "LongMemEval-S (~40 sessions, ~115K tokens) E2 + paid embeddings",
        }
        for arm in ds_arms:
            m_100_scores = {q: int(ds_grades[arm][q]["score"]) for q in holdout_100}
            m_acc = sum(m_100_scores.values()) / 100.0
            s_acc = s_e2_k / 100.0
            s_vs_m_100[f"{arm}_ds_vs_lme_s_e2_ds_100"] = {
                "lme_m_acc": round(m_acc, 4),
                "lme_s_acc": round(s_acc, 4),
                "retention_ratio": round(m_acc / s_acc, 4) if s_acc > 0 else 0.0,
                "delta_pp": round(100.0 * (m_acc - s_acc), 2),
                "mcnemar": C.paired_mcnemar(m_100_scores, s_e2_100),
                "bootstrap": C.paired_bootstrap_ci(m_100_scores, s_e2_100),
            }
    if "lme_s_e2_ds" in lme_s_120:
        s_e2_120 = lme_s_120["lme_s_e2_ds"]
        s_e2_120_k = sum(s_e2_120[q] for q in holdout_120)
        s_vs_m_100["lme_s_e2_ds_120"] = {
            "n": 120,
            "correct": s_e2_120_k,
            "accuracy": round(s_e2_120_k / 120, 4),
            "wilson95": C.wilson_ci(s_e2_120_k, 120),
        }

    # Check GLM-5.3-Flash slice/full evaluation if present
    glm_section: dict = {}
    glm_flat_p = C.RUN_DIR / "preds_holdout120_flat_m0_fts5_16k_glm.jsonl"
    glm_wd_p = C.RUN_DIR / "preds_holdout120_smash_pull_watchdog_glm.jsonl"
    glm_flat_g = C.RUN_DIR / "grades_holdout120_flat_m0_fts5_16k_glm.jsonl"
    glm_wd_g = C.RUN_DIR / "grades_holdout120_smash_pull_watchdog_glm.jsonl"
    if glm_flat_p.exists() and glm_wd_p.exists() and glm_flat_g.exists() and glm_wd_g.exists():
        gp_flat = _load_jsonl_map(glm_flat_p)
        gp_wd = _load_jsonl_map(glm_wd_p)
        gg_flat = _load_jsonl_map(glm_flat_g)
        gg_wd = _load_jsonl_map(glm_wd_g)
        glm_qids = [q for q in holdout_120 if q in gg_flat and q in gg_wd]
        if glm_qids:
            gf_sc = {q: int(gg_flat[q]["score"]) for q in glm_qids}
            gw_sc = {q: int(gg_wd[q]["score"]) for q in glm_qids}
            glm_section = {
                "model": C.GLM,
                "n": len(glm_qids),
                "flat_m0_fts5_16k": summarize_arm(glm_qids, gp_flat, gg_flat),
                "smash_pull_watchdog": summarize_arm(glm_qids, gp_wd, gg_wd),
                "paired": {
                    "mcnemar": C.paired_mcnemar(gw_sc, gf_sc),
                    "bootstrap": C.paired_bootstrap_ci(gw_sc, gf_sc),
                },
            }

    summary = {
        "experiment": "LongMemEval-M (~500 sessions, ~1.5M tokens) Zero-Embedding $0-Write SMASH",
        "version": VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "go_main_sha256": C.go_main_sha(),
        "go_main_intact": C.go_main_ok(),
        "judge_model": C.JUDGE,
        "zero_embeddings": True,
        "write_time_llm_usd": 0.0,
        "corpus_geometry": geom,
        "splits": {
            "dev_15_n": len(splits["dev_15"]),
            "holdout_120_n": len(holdout_120),
            "holdout_100_n": len(holdout_100),
            "holdout_ss20_n": len(holdout_ss20),
            "dev_15_breakdown": splits["dev_15_breakdown"],
            "holdout_120_breakdown": splits["holdout_120_breakdown"],
        },
        "stage1_dev15": freeze["stage1_dev15_gate"],
        "stage2_holdout120_deepseek": {
            "model": C.DS,
            "overall_120": ds_summary_120,
            "heldout_subset_100": ds_summary_100,
            "unseen_single_session_20": ds_summary_ss20,
            "paired_tests_120": ds_paired,
        },
        "lme_s_vs_lme_m_retention": s_vs_m_100,
        "stage2_glm53_flash": glm_section,
        "spend_ledger": ledger.spend_summary(),
    }
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.REPORT_DIR / "lme_m_unified_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- CLI Entrypoint
def _stratified_60_slice(splits: dict) -> list[str]:
    """Deterministic stratified 60-Q subset of `holdout_120` if budget requires 60 instead of 120."""
    import random
    items = C.load_lme_m_items()
    rng = random.Random(C.SPLIT_SEED + 1)
    by_cat: dict[str, list[str]] = collections.defaultdict(list)
    for q in splits["holdout_120"]:
        cat = "abstention" if "_abs" in q else items[q]["question_type"]
        by_cat[cat].append(q)
    quotas = {
        "knowledge-update": 15,
        "temporal-reasoning": 15,
        "multi-session": 11,
        "abstention": 9,
        "single-session-user": 4,
        "single-session-assistant": 3,
        "single-session-preference": 3,
    }
    picked: list[str] = []
    for cat, k in quotas.items():
        cands = sorted(by_cat[cat])
        picked.extend(sorted(rng.sample(cands, k)))
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LongMemEval-M 1.5M-Token Zero-Embedding SMASH Evaluator")
    ap.add_argument("cmd", choices=["extract", "stage1-dev", "stage2-holdout", "stage2-glm", "report"])
    ap.add_argument("--live", action="store_true", help="Enable live Magpie API calls (default is $0 dry mode)")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    ap.add_argument("--glm-n", type=int, default=120, choices=[60, 120], help="GLM slice size (60 or 120)")
    args = ap.parse_args(argv)

    assert C.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {C.go_main_sha()}"
    ledger = C.Ledger(path=C.LEDGER_PATH, cap=C.CODE_CAP, dry=not args.live)

    if args.cmd == "extract":
        geom = C.stream_extract_lme_m()
        print(json.dumps(geom, indent=2))
        return 0

    if not C.SUBSET_JSONL.exists() or not C.SPLIT_FILE.exists():
        raise SystemExit("Run `extract` first to stream-extract runs/longmemeval-m/lme_m_135.jsonl.")

    splits = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    geom = json.loads(C.GEOMETRY_FILE.read_text(encoding="utf-8"))
    items = C.load_lme_m_items()

    if args.cmd == "stage1-dev":
        dev_ids = splits["dev_15"]
        p_flat = run_arm_on_split("dev15", "flat_m0_fts5_16k", C.DS, dev_ids, items, ledger, workers=args.workers)
        p_pull = run_arm_on_split("dev15", "smash_pull", C.DS, dev_ids, items, ledger, workers=args.workers)
        p_wd = run_arm_on_split(
            "dev15", "smash_pull_watchdog", C.DS, dev_ids, items, ledger, workers=args.workers,
            pull_tag_for_wd="dev15_smash_pull_ds",
        )
        g_flat = judge_predictions("dev15", "flat_m0_fts5_16k", C.DS, dev_ids, items, p_flat, ledger, workers=args.workers)
        g_pull = judge_predictions("dev15", "smash_pull", C.DS, dev_ids, items, p_pull, ledger, workers=args.workers)
        g_wd = judge_predictions("dev15", "smash_pull_watchdog", C.DS, dev_ids, items, p_wd, ledger, workers=args.workers)

        dev_sums = {
            "flat_m0_fts5_16k": summarize_arm(dev_ids, p_flat, g_flat),
            "smash_pull": summarize_arm(dev_ids, p_pull, g_pull),
            "smash_pull_watchdog": summarize_arm(dev_ids, p_wd, g_wd),
        }
        freeze = generate_freeze_json(splits, geom, dev_sums, p_wd, g_flat, g_pull, g_wd)
        print(json.dumps(freeze, indent=2))
        return 0 if freeze["stage1_dev15_gate"]["pass"] else 2

    if args.cmd == "stage2-holdout":
        freeze_path = C.EXP_DIR / "freeze.json"
        if not freeze_path.exists():
            raise SystemExit("Run `stage1-dev --live` and freeze before `stage2-holdout`.")
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if not freeze["stage1_dev15_gate"]["pass"]:
            raise SystemExit("Stage 1 dev_15 gate did not pass; inspect freeze.json before Stage 2.")
        h_ids = splits["holdout_120"]
        p_flat = run_arm_on_split("holdout120", "flat_m0_fts5_16k", C.DS, h_ids, items, ledger, workers=args.workers)
        p_pull = run_arm_on_split("holdout120", "smash_pull", C.DS, h_ids, items, ledger, workers=args.workers)
        p_wd = run_arm_on_split(
            "holdout120", "smash_pull_watchdog", C.DS, h_ids, items, ledger, workers=args.workers,
            pull_tag_for_wd="holdout120_smash_pull_ds",
        )
        judge_predictions("holdout120", "flat_m0_fts5_16k", C.DS, h_ids, items, p_flat, ledger, workers=args.workers)
        judge_predictions("holdout120", "smash_pull", C.DS, h_ids, items, p_pull, ledger, workers=args.workers)
        judge_predictions("holdout120", "smash_pull_watchdog", C.DS, h_ids, items, p_wd, ledger, workers=args.workers)
        print("Stage 2 DeepSeek holdout_120 complete. Spend:", json.dumps(ledger.spend_summary()))
        return 0

    if args.cmd == "stage2-glm":
        freeze_path = C.EXP_DIR / "freeze.json"
        if not freeze_path.exists():
            raise SystemExit("Run `stage1-dev --live` first.")
        glm_ids = splits["holdout_120"] if args.glm_n == 120 else _stratified_60_slice(splits)
        p_flat = run_arm_on_split("holdout120", "flat_m0_fts5_16k", C.GLM, glm_ids, items, ledger, workers=args.workers)
        p_pull = run_arm_on_split("holdout120", "smash_pull", C.GLM, glm_ids, items, ledger, workers=args.workers)
        p_wd = run_arm_on_split(
            "holdout120", "smash_pull_watchdog", C.GLM, glm_ids, items, ledger, workers=args.workers,
            pull_tag_for_wd="holdout120_smash_pull_glm",
        )
        judge_predictions("holdout120", "flat_m0_fts5_16k", C.GLM, glm_ids, items, p_flat, ledger, workers=args.workers)
        judge_predictions("holdout120", "smash_pull_watchdog", C.GLM, glm_ids, items, p_wd, ledger, workers=args.workers)
        print("Stage 2 GLM-5.3-Flash complete. Spend:", json.dumps(ledger.spend_summary()))
        return 0

    if args.cmd == "report":
        summary = build_summary_report(ledger)
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
