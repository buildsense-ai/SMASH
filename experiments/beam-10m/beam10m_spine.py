"""$0-Write-Time-LLM, Zero-Embedding Deterministic Segmented-L2 Hypergraph Spine (D_det)
+ Turn-Atomic SQLite FTS5 M0 Pull Runtime for BEAM-10M.

Architecture H = (M0, E, D_det):
- M0: Lossless SQLite FTS5 substrate over all turns (`user`, `asst`, `b_num`, `ti`, `_norm_u` unit-split).
- D_det: Mechanical 2-level chronological Spine (`E01..E20` Macro-Epochs -> `B1..B100` Batches -> `S001..S500`
  L1 sub-blocks), built via corpus TF-IDF + verbatim entity/quote/number extraction ($0 LLM, 0 embeddings).
- Step-0 SPINE FRAME fits cleanly in <= 28 KB and is 100% byte-identical across all 20 probes of a
  conversation for maximum KV-cache reuse.
- Tools: `browse_spine`, `list_matching_sessions`, `search_m0`, `read_turns`, `scan_timeline`, `date_diff`.
"""
from __future__ import annotations

import bisect
import calendar
import collections
import datetime as dt
import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Callable

from . import beam10m_core as BC

SPINE_VERSION = "smash-beam10m-det-v2"

SPINE_FRAME_MAX_BYTES = 28_000
PAGE_TURNS = 24_000
CHUNK_OVER = 48_000
CHUNK_SIZE = 24_000
SCAN_BUDGET = 32_000
BROWSE_BUDGET = 24_000
LIST_SESS_BUDGET = 28_000
SEARCH_M0_TOP = 16
FRAME_K = 6
FRAME_SNIP = 300
PREVIEW_BYTES = 250
MAX_TOOL_ROUNDS = 7

YOU_ASST_RE = re.compile(
    r"\b(?:how|what|why) did you\b|\byou (?:recommend|suggest|organiz|structur|propos|introduc)",
    re.I,
)
UNIT_SPLIT_RE = re.compile(r"(\d)([A-Za-z]{1,6})\b")

TOOLS = frozenset(
    {
        "browse_spine",
        "list_matching_sessions",
        "search_m0",
        "read_turns",
        "scan_timeline",
        "scan_m0_timeline",
        "date_diff",
    }
)
ACTIONS = TOOLS | {"final"}

_STOP = frozenset(
    "the a an and or of to in on for with my i me you your was were is are did do does what when where which who "
    "how why that this it at by from as be been have has had about any there their they we our can could should "
    "would will into than then also just more most some such only over after before during between".split()
)
_TECH_2CHAR = frozenset({"ms", "ui", "ci", "cd", "db", "rl", "qa", "go", "js", "py", "ts", "io", "os", "ip", "id"})

_STOP_SPINE = _STOP | frozenset(
    "im ive id ill dont doesnt didnt cant wont youre youve theyve were weve lets heres thats whats "
    "trying want need help like make using used use work working worked project projects system systems "
    "issue issues problem problems error errors setup code data process time step steps way sure figure "
    "get set implement implementing implementation optimize optimizing optimization improve improving "
    "improvement handle handling ensure ensuring manage managing build building create creating design "
    "designing test testing check checking look looking currently specific specifically different various "
    "multiple new good best great thanks thank please however example hello hi sorry got let yes no "
    "here there then when where while but if so because since though although maybe perhaps really "
    "actually basically essentially pretty quite bit lot thing things stuff something anything everything".split()
)

_SENT_START_SKIP = frozenset(
    "Let Got No Yes Here But Then Do So If When What Why How Maybe Also Still First Next Finally "
    "However Meanwhile Instead Actually Basically Essentially Overall Anyway Thanks Thank Please Hello "
    "January February March April May June July August September October November December".split()
)

_GENERIC_Q_WORDS = frozenset(
    {
        "say", "said", "mention", "mentioned", "first", "start", "starting", "started", "entire",
        "long", "much", "many", "two", "three", "four", "five", "times", "time", "project", "projects",
        "using", "used", "use", "describe", "described", "outline", "outlined", "confirm", "confirmed",
        "share", "shared", "provide", "provided", "tell", "give", "given", "specific", "specifically",
        "exact", "exactly", "initial", "initially", "current", "currently", "latest", "across", "total",
        "different", "distinct", "session", "sessions", "chat", "chats", "message", "messages",
        "request", "requests", "queries", "query", "approach", "approaches", "set", "sets", "made",
        "make", "making", "work", "working", "worked", "chose", "choose", "choosing", "chosen",
        "select", "selected", "selecting", "consider", "considered", "considering", "decide", "decided",
        "decision", "plan", "planned", "planning", "implement", "implemented", "implementing",
        "implementation", "implementations", "include", "included", "including", "includes", "contain",
        "contains", "detail", "details", "detailed", "information", "support", "organize", "organized",
        "demonstrate", "comparisons", "comparison", "compare", "improved", "improve", "improvements",
        "improvement",
    }
)

_MON = {m[:3]: i for m, i in BC.MONTHS.items()}
_MON_RE = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)"
)
_D1 = re.compile(_MON_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?")
_D2 = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON_RE + r"\b\.?(?:,?\s+(\d{4}))?")
_D3 = re.compile(r"\b(20\d\d|19\d\d)-(\d{2})-(\d{2})\b")

# Clean entity/phrase regex: avoid apostrophe contractions like I'm ... 'Here
_BACKTICK_RE = re.compile(r"`([A-Za-z0-9_.:/ +-]{2,40})`")
_QUOTED_RE = re.compile(r"(?:^|[\s(\[:,])'([A-Za-z0-9][A-Za-z0-9_.:/ +-]{2,40})'(?=$|[\s).,;:!?\]])")
_DQUOTED_RE = re.compile(r'"([A-Za-z0-9][A-Za-z0-9_.:/ +-]{2,40})"')
_PROPER_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*(?:\s+[A-Z0-9][A-Za-z0-9_.-]*){0,2})\b"
)
_NUM_UNIT_RE = re.compile(
    r"\b([A-Za-z]+[-_./]\d+[A-Za-z0-9._-]*|\d+(?:,\d{3})*(?:\.\d+)?[KkMmGgTt%]?"
    r"(?:\s*(?:ms|fps|GB|MB|TB|docs|documents|queries|points|tasks|errors|records))?)\b"
)


SYSTEM_10M_PULL = """You answer a user's question about their ~10M-token history of 100 chronological chat sessions (B1..B100) with an assistant.
You are given:
1. SPINE FRAME (D_det): 20 deterministic Macro-Epochs (E01..E20) and all 100 session batches (B1..B100) with exact dates, turn ranges, and verbatim top entities/versions/error names (no lossy LLM merging).
2. QUESTION FRAME: batch-diversified top-6 M0 turns matching the question, a `Matching batches` list, and top candidate `STANDING INSTRUCTIONS` from M0.
The verbatim chat log (M0) is the sole truth. Answer from verified M0 turns first and put tangential context from other sessions in one parenthetical, unless the question asks for a cross-session count/comparison/summary/ordering.
Reply with ONE JSON object per step. You MUST call at least one verification tool before emitting "final" (action="final" is disallowed at step 0). Tools (at most 7 tool steps, then you must answer):
- {"action": "browse_spine", "epoch": null | "E01", "batch": null | <int>, "batch_range": null | [b_lo, b_hi], "query": null | "<keywords>"} -> deterministic L1 sub-session index (S001..S500) showing distinct subplans, turn ranges, and opening anchors inside any epoch/batch/query without summary collision.
- {"action": "list_matching_sessions", "query": "<keywords>", "scope": "user" (default) | "all", "batch_range": null | [b_lo, b_hi]} -> chronological index of EVERY batch B1..B100 matching the query with hit counts, top turn_indices, and snippets (prevents missing later updates or multi-session subplans!).
- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "all", "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> top 16 matching M0 turns with centered previews (matched_in: user | asst_only).
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>"} -> whole verbatim turns (User + Assistant), 24,000 B/page; pass cursor for next page. Request up to 6 turns per call.
- {"action": "scan_timeline", "query": null | "<keywords>", "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> batch-stratified user turns across B1..B100 or batch_range (<= 32 KB).
- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.
Answer: {"action": "final", "mode": "direct" | "chronological_update" | "contradiction" | "abstain" | "ordered_list",
         "asks": "past_user_fact" | "other", "supporting_chat_ids": [<int>, ...], "response": "<answer to the user>"}
"asks" is "past_user_fact" when asking for a fact, detail, date, number, event, person, or reason from the user's past, and "other" for advice, how-to, instructions, summaries, and orderings. Rules:
A. Past facts about the user: verify in M0 via read_turns! NEVER stop after reading only 1 turn from QUESTION FRAME when `Matching batches` spans multiple batches: projects evolve across B1..B100 (early B1/B61/B71 values are often updated or specialized in later batches). Always call `list_matching_sessions` or `search_m0` for the core entity/metric and read_turns across distinct matching batches (especially exact-context and latest batches) before concluding!
   What User says or confirms is a fact; an Assistant suggestion is not unless the user adopted it. If the question presupposes a detail (a named event, meeting/agenda, personal qualifications/background, rationale/criteria, how/why one thing led to another, or a sub-feature's feedback/debugging steps) and no User turn states that detail itself (chat dates, bare job titles, or generic Assistant advice are NOT it), use mode "abstain" and emit ONLY that single sentence: "Based on the provided chat, there is no information related to <the full detail asked>." (plus any triggered standing format rule).
   For temporal intervals, date each event by its event date (or first-set date); run date_diff on both; if rescheduled, state the primary interval first and the alternate-anchor interval in one parenthetical.
B. Advice, how-to, preferences, and multi-session counts/summaries:
   - Check `STANDING INSTRUCTIONS` in QUESTION FRAME (and `search_m0` if needed); visibly apply every matching rule (e.g. latency numbers/timing metrics, source refs, percentages) in ALL modes!
   - For advice/how-to (`preference_following` / `instruction_following`), incorporate the user's exact numbers, rates, tools, and counts from matching M0 turns (e.g., exact hourly prices like $0.11/hour and counts like 500 instances) rather than inventing generic placeholder examples.
   - For multi-session counts/comparisons (`combining`, `across`, `in total`), use `SPINE FRAME`, `browse_spine`, and `list_matching_sessions` to identify ALL qualifying batches/epochs (scoping strictly to the asked topic/module rather than lumping unrelated modules from other epochs) and `read_turns` on each distinct batch.
   - For date-bounded summaries (`B_lo..B_hi`), use mode="direct" (NEVER ordered_list for summaries!), call `scan_timeline(query="<topic keywords>", batch_range=[B_lo, B_hi])` AND `read_turns` across early, middle, and late thirds of `[B_lo, B_hi]` so every phase and technical mechanism is covered verbatim.
C. Knowledge updates & contradictions: For current value of one named item that changed, give latest value and old -> current (`mode="chronological_update"`). On direct "Have I / Did I ...?" contradiction questions where a User turn claims "never" doing X against turns showing X, use `mode="contradiction"`, cite dates/turns for both, state which is backed by implementation evidence, and end with "Could you clarify which statement is correct?".
D. Ordering questions ("in order", "Mention ONLY N items"): map the exact date range from SPINE FRAME to `[B_lo, B_hi]`; NEVER call `scan_timeline` with `query=None`—ALWAYS pass specific topic keywords in `query=...` with `batch_range=[B_lo, B_hi]` AND check `list_matching_sessions` + `read_turns` across early, middle, and late batches of `[B_lo, B_hi]`. Set `mode="ordered_list"`; output EXACTLY N plain lines in chronological order from start to end of the range. Keep each line crisp (8-15 words) naming ONE stage/topic and its primary mechanism/version cleanly (no numbering, no preamble, no cramming unrelated details).
Multi-fact questions (lists, counts, comparisons, orderings, summaries): put a "checklist" field BEFORE "response" listing each in-scope item {"turn": <int>, "event_date": "<date or null>", "fact": "<short>"} from turns you read, then include every in-scope item in "response"."""

FORCE_FINAL = (
    'Tool budget reached. Return ONLY one JSON object with "action": "final", "mode", '
    '"supporting_chat_ids" and "response", following all rules.'
)


# --------------------------------------------------------------------------- Tokenization, Dates & Turn Rendering
def turn_date(t: dict) -> str:
    return t.get("real_date") or t["iso_date"]


def _norm_u(s: str) -> str:
    ex = [f"{m.group(1)} {m.group(2)}" for m in UNIT_SPLIT_RE.finditer(s)]
    return (s + " " + " ".join(ex)) if ex else s


def _tiered_toks(query: str, max_terms: int = 16) -> list[str]:
    raw = [w for w in re.findall(r"[a-z0-9]+", _norm_u(str(query or "")).lower()) if len(w) >= 2]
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
    s = dt.date.fromisoformat(session_iso)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(mon: str, day: str, year: str | None, raw: str) -> None:
        m, d = _MON[mon[:3].lower()], int(day)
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
    return out[:8]


def turn_head(t: dict) -> str:
    sd = turn_date(t)
    ev = event_dates(BC.SYNTH_MARKER_RE.sub("", t["user_text"]), sd)
    evs = ", ".join(f'{iso} ("{raw}")' for iso, raw in ev) if ev else "none"
    return (
        f"[Turn {t['turn_idx']} | Batch {t['batch_num']} | session_date: {sd} ({t['time_anchor']}) | "
        f"ChatIDs: {','.join(map(str, t['msg_ids']))} | event_dates: {evs}]"
    )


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
    if BC.nb(text) <= n_bytes:
        return text
    an = match_anchors(text, _tiered_toks(query, max_terms=24), dates)
    if not an:
        return BC.clip_utf8(text, n_bytes)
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
    return pre + BC.clip_utf8(body, max(1, n_bytes - BC.nb(pre)))


def matched_in(t: dict, query: str) -> str:
    terms = _tiered_toks(query, max_terms=24)
    u = _norm_u(BC.SYNTH_MARKER_RE.sub("", t["user_text"])).lower()
    return "user" if any(_hit(w, x) for w in re.findall(r"[a-z0-9]+", u) for x in terms) else "asst_only"


def render_turn(t: dict) -> str:
    u_txt = BC.SYNTH_MARKER_RE.sub("", t["user_text"])
    body = f"User: {u_txt}" if u_txt else ""
    if t["asst_text"]:
        body += ("\n" if body else "") + f"Assistant: {t['asst_text']}"
    return f"{turn_head(t)}\n{body}"


def date_diff(d1: str, d2: str) -> str:
    try:
        a, b = dt.date.fromisoformat(str(d1).strip()[:10]), dt.date.fromisoformat(str(d2).strip()[:10])
    except ValueError:
        return "date_diff error: give both dates as YYYY-MM-DD."
    lo, hi = sorted((a, b))
    days = (hi - lo).days
    months = (hi.year - lo.year) * 12 + hi.month - lo.month
    if hi.day < lo.day:
        months -= 1
    ay, am = lo.year + (lo.month - 1 + months) // 12, (lo.month - 1 + months) % 12 + 1
    anchor = dt.date(ay, am, min(lo.day, calendar.monthrange(ay, am)[1]))
    rem = (hi - anchor).days
    sign = "" if b >= a else " (d2 is before d1)"
    return (
        f"{a.isoformat()} ({a:%A}) -> {b.isoformat()} ({b:%A}){sign}: {days} days = {days // 7} weeks {days % 7} days; "
        f"calendar: {months} months {rem} days"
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


def _parse_epoch_id(ep) -> int | None:
    if ep in (None, "", False):
        return None
    m = re.fullmatch(r"\s*[Ee]?0*(\d+)\s*", str(ep))
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------- $0 Deterministic Spine Extractor
def _extract_spine_candidates(text: str) -> list[str]:
    clean = BC.SYNTH_MARKER_RE.sub("", text)
    prose = re.sub(r"```[\s\S]*?```", " ", clean)
    cands: list[str] = []

    for rx in (_BACKTICK_RE, _QUOTED_RE, _DQUOTED_RE):
        for m in rx.finditer(prose):
            val = " ".join(m.group(1).split()).strip(".,;:!?")
            if 2 <= len(val) <= 42 and val.lower() not in _STOP_SPINE and "." not in val.replace(".py", "").replace(".js", "").replace(".csv", ""):
                cands.append(val)

    for m in _PROPER_RE.finditer(prose):
        val = " ".join(m.group(1).split())
        if not val or len(val) < 2 or len(val) > 40:
            continue
        if val in _SENT_START_SKIP or val.lower() in _STOP_SPINE:
            continue
        # Drop single-word capitalized sentence starters like "Here", "When", "After"
        parts = val.split()
        if len(parts) == 1 and val in _SENT_START_SKIP:
            continue
        if parts[0] in _SENT_START_SKIP and len(parts) > 1:
            val = " ".join(parts[1:])
        if val.lower() not in _STOP_SPINE and len(val) >= 2:
            cands.append(val)

    for m in _NUM_UNIT_RE.finditer(prose):
        val = " ".join(m.group(1).split())
        if re.fullmatch(r"\d+", val) and len(val) < 3:
            continue
        if 2 <= len(val) <= 32 and val.lower() not in _STOP_SPINE:
            cands.append(val)

    for w in re.findall(r"[a-z][a-z0-9_-]{3,28}", prose.lower()):
        if w not in _STOP_SPINE:
            cands.append(w)
    return cands


def _top_tfidf_terms(
    tf: collections.Counter,
    df: collections.Counter,
    n_docs: int,
    k: int,
) -> list[str]:
    by_low: dict[str, tuple[float, str]] = {}
    for cand, cnt in tf.items():
        cl = cand.lower()
        d = df.get(cl, 1)
        if d >= n_docs and cnt < 3:
            continue
        idf = math.log((n_docs + 1.0) / (d + 0.5))
        is_special = any(ch.isupper() for ch in cand) or " " in cand or "." in cand or any(ch.isdigit() for ch in cand)
        boost = 1.65 if is_special else 1.0
        sc = cnt * idf * boost
        cand_key = (sc, any(ch.isupper() for ch in cand), len(cand), cand)
        if cl not in by_low or cand_key > (by_low[cl][0], any(ch.isupper() for ch in by_low[cl][1]), len(by_low[cl][1]), by_low[cl][1]):
            by_low[cl] = (sc, cand)
    ranked = [v[1] for v in sorted(by_low.values(), key=lambda x: (-x[0], -len(x[1]), x[1]))]
    # Avoid near-duplicate substrings (e.g. keep "Milvus 2.3.0" over redundant "Milvus" if space is tight)
    chosen: list[str] = []
    chosen_low: list[str] = []
    for item in ranked:
        il = item.lower()
        if any(il == prev or (len(il) >= 4 and il in prev.split()) for prev in chosen_low):
            continue
        chosen.append(item)
        chosen_low.append(il)
        if len(chosen) >= k:
            break
    return chosen


def build_deterministic_spine(m0: dict, subblocks_per_batch: int = 5, n_epochs_target: int = 20) -> dict:
    """Construct $0-write Deterministic Segmented-L2 Hypergraph Spine D_det."""
    batches = m0["batches"]
    turns = m0["turns"]
    n_b = len(batches)

    # 1) Partition each batch into contiguous L1 sub-blocks (~500 L1 nodes across 100 batches)
    l1_nodes: list[dict] = []
    b_to_l1: dict[int, list[dict]] = collections.defaultdict(list)
    b_tf: list[collections.Counter] = []
    df_b: collections.Counter = collections.Counter()

    s_counter = 0
    for b in batches:
        bn = b["batch_num"]
        tis = b["turn_indices"]
        tf_batch = collections.Counter()
        seen_batch: set[str] = set()

        k_parts = min(subblocks_per_batch, max(1, len(tis)))
        # Even contiguous partition of tis into k_parts
        for p_idx in range(k_parts):
            lo = (p_idx * len(tis)) // k_parts
            hi = ((p_idx + 1) * len(tis)) // k_parts
            sub_tis = tis[lo:hi]
            if not sub_tis:
                continue
            s_counter += 1
            sid = f"S{s_counter:03d}"
            tf_sub = collections.Counter()
            for ti in sub_tis:
                cands = _extract_spine_candidates(turns[ti]["user_text"])
                for c in sorted(set(cands)):
                    tf_sub[c] += 1
                    tf_batch[c] += 1
                    seen_batch.add(c.lower())
            anchor_txt = " ".join(BC.SYNTH_MARKER_RE.sub("", turns[sub_tis[0]]["user_text"]).split())
            node = {
                "sid": sid,
                "batch_num": bn,
                "date": b["real_date"],
                "turn_lo": sub_tis[0],
                "turn_hi": sub_tis[-1],
                "n_turns": len(sub_tis),
                "turn_indices": sub_tis,
                "tf": tf_sub,
                "anchor": BC.clip_utf8(anchor_txt, 140),
            }
            l1_nodes.append(node)
            b_to_l1[bn].append(node)

        for cl in seen_batch:
            df_b[cl] += 1
        b_tf.append(tf_batch)

    # Compute top keywords for every L1 node and every Batch
    for node in l1_nodes:
        node["keywords"] = _top_tfidf_terms(node["tf"], df_b, max(1, n_b), k=8)
        del node["tf"]

    batch_cards: dict[int, dict] = {}
    for idx, b in enumerate(batches):
        bn = b["batch_num"]
        s_list = b_to_l1[bn]
        s_lo = s_list[0]["sid"] if s_list else "S?"
        s_hi = s_list[-1]["sid"] if s_list else "S?"
        tis = b["turn_indices"]
        batch_cards[bn] = {
            "batch_num": bn,
            "date": b["real_date"],
            "time_anchor": b["time_anchor"],
            "s_range": f"{s_lo}..{s_hi}",
            "turn_lo": tis[0] if tis else 0,
            "turn_hi": tis[-1] if tis else 0,
            "n_turns": len(tis),
            "keywords": _top_tfidf_terms(b_tf[idx], df_b, max(1, n_b), k=9),
        }

    # 2) Partition batches chronologically into ~20 Macro-Epochs (E01..E20)
    per_epoch = max(1, math.ceil(n_b / max(1, n_epochs_target)))
    epochs: list[dict] = []
    for e_i in range(0, n_b, per_epoch):
        b_slice = batches[e_i : e_i + per_epoch]
        e_num = len(epochs) + 1
        e_id = f"E{e_num:02d}"
        e_tf = collections.Counter()
        for b in b_slice:
            e_tf.update(b_tf[b["batch_num"] - 1])
        first_bc = batch_cards[b_slice[0]["batch_num"]]
        last_bc = batch_cards[b_slice[-1]["batch_num"]]
        epochs.append(
            {
                "epoch_id": e_id,
                "epoch_num": e_num,
                "batch_lo": b_slice[0]["batch_num"],
                "batch_hi": b_slice[-1]["batch_num"],
                "date_lo": first_bc["date"],
                "date_hi": last_bc["date"],
                "s_lo": first_bc["s_range"].split("..")[0],
                "s_hi": last_bc["s_range"].split("..")[-1],
                "turn_lo": first_bc["turn_lo"],
                "turn_hi": last_bc["turn_hi"],
                "n_turns": sum(batch_cards[b["batch_num"]]["n_turns"] for b in b_slice),
                "keywords": _top_tfidf_terms(e_tf, df_b, max(1, n_b), k=10),
                "batch_nums": [b["batch_num"] for b in b_slice],
            }
        )

    # 3) Render SPINE FRAME cleanly within SPINE_FRAME_MAX_BYTES (100% deterministic & prefix-stable)
    def render_frame(e_kw_k: int, b_kw_k: int) -> str:
        hdr = (
            f"=== DETERMINISTIC L2 HYPERGRAPH SPINE (D_det: {len(epochs)} Macro-Epochs, "
            f"{n_b} Sessions B1..B{n_b}, {len(l1_nodes)} L1 Nodes; $0-write, 0% LLM merge) ==="
        )
        out_lines = [hdr]
        for ep in epochs:
            out_lines.append(
                f"## {ep['epoch_id']} [B{ep['batch_lo']}..B{ep['batch_hi']} | {ep['s_lo']}..{ep['s_hi']} | "
                f"{ep['date_lo']}..{ep['date_hi']} | T{ep['turn_lo']}..T{ep['turn_hi']} ({ep['n_turns']}t)] "
                f"Key: {', '.join(ep['keywords'][:e_kw_k])}"
            )
            for bn in ep["batch_nums"]:
                bc = batch_cards[bn]
                out_lines.append(
                    f"- B{bn} ({bc['date']}, T{bc['turn_lo']}..T{bc['turn_hi']}): {', '.join(bc['keywords'][:b_kw_k])}"
                )
        return "\n".join(out_lines)

    spine_frame = render_frame(10, 9)
    for e_k, b_k in ((10, 8), (8, 7), (8, 6), (6, 5), (5, 4)):
        if BC.nb(spine_frame) <= SPINE_FRAME_MAX_BYTES:
            break
        spine_frame = render_frame(e_k, b_k)
    if BC.nb(spine_frame) > SPINE_FRAME_MAX_BYTES:
        spine_frame = BC.clip_utf8(spine_frame, SPINE_FRAME_MAX_BYTES)

    return {
        "epochs": epochs,
        "batch_cards": batch_cards,
        "l1_nodes": l1_nodes,
        "b_to_l1": dict(b_to_l1),
        "spine_frame": spine_frame,
        "spine_bytes": BC.nb(spine_frame),
    }


# --------------------------------------------------------------------------- Runtime & Tools
_STANDING_INSTR_RE = re.compile(
    r"^(?:always|whenever|make sure|remember to|please always|from now on|going forward|in future|i prefer|never )\b"
    r"|\balways\s+(?:provide|include|use|format|give|mention|specify|report|confirm|verify|show|list)\b",
    re.I,
)
_INSTR_SYNONYMS = {
    "speed": "latency performance response time faster",
    "fast": "latency performance response time",
    "slow": "latency performance",
    "handle": "handling processing",
    "handling": "handle processing",
    "queries": "query search retrieval",
    "query": "queries search retrieval",
    "cost": "pricing price rate estimate",
    "costs": "pricing price rate estimate",
    "error": "errors debug debugging exception",
    "errors": "error debug debugging exception",
    "secure": "security encryption",
    "security": "secure encryption",
}


class Beam10MRuntime:
    """Lossless M0 SQLite FTS5 + Deterministic Segmented-L2 Spine D_det Runtime."""

    def __init__(self, conv: dict, db_path: Path | None = None):
        self.cid = str(conv["conversation_id"])
        self.m0 = BC.build_m0_store(conv)
        self.turns = self.m0["turns"]
        self.batches = self.m0["batches"]
        self.batch_nums = [b["batch_num"] for b in self.batches]
        self.spine = build_deterministic_spine(self.m0)
        self.spine_frame = self.spine["spine_frame"]

        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            if db_path.exists():
                db_path.unlink()
            self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        else:
            self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db_path = db_path
        self.lock = threading.Lock()
        self._chunks: dict[int, list[str]] = {}
        self._m0_df: dict[tuple[str, str], int] = {}

        self.db.execute(
            "CREATE VIRTUAL TABLE m0 USING fts5(ti UNINDEXED, b_num UNINDEXED, user, asst, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO m0 (ti, b_num, user, asst) VALUES (?, ?, ?, ?)",
            [
                (
                    t["turn_idx"],
                    t["batch_num"],
                    _norm_u(BC.SYNTH_MARKER_RE.sub("", t["user_text"])),
                    _norm_u(t["asst_text"]),
                )
                for t in self.turns
            ],
        )

        self.db.execute(
            "CREATE VIRTUAL TABLE spine_l1 USING fts5(s_idx UNINDEXED, sid UNINDEXED, b_num UNINDEXED, keywords, anchor, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO spine_l1 (s_idx, sid, b_num, keywords, anchor) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    idx,
                    n["sid"],
                    n["batch_num"],
                    _norm_u(" ".join(n["keywords"])),
                    _norm_u(n["anchor"]),
                )
                for idx, n in enumerate(self.spine["l1_nodes"])
            ],
        )

        # $0 Standing Instruction / Preference index over short explicit User rules
        self._instr_turns: list[int] = []
        instr_rows: list[tuple[int, int, str]] = []
        for t in self.turns:
            u_clean = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
            if 12 <= len(u_clean) <= 400 and _STANDING_INSTR_RE.search(u_clean):
                self._instr_turns.append(t["turn_idx"])
                instr_rows.append((t["turn_idx"], t["batch_num"], _norm_u(u_clean)))
        self.db.execute(
            "CREATE VIRTUAL TABLE instr_fts USING fts5(ti UNINDEXED, b_num UNINDEXED, body, tokenize='porter unicode61')"
        )
        if instr_rows:
            self.db.executemany("INSERT INTO instr_fts (ti, b_num, body) VALUES (?, ?, ?)", instr_rows)
        if db_path is not None:
            self.db.commit()

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> Beam10MRuntime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def m0_term_df(self, term: str, scope: str = "user") -> int:
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        clean = term.replace('"', "").strip()
        if not clean:
            return 0
        key = (scope_eff, clean)
        with self.lock:
            if key not in self._m0_df:
                expr = f'user : "{clean}"' if scope_eff == "user" else f'"{clean}"'
                self._m0_df[key] = int(
                    self.db.execute("SELECT count(*) FROM m0 WHERE m0 MATCH ?", (expr,)).fetchone()[0]
                )
            return self._m0_df[key]

    def rank_m0(
        self,
        query: str,
        scope: str = "user",
        batch: int | None = None,
        batch_range: tuple[int, int] | None = None,
        limit: int = 48,
    ) -> list[int]:
        toks = _tiered_toks(query, max_terms=24)
        if not toks:
            return []
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        or_expr = " OR ".join(f'"{t}"' for t in toks)
        bm25_expr = f"user : ({or_expr})" if scope_eff == "user" else or_expr

        filter_sql = ""
        filter_params: list = []
        if batch is not None:
            filter_sql = " AND CAST(b_num AS INT) = ?"
            filter_params = [batch]
        elif batch_range is not None:
            filter_sql = " AND CAST(b_num AS INT) BETWEEN ? AND ?"
            filter_params = [batch_range[0], batch_range[1]]

        pool = max(48, int(limit))
        bm25_sql = (
            f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql} "
            f"ORDER BY bm25(m0, 0.0, 0.0, 2.0, 1.0) LIMIT {pool}"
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
                df_key = (scope_eff, t)
                if df_key not in self._m0_df:
                    if not filter_params:
                        self._m0_df[df_key] = len(rows)
                    else:
                        self._m0_df[df_key] = int(
                            self.db.execute("SELECT count(*) FROM m0 WHERE m0 MATCH ?", (t_expr,)).fetchone()[0]
                        )
                df = self._m0_df[df_key]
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
        return sorted(rrf, key=lambda ti: (-rrf[ti], -idf_score.get(ti, 0.0), ti))[: int(limit)]

    def matching_standing_instructions(self, question: str, limit: int = 4) -> list[int]:
        if not self._instr_turns:
            return []
        toks = _tiered_toks(question, max_terms=14)
        exp_toks = list(toks)
        for t in toks:
            if t in _INSTR_SYNONYMS:
                exp_toks.extend(_INSTR_SYNONYMS[t].split())
        exp_toks = list(dict.fromkeys(exp_toks))
        if not exp_toks:
            return []
        or_expr = " OR ".join(f'"{t}"' for t in exp_toks)
        with self.lock:
            rows = self.db.execute(
                f"SELECT ti FROM instr_fts WHERE instr_fts MATCH ? ORDER BY bm25(instr_fts) LIMIT {int(limit)}",
                (or_expr,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        asst_q = bool(YOU_ASST_RE.search(str(question)))
        scope = "all" if asst_q else "user"
        raw_hits = self.rank_m0(str(question), scope=scope, limit=48)
        # Balance top relevance + cross-batch diversity: up to 2 turns per batch first, then backfill
        hits: list[int] = []
        per_b_cnt: collections.Counter = collections.Counter()
        for ti in raw_hits:
            bn = int(self.turns[ti]["batch_num"])
            if per_b_cnt[bn] < 2:
                per_b_cnt[bn] += 1
                hits.append(ti)
                if len(hits) >= FRAME_K:
                    break
        for ti in raw_hits:
            if len(hits) >= FRAME_K:
                break
            if ti not in hits:
                hits.append(ti)

        match_batches = sorted({int(self.turns[ti]["batch_num"]) for ti in raw_hits})
        blocks = [
            f"{turn_head(self.turns[ti])}\nUser: "
            f"{center_clip(' '.join(BC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, 150 if asst_q else FRAME_SNIP)}"
            + (
                f"\nAssistant: {center_clip(' '.join(self.turns[ti]['asst_text'].split()), question, 200)}"
                if asst_q and self.turns[ti]["asst_text"]
                else ""
            )
            for ti in hits
        ]
        hdr = (
            "User+Assistant turns matching this 'you' question"
            if asst_q
            else "user turns matching the question's own words"
        )
        batch_hint = (
            f"Matching batches in M0 top-48: {', '.join(f'B{b}' for b in match_batches)}"
            if match_batches
            else "Matching batches in M0: none"
        )
        instr_tis = self.matching_standing_instructions(str(question), limit=4)
        instr_lines = [
            f"- [T{ti} | B{self.turns[ti]['batch_num']} | {turn_date(self.turns[ti])}] "
            f"{' '.join(BC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split())}"
            for ti in instr_tis
        ]
        instr_sec = (
            "\n\n=== CANDIDATE STANDING INSTRUCTIONS (apply ONLY if trigger matches) ===\n"
            + "\n".join(instr_lines)
            if instr_lines
            else ""
        )
        return (
            f"=== QUESTION FRAME (top {FRAME_K} batch-diversified {hdr}; previews clipped) ===\n"
            f"{batch_hint}\n\n"
            + ("\n\n".join(blocks) if blocks else "(no turn matches the question's words)")
            + instr_sec
        ), hits

    def browse_spine(self, epoch=None, batch=None, batch_range=None, query=None) -> str:
        """Deterministic L1 Spine drill-down across E01..E20, B1..B100, and S001..S500."""
        b_one = _parse_batch_num(batch)
        b_rng = _parse_batch_range(batch_range)
        ep_num = _parse_epoch_id(epoch)
        q = str(query or "").strip()

        if ep_num is not None and b_one is None and b_rng is None:
            matched_ep = [e for e in self.spine["epochs"] if e["epoch_num"] == ep_num]
            if not matched_ep:
                return f"browse_spine error: epoch {epoch!r} not found (use E01..E{len(self.spine['epochs']):02d})."
            b_rng = (matched_ep[0]["batch_lo"], matched_ep[0]["batch_hi"])

        if q and b_one is None:
            toks = _tiered_toks(q, max_terms=16)
            if not toks:
                return "browse_spine error: empty query tokens."
            or_expr = " OR ".join(f'"{t}"' for t in toks)
            filter_sql = ""
            params: list = [or_expr]
            if b_rng is not None:
                filter_sql = " AND CAST(b_num AS INT) BETWEEN ? AND ?"
                params.extend([b_rng[0], b_rng[1]])
            with self.lock:
                rows = self.db.execute(
                    f"SELECT s_idx FROM spine_l1 WHERE spine_l1 MATCH ?{filter_sql} "
                    f"ORDER BY bm25(spine_l1, 0.0, 0.0, 0.0, 2.0, 1.0) LIMIT 60",
                    tuple(params),
                ).fetchall()
            if not rows:
                return f"browse_spine: no L1 spine nodes matched {q!r}."
            nodes = sorted((self.spine["l1_nodes"][int(r[0])] for r in rows), key=lambda n: n["turn_lo"])
            lines = [f"browse_spine query={q!r} ({len(nodes)} L1 nodes in chronological order):"]
            used = BC.nb(lines[0]) + 1
            for n in nodes:
                ln = (
                    f"- {n['sid']} [B{n['batch_num']} | {n['date']} | T{n['turn_lo']}..T{n['turn_hi']}] "
                    f"Key: {', '.join(n['keywords'])} | Open: {n['anchor']}"
                )
                if used + BC.nb(ln) + 1 > BROWSE_BUDGET:
                    lines.append("[browse_spine capped at 24,000 B]")
                    break
                lines.append(ln)
                used += BC.nb(ln) + 1
            return "\n".join(lines)

        if b_one is not None:
            if b_one not in self.spine["batch_cards"]:
                return f"browse_spine error: batch {b_one} out of range 1..{len(self.batches)}."
            bc_card = self.spine["batch_cards"][b_one]
            s_nodes = self.spine["b_to_l1"].get(b_one, [])
            lines = [
                f"browse_spine Batch {b_one} ({bc_card['date']} | T{bc_card['turn_lo']}..T{bc_card['turn_hi']}, {bc_card['n_turns']} turns):",
                f"Batch Key: {', '.join(bc_card['keywords'])}",
                "L1 Sub-blocks:",
            ]
            for n in s_nodes:
                lines.append(
                    f"  {n['sid']} [T{n['turn_lo']}..T{n['turn_hi']}]: {', '.join(n['keywords'])} | Open: {n['anchor']}"
                )
            lines.append("Turn anchors in this batch:")
            used = sum(BC.nb(ln) + 1 for ln in lines)
            b_meta = self.batches[b_one - 1]
            for ti in b_meta["turn_indices"]:
                t = self.turns[ti]
                u_clean = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
                ln = f"  [T{ti}] {BC.clip_utf8(u_clean, 140)}"
                if used + BC.nb(ln) + 1 > BROWSE_BUDGET - 40:
                    lines.append("[browse_spine capped at 24,000 B]")
                    break
                lines.append(ln)
                used += BC.nb(ln) + 1
            return "\n".join(lines)

        if b_rng is not None:
            lo_b, hi_b = b_rng
            lines = [f"browse_spine B{lo_b}..B{hi_b} (L1 sub-blocks):"]
            used = BC.nb(lines[0]) + 1
            for bn in range(lo_b, hi_b + 1):
                if bn not in self.spine["batch_cards"]:
                    continue
                bc_card = self.spine["batch_cards"][bn]
                hdr = f"=== B{bn} ({bc_card['date']} | T{bc_card['turn_lo']}..T{bc_card['turn_hi']}) Key: {', '.join(bc_card['keywords'])} ==="
                if used + BC.nb(hdr) + 1 > BROWSE_BUDGET - 40:
                    lines.append("[browse_spine capped at 24,000 B]")
                    break
                lines.append(hdr)
                used += BC.nb(hdr) + 1
                for n in self.spine["b_to_l1"].get(bn, []):
                    ln = f"  {n['sid']} [T{n['turn_lo']}..T{n['turn_hi']}]: {', '.join(n['keywords'][:6])} | {n['anchor']}"
                    if used + BC.nb(ln) + 1 > BROWSE_BUDGET - 40:
                        lines.append("[browse_spine capped at 24,000 B]")
                        return "\n".join(lines)
                    lines.append(ln)
                    used += BC.nb(ln) + 1
            return "\n".join(lines)

        return self.spine_frame

    def list_matching_sessions(self, query: str, scope: str = "user", batch_range=None) -> str:
        """Return a chronological index of EVERY batch matching `query` across B1..B100."""
        q = str(query or "").strip()
        if not q:
            return "list_matching_sessions error: give a non-empty query."
        b_rng = _parse_batch_range(batch_range)
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        hits = self.rank_m0(q, scope=scope_eff, batch_range=b_rng, limit=max(400, len(self.turns) // 8))
        if not hits:
            return f"list_matching_sessions: 0 batches matched {q!r}."

        by_b: dict[int, list[int]] = collections.defaultdict(list)
        for ti in hits:
            by_b[int(self.turns[ti]["batch_num"])].append(ti)

        lines = [
            f"list_matching_sessions({q!r}, scope={scope_eff}): {len(by_b)} matching batches across B1..B{len(self.batches)} (chronological):"
        ]
        used = BC.nb(lines[0]) + 1
        for bn in sorted(by_b):
            tis = by_b[bn]
            best_ti = tis[0]
            t = self.turns[best_ti]
            txt = (
                BC.SYNTH_MARKER_RE.sub("", t["user_text"]).strip()
                if scope_eff == "user" or matched_in(t, q) == "user"
                else t["asst_text"].strip()
            )
            snip = center_clip(" ".join(txt.split()), q, 150)
            ln = f"- B{bn} ({t['real_date']}): {len(tis)} hits | top={tis[:4]} | T{best_ti}: {snip}"
            if used + BC.nb(ln) + 1 > LIST_SESS_BUDGET - 40:
                lines.append(f"[list_matching_sessions capped at {LIST_SESS_BUDGET:,} B; narrow batch_range to see more]")
                break
            lines.append(ln)
            used += BC.nb(ln) + 1
        return "\n".join(lines)

    def search_m0(self, query: str, scope: str = "user", batch=None, batch_range=None) -> tuple[str, list[int]]:
        query = str(query or "").strip()
        if not query:
            return "search_m0 error: give a non-empty query.", []
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        b_one = _parse_batch_num(batch)
        b_rng = _parse_batch_range(batch_range)
        hits = self.rank_m0(query, scope=scope_eff, batch=b_one, batch_range=b_rng, limit=SEARCH_M0_TOP)
        if not hits:
            return "search_m0: no matching turns.", []
        out = []
        for ti in hits:
            t = self.turns[ti]
            u = center_clip(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).strip(), query, PREVIEW_BYTES)
            a = center_clip(t["asst_text"], query, PREVIEW_BYTES)
            out.append(
                f"{turn_head(t)} matched_in: {matched_in(t, query)}\nUser: {u}" + (f"\nAssistant: {a}" if a else "")
            )
        return (
            f"search_m0 top {len(hits)} (previews are clipped around the match; read_turns gives whole turns):\n\n"
            + "\n\n".join(out)
        ), hits

    def scan_timeline(self, query=None, batch=None, batch_range=None) -> str:
        """Batch-stratified user timeline scan (<= 32,000 B), focusing on matching batches when query spans >20 batches."""
        b_one = _parse_batch_num(batch)
        b_rng = _parse_batch_range(batch_range)
        by_b: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        for t in self.turns:
            bn = int(t["batch_num"])
            if b_one is not None and bn != b_one:
                continue
            if b_one is None and b_rng is not None and not (b_rng[0] <= bn <= b_rng[1]):
                continue
            by_b.setdefault(bn, []).append(t)
        if not by_b:
            return f"scan_timeline: no turns in batch={batch!r} batch_range={batch_range!r}."
        nbat = len(by_b)
        q = str(query or "").strip()

        rank_pos: dict[int, int] = {}
        if q:
            for pos, ti in enumerate(
                self.rank_m0(q, scope="user", batch=b_one, batch_range=b_rng, limit=max(600, len(self.turns) // 4))
            ):
                rank_pos[ti] = pos

        # On 100-batch conversations, if query matches >= 6 distinct batches, focus on those batches
        # so snippets remain rich (120-180 B) instead of diluting across non-matching batches!
        target_batches = list(by_b.keys())
        if q and nbat > 20 and rank_pos:
            matching_bs = [b for b, ts in by_b.items() if any(t["turn_idx"] in rank_pos for t in ts)]
            if len(matching_bs) >= 6:
                target_batches = matching_bs

        eff_nbat = len(target_batches)
        quota = max(1, 120 // eff_nbat)
        picks: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        min_fill = 1 if eff_nbat > 30 else min(quota, 3)

        for b in target_batches:
            ts = by_b[b]
            if q:
                ranked = sorted([t for t in ts if t["turn_idx"] in rank_pos], key=lambda t: rank_pos[t["turn_idx"]])[:quota]
                if len(ranked) < min(min_fill, len(ts)):
                    seen = {t["turn_idx"] for t in ranked}
                    rem = [t for t in ts if t["turn_idx"] not in seen]
                    need = min(len(rem), min(min_fill, len(ts)) - len(ranked))
                    if need > 0:
                        ranked += [
                            rem[k] for k in sorted({round(k * (len(rem) - 1) / max(1, need - 1)) for k in range(need)})
                        ]
                picks[b] = sorted(ranked, key=lambda t: t["turn_idx"])
            else:
                if len(ts) <= quota:
                    picks[b] = list(ts)
                elif quota == 1:
                    picks[b] = [ts[0]]
                else:
                    sel = sorted({round(k * (len(ts) - 1) / (quota - 1)) for k in range(quota)})
                    picks[b] = [ts[k] for k in sel]

        n_pick = sum(len(v) for v in picks.values())
        hdr = (
            f"scan_timeline: {n_pick} user turns over {eff_nbat} batches "
            f"(up to {quota}/batch, query={q!r}); read_turns gives verbatim turns."
        )
        lines: list[str] = [hdr]
        for snip in (180, 140, 100, 70, 45, 30):
            lines = [hdr]
            for b, ts in picks.items():
                d0 = turn_date(by_b[b][0])
                lines.append(f"=== Batch {b} ({d0}) ===")
                for t in ts:
                    u = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
                    s = center_clip(u, q, snip) if q else BC.clip_utf8(u, snip)
                    lines.append(f"[T{t['turn_idx']}|{turn_date(t)}] {s}")
            txt = "\n".join(lines)
            if BC.nb(txt) <= SCAN_BUDGET:
                return txt
        out: list[str] = []
        used = 0
        for ln in lines:
            if used + BC.nb(ln) + 1 > SCAN_BUDGET - 40:
                out.append("[scan_timeline capped at 32,000 B]")
                break
            out.append(ln)
            used += BC.nb(ln) + 1
        return "\n".join(out)

    def units(self, ti: int) -> list:
        full = render_turn(self.turns[ti])
        if BC.nb(full) <= CHUNK_OVER:
            return [ti]
        ch = self._chunks.setdefault(ti, BC.chunk_utf8(full, CHUNK_SIZE))
        return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]

    def render_unit(self, u) -> str:
        if isinstance(u, int):
            return render_turn(self.turns[u])
        ti, kk = u.split("#")
        k, n = map(int, kk.split("/"))
        return (
            f"[Turn {ti} chunk {k}/{n} (turn is {BC.nb(render_turn(self.turns[int(ti)])):,} B; byte-exact)]\n"
            f"{self._chunks[int(ti)][k - 1]}"
        )

    @staticmethod
    def whole_turns(shown: list) -> list[int]:
        out: list[int] = []
        for u in shown:
            if isinstance(u, int):
                out.append(u)
            else:
                ti, kk = u.split("#")
                k, n = kk.split("/")
                if k == n:
                    out.append(int(ti))
        return out

    def page(self, kind: str, items: list, render, st: dict, page_bytes: int = PAGE_TURNS) -> tuple[str, list]:
        blocks, shown, used = [], [], 0
        for it in items:
            b = render(it)
            if blocks and used + BC.nb(b) + 2 > page_bytes:
                break
            blocks.append(b)
            shown.append(it)
            used += BC.nb(b) + 2
        rest = items[len(shown) :]
        cur = None
        if rest:
            st["n_cursor"] = st.get("n_cursor", 0) + 1
            cur = f"{kind}{st['n_cursor']}"
            st.setdefault("cursors", {})[cur] = (kind, rest)
        receipt = (
            f"[ReadReceipt delivered={json.dumps(shown)} whole={len(shown)}/{len(shown)} bytes={used} "
            f"pending={len(rest)} cursor={json.dumps(cur)}]"
        )
        return "\n\n".join(blocks + [receipt]), shown

    def read_turns(self, idxs, cursor, st: dict) -> tuple[str, list[int]]:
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
                    if ti not in want:
                        want.append(ti)
                else:
                    bad.append(x)
            want_u = [u for ti in sorted(want)[:40] for u in self.units(ti)]
        if not want_u:
            return f"read_turns error: give turn_indices in 0..{len(self.turns) - 1} (or a valid cursor).", []
        txt, shown = self.page("t", want_u, self.render_unit, st, page_bytes=PAGE_TURNS)
        return (txt + (f"\n[invalid turn_indices ignored: {bad}]" if bad else "")), self.whole_turns(shown)

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        act = obj.get("action")
        if act == "browse_spine":
            return (
                self.browse_spine(
                    epoch=obj.get("epoch"),
                    batch=obj.get("batch"),
                    batch_range=obj.get("batch_range"),
                    query=obj.get("query"),
                ),
                [],
            )
        if act == "list_matching_sessions":
            sc = "all" if st.get("default_scope") == "all" else (obj.get("scope") or "user")
            return self.list_matching_sessions(obj.get("query"), sc, obj.get("batch_range")), []
        if act == "read_turns":
            return self.read_turns(obj.get("turn_indices"), obj.get("cursor"), st)
        if act == "search_m0":
            sc = "all" if st.get("default_scope") == "all" else (obj.get("scope") or "user")
            txt, _ = self.search_m0(obj.get("query"), sc, obj.get("batch"), obj.get("batch_range"))
            return txt, []
        if act in ("scan_timeline", "scan_m0_timeline"):
            return self.scan_timeline(obj.get("query"), obj.get("batch"), obj.get("batch_range")), []
        if act == "date_diff":
            return date_diff(obj.get("d1"), obj.get("d2")), []
        return f"Unknown action {act!r}; use one of {sorted(ACTIONS)}.", []


def pull_sig() -> str:
    return BC.sha256_hex(
        SYSTEM_10M_PULL
        + SPINE_VERSION
        + str(
            (
                SPINE_FRAME_MAX_BYTES,
                PAGE_TURNS,
                CHUNK_OVER,
                CHUNK_SIZE,
                SCAN_BUDGET,
                BROWSE_BUDGET,
                LIST_SESS_BUDGET,
                SEARCH_M0_TOP,
                FRAME_K,
                FRAME_SNIP,
                PREVIEW_BYTES,
                MAX_TOOL_ROUNDS,
            )
        )
    )[:10]


def step0_messages(rt: Beam10MRuntime, probe: dict) -> list[dict]:
    qframe = rt.question_frame(probe["question"])[0]
    return [
        {"role": "system", "content": SYSTEM_10M_PULL},
        {"role": "user", "content": f"{rt.spine_frame}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"},
    ]


def make_validator(step: int) -> Callable[[str], str | None]:
    allowed = TOOLS if step == 0 else ACTIONS

    def _valid(content: str) -> str | None:
        try:
            o = BC.parse_json_loose(content)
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


def answer_probe_pull(
    rt: Beam10MRuntime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    st = {
        "default_scope": "all" if YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    msgs = step0_messages(rt, probe)
    step0_bytes = BC.nb(msgs[1]["content"])
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MAX_TOOL_ROUNDS + 1):
        validator = make_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = BC.parse_json_loose(rec.get("content") or "")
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
                        '(browse_spine, list_matching_sessions, search_m0, read_turns, scan_timeline, or date_diff) '
                        'before emitting "final".'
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
                make_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = BC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": BC.nb(obs),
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
    mode = mode if mode in BC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = BC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": rt.question_frame(probe["question"])[1],
        "spine_bytes": rt.spine["spine_bytes"],
        "step0_bytes": step0_bytes,
        "prefix_bytes": BC.nb(SYSTEM_10M_PULL) + rt.spine["spine_bytes"],
        "usd": round(sum(BC.LEDGER.usd(BC.GLM, u) for u in usage), 6),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "cached_tokens": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
        "reasoning_tokens": sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in usage),
    }
    return ans, tele
