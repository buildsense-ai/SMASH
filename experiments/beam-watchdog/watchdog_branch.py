"""Same-Backbone `$0`-Write `M0-FTS5 Pull` Baseline (`GLM-5.3-Flash (max)`) AND
Silence-by-Default Post-Pull Watchdog Branch (`SMASH Pull + Watchdog`).

1. Gap 1 — `M0FTS5Runtime` + `answer_m0_fts5`:
   - Exact same `zai/glm-5.3-flash` (`effort="max"`) reader, C-native SQLite FTS5 `search_m0` (`_norm_u`,
     `_tiered_toks`, user-weighted `bm25(m0, 0, 0, 2.0, 1.0)` + per-term FTS5 IDF RRF), turn-atomic
     `read_turns` (`24,000 B`/page, `48,000 B` UTF-8 chunking), `M0`-only batch-stratified user timeline
     `scan_timeline`, `date_diff`, `No-Step-0-Final`, and `QUESTION FRAME` — WITHOUT any Layer `D`
     Diary/Wiki `D-Spine`, `O(active)` pins, `inspect_d_closure`, or `scan_d_all`.

2. Gap 2 — `WatchdogRuntime` + `audit_watchdog_triggers` + `run_watchdog_on_probe`:
   - Silence-by-Default Post-Pull Watchdog Branch (`SILENT` = 0 bytes injected, 0 edits on ~85-92% of probes).
   - Trigger (a) `Premise Watchdog`: fires ONLY on high-risk `mode == "direct"` past-fact/event queries
     with unstated-premise/attribute markers, draft hedging, or weak verbatim `User:` lexical grounding;
     inspects up to top-10 `M0` `User:` + `Assistant:` FTS5 turns in an isolated scratchpad and vetoes to
     `ABSTAIN_PHRASE` (`mode="abstain"`) ONLY on `verdict == "ABSTAIN"` with `confidence == "high"`.
   - Trigger (b) `Omission Watchdog`: fires ONLY when `D-Spine` (`corrects->` edges or high-IDF later-batch
     `D` nodes) points to strictly later unread `turn_indices` (`> max(delivered_turns)`); emits a
     `< 400 B` quote-pinned delta card for a 1-step revision ONLY when unread turns contain a verbatim
     missed factual update/milestone of the exact queried subject.
"""
from __future__ import annotations

import ast
import bisect
import calendar
import collections
import datetime as dt
import json
import math
import re
import sqlite3
import threading
from typing import Callable

from . import watchdog_core as WC

# --------------------------------------------------------------------------- Shared Retrieval Budgets & Constants
M0_FTS5_VERSION = "smash-m0-fts5-v1"
WATCHDOG_VERSION = "smash-watchdog-v1"

PAGE_TURNS = 24_000
CHUNK_OVER = 48_000
CHUNK_SIZE = 24_000
SCAN_BUDGET = 32_000
SEARCH_M0_TOP = 16
FRAME_K = 6
FRAME_SNIP = 300
PREVIEW_BYTES = 250
MAX_TOOL_ROUNDS_M0 = 6

DELTA_CARD_MAX_BYTES = 396  # Strictly < 400 B contract

INSTR_TAGS = ("instruction", "constraint", "convention", "standing_instruction")
YOU_ASST_RE = re.compile(
    r"\b(?:how|what|why) did you\b|\byou (?:recommend|suggest|organiz|structur|propos|introduc)",
    re.I,
)
UNIT_SPLIT_RE = re.compile(r"(\d)([A-Za-z]{1,6})\b")

M0_TOOLS = frozenset({"read_turns", "search_m0", "scan_timeline", "scan_m0_timeline", "date_diff"})
M0_ACTIONS = M0_TOOLS | {"final"}

_STOP = frozenset(
    "the a an and or of to in on for with my i me you your was were is are did do does what when where which who "
    "how why that this it at by from as be been have has had about any there their they we our can could should "
    "would will into than then also just more most some such only over after before during between".split()
)
_TECH_2CHAR = frozenset({"ms", "ui", "ci", "cd", "db", "rl", "qa", "go", "js", "py", "ts", "io", "os", "ip", "id"})
_GENERIC_Q_WORDS = frozenset(
    {
        "say",
        "said",
        "mention",
        "mentioned",
        "first",
        "start",
        "starting",
        "started",
        "entire",
        "long",
        "much",
        "many",
        "two",
        "three",
        "four",
        "five",
        "times",
        "time",
        "project",
        "projects",
        "using",
        "used",
        "use",
        "describe",
        "described",
        "outline",
        "outlined",
        "confirm",
        "confirmed",
        "share",
        "shared",
        "provide",
        "provided",
        "tell",
        "give",
        "given",
        "specific",
        "specifically",
        "exact",
        "exactly",
        "initial",
        "initially",
        "current",
        "currently",
        "latest",
        "across",
        "total",
        "different",
        "distinct",
        "session",
        "sessions",
        "chat",
        "chats",
        "message",
        "messages",
        "request",
        "requests",
        "queries",
        "query",
        "approach",
        "approaches",
        "set",
        "sets",
        "made",
        "make",
        "making",
        "work",
        "working",
        "worked",
        "chose",
        "choose",
        "choosing",
        "chosen",
        "select",
        "selected",
        "selecting",
        "consider",
        "considered",
        "considering",
        "decide",
        "decided",
        "decision",
        "plan",
        "planned",
        "planning",
        "implement",
        "implemented",
        "implementing",
        "implementation",
        "implementations",
        "include",
        "included",
        "including",
        "includes",
        "contain",
        "contains",
        "detail",
        "details",
        "detailed",
        "information",
        "support",
        "organize",
        "organized",
        "demonstrate",
        "comparisons",
        "comparison",
        "compare",
        "improved",
        "improve",
        "improvements",
        "improvement",
    }
)

_MON = {m[:3]: i for m, i in WC.MONTHS.items()}
_MON_RE = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)"
)
_D1 = re.compile(_MON_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?")
_D2 = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON_RE + r"\b\.?(?:,?\s+(\d{4}))?")
_D3 = re.compile(r"\b(20\d\d|19\d\d)-(\d{2})-(\d{2})\b")

# --------------------------------------------------------------------------- Gap 1: $0-Write M0-FTS5 Pull System Prompt
SYSTEM_M0_FTS5 = """You answer a user's question about their own long history of chats with an assistant.
You are given the SESSION BATCH MANIFEST (one line per session B1..B_last with date, turn range, and ChatID range) and the
QUESTION FRAME (top 6 turns matching the question's words: User text, or User+Assistant for "you" questions). The verbatim
chat log (M0) is the evidence. Answer from the QUESTION FRAME turns first and put values from other sessions in one
parenthetical, unless the question explicitly asks for the full timeline/history.
Reply with ONE JSON object per step. You MUST call at least one verification tool before emitting "final" (action="final" is
disallowed at step 0). Tools (at most 6 tool steps, then you must answer):
- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "all" (adds Assistant advice/code),
  "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> top 16 turns with previews centered on the match, each tagged
  matched_in: user | asst_only.
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>"} -> whole verbatim turns (User +
  Assistant), 24,000 bytes per page; pass the returned cursor for the next page. Ask for at most 5 turns per call.
- {"action": "scan_timeline", "query": null | "<keywords>", "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} ->
  batch-stratified user turns across B1..B_last (or batch_range), up to max(1, 120 // batches) turns per batch best matching
  the query (<= 32 KB).
- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.
Answer: {"action": "final", "mode": "direct" | "chronological_update" | "contradiction" | "abstain" | "ordered_list",
         "asks": "past_user_fact" | "other", "supporting_chat_ids": [<int>, ...], "response": "<answer to the user>"}
"asks" is "past_user_fact" when the question asks for a fact, detail, date, number, event, person or reason from the user's
own past (what they or a named third party said, did, had or decided), and "other" for advice, how-to, instructions,
summaries and orderings. Rules, applied to what the question asks:
A. Past facts about the user: verify them in M0 (search_m0, then read_turns). What the User says or confirms is a fact; an
   Assistant suggestion is not, unless the user adopted it. If the question presupposes a detail (a named event, meeting or
   document; how or why one thing led to another; what something only named contains; the user's life outside the chats), a
   User turn must state it itself; chat days, general context, preset names, and Assistant explanations are not it, so never
   relabel, infer, or assemble them. If no turn states the asked detail, use mode "abstain" and emit that single sentence
   without adding related background facts: "Based on the provided chat, there is no information related to <the full detail
   asked>." (plus any triggered standing format rule). Each turn header gives its session_date and the event_dates in the
   user's text; date an event by its event date. For an interval, date each event by the date first set for it; if it was
   later rescheduled or two dates are recorded, run date_diff on both, give the interval from the original date first, and
   state the alternate-anchor interval in one parenthetical sentence.
B. Advice, how-to, summaries and counts: use the full User + Assistant turns. If the user gave a standing instruction or
   formatting preference in the chat (check via search_m0 if relevant) and its trigger matches, visibly apply it in all modes,
   even when abstaining on a missing fact; apply only matching ones. Never abstain on a forward-looking request. For summaries,
   counts, comparisons and "across sessions" questions, call scan_timeline(query=...) and/or search_m0 across relevant
   batch_range slices, then read_turns on key milestone turns; name the concrete tools, libraries, versions, functions,
   numbers, dates and outcomes for each part and cover the whole timeline including every distinct qualifying item.
C. Only when asked for the current value of one named thing whose exact same subject changed: give the latest value and note
   old -> current (mode "chronological_update"); a differently named or broader figure is a separate fact, and no interval date
   changes. Only on direct "Have I / Did I ...?" questions where a User turn claims "never" doing/using X against turns showing
   X (never on intervals/counts/comparisons), use mode "contradiction": say there is contradictory information, describe both
   conflicting statements with dates/turns, explicitly state which statement is backed by the multi-turn implementation
   evidence/code, and end by asking "Could you clarify which statement is correct?"; answer other questions from the turns
   recording the events.
Ordering questions ("in order", "Mention ONLY N items"): call scan_timeline(query="<topic keywords>") first across B1..B_last
(read_turns on unverified milestones if needed); mode "ordered_list"; exactly N plain lines in time order starting from the
first session, grouping consecutive turns of the same phase into one stage-level line; each line 10-20 words naming both the
stage and its concrete example or mechanism; no numbering or preamble. Distribute the N lines proportionally across the active
batches from first to last rather than front-loading B1-B2.
Multi-fact questions (lists, counts, comparisons, orderings, progressions): in the final object put a "checklist" field BEFORE
"response", listing each in-scope item as {"turn": <int>, "event_date": "<date or null>", "fact": "<short>"} from the turns
you read; then make sure the response includes every in-scope item of the checklist."""

FORCE_FINAL = (
    'Tool budget reached. Return ONLY one JSON object with "action": "final", "mode", '
    '"supporting_chat_ids" and "response", following all rules.'
)

# --------------------------------------------------------------------------- Gap 2: Watchdog Branch Prompts
SYSTEM_PREMISE_WATCHDOG = """You are a Silence-by-Default Post-Pull Premise Watchdog auditing a draft answer to a user's question about their own past chat history.
Your default decision is KEEP (silent, 0 edits). You may ONLY emit ABSTAIN when you prove with HIGH CONFIDENCE from the verbatim M0 turns (both User: and Assistant:) that the specific premise, rationale, selection criteria, post-hoc feedback, meeting agenda, personal background, or enforced configuration/rule asked by the question was NEVER established in the conversation.

Audit the verbatim M0 turns (User + Assistant + follow-up User turns) against ALL three criteria required for ABSTAIN:
1. SPECIFIC PAST-FACT PRESUPPOSITION: The question asks for a specific past fact/detail about the user or a named third party (e.g., the specific criteria/rationale behind a choice, user/peer-review feedback or reactions to a specific UI feature, a meeting agenda, personal background/certifications/team roles, specific enforced rules/protocols beyond X, or the exact working configuration/framework actually used).
2. ABSENT FROM USER & UNADOPTED FROM ASSISTANT:
   - Neither any `User:` turn nor any `Assistant:` plan/code that the `User:` subsequently adopted/confirmed states the asked detail itself.
   - Crucial distinction (False-Positive Trap):
     * If the User merely announced a choice ("I've chosen t3.medium with a $150 cap", "integrating Formspree API v2") WITHOUT stating why/criteria, or asked the Assistant how to choose/prioritize ("I'm trying to prioritize tasks... can you help me figure out how?", "I need help choosing between angle-based and side-based"), then the user's own rationale/criteria were NEVER stated -> ABSTAIN!
     * If the User only posted a broken/non-standard attempt or asked how to set up/configure/structure something ("I'm trying to set up ESLint with Airbnb, having issues configuring rules...", "I'm trying to create integration tests using pytest-flask, having trouble structuring...", or posted a custom Lua snippet that Assistant noted is NOT a standard Kong config) and NEVER confirmed the actual enforced rules/configuration/test suite used -> ABSTAIN!
     * If the turns only record feedback/metrics/protocols for a DIFFERENT scope (e.g., overall project/testing satisfaction rather than feedback on the specific dynamic language switching chat UI feature; or 2FA on an admin dashboard / global TLS rather than security protocols enforced specifically for the live trading API beyond IP whitelisting) -> ABSTAIN!
   - Conversely (True-Fact Guard — MUST KEEP):
     * If ANY `User:` turn explicitly states the asked reason/fact/number/version/approach (e.g., "I prefer X over Y for stateless scalability and easier mobile integration", or states the actual count/date/duration/approach), you MUST return KEEP!
     * If the User explicitly adopted/confirmed an Assistant suggestion in a follow-up turn, or the question asks for Assistant advice/recommendations, you MUST return KEEP!
     * Whenever there is genuine ambiguity, return KEEP (or confidence "medium").
3. DRAFT RELABELING: The draft answered directly instead of abstaining by relabeling Assistant advice, general problem context, broken starter code, or an adjacent scope as the asked fact.

Reply with ONE JSON object:
- To keep Main's answer unchanged:
  {"verdict": "KEEP", "confidence": "high" | "medium", "reason": "<brief proof>"}
- To veto to abstention (ONLY when confidence == "high"):
  {"verdict": "ABSTAIN", "confidence": "high", "reason": "<brief proof>",
   "response": "Based on the provided chat, there is no information related to <the full detail asked>."}
  (Emit ONLY that single clean abstention sentence without adding related background facts; if a listed STANDING INSTRUCTION trigger matches the question, apply its required formatting rule.)"""

SYSTEM_OMISSION_WATCHDOG = """You are a Silence-by-Default Post-Pull Omission Watchdog checking strictly later M0 turns that the Main reader never read.
Your default decision is SILENT. Emit a quote-pinned delta card (EMIT_DELTA) ONLY when ALL hold with HIGH CONFIDENCE:
1. An unread later `User:` turn contains a genuine, verbatim factual update, superseding metric/deadline/value, or additional distinct qualifying item for the EXACT SAME subject asked by the question.
2. That later fact is genuinely MISSING from or stale in Main's DRAFT ANSWER.
3. The unread turn is NOT merely an adjacent component, a troubleshooting question without an established change, or a separate metric with a different scope.

Reply with ONE JSON object:
- Default (no genuine missed update of the exact queried subject):
  {"verdict": "SILENT", "confidence": "high", "reason": "<brief explanation>"}
- Genuine missed later update (ONLY when confidence == "high"):
  {"verdict": "EMIT_DELTA", "confidence": "high", "turn_idx": <int>,
   "verbatim_quote": "<exact <=160 char quote from the unread User turn>",
   "delta_summary": "<concise <=140 char factual update to incorporate>"}"""

SYSTEM_DELTA_REVISER = """You perform a minimal 1-step factual revision of a DRAFT ANSWER using a verified `<400 B` Watchdog Quote-Pinned Delta Card from a later chat turn.
 Incorporate the later factual update cleanly (preserving any earlier milestone values as `earlier -> latest` if the question asks for a current value that changed, or adding the missed item if it asks for a cross-session set/count), while keeping all formatting, conciseness, and standing instructions of the DRAFT ANSWER intact.
Reply with ONE JSON object: {"mode": "direct" | "chronological_update", "response": "<revised answer>"}."""


# --------------------------------------------------------------------------- Tokenization, Dates & Turn Rendering
def turn_date(t: dict) -> str:
    return t.get("real_date") or t["iso_date"]


def node_day(n: dict) -> str:
    return n.get("real_day") or n["day"]


def _tags(n: dict) -> list[str]:
    t = n.get("tags") or []
    if isinstance(t, str):
        try:
            t = ast.literal_eval(t)
        except Exception:  # noqa: BLE001
            t = [x.strip(" '\"") for x in t.strip("[]").split(",")]
    return [str(x) for x in t]


def _tis(n: dict) -> list[int]:
    ti = n.get("turn_indices") or []
    return [int(x) for x in (ast.literal_eval(ti) if isinstance(ti, str) else ti)]


def _span(n: dict) -> str:
    ti = _tis(n)
    return f"T{ti[0]}..T{ti[-1]}" if len(ti) > 1 else (f"T{ti[0]}" if ti else "T?")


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
    ev = event_dates(WC.SYNTH_MARKER_RE.sub("", t["user_text"]), sd)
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
    if WC.nb(text) <= n_bytes:
        return text
    an = match_anchors(text, _tiered_toks(query, max_terms=24), dates)
    if not an:
        return WC.clip_utf8(text, n_bytes)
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
    return pre + WC.clip_utf8(body, max(1, n_bytes - WC.nb(pre)))


def matched_in(t: dict, query: str) -> str:
    terms = _tiered_toks(query, max_terms=24)
    u = _norm_u(WC.SYNTH_MARKER_RE.sub("", t["user_text"])).lower()
    return "user" if any(_hit(w, x) for w in re.findall(r"[a-z0-9]+", u) for x in terms) else "asst_only"


def render_turn(t: dict) -> str:
    u_txt = WC.SYNTH_MARKER_RE.sub("", t["user_text"])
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


# ===========================================================================
# GAP 1: Same-Backbone $0-Write M0-FTS5 Pull Runtime & Loop
# ===========================================================================
class M0FTS5Runtime:
    """Strictly `$0`-Write M0-only C-native SQLite FTS5 Runtime (zero Layer D Diary/Pins/Spine)."""

    def __init__(self, conv: dict):
        self.cid = str(conv["conversation_id"])
        self.m0 = WC.build_m0_store(conv)
        self.turns = self.m0["turns"]
        self.batch_nums = [b["batch_num"] for b in self.m0["batches"]]
        self.diary = None
        self.nodes: list[dict] = []
        self.edges: list[dict] = []

        self.db = sqlite3.connect(":memory:", check_same_thread=False)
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
                    _norm_u(WC.SYNTH_MARKER_RE.sub("", t["user_text"])),
                    _norm_u(t["asst_text"]),
                )
                for t in self.turns
            ],
        )

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> M0FTS5Runtime:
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

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        asst_q = bool(YOU_ASST_RE.search(str(question)))
        scope = "all" if asst_q else "user"
        hits = self.rank_m0(str(question), scope=scope, limit=FRAME_K)
        blocks = [
            f"{turn_head(self.turns[ti])}\nUser: "
            f"{center_clip(' '.join(WC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, 150 if asst_q else FRAME_SNIP)}"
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
        return (
            f"=== QUESTION FRAME (top {FRAME_K} {hdr}; previews clipped) ===\n"
            + ("\n\n".join(blocks) if blocks else "(no turn matches the question's words)")
        ), hits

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
            u = center_clip(WC.SYNTH_MARKER_RE.sub("", t["user_text"]).strip(), query, PREVIEW_BYTES)
            a = center_clip(t["asst_text"], query, PREVIEW_BYTES)
            out.append(
                f"{turn_head(t)} matched_in: {matched_in(t, query)}\nUser: {u}" + (f"\nAssistant: {a}" if a else "")
            )
        return (
            f"search_m0 top {len(hits)} (previews are clipped around the match; read_turns gives whole turns):\n\n"
            + "\n\n".join(out)
        ), hits

    def scan_timeline(self, query=None, batch=None, batch_range=None) -> str:
        """M0-only batch-stratified user timeline scan (`quota = max(1, 120 // nbat)`, `<= 32,000 B`)."""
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
        quota = max(1, 120 // nbat)
        rank_pos: dict[int, int] = {}
        if q:
            for pos, ti in enumerate(
                self.rank_m0(q, scope="user", batch=b_one, batch_range=b_rng, limit=max(500, len(self.turns)))
            ):
                rank_pos[ti] = pos
        picks: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        min_fill = 1 if nbat > 30 else min(quota, 3)
        for b, ts in by_b.items():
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
            f"scan_timeline: {n_pick} user turns over {nbat} batches "
            f"(up to {quota}/batch, query={q!r}); read_turns gives verbatim turns."
        )
        lines: list[str] = [hdr]
        for snip in (180, 140, 100, 70, 45, 30):
            lines = [hdr]
            for b, ts in picks.items():
                d0 = turn_date(by_b[b][0])
                lines.append(f"=== Batch {b} ({d0}) ===")
                for t in ts:
                    u = " ".join(WC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
                    s = center_clip(u, q, snip) if q else WC.clip_utf8(u, snip)
                    lines.append(f"[T{t['turn_idx']}|{turn_date(t)}] {s}")
            txt = "\n".join(lines)
            if WC.nb(txt) <= SCAN_BUDGET:
                return txt
        out: list[str] = []
        used = 0
        for ln in lines:
            if used + WC.nb(ln) + 1 > SCAN_BUDGET - 40:
                out.append("[scan_timeline capped at 32,000 B]")
                break
            out.append(ln)
            used += WC.nb(ln) + 1
        return "\n".join(out)

    def units(self, ti: int) -> list:
        full = render_turn(self.turns[ti])
        if WC.nb(full) <= CHUNK_OVER:
            return [ti]
        ch = self._chunks.setdefault(ti, WC.chunk_utf8(full, CHUNK_SIZE))
        return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]

    def render_unit(self, u) -> str:
        if isinstance(u, int):
            return render_turn(self.turns[u])
        ti, kk = u.split("#")
        k, n = map(int, kk.split("/"))
        return (
            f"[Turn {ti} chunk {k}/{n} (turn is {WC.nb(render_turn(self.turns[int(ti)])):,} B; byte-exact)]\n"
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
            if blocks and used + WC.nb(b) + 2 > page_bytes:
                break
            blocks.append(b)
            shown.append(it)
            used += WC.nb(b) + 2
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
        return f"Unknown action {act!r}; use one of {sorted(M0_ACTIONS)}.", []


def m0_fts5_sig() -> str:
    return WC.sha256_hex(
        SYSTEM_M0_FTS5
        + M0_FTS5_VERSION
        + str(
            (
                PAGE_TURNS,
                CHUNK_OVER,
                CHUNK_SIZE,
                SCAN_BUDGET,
                SEARCH_M0_TOP,
                FRAME_K,
                FRAME_SNIP,
                PREVIEW_BYTES,
                MAX_TOOL_ROUNDS_M0,
                YOU_ASST_RE.pattern,
                UNIT_SPLIT_RE.pattern,
            )
        )
    )[:10]


def step0_messages_m0_fts5(rt: M0FTS5Runtime, probe: dict) -> list[dict]:
    qframe = rt.question_frame(probe["question"])[0]
    return [
        {"role": "system", "content": SYSTEM_M0_FTS5},
        {"role": "user", "content": f"{rt.m0['manifest']}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"},
    ]


def make_m0_validator(step: int) -> Callable[[str], str | None]:
    allowed = M0_TOOLS if step == 0 else M0_ACTIONS

    def _valid(content: str) -> str | None:
        try:
            o = WC.parse_json_loose(content)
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


def answer_m0_fts5(
    rt: M0FTS5Runtime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    st = {
        "default_scope": "all" if YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    msgs = step0_messages_m0_fts5(rt, probe)
    step0_bytes = WC.nb(msgs[1]["content"])
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MAX_TOOL_ROUNDS_M0 + 1):
        validator = make_m0_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = WC.parse_json_loose(rec.get("content") or "")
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
                        '(read_turns, search_m0, scan_timeline, or date_diff) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MAX_TOOL_ROUNDS_M0:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": FORCE_FINAL}],
                make_m0_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = WC.parse_json_loose(rec_f.get("content") or "")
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
                "obs_bytes": WC.nb(obs),
                "turns": shown,
            }
        )
        left = MAX_TOOL_ROUNDS_M0 - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{MAX_TOOL_ROUNDS_M0} tool steps used)\n{obs}\n\n"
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
    mode = mode if mode in WC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = WC.format_final_response(resp, mode, probe["question"])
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
        "step0_bytes": step0_bytes,
        "prefix_bytes": WC.nb(SYSTEM_M0_FTS5) + WC.nb(rt.m0["manifest"]),
        "usd": round(sum(WC.LEDGER.usd(WC.GLM, u) for u in usage), 6),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "cached_tokens": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
        "reasoning_tokens": sum((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in usage),
    }
    return ans, tele


# ===========================================================================
# GAP 2: Silence-by-Default Post-Pull Watchdog Branch
# ===========================================================================
class WatchdogRuntime(M0FTS5Runtime):
    """M0-FTS5 + Layer D Diary/Spine Index used by the off-loop Post-Pull Watchdog Branch."""

    def __init__(self, conv: dict, diary: dict):
        super().__init__(conv)
        self.diary = diary
        self.nodes = list(diary.get("nodes") or [])
        self.edges = list(diary.get("edges") or [])
        batch_real_date = {b["batch_num"]: (b.get("real_date") or b["iso_date"]) for b in self.m0["batches"]}
        for n in self.nodes:
            if "real_day" not in n:
                n["real_day"] = batch_real_date.get(int(n["batch_num"]), n["day"])
        self.meta = {n["nid"]: n for n in self.nodes}
        self._diary_df: dict[str, int] = {}

        self.corr_by_target: dict[str, list[str]] = collections.defaultdict(list)
        self.corr_by_source: dict[str, list[str]] = collections.defaultdict(list)
        for e in self.edges:
            if e.get("kind") == "corrects":
                u, v = e.get("source_nid"), e.get("target_nid")
                if u in self.meta and v in self.meta and u != v:
                    self.corr_by_target[v].append(u)
                    self.corr_by_source[u].append(v)

        self.db.execute(
            "CREATE VIRTUAL TABLE diary_fts USING fts5("
            "idx UNINDEXED, nid UNINDEXED, b_num UNINDEXED, title, tags, body, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO diary_fts (idx, nid, b_num, title, tags, body) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    idx,
                    n["nid"],
                    int(n["batch_num"]),
                    _norm_u(n["title"]),
                    _norm_u(" ".join(_tags(n))),
                    _norm_u(n["text"]),
                )
                for idx, n in enumerate(self.nodes)
            ],
        )

    def diary_term_df(self, term: str) -> int:
        clean = term.replace('"', "").strip()
        if not clean:
            return 0
        with self.lock:
            if clean not in self._diary_df:
                self._diary_df[clean] = int(
                    self.db.execute("SELECT count(*) FROM diary_fts WHERE diary_fts MATCH ?", (f'"{clean}"',)).fetchone()[0]
                )
            return self._diary_df[clean]

    def query_diary_ranked(self, query: str, limit: int = 8) -> list[int]:
        toks = _tiered_toks(query, max_terms=16)
        if not toks:
            return []
        N = max(1, len(self.nodes))
        score: dict[int, float] = collections.defaultdict(float)
        k_cnt: collections.Counter = collections.Counter()
        for t in toks:
            with self.lock:
                rows = [
                    int(r[0])
                    for r in self.db.execute("SELECT idx FROM diary_fts WHERE diary_fts MATCH ?", (f'"{t}"',)).fetchall()
                ]
                if t not in self._diary_df:
                    self._diary_df[t] = len(rows)
            if not rows:
                continue
            w = math.log((N + 1.0) / (self._diary_df[t] + 0.5))
            for i in rows:
                k_cnt[i] += 1
                score[i] += w
        k_min = 1 if len(toks) <= 2 else 2
        cand = [i for i, kv in k_cnt.items() if kv >= k_min]
        return sorted(cand, key=lambda i: (-score[i], -k_cnt[i], i))[:limit]

    def matching_standing_pins(self, question: str, max_bytes: int = 900) -> list[str]:
        terms = _tiered_toks(question, max_terms=20)
        scored: list[tuple[int, str, dict]] = []
        superseded = {
            v
            for u, vs in self.corr_by_source.items()
            if any(t in INSTR_TAGS for t in _tags(self.meta[u])) and "contradiction_claim" not in _tags(self.meta[u])
            for v in vs
        }
        for n in self.nodes:
            if n["nid"] in superseded:
                continue
            tg = _tags(n)
            if not any(t in INSTR_TAGS for t in tg):
                continue
            words = re.findall(r"[a-z0-9]+", f"{n['title']} {n['text']}".lower())
            hits = len({x for x in terms if any(_hit(w, x) for w in words)})
            scored.append((-hits, n["nid"], n))
        out: list[str] = []
        used = 0
        for neg_h, _, n in sorted(scored, key=lambda x: (x[0], x[1])):
            if neg_h == 0 and out:
                break
            ln = f"- [{n['nid']}|{_span(n)}] {n['title']}: {WC.clip_utf8(' '.join(str(n['text']).split()), 240)}"
            if used + WC.nb(ln) + 1 > max_bytes:
                break
            out.append(ln)
            used += WC.nb(ln) + 1
        return out


# --------------------------------------------------------------------------- Deterministic Structural Trigger Audit
NON_PREMISE_QUERY_RE = re.compile(
    r"\b(?:how\s+many\s+(?:days|weeks|months|hours|years)|how\s+much\s+time\s+passed|"
    r"which\s+\w+\s+happened\s+first|"
    r"how\s+(?:should|can|could|would|might)\s+i\b|"
    r"what\s+(?:[\w-]+\s+){0,3}would\s+you\s+(?:suggest|recommend)|"
    r"which\s+(?:[\w-]+\s+){0,4}would\s+you\s+(?:suggest|recommend)|"
    r"(?:did|how\s+did|what\s+did)\s+you\s+(?:recommend|suggest|propose|advise)|"
    r"can\s+you\s+help\s+me\b|i'?m\s+(?:planning|working\s+on)\s+to\b|"
    r"\bsummar(?:y|ize)\b|\bin\s+order\b|\bmention\s+only\b)",
    re.I,
)
CONTRA_QUERY_RE = re.compile(r"^\s*(?:have|did)\s+i\s+(?:ever\s+)?", re.I)
COUNT_ACROSS_RE = re.compile(r"\bhow\s+many\b.*\b(?:across|in\s+total|throughout)\b", re.I)

PREMISE_ATTR_RE = re.compile(
    r"\b(?:criteria|rationale|reasons?\s+(?:behind|for|led|why|that\s+led)|"
    r"feedback|reactions?|comments?\s+(?:received|from|on|during)|peer\s+review|"
    r"agenda|discussion\s+points?|methodology|demographics|"
    r"certifications?|background|specialization|team\s+members?|specific\s+roles?|"
    r"beyond|besides|outside\s+of|apart\s+from|"
    r"specific\s+(?:[\w/-]+\s+){0,3}(?:rules?|protocols?|frameworks?|tools?|bugs?|results?|settings?|configurations?|criteria|reasons?)|"
    r"exact\s+(?:configuration|settings?))\b",
    re.I,
)
DRAFT_HEDGE_RE = re.compile(
    r"\b(?:only\s+recorded|never\s+record|do(?:es)?\s+not\s+(?:explicitly|record|mention|list)|"
    r"did\s+not\s+(?:explicitly|state|list|share)|no\s+explicit\s+(?:mention|record))\b",
    re.I,
)

INITIAL_OR_NON_UPDATE_RE = re.compile(
    r"\b(?:first\s+described|at\s+the\s+start|starting\s+the\s+project|to\s+start\s+my\s+project|"
    r"initial(?:ly)?\s+(?:set|said|planned|chose|deployment|setup)|"
    r"when\s+i\s+first\b|"
    r"how\s+many\s+(?:days|weeks|months|hours|years)|how\s+much\s+time\s+passed|"
    r"would\s+you\s+(?:suggest|recommend)|how\s+(?:should|can|could|would)\s+i\b|can\s+you\s+help\s+me|"
    r"\bsummar(?:y|ize)\b|\bin\s+order\b|\bmention\s+only\b)",
    re.I,
)
CURRENT_OR_ACROSS_RE = re.compile(
    r"\b(?:current(?:ly)?|latest|now|so\s+far|across\s+(?:my|all|our|these)|in\s+total)\b",
    re.I,
)


def _extract_named_entity_tokens(question: str) -> list[str]:
    """Extract specific named entities, proper nouns, acronyms, filenames, or versioned identifiers
    from a question (excluding plain-English lowercase paraphrase words and sentence-initial interrogatives).
    """
    q = str(question or "").strip()
    entities: list[str] = []
    # 1) Backticked identifiers or dotted/hyphenated technical tokens (e.g., `fetcher.py`, `t3.medium`, `v1.29`)
    for m in re.finditer(r"`([^`]+)`|\b[A-Za-z]+\d+[A-Za-z0-9._-]*\b|\b[A-Za-z0-9_-]+\.(?:py|js|ts|go|json|yml|yaml|md)\b", q):
        raw = m.group(1) or m.group(0)
        for sub in _tiered_toks(raw, max_terms=6):
            if sub not in _GENERIC_Q_WORDS and not sub.isdigit():
                entities.append(sub)
    # 2) Mid-sentence capitalized proper nouns / acronyms (skip token index 0 interrogative and pronoun I)
    words = re.findall(r"[A-Za-z0-9_.'/-]+", q)
    for idx, w in enumerate(words):
        clean_w = w.strip(".'/-_")
        if not clean_w or clean_w in ("I", "Im", "Ive", "Id", "Ill"):
            continue
        is_acronym_or_camel = any(c.isupper() for c in clean_w[1:]) or (len(clean_w) >= 2 and clean_w.isupper())
        is_mid_proper = idx > 0 and clean_w[0].isupper() and len(clean_w) >= 3
        if is_acronym_or_camel or is_mid_proper:
            for sub in _tiered_toks(clean_w, max_terms=4):
                if sub not in _GENERIC_Q_WORDS and not sub.isdigit():
                    entities.append(sub)
    return list(dict.fromkeys(entities))


def audit_premise_risk(rt: WatchdogRuntime, row: dict) -> dict:
    """Deterministic structural audit for Trigger (a) `Premise Watchdog`."""
    q = str(row.get("question") or "")
    mode = str(row.get("mode") or "direct")
    asks = row.get("asks")
    ans = str(row.get("answer") or row.get("draft_response") or "")
    deliv = sorted(set(row.get("delivered_turns") or []))

    if WC.is_abstain(ans, mode) or mode != "direct":
        return {"triggered": False, "reasons": []}
    if NON_PREMISE_QUERY_RE.search(q) or CONTRA_QUERY_RE.search(q) or COUNT_ACROSS_RE.search(q):
        return {"triggered": False, "reasons": []}

    has_attr = bool(PREMISE_ATTR_RE.search(q))
    has_hedge = bool(DRAFT_HEDGE_RE.search(ans))
    if asks == "other" and not has_hedge:
        return {"triggered": False, "reasons": []}

    # Lexical grounding check on named/technical entity tokens in User: turns (immune to plain-English paraphrases)
    entity_toks = _extract_named_entity_tokens(q)
    top_u = rt.rank_m0(q, scope="user", limit=6)
    check_tis = sorted(set(deliv) | set(top_u[:6]))
    u_blob = " ".join(
        _norm_u(WC.SYNTH_MARKER_RE.sub("", rt.turns[ti]["user_text"])).lower()
        for ti in check_tis
        if 0 <= ti < len(rt.turns)
    )
    u_words = set(re.findall(r"[a-z0-9]+", u_blob))
    missing_entities = [t for t in entity_toks if not any(_hit(w, t) for w in u_words)]
    zero_df_entities = [t for t in missing_entities if rt.m0_term_df(t, scope="user") == 0]
    weak_grounding = len(zero_df_entities) >= 1

    reasons: list[str] = []
    if has_attr:
        reasons.append("queried_attribute_presupposition")
    if has_hedge:
        reasons.append("draft_hedging")
    if weak_grounding:
        reasons.append(f"ungrounded_named_entity:{','.join(zero_df_entities[:4])}")
    return {
        "triggered": bool(reasons),
        "reasons": reasons,
        "missing_specific_tokens": missing_entities,
        "zero_df_tokens": zero_df_entities,
    }


def audit_omission_risk(rt: WatchdogRuntime, row: dict) -> dict:
    """Deterministic structural audit for Trigger (b) `Omission Watchdog`."""
    q = str(row.get("question") or "")
    mode = str(row.get("mode") or "direct")
    ans = str(row.get("answer") or row.get("draft_response") or "")
    deliv = sorted(set(row.get("delivered_turns") or []))

    if WC.is_abstain(ans, mode) or mode not in ("direct", "chronological_update") or not deliv:
        return {"triggered": False, "reasons": [], "unread_turns": []}
    if INITIAL_OR_NON_UPDATE_RE.search(q) or CONTRA_QUERY_RE.search(q):
        return {"triggered": False, "reasons": [], "unread_turns": []}

    max_deliv = max(deliv)
    deliv_set = set(deliv)
    valid_deliv = [ti for ti in deliv if 0 <= ti < len(rt.turns)]
    if not valid_deliv:
        return {"triggered": False, "reasons": [], "unread_turns": []}
    max_b = max(int(rt.turns[ti]["batch_num"]) for ti in valid_deliv)

    q_specific = [t for t in _tiered_toks(q, max_terms=18) if t not in _GENERIC_Q_WORDS]
    touched_nids = {n["nid"] for n in rt.nodes if deliv_set & set(_tis(n))}

    unread_turns: set[int] = set()
    reasons: list[str] = []

    # (b1) Unread strictly-later `u --(corrects)--> v` edge sharing specific subject tokens with question
    for v_nid in sorted(touched_nids):
        for u_nid in rt.corr_by_target.get(v_nid, ()):
            un = rt.meta[u_nid]
            if "contradiction_claim" in _tags(un):
                continue
            u_tis = [ti for ti in _tis(un) if ti > max_deliv and ti not in deliv_set]
            if not u_tis:
                continue
            u_words = set(re.findall(r"[a-z0-9]+", _norm_u(f"{un['title']} {un['text']}").lower()))
            shared = [t for t in q_specific if any(_hit(w, t) for w in u_words)]
            min_shared = 2 if len(q_specific) <= 3 else 3
            if len(shared) >= min_shared:
                # Skip if draft already mentions all numbers/values of the later node title
                title_nums = re.findall(r"\b\d+(?:\.\d+)?[a-zA-Z%]*\b", un["title"])
                if title_nums and all(num.lower() in ans.lower() for num in title_nums):
                    continue
                unread_turns.update(u_tis)
                reasons.append(f"unread_later_corrects:{u_nid}->{v_nid}")

    # (b2) Unread later-batch high-IDF Diary entry on current-value / cross-session query
    if not unread_turns and (mode == "chronological_update" or CURRENT_OR_ACROSS_RE.search(q)):
        rare_thresh = max(3, int(0.06 * max(1, len(rt.nodes))))
        rare_q = [t for t in q_specific if 0 < rt.diary_term_df(t) <= rare_thresh]
        if len(rare_q) >= 2:
            for idx in rt.query_diary_ranked(q, limit=4)[:3]:
                n = rt.nodes[idx]
                if int(n["batch_num"]) <= max_b:
                    continue
                n_all_tis = set(_tis(n))
                if n_all_tis & deliv_set:
                    continue
                n_later = [ti for ti in sorted(n_all_tis) if ti > max_deliv]
                if not n_later:
                    continue
                n_words = set(re.findall(r"[a-z0-9]+", _norm_u(f"{n['title']} {n['text']}").lower()))
                shared_rare = [t for t in rare_q if any(_hit(w, t) for w in n_words)]
                if len(shared_rare) >= 2:
                    unread_turns.update(n_later[:2])
                    reasons.append(f"unread_later_batch_node:{n['nid']}@B{n['batch_num']}")

    chosen_turns = sorted(t for t in unread_turns if 0 <= t < len(rt.turns))[:4]
    return {
        "triggered": bool(chosen_turns),
        "reasons": reasons,
        "unread_turns": chosen_turns,
    }


def audit_watchdog_triggers(
    rt: WatchdogRuntime,
    row: dict,
    enable_premise: bool = True,
    enable_omission: bool = True,
) -> dict:
    """Unified Silence-by-Default trigger router (`SILENT` | `PREMISE` | `OMISSION`)."""
    if enable_premise:
        pa = audit_premise_risk(rt, row)
        if pa["triggered"]:
            return {"trigger": "PREMISE", "reasons": pa["reasons"], "unread_turns": [], "detail": pa}
    if enable_omission:
        oa = audit_omission_risk(rt, row)
        if oa["triggered"]:
            return {"trigger": "OMISSION", "reasons": oa["reasons"], "unread_turns": oa["unread_turns"], "detail": oa}
    return {"trigger": "SILENT", "reasons": [], "unread_turns": [], "detail": {}}


# --------------------------------------------------------------------------- Isolated Scratchpads & Execution
def build_premise_scratchpad(rt: WatchdogRuntime, row: dict) -> tuple[str, dict]:
    """Build isolated top-10 M0 `User:` + `Assistant:` scratchpad (`~12-16 KB`)."""
    q = str(row["question"])
    deliv = [ti for ti in (row.get("delivered_turns") or []) if 0 <= ti < len(rt.turns)]
    fts_u = rt.rank_m0(q, scope="user", limit=8)
    fts_all = rt.rank_m0(q, scope="all", limit=8)
    ordered_candidates = list(dict.fromkeys(fts_u[:5] + deliv[:5] + fts_all[:6] + fts_u[5:] + deliv[5:]))
    selected = sorted(ordered_candidates[:10])

    blocks: list[str] = []
    for ti in selected:
        t = rt.turns[ti]
        u_clean = " ".join(WC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
        a_clean = " ".join(t["asst_text"].split())
        u_clip = center_clip(u_clean, q, 1050)
        a_clip = center_clip(a_clean, q, 650)
        blk = f"{turn_head(t)}\nUser: {u_clip}"
        if a_clip:
            blk += f"\nAssistant: {a_clip}"
        if ti + 1 < len(rt.turns) and (ti + 1) not in selected:
            nxt_u = " ".join(WC.SYNTH_MARKER_RE.sub("", rt.turns[ti + 1]["user_text"]).split())
            if nxt_u:
                blk += f"\n  [Next User Turn T{ti + 1} ({turn_date(rt.turns[ti + 1])})]: {WC.clip_utf8(nxt_u, 220)}"
        blocks.append(blk)

    pins = rt.matching_standing_pins(q, max_bytes=900)
    draft = str(row.get("draft_response") or row.get("answer") or "")
    payload = (
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== STANDING INSTRUCTIONS (apply format ONLY if trigger matches) ===\n"
        f"{chr(10).join(pins) if pins else '(none)'}\n\n"
        f"=== TOP-{len(selected)} VERBATIM M0 TURNS (User + Assistant) ===\n"
        f"{(chr(10) + chr(10)).join(blocks) if blocks else '(none)'}\n\n"
        f"=== MAIN DRAFT ANSWER (mode={row.get('mode')}) ===\n"
        f"{WC.clip_utf8(draft, 1400)}"
    )
    return payload, {"bytes": WC.nb(payload), "n_turns": len(selected), "turns": selected, "n_pins": len(pins)}


def build_omission_scratchpad(rt: WatchdogRuntime, row: dict, unread_turns: list[int]) -> tuple[str, dict]:
    q = str(row["question"])
    blocks: list[str] = []
    for ti in unread_turns[:4]:
        if 0 <= ti < len(rt.turns):
            t = rt.turns[ti]
            u_clean = " ".join(WC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
            a_clean = " ".join(t["asst_text"].split())
            blk = f"{turn_head(t)}\nUser: {center_clip(u_clean, q, 1400)}"
            if a_clean:
                blk += f"\nAssistant: {center_clip(a_clean, q, 600)}"
            blocks.append(blk)
    draft = str(row.get("draft_response") or row.get("answer") or "")
    payload = (
        f"=== USER QUESTION ===\n{q}\n\n"
        f"=== MAIN DRAFT ANSWER (read turns {row.get('delivered_turns')}) ===\n"
        f"{WC.clip_utf8(draft, 1400)}\n\n"
        f"=== UNREAD STRICTLY-LATER M0 TURNS ===\n"
        f"{(chr(10) + chr(10)).join(blocks)}"
    )
    return payload, {"bytes": WC.nb(payload), "unread_turns": unread_turns[:4]}


def format_delta_card(rt: WatchdogRuntime, turn_idx: int, quote: str, summary: str) -> str:
    """Format a quote-pinned delta card guaranteed `< 400 B` (`<= 396 B`)."""
    ti = turn_idx if 0 <= turn_idx < len(rt.turns) else 0
    dt_str = turn_date(rt.turns[ti]) if rt.turns else "unknown"
    q_clean = " ".join(str(quote or "").strip().strip('"').split())
    s_clean = " ".join(str(summary or "").strip().split())
    prefix = f"[Watchdog Delta | T{ti} ({dt_str})]: "
    q_part = WC.clip_utf8(q_clean, 150)
    rem = max(40, DELTA_CARD_MAX_BYTES - WC.nb(prefix) - WC.nb(q_part) - 8)
    s_part = WC.clip_utf8(s_clean, rem)
    card = f'{prefix}"{q_part}" -> {s_part}'
    if WC.nb(card) > DELTA_CARD_MAX_BYTES:
        card = WC.clip_utf8(card, DELTA_CARD_MAX_BYTES)
    return card


def _validate_premise_verdict(content: str) -> str | None:
    try:
        o = WC.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or o.get("verdict") not in ("KEEP", "ABSTAIN"):
        return "bad_verdict"
    if o["verdict"] == "ABSTAIN":
        resp = str(o.get("response") or "").strip()
        if not resp.startswith(WC.ABSTAIN_PHRASE):
            return "bad_abstain_phrase"
    return None


def _validate_omission_verdict(content: str) -> str | None:
    try:
        o = WC.parse_json_loose(content)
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
        o = WC.parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:60]
    if not isinstance(o, dict) or not str(o.get("response") or "").strip():
        return "empty_revision"
    return None


def watchdog_sig(enable_premise: bool = True, enable_omission: bool = True) -> str:
    return WC.sha256_hex(
        WATCHDOG_VERSION
        + SYSTEM_PREMISE_WATCHDOG
        + SYSTEM_OMISSION_WATCHDOG
        + SYSTEM_DELTA_REVISER
        + str(
            (
                enable_premise,
                enable_omission,
                PREMISE_ATTR_RE.pattern,
                DRAFT_HEDGE_RE.pattern,
                NON_PREMISE_QUERY_RE.pattern,
                INITIAL_OR_NON_UPDATE_RE.pattern,
                DELTA_CARD_MAX_BYTES,
            )
        )
    )[:10]


def run_watchdog_on_probe(
    rt: WatchdogRuntime,
    row: dict,
    model_call: Callable[[list[dict], Callable[[str], str | None]], dict],
    enable_premise: bool = True,
    enable_omission: bool = True,
) -> dict:
    """Execute Silence-by-Default Watchdog Branch on one probe.

    Returns dict with `triggered`, `trigger_type`, `action_taken`, `answer`, `mode`, `delta_card`, `usd`, etc.
    """
    orig_ans = str(row.get("answer") or "")
    orig_mode = str(row.get("mode") or "direct")
    audit = audit_watchdog_triggers(rt, row, enable_premise=enable_premise, enable_omission=enable_omission)

    if audit["trigger"] == "SILENT":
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
            "usd": 0.0,
        }

    if audit["trigger"] == "PREMISE":
        payload, meta = build_premise_scratchpad(rt, row)
        msgs = [
            {"role": "system", "content": SYSTEM_PREMISE_WATCHDOG},
            {"role": "user", "content": payload},
        ]
        rec = model_call(msgs, _validate_premise_verdict)
        usd = round(WC.LEDGER.usd(WC.GLM, rec.get("usage")), 6)
        try:
            obj = WC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}
        verdict = obj.get("verdict")
        conf = str(obj.get("confidence") or "").lower()
        resp = str(obj.get("response") or "").strip()
        if verdict == "ABSTAIN" and conf == "high" and resp.startswith(WC.ABSTAIN_PHRASE):
            new_ans = WC.format_final_response(resp, "abstain", row["question"])
            return {
                "triggered": True,
                "trigger_type": "PREMISE",
                "reasons": audit["reasons"],
                "action_taken": "VETO_ABSTAIN",
                "answer": new_ans,
                "mode": "abstain",
                "edited": new_ans != orig_ans,
                "injected_bytes": WC.nb(new_ans),
                "delta_card": None,
                "watchdog_reason": obj.get("reason"),
                "scratchpad_meta": meta,
                "usd": usd,
            }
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
            "watchdog_reason": obj.get("reason"),
            "scratchpad_meta": meta,
            "usd": usd,
        }

    # audit["trigger"] == "OMISSION"
    unread = audit["unread_turns"]
    payload, meta = build_omission_scratchpad(rt, row, unread)
    msgs = [
        {"role": "system", "content": SYSTEM_OMISSION_WATCHDOG},
        {"role": "user", "content": payload},
    ]
    rec1 = model_call(msgs, _validate_omission_verdict)
    usd = WC.LEDGER.usd(WC.GLM, rec1.get("usage"))
    try:
        obj1 = WC.parse_json_loose(rec1.get("content") or "")
    except Exception:  # noqa: BLE001
        obj1 = {}
    obj1 = obj1 if isinstance(obj1, dict) else {}

    if obj1.get("verdict") == "EMIT_DELTA" and str(obj1.get("confidence") or "").lower() == "high":
        ti = int(obj1.get("turn_idx") if isinstance(obj1.get("turn_idx"), int) else unread[0])
        card = format_delta_card(rt, ti, str(obj1.get("verbatim_quote") or ""), str(obj1.get("delta_summary") or ""))
        pins = rt.matching_standing_pins(row["question"], max_bytes=700)
        rev_user = (
            f"=== USER QUESTION ===\n{row['question']}\n\n"
            f"=== STANDING INSTRUCTIONS ===\n{chr(10).join(pins) if pins else '(none)'}\n\n"
            f"=== DRAFT ANSWER (mode={orig_mode}) ===\n{orig_ans}\n\n"
            f"=== VERIFIED QUOTE-PINNED DELTA CARD (<400 B) ===\n{card}"
        )
        rec2 = model_call(
            [
                {"role": "system", "content": SYSTEM_DELTA_REVISER},
                {"role": "user", "content": rev_user},
            ],
            _validate_revision,
        )
        usd += WC.LEDGER.usd(WC.GLM, rec2.get("usage"))
        try:
            obj2 = WC.parse_json_loose(rec2.get("content") or "")
        except Exception:  # noqa: BLE001
            obj2 = {}
        obj2 = obj2 if isinstance(obj2, dict) else {}
        rev_resp = str(obj2.get("response") or "").strip()
        rev_mode = str(obj2.get("mode") or orig_mode)
        if rev_mode not in ("direct", "chronological_update"):
            rev_mode = orig_mode
        if rev_resp:
            new_ans = WC.format_final_response(rev_resp, rev_mode, row["question"])
            return {
                "triggered": True,
                "trigger_type": "OMISSION",
                "reasons": audit["reasons"],
                "action_taken": "REVISED_DELTA",
                "answer": new_ans,
                "mode": rev_mode,
                "edited": new_ans != orig_ans,
                "injected_bytes": WC.nb(card),
                "delta_card": card,
                "scratchpad_meta": meta,
                "usd": round(usd, 6),
            }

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
        "watchdog_reason": obj1.get("reason"),
        "scratchpad_meta": meta,
        "usd": round(usd, 6),
    }
