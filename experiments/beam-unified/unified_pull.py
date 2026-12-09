"""100% Unified Zero-Branch SMASH Pull Architecture across all conversation horizons (100K-10M+).

Design invariants (verified offline at $0 in test_unified.py):
1. ZERO scale branches: no `scale == ...`, no `len(nodes) > 900`, no conversation-ID switches.
   Every adaptation is strictly driven by rendered byte budgets or natural graph properties.
2. Always-on O(active) Pins (<= 16,000 B) with Same-Tier Supersession Guard:
   - Pin v is superseded by u --(corrects)--> v ONLY when u is itself a pin candidate and
     `"contradiction_claim"` is not in u's tags; v's turn span is unioned into u.
   - Broadened ACTIVE_RULE_RE (`prefer(?:s|ence|red)?`); `[PREF]` tags preserved on passive
     preference entries in inlined L1 lines and SPINE FRAME.
3. Always-on L2 Macro-Spine + Byte-Driven L1 Inline (`bytes(L1) <= 96,000 B`):
   - Always includes L2 Macro-Spine (B1..B_last session-date summary table).
   - Inlines full L1 D-Spine whenever `bytes(L1) <= 96,000`; otherwise emits dynamic SPINE FRAME.
4. Unified C-native SQLite FTS5 (`_norm_u` + `_tiered_toks` + User-Weighted BM25/IDF):
   - Zero pure-Python BM25; indexes lossless M0 turns and Diary entries with `_norm_u`.
   - Ranks `search_m0` (top-16) and `QUESTION FRAME` (top-6) with `bm25(m0, 0.0, 0.0, 2.0, 1.0)`
     plus per-term C-native FTS5 IDF.
5. Pure-Python `closure_bfs_py` (< 0.5 ms):
   - Exact transitive Cl_T(S) closure (outgoing `requires` + bidirectional `corrects`/`supplements`)
     without Go IPC or premature 24 KB BFS truncation.
6. Byte-Budgeted `inspect_d_closure`:
   - For `all_days` / `batches=[...]`: unpaged (`cursor=null`) if rendered bytes <= 160,000 B;
     1-page <= 48 KB (`cursor=null`) batch-stratified overview if > 160,000 B and > 3 batches;
     48 KB pagination otherwise. Query/nid closures paginate at 48 KB.
7. Unified Hybrid Verbatim+Diary `scan_timeline` (`<= 32,000 B`):
   - `q_t = max(1, 100 // nbat)` verbatim user M0 turns + `q_d = 44 // nbat` complementary
     deduplicated `[User]` Diary digests (`0` extra Diary lines when `nbat > 44`).
8. Completeness, Reasoning, and Prompt Contract:
   - `scan_d_all` + `CompletenessReceipt`, `No-Step-0-Final` (disallows `action="final"` at
     `step == 0`), and deterministic `date_diff` alongside all 5 retrieval tools.
   - Carries forward softened Rule A, Rule C full milestone chain (`v1 -> v2 -> ... -> latest`),
     and EO collaborator/phase-folding clause.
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
from pathlib import Path
from typing import Callable

try:
    from . import unified_core as C
except ImportError:  # pragma: no cover - direct script execution
    import unified_core as C  # type: ignore[no-redef]

# --------------------------------------------------------------------------- Unified Budgets & Constants
VERSION = "smash-unified-v1"
PAGE_TURNS = 24_000
CHUNK_OVER = 48_000
CHUNK_SIZE = 24_000

PIN_BUDGET = 16_000
L1_INLINE_BUDGET = 96_000
DIARY_UNPAGED_BUDGET = 160_000
DIARY_PAGE = 48_000
SCAN_BUDGET = 32_000
SCAN_D_BUDGET = 28_000
SCAN_D_CAP = 180

SEARCH_M0_TOP = 16
FRAME_K = 6
FRAME_SNIP = 300
PREVIEW_BYTES = 250
SPINE_FRAME_L1 = 25
SPINE_FRAME_PREF = 8
MAX_TOOL_ROUNDS = 8

INSTR_TAGS = ("instruction", "constraint", "convention", "standing_instruction")
ACTIVE_RULE_RE = re.compile(
    r"\b(always|never|must|avoid|standing|prefer(?:s|ence|red)?|format|include|exclude|respond|"
    r"when(?:ever)?|every|utc|bullet|json|table)\b",
    re.I,
)
YOU_ASST_RE = re.compile(
    r"\b(?:how|what|why) did you\b|\byou (?:recommend|suggest|organiz|structur|propos|introduc)",
    re.I,
)
UNIT_SPLIT_RE = re.compile(r"(\d)([A-Za-z]{1,6})\b")

RETRIEVAL_TOOLS = frozenset({"read_turns", "search_m0", "inspect_d_closure", "scan_timeline", "scan_d_all"})
ALL_TOOLS = RETRIEVAL_TOOLS | {"date_diff", "read_diary"}
ACTIONS = ALL_TOOLS | {"final"}

# --------------------------------------------------------------------------- Single Unified System Prompt
SYSTEM_UNIFIED = """You answer a user's question about their own long history of chats with an assistant.
You are given a MAP of the history, not the evidence: the active STANDING USER INSTRUCTIONS & RULES (with a PinReceipt),
the L2 MACRO-SESSION SPINE (one line per session B1..B_last with date, turn range, entry/correction counts, tags, and sample
titles), plus either the full L1 DIARY SPINE (one line per entry: [nid|day|batch|turn range|corr->entries it corrects] title)
when it fits in budget or a SPINE FRAME (top relevant L1 Diary & [PREF] entries). The verbatim chat log (M0) is the evidence.
Spine lines marked [PREF] are passive preference entries kept out of active pins; additional passive preferences are searchable
via scan_d_all(query, tag="preference"); if the question matches one, read_turns its turns.
The QUESTION FRAME lists the turns where the question's own words occur (User text, or User+Assistant for "you" questions):
answer from them first and put values from other sessions in one parenthetical, unless the question explicitly asks for the
full timeline/history.
Reply with ONE JSON object per step. You MUST call at least one verification tool before emitting "final" (action="final" is
disallowed at step 0). Tools (at most 8 tool steps, then you must answer):
- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "all" (adds Assistant advice/code),
  "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> top 16 turns with previews centered on the match, each tagged
  matched_in: user | asst_only.
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>"} -> whole verbatim turns (User +
  Assistant), 24,000 bytes per page; pass the returned cursor for the next page. Ask for at most 5 turns per call.
- {"action": "scan_timeline", "query": null | "<keywords>", "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} ->
  hybrid batch-stratified timeline across B1..B_last (or batch_range): top user-scoped verbatim M0 turns ([T#|date] text) plus
  complementary deduplicated [User] Diary digests ([nid|date|T_start..T_end] title: summary) per batch best matching the query
  (<= 32 KB).
- {"action": "scan_d_all", "query": "<keywords>", "tag": null | "<tag>", "batch_range": null | [b_lo, b_hi],
  "cursor": null | "<cursor>"} -> tiered IDF search across ALL Diary entries of B1..B_last (or batch_range; <= 180/page,
  <= 28 KB) + CompletenessReceipt.
- {"action": "inspect_d_closure", "nids": [<nid>, ...] | null, "query": null | "<keywords>", "batches": null | [<int>, ...],
  "all_days": false, "cursor": null} -> full Diary entries: transitive graph closure Cl_T(S) around nids/query (48 KB/page),
  or for batches/all_days either all selected entries unpaged (when <= 160 KB) or a 1-page <= 48 KB batch-stratified overview
  (cursor=null) when larger.
- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.
Answer: {"action": "final", "mode": "direct" | "chronological_update" | "contradiction" | "abstain" | "ordered_list",
         "asks": "past_user_fact" | "other", "supporting_chat_ids": [<int>, ...], "response": "<answer to the user>"}
"asks" is "past_user_fact" when the question asks for a fact, detail, date, number, event, person or reason from the user's
own past (what they or a named third party said, did, had or decided), and "other" for advice, how-to, instructions,
summaries and orderings. Rules, applied to what the question asks:
A. Past facts about the user: verify them in M0 (spine turn ranges or search_m0, then read_turns). What the User says or confirms
   is a fact; an Assistant suggestion is not, unless the user adopted it. If the question presupposes a detail (a named event,
   meeting or document; how or why one thing led to another; what something only named contains; the user's life outside the
   chats), a User turn must state it itself; chat days, general context, preset names, and Assistant explanations are not it, so
   never relabel, infer, or assemble them. If no turn states the asked detail, use mode "abstain" and emit that single sentence
   without adding related background facts: "Based on the provided chat, there is no information related to <the full detail
   asked>." (plus any triggered standing format rule). Each turn header gives its session_date and the event_dates in the user's
   text; date an event by its event date. For an interval, date each event by the date first set for it; if it was later
   rescheduled or two dates are recorded, run date_diff on both, give the interval from the original date first, and state the
   alternate-anchor interval in one parenthetical sentence.
B. Advice, how-to, summaries and counts: use the full User + Assistant turns. If a standing instruction's trigger matches,
   visibly apply it in all modes, even when abstaining on a missing fact (state what is missing in one sentence, then give any
   cited deadlines/times in the instructed form, e.g. 24-hour "17:00 UTC"); apply only matching ones. Never abstain on a
   forward-looking request. For advice / "how would you suggest" questions, call search_m0(query="<domain + tools>", scope="all")
   + read_turns to verify exact versions/scales, and include a worked calculation using the user's recorded numbers when relevant.
   For summaries, pick the topic's active batches or date window from the L2/L1 SPINE and call inspect_d_closure(batches=[...])
   or scan_timeline(query=..., batch_range=[b_lo, b_hi]) once (never loop inspect_d_closure cursors), then read_turns on 3-8 key
   milestone turns for verbatim tools, libraries, versions, functions, numbers, dates and outcomes. For counts, comparisons and
   "across sessions" questions, call scan_d_all(query=...) FIRST (scope batch_range if localized; check corr-> superseding
   pairs), cover the whole timeline, and read_turns on every distinct qualifying item.
C. Only when asked for the current value of one named thing whose exact same subject changed: give the latest value and list
   all recorded milestone values from earliest to latest (v1 -> v2 -> ... -> latest) rather than only the final two values
   (mode "chronological_update"); a differently named or broader figure is a separate fact, and no interval date changes. Only
   on direct "Have I / Did I ...?" questions where a User turn claims "never" doing/using X against turns showing X (never on
   intervals/counts/comparisons), use mode "contradiction": say there is contradictory information, describe both conflicting
   statements with dates/turns, explicitly state which statement is backed by the multi-turn implementation evidence/code, and
   end by asking "Could you clarify which statement is correct?"; answer other questions from the turns recording the events.
Ordering questions ("in order", "Mention ONLY N items"): map any date window to batch_range=[b_lo, b_hi] and call
scan_timeline(query="<topic keywords>", batch_range=...) first to get the hybrid verbatim+Diary timeline across B1..B_last
(read_turns on unverified milestones if needed); mode "ordered_list"; exactly N plain lines in time order starting from the
first session, grouping consecutive turns of the same phase into one stage-level line; each line 10-20 words naming both the
stage and its concrete example or mechanism; no numbering or preamble. Cross-reference the L2/L1 SPINE batches (B1..B_last) and
the scan_timeline batches, and distribute the N lines proportionally across the active batches from first to last rather than
front-loading B1-B2. Preserve distinct named-collaborator, specific tool, or portal sub-threads alongside primary milestones
when scan_timeline surfaces them. When more than N milestones exist, fold adjacent minor updates into one combined phase line
rather than skipping intermediate versions or incidents.
Multi-fact questions (lists, counts, comparisons, orderings, progressions): in the final object put a "checklist" field BEFORE
"response", listing each in-scope item as {"turn": <int>, "event_date": "<date or null>", "fact": "<short>"} from the turns
you read; then make sure the response includes every in-scope item of the checklist."""

FORCE_FINAL = (
    'Tool budget reached. Return ONLY one JSON object with "action": "final", "mode", '
    '"supporting_chat_ids" and "response", following all rules.'
)

# --------------------------------------------------------------------------- Helpers: Tags, Spans, Dates, Tokenization
_STOP = frozenset(
    "the a an and or of to in on for with my i me you your was were is are did do does what when where which who "
    "how why that this it at by from as be been have has had about any there their they we our can could should "
    "would will into than then also just more most some such only over after before during between".split()
)
_TECH_2CHAR = frozenset({"ms", "ui", "ci", "cd", "db", "rl", "qa", "go", "js", "py", "ts", "io", "os", "ip", "id"})

_MON = {m[:3]: i for m, i in C.MONTHS.items()}
_MON_RE = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)"
)
_D1 = re.compile(_MON_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?")
_D2 = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON_RE + r"\b\.?(?:,?\s+(\d{4}))?")
_D3 = re.compile(r"\b(20\d\d|19\d\d)-(\d{2})-(\d{2})\b")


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


def turn_date(t: dict) -> str:
    return t.get("real_date") or t["iso_date"]


def node_day(n: dict) -> str:
    return n.get("real_day") or n["day"]


def _norm_u(s: str) -> str:
    """Append digit+unit splits (e.g., `300ms` -> `300ms 300 ms`) for C-native FTS5 recall."""
    ex = [f"{m.group(1)} {m.group(2)}" for m in UNIT_SPLIT_RE.finditer(s)]
    return (s + " " + " ".join(ex)) if ex else s


def _tiered_toks(query: str, max_terms: int = 16) -> list[str]:
    """Tokenize queries preserving digits (e.g., 14, 85) and 2-char technical tokens (ui, db, ci, ms)."""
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


def _fts_or_expr(query: str, max_terms: int = 24) -> str:
    toks = _tiered_toks(query, max_terms=max_terms)
    return " OR ".join(f'"{t}"' for t in toks) if toks else ""


def _rule_tokens(n: dict) -> set[str]:
    s = f"{n.get('title', '')} {str(n.get('text', ''))[:240]}".lower()
    return {w for w in re.findall(r"[a-z0-9]{3,}", s) if w not in _STOP}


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
    ev = event_dates(C.SYNTH_MARKER_RE.sub("", t["user_text"]), sd)
    evs = ", ".join(f'{iso} ("{raw}")' for iso, raw in ev) if ev else "none"
    return (
        f"[Turn {t['turn_idx']} | Batch {t['batch_num']} | session_date: {sd} ({t['time_anchor']}) | "
        f"ChatIDs: {','.join(map(str, t['msg_ids']))} | event_dates: {evs}]"
    )


def _hit(word: str, term: str) -> bool:
    return word == term or (len(term) >= 5 and len(word) >= 5 and word[:5] == term[:5])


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


def matched_in(t: dict, query: str) -> str:
    terms = _tiered_toks(query, max_terms=24)
    u = _norm_u(C.SYNTH_MARKER_RE.sub("", t["user_text"])).lower()
    return "user" if any(_hit(w, x) for w in re.findall(r"[a-z0-9]+", u) for x in terms) else "asst_only"


def render_turn(t: dict) -> str:
    u_txt = C.SYNTH_MARKER_RE.sub("", t["user_text"])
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


# --------------------------------------------------------------------------- Always-On O(active) Pins (Tweak 1)
def render_active_pins(
    nodes: list[dict],
    edges: list[dict],
    max_bytes: int = PIN_BUDGET,
) -> tuple[str, dict]:
    """Always-on O(active) Frontier-Compacted Pins (<= 16,000 B) with Same-Tier Supersession Guard.

    Tweak 1:
    - A pin candidate v is marked superseded by u --(corrects)--> v ONLY when:
        (a) u is itself in pin_candidate_nids (same-tier guard), AND
        (b) "contradiction_claim" is NOT in _tags(u).
    - When v is superseded by u, v's turn span (T_lo..T_hi) is unioned transitively into u.
    - ACTIVE_RULE_RE includes `prefer(?:s|ence|red)?` and `standing`.
    """
    pin_candidates: dict[str, tuple[int, dict]] = {}
    all_pref_nids: set[str] = set()
    for n in nodes:
        tg = _tags(n)
        if "preference" in tg:
            all_pref_nids.add(n["nid"])
        is_t0 = any(t in INSTR_TAGS for t in tg)
        is_t1 = (not is_t0) and ("preference" in tg) and bool(ACTIVE_RULE_RE.search(f"{n['title']} {n['text']}"))
        if is_t0 or is_t1:
            pin_candidates[n["nid"]] = (0 if is_t0 else 1, n)

    pin_candidate_nids = set(pin_candidates.keys())

    # Same-tier supersession guard + transitive turn-span preservation
    superseded: set[str] = set()
    supersedes_children: dict[str, list[str]] = collections.defaultdict(list)
    for e in edges:
        if e.get("kind") != "corrects":
            continue
        u, v = e.get("source_nid"), e.get("target_nid")
        if not u or not v or u == v:
            continue
        if v not in pin_candidate_nids or u not in pin_candidate_nids:
            continue
        if "contradiction_claim" in _tags(pin_candidates[u][1]):
            continue
        superseded.add(v)
        supersedes_children[u].append(v)

    def _collect_span(nid: str) -> tuple[int, int]:
        vis = {nid}
        q = collections.deque([nid])
        t_lo, t_hi = 10**9, -1
        while q:
            cur = q.popleft()
            tis = _tis(pin_candidates[cur][1])
            if tis:
                t_lo = min(t_lo, tis[0])
                t_hi = max(t_hi, tis[-1])
            for child in supersedes_children.get(cur, ()):
                if child not in vis:
                    vis.add(child)
                    q.append(child)
        return t_lo, t_hi

    active_candidates: list[tuple[int, dict, set[str], int, int]] = []
    for n in nodes:
        nid = n["nid"]
        if nid not in pin_candidate_nids or nid in superseded:
            continue
        tier, node = pin_candidates[nid]
        t_lo, t_hi = _collect_span(nid)
        active_candidates.append((tier, node, _rule_tokens(node), t_lo, t_hi))

    # Jaccard >= 0.65 frontier compaction
    clusters: list[dict] = []
    for tier, n, toks, t_lo, t_hi in active_candidates:
        merged = False
        if toks:
            for cl in clusters:
                ct = cl["tokens"]
                if not ct:
                    continue
                union = len(toks | ct)
                if union > 0 and (len(toks & ct) / union) >= 0.65:
                    cl["head"] = n
                    cl["tier"] = min(cl["tier"], tier)
                    cl["first_turn"] = min(cl["first_turn"], t_lo)
                    cl["last_turn"] = max(cl["last_turn"], t_hi)
                    cl["tokens"] = toks
                    cl["merged_count"] += 1
                    cl["member_nids"].add(n["nid"])
                    merged = True
                    break
        if not merged:
            clusters.append(
                {
                    "tier": tier,
                    "head": n,
                    "first_turn": t_lo,
                    "last_turn": t_hi,
                    "tokens": toks,
                    "merged_count": 1,
                    "member_nids": {n["nid"]},
                }
            )

    clusters.sort(key=lambda c: (c["tier"], c["first_turn"], int(c["head"]["batch_num"]), c["head"]["nid"]))
    hdr = "=== ACTIVE STANDING USER INSTRUCTIONS & RULES (frontier-compacted; apply ONLY if question matches trigger) ==="
    receipt_reserve = 220
    lines: list[str] = []
    delivered_clusters: list[dict] = []
    used = C.nb(hdr) + 1
    for cl in clusters:
        h = cl["head"]
        clip_b = 220 if cl["tier"] == 0 else 140
        body = C.clip_utf8(" ".join(str(h["text"]).split()), clip_b)
        if cl["first_turn"] < 10**9 and cl["last_turn"] >= 0:
            sp = f"T{cl['first_turn']}..T{cl['last_turn']}" if cl["last_turn"] > cl["first_turn"] else f"T{cl['first_turn']}"
        else:
            sp = _span(h)
        ln = f"- [{h['nid']}|B{h['batch_num']}|{node_day(h)}|{sp}|tags={','.join(_tags(h)[:4])}] {h['title']}: {body}"
        ln_b = C.nb(ln) + 1
        if used + ln_b + receipt_reserve > max_bytes:
            break
        lines.append(ln)
        delivered_clusters.append(cl)
        used += ln_b

    delivered = len(delivered_clusters)
    omitted = len(clusters) - delivered
    if not lines:
        lines.append("(none recorded)")

    def _mk_receipt(deliv: int, omit: int) -> str:
        if omit > 0:
            return (
                f"[PinReceipt: delivered={deliv}/{len(clusters)} active rules; "
                f'+{omit} lower-tier rules & passive preferences searchable via scan_d_all(query, tag="preference")]'
            )
        return (
            f"[PinReceipt: delivered={deliv}/{len(clusters)} active rules; "
            f'passive preferences searchable via scan_d_all(query, tag="preference")]'
        )

    receipt = _mk_receipt(delivered, omitted)
    out = hdr + "\n" + "\n".join(lines) + "\n" + receipt
    while C.nb(out) > max_bytes and len(delivered_clusters) > 0:
        lines.pop()
        delivered_clusters.pop()
        delivered = len(delivered_clusters)
        omitted = len(clusters) - delivered
        receipt = _mk_receipt(delivered, omitted)
        out = hdr + "\n" + ("\n".join(lines) if lines else "(none recorded)") + "\n" + receipt

    delivered_nids: set[str] = set()
    for cl in delivered_clusters:
        delivered_nids |= cl["member_nids"]
    passive_pref_nids = all_pref_nids - delivered_nids

    meta = {
        "candidates_raw": len(pin_candidates),
        "superseded_pruned": len(superseded),
        "clusters_after_jaccard": len(clusters),
        "delivered": delivered,
        "omitted": omitted,
        "bytes": C.nb(out),
        "delivered_nids": delivered_nids,
        "passive_pref_nids": passive_pref_nids,
    }
    return out, meta


# --------------------------------------------------------------------------- Unified Zero-Branch Runtime
class Runtime:
    """100% Unified Zero-Branch SMASH Pull Runtime across all conversation scales (100K-10M+)."""

    def __init__(self, conv: dict, diary: dict):
        self.cid = str(conv["conversation_id"])
        self.m0 = C.build_m0_store(conv)
        self.turns = self.m0["turns"]
        self.batch_real_date = {b["batch_num"]: (b.get("real_date") or b["iso_date"]) for b in self.m0["batches"]}
        self.batch_nums = [b["batch_num"] for b in self.m0["batches"]]

        self.diary = diary
        self.nodes = list(self.diary["nodes"])
        self.edges = list(self.diary.get("edges") or [])
        for n in self.nodes:
            if "real_day" not in n:
                n["real_day"] = self.batch_real_date.get(int(n["batch_num"]), n["day"])

        self.meta = {n["nid"]: n for n in self.nodes}
        self.order = {n["nid"]: i for i, n in enumerate(self.nodes)}

        # Build adjacency for pure-Python Cl_T(S) closure (< 0.5 ms)
        self.corr_by_src: dict[str, list[str]] = collections.defaultdict(list)
        self.closure_adj: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
        for e in self.edges:
            k, u, v = e.get("kind"), e.get("source_nid"), e.get("target_nid")
            if k == "corrects" and u and v:
                self.corr_by_src[u].append(v)
            if u in self.meta and v in self.meta:
                if k == "requires":
                    self.closure_adj[u].append((v, e))
                elif k in ("corrects", "supplements"):
                    self.closure_adj[u].append((v, e))
                    self.closure_adj[v].append((u, e))

        # Always-on C-native SQLite FTS5 (zero pure-Python BM25)
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self._chunks: dict[int, list[str]] = {}
        self._diary_df: dict[str, int] = {}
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
                    _norm_u(C.SYNTH_MARKER_RE.sub("", t["user_text"])),
                    _norm_u(t["asst_text"]),
                )
                for t in self.turns
            ],
        )

        self.db.execute(
            "CREATE VIRTUAL TABLE diary_fts USING fts5("
            "idx UNINDEXED, nid UNINDEXED, b_num UNINDEXED, is_pref UNINDEXED, "
            "title, tags, body, tokenize='porter unicode61')"
        )
        d_rows = []
        for idx, n in enumerate(self.nodes):
            tg = _tags(n)
            is_p = ("preference" in tg) or any(t in INSTR_TAGS for t in tg)
            d_rows.append(
                (
                    idx,
                    n["nid"],
                    int(n["batch_num"]),
                    "1" if is_p else "0",
                    _norm_u(n["title"]),
                    _norm_u(" ".join(tg)),
                    _norm_u(n["text"]),
                )
            )
        self.db.executemany(
            "INSERT INTO diary_fts (idx, nid, b_num, is_pref, title, tags, body) VALUES (?, ?, ?, ?, ?, ?, ?)",
            d_rows,
        )

        # Always-on O(active) pins (<= 16 KB) with Tweak 1 same-tier supersession guard
        self.conv_block, self.pin_meta = render_active_pins(self.nodes, self.edges, PIN_BUDGET)
        self.pref_tag: set[str] = set(self.pin_meta["passive_pref_nids"])

        # Always-on L2 Macro-Spine + Byte-Driven L1 Inline (<= 96,000 B)
        self.l2_spine = self.render_l2_macro_spine()
        self.l1_spine = self.render_l1_d_spine()
        self.l1_bytes = C.nb(self.l1_spine)
        self.l1_inline = self.l1_bytes <= L1_INLINE_BUDGET
        self.spine = f"{self.l2_spine}\n\n{self.l1_spine}" if self.l1_inline else self.l2_spine

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> Runtime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def push(self, probe: dict | None = None) -> tuple[str, str]:
        return self.conv_block, self.spine

    # ------------------------------------------------------------------ L2 Macro-Spine & L1 D-Spine
    def _fmt_l1_spine_line(self, n: dict) -> str:
        cr = ("|corr->" + ",".join(self.corr_by_src[n["nid"]])) if self.corr_by_src.get(n["nid"]) else ""
        pt = "[PREF] " if n["nid"] in self.pref_tag else ""
        return f"[{n['nid']}|{node_day(n)}|B{n['batch_num']}|{_span(n)}{cr}] {pt}{n['title']}"

    def render_l1_d_spine(self) -> str:
        lines = [self._fmt_l1_spine_line(n) for n in self.nodes]
        hdr = (
            f"=== L1 DIARY SPINE (all {len(lines)} entries in turn order; one line each: "
            f"[nid|day|batch|turn range|corr->entries it corrects] title) ==="
        )
        return hdr + "\n" + "\n".join(lines)

    def render_l2_macro_spine(self) -> str:
        """Deterministic 1-line-per-session summary table across B1..B_last (question-independent, KV-cached)."""
        by_b: dict[int, list[dict]] = collections.defaultdict(list)
        for n in self.nodes:
            by_b[int(n["batch_num"])].append(n)
        corr_per_b: collections.Counter = collections.Counter()
        for e in self.edges:
            if e.get("kind") == "corrects":
                sn = self.meta.get(e.get("source_nid"))
                if sn is not None:
                    corr_per_b[int(sn["batch_num"])] += 1

        lines: list[str] = []
        for b_meta in self.m0["batches"]:
            b = b_meta["batch_num"]
            ns = by_b.get(b, [])
            rday = b_meta.get("real_date") or b_meta["iso_date"]
            btis = b_meta["turn_indices"]
            t_span = f"T{btis[0]}..T{btis[-1]}" if btis else "T?"
            if not ns:
                lines.append(f"[B{b}|{rday}|{t_span}|0n|0corr|tags:-] (no entries)")
                continue
            tag_cnt: collections.Counter = collections.Counter()
            for n in ns:
                for tg in _tags(n):
                    if tg != "session_turn":
                        tag_cnt[tg] += 1
            top_tags = [tg for tg, _ in tag_cnt.most_common(4)] or ["session"]
            pick_idxs = list(dict.fromkeys([0, len(ns) // 2, len(ns) - 1]))
            titles: list[str] = []
            for pi in pick_idxs:
                t_clip = C.clip_utf8(" ".join(str(ns[pi]["title"]).split()), 40)
                if t_clip and t_clip not in titles:
                    titles.append(t_clip)
            lines.append(
                f"[B{b}|{rday}|{t_span}|{len(ns)}n|{corr_per_b[b]}corr|tags:{','.join(top_tags)}] {' ; '.join(titles)}"
            )
        last_b = self.batch_nums[-1] if self.batch_nums else 0
        hdr = (
            f"=== L2 MACRO-SESSION SPINE (all {len(lines)} sessions B1..B{last_b}; 1 line/session; "
            f"use scan_d_all / scan_timeline / inspect_d_closure to drill in) ==="
        )
        return hdr + "\n" + "\n".join(lines)

    # ------------------------------------------------------------------ C-Native SQLite FTS5 Search (Tweak 3)
    def rank_m0(
        self,
        query: str,
        scope: str = "user",
        batch: int | None = None,
        batch_range: tuple[int, int] | None = None,
        limit: int = 48,
    ) -> list[int]:
        """Unified C-native SQLite FTS5 M0 ranking:
        - Tokenized with `_tiered_toks` (preserving digits & 2-char technical tokens).
        - Combines user-weighted `bm25(m0, 0.0, 0.0, 2.0, 1.0)` with per-term C-native FTS5 IDF via RRF.
        - < 3 ms, zero pure-Python BM25.
        """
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

    def _query_diary_fts(self, query: str, limit: int | None = None, only_pref: bool = False) -> list[int]:
        expr = _fts_or_expr(query, max_terms=28)
        if not expr:
            return []
        sql = "SELECT idx FROM diary_fts WHERE diary_fts MATCH ?"
        params: list = [expr]
        if only_pref:
            sql += " AND is_pref = '1'"
        sql += " ORDER BY bm25(diary_fts, 0.0, 0.0, 0.0, 0.0, 3.0, 2.0, 1.0)"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self.lock:
            rows = self.db.execute(sql, tuple(params)).fetchall()
        return [int(r[0]) for r in rows]

    def _query_diary_tiered(
        self,
        query: str,
        tag_clean: str = "",
        b_rng: tuple[int, int] | None = None,
        cap: int = SCAN_D_CAP,
    ) -> list[int]:
        """Tiered IDF C-native SQLite FTS5 Diary search (`k-of-n` + `{title tags}`/IDF tiering)."""
        toks = _tiered_toks(query, max_terms=16)
        if not toks:
            return []
        N = max(1, len(self.nodes))
        k_cnt: collections.Counter = collections.Counter()
        tt_cnt: collections.Counter = collections.Counter()
        score: dict[int, float] = collections.defaultdict(float)
        max_idf: dict[int, float] = collections.defaultdict(float)
        for t in toks:
            sql = "SELECT idx FROM diary_fts WHERE diary_fts MATCH ?"
            pa: list = [f'"{t}"']
            pt: list = [f'{{title tags}} : "{t}"']
            if b_rng:
                sql += " AND CAST(b_num AS INT) BETWEEN ? AND ?"
                pa += list(b_rng)
                pt += list(b_rng)
            with self.lock:
                ra = [int(r[0]) for r in self.db.execute(sql, tuple(pa)).fetchall()]
                rtt = [int(r[0]) for r in self.db.execute(sql, tuple(pt)).fetchall()]
                if t not in self._diary_df:
                    self._diary_df[t] = (
                        len(ra)
                        if not b_rng
                        else int(
                            self.db.execute("SELECT count(*) FROM diary_fts WHERE diary_fts MATCH ?", (f'"{t}"',)).fetchone()[0]
                        )
                    )
            if tag_clean:
                ra = [i for i in ra if any(tag_clean == g or tag_clean in g for g in _tags(self.nodes[i]))]
                rtt = [i for i in rtt if any(tag_clean == g or tag_clean in g for g in _tags(self.nodes[i]))]
            w = math.log((N + 1.0) / (self._diary_df[t] + 0.5))
            tset = set(rtt)
            for i in ra:
                k_cnt[i] += 1
                in_tt = i in tset
                tt_cnt[i] += int(in_tt)
                score[i] += w * (1.4 if in_tt else 1.0)
                max_idf[i] = max(max_idf[i], w)

        n, k_min = len(toks), (1 if len(toks) <= 2 else 2)
        by_k: dict[int, list[int]] = collections.defaultdict(list)
        for i, kv in k_cnt.items():
            if kv >= k_min:
                by_k[kv].append(i)
        if not by_k:
            return []

        acc: list[int] = []
        rare = math.log((N + 1.0) / (N * 0.05 + 0.5))
        for kv in range(n, k_min - 1, -1):
            if n == 2 and kv == 1 and len(acc) >= 5:
                break
            grp = by_k.get(kv, [])
            if not grp:
                continue
            if len(acc) + len(grp) <= cap:
                acc.extend(grp)
            else:
                subs = [
                    [i for i in grp if tt_cnt[i] >= (1 if n == 1 else min(kv, 3 if kv >= 3 else 2))],
                    [i for i in grp if tt_cnt[i] >= min(kv, 2) or max_idf[i] >= rare],
                    [i for i in grp if tt_cnt[i] >= (1 if n == 1 else 2)],
                    [i for i in grp if max_idf[i] >= rare],
                ]
                fits = [s for s in subs if s and 8 <= len(acc) + len(s) <= cap]
                if fits:
                    acc.extend(max(fits, key=len))
                elif len(acc) < 20:
                    tt_p = [i for i in grp if tt_cnt[i] >= (1 if n == 1 else 2)]
                    acc.extend(tt_p if len(tt_p) >= 25 else grp)
                break
        return sorted(set(acc), key=lambda i: (-score[i], -k_cnt[i], -tt_cnt[i], i))

    # ------------------------------------------------------------------ Dynamic Frames & Pure-Python Closure
    def spine_frame(self, question: str) -> tuple[str, list[str]]:
        """Dynamic Step-0 suffix (~2.8 KB) emitted ONLY when full L1 exceeds L1_INLINE_BUDGET (96,000 B)."""
        top_l1 = self._query_diary_fts(question, limit=SPINE_FRAME_L1, only_pref=False)
        top_pref = self._query_diary_fts(question, limit=SPINE_FRAME_PREF, only_pref=True)
        chosen = sorted(set(top_l1) | set(top_pref))
        lines = [self._fmt_l1_spine_line(self.nodes[i]) for i in chosen]
        hdr = (
            f"=== SPINE FRAME ({len(lines)} relevant L1 Diary & [PREF] entries across {len(self.batch_nums)} sessions "
            f"in time order; call scan_d_all for exhaustive search) ==="
        )
        return hdr + "\n" + ("\n".join(lines) if lines else "(no matching Diary entries)"), [
            self.nodes[i]["nid"] for i in chosen
        ]

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        asst_q = bool(YOU_ASST_RE.search(str(question)))
        scope = "all" if asst_q else "user"
        hits = self.rank_m0(str(question), scope=scope, limit=FRAME_K)
        blocks = [
            f"{turn_head(self.turns[ti])}\nUser: "
            f"{center_clip(' '.join(C.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, 150 if asst_q else FRAME_SNIP)}"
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

    def closure_bfs_py(self, seeds: list[str]) -> tuple[list[str], list[dict]]:
        """Exact transitive Cl_T(S) closure (< 0.5 ms): outgoing `requires` + bidirectional `corrects`/`supplements`."""
        valid_seeds = [s for s in seeds if s in self.meta]
        vis = set(valid_seeds)
        q = collections.deque(valid_seeds)
        cedges: dict[tuple[str, str, str], dict] = {}
        while q:
            u = q.popleft()
            for v, e in self.closure_adj.get(u, ()):
                cedges[(e["source_nid"], e["target_nid"], e["kind"])] = e
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        return sorted(vis, key=self.order.get), [cedges[k] for k in sorted(cedges)]

    # ------------------------------------------------------------------ 5 Retrieval Tools + date_diff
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
            u = center_clip(C.SYNTH_MARKER_RE.sub("", t["user_text"]).strip(), query, PREVIEW_BYTES)
            a = center_clip(t["asst_text"], query, PREVIEW_BYTES)
            out.append(
                f"{turn_head(t)} matched_in: {matched_in(t, query)}\nUser: {u}" + (f"\nAssistant: {a}" if a else "")
            )
        return (
            f"search_m0 top {len(hits)} (previews are clipped around the match; read_turns gives whole turns):\n\n"
            + "\n\n".join(out)
        ), hits

    def scan_d_all(
        self,
        query: str | None = None,
        tag: str | None = None,
        cursor: str | None = None,
        st: dict | None = None,
        batch_range=None,
    ) -> str:
        """Always-on tiered IDF C-native SQLite FTS5 scan over Diary entries with fail-closed CompletenessReceipt."""
        q = str(query or "").strip()
        tg_clean = C.sanitize_tag(str(tag)) if tag else ""
        b_rng = _parse_batch_range(batch_range)
        total_sessions = len(self.batch_nums)

        if cursor and st is not None and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "sd":
            _, rem_idxs, q, tg_clean, b_rng, total_matches, matched_sessions = st["cursors"].pop(cursor)
            all_hits = rem_idxs
        else:
            if not q and not tg_clean:
                return "scan_d_all error: give a non-empty query or tag."
            if q:
                all_hits = self._query_diary_tiered(q, tag_clean=tg_clean, b_rng=b_rng, cap=SCAN_D_CAP)
            else:
                all_hits = [
                    i
                    for i, n in enumerate(self.nodes)
                    if (b_rng is None or b_rng[0] <= int(n["batch_num"]) <= b_rng[1])
                    and any(tg_clean == t or tg_clean in t for t in _tags(n))
                ]
            total_matches = len(all_hits)
            matched_sessions = len({int(self.nodes[i]["batch_num"]) for i in all_hits})

        scope_lbl = f"B{b_rng[0]}..B{b_rng[1]}" if b_rng else f"all {total_sessions} sessions"
        if not all_hits:
            receipt = (
                f"[CompletenessReceipt total_sessions={total_sessions} matched_sessions={matched_sessions} "
                f"total_matches=0 delivered_matches=0 truncated=false next_cursor=null]"
            )
            return f"scan_d_all(query={q!r}, tag={tg_clean or None!r}, scope={scope_lbl}): 0 matching Diary entries.\n{receipt}"

        page_ranked = all_hits[:SCAN_D_CAP]
        rest_ranked = all_hits[SCAN_D_CAP:]
        page_chrono = sorted(page_ranked)

        def _render_lines(idxs: list[int], snip: int) -> list[str]:
            out = []
            for i in idxs:
                n = self.nodes[i]
                cr = ("|corr->" + ",".join(self.corr_by_src[n["nid"]])) if self.corr_by_src.get(n["nid"]) else ""
                if snip > 0:
                    s = " ".join(str(n["text"]).split())
                    body = center_clip(s, q, snip) if q else C.clip_utf8(s, snip)
                    out.append(f"[{n['nid']}|B{n['batch_num']}|{node_day(n)}|{_span(n)}{cr}] {n['title']}: {body}")
                else:
                    out.append(f"[{n['nid']}|B{n['batch_num']}|{node_day(n)}|{_span(n)}{cr}] {n['title']}")
            return out

        hdr = f"scan_d_all(query={q!r}, tag={tg_clean or None!r}, scope={scope_lbl}): chronological tiered Diary matches:"
        receipt_pad = 220
        title_lines = _render_lines(page_chrono, 0)
        base_bytes = C.nb(hdr) + 1 + sum(C.nb(ln) + 1 for ln in title_lines) + receipt_pad
        text_bytes = [C.nb(" ".join(str(self.nodes[i]["text"]).split())) for i in page_chrono]
        chosen_lines: list[str] | None = None
        delivered_idxs = page_chrono
        for snip in (120, 90, 60, 35, 0):
            if snip > 0:
                min_est = base_bytes + sum(2 + max(0, min(tb, snip) - 4) for tb in text_bytes)
                if min_est > SCAN_D_BUDGET:
                    continue
                cand = _render_lines(page_chrono, snip)
            else:
                cand = title_lines
            txt_size = C.nb(hdr) + 1 + sum(C.nb(ln) + 1 for ln in cand) + receipt_pad
            if txt_size <= SCAN_D_BUDGET:
                chosen_lines = cand
                break
        if chosen_lines is None:
            cand = title_lines
            chosen_lines, kept, spill = [], [], []
            used = C.nb(hdr) + 1 + receipt_pad
            for idx_i, ln in zip(page_chrono, cand):
                if used + C.nb(ln) + 1 <= SCAN_D_BUDGET:
                    chosen_lines.append(ln)
                    kept.append(idx_i)
                    used += C.nb(ln) + 1
                else:
                    spill.append(idx_i)
            delivered_idxs = kept
            rest_ranked = spill + rest_ranked

        next_cur = None
        if rest_ranked and st is not None:
            st["n_cursor"] = st.get("n_cursor", 0) + 1
            next_cur = f"sd{st['n_cursor']}"
            st.setdefault("cursors", {})[next_cur] = (
                "sd",
                rest_ranked,
                q,
                tg_clean,
                b_rng,
                total_matches,
                matched_sessions,
            )
        truncated = "true" if rest_ranked else "false"
        receipt = (
            f"[CompletenessReceipt total_sessions={total_sessions} matched_sessions={matched_sessions} "
            f"total_matches={total_matches} delivered_matches={len(delivered_idxs)} "
            f"truncated={truncated} next_cursor={json.dumps(next_cur)}]"
        )
        return hdr + "\n" + "\n".join(chosen_lines) + "\n" + receipt

    def scan_timeline(self, query=None, batch=None, nids=None, batch_range=None) -> str:
        """Unified Hybrid Verbatim+Diary `scan_timeline` (zero branches, <= 32,000 B).

        Tweak 3:
        - `q_t = max(1, 100 // nbat)` user-scoped verbatim M0 turns per batch (FTS5 + even-spread fill to `min(3, q_t)`).
        - `q_d = 44 // nbat` deduplicated `[User]` Diary digests per batch (`0` extra Diary lines when `nbat > 44`).
        - Auto-fitted across `(snip_t, snip_d)` inside `SCAN_BUDGET = 32,000 B`.
        """
        b_one = _parse_batch_num(batch)
        b_rng = _parse_batch_range(batch_range)
        by_b: collections.OrderedDict[int, list[tuple[int, dict]]] = collections.OrderedDict()
        for idx, n in enumerate(self.nodes):
            bn = int(n["batch_num"])
            if b_one is not None and bn != b_one:
                continue
            if b_one is None and b_rng is not None and not (b_rng[0] <= bn <= b_rng[1]):
                continue
            by_b.setdefault(bn, []).append((idx, n))

        turns_by_b: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        for t in self.turns:
            bn = int(t["batch_num"])
            if b_one is not None and bn != b_one:
                continue
            if b_one is None and b_rng is not None and not (b_rng[0] <= bn <= b_rng[1]):
                continue
            turns_by_b.setdefault(bn, []).append(t)

        active_batches = sorted(set(by_b.keys()) | set(turns_by_b.keys()))
        if not active_batches:
            return f"scan_timeline: no turns or Diary entries in batch={batch!r} batch_range={batch_range!r}."

        nbat = len(active_batches)
        q = str(query or "").strip()
        q_t = max(1, 100 // nbat)
        q_d = 44 // nbat
        min_fill_t = min(3, q_t)

        rank_t: dict[int, int] = {}
        if q:
            for pos, ti in enumerate(
                self.rank_m0(q, scope="user", batch=b_one, batch_range=b_rng, limit=max(500, len(self.turns)))
            ):
                rank_t[ti] = pos

        b_rng_eff = (b_one, b_one) if b_one is not None else b_rng
        rank_d: dict[int, int] = {}
        if q and q_d > 0:
            for pos, idx in enumerate(self._query_diary_tiered(q, b_rng=b_rng_eff, cap=max(500, len(self.nodes)))):
                rank_d[idx] = pos

        picks_t: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        picks_d: collections.OrderedDict[int, list[tuple[int, dict]]] = collections.OrderedDict()
        for bn in active_batches:
            ts = turns_by_b.get(bn, [])
            if q:
                rt_sel = sorted([t for t in ts if t["turn_idx"] in rank_t], key=lambda t: rank_t[t["turn_idx"]])[:q_t]
                if len(rt_sel) < min(min_fill_t, len(ts)):
                    seen_ti = {t["turn_idx"] for t in rt_sel}
                    rem_t = [t for t in ts if t["turn_idx"] not in seen_ti]
                    need = min(len(rem_t), min(min_fill_t, len(ts)) - len(rt_sel))
                    if need > 0:
                        rt_sel += [
                            rem_t[k] for k in sorted({round(k * (len(rem_t) - 1) / max(1, need - 1)) for k in range(need)})
                        ]
                picked_t = sorted(rt_sel, key=lambda t: t["turn_idx"])
            else:
                if len(ts) <= q_t:
                    picked_t = list(ts)
                elif q_t == 1:
                    picked_t = [ts[0]]
                else:
                    sel = sorted({round(k * (len(ts) - 1) / (q_t - 1)) for k in range(q_t)})
                    picked_t = [ts[k] for k in sel]
            picks_t[bn] = picked_t

            if q_d <= 0:
                picks_d[bn] = []
                continue

            d_items = by_b.get(bn, [])
            covered_tis = {t["turn_idx"] for t in picked_t}
            cand_d = [
                (idx, n)
                for idx, n in d_items
                if "[User]" in str(n["text"]) and not (set(_tis(n)) <= covered_tis)
            ]
            if q:
                rd_sel = sorted([(idx, n) for idx, n in cand_d if idx in rank_d], key=lambda x: rank_d[x[0]])[:q_d]
                if len(rd_sel) < min(q_d, len(cand_d)):
                    seen_d = {idx for idx, _ in rd_sel}
                    rem_d = [x for x in cand_d if x[0] not in seen_d]
                    need = min(len(rem_d), min(q_d, len(cand_d)) - len(rd_sel))
                    if need > 0:
                        rd_sel += [
                            rem_d[k] for k in sorted({round(k * (len(rem_d) - 1) / max(1, need - 1)) for k in range(need)})
                        ]
                picked_d = sorted(rd_sel, key=lambda x: x[0])
            else:
                if len(cand_d) <= q_d:
                    picked_d = list(cand_d)
                elif q_d == 1:
                    picked_d = [cand_d[0]]
                else:
                    sel = sorted({round(k * (len(cand_d) - 1) / (q_d - 1)) for k in range(q_d)})
                    picked_d = [cand_d[k] for k in sel]
            picks_d[bn] = picked_d

        n_t = sum(len(v) for v in picks_t.values())
        n_d = sum(len(v) for v in picks_d.values())
        hdr = (
            f"scan_timeline (hybrid): {n_t} verbatim user turns (up to {q_t}/batch) + "
            f"{n_d} complementary [User] Diary digests (up to {q_d}/batch) over {nbat} batches "
            f"(query={q!r}); read_turns gives full User+Assistant turns."
        )
        lines: list[str] = [hdr]
        for snip_t, snip_d in ((165, 110), (140, 90), (115, 70), (90, 50), (70, 35), (55, 0)):
            lines = [hdr]
            for bn in active_batches:
                d_items = by_b.get(bn, [])
                d0 = self.batch_real_date.get(bn) or (node_day(d_items[0][1]) if d_items else "?")
                lines.append(f"=== Batch {bn} ({d0}) ===")
                for t in picks_t[bn]:
                    u = " ".join(C.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
                    s = center_clip(u, q, snip_t) if q else C.clip_utf8(u, snip_t)
                    lines.append(f"[T{t['turn_idx']}|{turn_date(t)}] {s}")
                for _, n in picks_d[bn]:
                    if snip_d > 0:
                        s = " ".join(str(n["text"]).split())
                        d_body = center_clip(s, q, snip_d) if q else C.clip_utf8(s, snip_d)
                        lines.append(f"[{n['nid']}|{node_day(n)}|{_span(n)}] {n['title']}: {d_body}")
                    else:
                        lines.append(f"[{n['nid']}|{node_day(n)}|{_span(n)}] {n['title']}")
            txt = "\n".join(lines)
            if C.nb(txt) <= SCAN_BUDGET:
                return txt

        out: list[str] = []
        used = 0
        for ln in lines:
            if used + C.nb(ln) + 1 > SCAN_BUDGET - 40:
                out.append("[scan_timeline capped at 32,000 B]")
                break
            out.append(ln)
            used += C.nb(ln) + 1
        return "\n".join(out)

    # ------------------------------------------------------------------ Turn Reading & Byte-Budgeted Diary Inspection
    def units(self, ti: int) -> list:
        full = render_turn(self.turns[ti])
        if C.nb(full) <= CHUNK_OVER:
            return [ti]
        ch = self._chunks.setdefault(ti, C.chunk_utf8(full, CHUNK_SIZE))
        return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]

    def render_unit(self, u) -> str:
        if isinstance(u, int):
            return render_turn(self.turns[u])
        ti, kk = u.split("#")
        k, n = map(int, kk.split("/"))
        return (
            f"[Turn {ti} chunk {k}/{n} (turn is {C.nb(render_turn(self.turns[int(ti)])):,} B; byte-exact)]\n"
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

    def render_entry(self, nid: str) -> str:
        n = self.meta[nid]
        return (
            f"[{nid} | Day {node_day(n)} (Batch {n['batch_num']}) | Turns {','.join(map(str, n.get('turn_indices') or []))} | "
            f"ChatIDs {','.join(map(str, n.get('msg_ids') or []))} | tags={','.join(_tags(n))}] "
            f"{n['title']}\n{n['text']}"
        )

    def all_entries(self, nids: list[str], what: str) -> str:
        body = "\n\n".join(self.render_entry(n) for n in nids)
        return (
            f"{what} ({len(nids)} entries, one result, unpaged):\n\n{body}\n\n"
            f"[ReadReceipt entries={len(nids)} whole={len(nids)}/{len(nids)} bytes={C.nb(body)} pending=0 cursor=null]"
        )

    def _stratified_diary_overview(self, bs: list[int], sel: list[str], query: str | None, st: dict) -> str:
        """1-page <= 48 KB (cursor=null) batch-stratified Diary overview when bytes(sel) > 160 KB and len(bs) > 3."""
        q_rank = str(query or (st.get("question") if isinstance(st, dict) else "") or "").strip()
        quota = max(3, 100 // len(bs))
        rank_pos: dict[int, int] = {}
        if q_rank:
            ranked = self._query_diary_tiered(q_rank, b_rng=(bs[0], bs[-1]), cap=max(1000, len(self.nodes)))
            rank_pos = {idx: pos for pos, idx in enumerate(ranked)}
        bs_set = set(bs)
        by_b: collections.OrderedDict[int, list[tuple[int, dict]]] = collections.OrderedDict((b, []) for b in bs)
        for idx, n in enumerate(self.nodes):
            bn = int(n["batch_num"])
            if bn in bs_set:
                by_b[bn].append((idx, n))
        picked_all: list[tuple[int, dict]] = []
        for bn, items in by_b.items():
            if not items:
                continue
            if q_rank:
                sel_b = sorted([(idx, n) for idx, n in items if idx in rank_pos], key=lambda x: rank_pos[x[0]])[:quota]
                if len(sel_b) < min(quota, len(items)):
                    seen = {idx for idx, _ in sel_b}
                    rem = [x for x in items if x[0] not in seen]
                    need = min(len(rem), min(quota, len(items)) - len(sel_b))
                    if need > 0:
                        sel_b += [
                            rem[k] for k in sorted({round(k * (len(rem) - 1) / max(1, need - 1)) for k in range(need)})
                        ]
                picked_all.extend(sorted(sel_b, key=lambda x: x[0]))
            else:
                if len(items) <= quota:
                    picked_all.extend(items)
                else:
                    idxs = sorted({round(k * (len(items) - 1) / (quota - 1)) for k in range(quota)})
                    picked_all.extend(items[k] for k in idxs)

        bs_lbl = f"{bs[0]}..{bs[-1]}" if len(bs) > 10 else ",".join(map(str, bs))
        hdr = (
            f"Diary stratified overview of batches {bs_lbl} "
            f"({len(picked_all)}/{len(sel)} entries across {len(bs)} batches, up to {quota}/batch, "
            f"1 unpaged digest; use read_turns on key milestone turns for verbatim details):"
        )
        blocks: list[str] = []
        for clip_b in (300, 240, 180, 120, 60, 0):
            blocks = []
            for _, n in picked_all:
                head = (
                    f"[{n['nid']} | Day {node_day(n)} (Batch {n['batch_num']}) | "
                    f"Turns {','.join(map(str, n.get('turn_indices') or []))} | "
                    f"ChatIDs {','.join(map(str, n.get('msg_ids') or []))} | "
                    f"tags={','.join(_tags(n))}] {n['title']}"
                )
                if clip_b > 0:
                    body_s = " ".join(str(n["text"]).split())
                    clip_s = center_clip(body_s, q_rank, clip_b) if q_rank else C.clip_utf8(body_s, clip_b)
                    blocks.append(f"{head}\n{clip_s}")
                else:
                    blocks.append(head)
            body_txt = "\n\n".join(blocks)
            receipt = (
                f"[ReadReceipt entries={len(picked_all)} whole={len(picked_all)}/{len(picked_all)} "
                f"total_in_batches={len(sel)} bytes={C.nb(body_txt)} pending=0 cursor=null]"
            )
            full_txt = f"{hdr}\n\n{body_txt}\n\n{receipt}"
            if C.nb(full_txt) <= DIARY_PAGE:
                return full_txt

        kept_blocks: list[str] = []
        used = C.nb(hdr) + 260
        for blk in blocks:
            if used + C.nb(blk) + 2 > DIARY_PAGE:
                break
            kept_blocks.append(blk)
            used += C.nb(blk) + 2
        body_txt = "\n\n".join(kept_blocks)
        receipt = (
            f"[ReadReceipt entries={len(kept_blocks)} whole={len(kept_blocks)}/{len(kept_blocks)} "
            f"total_in_batches={len(sel)} bytes={C.nb(body_txt)} pending=0 cursor=null]"
        )
        return f"{hdr}\n\n{body_txt}\n\n{receipt}"

    def inspect_d_closure(
        self,
        nids=None,
        query=None,
        all_days: bool = False,
        cursor=None,
        st: dict | None = None,
        batches=None,
    ) -> str:
        """Byte-budgeted `inspect_d_closure` (Tweak 2 — 100% byte-driven, zero scale branches):
        - `all_days` / `batches=[...]`:
          - if `bytes(sel) <= 160,000 B`: deliver unpaged (`cursor=null`).
          - if `bytes(sel) > 160,000 B` and `len(bs) > 3`: deliver 1-page `<= 48 KB` (`cursor=null`) stratified overview.
          - else: paginate at `48 KB` (`DIARY_PAGE - 1200`).
        - `nids` / `query` closure `Cl_T(S)`: pure-Python `closure_bfs_py`, paginated at `48 KB`.
        """
        st = st if st is not None else {}
        page_lim = DIARY_PAGE - 1200
        if cursor and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "d":
            return self.page("d", st["cursors"].pop(cursor)[1], self.render_entry, st, page_bytes=page_lim)[0]

        bs: list[int] = []
        what = ""
        if all_days:
            bs = sorted({int(n["batch_num"]) for n in self.nodes})
            what = "All Diary entries in order"
        elif isinstance(batches, list):
            bs = sorted(
                {int(m.group(1)) for b in batches if (m := re.fullmatch(r"\s*[Bb]?(\d+)\s*", str(b)))}
            )
            what = f"Diary entries of batches {','.join(map(str, bs))} in order"

        if bs:
            bs_set = set(bs)
            sel = [n["nid"] for n in self.nodes if int(n["batch_num"]) in bs_set]
            if sel:
                sel_bytes = sum(C.nb(self.render_entry(nid)) + 2 for nid in sel)
                if sel_bytes <= DIARY_UNPAGED_BUDGET:
                    return self.all_entries(sel, what)
                if len(bs) > 3:
                    return self._stratified_diary_overview(bs, sel, query, st)
                hdr = f"{what} ({len(sel)} total, 48 KB/page):\n\n"
                return hdr + self.page("d", sel, self.render_entry, st, page_bytes=page_lim)[0]
            return f"inspect_d_closure: no Diary entries found for batches={bs}."

        seeds = [str(x) for x in (nids or []) if str(x) in self.meta] if isinstance(nids, list) else []
        if not seeds and str(query or "").strip():
            seeds = [self.nodes[i]["nid"] for i in self._query_diary_tiered(str(query), cap=12)[:12]]
            if not seeds:
                seeds = [self.nodes[i]["nid"] for i in self._query_diary_fts(str(query), limit=12)]
        if not seeds:
            return "inspect_d_closure error: give valid nids, batches, query, or all_days=true."

        got, cedges = self.closure_bfs_py(seeds)
        edges_s = "\n".join(f"  {e['source_nid']} --({e['kind']})--> {e['target_nid']}" for e in cedges[:80])
        return (
            f"Cl_T(S) closure (outcome=delivered) over {len(got)} entries"
            + (f"; relations:\n{edges_s}" if edges_s else "")
            + "\n\n"
            + self.page("d", got, self.render_entry, st, page_bytes=page_lim)[0]
        )

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        act = obj.get("action")
        if act == "read_turns":
            return self.read_turns(obj.get("turn_indices"), obj.get("cursor"), st)
        if act == "search_m0":
            sc = "all" if st.get("default_scope") == "all" else (obj.get("scope") or "user")
            txt, _ = self.search_m0(obj.get("query"), sc, obj.get("batch"), obj.get("batch_range"))
            return txt, []
        if act == "scan_timeline":
            return self.scan_timeline(obj.get("query"), obj.get("batch"), obj.get("nids"), obj.get("batch_range")), []
        if act == "scan_d_all":
            return self.scan_d_all(obj.get("query"), obj.get("tag"), obj.get("cursor"), st, obj.get("batch_range")), []
        if act == "inspect_d_closure":
            return (
                self.inspect_d_closure(
                    obj.get("nids"),
                    obj.get("query"),
                    bool(obj.get("all_days")),
                    obj.get("cursor"),
                    st,
                    obj.get("batches"),
                ),
                [],
            )
        if act == "date_diff":
            return date_diff(obj.get("d1"), obj.get("d2")), []
        if act == "read_diary":
            day = str(obj.get("day") or "")
            nids = [n["nid"] for n in self.nodes if node_day(n) == day or n["day"] == day]
            if nids and not obj.get("all_days"):
                sel_bytes = sum(C.nb(self.render_entry(nid)) + 2 for nid in nids)
                if sel_bytes <= DIARY_UNPAGED_BUDGET:
                    return self.all_entries(nids, f"Diary entries of {day}"), []
                return self.page("d", nids, self.render_entry, st, page_bytes=DIARY_PAGE - 1200)[0], []
            return (
                self.inspect_d_closure(
                    obj.get("nids"),
                    obj.get("query"),
                    not (obj.get("nids") or obj.get("query")),
                    obj.get("cursor"),
                    st,
                ),
                [],
            )
        return f"Unknown action {act!r}; use one of {sorted(ACTIONS)}.", []


# --------------------------------------------------------------------------- Prompt Assembly, Validation & Agent Loop
def sig() -> str:
    return C.sha256_hex(
        SYSTEM_UNIFIED
        + VERSION
        + str(
            (
                PAGE_TURNS,
                CHUNK_OVER,
                CHUNK_SIZE,
                PIN_BUDGET,
                L1_INLINE_BUDGET,
                DIARY_UNPAGED_BUDGET,
                DIARY_PAGE,
                SCAN_BUDGET,
                SCAN_D_BUDGET,
                SCAN_D_CAP,
                SEARCH_M0_TOP,
                FRAME_K,
                FRAME_SNIP,
                PREVIEW_BYTES,
                SPINE_FRAME_L1,
                SPINE_FRAME_PREF,
                MAX_TOOL_ROUNDS,
                INSTR_TAGS,
                ACTIVE_RULE_RE.pattern,
                YOU_ASST_RE.pattern,
                UNIT_SPLIT_RE.pattern,
            )
        )
    )[:10]


def step0_messages(rt: Runtime, probe: dict) -> list[dict]:
    """Build Step-0 messages with 100% byte-driven L1 inline vs SPINE FRAME."""
    pins, spine = rt.push(probe)
    qframe = rt.question_frame(probe["question"])[0]
    if rt.l1_inline:
        user_content = f"{pins}\n\n{spine}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"
    else:
        sframe = rt.spine_frame(probe["question"])[0]
        user_content = f"{pins}\n\n{spine}\n\n{sframe}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"
    return [
        {"role": "system", "content": SYSTEM_UNIFIED},
        {"role": "user", "content": user_content},
    ]


def step0_cached_prefix_bytes(rt: Runtime) -> int:
    pins, spine = rt.push(None)
    return C.nb(SYSTEM_UNIFIED) + C.nb(pins) + C.nb(spine) + 2


def make_validator(step: int) -> Callable[[str], str | None]:
    """Validate model JSON output, enforcing No-Step-0-Final (`action='final'` disallowed at step == 0)."""
    allowed = ALL_TOOLS if step == 0 else ACTIONS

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


def answer(
    rt: Runtime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Run the unified zero-branch SMASH Pull loop with No-Step-0-Final enforcement.

    `model_call(step, messages, validator)` must return a dict with `"content"` (and optional `"usage"`).
    """
    st = {
        "default_scope": "all" if YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    msgs = step0_messages(rt, probe)
    step0_bytes = C.nb(msgs[1]["content"])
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
            obj = C.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        # Defense-in-depth No-Step-0-Final guard even if caller ignores validator
        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        'Step-0 final is disallowed: verify evidence with at least one tool '
                        '(read_turns, search_m0, scan_d_all, scan_timeline, or inspect_d_closure) before emitting "final".'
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
            rec_f = model_call(step + 1, msgs + [{"role": "user", "content": FORCE_FINAL}], make_validator(step + 1))
            recs.append(rec_f)
            forced = True
            try:
                final = C.parse_json_loose(rec_f.get("content") or "")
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
    mode = mode if mode in C.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = C.format_final_response(resp, mode, probe["question"])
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
        "l1_inline": rt.l1_inline,
        "l1_bytes": rt.l1_bytes,
        "pin_bytes": rt.pin_meta["bytes"],
        "step0_bytes": step0_bytes,
        "prefix_bytes": step0_cached_prefix_bytes(rt),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "cached_tokens": sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
    }
    return ans, tele
