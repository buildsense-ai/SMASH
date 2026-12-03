"""rdpack (Rule R): rank-aware, query-matched snippet packer. Pure Python, no deps.

Rule R, applied on top of an existing ranking (E2 / cleaning-ablation A0 RRF), unchanged:
  * the K top-ranked units (K=1) are delivered in FULL;
  * every other unit: each message <= S bytes (UTF-8) is delivered in full; each message > S bytes is replaced by
    the best query-matched S-byte window (role-agnostic: user and assistant are treated identically);
  * greedy fill in rank order under a byte budget; output in chronological order.

Window choice: candidate windows of S bytes at stride S//2 (plus the tail window), cut on UTF-8 boundaries; score =
sum of idf over DISTINCT query terms (tokens [a-z0-9_]+ minus STOP) present in the window, idf from the same unit
collection that the ranker indexes; ties -> earliest window. A window is wrapped in "..." on any cut side.
"""
from __future__ import annotations

import collections
import math
import re

K_FULL = 1
S_BYTES = 300
PACK_BYTES = 16384
STOP_MARGIN = 200  # stop filling when fewer than this many bytes remain (same as cleaning-ablation pack_a0)
ELL = "..."

TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOP = frozenset(
    "a an the and or of to in on for with my i me you your is are was were be been it this that what which how when do "
    "did does have has had at by from as about can could would should will we our they their there here not no yes all any "
    "some into than then so if but also just more most".split()
)


def tok(s: str) -> list[str]:
    return TOKEN_RE.findall(s.lower())


def idf_table(docs: list[str]) -> dict[str, float]:
    df = collections.Counter()
    for d in docs:
        df.update(set(tok(d)))
    n = len(docs)
    return {w: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}


def _cut(b: bytes, s: int, e: int) -> tuple[int, int]:
    while s < len(b) and (b[s] & 0xC0) == 0x80:
        s += 1
    while e < len(b) and e > s and (b[e] & 0xC0) == 0x80:
        e -= 1
    return s, e


def qwin(text: str, query: str, idf: dict[str, float], s_bytes: int = S_BYTES) -> tuple[str, bool]:
    """Return (delivered_text, is_full)."""
    b = text.encode("utf-8")
    if len(b) <= s_bytes:
        return text, True
    qt = set(tok(query)) - STOP
    starts = list(range(0, len(b) - s_bytes + 1, max(1, s_bytes // 2)))
    if starts[-1] != len(b) - s_bytes:
        starts.append(len(b) - s_bytes)
    best = None
    for st in starts:
        s, e = _cut(b, st, st + s_bytes)
        w = b[s:e].decode("utf-8", errors="ignore")
        sc = sum(idf.get(t, 0.0) for t in set(tok(w)) & qt)
        if best is None or sc > best[0]:
            best = (sc, s, e, w)
    _, s, e, w = best
    return (ELL if s > 0 else "") + w + (ELL if e < len(b) else ""), False


def pack(order: list[int], render, budget: int = PACK_BYTES, k_full: int = K_FULL, sep_bytes: int = 2):
    """order: unit indices by rank. render(idx, full: bool) -> (text, strict_ids:set, lenient_ids:set).
    Returns (selected chronological idx list, {idx: text}, strict_ids, lenient_ids, bytes_used)."""
    chosen: dict[int, str] = {}
    strict, lenient = set(), set()
    used = 0
    for rank, idx in enumerate(order):
        txt, s_ids, l_ids = render(idx, rank < k_full)
        nb = len(txt.encode("utf-8")) + sep_bytes
        if used + nb <= budget:
            chosen[idx] = txt
            used += nb
            strict |= s_ids
            lenient |= l_ids
        if used >= budget - STOP_MARGIN:
            break
    sel = sorted(chosen)
    return sel, chosen, strict, lenient, used
