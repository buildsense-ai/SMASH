#!/usr/bin/env python3
"""Rank-aware Opt A' (opta_v2) packing on top of frozen E2 M-Hybrid retrieval (LongMemEval-S).

Retrieval/ranking is IDENTICAL to frozen E2 and to the pre-registered Opt A'
(experiments/official-parity/scripts/opta_packer.py): BM25 + dense (text-embedding-3-small)
RRF (k=40, BM25 weight 0.85) + date-window probe (weight 0.008), greedy packing of
+/-1 same-session neighbour blocks under a byte budget.

Difference vs Opt A' (the post-hoc diagnosed SSA failure): an assistant turn delivered only as a
+/-1 *neighbour* is truncated to `trunc_bytes` ONLY if its own RRF rank is worse than `rank_k`.
A neighbour whose own rank is <= rank_k (i.e. it would have been a retrieval hit anyway) is kept
in full. User turns and ranked hits are always rendered in full. `rank_k` is chosen on the
LongMemEval-S seen-254 dev split only (offline gold-turn audit, $0).

Every selected line is rendered with a stable turn id `[t<unit index>]` so the evidence-first
reader can cite turns; the id tags are added on top of the byte budget (selection is unchanged).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
import run_e2 as e2  # noqa: E402
import run_e2_lme as lme  # noqa: E402

TRUNC_MARK = " ... [truncated]"


def byte_truncate(text: str, trunc_bytes: int) -> str:
    b = text.encode("utf-8")
    if len(b) <= trunc_bytes:
        return text
    cut = b[:trunc_bytes]
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    return cut.decode("utf-8", errors="ignore") + TRUNC_MARK


def rank_units(question: str, q_vec, qdate, units, unit_vecs, bm25) -> list[int]:
    n = len(units)
    dense_rank = np.empty(n, dtype=np.int32)
    dense_rank[np.argsort(-(unit_vecs @ q_vec))] = np.arange(n)
    bm25_rank = np.empty(n, dtype=np.int32)
    bm25_rank[np.argsort(-bm25.score(e2.tokenize(question)))] = np.arange(n)
    rrf = 1.0 / (40.0 + dense_rank) + 0.85 / (40.0 + bm25_rank)
    probe = lme.date_window_probe(question, qdate, units)
    if np.any(probe > 0):
        rrf = rrf + 0.008 * probe
    return np.argsort(-rrf).tolist()


def select(question: str, q_vec, qdate, units, unit_vecs, bm25, budget_bytes: int, *, mode: str,
           trunc_bytes: int = 200, rank_k: int = 0, neighbor_radius: int = 1):
    """mode: 'e2' (frozen E2) | 'opta_v2' (rank-aware truncation). Returns (selected, truncated, rank_pos)."""
    ranked = rank_units(question, q_vec, qdate, units, unit_vecs, bm25)
    rank_pos = {idx: r for r, idx in enumerate(ranked)}
    n = len(units)

    def is_trunc(idx: int, kind: str) -> bool:
        return (mode == "opta_v2" and kind == "neighbor" and units[idx]["role"] == "assistant"
                and rank_pos[idx] > rank_k)

    def line_bytes(idx: int, kind: str) -> int:
        u = units[idx]
        if is_trunc(idx, kind):
            body = byte_truncate(u["text"], trunc_bytes)
            return len((f"[{u['date_time']} | session {u['session_id']}] {u['speaker']}: {body}\n").encode("utf-8"))
        return len((u["render"] + "\n").encode("utf-8"))

    selected: set[int] = set()
    kind_of: dict[int, str] = {}
    used = 0
    for idx in ranked:
        sidx = units[idx]["session_idx"]
        block = [idx]
        kinds = {idx: "hit"}
        for d in range(1, neighbor_radius + 1):
            for j in (idx - d, idx + d):
                if 0 <= j < n and units[j]["session_idx"] == sidx:
                    block.append(j)
                    kinds[j] = "neighbor"
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add = sum(line_bytes(b, kinds[b]) for b in new_items)
        if used + add <= budget_bytes:
            selected.update(new_items)
            used += add
            for b in new_items:
                if b not in kind_of or kinds[b] == "hit":
                    kind_of[b] = kinds[b]
        else:
            if idx not in selected:
                c = line_bytes(idx, "hit")
                if used + c <= budget_bytes:
                    selected.add(idx)
                    kind_of[idx] = "hit"
                    used += c
            if budget_bytes - used < 120:
                break
    truncated = {i for i in selected if is_trunc(i, kind_of.get(i, "hit"))}
    return selected, truncated, rank_pos


def render_tagged(units, selected, truncated, trunc_bytes: int = 200) -> tuple[str, list[int]]:
    """Chronological, session-grouped rendering with [t<idx>] turn ids. Returns (ctx, delivered idx list)."""
    ordered = sorted(selected, key=lambda i: (units[i]["ts"], units[i]["pos"], i))
    lines, last = [], None
    for idx in ordered:
        u = units[idx]
        key = (u["session_idx"], u["date_time"])
        if key != last:
            if lines:
                lines.append("")
            lines.append(f"=== Session {u['session_id']} ({u['date_time']}) ===")
            last = key
        body = byte_truncate(u["text"], trunc_bytes) if idx in truncated else u["text"]
        lines.append(f"[t{idx}] {u['speaker']}: {body}")
    return "\n".join(lines), ordered
