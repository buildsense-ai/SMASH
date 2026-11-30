#!/usr/bin/env python3
"""Opt A' (Byte-Aware Packing) on top of frozen E2 M-Hybrid retrieval for LongMemEval-S, 16 kB.

Retrieval (index & rank) is IDENTICAL to frozen E2 (run_e2_lme.retrieve_lme): BM25 + dense
(here text-embedding-3-small) + date-window probe RRF, unchanged per-turn ranking.

Packing differences vs frozen E2 (mode="opta"):
  - When an assistant turn is included ONLY as a +/-1 neighbor of a ranked hit (not itself a
    ranked hit that was selected), render it as a truncated byte-window projection:
    first `trunc_bytes` bytes of the turn text + " ... [truncated]".
  - When an assistant turn is itself a ranked hit, render it in full (protects SSA questions whose
    answers live inside assistant responses).
  - User turns are always rendered in full.
  - Optional per-session hit cap: at most `hit_cap` ranked-hit blocks per session_idx (0/None = no cap).

This module is the frozen pre-registered artifact: its SHA-256 goes into
experiments/official-parity/preregistration.json, and Step 4 imports this exact file unchanged.
"""
from __future__ import annotations

import numpy as np

# Frozen constants are NOT hard-coded here as final config; the chosen values are passed in as
# `mode`, `trunc_bytes`, `hit_cap` and recorded in preregistration.json along with this file's hash.

TRUNC_MARK = " ... [truncated]"


def byte_truncate(text: str, trunc_bytes: int) -> str:
    b = text.encode("utf-8")
    if len(b) <= trunc_bytes:
        return text
    cut = b[:trunc_bytes]
    # avoid splitting a UTF-8 codepoint
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    return cut.decode("utf-8", errors="ignore") + TRUNC_MARK


def select_and_pack(question: str, q_vec, qdate, units, unit_vecs, bm25, budget_bytes: int,
                    *, mode: str, trunc_bytes: int = 300, hit_cap: int = 0,
                    neighbor_radius: int = 1, rrf_score_fn=None):
    """Shared selection+packing for frozen E2 (mode='e2') and Opt A' (mode='opta').

    rrf_score_fn: function(question, qdate, units) -> probe vector (lme.date_window_probe).
    Returns (ctx, used_bytes, details).
    details: per-unit decision records for offline recall audit.
    """
    import sys
    import pathlib
    ROOT = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
    sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
    import run_e2 as e2  # noqa
    import run_e2_lme as lme  # noqa

    if rrf_score_fn is None:
        rrf_score_fn = lme.date_window_probe

    n = len(units)
    dense_scores = unit_vecs @ q_vec
    bm25_scores = bm25.score(e2.tokenize(question))
    dense_rank = np.empty(n, dtype=np.int32)
    dense_rank[np.argsort(-dense_scores)] = np.arange(n)
    bm25_rank = np.empty(n, dtype=np.int32)
    bm25_rank[np.argsort(-bm25_scores)] = np.arange(n)
    k_rrf = 40.0
    rrf = 1.0 / (k_rrf + dense_rank) + 0.85 / (k_rrf + bm25_rank)
    probe = rrf_score_fn(question, qdate, units)
    if np.any(probe > 0):
        rrf = rrf + 0.008 * probe
    ranked_indices = np.argsort(-rrf).tolist()

    # render function: mode-dependent
    def render_of(idx: int, role_kind: str) -> str:
        """role_kind: 'hit' or 'neighbor'"""
        u = units[idx]
        if mode == "e2":
            return u["render"]
        # opta
        if u["role"] == "assistant" and role_kind == "neighbor":
            body = byte_truncate(u["text"], trunc_bytes)
            return f"[{u['date_time']} | session {u['session_id']}] {u['speaker']}: {body}"
        return u["render"]

    selected: set[int] = set()
    hit_set: set[int] = set()
    used_bytes = 0
    sess_hit_count: dict[int, int] = {}
    decisions = []

    for idx in ranked_indices:
        sidx = units[idx]["session_idx"]
        if hit_cap and sess_hit_count.get(sidx, 0) >= hit_cap and idx not in selected:
            continue
        block = [idx]
        kinds = {idx: "hit"}
        if neighbor_radius > 0:
            for d in range(1, neighbor_radius + 1):
                if idx - d >= 0 and units[idx - d]["session_idx"] == sidx:
                    block.append(idx - d)
                    kinds[idx - d] = "neighbor"
                if idx + d < n and units[idx + d]["session_idx"] == sidx:
                    block.append(idx + d)
                    kinds[idx + d] = "neighbor"
        # if a neighbor was already selected as a hit in an earlier block, keep its hit rendering
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add = sum(len((render_of(b, kinds.get(b, "hit")) + "\n").encode("utf-8")) for b in new_items)
        if used_bytes + add <= budget_bytes:
            selected.update(new_items)
            hit_set.add(idx)
            sess_hit_count[sidx] = sess_hit_count.get(sidx, 0) + 1
            used_bytes += add
            for b in new_items:
                decisions.append({"idx": b, "kind": kinds.get(b, "hit"), "hit_center": idx})
        else:
            if idx not in selected:
                c = len((render_of(idx, "hit") + "\n").encode("utf-8"))
                if used_bytes + c <= budget_bytes:
                    selected.add(idx)
                    hit_set.add(idx)
                    sess_hit_count[sidx] = sess_hit_count.get(sidx, 0) + 1
                    used_bytes += c
                    decisions.append({"idx": idx, "kind": "hit", "hit_center": idx})
            if budget_bytes - used_bytes < 120:
                break

    ordered = sorted(selected, key=lambda i: (units[i]["ts"], units[i]["pos"]))
    kind_of = {}
    for d in decisions:
        # hits win over neighbor records for the same idx
        if d["idx"] not in kind_of or d["kind"] == "hit":
            kind_of[d["idx"]] = d["kind"]

    lines = []
    last_key = None
    for idx in ordered:
        u = units[idx]
        if (u["session_idx"], u["date_time"]) != last_key:
            if lines:
                lines.append("")
            lines.append(f"=== Session {u['session_id']} ({u['date_time']}) ===")
            last_key = (u["session_idx"], u["date_time"])
        if mode == "opta" and u["role"] == "assistant" and kind_of.get(idx) == "neighbor":
            body = byte_truncate(u["text"], trunc_bytes)
            lines.append(f"{u['speaker']}: {body}")
        else:
            lines.append(f"{u['speaker']}: {u['text']}")
    ctx = "\n".join(lines)
    details = {
        "selected": sorted(selected),
        "hits": sorted(hit_set),
        "kind_of": {str(k): v for k, v in kind_of.items()},
    }
    return ctx, used_bytes, details
