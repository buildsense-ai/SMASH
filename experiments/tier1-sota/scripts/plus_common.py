#!/usr/bin/env python3
"""LoCoMo-Plus data, frozen E2 M-Hybrid 8 kB context (Step 7 retrieval) and the hybrid search backend
used by the Selective Iterative Branch. Reuses the Step 7 text-embedding-3-small caches (identical
embed_text), so no re-embedding of conversation turns is needed.

Rendering differences vs Step 7 (reader-side only, retrieval unchanged):
- every line carries a neutral turn id `[m<k>]` (k = chronological rank over all units of the case)
  so the evidence-first reader can cite turns; ids do not reveal which session is the cue;
- all dates are normalised to one format (Step 7 rendered the inserted cue session with an ISO date and
  the background sessions with LoCoMo's '1:56 pm on 8 May, 2023' format, which leaked the cue).
"""
from __future__ import annotations

import functools
import json
import pathlib
import re
import sys
from datetime import datetime

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs/e2-locomo-plus"))
import run_e2 as e2  # noqa: E402
import run_e2_plus as lp  # noqa: E402

PARITY = ROOT / "runs" / "official-parity"
ORIG_JSON = ROOT / "runs/locomo-data/original/data/locomo10.json"
PLUS_JSON = ROOT / "runs/locomo-data/plus/data/locomo_plus.json"
HELDOUT_JSON = ROOT / "artifacts/pledgemem-bench/results/locomo-plus/branch-only-80-thinking/heldout-ids.json"
COGNITIVE_TEMPLATE = lp.COGNITIVE_TEMPLATE
EXPAND_SYSTEM = lp.EXPAND_SYSTEM
BUDGET = 8192


def _fmt_units(units):
    for i, u in enumerate(units):
        parts = [f"Date: {u['date_time']}"]
        if i > 0 and units[i - 1]["session_key"] == u["session_key"]:
            parts.append(f"Prev - {units[i - 1]['speaker']}: {units[i - 1]['text'][:180]}")
        parts.append(f"{u['speaker']}: {u['text']}")
        if i + 1 < len(units) and units[i + 1]["session_key"] == u["session_key"]:
            parts.append(f"Next - {units[i + 1]['speaker']}: {units[i + 1]['text'][:180]}")
        u["embed_text"] = "\n".join(parts)
        u["render"] = f"[{u['date_time']}] {u['speaker']}: {u['text']}"  # Step 7 byte accounting


@functools.lru_cache(maxsize=1)
def corpus():
    orig = json.loads(ORIG_JSON.read_text())
    plus = json.loads(PLUS_JSON.read_text())
    heldout = sorted(json.loads(HELDOUT_JSON.read_text()))
    bg_units, bg_slices, bg_texts = [], [], []
    for o in orig:
        bg = lp.conv_turns_with_dts(o["conversation"])
        _fmt_units(bg)
        s0 = len(bg_texts)
        bg_texts.extend(u["embed_text"] for u in bg)
        bg_slices.append((s0, len(bg_texts)))
        bg_units.append(bg)
    cases, cue_slices, n_cue = [], [], 0
    for cid, item in enumerate(plus):
        ci = cid % len(orig)
        ctx = lp.build_context(item, orig[ci])
        cue_dt = lp.fmt_lme_dt(ctx["cue_time"])
        cue = [{"session_key": "cue", "pos": p, "date_time": cue_dt, "speaker": t["speaker"],
                "text": (t.get("text") or "").strip()} for p, t in enumerate(ctx["cue_turns"])]
        _fmt_units(cue)
        cue_slices.append((n_cue, n_cue + len(cue)))
        n_cue += len(cue)
        cases.append({"cid": cid, "ci": ci, "item": item, "ctx": ctx, "cue_units": cue})
    bg_vecs = np.load(PARITY / "locomo_plus_bg_3small.npz")["bg_vecs"]
    cue_vecs = np.load(PARITY / "locomo_plus_cues_3small.npz")["cue_vecs"]
    assert len(bg_vecs) == len(bg_texts) and len(cue_vecs) == n_cue
    bg_toks = [[e2.tokenize(u["embed_text"]) for u in bg] for bg in bg_units]
    return {"orig": orig, "plus": plus, "heldout": heldout, "bg_units": bg_units, "bg_slices": bg_slices,
            "bg_vecs": bg_vecs, "cases": cases, "cue_slices": cue_slices, "cue_vecs": cue_vecs, "bg_toks": bg_toks}


def _norm_dt(s: str) -> str:
    ts = lp.parse_dt(s)
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else s


@functools.lru_cache(maxsize=512)
def case_index(cid: int):
    """Units (bg + cue), vectors, BM25, chronological ids and request text for one case."""
    C = corpus()
    case = C["cases"][cid]
    ci = case["ci"]
    units = [dict(u) for u in C["bg_units"][ci]] + [dict(u) for u in case["cue_units"]]
    b0, b1 = C["bg_slices"][ci]
    c0, c1 = C["cue_slices"][cid]
    vecs = np.vstack([C["bg_vecs"][b0:b1], C["cue_vecs"][c0:c1]])
    bm25 = e2.BM25Index(C["bg_toks"][ci] + [e2.tokenize(u["embed_text"]) for u in case["cue_units"]])
    order = sorted(range(len(units)), key=lambda i: (lp.parse_dt(units[i]["date_time"]), units[i]["session_key"], units[i]["pos"]))
    for k, i in enumerate(order):
        units[i]["tid"] = f"m{k}"
        units[i]["chron"] = k
        units[i]["ndate"] = _norm_dt(units[i]["date_time"])
        units[i]["line"] = f"[m{k}] [{units[i]['ndate']}] {units[i]['speaker']}: {units[i]['text']}"
    ctx = case["ctx"]
    q_text = "\n".join(f"{t['speaker']}: {t['text']}" for t in ctx["query_turns"])
    qdate = _norm_dt(lp.fmt_lme_dt(ctx["query_time"]))
    cue_txt = "\n".join(t["speaker"] + "：" + t["text"] for t in ctx["cue_turns"])
    return {"units": units, "vecs": vecs, "bm25": bm25, "q_text": q_text, "qdate": qdate, "cue_judge": cue_txt,
            "category": case["item"].get("relation_type", "unknown").lower(), "tid2idx": {u["tid"]: i for i, u in enumerate(units)}}


def rrf_scores(ix, queries: list[str], qvecs: np.ndarray, weights: list[float]) -> np.ndarray:
    units, vecs, bm25 = ix["units"], ix["vecs"], ix["bm25"]
    n = len(units)
    rrf = np.zeros(n, dtype=np.float32)
    for qt, qv, w in zip(queries, qvecs, weights):
        rd = np.empty(n, dtype=np.int32); rd[np.argsort(-(vecs @ qv))] = np.arange(n)
        rb = np.empty(n, dtype=np.int32); rb[np.argsort(-bm25.score(e2.tokenize(qt)))] = np.arange(n)
        rrf += w * (1.0 / (40.0 + rd) + 0.85 / (40.0 + rb))
    return rrf


def e2_select(ix, ranked: list[int], budget: int = BUDGET, exclude: set[int] | None = None) -> list[int]:
    """Step 7 greedy +/-1 block packing (byte accounting on Step 7 render)."""
    units = ix["units"]
    n = len(units)
    sel, used = set(), 0
    exclude = exclude or set()
    for idx in ranked:
        if idx in exclude:
            continue
        sk = units[idx]["session_key"]
        blk = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and units[b]["session_key"] == sk and b not in exclude]
        new_b = [b for b in blk if b not in sel]
        if not new_b:
            continue
        add = sum(len((units[b]["render"] + "\n").encode("utf-8")) for b in new_b)
        if used + add <= budget:
            sel.update(new_b); used += add
        elif idx not in sel:
            cb = len((units[idx]["render"] + "\n").encode("utf-8"))
            if used + cb <= budget:
                sel.add(idx); used += cb
        if budget - used < 140:
            break
    return sorted(sel)


def render(ix, idxs) -> str:
    units = ix["units"]
    return "\n".join(units[i]["line"] for i in sorted(set(idxs), key=lambda i: units[i]["chron"]))


def parse_expansion(raw: str) -> list[str]:
    m = re.search(r"\[.*\]", raw or "", re.DOTALL)
    if not m:
        return []
    try:
        return [str(x).strip() for x in json.loads(m.group(0)) if str(x).strip()][:4]
    except Exception:
        return []


def search(ix, queries: list[str], qvecs: np.ndarray, k: int = 6, radius: int = 1, cap_bytes: int = 4800,
           already: set[int] | None = None) -> list[int]:
    """Branch search tool: per-query hybrid top-k hits (round-robin merged), each with +/-radius same-session
    framing; returns unit indices in delivery order, capped at cap_bytes of rendered lines."""
    units = ix["units"]
    n = len(units)
    per_q = []
    for qt, qv in zip(queries, qvecs):
        s = rrf_scores(ix, [qt], qv[None, :], [1.0])
        per_q.append(np.argsort(-s)[:k].tolist())
    out, seen, used = [], set(already or ()), 0
    for r in range(k):
        for lst in per_q:
            if r >= len(lst):
                continue
            idx = lst[r]
            sk = units[idx]["session_key"]
            blk = [b for b in range(idx - radius, idx + radius + 1) if 0 <= b < n and units[b]["session_key"] == sk]
            for b in blk:
                if b in seen:
                    continue
                c = len(units[b]["line"].encode("utf-8")) + 1
                if used + c > cap_bytes:
                    continue
                seen.add(b); out.append(b); used += c
    return out


def open_window(ix, idx: int, radius: int = 3) -> list[int]:
    units = ix["units"]
    sk = units[idx]["session_key"]
    return [b for b in range(idx - radius, idx + radius + 1) if 0 <= b < len(units) and units[b]["session_key"] == sk]
