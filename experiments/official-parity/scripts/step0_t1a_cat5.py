#!/usr/bin/env python3
"""Step 0 ($0 OpenAI): T1-A Cat 5 baseline on LoCoMo adversarial questions (n=446).

- Exact unmodified T1-A 16 kB retrieval pipeline (same hybrid retriever as runs/t1-upgrade/run_t1_locomo.py,
  extended to Cat 5 exactly as runs/t2-oracle-and-reader/reader_cal did).
- Answer model: catsco/deepseek-flash, reasoning_effort="low", verbatim T1-A/E2 system prompt that ends with
  'If the excerpts do not contain the answer, reply: No information available.'
- Scoring: exact upstream LoCoMo Cat 5 abstention scorer (evaluation.py eval_question_answering category==5 branch).
- Output: runs/official-parity/t1a_cat5_baseline.json + resumable preds JSONL.

Embeddings: STRICTLY reuse caches; never call OpenRouter.
"""
from __future__ import annotations

import re
import sys
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "t1-upgrade"))
sys.path.insert(0, str(ROOT / "runs" / "t2-oracle-and-reader"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

import run_e2 as e2  # noqa: E402
import run_t1_locomo as t1  # noqa: E402
import lib_common as lc  # noqa: E402
import parity_lib as pl  # noqa: E402

OUT = ROOT / "runs" / "official-parity"
T1OUT = ROOT / "runs" / "t1-upgrade" / "locomo"
T2CACHE = ROOT / "runs" / "t2-oracle-and-reader" / "cache"
BUDGET = 16384
BASE_URL = pl.BASE_URL
ANSWER_MODEL = "catsco/deepseek-flash"


def is_abstention(ans: str) -> bool:
    low = (ans or "").lower()
    return "no information available" in low or "not mentioned" in low


def build_cat5_setup(base_url: str):
    """Exact replication of the T1-A retrieval prep for cat5 questions (as in run_reader_cal.py)."""
    orig = json.loads(e2.LOCOMO_JSON.read_text())
    npz = np.load(ROOT / "runs" / "e2-m-hybrid" / "embeddings_cache.npz")
    turn_vecs_all = npz["turn_vecs"]

    conv_turns, conv_slices, cat5_items = {}, {}, []
    offset = 0
    for c in orig:
        sid = c["sample_id"]
        turns = e2.extract_turns(c)
        for tr in turns:
            dt = t1.parse_locomo_date(tr["date_time"])
            tr["text_t1"] = t1.annotate_relative_time(tr["text"], dt)
            tr["render_t1"] = f"[{tr['date_time']}] {tr['speaker']}: {tr['text_t1']}"
        conv_turns[sid] = turns
        conv_slices[sid] = (offset, offset + len(turns))
        offset += len(turns)
        for i, q in enumerate(c["qa"]):
            if q["category"] == 5:
                cat5_items.append({
                    "task": f"original-{sid}-{i}", "sample_id": sid, "qa": q,
                    "question": q["question"], "answer": str(q.get("answer") or ""),
                    "category": 5,
                    "evidence": [p for e in q.get("evidence", []) for p in re.split(r"[;,\s]+", e.strip()) if p],
                })

    q5vecs = np.load(T2CACHE / "locomo_cat5_qvecs.npz")["vecs"]
    assert len(q5vecs) == len(cat5_items), f"cat5 qvec cache mismatch {len(q5vecs)} vs {len(cat5_items)}"

    conv_bm25 = {sid: e2.BM25Index([e2.tokenize(t["embed_text"]) for t in turns]) for sid, turns in conv_turns.items()}

    decomp_map = {}
    for r in lc.load_jsonl(T1OUT / "decompositions.jsonl"):
        decomp_map[r["task"]] = r["sub_queries"]
    for r in lc.load_jsonl(T2CACHE / "decompositions_cat5.jsonl"):
        decomp_map[r["task"]] = r["sub_queries"]
    for r in lc.load_jsonl(OUT / "decompositions_cat5_extra.jsonl"):
        decomp_map[r["task"]] = r["sub_queries"]

    triggered = [it for it in cat5_items if t1.MULTIHOP_TRIGGER.search(it["question"])]
    pending_d = [it for it in triggered if it["task"] not in decomp_map]
    print(f"cat5 decomposition: triggered {len(triggered)}/{len(cat5_items)}, pending {len(pending_d)}", flush=True)
    if pending_d:
        dlock = threading.Lock()
        with (OUT / "decompositions_cat5_extra.jsonl").open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=12) as pool:
            futs = {pool.submit(t1.decompose_query, base_url, ANSWER_MODEL, it["question"]): it for it in pending_d}
            for f in as_completed(futs):
                it = futs[f]
                sqs = f.result()
                with dlock:
                    decomp_map[it["task"]] = sqs
                    fout.write(json.dumps({"task": it["task"], "sub_queries": sqs}, ensure_ascii=False) + "\n")
                    fout.flush()

    # sub-query embedding slices must reproduce run_reader_cal ordering exactly
    cat5_subs = []
    cat5_sub_slices = {}
    for it in cat5_items:
        sqs = decomp_map.get(it["task"], [])
        if sqs:
            s0 = len(cat5_subs)
            cat5_subs.extend(sqs)
            cat5_sub_slices[it["task"]] = (s0, len(cat5_subs))
    sub5_cache = T2CACHE / "sub_embeddings_cat5.npz"
    if sub5_cache.exists() and len(np.load(sub5_cache)["vecs"]) == len(cat5_subs):
        sub5_vecs = np.load(sub5_cache)["vecs"]
    else:
        # extra sub-queries appeared (new decompositions): embed ONLY via cache failure is not acceptable;
        # OpenRouter is 402, so fail hard with a clear message unless cache matches.
        raise SystemExit(
            f"HARD FAIL: cat5 sub-query embedding cache mismatch ({sub5_cache} has "
            f"{len(np.load(sub5_cache)['vecs']) if sub5_cache.exists() else 'nothing'}, need {len(cat5_subs)}). "
            "OpenRouter embeddings are 402-blocked; cannot recompute. Aborting per strict cache rule."
        )
    return cat5_items, conv_turns, conv_slices, conv_bm25, turn_vecs_all, q5vecs, decomp_map, cat5_sub_slices, sub5_vecs


def main():
    base_url = BASE_URL
    (cat5_items, conv_turns, conv_slices, conv_bm25, turn_vecs_all,
     q5vecs, decomp_map, cat5_sub_slices, sub5_vecs) = build_cat5_setup(base_url)

    contexts = {}
    for k, it in enumerate(cat5_items):
        sid = it["sample_id"]
        s0, s1 = conv_slices[sid]
        sqs = decomp_map.get(it["task"], [])
        if it["task"] in cat5_sub_slices:
            a, b = cat5_sub_slices[it["task"]]
            svecs = sub5_vecs[a:b]
        else:
            svecs = None
        ctx, deliv = t1.retrieve_t1(it["question"], q5vecs[k], sqs, svecs,
                                    conv_turns[sid], turn_vecs_all[s0:s1], conv_bm25[sid], BUDGET)
        contexts[it["task"]] = ctx
    print(f"retrieval done for {len(contexts)} cat5 questions", flush=True)

    pred_path = OUT / "preds_t1a_cat5_baseline.jsonl"
    preds = {r["task"]: r for r in pl.load_jsonl(pred_path)}
    pending = [it for it in cat5_items if it["task"] not in preds]
    print(f"generate: {len(preds)} cached, {len(pending)} pending via {ANSWER_MODEL} reasoning_effort=low", flush=True)

    lock = threading.Lock()
    errs = 0

    def gen_one(it):
        ctx = contexts[it["task"]]
        user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {it['question']}\nAnswer concisely:"
        ans, usage, meta = pl.chat(
            base_url, ANSWER_MODEL,
            [{"role": "system", "content": e2.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=1024, reasoning_effort="low", timeout=120,
            pinned_suffix="deepseek-flash", script="step0", stage="gen_cat5", key=it["task"],
        )
        return {
            "task": it["task"], "category": 5, "answer": ans,
            "abstained": is_abstention(ans),
            "cat5_score": 1 if is_abstention(ans) else 0,
            "ctx_bytes": len(ctx.encode("utf-8")),
            "model": meta["model"], "usage": usage,
        }

    if pending:
        done = 0
        t0 = time.monotonic()
        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(gen_one, it) for it in pending]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        preds[rec["task"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 100 == 0 or done == len(pending):
                            print(f"  [gen] {done}/{len(pending)} ({time.monotonic()-t0:.0f}s)", flush=True)
                except Exception as exc:
                    with lock:
                        errs += 1
                        print(f"  [gen ERR {errs}]: {exc}", flush=True)

    rows = [preds[it["task"]] for it in cat5_items if it["task"] in preds]
    n = len(rows)
    k = sum(r["cat5_score"] for r in rows)
    abst = sum(1 for r in rows if r["abstained"])
    report = {
        "experiment": "Step 0: T1-A Cat 5 baseline (unmodified 16 kB prompt, reasoning_effort=low)",
        "answer_model": ANSWER_MODEL,
        "system_prompt": e2.ANSWER_SYSTEM,
        "budget_bytes": BUDGET,
        "scorer": "upstream LoCoMo evaluation.py category==5 branch: 'no information available' in output.lower() or 'not mentioned' in output.lower()",
        "n": n, "correct_abstentions": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": pl.wilson_ci(k, n),
        "abstained_count": abst,
        "errors": errs,
        "missing": [it["task"] for it in cat5_items if it["task"] not in preds],
        "reference_flat_rag_8k_cat5": 0.8924,
        "openai_spend_usd": 0.0,
    }
    (OUT / "t1a_cat5_baseline.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
