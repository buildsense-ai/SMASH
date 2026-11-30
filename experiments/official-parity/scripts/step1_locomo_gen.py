#!/usr/bin/env python3
"""Step 1 (~$6-8 OpenAI): LoCoMo gpt-4o-mini parity generation on all 1,986 questions (Cat 1-4 + Cat 5).

Reader: openai/gpt-4o-mini-2024-07-18 (temperature=0, record system_fingerprint, verbatim
'No information available.' system prompt = e2.ANSWER_SYSTEM).

3 arms:
  1. gpt4omini_e2_8k        — frozen E2 retriever (run_e2.retrieve_hybrid) @ 8192 B, cached qwen3-embedding vecs.
  2. gpt4omini_e2_16k       — same frozen E2 retriever @ 16384 B.
  3. gpt4omini_full_context — all sessions verbatim with timestamps & blip_caption (no retrieval).
                              Messages structured [system, conversation_prefix(user), question(user)] with
                              prompt_cache_key=f"locomo-{sample_id}"; one warm-up call per conversation first;
                              low concurrency within a conversation, parallel across the 10 conversations.

Cat 5 scored separately with upstream abstention scorer; Cat 1-4 scored by Step 2 judge pass.

Embeddings: STRICTLY reuse runs/e2-m-hybrid/embeddings_cache.npz + runs/t2-oracle-and-reader/cache cat5 qvecs.
HARD FAIL on any cache miss. Never call OpenRouter.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

import run_e2 as e2  # noqa: E402
import parity_lib as pl  # noqa: E402

OUT = ROOT / "runs" / "official-parity"
T2CACHE = ROOT / "runs" / "t2-oracle-and-reader" / "cache"
BASE_URL = pl.BASE_URL
READER = "openai/gpt-4o-mini-2024-07-18"
PINNED_SUFFIX = "gpt-4o-mini-2024-07-18"


def is_abstention(ans: str) -> bool:
    low = (ans or "").lower()
    return "no information available" in low or "not mentioned" in low


def load_all_qa():
    """All 1,986 questions in locomo order. qidx_cat14 indexes into cached q_vecs for cat 1-4 rows."""
    orig = json.loads(e2.LOCOMO_JSON.read_text())
    conv_turns, conv_slices, qa_items = {}, {}, []
    offset = 0
    n_cat14 = 0
    n_cat5 = 0
    for c in orig:
        sid = c["sample_id"]
        turns = e2.extract_turns(c)
        conv_turns[sid] = turns
        conv_slices[sid] = (offset, offset + len(turns))
        offset += len(turns)
        for i, q in enumerate(c["qa"]):
            it = {
                "task": f"original-{sid}-{i}", "sample_id": sid, "qa": q,
                "question": q["question"], "answer": str(q.get("answer") or ""),
                "category": q["category"],
                "evidence": [p for e in q.get("evidence", []) for p in re.split(r"[;,\s]+", e.strip()) if p],
                "qidx_cat14": None, "qidx_cat5": None,
            }
            if q["category"] in (1, 2, 3, 4):
                it["qidx_cat14"] = n_cat14
                n_cat14 += 1
            elif q["category"] == 5:
                it["qidx_cat5"] = n_cat5
                n_cat5 += 1
            else:
                raise ValueError(f"unexpected category {q['category']}")
            qa_items.append(it)
    return conv_turns, conv_slices, qa_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["e2_8k", "e2_16k", "full_context", "all"], default="all")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    conv_turns, conv_slices, qa_items = load_all_qa()
    npz = np.load(ROOT / "runs" / "e2-m-hybrid" / "embeddings_cache.npz")
    turn_vecs_all, q_vecs_cat14 = npz["turn_vecs"], npz["q_vecs"]
    q5vecs = np.load(T2CACHE / "locomo_cat5_qvecs.npz")["vecs"]
    n_cat14 = sum(1 for it in qa_items if it["category"] in (1, 2, 3, 4))
    n_cat5 = sum(1 for it in qa_items if it["category"] == 5)
    assert len(q_vecs_cat14) == n_cat14 and len(q5vecs) == n_cat5, "embedding cache mismatch — HARD FAIL"
    print(f"loaded {len(qa_items)} questions (cat1-4={n_cat14}, cat5={n_cat5}); embedding caches verified", flush=True)

    conv_bm25 = {sid: e2.BM25Index([e2.tokenize(t["embed_text"]) for t in turns]) for sid, turns in conv_turns.items()}

    def qvec_for(it):
        if it["category"] in (1, 2, 3, 4):
            return q_vecs_cat14[it["qidx_cat14"]]
        return q5vecs[it["qidx_cat5"]]

    # ---------- retrieval arms ----------
    def retrieve_contexts(budget: int) -> dict[str, str]:
        ctxs = {}
        for it in qa_items:
            sid = it["sample_id"]
            s0, s1 = conv_slices[sid]
            ctx, _ = e2.retrieve_hybrid(
                it["question"], qvec_for(it), conv_turns[sid],
                turn_vecs_all[s0:s1], conv_bm25[sid], budget,
            )
            ctxs[it["task"]] = ctx
        return ctxs

    # ---------- full-context rendering (verbatim, timestamps + blip_caption; NO t1 hints) ----------
    def full_context_for(sid: str) -> str:
        lines, last_sess = [], None
        for tr in conv_turns[sid]:
            if tr["session_num"] != last_sess:
                if lines:
                    lines.append("")
                lines.append(f"=== Session {tr['session_num']} ({tr['date_time']}) ===")
                last_sess = tr["session_num"]
            lines.append(f"[{tr['date_time']}] {tr['speaker']}: {tr['text']}")
        return "\n".join(lines)

    lock = threading.Lock()

    def run_retrieval_arm(arm: str, budget: int):
        pred_path = OUT / f"preds_gpt4omini_{arm}.jsonl"
        preds = {r["task"]: r for r in pl.load_jsonl(pred_path)}
        pending = [it for it in qa_items if it["task"] not in preds]
        if not pending:
            print(f"[{arm}] complete already ({len(preds)} rows)", flush=True)
            return
        print(f"[{arm}] retrieving contexts (frozen E2 @ {budget} B)...", flush=True)
        contexts = retrieve_contexts(budget)
        print(f"[{arm}] {len(preds)} cached, {len(pending)} pending", flush=True)
        errs = 0
        done = 0
        t0 = time.monotonic()

        def gen_one(it):
            ctx = contexts[it["task"]]
            user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {it['question']}\nAnswer concisely:"
            pl.raise_if_cap()
            ans, usage, meta = pl.chat(
                BASE_URL, READER,
                [{"role": "system", "content": e2.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
                temperature=0, max_tokens=512, timeout=120,
                pinned_suffix=PINNED_SUFFIX, script="step1", stage=f"gen_{arm}", key=it["task"],
            )
            return {
                "task": it["task"], "category": it["category"], "answer": ans,
                "system_fingerprint": meta["system_fingerprint"], "model": meta["model"],
                "ctx_bytes": len(ctx.encode("utf-8")), "usage": usage,
                "abstained": is_abstention(ans),
            }

        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(gen_one, it) for it in pending]
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        preds[rec["task"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 200 == 0 or done == len(pending):
                            print(f"  [{arm}] {done}/{len(pending)} ({time.monotonic()-t0:.0f}s) spend=${pl.ledger_total_usd():.2f}", flush=True)
                except Exception as exc:
                    with lock:
                        errs += 1
                        print(f"  [{arm} ERR {errs}]: {exc}", flush=True)
        print(f"[{arm}] done, errors={errs}", flush=True)

    def run_full_context_arm():
        arm = "full_context"
        pred_path = OUT / "preds_gpt4omini_full_context.jsonl"
        preds = {r["task"]: r for r in pl.load_jsonl(pred_path)}
        pending = [it for it in qa_items if it["task"] not in preds]
        if not pending:
            print(f"[{arm}] complete already ({len(preds)} rows)", flush=True)
            return
        # group pending by conversation
        by_conv: dict[str, list[dict]] = {}
        for it in pending:
            by_conv.setdefault(it["sample_id"], []).append(it)
        print(f"[{arm}] {len(preds)} cached, {len(pending)} pending across {len(by_conv)} conversations", flush=True)
        conv_ctx = {sid: full_context_for(sid) for sid in by_conv}
        for sid, ctx in conv_ctx.items():
            print(f"  conv {sid}: {len(ctx.encode('utf-8'))} bytes, {len(by_conv[sid])} pending", flush=True)

        errs = 0
        t0 = time.monotonic()

        def run_conv(sid: str, items: list[dict]):
            """Serial within conversation: warm-up then one question at a time (max cache hits)."""
            ctx = conv_ctx[sid]
            prefix_msg = {"role": "user", "content": f"Conversation excerpts:\n{ctx}"}
            cache_key = f"locomo-{sid}"
            results = []
            # 1 warm-up call per conversation (answer content discarded; primes the prompt cache)
            try:
                pl.raise_if_cap()
                pl.chat(
                    BASE_URL, READER,
                    [{"role": "system", "content": e2.ANSWER_SYSTEM}, prefix_msg,
                     {"role": "user", "content": "Reply with exactly: ready"}],
                    temperature=0, max_tokens=4, timeout=120,
                    pinned_suffix=PINNED_SUFFIX, script="step1", stage="gen_full_context_warmup", key=f"warmup-{sid}",
                    extra={"prompt_cache_key": cache_key},
                )
            except SystemExit:
                raise
            except Exception as exc:
                print(f"  [{arm}] warmup {sid} failed (continuing): {exc}", flush=True)
            for it in items:
                pl.raise_if_cap()
                ans, usage, meta = pl.chat(
                    BASE_URL, READER,
                    [{"role": "system", "content": e2.ANSWER_SYSTEM}, prefix_msg,
                     {"role": "user", "content": f"Question: {it['question']}\nAnswer concisely:"}],
                    temperature=0, max_tokens=512, timeout=180,
                    pinned_suffix=PINNED_SUFFIX, script="step1", stage="gen_full_context", key=it["task"],
                    extra={"prompt_cache_key": cache_key},
                )
                rec = {
                    "task": it["task"], "category": it["category"], "answer": ans,
                    "system_fingerprint": meta["system_fingerprint"], "model": meta["model"],
                    "ctx_bytes": len(ctx.encode("utf-8")), "usage": usage,
                    "abstained": is_abstention(ans),
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                }
                results.append(rec)
                time.sleep(0.4)  # low concurrency within a conversation
            return results

        done = 0
        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=min(10, len(by_conv))) as pool:
            futs = {pool.submit(run_conv, sid, items): sid for sid, items in by_conv.items()}
            for f in as_completed(futs):
                sid = futs[f]
                try:
                    for rec in f.result():
                        with lock:
                            preds[rec["task"]] = rec
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done += 1
                    print(f"  [{arm}] conv {sid} finished; total {done}/{len(pending)}, spend=${pl.ledger_total_usd():.2f}", flush=True)
                except SystemExit:
                    raise
                except Exception as exc:
                    errs += 1
                    print(f"  [{arm} conv {sid} ERR {errs}]: {exc}", flush=True)
        # NOTE: conversations that errored mid-way leave their remaining questions uncached; resumable on rerun.
        print(f"[{arm}] done, errors={errs}", flush=True)

    arms = {
        "e2_8k": lambda: run_retrieval_arm("e2_8k", 8192),
        "e2_16k": lambda: run_retrieval_arm("e2_16k", 16384),
        "full_context": run_full_context_arm,
    }
    selected = list(arms) if args.arm == "all" else [args.arm]
    # run arms concurrently (retrieval arms share nothing mutable; ledger is file-locked)
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        futs = [pool.submit(arms[a]) for a in selected]
        for f in as_completed(futs):
            f.result()

    print(f"STEP1 COMPLETE. cumulative openai spend: ${pl.ledger_total_usd():.2f}", flush=True)


if __name__ == "__main__":
    main()
