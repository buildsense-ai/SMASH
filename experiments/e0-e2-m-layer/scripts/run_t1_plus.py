#!/usr/bin/env python3
"""T1-C: LoCoMo-Plus heldout-80 E2+ (M-Hybrid Broad Recall -> Evidence Selector Denoising -> Reply).

Reuses runs/e2-locomo-plus/emb_cache/case*.npz (80/80 cached).
Tests whether adding a single-shot Evidence Selector over top-35 M-Hybrid candidates
bridges the gap from E2 (61.25%) toward Branch-Only (71.25%) / Dual (72.50%) at 1 LLM selector call.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pathlib
import re
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "e2-locomo-plus"))
import run_e2 as e2  # noqa: E402
import run_e2_plus as lp  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "locomo-plus"

SELECTOR_SYSTEM = (
    "You are a memory evidence selector. You are given a current conversation turn and numbered past "
    "conversation excerpts. Identify the 1 to 6 excerpts that reveal a latent personal constraint, "
    "goal, value, causal background, or emotional state that is directly relevant to responding thoughtfully "
    "to the current turn — even if the surface words look unrelated. "
    "Ignore small talk and irrelevant turns. Return ONLY a JSON array of integer excerpt indices (e.g. [3, 12, 19]), "
    "ordered most relevant first, or [] if none are relevant."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--embed-model", default="openrouter/qwen/qwen3-embedding-8b")
    ap.add_argument("--answer-model", default="catsco/deepseek-flash")
    ap.add_argument("--judge-model", default="openrouter/qwen/qwen4-max")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge-workers", type=int, default=12)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    orig = json.loads(lp.ORIG_JSON.read_text())
    plus = json.loads(lp.PLUS_JSON.read_text())
    heldout_ids = json.loads(lp.HELDOUT_JSON.read_text())
    emb_dir = ROOT / "runs/e2-locomo-plus/emb_cache"

    pred_path = OUT / "preds_t1_plus80.jsonl"
    preds: dict[str, dict] = {}
    if pred_path.exists():
        for l in pred_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                preds[r["task"]] = r

    pending = [cid for cid in heldout_ids if f"plus-{cid}" not in preds]
    print(f"T1-C LoCoMo-Plus heldout-80: {len(preds)} cached, {len(pending)} pending", flush=True)

    lock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def gen_one(cid: int):
        task = f"plus-{cid}"
        p_item = plus[cid]
        o_item = orig[cid % len(orig)]
        units, query_turns, meta = lp.build_units(p_item, o_item)
        # Format embed_text/render identically to run_e2_plus
        for i, u in enumerate(units):
            parts = [f"Date: {u['date_time']}"]
            if i > 0 and units[i - 1]["session_key"] == u["session_key"]:
                parts.append(f"Prev - {units[i - 1]['speaker']}: {units[i - 1]['text'][:180]}")
            parts.append(f"{u['speaker']}: {u['text']}")
            if i + 1 < len(units) and units[i + 1]["session_key"] == u["session_key"]:
                parts.append(f"Next - {units[i + 1]['speaker']}: {units[i + 1]['text'][:180]}")
            u["embed_text"] = "\n".join(parts)
            u["render"] = f"[{u['date_time']}] {u['speaker']}: {u['text']}"

        unit_vecs = np.load(emb_dir / f"case{cid}.npz")["vecs"]
        bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])
        q_text = "\n".join(f"{t['speaker']}: {t['text']}" for t in query_turns)

        # 1. Expand latent queries (same as E2)
        exp_raw, _ = e2.call_chat(
            args.base_url,
            args.answer_model,
            [{"role": "system", "content": lp.EXPAND_SYSTEM}, {"role": "user", "content": q_text}],
            max_tokens=200,
            reasoning_effort="none",
            timeout=40,
        )
        m_arr = re.search(r"\[.*\]", exp_raw, re.DOTALL)
        exp_qs = []
        if m_arr:
            try:
                exp_qs = [str(x).strip() for x in json.loads(m_arr.group(0)) if str(x).strip()][:4]
            except Exception:
                pass

        all_qs = [q_text] + exp_qs
        q_vecs = e2.embed_texts(args.base_url, args.embed_model, all_qs, batch_size=16, workers=1)

        # 2. Broad RRF top-35 candidates
        n = len(units)
        rrf = np.zeros(n, dtype=np.float32)
        for qi, (qt, qv) in enumerate(zip(all_qs, q_vecs)):
            w = 1.0 if qi == 0 else 0.75
            ds = unit_vecs @ qv
            bs = bm25.score(e2.tokenize(qt))
            rd = np.empty(n, dtype=np.int32); rd[np.argsort(-ds)] = np.arange(n)
            rb = np.empty(n, dtype=np.int32); rb[np.argsort(-bs)] = np.arange(n)
            rrf += w * (1.0 / (40.0 + rd) + 0.85 / (40.0 + rb))
        cand_idx = np.argsort(-rrf)[:35].tolist()

        # 3. Single-shot Evidence Selector (denoising step!)
        cand_lines = []
        for ci, ui in enumerate(cand_idx):
            u = units[ui]
            cand_lines.append(f"[{ci}] ({u['date_time']}) {u['speaker']}: {u['text']}")
        sel_msg = f"Current conversation turn:\n{q_text}\n\nCandidate past excerpts:\n" + "\n".join(cand_lines)
        sel_raw, _ = e2.call_chat(
            args.base_url,
            args.answer_model,
            [{"role": "system", "content": SELECTOR_SYSTEM}, {"role": "user", "content": sel_msg}],
            max_tokens=512,
            reasoning_effort="low",
            timeout=60,
        )
        chosen_ci = []
        m_sel = re.search(r"\[[0-9,\s]*\]", sel_raw)
        if m_sel:
            try:
                chosen_ci = [int(x) for x in json.loads(m_sel.group(0)) if isinstance(x, int) and 0 <= x < len(cand_idx)][:6]
            except Exception:
                pass

        # Expand +/-1 neighbor around chosen excerpts (fallback to top-8 if empty)
        chosen_u = [cand_idx[i] for i in chosen_ci] if chosen_ci else cand_idx[:8]
        sel_set = set()
        for ui in chosen_u:
            sk = units[ui]["session_key"]
            for b in (ui - 1, ui, ui + 1):
                if 0 <= b < n and units[b]["session_key"] == sk:
                    sel_set.add(b)
        ordered = sorted(sel_set)
        ctx = "\n".join(units[i]["render"] for i in ordered)
        # Hard 8 kB cap
        while len(ctx.encode("utf-8")) > 8192 and ordered:
            ordered.pop()
            ctx = "\n".join(units[i]["render"] for i in ordered)

        # 4. Generate natural reply
        user_msg = f"Relevant past conversation memories:\n{ctx}\n\nCurrent conversation:\n{q_text}\n\nReply naturally and concisely:"
        ans, usage = e2.call_chat(
            args.base_url,
            args.answer_model,
            [{"role": "system", "content": lp.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=1024,
            reasoning_effort="low",
            timeout=90,
        )
        return {
            "task": task,
            "case_id": cid,
            "category": p_item.get("relation_type", "unknown").lower(),
            "selected_count": len(chosen_ci),
            "ctx_bytes": len(ctx.encode("utf-8")),
            "answer": ans,
            "usage": usage,
        }

    if pending:
        with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(gen_one, cid) for cid in pending]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    preds[rec["task"]] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 10 == 0 or done == len(pending):
                        print(f"  [gen] {done}/{len(pending)} ({time.monotonic()-t0:.0f}s)", flush=True)

    # Judge with upstream Cognitive template via openrouter/qwen/qwen4-max
    grade_path = OUT / "grades_t1_plus80.jsonl"
    grades: dict[str, dict] = {}
    if grade_path.exists():
        for l in grade_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                grades[r["task"]] = r

    pending_g = [cid for cid in heldout_ids if f"plus-{cid}" in preds and f"plus-{cid}" not in grades]
    print(f"Judging T1-C: {len(grades)} cached, {len(pending_g)} pending", flush=True)

    def judge_one(cid: int):
        task = f"plus-{cid}"
        p_item = plus[cid]
        o_item = orig[cid % len(orig)]
        ctx = lp.build_context(p_item, o_item)
        cue = "\n".join(t["speaker"] + "：" + t["text"] for t in ctx["cue_turns"])
        prompt = lp.COGNITIVE_TEMPLATE.format(evidence=cue, pred=preds[task]["answer"])
        raw, _ = e2.call_chat(
            args.base_url,
            args.judge_model,
            [{"role": "user", "content": prompt}],
            max_tokens=1000,
            reasoning_effort="none",
            timeout=60,
        )
        m = re.search(r'"label"\s*:\s*"(correct|wrong)"', raw, re.IGNORECASE)
        lbl = m.group(1).lower() if m else ("correct" if "correct" in raw.lower() and "wrong" not in raw.lower() else "wrong")
        return {
            "task": task,
            "case_id": cid,
            "category": preds[task]["category"],
            "label": lbl,
            "score": 1 if lbl == "correct" else 0,
        }

    if pending_g:
        done_g = 0
        with grade_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = [pool.submit(judge_one, cid) for cid in pending_g]
            for f in as_completed(futs):
                rec = f.result()
                with lock:
                    grades[rec["task"]] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_g += 1
                    if done_g % 10 == 0 or done_g == len(pending_g):
                        print(f"  [judge] {done_g}/{len(pending_g)}", flush=True)

    rows = [grades[f"plus-{cid}"] for cid in heldout_ids if f"plus-{cid}" in grades]
    n = len(rows); k = sum(r["score"] for r in rows)
    by_cat = {}
    for cat in ("causal", "state", "goal", "value"):
        sub = [r for r in rows if r["category"] == cat]
        kc = sum(r["score"] for r in sub)
        by_cat[cat] = {"n": len(sub), "correct": kc, "accuracy": round(kc / len(sub), 4) if sub else 0.0, "wilson95": list(e2.wilson_ci(kg if False else kc, len(sub)))}
    report = {
        "experiment": "T1-C LoCoMo-Plus heldout-80 E2+ (M-Hybrid broad recall + single-shot Evidence Selector denoising, 8 kB)",
        "answer_model": args.answer_model,
        "judge_model": args.judge_model,
        "n": n, "correct": k, "accuracy": round(k / n, 4),
        "wilson95": list(e2.wilson_ci(k, n)),
        "by_category": by_cat,
    }
    (OUT / "report_t1_plus80.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
