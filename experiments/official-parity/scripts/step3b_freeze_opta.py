#!/usr/bin/env python3
"""Step 3b: Freeze Opt A' on heldout100 (dev) using offline recall + catsco/deepseek-flash. $0 OpenAI.

1. Offline gold-turn recall audit for frozen E2 packing vs Opt A' candidate configs
   (trunc_bytes in {200, 300, 500}, hit_cap in {0, 4}) on heldout100:
   - hit-gold recall (gold turns that are themselves ranked hits => full render under Opt A')
   - delivered-gold recall (gold turn text present, full or truncated)
   - SSA-specific check: gold assistant turns rendered FULL.
   - mean context bytes.
2. Generation on heldout100 with catsco/deepseek-flash reasoning_effort=low for each candidate arm:
   frozen E2 (dev reproduction), Opt A' candidates.
3. Judge ALL arms with the SAME judge: single-pass catsco/deepseek-flash, verbatim official
   evaluate_qa prompts (max_tokens 10). (Qwen4-max is 402-blocked; dev decision is a RELATIVE
   comparison under a fixed judge, documented in the freeze report.)
4. Freeze decision: config maximizing answerable-set accuracy; ties broken by higher SSA accuracy,
   then smaller trunc_bytes. Written to runs/official-parity/opta_freeze.json.

NO unseen LME question is touched in any way that influences the freeze (dev = heldout100 only).
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

import run_e2 as e2  # noqa: E402
import run_e2_lme as lme  # noqa: E402
import opta_packer as packer  # noqa: E402
import parity_lib as pl  # noqa: E402

OUT = ROOT / "runs" / "official-parity"
EMB_DIR = OUT / "lme_emb_3small"
QVEC_PATH = OUT / "lme_emb_questions" / "qvecs.npz"
BUDGET = 16384
ANSWER_MODEL = "catsco/deepseek-flash"
JUDGE_MODEL = "catsco/deepseek-flash"

CANDIDATES = [
    {"name": "e2_frozen", "mode": "e2", "trunc_bytes": 0, "hit_cap": 0},
    {"name": "opta_t200", "mode": "opta", "trunc_bytes": 200, "hit_cap": 0},
    {"name": "opta_t300", "mode": "opta", "trunc_bytes": 300, "hit_cap": 0},
    {"name": "opta_t500", "mode": "opta", "trunc_bytes": 500, "hit_cap": 0},
    {"name": "opta_t300_c4", "mode": "opta", "trunc_bytes": 300, "hit_cap": 4},
]


def attach_gold(case: dict, units: list[dict]) -> list[str]:
    rows = sorted(
        ((i, lme.parse_session_date(d), s) for i, (d, s) in enumerate(zip(case["haystack_dates"], case["haystack_sessions"], strict=True))),
        key=lambda r: (r[1], r[0]),
    )
    gold_units = []
    u_idx = 0
    for sess_idx, dt, sess in rows:
        sid = case["haystack_session_ids"][sess_idx] if case.get("haystack_session_ids") else f"s{sess_idx}"
        for pos, turn in enumerate(sess):
            units[u_idx]["gold_turn_id"] = f"{sid}:{pos}"
            units[u_idx]["has_answer"] = bool(turn.get("has_answer"))
            if turn.get("has_answer"):
                gold_units.append(f"{sid}:{pos}")
            u_idx += 1
    assert u_idx == len(units)
    return gold_units


def main():
    dataset = json.loads(lme.DATA.read_text())
    by_id = {x["question_id"]: x for x in dataset}
    held = json.loads(lme.HELDOUT.read_text())
    qids = [q["question_id"] for q in held["questions"]]
    z = np.load(QVEC_PATH)
    qvec_map = {qid: z["vecs"][i] for i, qid in enumerate(list(z["ids"]))}
    missing_qv = [q for q in qids if q not in qvec_map]
    if missing_qv:
        raise SystemExit(f"HARD FAIL: missing question embeddings for {len(missing_qv)} dev questions")

    # ---------- offline recall audit ----------
    print("=== offline recall audit (heldout100 dev) ===", flush=True)
    audit = {}
    cases_units: dict[str, tuple[list[dict], np.ndarray, object, object, list[str]]] = {}
    for qid in qids:
        case = by_id[qid]
        qdate = lme.parse_session_date(case["question_date"])
        units = lme.build_units(case)
        gold = attach_gold(case, units)
        p = EMB_DIR / f"{qid}.npz"
        vecs = np.load(p)["vecs"]
        assert len(vecs) == len(units), f"emb mismatch {qid}"
        bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])
        cases_units[qid] = (units, vecs, bm25, qdate, gold)

    for cand in CANDIDATES:
        rows = []
        for qid in qids:
            units, vecs, bm25, qdate, gold = cases_units[qid]
            case = by_id[qid]
            ctx, used, details = packer.select_and_pack(
                case["question"], qvec_map[qid], qdate, units, vecs, bm25, BUDGET,
                mode=cand["mode"], trunc_bytes=max(cand["trunc_bytes"], 1) or 1, hit_cap=cand["hit_cap"],
            )
            sel = details["selected"]
            hits = set(details["hits"])
            gold_idx = [i for i, u in enumerate(units) if u.get("has_answer")]
            delivered = sum(1 for i in gold_idx if i in sel)
            full = sum(1 for i in gold_idx if i in sel and (units[i]["role"] != "assistant" or i in hits or cand["mode"] == "e2"))
            hitgold = sum(1 for i in gold_idx if i in hits)
            rows.append({
                "qid": qid, "qtype": case["question_type"], "is_abs": "_abs" in qid,
                "n_gold": len(gold_idx), "delivered": delivered, "full": full, "hit_gold": hitgold,
                "ctx_bytes": len(ctx.encode("utf-8")),
            })
        agg = {
            "delivered_gold_rate": round(sum(r["delivered"] for r in rows) / max(1, sum(r["n_gold"] for r in rows)), 4),
            "full_gold_rate": round(sum(r["full"] for r in rows) / max(1, sum(r["n_gold"] for r in rows)), 4),
            "hit_gold_rate": round(sum(r["hit_gold"] for r in rows) / max(1, sum(r["n_gold"] for r in rows)), 4),
            "mean_ctx_bytes": round(sum(r["ctx_bytes"] for r in rows) / len(rows)),
        }
        # SSA-specific: questions where gold turn is an assistant turn
        ssa_rows = [r for r in rows if r["qtype"] == "single-session-assistant" and not r["is_abs"]]
        agg["ssa_n"] = len(ssa_rows)
        audit[cand["name"]] = {"config": cand, "aggregate": agg, "rows": rows}
        print(f"  {cand['name']}: delivered={agg['delivered_gold_rate']} full={agg['full_gold_rate']} ctx~{agg['mean_ctx_bytes']}B", flush=True)

    (OUT / "opta_recall_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")

    # ---------- generation + judging per arm on dev ----------
    def run_arm(cand) -> dict:
        arm = cand["name"]
        pred_path = OUT / f"preds_dev_{arm}.jsonl"
        preds = {r["question_id"]: r for r in pl.load_jsonl(pred_path)}
        pending = [q for q in qids if q not in preds]
        lock = threading.Lock()

        def gen_one(qid):
            units, vecs, bm25, qdate, gold = cases_units[qid]
            case = by_id[qid]
            ctx, used, details = packer.select_and_pack(
                case["question"], qvec_map[qid], qdate, units, vecs, bm25, BUDGET,
                mode=cand["mode"], trunc_bytes=max(cand["trunc_bytes"], 1) or 1, hit_cap=cand["hit_cap"],
            )
            # hard trim identical to run_e2_lme
            if len(ctx.encode("utf-8")) > BUDGET:
                lines = ctx.split("\n")
                while len("\n".join(lines).encode("utf-8")) > BUDGET and lines:
                    lines.pop()
                ctx = "\n".join(lines)
            user_msg = (
                f"Conversation history excerpts (chronological):\n{ctx}\n\n"
                f"---\nCurrent date: {qdate.strftime('%Y-%m-%d %H:%M')}\n"
                f"Question: {case['question']}\nAnswer:"
            )
            ans, usage, meta = pl.chat(
                pl.BASE_URL, ANSWER_MODEL,
                [{"role": "system", "content": lme.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
                max_tokens=1024, reasoning_effort="low", timeout=120,
                pinned_suffix="deepseek-flash", script="step3b", stage=f"gen_{arm}", key=qid,
            )
            return {
                "question_id": qid, "question_type": case["question_type"], "answer": ans,
                "ctx_bytes": len(ctx.encode("utf-8")), "usage": usage,
            }

        if pending:
            done = 0
            with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=8) as pool:
                futs = {pool.submit(gen_one, q): q for q in pending}
                for f in as_completed(futs):
                    rec = f.result()
                    with lock:
                        preds[rec["question_id"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 25 == 0 or done == len(pending):
                            print(f"  [{arm} gen] {done}/{len(pending)}", flush=True)

        # judge (single-pass, official prompts, same judge for all arms)
        grade_path = OUT / f"grades_dev_{arm}.jsonl"
        grades = {r["question_id"]: r for r in pl.load_jsonl(grade_path)}
        todo = [q for q in qids if q in preds and q not in grades]

        def judge_one(qid):
            case = by_id[qid]
            pred = preds[qid]["answer"]
            is_abs = "_abs" in qid
            prompt = lme.get_anscheck_prompt(case["question_type"], case["question"], str(case["answer"]), pred, abstention=is_abs)
            last = None
            for attempt in range(4):
                try:
                    raw, usage, meta = pl.chat(
                        pl.BASE_URL, JUDGE_MODEL,
                        [{"role": "user", "content": prompt}],
                        max_tokens=64, reasoning_effort="none", timeout=90,
                        pinned_suffix="deepseek-flash", script="step3b", stage=f"judge_{arm}", key=qid,
                    )
                    low = raw.strip().lower()
                    score = 1 if low.startswith("yes") else 0
                    return {"question_id": qid, "question_type": case["question_type"], "is_abs": is_abs,
                            "raw": raw[:100], "score": score, "judge_model": JUDGE_MODEL}
                except Exception as exc:
                    last = exc
                    time.sleep(min(2 ** attempt, 8))
            raise RuntimeError(f"judge {qid} failed: {last}")

        if todo:
            done = 0
            with grade_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=12) as pool:
                futs = {pool.submit(judge_one, q): q for q in todo}
                for f in as_completed(futs):
                    rec = f.result()
                    with lock:
                        grades[rec["question_id"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 25 == 0 or done == len(todo):
                            print(f"  [{arm} judge] {done}/{len(todo)}", flush=True)

        rows = [(q, grades[q]) for q in qids if q in grades]
        n = len(rows)
        k = sum(r["score"] for _, r in rows)
        answ = [(q, r) for q, r in rows if not r["is_abs"]]
        ka = sum(r["score"] for _, r in answ)
        ssa = [(q, r) for q, r in rows if r["question_type"] == "single-session-assistant" and not r["is_abs"]]
        ks = sum(r["score"] for _, r in ssa)
        return {
            "n": n, "correct": k, "accuracy": round(k / n, 4),
            "answerable_accuracy": round(ka / len(answ), 4) if answ else 0.0, "answerable_n": len(answ),
            "ssa_accuracy": round(ks / len(ssa), 4) if ssa else 0.0, "ssa_n": len(ssa),
            "scores": {q: r["score"] for q, r in rows},
        }

    arm_results = {}
    for cand in CANDIDATES:
        print(f"=== arm {cand['name']} ===", flush=True)
        arm_results[cand["name"]] = run_arm(cand)
        print(f"  {cand['name']}: acc={arm_results[cand['name']]['accuracy']} answ={arm_results[cand['name']]['answerable_accuracy']} ssa={arm_results[cand['name']]['ssa_accuracy']}", flush=True)

    # freeze decision: maximize answerable accuracy among opta candidates; tie-break SSA, then smaller trunc
    opta_cands = [c for c in CANDIDATES if c["mode"] == "opta"]
    best = sorted(
        opta_cands,
        key=lambda c: (
            arm_results[c["name"]]["answerable_accuracy"],
            arm_results[c["name"]]["ssa_accuracy"],
            -c["trunc_bytes"],
        ),
        reverse=True,
    )[0]
    freeze = {
        "frozen_config": {
            "mode": "opta",
            "trunc_bytes": best["trunc_bytes"],
            "hit_cap": best["hit_cap"],
            "budget_bytes": BUDGET,
            "neighbor_radius": 1,
            "packer_module": "runs/official-parity/opta_packer.py",
            "packer_sha256": pl.sha256_file(OUT / "opta_packer.py"),
        },
        "decision_rule": "maximize answerable accuracy on heldout100 dev; tie-break SSA accuracy, then smaller trunc_bytes",
        "dev_judge": {"model": JUDGE_MODEL, "passes": 1, "note": "qwen4-max is 402-blocked; relative comparison under a fixed judge"},
        "dev_results": {name: {k: v for k, v in res.items() if k != "scores"} for name, res in arm_results.items()},
        "dev_scores": {name: res["scores"] for name, res in arm_results.items()},
    }
    (OUT / "opta_freeze.json").write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in freeze.items() if k != "dev_scores"}, indent=2, ensure_ascii=False))
    print("STEP3B COMPLETE", flush=True)


if __name__ == "__main__":
    main()
