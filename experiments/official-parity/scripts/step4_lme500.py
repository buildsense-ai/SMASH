#!/usr/bin/env python3
"""Step 4 (~$14-15 OpenAI): Full 500-Q LongMemEval-S single-pass run — frozen E2 (16 kB) vs frozen Opt A' (16 kB).

Arms: e2 (mode='e2') and opta (mode='opta' with the pre-registered frozen config).
Readers:
  1. catsco/deepseek-flash (reasoning_effort=low) — primary reader ($0 OpenAI).
  2. openai/gpt-4o-2024-08-06 (temperature=0, max_tokens=512) — official parity reader.
Judge: official evaluate_qa.py prompts, openai/gpt-4o-2024-08-06 (temperature=0, max_tokens=10),
       for all 500 × 2 arms × 2 readers = 2,000 graded answers.

STRICT: this script must only run AFTER experiments/official-parity/preregistration.json is committed
(enforced via --confirm-committed flag + git check).

Output: runs/official-parity/lme_official_500_report.json with unseen/seen/full breakdowns,
primary endpoint exact McNemar (deepseek reader), SSA guardrail, and measured OpenAI USD.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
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
PREREG = ROOT / "experiments" / "official-parity" / "preregistration.json"

DS_READER = "catsco/deepseek-flash"
GPT_READER = "openai/gpt-4o-2024-08-06"
GPT_PINNED = "gpt-4o-2024-08-06"
JUDGE = "openai/gpt-4o-2024-08-06"


def check_prereg_committed():
    if not PREREG.exists():
        raise SystemExit("HARD FAIL: experiments/official-parity/preregistration.json does not exist")
    r = subprocess.run(["git", "log", "--oneline", "-1", "--", str(PREREG.relative_to(ROOT))],
                       capture_output=True, text=True, cwd=ROOT)
    if not r.stdout.strip():
        raise SystemExit("HARD FAIL: preregistration.json is not committed — commit it before any unseen LME call")
    # verify no uncommitted changes to preregistration
    r2 = subprocess.run(["git", "status", "--porcelain", "--", str(PREREG.relative_to(ROOT))],
                        capture_output=True, text=True, cwd=ROOT)
    if r2.stdout.strip():
        raise SystemExit("HARD FAIL: preregistration.json has uncommitted modifications")
    # verify packer hash matches
    prereg = json.loads(PREREG.read_text())
    want = prereg["frozen_opta_config"]["packer_sha256"]
    got = pl.sha256_file(OUT / "opta_packer.py")
    if want != got:
        raise SystemExit(f"HARD FAIL: opta_packer.py hash mismatch (prereg {want[:12]} vs current {got[:12]})")
    return prereg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-committed", action="store_true", help="required: confirms preregistration is committed")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if not args.confirm_committed:
        raise SystemExit("pass --confirm-committed after committing preregistration.json")
    prereg = check_prereg_committed()
    fc = prereg["frozen_opta_config"]
    print(f"prereg verified: opta trunc={fc['trunc_bytes']} hit_cap={fc['hit_cap']} sha={fc['packer_sha256'][:12]}", flush=True)

    dataset = json.loads(lme.DATA.read_text())
    by_id = {x["question_id"]: x for x in dataset}
    qids = [x["question_id"] for x in dataset]
    z = np.load(QVEC_PATH)
    qvec_map = {qid: z["vecs"][i] for i, qid in enumerate(list(z["ids"]))}

    ARMS = {
        "e2": {"mode": "e2", "trunc_bytes": 1, "hit_cap": 0},
        "opta": {"mode": "opta", "trunc_bytes": fc["trunc_bytes"], "hit_cap": fc["hit_cap"]},
    }
    READERS = {
        "ds": {"model": DS_READER, "pinned": "deepseek-flash", "max_tokens": 1024, "effort": "low"},
        "gpt4o": {"model": GPT_READER, "pinned": GPT_PINNED, "max_tokens": 512, "effort": None},
    }

    # prepare units/bm25 per question (offline; heavy but CPU-bound) — cached in memory
    print("preparing units & bm25 (offline)...", flush=True)
    prep = {}
    for qid in qids:
        case = by_id[qid]
        units = lme.build_units(case)
        p = EMB_DIR / f"{qid}.npz"
        if not p.exists():
            raise SystemExit(f"HARD FAIL: missing unit embeddings for {qid}")
        vecs = np.load(p)["vecs"]
        assert len(vecs) == len(units), f"emb mismatch {qid}"
        bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])
        prep[qid] = (units, vecs, bm25, lme.parse_session_date(case["question_date"]))
    print("prep done", flush=True)

    def context_for(qid: str, arm: str) -> str:
        units, vecs, bm25, qdate = prep[qid]
        case = by_id[qid]
        cfg = ARMS[arm]
        ctx, used, _ = packer.select_and_pack(
            case["question"], qvec_map[qid], qdate, units, vecs, bm25, fc["budget_bytes"],
            mode=cfg["mode"], trunc_bytes=cfg["trunc_bytes"], hit_cap=cfg["hit_cap"],
        )
        if len(ctx.encode("utf-8")) > fc["budget_bytes"]:
            lines = ctx.split("\n")
            while len("\n".join(lines).encode("utf-8")) > fc["budget_bytes"] and lines:
                lines.pop()
            ctx = "\n".join(lines)
        return ctx

    lock = threading.Lock()

    # ---------- generation ----------
    for arm in ("e2", "opta"):
        for rkey, rcfg in READERS.items():
            tag = f"{arm}_{rkey}"
            pred_path = OUT / f"preds_lme500_{tag}.jsonl"
            preds = {r["question_id"]: r for r in pl.load_jsonl(pred_path)}
            pending = [q for q in qids if q not in preds]
            print(f"[{tag}] {len(preds)} cached, {len(pending)} pending", flush=True)
            if not pending:
                continue

            def gen_one(qid, tag=tag, rcfg=rcfg, pred_path=pred_path):
                case = by_id[qid]
                units, vecs, bm25, qdate = prep[qid]
                ctx = context_for(qid, tag.split("_")[0])
                user_msg = (
                    f"Conversation history excerpts (chronological):\n{ctx}\n\n"
                    f"---\nCurrent date: {qdate.strftime('%Y-%m-%d %H:%M')}\n"
                    f"Question: {case['question']}\nAnswer:"
                )
                if rcfg["pinned"] == GPT_PINNED:
                    pl.raise_if_cap()
                ans, usage, meta = pl.chat(
                    pl.BASE_URL, rcfg["model"],
                    [{"role": "system", "content": lme.ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
                    temperature=0, max_tokens=rcfg["max_tokens"],
                    reasoning_effort=rcfg["effort"], timeout=150,
                    pinned_suffix=rcfg["pinned"], script="step4", stage=f"gen_{tag}", key=qid,
                )
                return {
                    "question_id": qid, "question_type": case["question_type"], "answer": ans,
                    "ctx_bytes": len(ctx.encode("utf-8")), "model": meta["model"],
                    "system_fingerprint": meta["system_fingerprint"], "usage": usage,
                }

            done = 0
            errs = 0
            t0 = time.monotonic()
            with pred_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(gen_one, q): q for q in pending}
                for f in as_completed(futs):
                    qid = futs[f]
                    try:
                        rec = f.result()
                        with lock:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done += 1
                            if done % 50 == 0 or done == len(pending):
                                print(f"  [{tag}] {done}/{len(pending)} ({time.monotonic()-t0:.0f}s) spend=${pl.ledger_total_usd():.2f}", flush=True)
                    except SystemExit:
                        raise
                    except Exception as exc:
                        with lock:
                            errs += 1
                            print(f"  [{tag} ERR {errs}] {qid}: {exc}", flush=True)
            if errs:
                print(f"  [{tag}] WARNING {errs} errors — rerun to fill", flush=True)

    # ---------- verify completeness ----------
    for arm in ("e2", "opta"):
        for rkey in READERS:
            tag = f"{arm}_{rkey}"
            preds = {r["question_id"]: r for r in pl.load_jsonl(OUT / f"preds_lme500_{tag}.jsonl")}
            missing = [q for q in qids if q not in preds]
            if missing:
                raise SystemExit(f"HARD FAIL: {tag} incomplete ({len(missing)} missing). Rerun the script.")

    # ---------- judging ----------
    for arm in ("e2", "opta"):
        for rkey in READERS:
            tag = f"{arm}_{rkey}"
            preds = {r["question_id"]: r for r in pl.load_jsonl(OUT / f"preds_lme500_{tag}.jsonl")}
            grade_path = OUT / f"grades_lme500_{tag}.jsonl"
            grades = {r["question_id"]: r for r in pl.load_jsonl(grade_path)}
            todo = [q for q in qids if q not in grades]
            print(f"[judge {tag}] {len(grades)} cached, {len(todo)} pending", flush=True)
            if not todo:
                continue

            def judge_one(qid, tag=tag, preds=preds):
                case = by_id[qid]
                pred = preds[qid]["answer"]
                is_abs = "_abs" in qid
                prompt = lme.get_anscheck_prompt(case["question_type"], case["question"], str(case["answer"]), pred, abstention=is_abs)
                pl.raise_if_cap()
                raw, usage, meta = pl.chat(
                    pl.BASE_URL, JUDGE, [{"role": "user", "content": prompt}],
                    temperature=0, max_tokens=10, timeout=90,
                    pinned_suffix=GPT_PINNED, script="step4", stage=f"judge_{tag}", key=qid,
                )
                low = raw.strip().lower()
                score = 1 if low.startswith("yes") else 0
                return {"question_id": qid, "question_type": case["question_type"], "is_abs": is_abs,
                        "raw": raw[:100], "score": score, "model": meta["model"]}

            done = 0
            errs = 0
            with grade_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(judge_one, q): q for q in todo}
                for f in as_completed(futs):
                    qid = futs[f]
                    try:
                        rec = f.result()
                        with lock:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            done += 1
                            if done % 100 == 0 or done == len(todo):
                                print(f"  [judge {tag}] {done}/{len(todo)} spend=${pl.ledger_total_usd():.2f}", flush=True)
                    except SystemExit:
                        raise
                    except Exception as exc:
                        with lock:
                            errs += 1
                            print(f"  [judge {tag} ERR {errs}] {qid}: {exc}", flush=True)
            if errs:
                print(f"  [judge {tag}] WARNING {errs} errors — rerun", flush=True)

    # ---------- report ----------
    unseen = set(prereg["unseen_ids"])
    seen = set(prereg["seen_ids"])
    all_g: dict[str, dict[str, dict]] = {}
    for arm in ("e2", "opta"):
        for rkey in READERS:
            tag = f"{arm}_{rkey}"
            all_g[tag] = {r["question_id"]: r for r in pl.load_jsonl(OUT / f"grades_lme500_{tag}.jsonl")}
    # completeness
    for tag, gm in all_g.items():
        missing = [q for q in qids if q not in gm]
        if missing:
            raise SystemExit(f"HARD FAIL: grades incomplete for {tag} ({len(missing)} missing). Rerun.")

    def summarize(gm, ids):
        rows = [(q, gm[q]) for q in ids if q in gm]
        n = len(rows)
        k = sum(r["score"] for _, r in rows)
        groups = collections.defaultdict(list)
        for q, r in rows:
            key = "abstention" if r["is_abs"] else r["question_type"]
            groups[key].append(r)
        by_group = {}
        for name in ("knowledge-update", "temporal-reasoning", "multi-session", "single-session-user",
                     "single-session-assistant", "single-session-preference", "abstention"):
            sub = groups.get(name, [])
            if sub:
                kc = sum(r["score"] for r in sub)
                by_group[name] = {"n": len(sub), "correct": kc, "accuracy": round(kc / len(sub), 4),
                                  "wilson95": pl.wilson_ci(kc, len(sub))}
        answ = [r for _, r in rows if not r["is_abs"]]
        ka = sum(r["score"] for r in answ)
        return {
            "n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0,
            "wilson95": pl.wilson_ci(k, n),
            "answerable": {"n": len(answ), "correct": ka, "accuracy": round(ka / len(answ), 4) if answ else 0.0},
            "by_group": by_group,
        }

    def scores_map(gm, ids):
        return {q: gm[q]["score"] for q in ids if q in gm}

    unseen_sorted = sorted(unseen)
    seen_sorted = sorted(seen)

    # primary endpoint: unseen MS+TR McNemar on deepseek reader
    ms_tr_unseen = [q for q in unseen_sorted
                    if not q.endswith("_abs") and "_abs" not in q
                    and by_id[q]["question_type"] in ("multi-session", "temporal-reasoning")]
    e2s = scores_map(all_g["e2_ds"], ms_tr_unseen)
    as_ = scores_map(all_g["opta_ds"], ms_tr_unseen)
    primary = pl.paired_mcnemar(as_, e2s)  # first=opta, second=e2
    # guardrail: unseen SSA net loss
    ssa_unseen = [q for q in unseen_sorted if "_abs" not in q and by_id[q]["question_type"] == "single-session-assistant"]
    se2 = scores_map(all_g["e2_ds"], ssa_unseen)
    sa = scores_map(all_g["opta_ds"], ssa_unseen)
    keys = sorted(set(se2) & set(sa))
    lose = sum(1 for k in keys if se2[k] == 1 and sa[k] == 0)
    gain = sum(1 for k in keys if se2[k] == 0 and sa[k] == 1)
    guardrail = {
        "n": len(keys), "opta_loss_only": lose, "opta_gain_only": gain,
        "net_loss": lose - gain, "pass": (lose - gain) <= 2,
        "criterion": "net_loss = (E2 correct & OptA wrong) - (OptA correct & E2 wrong) <= 2",
    }

    report = {
        "experiment": "Step 4: Full 500-Q LongMemEval-S — frozen E2 vs frozen Opt A' (16 kB), pre-registered blind test",
        "preregistration_sha256": pl.sha256_file(PREREG),
        "opta_config": fc,
        "readers": {"ds": DS_READER + " reasoning_effort=low", "gpt4o": GPT_READER + " temperature=0 max_tokens=512"},
        "judge": JUDGE + " temperature=0 max_tokens=10 official evaluate_qa prompts",
        "primary_endpoint": {
            "name": "unseen MS+TR paired exact McNemar (OptA' vs E2), deepseek reader",
            "n_questions": len(ms_tr_unseen),
            "result": primary,
        },
        "guardrail_unseen_ssa": guardrail,
        "populations": {
            "unseen": {tag: summarize(gm, unseen_sorted) for tag, gm in all_g.items()},
            "seen": {tag: summarize(gm, seen_sorted) for tag, gm in all_g.items()},
            "full500": {tag: summarize(gm, qids) for tag, gm in all_g.items()},
        },
        "paired_mcnemar_all": {
            "unseen_ds": pl.paired_mcnemar(scores_map(all_g["opta_ds"], unseen_sorted), scores_map(all_g["e2_ds"], unseen_sorted)),
            "unseen_gpt4o": pl.paired_mcnemar(scores_map(all_g["opta_gpt4o"], unseen_sorted), scores_map(all_g["e2_gpt4o"], unseen_sorted)),
            "full500_ds": pl.paired_mcnemar(scores_map(all_g["opta_ds"], qids), scores_map(all_g["e2_ds"], qids)),
            "full500_gpt4o": pl.paired_mcnemar(scores_map(all_g["opta_gpt4o"], qids), scores_map(all_g["e2_gpt4o"], qids)),
        },
        "measured_openai_spend_usd_cumulative": round(pl.ledger_total_usd(), 2),
    }
    (OUT / "lme_official_500_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["primary_endpoint"], indent=2))
    print(json.dumps(report["guardrail_unseen_ssa"], indent=2))
    for pop in ("unseen", "seen", "full500"):
        print(pop, {tag: report["populations"][pop][tag]["accuracy"] for tag in all_g})
    print("STEP4 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
