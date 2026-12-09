#!/usr/bin/env python3
"""Evaluation & reporting runner for Unified Zero-Embedding $0-Write SMASH on LoCoMo.

Supports:
- Stage 1 (dev5 calibration), Freeze (freeze.json), Stage 2 (holdout5 -> all10),
  cross-model zai/glm-5.3-flash slice, and full statistical report generation.
- Safe by default: dry=True unless --live is explicitly specified.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pathlib
import random
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import locomo_u_core as U  # noqa: E402

FREEZE_PATH = HERE / "freeze.json"
REPORT_PATH = HERE / "reports" / "locomo_unified_summary.json"
OFFICIAL_PARITY_GRADES = U.ROOT / "runs" / "official-parity" / "judge_grades_locomo.jsonl"

DEFAULT_MODEL = "catsco/deepseek-flash"
GLM_MODEL = "zai/glm-5.3-flash"
ARMS = ("flat_m0_fts5_8k", "smash_pull", "smash_pull_watchdog")


def model_tag(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def load_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pred_path(arm: str, model: str) -> pathlib.Path:
    return U.RUNS_DIR / f"preds_{arm}_{model_tag(model)}.jsonl"


def watchdog_path(model: str) -> pathlib.Path:
    return U.RUNS_DIR / f"watchdog_{model_tag(model)}.jsonl"


def grade_path(arm: str, model: str) -> pathlib.Path:
    return U.RUNS_DIR / f"grades_{arm}_{model_tag(model)}.jsonl"


def _reasoning_kwargs(model: str) -> dict:
    if model == "catsco/deepseek-flash":
        return {"reasoning_effort": "low", "max_tokens": 1024}
    if model == "zai/glm-5.3-flash":
        return {"max_tokens": 1536}
    return {"max_tokens": 1024}


def run_arm_flat(
    convs: dict[str, dict],
    items: list[dict],
    model: str,
    ledger: U.SpendLedger,
    workers: int = 16,
) -> dict[str, dict]:
    arm = "flat_m0_fts5_8k"
    out_path = pred_path(arm, model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds = {r["task"]: r for r in load_jsonl(out_path)}
    pending = [it for it in items if it["task"] not in preds]
    if not pending:
        return preds

    by_conv: dict[str, list[dict]] = collections.defaultdict(list)
    for it in pending:
        by_conv[it["sample_id"]].append(it)

    lock = threading.Lock()
    rkw = _reasoning_kwargs(model)
    max_toks = max(512, rkw["max_tokens"]) if model != "zai/glm-5.3-flash" else rkw["max_tokens"]

    for sid in sorted(by_conv):
        c_items = by_conv[sid]
        with U.LocomoRuntime(convs[sid]) as rt:
            def _do(it: dict) -> dict:
                ctx = rt.flat_context_8k(it["question"], budget_bytes=U.FLAT_BUDGET_BYTES)
                user_msg = f"Conversation excerpts:\n{ctx}\n\nQuestion: {it['question']}\nAnswer concisely:"
                rec = ledger.chat(
                    model,
                    [{"role": "system", "content": U.FLAT_ANSWER_SYSTEM}, {"role": "user", "content": user_msg}],
                    temperature=0.0,
                    max_tokens=max_toks,
                    reasoning_effort=rkw.get("reasoning_effort"),
                    arm=arm,
                    stage="answer",
                    key=it["task"],
                )
                ans = rec["content"]
                u = rec["usage"]
                return {
                    "task": it["task"],
                    "sample_id": sid,
                    "category": it["category"],
                    "arm": arm,
                    "model": model,
                    "answer": ans,
                    "abstained": U.is_cat5_abstention(ans),
                    "ctx_bytes": U.nb(ctx),
                    "prompt_tokens": int(u.get("prompt_tokens") or 0),
                    "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                    "completion_tokens": int(u.get("completion_tokens") or 0),
                }

            with out_path.open("a", encoding="utf-8") as fout:
                # Warmup 1st item sequentially for system-prompt KV prefix cache
                first, rest = c_items[0], c_items[1:]
                res0 = _do(first)
                with lock:
                    preds[res0["task"]] = res0
                    fout.write(json.dumps(res0, ensure_ascii=False) + "\n")
                    fout.flush()
                if rest:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(_do, it) for it in rest]
                        for f in as_completed(futs):
                            res = f.result()
                            with lock:
                                preds[res["task"]] = res
                                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                                fout.flush()
        print(f"[{arm}] {sid} done ({len(c_items)} items); spend=${ledger.total_usd():.4f}", flush=True)
    return preds


def run_watchdog_batch(
    convs: dict[str, dict],
    items: list[dict],
    model: str,
    ledger: U.SpendLedger,
    workers: int = 16,
) -> dict[str, dict]:
    out_path = watchdog_path(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wd_map = {r["task"]: r for r in load_jsonl(out_path)}
    pending = [it for it in items if it["task"] not in wd_map]
    if not pending:
        return wd_map

    by_conv: dict[str, list[dict]] = collections.defaultdict(list)
    for it in pending:
        by_conv[it["sample_id"]].append(it)

    lock = threading.Lock()
    rkw = _reasoning_kwargs(model)
    max_toks = 300 if model == "catsco/deepseek-flash" else rkw["max_tokens"]

    for sid in sorted(by_conv):
        c_items = by_conv[sid]
        with U.LocomoRuntime(convs[sid]) as rt:
            def _do(it: dict) -> dict:
                def _call(msgs: list[dict]) -> dict:
                    return ledger.chat(
                        model,
                        msgs,
                        temperature=0.0,
                        max_tokens=max_toks,
                        reasoning_effort=rkw.get("reasoning_effort"),
                        arm="watchdog",
                        stage="watchdog",
                        key=it["task"],
                    )

                card, meta = U.run_watchdog(rt, it["question"], _call)
                return {
                    "task": it["task"],
                    "sample_id": sid,
                    "category": it["category"],
                    "model": model,
                    "card": card,
                    "meta": meta,
                }

            with out_path.open("a", encoding="utf-8") as fout:
                first, rest = c_items[0], c_items[1:]
                r0 = _do(first)
                with lock:
                    wd_map[r0["task"]] = r0
                    fout.write(json.dumps(r0, ensure_ascii=False) + "\n")
                    fout.flush()
                if rest:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(_do, it) for it in rest]
                        for f in as_completed(futs):
                            r = f.result()
                            with lock:
                                wd_map[r["task"]] = r
                                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                                fout.flush()
        fired_c = sum(1 for it in c_items if wd_map[it["task"]]["meta"].get("fired"))
        print(f"[watchdog] {sid} done ({len(c_items)} items, fired={fired_c}); spend=${ledger.total_usd():.4f}", flush=True)
    return wd_map


def run_arm_pull(
    arm: str,
    convs: dict[str, dict],
    items: list[dict],
    model: str,
    ledger: U.SpendLedger,
    wd_map: dict[str, dict] | None = None,
    workers: int = 16,
) -> dict[str, dict]:
    assert arm in ("smash_pull", "smash_pull_watchdog")
    out_path = pred_path(arm, model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds = {r["task"]: r for r in load_jsonl(out_path)}
    pending = [it for it in items if it["task"] not in preds]
    if not pending:
        return preds

    sp_preds = {}
    if arm == "smash_pull_watchdog":
        sp_preds = {r["task"]: r for r in load_jsonl(pred_path("smash_pull", model))}
        reused_rows: list[dict] = []
        still_pending: list[dict] = []
        for it in pending:
            t = it["task"]
            wd_rec = (wd_map.get(t) if wd_map is not None else None) or {}
            wd_card = wd_rec.get("card")
            if wd_card is None and t in sp_preds:
                base = dict(sp_preds[t])
                base["arm"] = arm
                base["watchdog_fired"] = False
                base["reused_from_smash_pull"] = True
                reused_rows.append(base)
                preds[t] = base
            else:
                still_pending.append(it)
        if reused_rows:
            with out_path.open("a", encoding="utf-8") as fout:
                for r in reused_rows:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
            print(f"[{arm}] reused {len(reused_rows)} silent items directly from smash_pull ($0)", flush=True)
        pending = still_pending
        if not pending:
            return preds

    by_conv: dict[str, list[dict]] = collections.defaultdict(list)
    for it in pending:
        by_conv[it["sample_id"]].append(it)

    lock = threading.Lock()
    rkw = _reasoning_kwargs(model)

    for sid in sorted(by_conv):
        c_items = by_conv[sid]
        with U.LocomoRuntime(convs[sid]) as rt:
            def _do(it: dict) -> dict:
                wd_card = None
                wd_fired = False
                if arm == "smash_pull_watchdog" and wd_map is not None:
                    wd_rec = wd_map.get(it["task"]) or {}
                    wd_card = wd_rec.get("card")
                    wd_fired = bool(wd_card)

                def _call(step: int, msgs: list[dict]) -> dict:
                    return ledger.chat(
                        model,
                        msgs,
                        temperature=0.0,
                        max_tokens=rkw["max_tokens"],
                        reasoning_effort=rkw.get("reasoning_effort"),
                        arm=arm,
                        stage=f"step{step}",
                        key=it["task"],
                    )

                ans, tele = U.answer_smash_pull(rt, it["question"], _call, watchdog_card=wd_card)
                return {
                    "task": it["task"],
                    "sample_id": sid,
                    "category": it["category"],
                    "arm": arm,
                    "model": model,
                    "answer": ans,
                    "abstained": U.is_cat5_abstention(ans),
                    "watchdog_fired": wd_fired,
                    "tele": tele,
                }

            with out_path.open("a", encoding="utf-8") as fout:
                # Warmup 1st item sequentially so L2 Macro-Spine KV prefix caches (~95%)
                first, rest = c_items[0], c_items[1:]
                r0 = _do(first)
                with lock:
                    preds[r0["task"]] = r0
                    fout.write(json.dumps(r0, ensure_ascii=False) + "\n")
                    fout.flush()
                if rest:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(_do, it) for it in rest]
                        for f in as_completed(futs):
                            r = f.result()
                            with lock:
                                preds[r["task"]] = r
                                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                                fout.flush()
        print(f"[{arm}] {sid} done ({len(c_items)} items); spend=${ledger.total_usd():.4f}", flush=True)
    return preds


def judge_arm(
    arm: str,
    model: str,
    items: list[dict],
    preds: dict[str, dict],
    ledger: U.SpendLedger,
    workers: int = 16,
) -> dict[str, dict]:
    """Grade Cat 1-4 via official openai/gpt-4o-mini-2024-07-18 Mem0 J-protocol and Cat 5 via abstention."""
    out_path = grade_path(arm, model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grades = {r["task"]: r for r in load_jsonl(out_path)}

    sp_preds = {r["task"]: r for r in load_jsonl(pred_path("smash_pull", model))} if arm == "smash_pull_watchdog" else {}
    sp_grades = {r["task"]: r for r in load_jsonl(grade_path("smash_pull", model))} if arm == "smash_pull_watchdog" else {}

    todo_c14: list[dict] = []
    new_reuse_c5: list[dict] = []
    for it in items:
        t = it["task"]
        if t in grades:
            continue
        if t not in preds:
            continue
        ans = (preds[t].get("answer") or "").strip()
        if it["category"] == 5:
            abst = U.is_cat5_abstention(ans)
            new_reuse_c5.append({
                "task": t,
                "sample_id": it["sample_id"],
                "category": 5,
                "arm": arm,
                "model": model,
                "label": "CORRECT" if abst else "WRONG",
                "score": 1 if abst else 0,
                "parse_failure": False,
                "judge_model": "cat5_abstention_rule",
            })
        elif (
            arm == "smash_pull_watchdog"
            and t in sp_grades
            and t in sp_preds
            and ans == (sp_preds[t].get("answer") or "").strip()
        ):
            r = dict(sp_grades[t])
            r["arm"] = arm
            r["reused_judge_from_smash_pull"] = True
            new_reuse_c5.append(r)
        else:
            todo_c14.append(it)

    if new_reuse_c5:
        with out_path.open("a", encoding="utf-8") as fout:
            for r in new_reuse_c5:
                grades[r["task"]] = r
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()

    if todo_c14:
        lock = threading.Lock()
        done = 0

        def _judge_one(it: dict) -> dict:
            t = it["task"]
            ans = (preds[t].get("answer") or "").strip()
            if not ans:
                return {
                    "task": t,
                    "sample_id": it["sample_id"],
                    "category": it["category"],
                    "arm": arm,
                    "model": model,
                    "label": "WRONG",
                    "score": 0,
                    "parse_failure": False,
                    "judge_model": U.JUDGE_MODEL,
                    "note": "empty_prediction",
                }
            prompt = U.JUDGE_PROMPT.format(
                question=it["question"],
                gold_answer=it["answer"],
                generated_answer=ans,
            )
            rec = ledger.chat(
                U.JUDGE_MODEL,
                [{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=100,
                pinned_suffix=U.JUDGE_PINNED_SUFFIX,
                arm=arm,
                stage="judge_cat14",
                key=t,
            )
            lbl = U.strict_parse_judge_label(rec["content"])
            pf = lbl is None
            if pf:
                lbl = "WRONG"
            return {
                "task": t,
                "sample_id": it["sample_id"],
                "category": it["category"],
                "arm": arm,
                "model": model,
                "label": lbl,
                "score": 1 if lbl == "CORRECT" else 0,
                "parse_failure": pf,
                "judge_model": rec["model"],
                "judge_raw": rec["content"][:240],
            }

        with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_judge_one, it) for it in todo_c14]
            for f in as_completed(futs):
                res = f.result()
                with lock:
                    grades[res["task"]] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 200 == 0 or done == len(todo_c14):
                        print(f"[judge {arm}] {done}/{len(todo_c14)}; spend=${ledger.total_usd():.4f}", flush=True)
    return grades


def summarize_split(items: list[dict], grades: dict[str, dict]) -> dict:
    c14_items = [it for it in items if it["category"] in (1, 2, 3, 4) and it["task"] in grades]
    c5_items = [it for it in items if it["category"] == 5 and it["task"] in grades]

    def _stats(sub: list[dict]) -> dict:
        n = len(sub)
        k = sum(int(grades[it["task"]]["score"]) for it in sub)
        clust = {it["task"]: (it["sample_id"], int(grades[it["task"]]["score"])) for it in sub}
        return {
            "n": n,
            "correct": k,
            "accuracy": round(k / n, 4) if n else 0.0,
            "wilson95": U.wilson_ci(k, n),
            "cluster_boot95": U.cluster_paired_bootstrap_ci(clust),
        }

    by_cat = {
        f"cat{c}": _stats([it for it in c14_items if it["category"] == c])
        for c in (1, 2, 3, 4)
    }
    pf = sum(1 for it in c14_items if grades[it["task"]].get("parse_failure"))
    return {
        "cat1_4": _stats(c14_items),
        "by_category": by_cat,
        "cat5_abstention": _stats(c5_items),
        "parse_failures_cat14": pf,
    }


def load_official_parity_scores() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = collections.defaultdict(dict)
    if not OFFICIAL_PARITY_GRADES.exists():
        return out
    for r in load_jsonl(OFFICIAL_PARITY_GRADES):
        out[r["system"]][r["task"]] = int(r["score"])
    return out


def stratified_holdout_slice(items: list[dict], n_c14: int = 150, n_c5: int = 50, seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    c14 = [it for it in items if it["category"] in (1, 2, 3, 4)]
    c5 = [it for it in items if it["category"] == 5]
    by_cat: dict[int, list[dict]] = collections.defaultdict(list)
    for it in c14:
        by_cat[it["category"]].append(it)
    picked_c14: list[dict] = []
    # Proportional allocation across Cat 1-4 summing to n_c14
    total_c14 = len(c14)
    allocs = {c: round(n_c14 * len(by_cat[c]) / total_c14) for c in (1, 2, 3, 4)}
    diff = n_c14 - sum(allocs.values())
    allocs[4] += diff
    for c in (1, 2, 3, 4):
        pool = sorted(by_cat[c], key=lambda x: x["task"])
        rng.shuffle(pool)
        picked_c14.extend(pool[: allocs[c]])
    c5_pool = sorted(c5, key=lambda x: x["task"])
    rng.shuffle(c5_pool)
    picked_c5 = c5_pool[:n_c5]
    return sorted(picked_c14 + picked_c5, key=lambda x: (x["sample_id"], x["qa_idx"]))


def write_freeze(ledger: U.SpendLedger) -> dict:
    _, dev_items = U.load_locomo(split="dev5")
    code_files = {
        "locomo_u_core.py": U.sha256_hex((HERE / "locomo_u_core.py").read_bytes()),
        "locomo_u_eval.py": U.sha256_hex((HERE / "locomo_u_eval.py").read_bytes()),
        "test_locomo_unified.py": U.sha256_hex((HERE / "test_locomo_unified.py").read_bytes()),
        "catslog_graph_main.go": U.go_main_sha(),
    }
    dev5_results = {}
    for arm in ARMS:
        gp = grade_path(arm, DEFAULT_MODEL)
        grades = {r["task"]: r for r in load_jsonl(gp)}
        dev5_results[arm] = summarize_split(dev_items, grades)

    wd_rows = [r for r in load_jsonl(watchdog_path(DEFAULT_MODEL)) if r["sample_id"] in U.DEV5_CONVS]
    freeze_obj = {
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": DEFAULT_MODEL,
        "judge_model": U.JUDGE_MODEL,
        "judge_prompt_sha256": U.sha256_hex(U.JUDGE_PROMPT),
        "code_sha256": code_files,
        "dev5_counts": {
            "cat1_4": sum(1 for it in dev_items if it["category"] in (1, 2, 3, 4)),
            "cat5": sum(1 for it in dev_items if it["category"] == 5),
        },
        "dev5_results": dev5_results,
        "dev5_watchdog": {
            "total": len(wd_rows),
            "fired": sum(1 for r in wd_rows if r["meta"].get("fired")),
            "silence_rate": round(1.0 - sum(1 for r in wd_rows if r["meta"].get("fired")) / max(1, len(wd_rows)), 4),
        },
        "spend_usd_at_freeze": round(ledger.total_usd(), 6),
    }
    FREEZE_PATH.write_text(json.dumps(freeze_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote freeze manifest to {FREEZE_PATH}", flush=True)
    return freeze_obj


def build_full_report(ledger: U.SpendLedger) -> dict:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _, dev_items = U.load_locomo(split="dev5")
    _, hold_items = U.load_locomo(split="holdout5")
    _, all_items = U.load_locomo(split="all10")
    all_c14_ids = {it["task"] for it in all_items if it["category"] in (1, 2, 3, 4)}
    all_c5_ids = {it["task"] for it in all_items if it["category"] == 5}

    arms_report: dict = {}
    scores_c14: dict[str, dict[str, dict[str, int]]] = {"dev5": {}, "holdout5": {}, "all10": {}}
    scores_c5: dict[str, dict[str, dict[str, int]]] = {"dev5": {}, "holdout5": {}, "all10": {}}

    for arm in ARMS:
        grades = {r["task"]: r for r in load_jsonl(grade_path(arm, DEFAULT_MODEL))}
        preds = {r["task"]: r for r in load_jsonl(pred_path(arm, DEFAULT_MODEL))}
        arms_report[arm] = {
            "dev5": summarize_split(dev_items, grades),
            "holdout5": summarize_split(hold_items, grades),
            "all10": summarize_split(all_items, grades),
        }
        if arm != "flat_m0_fts5_8k":
            teles = [preds[it["task"]].get("tele") or {} for it in all_items if it["task"] in preds]
            pt = sum(t.get("prompt_tokens", 0) for t in teles)
            ct = sum(t.get("cached_tokens", 0) for t in teles)
            arms_report[arm]["telemetry_all10"] = {
                "mean_tool_calls": round(sum(t.get("tool_calls", 0) for t in teles) / max(1, len(teles)), 3),
                "forced_final_count": sum(1 for t in teles if t.get("forced_final")),
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "kv_cache_hit_rate": round(ct / max(1, pt), 4),
            }
        for sp_name, sp_items in (("dev5", dev_items), ("holdout5", hold_items), ("all10", all_items)):
            scores_c14[sp_name][arm] = {
                it["task"]: int(grades[it["task"]]["score"])
                for it in sp_items
                if it["category"] in (1, 2, 3, 4) and it["task"] in grades
            }
            scores_c5[sp_name][arm] = {
                it["task"]: int(grades[it["task"]]["score"])
                for it in sp_items
                if it["category"] == 5 and it["task"] in grades
            }

    mcnemar_internal = {}
    for sp_name in ("dev5", "holdout5", "all10"):
        mcnemar_internal[sp_name] = {
            "cat1_4": {
                "smash_pull_vs_flat": U.paired_mcnemar(scores_c14[sp_name]["smash_pull"], scores_c14[sp_name]["flat_m0_fts5_8k"]),
                "watchdog_vs_flat": U.paired_mcnemar(scores_c14[sp_name]["smash_pull_watchdog"], scores_c14[sp_name]["flat_m0_fts5_8k"]),
                "watchdog_vs_smash_pull": U.paired_mcnemar(scores_c14[sp_name]["smash_pull_watchdog"], scores_c14[sp_name]["smash_pull"]),
            },
            "cat5": {
                "smash_pull_vs_flat": U.paired_mcnemar(scores_c5[sp_name]["smash_pull"], scores_c5[sp_name]["flat_m0_fts5_8k"]),
                "watchdog_vs_flat": U.paired_mcnemar(scores_c5[sp_name]["smash_pull_watchdog"], scores_c5[sp_name]["flat_m0_fts5_8k"]),
                "watchdog_vs_smash_pull": U.paired_mcnemar(scores_c5[sp_name]["smash_pull_watchdog"], scores_c5[sp_name]["smash_pull"]),
            },
        }

    # Paired McNemar against cached official-parity baselines (Cat 1-4, n=1,540)
    parity_scores = load_official_parity_scores()
    mcnemar_vs_official_parity = {}
    for base_sys in ("flat_rag_8k", "ds_e2_8k", "ds_t1a_16k", "ds_cellD_full_context", "gpt4omini_e2_8k"):
        if base_sys in parity_scores:
            b_sub = {k: v for k, v in parity_scores[base_sys].items() if k in all_c14_ids}
            mcnemar_vs_official_parity[base_sys] = {
                "smash_pull_vs": U.paired_mcnemar(scores_c14["all10"]["smash_pull"], b_sub),
                "watchdog_vs": U.paired_mcnemar(scores_c14["all10"]["smash_pull_watchdog"], b_sub),
            }

    # Watchdog stats
    wd_rows = [r for r in load_jsonl(watchdog_path(DEFAULT_MODEL)) if r["task"] in (all_c14_ids | all_c5_ids)]
    wd_c14 = [r for r in wd_rows if r["category"] in (1, 2, 3, 4)]
    wd_c5 = [r for r in wd_rows if r["category"] == 5]
    wd_stats = {
        "total": len(wd_rows),
        "fired_total": sum(1 for r in wd_rows if r["meta"].get("fired")),
        "silence_rate_all": round(1.0 - sum(1 for r in wd_rows if r["meta"].get("fired")) / max(1, len(wd_rows)), 4),
        "silence_rate_cat1_4": round(1.0 - sum(1 for r in wd_c14 if r["meta"].get("fired")) / max(1, len(wd_c14)), 4),
        "fire_rate_cat5": round(sum(1 for r in wd_c5 if r["meta"].get("fired")) / max(1, len(wd_c5)), 4),
        "fired_cat1_4": sum(1 for r in wd_c14 if r["meta"].get("fired")),
        "fired_cat5": sum(1 for r in wd_c5 if r["meta"].get("fired")),
        "rejected_reasons": dict(
            collections.Counter(r["meta"].get("rejected_reason") for r in wd_rows if r["meta"].get("rejected_reason"))
        ),
        "all_cards_verbatim_and_le_400B": all(
            (r["meta"].get("card_bytes", 0) <= U.WATCHDOG_CARD_MAX_BYTES) for r in wd_rows if r["meta"].get("fired")
        ),
    }

    # Optional GLM-5.3-flash cross-model slice
    glm_report = None
    glm_wd_grades_p = grade_path("smash_pull_watchdog", GLM_MODEL)
    if glm_wd_grades_p.exists():
        glm_items = stratified_holdout_slice(hold_items)
        glm_grades_wd = {r["task"]: r for r in load_jsonl(glm_wd_grades_p)}
        glm_grades_sp = {r["task"]: r for r in load_jsonl(grade_path("smash_pull", GLM_MODEL))}
        glm_wd_rows = load_jsonl(watchdog_path(GLM_MODEL))
        glm_report = {
            "model": GLM_MODEL,
            "slice_n": len(glm_items),
            "smash_pull": summarize_split(glm_items, glm_grades_sp) if glm_grades_sp else None,
            "smash_pull_watchdog": summarize_split(glm_items, glm_grades_wd),
            "watchdog_fired": sum(1 for r in glm_wd_rows if r["meta"].get("fired")),
        }

    # Ledger reconciliation
    ledger_rows = load_jsonl(ledger.path)
    spend_by_model: dict[str, float] = collections.defaultdict(float)
    spend_by_arm: dict[str, float] = collections.defaultdict(float)
    calls_by_model: collections.Counter = collections.Counter()
    for lr in ledger_rows:
        u = float(lr.get("usd") or 0.0)
        spend_by_model[lr["model"]] += u
        spend_by_arm[lr["arm"]] += u
        calls_by_model[lr["model"]] += 1

    summary = {
        "experiment": "LoCoMo Unified Zero-Embedding $0-Write SMASH",
        "zero_embeddings": True,
        "write_time_llm_usd": 0.0,
        "catslog_graph_main_go_sha256": U.go_main_sha(),
        "catslog_graph_main_go_intact": U.go_main_ok(),
        "model": DEFAULT_MODEL,
        "judge_model": U.JUDGE_MODEL,
        "judge_prompt_sha256": U.sha256_hex(U.JUDGE_PROMPT),
        "arms": arms_report,
        "mcnemar_internal": mcnemar_internal,
        "mcnemar_vs_official_parity_cat1_4": mcnemar_vs_official_parity,
        "watchdog_stats": wd_stats,
        "glm_cross_model_holdout_slice": glm_report,
        "ledger_reconciliation": {
            "ledger_path": str(ledger.path.relative_to(U.ROOT)),
            "code_cap_usd": ledger.cap_usd,
            "total_usd": round(sum(spend_by_model.values()), 6),
            "under_cap": sum(spend_by_model.values()) < ledger.cap_usd,
            "total_calls": len(ledger_rows),
            "calls_by_model": dict(calls_by_model),
            "spend_by_model_usd": {k: round(v, 6) for k, v in spend_by_model.items()},
            "spend_by_arm_usd": {k: round(v, 6) for k, v in spend_by_arm.items()},
        },
    }
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote full summary report to {REPORT_PATH}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev5", "holdout5", "all10", "glm_slice"], default="dev5")
    ap.add_argument("--convs", nargs="+", default=None, help="Optional subset of sample_ids to run")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--live", action="store_true", help="Enable live HTTP calls (default is dry=True)")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--freeze-dev5", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    ledger = U.SpendLedger(dry=not args.live)

    if args.freeze_dev5:
        fr = write_freeze(ledger)
        print(json.dumps(fr["dev5_results"], indent=2))
        if not args.report:
            return

    if args.report:
        rep = build_full_report(ledger)
        print(json.dumps(rep["ledger_reconciliation"], indent=2))
        return

    if args.split == "glm_slice":
        convs, hold_items = U.load_locomo(split="holdout5")
        items = stratified_holdout_slice(hold_items)
    else:
        convs, items = U.load_locomo(split=args.split)

    if args.convs:
        keep = set(args.convs)
        convs = {k: v for k, v in convs.items() if k in keep}
        items = [it for it in items if it["sample_id"] in keep]

    print(f"Loaded split={args.split}: {len(convs)} convs, {len(items)} items, dry={ledger.dry}, spend=${ledger.total_usd():.4f}", flush=True)

    wd_map = None
    if "smash_pull_watchdog" in args.arms:
        wd_map = run_watchdog_batch(convs, items, args.model, ledger, workers=args.workers)

    for arm in args.arms:
        if arm == "flat_m0_fts5_8k":
            preds = run_arm_flat(convs, items, args.model, ledger, workers=args.workers)
        elif arm == "smash_pull":
            preds = run_arm_pull(arm, convs, items, args.model, ledger, workers=args.workers)
        elif arm == "smash_pull_watchdog":
            preds = run_arm_pull(arm, convs, items, args.model, ledger, wd_map=wd_map, workers=args.workers)
        else:
            raise ValueError(f"Unknown arm {arm!r}")

        if not args.skip_judge:
            grades = judge_arm(arm, args.model, items, preds, ledger, workers=args.judge_workers)
            summ = summarize_split(items, grades)
            print(f"=== {arm} ({args.split}, {args.model}) ===", flush=True)
            print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
