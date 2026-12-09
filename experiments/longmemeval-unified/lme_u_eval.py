#!/usr/bin/env python3
"""Evaluation & Reporting Driver for Zero-Embedding $0-Write SMASH on LongMemEval-S.

Subcommands:
  stage1  -- Run Arms 0, 1, 2 (catsco/deepseek-flash + openai/gpt-4o-2024-08-06 judge) on seen-254 and check guardrails.
  freeze  -- Verify Stage 1 guardrails pass and write experiments/longmemeval-unified/freeze.json.
  stage2  -- Verify freeze.json hashes, run Arms 0, 1, 2 on unseen-246 (completing full 500/500).
  glm     -- Run cross-family zai/glm-5.3-flash (flat_m0_fts5_16k vs smash_pull_watchdog) on unseen-246 or heldout100.
  report  -- Compute stats, paired McNemar, bootstrap CIs, recall, silence rate, and ledger reconciliation.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lme_u_core as C  # noqa: E402

FREEZE_PATH = HERE / "freeze.json"
REPORT_PATH = HERE / "reports" / "lme_s_unified_summary.json"
CODE_FILES = ("lme_u_core.py", "lme_u_eval.py", "test_lme_unified.py")

ARMS = ("flat_m0_fts5_16k", "smash_pull", "smash_pull_watchdog")

_FILE_LOCK = threading.Lock()


def _load_jsonl(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["question_id"]] = r
    return out


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _FILE_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def _pred_path(tag: str) -> Path:
    return C.RUN_DIR / f"preds_{tag}.jsonl"


def _grade_path(tag: str) -> Path:
    return C.RUN_DIR / f"grades_{tag}.jsonl"


def _cache_key(prefix: str, qid: str, extra: str) -> Path:
    h = C.sha256_hex(f"{prefix}|{qid}|{extra}")[:20]
    return C.CACHE_DIR / prefix / f"{qid}_{h}.json"


def _make_reader_caller(model: str, prefix: str, qid: str, ledger: C.Ledger):
    def _single(msgs: list[dict], validator) -> dict:
        body = C.reader_body(model, msgs, max_tokens=4096, json_object=True)
        cp = _cache_key(prefix, qid, C.sha256_hex(json.dumps(body, sort_keys=True)))
        return C.llm_call_cached(cp, body, ledger=ledger, validator=validator)

    return _single


def _make_pull_caller(model: str, prefix: str, qid: str, ledger: C.Ledger):
    def _step_call(step: int, msgs: list[dict], validator) -> dict:
        body = C.reader_body(model, msgs, max_tokens=4096, json_object=True)
        cp = _cache_key(f"{prefix}_s{step}", qid, C.sha256_hex(json.dumps(body, sort_keys=True)))
        return C.llm_call_cached(cp, body, ledger=ledger, validator=validator)

    return _step_call


def judge_answer(
    qid: str,
    case: dict,
    hypothesis: str,
    tag: str,
    ledger: C.Ledger,
) -> dict:
    qtype = case["question_type"]
    is_abs = "_abs" in qid
    prompt = C.get_anscheck_prompt(qtype, case["question"], case["answer"], hypothesis, abstention=is_abs)
    body = {
        "model": C.MODEL_JUDGE,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 10,
    }
    cp = _cache_key(f"judge_{tag}", qid, C.sha256_hex(prompt))
    rec = C.llm_call_cached(
        cp,
        body,
        ledger=ledger,
        pinned_suffix="gpt-4o-2024-08-06",
        tries=6,
    )
    raw = (rec.get("content") or "").strip()
    label = 1 if "yes" in raw.lower() else 0
    return {
        "question_id": qid,
        "group": C.group_of(qid, {qid: case}),
        "question_type": qtype,
        "is_abs": is_abs,
        "raw": raw,
        "score": label,
        "model": rec.get("model"),
    }


def _gold_session_recall(case: dict, store: C.LmeM0Store, turn_indices: list[int]) -> float:
    gold = set(case.get("answer_session_ids") or [])
    if not gold:
        return 1.0
    inspected = {
        store.turns[ti]["session_id"]
        for ti in turn_indices
        if 0 <= ti < len(store.turns)
    }
    return len(gold & inspected) / len(gold)


def run_arm_on_qids(
    arm: str,
    model: str,
    tag: str,
    qids: list[str],
    ds: dict[str, dict],
    ledger: C.Ledger,
    *,
    workers: int = 16,
    judge_workers: int = 8,
    reuse_from_tag: str | None = None,
) -> tuple[dict[str, dict], dict[str, dict]]:
    ledger.phase = f"gen_{tag}"
    ppath = _pred_path(tag)
    gpath = _grade_path(tag)
    preds = _load_jsonl(ppath)
    pending = [q for q in qids if q not in preds]

    base_preds = _load_jsonl(_pred_path(reuse_from_tag)) if reuse_from_tag else {}

    print(f"[{tag}] predictions: {len(preds)} cached, {len(pending)} pending (model={model})", flush=True)
    if pending:
        def _run_one(qid: str) -> dict:
            case = ds[qid]
            with C.LmeM0Store(case) as store:
                if arm == "flat_m0_fts5_16k":
                    ans, tele = C.run_flat_arm(store, model, _make_reader_caller(model, tag, qid, ledger))
                elif arm == "smash_pull":
                    ans, tele = C.run_smash_pull(store, model, _make_pull_caller(model, tag, qid, ledger))
                elif arm == "smash_pull_watchdog":
                    if qid in base_preds:
                        bp = base_preds[qid]
                        arm1_ans = bp["hypothesis"]
                        arm1_tele = bp["tele"]
                    else:
                        arm1_ans, arm1_tele = C.run_smash_pull(
                            store, model, _make_pull_caller(model, f"{tag}_base", qid, ledger)
                        )
                    ans, tele = C.run_watchdog_arm(
                        store,
                        model,
                        arm1_ans,
                        arm1_tele,
                        _make_reader_caller(model, f"{tag}_wd", qid, ledger),
                        _make_pull_caller(model, f"{tag}_repull", qid, ledger),
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")
                gold_rec = _gold_session_recall(case, store, tele.get("delivered_turns") or [])
                frame_rec = _gold_session_recall(
                    case,
                    store,
                    list(set(tele.get("delivered_turns") or []) | set(tele.get("frame_turns") or [])),
                )
            row = {
                "question_id": qid,
                "group": C.group_of(qid, ds),
                "arm": arm,
                "model": model,
                "hypothesis": ans,
                "gold_session_recall_read": round(gold_rec, 4),
                "gold_session_recall_any": round(frame_rec, 4),
                "tele": tele,
            }
            _append_jsonl(ppath, row)
            return row

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one, q): q for q in pending}
            done = 0
            for fut in as_completed(futs):
                row = fut.result()
                preds[row["question_id"]] = row
                done += 1
                if done % 25 == 0 or done == len(pending):
                    rec = ledger.reconcile()
                    print(f"[{tag}] gen {done}/{len(pending)} | settled=${rec['settled_usd']:.4f}", flush=True)

    # Judge phase
    ledger.phase = f"judge_{tag}"
    grades = _load_jsonl(gpath)
    base_grades = _load_jsonl(_grade_path(reuse_from_tag)) if reuse_from_tag else {}

    # Zero-cost exact reuse ONLY when hypothesis is bit-for-bit identical to already-graded base arm
    if reuse_from_tag and base_preds and base_grades:
        for q in qids:
            if q not in grades and q in preds and q in base_preds and q in base_grades:
                if preds[q]["hypothesis"] == base_preds[q]["hypothesis"]:
                    g_row = {
                        **base_grades[q],
                        "reused_identical_hypothesis_from": reuse_from_tag,
                    }
                    _append_jsonl(gpath, g_row)
                    grades[q] = g_row

    j_pending = [q for q in qids if q not in grades]
    print(f"[{tag}] judge: {len(grades)} cached, {len(j_pending)} pending (judge={C.MODEL_JUDGE})", flush=True)
    if j_pending:
        def _judge_one(qid: str) -> dict:
            g = judge_answer(qid, ds[qid], preds[qid]["hypothesis"], tag, ledger)
            _append_jsonl(gpath, g)
            return g

        with ThreadPoolExecutor(max_workers=judge_workers) as ex:
            futs = {ex.submit(_judge_one, q): q for q in j_pending}
            done = 0
            for fut in as_completed(futs):
                g = fut.result()
                grades[g["question_id"]] = g
                done += 1
                if done % 25 == 0 or done == len(j_pending):
                    rec = ledger.reconcile()
                    print(f"[{tag}] judge {done}/{len(j_pending)} | settled=${rec['settled_usd']:.4f}", flush=True)

    return preds, grades


def summarize_split(
    qids: list[str],
    grades: dict[str, dict],
    preds: dict[str, dict] | None = None,
    ds: dict[str, dict] | None = None,
) -> dict:
    scores = [int(grades[q]["score"]) for q in qids if q in grades]
    n = len(scores)
    k = sum(scores)
    by_g: dict[str, dict] = {}
    for g in C.GROUPS:
        gq = [q for q in qids if C.group_of(q, ds) == g and q in grades]
        if not gq:
            continue
        gs = [int(grades[q]["score"]) for q in gq]
        gk, gn = sum(gs), len(gs)
        by_g[g] = {
            "correct": gk,
            "n": gn,
            "accuracy": round(gk / gn, 4),
            "wilson95": C.wilson_ci(gk, gn),
            "bootstrap95": C.bootstrap_ci(gs),
        }
    out = {
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": C.wilson_ci(k, n),
        "bootstrap95": C.bootstrap_ci(scores),
        "by_group": by_g,
    }
    if preds is not None:
        r_read = [float(preds[q]["gold_session_recall_read"]) for q in qids if q in preds]
        r_any = [float(preds[q]["gold_session_recall_any"]) for q in qids if q in preds]
        out["gold_session_recall_read"] = round(sum(r_read) / len(r_read), 4) if r_read else 0.0
        out["gold_session_recall_any"] = round(sum(r_any) / len(r_any), 4) if r_any else 0.0
        wd_statuses = collections.Counter(
            (preds[q].get("tele") or {}).get("watchdog_status")
            for q in qids
            if q in preds and (preds[q].get("tele") or {}).get("watchdog_status") is not None
        )
        if wd_statuses:
            tot_wd = sum(wd_statuses.values())
            silent = wd_statuses.get("SILENT", 0) + wd_statuses.get("SILENT_GUARDED", 0)
            out["watchdog_stats"] = {
                "counts": dict(wd_statuses),
                "silence_rate": round(silent / tot_wd, 4),
                "trigger_rate": round(1.0 - silent / tot_wd, 4),
            }
    return out


def check_stage1_guardrails(
    seen_ids: list[str],
    ds: dict[str, dict],
    g_pull: dict[str, dict],
    g_wd: dict[str, dict],
) -> dict:
    abs_ids = [q for q in seen_ids if C.group_of(q, ds) == "abstention"]
    ssa_ids = [q for q in seen_ids if C.group_of(q, ds) == "single-session-assistant"]
    abs_wd_k = sum(int(g_wd[q]["score"]) for q in abs_ids)
    abs_pull_k = sum(int(g_pull[q]["score"]) for q in abs_ids)
    ssa_pull_k = sum(int(g_pull[q]["score"]) for q in ssa_ids)
    ssa_wd_k = sum(int(g_wd[q]["score"]) for q in ssa_ids)
    false_abs_reg = sum(
        1 for q in seen_ids
        if q not in abs_ids and int(g_pull[q]["score"]) == 1 and int(g_wd[q]["score"]) == 0
    )
    ok = (
        abs_wd_k >= 26
        and ssa_pull_k >= 15
        and ssa_wd_k >= 15
        and false_abs_reg == 0
    )
    return {
        "abstention_wd": f"{abs_wd_k}/{len(abs_ids)}",
        "abstention_pull": f"{abs_pull_k}/{len(abs_ids)}",
        "abstention_ge_26_of_30": abs_wd_k >= 26,
        "seen_ssa_pull": f"{ssa_pull_k}/{len(ssa_ids)}",
        "seen_ssa_wd": f"{ssa_wd_k}/{len(ssa_ids)}",
        "seen_ssa_ge_15_of_16": ssa_pull_k >= 15 and ssa_wd_k >= 15,
        "watchdog_regressions_vs_pull_answerable": false_abs_reg,
        "pass": ok,
    }


def code_hashes() -> dict[str, str]:
    return {fn: C.sha256_hex((HERE / fn).read_bytes()) for fn in CODE_FILES}


def cmd_stage1(args: argparse.Namespace) -> None:
    ds = C.load_dataset()
    seen_ids, _ = C.load_splits()
    C.LEDGER.dry = False
    p_flat, g_flat = run_arm_on_qids(
        "flat_m0_fts5_16k", C.MODEL_DS, "flat_m0_fts5_16k_ds", seen_ids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers,
    )
    p_pull, g_pull = run_arm_on_qids(
        "smash_pull", C.MODEL_DS, "smash_pull_ds", seen_ids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers,
    )
    p_wd, g_wd = run_arm_on_qids(
        "smash_pull_watchdog", C.MODEL_DS, "smash_pull_watchdog_ds", seen_ids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers, reuse_from_tag="smash_pull_ds",
    )
    guard = check_stage1_guardrails(seen_ids, ds, g_pull, g_wd)
    s_flat = summarize_split(seen_ids, g_flat, p_flat, ds)
    s_pull = summarize_split(seen_ids, g_pull, p_pull, ds)
    s_wd = summarize_split(seen_ids, g_wd, p_wd, ds)
    print("\n=== STAGE 1 (seen-254) SUMMARY ===")
    print("flat_m0_fts5_16k:", json.dumps(s_flat, indent=2))
    print("smash_pull:", json.dumps(s_pull, indent=2))
    print("smash_pull_watchdog:", json.dumps(s_wd, indent=2))
    print("Guardrails:", json.dumps(guard, indent=2))
    print("Ledger:", json.dumps(C.LEDGER.reconcile(), indent=2))
    if not guard["pass"]:
        raise SystemExit("STAGE 1 GUARDRAILS FAILED — inspect seen-254 before freezing!")


def cmd_freeze(args: argparse.Namespace) -> None:
    ds = C.load_dataset()
    seen_ids, _ = C.load_splits()
    g_flat = _load_jsonl(_grade_path("flat_m0_fts5_16k_ds"))
    g_pull = _load_jsonl(_grade_path("smash_pull_ds"))
    g_wd = _load_jsonl(_grade_path("smash_pull_watchdog_ds"))
    p_flat = _load_jsonl(_pred_path("flat_m0_fts5_16k_ds"))
    p_pull = _load_jsonl(_pred_path("smash_pull_ds"))
    p_wd = _load_jsonl(_pred_path("smash_pull_watchdog_ds"))
    for q in seen_ids:
        assert q in g_flat and q in g_pull and q in g_wd, f"Missing seen-254 grade for {q}"
    guard = check_stage1_guardrails(seen_ids, ds, g_pull, g_wd)
    if not guard["pass"]:
        raise SystemExit(f"Refusing to freeze: Stage 1 guardrails failed: {guard}")
    freeze = {
        "schema": "lme-unified-freeze-v1",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "go_main_sha256_verified": C.go_main_ok(),
        "code_sha256": code_hashes(),
        "code_cap_usd": C.CODE_CAP,
        "seen254_guardrails": guard,
        "seen254_metrics": {
            "flat_m0_fts5_16k_ds": summarize_split(seen_ids, g_flat, p_flat, ds),
            "smash_pull_ds": summarize_split(seen_ids, g_pull, p_pull, ds),
            "smash_pull_watchdog_ds": summarize_split(seen_ids, g_wd, p_wd, ds),
        },
        "ledger_at_freeze": C.LEDGER.reconcile(),
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote freeze lock to {FREEZE_PATH}")


def _verify_freeze() -> dict:
    if not FREEZE_PATH.exists():
        raise SystemExit("HARD FAIL: freeze.json does not exist. Run stage1 + freeze first!")
    fr = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    cur = code_hashes()
    for fn, want in fr["code_sha256"].items():
        if cur.get(fn) != want:
            raise SystemExit(f"HARD FAIL: {fn} modified after freeze ({cur.get(fn)} != {want})")
    return fr


def cmd_stage2(args: argparse.Namespace) -> None:
    _verify_freeze()
    ds = C.load_dataset()
    seen_ids, unseen_ids = C.load_splits()
    all_ids = sorted(seen_ids + unseen_ids)
    C.LEDGER.dry = False
    p_flat, g_flat = run_arm_on_qids(
        "flat_m0_fts5_16k", C.MODEL_DS, "flat_m0_fts5_16k_ds", unseen_ids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers,
    )
    p_pull, g_pull = run_arm_on_qids(
        "smash_pull", C.MODEL_DS, "smash_pull_ds", unseen_ids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers,
    )
    p_wd, g_wd = run_arm_on_qids(
        "smash_pull_watchdog", C.MODEL_DS, "smash_pull_watchdog_ds", unseen_ids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers, reuse_from_tag="smash_pull_ds",
    )
    # Full-500 reload
    g_flat_all = _load_jsonl(_grade_path("flat_m0_fts5_16k_ds"))
    g_pull_all = _load_jsonl(_grade_path("smash_pull_ds"))
    g_wd_all = _load_jsonl(_grade_path("smash_pull_watchdog_ds"))
    ssa_all = [q for q in all_ids if C.group_of(q, ds) == "single-session-assistant"]
    abs_all = [q for q in all_ids if C.group_of(q, ds) == "abstention"]
    print("\n=== STAGE 2 (unseen-246) & FULL-500 CHECK ===")
    print("unseen flat:", summarize_split(unseen_ids, g_flat_all, None, ds)["accuracy"])
    print("unseen pull:", summarize_split(unseen_ids, g_pull_all, None, ds)["accuracy"])
    print("unseen wd  :", summarize_split(unseen_ids, g_wd_all, None, ds)["accuracy"])
    print("full500 abs:", f"{sum(g_wd_all[q]['score'] for q in abs_all)}/{len(abs_all)}")
    print("full500 ssa pull:", f"{sum(g_pull_all[q]['score'] for q in ssa_all)}/{len(ssa_all)}")
    print("full500 ssa wd  :", f"{sum(g_wd_all[q]['score'] for q in ssa_all)}/{len(ssa_all)}")
    print("Ledger:", json.dumps(C.LEDGER.reconcile(), indent=2))


def cmd_glm(args: argparse.Namespace) -> None:
    _verify_freeze()
    ds = C.load_dataset()
    _, unseen_ids = C.load_splits()
    if args.slice == "heldout100":
        ho = json.loads(C.HELDOUT_SUBSET_PATH.read_text(encoding="utf-8"))
        qids = sorted(q["question_id"] for q in ho["questions"])
        suf = "ho100"
    else:
        qids = unseen_ids
        suf = "unseen246"
    C.LEDGER.dry = False
    p_flat, g_flat = run_arm_on_qids(
        "flat_m0_fts5_16k", C.MODEL_GLM, f"flat_m0_fts5_16k_glm_{suf}", qids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers,
    )
    p_wd, g_wd = run_arm_on_qids(
        "smash_pull_watchdog", C.MODEL_GLM, f"smash_pull_watchdog_glm_{suf}", qids, ds, C.LEDGER,
        workers=args.workers, judge_workers=args.judge_workers,
    )
    print(f"\n=== GLM CROSS-FAMILY ({suf}, n={len(qids)}) ===")
    print("glm flat:", json.dumps(summarize_split(qids, g_flat, p_flat, ds), indent=2))
    print("glm wd  :", json.dumps(summarize_split(qids, g_wd, p_wd, ds), indent=2))
    print("Ledger:", json.dumps(C.LEDGER.reconcile(), indent=2))


def _load_ext_scores(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["question_id"]] = int(r["score"])
    return out


def cmd_report(args: argparse.Namespace) -> None:
    ds = C.load_dataset()
    seen_ids, unseen_ids = C.load_splits()
    all_ids = sorted(seen_ids + unseen_ids)

    p_flat = _load_jsonl(_pred_path("flat_m0_fts5_16k_ds"))
    p_pull = _load_jsonl(_pred_path("smash_pull_ds"))
    p_wd = _load_jsonl(_pred_path("smash_pull_watchdog_ds"))
    g_flat = _load_jsonl(_grade_path("flat_m0_fts5_16k_ds"))
    g_pull = _load_jsonl(_grade_path("smash_pull_ds"))
    g_wd = _load_jsonl(_grade_path("smash_pull_watchdog_ds"))

    s_flat = {q: int(g_flat[q]["score"]) for q in all_ids if q in g_flat}
    s_pull = {q: int(g_pull[q]["score"]) for q in all_ids if q in g_pull}
    s_wd = {q: int(g_wd[q]["score"]) for q in all_ids if q in g_wd}

    ext_e2_ds = _load_ext_scores(C.ROOT / "runs" / "official-parity" / "grades_lme500_e2_ds.jsonl")
    ext_e2_4o = _load_ext_scores(C.ROOT / "runs" / "official-parity" / "grades_lme500_e2_gpt4o.jsonl")
    ext_opta_v2 = _load_ext_scores(C.ROOT / "runs" / "sota-push" / "grades_lme_optav2r.jsonl")

    splits_map = {"seen254": seen_ids, "unseen246": unseen_ids, "full500": all_ids}
    arms_data = {
        "flat_m0_fts5_16k": (p_flat, g_flat, s_flat),
        "smash_pull": (p_pull, g_pull, s_pull),
        "smash_pull_watchdog": (p_wd, g_wd, s_wd),
    }

    pop_summary: dict[str, dict] = {}
    mcnemar_summary: dict[str, dict] = {}
    for sp_name, sp_ids in splits_map.items():
        pop_summary[sp_name] = {
            arm_name: summarize_split(sp_ids, g_map, p_map, ds)
            for arm_name, (p_map, g_map, _) in arms_data.items()
        }
        sp_set = set(sp_ids)
        sf = {q: v for q, v in s_flat.items() if q in sp_set}
        sp = {q: v for q, v in s_pull.items() if q in sp_set}
        sw = {q: v for q, v in s_wd.items() if q in sp_set}
        mcnemar_summary[sp_name] = {
            "smash_pull_vs_flat_m0_fts5_16k": C.paired_mcnemar(sp, sf),
            "smash_pull_watchdog_vs_flat_m0_fts5_16k": C.paired_mcnemar(sw, sf),
            "smash_pull_watchdog_vs_smash_pull": C.paired_mcnemar(sw, sp),
            "smash_pull_watchdog_vs_e2_dense_ds_844": C.paired_mcnemar(sw, {q: v for q, v in ext_e2_ds.items() if q in sp_set}),
            "smash_pull_watchdog_vs_e2_dense_gpt4o_744": C.paired_mcnemar(sw, {q: v for q, v in ext_e2_4o.items() if q in sp_set}),
            "smash_pull_watchdog_vs_tier1_sota_optav2_836": C.paired_mcnemar(sw, {q: v for q, v in ext_opta_v2.items() if q in sp_set}),
            "smash_pull_vs_e2_dense_ds_844": C.paired_mcnemar(sp, {q: v for q, v in ext_e2_ds.items() if q in sp_set}),
            "smash_pull_vs_e2_dense_gpt4o_744": C.paired_mcnemar(sp, {q: v for q, v in ext_e2_4o.items() if q in sp_set}),
            "smash_pull_vs_tier1_sota_optav2_836": C.paired_mcnemar(sp, {q: v for q, v in ext_opta_v2.items() if q in sp_set}),
        }

    # Check optional GLM cross-family runs
    glm_summary: dict = {}
    for suf in ("unseen246", "ho100"):
        gf_path = _grade_path(f"flat_m0_fts5_16k_glm_{suf}")
        gw_path = _grade_path(f"smash_pull_watchdog_glm_{suf}")
        if gf_path.exists() and gw_path.exists():
            gf = _load_jsonl(gf_path)
            gw = _load_jsonl(gw_path)
            pf = _load_jsonl(_pred_path(f"flat_m0_fts5_16k_glm_{suf}"))
            pw = _load_jsonl(_pred_path(f"smash_pull_watchdog_glm_{suf}"))
            q_sub = sorted(set(gf) & set(gw))
            glm_summary[suf] = {
                "n": len(q_sub),
                "flat_m0_fts5_16k_glm": summarize_split(q_sub, gf, pf, ds),
                "smash_pull_watchdog_glm": summarize_split(q_sub, gw, pw, ds),
                "mcnemar_wd_vs_flat": C.paired_mcnemar(
                    {q: int(gw[q]["score"]) for q in q_sub},
                    {q: int(gf[q]["score"]) for q in q_sub},
                ),
            }

    abs_all = [q for q in all_ids if C.group_of(q, ds) == "abstention"]
    ssa_all = [q for q in all_ids if C.group_of(q, ds) == "single-session-assistant"]
    guardrails = {
        "seen254": check_stage1_guardrails(seen_ids, ds, g_pull, g_wd),
        "full500": {
            "abstention_wd": f"{sum(s_wd[q] for q in abs_all)}/{len(abs_all)}",
            "abstention_ge_26_of_30": sum(s_wd[q] for q in abs_all) >= 26,
            "ssa_pull": f"{sum(s_pull[q] for q in ssa_all)}/{len(ssa_all)}",
            "ssa_wd": f"{sum(s_wd[q] for q in ssa_all)}/{len(ssa_all)}",
            "ssa_ge_54_of_56": sum(s_pull[q] for q in ssa_all) >= 54 and sum(s_wd[q] for q in ssa_all) >= 54,
        },
    }

    report = {
        "experiment": "LongMemEval-S 100% Unified Zero-Embedding $0-Write SMASH",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "go_main_sha256_verified": C.go_main_ok(),
        "code_sha256": code_hashes(),
        "judge": f"{C.MODEL_JUDGE} (official evaluate_qa.py prompts, temperature=0, max_tokens=10)",
        "primary_reader": C.MODEL_DS,
        "guardrails": guardrails,
        "populations": pop_summary,
        "paired_mcnemar": mcnemar_summary,
        "glm_cross_family": glm_summary,
        "ledger_reconciliation": C.LEDGER.reconcile(),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary report to {REPORT_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stage1", "freeze", "stage2", "glm", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--workers", type=int, default=16)
        sp.add_argument("--judge-workers", type=int, default=8)
        if name == "glm":
            sp.add_argument("--slice", choices=("unseen246", "heldout100"), default="unseen246")
    args = ap.parse_args()
    {"stage1": cmd_stage1, "freeze": cmd_freeze, "stage2": cmd_stage2, "glm": cmd_glm, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
