"""Stage 1 24-Task Stratified Pilot Runner & Paired Evaluator for AppWorld Unified Zero-Branch SMASH.

STRICT SCOPE: Runs ONLY the 24 stratified TC-dev pilot tasks (code stop $0.65, hard cap $0.75).
Does NOT run Stage 2a (TC-dev 138) or Stage 2b (TC-hold 279).

Usage:
  runs/bench-recon/appworld-check/.venv/bin/python -I experiments/appworld-unified/run_aw_u.py run --workers 4
  runs/bench-recon/appworld-check/.venv/bin/python -I experiments/appworld-unified/run_aw_u.py eval
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aw_u_core as C  # noqa: E402

C.setup(dry=True)

EXP_NAME = "awu_pilot24"
FREEZE_PATH = C.RESULTS_U / "r56_freeze.json"
RUN_LOG_PATH = C.RESULTS_U / f"{EXP_NAME}.jsonl"
EVAL_PATH = C.RESULTS_U / f"{EXP_NAME}.eval.json"
ANALYSIS_PATH = C.RESULTS_U / "r56_pilot_analysis.json"

M0SUP_RESULTS = C.ROOT / "runs" / "appworld-m0sup" / "results"
M0SUP_OUTPUTS = C.ROOT / "runs" / "appworld-m0sup" / "aw_root" / "experiments" / "outputs"

_WORKER_ARM = None
_WORKER_OPENED_FORBIDDEN: list[str] = []


def _gt_block_hook(event: str, args) -> None:
    if event == "open" and args and isinstance(args[0], (str, Path)):
        p = str(args[0])
        if p.endswith(".eval.json") or "/ground_truth/" in p or "\\ground_truth\\" in p:
            _WORKER_OPENED_FORBIDDEN.append(p)
            raise RuntimeError(f"Zero-GT invariant violated: attempted open of {p}")


def check_freeze() -> dict:
    import test_aw_u

    assert FREEZE_PATH.exists(), f"Stage 0 freeze manifest missing: {FREEZE_PATH}. Run test_aw_u.py first."
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    want = freeze.get("code_sha256") or {}
    now = test_aw_u.code_hashes(include_runner=True)
    drift = {k: (v, now.get(k)) for k, v in want.items() if now.get(k) != v}
    assert not drift, f"Code changed after Stage 0 freeze: {sorted(drift)}"
    assert C.go_main_sha() == C.GO_MAIN_SHA, "catslog-graph/main.go SHA-256 mismatch!"
    return freeze


def _worker_init() -> None:
    global _WORKER_ARM
    sys.addaudithook(_gt_block_hook)
    sys.path.insert(0, str(HERE))
    import aw_u_core as core
    core.setup(dry=False)
    from appworld.environment import AppWorld
    AppWorld.init_defaults.load_ground_truth = False
    import aw_u_arm as arm_mod
    import aw_u_store as store_mod
    store = store_mod.build_store(include_tc_hold=True)
    _WORKER_ARM = arm_mod.UnifiedSmashAppWorldArm(store)


def _worker_run_one(tid: str) -> dict:
    import agent
    import aw_u_core as core

    s, o = core.committed()
    if s + o + core.RESERVE > core.CODE_STOP:
        return {"task_id": tid, "arm": _WORKER_ARM.name, "status": "budget_skip"}
    _WORKER_ARM.reset_task()
    t0 = time.monotonic()
    res = agent.run_task(tid, EXP_NAME, _WORKER_ARM.name, _WORKER_ARM, core.RUN_U)
    res["wall_monotonic_s"] = round(time.monotonic() - t0, 2)
    res["gt_opens_blocked"] = len(_WORKER_OPENED_FORBIDDEN)
    ml = _WORKER_ARM.task_log()
    res["pull_total"] = ml["pull_total"]
    res["pull_calls"] = ml["pull_calls"]
    res["stale_secret_reuse"] = ml["stale_secret_reuse"]
    res["mask_placeholder_reuse"] = ml["mask_placeholder_reuse"]
    return res


def cmd_run(args: argparse.Namespace) -> None:
    check_freeze()
    C.set_dry_mode(False)
    C.RESULTS_U.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(ln) for ln in RUN_LOG_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()] if RUN_LOG_PATH.exists() else []
    done = {r["task_id"] for r in rows if r.get("status") == "ok"}
    tids = list(C.PILOT_TASKS[: args.limit] if args.limit > 0 else C.PILOT_TASKS)
    todo = [t for t in tids if t not in done]

    print(
        f"[{EXP_NAME}] Stage 1 Pilot: {len(tids)} tasks ({len(done)} done, {len(todo)} todo) | "
        f"settled=${C.spent():.4f} (stop=${C.CODE_STOP:.2f}, cap=${C.HARD_CAP:.2f})",
        flush=True,
    )

    for attempt in range(3):
        if not todo:
            break
        retry: list[str] = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
            futs = {ex.submit(_worker_run_one, tid): tid for tid in todo}
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    out = fut.result()
                except Exception as exc:  # noqa: BLE001
                    out = {"task_id": tid, "arm": "smash_unified", "status": "crash", "error": repr(exc)[:500]}
                out.update(exp=EXP_NAME, attempt=attempt)
                with RUN_LOG_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                s_now = C.spent()
                print(
                    json.dumps(
                        {
                            "task_id": out.get("task_id"),
                            "status": out.get("status"),
                            "completed": out.get("completed"),
                            "n_steps": out.get("n_steps"),
                            "pulls": out.get("pull_total"),
                            "cost_usd": out.get("cost_usd"),
                            "settled_usd": round(s_now, 4),
                        }
                    ),
                    flush=True,
                )
                if out.get("status") == "crash" or (
                    out.get("status") == "error" and "gateway failed" in (out.get("error") or "")
                ):
                    retry.append(tid)
        todo = retry

    rec = C.reconcile_ledgers()
    print(f"[{EXP_NAME}] RUN COMPLETE | reconciliation={json.dumps(rec)}", flush=True)


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _sgc(succ_map: dict[str, bool]) -> float:
    by_sc: dict[str, list[bool]] = collections.defaultdict(list)
    for tid, ok in succ_map.items():
        by_sc[tid.split("_")[0]].append(ok)
    full = [all(v) for v in by_sc.values() if len(v) == 3]
    return round(100.0 * sum(full) / len(full), 2) if full else 0.0


def _load_baseline_stats(exp: str, tids: list[str]) -> dict:
    ev = json.loads((M0SUP_RESULTS / f"{exp}.eval.json").read_text(encoding="utf-8"))["individual"]
    succ = {t: bool(ev[t]["success"]) for t in tids if t in ev}
    steps_map = {}
    four_map = {}
    four_app_map = {}
    for t in tids:
        d = M0SUP_OUTPUTS / exp / "tasks" / t / "m0"
        tr = json.loads((d / "trajectory.json").read_text(encoding="utf-8"))
        steps_map[t] = tr["n_steps"]
        calls = [json.loads(ln) for ln in (d / "api_calls_full.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        four_map[t] = any(400 <= int(c.get("status") or 0) < 500 for c in calls)
        four_app_map[t] = any(400 <= int(c.get("status") or 0) < 500 and c.get("app") != "api_docs" for c in calls)
    return {
        "succ": succ,
        "steps": steps_map,
        "four": four_map,
        "four_app": four_app_map,
    }


def cmd_eval(_args: argparse.Namespace) -> None:
    from appworld.evaluator import evaluate_tasks

    tids = list(C.PILOT_TASKS)
    have = [t for t in tids if (C.OUTPUTS_U / EXP_NAME / "tasks" / t / "m0" / "trajectory.json").exists()]
    assert len(have) == len(tids), f"Missing trajectories: {sorted(set(tids) - set(have))}"

    eval_res = evaluate_tasks(task_ids=have, experiment_name=EXP_NAME)
    EVAL_PATH.write_text(json.dumps(eval_res, indent=2, default=str), encoding="utf-8")

    indiv = eval_res["individual"]
    det21 = _load_baseline_stats("m0sup_diary_rep1", tids)
    detm = _load_baseline_stats("m0sup_supp_rep1", tids)

    fail_set = {f"{sc}_{i}" for sc in C.FAIL_ENRICHED_SCENARIOS for i in (1, 2, 3)}
    ctrl_set = {f"{sc}_{i}" for sc in C.CONTROL_SCENARIOS for i in (1, 2, 3)}

    per_task = []
    pull_totals = collections.Counter()
    tot_prompt = 0
    tot_cached = 0
    tot_completion = 0
    tot_cost = 0.0
    tot_stale = 0
    tot_mask_copy = 0

    for tid in tids:
        d = C.OUTPUTS_U / EXP_NAME / "tasks" / tid / "m0"
        tr = json.loads((d / "trajectory.json").read_text(encoding="utf-8"))
        calls = [json.loads(ln) for ln in (d / "api_calls_full.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        has_4xx = any(400 <= int(c.get("status") or 0) < 500 for c in calls)
        has_4xx_app = any(400 <= int(c.get("status") or 0) < 500 and c.get("app") != "api_docs" for c in calls)

        ml = tr.get("memory_log") or {}
        pcalls = ml.get("pull_calls") or {}
        for k, v in pcalls.items():
            pull_totals[k] += int(v)
        ptot = sum(int(v) for v in pcalls.values())

        # Token & cache accounting from steps
        p_toks = sum((st.get("usage") or {}).get("prompt_tokens", 0) for st in tr["steps"])
        c_toks = sum(
            int(((st.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or (st.get("usage") or {}).get("prompt_cache_hit_tokens") or 0)
            for st in tr["steps"]
        )
        o_toks = sum((st.get("usage") or {}).get("completion_tokens", 0) for st in tr["steps"])
        cost_t = sum(float(st.get("cost_usd", 0.0)) for st in tr["steps"])
        tot_prompt += p_toks
        tot_cached += c_toks
        tot_completion += o_toks
        tot_cost += cost_t
        tot_stale += int(ml.get("stale_secret_reuse", 0))
        tot_mask_copy += int(ml.get("mask_placeholder_reuse", 0))

        u_ok = bool(indiv[tid]["success"])
        d_ok = bool(det21["succ"][tid])
        m_ok = bool(detm["succ"][tid])
        delta = "WIN" if (u_ok and not d_ok) else ("LOSS" if (d_ok and not u_ok) else "TIE")

        per_task.append(
            {
                "task_id": tid,
                "slice": "fail_enriched" if tid in fail_set else "control",
                "unified_pass": u_ok,
                "det21_pass": d_ok,
                "r33_detm_pass": m_ok,
                "delta_vs_det21": delta,
                "n_steps": tr["n_steps"],
                "det21_steps": det21["steps"][tid],
                "has_4xx": has_4xx,
                "has_4xx_app": has_4xx_app,
                "pull_total": ptot,
                "pull_calls": pcalls,
                "pull_history": ml.get("pull_history") or [],
                "begin_bytes": ml.get("begin_bytes", 0),
                "step_note_bytes_max": ml.get("step_note_bytes_max", 0),
                "write_prep_pointers": ml.get("write_prep_pointers", 0),
                "stale_secret_reuse": int(ml.get("stale_secret_reuse", 0)),
                "mask_placeholder_reuse": int(ml.get("mask_placeholder_reuse", 0)),
                "prompt_tokens": p_toks,
                "cached_tokens": c_toks,
                "prefix_cache_pct": round(100.0 * c_toks / max(1, p_toks), 2),
                "cost_usd": round(cost_t, 6),
            }
        )

    def _slice_summary(sub_tids: list[str]) -> dict:
        sub = [r for r in per_task if r["task_id"] in set(sub_tids)]
        u_map = {r["task_id"]: r["unified_pass"] for r in sub}
        d_map = {r["task_id"]: r["det21_pass"] for r in sub}
        m_map = {r["task_id"]: r["r33_detm_pass"] for r in sub}
        wins = [r["task_id"] for r in sub if r["delta_vs_det21"] == "WIN"]
        losses = [r["task_id"] for r in sub if r["delta_vs_det21"] == "LOSS"]
        ties = [r["task_id"] for r in sub if r["delta_vs_det21"] == "TIE"]
        return {
            "n": len(sub),
            "unified_pass": sum(u_map.values()),
            "unified_tgc": round(100.0 * sum(u_map.values()) / len(sub), 2),
            "unified_sgc": _sgc(u_map),
            "det21_pass": sum(d_map.values()),
            "det21_tgc": round(100.0 * sum(d_map.values()) / len(sub), 2),
            "det21_sgc": _sgc(d_map),
            "r33_detm_pass": sum(m_map.values()),
            "r33_detm_tgc": round(100.0 * sum(m_map.values()) / len(sub), 2),
            "r33_detm_sgc": _sgc(m_map),
            "wins": wins,
            "losses": losses,
            "ties_count": len(ties),
            "net_vs_det21": len(wins) - len(losses),
            "mcnemar_p": round(_exact_mcnemar_p(len(wins), len(losses)), 4),
        }

    overall = _slice_summary(tids)
    fail_s = _slice_summary([t for t in tids if t in fail_set])
    ctrl_s = _slice_summary([t for t in tids if t in ctrl_set])

    n_pulled = sum(1 for r in per_task if r["pull_total"] > 0)
    pull_rate = round(100.0 * n_pulled / len(per_task), 2)
    prefix_cache_pct = round(100.0 * tot_cached / max(1, tot_prompt), 2)
    ctrl_regs = len(ctrl_s["losses"])
    net_all = overall["net_vs_det21"]

    # Rescue vs pull correlation
    wins_with_pull = sum(1 for r in per_task if r["delta_vs_det21"] == "WIN" and r["pull_total"] > 0)
    wins_without_pull = sum(1 for r in per_task if r["delta_vs_det21"] == "WIN" and r["pull_total"] == 0)
    pulled_pass = sum(1 for r in per_task if r["pull_total"] > 0 and r["unified_pass"])
    unpulled_pass = sum(1 for r in per_task if r["pull_total"] == 0 and r["unified_pass"])

    # Strict GO / KILL / MIDDLE verdict per R55b §4.2 / R56 brief
    go_checks = {
        "net_ge_plus3": net_all >= 3,
        "ctrl_regressions_le_1": ctrl_regs <= 1,
        "pull_rate_ge_25pct": pull_rate >= 25.0,
        "zero_secret_leaks": (tot_stale == 0 and tot_mask_copy == 0),
        "prefix_cache_ge_88pct": prefix_cache_pct >= 88.0,
    }
    kill_triggers = {
        "net_le_0": net_all <= 0,
        "ctrl_regressions_ge_3": ctrl_regs >= 3,
        "pull_rate_lt_10pct": pull_rate < 10.0,
    }
    if all(go_checks.values()):
        verdict = "GO"
    elif any(kill_triggers.values()):
        verdict = "KILL"
    else:
        verdict = "MIDDLE"

    analysis = {
        "experiment": EXP_NAME,
        "verdict": verdict,
        "go_checks": go_checks,
        "kill_triggers": kill_triggers,
        "slices": {
            "fail_enriched_12": fail_s,
            "control_12": ctrl_s,
            "overall_24": overall,
        },
        "pull_telemetry": {
            "tasks_pulled": n_pulled,
            "total_tasks": len(per_task),
            "pull_rate_pct": pull_rate,
            "per_tool_calls": dict(pull_totals),
            "total_pull_calls": sum(pull_totals.values()),
            "wins_with_pull": wins_with_pull,
            "wins_without_pull": wins_without_pull,
            "pulled_tasks_passed": f"{pulled_pass}/{n_pulled}",
            "unpulled_tasks_passed": f"{unpulled_pass}/{len(per_task) - n_pulled}",
        },
        "operational_telemetry": {
            "prefix_cache_pct": prefix_cache_pct,
            "prompt_tokens": tot_prompt,
            "cached_tokens": tot_cached,
            "completion_tokens": tot_completion,
            "mean_steps_unified": round(statistics.mean(r["n_steps"] for r in per_task), 2),
            "mean_steps_det21": round(statistics.mean(r["det21_steps"] for r in per_task), 2),
            "share_4xx_unified": round(100.0 * sum(r["has_4xx"] for r in per_task) / len(per_task), 2),
            "share_4xx_app_unified": round(100.0 * sum(r["has_4xx_app"] for r in per_task) / len(per_task), 2),
            "share_4xx_det21": round(100.0 * sum(det21["four"][t] for t in tids) / len(tids), 2),
            "share_4xx_app_det21": round(100.0 * sum(det21["four_app"][t] for t in tids) / len(tids), 2),
            "max_step_note_bytes": max(r["step_note_bytes_max"] for r in per_task),
            "stale_secret_reuse": tot_stale,
            "mask_placeholder_reuse": tot_mask_copy,
            "sum_task_cost_usd": round(tot_cost, 6),
        },
        "ledger_reconciliation": C.reconcile_ledgers(),
        "go_main_sha256": C.go_main_sha(),
        "go_main_sha_ok": C.go_main_sha() == C.GO_MAIN_SHA,
        "per_task": per_task,
    }
    ANALYSIS_PATH.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in analysis.items() if k != "per_task"}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--limit", type=int, default=0)
    sub.add_parser("eval")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
