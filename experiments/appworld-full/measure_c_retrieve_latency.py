#!/usr/bin/env python3
"""Measure C_retrieve synchronous main-loop blocking latency vs. async Branch turnaround ($0 LLM cost).

Extracts from the 114-task scored TC-120 trajectories (fv2_llmclean_tc120, fv2_branch_faithful_tc120,
fv2_branch_hybrid_tc120):
  1. Recorded main-agent LLM step latency (`steps[i].latency_s`), background async Branch LLM run
     wall-clock turnaround (`memory_log.branch.latency_s`), outbox wait time (`items[i].wait_s`),
     and late-delivery rates;
  2. Exact deterministic replay of the main-loop synchronous hooks (`begin`, `after_step` Step 0
     + gate + outbox `drain`, and isolated `branch.drain`) across all 114 scored trajectories per
     arm with background LLM launches disabled (`_maybe_launch` no-op, asserting $0 ledger delta).

Writes `experiments/appworld-full/reports/c_retrieve_latency.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys
import time
import types

HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "c_retrieve_latency.json"


def quantiles(xs: list[float], digits: int = 3) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    s = sorted(float(x) for x in xs)
    n = len(s)

    def pct(q: float) -> float:
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        val = s[lo] if lo == hi else s[lo] * (hi - pos) + s[hi] * (pos - lo)
        return round(val, digits)

    return {
        "n": n,
        "mean": round(sum(s) / n, digits),
        "p50": round(float(statistics.median(s)), digits),
        "median_upper": round(s[n // 2], digits),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": round(s[-1], digits),
    }


def measure_live() -> dict:
    sys.path.insert(0, str(HERE))
    import fv2env  # noqa: E402

    fv2env.setup()
    import arms_fv2  # noqa: E402
    import index as ix  # noqa: E402
    import index_full as ixf  # noqa: E402
    import llm  # noqa: E402

    spent_before = llm.spent()
    summary = json.loads((HERE / "reports" / "feynman_v2_tc120_summary.json").read_text())
    excluded = set()
    for info in summary["excluded_not_ok_by_arm"].values():
        excluded.update(info["tasks"])

    ledger_rows = [
        json.loads(line)
        for line in llm.LEDGER.read_text().splitlines()
        if line.strip()
    ]

    arms_cfg = [
        ("fv2_llmclean_tc120", "llmclean"),
        ("fv2_branch_faithful_tc120", "faithful"),
        ("fv2_branch_hybrid_tc120", "hybrid"),
    ]
    arm_reports = {}

    for exp, mode in arms_cfg:
        rounds_rows = [
            json.loads(line)
            for line in (fv2env.RESULTS / f"{exp}.rounds.jsonl").read_text().splitlines()
            if line.strip()
        ]
        # Keep unique round -> (tasks, graph)
        by_round = {}
        for rr in rounds_rows:
            by_round[rr["round"]] = (rr["tasks"], rr["graph"])

        begin_ms, after_step_ms, drain_only_ms = [], [], []
        # Consecutive ledger completion timestamps per (exp, task_id) give exact inter-step wall cadence
        by_task_ts: dict[str, list[tuple[int, float]]] = {}
        for lr in ledger_rows:
            if (
                lr.get("exp") == exp
                and lr.get("phase") == "agent"
                and lr.get("ts") is not None
                and lr.get("step") is not None
                and lr.get("task_id") not in excluded
            ):
                by_task_ts.setdefault(str(lr["task_id"]), []).append((int(lr["step"]), float(lr["ts"])))
        agent_step_s = []
        for pts in by_task_ts.values():
            pts.sort()
            for idx in range(1, len(pts)):
                if pts[idx][0] == pts[idx - 1][0] + 1 and pts[idx][1] > pts[idx - 1][1]:
                    agent_step_s.append(pts[idx][1] - pts[idx - 1][1])
        task_wall_s, async_branch_s, item_wait_s = [], [], []
        delivered_items = 0
        late_items = 0
        late_runs = 0
        llm_runs = 0
        tasks_scored = 0

        for r in sorted(by_round):
            tids, graph = by_round[r]
            arm = arms_fv2.FV2Arm(mode, "tc120", exp, r, graph)
            if arm.branch is not None:
                # Disable async background LLM threads during main-loop hook timing ($0 replay)
                arm.branch._maybe_launch = lambda: None

            for tid in tids:
                if tid in excluded:
                    continue
                tpath = fv2env.OUTPUTS / exp / "tasks" / tid / "m0" / "trajectory.json"
                if not tpath.exists():
                    continue
                traj = json.loads(tpath.read_text())
                ep = ixf.load_episode(exp, tid)
                if ep is None:
                    continue
                tasks_scored += 1
                if traj.get("wall_s") is not None:
                    task_wall_s.append(float(traj["wall_s"]))

                ml = traj.get("memory_log") or {}
                br = ml.get("branch") or {}
                if br:
                    for ls in br.get("latency_s") or []:
                        if ls is not None:
                            async_branch_s.append(float(ls))
                    for it in br.get("items") or []:
                        if it.get("wait_s") is not None:
                            item_wait_s.append(float(it["wait_s"]))
                    delivered_items += int(br.get("delivered_items") or 0)
                    late_items += int(br.get("late_items") or 0)
                    late_runs += int(br.get("late_runs") or 0)
                    llm_runs += int(br.get("llm_runs") or 0)

                # Replay synchronous main-loop hooks on exact episode calls per step
                d_meta = ix.build_D(ep, None)
                arm.reset_task()
                ctx = {
                    "task_id": tid,
                    "instruction": d_meta["instruction"],
                    "allowed_apps": d_meta.get("apps") or [],
                }
                if arm.branch is not None:
                    # Wrap drain() to record pure outbox-pop latency alongside total after_step latency
                    orig_drain = arm.branch.drain

                    def timed_drain(step_no, budget, _orig=orig_drain):
                        t_d0 = time.perf_counter()
                        res_d = _orig(step_no, budget)
                        drain_only_ms.append((time.perf_counter() - t_d0) * 1000.0)
                        return res_d

                    arm.branch.drain = timed_drain

                t0 = time.perf_counter()
                arm.begin(ctx)
                begin_ms.append((time.perf_counter() - t0) * 1000.0)

                calls_all = ep.get("calls") or []
                by_idx = {c["idx"]: c for c in calls_all}
                rec_stub = types.SimpleNamespace(calls=[])
                for st in traj.get("steps") or []:
                    raw_idxs = st.get("api_call_idx")
                    if isinstance(raw_idxs, list):
                        new_calls = [by_idx[i] for i in raw_idxs if i in by_idx]
                    else:
                        new_calls = []
                    rec_stub.calls.extend(new_calls)
                    t_s0 = time.perf_counter()
                    arm.after_step(int(st["step"]), st.get("code") or "", st.get("output") or "", new_calls, rec_stub)
                    after_step_ms.append((time.perf_counter() - t_s0) * 1000.0)

        total_branch_items = delivered_items + late_items
        late_pct = round(100.0 * late_items / total_branch_items, 2) if total_branch_items else 0.0
        late_run_pct = round(100.0 * late_runs / llm_runs, 2) if llm_runs else None

        arm_reports[exp] = {
            "mode": mode,
            "tasks_scored": tasks_scored,
            "main_loop_sync_ms": {
                "task_begin_hook": quantiles(begin_ms, 3),
                "after_step_total": quantiles(after_step_ms, 3),
                "outbox_drain": quantiles(drain_only_ms, 4),
            },
            "main_agent_llm_step_s": quantiles(agent_step_s, 3),
            "task_wall_s": quantiles(task_wall_s, 2),
            "async_branch_wall_s": quantiles(async_branch_s, 2),
            "outbox_wait_s": quantiles(item_wait_s, 2),
            "async_llm_runs": llm_runs,
            "async_late_runs": late_runs,
            "async_late_run_pct": late_run_pct,
            "async_delivered_items": delivered_items,
            "async_late_items": late_items,
            "async_late_item_pct": late_pct,
        }

    spent_after = llm.spent()
    assert abs(spent_after - spent_before) < 1e-12, f"unexpected LLM spend: {spent_before} -> {spent_after}"
    report = {
        "contract": "smash-c-retrieve-latency/1",
        "benchmark": "AppWorld Test-Challenge TC-120 (114 complete paired tasks across 3 online rounds)",
        "llm_cost_usd_measurement": 0.0,
        "arms": arm_reports,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    rep = measure_live()
    for k, v in rep["arms"].items():
        print(
            f"{k:28s} tasks={v['tasks_scored']} "
            f"begin_p50={v['main_loop_sync_ms']['task_begin_hook']['p50']}ms "
            f"step_sync_p50={v['main_loop_sync_ms']['after_step_total']['p50']}ms "
            f"(p95={v['main_loop_sync_ms']['after_step_total']['p95']}ms) "
            f"drain_p50={v['main_loop_sync_ms']['outbox_drain']['p50']}ms "
            f"agent_step_p50={v['main_agent_llm_step_s']['p50']}s "
            f"branch_async_p50={v['async_branch_wall_s']['p50']}s "
            f"late={v['async_late_item_pct']}%"
        )
