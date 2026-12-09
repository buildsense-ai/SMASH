#!/usr/bin/env python3
"""Aggregate CL-Bench run artifacts into the official leaderboard metrics.

Exact official formulas (verified against continual-learning-bench.com
leaderboard_data.json on 2026-12-05):

  reference_reward(task) = r_max * n_instances   (run-level total)
  gain(system, task)     = mean_total_reward(runs) - stateless_baseline_total(system, task)
  normalized_gain        = gain / (reference_reward - stateless_baseline_total(system, task))
  normalized_reward      = (mean_total_reward - g54_baseline_total) /
                           (reference_reward - g54_baseline_total)
  agg reward / agg gain  = mean over the 6 tasks

where g54_baseline_total is the SHARED reference stateless baseline taken from
the official leaderboard's icl-gpt-5.4 rows:

  blind_spectrum_monitoring 19.761, codebase_adaptation 9.45, cohort_studies -0.097713,
  database_exploration 5.5333333, exploitable_poker 133.6, sales_prediction 5.5973

Usage: python3 aggregate_report.py [--runs-dir PATHS...] [--out JSON]
Scans results/<task>/**/viewer artifacts produced by clbench run in the upstream tree.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

TASKS = [
    "database_exploration",
    "codebase_adaptation",
    "cohort_studies",
    "sales_prediction",
    "blind_spectrum_monitoring",
    "exploitable_poker",
]

R_MAX = {
    "blind_spectrum_monitoring": 1.0,
    "codebase_adaptation": 1.0,
    "cohort_studies": 0.162202,
    "database_exploration": 1.0,
    "exploitable_poker": 9.4875,
    "sales_prediction": 1.0,
}

N_INSTANCES_DEFAULT = {
    "blind_spectrum_monitoring": 90,
    "codebase_adaptation": 19,
    "cohort_studies": 20,
    "database_exploration": 40,
    "exploitable_poker": 120,
    "sales_prediction": 12,
}

G54_STATELESS_BASELINE_TOTAL = {
    "blind_spectrum_monitoring": 19.761000000000003,
    "codebase_adaptation": 9.45,
    "cohort_studies": -0.09771299999999994,
    "database_exploration": 5.533333333333332,
    "exploitable_poker": 133.6,
    "sales_prediction": 5.5973,
}

OFFICIAL_LEADERBOARD = {
    # run_name: (agg_reward, agg_gain, total_cost)
    "ICL · Claude Sonnet 4.6 (#1)": (0.196006, 0.240610, 30.43),
    "ICL · GPT-5.4 (#2)": (0.188955, 0.188955, 18.39),
    "Claude Code · Sonnet 4.6 (#3)": (0.185459, 0.241398, 38.60),
    "ICL · Claude Opus 4.7 (#4)": (0.183220, 0.194524, 49.62),
    "Mem0 · GPT-5.4 (#5)": (0.148056, 0.223657, 18.34),
}


def load_artifact(path: Path) -> dict | None:
    try:
        if path.suffix == ".gz":
            return json.load(gzip.open(path))
        return json.load(open(path))
    except Exception:
        return None


def summarize_viewer_artifact(d: dict) -> dict | None:
    """Extract reward/gain/cost totals from a clbench viewer artifact."""
    summary = d.get("summary") or {}
    agg = summary.get("aggregate") or {}
    baseline = summary.get("baseline") or {}
    if not agg:
        return None
    score = (agg.get("score") or {}).get("mean")
    runs = agg.get("runs_completed") or agg.get("runs_total")
    n_idx = len(agg.get("mean_reward_by_index") or [])
    out = {
        "schedule": summary.get("schedule"),
        "runs_completed": runs,
        "n_instances": n_idx,
        "mean_per_instance_reward": score,
        "total_reward": (score or 0) * (n_idx or 0),
        "final_cumulative_mean_gain": agg.get("final_cumulative_mean_gain"),
        "baseline_instance_outcomes": len(baseline.get("instance_outcomes") or []),
    }
    # stateless baseline totals
    bo = baseline.get("instance_outcomes") or []
    if bo:
        out["baseline_total_reward"] = sum((o.get("reward") or 0) for o in bo)
        out["baseline_mean_reward"] = out["baseline_total_reward"] / len(bo)
    # cost from execution aggregates
    exec_agg = agg.get("execution") or {}
    cost = (exec_agg.get("cost_usd") or {}).get("mean") if isinstance(exec_agg.get("cost_usd"), dict) else None
    out["mean_cost_usd"] = cost
    # system/model identity
    sysinfo = summary.get("system") or {}
    out["system_name"] = sysinfo.get("name")
    out["system_params"] = sysinfo.get("params")
    return out


def scan_results(results_dir: Path) -> dict:
    """Find newest viewer artifact per (task, system, model-ish) combo."""
    found: dict = {}

    def consider(art: Path, d: dict, sort_key: str) -> None:
        if not d or d.get("kind") != "viewer_artifact":
            return
        s = summarize_viewer_artifact(d)
        if not s or s.get("runs_completed") in (None, 0):
            return
        task = (s.get("task") or {}).get("name") if isinstance(s.get("task"), dict) else None
        task = task or art.stem.replace(".json", "")
        if task not in TASKS:
            return
        key = (task, s.get("system_name"), json.dumps(s.get("system_params") or {}, sort_keys=True))
        if key not in found or sort_key > found[key]["group"]:
            s["group"] = sort_key
            s["artifact"] = str(art)
            found[key] = s

    # 1) run-all final artifacts: final_results/runs/<name>/tasks/<task>.json.gz
    fr = results_dir.parent / "final_results" / "runs"
    if fr.exists():
        for run_dir in sorted(fr.glob("*")):
            tasks_dir = run_dir / "tasks"
            if not tasks_dir.exists():
                continue
            # skip the bundled official reference runs only if they carry no local summary
            for art in sorted(tasks_dir.glob("*.json*")):
                d = load_artifact(art)
                if d:
                    consider(art, d, f"final/{run_dir.name}")

    # 2) live/trace artifacts under results/<task>/traces/<group>/
    for task_dir in sorted(results_dir.glob("*")):
        if not task_dir.is_dir() or task_dir.name not in TASKS:
            continue
        traces = task_dir / "traces"
        if not traces.exists():
            continue
        for group in sorted(traces.glob("*")):
            for art in sorted(group.glob("*.json*")):
                d = load_artifact(art)
                if d:
                    consider(art, d, str(group))
    return found


def compute_leaderboard_rows(found: dict) -> list[dict]:
    """Compute normalized metrics per (system,model) across tasks."""
    combos: dict = {}
    for (task, system, params), s in found.items():
        combos.setdefault((system, params), {})[task] = s

    rows = []
    for (system, params), tasks in sorted(combos.items()):
        nrews, ngains, details = [], [], {}
        for task in TASKS:
            s = tasks.get(task)
            if s is None or s.get("baseline_total_reward") is None:
                continue
            n = s["n_instances"] or N_INSTANCES_DEFAULT[task]
            ref = R_MAX[task] * n
            base = s["baseline_total_reward"]
            mean_total = s["total_reward"]
            gain = mean_total - base
            denom = ref - base
            ngain = gain / denom if denom else 0.0
            g54base = G54_STATELESS_BASELINE_TOTAL[task]
            denom54 = ref - g54base
            nrew = (mean_total - g54base) / denom54 if denom54 else 0.0
            nrews.append(nrew)
            ngains.append(ngain)
            details[task] = {
                "n_instances": n,
                "mean_total_reward": round(mean_total, 4),
                "stateless_baseline_total": round(base, 4),
                "gain": round(gain, 4),
                "normalized_gain": round(ngain, 5),
                "normalized_reward": round(nrew, 5),
                "runs_completed": s["runs_completed"],
                "schedule": s["schedule"],
            }
        rows.append(
            {
                "system": system,
                "system_params": json.loads(params),
                "tasks_included": len(nrews),
                "normalized_reward_mean": round(sum(nrews) / len(nrews), 5) if nrews else None,
                "normalized_gain_mean": round(sum(ngains) / len(ngains), 5) if ngains else None,
                "per_task": details,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="/Users/pi-dal/Developer/SMASH/runs/cl-bench/upstream/results")
    ap.add_argument("--out", default="/Users/pi-dal/Developer/SMASH/experiments/cl-bench/reports/cl_bench_summary.json")
    args = ap.parse_args()

    found = scan_results(Path(args.results_dir))
    rows = compute_leaderboard_rows(found)
    report = {
        "formulas": {
            "normalized_gain": "gain / (reference_reward - own_stateless_baseline)",
            "normalized_reward": "(reward - gpt54_stateless_baseline) / (reference_reward - gpt54_stateless_baseline)",
            "reference_reward": "r_max * n_instances",
        },
        "g54_stateless_baselines": G54_STATELESS_BASELINE_TOTAL,
        "official_leaderboard_reference": OFFICIAL_LEADERBOARD,
        "systems": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    # print compact table
    print(f"{'system':<28} {'model':<34} {'tasks':>5} {'aggRew':>8} {'aggGain':>8}")
    for r in rows:
        model = (r.get("system_params") or {}).get("model", "?")
        print(
            f"{str(r['system']):<28} {model:<34} {r['tasks_included']:>5} "
            f"{r['normalized_reward_mean']!s:>8} {r['normalized_gain_mean']!s:>8}"
        )
    print("\nOfficial leaderboard reference:")
    for name, (rw, gn, cost) in OFFICIAL_LEADERBOARD.items():
        print(f"  {name:<40} reward {rw:.4f} gain {gn:.4f} cost ${cost}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
