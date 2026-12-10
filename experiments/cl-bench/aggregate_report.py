#!/usr/bin/env python3
"""Aggregate CL-Bench viewer artifacts & ledger into cl_bench_summary.json and per_item_grades.json.

Exact official formulas (verified against continual-learning-bench leaderboard):
  reference_reward(task) = r_max * n_instances
  gain(system, task)     = mean_total_reward(runs) - stateless_baseline_total(system, task)
  normalized_gain        = gain / (reference_reward - stateless_baseline_total(system, task))
  normalized_reward      = (mean_total_reward - g54_baseline_total) /
                           (reference_reward - g54_baseline_total)
  agg reward / agg gain  = macro-mean over the 6 tasks
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
from pathlib import Path
from typing import Any

import smash_cl_guard as guard

TASKS = [
    "blind_spectrum_monitoring",
    "codebase_adaptation",
    "cohort_studies",
    "database_exploration",
    "exploitable_poker",
    "sales_prediction",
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
    "ICL · Claude Sonnet 4.6 (#1)": {"agg_reward": 0.196006, "agg_gain": 0.240610, "cost_usd": 30.43},
    "ICL · GPT-5.4 (#2)": {"agg_reward": 0.188955, "agg_gain": 0.188955, "cost_usd": 18.39},
    "Claude Code · Sonnet 4.6 (#3)": {"agg_reward": 0.185459, "agg_gain": 0.241398, "cost_usd": 38.60},
    "ICL · Claude Opus 4.7 (#4)": {"agg_reward": 0.183220, "agg_gain": 0.194524, "cost_usd": 49.62},
    "Mem0 · GPT-5.4 (#5)": {"agg_reward": 0.148056, "agg_gain": 0.223657, "cost_usd": 18.34},
    "ACE · GPT-5.4": {"agg_reward": 0.064700, "agg_gain": 0.081600, "cost_usd": None},
}


def load_artifact(path: Path) -> dict | None:
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def extract_hypergraph_stats(d: dict, artifact_path: Path | None = None) -> dict[str, Any]:
    """Aggregate Hypergraph D & M0 metrics from run_traces or saved trace artifacts."""
    run_traces = d.get("run_traces") or []
    totals = {
        "nodes": 0,
        "verified": 0,
        "falsified": 0,
        "edges": 0,
        "corrects": 0,
        "requires": 0,
        "supplements": 0,
        "episodes_reflected": 0,
        "runs_with_artifacts": 0,
    }
    for rt in run_traces:
        tr = rt.get("trace") if isinstance(rt.get("trace"), dict) else rt
        sa = tr.get("system_artifacts") or {}
        if sa.get("artifact_type") != "smash_cl_hypergraph":
            continue
        totals["runs_with_artifacts"] += 1
        cc = sa.get("closure_counts") or {}
        for k in ("nodes", "verified", "falsified", "edges", "corrects", "requires", "supplements"):
            totals[k] += int(cc.get(k) or 0)
        totals["episodes_reflected"] += int(sa.get("episodes_reflected") or 0)

    # Fallback: read saved artifacts.json files inside traces/<run_group_id>/artifacts/run_*/
    if totals["runs_with_artifacts"] == 0 and artifact_path is not None:
        run_id = ((d.get("summary") or {}).get("run_group_id")) or ""
        if run_id:
            tdir = artifact_path.parent / "traces" / run_id / "artifacts"
            if tdir.exists():
                for af in sorted(tdir.glob("run_*/artifacts.json")):
                    try:
                        sa = json.loads(af.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if sa.get("artifact_type") != "smash_cl_hypergraph":
                        continue
                    totals["runs_with_artifacts"] += 1
                    cc = sa.get("closure_counts") or {}
                    for k in ("nodes", "verified", "falsified", "edges", "corrects", "requires", "supplements"):
                        totals[k] += int(cc.get(k) or 0)
                    totals["episodes_reflected"] += int(sa.get("episodes_reflected") or 0)
    return totals


def extract_instance_rewards(d: dict) -> dict[str, Any]:
    """Extract per-instance baseline and per-run rollout rewards keyed by stable instance_id."""
    summary = d.get("summary") or {}
    baseline_outcomes = (summary.get("baseline") or {}).get("instance_outcomes") or []
    baseline_by_id: dict[str, dict[str, Any]] = {}
    for pos, o in enumerate(baseline_outcomes):
        iid = str(o.get("instance_id") or f"idx:{o.get('instance_index', pos)}")
        baseline_by_id[iid] = {
            "instance_index": int(o.get("instance_index", pos)),
            "instance_id": iid,
            "reward": float(o["reward"]),
        }

    run_traces = d.get("run_traces") or []
    per_run_by_id: dict[str, list[float]] = {}
    idx_by_id: dict[str, int] = {}
    ordered_ids: list[str] = []
    for rt in run_traces:
        tr = rt.get("trace") if isinstance(rt.get("trace"), dict) else rt
        for pos, o in enumerate(tr.get("instance_outcomes") or []):
            iid = str(o.get("instance_id") or f"idx:{o.get('instance_index', pos)}")
            idx = int(o.get("instance_index", pos))
            if iid not in idx_by_id:
                idx_by_id[iid] = idx
                ordered_ids.append(iid)
            per_run_by_id.setdefault(iid, []).append(float(o["reward"]))

    if not per_run_by_id:
        for r in summary.get("runs") or []:
            for pos, o in enumerate(r.get("instance_outcomes") or []):
                iid = str(o.get("instance_id") or f"idx:{o.get('instance_index', pos)}")
                idx = int(o.get("instance_index", pos))
                if iid not in idx_by_id:
                    idx_by_id[iid] = idx
                    ordered_ids.append(iid)
                per_run_by_id.setdefault(iid, []).append(float(o["reward"]))

    return {
        "baseline_by_id": baseline_by_id,
        "per_run_by_id": per_run_by_id,
        "idx_by_id": idx_by_id,
        "ordered_ids": ordered_ids,
    }


def summarize_viewer_artifact(d: dict, artifact_path: Path | None = None) -> dict | None:
    summary = d.get("summary") or {}
    agg = summary.get("aggregate") or {}
    baseline = summary.get("baseline") or {}
    if not agg:
        return None
    score = (agg.get("score") or {}).get("mean")
    runs = agg.get("runs_completed") or agg.get("runs_total")
    n_idx = len(agg.get("mean_reward_by_index") or [])
    bo = baseline.get("instance_outcomes") or []
    base_total = sum(float(o.get("reward") or 0.0) for o in bo) if bo else None

    sysinfo = summary.get("system") or {}
    taskinfo = summary.get("task") or {}
    exec_agg = agg.get("execution") or {}
    cost = (exec_agg.get("cost_usd") or {}).get("mean") if isinstance(exec_agg.get("cost_usd"), dict) else None

    return {
        "task_name": taskinfo.get("name"),
        "schedule": summary.get("schedule"),
        "runs_completed": runs,
        "n_instances": n_idx,
        "mean_per_instance_reward": score,
        "total_reward": (score or 0.0) * (n_idx or 0),
        "baseline_total_reward": base_total,
        "baseline_mean_reward": (base_total / len(bo)) if bo else None,
        "mean_cost_usd": cost,
        "system_name": sysinfo.get("name"),
        "system_params": sysinfo.get("params") or {},
        "hypergraph_stats": extract_hypergraph_stats(d, artifact_path),
        "instance_data": extract_instance_rewards(d),
    }


def scan_viewer_artifacts(upstream_dir: Path) -> dict[tuple[str, str, str], dict]:
    """Scan results/<task>/viewer_artifact_*.json* and keep newest per (task, system, model)."""
    found: dict[tuple[str, str, str], dict] = {}

    def consider(path: Path, d: dict, sort_key: str) -> None:
        if not d or d.get("kind") != "viewer_artifact":
            return
        s = summarize_viewer_artifact(d, path)
        if not s or not s.get("runs_completed"):
            return
        tname = s.get("task_name") or path.parent.name
        if tname not in TASKS:
            return
        model = str((s.get("system_params") or {}).get("model") or "")
        key = (tname, str(s.get("system_name")), model)
        if key not in found or sort_key > found[key]["_sort_key"]:
            s["_sort_key"] = sort_key
            s["artifact_name"] = path.name
            found[key] = s

    results_dir = upstream_dir / "results"
    if results_dir.exists():
        for tdir in sorted(results_dir.iterdir()):
            if not tdir.is_dir() or tdir.name not in TASKS:
                continue
            for art in sorted(tdir.glob("viewer_artifact_*.json*")):
                d = load_artifact(art)
                if d:
                    consider(art, d, f"results/{art.stat().st_mtime:020.6f}/{art.name}")

    fr = upstream_dir / "final_results" / "runs"
    if fr.exists():
        for run_dir in sorted(fr.iterdir()):
            tdir = run_dir / "tasks"
            if not tdir.exists():
                continue
            for art in sorted(tdir.glob("*.json*")):
                d = load_artifact(art)
                if d:
                    consider(art, d, f"final/{art.stat().st_mtime:020.6f}/{run_dir.name}/{art.name}")

    return found


def paired_stats(diffs: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Paired bootstrap CI95 + exact sign test + Wilcoxon signed-rank normal approx."""
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_delta": 0.0, "wins": 0, "losses": 0, "ties": 0}
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]

    # Sign test two-sided p-value over non-ties
    k_eff = wins + losses
    if k_eff > 0:
        k_min = min(wins, losses)
        p_sign = min(
            1.0,
            2.0 * sum(math.comb(k_eff, i) * (0.5 ** k_eff) for i in range(k_min + 1)),
        )
    else:
        p_sign = 1.0

    # Wilcoxon signed-rank normal approximation over non-zero diffs
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if abs(d) > 1e-12]
    if len(nz) >= 5:
        nz.sort(key=lambda x: x[0])
        w_pos = 0.0
        i = 0
        m = len(nz)
        while i < m:
            j = i + 1
            while j < m and abs(nz[j][0] - nz[i][0]) <= 1e-12:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            for k in range(i, j):
                if nz[k][1] > 0:
                    w_pos += avg_rank
            i = j
        mu = m * (m + 1) / 4.0
        sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        z = (w_pos - mu) / sigma if sigma > 0 else 0.0
        p_wilcoxon = math.erfc(abs(z) / math.sqrt(2.0))
    else:
        p_wilcoxon = p_sign

    return {
        "n": n,
        "mean_delta": round(mean_d, 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_sign": round(p_sign, 6),
        "p_wilcoxon": round(p_wilcoxon, 6),
    }


def build_reports(upstream_dir: Path, ledger_path: Path) -> tuple[dict, dict]:
    found = scan_viewer_artifacts(upstream_dir)
    combos: dict[tuple[str, str], dict[str, dict]] = {}
    for (tname, sname, model), s in found.items():
        combos.setdefault((sname, model), {})[tname] = s

    rows = []
    for (sname, model), tasks in sorted(combos.items()):
        nrews, ngains, per_task = [], [], {}
        hg_agg = {
            "nodes": 0,
            "verified": 0,
            "falsified": 0,
            "corrects": 0,
            "requires": 0,
            "supplements": 0,
            "episodes_reflected": 0,
        }
        for tname in TASKS:
            s = tasks.get(tname)
            if not s or s.get("baseline_total_reward") is None:
                continue
            n = s["n_instances"] or N_INSTANCES_DEFAULT[tname]
            ref = R_MAX[tname] * n
            base = float(s["baseline_total_reward"])
            mean_total = float(s["total_reward"])
            gain = mean_total - base
            denom = ref - base
            ngain = gain / denom if denom else 0.0
            g54base = G54_STATELESS_BASELINE_TOTAL[tname]
            denom54 = ref - g54base
            nrew = (mean_total - g54base) / denom54 if denom54 else 0.0
            nrews.append(nrew)
            ngains.append(ngain)
            hg = s.get("hypergraph_stats") or {}
            for k in hg_agg:
                hg_agg[k] += int(hg.get(k) or 0)
            per_task[tname] = {
                "n_instances": n,
                "runs_completed": s["runs_completed"],
                "schedule": s["schedule"],
                "mean_per_instance_reward": round(s["mean_per_instance_reward"], 6),
                "mean_total_reward": round(mean_total, 6),
                "stateless_baseline_total": round(base, 6),
                "stateless_baseline_mean": round(base / n, 6),
                "reference_reward": round(ref, 6),
                "gain": round(gain, 6),
                "normalized_gain": round(ngain, 5),
                "normalized_reward": round(nrew, 5),
                "hypergraph_stats": hg,
            }
        rows.append(
            {
                "system": sname,
                "model": model,
                "tasks_included": len(nrews),
                "normalized_reward_mean": round(sum(nrews) / len(nrews), 5) if nrews else None,
                "normalized_gain_mean": round(sum(ngains) / len(ngains), 5) if ngains else None,
                "per_task": per_task,
                "hypergraph_totals": hg_agg if sname == "smash_cl" else None,
            }
        )

    # Build per_item_grades.json (smash.per_item_grades.v1)
    splits: dict[str, Any] = {}
    paired_comparison: dict[str, Any] = {}
    all_diffs_vs_icl: list[float] = []
    all_diffs_vs_stateless: list[float] = []

    # Identify icl and smash_cl combos for the primary model
    icl_tasks = next((tasks for (sn, _), tasks in combos.items() if sn == "icl"), {})
    smash_tasks = next((tasks for (sn, _), tasks in combos.items() if sn == "smash_cl"), {})

    for tname in TASKS:
        s_icl = icl_tasks.get(tname)
        s_sm = smash_tasks.get(tname)
        if not s_icl and not s_sm:
            continue
        ref_src = s_sm or s_icl
        id_data_sm = (s_sm or {}).get("instance_data") or {}
        id_data_icl = (s_icl or {}).get("instance_data") or {}
        all_ids = list(id_data_sm.get("ordered_ids") or [])
        for iid in id_data_icl.get("ordered_ids") or []:
            if iid not in all_ids:
                all_ids.append(iid)
        items = []
        diffs_icl = []
        diffs_stateless = []
        for pos, iid in enumerate(all_ids):
            idx = (id_data_sm.get("idx_by_id") or {}).get(
                iid, (id_data_icl.get("idx_by_id") or {}).get(iid, pos)
            )
            base_sm = ((id_data_sm.get("baseline_by_id") or {}).get(iid) or {}).get("reward")
            base_icl = ((id_data_icl.get("baseline_by_id") or {}).get(iid) or {}).get("reward")
            runs_sm = (id_data_sm.get("per_run_by_id") or {}).get(iid) or []
            runs_icl = (id_data_icl.get("per_run_by_id") or {}).get(iid) or []

            mean_sm = sum(runs_sm) / len(runs_sm) if runs_sm else None
            mean_icl = sum(runs_icl) / len(runs_icl) if runs_icl else None
            stateless_vals = [v for v in (base_sm, base_icl) if v is not None]
            stateless_mean = sum(stateless_vals) / len(stateless_vals) if stateless_vals else None

            grades = {}
            if stateless_mean is not None:
                grades["stateless"] = {
                    "reward": round(stateless_mean, 6),
                    "smash_baseline": round(base_sm, 6) if base_sm is not None else None,
                    "icl_baseline": round(base_icl, 6) if base_icl is not None else None,
                }
            if mean_icl is not None:
                grades["icl"] = {"reward": round(mean_icl, 6), "run_rewards": [round(r, 6) for r in runs_icl]}
            if mean_sm is not None:
                grades["smash_cl"] = {"reward": round(mean_sm, 6), "run_rewards": [round(r, 6) for r in runs_sm]}

            if mean_sm is not None and mean_icl is not None:
                d_icl = mean_sm - mean_icl
                diffs_icl.append(d_icl)
                all_diffs_vs_icl.append(d_icl / R_MAX[tname])
            if mean_sm is not None and base_sm is not None:
                d_st = mean_sm - base_sm
                diffs_stateless.append(d_st)
                all_diffs_vs_stateless.append(d_st / R_MAX[tname])

            items.append({"id": iid, "category": tname, "instance_index": idx, "task": tname, "grades": grades})

        n = len(items)
        ref_total = R_MAX[tname] * n
        arms_summary: dict[str, Any] = {}
        if s_sm and s_sm.get("baseline_total_reward") is not None:
            arms_summary["stateless_smash"] = {
                "mean_reward": round(s_sm["baseline_mean_reward"], 6),
                "total_reward": round(s_sm["baseline_total_reward"], 6),
            }
        if s_icl and s_icl.get("baseline_total_reward") is not None:
            arms_summary["stateless_icl"] = {
                "mean_reward": round(s_icl["baseline_mean_reward"], 6),
                "total_reward": round(s_icl["baseline_total_reward"], 6),
            }
        if s_icl:
            tot_i = s_icl["total_reward"]
            base_i = s_icl["baseline_total_reward"]
            arms_summary["icl"] = {
                "mean_reward": round(s_icl["mean_per_instance_reward"], 6),
                "total_reward": round(tot_i, 6),
                "normalized_gain": round((tot_i - base_i) / (ref_total - base_i), 5),
                "normalized_reward": round(
                    (tot_i - G54_STATELESS_BASELINE_TOTAL[tname])
                    / (ref_total - G54_STATELESS_BASELINE_TOTAL[tname]),
                    5,
                ),
            }
        if s_sm:
            tot_s = s_sm["total_reward"]
            base_s = s_sm["baseline_total_reward"]
            arms_summary["smash_cl"] = {
                "mean_reward": round(s_sm["mean_per_instance_reward"], 6),
                "total_reward": round(tot_s, 6),
                "normalized_gain": round((tot_s - base_s) / (ref_total - base_s), 5),
                "normalized_reward": round(
                    (tot_s - G54_STATELESS_BASELINE_TOTAL[tname])
                    / (ref_total - G54_STATELESS_BASELINE_TOTAL[tname]),
                    5,
                ),
            }

        splits[tname] = {
            "n_items": n,
            "r_max": R_MAX[tname],
            "reference_total": round(ref_total, 6),
            "g54_stateless_baseline_total": G54_STATELESS_BASELINE_TOTAL[tname],
            "arms": arms_summary,
            "items": items,
        }
        paired_comparison[tname] = {
            "smash_cl_vs_icl": paired_stats(diffs_icl),
            "smash_cl_vs_stateless": paired_stats(diffs_stateless),
        }

    paired_comparison["overall_normalized_r_max"] = {
        "smash_cl_vs_icl": paired_stats(all_diffs_vs_icl),
        "smash_cl_vs_stateless": paired_stats(all_diffs_vs_stateless),
    }

    ledger = guard.ledger_summary(ledger_path)

    summary_report = {
        "schema_version": "smash.cl_bench_summary.v2",
        "backbone": "catsco/deepseek-flash",
        "formulas": {
            "normalized_gain": "gain / (reference_reward - own_stateless_baseline)",
            "normalized_reward": "(reward - gpt54_stateless_baseline) / (reference_reward - gpt54_stateless_baseline)",
            "reference_reward": "r_max * n_instances",
        },
        "g54_stateless_baselines": G54_STATELESS_BASELINE_TOTAL,
        "official_leaderboard_reference": OFFICIAL_LEADERBOARD,
        "systems": rows,
        "paired_comparison": paired_comparison,
        "ledger": ledger,
    }

    per_item_report = {
        "schema_version": "smash.per_item_grades.v1",
        "suite": "cl-bench",
        "description": "Per-instance CL-Bench rewards across all 6 environments comparing Stateless, Official ICL, and SMASH-CL (Session Hypergraph H=(M0,E,D)) on catsco/deepseek-flash.",
        "primary_metric": "reward",
        "summary_report": "experiments/cl-bench/reports/cl_bench_summary.json",
        "splits": splits,
    }

    return summary_report, per_item_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--upstream-dir",
        default="/Users/pi-dal/Developer/SMASH/runs/cl-bench-hypergraph/upstream",
    )
    ap.add_argument(
        "--ledger",
        default="/Users/pi-dal/Developer/SMASH/runs/cl-bench-hypergraph/ledger.jsonl",
    )
    ap.add_argument(
        "--out-summary",
        default="/Users/pi-dal/Developer/SMASH/experiments/cl-bench/reports/cl_bench_summary.json",
    )
    ap.add_argument(
        "--out-per-item",
        default="/Users/pi-dal/Developer/SMASH/experiments/cl-bench/reports/per_item_grades.json",
    )
    args = ap.parse_args()

    summary, per_item = build_reports(Path(args.upstream_dir), Path(args.ledger))
    out_sum = Path(args.out_summary)
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_pi = Path(args.out_per_item)
    out_pi.parent.mkdir(parents=True, exist_ok=True)
    out_pi.write_text(json.dumps(per_item, indent=2), encoding="utf-8")

    print(f"{'system':<16} {'model':<30} {'tasks':>5} {'normRew':>9} {'normGain':>9}")
    for r in summary["systems"]:
        print(
            f"{r['system']:<16} {r['model']:<30} {r['tasks_included']:>5} "
            f"{str(r['normalized_reward_mean']):>9} {str(r['normalized_gain_mean']):>9}"
        )
    print(f"\nWrote {out_sum} and {out_pi}")


if __name__ == "__main__":
    main()
