#!/usr/bin/env python3
"""Evaluate isolated V6-opt live 3-environment `smash_cl_disc` rollouts (#46).

Reads (strictly read-only):
  - `experiments/cl-bench/reports/per_item_grades.json`
  - `experiments/cl-bench/reports/cl_discriminative_live_3env_summary.json` (frozen #45 v5 baseline)
  - Live `smash_cl_disc` viewer/trace artifacts under `runs/cl-bench-disc-v6-opt/upstream/results/`
  - Isolated spend ledger `runs/cl-bench-disc-v6-opt/ledger.jsonl`

Writes ONLY to:
  - `experiments/cl-bench/reports/cl_discriminative_v6_opt_summary.json`
  (Never modifies `cl_discriminative_live_3env_summary.json`, `cl_bench_summary.json`, or `per_item_grades.json`.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aggregate_report as agg  # noqa: E402
import run_discriminative_cl_benchmark as base_eval  # noqa: E402

CORE_3ENV_TASKS = base_eval.CORE_3ENV_TASKS
PER_ITEM_PATH = HERE / "reports" / "per_item_grades.json"
FROZEN_V5_SUMMARY_PATH = HERE / "reports" / "cl_discriminative_live_3env_summary.json"
OUT_V6_REPORT_PATH = HERE / "reports" / "cl_discriminative_v6_opt_summary.json"


def _resolve_default_runs_dir(subdir_name: str) -> Path:
    cand_local = ROOT / "runs" / subdir_name
    if cand_local.exists():
        return cand_local
    if len(HERE.parents) >= 4 and ROOT.parent.name == ".worktrees":
        cand_outer = HERE.parents[3] / "runs" / subdir_name
        if cand_outer.exists():
            return cand_outer
    return cand_local


def _lookup_item_reward(disc_info: dict[str, Any], task: str, iid: str, idx: int) -> float:
    by_id = disc_info["by_id"]
    by_idx = disc_info["by_idx"]
    short_id = iid.split(":", 1)[1] if iid.startswith(f"{task}:") else iid
    if iid in by_id:
        return float(by_id[iid])
    if short_id in by_id:
        return float(by_id[short_id])
    if idx in by_idx:
        return float(by_idx[idx])
    raise KeyError(f"Missing outcome for {task} item id={iid!r} idx={idx}")


def build_v6_opt_report(
    *,
    per_item: dict[str, Any],
    v6_by_task: dict[str, dict[str, Any]],
    frozen_v5_summary: dict[str, Any],
    tasks: list[str],
    ledger_summary: dict[str, Any],
    v5_by_task: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base_rep = base_eval.compute_paired_3env_report(
        per_item=per_item,
        disc_by_task=v6_by_task,
        tasks=tasks,
        ledger_summary=ledger_summary,
    )

    v5_macro = frozen_v5_summary.get("macro_3env_summary") or {}
    v5_per_task = frozen_v5_summary.get("per_task") or {}
    v5_nrew_list: list[float] = []
    v5_ngain_list: list[float] = []
    pooled_diffs_vs_v5_norm: list[float] = []

    for task in tasks:
        t_out = base_rep["per_task"][task]
        v5_t = (v5_per_task.get(task) or {}).get("smash_cl_disc") or {}
        if v5_t:
            t_out["smash_cl_disc_v5_frozen"] = {
                "mean_per_instance_reward": v5_t.get("mean_per_instance_reward"),
                "total_reward": v5_t.get("total_reward"),
                "normalized_reward": v5_t.get("normalized_reward"),
                "normalized_gain": v5_t.get("normalized_gain"),
                "positive_reward_instances": v5_t.get("positive_reward_instances"),
                "positive_reward_rate_pct": v5_t.get("positive_reward_rate_pct"),
            }
            v5_nr = float(v5_t["normalized_reward"])
            v5_ng = float(v5_t["normalized_gain"])
            v5_nrew_list.append(v5_nr)
            v5_ngain_list.append(v5_ng)
            t_out["delta_normalized_reward_vs_v5_frozen"] = round(
                float(t_out["smash_cl_disc"]["normalized_reward"]) - v5_nr,
                6,
            )

        if v5_by_task is not None and task in v5_by_task:
            sp = per_item["splits"][task]
            items = sp["items"]
            n = len(items)
            ref = float(sp["reference_total"])
            r_max = agg.R_MAX.get(task, ref / max(1, n))
            raw_diffs_v5: list[float] = []
            for it in items:
                iid = str(it["id"])
                idx = int(it["instance_index"])
                r_v6 = _lookup_item_reward(v6_by_task[task], task, iid, idx)
                r_v5 = _lookup_item_reward(v5_by_task[task], task, iid, idx)
                raw_diffs_v5.append(r_v6 - r_v5)
                pooled_diffs_vs_v5_norm.append((r_v6 - r_v5) / r_max)
            t_out["paired_vs_v5_frozen"] = agg.paired_stats(raw_diffs_v5)

    macro = base_rep["macro_3env_summary"]
    v5_macro_nrew = (
        round(statistics.mean(v5_nrew_list), 6)
        if v5_nrew_list
        else float(v5_macro.get("smash_cl_disc_normalized_reward_mean", 0.0))
    )
    v5_macro_ngain = (
        round(statistics.mean(v5_ngain_list), 6)
        if v5_ngain_list
        else float(v5_macro.get("smash_cl_disc_normalized_gain_mean", 0.0))
    )
    macro["smash_cl_disc_v5_frozen_normalized_reward_mean"] = v5_macro_nrew
    macro["smash_cl_disc_v5_frozen_normalized_gain_mean"] = v5_macro_ngain
    macro["delta_normalized_reward_vs_v5_frozen"] = round(
        float(macro["smash_cl_disc_normalized_reward_mean"]) - v5_macro_nrew,
        6,
    )

    if pooled_diffs_vs_v5_norm:
        base_rep["pooled_normalized_r_max_paired"]["smash_cl_disc_vs_v5_frozen"] = agg.paired_stats(
            pooled_diffs_vs_v5_norm
        )

    base_rep["schema_version"] = "smash.cl_discriminative_v6_opt_3env.v1"
    base_rep["v6_optimizations"] = [
        "Exact ICLParityReferenceSystem FIFO and 500-token reserve parity on unsupervised changepoint-free raw_m0_passthrough (including CLI default invocation), transitioning automatically to 2000-token reserve and atomic interaction-group truncation upon evaluative supervision or changepoint notice.",
        "Unified post-changepoint negative renderer suppressing stale pre-changepoint imperative DO NOT REPEAT warnings across Step-0 inline and mid-episode watchdog.",
        "Three-tier regime- and outcome-ordered Step-0 M0 evidence packing (current-epoch non-failed -> pre-changepoint non-failed -> failed fallback) so failed or pre-changepoint FTS matches never evict current-epoch succeeded episodes.",
    ]
    base_rep["ablation_progression"]["v5_p0_strict_provenance_and_wfs_closure_frozen_fc168294"] = {
        "retained_in_code": True,
        "frozen_eval_commit": "fc16829476254565cf1906d769cfb76c7a4f54cf",
        "macro_normalized_reward_mean": v5_macro_nrew,
        "macro_normalized_gain_mean": v5_macro_ngain,
    }
    base_rep["ablation_progression"]["v6_passthrough_fifo_and_3tier_m0_regime_continuity"] = {
        "retained_in_code": True,
        "macro_normalized_reward_mean": macro["smash_cl_disc_normalized_reward_mean"],
        "macro_normalized_gain_mean": macro["smash_cl_disc_normalized_gain_mean"],
        "delta_normalized_reward_vs_icl": macro["delta_normalized_reward_vs_icl"],
        "delta_normalized_reward_vs_smash_cl": macro["delta_normalized_reward_vs_smash_cl"],
        "delta_normalized_reward_vs_v5_frozen": macro["delta_normalized_reward_vs_v5_frozen"],
        "ledger_total_usd": ledger_summary.get("total_cost_usd", 0.0),
    }
    return base_rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=_resolve_default_runs_dir("cl-bench-disc-v6-opt"),
    )
    ap.add_argument(
        "--v5-runs-root",
        type=Path,
        default=_resolve_default_runs_dir("cl-bench-disc"),
    )
    ap.add_argument("--out", type=Path, default=OUT_V6_REPORT_PATH)
    args = ap.parse_args()

    per_item = json.loads(PER_ITEM_PATH.read_text(encoding="utf-8"))
    frozen_v5 = json.loads(FROZEN_V5_SUMMARY_PATH.read_text(encoding="utf-8"))
    v6_by_task = base_eval.extract_disc_task_outcomes(args.runs_root, CORE_3ENV_TASKS)
    v5_by_task: dict[str, dict[str, Any]] | None = None
    if (args.v5_runs_root / "upstream" / "results").is_dir():
        try:
            v5_by_task = base_eval.extract_disc_task_outcomes(args.v5_runs_root, CORE_3ENV_TASKS)
        except Exception:
            v5_by_task = None

    ledger_summary = base_eval.summarize_ledger(args.runs_root / "ledger.jsonl")
    report = build_v6_opt_report(
        per_item=per_item,
        v6_by_task=v6_by_task,
        frozen_v5_summary=frozen_v5,
        tasks=list(CORE_3ENV_TASKS),
        ledger_summary=ledger_summary,
        v5_by_task=v5_by_task,
    )
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if "/Users/" in serialized or "Bearer " in serialized:
        raise ValueError("Refusing to write unsanitized local path or credential into committed report")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(serialized, encoding="utf-8")

    m = report["macro_3env_summary"]
    print("=== CL-Bench 3-Env Live V6-Opt Discriminative Evaluation Summary ===")
    print(
        f"Macro Normalized Reward: ICL={m['icl_normalized_reward_mean']:.4f} | "
        f"SMASH-CL(main)={m['smash_cl_normalized_reward_mean']:.4f} | "
        f"Disc(v5 #45)={m['smash_cl_disc_v5_frozen_normalized_reward_mean']:.4f} | "
        f"Disc(v6 #46)={m['smash_cl_disc_normalized_reward_mean']:.4f} "
        f"(vs ICL {m['delta_normalized_reward_vs_icl']:+.4f}, "
        f"vs main {m['delta_normalized_reward_vs_smash_cl']:+.4f}, "
        f"vs v5 {m['delta_normalized_reward_vs_v5_frozen']:+.4f})"
    )
    for t, tr in report["per_task"].items():
        hg = tr["smash_cl_disc"]["hypergraph_stats"]
        v5_nr = (tr.get("smash_cl_disc_v5_frozen") or {}).get("normalized_reward", 0.0)
        print(
            f"  {t:22s}: ICL={tr['icl']['normalized_reward']:+.4f} (tot={tr['icl']['total_reward']:.4f}) | "
            f"Main={tr['smash_cl']['normalized_reward']:+.4f} (tot={tr['smash_cl']['total_reward']:.4f}) | "
            f"v5={v5_nr:+.4f} | "
            f"v6={tr['smash_cl_disc']['normalized_reward']:+.4f} (tot={tr['smash_cl_disc']['total_reward']:.4f}) | "
            f"W/L/T vs ICL={tr['paired_vs_icl']['wins']}/{tr['paired_vs_icl']['losses']}/{tr['paired_vs_icl']['ties']} | "
            f"W/L/T vs Main={tr['paired_vs_smash_cl']['wins']}/{tr['paired_vs_smash_cl']['losses']}/{tr['paired_vs_smash_cl']['ties']} | "
            f"D_active={hg['draft_active']} sup={hg['superseded']} step0={tr['smash_cl_disc']['step0_mean_chars']:.0f}B"
        )
    print(
        f"Ledger: calls={ledger_summary['calls']} errors={ledger_summary['errors']} "
        f"spend=${ledger_summary['total_cost_usd']:.4f}"
    )


if __name__ == "__main__":
    main()
