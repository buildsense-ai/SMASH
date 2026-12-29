#!/usr/bin/env python3
"""Aggregate and evaluate live 3-environment `smash_cl_disc` rollouts against frozen ICL, SMASH-CL, and Stateless baselines.

Reads:
  - Frozen confirmatory per-instance grades in `experiments/cl-bench/reports/per_item_grades.json`
  - Live `smash_cl_disc` viewer/trace artifacts under `runs/cl-bench-disc/upstream/results/`
  - Isolated spend ledger `runs/cl-bench-disc/ledger.jsonl`

Writes ONLY to:
  - `experiments/cl-bench/reports/cl_discriminative_live_3env_summary.json`
  (Never modifies `cl_bench_summary.json`, `per_item_grades.json`, or `runs/cl-bench-hypergraph/`.)
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aggregate_report as agg  # noqa: E402

CORE_3ENV_TASKS = (
    "cohort_studies",
    "database_exploration",
    "sales_prediction",
)

PER_ITEM_PATH = HERE / "reports" / "per_item_grades.json"
DEFAULT_RUNS_ROOT = ROOT / "runs" / "cl-bench-disc"
OUT_REPORT_PATH = HERE / "reports" / "cl_discriminative_live_3env_summary.json"


def _load_json_or_gz(path: Path) -> dict[str, Any] | None:
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def summarize_ledger(ledger_path: Path) -> dict[str, Any]:
    return agg.guard.ledger_summary(ledger_path)


def extract_disc_task_outcomes(runs_root: Path, tasks: Iterable[str] = CORE_3ENV_TASKS) -> dict[str, dict[str, Any]]:
    upstream_results = runs_root / "upstream" / "results"
    out: dict[str, dict[str, Any]] = {}

    for task in tasks:
        tdir = upstream_results / task
        if not tdir.exists():
            raise FileNotFoundError(f"Missing task results directory for {task}")
        art_files = sorted(tdir.glob("viewer_artifact_*.json*"), key=lambda p: p.stat().st_mtime)
        chosen: dict[str, Any] | None = None
        chosen_path: Path | None = None
        for af in reversed(art_files):
            d = _load_json_or_gz(af)
            if not d:
                continue
            sname = ((d.get("summary") or {}).get("system") or {}).get("name")
            if sname == "smash_cl_disc":
                chosen = d
                chosen_path = af
                break
        if chosen is None or chosen_path is None:
            raise FileNotFoundError(f"No smash_cl_disc viewer_artifact found for {task}")

        run_traces = chosen.get("run_traces") or []
        if not run_traces:
            raise ValueError(f"Empty run_traces in {chosen_path.name}")
        tr = run_traces[0].get("trace") if isinstance(run_traces[0].get("trace"), dict) else run_traces[0]
        outcomes = tr.get("instance_outcomes") or []

        by_id: dict[str, float] = {}
        by_idx: dict[int, float] = {}
        steps_zero = 0
        for pos, o in enumerate(outcomes):
            iid = str(o.get("instance_id") or f"idx:{o.get('instance_index', pos)}")
            idx = int(o.get("instance_index", pos))
            rew = float(o["reward"])
            by_id[iid] = rew
            by_idx[idx] = rew
            meta = o.get("metadata") or {}
            if isinstance(meta.get("steps"), int) and meta.get("steps") == 0:
                steps_zero += 1

        # Extract hypergraph & Step-0 block_log telemetry
        sa = tr.get("system_artifacts") or {}
        if sa.get("artifact_type") != "smash_cl_hypergraph":
            run_id = ((chosen.get("summary") or {}).get("run_group_id")) or ""
            af_trace = tdir / "traces" / run_id / "artifacts" / "run_0000" / "artifacts.json"
            if af_trace.exists():
                sa = json.loads(af_trace.read_text(encoding="utf-8"))

        cc = sa.get("closure_counts") or {}
        block_log = sa.get("block_log") or []
        d_lens = [int(b.get("d_len") or 0) for b in block_log]
        m0_lens = [int(b.get("m0_len") or 0) for b in block_log]
        tot_lens = [int(b.get("total_len") or 0) for b in block_log]

        out[task] = {
            "artifact_name": chosen_path.name,
            "by_id": by_id,
            "by_idx": by_idx,
            "hypergraph_stats": {
                "nodes": int(cc.get("nodes") or 0),
                "draft_active": int(cc.get("draft_active", cc.get("verified", 0)) or 0),
                "superseded": int(cc.get("superseded") or 0),
                "demoted_low_yield": int(cc.get("demoted_low_yield") or 0),
                "falsified": int(cc.get("falsified") or 0),
                "edges": int(cc.get("edges") or 0),
                "corrects": int(cc.get("corrects") or 0),
                "requires": int(cc.get("requires") or 0),
                "supplements": int(cc.get("supplements") or 0),
                "episodes_reflected": int(sa.get("episodes_reflected") or 0),
            },
            "step0_mean_chars": round(statistics.mean(tot_lens), 1) if tot_lens else 0.0,
            "step0_max_chars": max(tot_lens) if tot_lens else 0,
            "step0_d_mean_chars": round(statistics.mean(d_lens), 1) if d_lens else 0.0,
            "step0_m0_mean_chars": round(statistics.mean(m0_lens), 1) if m0_lens else 0.0,
            "steps_zero_submissions": steps_zero,
        }

    return out


def compute_paired_3env_report(
    *,
    per_item: dict[str, Any],
    disc_by_task: dict[str, dict[str, Any]],
    tasks: list[str],
    ledger_summary: dict[str, Any],
) -> dict[str, Any]:
    per_task_out: dict[str, Any] = {}
    pooled_diffs_vs_icl_norm: list[float] = []
    pooled_diffs_vs_smash_norm: list[float] = []
    pooled_diffs_vs_stateless_norm: list[float] = []

    macro_nrew = {"stateless": [], "icl": [], "smash_cl": [], "smash_cl_disc": []}
    macro_ngain = {"icl": [], "smash_cl": [], "smash_cl_disc": []}

    for task in tasks:
        sp = per_item["splits"][task]
        ref = float(sp["reference_total"])
        g54 = float(sp["g54_stateless_baseline_total"])
        items = sp["items"]
        n = len(items)
        r_max = agg.R_MAX.get(task, ref / max(1, n))

        disc_info = disc_by_task[task]
        by_id = disc_info["by_id"]
        by_idx = disc_info["by_idx"]

        stateless_vals: list[float] = []
        smash_base_vals: list[float] = []
        icl_vals: list[float] = []
        smash_vals: list[float] = []
        disc_vals: list[float] = []

        for it in items:
            iid = str(it["id"])
            idx = int(it["instance_index"])
            # Match by canonical instance_id or suffix after `<task>:` or fallback to instance_index
            short_id = iid.split(":", 1)[1] if iid.startswith(f"{task}:") else iid
            if iid in by_id:
                d_rew = float(by_id[iid])
            elif short_id in by_id:
                d_rew = float(by_id[short_id])
            elif idx in by_idx:
                d_rew = float(by_idx[idx])
            else:
                raise KeyError(f"Missing disc outcome for {task} item id={iid!r} idx={idx}")

            g_st = it["grades"]["stateless"]
            st_rew = float(g_st["reward"])
            sb_rew = float(g_st.get("smash_baseline", st_rew))
            ic_rew = float(it["grades"]["icl"]["reward"])
            sm_rew = float(it["grades"]["smash_cl"]["reward"])

            stateless_vals.append(st_rew)
            smash_base_vals.append(sb_rew)
            icl_vals.append(ic_rew)
            smash_vals.append(sm_rew)
            disc_vals.append(d_rew)

            pooled_diffs_vs_icl_norm.append((d_rew - ic_rew) / r_max)
            pooled_diffs_vs_smash_norm.append((d_rew - sm_rew) / r_max)
            pooled_diffs_vs_stateless_norm.append((d_rew - st_rew) / r_max)

        def arm_metrics(vals: list[float], own_base_tot: float) -> dict[str, float | int]:
            tot = sum(vals)
            nrew = (tot - g54) / (ref - g54) if (ref - g54) else 0.0
            ngain = (tot - own_base_tot) / (ref - own_base_tot) if (ref - own_base_tot) else 0.0
            pos_cnt = sum(1 for v in vals if v > 1e-12)
            return {
                "mean_per_instance_reward": round(tot / max(1, n), 6),
                "total_reward": round(tot, 6),
                "normalized_reward": round(nrew, 6),
                "normalized_gain": round(ngain, 6),
                "positive_reward_instances": pos_cnt,
                "positive_reward_rate_pct": round(100.0 * pos_cnt / max(1, n), 2),
            }

        st_tot = sum(stateless_vals)
        sb_tot = sum(smash_base_vals)
        m_st = arm_metrics(stateless_vals, st_tot)
        m_icl = arm_metrics(icl_vals, st_tot)
        m_smash = arm_metrics(smash_vals, sb_tot)
        m_disc = arm_metrics(disc_vals, sb_tot)

        for k, m in (("stateless", m_st), ("icl", m_icl), ("smash_cl", m_smash), ("smash_cl_disc", m_disc)):
            macro_nrew[k].append(m["normalized_reward"])
        for k, m in (("icl", m_icl), ("smash_cl", m_smash), ("smash_cl_disc", m_disc)):
            macro_ngain[k].append(m["normalized_gain"])

        per_task_out[task] = {
            "n_instances": n,
            "reference_total": round(ref, 6),
            "g54_stateless_baseline_total": round(g54, 6),
            "stateless": m_st,
            "icl": m_icl,
            "smash_cl": m_smash,
            "smash_cl_disc": {
                **m_disc,
                "hypergraph_stats": disc_info["hypergraph_stats"],
                "step0_mean_chars": disc_info["step0_mean_chars"],
                "step0_max_chars": disc_info.get("step0_max_chars", 0),
                "step0_d_mean_chars": disc_info["step0_d_mean_chars"],
                "step0_m0_mean_chars": disc_info["step0_m0_mean_chars"],
                "steps_zero_submissions": disc_info.get("steps_zero_submissions", 0),
            },
            "delta_normalized_reward_vs_icl": round(
                m_disc["normalized_reward"] - m_icl["normalized_reward"], 6
            ),
            "delta_normalized_reward_vs_smash_cl": round(
                m_disc["normalized_reward"] - m_smash["normalized_reward"], 6
            ),
            "paired_vs_icl": agg.paired_stats([d - i for d, i in zip(disc_vals, icl_vals)]),
            "paired_vs_smash_cl": agg.paired_stats([d - s for d, s in zip(disc_vals, smash_vals)]),
            "paired_vs_stateless": agg.paired_stats([d - st for d, st in zip(disc_vals, stateless_vals)]),
        }

    return {
        "schema_version": "smash.cl_discriminative_live_3env.v1",
        "backbone": "catsco/deepseek-flash",
        "tasks_evaluated": list(tasks),
        "n_instances_total": sum(per_task_out[t]["n_instances"] for t in tasks),
        "preserves_confirmatory_cl_bench_reports": True,
        "macro_3env_summary": {
            "stateless_normalized_reward_mean": round(statistics.mean(macro_nrew["stateless"]), 6),
            "icl_normalized_reward_mean": round(statistics.mean(macro_nrew["icl"]), 6),
            "smash_cl_normalized_reward_mean": round(statistics.mean(macro_nrew["smash_cl"]), 6),
            "smash_cl_disc_normalized_reward_mean": round(statistics.mean(macro_nrew["smash_cl_disc"]), 6),
            "icl_normalized_gain_mean": round(statistics.mean(macro_ngain["icl"]), 6),
            "smash_cl_normalized_gain_mean": round(statistics.mean(macro_ngain["smash_cl"]), 6),
            "smash_cl_disc_normalized_gain_mean": round(statistics.mean(macro_ngain["smash_cl_disc"]), 6),
            "delta_normalized_reward_vs_icl": round(
                statistics.mean(macro_nrew["smash_cl_disc"]) - statistics.mean(macro_nrew["icl"]), 6
            ),
            "delta_normalized_reward_vs_smash_cl": round(
                statistics.mean(macro_nrew["smash_cl_disc"]) - statistics.mean(macro_nrew["smash_cl"]), 6
            ),
        },
        "pooled_normalized_r_max_paired": {
            "smash_cl_disc_vs_icl": agg.paired_stats(pooled_diffs_vs_icl_norm),
            "smash_cl_disc_vs_smash_cl": agg.paired_stats(pooled_diffs_vs_smash_norm),
            "smash_cl_disc_vs_stateless": agg.paired_stats(pooled_diffs_vs_stateless_norm),
        },
        "per_task": per_task_out,
        "ledger": ledger_summary,
        "ablation_progression": {
            "v1_pure_d_layer_0dac4ab4": {
                "macro_normalized_reward_mean": 0.424829,
                "macro_normalized_gain_mean": 0.368524,
                "cohort_studies": {
                    "total_reward": -0.26405,
                    "normalized_reward": -0.049775,
                    "positive_reward_rate_pct": 35.0,
                },
                "database_exploration": {
                    "total_reward": 22.7333,
                    "normalized_reward": 0.499032,
                    "positive_reward_rate_pct": 82.5,
                },
                "sales_prediction": {
                    "total_reward": 10.881,
                    "normalized_reward": 0.82523,
                    "positive_reward_rate_pct": 100.0,
                },
            },
            "v2_harness_exemplar_padding_rejected": {
                "retained_in_code": False,
                "database_exploration_total_reward": 14.4666,
                "database_exploration_normalized_reward": 0.259186,
                "sales_prediction_total_reward": 10.6033,
                "sales_prediction_normalized_reward": 0.781858,
                "cohort_studies_first9_total_reward": -0.0853,
            },
            "v3_p0_p1_context_router_and_supervision_sensing_ea589310": {
                "retained_in_code": False,
                "macro_normalized_reward_mean": 0.426852,
                "macro_normalized_gain_mean": 0.373033,
                "note": "Pre-hardening baseline before enforcing strict feedback-only witness verification (C3), Well-Founded Stratified Fixed-Point closure (C4), and atomic interaction-group truncation (C6).",
            },
            "v4_action2_global_grace_and_ep1_efficiency_rejected": {
                "retained_in_code": False,
                "macro_normalized_reward_mean": 0.419152,
                "database_exploration_total_reward": 20.9332,
                "database_exploration_normalized_reward": 0.4468,
                "database_exploration_positive_reward_rate_pct": 77.5,
                "sales_prediction_total_reward": 10.902,
                "sales_prediction_normalized_reward": 0.8285,
                "ledger_total_usd": 7.7918,
            },
            "v5_p0_strict_provenance_and_wfs_closure_frozen_fc168294": {
                "retained_in_code": True,
                "frozen_eval_commit": "fc16829476254565cf1906d769cfb76c7a4f54cf",
                "macro_normalized_reward_mean": round(statistics.mean(macro_nrew["smash_cl_disc"]), 6),
                "macro_normalized_gain_mean": round(statistics.mean(macro_ngain["smash_cl_disc"]), 6),
                "highlights": [
                    "cohort_studies reaches +0.0142 raw total reward (+0.0335 normalized reward against official GPT-5.4 stateless reference -0.0977 with denominator 3.3418, up from -0.0178 in v3 and -0.0498 in v1; normalized gain vs paired DeepSeek-Flash stateless +0.4380 is -0.1274) via interaction-group-atomic truncation ([query, action, FEEDBACK]) and zero unsupervised Reflector calls.",
                    "sales_prediction reaches 10.9853 total reward (+0.8415 normalized reward, 11W/1L/0T vs ICL, +43.21 pp over ICL, +1.44 pp over legacy SMASH-CL) while compacting active D nodes from 31 to 23 (-25.8%) and Step-0 context to 29.6 kB.",
                    "database_exploration reaches 26/40 (65.0%) positive-reward outcomes (15.6000 total / +0.2921 normalized reward vs ICL 19/40 / 15.4666 / +0.2882 and legacy SMASH-CL 25/40 / 17.7333 / +0.3540; full post-changepoint ep21..40 positive rate is 14/20 [70.0%] vs ICL 8/20 [40.0%], with 12/14 [85.7%] on ep27..40). Subsequent offline contract fixes after fc168294 suppress stale pre-changepoint imperatives across inline/watchdog, bind witness quotes atomically, and prevent composite union-size corroboration inflation without altering frozen historical scores.",
                ],
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--out", type=Path, default=OUT_REPORT_PATH)
    args = ap.parse_args()

    per_item = json.loads(PER_ITEM_PATH.read_text(encoding="utf-8"))
    disc_by_task = extract_disc_task_outcomes(args.runs_root, CORE_3ENV_TASKS)
    ledger_summary = summarize_ledger(args.runs_root / "ledger.jsonl")
    report = compute_paired_3env_report(
        per_item=per_item,
        disc_by_task=disc_by_task,
        tasks=list(CORE_3ENV_TASKS),
        ledger_summary=ledger_summary,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    m = report["macro_3env_summary"]
    print("=== CL-Bench 3-Env Live Discriminative Evaluation Summary ===")
    print(
        f"Macro Normalized Reward: ICL={m['icl_normalized_reward_mean']:.4f} | "
        f"SMASH-CL(old)={m['smash_cl_normalized_reward_mean']:.4f} | "
        f"SMASH-CL-Disc(#43)={m['smash_cl_disc_normalized_reward_mean']:.4f} "
        f"(vs ICL {m['delta_normalized_reward_vs_icl']:+.4f}, vs old SMASH-CL {m['delta_normalized_reward_vs_smash_cl']:+.4f})"
    )
    for t, tr in report["per_task"].items():
        hg = tr["smash_cl_disc"]["hypergraph_stats"]
        print(
            f"  {t:22s}: ICL={tr['icl']['normalized_reward']:+.4f} (tot={tr['icl']['total_reward']:.3f}) | "
            f"Old={tr['smash_cl']['normalized_reward']:+.4f} (tot={tr['smash_cl']['total_reward']:.3f}) | "
            f"Disc={tr['smash_cl_disc']['normalized_reward']:+.4f} (tot={tr['smash_cl_disc']['total_reward']:.3f}) | "
            f"W/L/T vs ICL={tr['paired_vs_icl']['wins']}/{tr['paired_vs_icl']['losses']}/{tr['paired_vs_icl']['ties']} | "
            f"D_active={hg['draft_active']} sup={hg['superseded']} demoted={hg['demoted_low_yield']} step0={tr['smash_cl_disc']['step0_mean_chars']:.0f}B"
        )
    print(f"Ledger: calls={ledger_summary['calls']} errors={ledger_summary['errors']} spend=${ledger_summary['total_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
