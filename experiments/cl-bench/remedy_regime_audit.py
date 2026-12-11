#!/usr/bin/env python3
"""Post-hoc `$0` deterministic boundary-remedy audit for CL-Bench (`experiments/cl-bench/`).

Quantifies the two Section 6 architectural remedies for SMASH-CL's disclosed CL-Bench boundaries
without modifying `smash_cl.py` or confirmatory `reports/cl_bench_summary.json`:

  1. Single-Window Byte/Token-Thresholded Full-Log Passthrough (`tok(M0) <= tau_tok` / pre-truncation):
     - Audits all 6 CL-Bench environments by full-log `ICL` context-token footprint and `has_truncated`
       flag (`runs/cl-bench-hypergraph/upstream/results/*/traces/*/artifacts/run_0000/artifacts.json`),
       paired with committed per-instance rewards in `reports/per_item_grades.json`.
     - Evaluates deterministic thresholded passthrough (inline verbatim `M0` while cumulative raw
       history stays below `tau_tok = 110,000` tokens or before context-window truncation, switching
       to `H = (M0, E, D)` closure upon multi-horizon overflow) with 10,000-draw paired cluster bootstrap.

  2. Sliding Recency-Decay Window (`W` episodes) on Non-Stationary 120-Hand `exploitable_poker`:
     - Audits the 5 unannounced opponent-archetype stages (`stage0: calling_station` -> `stage1:
       loose_aggressive` -> `stage2: calling_station` -> `stage3: fit_or_fold` -> `stage4: loose_aggressive`)
       from committed `reports/per_item_grades.json` and the 422-node `SMASH-CL` hypergraph / 103-episode
       `block_log`.
     - Measures exact cross-opponent stale-rule contamination in `Cl_T` (`33.54%` across `84/84`
       post-switch episodes without decay) and replays sliding recency-decay windows `W in {12, 8, 5}`,
       showing cross-opponent contamination after the `W`-episode adaptation window drops to `< 1%`
       (`0.73%` at `W = 8`).
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUMMARY_PATH = HERE / "reports" / "cl_bench_summary.json"
PER_ITEM_PATH = HERE / "reports" / "per_item_grades.json"
REPORT_PATH = HERE / "reports" / "cl_bench_remedy_summary.json"

RUNS_RESULTS_DIR = ROOT / "runs" / "cl-bench-hypergraph" / "upstream" / "results"
POKER_TRACE_ID = "2026-12-10T04-47-16.064822Z"

# Verified ICL full-log context token counts and truncation flags from `runs/cl-bench-hypergraph/`;
# re-verified byte-for-byte against `RUNS_RESULTS_DIR` whenever `runs/` is present on disk.
PINNED_ICL_CONTEXT_FOOTPRINT = {
    "database_exploration": {"context_tokens": 61779, "has_truncated": False},
    "exploitable_poker": {"context_tokens": 95589, "has_truncated": False},
    "blind_spectrum_monitoring": {"context_tokens": 109226, "has_truncated": False},
    "codebase_adaptation": {"context_tokens": 125636, "has_truncated": False},
    "sales_prediction": {"context_tokens": 125933, "has_truncated": True},
    "cohort_studies": {"context_tokens": 126245, "has_truncated": True},
}

POKER_STAGE_START = {
    "stage0": 0,
    "stage1": 20,
    "stage2": 50,
    "stage3": 60,
    "stage4": 95,
}


def _last_anchor_ep(node: dict) -> int:
    eps = [int(node["source_ep"])]
    for a in node.get("anchors") or []:
        if isinstance(a, dict):
            eps.append(int(a.get("episode_id") or a.get("ep") or node["source_ep"]))
        elif isinstance(a, (list, tuple)) and a:
            eps.append(int(a[0]))
        elif isinstance(a, int):
            eps.append(a)
    return max(eps)


def _verify_and_extract_runs_telemetry(poker_items: list[dict]) -> dict | None:
    """When `runs/cl-bench-hypergraph/` exists, verify pinned footprints & compute exact hypergraph decay."""
    if not RUNS_RESULTS_DIR.exists():
        return None

    # 1. Verify ICL context_tokens and has_truncated across all 6 tasks
    for task, expected in PINNED_ICL_CONTEXT_FOOTPRINT.items():
        tdir = RUNS_RESULTS_DIR / task / "traces"
        found_icl = None
        for tr in sorted(tdir.iterdir()):
            mf = tr / "artifacts" / "run_0000" / "manifest.json"
            af = tr / "artifacts" / "run_0000" / "artifacts.json"
            if mf.exists() and af.exists():
                m_obj = json.loads(mf.read_text(encoding="utf-8"))
                if m_obj.get("artifact_type") == "icl":
                    found_icl = json.loads(af.read_text(encoding="utf-8"))
        assert found_icl is not None, f"missing ICL artifact for {task}"
        assert int(found_icl["context_tokens"]) == expected["context_tokens"], (
            f"{task} context_tokens mismatch: {found_icl['context_tokens']} vs {expected['context_tokens']}"
        )
        assert bool(found_icl["has_truncated"]) == expected["has_truncated"], (
            f"{task} has_truncated mismatch: {found_icl['has_truncated']} vs {expected['has_truncated']}"
        )

    # 2. Compute exact cross-opponent hypergraph contamination under W in {None, 12, 8, 5}
    poker_af = (
        RUNS_RESULTS_DIR
        / "exploitable_poker"
        / "traces"
        / POKER_TRACE_ID
        / "artifacts"
        / "run_0000"
        / "artifacts.json"
    )
    a_smash = json.loads(poker_af.read_text(encoding="utf-8"))
    ep_to_inst = {1: 0}
    for b in a_smash["block_log"]:
        ep_to_inst[int(b["episode_id"])] = int(b["instance_index"])

    inst_meta = {
        int(it["instance_index"]): (
            it["id"].split(":")[1],
            it["id"].split(":")[3].split("_")[0],
        )
        for it in poker_items
    }
    by_id = {n["node_id"]: n for n in a_smash["hypergraph"]["nodes"]}

    decay_curves: dict[str, dict] = {}
    for w_val in (None, 12, 8, 5):
        key = "no_decay" if w_val is None else f"window_{w_val}"
        post_eps = 0
        contam_eps = 0
        tot_nodes = 0
        cross_opp_nodes = 0
        steady_tot_nodes = 0
        steady_cross_opp_nodes = 0

        for b in a_smash["block_log"]:
            ep_now = int(b["episode_id"])
            inst_now = int(b["instance_index"])
            cur_opp, cur_stage = inst_meta[inst_now]
            if cur_stage == "stage0":
                continue
            post_eps += 1
            in_steady = (inst_now - POKER_STAGE_START[cur_stage]) >= (w_val or 0)
            if w_val is None:
                d_ids = list(b["d_node_ids"])
            else:
                d_ids = [nid for nid in b["d_node_ids"] if (ep_now - _last_anchor_ep(by_id[nid])) <= w_val]
            tot_nodes += len(d_ids)
            bad = sum(
                1
                for nid in d_ids
                if inst_meta[ep_to_inst.get(int(by_id[nid]["source_ep"]), max(0, int(by_id[nid]["source_ep"]) - 1))][0]
                != cur_opp
            )
            cross_opp_nodes += bad
            if bad > 0:
                contam_eps += 1
            if in_steady:
                steady_tot_nodes += len(d_ids)
                steady_cross_opp_nodes += bad

        decay_curves[key] = {
            "window_episodes": w_val,
            "post_switch_episodes": post_eps,
            "contaminated_episodes": contam_eps,
            "contaminated_episode_rate_pct": round(contam_eps / max(1, post_eps) * 100.0, 2),
            "delivered_d_nodes_post_switch": tot_nodes,
            "cross_opponent_d_nodes_post_switch": cross_opp_nodes,
            "cross_opponent_node_rate_pct": round(cross_opp_nodes / max(1, tot_nodes) * 100.0, 2),
            "post_warmup_delivered_d_nodes": steady_tot_nodes,
            "post_warmup_cross_opponent_d_nodes": steady_cross_opp_nodes,
            "post_warmup_cross_opponent_rate_pct": round(
                steady_cross_opp_nodes / max(1, steady_tot_nodes) * 100.0, 2
            ),
        }

    return {
        "hypergraph_total_nodes": len(a_smash["hypergraph"]["nodes"]),
        "hypergraph_verified_nodes": int(a_smash["closure_counts"]["verified"]),
        "hypergraph_corrects_edges": int(a_smash["closure_counts"]["corrects"]),
        "decay_replay": decay_curves,
    }


def _bootstrap_macro_diff_ci(
    per_item: dict,
    policy_arm_by_task: dict[str, str],
    baseline_arm: str = "icl",
    n_boot: int = 10000,
    seed: int = 20261210,
) -> dict:
    """Paired within-task instance bootstrap 95% CI for macro normalized_reward delta vs `baseline_arm`."""
    rng = random.Random(seed)
    tasks = sorted(per_item["splits"].keys())

    obs_pol = []
    obs_base = []
    task_rows = {}
    for t in tasks:
        sp = per_item["splits"][t]
        ref = float(sp["reference_total"])
        g54 = float(sp["g54_stateless_baseline_total"])
        denom = ref - g54
        items = sp["items"]
        arm_p = policy_arm_by_task[t]
        p_vals = [float(it["grades"][arm_p]["reward"]) for it in items]
        b_vals = [float(it["grades"][baseline_arm]["reward"]) for it in items]
        task_rows[t] = (denom, g54, p_vals, b_vals)
        obs_pol.append((sum(p_vals) - g54) / denom)
        obs_base.append((sum(b_vals) - g54) / denom)

    pol_mean = sum(obs_pol) / len(tasks)
    base_mean = sum(obs_base) / len(tasks)
    diff_obs = pol_mean - base_mean

    diffs = []
    for _ in range(n_boot):
        d_acc = 0.0
        for t in tasks:
            denom, g54, p_vals, b_vals = task_rows[t]
            n = len(p_vals)
            idxs = [rng.randrange(n) for _ in range(n)]
            p_tot = sum(p_vals[i] for i in idxs)
            b_tot = sum(b_vals[i] for i in idxs)
            d_acc += ((p_tot - g54) / denom) - ((b_tot - g54) / denom)
        diffs.append(d_acc / len(tasks))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return {
        "policy_normalized_reward_mean": round(pol_mean, 5),
        "icl_normalized_reward_mean": round(base_mean, 5),
        "delta_vs_icl": round(diff_obs, 5),
        "paired_bootstrap_ci95": [round(lo, 5), round(hi, 5)],
    }


def run_cl_remedy_audit() -> dict:
    cl_sum = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    per_item = json.loads(PER_ITEM_PATH.read_text(encoding="utf-8"))

    sys_by_name = {s["system"]: s for s in cl_sum["systems"]}
    icl_tasks = sys_by_name["icl"]["per_task"]
    smash_tasks = sys_by_name["smash_cl"]["per_task"]

    # 1. Per-environment context footprint & truncation table
    env_audit = {}
    for task, fp in sorted(PINNED_ICL_CONTEXT_FOOTPRINT.items(), key=lambda kv: kv[1]["context_tokens"]):
        env_audit[task] = {
            "n_instances": int(icl_tasks[task]["n_instances"]),
            "icl_context_tokens": fp["context_tokens"],
            "icl_has_truncated": fp["has_truncated"],
            "icl_normalized_reward": round(float(icl_tasks[task]["normalized_reward"]), 5),
            "smash_cl_normalized_reward": round(float(smash_tasks[task]["normalized_reward"]), 5),
            "delta_smash_minus_icl": round(
                float(smash_tasks[task]["normalized_reward"]) - float(icl_tasks[task]["normalized_reward"]), 5
            ),
        }

    # Evaluate two transparent, zero-parameter/single-threshold passthrough policies:
    # Policy A (`tau_tok = 110_000` tokens: inline raw M0 when <= 110K tokens, SMASH-CL above 110K)
    pol_110k = {
        t: ("icl" if fp["context_tokens"] <= 110_000 else "smash_cl")
        for t, fp in PINNED_ICL_CONTEXT_FOOTPRINT.items()
    }
    # Policy B (`overflow_triggered`: inline raw M0 until context window actually truncates, SMASH-CL on overflow)
    pol_overflow = {
        t: ("smash_cl" if fp["has_truncated"] else "icl")
        for t, fp in PINNED_ICL_CONTEXT_FOOTPRINT.items()
    }

    # 2. Per-stage non-stationary opponent breakdown on `exploitable_poker`
    poker_items = per_item["splits"]["exploitable_poker"]["items"]
    stages_summary = []
    for st in ("stage0", "stage1", "stage2", "stage3", "stage4"):
        sub = [it for it in poker_items if f":{st}_" in it["id"]]
        opp = sub[0]["id"].split(":")[1]
        stages_summary.append(
            {
                "stage": st,
                "opponent_archetype": opp,
                "n_hands": len(sub),
                "stateless_total_reward": round(sum(float(it["grades"]["stateless"]["reward"]) for it in sub), 2),
                "icl_total_reward": round(sum(float(it["grades"]["icl"]["reward"]) for it in sub), 2),
                "smash_cl_total_reward": round(sum(float(it["grades"]["smash_cl"]["reward"]) for it in sub), 2),
            }
        )

    runs_tele = _verify_and_extract_runs_telemetry(poker_items)
    if runs_tele is None and REPORT_PATH.exists():
        # Preserve verified hypergraph decay curves when re-executed in a clean clone without `runs/`
        prev = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        runs_tele = prev.get("exploitable_poker_non_stationary_audit", {}).get("hypergraph_contamination_and_decay")

    assert runs_tele is not None, "runs/cl-bench-hypergraph required for initial telemetry extraction"

    report = {
        "schema_version": "smash.cl_bench_remedy_audit.v1",
        "study_type": "post_hoc_deterministic_boundary_remedy_audit",
        "preserves_confirmatory_cl_bench_report": True,
        "write_time_llm_cost_usd": 0.0,
        "confirmatory_macro_6_tasks": {
            "icl_normalized_reward_mean": round(float(sys_by_name["icl"]["normalized_reward_mean"]), 5),
            "smash_cl_normalized_reward_mean": round(float(sys_by_name["smash_cl"]["normalized_reward_mean"]), 5),
            "delta_vs_icl": round(
                float(sys_by_name["smash_cl"]["normalized_reward_mean"])
                - float(sys_by_name["icl"]["normalized_reward_mean"]),
                5,
            ),
        },
        "environment_context_and_truncation_audit": env_audit,
        "thresholded_passthrough_policies": {
            "token_threshold_110k": {
                "rule": "inline raw M0 when cumulative history <= 110,000 tokens; switch to SMASH-CL H=(M0,E,D) above 110,000 tokens",
                "routed_arm_by_task": pol_110k,
                **_bootstrap_macro_diff_ci(per_item, pol_110k),
            },
            "overflow_triggered_passthrough": {
                "rule": "inline raw M0 while entire session fits un-truncated in context window (has_truncated == False); switch to SMASH-CL upon window truncation",
                "routed_arm_by_task": pol_overflow,
                **_bootstrap_macro_diff_ci(per_item, pol_overflow),
            },
        },
        "exploitable_poker_non_stationary_audit": {
            "n_hands_total": len(poker_items),
            "n_unannounced_regime_switches": 4,
            "per_stage_rewards": stages_summary,
            "hypergraph_contamination_and_decay": runs_tele,
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    out = run_cl_remedy_audit()
    print(json.dumps(out, indent=2))
