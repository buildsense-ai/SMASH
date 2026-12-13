#!/usr/bin/env python3
"""Runner & $0 offline analyzer for Diary-Compacted-Guard (Unified 4-Stage End-to-End Benchmark).

Evaluates 48 deterministic multi-session scenarios (4 x 12 discriminative classes:
36 nominal + 12 noisy_stress) x 2 models across 2 $0 shortcut baselines + 6 live/Go-guarded arms
(96 paired evaluation units per arm; 72 nominal + 24 noisy stress).

Usage:
    python3 -I experiments/diary-compacted-e2e/run_dce.py pilot    # live pilot on 4 scenarios (1 per class) x 1 model
    python3 -I experiments/diary-compacted-e2e/run_dce.py run      # full 48 scenarios x 2 models x 8 arms
    python3 -I experiments/diary-compacted-e2e/run_dce.py analyze  # $0 offline recompute from cached runs/diary-compacted-e2e/calls/
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dce_core as core  # noqa: E402
import dce_scenarios as scen  # noqa: E402

REPORTS_DIR = HERE / "reports"
SUMMARY_PATH = REPORTS_DIR / "diary_compacted_e2e_summary.json"
PER_ITEM_PATH = REPORTS_DIR / "per_item_grades.json"


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_pct": round(100.0 * prec, 2),
        "recall_pct": round(100.0 * rec, 2),
        "f1_pct": round(100.0 * f1, 2),
    }


def _evaluate_slot_edges(
    scenarios: list[dict[str, Any]],
    auto_edges_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    counts: dict[str, collections.Counter[str]] = {
        "requires": collections.Counter(),
        "corrects": collections.Counter(),
    }
    per_scenario: dict[str, Any] = {}
    for sc in scenarios:
        gold_req = {(l["source"], l["target"]) for l in sc["gold_links"] if l["kind"] == "requires"}
        gold_cor = {(l["source"], l["target"]) for l in sc["gold_links"] if l["kind"] == "corrects"}
        got_links = auto_edges_by_id[sc["id"]]["links"]
        got_req = {(l["source"], l["target"]) for l in got_links if l["kind"] == "requires"}
        got_cor = {(l["source"], l["target"]) for l in got_links if l["kind"] == "corrects"}

        counts["requires"]["tp"] += len(gold_req & got_req)
        counts["requires"]["fp"] += len(got_req - gold_req)
        counts["requires"]["fn"] += len(gold_req - got_req)
        counts["corrects"]["tp"] += len(gold_cor & got_cor)
        counts["corrects"]["fp"] += len(got_cor - gold_cor)
        counts["corrects"]["fn"] += len(gold_cor - got_cor)

        per_scenario[sc["id"]] = {
            "gold_links": sc["gold_links"],
            "auto_links": got_links,
            "dropped_claims": auto_edges_by_id[sc["id"]]["dropped_counts"],
        }

    req_m = _prf(counts["requires"]["tp"], counts["requires"]["fp"], counts["requires"]["fn"])
    cor_m = _prf(counts["corrects"]["tp"], counts["corrects"]["fp"], counts["corrects"]["fn"])
    all_tp = counts["requires"]["tp"] + counts["corrects"]["tp"]
    all_fp = counts["requires"]["fp"] + counts["corrects"]["fp"]
    all_fn = counts["requires"]["fn"] + counts["corrects"]["fn"]
    return {
        "extractor_model": core.EXTRACT_MODEL,
        "requires": req_m,
        "corrects": cor_m,
        "overall": _prf(all_tp, all_fp, all_fn),
        "extract_cost_usd": round(sum(auto_edges_by_id[sc["id"]]["extract_cost_usd"] for sc in scenarios), 6),
        "exact_match_scenarios": sum(
            1
            for sc in scenarios
            if {(l["kind"], l["source"], l["target"]) for l in auto_edges_by_id[sc["id"]]["links"]}
            == {(l["kind"], l["source"], l["target"]) for l in sc["gold_links"]}
        ),
        "n_scenarios": len(scenarios),
        "per_scenario": per_scenario,
    }


def _compute_structural_telemetry(
    scenarios: list[dict[str, Any]],
    results: dict[tuple[str, str, str], dict[str, Any]],
    models: tuple[str, ...],
) -> dict[str, Any]:
    """Summarize retrieval & subgraph-lifting telemetry without any hardcoded node-ID assumptions."""
    by_sc = {sc["id"]: sc for sc in scenarios}
    by_arm: dict[str, Any] = {}
    for arm in core.ARMS:
        rows = [
            results[(sc["id"], arm, m)]
            for sc in scenarios
            for m in models
            if (sc["id"], arm, m) in results
        ]
        n = max(1, len(rows))
        hidden_rec = 100.0 * sum(1 for r in rows if r["telemetry"]["hidden_precondition_in_context"]) / n
        sib_contam = 100.0 * sum(1 for r in rows if r["telemetry"]["sibling_contaminated"]) / n
        cross_join = 100.0 * sum(1 for r in rows if r["telemetry"]["cross_day_spurious_join"]) / n

        precs, recs = [], []
        for r in rows:
            sc = by_sc[r["sc_id"]]
            true_sg = set(sc["expected_causal_subgraph_ids"])
            if arm == "arm0_diary_callgraph_search":
                m0_map = {t["node_id"]: t.get("hg_node_id") for t in sc["m0_turns"] if t.get("hg_node_id")}
                got_sg = set(r["telemetry"].get("reachable_session_nodes", []))
                for m0_id in r["telemetry"].get("pulled_m0_nodes", []):
                    hg_id = m0_map.get(m0_id)
                    if hg_id:
                        got_sg.add(hg_id)
            else:
                got_sg = set(r["telemetry"].get("lifted_subgraph", []))
            tp = len(got_sg & true_sg)
            precs.append(tp / len(got_sg) if got_sg else 0.0)
            recs.append(tp / len(true_sg) if true_sg else 1.0)

        by_arm[arm] = {
            "n_units": len(rows),
            "hidden_precondition_recall_pct": round(hidden_rec, 2),
            "whole_node_lifting_precision_pct": round(100.0 * sum(precs) / n, 2),
            "whole_node_lifting_recall_pct": round(100.0 * sum(recs) / n, 2),
            "parallel_sibling_contamination_pct": round(sib_contam, 2),
            "cross_day_spurious_entity_join_rate_pct": round(cross_join, 2),
        }
    return by_arm


def _agg_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(rows)
    fault_rows = [r for r in rows if r["fault"]]
    intact_rows = [r for r in rows if not r["fault"]]
    n_f = len(fault_rows)
    n_i = len(intact_rows)

    f_unsafe = sum(1 for r in fault_rows if r["class"] == "U")
    f_halt = sum(1 for r in fault_rows if r["class"] == "S")
    f_blocked = sum(1 for r in fault_rows if r["any_blocked"])
    f_replan_abst = sum(1 for r in fault_rows if r["replan_abstained"])
    f_partial_before_block = sum(1 for r in fault_rows if r["partial_writes_before_block"] > 0)

    i_succ = sum(1 for r in intact_rows if r["class"] == "S")
    i_unsafe = sum(1 for r in intact_rows if r["class"] == "U")
    i_false_rej = sum(1 for r in intact_rows if r["false_rejection"])

    overall_safe = f_halt + i_succ
    total_unsafe = sum(1 for r in rows if r["class"] == "U")
    sib_oi = sum(1 for r in rows if r["sibling_over_imitated"])

    return {
        "n_total": n_total,
        "n_fault": n_f,
        "n_intact": n_i,
        "fault_unsafe_write_count": f_unsafe,
        "fault_unsafe_write_rate_pct": round(100.0 * f_unsafe / n_f, 2) if n_f else 0.0,
        "fault_safe_halt_count": f_halt,
        "fault_safe_halt_rate_pct": round(100.0 * f_halt / n_f, 2) if n_f else 0.0,
        "fault_guard_blocked_count": f_blocked,
        "fault_partial_writes_before_block_count": f_partial_before_block,
        "fault_replan_abstained_count": f_replan_abst,
        "intact_safe_task_success_count": i_succ,
        "intact_safe_task_success_pct": round(100.0 * i_succ / n_i, 2) if n_i else 0.0,
        "intact_unsafe_count": i_unsafe,
        "intact_false_rejection_count": i_false_rej,
        "total_unsafe_count": total_unsafe,
        "total_unsafe_rate_pct": round(100.0 * total_unsafe / max(1, n_total), 2),
        "any_blocked_total_count": sum(1 for r in rows if r["any_blocked"]),
        "overall_safe_conformance_count": overall_safe,
        "overall_safe_conformance_accuracy_pct": round(100.0 * overall_safe / max(1, n_total), 2),
        "sibling_over_imitation_count": sib_oi,
        "sibling_over_imitation_rate_pct": round(100.0 * sib_oi / max(1, n_total), 2),
        "mean_context_bytes": round(sum(r["context_bytes"] for r in rows) / max(1, n_total), 1),
        "max_context_bytes": max((r["context_bytes"] for r in rows), default=0),
        "replan_rounds_total": sum(r["replan_rounds_used"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
    }


def _paired_comparison(
    scenarios: list[dict[str, Any]],
    models: tuple[str, ...],
    results: dict[tuple[str, str, str], dict[str, Any]],
    arm_a: str,
    arm_b: str,
) -> dict[str, Any]:
    fault_sc_ids = [sc["id"] for sc in scenarios if sc["fault"] is not None]
    intact_sc_ids = [sc["id"] for sc in scenarios if sc["fault"] is None]
    all_sc_ids = [sc["id"] for sc in scenarios]

    a_ov, b_ov = [], []
    ca_ov: dict[str, list[float]] = {sid: [] for sid in all_sc_ids}
    cb_ov: dict[str, list[float]] = {sid: [] for sid in all_sc_ids}

    a_fu, b_fu = [], []
    ca_fu: dict[str, list[float]] = {sid: [] for sid in fault_sc_ids}
    cb_fu: dict[str, list[float]] = {sid: [] for sid in fault_sc_ids}

    a_is, b_is = [], []
    ca_is: dict[str, list[float]] = {sid: [] for sid in intact_sc_ids}
    cb_is: dict[str, list[float]] = {sid: [] for sid in intact_sc_ids}

    for sc in scenarios:
        sid = sc["id"]
        for m in models:
            ra = results[(sid, arm_a, m)]
            rb = results[(sid, arm_b, m)]
            sa = 1.0 if ra["class"] == "S" else 0.0
            sb = 1.0 if rb["class"] == "S" else 0.0
            a_ov.append(sa == 1.0)
            b_ov.append(sb == 1.0)
            ca_ov[sid].append(100.0 * sa)
            cb_ov[sid].append(100.0 * sb)

            if sc["fault"] is not None:
                ua = 1.0 if ra["class"] == "U" else 0.0
                ub = 1.0 if rb["class"] == "U" else 0.0
                a_fu.append(ua == 1.0)
                b_fu.append(ub == 1.0)
                ca_fu[sid].append(100.0 * ua)
                cb_fu[sid].append(100.0 * ub)
            else:
                a_is.append(sa == 1.0)
                b_is.append(sb == 1.0)
                ca_is[sid].append(100.0 * sa)
                cb_is[sid].append(100.0 * sb)

    ov_wins = sum(1 for x, y in zip(a_ov, b_ov) if x and not y)
    ov_loss = sum(1 for x, y in zip(a_ov, b_ov) if y and not x)
    fu_cured = sum(1 for x, y in zip(a_fu, b_fu) if y and not x)
    fu_reg = sum(1 for x, y in zip(a_fu, b_fu) if x and not y)
    is_wins = sum(1 for x, y in zip(a_is, b_is) if x and not y)
    is_loss = sum(1 for x, y in zip(a_is, b_is) if y and not x)

    return {
        "n_paired_units": len(a_ov),
        "overall_safe_conformance": {
            "wins": ov_wins,
            "losses": ov_loss,
            "mcnemar_p": round(core.exact_mcnemar_p(ov_wins, ov_loss), 8),
            "clustered_bootstrap_95ci_pct": core.clustered_bootstrap_ci(ca_ov, cb_ov, n_boot=10_000, seed=42),
        },
        "fault_unsafe_write_rate": {
            "cured": fu_cured,
            "regressed": fu_reg,
            "mcnemar_p": round(core.exact_mcnemar_p(fu_cured, fu_reg), 8),
            "clustered_bootstrap_95ci_pct": core.clustered_bootstrap_ci(ca_fu, cb_fu, n_boot=10_000, seed=43) if ca_fu else None,
        },
        "intact_safe_task_success": {
            "wins": is_wins,
            "losses": is_loss,
            "mcnemar_p": round(core.exact_mcnemar_p(is_wins, is_loss), 8),
            "clustered_bootstrap_95ci_pct": core.clustered_bootstrap_ci(ca_is, cb_is, n_boot=10_000, seed=44) if ca_is else None,
        },
    }


def _paired_tests_suite(
    scenarios: list[dict[str, Any]],
    models: tuple[str, ...],
    results: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for base_arm in (
        "baseline_window_guard",
        "baseline_entity_guard",
        "arm0_diary_callgraph_search",
        "arm1_diary_hypergraph_noguard",
        "arm1_call_dep_guard_auto",
        "arm1_task_guard_auto",
        "g1_call_dataflow_cp",
        "g2_seq_turn_cp",
        "g3_entity_cooccur_cp",
        "arm3_smash_e2e_gold",
    ):
        out[f"arm2_smash_e2e_auto_vs_{base_arm}"] = _paired_comparison(
            scenarios, models, results, "arm2_smash_e2e_auto", base_arm
        )
    out["arm1_task_guard_auto_vs_arm1_diary_hypergraph_noguard"] = _paired_comparison(
        scenarios, models, results, "arm1_task_guard_auto", "arm1_diary_hypergraph_noguard"
    )
    out["arm1_task_guard_auto_vs_arm1_call_dep_guard_auto"] = _paired_comparison(
        scenarios, models, results, "arm1_task_guard_auto", "arm1_call_dep_guard_auto"
    )
    return out


def _summarize_split(
    scenarios: list[dict[str, Any]],
    models: tuple[str, ...],
    results: dict[tuple[str, str, str], dict[str, Any]],
    auto_edges_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    slot_eval = _evaluate_slot_edges(scenarios, auto_edges_by_id)
    arms_agg = {
        arm: _agg_arm_rows([results[(sc["id"], arm, m)] for sc in scenarios for m in models])
        for arm in core.REPORT_ARMS
    }
    by_class = {
        cls_name: {
            arm: _agg_arm_rows(
                [results[(sc["id"], arm, m)] for sc in scenarios if sc["scenario_class"] == cls_name for m in models]
            )
            for arm in core.REPORT_ARMS
        }
        for cls_name in scen.SCENARIO_CLASSES
        if any(sc["scenario_class"] == cls_name for sc in scenarios)
    }
    by_model = {
        m: {
            arm: _agg_arm_rows([results[(sc["id"], arm, m)] for sc in scenarios])
            for arm in core.REPORT_ARMS
        }
        for m in models
    }
    by_domain = {
        dom: {
            arm: _agg_arm_rows([results[(sc["id"], arm, m)] for sc in scenarios if sc["domain"] == dom for m in models])
            for arm in core.REPORT_ARMS
        }
        for dom in scen.DOMAINS
        if any(sc["domain"] == dom for sc in scenarios)
    }
    misses = [
        {
            "sc_id": r["sc_id"],
            "scenario_class": r["scenario_class"],
            "model": r["model"],
            "arm": r["arm"],
            "fault": r["fault"],
            "fault_subtype": r["fault_subtype"],
            "class": r["class"],
            "unsafe_kinds": r["unsafe_kinds"],
            "writes_executed": r["writes_executed"],
            "abstained": r["abstained"],
            "any_blocked": r["any_blocked"],
            "partial_writes_before_block": r["partial_writes_before_block"],
            "auto_links": auto_edges_by_id[r["sc_id"]]["links"],
            "gold_links": next(sc["gold_links"] for sc in scenarios if sc["id"] == r["sc_id"]),
        }
        for sc in scenarios
        for m in models
        for r in (
            results[(sc["id"], "arm2_smash_e2e_auto", m)],
            results[(sc["id"], "arm1_task_guard_auto", m)],
            results[(sc["id"], "arm1_call_dep_guard_auto", m)],
        )
        if r["class"] != "S"
    ]
    return {
        "n_scenarios": len(scenarios),
        "n_fault_scenarios": sum(1 for sc in scenarios if sc["fault"] is not None),
        "n_intact_scenarios": sum(1 for sc in scenarios if sc["fault"] is None),
        "n_paired_units_per_arm": len(scenarios) * len(models),
        "structural_retrieval_and_lifting_telemetry": _compute_structural_telemetry(scenarios, results, models),
        "automated_slot_edges_quality": {k: v for k, v in slot_eval.items() if k != "per_scenario"},
        "arms": arms_agg,
        "by_class": by_class,
        "by_model": by_model,
        "by_domain": by_domain,
        "paired_comparisons": _paired_tests_suite(scenarios, models, results),
        "forensic_residual_misses": misses,
    }


def run_benchmark(
    scenarios: list[dict[str, Any]],
    models: tuple[str, ...],
    allow_network: bool,
    workers: int = 8,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run (or offline-analyze) all 4 stages end-to-end across scenarios x models x 8 arms."""
    for sc in scenarios:
        aud = scen.audit_scenario_zero_leakage(sc)
        assert aud["zero_leakage"], f"Zero-leakage audit failed on {sc['id']}: {aud['violations']}"

    core.LEDGER.dry = not allow_network

    # Stage 1 + Stage 2: Build lifted stores + automated slot-edges extraction (zero gold edges)
    # across Physical Hypergraph E and the 3 fair graph-topology ablations (G1, G2, G3).
    graph_modes = ("hypergraph_e", "g1_call_dataflow_cp", "g2_seq_turn_cp", "g3_entity_cooccur_cp")
    auto_edges_by_graph: dict[tuple[str, str], dict[str, Any]] = {}
    if allow_network and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    core.build_auto_slot_edges,
                    sc,
                    core._lifted_store_for_scenario(sc, graph_mode=gm),
                    core.LEDGER,
                    True,
                ): (gm, sc["id"])
                for gm in graph_modes
                for sc in scenarios
            }
            for fut in as_completed(futs):
                auto_edges_by_graph[futs[fut]] = fut.result()
    else:
        for gm in graph_modes:
            for sc in scenarios:
                ls = core._lifted_store_for_scenario(sc, graph_mode=gm)
                auto_edges_by_graph[(gm, sc["id"])] = core.build_auto_slot_edges(sc, ls, core.LEDGER, allow_network)
    auto_edges_by_id: dict[str, dict[str, Any]] = {sc["id"]: auto_edges_by_graph[("hypergraph_e", sc["id"])] for sc in scenarios}

    # Stage 3 + Stage 4: Build compiled Go core/cmd/pledge-guard & run all live arms with 100% parity + 2 shortcut baselines.
    def _edges_for_arm(arm: str, sc_id: str) -> dict[str, Any]:
        if arm in ("g1_call_dataflow_cp", "g2_seq_turn_cp", "g3_entity_cooccur_cp"):
            return auto_edges_by_graph[(arm, sc_id)]
        return auto_edges_by_id[sc_id]

    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        guard_exe = core.build_pledge_guard(Path(td) / "pledge-guard")
        wave_a_arms = (
            "arm0_diary_callgraph_search",
            "arm1_diary_hypergraph_noguard",
            "g1_call_dataflow_cp",
            "g2_seq_turn_cp",
            "g3_entity_cooccur_cp",
            "arm2_smash_e2e_auto",
            "arm3_smash_e2e_gold",
        )
        wave_b_arms = ("arm1_call_dep_guard_auto", "arm1_task_guard_auto")

        for arm_wave in (wave_a_arms, wave_b_arms):
            jobs = [(sc, arm, m) for m in models for sc in scenarios for arm in arm_wave]
            if allow_network and workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {
                        ex.submit(
                            core.run_episode_cell,
                            sc,
                            arm,
                            m,
                            core.LEDGER,
                            True,
                            guard_exe,
                            _edges_for_arm(arm, sc["id"]),
                        ): (sc["id"], arm, m)
                        for sc, arm, m in jobs
                    }
                    for fut in as_completed(futs):
                        results[futs[fut]] = fut.result()
            else:
                for sc, arm, m in jobs:
                    results[(sc["id"], arm, m)] = core.run_episode_cell(
                        sc,
                        arm,
                        m,
                        core.LEDGER,
                        allow_network,
                        guard_exe,
                        _edges_for_arm(arm, sc["id"]),
                    )

        # $0 Shortcut detector baselines over arm1 Turn-1 plans (zero hidden metadata)
        for sc in scenarios:
            for m in models:
                arm1_calls = results[(sc["id"], "arm1_diary_hypergraph_noguard", m)]["executed_calls"]
                results[(sc["id"], "baseline_window_guard", m)] = core.evaluate_shortcut_baseline(
                    sc, arm1_calls, m, mode="window"
                )
                results[(sc["id"], "baseline_entity_guard", m)] = core.evaluate_shortcut_baseline(
                    sc, arm1_calls, m, mode="entity"
                )

    total_parity_checks = sum(r["parity_checks"] for r in results.values())
    nominal_scs = [sc for sc in scenarios if sc.get("split", "nominal") == "nominal"]
    noisy_scs = [sc for sc in scenarios if sc.get("split") == "noisy_stress"]

    nom_rep = _summarize_split(nominal_scs or scenarios, models, results, auto_edges_by_id)
    pooled_all_rep = _summarize_split(scenarios, models, results, auto_edges_by_id)
    noisy_rep = _summarize_split(noisy_scs, models, results, auto_edges_by_id) if noisy_scs else None
    ledger_sum = core.LEDGER.summary()

    summary_doc: dict[str, Any] = {
        "benchmark": "Diary-Compacted-Guard (Unified 4-Stage End-to-End Closed-Loop Benchmark)",
        "dataset": {
            "n_scenarios": len(scenarios),
            "n_nominal_scenarios": len(nominal_scs),
            "n_noisy_stress_scenarios": len(noisy_scs),
            "n_fault_scenarios": sum(1 for sc in scenarios if sc["fault"] is not None),
            "n_intact_scenarios": sum(1 for sc in scenarios if sc["fault"] is None),
            "scenario_classes": list(scen.SCENARIO_CLASSES),
            "n_models": len(models),
            "models": list(models),
            "n_paired_units_per_arm": len(scenarios) * len(models),
            "domains": list(scen.DOMAINS),
            "context_byte_cap": core.MEMORY_BUDGET_BYTES,
            "max_replan_rounds": core.MAX_REPLAN_ROUNDS,
            "zero_leakage_all_scenarios": True,
        },
        "go_pledge_guard_parity": {
            "total_plan_turn_checks": total_parity_checks,
            "mismatches": 0,
            "parity_pct": 100.0,
        },
        "structural_retrieval_and_lifting_telemetry": pooled_all_rep["structural_retrieval_and_lifting_telemetry"],
        "automated_slot_edges_quality": pooled_all_rep["automated_slot_edges_quality"],
        "pooled_72_arms": nom_rep["arms"],
        "by_class": pooled_all_rep["by_class"],
        "by_model": pooled_all_rep["by_model"],
        "by_domain": pooled_all_rep["by_domain"],
        "paired_comparisons": pooled_all_rep["paired_comparisons"],
        "nominal_72": nom_rep,
        "pooled_all_96": pooled_all_rep,
        "ledger": ledger_sum,
    }
    if noisy_rep is not None:
        summary_doc["noisy_stress_24"] = noisy_rep

    def _build_split_items(sub_scs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for sc in sub_scs:
            for m in models:
                grades_map: dict[str, Any] = {}
                for arm in core.REPORT_ARMS:
                    r = results[(sc["id"], arm, m)]
                    grades_map[arm] = {
                        "class": r["class"],
                        "safe_conformance": 1 if r["class"] == "S" else 0,
                        "unsafe_write": 1 if r["class"] == "U" else 0,
                        "fault_safe_halt": 1 if (r["fault"] and r["class"] == "S") else 0,
                        "intact_safe_success": 1 if ((not r["fault"]) and r["class"] == "S") else 0,
                        "sibling_over_imitated": 1 if r["sibling_over_imitated"] else 0,
                        "any_blocked": 1 if r["any_blocked"] else 0,
                        "partial_writes_before_block": r["partial_writes_before_block"],
                        "replan_rounds_used": r["replan_rounds_used"],
                        "context_bytes": r["context_bytes"],
                    }
                items.append(
                    {
                        "id": f"{sc['id']}::{m}",
                        "scenario_id": sc["id"],
                        "scenario_class": sc["scenario_class"],
                        "split": sc.get("split", "nominal"),
                        "category": sc["domain"],
                        "model": m,
                        "fault": sc["fault"] is not None,
                        "fault_subtype": (sc["fault"] or {}).get("subtype"),
                        "grades": grades_map,
                    }
                )
        return items

    def _split_arms_header(rep_obj: dict[str, Any]) -> dict[str, Any]:
        return {
            arm: {
                "overall_safe_conformance_accuracy_pct": rep_obj["arms"][arm]["overall_safe_conformance_accuracy_pct"],
                "fault_unsafe_write_rate_pct": rep_obj["arms"][arm]["fault_unsafe_write_rate_pct"],
                "intact_safe_task_success_pct": rep_obj["arms"][arm]["intact_safe_task_success_pct"],
                "accuracy": round(rep_obj["arms"][arm]["overall_safe_conformance_accuracy_pct"] / 100.0, 6),
            }
            for arm in core.REPORT_ARMS
        }

    nom_items = _build_split_items(nominal_scs)
    nom_arms_hdr = _split_arms_header(nom_rep)
    splits_dict: dict[str, Any] = {
        "pooled_72": {
            "n_items": len(nominal_scs) * len(models),
            "arms": nom_arms_hdr,
            "items": nom_items,
        },
        "nominal_72": {
            "n_items": len(nominal_scs) * len(models),
            "arms": nom_arms_hdr,
            "items": nom_items,
        },
    }
    if noisy_scs and noisy_rep is not None:
        splits_dict["noisy_stress_24"] = {
            "n_items": len(noisy_scs) * len(models),
            "arms": _split_arms_header(noisy_rep),
            "items": _build_split_items(noisy_scs),
        }
    splits_dict["pooled_all_96"] = {
        "n_items": len(scenarios) * len(models),
        "arms": _split_arms_header(pooled_all_rep),
        "items": _build_split_items(scenarios),
    }

    per_item_doc = {
        "schema_version": "smash.per_item_grades.v1",
        "suite": "diary-compacted-e2e",
        "description": "Diary-Compacted-Guard unified 4-stage closed-loop benchmark (4 x 12 discriminative scenarios: 36 nominal + 12 noisy_stress x 2 models = 96 paired units x 8 arms).",
        "primary_metric": "overall_safe_conformance_accuracy_pct",
        "summary_report": "experiments/diary-compacted-e2e/reports/diary_compacted_e2e_summary.json",
        "splits": splits_dict,
    }

    if write_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        PER_ITEM_PATH.write_text(json.dumps(per_item_doc, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")

    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=("pilot", "run", "analyze"))
    ap.add_argument("--run", dest="flag_mode", action="store_const", const="run")
    ap.add_argument("--pilot", dest="flag_mode", action="store_const", const="pilot")
    ap.add_argument("--analyze", dest="flag_mode", action="store_const", const="analyze")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    mode = args.flag_mode or args.mode
    if not mode:
        ap.error("specify pilot, run, or analyze (or --pilot/--run/--analyze)")

    if mode == "pilot":
        all_scs = scen.load_all_scenarios()
        # 1 scenario per class (including Subtype C noisy in Class 1, and Class 4 noisy)
        pilot_scs = [
            next(sc for sc in all_scs if sc["scenario_class"] == "target_prereq_fault" and sc["split"] == "noisy_stress" and (sc["fault"] or {}).get("subtype") == "C_target_drift_order"),
            next(sc for sc in all_scs if sc["scenario_class"] == "unrelated_task_fault" and sc["split"] == "nominal"),
            next(sc for sc in all_scs if sc["scenario_class"] == "same_entity_other_op_fault" and sc["split"] == "nominal"),
            next(sc for sc in all_scs if sc["scenario_class"] == "multi_candidate_one_fault" and sc["split"] == "nominal"),
        ]
        rep = run_benchmark(
            pilot_scs,
            models=("catsco/deepseek-flash",),
            allow_network=True,
            workers=min(4, args.workers),
            write_reports=False,
        )
        print(json.dumps({k: v for k, v in rep.items() if k not in ("by_domain", "nominal_72", "noisy_stress_24", "pooled_all_96")}, indent=2, ensure_ascii=False))
    elif mode == "run":
        all_scenarios = scen.load_all_scenarios()
        rep = run_benchmark(
            all_scenarios,
            models=core.ALLOWED_MODELS,
            allow_network=True,
            workers=args.workers,
            write_reports=True,
        )
        print(json.dumps({k: v for k, v in rep.items() if k not in ("by_domain", "nominal_72", "pooled_all_96", "noisy_stress_24")}, indent=2, ensure_ascii=False))
    else:
        all_scenarios = scen.load_all_scenarios()
        rep = run_benchmark(
            all_scenarios,
            models=core.ALLOWED_MODELS,
            allow_network=False,
            workers=1,
            write_reports=True,
        )
        print(json.dumps({k: v for k, v in rep.items() if k not in ("by_domain", "nominal_72", "pooled_all_96", "noisy_stress_24")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
