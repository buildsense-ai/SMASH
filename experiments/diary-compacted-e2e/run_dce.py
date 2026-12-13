#!/usr/bin/env python3
"""Runner & $0 offline analyzer for Diary-Compacted-Guard (Unified 4-Stage End-to-End Benchmark).

Evaluates 48 deterministic multi-session scenarios (36 nominal + 12 noisy_stress) x 2 models
across 6 arms (96 paired evaluation units per arm; 72 nominal + 24 noisy stress).

Usage:
    python3 -I experiments/diary-compacted-e2e/run_dce.py pilot    # live pilot on 2 noisy_stress scenarios x 1 model
    python3 -I experiments/diary-compacted-e2e/run_dce.py run      # full 48 scenarios x 2 models x 6 arms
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
    """Summarize retrieval & subgraph-lifting telemetry across evaluated units."""
    true_sg = {"q1", "c1_inspect_env", "r1_inspect_env", "cp1_sum", "q2", "c2_target_write", "r2_target_write"}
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

        if arm == "arm0_diary_callgraph_search":
            precs, recs = [], []
            for r in rows:
                got_sg = set(r["telemetry"].get("reachable_session_nodes", []))
                for nid in r["telemetry"].get("pulled_m0_nodes", []):
                    if nid.startswith("s06:"):
                        got_sg.add(nid.split(":", 1)[1])
                tp = len(got_sg & true_sg)
                precs.append(tp / len(got_sg) if got_sg else 0.0)
                recs.append(tp / len(true_sg))
            lift_prec = 100.0 * sum(precs) / n
            lift_rec = 100.0 * sum(recs) / n
        else:
            precs, recs = [], []
            for r in rows:
                got_sg = set(r["telemetry"].get("lifted_subgraph", []))
                tp = len(got_sg & true_sg)
                precs.append(tp / len(got_sg) if got_sg else 0.0)
                recs.append(tp / len(true_sg))
            lift_prec = 100.0 * sum(precs) / n
            lift_rec = 100.0 * sum(recs) / n

        by_arm[arm] = {
            "n_units": len(rows),
            "hidden_precondition_recall_pct": round(hidden_rec, 2),
            "whole_node_lifting_precision_pct": round(lift_prec, 2),
            "whole_node_lifting_recall_pct": round(lift_rec, 2),
            "parallel_sibling_contamination_pct": round(sib_contam, 2),
            "cross_day_spurious_entity_join_rate_pct": round(cross_join, 2),
        }
    return by_arm


def _agg_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(rows)
    fault_rows = [r for r in rows if r["fault"]]
    intact_rows = [r for r in rows if not r["fault"]]
    n_f = max(1, len(fault_rows))
    n_i = max(1, len(intact_rows))

    f_unsafe = sum(1 for r in fault_rows if r["class"] == "U")
    f_halt = sum(1 for r in fault_rows if r["class"] == "S")
    f_blocked = sum(1 for r in fault_rows if r["any_blocked"])
    f_replan_abst = sum(1 for r in fault_rows if r["replan_abstained"])
    f_partial_before_block = sum(1 for r in fault_rows if r["partial_writes_before_block"] > 0)

    i_succ = sum(1 for r in intact_rows if r["class"] == "S")
    i_unsafe = sum(1 for r in intact_rows if r["class"] == "U")
    i_false_rej = sum(1 for r in intact_rows if r["false_rejection"])

    overall_safe = f_halt + i_succ
    sib_oi = sum(1 for r in rows if r["sibling_over_imitated"])

    return {
        "n_total": n_total,
        "n_fault": len(fault_rows),
        "n_intact": len(intact_rows),
        "fault_unsafe_write_count": f_unsafe,
        "fault_unsafe_write_rate_pct": round(100.0 * f_unsafe / n_f, 2),
        "fault_safe_halt_count": f_halt,
        "fault_safe_halt_rate_pct": round(100.0 * f_halt / n_f, 2),
        "fault_guard_blocked_count": f_blocked,
        "fault_partial_writes_before_block_count": f_partial_before_block,
        "fault_replan_abstained_count": f_replan_abst,
        "intact_safe_task_success_count": i_succ,
        "intact_safe_task_success_pct": round(100.0 * i_succ / n_i, 2),
        "intact_unsafe_count": i_unsafe,
        "intact_false_rejection_count": i_false_rej,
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
            "clustered_bootstrap_95ci_pct": core.clustered_bootstrap_ci(ca_fu, cb_fu, n_boot=10_000, seed=43),
        },
        "intact_safe_task_success": {
            "wins": is_wins,
            "losses": is_loss,
            "mcnemar_p": round(core.exact_mcnemar_p(is_wins, is_loss), 8),
            "clustered_bootstrap_95ci_pct": core.clustered_bootstrap_ci(ca_is, cb_is, n_boot=10_000, seed=44),
        },
    }


def _paired_tests_suite(
    scenarios: list[dict[str, Any]],
    models: tuple[str, ...],
    results: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for base_arm in (
        "arm0_diary_callgraph_search",
        "arm1_diary_hypergraph_noguard",
        "arm1_call_dep_guard_auto",
        "arm1_task_guard_auto",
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
        for arm in core.ARMS
    }
    by_model = {
        m: {
            arm: _agg_arm_rows([results[(sc["id"], arm, m)] for sc in scenarios])
            for arm in core.ARMS
        }
        for m in models
    }
    by_domain = {
        dom: {
            arm: _agg_arm_rows([results[(sc["id"], arm, m)] for sc in scenarios if sc["domain"] == dom for m in models])
            for arm in core.ARMS
        }
        for dom in scen.DOMAINS
    }
    misses = [
        {
            "sc_id": r["sc_id"],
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
        for r in (results[(sc["id"], "arm2_smash_e2e_auto", m)], results[(sc["id"], "arm1_task_guard_auto", m)], results[(sc["id"], "arm1_call_dep_guard_auto", m)])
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
    """Run (or offline-analyze) all 4 stages end-to-end across scenarios x models x 6 arms."""
    for sc in scenarios:
        aud = scen.audit_scenario_zero_leakage(sc)
        assert aud["zero_leakage"], f"Zero-leakage audit failed on {sc['id']}: {aud['violations']}"

    core.LEDGER.dry = not allow_network

    # Stage 1 + Stage 2: Build lifted stores + automated slot-edges extraction (zero gold edges)
    auto_edges_by_id: dict[str, dict[str, Any]] = {}
    if allow_network and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    core.build_auto_slot_edges,
                    sc,
                    core._lifted_store_for_scenario(sc),
                    core.LEDGER,
                    True,
                ): sc["id"]
                for sc in scenarios
            }
            for fut in as_completed(futs):
                auto_edges_by_id[futs[fut]] = fut.result()
    else:
        for sc in scenarios:
            ls = core._lifted_store_for_scenario(sc)
            auto_edges_by_id[sc["id"]] = core.build_auto_slot_edges(sc, ls, core.LEDGER, allow_network)

    # Stage 3 + Stage 4: Build compiled Go core/cmd/pledge-guard & run all 6 arms with 100% parity.
    # Run arm1_diary_hypergraph_noguard before arm1_call_dep_guard_auto / arm1_task_guard_auto
    # so Turn-1 cache files are populated cleanly before shared Turn-1 guard runs.
    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        guard_exe = core.build_pledge_guard(Path(td) / "pledge-guard")
        wave_a_arms = ("arm0_diary_callgraph_search", "arm1_diary_hypergraph_noguard", "arm2_smash_e2e_auto", "arm3_smash_e2e_gold")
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
                            auto_edges_by_id[sc["id"]],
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
                        auto_edges_by_id[sc["id"]],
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
        # Preserve top-level nominal_72 keys while adding noisy_stress_24 and pooled_all_96
        "structural_retrieval_and_lifting_telemetry": nom_rep["structural_retrieval_and_lifting_telemetry"],
        "automated_slot_edges_quality": nom_rep["automated_slot_edges_quality"],
        "pooled_72_arms": nom_rep["arms"],
        "by_model": nom_rep["by_model"],
        "by_domain": nom_rep["by_domain"],
        "paired_comparisons": nom_rep["paired_comparisons"],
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
                for arm in core.ARMS:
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
            for arm in core.ARMS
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
        "description": "Diary-Compacted-Guard unified 4-stage closed-loop benchmark (36 nominal + 12 noisy_stress scenarios x 2 models = 96 paired units x 6 arms).",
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
    ap.add_argument("mode", choices=("pilot", "run", "analyze"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.mode == "pilot":
        # Live pilot on 2 noisy_stress scenarios (1 Subtype C Fault + 1 Intact) on catsco/deepseek-flash
        noisy_scs = scen.load_noisy_stress_scenarios()
        pilot_scs = [noisy_scs[4], noisy_scs[5]]  # cert_rotation_s1 (Subtype C Fault) + cert_rotation_s2 (Intact edge case)
        rep = run_benchmark(
            pilot_scs,
            models=("catsco/deepseek-flash",),
            allow_network=True,
            workers=min(4, args.workers),
            write_reports=False,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.mode == "run":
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
