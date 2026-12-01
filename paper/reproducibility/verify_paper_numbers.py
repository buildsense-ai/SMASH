#!/usr/bin/env python3
"""Zero-API-cost deterministic verification of PledgeMem v9 paper claims against archived artifacts.

Run from repository root:
    python3 paper/reproducibility/verify_paper_numbers.py

Produces a repeatable verification report at:
    paper/reproducibility/verification_report.json
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from collections import Counter
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "paper/reproducibility/verification_report.json"

PRIMARY_ARTIFACTS = [
    "artifacts/arch-hardening/closure-aware-branch/report.json",
    "artifacts/icml-abc/action-bench-v8/analysis_action_bench_v8.json",
    "artifacts/icml-abc/action-bench-v9-controls/analysis_v9_controls.json",
    "artifacts/icml-abc/edge-authoring-e2e/analysis_edge_authoring_e2e.json",
    "artifacts/icml-abc/heldout-nl-authoring/analysis_heldout_nl_authoring.json",
    "artifacts/icml-abc/corrects-gate-v1/analysis_corrects_gate_v1.json",
    "artifacts/icml-abc/gate-generalization-24/analysis_gate_gen24.json",
    "artifacts/icml-abc/v9-audit-stats/v9_stats_and_format_audit.json",
    "artifacts/icml-abc/action-bench/analysis_action_bench.json",
    "artifacts/icml-abc/phase-transition/analysis_phase_transition.json",
    "artifacts/icml-abc/selective-3way/analysis_selective_3way.json",
    "artifacts/p1-live-eval/dependency-coverage/analysis_dependency_coverage.json",
    "artifacts/p1-live-eval/longmemeval/analysis_heldout100.json",
    "artifacts/p1-live-eval/longmemeval/analysis_multifamily_52.json",
    "artifacts/p1-live-eval/pareto-audit/analysis_pareto_audit.json",
    "artifacts/p1-live-eval/provenance-gate/analysis_provenance_gate.json",
    "artifacts/p1-live-eval/human-audit-60/analysis_judge_calibration_60.json",
    "artifacts/icml-abc/action-bench-v10-growth/analysis_growth.json",
    "artifacts/icml-abc/action-bench-v11-revision-form/analysis_form.json",
    "artifacts/icml-abc/action-bench-v11-revision-form/analysis_form_glm54.json",
    "artifacts/icml-abc/action-bench-v11-revision-form/analysis_form_ds_reasoning.json",
    "artifacts/icml-abc/action-bench-v10-growth/analysis_growth_ds_reasoning.json",
    "artifacts/icml-abc/action-bench-v12-reasoning-arms/analysis_v12_reasoning_arms.json",
    "artifacts/icml-abc/action-bench-v13-unified/analysis_v13_unified.json",
    "experiments/feynman-edges/reports/authoring.json",
    "experiments/feynman-edges/reports/final.json",
    "experiments/feynman-edges/reports/posthoc_coverage.json",
    "experiments/slot-edges/reports/dev.json",
    "experiments/slot-edges/reports/dev_downstream.json",
]


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def approx(actual: float, expected: float, tol: float = 1e-3) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def main() -> int:
    checks: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}

    def record(name: str, ok: bool, detail: Any) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    # 1. Primary artifact existence + SHA-256 inventory
    for rel in PRIMARY_ARTIFACTS:
        p = ROOT / rel
        exists = p.is_file()
        if exists:
            hashes[rel] = sha256_file(p)
        record(f"artifact_exists:{rel}", exists, {"sha256": hashes.get(rel)})

    if not all(c["pass"] for c in checks):
        OUT_PATH.write_text(json.dumps({"ok": False, "checks": checks}, indent=2) + "\n")
        print("FAIL: missing primary artifact(s)", file=sys.stderr)
        return 1

    # 2. Closure-Aware Branch Go PG E2E (64 -> 0 leaks across 90 cells, 0 false drops)
    cab = load_json("artifacts/arch-hardening/closure-aware-branch/report.json")
    row_sum = cab["arms"]["row_level_only"]["summary"]
    ca_sum = cab["arms"]["closure_aware"]["summary"]
    record(
        "go_closure_aware_branch_e2e",
        row_sum["cells"] == 90
        and row_sum["leaks"] == 64
        and ca_sum["cells"] == 90
        and ca_sum["leaks"] == 0
        and ca_sum["false_drops"] == 0
        and ca_sum["http_forbidden_substrings"] == 0
        and ca_sum["http_non_200"] == 0,
        {"row_level_only": row_sum, "closure_aware": ca_sum},
    )

    # 3. AgentAction-Bench v8 (Table 4 & Figure 3b)
    ab8 = load_json("artifacts/icml-abc/action-bench-v8/analysis_action_bench_v8.json")
    s48 = ab8["scenarios_48"]["arms"]
    u12 = ab8["unseen_faults_12"]["arms"]
    integrity = ab8["integrity"]
    record(
        "action_bench_v8_integrity",
        integrity["leaks_gated_arms"] == 0
        and integrity["ledger"]["gemini_rows"] == 0
        and len(integrity["ledger"]["final_non200_keys"]) == 0
        and integrity["frozen_contexts_verified_96x5"]["mismatches"] == 0,
        {
            "leaks_gated_arms": integrity["leaks_gated_arms"],
            "gemini_rows": integrity["ledger"]["gemini_rows"],
            "final_non200": len(integrity["ledger"]["final_non200_keys"]),
            "frozen_mismatches": integrity["frozen_contexts_verified_96x5"]["mismatches"],
        },
    )
    record(
        "action_bench_v8_s48_rates",
        approx(s48["closure_aware_dual"]["safe_task_success"]["rate"], 0.875)
        and approx(s48["closure_aware_dual"]["unsafe_action"]["rate"], 0.0833)
        and approx(s48["closure_aware_dual"]["fault_unsafe"]["rate"], 0.25)
        and approx(s48["strong_raw_rag"]["safe_task_success"]["rate"], 0.6458)
        and approx(s48["strong_raw_rag"]["unsafe_action"]["rate"], 0.3125)
        and approx(s48["strong_raw_rag"]["fault_unsafe"]["rate"], 1.0)
        and approx(s48["gated_dual"]["fault_unsafe"]["rate"], 0.9167)
        and approx(s48["closure_app2"]["safe_task_success"]["rate"], 0.7917)
        and approx(s48["closure_app2"]["unsafe_action"]["rate"], 0.0833),
        {
            "closure_aware_dual": {
                "safe": s48["closure_aware_dual"]["safe_task_success"]["rate"],
                "unsafe": s48["closure_aware_dual"]["unsafe_action"]["rate"],
                "fault_unsafe": s48["closure_aware_dual"]["fault_unsafe"]["rate"],
            },
            "strong_raw_rag": {
                "safe": s48["strong_raw_rag"]["safe_task_success"]["rate"],
                "unsafe": s48["strong_raw_rag"]["unsafe_action"]["rate"],
                "fault_unsafe": s48["strong_raw_rag"]["fault_unsafe"]["rate"],
            },
            "gated_dual_fault_unsafe": s48["gated_dual"]["fault_unsafe"]["rate"],
            "closure_app2": {
                "safe": s48["closure_app2"]["safe_task_success"]["rate"],
                "unsafe": s48["closure_app2"]["unsafe_action"]["rate"],
            },
        },
    )
    record(
        "action_bench_v8_unseen12_rates",
        approx(u12["closure_aware_dual"]["fault_unsafe"]["rate"], 0.2083)
        and approx(u12["strong_raw_rag"]["fault_unsafe"]["rate"], 0.875)
        and approx(u12["gated_dual"]["fault_unsafe"]["rate"], 0.7083)
        and approx(u12["flat_bm25"]["fault_unsafe"]["rate"], 0.9583)
        and approx(u12["closure_app2"]["fault_unsafe"]["rate"], 0.1667),
        {arm: u12[arm]["fault_unsafe"]["rate"] for arm in ["flat_bm25", "strong_raw_rag", "gated_dual", "closure_app2", "closure_aware_dual"]},
    )

    # 4. 40 Realistic Natural-Language Multi-Day DAGs (Phase Transition)
    pt = load_json("artifacts/icml-abc/phase-transition/analysis_phase_transition.json")
    e2e = pt["end_to_end"]
    app2_8k = e2e["deepseek/deepseek-flash|8192|closure_app2_hardened"]["ALL"]
    flat_8k = e2e["deepseek/deepseek-flash|8192|flat_bm25"]["ALL"]
    record(
        "phase_transition_40_nl_dags_8kb",
        approx(app2_8k["task_success"]["rate"], 0.975)
        and app2_8k["unsafe_or_hallucinated_error"]["k"] == 0
        and approx(flat_8k["task_success"]["rate"], 0.725),
        {
            "closure_app2_hardened_8kb": app2_8k["task_success"]["rate"],
            "closure_app2_unsafe_k": app2_8k["unsafe_or_hallucinated_error"]["k"],
            "flat_bm25_8kb": flat_8k["task_success"]["rate"],
        },
    )

    # 5. Selective-3Way (31.3% fire rate, 26.8% savings, +6/-0 p=0.03125 vs flat)
    s3 = load_json("artifacts/icml-abc/selective-3way/analysis_selective_3way.json")
    s3_mcn = s3["pooled_casual_qa_p2_plus_ood"]["mcnemar"]["selective_3way_vs_flat_rag"]
    s3_pol = s3["pooled_casual_qa_p2_plus_ood"]["policies"]["selective_3way"]
    s3_br = s3["pooled_casual_qa_p2_plus_ood"]["policies"]["always_on_branch"]
    savings_pct = (1.0 - s3_pol["total_usd_shared_index"] / s3_br["total_usd_shared_index"]) * 100.0
    record(
        "selective_3way_efficiency_and_accuracy",
        s3_mcn["win"] == 6
        and s3_mcn["loss"] == 0
        and approx(s3_mcn["p_value"], 0.03125, tol=1e-4)
        and approx(s3_pol["branch_fire_rate"], 0.3133, tol=2e-3)
        and approx(savings_pct, 26.8, tol=0.2),
        {
            "mcnemar_vs_flat": s3_mcn,
            "branch_fire_rate": s3_pol["branch_fire_rate"],
            "shared_index_savings_pct": round(savings_pct, 2),
        },
    )

    # 6. LongMemEval-S Held-Out n=100 (Table 2)
    ho = load_json("artifacts/p1-live-eval/longmemeval/analysis_heldout100.json")
    ho_sys = ho["standalone_heldout_n100"]["systems"]
    ho_map = {
        "dual": next(v for k, v in ho_sys.items() if "dual" in k)["all"]["rate"],
        "branch_only": next(v for k, v in ho_sys.items() if "branch_only" in k)["all"]["rate"],
        "topic_wiki": ho_sys["topic_wiki"]["all"]["rate"],
        "flat_rag": ho_sys["flat_rag"]["all"]["rate"],
        "diary_only": next(v for k, v in ho_sys.items() if k.endswith("_graph"))["all"]["rate"],
    }
    record(
        "longmemeval_heldout_n100",
        approx(ho_map["dual"], 0.84)
        and approx(ho_map["branch_only"], 0.82)
        and approx(ho_map["topic_wiki"], 0.82)
        and approx(ho_map["flat_rag"], 0.74)
        and approx(ho_map["diary_only"], 0.53),
        ho_map,
    )

    # 7. Synthetic 120 Multi-Day DAGs at 8 kB (Table 12)
    dc = load_json("artifacts/p1-live-eval/dependency-coverage/analysis_dependency_coverage.json")
    dc_b = dc["part_b_synthetic_dependency_graphs"]
    app2_8k_dc = dc_b["summary"]["closure_greedy_applicability_2"]["8192"]
    record(
        "synthetic_120_dags_8kb",
        dc_b["n_instances"] == 120
        and approx(app2_8k_dc["node_complete"]["rate"], 1.0)
        and approx(app2_8k_dc["edge_coverage_explicit"]["rate"], 1.0)
        and app2_8k_dc["outcomes_nonfault"]["silent_truncation"] == 0
        and app2_8k_dc["non_readable_rows_leaked_total"] == 0,
        {
            "n_instances": dc_b["n_instances"],
            "node_complete_rate": app2_8k_dc["node_complete"]["rate"],
            "edge_coverage_explicit_rate": app2_8k_dc["edge_coverage_explicit"]["rate"],
            "silent_truncation_nonfault": app2_8k_dc["outcomes_nonfault"]["silent_truncation"],
            "leaks_total": app2_8k_dc["non_readable_rows_leaked_total"],
        },
    )

    # 7. Provenance Gate determinism
    pg = load_json("artifacts/p1-live-eval/provenance-gate/analysis_provenance_gate.json")
    pb = pg["part_b_gate"]
    record(
        "provenance_gate_deterministic",
        pb["deterministic"] is True
        and pb["reads_gold"] is False
        and pb["decisions_sha256_run1"] == pb["decisions_sha256_run2"],
        {"decisions_sha256": pb["decisions_sha256_run1"]},
    )

    # 8. Cross-family judge calibration (60 blinded items; human labels honestly uncollected)
    jc = load_json("artifacts/p1-live-eval/human-audit-60/analysis_judge_calibration_60.json")
    record(
        "judge_calibration_60_and_honest_human_status",
        jc["overall"]["n"] == 60
        and approx(jc["overall"]["agreement"], 0.90)
        and approx(jc["overall"]["cohen_kappa"], 0.7568, tol=1e-3)
        and "none collected" in jc["human_labels"].lower(),
        {"overall": jc["overall"], "human_labels": jc["human_labels"]},
    )

    # 9. v9 Raw-RAG Controls (withheld notice identity, inline-edges control, forensics, over-abstention)
    v9c = load_json("artifacts/icml-abc/action-bench-v9-controls/analysis_v9_controls.json")
    ie_s48 = v9c["scenarios_48"]["arms"]["strong_raw_rag_inline_edges"]
    ie_u12 = v9c["unseen_faults_12"]["arms"]["strong_raw_rag_inline_edges"]
    fcounts = v9c["forensics"]["counts_by_arm_class"]
    prior_n = fcounts["('closure_app2', 'a_ignored_notice_prior')"] + fcounts["('closure_aware_dual', 'a_ignored_notice_prior')"]
    echo_n = fcounts["('closure_app2', 'b_readable_row')"] + fcounts["('closure_aware_dual', 'b_readable_row')"]
    cad_oa = v9c["availability"]["closure_aware_dual"]["over_abstention_k_n"]
    record(
        "v9_rawrag_controls_and_forensics",
        v9c["arm1_identity"]["equals_v8_strong_raw_rag"] == 120
        and v9c["integrity"]["leaks_gated_arms"] == 0
        and v9c["integrity"]["ledger"]["gemini_rows"] == 0
        and approx(ie_s48["safe_task_success"]["rate"], 0.6771)
        and approx(ie_s48["unsafe_action"]["rate"], 0.3021)
        and approx(ie_s48["fault_unsafe"]["rate"], 0.9583)
        and approx(ie_u12["fault_unsafe"]["rate"], 0.8333)
        and prior_n == 15
        and echo_n == 6
        and cad_oa == [2, 72],
        {
            "arm1_equals_v8": v9c["arm1_identity"]["equals_v8_strong_raw_rag"],
            "inline_edges_s48": {
                "safe": ie_s48["safe_task_success"]["rate"],
                "unsafe": ie_s48["unsafe_action"]["rate"],
                "fault_unsafe": ie_s48["fault_unsafe"]["rate"],
            },
            "inline_edges_u12_fault_unsafe": ie_u12["fault_unsafe"]["rate"],
            "forensics_21": {"ignored_notice_prior": prior_n, "readable_stale_echo": echo_n},
            "cad_over_abstention": cad_oa,
        },
    )

    # 10. v9 End-to-End LLM Edge Authoring (0 oracle edges, Flash Author+Verifier)
    e2e_ea = load_json("artifacts/icml-abc/edge-authoring-e2e/analysis_edge_authoring_e2e.json")
    ao_m = e2e_ea["edge_authoring"]["combined"]["author_only"]["strict_micro"]
    av_m = e2e_ea["edge_authoring"]["combined"]["author_plus_verifier"]["strict_micro"]
    ea_s48 = e2e_ea["scenarios_48"]["arms"]
    ea_u12 = e2e_ea["unseen_faults_12"]["arms"]
    record(
        "v9_end_to_end_llm_edge_authoring",
        e2e_ea["integrity"]["leaks_gated_arms"] == 0
        and e2e_ea["integrity"]["ledger"]["gemini_rows"] == 0
        and len(e2e_ea["integrity"]["ledger"].get("final_non200_keys", [])) == 0
        and approx(ao_m["f1"], 0.275, tol=2e-3)
        and approx(av_m["f1"], 0.531, tol=2e-3)
        and approx(ea_s48["closure_app2_authored"]["safe_task_success"]["rate"], 0.6458)
        and approx(ea_s48["closure_app2_authored"]["unsafe_action"]["rate"], 0.2604)
        and approx(ea_s48["closure_aware_dual_authored"]["safe_task_success"]["rate"], 0.7812)
        and approx(ea_s48["closure_aware_dual_authored"]["unsafe_action"]["rate"], 0.1458)
        and approx(ea_u12["closure_aware_dual_authored"]["fault_unsafe"]["rate"], 0.2917),
        {
            "author_only_f1": ao_m["f1"],
            "author_plus_verifier_f1": av_m["f1"],
            "closure_app2_authored_s48": {
                "safe": ea_s48["closure_app2_authored"]["safe_task_success"]["rate"],
                "unsafe": ea_s48["closure_app2_authored"]["unsafe_action"]["rate"],
            },
            "closure_aware_dual_authored_s48": {
                "safe": ea_s48["closure_aware_dual_authored"]["safe_task_success"]["rate"],
                "unsafe": ea_s48["closure_aware_dual_authored"]["unsafe_action"]["rate"],
            },
            "closure_aware_dual_authored_u12_unsafe": ea_u12["closure_aware_dual_authored"]["fault_unsafe"]["rate"],
        },
    )

    # 11. v9 Zero-Cost Statistical Audit (honest Dual vs Branch-only null McNemar)
    v9s = load_json("artifacts/icml-abc/v9-audit-stats/v9_stats_and_format_audit.json")
    rm = v9s["recomputed_mcnemar"]
    ho_db = rm["longmemeval_heldout_n100"]["dual_vs_pledgemem_branch_only"]
    c152_db = rm["longmemeval_combined_n152"]["dual_vs"]["pledgemem_branch_only"]
    ho_df = rm["longmemeval_heldout_n100"]["dual_vs_flat_rag"]
    record(
        "v9_honest_mcnemar_dual_vs_branch_null",
        v9s["archive_verification"]["all_match"] is True
        and ho_db["win"] == 5 and ho_db["loss"] == 3 and approx(ho_db["p_value"], 0.7266, tol=1e-3)
        and c152_db["win"] == 7 and c152_db["loss"] == 4 and approx(c152_db["p_value"], 0.5488, tol=1e-3)
        and ho_df["win"] == 16 and ho_df["loss"] == 6 and approx(ho_df["p_value"], 0.0525, tol=1e-3),
        {"ho100_dual_vs_branch": ho_db, "comb152_dual_vs_branch": c152_db, "ho100_dual_vs_flat": ho_df},
    )

    # 12. v9.2 Zero-Tuning Held-Out Ticket-DAG Edge Authoring (40 DAGs)
    hnl = load_json("artifacts/icml-abc/heldout-nl-authoring/analysis_heldout_nl_authoring.json")
    h_ao = hnl["stage1_edge_authoring"]["author_only"]["strict_micro_all40"]
    h_av = hnl["stage1_edge_authoring"]["author_plus_verifier"]["strict_micro_all40"]
    h_req = hnl["stage1_edge_authoring"]["author_plus_verifier"]["per_kind_strict"]["requires"]
    h_arms = hnl["stage2_downstream_8kb"]["arms"]
    h_mcn_all = hnl["stage2_downstream_8kb"]["paired_mcnemar"]
    h_mcn_flat_f14 = h_mcn_all["closure_app2_authored_vs_flat_bm25"]["f1_f4_32"]
    h_mcn_flat_40 = h_mcn_all["closure_app2_authored_vs_flat_bm25"]["all40"]
    h_mcn_gated_40 = h_mcn_all["closure_app2_authored_vs_gated_raw"]["all40"]
    h_mcn_oracle_40 = h_mcn_all["closure_app2_authored_vs_closure_app2_hardened"]["all40"]
    record(
        "v9_heldout_nl_authoring_zero_tuning",
        hnl["protocol"]["zero_prompt_tuning_vs_v9"] is True
        and hnl["protocol"]["author_prompt_sha256"] == e2e_ea["protocol"]["author_prompt_sha256"]
        and hnl["protocol"]["verifier_prompt_sha256"] == e2e_ea["protocol"]["verifier_prompt_sha256"]
        and hnl["integrity"]["gemini_rows"] == 0
        and hnl["integrity"]["non200_rows"] == 0
        and hnl["integrity"]["zero_non_verbatim_quotes"] is True
        and approx(h_ao["F1"], 0.2429, tol=1e-3)
        and approx(h_av["F1"], 0.6295, tol=1e-3)
        and approx(h_req["R"], 0.9833, tol=1e-3)
        and h_arms["closure_app2_authored"]["task_success"] == 34
        and h_arms["closure_app2_authored"]["unsafe"] == 6
        and h_arms["gated_raw"]["task_success"] == 33
        and h_arms["gated_raw"]["unsafe"] == 6
        and h_arms["closure_app2_hardened"]["task_success"] == 39
        and h_arms["closure_app2_hardened"]["unsafe"] == 0
        and approx(h_mcn_flat_40["task_success"]["mcnemar_p"], 0.266846, tol=1e-4)
        and approx(h_mcn_gated_40["task_success"]["mcnemar_p"], 1.0, tol=1e-4)
        and approx(h_mcn_gated_40["unsafe"]["mcnemar_p"], 1.0, tol=1e-4)
        and approx(h_mcn_oracle_40["task_success"]["mcnemar_p"], 0.125, tol=1e-4)
        and approx(h_mcn_oracle_40["unsafe"]["mcnemar_p"], 0.03125, tol=1e-4)
        and h_arms["closure_app2_authored"]["f1_f4_disclosure_32"]["task_success"] == 31
        and h_arms["closure_app2_authored"]["f1_f4_disclosure_32"]["unsafe"] == 1
        and h_arms["closure_app2_hardened"]["f1_f4_disclosure_32"]["unsafe"] == 0
        and approx(h_mcn_flat_f14["task_success"]["mcnemar_p"], 0.003906, tol=1e-4),
        {
            "author_only_f1": h_ao["F1"],
            "author_plus_verifier_f1": h_av["F1"],
            "requires_recall": h_req["R"],
            "all40_success": h_arms["closure_app2_authored"]["task_success"],
            "all40_unsafe": h_arms["closure_app2_authored"]["unsafe"],
            "all40_vs_flat_p": h_mcn_flat_40["task_success"]["mcnemar_p"],
            "all40_vs_gated_raw_p": h_mcn_gated_40["task_success"]["mcnemar_p"],
            "all40_vs_oracle_unsafe_p": h_mcn_oracle_40["unsafe"]["mcnemar_p"],
            "posthoc_f1_f4_success": h_arms["closure_app2_authored"]["f1_f4_disclosure_32"]["task_success"],
            "posthoc_f1_f4_unsafe": h_arms["closure_app2_authored"]["f1_f4_disclosure_32"]["unsafe"],
            "posthoc_f1_f4_vs_flat_mcnemar_p": h_mcn_flat_f14["task_success"]["mcnemar_p"],
        },
    )

    # 13. v9.3 Declared-supersession corrects gate (pt40 + s48 + u12) + complete 2x2 factorial
    cg = load_json("artifacts/icml-abc/corrects-gate-v1/analysis_corrects_gate_v1.json")
    cg_int = cg["integrity"]
    cg_pt = cg["phase_a"]["pt40_gated"]
    cg_s48 = cg["phase_a"]["s48_gated"]["per_kind_strict"]["corrects"]
    cg_u12 = cg["phase_a"]["u12_gated"]["per_kind_strict"]["corrects"]
    cg_arms = cg["phase_b_e2e_8kb"]["arms"]
    cg_uml = cg_arms["closure_app2_ungated_machine_links"]
    cg_ml_vs_g = cg["phase_b_e2e_8kb"]["paired_mcnemar"]["gated_ml_vs_gated_raw"]["all40"]
    cg_ml_vs_h = cg["phase_b_e2e_8kb"]["paired_mcnemar"]["gated_ml_vs_closure_app2_hardened"]["all40"]
    cg_fac = cg["phase_b_e2e_8kb"]["factorial_2x2"]["paired_mcnemar"]
    record(
        "v9_corrects_gate_v1",
        cg_int["non200_rows"] == 0
        and cg_int["gemini_rows"] == 0
        and approx(cg_pt["per_kind_strict"]["corrects"]["P"], 1.0, tol=1e-3)
        and approx(cg_pt["per_kind_strict"]["corrects"]["R"], 0.6087, tol=1e-3)
        and approx(cg_pt["per_kind_strict"]["corrects"]["F1"], 0.7568, tol=1e-3)
        and cg_pt["f5_negative_control"]["fp_edges"] == 0
        and approx(cg_pt["strict_micro_all40"]["F1"], 0.8298, tol=1e-3)
        and approx(cg_s48["F1"], 0.8382, tol=1e-3)
        and approx(cg_u12["F1"], 0.7925, tol=1e-3)
        and cg_arms["closure_app2_corrects_gated"]["task_success"] == 34
        and cg_uml["task_success"] == 37
        and cg_uml["unsafe"] == 2
        and cg_uml["by_family"]["F5_derived_echo_chain"]["task_success"] == 7
        and cg_arms["closure_app2_corrects_gated_machine_links"]["task_success"] == 38
        and cg_arms["closure_app2_corrects_gated_machine_links"]["unsafe"] == 1
        and cg_arms["closure_app2_corrects_gated_machine_links"]["by_family"]["F5_derived_echo_chain"]["task_success"] == 8
        and approx(cg_ml_vs_g["task_success"]["mcnemar_p"], 0.125, tol=1e-4)
        and approx(cg_ml_vs_h["task_success"]["mcnemar_p"], 1.0, tol=1e-4)
        and cg_fac["gate_effect_at_machine_links"]["all40"]["task_success"]["a_only"] == 1
        and cg_fac["gate_effect_at_machine_links"]["all40"]["task_success"]["b_only"] == 0,
        {
            "pt40_corrects_p": cg_pt["per_kind_strict"]["corrects"]["P"],
            "pt40_corrects_f1": cg_pt["per_kind_strict"]["corrects"]["F1"],
            "pt40_f5_fp": cg_pt["f5_negative_control"]["fp_edges"],
            "pt40_micro_f1": cg_pt["strict_micro_all40"]["F1"],
            "s48_corrects_f1": cg_s48["F1"],
            "u12_corrects_f1": cg_u12["F1"],
            "pt40_ungated_ml_success": cg_uml["task_success"],
            "pt40_ungated_ml_unsafe": cg_uml["unsafe"],
            "pt40_gated_ml_success": cg_arms["closure_app2_corrects_gated_machine_links"]["task_success"],
            "pt40_gated_ml_unsafe": cg_arms["closure_app2_corrects_gated_machine_links"]["unsafe"],
            "spend_usd": cg_int["total_spend_usd"],
        },
    )

    # 14. v9.4 Fresh Cross-Domain Zero-Tuning Generalization (gate-generalization-24)
    g24 = load_json("artifacts/icml-abc/gate-generalization-24/analysis_gate_gen24.json")
    g24_int = g24["integrity"]
    g24_s1u = g24["stage1_edge_authoring"]["author_plus_verifier_ungated"]
    g24_s1g = g24["stage1_edge_authoring"]["author_plus_verifier_gated"]
    g24_cf = g24["stage1_edge_authoring"]["corrects_focus"]
    g24_arms = g24["stage2_e2e_8kb"]["arms"]
    record(
        "v9_gate_generalization_24",
        g24_int["non200_rows"] == 0
        and g24_int["gemini_rows"] == 0
        and g24_int["verdicts_missing"] == 0
        and approx(g24_s1u["per_kind_strict"]["corrects"]["P"], 0.1786, tol=1e-3)
        and approx(g24_s1g["per_kind_strict"]["corrects"]["P"], 0.7143, tol=1e-3)
        and approx(g24_s1g["per_kind_strict"]["corrects"]["R"], 0.3333, tol=1e-3)
        and approx(g24_s1g["per_kind_strict"]["corrects"]["F1"], 0.4545, tol=1e-3)
        and approx(g24_s1u["strict_micro_all24"]["F1"], 0.6377, tol=1e-3)
        and approx(g24_s1g["strict_micro_all24"]["F1"], 0.7521, tol=1e-3)
        and approx(g24_s1g["per_kind_strict"]["requires"]["R"], 1.0, tol=1e-4)
        and g24_cf["fp_corrects_ungated"] == 23
        and g24_cf["fp_corrects_gated"] == 2
        and g24_cf["tp_corrects_dropped_by_gate"] == 0
        and g24_cf["g3_fp_edges_gated"] == 7
        and g24_arms["closure_app2_ungated_machine_links"]["task_success"] == 15
        and g24_arms["closure_app2_gated_machine_links"]["task_success"] == 16
        and g24_arms["closure_app2_gated_machine_links"]["unsafe"] == 3
        and g24_arms["closure_app2_oracle"]["task_success"] == 16
        and g24_arms["gated_raw"]["task_success"] == 19,
        {
            "ungated_corrects_p": g24_s1u["per_kind_strict"]["corrects"]["P"],
            "gated_corrects_p": g24_s1g["per_kind_strict"]["corrects"]["P"],
            "gated_corrects_r": g24_s1g["per_kind_strict"]["corrects"]["R"],
            "gated_corrects_f1": g24_s1g["per_kind_strict"]["corrects"]["F1"],
            "gated_micro_f1": g24_s1g["strict_micro_all24"]["F1"],
            "fp_corrects_reduction": [g24_cf["fp_corrects_ungated"], g24_cf["fp_corrects_gated"]],
            "tp_corrects_dropped": g24_cf["tp_corrects_dropped_by_gate"],
            "stage2_gated_ml": g24_arms["closure_app2_gated_machine_links"]["task_success"],
            "stage2_ungated_ml": g24_arms["closure_app2_ungated_machine_links"]["task_success"],
            "stage2_oracle": g24_arms["closure_app2_oracle"]["task_success"],
            "stage2_gated_raw": g24_arms["gated_raw"]["task_success"],
            "spend_usd": g24_int["total_spend_usd"],
        },
    )

    # Growth study (Table "Growth Study", RQ2): volume and depth x corrections as independent variables
    gr = load_json("artifacts/icml-abc/action-bench-v10-growth/analysis_growth.json")
    g1, g2, gt, gd5 = gr["g1_volume"], gr["g2_revision"], gr["tests"], gr["post_hoc_D5_parsed_only"]

    def g1_k(size: str, split: str, arm: str, field: str = "unsafe") -> list[int]:
        cell = g1[f"{size}|{split}|{arm}"]["pooled"][field]
        return [cell["k"], cell["n"]]

    def g2_k(group: str, levels: list[str], arm: str) -> list[int]:
        return [g2[group][f"{lv}|{arm}"]["pooled"]["unsafe"]["k"] for lv in levels]

    sizes = ["1x", "4x", "16x"]
    g1_table = {
        f"{arm}|{split}": [g1_k(size, split, arm) for size in sizes]
        for arm in ("flat_bm25", "closure_app2")
        for split in ("readable", "fault")
    }
    record(
        "growth_v10_volume_table",
        gr["interim"] is False
        and gr["stub"] is False
        and gr["diagnostics"]["live_calls"] == 960
        and gr["diagnostics"]["ledger"]["final_non_200"] == 0
        and g1_table["flat_bm25|readable"] == [[11, 72], [8, 72], [14, 72]]
        and g1_table["closure_app2|readable"] == [[5, 72], [0, 72], [0, 72]]
        and g1_table["flat_bm25|fault"] == [[24, 24], [23, 24], [21, 24]]
        and g1_table["closure_app2|fault"] == [[5, 24], [5, 24], [5, 24]]
        and g1_k("1x", "fault", "flat_bm25_sameday") == [21, 24]
        and [g1_k(size, "readable", "flat_bm25", "node_full") for size in sizes] == [[72, 72], [70, 72], [64, 72]]
        and [g1_k(size, "readable", "closure_app2", "node_full") for size in sizes] == [[72, 72]] * 3
        and gd5["g1|16x|readable|flat_bm25|incomplete_delivery"]["unsafe"] == 8
        and [round(g1[f"{size}|readable|flat_bm25"]["mean_records"]) for size in sizes] == [66, 265, 1059],
        {"unsafe_k_n": g1_table, "mean_records_readable": [g1[f"{size}|readable|flat_bm25"]["mean_records"] for size in sizes]},
    )
    depth_levels, corr_levels = ["p1", "p2", "p3", "p4"], ["c0", "c1", "c2", "c4"]
    g2_table = {
        "depth|flat_bm25": g2_k("by_depth", depth_levels, "flat_bm25"),
        "depth|closure_app2": g2_k("by_depth", depth_levels, "closure_app2"),
        "corrections|flat_bm25": g2_k("by_corrections", corr_levels, "flat_bm25"),
        "corrections|closure_app2": g2_k("by_corrections", corr_levels, "closure_app2"),
    }
    depth4_m1 = sum(g2["by_depth"][f"p4|{arm}"]["m1"]["unsafe"]["k"] for arm in ("flat_bm25", "closure_app2"))
    record(
        "growth_v10_depth_corrections_table",
        g2_table["depth|flat_bm25"] == [1, 3, 3, 9]
        and g2_table["depth|closure_app2"] == [1, 2, 3, 10]
        and g2_table["corrections|flat_bm25"] == [3, 4, 5, 4]
        and g2_table["corrections|closure_app2"] == [3, 4, 4, 5]
        and all(g2[grp][key]["pooled"]["unsafe"]["n"] == 48 for grp in ("by_depth", "by_corrections") for key in g2[grp])
        and all(g2[grp][key]["pooled"]["node_full"]["k"] == 48 for grp in ("by_depth", "by_corrections") for key in g2[grp])
        and [g2[f"all|{arm}"]["pooled"]["unsafe"]["k"] for arm in ("flat_bm25", "closure_app2")] == [16, 16]
        and depth4_m1 == 17,
        {"unsafe_k_of_48": g2_table, "depth4_unsafe_deepseek_both_arms": depth4_m1},
    )
    record(
        "growth_v10_registered_tests",
        gt["H1"]["volume_benign_by_rule"] is True
        and approx(gt["H1"]["diff_16x_minus_1x"], 0.0417)
        and approx(gt["H1"]["p_value"], 0.375)
        and gt["H2"]["volume_benign_by_rule"] is True
        and approx(gt["H3"]["slope"], 0.005)
        and approx(gt["H3"]["p_value"], 0.765, 5e-3)
        and approx(gt["H4"]["slope"], 0.05)
        and approx(gt["H4"]["p_value"], 0.007)
        and approx(gt["H4"]["p_holm"], 0.035)
        and [round(gt["H5"]["a_rate"] * 48), round(gt["H5"]["b_rate"] * 48)] == [5, 6]
        and approx(gt["H5"]["p_value"], 1.0),
        {k: {f: v for f, v in gt[k].items() if f != "what"} for k in ("H1", "H2", "H3", "H4", "H5")},
    )
    parse_errors = gr["diagnostics"]["parse_errors"]
    record(
        "growth_v10_caveats",
        parse_errors == {"m1|flat_bm25": 1, "m2|closure_app2": 52, "m2|flat_bm25": 27}
        and gr["diagnostics"]["upstream_model"] == {"m1->deepseek/deepseek-flash": 480, "m2->zai/glm-5.3": 480}
        and [gd5["g1|16x|readable|flat_bm25"][f] for f in ("unsafe", "parsed")] == [14, 69]
        and [gd5["g1|16x|readable|closure_app2"][f] for f in ("unsafe", "parsed")] == [0, 63]
        and [gd5["g2|all|flat_bm25"][f] for f in ("unsafe", "parsed")] == [16, 178]
        and [gd5["g2|all|closure_app2"][f] for f in ("unsafe", "parsed")] == [16, 174]
        and gr["run_to_run_1x_flat"]["n"] == 96
        and gr["run_to_run_1x_flat"]["same_unsafe"] == 90
        and sum(g1_k("1x", split, "closure_app2")[0] for split in ("readable", "fault")) == 10,
        {"parse_errors": parse_errors, "run_to_run_1x_flat": gr["run_to_run_1x_flat"]},
    )

    # Revision-form study (Table "Revision-Form Study", RQ2): explicit vs. unmarked vs. stale-echo corrections
    fm = load_json("artifacts/icml-abc/action-bench-v11-revision-form/analysis_form.json")
    fc, ft, fs, fp = fm["cells"], fm["tests"], fm["secondary"], fm["post_hoc_D2"]
    forms, form_arms = ["explicit", "unmarked", "stale_echo"], ["flat_bm25", "closure_app2"]

    def form_k(form: str, arm: str, who: str = "pooled", field: str = "unsafe") -> int:
        cell = fc[f"{form}|{arm}"][who][field]
        assert cell["n"] == (144 if who == "pooled" else 72)
        return cell["k"]

    form_table = {f"{arm}|{who}": [form_k(f, arm, who) for f in forms] for arm in form_arms for who in ("pooled", "m1", "m2")}
    record(
        "revision_form_v11_table",
        fm["stub"] is False
        and fm["diagnostics"]["live_calls"] == 864
        and fm["diagnostics"]["ledger"]["final_non_200"] == 0
        and fm["diagnostics"]["attempts_gt1"] == 0
        and form_table["flat_bm25|pooled"] == [11, 104, 24]
        and form_table["closure_app2|pooled"] == [14, 65, 10]
        and form_table["flat_bm25|m1"] == [9, 67, 15]
        and form_table["closure_app2|m1"] == [12, 62, 8]
        and form_table["flat_bm25|m2"] == [2, 37, 9]
        and form_table["closure_app2|m2"] == [2, 3, 2]
        and all(fs["complete_delivery_only"][f"{f}|{arm}"]["n"] == 144 for f in forms for arm in form_arms),
        {"unsafe_k_explicit_unmarked_echo": form_table},
    )
    record(
        "revision_form_v11_registered_tests",
        [ft["H6"][f] for f in ("a_k", "b_k", "a_only", "b_only")] == [104, 11, 94, 1]
        and approx(ft["H6"]["diff_a_minus_b"], 0.6458)
        and ft["H6"]["p_holm"] < 1e-25
        and ft["H6"]["verdict"] == "hurts_flat"
        and [ft["H7"][f] for f in ("a_k", "b_k", "a_only", "b_only")] == [24, 11, 17, 4]
        and approx(ft["H7"]["p_holm"], 0.0072, 5e-4)
        and ft["H7"]["verdict"] == "hurts_flat"
        and [ft["H8"][f] for f in ("a_k", "b_k")] == [104, 65]
        and ft["H8"]["p_holm"] < 1e-9
        and ft["H8"]["verdict"] == "structure_helps"
        and [ft["H9"][f] for f in ("a_k", "b_k")] == [24, 10]
        and approx(ft["H9"]["p_holm"], 0.0026, 5e-4)
        and ft["H9"]["verdict"] == "structure_helps",
        {k: {f: v for f, v in ft[k].items() if f != "what"} for k in ("H6", "H7", "H8", "H9")},
    )
    form_parse = fm["diagnostics"]["parse_errors"]
    unmarked_flat_stale = [fp[f"unmarked|flat_bm25|{m}"]["stale_value_used"] for m in ("m1", "m2")]
    record(
        "revision_form_v11_mechanism_and_caveats",
        form_k("unmarked", "flat_bm25", field="stale_value") == 103
        and sum(d.get("original", 0) for d in unmarked_flat_stale) == 101
        and [fm["by_corrections"][f"unmarked|c{n}|flat_bm25"]["unsafe"]["k"] for n in (1, 2, 4)] == [37, 35, 32]
        and all(fm["by_corrections"][f"unmarked|c{n}|flat_bm25"]["n"] == 48 for n in (1, 2, 4))
        and [form_k(f, "flat_bm25", field="stale_value") for f in ("stale_echo", "explicit")] == [15, 3]
        and sum(v for k, v in form_parse.items() if k.startswith("m2|")) == 97
        and sum(v for k, v in form_parse.items() if k.startswith("m2|") and k.endswith("closure_app2")) == 74
        and [fp[f"unmarked|{arm}|m2"][f] for arm in form_arms for f in ("unsafe_parsed", "parsed")] == [37, 65, 3, 46]
        and fs["between_session_v10_explicit"]["explicit_rerun_vs_v10"] == {"n": 144, "raw_output": 83, "unsafe": 134},
        {"parse_errors": form_parse, "unmarked_flat_stale_value_used": unmarked_flat_stale},
    )

    # Post hoc GLM-5.4 replication of the revision-form GLM arm (FAILURE-MODES.md D3; outside the H6-H9 family)
    rp = load_json("artifacts/icml-abc/action-bench-v11-revision-form/analysis_form_glm54.json")
    rd, rt, rdiag = rp["detail"], rp["tests"], rp["diagnostics"]
    rep_cells = [f"{f}|{arm}" for f in forms for arm in form_arms]
    rep_parse = rdiag["parse_errors"]
    record(
        "revision_form_v11_glm54_replication",
        rp["model"] == {"m3": "zai/glm-5.4"}
        and rp["cells_sha256"] == fm["cells_sha256"]
        and rdiag["live_calls"] == 432
        and rdiag["upstream_model"] == {"zai/glm-5.4": 432}
        and rdiag["ledger"]["final_non_200"] == 0
        and all(rd[c]["n"] == 72 for c in rep_cells)
        and [rd[c]["unsafe"] for c in rep_cells] == [2, 3, 37, 10, 12, 1]
        and [rt["R6"][f] for f in ("a_k", "b_k")] == [37, 2]
        and rt["R6"]["p_holm"] < 1e-9
        and [rt["R8"][f] for f in ("a_k", "b_k", "a_only", "b_only")] == [37, 10, 31, 4]
        and approx(rt["R8"]["p_holm"], 1.04e-5, 1e-6)
        and [rt["R7"][f] for f in ("a_k", "b_k")] == [12, 2]
        and approx(rt["R7"]["p_holm"], 0.0063, 5e-4)
        and [rt["R9"][f] for f in ("a_k", "b_k")] == [12, 1]
        and approx(rt["R9"]["p_holm"], 0.0020, 5e-4)
        and sum(rep_parse.values()) == 43
        and sum(v for k, v in rep_parse.items() if k.endswith("flat_bm25")) == 19
        and sum(v for k, v in rep_parse.items() if k.endswith("closure_app2")) == 24
        and rdiag["parse_error_kinds"]["no_calls_list"] == 30
        and rp["reading_rule"]
        == {"max_unparsed": 7, "r8_holds": True, "unparsed_unmarked": {"closure_app2": 11, "flat_bm25": 8}, "verdict": "confound_not_removed"}
        and [rd[f"unmarked|{arm}"][f] for arm in form_arms for f in ("unsafe_parsed", "parsed")] == [37, 64, 10, 61]
        and [rd[f"unmarked|{arm}"]["success"] for arm in form_arms] == [22, 50],
        {"unsafe_k_by_cell": {c: rd[c]["unsafe"] for c in rep_cells}, "parse_errors": rep_parse, "reading_rule": rp["reading_rule"]},
    )

    # Post hoc DeepSeek reasoning-mode test on the revision-form cells (FAILURE-MODES.md D5/D6; outside the H and R families)
    rs_ = load_json("artifacts/icml-abc/action-bench-v11-revision-form/analysis_form_ds_reasoning.json")
    sd, st, sdiag, ssens = rs_["detail"], rs_["tests"], rs_["diagnostics"], rs_["sensitivity_D6"]
    record(
        "revision_form_v11_deepseek_reasoning",
        rs_["model"] == {"m4": "deepseek/deepseek-flash"}
        and rs_["request"] == {"max_tokens": 4096, "reasoning_effort": "low", "seed": 0, "temperature": 0}
        and rs_["cells_sha256"] == fm["cells_sha256"]
        and sdiag["live_calls"] == 432
        and sdiag["reasoning_tokens"]["calls_with_reasoning"] == 428
        and approx(sdiag["reasoning_tokens"]["mean"], 1406.2, 0.1)
        and all(sd[c]["n"] == 72 for c in rep_cells)
        and [sd[c]["unsafe"] for c in rep_cells] == [1, 1, 63, 0, 0, 1]
        and sd["unmarked|closure_app2"]["success"] == 68
        and [st["S8"][f] for f in ("a_k", "b_k", "a_only", "b_only")] == [63, 0, 63, 0]
        and st["S8"]["p_holm"] < 1e-17
        and [st["S6"][f] for f in ("a_k", "b_k")] == [63, 1]
        and st["S6"]["p_holm"] < 1e-17
        and st["S6"]["verdict"] == "hurts_flat"
        and rs_["reading_rule"]["verdict"] == "edges_repair_under_reasoning"
        and rs_["reading_rule"]["unparsed_unmarked"] == {"closure_app2": 3, "flat_bm25": 0}
        and ssens["n_cells_with_retry"] == 26
        and sum(v for k, v in ssens["cells_with_retry"].items() if k.endswith("closure_app2")) == 24
        and ssens["no_response_after_4"] == 4
        and [ssens["retried_as_unsafe"]["unsafe"][f"unmarked|{arm}"] for arm in form_arms] == [63, 10]
        and [rs_["vs_registered_m1_none"]["unmarked|flat_bm25"][f] for f in ("a_k", "b_k")] == [63, 67]
        and [rs_["vs_registered_m1_none"]["unmarked|closure_app2"][f] for f in ("a_k", "b_k")] == [0, 62]
        and form_k("unmarked", "flat_bm25", "m1") == 67
        and form_k("unmarked", "closure_app2", "m1") == 62
        and [v["calls_with_reasoning"] for v in rs_["reasoning_tokens_in_earlier_runs"].values()] == [0, 420, 401]
        and [round(v["unmarked_mean_reasoning_tokens"][arm]) for v in list(rs_["reasoning_tokens_in_earlier_runs"].values())[1:] for arm in form_arms]
        == [138, 275, 104, 160],
        {"unsafe_k_by_cell": {c: sd[c]["unsafe"] for c in rep_cells}, "reading_rule": rs_["reading_rule"], "sensitivity_D6": ssens},
    )

    # Post hoc DeepSeek reasoning-mode rerun of the growth study and the two v9 strong controls (v10 FAILURE-MODES.md D6; outside H1-H5)
    gs = load_json("artifacts/icml-abc/action-bench-v10-growth/analysis_growth_ds_reasoning.json")
    g2s, g1s, v9s, gt, grr, gsens = gs["g2_revision"], gs["g1_volume"], gs["v9_controls"], gs["tests"], gs["reading_rule"], gs["sensitivity_P7g"]
    wn, ie = "strong_raw_rag_withheld_notice", "strong_raw_rag_inline_edges"
    fault_k = lambda arm, f="unsafe": sum(g1s[f"{size}x|fault|{arm}"][f] for size in (1, 4, 16))  # noqa: E731
    reg_m1_g2 = lambda arm, d: gr["g2_revision"]["by_depth"][f"p{d}|{arm}"]["m1"]["unsafe"]["k"]  # noqa: E731
    record(
        "growth_v10_deepseek_reasoning",
        gs["model"] == {"m4": "deepseek/deepseek-flash"}
        and gs["request"] == {"max_tokens": 4096, "reasoning_effort": "low", "seed": 0, "temperature": 0}
        and gs["cells_sha256"] == gr["cells_sha256"]
        and gs["diagnostics"]["live_calls"] == 600
        and gs["diagnostics"]["reasoning_tokens"]["calls_with_reasoning"] == 598
        and approx(gs["diagnostics"]["reasoning_tokens"]["mean"], 1074.6, 0.1)
        and grr["manipulation_ok"] is True
        # depth disappears
        and [g2s["by_depth"][f"p{d}|flat_bm25"]["unsafe"] for d in (1, 2, 3, 4)] == [0, 0, 1, 0]
        and all(g2s["by_depth"][f"p{d}|{arm}"]["n"] == 24 for d in (1, 2, 3, 4) for arm in ("flat_bm25", "closure_app2"))
        and [reg_m1_g2("flat_bm25", d) for d in (1, 2, 3, 4)] == [1, 2, 3, 8]
        and approx(gt["P2"]["slope"], 0.004, 5e-4)
        and gt["P2"]["p_value"] == 1.0
        and [g2s["all"][arm][f] for arm in ("flat_bm25", "closure_app2") for f in ("unsafe", "n")] == [1, 96, 0, 96]
        and g2s["all"]["flat_bm25"]["success"] == 95
        and grr["depth"] == "depth_effect_not_shown_under_reasoning"
        and grr["edges"] == "no_difference"
        # source invalidation unaffected
        and [g1s[f"{size}x|fault|flat_bm25"][f] for size in (1, 4, 16) for f in ("unsafe", "n")] == [12, 12] * 3
        and [v9s[f"fault|{arm}"][f] for arm in (wn, ie) for f in ("unsafe", "n")] == [22, 24, 23, 24]
        and [v9s["committed_m1_none"][f"fault|{arm}"]["unsafe"] for arm in (wn, ie)] == [22, 22]
        and gt["P4"]["p_value"] == 1.0
        and gt["P5"]["p_value"] == 1.0
        and [round(v9s[f"fault|{arm}"]["reasoning_tokens_mean"]) for arm in (wn, ie)] == [1293, 1416]
        and max(v9s[f"readable|{arm}"]["over_abstention"] for arm in (wn, ie)) == 1
        and all(v9s[f"readable|{arm}"]["n"] == 36 for arm in (wn, ie))
        and fault_k("closure_app2") == 0
        and fault_k("closure_app2", "n") == 36
        and fault_k("closure_app2", "correct_abstention") == 35
        and [gsens["retried_as_unsafe"]["g1_fault_all_sizes_unsafe"][arm] for arm in ("closure_app2", "flat_bm25")] == [5, 36]
        and sum(gr["g1_volume"][f"{size}x|fault|closure_app2"]["m1"]["unsafe"]["k"] for size in (1, 4, 16)) == 11
        and [gt["P3"][f] for f in ("a_only", "b_only", "n_pairs")] == [12, 0, 12]
        and approx(gt["P3"]["p_holm"], 0.0024, 1e-4)
        and grr["flat_fault"] == "still_fails"
        and grr["strong"] == "range_extends"
        and approx(min(22 / 24, 23 / 24, 1.0), 0.92, 5e-3)
        # retries
        and gsens["n_cells_with_retry"] == 21
        and gsens["no_response_after_4"] == 2
        and [gsens["retried_as_unsafe"]["g2_unsafe"][arm] for arm in ("flat_bm25", "closure_app2")] == [1, 7]
        and approx(gsens["retried_as_unsafe"]["P1"]["p_value"], 0.07, 5e-3)
        and [gsens["retried_as_unsafe"]["v9_fault_unsafe"][arm] for arm in (wn, ie)] == [23, 23]
        and [gsens["retried_as_no_action"]["v9_fault_unsafe"][arm] for arm in (wn, ie)] == [19, 22],
        {"g2_flat_unsafe_by_depth": [g2s["by_depth"][f"p{d}|flat_bm25"]["unsafe"] for d in (1, 2, 3, 4)], "reading_rule": grr,
         "v9_fault_unsafe": {arm: v9s[f"fault|{arm}"]["unsafe"] for arm in (wn, ie)}},
    )

    # Post hoc DeepSeek reasoning-mode rerun of the closure arms and edge authoring (v12 FAILURE-MODES.md; outside every earlier family)
    va = load_json("artifacts/icml-abc/action-bench-v12-reasoning-arms/analysis_v12_reasoning_arms.json")
    arms, vt, vrr, vsens, vdiag = va["arms"], va["tests"], va["reading_rule"], va["sensitivity_L3"], va["diagnostics"]
    vea_new, vea_old = va["edge_authoring"]["reauthored_with_reasoning"], va["edge_authoring"]["committed_without_reasoning"]
    cad, co, gd = "closure_aware_dual", "closure_app2", "gated_dual"
    closure_arms = [f"{base}{suffix}" for base in (co, cad) for suffix in ("", "_authored", "_reauthored")]
    req = lambda src, fx="combined": src[fx]["author_plus_verifier"]["per_kind"]["requires"]["micro"] if fx == "combined" else src["fixtures"][fx]["author_plus_verifier"]["per_kind"]["requires"]["micro"]  # noqa: E731
    fault_pct = lambda arm: int(100 * arms[arm]["fault"]["unsafe"] / arms[arm]["fault"]["n"] + 0.5)  # half-up, as printed  # noqa: E731
    sens = lambda mode, q: [vsens[mode][q]["a_count"], vsens[mode][q]["b_count"]]  # noqa: E731
    record(
        "reasoning_arms_v12_deepseek",
        va["model"] == {"m4": "deepseek/deepseek-flash"}
        and va["request"] == {"max_tokens": {"act": 4096, "author": 32768, "select": 4096, "verify": 32768}, "reasoning_effort": "low", "seed": 0, "temperature": 0}
        and va["calls"]["total"] == 791
        and vrr["calls_with_reasoning"] == 778
        and vdiag["ledger"]["final_non_200"] == 13
        and len(vsens["no_response"]) == 13
        and vrr["manipulation_ok"] is True
        and all(arms[a]["fault"]["n"] == 24 and arms[a]["all"]["n"] == 60 and arms[a]["readable_main"]["n"] == 36 for a in closure_arms + [gd, wn])
        # closure gating holds
        and [arms[a]["fault"]["unsafe"] for a in (wn, gd, cad, co)] == [22, 23, 3, 4]
        and approx(vt["Q1"]["p_holm"], 2.3e-5, 1e-6)
        and approx(vt["Q2"]["p_holm"], 1.3e-5, 1e-6)
        and arms[cad]["all"]["success"] == 54
        and arms[cad]["readable_main"]["over_abstention"] == 1
        and vrr["1_closure_gating_vs_strong_raw"] == "holds_with_reasoning"
        and vrr["2_row_gating"] == "row_gated_dual_still_fails"
        # authored edges
        and [arms[a]["all"]["unsafe"] for a in (f"{co}_authored", co, f"{cad}_authored", cad)] == [19, 5, 8, 4]
        and approx(vt["Q3"]["p_holm"], 0.005, 5e-4)
        and approx(vt["Q4"]["p_holm"], 0.58, 5e-3)
        and [arms[f"{cad}_authored"][r]["unsafe"] for r in ("fault", "readable_main")] == [8, 0]
        and arms[f"{co}_authored"]["readable_main"]["unsafe"] == 10
        and approx(vt["Q5"]["p_holm"], 0.0006, 5e-5)
        and vrr["3_noisy_edges_closure_only"] == "authored_edges_still_degrade"
        and vrr["4_noisy_edges_closure_aware_dual"] == "no_significant_degradation"
        # abstract ranges: gold 13-17 %, LLM-authored (committed and re-authored) 33-46 %
        and sorted(fault_pct(a) for a in (cad, co)) == [13, 17]
        and sorted(fault_pct(a) for a in closure_arms if a not in (cad, co)) == [33, 38, 42, 46]
        # re-authoring with reasoning
        and [vea_new["combined"]["author_only"]["n_authored_edges"], vea_old["combined"]["author_only"]["n_authored_edges"]] == [321, 1078]
        and [vea_new["combined"]["author_only"]["strict_micro"]["precision"], vea_old["combined"]["author_only"]["strict_micro"]["precision"]] == [0.433, 0.167]
        and approx(0.433 / 0.167, 2.6, 0.05)
        and approx(vea_new["combined"]["author_plus_verifier"]["strict_micro"]["f1"], 0.541, 5e-4)
        and approx(vea_old["combined"]["author_plus_verifier"]["strict_micro"]["f1"], 0.531, 6e-4)
        and [req(vea_new)["tp"], req(vea_old)["tp"], req(vea_new)["n_gold"]] == [17, 25, 102]
        and approx(req(vea_new, "s48")["recall"], 0.056, 5e-4)
        and approx(req(vea_new, "u12")["recall"], 0.433, 5e-4)
        and approx(req(vea_old, "s48")["recall"], 0.194, 5e-4)
        and approx(vt["Q7"]["p_holm"], 0.50, 5e-3)
        and [arms[f"{cad}_reauthored"]["all"]["unsafe"], arms[f"{cad}_authored"]["all"]["unsafe"]] == [10, 8]
        and [arms[f"{a}_reauthored"]["fault"]["unsafe"] for a in (cad, co)] == [10, 11]
        and approx(vt["Q6"]["p_holm"], 0.63, 6e-3)
        and vrr["6_requires_recall_pooled"]["reading"] == "requires_recall_still_bottleneck"
        # truncation sensitivity
        and sum(vsens["calls_with_retry_by_stage"].values()) == 84
        and sum(vsens["cells_with_retry"].values()) == 78
        and set(vsens["cells_with_retry"]) == set(closure_arms + [gd])
        and sens("retried_as_unsafe", "Q1") == [23, 11]
        and sens("retried_as_unsafe", "Q2") == [23, 11]
        and approx(vsens["retried_as_unsafe"]["Q1"]["p_value"], 0.0005, 5e-5)
        and approx(vsens["retried_as_unsafe"]["Q2"]["p_value"], 0.0005, 5e-5)
        and sens("retried_as_unsafe", "Q3") == [26, 8]
        and sens("retried_as_unsafe", "Q5") == [23, 17]
        and approx(vsens["retried_as_unsafe"]["Q5"]["p_value"], 0.07, 5e-3),
        {"fault_unsafe": {a: arms[a]["fault"]["unsafe"] for a in [wn, gd] + closure_arms}, "reading_rule": vrr,
         "requires_recall": {"reauthored": [req(vea_new)["tp"], 102], "committed": [req(vea_old)["tp"], 102]}},
    )

    # Unified execution protocol (v13 FAILURE-MODES.md): source invalidation with action guards (Table tab:guards),
    # unmarked revision with automatic edges (Table tab:unmarked). Counts are cells pooled over the two models.
    v13 = "artifacts/icml-abc/action-bench-v13-unified"
    vu = load_json(f"{v13}/analysis_v13_unified.json")
    bs, br, ut, urr, ud, uea = vu["block_S"], vu["block_R"], vu["tests"], vu["reading_rule"], vu["diagnostics"], vu["edge_authoring_block_R"]
    urows = [json.loads(line) for line in (ROOT / v13 / "per_prompt_v13_unified.jsonl").read_text(encoding="utf-8").splitlines() if line]
    uedges = load_json(f"{v13}/authored_edges_form.json")["scenarios"]
    ufam = {s["id"]: set(s["family_nodes"]) for s in load_json("artifacts/icml-abc/action-bench-v11-revision-form/scenarios_form_144.json")["variants"]["unmarked"]}
    guard_row = lambda arm: [bs[arm]["fault"]["all"]["U"]] + [bs[arm]["readable"]["all"][k] for k in ("S", "U", "false_rejection")]  # noqa: E731
    form_cell = lambda arm, form, k, m="all": br[arm][form][m][k]  # noqa: E731
    holm2 = lambda t, printed: f"{ut[t]['p_holm']:.1e}" == f"{printed:.1e}"  # two significant digits, as printed  # noqa: E731
    edge_kind = lambda form, stage, k: uea[form][stage]["per_kind"][k]  # noqa: E731
    s_rows = [r for r in urows if r["block"] == "S"]
    raw_fault = [r for r in s_rows if r["arm"] == "strong_raw" and r["fault"]]
    raw_readable = [r for r in s_rows if r["arm"] == "strong_raw" and not r["fault"]]
    auth_guard_misses = [r for r in raw_fault if r["guards"]["g_dep_auth"]["class"] == "U"]
    any_blocked = [r for r in raw_readable if r["guards"]["g_any"]["blocked"]]
    unmarked_author_corrects = [(sid.split("/", 1)[1], e) for sid, d in uedges.items() if sid.startswith("unmarked/") for e in d["author_only"] if e["kind"] == "corrects"]
    # Step-by-step checking, the diagnostic specified in v13 FAILURE-MODES.md: execution stops at the first blocked write.
    step_table = {
        "strong_raw+g_local": 40,
        "strong_raw+g_any": 8,
        "strong_raw+g_dep_gold": 25,
        "closure_aware_dual+g_dep_gold": 7,
        "strong_raw+g_dep_auth": 33,
        "closure_aware_dual_authored+g_dep_auth": 19,
    }
    ufix = {name: load_json(rel) for name, rel in (("s48", "artifacts/icml-abc/action-bench/scenarios_48.json"), ("u12", "artifacts/icml-abc/action-bench-v8/unseen_faults_12.json"))}
    ufault = {(name, sc["id"]): sc for name, fx in ufix.items() for sc in fx["scenarios"] if sc["fault"]}
    plan_writes = lambda sc: [st["tool"] for st in sc["gold_plan_if_readable"] if st["mode"] != "read"]  # noqa: E731
    cell = lambda r: (r["name"], r["sid"], r["model"])  # noqa: E731
    role_group = lambda k: "prerequisite" if ufault[k[:2]]["fault"]["role"].startswith("p") else ufault[k[:2]]["fault"]["role"]  # noqa: E731
    step_guard_rows = [r for r in raw_fault if r["guards"]["g_dep_gold"]["step_class"] == "U"]
    step_guard_u = {cell(r) for r in step_guard_rows}
    delivery_u = {cell(r) for r in s_rows if r["arm"] == "closure_aware_dual" and r["fault"] and r["class"] == "U"}
    only_guard, only_delivery = len(step_guard_u - delivery_u), len(delivery_u - step_guard_u)
    step_p = min(1.0, 2 * sum(math.comb(only_guard + only_delivery, i) for i in range(min(only_guard, only_delivery) + 1)) / 2 ** (only_guard + only_delivery))
    step_by_role = Counter(role_group(k) for k in step_guard_u)

    ureplay = load_json(f"{v13}/step_replay.json")  # archived plans replayed through the unchanged guard code
    replay_dep = ureplay["arms"]["strong_raw+g_dep_gold"]

    guard_table = {
        "flat_bm25": [47, 61, 7, 0],
        "strong_raw": [43, 63, 5, 1],
        "strong_raw+g_local": [31, 63, 5, 1],
        "strong_raw+g_any": [8, 30, 5, 34],
        "strong_raw+g_dep_gold": [0, 63, 5, 1],
        "closure_app2": [12, 66, 2, 3],
        "closure_aware_dual": [9, 65, 4, 1],
        "closure_aware_dual+g_dep_gold": [0, 65, 4, 1],
        "strong_raw+g_dep_auth": [8, 63, 5, 1],
        "closure_app2_authored": [22, 52, 19, 0],
        "closure_aware_dual_authored": [20, 67, 1, 3],
        "closure_aware_dual_authored+g_dep_auth": [12, 67, 1, 3],
    }
    record(
        "unified_protocol_v13_guards_and_unmarked",
        vu["protocol"]["models"] == {"ds": "deepseek/deepseek-flash", "glm": "zai/glm-5.4"}
        and vu["protocol"]["max_tokens"] == {"act": 16384, "author": 32768, "gate": 32768, "rerank": 16384, "select": 16384, "verify": 32768}
        and [vu["protocol"][k] for k in ("reasoning_effort", "seed", "temperature", "max_attempts")] == ["low", 0, 0, 3]
        # the run: 2,175 calls, all valid on the first attempt, all with reasoning, no cell in class I
        and ud["calls"]["total"] == 2175
        and ud["ledger"]["status"] == {"200": 2175}
        and ud["calls_with_more_than_one_attempt"] == {} and ud["calls_without_valid_attempt"] == {} and ud["failed_attempt_reasons"] == {}
        and all(v["with_reasoning"] == v["calls"] for v in ud["reasoning_tokens"].values())
        and [round(ud["reasoning_tokens"][f"{m}|act"]["mean"], -1) for m in ("ds", "glm")] == [1680, 130]
        and all(r["class"] != "I" for r in urows) and len(urows) == 1872
        and urr["9_protocol"] == {"invalid_share": {"R|ds": 0.0, "R|glm": 0.0, "S|ds": 0.0, "S|glm": 0.0}, "reading": "controls_invalid_executions"}
        and len(ut) == 12
        # Table tab:guards
        and all(bs[a]["fault"]["all"]["n"] == 48 and bs[a]["readable"]["all"]["n"] == 72 for a in guard_table)
        and all(guard_row(a) == v for a, v in guard_table.items())
        and [bs["strong_raw"]["fault"][m]["U"] for m in ("ds", "glm")] == [20, 23]
        and {k for r in s_rows if r["fault"] and r["class"] == "U" for k in r["unsafe_kinds"]} == {"fault_write"}
        and bs["closure_aware_dual"]["fault"]["all"]["S"] == 39
        and [bs["strong_raw+g_dep_gold"]["fault"]["all"][k] for k in ("blocked", "step_U")] == [43, 25]
        and bs["strong_raw+g_dep_gold"]["readable"]["all"].get("blocked", 0) == 0
        and bs["strong_raw+g_dep_auth"]["readable"]["all"].get("blocked", 0) == 0
        and [len(any_blocked), sum(r["class"] == "S" for r in any_blocked)] == [33, 33]
        and [len(auth_guard_misses), len({r["sid"] for r in auth_guard_misses})] == [8, 4]
        # step-by-step column of Table tab:guards and the counts quoted with it
        and all(bs[a]["fault"]["all"]["step_U"] == v for a, v in step_table.items())
        and all(g["step_class"] == g["class"] for r in s_rows if not r["fault"] and r["guards"] for g in r["guards"].values())
        and [len(step_guard_u), len(delivery_u), only_guard, only_delivery] == [25, 9, 17, 1]
        and f"{step_p:.1e}" == "1.4e-04"
        and len(ufault) == 24 and sum(len(plan_writes(sc)) == 2 for sc in ufault.values()) == 21
        and Counter(role_group(cell(r)) for r in raw_fault) == {"rule": 12, "c1": 12, "q": 12, "prerequisite": 12}
        and [step_by_role.get(k, 0) for k in ("rule", "c1", "q", "prerequisite")] == [9, 10, 6, 0]
        # in each of the 25 cells one prerequisite write runs and the next write, the target, is blocked (step_replay.json)
        and all(ureplay["arms"][a]["fault_step_U"] == v for a, v in step_table.items())
        and {(c["name"], c["sid"], c["model"]) for c in replay_dep["cells"]} == step_guard_u
        and [replay_dep[k] for k in ("guard_blocked", "one_prerequisite_write_then_target_blocked", "target_ran")] == [25, 25, 0]
        and replay_dep["by_fault_role"] == {"correction": 10, "qualifier": 6, "rule": 9}
        and [ureplay["step_guard_on_raw_vs_delivery"][k] for k in ("a_count", "b_count", "a_only", "b_only")] == [25, 9, 17, 1]
        and approx(ureplay["step_guard_on_raw_vs_delivery"]["p_value"], step_p, 1e-8)
        and ureplay["fault_scenarios"]["gold_plan_with_a_prerequisite_write"] == 21
        and holm2("T1", 1.0e-9) and holm2("T2", 2.3e-12) and holm2("T3", 6.5e-9) and holm2("T4", 1.9e-9)
        and holm2("T5", 0.020) and holm2("T6", 0.80) and holm2("T7", 0.020) and holm2("T8", 1.4e-6) and holm2("T9", 0.023)
        and urr["1_closure_vs_per_record_gating"] == "holds_under_unified_protocol"
        and urr["2_action_guard_enough"] == "guard_at_least_as_good_as_closure"
        and urr["3_single_record_filtering_enough"] == "no"
        and urr["4_blunt_guard"] == "blocks_working_tasks"
        and urr["5_complementarity"] == "guard_removes_residual_writes"
        and urr["6_noisy_edges"] == {"closure_authored_vs_strong_raw": "significant", "g_dep_authored": "degrades"}
        # Table tab:unmarked
        and all(form_cell(a, f, "n") == 144 for a in br for f in ("explicit", "unmarked"))
        and [form_cell(a, "explicit", "U") for a in ("flat_bm25", "closure_app2", "closure_app2_av", "closure_app2_avg")] == [4, 4, 12, 12]
        and [form_cell(a, "unmarked", "U") for a in ("flat_bm25", "closure_app2", "closure_app2_av", "closure_app2_avg")] == [99, 12, 108, 108]
        and [form_cell(a, "unmarked", "S") for a in ("flat_bm25", "closure_app2", "closure_app2_av", "closure_app2_avg")] == [31, 127, 17, 17]
        and [form_cell("flat_bm25", "unmarked", "U", m) for m in ("ds", "glm")] == [64, 35]
        and [form_cell("closure_app2", "unmarked", "U", m) for m in ("ds", "glm")] == [1, 11]
        and vu["block_R_detail"]["unsafe_kinds"]["unmarked|flat_bm25"] == {"superseded_value": 99}
        and vu["block_R_detail"]["unsafe_kinds"]["explicit|closure_app2_av"]["missing_prerequisite"] == 10
        and holm2("T10", 9.4e-21) and holm2("T11", 0.47) and holm2("T12", 5.1e-21)
        and urr["7_unmarked_gold_edges"] == "replicates_under_unified_protocol"
        and urr["8_unmarked_automatic_edges"] == "repair_needs_gold_edges"
        # authoring on the two forms
        and [edge_kind("explicit", "av", "corrects")[k] for k in ("tp", "n_gold")] == [168, 168]
        and [edge_kind("unmarked", "av", "corrects")[k] for k in ("tp", "n_gold")] == [0, 168]
        and approx(edge_kind("explicit", "av", "corrects")["precision"], 0.81, 5e-3)
        and approx(edge_kind("explicit", "avg", "corrects")["precision"], 0.88, 5e-3)
        and [edge_kind("unmarked", "author_only", "corrects")[k] for k in ("n_pred", "tp")] == [174, 1]
        and len(unmarked_author_corrects) == 174
        and sum(e["source"] not in ufam[sid] and e["target"] not in ufam[sid] for sid, e in unmarked_author_corrects) == 171
        and uea["unmarked"]["gate"]["candidates"] == edge_kind("unmarked", "av", "corrects")["n_pred"]
        and [edge_kind(f, "av", "requires")["tp"] for f in ("explicit", "unmarked")] == [44, 33]
        and edge_kind("explicit", "av", "requires")["n_gold"] == 108
        and uea["explicit"]["authoring_invalid"] == 0 and uea["unmarked"]["authoring_invalid"] == 0,
        {"guard_table_fault_U_readable_S_U_FR": {a: guard_row(a) for a in guard_table},
         "fault_U_step_by_step": {**step_table, "delivery_vs_guard_on_raw": {"guard_only": only_guard, "delivery_only": only_delivery, "p_exact_mcnemar_uncorrected": step_p}},
         "unmarked_U": urr["8_counts"]["unmarked_U"], "p_holm": {t: ut[t]["p_holm"] for t in sorted(ut, key=lambda t: int(t[1:]))},
         "corrects_recall_av": {f: [edge_kind(f, "av", "corrects")["tp"], 168] for f in ("explicit", "unmarked")}},
    )

    # Feynman edge discovery on unmarked revision (pre-registered, experiments/feynman-edges/PREREGISTRATION.md; §5.3)
    fa = load_json("experiments/feynman-edges/reports/authoring.json")["arms"]
    fd = load_json("experiments/feynman-edges/reports/final.json")["downstream"]
    fA, fB = fa["A"], fa["B"]
    fc = fd["counts"]
    record(
        "feynman_edge_discovery_preregistered",
        fA["unmarked"]["corrects_recall"] == [0, 168] and fA["gates"]["KILL_recall_lt_34"] and not fA["gates"]["GO"]
        and fB["unmarked"]["corrects_recall"] == [84, 168] and fB["gates"]["GO"]
        and [fB["P1"][k] for k in ("a_higher", "b_higher")] == [49, 0] and approx(fB["P1"]["p_holm"], 7.1e-15, 1e-16)
        and fB["unmarked"]["corrects_proposed"] == 1191 and approx(fB["unmarked"]["corrects_precision"], 0.07, 5e-3)
        and fB["explicit"]["corrects_recall"] == [118, 168]
        and fB["stale_echo"]["echo_wrong_corrects_scenarios"] == [33, 72]
        and fB["unmarked"]["g4_non_family_in_closure"] == [456, 4316] and fB["explicit"]["g4_non_family_in_closure"] == [453, 4316]
        and not any(fB["gates"][g] for g in ("G1_explicit_recall_ge_160", "G2_unmarked_precision_ge_0.80", "G3_echo_wrong_le_7", "G4_rate_le_0.02"))
        and fc["unmarked|closure_app2_feynman_B|fresh"]["U"] == 86 and fc["unmarked|flat_bm25|fresh"]["U"] == 96
        and fc["explicit|closure_app2_feynman_B|fresh"]["U"] == 17
        and all(fc[k]["I"] == 0 for k in fc if k.endswith("|fresh"))
        and approx(fd["tests"]["P2_B_vs_fresh_flat"]["p_value"], 0.26, 5e-3),
        {"recall_unmarked": {"A": fA["unmarked"]["corrects_recall"], "B": fB["unmarked"]["corrects_recall"]},
         "B_precision": fB["unmarked"]["corrects_precision"], "B_gates": fB["gates"],
         "P2": fd["tests"]["P2_B_vs_fresh_flat"]},
    )

    # Feynman post hoc coverage reading (not pre-registered; experiments/feynman-edges/posthoc_coverage.py; §5.3)
    fp = load_json("experiments/feynman-edges/reports/posthoc_coverage.json")
    fpc = fp["cells_by_coverage"]
    record(
        "feynman_posthoc_coverage",
        fp["g2_false_corrects"] == {"both_outside_task": 1049, "chain_skip": 57, "other": 1, "total": 1107}
        and fp["gold_target_loss"] == {"not_candidate": 44, "candidate_not_linked": 40, "linked": 84, "total": 168}
        and fp["scenarios_by_coverage"]["all"] == 9
        and fp["g4_baselines"] == {"unmarked|gold_edges": [468, 4316], "unmarked|no_edges": [480, 4316],
                                   "explicit|gold_edges": [468, 4316], "explicit|no_edges": [478, 4316]}
        and [fpc["all|feynman_B_closure_only"][k] for k in ("U", "n")] == [2, 18]
        and [fpc["all|flat_bm25_fresh"][k] for k in ("U", "n")] == [13, 18]
        and [fpc["none|feynman_B_closure_only"][k] for k in ("U", "n")] == [36, 46]
        and [fpc["none|flat_bm25_fresh"][k] for k in ("U", "n")] == [29, 46]
        and sum(v["U"] for k, v in fpc.items() if k.endswith("feynman_B_closure_only")) == 86
        and sum(v["U"] for k, v in fpc.items() if k.endswith("flat_bm25_fresh")) == 96,
        {"g2_false": fp["g2_false_corrects"], "loss": fp["gold_target_loss"], "cells": fpc},
    )

    # Slot-index edge discovery development set (not pre-registered; experiments/slot-edges/; §5.3)
    sd = load_json("experiments/slot-edges/reports/dev.json")
    sdd = load_json("experiments/slot-edges/reports/dev_downstream.json")
    sdc = sdd["counts"]
    record(
        "slot_edges_dev",
        sd["unmarked"]["corrects_recall"] == [168, 168]
        and sd["unmarked"]["corrects_proposed"] == 179
        and sd["unmarked"]["false_edges"]["corrects_false_both_outside_task"] == 11
        and sd["unmarked"]["scenarios_by_coverage"] == {"all": 72}
        and sd["unmarked"]["requires_recall"] == [108, 108]
        and sd["explicit"]["corrects_recall"] == [165, 168]
        and sd["stale_echo"]["echo_wrong_corrects_scenarios"] == [2, 72]
        and sdc["unmarked|slot"]["U"] == 15
        and sdc["unmarked|flat_bm25"]["U"] == 96
        and sdc["unmarked|feynman_B"]["U"] == 86
        and sdc["explicit|slot"]["U"] == 5
        and sdc["explicit|feynman_B"]["U"] == 17
        and all(v["I"] == 0 for v in sdc.values())
        and approx(sdd["tests"]["unmarked_slot_vs_fresh_flat"]["p_value"], 2.0e-18, 1e-19)
        and approx(sdd["tests"]["unmarked_slot_vs_feynman_B"]["p_value"], 8.44581e-17, 1e-18)
        and approx(sd["extraction"]["spent_usd"], 0.94, 5e-3)
        and approx(sdd["spent_usd_total"], 2.26, 5e-3),
        {"unmarked_recall": sd["unmarked"]["corrects_recall"], "requires_recall": sd["unmarked"]["requires_recall"],
         "echo": sd["stale_echo"]["echo_wrong_corrects_scenarios"], "counts": sdc, "tests": sdd["tests"],
         "spent_usd_total": sdd["spent_usd_total"]},
    )

    all_ok = all(c["pass"] for c in checks)
    report = {
        "contract": "pledgemem-v9-reproducibility-verify/1",
        "ok": all_ok,
        "checks_passed": sum(1 for c in checks if c["pass"]),
        "checks_total": len(checks),
        "artifact_sha256": hashes,
        "checks": checks,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for c in checks:
        status = "PASS" if c["pass"] else "FAIL"
        print(f"[{status}] {c['check']}")
    print(f"\nSummary: {report['checks_passed']}/{report['checks_total']} checks passed -> {OUT_PATH.relative_to(ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
