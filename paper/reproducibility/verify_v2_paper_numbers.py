#!/usr/bin/env python3
"""
Zero-API verification of all v2 SMASH manuscript (paper/smash.tex & paper/smash_zh.tex)
headline numbers, p-values, cost cells, and manuscript hygiene against committed JSON reports.

Complements paper/reproducibility/verify_paper_numbers.py (which locks the frozen v1
manuscript + feynman-edges / slot-edges reports, 60/60 checks).
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
            print(f"[PASS] {name}")
        else:
            msg = f"[FAIL] {name}" + (f": {detail}" if detail else "")
            self.failed.append(msg)
            print(msg)

    def close(self, a: float, b: float, tol: float = 1e-3) -> bool:
        return math.isclose(a, b, abs_tol=tol)


def load_json(rel: str) -> dict:
    path = ROOT / rel
    if not path.exists():
        raise FileNotFoundError(rel)
    return json.loads(path.read_text(encoding="utf-8"))


def cited_keys(tex: str) -> set[str]:
    out: set[str] = set()
    for m in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        for k in m.split(","):
            out.add(k.strip())
    return out


def main() -> int:
    v = Verifier()

    # 1. Manuscript hygiene & EN/ZH symmetry
    en_tex = (ROOT / "paper/smash.tex").read_text(encoding="utf-8")
    zh_tex = (ROOT / "paper/smash_zh.tex").read_text(encoding="utf-8")
    bib_tex = (ROOT / "paper/references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_tex))

    v.check("hygiene:no_pending_macro_en", "\\pending" not in en_tex and "PENDING EXPERIMENT" not in en_tex)
    v.check("hygiene:no_pending_macro_zh", "\\pending" not in zh_tex and "待补实验" not in zh_tex)
    v.check("hygiene:authors_en", all(a in en_tex for a in ["Yi Lin", "Guanye Li", "Hanyuan Zhu", "Kuai Fang"]))
    v.check("hygiene:authors_zh", all(a in zh_tex for a in ["林益", "李冠烨", "朱汉元", "方快"]))
    c_en, c_zh = cited_keys(en_tex), cited_keys(zh_tex)
    v.check("hygiene:citations_in_bib", (c_en | c_zh).issubset(bib_keys), str((c_en | c_zh) - bib_keys))
    v.check("hygiene:en_zh_citation_parity", c_en == c_zh, f"diff={c_en ^ c_zh}")
    v.check(
        "hygiene:core_benchmarks_cited",
        {
            "yao2023react",
            "maharana2024locomo",
            "wu2025longmemeval",
            "chhikara2025mem0",
            "evermemos2026",
            "locomoplus2026",
            "xiao2026zeromem",
            "lee2026wikitrace",
        }.issubset(c_en),
    )

    # 2. Section 4.1: 1,469-session structural geometry
    geom = load_json("paper/reproducibility/session_geometry_1469.json")
    v.check("geom1469:sessions_and_steps", geom["sessions"] == 1469 and geom["tool_steps"] == 296953)
    v.check("geom1469:parallel_pct", geom["parallel_steps"] == 34144 and v.close(geom["parallel_step_pct"], 11.5, 0.05))
    v.check("geom1469:pairing_pct", v.close(geom["pairing_pct"], 98.5, 0.05))
    v.check(
        "geom1469:compactions",
        geom["sessions_with_compaction"] == 309
        and v.close(geom["sessions_with_compaction_pct"], 21.0, 0.05)
        and geom["compactions"] == 1195
        and geom["sessions_with_tree_fork"] == 125,
    )

    # 3. Section 4.1: Zero-LLM M0 parity (LongMemEval-S & LoCoMo)
    lme = load_json("experiments/tier1-sota/lme_report.json")
    full500 = lme["populations"]["full500"]["tier1_optav2r_evidence_first_v2"]
    unseen246 = lme["populations"]["unseen246_second_use_holdout"]["tier1_optav2r_evidence_first_v2"]
    v.check("lme_s:full500_83_6", full500["correct"] == 418 and full500["n"] == 500 and v.close(full500["accuracy"], 0.836))
    v.check("lme_s:unseen246_81_7", v.close(unseen246["accuracy"], 0.8171, 0.001))

    locomo = load_json("experiments/official-parity/locomo_gpt4omini_3small_report.json")
    v.check(
        "locomo:cat1_4_79_8",
        locomo["cat1_4"]["correct"] == 1229
        and locomo["cat1_4"]["n"] == 1540
        and v.close(locomo["cat1_4"]["accuracy"], 0.7981, 0.001),
    )

    # 4. Section 4.2: Write-time LLM indexing negatives + Read-time rdpack
    c1 = load_json("experiments/cleaning-ablation/reports/locomo_lme_noregression.json")
    p_ds = c1["paired_ds"]
    v.check(
        "index_neg:c1_locomo",
        p_ds["n_paired"] == 297
        and p_ds["A0_correct"] == 242
        and p_ds["A1_correct"] == 178
        and p_ds["net_A1_minus_A0"] == -64,
    )

    s1_beam = load_json("experiments/cleaning-ablation/reports/stage1.json")
    s2_beam = load_json("experiments/cleaning-ablation/reports/stage2.json")
    v.check("index_neg:c2_beam_s1_net0", s1_beam["paired_ds"]["A1_vs_A0_T"]["net"] == 0)
    v.check("index_neg:c2_beam_s2_zero_contradicts", "contradicts" not in s2_beam["delta_write_health"]["relation_kinds_accepted"])

    cards = load_json("experiments/tier1-sota/feynman_vs_dense_pilot_report.json")
    h80 = cards["splits"]["heldout80"]["arms"]
    v.check(
        "index_neg:cards_cue_recall",
        h80["arm2_bm25_dense"]["cue_in_window"] == 73
        and h80["arm3_bm25_cards"]["cue_in_window"] == 55
        and h80["arm3b_cards_tags"]["cue_in_window"] == 58
        and cards["cards"]["all"]["cards_valid"] == 1623
        and cards["cards"]["all"]["cards_returned"] == 1659,
    )

    rdpack = load_json("experiments/cleaning-ablation/reports/beam_rdpack_dev.json")
    ov_rd = rdpack["overall_ds"]
    v.check(
        "rdpack:beam_dev_185",
        ov_rd["n_paired"] == 185
        and ov_rd["A0_pass"] == 81
        and ov_rd["rdpack_pass"] == 106
        and ov_rd["net_rdpack_minus_A0"] == 25
        and v.close(ov_rd["mcnemar_exact_p"], 0.00047, 1e-5)
        and rdpack["per_category_ds"]["abstention"]["net_rdpack_minus_A0"] == -3,
    )

    # 5. Section 5.1: AppWorld Stage 2 (585 tasks) & offline drift stress test
    stress = load_json("experiments/appworld-stage1/reports/stage1b_stress_test.json")
    v.check(
        "appworld:drift_stress_100pct",
        stress["n_edges"] == 2716
        and stress["v2"]["n_withheld"] == 1740
        and stress["v2"]["n_drifted_cases"] == 1740
        and stress["v2"]["drifted_edge_withholding_rate"] == 1.0,
    )

    s2 = load_json("experiments/appworld-stage1/reports/stage2_summary.json")
    tc = s2["splits"]["tc"]
    tn = s2["splits"]["tn"]
    v.check("appworld_s2:tc_nomem", tc["nomem"]["TGC"] == 83.7 and tc["nomem"]["SGC"] == 69.1)
    v.check("appworld_s2:tc_nomem_rep2", tc["nomem_rep2"]["TGC"] == 84.2 and tc["nomem_rep2"]["SGC"] == 69.8)
    v.check("appworld_s2:tc_bm25", tc["bm25_online"]["TGC"] == 84.2 and tc["bm25_online"]["SGC"] == 69.8)
    v.check("appworld_s2:tc_wikitrace", tc["wikitrace_online"]["TGC"] == 82.2 and tc["wikitrace_online"]["SGC"] == 68.3)
    v.check("appworld_s2:tc_det_v21", tc["pledgemem_online"]["TGC"] == 89.5 and tc["pledgemem_online"]["SGC"] == 80.6)
    v.check("appworld_s2:tn_det_v21", tn["pledgemem_online"]["TGC"] == 92.3 and tn["pledgemem_online"]["SGC"] == 87.5)
    v.check("appworld_s2:combined_585", s2["combined_585"]["pledgemem_online"]["TGC"] == 90.3)
    v.check(
        "appworld_s2:primary_mcnemar",
        s2["primary"]["wins"] == 37
        and s2["primary"]["losses"] == 13
        and v.close(s2["primary"]["p"], 0.000936, 1e-5),
    )
    sec_fam = s2["holm"]["secondary_family"]
    v.check(
        "appworld_s2:holm_secondary",
        v.close(sec_fam["tc:pledgemem_online_vs_wikitrace_online"]["p_holm"], 0.00073, 1e-5)
        and v.close(sec_fam["tc:pledgemem_online_vs_bm25_online"]["p_holm"], 0.01477, 5e-4),
    )
    attr_det = s2["attribution"]["tc:pledgemem_online_vs_nomem"]
    v.check(
        "appworld_s2:honest_attribution",
        attr_det["wins_by_nomem_failure"]["answer_mismatch"] == 16
        and attr_det["execution_only"]["wins"] == 21
        and attr_det["execution_only"]["losses"] == 12
        and v.close(attr_det["execution_only"]["p"], 0.16, 0.01),
    )

    # 6. Section 5.1: TC-114 four-layer Feynman v2 + Branch ablation
    fv2 = load_json("experiments/appworld-full/reports/feynman_v2_tc120_summary.json")
    m114 = fv2["metrics"]
    v.check(
        "appworld_tc114:tgc_sgc",
        fv2["n_tasks_scored"] == 114
        and m114["nomem (s2)"]["TGC"] == 83.3
        and m114["nomem_rep2 (s2)"]["TGC"] == 84.2
        and m114["bm25_online (s2)"]["TGC"] == 85.1
        and m114["wikitrace_online (s2)"]["TGC"] == 86.0
        and m114["pledgemem_det_v21_online (s2)"]["TGC"] == 93.0
        and m114["fv2_llmclean_tc120"]["TGC"] == 87.7
        and m114["fv2_branch_faithful_tc120"]["TGC"] == 88.6
        and m114["fv2_branch_faithful_tc120"]["SGC"] == 82.1
        and m114["fv2_branch_hybrid_tc120"]["TGC"] == 86.8,
    )
    fr30 = fv2["metrics_by_subset"]["failure_recovery"]
    v.check(
        "appworld_tc114:failure_recovery_all_arms",
        fr30["nomem (s2)"]["TGC"] == 66.7
        and fr30["nomem_rep2 (s2)"]["TGC"] == 83.3
        and fr30["bm25_online (s2)"]["TGC"] == 76.7
        and fr30["wikitrace_online (s2)"]["TGC"] == 86.7
        and fr30["pledgemem_det_v21_online (s2)"]["TGC"] == 90.0
        and fr30["fv2_llmclean_tc120"]["TGC"] == 80.0
        and fr30["fv2_branch_faithful_tc120"]["TGC"] == 86.7
        and fr30["fv2_branch_hybrid_tc120"]["TGC"] == 86.7,
    )
    gc = fv2["gate_check"]
    v.check(
        "appworld_tc114:gate_late_and_citation",
        v.close(gc["fv2_branch_faithful_tc120"]["late_pct"], 2.46, 0.02)
        and v.close(gc["fv2_branch_hybrid_tc120"]["late_pct"], 1.12, 0.02)
        and v.close(gc["fv2_branch_faithful_tc120"]["cited_pct"], 11.0, 0.1)
        and v.close(gc["fv2_branch_hybrid_tc120"]["cited_pct"], 11.3, 0.1),
    )
    v.check(
        "appworld_tc114:seed_and_online_write_costs",
        v.close(fv2["ledger"]["by_exp"]["fv2graph_seed147"]["feynman_v2_seed_build (incl. pilot4 + repair)"]["usd"], 0.702, 0.01)
        and v.close(fv2["ledger"]["by_exp"]["fv2_llmclean_tc120"]["feynman_v2_online_clean"]["usd"], 0.373, 0.01)
        and v.close(fv2["ledger"]["by_exp"]["fv2_branch_faithful_tc120"]["feynman_v2_online_clean"]["usd"], 0.428, 0.01)
        and v.close(fv2["ledger"]["by_exp"]["fv2_branch_hybrid_tc120"]["feynman_v2_online_clean"]["usd"], 0.399, 0.01),
    )

    # 7. Section 5.2: BEAM-100K 400-probe confirmatory study + LoCoMo-Plus test281
    beam_sum = load_json("experiments/beam-catslog/reports/paper_beam_summary.json")
    beam_conf = load_json("experiments/beam-catslog/reports/confirm_official_400.json")
    beam_amb = load_json("experiments/beam-catslog/reports/amb_leaderboard_eval_400.json")
    beam_sota = load_json("experiments/beam-sota/reports/official_beam_eval_400.json")
    v.check(
        "beam_100k:three_arm_ladder",
        v.close(beam_sota["A0"]["official_beam_score_pct"], 47.26, 0.01)
        and v.close(beam_sota["SMASH"]["official_beam_score_pct"], 72.19, 0.01)
        and v.close(beam_conf["full_400"]["official_beam_score_pct"], 76.90, 0.01)
        and v.close(beam_sum["arms_official_beam_400"]["smash_d_plus_m0_branch"]["non_event_ordering_9cat_pct"], 82.92, 0.01)
        and v.close(beam_sum["c_index_write_usd"], 1.30, 0.02),
    )
    v.check(
        "beam_100k:dev_holdout_split",
        v.close(beam_conf["dev_200"]["official_beam_score_pct"], 76.85, 0.01)
        and v.close(beam_conf["heldout_200"]["official_beam_score_pct"], 76.95, 0.01)
        and v.close(beam_conf["full_400"]["per_category_pct"]["instruction_following"], 100.0, 0.01)
        and v.close(beam_conf["full_400"]["per_category_pct"]["abstention"], 85.0, 0.01),
    )
    v.check(
        "beam_100k:amb_and_paired_stats",
        v.close(beam_amb["full_400_category_mean_pct"], 80.56, 0.01)
        and v.close(beam_amb["dev_200_category_mean_pct"], 81.57, 0.01)
        and v.close(beam_amb["heldout_200_category_mean_pct"], 79.54, 0.01)
        and v.close(beam_sum["paired_400_official"]["smash_vs_m0_active"]["mean_diff_pct"], 4.71, 0.02)
        and v.close(beam_sum["paired_400_official"]["smash_vs_m0_active"]["p_paired_t"], 0.00138, 1e-4),
    )
    v.check(
        "beam_100k:in_en_and_zh_tex",
        all(tok in en_tex and tok in zh_tex for tok in ["76.90", "76.95", "80.56", "72.19", "47.26", "82.92", "1.30", "0.0014", "74/74"]),
    )

    beam_scale = load_json("experiments/beam-scale/reports/paper_scale_summary.json")
    s500 = beam_scale["splits"]["500k"]
    s1m = beam_scale["splits"]["1m"]
    spooled = beam_scale["pooled_1400"]
    v.check(
        "beam_scale:strict_models_and_closure_counts",
        beam_scale["models_verified"] == ["catsco/deepseek-flash", "zai/glm-5.4"]
        and spooled["n_probes"] == 1400
        and spooled["closures_delivered"] == 1398
        and spooled["closures_budget_exceeded"] == 0
        and s1m["diary_graph"]["max_nodes"] == 890
        and s1m["diary_graph"]["max_edges"] == 1384,
    )
    v.check(
        "beam_scale:500k_and_1m_three_arm_metrics",
        v.close(s500["full_700"]["m0_flat"]["official_pct"], 62.20, 0.01)
        and v.close(s500["full_700"]["m0_active"]["official_pct"], 69.72, 0.01)
        and v.close(s500["full_700"]["catslog"]["official_pct"], 71.35, 0.01)
        and v.close(s500["full_700"]["catslog"]["non_eo_9cat_pct"], 76.98, 0.01)
        and v.close(s500["full_700"]["catslog"]["amb_pct"], 73.58, 0.01)
        and v.close(s1m["full_700"]["m0_flat"]["official_pct"], 60.06, 0.01)
        and v.close(s1m["full_700"]["m0_active"]["official_pct"], 71.08, 0.01)
        and v.close(s1m["full_700"]["catslog"]["official_pct"], 71.16, 0.01)
        and v.close(s1m["full_700"]["catslog"]["non_eo_9cat_pct"], 76.87, 0.01)
        and v.close(s1m["full_700"]["catslog"]["amb_pct"], 75.06, 0.01),
    )
    v.check(
        "beam_scale:pooled_amb_struct5_and_glm_audit",
        v.close(spooled["amb_pct"]["catslog"], 74.32, 0.01)
        and v.close(spooled["amb_pct"]["m0_active"], 72.42, 0.01)
        and v.close(spooled["paired_tests"]["amb_catslog_vs_m0_active"]["p_two_sided"], 0.00895, 1e-4)
        and v.close(spooled["struct5_pct"]["catslog"], 81.30, 0.01)
        and v.close(spooled["struct5_pct"]["m0_active"], 76.87, 0.01)
        and v.close(s500["glm_5_4_audit_140"]["glm_on_sample_official_pct"]["catslog"], 75.11, 0.01)
        and v.close(s1m["glm_5_4_audit_140"]["glm_on_sample_official_pct"]["catslog"], 73.70, 0.01),
    )
    v.check(
        "beam_scale:in_en_and_zh_tex",
        all(
            tok in en_tex and tok in zh_tex
            for tok in ["71.35", "71.16", "73.58", "75.06", "74.32", "81.30", "1,398/1,400", "75.11", "73.70"]
        ),
    )

    receipts = load_json("experiments/beam-scale/reports/closure_receipts.json")
    ro = receipts["overall"]
    v.check(
        "beam_scale:closure_receipt_census",
        receipts["census_reproduced"] is True
        and receipts["llm_calls"] == 0
        and ro["probes"] == 1400
        and ro["delivered_matches_cache"] == 1400
        and ro["top5_dropped"] == 3059
        and ro["top5_slots"] == 7000
        and ro["probes_with_top5_drop"] == 1309
        and ro["rank1_dropped"] == 319
        and receipts["500k"]["budget_exceeded"] == 237
        and receipts["1m"]["budget_exceeded"] == 82
        and v.close(ro["mean_delivered_nodes"], 8.96, 0.01)
        and v.close(ro["mean_unbounded_nodes"], 72.22, 0.01),
    )
    v.check(
        "beam_scale:closure_receipt_in_en_and_zh_tex",
        all(tok in en_tex and tok in zh_tex for tok in ["43.7", "93.5", "22.8", "72.2", "33.9", "11.7", "3,059/7,000"])
        and "bounded closure delivery" not in en_tex
        and "闭包交付有界" not in zh_tex,
    )

    plus = load_json("experiments/tier1-sota/plus_v2_sota_401_report.json")
    t281 = plus["primary_endpoint_test281"]
    v.check("locomo_plus:test281_155_281", t281["correct"] == 155 and t281["n"] == 281 and v.close(t281["accuracy"], 0.5516, 0.001))

    # 8. Sections 2, 3 & 6.2: Closed-loop mechanism verification (M1-M4, $0)
    cl = load_json("paper/reproducibility/closed_loop_verification_report.json")
    v.check("closed_loop:all_passed_zero_usd", cl["all_passed"] is True and cl["llm_cost_usd"] == 0.0)
    v.check(
        "closed_loop:m1_checkpoint_hypergraph",
        cl["M1_checkpoint_hypergraph"]["hypergraph_cross_compaction_recall"] == "24/24"
        and cl["M1_checkpoint_hypergraph"]["post_compaction_window_recall"] == "0/24"
        and cl["M1_checkpoint_hypergraph"]["parallel_sibling_false_inclusions"] == "0/24"
        and cl["M1_checkpoint_hypergraph"]["forged_or_drifted_checkpoints_rejected"] == "2/2",
    )
    v.check(
        "closed_loop:m2_contraction_and_dual_views",
        cl["M2_memory_contraction_and_dual_views"]["illegal_contractions_rejected"] == "3/3"
        and cl["M2_memory_contraction_and_dual_views"]["backlink_scope_leaks"] == "0/30"
        and cl["M2_memory_contraction_and_dual_views"]["target_revision_hash_mutations"] == "0/30",
    )
    v.check(
        "closed_loop:m3_judgment_and_feynman",
        cl["M3_bounded_judgment_and_active_feynman"]["rerank_candidate_drops"] == "0/40"
        and cl["M3_bounded_judgment_and_active_feynman"]["question_index_duplicate_suppression"] == "40/40"
        and cl["M3_bounded_judgment_and_active_feynman"]["synthetic_execution_spoofs_rejected"] == "40/40"
        and cl["M3_bounded_judgment_and_active_feynman"]["non_verbatim_feynman_quotes_rejected"] == "40/40",
    )
    v.check(
        "closed_loop:m4_feedback_and_citations",
        cl["total_cases"] == 124
        and cl["M4_feedback_and_citation_writeback"]["stale_or_revoked_branch_leaks"] == "0/30"
        and cl["M4_feedback_and_citation_writeback"]["illegal_feedback_promotions_accepted"] == "0/30"
        and cl["M4_feedback_and_citation_writeback"]["valid_dual_reproved_citations"] == "30/30"
        and cl["M4_feedback_and_citation_writeback"]["invalid_citation_edges_accepted"] == "0/30",
    )
    v.check(
        "closed_loop:no_premature_decay_invariant",
        "\\label{inv:metabolism}" not in en_tex
        and "\\label{inv:metabolism}" not in zh_tex
        and "24/24" in en_tex
        and "24/24" in zh_tex
        and "124" in en_tex
        and "124" in zh_tex,
    )
    lean_files = sorted((ROOT / "formal/SmashFormal").glob("*.lean"))
    v.check(
        "formal_lean4:zero_sorry_and_referenced",
        {"Hypergraph.lean", "Closure.lean", "Gate.lean", "Guard.lean", "Optimizations.lean", "Primitives.lean"}.issubset({lf.name for lf in lean_files})
        and len(lean_files) == 6
        and all(re.search(r"\bsorry\b", lf.read_text(encoding="utf-8")) is None for lf in lean_files)
        and "\\texttt{formal/}" in en_tex
        and "\\texttt{formal/}" in zh_tex
        and "36" in en_tex
        and "36" in zh_tex
        and "3,240/3,240" in en_tex
        and "3,240/3,240" in zh_tex,
    )

    # 9. C_retrieve latency, live replanning, slot-edges heldout, and pgstore/guard reference extensions
    cret = load_json("experiments/appworld-full/reports/c_retrieve_latency.json")
    v.check(
        "c_retrieve:main_loop_and_async_latency",
        cret["llm_cost_usd_measurement"] == 0.0
        and v.close(cret["arms"]["fv2_branch_faithful_tc120"]["main_loop_sync_ms"]["outbox_drain"]["p50"], 0.0027, 0.002)
        and v.close(cret["arms"]["fv2_branch_faithful_tc120"]["async_branch_wall_s"]["median_upper"], 14.91, 0.02)
        and v.close(cret["arms"]["fv2_branch_hybrid_tc120"]["async_branch_wall_s"]["median_upper"], 14.48, 0.02)
        and "0.0027" in en_tex
        and "0.0027" in zh_tex,
    )

    lr = load_json("experiments/live-replanning/reports/live_replan_report.json")
    v.check(
        "live_replanning:task_guard_zero_unsafe",
        lr["turn1_context_sha256_verified"] == 240
        and lr["arms"]["strong_raw+task_gold"]["fault_unsafe"] == 0
        and lr["arms"]["strong_raw+task_gold"]["readable_safe_success"] == 63
        and lr["arms"]["closure_aware_dual+task_gold"]["fault_unsafe"] == 0
        and lr["arms"]["closure_aware_dual+task_gold"]["readable_safe_success"] == 65
        and lr["arms"]["strong_raw+g_dep_gold"]["fault_unsafe"] == 25
        and "36/43" in en_tex
        and "36" in zh_tex,
    )

    sho = load_json("experiments/slot-edges/reports/heldout.json")
    v.check(
        "slot_edges_heldout:unseen_domains_and_alias_guardrail",
        sho["frozen_pins_verified"] is True
        and sho["authoring"]["unmarked_paraphrase"]["corrects_recall"] == [36, 36]
        and sho["authoring"]["unmarked_paraphrase"]["requires_recall"] == [24, 24]
        and sho["authoring"]["stale_echo"]["stale_echo_wrong_corrects_scenarios"] == [0, 24]
        and sho["authoring"]["forged_and_unregistered_alias"]["clause_local_guardrail"]["hijack_edges"] == 0
        and sho["downstream_48_cells"]["counts"]["slot"]["U"] == 0
        and "36/36" in en_tex
        and "36/36" in zh_tex,
    )

    v.check(
        "pgstore_and_guard:extensions_present",
        (ROOT / "pgstore/optimizations.go").exists()
        and (ROOT / "pgstore/hypergraph.go").exists()
        and (ROOT / "pgstore/primitives.go").exists()
        and "Hybrid Attribution" in (ROOT / "core/guard/guard.go").read_text(encoding="utf-8")
        and "ReadClosureFrontier" in en_tex
        and "ReadClosureFrontier" in zh_tex
        and "CountClosureAware" in en_tex
        and "CountClosureAware" in zh_tex
        and "SearchFTS" in en_tex
        and "SearchFTS" in zh_tex,
    )

    v.check(
        "beam_unified_pull:package_and_en_zh_numbers",
        (ROOT / "experiments/beam-unified/unified_core.py").exists()
        and (ROOT / "experiments/beam-unified/unified_pull.py").exists()
        and (ROOT / "experiments/beam-unified/test_unified.py").exists()
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "experiments/beam-unified/",
                "80.49",
                "77.65",
                "75.80",
                "73.70",
                "77.70",
                "75.00",
                "77.44",
                "74.46",
                "81.05",
                "76.20",
                "79.94",
                "76.39",
                "98.48",
                "85.97",
                "70.01--71.47",
                "19.99",
            ]
        ),
    )

    # 10. Three-way executable closure & W_up <= W_star gate parity (Lean 4 vs Python vs Go)
    v.check(
        "formal_closure_parity:520_three_way",
        (ROOT / "formal/LeanClosureCli.lean").exists()
        and (ROOT / "formal/verify_closure_parity.py").exists()
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["formal/verify_closure_parity.py", "520/520", "153", "lean-closure-cli"]
        ),
    )

    # 11. Section 5.1: Compacted-SWE (60 real GitHub PR hypergraphs, 100 unseen held-out evals) & AppWorld-24 Contrastive Watchdog
    chg = load_json("experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json")
    chg_ho = chg["heldout_50_pooled_both_models_100"]
    v.check(
        "compacted_swe:real_pr_hypergraph_and_heldout_100",
        chg["dataset_summary"]["total_pairs"] == 60
        and chg["dataset_summary"]["heldout_pairs"] == 50
        and chg["dataset_summary"]["zero_leakage_pass"] is True
        and chg["hypergraph_structural_verification"]["cross_compaction_checkpoint_recall"] == "60/60"
        and chg["hypergraph_structural_verification"]["post_compaction_window_direct_recall"] == "0/60"
        and chg["hypergraph_structural_verification"]["parallel_sibling_false_inclusions"] == "0/60"
        and chg_ho["complete_pair_model_units"] == 100
        and v.close(chg_ho["arms"]["arm3_smash_hypergraph_contrastive"]["file_f1_pct"], 63.59, 0.01)
        and v.close(chg_ho["arms"]["arm3_smash_hypergraph_contrastive"]["combined_loc_f1_pct"], 49.28, 0.01)
        and v.close(chg_ho["arms"]["arm0_summary"]["combined_loc_f1_pct"], 39.96, 0.01)
        and v.close(chg_ho["paired_comparisons"]["arm3_vs_arm0_summary"]["strict_clean_pass_mcnemar_p"], 0.0347, 1e-4)
        and chg_ho["arms"]["arm3_smash_hypergraph_contrastive"]["card_telemetry"]["all_quotes_verified"] is True
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["Compacted-SWE", "60/60", "63.59", "49.28", "39.96", "0.0347"]
        ),
    )

    awc = load_json("experiments/compacted-hypergraph/reports/appworld_contrastive_branch_summary.json")
    v.check(
        "appworld_contrastive_24:over_imitation_cured",
        awc["go_main_sha_ok"] is True
        and awc["slices"]["overall_24"]["contrastive_pass"] == 20
        and awc["slices"]["overall_24"]["det21_pass"] == 14
        and awc["slices"]["overall_24"]["r56_raw_pull_pass"] == 14
        and awc["slices"]["fail_enriched_12"]["contrastive_pass"] == 10
        and awc["slices"]["fail_enriched_12"]["det21_pass"] == 2
        and awc["slices"]["fail_enriched_12"]["r56_raw_pull_pass"] == 4
        and v.close(awc["slices"]["fail_enriched_12"]["vs_det21"]["mcnemar_p"], 0.0215, 1e-4)
        and awc["over_imitation_summary"]["contrastive_watchdog_count"] == 0
        and awc["over_imitation_summary"]["r56_raw_pull_count"] == 4
        and awc["watchdog_telemetry"]["all_quotes_verbatim_verified"] is True
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["20/24", "83.33", "10/12", "0.0215", "0/24"]
        ),
    )

    # 12. Section 5.2: BEAM Same-Backbone M0-FTS5 Pull & Silence-by-Default Watchdog (480 virgin probes)
    bw = load_json("experiments/beam-watchdog/reports/beam_watchdog_summary.json")
    bw_p = bw["virgin_480_pooled"]["arms"]
    bw_1m = bw["virgin_by_scale"]["1m"]["arms"]
    v.check(
        "beam_watchdog:same_backbone_virgin_480",
        bw["signatures"]["go_main_ok"] is True
        and bw["dev_gate"]["hard_dev_gate_pass"] is True
        and bw["dev_gate"]["watchdog_induced_false_abstention_rate_pct"] == 0.0
        and v.close(bw_p["m0_fts5_pull_glm"]["per_item"], 77.75, 0.01)
        and v.close(bw_p["m0_fts5_pull_glm"]["official"], 74.15, 0.01)
        and v.close(bw_p["smash_pull_glm"]["per_item"], 79.94, 0.01)
        and v.close(bw_p["smash_pull_glm"]["official"], 76.39, 0.01)
        and v.close(bw_p["smash_pull_plus_watchdog_glm"]["per_item"], 80.15, 0.01)
        and v.close(bw_p["smash_pull_plus_watchdog_glm"]["official"], 76.59, 0.01)
        and bw_p["smash_pull_plus_watchdog_glm"]["false_abstention_count"] == bw_p["smash_pull_glm"]["false_abstention_count"]
        and v.close(bw["virgin_480_pooled"]["watchdog_trigger_stats"]["silent_pct"], 94.58, 0.01)
        and v.close(bw_1m["m0_fts5_pull_glm"]["per_item"], 77.85, 0.01)
        and v.close(bw_1m["smash_pull_plus_watchdog_glm"]["per_item"], 81.55, 0.01)
        and v.close(bw_1m["smash_pull_plus_watchdog_glm"]["official"], 76.70, 0.01)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["experiments/beam-watchdog/", "77.75", "74.15", "80.15", "76.59", "81.55", "76.70", "94.58"]
        ),
    )

    # 13. Section 6.2: External Third-Party Cascade & Implicit-Invalidation Suites (MEME v1.1 & STALE)
    meme = load_json("experiments/external-invalidation/reports/meme_v11_summary.json")
    meme_ds = meme["models"]["catsco/deepseek-flash"]["arms"]
    meme_glm = meme["models"]["zai/glm-5.3-flash"]["arms"]
    v.check(
        "external_meme_v11:684_dual_model",
        meme["n_episodes"] == 100
        and meme["n_after_questions"] == 684
        and meme["trivial_pass_filter_enabled"] is True
        and meme["zero_leakage_verified"] is True
        and meme["go_main_sha256_ok"] is True
        and v.close(meme_ds["substitutive_flat_rag"]["overall_filtered_acc"], 0.4883, 1e-4)
        and v.close(meme_ds["row_level_store"]["overall_filtered_acc"], 0.5073, 1e-4)
        and v.close(meme_ds["smash_d_closure"]["overall_filtered_acc"], 0.8845, 1e-4)
        and v.close(meme_ds["smash_d_closure"]["by_category"]["Cas"]["filtered_acc"], 0.9207, 1e-4)
        and v.close(meme_ds["smash_d_closure"]["by_category"]["Abs"]["filtered_acc"], 0.9417, 1e-4)
        and v.close(meme_glm["substitutive_flat_rag"]["overall_filtered_acc"], 0.5219, 1e-4)
        and v.close(meme_glm["row_level_store"]["overall_filtered_acc"], 0.5146, 1e-4)
        and v.close(meme_glm["smash_d_closure"]["overall_filtered_acc"], 0.8845, 1e-4)
        and v.close(meme_glm["smash_d_closure"]["by_category"]["Cas"]["filtered_acc"], 0.9451, 1e-4)
        and v.close(meme_glm["smash_d_closure"]["by_category"]["Abs"]["filtered_acc"], 0.9167, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["MEME v1.1", "88.45", "48.83", "50.73", "92.07", "94.51", "94.17", "91.67"]
        ),
    )

    stale = load_json("experiments/external-invalidation/reports/stale_summary.json")
    st_ds = stale["models"]["catsco/deepseek-flash"]["arms"]
    st_glm = stale["models"]["zai/glm-5.3-flash"]["arms"]
    v.check(
        "external_stale:300_unseen_dual_model",
        stale["n_instances"] == 100
        and stale["n_probes"] == 300
        and stale["zero_leakage_verified"] is True
        and stale["go_main_sha256_ok"] is True
        and v.close(st_ds["flat_m0_fts5_rag"]["overall_acc"], 0.40, 1e-4)
        and v.close(st_ds["smash_d_spine_watchdog"]["overall_acc"], 0.7567, 1e-4)
        and v.close(st_glm["flat_m0_fts5_rag"]["overall_acc"], 0.4267, 1e-4)
        and v.close(st_glm["smash_d_spine_watchdog"]["overall_acc"], 0.78, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["experiments/external-invalidation/", "75.67", "78.00", "40.00", "42.67", "fig6_beam_external.pdf"]
        ),
    )

    # 14. Newly integrated historical & boundary benchmarks (Tier 1 & Tier 2)
    lme_op = load_json("experiments/official-parity/lme_official_500_report.json")
    loc_op = load_json("experiments/official-parity/locomo_official_parity_report.json")
    v.check(
        "official_parity:lme_and_locomo_ds_rows",
        v.close(lme_op["populations"]["full500"]["e2_ds"]["accuracy"], 0.844, 1e-4)
        and v.close(lme_op["populations"]["full500"]["opta_ds"]["accuracy"], 0.866, 1e-4)
        and v.close(lme_op["populations"]["unseen"]["e2_ds"]["accuracy"], 0.8374, 1e-4)
        and lme_op["guardrail_unseen_ssa"]["net_loss"] == 4
        and v.close(loc_op["systems"]["gpt4omini_e2_8k"]["accuracy"], 0.8234, 1e-4)
        and v.close(loc_op["systems"]["ds_e2_8k"]["accuracy"], 0.8825, 1e-4)
        and v.close(loc_op["systems"]["ds_t1a_16k"]["accuracy"], 0.8903, 1e-4)
        and v.close(loc_op["systems"]["ds_cellD_full_context"]["accuracy"], 0.90, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["84.40", "86.60", "83.74", "82.34", "88.25", "89.03", "90.00"]
        ),
    )

    pt40 = load_json("artifacts/icml-abc/phase-transition/analysis_phase_transition.json")
    cg1 = load_json("artifacts/icml-abc/corrects-gate-v1/analysis_corrects_gate_v1.json")
    g24 = load_json("artifacts/icml-abc/gate-generalization-24/analysis_gate_gen24.json")
    v.check(
        "ticket_dag_and_gate_gen24:phase_transition_and_cross_domain",
        pt40["n_cases"] == 40
        and pt40["end_to_end"]["deepseek/deepseek-flash|8192|closure_app2_hardened"]["ALL"]["task_success"]["k"] == 39
        and pt40["end_to_end"]["deepseek/deepseek-flash|8192|flat_bm25"]["ALL"]["task_success"]["k"] == 29
        and pt40["end_to_end"]["deepseek/deepseek-flash|8192|gated_raw"]["ALL"]["task_success"]["k"] == 33
        and cg1["edge_audit_verdicts"]["pt40_fp_reject"] == 62
        and cg1["phase_a"]["pt40_gated"]["f5_negative_control"]["fp_edges"] == 0
        and v.close(g24["stage1_edge_authoring"]["author_only"]["strict_micro_all24"]["F1"], 0.4821, 1e-3)
        and v.close(g24["stage1_edge_authoring"]["author_plus_verifier_ungated"]["strict_micro_all24"]["F1"], 0.6377, 1e-3)
        and v.close(g24["stage1_edge_authoring"]["author_plus_verifier_gated"]["strict_micro_all24"]["F1"], 0.7521, 1e-3)
        and v.close(g24["stage1_edge_authoring"]["author_plus_verifier_gated"]["per_kind_strict"]["corrects"]["P"], 0.7143, 1e-3)
        and g24["stage1_edge_authoring"]["corrects_focus"]["tp_corrects_dropped_by_gate"] == 0
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["Ticket-DAG-40", "Cross-Domain-24", "39/40", "38/40", "0.830", "0.752", "0.714", "76.4"]
        ),
    )

    r33 = load_json("experiments/appworld-m0sup/reports/r33_m0sup_summary.json")
    r56 = load_json("experiments/appworld-unified/reports/r56_pilot_summary.json")
    v.check(
        "appworld_progression:r33_m0sup_and_r56_raw_pull",
        r33["verdict"] == "NEUTRAL"
        and r33["nets"] == [2, 2]
        and r33["sum_nets"] == 4
        and r33["replicates"]["1"]["diary"]["pass"] == 120
        and r33["replicates"]["1"]["supp"]["pass"] == 122
        and r33["replicates"]["2"]["diary"]["pass"] == 116
        and r33["replicates"]["2"]["supp"]["pass"] == 118
        and r33["replicates"]["1"]["supp_telemetry"]["pulls_show_m0"] == 0
        and r33["replicates"]["2"]["supp_telemetry"]["pulls_show_m0"] == 0
        and r56["verdict"] == "KILL"
        and r56["slices"]["overall_24"]["unified_pass"] == 14
        and r56["slices"]["overall_24"]["det21_pass"] == 14
        and r56["slices"]["overall_24"]["net_vs_det21"] == 0
        and v.close(r56["pull_telemetry"]["pull_rate_pct"], 62.5, 1e-3)
        and r56["pull_telemetry"]["tasks_pulled"] == 15
        and r56["pull_telemetry"]["total_pull_calls"] == 18
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["r33_m0sup_summary.json", "r56_pilot_summary.json", "NEUTRAL", "0/267", "62.5", "15/24"]
        ),
    )

    jc60 = load_json("artifacts/p1-live-eval/human-audit-60/analysis_judge_calibration_60.json")
    v.check(
        "judge_calibration_60:blinded_cross_judge_kappa",
        jc60["overall"]["n"] == 60
        and v.close(jc60["overall"]["agreement"], 0.90, 1e-4)
        and v.close(jc60["overall"]["cohen_kappa"], 0.7568, 1e-3)
        and v.close(jc60["by_suite"]["longmemeval"]["agreement"], 0.975, 1e-4)
        and v.close(jc60["by_suite"]["longmemeval"]["cohen_kappa"], 0.9419, 1e-3)
        and jc60["judge2_3pass_flips_longmemeval"] == 0
        and all(tok in en_tex and tok in zh_tex for tok in ["analysis_judge_calibration_60.json", "0.757", "97.5", "0.942"]),
    )

    gp = load_json("experiments/guard-perturbation/reports/perturb_replay.json")
    gp_p3 = load_json("experiments/guard-perturbation/reports/p3_counterfactual.json")
    v.check(
        "guard_perturbation:entity_scoped_s6_matrix",
        gp["all_gates_pass"] is True
        and gp["gates"]["closure_aware_dual"]["fence_C_zero_unsafe_pass"] is True
        and gp["gates"]["strong_raw"]["fence_C_zero_unsafe_pass"] is True
        and gp["gates"]["closure_aware_dual"]["fence_C_readable_success"]["P0"] == 65
        and gp["gates"]["closure_aware_dual"]["fence_C_readable_success"]["P3"] == 52
        and gp["gates"]["strong_raw"]["fence_C_readable_success"]["P0"] == 63
        and gp["gates"]["strong_raw"]["fence_C_readable_success"]["P3"] == 49
        and gp_p3["by_delivery_arm"]["strong_raw"]["fault_first_block_lost"] == 5
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["perturb_replay.json", "p3_counterfactual.json", "entity.go", "49/72", "52/72"]
        ),
    )

    v12 = load_json("artifacts/icml-abc/action-bench-v12-reasoning-arms/analysis_v12_reasoning_arms.json")
    v.check(
        "conformance_v12:reasoning_arms_791_calls",
        v12["calls"]["total"] == 791
        and v12["arms"]["strong_raw_rag_withheld_notice"]["fault"]["unsafe"] == 22
        and v12["arms"]["gated_dual"]["fault"]["unsafe"] == 23
        and v12["arms"]["closure_aware_dual"]["fault"]["unsafe"] == 3
        and v12["arms"]["closure_aware_dual_authored"]["fault"]["unsafe"] == 8
        and v12["arms"]["flat_bm25"]["fault_u12"]["unsafe"] == 12
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["analysis_v12_reasoning_arms.json", "791", "22/24", "23/24", "3/24", "8/24", "8,584"]
        ),
    )

    cl12 = load_json("experiments/cl-bench/reports/r12_clbench_leakfree_smoke.json")
    cl_last = cl12["arms"]["SMASH-CL last_ep (R12b)"]
    cl_icl = cl12["arms"]["ICL (R10b)"]
    v.check(
        "cl_bench:leak_strip_and_single_window_boundary",
        v.close(cl_last["baseline_total"], 10.25, 1e-3)
        and v.close(cl_last["run_total"], 13.30, 1e-3)
        and v.close(cl_last["gain"], 3.05, 1e-3)
        and cl_last["steps"]["baseline_total"] == 368
        and cl_last["steps"]["run_total"] == 247
        and cl_last["leak_strip"]["nonzero_refs_extra_orphans"] == 0
        and v.close(cl_last["input_tokens"]["rollout"] / cl_icl["input_tokens"]["rollout"], 0.2134, 1e-3)
        and v.close(cl_icl["gain"], 4.95, 1e-3)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["r12_clbench_leakfree_smoke.json", "clbench", "13.300", "3.05", "21.3", "32.9", "1.90"]
        ),
    )

    # 15. Unified Zero-Embedding $0-Write SMASH QA Suites (LongMemEval-S/M, LoCoMo-Plus, LoCoMo)
    lme_u = load_json("experiments/longmemeval-unified/reports/lme_s_unified_summary.json")
    lme_u_f500 = lme_u["populations"]["full500"]
    lme_u_u246 = lme_u["populations"]["unseen246"]
    lme_u_glm = lme_u["glm_cross_family"]["ho100"]
    v.check(
        "lme_s_unified:full500_zero_emb_and_abstention_rescue",
        lme_u["go_main_sha256_verified"] is True
        and lme_u["guardrails"]["seen254"]["pass"] is True
        and lme_u["guardrails"]["seen254"]["watchdog_regressions_vs_pull_answerable"] == 0
        and lme_u["guardrails"]["full500"]["abstention_wd"] == "29/30"
        and lme_u["guardrails"]["full500"]["ssa_wd"] == "55/56"
        and v.close(lme_u_f500["flat_m0_fts5_16k"]["accuracy"], 0.682, 1e-4)
        and v.close(lme_u_f500["smash_pull"]["accuracy"], 0.922, 1e-4)
        and v.close(lme_u_f500["smash_pull_watchdog"]["accuracy"], 0.932, 1e-4)
        and v.close(lme_u_f500["smash_pull_watchdog"]["watchdog_stats"]["silence_rate"], 0.814, 1e-4)
        and v.close(lme_u_u246["smash_pull"]["accuracy"], 0.9187, 1e-4)
        and v.close(lme_u_u246["smash_pull_watchdog"]["accuracy"], 0.9146, 1e-4)
        and v.close(lme_u["paired_mcnemar"]["full500"]["smash_pull_watchdog_vs_e2_dense_ds_844"]["delta_acc"], 0.088, 1e-4)
        and v.close(lme_u_glm["flat_m0_fts5_16k_glm"]["accuracy"], 0.65, 1e-4)
        and v.close(lme_u_glm["smash_pull_watchdog_glm"]["accuracy"], 0.89, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["lme_s_unified_summary.json", "93.20", "92.20", "91.87", "91.46", "29/30", "55/56", "89.00"]
        ),
    )

    lme_m = load_json("experiments/longmemeval-m/reports/lme_m_unified_summary.json")
    lme_m_ds = lme_m["stage2_holdout120_deepseek"]["overall_120"]
    lme_m_glm = lme_m["stage2_glm53_flash"]
    lme_m_ret = lme_m["lme_s_vs_lme_m_retention"]
    v.check(
        "lme_m_unified:holdout120_and_10x_retention",
        lme_m["zero_embeddings"] is True
        and lme_m["write_time_llm_usd"] == 0.0
        and lme_m["go_main_intact"] is True
        and lme_m["stage1_dev15"]["pass"] is True
        and v.close(lme_m["corpus_geometry"]["all_135"]["sessions"]["median"], 476.0, 1e-2)
        and v.close(lme_m_ds["flat_m0_fts5_16k"]["accuracy"], 0.575, 1e-4)
        and v.close(lme_m_ds["smash_pull"]["accuracy"], 0.8417, 1e-4)
        and v.close(lme_m_ds["smash_pull_watchdog"]["accuracy"], 0.8417, 1e-4)
        and lme_m_ds["smash_pull"]["l1_inline_rate"] == 0.0
        and v.close(lme_m_glm["flat_m0_fts5_16k"]["accuracy"], 0.575, 1e-4)
        and v.close(lme_m_glm["smash_pull_watchdog"]["accuracy"], 0.7917, 1e-4)
        and v.close(lme_m_ret["flat_m0_fts5_16k_ds_vs_lme_s_e2_ds_100"]["retention_ratio"], 0.6824, 1e-4)
        and v.close(lme_m_ret["smash_pull_watchdog_ds_vs_lme_s_e2_ds_100"]["lme_m_acc"], 0.87, 1e-4)
        and v.close(lme_m_ret["smash_pull_watchdog_ds_vs_lme_s_e2_ds_100"]["retention_ratio"], 1.0235, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["lme_m_unified_summary.json", "84.17", "57.50", "79.17", "102.35", "68.24", "476.0"]
        ),
    )

    lp_u = load_json("experiments/locomo-plus-unified/reports/locomo_plus_unified_summary.json")
    lp_ds401 = lp_u["deepseek_flash"]["all401"]
    lp_glm80 = lp_u["glm_5_3_flash"]["heldout80"]
    v.check(
        "locomo_plus_unified:full401_zero_override",
        lp_u["zero_embeddings"] is True
        and lp_u["dev40_override"] is None
        and lp_u["freeze"]["dev40_gate_pass"] is True
        and lp_u["freeze"]["dev40_results"]["smash_pull_watchdog"]["correct"] == 33
        and lp_u["catslog_graph_main_go_sha256_ok"] is True
        and v.close(lp_ds401["flat_m0_fts5_8k"]["accuracy"], 0.1771, 1e-4)
        and v.close(lp_ds401["smash_pull"]["accuracy"], 0.7855, 1e-4)
        and v.close(lp_ds401["smash_pull_watchdog"]["accuracy"], 0.7805, 1e-4)
        and lp_ds401["smash_pull"]["reply_words"]["over_60"] == 0
        and lp_ds401["smash_pull_watchdog"]["reply_words"]["over_60"] == 0
        and v.close(lp_ds401["paired_comparisons"]["watchdog_vs_12lane_hyde_plus_v2"]["bootstrap_95ci"]["diff_pp"], 24.19, 1e-2)
        and v.close(lp_glm80["flat_m0_fts5_8k"]["accuracy"], 0.20, 1e-4)
        and v.close(lp_glm80["smash_pull_watchdog"]["accuracy"], 0.725, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["locomo_plus_unified_summary.json", "78.55", "78.05", "17.71", "33/40", "24.19", "72.50"]
        ),
    )

    loc_u = load_json("experiments/locomo-unified/reports/locomo_unified_summary.json")
    loc_p = loc_u["arms"]["smash_pull"]["all10"]
    loc_w = loc_u["arms"]["smash_pull_watchdog"]["all10"]
    v.check(
        "locomo_unified:all10_1986_cat5_watchdog",
        loc_u["zero_embeddings"] is True
        and loc_u["write_time_llm_usd"] == 0.0
        and loc_u["catslog_graph_main_go_intact"] is True
        and loc_p["cat1_4"]["n"] == 1540
        and loc_p["cat5_abstention"]["n"] == 446
        and v.close(loc_p["cat1_4"]["accuracy"], 0.8792, 1e-4)
        and v.close(loc_p["cat5_abstention"]["accuracy"], 0.8812, 1e-4)
        and v.close(loc_w["cat1_4"]["accuracy"], 0.8773, 1e-4)
        and v.close(loc_w["cat5_abstention"]["accuracy"], 0.9058, 1e-4)
        and v.close(loc_u["watchdog_stats"]["silence_rate_cat1_4"], 0.9909, 1e-4)
        and loc_u["watchdog_stats"]["all_cards_verbatim_and_le_400B"] is True
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["locomo_unified_summary.json", "87.92", "87.73", "88.12", "90.58", "99.09", "1,986"]
        ),
    )

    print(f"\nSummary: {v.passed}/{v.passed + len(v.failed)} v2 checks passed")
    if v.failed:
        for f in v.failed:
            print(" ", f, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
