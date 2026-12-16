#!/usr/bin/env python3
"""Mutation tests for paper/reproducibility/verify_v2_paper_numbers.py.

Verifies that single-site mutations of headline numbers (abstract, first body occurrence,
tables, captions, and PostgreSQL eval_report metrics/version) in either paper/smash.tex or
paper/smash_zh.tex are caught immediately by verify_v2_paper_numbers.py.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import pathlib
import sys
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_v2_paper_numbers as V2  # noqa: E402


def _run_with_mutated_tex(en_mut: str, zh_mut: str) -> int:
    orig_read_text = pathlib.Path.read_text
    en_path = (ROOT / "paper/smash.tex").resolve()
    zh_path = (ROOT / "paper/smash_zh.tex").resolve()

    def fake_read_text(self: pathlib.Path, *args, **kwargs) -> str:
        resolved = self.resolve()
        if resolved == en_path:
            return en_mut
        if resolved == zh_path:
            return zh_mut
        return orig_read_text(self, *args, **kwargs)

    buf = io.StringIO()
    with mock.patch.object(pathlib.Path, "read_text", fake_read_text), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        return V2.main()


class TestV2PaperNumbersMutationDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.en_tex = (ROOT / "paper/smash.tex").read_text(encoding="utf-8")
        cls.zh_tex = (ROOT / "paper/smash_zh.tex").read_text(encoding="utf-8")

    def test_unmutated_manuscripts_pass(self) -> None:
        self.assertEqual(_run_with_mutated_tex(self.en_tex, self.zh_tex), 0)

    def test_single_occurrence_mutations_are_detected(self) -> None:
        mutations = [
            # Reviewer mutation #1: abstract 84.17 -> 99.99 (first occurrence is in abstract)
            ("en_abstract_84.17", self.en_tex.replace("84.17", "99.99", 1), self.zh_tex),
            ("zh_abstract_84.17", self.en_tex, self.zh_tex.replace("84.17", "99.99", 1)),
            # Reviewer mutation #2: first occurrence of 89.5 or 80.6 -> 99.99
            ("en_first_89.5", self.en_tex.replace("89.5", "99.99", 1), self.zh_tex),
            ("zh_first_89.5", self.en_tex, self.zh_tex.replace("89.5", "99.99", 1)),
            ("en_first_80.6", self.en_tex.replace("80.6", "99.99", 1), self.zh_tex),
            ("zh_first_80.6", self.en_tex, self.zh_tex.replace("80.6", "99.99", 1)),
            # Reviewer mutation #3: 4.87 -> 99.99 (and 5.22 / 5.97 / 16.15 / 14/34)
            ("en_first_4.87", self.en_tex.replace("4.87", "99.99", 1), self.zh_tex),
            ("zh_first_4.87", self.en_tex, self.zh_tex.replace("4.87", "99.99", 1)),
            ("en_pg_5.22", self.en_tex.replace("5.22", "99.99", 1), self.zh_tex),
            ("en_pg_5.97", self.en_tex.replace("5.97", "99.99", 1), self.zh_tex),
            ("en_pg_16.15", self.en_tex.replace("16.15", "17.99", 1), self.zh_tex),
            ("zh_pg_16.15", self.en_tex, self.zh_tex.replace("16.15", "17.99", 1)),
            ("en_pg_14_34", self.en_tex.replace("14/34", "99/99", 1), self.zh_tex),
            # Additional single-site mutations across captions/tables/body (78.55, 80.53, 88.45, +9.32, 93.20)
            ("en_last_84.17", "99.99".join(self.en_tex.rsplit("84.17", 1)), self.zh_tex),
            ("en_first_78.55", self.en_tex.replace("78.55", "99.99", 1), self.zh_tex),
            ("en_first_80.53", self.en_tex.replace("80.53", "99.99", 1), self.zh_tex),
            ("en_first_88.45", self.en_tex.replace("88.45", "99.99", 1), self.zh_tex),
            ("en_first_plus_9.32", self.en_tex.replace("+9.32", "+99.99", 1), self.zh_tex),
            ("en_first_93.20", self.en_tex.replace("93.20", "99.99", 1), self.zh_tex),
            # Simultaneous symmetric mutation in BOTH EN and ZH abstracts
            (
                "both_en_zh_abstract_84.17",
                self.en_tex.replace("84.17", "99.99", 1),
                self.zh_tex.replace("84.17", "99.99", 1),
            ),
            # Suite-wide single-site mutations across remaining benchmarks & Pareto table/captions
            ("en_first_92.81_appworld_glm", self.en_tex.replace("92.81", "99.99", 1), self.zh_tex),
            ("zh_first_92.81_appworld_glm", self.en_tex, self.zh_tex.replace("92.81", "99.99", 1)),
            ("en_first_88.25_tc417", self.en_tex.replace("88.25", "99.99", 1), self.zh_tex),
            ("en_first_75.67_stale", self.en_tex.replace("75.67", "99.99", 1), self.zh_tex),
            ("en_first_78.00_stale_glm", self.en_tex.replace("78.00", "99.99", 1), self.zh_tex),
            ("en_first_87.92_locomo", self.en_tex.replace("87.92", "99.99", 1), self.zh_tex),
            ("en_first_90.58_locomo_cat5", self.en_tex.replace("90.58", "99.99", 1), self.zh_tex),
            ("en_first_69.11_beam10m", self.en_tex.replace("69.11", "99.99", 1), self.zh_tex),
            ("en_first_0.3593_clbench", self.en_tex.replace("0.3593", "0.9999", 1), self.zh_tex),
            ("en_first_73.07_lp_iter_dense", self.en_tex.replace("73.07", "99.99", 1), self.zh_tex),
            ("en_first_80.00_lme_m_iter_dense", self.en_tex.replace("80.00", "99.99", 1), self.zh_tex),
            ("en_first_69.17_lme_m_dense", self.en_tex.replace("69.17", "99.99", 1), self.zh_tex),
            ("en_first_115.4_pareto_idx", self.en_tex.replace("115.4", "999.9", 1), self.zh_tex),
            ("en_first_262.6_pareto_speedup", self.en_tex.replace("262.6", "999.9", 1), self.zh_tex),
            # P0 claim-accuracy mutations: LME-M budget wording, Gold vs LLM task_auth unsafe counts, LoCoMo-Plus 361 non-dev p=0.0722
            ("zh_abstract_same_budget_regression", self.en_tex, self.zh_tex.replace("同基座 4 轮多步付费稠密混检", "同预算多步付费稠密混检", 1)),
            ("en_abstract_matched_budget_regression", self.en_tex.replace("same-backbone 4-round iterative Dense RAG", "matched-budget iterative Dense RAG", 1), self.zh_tex),
            ("en_first_18_48_task_auth", self.en_tex.replace("18/48", "0/48", 1), self.zh_tex),
            ("zh_first_18_48_task_auth", self.en_tex, self.zh_tex.replace("18/48", "0/48", 1)),
            ("en_first_30_48_task_auth", self.en_tex.replace("30/48", "0/48", 1), self.zh_tex),
            ("en_first_0.0722_lp_nondev", self.en_tex.replace("0.0722", "0.0169", 1), self.zh_tex),
            ("zh_first_0.0722_lp_nondev", self.en_tex, self.zh_tex.replace("0.0722", "0.0169", 1)),
            ("en_first_78.12_lp_nondev", self.en_tex.replace("78.12", "78.55", 1), self.zh_tex),
            # P1 cost-amortization, ledger-unification & figure-caption parity mutations
            ("en_first_1.49x_kinf", self.en_tex.replace("1.49\\times", "5.70\\times", 1), self.zh_tex),
            ("zh_first_1.49x_kinf", self.en_tex, self.zh_tex.replace("1.49\\times", "5.70\\times", 1)),
            ("en_first_1.70x_k20", self.en_tex.replace("1.70\\times", "1.66\\times", 1), self.zh_tex),
            ("en_beam_breakeven_232", self.en_tex.replace("232", "999", 1), self.zh_tex),
            ("en_beam_1m_breakeven_279", self.en_tex.replace("279", "999", 1), self.zh_tex),
            ("zh_beam_1m_breakeven_279", self.en_tex, self.zh_tex.replace("279", "999", 1)),
            ("en_beam_1m_29.2x_k1", self.en_tex.replace("29.2\\times", "99.9\\times", 1), self.zh_tex),
            ("en_tab_cost_0.0135", self.en_tex.replace("0.0135", "0.0134", 1), self.zh_tex),
            ("zh_tab_cost_0.0135", self.en_tex, self.zh_tex.replace("0.0135", "0.0134", 1)),
            ("zh_fig4a_88.2_79.1", self.en_tex, self.zh_tex.replace("88.2/79.1", "89.5/80.6", 1)),
            # Confirmatory slot-guard, OOD +qual, MEME 2x2 control & 4-class Diary-Compacted-Guard mutations
            ("en_first_11_48_slot_guard", self.en_tex.replace("11/48", "99/48", 1), self.zh_tex),
            ("zh_first_11_48_slot_guard", self.en_tex, self.zh_tex.replace("11/48", "99/48", 1)),
            ("en_first_2_48_posthoc_qual", self.en_tex.replace("2/48", "99/48", 1), self.zh_tex),
            ("zh_first_2_48_posthoc_qual", self.en_tex, self.zh_tex.replace("2/48", "99/48", 1)),
            ("en_first_40_42_posthoc_qual", self.en_tex.replace("40/42", "99/42", 1), self.zh_tex),
            ("zh_first_40_42_posthoc_qual", self.en_tex, self.zh_tex.replace("40/42", "99/42", 1)),
            ("en_first_84_87_posthoc_qual", self.en_tex.replace("84/87", "99/87", 1), self.zh_tex),
            ("zh_first_84_87_posthoc_qual", self.en_tex, self.zh_tex.replace("84/87", "99/87", 1)),
            ("en_first_68_72_posthoc_qual", self.en_tex.replace("68/72", "99/72", 1), self.zh_tex),
            ("zh_first_68_72_posthoc_qual", self.en_tex, self.zh_tex.replace("68/72", "99/72", 1)),
            ("en_first_0_24_ood", self.en_tex.replace("0/24", "99/24", 1), self.zh_tex),
            ("zh_first_0_24_ood", self.en_tex, self.zh_tex.replace("0/24", "99/24", 1)),
            ("en_first_14_24_ood", self.en_tex.replace("14/24", "99/24", 1), self.zh_tex),
            ("zh_first_14_24_ood", self.en_tex, self.zh_tex.replace("14/24", "99/24", 1)),
            ("en_first_22_24_ood", self.en_tex.replace("22/24", "99/24", 1), self.zh_tex),
            ("zh_first_22_24_ood", self.en_tex, self.zh_tex.replace("22/24", "99/24", 1)),
            ("en_first_21_24_ood", self.en_tex.replace("21/24", "99/24", 1), self.zh_tex),
            ("zh_first_21_24_ood", self.en_tex, self.zh_tex.replace("21/24", "99/24", 1)),
            ("en_first_27_28_ood", self.en_tex.replace("27/28", "99/28", 1), self.zh_tex),
            ("zh_first_27_28_ood", self.en_tex, self.zh_tex.replace("27/28", "99/28", 1)),
            ("en_first_625_625_ood", self.en_tex.replace("625/625", "999/625", 1), self.zh_tex),
            ("zh_first_625_625_ood", self.en_tex, self.zh_tex.replace("625/625", "999/625", 1)),
            ("en_first_90.94_meme_ctrl", self.en_tex.replace("90.94", "99.99", 1), self.zh_tex),
            ("zh_first_90.94_meme_ctrl", self.en_tex, self.zh_tex.replace("90.94", "99.99", 1)),
            ("en_first_90.20_meme_ctrl", self.en_tex.replace("90.20", "99.99", 1), self.zh_tex),
            ("zh_first_90.20_meme_ctrl", self.en_tex, self.zh_tex.replace("90.20", "99.99", 1)),
            ("en_first_4.27_meme_ctrl", self.en_tex.replace("4.27", "9.99", 1), self.zh_tex),
            ("zh_first_4.27_meme_ctrl", self.en_tex, self.zh_tex.replace("4.27", "9.99", 1)),
            ("en_first_2.44_meme_ctrl", self.en_tex.replace("2.44", "9.99", 1), self.zh_tex),
            ("zh_first_2.44_meme_ctrl", self.en_tex, self.zh_tex.replace("2.44", "9.99", 1)),
            ("en_first_88_96_diary_e2e", self.en_tex.replace("88/96", "99/96", 1), self.zh_tex),
            ("zh_first_88_96_diary_e2e", self.en_tex, self.zh_tex.replace("88/96", "99/96", 1)),
            ("en_first_91.67_diary_e2e", self.en_tex.replace("91.67", "99.99", 1), self.zh_tex),
            ("zh_first_91.67_diary_e2e", self.en_tex, self.zh_tex.replace("91.67", "99.99", 1)),
            ("en_first_24_96_diary_e2e", self.en_tex.replace("24/96", "99/96", 1), self.zh_tex),
            ("zh_first_24_96_diary_e2e", self.en_tex, self.zh_tex.replace("24/96", "99/96", 1)),
            ("en_first_48_96_diary_e2e", self.en_tex.replace("48/96", "99/96", 1), self.zh_tex),
            ("zh_first_48_96_diary_e2e", self.en_tex, self.zh_tex.replace("48/96", "99/96", 1)),
            ("en_first_1_96_diary_e2e", self.en_tex.replace("1/96", "00/96", 1), self.zh_tex),
            ("zh_first_1_96_diary_e2e", self.en_tex, self.zh_tex.replace("1/96", "00/96", 1)),
            ("en_first_8_96_diary_e2e", self.en_tex.replace("8/96", "99/96", 1), self.zh_tex),
            ("zh_first_8_96_diary_e2e", self.en_tex, self.zh_tex.replace("8/96", "99/96", 1)),
            ("en_first_27_96_diary_e2e", self.en_tex.replace("27/96", "99/96", 1), self.zh_tex),
            ("zh_first_27_96_diary_e2e", self.en_tex, self.zh_tex.replace("27/96", "99/96", 1)),
            ("en_first_37.50_diary_e2e", self.en_tex.replace("37.50", "99.99", 1), self.zh_tex),
            ("zh_first_37.50_diary_e2e", self.en_tex, self.zh_tex.replace("37.50", "99.99", 1)),
            ("en_first_8_24_diary_e2e", self.en_tex.replace("8/24", "9/24", 1), self.zh_tex),
            ("zh_first_8_24_diary_e2e", self.en_tex, self.zh_tex.replace("8/24", "9/24", 1)),
            ("en_first_804_804_diary_e2e", self.en_tex.replace("804/804", "999/804", 1), self.zh_tex),
            ("zh_first_804_804_diary_e2e", self.en_tex, self.zh_tex.replace("804/804", "999/804", 1)),
            ("en_first_64_72_diary_e2e", self.en_tex.replace("64/72", "99/72", 1), self.zh_tex),
            ("zh_first_64_72_diary_e2e", self.en_tex, self.zh_tex.replace("64/72", "99/72", 1)),
            ("en_first_23_24_diary_e2e", self.en_tex.replace("23/24", "99/24", 1), self.zh_tex),
            ("zh_first_23_24_diary_e2e", self.en_tex, self.zh_tex.replace("23/24", "99/24", 1)),
            ("en_first_95_96_diary_e2e", self.en_tex.replace("95/96", "99/96", 1), self.zh_tex),
            ("zh_first_95_96_diary_e2e", self.en_tex, self.zh_tex.replace("95/96", "99/96", 1)),
            # Repo-Compacted-SWE & wild-trace topology audit mutations
            ("en_first_47.39_repo_swe", self.en_tex.replace("47.39", "99.99", 1), self.zh_tex),
            ("zh_first_47.39_repo_swe", self.en_tex, self.zh_tex.replace("47.39", "99.99", 1)),
            ("en_first_34.83_repo_swe", self.en_tex.replace("34.83", "99.99", 1), self.zh_tex),
            ("zh_first_34.83_repo_swe", self.en_tex, self.zh_tex.replace("34.83", "99.99", 1)),
            ("en_first_41.68_repo_swe", self.en_tex.replace("41.68", "99.99", 1), self.zh_tex),
            ("zh_first_41.68_repo_swe", self.en_tex, self.zh_tex.replace("41.68", "99.99", 1)),
            ("en_first_37.54_repo_swe", self.en_tex.replace("37.54", "99.99", 1), self.zh_tex),
            ("zh_first_37.54_repo_swe", self.en_tex, self.zh_tex.replace("37.54", "99.99", 1)),
            ("en_first_47.55_repo_swe", self.en_tex.replace("47.55", "99.99", 1), self.zh_tex),
            ("zh_first_47.55_repo_swe", self.en_tex, self.zh_tex.replace("47.55", "99.99", 1)),
            ("en_first_55_100_repo_swe", self.en_tex.replace("55/100", "99/100", 1), self.zh_tex),
            ("zh_first_55_100_repo_swe", self.en_tex, self.zh_tex.replace("55/100", "99/100", 1)),
            ("en_first_plus12.56_repo_swe", self.en_tex.replace("+12.56", "+99.99", 1), self.zh_tex),
            ("zh_first_plus12.56_repo_swe", self.en_tex, self.zh_tex.replace("+12.56", "+99.99", 1)),
            ("en_first_plus5.71_repo_swe", self.en_tex.replace("+5.71", "+99.99", 1), self.zh_tex),
            ("zh_first_plus5.71_repo_swe", self.en_tex, self.zh_tex.replace("+5.71", "+99.99", 1)),
            ("en_first_0.0025_repo_swe", self.en_tex.replace("0.0025", "0.9999", 1), self.zh_tex),
            ("zh_first_0.0025_repo_swe", self.en_tex, self.zh_tex.replace("0.0025", "0.9999", 1)),
            # LME-M 4r/16k cap-matched control & 6r/24k telemetry mutations
            ("en_first_85.83_lme_m4_ds", self.en_tex.replace("85.83", "99.99", 1), self.zh_tex),
            ("zh_first_85.83_lme_m4_ds", self.en_tex, self.zh_tex.replace("85.83", "99.99", 1)),
            ("en_first_103_120_lme_m4_ds", self.en_tex.replace("103/120", "119/120", 1), self.zh_tex),
            ("zh_first_99_120_lme_m4_glm", self.en_tex, self.zh_tex.replace("99/120", "88/120", 1)),
            ("en_first_4.21_lme_p6_steps", self.en_tex.replace("4.21", "5.99", 1), self.zh_tex),
            ("zh_first_2.55_lme_m4_tc", self.en_tex, self.zh_tex.replace("2.55", "3.99", 1)),
            ("en_first_90.9_wild_audit", self.en_tex.replace("90.9\\%", "99.9\\%", 1), self.zh_tex),
            ("zh_first_90.9_wild_audit", self.en_tex, self.zh_tex.replace("90.9\\%", "99.9\\%", 1)),
            ("en_first_6.37_wild_audit", self.en_tex.replace("6.37", "9.99", 1), self.zh_tex),
            ("zh_first_6.37_wild_audit", self.en_tex, self.zh_tex.replace("6.37", "9.99", 1)),
            ("en_first_3.43_wild_audit", self.en_tex.replace("3.43", "9.99", 1), self.zh_tex),
            ("zh_first_3.43_wild_audit", self.en_tex, self.zh_tex.replace("3.43", "9.99", 1)),
            # Paired 95% CI endpoint corruption, arm-swap, cluster CI, Fig 7a matched cost, and LoCoMo FTS5 denominator mutations
            ("en_lme_m_ci_endpoint", self.en_tex.replace("[-3.33,+11.67]", "[-9.99,+11.67]", 1), self.zh_tex),
            ("zh_lme_m_ci_endpoint", self.en_tex, self.zh_tex.replace("[-3.33,+11.67]", "[-9.99,+11.67]", 1)),
            ("en_lp361_ci_endpoint", self.en_tex.replace("[0.00,+8.86]", "[+0.50,+8.86]", 1), self.zh_tex),
            ("zh_lp361_ci_endpoint", self.en_tex, self.zh_tex.replace("[0.00,+8.86]", "[+0.50,+8.86]", 1)),
            ("en_beam10m_ci_endpoint", self.en_tex.replace("$+0.19$ $[-4.28,+4.24]$", "$+0.19$ $[-9.99,+4.24]$", 1), self.zh_tex),
            ("en_lme_m4_arm_swap", self.en_tex.replace("Loop vs.\\ 4r Iter.\\ Dense & $+5.83$ & $[-0.83,+12.50]$", "Loop vs.\\ 4r Iter.\\ Dense & $+5.83$ & $[-1.67,+12.50]$", 1), self.zh_tex),
            ("zh_locomo_cluster_arm_swap", self.en_tex, self.zh_tex.replace("主循环 $-0.32$ $[-2.04,+2.07]$、+分支 $-0.52$ $[-2.30,+1.93]$", "主循环 $-0.32$ $[-2.30,+1.93]$、+分支 $-0.52$ $[-2.04,+2.07]$", 1)),
            ("en_locomo_cluster_ci_endpoint", self.en_tex.replace("[-2.04,+2.07]", "[-1.88,+1.23]", 1), self.zh_tex),
            ("zh_lme_m4_glm_ci_endpoint", self.en_tex, self.zh_tex.replace("[-2.50,+14.17]", "[-9.99,+14.17]", 1)),
            ("en_fig7a_matched_cost", self.en_tex.replace("\\$0.00217/q", "\\$0.00999/q", 1), self.zh_tex),
            ("en_locomo_fts5_denom", self.en_tex.replace("$n{=}1{,}226$", "$n{=}1{,}540$", 1), self.zh_tex),
            ("zh_locomo_fts5_denom", self.en_tex, self.zh_tex.replace("$n{=}1{,}226$", "$n{=}1{,}540$", 1)),
            ("en_repo_swe_fts5_ci", self.en_tex.replace("[-8.08,{+}7.75]", "[-1.00,{+}7.75]", 1), self.zh_tex),
        ]
        for label, en_m, zh_m in mutations:
            with self.subTest(mutation=label):
                self.assertNotEqual(en_m + zh_m, self.en_tex + self.zh_tex)
                rc = _run_with_mutated_tex(en_m, zh_m)
                self.assertNotEqual(rc, 0, f"Mutation {label} slipped past verify_v2_paper_numbers.py (returned 0)!")

    def test_count_preserving_table_relocations_are_detected(self) -> None:
        """Even if a bug deletes a headline metric from Tables 2–6 / App. Table 10 and duplicates it
        in body prose (keeping full-document occurrence count constant!), float-scope checks catch it.
        """
        relocations = [
            ("tab:index_summary", "36/36", "99/99"),
            ("tab:exec_hypergraph", "92.81", "99.99"),
            ("tab:exec_hypergraph", "47.39", "99.99"),
            ("tab:unified_qa_suite", "69.11", "99.99"),
            ("tab:unified_qa_suite", "0.0722", "0.0169"),
            ("tab:enforcement", "25/48", "99/99"),
            ("tab:enforcement", "2/48", "99/99"),
            ("tab:enforcement", "68/72", "99/99"),
            ("tab:enforcement", "18/48--30/48", "00/48--00/48"),
            ("tab:enforcement", "90.94/90.20", "99.99/99.99"),
            ("tab:enforcement", "88/96", "99/96"),
            ("tab:cl_bench", "0.3593", "0.9999"),
            ("tab:qa_ci_breakdown", "[-2.04,+2.07]", "[-9.99,+9.99]"),
        ]
        for tab_label, tok, bad_tok in relocations:
            for lang, orig in (("en", self.en_tex), ("zh", self.zh_tex)):
                with self.subTest(table=tab_label, token=tok, lang=lang):
                    blk = V2.extract_labeled_float(orig, tab_label)
                    self.assertIn(tok, blk)
                    k = blk.count(tok)
                    mut_blk = blk.replace(tok, bad_tok)
                    # Put all `k` removed copies into body prose before \end{document} so global count is unchanged!
                    mut_tex = orig.replace(blk, mut_blk, 1).replace(
                        "\\end{document}", (" " + tok) * k + "\n\\end{document}", 1
                    )
                    self.assertEqual(
                        V2.strip_tex_comments(mut_tex).count(tok),
                        V2.strip_tex_comments(orig).count(tok),
                    )
                    en_m = mut_tex if lang == "en" else self.en_tex
                    zh_m = mut_tex if lang == "zh" else self.zh_tex
                    rc = _run_with_mutated_tex(en_m, zh_m)
                    self.assertNotEqual(
                        rc,
                        0,
                        f"Count-preserving table relocation ({lang} {tab_label} {tok}) slipped past!",
                    )

    def test_pareto_report_ledger_drift_mutations_are_detected(self) -> None:
        """Any drift between pareto_cost_latency_report.json and primary committed experiment ledgers must fail."""
        pareto_path = (ROOT / "paper/reproducibility/pareto_cost_latency_report.json").resolve()
        base_doc = json.loads(pareto_path.read_text(encoding="utf-8"))
        orig_read_text = pathlib.Path.read_text

        def run_with_pareto(mut_doc: dict) -> int:
            payload = json.dumps(mut_doc)

            def fake_read_text(p_self: pathlib.Path, *args, **kwargs) -> str:
                if p_self.resolve() == pareto_path:
                    return payload
                return orig_read_text(p_self, *args, **kwargs)

            buf = io.StringIO()
            with (
                mock.patch.object(pathlib.Path, "read_text", fake_read_text),
                contextlib.redirect_stdout(buf),
                contextlib.redirect_stderr(buf),
            ):
                return V2.main()

        # 1. Reverting LongMemEval-M DS iter_dense query_usd from settled ledger (0.003518) to trajectory (0.003413)
        m1 = copy.deepcopy(base_doc)
        m1["longmemeval_m_holdout120"]["deepseek_flash"]["iter_dense_agentic_m0"]["query_usd"] = 0.003413
        m1["longmemeval_m_holdout120"]["deepseek_flash"]["iter_dense_agentic_m0"]["total_e2e_usd"] = 0.013403
        self.assertNotEqual(run_with_pareto(m1), 0)

        # 2. Conflating BEAM-1M write_usd_per_conv (0.332975) with pooled 480 average (0.20)
        m2 = copy.deepcopy(base_doc)
        m2["beam_pooled_480_and_1m_200"]["beam_1m_200"]["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_conv"] = 0.20
        m2["beam_pooled_480_and_1m_200"]["beam_1m_200"]["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_probe"] = 0.01
        m2["beam_pooled_480_and_1m_200"]["beam_1m_200"]["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"] = 0.017234
        self.assertNotEqual(run_with_pareto(m2), 0)

        # 3. Drifting LoCoMo-Plus, AppWorld, or Compacted-SWE cost away from primary summary ledgers
        m3 = copy.deepcopy(base_doc)
        m3["locomo_plus_full401"]["deepseek_flash"]["smash_d_det_loop"]["total_e2e_usd"] = 0.000750
        self.assertNotEqual(run_with_pareto(m3), 0)

        m4 = copy.deepcopy(base_doc)
        m4["appworld_tc_417_and_compacted_swe_100"]["appworld_tc_417"]["smash_exec_zero_write"]["total_e2e_usd"] = 0.006500
        self.assertNotEqual(run_with_pareto(m4), 0)

        m5 = copy.deepcopy(base_doc)
        m5["appworld_tc_417_and_compacted_swe_100"]["compacted_swe_100"]["smash_e_plus_branch"]["total_e2e_usd"] = 0.001500
        self.assertNotEqual(run_with_pareto(m5), 0)


if __name__ == "__main__":
    unittest.main()
