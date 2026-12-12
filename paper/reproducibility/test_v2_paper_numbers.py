#!/usr/bin/env python3
"""Mutation tests for paper/reproducibility/verify_v2_paper_numbers.py.

Verifies that single-site mutations of headline numbers (abstract, first body occurrence,
tables, captions, and PostgreSQL eval_report metrics/version) in either paper/smash.tex or
paper/smash_zh.tex are caught immediately by verify_v2_paper_numbers.py.
"""
from __future__ import annotations

import contextlib
import io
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
            # P1 cost-amortization & figure-caption parity mutations
            ("en_first_1.45x_kinf", self.en_tex.replace("1.45\\times", "5.70\\times", 1), self.zh_tex),
            ("zh_first_1.45x_kinf", self.en_tex, self.zh_tex.replace("1.45\\times", "5.70\\times", 1)),
            ("en_beam_breakeven_232", self.en_tex.replace("232", "999", 1), self.zh_tex),
            ("zh_fig4a_88.2_79.1", self.en_tex, self.zh_tex.replace("88.2/79.1", "89.5/80.6", 1)),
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
            ("tab:unified_qa_suite", "69.11", "99.99"),
            ("tab:unified_qa_suite", "0.0722", "0.0169"),
            ("tab:enforcement", "25/48", "99/99"),
            ("tab:enforcement", "18/48--30/48", "00/48--00/48"),
            ("tab:cl_bench", "0.3593", "0.9999"),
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


if __name__ == "__main__":
    unittest.main()
