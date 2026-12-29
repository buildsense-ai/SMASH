#!/usr/bin/env python3
"""Offline ($0.00) unit & structural verification tests for Issue #46 TraceLift SWE benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chg_core  # noqa: E402
import issue46_tracelift_swe as m  # noqa: E402


class TestIssue46TraceLiftSWE(unittest.TestCase):
    def test_go_tracelift_cli_sql_gate_and_single_session_lift(self) -> None:
        if not m.SWECTX_CACHE_RESOLVED.exists():
            self.skipTest("swectx_lite_raw_cache.json not present in clean checkout")
        bank = m.build_issue46_repo_banks()
        self.assertEqual(bank["n_experience_prs"], 300)
        self.assertTrue(bank["go_closure_sql_gate_verified"])
        all_sess = list(bank["sessions_by_id"].values())
        self.assertEqual(sum(1 for s in all_sess if s["verify_ok"]), 300)
        self.assertEqual(sum(1 for s in all_sess if s["flat_doc"]["has_wave1_code"]), 0)
        self.assertEqual(sum(1 for s in all_sess if s["hier_doc"]["has_wave1_code"]), 300)
        self.assertEqual(sum(1 for s in all_sess if not s["hier_doc"]["has_sibling_scan"]), 300)
        self.assertEqual(sum(1 for s in all_sess if not s["hier_doc"]["has_rewound_branch"]), 300)
        self.assertEqual(sum(1 for s in all_sess if s["hier_doc"]["rewound_contrasts"] >= 1), 300)

    def test_committed_summary_and_per_item_consistency(self) -> None:
        if not m.SUMMARY_PATH.exists() or not m.PER_ITEM_PATH.exists():
            self.skipTest("Committed Issue #46 live summary not yet generated")
        summary = json.loads(m.SUMMARY_PATH.read_text(encoding="utf-8"))
        per_item = json.loads(m.PER_ITEM_PATH.read_text(encoding="utf-8"))
        self.assertEqual(summary["backbone"], ["catsco/deepseek-flash"])
        self.assertEqual(summary["memory_budget_bytes"], 2600)
        self.assertTrue(summary["zero_oracle_pair_hint"])
        self.assertEqual(per_item["n_items"], 50)
        for arm in m.ARMS:
            arm_hdr = summary["arms"][arm]
            self.assertEqual(arm_hdr["n_evals"], 50)
            self.assertLessEqual(arm_hdr["max_injected_bytes"], 2600)
            recomp_comb = round(
                sum(it["grades"][arm]["combined_loc_f1_pct"] for it in per_item["items"]) / 50.0,
                2,
            )
            self.assertAlmostEqual(recomp_comb, arm_hdr["combined_loc_f1_pct"], places=1)
            recomp_pass = sum(it["grades"][arm]["strict_clean_pass"] for it in per_item["items"])
            self.assertEqual(recomp_pass, arm_hdr["strict_clean_pass_count"])


if __name__ == "__main__":
    unittest.main()
