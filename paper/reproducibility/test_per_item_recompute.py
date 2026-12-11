#!/usr/bin/env python3
"""Unit & mutation tests for paper/reproducibility/verify_per_item_recompute.py.

Run with:
  python3 -m unittest discover -s paper/reproducibility -p "test_per_item_recompute.py"
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_per_item_recompute as V  # noqa: E402


class TestPerItemRecompute(unittest.TestCase):
    def test_full_repo_verification_passes(self) -> None:
        v = V.run_verification(ROOT)
        self.assertEqual(v.failed, [], f"Unexpected failures: {v.failed}")
        self.assertGreaterEqual(v.passed, 83)

    def test_exact_mcnemar_p(self) -> None:
        self.assertEqual(V.exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(V.exact_mcnemar_p(6, 0), 0.03125, places=6)
        self.assertAlmostEqual(V.exact_mcnemar_p(37, 13), 0.0009362, places=6)
        self.assertAlmostEqual(V.exact_mcnemar_p(13, 37), V.exact_mcnemar_p(37, 13), places=12)
        a_o, b_o, p = V.mcnemar_vecs([1, 1, 0, 0, 1], [0, 0, 1, 0, 1])
        self.assertEqual((a_o, b_o), (2, 1))
        self.assertAlmostEqual(p, 1.0, places=6)

    def test_sanitization_detector(self) -> None:
        self.assertEqual(V.check_sanitization('{"id":"pallets__flask-4045"}'), [])
        self.assertIn("local_user_path", V.check_sanitization('{"p":"/Users/alice/foo"}'))
        self.assertIn("bearer_token", V.check_sanitization('{"auth":"Bearer secret123"}'))
        self.assertIn("sk_api_key", V.check_sanitization('{"key":"sk-abcdefgh123456"}'))
        self.assertIn("internal_host", V.check_sanitization('{"url":"http://127.0.0.1:3425"}'))

    def test_tamper_detection_catches_flipped_grade(self) -> None:
        lme_path = ROOT / "experiments/longmemeval-unified/reports/per_item_grades.json"
        lme_sum = V.load_json(ROOT / "experiments/longmemeval-unified/reports/lme_s_unified_summary.json")
        mutated = copy.deepcopy(V.load_json(lme_path))
        # Flip 20 items in full500 so accuracy shifts beyond tolerance
        for it in mutated["splits"]["full500"]["items"][:20]:
            it["grades"]["smash_pull_watchdog"] = 0
        v = V.Verifier()
        V.verify_longmemeval_unified(v, mutated, lme_sum)
        self.assertGreater(len(v.failed), 0)

    def test_extra_suite_generic_self_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            extra_doc = {
                "schema_version": "smash.per_item_grades.v1",
                "suite": "cl-bench",
                "splits": {
                    "main": {
                        "n_items": 2,
                        "arms": {"smash": {"accuracy": 0.5}},
                        "items": [
                            {"id": "x1", "category": "c", "grades": {"smash": 1}},
                            {"id": "x2", "category": "c", "grades": {"smash": 0}},
                        ],
                    }
                },
            }
            v_ok = V.Verifier()
            V.validate_generic_per_item_schema(v_ok, "cl-bench", extra_doc)
            V.verify_additional_suite_self_consistency(v_ok, "cl-bench", extra_doc)
            self.assertEqual(v_ok.failed, [])

            bad_doc = copy.deepcopy(extra_doc)
            bad_doc["splits"]["main"]["arms"]["smash"]["accuracy"] = 1.0
            v_bad = V.Verifier()
            V.verify_additional_suite_self_consistency(v_bad, "cl-bench", bad_doc)
            self.assertEqual(len(v_bad.failed), 1)
            self.assertTrue(Path(td).exists())

    def test_beam_unified_summary_and_frozen_go_sha(self) -> None:
        go_main = ROOT / "experiments/beam-unified/cmd/catslog-graph/main.go"
        sha = hashlib.sha256(go_main.read_bytes()).hexdigest()
        self.assertEqual(sha, "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b")

        bs = V.load_json(ROOT / "experiments/beam-unified/reports/beam_unified_summary.json")
        self.assertTrue(bs["go_main_sha256_ok"])
        self.assertEqual(bs["pooled_virgin_480"]["arms"]["smash_pull_glm"]["per_item"], 79.94)
        self.assertEqual(bs["pooled_virgin_480"]["arms"]["smash_pull_glm"]["official"], 76.39)
        self.assertEqual(bs["pooled_virgin_480"]["arms"]["smash_pull_plus_watchdog_glm"]["per_item"], 80.15)
        self.assertEqual(bs["pooled_virgin_480"]["arms"]["smash_pull_plus_watchdog_glm"]["official"], 76.59)
        self.assertEqual(bs["pilot_10m_40"]["write_time_diary_recall"]["overall_gold_coverage_pct"], 98.48)
        self.assertEqual(bs["pilot_10m_40"]["arms"]["smash_10m_r52b"]["cats_per_item"]["EO"], 85.97)
        self.assertEqual(bs["pilot_10m_40"]["overall_per_item_range"], [70.01, 71.47])
        self.assertEqual(bs["pilot_10m_40"]["merge_collision_cap_pp"], 19.99)

        d480 = V.load_json(ROOT / "experiments/beam-unified/reports/beam_det_480_summary.json")
        self.assertNotIn("per_item_grades", d480)
        self.assertEqual(d480["virgin_480_pooled"]["arms"]["smash_det_plus_branch_glm"]["per_item"], 80.53)
        self.assertEqual(d480["virgin_480_pooled"]["arms"]["smash_det_plus_branch_glm"]["official"], 76.58)
        pig = copy.deepcopy(V.load_json(ROOT / "experiments/beam-unified/reports/per_item_grades.json"))
        for it in pig["splits"]["det_480_pooled"]["items"][:10]:
            it["grades"]["smash_det_plus_branch_glm"]["per_item"] = 0.0
        v_mut = V.Verifier()
        V.verify_beam_det_480(v_mut, pig, d480)
        self.assertGreater(len(v_mut.failed), 0)


if __name__ == "__main__":
    unittest.main()
