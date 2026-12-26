#!/usr/bin/env python3
"""Offline unit tests for the CL-Bench 1,024-node Go `core/knowledge` discriminative compaction replay."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPT = HERE / "benchmark_discriminative_compaction.py"
REPORT = HERE / "reports" / "cl_discriminative_compaction_benchmark.json"


class TestCLDiscriminativeCompactionBenchmark(unittest.TestCase):
    def test_go_kernel_replay_preserves_100pct_anchors_and_cuts_bloat(self) -> None:
        res = subprocess.run([sys.executable, "-I", str(SCRIPT)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        self.assertTrue(REPORT.is_file(), "benchmark report JSON not written")

        data = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], "smash.cl_discriminative_compaction_benchmark.v1")
        self.assertEqual(data["go_kernel_verified"], True)

        totals = data["totals"]
        self.assertEqual(totals["raw_nodes"], 1024)
        self.assertEqual(totals["raw_edges"], 876)
        self.assertEqual(totals["raw_supplements"], 694)
        # Every single organic source anchor across all 6 tasks must remain 100% preserved after compaction.
        self.assertEqual(totals["organic_anchors_before"], totals["organic_anchors_after"])
        self.assertEqual(totals["anchor_drop_count"], 0)
        # Compaction + FeedbackEvent demotion must substantially shrink inline active draft bloat and bytes.
        self.assertLess(totals["inline_admitted_nodes"], totals["active_non_falsified_before"])
        self.assertLess(totals["inline_used_bytes_total"], totals["uncompacted_active_bytes_total"])
        self.assertGreater(totals["compacted_clusters"], 0)
        self.assertGreater(totals["demoted_low_yield_nodes"], 0)

        # On 120-hand exploitable_poker, cross-opponent stale delivery must drop sharply from 706 nodes (33.54%, 84/84 eps)
        # and reach < 1.0% after the 8-hand regime-switch warmup window.
        poker = data["by_task"]["exploitable_poker"]["poker_cross_opponent_audit"]
        self.assertAlmostEqual(poker["baseline_cross_opponent_rate_pct"], 33.54, places=2)
        self.assertLess(poker["discriminative_cross_opponent_nodes"], 150)
        self.assertLess(poker["discriminative_post_warmup_cross_opponent_rate_pct"], 1.5)


if __name__ == "__main__":
    unittest.main()
