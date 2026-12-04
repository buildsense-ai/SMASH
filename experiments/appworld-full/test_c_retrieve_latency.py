#!/usr/bin/env python3
"""Offline ($0, stdlib-only) verification of C_retrieve latency report and percentile helpers."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_c_retrieve_latency as M  # noqa: E402


class TestCRetrieveLatency(unittest.TestCase):
    def test_quantiles_exact_and_sorted(self):
        q = M.quantiles([10.0, 1.0, 5.0, 2.0, 8.0])
        self.assertEqual(q["n"], 5)
        self.assertEqual(q["p50"], 5.0)
        self.assertGreaterEqual(q["p95"], q["p50"])
        self.assertGreaterEqual(q["p99"], q["p95"])

    def test_committed_report_matches_tc120_summary_and_bounds(self):
        rep = json.loads((HERE / "reports" / "c_retrieve_latency.json").read_text())
        tc = json.loads((HERE / "reports" / "feynman_v2_tc120_summary.json").read_text())["observability"]
        self.assertEqual(rep["contract"], "smash-c-retrieve-latency/1")
        self.assertEqual(rep["llm_cost_usd_measurement"], 0.0)
        for arm_key in ("fv2_branch_faithful_tc120", "fv2_branch_hybrid_tc120"):
            a = rep["arms"][arm_key]
            self.assertEqual(a["tasks_scored"], 114)
            self.assertAlmostEqual(a["async_branch_wall_s"]["median_upper"], tc[arm_key]["branch_latency_s_median"], places=2)
            self.assertAlmostEqual(a["async_late_item_pct"], tc[arm_key]["late_pct"], places=2)
            # Non-blocking outbox drain is sub-millisecond on the main loop
            self.assertLess(a["main_loop_sync_ms"]["outbox_drain"]["p50"], 1.0)
            self.assertLess(a["main_loop_sync_ms"]["outbox_drain"]["p99"], 5.0)
            # Total synchronous per-step hook (Step 0 + gate + drain) is single-digit ms vs multi-second LLM step
            self.assertLess(a["main_loop_sync_ms"]["after_step_total"]["p50"], 15.0)
            self.assertGreater(a["main_agent_llm_step_s"]["p50"], 1.0)


if __name__ == "__main__":
    unittest.main()
