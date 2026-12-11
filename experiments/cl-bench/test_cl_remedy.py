#!/usr/bin/env python3
"""Offline ($0, zero-`runs/` dependency) unit tests for `remedy_regime_audit.py`."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import remedy_regime_audit as RRA  # noqa: E402


class TestClBenchRemedyAudit(unittest.TestCase):
    def test_recompute_audit_matches_committed_report(self):
        rep = RRA.run_cl_remedy_audit()
        self.assertEqual(rep["schema_version"], "smash.cl_bench_remedy_audit.v1")
        self.assertEqual(rep["write_time_llm_cost_usd"], 0.0)
        self.assertTrue(rep["preserves_confirmatory_cl_bench_report"])

        # Verify thresholded passthrough improves 6-task macro mean over both pure ICL (0.33554) and pure SMASH-CL (0.35932)
        p110 = rep["thresholded_passthrough_policies"]["token_threshold_110k"]
        povf = rep["thresholded_passthrough_policies"]["overflow_triggered_passthrough"]
        self.assertGreater(p110["policy_normalized_reward_mean"], 0.35932)
        self.assertGreater(povf["policy_normalized_reward_mean"], 0.375)

        # Verify sliding recency-decay window W=8 cuts post-warmup cross-opponent contamination from 33.54% to < 1.0%
        decay = rep["exploitable_poker_non_stationary_audit"]["hypergraph_contamination_and_decay"]["decay_replay"]
        self.assertAlmostEqual(decay["no_decay"]["cross_opponent_node_rate_pct"], 33.54, places=2)
        self.assertLess(decay["window_8"]["post_warmup_cross_opponent_rate_pct"], 1.0)


if __name__ == "__main__":
    unittest.main()
