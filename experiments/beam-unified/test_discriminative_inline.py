#!/usr/bin/env python3
"""Offline unit tests for the BEAM 60-probe discriminative 16 KiB inline + compacted supplements benchmark."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT = HERE / "reports" / "discriminative_inline_benchmark_summary.json"


class TestDiscriminativeInlineBenchmark(unittest.TestCase):
    def test_supplement_compaction_preserves_turn_anchors_and_bounds_chains(self) -> None:
        mod = importlib.import_module("experiments.beam-unified.run_discriminative_inline_benchmark")
        diary = {
            "conv_id": "test_1",
            "nodes": [
                {"nid": "n1", "batch_num": 1, "title": "Deploy policy", "text": "Base rule.", "turns": [1, 2], "tags": ["rule"]},
                {"nid": "n2", "batch_num": 2, "title": "Sup 1", "text": "Cond A.", "turns": [5], "tags": ["detail"]},
                {"nid": "n3", "batch_num": 3, "title": "Sup 2", "text": "Cond B.", "turns": [9], "tags": ["detail"]},
                {"nid": "n4", "batch_num": 4, "title": "Sup 3", "text": "Cond C.", "turns": [14], "tags": ["preference"]},
            ],
            "edges": [
                {"src": "n2", "dst": "n1", "kind": "supplements"},
                {"src": "n3", "dst": "n1", "kind": "supplements"},
                {"src": "n4", "dst": "n3", "kind": "supplements"},
            ],
        }
        compacted, stats = mod.compact_diary_supplements(diary, max_supplements=2)
        self.assertEqual(stats["compacted_clusters"], 1)
        self.assertEqual(stats["folded_nodes"], 4)
        self.assertEqual(stats["anchor_turns_before"], stats["anchor_turns_after"])
        self.assertEqual(len(compacted["nodes"]), 1)
        self.assertEqual(sorted(compacted["nodes"][0]["turns"]), [1, 2, 5, 9, 14])

    def test_even_split_multihop_and_per_session_diversity_rescue_cross_session_bridge(self) -> None:
        mod = importlib.import_module("experiments.beam-unified.run_discriminative_inline_benchmark")
        nodes = [
            {"nid": f"s1_{k}", "batch_num": 1, "title": f"Migration note {k}", "text": "Gateway migration discussion.", "turns": [k], "tags": ["note"]}
            for k in range(1, 6)
        ] + [
            {"nid": "s8_bridge", "batch_num": 8, "title": "Cutover endpoint", "text": "Final cutover uses port 9443.", "turns": [88], "tags": ["decision"]},
        ]
        edges = [
            {"src": "s1_1", "dst": "s8_bridge", "kind": "requires"},
        ]
        chosen_nids = mod.select_even_hop_diverse_spine_nodes(
            question="What port was chosen for the gateway migration?",
            nodes=nodes,
            edges=edges,
            max_edges=6,
            hops=2,
            max_per_batch=2,
        )
        s1_admitted = [nid for nid in chosen_nids if nid.startswith("s1_")]
        self.assertLessEqual(len(s1_admitted), 2)
        self.assertIn("s8_bridge", chosen_nids)

    def test_committed_60probe_report_integrity_and_token_savings(self) -> None:
        mod = importlib.import_module("experiments.beam-unified.run_discriminative_inline_benchmark")
        self.assertTrue(REPORT.is_file(), f"missing {REPORT}")
        data = json.loads(REPORT.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], "smash.discriminative_inline_benchmark.v1")
        self.assertEqual(data["sampling_protocol"]["n_total"], 60)

        arms = data["pooled_60"]["arms"]
        no_d = arms["1_no_d_m0_fts5"]
        full_96k = arms["2_full_llm_dgraph_96k_inline"]
        disc_llm = arms["3_discriminative_16k_inline_llm_d_search"]
        disc_det = arms["4_discriminative_16k_inline_det_d_search"]
        harness_arm = arms["5_harness_guided_dual_seed_even_hop_16k"]
        sql_arm = arms["6_p0_p1_coverage_receipt_closure_sql_16k"]

        # Step-0 inline L1 rate must be strictly 0.0% on all #43 discriminative inline arms,
        # cutting Step-0 bytes and total prompt tokens sharply relative to 96 kB inline L1.
        self.assertEqual(disc_llm["telemetry"]["l1_inline_rate_pct"], 0.0)
        self.assertEqual(disc_det["telemetry"]["l1_inline_rate_pct"], 0.0)
        self.assertEqual(harness_arm["telemetry"]["l1_inline_rate_pct"], 0.0)
        self.assertEqual(sql_arm["telemetry"]["l1_inline_rate_pct"], 0.0)
        self.assertLess(disc_llm["telemetry"]["step0_bytes_mean"], 20_000.0)
        self.assertLess(harness_arm["telemetry"]["step0_bytes_mean"], 20_000.0)
        self.assertLess(sql_arm["telemetry"]["step0_bytes_mean"], 20_000.0)
        self.assertLess(disc_det["telemetry"]["step0_bytes_mean"], 15_000.0)
        self.assertLess(disc_llm["telemetry"]["prompt_tokens"], 0.60 * full_96k["telemetry"]["prompt_tokens"])
        self.assertLess(harness_arm["telemetry"]["prompt_tokens"], 0.62 * full_96k["telemetry"]["prompt_tokens"])
        self.assertLess(sql_arm["telemetry"]["prompt_tokens"], 0.65 * full_96k["telemetry"]["prompt_tokens"])
        self.assertLess(disc_det["telemetry"]["prompt_tokens"], 0.60 * full_96k["telemetry"]["prompt_tokens"])
        self.assertGreater(harness_arm["per_item"], full_96k["per_item"])
        self.assertGreater(harness_arm["official"], full_96k["official"])
        self.assertGreater(
            data["by_scale"]["500k"]["5_harness_guided_dual_seed_even_hop_16k"]["official"],
            data["by_scale"]["500k"]["3_discriminative_16k_inline_llm_d_search"]["official"],
        )

        # Uniform zero-regex general production policy remains Arm 3; Arm 6 validates the conjunctive-SQL diagnostic upper bound.
        self.assertEqual(mod.OPTIMAL_PRODUCTION_ARM, "3_discriminative_16k_inline_llm_d_search")
        self.assertEqual(data["recommended_production_arm"], "3_discriminative_16k_inline_llm_d_search")
        self.assertGreater(sql_arm["per_item"], disc_llm["per_item"])
        self.assertGreater(sql_arm["official"], disc_llm["official"])
        self.assertGreater(sql_arm["per_item"], no_d["per_item"])
        self.assertGreater(sql_arm["official"], no_d["official"])
        self.assertEqual(sql_arm["cats_per_item"]["ABS"], 100.0)
        self.assertGreater(sql_arm["cats_per_item"]["MSR"], disc_llm["cats_per_item"]["MSR"])
        self.assertGreater(disc_llm["per_item"], harness_arm["per_item"])
        self.assertGreater(disc_llm["official"], harness_arm["official"])
        self.assertGreater(disc_llm["cats_per_item"]["ABS"], harness_arm["cats_per_item"]["ABS"])

        # Discriminative <=16 KiB inline D_llm cures the 96 kB inline L1 dilution (pooled, ABS, 500K, and 1M)
        # and achieves the highest pooled official BEAM score across all 5 arms.
        self.assertGreater(disc_llm["per_item"], full_96k["per_item"])
        self.assertGreater(disc_llm["official"], full_96k["official"])
        self.assertGreater(disc_llm["official"], no_d["official"])
        self.assertEqual(disc_llm["cats_per_item"]["ABS"], 100.0)
        self.assertGreater(disc_llm["cats_per_item"]["ABS"], full_96k["cats_per_item"]["ABS"])

        for scale in ("500k", "1m"):
            s_arms = data["by_scale"][scale]
            self.assertGreater(
                s_arms["3_discriminative_16k_inline_llm_d_search"]["per_item"],
                s_arms["2_full_llm_dgraph_96k_inline"]["per_item"],
            )
            self.assertGreater(
                s_arms["3_discriminative_16k_inline_llm_d_search"]["per_item"],
                s_arms["1_no_d_m0_fts5"]["per_item"],
            )

    def test_closure_sql_runtime_enforces_readonly_views_and_coverage_receipt(self) -> None:
        mod = importlib.import_module("experiments.beam-unified.run_discriminative_inline_benchmark")
        self.assertIsNone(
            mod.validate_readonly_closure_sql(
                "SELECT turn_idx, batch_num, user_text FROM v_visible_m0 WHERE lower(user_text) LIKE '%shoe%'"
            )
        )
        self.assertIsNotNone(mod.validate_readonly_closure_sql("DELETE FROM v_visible_m0"))
        self.assertIsNotNone(mod.validate_readonly_closure_sql("SELECT * FROM m0"))
        self.assertIsNotNone(mod.validate_readonly_closure_sql("SELECT * FROM sqlite_master"))
        # Validator must reject both unclosed and grammar-auto-closed mid-clause truncated "final" JSON.
        val_step1 = mod.make_closure_sql_validator(1)
        self.assertIsNotNone(
            val_step1('{"action": "final", "mode": "direct", "asks": "other", "supporting_chat_ids": [1], "response": "cut off (')
        )
        self.assertIsNotNone(
            val_step1('{"action": "final", "mode": "direct", "asks": "other", "supporting_chat_ids": [1], "response": "goal (\"}"}')
        )
        self.assertIsNotNone(
            val_step1('{"action": "final", "mode": "direct", "asks": "other", "supporting_chat_ids": [1], "response": "converted into a maintenance goal ("}')
        )

        conv = {
            "conversation_id": "sql_t1",
            "chat": [
                [
                    {
                        "id": b * 2 - 1,
                        "role": "user",
                        "content": f"In session {b} I paid ${b * 100} for coaching and wore shoe size {8 + b}.",
                        "time_anchor": f"March {b}, 2024",
                    },
                    {
                        "id": b * 2,
                        "role": "assistant",
                        "content": "Noted.",
                        "time_anchor": f"March {b}, 2024",
                    },
                ]
                for b in range(1, 9)
            ],
        }
        diary = {
            "conv_id": "sql_t1",
            "nodes": [
                {"nid": "d1", "batch_num": 1, "day": "2024-03-01", "msg_ids": [1, 2], "title": "Old fee", "text": "Paid $100 initial fee.", "turn_indices": [0], "tags": ["fact"]},
                {"nid": "d2", "batch_num": 2, "day": "2024-03-02", "msg_ids": [3, 4], "title": "Corrected fee", "text": "Updated coaching fee record.", "turn_indices": [1], "tags": ["fact"]},
            ],
            "edges": [
                {"source_nid": "d2", "target_nid": "d1", "kind": "corrects"},
            ],
        }
        rt = mod.ClosureSQLDiscriminativeRuntime(conv, diary)
        try:
            qframe, _ = rt.question_frame("How much have I paid in total for coaching?")
            self.assertIn("[CoverageReceipt ", qframe)
            # v_active_d must exclude superseded node d1 while retaining active node d2!
            obs_d, _ = rt.tool({"action": "query_hypergraph_sql", "sql": "SELECT nid, title FROM v_active_d ORDER BY nid"}, {})
            self.assertIn("d2", obs_d)
            self.assertNotIn("d1", obs_d)
            self.assertIn("[SQLQueryReceipt ", obs_d)
            # v_visible_m0 exhaustive SQL query finds all 8 sessions without Top-6 Step-0 truncation
            obs_m0, _ = rt.tool(
                {
                    "action": "query_hypergraph_sql",
                    "sql": "SELECT COUNT(*) AS n_sessions, SUM(metric_val) AS total_val FROM v_d_observations WHERE metric_raw LIKE '$%'",
                },
                {},
            )
            self.assertIn("3600", obs_m0)

            # Action 1A: fts_match(turn_idx, '...') inside closure SQL matches Porter-stemmed inflections ("paid" <-> "paying", "wore"/"wearing")
            obs_fts, _ = rt.tool(
                {
                    "action": "query_hypergraph_sql",
                    "sql": "SELECT COUNT(*) AS c FROM v_visible_m0 WHERE fts_match(turn_idx, 'coaching shoe')",
                },
                {},
            )
            self.assertIn('"c": 8', obs_fts)

            # Action 1B: Intent gate enables extended SQL/rounds on exhaustive multi-session queries, NOT on single-fact/abstention probes
            self.assertTrue(mod.is_exhaustive_multisession_query("How much have I paid in total so far for coaching across our conversations?"))
            self.assertTrue(mod.is_exhaustive_multisession_query("Can you give me a complete summary of how my training progressed?"))
            self.assertFalse(mod.is_exhaustive_multisession_query("Can you tell me more about Omar's professional background and qualifications?"))
            self.assertFalse(mod.is_exhaustive_multisession_query("Have I ever used digital software to draft my will?"))

            # Action 1C: Conjunctive coverage returns 0 uninspected sessions when an asked attribute is absent
            cov_abs = rt.compute_conjunctive_coverage("What degrees and university qualifications did Omar earn?")
            self.assertEqual(cov_abs["conjunctive_hit_sessions"], 0)
            cov_hit = rt.compute_conjunctive_coverage("How much have I paid in total for coaching shoe sessions?")
            self.assertEqual(cov_hit["conjunctive_hit_sessions"], 8)
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
