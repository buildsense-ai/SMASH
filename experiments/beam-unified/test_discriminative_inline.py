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
        protocol = data["sampling_protocol"]
        self.assertEqual(protocol["n_total"], 60)
        self.assertEqual(protocol["per_scale"], 20)
        self.assertEqual(protocol["l1_inline_budget_bytes"], 0)
        self.assertEqual(protocol["pin_budget_bytes"], 16000)

        # Frozen historical baseline pointer invariant (Astra P2 archival schema check, not a leaderboard lock).
        self.assertEqual(mod.OPTIMAL_PRODUCTION_ARM, "3_discriminative_16k_inline_llm_d_search")
        self.assertEqual(data["recommended_production_arm"], "3_discriminative_16k_inline_llm_d_search")

        # 100% turn-anchor preservation across all supplement compaction audits.
        comp_audit = data["supplement_compaction_audit"]
        for dgraph_kind in ("llm_dgraph", "det_dgraph"):
            self.assertIn(dgraph_kind, comp_audit)
            for scale in ("100k", "500k", "1m"):
                scale_audit = comp_audit[dgraph_kind][scale]
                self.assertEqual(scale_audit["anchor_turns_before"], scale_audit["anchor_turns_after"])
                self.assertGreater(scale_audit["nodes_after"], 0)
                self.assertLessEqual(scale_audit["nodes_after"], scale_audit["nodes_before"])

        expected_arms = (
            "1_no_d_m0_fts5",
            "2_full_llm_dgraph_96k_inline",
            "3_discriminative_16k_inline_llm_d_search",
            "4_discriminative_16k_inline_det_d_search",
            "5_harness_guided_dual_seed_even_hop_16k",
            "6_p0_p1_coverage_receipt_closure_sql_16k",
            "7_p0_p1_uniform_paged_m0_search_16k",
        )
        expected_cats = ("ABS", "CR", "EO", "IE", "IF", "KU", "MSR", "PF", "SUM", "TR")
        arms = data["pooled_60"]["arms"]
        self.assertEqual(set(arms.keys()), set(expected_arms))

        for arm_name in expected_arms:
            arm = arms[arm_name]
            self.assertEqual(arm["n"], 60)
            self.assertGreaterEqual(arm["per_item"], 0.0)
            self.assertLessEqual(arm["per_item"], 100.0)
            self.assertGreaterEqual(arm["official"], 0.0)
            self.assertLessEqual(arm["official"], 100.0)
            self.assertEqual(set(arm["cats_per_item"].keys()), set(expected_cats))
            self.assertEqual(set(arm["cats_official"].keys()), set(expected_cats))
            for cat in expected_cats:
                self.assertGreaterEqual(arm["cats_per_item"][cat], 0.0)
                self.assertLessEqual(arm["cats_per_item"][cat], 100.0)
                self.assertGreaterEqual(arm["cats_official"][cat], 0.0)
                self.assertLessEqual(arm["cats_official"][cat], 100.0)
            tel = arm["telemetry"]
            for req_tel in (
                "l1_inline_rate_pct",
                "step0_bytes_mean",
                "prefix_bytes_mean",
                "prompt_tokens",
                "completion_tokens",
                "forced_finals",
            ):
                self.assertIn(req_tel, tel)
                self.assertGreaterEqual(tel[req_tel], 0)

        # Structural Step-0 budget invariants on <=16 KiB discriminative inline arms vs 96 KiB inline L1 arm.
        self.assertEqual(arms["2_full_llm_dgraph_96k_inline"]["telemetry"]["l1_inline_rate_pct"], 100.0)
        for inline_16k_arm in (
            "3_discriminative_16k_inline_llm_d_search",
            "4_discriminative_16k_inline_det_d_search",
            "5_harness_guided_dual_seed_even_hop_16k",
            "6_p0_p1_coverage_receipt_closure_sql_16k",
            "7_p0_p1_uniform_paged_m0_search_16k",
        ):
            tel = arms[inline_16k_arm]["telemetry"]
            self.assertEqual(tel["l1_inline_rate_pct"], 0.0)
            self.assertLess(tel["step0_bytes_mean"], 20_000.0)

        for scale in ("100k", "500k", "1m"):
            s_arms = data["by_scale"][scale]
            self.assertEqual(set(s_arms.keys()), set(expected_arms))
            for arm_name in expected_arms:
                s_arm = s_arms[arm_name]
                self.assertEqual(s_arm["n"], 20)
                self.assertGreaterEqual(s_arm["per_item"], 0.0)
                self.assertLessEqual(s_arm["per_item"], 100.0)
                self.assertGreaterEqual(s_arm["official"], 0.0)
                self.assertLessEqual(s_arm["official"], 100.0)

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

    def test_uniform_paged_m0_exact_conjunction_preserves_single_char_negation_overlong_and_rejects_boolean_or(self) -> None:
        mod = importlib.import_module("experiments.beam-unified.run_discriminative_inline_benchmark")
        long_clause_18 = " ".join(f"tok{i:02d}" for i in range(1, 19))
        long_clause_16 = " ".join(f"tok{i:02d}" for i in range(1, 17))
        conv = {
            "conversation_id": "paged_exact_t1",
            "chat": [
                [
                    {"id": 1, "role": "user", "content": "Ordered shoe size 9 and status approved.", "time_anchor": "April 1, 2024"},
                    {"id": 2, "role": "assistant", "content": "Noted size 9.", "time_anchor": "April 1, 2024"},
                    {"id": 3, "role": "user", "content": "Ordered shoe size 12 and status not approved.", "time_anchor": "April 1, 2024"},
                    {"id": 4, "role": "assistant", "content": "Noted size 12.", "time_anchor": "April 1, 2024"},
                    {"id": 5, "role": "user", "content": f"Prefix only {long_clause_16}", "time_anchor": "April 1, 2024"},
                    {"id": 6, "role": "assistant", "content": "Ack 16.", "time_anchor": "April 1, 2024"},
                    {"id": 7, "role": "user", "content": f"Complete {long_clause_18}", "time_anchor": "April 1, 2024"},
                    {"id": 8, "role": "assistant", "content": "Ack 18.", "time_anchor": "April 1, 2024"},
                ]
            ],
        }
        diary = {"conv_id": "paged_exact_t1", "nodes": [], "edges": []}
        rt = mod.UniformPagedM0DiscriminativeRuntime(conv, diary)
        try:
            st: dict = {}
            # 1) Single-character digit '9' must NOT be dropped in exact_conjunction!
            obs_9, _ = rt.tool({"action": "search_m0", "query": "size 9", "mode": "exact_conjunction"}, st)
            self.assertIn("exact_matches=1 ", obs_9)
            self.assertIn("size 9", obs_9)
            self.assertNotIn("size 12", obs_9)

            # 2) Negation stopword 'not' must NOT be dropped in exact_conjunction!
            obs_not, _ = rt.tool({"action": "search_m0", "query": "not approved", "mode": "exact_conjunction"}, st)
            self.assertIn("exact_matches=1 ", obs_not)
            self.assertIn("size 12", obs_not)

            # 3) Overlong (>16 terms) conjunction must NOT truncate terms 17..18 in exact_conjunction!
            obs_18, _ = rt.tool({"action": "search_m0", "query": long_clause_18, "mode": "exact_conjunction"}, st)
            self.assertIn("exact_matches=1 ", obs_18)
            self.assertIn("tok18", obs_18)

            # 4) Unimplemented Boolean OR syntax must be rejected explicitly in exact_conjunction!
            obs_or, _ = rt.tool({"action": "search_m0", "query": "size 12 OR size 9", "mode": "exact_conjunction"}, st)
            self.assertIn("search_m0 error:", obs_or)

            # 5) Ranked mode remains intact and finds ranked candidates
            obs_rk, _ = rt.tool({"action": "search_m0", "query": "size 12 OR size 9", "mode": "ranked"}, st)
            self.assertIn("mode=ranked", obs_rk)
            self.assertIn("exact_matches=2 ", obs_rk)
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
