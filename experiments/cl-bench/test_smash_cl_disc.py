"""Offline TDD unit tests ($0 API cost) for discriminative SMASH-CL (`smash_cl_disc.py`)."""

from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from test_smash_cl import TestZeroDomainLeakage  # noqa: E402
import smash_cl_disc as disc  # noqa: E402


class TestSmashCLDisc(unittest.TestCase):
    def test_zero_domain_leakage_in_disc_engine(self):
        repo_root = EXP_DIR.parents[1]
        upstream_sys = repo_root / "runs/cl-bench-disc/upstream/src/systems/smash_cl_disc/system.py"
        targets = [EXP_DIR / "smash_cl_disc.py"]
        if upstream_sys.exists():
            targets.append(upstream_sys)
        for path in targets:
            txt = path.read_text(encoding="utf-8").lower()
            for term in TestZeroDomainLeakage.FORBIDDEN:
                m = re.search(rf"\b{re.escape(term)}\b", txt)
                self.assertIsNone(
                    m,
                    f"Forbidden domain term {term!r} found in {path.name}",
                )

    def test_duplicate_non_error_action_classified_as_redundant_retry_and_watchdog(self):
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "ep.db")
            try:
                ep = store.open_episode("inst-1", 0)
                store.append_turn(ep, 0, "query", "Inspect environment schema")
                store.append_turn(ep, 0, "action", '{"tool":"get_meta","args":{}}')
                store.append_turn(ep, 0, "feedback", "Columns: alpha, beta, gamma", {"instance_complete": False})
                sc0 = store.record_exec_edge(ep, 0, "Columns: alpha, beta, gamma", False)
                self.assertEqual(sc0, "clean_observation")

                # Exact same non-error action + identical feedback on next turn -> redundant_retry
                store.append_turn(ep, 1, "query", "Next step")
                store.append_turn(ep, 1, "action", '{"tool":"get_meta","args":{}}')
                store.append_turn(ep, 1, "feedback", "Columns: alpha, beta, gamma", {"instance_complete": False})
                sc1 = store.record_exec_edge(ep, 1, "Columns: alpha, beta, gamma", False)
                self.assertEqual(sc1, "redundant_retry")

                g = disc.DiscriminativeHypergraph()
                hint = disc.lookup_watchdog_hint_disc(
                    store=store,
                    graph=g,
                    feedback_content="Columns: alpha, beta, gamma",
                    last_action='{"tool":"get_meta","args":{}}',
                    exclude_episode=ep,
                    signal_class=sc1,
                )
                self.assertIn("WATCHDOG", hint)
                self.assertIn("distinct", hint.lower())
            finally:
                store.close()

    def test_discriminative_consolidation_enforces_draft_qualifiers_and_contrastive_pair(self):
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "ep.db")
            try:
                ep1 = store.open_episode("inst-1", 0)
                store.append_turn(ep1, 0, "query", "Compute aggregate metric")
                store.append_turn(ep1, 0, "action", '{"tool":"run_agg","filter":"non_null"}')
                store.append_turn(ep1, 0, "feedback", "agg_result=12.4", {"instance_complete": True, "success": True, "reward": 0.9})
                store.record_exec_edge(ep1, 0, "agg_result=12.4", True)
                store.close_episode(ep1, {"success": True, "reward": 0.9})

                ep2 = store.open_episode("inst-2", 1)
                store.append_turn(ep2, 0, "query", "Compute aggregate metric on batch 2")
                store.append_turn(ep2, 0, "action", '{"tool":"get_meta"}')
                store.append_turn(ep2, 0, "feedback", "Budget exhausted. Score=-0.1", {"instance_complete": True, "success": False, "reward": -0.1})
                store.record_exec_edge(ep2, 0, "Budget exhausted. Score=-0.1", True)
                store.close_episode(ep2, {"success": False, "reward": -0.1})

                contrast = disc.build_contrastive_pair_digest(store, ep2)
                self.assertIsNotNone(contrast)
                self.assertEqual(contrast["positive_episode"], ep1)
                self.assertEqual(contrast["negative_episode"], ep2)
                self.assertTrue(len(contrast["only_in_positive_actions"]) >= 1)

                g = disc.DiscriminativeHypergraph()
                stats = disc.apply_discriminative_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "agg_filter_rule",
                                "kind": "learning",
                                "status": "VERIFIED",  # Even if LLM outputs VERIFIED, single-ep enters as DRAFT
                                "proposition": "Run non_null aggregate query before budget exhaustion",
                                "regime": "batch_agg",
                                "conditions": ["when computing batch aggregate metrics"],
                                "omissions": ["never copy numeric agg_result=12.4 across instances without querying"],
                                "quote": "Budget exhausted",
                                "turn_indices": [0],
                            }
                        ],
                        "edges": [],
                    },
                    episode_id=ep2,
                    store=store,
                    contrast_pair=contrast,
                )
                self.assertEqual(stats["nodes_added"], 1)
                n = next(iter(g.nodes.values()))
                self.assertEqual(n.status, "DRAFT")
                self.assertEqual(n.role, "learning")
                self.assertIn(ep1, n.anchors)
                self.assertIn(ep2, n.anchors)
                self.assertTrue(len(n.conditions) >= 1)
                self.assertTrue(len(n.omissions) >= 1)
            finally:
                store.close()

    def test_supplement_cluster_compaction_preserves_anchor_union_and_fail_closed_invalidation(self):
        g = disc.DiscriminativeHypergraph()
        base = g.add_node(
            slot_key="schema_rule",
            kind="invariant",
            status="DRAFT",
            proposition="Base table requires integer cents conversion",
            regime="catalog_v1",
            conditions=["prc column in cents"],
            omissions=["do not copy median across categories"],
            source_ep=1,
        )
        s1 = g.add_node(
            slot_key="schema_rule_s1",
            kind="observation",
            status="DRAFT",
            proposition="Filter prc != 0 before dividing by 100.0",
            regime="catalog_v1",
            conditions=["non-zero price filter"],
            omissions=["check null rows"],
            source_ep=2,
        )
        s2 = g.add_node(
            slot_key="schema_rule_s2",
            kind="observation",
            status="DRAFT",
            proposition="Avoid prc_usd IS NOT NULL because valid prc rows have NULL prc_usd",
            regime="catalog_v1",
            conditions=["prc_usd nullable"],
            omissions=["re-query per category"],
            source_ep=3,
        )
        s3 = g.add_node(
            slot_key="schema_rule_s3",
            kind="observation",
            status="DRAFT",
            proposition="Handle even row count median via AVG of middle two sorted rows",
            regime="catalog_v1",
            conditions=["even row count"],
            omissions=["do not hardcode row count"],
            source_ep=4,
        )
        g.add_edge("supplements", [s1], base, episode_id=2)
        g.add_edge("supplements", [s2], base, episode_id=3)
        g.add_edge("supplements", [s3], base, episode_id=4)

        comp = g.compact_supplement_clusters(max_chain_nodes=2, now_episode=4)
        self.assertEqual(comp["clusters_compacted"], 1)
        self.assertEqual(comp["nodes_superseded"], 4)

        merged_id = comp["merged_ids"][0]
        merged = g.nodes[merged_id]
        self.assertEqual(merged.status, "DRAFT")
        self.assertEqual(sorted(merged.anchors), [1, 2, 3, 4])
        for old_id in (base, s1, s2, s3):
            self.assertEqual(g.nodes[old_id].status, "SUPERSEDED")
            self.assertEqual(g.nodes[old_id].merged_into, merged_id)

        closure = g.compute_closure()
        self.assertEqual(closure["active_ids"], [merged_id])

        # Correcting the compacted rule (or invalidating any constituent episode) fails closed with 0 leaks
        c_new = g.add_node(
            slot_key="schema_rule",
            kind="invariant",
            status="DRAFT",
            proposition="Catalog v2 stores prc directly in decimal dollars",
            regime="catalog_v1",
            conditions=["schema v2"],
            omissions=["verify column type first"],
            source_ep=5,
        )
        g.add_edge("corrects", [c_new], merged_id, episode_id=5)
        closure2 = g.compute_closure()
        self.assertIn(c_new, closure2["active_ids"])
        self.assertNotIn(merged_id, closure2["active_ids"])
        for old_id in (base, s1, s2, s3):
            self.assertNotIn(old_id, closure2["active_ids"])

    def test_feedback_utility_demotes_low_yield_or_net_failed_drafts_from_inline(self):
        g = disc.DiscriminativeHypergraph()
        good = g.add_node(
            slot_key="good_rule",
            kind="strategy",
            status="DRAFT",
            proposition="Run aggregate query first within action budget",
            regime="global",
            conditions=["tabular query task"],
            omissions=["verify table columns first"],
            source_ep=1,
        )
        noisy = g.add_node(
            slot_key="noisy_rule",
            kind="observation",
            status="DRAFT",
            proposition="Unrelated verbose observation from failed run",
            regime="global",
            conditions=["always"],
            omissions=["none"],
            source_ep=2,
        )
        # Noisy rule delivered in 3 failed/unretained episodes -> demoted from Step-0 inline
        for ep in (3, 4, 5):
            g.record_episode_feedback(
                delivered_ids=[good, noisy],
                action_text="SELECT AVG(val) FROM tbl -- aggregate query",
                outcome="failed" if ep in (3, 4) else "succeeded",
                retained_only={good},
            )

        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="Run aggregate query on table", now_episode=6, max_chars=4000
        )
        self.assertIn(good, delivered)
        self.assertNotIn(noisy, delivered)
        self.assertIn("COND:", block)
        self.assertIn("OMIT/VERIFY:", block)

    def test_paired_3env_report_math_matches_official_formulas(self):
        import run_discriminative_cl_benchmark as runner

        fake_per_item = {
            "splits": {
                "cohort_studies": {
                    "reference_total": 3.24404,
                    "g54_stateless_baseline_total": -0.097713,
                    "items": [
                        {
                            "id": "i0",
                            "instance_index": 0,
                            "grades": {
                                "stateless": {"reward": 0.01, "smash_baseline": 0.005},
                                "icl": {"reward": 0.02},
                                "smash_cl": {"reward": -0.01},
                            },
                        },
                        {
                            "id": "i1",
                            "instance_index": 1,
                            "grades": {
                                "stateless": {"reward": 0.01, "smash_baseline": 0.015},
                                "icl": {"reward": 0.03},
                                "smash_cl": {"reward": 0.00},
                            },
                        },
                    ],
                }
            }
        }
        fake_disc_outcomes = {
            "cohort_studies": {
                "by_id": {"i0": 0.05, "i1": 0.06},
                "by_idx": {0: 0.05, 1: 0.06},
                "hypergraph_stats": {
                    "nodes": 5,
                    "draft_active": 3,
                    "superseded": 1,
                    "demoted_low_yield": 0,
                    "falsified": 1,
                    "edges": 4,
                    "corrects": 1,
                    "requires": 1,
                    "supplements": 2,
                    "episodes_reflected": 1,
                },
                "step0_mean_chars": 4200.0,
                "step0_d_mean_chars": 900.0,
                "step0_m0_mean_chars": 3300.0,
                "steps_zero_submissions": 0,
            }
        }
        rep = runner.compute_paired_3env_report(
            per_item=fake_per_item,
            disc_by_task=fake_disc_outcomes,
            tasks=["cohort_studies"],
            ledger_summary={"total_cost_usd": 0.12, "calls": 10},
        )
        t_rep = rep["per_task"]["cohort_studies"]
        self.assertAlmostEqual(t_rep["smash_cl_disc"]["total_reward"], 0.11, places=6)
        self.assertEqual(t_rep["paired_vs_icl"]["wins"], 2)
        self.assertEqual(t_rep["paired_vs_icl"]["losses"], 0)
        self.assertEqual(t_rep["paired_vs_smash_cl"]["wins"], 2)
        self.assertGreater(
            t_rep["smash_cl_disc"]["normalized_reward"],
            t_rep["icl"]["normalized_reward"],
        )

    def test_corroborated_draft_renders_reuse_tag_for_query_efficiency(self):
        g = disc.DiscriminativeHypergraph()
        nid = g.add_node(
            slot_key="table_schema_inv",
            kind="invariant",
            status="DRAFT",
            proposition="items_g2 stores prc in integer cents",
            regime="items_g2",
            conditions=["querying items_g2 price"],
            omissions=["compute target aggregate for current question"],
            source_ep=1,
            extra_anchors=[2],
        )
        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="price in items_g2", now_episode=3, max_chars=4000
        )
        self.assertIn(nid, delivered)
        self.assertIn("DRAFT+CORROBORATED(x2)", block)
        self.assertIn("minimize", disc.DISCRIMINATIVE_SYSTEM_PROMPT.lower())

    def test_committed_live_3env_summary_integrity_and_sanitization(self):
        import json

        rep_path = EXP_DIR / "reports" / "cl_discriminative_live_3env_summary.json"
        raw_txt = rep_path.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", raw_txt)
        self.assertNotIn("Bearer ", raw_txt)
        data = json.loads(raw_txt)
        self.assertEqual(data["schema_version"], "smash.cl_discriminative_live_3env.v1")
        self.assertTrue(data["preserves_confirmatory_cl_bench_reports"])
        self.assertEqual(data["n_instances_total"], 72)
        db = data["per_task"]["database_exploration"]
        self.assertGreater(
            db["smash_cl_disc"]["normalized_reward"],
            db["smash_cl"]["normalized_reward"],
        )
        self.assertGreater(
            db["smash_cl_disc"]["normalized_reward"],
            db["icl"]["normalized_reward"],
        )
        sp = data["per_task"]["sales_prediction"]
        self.assertGreater(
            sp["smash_cl_disc"]["normalized_reward"],
            sp["icl"]["normalized_reward"] + 0.40,
        )

    def test_step0_ranking_rejects_spurious_char_trigram_noise_and_preserves_clean_api(self):
        g = disc.DiscriminativeHypergraph()
        # Older rule shares zero words with "professional qualifications", only substring char 3-grams ("pro","ion","ati","ali")
        n_spurious = g.add_node(
            slot_key="legacy_note",
            kind="invariant",
            status="DRAFT",
            proposition="Calibration migration allocationational protocolization",
            regime="global",
            conditions=["legacy"],
            omissions=["none"],
            source_ep=1,
        )
        # Newer rule also has zero word overlap with query, so pure word-level ranking must prefer newer recency (ep=5 > ep=1)
        n_recent = g.add_node(
            slot_key="fresh_rule",
            kind="invariant",
            status="DRAFT",
            proposition="Execute single verified aggregate SQL directly",
            regime="global",
            conditions=["current"],
            omissions=["none"],
            source_ep=5,
        )
        closure = g.compute_closure()
        _, delivered = disc.render_discriminative_hypergraph_block(
            g,
            closure,
            query_prompt="professional qualifications",
            now_episode=6,
            max_chars=5000,
        )
        self.assertEqual(delivered[0], n_recent)
        self.assertEqual(delivered[1], n_spurious)
        # Optimal #43 branch code must NOT retain suboptimal Step-0 char-3gram / ascending-exemplar heuristics.
        self.assertFalse(hasattr(disc, "word_trigram_idf_similarity"))
        self.assertFalse(hasattr(disc.EpisodeStoreDisc, "render_episode_evidence_whole_tabular"))

    def test_p0_context_router_changepoint_epoch_and_closure_sql_observations(self):
        # 1. Section 6 context router: unsupervised within window -> raw_m0_passthrough;
        # evaluative supervision or token overflow -> bounded_discriminative.
        r_pass = disc.select_context_route(
            cumulative_tokens=64000,
            window_token_limit=128000,
            reserve_tokens=2000,
            supervised_episodes=0,
            has_changepoint=False,
        )
        self.assertEqual(r_pass["route"], "raw_m0_passthrough")

        r_sup = disc.select_context_route(
            cumulative_tokens=18000,
            window_token_limit=128000,
            reserve_tokens=2000,
            supervised_episodes=1,
            has_changepoint=False,
        )
        self.assertEqual(r_sup["route"], "bounded_discriminative")

        # 2. Changepoint notice advances epoch and strips stale CORROBORATED priority from pre-drift rules.
        self.assertTrue(
            disc.detect_changepoint_notice(
                "NOTICE: The live database schema or contents may have changed since your earlier exploration."
            )
        )
        g = disc.DiscriminativeHypergraph()
        old_corrob = g.add_node(
            slot_key="legacy_table_map",
            kind="invariant",
            status="DRAFT",
            proposition="items_g2 stores price in integer cents",
            regime="global",
            conditions=["old schema"],
            omissions=["none"],
            source_ep=2,
            extra_anchors=[3, 4, 5],
        )
        g.note_changepoint(at_episode=21, reason="schema_drift_notice")
        fresh_draft = g.add_node(
            slot_key="fresh_table_map",
            kind="invariant",
            status="DRAFT",
            proposition="items_g2 stores price in decimal dollars after migration",
            regime="global",
            conditions=["post-notice"],
            omissions=["none"],
            source_ep=21,
        )
        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="price in items_g2", now_episode=22, max_chars=4000
        )
        # Fresh post-changepoint rule must rank ahead of pre-changepoint rule, which must be marked PRE_CHANGEPOINT!
        self.assertEqual(delivered[0], fresh_draft)
        self.assertIn("PRE_CHANGEPOINT", block)
        self.assertNotIn(f"{old_corrob} DRAFT+CORROBORATED", block)

        # 3. Closure-safe read-only SQL over anchored observations & episodes.
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "obs.db")
            try:
                ep1 = store.open_episode("study:1", 0)
                store.append_turn(ep1, 0, "query", "Study 1 brief")
                store.append_turn(ep1, 0, "feedback", "Report submitted for HERALD.\nMoving to study 2/20...", {"instance_complete": True})
                store.record_exec_edge(ep1, 0, "Report submitted for HERALD.", True)
                store.close_episode(ep1, {"summary": "Report submitted"})
                self.assertFalse(store.has_evaluative_outcome(ep1))

                ep2 = store.open_episode("year:2027", 1)
                store.append_turn(ep2, 0, "query", "Forecast 2027")
                store.append_turn(ep2, 0, "feedback", "Predictions recorded. Composite score: 0.846.", {"instance_complete": True})
                store.record_exec_edge(ep2, 0, "Composite score: 0.846", True)
                store.close_episode(ep2, {"summary": "Composite score: 0.846"})
                self.assertTrue(store.has_evaluative_outcome(ep2))
                self.assertEqual(store.classify_episode_outcome(ep2), "succeeded")

                store.record_anchored_observation(
                    episode_id=ep1,
                    turn_index=0,
                    slot_key="survival_curve",
                    regime="herald",
                    dims={"cohort": "voc_3_6"},
                    metrics={"s12": 0.743, "s24": 0.361},
                )
                sql_res = store.query_hypergraph_sql(
                    "SELECT slot_key, regime, metric_key, AVG(metric_val) AS avg_v FROM v_d_observations GROUP BY slot_key, regime, metric_key"
                )
                self.assertIn("0.743", sql_res)
                self.assertIn("[SQLQueryReceipt ", sql_res)
                with self.assertRaises(ValueError):
                    store.query_hypergraph_sql("DROP TABLE episodes")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
