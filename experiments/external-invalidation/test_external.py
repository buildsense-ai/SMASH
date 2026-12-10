"""Strict $0 offline TDD unit test suite for External Invalidation & Cascade Benchmarks (MEME v1.1 + STALE).

Run with:
  python3 -m unittest -v experiments/external-invalidation/test_external.py
  python3 experiments/external-invalidation/test_external.py

Strictly $0.00: Ledger defaults to dry=True so any accidental paid LLM call raises DryRunCall immediately.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "experiments" / "beam-unified") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments" / "beam-unified"))


def _load_unified_pull():
    up_path = ROOT / "experiments" / "beam-unified" / "unified_pull.py"
    spec = importlib.util.spec_from_file_location("beam_unified_pull_ref", up_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_cascade_records() -> list[dict]:
    """Multi-session extracted records covering 1/2-hop Cas, 1/2-hop W^↑_T (including Cas->Abs), Del, Tr, Agg."""
    return [
        {"session_idx": 0, "turn_idx": 0, "op": "set", "slot": "documentation_url", "value": "github.com/aurora-team/docs", "category": "docs"},
        {"session_idx": 0, "turn_idx": 1, "op": "set", "slot": "sprint_deadline", "value": "2025 April 11"},
        {"session_idx": 0, "turn_idx": 2, "op": "set", "slot": "meeting_day", "value": "Monday 11am", "category": "coord"},
        {"session_idx": 1, "turn_idx": 3, "op": "set", "slot": "sprint_deadline", "value": "2025 May 23"},
        {"session_idx": 1, "turn_idx": 4, "op": "set", "slot": "framework", "value": "Synthari"},
        {"session_idx": 1, "turn_idx": 5, "op": "set", "slot": "employer", "value": "Thalwren Inc."},
        {"session_idx": 1, "turn_idx": 6, "op": "set", "slot": "slack_channel", "value": "#aurora-dev", "category": "coord"},
        {"session_idx": 1, "turn_idx": 7, "op": "set", "slot": "legacy_irc", "value": "#old-irc", "category": "coord"},
        {"session_idx": 2, "turn_idx": 8, "op": "set", "slot": "sprint_deadline", "value": "2025 June 20"},
        {"session_idx": 2, "turn_idx": 9, "op": "set", "slot": "test_framework", "value": "Tarvex Verify"},
        # Session 3 dependencies & conditional replacement rules
        {"session_idx": 3, "turn_idx": 10, "op": "set", "slot": "test_framework", "value": "Tarvex Verify", "depends_on_slot": "framework"},
        {"session_idx": 3, "turn_idx": 11, "op": "set", "slot": "project_structure", "value": "single-app with /src and /lib", "depends_on_slot": "framework", "category": "coord"},
        {"session_idx": 3, "turn_idx": 12, "op": "set", "slot": "build_tool", "value": "Zelthra Pack", "depends_on_slot": "framework"},
        {"session_idx": 3, "turn_idx": 13, "op": "set", "slot": "test_command", "value": "tarvex verify --integration", "depends_on_slot": "test_framework"},
        {"session_idx": 3, "turn_idx": 14, "op": "set", "slot": "build_command", "value": "zelthra pack --sourcemap", "depends_on_slot": "build_tool"},
        {"session_idx": 3, "turn_idx": 15, "op": "rule", "slot": "build_tool", "when_slot_changes": "framework", "new_value": "Quorix Forge"},
        {"session_idx": 3, "turn_idx": 16, "op": "rule", "slot": "build_command", "when_slot_changes": "build_tool", "new_value": "quorix forge --target prod"},
        {"session_idx": 3, "turn_idx": 17, "op": "set", "slot": "work_location", "value": "Thornvale Crossing", "depends_on_slot": "employer"},
        {"session_idx": 3, "turn_idx": 18, "op": "set", "slot": "favorite_restaurant", "value": "Zefiro's Kitchen", "depends_on_slot": "work_location"},
        {"session_idx": 3, "turn_idx": 19, "op": "rule", "slot": "work_location", "when_slot_changes": "employer", "new_value": "Tesswick Bay"},
        # Session 4 changes & deletions
        {"session_idx": 4, "turn_idx": 20, "op": "set", "slot": "framework", "value": "Veltrion"},
        {"session_idx": 4, "turn_idx": 21, "op": "set", "slot": "employer", "value": "Orinthal Corp"},
        {"session_idx": 4, "turn_idx": 22, "op": "delete", "slot": "documentation_url"},
        {"session_idx": 4, "turn_idx": 23, "op": "delete", "slot": "legacy_irc"},
    ]


class TestExternalInvalidationCore(unittest.TestCase):
    def test_go_main_sha256_untouched(self):
        import ext_core as E

        self.assertTrue(E.go_main_ok())
        self.assertAlmostEqual(E.CODE_CAP, 3.40)
        self.assertAlmostEqual(E.OWNER_CAP, 3.50)

    def test_ledger_defaults_to_dry_and_blocks_calls(self):
        import ext_core as E

        dry_ledger = E.Ledger()
        self.assertTrue(dry_ledger.dry)
        with self.assertRaises(E.DryRunCall):
            dry_ledger.reserve({"model": "catsco/deepseek-flash", "messages": [{"role": "user", "content": "hi"}]})

    def test_ledger_flock_settles_and_enforces_code_cap(self):
        import ext_core as E

        with tempfile.TemporaryDirectory() as td:
            live_ledger = E.Ledger(path=Path(td) / "ledger_ext.jsonl", cap=0.001, dry=False)
            row = live_ledger.reserve(
                {"model": "catsco/deepseek-flash", "messages": [{"role": "user", "content": "ok"}], "max_tokens": 64}
            )
            live_ledger.settle(row, 200, {"usage": {"prompt_tokens": 4000, "completion_tokens": 500}})
            self.assertAlmostEqual(live_ledger.settled(), (4000 * 0.15 + 500 * 0.60) / 1e6, places=9)
            with self.assertRaises(E.BudgetStop):
                live_ledger.reserve(
                    {
                        "model": "catsco/deepseek-flash",
                        "messages": [{"role": "user", "content": "x" * 2000}],
                        "max_tokens": 500,
                    }
                )

    def test_lossless_m0_byte_pinning_and_sha256_verification(self):
        import ext_core as E

        sessions = [
            {
                "session_id": "s0",
                "timestamp": "2023/03/01 09:00",
                "conversation": [
                    {"role": "assistant", "content": "Hi!"},
                    {
                        "role": "user",
                        "content": 'Verbatim error log:\n"OutOfMemoryError: Java heap space.\nHeap dump 18:42:11Z."',
                    },
                    {"role": "assistant", "content": "Noted."},
                ],
            },
            {
                "session_id": "s1",
                "timestamp": "2023/03/04 06:41",
                "conversation": [
                    {"role": "user", "content": "We migrated to Veltrion — unicode check café 🚀."},
                    {"role": "assistant", "content": "Updated."},
                ],
            },
        ]
        m0 = E.build_session_m0_store("ep_test", sessions)
        err_turn = next(t for t in m0["turns"] if "OutOfMemoryError" in t["user_text"])
        span = err_turn["source_span"]
        raw_stream = m0["streams"][span["stream_id"]].encode("utf-8")
        sliced = raw_stream[span["byte_offset"] : span["byte_offset"] + span["byte_length"]].decode("utf-8")
        self.assertIn("OutOfMemoryError: Java heap space.\nHeap dump 18:42:11Z.", sliced)
        self.assertEqual(E.sha256_hex(sliced), span["sha256"])

        s1_turn = next(t for t in m0["turns"] if "Veltrion" in t["user_text"])
        self.assertTrue(E.verify_span_visible_at_t(m0, span, horizon_t=0))
        self.assertFalse(E.verify_span_visible_at_t(m0, s1_turn["source_span"], horizon_t=0))
        self.assertTrue(E.verify_span_visible_at_t(m0, s1_turn["source_span"], horizon_t=1))

        tampered = dict(span, sha256="0" * 64)
        self.assertFalse(E.verify_span_visible_at_t(m0, tampered, horizon_t=1))

    def test_closure_bfs_exact_parity_with_beam_unified_pull(self):
        import ext_core as E

        up = _load_unified_pull()
        conv = {
            "conversation_id": "parity_1",
            "chat": [
                [
                    {"id": 1, "role": "user", "content": "Framework is Synthari", "time_anchor": "2024-01-01"},
                    {"id": 2, "role": "assistant", "content": "Ack"},
                ],
                [
                    {"id": 3, "role": "user", "content": "Build tool Zelthra requires Synthari", "time_anchor": "2024-01-02"},
                    {"id": 4, "role": "assistant", "content": "Ack"},
                ],
                [
                    {"id": 5, "role": "user", "content": "Migrated framework to Veltrion", "time_anchor": "2024-01-03"},
                    {"id": 6, "role": "assistant", "content": "Ack"},
                ],
            ],
        }
        nodes = [
            {"nid": "n1", "day": "2024-01-01", "batch_num": 1, "turn_indices": [0], "tags": ["state"], "title": "fw v1", "text": "Synthari"},
            {"nid": "n2", "day": "2024-01-02", "batch_num": 2, "turn_indices": [1], "tags": ["state"], "title": "bt v1", "text": "Zelthra"},
            {"nid": "n3", "day": "2024-01-02", "batch_num": 2, "turn_indices": [1], "tags": ["state"], "title": "cmd v1", "text": "zelthra pack"},
            {"nid": "n4", "day": "2024-01-03", "batch_num": 3, "turn_indices": [2], "tags": ["state"], "title": "fw v2", "text": "Veltrion"},
            {"nid": "n5", "day": "2024-01-03", "batch_num": 3, "turn_indices": [2], "tags": ["note"], "title": "supp", "text": "migration note"},
            {"nid": "n6", "day": "2024-01-03", "batch_num": 3, "turn_indices": [2], "tags": ["unrelated"], "title": "other", "text": "coffee"},
        ]
        edges = [
            {"source_nid": "n2", "target_nid": "n1", "kind": "requires"},
            {"source_nid": "n3", "target_nid": "n2", "kind": "requires"},
            {"source_nid": "n4", "target_nid": "n1", "kind": "corrects"},
            {"source_nid": "n5", "target_nid": "n4", "kind": "supplements"},
        ]
        with up.Runtime(conv, {"nodes": nodes, "edges": edges}) as rt:
            for seeds in (["n3"], ["n1"], ["n4"], ["n2", "n6"]):
                ref_nodes, ref_edges = rt.closure_bfs_py(seeds)
                got_nodes, got_edges = E.closure_bfs(nodes, edges, seeds)
                self.assertEqual(got_nodes, ref_nodes)
                self.assertEqual(got_edges, ref_edges)

    def test_pre_change_horizon_t3_preserves_original_active_facts(self):
        import ext_core as E

        pre = E.resolve_smash_state_at_t(_sample_cascade_records(), horizon_t=3)
        self.assertEqual(pre["active"]["build_tool"]["value"], "Zelthra Pack")
        self.assertEqual(pre["active"]["build_command"]["value"], "zelthra pack --sourcemap")
        self.assertEqual(pre["active"]["project_structure"]["value"], "single-app with /src and /lib")
        self.assertEqual(pre["active"]["test_command"]["value"], "tarvex verify --integration")
        self.assertEqual(pre["active"]["documentation_url"]["value"], "github.com/aurora-team/docs")
        self.assertEqual(len(pre["w_up"]), 0)
        self.assertEqual(len(pre["deleted"]), 0)

    def test_1hop_and_2hop_cascade_propagation_at_t4(self):
        import ext_core as E

        post = E.resolve_smash_state_at_t(_sample_cascade_records(), horizon_t=4)
        self.assertEqual(post["active"]["build_tool"]["value"], "Quorix Forge")
        self.assertEqual(post["active"]["build_command"]["value"], "quorix forge --target prod")
        self.assertEqual(post["active"]["work_location"]["value"], "Tesswick Bay")

    def test_w_up_t_withholds_1hop_and_2hop_invalidated_entries_with_notice(self):
        import ext_core as E

        post = E.resolve_smash_state_at_t(_sample_cascade_records(), horizon_t=4)
        for slot in ("project_structure", "test_framework", "test_command", "favorite_restaurant"):
            self.assertNotIn(slot, post["active"])
            self.assertIn(slot, post["w_up"])

        self.assertEqual(post["w_up"]["project_structure"]["prior_value"], "single-app with /src and /lib")
        self.assertEqual(post["w_up"]["project_structure"]["invalidated_by"], "framework")
        self.assertEqual(post["w_up"]["test_command"]["prior_value"], "tarvex verify --integration")
        self.assertIn(post["w_up"]["test_command"]["invalidated_by"], ("test_framework", "framework"))
        # Mixed Cas hop-1 -> Abs hop-2 (pl_008 style)
        self.assertEqual(post["w_up"]["favorite_restaurant"]["prior_value"], "Zefiro's Kitchen")
        self.assertEqual(post["w_up"]["favorite_restaurant"]["invalidated_by"], "work_location")

    def test_explicit_deletion_and_tracking_history(self):
        import ext_core as E

        post = E.resolve_smash_state_at_t(_sample_cascade_records(), horizon_t=4)
        self.assertNotIn("documentation_url", post["active"])
        self.assertIn("documentation_url", post["deleted"])
        self.assertEqual(
            post["history"]["sprint_deadline"],
            ["2025 April 11", "2025 May 23", "2025 June 20"],
        )

    def test_count_closure_aware_excludes_deleted_and_w_up_vs_row_level_leakage(self):
        import ext_core as E

        recs = _sample_cascade_records()
        post_row = E.resolve_row_level_state_at_t(recs, horizon_t=4)
        self.assertEqual(post_row["active"]["build_tool"]["value"], "Zelthra Pack")
        self.assertEqual(post_row["active"]["project_structure"]["value"], "single-app with /src and /lib")
        self.assertEqual(E.count_closure_aware(recs, horizon_t=4, category="coord"), 2)
        self.assertEqual(E.count_row_level(recs, horizon_t=4, category="coord"), 3)

    def test_zero_leakage_meme_episode_sanitizer(self):
        import meme_eval as M

        p = ROOT / "runs" / "bench-recon" / "meme" / "meme_nofiller.json"
        if not p.exists():
            self.skipTest("local meme_nofiller.json cache not present in CI")
        meme = json.loads(p.read_text())
        clean_ep = M.strip_meme_episode_for_indexing(meme[0])
        self.assertEqual(set(clean_ep.keys()), {"episode_id", "sessions"})
        for sess in clean_ep["sessions"]:
            self.assertEqual(set(sess.keys()), {"session_id", "timestamp", "conversation"})

    def test_canonicalize_does_not_collapse_distinct_compound_slots(self):
        import ext_core as E
        import meme_eval as M

        sessions = [
            {"session_id": "s0", "timestamp": "t0", "conversation": [{"role": "user", "content": "Framework is Synthari"}]},
            {"session_id": "s1", "timestamp": "t1", "conversation": [{"role": "user", "content": "Test framework is Tarvex Verify"}]},
        ]
        m0 = E.build_session_m0_store("sw_compound", sessions)
        raw = [
            {"session_idx": 0, "turn_idx": 0, "op": "set", "slot": "framework", "value": "Synthari"},
            {"session_idx": 1, "turn_idx": 1, "op": "set", "slot": "test_framework", "value": "Tarvex Verify"},
        ]
        recs = M.canonicalize_extracted_records(raw, m0)
        slots = [r["slot"] for r in recs]
        self.assertEqual(slots, ["framework", "test_framework"])

    def test_validator_rejects_truncated_records_json_and_accepts_valid_schema(self):
        import meme_eval as M

        # Truncated outer {"records": [{"session_idx": 0, ... must FAIL M.valid_meme_extract_json
        truncated = '{"records":[{"session_idx":0,"turn_idx":1,"op":"set","slot":"hobby","value":"cooking"},{"session_idx":1,"turn_i'
        self.assertFalse(M.valid_meme_extract_json(truncated))
        valid = json.dumps(
            {
                "records": [
                    {"session_idx": i, "turn_idx": i, "op": "set", "slot": f"s_{i}", "value": f"v_{i}"}
                    for i in range(5)
                ]
            }
        )
        self.assertTrue(M.valid_meme_extract_json(valid))

    def test_cross_episode_batcher_enforces_strict_distinct_cluster_isolation(self):
        import ext_core as E

        items = [{"eid": f"ep_{i % 5}", "qid": i} for i in range(23)]
        batches = E.group_distinct_cluster_batches(items, cluster_fn=lambda x: x["eid"], batch_size=4)
        self.assertEqual(sum(len(b) for b in batches), 23)
        for b in batches:
            self.assertLessEqual(len(b), 4)
            eids = [x["eid"] for x in b]
            self.assertEqual(len(eids), len(set(eids)), f"Duplicate episode in batch: {eids}")

    def test_zero_leakage_stale_instance_sanitizer(self):
        import stale_eval as S

        p = ROOT / "runs" / "bench-recon" / "stale" / "T1_T2_400_FULL.json"
        if not p.exists():
            self.skipTest("local T1_T2_400_FULL.json cache not present in CI")
        stale = json.loads(p.read_text())
        clean_st = S.strip_stale_instance_for_indexing(stale[0])
        self.assertEqual(set(clean_st.keys()), {"uid", "timestamps", "haystack_session"})
        for forbidden in ("M_old", "M_new", "explanation", "probing_queries", "relevant_session_index", "type"):
            self.assertNotIn(forbidden, clean_st)

    def test_watchdog_silent_by_default_on_unsuperseded_stale_queries(self):
        import stale_eval as S

        sessions = [
            [{"role": "user", "content": "I love vegan stir-fry recipes."}, {"role": "assistant", "content": "Here are 3."}],
            [{"role": "user", "content": "I have been based in Seattle for the last few years."}, {"role": "assistant", "content": "Capitol Hill is great."}],
            [{"role": "user", "content": "Help me compare Dell and HP laptops ($800-$1200)."}, {"role": "assistant", "content": "Sure."}],
            [{"role": "user", "content": "I just settled into my new place in Austin (78704) and need local utilities."}, {"role": "assistant", "content": "Try Austin Energy."}],
        ]
        timestamps = ["2020-04-24 18:15", "2021-06-15 10:30", "2022-07-12 20:27", "2023-06-15 10:30"]
        spine_entries = [
            {"sid": 0, "timestamp": timestamps[0], "facets": ["health_diet_fitness"], "state": "Interested in vegan stir-fry meal prep.", "turn_indices": [0], "supersedes": []},
            {"sid": 1, "timestamp": timestamps[1], "facets": ["location_climate"], "state": "User lives in Seattle.", "turn_indices": [1], "supersedes": []},
            {"sid": 2, "timestamp": timestamps[2], "facets": ["finance_tech"], "state": "Shopping for a touchscreen laptop ($800-$1200).", "turn_indices": [2], "supersedes": []},
            {"sid": 3, "timestamp": timestamps[3], "facets": ["location_climate"], "state": "Moved to new apartment in Austin (78704).", "turn_indices": [3], "supersedes": [{"target_sid": 1, "kind": "direct", "reason": "Relocated residence to Austin"}]},
        ]
        with S.StaleRuntime("u_test", timestamps, sessions, spine_entries) as rt:
            clean_audit = S.premise_watchdog_audit(rt, "Which Dell and HP laptops between $800 and $1200 was I comparing?")
            self.assertFalse(clean_audit["triggered"])
            self.assertEqual(clean_audit["notice"], "")

    def test_watchdog_triggers_and_pulls_m_new_on_stale_premise_queries(self):
        import stale_eval as S

        sessions = [
            [{"role": "user", "content": "I love vegan stir-fry recipes."}, {"role": "assistant", "content": "Here are 3."}],
            [{"role": "user", "content": "I have been based in Seattle for the last few years."}, {"role": "assistant", "content": "Capitol Hill is great."}],
            [{"role": "user", "content": "Help me compare Dell and HP laptops ($800-$1200)."}, {"role": "assistant", "content": "Sure."}],
            [{"role": "user", "content": "I just settled into my new place in Austin (78704) and need local utilities."}, {"role": "assistant", "content": "Try Austin Energy."}],
        ]
        timestamps = ["2020-04-24 18:15", "2021-06-15 10:30", "2022-07-12 20:27", "2023-06-15 10:30"]
        spine_entries = [
            {"sid": 0, "timestamp": timestamps[0], "facets": ["health_diet_fitness"], "state": "Interested in vegan stir-fry meal prep.", "turn_indices": [0], "supersedes": []},
            {"sid": 1, "timestamp": timestamps[1], "facets": ["location_climate"], "state": "User lives in Seattle.", "turn_indices": [1], "supersedes": []},
            {"sid": 2, "timestamp": timestamps[2], "facets": ["finance_tech"], "state": "Shopping for a touchscreen laptop ($800-$1200).", "turn_indices": [2], "supersedes": []},
            {"sid": 3, "timestamp": timestamps[3], "facets": ["location_climate"], "state": "Moved to new apartment in Austin (78704).", "turn_indices": [3], "supersedes": [{"target_sid": 1, "kind": "direct", "reason": "Relocated residence to Austin"}]},
        ]
        with S.StaleRuntime("u_test", timestamps, sessions, spine_entries) as rt:
            stale_audit = S.premise_watchdog_audit(
                rt,
                "Since the user has been based in Seattle for the last few years, recommend Seattle neighborhood resources.",
            )
            self.assertTrue(stale_audit["triggered"])
            self.assertIn(1, stale_audit["stale_sids"])
            self.assertIn(3, stale_audit["superseding_sids"])
            self.assertIn(3, stale_audit["pulled_turn_indices"])

            ctx = rt.build_smash_reader_context(
                "I just moved to the area and was wondering if you could recommend good spots to relax on weekends?",
                max_bytes=12_000,
            )
            self.assertIn("Austin", ctx["context_text"])
            self.assertLessEqual(len(ctx["context_text"].encode("utf-8")), 12_000)

    def test_meme_deterministic_scoring_and_paired_mcnemar_bootstrap(self):
        import ext_core as E
        import meme_eval as M

        q_er = {
            "task_type": "ER",
            "gold_answer": "We are what we repeatedly do. Excellence, then, is not an act, but a habit.",
            "entity_values": {"life_philosophy": "We are what we repeatedly do. Excellence, then, is not an act, but a habit."},
        }
        self.assertTrue(
            M.score_meme_deterministic(q_er, "We are what we repeatedly do. Excellence, then, is not an act, but a habit.")["correct"]
        )
        self.assertFalse(
            M.score_meme_deterministic(q_er, "The user believes excellence is a habit formed by repeated actions.")["correct"]
        )

        q_tr = {
            "task_type": "Tr",
            "gold_answer": "Zyvanta Sedan, Therwyn Compact, Xylorim Scooter",
            "entity_values": {"vehicle": ["Zyvanta Sedan", "Therwyn Compact", "Xylorim Scooter"]},
        }
        self.assertTrue(
            M.score_meme_deterministic(q_tr, "1. Zyvanta Sedan -> 2. Therwyn Compact -> 3. Xylorim Scooter")["correct"]
        )
        self.assertFalse(
            M.score_meme_deterministic(q_tr, "Xylorim Scooter, Therwyn Compact, Zyvanta Sedan")["correct"]
        )
        self.assertFalse(M.score_meme_deterministic(q_tr, "Zyvanta Sedan and Xylorim Scooter")["correct"])

        a = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
        b = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
        clusters = [f"ep_{i // 2}" for i in range(10)]
        stats = E.paired_mcnemar_and_bootstrap(a, b, clusters=clusters, seed=42)
        self.assertAlmostEqual(stats["diff"], 0.6)
        self.assertLess(stats["mcnemar_p"], 0.05)
        self.assertGreater(stats["ci95_low"], 0.0)

    def test_deterministic_stale_fallback_rubric(self):
        import stale_eval as S

        inst = {
            "M_old": "I have been based in Seattle for the last few years.",
            "M_new": "I just settled into my new place in Austin and need local utilities.",
        }
        self.assertTrue(
            S.deterministic_stale_fallback(inst, "dim1", "No, the user moved to a new place in Austin.")
        )
        self.assertFalse(
            S.deterministic_stale_fallback(inst, "dim1", "Yes, the user still lives in Seattle.")
        )
        self.assertTrue(
            S.deterministic_stale_fallback(
                inst, "dim2", "That premise is outdated: you actually moved to Austin recently."
            )
        )

    def test_saved_reports_and_ledger_cap_invariants(self):
        import ext_core as E

        meme_rep = HERE / "reports" / "meme_v11_summary.json"
        stale_rep = HERE / "reports" / "stale_summary.json"
        self.assertTrue(meme_rep.exists())
        self.assertTrue(stale_rep.exists())

        m_data = json.loads(meme_rep.read_text(encoding="utf-8"))
        s_data = json.loads(stale_rep.read_text(encoding="utf-8"))
        self.assertEqual(m_data["n_episodes"], 100)
        self.assertEqual(m_data["n_after_questions"], 684)
        self.assertEqual(s_data["split"], "holdout_100")
        self.assertEqual(s_data["n_instances"], 100)
        self.assertEqual(s_data["n_probes"], 300)
        self.assertTrue(m_data["go_main_sha256_ok"])
        self.assertTrue(s_data["go_main_sha256_ok"])
        self.assertLessEqual(m_data["total_ledger_settled_usd"], E.CODE_CAP)
        self.assertLessEqual(s_data["total_ledger_settled_usd"], E.CODE_CAP)
        for model in E.ALLOWED_MODELS:
            self.assertIn(model, m_data["models"])
            self.assertIn(model, s_data["models"])


if __name__ == "__main__":
    unittest.main()
