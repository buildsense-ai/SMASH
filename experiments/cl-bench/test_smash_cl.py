"""Offline unit tests ($0 API cost) for Session-Hypergraph SMASH-CL."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import clbench_leakfree  # noqa: E402
import smash_cl  # noqa: E402
import smash_cl_guard as guard  # noqa: E402


class TestZeroDomainLeakage(unittest.TestCase):
    """Ensure smash_cl.py and SmashCLSystem contain zero task names or domain hints."""

    FORBIDDEN = (
        "blind_spectrum_monitoring",
        "codebase_adaptation",
        "cohort_studies",
        "database_exploration",
        "exploitable_poker",
        "sales_prediction",
        "poker",
        "transmitter",
        "spectrum",
        "cohort",
        "survival",
        "tablib",
        "tenacity",
        "furniture",
        "opponent",
        "sqlite_master",
        "pytest",
    )

    def test_no_domain_strings_in_engine_and_system(self):
        repo_root = EXP_DIR.parents[1]
        upstream_sys = repo_root / "runs/cl-bench-hypergraph/upstream/src/systems/smash_cl/system.py"
        targets = [EXP_DIR / "smash_cl.py"]
        if upstream_sys.exists():
            targets.append(upstream_sys)
        for path in targets:
            txt = path.read_text(encoding="utf-8").lower()
            for term in self.FORBIDDEN:
                m = re.search(rf"\b{re.escape(term)}\b", txt)
                self.assertIsNone(
                    m, f"Domain term {term!r} found in {path.name}: violates zero-domain-prompt rule"
                )


class TestGuardAndCost(unittest.TestCase):
    def test_allowlist_and_cost(self):
        self.assertEqual(guard.assert_model_allowed("openai/catsco/deepseek-flash"), "catsco/deepseek-flash")
        with self.assertRaises(AssertionError):
            guard.assert_model_allowed("openai/gpt-5")
        with self.assertRaises(AssertionError):
            guard.assert_model_allowed("claude-sonnet-4.6")

        usage = {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 500_000,
            "prompt_tokens_details": {"cached_tokens": 500_000},
        }
        # uncached = 500k * 0.15/1M = 0.075; cached = 500k * 0.003/1M = 0.0015; out = 500k * 0.60/1M = 0.30
        cost = guard.estimate_cost_usd("openai/catsco/deepseek-flash", usage)
        self.assertAlmostEqual(cost, 0.3765, places=6)

    def test_slot_starvation_not_oserror(self):
        self.assertFalse(issubclass(guard.SlotStarvationError, OSError))
        with tempfile.TemporaryDirectory() as td:
            old_lock = guard._LOCK_DIR
            try:
                guard._LOCK_DIR = Path(td)
                s1 = guard.InflightSlot(n_slots=1, timeout_s=0.3).acquire()
                try:
                    with self.assertRaises(guard.SlotStarvationError):
                        guard.InflightSlot(n_slots=1, timeout_s=0.15).acquire()
                finally:
                    s1.release()
            finally:
                guard._LOCK_DIR = old_lock

    def test_guarded_completion_retries_empty_content(self):
        with tempfile.TemporaryDirectory() as td:
            old_lock, old_ledger = guard._LOCK_DIR, guard.LEDGER_PATH
            try:
                guard._LOCK_DIR = Path(td)
                guard.LEDGER_PATH = Path(td) / "ledger.jsonl"
                calls = []

                def fake_completion(**kw):
                    calls.append(dict(kw))
                    if len(calls) <= 2:
                        return {
                            "choices": [{"message": {"content": None, "tool_calls": None}}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 500},
                        }
                    return {
                        "choices": [{"message": {"content": '{"ok": true}'}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    }

                resp = guard.guarded_completion(
                    fake_completion, max_retries=4, model="openai/catsco/deepseek-flash", messages=[]
                )
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[1]["temperature"], 0.2)
                self.assertGreaterEqual(calls[1]["max_tokens"], 24576)
                self.assertEqual(resp["choices"][0]["message"]["content"], '{"ok": true}')
            finally:
                guard._LOCK_DIR, guard.LEDGER_PATH = old_lock, old_ledger


class TestM0AndExecutionEdges(unittest.TestCase):
    def test_lossless_store_exec_edges_and_fts5_retrieval(self):
        with tempfile.TemporaryDirectory() as td:
            store = smash_cl.EpisodeStore(Path(td) / "ep.db")
            try:
                # Episode 1: contains an early clean observation + error + redundant retry + terminal outcome
                ep1 = store.open_episode("inst-1", 0)
                store.append_turn(ep1, 0, "query", "Find alpha_cfg_99 parameter value.")
                store.append_turn(ep1, 0, "action", '{"cmd": "read alpha_cfg_99"}')
                store.append_turn(ep1, 0, "feedback", "alpha_cfg_99 = 42.5 (verified)", {"instance_complete": False})
                sc0 = store.record_exec_edge(ep1, 0, "alpha_cfg_99 = 42.5 (verified)", False)
                self.assertEqual(sc0, "clean_observation")

                store.append_turn(ep1, 1, "query", "Continue")
                store.append_turn(ep1, 1, "action", '{"cmd": "bad_op"}')
                store.append_turn(ep1, 1, "feedback", "ERROR: invalid syntax at line 1", {"instance_complete": False})
                sc1 = store.record_exec_edge(ep1, 1, "ERROR: invalid syntax at line 1", False)
                self.assertEqual(sc1, "error_or_failure")

                # Duplicate retry of the exact same failed action
                store.append_turn(ep1, 2, "query", "Continue")
                store.append_turn(ep1, 2, "action", '{"cmd": "bad_op"}')
                store.append_turn(ep1, 2, "feedback", "ERROR: invalid syntax at line 1", {"instance_complete": False})
                sc2 = store.record_exec_edge(ep1, 2, "ERROR: invalid syntax at line 1", False)
                self.assertEqual(sc2, "redundant_retry")

                store.append_turn(ep1, 3, "query", "Submit")
                store.append_turn(ep1, 3, "action", '{"answer": "42.5"}')
                store.append_turn(ep1, 3, "feedback", "Correct! score=1.0", {"instance_complete": True})
                sc3 = store.record_exec_edge(ep1, 3, "Correct! score=1.0", True)
                self.assertEqual(sc3, "terminal_outcome")
                store.close_episode(ep1, {"summary": "Correct! score=1.0"})

                # Add 10 unrelated closed episodes so ep1 falls outside k_recent=3
                for idx in range(1, 11):
                    ep = store.open_episode(f"inst-{idx+1}", idx)
                    store.append_turn(ep, 0, "query", f"Unrelated item {idx}")
                    store.append_turn(ep, 0, "action", "{}")
                    store.append_turn(ep, 0, "feedback", "Done", {"instance_complete": True})
                    store.record_exec_edge(ep, 0, "Done", True)
                    store.close_episode(ep, {"summary": "done"})

                self.assertTrue(store.verify_integrity())
                stats = store.query_episode_stats()
                self.assertEqual(stats["episodes_closed"], 11)
                self.assertEqual(stats["exec_edge_counts"].get("redundant_retry"), 1)

                # FTS5 retrieval must rescue ep1 despite k_recent=3, and compress redundant_retry
                block, meta = store.select_m0_evidence(
                    "Need parameter alpha_cfg_99 again", k_fts=2, k_recent=3, max_chars=20000
                )
                self.assertIn(ep1, meta["fts_episodes"])
                self.assertIn("alpha_cfg_99 = 42.5", block)
                self.assertIn("redundant failed retry", block)
            finally:
                store.close()


class TestHypergraphAndClosure(unittest.TestCase):
    def test_corrects_requires_supplements_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            store = smash_cl.EpisodeStore(Path(td) / "hg.db")
            try:
                ep1 = store.open_episode("i1", 0)
                store.append_turn(ep1, 0, "query", "Check module mod_x_1")
                store.append_turn(ep1, 0, "action", "run A")
                store.append_turn(ep1, 0, "feedback", "mod_x_1 uses threshold 10; prereq env_flag=1", {"instance_complete": True})
                store.close_episode(ep1, {"summary": "ok"})

                g = smash_cl.SessionHypergraph()
                res1 = smash_cl.apply_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "prereq_flag",
                                "kind": "invariant",
                                "status": "VERIFIED",
                                "proposition": "Set env_flag=1 before running mod_x_1",
                                "regime": "mod_x_1",
                                "quote": "prereq env_flag=1",
                                "turn_indices": [0],
                            },
                            {
                                "slot_key": "thresh_rule",
                                "kind": "strategy",
                                "status": "VERIFIED",
                                "proposition": "mod_x_1 threshold is 10",
                                "regime": "mod_x_1",
                                "quote": "threshold 10",
                                "turn_indices": [0],
                            },
                        ],
                        "edges": [
                            {
                                "kind": "requires",
                                "sources": ["@2"],
                                "target": "@1",
                                "rationale": "mod_x_1 requires env_flag=1",
                            }
                        ],
                    },
                    episode_id=ep1,
                    store=store,
                )
                self.assertEqual(res1["nodes_added"], 2)
                self.assertEqual(res1["edges_added"], 1)
                self.assertEqual(res1["quotes_verified"], 2)

                c1 = g.compute_closure()
                self.assertEqual(sorted(c1["active_ids"]), ["D1", "D2"])
                self.assertEqual(c1["req_closure"].get("D2"), ["D1"])

                # Episode 2 falsifies D2 (threshold 10 -> threshold 25) and supplements D1
                ep2 = store.open_episode("i2", 1)
                store.append_turn(ep2, 0, "query", "Check module mod_x_1")
                store.append_turn(ep2, 0, "action", "run B")
                store.append_turn(ep2, 0, "feedback", "threshold 10 failed; updated threshold is 25", {"instance_complete": True})
                store.close_episode(ep2, {"summary": "corrected"})

                res2 = smash_cl.apply_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "thresh_rule",
                                "kind": "strategy",
                                "status": "VERIFIED",
                                "proposition": "mod_x_1 threshold is 25",
                                "regime": "mod_x_1",
                                "quote": "updated threshold is 25",
                                "turn_indices": [0],
                            },
                            {
                                "slot_key": "flag_detail",
                                "kind": "observation",
                                "status": "VERIFIED",
                                "proposition": "env_flag=1 also enables verbose trace",
                                "regime": "mod_x_1",
                                "quote": "",
                                "turn_indices": [0],
                            },
                        ],
                        "edges": [
                            {
                                "kind": "corrects",
                                "sources": ["@1"],
                                "target": "D2",
                                "rationale": "threshold 10 failed in ep2",
                            },
                            {
                                "kind": "supplements",
                                "sources": ["@2"],
                                "target": "D1",
                                "rationale": "extra behavior of env_flag=1",
                            },
                        ],
                    },
                    episode_id=ep2,
                    store=store,
                )
                self.assertEqual(res2["edges_added"], 2)

                c2 = g.compute_closure()
                self.assertIn("D2", c2["falsified_ids"])
                self.assertNotIn("D2", c2["active_ids"])
                self.assertIn("D3", c2["active_ids"])
                self.assertIn("D4", c2["supp_closure"].get("D1", []))
                self.assertNotEqual(c1["visible_t_digest"], c2["visible_t_digest"])

                # Now suppose D1 itself is falsified, and another rule D5 requires D1:
                # Fail-closed closure MUST NOT resurrect D1!
                d5 = g.add_node(
                    slot_key="downstream_rule",
                    kind="strategy",
                    status="VERIFIED",
                    proposition="Use trace from env_flag=1",
                    source_ep=ep2,
                )
                d6 = g.add_node(
                    slot_key="flag_bad",
                    kind="pitfall",
                    status="VERIFIED",
                    proposition="env_flag=1 is deprecated",
                    source_ep=ep2,
                )
                g.add_edge("requires", [d5], "D1", episode_id=ep2)
                g.add_edge("corrects", [d6], "D1", episode_id=ep2)
                c3 = g.compute_closure()
                self.assertIn("D1", c3["falsified_ids"])
                self.assertNotIn("D1", c3["active_ids"])
                self.assertIn("D1", c3["broken_prereqs"].get(d5, []))

                block, _ = smash_cl.render_hypergraph_block(g, c3, "mod_x_1", now_episode=2)
                self.assertIn("FALSIFIED HYPOTHESES", block)
                self.assertIn("DO NOT REPEAT", block)
                self.assertIn("Visible_T sha256:", block)

                # Watchdog hint fires on generic error matching D2/D3
                hint = smash_cl.lookup_watchdog_hint(
                    store=store,
                    graph=g,
                    feedback_content="ERROR: mod_x_1 thresh_rule failed with threshold 10",
                    last_action="thresh_rule=10",
                    exclude_episode=None,
                )
                self.assertIn("[M0/D WATCHDOG]", hint)
                self.assertEqual(
                    smash_cl.lookup_watchdog_hint(
                        store=store, graph=g, feedback_content="OK 200", last_action="x", exclude_episode=None
                    ),
                    "",
                )
            finally:
                store.close()


class TestLeakFreeStrip(unittest.TestCase):
    def test_strip_and_verify_removes_future_commits_and_tags(self):
        with tempfile.TemporaryDirectory() as td:
            env = clbench_leakfree.sanitized_git_env()

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=td, env=env, text=True).strip()

            git("init")
            Path(td, "a.txt").write_text("base\n")
            git("add", "a.txt")
            git("commit", "-m", "base commit")
            base_sha = git("rev-parse", "HEAD")

            Path(td, "a.txt").write_text("future fix\n")
            git("add", "a.txt")
            git("commit", "-m", "future secret fix")
            future_sha = git("rev-parse", "HEAD")
            git("tag", "v-future")

            git("checkout", base_sha)
            out = clbench_leakfree.strip_and_verify(clbench_leakfree.local_exec(td))
            self.assertIn("refs=0", out)
            self.assertIn("extra=0", out)
            self.assertIn("orphan_commits=0", out)

            # Confirm future_sha is genuinely unreachable/pruned from ODB
            rc = subprocess.run(
                ["git", "cat-file", "-e", future_sha], cwd=td, env=env
            ).returncode
            self.assertNotEqual(rc, 0)


class TestCommittedReportsRecompute(unittest.TestCase):
    def test_per_item_grades_recomputes_summary_and_is_sanitized(self):
        import json

        reports = EXP_DIR / "reports"
        sum_p = reports / "cl_bench_summary.json"
        pi_p = reports / "per_item_grades.json"
        if not (sum_p.exists() and pi_p.exists()):
            self.skipTest("committed reports not generated yet")

        for p in (sum_p, pi_p):
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", raw)
            self.assertNotIn("sk-", raw)

        sum_d = json.loads(sum_p.read_text(encoding="utf-8"))
        pi_d = json.loads(pi_p.read_text(encoding="utf-8"))
        self.assertEqual(pi_d["schema_version"], "smash.per_item_grades.v1")

        sm_row = next(r for r in sum_d["systems"] if r["system"] == "smash_cl")
        icl_row = next(r for r in sum_d["systems"] if r["system"] == "icl")

        nrs_sm, ngs_sm, nrs_icl, ngs_icl = [], [], [], []
        for t, sp in pi_d["splits"].items():
            items = sp["items"]
            self.assertEqual(len(items), sp["n_items"])
            ref = sp["r_max"] * sp["n_items"]
            g54 = sp["g54_stateless_baseline_total"]
            sm_tot = sum(it["grades"]["smash_cl"]["reward"] for it in items)
            sm_base = sum(it["grades"]["stateless"]["smash_baseline"] for it in items)
            icl_tot = sum(it["grades"]["icl"]["reward"] for it in items)
            icl_base = sum(it["grades"]["stateless"]["icl_baseline"] for it in items)
            self.assertAlmostEqual(sm_tot, sm_row["per_task"][t]["mean_total_reward"], places=3)
            self.assertAlmostEqual(icl_tot, icl_row["per_task"][t]["mean_total_reward"], places=3)
            nrs_sm.append((sm_tot - g54) / (ref - g54))
            ngs_sm.append((sm_tot - sm_base) / (ref - sm_base))
            nrs_icl.append((icl_tot - g54) / (ref - g54))
            ngs_icl.append((icl_tot - icl_base) / (ref - icl_base))

        self.assertAlmostEqual(sum(nrs_sm) / 6.0, sm_row["normalized_reward_mean"], places=4)
        self.assertAlmostEqual(sum(ngs_sm) / 6.0, sm_row["normalized_gain_mean"], places=4)
        self.assertAlmostEqual(sum(nrs_icl) / 6.0, icl_row["normalized_reward_mean"], places=4)
        self.assertAlmostEqual(sum(ngs_icl) / 6.0, icl_row["normalized_gain_mean"], places=4)


if __name__ == "__main__":
    unittest.main()
