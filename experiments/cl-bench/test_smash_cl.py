"""Offline unit tests for SMASH-CL ($0, no LLM calls).

Run: python3 test_smash_cl.py  (or pytest)
"""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import smash_cl
from smash_cl import (
    EpisodeStore,
    HypothesisGraph,
    apply_reflector_output,
    extract_json_object,
    render_memory_block,
)
import smash_cl_guard as guard


class TestGuard(unittest.TestCase):
    def test_allowlist_accepts_canonical(self):
        self.assertEqual(guard.assert_model_allowed("catsco/deepseek-flash"), "catsco/deepseek-flash")
        self.assertEqual(guard.assert_model_allowed("zai/glm-5.4"), "zai/glm-5.4")

    def test_allowlist_strips_routing_prefix(self):
        self.assertEqual(guard.assert_model_allowed("openai/catsco/deepseek-flash"), "catsco/deepseek-flash")
        self.assertEqual(guard.assert_model_allowed("openai/zai/glm-5.4"), "zai/glm-5.4")

    def test_allowlist_rejects_everything_else(self):
        for bad in ["gpt-5.4", "claude-sonnet-4-6", "openai/gpt-5", "gemini-3-flash", "", "catsco/deepseek-flashx"]:
            with self.assertRaises(AssertionError, msg=bad):
                guard.assert_model_allowed(bad)

    def test_cost_estimation(self):
        usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
        cost = guard.estimate_cost_usd("catsco/deepseek-flash", usage)
        self.assertAlmostEqual(cost, 0.15 + 0.60, places=6)
        cost = guard.estimate_cost_usd("zai/glm-5.4", usage)
        self.assertAlmostEqual(cost, 1.40 + 4.40, places=6)

    def test_inflight_slots_cap(self):
        with tempfile.TemporaryDirectory() as td:
            guard._LOCK_DIR = Path(td)
            slots = [guard.InflightSlot().acquire() for _ in range(guard.MAX_INFLIGHT)]
            # all MAX_INFLIGHT slots acquired: next nonblocking sweep must find none free
            import fcntl

            path = Path(td) / "slot0.lock"
            fh = open(path, "w")
            with self.assertRaises(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.close()
            for s in slots:
                s.release()
            # after release a slot can be reacquired
            s = guard.InflightSlot().acquire()
            s.release()


class TestInflightConcurrency(unittest.TestCase):
    """R4: FIFO slot admission, cap under thread/process contention, typed starvation, preflight."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._saved = (guard._LOCK_DIR, guard.LEDGER_PATH, guard.SLOT_TIMEOUT_S, guard.SLOT_POOL)
        guard._LOCK_DIR = Path(self._td.name) / "slots"
        guard.LEDGER_PATH = Path(self._td.name) / "ledger.jsonl"
        guard.SLOT_POOL = ""

    def tearDown(self):
        guard._LOCK_DIR, guard.LEDGER_PATH, guard.SLOT_TIMEOUT_S, guard.SLOT_POOL = self._saved
        self._td.cleanup()

    def _waiters(self):
        d = guard._LOCK_DIR / "waiters"
        return sorted(os.listdir(d)) if d.exists() else []

    def test_cap_holds_under_thread_contention(self):
        import threading
        import time

        n_slots, n_threads = 3, 24
        lock, state = threading.Lock(), {"cur": 0, "max": 0, "done": 0}

        def work():
            with guard.InflightSlot(n_slots=n_slots, timeout_s=30):
                with lock:
                    state["cur"] += 1
                    state["max"] = max(state["max"], state["cur"])
                time.sleep(0.02)
                with lock:
                    state["cur"] -= 1
                    state["done"] += 1

        ts = [threading.Thread(target=work) for _ in range(n_threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(state["done"], n_threads)
        self.assertEqual(state["max"], n_slots)
        self.assertEqual(self._waiters(), [])  # every ticket cleaned up

    def test_fifo_admission_order(self):
        import threading
        import time

        holder = guard.InflightSlot(n_slots=1, timeout_s=5).acquire()
        order, ts = [], []
        for i in range(6):
            def work(i=i):
                with guard.InflightSlot(n_slots=1, timeout_s=30):
                    order.append(i)
                    time.sleep(0.01)
            t = threading.Thread(target=work)
            t.start()
            ts.append(t)
            # wait until this waiter's ticket is visible so tickets are strictly ordered
            deadline = time.time() + 5
            while len([w for w in self._waiters() if w.endswith(".w")]) < i + 1 and time.time() < deadline:
                time.sleep(0.005)
        holder.release()
        for t in ts:
            t.join(30)
        self.assertEqual(order, list(range(6)))

    def test_younger_waiter_cannot_jump_queue(self):
        import fcntl

        waiters = guard._LOCK_DIR / "waiters"
        waiters.mkdir(parents=True)
        old = open(waiters / f"{1:020d}-0000001-1.w", "w")  # a live older waiter (holds its ticket)
        fcntl.flock(old.fileno(), fcntl.LOCK_EX)
        try:
            # the only slot is FREE, but the older live ticket is ahead: no admission
            with self.assertRaises(guard.SlotStarvationError):
                guard.InflightSlot(n_slots=1, timeout_s=0.3).acquire()
            # with 2 slots the young waiter is within the first n_slots tickets and is admitted
            guard.InflightSlot(n_slots=2, timeout_s=2).acquire().release()
        finally:
            (waiters / f"{1:020d}-0000001-1.w").unlink()
            old.close()
        guard.InflightSlot(n_slots=1, timeout_s=2).acquire().release()

    def test_dead_ticket_is_pruned(self):
        waiters = guard._LOCK_DIR / "waiters"
        waiters.mkdir(parents=True)
        (waiters / f"{0:020d}-0000001-1.w").write_text("")  # unlocked = owner crashed
        s = guard.InflightSlot(n_slots=1, timeout_s=2).acquire()
        s.release()
        self.assertEqual(self._waiters(), [])

    def test_cap_holds_across_processes(self):
        import subprocess

        out = Path(self._td.name) / "windows"
        out.mkdir()
        code = (
            "import sys, time; from pathlib import Path\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "import smash_cl_guard as g\n"
            f"g._LOCK_DIR = Path({str(guard._LOCK_DIR)!r})\n"
            "s = g.InflightSlot(n_slots=2, timeout_s=60).acquire(); t0 = time.time(); time.sleep(0.3)\n"
            f"Path({str(out)!r}, sys.argv[1]).write_text(f'{{t0}} {{time.time()}}'); s.release()\n"
        )
        procs = [subprocess.Popen([sys.executable, "-c", code, str(i)]) for i in range(5)]
        for p in procs:
            self.assertEqual(p.wait(60), 0)
        wins = [tuple(map(float, f.read_text().split())) for f in out.iterdir()]
        self.assertEqual(len(wins), 5)
        events = sorted([(a, 1) for a, _ in wins] + [(b, -1) for _, b in wins], key=lambda e: (e[0], e[1]))
        cur = peak = 0
        for _, d in events:
            cur += d
            peak = max(peak, cur)
        self.assertLessEqual(peak, 2)
        self.assertEqual(self._waiters(), [])

    def test_starvation_is_typed_not_transient(self):
        holder = guard.InflightSlot(n_slots=1, timeout_s=5).acquire()
        with self.assertRaises(guard.SlotStarvationError) as cm:
            guard.InflightSlot(n_slots=1, timeout_s=0.2).acquire()
        holder.release()
        # upstream structured_output retries OSError as transient; the old TimeoutError was one
        self.assertNotIsInstance(cm.exception, OSError)
        self.assertIn("timed out", str(cm.exception))
        self.assertEqual(self._waiters(), [])

    def test_guarded_completion_logs_wait_and_starvation(self):
        calls = []
        resp = {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        out = guard.guarded_completion(lambda **kw: calls.append(kw) or resp, model="catsco/deepseek-flash", messages=[])
        self.assertIs(out, resp)
        recs = [json.loads(l) for l in guard.LEDGER_PATH.read_text().splitlines()]
        self.assertEqual(recs[-1]["event"], "call_ok")
        self.assertIn("slot_wait_s", recs[-1])
        held = [guard.InflightSlot(timeout_s=5).acquire() for _ in range(guard.MAX_INFLIGHT)]
        guard.SLOT_TIMEOUT_S = 0.2
        try:
            with self.assertRaises(guard.SlotStarvationError):
                guard.guarded_completion(lambda **kw: self.fail("must not call provider"), model="catsco/deepseek-flash", messages=[])
        finally:
            for h in held:
                h.release()
        recs = [json.loads(l) for l in guard.LEDGER_PATH.read_text().splitlines()]
        self.assertEqual(recs[-1]["event"], "slot_timeout")
        self.assertEqual(len(calls), 1)

    def test_per_arm_pool_is_isolated(self):
        guard.SLOT_POOL = "armA"
        a = guard.InflightSlot(n_slots=1, timeout_s=1).acquire()
        guard.SLOT_POOL = "armB"
        b = guard.InflightSlot(n_slots=1, timeout_s=0.5).acquire()  # would starve on a shared pool
        a.release()
        b.release()

    def test_fleet_preflight(self):
        # the 2026-12-05 launch: 4 arms x run-all -j 6 x 12 workers = 288 workers on 4 slots
        plan = guard.parse_launch_concurrency(["run-all", "--system", "smash_cl", "-j", "6", "--per-task-parallelism", "12"])
        self.assertEqual(plan, (6, 12))
        with self.assertRaises(guard.FleetOversubscribedError):
            guard.check_fleet_capacity(*plan, concurrent_arms=4, max_inflight=4, factor=2)
        self.assertEqual(guard.check_fleet_capacity(1, 8, 1, max_inflight=4, factor=2), 8)
        self.assertEqual(guard.parse_launch_concurrency(["run", "poker", "--max-workers=6"]), (1, 6))
        self.assertEqual(guard.parse_launch_concurrency(["run-all"]), (4, 12))
        self.assertIsNone(guard.parse_launch_concurrency(["run-all", "--dry-run"]))
        self.assertIsNone(guard.parse_launch_concurrency(["summary"]))


class TestSpendCapAndShim(unittest.TestCase):
    """R5a: hard spend cap, fail-loud worker shim, post-run ledger coverage."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self._saved = (guard._LOCK_DIR, guard.LEDGER_PATH, guard.SLOT_POOL, os.environ.get("SMASH_CL_SPEND_CAP_TOTAL_USD"))
        guard._LOCK_DIR = self.tmp / "slots"
        guard.LEDGER_PATH = self.tmp / "ledger.jsonl"
        guard.SLOT_POOL = ""
        os.environ.pop("SMASH_CL_SPEND_CAP_TOTAL_USD", None)

    def tearDown(self):
        guard._LOCK_DIR, guard.LEDGER_PATH, guard.SLOT_POOL, cap = self._saved
        if cap is None:
            os.environ.pop("SMASH_CL_SPEND_CAP_TOTAL_USD", None)
        else:
            os.environ["SMASH_CL_SPEND_CAP_TOTAL_USD"] = cap
        self._td.cleanup()

    def _append(self, *recs, raw: str = ""):
        with open(guard.LEDGER_PATH, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
            f.write(raw)

    def _events(self):
        return [json.loads(l)["event"] for l in guard.LEDGER_PATH.read_text().splitlines()]

    def test_ledger_total_is_incremental_and_whole_line(self):
        self.assertEqual(guard.ledger_total_usd(), 0.0)
        self._append({"event": "call_ok", "cost_usd": 0.5}, {"event": "call_error", "cost_usd": 9.0},
                     {"event": "call_ok", "cost_usd": None})
        self.assertAlmostEqual(guard.ledger_total_usd(), 0.5)
        self._append({"event": "call_ok", "cost_usd": 0.25}, raw='{"event": "call_ok", "cost_usd": 7')  # torn tail
        self.assertAlmostEqual(guard.ledger_total_usd(), 0.75)
        self._append(raw='.0}\n')  # tail completed by the writer
        self.assertAlmostEqual(guard.ledger_total_usd(), 7.75)
        self.assertEqual(guard._ledger_scan[str(guard.LEDGER_PATH)][2], 1)  # one call_ok with unknown cost
        guard.LEDGER_PATH.write_text(json.dumps({"event": "call_ok", "cost_usd": 0.1}) + "\n")  # replaced
        self.assertAlmostEqual(guard.ledger_total_usd(), 0.1)

    def test_cap_env_parsing_fails_closed(self):
        self.assertIsNone(guard.spend_cap_usd())
        os.environ["SMASH_CL_SPEND_CAP_TOTAL_USD"] = "7.31"
        self.assertEqual(guard.spend_cap_usd(), 7.31)
        for bad in ("abc", "-1", "nan"):
            os.environ["SMASH_CL_SPEND_CAP_TOTAL_USD"] = bad
            with self.assertRaises(ValueError, msg=bad):
                guard.spend_cap_usd()

    def test_cap_refuses_before_the_provider_and_frees_the_slot(self):
        calls = []
        resp = {"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}  # $0.15 on deepseek-flash
        fake = lambda **kw: calls.append(kw) or resp  # noqa: E731
        os.environ["SMASH_CL_SPEND_CAP_TOTAL_USD"] = "0.2"
        guard.guarded_completion(fake, model="catsco/deepseek-flash", messages=[])
        guard.guarded_completion(fake, model="catsco/deepseek-flash", messages=[])  # 0.15 < 0.2: allowed
        with self.assertRaises(guard.SpendCapError) as cm:
            guard.guarded_completion(fake, model="catsco/deepseek-flash", messages=[])  # 0.30 >= 0.2
        self.assertIsInstance(cm.exception, RuntimeError)
        self.assertNotIsInstance(cm.exception, OSError)  # never classified as retryable
        self.assertEqual(len(calls), 2)
        self.assertEqual(self._events(), ["call_ok", "call_ok", "spend_cap_refused"])
        # the refused call released its slot: all slots are still acquirable at once
        held = [guard.InflightSlot(timeout_s=1).acquire() for _ in range(guard.MAX_INFLIGHT)]
        for h in held:
            h.release()
        os.environ.pop("SMASH_CL_SPEND_CAP_TOTAL_USD")
        guard.guarded_completion(fake, model="catsco/deepseek-flash", messages=[])  # no cap: unlimited
        self.assertEqual(len(calls), 3)

    def _run_with_shim(self, experiment_dir: Path):
        import subprocess

        site = self.tmp / "site"
        site.mkdir(exist_ok=True)
        (site / "sitecustomize.py").write_text("pass\n")  # a stale fail-open shim must be replaced
        guard.write_sitecustomize(site, experiment_dir)
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        env["PYTHONPATH"] = str(site)
        return subprocess.run([sys.executable, "-c", "print('worker body ran')"], env=env, capture_output=True,
                              text=True, timeout=60)

    def test_shim_hard_exits_when_the_guard_cannot_install(self):
        empty = self.tmp / "no_guard_here"
        empty.mkdir()
        r = self._run_with_shim(empty)
        self.assertEqual(r.returncode, guard.SHIM_EXIT_CODE, r.stderr)
        self.assertIn("FATAL: guard install failed", r.stderr)
        self.assertNotIn("worker body ran", r.stdout)

    def test_shim_installs_the_guard_when_importable(self):
        stub = self.tmp / "stub_guard"
        stub.mkdir()
        marker = self.tmp / "installed"
        (stub / "smash_cl_guard.py").write_text(f"def install():\n    open({str(marker)!r}, 'w').write('ok')\n")
        r = self._run_with_shim(stub)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("worker body ran", r.stdout)
        self.assertEqual(marker.read_text(), "ok")

    def test_ledger_coverage(self):
        import time

        results = self.tmp / "results"
        old = results / "poker" / "traces" / "old"
        new = results / "poker" / "traces" / "new"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        (old / "run_0000.json").write_text(json.dumps({"instance_outcomes": [{}] * 9}))
        os.utime(old / "run_0000.json", (1, 1))
        self._append({"event": "call_ok", "cost_usd": 0.0})
        offset, t0 = guard.ledger_offset(), time.time() - 1
        (new / "baseline.json").write_text(json.dumps({"instance_outcomes": [{}, {}, {}]}))
        (new / "run_0000.json").write_text(json.dumps({"instance_outcomes": [{}, {}]}))
        (new / "summary.json").write_text(json.dumps({"instance_outcomes": [{}] * 50}))  # not a trace
        self.assertEqual(guard.completed_episodes_since(results, t0), 5)
        self._append(*[{"event": "call_ok", "cost_usd": 0.0}] * 4, {"event": "call_error"})
        self.assertEqual(guard.call_ok_since(offset), 4)
        with self.assertRaises(guard.LedgerCoverageError):
            guard.assert_ledger_coverage(5, guard.call_ok_since(offset))
        self._append({"event": "call_ok", "cost_usd": 0.0})
        guard.assert_ledger_coverage(5, guard.call_ok_since(offset))


class TestEpisodeStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "ep.db"
        self.store = EpisodeStore(self.db)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _fill(self):
        ep1 = self.store.open_episode("q1", 0)
        self.store.append_turn(ep1, 0, "query", "How many rows in the orders table?")
        self.store.append_turn(ep1, 0, "action", "QUERY: SELECT count(*) FROM orders")
        self.store.append_turn(ep1, 0, "feedback", "rows: 4213")
        self.store.append_turn(ep1, 1, "query", "continued")
        self.store.append_turn(ep1, 1, "action", "ANSWER: 4213")
        self.store.append_turn(ep1, 1, "feedback", "correct", meta={"instance_complete": True})
        self.store.close_episode(ep1, {"summary": "solved in 2 turns"})
        ep2 = self.store.open_episode("q2", 1)
        self.store.append_turn(ep2, 0, "query", "List orders above 500 dollars")
        self.store.append_turn(ep2, 0, "action", "QUERY: SELECT * FROM orders WHERE total > 500")
        self.store.append_turn(ep2, 0, "feedback", "12 rows", meta={"instance_complete": True})
        self.store.close_episode(ep2, {"summary": "solved in 1 turn"})
        return ep1, ep2

    def test_lossless_digests(self):
        ep1, _ = self._fill()
        self.assertTrue(self.store.verify_integrity())
        trace = self.store.read_episode_trace(ep1)
        self.assertEqual(len(trace), 6)
        for row in trace:
            self.assertEqual(smash_cl.sha256_text(row["content"]), row["sha256"])

    def test_monotonic_timeline(self):
        ep1, ep2 = self._fill()
        recent = self.store.scan_recent_timeline()
        self.assertEqual([r["episode_id"] for r in recent], [ep2, ep1])
        self.assertEqual(recent[0]["outcome"]["summary"], "solved in 1 turn")

    def test_fts_search(self):
        self._fill()
        hits = self.store.search_episodes_fts("orders dollars")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["episode_id"], 2)
        hits2 = self.store.search_episodes_fts("count rows")
        self.assertTrue(hits2)

    def test_stats_sql(self):
        self._fill()
        stats = self.store.query_episode_stats()
        self.assertEqual(stats["episodes_closed"], 2)
        self.assertEqual(stats["turns_total"], 9)
        self.assertAlmostEqual(stats["avg_turns_per_episode"], 4.5)

    def test_tamper_detection(self):
        ep1, _ = self._fill()
        self.store._conn.execute("UPDATE turns SET content='forged' WHERE turn_id=1")
        self.store._conn.commit()
        self.assertFalse(self.store.verify_integrity())


class TestHypothesisGraph(unittest.TestCase):
    def test_upsert_dedup_and_corroboration(self):
        g = HypothesisGraph()
        a = g.upsert_node("table x has column y", episode=1)
        b = g.upsert_node("table x has column y", episode=2)
        self.assertEqual(a, b)
        self.assertEqual(g.nodes[a].status, "corroborated")
        self.assertEqual(sorted(g.nodes[a].anchors), [1, 2])

    def test_corrects_supersession_closure(self):
        g = HypothesisGraph()
        old = g.upsert_node("schema uses table products", regime="before any schema change", episode=1)
        new = g.upsert_node("schema uses table items", regime="after migration", episode=20)
        self.assertTrue(g.add_link("corrects", new, old, evidence="queries failed", episode=20))
        closure = g.read_closure_frontier()
        hyp_ids = [h["node_id"] for h in closure["hypotheses"]]
        self.assertIn(new, hyp_ids)
        self.assertNotIn(old, hyp_ids)
        # old node PRESERVED under regime, reported as falsified
        falsified = closure["falsified"]
        self.assertEqual(len(falsified), 1)
        self.assertEqual(falsified[0]["node_id"], old)
        self.assertEqual(falsified[0]["superseded_by"], new)
        self.assertIn("before any schema change", falsified[0]["regime"])
        # node not deleted from the graph itself
        self.assertIn(old, g.nodes)
        self.assertEqual(g.nodes[old].status, "falsified")

    def test_regime_reactivation_possible(self):
        """Superseded nodes must remain reactivatable: graph keeps them verbatim."""
        g = HypothesisGraph()
        old = g.upsert_node("opponent calls everything", regime="passive phase", episode=1)
        new = g.upsert_node("opponent folds to aggression", regime="aggressive phase", episode=5)
        g.add_link("supersedes", new, old, episode=5)
        self.assertEqual(g.nodes[old].regime, "passive phase")
        # simulating a return of the old regime: a new corroborating node or the
        # reflector re-anchors the old rule; the old text is still available verbatim
        self.assertEqual(g.nodes[old].text, "opponent calls everything")
        superseded = g.superseded_by()
        self.assertEqual(superseded[old], new)

    def test_requires_closure_expansion(self):
        g = HypothesisGraph()
        base = g.upsert_node("test command is pytest -x", episode=1)
        dep = g.upsert_node("run tests before submitting", episode=2)
        g.add_link("requires", dep, base, episode=2)
        closure = g.read_closure_frontier()
        hyp_ids = [h["node_id"] for h in closure["hypotheses"]]
        self.assertIn(base, hyp_ids)
        self.assertIn(dep, hyp_ids)

    def test_requires_never_resurrects_superseded(self):
        g = HypothesisGraph()
        base = g.upsert_node("old fact", episode=1)
        dep = g.upsert_node("uses old fact", episode=2)
        fix = g.upsert_node("new fact", episode=3)
        g.add_link("requires", dep, base, episode=2)
        g.add_link("corrects", fix, base, episode=3)
        closure = g.read_closure_frontier()
        hyp_ids = [h["node_id"] for h in closure["hypotheses"]]
        self.assertNotIn(base, hyp_ids)
        self.assertIn(fix, hyp_ids)

    def test_cycle_does_not_annihilate(self):
        g = HypothesisGraph()
        a = g.upsert_node("rule A", episode=1)
        b = g.upsert_node("rule B", episode=2)
        g.nodes[a].status = "draft"
        g.add_link("corrects", a, b, episode=2)
        g.add_link("corrects", b, a, episode=3)
        # cyclic corrects: at least one node stays visible, no crash
        closure = g.read_closure_frontier()
        self.assertGreaterEqual(len(closure["hypotheses"]), 1)

    def test_visible_t_digest_stable_and_sensitive(self):
        g1 = HypothesisGraph()
        g2 = HypothesisGraph()
        for g in (g1, g2):
            a = g.upsert_node("alpha", episode=1)
            b = g.upsert_node("beta", episode=2)
            g.add_link("corrects", b, a, episode=2)
        c1 = g1.read_closure_frontier()
        c2 = g2.read_closure_frontier()
        self.assertEqual(c1["visible_t"], c2["visible_t"])
        self.assertTrue(c1["visible_t"].startswith("sha256:"))
        # mutate: digest must change
        g2.upsert_node("gamma", episode=3)
        c3 = g2.read_closure_frontier()
        self.assertNotEqual(c1["visible_t"], c3["visible_t"])

    def test_serialization_roundtrip(self):
        g = HypothesisGraph()
        a = g.upsert_node("alpha", regime="r1", episode=1)
        b = g.upsert_node("beta", kind="pitfall", episode=2)
        q = g.upsert_node("is z true?", kind="question", episode=2)
        g.add_link("corrects", b, a, episode=2)
        d = g.to_dict()
        g2 = HypothesisGraph.from_dict(json.loads(json.dumps(d)))
        self.assertEqual(set(g2.nodes), set(g.nodes))
        self.assertEqual(g.read_closure_frontier()["visible_t"], g2.read_closure_frontier()["visible_t"])


class TestReflectorParsing(unittest.TestCase):
    def test_extract_json_object_robust(self):
        self.assertEqual(extract_json_object('pre {"a": 1} post'), {"a": 1})
        self.assertEqual(extract_json_object('```json\n{"a": {"b": "}"}}\n```'), {"a": {"b": "}"}})
        self.assertIsNone(extract_json_object("no json here"))
        self.assertIsNone(extract_json_object('{"broken"'))

    def test_apply_reflector_output(self):
        g = HypothesisGraph()
        old = g.upsert_node("schema table is products", episode=1)
        payload = {
            "new_nodes": [
                {"kind": "hypothesis", "text": "schema table is now items", "regime": "post-migration"},
                {"kind": "pitfall", "text": "SELECT from products errors out", "regime": "post-migration"},
                {"kind": "question", "text": "does price column include tax?", "regime": ""},
            ],
            "links": [
                {"kind": "corrects", "source": "@1", "target": old, "evidence": "error in ep2"},
                {"kind": "supports", "source": "@2", "target": "@1", "evidence": ""},
            ],
            "answered_questions": [],
        }
        stats = apply_reflector_output(g, payload, episode=2)
        self.assertEqual(stats["new_nodes"], 3)
        self.assertEqual(stats["links"], 2)
        closure = g.read_closure_frontier()
        falsified_ids = [f["node_id"] for f in closure["falsified"]]
        self.assertIn(old, falsified_ids)
        kinds = [n.kind for n in g.nodes.values()]
        self.assertIn("pitfall", kinds)
        self.assertIn("question", kinds)

    def test_apply_reflector_answered_question(self):
        g = HypothesisGraph()
        q = g.upsert_node("what is the key column?", kind="question", episode=1)
        payload = {
            "new_nodes": [{"kind": "hypothesis", "text": "key column is order_id", "regime": ""}],
            "links": [{"kind": "corrects", "source": "@1", "target": q, "evidence": "observed"}],
            "answered_questions": [q],
        }
        stats = apply_reflector_output(g, payload, episode=2)
        self.assertEqual(stats["answered"], 1)
        self.assertEqual(g.nodes[q].status, "answered")

    def test_apply_reflector_rejects_garbage(self):
        g = HypothesisGraph()
        stats = apply_reflector_output(g, {"new_nodes": "nope", "links": [{"kind": "x"}]}, episode=1)
        self.assertEqual(stats["new_nodes"], 0)
        self.assertEqual(len(g.nodes), 0)


class TestMemoryBlockRendering(unittest.TestCase):
    def test_render_completeness_and_cap(self):
        g = HypothesisGraph()
        a = g.upsert_node("alpha hypothesis", regime="phase 1", episode=1)
        b = g.upsert_node("beta correction", regime="phase 2", episode=2)
        p = g.upsert_node("never do X", kind="pitfall", episode=2)
        q = g.upsert_node("probe Y next", kind="question", episode=2)
        g.add_link("corrects", b, a, episode=2)
        frontier = g.read_closure_frontier()
        episodes = [{"episode_id": 2, "instance_index": 1, "n_turns": 4, "outcome": {"summary": "ok"}}]
        stats = {"episodes_closed": 2, "avg_turns_per_episode": 3.5}
        block = render_memory_block(frontier, episodes, stats)
        self.assertIn("beta correction", block)
        self.assertIn("alpha hypothesis", block)  # in falsified section
        self.assertIn("never do X", block)
        self.assertIn("probe Y next", block)
        self.assertIn("END LONG-TERM MEMORY", block)
        capped = render_memory_block(frontier, episodes, stats, max_chars=300)
        self.assertLessEqual(len(capped), 300)

    def test_empty_memory(self):
        g = HypothesisGraph()
        block = render_memory_block(g.read_closure_frontier(), [], {"episodes_closed": 0})
        self.assertIn("LONG-TERM MEMORY", block)


class TestIntegrationEpisodeToClosure(unittest.TestCase):
    """End-to-end offline: episodes -> reflector payloads -> closure evolve + falsify."""

    def test_schema_drift_scenario(self):
        with tempfile.TemporaryDirectory() as td:
            store = EpisodeStore(Path(td) / "ep.db")
            g = HypothesisGraph()
            # episode 1: agent learns initial schema
            ep1 = store.open_episode("q1", 0)
            store.append_turn(ep1, 0, "query", "average price of products")
            store.append_turn(ep1, 0, "action", "QUERY: SELECT avg(price) FROM products")
            store.append_turn(ep1, 0, "feedback", "42.5 correct")
            store.close_episode(ep1, {"summary": "solved"})
            apply_reflector_output(g, {
                "new_nodes": [{"kind": "hypothesis", "text": "avg price query uses table products", "regime": "initial schema"}],
                "links": [], "answered_questions": []}, episode=1)
            # episode 20: schema drift, the query errors
            ep2 = store.open_episode("q20", 19)
            store.append_turn(ep2, 0, "query", "average price of items")
            store.append_turn(ep2, 0, "action", "QUERY: SELECT avg(price) FROM products")
            store.append_turn(ep2, 0, "feedback", "error: no such table: products")
            store.close_episode(ep2, {"summary": "failed once"})
            old = list(g.nodes)[0]
            apply_reflector_output(g, {
                "new_nodes": [{"kind": "hypothesis", "text": "pricing table renamed to items", "regime": "after migration"}],
                "links": [{"kind": "corrects", "source": "@1", "target": old, "evidence": "no such table error"}],
                "answered_questions": []}, episode=2)
            closure = g.read_closure_frontier()
            hyp_texts = " ".join(h["text"] for h in closure["hypotheses"])
            self.assertIn("items", hyp_texts)
            self.assertNotIn("avg price query uses table products", hyp_texts)
            self.assertEqual(len(closure["falsified"]), 1)
            # falsified node preserved for regime reactivation
            self.assertIn("initial schema", closure["falsified"][0]["regime"])
            # transcript losslessly retrievable and searchable
            hits = store.search_episodes_fts("no such table")
            self.assertTrue(hits)
            self.assertTrue(store.verify_integrity())
            store.close()


# ===========================================================================
# R8c: git-leak stripping, Belief Layer B, regime return, pull tools, F1-F3
# ===========================================================================

import subprocess
import threading
import time
import types

import clbench_leakfree as leak
import smash_cl_belief as BL
import smash_cl_patch


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, env=leak.sanitized_git_env(), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=60)


class TestGitLeakStrip(unittest.TestCase):
    """Per-instance stripping: after strip, `git log --all` cannot see any post-base commit."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.repo = self.td.name
        _git(self.repo, "init", "-q", "-b", "main")
        self.shas = []
        for i in range(1, 7):
            Path(self.repo, f"f{i}.txt").write_text(f"v{i}\n")
            _git(self.repo, "add", "-A")
            _git(self.repo, "commit", "-q", "-m", f"fix: issue {i} (#{100 + i})")
            self.shas.append(_git(self.repo, "rev-parse", "HEAD").stdout.strip())
        # every leak channel the official images had: tags, extra branches, notes, stash, reflog, packed refs
        _git(self.repo, "tag", "-a", "v6", "-m", "release v6")
        _git(self.repo, "tag", "light5", self.shas[4])
        _git(self.repo, "branch", "develop", self.shas[5])
        _git(self.repo, "notes", "add", "-m", "note on tip", self.shas[5])
        Path(self.repo, "f1.txt").write_text("stash me\n")
        _git(self.repo, "stash", "push", "-q", "-m", "wip")
        _git(self.repo, "pack-refs", "--all")
        _git(self.repo, "gc", "-q")
        self.base = self.shas[2]  # instance base = commit 3; commits 4..6 are "future fixes"
        _git(self.repo, "checkout", "-q", self.base)
        Path(self.repo, "f2.txt").write_text("test_patch applied to the working tree\n")

    def tearDown(self):
        self.td.cleanup()

    def test_future_commits_visible_before_strip(self):
        log = _git(self.repo, "log", "--all", "--oneline").stdout
        self.assertIn("(#106)", log)  # the leak this round closes

    def test_strip_removes_every_future_commit(self):
        line = leak.strip_and_verify(leak.local_exec(self.repo))
        self.assertIn("refs=0 extra=0 orphan_commits=0", line)
        log = _git(self.repo, "log", "--all", "--oneline", "--reflog").stdout
        for i in (104, 105, 106):
            self.assertNotIn(f"(#{i})", log)
        for i in (101, 102, 103):
            self.assertIn(f"(#{i})", log)
        for sha in self.shas[3:]:
            self.assertNotEqual(_git(self.repo, "cat-file", "-e", sha).returncode, 0, sha)  # physically gone
        self.assertEqual(_git(self.repo, "rev-parse", "HEAD").stdout.strip(), self.base)
        self.assertEqual(_git(self.repo, "for-each-ref").stdout, "")
        self.assertEqual(_git(self.repo, "stash", "list").stdout, "")
        self.assertIn("test_patch applied", Path(self.repo, "f2.txt").read_text())  # working tree untouched
        self.assertIn("f2.txt", _git(self.repo, "diff", "--name-only").stdout)  # patch extraction still works

    def test_strip_is_idempotent(self):
        leak.strip_and_verify(leak.local_exec(self.repo))
        self.assertIn("refs=0", leak.strip_and_verify(leak.local_exec(self.repo)))

    def test_verify_fails_closed(self):
        calls = []

        def fake(script):
            calls.append(script)
            return (0, "LEAKFREE_STRIPPED x") if script is leak.STRIP_SCRIPT else (0, "refs=1 extra=3")

        with self.assertRaises(leak.LeakStripError):
            leak.strip_and_verify(fake)
        with self.assertRaises(leak.LeakStripError):
            leak.strip_and_verify(lambda s: (2, "boom"))

    def test_verify_detects_unstripped_repo(self):
        rc, out = leak.local_exec(self.repo)(leak.VERIFY_SCRIPT)
        self.assertNotEqual(rc, 0)
        self.assertIn("LEAKFREE_FAIL", out)

    def test_task_patch_strips_agent_container_after_init(self):
        order = []

        class FakeTask:
            def _initialize_generic_pr_workspace(self, instance):
                order.append("init")

        t = FakeTask()
        t._env = types.SimpleNamespace(container_id="cid123")
        inst = types.SimpleNamespace(instance_id="x__y-1", raw_data={"workdir": "/testbed"})
        seen = {}

        def factory(cid, cwd):
            seen.update(cid=cid, cwd=cwd)
            return leak.local_exec(self.repo)

        leak.patch_task_class(FakeTask, exec_factory=factory)
        leak.patch_task_class(FakeTask, exec_factory=factory)  # idempotent
        t._initialize_generic_pr_workspace(inst)
        self.assertEqual(order, ["init"])
        self.assertEqual(seen, {"cid": "cid123", "cwd": "/testbed"})
        self.assertNotIn("(#106)", _git(self.repo, "log", "--all", "--oneline").stdout)
        t._env = types.SimpleNamespace(container_id=None)
        with self.assertRaises(leak.LeakStripError):
            t._initialize_generic_pr_workspace(inst)

    def test_import_hook_patches_on_import(self):
        pkg = Path(self.td.name) / "hookpkg_r8c"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "task.py").write_text("class CodebaseAdaptationTask:\n    def _initialize_generic_pr_workspace(self, i):\n        pass\n")
        sys.path.insert(0, self.td.name)
        try:
            self.assertTrue(leak.install_import_hook("hookpkg_r8c.task"))
            import importlib
            mod = importlib.import_module("hookpkg_r8c.task")
            self.assertTrue(getattr(mod.CodebaseAdaptationTask, "_smash_leakfree_patched", False))
        finally:
            sys.path.remove(self.td.name)
            sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, leak.PatchOnImport)]

    def test_worker_shim_installs_hooks_when_present(self):
        src = guard.sitecustomize_source(Path(__file__).resolve().parent)
        self.assertIn("clbench_leakfree.install_import_hook()", src.replace("_h_clbench_leakfree", "clbench_leakfree"))
        self.assertIn("smash_cl_patch", src)
        self.assertNotIn("clbench_leakfree", guard.sitecustomize_source(Path(self.td.name)))


def _store_with(td, transcripts, outcomes=None):
    store = EpisodeStore(Path(td) / "m0.db")
    eps = []
    for i, turns in enumerate(transcripts):
        ep = store.open_episode(f"i{i}", i)
        for t, (q, a, f) in enumerate(turns):
            store.append_turn(ep, t, "query", q)
            store.append_turn(ep, t, "action", a)
            store.append_turn(ep, t, "feedback", f)
        store.close_episode(ep, (outcomes or {}).get(i, {"summary": "done"}))
        eps.append(ep)
    return store, eps


class TestEpisodeStoreThreadSafety(unittest.TestCase):
    """R8c regression: the reflector thread reads M0 while the solver thread writes/reads it."""

    def test_concurrent_reads_and_writes(self):
        with tempfile.TemporaryDirectory() as td:
            store, eps = _store_with(td, [[("q acme/widgets", "a", "f")]] * 3)
            errors = []

            def reader():
                try:
                    for _ in range(300):
                        store.read_episode_trace(eps[0])
                        store.scan_recent_timeline(limit=10)
                        store.search_episodes_fts("acme")
                        store.query_episode_stats()
                except Exception as exc:  # pragma: no cover - the bug this guards against
                    errors.append(exc)

            ts = [threading.Thread(target=reader) for _ in range(3)]
            for t in ts:
                t.start()
            ep = store.open_episode("w", 9)
            for i in range(300):
                store.append_turn(ep, i, "action", f"write {i}")
            for t in ts:
                t.join()
            self.assertEqual(errors, [])
            self.assertTrue(store.verify_integrity())
            store.close()


class TestEntityKeys(unittest.TestCase):
    def test_canonical_entity_keys(self):
        k = BL.entity_keys("Repository: jazzband/tablib; see Dataset._set_dict and orders-db-v2 at line 341")
        self.assertIn("jazzband", k)
        self.assertIn("tablib", k)
        self.assertIn("datasetsetdict", k)
        self.assertIn("ordersdbv2", k)
        self.assertNotIn("341", k)       # pure numbers dropped
        self.assertNotIn("line", k)      # plain words are not entities
        self.assertEqual(BL.entity_keys("INVENTORY_DB_US"), BL.entity_keys("inventory-db-us"))

    def test_background_keys_need_two_episodes(self):
        self.assertEqual(BL.background_keys([frozenset({"a1", "b2"})]), frozenset())
        self.assertEqual(BL.background_keys([frozenset({"a1", "b2"}), frozenset({"a1"})]), frozenset({"a1"}))

    def test_outcome_polarity(self):
        self.assertEqual(BL.outcome_polarity({"success": False}, "PASSED")[0], -1)
        self.assertEqual(BL.outcome_polarity({"reward": 0.5})[0], 1)
        self.assertEqual(BL.outcome_polarity({}, "Submission PASSED (eval status: completed).")[0], 1)
        self.assertEqual(BL.outcome_polarity({}, "Submission FAILED (eval status: tests_failed).")[0], -1)
        self.assertEqual(BL.outcome_polarity({}, "passed some, failed others")[0], 0)


class TestBeliefLayer(unittest.TestCase):
    EV = "Repository: acme/ordersdb. QUERY SELECT * FROM products_v1 ok; table products_v1 exists."

    def test_admission_requires_evidence_and_verifies_quote(self):
        L = BL.BeliefLayer()
        self.assertIsNone(L.admit("products_v1 holds prices", episode=1, evidence_text=""))
        self.assertIsNone(L.admit("products_v1 holds prices", episode=0, evidence_text=self.EV))
        b = L.admit("products_v1 holds prices", regime="in acme/ordersdb", episode=1, evidence_text=self.EV,
                    quote="table products_v1 exists")
        self.assertTrue(L.beliefs[b].anchors[0]["quote_verified"])
        self.assertTrue(L.beliefs[b].anchors[0]["pin"].startswith("sha256:"))
        self.assertEqual(L.beliefs[b].keys, ["acme", "ordersdb", "productsv1"])  # keys quoted from evidence
        c = L.admit("products_v2 holds prices", episode=1, evidence_text=self.EV, quote="not in transcript")
        self.assertFalse(L.beliefs[c].anchors[0]["quote_verified"])
        self.assertNotIn("productsv2", L.beliefs[c].keys)  # identifier absent from evidence is not a key

    def test_status_is_derived_from_append_only_events(self):
        L = BL.BeliefLayer()
        b = L.admit("products_v1 holds prices", regime="acme/ordersdb", episode=1, evidence_text=self.EV)
        self.assertEqual(L.base_status(b), "active")
        L.record_outcome(b, +1, 2, "sha256:x", {"ordersdb"})
        L.record_outcome(b, +1, 3, "sha256:y", {"ordersdb"})
        self.assertEqual(L.counts(b)["outcome_support_eps"], 2)
        snap = [dict(e) for e in L.events]
        L.record_outcome(b, -1, 4, "sha256:z", {"ordersdb"})
        self.assertEqual(L.base_status(b), "falsified")
        self.assertEqual(L.events[: len(snap)], snap)  # earlier events never mutated
        self.assertEqual([e["seq"] for e in L.events], list(range(1, len(L.events) + 1)))
        self.assertIsNone(L.record_outcome(b, 0, 5, "p", ()))  # no adjudication without a verdict

    def test_agent_assertion_supersedes_but_outcome_outranks_it(self):
        L = BL.BeliefLayer()
        a = L.admit("use products_v1", regime="acme/ordersdb", episode=1, evidence_text=self.EV)
        b = L.admit("use items_v2", regime="acme/ordersdb", episode=2, evidence_text=self.EV + " items_v2")
        L.add_link("supersedes", b, a, episode=2)
        self.assertEqual(L.base_status(a), "superseded")
        ev = [e for e in L.events if e["event"] == "supersede"][0]
        self.assertEqual(ev["cause"], "agent_assertion")
        L.record_outcome(a, +1, 3, "sha256:pin", {"productsv1"})  # applied later and the outcome held
        self.assertEqual(L.base_status(a), "active")

    def test_supersede_cycle_does_not_annihilate(self):
        L = BL.BeliefLayer()
        a = L.admit("use products_v1", episode=1, evidence_text=self.EV)
        b = L.admit("use items_v2", episode=2, evidence_text=self.EV)
        L.add_link("supersedes", b, a, episode=2)
        L.add_link("supersedes", a, b, episode=3)
        # newest edge (a supersedes b) wins, from either evaluation root
        self.assertEqual((L.base_status(a), L.base_status(b)), ("active", "superseded"))

    def test_displaced_belief_is_disclosed_with_its_correction(self):
        L = BL.BeliefLayer()
        a = L.admit("use products_v1", regime="acme/ordersdb", episode=1, evidence_text=self.EV)
        b = L.admit("use items_v2", regime="acme/ordersdb", episode=2, evidence_text=self.EV + " items_v2")
        L.add_link("corrects", b, a, episode=2)
        fr = L.frontier(frozenset({"ordersdb"}))
        self.assertEqual([n["node_id"] for n in fr["hypotheses"]], [b])
        self.assertEqual(fr["falsified"][0]["node_id"], a)
        self.assertEqual(fr["falsified"][0]["superseded_by"], b)
        self.assertIn(a, L.beliefs)  # never deleted

    def test_restatement_corroborates_within_key_scope_only(self):
        ev1 = "Repository: acme/widgets. tests live in tests/test_widgets.py; run pytest -q in /srv/acme-widgets"
        ev2 = "Repository: zeta/gadgets. tests live in tests/test_gadgets.py; run pytest -q in /srv/zeta-gadgets"
        L = BL.BeliefLayer()
        a = L.admit("acme/widgets layout: tests in tests/test_widgets.py, run pytest -q",
                    regime="when working on acme/widgets", episode=1, evidence_text=ev1)
        b = L.admit("acme/widgets layout: tests in tests/test_widgets.py; pytest -q passes",
                    regime="when working in acme/widgets", episode=2, evidence_text=ev1)
        c = L.admit("zeta/gadgets layout: tests in tests/test_gadgets.py, run pytest -q",
                    regime="when working on zeta/gadgets", episode=3, evidence_text=ev2)
        self.assertNotEqual(a, b)  # A1: both kept
        self.assertEqual(sorted(x["episode"] for x in L.beliefs[a].anchors), [1, 2])
        self.assertTrue(any(l["kind"] == "supports" and l["src"] == b and l["dst"] == a for l in L.links))
        self.assertEqual([x["episode"] for x in L.beliefs[c].anchors], [3])  # no cross-scope merge

    def test_serialization_roundtrip(self):
        L = BL.BeliefLayer()
        a = L.admit("use products_v1", regime="acme/ordersdb", episode=1, evidence_text=self.EV)
        L.record_outcome(a, -1, 2, "p", {"ordersdb"})
        M = BL.BeliefLayer.from_dict(json.loads(json.dumps(L.to_dict())))
        self.assertEqual(M.base_status(a), "falsified")
        self.assertEqual(M.to_dict(), L.to_dict())


class TestRegimeReturnFixture(unittest.TestCase):
    """$0 regime-return fixture (R7 Fable Move 3 gate 1): key A -> switch to B -> return to A."""

    def _ctx(self, text):
        return BL.entity_keys(text)

    def test_entity_switch_and_return(self):
        A = "Opponent: table-7/villain_a raises every river"
        Bc = "Opponent: table-9/villain_b never bluffs"
        L = BL.BeliefLayer()
        ba = L.admit("villain_a bluffs rivers: call down light", regime="vs table-7/villain_a",
                     episode=1, evidence_text=A + " ... called, won", ctx_keys=self._ctx(A))
        # regime B arrives; the reflector (an LLM) asserts the new belief supersedes the old one
        bb = L.admit("villain_b never bluffs: fold to river raises", regime="vs table-9/villain_b",
                     episode=4, evidence_text=Bc + " ... folded, saved chips", ctx_keys=self._ctx(Bc))
        L.add_link("supersedes", bb, ba, episode=4)
        bg = BL.background_keys([self._ctx(A), self._ctx(Bc)])
        # in regime B: A's belief is displaced (disclosed, not delivered as active)
        frB = L.frontier(self._ctx(Bc), bg)
        self.assertEqual([n["node_id"] for n in frB["hypotheses"]], [bb])
        self.assertEqual(L.status(ba, self._ctx(Bc), bg), "superseded")
        # return to A: code path reactivates the A-keyed belief
        frA = L.frontier(self._ctx(A), bg, record_episode=7, ctx_pin="sha256:ctx")
        act = {n["node_id"]: n for n in frA["hypotheses"]}
        self.assertIn(ba, act)
        self.assertTrue(act[ba]["status"].startswith("regime_returned"))
        self.assertEqual(act[ba]["scope_score"], BL.SCOPE_MATCH)
        self.assertEqual(act[bb]["scope_score"], BL.SCOPE_OUT)  # B's belief is out of scope on return
        self.assertEqual(L.frontier(self._ctx(A), bg, exclude_out_of_scope=True)["out_of_scope"], [bb])
        self.assertNotIn(bb, [n["node_id"] for n in L.frontier(self._ctx(A), bg, exclude_out_of_scope=True)["hypotheses"]])
        ranked = smash_cl.rank_nodes(frA["hypotheses"], A, 7)
        self.assertEqual(ranked[0]["node_id"], ba)
        ev = [e for e in L.events if e["event"] == "regime_return"]
        self.assertEqual((ev[0]["belief_id"], ev[0]["cause"], ev[0]["episode"]), (ba, "context_key_match", 7))
        block = render_memory_block(frA, [], {"episodes_closed": 7}, query=A, now_episode=7)
        self.assertIn(f"* {ba} (regime_returned", block)
        # legacy HypothesisGraph fails the same fixture by construction (the gap R7 found)
        g = HypothesisGraph()
        o = g.upsert_node("villain_a bluffs rivers: call down light", regime="vs table-7/villain_a", episode=1)
        n = g.upsert_node("villain_b never bluffs: fold to river raises", regime="vs table-9/villain_b", episode=4)
        g.add_link("supersedes", n, o, episode=4)
        self.assertNotIn(o, [h["node_id"] for h in g.read_closure_frontier()["hypotheses"]])

    def test_same_entity_drift_falsified_by_outcome_then_return(self):
        # the agent never learns the regime's name: the belief is scoped to the entity only;
        # the contexts differ by a release identifier the environment happens to show
        v1 = "Database acme/ordersdb release-2024a: what is the average price?"
        v2 = "Database acme/ordersdb release-2025b: what is the average price?"
        L = BL.BeliefLayer()
        b1 = L.admit("prices live in products_v1", regime="acme/ordersdb", episode=1,
                     evidence_text=v1 + " SELECT avg(price) FROM products_v1 -> 42.5", ctx_keys=self._ctx(v1))
        bg = BL.background_keys([self._ctx(v1), self._ctx(v2)])
        # applied under schema-v2, a pinned contra (the record_outcome primitive; R10b: bind_outcome is
        # log-only, so only a direct call can still write one)
        ev = L.record_outcome(b1, -1, 2, "sha256:fb2", self._ctx(v2), "feedback_text")
        self.assertEqual(ev["event"], "contra")
        self.assertEqual(L.status(b1, self._ctx(v2), bg), "falsified")
        b2 = L.admit("prices live in items_v2", regime="acme/ordersdb", episode=2,
                     evidence_text=v2 + " no such table products_v1; items_v2 ok", ctx_keys=self._ctx(v2))
        L.add_link("corrects", b2, b1, episode=2)
        # release-2024a returns: b1's anchor context matches, the falsifying context does not
        self.assertEqual(L.status(b1, self._ctx(v1), bg), "regime_returned")
        self.assertEqual(L.status(b1, self._ctx(v2), bg), "falsified")
        # applied on return and the outcome holds -> code re-activates it (outcome outranks assertion)
        L.record_outcome(b1, +1, 3, "sha256:fb3", self._ctx(v1), "feedback_text")
        self.assertEqual(L.base_status(b1), "active")

    def test_non_delivery_is_not_negative_evidence(self):
        L = BL.BeliefLayer()
        a = L.admit("villain_a bluffs", regime="table-7/villain_a", episode=1, evidence_text="table-7/villain_a bluffs")
        out = BL.bind_outcome(L, delivered=set(), cited=set(), polarity=-1, basis="x", episode=2, pin="p",
                              ctx_keys=frozenset({"table7"}))
        self.assertEqual(out, [])
        out = BL.bind_outcome(L, delivered={a}, cited=set(), polarity=-1, basis="x", episode=2, pin="p",
                              ctx_keys=frozenset({"table9"}))
        # R10b: delivered -> logged (pinned, with the verdict), never adjudicated
        self.assertEqual([(e["event"], e["cause"], e["verdict"]) for e in out], [("outcome_logged", "outcome_log", "failed")])
        self.assertEqual(L.base_status(a), "active")


class TestReflectorOutputB(unittest.TestCase):
    def test_model_proposes_code_admits(self):
        with tempfile.TemporaryDirectory() as td:
            store, eps = _store_with(td, [[("Repository: acme/widgets fix bug", "cat src/acme_widgets/core.py", "def f(): ...")]])
            L = BL.BeliefLayer()
            payload = {"new_nodes": [
                {"kind": "hypothesis", "text": "acme/widgets core lives in src/acme_widgets/core.py",
                 "regime": "acme/widgets", "anchors": [eps[0]], "quote": "cat src/acme_widgets/core.py"},
                {"kind": "pitfall", "text": "guessing paths wastes steps", "anchors": [999]},
                {"kind": "question", "text": "where are tests?"}],
                "links": [{"kind": "supports", "source": "@2", "target": "@1"},
                          {"kind": "corrects", "source": "@1", "target": "X99"}],
                "answered_questions": ["@3"]}
            st = BL.apply_reflector_output_b(L, payload, eps[0], store)
            self.assertEqual(st["admitted"], 3)  # bogus anchor 999 dropped; reflected episode anchors it
            self.assertEqual(st["quotes_verified"], 1)
            self.assertEqual((st["links"], st["rejected_links"], st["answered"]), (1, 1, 1))
            self.assertEqual(L.base_status("B3"), "superseded")
            st2 = BL.apply_reflector_output_b(L, {"new_nodes": [{"text": "x"}]}, 4242, store)
            self.assertEqual((st2["admitted"], st2["refused"]), (0, 1))  # unknown/open episode: refused
            store.close()


class TestPullMemoryTools(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.store, self.eps = _store_with(self.td.name, [
            [("Repository: acme/widgets issue: crash in parse_row", "grep -n parse_row src/acme_widgets/io.py", "41: def parse_row")],
            [("Repository: zeta/gadgets issue: retry loop", "pytest tests/test_retry.py -q", "3 passed")],
        ])
        self.L = BL.BeliefLayer()
        self.b1 = self.L.admit("acme/widgets parse_row is in src/acme_widgets/io.py", regime="acme/widgets",
                               episode=self.eps[0], evidence_text=self.store.episode_transcript_text(self.eps[0]))
        self.b2 = self.L.admit("zeta/gadgets tests: pytest tests/test_retry.py -q", regime="zeta/gadgets",
                               episode=self.eps[1], evidence_text=self.store.episode_transcript_text(self.eps[1]))
        self.tools = BL.MemoryTools(self.store, self.L)

    def tearDown(self):
        self.store.close()
        self.td.cleanup()

    def test_search_returns_typed_beliefs_and_pinned_evidence(self):
        out = self.tools.search("parse_row")
        self.assertIn(f"[BELIEF {self.b1} status=active", out)
        self.assertIn(f"[EVIDENCE ep{self.eps[0]}", out)
        self.assertIn(self.b1, self.tools.delivered)

    def test_entity_lookup_is_key_scoped(self):
        out = self.tools.beliefs("zeta/gadgets")
        self.assertIn(self.b2, out)
        self.assertNotIn(self.b1, out)

    def test_episode_fetch_is_verbatim_evidence_only(self):
        out = self.tools.episode(self.eps[0])
        self.assertIn("grep -n parse_row src/acme_widgets/io.py", out)
        self.assertIn("sha256:", out)
        self.assertNotIn("[BELIEF", out)  # A8: beliefs never enter the evidence channel
        self.assertNotIn(self.L.beliefs[self.b1].text, out)

    def test_tools_are_read_only(self):
        before = (json.dumps(self.L.to_dict(), sort_keys=True), self.store.query_episode_stats())
        for call in ("MEMORY search retry", "MEMORY beliefs acme/widgets", f"MEMORY belief {self.b1}",
                     f"MEMORY episode {self.eps[1]}", "MEMORY recent", "MEMORY episode nope", "MEMORY frobnicate x"):
            self.assertIsInstance(self.tools.dispatch(call), str)
        self.assertEqual((json.dumps(self.L.to_dict(), sort_keys=True), self.store.query_episode_stats()), before)
        self.assertIn("bad memory call", self.tools.dispatch("MEMORY episode nope"))

    def test_pull_loop_is_bounded(self):
        replies = [{"thought": "check memory", "command": "MEMORY beliefs zeta/gadgets"},
                   {"thought": "again", "command": "MEMORY search retry"},
                   {"thought": "act", "command": "pytest -q"}]
        seen = []

        def llm(msgs):
            seen.append(list(msgs))
            return replies[len(seen) - 1], {"usage": len(seen)}

        res, n, extra, added = BL.run_with_memory_tools(llm, [{"role": "user", "content": "go"}], self.tools, max_calls=3)
        self.assertEqual((res[0]["command"], n, len(extra), len(added)), ("pytest -q", 2, 2, 4))
        self.assertIn("MEMORY RESULT for `MEMORY beliefs zeta/gadgets`", seen[1][-1]["content"])
        seen.clear()
        replies[:] = [{"command": "MEMORY recent"}] * 5
        res, n, _, _ = BL.run_with_memory_tools(llm, [], self.tools, max_calls=2)
        self.assertEqual(n, 2)  # budget enforced; the 3rd reply is returned as-is
        self.assertIsNone(BL.find_memory_call({"command": "ls MEMORY"}))


class TestF1RankedRender(unittest.TestCase):
    def _frontier(self, n=40):
        hyps = [{"node_id": f"H{i}", "text": f"generic note number {i} about layout " + "x" * 200,
                 "regime": "when working", "status": "draft", "created_episode": 1, "anchors": [1]} for i in range(n)]
        hyps.append({"node_id": "H999", "text": "retry_with statistics are reset per call", "regime": "tenacity",
                     "status": "draft", "created_episode": 1, "anchors": [1]})
        pits = [{"node_id": f"P{i}", "text": "pitfall " + "y" * 250, "regime": "", "created_episode": 1, "anchors": [1]}
                for i in range(30)]
        return {"hypotheses": hyps, "pitfalls": pits, "falsified": [], "questions": []}

    def test_relevant_node_survives_and_tail_sections_render(self):
        eps = [{"episode_id": 9, "instance_index": 8, "n_turns": 12, "outcome": {"summary": "similar past episode: retry"}}]
        block = render_memory_block(self._frontier(), eps, {"episodes_closed": 9, "avg_turns_per_episode": 10},
                                    max_chars=6000, query="statistics reset on retry_with call", now_episode=9)
        self.assertLessEqual(len(block), 6000)
        self.assertIn("H999", block)  # ranked by FTS5 relevance (insertion order would cut it)
        self.assertIn("-- Similar and recent episode outcomes --", block)
        self.assertIn("Experience base: 9 episodes", block)
        self.assertTrue(block.endswith("=== END LONG-TERM MEMORY ==="))
        self.assertNotIn("[truncated]", block)
        for line in block.splitlines():  # whole lines only
            self.assertTrue(line.startswith(("===", "--", "* ", "! ", "x ", "? ", "# ")), line[:40])
        ids = smash_cl.rendered_node_ids(block)
        self.assertIn("H999", ids)
        self.assertGreater(sum(i.startswith("P") for i in ids), 0)  # pitfall section keeps its budget

    def test_recency_breaks_ties(self):
        nodes = [{"node_id": "H1", "text": "a", "created_episode": 1}, {"node_id": "H2", "text": "a", "created_episode": 5}]
        self.assertEqual(smash_cl.rank_nodes(nodes, "", 5)[0]["node_id"], "H2")

    def test_tiny_budget_never_exceeds(self):
        for cap in (40, 80, 120, 300):
            block = render_memory_block(self._frontier(5), [], {"episodes_closed": 1}, max_chars=cap)
            self.assertLessEqual(len(block), max(cap, len("=== LONG-TERM MEMORY (from your past episodes) ===\n=== END LONG-TERM MEMORY ===")))


class TestF3ReflectionBarrier(unittest.TestCase):
    def test_barrier_makes_previous_episode_visible(self):
        state = {"reflected": 0}
        lock = threading.Lock()
        threads = []
        gates = []
        for k in range(4):  # instance k's first turn
            smash_cl.reflection_barrier(threads, timeout_s=5)
            with lock:
                gates.append(state["reflected"] == k)

            def slow():
                time.sleep(0.15)  # slow fake reflector
                with lock:
                    state["reflected"] += 1

            t = threading.Thread(target=slow, daemon=True)
            t.start()
            threads.append(t)
        self.assertEqual(gates, [True] * 4)

    def test_barrier_is_bounded(self):
        t = threading.Thread(target=time.sleep, args=(2,), daemon=True)
        t.start()
        r = smash_cl.reflection_barrier([t], timeout_s=0.05)
        self.assertTrue(r["timed_out"])
        self.assertLess(r["waited_s"], 1.0)


class _FakeAction:
    def __init__(self, **kw):
        self.kw = kw

    def model_dump(self):
        return dict(self.kw)

    def model_dump_json(self):
        return json.dumps(self.kw)


def _fake_upstream(replies, reflector_json):
    """A minimal stand-in for runs/.../smash_cl/system.py with the same method surface."""
    mod = types.SimpleNamespace()
    mod.logger = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    mod.guard = types.SimpleNamespace(set_call_tag=lambda **k: None)

    def completion(model, messages):
        time.sleep(0.1)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=reflector_json()))])

    mod.litellm = types.SimpleNamespace(completion=completion)
    mod.observation_marks_instance_complete = lambda o: o.instance_complete
    calls = []

    def cwso(model, messages, response_schema):
        calls.append(messages)
        return replies.pop(0), {"tokens": 1}

    mod.completion_with_structured_output = cwso

    class System:
        def __init__(self, stateless=False):
            self._td = tempfile.mkdtemp()
            self.store = EpisodeStore(Path(self._td) / "e.db")
            self.graph = HypothesisGraph()
            self.messages, self.usage = [], []
            self._reflect_futures, self._reflect_lock = [], threading.Lock()
            self._episodes_reflected, self._episode_id, self._episode_turn = 0, None, 0
            self._needs_memory_refresh = True
            self.memory_char_budget, self.retrieval_top_k = 6000, 2
            self.stateless, self.reflect_enabled, self.reflect_model = stateless, not stateless, "m"

        def _system_message(self):
            return {"role": "system", "content": "S"}

        def _build_memory_block(self, q):
            return "legacy"

        def _reflect_async(self, ep):
            raise AssertionError("legacy reflector must be replaced")

        def record_usage_event(self, e):
            self.usage.append(e)

        def respond(self, q):
            if self._episode_id is None:
                self._episode_id = self.store.open_episode(q.instance_id, q.instance_index)
                self._episode_turn = 0
            self.store.append_turn(self._episode_id, self._episode_turn, "query", q.prompt)
            parts, blen = [], 0
            if self._needs_memory_refresh:
                b = self._build_memory_block(q)
                parts.append(b)
                blen = len(b)
                self._needs_memory_refresh = False
            self.messages.append({"role": "user", "content": "\n\n".join(parts + [q.prompt])})
            action, usage = mod.completion_with_structured_output(
                model="m", messages=[self._system_message(), *self.messages], response_schema=None)
            self.messages.append({"role": "assistant", "content": action.model_dump_json()})
            self.store.append_turn(self._episode_id, self._episode_turn, "action", action.model_dump_json())
            return types.SimpleNamespace(action=action, metadata={"memory_block_len": blen,
                                                                  "episodes_reflected": self._episodes_reflected})

        def observe(self, o, next_query=None):
            self.store.append_turn(self._episode_id, self._episode_turn, "feedback", o.content)
            self._episode_turn += 1
            if o.instance_complete:
                self.store.close_episode(self._episode_id, {"summary": o.content[:200]})
                self._reflect_async(self._episode_id)
                self._episode_id, self._episode_turn = None, 0
                self._needs_memory_refresh = True
                self.messages = []

        def get_run_artifacts(self):
            for t in self._reflect_futures:
                t.join(timeout=5)
            return {"artifact_type": "smash_cl"}

    mod.SmashCLSystem = System
    return mod, calls


class TestSystemPatchGlue(unittest.TestCase):
    """Offline end-to-end of smash_cl_patch on a fake upstream class: F3 + B + pull + outcome binding."""

    def test_two_instances_with_memory_pull(self):
        replies = [
            _FakeAction(thought="look", command="cat src/acme_widgets/io.py"),
            _FakeAction(thought="done", command="echo COMPLETE"),
            _FakeAction(thought="consult memory", command="MEMORY beliefs acme/widgets"),
            _FakeAction(thought="act", command="echo COMPLETE"),
        ]
        refl = lambda: json.dumps({"new_nodes": [{"kind": "hypothesis", "regime": "acme/widgets",
                                                  "text": "acme/widgets io code is in src/acme_widgets/io.py",
                                                  "quote": "cat src/acme_widgets/io.py"}], "links": []})
        mod, calls = _fake_upstream(replies, refl)
        smash_cl_patch.patch_system_class(mod.SmashCLSystem, mod)
        smash_cl_patch.patch_system_class(mod.SmashCLSystem, mod)  # idempotent
        s = mod.SmashCLSystem()
        Q = lambda i, p: types.SimpleNamespace(prompt=p, instance_id=f"i{i}", instance_index=i)
        O = lambda c, done: types.SimpleNamespace(content=c, instance_complete=done, metadata={})
        p = "Repository: acme/widgets issue: crash in parse_row"
        s.respond(Q(0, p)); s.observe(O("ok", False))
        s.respond(Q(0, p)); s.observe(O("Submission PASSED (eval status: completed).", True))
        r = s.respond(Q(1, p + " again"))  # F3: barrier joins the slow reflector first
        self.assertEqual(r.metadata["barrier"]["episodes_reflected"], 1)
        self.assertEqual(r.metadata["barrier"]["instance_index"], 1)
        self.assertIn("B1", r.metadata["memory_block_ids"])
        self.assertEqual(r.metadata["memory_tool_calls"], 1)
        self.assertEqual(r.action.kw["command"], "echo COMPLETE")
        self.assertIn("MEMORY TOOLS", calls[0][0]["content"])  # tools advertised in the system prompt
        self.assertIn("[BELIEF B1", calls[-1][-1]["content"])  # pulled result fed back
        s.observe(O("Submission PASSED (eval status: completed).", True))
        roles = [t["role"] for t in s.store.read_episode_trace(2)]
        self.assertIn("memory_query#1", roles)
        self.assertIn("memory_result#1", roles)
        art = s.get_run_artifacts()
        L = BL.BeliefLayer.from_dict(art["belief_layer"])
        self.assertFalse([e for e in L.events if e["cause"] == "outcome"])  # R10b: no adjudication at all
        logged = [e for e in L.events if e["event"] == "outcome_logged"]
        self.assertEqual([(e["episode"], e["verdict"]) for e in logged], [(2, "passed")])  # delivered at ep2
        self.assertTrue(logged[0]["pin"].startswith("sha256:"))
        self.assertEqual(art["memory_episodes_with_calls"], 1)
        self.assertTrue(L.beliefs["B1"].anchors[0]["quote_verified"])

    def test_patch_preserves_constructor_signature(self):
        import inspect
        mod, _ = _fake_upstream([], lambda: "{}")
        before = str(inspect.signature(mod.SmashCLSystem.__init__))
        smash_cl_patch.patch_system_class(mod.SmashCLSystem, mod)
        self.assertEqual(str(inspect.signature(mod.SmashCLSystem.__init__)), before)  # CLI flags derive from it

    def test_stateless_baseline_gets_no_tools(self):
        mod, calls = _fake_upstream([_FakeAction(command="MEMORY recent")], lambda: "{}")
        smash_cl_patch.patch_system_class(mod.SmashCLSystem, mod)
        s = mod.SmashCLSystem(stateless=True)
        r = s.respond(types.SimpleNamespace(prompt="p", instance_id="i", instance_index=0))
        self.assertEqual(r.metadata["memory_tool_calls"], 0)
        self.assertNotIn("MEMORY TOOLS", calls[0][0]["content"])


class TestR10MinimalBeyondRetrieval(unittest.TestCase):
    """R10b (Fable R9 §2.4 / Next 1b): log-only outcome binder, MEMORY sql + MEMORY note, push <= 2,000 chars.
    The first two tests are the two $0 regression fixtures from r9-fable-essence-audit.md; both fail on R8c code."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.td.cleanup()

    def _tools(self, store, L, ep=None, turn=0):
        return BL.MemoryTools(store, L, pin_fn=lambda: (ep, turn))

    # -- fixture 1 (R9 §4 1b): "one failed episode changes no belief's status" --------------------
    def test_fixture_one_failed_episode_changes_no_belief_status(self):
        repo = "Repository: jd/tenacity issue: "
        store, eps = _store_with(self.td.name, [
            [(repo + "retry statistics", "grep -rn statistics tenacity/__init__.py", "120: self.statistics = {}")],
            [(repo + "wait_random_exponential bounds", "pytest tests/test_tenacity.py -q", "1 failed")],
        ], outcomes={1: {"summary": "Submission FAILED (eval status: completed)."}})
        L = BL.BeliefLayer()
        ev1 = store.episode_transcript_text(eps[0])
        bids = [L.admit(t, regime="jd/tenacity", episode=eps[0], evidence_text=ev1) for t in (
            "jd/tenacity core logic lives in tenacity/__init__.py",
            "jd/tenacity tests run with pytest tests/test_tenacity.py -q",
            "jd/tenacity retry statistics live on self.statistics in tenacity/__init__.py")]
        self.assertTrue(all(bids) and all(L.beliefs[b].keys for b in bids))  # key-matched to the repo
        before = {b: L.base_status(b) for b in bids}
        ctx = BL.entity_keys(repo + "wait_random_exponential bounds")
        # all three delivered in the failed same-repo episode; one even cited by the agent
        evs = BL.bind_outcome(L, delivered=set(bids), cited={bids[0]}, polarity=-1, basis="feedback_text",
                              episode=eps[1], pin="sha256:fb", ctx_keys=ctx)
        self.assertEqual(len(evs), 3)
        self.assertTrue(all(e["event"] == "outcome_logged" and e["verdict"] == "failed" for e in evs))
        self.assertEqual({b: L.base_status(b) for b in bids}, before)
        self.assertEqual(set(before.values()), {"active"})
        self.assertFalse([e for e in L.events if e["event"] in ("support", "contra")])
        self.assertEqual([L.counts(b)["outcome_contra_eps"] for b in bids], [0, 0, 0])
        # the next same-repo instance still sees all three as active; nothing moves to a "do NOT reuse" section
        fr = L.frontier(BL.entity_keys(repo + "next issue"))
        self.assertEqual(sorted(n["node_id"] for n in fr["hypotheses"]), sorted(bids))
        self.assertEqual(fr["falsified"], [])
        block, ids = BL.render_index_block(store, L, query=repo + "retry statistics again")
        self.assertNotIn("falsified", block)
        self.assertNotIn("do NOT reuse", block)
        self.assertIn("(0 passed, 1 failed by final feedback)", block)
        # the log is readable by the agent, and a later pass flips nothing back
        out = self._tools(store, L).sql("SELECT belief_id, event, detail FROM belief_events WHERE event='outcome_logged'")
        self.assertIn('"verdict": "failed"', out)
        BL.bind_outcome(L, set(bids), set(), +1, "feedback_text", eps[1] + 1, "sha256:fb2", ctx)
        self.assertEqual({b: L.base_status(b) for b in bids}, before)
        store.close()

    # -- fixture 2 (R9 §4 1b): regime return with the real CL-Bench opponent names ------------------
    def test_fixture_regime_return_with_plain_opponent_names(self):
        # the real poker prompts say "You are now playing against Adam" (task.py:772); no code key exists
        for name in ("Adam", "Alex", "Tom"):
            self.assertEqual(BL.entity_keys(f"You are now playing against {name}."), frozenset())
        store, eps = _store_with(self.td.name, [
            [("You are now playing against Adam.", "bet river (bluff)", "Adam folds. You win 40 chips.")],
            [("You are now playing against Tom.", "bet river (bluff)", "Tom calls. You lose 40 chips.")],
            [("You are now playing against Alex.", "check", "Alex checks. Split pot.")],
        ], outcomes={0: {"summary": "won 40"}, 1: {"summary": "lost 40"}, 2: {"summary": "split"}})
        L = BL.BeliefLayer()
        b1 = L.admit("Adam folds to river bets: bluff the river", regime="vs Adam", episode=eps[0],
                     evidence_text=store.episode_transcript_text(eps[0]))
        b2 = L.admit("Tom calls every river: never bluff", regime="vs Tom", episode=eps[1],
                     evidence_text=store.episode_transcript_text(eps[1]))
        L.add_link("supersedes", b2, b1, episode=eps[1])  # an over-general LLM assertion (labelled agent_assertion)
        # the agent's own notes, written in-loop and pinned by code
        self.assertIn("saved note as N1", self._tools(store, L, eps[0], 0).note("vs Adam: river bluffs worked"))
        self.assertIn("saved note as N2", self._tools(store, L, eps[1], 0).note("vs Tom: river bluffs lose, he always calls"))
        # B1 was cited in the failed Tom episode: R8c would have falsified it here; R10b only logs
        BL.bind_outcome(L, delivered={b1, b2}, cited={b1}, polarity=-1, basis="feedback_text",
                        episode=eps[1], pin="sha256:tom", ctx_keys=frozenset())
        self.assertFalse([e for e in L.events if e["event"] == "contra"])
        self.assertNotEqual(L.base_status(b1), "falsified")
        # Adam returns. Code does not decide the regime; it makes sure the model can see and query everything.
        prompt = "You are now playing against Adam."
        block, ids = BL.render_index_block(store, L, query=prompt, now_episode=3)
        self.assertLessEqual(len(block), BL.PUSH_MAX_CHARS)
        self.assertIn("vs Adam: river bluffs worked", block)
        self.assertIn("vs Tom: river bluffs lose", block)
        self.assertIn(b1, ids)  # FTS on "Adam" puts B1 in the push although it is labelled superseded
        tools = self._tools(store, L)
        out = tools.sql("SELECT b.belief_id, b.status, b.regime, l.src AS displaced_by, l.author FROM beliefs b "
                        "LEFT JOIN belief_links l ON l.dst = b.belief_id WHERE b.regime LIKE '%Adam%'")
        self.assertIn(f"{b1} | superseded | vs Adam | {b2} | reflector", out)  # shown WITH its displacement
        self.assertIn("N1 ", "N" + tools.sql("SELECT note_id, text FROM notes WHERE text LIKE '%Adam%'").splitlines()[1])
        ev = tools.sql("SELECT DISTINCT t.episode_id FROM turns_fts JOIN turns t ON t.turn_id = turns_fts.rowid "
                       "WHERE turns_fts MATCH 'Adam'")
        self.assertEqual(ev.splitlines()[1], str(eps[0]))  # verbatim Adam evidence is one query away
        store.close()

    def test_memory_sql_is_read_only_and_expressive(self):
        store, eps = _store_with(self.td.name, [[(f"q{i} parse_row", f"a{i}", f"f{i}") for i in range(25)]])
        L = BL.BeliefLayer()
        L.admit("acme/widgets parse_row is in io.py", regime="acme/widgets", episode=eps[0],
                evidence_text=store.episode_transcript_text(eps[0]))
        tools = self._tools(store, L, eps[0], 0)
        tools.note("first note")
        snap = lambda: (store.query_episode_stats(), store.read_notes(), json.dumps(L.to_dict(), sort_keys=True))
        before = snap()
        self.assertEqual(tools.sql("SELECT count(*) AS n FROM turns").splitlines(), ["n", "75", "(1 row(s))"])
        self.assertIn("| 75", tools.sql("WITH x AS (SELECT * FROM turns) SELECT 'n', count(*) FROM x"))
        self.assertIn("more rows exist", tools.sql("SELECT turn_id, content FROM turns"))
        self.assertIn("B1 | active", tools.sql("SELECT belief_id, status FROM beliefs"))
        self.assertIn("first note", tools.dispatch("MEMORY sql\nSELECT text\nFROM notes;"))
        for bad in ("INSERT INTO notes(episode_id, turn_index, ts, text, sha256, pin) VALUES(1,1,1,'x','x','x')",
                    "UPDATE turns SET content='x'", "DELETE FROM turns", "DROP TABLE turns", "CREATE TABLE t(x)",
                    "ATTACH DATABASE ':memory:' AS y", "PRAGMA query_only=OFF", "SELECT 1; DROP TABLE turns",
                    "WITH x AS (SELECT 1) DELETE FROM turns", "WITH x AS (SELECT 1) INSERT INTO beliefs SELECT * FROM beliefs",
                    "SELECT load_extension('/tmp/x')", "VACUUM", "REPLACE INTO notes VALUES(1)"):
            out = tools.sql(bad)
            self.assertTrue(out.startswith(("(sql refused", "(sql error")), (bad, out))
        t0 = time.time()
        out = tools.sql("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c")
        self.assertTrue(out.startswith("(sql error"), out)  # VM step budget interrupts runaway queries
        self.assertLess(time.time() - t0, 10)
        self.assertEqual(snap(), before)
        self.assertTrue(store.verify_integrity())
        self.assertIn("episode_id", tools.sql("SELECT name FROM pragma_table_info('turns')"))  # schema discovery
        self.assertTrue(tools.sql("SELECT * FROM pragma_writable_schema").startswith("(sql error"))
        self.assertLessEqual(len(tools.sql("SELECT content FROM turns, turns AS t2")), BL.MemoryTools.MAX_OUT)
        store.close()

    def test_note_is_append_only_and_code_pinned(self):
        import sqlite3
        store, eps = _store_with(self.td.name, [[("q", "a", "f")]])
        L = BL.BeliefLayer()
        self.assertIn("refused", BL.MemoryTools(store, L).note("no pin_fn"))
        self.assertIn("refused", self._tools(store, L, None).note("no open episode"))
        tools = self._tools(store, L, eps[0], 3)
        self.assertIn("refused", tools.note("   "))
        out = tools.dispatch("MEMORY note tests live in tests/ pin=sha256:deadbeef")
        self.assertIn("saved note as N1", out)
        n1 = store.read_notes()[0]
        self.assertEqual(n1["pin"], "sha256:" + smash_cl.sha256_text(store.episode_transcript_text(eps[0])))
        self.assertEqual((n1["episode_id"], n1["turn_index"]), (eps[0], 3))
        self.assertEqual(n1["sha256"], smash_cl.sha256_text(n1["text"]))  # the model's fake pin stays plain text
        self.assertIn("refused", tools.dispatch("MEMORY retire N99 wrong"))
        self.assertIn("retirement of N1 as N2", tools.dispatch("MEMORY retire N1 tests moved to test/"))
        notes = store.read_notes()
        self.assertEqual([(n["note_id"], n["retires"]) for n in notes], [(1, None), (2, 1)])  # both kept
        for stmt in ("UPDATE notes SET text='x'", "DELETE FROM notes"):
            with self.assertRaises(sqlite3.DatabaseError):
                store._conn.execute(stmt)
        self.assertNotIn("tests live in tests/", tools.episode(eps[0]))  # notes never enter the EVIDENCE channel
        block, ids = BL.render_index_block(store, L)
        line = [l for l in block.splitlines() if l.startswith("n N1 ")][0]
        self.assertIn("[RETIRED by N2: tests moved to test/]", line)  # retirement shown with the note it retires
        self.assertEqual(ids, ["N1"])
        self.assertEqual(tools.verbs, {"note": 1, "retire": 2})
        store.close()

    def test_slim_push_is_at_most_2000_chars_whole_lines(self):
        store, eps = _store_with(self.td.name, [[(f"Repository: acme/widgets issue {i}", "ls", "Submission PASSED")]
                                                for i in range(10)])
        L = BL.BeliefLayer()
        for i in range(20):
            L.admit(f"belief {i} " + "z" * 150, regime="acme/widgets", episode=eps[i % 10],
                    evidence_text=store.episode_transcript_text(eps[i % 10]))
        tools = self._tools(store, L, eps[-1], 0)
        for i in range(30):
            tools.note(f"note {i} " + "w" * 200)
        for cap in (6000, 2000, 900, 500):
            block, ids = BL.render_index_block(store, L, query="acme/widgets issue", max_chars=cap)
            self.assertLessEqual(len(block), min(cap, BL.PUSH_MAX_CHARS))
            lines = block.splitlines()
            self.assertEqual((lines[0], lines[-1]), (BL._IDX_HEADER, BL._IDX_FOOTER))
            self.assertTrue(lines[-2].startswith("MEMORY sql tables:"))
            for ln in lines:
                self.assertTrue(ln.startswith(("===", "--", "Experience:", "MEMORY sql", "n N", "# ep", "* B")), ln[:40])
        block, ids = BL.render_index_block(store, L, query="acme/widgets issue", max_chars=6000)
        self.assertEqual(ids[0], "N30")  # newest note first
        self.assertNotIn("N1", ids)
        self.assertIn("30 notes by you", block)
        store.close()

    def test_patch_end_to_end_note_then_slim_push(self):
        replies = [
            _FakeAction(thought="remember", command="MEMORY note acme/widgets: io code is in src/acme_widgets/io.py"),
            _FakeAction(thought="look", command="cat src/acme_widgets/io.py"),
            _FakeAction(thought="done", command="echo COMPLETE"),
            _FakeAction(thought="recall", command="MEMORY sql SELECT note_id, text FROM notes"),
            _FakeAction(thought="act", command="echo COMPLETE"),
        ]
        mod, calls = _fake_upstream(replies, lambda: "{}")
        smash_cl_patch.patch_system_class(mod.SmashCLSystem, mod)
        s = mod.SmashCLSystem()
        self.assertEqual(s.memory_char_budget, 2000)  # 6,000 requested -> clamped to the slim push
        Q = lambda i, p: types.SimpleNamespace(prompt=p, instance_id=f"i{i}", instance_index=i)
        O = lambda c, done: types.SimpleNamespace(content=c, instance_complete=done, metadata={})
        p = "Repository: acme/widgets issue: crash in parse_row"
        r = s.respond(Q(0, p)); s.observe(O("ok", False))
        self.assertEqual(r.metadata["memory_tool_calls"], 1)
        s.respond(Q(0, p)); s.observe(O("Submission FAILED (eval status: completed).", True))
        r = s.respond(Q(1, p + " again"))
        self.assertLessEqual(r.metadata["memory_block_len"], 2000)
        self.assertIn("N1", r.metadata["memory_block_ids"])
        self.assertIn("n N1 [ep1]: acme/widgets: io code is in src/acme_widgets/io.py", calls[3][1]["content"])
        self.assertIn("src/acme_widgets/io.py", calls[-1][-1]["content"])  # sql result fed back
        s.observe(O("Submission PASSED (eval status: completed).", True))
        art = s.get_run_artifacts()
        self.assertEqual(art["memory_verbs_total"], {"note": 1, "sql": 1})
        self.assertEqual([o["memory_verbs"] for o in art["outcome_log"]], [{"note": 1}, {"sql": 1}])
        self.assertEqual(art["outcome_log"][1]["delivered_notes"], ["N1"])
        self.assertEqual(len(art["notes"]), 1)
        self.assertTrue(art["notes"][0]["pin"].startswith("sha256:"))
        self.assertFalse([e for e in art["belief_layer"]["events"] if e["cause"] == "outcome"])
        self.assertEqual(art["push_max_chars"], 2000)



# ===========================================================================
# R12b (Fable R11 Move 1): verbatim last-episode push, same environment, no reflector
# ===========================================================================

import smash_cl_last_ep as LE


def _ep(store, iid, idx, turns, close=True, outcome=None):
    ep = store.open_episode(iid, idx)
    for t, (q, a, f) in enumerate(turns):
        store.append_turn(ep, t, "query", q)
        store.append_turn(ep, t, "action", a)
        store.append_turn(ep, t, "feedback", f)
    if close:
        store.close_episode(ep, outcome or {"summary": "Submission PASSED (eval status: completed)."})
    return ep


def _act(thought, cmd):
    return json.dumps({"thought": thought, "command": cmd})


class TestR12LastEpisodePush(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.store = EpisodeStore(Path(self.td.name) / "m0.db")

    def tearDown(self):
        self.store.close()
        self.td.cleanup()

    def test_env_key(self):
        self.assertEqual(LE.env_key("jd__tenacity-614"), "jd__tenacity")
        self.assertEqual(LE.env_key("jazzband__tablib-534"), "jazzband__tablib")
        self.assertEqual(LE.env_key(None, "x\nRepository: jd/tenacity\nWhat's next?"), "jd__tenacity")
        self.assertEqual(LE.env_key(None, "no repo here"), "__default__")
        self.assertEqual(LE.env_key("plain"), "plain")

    def test_same_repo_selection_is_recency_within_env(self):
        t = [("q", _act("a", "ls"), "ok")]
        e1 = _ep(self.store, "jazzband__tablib-534", 0, t)
        e2 = _ep(self.store, "jd__tenacity-597", 1, t)
        e3 = _ep(self.store, "jazzband__tablib-540", 2, t)
        e4 = _ep(self.store, "jd__tenacity-603", 3, t, close=False)  # open: never selected
        self.assertEqual(LE.select_last_episode(self.store, "jazzband__tablib")["episode_id"], e3)
        self.assertEqual(LE.select_last_episode(self.store, "jd__tenacity")["episode_id"], e2)
        self.assertEqual(LE.select_last_episode(self.store, "jazzband__tablib", exclude_episode=e3)["episode_id"], e1)
        self.assertIsNone(LE.select_last_episode(self.store, "psf__requests"))
        self.assertNotIn(e4, [e1, e2, e3])
        # a newer episode of ANOTHER repo never displaces the same-repo one (no cross-env leakage)
        _ep(self.store, "jd__tenacity-604", 4, t)
        src = LE.select_last_episode(self.store, "jazzband__tablib")
        self.assertEqual((src["episode_id"], src["instance_id"]), (e3, "jazzband__tablib-540"))

    def test_verbatim_and_pinned_to_m0(self):
        big = "HEAD-" + "x" * 5000 + "-TAIL"
        cmd = "cd /testbed && python - <<'PY'\n" + "y = 1\n" * 300 + "PY"  # 1,800+ chars: never clipped
        turns = [("=== Brief ===\nRepository: jazzband/tablib\nissue: crash", _act("orient", "cd /testbed && ls"), "src tests"),
                 ("Repository: jazzband/tablib\nWhat's your next command?", _act("read", "nl -ba src/tablib/core.py"), big),
                 ("Repository: jazzband/tablib\nWhat's your next command?", _act("edit", cmd), "<returncode>0</returncode>"),
                 ("Repository: jazzband/tablib\nWhat's your next command?", _act("test", "python -m pytest -q tests/test_tablib.py"), "12 passed")]
        ep = _ep(self.store, "jazzband__tablib-534", 0, turns)
        before = self.store.episode_transcript_text(ep)
        block, meta = LE.render_last_episode(self.store, LE.select_last_episode(self.store, "jazzband__tablib"))
        trace = self.store.read_episode_trace(ep)
        for r in trace:
            if r["role"] == "action" or len(r["content"]) <= LE.DEFAULT_TURN_CAP:
                self.assertIn(f"[turn {r['turn_index']} {r['role']}] {r['content']}", block)  # byte-for-byte
        self.assertIn(_act("edit", cmd), block)  # the 1,800+-char action JSON is never clipped
        self.assertEqual(meta["clips"], 1)
        big_row = next(r for r in trace if r["content"] == big)
        self.assertEqual(big_row["sha256"], smash_cl.sha256_text(big))
        m = re.search(r"\[turn 1 feedback\] (.*?)\n…\[clipped (\d+) of (\d+) chars; full turn sha256:([0-9a-f]{64})\]…\n(.*?)\n\[turn 2",
                      block, re.S)
        self.assertIsNotNone(m)
        head, omitted, total, pin, tail = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5)
        self.assertEqual(pin, big_row["sha256"])  # clip pinned to the full stored M0 turn
        self.assertTrue(big.startswith(head) and big.endswith(tail))  # exact head / tail slices
        self.assertEqual(len(head) + omitted + len(tail), total)
        self.assertEqual(total, len(big))
        self.assertEqual(meta["transcript_sha256"], smash_cl.sha256_text(before))
        self.assertIn(f"M0 transcript sha256:{meta['transcript_sha256']}", block)
        self.assertEqual(self.store.episode_transcript_text(ep), before)  # read-only on M0
        self.assertTrue(self.store.verify_integrity())
        self.assertEqual(LE.render_last_episode(self.store, LE.select_last_episode(self.store, "jazzband__tablib"))[0],
                         block)  # deterministic
        self.assertNotIn("BELIEF", block)
        self.assertNotIn("MEMORY", block)

    def test_token_bound_holds_for_any_episode_size(self):
        turns = [(f"Repository: jd/tenacity\nstep {i}", _act(f"t{i}", f"grep -rn retry_{i} tenacity/ | head -{i}"),
                  f"out{i}:" + "z" * (3000 + 97 * i)) for i in range(60)]
        turns.append(("Repository: jd/tenacity\nlast", _act("giant", "echo " + "w" * 30000), "done"))
        _ep(self.store, "jd__tenacity-597", 0, turns)
        src = LE.select_last_episode(self.store, "jd__tenacity")
        for budget in (LE.DEFAULT_MAX_CHARS, 12000, 4000, 1500):
            block, meta = LE.render_last_episode(self.store, src, max_chars=budget)
            self.assertLessEqual(len(block), budget)
            self.assertEqual(meta["block_len"], len(block))
            self.assertLessEqual(meta["block_tokens_upper"], budget / LE.CHARS_PER_TOKEN_FLOOR + 1)
            self.assertTrue(block.startswith(LE.HEADER))
            self.assertTrue(block.rstrip().endswith(LE.FOOTER))
            self.assertTrue(meta["omitted_lines"] > 0 or meta["hard_cut"])
            if meta["omitted_lines"] and not meta["hard_cut"]:
                self.assertRegex(block, r"middle turn line\(s\) omitted for the push budget; span sha256:[0-9a-f]{64}")
        # a small episode is never clipped or truncated at the default budget
        self.store2 = EpisodeStore(Path(self.td.name) / "m0b.db")
        _ep(self.store2, "jd__tenacity-603", 0, turns[:3])
        b2, m2 = LE.render_last_episode(self.store2, LE.select_last_episode(self.store2, "jd__tenacity"))
        self.assertEqual((m2["omitted_lines"], m2["hard_cut"]), (0, False))
        self.store2.close()
        # default push stays within Fable's 12K-token disclosure budget (R11 Move 1), conservatively counted
        self.assertLessEqual(LE.DEFAULT_MAX_CHARS / LE.CHARS_PER_TOKEN_FLOOR, 12_000)
        # gate arithmetic: the push component at ICL's own R10b rollout step count (152) is <= 10% of ICL's 11.52M
        self.assertLessEqual((LE.DEFAULT_MAX_CHARS / LE.CHARS_PER_TOKEN_FLOOR) * 152, 0.10 * 11_519_748)

    def test_patch_end_to_end_same_repo_push_no_reflector_no_tools(self):
        replies = [_FakeAction(thought="orient", command="cd /testbed && ls"),
                   _FakeAction(thought="done", command="echo COMPLETE_TABLIB_1"),
                   _FakeAction(thought="t", command="echo COMPLETE_TENACITY_1"),
                   _FakeAction(thought="u", command="echo COMPLETE_TABLIB_2"),
                   _FakeAction(thought="v", command="echo COMPLETE_TENACITY_2")]

        def no_reflector():
            raise AssertionError("no reflector call is allowed in last_ep mode")

        mod, calls = _fake_upstream(replies, no_reflector)
        LE.patch_system_class(mod.SmashCLSystem, mod)
        LE.patch_system_class(mod.SmashCLSystem, mod)  # idempotent
        s = mod.SmashCLSystem()
        self.assertFalse(s.reflect_enabled)
        Q = lambda iid, i, p: types.SimpleNamespace(prompt=p, instance_id=iid, instance_index=i)
        O = lambda c, done: types.SimpleNamespace(content=c, instance_complete=done, metadata={})
        tab, ten = "Repository: jazzband/tablib\nissue", "Repository: jd/tenacity\nissue"
        r = s.respond(Q("jazzband__tablib-534", 0, tab)); s.observe(O("/testbed listing", False))
        self.assertEqual(r.metadata["memory_block_len"], 0)  # first instance: nothing to push
        s.respond(Q("jazzband__tablib-534", 0, tab)); s.observe(O("Submission PASSED", True))
        r = s.respond(Q("jd__tenacity-597", 1, ten)); s.observe(O("Submission PASSED", True))
        self.assertEqual(r.metadata["memory_block_len"], 0)  # other repo's episode is never pushed
        r = s.respond(Q("jazzband__tablib-540", 2, tab + " 2"))
        first_user = calls[-1][1]["content"]
        self.assertTrue(first_user.startswith(LE.HEADER))
        self.assertIn('"command": "cd /testbed && ls"', first_user)
        self.assertIn("COMPLETE_TABLIB_1", first_user)
        self.assertNotIn("COMPLETE_TENACITY_1", first_user)
        self.assertEqual(r.metadata["last_ep_source"], 1)
        s.observe(O("Submission PASSED", True))
        r = s.respond(Q("jd__tenacity-603", 3, ten + " 2"))
        self.assertIn("COMPLETE_TENACITY_1", calls[-1][1]["content"])
        self.assertNotIn("COMPLETE_TABLIB", calls[-1][1]["content"])
        s.observe(O("Submission PASSED", True))
        for c in calls:
            self.assertEqual(c[0]["content"], LE.SYSTEM_PROMPT)  # no MEMORY TOOLS help, no belief schema
        for w in ("MEMORY", "hypothes", "pitfall", "BELIEF"):
            self.assertNotIn(w, LE.SYSTEM_PROMPT)
        art = s.get_run_artifacts()
        self.assertEqual(art["artifact_type"], "smash_cl_last_ep_r12")
        self.assertEqual([b["source_episode"] for b in art["block_log"]], [None, None, 1, 2])
        self.assertEqual(art["last_ep_config"]["reflector"], False)
        self.assertEqual(s._reflect_futures, [])

    def test_stateless_baseline_gets_no_push(self):
        mod, calls = _fake_upstream([_FakeAction(command="ls"), _FakeAction(command="ls")], lambda: "{}")
        LE.patch_system_class(mod.SmashCLSystem, mod)
        s = mod.SmashCLSystem(stateless=True)
        _ep(s.store, "jazzband__tablib-534", 0, [("q", _act("a", "ls"), "ok")])
        r = s.respond(types.SimpleNamespace(prompt="Repository: jazzband/tablib", instance_id="jazzband__tablib-540",
                                            instance_index=1))
        self.assertEqual(r.metadata["memory_block_len"], 0)

    def test_dispatcher_installs_last_ep_patch_only(self):
        import inspect
        mod, _ = _fake_upstream([], lambda: "{}")
        before = str(inspect.signature(mod.SmashCLSystem.__init__))
        old = os.environ.get(LE.MODE_ENV)
        sys.modules[smash_cl_patch.SYSTEM_MODULE] = mod
        try:
            os.environ[LE.MODE_ENV] = LE.MODE
            self.assertTrue(smash_cl_patch.install_import_hook())
        finally:
            sys.modules.pop(smash_cl_patch.SYSTEM_MODULE, None)
            if old is None:
                os.environ.pop(LE.MODE_ENV, None)
            else:
                os.environ[LE.MODE_ENV] = old
        self.assertTrue(getattr(mod.SmashCLSystem, "_smash_last_ep_patched", False))
        self.assertFalse(getattr(mod.SmashCLSystem, "_smash_b_patched", False))
        self.assertEqual(str(inspect.signature(mod.SmashCLSystem.__init__)), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
