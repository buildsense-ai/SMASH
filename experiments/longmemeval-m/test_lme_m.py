"""$0 Offline Unit & Contract Test Suite for `experiments/longmemeval-m/`.

Enforces `dry=True` ($0 spend: any live LLM call raises `DryRunCall`) and zero external embeddings.
Run with:
  python3 -m unittest -v experiments/longmemeval-m/test_lme_m.py
"""
from __future__ import annotations

import ast
import concurrent.futures
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lme_m_core as C  # noqa: E402
import lme_m_eval as E  # noqa: E402

C.LEDGER.dry = True


def _make_synthetic_lme_item(
    n_sessions: int = 8,
    qid: str = "synth_001",
    qtype: str = "knowledge-update",
    question: str = "What is my current running shoe brand and how many days since I visited Tokyo?",
    question_date: str = "2024/06/15 (Sat) 10:00",
    inject_long_ssa: bool = False,
) -> dict:
    """Build a synthetic LongMemEval-formatted item with chronological sessions and realistic turns."""
    import datetime as dt

    base = dt.datetime(2024, 1, 1, 9, 0)
    dates: list[str] = []
    sids: list[str] = []
    sessions: list[list[dict]] = []

    for i in range(n_sessions):
        cur = base + dt.timedelta(days=i)
        dates.append(cur.strftime("%Y/%m/%d (%a) %H:%M"))
        sid = f"sess_{i:04d}"
        sids.append(sid)
        if i == 1:
            u = "I bought Brooks Ghost 15 running shoes for my marathon prep and I have a cat named Luna."
            a = "Brooks Ghost 15 is a great cushioned trainer. Luna sounds adorable!"
        elif i == 2:
            u = "I just got back from visiting Tokyo on 2024-03-10 for a conference with 300ms Wi-Fi latency."
            a = "Welcome back from Tokyo! 300ms latency is noticeable on video calls."
        elif i == n_sessions - 1:
            u = "Update: I switched my running shoes to Asics Nimbus 26 last week and love the cushioning."
            a = "Asics Nimbus 26 is an excellent upgrade over Brooks Ghost 15."
        elif inject_long_ssa and i == 3:
            u = "Can you give me a detailed Python migration checklist?"
            a = ("Step detail with UTF-8 café naïve 🚀: " + ("checklist_item_alpha " * 3000)).strip()
        else:
            u = (
                f"Session {i} journal entry: reviewing detailed notes on woodworking joinery, "
                f"weekend cycling routes across the hills, organic gardening soil prep plans, "
                f"home espresso calibration logs, and weekly batch meal prep notes for session #{i}."
            )
            a = f"Sounds productive for session {i}! Let me know if you want to refine any plan."
        sessions.append([{"role": "user", "content": u}, {"role": "assistant", "content": a}])

    return {
        "question_id": qid,
        "question_type": qtype,
        "question": question,
        "question_date": question_date,
        "answer": "Asics Nimbus 26",
        "answer_session_ids": [sids[-1]],
        "haystack_dates": dates,
        "haystack_session_ids": sids,
        "haystack_sessions": sessions,
    }


class TestLmeMCoresAndGuards(unittest.TestCase):
    def test_catslog_go_sha_intact(self) -> None:
        self.assertTrue(C.go_main_ok(), f"main.go SHA mismatch: {C.go_main_sha()}")
        self.assertEqual(C.go_main_sha(), C.GO_MAIN_SHA)

    def test_zero_scale_branches_in_source(self) -> None:
        for fname in ("lme_m_core.py", "lme_m_eval.py"):
            src = (HERE / fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    for comp in [node.left, *node.comparators]:
                        if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                            self.assertNotIn(
                                comp.value.lower(),
                                {"100k", "500k", "1m", "10m", "longmemeval-s", "longmemeval-m"},
                                f"Scale branch literal {comp.value!r} in {fname}:{getattr(node, 'lineno', '?')}",
                            )

    def test_zero_embedding_block(self) -> None:
        with self.assertRaises(C.EmbeddingBlockedError):
            C.assert_no_embeddings(url="http://127.0.0.1:3425/v1/embeddings")
        with self.assertRaises(C.EmbeddingBlockedError):
            C.assert_no_embeddings(model="openai/text-embedding-3-small")
        with self.assertRaises(C.EmbeddingBlockedError):
            C.call_llm(
                {"model": "openai/text-embedding-3-small", "messages": [{"role": "user", "content": "hi"}]},
                ledger=C.Ledger(path=None, dry=False),
            )

    def test_dry_ledger_model_pins_and_flock_cap(self) -> None:
        dry_led = C.Ledger(path=None, cap=C.CODE_CAP, dry=True)
        with self.assertRaises(C.DryRunCall):
            dry_led.reserve({"model": C.DS, "messages": [{"role": "user", "content": "x"}], "max_tokens": 100})

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            live_led = C.Ledger(path=lp, cap=0.02, dry=False)
            # Disallowed model blocked
            with self.assertRaises(C.PinnedModelError):
                C.call_llm({"model": "openai/gpt-4o-mini", "messages": [], "max_tokens": 10}, ledger=live_led)
            # DS requires temperature=0
            with self.assertRaises(ValueError):
                C.call_llm(
                    {"model": C.DS, "messages": [{"role": "user", "content": "hi"}], "temperature": 0.7},
                    ledger=live_led,
                )
            # GLM requires max_tokens >= 1024
            with self.assertRaises(ValueError):
                C.call_llm(
                    {"model": C.GLM, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 512},
                    ledger=live_led,
                )
            # Judge requires temperature=0, max_tokens=10
            with self.assertRaises(ValueError):
                C.call_llm(
                    {"model": C.JUDGE, "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 20},
                    ledger=live_led,
                )

            # Concurrent cap enforcement under flock
            body = {"model": C.JUDGE, "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 10}
            # Reserve & settle enough to exceed 0.02 cap
            rows = [live_led.reserve(body) for _ in range(5)]
            for r in rows:
                live_led.settle(r, 200, {"usage": {"prompt_tokens": 1000, "completion_tokens": 100}})
            # Spend is ~5*(0.0025+0.001) = 0.0175; next reserve puts it near/over 0.02
            def _try_res():
                r = live_led.reserve({"model": C.DS, "messages": [{"role": "user", "content": "x" * 1000}], "max_tokens": 5000})
                live_led.settle(r, 200, {"usage": {"prompt_tokens": 2000, "completion_tokens": 1000}})
                return r

            with self.assertRaises(C.BudgetStop):
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    for f in [ex.submit(_try_res) for _ in range(10)]:
                        f.result()
            self.assertLessEqual(live_led.settled(), 0.02 + 1e-6)

    def test_judge_model_substitution_rejected(self) -> None:
        orig_post = C._http_post_json
        try:
            C._http_post_json = lambda url, body, timeout=180: (
                200,
                {
                    "model": "openai/gpt-4o-2024-11-20",
                    "choices": [{"message": {"content": "yes"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                },
            )
            with tempfile.TemporaryDirectory() as td:
                led = C.Ledger(path=Path(td) / "l.jsonl", cap=1.0, dry=False)
                with self.assertRaises(C.PinnedModelError):
                    C.call_llm(
                        {"model": C.JUDGE, "messages": [{"role": "user", "content": "q"}], "temperature": 0, "max_tokens": 10},
                        ledger=led,
                    )
        finally:
            C._http_post_json = orig_post

    def test_streaming_json_array_parser_chunk_boundaries(self) -> None:
        items = [
            {
                "question_id": "q1",
                "text": 'escaped \\"quote\\" and \\\\ backslash and braces {not_obj} 🚀 café',
                "nested": {"a": [1, 2, {"b": "}"}]},
            },
            {
                "question_id": "q2",
                "text": "line1\nline2\\end",
                "sessions": [[{"role": "user", "content": "你好世界 {hello}"}]],
            },
        ]
        raw_bytes = json.dumps(items, ensure_ascii=False).encode("utf-8")
        for step in (1, 2, 3, 7, 19, 64):
            chunks = [raw_bytes[i : i + step] for i in range(0, len(raw_bytes), step)]
            parsed = list(C.iter_json_array_stream(chunks))
            self.assertEqual(parsed, items, f"Mismatch at chunk size {step}")

    def test_splits_disjoint_and_stratified(self) -> None:
        if not C.S_DATA_PATH.exists():
            self.skipTest("local LongMemEval dataset cache not present in CI")
        splits = C.select_splits()
        dev15 = splits["dev_15"]
        h120 = splits["holdout_120"]
        h100 = splits["holdout_100_ids"]
        ss20 = splits["holdout_ss20_ids"]
        self.assertEqual(len(dev15), 15)
        self.assertEqual(len(h120), 120)
        self.assertEqual(len(h100), 100)
        self.assertEqual(len(ss20), 20)
        self.assertEqual(len(set(dev15)), 15)
        self.assertEqual(len(set(h120)), 120)
        self.assertTrue(set(dev15).isdisjoint(set(h120)))

        prereg = json.loads(C.PREREG_PATH.read_text(encoding="utf-8"))
        self.assertTrue(set(dev15).isdisjoint(set(prereg["unseen_ids"])))
        self.assertTrue(set(dev15).issubset(set(prereg["seen_ids"])))
        self.assertTrue(set(ss20).issubset(set(prereg["unseen_ids"])))
        self.assertEqual(
            splits["holdout_120_breakdown"],
            {
                "abstention": 18,
                "knowledge-update": 30,
                "multi-session": 22,
                "single-session-assistant": 7,
                "single-session-preference": 6,
                "single-session-user": 7,
                "temporal-reasoning": 30,
            },
        )
        # dev_15 covers all 6 question types + abstention
        self.assertEqual(set(splits["dev_15_breakdown"].keys()), set(C.QUESTION_TYPES) | {"abstention"})


class TestLmeMRuntimeAndArms(unittest.TestCase):
    def test_automatic_spine_frame_switch_96kb(self) -> None:
        small_item = _make_synthetic_lme_item(n_sessions=40)
        with E.LongMemEvalRuntime(small_item) as rt_s:
            self.assertLessEqual(rt_s.l1_bytes, E.L1_INLINE_BUDGET)
            self.assertTrue(rt_s.l1_inline)
            msgs_s, meta_s = E.step0_messages_smash_pull(rt_s)
            self.assertIn("=== L1 SESSION SPINE", msgs_s[1]["content"])
            self.assertNotIn("=== SPINE FRAME", msgs_s[1]["content"])
            self.assertTrue(meta_s["l1_inline"])

        large_item = _make_synthetic_lme_item(n_sessions=500)
        with E.LongMemEvalRuntime(large_item) as rt_m:
            self.assertGreater(rt_m.l1_bytes, E.L1_INLINE_BUDGET)
            self.assertFalse(rt_m.l1_inline)
            msgs_m, meta_m = E.step0_messages_smash_pull(rt_m)
            self.assertIn("=== SPINE FRAME", msgs_m[1]["content"])
            self.assertIn("=== QUESTION FRAME", msgs_m[1]["content"])
            self.assertNotIn("=== L1 SESSION SPINE", msgs_m[1]["content"])
            self.assertFalse(meta_m["l1_inline"])
            self.assertLessEqual(len(meta_m["spine_sessions"]), E.SPINE_FRAME_TOP)

    def test_search_m0_norm_u_and_date_filters(self) -> None:
        item = _make_synthetic_lme_item(n_sessions=12)
        with E.LongMemEvalRuntime(item) as rt:
            txt_u, hits_u = rt.search_m0("300 ms Tokyo", scope="user")
            self.assertTrue(hits_u)
            self.assertIn("Turn 2", txt_u)
            txt_df, hits_df = rt.search_m0("Nimbus", scope="user", date_from="2024-01-10", date_to="2024-01-15")
            self.assertTrue(hits_df)
            _, hits_early = rt.search_m0("Nimbus", scope="user", date_from="2024-01-01", date_to="2024-01-05")
            self.assertEqual(hits_early, [])

    def test_read_turns_atomicity_and_utf8_chunking(self) -> None:
        item = _make_synthetic_lme_item(n_sessions=6, inject_long_ssa=True)
        with E.LongMemEvalRuntime(item) as rt:
            st: dict = {}
            txt1, whole1 = rt.read_turns([3], None, st)
            self.assertEqual(whole1, [])
            self.assertIn("chunk 1/", txt1)
            self.assertIn("cursor=", txt1)
            cur = list(st["cursors"].keys())[0]
            pages = [txt1]
            while cur:
                txt_n, whole_n = rt.read_turns(None, cur, st)
                pages.append(txt_n)
                if whole_n:
                    self.assertEqual(whole_n, [3])
                    break
                cur = list(st["cursors"].keys())[0] if st.get("cursors") else None
            joined = "\n".join(pages)
            self.assertIn("café naïve 🚀", joined)
            # Verify include_session pulls full session turns
            txt_sess, whole_sess = rt.read_turns([1], None, {}, include_session=True)
            self.assertIn("Turn 1", txt_sess)
            self.assertEqual(whole_sess, [1])

    def test_scan_timeline_and_date_diff(self) -> None:
        item = _make_synthetic_lme_item(n_sessions=500)
        with E.LongMemEvalRuntime(item) as rt:
            tl = rt.scan_timeline(start_batch=1, end_batch=500, query="Brooks Asics")
            self.assertLessEqual(C.nb(tl), E.SCAN_BUDGET)
            self.assertIn("B2", tl)
            self.assertIn("B500", tl)
        dd = E.date_diff("2024-03-10", "2024-06-15")
        self.assertIn("97 days", dd)
        self.assertIn("3 months 5 days", dd)

    def test_no_step0_final_enforcement(self) -> None:
        v0 = E.make_smash_pull_validator(0)
        self.assertEqual(v0(json.dumps({"action": "final", "response": "early"})), "no_step0_final")
        self.assertIsNone(v0(json.dumps({"action": "search_m0", "query": "running shoes"})))

        item = _make_synthetic_lme_item(n_sessions=6)
        calls: list[int] = []

        def _mock_model(step, msgs, val):
            calls.append(step)
            if len(calls) == 1:
                return {"content": json.dumps({"action": "final", "response": "bad step 0"}), "usage": {}}
            if len(calls) == 2:
                return {"content": json.dumps({"action": "read_turns", "turn_indices": [5]}), "usage": {}}
            return {
                "content": json.dumps({"action": "final", "mode": "chronological_update", "response": "Asics Nimbus 26"}),
                "usage": {},
            }

        with E.LongMemEvalRuntime(item) as rt:
            ans, meta = E.answer_smash_pull(rt, _mock_model)
        self.assertEqual(ans, "Asics Nimbus 26")
        self.assertEqual(meta["tools"], ["rejected_step0_final", "read_turns"])
        self.assertEqual(meta["delivered_turns"], [5])

    def test_flat_16k_packing_and_long_ssa_clipping(self) -> None:
        item = _make_synthetic_lme_item(
            n_sessions=6,
            question="Can you give me the Python migration checklist?",
            inject_long_ssa=True,
        )
        with E.LongMemEvalRuntime(item) as rt:
            ctx, meta = E.build_flat_16k_context(rt, budget_bytes=E.FLAT_BUDGET_BYTES)
            self.assertLessEqual(meta["ctx_bytes"], E.FLAT_BUDGET_BYTES)
            self.assertTrue(meta["delivered_turns"])
            self.assertIn("checklist_item_alpha", ctx)

    def test_watchdog_silence_on_clear_single_session_hit(self) -> None:
        item = _make_synthetic_lme_item(
            n_sessions=10,
            question="What is the name of my cat?",
            qtype="single-session-user",
        )
        with E.LongMemEvalRuntime(item) as rt:
            pull_row = {"answer": "Your cat is named Luna.", "mode": "direct", "delivered_turns": [1]}
            called = False

            def _should_not_call(*args):
                nonlocal called
                called = True
                return {}

            res = E.run_watchdog_on_probe(rt, pull_row, _should_not_call)
            self.assertFalse(called)
            self.assertFalse(res["triggered"])
            self.assertEqual(res["action_taken"], "SILENT")
            self.assertEqual(res["injected_bytes"], 0)
            self.assertEqual(res["usd"], 0.0)

        # Also verify Watchdog stays silent on "new ...", "previous ... before I updated", and assistant recall
        it2 = _make_synthetic_lme_item(n_sessions=6)
        it2["haystack_sessions"][0][0]["content"] = "Moving to the new apartment took 5 hours yesterday."
        for q_silent in (
            "How long did it take to move to the new apartment?",
            "What was my previous running shoe before I updated to Asics?",
            "Going through our previous conversation about Tokyo, what did you say?",
            "Any suggestions for new running recipes?",
        ):
            it2["question"] = q_silent
            with E.LongMemEvalRuntime(it2) as rt2:
                aud2 = E.audit_watchdog_triggers(rt2, {"answer": "Some verified answer.", "mode": "direct", "delivered_turns": [1]})
                self.assertEqual(aud2["trigger"], "SILENT", f"Expected SILENT for {q_silent!r}, got {aud2}")

    def test_watchdog_omission_verbatim_quote_verified_delta_card(self) -> None:
        item = _make_synthetic_lme_item(
            n_sessions=10,
            question="What is my current running shoe brand?",
            qtype="knowledge-update",
        )
        with E.LongMemEvalRuntime(item) as rt:
            pull_row = {"answer": "Brooks Ghost 15", "mode": "direct", "delivered_turns": [1]}
            # Case A: Unverified / hallucinated quote must be dropped safely
            def _bad_quote_call(subphase, msgs, val):
                return {
                    "content": json.dumps(
                        {
                            "verdict": "EMIT_DELTA",
                            "confidence": "high",
                            "turn_idx": 9,
                            "verbatim_quote": "This exact quote does not exist anywhere in M0!",
                            "delta_summary": "Switched to Asics Nimbus 26",
                        }
                    ),
                    "usd": 0.0001,
                }

            res_bad = E.run_watchdog_on_probe(rt, pull_row, _bad_quote_call)
            self.assertEqual(res_bad["action_taken"], "SILENT_KEEP")
            self.assertFalse(res_bad["quote_verified"])
            self.assertEqual(res_bad["answer"], "Brooks Ghost 15")

            # Case B: Exact verbatim quote produces <= 400 B card and revises answer
            def _good_quote_call(subphase, msgs, val):
                if subphase == "omission":
                    return {
                        "content": json.dumps(
                            {
                                "verdict": "EMIT_DELTA",
                                "confidence": "high",
                                "turn_idx": 9,
                                "verbatim_quote": "I switched my running shoes to Asics Nimbus 26 last week",
                                "delta_summary": "Switched running shoes to Asics Nimbus 26.",
                            }
                        ),
                        "usd": 0.0001,
                    }
                return {
                    "content": json.dumps({"mode": "chronological_update", "response": "Asics Nimbus 26 (updated from Brooks Ghost 15)."}),
                    "usd": 0.0001,
                }

            res_ok = E.run_watchdog_on_probe(rt, pull_row, _good_quote_call)
            self.assertEqual(res_ok["action_taken"], "REVISED_DELTA")
            self.assertTrue(res_ok["quote_verified"])
            self.assertLessEqual(C.nb(res_ok["delta_card"]), 400)
            self.assertIn("Asics Nimbus 26", res_ok["answer"])

    def test_watchdog_premise_veto_and_keep_guard(self) -> None:
        item = _make_synthetic_lme_item(
            n_sessions=8,
            qid="synth_abs",
            qtype="single-session-user",
            question="What is the name of my hamster?",
        )
        with E.LongMemEvalRuntime(item) as rt:
            pull_row = {"answer": "Your hamster is named Luna.", "mode": "direct", "delivered_turns": [1]}
            aud = E.audit_watchdog_triggers(rt, pull_row)
            self.assertEqual(aud["trigger"], "PREMISE")

            def _veto_call(subphase, msgs, val):
                return {
                    "content": json.dumps(
                        {
                            "verdict": "ABSTAIN",
                            "confidence": "high",
                            "reason": "User only mentioned a cat named Luna, not a hamster.",
                            "response": "I do not have information about a hamster in the provided conversations (only a cat named Luna was mentioned).",
                        }
                    ),
                    "usd": 0.0001,
                }

            res = E.run_watchdog_on_probe(rt, pull_row, _veto_call)
            self.assertEqual(res["action_taken"], "VETO_ABSTAIN")
            self.assertEqual(res["mode"], "abstain")
            self.assertTrue(E.is_abstain_answer(res["answer"], res["mode"]))

    def test_official_judge_prompt_and_stats(self) -> None:
        for task in C.QUESTION_TYPES:
            p = C.get_anscheck_prompt(task, "Q?", "A", "Hyp", abstention=False)
            self.assertIn("Answer yes or no only.", p)
        p_abs = C.get_anscheck_prompt("multi-session", "Q?", "Exp", "Hyp", abstention=True)
        self.assertIn("unanswerable", p_abs)

        ci = C.wilson_ci(85, 100)
        self.assertEqual(len(ci), 2)
        self.assertLess(ci[0], 0.85)
        self.assertGreater(ci[1], 0.85)

        a = {f"q{i}": 1 if i < 9 else 0 for i in range(10)}
        b = {f"q{i}": 1 if i < 6 else 0 for i in range(10)}
        mc = C.paired_mcnemar(a, b)
        self.assertEqual(mc["first_only"], 3)
        self.assertEqual(mc["second_only"], 0)
        boot = C.paired_bootstrap_ci(a, b, B=1000, seed=42)
        self.assertEqual(boot["diff_pp"], 30.0)


if __name__ == "__main__":
    unittest.main()
