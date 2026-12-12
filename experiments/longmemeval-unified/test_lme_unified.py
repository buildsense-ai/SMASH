#!/usr/bin/env python3
"""Offline ($0) unit test suite for LongMemEval-S Unified Zero-Embedding SMASH."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lme_u_core as C  # noqa: E402


def _make_sample_case(
    qid: str = "test_001",
    qtype: str = "single-session-assistant",
    question: str = "What did you explain about my 300ms latency?",
    qdate: str = "2023/06/01 (Thu) 10:00",
    sessions: list[tuple[str, str, list[dict]]] | None = None,
) -> dict:
    if sessions is None:
        sessions = [
            (
                "s_b",
                "2023/05/20 (Sat) 09:00",
                [
                    {"role": "user", "content": "My API latency spiked to 300ms on Postgres.", "has_answer": False},
                    {"role": "assistant", "content": "Check connection pooling and index scans. " + ("Detail " * 2000), "has_answer": True},
                ],
            ),
            (
                "s_a",
                "2023/05/10 (Wed) 14:00",
                [
                    {"role": "user", "content": "I adopted a cat named Luna yesterday.", "has_answer": False},
                    {"role": "assistant", "content": "Congrats on adopting Luna!", "has_answer": False},
                ],
            ),
        ]
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": question,
        "question_date": qdate,
        "answer": "Connection pooling and index scans",
        "answer_session_ids": [sessions[0][0]],
        "haystack_session_ids": [s[0] for s in sessions],
        "haystack_dates": [s[1] for s in sessions],
        "haystack_sessions": [s[2] for s in sessions],
    }


class TestLongMemEvalUnified(unittest.TestCase):
    def test_01_zero_embedding_block(self) -> None:
        with self.assertRaises(C.EmbeddingBlockedError):
            C.block_embeddings("http://127.0.0.1:3425/v1/embeddings")
        with self.assertRaises(C.EmbeddingBlockedError):
            C.block_embeddings("runs/official-parity/lme_emb_3small/001be529.npz")
        with self.assertRaises(C.EmbeddingBlockedError):
            C.block_embeddings("qvecs.npz")

    def test_02_default_ledger_is_dry(self) -> None:
        self.assertTrue(C.LEDGER.dry)
        with self.assertRaises(C.DryRunCall):
            C.LEDGER.reserve({"model": C.MODEL_DS, "max_tokens": 512, "messages": [{"role": "user", "content": "hi"}]})
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "c.json"
            with self.assertRaises(C.DryRunCall):
                C.llm_call_cached(cp, {"model": C.MODEL_DS, "messages": [{"role": "user", "content": "hi"}]})

    def test_03_disallowed_model_and_pin_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "c.json"
            with self.assertRaises(ValueError):
                C.llm_call_cached(cp, {"model": "openai/text-embedding-3-small", "messages": []})
            cp.write_text(
                json.dumps({"valid": True, "content": "Yes", "model": "openai/gpt-4o-2024-11-20"}),
                encoding="utf-8",
            )
            with self.assertRaises(C.PinnedModelError):
                C.llm_call_cached(
                    cp,
                    {"model": C.MODEL_JUDGE, "messages": [{"role": "user", "content": "hi"}]},
                    pinned_suffix="gpt-4o-2024-08-06",
                )

    def test_04_ledger_cap_and_pricing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            led = C.Ledger(path=lp, cap=0.05, dry=False)
            u_ds = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "prompt_tokens_details": {"cached_tokens": 500_000}}
            self.assertAlmostEqual(led.usd(C.MODEL_DS, u_ds), 0.5 * 0.15 + 0.5 * 0.003 + 0.1 * 0.60, places=6)
            u_glm = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "prompt_tokens_details": {"cached_tokens": 500_000}}
            self.assertAlmostEqual(led.usd(C.MODEL_GLM, u_glm), 0.5 * 0.15 + 0.5 * 0.03 + 0.1 * 0.50, places=6)
            u_4o = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "prompt_tokens_details": {"cached_tokens": 500_000}}
            self.assertAlmostEqual(led.usd(C.MODEL_JUDGE, u_4o), 0.5 * 2.50 + 0.5 * 1.25 + 0.1 * 10.00, places=6)

            huge_body = {"model": C.MODEL_JUDGE, "max_tokens": 10000, "messages": [{"role": "user", "content": "x"}]}
            with self.assertRaises(C.BudgetStop):
                led.reserve(huge_body)

    def test_05_split_integrity_500(self) -> None:
        if not C.DATA_PATH.exists():
            self.skipTest("local LongMemEval dataset cache not present in CI")
        ds = C.load_dataset()
        seen, unseen = C.load_splits()
        self.assertEqual(len(seen), 254)
        self.assertEqual(len(unseen), 246)
        self.assertEqual(len(set(seen) & set(unseen)), 0)
        self.assertEqual(set(seen) | set(unseen), set(ds.keys()))

    def test_06_group_of_mapping(self) -> None:
        if not C.DATA_PATH.exists():
            self.skipTest("local LongMemEval dataset cache not present in CI")
        ds = C.load_dataset()
        seen, unseen = C.load_splits()
        counts = {}
        for q in seen + unseen:
            g = C.group_of(q, ds)
            counts[g] = counts.get(g, 0) + 1
        self.assertEqual(set(counts.keys()), set(C.GROUPS))
        self.assertEqual(counts["abstention"], 30)
        self.assertEqual(sum(counts.values()), 500)

    def test_07_chronological_sort_and_l2_spine(self) -> None:
        case = _make_sample_case()
        with C.LmeM0Store(case) as st:
            self.assertEqual(st.turns[0]["session_id"], "s_a")
            self.assertEqual(st.turns[1]["session_id"], "s_b")
            self.assertIn("[B1|2023-05-10 Wed|T0|1t]", st.l2_spine)
            self.assertIn("[B2|2023-05-20 Sat|T1|1t]", st.l2_spine)
            self.assertIn("QUESTION_DATE=2023-06-01", st.l2_spine)

    def test_08_read_receipt_zero_mid_turn_truncation_15kb(self) -> None:
        long_asst = "HEADER_START " + ("word " * 3100) + "TAIL_END_MARKER"
        self.assertGreater(C.nb(long_asst), 15_000)
        case = _make_sample_case(
            sessions=[
                ("s1", "2023/05/10 (Wed) 12:00", [{"role": "user", "content": "Explain caching"}, {"role": "assistant", "content": long_asst}]),
                ("s2", "2023/05/12 (Fri) 12:00", [{"role": "user", "content": "Second turn"}, {"role": "assistant", "content": "Short reply"}]),
            ]
        )
        with C.LmeM0Store(case) as st:
            state = {"cursors": {}, "n_cursor": 0}
            out, whole = st.read_turns([0, 1], None, state)
            self.assertIn("TAIL_END_MARKER", out)
            self.assertEqual(whole, [0, 1])
            self.assertIn("cursor=null", out)

    def test_09_read_receipt_utf8_chunking_over_48kb(self) -> None:
        huge = "开头" + ("测试文本🚀" * 5000) + "结尾标记"
        self.assertGreater(C.nb(huge), C.CHUNK_OVER)
        case = _make_sample_case(
            sessions=[("s1", "2023/05/10 (Wed) 12:00", [{"role": "user", "content": "Big payload"}, {"role": "assistant", "content": huge}])]
        )
        with C.LmeM0Store(case) as st:
            state = {"cursors": {}, "n_cursor": 0}
            p1, w1 = st.read_turns([0], None, state)
            self.assertEqual(w1, [])
            self.assertIn("chunk 1/", p1)
            m_cur = json.loads(p1.split("cursor=")[-1].rstrip("]"))
            self.assertIsNotNone(m_cur)
            acc = [p1]
            cur = m_cur
            w_final = []
            while cur:
                px, wx = st.read_turns(None, cur, state)
                acc.append(px)
                w_final.extend(wx)
                cur = json.loads(px.split("cursor=")[-1].rstrip("]"))
            self.assertEqual(w_final, [0])
            self.assertIn("结尾标记", "\n".join(acc))

    def test_10_search_m0_norm_u_and_stem_fallback(self) -> None:
        case = _make_sample_case(
            sessions=[
                ("s1", "2023/05/10 (Wed) 12:00", [{"role": "user", "content": "My latency is 300ms on cardiology service"}, {"role": "assistant", "content": "Ok"}]),
            ]
        )
        with C.LmeM0Store(case) as st:
            txt, hits = st.search_m0("300 ms cardiologist")
            self.assertIn(0, hits)
            self.assertIn("matched_in: user", txt)

    def test_11_scan_timeline_bounded(self) -> None:
        sessions = [
            (f"s{i}", f"2023/05/{1 + (i % 28):02d} (Mon) 12:00", [
                {"role": "user", "content": f"Session {i} doctor visit notes " + ("x " * 200)},
                {"role": "assistant", "content": "Noted."},
            ])
            for i in range(45)
        ]
        case = _make_sample_case(sessions=sessions)
        with C.LmeM0Store(case) as st:
            out = st.scan_timeline(1, 45, role="user", query="doctor")
            self.assertLessEqual(C.nb(out), C.SCAN_BUDGET)
            self.assertIn("[TimelineReceipt", out)

    def test_12_date_diff_exact(self) -> None:
        res = C.date_diff("2024-02-01", "2024-03-01")
        self.assertIn("29 days", res)  # 2024 leap year
        self.assertIn("1 months 0 days", res)
        rev = C.date_diff("2023-05-10", "2023-05-01")
        self.assertIn("9 days", rev)
        self.assertIn("date_b is before date_a", rev)

    def test_13_flat_packer_budget_and_neighbors(self) -> None:
        sessions = [
            ("s1", "2023/05/10 (Wed) 12:00", [
                {"role": "user", "content": "Opening context before target"},
                {"role": "assistant", "content": "Sure"},
                {"role": "user", "content": "Target unique_xylophone_token mentioned here"},
                {"role": "assistant", "content": "Answer is 42"},
                {"role": "user", "content": "Closing thanks"},
                {"role": "assistant", "content": "Welcome"},
            ])
        ]
        case = _make_sample_case(question="What about unique_xylophone_token?", sessions=sessions)
        with C.LmeM0Store(case) as st:
            ctx, sel = st.pack_flat_16k()
            self.assertLessEqual(C.nb(ctx), C.FLAT_BUDGET)
            self.assertEqual(sel, [0, 1, 2])  # hit=1 with ±1 neighbors

    def test_14_no_step0_final_guard(self) -> None:
        case = _make_sample_case()
        calls = []

        def fake_call(step, msgs, validator):
            calls.append(step)
            if step == 0:
                self.assertEqual(validator('{"action": "final", "answer": "guess"}'), "no_step0_final")
            if len(calls) == 1:
                # Even if model emits final bypassing validator, loop rejects step-0 final
                return {"content": '{"action": "final", "answer": "premature"}', "usage": {}}
            if len(calls) == 2:
                return {"content": '{"action": "read_turns", "turn_indices": [1]}', "usage": {}}
            return {"content": '{"action": "final", "mode": "direct", "answer": "Use pooling."}', "usage": {}}

        with C.LmeM0Store(case) as st:
            ans, tele = C.run_smash_pull(st, C.MODEL_DS, fake_call)
            self.assertEqual(ans, "Use pooling.")
            self.assertEqual(tele["tools"][0], "rejected_step0_final")
            self.assertIn(1, tele["delivered_turns"])

    def test_15_watchdog_verbatim_quote_verification_and_400b(self) -> None:
        case = _make_sample_case(
            sessions=[("s1", "2023/05/10 (Wed) 12:00", [{"role": "user", "content": "I have a cat named Luna and she loves tuna."}, {"role": "assistant", "content": "Cute!"}])]
        )
        with C.LmeM0Store(case) as st:
            self.assertTrue(C.verify_verbatim_quote(st, 0, "cat named Luna"))
            self.assertFalse(C.verify_verbatim_quote(st, 0, "hamster named Bob"))
            self.assertIsNone(C.format_premise_card(st, 0, "hallucinated quote", "hamster"))
            card = C.format_premise_card(st, 0, "I have a cat named Luna and she loves tuna.", "name of my hamster" + ("x" * 300))
            self.assertIsNotNone(card)
            self.assertLessEqual(C.nb(card), C.WATCHDOG_CARD_MAX_BYTES)
            self.assertIn("[PREMISE_CHECK | T0 | 2023-05-10]", card)

    def test_16_watchdog_chronology_trigger_and_silence(self) -> None:
        sessions = [
            ("s1", "2023/03/04 (Sat) 10:00", [{"role": "user", "content": "I went to a doctor appointment for my knee."}, {"role": "assistant", "content": "Ok"}]),
            ("s2", "2023/03/19 (Sun) 10:00", [{"role": "user", "content": "Another doctor appointment today for bloodwork."}, {"role": "assistant", "content": "Ok"}]),
        ]
        case = _make_sample_case(
            qtype="multi-session",
            question="How many doctor appointments did I go to in March?",
            sessions=sessions,
        )
        with C.LmeM0Store(case) as st:
            card, unread_tis = C.build_chronology_card(st, delivered_turns=[0])
            self.assertIsNotNone(card)
            self.assertLessEqual(C.nb(card), C.WATCHDOG_CARD_MAX_BYTES)
            self.assertEqual(unread_tis, [1])
            # Silent when all matching sessions were already read
            card2, unread_tis2 = C.build_chronology_card(st, delivered_turns=[0, 1])
            self.assertIsNone(card2)
            self.assertEqual(unread_tis2, [])

            def fake_rev(msgs, validator):
                raw = '{"decision": "REVISED", "mode": "direct", "answer": "2 appointments (March 4 and March 19)."}'
                self.assertIsNone(validator(raw))
                return {"content": raw, "usage": {}}

            ans, tele = C.run_watchdog_arm(
                st,
                C.MODEL_DS,
                "1 appointment",
                {"mode": "direct", "delivered_turns": [0]},
                fake_rev,
            )
            self.assertEqual(ans, "2 appointments (March 4 and March 19).")
            self.assertEqual(tele["watchdog_status"], "TRIGGERED_CHRONOLOGY")
            self.assertEqual(tele["delivered_turns"], [0, 1])

    def test_17_watchdog_silent_by_default_zero_calls(self) -> None:
        case = _make_sample_case(
            qtype="single-session-user",
            question="What is my cat's name?",
            sessions=[("s1", "2023/05/10 (Wed) 12:00", [{"role": "user", "content": "My cat Luna slept all day."}, {"role": "assistant", "content": "Sweet."}])],
        )
        called = []

        def fail_if_called(*args, **kwargs):
            called.append(True)
            raise AssertionError("Watchdog should stay silent!")

        with C.LmeM0Store(case) as st:
            ans, tele = C.run_watchdog_arm(
                st,
                C.MODEL_DS,
                "Luna",
                {"mode": "direct", "delivered_turns": [0]},
                fail_if_called,
                fail_if_called,
            )
            self.assertEqual(ans, "Luna")
            self.assertEqual(tele["watchdog_status"], "SILENT")
            self.assertEqual(tele["watchdog_card_bytes"], 0)
            self.assertEqual(called, [])

    def test_18_premise_audit_and_veto(self) -> None:
        case = _make_sample_case(
            qtype="temporal-reasoning",
            question="How many days did I spend in Hawaii and in Seattle?",
            sessions=[("s1", "2023/05/10 (Wed) 12:00", [{"role": "user", "content": "I spent 10 days in Hawaii and 5 days in NYC."}, {"role": "assistant", "content": "Nice!"}])],
        )
        with C.LmeM0Store(case) as st:
            fire, reasons = C.audit_premise_trigger(st, "15 days total", "direct")
            self.assertTrue(fire)
            self.assertTrue(any("seattle" in r for r in reasons))
            # Already abstaining draft must NOT trigger premise watchdog
            fire2, _ = C.audit_premise_trigger(st, "The conversation history does not mention Seattle.", "direct")
            self.assertFalse(fire2)

            def fake_veto(msgs, validator):
                raw = (
                    '{"verdict": "PREMISE_VETO", "confidence": "high", "turn_idx": 0, '
                    '"verbatim_quote": "I spent 10 days in Hawaii and 5 days in NYC.", '
                    '"missing_premise": "Seattle trip", '
                    '"abstain_response": "Based on the provided chat history, there is no information about a trip to Seattle."}'
                )
                self.assertIsNone(validator(raw))
                return {"content": raw, "usage": {}}

            ans, tele = C.run_watchdog_arm(
                st,
                C.MODEL_DS,
                "15 days total",
                {"mode": "direct", "delivered_turns": [0]},
                fake_veto,
            )
            self.assertEqual(tele["watchdog_status"], "TRIGGERED_PREMISE")
            self.assertEqual(tele["mode"], "abstain")
            self.assertLessEqual(tele["watchdog_card_bytes"], C.WATCHDOG_CARD_MAX_BYTES)
            self.assertIn("no information", ans)

    def test_19_go_main_sha_and_upstream_judge_prompt(self) -> None:
        import ast
        self.assertTrue(C.go_main_ok())
        up_path = C.ROOT / "runs" / "longmemeval-data" / "evaluate_qa_upstream.py"
        if not up_path.exists():
            self.skipTest("local evaluate_qa_upstream.py cache not present in CI")
        src = up_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt")
        ns: dict = {}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<upstream>", "exec"), ns)
        up_fn = ns["get_anscheck_prompt"]
        for task in (
            "single-session-user",
            "single-session-assistant",
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
            "single-session-preference",
        ):
            self.assertEqual(
                C.get_anscheck_prompt(task, "Q?", "A", "R", abstention=False),
                up_fn(task, "Q?", "A", "R", abstention=False),
            )
        self.assertEqual(
            C.get_anscheck_prompt("single-session-user", "Q?", "E", "R", abstention=True),
            up_fn("single-session-user", "Q?", "E", "R", abstention=True),
        )


if __name__ == "__main__":
    unittest.main()
