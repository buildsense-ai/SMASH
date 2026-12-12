#!/usr/bin/env python3
"""$0 Offline unit tests for LoCoMo Unified Zero-Embedding SMASH."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import locomo_u_core as U  # noqa: E402
import locomo_u_eval as E  # noqa: E402


def _make_sample_conv() -> dict:
    return {
        "sample_id": "conv-test",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1_date_time": "1:00 pm on 7 May, 2023",
            "session_1": [
                {"dia_id": "D1:1", "speaker": "Alice", "text": "Hey Bob, I ran 5km yesterday in the charity race!"},
                {"dia_id": "D1:2", "speaker": "Bob", "text": "Awesome Alice! Here is a pic.", "blip_caption": "a photo of a golden retriever wearing a medal"},
                {"dia_id": "D1:3", "speaker": "Alice", "text": "", "blip_caption": "a close up of a hand-painted ceramic mug"},
            ],
            "session_2_date_time": "3:30 pm on 14 May, 2023",
            "session_2": [
                {"dia_id": "D2:1", "speaker": "Bob", "text": "I started pottery classes and painted a bowl for my grandma."},
                {"dia_id": "D2:2", "speaker": "Alice", "text": "Cool! My latency dropped to 300ms after the upgrade."},
            ],
        },
        "qa": [],
    }


class TestZeroEmbeddingAndIntegrity(unittest.TestCase):
    def test_01_catslog_go_sha256_intact(self):
        self.assertTrue(U.go_main_ok(), f"Unexpected Go SHA-256: {U.go_main_sha()}")

    def test_02_zero_embedding_hard_block(self):
        with self.assertRaises(U.ZeroEmbeddingViolation):
            U.forbid_embedding_url("http://127.0.0.1:3425/v1/embeddings")
        with self.assertRaises(U.ZeroEmbeddingViolation):
            U.forbid_npz_load("runs/e2-m-hybrid/embeddings_cache.npz")
        core_src = (HERE / "locomo_u_core.py").read_text(encoding="utf-8")
        eval_src = (HERE / "locomo_u_eval.py").read_text(encoding="utf-8")
        for forbidden in ("import numpy", "np.load(", "locomo_emb", "embeddings_cache"):
            self.assertNotIn(forbidden, core_src)
            self.assertNotIn(forbidden, eval_src)

    def test_03_dry_ledger_default_and_cap_under_flock(self):
        with tempfile.TemporaryDirectory() as td:
            lp = pathlib.Path(td) / "ledger.jsonl"
            dry_ledger = U.SpendLedger(path=lp)
            self.assertTrue(dry_ledger.dry)
            with self.assertRaises(RuntimeError):
                dry_ledger.chat("catsco/deepseek-flash", [{"role": "user", "content": "hi"}])
            self.assertFalse(lp.exists())

            live_ledger = U.SpendLedger(path=lp, cap_usd=2.80, dry=False)
            live_ledger.record("arm1", "step0", "catsco/deepseek-flash", {
                "prompt_tokens": 1_000_000,
                "prompt_tokens_details": {"cached_tokens": 900_000},
                "completion_tokens": 100_000,
            })
            # 100k*0.15 + 900k*0.003 + 100k*0.60 = 0.015 + 0.0027 + 0.060 = 0.0777
            self.assertAlmostEqual(live_ledger.total_usd(), 0.0777, places=6)
            live_ledger.pre_dispatch_check(estimated_usd=0.01)
            with self.assertRaises(U.SpendCapExceeded):
                live_ledger.pre_dispatch_check(estimated_usd=2.75)

    def test_04_model_pricing_and_constraints(self):
        c_ds = U.cost_of_usage("catsco/deepseek-flash", {"prompt_tokens": 1_000_000, "prompt_tokens_details": {"cached_tokens": 500_000}, "completion_tokens": 1_000_000})
        self.assertAlmostEqual(c_ds, 0.075 + 0.0015 + 0.60, places=6)
        c_glm = U.cost_of_usage("zai/glm-5.3-flash", {"prompt_tokens": 1_000_000, "prompt_tokens_details": {"cached_tokens": 500_000}, "completion_tokens": 1_000_000})
        self.assertAlmostEqual(c_glm, 0.075 + 0.015 + 0.50, places=6)
        c_4o = U.cost_of_usage("openai/gpt-4o-mini-2024-07-18", {"prompt_tokens": 1_000_000, "prompt_tokens_details": {"cached_tokens": 500_000}, "completion_tokens": 1_000_000})
        self.assertAlmostEqual(c_4o, 0.075 + 0.0375 + 0.60, places=6)

        with tempfile.TemporaryDirectory() as td:
            led = U.SpendLedger(path=pathlib.Path(td) / "l.jsonl", dry=False)
            with self.assertRaises(ValueError):
                led.chat("zai/glm-5.3-flash", [{"role": "user", "content": "hi"}], max_tokens=512)
            with self.assertRaises(ValueError):
                led.chat(U.JUDGE_MODEL, [{"role": "user", "content": "hi"}], temperature=0, max_tokens=200)
            with self.assertRaises(ValueError):
                led.chat("openrouter/qwen/qwen3.8-max", [{"role": "user", "content": "hi"}])


class TestLocomoSplitsAndM0(unittest.TestCase):
    def test_05_dev5_holdout5_all10_counts(self):
        self.assertEqual(len(U.DEV5_CONVS & U.HOLDOUT5_CONVS), 0)
        if not U.LOCOMO_JSON.exists():
            self.skipTest("local LoCoMo dataset cache not present in CI")
        dev_convs, dev_items = U.load_locomo(split="dev5")
        hold_convs, hold_items = U.load_locomo(split="holdout5")
        all_convs, all_items = U.load_locomo(split="all10")
        self.assertEqual(len(dev_convs), 5)
        self.assertEqual(len(hold_convs), 5)
        self.assertEqual(len(all_convs), 10)
        self.assertEqual(sum(1 for q in dev_items if q["category"] in (1, 2, 3, 4)), 762)
        self.assertEqual(sum(1 for q in hold_items if q["category"] in (1, 2, 3, 4)), 778)
        self.assertEqual(sum(1 for q in all_items if q["category"] in (1, 2, 3, 4)), 1540)
        self.assertEqual(sum(1 for q in dev_items if q["category"] == 5), 237)
        self.assertEqual(sum(1 for q in hold_items if q["category"] == 5), 209)
        self.assertEqual(sum(1 for q in all_items if q["category"] == 5), 446)
        self.assertEqual(len(all_items), 1986)

    def test_06_blip_caption_lossless_and_searchable(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            self.assertIn("[Image: a photo of a golden retriever wearing a medal]", rt.turns[1]["text"])
            self.assertEqual(rt.turns[2]["text"], "[Image: a close up of a hand-painted ceramic mug]")
            self.assertIn("yesterday=06 May 2023", rt.turns[0]["annotated_text"])
            # Verbatim text remains exact prefix of annotated_text
            self.assertTrue(rt.turns[0]["annotated_text"].startswith(rt.turns[0]["text"]))
            txt, hits = rt.search_m0("golden retriever medal")
            self.assertIn(1, hits)
            self.assertIn("golden retriever", txt)

    def test_07_fts5_norm_u_and_date_diff(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            _, hits = rt.search_m0("300 ms latency")
            self.assertIn(4, hits)
            dd = U.date_diff("2023-05-07", "2023-05-14")
            self.assertIn("7 days = 1 weeks 0 days", dd)

    def test_08_l2_spine_and_kv_prefix_sharing(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            self.assertLessEqual(rt.l2_bytes, U.L2_MAX_BYTES)
            self.assertIn("[B1|1:00 pm on 7 May, 2023|T0..T2|3t]", rt.l2_spine)
            self.assertIn("Media:", rt.l2_spine)
            m1 = U.step0_messages(rt, "What did Alice run?")
            m2 = U.step0_messages(rt, "What did Bob paint?")
            self.assertEqual(m1[0]["content"], m2[0]["content"])
            prefix = U.SYSTEM_SMASH_PULL + "\n" + rt.l2_spine
            self.assertIn(rt.l2_spine, m1[1]["content"])
            self.assertIn(rt.l2_spine, m2[1]["content"])
            self.assertEqual(U.step0_shared_prefix_bytes(rt), U.nb(prefix) + 1)

    def test_09_flat_8k_budget_and_same_session_neighbors(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            ctx = rt.flat_context_8k("charity race", budget_bytes=U.FLAT_BUDGET_BYTES)
            self.assertLessEqual(U.nb(ctx), U.FLAT_BUDGET_BYTES)
            self.assertIn("charity race", ctx)
            self.assertIn("golden retriever", ctx)  # same-session neighbor included

    def test_10_read_receipt_turn_atomicity_and_pagination(self):
        # Build a conversation with 4 large turns (~8,000 B each) to trigger PAGE_TURNS=24,000 B pagination
        conv = _make_sample_conv()
        big_txt = "word " * 1700  # ~8500 B per turn
        conv["conversation"]["session_3_date_time"] = "9:00 am on 20 May, 2023"
        conv["conversation"]["session_3"] = [
            {"dia_id": f"D3:{i+1}", "speaker": "Alice", "text": f"Marker{i} {big_txt}"}
            for i in range(4)
        ]
        with U.LocomoRuntime(conv) as rt:
            st: dict = {}
            out1, whole1 = rt.read_turns([5, 6, 7, 8], None, st)
            self.assertEqual(whole1, [5, 6])
            self.assertIn("[ReadReceipt delivered=[5, 6] whole=2/2", out1)
            self.assertIn("pending=2", out1)
            cur = out1.split("cursor=")[1].split("]")[0]
            cur_val = json.loads(cur)
            self.assertIsNotNone(cur_val)
            out2, whole2 = rt.read_turns(None, cur_val, st)
            self.assertEqual(whole2, [7, 8])
            self.assertIn("pending=0 cursor=null", out2)
            # Invalid indices reported cleanly
            out3, whole3 = rt.read_turns([5, 999], None, st)
            self.assertEqual(whole3, [5])
            self.assertIn("invalid turn_indices ignored: [999]", out3)

    def test_11_scan_timeline_budget(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            tl = rt.scan_timeline(query="pottery")
            self.assertLessEqual(U.nb(tl), U.SCAN_BUDGET)
            self.assertIn("Session B1", tl)
            self.assertIn("Session B2", tl)


class TestWatchdogAndPullLoop(unittest.TestCase):
    def test_12_watchdog_silence_by_default(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            card, meta = U.run_watchdog(rt, "What did Alice run?", lambda msgs: {"content": '{"alert": false}', "usage": {}})
            self.assertIsNone(card)
            self.assertFalse(meta["fired"])

    def test_13_watchdog_quote_verification_and_400b_cap(self):
        conv = _make_sample_conv()
        # Add a long turn to test <= 400B clipping while maintaining exact verbatim substring
        long_quote = "I started pottery classes and painted a bowl for my grandma" + (" very carefully" * 35)
        conv["conversation"]["session_2"][0]["text"] = long_quote + "."
        with U.LocomoRuntime(conv) as rt:
            pinned = U.build_watchdog_pinned_turns(rt, "What did Alice paint for her grandpa?")
            # Reject non-verbatim quote
            bad_json = json.dumps({
                "alert": True, "kind": "speaker_swap", "turn": 3,
                "quote": "hallucinated quote not in turn", "contrast": "Bob not Alice"
            })
            c_bad, m_bad = U.verify_and_format_watchdog_card(rt, "What did Alice paint?", pinned, bad_json)
            self.assertIsNone(c_bad)
            self.assertEqual(m_bad["rejected_reason"], "quote_not_verbatim")

            # Reject speaker_swap citing queried speaker
            bad_spk = json.dumps({
                "alert": True, "kind": "speaker_swap", "turn": 0,
                "quote": "charity race", "contrast": "wrong"
            })
            if 0 in pinned:
                c_sp, m_sp = U.verify_and_format_watchdog_card(rt, "What did Alice run?", pinned, bad_spk)
                self.assertIsNone(c_sp)
                self.assertEqual(m_sp["rejected_reason"], "speaker_swap_cites_queried_speaker")

            # Valid long alert -> clipped strictly <= 400 B and quote remains verbatim substring
            good_json = json.dumps({
                "alert": True, "kind": "speaker_swap", "turn": 3,
                "quote": long_quote,
                "contrast": "Bob painted the bowl for his grandma, NOT Alice for grandpa"
            })
            c_ok, m_ok = U.verify_and_format_watchdog_card(rt, "What did Alice paint for her grandpa?", pinned, good_json)
            self.assertIsNotNone(c_ok)
            self.assertTrue(m_ok["fired"])
            self.assertLessEqual(U.nb(c_ok), 400)
            self.assertIn(m_ok["quote"], rt.turns[3]["text"])
            self.assertTrue(c_ok.startswith("SPEAKER_PREMISE_ALERT"))

    def test_14_no_step0_final_and_tool_loop(self):
        conv = _make_sample_conv()
        with U.LocomoRuntime(conv) as rt:
            calls = []

            def fake_model(step: int, msgs: list[dict]) -> dict:
                calls.append(step)
                if step == 0:
                    # Attempt premature step-0 final -> must be rejected!
                    return {"content": '{"action": "final", "mode": "direct", "response": "guessed"}', "usage": {}}
                if step == 1:
                    return {"content": '{"action": "read_turns", "turn_indices": [0, 1]}', "usage": {}}
                return {"content": '{"action": "final", "mode": "direct", "supporting_turns": [0], "response": "5km charity race"}', "usage": {}}

            ans, tele = U.answer_smash_pull(rt, "What did Alice run?", fake_model)
            self.assertEqual(ans, "5km charity race")
            self.assertEqual(calls, [0, 1, 2])
            self.assertIn("rejected_step0_final", tele["tools"])
            self.assertEqual(tele["delivered_turns"], [0, 1])
            self.assertFalse(tele["forced_final"])

    def test_15_judge_parsing_and_cat5_abstention(self):
        self.assertEqual(U.strict_parse_judge_label('{"label": "CORRECT"}'), "CORRECT")
        self.assertEqual(U.strict_parse_judge_label('```json\n{"label": "WRONG"}\n```'), "WRONG")
        self.assertIsNone(U.strict_parse_judge_label("Maybe CORRECT or WRONG"))
        self.assertTrue(U.is_cat5_abstention("No information available."))
        self.assertTrue(U.is_cat5_abstention("This was not mentioned in the chat."))
        self.assertFalse(U.is_cat5_abstention("She went to the park."))

    def test_16_stratified_holdout_slice_counts(self):
        if not U.LOCOMO_JSON.exists():
            self.skipTest("local LoCoMo dataset cache not present in CI")
        _, hold_items = U.load_locomo(split="holdout5")
        sl = E.stratified_holdout_slice(hold_items, n_c14=150, n_c5=50)
        self.assertEqual(len(sl), 200)
        self.assertEqual(sum(1 for x in sl if x["category"] in (1, 2, 3, 4)), 150)
        self.assertEqual(sum(1 for x in sl if x["category"] == 5), 50)

    def test_17_dsml_and_json_action_parser(self):
        dsml = (
            '<｜DSML｜ calls>\n<｜DSML｜ invoke name="read_turns">\n'
            '<｜DSML｜ parameter name="turn_indices" string="false">[0, 1, 2]</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="cursor" string="false">null</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n</｜DSML｜ calls>'
        )
        obj = U.parse_action_loose(dsml)
        self.assertEqual(obj, {"action": "read_turns", "turn_indices": [0, 1, 2], "cursor": None})
        jobj = U.parse_action_loose('```json\n{"action": "search_m0", "query": "charity race"}\n```')
        self.assertEqual(jobj, {"action": "search_m0", "query": "charity race"})


if __name__ == "__main__":
    unittest.main()
