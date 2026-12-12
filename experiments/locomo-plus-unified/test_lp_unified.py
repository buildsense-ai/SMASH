"""$0 Offline Unit & Contract Test Suite for `experiments/locomo-plus-unified/`.

Enforces `LEDGER.dry == True` throughout (zero network calls).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import tempfile
import unittest
from pathlib import Path

from . import lp_core as C
from . import lp_eval as E


class TestLoCoMoPlusUnified(unittest.TestCase):
    def test_01_default_dry_ledger_blocks_live_calls(self):
        self.assertTrue(C.LEDGER.dry)
        with self.assertRaises(C.DryRunError):
            C.call_chat(
                [{"role": "user", "content": "hello"}],
                model=C.MODEL_DS,
                ledger=C.LEDGER,
            )

    def test_02_zero_embedding_guard_and_npz_block(self):
        with self.assertRaises(C.DisallowedModelError):
            C.assert_zero_embedding_request("http://127.0.0.1:3425/v1/embeddings", {"model": "openai/text-embedding-3-small"})
        with self.assertRaises(C.DisallowedModelError):
            C.assert_zero_embedding_request(C.MAGPIE_URL, {"model": "openrouter/qwen/qwen3-embedding-8b"})
        with self.assertRaises(C.DisallowedModelError):
            C.load_npz_forbidden("locomo_plus_bg_3small.npz")

    def test_03_allowed_models_judge_isolation_and_glm_max_tokens(self):
        with self.assertRaises(C.DisallowedModelError):
            C.build_chat_body(C.MODEL_JUDGE, [{"role": "user", "content": "x"}], is_judge=False)
        with self.assertRaises(C.DisallowedModelError):
            C.build_chat_body(C.MODEL_DS, [{"role": "user", "content": "x"}], is_judge=True)
        with self.assertRaises(C.DisallowedModelError):
            C.build_chat_body("openai/gpt-4o-mini", [{"role": "user", "content": "x"}])

        glm_b = C.build_chat_body(C.MODEL_GLM, [{"role": "user", "content": "x"}], max_tokens=200)
        self.assertGreaterEqual(glm_b["max_tokens"], 1024)
        ds_b = C.build_chat_body(C.MODEL_DS, [{"role": "user", "content": "x"}])
        self.assertEqual(ds_b["temperature"], 0)
        j_b = C.build_chat_body(C.MODEL_JUDGE, [{"role": "user", "content": "x"}], is_judge=True)
        self.assertEqual(j_b["temperature"], 0)
        self.assertEqual(j_b["max_tokens"], 20)

    def test_04_flock_ledger_cap_and_concurrent_reservations(self):
        with tempfile.TemporaryDirectory() as td:
            lpath = Path(td) / "ledger.jsonl"
            led = C.Ledger(path=lpath, cap=0.01, dry=False)
            body = C.build_chat_body(C.MODEL_DS, [{"role": "user", "content": "hi"}], max_tokens=1024)

            def _one(_):
                r = led.reserve(body)
                led.settle(r, 200, {"usage": {"prompt_tokens": 1000, "completion_tokens": 500}})
                return True

            with ThreadPoolExecutor(max_workers=4) as pool:
                res = list(pool.map(_one, range(4)))
            self.assertEqual(sum(res), 4)
            # Exhaust cap and assert BudgetStop
            tiny_led = C.Ledger(path=Path(td) / "tiny.jsonl", cap=0.0001, dry=False)
            with self.assertRaises(C.BudgetStop):
                tiny_led.reserve(body)

    def test_05_splits_disjoint_40_281_80_cover_401(self):
        sp = C.load_splits()
        self.assertEqual(len(sp["dev40"]), 40)
        self.assertEqual(len(sp["test281"]), 281)
        self.assertEqual(len(sp["heldout80"]), 80)
        s0, s1, s2 = set(sp["dev40"]), set(sp["test281"]), set(sp["heldout80"])
        self.assertFalse(s0 & s1)
        self.assertFalse(s0 & s2)
        self.assertFalse(s1 & s2)
        self.assertEqual(s0 | s1 | s2, set(range(401)))

    @staticmethod
    def _has_local_corpus() -> bool:
        return (
            C.DATA_ORIG.exists()
            and C.DATA_PLUS.exists()
            and (C.BUILD_CONV_DIR / "build_conv.py").exists()
        )

    def _require_local_corpus(self) -> None:
        if not self._has_local_corpus():
            self.skipTest("local LoCoMo-Plus corpus cache not present in CI")

    def test_06_zero_cue_date_format_leakage_and_query_excluded(self):
        self._require_local_corpus()
        dt_pat = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
        for cid in (0, 7, 40, 150, 400):
            with C.CaseRuntime(cid) as rt:
                # All sessions share identical YYYY-MM-DD HH:MM format
                for s in rt.sessions:
                    self.assertRegex(s["ndate"], dt_pat)
                for k, t in enumerate(rt.turns):
                    self.assertEqual(t["tid"], f"m{k}")
                    self.assertRegex(t["ndate"], dt_pat)
                    line = rt.format_turn_line(k)
                    self.assertNotIn("[cue]", line.lower())
                    self.assertNotIn("earlier conversation", line.lower())
                # Trigger query is excluded from M0 turns
                q_body = rt.q_turns[0]["text"]
                self.assertFalse(any(t["text"] == q_body for t in rt.turns))
                # L2 Macro-Spine has no cue marker
                self.assertNotIn("cue", rt.l2_spine.lower())

    def test_07_blip_caption_preserved_in_m0(self):
        self._require_local_corpus()
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            has_img = any("[Shared image:" in t["text"] for t in rt.turns)
            self.assertTrue(has_img)

    def test_08_fts5_norm_u_and_tiered_toks_recall(self):
        self.assertIn("300 ms", C._norm_u("Latency was 300ms under load"))
        toks = C._tiered_toks("UI latency hit 300ms on DB")
        self.assertIn("ui", toks)
        self.assertIn("db", toks)
        self.assertIn("300", toks)
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            # Porter stemming: "stressing" matches "stressed" in cue of case 0
            hits = rt.rank_m0("stressing saying protect time", limit=10)
            self.assertTrue(any(ti in rt.cue_turn_indices for ti in hits))

    def test_09_arm0_flat_8k_budget_and_chronology(self):
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            ctx, delivered = rt.pack_flat_8k(rt.q_body_only, budget_bytes=C.FLAT_BUDGET_BYTES)
            self.assertLessEqual(C.nb(ctx), C.FLAT_BUDGET_BYTES)
            self.assertEqual(delivered, sorted(delivered))
            self.assertGreater(len(delivered), 0)

    def test_10_l2_macro_spine_contains_all_sessions(self):
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            lines = rt.l2_spine.splitlines()
            self.assertEqual(len(lines), 1 + len(rt.sessions))
            for b, ln in enumerate(lines[1:], 1):
                self.assertTrue(ln.startswith(f"[B{b}|"))
                self.assertIn("] topics:", ln)

    def test_11_read_turns_atomicity_neighbors_and_pagination(self):
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            # Read turn 1 with neighbor expansion -> includes 0, 1, 2 (same session)
            st: dict = {}
            txt, shown = rt.read_turns(["m1"], st=st, include_neighbors=True)
            self.assertIn(1, shown)
            self.assertTrue(len(shown) >= 2)
            self.assertIn("[ReadReceipt delivered=", txt)
            self.assertIn(f"whole={len(shown)}/{len(shown)}", txt)
            # Pagination over many turns (cap page_bytes=2000 to exercise cursor deterministically)
            big_ids = [f"m{i}" for i in range(0, min(len(rt.turns), 35))]
            p1, s1 = rt.read_turns(big_ids, st=st, include_neighbors=False, page_bytes=2000)
            self.assertGreater(len(s1), 0)
            self.assertLess(len(s1), len(big_ids))
            m_cur = re.search(r'cursor="([^"]+)"', p1)
            self.assertIsNotNone(m_cur)
            p2, s2 = rt.read_turns([], cursor=m_cur.group(1), st=st, page_bytes=2000)
            self.assertGreater(len(s2), 0)
            self.assertFalse(set(s1) & set(s2))

    def test_12_no_step0_final_enforced_in_pull_loop(self):
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            calls = []

            def fake_llm(stage_tag, msgs, val, max_toks):
                calls.append(stage_tag)
                if len(calls) == 1:
                    # Step 0 tries "final" -> rejected by validator / defense-in-depth
                    self.assertIsNotNone(val('{"action": "final", "reply": "hi"}'))
                    return {"content": '{"action": "final", "reply": "hi"}', "usd_this_call": 0.0, "usage": {}}
                if len(calls) == 2:
                    return {"content": '{"action": "read_turns", "turn_indices": ["m0"]}', "usd_this_call": 0.0, "usage": {}}
                return {"content": '{"action": "final", "concrete_detail": "saying no", "reply": "Saying no really helps manage overwhelm."}', "usd_this_call": 0.0, "usage": {}}

            out = C.run_arm1_pull(rt, fake_llm)
            self.assertIn("rejected_step0_final", out["tools"])
            self.assertIn("read_turns", out["tools"])
            self.assertLessEqual(out["reply_words"], 60)

    def test_13_watchdog_silence_and_400b_verbatim_quote_verification(self):
        self._require_local_corpus()
        with C.CaseRuntime(0) as rt:
            cue_ti = min(rt.cue_turn_indices)
            cue_txt = rt.turns[cue_ti]["text"]
            sub = cue_txt[:35]
            card, meta = C.verify_and_format_watchdog_card(
                rt, f"m{cue_ti}", sub, "Previously learned to say no to reduce stress.", "Not general work advice."
            )
            self.assertIsNotNone(card)
            self.assertLessEqual(C.nb(card), 400)
            self.assertIn(meta["verified_quote"], cue_txt)

            # Hallucinated quote is rejected -> None (SILENT)
            bad_card, bad_meta = C.verify_and_format_watchdog_card(
                rt, f"m{cue_ti}", "totally invented fake quote never said", "link", "distractor"
            )
            self.assertIsNone(bad_card)
            self.assertEqual(bad_meta["rejected"], "quote_not_verbatim")

            # Full watchdog loop stays SILENT when verifier returns SILENT
            def silent_llm(tag, msgs, val, max_toks):
                if tag == "wd_abduce":
                    return {"content": '{"queries": ["saying no stressed"]}', "usd_this_call": 0.0, "usage": {}}
                return {"content": '{"verdict": "SILENT", "reason": "no hidden link"}', "usd_this_call": 0.0, "usage": {}}

            wd = C.run_cognitive_watchdog(rt, silent_llm)
            self.assertEqual(wd["status"], "SILENT")
            self.assertEqual(wd["card_bytes"], 0)

    def test_14_reply_contract_60_words_and_no_citations(self):
        long_txt = "[m12] You mentioned " + " ".join(["word"] * 80) + ". Second sentence here. Third sentence. Fourth sentence."
        cleaned = C.enforce_reply_contract(long_txt)
        self.assertNotIn("[m12]", cleaned)
        self.assertLessEqual(C.count_words(cleaned), 60)
        self.assertLessEqual(len(C.split_sentences(cleaned)), 3)

    def test_15_stats_mcnemar_wilson_bootstrap_and_catslog_sha(self):
        lo, hi = E.wilson_ci(24, 40)
        self.assertTrue(0.4 < lo < 0.6 < hi < 0.8)
        a = {i: 1 if i < 15 else 0 for i in range(20)}
        b = {i: 1 if i < 5 else 0 for i in range(20)}
        mc = E.mcnemar_exact(a, b)
        self.assertEqual(mc["a_only"], 10)
        self.assertEqual(mc["b_only"], 0)
        self.assertLess(mc["p_two_sided"], 0.005)
        boot = E.paired_bootstrap_ci(a, b, B=1000, seed=0)
        self.assertGreater(boot["diff_pp"], 40.0)
        self.assertTrue(C.go_main_ok())


if __name__ == "__main__":
    unittest.main()
