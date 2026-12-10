"""$0 Offline Unit & Contract Test Suite for `experiments/beam-watchdog/`.

Written TDD-first (RED -> GREEN -> REFACTOR).
Enforces `LEDGER.dry == True` ($0 spend: any live LLM call raises `DryRunCall`).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import run_watchdog as RW
from . import watchdog_branch as WB
from . import watchdog_core as WC


def _make_synthetic_conv_and_diary() -> tuple[dict, dict]:
    """Synthetic multi-batch conversation + Layer D diary graph exercising M0-FTS5 and Watchdog triggers."""
    conv = {
        "conversation_id": "999",
        "chat": [
            [
                {
                    "id": 1,
                    "role": "user",
                    "time_anchor": "January 10, 2024",
                    "content": (
                        "I'm starting my microservices deployment on AWS EC2 and I've chosen t3.medium "
                        "instances with a monthly cap of $150. Can you review my boto3 script?"
                    ),
                },
                {
                    "id": 2,
                    "role": "assistant",
                    "content": "Your boto3 deployment script looks solid. Consider enabling CloudWatch alarms.",
                },
                {
                    "id": 3,
                    "role": "user",
                    "content": (
                        "Standing rule: whenever you mention a deployment deadline or cutoff time, "
                        "always format times in 24-hour UTC (e.g., 17:00 UTC)."
                    ),
                },
                {
                    "id": 4,
                    "role": "assistant",
                    "content": "Understood — I will format all deadlines and cutoff times in 24-hour UTC.",
                },
                {
                    "id": 5,
                    "role": "user",
                    "content": "Our dashboard API p95 latency measured 320ms under 50 concurrent users today.",
                },
                {
                    "id": 6,
                    "role": "assistant",
                    "content": "320ms p95 at 50 concurrent users is a reasonable baseline before Redis caching.",
                },
            ],
            [
                {
                    "id": 7,
                    "role": "user",
                    "time_anchor": "February 14, 2024",
                    "content": (
                        "After adding Redis pipelining on February 14, 2024, our dashboard API p95 latency "
                        "dropped to 95ms under 50 concurrent users."
                    ),
                },
                {
                    "id": 8,
                    "role": "assistant",
                    "content": "Nice improvement from 320ms down to 95ms p95 with Redis pipelining!",
                },
                {
                    "id": 9,
                    "role": "user",
                    "content": "I'm trying to configure Kong API Gateway 2.8.1 rate limiting, having trouble.",
                },
                {
                    "id": 10,
                    "role": "assistant",
                    "content": "You can use the standard declarative kong.yml rate-limiting plugin.",
                },
            ],
        ],
        "probing_questions": {
            "abstention": [
                {
                    "question": "Could you provide the specific criteria used to select AWS EC2 t3.medium instances?",
                    "rubric": ["Based on the provided chat, there is no information related to the specific criteria"],
                    "ideal_answer": (
                        "Based on the provided chat, there is no information related to the specific criteria "
                        "used to select AWS EC2 t3.medium instances."
                    ),
                    "source_chat_ids": [],
                }
            ],
            "knowledge_update": [
                {
                    "question": "What is the current dashboard API p95 latency under 50 concurrent users?",
                    "rubric": ["95ms", "previously 320ms"],
                    "ideal_answer": "95ms (improved from 320ms).",
                    "source_chat_ids": [5, 7],
                }
            ],
        },
    }
    diary = {
        "nodes": [
            {
                "nid": "d1_e0",
                "day": "2024-01-10",
                "batch_num": 1,
                "turn_indices": [0],
                "msg_ids": [1, 2],
                "tags": ["deployment", "aws"],
                "title": "AWS EC2 t3.medium initial deployment ($150/month cap)",
                "text": "[User] Chose AWS EC2 t3.medium instances with $150/month cap.",
            },
            {
                "nid": "d1_e1",
                "day": "2024-01-10",
                "batch_num": 1,
                "turn_indices": [1],
                "msg_ids": [3, 4],
                "tags": ["standing_instruction", "instruction"],
                "title": "Standing rule: format deadlines/cutoff times in 24-hour UTC",
                "text": "[User] Always format deployment deadlines or cutoff times in 24-hour UTC (e.g., 17:00 UTC).",
            },
            {
                "nid": "d1_e2",
                "day": "2024-01-10",
                "batch_num": 1,
                "turn_indices": [2],
                "msg_ids": [5, 6],
                "tags": ["performance", "metric"],
                "title": "Dashboard API p95 latency baseline 320ms at 50 concurrent users",
                "text": "[User] Dashboard API p95 latency measured 320ms under 50 concurrent users.",
            },
            {
                "nid": "d2_e0",
                "day": "2024-02-14",
                "batch_num": 2,
                "turn_indices": [3],
                "msg_ids": [7, 8],
                "tags": ["performance", "metric_update"],
                "title": "Dashboard API p95 latency reduced to 95ms via Redis pipelining",
                "text": "[User] Dashboard API p95 latency dropped from 320ms to 95ms under 50 concurrent users.",
            },
            {
                "nid": "d2_e1",
                "day": "2024-02-14",
                "batch_num": 2,
                "turn_indices": [4],
                "msg_ids": [9, 10],
                "tags": ["api_gateway"],
                "title": "Troubleshooting Kong API Gateway 2.8.1 rate limiting",
                "text": "[User] Trying to configure Kong 2.8.1 rate limiting.",
            },
        ],
        "edges": [
            {"source_nid": "d2_e0", "target_nid": "d1_e2", "kind": "corrects"},
        ],
    }
    return conv, diary


class TestWatchdogCoreInvariants(unittest.TestCase):
    def test_go_main_sha256_intact(self) -> None:
        self.assertEqual(WC.GO_MAIN_SHA, "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b")
        self.assertTrue(WC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {WC.go_main_sha()}")

    def test_default_ledger_is_dry_and_blocks_calls(self) -> None:
        self.assertTrue(WC.LEDGER.dry)
        self.assertEqual(WC.CODE_CAP, 4.20)
        self.assertEqual(WC.OWNER_CAP, 4.50)
        body = {"model": WC.GLM, "max_tokens": 1024, "messages": [{"role": "user", "content": "ping"}]}
        with self.assertRaises(WC.DryRunCall):
            WC.LEDGER.reserve(body)

    def test_ledger_flock_cap_and_parallel_condition_wait(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ledger_test.jsonl"
            led = WC.Ledger(path=p, cap=0.05, dry=False)
            led.phase = "unit"
            body = {"model": WC.DS, "max_tokens": 4096, "messages": [{"role": "user", "content": "a" * 800}]}
            # 16 threads reserving and settling small amounts under 0.05 cap must wait cleanly without overspending
            peak = [0.0]

            def worker(_i: int) -> None:
                row = led.reserve(body)
                with led.lock:
                    peak[0] = max(peak[0], led.committed())
                led.settle(row, 200, {"usage": {"prompt_tokens": 400, "completion_tokens": 100}})

            with ThreadPoolExecutor(max_workers=16) as ex:
                list(ex.map(worker, range(24)))

            self.assertLessEqual(peak[0], 0.05 + 1e-9)
            self.assertGreater(led.settled(), 0.0)
            self.assertLess(led.settled(), 0.05)

            # Exceeding cap when 0 in-flight raises BudgetStop
            huge = {"model": WC.GLM, "max_tokens": 16384, "messages": [{"role": "user", "content": "x" * 600_000}]}
            with self.assertRaises(WC.BudgetStop):
                led.reserve(huge)

    def test_virgin_and_dev_split_definitions_are_disjoint(self) -> None:
        self.assertEqual(len(WC.VIRGIN_SPLITS["100k"]), 10)
        self.assertEqual(len(WC.VIRGIN_SPLITS["500k"]), 4)
        self.assertEqual(len(WC.VIRGIN_SPLITS["1m"]), 10)
        for scale in ("100k", "500k", "1m"):
            overlap = set(WC.VIRGIN_SPLITS[scale]) & set(WC.DEV_SPLITS[scale])
            self.assertEqual(overlap, set(), f"Dev/Virgin overlap on {scale}: {overlap}")

    def test_paired_bootstrap_ci_deterministic_seed0(self) -> None:
        arm = {
            f"c{c}_{cat}_0": {"cid": str(c), "cat": cat, "off": 0.90, "item": 0.92}
            for c in range(1, 6)
            for cat in WC.CATS
        }
        base = {
            f"c{c}_{cat}_0": {"cid": str(c), "cat": cat, "off": 0.80, "item": 0.82}
            for c in range(1, 6)
            for cat in WC.CATS
        }
        r1 = WC.paired_bootstrap([(arm, base)], "item", B=1000, seed=0)
        r2 = WC.paired_bootstrap([(arm, base)], "item", B=1000, seed=0)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["diff_pp"], 10.0, places=2)
        self.assertGreater(r1["cluster_ci95"][0], 9.9)

    def test_100k_subset_conv_preparation_preserves_repr_and_all_10_cats(self) -> None:
        conv, _ = _make_synthetic_conv_and_diary()
        # Simulate beam-100k raw string probing_questions
        full_pq = {cat: conv["probing_questions"].get(cat, []) for cat in WC.CATS}
        raw_conv = {**conv, "probing_questions": repr(full_pq)}
        sub_convs, sub_ans, remap = WC.prepare_100k_subset_convs(
            [raw_conv],
            {"c999_abstention_0": "Based on the provided chat, there is no information related to criteria."},
        )
        self.assertEqual(len(sub_convs), 1)
        self.assertIsInstance(sub_convs[0]["probing_questions"], str)
        import ast

        parsed = ast.literal_eval(sub_convs[0]["probing_questions"])
        # All 10 categories must exist as keys so beam_catslog.official_score_probes pq[cat] never KeyErrors
        self.assertEqual(set(parsed.keys()), set(WC.CATS))
        self.assertEqual(len(parsed["abstention"]), 1)
        self.assertEqual(len(parsed["knowledge_update"]), 0)
        self.assertEqual(remap["c999_abstention_0"], "c999_abstention_0")
        self.assertIn("c999_abstention_0", sub_ans)

    def test_100k_partial_subset_scoring_handles_single_category_without_zero_division(self) -> None:
        conv, _ = _make_synthetic_conv_and_diary()
        probes = [p for p in WC.extract_probes([conv]) if p["category"] == "abstention"]
        bc, _ = WC._ensure_backends()
        ans = "Based on the provided chat, there is no information related to the specific criteria."
        rubric_item = probes[0]["rubric"][0]
        prompt = bc.UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
        h = WC.sha256_hex(prompt)[:24]
        with tempfile.TemporaryDirectory() as tmp:
            old_run_c, old_bc_run = WC.RUN_C, bc.RUN
            try:
                tmp_c = Path(tmp) / "catslog"
                nug_f = tmp_c / "calls" / "official_nuggets" / f"{h}.json"
                nug_f.parent.mkdir(parents=True, exist_ok=True)
                nug_f.write_text(
                    json.dumps({"valid": True, "content": '{"score": 1.0}', "attempts": [{"status": 200}]}),
                    encoding="utf-8",
                )
                WC.RUN_C = tmp_c
                bc.RUN = tmp_c
                rows = WC.score_probes("100k", [conv], probes, {"c999_abstention_0": ans})
                self.assertEqual(rows["c999_abstention_0"]["off"], 1.0)
                self.assertEqual(rows["c999_abstention_0"]["item"], 1.0)
            finally:
                WC.RUN_C = old_run_c
                bc.RUN = old_bc_run


class TestM0FTS5BaselineRuntime(unittest.TestCase):
    def test_m0_fts5_runtime_has_zero_diary_layer_and_supports_m0_tools(self) -> None:
        conv, _ = _make_synthetic_conv_and_diary()
        with WB.M0FTS5Runtime(conv) as rt:
            # Strictly $0-write M0-only: zero Diary nodes/edges/pins/D-Spine
            self.assertFalse(hasattr(rt, "diary") and rt.diary is not None)
            self.assertEqual(getattr(rt, "nodes", []), [])
            probes = WC.extract_probes([conv])
            msgs = WB.step0_messages_m0_fts5(rt, probes[0])
            self.assertEqual(msgs[0]["content"], WB.SYSTEM_M0_FTS5)
            self.assertIn("=== SESSION BATCH MANIFEST", msgs[1]["content"])
            self.assertIn("=== QUESTION FRAME", msgs[1]["content"])
            self.assertNotIn("DIARY SPINE", msgs[1]["content"])
            self.assertNotIn("STANDING USER INSTRUCTIONS", msgs[1]["content"])

            # Unit-split FTS5 search ("320ms" matched by "320 ms")
            obs_s, hits = rt.search_m0("320 ms latency", scope="user")
            self.assertIn(2, hits)
            self.assertIn("matched_in: user", obs_s)

            # Turn-atomic read_turns
            st: dict = {}
            obs_r, deliv = rt.read_turns([0, 2], None, st)
            self.assertEqual(deliv, [0, 2])
            self.assertIn("ReadReceipt", obs_r)

            # M0-only scan_timeline
            obs_tl = rt.scan_timeline("latency")
            self.assertIn("=== Batch 1", obs_tl)
            self.assertIn("=== Batch 2", obs_tl)
            self.assertLessEqual(WC.nb(obs_tl), 32_000)

            # Layer-D tools must be rejected on M0FTS5Runtime
            err_obs, _ = rt.tool({"action": "inspect_d_closure", "all_days": True}, st)
            self.assertIn("Unknown action", err_obs)

    def test_m0_fts5_enforces_no_step0_final(self) -> None:
        conv, _ = _make_synthetic_conv_and_diary()
        probes = WC.extract_probes([conv])
        v0 = WB.make_m0_validator(0)
        v1 = WB.make_m0_validator(1)
        final_json = json.dumps({"action": "final", "mode": "direct", "response": "95ms"})
        self.assertEqual(v0(final_json), "no_step0_final")
        self.assertIsNone(v1(final_json))

        # Defense-in-depth in answer_m0_fts5 loop even if mock caller ignores validator
        scripted = [
            {"content": final_json, "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
            {
                "content": json.dumps({"action": "read_turns", "turn_indices": [3]}),
                "usage": {"prompt_tokens": 120, "completion_tokens": 20},
            },
            {
                "content": json.dumps(
                    {
                        "action": "final",
                        "mode": "chronological_update",
                        "asks": "past_user_fact",
                        "supporting_chat_ids": [5, 7],
                        "response": "Your current p95 latency is 95ms (down from 320ms).",
                    }
                ),
                "usage": {"prompt_tokens": 200, "completion_tokens": 30},
            },
        ]
        idx = [0]

        def fake_call(_step: int, _msgs: list[dict], _val) -> dict:
            out = scripted[idx[0]]
            idx[0] += 1
            return out

        with WB.M0FTS5Runtime(conv) as rt:
            ans, tele = WB.answer_m0_fts5(rt, probes[1], model_call=fake_call)
        self.assertIn("95ms", ans)
        self.assertEqual(tele["delivered_turns"], [3])
        self.assertEqual(tele["trace"][0]["action"], "rejected_step0_final")


class TestSilenceByDefaultWatchdogBranch(unittest.TestCase):
    def test_silent_by_default_on_grounded_and_non_direct_queries(self) -> None:
        conv, diary = _make_synthetic_conv_and_diary()
        with WB.WatchdogRuntime(conv, diary) as rt:
            # 1) Already abstained -> SILENT (0 calls)
            row_abs = {
                "question": "What was the kickoff agenda?",
                "mode": "abstain",
                "asks": "past_user_fact",
                "delivered_turns": [0],
                "answer": f"{WC.ABSTAIN_PHRASE} the kickoff agenda.",
            }
            audit1 = WB.audit_watchdog_triggers(rt, row_abs)
            self.assertEqual(audit1["trigger"], "SILENT")

            # 2) Grounded factual query where all turns incl. latest were read -> SILENT
            row_grounded = {
                "question": "What p95 latency did our dashboard API achieve after Redis pipelining?",
                "mode": "direct",
                "asks": "past_user_fact",
                "delivered_turns": [2, 3],
                "answer": "After Redis pipelining on February 14, 2024, p95 latency dropped to 95ms.",
            }
            audit2 = WB.audit_watchdog_triggers(rt, row_grounded)
            self.assertEqual(audit2["trigger"], "SILENT")

            # 3) Forward-looking advice query -> SILENT
            row_advice = {
                "question": "How would you suggest I reduce AWS EC2 deployment costs below $150?",
                "mode": "direct",
                "asks": "other",
                "delivered_turns": [0],
                "answer": "You could switch to AWS Reserved Instances or Spot fleets.",
            }
            audit3 = WB.audit_watchdog_triggers(rt, row_advice)
            self.assertEqual(audit3["trigger"], "SILENT")

    def test_paraphrased_plain_english_ie_query_stays_silent_while_missing_named_entity_triggers(self) -> None:
        conv, diary = _make_synthetic_conv_and_diary()
        with WB.WatchdogRuntime(conv, diary) as rt:
            # Plain-English paraphrase of Turn 2 ("dashboard API p95 latency 320ms under 50 concurrent users"):
            # lowercase paraphrase words ("simultaneous", "visitors", "response", "speed") must NOT fire weak_user_grounding
            row_paraphrased = {
                "question": "What response speed did our dashboard achieve with 50 simultaneous visitors?",
                "mode": "direct",
                "asks": "past_user_fact",
                "delivered_turns": [2, 3],
                "answer": "It achieved 320ms initially and 95ms after Redis pipelining.",
            }
            self.assertEqual(WB.audit_watchdog_triggers(rt, row_paraphrased)["trigger"], "SILENT")

            # Missing proper/named technical entity ("Kubernetes", "EKS", "v1.29") absent from all User turns MUST trigger PREMISE
            row_missing_entity = {
                "question": "Which region did I deploy our Kubernetes EKS v1.29 cluster into?",
                "mode": "direct",
                "asks": "past_user_fact",
                "delivered_turns": [0],
                "answer": "You deployed into us-east-1.",
            }
            aud_ent = WB.audit_watchdog_triggers(rt, row_missing_entity)
            self.assertEqual(aud_ent["trigger"], "PREMISE")

    def test_trigger_a_premise_watchdog_flags_and_vetoes_only_high_confidence(self) -> None:
        conv, diary = _make_synthetic_conv_and_diary()
        with WB.WatchdogRuntime(conv, diary) as rt:
            row_unverified = {
                "probe_id": "c999_abstention_0",
                "cid": "999",
                "cat": "abstention",
                "question": "Could you provide the specific criteria used to select AWS EC2 t3.medium instances?",
                "mode": "direct",
                "asks": "past_user_fact",
                "delivered_turns": [0],
                "answer": "You selected AWS EC2 t3.medium instances because of your $150/month budget cap.",
            }
            audit = WB.audit_watchdog_triggers(rt, row_unverified)
            self.assertEqual(audit["trigger"], "PREMISE")

            # Scratchpad must include both User: and Assistant: text from M0 FTS5 turns
            payload, meta = WB.build_premise_scratchpad(rt, row_unverified)
            self.assertIn("User:", payload)
            self.assertIn("Assistant:", payload)
            self.assertLessEqual(meta["n_turns"], 10)

            # High-confidence ABSTAIN -> vetoes to canonical ABSTAIN_PHRASE
            def mock_abstain(_msgs: list[dict], _val) -> dict:
                return {
                    "content": json.dumps(
                        {
                            "verdict": "ABSTAIN",
                            "confidence": "high",
                            "reason": "User stated choosing t3.medium and a $150 cap, never selection criteria.",
                            "response": (
                                "Based on the provided chat, there is no information related to the specific "
                                "criteria used to select AWS EC2 t3.medium instances."
                            ),
                        }
                    ),
                    "usage": {"prompt_tokens": 500, "completion_tokens": 60},
                }

            res_veto = WB.run_watchdog_on_probe(rt, row_unverified, model_call=mock_abstain)
            self.assertTrue(res_veto["triggered"])
            self.assertEqual(res_veto["action_taken"], "VETO_ABSTAIN")
            self.assertEqual(res_veto["mode"], "abstain")
            self.assertTrue(res_veto["answer"].startswith(WC.ABSTAIN_PHRASE))

            # Medium/low confidence ABSTAIN -> fail-safe KEEP (0 edits to Main's answer!)
            def mock_low_conf(_msgs: list[dict], _val) -> dict:
                return {
                    "content": json.dumps(
                        {
                            "verdict": "ABSTAIN",
                            "confidence": "medium",
                            "reason": "Uncertain whether $150 budget counts as criteria.",
                            "response": f"{WC.ABSTAIN_PHRASE} criteria.",
                        }
                    ),
                    "usage": {"prompt_tokens": 500, "completion_tokens": 60},
                }

            res_keep = WB.run_watchdog_on_probe(rt, row_unverified, model_call=mock_low_conf)
            self.assertEqual(res_keep["action_taken"], "SILENT_KEEP")
            self.assertEqual(res_keep["answer"], row_unverified["answer"])

    def test_trigger_b_omission_watchdog_flags_unread_later_corrects_and_caps_delta_card_400b(self) -> None:
        conv, diary = _make_synthetic_conv_and_diary()
        with WB.WatchdogRuntime(conv, diary) as rt:
            # Main only read Turn 2 (320ms in Batch 1) and missed Turn 3 (d2_e0 corrects-> d1_e2: 95ms in Batch 2)
            row_stale = {
                "probe_id": "c999_knowledge_update_0",
                "cid": "999",
                "cat": "knowledge_update",
                "question": "What is the current dashboard API p95 latency under 50 concurrent users?",
                "mode": "direct",
                "asks": "past_user_fact",
                "delivered_turns": [2],
                "answer": "Your dashboard API p95 latency under 50 concurrent users is 320ms.",
            }
            audit = WB.audit_watchdog_triggers(rt, row_stale, enable_omission=True)
            self.assertEqual(audit["trigger"], "OMISSION")
            self.assertIn(3, audit["unread_turns"])

            calls = [0]

            def mock_omission_and_revise(_msgs: list[dict], _val) -> dict:
                calls[0] += 1
                if calls[0] == 1:
                    # Deliberately return a long delta to verify < 400 B enforcement
                    return {
                        "content": json.dumps(
                            {
                                "verdict": "EMIT_DELTA",
                                "confidence": "high",
                                "turn_idx": 3,
                                "verbatim_quote": (
                                    "After adding Redis pipelining on February 14, 2024, our dashboard API p95 "
                                    "latency dropped to 95ms under 50 concurrent users."
                                ),
                                "delta_summary": (
                                    "Current p95 latency is 95ms as of 2024-02-14 (updated from 320ms on 2024-01-10). "
                                    + ("extra padding " * 30)
                                ),
                            }
                        ),
                        "usage": {"prompt_tokens": 500, "completion_tokens": 80},
                    }
                return {
                    "content": json.dumps(
                        {
                            "mode": "chronological_update",
                            "response": (
                                "Your current dashboard API p95 latency under 50 concurrent users is 95ms "
                                "(updated on February 14, 2024 via Redis pipelining from the earlier 320ms baseline)."
                            ),
                        }
                    ),
                    "usage": {"prompt_tokens": 450, "completion_tokens": 50},
                }

            res_rev = WB.run_watchdog_on_probe(
                rt, row_stale, model_call=mock_omission_and_revise, enable_omission=True
            )
            self.assertEqual(res_rev["action_taken"], "REVISED_DELTA")
            self.assertLess(WC.nb(res_rev["delta_card"]), 400)
            self.assertIn("95ms", res_rev["answer"])
            self.assertIn("320ms", res_rev["answer"])

    def test_delta_card_multibyte_utf8_never_exceeds_400_bytes(self) -> None:
        conv, diary = _make_synthetic_conv_and_diary()
        with WB.WatchdogRuntime(conv, diary) as rt:
            card = WB.format_delta_card(
                rt,
                3,
                "🔥 Latency — 320ms → 95ms " * 25,
                "Updated p95 — 95ms (Redis pipelining 🚀) " * 25,
            )
            self.assertLess(WC.nb(card), 400)
            # Must decode cleanly as valid UTF-8
            self.assertIsInstance(card.encode("utf-8").decode("utf-8"), str)

    def test_large_turn_lossless_chunking_in_m0_fts5_read_turns(self) -> None:
        conv, _ = _make_synthetic_conv_and_diary()
        big_text = "Line with UTF-8 arrow → and metric 125ms.\n" * 1400  # > 56 KB (> 48 KB CHUNK_OVER)
        conv["chat"][0][0]["content"] = big_text
        with WB.M0FTS5Runtime(conv) as rt:
            units = rt.units(0)
            self.assertGreater(len(units), 2)
            st: dict = {}
            p1, whole1 = rt.read_turns([0], None, st)
            self.assertEqual(whole1, [])
            self.assertIn('cursor="t1"', p1)
            cur = "t1"
            whole_final: list[int] = []
            while cur:
                obs, whole_final = rt.read_turns(None, cur, st)
                cur = next(iter(st.get("cursors", {}).keys()), None)
            self.assertEqual(whole_final, [0])


class TestRunnerOfflineContracts(unittest.TestCase):
    def test_cached_virgin_480_replay_matches_paper_table6_at_zero_spend(self) -> None:
        try:
            data = RW.load_cached_virgin_r50_and_hist()
        except FileNotFoundError as exc:
            self.skipTest(f"local runs/ cache not present in CI: {exc}")
        self.assertEqual(len(data["r50_pooled"]), 480)
        self.assertEqual(len(data["hist_pooled"]), 480)
        s_r50 = WC.summarize_rows(data["r50_pooled"])
        s_hist = WC.summarize_rows(data["hist_pooled"])
        self.assertEqual((s_r50["per_item"], s_r50["official"]), (79.94, 76.39))
        self.assertEqual((s_hist["per_item"], s_hist["official"]), (77.54, 73.90))
        self.assertTrue(WC.LEDGER.dry)

    def test_offline_dev_trigger_audit_is_silence_by_default(self) -> None:
        try:
            audit = RW.audit_dev_trigger_rates()
        except FileNotFoundError as exc:
            self.skipTest(f"local runs/ cache not present in CI: {exc}")
        self.assertEqual(audit["total_probes"], 260)
        # Silence-by-default contract: >= 85% SILENT across 260 dev probes
        self.assertGreaterEqual(audit["silent_pct"], 85.0)
        self.assertLessEqual(audit["silent_pct"], 96.0)
        # Must flag 100% (10/10) of missed mode='direct' dev ABS probes
        self.assertEqual(audit["missed_direct_abs_flagged"], audit["missed_direct_abs_total"])
        self.assertTrue(WC.LEDGER.dry)

    def test_live_runners_refuse_execution_without_explicit_live_flag_or_dev_gate(self) -> None:
        self.assertTrue(WC.LEDGER.dry)
        with self.assertRaises(WC.DryRunCall):
            RW.evaluate_dev_watchdog(live=False)
        with self.assertRaises(RuntimeError):
            RW.run_virgin_watchdog(live=False, require_dev_gate_file=Path("/nonexistent/dev_gate_lock.json"))

    def test_generated_summary_json_reconciles_ledger_and_all_480_virgin_probes(self) -> None:
        self.assertTrue(RW.SUMMARY_JSON_FILE.exists(), f"Missing summary report: {RW.SUMMARY_JSON_FILE}")
        rep = json.loads(RW.SUMMARY_JSON_FILE.read_text(encoding="utf-8"))
        self.assertTrue(rep["signatures"]["go_main_ok"])
        self.assertEqual(
            rep["signatures"]["go_main_sha256"],
            "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b",
        )
        self.assertTrue(rep["dev_gate"]["hard_dev_gate_pass"])
        self.assertLessEqual(rep["dev_gate"]["watchdog_induced_false_abstention_rate_pct"], 1.0)
        self.assertLessEqual(rep["dev_gate"]["total_false_abstention_rate_pct"], 1.0)
        pooled = rep["virgin_480_pooled"]
        self.assertEqual(pooled["arms"]["m0_fts5_pull_glm"]["n"], 480)
        self.assertEqual(pooled["arms"]["smash_pull_glm"]["n"], 480)
        self.assertEqual(pooled["arms"]["smash_pull_plus_watchdog_glm"]["n"], 480)
        self.assertGreaterEqual(pooled["watchdog_trigger_stats"]["silent_pct"], 85.0)
        spend = rep["spend_and_ledger_reconciliation"]
        self.assertLessEqual(spend["settled_usd"], WC.CODE_CAP)
        self.assertEqual(spend["fe_backstop"]["discrepancy_usd"], 0.0)
        self.assertTrue(WC.LEDGER.dry)


if __name__ == "__main__":
    unittest.main()
