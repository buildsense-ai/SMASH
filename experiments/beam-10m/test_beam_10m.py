"""Offline ($0) unit tests for `experiments/beam-10m/`."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib

BC = importlib.import_module("experiments.beam-10m.beam10m_core")
SP = importlib.import_module("experiments.beam-10m.beam10m_spine")
WD = importlib.import_module("experiments.beam-10m.beam10m_watchdog")


def _make_synthetic_100batch_conv() -> dict:
    chat = []
    mid = 0
    for b in range(100):
        day = f"July-{(b % 28) + 1:02d}-2024"
        msgs = []
        for t in range(10):
            if b == 10 and t in (2, 3):
                u = "I'm evaluating Elasticsearch 8.8.0 with 1 million documents for search uptime ->-> 1,10"
            elif b == 12 and t in (3, 4):
                u = "I'm optimizing Solr 9.2.0 for 800K documents with vector indexes ->-> 1,11"
            elif b == 40 and t == 4:
                u = "I encountered a 'Point Cloud Misalignment' error in Open3D 0.17.0 while debugging ->-> 2,3"
            elif b == 80 and t == 5:
                u = "My colleague Johnny is a security analyst helping with tuning logic ->-> 3,1"
            elif b == 52 and t == 1:
                u = "Always provide latency statistics when I ask about query latency reduction. ->-> 3,2"
            else:
                u = f"Working on subplan_{t} in batch {b + 1} with MetricX_{b}_{t} and latency {100 + t}ms ->-> 1,{t + 1}"
            a = f"Assistant guidance for batch {b + 1} turn {t} on subplan_{t}."
            msgs.append({"id": mid, "role": "user", "content": u, "time_anchor": day if t == 0 else None, "index": f"{b + 1},{t + 1}", "question_type": "main_question"})
            mid += 1
            msgs.append({"id": mid, "role": "assistant", "content": a, "time_anchor": None, "index": "", "question_type": ""})
            mid += 1
        chat.append(msgs)
    pqs = {c: [{"question": f"Sample {c} question {i}?", "rubric": [f"rubric_{c}_{i}"], "answer": "ok"} for i in range(2)] for c in BC.CATS}
    return {"conversation_id": "999", "chat": chat, "probing_questions": repr(pqs)}


class TestBeam10MOffline(unittest.TestCase):
    def setUp(self) -> None:
        self.conv = _make_synthetic_100batch_conv()
        self.rt = SP.Beam10MRuntime(self.conv, db_path=None)

    def tearDown(self) -> None:
        self.rt.close()

    def test_dry_ledger_blocks_live_calls(self) -> None:
        self.assertTrue(BC.LEDGER.dry)
        with self.assertRaises(BC.DryRunCall):
            BC.LEDGER.reserve({"model": BC.GLM, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]})

    def test_deterministic_spine_budget_and_no_collision(self) -> None:
        sp = self.rt.spine
        self.assertEqual(len(sp["epochs"]), 20)
        self.assertEqual(len(sp["batch_cards"]), 100)
        self.assertEqual(len(sp["l1_nodes"]), 500)
        self.assertLessEqual(sp["spine_bytes"], SP.SPINE_FRAME_MAX_BYTES)
        self.assertLessEqual(sp["spine_bytes"], 36_000)

        # Distinct subplans preserved verbatim across batches
        self.assertIn("Elasticsearch 8.8.0", sp["spine_frame"])
        self.assertIn("Solr 9.2.0", sp["spine_frame"])
        self.assertIn("Point Cloud Misalignment", sp["spine_frame"])

    def test_prefix_byte_stability_across_probes(self) -> None:
        probes = BC.extract_probes([self.conv])
        self.assertEqual(len(probes), 20)
        m0 = SP.step0_messages(self.rt, probes[0])
        m1 = SP.step0_messages(self.rt, probes[-1])
        self.assertEqual(m0[0]["content"], m1[0]["content"])
        self.assertTrue(m0[1]["content"].startswith(self.rt.spine_frame))
        self.assertTrue(m1[1]["content"].startswith(self.rt.spine_frame))
        self.assertLessEqual(BC.nb(m0[1]["content"]), 36_000)

        # Standing instruction synonym expansion surfaces latency rule for "speed up" query
        qf, _ = self.rt.question_frame("How can I speed up handling queries?")
        self.assertIn("STANDING INSTRUCTIONS", qf)
        self.assertIn("latency statistics", qf)

    def test_tools_browse_list_search_read_scan_datediff(self) -> None:
        ep = self.rt.browse_spine(epoch="E03")
        self.assertIn("B11", ep)
        self.assertIn("Elasticsearch 8.8.0", ep)

        bq = self.rt.browse_spine(query="Point Cloud Misalignment")
        self.assertIn("B41", bq)

        bat = self.rt.browse_spine(batch=11)
        self.assertIn("Elasticsearch 8.8.0", bat)

        ls = self.rt.list_matching_sessions("Elasticsearch Solr")
        self.assertIn("B11", ls)
        self.assertIn("B13", ls)

        sm, hits = self.rt.search_m0("Open3D Point Cloud Misalignment")
        self.assertTrue(hits)
        self.assertIn("matched_in: user", sm)

        st = {}
        txt, whole = self.rt.read_turns([hits[0]], None, st)
        self.assertEqual(whole, [hits[0]])
        self.assertIn("ReadReceipt", txt)
        self.assertNotIn("->->", txt)

        sc = self.rt.scan_timeline(query="MetricX", batch_range=[1, 15])
        self.assertIn("Batch 1", sc)
        self.assertIn("diff" if False else "days", SP.date_diff("2024-07-01", "2024-07-16"))
        self.assertIn("15 days", SP.date_diff("2024-07-01", "2024-07-16"))

    def test_pull_loop_rejects_step0_final_and_tracks_delivered_turns(self) -> None:
        probe = {"probe_id": "p1", "conv_id": "999", "category": "information_extraction", "question": "What Elasticsearch version am I evaluating?"}
        responses = [
            json.dumps({"action": "final", "mode": "direct", "response": "premature"}),
            json.dumps({"action": "search_m0", "query": "Elasticsearch"}),
            json.dumps({"action": "read_turns", "turn_indices": [102]}),
            json.dumps({"action": "final", "mode": "direct", "asks": "past_user_fact", "supporting_chat_ids": [204], "response": "Elasticsearch 8.8.0."}),
        ]
        idx = [0]

        def fake_call(step, msgs, validator):
            c = responses[idx[0]]
            idx[0] += 1
            return {"content": c, "usage": {"prompt_tokens": 1000, "completion_tokens": 50}}

        ans, tele = SP.answer_probe_pull(self.rt, probe, fake_call)
        self.assertEqual(ans, "Elasticsearch 8.8.0.")
        self.assertIn(102, tele["delivered_turns"])
        self.assertEqual(tele["tools"], ["rejected_step0_final", "search_m0", "read_turns"])

    def test_watchdog_silence_premise_rescue_and_omission(self) -> None:
        # 1) Grounded normal probe -> SILENT (0 LLM calls)
        row_ok = {
            "question": "What Elasticsearch version am I evaluating?",
            "mode": "direct",
            "asks": "past_user_fact",
            "answer": "You are evaluating Elasticsearch 8.8.0.",
            "delivered_turns": [102],
        }
        aud_ok = WD.audit_watchdog_triggers(self.rt, row_ok)
        self.assertEqual(aud_ok["trigger"], "SILENT")

        # 2) Premise probe -> PREMISE trigger & VETO_ABSTAIN
        row_prem = {
            "question": "What are the qualifications or expertise of Johnny?",
            "mode": "direct",
            "asks": "past_user_fact",
            "answer": "Johnny is a security analyst.",
            "delivered_turns": [805],
        }
        aud_p = WD.audit_watchdog_triggers(self.rt, row_prem)
        self.assertEqual(aud_p["trigger"], "PREMISE")
        res_p = WD.run_watchdog_on_probe(
            self.rt,
            row_prem,
            model_call=lambda msgs, val: {
                "content": json.dumps(
                    {
                        "verdict": "ABSTAIN",
                        "confidence": "high",
                        "reason": "Only bare role title stated.",
                        "response": f"{BC.ABSTAIN_PHRASE} Johnny's qualifications or expertise.",
                    }
                ),
                "usage": {},
            },
        )
        self.assertEqual(res_p["action_taken"], "VETO_ABSTAIN")
        self.assertEqual(res_p["mode"], "abstain")

        # 3) Abstain rescue -> ABSTAIN_RESCUE when unread M0 turns exist
        row_abs = {
            "question": "What Elasticsearch version am I evaluating?",
            "mode": "abstain",
            "asks": "past_user_fact",
            "answer": f"{BC.ABSTAIN_PHRASE} Elasticsearch version.",
            "delivered_turns": [],
        }
        aud_r = WD.audit_watchdog_triggers(self.rt, row_abs)
        self.assertEqual(aud_r["trigger"], "ABSTAIN_RESCUE")
        res_r = WD.run_watchdog_on_probe(
            self.rt,
            row_abs,
            model_call=lambda msgs, val: {
                "content": json.dumps(
                    {
                        "verdict": "RESCUE",
                        "confidence": "high",
                        "mode": "direct",
                        "supporting_turn": 102,
                        "verbatim_quote": "evaluating Elasticsearch 8.8.0",
                        "response": "You are evaluating Elasticsearch 8.8.0.",
                    }
                ),
                "usage": {},
            },
        )
        self.assertEqual(res_r["action_taken"], "RESCUED_ABSTAIN")
        self.assertIn("8.8.0", res_r["answer"])

        # 4) Omission -> OMISSION on combining query missing B13 Solr
        row_om = {
            "question": "How many documents am I planning to handle in total when combining my Elasticsearch and Solr projects?",
            "mode": "direct",
            "asks": "past_user_fact",
            "answer": "1,000,000 documents from Elasticsearch.",
            "delivered_turns": [102],
        }
        aud_o = WD.audit_watchdog_triggers(self.rt, row_om)
        self.assertEqual(aud_o["trigger"], "OMISSION")
        card = WD.format_delta_card(self.rt, 123, "Solr 9.2.0 for 800K documents", "Solr 9.2.0 adds 800K docs")
        self.assertLessEqual(BC.nb(card), WD.DELTA_CARD_MAX_BYTES)
        self.assertLess(BC.nb(card), 400)

    def test_committed_reports_sanitized_and_recompute_exact(self) -> None:
        grades_path = BC.REPORT_DIR / "per_item_grades.json"
        summary_path = BC.REPORT_DIR / "beam_10m_summary.json"
        freeze_path = BC.HERE / "freeze.json"
        self.assertTrue(grades_path.exists())
        self.assertTrue(summary_path.exists())
        self.assertTrue(freeze_path.exists())

        for p in (grades_path, summary_path, freeze_path):
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", raw)
            self.assertNotIn("Bearer ", raw)
            self.assertNotIn("sk-", raw)
            self.assertNotIn("127.0.0.1", raw)
            self.assertNotIn("http://", raw)

        grades_doc = json.loads(grades_path.read_text(encoding="utf-8"))
        summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(grades_doc["schema_version"], "smash.per_item_grades.v1")
        self.assertEqual(grades_doc["n_probes"], 200)
        self.assertEqual(grades_doc["write_time_llm_cost_usd"], 0.0)
        self.assertEqual(grades_doc["external_embeddings"], 0)

        probes = grades_doc["probes"]
        self.assertEqual(len(probes), 200)
        self.assertEqual(sum(1 for x in probes if x["split"] == "dev_40"), 40)
        self.assertEqual(sum(1 for x in probes if x["split"] == "heldout_160"), 160)

        def mean_pct(items: list[dict], field: str) -> float:
            return round(100.0 * sum(float(x[field]) for x in items) / len(items), 2)

        def macro10_pct(items: list[dict], field: str) -> float:
            by_cat: dict[str, list[float]] = {}
            for x in items:
                by_cat.setdefault(x["category"], []).append(float(x[field]))
            return round(100.0 * sum(sum(v) / len(v) for v in by_cat.values()) / len(by_cat), 2)

        chk = grades_doc["checksum_headlines"]
        self.assertEqual(mean_pct(probes, "pull_score"), chk["full_200_pull_per_item_mean"])
        self.assertEqual(macro10_pct(probes, "pull_score"), chk["full_200_pull_macro10_per_item"])
        self.assertEqual(mean_pct(probes, "pull_plus_watchdog_score"), chk["full_200_wd_per_item_mean"])
        self.assertEqual(macro10_pct(probes, "pull_plus_watchdog_score"), chk["full_200_wd_macro10_per_item"])
        dev_p = [x for x in probes if x["split"] == "dev_40"]
        ho_p = [x for x in probes if x["split"] == "heldout_160"]
        self.assertEqual(mean_pct(dev_p, "pull_plus_watchdog_score"), chk["dev_40_wd_per_item_mean"])
        self.assertEqual(mean_pct(ho_p, "pull_plus_watchdog_score"), chk["heldout_160_wd_per_item_mean"])
        self.assertEqual(chk["full_200_wd_per_item_mean"], summary_doc["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"])


if __name__ == "__main__":
    unittest.main()
