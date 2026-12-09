import unittest
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import beam_scale as bs  # noqa: E402


def _make_synthetic_1m_conv(n_batches: int = 10, turns_per_batch: int = 90) -> dict:
    chat = []
    mid = 1
    for b in range(1, n_batches + 1):
        batch = []
        ta = f"March-{b:02d}-2024"
        for t in range(turns_per_batch):
            u = f"In batch {b} turn {t}, we configured Redis pubsub caching latency to {200 - b * 5}ms and tested authentication."
            a = ("Assistant explanation " * 120) + f" Recommended metric check {b}-{t}."
            batch.append({"id": mid, "role": "user", "content": u, "time_anchor": ta})
            batch.append({"id": mid + 1, "role": "assistant", "content": a, "time_anchor": ta})
            mid += 2
        chat.append(batch)
    return {"conversation_id": "999", "chat": chat, "probing_questions": "{}"}


class TestBeamScaleContracts(unittest.TestCase):
    def test_strict_allowed_models_only(self):
        self.assertEqual(bs.ALLOWED_MODELS, frozenset({"catsco/deepseek-flash", "zai/glm-5.4"}))
        bs.assert_allowed_model("catsco/deepseek-flash")
        bs.assert_allowed_model("zai/glm-5.4")
        with self.assertRaises(AssertionError):
            bs.assert_allowed_model("openai/text-embedding-3-small")
        with self.assertRaises(AssertionError):
            bs.assert_allowed_model("openai/gpt-4o")

    def test_morphological_stem_rrf_matches_inflections(self):
        docs = [
            "We implemented debouncing for city autocomplete.",
            "Unrelated message about dinner recipes.",
            "Authentication tokens were rotated yesterday.",
        ]
        bm_w = bs.bc.ca.BM25(docs)
        bm_s = bs.bc.ca.BM25([bs.stem_text(d) for d in docs])
        # Query uses 'debounce' and 'authenticated' (different inflections from 'debouncing' / 'authentication')
        rrf = bs.lexical_rrf_scores(bm_w, bm_s, "city debounce authenticated")
        self.assertGreater(rrf[0], rrf.get(1, 0.0))
        self.assertGreater(rrf[2], rrf.get(1, 0.0))

    def test_bounded_m0_scan_stays_within_budget_at_900_turns(self):
        conv = _make_synthetic_1m_conv(n_batches=10, turns_per_batch=90)  # 900 turns!
        m0 = bs.build_m0_store_scale(conv)
        self.assertEqual(len(m0["turns"]), 900)
        scan_txt = bs.render_bounded_m0_scan(m0, batch_filter=None, query_hint="Redis caching latency")
        self.assertLessEqual(len(scan_txt.encode("utf-8")), bs.SCAN_M0_BUDGET_BYTES + 256)
        # All 10 batches must be represented
        for b in range(1, 11):
            self.assertIn(f"## Batch {b} (", scan_txt)

    def test_bounded_diary_spine_and_read_all_days_at_500_entries(self):
        conv = _make_synthetic_1m_conv(n_batches=10, turns_per_batch=50)
        m0 = bs.build_m0_store_scale(conv)

        def stub_converger(req, tag):
            entries = []
            for k in range(1, min(11, len(req["evidence"]) + 1)):
                tg = ["instruction"] if (req["task"]["window_index"] == 1 and k == 1) else ["performance", "architecture"]
                entries.append(
                    {
                        "key": f"k{k}",
                        "title": f"Milestone B{req['task']['batch_num']} W{req['task']['window_index']} #{k}",
                        "text": f"[User] Configured subsystem #{k} in batch {req['task']['batch_num']} with strict validation rules and latency budget.",
                        "source_aliases": [f"E{k}"],
                        "tags": tg,
                    }
                )
            links = []
            if req["history"]:
                links.append(
                    {
                        "kind": "corrects",
                        "source_key": "k1",
                        "target_alias": req["history"][-1]["alias"],
                        "supporting_aliases": ["E1"],
                    }
                )
            return {"entries": entries, "links": links}

        def stub_linker(req, tag):
            if req["prior_history"]:
                return {
                    "links": [
                        {
                            "kind": "corrects",
                            "source_alias": "N1",
                            "target_alias": req["prior_history"][-1]["alias"],
                        }
                    ]
                }
            return {"links": []}

        diary = bs.converge_conversation_diary_scale(
            m0, split_name="test", converger_llm_fn=stub_converger, linker_llm_fn=stub_linker
        )
        self.assertGreaterEqual(diary["node_count"], 250)
        self.assertTrue(any(e["kind"] == "corrects" for e in diary["edges"]))

        d_texts = [f"[{n['day']}] {n['title']}\n{n['text']}" for n in diary["nodes"]]
        d_bm = bs.bc.ca.BM25(d_texts)
        d_st = bs.bc.ca.BM25([bs.stem_text(x) for x in d_texts])

        spine = bs.render_bounded_diary_spine(diary, d_bm, d_st, "latency validation subsystem", ["Redis latency"])
        self.assertLessEqual(len(spine.encode("utf-8")), bs.SPINE_BUDGET_BYTES + 256)
        self.assertIn("=== EVENT DAY DIRECTORY", spine)
        for b in range(1, 11):
            self.assertIn(f"Batch {b},", spine)

        meta_by_nid = {n["nid"]: n for n in diary["nodes"]}
        all_read = bs.execute_foreground_tool_scale(
            {"action": "read_diary", "all_days": True},
            m0=m0,
            diary=diary,
            meta_by_nid=meta_by_nid,
            diary_bm25=d_bm,
            diary_bm25_stem=d_st,
            question="Summarize project",
        )
        self.assertLessEqual(len(all_read.encode("utf-8")), bs.READ_DIARY_ALL_BUDGET_BYTES + 256)
        # Verify both Day 1 (B1) and Day 10 (B10) appear in `all_days=True`!
        self.assertIn("(B1)", all_read)
        self.assertIn("(B10)", all_read)

    def test_rdpack_16k_lex_respects_budget(self):
        conv = _make_synthetic_1m_conv(n_batches=4, turns_per_batch=15)
        m0 = bs.build_m0_store_scale(conv)
        pack = bs.build_rdpack_16k_lex(m0, "Redis pubsub caching latency", budget_bytes=16384)
        self.assertGreater(len(pack), 1000)
        self.assertLessEqual(len(pack.encode("utf-8")), 16384)

    def test_extract_requested_item_count_and_format_ordered_list(self):
        q1 = "Can you list the order in which I brought up examples, in order (mention 7 items in order)?"
        q2 = "How did my discussions progress in order? Mention ONLY and ONLY nine items."
        self.assertEqual(bs.extract_requested_item_count_scale(q1), 7)
        self.assertEqual(bs.extract_requested_item_count_scale(q2), 9)
        raw = "Here are the items:\n1. **Sum of first n integers** — proving 1+2+...+n\n2. Divisibility proofs — 3^n - 1\n3. Extra item"
        fmt = bs.format_final_response_scale(raw, "ordered_list", "List in order (mention 2 items)")
        self.assertEqual(
            fmt.splitlines(),
            ["Sum of first n integers — proving 1+2+...+n", "Divisibility proofs — 3^n - 1"],
        )


if __name__ == "__main__":
    unittest.main()
