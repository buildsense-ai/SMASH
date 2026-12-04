"""Offline TDD unit tests for authentic catslog three-layer BEAM pipeline (zero live LLM calls)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import beam_catslog as bc  # noqa: E402


def make_synthetic_conv() -> dict:
    return {
        "conversation_id": 901,
        "chat": [
            [
                {
                    "id": 0,
                    "role": "user",
                    "time_anchor": "March-15-2024",
                    "content": "I am building a weather app in JavaScript. Always include numeric HTTP status codes when discussing API errors.",
                },
                {
                    "id": 1,
                    "role": "assistant",
                    "time_anchor": None,
                    "content": "Understood! Let's structure your weather app and include HTTP status codes like 404 and 500.",
                },
                {
                    "id": 2,
                    "role": "user",
                    "time_anchor": None,
                    "content": "My prototype fetch call latency is currently 250ms on Chrome.",
                },
                {
                    "id": 3,
                    "role": "assistant",
                    "time_anchor": None,
                    "content": "250ms is a solid starting point; caching can reduce it further.",
                },
            ],
            [
                {
                    "id": 4,
                    "role": "user",
                    "time_anchor": "April-10-2024",
                    "content": "After adding localStorage caching, my fetch call latency dropped to 180ms! Next I set up city autocomplete with 220ms response time.",
                },
                {
                    "id": 5,
                    "role": "assistant",
                    "time_anchor": None,
                    "content": "Great improvement! 180ms fetch latency is now faster than the 220ms autocomplete response time.",
                },
            ],
        ],
        "probing_questions": "{}",
    }


class TestBeamCatslog(unittest.TestCase):
    def test_parse_beam_date_and_canonical_m0_streams(self):
        self.assertEqual(bc.parse_beam_date("March-15-2024", 1), "2024-03-15")
        self.assertEqual(bc.parse_beam_date("November-03-2024", 2), "2024-03-11" if False else "2024-11-03")

        m0 = bc.build_m0_store(make_synthetic_conv())
        self.assertEqual(len(m0["turns"]), 3)
        self.assertIn("batch-1", m0["streams"])
        self.assertIn("batch-2", m0["streams"])

        for t in m0["turns"]:
            span = t["source_span"]
            raw_slice = m0["streams"][span["stream_id"]].encode("utf-8")[
                span["byte_offset"] : span["byte_offset"] + span["byte_length"]
            ].decode("utf-8")
            expected = bc.render_agent_knowledge_source_text(t["user_text"], t["asst_text"])
            self.assertEqual(raw_slice, expected)

    def test_converger_admits_into_real_go_core_knowledge_with_read_back(self):
        m0 = bc.build_m0_store(make_synthetic_conv())
        calls = []

        def fake_converger_llm(req_payload: dict, stage: str) -> dict:
            calls.append((stage, req_payload))
            date = req_payload["task"]["date"]
            if date == "2024-03-15":
                # Exercise 1-round read_back first!
                if not req_payload.get("read_back"):
                    return {"entries": [], "read_back": ["Need full verbatim text for E1"]}
                return {
                    "entries": [
                        {
                            "key": "k_rule",
                            "title": "Standing instruction: numeric HTTP status codes for API errors",
                            "text": "[User] Standing instruction: always include numeric HTTP status codes when discussing API errors.",
                            "source_aliases": ["E1"],
                            "tags": ["instruction", "api"],
                        },
                        {
                            "key": "k_lat1",
                            "title": "Initial weather app setup and 250ms fetch latency",
                            "text": "[User] Building JavaScript weather app; prototype fetch call latency is 250ms.",
                            "source_aliases": ["E1", "E2"],
                            "tags": ["performance", "feature"],
                        },
                    ],
                    "links": [
                        {
                            "kind": "requires",
                            "source_key": "k_lat1",
                            "target_key": "k_rule",
                            "supporting_aliases": ["E1"],
                        }
                    ],
                }
            # Day 2: links against prior day history alias!
            hist = {h["title"]: h["alias"] for h in req_payload.get("history", [])}
            lat1_alias = next(a for title, a in hist.items() if "250ms" in title)
            return {
                "entries": [
                    {
                        "key": "k_lat2",
                        "title": "Fetch latency improved to 180ms and city autocomplete at 220ms",
                        "text": "[User] Added localStorage caching; fetch call latency dropped from 250ms to 180ms. City autocomplete response time is 220ms.",
                        "source_aliases": ["E1"],
                        "tags": ["performance", "metric_update", "feature"],
                    }
                ],
                "links": [
                    {
                        "kind": "corrects",
                        "source_key": "k_lat2",
                        "target_alias": lat1_alias,
                        "supporting_aliases": ["E1"],
                    },
                    {
                        "kind": "continues",
                        "source_key": "k_lat2",
                        "target_alias": lat1_alias,
                        "supporting_aliases": ["E1"],
                    },
                ],
            }

        diary = bc.converge_conversation_diary(m0, fake_converger_llm)
        self.assertEqual(len(diary["nodes"]), 3)
        # Verify real Go catslog-graph closure from Day-1 seed pulls Day-2 corrects backlink!
        lat1_nid = next(n["nid"] for n in diary["nodes"] if "250ms" in n["title"])
        rpc_res = bc.call_catslog_graph(
            {
                "corpus": diary["corpus_spec"],
                "okf_days": ["2024-03-15"],
                "closures": [{"name": "test_cl", "ranked_seeds": [lat1_nid], "budget_bytes": 16384}],
                "continues_queries": [[lat1_nid]],
            }
        )
        cl = rpc_res["closure_results"][0]
        self.assertEqual(cl["outcome"], "delivered")
        self.assertEqual(len(cl["nodes"]), 3)  # k_lat1 + k_rule (requires) + k_lat2 (inbound corrects!)
        self.assertIn("corrected by", rpc_res["okf_exports"]["2024-03-15"])

    def test_adr0023_branch_receives_no_diary_prose_and_verifies_verbatim_quotes(self):
        m0 = bc.build_m0_store(make_synthetic_conv())
        secret_diary_prose = "UNIQUE_DIARY_SUMMARY_PHRASE_NEVER_SHOWN_TO_BRANCH"
        diary_stub = {
            "nodes": [
                {
                    "nid": "d1_e0",
                    "day": "2024-03-15",
                    "title": secret_diary_prose,
                    "text": secret_diary_prose,
                    "tags": ["performance"],
                    "source_spans": [m0["turns"][1]["source_span"]],
                }
            ]
        }
        seen_branch_prompts = []

        def fake_branch_llm(messages: list[dict], stage: str) -> str:
            seen_branch_prompts.append((stage, json.dumps(messages)))
            if stage == "facet_plan":
                return json.dumps({"facets": ["fetch call latency", "autocomplete response time"], "anchor": None})
            # Stage branch_select: include 1 valid verbatim quote and 1 hallucinated quote (must be rejected!)
            return json.dumps(
                [
                    {"index": 1, "quote": "fetch call latency is currently 250ms", "role": "support"},
                    {"index": 2, "quote": "fetch call latency dropped to 180ms", "role": "support"},
                    {"index": 0, "quote": "fabricated quote not in turn zero", "role": "support"},
                ]
            )

        res = bc.run_memory_branch(
            m0=m0,
            question="Between fetch call latency and autocomplete response time, which is faster?",
            pinned_turn_indices=[1],
            dense_turn_scores=None,
            llm_fn=fake_branch_llm,
        )
        # ADR 0023 §4 invariant: Diary prose MUST NEVER appear in any Memory Branch prompt!
        for _, blob in seen_branch_prompts:
            self.assertNotIn(secret_diary_prose, blob)
            self.assertNotIn(diary_stub["nodes"][0]["text"], blob)

        self.assertEqual(res["verified_count"], 2)
        self.assertEqual(res["rejected_count"], 1)
        self.assertIn("180ms", res["rendered"])

    def test_ordered_list_postformat_and_main_agent_tool_loop(self):
        raw_eo = (
            "Here are the three items in chronological order:\n\n"
            "1. **Initial project setup** — configuring Flask and SQLite\n"
            "2. **Transaction error handling** — fixing UUID constraint issues\n"
            "3. **Argon2 password security** — upgrading hashing\n"
        )
        cleaned = bc.format_final_response(
            response=raw_eo,
            mode="ordered_list",
            question="Can you list the order in which I brought up different aspects? Mention ONLY and ONLY three items.",
        )
        lines = cleaned.split("\n")
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(ln.strip() for ln in lines))
        self.assertNotIn("Here are", cleaned)
        self.assertTrue(lines[0].startswith("Configuring Flask"))

    def test_stratified_diary_hits_covers_multiple_days_and_excludes_closure(self):
        nodes = [
            {"nid": "d1_e0", "day": "2024-03-15", "batch_num": 1, "turn_indices": [0], "msg_ids": [0, 1], "tags": ["mentor"], "title": "Bryan film advice", "text": "[User] Bryan advised narrative structure."},
            {"nid": "d2_e0", "day": "2024-04-10", "batch_num": 2, "turn_indices": [10], "msg_ids": [20, 21], "tags": ["mentor"], "title": "Shawn authenticity advice", "text": "[User] Shawn discussed authenticity in storytelling."},
            {"nid": "d3_e0", "day": "2024-05-20", "batch_num": 3, "turn_indices": [20], "msg_ids": [40, 41], "tags": ["mentor"], "title": "Danielle draft feedback", "text": "[User] Danielle praised voice consistency."},
        ]
        texts = [f"{n['title']} {n['text']}" for n in nodes]
        bm = bc.ca.BM25(texts)
        vecs = [[1.0, 0.0], [0.8, 0.2], [0.7, 0.3]]
        txt, chosen = bc.build_stratified_diary_hits(
            nodes=nodes,
            diary_bm25=bm,
            diary_vecs=vecs,
            q="mentor feedback on personal statement",
            q_vec=[1.0, 0.0],
            facets=["Shawn", "Danielle"],
            facet_vecs=[[0.8, 0.2], [0.7, 0.3]],
            exclude_nids={"d1_e0"},
            budget_bytes=4096,
        )
        self.assertEqual([n["nid"] for n in chosen], ["d2_e0", "d3_e0"])
        self.assertIn("Shawn", txt)
        self.assertIn("Danielle", txt)

    def test_rank_diary_closure_seeds_includes_facet_specific_nodes(self):
        nodes = [
            {
                "nid": f"d1_e{i}",
                "day": "2024-03-15",
                "batch_num": 1,
                "turn_indices": [i],
                "msg_ids": [2 * i, 2 * i + 1],
                "tags": ["feature"],
                "title": f"Weather UI panel {i}",
                "text": f"[User] Built weather display widget {i}.",
            }
            for i in range(14)
        ] + [
            {
                "nid": "d2_e9",
                "day": "2024-04-10",
                "batch_num": 2,
                "turn_indices": [25],
                "msg_ids": [50, 51],
                "tags": ["performance"],
                "title": "AbortController request cancellation",
                "text": "[User] Asked about slow API responses. [Assistant] Recommended AbortController cancellation.",
            }
        ]
        texts = [f"{n['title']} {n['text']}" for n in nodes]
        bm = bc.ca.BM25(texts)
        vecs = [[1.0, 0.0] for _ in range(14)] + [[0.1, 0.99]]
        seeds = bc.rank_diary_closure_seeds(
            nodes=nodes,
            diary_bm25=bm,
            diary_vecs=vecs,
            q="weather display widget summary",
            q_vec=[1.0, 0.0],
            facets=["AbortController cancellation"],
            facet_vecs=[[0.0, 1.0]],
            limit=6,
        )
        self.assertIn("d2_e9", seeds)

    def test_read_diary_supports_query_filter_and_untruncated_multi_day_all_days(self):
        m0 = bc.build_m0_store(make_synthetic_conv())
        nodes = []
        for idx in range(110):
            day = "2024-03-15" if idx < 55 else "2024-05-20"
            marker = "TAIL_DAY_MARKER_99" if idx == 109 else f"entry_{idx}"
            nodes.append(
                {
                    "nid": f"d{1 if idx < 55 else 2}_e{idx}",
                    "day": day,
                    "batch_num": 1 if idx < 55 else 2,
                    "turn_indices": [idx % 3],
                    "msg_ids": [0, 1],
                    "tags": ["feature"],
                    "title": f"Milestone {marker}",
                    "text": f"[User] Completed work on {marker} with detailed verification notes across modules " + ("x" * 240),
                }
            )
        diary = {"nodes": nodes, "edges": [], "corpus_spec": {}}
        meta = {n["nid"]: n for n in nodes}

        all_out = bc.execute_foreground_tool({"action": "read_diary", "all_days": True}, m0, diary, meta)
        self.assertIn("TAIL_DAY_MARKER_99", all_out)

        q_out = bc.execute_foreground_tool({"action": "read_diary", "query": "TAIL_DAY_MARKER_99"}, m0, diary, meta)
        self.assertIn("TAIL_DAY_MARKER_99", q_out)
        self.assertNotIn("entry_0 ", q_out)

    def test_run_memory_branch_reuses_preplanned_facets_without_duplicate_plan_call(self):
        m0 = bc.build_m0_store(make_synthetic_conv())
        stages_called = []

        def fake_branch_llm(messages: list[dict], stage: str) -> str:
            stages_called.append(stage)
            return json.dumps([{"index": 2, "quote": "fetch call latency dropped to 180ms", "role": "support"}])

        res = bc.run_memory_branch(
            m0=m0,
            question="What is my fetch call latency?",
            pinned_turn_indices=[2],
            dense_turn_scores=None,
            llm_fn=fake_branch_llm,
            preplanned=(["fetch call latency"], None),
        )
        self.assertEqual(stages_called, ["branch_select"])
        self.assertEqual(res["verified_count"], 1)


if __name__ == "__main__":
    unittest.main()
