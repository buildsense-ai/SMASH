from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import beam_sota as bs  # noqa: E402


def make_fixture_conv() -> dict:
    return {
        "conversation_id": "999",
        "chat": [
            [
                {"id": 0, "role": "user", "time_anchor": "March-01-2024", "content": "I am starting a Flask app with API quota 1000 calls/day."},
                {"id": 1, "role": "assistant", "time_anchor": None, "content": "Great! " + ("boilerplate tutorial text " * 40) + "KEY_ASST_FACT_ALPHA."},
                {"id": 2, "role": "user", "time_anchor": None, "content": "Always include Python version numbers when showing code."},
                {"id": 3, "role": "assistant", "time_anchor": None, "content": "Understood, I will include Python version numbers."},
            ],
            [
                {"id": 4, "role": "user", "time_anchor": "April-10-2024", "content": "Our API quota increased to 1500 calls/day after upgrading."},
                {"id": 5, "role": "assistant", "time_anchor": None, "content": "Nice upgrade to 1500 calls/day!"},
                {"id": 6, "role": "user", "time_anchor": None, "content": "I have never used Flask in this project."},
                {"id": 7, "role": "assistant", "time_anchor": None, "content": "Let us clarify your framework setup."},
            ],
        ],
        "probing_questions": repr(
            {
                "knowledge_update": [
                    {
                        "question": "What is my daily API quota?",
                        "answer": "1500 calls/day",
                        "rubric": ["1500 calls/day"],
                        "source_chat_ids": {"original_info": [0], "updated_info": [4]},
                    }
                ]
            }
        ),
    }


class TestBeamSotaEngine(unittest.TestCase):
    def test_build_session_index_preserves_batches_and_turns(self):
        idx = bs.build_session_index(make_fixture_conv())
        self.assertEqual(idx["conv_id"], "999")
        self.assertEqual(len(idx["turns"]), 4)
        self.assertEqual(idx["turns"][0]["batch_num"], 1)
        self.assertEqual(idx["turns"][0]["time_anchor"], "March-01-2024")
        self.assertEqual(idx["turns"][2]["batch_num"], 2)
        self.assertEqual(idx["turns"][2]["msg_ids"], [4, 5])
        self.assertIn("Batch 1", idx["manifest"])
        self.assertIn("April-10-2024", idx["manifest"])

    def test_pack_initial_rdpack_preserves_short_user_and_windows_long_assistant(self):
        idx = bs.build_session_index(make_fixture_conv())
        # Rank turn 2 first (k_full=1), then turn 0 (non-top-K, has >1000B assistant with KEY_ASST_FACT_ALPHA at end)
        packed = bs.pack_initial_rdpack(
            idx,
            order=[2, 0, 1, 3],
            query="What is KEY_ASST_FACT_ALPHA and API quota?",
            budget=4096,
            k_full=1,
            s_user=600,
            s_asst=350,
        )
        self.assertLessEqual(packed["bytes"], 4096)
        # Chronological ordering: turn 0 appears before turn 2
        self.assertLess(packed["ctx"].index("ChatIDs: 0,1"), packed["ctx"].index("ChatIDs: 4,5"))
        # Short user message in turn 0 is NOT excerpted
        self.assertIn("User: I am starting a Flask app with API quota 1000 calls/day.", packed["ctx"])
        # Long assistant message in non-top-K turn 0 IS excerpted around query term KEY_ASST_FACT_ALPHA
        self.assertIn("Assistant [excerpt]:", packed["ctx"])
        self.assertIn("KEY_ASST_FACT_ALPHA", packed["ctx"])

    def test_exec_tool_search_scan_and_read(self):
        idx = bs.build_session_index(make_fixture_conv())
        s_out = bs.exec_tool(idx, {"action": "search_memory", "query": "Python version numbers", "scope": "user", "top_k": 3})
        self.assertIn("Always include Python version numbers", s_out)

        tl_out = bs.exec_tool(idx, {"action": "scan_timeline", "batch": None})
        self.assertIn("Turn 0", tl_out)
        self.assertIn("Turn 2", tl_out)
        self.assertIn("1500 calls/day", tl_out)

        rd_out = bs.exec_tool(idx, {"action": "read_turns", "turn_indices": [0]})
        self.assertIn("KEY_ASST_FACT_ALPHA", rd_out)
        self.assertNotIn("[excerpt]", rd_out)

    def test_scan_timeline_covers_full_180_turn_conversation_without_dropping_tail(self):
        big_chat = []
        mid = 0
        for b in range(5):
            batch = []
            for t in range(36):
                batch.append(
                    {
                        "id": mid,
                        "role": "user",
                        "time_anchor": f"2024-0{b+1}-01" if t == 0 else None,
                        "content": f"Session {b+1} step {t} user discussion about module_{b}_{t} " + ("detail " * 20),
                    }
                )
                batch.append({"id": mid + 1, "role": "assistant", "time_anchor": None, "content": "Assistant reply."})
                mid += 2
            big_chat.append(batch)
        idx = bs.build_session_index({"conversation_id": "180", "chat": big_chat, "probing_questions": "{}"})
        tl = bs.exec_tool(idx, {"action": "scan_timeline", "batch": None})
        self.assertIn("module_0_0", tl)
        self.assertIn("module_4_35", tl)
        self.assertNotIn("timeline truncated", tl)

    def test_scan_timeline_preserves_second_clause_up_to_340_bytes(self):
        chat = [[]]
        for t in range(100):
            first_clause = f"Turn {t} first aspect about SEO basics and backend contact form integration in sprint two. " * 2
            second_clause = f"SECOND_CLAUSE_PERF_OPT_{t}"
            chat[0].append({"id": 2 * t, "role": "user", "time_anchor": "2024-04-20", "content": first_clause + second_clause})
            chat[0].append({"id": 2 * t + 1, "role": "assistant", "time_anchor": None, "content": "Ack."})
        idx = bs.build_session_index({"conversation_id": "100", "chat": chat, "probing_questions": "{}"})
        tl = bs.exec_tool(idx, {"action": "scan_timeline", "batch": None})
        self.assertIn("SECOND_CLAUSE_PERF_OPT_0", tl)
        self.assertIn("SECOND_CLAUSE_PERF_OPT_99", tl)

    def test_scan_timeline_collapses_fenced_code_to_preserve_trailing_prose(self):
        code_block = "```python\n" + ("x = 1234567890\n" * 40) + "```\n"
        conv = {
            "conversation_id": "101",
            "chat": [
                [
                    {
                        "id": 0,
                        "role": "user",
                        "time_anchor": "2024-05-01",
                        "content": "Here is my current code:\n" + code_block + "POST_CODE_PROSE_TARGET_QUESTION",
                    },
                    {"id": 1, "role": "assistant", "time_anchor": None, "content": "Looks good."},
                ]
            ],
            "probing_questions": "{}",
        }
        idx = bs.build_session_index(conv)
        tl = bs.exec_tool(idx, {"action": "scan_timeline", "batch": None})
        self.assertIn("POST_CODE_PROSE_TARGET_QUESTION", tl)
        # Full verbatim code is still preserved in read_turns!
        rd = bs.exec_tool(idx, {"action": "read_turns", "turn_indices": [0]})
        self.assertIn("x = 1234567890", rd)

    def test_parse_agent_step_validates_final_and_tools(self):
        step, err = bs.parse_agent_step(
            '```json\n{"action": "final", "mode": "chronological_update", "supporting_chat_ids": [4], "response": "Your daily API quota is 1,500 calls/day."}\n```'
        )
        self.assertIsNone(err)
        self.assertEqual(step["action"], "final")
        self.assertEqual(step["response"], "Your daily API quota is 1,500 calls/day.")

        _, err_empty = bs.parse_agent_step('{"action": "final", "mode": "direct", "response": "   "}')
        self.assertIsNotNone(err_empty)

    def test_run_agent_probe_executes_tool_then_returns_clean_markdown(self):
        idx = bs.build_session_index(make_fixture_conv())
        probe = {
            "probe_id": "c999_knowledge_update_0",
            "conv_id": "999",
            "category": "knowledge_update",
            "question": "What is my daily API quota?",
        }
        calls = []

        def fake_call(messages, final_only):
            calls.append((len(messages), final_only))
            if len(calls) == 1:
                return json.dumps({"action": "scan_timeline", "batch": 2})
            return json.dumps(
                {
                    "action": "final",
                    "mode": "chronological_update",
                    "supporting_chat_ids": [0, 4],
                    "response": "Your current daily API quota is **1,500 calls/day** (updated from 1,000 calls/day on April 10, 2024).",
                }
            )

        ans, trace = bs.run_agent_probe(idx, probe, "initial pack", fake_call, max_rounds=3)
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[0][1])
        self.assertIn("1,500 calls/day", ans)
        self.assertNotIn('"action"', ans)
        self.assertEqual(trace["n_tool_calls"], 1)
        self.assertEqual(trace["mode"], "chronological_update")


if __name__ == "__main__":
    unittest.main()
