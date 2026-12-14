#!/usr/bin/env python3
"""$0 Offline Unit & Contract Tests for `experiments/longmemeval-m/run_matched_4r16k.py`.

Run cleanly in isolated mode:
  python3 -I -m unittest -v experiments/longmemeval-m/test_matched_4r16k.py
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lme_m_core as C  # noqa: E402
import run_matched_4r16k as M4  # noqa: E402
import test_lme_m as TL  # noqa: E402

C.LEDGER.dry = True


class TestMatched4r16kContract(unittest.TestCase):
    def test_frozen_files_and_zero_scale_branches(self) -> None:
        M4.verify_frozen_files_untouched()
        src = (HERE / "run_matched_4r16k.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="run_matched_4r16k.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                for comp in [node.left, *node.comparators]:
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                        self.assertNotIn(
                            comp.value.lower(),
                            {"100k", "500k", "1m", "10m", "longmemeval-s", "longmemeval-m"},
                        )

    def test_strict_16000_byte_cap_across_all_tools(self) -> None:
        item = TL._make_synthetic_lme_item(n_sessions=500, inject_long_ssa=True)
        with M4.Matched4r16kRuntime(item) as rt:
            st: dict = {}
            obs_r, shown = rt.tool({"action": "read_turns", "turn_indices": [3, 999999]}, st)
            self.assertLessEqual(C.nb(obs_r), M4.MATCHED_MAX_OBS_BYTES)
            self.assertEqual(shown, [])  # non-final chunk 1/n of ~66 kB UTF-8 turn
            self.assertIn("ReadReceipt", obs_r)

            obs_tl, _ = rt.tool({"action": "scan_timeline", "start_batch": 1, "end_batch": 500}, st)
            self.assertLessEqual(C.nb(obs_tl), M4.MATCHED_MAX_OBS_BYTES)

            obs_s, _ = rt.tool({"action": "search_m0", "query": "session journal woodworking"}, st)
            self.assertLessEqual(C.nb(obs_s), M4.MATCHED_MAX_OBS_BYTES)

    def test_strict_4_tool_round_cap_and_forced_final(self) -> None:
        item = TL._make_synthetic_lme_item(n_sessions=8)
        seen_steps: list[int] = []

        def _always_search(step, msgs, val):
            seen_steps.append(step)
            if step == M4.MATCHED_MAX_TOOL_ROUNDS + 1:
                return {
                    "content": json.dumps(
                        {"action": "final", "mode": "chronological_update", "response": "Asics Nimbus 26"}
                    ),
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                }
            return {
                "content": json.dumps({"action": "search_m0", "query": f"shoes step {step}"}),
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }

        with M4.Matched4r16kRuntime(item) as rt:
            ans, meta = M4.answer_smash_pull_4r16k(rt, _always_search)
        self.assertEqual(ans, "Asics Nimbus 26")
        self.assertTrue(meta["forced_final"])
        self.assertEqual(meta["tool_calls"], 4)
        self.assertLessEqual(meta["max_obs_bytes"], M4.MATCHED_MAX_OBS_BYTES)
        # Step 0..3 execute 4 tool rounds, Step 4 hits cap -> forced final call (Step 5)
        self.assertEqual(len(seen_steps), 6)


if __name__ == "__main__":
    unittest.main()
