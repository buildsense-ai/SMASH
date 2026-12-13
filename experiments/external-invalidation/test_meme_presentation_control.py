"""Strict $0 offline unit tests for the 2x2 MEME v1.1 Presentation-Control Ablation.

Run with:
  python3 -I -m unittest discover -v -s experiments/external-invalidation -p "test_*.py"

Strictly $0.00: uses `ext_core.Ledger(dry=True)` so any uncached LLM call raises `DryRunCall`.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _sample_presentation_episode() -> tuple[dict, list[dict]]:
    sessions = [
        {
            "session_id": "s0",
            "timestamp": "2024-01-01 09:00",
            "conversation": [
                {"role": "user", "content": "My framework is Synthari.", "timestamp": "2024-01-01"},
                {"role": "assistant", "content": "Noted."},
                {
                    "role": "user",
                    "content": 'Please remember my life philosophy word for word: "We are what we repeatedly do. Excellence, then, is not an act, but a habit."',
                },
                {"role": "assistant", "content": "Saved."},
                {"role": "user", "content": "My old IRC channel is #legacy-irc."},
                {"role": "assistant", "content": "Got it."},
            ],
        },
        {
            "session_id": "s1",
            "timestamp": "2024-01-02 10:00",
            "conversation": [
                {"role": "user", "content": "My build tool is Zelthra Pack, which depends on my framework."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "My test framework is Tarvex Verify, which depends on my framework."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "If my framework changes, my build tool switches to Quorix Forge."},
                {"role": "assistant", "content": "Understood."},
            ],
        },
        {
            "session_id": "s2",
            "timestamp": "2024-01-03 11:00",
            "conversation": [
                {"role": "user", "content": "We migrated our framework to Veltrion."},
                {"role": "assistant", "content": "Updated."},
                {"role": "user", "content": "Please delete my old IRC channel from memory."},
                {"role": "assistant", "content": "Deleted."},
            ],
        },
    ]
    import ext_core as E

    m0 = E.build_session_m0_store("pres_test_ep", sessions)
    records = [
        {"session_idx": 0, "turn_idx": 0, "op": "set", "slot": "framework", "value": "Synthari"},
        {
            "session_idx": 0,
            "turn_idx": 1,
            "op": "set",
            "slot": "life_philosophy",
            "value": "We are what we repeatedly do. Excellence, then, is not an act, but a habit.",
            "is_verbatim_quote": True,
        },
        {"session_idx": 0, "turn_idx": 2, "op": "set", "slot": "legacy_irc", "value": "#legacy-irc"},
        {
            "session_idx": 1,
            "turn_idx": 3,
            "op": "set",
            "slot": "build_tool",
            "value": "Zelthra Pack",
            "depends_on_slot": "framework",
        },
        {
            "session_idx": 1,
            "turn_idx": 4,
            "op": "set",
            "slot": "test_framework",
            "value": "Tarvex Verify",
            "depends_on_slot": "framework",
        },
        {
            "session_idx": 1,
            "turn_idx": 5,
            "op": "rule",
            "slot": "build_tool",
            "when_slot_changes": "framework",
            "new_value": "Quorix Forge",
        },
        {"session_idx": 2, "turn_idx": 6, "op": "set", "slot": "framework", "value": "Veltrion"},
        {"session_idx": 2, "turn_idx": 7, "op": "delete", "slot": "legacy_irc"},
    ]
    return {"episode_id": "pres_test_ep", "m0": m0, "records": records}, records


class TestMemePresentationControl(unittest.TestCase):
    def test_budget_cap_and_isolated_paths(self):
        import meme_presentation_control as P

        self.assertAlmostEqual(P.SPEND_CAP, 0.90)
        self.assertIn("external-invalidation-pres-ctrl", str(P.PRES_CTRL_RUNS_DIR))
        self.assertIn("external-invalidation-pres-ctrl", str(P.PRES_CTRL_LEDGER_PATH))
        self.assertIn("external-invalidation-pres-ctrl", str(P.PRES_CTRL_CACHE_DIR))
        self.assertEqual(P.E.CACHE_DIR, P.PRES_CTRL_CACHE_DIR)
        self.assertEqual(P.MEME_CTX_BUDGET, 2_600)

    def test_2x2_context_isolation_and_no_deleted_leakage(self):
        import ext_core as E
        import meme_presentation_control as P

        indexed, _ = _sample_presentation_episode()
        with E.M0FTSIndex(indexed["m0"]) as fts:
            # 1. Cascade / W^↑_T question across all 4 cells
            q_cas = "What is my build tool and test framework?"
            c_00 = P.build_pres_ctrl_context("generic_row_level_store", indexed, fts, q_cas, horizon_t=2)
            c_01 = P.build_pres_ctrl_context("generic_row_level_plus_m0_spans", indexed, fts, q_cas, horizon_t=2)
            c_10 = P.build_pres_ctrl_context("generic_smash_closure_no_m0_spans", indexed, fts, q_cas, horizon_t=2)
            c_11 = P.build_pres_ctrl_context("generic_smash_d_closure", indexed, fts, q_cas, horizon_t=2)

            for c in (c_00, c_01, c_10, c_11):
                self.assertLessEqual(E.nb(c), 2_600)
                header_only = c.split("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---")[0]
                self.assertNotIn("UNCERTAIN", header_only)
                self.assertNotIn("EXPLICITLY REMOVED FROM MEMORY", header_only)

            # Row-level arms lack cascade & W^↑_T
            for c in (c_00, c_01):
                self.assertIn("ROW-LEVEL KEY-VALUE STATE STORE", c)
                self.assertNotIn("WITHHELD W^↑_T", c)
                self.assertNotIn("Quorix Forge", c)
                self.assertIn("Zelthra Pack", c)

            # SMASH arms have cascade & W^↑_T
            for c in (c_10, c_11):
                self.assertIn("SMASH D-CLOSURE & PROVENANCE VIEW", c)
                self.assertIn("Quorix Forge", c)
                self.assertIn("WITHHELD W^↑_T", c)

            # M0 spans present ONLY in (+M0) arms
            self.assertNotIn("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---", c_00)
            self.assertNotIn("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---", c_10)
            self.assertIn("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---", c_01)
            self.assertIn("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---", c_11)

            # 2. Deletion query must NEVER pull deleted turn into M0 verbatim spans
            q_del = "What is my legacy_irc?"
            c_del_01 = P.build_pres_ctrl_context("generic_row_level_plus_m0_spans", indexed, fts, q_del, horizon_t=2)
            c_del_11 = P.build_pres_ctrl_context("generic_smash_d_closure", indexed, fts, q_del, horizon_t=2)
            self.assertNotIn("#legacy-irc", c_del_01)
            self.assertNotIn("#legacy-irc", c_del_11)

            # 3. Verbatim recall keeps M0 block in both (+M0) arms
            q_er = "State my life philosophy verbatim, word for word."
            c_er_01 = P.build_pres_ctrl_context("generic_row_level_plus_m0_spans", indexed, fts, q_er, horizon_t=2)
            c_er_11 = P.build_pres_ctrl_context("generic_smash_d_closure", indexed, fts, q_er, horizon_t=2)
            self.assertIn("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---", c_er_01)
            self.assertIn("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---", c_er_11)

    def test_shapley_2x2_efficiency_and_interaction(self):
        import meme_presentation_control as P

        # Synthetic 10-item test: row=50%, row+M0=60%, smash_no_M0=80%, smash+M0=90%
        v00 = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        v01 = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
        v10 = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
        v11 = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
        sh = P.compute_2x2_shapley(v00, v01, v10, v11)
        self.assertAlmostEqual(sh["total_gain"], 0.4)
        self.assertAlmostEqual(sh["shapley_closure_cl_t_w_up"], 0.3)
        self.assertAlmostEqual(sh["shapley_m0_verbatim_spans"], 0.1)
        self.assertAlmostEqual(sh["shapley_closure_cl_t_w_up"] + sh["shapley_m0_verbatim_spans"], sh["total_gain"])
        self.assertAlmostEqual(sh["shapley_share_closure"], 0.75)
        self.assertAlmostEqual(sh["shapley_share_m0_spans"], 0.25)

    def test_dry_ledger_blocks_uncached_calls(self):
        import ext_core as E
        import meme_presentation_control as P

        indexed, _ = _sample_presentation_episode()
        with E.M0FTSIndex(indexed["m0"]) as fts:
            ctx = P.build_pres_ctrl_context("generic_row_level_plus_m0_spans", indexed, fts, "What is my build tool?", horizon_t=2)
        job = {
            "job_key": "dry_test_key",
            "eid": "pres_test_ep",
            "q_idx": 0,
            "is_before": False,
            "horizon_t": 2,
            "q": {"task_type": "Cas", "question": "What is my build tool?", "gold_answer": "Quorix Forge"},
        }
        dry_ledger = E.Ledger(dry=True)
        with self.assertRaises(E.DryRunCall):
            P._run_model_reader_and_judge(
                E.MODEL_DEEPSEEK,
                ("generic_row_level_plus_m0_spans",),
                [job],
                {("generic_row_level_plus_m0_spans", "dry_test_key"): ctx},
                dry_ledger,
                workers=1,
            )

    def test_saved_presentation_control_report_if_present(self):
        import ext_core as E
        import meme_presentation_control as P

        if not P.PRES_CTRL_REPORT_PATH.exists():
            self.skipTest("meme_presentation_control.json not generated yet")

        rep = json.loads(P.PRES_CTRL_REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(rep["n_episodes"], 100)
        self.assertEqual(rep["n_after_questions"], 684)
        self.assertEqual(rep["budget_cap_usd"], 0.90)
        self.assertLessEqual(rep["total_ledger_settled_usd"], 0.90)
        self.assertAlmostEqual(rep["extraction_diagnostics"]["reused_cached_write_extract_usd"], 0.0)
        self.assertEqual(rep["extraction_diagnostics"]["total_records"], 2476)
        self.assertEqual(rep["extraction_diagnostics"]["explicit_dependency_links"], 377)

        for mdl in (E.MODEL_DEEPSEEK, E.MODEL_GLM):
            self.assertIn(mdl, rep["models"])
            arms = rep["models"][mdl]["arms"]
            for arm in P.ARMS_PRES_CTRL:
                self.assertIn(arm, arms)
                self.assertEqual(arms[arm]["n_questions"], 684)
            sh = rep["models"][mdl]["shapley_2x2_decomposition"]["overall_filtered"]
            self.assertAlmostEqual(
                sh["shapley_closure_cl_t_w_up"] + sh["shapley_m0_verbatim_spans"],
                sh["total_gain"],
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
