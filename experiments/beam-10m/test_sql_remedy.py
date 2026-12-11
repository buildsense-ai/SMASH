#!/usr/bin/env python3
"""Offline ($0, zero-`runs/` dependency) unit tests for `remedy_sql_aggregate.py`."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RSA = importlib.import_module("experiments.beam-10m.remedy_sql_aggregate")


def _synthetic_conv() -> dict:
    chat = []
    for b in range(1, 21):
        msgs = [
            {
                "id": b * 10 + 1,
                "role": "user",
                "time_anchor": f"2024-05-{b:02d}",
                "content": (
                    f"In session {b}, Elasticsearch indexing processed {b * 100} documents "
                    f"and sprint completion target is {50 + b}%."
                ),
            },
            {
                "id": b * 10 + 2,
                "role": "assistant",
                "time_anchor": f"2024-05-{b:02d}",
                "content": "Logged.",
            },
            {
                "id": b * 10 + 3,
                "role": "user",
                "time_anchor": f"2024-05-{b:02d}",
                "content": (
                    f"Later in session {b}, Solr indexing handled {b * 50} records "
                    f"and sprint completion target was updated to {60 + b}%."
                ),
            },
            {
                "id": b * 10 + 4,
                "role": "assistant",
                "time_anchor": f"2024-05-{b:02d}",
                "content": "Updated.",
            },
        ]
        chat.append(msgs)
    return {"conversation_id": "synth1", "chat": chat}


class TestBeam10MSqlRemedy(unittest.TestCase):
    def test_aggregate_m0_turns_exhaustive_and_latest_first_receipt(self):
        with RSA.AggregateBeam10MRuntime(_synthetic_conv(), db_path=None) as rt:
            # Multi-facet exhaustive chronological scan exceeds search_m0's top-16 limit cleanly (40 turns!)
            obs_chrono, _ = rt.tool(
                {
                    "action": "aggregate_m0_turns",
                    "queries": ["Elasticsearch documents", "Solr records"],
                    "order": "chronological",
                },
                {"default_scope": "user"},
            )
            self.assertIn("[AggregateReceipt ", obs_chrono)
            rec_line = obs_chrono.splitlines()[-1]
            rec_json = json.loads(rec_line[len("[AggregateReceipt ") : -1])
            self.assertEqual(rec_json["total_matched_turns"], 40)
            self.assertEqual(rec_json["delivered_turns"], 40)
            self.assertTrue(rec_json["complete"])
            self.assertEqual(rec_json["order"], "chronological")
            self.assertLess(obs_chrono.index("[T0 | B1"), obs_chrono.index("[T39 | B20"))

            # Reverse-chronological scan surfaces latest in-batch update T39 ahead of T38 and T0
            obs_latest, _ = rt.tool(
                {
                    "action": "aggregate_m0_turns",
                    "queries": ["sprint completion target"],
                    "order": "latest_first",
                },
                {"default_scope": "user"},
            )
            self.assertLess(obs_latest.index("[T39 | B20"), obs_latest.index("[T38 | B20"))
            self.assertLess(obs_latest.index("[T38 | B20"), obs_latest.index("[T0 | B1"))

    def test_committed_sql_remedy_report_if_present(self):
        if not RSA.REPORT_PATH.exists():
            return
        rep = json.loads(RSA.REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], "smash.beam_10m_sql_remedy.v1")
        self.assertEqual(rep["study_type"], "post_hoc_boundary_remedy_ablation")
        self.assertTrue(rep["preserves_confirmatory_beam_10m_report"])
        self.assertEqual(rep["write_time_llm_cost_usd"], 0.0)
        self.assertEqual(rep["heldout_160"]["n_remedy_probes"], 32)
        self.assertEqual(len(rep["per_probe"]), 40)


if __name__ == "__main__":
    unittest.main()
