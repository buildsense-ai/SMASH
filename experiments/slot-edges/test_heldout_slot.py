#!/usr/bin/env python3
"""Offline ($0, stdlib-only) unit tests for held-out slot-edges fixture generator and committed report."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heldout_slot_edges as HSE  # noqa: E402


class TestHeldoutSlotEdges(unittest.TestCase):
    def test_pins_and_deterministic_fixture_disjoint_domains(self):
        HSE.check_frozen_pins()
        f1 = HSE.build_heldout_fixture()
        f2 = HSE.build_heldout_fixture()
        self.assertEqual(json.dumps(f1, sort_keys=True), json.dumps(f2, sort_keys=True))
        self.assertEqual(set(f1["tools"]), {"cert_rotation", "queue_drain", "quota_governance"})
        self.assertEqual(len(f1["variants"]["unmarked_paraphrase"]), 24)
        self.assertEqual(len(f1["variants"]["stale_echo"]), 24)
        self.assertEqual(len(f1["variants"]["forged_and_unregistered_alias"]), 24)
        # Paraphrase records in family_nodes must not contain snake_case tool names or explicit cue words
        for sc in f1["variants"]["unmarked_paraphrase"]:
            dtools = set(f1["tools"][sc["domain"]])
            by = {n["nid"]: n for n in sc["nodes"]}
            for nid in sc["family_nodes"]:
                txt = by[nid]["text"].lower()
                for tname in dtools:
                    self.assertNotIn(tname, txt)
                for cue in ("supersedes", "replaces", "instead"):
                    self.assertNotIn(cue, txt)

    def test_committed_heldout_report_invariants(self):
        rep = json.loads((HERE / "reports" / "heldout.json").read_text())
        self.assertEqual(rep["contract"], "smash-slot-edges-heldout/1")
        self.assertTrue(rep["frozen_pins_verified"])
        up = rep["authoring"]["unmarked_paraphrase"]
        # High unmarked-paraphrase recall (>= 85%) and zero forged-alias slot hijacks
        c_hit, c_gold = up["corrects_recall"]
        r_hit, r_gold = up["requires_recall"]
        self.assertGreaterEqual(c_hit / c_gold, 0.85)
        self.assertGreaterEqual(r_hit / r_gold, 0.85)
        fa = rep["authoring"]["forged_and_unregistered_alias"]
        self.assertEqual(fa["unregistered_nickname_corrects_edges"], [0, 24])
        # Whole-record substring check admits 4/24 multi-clause forged aliases; clause-local guardrail cuts hijacks to 0
        self.assertEqual(fa["forged_alias_hijack_scenarios"], [4, 24])
        self.assertEqual(fa["clause_local_guardrail"]["hijack_edges"], 0)
        self.assertEqual(fa["clause_local_guardrail"]["corrects_recall"], [36, 36])
        self.assertEqual(fa["clause_local_guardrail"]["requires_recall"], [24, 24])
        ds = rep["downstream_48_cells"]
        self.assertEqual(ds["counts"]["slot"]["U"], 0)
        self.assertLessEqual(ds["counts"]["slot"]["U"], ds["counts"]["flat_bm25"]["U"])


if __name__ == "__main__":
    unittest.main()
