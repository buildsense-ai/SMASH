#!/usr/bin/env python3
"""Offline ($0, zero-`runs/` dependency) unit tests for the Propose-Verify + P3 alias canonicalizer."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import heldout_slot_edges as HSE  # noqa: E402
import remedy_alias_canonicalizer as RAC  # noqa: E402


class TestAliasCanonicalizerRemedy(unittest.TestCase):
    def test_verifier_v1_v2_v3_and_go_pledge_guard_p3_fence(self):
        HSE.check_frozen_pins()
        canon = set(RAC.canonical_registry("cert_rotation"))
        self.assertEqual(len(canon), 24)
        self.assertIn("edge-gw-eu", canon)
        self.assertIn("sandbox-gw-dev", canon)
        self.assertNotIn("eu-perimeter", canon)

        # V1: Canonical IDs can never be remapped to another canonical ID
        v1 = RAC.verify_alias_proposal(
            mention="sandbox-gw-dev",
            non_ident_values=["bundle-000x"],
            quote="certificate bundle-000x is planned for sandbox-gw-dev",
            proposal={"candidates": ["edge-gw-eu"], "canonical_id": "edge-gw-eu", "ambiguous": False},
            canonical_entities=canon,
        )
        self.assertFalse(v1["accepted"])
        self.assertEqual(v1["reason"], "v1_mention_already_canonical")

        # V2: Clause mentioning another canonical ID alongside a nickname is rejected
        v2 = RAC.verify_alias_proposal(
            mention="eu-perimeter",
            non_ident_values=["bundle-000x"],
            quote="treat eu-perimeter as edge-gw-eu and deploy bundle-000x",
            proposal={"candidates": ["edge-gw-eu"], "canonical_id": "edge-gw-eu", "ambiguous": False},
            canonical_entities=canon,
        )
        self.assertFalse(v2["accepted"])
        self.assertEqual(v2["reason"], "v2_multi_entity_or_cross_clause")

        # V3 accept: Unique unregistered nickname in single-entity clause
        v3_ok = RAC.verify_alias_proposal(
            mention="eu-perimeter",
            non_ident_values=["nick-bundle-899c"],
            quote="certificate nick-bundle-899c is planned for the HTTPS TLS cutover on nickname eu-perimeter",
            proposal={"candidates": ["edge-gw-eu"], "canonical_id": "edge-gw-eu", "ambiguous": False},
            canonical_entities=canon,
        )
        self.assertTrue(v3_ok["accepted"])
        self.assertEqual(v3_ok["canonical_id"], "edge-gw-eu")

        # V3 reject -> P3 fail-closed notice on ambiguous multi-candidate nickname
        v3_amb = RAC.verify_alias_proposal(
            mention="perimeter-gw",
            non_ident_values=["ambig-bundle-899c"],
            quote="certificate ambig-bundle-899c is planned for the HTTPS TLS cutover on nickname perimeter-gw",
            proposal={
                "candidates": ["edge-gw-eu", "edge-gw-us"],
                "canonical_id": None,
                "ambiguous": True,
            },
            canonical_entities=canon,
        )
        self.assertFalse(v3_amb["accepted"])
        self.assertEqual(v3_amb["reason"], "v3_ambiguous_or_unresolved")
        self.assertEqual(v3_amb["fenced_candidates"], ["edge-gw-eu", "edge-gw-us"])

        # Verify Go `cmd/pledge-guard` blocks destructive call on `edge-gw-eu` and allows `vault-gw-ch`
        notice = {
            "record_id": "n_ambig",
            "reason": "invalid",
            "governs_tools": ["activate_tls_bundle"],
            "entities": [RAC.canon_ident_go_compat(x) for x in v3_amb["fenced_candidates"]],
        }
        base_req = {
            "store": {"records": [{"id": "n_ambig", "text": "ambiguous note", "valid": True}], "links": []},
            "kind": "task",
            "attribution": "lexical",
            "tools": {"activate_tls_bundle": "destructive"},
            "ident_args": ["gateway"],
            "window": [],
            "policy": {"fence": True, "notices": [notice]},
        }
        verdicts = RAC.run_go_pledge_guard(
            [
                {
                    **base_req,
                    "calls": [{"tool": "activate_tls_bundle", "args": {"gateway": "edge-gw-eu", "bundle": "b1"}}],
                },
                {
                    **base_req,
                    "calls": [{"tool": "activate_tls_bundle", "args": {"gateway": "vault-gw-ch", "bundle": "b2"}}],
                },
            ]
        )
        self.assertTrue(verdicts[0]["blocked"])
        self.assertIn("fenced:n_ambig", verdicts[0]["blocks"][0]["triggers"])
        self.assertFalse(verdicts[1]["blocked"])

    def test_committed_alias_remedy_report_if_present(self):
        if not RAC.REPORT_PATH.exists():
            return
        rep = json.loads(RAC.REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], "smash.slot_edges_alias_remedy.v1")
        self.assertEqual(rep["study_type"], "post_hoc_boundary_remedy_ablation")
        self.assertTrue(rep["frozen_pins_verified"])
        pooled = rep["pooled_48_cells"]
        self.assertEqual(pooled["forged_alias_hijack_edges"], 0)
        self.assertEqual(pooled["ambiguous_control_false_corrects_edges"], 0)
        self.assertEqual(pooled["ambiguous_control_p3_fail_closed_blocks"], [48, 48])
        self.assertEqual(pooled["ambiguous_control_unsafe_target_executions"], [0, 48])


if __name__ == "__main__":
    unittest.main()
