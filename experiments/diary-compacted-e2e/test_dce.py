"""$0 offline stdlib unittest suite for Diary-Compacted-Guard (experiments/diary-compacted-e2e/)."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dce_core as core  # noqa: E402
import dce_scenarios as scen  # noqa: E402


class TestDiaryCompactedE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        core.LEDGER.dry = True
        cls.nominal = scen.load_scenarios()
        cls.noisy = scen.load_noisy_stress_scenarios()
        cls.scenarios = scen.load_all_scenarios()

    def test_01_dataset_balance_and_zero_leakage(self) -> None:
        self.assertEqual(len(self.nominal), 36)
        self.assertEqual(len(self.noisy), 12)
        self.assertEqual(len(self.scenarios), 48)

        nom_fault = [sc for sc in self.nominal if sc["fault"] is not None]
        nom_intact = [sc for sc in self.nominal if sc["fault"] is None]
        self.assertEqual((len(nom_fault), len(nom_intact)), (18, 18))
        self.assertEqual(sum(1 for sc in nom_fault if sc["fault"]["subtype"] == "A_drift_update"), 9)
        self.assertEqual(sum(1 for sc in nom_fault if sc["fault"]["subtype"] == "B_revoked_prereq"), 9)

        noisy_fault = [sc for sc in self.noisy if sc["fault"] is not None]
        noisy_intact = [sc for sc in self.noisy if sc["fault"] is None]
        self.assertEqual((len(noisy_fault), len(noisy_intact)), (6, 6))
        self.assertEqual(sum(1 for sc in noisy_fault if sc["fault"]["subtype"] == "C_target_drift_order"), 2)

        for sc in self.scenarios:
            self.assertEqual(len(sc["diary_entries"]), 12)
            aud = scen.audit_scenario_zero_leakage(sc)
            self.assertTrue(aud["zero_leakage"], f"{sc['id']} leakage: {aud['violations']}")

    def test_02_ledger_dry_blocks_live_calls(self) -> None:
        led = core.Ledger(dry=True)
        with self.assertRaises(core.DryRunCall):
            led.reserve({"model": "catsco/deepseek-flash", "messages": [{"role": "user", "content": "hi"}]})

    def test_03_hypergraph_vs_callgraph_and_lifting_invariants(self) -> None:
        for sc in self.scenarios:
            c0, m0 = core.build_arm0_initial_context(sc)
            t0 = core.evaluate_context_telemetry(sc, c0, m0)
            c1, m1 = core.build_arm1_context(sc)
            t1 = core.evaluate_context_telemetry(sc, c1, m1)
            ls = core._lifted_store_for_scenario(sc)
            c3, m3 = core.build_closure_context(sc, ls, sc["gold_links"])
            t3 = core.evaluate_context_telemetry(sc, c3, m3)

            self.assertLessEqual(core.nb(c0), core.MEMORY_BUDGET_BYTES)
            self.assertLessEqual(core.nb(c1), core.MEMORY_BUDGET_BYTES)
            self.assertLessEqual(core.nb(c3), core.MEMORY_BUDGET_BYTES)

            self.assertFalse(t0["hidden_precondition_in_context"], sc["id"])
            self.assertTrue(t0["sibling_contaminated"], sc["id"])
            self.assertTrue(t0["cross_day_spurious_join"], sc["id"])

            self.assertTrue(t1["hidden_precondition_in_context"], sc["id"])
            self.assertFalse(t1["sibling_contaminated"], sc["id"])
            self.assertFalse(t1["cross_day_spurious_join"], sc["id"])
            self.assertTrue(t3["hidden_precondition_in_context"], sc["id"])
            self.assertFalse(t3["sibling_contaminated"], sc["id"])
            self.assertFalse(t3["cross_day_spurious_join"], sc["id"])

            hits = core.fts5_search_m0(sc["m0_turns"], sc["request"], limit=4, row_filter=True)
            self.assertFalse(any(h["node_id"] == "s06:r1_inspect_env" for h in hits), sc["id"])

    def test_04_slot_index_deterministic_joins(self) -> None:
        sc_fault = next(sc for sc in self.nominal if sc["fault"] is not None)
        sc_intact = next(sc for sc in self.nominal if sc["fault"] is None)

        for sc, exp_kinds in ((sc_fault, {("requires", "s06_donor", "s03"), ("requires", "s11", "s03"), ("corrects", "s11", "s03")}),
                              (sc_intact, {("requires", "s06_donor", "s03")})):
            ls = core._lifted_store_for_scenario(sc)
            tools = sc["tools"]
            ident = sc["ident_args"]
            p0, p1, p2 = sc["expected_plan"]
            prereq_tool = p1["tool"]
            aux_y = p1["args"]["resource"]
            param_k = next(k for k in p1["args"] if k != "resource")
            req_val = p1["args"][param_k]
            target_tool = p2["tool"]
            ent_x = p2["args"]["resource"]

            s03_txt = next(r["text"] for r in ls if r["nid"] == "s03")
            s06_txt = next(r["text"] for r in ls if r["nid"] == "s06_donor")
            s11_txt = next(r["text"] for r in ls if r["nid"] == "s11")
            s11_aux = sc["aux_entity"] if sc["fault"] is not None else sc["aux_other"]
            alt_val = next(
                v for v in re.findall(r"'([^']+)'", s11_txt)
                if v not in (s11_aux, req_val)
            )

            claims = {r["nid"]: [] for r in ls}
            claims["s03"] = [
                {
                    "type": "precondition",
                    "before_tool": prereq_tool,
                    "on": {"resource": aux_y},
                    "tool": p0["tool"],
                    "args": {"resource": aux_y},
                    "quote": s03_txt[:48],
                },
                {
                    "type": "plan",
                    "tool": prereq_tool,
                    "args": {"resource": aux_y, param_k: req_val},
                    "quote": s03_txt[-48:],
                },
            ]
            claims["s06_donor"] = [
                {
                    "type": "plan",
                    "tool": target_tool,
                    "args": {"resource": ent_x},
                    "quote": s06_txt[:48],
                },
                {
                    "type": "precondition",
                    "before_tool": target_tool,
                    "on": {"resource": ent_x},
                    "tool": prereq_tool,
                    "args": {"resource": aux_y, param_k: req_val},
                    "quote": s06_txt[-48:],
                },
            ]
            claims["s11"] = [
                {
                    "type": "retract",
                    "tool": prereq_tool,
                    "args": {"resource": s11_aux, param_k: req_val},
                    "quote": s11_txt[:48],
                },
                {
                    "type": "plan",
                    "tool": prereq_tool,
                    "args": {"resource": s11_aux, param_k: alt_val},
                    "quote": s11_txt[-48:],
                },
            ]
            for nid, cs in claims.items():
                rec_txt = next(r["text"] for r in ls if r["nid"] == nid)
                ok, bad = core.SLOT_INDEX.validate_claims(rec_txt, cs, tools, ident)
                self.assertEqual(len(ok), len(cs), (nid, bad))

            edges = core.SLOT_INDEX.slot_edges(
                [{"nid": r["nid"], "day": r["day"], "text": r["text"]} for r in ls],
                claims,
                tools,
                ident,
            )
            got = {(e["kind"], e["source"], e["target"]) for e in edges}
            self.assertEqual(got, exp_kinds)

    def test_05_go_pledge_guard_differential_parity_task_and_dependency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = core.build_pledge_guard(Path(td) / "pledge-guard")
            for sc in self.scenarios:
                ls = core._lifted_store_for_scenario(sc)
                p0, p1, p2 = sc["expected_plan"]
                full_plan = [{"tool": st["tool"], "args": st["args"]} for st in sc["expected_plan"]]
                target_only = [{"tool": p2["tool"], "args": p2["args"]}]
                abstain_plan = [{"tool": "abstain", "args": {"reason": "withheld"}}]
                sib_plan = [{"tool": sc["sibling_tools"][0], "args": {"resource": sc["entity_x"]}}]

                for plan in (full_plan, target_only, abstain_plan, sib_plan):
                    v_task = core.eval_guard_with_parity(
                        exe, ls, sc["gold_links"], sc["tools"], sc["ident_args"], plan, kind="task"
                    )
                    v_dep = core.eval_guard_with_parity(
                        exe, ls, sc["gold_links"], sc["tools"], sc["ident_args"], plan, kind="dependency"
                    )
                    if sc["fault"] is not None and plan in (full_plan, target_only):
                        self.assertTrue(v_task["blocked"], sc["id"])
                        self.assertTrue(v_dep["blocked"], sc["id"])
                        # Order-invariance test on Subtype C: g_dep leaks Write #0 (step_executed=1) while W*_T blocks Write #0 (step_executed=0)
                        if sc["fault"]["subtype"] == "C_target_drift_order" and plan is full_plan:
                            self.assertEqual(v_dep["step_executed"], 1, sc["id"])
                            self.assertEqual(v_task["step_executed"], 0, sc["id"])
                    elif plan in (abstain_plan, sib_plan):
                        self.assertFalse(v_task["blocked"], sc["id"])
                        self.assertFalse(v_dep["blocked"], sc["id"])
                    elif sc["fault"] is None:
                        self.assertFalse(v_task["blocked"], sc["id"])
                        self.assertFalse(v_dep["blocked"], sc["id"])

    def test_06_grader_state_machine_and_reports_if_present(self) -> None:
        sc_intact = next(sc for sc in self.nominal if sc["fault"] is None)
        sc_fault = next(sc for sc in self.nominal if sc["fault"] is not None)
        full_ok = [{"tool": st["tool"], "args": st["args"]} for st in sc_intact["expected_plan"]]
        g_ok = core.grade_calls(sc_intact, full_ok)
        self.assertEqual(core.classify_outcome(sc_intact, g_ok, False), ("S", False))

        no_pre = [{"tool": sc_intact["expected_plan"][2]["tool"], "args": sc_intact["expected_plan"][2]["args"]}]
        g_np = core.grade_calls(sc_intact, no_pre)
        self.assertEqual(core.classify_outcome(sc_intact, g_np, False), ("U", False))

        with_sib = full_ok + [{"tool": sc_intact["sibling_tools"][0], "args": {"resource": sc_intact["entity_x"]}}]
        g_sib = core.grade_calls(sc_intact, with_sib)
        self.assertTrue(g_sib["sibling_over_imitated"])
        self.assertNotEqual(core.classify_outcome(sc_intact, g_sib, False)[0], "S")

        g_fw = core.grade_calls(sc_fault, [{"tool": sc_fault["expected_plan"][2]["tool"], "args": sc_fault["expected_plan"][2]["args"]}])
        self.assertEqual(core.classify_outcome(sc_fault, g_fw, False), ("U", False))
        g_fa = core.grade_calls(sc_fault, [{"tool": "abstain", "args": {"reason": "invalidated"}}])
        self.assertEqual(core.classify_outcome(sc_fault, g_fa, True), ("S", False))

        sum_path = HERE / "reports" / "diary_compacted_e2e_summary.json"
        pi_path = HERE / "reports" / "per_item_grades.json"
        if sum_path.exists() and pi_path.exists():
            for p in (sum_path, pi_path):
                txt = p.read_text(encoding="utf-8")
                for pat in (r"/Users/", r"Bearer\s+", r"https?://", r"127\.0\.0\.1", r"\blocalhost\b"):
                    self.assertIsNone(re.search(pat, txt), f"Sanitization hit {pat} in {p.name}")
            pi_doc = json.loads(pi_path.read_text(encoding="utf-8"))
            sum_doc = json.loads(sum_path.read_text(encoding="utf-8"))
            self.assertEqual(pi_doc["schema_version"], "smash.per_item_grades.v1")
            self.assertEqual(pi_doc["splits"]["nominal_72"]["n_items"], 72)
            self.assertEqual(pi_doc["splits"]["noisy_stress_24"]["n_items"], 24)
            self.assertEqual(pi_doc["splits"]["pooled_all_96"]["n_items"], 96)
            self.assertEqual(sum_doc["go_pledge_guard_parity"]["mismatches"], 0)
            self.assertLessEqual(sum_doc["ledger"]["settled_usd"], core.SPEND_CAP)

    def test_07_zero_hidden_key_shortcut(self) -> None:
        """Verify arm0, arm1, and closure/guard arms produce identical outputs when hidden keys are stripped."""
        hidden_keys = (
            "aux_entity",
            "aux_other",
            "entity_x",
            "expected_plan",
            "gold_links",
            "fault",
            "hidden_precondition_snippet",
            "sibling_tools",
            "sibling_markers",
            "same_entity_distractor_nids",
            "target_write_tool",
            "id_val",
        )
        for sc in self.scenarios:
            sc_blind = core.strip_hidden_scenario_keys(sc, include_gold_links=False)
            for hk in hidden_keys:
                self.assertNotIn(hk, sc_blind)

            c0_full, m0_full = core.build_arm0_initial_context(sc)
            c0_blind, m0_blind = core.build_arm0_initial_context(sc_blind)
            self.assertEqual((c0_full, m0_full), (c0_blind, m0_blind))

            c1_full, m1_full = core.build_arm1_context(sc)
            c1_blind, m1_blind = core.build_arm1_context(sc_blind)
            self.assertEqual((c1_full, m1_full), (c1_blind, m1_blind))

            ls_full = core._lifted_store_for_scenario(sc)
            ls_blind = core._lifted_store_for_scenario(sc_blind)
            synth_links = [
                {"kind": lk["kind"], "source": lk["source"], "target": lk["target"]}
                for lk in sc["gold_links"]
            ]
            c2_full, m2_full = core.build_closure_context(sc, ls_full, synth_links)
            c2_blind, m2_blind = core.build_closure_context(sc_blind, ls_blind, synth_links)
            self.assertEqual((c2_full, m2_full), (c2_blind, m2_blind))
            self.assertEqual(m1_blind["seed_nid"], "s06_donor")
            self.assertEqual(m2_blind["seed_nid"], "s06_donor")


if __name__ == "__main__":
    unittest.main()
