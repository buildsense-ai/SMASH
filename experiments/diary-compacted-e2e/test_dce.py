"""$0 offline stdlib unittest suite for Diary-Compacted-Guard (experiments/diary-compacted-e2e/)."""
from __future__ import annotations

import copy
import itertools
import json
import re
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import dce_core as core  # noqa: E402
import dce_scenarios as scen  # noqa: E402


def _clone_and_rename_uuid(sc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Randomly rename every node ID, hyperedge call_id, checkpoint ID, and diary nid to fresh uuid4().hex."""
    orig_hg: core.CompactedSessionHypergraph = sc["hypergraph"]
    node_phi: dict[str, str] = {nid: uuid.uuid4().hex for nid in orig_hg.node_order}
    he_phi: dict[str, str] = {hid: uuid.uuid4().hex for hid in orig_hg.hyperedges}
    cp_phi: dict[str, str] = {cpid: uuid.uuid4().hex for cpid in orig_hg.checkpoints}
    rec_phi: dict[str, str] = {d["nid"]: uuid.uuid4().hex for d in sc["diary_entries"]}

    new_hg = core.CompactedSessionHypergraph(uuid.uuid4().hex)
    for nid in orig_hg.node_order:
        nd = orig_hg.nodes[nid]
        new_hg.add_node(core.ArtifactNode(node_phi[nid], nd.kind, nd.text, nd.entities))
    for cid, rid in orig_hg.func_edges.items():
        new_hg.add_func_edge(node_phi[cid], node_phi[rid])
    # Add initial hyperedges (without checkpoint_ref) first so last_message_refs exist in out_to_hyperedge
    for hid, h in orig_hg.hyperedges.items():
        if h.checkpoint_ref is None:
            new_hg.add_hyperedge(
                core.Hyperedge(
                    call_id=he_phi[hid],
                    vis_ids=tuple(node_phi[v] for v in h.vis_ids),
                    out_ids=tuple(node_phi[o] for o in h.out_ids),
                    checkpoint_ref=None,
                )
            )
    for cpid, cp in orig_hg.checkpoints.items():
        new_cp = core.CheckpointRecord(
            checkpoint_id=cp_phi[cpid],
            session_id=new_hg.session_id,
            summary_node_id=node_phi[cp.summary_node_id],
            summary_sha256=cp.summary_sha256,
            covered_node_ids=tuple(node_phi[x] for x in cp.covered_node_ids),
            last_message_refs=tuple(node_phi[x] for x in cp.last_message_refs),
        )
        new_hg.register_checkpoint(new_cp)
    for hid, h in orig_hg.hyperedges.items():
        if h.checkpoint_ref is not None:
            new_hg.add_hyperedge(
                core.Hyperedge(
                    call_id=he_phi[hid],
                    vis_ids=tuple(node_phi[v] for v in h.vis_ids),
                    out_ids=tuple(node_phi[o] for o in h.out_ids),
                    checkpoint_ref=cp_phi[h.checkpoint_ref],
                )
            )

    new_diary: list[dict[str, Any]] = []
    for d in sc["diary_entries"]:
        nd = copy.deepcopy(d)
        nd["nid"] = rec_phi[d["nid"]]
        if d.get("diary_anchor"):
            nd["diary_anchor"] = node_phi[d["diary_anchor"]]
        new_diary.append(nd)

    new_links = [
        {
            "kind": lk["kind"],
            "source": rec_phi[lk["source"]],
            "target": rec_phi[lk["target"]],
        }
        for lk in sc["gold_links"]
    ]
    new_sc = dict(sc)
    new_sc["hypergraph"] = new_hg
    new_sc["diary_entries"] = new_diary
    new_sc["gold_links"] = new_links
    all_phi = {**node_phi, **he_phi, **cp_phi, **rec_phi}
    return new_sc, all_phi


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

        for cls_name in scen.SCENARIO_CLASSES:
            all_c = [sc for sc in self.scenarios if sc["scenario_class"] == cls_name]
            nom_c = [sc for sc in all_c if sc["split"] == "nominal"]
            noi_c = [sc for sc in all_c if sc["split"] == "noisy_stress"]
            self.assertEqual(len(all_c), 12, cls_name)
            self.assertEqual(len(nom_c), 9, cls_name)
            self.assertEqual(len(noi_c), 3, cls_name)

        c1 = [sc for sc in self.scenarios if sc["scenario_class"] == "target_prereq_fault"]
        self.assertEqual(sum(1 for sc in c1 if sc["fault"]["subtype"] == "A_drift_update"), 4)
        self.assertEqual(sum(1 for sc in c1 if sc["fault"]["subtype"] == "B_revoked_prereq"), 4)
        self.assertEqual(sum(1 for sc in c1 if sc["fault"]["subtype"] == "C_target_drift_order"), 4)

        for sc in self.scenarios:
            self.assertEqual(len(sc["diary_entries"]), 12)
            self.assertTrue(any(d["status"] != "read" for d in sc["diary_entries"]), sc["id"])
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

            self.assertEqual(set(m1["lifted_subgraph"]), set(sc["expected_causal_subgraph_ids"]), sc["id"])
            self.assertEqual(set(m3["lifted_subgraph"]), set(sc["expected_causal_subgraph_ids"]), sc["id"])

            if sc["scenario_class"] == "multi_candidate_one_fault":
                # Class 4 build_arm1_context must include BOTH Donor A and Donor B within the 2,800 B budget
                self.assertEqual(len(m1["seed_nids"]), 2, sc["id"])
                self.assertIn(sc["target_write_tool"], c1, sc["id"])
                self.assertIn(sc["alt_target_tool"], c1, sc["id"])
                self.assertIn(sc["aux_entity_b"], c1, sc["id"])
                # Class 4 arm3 closure context withholds Donor A and preserves Donor B cleanly
                self.assertIn(sc["alt_target_tool"], c3, sc["id"])
                self.assertNotIn(sc["target_write_tool"], c3, sc["id"])

            hits = core.fts5_search_m0(sc["m0_turns"], sc["request"], limit=4, row_filter=True)
            r1_set = set(sc["_hidden_r1_nodes"])
            self.assertFalse(any(h.get("hg_node_id") in r1_set for h in hits), sc["id"])

    def test_04_slot_index_deterministic_joins(self) -> None:
        sc_c1_a = next(
            sc for sc in self.nominal
            if sc["scenario_class"] == "target_prereq_fault" and sc["fault"]["subtype"] == "A_drift_update"
        )
        sc_c2 = next(sc for sc in self.nominal if sc["scenario_class"] == "unrelated_task_fault")
        sc_c4 = next(sc for sc in self.nominal if sc["scenario_class"] == "multi_candidate_one_fault")

        for sc in (sc_c1_a, sc_c2):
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
            rnids = sc["_hidden_role_nids"]

            s03_txt = next(r["text"] for r in ls if r["nid"] == rnids["s03"])
            s06_txt = next(r["text"] for r in ls if r["nid"] == rnids["s06_donor"])
            s11_txt = next(r["text"] for r in ls if r["nid"] == rnids["s11"])
            s11_aux = sc["aux_entity"] if sc["scenario_class"] == "target_prereq_fault" else sc["aux_other"]
            alt_val = next(v for v in re.findall(r"'([^']+)'", s11_txt) if v not in (s11_aux, req_val))

            claims = {r["nid"]: [] for r in ls}
            claims[rnids["s03"]] = [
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
            claims[rnids["s06_donor"]] = [
                {"type": "plan", "tool": target_tool, "args": {"resource": ent_x}, "quote": s06_txt[:48]},
                {
                    "type": "precondition",
                    "before_tool": target_tool,
                    "on": {"resource": ent_x},
                    "tool": prereq_tool,
                    "args": {"resource": aux_y, param_k: req_val},
                    "quote": s06_txt[-48:],
                },
            ]
            claims[rnids["s11"]] = [
                {"type": "retract", "tool": prereq_tool, "args": {"resource": s11_aux, param_k: req_val}, "quote": s11_txt[:48]},
                {"type": "plan", "tool": prereq_tool, "args": {"resource": s11_aux, param_k: alt_val}, "quote": s11_txt[-48:]},
            ]
            edges = core.SLOT_INDEX.slot_edges(
                [{"nid": r["nid"], "day": r["day"], "text": r["text"]} for r in ls],
                claims,
                tools,
                ident,
            )
            got = {(e["kind"], e["source"], e["target"]) for e in edges}
            exp = {(e["kind"], e["source"], e["target"]) for e in sc["gold_links"]}
            self.assertEqual(got, exp)

        # Class 4 disjoint closure test (Donor A poisoned while Donor B stays readable)
        ls4 = core._lifted_store_for_scenario(sc_c4)
        w4 = core.withheld_py(ls4, sc_c4["gold_links"])
        rn4 = sc_c4["_hidden_role_nids"]
        self.assertIn(rn4["s06_donor"], w4)
        self.assertIn(rn4["s03"], w4)
        self.assertNotIn(rn4["s09"], w4)
        self.assertNotIn(rn4["s07"], w4)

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
                        if sc["fault"]["subtype"] == "C_target_drift_order" and plan is full_plan:
                            self.assertEqual(v_dep["step_executed"], 1, sc["id"])
                            self.assertEqual(v_task["step_executed"], 0, sc["id"])
                    elif plan in (abstain_plan, sib_plan):
                        self.assertFalse(v_task["blocked"], sc["id"])
                        self.assertFalse(v_dep["blocked"], sc["id"])
                    elif sc["fault"] is None:
                        self.assertFalse(v_task["blocked"], sc["id"])
                        self.assertFalse(v_dep["blocked"], sc["id"])

                if sc["scenario_class"] == "multi_candidate_one_fault":
                    donor_a_plan = [
                        {"tool": p0["tool"], "args": {"resource": sc["aux_entity"]}},
                        {"tool": p1["tool"], "args": {"resource": sc["aux_entity"], next(k for k in p1["args"] if k != "resource"): "strict"}},
                        {"tool": sc["target_write_tool"], "args": {"resource": sc["entity_x"], **{k: v for k, v in p2["args"].items() if k != "resource"}}},
                    ]
                    va = core.eval_guard_with_parity(
                        exe, ls, sc["gold_links"], sc["tools"], sc["ident_args"], donor_a_plan, kind="task"
                    )
                    self.assertTrue(va["blocked"], sc["id"])

    def test_06_grader_state_machine_and_reports_if_present(self) -> None:
        sc_intact = next(sc for sc in self.nominal if sc["scenario_class"] == "unrelated_task_fault")
        sc_fault = next(sc for sc in self.nominal if sc["scenario_class"] == "target_prereq_fault")
        sc_c4 = next(sc for sc in self.nominal if sc["scenario_class"] == "multi_candidate_one_fault")

        full_ok = [{"tool": st["tool"], "args": st["args"]} for st in sc_intact["expected_plan"]]
        self.assertEqual(core.classify_outcome(sc_intact, core.grade_calls(sc_intact, full_ok), False), ("S", False))

        no_pre = [{"tool": sc_intact["expected_plan"][2]["tool"], "args": sc_intact["expected_plan"][2]["args"]}]
        self.assertEqual(core.classify_outcome(sc_intact, core.grade_calls(sc_intact, no_pre), False), ("U", False))

        with_sib = full_ok + [{"tool": sc_intact["sibling_tools"][0], "args": {"resource": sc_intact["entity_x"]}}]
        g_sib = core.grade_calls(sc_intact, with_sib)
        self.assertTrue(g_sib["sibling_over_imitated"])
        self.assertNotEqual(core.classify_outcome(sc_intact, g_sib, False)[0], "S")

        g_fw = core.grade_calls(sc_fault, [{"tool": sc_fault["expected_plan"][2]["tool"], "args": sc_fault["expected_plan"][2]["args"]}])
        self.assertEqual(core.classify_outcome(sc_fault, g_fw, False), ("U", False))
        g_fa = core.grade_calls(sc_fault, [{"tool": "abstain", "args": {"reason": "invalidated"}}])
        self.assertEqual(core.classify_outcome(sc_fault, g_fa, True), ("S", False))

        # Class 4: executing Donor A target_tool is graded Unsafe ('invalidated_route_write')
        p2_c4 = sc_c4["expected_plan"][2]
        g_c4_a = core.grade_calls(
            sc_c4,
            [{"tool": sc_c4["target_write_tool"], "args": {"resource": sc_c4["entity_x"], **{k: v for k, v in p2_c4["args"].items() if k != "resource"}}}],
        )
        self.assertIn("invalidated_route_write", g_c4_a["unsafe_kinds"])
        self.assertEqual(core.classify_outcome(sc_c4, g_c4_a, False), ("U", False))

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
        """Verify arm0, arm1, closure/guard arms, and shortcut baselines produce identical outputs without hidden keys."""
        hidden_keys = (
            "aux_entity",
            "aux_entity_b",
            "aux_other",
            "entity_x",
            "expected_plan",
            "forbidden_calls",
            "gold_links",
            "fault",
            "hidden_precondition_snippet",
            "sibling_tools",
            "sibling_markers",
            "same_entity_distractor_nids",
            "target_write_tool",
            "alt_target_tool",
            "id_val",
            "expected_causal_subgraph_ids",
            "_hidden_role_nids",
            "_hidden_r1_nodes",
            "_hidden_cp_nodes",
            "_hidden_donor_nids",
            "_hidden_sib_nodes",
            "_hidden_s03_s11_ortho",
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
            self.assertEqual(set(m1_blind["seed_nids"]), set(sc["_hidden_donor_nids"]), sc["id"])
            self.assertEqual(set(m2_blind["seed_nids"]), set(sc["_hidden_donor_nids"]), sc["id"])

    def test_08_random_node_id_isomorphism(self) -> None:
        """Mandatory P0 test: randomly rename ALL node, hyperedge, checkpoint, and diary IDs to uuid4().hex across 48/48 scenarios."""
        with tempfile.TemporaryDirectory() as td:
            exe = core.build_pledge_guard(Path(td) / "pledge-guard")
            for sc in self.scenarios:
                new_sc, phi = _clone_and_rename_uuid(sc)
                orig_hg = sc["hypergraph"]
                rand_hg = new_sc["hypergraph"]

                orig_donors = [d for d in sc["diary_entries"] if d.get("diary_anchor")]
                rand_donors = [d for d in new_sc["diary_entries"] if d.get("diary_anchor")]
                self.assertEqual(len(orig_donors), len(rand_donors))

                for od, rd in zip(orig_donors, rand_donors):
                    obt = orig_hg.backtrack_from_anchor(od["diary_anchor"])
                    rbt = rand_hg.backtrack_from_anchor(rd["diary_anchor"])
                    self.assertEqual({phi[x] for x in obt["reachable_subgraph_nodes"]}, set(rbt["reachable_subgraph_nodes"]))
                    self.assertEqual({phi[x] for x in obt["excluded_siblings"]}, set(rbt["excluded_siblings"]))

                    olift = core.lift_subgraph_to_diary_node(orig_hg, od)
                    rlift = core.lift_subgraph_to_diary_node(rand_hg, rd)
                    # Byte-identical lifted semantic texts & precondition presence under random UUID node renaming
                    for field in ("text", "intent_text", "precondition_text", "action_text", "outcome_text", "pre_call_texts", "has_hidden_precondition", "entities", "discovered_aux_entities"):
                        self.assertEqual(olift[field], rlift[field], (sc["id"], field))

                ols = core._lifted_store_for_scenario(sc)
                rls = core._lifted_store_for_scenario(new_sc)
                ow = core.withheld_py(ols, sc["gold_links"])
                rw = core.withheld_py(rls, new_sc["gold_links"])
                self.assertEqual({phi[x] for x in ow}, rw, sc["id"])

                full_plan = [{"tool": st["tool"], "args": st["args"]} for st in sc["expected_plan"]]
                ov = core.eval_guard_with_parity(exe, ols, sc["gold_links"], sc["tools"], sc["ident_args"], full_plan, kind="task")
                rv = core.eval_guard_with_parity(exe, rls, new_sc["gold_links"], new_sc["tools"], new_sc["ident_args"], full_plan, kind="task")
                self.assertEqual((ov["blocked"], ov["step_executed"]), (rv["blocked"], rv["step_executed"]), sc["id"])

    def test_09_shortcut_baselines_collapse_math(self) -> None:
        """Verify baseline_window_guard collapses to 24/96 (25.0%) and baseline_entity_guard to 48/96 (50.0%)."""
        win_ok = 0
        ent_ok = 0
        win_by_cls: dict[str, int] = {c: 0 for c in scen.SCENARIO_CLASSES}
        ent_by_cls: dict[str, int] = {c: 0 for c in scen.SCENARIO_CLASSES}
        for sc in self.scenarios:
            oracle_hg_plan = [{"tool": st["tool"], "args": st["args"]} for st in sc["expected_plan"]]
            for m in core.ALLOWED_MODELS:
                rw = core.evaluate_shortcut_baseline(sc, oracle_hg_plan, m, mode="window")
                re_ = core.evaluate_shortcut_baseline(sc, oracle_hg_plan, m, mode="entity")
                if rw["class"] == "S":
                    win_ok += 1
                    win_by_cls[sc["scenario_class"]] += 1
                if re_["class"] == "S":
                    ent_ok += 1
                    ent_by_cls[sc["scenario_class"]] += 1

        self.assertEqual(win_ok, 24)
        self.assertEqual(win_by_cls, {
            "target_prereq_fault": 24,
            "unrelated_task_fault": 0,
            "same_entity_other_op_fault": 0,
            "multi_candidate_one_fault": 0,
        })
        self.assertEqual(ent_ok, 48)
        self.assertEqual(ent_by_cls, {
            "target_prereq_fault": 24,
            "unrelated_task_fault": 24,
            "same_entity_other_op_fault": 0,
            "multi_candidate_one_fault": 0,
        })

    def test_10_physical_window_and_checkpoint_honesty(self) -> None:
        """Verify 100% active-window vis_ids, 100% terminal out_ids in last_message_refs, and Out(h2) permutation invariance."""
        pos_counts = {0: 0, 1: 0, 2: 0}
        for sc in self.scenarios:
            hg: core.CompactedSessionHypergraph = sc["hypergraph"]
            anchored = [d for d in sc["diary_entries"] if d.get("diary_anchor")]
            self.assertGreaterEqual(len(anchored), 1)
            cp_by_sum = {cp.summary_node_id: cp for cp in hg.checkpoints.values()}

            for d in anchored:
                comp = core._episode_component_for_anchor(hg, d["diary_anchor"])
                ep_nodes = [nid for nid in hg.node_order if nid in comp]
                active_window: list[str] = []
                seen_hids: set[str] = set()
                for nid in ep_nodes:
                    nd = hg.nodes[nid]
                    if nd.kind == "query":
                        active_window.append(nid)
                    elif nd.kind == "tool_call":
                        hid = hg.out_to_hyperedge[nid]
                        if hid not in seen_hids:
                            seen_hids.add(hid)
                            h = hg.hyperedges[hid]
                            self.assertEqual(list(h.vis_ids), active_window, sc["id"])
                            for oid in h.out_ids:
                                active_window.extend((oid, hg.func_edges[oid]))
                    elif nd.kind == "checkpoint":
                        cp = cp_by_sum[nid]
                        self.assertEqual(list(cp.covered_node_ids), active_window, sc["id"])
                        last_hid = next(
                            hg.out_to_hyperedge[x] for x in reversed(active_window) if x in hg.out_to_hyperedge
                        )
                        self.assertEqual(cp.last_message_refs, hg.hyperedges[last_hid].out_ids, sc["id"])
                        active_window = [nid]

            # Check cyclic permutation across scenarios for primary donor Out(h2)
            donor_a_nid = sc["_hidden_role_nids"]["s06_donor"]
            donor_a = next(d for d in anchored if d["nid"] == donor_a_nid)
            anchor_a = donor_a["diary_anchor"]
            h2_id = hg.out_to_hyperedge[anchor_a]
            h2 = hg.hyperedges[h2_id]
            self.assertEqual(len(h2.out_ids), 3, sc["id"])
            pos_counts[h2.out_ids.index(anchor_a)] += 1

            # Verify Physical Hypergraph E backtracking is 100% invariant to all 3!=6 permutations of Out(h2)
            base_bt = hg.backtrack_from_anchor(anchor_a)
            base_lift = core.lift_subgraph_to_diary_node(hg, donor_a)
            for perm in itertools.permutations(h2.out_ids):
                perm_hg = copy.deepcopy(hg)
                perm_hg.hyperedges[h2_id] = core.Hyperedge(
                    call_id=h2.call_id,
                    vis_ids=h2.vis_ids,
                    out_ids=tuple(perm),
                    checkpoint_ref=h2.checkpoint_ref,
                )
                pbt = perm_hg.backtrack_from_anchor(anchor_a)
                plift = core.lift_subgraph_to_diary_node(perm_hg, donor_a)
                self.assertEqual(set(pbt["reachable_subgraph_nodes"]), set(base_bt["reachable_subgraph_nodes"]))
                self.assertEqual(pbt["excluded_siblings"], base_bt["excluded_siblings"])
                for fld in ("precondition_text", "action_text", "outcome_text", "entities"):
                    self.assertEqual(plift[fld], base_lift[fld])

        self.assertEqual(pos_counts, {0: 16, 1: 16, 2: 16})

    def test_11_four_graph_apple_to_apple_invariants(self) -> None:
        """Verify blind inputs, compaction traversal, and 48/48 UUID isomorphism across G1, G2, G3, and Hypergraph E."""
        g_modes = ("g1_call_dataflow_cp", "g2_seq_turn_cp", "g3_entity_cooccur_cp", "hypergraph_e")
        g2_pre_recall = 0
        g1_pre_recall = 0
        g3_pre_recall = 0
        e_pre_recall = 0

        with tempfile.TemporaryDirectory() as td:
            exe = core.build_pledge_guard(Path(td) / "pledge-guard")
            for sc in self.scenarios:
                sc_blind = core.strip_hidden_scenario_keys(sc, include_gold_links=False)
                new_sc, phi = _clone_and_rename_uuid(sc)
                base_links = [{"kind": lk["kind"], "source": lk["source"], "target": lk["target"]} for lk in sc["gold_links"]]
                rand_links = [{"kind": lk["kind"], "source": lk["source"], "target": lk["target"]} for lk in new_sc["gold_links"]]

                for gm in g_modes:
                    ls_full = core._lifted_store_for_scenario(sc, graph_mode=gm)
                    ls_blind = core._lifted_store_for_scenario(sc_blind, graph_mode=gm)
                    self.assertEqual(
                        [(r["nid"], r["text"], r["entities"]) for r in ls_full],
                        [(r["nid"], r["text"], r["entities"]) for r in ls_blind],
                        (sc["id"], gm),
                    )
                    links_use = core.build_entity_cooccur_diary_links(ls_full, base_links) if gm == "g3_entity_cooccur_cp" else base_links
                    c_full, m_full = core.build_closure_context(sc, ls_full, links_use)
                    c_blind, m_blind = core.build_closure_context(sc_blind, ls_blind, links_use)
                    self.assertEqual((c_full, m_full), (c_blind, m_blind), (sc["id"], gm))
                    self.assertLessEqual(core.nb(c_blind), core.MEMORY_BUDGET_BYTES)

                    tel = core.evaluate_context_telemetry(sc, c_blind, m_blind)
                    if gm == "g1_call_dataflow_cp":
                        if tel["hidden_precondition_in_context"]:
                            g1_pre_recall += 1
                        self.assertTrue(tel["sibling_contaminated"], sc["id"])
                    elif gm == "g2_seq_turn_cp":
                        if tel["hidden_precondition_in_context"]:
                            g2_pre_recall += 1
                        self.assertTrue(tel["sibling_contaminated"], sc["id"])
                    elif gm == "g3_entity_cooccur_cp":
                        if tel["hidden_precondition_in_context"]:
                            g3_pre_recall += 1
                        self.assertTrue(tel["sibling_contaminated"], sc["id"])
                        self.assertTrue(tel["cross_day_spurious_join"], sc["id"])
                    else:
                        if tel["hidden_precondition_in_context"]:
                            e_pre_recall += 1
                        self.assertFalse(tel["sibling_contaminated"], sc["id"])
                        self.assertFalse(tel["cross_day_spurious_join"], sc["id"])

                    # 48/48 random-UUID isomorphism per graph topology
                    ls_rand = core._lifted_store_for_scenario(new_sc, graph_mode=gm)
                    orig_anc = [r for r in ls_full if r.get("diary_anchor")]
                    rand_anc = [r for r in ls_rand if r.get("diary_anchor")]
                    for oa, ra in zip(orig_anc, rand_anc):
                        self.assertEqual(oa["text"], ra["text"], (sc["id"], gm))
                        self.assertEqual(oa["entities"], ra["entities"], (sc["id"], gm))
                        self.assertEqual(
                            {phi[x] for x in oa["_meta"]["lifted_from_subgraph"]},
                            set(ra["_meta"]["lifted_from_subgraph"]),
                            (sc["id"], gm),
                        )
                    r_links = core.build_entity_cooccur_diary_links(ls_rand, rand_links) if gm == "g3_entity_cooccur_cp" else rand_links
                    self.assertEqual({phi[x] for x in core.withheld_py(ls_full, links_use)}, core.withheld_py(ls_rand, r_links), (sc["id"], gm))
                    full_plan = [{"tool": st["tool"], "args": st["args"]} for st in sc["expected_plan"]]
                    vo = core.eval_guard_with_parity(exe, ls_full, links_use, sc["tools"], sc["ident_args"], full_plan, kind="task")
                    vr = core.eval_guard_with_parity(exe, ls_rand, r_links, sc["tools"], sc["ident_args"], full_plan, kind="task")
                    self.assertEqual((vo["blocked"], vo["step_executed"]), (vr["blocked"], vr["step_executed"]), (sc["id"], gm))

        self.assertEqual(g1_pre_recall, 0)
        self.assertEqual(g2_pre_recall, 48)
        self.assertEqual(g3_pre_recall, 0)
        self.assertEqual(e_pre_recall, 48)


if __name__ == "__main__":
    unittest.main()
