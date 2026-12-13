"""$0 offline stdlib TDD suite for Repo-Compacted-SWE (300-PR Repo Bank -> 50 Held-Out Issues)."""
from __future__ import annotations

import copy
import json
import re
import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chg_core  # noqa: E402
import repo_swe_hypergraph as rsh  # noqa: E402


def _clone_session_with_uuid(sess: dict[str, Any]) -> tuple[rsh.SessionHypergraph, dict[str, Any], dict[str, str]]:
    """Rename every node ID, hyperedge call_id, checkpoint ID, and diary nid to fresh uuid4().hex."""
    orig_hg: rsh.SessionHypergraph = sess["hypergraph"]
    node_phi = {nid: uuid.uuid4().hex for nid in orig_hg.node_order}
    he_phi = {hid: uuid.uuid4().hex for hid in orig_hg.hyperedges}
    cp_phi = {cpid: uuid.uuid4().hex for cpid in orig_hg.checkpoints}
    dy_nid = uuid.uuid4().hex
    all_phi = {**node_phi, **he_phi, **cp_phi, sess["diary_entry"]["nid"]: dy_nid}

    new_hg = rsh.SessionHypergraph(uuid.uuid4().hex)
    for nid in orig_hg.node_order:
        nd = orig_hg.nodes[nid]
        new_hg.add_node(chg_core.ArtifactNode(node_phi[nid], nd.kind, nd.text, nd.entities))
    for cid, rid in orig_hg.func_edges.items():
        new_hg.add_func_edge(node_phi[cid], node_phi[rid])
    for hid, h in orig_hg.hyperedges.items():
        if h.checkpoint_ref is None:
            new_hg.add_hyperedge(
                chg_core.Hyperedge(
                    call_id=he_phi[hid],
                    vis_ids=tuple(node_phi[v] for v in h.vis_ids),
                    out_ids=tuple(node_phi[o] for o in h.out_ids),
                    checkpoint_ref=None,
                ),
                active_window=tuple(node_phi[v] for v in orig_hg.active_windows[hid]),
            )
    for cpid, cp in orig_hg.checkpoints.items():
        cov = tuple(node_phi[x] for x in cp.covered_node_ids)
        new_cp = chg_core.CheckpointRecord(
            checkpoint_id=cp_phi[cpid],
            revision=cp.revision,
            session_id=new_hg.session_id,
            previous_checkpoint_ref=None,
            summary_node_id=node_phi[cp.summary_node_id],
            summary_sha256=cp.summary_sha256,
            covered_node_ids=cov,
            covered_subgraph_hash=rsh.sha256_prefixed("|".join(cov)),
            last_message_refs=tuple(node_phi[x] for x in cp.last_message_refs),
        )
        new_hg.register_checkpoint(new_cp)
    for hid, h in orig_hg.hyperedges.items():
        if h.checkpoint_ref is not None:
            new_hg.add_hyperedge(
                chg_core.Hyperedge(
                    call_id=he_phi[hid],
                    vis_ids=tuple(node_phi[v] for v in h.vis_ids),
                    out_ids=tuple(node_phi[o] for o in h.out_ids),
                    checkpoint_ref=cp_phi[h.checkpoint_ref],
                ),
                active_window=tuple(node_phi[v] for v in orig_hg.active_windows[hid]),
            )

    new_diary = copy.deepcopy(sess["diary_entry"])
    new_diary["nid"] = dy_nid
    new_diary["diary_anchor"] = node_phi[sess["diary_entry"]["diary_anchor"]]
    return new_hg, new_diary, all_phi


class TestRepoSWELocalHypergraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rsh.LEDGER.dry = True
        try:
            cls.ds = chg_core.load_compacted_swe_dataset()
            cls.heldout = cls.ds["heldout"]
            cls.bank_ctx = rsh.build_repo_memory_banks()
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            raise unittest.SkipTest(f"local raw SWE-ContextBench cache not present in CI: {exc}")

    def test_01_zero_related_pr_leakage_in_repo_banks(self) -> None:
        """Test 1: Zero related_PR-only files, patches, F2P tests, or oracle pair hints leak into query-time inputs."""
        self.assertEqual(self.bank_ctx["n_experience_prs"], 300)
        self.assertEqual(len(self.bank_ctx["banks_by_repo"]), 12)
        self.assertEqual(len(self.heldout), 50)

        expected_repo_counts = {
            "django/django": 114,
            "sympy/sympy": 77,
            "matplotlib/matplotlib": 23,
            "scikit-learn/scikit-learn": 23,
            "pytest-dev/pytest": 17,
            "sphinx-doc/sphinx": 16,
            "astropy/astropy": 6,
            "psf/requests": 6,
            "pylint-dev/pylint": 6,
            "pydata/xarray": 5,
            "mwaskom/seaborn": 4,
            "pallets/flask": 3,
        }
        got_counts = {r: len(b["sessions"]) for r, b in self.bank_ctx["banks_by_repo"].items()}
        self.assertEqual(got_counts, expected_repo_counts)

        # Build corpus per repo strictly from experience PR raw blobs for provenance comparison
        raw = chg_core._read_swectx_raw()
        exp_raw_by_repo: dict[str, str] = {}
        exp_files_by_repo: dict[str, set[str]] = {}
        exp_f2p_by_repo: dict[str, set[str]] = {}
        for r in raw["experience"]:
            rp = r["repo"]
            exp_raw_by_repo[rp] = exp_raw_by_repo.get(rp, "") + "\n" + "\n".join(
                [r["instance_id"], r.get("problem_statement") or "", r.get("patch") or "", r.get("test_patch") or ""]
            )
            ep = chg_core.parse_unified_patch(r.get("patch") or "", code_only=True)
            etp = chg_core.parse_unified_patch(r.get("test_patch") or "", code_only=False)
            exp_files_by_repo.setdefault(rp, set()).update(ep["all_files"] + etp["all_files"])
            exp_f2p_by_repo.setdefault(rp, set()).update(chg_core._parse_f2p(r.get("FAIL_TO_PASS")))

        for pair in self.heldout:
            rid = pair["related_instance_id"]
            repo = pair["repo"]
            bank = rsh._repo_bank_excluding_target(self.bank_ctx["banks_by_repo"][repo], exclude_id=rid)

            # Target related_PR must never be indexed in bank
            self.assertNotIn(rid, {s["instance_id"] for s in bank["sessions"]})

            # Query-time input strips all oracle & ground-truth fields
            vis = rsh.strip_eval_only_keys(pair)
            self.assertEqual(set(vis.keys()), {"repo", "related_instance_id", "rel_problem_statement"})

            # Check bank blob against related_PR-only artifacts
            bank_blob = "\n".join(
                [n.text for s in bank["sessions"] for n in s["hypergraph"].nodes.values()]
                + [t["text"] for t in bank["m0_turns"]]
                + [d["text"] for d in bank["diary_summaries"]]
            )
            if rid not in exp_raw_by_repo[repo]:
                self.assertNotIn(rid, bank_blob)
            for rf in pair["rel_code_files"] + pair["rel_test_files"]:
                if rf not in exp_files_by_repo[repo] and rf not in exp_raw_by_repo[repo]:
                    self.assertNotIn(rf, bank_blob, (rid, rf))
            for tf in pair["rel_f2p"]:
                if len(tf) >= 12 and tf not in exp_f2p_by_repo[repo] and tf not in exp_raw_by_repo[repo]:
                    self.assertNotIn(tf, bank_blob, (rid, tf))

            # Verify 0 oracle pair hint: changing experience_instance_id yields identical contexts
            pair_blind = dict(pair)
            pair_blind["experience_instance_id"] = "ORACLE_STRIPPED"
            vis_blind = rsh.strip_eval_only_keys(pair_blind)
            for arm in ("arm0_diary_summary", "g1_dataflow_cp", "g2_seq_turn_cp", "smash_hypergraph_lift"):
                c1, m1 = rsh.build_static_arm_context(vis, bank, arm)
                c2, m2 = rsh.build_static_arm_context(vis_blind, bank, arm)
                self.assertEqual(c1, c2, (rid, arm))
                self.assertEqual(m1, m2, (rid, arm))

    def test_02_physical_window_and_checkpoint_honesty(self) -> None:
        """Test 2: 300/300 sessions enforce 100% active_window vis_ids, covered_node_ids, last_message_refs & Out(h2) permutation invariance."""
        all_sessions = list(self.bank_ctx["sessions_by_id"].values())
        self.assertEqual(len(all_sessions), 300)

        seen_rotations: set[int] = set()
        seen_first_tools: set[str] = set()
        for sess in all_sessions:
            hg: rsh.SessionHypergraph = sess["hypergraph"]
            self.assertRegex(sess["diary_entry"]["nid"], r"^dy_[0-9a-f]{10}$")
            self.assertRegex(sess["checkpoint_id"], r"^cp_[0-9a-f]{10}$")
            for nid in hg.node_order:
                self.assertRegex(nid, r"^nd_[0-9a-f]{10}$")
            for hid in hg.hyperedges:
                self.assertRegex(hid, r"^he_[0-9a-f]{10}$")

            self.assertEqual(set(hg.active_windows.keys()), set(hg.hyperedges.keys()))
            self.assertEqual(len(hg.hyperedges), 2)
            h_list = list(hg.hyperedges.values())
            h1, h2 = h_list[0], h_list[1]
            self.assertEqual(h1.vis_ids, hg.active_windows[h1.call_id])
            self.assertEqual(h2.vis_ids, hg.active_windows[h2.call_id])
            self.assertIsNone(h1.checkpoint_ref)
            self.assertEqual(h2.checkpoint_ref, sess["checkpoint_id"])

            cp = hg.checkpoints[sess["checkpoint_id"]]
            self.assertEqual(cp.covered_node_ids, sess["wave1_node_ids"])
            self.assertEqual(cp.last_message_refs, h1.out_ids)
            self.assertEqual(h2.vis_ids, (sess["checkpoint_summary_id"], sess["m0_turns"][3]["node_id"]))
            self.assertEqual(len(h2.out_ids), 4)
            self.assertEqual(len(sess["m0_turns"]), 12)

            seen_rotations.add(sess["rot_idx"])
            seen_first_tools.add(hg.nodes[h2.out_ids[0]].text.split("(", 1)[0])

            # Structural topology verification
            l_hg = rsh.lift_subgraph_to_diary_node(hg, sess["diary_entry"], topology="hypergraph")
            l_g1 = rsh.lift_subgraph_to_diary_node(hg, sess["diary_entry"], topology="g1_dataflow_cp")
            l_g2 = rsh.lift_subgraph_to_diary_node(hg, sess["diary_entry"], topology="g2_seq_turn_cp")
            self.assertTrue(l_hg["has_wave1_code"])
            self.assertEqual(l_hg["neighbor_scans_count"], 0)
            self.assertTrue(set(sess["neighbor_node_ids"]).issubset(set(l_hg["excluded_siblings"])))
            self.assertFalse(l_g1["has_wave1_code"])
            self.assertTrue(l_g2["has_wave1_code"])
            self.assertEqual(l_g2["neighbor_scans_count"], 3)
            # In G2 reverse-chronological order, Wave-2 neighbor scans appear BEFORE Wave-1 inspection
            self.assertTrue(l_g2["pre_result_texts"][0].startswith("[Neighbor Module Scan |"))
            self.assertTrue(l_g2["pre_result_texts"][-1].startswith("[Wave-1 Code Inspection |"))

        self.assertEqual(seen_rotations, {0, 1, 2, 3})
        self.assertEqual(len(seen_first_tools), 3)  # finalize_pr_commit, scan_neighbor_module, check_regression_suite

        # Verify Out(h2) cyclic permutation invariance across all 4 rotations
        for sess in all_sessions[:12]:
            exp_item = sess["exp_item"]
            nb_objs = tuple(self.bank_ctx["sessions_by_id"][nid]["exp_item"] for nid in sess["neighbors"])
            base_hg = rsh.lift_subgraph_to_diary_node(sess["hypergraph"], sess["diary_entry"], topology="hypergraph")
            base_g1 = rsh.lift_subgraph_to_diary_node(sess["hypergraph"], sess["diary_entry"], topology="g1_dataflow_cp")
            base_g2 = rsh.lift_subgraph_to_diary_node(sess["hypergraph"], sess["diary_entry"], topology="g2_seq_turn_cp")
            for rot in range(4):
                alt = rsh.build_experience_session(exp_item, nb_objs, rot_idx=rot)
                alt_hg = rsh.lift_subgraph_to_diary_node(alt["hypergraph"], alt["diary_entry"], topology="hypergraph")
                alt_g1 = rsh.lift_subgraph_to_diary_node(alt["hypergraph"], alt["diary_entry"], topology="g1_dataflow_cp")
                alt_g2 = rsh.lift_subgraph_to_diary_node(alt["hypergraph"], alt["diary_entry"], topology="g2_seq_turn_cp")
                self.assertEqual(base_hg["text"], alt_hg["text"])
                self.assertEqual(base_hg["entities"], alt_hg["entities"])
                self.assertEqual(base_g1["text"], alt_g1["text"])
                self.assertEqual(set(base_g2["lifted_from_subgraph"]), set(alt_g2["lifted_from_subgraph"]))

        # Verify static contexts never exceed 2,600 B across all 50 heldout targets
        for pair in self.heldout:
            vis = rsh.strip_eval_only_keys(pair)
            bank = rsh._repo_bank_excluding_target(self.bank_ctx["banks_by_repo"][pair["repo"]], pair["related_instance_id"])
            for arm in ("arm0_diary_summary", "g1_dataflow_cp", "g2_seq_turn_cp", "smash_hypergraph_lift"):
                ctx, _ = rsh.build_static_arm_context(vis, bank, arm, max_bytes=rsh.MEMORY_BUDGET_BYTES)
                self.assertLessEqual(rsh.nb(ctx), rsh.MEMORY_BUDGET_BYTES)

    def test_03_random_uuid_node_id_isomorphism(self) -> None:
        """Test 3: Random uuid4().hex renaming across full repo banks yields byte-identical lifted texts across all 4 topologies."""
        topologies = ("hypergraph", "g1_dataflow_cp", "g2_seq_turn_cp", "g3_file_entity_cp")
        for repo in ("astropy/astropy", "matplotlib/matplotlib"):
            bank = self.bank_ctx["banks_by_repo"][repo]
            for sess in bank["sessions"]:
                rand_hg, rand_diary, phi = _clone_session_with_uuid(sess)
                orig_hg = sess["hypergraph"]
                orig_diary = sess["diary_entry"]
                for topo in topologies:
                    olift = rsh.lift_subgraph_to_diary_node(orig_hg, orig_diary, topology=topo)
                    rlift = rsh.lift_subgraph_to_diary_node(rand_hg, rand_diary, topology=topo)
                    # Modulo opaque Diary header ID (dy_... -> rand uuid)
                    o_txt_norm = olift["text"].replace(orig_diary["nid"], "<DY_ID>")
                    r_txt_norm = rlift["text"].replace(rand_diary["nid"], "<DY_ID>")
                    self.assertEqual(o_txt_norm, r_txt_norm, (sess["instance_id"], topo))
                    for field in ("intent_texts", "pre_result_texts", "action_text", "outcome_text", "entities", "has_wave1_code", "neighbor_scans_count"):
                        self.assertEqual(olift[field], rlift[field], (sess["instance_id"], topo, field))
                    self.assertEqual({phi[x] for x in olift["lifted_from_subgraph"]}, set(rlift["lifted_from_subgraph"]))
                    self.assertEqual({phi[x] for x in olift["excluded_siblings"]}, set(rlift["excluded_siblings"]))

    def test_04_dry_ledger_and_saved_report_integrity(self) -> None:
        """Test 4: $0 dry-run block and exact recomputation of saved summary & per_item_grades if present."""
        self.assertTrue(rsh.LEDGER.dry)
        self.assertAlmostEqual(rsh.SPEND_CAP, 1.60, places=6)
        self.assertEqual(rsh.MEMORY_BUDGET_BYTES, 2600)
        with self.assertRaises(chg_core.DryRunCall):
            rsh.LEDGER.reserve({"model": "catsco/deepseek-flash", "messages": [{"role": "user", "content": "ping"}]})

        if rsh.PER_ITEM_PATH.exists():
            pi_doc = json.loads(rsh.PER_ITEM_PATH.read_text(encoding="utf-8"))
            for orig_split in ("compacted_swe_heldout_100", "compacted_swe_dev_20", "appworld_24", "appworld_fail_enriched_12"):
                self.assertIn(orig_split, pi_doc["splits"])
            self.assertNotIn("real_swe_diary_48", pi_doc["splits"])

        if rsh.SUMMARY_PATH.exists() and rsh.RESULTS_CACHE_PATH.exists() and rsh.PER_ITEM_PATH.exists():
            for p in (rsh.SUMMARY_PATH, rsh.PER_ITEM_PATH):
                txt = p.read_text(encoding="utf-8")
                for pat in (r"/Users/", r"Bearer\s+", r"https?://", r"127\.0\.0\.1", r"\blocalhost\b"):
                    self.assertIsNone(re.search(pat, txt), f"Sanitization hit {pat} in {p.name}")

            saved_sum = json.loads(rsh.SUMMARY_PATH.read_text(encoding="utf-8"))
            recomputed = rsh.run_benchmark(
                self.heldout,
                models=rsh.ALLOWED_MODELS,
                allow_network=False,
                workers=1,
                write_reports=False,
            )
            self.assertEqual(saved_sum["arms"], recomputed["arms"])
            self.assertEqual(saved_sum["by_model"], recomputed["by_model"])
            self.assertEqual(saved_sum["paired_comparisons"], recomputed["paired_comparisons"])
            self.assertLessEqual(saved_sum["ledger"]["settled_usd"], rsh.SPEND_CAP)

            pi_doc = json.loads(rsh.PER_ITEM_PATH.read_text(encoding="utf-8"))
            split_doc = pi_doc["splits"]["repo_compacted_swe_100"]
            self.assertEqual(split_doc["n_items"], 100)
            for arm in rsh.ARMS:
                self.assertAlmostEqual(
                    split_doc["arms"][arm]["combined_loc_f1_pct"],
                    recomputed["arms"][arm]["combined_loc_f1_pct"],
                    places=2,
                )


class TestRepoSWECleanCloneSkip(unittest.TestCase):
    def test_setup_skips_cleanly_when_raw_cache_and_venv_absent(self) -> None:
        """Clean CI clones without gitignored runs/ cache or pyarrow must SkipTest rather than error."""
        from unittest import mock

        missing = HERE / "__nonexistent_ci_path__"
        with (
            mock.patch.object(chg_core, "SWECTX_CACHE_PATH", missing / "cache.json"),
            mock.patch.object(chg_core, "SWECTX_DIR", missing / "swectx"),
            mock.patch.object(chg_core, "CLBENCH_PY", missing / "python"),
            mock.patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}),
        ):
            with self.assertRaises(unittest.SkipTest):
                TestRepoSWELocalHypergraph.setUpClass()


if __name__ == "__main__":
    unittest.main()
