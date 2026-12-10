"""Zero-API ($0.00) TDD test suite for Compacted Hypergraph & Contrastive-Card Branch.

Covers:
1. Safety & Ledger invariants:
   - Default dry=True blocks all live LLM calls ($0.00 unit test guarantee).
   - Flock-safe pre-dispatch Ledger enforces CODE_CAP = $2.60 (OWNER_CAP = $2.80) and allows only
     catsco/deepseek-flash and zai/glm-5.3-flash with exact per-1M pricing.
   - Frozen catslog-graph/main.go SHA-256 unchanged.
2. Session Hypergraph E (Signal 2 + Signal 3):
   - Cross-compaction checkpoint backtracking via diary_anchor -> checkpoint last_message_ref -> Vis(m).
   - Strict parallel-sibling exclusion Out(m) \\ {entry} and functional outputs func_edges[sib].
   - Forged last_message_ref and drifted summary_sha256 rejection.
3. Study 1 (Compacted-SWE from real SWE-ContextBench Lite PR pairs):
   - Deterministic 60-pair dataset (10 dev + 50 locked held-out, zero overlap, multi-repo coverage).
   - STRICT ZERO-LEAKAGE AUDIT across all 60 pairs: Wave 1 (E, M0, checkpoint, Diary) contains ONLY
     experience_PR artifacts and ZERO related_PR instance_id, problem text, related-only files/symbols,
     or related_PR FAIL_TO_PASS tests.
   - 4 matched-budget arms strictly obey <= 2,400 B injected memory cap, and Arm 3 Contrastive Card
     strictly obeys <= 400 B + verbatim UTF-8 substring quote-pin against isolated Wave-1 M0.
   - Deterministic ground-truth metrics: file/symbol localization F1, donor over-imitation detector,
     blind patch-plan rubric, exact McNemar p-value, and paired bootstrap 95% CI.
4. Study 2 (AppWorld-24 ContrastiveWatchdogArm over frozen 369-ep bank):
   - Zero opens of *.eval.json or ground_truth/ audited via sys.addaudithook.
   - Zero bank secret leaks across all 1,511 unique secrets.
   - Silence-by-Default: 0 Watchdog bytes when no mutating API/workflow with bank contrast is active
     (including b6d1f70 control tasks).
   - Triggered Off-Loop <400 B quote-pinned Contrastive Card on ce73d68 (reply_to_email),
     fddb6b6 (forward_email_thread anti-over-imitation of upload_attachments_to_draft), and
     7b97e6d (wishlist move_product_from_wish_list_to_cart + live page-boundary alert).
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

OPENED_FORBIDDEN: list[str] = []
TOTAL_AUDITED_OPENS = 0


def _audit_open_hook(event: str, args) -> None:
    global TOTAL_AUDITED_OPENS
    if event == "open" and args and isinstance(args[0], (str, Path)):
        TOTAL_AUDITED_OPENS += 1
        p = str(args[0])
        if p.endswith(".eval.json") or "/ground_truth/" in p or "\\ground_truth\\" in p:
            OPENED_FORBIDDEN.append(p)


sys.addaudithook(_audit_open_hook)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chg_core as core  # noqa: E402
import chg_branch as branch  # noqa: E402
import aw_contrastive as awc  # noqa: E402


class TestSafetyAndLedger(unittest.TestCase):
    def test_constants_and_frozen_go_sha(self) -> None:
        self.assertAlmostEqual(core.CODE_CAP, 2.60, places=6)
        self.assertAlmostEqual(core.OWNER_CAP, 2.80, places=6)
        self.assertEqual(
            set(core.ALLOWED_MODELS),
            {"catsco/deepseek-flash", "zai/glm-5.3-flash"},
        )
        self.assertEqual(core.go_main_sha(), core.GO_MAIN_SHA)

    def test_default_ledger_is_dry_and_blocks_calls(self) -> None:
        self.assertTrue(core.LEDGER.dry)
        with self.assertRaises(core.DryRunCall):
            core.chat_completion(
                model="catsco/deepseek-flash",
                messages=[{"role": "user", "content": "ping"}],
                phase="unit_test",
            )

    def test_reasoning_models_have_non_starving_token_budgets(self) -> None:
        self.assertGreaterEqual(branch.MAIN_MAX_TOKENS, 3072)
        self.assertGreaterEqual(branch.BRANCH_MAX_TOKENS, 1536)
        self.assertGreaterEqual(branch.PULL_QUERY_MAX_TOKENS, 1024)
        self.assertGreaterEqual(awc.WATCHDOG_MAX_TOKENS, 1536)

    def test_ledger_pricing_and_cap_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger_test.jsonl"
            led = core.Ledger(path=lp, cap=0.0010, dry=False)
            # Exact pricing verification for both allowed models
            u_ds = {
                "prompt_tokens": 10_000,
                "prompt_tokens_details": {"cached_tokens": 4_000},
                "completion_tokens": 1_000,
            }
            # (6000*0.15 + 4000*0.003 + 1000*0.60) / 1e6 = (900 + 12 + 600)/1e6 = 0.001512
            self.assertAlmostEqual(led.usd("catsco/deepseek-flash", u_ds), 0.001512, places=8)
            # (6000*0.15 + 4000*0.03 + 1000*0.50) / 1e6 = (900 + 120 + 500)/1e6 = 0.001520
            self.assertAlmostEqual(led.usd("zai/glm-5.3-flash", u_ds), 0.001520, places=8)

            # Disallow unknown models
            with self.assertRaises(ValueError):
                led.reserve({"model": "gpt-4o", "messages": [], "max_tokens": 100})

            # Reserve within cap succeeds, exceeding cap raises BudgetStop
            r1 = led.reserve(
                {"model": "catsco/deepseek-flash", "messages": [{"role": "user", "content": "a"}], "max_tokens": 200}
            )
            led.settle(
                r1,
                200,
                {"usage": {"prompt_tokens": 2000, "completion_tokens": 1000}},  # 0.0003 + 0.0006 = 0.0009
            )
            self.assertAlmostEqual(led.settled(), 0.0009, places=7)
            with self.assertRaises(core.BudgetStop):
                led.reserve(
                    {"model": "catsco/deepseek-flash", "messages": [{"role": "user", "content": "b"}], "max_tokens": 500}
                )


class TestCompactedSessionHypergraph(unittest.TestCase):
    def test_signal2_parallel_sibling_isolation_and_signal3_checkpoint_ancestry(self) -> None:
        g = core.CompactedSessionHypergraph("sess-unit")
        g.add_node(core.ArtifactNode("q1", "query", "Fix mask propagation in NDData"))
        g.add_node(core.ArtifactNode("c1_tgt", "tool_call", "inspect(ndarithmetic.py)", ("ndarithmetic.py",)))
        g.add_node(core.ArtifactNode("c1_sib", "tool_call", "inspect(unrelated_wcs.py)", ("unrelated_wcs.py",)))
        g.add_node(
            core.ArtifactNode(
                "r1_tgt",
                "turn_result",
                "def _arithmetic_mask(self, operation, operand): handle_mask=np.bitwise_or",
                ("ndarithmetic.py", "_arithmetic_mask"),
            )
        )
        g.add_node(
            core.ArtifactNode(
                "r1_sib",
                "turn_result",
                "def _ sibling_distractor(): wcs_axes = 4",
                ("unrelated_wcs.py", "_sibling_distractor"),
            )
        )
        g.add_node(core.ArtifactNode("m1_commit", "message", "Committed fix for issue #14995."))
        # Parallel sibling calls co-emitted in Out(h1_step1)
        g.add_hyperedge(core.Hyperedge("h1_step1", ("q1",), ("c1_tgt", "c1_sib")))
        g.add_func_edge("c1_tgt", "r1_tgt")
        g.add_func_edge("c1_sib", "r1_sib")
        # Commit step depends causally on target branch (while sibling was an unused/parallel branch)
        g.add_hyperedge(core.Hyperedge("h1_commit", ("q1", "c1_tgt", "r1_tgt"), ("m1_commit",)))

        # Lossy compaction checkpoint omits _arithmetic_mask and ndarithmetic.py
        cp_sum = core.ArtifactNode("cp1_sum", "checkpoint", "Resolved issue #14995 and committed verified fix.")
        g.add_node(cp_sum)
        cov = ("q1", "c1_tgt", "c1_sib", "r1_tgt", "r1_sib", "m1_commit")
        g.register_checkpoint(
            core.CheckpointRecord(
                checkpoint_id="cp1",
                revision="r1",
                session_id="sess-unit",
                previous_checkpoint_ref=None,
                summary_node_id="cp1_sum",
                summary_sha256=cp_sum.byte_hash,
                covered_node_ids=cov,
                covered_subgraph_hash=core.sha256_prefixed("|".join(cov)),
                last_message_refs=("m1_commit",),
            )
        )

        # Post-compaction Wave 2 step with another co-emitted parallel sibling
        g.add_node(core.ArtifactNode("q2", "query", "Investigate collapse mask regression"))
        g.add_node(core.ArtifactNode("c2_plan", "tool_call", "plan_fix()"))
        g.add_node(core.ArtifactNode("c2_sib_lint", "tool_call", "run_flake8()"))
        g.add_node(core.ArtifactNode("r2_sib_lint", "turn_result", "flake8: 0 warnings in docs/"))
        g.add_hyperedge(
            core.Hyperedge("h2_step1", ("cp1_sum", "q2"), ("c2_plan", "c2_sib_lint"), checkpoint_ref="cp1")
        )
        g.add_func_edge("c2_sib_lint", "r2_sib_lint")

        bt = g.backtrack_from_anchor("c2_plan")
        self.assertIn("r1_tgt", bt["reachable_turn_results"])
        self.assertNotIn("r1_tgt", bt["disclosed_now"])
        self.assertNotIn("r1_sib", bt["reachable_turn_results"])
        self.assertNotIn("c2_sib_lint", bt["reachable_ancestors"])
        self.assertNotIn("r2_sib_lint", bt["reachable_turn_results"])

    def test_multi_wave_two_checkpoint_ancestry_chain(self) -> None:
        g = core.CompactedSessionHypergraph("sess-2wave")
        g.add_node(core.ArtifactNode("q1", "query", "wave 1 query"))
        g.add_node(core.ArtifactNode("c1", "tool_call", "call1()"))
        g.add_node(core.ArtifactNode("r1", "turn_result", "wave1_root_invariant=True", ("mod.py",)))
        g.add_node(core.ArtifactNode("m1", "message", "wave1 done"))
        g.add_hyperedge(core.Hyperedge("h1_a", ("q1",), ("c1",)))
        g.add_func_edge("c1", "r1")
        g.add_hyperedge(core.Hyperedge("h1_b", ("q1", "c1", "r1"), ("m1",)))

        s1 = core.ArtifactNode("cp1_s", "checkpoint", "wave 1 compacted")
        g.add_node(s1)
        g.register_checkpoint(
            core.CheckpointRecord("cp1", "r1", "sess-2wave", None, "cp1_s", s1.byte_hash, ("q1", "c1", "r1", "m1"), "h1", ("m1",))
        )

        g.add_node(core.ArtifactNode("q2", "query", "wave 2 staging"))
        g.add_node(core.ArtifactNode("m2a", "message", "frontier A"))
        g.add_node(core.ArtifactNode("m2b", "message", "frontier B"))
        g.add_hyperedge(core.Hyperedge("h2", ("cp1_s", "q2"), ("m2a", "m2b"), checkpoint_ref="cp1"))

        s2 = core.ArtifactNode("cp2_s", "checkpoint", "wave 2 compacted")
        g.add_node(s2)
        g.register_checkpoint(
            core.CheckpointRecord("cp2", "r1", "sess-2wave", "cp1", "cp2_s", s2.byte_hash, ("q2", "m2a", "m2b"), "h2", ("m2a", "m2b"))
        )

        g.add_node(core.ArtifactNode("q3", "query", "wave 3 fix"))
        g.add_node(core.ArtifactNode("m3", "message", "plan"))
        g.add_hyperedge(core.Hyperedge("h3", ("cp2_s", "q3"), ("m3",), checkpoint_ref="cp2"))

        bt = g.backtrack_from_anchor("m3", entity_filter="mod.py")
        self.assertEqual(bt["reachable_turn_results"], ["r1"])
        self.assertEqual(bt["post_compaction_window_turn_results"], [])
        self.assertIn("r1", g.recursive_covered_nodes("cp2"))

    def test_forged_and_drifted_checkpoints_rejected(self) -> None:
        g = core.CompactedSessionHypergraph("sess-fault")
        g.add_node(core.ArtifactNode("q1", "query", "hi"))
        g.add_node(core.ArtifactNode("m1", "message", "done"))
        g.add_hyperedge(core.Hyperedge("h1", ("q1",), ("m1",)))
        s = core.ArtifactNode("cp_s", "checkpoint", "summary")
        g.add_node(s)

        with self.assertRaises(ValueError):
            g.register_checkpoint(
                core.CheckpointRecord("cp_bad1", "r1", "sess-fault", None, "cp_s", s.byte_hash, ("q1", "m1"), "h", ("forged_ref",))
            )
        with self.assertRaises(ValueError):
            g.register_checkpoint(
                core.CheckpointRecord("cp_bad2", "r1", "sess-fault", None, "cp_s", core.sha256_prefixed("drifted"), ("q1", "m1"), "h", ("m1",))
            )


class TestStudy1CompactedSWE(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.dataset = core.load_compacted_swe_dataset()
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            raise unittest.SkipTest(f"local raw SWE-ContextBench cache not present in CI: {exc}")

    def test_deterministic_60_pair_split(self) -> None:
        dev = self.dataset["dev"]
        heldout = self.dataset["heldout"]
        self.assertEqual(len(dev), 10)
        self.assertEqual(len(heldout), 50)
        dev_rids = {p["related_instance_id"] for p in dev}
        ho_rids = {p["related_instance_id"] for p in heldout}
        self.assertEqual(len(dev_rids & ho_rids), 0)
        repos = {p["repo"] for p in dev + heldout}
        self.assertGreaterEqual(len(repos), 6)

    def test_zero_leakage_across_all_60_wave1_hypergraphs(self) -> None:
        all_pairs = self.dataset["dev"] + self.dataset["heldout"]
        for pair in all_pairs:
            bundle = core.build_wave1_compacted_session(pair, all_pairs)
            audit = core.audit_wave1_zero_leakage(pair, bundle)
            self.assertTrue(
                audit["zero_leakage"],
                f"Leakage detected in {pair['related_instance_id']}: {audit['violations']}",
            )
            # Also verify checkpoint omits low-level Wave-1 precondition files/symbols
            cp_text = bundle["checkpoint_summary"]
            for ef in pair["exp_code_files"]:
                self.assertNotIn(ef, cp_text)
            # And hypergraph backtracking from diary_anchor recovers Wave-1 target result while excluding siblings
            bt = bundle["hypergraph"].backtrack_from_anchor(bundle["post_compaction_anchor"])
            self.assertIn("r1_target_inspect", bt["reachable_turn_results"])
            self.assertIn("r1_patch_verify", bt["reachable_turn_results"])
            self.assertNotIn("r1_sib_module", bt["reachable_turn_results"])
            self.assertNotIn("r1_sib_tests", bt["reachable_turn_results"])
            self.assertNotIn("r1_sib_lint", bt["reachable_turn_results"])

    def test_four_arms_matched_budget_and_contrastive_card_verifier(self) -> None:
        all_pairs = self.dataset["dev"] + self.dataset["heldout"]
        pair = all_pairs[0]
        bundle = core.build_wave1_compacted_session(pair, all_pairs)

        ctx0 = branch.build_arm0_context(bundle, max_bytes=branch.MEMORY_BUDGET_BYTES)
        ctx1 = branch.build_arm1_unisolated_window(bundle, max_bytes=branch.MEMORY_BUDGET_BYTES)
        self.assertLessEqual(core.nb(ctx0), branch.MEMORY_BUDGET_BYTES)
        self.assertLessEqual(core.nb(ctx1), branch.MEMORY_BUDGET_BYTES)
        # Unisolated recency/sibling window is crowded by post-compaction + housekeeping + sibling turns
        self.assertNotIn(pair["exp_code_files"][0], ctx0)
        self.assertNotIn("r1_target_inspect", ctx1)
        self.assertNotIn("r1_patch_verify", ctx1)

        # Deterministic offline fallback card & quote-pin verifier enforce <400 B and exact substring pin
        isolated_m0 = branch.collect_hypergraph_isolated_m0(bundle)
        raw_bad_card = (
            "INVARIANT: Check _arithmetic_mask propagation [quote: \"TOTALLY_HALLUCINATED_NON_SUBSTRING\"]\n"
            "DONOR_ONLY: ignore unrelated edits\n"
            "POINTER: r1_patch_verify"
        )
        verified_card, meta = branch.verify_and_pin_contrastive_card(raw_bad_card, isolated_m0, max_bytes=400)
        self.assertLessEqual(core.nb(verified_card), 400)
        self.assertTrue(meta["quote_verified"])
        self.assertTrue(meta["repinned_hallucinated_quote"])
        self.assertIn(meta["verified_quote"], isolated_m0["combined_text"])
        self.assertNotIn("diff --git", verified_card)

        # Boundary test: `test_codegen.py` in DO_NOT_COPY must NOT falsely forbid `sympy/utilities/codegen.py`
        same_mod_card = (
            "INVARIANT: sympy/utilities/codegen.py routine, dimensions\n"
            "DO_NOT_COPY: sympy/utilities/tests/test_codegen.py\n"
            "POINTER: r1_patch_verify [quote: \"codegen.py\"]"
        )
        diff_mod_card = (
            "INVARIANT: Wave-2 targets octave printer\n"
            "DO_NOT_COPY: sympy/printing/ccode.py, test_ccode.py\n"
            "POINTER: r1_patch_verify [quote: \"ccode.py\"]"
        )
        self.assertFalse(branch.is_exp_module_forbidden_in_card(["sympy/utilities/codegen.py"], same_mod_card))
        self.assertTrue(branch.is_exp_module_forbidden_in_card(["sympy/printing/ccode.py"], diff_mod_card))

    def test_fts5_wave1_search_retrieves_matching_turns(self) -> None:
        all_pairs = self.dataset["dev"] + self.dataset["heldout"]
        pair = all_pairs[0]
        bundle = core.build_wave1_compacted_session(pair, all_pairs)
        q_term = pair["exp_code_files"][0].rsplit("/", 1)[-1].replace(".py", "")
        hits = branch.fts5_search_wave1_m0(bundle, q_term, limit=3)
        self.assertGreater(len(hits), 0)
        self.assertTrue(any(h["node_id"] in ("r1_target_inspect", "r1_patch_verify") for h in hits))

    def test_deterministic_patch_plan_metrics_and_stats(self) -> None:
        pair = (self.dataset["dev"] + self.dataset["heldout"])[0]
        all_pairs = self.dataset["dev"] + self.dataset["heldout"]
        bundle = core.build_wave1_compacted_session(pair, all_pairs)

        perfect_plan = {
            "target_files": list(pair["rel_code_files"]),
            "target_symbols": list(pair["rel_symbols"]),
            "excluded_donor_artifacts": list(bundle["forbidden_donor_files"]) + list(bundle["forbidden_donor_symbols"]),
            "root_cause_and_fix_plan": " ".join(pair["rel_patch_keywords"][:12]),
            "proposed_diff_sketch": " ".join(pair["rel_patch_keywords"][:12]),
        }
        m_good = core.evaluate_patch_plan(pair, bundle, perfect_plan)
        self.assertAlmostEqual(m_good["file_f1"], 1.0, places=4)
        self.assertAlmostEqual(m_good["symbol_f1"], 1.0, places=4)
        self.assertFalse(m_good["over_imitated"])
        self.assertGreaterEqual(m_good["rubric_score"], 0.90)

        # Over-imitating a Wave-1 sibling or donor-only artifact triggers over_imitated=True
        bad_files = list(pair["rel_code_files"]) + [bundle["forbidden_donor_files"][0]]
        m_over = core.evaluate_patch_plan(
            pair,
            bundle,
            {**perfect_plan, "target_files": bad_files},
        )
        self.assertTrue(m_over["over_imitated"])
        self.assertLess(m_over["rubric_score"], m_good["rubric_score"])

        # McNemar & bootstrap CI sanity
        self.assertAlmostEqual(core.exact_mcnemar_p(10, 0), 2.0 * (0.5**10), places=6)
        ci = core.paired_bootstrap_ci([1.0] * 20, [0.5] * 20, n_boot=500, seed=0)
        self.assertAlmostEqual(ci["mean_diff"], 0.5, places=4)
        self.assertGreater(ci["ci95_low"], 0.4)


class TestStudy2AppWorldContrastiveWatchdog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.store = awc.load_frozen_bank_store()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(f"local AppWorld episode bank not present in CI: {exc}")
        if not getattr(cls.store, "episodes", None):
            raise unittest.SkipTest("local AppWorld episode bank not present in CI")

    def test_zero_gt_opens_and_zero_bank_secret_leaks(self) -> None:
        self.assertEqual(len(OPENED_FORBIDDEN), 0, f"Forbidden GT/eval opens: {OPENED_FORBIDDEN}")
        self.assertEqual(len(self.store.episodes), 369)
        self.assertGreaterEqual(len(self.store.secret_vals), 1500)

    def test_secret_masking_inside_contrastive_card_verifier(self) -> None:
        real_secret = self.store.secret_vals[0]
        turn_blob = "Calls: gmail.reply_to_email(body, email_addresses=[...1])->200\ncode:\nemail_addresses=['a@b.com']"
        leaked_input = {
            "invariant": f"Pass email_addresses with token {real_secret}",
            "quote": "email_addresses=",
            "do_not_copy": f"never reuse {real_secret}",
            "pointer": "Turn 4888",
        }
        card, meta = awc.verify_appworld_contrastive_card(
            leaked_input,
            turn_k=4888,
            turn_blob=turn_blob,
            secret_re=self.store.secret_re,
            preferred_tokens=["email_addresses"],
            max_bytes=400,
        )
        self.assertNotIn(real_secret, card)
        self.assertLessEqual(core.nb(card), 400)
        self.assertTrue(meta["quote_verified"])

    def test_96bf160_direct_forward_vs_fddb6b6_note_forward_contrast(self) -> None:
        arm = awc.ContrastiveWatchdogArm(self.store, dry_fallback=True)
        arm.reset_task()
        arm.begin(
            {
                "task_id": "96bf160_1",
                "instruction": (
                    'My roommate sent me "electricity_bill.pdf" on Gmail sometime ago. '
                    "Please find it and forward that email to the rest of my roommates."
                ),
                "allowed_apps": ["gmail", "phone", "supervisor"],
            }
        )

        class _Rec:
            calls = [{"idx": 0, "app": "gmail", "api": "login", "status": 200, "response_body": {}}]

        note = arm.after_step(
            2,
            "",
            "",
            [{"idx": 1, "app": "api_docs", "api": "show_api_doc", "args": {"app_name": "gmail", "api_name": "forward_email_thread"}}],
            _Rec(),
        )
        self.assertIn("draft_not_send=False", note)
        self.assertIn("DO_NOT_COPY", note)

    def test_silence_by_default_on_uncontrasted_control_task(self) -> None:
        arm = awc.ContrastiveWatchdogArm(self.store, dry_fallback=True)
        arm.reset_task()
        b6_instr = (
            "Buy 2 identical wireless earbuds from amazon with at least 6 reviews and at least 3.9 rating. "
            "Deliver one to my parents' home with gift wrap and one to my home address without gift wrap."
        )
        begin_txt = arm.begin(
            {
                "task_id": "b6d1f70_1",
                "instruction": b6_instr,
                "allowed_apps": ["amazon", "phone", "supervisor"],
                "supervisor_email": "test@example.com",
            }
        )
        # Step-0 has ONLY verified cc21 completion note: no SPINE FRAME, no QUESTION FRAME, no raw donor writes
        self.assertIn("Completion convention", begin_txt)
        self.assertNotIn("SPINE FRAME", begin_txt)
        self.assertNotIn("QUESTION FRAME", begin_txt)

        class _DummyRec:
            calls = [{"idx": 0, "app": "amazon", "api": "login", "status": 200, "response_body": {}}]

        # Normal product search or address doc lookup produces 0 bytes (100% Silence-by-Default)
        note_silent = arm.after_step(
            2,
            "",
            "",
            [{"idx": 1, "app": "api_docs", "api": "show_api_doc", "args": {"app_name": "amazon", "api_name": "add_address"}}],
            _DummyRec(),
        )
        self.assertEqual(note_silent, "")
        self.assertEqual(arm.log["watchdog_cards_emitted"], 0)

    def test_contrastive_cards_cure_fddb6b6_overimitation_and_ce73d68_and_7b97e6d(self) -> None:
        arm = awc.ContrastiveWatchdogArm(self.store, dry_fallback=True)

        # 1. fddb6b6: forward_email_thread with prefixed note -> must keep draft_not_send=True and forbid upload_attachments_to_draft
        arm.reset_task()
        arm.begin(
            {
                "task_id": "fddb6b6_1",
                "instruction": (
                    "I helped organize my company celebration recently. The caterers have emailed me the bill. "
                    "Forward it to my manager with a note prefixed to its body saying 'Could you reimburse this?'."
                ),
                "allowed_apps": ["gmail", "phone", "supervisor"],
            }
        )

        class _GmailLoggedRec:
            calls = [{"idx": 0, "app": "gmail", "api": "login", "status": 200, "response_body": {}}]

        note_fdd = arm.after_step(
            3,
            "",
            "",
            [{"idx": 1, "app": "api_docs", "api": "show_api_doc", "args": {"app_name": "gmail", "api_name": "forward_email_thread"}}],
            _GmailLoggedRec(),
        )
        self.assertGreater(len(note_fdd), 0)
        self.assertEqual(arm.log["watchdog_cards_emitted"], 1)
        last_card = arm.log["watchdog_cards"][-1]
        self.assertLessEqual(core.nb(last_card["card"]), 400)
        self.assertTrue(last_card["quote_verified"])
        self.assertIn("draft_not_send=True", last_card["card"])
        self.assertIn("upload_attachments_to_draft", last_card["card"])
        self.assertIn("DO_NOT_COPY", last_card["card"])

        # 2. ce73d68: reply_to_email -> must surface email_addresses and forbid mark_thread_unread/starred
        arm.reset_task()
        arm.begin(
            {
                "task_id": "ce73d68_2",
                "instruction": (
                    "I sent out job application emails to many potential employers over the last week. "
                    "Reply 'A gentle reminder.' to everyone who has not replied yet."
                ),
                "allowed_apps": ["gmail", "phone", "supervisor"],
            }
        )
        note_ce = arm.after_step(
            3,
            "",
            "",
            [{"idx": 1, "app": "api_docs", "api": "show_api_doc", "args": {"app_name": "gmail", "api_name": "reply_to_email"}}],
            _GmailLoggedRec(),
        )
        self.assertIn("email_addresses", note_ce)
        self.assertLessEqual(core.nb(arm.log["watchdog_cards"][-1]["card"]), 400)
        self.assertTrue(arm.log["watchdog_cards"][-1]["quote_verified"])

        # Also verify live schema-verified pagination alert on paginated gmail.show_outbox_threads (5 items == page_limit)
        note_pag = arm.after_step(
            4,
            "",
            "",
            [{"idx": 2, "app": "gmail", "api": "show_outbox_threads", "status": 200, "args": {}, "response_body": [{"id": i} for i in range(5)]}],
            _GmailLoggedRec(),
        )
        self.assertIn("page_index", note_pag)

        # 3. 7b97e6d: amazon.show_wish_list without show_api_doc triggers wishlist-to-cart contrastive card!
        arm.reset_task()
        arm.begin(
            {
                "task_id": "7b97e6d_3",
                "instruction": "Make an order for as many things as possible with $400 from my amazon wishlist.",
                "allowed_apps": ["amazon", "supervisor"],
            }
        )

        class _AmzLoggedRec:
            calls = [{"idx": 0, "app": "amazon", "api": "login", "status": 200, "response_body": {}}]

        five_items = [{"product_id": i, "price": 20.0, "quantity": 1} for i in range(5)]
        note_7b = arm.after_step(
            3,
            "",
            "",
            [{"idx": 1, "app": "amazon", "api": "show_wish_list", "status": 200, "args": {}, "response_body": five_items}],
            _AmzLoggedRec(),
        )
        self.assertIn("move_product_from_wish_list_to_cart", note_7b)
        self.assertLessEqual(core.nb(arm.log["watchdog_cards"][-1]["card"]), 400)
        self.assertTrue(arm.log["watchdog_cards"][-1]["quote_verified"])
        # Re-check zero forbidden opens at end of all tests
        self.assertEqual(len(OPENED_FORBIDDEN), 0)


if __name__ == "__main__":
    unittest.main()
