"""Offline TDD unit tests ($0 API cost) for discriminative SMASH-CL (`smash_cl_disc.py`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

# Isolate smash_cl_guard ledger/lock paths away from runs/cl-bench-hypergraph during offline tests.
_TEST_GUARD_DIR = tempfile.mkdtemp(prefix="smash_cl_disc_test_guard_")
os.environ.setdefault("SMASH_CL_RUNS_ROOT", _TEST_GUARD_DIR)

from test_smash_cl import TestZeroDomainLeakage  # noqa: E402
import smash_cl_disc as disc  # noqa: E402


def _ensure_offline_upstream_deps() -> None:
    """Install lightweight offline stubs for litellm/pydantic only when absent in stdlib-only Python."""
    try:
        import pydantic  # noqa: F401
    except ModuleNotFoundError:
        pyd = types.ModuleType("pydantic")

        class ValidationError(ValueError):
            pass

        def Field(default=None, *, default_factory=None, **_kwargs):
            return default_factory() if default_factory is not None else default

        class BaseModel:
            def __init__(self, **kwargs):
                ann = getattr(self.__class__, "__annotations__", {})
                for k in ann:
                    if k in kwargs:
                        setattr(self, k, kwargs[k])
                    elif hasattr(self.__class__, k):
                        val = getattr(self.__class__, k)
                        setattr(self, k, list(val) if isinstance(val, list) else (dict(val) if isinstance(val, dict) else val))
                    else:
                        setattr(self, k, None)
                for k, v in kwargs.items():
                    setattr(self, k, v)

            def model_dump(self) -> dict:
                return dict(self.__dict__)

            def model_dump_json(self) -> str:
                return json.dumps(self.__dict__, sort_keys=True, separators=(",", ":"))

            @classmethod
            def model_json_schema(cls) -> dict:
                ann = getattr(cls, "__annotations__", {})
                return {
                    "title": cls.__name__,
                    "type": "object",
                    "properties": {k: {"type": "string"} for k in ann},
                }

            @classmethod
            def model_validate(cls, data):
                return data if isinstance(data, cls) else cls(**dict(data))

        pyd.BaseModel = BaseModel
        pyd.Field = Field
        pyd.ValidationError = ValidationError
        sys.modules["pydantic"] = pyd

    try:
        import litellm  # noqa: F401
    except ModuleNotFoundError:
        llm = types.ModuleType("litellm")
        for exc_name in (
            "InternalServerError",
            "APIConnectionError",
            "Timeout",
            "ServiceUnavailableError",
            "RateLimitError",
            "BadRequestError",
            "ContextWindowExceededError",
            "AuthenticationError",
            "ContentPolicyViolationError",
        ):
            setattr(llm, exc_name, type(exc_name, (Exception,), {}))
        llm.model_cost = {}
        llm.completion = lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError("Offline test forbade live litellm.completion")
        )
        llm.encode = lambda model, text: [text[i : i + 4] for i in range(0, len(str(text)), 4)]
        llm.token_counter = lambda model, messages: (
            sum(
                4 + max(1, len(str(m.get("role", ""))) // 4) + len(str(m.get("content", ""))) // 4
                for m in messages
            )
            + (2 if messages else 0)
        )
        llm.get_model_info = lambda model: {"max_input_tokens": 128000, "max_output_tokens": 4096}
        llm.cost_per_token = lambda **_kw: (0.0, 0.0)
        sys.modules["litellm"] = llm


def _load_upstream_modules():
    _ensure_offline_upstream_deps()
    upstream_root = EXP_DIR.parents[1] / "runs" / "cl-bench-disc" / "upstream"
    if (upstream_root / "src").is_dir():
        if str(upstream_root) not in sys.path:
            sys.path.insert(0, str(upstream_root))
        import importlib

        interface_mod = importlib.import_module("src.interface")
        usage_mod = importlib.import_module("src.usage")
        icl_mod = importlib.import_module("src.systems.icl.system")
        disc_sys_mod = importlib.import_module("src.systems.smash_cl_disc.system")
        return interface_mod, usage_mod, icl_mod, disc_sys_mod

    import smash_cl_system_adapter as adapter

    return adapter.build_standalone_upstream_bundle()


class TestSmashCLDisc(unittest.TestCase):
    def test_zero_domain_leakage_in_disc_engine(self):
        repo_root = EXP_DIR.parents[1]
        upstream_sys = repo_root / "runs/cl-bench-disc/upstream/src/systems/smash_cl_disc/system.py"
        adapter_sys = EXP_DIR / "smash_cl_system_adapter.py"
        targets = [EXP_DIR / "smash_cl_disc.py"]
        if adapter_sys.exists():
            targets.append(adapter_sys)
        if upstream_sys.exists():
            targets.append(upstream_sys)
        for path in targets:
            txt = path.read_text(encoding="utf-8").lower()
            for term in TestZeroDomainLeakage.FORBIDDEN:
                m = re.search(rf"\b{re.escape(term)}\b", txt)
                self.assertIsNone(
                    m,
                    f"Forbidden domain term {term!r} found in {path.name}",
                )

    def test_duplicate_non_error_action_classified_as_redundant_retry_and_watchdog(self):
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "ep.db")
            try:
                ep = store.open_episode("inst-1", 0)
                store.append_turn(ep, 0, "query", "Inspect environment schema")
                store.append_turn(ep, 0, "action", '{"tool":"get_meta","args":{}}')
                store.append_turn(ep, 0, "feedback", "Columns: alpha, beta, gamma", {"instance_complete": False})
                sc0 = store.record_exec_edge(ep, 0, "Columns: alpha, beta, gamma", False)
                self.assertEqual(sc0, "clean_observation")

                # Exact same non-error action + identical feedback on next turn -> redundant_retry
                store.append_turn(ep, 1, "query", "Next step")
                store.append_turn(ep, 1, "action", '{"tool":"get_meta","args":{}}')
                store.append_turn(ep, 1, "feedback", "Columns: alpha, beta, gamma", {"instance_complete": False})
                sc1 = store.record_exec_edge(ep, 1, "Columns: alpha, beta, gamma", False)
                self.assertEqual(sc1, "redundant_retry")

                g = disc.DiscriminativeHypergraph()
                hint = disc.lookup_watchdog_hint_disc(
                    store=store,
                    graph=g,
                    feedback_content="Columns: alpha, beta, gamma",
                    last_action='{"tool":"get_meta","args":{}}',
                    exclude_episode=ep,
                    signal_class=sc1,
                )
                self.assertIn("WATCHDOG", hint)
                self.assertIn("distinct", hint.lower())
            finally:
                store.close()

    def test_discriminative_consolidation_enforces_draft_qualifiers_and_contrastive_pair(self):
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "ep.db")
            try:
                ep1 = store.open_episode("inst-1", 0)
                store.append_turn(ep1, 0, "query", "Compute aggregate metric")
                store.append_turn(ep1, 0, "action", '{"tool":"run_agg","filter":"non_null"}')
                store.append_turn(ep1, 0, "feedback", "agg_result=12.4", {"instance_complete": True, "success": True, "reward": 0.9})
                store.record_exec_edge(ep1, 0, "agg_result=12.4", True)
                store.close_episode(ep1, {"success": True, "reward": 0.9})

                ep2 = store.open_episode("inst-2", 1)
                store.append_turn(ep2, 0, "query", "Compute aggregate metric on batch 2")
                store.append_turn(ep2, 0, "action", '{"tool":"get_meta"}')
                store.append_turn(ep2, 0, "feedback", "Budget exhausted. Score=-0.1", {"instance_complete": True, "success": False, "reward": -0.1})
                store.record_exec_edge(ep2, 0, "Budget exhausted. Score=-0.1", True)
                store.close_episode(ep2, {"success": False, "reward": -0.1})

                contrast = disc.build_contrastive_pair_digest(store, ep2)
                self.assertIsNotNone(contrast)
                self.assertEqual(contrast["positive_episode"], ep1)
                self.assertEqual(contrast["negative_episode"], ep2)
                self.assertTrue(len(contrast["only_in_positive_actions"]) >= 1)

                g = disc.DiscriminativeHypergraph()
                stats = disc.apply_discriminative_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "agg_filter_rule",
                                "kind": "learning",
                                "status": "VERIFIED",  # Even if LLM outputs VERIFIED, single-ep enters as DRAFT
                                "proposition": "Run non_null aggregate query before budget exhaustion",
                                "regime": "batch_agg",
                                "conditions": ["when computing batch aggregate metrics"],
                                "omissions": ["never copy numeric agg_result=12.4 across instances without querying"],
                                "quote": "agg_result=12.4",
                                "turn_indices": [0],
                            }
                        ],
                        "edges": [],
                    },
                    episode_id=ep2,
                    store=store,
                    contrast_pair=contrast,
                )
                self.assertEqual(stats["nodes_added"], 1)
                n = next(iter(g.nodes.values()))
                self.assertEqual(n.status, "DRAFT")
                self.assertEqual(n.role, "learning")
                self.assertTrue(n.quote_verified)
                self.assertEqual(n.anchors, [ep1])
                self.assertNotIn(ep2, n.anchors)
                self.assertEqual(n.contrast_failed_ep, ep2)
                self.assertTrue(len(n.conditions) >= 1)
                self.assertTrue(len(n.omissions) >= 1)

                # Quote present ONLY in failed ep2 must NEVER launder positive ep1 into anchors!
                disc.apply_discriminative_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "failure_only_quote",
                                "kind": "learning",
                                "status": "DRAFT",
                                "proposition": "Claim backed only by failure quote",
                                "regime": "batch_agg",
                                "quote": "Budget exhausted",
                                "turn_indices": [0],
                            }
                        ],
                        "edges": [],
                    },
                    episode_id=ep2,
                    store=store,
                    contrast_pair=contrast,
                )
                n_fail_quote = g.nodes["D2"]
                self.assertFalse(n_fail_quote.quote_verified)
                self.assertEqual(n_fail_quote.anchors, [])
            finally:
                store.close()

    def test_supplement_cluster_compaction_preserves_anchor_union_and_fail_closed_invalidation(self):
        g = disc.DiscriminativeHypergraph()
        base = g.add_node(
            slot_key="schema_rule",
            kind="invariant",
            status="DRAFT",
            proposition="Base table requires integer cents conversion",
            regime="catalog_v1",
            conditions=["prc column in cents"],
            omissions=["do not copy median across categories"],
            source_ep=1,
        )
        s1 = g.add_node(
            slot_key="schema_rule_s1",
            kind="observation",
            status="DRAFT",
            proposition="Filter prc != 0 before dividing by 100.0",
            regime="catalog_v1",
            conditions=["non-zero price filter"],
            omissions=["check null rows"],
            source_ep=2,
        )
        s2 = g.add_node(
            slot_key="schema_rule_s2",
            kind="observation",
            status="DRAFT",
            proposition="Avoid prc_usd IS NOT NULL because valid prc rows have NULL prc_usd",
            regime="catalog_v1",
            conditions=["prc_usd nullable"],
            omissions=["re-query per category"],
            source_ep=3,
        )
        s3 = g.add_node(
            slot_key="schema_rule_s3",
            kind="observation",
            status="DRAFT",
            proposition="Handle even row count median via AVG of middle two sorted rows",
            regime="catalog_v1",
            conditions=["even row count"],
            omissions=["do not hardcode row count"],
            source_ep=4,
        )
        g.add_edge("supplements", [s1], base, episode_id=2)
        g.add_edge("supplements", [s2], base, episode_id=3)
        g.add_edge("supplements", [s3], base, episode_id=4)

        comp = g.compact_supplement_clusters(max_chain_nodes=2, now_episode=4)
        self.assertEqual(comp["clusters_compacted"], 1)
        self.assertEqual(comp["nodes_superseded"], 4)

        merged_id = comp["merged_ids"][0]
        merged = g.nodes[merged_id]
        self.assertEqual(merged.status, "DRAFT")
        self.assertEqual(sorted(merged.anchors), [1, 2, 3, 4])
        for old_id in (base, s1, s2, s3):
            self.assertEqual(g.nodes[old_id].status, "SUPERSEDED")
            self.assertEqual(g.nodes[old_id].merged_into, merged_id)

        closure = g.compute_closure()
        self.assertEqual(closure["active_ids"], [merged_id])

        # Correcting the compacted rule (or invalidating any constituent episode) fails closed with 0 leaks
        c_new = g.add_node(
            slot_key="schema_rule",
            kind="invariant",
            status="DRAFT",
            proposition="Catalog v2 stores prc directly in decimal dollars",
            regime="catalog_v1",
            conditions=["schema v2"],
            omissions=["verify column type first"],
            source_ep=5,
        )
        g.add_edge("corrects", [c_new], merged_id, episode_id=5)
        closure2 = g.compute_closure()
        self.assertIn(c_new, closure2["active_ids"])
        self.assertNotIn(merged_id, closure2["active_ids"])
        for old_id in (base, s1, s2, s3):
            self.assertNotIn(old_id, closure2["active_ids"])

    def test_feedback_utility_demotes_low_yield_or_net_failed_drafts_from_inline(self):
        g = disc.DiscriminativeHypergraph()
        good = g.add_node(
            slot_key="good_rule",
            kind="strategy",
            status="DRAFT",
            proposition="Run aggregate query first within action budget",
            regime="global",
            conditions=["tabular query task"],
            omissions=["verify table columns first"],
            source_ep=1,
        )
        noisy = g.add_node(
            slot_key="noisy_rule",
            kind="observation",
            status="DRAFT",
            proposition="Unrelated verbose observation from failed run",
            regime="global",
            conditions=["always"],
            omissions=["none"],
            source_ep=2,
        )
        # Noisy rule delivered in 3 failed/unretained episodes -> demoted from Step-0 inline
        for ep in (3, 4, 5):
            g.record_episode_feedback(
                delivered_ids=[good, noisy],
                action_text="SELECT AVG(val) FROM tbl -- aggregate query",
                outcome="failed" if ep in (3, 4) else "succeeded",
                retained_only={good},
            )

        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="Run aggregate query on table", now_episode=6, max_chars=4000
        )
        self.assertIn(good, delivered)
        self.assertNotIn(noisy, delivered)
        self.assertIn("COND:", block)
        self.assertIn("OMIT/VERIFY:", block)

    def test_paired_3env_report_math_matches_official_formulas(self):
        import run_discriminative_cl_benchmark as runner

        fake_per_item = {
            "splits": {
                "cohort_studies": {
                    "reference_total": 3.24404,
                    "g54_stateless_baseline_total": -0.097713,
                    "items": [
                        {
                            "id": "i0",
                            "instance_index": 0,
                            "grades": {
                                "stateless": {"reward": 0.01, "smash_baseline": 0.005},
                                "icl": {"reward": 0.02},
                                "smash_cl": {"reward": -0.01},
                            },
                        },
                        {
                            "id": "i1",
                            "instance_index": 1,
                            "grades": {
                                "stateless": {"reward": 0.01, "smash_baseline": 0.015},
                                "icl": {"reward": 0.03},
                                "smash_cl": {"reward": 0.00},
                            },
                        },
                    ],
                }
            }
        }
        fake_disc_outcomes = {
            "cohort_studies": {
                "by_id": {"i0": 0.05, "i1": 0.06},
                "by_idx": {0: 0.05, 1: 0.06},
                "hypergraph_stats": {
                    "nodes": 5,
                    "draft_active": 3,
                    "superseded": 1,
                    "demoted_low_yield": 0,
                    "falsified": 1,
                    "edges": 4,
                    "corrects": 1,
                    "requires": 1,
                    "supplements": 2,
                    "episodes_reflected": 1,
                },
                "step0_mean_chars": 4200.0,
                "step0_d_mean_chars": 900.0,
                "step0_m0_mean_chars": 3300.0,
                "steps_zero_submissions": 0,
            }
        }
        rep = runner.compute_paired_3env_report(
            per_item=fake_per_item,
            disc_by_task=fake_disc_outcomes,
            tasks=["cohort_studies"],
            ledger_summary={"total_cost_usd": 0.12, "calls": 10},
        )
        t_rep = rep["per_task"]["cohort_studies"]
        self.assertAlmostEqual(t_rep["smash_cl_disc"]["total_reward"], 0.11, places=6)
        self.assertEqual(t_rep["paired_vs_icl"]["wins"], 2)
        self.assertEqual(t_rep["paired_vs_icl"]["losses"], 0)
        self.assertEqual(t_rep["paired_vs_smash_cl"]["wins"], 2)
        expected_norm = (0.11 - (-0.097713)) / (3.24404 - (-0.097713))
        self.assertAlmostEqual(
            t_rep["smash_cl_disc"]["normalized_reward"],
            expected_norm,
            places=5,
        )

    def test_corroborated_draft_renders_reuse_tag_for_query_efficiency(self):
        g = disc.DiscriminativeHypergraph()
        nid = g.add_node(
            slot_key="table_schema_inv",
            kind="invariant",
            status="DRAFT",
            proposition="items_g2 stores prc in integer cents",
            regime="items_g2",
            conditions=["querying items_g2 price"],
            omissions=["compute target aggregate for current question"],
            source_ep=1,
            extra_anchors=[2],
        )
        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="price in items_g2", now_episode=3, max_chars=4000
        )
        self.assertIn(nid, delivered)
        self.assertIn("DRAFT+CORROBORATED(x2)", block)
        self.assertIn("minimize", disc.DISCRIMINATIVE_SYSTEM_PROMPT.lower())

    def test_committed_live_3env_summary_integrity_and_sanitization(self):
        rep_path = EXP_DIR / "reports" / "cl_discriminative_live_3env_summary.json"
        raw_txt = rep_path.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", raw_txt)
        self.assertNotIn("Bearer ", raw_txt)
        data = json.loads(raw_txt)
        self.assertEqual(data["schema_version"], "smash.cl_discriminative_live_3env.v1")
        self.assertTrue(data["preserves_confirmatory_cl_bench_reports"])
        tasks = data["tasks_evaluated"]
        self.assertEqual(
            sum(data["per_task"][t]["n_instances"] for t in tasks),
            data["n_instances_total"],
        )
        for t in tasks:
            tb = data["per_task"][t]
            denom = tb["reference_total"] - tb["g54_stateless_baseline_total"]
            self.assertGreater(denom, 0.0)
            for sys_key in ("stateless", "icl", "smash_cl", "smash_cl_disc"):
                sb = tb[sys_key]
                expected_norm = (sb["total_reward"] - tb["g54_stateless_baseline_total"]) / denom
                self.assertAlmostEqual(sb["normalized_reward"], expected_norm, places=5)
        macro = data["macro_3env_summary"]
        for sys_key in ("stateless", "icl", "smash_cl", "smash_cl_disc"):
            expected_mean = statistics.mean(data["per_task"][t][sys_key]["normalized_reward"] for t in tasks)
            self.assertAlmostEqual(macro[f"{sys_key}_normalized_reward_mean"], expected_mean, places=5)
        self.assertAlmostEqual(
            macro["delta_normalized_reward_vs_icl"],
            macro["smash_cl_disc_normalized_reward_mean"] - macro["icl_normalized_reward_mean"],
            places=5,
        )
        self.assertAlmostEqual(
            macro["delta_normalized_reward_vs_smash_cl"],
            macro["smash_cl_disc_normalized_reward_mean"] - macro["smash_cl_normalized_reward_mean"],
            places=5,
        )
        for pair_stats in data["pooled_normalized_r_max_paired"].values():
            self.assertEqual(pair_stats["n"], data["n_instances_total"])
            self.assertEqual(
                pair_stats["wins"] + pair_stats["losses"] + pair_stats["ties"],
                data["n_instances_total"],
            )

    def test_step0_ranking_rejects_spurious_char_trigram_noise_and_preserves_clean_api(self):
        g = disc.DiscriminativeHypergraph()
        # Older rule shares zero words with "professional qualifications", only substring char 3-grams ("pro","ion","ati","ali")
        n_spurious = g.add_node(
            slot_key="legacy_note",
            kind="invariant",
            status="DRAFT",
            proposition="Calibration migration allocationational protocolization",
            regime="global",
            conditions=["legacy"],
            omissions=["none"],
            source_ep=1,
        )
        # Newer rule also has zero word overlap with query, so pure word-level ranking must prefer newer recency (ep=5 > ep=1)
        n_recent = g.add_node(
            slot_key="fresh_rule",
            kind="invariant",
            status="DRAFT",
            proposition="Execute single verified aggregate SQL directly",
            regime="global",
            conditions=["current"],
            omissions=["none"],
            source_ep=5,
        )
        closure = g.compute_closure()
        _, delivered = disc.render_discriminative_hypergraph_block(
            g,
            closure,
            query_prompt="professional qualifications",
            now_episode=6,
            max_chars=5000,
        )
        self.assertEqual(delivered[0], n_recent)
        self.assertEqual(delivered[1], n_spurious)
        # Optimal #43 branch code must NOT retain suboptimal Step-0 char-3gram / ascending-exemplar heuristics.
        self.assertFalse(hasattr(disc, "word_trigram_idf_similarity"))
        self.assertFalse(hasattr(disc.EpisodeStoreDisc, "render_episode_evidence_whole_tabular"))

    def test_p0_context_router_changepoint_epoch_and_closure_sql_observations(self):
        # 1. Section 6 context router: unsupervised within window -> raw_m0_passthrough;
        # evaluative supervision or token overflow -> bounded_discriminative.
        r_pass = disc.select_context_route(
            cumulative_tokens=64000,
            window_token_limit=128000,
            reserve_tokens=2000,
            supervised_episodes=0,
            has_changepoint=False,
        )
        self.assertEqual(r_pass["route"], "raw_m0_passthrough")

        r_sup = disc.select_context_route(
            cumulative_tokens=18000,
            window_token_limit=128000,
            reserve_tokens=2000,
            supervised_episodes=1,
            has_changepoint=False,
        )
        self.assertEqual(r_sup["route"], "bounded_discriminative")

        # 2. Changepoint notice advances epoch and strips stale CORROBORATED priority from pre-drift rules.
        self.assertTrue(
            disc.detect_changepoint_notice(
                "NOTICE: The live database schema or contents may have changed since your earlier exploration."
            )
        )
        g = disc.DiscriminativeHypergraph()
        old_corrob = g.add_node(
            slot_key="legacy_table_map",
            kind="invariant",
            status="DRAFT",
            proposition="items_g2 stores price in integer cents",
            regime="global",
            conditions=["old schema"],
            omissions=["none"],
            source_ep=2,
            extra_anchors=[3, 4, 5],
        )
        g.note_changepoint(at_episode=21, reason="schema_drift_notice")
        fresh_draft = g.add_node(
            slot_key="fresh_table_map",
            kind="invariant",
            status="DRAFT",
            proposition="items_g2 stores price in decimal dollars after migration",
            regime="global",
            conditions=["post-notice"],
            omissions=["none"],
            source_ep=21,
        )
        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="price in items_g2", now_episode=22, max_chars=4000
        )
        # Fresh post-changepoint rule must rank ahead of pre-changepoint rule, which must be marked PRE_CHANGEPOINT!
        self.assertEqual(delivered[0], fresh_draft)
        self.assertIn("PRE_CHANGEPOINT", block)
        self.assertNotIn(f"{old_corrob} DRAFT+CORROBORATED", block)

        # 3. Closure-safe read-only SQL over anchored observations & episodes.
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "obs.db")
            try:
                ep1 = store.open_episode("study:1", 0)
                store.append_turn(ep1, 0, "query", "Study 1 brief")
                store.append_turn(ep1, 0, "feedback", "Report submitted for HERALD (s12=0.743, s24=0.361).\nMoving to study 2/20...", {"instance_complete": True})
                store.record_exec_edge(ep1, 0, "Report submitted for HERALD (s12=0.743, s24=0.361).", True)
                store.close_episode(ep1, {"summary": "Report submitted"})
                self.assertFalse(store.has_evaluative_outcome(ep1))

                ep2 = store.open_episode("year:2027", 1)
                store.append_turn(ep2, 0, "query", "Forecast 2027")
                store.append_turn(ep2, 0, "feedback", "Predictions recorded. Composite score: 0.846.", {"instance_complete": True})
                store.record_exec_edge(ep2, 0, "Composite score: 0.846", True)
                store.close_episode(ep2, {"summary": "Composite score: 0.846"})
                self.assertTrue(store.has_evaluative_outcome(ep2))
                self.assertEqual(store.classify_episode_outcome(ep2), "succeeded")

                store.record_anchored_observation(
                    episode_id=ep1,
                    turn_index=0,
                    slot_key="survival_curve",
                    regime="herald",
                    dims={"cohort": "voc_3_6"},
                    metrics={"s12": 0.743, "s24": 0.361},
                )
                sql_res = store.query_hypergraph_sql(
                    "SELECT slot_key, regime, metric_key, AVG(metric_val) AS avg_v FROM v_d_observations GROUP BY slot_key, regime, metric_key"
                )
                self.assertIn("0.743", sql_res)
                self.assertIn("[SQLQueryReceipt ", sql_res)
                with self.assertRaises(ValueError):
                    store.query_hypergraph_sql("DROP TABLE episodes")
            finally:
                store.close()

    def test_counterexample_1_compaction_never_manufactures_recency_evicts_anchors_or_folds_conflicts(self):
        # 1a. Astra Counterexample 1: base DRAFT has episodes 1..29, supplements at 30, 31, 32,
        # note_changepoint(33), compact at now_episode=33 with zero new evidence.
        g = disc.DiscriminativeHypergraph()
        base_id = g.add_node(
            slot_key="price_unit",
            kind="invariant",
            status="DRAFT",
            proposition="Base column stores integer cents",
            regime="global",
            conditions=["v1"],
            omissions=["re-query"],
            source_ep=1,
            extra_anchors=list(range(2, 30)),
        )
        s1 = g.add_node(
            slot_key="price_unit_s1",
            kind="observation",
            status="DRAFT",
            proposition="Exclude zero sentinel rows",
            regime="global",
            source_ep=30,
        )
        s2 = g.add_node(
            slot_key="price_unit_s2",
            kind="observation",
            status="DRAFT",
            proposition="Keep nullable secondary price rows",
            regime="global",
            source_ep=31,
        )
        s3 = g.add_node(
            slot_key="price_unit_s3",
            kind="observation",
            status="DRAFT",
            proposition="Average middle two rows on even count",
            regime="global",
            source_ep=32,
        )
        g.add_edge("supplements", [s1], base_id, episode_id=30)
        g.add_edge("supplements", [s2], base_id, episode_id=31)
        g.add_edge("supplements", [s3], base_id, episode_id=32)

        g.note_changepoint(at_episode=33, reason="drift_notice")
        comp = g.compact_supplement_clusters(max_chain_nodes=2, now_episode=33)
        self.assertEqual(comp["clusters_compacted"], 1)
        merged_id = comp["merged_ids"][0]
        merged = g.nodes[merged_id]

        # Exact 32 real anchors preserved, zero synthetic ep 33 added, zero real ep 32 evicted!
        self.assertEqual(merged.anchors, list(range(1, 33)))
        self.assertNotIn(33, merged.anchors)
        self.assertIn(32, merged.anchors)
        self.assertEqual(merged.source_ep, 32)
        self.assertEqual(merged.compiled_at_ep, 33)
        self.assertEqual(merged.to_dict()["compiled_at_ep"], 33)

        # Rendering at ep 33 must STILL flag merged rule as PRE_CHANGEPOINT!
        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="integer cents column", now_episode=33, max_chars=4000
        )
        self.assertIn(merged_id, delivered)
        self.assertIn(f"[{merged_id} DRAFT_PRE_CHANGEPOINT(RE-VERIFY)/", block)

        # 1b. Refuse to fold supplements that share a `corrects` conflict with base or folded members.
        g2 = disc.DiscriminativeHypergraph()
        b2 = g2.add_node(slot_key="rule_b", kind="invariant", status="DRAFT", proposition="Rule base alpha", source_ep=1)
        x1 = g2.add_node(slot_key="rule_x1", kind="observation", status="DRAFT", proposition="Supplement beta", source_ep=2)
        x2 = g2.add_node(slot_key="rule_x2", kind="observation", status="DRAFT", proposition="Supplement gamma", source_ep=3)
        x3 = g2.add_node(slot_key="rule_x3", kind="observation", status="DRAFT", proposition="Conflicting delta", source_ep=4)
        g2.add_edge("supplements", [x1], b2, episode_id=2)
        g2.add_edge("supplements", [x2], b2, episode_id=3)
        g2.add_edge("supplements", [x3], b2, episode_id=4)
        # Create an internal corrects conflict between x1 and x3
        g2.add_edge("corrects", [x1], x3, episode_id=4)
        # Also test direct base-supplement corrects conflict on a 4th supplement x4 (where x4 requires broken prereq or vice versa)
        comp2 = g2.compact_supplement_clusters(max_chain_nodes=1, now_episode=10)
        if comp2["merged_ids"]:
            m2 = g2.nodes[comp2["merged_ids"][0]]
            self.assertNotIn(4, m2.anchors)
            self.assertNotIn(10, m2.anchors)
            self.assertEqual(m2.compiled_at_ep, 10)

        g3 = disc.DiscriminativeHypergraph()
        b3 = g3.add_node(slot_key="r3", kind="invariant", status="DRAFT", proposition="Base r3", source_ep=1)
        y1 = g3.add_node(slot_key="y1", kind="observation", status="DRAFT", proposition="Supp y1", source_ep=2)
        y2 = g3.add_node(slot_key="y2", kind="observation", status="DRAFT", proposition="Supp y2", source_ep=3)
        y3 = g3.add_node(slot_key="y3", kind="observation", status="DRAFT", proposition="Supp y3", source_ep=4)
        g3.add_edge("supplements", [y1], b3, episode_id=2)
        g3.add_edge("supplements", [y2], b3, episode_id=3)
        g3.add_edge("supplements", [y3], b3, episode_id=4)
        # Artificially inject bidirectional/internal corrects edges without killing activity to test compaction guard directly
        g3.edges.append(
            disc.base.HyperEdge(edge_id="E99", kind="corrects", source_ids=[y3], target_id=y1, rationale="conflict", episode_id=4)
        )
        comp3 = g3.compact_supplement_clusters(max_chain_nodes=2, now_episode=9)
        for mid in comp3["merged_ids"]:
            # y1 and y3 cannot both be folded into the same merged node!
            self.assertFalse(g3.nodes[y1].merged_into == mid and g3.nodes[y3].merged_into == mid)

    def test_counterexample_2_broken_prereq_corrector_withheld_and_never_emitted_as_instead(self):
        # 2a. Astra Counterexample 2: D2 corrects D1, D2 requires explicitly FALSIFIED D3.
        g = disc.DiscriminativeHypergraph()
        d1 = g.add_node(
            slot_key="claim_slot",
            kind="invariant",
            status="DRAFT",
            proposition="Old claim still valid",
            source_ep=1,
        )
        d2 = g.add_node(
            slot_key="claim_slot",
            kind="invariant",
            status="DRAFT",
            proposition="New claim with failed prerequisite",
            source_ep=2,
        )
        d3 = g.add_node(
            slot_key="prereq_slot",
            kind="invariant",
            status="FALSIFIED",
            proposition="Broken prerequisite assumption",
            source_ep=2,
        )
        g.add_edge("corrects", [d2], d1, episode_id=2)
        g.add_edge("requires", [d2], d3, episode_id=2)

        self.assertEqual(g.live_correctors(d1), [])
        closure = g.compute_closure()
        self.assertIn(d1, closure["active_ids"])
        self.assertNotIn(d2, closure["active_ids"])
        self.assertIn(d2, closure["withheld_ids"])
        self.assertEqual(closure["counts"]["withheld_prereq"], 1)
        for rec in closure["falsified_records"]:
            self.assertTrue(all(cid in set(closure["active_ids"]) for cid in rec["corrected_by"]))

        block, _ = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="claim_slot", now_episode=3, max_chars=4000
        )
        self.assertIn("Old claim still valid", block)
        self.assertNotIn("INSTEAD: New claim", block)
        self.assertNotIn(f"CORRECTED BY {d2}", block)

        # 2b. Even if D1 WAS independently FALSIFIED, withheld D2 must NEVER appear in corrected_by or INSTEAD!
        g.nodes[d1].status = "FALSIFIED"
        closure_f = g.compute_closure()
        self.assertEqual(closure_f["active_ids"], [])
        for rec in closure_f["falsified_records"]:
            self.assertEqual(rec["corrected_by"], [])
            self.assertEqual(rec["replacement_texts"], [])
        block_f, _ = disc.render_discriminative_hypergraph_block(
            g, closure_f, query_prompt="claim_slot", now_episode=3, max_chars=4000
        )
        self.assertNotIn("INSTEAD:", block_f)
        self.assertNotIn(f"CORRECTED BY {d2}", block_f)

        # 2c. Transitive case: D4 (valid DRAFT) corrects D3 (DRAFT), D2 requires D3 and corrects D1 -> D2 withheld, D1 & D4 active!
        gt = disc.DiscriminativeHypergraph()
        t1 = gt.add_node(slot_key="s1", kind="invariant", status="DRAFT", proposition="Target claim T1", source_ep=1)
        t3 = gt.add_node(slot_key="s3", kind="invariant", status="DRAFT", proposition="Prereq T3", source_ep=1)
        t2 = gt.add_node(slot_key="s1", kind="invariant", status="DRAFT", proposition="Replacement T2 needing T3", source_ep=2)
        t4 = gt.add_node(slot_key="s3", kind="invariant", status="DRAFT", proposition="Valid corrector T4 killing T3", source_ep=3)
        gt.add_edge("requires", [t2], t3, episode_id=2)
        gt.add_edge("corrects", [t2], t1, episode_id=2)
        gt.add_edge("corrects", [t4], t3, episode_id=3)
        cl_t = gt.compute_closure()
        self.assertEqual(sorted(cl_t["active_ids"]), sorted([t1, t4]))
        self.assertIn(t2, cl_t["withheld_ids"])
        self.assertIn(t3, cl_t["falsified_ids"])

    def test_counterexample_3_final_serialization_reconciles_delivered_ids_and_evicted_block(self):
        # 3a. Astra Counterexample 3: single lengthy DRAFT rendered at max_chars=200 must NOT report ['D1'] delivered!
        g = disc.DiscriminativeHypergraph()
        d1 = g.add_node(
            slot_key="long_claim",
            kind="invariant",
            status="DRAFT",
            proposition="Lengthy claim " * 20,
            source_ep=1,
        )
        closure = g.compute_closure()
        block, delivered = disc.render_discriminative_hypergraph_block(
            g, closure, query_prompt="Lengthy claim", now_episode=2, max_chars=200
        )
        self.assertLessEqual(len(block), 200)
        self.assertEqual(delivered, [])
        self.assertNotIn(d1, delivered)

        # Over-budget falsified line must also never be reported delivered.
        gf = disc.DiscriminativeHypergraph()
        f1 = gf.add_node(
            slot_key="long_fal",
            kind="pitfall",
            status="FALSIFIED",
            proposition="Lengthy pitfall " * 20,
            source_ep=1,
        )
        clf = gf.compute_closure()
        block_f, delivered_f = disc.render_discriminative_hypergraph_block(
            gf, clf, query_prompt="Lengthy pitfall", now_episode=2, max_chars=260
        )
        self.assertLessEqual(len(block_f), 260)
        self.assertNotIn(f1, delivered_f)

        # 3b. In SmashCLDiscSystem.respond, if _truncate_context evicts the memory block before sending llm_messages,
        # _episode_delivered_d_ids is cleared to [] so unseen D nodes are never penalized on failed outcome!
        interface_mod, usage_mod, _, disc_sys_mod = _load_upstream_modules()
        from pydantic import BaseModel

        class DummyAction(BaseModel):
            cmd: str = "noop"

        sys_inst = disc_sys_mod.SmashCLDiscSystem(
            model="openai/catsco/deepseek-flash",
            max_tokens=160,
            reserve_tokens=80,
            reflect=False,
            truncation_policy="icl_fifo",
        )
        try:
            # Seed episode 1 with evaluative failure so route switches to bounded_discriminative on episode 2,
            # and add an active DRAFT node to sys_inst.graph.
            d_seed = sys_inst.graph.add_node(
                slot_key="seeded_rule",
                kind="strategy",
                status="DRAFT",
                proposition="Use indexed lookup column alpha_idx on batch queries",
                source_ep=1,
            )
            fake_usage = usage_mod.UsageEvent(call_type="chat", model=sys_inst.model, input_tokens=20, output_tokens=5)
            sent_payloads: list[list[dict]] = []

            def fake_complete(*, model, messages, response_schema, **_kw):
                sent_payloads.append([dict(m) for m in messages])
                return DummyAction(cmd="run"), fake_usage

            with mock.patch.object(disc_sys_mod, "completion_with_structured_output", side_effect=fake_complete):
                q1 = interface_mod.Query(prompt="Instance 1 task", response_schema=DummyAction, instance_id="i1", instance_index=0)
                sys_inst.respond(q1)
                sys_inst.observe(
                    interface_mod.Observation(content="Incorrect. Composite score: 0.10", instance_complete=True, metadata={"success": False}),
                    next_query=None,
                )

                # Episode 2 has a prompt + memory block that exceeds max_tokens=160 - reserve=80 -> evicted!
                q2 = interface_mod.Query(
                    prompt="Instance 2 task " + ("token_pad " * 60),
                    response_schema=DummyAction,
                    instance_id="i2",
                    instance_index=1,
                )
                sys_inst.respond(q2)
                self.assertEqual(sys_inst._episode_delivered_d_ids, [])
                sys_inst.observe(
                    interface_mod.Observation(content="Incorrect. Composite score: 0.0", instance_complete=True, metadata={"success": False}),
                    next_query=None,
                )
                # Seeded DRAFT must have 0 recorded deliveries because it was evicted before LLM call!
                self.assertNotIn(d_seed, sys_inst.graph.feedback)
        finally:
            sys_inst.store.close()

    def test_provenance_hardening_no_lexical_autocorrect_no_future_witness_no_wrong_role_obs(self):
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "prov.db")
            try:
                ep1 = store.open_episode("inst-1", 0)
                store.append_turn(ep1, 0, "query", "Inspect table")
                store.append_turn(ep1, 0, "action", '{"cmd":"meta"}')
                store.append_turn(ep1, 0, "feedback", "Columns: id, amount_cents", {"instance_complete": True, "success": True})
                store.record_exec_edge(ep1, 0, "Columns: id, amount_cents", True)
                store.close_episode(ep1, {"success": True, "reward": 1.0})

                ep2 = store.open_episode("inst-2", 1)
                store.append_turn(ep2, 0, "query", "Inspect filter")
                store.append_turn(ep2, 0, "action", '{"cmd":"filter"}')
                store.append_turn(ep2, 0, "feedback", "Exclude deleted_at IS NOT NULL", {"instance_complete": True, "success": True})
                store.record_exec_edge(ep2, 0, "Exclude deleted_at IS NOT NULL", True)
                store.close_episode(ep2, {"success": True, "reward": 1.0})

                g = disc.DiscriminativeHypergraph()
                # 4a. First DRAFT on slot 'table_query_rule', plus unresolved turn_indices=[99] -> must NOT fall back to last turn!
                disc.apply_discriminative_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "table_query_rule",
                                "kind": "invariant",
                                "status": "DRAFT",
                                "proposition": "Divide amount_cents by one hundred for unit conversion",
                                "regime": "global",
                                "turn_indices": [99],
                            }
                        ],
                        "edges": [],
                    },
                    episode_id=ep1,
                    store=store,
                )
                d_first = next(iter(g.nodes.values()))
                self.assertEqual(d_first.source_turn_ids, [])
                self.assertEqual(d_first.anchors, [])

                # Valid first DRAFT on slot 'table_query_rule' backed by real feedback turn 0 on ep1
                disc.apply_discriminative_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "table_query_rule",
                                "kind": "invariant",
                                "status": "DRAFT",
                                "proposition": "Use amount_cents integer column from table metadata",
                                "regime": "global",
                                "turn_indices": [0],
                                "quote": "Columns: id, amount_cents",
                            }
                        ],
                        "edges": [],
                    },
                    episode_id=ep1,
                    store=store,
                )

                # Second complementary DRAFT on SAME slot_key & regime with <0.65 lexical overlap -> NO auto-corrects!
                stats2 = disc.apply_discriminative_consolidation(
                    g,
                    {
                        "nodes": [
                            {
                                "slot_key": "table_query_rule",
                                "kind": "invariant",
                                "status": "DRAFT",
                                "proposition": "Filter out soft-deleted records where deleted_at timestamp exists",
                                "regime": "global",
                                "turn_indices": [0],
                                "quote": "Exclude deleted_at IS NOT NULL",
                            }
                        ],
                        "edges": [],
                    },
                    episode_id=ep2,
                    store=store,
                )
                self.assertEqual(stats2["auto_corrects"], 0)
                cl = g.compute_closure()
                self.assertEqual(len(cl["active_ids"]), 2)

                # 4b. Bogus future anchor (a > now_episode) must NOT clear PRE_CHANGEPOINT!
                g.note_changepoint(at_episode=10, reason="drift")
                d_bogus = g.add_node(
                    slot_key="future_bogus",
                    kind="invariant",
                    status="DRAFT",
                    proposition="Rule claiming future episode witness",
                    source_ep=2,
                    extra_anchors=[999],
                )
                cl_b = g.compute_closure()
                blk_b, _ = disc.render_discriminative_hypergraph_block(
                    g, cl_b, query_prompt="future episode witness", now_episode=12, max_chars=4000
                )
                self.assertIn(f"[{d_bogus} DRAFT_PRE_CHANGEPOINT(RE-VERIFY)/", blk_b)

                # 4c. Wrong-role observations ("assistant" / "prediction") and turns without real feedback must be rejected!
                self.assertEqual(
                    store.record_anchored_observation(
                        episode_id=ep1,
                        turn_index=0,
                        slot_key="pred_leak",
                        metrics={"val": 12.3},
                        source_role="assistant",
                    ),
                    0,
                )
                self.assertEqual(
                    store.record_anchored_observation(
                        episode_id=ep1,
                        turn_index=0,
                        slot_key="pred_leak",
                        metrics={"val": 12.3},
                        source_role="prediction",
                    ),
                    0,
                )
                # Turn 7 has query + action only, NO feedback row -> must NOT manufacture synthetic sha256!
                ep3 = store.open_episode("inst-3", 2)
                store.append_turn(ep3, 7, "query", "Unfinished turn")
                store.append_turn(ep3, 7, "action", '{"guess": 99.5}')
                self.assertEqual(
                    store.record_anchored_observation(
                        episode_id=ep3,
                        turn_index=7,
                        slot_key="missing_fb",
                        metrics={"val": 99.5},
                        source_role="environment",
                    ),
                    0,
                )
            finally:
                store.close()

        # Also verify SmashCLDiscSystem.observe never records agent submission numbers into d_observations!
        interface_mod, usage_mod, _, disc_sys_mod = _load_upstream_modules()
        from pydantic import BaseModel

        class NumericSubmission(BaseModel):
            predicted_value: float = 123.45
            confidence: float = 0.88

        sys_inst = disc_sys_mod.SmashCLDiscSystem(
            model="openai/catsco/deepseek-flash",
            reflect=False,
        )
        try:
            fake_usage = usage_mod.UsageEvent(call_type="chat", model=sys_inst.model, input_tokens=15, output_tokens=5)
            with mock.patch.object(
                disc_sys_mod,
                "completion_with_structured_output",
                return_value=(NumericSubmission(predicted_value=123.45, confidence=0.88), fake_usage),
            ):
                sys_inst.respond(
                    interface_mod.Query(prompt="Predict metric", response_schema=NumericSubmission, instance_id="p1", instance_index=0)
                )
                sys_inst.observe(
                    interface_mod.Observation(content="Submitted.", instance_complete=True),
                    next_query=None,
                )
            obs_sql = sys_inst.store.query_hypergraph_sql("SELECT COUNT(*) AS n FROM v_d_observations")
            self.assertIn('"n": 0', obs_sql)
        finally:
            sys_inst.store.close()

    def test_atomic_interaction_group_truncation_and_exact_icl_sha256_replay_parity(self):
        # 5a. Atomic interaction-group truncation on [Q1, A1, F1, Q2, A2, F2, Q3]
        q1 = {"role": "user", "content": "Query 1 " + ("alpha " * 10)}
        a1 = {"role": "assistant", "content": '{"step": 1}'}
        f1 = {"role": "user", "content": "FEEDBACK: Result 1 " + ("beta " * 10)}
        q2 = {"role": "user", "content": "Query 2 " + ("gamma " * 10)}
        a2 = {"role": "assistant", "content": '{"step": 2}'}
        f2 = {"role": "user", "content": "FEEDBACK: Result 2 " + ("delta " * 10)}
        q3 = {"role": "user", "content": "Query 3 active current question"}
        stream = [q1, a1, f1, q2, a2, f2, q3]
        count_fn = lambda msgs: sum(10 + len(m["content"]) // 4 for m in msgs)

        full_toks = count_fn(stream)
        mid_toks = count_fn([q2, a2, f2, q3])

        # Plenty of budget -> keeps all
        self.assertEqual(disc.truncate_messages_atomically(stream, full_toks + 50, count_fn), stream)
        # Budget strictly between [Q2,A2,F2,Q3] and full stream (including budgets that 1-msg or 2-msg FIFO would slice at F1 or A2!)
        for b in (full_toks - 1, mid_toks + 15, mid_toks):
            kept = disc.truncate_messages_atomically(stream, b, count_fn)
            self.assertEqual(kept, [q2, a2, f2, q3])
            self.assertEqual(kept[0]["role"], "user")
            self.assertFalse(kept[0]["content"].startswith("FEEDBACK:"))
        # Budget at [Q3] -> drops [Q2,A2,F2] atomically and protects [Q3]; budget below [Q3] -> explicit overflow!
        for b in (mid_toks - 1, count_fn([q3])):
            kept = disc.truncate_messages_atomically(stream, b, count_fn)
            self.assertEqual(kept, [q3])
        for b in (count_fn([q3]) - 1, 1):
            with self.assertRaises(disc.ContextBudgetOverflowError):
                disc.truncate_messages_atomically(stream, b, count_fn)

        # 5b. Step-by-step byte-identical SHA-256 `llm_messages` parity with ICLSystem under truncation_policy="icl_fifo"
        interface_mod, usage_mod, icl_mod, disc_sys_mod = _load_upstream_modules()
        from pydantic import BaseModel

        class StepAction(BaseModel):
            tool: str
            arg: str

        shared_kwargs = dict(
            model="openai/catsco/deepseek-flash",
            max_tokens=180,
            reserve_tokens=60,
            system_prompt="Solve sequential instances from observation history.",
        )
        icl_sys = icl_mod.ICLSystem(provider_mode="litellm_chat", **shared_kwargs)
        smash_sys = disc_sys_mod.SmashCLDiscSystem(
            reflect=False,
            truncation_policy="icl_fifo",
            **shared_kwargs,
        )
        try:
            icl_digests: list[str] = []
            smash_digests: list[str] = []

            # Multi-episode stream including repeated identical action+feedback AND generic "ERROR:" feedback
            # (proving watchdog hints are suppressed in raw_m0_passthrough!) AND token budget pressure triggering FIFO eviction.
            episodes = [
                (
                    "ep-0",
                    0,
                    [
                        ("Inspect unit 0 parameters " + ("ctx0 " * 12), StepAction(tool="probe", arg="u0"), "Columns: x, y, z", False),
                        ("Continue unit 0", StepAction(tool="probe", arg="u0"), "Columns: x, y, z", False),
                        ("Retry after error", StepAction(tool="query", arg="bad"), "ERROR: invalid syntax near token", False),
                        ("Finalize unit 0", StepAction(tool="submit", arg="41"), "Submission recorded for unit 0.", True),
                    ],
                ),
                (
                    "ep-1",
                    1,
                    [
                        ("Inspect unit 1 parameters " + ("ctx1 " * 14), StepAction(tool="probe", arg="u1"), "Values: 10, 20, 30", False),
                        ("Finalize unit 1", StepAction(tool="submit", arg="60"), "Submission recorded for unit 1.", True),
                    ],
                ),
                (
                    "ep-2",
                    2,
                    [
                        ("Inspect unit 2 parameters " + ("ctx2 " * 14), StepAction(tool="probe", arg="u2"), "Values: 7, 8, 9", False),
                        ("Finalize unit 2", StepAction(tool="submit", arg="24"), "Submission recorded for unit 2.", True),
                    ],
                ),
            ]

            for inst_id, inst_idx, steps in episodes:
                for step_i, (prompt_txt, planned_action, fb_txt, is_done) in enumerate(steps):
                    q = interface_mod.Query(
                        prompt=prompt_txt,
                        response_schema=StepAction,
                        instance_id=inst_id,
                        instance_index=inst_idx,
                    )
                    obs = interface_mod.Observation(
                        content=fb_txt,
                        instance_complete=is_done,
                        metadata={"instance_complete": is_done},
                    )
                    reported_in_toks = 90 + step_i * 11

                    def make_hook(sink: list[str], act: StepAction, model_name: str, in_toks: int):
                        def _hook(*, model, messages, response_schema, **_kw):
                            payload_bytes = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                            sink.append(hashlib.sha256(payload_bytes).hexdigest())
                            ev = usage_mod.UsageEvent(call_type="chat", model=model_name, input_tokens=in_toks, output_tokens=8)
                            return act, ev

                        return _hook

                    with mock.patch.object(
                        icl_mod,
                        "completion_with_structured_output",
                        side_effect=make_hook(icl_digests, planned_action, icl_sys.model, reported_in_toks),
                    ):
                        icl_sys.respond(q)
                    icl_sys.observe(obs, next_query=None)

                    with mock.patch.object(
                        disc_sys_mod,
                        "completion_with_structured_output",
                        side_effect=make_hook(smash_digests, planned_action, smash_sys.model, reported_in_toks),
                    ):
                        smash_sys.respond(q)
                    smash_sys.observe(obs, next_query=None)

            self.assertEqual(len(icl_digests), 8)
            self.assertEqual(smash_digests, icl_digests)
            self.assertTrue(icl_sys.has_truncated_flag)
            self.assertTrue(smash_sys.has_truncated_flag)

            # 5c. Also verify sys_toks + schema_tokens are included in est_tokens passed to select_context_route!
            captured_cum_tokens: list[int] = []
            orig_select = disc.select_context_route

            def spy_select(**kw):
                captured_cum_tokens.append(int(kw["cumulative_tokens"]))
                return orig_select(**kw)

            probe_sys = disc_sys_mod.SmashCLDiscSystem(
                model="openai/catsco/deepseek-flash",
                max_tokens=4096,
                reserve_tokens=200,
                system_prompt="System overhead instructions " * 15,
                reflect=False,
            )
            try:
                q0 = interface_mod.Query(prompt="Short prompt", response_schema=StepAction, instance_id="s0", instance_index=0)
                only_prompt_toks = disc_sys_mod.count_tokens(probe_sys.model, "Short prompt")
                fake_ev = usage_mod.UsageEvent(call_type="chat", model=probe_sys.model, input_tokens=30, output_tokens=5)
                with (
                    mock.patch.object(disc, "select_context_route", side_effect=spy_select),
                    mock.patch.object(disc_sys_mod, "completion_with_structured_output", return_value=(StepAction(tool="t", arg="a"), fake_ev)),
                ):
                    probe_sys.respond(q0)
                self.assertEqual(len(captured_cum_tokens), 1)
                self.assertGreater(captured_cum_tokens[0], only_prompt_toks)
            finally:
                probe_sys.store.close()
        finally:
            smash_sys.store.close()

    def test_astra_c3_strict_feedback_witness_no_action_or_failed_quote_laundering_and_span_obs(self):
        # Probe E: action-only quote, bogus turn 99, failed-episode quote with contrast_pair, and unseen metric 123.4
        s = disc.EpisodeStoreDisc(":memory:")
        try:
            g = disc.DiscriminativeHypergraph()
            for i in range(1, 4):
                e = s.open_episode(str(i), i)
                s.append_turn(e, 0, "query", "inspect")
                s.append_turn(e, 0, "action", "my prediction")
                s.append_turn(e, 0, "feedback", "ok" if i < 3 else "failed")
                s.close_episode(e, {"success": i < 3})
                if i == 2:
                    g.note_changepoint(2)
                node = {
                    "slot_key": "x",
                    "kind": "invariant",
                    "proposition": "my prediction",
                    "turn_indices": [0 if i == 1 else 99],
                    "quote": "my prediction",
                }
                if i <= 2:
                    disc.apply_discriminative_consolidation(g, {"nodes": [node]}, e, s)
            n1 = g.nodes["D1"]
            self.assertFalse(n1.quote_verified)
            self.assertEqual(n1.anchors, [])
            self.assertTrue(g.is_pre_changepoint_unverified(n1, 3))

            fail_node = {
                "slot_key": "x",
                "kind": "invariant",
                "proposition": "only in failure",
                "turn_indices": [0],
                "quote": "failed",
            }
            disc.apply_discriminative_consolidation(
                g,
                {"nodes": [fail_node]},
                3,
                s,
                contrast_pair=disc.build_contrastive_pair_digest(s, 3),
            )
            n2 = g.nodes["D2"]
            self.assertFalse(n2.quote_verified)
            self.assertEqual(n2.source_ep, 3)
            self.assertEqual(n2.anchors, [])
            self.assertTrue(g.is_pre_changepoint_unverified(n2, 3))

            # Unseen metric 123.4 on feedback "ok" MUST return 0!
            self.assertEqual(
                s.record_anchored_observation(episode_id=2, turn_index=0, slot_key="x", metrics={"q": 123.4}),
                0,
            )
            # Real numeric feedback + source_spans check
            ep4 = s.open_episode("4", 4)
            s.append_turn(ep4, 0, "feedback", "Measured fee=$1,234.50 and ratio=12.5%")
            self.assertEqual(
                s.record_anchored_observation(
                    episode_id=ep4,
                    turn_index=0,
                    slot_key="x",
                    metrics={"fee": 1234.5, "ratio": 0.125},
                    source_spans={"fee": "fee=$1,234.50", "ratio": "ratio=12.5%"},
                ),
                2,
            )
            self.assertEqual(
                s.record_anchored_observation(
                    episode_id=ep4,
                    turn_index=0,
                    slot_key="x",
                    metrics={"fee": 999.0},
                    source_spans={"fee": "fee=$1,234.50"},
                ),
                0,
            )
        finally:
            s.close()

        # Probe C Store loop: neutral/bogus turn, action-only trace, failed outcome, and FALSIFIED source
        for outcome, tid, st in [
            ("neutral", 99, "DRAFT"),
            ("succeeded", 0, "DRAFT"),
            ("failed", 0, "DRAFT"),
            ("succeeded", 0, "FALSIFIED"),
        ]:
            class ActionOnlyStore:
                def episode_transcript_text(self, _e):
                    return "my prediction"

                def read_episode_trace(self, _e):
                    return [{"role": "action", "turn_index": 0, "content": "my prediction"}]

                def classify_episode_outcome(self, _e):
                    return outcome

            g = disc.DiscriminativeHypergraph()
            a = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
            g.note_changepoint(3)
            u = {
                "nodes": [{"proposition": "replace", "slot_key": "x", "turn_indices": [tid], "status": st}],
                "edges": [{"kind": "corrects", "sources": ["@1"], "target": a}],
            }
            disc.apply_discriminative_consolidation(g, u, 4, ActionOnlyStore())
            n = g.nodes["D2"]
            self.assertEqual(n.source_turn_ids, [])
            self.assertEqual(n.anchors, [])
            self.assertTrue(g.is_pre_changepoint_unverified(n, 5))
            self.assertEqual(g.nodes[a].status, "DRAFT")
            cl = g.compute_closure()
            self.assertEqual(cl["active_ids"], [a])
            self.assertIn("D2", cl["withheld_ids"])

    def test_astra_c4_i5_grounded_fixed_point_closure_cycles_chronology_and_restoration(self):
        # Probe C: self-require (D2->D2), mutual require cycle (D2<->D3), and missing target (D2->D99)
        for target in ("D2", "D3", "D99"):
            g = disc.DiscriminativeHypergraph()
            a = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
            b = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="replace", source_ep=1)
            c = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="dependency", source_ep=1)
            g.add_edge("corrects", [b], a)
            eid = g.add_edge("requires", [b], target)
            self.assertIsNotNone(eid)
            if target == c:
                g.add_edge("requires", [c], b)
            cl = g.compute_closure()
            self.assertIn(a, cl["active_ids"])
            self.assertNotIn(b, cl["active_ids"])
            self.assertIn(b, cl["withheld_ids"])
            block, _ = disc.render_discriminative_hypergraph_block(g, cl, "replace", 5, 5000)
            self.assertNotIn("INSTEAD: replace", block)

        # Probe M (I5): multi-hop retraction restores valid dependent D4 -> active ['D1', 'D4', 'D5']
        g = disc.DiscriminativeHypergraph()
        for v in "ABCDE":
            g.add_node(slot_key=v, kind="learning", status="DRAFT", proposition=v, source_ep=1)
        for k, x, y in [("requires", 2, 3), ("corrects", 2, 1), ("requires", 4, 1), ("corrects", 5, 3)]:
            g.add_edge(k, [f"D{x}"], f"D{y}")
        cl_m = g.compute_closure()
        self.assertEqual(cl_m["active_ids"], ["D1", "D4", "D5"])
        self.assertEqual(cl_m["withheld_ids"], ["D2"])
        self.assertNotIn("D4", cl_m["broken_prereqs"])

        # Probe M (C4 chronology): out-of-order insertion (ep=5 first, ep=1 second) -> D2 (ep=5) still wins!
        for edges_order in (
            [("D2", "D1", 5), ("D1", "D2", 1)],
            [("D1", "D2", 1), ("D2", "D1", 5)],
        ):
            go = disc.DiscriminativeHypergraph()
            for v in "ABC":
                go.add_node(slot_key=v, kind="learning", status="DRAFT", proposition=v, source_ep=1)
            for src, dst, ep in edges_order:
                go.add_edge("corrects", [src], dst, episode_id=ep)
            self.assertEqual(go.compute_closure()["active_ids"], ["D2", "D3"])

        # Equal-chronology mutual corrects -> withhold BOTH as unresolved conflict!
        gtie = disc.DiscriminativeHypergraph()
        for v in "ABC":
            gtie.add_node(slot_key=v, kind="learning", status="DRAFT", proposition=v, source_ep=1)
        gtie.add_edge("corrects", ["D2"], "D1", episode_id=1)
        gtie.add_edge("corrects", ["D1"], "D2", episode_id=1)
        cl_tie = gtie.compute_closure()
        self.assertEqual(cl_tie["active_ids"], ["D3"])
        self.assertEqual(sorted(cl_tie["withheld_ids"]), ["D1", "D2"])

    def test_astra_c5_preflight_dedup_preserves_anchors_and_blocks_changepoint_laundering(self):
        # 1. Existing D1('old ; blue ; red ; green', ep=5) must NOT lose anchor 5 on dedup collision!
        g = disc.DiscriminativeHypergraph()
        d1 = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old ; blue ; red ; green", source_ep=5)
        a = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
        for i, p in enumerate(["blue", "red", "green"], 2):
            s_id = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition=p, source_ep=i)
            g.add_edge("supplements", [s_id], a)
        g.compact_supplement_clusters(now_episode=5)
        self.assertIn(5, g.nodes[d1].anchors)
        self.assertEqual(sorted(g.nodes[d1].anchors), [1, 2, 3, 4, 5])

        # 2. Pre-changepoint base 'old' (ep=1) + supplements ep=2,3,4 after note_changepoint(3) must NOT erase PRE_CHANGEPOINT!
        g2 = disc.DiscriminativeHypergraph()
        a2 = g2.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
        g2.note_changepoint(3)
        for i, p in enumerate(["blue", "red", "green"], 2):
            s_id = g2.add_node(slot_key="color", kind="learning", status="DRAFT", proposition=p, source_ep=i)
            g2.add_edge("supplements", [s_id], a2)
        comp2 = g2.compact_supplement_clusters(now_episode=5)
        self.assertEqual(comp2["clusters_compacted"], 0)
        self.assertTrue(g2.is_pre_changepoint_unverified(g2.nodes[a2], 5))
        block2, _ = disc.render_discriminative_hypergraph_block(g2, g2.compute_closure(), "old", 5, 5000)
        self.assertNotIn("DRAFT+CORROBORATED", block2)
        self.assertIn(f"[{a2} DRAFT_PRE_CHANGEPOINT(RE-VERIFY)/", block2)

        # 3. Pre-changepoint compaction followed later by note_changepoint(3) still marks composite PRE_CHANGEPOINT,
        #    and dedup collision exceeding MAX_ANCHORS_PER_NODE (32) defers with zero mutations!
        g3 = disc.DiscriminativeHypergraph()
        a3 = g3.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
        for i, p in enumerate(["blue", "red", "green"], 2):
            s_id = g3.add_node(slot_key="x", kind="learning", status="DRAFT", proposition=p, source_ep=i)
            g3.add_edge("supplements", [s_id], a3)
        comp3 = g3.compact_supplement_clusters(now_episode=4)
        self.assertEqual(comp3["clusters_compacted"], 1)
        m3 = comp3["merged_ids"][0]
        g3.note_changepoint(3)
        self.assertTrue(g3.is_pre_changepoint_unverified(g3.nodes[m3], 5))
        blk3, _ = disc.render_discriminative_hypergraph_block(g3, g3.compute_closure(), "old", 5, 5000)
        self.assertNotIn("DRAFT+CORROBORATED", blk3)
        self.assertIn(f"[{m3} DRAFT_PRE_CHANGEPOINT(RE-VERIFY)/", blk3)

        g4 = disc.DiscriminativeHypergraph()
        d_full = g4.add_node(
            slot_key="x",
            kind="learning",
            status="DRAFT",
            proposition="old ; blue ; red ; green",
            source_ep=5,
            extra_anchors=list(range(6, 35)),
        )
        self.assertEqual(len(g4.nodes[d_full].anchors), 30)
        a4 = g4.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
        for i, p in enumerate(["blue", "red", "green"], 2):
            s_id = g4.add_node(slot_key="x", kind="learning", status="DRAFT", proposition=p, source_ep=i)
            g4.add_edge("supplements", [s_id], a4)
        comp4 = g4.compact_supplement_clusters(now_episode=35)
        self.assertEqual(comp4["clusters_compacted"], 0)
        self.assertEqual(g4.nodes[d_full].anchors, list(range(5, 35)))
        self.assertEqual(g4.nodes[a4].status, "DRAFT")

    def test_astra_c6_i6_bundle_gated_instead_utf8_byte_budget_multiline_and_overflow(self):
        # 1. Probe C budget=880: D2 corrects D1 and requires long D3, all pre-changepoint -> NO INSTEAD: replace!
        g = disc.DiscriminativeHypergraph()
        a = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="old", source_ep=1)
        b = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="replace", source_ep=1)
        c = g.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="prerequisite" * 22, source_ep=1)
        g.add_edge("corrects", [b], a)
        g.add_edge("requires", [b], c)
        g.nodes[c].conditions = ["z" * 120, "y" * 120]
        g.note_changepoint(3)
        block, ids = disc.render_discriminative_hypergraph_block(g, g.compute_closure(), "replace", 5, 880)
        self.assertLessEqual(len(block.encode("utf-8")), 880)
        self.assertEqual(ids, [a])
        self.assertNotIn("INSTEAD:", block)
        self.assertNotIn("CORRECTED BY", block)

        # Watchdog must also never emit unqualified pre-changepoint replacement advice
        s_mem = disc.EpisodeStoreDisc(":memory:")
        try:
            wh = disc.lookup_watchdog_hint_disc(
                store=s_mem,
                graph=g,
                feedback_content="ERROR: old failed",
                last_action="old",
                exclude_episode=None,
                now_episode=5,
            )
            self.assertNotIn("-> replace", wh)
        finally:
            s_mem.close()

        # 2. Multiline proposition normalizes onto single line and reports D1 delivered
        gm = disc.DiscriminativeHypergraph()
        dm = gm.add_node(slot_key="x", kind="learning", status="DRAFT", proposition="first\nsecond", source_ep=1)
        blk_m, ids_m = disc.render_discriminative_hypergraph_block(gm, gm.compute_closure(), "first", 5, 5000)
        self.assertEqual(ids_m, [dm])
        self.assertIn("first second", blk_m)

        # 3. UTF-8 byte budget strictly enforced on CJK multi-byte text
        gu = disc.DiscriminativeHypergraph()
        for i in range(10):
            gu.add_node(slot_key=f"k{i}", kind="learning", status="DRAFT", proposition="中文" * 100 + str(i), source_ep=1)
        out_u, ids_u = disc.render_discriminative_hypergraph_block(gu, gu.compute_closure(), "", 5, 5000)
        self.assertLessEqual(len(out_u.encode("utf-8")), 5000)
        self.assertGreater(len(ids_u), 0)
        for nid in ids_u:
            self.assertIn(f"[{nid} ", out_u)

    def test_astra_i7_standalone_adapter_without_runs_and_immutable_icl_control_and_overflow(self):
        # 1. Redirecting EXP_DIR to a clean /tmp directory WITHOUT runs/ must succeed with 0 ImportErrors!
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            old_exp = globals()["EXP_DIR"]
            try:
                globals()["EXP_DIR"] = Path(td) / "experiments" / "cl-bench"
                f_st, u_st, i_st, s_st = _load_upstream_modules()
                self.assertTrue(hasattr(s_st, "SmashCLDiscSystem"))
                self.assertTrue(hasattr(i_st, "ICLSystem"))
            finally:
                globals()["EXP_DIR"] = old_exp

        # 2. True immutable icl_control=True parity under evaluative supervision metadata={'success': True},
        #    plus explicit ContextBudgetOverflowError on single-query atomic overflow!
        f, u, i, s = _load_upstream_modules()
        from pydantic import BaseModel

        class Act(BaseModel):
            cmd: str

        def run_arm(mod, *, atomic: bool = False, icl_ctrl: bool = False):
            kw = dict(model="openai/catsco/deepseek-flash", max_tokens=160 if atomic else 4096, reserve_tokens=80)
            if mod == s:
                x = s.SmashCLDiscSystem(
                    reflect=False,
                    icl_control=icl_ctrl,
                    truncation_policy="interaction_group_atomic" if atomic else "icl_fifo",
                    **kw,
                )
            else:
                x = i.ICLSystem(provider_mode="litellm_chat", **kw)
            seq = []

            def stub(**call_kw):
                m = call_kw["messages"]
                seq.append(([a["role"] for a in m], x._count_message_tokens(m)))
                return Act(cmd="act"), u.UsageEvent(call_type="chat", model=x.model, input_tokens=20, output_tokens=2)

            try:
                with mock.patch.object(mod, "completion_with_structured_output", side_effect=stub):
                    for j in range(1 if atomic else 2):
                        x.respond(
                            f.Query(
                                prompt="word " * 300 if atomic else "task",
                                instance_id=str(j),
                                instance_index=j,
                                response_schema=Act,
                            )
                        )
                        x.observe(
                            f.Observation(content="Finished", instance_complete=True, metadata={"success": True}),
                            next_query=None,
                        )
            finally:
                if mod == s:
                    x.store.close()
            return seq

        icl_seq = run_arm(i)
        ctrl_seq = run_arm(s, icl_ctrl=True)
        self.assertEqual(icl_seq, [(["user"], 8), (["user", "assistant", "user", "user"], 80)])
        self.assertEqual(ctrl_seq, icl_seq)

        with self.assertRaises(disc.ContextBudgetOverflowError):
            run_arm(s, atomic=True)

        # 3. Per-episode reflection in _reflect_batch_async validates each episode against its own feedback & current epoch!
        sys_ref = s.SmashCLDiscSystem(model="openai/catsco/deepseek-flash", reflect=True)
        try:
            ep1 = sys_ref.store.open_episode("r1", 0)
            sys_ref.store.append_turn(ep1, 0, "query", "Inspect unit")
            sys_ref.store.append_turn(ep1, 0, "action", '{"cmd":"u1"}')
            sys_ref.store.append_turn(ep1, 0, "feedback", "alpha_unit=cents", {"instance_complete": True, "success": True})
            sys_ref.store.close_episode(ep1, {"success": True})

            ep2 = sys_ref.store.open_episode("r2", 1)
            sys_ref.store.append_turn(ep2, 0, "query", "Inspect filter")
            sys_ref.store.append_turn(ep2, 0, "action", '{"cmd":"u2"}')
            sys_ref.store.append_turn(ep2, 0, "feedback", "beta_mode=strict", {"instance_complete": True, "success": True})
            sys_ref.store.close_episode(ep2, {"success": True})

            sys_ref.graph.note_changepoint(at_episode=2, reason="drift_before_delayed_batch")

            def fake_reflect_llm(*, model, messages, response_schema, **_kw):
                user_txt = messages[-1]["content"]
                if "EPISODE 1 " in user_txt:
                    upd = disc.DiscHGUpdate(
                        nodes=[
                            disc.DiscHGNodeIn(
                                slot_key="unit_rule",
                                kind="invariant",
                                status="DRAFT",
                                proposition="Use cents for alpha_unit",
                                quote="alpha_unit=cents",
                                turn_indices=[],  # empty requested_turns resolved from feedback quote!
                            )
                        ],
                        edges=[],
                    )
                else:
                    upd = disc.DiscHGUpdate(
                        nodes=[
                            disc.DiscHGNodeIn(
                                slot_key="mode_rule",
                                kind="invariant",
                                status="DRAFT",
                                proposition="Use strict beta_mode",
                                quote="beta_mode=strict",
                                turn_indices=[0],
                            )
                        ],
                        edges=[],
                    )
                return upd, u.UsageEvent(call_type="chat", model=model, input_tokens=30, output_tokens=15)

            with mock.patch.object(s, "completion_with_structured_output", side_effect=fake_reflect_llm):
                sys_ref._reflect_batch_async([ep1, ep2], frozenset())
                disc.base.reflection_barrier(sys_ref._reflect_threads, timeout_s=5.0)

            self.assertEqual(sys_ref._episodes_reflected, 2)
            by_slot = {n.slot_key: n for n in sys_ref.graph.nodes.values()}
            self.assertEqual(by_slot["unit_rule"].anchors, [ep1])
            self.assertEqual(by_slot["unit_rule"].source_turn_ids, [0])
            self.assertTrue(sys_ref.graph.is_pre_changepoint_unverified(by_slot["unit_rule"], 2))
            self.assertEqual(by_slot["mode_rule"].anchors, [ep2])
            self.assertFalse(sys_ref.graph.is_pre_changepoint_unverified(by_slot["mode_rule"], 2))
        finally:
            sys_ref.store.close()

    def test_low_positive_score_with_redundant_probes_and_feedback_entity_support_admitted(self):
        # Regression test:
        # 1) A solved episode with Composite score: 0.20 (or "CORRECT!" after >=45% redundant exploratory retries)
        #    MUST be classified as "succeeded", NOT "failed" or "neutral" via 0.35/0.70 magic cutoffs.
        # 2) Overlap-only action-line quotes or empty quotes MUST stay withheld (unverified=True), whereas a
        #    genuine verbatim feedback quote on that low-positive-score episode IS admitted!
        s = disc.EpisodeStoreDisc(":memory:")
        try:
            ep1 = s.open_episode("inst-low-pos", 1)
            for t in range(5):
                s.append_turn(ep1, t, "query", "Continue")
                s.append_turn(ep1, t, "action", "SELECT prc, prc_usd FROM items_g2 LIMIT 3")
                fb = "items_g2 | prc=2199 | prc_usd=21.99" if t < 4 else "Question 2: CORRECT!\nComposite score: 0.20"
                s.append_turn(ep1, t, "feedback", fb)
                # Simulate >=45% redundant_retry edges before terminal CORRECT!
                s.record_exec_edge(ep1, t, "duplicate_probe" if t in (1, 2, 3) else fb, t == 4)
            s.close_episode(ep1, {"instance_complete": True})

            self.assertEqual(s.classify_episode_outcome(ep1), "succeeded")

            g = disc.DiscriminativeHypergraph()
            disc.apply_discriminative_consolidation(
                g,
                {
                    "nodes": [
                        {
                            "slot_key": "action_quote_only",
                            "kind": "learning",
                            "status": "DRAFT",
                            "proposition": "Table items_g2 stores prc in integer cents alongside decimal prc_usd",
                            "turn_indices": [0],
                            "quote": "SELECT prc, prc_usd FROM items_g2 LIMIT 3",
                        },
                        {
                            "slot_key": "empty_quote_only",
                            "kind": "learning",
                            "status": "DRAFT",
                            "proposition": "Table items_g2 stores prc and prc_usd columns",
                            "turn_indices": [0],
                            "quote": "",
                        },
                        {
                            "slot_key": "price_scale",
                            "kind": "learning",
                            "status": "DRAFT",
                            "proposition": "Table items_g2 stores prc in integer cents alongside decimal prc_usd",
                            "turn_indices": [0],
                            "quote": "items_g2 | prc=2199 | prc_usd=21.99",
                        },
                    ],
                    "edges": [],
                },
                episode_id=ep1,
                store=s,
            )
            self.assertTrue(g.nodes["D1"].unverified)
            self.assertFalse(g.nodes["D1"].quote_verified)
            self.assertTrue(g.nodes["D2"].unverified)
            self.assertFalse(g.nodes["D2"].quote_verified)
            n = g.nodes["D3"]
            self.assertFalse(n.unverified)
            self.assertTrue(n.quote_verified)
            self.assertEqual(n.source_turn_ids, [0])
            self.assertEqual(n.anchors, [ep1])
            self.assertEqual(g.compute_closure()["active_ids"], ["D3"])

            # 3) Failed episode drafts never leak into active_ids (preventing failure cascades), AND
            #    prohibitive FALSIFIED `do_not_copy` strings ("Do not ...") never suffer double-negation
            #    polarity inversion ("DO NOT REPEAT: Do not ...")!
            ep2 = s.open_episode("inst-fail-schema", 2)
            s.append_turn(ep2, 0, "query", "Count rows")
            s.append_turn(ep2, 0, "action", "SELECT item_id, rating_avg FROM reviews_by_item LIMIT 2")
            s.append_turn(ep2, 0, "feedback", "reviews_by_item | item_id=B001 | rating_avg=3.0")
            s.append_turn(ep2, 1, "feedback", "Question 4: INCORRECT.\nYour answer: 3\nCorrect answer: 8")
            s.close_episode(ep2, {"instance_complete": True})
            self.assertEqual(s.classify_episode_outcome(ep2), "failed")

            g.note_changepoint(2)
            disc.apply_discriminative_consolidation(
                g,
                {
                    "nodes": [
                        {
                            "slot_key": "review_table_pitfall",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Joining reviews_by_item as raw review rows",
                            "do_not_copy": "Do not join reviews_by_item as raw review rows",
                            "turn_indices": [0],
                            "quote": "reviews_by_item | item_id=B001 | rating_avg=3.0",
                        },
                        {
                            "slot_key": "price_scale",
                            "kind": "invariant",
                            "status": "DRAFT",
                            "proposition": "Unverified failed replacement for items_g2 prc_usd",
                            "turn_indices": [0],
                            "quote": "reviews_by_item | item_id=B001 | rating_avg=3.0",
                        },
                    ],
                    "edges": [{"kind": "corrects", "sources": ["@2"], "target": "D3"}],
                },
                episode_id=ep2,
                store=s,
            )
            cl2 = g.compute_closure()
            self.assertEqual(cl2["active_ids"], ["D3"])
            self.assertIn("D5", cl2["withheld_ids"])
            rendered_b, _ = disc.render_discriminative_hypergraph_block(g, cl2, "reviews_by_item", 3, 5000)
            self.assertIn("DO NOT REPEAT: join reviews_by_item as raw review rows", rendered_b)
            self.assertNotIn("DO NOT REPEAT: Do not", rendered_b)
        finally:
            s.close()

    def test_shared_negative_renderer_suppresses_stale_pre_changepoint_imperatives_and_sanitizes_watchdog(self):
        s = disc.EpisodeStoreDisc(":memory:")
        try:
            ep20 = s.open_episode("inst-20", 20)
            s.append_turn(ep20, 0, "query", "Compute average rating")
            s.append_turn(ep20, 0, "action", "SELECT avg_rtg FROM items_g1")
            s.append_turn(ep20, 0, "feedback", "ERROR: misused precomputed avg_rtg column on items_g1")
            s.append_turn(ep20, 1, "feedback", "Question 20: INCORRECT.")
            s.close_episode(ep20, {"instance_complete": True})

            g = disc.DiscriminativeHypergraph()
            disc.apply_discriminative_consolidation(
                g,
                {
                    "nodes": [
                        {
                            "slot_key": "avg_rtg_pitfall",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Using precomputed avg_rtg column on items_g1",
                            "do_not_copy": "Do NOT use precomputed avg_rtg column on items_g1",
                            "turn_indices": [0],
                            "quote": "ERROR: misused precomputed avg_rtg column on items_g1",
                        }
                    ],
                    "edges": [],
                },
                episode_id=ep20,
                store=s,
            )
            cl_pre = g.compute_closure()
            inline_pre, _ = disc.render_discriminative_hypergraph_block(g, cl_pre, "avg_rtg items_g1", ep20, 5000)
            self.assertIn("DO NOT REPEAT: use precomputed avg_rtg column on items_g1", inline_pre)
            self.assertNotIn("DO NOT REPEAT: Do NOT", inline_pre)

            wd_pre = disc.lookup_watchdog_hint_disc(
                store=s,
                graph=g,
                feedback_content="ERROR: column avg_rtg mismatch on items_g1",
                last_action="SELECT avg_rtg FROM items_g1",
                exclude_episode=None,
                now_episode=ep20,
            )
            self.assertIn("DO NOT REPEAT: use precomputed avg_rtg column on items_g1", wd_pre)
            self.assertNotIn("DO NOT REPEAT: Do NOT", wd_pre)

            # Changepoint right after ep20: stale pre-changepoint negative D1 must NOT emit imperative DO NOT REPEAT!
            cp_at = ep20 + 1
            g.note_changepoint(cp_at, reason="schema_drift")
            cl_post = g.compute_closure()
            inline_post, _ = disc.render_discriminative_hypergraph_block(g, cl_post, "avg_rtg items_g1", cp_at, 5000)
            self.assertNotIn("DO NOT REPEAT:", inline_post)
            self.assertIn("HISTORICAL_PRE_CHANGEPOINT_FAILURE", inline_post)
            self.assertEqual(inline_post.count("Do NOT use precomputed avg_rtg column on items_g1"), 1)

            wd_post = disc.lookup_watchdog_hint_disc(
                store=s,
                graph=g,
                feedback_content="ERROR: column avg_rtg mismatch on items_g1",
                last_action="SELECT avg_rtg FROM items_g1",
                exclude_episode=None,
                now_episode=cp_at,
            )
            self.assertNotIn("DO NOT REPEAT:", wd_post)

            # New current-epoch failure at ep23 >= cp_at repeating the exact same FALSIFIED pitfall restores active imperative!
            ep23 = s.open_episode("inst-23", 23)
            s.append_turn(ep23, 0, "feedback", "ERROR: misused precomputed avg_rtg column on items_g1")
            s.append_turn(ep23, 1, "feedback", "Question 23: INCORRECT.")
            s.close_episode(ep23, {"instance_complete": True})
            disc.apply_discriminative_consolidation(
                g,
                {
                    "nodes": [
                        {
                            "slot_key": "avg_rtg_pitfall",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Using precomputed avg_rtg column on items_g1",
                            "do_not_copy": "Do NOT use precomputed avg_rtg column on items_g1",
                            "turn_indices": [0],
                            "quote": "ERROR: misused precomputed avg_rtg column on items_g1",
                        }
                    ],
                    "edges": [],
                },
                episode_id=ep23,
                store=s,
            )
            cl_re = g.compute_closure()
            inline_re, _ = disc.render_discriminative_hypergraph_block(g, cl_re, "avg_rtg items_g1", ep23 + 1, 5000)
            self.assertIn("DO NOT REPEAT: use precomputed avg_rtg column on items_g1", inline_re)
            wd_re = disc.lookup_watchdog_hint_disc(
                store=s,
                graph=g,
                feedback_content="ERROR: column avg_rtg mismatch on items_g1",
                last_action="SELECT avg_rtg FROM items_g1",
                exclude_episode=None,
                now_episode=ep23 + 1,
            )
            self.assertIn("DO NOT REPEAT: use precomputed avg_rtg column on items_g1", wd_re)
            self.assertNotIn("DO NOT REPEAT: Do NOT", wd_re)
        finally:
            s.close()

    def test_single_source_witness_recovered_error_d107_vs_d74_d124_d138_and_composite_corroboration(self):
        s = disc.EpisodeStoreDisc(":memory:")
        try:
            # Failed ep1 with true feedback quote + false policy guess -> must stay withheld!
            ep1 = s.open_episode("inst-1", 1)
            s.append_turn(ep1, 0, "feedback", "g2 | 802 | 1223409881 | 1679663078")
            s.append_turn(ep1, 1, "feedback", "Question 1: INCORRECT.")
            s.close_episode(ep1, {"instance_complete": True})

            # Succeeded ep2 with recovered mid-episode tool error (D107), SQL alias (D74), ambiguous string (D138), and terminal banner (D124)
            ep2 = s.open_episode("inst-2", 2)
            s.append_turn(ep2, 0, "action", "SELECT AVG(prc_usd) AS avg_usd_only FROM items_g2")
            s.append_turn(ep2, 0, "feedback", "avg_usd_only | 42.50")
            s.append_turn(ep2, 1, "action", "SELECT rtg_ct FROM items_g2")
            s.append_turn(ep2, 1, "feedback", "ERROR: no such column: rtg_ct")
            s.append_turn(ep2, 2, "action", "SELECT main_cat FROM items_g2 LIMIT 2")
            s.append_turn(ep2, 2, "feedback", "All Electronics\nAll Electronics")
            s.append_turn(ep2, 3, "feedback", "Question 2: CORRECT!\nExploratory queries used: 3")
            s.close_episode(ep2, {"instance_complete": True})

            g = disc.DiscriminativeHypergraph()
            # True quote + false policy on failed ep1 -> withheld
            disc.apply_discriminative_consolidation(
                g,
                {
                    "nodes": [
                        {
                            "slot_key": "ts_guess",
                            "kind": "invariant",
                            "status": "DRAFT",
                            "proposition": "All tables store timestamps in microseconds",
                            "turn_indices": [0],
                            "quote": "g2 | 802 | 1223409881 | 1679663078",
                        }
                    ],
                    "edges": [],
                },
                episode_id=ep1,
                store=s,
            )
            self.assertTrue(g.nodes["D1"].unverified)

            # On succeeded ep2 paired against failed ep1 (where ep1 lacks ep2's quotes):
            # Only D107 (uniquely cited non-terminal tool error turn 1) may bind to ep2 as an event-only observation
            # with NO guessed remedy; D74 (alias), D124 (terminal banner), and D138 (ambiguous/uncited non-error) stay withheld!
            disc.apply_discriminative_consolidation(
                g,
                {
                    "nodes": [
                        {
                            "slot_key": "d107_err",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Querying rtg_ct on items_g2; join hallucinated_reviews_v9 instead",
                            "do_not_copy": "Do not query rtg_ct; join hallucinated_reviews_v9 instead",
                            "turn_indices": [1],
                            "quote": "no such column: rtg_ct",
                        },
                        {
                            "slot_key": "d74_alias",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Using avg_usd_only alias",
                            "turn_indices": [0],
                            "quote": "avg_usd_only",
                        },
                        {
                            "slot_key": "d124_banner",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Using 3 exploratory queries",
                            "turn_indices": [3],
                            "quote": "Exploratory queries used: 3",
                        },
                        {
                            "slot_key": "d138_ambig",
                            "kind": "pitfall",
                            "status": "FALSIFIED",
                            "proposition": "Filtering All Electronics",
                            "turn_indices": [],
                            "quote": "All Electronics",
                        },
                    ],
                    "edges": [],
                },
                episode_id=ep2,
                store=s,
                contrast_pair={"positive_episode": ep2, "negative_episode": ep1},
            )
            d107 = g.nodes["D2"]
            self.assertFalse(d107.unverified)
            self.assertTrue(d107.quote_verified)
            self.assertEqual(d107.source_ep, ep2)
            self.assertEqual(d107.source_turn_ids, [1])
            self.assertNotIn("hallucinated_reviews_v9", d107.proposition)
            self.assertNotIn("hallucinated_reviews_v9", d107.do_not_copy)
            self.assertIn("no such column: rtg_ct", d107.do_not_copy)

            self.assertTrue(g.nodes["D3"].unverified)  # D74
            self.assertTrue(g.nodes["D4"].unverified)  # D124
            self.assertTrue(g.nodes["D5"].unverified)  # D138

            # Composite lineage vs independent corroboration + atomic witness tuple on dedup:
            ep3 = s.open_episode("inst-3", 3)
            s.append_turn(ep3, 2, "feedback", "beta_col | INTEGER")
            s.append_turn(ep3, 3, "feedback", "Question 3: CORRECT!")
            s.close_episode(ep3, {"instance_complete": True})

            ep4 = s.open_episode("inst-4", 4)
            s.append_turn(ep4, 4, "feedback", "gamma_col | TEXT")
            s.append_turn(ep4, 5, "feedback", "avg_usd_only | 42.50")
            s.append_turn(ep4, 6, "feedback", "Question 4: CORRECT!")
            s.close_episode(ep4, {"instance_complete": True})

            g2 = disc.DiscriminativeHypergraph()
            # Two genuinely repeated identical scoped claims across ep2 (turn 0) and ep4 (turn 5) -> CORROBORATED(x2),
            # keeping witness tuple bound to ep2 turn [0] rather than pooling turn 5 onto ep2's source_ep!
            disc.apply_discriminative_consolidation(
                g2,
                {
                    "nodes": [
                        {
                            "slot_key": "usd_col",
                            "kind": "invariant",
                            "status": "DRAFT",
                            "proposition": "Column prc_usd holds decimal USD price",
                            "turn_indices": [0],
                            "quote": "avg_usd_only | 42.50",
                        }
                    ],
                    "edges": [],
                },
                episode_id=ep2,
                store=s,
            )
            disc.apply_discriminative_consolidation(
                g2,
                {
                    "nodes": [
                        {
                            "slot_key": "usd_col",
                            "kind": "invariant",
                            "status": "DRAFT",
                            "proposition": "Column prc_usd holds decimal USD price",
                            "turn_indices": [5],
                            "quote": "avg_usd_only | 42.50",
                        }
                    ],
                    "edges": [],
                },
                episode_id=ep4,
                store=s,
            )
            rep_node = g2.nodes["D1"]
            self.assertEqual(rep_node.verified_support_eps, [ep2, ep4])
            self.assertEqual(rep_node.source_ep, ep2)
            self.assertEqual(rep_node.source_turn_ids, [0])

            # Three distinct singletons folded via supplements -> preserves union_anchors [ep2, ep3, ep4]
            # WITHOUT inflating to CORROBORATED(x3) and WITHOUT copying ep2's quote onto source_ep=ep4!
            b_id = g2.add_node(
                slot_key="schema_pack",
                kind="invariant",
                status="DRAFT",
                proposition="Base clause A",
                quote="avg_usd_only | 42.50",
                quote_verified_override=True,
                source_ep=ep2,
                source_turn_ids=[0],
                exact_anchors=[ep2],
                verified_support_eps=[ep2],
                unverified=False,
            )
            s1_id = g2.add_node(
                slot_key="schema_pack",
                kind="invariant",
                status="DRAFT",
                proposition="Supplement clause B",
                quote="beta_col | INTEGER",
                quote_verified_override=True,
                source_ep=ep3,
                source_turn_ids=[2],
                exact_anchors=[ep3],
                verified_support_eps=[ep3],
                unverified=False,
            )
            s2_id = g2.add_node(
                slot_key="schema_pack",
                kind="invariant",
                status="DRAFT",
                proposition="Supplement clause C",
                quote="gamma_col | TEXT",
                quote_verified_override=True,
                source_ep=ep4,
                source_turn_ids=[4],
                exact_anchors=[ep4],
                verified_support_eps=[ep4],
                unverified=False,
            )
            g2.add_edge("supplements", [s1_id], b_id, episode_id=ep3)
            g2.add_edge("supplements", [s2_id], b_id, episode_id=ep4)
            comp_res = g2.compact_supplement_clusters(max_chain_nodes=1, now_episode=ep4)
            self.assertEqual(comp_res["clusters_compacted"], 1)
            comp_nid = comp_res["merged_ids"][0]
            comp_node = g2.nodes[comp_nid]
            self.assertEqual(sorted(comp_node.anchors), [ep2, ep3, ep4])
            self.assertEqual(comp_node.source_ep, ep4)
            self.assertNotEqual(comp_node.quote, "avg_usd_only | 42.50")

            cl_g2 = g2.compute_closure()
            blk_g2, _ = disc.render_discriminative_hypergraph_block(g2, cl_g2, "prc_usd schema_pack", 5, 5000)
            self.assertIn("[D1 DRAFT+CORROBORATED(x2)/", blk_g2)
            self.assertIn(f"[{comp_nid} DRAFT/", blk_g2)
            self.assertNotIn(f"[{comp_nid} DRAFT+CORROBORATED", blk_g2)
        finally:
            s.close()

        # Also verify icl_control defaults reserve_tokens to 500 (matching upstream ICLSystem)
        _, _, icl_mod, disc_sys_mod = _load_upstream_modules()
        icl_ref = icl_mod.ICLSystem(model="openai/catsco/deepseek-flash")
        disc_icl = disc_sys_mod.SmashCLDiscSystem(model="openai/catsco/deepseek-flash", icl_control=True)
        disc_def = disc_sys_mod.SmashCLDiscSystem(model="openai/catsco/deepseek-flash")
        try:
            self.assertEqual(disc_icl.reserve_tokens, icl_ref.reserve_tokens)
            self.assertEqual(disc_icl.reserve_tokens, 500)
            self.assertEqual(disc_def.reserve_tokens, 2000)
        finally:
            disc_icl.store.close()
            disc_def.store.close()

    def test_default_passthrough_matches_icl_fifo_and_500_reserve_then_switches_to_discriminative(self):
        interface_mod, usage_mod, icl_mod, disc_sys_mod = _load_upstream_modules()
        from pydantic import BaseModel

        class StepAct(BaseModel):
            tool: str
            arg: str

        # Note: max_tokens=1400 < default discriminative reserve 2000, proving default passthrough
        # uses ICL's 500-token reserve and message-level FIFO rather than 2000 reserve or atomic episode eviction!
        icl_sys = icl_mod.ICLSystem(
            model="openai/catsco/deepseek-flash",
            max_tokens=1400,
            provider_mode="litellm_chat",
        )
        # If upstream registry/cli is available, also verify CLI default parameter resolution does not force atomic on passthrough!
        upstream_root = EXP_DIR.parents[1] / "runs" / "cl-bench-disc" / "upstream"
        if (upstream_root / "src").is_dir():
            import importlib

            reg_mod = importlib.import_module("src.registry")
            cli_mod = importlib.import_module("src.cli")
            resolved_cli_params = cli_mod.resolve_parameters(
                reg_mod.get_class_params(disc_sys_mod.SmashCLDiscSystem),
                {},
                {"model": "openai/catsco/deepseek-flash", "reflect": "false"},
                "system",
            )
            resolved_cli_params["max_tokens"] = 1400
            smash_sys = disc_sys_mod.SmashCLDiscSystem(**resolved_cli_params)
        else:
            smash_sys = disc_sys_mod.SmashCLDiscSystem(
                model="openai/catsco/deepseek-flash",
                max_tokens=1400,
                reflect=False,
            )

        try:
            self.assertEqual(smash_sys.reserve_tokens, 2000)
            icl_digests: list[str] = []
            smash_digests: list[str] = []

            # Unsupervised multi-turn stream with large tabular observations (~250 tokens per feedback)
            unsupervised_eps = [
                (
                    "u-0",
                    0,
                    [
                        ("Analyze dataset 0 " + ("hdr0 " * 30), StepAct(tool="sql", arg="q0_a"), "table_a: " + ("row0a " * 220), False),
                        ("Continue dataset 0", StepAct(tool="sql", arg="q0_b"), "table_b: " + ("row0b " * 220), False),
                        ("Submit dataset 0", StepAct(tool="submit", arg="done0"), "Report recorded for dataset 0.", True),
                    ],
                ),
                (
                    "u-1",
                    1,
                    [
                        ("Analyze dataset 1 " + ("hdr1 " * 30), StepAct(tool="sql", arg="q1_a"), "table_a: " + ("row1a " * 220), False),
                        ("Continue dataset 1", StepAct(tool="sql", arg="q1_b"), "table_b: " + ("row1b " * 220), False),
                        ("Submit dataset 1", StepAct(tool="submit", arg="done1"), "Report recorded for dataset 1.", True),
                    ],
                ),
            ]

            for inst_id, inst_idx, steps in unsupervised_eps:
                for step_i, (p_txt, act_obj, fb_txt, done_flag) in enumerate(steps):
                    q = interface_mod.Query(
                        prompt=p_txt,
                        response_schema=StepAct,
                        instance_id=inst_id,
                        instance_index=inst_idx,
                    )
                    obs = interface_mod.Observation(
                        content=fb_txt,
                        instance_complete=done_flag,
                        metadata={"instance_complete": done_flag},
                    )
                    def make_hook(sink: list[str], act: StepAct, m_name: str):
                        def _hook(*, model, messages, response_schema, **_kw):
                            raw = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                            sink.append(hashlib.sha256(raw).hexdigest())
                            real_toks = sum(6 + len(str(m.get("content", ""))) // 4 for m in messages)
                            return act, usage_mod.UsageEvent(call_type="chat", model=m_name, input_tokens=real_toks, output_tokens=12)

                        return _hook

                    with mock.patch.object(
                        icl_mod,
                        "completion_with_structured_output",
                        side_effect=make_hook(icl_digests, act_obj, icl_sys.model),
                    ):
                        icl_sys.respond(q)
                    icl_sys.observe(obs, next_query=None)

                    with mock.patch.object(
                        disc_sys_mod,
                        "completion_with_structured_output",
                        side_effect=make_hook(smash_digests, act_obj, smash_sys.model),
                    ):
                        smash_sys.respond(q)
                    smash_sys.observe(obs, next_query=None)

            self.assertEqual(smash_sys._current_route, "raw_m0_passthrough")
            self.assertEqual(len(icl_digests), 6)
            self.assertEqual(smash_digests, icl_digests)
            self.assertTrue(icl_sys.has_truncated_flag)
            self.assertTrue(smash_sys.has_truncated_flag)

            # Now widen max_tokens to 8192 and deliver evaluative supervision -> must switch cleanly to bounded_discriminative
            # with 2000-token reserve and atomic interaction-group truncation!
            smash_sys.max_tokens = 8192
            fake_ev = usage_mod.UsageEvent(call_type="chat", model=smash_sys.model, input_tokens=200, output_tokens=10)
            captured_disc_msgs: list[list[dict]] = []

            def capture_disc(*, model, messages, response_schema, **_kw):
                captured_disc_msgs.append([dict(m) for m in messages])
                return StepAct(tool="submit", arg="ok"), fake_ev

            with mock.patch.object(disc_sys_mod, "completion_with_structured_output", side_effect=capture_disc):
                q_sup = interface_mod.Query(prompt="Evaluated instance 2", response_schema=StepAct, instance_id="u-2", instance_index=2)
                smash_sys.respond(q_sup)
                smash_sys.observe(
                    interface_mod.Observation(content="Correct! Composite score: 0.90", instance_complete=True, metadata={"success": True, "reward": 0.9}),
                    next_query=None,
                )
                self.assertEqual(smash_sys._supervised_episodes, 1)
                self.assertEqual(smash_sys._current_route, "bounded_discriminative")
                self.assertEqual(smash_sys.messages, [])

                q_next = interface_mod.Query(prompt="Evaluated instance 3", response_schema=StepAct, instance_id="u-3", instance_index=3)
                smash_sys.respond(q_next)

            self.assertEqual(captured_disc_msgs[-1][0]["role"], "system")
            self.assertIn("[DISCRIMINATIVE FRONTIER D]", captured_disc_msgs[-1][0]["content"])
            self.assertIn("[VERBATIM M0 EVIDENCE", captured_disc_msgs[-1][1]["content"])
        finally:
            smash_sys.store.close()

    def test_select_m0_evidence_never_evicts_post_changepoint_succeeded_for_failed_or_pre_changepoint_fts(self):
        with tempfile.TemporaryDirectory() as td:
            store = disc.EpisodeStoreDisc(Path(td) / "m0_rank.db")
            try:
                # Fallback check: when ONLY a failed episode exists, it is still selected as fallback evidence.
                ep1 = store.open_episode("ep-1", 0)
                store.append_turn(ep1, 0, "query", "Find rare_keyword_zeta metric")
                store.append_turn(ep1, 0, "action", "SELECT col_a FROM tbl_v1")
                store.append_turn(ep1, 0, "feedback", "Schema v1: tbl_v1(col_a) " + ("pad1 " * 600))
                store.record_exec_edge(ep1, 0, "Schema v1", False)
                store.append_turn(ep1, 1, "feedback", "Incorrect.", {"instance_complete": True, "success": False})
                store.record_exec_edge(ep1, 1, "Incorrect.", True)
                store.close_episode(ep1, {"success": False, "reward": 0.0})

                blk_fb, meta_fb = store.select_m0_evidence("Find rare_keyword_zeta", max_chars=32000, changepoint_ep=0)
                self.assertEqual(meta_fb["selected_episodes"], [ep1])
                self.assertIn("Schema v1", blk_fb)

                # Add 6 pre-changepoint succeeded episodes (ep2..ep7) plus a pre-changepoint failed episode (ep8) rich in rare_keyword_zeta
                for idx in range(2, 8):
                    ep = store.open_episode(f"ep-{idx}", idx - 1)
                    store.append_turn(ep, 0, "query", f"Routine question {idx}")
                    store.append_turn(ep, 0, "action", f"SELECT val FROM tbl_v1 WHERE id={idx}")
                    store.append_turn(ep, 0, "feedback", f"Result {idx}: " + ("ok_row " * 700))
                    store.record_exec_edge(ep, 0, "Result", False)
                    store.append_turn(ep, 1, "feedback", "Correct!", {"instance_complete": True, "success": True})
                    store.record_exec_edge(ep, 1, "Correct!", True)
                    store.close_episode(ep, {"success": True, "reward": 1.0})

                ep8_fail = store.open_episode("ep-8", 7)
                store.append_turn(ep8_fail, 0, "query", "Compute rare_keyword_zeta ratio")
                for t in range(6):
                    store.append_turn(ep8_fail, t, "action", f"SELECT rare_keyword_zeta FROM bad_tbl_{t}")
                    store.append_turn(ep8_fail, t, "feedback", "rare_keyword_zeta probe " + ("fail_pad " * 400))
                    store.record_exec_edge(ep8_fail, t, "probe", False)
                store.append_turn(ep8_fail, 6, "feedback", "Incorrect.", {"instance_complete": True, "success": False})
                store.record_exec_edge(ep8_fail, 6, "Incorrect.", True)
                store.close_episode(ep8_fail, {"success": False, "reward": 0.0})

                # Changepoint at ep9! ep9 is post-changepoint SUCCEEDED (establishing v2 schema, ~14 kB),
                # while ep10 is post-changepoint FAILED (~19 kB, stuffed with rare_keyword_zeta).
                ep9_post_ok = store.open_episode("ep-9", 8)
                store.append_turn(ep9_post_ok, 0, "query", "Post-drift baseline")
                for t in range(5):
                    store.append_turn(ep9_post_ok, t, "action", f"SELECT v2_col_{t} FROM catalog_v2")
                    store.append_turn(ep9_post_ok, t, "feedback", f"v2_schema_ok_{t} " + ("clean_v2 " * 360))
                    store.record_exec_edge(ep9_post_ok, t, "clean_v2", False)
                store.append_turn(ep9_post_ok, 5, "feedback", "Correct!", {"instance_complete": True, "success": True})
                store.record_exec_edge(ep9_post_ok, 5, "Correct!", True)
                store.close_episode(ep9_post_ok, {"success": True, "reward": 0.8})

                ep10_post_fail = store.open_episode("ep-10", 9)
                store.append_turn(ep10_post_fail, 0, "query", "Post-drift rare_keyword_zeta failure")
                for t in range(7):
                    store.append_turn(ep10_post_fail, t, "action", f"SELECT rare_keyword_zeta FROM stale_{t}")
                    store.append_turn(ep10_post_fail, t, "feedback", "rare_keyword_zeta stale " + ("err_v2 " * 380))
                    store.record_exec_edge(ep10_post_fail, t, "stale", False)
                store.append_turn(ep10_post_fail, 7, "feedback", "Incorrect.", {"instance_complete": True, "success": False})
                store.record_exec_edge(ep10_post_fail, 7, "Incorrect.", True)
                store.close_episode(ep10_post_fail, {"success": False, "reward": 0.0})

                # Query mentions rare_keyword_zeta at episode 11 after changepoint_ep=9 within 32 kB budget:
                # ep9_post_ok (post-changepoint SUCCEEDED!) MUST be retained and MUST NOT be evicted by ep10_post_fail + ep8_fail!
                blk_post, meta_post = store.select_m0_evidence(
                    "Compute rare_keyword_zeta aggregate",
                    max_chars=32000,
                    changepoint_ep=ep9_post_ok,
                )
                self.assertIn(ep9_post_ok, meta_post["selected_episodes"])
                self.assertIn("v2_schema_ok_0", blk_post)
                self.assertNotIn(ep8_fail, meta_post["selected_episodes"])

                # Post-changepoint cold-start check: if a FURTHER changepoint occurs at ep11 and ep11 FAILS
                # (so zero post-ep11 succeeded episodes exist yet), ep11's authentic post-drift observations
                # MUST be anchored ahead of 32+ kB of pre-ep11 succeeded episodes!
                ep11_cold_fail = store.open_episode("ep-11", 10)
                store.append_turn(ep11_cold_fail, 0, "query", "Inspect v3 post-drift environment")
                for t in range(4):
                    store.append_turn(ep11_cold_fail, t, "action", f"SELECT meta_{t} FROM env_v3")
                    store.append_turn(ep11_cold_fail, t, "feedback", f"v3_live_metadata_observed_{t} " + ("v3_obs " * 320))
                    store.record_exec_edge(ep11_cold_fail, t, "v3_obs", False)
                store.append_turn(ep11_cold_fail, 4, "feedback", "Incorrect.", {"instance_complete": True, "success": False})
                store.record_exec_edge(ep11_cold_fail, 4, "Incorrect.", True)
                store.close_episode(ep11_cold_fail, {"success": False, "reward": 0.0})

                blk_cold, meta_cold = store.select_m0_evidence(
                    "Routine question on v3",
                    max_chars=24000,
                    changepoint_ep=ep11_cold_fail,
                )
                self.assertIn(ep11_cold_fail, meta_cold["selected_episodes"])
                self.assertIn("v3_live_metadata_observed_0", blk_cold)
            finally:
                store.close()

    def test_v6_opt_eval_builder_preserves_frozen_reports_and_computes_v5_deltas(self):
        import run_v6_opt_eval as v6_eval

        fake_per_item = {
            "splits": {
                "cohort_studies": {
                    "reference_total": 3.24404,
                    "g54_stateless_baseline_total": -0.097713,
                    "items": [
                        {
                            "id": "i0",
                            "instance_index": 0,
                            "grades": {
                                "stateless": {"reward": 0.01, "smash_baseline": 0.005},
                                "icl": {"reward": 0.03},
                                "smash_cl": {"reward": 0.01},
                            },
                        },
                        {
                            "id": "i1",
                            "instance_index": 1,
                            "grades": {
                                "stateless": {"reward": 0.01, "smash_baseline": 0.015},
                                "icl": {"reward": 0.04},
                                "smash_cl": {"reward": 0.02},
                            },
                        },
                    ],
                }
            }
        }
        hg_stub = {
            "nodes": 0,
            "draft_active": 0,
            "superseded": 0,
            "demoted_low_yield": 0,
            "falsified": 0,
            "edges": 0,
            "corrects": 0,
            "requires": 0,
            "supplements": 0,
            "episodes_reflected": 0,
        }
        fake_v5_outcomes = {
            "cohort_studies": {
                "by_id": {"i0": -0.01, "i1": 0.02},
                "by_idx": {0: -0.01, 1: 0.02},
                "hypergraph_stats": hg_stub,
                "step0_mean_chars": 1000.0,
                "step0_d_mean_chars": 0.0,
                "step0_m0_mean_chars": 1000.0,
                "steps_zero_submissions": 0,
            }
        }
        fake_v6_outcomes = {
            "cohort_studies": {
                "by_id": {"i0": 0.04, "i1": 0.05},
                "by_idx": {0: 0.04, 1: 0.05},
                "hypergraph_stats": hg_stub,
                "step0_mean_chars": 1200.0,
                "step0_d_mean_chars": 0.0,
                "step0_m0_mean_chars": 1200.0,
                "steps_zero_submissions": 0,
            }
        }
        fake_v5_summary = {
            "macro_3env_summary": {
                "smash_cl_disc_normalized_reward_mean": 0.032232,
                "smash_cl_disc_normalized_gain_mean": -0.0031,
            },
            "per_task": {
                "cohort_studies": {
                    "smash_cl_disc": {
                        "mean_per_instance_reward": 0.005,
                        "total_reward": 0.01,
                        "normalized_reward": 0.032232,
                        "normalized_gain": -0.0031,
                        "positive_reward_instances": 1,
                        "positive_reward_rate_pct": 50.0,
                    }
                }
            },
        }
        rep = v6_eval.build_v6_opt_report(
            per_item=fake_per_item,
            v6_by_task=fake_v6_outcomes,
            frozen_v5_summary=fake_v5_summary,
            tasks=["cohort_studies"],
            ledger_summary={"total_cost_usd": 0.25, "calls": 16, "errors": 0},
            v5_by_task=fake_v5_outcomes,
        )
        self.assertEqual(rep["schema_version"], "smash.cl_discriminative_v6_opt_3env.v1")
        self.assertGreater(rep["macro_3env_summary"]["delta_normalized_reward_vs_v5_frozen"], 0.0)
        self.assertEqual(rep["per_task"]["cohort_studies"]["paired_vs_v5_frozen"]["wins"], 2)
        self.assertEqual(rep["pooled_normalized_r_max_paired"]["smash_cl_disc_vs_v5_frozen"]["wins"], 2)

        v6_path = EXP_DIR / "reports" / "cl_discriminative_v6_opt_summary.json"
        if v6_path.exists():
            raw_v6 = v6_path.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", raw_v6)
            self.assertNotIn("Bearer ", raw_v6)
            d_v6 = json.loads(raw_v6)
            self.assertEqual(d_v6["schema_version"], "smash.cl_discriminative_v6_opt_3env.v1")
            self.assertEqual(d_v6["n_instances_total"], 72)
            self.assertTrue(d_v6["preserves_confirmatory_cl_bench_reports"])
            for pair_stats in d_v6["pooled_normalized_r_max_paired"].values():
                self.assertEqual(
                    pair_stats["wins"] + pair_stats["losses"] + pair_stats["ties"],
                    d_v6["n_instances_total"],
                )


if __name__ == "__main__":
    unittest.main()
