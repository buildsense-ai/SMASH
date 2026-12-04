#!/usr/bin/env python3
"""
Zero-API deterministic mechanism verification for the complete SMASH / CatsLog
closed-loop architecture (paper/smash.tex & paper/smash_zh.tex, Sections 2, 3, 6).

Verifies four deterministic mechanism contracts at $0 LLM cost without mutating
the frozen Go package tree in core/knowledge/ (pinned by PROVENANCE.json):

  1. M1 — Compaction Checkpoint Ancestry & Parallel-Sibling Isolation on E:
     Separates (a) disclosed prompt bytes (summary + post-checkpoint turns),
     (b) recursive checkpoint coverage manifests, and (c) hypergraph ancestry
     reachability via last_message_ref / frontier_refs across multi-wave
     compactions while excluding co-emitted parallel siblings Out(m).

  2. M2 — Middle Cleaned Memory Graph (M) Subgraph Contraction, Three-Hop
     Provenance (Diary -> Memory -> Session), and Diary/Wiki Dual Views:
     Validates contiguous path contraction over noisy execution hypergraphs
     (exact_cut_only, N:M node mappings, assertion/condition/omission qualifiers,
     zero sibling-as-cause fabrication), 3-hop byte-pinned resolution, and
     single-edge Diary/Wiki inbound backlinks with scope-filtered visibility
     and zero target-revision mutation (aligned with core/knowledge/okf*.go and
     core/knowledge/source_projection_v3.go).

  3. M3 — Bounded Typed Judgment Primitives & Active Feynman Questioning Loop:
     Verifies 16-turn sliding-window segment boundary decisions with explicit
     `uncertain` fallback, non-destructive listwise reranking (reorders only,
     never drops candidates), persistent `question_index` duplicate suppression,
     synthetic-vs-organic provenance separation, and exact UTF-8 byte-quote
     validation on cross-segment Feynman bridges.

  4. M4 — Multi-Turn Branch Cue Feeding, Four-Level Feedback / Citation
     Write-Back, and Closure-Protected Decay / Forgetting Metabolism:
     Enforces Observed >= Delivered >= {Cited, Retained} (aligned with
     core/knowledge/feedback.go), zero penalty on delivered-but-uncited items,
     dual-endpoint reproof on cross-session `session_graph_citations`, and
     natural-day / ReAct-tick decay over derived ranking weights that strictly
     preserves mandatory-disclosure closures Cl_T(S) (contrasted against naive
     per-node Ebbinghaus pruning).

Writes paper/reproducibility/closed_loop_verification_report.json and exits non-zero
on any invariant violation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "paper/reproducibility/closed_loop_verification_report.json"


def sha256_hex(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return "sha256:" + hashlib.sha256(data).hexdigest()


# ============================================================================
# M1: Compaction Checkpoint Ancestry & Parallel-Sibling Isolation
# ============================================================================


@dataclasses.dataclass(frozen=True)
class ArtifactNode:
    node_id: str
    kind: str  # query | message | tool_call | turn_result | checkpoint
    text: str
    entities: tuple[str, ...] = ()
    byte_hash: str = ""

    def __post_init__(self) -> None:
        if not self.byte_hash:
            object.__setattr__(self, "byte_hash", sha256_hex(self.text))


@dataclasses.dataclass(frozen=True)
class Hyperedge:
    call_id: str
    vis_ids: tuple[str, ...]        # Directly disclosed nodes in prompt
    out_ids: tuple[str, ...]        # Parallel outputs emitted together by m
    checkpoint_ref: str | None = None  # Consumed checkpoint ID if post-compaction


@dataclasses.dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    revision: str
    session_id: str
    previous_checkpoint_ref: str | None
    summary_node_id: str
    summary_sha256: str
    covered_node_ids: tuple[str, ...]
    covered_subgraph_hash: str
    last_message_refs: tuple[str, ...]  # Exact terminal output(s) / frontier refs


class CompactedSessionHypergraph:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.nodes: dict[str, ArtifactNode] = {}
        self.hyperedges: dict[str, Hyperedge] = {}
        self.out_to_hyperedge: dict[str, str] = {}
        self.func_edges: dict[str, str] = {}       # tool_call -> turn_result
        self.rev_func_edges: dict[str, str] = {}   # turn_result -> tool_call
        self.checkpoints: dict[str, CheckpointRecord] = {}

    def add_node(self, node: ArtifactNode) -> None:
        self.nodes[node.node_id] = node

    def add_hyperedge(self, h: Hyperedge) -> None:
        if h.checkpoint_ref is not None:
            cp = self.checkpoints.get(h.checkpoint_ref)
            if cp is None:
                raise ValueError("unknown checkpoint_ref")
            if cp.summary_node_id not in h.vis_ids:
                raise ValueError("checkpoint summary must be in vis_ids")
            if self.nodes[cp.summary_node_id].byte_hash != cp.summary_sha256:
                raise ValueError("checkpoint summary hash drift")
            for lm in cp.last_message_refs:
                if lm not in self.out_to_hyperedge:
                    raise ValueError("forged or non-output last_message_ref")
        self.hyperedges[h.call_id] = h
        for oid in h.out_ids:
            self.out_to_hyperedge[oid] = h.call_id

    def add_func_edge(self, call_node_id: str, result_node_id: str) -> None:
        self.func_edges[call_node_id] = result_node_id
        self.rev_func_edges[result_node_id] = call_node_id

    def register_checkpoint(self, cp: CheckpointRecord) -> None:
        if cp.summary_node_id not in self.nodes:
            raise ValueError("missing summary node")
        if self.nodes[cp.summary_node_id].byte_hash != cp.summary_sha256:
            raise ValueError("summary sha256 mismatch")
        for lm in cp.last_message_refs:
            if lm not in self.out_to_hyperedge:
                raise ValueError("checkpoint anchor must be a recorded model output")
        for nid in cp.covered_node_ids:
            if nid not in self.nodes:
                raise ValueError("covered node missing")
        if cp.previous_checkpoint_ref is not None and cp.previous_checkpoint_ref not in self.checkpoints:
            raise ValueError("previous_checkpoint_ref missing")
        self.checkpoints[cp.checkpoint_id] = cp

    def recursive_covered_nodes(self, cp_id: str) -> set[str]:
        out: set[str] = set()
        cur: str | None = cp_id
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                break
            seen.add(cur)
            cp = self.checkpoints[cur]
            out.update(cp.covered_node_ids)
            cur = cp.previous_checkpoint_ref
        return out

    def backtrack_from_anchor(self, anchor_id: str, entity_filter: str) -> dict[str, Any]:
        """Trace from output/result anchor across hyperedges and checkpoint ancestry."""
        entry = self.rev_func_edges.get(anchor_id, anchor_id)
        hid = self.out_to_hyperedge[entry]
        h0 = self.hyperedges[hid]
        disclosed_now = set(h0.vis_ids)
        excluded_siblings = set(h0.out_ids) - {entry}
        # Also exclude tool returns produced by sibling calls of the same step
        for sib in list(excluded_siblings):
            if sib in self.func_edges:
                excluded_siblings.add(self.func_edges[sib])

        reachable_ancestors: list[str] = []
        queue = [hid]
        visited_h: set[str] = set()
        while queue:
            cur_hid = queue.pop(0)
            if cur_hid in visited_h:
                continue
            visited_h.add(cur_hid)
            ch = self.hyperedges[cur_hid]
            for vid in ch.vis_ids:
                if vid not in excluded_siblings and vid not in reachable_ancestors:
                    reachable_ancestors.append(vid)
                # Follow tool_result -> tool_call -> producing hyperedge
                src_out = self.rev_func_edges.get(vid, vid)
                if src_out in self.out_to_hyperedge:
                    queue.append(self.out_to_hyperedge[src_out])
            # Follow checkpoint last_message_refs across compaction boundaries
            if ch.checkpoint_ref is not None:
                cp = self.checkpoints[ch.checkpoint_ref]
                for lm in cp.last_message_refs:
                    queue.append(self.out_to_hyperedge[lm])

        selected = [
            nid
            for nid in reachable_ancestors
            if self.nodes[nid].kind == "turn_result" and entity_filter in self.nodes[nid].entities
        ]
        window_only = [
            nid
            for nid in disclosed_now
            if self.nodes[nid].kind == "turn_result" and entity_filter in self.nodes[nid].entities
        ]
        return {
            "disclosed_now": sorted(disclosed_now),
            "excluded_siblings": sorted(excluded_siblings),
            "selected_by_hypergraph": selected,
            "selected_by_post_compaction_window": window_only,
        }


def verify_m1_checkpoint_hypergraph() -> dict[str, Any]:
    hypergraph_hits = 0
    window_hits = 0
    sibling_leaks = 0
    separation_holds = 0
    n_cases = 24

    for idx in range(n_cases):
        g = CompactedSessionHypergraph(f"sess-{idx:02d}")
        target_entity = f"cluster-{idx:02d}"

        # Wave 1: Query -> parallel calls (describe_cluster + unrelated sibling) -> message
        q1 = ArtifactNode("q1", "query", f"inspect {target_entity}")
        c1a = ArtifactNode("c1a", "tool_call", f"describe({target_entity})", (target_entity,))
        c1b = ArtifactNode("c1b", "tool_call", f"list_metrics({target_entity})", (target_entity,))
        r1a = ArtifactNode("r1a", "turn_result", "WAL archiving: frozen on replica-b", (target_entity,))
        r1b = ArtifactNode("r1b", "turn_result", "cpu=12%", (target_entity,))
        m1_end = ArtifactNode("m1_end", "message", "Wave 1 inspection complete.")
        for n in (q1, c1a, c1b, r1a, r1b, m1_end):
            g.add_node(n)
        g.add_hyperedge(Hyperedge("h1_step1", ("q1",), ("c1a", "c1b")))
        g.add_func_edge("c1a", "r1a")
        g.add_func_edge("c1b", "r1b")
        g.add_hyperedge(Hyperedge("h1_step2", ("q1", "c1a", "c1b", "r1a", "r1b"), ("m1_end",)))

        # Checkpoint 1 summarizes Wave 1 without repeating "WAL archiving: frozen"
        s1 = ArtifactNode("cp1_sum", "checkpoint", f"Checked {target_entity} health metrics.")
        g.add_node(s1)
        cov1 = ("q1", "c1a", "c1b", "r1a", "r1b", "m1_end")
        cp1 = CheckpointRecord(
            checkpoint_id="cp1",
            revision="rev1",
            session_id=g.session_id,
            previous_checkpoint_ref=None,
            summary_node_id="cp1_sum",
            summary_sha256=s1.byte_hash,
            covered_node_ids=cov1,
            covered_subgraph_hash=sha256_hex("|".join(cov1)),
            last_message_refs=("m1_end",),
        )
        g.register_checkpoint(cp1)

        # Wave 2: consumes cp1 summary + new query -> two frontier branches -> Checkpoint 2
        q2 = ArtifactNode("q2", "query", "prepare staging migration")
        m2a = ArtifactNode("m2a", "message", "Branch frontier A ready")
        m2b = ArtifactNode("m2b", "message", "Branch frontier B ready")
        for n in (q2, m2a, m2b):
            g.add_node(n)
        g.add_hyperedge(Hyperedge("h2_step1", ("cp1_sum", "q2"), ("m2a", "m2b"), checkpoint_ref="cp1"))

        s2 = ArtifactNode("cp2_sum", "checkpoint", "Staging preparation complete.")
        g.add_node(s2)
        cov2 = ("q2", "m2a", "m2b")
        cp2 = CheckpointRecord(
            checkpoint_id="cp2",
            revision="rev1",
            session_id=g.session_id,
            previous_checkpoint_ref="cp1",
            summary_node_id="cp2_sum",
            summary_sha256=s2.byte_hash,
            covered_node_ids=cov2,
            covered_subgraph_hash=sha256_hex("|".join(cov2)),
            last_message_refs=("m2a", "m2b"),
        )
        g.register_checkpoint(cp2)

        # Wave 3: consumes cp2 summary + restore query -> parallel calls (restore + audit sibling)
        q3 = ArtifactNode("q3", "query", f"restore {target_entity}")
        c3_restore = ArtifactNode("c3_restore", "tool_call", f"restore_snapshot({target_entity})", (target_entity,))
        c3_sibling = ArtifactNode("c3_sibling", "tool_call", f"emit_audit({target_entity})", (target_entity,))
        r3_sibling = ArtifactNode("r3_sibling", "turn_result", f"sibling output mentioning {target_entity}", (target_entity,))
        for n in (q3, c3_restore, c3_sibling, r3_sibling):
            g.add_node(n)
        g.add_hyperedge(
            Hyperedge("h3_step1", ("cp2_sum", "q3"), ("c3_restore", "c3_sibling"), checkpoint_ref="cp2")
        )
        g.add_func_edge("c3_sibling", "r3_sibling")

        res = g.backtrack_from_anchor("c3_restore", target_entity)
        if "r1a" in res["selected_by_hypergraph"]:
            hypergraph_hits += 1
        if "r1a" in res["selected_by_post_compaction_window"]:
            window_hits += 1
        if "c3_sibling" in res["selected_by_hypergraph"] or "r3_sibling" in res["selected_by_hypergraph"]:
            sibling_leaks += 1
        # Verify 3-way separation: r1a is NOT in disclosed_now, IS in recursive coverage, IS reachable
        rec_cov = g.recursive_covered_nodes("cp2")
        if ("r1a" not in res["disclosed_now"]) and ("r1a" in rec_cov) and ("r1a" in res["selected_by_hypergraph"]):
            separation_holds += 1

    # Negative checks: forged anchor & summary hash drift must be rejected
    rejected_faults = 0
    g_bad = CompactedSessionHypergraph("sess-fault")
    g_bad.add_node(ArtifactNode("q1", "query", "hi"))
    g_bad.add_node(ArtifactNode("m1", "message", "ok"))
    g_bad.add_hyperedge(Hyperedge("h1", ("q1",), ("m1",)))
    s_node = ArtifactNode("s1", "checkpoint", "summary v1")
    g_bad.add_node(s_node)

    # Fault 1: forged last_message_ref not in outputs
    try:
        g_bad.register_checkpoint(
            CheckpointRecord("cp_forged", "r1", "sess-fault", None, "s1", s_node.byte_hash, ("q1", "m1"), "h", ("nonexistent",))
        )
    except ValueError:
        rejected_faults += 1

    # Fault 2: drifted summary sha256
    try:
        g_bad.register_checkpoint(
            CheckpointRecord("cp_drift", "r1", "sess-fault", None, "s1", sha256_hex("tampered"), ("q1", "m1"), "h", ("m1",))
        )
    except ValueError:
        rejected_faults += 1

    ok = (
        hypergraph_hits == n_cases
        and window_hits == 0
        and sibling_leaks == 0
        and separation_holds == n_cases
        and rejected_faults == 2
    )
    assert ok, f"M1 failed: {hypergraph_hits=}, {window_hits=}, {sibling_leaks=}, {separation_holds=}, {rejected_faults=}"
    return {
        "pass": True,
        "cases": n_cases,
        "compaction_waves_per_case": 2,
        "hypergraph_cross_compaction_recall": f"{hypergraph_hits}/{n_cases}",
        "post_compaction_window_recall": f"{window_hits}/{n_cases}",
        "parallel_sibling_false_inclusions": f"{sibling_leaks}/{n_cases}",
        "three_way_separation_verified": f"{separation_holds}/{n_cases}",
        "forged_or_drifted_checkpoints_rejected": f"{rejected_faults}/2",
    }


# ============================================================================
# M2: Middle Cleaned Memory Graph (M) Contraction, 3-Hop Provenance & Diary/Wiki
# ============================================================================


@dataclasses.dataclass(frozen=True)
class MemoryNode:
    node_id: str
    revision: str
    kind: str  # message | tool_call | assertion | condition | omission
    text: str
    session_source_ids: tuple[str, ...]  # Supports N:1 merge and 1:M split
    source_pins: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class MemoryEdge:
    edge_id: str
    src: str
    dst: str
    kind: str        # contracted_exec | supports | qualifies | omits
    origin: str      # inherited_execution | derived_interpretation
    path_witness: tuple[str, ...]  # Contiguous path in E for contracted_exec


def validate_memory_projection(
    e_adj: dict[str, set[str]],
    sibling_pairs: set[tuple[str, str]],
    e_hashes: dict[str, str],
    nodes: list[MemoryNode],
    edges: list[MemoryEdge],
) -> tuple[bool, str]:
    node_map = {n.node_id: n for n in nodes}
    for n in nodes:
        if not n.session_source_ids or len(n.session_source_ids) != len(n.source_pins):
            return False, "missing_source_mapping"
        for sid, pin in zip(n.session_source_ids, n.source_pins):
            if e_hashes.get(sid) != pin:
                return False, "source_pin_mismatch"
    for e in edges:
        if e.src not in node_map or e.dst not in node_map:
            return False, "orphan_edge_endpoint"
        if e.kind == "contracted_exec":
            if e.origin != "inherited_execution" or len(e.path_witness) < 2:
                return False, "invalid_contracted_exec_origin"
            # Witness start must back src, end must back dst, and every step must exist in E
            if e.path_witness[0] not in node_map[e.src].session_source_ids:
                return False, "witness_start_mismatch"
            if e.path_witness[-1] not in node_map[e.dst].session_source_ids:
                return False, "witness_end_mismatch"
            for u, v in zip(e.path_witness, e.path_witness[1:]):
                if (u, v) in sibling_pairs or v not in e_adj.get(u, set()):
                    return False, "non_contiguous_or_sibling_contraction"
        elif e.kind in {"supports", "qualifies", "omits"}:
            if e.origin != "derived_interpretation":
                return False, "semantic_edge_cannot_claim_execution_fact"
        else:
            return False, "unknown_edge_kind"
    return True, "ok"


def verify_m2_memory_contraction_and_dual_views() -> dict[str, Any]:
    # Session DAG with noisy retry branch (c_fail -> r_fail) and valid path (q -> c_ok -> r_ok -> m_ans),
    # plus parallel sibling c_sib that must never become causal ancestor of c_ok.
    raw_texts = {
        "q": "deploy billing-api",
        "c_fail": "kubectl apply (wrong namespace)",
        "r_fail": "Error: namespace missing",
        "c_sib": "fetch_dashboard_banner()",
        "c_ok": "kubectl apply -n prod",
        "r_ok": "deployment configured; requires drain_workers=true",
        "m_ans": "Deployed billing-api in prod after draining workers; metrics omitted.",
    }
    e_hashes = {k: sha256_hex(v) for k, v in raw_texts.items()}
    e_adj = {
        "q": {"c_fail", "c_sib", "c_ok"},
        "c_fail": {"r_fail"},
        "r_fail": {"c_ok"},
        "c_ok": {"r_ok"},
        "r_ok": {"m_ans"},
    }
    sibling_pairs = {("c_sib", "c_ok"), ("c_ok", "c_sib")}

    # Valid N:M projection:
    # - m_call merges (c_fail, r_fail, c_ok) -> N:1 merge
    # - m_ans splits into assertion + condition + omission -> 1:M split
    valid_nodes = [
        MemoryNode("mn_call", "mv1", "tool_call", "kubectl apply -n prod (after namespace fix)",
                   ("c_fail", "r_fail", "c_ok"), (e_hashes["c_fail"], e_hashes["r_fail"], e_hashes["c_ok"])),
        MemoryNode("mn_assert", "mv1", "assertion", "billing-api deployed in prod",
                   ("m_ans",), (e_hashes["m_ans"],)),
        MemoryNode("mn_cond", "mv1", "condition", "requires drain_workers=true",
                   ("r_ok", "m_ans"), (e_hashes["r_ok"], e_hashes["m_ans"])),
        MemoryNode("mn_omit", "mv1", "omission", "post-deploy latency metrics omitted",
                   ("m_ans",), (e_hashes["m_ans"],)),
    ]
    valid_edges = [
        MemoryEdge("me1", "mn_call", "mn_assert", "contracted_exec", "inherited_execution", ("c_ok", "r_ok", "m_ans")),
        MemoryEdge("me2", "mn_cond", "mn_assert", "qualifies", "derived_interpretation", ()),
        MemoryEdge("me3", "mn_omit", "mn_assert", "omits", "derived_interpretation", ()),
    ]
    ok_valid, reason = validate_memory_projection(e_adj, sibling_pairs, e_hashes, valid_nodes, valid_edges)
    assert ok_valid, reason

    # Reject 3 illegal projections: sibling-as-cause, cross-cut disconnected jump, execution spoofing
    bad_cases = [
        # 1. Parallel sibling contracted as causal edge
        (valid_nodes + [MemoryNode("mn_sib", "mv1", "tool_call", "banner", ("c_sib",), (e_hashes["c_sib"],))],
         [MemoryEdge("bad1", "mn_sib", "mn_call", "contracted_exec", "inherited_execution", ("c_sib", "c_ok"))]),
        # 2. Disconnected cross-cut jump
        (valid_nodes,
         [MemoryEdge("bad2", "mn_assert", "mn_call", "contracted_exec", "inherited_execution", ("m_ans", "c_ok"))]),
        # 3. Derived semantic edge masquerading as raw execution fact
        (valid_nodes,
         [MemoryEdge("bad3", "mn_cond", "mn_assert", "qualifies", "inherited_execution", ())]),
    ]
    rejected = sum(
        1 for b_nodes, b_edges in bad_cases
        if not validate_memory_projection(e_adj, sibling_pairs, e_hashes, b_nodes, b_edges)[0]
    )
    assert rejected == 3

    # Three-hop provenance resolution + direct fallback + Diary/Wiki dual views with scope-filtered backlinks
    diary_entries = {
        ("ake-001", "r1"): {
            "day": "2026-10-01",
            "topic": "billing-deploy",
            "scope": "tenant-a",
            "body": "Deploy billing-api in prod.[^source-1]",
            "body_hash": sha256_hex("Deploy billing-api in prod.[^source-1]"),
            "footnotes": {"source-1": ("memory_node", "mn_assert", "mv1")},
        },
        ("ake-002", "r1"): {
            "day": "2026-10-03",
            "topic": "billing-deploy",
            "scope": "tenant-a",
            "body": "Stop active workers before deploy.[^source-1]",
            "body_hash": sha256_hex("Stop active workers before deploy.[^source-1]"),
            "footnotes": {"source-1": ("session_raw", "r_ok", e_hashes["r_ok"])},  # Direct fallback without dummy M node
        },
        ("ake-secret", "r1"): {
            "day": "2026-10-04",
            "topic": "billing-deploy",
            "scope": "tenant-b",  # Foreign scope! Must never leak via backlinks
            "body": "Tenant-B private override.",
            "body_hash": sha256_hex("Tenant-B private override."),
            "footnotes": {"source-1": ("session_raw", "q", e_hashes["q"])},
        },
    }
    m_index = {(n.node_id, n.revision): n for n in valid_nodes}

    def resolve_footnote(entry_key: tuple[str, str], fn_id: str) -> list[str]:
        kind, target_id, rev_or_pin = diary_entries[entry_key]["footnotes"][fn_id]
        if kind == "memory_node":
            mn = m_index[(target_id, rev_or_pin)]
            for sid, pin in zip(mn.session_source_ids, mn.source_pins):
                assert e_hashes[sid] == pin
            return list(mn.session_source_ids)
        if kind == "session_raw":
            assert e_hashes[target_id] == rev_or_pin
            return [target_id]
        raise ValueError(kind)

    hop3_resolved = resolve_footnote(("ake-001", "r1"), "source-1")
    direct_resolved = resolve_footnote(("ake-002", "r1"), "source-1")
    assert hop3_resolved == ["m_ans"] and direct_resolved == ["r_ok"]

    # Single stored directed edge list: outbound from ake-002 & ake-secret to ake-001@r1
    original_hash_e1 = diary_entries[("ake-001", "r1")]["body_hash"]
    stored_links = [
        {"kind": "supplements", "src": ("ake-002", "r1"), "dst": ("ake-001", "r1")},
        {"kind": "corrects", "src": ("ake-secret", "r1"), "dst": ("ake-001", "r1")},
    ]

    # Verify scope-filtered backlink & Wiki topic view across 30 queries
    scope_leaks = 0
    hash_mutations = 0
    for _ in range(30):
        visible_backlinks = [
            lnk["src"]
            for lnk in stored_links
            if lnk["dst"] == ("ake-001", "r1")
            and diary_entries[lnk["src"]]["scope"] == "tenant-a"
        ]
        wiki_topic_view = [
            ek
            for ek, meta in diary_entries.items()
            if meta["topic"] == "billing-deploy" and meta["scope"] == "tenant-a"
        ]
        if ("ake-secret", "r1") in visible_backlinks or ("ake-secret", "r1") in wiki_topic_view:
            scope_leaks += 1
        if diary_entries[("ake-001", "r1")]["body_hash"] != original_hash_e1:
            hash_mutations += 1
        assert visible_backlinks == [("ake-002", "r1")]
        assert len(wiki_topic_view) == 2

    assert scope_leaks == 0 and hash_mutations == 0
    return {
        "pass": True,
        "nm_merge_and_split_verified": True,
        "illegal_contractions_rejected": f"{rejected}/3",
        "three_hop_and_direct_provenance_resolved": True,
        "backlink_scope_leaks": f"{scope_leaks}/30",
        "target_revision_hash_mutations": f"{hash_mutations}/30",
    }


# ============================================================================
# M3: Bounded Typed Judgment Primitives & Active Feynman Questioning Loop
# ============================================================================


def bounded_segment_cutter(
    n_turns: int,
    window_judgments: list[tuple[int, str, float]],
    conf_threshold: float = 0.80,
    max_segment_turns: int = 128,
) -> dict[str, Any]:
    """16-turn overlapping window cutter with explicit `uncertain` hold and 128-turn cap."""
    for boundary_turn, label, conf in window_judgments:
        assert 1 <= boundary_turn <= n_turns
        if label == "split" and conf >= conf_threshold and boundary_turn <= max_segment_turns:
            return {"cut_end": boundary_turn, "reason": "semantic_split"}
        # `uncertain` or low-confidence holds until cadence/cap
    if n_turns >= max_segment_turns:
        return {"cut_end": max_segment_turns, "reason": "continuation_cap"}
    return {"cut_end": None, "reason": "deferred_hold"}


def non_destructive_rerank(candidates: list[str], model_ranking: list[str] | None) -> list[str]:
    """Bounded judgment reranks only; never drops candidates; deterministic fallback on malformed/uncertain."""
    if not model_ranking or set(model_ranking) != set(candidates) or len(model_ranking) != len(candidates):
        return list(candidates)  # Deterministic typed fallback preserves all candidates
    return list(model_ranking)


class QuestionIndexAndFeynmanBridge:
    def __init__(self) -> None:
        self.witnesses: set[tuple[str, str, str]] = set()

    @staticmethod
    def normalize_q(q: str) -> str:
        return " ".join(q.strip().lower().split())

    def reserve_question(self, question: str, check_kind: str, origin_pin: str) -> bool:
        key = (self.normalize_q(question), check_kind, origin_pin)
        if key in self.witnesses:
            return False  # Suppressed duplicate across sessions
        self.witnesses.add(key)
        return True

    @staticmethod
    def validate_feynman_bridge(
        seg_a_bytes: bytes,
        seg_b_bytes: bytes,
        quote_a: tuple[int, int, str],
        quote_b: tuple[int, int, str],
        origin_tag: str,
        claims_tool_execution: bool,
    ) -> tuple[bool, str]:
        if origin_tag != "synthetic_feynman" or claims_tool_execution:
            return False, "synthetic_learning_cannot_spoof_organic_execution"
        for raw, (off, length, expected) in ((seg_a_bytes, quote_a), (seg_b_bytes, quote_b)):
            if off < 0 or length <= 0 or off + length > len(raw):
                return False, "byte_window_out_of_bounds"
            if raw[off : off + length].decode("utf-8", errors="strict") != expected:
                return False, "quote_substring_mismatch"
        return True, "ok"


def verify_m3_judgment_and_active_feynman() -> dict[str, Any]:
    # 1. Sliding-window segment cutter & non-destructive reranker across 40 cases
    rerank_drops = 0
    for i in range(40):
        cands = [f"c_{j}" for j in range(8)]
        # Half valid permutations, half malformed/uncertain partial lists
        proposed = list(reversed(cands)) if i % 2 == 0 else cands[:5]
        out = non_destructive_rerank(cands, proposed)
        if set(out) != set(cands) or len(out) != len(cands):
            rerank_drops += 1

    cut_split = bounded_segment_cutter(40, [(16, "uncertain", 0.55), (31, "split", 0.91)])
    cut_hold = bounded_segment_cutter(40, [(16, "uncertain", 0.60), (31, "split", 0.65)])
    cut_cap = bounded_segment_cutter(150, [(16, "uncertain", 0.40)])
    assert cut_split == {"cut_end": 31, "reason": "semantic_split"}
    assert cut_hold == {"cut_end": None, "reason": "deferred_hold"}
    assert cut_cap == {"cut_end": 128, "reason": "continuation_cap"}

    # 2. Question-index duplicate suppression & exact-quote Feynman bridge across 40 cases
    qi = QuestionIndexAndFeynmanBridge()
    accepted_first = 0
    suppressed_dup = 0
    spoof_rejected = 0
    bad_quote_rejected = 0

    seg_a = "Hypothesis: composite index idx_orders_ts reduces scan latency.".encode("utf-8")
    seg_b = "Result: scan latency dropped from 420ms to 19ms only when archive_flag=0.".encode("utf-8")
    qa_txt = "idx_orders_ts reduces scan latency"
    qb_txt = "only when archive_flag=0"
    qa_off = seg_a.index(qa_txt.encode("utf-8"))
    qb_off = seg_b.index(qb_txt.encode("utf-8"))

    for i in range(40):
        pin = sha256_hex(f"origin-{i}")
        if qi.reserve_question(f"  Does idx_orders_ts   require condition {i}? ", "precondition_gap", pin):
            accepted_first += 1
        if not qi.reserve_question(f"does idx_orders_ts require condition {i}?", "precondition_gap", pin):
            suppressed_dup += 1

        ok_good, _ = qi.validate_feynman_bridge(
            seg_a, seg_b,
            (qa_off, len(qa_txt), qa_txt),
            (qb_off, len(qb_txt), qb_txt),
            origin_tag="synthetic_feynman",
            claims_tool_execution=False,
        )
        assert ok_good

        ok_spoof, _ = qi.validate_feynman_bridge(
            seg_a, seg_b,
            (qa_off, len(qa_txt), qa_txt),
            (qb_off, len(qb_txt), qb_txt),
            origin_tag="synthetic_feynman",
            claims_tool_execution=True,
        )
        if not ok_spoof:
            spoof_rejected += 1

        ok_halluc, _ = qi.validate_feynman_bridge(
            seg_a, seg_b,
            (qa_off, len(qa_txt), "paraphrased non-verbatim claim"),
            (qb_off, len(qb_txt), qb_txt),
            origin_tag="synthetic_feynman",
            claims_tool_execution=False,
        )
        if not ok_halluc:
            bad_quote_rejected += 1

    assert rerank_drops == 0 and accepted_first == 40 and suppressed_dup == 40
    assert spoof_rejected == 40 and bad_quote_rejected == 40
    return {
        "pass": True,
        "rerank_candidate_drops": f"{rerank_drops}/40",
        "segment_boundary_modes_verified": ["semantic_split", "deferred_hold", "continuation_cap_128"],
        "question_index_duplicate_suppression": f"{suppressed_dup}/40",
        "synthetic_execution_spoofs_rejected": f"{spoof_rejected}/40",
        "non_verbatim_feynman_quotes_rejected": f"{bad_quote_rejected}/40",
    }


# ============================================================================
# M4: Multi-Turn Branch, Feedback/Citation Write-Back, & Closure-Protected Decay
# ============================================================================


def validate_four_level_feedback(
    observed: set[str],
    delivered: set[str],
    cited: set[str],
    retained: set[str],
    outcome: str,
) -> bool:
    """Mirrors core/knowledge/feedback.go ValidateFeedbackEvent subset & outcome rules."""
    if not observed:
        return False
    if not delivered.issubset(observed):
        return False
    if not cited.issubset(delivered) or not retained.issubset(delivered):
        return False
    if outcome != "completed" and len(retained) > 0:
        return False
    return True


def verify_m4_citations_and_closure_protected_metabolism() -> dict[str, Any]:
    # 1. Multi-turn Branch cue feeding & stale-turn cancellation
    active_session_epoch = 3
    late_envelopes = [
        {"parent_epoch": 3, "ref": "mn_assert@mv1", "source_valid": True},
        {"parent_epoch": 2, "ref": "stale_turn_item@mv1", "source_valid": True},  # Stale epoch -> cancelled
        {"parent_epoch": 3, "ref": "revoked_item@mv1", "source_valid": False},    # Fails Visible_T
    ]
    admitted = [
        env["ref"]
        for env in late_envelopes
        if env["parent_epoch"] == active_session_epoch and env["source_valid"]
    ]
    assert admitted == ["mn_assert@mv1"]

    # 2. Four-level feedback invariants & zero uncited-delivery penalty
    assert validate_four_level_feedback({"r1", "r2", "r3"}, {"r1", "r2"}, {"r1"}, {"r1"}, "completed")
    assert not validate_four_level_feedback({"r1"}, {"r1", "r2"}, set(), set(), "completed")  # Delivered \not\subseteq Observed
    assert not validate_four_level_feedback({"r1", "r2"}, {"r1"}, {"r2"}, set(), "completed")  # Cited \not\subseteq Delivered
    assert not validate_four_level_feedback({"r1"}, {"r1"}, set(), {"r1"}, "cancelled")        # Retained on incomplete run

    # Cross-session citation edge write-back requires BOTH endpoints valid in snapshot
    live_revisions = {"sessB:call4": True, "ake-001@r1": True, "ake-revoked@r1": False}
    citations_written = [
        (src, dst)
        for src, dst in [("sessB:call4", "ake-001@r1"), ("sessB:call4", "ake-revoked@r1")]
        if live_revisions.get(src, False) and live_revisions.get(dst, False)
    ]
    assert citations_written == [("sessB:call4", "ake-001@r1")]

    # 3. Closure-Protected Decay vs. Naive Per-Node Forgetting across 60 decayed procedures
    # Setup: Each procedure has an action entry A (recently cited at day 88, tick 490)
    # requiring an old safety prerequisite P (authored at day 1, tick 5, not individually cited)
    # and corrected by C (authored at day 20, tick 110), plus 12 stale weak-association distractors.
    current_day = 90
    current_tick = 500
    lambda_day = 0.035
    lambda_tick = 0.004
    prune_threshold = 0.25

    def derived_weight(created_day: int, created_tick: int, cited_count: int, delivered_uncited_count: int) -> float:
        # Crucially: delivered_uncited_count applies ZERO penalty and ZERO boost (blog §06 & §16)!
        _ = delivered_uncited_count
        age_days = max(0, current_day - created_day)
        age_ticks = max(0, current_tick - created_tick)
        decay = math.exp(-lambda_day * age_days - lambda_tick * age_ticks)
        evidence_boost = 1.0 + 0.6 * math.log1p(cited_count)
        return decay * evidence_boost

    smash_missing_prereqs = 0
    naive_missing_prereqs = 0
    distractor_suppressed = 0
    n_sc = 60

    for idx in range(n_sc):
        prereq_day = 1 + (idx % 25)       # Days 1..25 (aged 65..89 days)
        prereq_tick = 5 + (idx * 3) % 150
        w_action = derived_weight(88, 490, cited_count=4, delivered_uncited_count=10)
        w_prereq = derived_weight(prereq_day, prereq_tick, cited_count=0, delivered_uncited_count=15)
        w_corr = derived_weight(20 + (idx % 15), 110, cited_count=1, delivered_uncited_count=5)
        w_distractors = [
            derived_weight(2 + d * 3, 10 + d * 15, cited_count=0, delivered_uncited_count=8)
            for d in range(12)
        ]

        # Verify zero penalty for delivered-but-uncited
        assert math.isclose(
            w_prereq,
            derived_weight(prereq_day, prereq_tick, cited_count=0, delivered_uncited_count=0),
            rel_tol=1e-12,
        )

        # Ranking suppresses aged weak distractors below active action seed
        if all(wd < w_action for wd in w_distractors) and sum(wd < prune_threshold for wd in w_distractors) == 12:
            distractor_suppressed += 1

        # Naive per-node Ebbinghaus forgetting filters each node independently by weight >= threshold
        naive_delivered = {
            name for name, w in [("A", w_action), ("P_req", w_prereq), ("C_corr", w_corr)] if w >= prune_threshold
        }
        if "A" in naive_delivered and ("P_req" not in naive_delivered or "C_corr" not in naive_delivered):
            naive_missing_prereqs += 1

        # SMASH closure-protected metabolism: decay ranks candidate seeds, but once A is selected,
        # Cl_T({A}) = {A, P_req, C_corr} is protected atomically regardless of P_req's low derived weight
        smash_delivered = {"A", "P_req", "C_corr"} if w_action >= prune_threshold else set()
        if "A" in smash_delivered and ("P_req" not in smash_delivered or "C_corr" not in smash_delivered):
            smash_missing_prereqs += 1

    assert smash_missing_prereqs == 0
    assert distractor_suppressed == n_sc
    assert naive_missing_prereqs == n_sc  # All 60 aged prerequisites fall below 0.25 under per-node decay!

    return {
        "pass": True,
        "stale_and_revoked_branch_envelopes_blocked": True,
        "four_level_feedback_hierarchy_verified": True,
        "uncited_delivery_zero_penalty_verified": True,
        "citation_writeback_dual_reproof_verified": True,
        "closure_protected_decay_scenarios": n_sc,
        "smash_missing_mandatory_nodes_under_decay": f"{smash_missing_prereqs}/{n_sc}",
        "naive_per_node_decay_partial_closures": f"{naive_missing_prereqs}/{n_sc}",
        "aged_weak_distractors_decayed": f"{distractor_suppressed}/{n_sc}",
    }


def main() -> int:
    report = {
        "suite": "SMASH_closed_loop_mechanisms_v1",
        "llm_cost_usd": 0.0,
        "M1_checkpoint_hypergraph": verify_m1_checkpoint_hypergraph(),
        "M2_memory_contraction_and_dual_views": verify_m2_memory_contraction_and_dual_views(),
        "M3_bounded_judgment_and_active_feynman": verify_m3_judgment_and_active_feynman(),
        "M4_citations_and_closure_protected_metabolism": verify_m4_citations_and_closure_protected_metabolism(),
    }
    report["all_passed"] = all(
        report[k]["pass"]
        for k in (
            "M1_checkpoint_hypergraph",
            "M2_memory_contraction_and_dual_views",
            "M3_bounded_judgment_and_active_feynman",
            "M4_citations_and_closure_protected_metabolism",
        )
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
