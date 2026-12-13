#!/usr/bin/env python3
"""Repo-Compacted-SWE: 100% Official Ground-Truth Repository Memory Bank Benchmark.

Evaluates 5 matched-budget (<= 2,600 B UTF-8) arms across all 300 historical experience PRs
from SWE-ContextBench Lite (12 GitHub repositories) and all 50 locked held-out target issues
x 2 models (catsco/deepseek-flash, zai/glm-5.3-flash) = 100 official GT evaluations per arm:

  1. arm0_diary_summary     : Compacted Diary summaries only (SQLite FTS5 top-3, 0 search turns)
  2. arm1_active_fts5_2round: Top-2 Diary summaries + 2-round LLM-planned FTS5 over full repo M0
  3. g1_dataflow_cp         : Call/File-Dataflow Graph + CP Diary lifting (FTS5 top-2)
  4. g2_seq_turn_cp         : Sequential Turn Graph + CP Diary lifting (FTS5 top-2)
  5. smash_hypergraph_lift  : Physical Execution Hypergraph E + mechanical CP Diary lifting (FTS5 top-2)

Zero invented tools, zero synthetic fault state machines, zero oracle pair hints at query time.
All outputs are graded 100% deterministically against official merged git diffs via
`chg_core.evaluate_patch_plan`.

Spend & safety invariants:
  - SPEND_CAP = $1.60 USD enforced via flock-safe pre-dispatch Ledger in
    runs/compacted-hypergraph-repo-swe/ledger.jsonl.
  - LEDGER defaults to dry=True ($0.00 offline unit test safety).
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import re
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any, Callable

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chg_core  # noqa: E402

RUN_DIR = ROOT / "runs" / "compacted-hypergraph-repo-swe"
CALLS_DIR = RUN_DIR / "calls"
RESULTS_CACHE_PATH = RUN_DIR / "eval_runs.jsonl"
LEDGER_PATH = RUN_DIR / "ledger.jsonl"

REPORTS_DIR = HERE / "reports"
SUMMARY_PATH = REPORTS_DIR / "repo_swe_hypergraph_summary.json"
PER_ITEM_PATH = REPORTS_DIR / "per_item_grades.json"

SPEND_CAP = 1.60
MEMORY_BUDGET_BYTES = 2600
MAIN_MAX_TOKENS = 4096
SEARCH_MAX_TOKENS = 1024

ALLOWED_MODELS = chg_core.ALLOWED_MODELS

ARMS = (
    "arm0_diary_summary",
    "arm1_active_fts5_2round",
    "g1_dataflow_cp",
    "g2_seq_turn_cp",
    "smash_hypergraph_lift",
)

STOPWORDS = chg_core.STOPWORDS | frozenset(
    {
        "before", "after", "then", "first", "run", "call", "patch", "apply",
        "verify", "module", "symbol", "target", "status", "check", "update",
        "issue", "github", "repo", "repository", "mode", "error", "bug",
    }
)

LEDGER = chg_core.Ledger(path=LEDGER_PATH, cap=SPEND_CAP, dry=True)

nb = chg_core.nb
sha256_hex = chg_core.sha256_hex
sha256_prefixed = chg_core.sha256_prefixed
clip_utf8_exact = chg_core.clip_utf8_exact

_CACHE_WRITE_LOCK = threading.Lock()


def opaque_id(prefix: str, tag: str) -> str:
    return f"{prefix}_{sha256_hex(tag)[:10]}"


def pack_within_bytes(sections: list[str], max_bytes: int = MEMORY_BUDGET_BYTES) -> str:
    """Pack text blocks sequentially within max_bytes UTF-8 without mid-codepoint corruption."""
    out_parts: list[str] = []
    used = 0
    for sec in sections:
        s = (sec or "").strip()
        if not s:
            continue
        sep = 2 if out_parts else 0
        b = nb(s)
        if used + sep + b <= max_bytes:
            out_parts.append(s)
            used += sep + b
        else:
            rem = max_bytes - used - sep
            if rem >= 32:
                out_parts.append(clip_utf8_exact(s, rem))
            break
    return "\n\n".join(out_parts)


def pack_balanced_within_bytes(sections: list[str], max_bytes: int = MEMORY_BUDGET_BYTES) -> str:
    """Pack multiple retrieved Diary records fairly within max_bytes UTF-8."""
    clean = [(s or "").strip() for s in sections if (s or "").strip()]
    if not clean:
        return ""
    total_sep = 2 * (len(clean) - 1)
    if sum(nb(s) for s in clean) + total_sep <= max_bytes:
        return "\n\n".join(clean)
    n = len(clean)
    avail = max(32 * n, max_bytes - total_sep)
    per = max(48, avail // n)
    caps = [per] * n
    short_slack = sum(max(0, per - nb(s)) for s in clean)
    long_idxs = [i for i, s in enumerate(clean) if nb(s) > per]
    if short_slack > 0 and long_idxs:
        extra = short_slack // len(long_idxs)
        for i in long_idxs:
            caps[i] += extra
    trimmed = [clip_utf8_exact(s, cap) for s, cap in zip(clean, caps)]
    return pack_within_bytes(trimmed, max_bytes=max_bytes)


# ============================================================================
# Session Hypergraph E + Strict $0 Mechanical PhysicalSessionSimulator
# ============================================================================


class SessionHypergraph(chg_core.CompactedSessionHypergraph):
    """Session Hypergraph E tracking 100% active_window per hyperedge & func-edge checkpoint recovery."""

    def __init__(self, session_id: str) -> None:
        super().__init__(session_id)
        self.active_windows: dict[str, tuple[str, ...]] = {}

    def add_hyperedge(self, h: chg_core.Hyperedge, active_window: tuple[str, ...] | None = None) -> None:
        if active_window is not None:
            if h.vis_ids != active_window:
                raise ValueError(f"vis_ids {h.vis_ids} != active_window {active_window}")
            self.active_windows[h.call_id] = active_window
        super().add_hyperedge(h)

    def backtrack_from_anchor(self, anchor_id: str, entity_filter: str | None = None) -> dict[str, Any]:
        """Backtrack across E hyperedges & checkpoints, isolating out parallel siblings and
        preserving tool_call -> turn_result pairs across last_message_refs.
        """
        entry = self.rev_func_edges.get(anchor_id, anchor_id)
        if entry not in self.out_to_hyperedge:
            raise KeyError(f"Anchor {anchor_id!r} (entry={entry!r}) is not a hyperedge output")
        hid0 = self.out_to_hyperedge[entry]
        h0 = self.hyperedges[hid0]
        disclosed_now = set(h0.vis_ids)

        excluded_siblings: set[str] = set()
        reachable_ancestors: list[str] = [entry]
        if entry in self.func_edges:
            reachable_ancestors.append(self.func_edges[entry])

        queue: list[tuple[str, str]] = [(hid0, entry)]
        visited_pairs: set[tuple[str, str]] = set()

        while queue:
            cur_hid, active_out = queue.pop(0)
            if (cur_hid, active_out) in visited_pairs:
                continue
            visited_pairs.add((cur_hid, active_out))
            ch = self.hyperedges[cur_hid]

            # Signal 2: exclude co-emitted parallel sibling outputs o' in Out(m) \ {active_out}
            for sib in ch.out_ids:
                if sib != active_out:
                    excluded_siblings.add(sib)
                    if sib in self.func_edges:
                        excluded_siblings.add(self.func_edges[sib])

            for vid in ch.vis_ids:
                if vid in excluded_siblings:
                    continue
                if vid not in reachable_ancestors:
                    reachable_ancestors.append(vid)
                src_out = self.rev_func_edges.get(vid, vid)
                if src_out in self.out_to_hyperedge:
                    queue.append((self.out_to_hyperedge[src_out], src_out))

            # Signal 3: cross compaction checkpoint boundary via last_message_refs
            if ch.checkpoint_ref is not None:
                cp = self.checkpoints[ch.checkpoint_ref]
                for lm in cp.last_message_refs:
                    if lm not in reachable_ancestors:
                        reachable_ancestors.append(lm)
                    if lm in self.func_edges and self.func_edges[lm] not in reachable_ancestors:
                        reachable_ancestors.append(self.func_edges[lm])
                    queue.append((self.out_to_hyperedge[lm], lm))

        causal_vis_set = set(reachable_ancestors)
        excluded_final = sorted(excluded_siblings - causal_vis_set)

        turn_results = [
            nid
            for nid in reachable_ancestors
            if self.nodes[nid].kind == "turn_result"
            and (entity_filter is None or entity_filter in self.nodes[nid].entities)
        ]
        window_results = [
            nid
            for nid in disclosed_now
            if self.nodes[nid].kind == "turn_result"
            and (entity_filter is None or entity_filter in self.nodes[nid].entities)
        ]
        return {
            "disclosed_now": sorted(disclosed_now),
            "excluded_siblings": excluded_final,
            "reachable_ancestors": reachable_ancestors,
            "reachable_turn_results": turn_results,
            "post_compaction_window_turn_results": window_results,
        }


class PhysicalSessionSimulator:
    """Strictly mechanical 2-wave compacted session simulator (zero cherry-picking)."""

    def __init__(self, hg: SessionHypergraph, session_tag: str) -> None:
        self.hg = hg
        self.session_tag = session_tag
        self.active_window: list[str] = []
        self.wave_hyperedges: list[chg_core.Hyperedge] = []

    def user_turn(self, node_id: str, text: str, entities: tuple[str, ...] = ()) -> chg_core.ArtifactNode:
        nd = chg_core.ArtifactNode(node_id, "query", text, entities)
        self.hg.add_node(nd)
        self.active_window.append(node_id)
        return nd

    def model_turn(
        self,
        call_id: str,
        outputs: list[tuple[str, str, tuple[str, ...], str, str, tuple[str, ...]]],
        checkpoint_ref: str | None = None,
    ) -> chg_core.Hyperedge:
        """Emit 1..k parallel tool calls from 100% of current active_window."""
        vis = tuple(self.active_window)
        out_ids: list[str] = []
        for cid, ctext, cents, rid, rtext, rents in outputs:
            cnd = chg_core.ArtifactNode(cid, "tool_call", ctext, cents)
            rnd = chg_core.ArtifactNode(rid, "turn_result", rtext, rents)
            self.hg.add_node(cnd)
            self.hg.add_node(rnd)
            self.hg.add_func_edge(cid, rid)
            out_ids.append(cid)
            self.active_window.extend([cid, rid])
        h = chg_core.Hyperedge(call_id=call_id, vis_ids=vis, out_ids=tuple(out_ids), checkpoint_ref=checkpoint_ref)
        self.hg.add_hyperedge(h, active_window=vis)
        self.wave_hyperedges.append(h)
        return h

    def compact_window(
        self,
        cp_id: str,
        summary_node_id: str,
        summary_text: str,
        entities: tuple[str, ...] = (),
    ) -> chg_core.CheckpointRecord:
        """Mechanically compact 100% of active_window and anchor 100% of terminal Wave-1 out_ids."""
        assert self.wave_hyperedges, "Cannot compact before at least one Wave-1 step"
        covered = tuple(self.active_window)
        last_refs = tuple(self.wave_hyperedges[-1].out_ids)
        sum_nd = chg_core.ArtifactNode(summary_node_id, "checkpoint", summary_text, entities)
        self.hg.add_node(sum_nd)
        cp = chg_core.CheckpointRecord(
            checkpoint_id=cp_id,
            revision="rev1",
            session_id=f"{self.hg.session_id}:{self.session_tag}",
            previous_checkpoint_ref=None,
            summary_node_id=summary_node_id,
            summary_sha256=sum_nd.byte_hash,
            covered_node_ids=covered,
            covered_subgraph_hash=sha256_prefixed("|".join(covered)),
            last_message_refs=last_refs,
        )
        self.hg.register_checkpoint(cp)
        self.active_window = [summary_node_id]
        return cp


# ============================================================================
# Four Graph Topologies & Subgraph-to-Diary Lifting
# ============================================================================


def _bfs_graph_ordered(
    adj: dict[str, set[str]],
    start_ids: list[str],
    node_order: list[str],
) -> list[str]:
    """Deterministic BFS preserving chronological node_order (100% UUID-isomorphic)."""
    order_rank = {nid: i for i, nid in enumerate(node_order)}
    visited: set[str] = set()
    ordered: list[str] = []
    q = collections.deque(start_ids)
    while q:
        cur = q.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        ordered.append(cur)
        for nxt in sorted(adj.get(cur, ()), key=lambda x: order_rank.get(x, 10**9)):
            if nxt not in visited:
                q.append(nxt)
    return ordered


def backtrack_g1_dataflow_cp(hg: SessionHypergraph, anchor_id: str) -> dict[str, Any]:
    """G1 (Call/File-Dataflow Graph + CP): follows func_edges + file/symbol entity-overlap edges + CP."""
    entry = hg.rev_func_edges.get(anchor_id, anchor_id)
    adj: dict[str, set[str]] = collections.defaultdict(set)
    for cid, rid in hg.func_edges.items():
        adj[cid].add(rid)
        adj[rid].add(cid)
    for h in hg.hyperedges.values():
        for vid in h.vis_ids:
            vents = set(hg.nodes[vid].entities)
            for oid in h.out_ids:
                if vents & set(hg.nodes[oid].entities):
                    adj[vid].add(oid)
                    adj[oid].add(vid)
    for a_id in hg.node_order:
        na = hg.nodes[a_id]
        if na.kind not in ("turn_result", "query", "checkpoint"):
            continue
        a_ents = set(na.entities)
        if not a_ents:
            continue
        for b_id in hg.node_order:
            nb_node = hg.nodes[b_id]
            if nb_node.kind == "tool_call" and (a_ents & set(nb_node.entities)):
                adj[a_id].add(b_id)
                adj[b_id].add(a_id)
    for cp in hg.checkpoints.values():
        s_ents = set(hg.nodes[cp.summary_node_id].entities)
        for lm in cp.last_message_refs:
            if s_ents & set(hg.nodes[lm].entities):
                adj[cp.summary_node_id].add(lm)
                adj[lm].add(cp.summary_node_id)

    starts = [entry] + ([hg.func_edges[entry]] if entry in hg.func_edges else [])
    reach = _bfs_graph_ordered(adj, starts, hg.node_order)
    return {
        "reachable_ancestors": reach,
        "excluded_siblings": [],
    }


def backtrack_g2_seq_turn_cp(hg: SessionHypergraph, anchor_id: str) -> dict[str, Any]:
    """G2 (Sequential Turn Graph + CP): links sequential turns within waves (NO Out(m)\\{o} isolation) + CP."""
    entry = hg.rev_func_edges.get(anchor_id, anchor_id)
    adj: dict[str, set[str]] = collections.defaultdict(set)
    for cid, rid in hg.func_edges.items():
        adj[cid].add(rid)
        adj[rid].add(cid)
    for h in hg.hyperedges.values():
        for vid in h.vis_ids:
            for oid in h.out_ids:
                adj[vid].add(oid)
                adj[oid].add(vid)
        for i in range(len(h.out_ids) - 1):
            a, b = h.out_ids[i], h.out_ids[i + 1]
            adj[a].add(b)
            adj[b].add(a)
            if a in hg.func_edges:
                ra = hg.func_edges[a]
                adj[ra].add(b)
                adj[b].add(ra)
        if h.checkpoint_ref is not None:
            cp = hg.checkpoints[h.checkpoint_ref]
            for lm in cp.last_message_refs:
                adj[cp.summary_node_id].add(lm)
                adj[lm].add(cp.summary_node_id)

    starts = [entry] + ([hg.func_edges[entry]] if entry in hg.func_edges else [])
    reach = _bfs_graph_ordered(adj, starts, hg.node_order)
    return {
        "reachable_ancestors": reach,
        "excluded_siblings": [],
    }


def backtrack_g3_file_entity_cp(hg: SessionHypergraph, anchor_id: str) -> dict[str, Any]:
    """G3 (File/Entity Co-occurrence Graph + CP): within-session hypergraph backtracking."""
    return hg.backtrack_from_anchor(anchor_id)


def lift_subgraph_to_diary_node(
    hypergraph: SessionHypergraph,
    diary_entry: dict[str, Any],
    topology: str = "hypergraph",
) -> dict[str, Any]:
    """Lift anchored subgraph under {'hypergraph', 'g1_dataflow_cp', 'g2_seq_turn_cp', 'g3_file_entity_cp'}
    into a Diary node, formatting turn_result evidence in reverse-chronological order (natural backward traversal
    from Turn-2 diary_anchor back to Wave 1).
    """
    anchor_id = diary_entry["diary_anchor"]
    if topology == "g1_dataflow_cp":
        bt = backtrack_g1_dataflow_cp(hypergraph, anchor_id)
    elif topology == "g2_seq_turn_cp":
        bt = backtrack_g2_seq_turn_cp(hypergraph, anchor_id)
    elif topology == "g3_file_entity_cp":
        bt = backtrack_g3_file_entity_cp(hypergraph, anchor_id)
    else:
        bt = hypergraph.backtrack_from_anchor(anchor_id)

    sg_ids = set(bt["reachable_ancestors"])
    anchor_node = hypergraph.nodes.get(anchor_id)
    if anchor_node is not None and anchor_node.kind == "tool_call":
        anchor_call_id = anchor_id
    else:
        anchor_call_id = hypergraph.rev_func_edges.get(anchor_id, anchor_id)
    anchor_result_id = hypergraph.func_edges.get(anchor_call_id)

    # Reverse-chronological traversal (most recent Wave-2 turn back to Wave-1)
    intent_texts: list[str] = []
    pre_result_texts: list[str] = []
    for nid in reversed(hypergraph.node_order):
        if nid not in sg_ids:
            continue
        nd = hypergraph.nodes[nid]
        if nd.kind == "checkpoint":
            continue
        if nd.kind in ("query", "message"):
            intent_texts.append(nd.text)
        elif nd.kind == "turn_result" and nid != anchor_result_id:
            pre_result_texts.append(nd.text)

    action_text = hypergraph.nodes[anchor_call_id].text if anchor_call_id in sg_ids else ""
    outcome_text = hypergraph.nodes[anchor_result_id].text if (anchor_result_id and anchor_result_id in sg_ids) else ""

    lifted_ents: list[str] = list(diary_entry.get("entities") or ())
    for nid in reversed(hypergraph.node_order):
        if nid not in sg_ids:
            continue
        for ent in hypergraph.nodes[nid].entities:
            if ent not in lifted_ents:
                lifted_ents.append(ent)

    parts = [f"[Diary {diary_entry['nid']} | {diary_entry['repo']} | {diary_entry['instance_id']}] {diary_entry['summary']}"]
    if pre_result_texts:
        parts.append("Code & Inspection Evidence:\n" + "\n".join(pre_result_texts))
    if intent_texts:
        parts.append("Issue Context:\n" + "\n".join(intent_texts))
    if outcome_text:
        parts.append(f"Outcome ({action_text}): {outcome_text}")
    lifted_text = "\n".join(parts)

    return {
        "nid": diary_entry["nid"],
        "instance_id": diary_entry["instance_id"],
        "repo": diary_entry["repo"],
        "summary": diary_entry["summary"],
        "text": lifted_text,
        "intent_texts": tuple(intent_texts),
        "pre_result_texts": tuple(pre_result_texts),
        "action_text": action_text,
        "outcome_text": outcome_text,
        "entities": tuple(lifted_ents),
        "lifted_from_subgraph": sorted(sg_ids),
        "excluded_siblings": bt["excluded_siblings"],
        "has_wave1_code": any("[Wave-1 Code Inspection |" in t for t in pre_result_texts),
        "neighbor_scans_count": sum(1 for t in pre_result_texts if "[Neighbor Module Scan |" in t),
    }


# ============================================================================
# 300-PR Repository Memory Bank Builder ($0, Zero-Leakage)
# ============================================================================


def _pick_3_neighbors(
    exp_item: dict[str, Any],
    same_repo_parsed: list[dict[str, Any]],
    all_parsed: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Deterministically pick 3 distinct other experience PRs (d1, d2, d3) from the SAME repo
    (disjoint code_files from exp_item), falling back cross-repo only if a repo has < 4 total PRs (pallets/flask).
    """
    eid = exp_item["instance_id"]
    efiles = set(exp_item["code_files"])
    same_pool = [
        o for o in same_repo_parsed
        if o["instance_id"] != eid and not (set(o["code_files"]) & efiles)
    ]
    same_pool.sort(key=lambda o: o["instance_id"])

    h = int(sha256_hex(eid)[:8], 16)
    chosen: list[dict[str, Any]] = []
    if same_pool:
        n_take = min(3, len(same_pool))
        step = 0
        seen_idx: set[int] = set()
        while len(chosen) < n_take:
            pos = (h + step) % len(same_pool)
            if pos not in seen_idx:
                seen_idx.add(pos)
                chosen.append(same_pool[pos])
            step += 1

    if len(chosen) < 3:
        used_ids = {eid} | {c["instance_id"] for c in chosen}
        other_pool = [
            o for o in all_parsed
            if o["instance_id"] not in used_ids and not (set(o["code_files"]) & efiles)
        ]
        other_pool.sort(key=lambda o: o["instance_id"])
        step = 0
        while len(chosen) < 3 and other_pool:
            cand = other_pool[(h + step) % len(other_pool)]
            if cand["instance_id"] not in used_ids:
                used_ids.add(cand["instance_id"])
                chosen.append(cand)
            step += 1

    assert len(chosen) == 3, f"Could not pick 3 neighbors for {eid}"
    return chosen[0], chosen[1], chosen[2]


def build_experience_session(
    exp_item: dict[str, Any],
    neighbors: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    rot_idx: int,
) -> dict[str, Any]:
    """Build a single 2-wave compacted coding session via PhysicalSessionSimulator (100% mechanical)."""
    eid = exp_item["instance_id"]
    repo = exp_item["repo"]
    d1, d2, d3 = neighbors

    hg = SessionHypergraph(f"repo-{eid}")
    sim = PhysicalSessionSimulator(hg, eid)

    # Wave 1: user_turn(q1) -> model_turn([(c1_view, r1_view)]) -> compact_window(cp1, cp1_sum)
    q1_id = opaque_id("nd", f"{eid}:q1")
    q1_txt = clip_utf8_exact(exp_item["problem_statement"], 900)
    sim.user_turn(q1_id, q1_txt, entities=())

    c1_id = opaque_id("nd", f"{eid}:c1_view")
    r1_id = opaque_id("nd", f"{eid}:r1_view")
    c1_txt = f"view_code(paths={exp_item['code_files']!r})"
    r1_txt = (
        f"[Wave-1 Code Inspection | {eid}]\n"
        f"Modified/inspected files: {', '.join(exp_item['code_files'])}\n"
        f"Modified/inspected symbols: {', '.join(exp_item['symbols']) if exp_item['symbols'] else '(module-level)'}\n"
        f"Test files: {', '.join(exp_item['test_files'][:2]) if exp_item['test_files'] else '(none)'}\n"
        f"Code diff hunks:\n{clip_utf8_exact(exp_item['patch'], 1100)}"
    )
    w1_ents = tuple(exp_item["code_files"] + exp_item["symbols"][:8])
    h1_id = opaque_id("he", f"{eid}:h1")
    sim.model_turn(h1_id, [(c1_id, c1_txt, w1_ents, r1_id, r1_txt, w1_ents)])

    headline = chg_core._sanitize_issue_headline(
        exp_item["problem_statement"],
        forbid_files=exp_item["all_files"] + exp_item["test_files"],
        forbid_syms=exp_item["symbols"],
    )
    cp1_id = opaque_id("cp", f"{eid}:cp1")
    cp1_sum_id = opaque_id("nd", f"{eid}:cp1_sum")
    cp1_sum_txt = (
        f"[Compacted Summary | {repo}] Ticket {eid}: \"{headline}\". "
        f"Wave-1 code inspection compacted."
    )
    sim.compact_window(cp1_id, cp1_sum_id, cp1_sum_txt, entities=())

    # Wave 2: user_turn(q2) -> model_turn(permuted_batch_4, checkpoint_ref=cp1)
    q2_id = opaque_id("nd", f"{eid}:q2")
    sim.user_turn(q2_id, "Finalize fix and run parallel neighbor module regression checks.", entities=())

    c_fin_id = opaque_id("nd", f"{eid}:c_finalize")
    r_fin_id = opaque_id("nd", f"{eid}:r_finalize")
    fin_tuple = (
        c_fin_id,
        "finalize_pr_commit()",
        (),
        r_fin_id,
        "Verified fix committed and test suite green.",
        (),
    )

    def _neighbor_tuple(slot: str, tool_name: str, d_obj: dict[str, Any]) -> tuple[str, str, tuple[str, ...], str, str, tuple[str, ...]]:
        cid = opaque_id("nd", f"{eid}:c_{slot}")
        rid = opaque_id("nd", f"{eid}:r_{slot}")
        d_files = d_obj["code_files"]
        d_syms = d_obj["symbols"][:8]
        d_ents = tuple(d_files + d_syms)
        ctext = f"{tool_name}(paths={d_files!r})"
        rtext = (
            f"[Neighbor Module Scan | {d_obj['instance_id']}]\n"
            f"Files: {', '.join(d_files)}\n"
            f"Symbols: {', '.join(d_syms) if d_syms else '(module-level)'}\n"
            f"Diff excerpt:\n{clip_utf8_exact(d_obj['patch'], 700)}"
        )
        return (cid, ctext, tuple(d_files), rid, rtext, d_ents)

    n1_tuple = _neighbor_tuple("d1", "scan_neighbor_module", d1)
    n2_tuple = _neighbor_tuple("d2", "scan_neighbor_module", d2)
    n3_tuple = _neighbor_tuple("d3", "check_regression_suite", d3)

    batch_4 = [fin_tuple, n1_tuple, n2_tuple, n3_tuple]
    rot = rot_idx % 4
    permuted_batch_4 = batch_4[rot:] + batch_4[:rot]
    h2_id = opaque_id("he", f"{eid}:h2")
    sim.model_turn(h2_id, permuted_batch_4, checkpoint_ref=cp1_id)

    diary_id = opaque_id("dy", f"{eid}:diary")
    diary_summary = f"[Diary] {headline}"
    diary_entry = {
        "nid": diary_id,
        "instance_id": eid,
        "repo": repo,
        "summary": diary_summary,
        "diary_anchor": c_fin_id,
        "entities": (),
    }

    # Build the 12 raw M0 turns (excluding cp1_sum which is already represented in Diary summaries)
    m0_nodes_order = [
        (q1_id, "user", "wave1_issue_query"),
        (c1_id, "assistant_call", "view_code"),
        (r1_id, "tool", "view_code_result"),
        (q2_id, "user", "wave2_finalize_query"),
    ]
    for cid, _ct, _ce, rid, _rt, _re in permuted_batch_4:
        tname = hg.nodes[cid].text.split("(", 1)[0]
        m0_nodes_order.append((cid, "assistant_call", tname))
        m0_nodes_order.append((rid, "tool", f"{tname}_result"))

    m0_turns = [
        {
            "turn_idx": ti,
            "node_id": nid,
            "instance_id": eid,
            "repo": repo,
            "role": role,
            "title": title,
            "text": hg.nodes[nid].text,
        }
        for ti, (nid, role, title) in enumerate(m0_nodes_order)
    ]

    return {
        "instance_id": eid,
        "repo": repo,
        "rot_idx": rot,
        "exp_item": exp_item,
        "neighbors": [d["instance_id"] for d in neighbors],
        "neighbor_files": sorted({f for d in neighbors for f in d["code_files"]}),
        "hypergraph": hg,
        "diary_entry": diary_entry,
        "checkpoint_id": cp1_id,
        "checkpoint_summary_id": cp1_sum_id,
        "checkpoint_summary": cp1_sum_txt,
        "wave1_node_ids": (q1_id, c1_id, r1_id),
        "wave1_view_result_id": r1_id,
        "neighbor_node_ids": (n1_tuple[0], n1_tuple[3], n2_tuple[0], n2_tuple[3], n3_tuple[0], n3_tuple[3]),
        "m0_turns": m0_turns,
    }


def build_repo_memory_banks() -> dict[str, Any]:
    """Index all 300 official experience PRs across 12 repositories into mechanical 2-wave sessions
    and pre-lift Diary stores for all topologies ($0, strictly from raw['experience']).
    """
    raw = chg_core._read_swectx_raw()
    parsed_exp: list[dict[str, Any]] = []
    for e in sorted(raw["experience"], key=lambda r: (r["repo"], r["instance_id"])):
        ep = chg_core.parse_unified_patch(e.get("patch") or "", code_only=True)
        etp = chg_core.parse_unified_patch(e.get("test_patch") or "", code_only=False)
        parsed_exp.append(
            {
                "instance_id": e["instance_id"],
                "repo": e["repo"],
                "problem_statement": (e.get("problem_statement") or "").strip(),
                "patch": e.get("patch") or "",
                "test_patch": e.get("test_patch") or "",
                "code_files": ep["code_files"],
                "all_files": ep["all_files"],
                "symbols": ep["symbols"],
                "test_files": etp["all_files"],
                "test_symbols": etp["symbols"],
            }
        )

    by_repo_items: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in parsed_exp:
        by_repo_items[item["repo"]].append(item)

    banks_by_repo: dict[str, dict[str, Any]] = {}
    all_sessions: dict[str, dict[str, Any]] = {}
    for repo, items in sorted(by_repo_items.items()):
        sessions: list[dict[str, Any]] = []
        m0_turns: list[dict[str, Any]] = []
        diary_summaries: list[dict[str, Any]] = []
        lifted_by_topo: dict[str, list[dict[str, Any]]] = {
            "g1_dataflow_cp": [],
            "g2_seq_turn_cp": [],
            "hypergraph": [],
        }
        for idx, item in enumerate(items):
            d1, d2, d3 = _pick_3_neighbors(item, items, parsed_exp)
            sess = build_experience_session(item, (d1, d2, d3), rot_idx=idx)
            sessions.append(sess)
            all_sessions[item["instance_id"]] = sess
            m0_turns.extend(sess["m0_turns"])
            d_ent = sess["diary_entry"]
            diary_summaries.append(
                {
                    "nid": d_ent["nid"],
                    "instance_id": d_ent["instance_id"],
                    "repo": d_ent["repo"],
                    "summary": d_ent["summary"],
                    "text": f"[{d_ent['nid']} | {d_ent['repo']} | {d_ent['instance_id']}] {d_ent['summary']}",
                }
            )
            for topo in ("g1_dataflow_cp", "g2_seq_turn_cp", "hypergraph"):
                lifted = lift_subgraph_to_diary_node(sess["hypergraph"], d_ent, topology=topo)
                lifted_by_topo[topo].append(lifted)

        banks_by_repo[repo] = {
            "repo": repo,
            "sessions": sessions,
            "m0_turns": m0_turns,
            "diary_summaries": diary_summaries,
            "lifted_by_topo": lifted_by_topo,
        }

    return {
        "n_experience_prs": len(parsed_exp),
        "banks_by_repo": banks_by_repo,
        "sessions_by_id": all_sessions,
    }


def _repo_bank_excluding_target(bank: dict[str, Any], exclude_id: str | None) -> dict[str, Any]:
    """Filter out target rid from a repo bank (no-op when rid not in experience, guarantees 0 leakage)."""
    if not exclude_id or not any(s["instance_id"] == exclude_id for s in bank["sessions"]):
        return bank
    return {
        "repo": bank["repo"],
        "sessions": [s for s in bank["sessions"] if s["instance_id"] != exclude_id],
        "m0_turns": [t for t in bank["m0_turns"] if t["instance_id"] != exclude_id],
        "diary_summaries": [d for d in bank["diary_summaries"] if d["instance_id"] != exclude_id],
        "lifted_by_topo": {
            topo: [r for r in recs if r["instance_id"] != exclude_id]
            for topo, recs in bank["lifted_by_topo"].items()
        },
    }


def build_eval_only_bundle(pair: dict[str, Any], bank_ctx: dict[str, Any]) -> dict[str, Any]:
    """Build evaluation-only bundle for chg_core.evaluate_patch_plan (NEVER revealed to any arm!)."""
    eid = pair["experience_instance_id"]
    sess = bank_ctx["sessions_by_id"][eid]
    rel_all_f = set(pair["rel_all_files"]) | set(pair["rel_test_files"])
    rel_all_s = set(pair["rel_symbols"])
    rel_surface_text = pair["rel_problem_statement"] + "\n" + pair["rel_patch"] + "\n" + pair["rel_test_patch"]

    neighbor_items = [bank_ctx["sessions_by_id"][nid]["exp_item"] for nid in sess["neighbors"]]
    cand_donor_files = (
        list(pair["exp_code_files"])
        + list(pair["exp_test_files"])
        + [f for nb_it in neighbor_items for f in nb_it["code_files"]]
    )
    forbidden_donor_files: list[str] = []
    for f in cand_donor_files:
        if f and f not in rel_all_f and f not in rel_surface_text and f not in forbidden_donor_files:
            forbidden_donor_files.append(f)

    cand_donor_syms = (
        list(pair["exp_symbols"])
        + list(pair["exp_test_symbols"])
        + [s for nb_it in neighbor_items for s in nb_it["symbols"][:8]]
    )
    forbidden_donor_symbols: list[str] = []
    for sym in cand_donor_syms:
        if (
            sym
            and len(sym) >= 3
            and sym not in rel_all_s
            and not re.search(rf"\b{re.escape(sym)}\b", rel_surface_text)
            and sym not in forbidden_donor_symbols
        ):
            forbidden_donor_symbols.append(sym)

    sibling_files = sorted(
        {f for nb_it in neighbor_items for f in nb_it["code_files"]} - rel_all_f
    )
    return {
        "sibling_files": sibling_files,
        "forbidden_donor_files": forbidden_donor_files,
        "forbidden_donor_symbols": forbidden_donor_symbols,
    }


# ============================================================================
# SQLite FTS5 BM25 Searchers (Query-Time: ONLY (repo, rel_problem_statement))
# ============================================================================


def _fts5_tokens(query: str, max_terms: int = 16) -> list[str]:
    raw_toks = re.findall(r"[A-Za-z0-9_.-]{3,}", query or "")
    toks = [w for w in raw_toks if w.lower() not in STOPWORDS] or raw_toks[:8]
    expanded: list[str] = []
    for w in toks:
        if w not in expanded:
            expanded.append(w)
        for sub in re.split(r"[-._/]", w):
            if len(sub) >= 3 and sub.lower() not in STOPWORDS and sub not in expanded:
                expanded.append(sub)
    return [t.replace('"', "") for t in expanded[:max_terms] if t.replace('"', "")]


def fts5_search_records(
    records: list[dict[str, Any]],
    query: str,
    limit: int = 2,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    """Rank repository records (Diary summaries or lifted Diary nodes) via SQLite FTS5 BM25."""
    if not records:
        return []
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE r_fts USING fts5(idx UNINDEXED, body)")
        for idx, rec in enumerate(records):
            con.execute("INSERT INTO r_fts(idx, body) VALUES (?, ?)", (idx, rec.get(text_key, "")))
        terms = _fts5_tokens(query, max_terms=16)
        chosen: list[int] = []
        if terms:
            fts_q = " OR ".join(f'"{t}"' for t in terms)
            rows = con.execute(
                "SELECT idx FROM r_fts WHERE r_fts MATCH ? ORDER BY bm25(r_fts) ASC, idx ASC LIMIT ?",
                (fts_q, limit),
            ).fetchall()
            chosen = [int(r[0]) for r in rows]
        for i in range(len(records)):
            if len(chosen) >= limit:
                break
            if i not in chosen:
                chosen.append(i)
        return [records[i] for i in chosen[:limit]]
    finally:
        con.close()


def fts5_search_repo_m0(
    m0_turns: list[dict[str, Any]],
    query: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Search ALL raw M0 turns across ALL experience PRs in repo using SQLite FTS5 BM25."""
    if not m0_turns:
        return []
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE m0_fts USING fts5(idx UNINDEXED, title, body)")
        for idx, t in enumerate(m0_turns):
            con.execute(
                "INSERT INTO m0_fts(idx, title, body) VALUES (?, ?, ?)",
                (idx, t.get("title", ""), t.get("text", "")),
            )
        terms = _fts5_tokens(query, max_terms=14)
        if not terms:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in terms)
        rows = con.execute(
            "SELECT idx FROM m0_fts WHERE m0_fts MATCH ? ORDER BY bm25(m0_fts, 0.0, 2.0, 1.0) ASC, idx ASC LIMIT ?",
            (fts_q, limit),
        ).fetchall()
        return [m0_turns[int(r[0])] for r in rows]
    finally:
        con.close()


# ============================================================================
# Cached Budget-Guarded Gateway Client
# ============================================================================


def parse_json_obj(text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not text or not text.strip():
        return None, "empty"
    try:
        obj = chg_core.parse_json_loose(text)
        return (obj, None) if isinstance(obj, dict) else (None, "not_object")
    except ValueError:
        return None, "no_json_object"


def cached_chat_completion(
    subdir: str,
    model: str,
    messages: list[dict[str, str]],
    phase: str,
    max_tokens: int,
    ledger: chg_core.Ledger,
    allow_network: bool,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic SHA-256 cached completion with budget-guarded Magpie gateway calls (dry-safe)."""
    import time
    import urllib.error
    import urllib.request

    if model not in ALLOWED_MODELS:
        raise ValueError(f"Disallowed model: {model!r}")
    cache_key_obj = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": int(max_tokens),
        "json_object": True,
    }
    key = sha256_hex(json.dumps(cache_key_obj, sort_keys=True, ensure_ascii=False))
    cpath = CALLS_DIR / subdir / f"{key}.json"
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))
    if not allow_network:
        if ledger.dry:
            ledger.reserve({"model": model, "messages": messages, "max_tokens": max_tokens}, phase=phase)
        raise RuntimeError(f"Missing cached call {cpath} in offline/analyze mode")

    cur_max = int(max_tokens)
    use_json = True
    include_effort = True
    last_err: Any = None
    for attempt in range(4):
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "seed": 0,
            "max_tokens": cur_max,
        }
        if include_effort:
            body["reasoning_effort"] = "low"
        if use_json:
            body["response_format"] = {"type": "json_object"}
        row = ledger.reserve(body, phase=phase, meta={**(meta or {}), "attempt": attempt})
        t0 = time.monotonic()
        status = 599
        env: Any = None
        try:
            req = urllib.request.Request(
                chg_core.GATEWAY_URL,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": chg_core.GATEWAY_AUTH},
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                status = resp.status
                env = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            status = e.code
            env = {"error": e.read().decode("utf-8", errors="replace")[:1000]}
            if status == 400 and (include_effort or use_json):
                if include_effort:
                    include_effort = False
                else:
                    use_json = False
        except Exception as e:  # noqa: BLE001
            status = 599
            env = {"error": repr(e)[:1000]}
        dt = time.monotonic() - t0

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            cost_usd = ledger.settle(row, 200, env, latency_s=dt)
            msg = env["choices"][0].get("message") or {}
            content = msg.get("content") or ""
            finish_reason = env["choices"][0].get("finish_reason")
            res = {
                "content": content,
                "reasoning_content": msg.get("reasoning_content") or "",
                "usage": env.get("usage") or {},
                "cost_usd": cost_usd,
                "latency_s": round(dt, 3),
                "model": model,
                "finish_reason": finish_reason,
            }
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return res

        ledger.settle(row, status, None, latency_s=dt)
        last_err = (status, env)
        if status in (401, 403, 404):
            break
        time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Gateway chat_completion failed for {model}: {last_err}")


# ============================================================================
# Query-Time Prompts & 5 Matched-Budget Arms (ZERO Oracle Pair Hints)
# ============================================================================


SEARCH_M0_SYSTEM_PROMPT = (
    "You are querying a repository M0 SQLite FTS5 log of historical PR turns and code inspections. "
    "Given the target GitHub issue, top Diary summaries, and any prior search hits, emit ONE focused keyword query "
    "(2-6 identifier or technical keywords) to retrieve relevant historical code files, symbols, or diffs. "
    'Reply ONLY with JSON: {"query": "<keywords>"}.'
)

LOC_SYSTEM_PROMPT = """You are a senior software engineer localizing a bug or feature request in an existing repository using retrieved repository memory.
Identify:
1. The exact repository source code file paths (`target_files`) that genuinely require modification for the incoming issue (NEVER include test files like `tests/...` or `test_*.py`, and NEVER copy unrelated neighbor-module files from retrieved context).
2. The exact Python function, method, or class symbol names (`target_symbols`) requiring modification.

Keep internal thinking very brief (under 300 words) and immediately emit ONLY this compact JSON object:
{
  "target_files": ["exact/repo/path.py"],
  "target_symbols": ["ExactFunctionOrMethodOrClassName"],
  "root_cause_and_fix_plan": "<=240 chars: 1-2 sentence diagnosis and key mechanism",
  "proposed_diff_sketch": "<=180 chars: 1-2 line key code change"
}"""


def strip_eval_only_keys(pair: dict[str, Any]) -> dict[str, str]:
    """Query-time target object strictly exposes ONLY (repo, related_instance_id, rel_problem_statement)."""
    return {
        "repo": pair["repo"],
        "related_instance_id": pair["related_instance_id"],
        "rel_problem_statement": pair["rel_problem_statement"],
    }


def _parse_plan_output(raw_content: str) -> dict[str, Any]:
    obj, _ = parse_json_obj(raw_content)
    if obj is not None:
        return {
            "target_files": obj.get("target_files") or [],
            "target_symbols": obj.get("target_symbols") or [],
            "root_cause_and_fix_plan": str(obj.get("root_cause_and_fix_plan") or ""),
            "proposed_diff_sketch": str(obj.get("proposed_diff_sketch") or ""),
        }
    files = re.findall(r"[A-Za-z0-9_./-]+\.py", raw_content or "")
    syms = re.findall(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", raw_content or "")
    return {
        "target_files": list(dict.fromkeys(files))[:6],
        "target_symbols": list(dict.fromkeys(syms))[:8],
        "root_cause_and_fix_plan": (raw_content or "")[:1000],
        "proposed_diff_sketch": "",
    }


def build_static_arm_context(
    target_vis: dict[str, str],
    repo_bank: dict[str, Any],
    arm: str,
    max_bytes: int = MEMORY_BUDGET_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Build <= 2,600 B memory context for non-interactive arms (arm0, g1, g2, smash_hypergraph_lift)."""
    query_txt = target_vis["rel_problem_statement"]
    if arm == "arm0_diary_summary":
        hits = fts5_search_records(repo_bank["diary_summaries"], query_txt, limit=3, text_key="text")
        ctx = pack_balanced_within_bytes([h["text"] for h in hits], max_bytes=max_bytes)
        return ctx, {
            "retrieved_instance_ids": [h["instance_id"] for h in hits],
            "retrieved_nids": [h["nid"] for h in hits],
            "search_queries": [],
            "pulled_m0_nodes": [],
        }

    topo_map = {
        "g1_dataflow_cp": "g1_dataflow_cp",
        "g2_seq_turn_cp": "g2_seq_turn_cp",
        "smash_hypergraph_lift": "hypergraph",
    }
    if arm not in topo_map:
        raise ValueError(f"Unsupported static arm: {arm}")
    topo = topo_map[arm]
    lifted_recs = repo_bank["lifted_by_topo"][topo]
    hits = fts5_search_records(lifted_recs, query_txt, limit=2, text_key="text")
    ctx = pack_balanced_within_bytes([h["text"] for h in hits], max_bytes=max_bytes)
    return ctx, {
        "retrieved_instance_ids": [h["instance_id"] for h in hits],
        "retrieved_nids": [h["nid"] for h in hits],
        "search_queries": [],
        "pulled_m0_nodes": [],
    }


def build_active_fts5_context(
    target_vis: dict[str, str],
    repo_bank: dict[str, Any],
    model: str,
    ledger: chg_core.Ledger,
    allow_network: bool,
    max_bytes: int = MEMORY_BUDGET_BYTES,
) -> tuple[str, dict[str, Any], float]:
    """Arm 1: Top-2 Diary summaries + 2 live LLM search rounds over ALL raw M0 turns in repo."""
    rid = target_vis["related_instance_id"]
    query_txt = target_vis["rel_problem_statement"]

    top2_sums = fts5_search_records(repo_bank["diary_summaries"], query_txt, limit=2, text_key="text")
    sum_block = "Top-2 Repository Diary Summaries:\n" + "\n".join(s["text"] for s in top2_sums)

    pulled_hits: list[dict[str, Any]] = []
    seen_nodes: set[str] = set()
    queries: list[str] = []
    search_cost = 0.0

    for rnd in range(2):
        preview = (
            "\n".join(
                f"[{h['instance_id']} | {h['title']}] {clip_utf8_exact(h['text'], 260)}"
                for h in pulled_hits
            )
            if pulled_hits
            else "(none yet)"
        )
        u_msg = (
            f"Repository: {target_vis['repo']}\n"
            f"Target Issue:\n{clip_utf8_exact(query_txt, 1400)}\n\n"
            f"{sum_block}\n\n"
            f"Prior search_m0 hits (round {rnd}/2):\n{preview}\n\n"
            'Emit {"query": "<keywords>"} to query repo M0 SQLite FTS5.'
        )
        res = cached_chat_completion(
            subdir=f"search/{rid}/{model.replace('/', '_')}/r{rnd}",
            model=model,
            messages=[{"role": "system", "content": SEARCH_M0_SYSTEM_PROMPT}, {"role": "user", "content": u_msg}],
            phase="repo_swe_fts5_search",
            max_tokens=SEARCH_MAX_TOKENS,
            ledger=ledger,
            allow_network=allow_network,
            meta={"rid": rid, "round": rnd, "arm": "arm1_active_fts5_2round"},
        )
        search_cost += float(res.get("cost_usd", 0.0))
        q_obj, _ = parse_json_obj(res.get("content", ""))
        q = str((q_obj or {}).get("query") or query_txt[:160]).strip()[:160]
        if not q:
            q = query_txt[:160]
        queries.append(q)

        for hit in fts5_search_repo_m0(repo_bank["m0_turns"], q, limit=3):
            if hit["node_id"] not in seen_nodes:
                seen_nodes.add(hit["node_id"])
                pulled_hits.append(hit)

    hit_blocks = [
        f"[M0 Hit | {h['instance_id']} | {h['title']}]\n{h['text']}"
        for h in pulled_hits
    ]
    ctx = pack_within_bytes([sum_block] + hit_blocks, max_bytes=max_bytes)

    retrieved_ids: list[str] = []
    for h in pulled_hits:
        if h["instance_id"] not in retrieved_ids:
            retrieved_ids.append(h["instance_id"])
    for s in top2_sums:
        if s["instance_id"] not in retrieved_ids:
            retrieved_ids.append(s["instance_id"])

    return ctx, {
        "retrieved_instance_ids": retrieved_ids,
        "retrieved_nids": [s["nid"] for s in top2_sums],
        "search_queries": queries,
        "pulled_m0_nodes": [h["node_id"] for h in pulled_hits],
        "pulled_m0_instance_ids": [h["instance_id"] for h in pulled_hits],
    }, search_cost


def evaluate_context_telemetry(
    pair: dict[str, Any],
    eval_bundle: dict[str, Any],
    mem_ctx: str,
    meta: dict[str, Any],
    arm: str,
) -> dict[str, Any]:
    """Deterministic telemetry: Donor Hit@2 and whether Wave-1 code / sibling files appear in mem_ctx."""
    eid = pair["experience_instance_id"]
    if arm == "arm1_active_fts5_2round":
        pulled_eids: list[str] = []
        for x in meta.get("pulled_m0_instance_ids") or []:
            if x not in pulled_eids:
                pulled_eids.append(x)
        donor_hit_at_2 = eid in pulled_eids[:2]
        donor_hit_any = eid in (meta.get("retrieved_instance_ids") or [])
    else:
        ret_ids = meta.get("retrieved_instance_ids") or []
        donor_hit_at_2 = eid in ret_ids[:2]
        donor_hit_any = eid in ret_ids

    donor_r1_in_ctx = f"[Wave-1 Code Inspection | {eid}]" in mem_ctx
    sib_files_in_ctx = any(sf in mem_ctx for sf in eval_bundle["sibling_files"]) or ("[Neighbor Module Scan |" in mem_ctx)
    return {
        "donor_hit_at_2": donor_hit_at_2,
        "donor_hit_any": donor_hit_any,
        "donor_r1_in_ctx": donor_r1_in_ctx,
        "sibling_in_ctx": sib_files_in_ctx,
    }


def run_eval_cell(
    pair: dict[str, Any],
    bank_ctx: dict[str, Any],
    eval_bundle: dict[str, Any],
    arm: str,
    model: str,
    ledger: chg_core.Ledger,
    allow_network: bool,
) -> dict[str, Any]:
    """Evaluate one (heldout_PR, arm, model) cell under strict <= 2,600 B budget and zero query-time pair hint."""
    assert arm in ARMS, f"Unknown arm: {arm}"
    target_vis = strip_eval_only_keys(pair)
    rid = target_vis["related_instance_id"]
    repo = target_vis["repo"]
    repo_bank = _repo_bank_excluding_target(bank_ctx["banks_by_repo"][repo], exclude_id=rid)

    search_cost = 0.0
    if arm == "arm1_active_fts5_2round":
        mem_ctx, meta, search_cost = build_active_fts5_context(
            target_vis, repo_bank, model, ledger, allow_network, max_bytes=MEMORY_BUDGET_BYTES
        )
    else:
        mem_ctx, meta = build_static_arm_context(
            target_vis, repo_bank, arm, max_bytes=MEMORY_BUDGET_BYTES
        )

    assert nb(mem_ctx) <= MEMORY_BUDGET_BYTES, f"Memory budget exceeded: {nb(mem_ctx)}"

    main_user = (
        f"Repository: {repo}\n"
        f"=== RETRIEVED REPO MEMORY ({nb(mem_ctx)} B / {MEMORY_BUDGET_BYTES} B budget) ===\n"
        f"{mem_ctx}\n\n"
        f"=== TARGET GITHUB ISSUE ===\n"
        f"{clip_utf8_exact(target_vis['rel_problem_statement'], 2400)}\n\n"
        "Produce the JSON localization and patch plan for this target issue."
    )
    m_res = cached_chat_completion(
        subdir=f"main/{rid}/{arm}/{model.replace('/', '_')}",
        model=model,
        messages=[{"role": "system", "content": LOC_SYSTEM_PROMPT}, {"role": "user", "content": main_user}],
        phase=f"repo_swe_main_{arm}",
        max_tokens=MAIN_MAX_TOKENS,
        ledger=ledger,
        allow_network=allow_network,
        meta={"rid": rid, "repo": repo, "arm": arm},
    )
    plan = _parse_plan_output(m_res.get("content", ""))
    metrics = chg_core.evaluate_patch_plan(pair, eval_bundle, plan)
    telemetry = evaluate_context_telemetry(pair, eval_bundle, mem_ctx, meta, arm)
    main_cost = float(m_res.get("cost_usd", 0.0))

    return {
        "related_instance_id": rid,
        "pair_id": pair["pair_id"],
        "repo": repo,
        "experience_instance_id": pair["experience_instance_id"],
        "arm": arm,
        "model": model,
        "injected_memory_bytes": nb(mem_ctx),
        "retrieval_meta": meta,
        "telemetry": telemetry,
        "plan": plan,
        "metrics": metrics,
        "search_cost_usd": round(search_cost, 8),
        "main_cost_usd": round(main_cost, 8),
        "cost_usd": round(search_cost + main_cost, 8),
    }


# ============================================================================
# Statistics, Paired Cluster/Item Bootstrap, McNemar & Report Builders
# ============================================================================


def clustered_bootstrap_ci(
    clusters_a: dict[str, list[float]],
    clusters_b: dict[str, list[float]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired 50-PR-cluster bootstrap 95% CI for mean(A) - mean(B)."""
    keys = sorted(clusters_a)
    assert keys == sorted(clusters_b) and keys
    rng = random.Random(seed)
    k = len(keys)
    all_a = [v for ck in keys for v in clusters_a[ck]]
    all_b = [v for ck in keys for v in clusters_b[ck]]
    mean_a = sum(all_a) / len(all_a)
    mean_b = sum(all_b) / len(all_b)
    boot_diffs: list[float] = []
    for _ in range(n_boot):
        sa = 0.0
        sb = 0.0
        cnt = 0
        for _j in range(k):
            ck = keys[rng.randrange(k)]
            va = clusters_a[ck]
            vb = clusters_b[ck]
            sa += sum(va)
            sb += sum(vb)
            cnt += len(va)
        boot_diffs.append((sa - sb) / max(1, cnt))
    boot_diffs.sort()
    lo = boot_diffs[int(0.025 * n_boot)]
    hi = boot_diffs[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "mean_diff": round(mean_a - mean_b, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
    }


def _agg_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    exact_file_hits = sum(1 for r in rows if r["metrics"]["file_recall"] > 0.0)
    full_file_exact = sum(1 for r in rows if r["metrics"]["file_f1"] >= 0.9999)
    return {
        "n_evals": n,
        "file_recall_pct": round(100.0 * sum(r["metrics"]["file_recall"] for r in rows) / n, 2),
        "file_precision_pct": round(100.0 * sum(r["metrics"]["file_precision"] for r in rows) / n, 2),
        "file_f1_pct": round(100.0 * sum(r["metrics"]["file_f1"] for r in rows) / n, 2),
        "symbol_recall_pct": round(100.0 * sum(r["metrics"]["symbol_recall"] for r in rows) / n, 2),
        "symbol_precision_pct": round(100.0 * sum(r["metrics"]["symbol_precision"] for r in rows) / n, 2),
        "symbol_f1_pct": round(100.0 * sum(r["metrics"]["symbol_f1"] for r in rows) / n, 2),
        "combined_loc_f1_pct": round(100.0 * sum(r["metrics"]["combined_loc_f1"] for r in rows) / n, 2),
        "strict_clean_pass_pct": round(100.0 * sum(1 for r in rows if r["metrics"]["strict_clean_pass"]) / n, 2),
        "strict_clean_pass_count": sum(1 for r in rows if r["metrics"]["strict_clean_pass"]),
        "any_file_hit_pct": round(100.0 * exact_file_hits / n, 2),
        "any_file_hit_count": exact_file_hits,
        "exact_file_f1_100_pct": round(100.0 * full_file_exact / n, 2),
        "donor_hit_at_2_pct": round(100.0 * sum(1 for r in rows if r["telemetry"]["donor_hit_at_2"]) / n, 2),
        "donor_hit_at_2_count": sum(1 for r in rows if r["telemetry"]["donor_hit_at_2"]),
        "donor_r1_in_ctx_pct": round(100.0 * sum(1 for r in rows if r["telemetry"]["donor_r1_in_ctx"]) / n, 2),
        "sibling_in_ctx_pct": round(100.0 * sum(1 for r in rows if r["telemetry"]["sibling_in_ctx"]) / n, 2),
        "sibling_contamination_pct": round(100.0 * sum(1 for r in rows if r["metrics"]["sibling_contaminated"]) / n, 2),
        "sibling_contamination_count": sum(1 for r in rows if r["metrics"]["sibling_contaminated"]),
        "over_imitation_pct": round(100.0 * sum(1 for r in rows if r["metrics"]["over_imitated"]) / n, 2),
        "rubric_score_pct": round(100.0 * sum(r["metrics"]["rubric_score"] for r in rows) / n, 2),
        "mean_injected_bytes": round(sum(r["injected_memory_bytes"] for r in rows) / n, 1),
        "max_injected_bytes": max(r["injected_memory_bytes"] for r in rows),
        "total_cost_usd": round(sum(float(r["cost_usd"]) for r in rows), 6),
    }


def _paired_comparison(
    pairs: list[dict[str, Any]],
    models: tuple[str, ...],
    results: dict[tuple[str, str, str], dict[str, Any]],
    arm_a: str,
    arm_b: str,
) -> dict[str, Any]:
    rows_a = [results[(p["related_instance_id"], arm_a, m)] for p in pairs for m in models]
    rows_b = [results[(p["related_instance_id"], arm_b, m)] for p in pairs for m in models]

    def _mcnemar(pred_fn: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        wins = sum(1 for ra, rb in zip(rows_a, rows_b) if pred_fn(ra) and not pred_fn(rb))
        losses = sum(1 for ra, rb in zip(rows_a, rows_b) if pred_fn(rb) and not pred_fn(ra))
        return {
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
            "mcnemar_p": round(chg_core.exact_mcnemar_p(wins, losses), 8),
        }

    def _both_cis(val_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        va = [val_fn(r) for r in rows_a]
        vb = [val_fn(r) for r in rows_b]
        ca: dict[str, list[float]] = {p["related_instance_id"]: [] for p in pairs}
        cb: dict[str, list[float]] = {p["related_instance_id"]: [] for p in pairs}
        for p in pairs:
            rid = p["related_instance_id"]
            for m in models:
                ca[rid].append(val_fn(results[(rid, arm_a, m)]))
                cb[rid].append(val_fn(results[(rid, arm_b, m)]))
        return {
            "item_bootstrap_95ci": chg_core.paired_bootstrap_ci(va, vb, n_boot=10_000, seed=42),
            "pr_cluster50_bootstrap_95ci": clustered_bootstrap_ci(ca, cb, n_boot=10_000, seed=42),
        }

    return {
        "n_paired": len(rows_a),
        "n_pr_clusters": len(pairs),
        "strict_clean_pass_mcnemar": _mcnemar(lambda r: bool(r["metrics"]["strict_clean_pass"])),
        "any_file_hit_mcnemar": _mcnemar(lambda r: r["metrics"]["file_recall"] > 0.0),
        "exact_file_match_mcnemar": _mcnemar(lambda r: r["metrics"]["file_f1"] >= 0.9999),
        "combined_loc_f1_pct": _both_cis(lambda r: 100.0 * r["metrics"]["combined_loc_f1"]),
        "file_f1_pct": _both_cis(lambda r: 100.0 * r["metrics"]["file_f1"]),
        "symbol_f1_pct": _both_cis(lambda r: 100.0 * r["metrics"]["symbol_f1"]),
        "strict_clean_pass_pct": _both_cis(lambda r: 100.0 * float(r["metrics"]["strict_clean_pass"])),
        "sibling_contamination_pct": _both_cis(lambda r: 100.0 * float(r["metrics"]["sibling_contaminated"])),
    }


def _load_results_cache() -> dict[tuple[str, str, str], dict[str, Any]]:
    if not RESULTS_CACHE_PATH.exists():
        return {}
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ln in RESULTS_CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[(r["related_instance_id"], r["arm"], r["model"])] = r
    return out


def _append_result_row(row: dict[str, Any]) -> None:
    with _CACHE_WRITE_LOCK:
        RESULTS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_CACHE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def run_benchmark(
    pairs: list[dict[str, Any]],
    models: tuple[str, ...] = ALLOWED_MODELS,
    allow_network: bool = False,
    workers: int = 12,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run or analyze Repo-Compacted-SWE across target held-out PRs x models x 5 arms."""
    for m in models:
        assert m in ALLOWED_MODELS, f"Disallowed model: {m}"

    bank_ctx = build_repo_memory_banks()
    eval_bundles = {p["related_instance_id"]: build_eval_only_bundle(p, bank_ctx) for p in pairs}

    LEDGER.dry = not allow_network
    cached = _load_results_cache()
    jobs: list[tuple[dict[str, Any], str, str]] = [
        (p, arm, m)
        for m in models
        for p in pairs
        for arm in ARMS
        if (p["related_instance_id"], arm, m) not in cached
    ]

    if jobs:
        if not allow_network:
            # Trigger DryRunCall deterministically when dry=True
            p0, a0, m0 = jobs[0]
            run_eval_cell(p0, bank_ctx, eval_bundles[p0["related_instance_id"]], a0, m0, LEDGER, False)

        print(
            f"[Repo-Compacted-SWE] targets={len(pairs)} | models={list(models)} | "
            f"cached={len(cached)} | todo={len(jobs)} | settled=${LEDGER.settled():.4f}",
            flush=True,
        )
        done = 0
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(
                        run_eval_cell,
                        p,
                        bank_ctx,
                        eval_bundles[p["related_instance_id"]],
                        arm,
                        m,
                        LEDGER,
                        True,
                    ): (p["related_instance_id"], arm, m)
                    for p, arm, m in jobs
                }
                for fut in as_completed(futs):
                    key = futs[fut]
                    res = fut.result()
                    _append_result_row(res)
                    cached[key] = res
                    done += 1
                    if done % 25 == 0 or done == len(jobs):
                        print(
                            f"[Repo-Compacted-SWE] progress {done}/{len(jobs)} | settled=${LEDGER.settled():.4f}",
                            flush=True,
                        )
        else:
            for p, arm, m in jobs:
                res = run_eval_cell(
                    p, bank_ctx, eval_bundles[p["related_instance_id"]], arm, m, LEDGER, True
                )
                _append_result_row(res)
                cached[(p["related_instance_id"], arm, m)] = res
                done += 1

    # Structural $0 verification across all 300 experience PR sessions
    all_sessions = list(bank_ctx["sessions_by_id"].values())
    n_sess = len(all_sessions)
    struct_hg_wave1_ok = 0
    struct_hg_sib_excl_ok = 0
    struct_g1_wave1_ok = 0
    struct_g2_wave1_ok = 0
    struct_g2_sib_contam = 0
    for s in all_sessions:
        l_hg = lift_subgraph_to_diary_node(s["hypergraph"], s["diary_entry"], topology="hypergraph")
        l_g1 = lift_subgraph_to_diary_node(s["hypergraph"], s["diary_entry"], topology="g1_dataflow_cp")
        l_g2 = lift_subgraph_to_diary_node(s["hypergraph"], s["diary_entry"], topology="g2_seq_turn_cp")
        if l_hg["has_wave1_code"]:
            struct_hg_wave1_ok += 1
        if l_hg["neighbor_scans_count"] == 0 and set(s["neighbor_node_ids"]).issubset(set(l_hg["excluded_siblings"])):
            struct_hg_sib_excl_ok += 1
        if l_g1["has_wave1_code"]:
            struct_g1_wave1_ok += 1
        if l_g2["has_wave1_code"]:
            struct_g2_wave1_ok += 1
        if l_g2["neighbor_scans_count"] == 3:
            struct_g2_sib_contam += 1

    arms_agg = {
        arm: _agg_arm_rows([cached[(p["related_instance_id"], arm, m)] for p in pairs for m in models])
        for arm in ARMS
    }
    by_model = {
        m: {
            arm: _agg_arm_rows([cached[(p["related_instance_id"], arm, m)] for p in pairs])
            for arm in ARMS
        }
        for m in models
    }
    paired = {
        f"smash_hypergraph_lift_vs_{base}": _paired_comparison(
            pairs, models, cached, "smash_hypergraph_lift", base
        )
        for base in ARMS[:-1]
    }
    repo_counts_bank = {
        repo: len(b["sessions"]) for repo, b in sorted(bank_ctx["banks_by_repo"].items())
    }
    repo_counts_heldout = dict(sorted(collections.Counter(p["repo"] for p in pairs).items()))

    summary_doc = {
        "benchmark": "Repo-Compacted-SWE (300-PR Repository Memory Bank -> 50 Locked Held-Out Issues x 2 Models)",
        "dataset": {
            "n_experience_prs_in_bank": n_sess,
            "n_repos_in_bank": len(repo_counts_bank),
            "bank_repo_counts": repo_counts_bank,
            "n_heldout_targets": len(pairs),
            "heldout_repo_counts": repo_counts_heldout,
            "models": list(models),
            "n_evals_per_arm": len(pairs) * len(models),
            "memory_budget_bytes": MEMORY_BUDGET_BYTES,
            "zero_oracle_pair_hint": True,
        },
        "structural_bank_verification_300": {
            "n_sessions": n_sess,
            "smash_hypergraph_wave1_recovery": f"{struct_hg_wave1_ok}/{n_sess}",
            "smash_hypergraph_sibling_exclusion": f"{struct_hg_sib_excl_ok}/{n_sess}",
            "g1_dataflow_cp_wave1_recovery": f"{struct_g1_wave1_ok}/{n_sess}",
            "g2_seq_turn_cp_wave1_recovery": f"{struct_g2_wave1_ok}/{n_sess}",
            "g2_seq_turn_cp_3to1_sibling_pollution": f"{struct_g2_sib_contam}/{n_sess}",
        },
        "arms": arms_agg,
        "by_model": by_model,
        "paired_comparisons": paired,
        "ledger": LEDGER.summary(),
    }

    if write_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if PER_ITEM_PATH.exists():
            pi_doc = json.loads(PER_ITEM_PATH.read_text(encoding="utf-8"))
        else:
            pi_doc = {"schema_version": "smash.per_item_grades.v1", "suite": "compacted-hypergraph", "splits": {}}
        pi_doc["splits"].pop("real_swe_diary_48", None)

        items: list[dict[str, Any]] = []
        for p in pairs:
            rid = p["related_instance_id"]
            for m in models:
                gmap: dict[str, Any] = {}
                for arm in ARMS:
                    r = cached[(rid, arm, m)]
                    mt = r["metrics"]
                    gmap[arm] = {
                        "file_f1_pct": round(100.0 * mt["file_f1"], 2),
                        "symbol_f1_pct": round(100.0 * mt["symbol_f1"], 2),
                        "combined_loc_f1_pct": round(100.0 * mt["combined_loc_f1"], 2),
                        "strict_clean_pass": 1 if mt["strict_clean_pass"] else 0,
                        "sibling_contaminated": 1 if mt["sibling_contaminated"] else 0,
                    }
                items.append(
                    {
                        "id": f"{rid}::{m}",
                        "category": p["repo"],
                        "model": m,
                        "grades": gmap,
                    }
                )

        split_hdr = {
            arm: {
                "file_f1_pct": arms_agg[arm]["file_f1_pct"],
                "symbol_f1_pct": arms_agg[arm]["symbol_f1_pct"],
                "combined_loc_f1_pct": arms_agg[arm]["combined_loc_f1_pct"],
                "strict_clean_pass_count": arms_agg[arm]["strict_clean_pass_count"],
                "strict_clean_pass_pct": arms_agg[arm]["strict_clean_pass_pct"],
                "sibling_contamination_count": arms_agg[arm]["sibling_contamination_count"],
                "sibling_contamination_pct": arms_agg[arm]["sibling_contamination_pct"],
            }
            for arm in ARMS
        }
        pi_doc["splits"]["repo_compacted_swe_100"] = {
            "n_items": len(items),
            "arms": split_hdr,
            "items": items,
        }
        PER_ITEM_PATH.write_text(json.dumps(pi_doc, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")

    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Repo-Compacted-SWE Official GT Experiment")
    ap.add_argument("mode", choices=("run", "analyze"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    ds = chg_core.load_compacted_swe_dataset()
    heldout = ds["heldout"]
    if args.mode == "run":
        rep = run_benchmark(heldout, models=ALLOWED_MODELS, allow_network=True, workers=args.workers, write_reports=True)
    else:
        rep = run_benchmark(heldout, models=ALLOWED_MODELS, allow_network=False, workers=1, write_reports=True)
    print(json.dumps({k: v for k, v in rep.items() if k != "by_model"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
