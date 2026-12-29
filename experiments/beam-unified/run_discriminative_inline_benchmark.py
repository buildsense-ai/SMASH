#!/usr/bin/env python3
"""Live BEAM 60-probe paired A/B benchmark for Issue #43 discriminative 16 KiB inline core & supplement compaction.

Evaluates 5 paired arms head-to-head on the exact 60-probe stratified held-out BEAM slice
(`100K / 500K / 1M`, 20 probes/scale, 2 probes/category/scale across all 10 categories, fixed seed
20261209) using deterministic `catsco/deepseek-flash` (`T=0`) as both reader and official BEAM judge:

  1. `1_no_d_m0_fts5`                           : Bare M0-FTS5 search ($0 write, 0 D-Graph)
  2. `2_full_llm_dgraph_96k_inline`             : Uncompacted D_llm with 96 kB inline descriptive L1 (~53.6 kB Step-0)
  3. `3_discriminative_16k_inline_llm_d_search` : [OPTIMAL PRODUCTION POLICY] Issue #43 <=16 KiB High-SNR Core (0% inline
                                                  L1 dump + anchor-union supplement compaction `max_supplements=2` +
                                                  clean on-demand D_llm search; zero Step-0 M0/DET_CUE padding)
  4. `4_discriminative_16k_inline_det_d_search` : Issue #43 <=16 KiB High-SNR Core on $0 write-time deterministic D_det
  5. `5_harness_guided_dual_seed_even_hop_16k`  : Step-0 backfill ablation (adds $0 D_det cues + char-3gram + <16 KiB M0
                                                  padding at Step-0; rescues 500K/MSR/TR bridges but induces premature
                                                  tool stopping & abstention likelihood-ratio dilution vs Arm 3)

Defaults to `$0` offline verification of committed `reports/discriminative_inline_benchmark_summary.json`;
pass `--live` to execute against local Magpie (`http://127.0.0.1:3425/v1/chat/completions`, hard cap $1.80).
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import datetime as dt
import importlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
from typing import Callable, Iterable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UC = importlib.import_module("experiments.beam-unified.unified_core")
UP = importlib.import_module("experiments.beam-unified.unified_pull")
BES = importlib.import_module("experiments.beam-unified.beam_eval_shared")
WB = importlib.import_module("experiments.beam-watchdog.watchdog_branch")
RDA = importlib.import_module("experiments.beam-unified.run_dgraph_ablation")
RDV = importlib.import_module("experiments.beam-unified.run_det_vs_llm_spine")
PMS = importlib.import_module("experiments.beam-unified.paged_m0_search")

RUN_DIR = BES.RUN_DIR
LEDGER_PATH = RUN_DIR / "ledger_discriminative_inline.jsonl"
CACHE_DIR = RUN_DIR / "cache_discriminative_inline"
LOCK_PATH = CACHE_DIR / "ledger.lock"
SUMMARY_OUT = HERE / "reports" / "discriminative_inline_benchmark_summary.json"

HARD_CAP_USD = 5.00
WORKERS = 12
SEED = 20261209
READER_MODEL = BES.DS
OPTIMAL_PRODUCTION_ARM = "3_discriminative_16k_inline_llm_d_search"


def make_ds_reader_body(messages: list[dict], max_tokens: int = 4096) -> dict:
    return {
        "model": READER_MODEL,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }


def _edge_endpoints(e: dict) -> tuple[str, str]:
    src = str(e.get("source_nid") or e.get("src") or "")
    dst = str(e.get("target_nid") or e.get("dst") or "")
    return src, dst


def _set_edge_endpoints(e: dict, src: str, dst: str) -> dict:
    cp = dict(e)
    if "source_nid" in cp or "target_nid" in cp:
        cp["source_nid"] = src
        cp["target_nid"] = dst
    if "src" in cp or "dst" in cp:
        cp["src"] = src
        cp["dst"] = dst
    return cp


def _node_turns(n: dict) -> list[int]:
    raw = n.get("turn_indices") if "turn_indices" in n else n.get("turns")
    return [int(x) for x in (raw or [])]


def compact_diary_supplements(diary: dict, max_supplements: int = 2) -> tuple[dict, dict]:
    """Fold active `supplements` trees exceeding `max_supplements` while preserving 100% of turn & source anchors."""
    nodes = [copy.deepcopy(n) for n in (diary.get("nodes") or [])]
    edges = [copy.deepcopy(e) for e in (diary.get("edges") or [])]
    by_nid = {str(n["nid"]): n for n in nodes}

    anchor_turns_before = sorted({t for n in nodes for t in _node_turns(n)})

    corrected_targets: set[str] = set()
    for e in edges:
        if e.get("kind") == "corrects":
            _, dst = _edge_endpoints(e)
            if dst:
                corrected_targets.add(dst)

    compacted_clusters = 0
    folded_nodes_total = 0

    while True:
        incoming_sup: dict[str, list[str]] = collections.defaultdict(list)
        outgoing_sup: set[str] = set()
        for e in edges:
            if e.get("kind") != "supplements":
                continue
            src, dst = _edge_endpoints(e)
            if src in by_nid and dst in by_nid and src != dst and dst not in corrected_targets:
                incoming_sup[dst].append(src)
                outgoing_sup.add(src)

        roots = [str(n["nid"]) for n in nodes if str(n["nid"]) in incoming_sup and str(n["nid"]) not in outgoing_sup]
        did_fold = False
        for root_id in roots:
            cluster = {root_id}
            q = [root_id]
            while q:
                cur = q.pop(0)
                for sup_id in incoming_sup.get(cur, []):
                    if sup_id not in cluster:
                        cluster.add(sup_id)
                        q.append(sup_id)

            if len(cluster) - 1 <= max_supplements:
                continue

            ordered = [n for n in nodes if str(n["nid"]) in cluster]
            root_node = copy.deepcopy(by_nid[root_id])

            union_turns: list[int] = []
            seen_t: set[int] = set()
            union_tags: list[str] = []
            seen_tag: set[str] = set()
            union_anchors: list[dict] = []
            seen_anc: set[str] = set()
            union_spans: list[dict] = []
            seen_span: set[str] = set()
            qualifiers: list[str] = []

            for fn in ordered:
                for t in _node_turns(fn):
                    if t not in seen_t:
                        seen_t.add(t)
                        union_turns.append(t)
                for tg in (fn.get("tags") or []):
                    if tg not in seen_tag:
                        seen_tag.add(tg)
                        union_tags.append(tg)
                for anc in (fn.get("source_anchors") or []):
                    ak = json.dumps(anc, sort_keys=True)
                    if ak not in seen_anc:
                        seen_anc.add(ak)
                        union_anchors.append(anc)
                for sp in (fn.get("source_spans") or []):
                    sk = json.dumps(sp, sort_keys=True)
                    if sk not in seen_span:
                        seen_span.add(sk)
                        union_spans.append(sp)
                if str(fn["nid"]) != root_id:
                    short = str(fn.get("title") or fn.get("text") or "").strip()
                    if short:
                        qualifiers.append(short[:120])

            if "turn_indices" in root_node:
                root_node["turn_indices"] = sorted(union_turns)
            if "turns" in root_node or "turn_indices" not in root_node:
                root_node["turns"] = sorted(union_turns)
            if union_tags:
                root_node["tags"] = union_tags
            if union_anchors:
                root_node["source_anchors"] = union_anchors
            if union_spans:
                root_node["source_spans"] = union_spans
            if qualifiers:
                base_txt = str(root_node.get("text") or "").rstrip()
                qual_str = " [Compacted conditions: " + "; ".join(qualifiers[:6]) + "]"
                root_node["text"] = (base_txt + qual_str)[:1200]

            folded_others = cluster - {root_id}
            next_nodes: list[dict] = []
            for n in nodes:
                nid = str(n["nid"])
                if nid == root_id:
                    next_nodes.append(root_node)
                elif nid in folded_others:
                    continue
                else:
                    next_nodes.append(n)

            next_edges: list[dict] = []
            seen_ekey: set[tuple[str, str, str]] = set()
            for e in edges:
                src, dst = _edge_endpoints(e)
                if src in cluster and dst in cluster:
                    continue
                nsrc = root_id if src in cluster else src
                ndst = root_id if dst in cluster else dst
                if nsrc == ndst:
                    continue
                ekey = (str(e.get("kind")), nsrc, ndst)
                if ekey in seen_ekey:
                    continue
                seen_ekey.add(ekey)
                next_edges.append(_set_edge_endpoints(e, nsrc, ndst))

            nodes = next_nodes
            edges = next_edges
            by_nid = {str(n["nid"]): n for n in nodes}
            compacted_clusters += 1
            folded_nodes_total += len(cluster)
            did_fold = True
            break

        if not did_fold:
            break

    anchor_turns_after = sorted({t for n in nodes for t in _node_turns(n)})
    out_diary = {**diary, "nodes": nodes, "edges": edges}
    return out_diary, {
        "nodes_before": len(diary.get("nodes") or []),
        "nodes_after": len(nodes),
        "compacted_clusters": compacted_clusters,
        "folded_nodes": folded_nodes_total,
        "anchor_turns_before": len(anchor_turns_before),
        "anchor_turns_after": len(anchor_turns_after),
    }


_WORD_TOK_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "which", "who", "how", "did", "does", "was", "were", "are", "have", "has",
    "had", "about", "into", "your", "you", "their", "they", "them", "been", "would",
    "could", "should", "can", "will", "any", "all", "our", "out", "not", "but",
})


def _word_and_trigram_features(text: str) -> tuple[set[str], set[str]]:
    words = {w.lower() for w in _WORD_TOK_RE.findall(text or "") if w.lower() not in _STOPWORDS}
    norm = re.sub(r"[^a-z0-9]+", "", (text or "").lower())
    trigrams = {norm[i : i + 3] for i in range(max(0, len(norm) - 2))} if len(norm) >= 3 else set()
    return words, trigrams


def _dual_view_idf_scores(query: str, doc_texts: list[str]) -> list[float]:
    """IDF-weighted lexical overlap on word tokens + character 3-grams ($0, 0 embeddings)."""
    n_docs = len(doc_texts)
    if n_docs == 0:
        return []
    q_words, q_tris = _word_and_trigram_features(query)
    if not q_words and not q_tris:
        return [0.0] * n_docs

    doc_feats = [_word_and_trigram_features(t) for t in doc_texts]
    df_w: dict[str, int] = {w: 0 for w in q_words}
    df_g: dict[str, int] = {g: 0 for g in q_tris}
    for dw, dg in doc_feats:
        for w in q_words & dw:
            df_w[w] += 1
        for g in q_tris & dg:
            df_g[g] += 1

    idf_w = {w: math.log((n_docs + 1.0) / (df_w[w] + 0.5)) for w in q_words}
    idf_g = {g: math.log((n_docs + 1.0) / (df_g[g] + 0.5)) for g in q_tris}
    max_w = sum(idf_w.values()) or 1.0
    max_g = sum(idf_g.values()) or 1.0

    scores: list[float] = []
    for dw, dg in doc_feats:
        sw = sum(idf_w[w] for w in (q_words & dw)) / max_w if q_words else 0.0
        sg = sum(idf_g[g] for g in (q_tris & dg)) / max_g if q_tris else 0.0
        scores.append(0.65 * sw + 0.35 * sg)
    return scores


def select_even_hop_diverse_spine_nodes(
    question: str,
    nodes: list[dict],
    edges: list[dict],
    *,
    max_edges: int = 12,
    hops: int = 2,
    max_per_batch: int = 2,
    min_density: float = 0.15,
) -> list[str]:
    """Select per-session diverse D nodes using evenly-split hop budgets ceil(B_E*(j+1)/H) + backfill."""
    if not nodes or max_edges <= 0:
        return []
    hops = max(1, hops)
    caps = [(max_edges * (j + 1) + hops - 1) // hops for j in range(hops)]

    by_nid = {str(n["nid"]): n for n in nodes}
    nid_list = [str(n["nid"]) for n in nodes]
    doc_texts = [
        f"{n.get('title', '')} {n.get('text', '')} {' '.join(n.get('tags') or [])}"
        for n in nodes
    ]
    raw_scores = _dual_view_idf_scores(question, doc_texts)
    score_by_nid = {nid: sc for nid, sc in zip(nid_list, raw_scores)}

    ranked_nids = sorted(
        nid_list,
        key=lambda nid: (-score_by_nid[nid], int(by_nid[nid].get("batch_num") or 0), nid),
    )

    chosen: list[str] = []
    chosen_set: set[str] = set()
    batch_counts: dict[int, int] = collections.defaultdict(int)

    def try_admit(nid: str) -> bool:
        if nid in chosen_set or nid not in by_nid:
            return False
        b = int(by_nid[nid].get("batch_num") or 0)
        if batch_counts[b] >= max_per_batch:
            return False
        chosen.append(nid)
        chosen_set.add(nid)
        batch_counts[b] += 1
        return True

    # Hop 0: seed cues capped at caps[0] so hop 0 never starves multi-hop bridge slots
    hop0_cap = caps[0]
    for nid in ranked_nids:
        if len(chosen) >= hop0_cap:
            break
        if score_by_nid[nid] <= 0.0:
            break
        try_admit(nid)

    # Build undirected / traversal adjacency across explicit edges + shared rare entity tags
    adj: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    valid_edge_cnt = 0
    for e in edges:
        kind = str(e.get("kind") or "")
        if kind == "corrects":
            continue
        src, dst = _edge_endpoints(e)
        if src in by_nid and dst in by_nid and src != dst:
            w = 1.0 if kind == "requires" else 0.85
            adj[src].append((dst, w))
            adj[dst].append((src, w))
            valid_edge_cnt += 1

    distinct_batches = max(1, len({int(n.get("batch_num") or 0) for n in nodes}))
    passes_density = (valid_edge_cnt / distinct_batches) >= min_density or valid_edge_cnt > 0

    frontier = list(chosen)
    activation = {nid: max(0.05, score_by_nid[nid]) for nid in chosen}

    if passes_density and hops >= 2 and frontier:
        for hop_idx in range(1, hops):
            hop_cap = caps[hop_idx]
            candidates: list[tuple[float, str]] = []
            for u in frontier:
                ub = int(by_nid[u].get("batch_num") or 0)
                for v, w in adj.get(u, []):
                    if v in chosen_set:
                        continue
                    vb = int(by_nid[v].get("batch_num") or 0)
                    cross_batch_bonus = 0.20 if vb != ub else 0.0
                    act_v = 0.5 * (activation.get(u, 0.05) + score_by_nid.get(v, 0.0)) * w + cross_batch_bonus
                    candidates.append((act_v, v))
            candidates.sort(key=lambda x: (-x[0], x[1]))
            next_frontier: list[str] = []
            for act_v, v in candidates:
                if len(chosen) >= hop_cap:
                    break
                if try_admit(v):
                    activation[v] = act_v
                    next_frontier.append(v)
            frontier = next_frontier
            if not frontier:
                break

    # Backfill any remaining slots from per-batch-diverse similarity ranking
    for nid in ranked_nids:
        if len(chosen) >= max_edges:
            break
        if score_by_nid[nid] <= 0.0:
            break
        try_admit(nid)

    return chosen


class HarnessGuidedDiscriminativeRuntime(RDA.ConfigurableDGraphRuntime):
    """#43 <=16 KiB inline core enhanced with dual-seed (D_llm + $0 D_det), even-split 2-hop, per-session diversity, and M0 backfill."""

    def __init__(self, conv: dict, comp_llm_diary: dict, comp_det_diary: dict):
        super().__init__(conv, comp_llm_diary, include_pins=True, l1_inline_budget=0)
        self.det_nodes = list(comp_det_diary.get("nodes") or [])
        self._last_bridge_turns: list[int] = []
        self._spine_cache: dict[str, tuple[str, list[str]]] = {}

    def spine_frame(self, question: str) -> tuple[str, list[str]]:
        q_key = str(question)
        if q_key in self._spine_cache:
            return self._spine_cache[q_key]
        chosen_nids = select_even_hop_diverse_spine_nodes(
            question=question,
            nodes=self.nodes,
            edges=self.edges,
            max_edges=10,
            hops=2,
            max_per_batch=2,
        )
        top_pref_idx = self._query_diary_fts(question, limit=UP.SPINE_FRAME_PREF, only_pref=True)
        for idx in top_pref_idx:
            nid = str(self.nodes[idx]["nid"])
            if nid not in chosen_nids:
                chosen_nids.append(nid)

        idx_by_nid = {str(n["nid"]): i for i, n in enumerate(self.nodes)}
        chosen_indices = sorted(
            [idx_by_nid[nid] for nid in chosen_nids if nid in idx_by_nid],
            key=lambda i: (int(self.nodes[i].get("batch_num") or 0), i),
        )
        lines = [self._fmt_l1_spine_line(self.nodes[i]) for i in chosen_indices]
        covered_batches = {int(self.nodes[i].get("batch_num") or 0) for i in chosen_indices}

        bridge_turns: list[int] = []
        for i in chosen_indices:
            for t in _node_turns(self.nodes[i]):
                if 0 <= t < len(self.turns) and t not in bridge_turns:
                    bridge_turns.append(t)

        # Dual-seed supplement: add up to 4 high-IDF $0 D_det entity cues from uncovered sessions
        if self.det_nodes:
            det_texts = [f"{n.get('title', '')} {n.get('text', '')}" for n in self.det_nodes]
            det_scores = _dual_view_idf_scores(question, det_texts)
            det_ranked = sorted(
                range(len(self.det_nodes)),
                key=lambda i: (-det_scores[i], int(self.det_nodes[i].get("batch_num") or 0)),
            )
            added_det = 0
            for idx in det_ranked:
                if added_det >= 4 or det_scores[idx] <= 0.05:
                    break
                dn = self.det_nodes[idx]
                b = int(dn.get("batch_num") or 0)
                if b in covered_batches:
                    continue
                covered_batches.add(b)
                t_list = _node_turns(dn)
                for t in t_list[:2]:
                    if 0 <= t < len(self.turns) and t not in bridge_turns:
                        bridge_turns.append(t)
                t_str = ",".join(str(t) for t in t_list[:4])
                short_txt = str(dn.get("title") or dn.get("text") or "").replace("\n", " ")[:150]
                lines.append(f"  [DET_CUE B{b} turns={t_str}] {short_txt}")
                added_det += 1

        self._last_bridge_turns = bridge_turns
        hdr = (
            f"=== SPINE FRAME ({len(lines)} session-diverse even-hop D & DET_CUE entries across "
            f"{len(self.batch_nums)} sessions; call scan_d_all or search_m0 for exhaustive search) ==="
        )
        res = (
            hdr + "\n" + ("\n".join(lines) if lines else "(no matching Diary entries)"),
            [str(self.nodes[i]["nid"]) for i in chosen_indices],
        )
        self._spine_cache[q_key] = res
        return res

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        """Preserve corpus-wide FTS5+IDF RRF ranking & chronology; backfill diverse bridge/M0 turns only when Step-0 < 16 KiB."""
        self.spine_frame(question)
        asst_q = bool(UP.YOU_ASST_RE.search(str(question)))
        scope = "all" if asst_q else "user"

        fixed_bytes = (
            (UC.nb(self.conv_block) if (self.include_pins and self.conv_block) else 0)
            + UC.nb(self.spine)
            + UC.nb(self.spine_frame(question)[0])
        )
        # Only expand beyond default FRAME_K when Step-0 has spare budget under the 16 KiB inline target
        spare_bytes = max(0, 16_384 - fixed_bytes)
        extra_slots = min(4, spare_bytes // 650)
        if extra_slots <= 0:
            return super().question_frame(question)

        base_hits = self.rank_m0(str(question), scope=scope, limit=UP.FRAME_K)
        extended_pool = self.rank_m0(str(question), scope=scope, limit=UP.FRAME_K + 10)
        chosen = list(base_hits)
        batch_counts: dict[int, int] = collections.defaultdict(int)
        for ti in chosen:
            b = int(self.turns[ti].get("batch_num") or self.turns[ti].get("batch") or 0)
            if b:
                batch_counts[b] += 1

        # Backfill spare slots with session-diverse 2-hop bridge turns and next corpus-IDF hits
        for ti in list(self._last_bridge_turns) + extended_pool:
            if len(chosen) >= UP.FRAME_K + extra_slots:
                break
            if not (0 <= ti < len(self.turns)) or ti in chosen:
                continue
            b = int(self.turns[ti].get("batch_num") or self.turns[ti].get("batch") or 0)
            if b and batch_counts[b] >= 2:
                continue
            if b:
                batch_counts[b] += 1
            chosen.append(ti)

        blocks = [
            f"{UP.turn_head(self.turns[ti])}\nUser: "
            f"{UP.center_clip(' '.join(UC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, 150 if asst_q else UP.FRAME_SNIP)}"
            + (
                f"\nAssistant: {UP.center_clip(' '.join(self.turns[ti]['asst_text'].split()), question, 200)}"
                if asst_q and self.turns[ti]["asst_text"]
                else ""
            )
            for ti in chosen
        ]
        hdr = (
            "User+Assistant turns matching this 'you' question"
            if asst_q
            else "user turns matching the question's own words"
        )
        return (
            f"=== QUESTION FRAME (top {len(chosen)} session-diverse {hdr}; previews clipped) ===\n"
            + ("\n\n".join(blocks) if blocks else "(no turn matches the question's words)")
        ), chosen


_DEFAULT_ALLOWED_CLOSURE_VIEWS = frozenset({
    "v_visible_m0",
    "v_visible_e",
    "v_active_d",
    "v_d_observations",
})
_MAX_CLOSURE_SQL_PAREN_DEPTH = 64
_FORBIDDEN_SQL_KEYWORDS = frozenset({
    "insert", "update", "delete", "drop", "alter", "create",
    "attach", "detach", "pragma", "vacuum", "reindex",
    "begin", "commit", "rollback", "savepoint", "release", "transaction",
    "load_extension", "grant", "revoke", "truncate", "copy",
    "call", "do", "execute", "prepare", "deallocate",
    "set", "reset", "show", "explain", "analyze", "lock",
    "into", "merge", "returning", "values", "uescape",
    "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export", "readfile", "writefile",
})
_SELECT_CLAUSE_BOUNDARIES = frozenset({
    "from", "where", "group", "having", "window", "order",
    "limit", "offset", "fetch", "for", "union", "intersect", "except",
    "select", "with", "join", "inner", "cross", "natural", "outer",
    "on", "using", "lateral",
})
_SQL_RESERVED_TABLE_ALIAS = frozenset({
    "from", "where", "group", "having", "window", "order",
    "limit", "offset", "fetch", "for", "union", "intersect", "except",
    "select", "with", "join", "inner", "left", "right", "full",
    "cross", "natural", "outer", "on", "using", "lateral", "as", "into",
})
_OBS_QTY_RE = re.compile(
    r"(?:\$\s?\d[\d,]*(?:\.\d+)?)"
    r"|(?:\b(?:size|sizes|ordered|paid|fee|fees|dose|mg|kg|lbs|in|inches|hours|days|weeks|months|years|items|cupcakes|tasks|users|subscribers)\s*(?:of|:|=|is|was)?\s*\d[\d,]*(?:\.\d+)?)"
    r"|(?:\b\d[\d,]*(?:\.\d+)?\s*(?:%|TRY|USD|EUR|GBP|mg|kg|lbs|in|inches|cupcakes|items|users|subscribers|hours|days|months|years)\b)",
    re.I,
)
_NUM_PARSE_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_EXHAUSTIVE_MULTISESSION_QUERY_RE = re.compile(
    r"(?:\bhow\s+(?:many|much)\b.*\b(?:total|so\s+far|different|across|overall|altogether|throughout)\b"
    r"|\bpaid\s+in\s+total\b"
    r"|\bhow\s+many\s+different\b"
    r"|\bacross\s+(?:all\s+)?(?:our|my|the)?\s*(?:sessions|chats|conversations|messages)\b"
    r"|\bthroughout\s+our\s+(?:conversations|chats)\b"
    r"|\bgive\s+me\s+a\s+(?:complete|comprehensive|detailed|full)?\s*summary\b"
    r"|\bsummarize\s+how\b"
    r"|\b(?:evolved?|developed?|progressed)\s+(?:together|throughout|over)\b"
    r"|\b(?:walk\s+me\s+through|list)\s+the\s+order\b"
    r"|\bhow\s+did\s+my\s+focus\b.*\bin\s+order\b"
    r"|\bhow\s+can\s+i\s+balance\b)",
    re.I | re.S,
)
_GENERIC_COVERAGE_WORDS = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "tell", "more", "about", "from", "that", "this", "with", "have", "has",
    "had", "been", "were", "was", "are", "can", "could", "would", "should",
    "give", "list", "walk", "through", "across", "throughout", "conversations",
    "chats", "messages", "sessions", "session", "chat", "discussed", "mentioned",
    "started", "related", "details", "different", "complete", "comprehensive",
    "detailed", "summary", "summarize", "order", "items", "only", "total",
    "far", "ever", "used", "any", "into", "over", "our", "your", "their",
    "content", "takeaways", "background", "common", "overall", "including",
})


def is_exhaustive_multisession_query(question: str | None) -> bool:
    """Return True iff `question` syntactically requests multi-session synthesis, counting, summing, or ordering."""
    q = str(question or "").strip()
    if not q:
        return False
    if re.match(r"^\s*(?:have|did)\s+i\s+ever\b", q, re.I):
        return False
    return bool(_EXHAUSTIVE_MULTISESSION_QUERY_RE.search(q))


_SQL_TOK_IDENT = "ident"
_SQL_TOK_QUOTED_IDENT = "quoted_ident"
_SQL_TOK_STRING = "string"
_SQL_TOK_NUMBER = "number"
_SQL_TOK_LPAREN = "lparen"
_SQL_TOK_RPAREN = "rparen"
_SQL_TOK_COMMA = "comma"
_SQL_TOK_DOT = "dot"
_SQL_TOK_OP = "op"


def _is_sql_ident_start(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def _is_sql_ident_continue(ch: str) -> bool:
    return _is_sql_ident_start(ch) or ("0" <= ch <= "9")


def _scan_closure_sql(raw: str) -> tuple[list[tuple[str, str]] | None, str | None]:
    trimmed = str(raw or "").strip()
    if not trimmed:
        return None, "closure SQL query must not be empty"
    tokens: list[tuple[str, str]] = []
    n = len(trimmed)
    i = 0
    while i < n:
        ch = trimmed[i]
        oc = ord(ch)
        if (oc < 0x20 and ch not in ("\t", "\n", "\r")) or oc == 0x7F:
            return None, "control characters are disallowed in closure SQL"
        if ch in (" ", "\t", "\n", "\r"):
            i += 1
            continue
        if ch == "-" and i + 1 < n and trimmed[i + 1] == "-":
            return None, "SQL comments (--) are disallowed in closure SQL"
        if ch == "/" and i + 1 < n and trimmed[i + 1] == "*":
            return None, "SQL block comments (/*) are disallowed in closure SQL"
        if ch == "*" and i + 1 < n and trimmed[i + 1] == "/":
            return None, "SQL block comments (*/) are disallowed in closure SQL"
        if ch == ";":
            if trimmed[i + 1 :].strip():
                return None, "multiple SQL statements are disallowed in closure SQL"
            break
        if ch == "$":
            return None, "dollar-quoted strings and dollar tokens are disallowed in closure SQL"
        if ch == "`":
            return None, "backtick identifiers are disallowed in closure SQL"
        if ch in ("[", "]"):
            return None, "bracket identifiers are disallowed in closure SQL"
        if ch == "\\":
            return None, "backslash escapes are disallowed in closure SQL"

        if ch == "'":
            i += 1
            closed = False
            while i < n:
                if trimmed[i] == "\x00":
                    return None, "control characters are disallowed in closure SQL"
                if trimmed[i] == "'":
                    if i + 1 < n and trimmed[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                return None, "unterminated quote in closure SQL"
            tokens.append((_SQL_TOK_STRING, "''"))
            continue

        if ch == '"':
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if trimmed[i] == "\x00":
                    return None, "control characters are disallowed in closure SQL"
                if trimmed[i] == '"':
                    if i + 1 < n and trimmed[i + 1] == '"':
                        buf.append('"')
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                buf.append(trimmed[i])
                i += 1
            if not closed:
                return None, "unterminated quote in closure SQL"
            if not buf:
                return None, "empty double-quoted identifier in closure SQL"
            tokens.append((_SQL_TOK_QUOTED_IDENT, "".join(buf)))
            continue

        if ("0" <= ch <= "9") or (ch == "." and i + 1 < n and "0" <= trimmed[i + 1] <= "9"):
            start = i
            while i < n and "0" <= trimmed[i] <= "9":
                i += 1
            if i < n and trimmed[i] == ".":
                i += 1
                while i < n and "0" <= trimmed[i] <= "9":
                    i += 1
            if i < n and trimmed[i] in ("e", "E"):
                i += 1
                if i < n and trimmed[i] in ("+", "-"):
                    i += 1
                if i >= n or not ("0" <= trimmed[i] <= "9"):
                    return None, "malformed numeric literal in closure SQL"
                while i < n and "0" <= trimmed[i] <= "9":
                    i += 1
            if i < n and (_is_sql_ident_start(trimmed[i]) or trimmed[i] == "$"):
                return None, "malformed numeric literal in closure SQL"
            tokens.append((_SQL_TOK_NUMBER, trimmed[start:i]))
            continue

        if _is_sql_ident_start(ch):
            start = i
            while i < n and _is_sql_ident_continue(trimmed[i]):
                i += 1
            word = trimmed[start:i].lower()
            if len(word) == 1 and i < n and trimmed[i] in ("'", '"'):
                return None, f"escaped or prefixed literal {trimmed[start:i]}{trimmed[i]} is disallowed in closure SQL"
            if word == "u" and i + 1 < n and trimmed[i] == "&" and trimmed[i + 1] in ("'", '"'):
                return None, "unicode escape literal U& is disallowed in closure SQL"
            tokens.append((_SQL_TOK_IDENT, word))
            continue

        if ch == "(":
            tokens.append((_SQL_TOK_LPAREN, "("))
            i += 1
        elif ch == ")":
            tokens.append((_SQL_TOK_RPAREN, ")"))
            i += 1
        elif ch == ",":
            tokens.append((_SQL_TOK_COMMA, ","))
            i += 1
        elif ch == ".":
            tokens.append((_SQL_TOK_DOT, "."))
            i += 1
        elif ch == ":":
            if i + 1 < n and trimmed[i + 1] == ":":
                tokens.append((_SQL_TOK_OP, "::"))
                i += 2
            else:
                return None, "named host parameter ':' is disallowed in closure SQL"
        elif ch == "!":
            if i + 1 < n and trimmed[i + 1] == "=":
                tokens.append((_SQL_TOK_OP, "!="))
                i += 2
            elif i + 1 < n and trimmed[i + 1] == "~":
                if i + 2 < n and trimmed[i + 2] == "*":
                    tokens.append((_SQL_TOK_OP, "!~*"))
                    i += 3
                else:
                    tokens.append((_SQL_TOK_OP, "!~"))
                    i += 2
            else:
                return None, "unsupported operator '!' in closure SQL"
        elif ch == "<":
            if i + 1 < n and trimmed[i + 1] in ("=", ">", "<"):
                tokens.append((_SQL_TOK_OP, trimmed[i : i + 2]))
                i += 2
            else:
                tokens.append((_SQL_TOK_OP, "<"))
                i += 1
        elif ch == ">":
            if i + 1 < n and trimmed[i + 1] in ("=", ">"):
                tokens.append((_SQL_TOK_OP, trimmed[i : i + 2]))
                i += 2
            else:
                tokens.append((_SQL_TOK_OP, ">"))
                i += 1
        elif ch == "|":
            if i + 1 < n and trimmed[i + 1] == "|":
                tokens.append((_SQL_TOK_OP, "||"))
                i += 2
            else:
                tokens.append((_SQL_TOK_OP, "|"))
                i += 1
        elif ch == "-":
            if i + 1 < n and trimmed[i + 1] == ">":
                if i + 2 < n and trimmed[i + 2] == ">":
                    tokens.append((_SQL_TOK_OP, "->>"))
                    i += 3
                else:
                    tokens.append((_SQL_TOK_OP, "->"))
                    i += 2
            else:
                tokens.append((_SQL_TOK_OP, "-"))
                i += 1
        elif ch == "~":
            if i + 1 < n and trimmed[i + 1] == "*":
                tokens.append((_SQL_TOK_OP, "~*"))
                i += 2
            else:
                tokens.append((_SQL_TOK_OP, "~"))
                i += 1
        elif ch in ("+", "*", "/", "%", "=", "&", "^", "?"):
            tokens.append((_SQL_TOK_OP, ch))
            i += 1
        else:
            return None, f"unsupported character {ch!r} in closure SQL"

    return tokens, None


class _ClosureSQLParseError(ValueError):
    """Internal parse rejection for closure SQL validation."""


class _ClosureSQLParser:
    def __init__(self, tokens: list[tuple[str, str]], allowed_set: set[str]):
        self.tokens = tokens
        self.pos = 0
        self.depth = 0
        self.allowed_set = allowed_set
        self.referenced_view = False

    def peek_kind(self, kind: str) -> bool:
        return self.pos < len(self.tokens) and self.tokens[self.pos][0] == kind

    def match_kind(self, kind: str) -> bool:
        if self.peek_kind(kind):
            self.pos += 1
            return True
        return False

    def peek_ident(self, val: str) -> bool:
        return self.pos < len(self.tokens) and self.tokens[self.pos][0] == _SQL_TOK_IDENT and self.tokens[self.pos][1] == val

    def peek_ident_at(self, offset: int, val: str) -> bool:
        idx = self.pos + offset
        return 0 <= idx < len(self.tokens) and self.tokens[idx][0] == _SQL_TOK_IDENT and self.tokens[idx][1] == val

    def match_ident(self, val: str) -> bool:
        if self.peek_ident(val):
            self.pos += 1
            return True
        return False

    def describe_current(self) -> str:
        if self.pos >= len(self.tokens):
            return "EOF"
        return repr(self.tokens[self.pos][1])

    def enter_parens(self) -> None:
        self.depth += 1
        if self.depth > _MAX_CLOSURE_SQL_PAREN_DEPTH:
            raise _ClosureSQLParseError(
                f"parenthesis nesting exceeds maximum depth {_MAX_CLOSURE_SQL_PAREN_DEPTH} in closure SQL"
            )

    def leave_parens(self) -> None:
        if not self.match_kind(_SQL_TOK_RPAREN):
            raise _ClosureSQLParseError(f"expected ')' in closure SQL, got {self.describe_current()}")
        self.depth -= 1

    def parse_query(self, scope_ctes: set[str] | None = None) -> None:
        local_ctes = set(scope_ctes or ())
        if self.match_ident("with"):
            is_recursive = self.match_ident("recursive")
            while True:
                if not self.peek_kind(_SQL_TOK_IDENT):
                    raise _ClosureSQLParseError(f"expected CTE identifier after WITH, got {self.describe_current()}")
                cte_name = self.tokens[self.pos][1]
                if cte_name in _SQL_RESERVED_TABLE_ALIAS:
                    raise _ClosureSQLParseError(f"invalid CTE identifier {cte_name!r} in closure SQL")
                if cte_name in self.allowed_set or cte_name in local_ctes:
                    raise _ClosureSQLParseError(f"CTE {cte_name!r} must not shadow an authorized view or duplicate CTE")
                self.pos += 1

                if self.match_kind(_SQL_TOK_LPAREN):
                    self.enter_parens()
                    self.parse_ident_list_until_rparen()

                if not self.match_ident("as"):
                    raise _ClosureSQLParseError(f"expected AS in CTE {cte_name!r} declaration, got {self.describe_current()}")
                if not self.match_kind(_SQL_TOK_LPAREN):
                    raise _ClosureSQLParseError(f"expected '(' after AS in CTE {cte_name!r} declaration, got {self.describe_current()}")
                self.enter_parens()
                body_scope = set(local_ctes)
                if is_recursive:
                    body_scope.add(cte_name)
                self.parse_query(body_scope)
                self.leave_parens()
                local_ctes.add(cte_name)

                if not self.match_kind(_SQL_TOK_COMMA):
                    break
        self.parse_select_chain(local_ctes)

    def parse_select_chain(self, scope_ctes: set[str]) -> None:
        self.parse_select_operand(scope_ctes)
        while self.peek_ident("union") or self.peek_ident("intersect") or self.peek_ident("except"):
            self.pos += 1
            if not self.match_ident("all"):
                self.match_ident("distinct")
            self.parse_select_operand(scope_ctes)
        self.parse_trailing_order_limit(scope_ctes)

    def parse_select_operand(self, scope_ctes: set[str]) -> None:
        if self.match_kind(_SQL_TOK_LPAREN):
            self.enter_parens()
            self.parse_query(scope_ctes)
            self.leave_parens()
            return
        self.parse_select_core(scope_ctes)

    def parse_select_core(self, scope_ctes: set[str]) -> None:
        if not self.match_ident("select"):
            raise _ClosureSQLParseError(f"closure SQL must start with SELECT or WITH, got {self.describe_current()}")
        if self.match_ident("distinct"):
            if self.match_ident("on"):
                if not self.match_kind(_SQL_TOK_LPAREN):
                    raise _ClosureSQLParseError(f"expected '(' after DISTINCT ON, got {self.describe_current()}")
                self.enter_parens()
                if self.parse_expr_parens(scope_ctes) == 0:
                    raise _ClosureSQLParseError("DISTINCT ON expression list must not be empty")
                self.leave_parens()
        else:
            self.match_ident("all")

        if self.parse_clause_expr(scope_ctes, allow_comma=True) == 0:
            raise _ClosureSQLParseError("SELECT projection list must not be empty")

        if self.match_ident("from"):
            self.parse_from_clause(scope_ctes)

        if self.match_ident("where"):
            if self.parse_clause_expr(scope_ctes, allow_comma=False) == 0:
                raise _ClosureSQLParseError("WHERE predicate must not be empty")

        if self.match_ident("group"):
            if not self.match_ident("by"):
                raise _ClosureSQLParseError(f"expected BY after GROUP, got {self.describe_current()}")
            if self.parse_clause_expr(scope_ctes, allow_comma=True) == 0:
                raise _ClosureSQLParseError("GROUP BY list must not be empty")

        if self.match_ident("having"):
            if self.parse_clause_expr(scope_ctes, allow_comma=False) == 0:
                raise _ClosureSQLParseError("HAVING predicate must not be empty")

        if self.match_ident("window"):
            if self.parse_clause_expr(scope_ctes, allow_comma=True) == 0:
                raise _ClosureSQLParseError("WINDOW clause must not be empty")

        self.parse_trailing_order_limit(scope_ctes)

    def parse_trailing_order_limit(self, scope_ctes: set[str]) -> None:
        if self.peek_ident("for"):
            raise _ClosureSQLParseError("FOR locking clause is disallowed in read-only closure SQL")
        if self.match_ident("order"):
            if not self.match_ident("by"):
                raise _ClosureSQLParseError(f"expected BY after ORDER, got {self.describe_current()}")
            if self.parse_clause_expr(scope_ctes, allow_comma=True) == 0:
                raise _ClosureSQLParseError("ORDER BY list must not be empty")
        while self.peek_ident("limit") or self.peek_ident("offset") or self.peek_ident("fetch"):
            kw = self.tokens[self.pos][1]
            self.pos += 1
            if self.parse_clause_expr(scope_ctes, allow_comma=(kw == "limit")) == 0:
                raise _ClosureSQLParseError(f"{kw.upper()} clause must not be empty")
        if self.peek_ident("for"):
            raise _ClosureSQLParseError("FOR locking clause is disallowed in read-only closure SQL")

    def is_join_start(self) -> bool:
        if self.pos >= len(self.tokens) or self.tokens[self.pos][0] != _SQL_TOK_IDENT:
            return False
        val = self.tokens[self.pos][1]
        if val in ("join", "inner", "cross", "natural"):
            return True
        if val in ("left", "right", "full"):
            return self.peek_ident_at(1, "join") or self.peek_ident_at(1, "outer")
        return False

    def consume_join_keywords(self) -> None:
        if self.match_ident("natural"):
            if self.match_ident("inner"):
                pass
            elif self.match_ident("left") or self.match_ident("right") or self.match_ident("full"):
                self.match_ident("outer")
            if not self.match_ident("join"):
                raise _ClosureSQLParseError(f"expected JOIN after NATURAL, got {self.describe_current()}")
            return
        if self.match_ident("inner") or self.match_ident("cross"):
            if not self.match_ident("join"):
                raise _ClosureSQLParseError(f"expected JOIN, got {self.describe_current()}")
            return
        if self.match_ident("left") or self.match_ident("right") or self.match_ident("full"):
            self.match_ident("outer")
            if not self.match_ident("join"):
                raise _ClosureSQLParseError(f"expected JOIN, got {self.describe_current()}")
            return
        if not self.match_ident("join"):
            raise _ClosureSQLParseError(f"expected JOIN, got {self.describe_current()}")

    def parse_from_clause(self, scope_ctes: set[str]) -> None:
        self.parse_table_factor(scope_ctes, "FROM")
        while True:
            if self.peek_kind(_SQL_TOK_COMMA):
                raise _ClosureSQLParseError("comma-joins in FROM clause are disallowed in closure SQL; use explicit JOIN")
            if not self.is_join_start():
                break
            self.consume_join_keywords()
            self.parse_table_factor(scope_ctes, "JOIN")
            if self.match_ident("on"):
                if self.parse_clause_expr(scope_ctes, allow_comma=False) == 0:
                    raise _ClosureSQLParseError("JOIN ON predicate must not be empty")
            elif self.match_ident("using"):
                if not self.match_kind(_SQL_TOK_LPAREN):
                    raise _ClosureSQLParseError(f"expected '(' after USING, got {self.describe_current()}")
                self.enter_parens()
                self.parse_ident_list_until_rparen()

    def parse_table_factor(self, scope_ctes: set[str], after_kw: str) -> None:
        if self.match_kind(_SQL_TOK_LPAREN):
            self.enter_parens()
            self.parse_query(scope_ctes)
            self.leave_parens()
            self.parse_optional_table_alias()
            return

        if not self.peek_kind(_SQL_TOK_IDENT):
            raise _ClosureSQLParseError(f"unexpected token {self.describe_current()} after {after_kw}")
        rel_name = self.tokens[self.pos][1]
        self.pos += 1

        if self.peek_kind(_SQL_TOK_DOT):
            raise _ClosureSQLParseError(f"schema-qualified relation {rel_name!r} is disallowed in closure SQL")
        if self.peek_kind(_SQL_TOK_LPAREN):
            raise _ClosureSQLParseError(f"table-valued function {rel_name!r} is disallowed in closure SQL")

        if rel_name in scope_ctes:
            self.parse_optional_table_alias()
            return
        if rel_name not in self.allowed_set:
            raise _ClosureSQLParseError(f"table {rel_name!r} is not an authorized closure-filtered view")
        self.referenced_view = True
        self.parse_optional_table_alias()

    def parse_optional_table_alias(self) -> None:
        has_alias = False
        if self.match_ident("as"):
            if self.peek_kind(_SQL_TOK_QUOTED_IDENT):
                self.pos += 1
                has_alias = True
            elif self.peek_kind(_SQL_TOK_IDENT) and self.tokens[self.pos][1] not in _SQL_RESERVED_TABLE_ALIAS:
                self.pos += 1
                has_alias = True
            else:
                raise _ClosureSQLParseError(f"expected table alias after AS, got {self.describe_current()}")
        elif self.peek_kind(_SQL_TOK_QUOTED_IDENT):
            self.pos += 1
            has_alias = True
        elif self.peek_kind(_SQL_TOK_IDENT) and self.tokens[self.pos][1] not in _SQL_RESERVED_TABLE_ALIAS:
            self.pos += 1
            has_alias = True

        if has_alias and self.match_kind(_SQL_TOK_LPAREN):
            self.enter_parens()
            self.parse_ident_list_until_rparen()

    def parse_ident_list_until_rparen(self) -> None:
        while True:
            if not self.peek_kind(_SQL_TOK_IDENT) and not self.peek_kind(_SQL_TOK_QUOTED_IDENT):
                raise _ClosureSQLParseError(f"expected column identifier in list, got {self.describe_current()}")
            self.pos += 1
            if self.match_kind(_SQL_TOK_COMMA):
                continue
            self.leave_parens()
            return

    def parse_clause_expr(self, scope_ctes: set[str], *, allow_comma: bool) -> int:
        count = 0
        while self.pos < len(self.tokens):
            tk, tv = self.tokens[self.pos]
            if tk == _SQL_TOK_RPAREN:
                break
            if tk == _SQL_TOK_COMMA:
                if not allow_comma:
                    break
                self.pos += 1
                count += 1
                continue
            if tk == _SQL_TOK_IDENT:
                if tv == "is":
                    if self.peek_ident_at(1, "distinct") and self.peek_ident_at(2, "from"):
                        self.pos += 3
                        count += 3
                        continue
                    if self.peek_ident_at(1, "not") and self.peek_ident_at(2, "distinct") and self.peek_ident_at(3, "from"):
                        self.pos += 4
                        count += 4
                        continue
                if self.is_join_start() or tv in _SELECT_CLAUSE_BOUNDARIES:
                    break
            if tk == _SQL_TOK_LPAREN:
                self.pos += 1
                self.enter_parens()
                if self.peek_ident("select") or self.peek_ident("with"):
                    self.parse_query(scope_ctes)
                else:
                    self.parse_expr_parens(scope_ctes)
                self.leave_parens()
                count += 1
                continue
            self.pos += 1
            count += 1
        return count

    def parse_expr_parens(self, scope_ctes: set[str]) -> int:
        count = 0
        while self.pos < len(self.tokens):
            tk, tv = self.tokens[self.pos]
            if tk == _SQL_TOK_RPAREN:
                break
            if tk == _SQL_TOK_LPAREN:
                self.pos += 1
                self.enter_parens()
                if self.peek_ident("select") or self.peek_ident("with"):
                    self.parse_query(scope_ctes)
                else:
                    self.parse_expr_parens(scope_ctes)
                self.leave_parens()
                count += 1
                continue
            if tk == _SQL_TOK_IDENT:
                if tv in ("union", "intersect", "except"):
                    self.pos += 1
                    if not self.match_ident("all"):
                        self.match_ident("distinct")
                    self.parse_select_chain(scope_ctes)
                    count += 1
                    continue
                if tv in ("select", "with", "join"):
                    raise _ClosureSQLParseError(
                        f"unexpected {tv.upper()} inside parenthesized expression in closure SQL"
                    )
            self.pos += 1
            count += 1
        return count


def validate_readonly_closure_sql(
    sql_query: str,
    allowed_views: Iterable[str] | None = None,
) -> str | None:
    """Validate that `sql_query` is a single comment-free read-only SELECT/WITH over closure-filtered views.

    Mirrors Go `core/knowledge.ValidateReadOnlyClosureSQL` token-for-token and clause-for-clause.
    """
    tokens, scan_err = _scan_closure_sql(sql_query)
    if scan_err is not None:
        return scan_err
    if not tokens:
        return "closure SQL contains no tokens"

    if allowed_views is None:
        allowed_set = set(_DEFAULT_ALLOWED_CLOSURE_VIEWS)
    else:
        views_list = list(allowed_views)
        if len(views_list) == 0:
            allowed_set = set(_DEFAULT_ALLOWED_CLOSURE_VIEWS)
        else:
            allowed_set = {str(v).strip().lower() for v in views_list if str(v).strip()}

    first_kind, first_val = tokens[0]
    if first_kind != _SQL_TOK_LPAREN and (first_kind != _SQL_TOK_IDENT or first_val not in ("select", "with")):
        return f"closure SQL must start with SELECT or WITH, got {first_val!r}"

    for idx, (tk, tv) in enumerate(tokens):
        if tk != _SQL_TOK_IDENT:
            continue
        if tv in _FORBIDDEN_SQL_KEYWORDS:
            return f"forbidden keyword {tv!r} in read-only closure SQL"
        if tv == "replace":
            if idx == 0 or idx + 1 >= len(tokens) or tokens[idx + 1][0] != _SQL_TOK_LPAREN:
                return f"forbidden keyword {tv!r} in read-only closure SQL"
        if tv == "for" and idx + 1 < len(tokens) and tokens[idx + 1][0] == _SQL_TOK_IDENT:
            if tokens[idx + 1][1] in ("update", "share", "no", "key"):
                return "FOR locking clause is disallowed in read-only closure SQL"

    parser = _ClosureSQLParser(tokens, allowed_set)
    try:
        parser.parse_query(None)
    except _ClosureSQLParseError as exc:
        return str(exc)

    if parser.pos != len(parser.tokens):
        return f"unexpected trailing token {parser.tokens[parser.pos][1]!r} in closure SQL"
    if not parser.referenced_view:
        return "closure SQL must query at least one authorized closure-filtered view"
    return None


def build_coverage_receipt_line(
    *,
    total_sessions: int,
    lexical_hit_sessions: int,
    step0_sessions: int,
    total_active_slots: int,
    step0_delivered_slots: int,
) -> str:
    uninspected = max(0, lexical_hit_sessions - step0_sessions)
    deferred = max(0, total_active_slots - step0_delivered_slots)
    return (
        f"[CoverageReceipt matched_sessions={lexical_hit_sessions}/{total_sessions} "
        f"step0_sessions={step0_sessions} uninspected_hit_sessions={uninspected} "
        f"active_d_slots={step0_delivered_slots}/{total_active_slots} deferred_d_slots={deferred}]"
    )


CLOSURE_SQL_ACTIONS = UP.ACTIONS | {"query_hypergraph_sql"}
CLOSURE_SQL_TOOL_DOC = (
    '- {"action": "query_hypergraph_sql", "sql": "SELECT ... FROM v_visible_m0 | v_active_d | v_d_observations WHERE ... LIMIT 40"} '
    "-> read-only closure-filtered SQL over verbatim turns `v_visible_m0(turn_idx, batch_num, event_date, user_text, asst_text)`, "
    "active non-superseded Diary entries `v_active_d(nid, batch_num, event_date, turn_span, tags, is_pref, title, text)`, and "
    "anchored quantities `v_d_observations(obs_id, turn_idx, batch_num, event_date, role, metric_raw, metric_val, snippet)`. "
    "A built-in Porter-stemmed SQL predicate `fts_match(turn_idx, '<keywords>')` is available on `v_visible_m0` / `v_d_observations` "
    "(e.g. `SELECT batch_num, turn_idx, event_date, substr(user_text,1,260) FROM v_visible_m0 WHERE fts_match(turn_idx, 'coaching fee') ORDER BY turn_idx`). "
    "Prefer `fts_match(turn_idx, '...')` or `v_d_observations` over brittle multi-clause `AND LIKE` filters, keep using `scan_d_all` / "
    "`scan_timeline` / `search_m0` for broad sweeps, and always call `read_turns` on matched `turn_idx` rows to confirm full context."
)
SYSTEM_CLOSURE_SQL = UP.SYSTEM_UNIFIED.replace(
    '- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.',
    '- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.\n'
    + CLOSURE_SQL_TOOL_DOC,
)

PAGED_SEARCH_TOOL_DOC = (
    '- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "assistant" | "all", '
    '"mode": "ranked" (default) | "exact_conjunction", "order": "relevance" (default) | "chronological", '
    '"batch": null | <int>, "batch_range": null | [b_lo, b_hi], "cursor": null | "<pm0c1:...>"} -> paged turns (16/page) '
    "with ReadExcerpt previews and a neutral SearchReceipt reporting exact_matches, remaining_page, unread_batches (batches "
    "not yet read via read_turns), and next_cursor."
)
SYSTEM_PAGED_M0 = UP.SYSTEM_UNIFIED.replace(
    '- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "all" (adds Assistant advice/code),\n'
    '  "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> top 16 turns with previews centered on the match, each tagged\n'
    "  matched_in: user | asst_only.",
    PAGED_SEARCH_TOOL_DOC,
)


class UniformPagedM0DiscriminativeRuntime(RDA.ConfigurableDGraphRuntime):
    """P0+P1 Uniform Runtime: WFS-filtered AuthorizedM0Snapshot + role-scoped cursor-paged search_m0 (0 query-type regexes)."""

    def __init__(self, conv: dict, comp_llm_diary: dict):
        self.auth_snapshot = PMS.AuthorizedM0Snapshot.from_beam_conversation(conv, diary=comp_llm_diary)
        active_nids = {str(n["nid"]) for n in self.auth_snapshot.active_diary_nodes}
        all_known_nids = set(self.auth_snapshot.diary_node_status.keys())
        filtered_nodes = [dict(n) for n in (comp_llm_diary.get("nodes") or []) if str(n.get("nid")) in active_nids]
        filtered_edges = [
            dict(e)
            for e in (comp_llm_diary.get("edges") or [])
            if _edge_endpoints(e)[0] in all_known_nids and _edge_endpoints(e)[1] in all_known_nids
            and (_edge_endpoints(e)[0] in active_nids or str(e.get("kind")) == "corrects")
        ]
        clean_diary = {**comp_llm_diary, "nodes": filtered_nodes, "edges": filtered_edges}
        super().__init__(conv, clean_diary, include_pins=True, l1_inline_budget=0)
        # Pre-warm immutable per-snapshot BM25 indexes so concurrent worker probes read lock-free.
        for an in ("porter_en", "unicode_exact"):
            for rl in ("user", "assistant", "all"):
                self.auth_snapshot._get_index(an, rl)  # type: ignore[arg-type]

    @staticmethod
    def _extract_content_terms(raw_query: str) -> list[str]:
        raw_str = str(raw_query or "").strip()
        if not raw_str:
            return []
        toks = [t for t, _, _ in PMS.analyze_text_with_offsets(raw_str, analyzer="unicode_exact", for_query=True)]
        content = [t for t in toks if t.lower() not in _STOPWORDS and len(t) >= 2]
        return list(dict.fromkeys(content or toks))[:16]

    def question_frame_for_engine(self, question: str, eng: PMS.PagedM0SearchEngine) -> tuple[str, list[int]]:
        """Uniform role='user' Step-0 frame (zero YOU_ASST_RE switch, zero Step-0 coverage receipt prompt bias)."""
        terms = self._extract_content_terms(question)
        if not terms:
            return "=== QUESTION FRAME (0 lexical M0 previews) ===\n(no lexical hits)", []
        res = eng.search_m0_paged(
            terms,
            role="user",
            mode="ranked",
            analyzer="porter_en",
            order="relevance",
            page_size=UP.FRAME_K,
            include_facets=False,
            excerpt_chars=UP.FRAME_SNIP,
            emit_receipt=False,
        )
        hit_ids = sorted(m.turn_idx for m in res.matches)
        if not hit_ids:
            return "=== QUESTION FRAME (0 lexical M0 previews) ===\n(no lexical hits)", []
        blocks = [
            f"{UP.turn_head(self.turns[ti])}\nUser: "
            f"{UP.center_clip(' '.join(UC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, UP.FRAME_SNIP)}"
            for ti in hit_ids
        ]
        hdr = (
            f"=== QUESTION FRAME ({len(blocks)} chronological user-turn previews; "
            f"call read_turns to inspect full User+Assistant turns or search_m0 with scope/mode/cursor) ==="
        )
        return hdr + "\n" + "\n\n".join(blocks), hit_ids

    def _run_paged_search_tool(self, obj: dict, eng: PMS.PagedM0SearchEngine) -> tuple[str, list[int]]:
        raw_q = str(obj.get("query") or "").strip()
        if not raw_q:
            return "search_m0: empty query; provide content keywords.", []
        raw_scope = str(obj.get("scope") or obj.get("role") or "user").strip().lower()
        role = raw_scope if raw_scope in ("user", "assistant", "all") else "user"
        raw_mode = str(obj.get("mode") or "ranked").strip().lower()
        mode = raw_mode if raw_mode in ("ranked", "exact_conjunction") else "ranked"
        raw_order = str(obj.get("order") or "relevance").strip().lower()
        order = raw_order if raw_order in ("relevance", "chronological") else "relevance"
        analyzer = "unicode_exact" if str(obj.get("analyzer") or "").strip().lower() == "unicode_exact" else "porter_en"

        if mode == "exact_conjunction":
            if re.search(r"(?:^|\s)OR(?:\s|$)", raw_q):
                return (
                    "search_m0 error: unsupported_boolean_or_in_exact_conjunction "
                    "(exact_conjunction requires all terms; run separate queries or mode='ranked').",
                    [],
                )
            try:
                terms = list(PMS.canonicalize_query(raw_q, analyzer=analyzer))  # type: ignore[arg-type]
            except ValueError:
                return "search_m0: empty query; provide content keywords.", []
        else:
            terms = self._extract_content_terms(raw_q)
            if not terms:
                return "search_m0: empty query; provide content keywords.", []

        b_range: tuple[int, int] | None = None
        if obj.get("batch") is not None and not isinstance(obj.get("batch"), bool):
            try:
                b_val = int(obj["batch"])
                b_range = (b_val, b_val)
            except (TypeError, ValueError):
                b_range = None
        elif isinstance(obj.get("batch_range"), list) and len(obj["batch_range"]) == 2:
            try:
                lo, hi = int(obj["batch_range"][0]), int(obj["batch_range"][1])
                b_range = (min(lo, hi), max(lo, hi))
            except (TypeError, ValueError):
                b_range = None

        raw_cur = obj.get("cursor")
        cursor = str(raw_cur).strip() if isinstance(raw_cur, str) and raw_cur.strip().startswith("pm0c1:") else None
        try:
            resp = eng.search_m0_paged(
                terms,
                role=role,  # type: ignore[arg-type]
                batch_range=b_range,
                mode=mode,  # type: ignore[arg-type]
                analyzer=analyzer,  # type: ignore[arg-type]
                order=order,  # type: ignore[arg-type]
                page_size=UP.SEARCH_M0_TOP,
                cursor=cursor,
                include_facets=True,
                excerpt_chars=UP.PREVIEW_BYTES,
                emit_receipt=True,
            )
        except ValueError as exc:
            return f"search_m0 error: {exc}", []

        lines = [f"search_m0 ({len(resp.matches)} excerpts shown; scope={role} mode={mode} order={order}):"]
        for m in resp.matches:
            t_meta = self.turns[m.turn_idx]
            m_in = "user" if "user" in m.matched_roles else ("asst_only" if m.matched_roles else role)
            lines.append(f"{UP.turn_head(t_meta)} [matched_in={m_in} score={m.score:.2f}] {m.excerpt}")
        if not resp.matches:
            lines.append("(0 matching turns for this predicate)")

        rc = resp.receipt
        if rc is not None:
            ub = ",".join(f"B{b}" for b in rc.remaining_unread_batches[:16])
            if len(rc.remaining_unread_batches) > 16:
                ub += ",..."
            lines.append(
                f"[SearchReceipt scope={rc.scope_role} mode={rc.mode} exact_matches={rc.exact_total_matches} "
                f"returned={rc.returned_count} remaining_page={rc.remaining_page_matches} "
                f"unread_turns={rc.remaining_unread_turn_count} unread_batches=[{ub or 'none'}] "
                f"completeness={rc.completeness} next_cursor={rc.next_cursor or 'none'}]"
            )
        return "\n".join(lines), []

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        eng: PMS.PagedM0SearchEngine | None = st.get("paged_engine")
        if eng is None:
            eng = PMS.PagedM0SearchEngine(self.auth_snapshot)
            st["paged_engine"] = eng
        act = obj.get("action")
        if act == "search_m0":
            return self._run_paged_search_tool(obj, eng)
        obs, shown = super().tool(obj, st)
        if act == "read_turns" and eng is not None and shown:
            valid_shown = [ti for ti in shown if ti in self.auth_snapshot.authorized_turn_ids]
            if valid_shown:
                eng.read_turns_verbatim(valid_shown, max_bytes=2_000_000)
        return obs, shown


def answer_uniform_paged_dgraph(
    rt: UniformPagedM0DiscriminativeRuntime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Uniform P0+P1 evaluation loop: 0 query-type regexes, equal 8-round / 4096-token budget across all 60 probes."""
    eng = PMS.PagedM0SearchEngine(rt.auth_snapshot)
    st = {
        "default_scope": "user",
        "question": probe["question"],
        "paged_engine": eng,
    }
    spine_txt = rt.spine_frame(probe["question"])[0] if not rt.l1_inline else ""
    qframe, frame_turns = rt.question_frame_for_engine(probe["question"], eng)
    parts: list[str] = []
    if rt.include_pins and rt.conv_block:
        parts.append(rt.conv_block)
    parts.append(rt.spine)
    if not rt.l1_inline:
        parts.append(spine_txt)
    parts.append(qframe)
    parts.append(f"=== USER QUESTION ===\n{probe['question']}")
    user_content = "\n\n".join(parts)

    prefix_parts = ([rt.conv_block] if (rt.include_pins and rt.conv_block) else []) + [rt.spine]
    prefix_bytes = UC.nb(SYSTEM_PAGED_M0) + UC.nb("\n\n".join(prefix_parts)) + 2
    msgs = [
        {"role": "system", "content": SYSTEM_PAGED_M0},
        {"role": "user", "content": user_content},
    ]
    step0_bytes = UC.nb(user_content)

    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(UP.MAX_TOOL_ROUNDS + 1):
        validator = UP.make_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = UC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        '(read_turns, search_m0, scan_d_all, scan_timeline, or inspect_d_closure) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == UP.MAX_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": UP.FORCE_FINAL}],
                UP.make_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = UC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": UC.nb(obs),
                "turns": shown,
            }
        )
        left = UP.MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{UP.MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    mode = mode if mode in UC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = UC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": frame_turns,
        "l1_inline": rt.l1_inline,
        "l1_bytes": rt.l1_bytes,
        "pin_bytes": rt.pin_meta["bytes"],
        "step0_bytes": step0_bytes,
        "prefix_bytes": prefix_bytes,
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 6),
    }
    return ans, tele


def make_closure_sql_validator(step: int) -> Callable[[str], str | None]:
    base_val = UP.make_validator(step)

    def _val(txt: str) -> str | None:
        raw = str(txt or "").strip()
        try:
            obj = json.loads(raw)
        except Exception:  # noqa: BLE001
            try:
                obj = UC.parse_json_loose(raw)
            except Exception as exc:  # noqa: BLE001
                return f"bad_json:{exc}"[:80]
            if isinstance(obj, dict) and obj.get("action") == "final":
                return "unclosed_final_json"
        if not isinstance(obj, dict):
            return "not_dict"
        if obj.get("action") == "query_hypergraph_sql":
            err = validate_readonly_closure_sql(str(obj.get("sql") or ""))
            return f"invalid_closure_sql:{err}"[:120] if err else None
        if obj.get("action") == "final" and step > 0:
            resp = str(obj.get("response") or "").rstrip()
            if resp.endswith(("(", ",", ":", "—", "-")):
                return "truncated_final_response_mid_clause"
        return base_val(txt)

    return _val


class ClosureSQLDiscriminativeRuntime(RDA.ConfigurableDGraphRuntime):
    """P0+P1 Runtime: pure #43 <=16 KiB Step-0 + EpistemicCoverageReceipt + closure-filtered read-only SQL views."""

    def __init__(self, conv: dict, comp_llm_diary: dict):
        super().__init__(conv, comp_llm_diary, include_pins=True, l1_inline_budget=0)
        self._last_spine_nids: list[str] = []
        self._fts_helper_db = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts_match_cache: dict[str, frozenset[int]] = {}
        self._init_closure_sql_views()

    def close(self) -> None:
        try:
            if getattr(self, "_fts_helper_db", None) is not None:
                self._fts_helper_db.close()
        finally:
            super().close()

    def _init_closure_sql_views(self) -> None:
        superseded_nids: set[str] = set()
        by_nid = {str(n["nid"]): n for n in self.nodes}
        for e in self.edges:
            if str(e.get("kind")) == "corrects":
                src, dst = _edge_endpoints(e)
                if src in by_nid and dst in by_nid and src != dst:
                    if "contradiction_claim" not in UP._tags(by_nid[src]):
                        superseded_nids.add(dst)
        self._active_d_count = sum(1 for n in self.nodes if str(n["nid"]) not in superseded_nids)

        with self.lock:
            self.db.execute(
                "CREATE TABLE v_visible_m0 ("
                "turn_idx INTEGER PRIMARY KEY, batch_num INTEGER, event_date TEXT, user_text TEXT, asst_text TEXT)"
            )
            m0_rows: list[tuple[int, int, str, str, str]] = []
            obs_rows: list[tuple[int, int, str, str, str, float, str]] = []
            for t in self.turns:
                ti = int(t["turn_idx"])
                bn = int(t.get("batch_num") or t.get("batch") or 0)
                ev_dates = t.get("event_dates") or []
                edate = str(ev_dates[0] if ev_dates else (t.get("session_date") or t.get("time_anchor") or ""))
                u_clean = " ".join(UC.SYNTH_MARKER_RE.sub("", str(t.get("user_text") or "")).split())
                a_clean = " ".join(str(t.get("asst_text") or "").split())
                m0_rows.append((ti, bn, edate, u_clean, a_clean))
                for m in _OBS_QTY_RE.finditer(u_clean):
                    raw_m = m.group(0).strip()
                    num_m = _NUM_PARSE_RE.search(raw_m)
                    if not num_m:
                        continue
                    try:
                        val = float(num_m.group(0).replace(",", ""))
                    except ValueError:
                        continue
                    lo = max(0, m.start() - 50)
                    hi = min(len(u_clean), m.end() + 70)
                    obs_rows.append((ti, bn, edate, "user", raw_m[:64], val, u_clean[lo:hi]))

            self.db.executemany(
                "INSERT INTO v_visible_m0(turn_idx, batch_num, event_date, user_text, asst_text) VALUES (?, ?, ?, ?, ?)",
                m0_rows,
            )

            self.db.execute(
                "CREATE TABLE v_active_d ("
                "nid TEXT PRIMARY KEY, batch_num INTEGER, event_date TEXT, turn_span TEXT, "
                "tags TEXT, is_pref INTEGER, title TEXT, text TEXT)"
            )
            d_rows: list[tuple[str, int, str, str, str, int, str, str]] = []
            for n in self.nodes:
                nid = str(n["nid"])
                if nid in superseded_nids:
                    continue
                bn = int(n.get("batch_num") or 0)
                nday = UP.node_day(n)
                tspan = UP._span(n)
                tgs = ",".join(UP._tags(n))
                is_pref = 1 if "preference" in UP._tags(n) else 0
                d_rows.append((nid, bn, nday, tspan, tgs, is_pref, str(n.get("title") or ""), str(n.get("text") or "")))
            self.db.executemany(
                "INSERT INTO v_active_d(nid, batch_num, event_date, turn_span, tags, is_pref, title, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                d_rows,
            )

            self.db.execute(
                "CREATE TABLE v_d_observations ("
                "obs_id INTEGER PRIMARY KEY AUTOINCREMENT, turn_idx INTEGER, batch_num INTEGER, "
                "event_date TEXT, role TEXT, metric_raw TEXT, metric_val REAL, snippet TEXT)"
            )
            if obs_rows:
                self.db.executemany(
                    "INSERT INTO v_d_observations(turn_idx, batch_num, event_date, role, metric_raw, metric_val, snippet) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    obs_rows,
                )

            self._fts_helper_db.execute(
                "CREATE VIRTUAL TABLE m0_porter USING fts5(ti UNINDEXED, b_num UNINDEXED, user_text, asst_text, tokenize='porter unicode61')"
            )
            self._fts_helper_db.executemany(
                "INSERT INTO m0_porter(ti, b_num, user_text, asst_text) VALUES (?, ?, ?, ?)",
                [(ti, bn, u_txt, a_txt) for (ti, bn, _, u_txt, a_txt) in m0_rows],
            )
            self.db.create_function("fts_match", 2, self._sql_fts_match, deterministic=True)

    def _porter_fts_turn_hits(self, raw_query: str, *, conjunctive: bool = True, user_only: bool = True) -> frozenset[int]:
        toks = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{3,}", str(raw_query or ""))
            if w.lower() not in _GENERIC_COVERAGE_WORDS and w.lower() not in _STOPWORDS
        ][:10]
        if not toks:
            return frozenset()
        op = " AND " if conjunctive else " OR "
        col_prefix = "user_text : " if user_only else ""
        expr = op.join(f'{col_prefix}"{t}"' for t in dict.fromkeys(toks))
        rows = self._fts_helper_db.execute("SELECT ti FROM m0_porter WHERE m0_porter MATCH ?", (expr,)).fetchall()
        if not rows and conjunctive and len(toks) >= 3:
            # Fallback to 2-of-N conjunctive pairs across rarest terms
            scored_toks: list[tuple[int, str]] = []
            for t in dict.fromkeys(toks):
                cnt = int(
                    self._fts_helper_db.execute(
                        "SELECT count(*) FROM m0_porter WHERE m0_porter MATCH ?",
                        (f'{col_prefix}"{t}"',),
                    ).fetchone()[0]
                )
                if cnt > 0:
                    scored_toks.append((cnt, t))
            scored_toks.sort()
            if len(scored_toks) >= 2:
                pair_expr = f'{col_prefix}"{scored_toks[0][1]}" AND {col_prefix}"{scored_toks[1][1]}"'
                rows = self._fts_helper_db.execute(
                    "SELECT ti FROM m0_porter WHERE m0_porter MATCH ?",
                    (pair_expr,),
                ).fetchall()
        return frozenset(int(r[0]) for r in rows)

    def _sql_fts_match(self, turn_idx: int | None, query_str: str | None) -> int:
        if turn_idx is None or not query_str:
            return 0
        q_key = str(query_str).strip().lower()
        if not q_key:
            return 0
        hits = self._fts_match_cache.get(q_key)
        if hits is None:
            hits = self._porter_fts_turn_hits(q_key, conjunctive=True, user_only=False)
            self._fts_match_cache[q_key] = hits
        return 1 if int(turn_idx) in hits else 0

    def compute_conjunctive_coverage(self, question: str, step0_turn_hits: list[int] | None = None) -> dict:
        """Compute high-IDF conjunctive entity-attribute session coverage ($0, zero 1-word OR false positives)."""
        toks = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{3,}", str(question or ""))
            if w.lower() not in _GENERIC_COVERAGE_WORDS and w.lower() not in _STOPWORDS
        ]
        unique_toks = list(dict.fromkeys(toks))[:12]
        n_batches = max(1, len(self.batch_nums))
        max_df_turns = max(8, int(len(self.turns) * 0.35))

        with self.lock:
            tok_turns: list[tuple[int, str, set[int]]] = []
            for t in unique_toks:
                rows = self._fts_helper_db.execute(
                    "SELECT ti FROM m0_porter WHERE m0_porter MATCH ?",
                    (f'user_text : "{t}"',),
                ).fetchall()
                tset = {int(r[0]) for r in rows}
                if 0 < len(tset) <= max_df_turns:
                    tok_turns.append((len(tset), t, tset))
                elif len(tset) == 0:
                    tok_turns.append((0, t, set()))

        zero_df_specific = [t for df_c, t, _ in tok_turns if df_c == 0]
        nonzero = [(df_c, t, tset) for df_c, t, tset in tok_turns if df_c > 0]
        nonzero.sort(key=lambda x: x[0])

        # If the question contains >=1 specific non-generic attribute token that NEVER appears anywhere in user turns
        # and fewer than 2 surviving specific tokens co-occur, conjunctive coverage is 0 (suppressing abstention false positives).
        conj_turns: set[int] = set()
        if len(nonzero) >= 2 and not (zero_df_specific and len(nonzero) == 1):
            # Require co-occurrence of the top-2 rarest present tokens (or any pair among top-3 rarest tokens)
            top_sets = [x[2] for x in nonzero[:4]]
            for i in range(len(top_sets)):
                for j in range(i + 1, len(top_sets)):
                    conj_turns |= (top_sets[i] & top_sets[j])
            if zero_df_specific and len(nonzero) <= 2 and len(zero_df_specific) >= 2:
                conj_turns = set()
        elif len(nonzero) == 1 and not zero_df_specific:
            conj_turns = set(nonzero[0][2])

        conj_batches = sorted({int(self.turns[ti].get("batch_num") or 0) for ti in conj_turns if 0 <= ti < len(self.turns)})
        step0_batches = {
            int(self.turns[ti].get("batch_num") or 0)
            for ti in (step0_turn_hits or [])
            if 0 <= ti < len(self.turns)
        }
        uninspected_batches = [b for b in conj_batches if b not in step0_batches]
        return {
            "total_sessions": n_batches,
            "conjunctive_hit_sessions": len(conj_batches),
            "conjunctive_batches": conj_batches,
            "step0_covered_sessions": len(set(conj_batches) & step0_batches),
            "uninspected_batches": uninspected_batches,
        }

    def spine_frame(self, question: str) -> tuple[str, list[str]]:
        txt, nids = super().spine_frame(question)
        self._last_spine_nids = list(nids)
        return txt, nids

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        base_txt, hits = super().question_frame(question)
        if not is_exhaustive_multisession_query(question):
            return base_txt, hits
        cov = self.compute_conjunctive_coverage(question, step0_turn_hits=hits)
        if cov["conjunctive_hit_sessions"] <= 0:
            return base_txt, hits
        delivered_d = len(set(self._last_spine_nids) | set(self.pin_meta.get("delivered_nids") or ()))
        deferred_d = max(0, self._active_d_count - min(self._active_d_count, delivered_d))
        uninsp_str = ",".join(f"B{b}" for b in cov["uninspected_batches"][:10]) or "none"
        receipt = (
            f"[CoverageReceipt conjunctive_hit_sessions={cov['conjunctive_hit_sessions']}/{cov['total_sessions']} "
            f"step0_sessions={cov['step0_covered_sessions']} "
            f"uninspected_conjunctive_batches=[{uninsp_str}] "
            f"active_d_slots={min(self._active_d_count, delivered_d)}/{self._active_d_count} "
            f"deferred_d_slots={deferred_d}]"
        )
        return f"{base_txt}\n{receipt}", hits

    def query_hypergraph_sql(self, sql_query: str, max_rows: int = 45, max_bytes: int = 24_000) -> str:
        err = validate_readonly_closure_sql(sql_query)
        if err:
            return f"query_hypergraph_sql rejected (fail-closed): {err}"

        def _authorizer(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                tbl = (arg1 or "").lower()
                if tbl in _DEFAULT_ALLOWED_CLOSURE_VIEWS or tbl.startswith("sqlite_temp"):
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY

        t_start = time.monotonic()

        def _progress() -> int:
            return 1 if (time.monotonic() - t_start) > 1.5 else 0

        with self.lock:
            self.db.set_authorizer(_authorizer)
            self.db.set_progress_handler(_progress, 20_000)
            try:
                cur = self.db.execute(sql_query)
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(max_rows + 1)
            except Exception as exc:  # noqa: BLE001
                return f"query_hypergraph_sql error: {str(exc)[:220]}"
            finally:
                self.db.set_authorizer(None)
                self.db.set_progress_handler(None, 0)

        truncated_rows = len(rows) > max_rows
        shown_rows = rows[:max_rows]
        lines = [f"query_hypergraph_sql ({len(shown_rows)} rows; columns={cols}):"]
        used = UC.nb(lines[0]) + 1
        delivered = 0
        for r in shown_rows:
            obj = {}
            for c, val in zip(cols, r):
                sval = str(val) if isinstance(val, str) else val
                if isinstance(sval, str) and len(sval) > 360:
                    sval = sval[:357] + "..."
                obj[c] = sval
            ln = json.dumps(obj, ensure_ascii=False)
            if used + UC.nb(ln) + 1 > max_bytes - 220:
                truncated_rows = True
                break
            lines.append(ln)
            used += UC.nb(ln) + 1
            delivered += 1

        receipt = (
            f"[SQLQueryReceipt rows_returned={delivered} truncated={'true' if truncated_rows else 'false'} "
            f"closure_filtered=true]"
        )
        lines.append(receipt)
        return "\n".join(lines)

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        if obj.get("action") == "query_hypergraph_sql":
            return self.query_hypergraph_sql(str(obj.get("sql") or "")), []
        return super().tool(obj, st)


def answer_closure_sql_dgraph(
    rt: ClosureSQLDiscriminativeRuntime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
    *,
    raw_model_call_4k: Callable[[int, list[dict], Callable[[str], str | None]], dict] | None = None,
) -> tuple[str, dict]:
    """Intent-gated P0+P1 runtime: pure #43 on single-fact/abstention/CR probes; conjunctive CoverageReceipt + Porter-FTS SQL on exhaustive multi-session probes."""
    if not is_exhaustive_multisession_query(probe["question"]):
        mc_clean = raw_model_call_4k if raw_model_call_4k is not None else model_call
        return RDA.answer_configurable_dgraph(rt, probe, mc_clean)

    st = {
        "default_scope": "all" if UP.YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    spine_txt = rt.spine_frame(probe["question"])[0] if not rt.l1_inline else ""
    qframe, frame_turns = rt.question_frame(probe["question"])
    parts: list[str] = []
    if rt.include_pins and rt.conv_block:
        parts.append(rt.conv_block)
    parts.append(rt.spine)
    if not rt.l1_inline:
        parts.append(spine_txt)
    parts.append(qframe)
    parts.append(f"=== USER QUESTION ===\n{probe['question']}")
    user_content = "\n\n".join(parts)

    prefix_parts = ([rt.conv_block] if (rt.include_pins and rt.conv_block) else []) + [rt.spine]
    prefix_bytes = UC.nb(SYSTEM_CLOSURE_SQL) + UC.nb("\n\n".join(prefix_parts)) + 2
    msgs = [
        {"role": "system", "content": SYSTEM_CLOSURE_SQL},
        {"role": "user", "content": user_content},
    ]
    step0_bytes = UC.nb(user_content)

    # Adaptive tool-round cap strictly on exhaustive multi-session queries: 9 @ <=250 turns, 10 @ >250 turns
    n_turns = len(rt.turns)
    max_rounds = 9 if n_turns <= 250 else 10

    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(max_rounds + 1):
        validator = make_closure_sql_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = UC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        "(query_hypergraph_sql, read_turns, search_m0, scan_d_all, scan_timeline, or inspect_d_closure)."
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == max_rounds:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": UP.FORCE_FINAL}],
                make_closure_sql_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = UC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": UC.nb(obs),
                "turns": shown,
            }
        )
        left = max_rounds - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{max_rounds} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    mode = mode if mode in UC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = UC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": frame_turns,
        "l1_inline": rt.l1_inline,
        "l1_bytes": rt.l1_bytes,
        "pin_bytes": rt.pin_meta["bytes"],
        "step0_bytes": step0_bytes,
        "prefix_bytes": prefix_bytes,
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 6),
    }
    return ans, tele


def answer_no_d_m0_fts5(
    m0_rt: WB.M0FTS5Runtime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Run bare M0-FTS5 without any D-Graph spine or pins (paired same-reader baseline)."""
    st = {
        "default_scope": "all" if WB.YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    qframe, frame_turns = m0_rt.question_frame(probe["question"])
    user_s0 = f"{m0_rt.m0['manifest']}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"
    msgs = [
        {"role": "system", "content": WB.SYSTEM_M0_FTS5},
        {"role": "user", "content": user_s0},
    ]
    step0_bytes = UC.nb(user_s0)
    prefix_bytes = UC.nb(WB.SYSTEM_M0_FTS5) + UC.nb(m0_rt.m0["manifest"]) + 2

    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    def _make_val(step: int) -> Callable[[str], str | None]:
        def _v(txt: str) -> str | None:
            try:
                obj = UC.parse_json_loose(txt)
            except Exception as e:  # noqa: BLE001
                return f"bad_json:{e}"
            if not isinstance(obj, dict):
                return "not_dict"
            act = obj.get("action")
            if act not in WB.M0_ACTIONS:
                return f"bad_action:{act}"
            if act == "final" and step > 0 and not str(obj.get("response") or "").strip():
                return "empty_final_response"
            return None

        return _v

    for step in range(UP.MAX_TOOL_ROUNDS + 1):
        rec = model_call(step, msgs, _make_val(step))
        recs.append(rec)
        try:
            obj = UC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": 'Step-0 final is disallowed: verify evidence with search_m0, read_turns, or scan_timeline before emitting "final".',
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == UP.MAX_TOOL_ROUNDS:
            rec_f = model_call(step + 1, msgs + [{"role": "user", "content": UP.FORCE_FINAL}], _make_val(step + 1))
            recs.append(rec_f)
            forced = True
            try:
                final = UC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = m0_rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": UC.nb(obs),
                "turns": shown,
            }
        )
        left = UP.MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{UP.MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    mode = mode if mode in UC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = UC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": frame_turns,
        "l1_inline": False,
        "l1_bytes": 0,
        "pin_bytes": 0,
        "step0_bytes": step0_bytes,
        "prefix_bytes": prefix_bytes,
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 6),
    }
    return ans, tele


def _run_arm_scale(
    arm_key: str,
    scale: str,
    target_pids: list[str],
    *,
    mode: str,
    ledger: BES.AblationLedger,
    stats: collections.Counter,
    workers: int = WORKERS,
) -> tuple[dict, dict | None]:
    out_path = CACHE_DIR / "results" / f"{arm_key}_{scale}_ds.json"
    convs = BES.load_beam_convs(scale, BES.VIRGIN_SPLITS[scale])
    all_probes = {p["probe_id"]: p for p in UC.extract_probes(convs)}
    probes = [all_probes[pid] for pid in target_pids]
    needed_cids = sorted({p["conv_id"] for p in probes}, key=int)
    convs_sub = [c for c in convs if str(c["conversation_id"]) in set(needed_cids)]

    agg_comp: dict | None = None
    if mode in ("disc16k_llm", "disc16k_det", "harness16k_llm", "p0_p1_sql16k_llm", "p0_p1_paged16k_llm"):
        compaction_stats: list[dict] = []
        for c in convs_sub:
            cid = str(c["conversation_id"])
            raw_diary = RDV.build_deterministic_dgraph(c) if mode == "disc16k_det" else BES.load_beam_diary(scale, cid)
            _, c_st = compact_diary_supplements(raw_diary, max_supplements=2)
            compaction_stats.append({"cid": cid, **c_st})
        agg_comp = {
            "nodes_before": sum(x["nodes_before"] for x in compaction_stats),
            "nodes_after": sum(x["nodes_after"] for x in compaction_stats),
            "compacted_clusters": sum(x["compacted_clusters"] for x in compaction_stats),
            "folded_nodes": sum(x["folded_nodes"] for x in compaction_stats),
            "anchor_turns_before": sum(x["anchor_turns_before"] for x in compaction_stats),
            "anchor_turns_after": sum(x["anchor_turns_after"] for x in compaction_stats),
        }

    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete" and sorted(existing.get("rows", {}).keys()) == sorted(target_pids):
            print(f"[{arm_key} {scale} ds] cached complete ({len(target_pids)} probes)", flush=True)
            return existing, agg_comp

    phase = f"{arm_key}_{scale}_ds"
    ledger.phase = phase
    call_dir = CACHE_DIR / "calls" / phase

    m0_rts: dict[str, WB.M0FTS5Runtime] = {}
    dg_rts: dict[str, RDA.ConfigurableDGraphRuntime] = {}
    t0 = time.monotonic()
    try:
        for c in convs_sub:
            cid = str(c["conversation_id"])
            if mode == "no_d":
                m0_rts[cid] = WB.M0FTS5Runtime(c)
            elif mode == "full96k_llm":
                dg_rts[cid] = RDA.ConfigurableDGraphRuntime(c, BES.load_beam_diary(scale, cid), include_pins=True, l1_inline_budget=96_000)
            elif mode == "disc16k_llm":
                comp_diary, _ = compact_diary_supplements(BES.load_beam_diary(scale, cid), max_supplements=2)
                dg_rts[cid] = RDA.ConfigurableDGraphRuntime(c, comp_diary, include_pins=True, l1_inline_budget=0)
            elif mode == "disc16k_det":
                comp_diary, _ = compact_diary_supplements(RDV.build_deterministic_dgraph(c), max_supplements=2)
                dg_rts[cid] = RDA.ConfigurableDGraphRuntime(c, comp_diary, include_pins=True, l1_inline_budget=0)
            elif mode == "harness16k_llm":
                comp_llm, _ = compact_diary_supplements(BES.load_beam_diary(scale, cid), max_supplements=2)
                comp_det, _ = compact_diary_supplements(RDV.build_deterministic_dgraph(c), max_supplements=2)
                dg_rts[cid] = HarnessGuidedDiscriminativeRuntime(c, comp_llm, comp_det)
            elif mode == "p0_p1_sql16k_llm":
                comp_llm, _ = compact_diary_supplements(BES.load_beam_diary(scale, cid), max_supplements=2)
                dg_rts[cid] = ClosureSQLDiscriminativeRuntime(c, comp_llm)
            elif mode == "p0_p1_paged16k_llm":
                comp_llm, _ = compact_diary_supplements(BES.load_beam_diary(scale, cid), max_supplements=2)
                dg_rts[cid] = UniformPagedM0DiscriminativeRuntime(c, comp_llm)
            else:
                raise ValueError(f"unknown mode {mode}")

        answers: dict[str, str] = {}
        teles: dict[str, dict] = {}
        errors: dict[str, str] = {}
        stop = threading.Event()

        first_by_cid: dict[str, dict] = {}
        for p in probes:
            first_by_cid.setdefault(p["conv_id"], p)
        warm_pids = {p["probe_id"] for p in first_by_cid.values()}

        def _one(p: dict) -> None:
            pid = p["probe_id"]
            if stop.is_set():
                errors[pid] = "skipped_after_stop"
                return
            cid = p["conv_id"]

            def _make_mc(mtoks: int) -> Callable[[int, list[dict], Callable[[str], str | None]], dict]:
                def _mc_inner(step: int, msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                    body = make_ds_reader_body(msgs, max_tokens=mtoks)
                    fname = f"{pid}_s{step}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                    ro_fb = (
                        (CACHE_DIR / "calls" / f"3_discriminative_16k_inline_llm_d_search_{scale}_ds" / fname,)
                        if mode == "p0_p1_sql16k_llm"
                        else ()
                    )
                    return BES.call_cached_llm_impl(
                        call_dir / fname,
                        body,
                        ledger=ledger,
                        stats=stats,
                        validator=validator,
                        readonly_fallbacks=ro_fb,
                        tries=4,
                        timeout=60,
                    )

                return _mc_inner

            _mc = _make_mc(12288 if mode == "p0_p1_sql16k_llm" else 4096)
            _mc_4k = _make_mc(4096)

            try:
                if mode == "no_d":
                    ans, tele = answer_no_d_m0_fts5(m0_rts[cid], p, _mc_4k)
                elif mode == "p0_p1_sql16k_llm":
                    ans, tele = answer_closure_sql_dgraph(dg_rts[cid], p, _mc, raw_model_call_4k=_mc_4k)  # type: ignore[arg-type]
                elif mode == "p0_p1_paged16k_llm":
                    ans, tele = answer_uniform_paged_dgraph(dg_rts[cid], p, _mc_4k)  # type: ignore[arg-type]
                else:
                    ans, tele = RDA.answer_configurable_dgraph(dg_rts[cid], p, _mc_4k)
                tele["is_warmup_probe"] = pid in warm_pids
                answers[pid] = ans
                teles[pid] = tele
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[pid] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[pid] = repr(exc)[:300]

        print(f"[{phase}] running {len(probes)} probes (workers={workers})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(first_by_cid)))) as ex:
            list(ex.map(_one, first_by_cid.values()))
        rest = [p for p in probes if p["probe_id"] not in warm_pids]
        if rest:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_one, rest))

        if errors:
            raise RuntimeError(f"Errors in {phase}: {dict(list(errors.items())[:5])}")

        ledger.phase = f"{phase}_judge"
        ro_nug_100 = (
            RUN_DIR / "cache_dgraph_ablation" / "judge_beam" / "100k_official_nuggets",
            RUN_DIR / "cache_det_vs_llm" / "judge_beam" / "100k_official_nuggets",
        ) + BES.BASE_READONLY_100K_NUGGET_DIRS
        ro_eq_100 = (
            RUN_DIR / "cache_dgraph_ablation" / "judge_beam" / "100k_official_eq",
            RUN_DIR / "cache_det_vs_llm" / "judge_beam" / "100k_official_eq",
        ) + BES.BASE_READONLY_100K_EQ_DIRS
        ro_scale = (
            RUN_DIR / "cache_dgraph_ablation" / "judge_beam",
            RUN_DIR / "cache_det_vs_llm" / "judge_beam",
        ) + BES.READONLY_SCALE_JUDGE_ROOTS

        scored = BES.score_probes_beam_impl(
            scale,
            probes,
            answers,
            cache_dir=CACHE_DIR,
            readonly_100k_nugget_dirs=ro_nug_100,
            readonly_100k_eq_dirs=ro_eq_100,
            readonly_scale_roots=ro_scale,
            ledger=ledger,
            stats=stats,
            workers=workers,
        )
        rows: dict[str, dict] = {}
        for p in probes:
            pid = p["probe_id"]
            rows[pid] = {
                **scored[pid],
                **teles[pid],
                "answer": answers[pid],
                "question": p["question"],
                "scale": scale,
                "cluster_id": f"{scale}:c{scored[pid]['cid']}",
            }
        summ = RDA.summarize_beam_rows(rows)
        doc = {
            "status": "complete",
            "arm": arm_key,
            "scale": scale,
            "n_probes": len(rows),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "settled_total_usd": round(ledger.settled(), 4),
            "rows": rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[{phase}] COMPLETE in {doc['elapsed_s']}s | item={summ['per_item']:.2f}% off={summ['official']:.2f}% "
            f"| step0={summ['telemetry']['step0_bytes_mean']:.0f}B | settled=${ledger.settled():.4f}",
            flush=True,
        )
        return doc, agg_comp
    finally:
        for r in m0_rts.values():
            r.close()
        for r in dg_rts.values():
            r.close()


def run_benchmark(*, live: bool = False) -> dict:
    if not live:
        if not SUMMARY_OUT.is_file():
            raise RuntimeError(f"{SUMMARY_OUT} missing; run with --live first")
        return json.loads(SUMMARY_OUT.read_text(encoding="utf-8"))

    selected_pids = RDA.select_beam_stratified_probes(per_cat_per_scale=2, seed=SEED)
    ledger = BES.AblationLedger(
        path=LEDGER_PATH,
        lock_path=LOCK_PATH,
        cap=HARD_CAP_USD,
        dry=False,
        price={BES.DS: BES.PRICE[BES.DS]},
    )
    stats: collections.Counter = collections.Counter()

    arm_specs = (
        ("1_no_d_m0_fts5", "no_d"),
        ("2_full_llm_dgraph_96k_inline", "full96k_llm"),
        ("3_discriminative_16k_inline_llm_d_search", "disc16k_llm"),
        ("4_discriminative_16k_inline_det_d_search", "disc16k_det"),
        ("5_harness_guided_dual_seed_even_hop_16k", "harness16k_llm"),
        ("6_p0_p1_coverage_receipt_closure_sql_16k", "p0_p1_sql16k_llm"),
        ("7_p0_p1_uniform_paged_m0_search_16k", "p0_p1_paged16k_llm"),
    )

    by_arm_scale: dict[str, dict[str, dict[str, dict]]] = {k: {} for k, _ in arm_specs}
    comp_llm_by_scale: dict[str, dict] = {}
    comp_det_by_scale: dict[str, dict] = {}

    for scale in ("100k", "500k", "1m"):
        for arm_name, mode in arm_specs:
            doc, comp = _run_arm_scale(
                arm_name,
                scale,
                selected_pids[scale],
                mode=mode,
                ledger=ledger,
                stats=stats,
                workers=WORKERS,
            )
            by_arm_scale[arm_name][scale] = doc["rows"]
            if mode == "disc16k_llm" and comp is not None:
                comp_llm_by_scale[scale] = comp
            elif mode == "disc16k_det" and comp is not None:
                comp_det_by_scale[scale] = comp

    pooled_rows = {arm_name: BES.pool_beam_rows(by_arm_scale[arm_name]) for arm_name, _ in arm_specs}
    p_no_d = pooled_rows["1_no_d_m0_fts5"]
    p_full_96k = pooled_rows["2_full_llm_dgraph_96k_inline"]
    p_disc_llm = pooled_rows["3_discriminative_16k_inline_llm_d_search"]
    p_disc_det = pooled_rows["4_discriminative_16k_inline_det_d_search"]
    p_harness = pooled_rows["5_harness_guided_dual_seed_even_hop_16k"]
    p_p0_p1_sql = pooled_rows["6_p0_p1_coverage_receipt_closure_sql_16k"]
    p_p0_p1_paged = pooled_rows["7_p0_p1_uniform_paged_m0_search_16k"]

    report = {
        "schema_version": "smash.discriminative_inline_benchmark.v1",
        "experiment": "beam-60probe-discriminative-16k-inline-and-supplement-compaction-ds",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issue_ref": "buildsense-ai/SMASH#43",
        "recommended_production_arm": OPTIMAL_PRODUCTION_ARM,
        "step0_ablation_diagnosis": (
            "Historical 60-probe evaluation frozen at fc168294: Arm 7 (7_p0_p1_uniform_paged_m0_search_16k: "
            "AuthorizedM0Snapshot with Well-Founded Stratified Fixed-Point D closure + uniform role-scoped cursor-paged "
            "search_m0 + ReadExcerpt/ReadVerbatim neutral SearchReceipt, 16,000 B pin budget, zero query-type retrieval "
            "routing, and zero YOU_ASST_RE) reaches 81.12% pooled official macro (84.67% per-item) vs Arm 3 80.77% "
            "(+0.34 pp unrounded; paired conversation-cluster 95% interval [-2.69, +2.65] pp, 6W/7L/47T official), with "
            "the lowest prompt token volume among LLM-diary arms (4,637,992 tokens, -43.4% vs 96 KiB inline 8,199,888; "
            "M0-only uses 2,683,513) and 15,900.9 B pooled mean Step-0 user payload (18.4-23.3 kB at 1M including spine "
            "and question frame). Arm 3 (84.72% / 80.77%, 100.0% ABS, 84.56% official at 1M) remains the archival "
            "baseline pointer, while Arm 6 (86.05% / 82.68%) remains a controlled query-scoped diagnostic ablation."
        ),
        "sampling_protocol": {
            "seed": SEED,
            "n_total": 60,
            "per_scale": 20,
            "per_category_total": 6,
            "reader_model": READER_MODEL,
            "reader_temperature": 0,
            "official_judge_model": BES.DS,
            "judge_temperature": 0,
            "l1_inline_budget_bytes": 0,
            "pin_budget_bytes": 16000,
            "max_supplements_per_cluster": 2,
        },
        "supplement_compaction_audit": {
            "llm_dgraph": comp_llm_by_scale,
            "det_dgraph": comp_det_by_scale,
        },
        "pooled_60": {
            "arms": {arm_name: RDA.summarize_beam_rows(pooled_rows[arm_name]) for arm_name, _ in arm_specs},
            "paired_comparisons": {
                "disc_llm_vs_full_96k_per_item": BES.paired_beam_bootstrap(p_disc_llm, p_full_96k, "item", seed=SEED),
                "disc_llm_vs_full_96k_official": BES.paired_beam_bootstrap(p_disc_llm, p_full_96k, "off", seed=SEED),
                "disc_llm_vs_no_d_per_item": BES.paired_beam_bootstrap(p_disc_llm, p_no_d, "item", seed=SEED),
                "disc_det_vs_full_96k_per_item": BES.paired_beam_bootstrap(p_disc_det, p_full_96k, "item", seed=SEED),
                "disc_det_vs_full_96k_official": BES.paired_beam_bootstrap(p_disc_det, p_full_96k, "off", seed=SEED),
                "disc_det_vs_no_d_per_item": BES.paired_beam_bootstrap(p_disc_det, p_no_d, "item", seed=SEED),
                "harness_guided_vs_full_96k_per_item": BES.paired_beam_bootstrap(p_harness, p_full_96k, "item", seed=SEED),
                "harness_guided_vs_full_96k_official": BES.paired_beam_bootstrap(p_harness, p_full_96k, "off", seed=SEED),
                "harness_guided_vs_disc_llm_per_item": BES.paired_beam_bootstrap(p_harness, p_disc_llm, "item", seed=SEED),
                "harness_guided_vs_no_d_per_item": BES.paired_beam_bootstrap(p_harness, p_no_d, "item", seed=SEED),
                "p0_p1_sql_vs_full_96k_per_item": BES.paired_beam_bootstrap(p_p0_p1_sql, p_full_96k, "item", seed=SEED),
                "p0_p1_sql_vs_full_96k_official": BES.paired_beam_bootstrap(p_p0_p1_sql, p_full_96k, "off", seed=SEED),
                "p0_p1_sql_vs_disc_llm_per_item": BES.paired_beam_bootstrap(p_p0_p1_sql, p_disc_llm, "item", seed=SEED),
                "p0_p1_sql_vs_disc_llm_official": BES.paired_beam_bootstrap(p_p0_p1_sql, p_disc_llm, "off", seed=SEED),
                "p0_p1_sql_vs_no_d_per_item": BES.paired_beam_bootstrap(p_p0_p1_sql, p_no_d, "item", seed=SEED),
                "p0_p1_sql_vs_no_d_official": BES.paired_beam_bootstrap(p_p0_p1_sql, p_no_d, "off", seed=SEED),
                "p0_p1_paged_vs_full_96k_per_item": BES.paired_beam_bootstrap(p_p0_p1_paged, p_full_96k, "item", seed=SEED),
                "p0_p1_paged_vs_full_96k_official": BES.paired_beam_bootstrap(p_p0_p1_paged, p_full_96k, "off", seed=SEED),
                "p0_p1_paged_vs_disc_llm_per_item": BES.paired_beam_bootstrap(p_p0_p1_paged, p_disc_llm, "item", seed=SEED),
                "p0_p1_paged_vs_disc_llm_official": BES.paired_beam_bootstrap(p_p0_p1_paged, p_disc_llm, "off", seed=SEED),
                "p0_p1_paged_vs_no_d_per_item": BES.paired_beam_bootstrap(p_p0_p1_paged, p_no_d, "item", seed=SEED),
                "p0_p1_paged_vs_no_d_official": BES.paired_beam_bootstrap(p_p0_p1_paged, p_no_d, "off", seed=SEED),
            },
        },
        "by_scale": {
            scale: {arm_name: RDA.summarize_beam_rows(by_arm_scale[arm_name][scale]) for arm_name, _ in arm_specs}
            for scale in ("100k", "500k", "1m")
        },
        "ledger_settled_usd": round(ledger.settled(), 4),
        "call_stats": dict(stats),
    }
    SUMMARY_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    live = "--live" in sys.argv[1:]
    rep = run_benchmark(live=live)
    arms = rep["pooled_60"]["arms"]
    for name, s in arms.items():
        print(
            f"{name:44s} | item={s['per_item']:6.2f}% | off={s['official']:6.2f}% "
            f"| step0={s['telemetry']['step0_bytes_mean']:7.1f}B | ptok={s['telemetry']['prompt_tokens']:,}",
            flush=True,
        )
    print(f"settled_usd=${rep.get('ledger_settled_usd', 0.0):.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
