#!/usr/bin/env python3
"""3-Way Differential Parity Verifier for SMASH Mandatory-Disclosure Closure, Gate & Withheld Algebra.

Verifies 100% set-exact differential parity across 520+ test cases (20 deterministic corner-case
topologies + 500 seeded randomized multi-hop multi-document graphs, plus dedicated multi-revision
snapshot and contract-boundary unit tests) comparing three independent implementations:

  (a) Lean 4 (`SmashFormal.Closure.readClosure`, `readDelivery`, `SmashFormal.Gate.gateEval` /
      `closureHealthy` W^up_T, and `SmashFormal.Guard.withheldSet` W*_T via `lean-closure-cli`
      and `lean-guard`),
  (b) Python SMASH Unified Pull Reader (`Runtime.closure_bfs_py` imported directly from
      `experiments/beam-unified/unified_pull.py`, paired with its all-or-nothing provenance/budget
      filter, cross-track candidate gate, and W^up_T / W*_T set derivations),
  (c) Go `core/guard` (`core/cmd/pledge-guard` checking per-seed & multi-seed closure reachability
      over `{requires, corrects, supplements}`, own-closure fault detection W^up_T, task-scoped
      `Withheld` W*_T, and call-scoped vs task-scoped action blocking).

Contract Boundary (Documented Explicitly):
  1. Shared `{requires, corrects, supplements}` vocabulary with head incoming backlinks:
     Over pinned head-revision graphs across arbitrary documents (with outgoing `requires`,
     bidirectional `corrects`/`supplements`, current-head cross-document backlinks, and weak links
     `{related, continues, derived_from, used}` excluded), Lean 4 (`SmashFormal`), Python
     (`unified_pull.Runtime.closure_bfs_py`), and Go (`core/guard`) are 100% set-identical on
     Cl_T(S), W^up_T, and W*_T.
  2. Multi-revision snapshots & dangling anchors:
     `SmashFormal.Closure` additionally models historical non-head revisions (where superseded
     non-head cross-document backlinks do not fire and `entryRemoved`/`entryRetired` check head
     status) and depth-16 projection lineage (`Visible_T`). In `unified_pull.Runtime`, edges are
     indexed over materialized Diary nodes (`u in self.meta and v in self.meta`), while dangling
     mandatory links to missing anchors fail closed in Lean `readClosure`, Go `guard.Withheld`,
     and Python's all-or-nothing provenance check.
  3. `pgstore` `supersedes` extension & frontier quotienting:
     `pgstore/closure.go` (`stage`) additionally treats `supersedes` as a symmetric mandatory-
     disclosure kind alongside `corrects`, while `pgstore/optimizations.go` (`ReadClosureFrontier`)
     and `SmashFormal/Optimizations.lean` (`frontierQuotient`, `supersessionChain_constant_one_for_all_days`)
     quotient self-contained `supersedes` chains to their O(1) active maximal frontier. Neither
     Python `unified_pull.py` nor Go `core/guard` includes a separate `supersedes` edge kind
     (supersession in OKF Diaries is encoded via `corrects` with same-tier pin guards).
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest
from typing import Any

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "experiments" / "beam-unified"))

import unified_pull as UP  # noqa: E402

REQUIRED_KINDS = ("requires", "corrects", "supplements")
BIDIR_KINDS = ("corrects", "supplements")
WEAK_KINDS = ("related", "continues", "derived_from", "used")
ALL_LINK_KINDS = REQUIRED_KINDS + WEAK_KINDS

GENEROUS_BUDGETS = {
    "nodes": 256,
    "edges": 2048,
    "doc_bytes": 1_048_576,
    "encoded_bytes": 1_048_576,
}

DEFAULT_GATE_LIMITS = {
    "max_candidates": 256,
    "max_entries": 512,
    "closure": dict(GENEROUS_BUDGETS),
}


def anchor_id(a: dict[str, Any]) -> str:
    return f"{a['doc']}@{int(a['rev'])}:{a['eid']}"


def parse_anchor_id(aid: str) -> dict[str, Any]:
    doc_rev, eid = aid.split(":", 1)
    doc, rev_s = doc_rev.rsplit("@", 1)
    return {"doc": doc, "rev": int(rev_s), "eid": eid}


def edge_tuple(e: dict[str, Any]) -> tuple[str, str, str]:
    src = e["src"] if isinstance(e["src"], str) else anchor_id(e["src"])
    dst = e["dst"] if isinstance(e["dst"], str) else anchor_id(e["dst"])
    return (str(e["kind"]), src, dst)


def clean_go_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "GOROOT"}
    env["CGO_ENABLED"] = "0"
    env["GOWORK"] = "off"
    return env


def resolve_lean_closure_cli() -> pathlib.Path:
    exe = HERE / ".lake" / "build" / "bin" / "lean-closure-cli"
    if not exe.exists():
        raise FileNotFoundError(
            f"lean-closure-cli binary not built at {exe}; run `lake build lean-closure-cli` first"
        )
    return exe


def resolve_lean_guard_cli() -> pathlib.Path:
    exe = HERE / ".lake" / "build" / "bin" / "lean-guard"
    if not exe.exists():
        raise FileNotFoundError(
            f"lean-guard binary not built at {exe}; run `lake build lean-guard` first"
        )
    return exe


# ---------------------------------------------------------------------------
# Python Reference Model Built Around Imported `unified_pull.Runtime.closure_bfs_py`
# ---------------------------------------------------------------------------


def py_projection_reason(snap: dict[str, Any], pid: str) -> str | None:
    """Exact depth-16 lineage provenance check matching `SmashFormal.Closure.projectionReason`."""
    sources = {s["source_id"]: s for s in snap["sources"]}
    projs = {p["projection_id"]: p for p in snap["projections"]}
    cur = pid
    for rem in range(15, -1, -1):
        p = projs.get(cur)
        if p is None:
            return "missing_projection"
        s = sources.get(p["source_id"])
        if s is None:
            return "missing_source"
        if bool(s.get("withdrawn", False)):
            return "withdrawn_source"
        slice_text = p["slice_text"]
        if slice_text not in s["content"] or f"H:{slice_text}" != p["digest"]:
            return "content_drift"
        parent = p.get("parent_id")
        if parent is None:
            return None
        if rem == 0:
            return "depth_exceeded"
        cur = parent
    return "depth_exceeded"


def py_revision_reason(snap: dict[str, Any], doc: str, rev: int) -> str | None:
    items = [m for m in snap["manifests"] if m["doc"] == doc and int(m["rev"]) == int(rev)]
    if not items:
        return "missing_revision"
    for m in items:
        r = py_projection_reason(snap, m["projection_id"])
        if r is not None:
            return r
    return None


def py_check_entry_live(snap: dict[str, Any], a: dict[str, Any]) -> tuple[bool, int, str | None]:
    entries = {anchor_id(e): e for e in snap["entries"]}
    heads = {h["doc"]: int(h["head_rev"]) for h in snap["heads"]}
    pinned = entries.get(anchor_id(a))
    if pinned is None:
        return (False, 0, "missing_entry")
    head_rev = heads.get(a["doc"])
    if head_rev is None:
        return (False, 0, "entry_removed")
    head_entry = entries.get(anchor_id({"doc": a["doc"], "rev": head_rev, "eid": a["eid"]}))
    if head_entry is None:
        return (False, 0, "entry_removed")
    if head_entry["status"] != "active":
        return (False, 0, "entry_retired")
    return (True, int(pinned["body_bytes"]), None)


def py_entry_valid(snap: dict[str, Any], a: dict[str, Any]) -> bool:
    live, _, _ = py_check_entry_live(snap, a)
    return live and (py_revision_reason(snap, a["doc"], int(a["rev"])) is None)


def run_unified_pull_closure_bfs(
    case_id: str,
    entry_ids: list[str],
    raw_links: list[dict[str, Any]],
    seed_ids: list[str],
) -> tuple[set[str], set[tuple[str, str, str]], dict[str, set[str]]]:
    """Run imported `unified_pull.Runtime.closure_bfs_py` on the exact unmodified node & link list.

    Returns:
      - closure_nodes for `seed_ids`
      - closure_edges `(kind, src, dst)` for `seed_ids`
      - per_entry_closure `{eid: set(rt.closure_bfs_py([eid])[0])}` for every `eid` in `entry_ids`
    """
    conv = {
        "conversation_id": case_id,
        "chat": [
            [
                {"id": 1, "role": "user", "content": "parity probe", "time_anchor": "2024-01-01"},
                {"id": 2, "role": "assistant", "content": "acknowledged"},
            ]
        ],
    }
    diary = {
        "nodes": [
            {
                "nid": nid,
                "batch_num": 1,
                "day": "2024-01-01",
                "title": f"Entry {nid}",
                "text": f"[User] Entry body for {nid}",
                "tags": ["ops"],
                "turn_indices": [0],
            }
            for nid in entry_ids
        ],
        "edges": [
            {
                "kind": l["kind"],
                "source_nid": anchor_id(l["src"]),
                "target_nid": anchor_id(l["dst"]),
            }
            for l in raw_links
        ],
    }
    with UP.Runtime(conv, diary) as rt:
        got_nodes, got_edges = rt.closure_bfs_py(seed_ids)
        edge_set = {(e["kind"], e["source_nid"], e["target_nid"]) for e in got_edges}
        per_entry: dict[str, set[str]] = {}
        for nid in entry_ids:
            ns, _ = rt.closure_bfs_py([nid])
            per_entry[nid] = set(ns)
        return set(got_nodes), edge_set, per_entry


def py_evaluate_head_case(case: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a multi-document head-revision test case using `unified_pull.Runtime.closure_bfs_py`."""
    snap = case["snapshot"]
    budgets = case["budgets"]
    gate_limits = case["gate_limits"]
    entries_by_id = {anchor_id(e): e for e in snap["entries"]}
    entry_ids = list(entries_by_id.keys())
    seed_ids = [anchor_id(s) for s in case["seeds"]]

    # Invoke imported `experiments/beam-unified/unified_pull.py` `Runtime.closure_bfs_py`
    bfs_nodes, bfs_edges, per_entry_bfs = run_unified_pull_closure_bfs(
        case["id"], entry_ids, snap["links"], seed_ids
    )

    # Check whether any reachable node has a dangling mandatory link outside `entries_by_id`
    def has_dangling_target(node_set: set[str]) -> bool:
        for l in snap["links"]:
            s_id, d_id = anchor_id(l["src"]), anchor_id(l["dst"])
            if l["kind"] == "requires" and s_id in node_set and d_id not in entries_by_id:
                return True
            if l["kind"] in BIDIR_KINDS:
                if (s_id in node_set and d_id not in entries_by_id) or (
                    d_id in node_set and s_id not in entries_by_id
                ):
                    return True
        return False

    def eval_closure_for_nodes(
        c_nodes: set[str], c_edges: set[tuple[str, str, str]], seed_list: list[str], b: dict[str, int]
    ) -> dict[str, Any]:
        # Missing seed not in entries_by_id
        if any(s not in entries_by_id for s in seed_list) or has_dangling_target(c_nodes):
            if len(set(seed_list)) > b["nodes"]:
                return {"status": "budget_exceeded", "nodes": set(), "edges": set(), "budget_dim": "nodes"}
            return {"status": "withheld", "nodes": set(), "edges": set(), "budget_dim": None}

        # Check entry liveness across closure
        any_not_live = any(not py_check_entry_live(snap, entries_by_id[u])[0] for u in c_nodes)
        doc_bytes = sum(int(entries_by_id[u]["body_bytes"]) for u in c_nodes)
        enc_bytes = len(c_nodes) * 64 + len(c_edges) * 48

        if any_not_live:
            return {"status": "withheld", "nodes": set(), "edges": set(), "budget_dim": None}
        if len(c_nodes) > b["nodes"]:
            return {"status": "budget_exceeded", "nodes": set(), "edges": set(), "budget_dim": "nodes"}
        if len(c_edges) > b["edges"]:
            return {"status": "budget_exceeded", "nodes": set(), "edges": set(), "budget_dim": "edges"}
        if doc_bytes > b["doc_bytes"]:
            return {"status": "budget_exceeded", "nodes": set(), "edges": set(), "budget_dim": "doc_bytes"}
        if enc_bytes > b["encoded_bytes"]:
            return {"status": "budget_exceeded", "nodes": set(), "edges": set(), "budget_dim": "encoded_bytes"}

        # Provenance re-proof (`Visible_T`)
        any_prov_bad = any(
            py_revision_reason(snap, entries_by_id[u]["doc"], int(entries_by_id[u]["rev"])) is not None
            for u in c_nodes
        )
        if any_prov_bad:
            return {"status": "withheld", "nodes": set(), "edges": set(), "budget_dim": None}
        return {"status": "ok", "nodes": set(c_nodes), "edges": set(c_edges), "budget_dim": None}

    rc = eval_closure_for_nodes(bfs_nodes, bfs_edges, seed_ids, budgets)

    # Per-entry edges for `closureHealthy` under `gate_limits["closure"]`
    def edges_of_closure(node_set: set[str]) -> set[tuple[str, str, str]]:
        out: set[tuple[str, str, str]] = set()
        for l in snap["links"]:
            k = l["kind"]
            s_id, d_id = anchor_id(l["src"]), anchor_id(l["dst"])
            if k == "requires" and s_id in node_set and d_id in node_set:
                out.add((k, s_id, d_id))
            elif k in BIDIR_KINDS and s_id in node_set and d_id in node_set:
                out.add((k, s_id, d_id))
        return out

    heads = {h["doc"]: int(h["head_rev"]) for h in snap["heads"]}
    gate_b = gate_limits["closure"]

    w_up_all: set[str] = set()
    w_up_active: set[str] = set()
    for eid, ent in entries_by_id.items():
        c_ns = per_entry_bfs[eid]
        c_es = edges_of_closure(c_ns)
        healthy = eval_closure_for_nodes(c_ns, c_es, [eid], gate_b)["status"] == "ok"
        if not healthy:
            w_up_all.add(eid)
            if ent["status"] == "active" and heads.get(ent["doc"]) == int(ent["rev"]):
                w_up_active.add(eid)

    # W*_T (task-scoped failing-closure union over entry validity, matching Guard.withheldSet)
    valid_map = {eid: py_entry_valid(snap, ent) for eid, ent in entries_by_id.items()}
    w_star: set[str] = set()
    for eid in entry_ids:
        c_ns = per_entry_bfs[eid]
        if has_dangling_target(c_ns) or any(not valid_map.get(y, False) for y in c_ns):
            w_star |= c_ns

    # Cross-track Gate (`rowLevel` & `closureAware`) matching `SmashFormal.Gate.gateEval`
    projs_by_id = {p["projection_id"]: p for p in snap["projections"]}

    def backing_keys(pid: str) -> set[str]:
        keys: set[str] = set()
        cur: str | None = pid
        for _ in range(16):
            if cur is None:
                break
            p = projs_by_id.get(cur)
            if p is None:
                break
            keys.add(p["projection_id"])
            keys.add(p["source_id"])
            cur = p.get("parent_id")
        return keys

    def citing_active_head_entries(pid: str) -> list[str]:
        keys = backing_keys(pid)
        cited_docs: set[tuple[str, int]] = set()
        for doc, hrev in heads.items():
            for m in snap["manifests"]:
                if m["doc"] == doc and int(m["rev"]) == hrev:
                    p = projs_by_id.get(m["projection_id"])
                    if p is not None and (p["projection_id"] in keys or p["source_id"] in keys):
                        cited_docs.add((doc, hrev))
        out: list[str] = []
        for eid, ent in entries_by_id.items():
            if ent["status"] == "active" and (ent["doc"], int(ent["rev"])) in cited_docs:
                out.append(eid)
        return out

    cands = case["candidates"]
    if len(cands) > gate_limits["max_candidates"]:
        gate_row = {"status": "cap_exceeded", "mask": []}
        gate_ca = {"status": "cap_exceeded", "mask": []}
    else:
        row_mask = [py_projection_reason(snap, c["projection_id"]) is None for c in cands]
        gate_row = {"status": "ok", "mask": row_mask}
        distinct_cited: list[str] = []
        seen_cited: set[str] = set()
        for c, vis in zip(cands, row_mask):
            if vis:
                for ce in citing_active_head_entries(c["projection_id"]):
                    if ce not in seen_cited:
                        seen_cited.add(ce)
                        distinct_cited.append(ce)
        if len(distinct_cited) > gate_limits["max_entries"]:
            gate_ca = {"status": "cap_exceeded", "mask": []}
        else:
            ca_mask = [
                vis and all(ce not in w_up_active for ce in citing_active_head_entries(c["projection_id"]))
                for c, vis in zip(cands, row_mask)
            ]
            gate_ca = {"status": "ok", "mask": ca_mask}

    return {
        "structural_nodes": bfs_nodes,
        "structural_edges": bfs_edges,
        "read_closure": rc,
        "w_up_all": w_up_all,
        "w_up_active": w_up_active,
        "w_star": w_star,
        "gate_row_level": gate_row,
        "gate_closure_aware": gate_ca,
    }


# ---------------------------------------------------------------------------
# Subprocess Runners for Lean (`lean-closure-cli` & `lean-guard`) and Go (`pledge-guard`)
# ---------------------------------------------------------------------------


def run_lean_closure_batch(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lean_exe = resolve_lean_closure_cli()
    payload = "\n".join(json.dumps(c) for c in cases) + "\n"
    proc = subprocess.run([str(lean_exe)], input=payload, text=True, capture_output=True, check=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(cases):
        raise AssertionError(f"lean-closure-cli line mismatch: got {len(lines)}, want {len(cases)}")
    return [json.loads(ln) for ln in lines]


def build_guard_requests_for_case(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build 3 `pledge-guard` / `lean-guard` JSON requests for one snapshot case:
      1. `req_reach`: `kind="dependency"`, all records marked `valid=False`, one call citing `seeds`
         -> `blocks[0].triggers` equals the exact sorted reachable closure vertex set Cl_T(seeds)!
      2. `req_w_up`: `kind="dependency"`, records with actual `valid` flags, one call per entry `i`
         citing `[entry_i]` -> blocked call indices identify the exact own-closure fault set W^up_T!
      3. `req_w_star`: `kind="task"`, records with actual `valid` flags, one call per entry `i`
         citing `[entry_i]` -> blocked call indices & triggers identify the exact task-scoped W*_T!
    """
    snap = case["snapshot"]
    entry_ids = [anchor_id(e) for e in snap["entries"]]
    records_actual = [
        {"id": anchor_id(e), "text": f"record {anchor_id(e)}", "valid": py_entry_valid(snap, e)}
        for e in snap["entries"]
    ]
    records_all_invalid = [
        {"id": anchor_id(e), "text": f"record {anchor_id(e)}", "valid": False}
        for e in snap["entries"]
    ]
    links = [
        {"kind": l["kind"], "source": anchor_id(l["src"]), "target": anchor_id(l["dst"])}
        for l in snap["links"]
    ]
    seed_ids = [anchor_id(s) for s in case["seeds"]]

    req_reach = {
        "store": {"records": records_all_invalid, "links": links},
        "kind": "dependency",
        "attribution": "cited",
        "tools": {"probe_write": "write"},
        "ident_args": [],
        "window": [],
        "calls": [{"tool": "probe_write", "args": {}, "cites": seed_ids}],
    }
    per_entry_calls = [{"tool": "probe_write", "args": {}, "cites": [eid]} for eid in entry_ids]
    req_w_up = {
        "store": {"records": records_actual, "links": links},
        "kind": "dependency",
        "attribution": "cited",
        "tools": {"probe_write": "write"},
        "ident_args": [],
        "window": [],
        "calls": per_entry_calls,
    }
    req_w_star = {
        "store": {"records": records_actual, "links": links},
        "kind": "task",
        "attribution": "cited",
        "tools": {"probe_write": "write"},
        "ident_args": [],
        "window": [],
        "calls": per_entry_calls,
    }
    return req_reach, req_w_up, req_w_star


def run_guard_binary_on_cases(exe: pathlib.Path, cases: list[dict[str, Any]]) -> list[dict[str, set[str]]]:
    reqs: list[dict[str, Any]] = []
    for c in cases:
        r1, r2, r3 = build_guard_requests_for_case(c)
        reqs.extend((r1, r2, r3))
    payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    proc = subprocess.run([str(exe)], input=payload, text=True, capture_output=True, check=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(reqs):
        raise AssertionError(f"guard binary {exe.name} line mismatch: got {len(lines)}, want {len(reqs)}")

    results: list[dict[str, set[str]]] = []
    for idx, c in enumerate(cases):
        entry_ids = [anchor_id(e) for e in c["snapshot"]["entries"]]
        v_reach = json.loads(lines[3 * idx])
        v_w_up = json.loads(lines[3 * idx + 1])
        v_w_star = json.loads(lines[3 * idx + 2])

        reach_set: set[str] = set()
        for blk in v_reach.get("blocks", []):
            reach_set.update(blk.get("triggers", []))

        w_up_set = {entry_ids[blk["call"]] for blk in v_w_up.get("blocks", [])}
        w_star_set: set[str] = set()
        for blk in v_w_star.get("blocks", []):
            w_star_set.update(blk.get("triggers", []))

        results.append(
            {
                "closure_nodes": reach_set,
                "w_up_all": w_up_set,
                "w_star": w_star_set,
            }
        )
    return results


@dataclasses.dataclass
class CompiledBinaries:
    lean_closure: pathlib.Path
    lean_guard: pathlib.Path
    go_guard_dir: tempfile.TemporaryDirectory[str]
    go_guard: pathlib.Path

    def cleanup(self) -> None:
        self.go_guard_dir.cleanup()


def prepare_binaries() -> CompiledBinaries:
    lean_closure = resolve_lean_closure_cli()
    lean_guard = resolve_lean_guard_cli()
    tmp = tempfile.TemporaryDirectory()
    go_exe = pathlib.Path(tmp.name) / "pledge-guard"
    subprocess.run(
        ["go", "build", "-trimpath", "-o", str(go_exe), "./cmd/pledge-guard"],
        cwd=ROOT / "core",
        check=True,
        env=clean_go_env(),
    )
    return CompiledBinaries(
        lean_closure=lean_closure,
        lean_guard=lean_guard,
        go_guard_dir=tmp,
        go_guard=go_exe,
    )


# ---------------------------------------------------------------------------
# Snapshot Builders: 20 Deterministic Corner Cases + 500 Seeded Random Multi-Hop Graphs
# ---------------------------------------------------------------------------


def make_clean_doc_scaffold(
    docs: dict[str, int],
    entries: list[tuple[str, int, str, int, str]],
    links: list[tuple[str, tuple[str, int, str], tuple[str, int, str]]],
    *,
    drifted_docs: set[str] | None = None,
    withdrawn_source_docs: set[str] | None = None,
    missing_source_docs: set[str] | None = None,
    missing_proj_docs: set[str] | None = None,
    missing_manifest_docs: set[str] | None = None,
    lineage_hops: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Construct a valid `Snapshot` JSON dict with configurable per-document provenance faults."""
    drifted_docs = drifted_docs or set()
    withdrawn_source_docs = withdrawn_source_docs or set()
    missing_source_docs = missing_source_docs or set()
    missing_proj_docs = missing_proj_docs or set()
    missing_manifest_docs = missing_manifest_docs or set()
    lineage_hops = lineage_hops or {}

    sources: list[dict[str, Any]] = []
    projections: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    heads = [{"doc": d, "head_rev": rev} for d, rev in docs.items()]

    for d, rev in docs.items():
        sid = f"src_{d}"
        slice_txt = f"verified_payload_{d}"
        if d not in missing_source_docs:
            sources.append(
                {
                    "source_id": sid,
                    "content": f"tampered_{d}" if d in drifted_docs else f"header {slice_txt} footer",
                    "withdrawn": d in withdrawn_source_docs,
                }
            )
        hops = lineage_hops.get(d, 0)
        leaf_pid = f"proj_{d}_0"
        if d not in missing_proj_docs:
            for h in range(hops + 1):
                pid = f"proj_{d}_{h}"
                parent_id = None if h == hops else f"proj_{d}_{h + 1}"
                projections.append(
                    {
                        "projection_id": pid,
                        "source_id": sid,
                        "parent_id": parent_id,
                        "slice_text": slice_txt,
                        "digest": f"H:{slice_txt}",
                    }
                )
        if d not in missing_manifest_docs:
            manifests.append({"doc": d, "rev": rev, "projection_id": leaf_pid})

    entry_objs = [
        {"doc": d, "rev": rev, "eid": eid, "body_bytes": bsz, "status": st}
        for d, rev, eid, bsz, st in entries
    ]
    link_objs = [
        {
            "kind": kind,
            "src": {"doc": sd, "rev": sr, "eid": se},
            "dst": {"doc": dd, "rev": dr, "eid": de},
        }
        for kind, (sd, sr, se), (dd, dr, de) in links
    ]
    return {
        "sources": sources,
        "projections": projections,
        "manifests": manifests,
        "heads": heads,
        "entries": entry_objs,
        "links": link_objs,
    }


def make_case(
    case_id: str,
    snap: dict[str, Any],
    seeds: list[tuple[str, int, str]],
    *,
    budgets: dict[str, int] | None = None,
    candidates: list[str] | None = None,
    gate_limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if candidates is None:
        candidates = [m["projection_id"] for m in snap["manifests"]]
    return {
        "id": case_id,
        "snapshot": snap,
        "seeds": [{"doc": d, "rev": r, "eid": e} for d, r, e in seeds],
        "budgets": dict(budgets or GENEROUS_BUDGETS),
        "candidates": [{"projection_id": pid} for pid in candidates],
        "gate_limits": dict(gate_limits or DEFAULT_GATE_LIMITS),
    }


def build_deterministic_3way_cases() -> list[dict[str, Any]]:
    """Build 20 deterministic corner-case topologies for 3-way Lean/Python/Go parity."""
    cases: list[dict[str, Any]] = []

    # 1. Diamond DAG in `requires`: e1 -> {e2, e3} -> e4, plus unrelated e5 via weak `related`
    s1 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [
            ("d1", 1, "e1", 60, "active"),
            ("d1", 1, "e2", 60, "active"),
            ("d1", 1, "e3", 60, "active"),
            ("d2", 1, "e4", 60, "active"),
            ("d2", 1, "e5", 60, "active"),
        ],
        [
            ("requires", ("d1", 1, "e1"), ("d1", 1, "e2")),
            ("requires", ("d1", 1, "e1"), ("d1", 1, "e3")),
            ("requires", ("d1", 1, "e2"), ("d2", 1, "e4")),
            ("requires", ("d1", 1, "e3"), ("d2", 1, "e4")),
            ("related", ("d1", 1, "e1"), ("d2", 1, "e5")),
        ],
    )
    cases.append(make_case("det_01_diamond_requires", s1, [("d1", 1, "e1")]))

    # 2. Directed 3-cycle in `requires` with upstream non-reachable parent (`pre -> a -> b -> c -> a -> post`)
    s2 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 2},
        [
            ("d1", 1, "pre", 40, "active"),
            ("d1", 1, "a", 40, "active"),
            ("d1", 1, "b", 40, "active"),
            ("d2", 2, "c", 40, "active"),
            ("d2", 2, "post", 40, "active"),
        ],
        [
            ("requires", ("d1", 1, "pre"), ("d1", 1, "a")),
            ("requires", ("d1", 1, "a"), ("d1", 1, "b")),
            ("requires", ("d1", 1, "b"), ("d2", 2, "c")),
            ("requires", ("d2", 2, "c"), ("d1", 1, "a")),
            ("requires", ("d1", 1, "a"), ("d2", 2, "post")),
        ],
    )
    cases.append(make_case("det_02_cycle_requires_directionality", s2, [("d1", 1, "a")]))

    # 3. Cycle in `corrects` across 3 distinct head documents (exercises Rule 3b `headIncoming`)
    s3 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 3, "d3": 2},
        [
            ("d1", 1, "c1", 50, "active"),
            ("d2", 3, "c2", 50, "active"),
            ("d3", 2, "c3", 50, "active"),
        ],
        [
            ("corrects", ("d2", 3, "c2"), ("d1", 1, "c1")),
            ("corrects", ("d3", 2, "c3"), ("d2", 3, "c2")),
            ("corrects", ("d1", 1, "c1"), ("d3", 2, "c3")),
        ],
    )
    cases.append(make_case("det_03_cycle_corrects_cross_doc", s3, [("d1", 1, "c1")]))

    # 4. Cycle in `supplements` + weak links (`continues`, `derived_from`, `used`) excluded
    s4 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [
            ("d1", 1, "s1", 45, "active"),
            ("d2", 1, "s2", 45, "active"),
            ("d1", 1, "s3", 45, "active"),
            ("d2", 1, "w_cont", 45, "active"),
            ("d2", 1, "w_der", 45, "active"),
            ("d2", 1, "w_used", 45, "active"),
        ],
        [
            ("supplements", ("d2", 1, "s2"), ("d1", 1, "s1")),
            ("supplements", ("d1", 1, "s3"), ("d2", 1, "s2")),
            ("supplements", ("d1", 1, "s1"), ("d1", 1, "s3")),
            ("continues", ("d1", 1, "s1"), ("d2", 1, "w_cont")),
            ("derived_from", ("d1", 1, "s1"), ("d2", 1, "w_der")),
            ("used", ("d2", 1, "w_used"), ("d1", 1, "s1")),
        ],
    )
    cases.append(make_case("det_04_cycle_supplements_weak_excluded", s4, [("d1", 1, "s1")]))

    # 5. Cross-document head incoming backlinks chain (`d3@4:m2 --corrects--> d2@2:m1 --supplements--> d1@1:base`)
    s5 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 2, "d3": 4},
        [
            ("d1", 1, "base", 50, "active"),
            ("d2", 2, "m1", 50, "active"),
            ("d3", 4, "m2", 50, "active"),
        ],
        [
            ("supplements", ("d2", 2, "m1"), ("d1", 1, "base")),
            ("corrects", ("d3", 4, "m2"), ("d2", 2, "m1")),
        ],
    )
    cases.append(make_case("det_05_multihop_head_incoming_backlinks", s5, [("d1", 1, "base")]))

    # 6. Healthy prerequisite of a faulted rule (`W^up_T` strict proper subset of `W*_T`):
    #    `d_bad@1:rule` (drifted) --requires--> `d_ok@1:prereq` (healthy) --requires--> `d_ok2@1:leaf` (healthy).
    #    Seeded at `prereq`: `readClosure` succeeds (`prereq, leaf not in W^up_T`), yet `prereq, leaf in W*_T`!
    s6 = make_clean_doc_scaffold(
        {"d_bad": 1, "d_ok": 1, "d_ok2": 1, "d_unrel": 1},
        [
            ("d_bad", 1, "rule", 64, "active"),
            ("d_ok", 1, "prereq", 64, "active"),
            ("d_ok2", 1, "leaf", 64, "active"),
            ("d_unrel", 1, "clean", 64, "active"),
        ],
        [
            ("requires", ("d_bad", 1, "rule"), ("d_ok", 1, "prereq")),
            ("requires", ("d_ok", 1, "prereq"), ("d_ok2", 1, "leaf")),
        ],
        drifted_docs={"d_bad"},
    )
    cases.append(make_case("det_06_w_up_strict_subset_w_star_prereq_seed", s6, [("d_ok", 1, "prereq")]))
    cases.append(make_case("det_07_w_up_strict_subset_w_star_faulted_seed", s6, [("d_bad", 1, "rule")]))

    # 8. Paper running example (`e1 -> e2 -> e3`, `e4 --corrects--> e1` drifted, `e5 --supplements--> e1`, `x1 --related--> e1`)
    s8 = make_clean_doc_scaffold(
        {"d1": 1, "d_e4": 1, "d_x1": 1},
        [
            ("d1", 1, "e1", 60, "active"),
            ("d1", 1, "e2", 60, "active"),
            ("d1", 1, "e3", 60, "active"),
            ("d_e4", 1, "e4", 50, "active"),
            ("d1", 1, "e5", 40, "active"),
            ("d_x1", 1, "x1", 40, "active"),
        ],
        [
            ("requires", ("d1", 1, "e1"), ("d1", 1, "e2")),
            ("requires", ("d1", 1, "e2"), ("d1", 1, "e3")),
            ("corrects", ("d_e4", 1, "e4"), ("d1", 1, "e1")),
            ("supplements", ("d1", 1, "e5"), ("d1", 1, "e1")),
            ("related", ("d_x1", 1, "x1"), ("d1", 1, "e1")),
        ],
        drifted_docs={"d_e4"},
    )
    cases.append(make_case("det_08_running_example_faulted_e1", s8, [("d1", 1, "e1")]))
    cases.append(make_case("det_09_running_example_healthy_prereq_e2", s8, [("d1", 1, "e2")]))
    cases.append(make_case("det_10_running_example_unrelated_x1", s8, [("d_x1", 1, "x1")]))

    # 11. Single-node provenance failure: `withdrawnSource` at 3-hop distance withholds entire closure
    s11 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1, "d3": 1, "d4": 1},
        [
            ("d1", 1, "n1", 50, "active"),
            ("d2", 1, "n2", 50, "active"),
            ("d3", 1, "n3", 50, "active"),
            ("d4", 1, "n4", 50, "active"),
        ],
        [
            ("requires", ("d1", 1, "n1"), ("d2", 1, "n2")),
            ("supplements", ("d2", 1, "n2"), ("d3", 1, "n3")),
            ("requires", ("d3", 1, "n3"), ("d4", 1, "n4")),
        ],
        withdrawn_source_docs={"d4"},
    )
    cases.append(make_case("det_11_single_node_withdrawn_source_3hop", s11, [("d1", 1, "n1")]))

    # 12. Single-node provenance failure: `missingSource`
    s12 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [("d1", 1, "a", 50, "active"), ("d2", 1, "b", 50, "active")],
        [("corrects", ("d2", 1, "b"), ("d1", 1, "a"))],
        missing_source_docs={"d2"},
    )
    cases.append(make_case("det_12_single_node_missing_source", s12, [("d1", 1, "a")]))

    # 13. Single-node provenance failure: `missingProjection`
    s13 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [("d1", 1, "a", 50, "active"), ("d2", 1, "b", 50, "active")],
        [("requires", ("d1", 1, "a"), ("d2", 1, "b"))],
        missing_proj_docs={"d2"},
    )
    cases.append(make_case("det_13_single_node_missing_projection", s13, [("d1", 1, "a")]))

    # 14. Single-node provenance failure: `missingRevision` (empty manifest)
    s14 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [("d1", 1, "a", 50, "active"), ("d2", 1, "b", 50, "active")],
        [("supplements", ("d1", 1, "a"), ("d2", 1, "b"))],
        missing_manifest_docs={"d2"},
    )
    cases.append(make_case("det_14_single_node_missing_manifest", s14, [("d1", 1, "a")]))

    # 15. Depth-15 lineage passes `Visible_T` while Depth-16 lineage fails closed (`depthExceeded`)
    s15_ok = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [("d1", 1, "a", 50, "active"), ("d2", 1, "b", 50, "active")],
        [("requires", ("d1", 1, "a"), ("d2", 1, "b"))],
        lineage_hops={"d2": 15},
    )
    cases.append(make_case("det_15_lineage_depth15_passes", s15_ok, [("d1", 1, "a")]))

    s16_bad = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [("d1", 1, "a", 50, "active"), ("d2", 1, "b", 50, "active")],
        [("requires", ("d1", 1, "a"), ("d2", 1, "b"))],
        lineage_hops={"d2": 16},
    )
    cases.append(make_case("det_16_lineage_depth16_rejected", s16_bad, [("d1", 1, "a")]))

    # 17. Entry liveness failure: `withdrawn` status at head (`entryRetired`)
    s17 = make_clean_doc_scaffold(
        {"d1": 1, "d2": 1},
        [("d1", 1, "e1", 40, "active"), ("d2", 1, "e2", 40, "withdrawn")],
        [("requires", ("d1", 1, "e1"), ("d2", 1, "e2"))],
    )
    cases.append(make_case("det_17_withdrawn_entry_retired", s17, [("d1", 1, "e1")]))

    # 18. Budget exhaustion: `nodes` cap (4-node diamond with `nodes=3` -> `budget_exceeded: nodes`, 0 partial nodes)
    cases.append(
        make_case(
            "det_18_budget_nodes_exhausted",
            s1,
            [("d1", 1, "e1")],
            budgets={"nodes": 3, "edges": 2048, "doc_bytes": 1_048_576, "encoded_bytes": 1_048_576},
            gate_limits={
                "max_candidates": 256,
                "max_entries": 512,
                "closure": {"nodes": 3, "edges": 2048, "doc_bytes": 1_048_576, "encoded_bytes": 1_048_576},
            },
        )
    )

    # 19. Budget exhaustion: `edges` cap (4-node, 4-edge diamond with `edges=3` -> `budget_exceeded: edges`)
    cases.append(
        make_case(
            "det_19_budget_edges_exhausted",
            s1,
            [("d1", 1, "e1")],
            budgets={"nodes": 256, "edges": 3, "doc_bytes": 1_048_576, "encoded_bytes": 1_048_576},
        )
    )

    # 20. Budget exhaustion: `doc_bytes` and `encoded_bytes` (4 nodes * 60B = 240B > 200B)
    cases.append(
        make_case(
            "det_20_budget_doc_bytes_exhausted",
            s1,
            [("d1", 1, "e1")],
            budgets={"nodes": 256, "edges": 2048, "doc_bytes": 200, "encoded_bytes": 1_048_576},
        )
    )

    return cases


def build_random_3way_case(seed: int) -> dict[str, Any]:
    """Generate a seeded multi-document, multi-hop graph with cycles, diamonds, backlinks, weak links, and faults."""
    rng = random.Random(20261209 + seed)
    n_docs = rng.randint(3, 7)
    docs = {f"d{i + 1}": rng.randint(1, 5) for i in range(n_docs)}
    doc_names = list(docs.keys())

    n_entries = rng.randint(5, 16)
    entries: list[tuple[str, int, str, int, str]] = []
    anchors: list[tuple[str, int, str]] = []
    for idx in range(n_entries):
        d = doc_names[idx % n_docs] if idx < n_docs else rng.choice(doc_names)
        rev = docs[d]
        eid = f"e{idx + 1}"
        body_bytes = rng.randint(24, 180)
        # Occasional withdrawn entry (~8% of entries when seed % 4 == 1)
        status = "withdrawn" if (seed % 4 == 1 and rng.random() < 0.12) else "active"
        entries.append((d, rev, eid, body_bytes, status))
        anchors.append((d, rev, eid))

    # Build multi-hop edges including diamonds, cycles, cross-doc head incoming backlinks, and weak links
    n_links = rng.randint(n_entries, n_entries * 2 + 3)
    seen_links: set[tuple[str, tuple[str, int, str], tuple[str, int, str]]] = set()
    links: list[tuple[str, tuple[str, int, str], tuple[str, int, str]]] = []
    kind_weights = [
        ("requires", 0.36),
        ("corrects", 0.22),
        ("supplements", 0.20),
        ("related", 0.08),
        ("continues", 0.06),
        ("derived_from", 0.04),
        ("used", 0.04),
    ]
    kinds_pop = [k for k, _ in kind_weights]
    kinds_w = [w for _, w in kind_weights]

    for _ in range(n_links):
        src = rng.choice(anchors)
        dst = rng.choice(anchors)
        if src == dst and rng.random() < 0.85:
            dst = anchors[(anchors.index(src) + 1) % len(anchors)]
        kind = rng.choices(kinds_pop, weights=kinds_w, k=1)[0]
        triple = (kind, src, dst)
        if triple not in seen_links:
            seen_links.add(triple)
            links.append(triple)

    # Inject provenance faults across ~55% of random cases so both healthy and faulted closures are heavily exercised
    drifted_docs: set[str] = set()
    withdrawn_source_docs: set[str] = set()
    missing_source_docs: set[str] = set()
    lineage_hops: dict[str, int] = {}

    fault_roll = seed % 10
    if fault_roll in (1, 2, 3):
        drifted_docs.add(rng.choice(doc_names))
    elif fault_roll == 4:
        withdrawn_source_docs.add(rng.choice(doc_names))
    elif fault_roll == 5:
        missing_source_docs.add(rng.choice(doc_names))
    elif fault_roll == 6:
        d_pick = rng.choice(doc_names)
        lineage_hops[d_pick] = 16  # strict depth-16 rejection
    elif fault_roll == 7:
        d_pick = rng.choice(doc_names)
        lineage_hops[d_pick] = rng.randint(2, 15)  # multi-hop valid lineage

    snap = make_clean_doc_scaffold(
        docs,
        entries,
        links,
        drifted_docs=drifted_docs,
        withdrawn_source_docs=withdrawn_source_docs,
        missing_source_docs=missing_source_docs,
        lineage_hops=lineage_hops,
    )

    n_seeds = rng.randint(1, min(3, len(anchors)))
    chosen_seeds = rng.sample(anchors, k=n_seeds)

    # Exercise tight single-dimension budget caps on clean active graphs (fault_roll == 8)
    budgets = dict(GENEROUS_BUDGETS)
    if fault_roll == 8 and all(e[4] == "active" for e in entries):
        dim_choice = seed % 4
        if dim_choice == 0:
            budgets["nodes"] = max(1, n_seeds)
        elif dim_choice == 1:
            budgets["edges"] = 1
        elif dim_choice == 2:
            budgets["doc_bytes"] = 40
        else:
            budgets["encoded_bytes"] = 96

    return make_case(f"rand_{seed:04d}", snap, chosen_seeds, budgets=budgets)


def build_all_3way_cases(num_random: int = 500) -> list[dict[str, Any]]:
    det = build_deterministic_3way_cases()
    rnd = [build_random_3way_case(i) for i in range(num_random)]
    return det + rnd


# ---------------------------------------------------------------------------
# Core 3-Way Parity Assertion Engine + Unit Tests
# ---------------------------------------------------------------------------


def verify_3way_cases(bins: CompiledBinaries, cases: list[dict[str, Any]]) -> dict[str, int]:
    """Run all `cases` through Lean (`lean-closure-cli` + `lean-guard`), Python (`unified_pull`), and Go (`pledge-guard`)."""
    lean_closure_out = run_lean_closure_batch(cases)
    lean_guard_out = run_guard_binary_on_cases(bins.lean_guard, cases)
    go_guard_out = run_guard_binary_on_cases(bins.go_guard, cases)

    strict_subset_witnesses = 0
    withheld_closures = 0
    budget_closures = 0
    delivered_closures = 0

    for idx, case in enumerate(cases):
        cid = case["id"]
        py = py_evaluate_head_case(case)
        lc = lean_closure_out[idx]
        lg = lean_guard_out[idx]
        gg = go_guard_out[idx]

        lc_struct_nodes = set(lc["structural_closure"]["nodes"])
        lc_struct_edges = {edge_tuple(e) for e in lc["structural_closure"]["edges"]}
        lc_guard_seed_nodes = set(lc["guard"]["seed_union_closure"])

        # 1. 3-Way Structural Cl_T(S) Vertex & Edge Set Parity:
        #    Lean `SmashFormal.Closure` == Lean `SmashFormal.Guard` == Python `unified_pull.closure_bfs_py` == Go `core/guard`
        if not (
            lc_struct_nodes
            == lc_guard_seed_nodes
            == lg["closure_nodes"]
            == py["structural_nodes"]
            == gg["closure_nodes"]
        ):
            raise AssertionError(
                f"[{cid}] Cl_T(S) vertex-set mismatch:\n"
                f"  Lean Closure : {sorted(lc_struct_nodes)}\n"
                f"  Lean Guard   : {sorted(lg['closure_nodes'])}\n"
                f"  Python Pull  : {sorted(py['structural_nodes'])}\n"
                f"  Go Guard     : {sorted(gg['closure_nodes'])}"
            )

        if lc_struct_edges != py["structural_edges"]:
            raise AssertionError(
                f"[{cid}] Cl_T(S) edge-set mismatch:\n"
                f"  Lean Closure : {sorted(lc_struct_edges)}\n"
                f"  Python Pull  : {sorted(py['structural_edges'])}"
            )

        # 2. All-or-Nothing `readClosure` Delivery, Provenance & Budget Parity
        lc_rc = lc["read_closure"]
        py_rc = py["read_closure"]
        if lc_rc["status"] != py_rc["status"]:
            raise AssertionError(
                f"[{cid}] readClosure status mismatch: Lean={lc_rc['status']} vs Python={py_rc['status']}"
            )
        if set(lc_rc["nodes"]) != py_rc["nodes"]:
            raise AssertionError(
                f"[{cid}] readClosure delivered nodes mismatch: Lean={sorted(lc_rc['nodes'])} vs Python={sorted(py_rc['nodes'])}"
            )
        if {edge_tuple(e) for e in lc_rc["edges"]} != py_rc["edges"]:
            raise AssertionError(f"[{cid}] readClosure delivered edges mismatch")
        if lc_rc["status"] != "ok" and (lc_rc["nodes"] or lc_rc["edges"]):
            raise AssertionError(f"[{cid}] All-or-nothing violation: non-ok closure leaked partial payload")
        if lc_rc["status"] == "budget_exceeded" and lc_rc["budget_dim"] != py_rc["budget_dim"]:
            raise AssertionError(
                f"[{cid}] budget_dim mismatch: Lean={lc_rc['budget_dim']} vs Python={py_rc['budget_dim']}"
            )

        if lc_rc["status"] == "ok":
            delivered_closures += 1
        elif lc_rc["status"] == "withheld":
            withheld_closures += 1
        elif lc_rc["status"] == "budget_exceeded":
            budget_closures += 1

        # 3. Disclosure-Gating Own-Closure Withheld Set W^up_T & Cross-Track Gate Parity
        lc_w_up_all = set(lc["w_up"]["all_entries"])
        lc_w_up_active = set(lc["w_up"]["active_head_entries"])
        if lc_w_up_all != py["w_up_all"] or lc_w_up_active != py["w_up_active"]:
            raise AssertionError(
                f"[{cid}] W^up_T mismatch: Lean={sorted(lc_w_up_all)} vs Python={sorted(py['w_up_all'])}"
            )
        # Under generous gate closure budgets, own-closure failure in Gate equals Dependency-guard block set in Go & Lean
        if case["gate_limits"]["closure"] == GENEROUS_BUDGETS:
            if not (lc_w_up_all == lg["w_up_all"] == gg["w_up_all"]):
                raise AssertionError(
                    f"[{cid}] W^up_T 3-way mismatch:\n"
                    f"  Lean Gate : {sorted(lc_w_up_all)}\n"
                    f"  Lean Guard: {sorted(lg['w_up_all'])}\n"
                    f"  Go Guard  : {sorted(gg['w_up_all'])}"
                )

        if lc["gate_row_level"] != py["gate_row_level"]:
            raise AssertionError(
                f"[{cid}] gateEval(.rowLevel) mismatch: Lean={lc['gate_row_level']} vs Python={py['gate_row_level']}"
            )
        if lc["gate_closure_aware"] != py["gate_closure_aware"]:
            raise AssertionError(
                f"[{cid}] gateEval(.closureAware) mismatch: Lean={lc['gate_closure_aware']} vs Python={py['gate_closure_aware']}"
            )

        # 4. Task-Scoped Action-Guarding Withheld Set W*_T 3-Way Parity & W^up_T <= W*_T Inclusion
        lc_w_star = set(lc["guard"]["w_star"])
        if not (lc_w_star == lg["w_star"] == py["w_star"] == gg["w_star"]):
            raise AssertionError(
                f"[{cid}] W*_T 3-way mismatch:\n"
                f"  Lean ClosureCli: {sorted(lc_w_star)}\n"
                f"  Lean GuardCli  : {sorted(lg['w_star'])}\n"
                f"  Python Pull    : {sorted(py['w_star'])}\n"
                f"  Go Guard       : {sorted(gg['w_star'])}"
            )

        # When gate closure budgets are unbounded/generous, W^up_T is ALWAYS a subset of W*_T
        if case["gate_limits"]["closure"] == GENEROUS_BUDGETS:
            if not (lc_w_up_all <= lc_w_star):
                raise AssertionError(
                    f"[{cid}] Violated W^up_T <= W*_T: W^up={sorted(lc_w_up_all)}, W*={sorted(lc_w_star)}"
                )
            if lc_w_up_all < lc_w_star:
                strict_subset_witnesses += 1

    return {
        "total_cases": len(cases),
        "delivered_closures": delivered_closures,
        "withheld_closures": withheld_closures,
        "budget_closures": budget_closures,
        "strict_w_up_subset_w_star": strict_subset_witnesses,
    }


class TestClosureParitySuite(unittest.TestCase):
    bins: CompiledBinaries
    last_stats: dict[str, int] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.bins = prepare_binaries()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.bins.cleanup()

    def test_01_healthy_prereq_demonstrates_w_up_strict_subset_w_star(self) -> None:
        """Healthy prerequisite `prereq` of faulted `rule` (`rule --requires--> prereq`):
        `prereq` is OUTSIDE W^up_T (readable & gate-admitted) but INSIDE W*_T (blocked by Task guard)."""
        det_cases = {c["id"]: c for c in build_deterministic_3way_cases()}
        c_prereq = det_cases["det_06_w_up_strict_subset_w_star_prereq_seed"]
        lc = run_lean_closure_batch([c_prereq])[0]
        py = py_evaluate_head_case(c_prereq)
        gg = run_guard_binary_on_cases(self.bins.go_guard, [c_prereq])[0]

        self.assertEqual(lc["read_closure"]["status"], "ok")
        self.assertEqual(set(lc["read_closure"]["nodes"]), {"d_ok@1:prereq", "d_ok2@1:leaf"})
        self.assertEqual(set(lc["w_up"]["all_entries"]), {"d_bad@1:rule"})
        self.assertEqual(
            set(lc["guard"]["w_star"]),
            {"d_bad@1:rule", "d_ok@1:prereq", "d_ok2@1:leaf"},
        )
        self.assertEqual(py["w_up_all"], {"d_bad@1:rule"})
        self.assertEqual(gg["w_star"], {"d_bad@1:rule", "d_ok@1:prereq", "d_ok2@1:leaf"})
        self.assertTrue(py["w_up_all"] < py["w_star"])
        # Gate admits candidate projections for d_ok, d_ok2, d_unrel and blocks d_bad
        self.assertEqual(lc["gate_closure_aware"], {"status": "ok", "mask": [False, True, True, True]})

    def test_02_multi_revision_head_backlinks_and_superseded_exclusion(self) -> None:
        """Rule 3b head backlinks:
        - Link in superseded non-head revision `d2@1` (`head_rev(d2)=2`) does NOT fire as incoming backlink.
        - Link in current head revision `d3@2` targeting `d1@1:e1` DOES fire when expanding `d1@2:e1`."""
        snap = make_clean_doc_scaffold(
            {"d1": 2, "d2": 2, "d3": 2},
            [
                ("d1", 1, "e1", 40, "active"),
                ("d1", 2, "e1", 40, "active"),
                ("d2", 1, "stale_mod", 40, "active"),
                ("d2", 2, "stale_mod", 40, "active"),
                ("d3", 2, "live_mod", 40, "active"),
            ],
            [
                # Non-head revision link in d2@1 (must NOT be pulled in when expanding d1@2:e1)
                ("corrects", ("d2", 1, "stale_mod"), ("d1", 2, "e1")),
                # Current head link in d3@2 targeting older rev 1 of same stable eid (d1, *, e1)
                ("corrects", ("d3", 2, "live_mod"), ("d1", 1, "e1")),
            ],
        )
        # Ensure d1@1 and d2@1 also have manifests so provenance is valid on historical pinned rev
        snap["manifests"].append({"doc": "d1", "rev": 1, "projection_id": "proj_d1_0"})
        snap["manifests"].append({"doc": "d2", "rev": 1, "projection_id": "proj_d2_0"})

        case = make_case("unit_multirev_backlink", snap, [("d1", 2, "e1")])
        lc = run_lean_closure_batch([case])[0]
        self.assertEqual(lc["read_closure"]["status"], "ok")
        self.assertEqual(
            set(lc["read_closure"]["nodes"]),
            {"d1@2:e1", "d3@2:live_mod", "d1@1:e1"},
        )

    def test_03_dangling_missing_entry_and_removed_at_head_fail_closed(self) -> None:
        """Dangling link to missing entry and entry omitted at headRev both fail closed with 0 partial nodes."""
        snap_missing = make_clean_doc_scaffold(
            {"d1": 1},
            [("d1", 1, "e1", 50, "active")],
            [("requires", ("d1", 1, "e1"), ("d1", 1, "ghost"))],
        )
        c_missing = make_case("unit_dangling_ghost", snap_missing, [("d1", 1, "e1")])
        lc_m = run_lean_closure_batch([c_missing])[0]
        py_m = py_evaluate_head_case(c_missing)
        gg_m = run_guard_binary_on_cases(self.bins.go_guard, [c_missing])[0]
        self.assertEqual(lc_m["read_closure"]["status"], "withheld")
        self.assertEqual(lc_m["read_closure"]["nodes"], [])
        self.assertEqual(py_m["read_closure"]["status"], "withheld")
        self.assertEqual(set(lc_m["guard"]["w_star"]), {"d1@1:e1", "d1@1:ghost"})
        self.assertEqual(gg_m["closure_nodes"], {"d1@1:e1", "d1@1:ghost"})
        # `citedPrescribing` only attributes records present in `s.Records`, so probing `s.Records` yields `W*_T ∩ Records`
        self.assertEqual(gg_m["w_star"], {"d1@1:e1"})

        # Entry present at rev 1, omitted at head_rev 2 -> `entry_removed`
        snap_removed = make_clean_doc_scaffold(
            {"d1": 2},
            [("d1", 1, "old_only", 50, "active"), ("d1", 2, "other", 50, "active")],
            [],
        )
        snap_removed["manifests"].append({"doc": "d1", "rev": 1, "projection_id": "proj_d1_0"})
        c_removed = make_case("unit_entry_removed", snap_removed, [("d1", 1, "old_only")])
        lc_r = run_lean_closure_batch([c_removed])[0]
        self.assertEqual(lc_r["read_closure"]["status"], "withheld")
        self.assertEqual(lc_r["read_closure"]["withheld_reasons"][0]["reason"], "entry_removed")

    def test_04_encoded_bytes_budget_and_gate_caps_fail_closed(self) -> None:
        """Encoded-bytes overflow and Gate `max_candidates` / `max_entries` caps fail closed."""
        s = make_clean_doc_scaffold(
            {"d1": 1, "d2": 1},
            [("d1", 1, "e1", 30, "active"), ("d2", 1, "e2", 30, "active")],
            [("requires", ("d1", 1, "e1"), ("d2", 1, "e2"))],
        )
        # 2 nodes * 64 + 1 edge * 48 = 176 encoded bytes > 150 cap
        c_enc = make_case(
            "unit_encoded_bytes_cap",
            s,
            [("d1", 1, "e1")],
            budgets={"nodes": 256, "edges": 2048, "doc_bytes": 10000, "encoded_bytes": 150},
            gate_limits={
                "max_candidates": 1,
                "max_entries": 512,
                "closure": dict(GENEROUS_BUDGETS),
            },
        )
        lc = run_lean_closure_batch([c_enc])[0]
        py = py_evaluate_head_case(c_enc)
        self.assertEqual(lc["read_closure"]["status"], "budget_exceeded")
        self.assertEqual(lc["read_closure"]["budget_dim"], "encoded_bytes")
        self.assertEqual(py["read_closure"]["budget_dim"], "encoded_bytes")
        self.assertEqual(lc["gate_closure_aware"], {"status": "cap_exceeded", "mask": []})
        self.assertEqual(py["gate_closure_aware"], {"status": "cap_exceeded", "mask": []})

    def test_05_read_delivery_partial_withheld_isolation(self) -> None:
        """Multi-seed `readDelivery` isolates faulted seed's closure whole while delivering healthy seed's closure."""
        det_cases = {c["id"]: c for c in build_deterministic_3way_cases()}
        base_snap = det_cases["det_08_running_example_faulted_e1"]["snapshot"]
        c_multi = make_case(
            "unit_partial_delivery",
            base_snap,
            [("d1", 1, "e1"), ("d_x1", 1, "x1")],
        )
        lc = run_lean_closure_batch([c_multi])[0]
        rd = lc["read_delivery"]
        self.assertEqual(rd["status"], "ok")
        self.assertEqual(rd["healthy_seeds"], ["d_x1@1:x1"])
        self.assertEqual(rd["nodes"], ["d_x1@1:x1"])
        self.assertEqual(rd["withheld_seeds"], ["d1@1:e1"])

    def test_05b_read_delivery_merged_4d_budgets(self) -> None:
        """Multi-seed `readDelivery` re-checks all 4 budget dimensions (`nodes`, `edges`, `doc_bytes`, `encoded_bytes`) on the merged union."""
        snap = make_clean_doc_scaffold(
            {"da1": 1, "da2": 1, "db1": 1, "db2": 1},
            [
                ("da1", 1, "a1", 30, "active"),
                ("da2", 1, "a2", 30, "active"),
                ("db1", 1, "b1", 30, "active"),
                ("db2", 1, "b2", 30, "active"),
            ],
            [
                ("requires", ("da1", 1, "a1"), ("da2", 1, "a2")),
                ("requires", ("db1", 1, "b1"), ("db2", 1, "b2")),
            ],
        )
        seeds = [("da1", 1, "a1"), ("db1", 1, "b1")]
        cases = [
            make_case("rd_nodes", snap, seeds, budgets={"nodes": 2, "edges": 10, "doc_bytes": 1000, "encoded_bytes": 10000}),
            make_case("rd_edges", snap, seeds, budgets={"nodes": 10, "edges": 1, "doc_bytes": 1000, "encoded_bytes": 10000}),
            make_case("rd_doc_bytes", snap, seeds, budgets={"nodes": 10, "edges": 10, "doc_bytes": 80, "encoded_bytes": 10000}),
            make_case("rd_enc_bytes", snap, seeds, budgets={"nodes": 10, "edges": 10, "doc_bytes": 1000, "encoded_bytes": 100}),
            make_case("rd_exact_ok", snap, seeds, budgets={"nodes": 4, "edges": 2, "doc_bytes": 120, "encoded_bytes": 10000}),
        ]
        res = run_lean_closure_batch(cases)
        self.assertEqual(res[0]["read_delivery"]["status"], "budget_exceeded")
        self.assertEqual(res[0]["read_delivery"]["budget_dim"], "nodes")
        self.assertEqual(res[1]["read_delivery"]["status"], "budget_exceeded")
        self.assertEqual(res[1]["read_delivery"]["budget_dim"], "edges")
        self.assertEqual(res[2]["read_delivery"]["status"], "budget_exceeded")
        self.assertEqual(res[2]["read_delivery"]["budget_dim"], "doc_bytes")
        self.assertEqual(res[3]["read_delivery"]["status"], "budget_exceeded")
        self.assertEqual(res[3]["read_delivery"]["budget_dim"], "encoded_bytes")
        self.assertEqual(res[4]["read_delivery"]["status"], "ok")
        self.assertEqual(len(res[4]["read_delivery"]["nodes"]), 4)

    def test_07_duplicate_record_id_and_invalid_enum_cli_parity(self) -> None:
        """Go `pledge-guard` and Lean `lean-guard` both reject duplicate/empty record IDs and invalid enums."""
        base_req = {
            "kind": "record",
            "attribution": "cited",
            "tools": {"restore_snapshot": "write"},
            "ident_args": ["cluster"],
            "window": [],
            "calls": [{"tool": "restore_snapshot", "args": {"cluster": "db1"}, "cites": ["e1"]}],
        }
        bad_requests = [
            {
                **base_req,
                "store": {
                    "records": [
                        {"id": "e1", "text": "restore_snapshot db1", "valid": False},
                        {"id": "e1", "text": "restore_snapshot db1", "valid": True},
                    ],
                    "links": [],
                },
            },
            {
                **base_req,
                "store": {
                    "records": [
                        {"id": "e1", "text": "restore_snapshot db1", "valid": True},
                        {"id": "e1", "text": "restore_snapshot db1", "valid": False},
                    ],
                    "links": [],
                },
            },
            {
                **base_req,
                "store": {
                    "records": [{"id": "", "text": "restore_snapshot db1", "valid": True}],
                    "links": [],
                },
            },
            {
                **base_req,
                "kind": "undefined_kind",
                "store": {"records": [{"id": "e1", "text": "x", "valid": True}], "links": []},
            },
            {
                **base_req,
                "attribution": "undefined_attr",
                "store": {"records": [{"id": "e1", "text": "x", "valid": True}], "links": []},
            },
        ]
        payload = "\n".join(json.dumps(r) for r in bad_requests) + "\n"
        go_out = subprocess.run([str(self.bins.go_guard)], input=payload, text=True, capture_output=True, check=True).stdout.splitlines()
        lean_out = subprocess.run([str(self.bins.lean_guard)], input=payload, text=True, capture_output=True, check=True).stdout.splitlines()
        self.assertEqual(len(go_out), len(bad_requests))
        self.assertEqual(len(lean_out), len(bad_requests))
        for idx, (g_raw, l_raw) in enumerate(zip(go_out, lean_out)):
            gv, lv = json.loads(g_raw), json.loads(l_raw)
            self.assertTrue(bool(gv.get("error")), f"Go CLI accepted bad request #{idx}: {gv}")
            self.assertTrue(bool(lv.get("error")), f"Lean CLI accepted bad request #{idx}: {lv}")
            self.assertFalse(gv["blocked"])
            self.assertFalse(lv["blocked"])

    def test_06_full_520_case_3way_differential_parity(self) -> None:
        """520-case 3-way set-exact differential parity (20 deterministic + 500 seeded random graphs)."""
        cases = build_all_3way_cases(num_random=500)
        self.assertGreaterEqual(len(cases), 520)
        stats = verify_3way_cases(self.bins, cases)
        TestClosureParitySuite.last_stats = stats
        self.assertEqual(stats["total_cases"], 520)
        self.assertGreater(stats["delivered_closures"], 150)
        self.assertGreater(stats["withheld_closures"], 150)
        self.assertGreater(stats["budget_closures"], 20)
        self.assertGreater(stats["strict_w_up_subset_w_star"], 25)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestClosureParitySuite)
    res = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    if not res.wasSuccessful():
        return 1

    stats = TestClosureParitySuite.last_stats
    print(
        f"OK: 3-way Lean (`lean-closure-cli` + `lean-guard`) vs Python (`unified_pull.closure_bfs_py`) "
        f"vs Go (`core/cmd/pledge-guard`) exact set parity across {stats['total_cases']}/{stats['total_cases']} "
        f"cases (delivered={stats['delivered_closures']}, withheld={stats['withheld_closures']}, "
        f"budget_exceeded={stats['budget_closures']}, strict W^up < W* witnesses={stats['strict_w_up_subset_w_star']}, "
        f"unit_tests={res.testsRun}/{res.testsRun}, 0 mismatches)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
