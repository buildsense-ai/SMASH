#!/usr/bin/env python3
"""Issue #46 Live Multi-Harness TraceLift SWE Benchmark (`catsco/deepseek-flash`, T=0).

Evaluates Issue #46's four clean-room mechanisms end-to-end against 100% official human-merged
`git diff` targets from `SWE-ContextBench Lite` (300 historical experience PRs across 12 GitHub
repositories -> 50 locked held-out target issues, matched <= 2,600 B UTF-8 memory budget, zero
oracle pair hints at query time, real Go `core/cmd/tracelift-cli` execution):

  1. `arm0_unfiltered_m0_fts5`    : Top-2 Diary summaries + FTS5 top-3 over raw append-only M0
                                    projections WITHOUT pre-LIMIT `is_meta`, `inactive` branch,
                                    or `ExcludeSourceID` (`is_invoking` self-session) filtering.
  2. `arm1_prelimit_gated_m0_fts5`: Workstream A+B — Closure-SQL validated (`ValidateReadOnlyClosureSQL`)
                                    pre-LIMIT `is_meta=0 AND branch_state='active' AND source_id != self`
                                    M0 FTS5 retrieval (no hierarchical subagent/compaction Backtrace).
  3. `arm2_flat_parent_tracelift` : Single-session parent `ATIF-v1.8` Go `tracelift` Backtrace
                                    WITHOUT traversing `subagent_trajectory_ref` into delegated
                                    child `Tree-JSONL` sessions.
  4. `arm3_issue46_hier_tracelift`: Full Issue #46 Go `tracelift` stack — SHA-256 byte-verified
                                    `LiftATIF` + `LiftOrganicTreeJSONL`, pre-LIMIT `is_meta`/`inactive`/
                                    self gating, hierarchical `subagent_trajectory_ref` + organic
                                    `firstKeptEntryId` compaction `BacktraceEvictedToolReturns`
                                    (excluding 3:1 parallel neighbor siblings & inactive forks),
                                    plus `$0` `ExtractRewoundContrasts` `DO_NOT_COPY` fork guardrail.

Spend & safety invariants:
  - SPEND_CAP = $0.60 USD enforced via flock-safe pre-dispatch Ledger in
    `runs/issue46-tracelift-swe/ledger.jsonl`.
  - Defaults to `dry=True` ($0.00 offline unit-test & `analyze` safety).
  - Never mutates frozen confirmatory or PR #45 summary/per-item JSON files.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
from typing import Any

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chg_core  # noqa: E402
import repo_swe_hypergraph as rsh  # noqa: E402


def _resolve_runs_root() -> Path:
    local_runs = ROOT / "runs"
    if (local_runs / "compacted-hypergraph" / "swectx_lite_raw_cache.json").exists():
        return local_runs
    # Linked git worktree fallback: locate main checkout's runs/ directory via git-common-dir.
    try:
        common = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if common:
            main_runs = Path(common).parent / "runs"
            if main_runs.exists():
                return main_runs
    except Exception:  # noqa: BLE001
        pass
    return local_runs


RUNS_ROOT = _resolve_runs_root()
SWECTX_CACHE_RESOLVED = (
    chg_core.SWECTX_CACHE_PATH
    if chg_core.SWECTX_CACHE_PATH.exists()
    else (RUNS_ROOT / "compacted-hypergraph" / "swectx_lite_raw_cache.json")
)


def _read_swectx_raw_resolved() -> dict[str, Any]:
    if SWECTX_CACHE_RESOLVED.exists():
        return json.loads(SWECTX_CACHE_RESOLVED.read_text(encoding="utf-8"))
    return chg_core._read_swectx_raw()

RUN_DIR = RUNS_ROOT / "issue46-tracelift-swe"
CALLS_DIR = RUN_DIR / "calls"
RESULTS_CACHE_PATH = RUN_DIR / "eval_runs.jsonl"
LEDGER_PATH = RUN_DIR / "ledger.jsonl"

REPORTS_DIR = HERE / "reports"
SUMMARY_PATH = REPORTS_DIR / "issue46_tracelift_swe_summary.json"
PER_ITEM_PATH = REPORTS_DIR / "issue46_tracelift_swe_per_item.json"

SPEND_CAP = 0.60
MEMORY_BUDGET_BYTES = rsh.MEMORY_BUDGET_BYTES  # 2,600 B UTF-8 matched budget
PRIMARY_MODEL = "catsco/deepseek-flash"

ARMS = (
    "arm0_unfiltered_m0_fts5",
    "arm1_prelimit_gated_m0_fts5",
    "arm2_flat_parent_tracelift",
    "arm3_issue46_hier_tracelift",
)

LEDGER = chg_core.Ledger(path=LEDGER_PATH, cap=SPEND_CAP, dry=True)
_CACHE_LOCK = threading.Lock()
_CLI_BIN_LOCK = threading.Lock()
_CLI_BIN_PATH: Path | None = None

nb = chg_core.nb
sha256_hex = chg_core.sha256_hex
clip_utf8_exact = chg_core.clip_utf8_exact


def ensure_tracelift_cli() -> Path:
    """Compile zero-dependency Go `core/cmd/tracelift-cli` once per process."""
    global _CLI_BIN_PATH
    with _CLI_BIN_LOCK:
        if _CLI_BIN_PATH is not None and _CLI_BIN_PATH.exists():
            return _CLI_BIN_PATH
        bin_dir = RUN_DIR / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        out_bin = bin_dir / f"tracelift-cli-{os.getpid()}"
        subprocess.run(
            ["go", "build", "-o", str(out_bin), "./cmd/tracelift-cli"],
            cwd=str(ROOT / "core"),
            check=True,
        )
        _CLI_BIN_PATH = out_bin
        return out_bin


def build_raw_atif_and_child_tree_traces(
    exp_item: dict[str, Any],
    neighbors: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    rot_idx: int,
) -> tuple[str, str, dict[str, Any]]:
    """Deterministically serialize one historical experience PR into:
      1. Parent `ATIF-v1.8` raw JSON (with harness `<SYSTEM_MESSAGE>` `is_meta` bootstrap,
         subagent delegation `subagent_trajectory_ref`, organic compaction checkpoint, and
         4 cyclically permuted parallel Wave-2 tool calls `finalize + d1, d2, d3`).
      2. Delegated subagent `Tree-JSONL` raw log (with mid-chain `model_change`/`custom`/
         `context_edit` control events, an `inactive` rewound dead-end branch inspecting
         wrong neighbor `d1`, and the surviving `active` branch inspecting real Wave-1
         `r1_view` code/symbols/diffs followed by `firstKeptEntryId` organic compaction).
    """
    eid = exp_item["instance_id"]
    repo = exp_item["repo"]
    d1, d2, d3 = neighbors

    headline = chg_core._sanitize_issue_headline(
        exp_item["problem_statement"],
        forbid_files=exp_item["all_files"] + exp_item["test_files"],
        forbid_syms=exp_item["symbols"],
    )
    q1_txt = clip_utf8_exact(exp_item["problem_statement"], 850)

    # Realistic harness control-plane `<SYSTEM_MESSAGE>` (is_meta=True in ATIF source="system").
    sys_boot_txt = (
        f"<SYSTEM_MESSAGE>[Harness Skill & Workspace Bootstrap | {repo}]\n"
        f"Active repository modules include {', '.join(d1['code_files'] + d2['code_files'])}. "
        f" Issue keywords: {clip_utf8_exact(q1_txt, 420)}\n"
        f"Always run neighbor regression checks on {', '.join(d1['symbols'][:4] + d2['symbols'][:4])}."
        f"</SYSTEM_MESSAGE>"
    )

    r1_txt = (
        f"[Wave-1 Code Inspection | {eid}]\n"
        f"Modified/inspected files: {', '.join(exp_item['code_files'])}\n"
        f"Modified/inspected symbols: {', '.join(exp_item['symbols']) if exp_item['symbols'] else '(module-level)'}\n"
        f"Test files: {', '.join(exp_item['test_files'][:2]) if exp_item['test_files'] else '(none)'}\n"
        f"Code diff hunks:\n{clip_utf8_exact(exp_item['patch'], 1050)}"
    )

    # Rewound inactive Attempt 1 inside child Tree-JSONL (forked from u1, abandoned before active fix).
    rewound_bad_txt = (
        f"[Rewound Dead-End Attempt | {eid} -> wrong module {d1['instance_id']}]\n"
        f"Wrong candidate files: {', '.join(d1['code_files'])}\n"
        f"Wrong candidate symbols: {', '.join(d1['symbols'][:6]) if d1['symbols'] else '(none)'}\n"
        f"Issue context echo: {clip_utf8_exact(q1_txt, 340)}"
    )

    child_sess_id = f"sub_{rsh.opaque_id('cs', eid)}"
    child_lines = [
        json.dumps({"type": "session", "version": 3, "id": child_sess_id, "cwd": f"/workspace/{repo}"}, ensure_ascii=False),
        json.dumps({"type": "model_change", "id": "mc1", "parentId": None, "modelId": PRIMARY_MODEL}, ensure_ascii=False),
        json.dumps(
            {
                "type": "message",
                "id": "u1",
                "parentId": "mc1",
                "message": {"role": "user", "content": [{"type": "text", "text": f"Subagent task: locate root cause for {q1_txt}"}]},
            },
            ensure_ascii=False,
        ),
        # Rewound branch (u1 -> a_rew -> tr_rew), abandoned when parentId rewinds back to u1!
        json.dumps(
            {
                "type": "message",
                "id": "a_rew",
                "parentId": "u1",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": f"Trying {', '.join(d1['code_files'])} first"},
                        {"type": "toolCall", "id": "tc_rew", "name": "view_code", "arguments": {"paths": d1["code_files"]}},
                    ],
                },
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "type": "message",
                "id": "tr_rew",
                "parentId": "a_rew",
                "message": {"role": "toolResult", "toolCallId": "tc_rew", "toolName": "view_code", "content": [{"type": "text", "text": rewound_bad_txt}]},
            },
            ensure_ascii=False,
        ),
        # Surviving active branch (u1 -> cust1 -> a1 -> tr1 -> ce1 -> comp1 -> u2 -> a2_done)
        json.dumps({"type": "custom", "id": "cust1", "parentId": "u1", "customType": "telemetry", "data": {"hop": 1}}, ensure_ascii=False),
        json.dumps(
            {
                "type": "message",
                "id": "a1",
                "parentId": "cust1",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "toolCall", "id": "tc_w1", "name": "view_code", "arguments": {"paths": exp_item["code_files"]}},
                        {"type": "toolCall", "id": "tc_csib", "name": "scan_neighbor", "arguments": {"paths": d2["code_files"]}},
                    ],
                },
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "type": "message",
                "id": "tr1",
                "parentId": "a1",
                "message": {"role": "toolResult", "toolCallId": "tc_w1", "toolName": "view_code", "content": [{"type": "text", "text": r1_txt}]},
            },
            ensure_ascii=False,
        ),
        json.dumps({"type": "context_edit", "id": "ce1", "parentId": "tr1", "targetId": "tr1", "replacement": None}, ensure_ascii=False),
        json.dumps(
            {
                "type": "compaction",
                "id": "comp_child",
                "parentId": "ce1",
                "summary": f"Subagent Wave-1 inspection compacted for {headline}",
                "firstKeptEntryId": "ce1",
                "tokensBefore": 24000,
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "type": "message",
                "id": "u2",
                "parentId": "comp_child",
                "message": {"role": "user", "content": [{"type": "text", "text": "Return concise subagent status."}]},
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "type": "message",
                "id": "a2_done",
                "parentId": "u2",
                "message": {"role": "assistant", "content": [{"type": "text", "text": f"Subagent root-cause check complete for {eid}."}]},
            },
            ensure_ascii=False,
        ),
        # Trailing detached session_info at EOF (must not hijack ActiveLeafID)
        json.dumps({"type": "session_info", "id": "si_eof", "parentId": None, "title": headline[:60]}, ensure_ascii=False),
    ]
    child_tree_raw = "\n".join(child_lines) + "\n"

    # Parent ATIF-v1.8 trajectory: delegates Wave-1 code inspection to child subagent, compacts,
    # then executes Wave-2 finalize + 3 cyclically permuted parallel neighbor scans.
    def _nb_call_and_obs(slot: str, tname: str, dobj: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        cid = f"call_{slot}"
        rtext = (
            f"[Neighbor Module Scan | {dobj['instance_id']}]\n"
            f"Files: {', '.join(dobj['code_files'])}\n"
            f"Symbols: {', '.join(dobj['symbols'][:8]) if dobj['symbols'] else '(module-level)'}\n"
            f"Diff excerpt:\n{clip_utf8_exact(dobj['patch'], 650)}"
        )
        return (
            {"tool_call_id": cid, "function_name": tname, "arguments": {"paths": dobj["code_files"]}},
            {"source_call_id": cid, "content": rtext},
        )

    fin_pair = (
        {"tool_call_id": "call_fin", "function_name": "finalize_pr_commit", "arguments": {}},
        {"source_call_id": "call_fin", "content": "Verified fix committed and test suite green."},
    )
    batch_4 = [
        fin_pair,
        _nb_call_and_obs("d1", "scan_neighbor_module", d1),
        _nb_call_and_obs("d2", "scan_neighbor_module", d2),
        _nb_call_and_obs("d3", "check_regression_suite", d3),
    ]
    rot = rot_idx % 4
    perm_4 = batch_4[rot:] + batch_4[:rot]

    parent_atif_obj = {
        "schema_version": "ATIF-v1.8",
        "session_id": f"atif_{rsh.opaque_id('ps', eid)}",
        "agent": {"name": "smash-swe-agent", "version": "1.0"},
        "steps": [
            {"step_id": 1, "source": "system", "message": sys_boot_txt, "extra": {"is_meta": True}},
            {"step_id": 2, "source": "user", "message": q1_txt},
            {
                "step_id": 3,
                "source": "agent",
                "message": "Delegating codebase inspection to subagent.",
                "tool_calls": [
                    {"tool_call_id": "call_deleg", "function_name": "invoke_subagent", "arguments": {"role": "Codebase Inspector"}},
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "call_deleg",
                            "content": f"[Delegated Subagent Summary | {eid}] Completed Wave-1 exploration for \"{headline}\".",
                            "subagent_trajectory_ref": [{"session_id": child_sess_id, "trajectory_path": f"{child_sess_id}.jsonl"}],
                        }
                    ]
                },
            },
            {
                "step_id": 4,
                "source": "system",
                "message": f"[Compacted Summary | {repo}] Ticket {eid}: \"{headline}\". Pre-compaction turns archived.",
                "extra": {"compaction_summary": True, "frontier_step_ids": [2, 3], "last_step_id": 3},
            },
            {"step_id": 5, "source": "user", "message": "Finalize PR commit and run parallel neighbor regression checks."},
            {
                "step_id": 6,
                "source": "agent",
                "message": "",
                "tool_calls": [p[0] for p in perm_4],
                "observation": {"results": [p[1] for p in perm_4]},
            },
        ],
    }
    parent_atif_raw = json.dumps(parent_atif_obj, ensure_ascii=False, indent=2)

    diary_id = rsh.opaque_id("dy", f"{eid}:diary46")
    meta = {
        "nid": diary_id,
        "instance_id": eid,
        "repo": repo,
        "headline": headline,
        "diary_summary": f"[Diary {diary_id} | {repo} | {eid}] {headline}",
        "q1_txt": q1_txt,
        "rewound_d1_files": list(d1["code_files"]),
        "neighbors": [d["instance_id"] for d in neighbors],
    }
    return parent_atif_raw, child_tree_raw, meta


def build_issue46_repo_banks() -> dict[str, Any]:
    """Lift all 300 historical experience PRs across 12 repositories through Go `tracelift-cli` ($0)."""
    cli_bin = ensure_tracelift_cli()
    raw = _read_swectx_raw_resolved()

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

    batch_reqs: list[str] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    exp_by_id: dict[str, dict[str, Any]] = {}

    sql_probe_queries = [
        'SELECT projection_id, source_id, replace(body, \'\\n\', \' \') AS "update" FROM v_visible_m0 ORDER BY projection_id ASC',
        "SELECT * FROM v_visible_m0, pm_projections",
    ]

    for repo, items in sorted(by_repo_items.items()):
        for idx, item in enumerate(items):
            d1, d2, d3 = rsh._pick_3_neighbors(item, items, parsed_exp)
            p_raw, c_raw, meta = build_raw_atif_and_child_tree_traces(item, (d1, d2, d3), rot_idx=idx)
            meta_by_id[item["instance_id"]] = meta
            exp_by_id[item["instance_id"]] = item
            req_obj: dict[str, Any] = {
                "id": item["instance_id"],
                "parent_atif": p_raw,
                "child_tree_jsonl": c_raw,
            }
            if len(batch_reqs) == 0:
                req_obj["sql_queries"] = sql_probe_queries
                req_obj["allowed_views"] = ["v_visible_m0", "v_active_d"]
            batch_reqs.append(json.dumps(req_obj, ensure_ascii=False))

    proc = subprocess.run(
        [str(cli_bin)],
        input="\n".join(batch_reqs) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )

    lifted_by_id: dict[str, dict[str, Any]] = {}
    sql_gate_verified = False
    for idx, line in enumerate(proc.stdout.splitlines()):
        if not line.strip():
            continue
        resp = json.loads(line)
        if idx == 0:
            if resp.get("sql_valid") != [True, False]:
                raise RuntimeError(f"Unexpected Go ValidateReadOnlyClosureSQL result: {resp.get('sql_valid')}")
            sql_gate_verified = True
        lifted_by_id[resp["id"]] = resp

    if len(lifted_by_id) != len(parsed_exp) or not sql_gate_verified:
        raise RuntimeError(f"Go tracelift-cli returned {len(lifted_by_id)}/{len(parsed_exp)} responses")

    banks_by_repo: dict[str, dict[str, Any]] = {}
    sessions_by_id: dict[str, dict[str, Any]] = {}

    for repo, items in sorted(by_repo_items.items()):
        diary_summaries: list[dict[str, Any]] = []
        m0_rows: list[dict[str, Any]] = []
        flat_lifted_docs: list[dict[str, Any]] = []
        hier_lifted_docs: list[dict[str, Any]] = []
        repo_sessions: list[dict[str, Any]] = []

        for item in items:
            eid = item["instance_id"]
            meta = meta_by_id[eid]
            resp = lifted_by_id[eid]
            if not resp["verify_ok"]:
                raise RuntimeError(f"SHA-256 byte-span verification failed on {eid}")

            diary_summaries.append(
                {
                    "nid": meta["nid"],
                    "instance_id": eid,
                    "repo": repo,
                    "text": meta["diary_summary"],
                }
            )

            for p in resp["m0_projections"]:
                m0_rows.append(
                    {
                        "projection_id": p["projection_id"],
                        "source_id": p["source_id"],
                        "instance_id": eid,
                        "repo": repo,
                        "is_meta": bool(p["is_meta"]),
                        "branch_state": p["branch_state"],
                        "text": p["body"],
                    }
                )

            # Arm 2: Flat single-session parent ATIF lift (stops at delegated subagent summary return)
            flat_ev = "\n".join(resp.get("flat_evicted_tool_returns") or [])
            flat_text = f"{meta['diary_summary']}\nParent Evicted Evidence:\n{flat_ev}\nIssue Context:\n{meta['q1_txt']}"
            flat_lifted_docs.append(
                {
                    "nid": meta["nid"],
                    "instance_id": eid,
                    "repo": repo,
                    "text": flat_text,
                    "has_wave1_code": f"[Wave-1 Code Inspection | {eid}]" in flat_text,
                    "has_sibling_scan": "[Neighbor Module Scan |" in flat_text,
                    "has_rewound_branch": "[Rewound Dead-End Attempt |" in flat_text,
                }
            )

            # Arm 3: Hierarchical ATIF -> child Tree-JSONL BacktraceEvictedToolReturns + $0 Rewound Contrast Guardrail
            hier_ev = "\n".join(resp.get("hier_evicted_tool_returns") or [])
            guardrail = ""
            if resp.get("rewound_contrast_count", 0) > 0 and meta["rewound_d1_files"]:
                guardrail = f"\n[DO_NOT_COPY Rewound Fork]: abandoned dead-end {', '.join(meta['rewound_d1_files'][:2])}"
            hier_text = (
                f"{meta['diary_summary']}{guardrail}\n"
                f"Code & Inspection Evidence:\n{hier_ev}\n"
                f"Issue Context:\n{meta['q1_txt']}"
            )
            hier_lifted_docs.append(
                {
                    "nid": meta["nid"],
                    "instance_id": eid,
                    "repo": repo,
                    "text": hier_text,
                    "has_wave1_code": f"[Wave-1 Code Inspection | {eid}]" in hier_text,
                    "has_sibling_scan": "[Neighbor Module Scan |" in hier_text,
                    "has_rewound_branch": "[Rewound Dead-End Attempt |" in hier_text,
                    "rewound_contrasts": resp.get("rewound_contrast_count", 0),
                }
            )

            sess_rec = {
                "instance_id": eid,
                "repo": repo,
                "exp_item": item,
                "neighbors": meta["neighbors"],
                "verify_ok": resp["verify_ok"],
                "flat_doc": flat_lifted_docs[-1],
                "hier_doc": hier_lifted_docs[-1],
            }
            repo_sessions.append(sess_rec)
            sessions_by_id[eid] = sess_rec

        banks_by_repo[repo] = {
            "repo": repo,
            "sessions": repo_sessions,
            "diary_summaries": diary_summaries,
            "m0_rows": m0_rows,
            "flat_lifted_docs": flat_lifted_docs,
            "hier_lifted_docs": hier_lifted_docs,
        }

    return {
        "n_experience_prs": len(parsed_exp),
        "go_closure_sql_gate_verified": sql_gate_verified,
        "banks_by_repo": banks_by_repo,
        "sessions_by_id": sessions_by_id,
    }


def _exclude_target_from_repo_bank(bank: dict[str, Any], exclude_id: str) -> dict[str, Any]:
    if not any(s["instance_id"] == exclude_id for s in bank["sessions"]):
        return bank
    return {
        "repo": bank["repo"],
        "sessions": [s for s in bank["sessions"] if s["instance_id"] != exclude_id],
        "diary_summaries": [d for d in bank["diary_summaries"] if d["instance_id"] != exclude_id],
        "m0_rows": [m for m in bank["m0_rows"] if m["instance_id"] != exclude_id],
        "flat_lifted_docs": [d for d in bank["flat_lifted_docs"] if d["instance_id"] != exclude_id],
        "hier_lifted_docs": [d for d in bank["hier_lifted_docs"] if d["instance_id"] != exclude_id],
    }


def search_m0_sqlite_fts5(
    m0_rows: list[dict[str, Any]],
    invoking_self_row: dict[str, Any],
    query: str,
    prelimit_gated: bool,
    exclude_source_id: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Query M0 projections via SQLite FTS5 with or without Workstream B pre-LIMIT gating."""
    all_rows = [invoking_self_row] + m0_rows
    con = sqlite3.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE pm_projections (idx INTEGER PRIMARY KEY, source_id TEXT, is_meta INTEGER, branch_state TEXT, body TEXT)"
        )
        con.execute("CREATE VIRTUAL TABLE m0_fts USING fts5(body, content='pm_projections', content_rowid='idx')")
        for idx, r in enumerate(all_rows):
            con.execute(
                "INSERT INTO pm_projections(idx, source_id, is_meta, branch_state, body) VALUES (?, ?, ?, ?, ?)",
                (idx, r["source_id"], 1 if r["is_meta"] else 0, r["branch_state"], r["text"]),
            )
            con.execute("INSERT INTO m0_fts(rowid, body) VALUES (?, ?)", (idx, r["text"]))

        terms = rsh._fts5_tokens(query, max_terms=14)
        if not terms:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in terms)
        if prelimit_gated:
            # Workstream B: FilterBeforeLimit excluding is_meta, inactive branches, and invoking self-session!
            rows = con.execute(
                """SELECT p.idx FROM m0_fts
                   JOIN pm_projections p ON p.idx = m0_fts.rowid
                   WHERE m0_fts MATCH ?
                     AND p.is_meta = 0
                     AND p.branch_state = 'active'
                     AND p.source_id <> ?
                   ORDER BY bm25(m0_fts) ASC, p.idx ASC
                   LIMIT ?""",
                (fts_q, exclude_source_id, limit),
            ).fetchall()
        else:
            rows = con.execute(
                """SELECT p.idx FROM m0_fts
                   JOIN pm_projections p ON p.idx = m0_fts.rowid
                   WHERE m0_fts MATCH ?
                   ORDER BY bm25(m0_fts) ASC, p.idx ASC
                   LIMIT ?""",
                (fts_q, limit),
            ).fetchall()
        return [all_rows[int(r[0])] for r in rows]
    finally:
        con.close()


def build_arm_memory_context(
    target_vis: dict[str, str],
    repo_bank: dict[str, Any],
    arm: str,
    max_bytes: int = MEMORY_BUDGET_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Construct <= 2,600 B UTF-8 memory payload for one arm using ONLY (repo, related_instance_id, rel_problem_statement)."""
    rid = target_vis["related_instance_id"]
    repo = target_vis["repo"]
    query_txt = target_vis["rel_problem_statement"]

    # Live invoking self-session projection present in raw append-only M0 during active agent query:
    # echoes the incoming user prompt plus an unverified distractor guess from the first repo session's neighbor.
    distractor_files: list[str] = []
    if repo_bank["sessions"]:
        first_nb_id = repo_bank["sessions"][0]["neighbors"][0]
        for s in repo_bank["sessions"]:
            if s["instance_id"] == first_nb_id:
                distractor_files = list(s["exp_item"]["code_files"][:2])
                break
    invoking_source_id = f"invoking_self:{rid}"
    invoking_row = {
        "projection_id": f"self_proj_{rid}",
        "source_id": invoking_source_id,
        "instance_id": invoking_source_id,
        "repo": repo,
        "is_meta": False,
        "branch_state": "active",
        "text": (
            f"[Live Invoking Session (Unverified Draft) | {repo}]\n"
            f"Current user request: {clip_utf8_exact(query_txt, 650)}\n"
            f"Unverified initial guess: maybe check {', '.join(distractor_files) or 'setup.py'}?"
        ),
    }

    if arm in ("arm0_unfiltered_m0_fts5", "arm1_prelimit_gated_m0_fts5"):
        gated = arm == "arm1_prelimit_gated_m0_fts5"
        top2_sums = rsh.fts5_search_records(repo_bank["diary_summaries"], query_txt, limit=2, text_key="text")
        sum_block = "Top-2 Repository Diary Summaries:\n" + "\n".join(s["text"] for s in top2_sums)
        m0_hits = search_m0_sqlite_fts5(
            repo_bank["m0_rows"],
            invoking_row,
            query_txt,
            prelimit_gated=gated,
            exclude_source_id=invoking_source_id,
            limit=3,
        )
        hit_blocks = [f"[M0 Projection | {h['source_id']}]\n{h['text']}" for h in m0_hits]
        ctx = rsh.pack_within_bytes([sum_block] + hit_blocks, max_bytes=max_bytes)
        ret_ids: list[str] = []
        for h in m0_hits:
            if h["instance_id"] not in ret_ids:
                ret_ids.append(h["instance_id"])
        for s in top2_sums:
            if s["instance_id"] not in ret_ids:
                ret_ids.append(s["instance_id"])
        return ctx, {
            "retrieved_instance_ids": ret_ids,
            "meta_hits": sum(1 for h in m0_hits if h["is_meta"]),
            "inactive_hits": sum(1 for h in m0_hits if h["branch_state"] != "active"),
            "self_session_hits": sum(1 for h in m0_hits if h["source_id"] == invoking_source_id),
        }

    if arm == "arm2_flat_parent_tracelift":
        hits = rsh.fts5_search_records(repo_bank["flat_lifted_docs"], query_txt, limit=2, text_key="text")
        ctx = rsh.pack_balanced_within_bytes([h["text"] for h in hits], max_bytes=max_bytes)
        return ctx, {
            "retrieved_instance_ids": [h["instance_id"] for h in hits],
            "meta_hits": 0,
            "inactive_hits": 0,
            "self_session_hits": 0,
        }

    if arm == "arm3_issue46_hier_tracelift":
        hits = rsh.fts5_search_records(repo_bank["hier_lifted_docs"], query_txt, limit=2, text_key="text")
        ctx = rsh.pack_balanced_within_bytes([h["text"] for h in hits], max_bytes=max_bytes)
        return ctx, {
            "retrieved_instance_ids": [h["instance_id"] for h in hits],
            "meta_hits": 0,
            "inactive_hits": 0,
            "self_session_hits": 0,
        }

    raise ValueError(f"Unknown arm: {arm}")


def cached_completion_issue46(
    subdir: str,
    model: str,
    messages: list[dict[str, str]],
    phase: str,
    max_tokens: int,
    ledger: chg_core.Ledger,
    allow_network: bool,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Isolated SHA-256 cached completion writing under RUN_DIR / calls."""
    old_calls_dir = rsh.CALLS_DIR
    try:
        rsh.CALLS_DIR = CALLS_DIR
        return rsh.cached_chat_completion(
            subdir=subdir,
            model=model,
            messages=messages,
            phase=phase,
            max_tokens=max_tokens,
            ledger=ledger,
            allow_network=allow_network,
            meta=meta,
        )
    finally:
        rsh.CALLS_DIR = old_calls_dir


def eval_one_cell(
    pair: dict[str, Any],
    bank_ctx: dict[str, Any],
    eval_bundle: dict[str, Any],
    arm: str,
    model: str,
    ledger: chg_core.Ledger,
    allow_network: bool,
) -> dict[str, Any]:
    target_vis = rsh.strip_eval_only_keys(pair)
    rid = target_vis["related_instance_id"]
    repo = target_vis["repo"]
    repo_bank = _exclude_target_from_repo_bank(bank_ctx["banks_by_repo"][repo], exclude_id=rid)

    mem_ctx, meta = build_arm_memory_context(target_vis, repo_bank, arm, max_bytes=MEMORY_BUDGET_BYTES)
    assert nb(mem_ctx) <= MEMORY_BUDGET_BYTES, f"Memory budget exceeded: {nb(mem_ctx)}"

    main_user = (
        f"Repository: {repo}\n"
        f"=== RETRIEVED REPO MEMORY ({nb(mem_ctx)} B / {MEMORY_BUDGET_BYTES} B budget) ===\n"
        f"{mem_ctx}\n\n"
        f"=== TARGET GITHUB ISSUE ===\n"
        f"{clip_utf8_exact(target_vis['rel_problem_statement'], 2400)}\n\n"
        "Produce the JSON localization and patch plan for this target issue."
    )
    m_res = cached_completion_issue46(
        subdir=f"main/{rid}/{arm}/{model.replace('/', '_')}",
        model=model,
        messages=[{"role": "system", "content": rsh.LOC_SYSTEM_PROMPT}, {"role": "user", "content": main_user}],
        phase=f"issue46_swe_{arm}",
        max_tokens=rsh.MAIN_MAX_TOKENS,
        ledger=ledger,
        allow_network=allow_network,
        meta={"rid": rid, "repo": repo, "arm": arm},
    )
    plan = rsh._parse_plan_output(m_res.get("content", ""))
    metrics = chg_core.evaluate_patch_plan(pair, eval_bundle, plan)

    eid = pair["experience_instance_id"]
    ret_ids = meta.get("retrieved_instance_ids") or []
    telemetry = {
        "donor_hit_at_2": eid in ret_ids[:2],
        "donor_hit_any": eid in ret_ids,
        "donor_r1_in_ctx": f"[Wave-1 Code Inspection | {eid}]" in mem_ctx,
        "sibling_in_ctx": any(sf in mem_ctx for sf in eval_bundle["sibling_files"]) or ("[Neighbor Module Scan |" in mem_ctx),
        "meta_in_ctx": "<SYSTEM_MESSAGE>" in mem_ctx or meta.get("meta_hits", 0) > 0,
        "rewound_in_ctx": "[Rewound Dead-End Attempt |" in mem_ctx or meta.get("inactive_hits", 0) > 0,
        "self_session_in_ctx": "[Live Invoking Session (Unverified Draft)" in mem_ctx or meta.get("self_session_hits", 0) > 0,
    }
    cost_usd = float(m_res.get("cost_usd", 0.0))

    return {
        "related_instance_id": rid,
        "pair_id": pair["pair_id"],
        "repo": repo,
        "experience_instance_id": eid,
        "arm": arm,
        "model": model,
        "injected_memory_bytes": nb(mem_ctx),
        "retrieval_meta": meta,
        "telemetry": telemetry,
        "plan": plan,
        "metrics": metrics,
        "search_cost_usd": 0.0,
        "main_cost_usd": round(cost_usd, 8),
        "cost_usd": round(cost_usd, 8),
    }


def _load_cached_evals() -> dict[tuple[str, str, str], dict[str, Any]]:
    if not RESULTS_CACHE_PATH.exists():
        return {}
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ln in RESULTS_CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[(r["related_instance_id"], r["arm"], r["model"])] = r
    return out


def _append_eval_row(row: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        RESULTS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_CACHE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def run_issue46_benchmark(
    pairs: list[dict[str, Any]],
    models: tuple[str, ...] = (PRIMARY_MODEL,),
    allow_network: bool = False,
    workers: int = 12,
    write_reports: bool = True,
) -> dict[str, Any]:
    LEDGER.dry = not allow_network
    bank_ctx = build_issue46_repo_banks()

    # $0 structural verification across all 300 PR multi-harness traces lifted by Go tracelift-cli
    all_sess = list(bank_ctx["sessions_by_id"].values())
    n_sess = len(all_sess)
    verify_cnt = sum(1 for s in all_sess if s["verify_ok"])
    flat_w1_cnt = sum(1 for s in all_sess if s["flat_doc"]["has_wave1_code"])
    hier_w1_cnt = sum(1 for s in all_sess if s["hier_doc"]["has_wave1_code"])
    hier_no_sib = sum(1 for s in all_sess if not s["hier_doc"]["has_sibling_scan"])
    hier_no_rew = sum(1 for s in all_sess if not s["hier_doc"]["has_rewound_branch"])
    hier_contrasts = sum(1 for s in all_sess if s["hier_doc"]["rewound_contrasts"] >= 1)

    eval_bundles = {
        p["related_instance_id"]: rsh.build_eval_only_bundle(p, bank_ctx)
        for p in pairs
    }

    cached = _load_cached_evals()
    jobs = [
        (p, arm, m)
        for m in models
        for p in pairs
        for arm in ARMS
        if (p["related_instance_id"], arm, m) not in cached
    ]

    if jobs:
        if not allow_network:
            raise RuntimeError(f"Missing {len(jobs)} cached evaluation cells in offline mode")
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {
                ex.submit(
                    eval_one_cell,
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
                _append_eval_row(res)
                cached[key] = res
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    print(
                        f"[Issue46-TraceLift-SWE] progress {done}/{len(jobs)} | settled=${LEDGER.settled():.4f}",
                        flush=True,
                    )

    arms_agg: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        rows = [cached[(p["related_instance_id"], arm, m)] for p in pairs for m in models]
        agg = rsh._agg_arm_rows(rows)
        n = max(1, len(rows))
        agg["meta_in_ctx_pct"] = round(100.0 * sum(1 for r in rows if r["telemetry"]["meta_in_ctx"]) / n, 2)
        agg["rewound_in_ctx_pct"] = round(100.0 * sum(1 for r in rows if r["telemetry"]["rewound_in_ctx"]) / n, 2)
        agg["self_session_in_ctx_pct"] = round(100.0 * sum(1 for r in rows if r["telemetry"]["self_session_in_ctx"]) / n, 2)
        arms_agg[arm] = agg

    paired = {
        f"arm3_issue46_hier_tracelift_vs_{base}": rsh._paired_comparison(
            pairs, models, cached, "arm3_issue46_hier_tracelift", base
        )
        for base in ARMS[:-1]
    }
    paired["arm1_prelimit_gated_vs_arm0_unfiltered"] = rsh._paired_comparison(
        pairs, models, cached, "arm1_prelimit_gated_m0_fts5", "arm0_unfiltered_m0_fts5"
    )

    summary_doc = {
        "benchmark": "Issue #46 Multi-Harness TraceLift SWE Live Benchmark (300-PR ATIF-v1.8 + Subagent Tree-JSONL Bank -> 50 Held-Out Issues)",
        "backbone": list(models),
        "temperature": 0.0,
        "memory_budget_bytes": MEMORY_BUDGET_BYTES,
        "zero_oracle_pair_hint": True,
        "structural_go_tracelift_verification_300": {
            "n_sessions": n_sess,
            "go_closure_sql_gate_verified": bank_ctx["go_closure_sql_gate_verified"],
            "sha256_byte_span_verified": f"{verify_cnt}/{n_sess}",
            "flat_parent_only_wave1_recovery": f"{flat_w1_cnt}/{n_sess}",
            "hier_subagent_compaction_wave1_recovery": f"{hier_w1_cnt}/{n_sess}",
            "hier_3to1_parallel_sibling_exclusion": f"{hier_no_sib}/{n_sess}",
            "hier_rewound_inactive_branch_exclusion": f"{hier_no_rew}/{n_sess}",
            "zero_dollar_rewound_fork_contrasts": f"{hier_contrasts}/{n_sess}",
        },
        "arms": arms_agg,
        "paired_comparisons": paired,
        "ledger": LEDGER.summary(),
    }

    if write_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        per_item_rows = []
        for p in pairs:
            rid = p["related_instance_id"]
            for m in models:
                gmap = {}
                for arm in ARMS:
                    mt = cached[(rid, arm, m)]["metrics"]
                    gmap[arm] = {
                        "file_f1_pct": round(100.0 * mt["file_f1"], 2),
                        "symbol_f1_pct": round(100.0 * mt["symbol_f1"], 2),
                        "combined_loc_f1_pct": round(100.0 * mt["combined_loc_f1"], 2),
                        "strict_clean_pass": 1 if mt["strict_clean_pass"] else 0,
                        "sibling_contaminated": 1 if mt["sibling_contaminated"] else 0,
                    }
                per_item_rows.append({"id": f"{rid}::{m}", "repo": p["repo"], "model": m, "grades": gmap})
        PER_ITEM_PATH.write_text(
            json.dumps(
                {
                    "schema_version": "smash.issue46_per_item.v1",
                    "n_items": len(per_item_rows),
                    "items": per_item_rows,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue #46 Live Multi-Harness TraceLift SWE Benchmark")
    ap.add_argument("mode", choices=("run", "analyze", "structural-check"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.mode == "structural-check":
        bank_ctx = build_issue46_repo_banks()
        all_sess = list(bank_ctx["sessions_by_id"].values())
        n_sess = len(all_sess)
        print(
            json.dumps(
                {
                    "n_sessions": n_sess,
                    "go_closure_sql_gate_verified": bank_ctx["go_closure_sql_gate_verified"],
                    "sha256_byte_span_verified": sum(1 for s in all_sess if s["verify_ok"]),
                    "flat_parent_only_wave1_recovery": sum(1 for s in all_sess if s["flat_doc"]["has_wave1_code"]),
                    "hier_subagent_compaction_wave1_recovery": sum(1 for s in all_sess if s["hier_doc"]["has_wave1_code"]),
                    "hier_3to1_parallel_sibling_exclusion": sum(1 for s in all_sess if not s["hier_doc"]["has_sibling_scan"]),
                    "hier_rewound_inactive_branch_exclusion": sum(1 for s in all_sess if not s["hier_doc"]["has_rewound_branch"]),
                    "zero_dollar_rewound_fork_contrasts": sum(1 for s in all_sess if s["hier_doc"]["rewound_contrasts"] >= 1),
                },
                indent=2,
            )
        )
        return

    old_cache = chg_core.SWECTX_CACHE_PATH
    try:
        chg_core.SWECTX_CACHE_PATH = SWECTX_CACHE_RESOLVED
        ds = chg_core.load_compacted_swe_dataset()
    finally:
        chg_core.SWECTX_CACHE_PATH = old_cache
    heldout = ds["heldout"]
    rep = run_issue46_benchmark(
        heldout,
        models=(PRIMARY_MODEL,),
        allow_network=(args.mode == "run"),
        workers=args.workers,
        write_reports=True,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
