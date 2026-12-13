#!/usr/bin/env python3
"""Zero-API ($0.00) deterministic wild-trajectory hypergraph signal-to-noise audit.

Audits three real trajectory / geometry sources in SMASH:
1. 130 unmodified public SWE coding-agent trajectories (7,212 tool steps) in
   runs/bench-recon/{hero,rebench,smith}.jsonl
2. 60 real GitHub multi-PR pairs (+ full 95-pair/98-link pool) in
   SWE-ContextBench Lite (runs/compacted-hypergraph/swectx_lite_raw_cache.json
   or runs/bench-recon/swectx/*.parquet)
3. 1,469 real production coding-agent session geometry statistics in
   paper/reproducibility/session_geometry_1469.json

Supports two modes:
- Default ($0 offline verification, works in a clean git clone without runs/):
  Validates paper/reproducibility/real_trace_hypergraph_audit.json and
  paper/reproducibility/session_geometry_1469.json against strict sanitization
  hygiene and all derived structural invariants and ratios.
- --recompute (when runs/ is present locally):
  Recomputes all wild-trajectory and SWE-ContextBench Lite metrics from raw
  files and verifies exact agreement with real_trace_hypergraph_audit.json.

Run cleanly in isolated mode:
  python3 -I paper/reproducibility/audit_real_trace_hypergraph.py
  python3 -I paper/reproducibility/audit_real_trace_hypergraph.py --recompute
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DEFAULT_AUDIT_PATH = HERE / "real_trace_hypergraph_audit.json"
DEFAULT_GEOM_PATH = HERE / "session_geometry_1469.json"

FILE_EXTS = (
    "py", "pyx", "pxd", "pxi", "c", "cc", "cpp", "h", "hpp",
    "js", "jsx", "ts", "tsx", "rs", "go", "java", "rb", "php",
    "sh", "bash", "yaml", "yml", "toml", "ini", "cfg", "conf",
    "json", "md", "rst", "txt", "sql", "html", "css", "scss", "xml", "cmake", "in",
)
EXT_RE = re.compile(r"^[A-Za-z0-9_./-]+?\.(?:" + "|".join(FILE_EXTS) + r")$")
KNOWN_BASENAMES = frozenset({
    "Makefile", "Dockerfile", "LICENSE", "README",
    "Jenkinsfile", "Procfile", "Rakefile", "Gemfile",
})
STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "when", "where", "what",
    "which", "into", "return", "returns", "true", "false", "none", "self", "cls",
    "def", "class", "import", "pass", "else", "elif", "raise", "assert", "test",
    "tests", "should", "would", "could", "have", "has", "had", "does", "not",
    "only", "also", "using", "used", "use", "file", "files", "line", "lines",
})
GIT_REVERT_RE = re.compile(r"\bgit\s+(?:checkout\s+--|restore\b|reset\s+--hard|stash\b)")
DIR_OUT_MARKER = "files and directories up to"

SANITIZATION_PATTERNS = (
    ("local_user_path", r"/Users/"),
    ("bearer_token", r"Bearer\s+"),
    ("sk_api_key", r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}"),
    ("internal_host", r"https?://|127\.0\.0\.1|\blocalhost\b"),
)


class Verifier:
    """Minimal assertion recorder matching paper/reproducibility conventions."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            msg = f"[FAIL] {name}" + (f": {detail}" if detail else "")
            self.failed.append(msg)

    @staticmethod
    def close(a: float, b: float, tol: float = 1e-4) -> bool:
        return math.isclose(a, b, abs_tol=tol)


def check_sanitization(text: str) -> list[str]:
    """Return list of sanitization violations found in raw JSON text."""
    return [label for label, pat in SANITIZATION_PATTERNS if re.search(pat, text)]


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return None
    return val


def is_workspace_root(path: str) -> bool:
    p = path.rstrip("/")
    return p in ("", ".", "..", "/workspace", "/testbed") or bool(re.fullmatch(r"/?workspace/[^/]+", p))


def normalize_repo_path(path: str, ws_prefix: str | None) -> str:
    p = path.strip().strip("'\"(),;:")
    if is_workspace_root(p):
        return ""
    if ws_prefix and p.startswith(ws_prefix):
        p = p[len(ws_prefix):]
    elif p.startswith("/testbed/"):
        p = p[len("/testbed/"):]
    else:
        p = re.sub(r"^/workspace/[^/]+/", "", p)
    while p.startswith("./"):
        p = p[2:]
    return "" if is_workspace_root(p) else p


def is_repo_file_token(tok: str) -> bool:
    tok = tok.strip("'\"(),;:")
    if not tok or tok.startswith("-") or "://" in tok:
        return False
    if tok.startswith(("/dev/", "/tmp/", "/usr/", "/etc/", "/var/", "/bin/")):
        return False
    if is_workspace_root(tok) or any(ch in tok for ch in "*?{}"):
        return False
    base = tok.rsplit("/", 1)[-1]
    if base in KNOWN_BASENAMES:
        return True
    return bool(EXT_RE.match(tok)) and not tok.startswith(".")


def extract_bash_inspected_files(cmd: str, ws_prefix: str | None) -> list[str]:
    """Conservatively extract repo file paths referenced in bash read/grep/test commands."""
    files: list[str] = []
    cmd_no_cd = re.sub(r"\bcd\s+\S+\s*(?:&&|;)\s*", " ", cmd)
    cleaned = re.sub(r"python[23]?\s+-c\s+([\"']).*?\1", " ", cmd_no_cd, flags=re.S)
    git_pat = r"git\s+(?:show|diff|log)[^\n|;&]*?([A-Za-z0-9_./-]+?\.(?:" + "|".join(FILE_EXTS) + r"))"
    for m in re.finditer(git_pat, cleaned):
        p = m.group(1).split(":", 1)[-1]
        if is_repo_file_token(p):
            np = normalize_repo_path(p, ws_prefix)
            if np:
                files.append(np)
    for tok in re.findall(r"(?:^|\s)([A-Za-z0-9_./-]+)", cleaned):
        tok = tok.strip()
        if is_repo_file_token(tok):
            np = normalize_repo_path(tok, ws_prefix)
            if np:
                files.append(np)
    return files


def parse_patch_files(patch_text: str) -> tuple[list[str], list[str]]:
    """Return (modified_existing_files, newly_created_files) from a git unified diff."""
    modified: list[str] = []
    created: list[str] = []
    cur: str | None = None
    is_new = False
    for ln in (patch_text or "").splitlines():
        if ln.startswith("diff --git "):
            if cur:
                target = created if is_new else modified
                if cur not in target:
                    target.append(cur)
            m = re.search(r" b/(\S+)$", ln)
            cur = m.group(1) if m else ""
            is_new = False
        elif ln.startswith("new file mode "):
            is_new = True
    if cur:
        target = created if is_new else modified
        if cur not in target:
            target.append(cur)
    return modified, created


def _detect_workspace_prefix(messages: list[dict[str, Any]]) -> str | None:
    for m in messages:
        tc = _parse_json_maybe(m.get("tool_calls"))
        for c in (tc or []):
            args = _parse_json_maybe((c.get("function") or {}).get("arguments")) or {}
            p = args.get("path", "") if isinstance(args, dict) else ""
            if p.startswith("/workspace/") and len(p.split("/")) >= 4:
                return "/".join(p.split("/")[:3]) + "/"
            if p.startswith("/testbed/"):
                return "/testbed/"
    return None


def analyze_single_trajectory(row: dict[str, Any], ds_name: str, msg_field: str) -> dict[str, Any]:
    """Extract deterministic file-inspection, implicit-precondition, and collision stats."""
    msgs = _parse_json_maybe(row[msg_field])
    if not isinstance(msgs, list):
        raise ValueError(f"{ds_name}: expected message list")
    ws_prefix = _detect_workspace_prefix(msgs)

    created_files: set[str] = set()
    inspected_all: set[str] = set()
    inspected_before: set[str] = set()
    first_seen_edit: set[str] = set()
    sr_counts: collections.Counter[str] = collections.Counter()
    bash_file_runs: collections.Counter[str] = collections.Counter()

    tool_steps = 0
    tool_calls = 0
    parallel_steps = 0
    has_git_revert = False
    edited_with_implicit_pre = 0
    edited_fpre_in_target_path = 0
    edited_fpre_in_any_edit_arg = 0

    for idx, m in enumerate(msgs):
        tc = _parse_json_maybe(m.get("tool_calls"))
        if not tc:
            continue
        tool_steps += 1
        tool_calls += len(tc)
        if len(tc) > 1:
            parallel_steps += 1
        tool_out = ""
        if idx + 1 < len(msgs) and msgs[idx + 1].get("role") == "tool":
            tool_out = str(msgs[idx + 1].get("content") or "")

        for c in tc:
            fn = c.get("function") or {}
            tname = fn.get("name")
            args = _parse_json_maybe(fn.get("arguments"))
            if not isinstance(args, dict):
                args = {}

            if tname == "str_replace_editor":
                cmd = args.get("command")
                pth = str(args.get("path") or "")
                np = normalize_repo_path(pth, ws_prefix)
                if not np:
                    continue
                if cmd == "create":
                    created_files.add(np)
                elif cmd == "view":
                    is_dir_out = DIR_OUT_MARKER in tool_out
                    base = np.rsplit("/", 1)[-1]
                    if not is_dir_out and not pth.endswith("/") and ("." in base or base in KNOWN_BASENAMES):
                        if np not in created_files:
                            inspected_all.add(np)
                            inspected_before.add(np)
                elif cmd == "str_replace" and np not in created_files:
                    sr_counts[np] += 1
                    if np not in first_seen_edit:
                        first_seen_edit.add(np)
                        pre_files = {f for f in inspected_before if f != np}
                        if pre_files:
                            edited_with_implicit_pre += 1
                            if np in pre_files:
                                edited_fpre_in_target_path += 1
                            blob = json.dumps(args)
                            if any(
                                re.search(
                                    r"(?<![A-Za-z0-9_./-])" + re.escape(f) + r"(?![A-Za-z0-9_./-])",
                                    blob,
                                )
                                for f in pre_files
                            ):
                                edited_fpre_in_any_edit_arg += 1
            elif tname in ("execute_bash", "bash"):
                cmd_str = str(args.get("command") or "")
                if GIT_REVERT_RE.search(cmd_str):
                    has_git_revert = True
                for bf in extract_bash_inspected_files(cmd_str, ws_prefix):
                    if bf not in created_files:
                        inspected_all.add(bf)
                        inspected_before.add(bf)
                        bash_file_runs[bf] += 1

    # smith.jsonl's HF export `patch` column is misaligned with instance_id; only
    # evaluate ground-truth model_patch alignment on hero + rebench.
    patch_aligned = ds_name in ("hero", "rebench")
    mod_patch, new_patch = parse_patch_files(str(row.get("model_patch") or "")) if patch_aligned else ([], [])
    mod_set = set(mod_patch)
    all_patch_set = mod_set | set(new_patch)

    abandoned_edit_files = sum(1 for f in sr_counts if f not in all_patch_set) if patch_aligned else 0
    unused_inspected = len(inspected_all - mod_set) if patch_aligned else 0
    has_multi_edit = any(v > 1 for v in sr_counts.values())
    has_repeat_bash = any(v > 1 for v in bash_file_runs.values())
    has_any_collision = has_multi_edit or has_git_revert or (abandoned_edit_files > 0) or has_repeat_bash

    return {
        "repo": str(row.get("repo") or row.get("instance_id", "").split(".")[0]),
        "patch_aligned": patch_aligned,
        "tool_steps": tool_steps,
        "tool_calls": tool_calls,
        "parallel_steps": parallel_steps,
        "inspected_repo_files": len(inspected_all),
        "created_scratch_files": len(created_files),
        "str_replace_files": len(sr_counts),
        "str_replace_calls": sum(sr_counts.values()),
        "model_patch_modified_files": len(mod_patch),
        "model_patch_new_files": len(new_patch),
        "unused_inspected_repo_files": unused_inspected,
        "edited_with_implicit_pre": edited_with_implicit_pre,
        "edited_fpre_in_target_path": edited_fpre_in_target_path,
        "edited_fpre_in_any_edit_arg": edited_fpre_in_any_edit_arg,
        "multi_edit_files": sum(1 for v in sr_counts.values() if v > 1),
        "has_multi_edit": has_multi_edit,
        "has_git_revert": has_git_revert,
        "abandoned_edit_files": abandoned_edit_files,
        "has_abandoned_edit": abandoned_edit_files > 0,
        "has_repeat_bash": has_repeat_bash,
        "has_any_collision": has_any_collision,
    }


def _aggregate_traj_group(items: list[dict[str, Any]], include_patch_metrics: bool) -> dict[str, Any]:
    n = len(items)
    n_with_edits = sum(1 for x in items if x["str_replace_files"] > 0)
    tot_insp = sum(x["inspected_repo_files"] for x in items)
    tot_created = sum(x["created_scratch_files"] for x in items)
    tot_sr_files = sum(x["str_replace_files"] for x in items)
    tot_sr_calls = sum(x["str_replace_calls"] for x in items)
    tot_imp_pre_edits = sum(x["edited_with_implicit_pre"] for x in items)
    trajs_imp_pre = sum(1 for x in items if x["edited_with_implicit_pre"] > 0)
    multi_edit_files = sum(x["multi_edit_files"] for x in items)
    trajs_multi_edit = sum(1 for x in items if x["has_multi_edit"])
    trajs_git_revert = sum(1 for x in items if x["has_git_revert"])
    trajs_repeat_bash = sum(1 for x in items if x["has_repeat_bash"])
    trajs_any_collision = sum(1 for x in items if x["has_any_collision"])

    out: dict[str, Any] = {
        "trajectories": n,
        "trajectories_with_str_replace_edits": n_with_edits,
        "tool_steps": sum(x["tool_steps"] for x in items),
        "tool_calls": sum(x["tool_calls"] for x in items),
        "parallel_tool_steps": sum(x["parallel_steps"] for x in items),
        "total_unique_repo_files_inspected": tot_insp,
        "mean_repo_files_inspected": round(tot_insp / n, 2),
        "median_repo_files_inspected": round(float(statistics.median(x["inspected_repo_files"] for x in items)), 2),
        "total_created_scratch_files": tot_created,
        "mean_created_scratch_files": round(tot_created / n, 2),
        "total_unique_repo_files_edited": tot_sr_files,
        "mean_repo_files_edited": round(tot_sr_files / n, 2),
        "median_repo_files_edited": round(float(statistics.median(x["str_replace_files"] for x in items)), 2),
        "total_str_replace_calls": tot_sr_calls,
        "mean_str_replace_calls": round(tot_sr_calls / n, 2),
        "edits_per_edited_file": round(tot_sr_calls / max(1, tot_sr_files), 2),
        "inspected_to_edited_ratio": round(tot_insp / max(1, tot_sr_files), 2),
        "all_touched_to_edited_ratio": round((tot_insp + tot_created) / max(1, tot_sr_files), 2),
        "trajectories_with_implicit_pre_edit_inspection": trajs_imp_pre,
        "trajectories_with_implicit_pre_edit_inspection_pct": round(100.0 * trajs_imp_pre / n, 1),
        "edited_trajectories_with_implicit_pre_edit_pct": round(100.0 * trajs_imp_pre / max(1, n_with_edits), 1),
        "edited_files_with_implicit_pre_edit_inspection": tot_imp_pre_edits,
        "edited_files_with_implicit_pre_edit_pct": round(100.0 * tot_imp_pre_edits / max(1, tot_sr_files), 1),
        "edited_files_passing_f_pre_in_target_path": sum(x["edited_fpre_in_target_path"] for x in items),
        "edited_files_passing_f_pre_in_target_path_pct": round(
            100.0 * sum(x["edited_fpre_in_target_path"] for x in items) / max(1, tot_imp_pre_edits), 1
        ),
        "edited_files_mentioning_f_pre_in_any_edit_arg": sum(x["edited_fpre_in_any_edit_arg"] for x in items),
        "edited_files_mentioning_f_pre_in_any_edit_arg_pct": round(
            100.0 * sum(x["edited_fpre_in_any_edit_arg"] for x in items) / max(1, tot_imp_pre_edits), 1
        ),
        "trajectories_with_multi_edit_file": trajs_multi_edit,
        "trajectories_with_multi_edit_file_pct": round(100.0 * trajs_multi_edit / n, 1),
        "multi_edit_files": multi_edit_files,
        "multi_edit_files_pct": round(100.0 * multi_edit_files / max(1, tot_sr_files), 1),
        "trajectories_with_explicit_git_revert": trajs_git_revert,
        "trajectories_with_explicit_git_revert_pct": round(100.0 * trajs_git_revert / n, 1),
        "trajectories_with_repeat_bash_file_run": trajs_repeat_bash,
        "trajectories_with_repeat_bash_file_run_pct": round(100.0 * trajs_repeat_bash / n, 1),
        "trajectories_with_any_trial_collision": trajs_any_collision,
        "trajectories_with_any_trial_collision_pct": round(100.0 * trajs_any_collision / n, 1),
    }

    if include_patch_metrics:
        tot_mod = sum(x["model_patch_modified_files"] for x in items)
        tot_new = sum(x["model_patch_new_files"] for x in items)
        tot_unused = sum(x["unused_inspected_repo_files"] for x in items)
        trajs_abandoned = sum(1 for x in items if x["has_abandoned_edit"])
        per_traj_ratios = [
            x["inspected_repo_files"] / x["model_patch_modified_files"]
            for x in items
            if x["model_patch_modified_files"] > 0
        ]
        out["model_patch_aligned"] = {
            "trajectories_with_modified_existing_files": len(per_traj_ratios),
            "total_model_patch_modified_existing_files": tot_mod,
            "mean_model_patch_modified_existing_files": round(tot_mod / n, 2),
            "median_model_patch_modified_existing_files": round(
                float(statistics.median(x["model_patch_modified_files"] for x in items)), 2
            ),
            "total_model_patch_new_files": tot_new,
            "mean_model_patch_new_files": round(tot_new / n, 2),
            "dead_end_exploration_fanout_aggregate_ratio": round(tot_insp / max(1, tot_mod), 2),
            "dead_end_exploration_fanout_per_traj_mean": round(statistics.mean(per_traj_ratios), 2),
            "dead_end_exploration_fanout_per_traj_median": round(float(statistics.median(per_traj_ratios)), 2),
            "total_unused_inspected_repo_files": tot_unused,
            "unused_inspected_repo_files_pct": round(100.0 * tot_unused / max(1, tot_insp), 1),
            "mean_unused_inspected_repo_files_per_traj": round(tot_unused / n, 2),
            "trajectories_with_abandoned_str_replace_edit": trajs_abandoned,
            "trajectories_with_abandoned_str_replace_edit_pct": round(100.0 * trajs_abandoned / n, 1),
        }
    return out


def compute_wild_swe_audit(root: pathlib.Path) -> dict[str, Any]:
    datasets = [
        ("hero", root / "runs" / "bench-recon" / "hero.jsonl", "trajectory"),
        ("rebench", root / "runs" / "bench-recon" / "rebench.jsonl", "trajectory"),
        ("smith", root / "runs" / "bench-recon" / "smith.jsonl", "messages"),
    ]
    by_ds: dict[str, dict[str, Any]] = {}
    all_items: list[dict[str, Any]] = []
    aligned_items: list[dict[str, Any]] = []

    for ds_name, path, msg_field in datasets:
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ds_items = [analyze_single_trajectory(r, ds_name, msg_field) for r in rows]
        by_ds[ds_name] = _aggregate_traj_group(ds_items, include_patch_metrics=(ds_name != "smith"))
        all_items.extend(ds_items)
        if ds_name != "smith":
            aligned_items.extend(ds_items)

    return {
        "note": (
            "hero (40) and rebench (60) have aligned model_patch diffs; smith (30) has misaligned/empty HF "
            "patch column so ground-truth model_patch fan-out & abandoned-edit checks are scoped to hero+rebench (100), "
            "while inspection, implicit pre-edit, and str_replace/bash collision metrics cover all 130 trajectories."
        ),
        "all_130": _aggregate_traj_group(all_items, include_patch_metrics=False),
        "patch_aligned_100_hero_plus_rebench": _aggregate_traj_group(aligned_items, include_patch_metrics=True),
        "by_dataset": by_ds,
    }


def _is_doc_or_changelog(path: str) -> bool:
    p = path.lower()
    if p.startswith(("docs/", "doc/")):
        return True
    base = p.rsplit("/", 1)[-1]
    if base.startswith(("changes", "changelog", "whatsnew", "release")):
        return True
    return p.endswith((".rst", ".md", ".txt"))


def _parse_swectx_patch(patch_text: str, code_only: bool = True) -> dict[str, Any]:
    all_files: list[str] = []
    code_files: list[str] = []
    symbols: list[str] = []
    cur_file = ""
    cur_is_code = False
    in_hunk = False

    for ln in (patch_text or "").splitlines():
        if ln.startswith("diff --git "):
            in_hunk = False
            m = re.search(r" b/(\S+)$", ln)
            cur_file = m.group(1) if m else ""
            if cur_file and cur_file not in all_files:
                all_files.append(cur_file)
            cur_is_code = bool(cur_file) and not _is_doc_or_changelog(cur_file)
            if cur_is_code and cur_file not in code_files:
                code_files.append(cur_file)
        elif ln.startswith("@@"):
            in_hunk = True
            if not code_only or cur_is_code:
                m = re.search(r"@@ .*? @@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
                if m and m.group(1) not in symbols:
                    symbols.append(m.group(1))
        elif in_hunk and (not code_only or cur_is_code) and ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            for m in re.finditer(r"\b(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln[1:]):
                if m.group(1) not in symbols:
                    symbols.append(m.group(1))

    target_files = code_files if (code_only and code_files) else all_files
    return {"all_files": all_files, "code_files": target_files, "symbols": symbols}


def _load_swectx_raw(root: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    cache_path = root / "runs" / "compacted-hypergraph" / "swectx_lite_raw_cache.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    sw_dir = root / "runs" / "bench-recon" / "swectx"
    return {
        "experience": pq.read_table(sw_dir / "SWEContextBench_Lite_Experience.parquet").to_pylist(),
        "related": pq.read_table(sw_dir / "SWEContextBench_Related_Lite.parquet").to_pylist(),
        "links": pq.read_table(sw_dir / "SWEContextBench_Relationship.parquet").to_pylist(),
    }


def compute_swectx_audit(root: pathlib.Path) -> dict[str, Any]:
    """Recompute deterministic multi-PR cross-file dependency rates on SWE-ContextBench Lite."""
    raw = _load_swectx_raw(root)
    exp_by_id = {r["instance_id"]: r for r in raw["experience"]}
    rel_by_id = {r["instance_id"]: r for r in raw["related"]}

    seen_rel: set[str] = set()
    shared_pool: list[dict[str, Any]] = []
    pkg_pool: list[dict[str, Any]] = []
    all_valid_links: list[dict[str, Any]] = []

    sorted_links = sorted(
        raw["links"],
        key=lambda x: (str(x.get("related_instance_id", "")), str(x.get("experience_instance_id", ""))),
    )
    for lk in sorted_links:
        eid = lk["experience_instance_id"]
        rid = lk["related_instance_id"]
        if eid not in exp_by_id or rid not in rel_by_id or eid == rid:
            continue
        e_row = exp_by_id[eid]
        r_row = rel_by_id[rid]
        ep = _parse_swectx_patch(e_row.get("patch") or "", code_only=True)
        rp = _parse_swectx_patch(r_row.get("patch") or "", code_only=True)
        etp = _parse_swectx_patch(e_row.get("test_patch") or "", code_only=False)
        if not ep["code_files"] or not rp["code_files"] or not rp["symbols"]:
            continue

        shared = sorted(set(ep["code_files"]) & set(rp["code_files"]))
        ep_dirs = {f.rsplit("/", 1)[0] if "/" in f else "" for f in ep["code_files"]}
        rp_dirs = {f.rsplit("/", 1)[0] if "/" in f else "" for f in rp["code_files"]}
        rec = {
            "repo": str(r_row["repo"]),
            "related_instance_id": str(rid),
            "exp_code_files": len(ep["code_files"]),
            "exp_all_with_tests_files": len(set(ep["all_files"]) | set(etp["all_files"])),
            "rel_code_files": len(rp["code_files"]),
            "shared_code_files": len(shared),
            "same_package_dir": bool(ep_dirs & rp_dirs),
        }
        all_valid_links.append(rec)
        if rid in seen_rel:
            continue
        seen_rel.add(rid)
        if shared:
            shared_pool.append(rec)
        else:
            pkg_pool.append(rec)

    def _round_robin_by_repo(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in sorted(pool, key=lambda r: (r["repo"], r["related_instance_id"])):
            by_repo[item["repo"]].append(item)
        out: list[dict[str, Any]] = []
        repos = sorted(by_repo)
        idx = 0
        while len(out) < k and any(by_repo.values()):
            rp_name = repos[idx % len(repos)]
            if by_repo[rp_name]:
                out.append(by_repo[rp_name].pop(0))
            idx += 1
        return out

    chosen_shared = _round_robin_by_repo(shared_pool, 44)
    chosen_pkg = _round_robin_by_repo(pkg_pool, 60 - len(chosen_shared))
    selected_60 = sorted(chosen_shared + chosen_pkg, key=lambda r: (r["repo"], r["related_instance_id"]))
    unique_95 = shared_pool + pkg_pool

    raw_rel_ge2_code = sum(
        1 for r in raw["related"] if len(_parse_swectx_patch(r.get("patch") or "", code_only=True)["code_files"]) >= 2
    )
    raw_exp_ge2_code = sum(
        1 for r in raw["experience"] if len(_parse_swectx_patch(r.get("patch") or "", code_only=True)["code_files"]) >= 2
    )
    raw_exp_ge2_with_tests = sum(
        1
        for r in raw["experience"]
        if len(
            set(_parse_swectx_patch(r.get("patch") or "", code_only=True)["all_files"])
            | set(_parse_swectx_patch(r.get("test_patch") or "", code_only=False)["all_files"])
        )
        >= 2
    )

    zero_shared_60 = sum(1 for r in selected_60 if r["shared_code_files"] == 0)
    zero_shared_same_dir_60 = sum(1 for r in selected_60 if r["shared_code_files"] == 0 and r["same_package_dir"])
    zero_shared_diff_dir_60 = zero_shared_60 - zero_shared_same_dir_60
    rel_ge2_60 = sum(1 for r in selected_60 if r["rel_code_files"] >= 2)
    exp_ge2_code_60 = sum(1 for r in selected_60 if r["exp_code_files"] >= 2)
    exp_ge2_tests_60 = sum(1 for r in selected_60 if r["exp_all_with_tests_files"] >= 2)

    zero_shared_95 = sum(1 for r in unique_95 if r["shared_code_files"] == 0)
    zero_shared_links = sum(1 for r in all_valid_links if r["shared_code_files"] == 0)

    return {
        "raw_tables": {
            "experience_prs": len(raw["experience"]),
            "related_prs": len(raw["related"]),
            "relationship_links": len(raw["links"]),
            "experience_ge2_code_files": raw_exp_ge2_code,
            "experience_ge2_files_including_test_patch": raw_exp_ge2_with_tests,
            "related_ge2_code_files": raw_rel_ge2_code,
            "related_ge2_code_files_pct": round(100.0 * raw_rel_ge2_code / len(raw["related"]), 1),
        },
        "valid_pool": {
            "valid_links": len(all_valid_links),
            "valid_links_zero_shared_code_files": zero_shared_links,
            "valid_links_zero_shared_code_files_pct": round(100.0 * zero_shared_links / len(all_valid_links), 1),
            "unique_related_pairs": len(unique_95),
            "unique_related_zero_shared_code_files": zero_shared_95,
            "unique_related_zero_shared_code_files_pct": round(100.0 * zero_shared_95 / len(unique_95), 1),
        },
        "selected_60_pairs": {
            "pairs": len(selected_60),
            "repos": len({r["repo"] for r in selected_60}),
            "shared_code_file_pairs": len(selected_60) - zero_shared_60,
            "zero_shared_code_file_pairs": zero_shared_60,
            "zero_shared_code_file_pct": round(100.0 * zero_shared_60 / len(selected_60), 1),
            "zero_shared_same_package_dir_pairs": zero_shared_same_dir_60,
            "zero_shared_cross_package_dir_pairs": zero_shared_diff_dir_60,
            "related_pr_ge2_code_files_pairs": rel_ge2_60,
            "related_pr_ge2_code_files_pct": round(100.0 * rel_ge2_60 / len(selected_60), 1),
            "experience_pr_ge2_code_files_pairs": exp_ge2_code_60,
            "experience_pr_ge2_files_including_test_patch_pairs": exp_ge2_tests_60,
            "experience_pr_ge2_files_including_test_patch_pct": round(100.0 * exp_ge2_tests_60 / len(selected_60), 1),
        },
    }


def compute_session_geometry_audit(geom_path: pathlib.Path) -> dict[str, Any]:
    g = json.loads(geom_path.read_text(encoding="utf-8"))
    sessions = int(g["sessions"])
    tool_steps = int(g["tool_steps"])
    parallel_steps = int(g["parallel_steps"])
    tool_calls = int(g["tool_calls"])
    call_ids = int(g["call_ids"])
    paired_call_ids = int(g["paired_call_ids"])
    compactions = int(g["compactions"])
    sessions_with_parallel = int(g["sessions_with_parallel"])
    sessions_ge20 = int(g["sessions_ge20_tool_steps"])
    sessions_with_compaction = int(g["sessions_with_compaction"])
    sessions_ge20_with_both = int(g["sessions_ge20_with_both"])
    sessions_with_tree_fork = int(g["sessions_with_tree_fork"])

    non_parallel_steps = tool_steps - parallel_steps
    parallel_step_calls = tool_calls - non_parallel_steps
    mean_parallel_fanout = parallel_step_calls / parallel_steps
    co_emitted_siblings = mean_parallel_fanout - 1.0

    return {
        "source_counts": {
            "sessions": sessions,
            "tool_steps": tool_steps,
            "parallel_steps": parallel_steps,
            "tool_calls": tool_calls,
            "call_ids": call_ids,
            "paired_call_ids": paired_call_ids,
            "compactions": compactions,
            "branch_summaries": int(g["branch_summaries"]),
            "sessions_with_parallel": sessions_with_parallel,
            "sessions_ge20_tool_steps": sessions_ge20,
            "sessions_with_compaction": sessions_with_compaction,
            "sessions_ge20_with_both": sessions_ge20_with_both,
            "sessions_with_tree_fork": sessions_with_tree_fork,
        },
        "derived_ratios": {
            "non_parallel_tool_steps": non_parallel_steps,
            "parallel_step_tool_calls": parallel_step_calls,
            "mean_parallel_fanout_per_parallel_step": round(mean_parallel_fanout, 2),
            "mean_parallel_fanout_exact": round(mean_parallel_fanout, 6),
            "co_emitted_siblings_per_anchored_output": round(co_emitted_siblings, 2),
            "co_emitted_siblings_exact": round(co_emitted_siblings, 6),
            "mean_tool_calls_per_step": round(tool_calls / tool_steps, 4),
            "parallel_step_pct": round(100.0 * parallel_steps / tool_steps, 1),
            "pairing_pct": round(100.0 * paired_call_ids / call_ids, 1),
            "sessions_with_parallel_pct": round(100.0 * sessions_with_parallel / sessions, 1),
            "sessions_with_compaction_pct": round(100.0 * sessions_with_compaction / sessions, 1),
            "mean_compactions_per_compacted_session": round(compactions / sessions_with_compaction, 2),
            "mean_compactions_per_compacted_session_exact": round(compactions / sessions_with_compaction, 6),
            "sessions_with_tree_fork_pct": round(100.0 * sessions_with_tree_fork / sessions, 1),
            "sessions_ge20_with_both_pct": round(100.0 * sessions_ge20_with_both / sessions_ge20, 1),
        },
    }


def build_full_audit(root: pathlib.Path) -> dict[str, Any]:
    return {
        "schema_version": "smash.real_trace_hypergraph_audit.v1",
        "api_spend_usd": 0.0,
        "wild_swe_trajectories": compute_wild_swe_audit(root),
        "swe_contextbench_lite": compute_swectx_audit(root),
        "production_session_geometry": compute_session_geometry_audit(
            root / "paper" / "reproducibility" / "session_geometry_1469.json"
        ),
    }


def verify_offline(
    audit_path: pathlib.Path = DEFAULT_AUDIT_PATH,
    geom_path: pathlib.Path = DEFAULT_GEOM_PATH,
    recompute_root: pathlib.Path | None = None,
) -> Verifier:
    """Verify committed JSON sanitization, internal consistency, and optional raw recomputation."""
    v = Verifier()
    audit_raw = audit_path.read_text(encoding="utf-8")
    geom_raw = geom_path.read_text(encoding="utf-8")
    v.check("sanitization:real_trace_hypergraph_audit", check_sanitization(audit_raw) == [])
    v.check("sanitization:session_geometry_1469", check_sanitization(geom_raw) == [])

    doc = json.loads(audit_raw)
    geom = json.loads(geom_raw)

    v.check("schema_version", doc.get("schema_version") == "smash.real_trace_hypergraph_audit.v1")
    v.check("zero_api_spend", doc.get("api_spend_usd") == 0.0)

    # 1. Wild SWE trajectory invariants
    swe = doc["wild_swe_trajectories"]
    by_ds = swe["by_dataset"]
    all130 = swe["all_130"]
    aligned100 = swe["patch_aligned_100_hero_plus_rebench"]
    v.check(
        "wild_swe:dataset_counts",
        by_ds["hero"]["trajectories"] == 40
        and by_ds["rebench"]["trajectories"] == 60
        and by_ds["smith"]["trajectories"] == 30
        and all130["trajectories"] == 130,
    )
    v.check(
        "wild_swe:tool_step_sum",
        by_ds["hero"]["tool_steps"] + by_ds["rebench"]["tool_steps"] + by_ds["smith"]["tool_steps"]
        == all130["tool_steps"]
        == 7212,
    )
    v.check(
        "wild_swe:aligned_100_sum",
        by_ds["hero"]["trajectories"] + by_ds["rebench"]["trajectories"] == aligned100["trajectories"] == 100
        and by_ds["hero"]["total_unique_repo_files_inspected"] + by_ds["rebench"]["total_unique_repo_files_inspected"]
        == aligned100["total_unique_repo_files_inspected"],
    )
    v.check(
        "wild_swe:fanout_ratio_check",
        v.close(
            aligned100["model_patch_aligned"]["dead_end_exploration_fanout_aggregate_ratio"],
            round(
                aligned100["total_unique_repo_files_inspected"]
                / aligned100["model_patch_aligned"]["total_model_patch_modified_existing_files"],
                2,
            ),
            tol=1e-6,
        ),
    )
    v.check(
        "wild_swe:zero_target_path_dataflow_link",
        all130["edited_files_passing_f_pre_in_target_path"] == 0
        and all130["edited_files_passing_f_pre_in_target_path_pct"] == 0.0,
    )
    v.check(
        "wild_swe:implicit_pre_edit_pct",
        v.close(
            all130["trajectories_with_implicit_pre_edit_inspection_pct"],
            round(100.0 * all130["trajectories_with_implicit_pre_edit_inspection"] / all130["trajectories"], 1),
            tol=1e-6,
        )
        and v.close(
            all130["edited_files_with_implicit_pre_edit_pct"],
            round(
                100.0 * all130["edited_files_with_implicit_pre_edit_inspection"] / all130["total_unique_repo_files_edited"],
                1,
            ),
            tol=1e-6,
        ),
    )

    # 2. SWE-ContextBench Lite invariants
    sw = doc["swe_contextbench_lite"]
    s60 = sw["selected_60_pairs"]
    v.check(
        "swectx:60_pair_partition",
        s60["pairs"] == 60
        and s60["shared_code_file_pairs"] + s60["zero_shared_code_file_pairs"] == 60
        and s60["zero_shared_same_package_dir_pairs"] + s60["zero_shared_cross_package_dir_pairs"]
        == s60["zero_shared_code_file_pairs"],
    )
    v.check(
        "swectx:60_pair_cross_file_pct",
        v.close(s60["zero_shared_code_file_pct"], round(100.0 * s60["zero_shared_code_file_pairs"] / 60.0, 1), tol=1e-6)
        and v.close(
            s60["related_pr_ge2_code_files_pct"], round(100.0 * s60["related_pr_ge2_code_files_pairs"] / 60.0, 1), tol=1e-6
        ),
    )

    # 3. Production 1,469 session geometry invariants
    expected_pg = compute_session_geometry_audit(geom_path)
    actual_pg = doc["production_session_geometry"]
    v.check("session_geom:exact_match_with_source_json", actual_pg == expected_pg)
    dr = actual_pg["derived_ratios"]
    v.check(
        "session_geom:parallel_fanout_exact",
        dr["non_parallel_tool_steps"] == 296953 - 34144
        and dr["parallel_step_tool_calls"] == 380013 - (296953 - 34144) == 117204
        and v.close(dr["mean_parallel_fanout_per_parallel_step"], 3.43, tol=1e-6)
        and v.close(dr["co_emitted_siblings_per_anchored_output"], 2.43, tol=1e-6)
        and v.close(dr["mean_compactions_per_compacted_session"], 3.87, tol=1e-6),
    )
    v.check(
        "session_geom:headline_percentages",
        dr["parallel_step_pct"] == geom["parallel_step_pct"] == 11.5
        and dr["pairing_pct"] == geom["pairing_pct"] == 98.5
        and dr["sessions_with_parallel_pct"] == geom["sessions_with_parallel_pct"] == 84.8
        and dr["sessions_with_compaction_pct"] == geom["sessions_with_compaction_pct"] == 21.0
        and dr["sessions_ge20_with_both_pct"] == geom["sessions_ge20_with_compaction_and_parallel_pct"] == 24.1
        and dr["sessions_with_tree_fork_pct"] == geom["sessions_with_tree_fork_pct"] == 8.5,
    )

    if recompute_root is not None:
        recomputed = build_full_audit(recompute_root)
        v.check("raw_recompute:exact_match", recomputed == doc, detail="recomputed JSON differs from committed JSON")

    return v


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic $0 wild-trajectory hypergraph audit")
    parser.add_argument("--recompute", action="store_true", help="Recompute from runs/ and verify exact match")
    parser.add_argument("--write", action="store_true", help="Write recomputed audit JSON (developer use)")
    args = parser.parse_args(argv)

    if args.write:
        doc = build_full_audit(ROOT)
        txt = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        hits = check_sanitization(txt)
        if hits:
            raise RuntimeError(f"Refusing to write unsanitized JSON: {hits}")
        DEFAULT_AUDIT_PATH.write_text(txt, encoding="utf-8")
        print(f"Wrote {DEFAULT_AUDIT_PATH}")

    v = verify_offline(
        audit_path=DEFAULT_AUDIT_PATH,
        geom_path=DEFAULT_GEOM_PATH,
        recompute_root=ROOT if args.recompute else None,
    )
    print(f"Passed: {v.passed}, Failed: {len(v.failed)}")
    for msg in v.failed:
        print(msg, file=sys.stderr)
    return 0 if not v.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
