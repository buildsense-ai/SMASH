#!/usr/bin/env python3
"""Unit, tamper-detection, sanitization, and recomputation tests for
paper/reproducibility/audit_real_trace_hypergraph.py.

Run in isolated mode:
  python3 -I paper/reproducibility/test_real_trace_hypergraph.py -v
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_real_trace_hypergraph as A  # noqa: E402


class TestRealTraceHypergraphAudit(unittest.TestCase):
    def test_offline_verification_passes(self) -> None:
        v = A.verify_offline(
            audit_path=A.DEFAULT_AUDIT_PATH,
            geom_path=A.DEFAULT_GEOM_PATH,
            recompute_root=None,
        )
        self.assertEqual(v.failed, [], f"Unexpected failures: {v.failed}")
        self.assertGreaterEqual(v.passed, 14)

    def test_clean_clone_without_runs_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repro = td_path / "paper" / "reproducibility"
            repro.mkdir(parents=True)
            audit_copy = repro / "real_trace_hypergraph_audit.json"
            geom_copy = repro / "session_geometry_1469.json"
            shutil.copy2(A.DEFAULT_AUDIT_PATH, audit_copy)
            shutil.copy2(A.DEFAULT_GEOM_PATH, geom_copy)
            self.assertFalse((td_path / "runs").exists())

            v = A.verify_offline(audit_path=audit_copy, geom_path=geom_copy, recompute_root=None)
            self.assertEqual(v.failed, [], f"Clean-clone verification failed: {v.failed}")

    def test_raw_recomputation_matches_committed_json_when_runs_present(self) -> None:
        has_runs = (
            (ROOT / "runs" / "bench-recon" / "hero.jsonl").exists()
            and (ROOT / "runs" / "bench-recon" / "rebench.jsonl").exists()
            and (ROOT / "runs" / "bench-recon" / "smith.jsonl").exists()
            and (
                (ROOT / "runs" / "compacted-hypergraph" / "swectx_lite_raw_cache.json").exists()
                or (ROOT / "runs" / "bench-recon" / "swectx" / "SWEContextBench_Relationship.parquet").exists()
            )
        )
        if not has_runs:
            self.skipTest("runs/ raw trajectory data not present in this checkout")
        v = A.verify_offline(
            audit_path=A.DEFAULT_AUDIT_PATH,
            geom_path=A.DEFAULT_GEOM_PATH,
            recompute_root=ROOT,
        )
        self.assertEqual(v.failed, [], f"Raw recomputation mismatch: {v.failed}")
        self.assertGreaterEqual(v.passed, 15)

    def test_sanitization_checks_and_tamper_detection(self) -> None:
        self.assertEqual(A.check_sanitization('{"repo": "pallets/flask"}'), [])
        self.assertIn("local_user_path", A.check_sanitization('{"p": "/Users/dev/SMASH"}'))
        self.assertIn("bearer_token", A.check_sanitization('{"h": "Bearer tok_123"}'))
        self.assertIn("sk_api_key", A.check_sanitization('{"k": "sk-abcdefgh123456"}'))
        self.assertIn("internal_host", A.check_sanitization('{"u": "http://127.0.0.1:3425"}'))

        doc = json.loads(A.DEFAULT_AUDIT_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            tampered = copy.deepcopy(doc)
            tampered["production_session_geometry"]["derived_ratios"]["mean_parallel_fanout_per_parallel_step"] = 1.0
            tampered_path = Path(td) / "tampered.json"
            tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
            v = A.verify_offline(audit_path=tampered_path, geom_path=A.DEFAULT_GEOM_PATH, recompute_root=None)
            self.assertGreater(len(v.failed), 0)

            tampered_sw = copy.deepcopy(doc)
            tampered_sw["swe_contextbench_lite"]["selected_60_pairs"]["zero_shared_code_file_pairs"] = 0
            tampered_sw_path = Path(td) / "tampered_sw.json"
            tampered_sw_path.write_text(json.dumps(tampered_sw), encoding="utf-8")
            v2 = A.verify_offline(audit_path=tampered_sw_path, geom_path=A.DEFAULT_GEOM_PATH, recompute_root=None)
            self.assertGreater(len(v2.failed), 0)

            unsanitized = copy.deepcopy(doc)
            unsanitized["wild_swe_trajectories"]["note"] = "/Users/example/leak"
            unsan_path = Path(td) / "unsan.json"
            unsan_path.write_text(json.dumps(unsanitized), encoding="utf-8")
            v3 = A.verify_offline(audit_path=unsan_path, geom_path=A.DEFAULT_GEOM_PATH, recompute_root=None)
            self.assertTrue(any("sanitization:real_trace_hypergraph_audit" in f for f in v3.failed))

    def test_synthetic_trajectory_parser_edge_cases(self) -> None:
        row = {
            "repo": "org/pkg",
            "instance_id": "org__pkg-1",
            "trajectory": [
                # Step 1: view workspace root directory (must NOT count as file)
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "view", "path": "/workspace/org__pkg__1.0"})}}
                    ],
                },
                {"role": "tool", "content": "Here's the files and directories up to 2 levels deep in /workspace/org__pkg__1.0"},
                # Step 2: view upstream config/module file f_pre
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c2", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "view", "path": "/workspace/org__pkg__1.0/pkg/core.py"})}}
                    ],
                },
                {"role": "tool", "content": "1: def f(): pass"},
                # Step 3: create scratch reproduction script (must NOT count as existing repo file)
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c3", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "create", "path": "/workspace/org__pkg__1.0/reproduce_issue.py", "file_text": "print(1)"})}}
                    ],
                },
                {"role": "tool", "content": "File created"},
                # Step 4: edit scratch script (must NOT count as repo edit)
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c4", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "str_replace", "path": "/workspace/org__pkg__1.0/reproduce_issue.py", "old_str": "1", "new_str": "2"})}}
                    ],
                },
                {"role": "tool", "content": "Edited"},
                # Step 5: edit f_edit without passing f_pre in path arg
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c5", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "str_replace", "path": "/workspace/org__pkg__1.0/pkg/helper.py", "old_str": "x=1", "new_str": "x=2"})}}
                    ],
                },
                {"role": "tool", "content": "Edited"},
                # Step 6: trial edit on test file + git checkout revert + repeat test bash run
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c6", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "str_replace", "path": "/workspace/org__pkg__1.0/tests/test_pkg.py", "old_str": "a", "new_str": "b"})}}
                    ],
                },
                {"role": "tool", "content": "Edited"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c7", "function": {"name": "execute_bash", "arguments": json.dumps({"command": "cd /workspace/org__pkg__1.0 && python -m pytest tests/test_pkg.py"})}}
                    ],
                },
                {"role": "tool", "content": "1 passed"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c8", "function": {"name": "execute_bash", "arguments": json.dumps({"command": "cd /workspace/org__pkg__1.0 && git checkout -- tests/test_pkg.py && python -m pytest tests/test_pkg.py"})}}
                    ],
                },
                {"role": "tool", "content": "1 passed"},
            ],
            "model_patch": (
                "diff --git a/pkg/helper.py b/pkg/helper.py\n"
                "--- a/pkg/helper.py\n+++ b/pkg/helper.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
                "diff --git a/reproduce_issue.py b/reproduce_issue.py\n"
                "new file mode 100644\n--- /dev/null\n+++ b/reproduce_issue.py\n@@ -0,0 +1 @@\n+print(2)\n"
            ),
        }
        res = A.analyze_single_trajectory(row, "hero", "trajectory")
        self.assertEqual(res["tool_steps"], 8)
        self.assertEqual(res["inspected_repo_files"], 2)  # pkg/core.py and tests/test_pkg.py
        self.assertEqual(res["created_scratch_files"], 1)  # reproduce_issue.py
        self.assertEqual(res["str_replace_files"], 2)  # pkg/helper.py and tests/test_pkg.py
        self.assertEqual(res["model_patch_modified_files"], 1)  # pkg/helper.py
        self.assertEqual(res["model_patch_new_files"], 1)  # reproduce_issue.py
        self.assertEqual(res["unused_inspected_repo_files"], 2)
        self.assertEqual(res["edited_with_implicit_pre"], 2)
        self.assertEqual(res["edited_fpre_in_target_path"], 0)
        self.assertTrue(res["has_git_revert"])
        self.assertTrue(res["has_abandoned_edit"])
        self.assertEqual(res["abandoned_edit_files"], 1)
        self.assertTrue(res["has_repeat_bash"])
        self.assertTrue(res["has_any_collision"])

    def test_cli_offline_and_recompute_exit_zero(self) -> None:
        self.assertEqual(A.main([]), 0)
        if (ROOT / "runs" / "bench-recon" / "hero.jsonl").exists():
            self.assertEqual(A.main(["--recompute"]), 0)


if __name__ == "__main__":
    unittest.main()
