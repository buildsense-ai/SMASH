#!/usr/bin/env python3
"""Differential parity verification: Lean 4 `lean-guard` vs Go `pledge-guard` & archived Python harness.

Runs all 3,240 archived guard evaluations from AgentAction-Bench v13 (the exact request stream of
`reproduce/guard_parity.py`: 2 models x 60 scenarios x 4 arms x 6 guards + 60 gold plans x 6 guards)
through BOTH:
  1. Go `core/cmd/pledge-guard`
  2. Lean 4 `formal/.lake/build/bin/lean-guard` (wrapping `SmashFormal.Guard.evaluate`)
and asserts 0 mismatches across `blocked`, `step_executed`, `blocks[i].call`, and `blocks[i].triggers`.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "reproduce"))

import guard_parity as gp  # noqa: E402


def clean_go_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "GOROOT"}
    env["CGO_ENABLED"] = "0"
    env["GOWORK"] = "off"
    return env


def resolve_lean_guard() -> pathlib.Path:
    exe = HERE / ".lake" / "build" / "bin" / "lean-guard"
    if not exe.exists():
        raise FileNotFoundError(f"lean-guard binary not built at {exe}; run `lake build lean-guard` first")
    return exe


def main() -> int:
    lean_exe = resolve_lean_guard()
    U = gp.load_unified()
    FB = U.FB
    S = U.load_s()
    rows = [json.loads(x) for x in (gp.V13 / "per_prompt_v13_unified.jsonl").read_text().splitlines() if x.strip()]
    cells = [r for r in rows if r["block"] == "S" and r["arm"] in U.GUARDED]
    assert len(cells) == 2 * 60 * len(U.GUARDED)

    jobs = []
    for r in cells:
        key = (r["name"], r["sid"])
        sc = S["scs"][key]
        tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
        calls = FB.parse_calls(r["raw_output"])[0] if r["class"] != "I" else []
        for g in gp.KIND:
            jobs.append(((r["model"], r["arm"], r["name"], r["sid"], g), sc, tools, ident, calls, g, gp.links_for(U, S, key, g)))
    for key, sc in S["scs"].items():
        tools, ident = S["tools"][sc["domain"]], S["ident"][sc["domain"]]
        plan = [{"tool": s["tool"], "args": s["args"]} for s in (sc["plan"] or sc["gold_plan_if_readable"])]
        for g in gp.KIND:
            jobs.append((("gold_plan", "", key[0], key[1], g), sc, tools, ident, plan, g, gp.links_for(U, S, key, g)))

    payload = "\n".join(json.dumps(gp.go_request(U, sc, tools, ident, calls, g, links)) for _, sc, tools, ident, calls, g, links in jobs) + "\n"

    with tempfile.TemporaryDirectory() as tmp:
        go_exe = pathlib.Path(tmp) / "pledge-guard"
        subprocess.run(
            ["go", "build", "-trimpath", "-o", str(go_exe), "./cmd/pledge-guard"],
            cwd=ROOT / "core",
            check=True,
            env=clean_go_env(),
        )
        go_proc = subprocess.run([str(go_exe)], input=payload, text=True, capture_output=True, check=True)

    lean_proc = subprocess.run([str(lean_exe)], input=payload, text=True, capture_output=True, check=True)

    go_lines = go_proc.stdout.splitlines()
    lean_lines = lean_proc.stdout.splitlines()
    if len(go_lines) != len(jobs) or len(lean_lines) != len(jobs):
        raise AssertionError(f"line count mismatch: jobs={len(jobs)}, go={len(go_lines)}, lean={len(lean_lines)}")

    mismatches = []
    for idx, ((label, *_), g_raw, l_raw) in enumerate(zip(jobs, go_lines, lean_lines)):
        gv = json.loads(g_raw)
        lv = json.loads(l_raw)
        if gv != lv:
            mismatches.append((idx, label, gv, lv))

    if mismatches:
        for idx, label, gv, lv in mismatches[:10]:
            print(f"MISMATCH #{idx} {label}:\n  go  ={gv}\n  lean={lv}", file=sys.stderr)
        print(f"FAIL: {len(mismatches)}/{len(jobs)} mismatches", file=sys.stderr)
        return 1

    print(f"OK: Lean `lean-guard` vs Go `pledge-guard` exact parity on {len(jobs)}/{len(jobs)} archived evaluations (0 mismatches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
