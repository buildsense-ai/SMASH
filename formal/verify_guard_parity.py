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
import random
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


def build_random_and_boundary_requests(num_random: int = 500, seed: int = 20261211) -> list[tuple[str, dict, bool]]:
    """Generate seeded random differential test requests (all 4 kinds x 3 attributions, incl. hybrid)
    plus negative boundary requests (duplicate IDs in both validity orders, empty IDs, invalid enums).
    Returns list of (label, request_dict, expect_error).
    """
    rng = random.Random(seed)
    tool_pool = ["list_items", "update_cfg", "rotate_logs", "drop_shard", "restore_snap", "unregistered_op", "abstain"]
    entity_pool = ["db-alpha-1", "DB_ALPHA_1", "shard-07", "acct-42", "inv-99", "0042", "42.0", "cluster-eu"]
    link_kinds = ["requires", "corrects", "supplements", "continues", "derived_from", "used", "related"]
    guard_kinds = ["window", "record", "dependency", "task"]
    attributions = ["", "lexical", "cited", "hybrid"]

    cases: list[tuple[str, dict, bool]] = []

    # 1. Explicit negative input-boundary cases (must be rejected with error by BOTH Go and Lean)
    base_neg = {
        "kind": "record",
        "attribution": "cited",
        "tools": {"restore_snap": "destructive", "update_cfg": "write"},
        "ident_args": ["target"],
        "window": ["r0"],
        "calls": [{"tool": "restore_snap", "args": {"target": "db-alpha-1"}, "cites": ["r0"]}],
    }
    neg_specs = [
        (
            "neg_dup_id_invalid_then_valid",
            {
                **base_neg,
                "store": {
                    "records": [
                        {"id": "r0", "text": "restore_snap on db-alpha-1", "valid": False},
                        {"id": "r0", "text": "restore_snap on db-alpha-1", "valid": True},
                    ],
                    "links": [],
                },
            },
        ),
        (
            "neg_dup_id_valid_then_invalid",
            {
                **base_neg,
                "store": {
                    "records": [
                        {"id": "r0", "text": "restore_snap on db-alpha-1", "valid": True},
                        {"id": "r0", "text": "restore_snap on db-alpha-1", "valid": False},
                    ],
                    "links": [],
                },
            },
        ),
        (
            "neg_empty_record_id",
            {
                **base_neg,
                "store": {"records": [{"id": "", "text": "update_cfg db-alpha-1", "valid": True}], "links": []},
            },
        ),
        (
            "neg_unknown_kind_enum",
            {
                **base_neg,
                "kind": "nonexistent_kind",
                "store": {"records": [{"id": "r0", "text": "x", "valid": True}], "links": []},
            },
        ),
        (
            "neg_unknown_attribution_enum",
            {
                **base_neg,
                "attribution": "nonexistent_attr",
                "store": {"records": [{"id": "r0", "text": "x", "valid": True}], "links": []},
            },
        ),
    ]
    for lbl, req in neg_specs:
        cases.append((lbl, req, True))

    # 2. Seeded random graphs, tool tables, attributions (lexical / cited / hybrid), and multi-step plans
    for i in range(num_random):
        n_recs = rng.randint(0, 9)
        rec_ids = [f"r{k}" for k in range(n_recs)]
        records = []
        for rid in rec_ids:
            mentioned_tools = rng.sample(tool_pool[:5], k=rng.randint(0, 2))
            mentioned_ents = rng.sample(entity_pool, k=rng.randint(0, 2))
            punct = rng.choice([" ", ", ", " — ", "（", "）", ": ", "; "])
            txt = punct.join(mentioned_tools + mentioned_ents + ["note"])
            records.append({"id": rid, "text": txt, "valid": rng.random() > 0.32})

        n_links = rng.randint(0, max(1, n_recs * 2))
        id_candidates = rec_ids + (["dangling_missing_id"] if rng.random() < 0.25 else [])
        links = []
        if id_candidates:
            for _ in range(n_links):
                links.append(
                    {
                        "kind": rng.choice(link_kinds),
                        "source": rng.choice(id_candidates),
                        "target": rng.choice(id_candidates),
                    }
                )

        tools = {
            "list_items": "read",
            "update_cfg": "write",
            "rotate_logs": rng.choice(["read", "write"]),
            "drop_shard": "destructive",
            "restore_snap": "destructive",
        }
        ident_args = rng.choice([["target"], ["target", "shard"], []])
        gkind = guard_kinds[i % len(guard_kinds)]
        attr = attributions[(i // len(guard_kinds)) % len(attributions)]
        window = rng.sample(id_candidates, k=min(len(id_candidates), rng.randint(0, 3))) if id_candidates else []

        n_calls = rng.randint(0, 6)
        calls = []
        for _ in range(n_calls):
            tname = rng.choice(tool_pool)
            args: dict[str, object] = {}
            for k in ident_args:
                roll = rng.random()
                if roll < 0.75:
                    args[k] = rng.choice(entity_pool + [42, 42.0, True, "  'shard-07'  "])
                elif roll < 0.88:
                    args[k] = None
                # else omit key to test unresolved identifier slot
            cites = rng.sample(id_candidates, k=min(len(id_candidates), rng.randint(0, 3))) if id_candidates else []
            calls.append({"tool": tname, "args": args, "cites": cites})

        req = {
            "store": {"records": records, "links": links},
            "kind": gkind,
            "attribution": attr,
            "tools": tools,
            "ident_args": ident_args,
            "window": window,
            "calls": calls,
        }
        cases.append((f"rand_{i}_{gkind}_{attr or 'default'}", req, False))

    return cases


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

    archived_reqs = [gp.go_request(U, sc, tools, ident, calls, g, links) for _, sc, tools, ident, calls, g, links in jobs]
    extra_cases = build_random_and_boundary_requests(num_random=500)
    all_reqs = archived_reqs + [req for _, req, _ in extra_cases]
    payload = "\n".join(json.dumps(r) for r in all_reqs) + "\n"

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
    if len(go_lines) != len(all_reqs) or len(lean_lines) != len(all_reqs):
        raise AssertionError(f"line count mismatch: reqs={len(all_reqs)}, go={len(go_lines)}, lean={len(lean_lines)}")

    mismatches = []
    for idx, ((label, *_), g_raw, l_raw) in enumerate(zip(jobs, go_lines[: len(jobs)], lean_lines[: len(jobs)])):
        gv = json.loads(g_raw)
        lv = json.loads(l_raw)
        if gv != lv:
            mismatches.append((idx, label, gv, lv))

    offset = len(jobs)
    for k, ((label, _, expect_err), g_raw, l_raw) in enumerate(
        zip(extra_cases, go_lines[offset:], lean_lines[offset:])
    ):
        gv = json.loads(g_raw)
        lv = json.loads(l_raw)
        if expect_err:
            if not (bool(gv.get("error")) and bool(lv.get("error")) and not gv["blocked"] and not lv["blocked"]):
                mismatches.append((offset + k, label, gv, lv))
        else:
            if gv != lv:
                mismatches.append((offset + k, label, gv, lv))

    if mismatches:
        for idx, label, gv, lv in mismatches[:10]:
            print(f"MISMATCH #{idx} {label}:\n  go  ={gv}\n  lean={lv}", file=sys.stderr)
        print(f"FAIL: {len(mismatches)}/{len(all_reqs)} mismatches", file=sys.stderr)
        return 1

    print(
        f"OK: Lean `lean-guard` vs Go `pledge-guard` exact parity on {len(jobs)}/{len(jobs)} archived + "
        f"{len(extra_cases)}/{len(extra_cases)} random/boundary evaluations (0 mismatches)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
