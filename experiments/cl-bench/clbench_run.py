#!/usr/bin/env python3
"""Guarded CL-Bench entrypoint for Session-Hypergraph SMASH-CL experiments.

Runs against the isolated upstream copy under runs/cl-bench-hypergraph/upstream/
with:
  - hard model allowlist & Magpie gateway routing (smash_cl_guard)
  - cross-process MAX_INFLIGHT cap via FIFO advisory file locks
  - fail-closed per-instance git-history strip on codebase_adaptation (clbench_leakfree)
  - fail-loud worker sitecustomize shim + post-run ledger coverage check
"""

import os
import sys
import time
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
RUNS_ROOT = Path(
    os.environ.get(
        "SMASH_CL_RUNS_ROOT",
        str(REPO_ROOT / "runs/cl-bench-hypergraph"),
    )
)
UPSTREAM_DIR = RUNS_ROOT / "upstream"

sys.path.insert(0, str(EXPERIMENT_DIR))
sys.path.insert(0, str(UPSTREAM_DIR))
os.chdir(UPSTREAM_DIR)

import smash_cl_guard as guard  # noqa: E402
import clbench_leakfree  # noqa: E402

guard.install()
LEAK_STRIP_ON = clbench_leakfree.install_import_hook()


def make_site_dir() -> Path:
    site_dir = RUNS_ROOT / "sitecustomize_dir"
    guard.write_sitecustomize(site_dir, EXPERIMENT_DIR)
    return site_dir


def preflight_spend_cap(argv: list[str]) -> None:
    if "--dry-run" in argv or "--help" in argv or "-h" in argv or ("run" not in argv and "run-all" not in argv):
        return
    cap = guard.spend_cap_usd()
    if cap is None:
        if os.environ.get("SMASH_CL_ALLOW_UNCAPPED") == "1":
            print("[smash-cl] WARNING: no spend cap (SMASH_CL_ALLOW_UNCAPPED=1)")
            return
        raise guard.SpendCapError(
            "set SMASH_CL_SPEND_CAP_TOTAL_USD or SMASH_CL_ALLOW_UNCAPPED=1"
        )
    guard.check_spend_cap("preflight")
    print(f"[smash-cl] spend cap ok: ledger ${guard.ledger_total_usd():.4f} < cap ${cap:.4f}")


def preflight_capacity(argv: list[str]) -> None:
    plan = guard.parse_launch_concurrency(argv)
    if plan is None or os.environ.get("SMASH_CL_ALLOW_OVERSUBSCRIBE") == "1":
        return
    arms = int(os.environ.get("SMASH_CL_CONCURRENT_ARMS", "1"))
    total = guard.check_fleet_capacity(plan[0], plan[1], arms)
    print(
        f"[smash-cl] fleet preflight ok: {total} concurrent worker(s) on "
        f"{guard.MAX_INFLIGHT} slot(s)"
    )


def check_coverage(offset: int, t0: float) -> None:
    episodes = guard.completed_episodes_since(UPSTREAM_DIR / "results", t0)
    calls = guard.call_ok_since(offset)
    guard.assert_ledger_coverage(episodes, calls)
    print(
        f"[smash-cl] ledger coverage ok: {calls} call_ok for {episodes} completed episode(s); "
        f"ledger total ${guard.ledger_total_usd():.4f}"
    )


def main() -> None:
    preflight_capacity(sys.argv[1:])
    preflight_spend_cap(sys.argv[1:])
    print(
        f"[smash-cl] runs_root={RUNS_ROOT} leak-strip={'on' if LEAK_STRIP_ON else 'OFF'} "
        f"max_inflight={guard.MAX_INFLIGHT}"
    )
    site_dir = make_site_dir()
    os.environ["PYTHONPATH"] = (
        f"{site_dir}:{EXPERIMENT_DIR}:{UPSTREAM_DIR}:" + os.environ.get("PYTHONPATH", "")
    )
    from dotenv import load_dotenv

    env_path = UPSTREAM_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    guard.install()
    from src.cli import main as cli_main

    offset, t0 = guard.ledger_offset(), time.time()
    exit_code = None
    try:
        cli_main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(1)
    except SystemExit as exc:
        exit_code = exc.code
    check_coverage(offset, t0)
    if exit_code not in (None, 0):
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
