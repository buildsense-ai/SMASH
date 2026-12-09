#!/usr/bin/env python3
"""Guarded CL-Bench entrypoint.

Wraps the upstream `clbench` CLI so that EVERY litellm.completion call in the
process (and, through import, in spawned worker processes that import the
system modules) passes through smash_cl_guard:

  - allowlist enforcement BEFORE every API call ({catsco/deepseek-flash, zai/glm-5.4})
  - cross-process MAX_INFLIGHT<=4 via file-lock slots (FIFO admission)
  - preflight refusal of launches with > MAX_INFLIGHT x k concurrent workers
  - jittered exponential backoff on 429/503/5xx
  - every call logged to runs/cl-bench/ledger.jsonl
  - hard fleet-wide spend cap SMASH_CL_SPEND_CAP_TOTAL_USD (required for live launches; R5a)
  - fail-loud worker shim and a post-run ledger-coverage assertion (R5a)

Usage: python3 clbench_run.py <any clbench args>
  e.g. python3 clbench_run.py run exploitable_poker --system smash_cl --schedule quick_test

NOTE on worker processes: baseline/rollout workers are spawned with
multiprocessing 'spawn', which re-imports modules in the child. The smash_cl
system module imports the guard on load. For the *icl* baseline, the guard is
installed in the parent; children inherit the patch via sys.path site import:
we additionally drop a `sitecustomize` into the worker through PYTHONPATH — see
make_site_dir(). The shim is rewritten on every launch and hard-exits a worker
(code 97) whose guard import fails, since site.py swallows sitecustomize errors.
"""

import os
import sys
import time
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
UPSTREAM_DIR = Path("/Users/pi-dal/Developer/SMASH/runs/cl-bench/upstream")
RUNS_ROOT = Path("/Users/pi-dal/Developer/SMASH/runs/cl-bench")

sys.path.insert(0, str(EXPERIMENT_DIR))
sys.path.insert(0, str(UPSTREAM_DIR))
os.chdir(UPSTREAM_DIR)

import smash_cl_guard as guard  # noqa: E402
import clbench_leakfree  # noqa: E402
import smash_cl_patch  # noqa: E402

guard.install()
# R8c: per-instance git-history strip of the agent container (SMASH_CL_LEAK_STRIP=0 disables)
# and the Belief Layer B / pull-tool / F1-F3 patch of smash_cl (SMASH_CL_BELIEF=0 disables).
LEAK_STRIP_ON = clbench_leakfree.install_import_hook()
BELIEF_ON = smash_cl_patch.install_import_hook()


def make_site_dir() -> Path:
    """(Re)write the fail-loud sitecustomize shim so spawned workers also install the guard (R5a)."""
    site_dir = RUNS_ROOT / "sitecustomize_dir"
    guard.write_sitecustomize(site_dir, EXPERIMENT_DIR)
    return site_dir


def preflight_spend_cap(argv: list[str]) -> None:
    """Live launches need SMASH_CL_SPEND_CAP_TOTAL_USD (fleet-wide ledger total); refuse if already reached."""
    if "--dry-run" in argv or "run" not in argv:
        return
    cap = guard.spend_cap_usd()
    if cap is None:
        if os.environ.get("SMASH_CL_ALLOW_UNCAPPED") == "1":
            print("[smash-cl] WARNING: no spend cap (SMASH_CL_ALLOW_UNCAPPED=1)")
            return
        raise guard.SpendCapError("set SMASH_CL_SPEND_CAP_TOTAL_USD (ledger total + budget) or SMASH_CL_ALLOW_UNCAPPED=1")
    guard.check_spend_cap("preflight")
    print(f"[smash-cl] spend cap ok: ledger ${guard.ledger_total_usd():.4f} < cap ${cap:.4f}")


def preflight_capacity(argv: list[str]) -> None:
    """Refuse launches that oversubscribe the shared slot pool (R4 fix; R3 roadmap L7).

    Concurrent arms launched from separate shells are declared via SMASH_CL_CONCURRENT_ARMS
    (default 1). SMASH_CL_ALLOW_OVERSUBSCRIBE=1 bypasses the check explicitly.
    """
    plan = guard.parse_launch_concurrency(argv)
    if plan is None or os.environ.get("SMASH_CL_ALLOW_OVERSUBSCRIBE") == "1":
        return
    arms = int(os.environ.get("SMASH_CL_CONCURRENT_ARMS", "1"))
    total = guard.check_fleet_capacity(plan[0], plan[1], arms)
    print(f"[smash-cl] fleet preflight ok: {total} concurrent worker(s) on {guard.MAX_INFLIGHT} slot(s)"
          f"{' (pool ' + guard.SLOT_POOL + ')' if guard.SLOT_POOL else ''}")


def check_coverage(offset: int, t0: float) -> None:
    """Every completed episode since launch must be matched by >= 1 call_ok ledger record (R5a)."""
    episodes = guard.completed_episodes_since(UPSTREAM_DIR / "results", t0)
    calls = guard.call_ok_since(offset)
    guard.assert_ledger_coverage(episodes, calls)
    print(f"[smash-cl] ledger coverage ok: {calls} call_ok for {episodes} completed episode(s); "
          f"ledger total ${guard.ledger_total_usd():.4f}")


def main() -> None:
    preflight_capacity(sys.argv[1:])
    preflight_spend_cap(sys.argv[1:])
    print(f"[smash-cl] leak-strip={'on' if LEAK_STRIP_ON else 'OFF'} belief-layer={'on' if BELIEF_ON else 'OFF'} "
          f"mode={os.environ.get('SMASH_CL_MODE') or 'default'}")
    site_dir = make_site_dir()
    os.environ["PYTHONPATH"] = (
        f"{site_dir}:{EXPERIMENT_DIR}:{UPSTREAM_DIR}:" + os.environ.get("PYTHONPATH", "")
    )
    from dotenv import load_dotenv

    load_dotenv(UPSTREAM_DIR / ".env")
    guard.install()  # re-assert env vars after dotenv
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
