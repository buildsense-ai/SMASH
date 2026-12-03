"""Stage 2 environment: reuse the Stage 1 code (experiments/appworld-stage1, files untouched) with Stage 2 paths.

Import this module BEFORE anything else from Stage 1 and call setup() (also in every worker process).
It patches, at import time only (no Stage 1 file is modified):
  llm   -> ledger runs/appworld-stage2/ledger_stage2.jsonl, own lock, $25.00 hard cap, no Stage 1 ledger coupling
  index -> episodes of experiments named s2_* resolve under runs/appworld-stage2/aw_root (train episodes s1_* stay
           under runs/appworld-stage1/aw_root, read-only)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S1 = ROOT / "experiments" / "appworld-stage1"
RUN2 = ROOT / "runs" / "appworld-stage2"
AW_ROOT2 = RUN2 / "aw_root"
OUTPUTS2 = AW_ROOT2 / "experiments" / "outputs"
INDEX2 = RUN2 / "index"
DATA_SRC = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
LEDGER2 = RUN2 / "ledger_stage2.jsonl"
LOCK2 = RUN2 / ".ledger_stage2.lock"
HARD_CAP = 25.00
RESERVE_PER_CALL = 0.02     # worst case single call (<=100K uncached prompt + 4K out) = $0.0174
MAX_INFLIGHT = 48           # >= max concurrent workers across all running arms (4 arms x 8 workers = 32) + margin
STOP_AT = HARD_CAP - RESERVE_PER_CALL * MAX_INFLIGHT   # new calls refused at >= $24.04
STEP3_GATE = 24.00          # Step 3 arm is started only if spent + projected arm cost < $24.00
SPLIT_SHORT = {"test_challenge": "tc", "test_normal": "tn"}
SPLITS = tuple(SPLIT_SHORT)

_done = False


def setup():
    global _done
    if _done:
        return
    for p in (str(S1), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    RUN2.mkdir(parents=True, exist_ok=True)
    INDEX2.mkdir(parents=True, exist_ok=True)
    AW_ROOT2.mkdir(parents=True, exist_ok=True)
    link = AW_ROOT2 / "data"
    if not link.exists():
        link.symlink_to(DATA_SRC)
    os.environ["APPWORLD_ROOT"] = str(AW_ROOT2)

    import llm
    llm.RUN = RUN2
    llm.LEDGER = LEDGER2
    llm.STAGE1_LEDGER = LEDGER2          # combined_spent() == spent(): Stage 2 has its own independent cap
    llm.LOCK = LOCK2
    llm.HARD_CAP = HARD_CAP
    llm.MAX_INFLIGHT = MAX_INFLIGHT
    llm.STOP_AT = STOP_AT
    llm.STAGE1_CAP = HARD_CAP

    # Amendment 1 (infra only): incremental append-only ledger sum (per process: byte offset + running total), so the
    # budget check stays O(new lines) instead of re-parsing the whole ledger under the exclusive lock on every call.
    state = {"off": 0, "tot": 0.0}

    def spent() -> float:
        if not LEDGER2.exists():
            return 0.0
        with open(LEDGER2, "rb") as f:
            f.seek(state["off"])
            buf = f.read()
        end = buf.rfind(b"\n") + 1          # only complete lines
        for l in buf[:end].splitlines():
            if l.strip():
                state["tot"] += json.loads(l).get("cost_usd", 0.0)
        state["off"] += end
        return state["tot"]
    llm.spent = spent
    llm.combined_spent = spent

    def check_budget() -> float:
        s = llm._locked(spent)
        if s >= STOP_AT:
            raise llm.BudgetExceeded(f"Stage 2 spend ${s:.4f} >= stop threshold ${STOP_AT:.2f} (hard cap ${HARD_CAP:.2f})")
        return s
    llm.check_budget = check_budget

    import index as ix
    s1_task_dir = ix.task_dir

    def task_dir(episode: str) -> Path:
        exp, tid = episode.split("/")
        return OUTPUTS2 / exp / "tasks" / tid if exp.startswith("s2_") else s1_task_dir(episode)
    ix.task_dir = task_dir
    _done = True


def task_ids(split: str) -> list[str]:
    assert split in SPLITS, split
    return [l.strip() for l in (DATA_SRC / "datasets" / f"{split}.txt").read_text().splitlines() if l.strip()]
