"""PledgeMem-Full environment: reuse Stage 1 / Stage 2 code read-only, with Full-run paths and a $6.00 hard cap.

Import this module BEFORE anything from Stage 1 and call setup() (also in every worker process). At import time only
(no Stage 1/2 file is modified) it patches:
  llm    -> ledger runs/appworld-full/ledger_full.jsonl, own lock, $6.00 HARD cap, thread- and process-safe spend check
            (every catsco/deepseek-flash + text-embedding-3-small call of ALL phases goes through this ledger)
  index  -> episodes of experiments named full_* resolve under runs/appworld-full/aw_root; s1_* stay under the Stage 1
            root and s2_* under the Stage 2 root (both read-only)
  agent  -> M0Recorder replaced by m0_full.M0RecorderFull (records requests whose server handler raised, Layer 1 fix 2)
"""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S1 = ROOT / "experiments" / "appworld-stage1"
S2 = ROOT / "experiments" / "appworld-stage2"
RUNF = ROOT / "runs" / "appworld-full"
AW_ROOTF = RUNF / "aw_root"
OUTPUTSF = AW_ROOTF / "experiments" / "outputs"
OUTPUTS2 = ROOT / "runs" / "appworld-stage2" / "aw_root" / "experiments" / "outputs"
INDEXF = RUNF / "index"
RESULTSF = RUNF / "results"
DATA_SRC = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
# v1 pilot defaults: ledger_full.jsonl, $6.00 cap, 32 in flight. Full v2 (full_v2_* experiments) runs with
#   PM_FULL_LEDGER=ledger_full_v2.jsonl PM_FULL_HARD_CAP=1.50 PM_FULL_MAX_INFLIGHT=14
# (1 arm x 6 workers x (main + branch/semantic-verifier thread) = 12, cleaning waves of 6 run alone; +2 margin)
# -> new calls refused at >= $1.255, so even 14 worst-case calls in flight cannot cross $1.50.
LEDGER = RUNF / os.environ.get("PM_FULL_LEDGER", "ledger_full.jsonl")
LOCK = RUNF / f".{LEDGER.stem}.lock"
HARD_CAP = float(os.environ.get("PM_FULL_HARD_CAP", "6.00"))
RESERVE_PER_CALL = 0.0175   # worst case single call (100K uncached prompt + 4K out) = $0.0174
MAX_INFLIGHT = int(os.environ.get("PM_FULL_MAX_INFLIGHT", "32"))
STOP_AT = HARD_CAP - RESERVE_PER_CALL * MAX_INFLIGHT   # v1: new calls refused at >= $5.44
EXP_PREFIX = "full_"

_done = False
_tlock = threading.Lock()


def setup():
    global _done
    if _done:
        return
    for p in (str(S1), str(HERE)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    if str(S2) not in sys.path:
        sys.path.append(str(S2))      # cc21 only (pure functions, no s2env import)
    for d in (RUNF, INDEXF, RESULTSF, AW_ROOTF):
        d.mkdir(parents=True, exist_ok=True)
    link = AW_ROOTF / "data"
    if not link.exists():
        link.symlink_to(DATA_SRC)
    os.environ["APPWORLD_ROOT"] = str(AW_ROOTF)

    import llm
    llm.RUN = RUNF
    llm.LEDGER = LEDGER
    llm.STAGE1_LEDGER = LEDGER
    llm.LOCK = LOCK
    llm.HARD_CAP = HARD_CAP
    llm.MAX_INFLIGHT = MAX_INFLIGHT
    llm.STOP_AT = STOP_AT
    llm.STAGE1_CAP = HARD_CAP
    state = {"off": 0, "tot": 0.0}

    def spent() -> float:
        with _tlock:
            if not LEDGER.exists():
                return state["tot"]
            with open(LEDGER, "rb") as f:
                f.seek(state["off"])
                buf = f.read()
            end = buf.rfind(b"\n") + 1
            for line in buf[:end].splitlines():
                if line.strip():
                    state["tot"] += json.loads(line).get("cost_usd", 0.0)
            state["off"] += end
            return state["tot"]
    llm.spent = spent
    llm.combined_spent = spent

    def check_budget() -> float:
        s = llm._locked(spent)
        if s >= STOP_AT:
            raise llm.BudgetExceeded(f"Full-run spend ${s:.4f} >= stop threshold ${STOP_AT:.2f} (hard cap ${HARD_CAP:.2f})")
        return s
    llm.check_budget = check_budget

    import index as ix
    s1_task_dir = ix.task_dir

    def task_dir(episode: str) -> Path:
        exp, tid = episode.split("/")
        if exp.startswith(EXP_PREFIX):
            return OUTPUTSF / exp / "tasks" / tid
        if exp.startswith("s2_"):
            return OUTPUTS2 / exp / "tasks" / tid
        return s1_task_dir(episode)
    ix.task_dir = task_dir

    import agent
    import m0_full
    agent.M0Recorder = m0_full.M0RecorderFull
    _done = True


def task_ids(split: str) -> list[str]:
    return [l.strip() for l in (DATA_SRC / "datasets" / f"{split}.txt").read_text().splitlines() if l.strip()]
