"""Feynman v2 / pointer-only faithful Branch environment. Import this module FIRST (before fenv or any Stage 1 module).

  ledger   runs/appworld-full/ledger_feynman_v2.jsonl, $5.00 HARD cap, 16 in flight x $0.0175 reserve -> new calls refused
           at >= $4.72 (cross-process file lock + thread lock, fenv.setup). Every LLM + embedding call of every phase.
  models   catsco/deepseek-flash + openai/text-embedding-3-small only (llm.ALLOWED, asserted).
  outputs  AppWorld experiments fv2_* -> runs/appworld-full/feynman_v2/aw_root (gitignored); indices/graphs/results under
           runs/appworld-full/feynman_v2/{index,results}. s1_* episodes still resolve read-only under the Stage 1 root.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

# AppWorld's SafetyGuard (enabled process-wide while agent code executes) replaces builtins.open/io.open with a read-only
# wrapper and os.write/os.open/... with silent no-ops. The async Branch thread can bill a call inside that window; its
# ledger append then raised PermissionError -> billed but unlogged (smoke 4441ee9_1). Capture the real open at import
# (before any guard is enabled) and bind it into the ledger modules' globals (module globals shadow builtins).
_REAL_OPEN = io.open
assert type(_REAL_OPEN).__name__ == "builtin_function_or_method", "fv2env imported while an AppWorld SafetyGuard is enabled"

_WANT = {"PM_FULL_LEDGER": "ledger_feynman_v2.jsonl", "PM_FULL_HARD_CAP": "5.00", "PM_FULL_MAX_INFLIGHT": "16"}
for _k, _v in _WANT.items():
    if os.environ.get(_k, _v) != _v:
        raise SystemExit(f"fv2env: {_k}={os.environ[_k]!r} conflicts with the Feynman v2 run ({_v})")
    os.environ[_k] = _v

import fenv  # noqa: E402

FV2 = fenv.RUNF / "feynman_v2"
AW_ROOT = FV2 / "aw_root"
OUTPUTS = AW_ROOT / "experiments" / "outputs"
INDEX = FV2 / "index"
RESULTS = FV2 / "results"
EXP_PREFIX = "fv2_"
_done = False


def setup():
    global _done
    if _done:
        return
    fenv.setup()
    import llm as _llm
    _llm.open = _REAL_OPEN      # ledger append + lock file (llm._log / llm._locked)
    fenv.open = _REAL_OPEN      # incremental ledger reader (fenv.setup's spent())
    for d in (FV2, INDEX, RESULTS, OUTPUTS):
        d.mkdir(parents=True, exist_ok=True)
    link = AW_ROOT / "data"
    if not link.exists():
        link.symlink_to(fenv.DATA_SRC)
    os.environ["APPWORLD_ROOT"] = str(AW_ROOT)
    import sys
    if "appworld" in sys.modules:
        from appworld.common.path_store import path_store
        path_store.update_root(str(AW_ROOT))
    import llm
    assert llm.LEDGER.name == "ledger_feynman_v2.jsonl" and fenv.HARD_CAP == 5.00 and abs(fenv.STOP_AT - 4.72) < 1e-9, \
        (llm.LEDGER, fenv.HARD_CAP, fenv.STOP_AT)
    assert llm.ALLOWED == {"catsco/deepseek-flash", "openai/text-embedding-3-small"}, llm.ALLOWED
    import index as ix
    prev = ix.task_dir

    def task_dir(episode: str) -> Path:
        exp, tid = episode.split("/")
        if exp.startswith(EXP_PREFIX):
            return OUTPUTS / exp / "tasks" / tid
        return prev(episode)
    ix.task_dir = task_dir
    _done = True
