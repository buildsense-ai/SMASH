"""R33 environment + frozen memory bank (R24 §4). Import this before anything else from Stage 1/2 and call setup().

Isolation (no Stage 1/2 file is modified; patches are at import time only):
  APPWORLD_ROOT -> runs/appworld-m0sup/aw_root (new episodes m0sup_* are written only there)
  llm           -> ledger runs/appworld-m0sup/ledger_r33.jsonl with a PRE-DISPATCH RESERVATION per call:
                   a call is dispatched only if settled + open reservations + RESERVE <= CODE_STOP ($4.35, hard cap $4.50)
  arms2.INDEX2  -> runs/appworld-m0sup/index (frozen bank D/E files)
Bank = D_train_v2 / E_train_v2 (Stage 1, read by PledgeMemV21 itself) + the 279 TC-hold episodes of
s2_pledgemem_online_tc built with arms2.build_pm (self-reported status only; no *.eval.json is read).
  python -I bank.py build
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S2 = ROOT / "experiments" / "appworld-stage2"
RUNM = ROOT / "runs" / "appworld-m0sup"
AW_ROOTM = RUNM / "aw_root"
OUTPUTSM = AW_ROOTM / "experiments" / "outputs"
INDEXM = RUNM / "index"
LEDGER = RUNM / "ledger_r33.jsonl"
LOCK = RUNM / ".ledger_r33.lock"
HARD_CAP, CODE_STOP, RESERVE = 4.50, 4.35, 0.02   # RESERVE >= worst single call (100K uncached + 4K out = $0.0175)
SRC_EXP = "s2_pledgemem_online_tc"
BANK_EXP, BANK_R = "m0sup_bank", 1                 # PledgeMemV21(split, BANK_EXP, BANK_R, "online") loads D/E_m0sup_bank_r1
_done = False


def _locked(fn):
    with open(LOCK, "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return fn()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


_st = {"off": 0, "settled": 0.0, "open": {}}


def _scan():
    """Incremental ledger read (append-only): settled cost + open reservations. Call under the lock."""
    if LEDGER.exists():
        with open(LEDGER, "rb") as f:
            f.seek(_st["off"])
            buf = f.read()
        end = buf.rfind(b"\n") + 1
        for l in buf[:end].splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            _st["settled"] += r.get("cost_usd", 0.0)
            if r.get("kind") == "reserve":
                _st["open"][r["rid"]] = r["reserve_usd"]
            elif r.get("kind") == "release":
                _st["open"].pop(r["rid"], None)
        _st["off"] += end
    return _st["settled"], sum(_st["open"].values())


def spent() -> float:
    return _locked(_scan)[0]


def _append(rec):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def setup():
    global _done
    if _done:
        return
    for p in (str(S2),):
        if p not in sys.path:
            sys.path.insert(0, p)
    import s2env
    s2env.setup()                                   # Stage 1 paths + s2_* episode resolution (read-only use)
    for d in (RUNM, INDEXM, OUTPUTSM):
        d.mkdir(parents=True, exist_ok=True)
    if not (AW_ROOTM / "data").exists():
        (AW_ROOTM / "data").symlink_to(s2env.DATA_SRC)
    os.environ["APPWORLD_ROOT"] = str(AW_ROOTM)
    if "appworld" in sys.modules:                   # defensive: path_store reads the env var at import
        from appworld.common.path_store import path_store
        path_store.update_root(str(AW_ROOTM))

    import llm
    llm.RUN, llm.LEDGER, llm.STAGE1_LEDGER, llm.LOCK = RUNM, LEDGER, LEDGER, LOCK
    llm.HARD_CAP, llm.STOP_AT, llm.STAGE1_CAP = HARD_CAP, CODE_STOP, HARD_CAP
    llm.spent = llm.combined_spent = spent

    def check_budget() -> float:                    # per-attempt check inside the original chat()
        s = spent()
        if s >= CODE_STOP:
            raise llm.BudgetExceeded(f"R33 settled ${s:.4f} >= code stop ${CODE_STOP:.2f}")
        return s
    llm.check_budget = check_budget
    llm._log = lambda rec: _locked(lambda: _append(rec))
    orig_chat = llm.chat

    def chat(messages, tag, extra=None, max_retries=6):
        rid = uuid.uuid4().hex[:12]

        def reserve():
            s, o = _scan()
            if s + o + RESERVE > CODE_STOP:
                return s, o
            _append({"ts": time.time(), "kind": "reserve", "rid": rid, "reserve_usd": RESERVE, **tag})
            return None
        refused = _locked(reserve)
        if refused is not None:
            raise llm.BudgetExceeded(f"R33 reservation refused: settled ${refused[0]:.4f} + open ${refused[1]:.4f} + "
                                     f"${RESERVE} > code stop ${CODE_STOP:.2f}")
        try:
            return orig_chat(messages, {**tag, "rid": rid}, extra, max_retries)
        finally:
            _locked(lambda: _append({"ts": time.time(), "kind": "release", "rid": rid}))
    llm.chat = chat

    def no_embed(*a, **k):
        raise RuntimeError("R33 makes no embedding calls")
    llm.embed = no_embed

    import arms2
    arms2.INDEX2 = INDEXM
    _done = True


def build() -> dict:
    """Frozen bank from the 279 TC-hold episodes (no labels). $0."""
    setup()
    import arms2
    import split
    sp = split.load()
    st = arms2.build_pm(SRC_EXP, sp["tc_hold"], f"{BANK_EXP}_r{BANK_R}")
    files = [INDEXM / f"{k}_{BANK_EXP}_r{BANK_R}.jsonl" for k in ("D", "E")]
    man = {"source_exp": SRC_EXP, "tc_hold_tasks": len(sp["tc_hold"]), "split_sha256": sp["sha256"], "stats": st,
           "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    (INDEXM / "bank_manifest.json").write_text(json.dumps(man, indent=1))
    return man


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    assert sys.argv[1:] == ["build"], "usage: bank.py build"
    print(json.dumps(build(), indent=1))
