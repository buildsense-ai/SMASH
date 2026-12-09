"""Round 56 core environment, strict path isolation, and flock-safe pre-dispatch ledger.

Invariants:
- All outputs, AppWorld roots, and ledgers stay strictly under `runs/appworld-unified/`.
- Zero tracked-file modifications: existing stage1/stage2/m0sup/beam-unified modules are imported read-only.
- Default `DRY_MODE = True` ($0 offline safety): any LLM call raises `DryRunCall` until explicitly unlocked.
- Hard-blocks all embedding calls and any non-agent (write-time) LLM calls.
- Dual-ledger reconciliation: pre-dispatch reservation ledger (`ledger_r56.jsonl`, code stop $0.65,
  hard cap $0.75, reserve $0.02/call) + independent backstop ledger (`ledger_backstop.jsonl`).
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

S1_DIR = ROOT / "experiments" / "appworld-stage1"
S2_DIR = ROOT / "experiments" / "appworld-stage2"
M0SUP_DIR = ROOT / "experiments" / "appworld-m0sup"
BEAM_U_DIR = ROOT / "experiments" / "beam-unified"

DATA_SRC = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
RUN_U = ROOT / "runs" / "appworld-unified"
AW_ROOT_U = RUN_U / "aw_root"
OUTPUTS_U = AW_ROOT_U / "experiments" / "outputs"
RESULTS_U = RUN_U / "results"
INDEX_U = RUN_U / "index"

LEDGER_PATH = RUN_U / "ledger_r56.jsonl"
BACKSTOP_LEDGER_PATH = RUN_U / "ledger_backstop.jsonl"
LOCK_PATH = RUN_U / ".ledger_r56.lock"

HARD_CAP = 0.75
CODE_STOP = 0.65
RESERVE = 0.02

GO_MAIN = ROOT / "experiments" / "beam-catslog" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

# Exact 24 stratified TC-dev pilot tasks (Carbon R55b §4.2 / R56 brief)
FAIL_ENRICHED_SCENARIOS = ("ce73d68", "fddb6b6", "7b97e6d", "6474048")
CONTROL_SCENARIOS = ("b6d1f70", "96bf160", "5238afc", "9bf2c8a")
PILOT_TASKS = tuple(
    f"{sc}_{i}"
    for sc in (*FAIL_ENRICHED_SCENARIOS, *CONTROL_SCENARIOS)
    for i in (1, 2, 3)
)

DRY_MODE = True
_setup_done = False


class DryRunCall(RuntimeError):
    """Raised when an LLM call is attempted while DRY_MODE is True ($0 safety)."""


class WriteLLMBlocked(RuntimeError):
    """Raised if any write-time (non-agent) LLM call is attempted."""


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def go_main_sha() -> str:
    return sha256_file(GO_MAIN) if GO_MAIN.exists() else ""


def set_dry_mode(dry: bool) -> None:
    global DRY_MODE
    DRY_MODE = bool(dry)
    if "unified_core" in sys.modules:
        sys.modules["unified_core"].LEDGER.dry = DRY_MODE


def _locked(fn):
    RUN_U.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return fn()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


_scan_state = {"off": 0, "settled": 0.0, "open": {}}


def _reset_scan_cache() -> None:
    _scan_state["off"] = 0
    _scan_state["settled"] = 0.0
    _scan_state["open"] = {}


def _scan_unlocked() -> tuple[float, float]:
    """Incremental read of append-only ledger_r56.jsonl under exclusive flock."""
    if LEDGER_PATH.exists():
        st_size = LEDGER_PATH.stat().st_size
        if st_size < _scan_state["off"]:
            _reset_scan_cache()
        with open(LEDGER_PATH, "rb") as f:
            f.seek(_scan_state["off"])
            buf = f.read()
        end = buf.rfind(b"\n") + 1
        for raw_ln in buf[:end].splitlines():
            if not raw_ln.strip():
                continue
            r = json.loads(raw_ln)
            _scan_state["settled"] += float(r.get("cost_usd", 0.0))
            kind = r.get("kind")
            if kind == "reserve":
                _scan_state["open"][r["rid"]] = float(r["reserve_usd"])
            elif kind == "release":
                _scan_state["open"].pop(r["rid"], None)
        _scan_state["off"] += end
    return _scan_state["settled"], sum(_scan_state["open"].values())


def _append_unlocked(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def _backstop_spent_unlocked() -> float:
    if not BACKSTOP_LEDGER_PATH.exists():
        return 0.0
    tot = 0.0
    for ln in BACKSTOP_LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            tot += float(json.loads(ln).get("cost_usd", 0.0))
    return tot


def spent() -> float:
    return _locked(_scan_unlocked)[0]


def committed() -> tuple[float, float]:
    return _locked(_scan_unlocked)


def reconcile_ledgers() -> dict:
    """Exact reconciliation between ledger_r56.jsonl and ledger_backstop.jsonl."""
    def _do():
        s_main, n_main_billed, res_ids, rel_ids = 0.0, 0, set(), set()
        by_phase: dict[str, float] = {}
        if LEDGER_PATH.exists():
            for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                kind = r.get("kind")
                if kind == "reserve":
                    res_ids.add(r["rid"])
                elif kind == "release":
                    rel_ids.add(r["rid"])
                else:
                    c = float(r.get("cost_usd", 0.0))
                    s_main += c
                    if c > 0 or (r.get("prompt_tokens", 0) > 0):
                        n_main_billed += 1
                    ph = str(r.get("phase") or "unknown")
                    by_phase[ph] = by_phase.get(ph, 0.0) + c
        s_back, n_back_billed = 0.0, 0
        if BACKSTOP_LEDGER_PATH.exists():
            for ln in BACKSTOP_LEDGER_PATH.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                c = float(r.get("cost_usd", 0.0))
                s_back += c
                if c > 0 or (r.get("prompt_tokens", 0) > 0):
                    n_back_billed += 1
        diff = abs(s_main - s_back)
        return {
            "ledger_r56_usd": round(s_main, 6),
            "ledger_backstop_usd": round(s_back, 6),
            "diff_usd": round(diff, 8),
            "exact_match": diff < 1e-7 and n_main_billed == n_back_billed,
            "billed_calls_main": n_main_billed,
            "billed_calls_backstop": n_back_billed,
            "open_reservations": len(res_ids - rel_ids),
            "by_phase_usd": {k: round(v, 6) for k, v in sorted(by_phase.items())},
            "code_stop": CODE_STOP,
            "hard_cap": HARD_CAP,
        }
    return _locked(_do)


def setup(dry: bool | None = None) -> None:
    """Configure read-only imports, APPWORLD_ROOT isolation, and flock-safe budget-capped llm client."""
    global _setup_done
    if dry is not None:
        set_dry_mode(dry)
    if _setup_done:
        return

    for p in (str(BEAM_U_DIR), str(S2_DIR), str(S1_DIR), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)

    for d in (RUN_U, AW_ROOT_U, OUTPUTS_U, RESULTS_U, INDEX_U):
        d.mkdir(parents=True, exist_ok=True)
    data_link = AW_ROOT_U / "data"
    if not data_link.exists():
        data_link.symlink_to(DATA_SRC)
    os.environ["APPWORLD_ROOT"] = str(AW_ROOT_U)
    if "appworld" in sys.modules:
        from appworld.common.path_store import path_store
        path_store.update_root(str(AW_ROOT_U))

    import unified_core as uc
    uc.LEDGER.dry = DRY_MODE

    import index as ix
    s1_outputs = ROOT / "runs" / "appworld-stage1" / "aw_root" / "experiments" / "outputs"
    s2_outputs = ROOT / "runs" / "appworld-stage2" / "aw_root" / "experiments" / "outputs"
    m0sup_outputs = ROOT / "runs" / "appworld-m0sup" / "aw_root" / "experiments" / "outputs"

    def task_dir(episode: str) -> Path:
        exp, tid = episode.split("/")
        if exp.startswith("awu_"):
            return OUTPUTS_U / exp / "tasks" / tid
        if exp.startswith("m0sup_"):
            return m0sup_outputs / exp / "tasks" / tid
        if exp.startswith("s2_"):
            return s2_outputs / exp / "tasks" / tid
        return s1_outputs / exp / "tasks" / tid

    ix.task_dir = task_dir

    import llm
    llm.RUN = RUN_U
    llm.LEDGER = LEDGER_PATH
    llm.STAGE1_LEDGER = LEDGER_PATH
    llm.LOCK = LOCK_PATH
    llm.HARD_CAP = HARD_CAP
    llm.STOP_AT = CODE_STOP
    llm.STAGE1_CAP = HARD_CAP
    llm.spent = spent
    llm.combined_spent = spent

    def check_budget() -> float:
        if DRY_MODE:
            raise DryRunCall("LLM call blocked in DRY_MODE ($0 safety)")
        def _chk():
            s, _ = _scan_unlocked()
            b = _backstop_spent_unlocked()
            if s >= CODE_STOP or b >= HARD_CAP:
                raise llm.BudgetExceeded(
                    f"R56 budget stop: settled=${s:.4f} (stop=${CODE_STOP:.2f}), "
                    f"backstop=${b:.4f} (cap=${HARD_CAP:.2f})"
                )
            return s
        return _locked(_chk)

    llm.check_budget = check_budget

    def dual_log(rec: dict) -> None:
        def _w():
            _append_unlocked(LEDGER_PATH, rec)
            _append_unlocked(BACKSTOP_LEDGER_PATH, rec)
        _locked(_w)

    llm._log = dual_log
    orig_chat = llm.chat

    def guarded_chat(messages: list[dict], tag: dict, extra: dict | None = None, max_retries: int = 6) -> dict:
        if DRY_MODE:
            raise DryRunCall(f"LLM call blocked in DRY_MODE (tag={tag})")
        phase = (tag or {}).get("phase")
        if phase != "agent":
            raise WriteLLMBlocked(f"Non-agent / write-time LLM call hard-blocked in R56 (phase={phase!r})")
        rid = uuid.uuid4().hex[:12]

        def _reserve():
            s, o = _scan_unlocked()
            b = _backstop_spent_unlocked()
            if s + o + RESERVE > CODE_STOP or b + o + RESERVE > HARD_CAP:
                return s, o, b
            _append_unlocked(
                LEDGER_PATH,
                {"ts": time.time(), "kind": "reserve", "rid": rid, "reserve_usd": RESERVE, **(tag or {})},
            )
            return None

        refused = _locked(_reserve)
        if refused is not None:
            raise llm.BudgetExceeded(
                f"R56 reservation refused: settled=${refused[0]:.4f} + open=${refused[1]:.4f} + "
                f"${RESERVE:.2f} > stop=${CODE_STOP:.2f} (backstop=${refused[2]:.4f}, cap=${HARD_CAP:.2f})"
            )
        try:
            return orig_chat(messages, {**(tag or {}), "rid": rid}, extra, max_retries)
        finally:
            _locked(lambda: _append_unlocked(LEDGER_PATH, {"ts": time.time(), "kind": "release", "rid": rid}))

    llm.chat = guarded_chat

    def no_embed(*_args, **_kwargs):
        raise RuntimeError("Embeddings are hard-blocked in R56 Unified Zero-Branch SMASH")

    llm.embed = no_embed
    _setup_done = True
