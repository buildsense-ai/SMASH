"""Process-global LLM guard for CL-Bench SMASH runs.

Hard constraints enforced at the lowest litellm wrapper BEFORE every call:
  1. model must be in ALLOWED_MODELS (after stripping litellm routing prefixes)
  2. cross-process concurrency cap MAX_INFLIGHT<=4 via a file-lock token pool with FIFO
     admission; starvation raises SlotStarvationError (never retried as transient), and
     launches whose worker count exceeds MAX_INFLIGHT x k are refused up front
     (check_fleet_capacity, called by clbench_run.py)
  3. every call (attempt + outcome) logged to runs/cl-bench/ledger.jsonl
  4. exponential backoff with jitter on HTTP 429/503/5xx and connection errors

This module is imported by the smash_cl system module (and optionally
sitecustomize) so that EVERY litellm.completion call in the process — including
the official ICL baseline — passes through the guard.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path

ALLOWED_MODELS = {"catsco/deepseek-flash", "zai/glm-5.4"}

# litellm routing prefixes that are stripped before hitting the wire
_ROUTING_PREFIXES = ("openai/",)

MAX_INFLIGHT = int(os.environ.get("SMASH_CL_MAX_INFLIGHT", "4"))

RUNS_ROOT = Path(os.environ.get("SMASH_CL_RUNS_ROOT", "/Users/pi-dal/Developer/SMASH/runs/cl-bench"))
LEDGER_PATH = RUNS_ROOT / "ledger.jsonl"
_LOCK_DIR = RUNS_ROOT / "inflight_slots"

_PRICES_PER_MTOKEN = {
    # (input, output, cache_read) USD per million tokens, from feynman-edges probe
    "catsco/deepseek-flash": (0.15, 0.60, 0.003),
    "zai/glm-5.4": (1.40, 4.40, 0.26),
}

_ledger_lock = threading.Lock()
_patched = False

# Call tags set by the caller thread (task/step type), propagated per-thread
_tls = threading.local()


def set_call_tag(**tags) -> None:
    """Annotate the next guarded call on this thread with ledger tags."""
    cur = getattr(_tls, "tags", {})
    cur.update(tags)
    _tls.tags = cur


def canonical_model(model: str) -> str:
    """Strip litellm routing prefixes to the bare wire model id."""
    m = model
    for prefix in _ROUTING_PREFIXES:
        if m.startswith(prefix):
            m = m[len(prefix):]
    return m


def assert_model_allowed(model: str) -> str:
    """Hard allowlist gate. Returns canonical model. Raises otherwise."""
    canon = canonical_model(model)
    assert canon in ALLOWED_MODELS, (
        f"model {model!r} (canonical {canon!r}) is not in the SMASH-CL allowlist "
        f"{sorted(ALLOWED_MODELS)}; refusing to make any external LLM call"
    )
    return canon


def usage_to_dict(usage) -> dict | None:
    """Coerce litellm/openai usage objects into a plain dict, best effort."""
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    out: dict = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens"):
        val = getattr(usage, key, None)
        if isinstance(val, (int, float)):
            out[key] = int(val)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = 0
    if details is not None:
        cval = getattr(details, "cached_tokens", None)
        if isinstance(cval, (int, float)):
            cached = int(cval)
        elif isinstance(details, dict):
            cached = int(details.get("cached_tokens") or 0)
    out["prompt_tokens_details"] = {"cached_tokens": cached}
    return out or None


def estimate_cost_usd(model: str, usage: dict | None) -> float | None:
    usage = usage_to_dict(usage)
    if not usage:
        return None
    prices = _PRICES_PER_MTOKEN.get(canonical_model(model))
    if not prices:
        return None
    pin, pout, pcached = prices
    prompt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    completion = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    cached = ((usage.get("prompt_tokens_details") or {}) or {}).get("cached_tokens") or 0
    cost = ((prompt - cached) / 1e6) * pin + (completion / 1e6) * pout + (cached / 1e6) * pcached
    return round(cost, 8)


def log_ledger(record: dict) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    record.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    line = json.dumps(record, default=str, separators=(",", ":"))
    with _ledger_lock:
        with open(LEDGER_PATH, "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------------------
# Cross-process inflight slot pool (file locks, FIFO admission)
# ---------------------------------------------------------------------------
#
# R4 fix (2026-12-05). The 2026-12-05 run-all fleet (4 arms x 6 tasks x 12 workers = 288 worker
# processes) shared 4 slots. The old acquire() polled the slots at random with no ordering, so
# admission was a lottery: with p90 call latency 75 s (max 1,315 s) unlucky waiters exceeded the
# 3,600 s deadline. The resulting TimeoutError is an OSError subclass, so upstream's
# structured_output classified it as a *transient* error and re-queued the call ("Transient error
# ... inflight slot acquire timed out") without any ledger record. No arm left its stateless
# baseline. Fixes:
#   1. FIFO admission: each waiter publishes a flock-held ticket file (atomic rename, so a visible
#      ticket is always locked by a live owner); only the MAX_INFLIGHT oldest live tickets may take
#      a free slot. Tickets of dead processes are unlocked by the kernel and pruned.
#   2. Starvation raises SlotStarvationError (a RuntimeError, NOT OSError): upstream does not retry
#      it, and guarded_completion writes a `slot_timeout` ledger event first.
#   3. Every call records its queue wait (`slot_wait_s`) in the ledger.
#   4. check_fleet_capacity() refuses launches whose concurrent workers exceed MAX_INFLIGHT x k
#      (clbench_run.py calls it before starting; R3 roadmap L7).
#   5. Optional per-arm pool via SMASH_CL_SLOT_POOL (total provider concurrency = pools x slots).

SLOT_TIMEOUT_S = float(os.environ.get("SMASH_CL_SLOT_TIMEOUT_S", "3600"))
SLOT_POOL = os.environ.get("SMASH_CL_SLOT_POOL", "").strip()
OVERSUBSCRIBE_FACTOR = float(os.environ.get("SMASH_CL_OVERSUB_FACTOR", "2"))


class SlotStarvationError(RuntimeError):
    """No inflight slot within the timeout. Deliberately not an OSError so callers that retry
    OSError as transient (upstream structured_output) fail loudly instead of re-queueing."""


class FleetOversubscribedError(RuntimeError):
    """A launch would put more concurrent workers on the slot pool than it can serve."""


def _pool_dir() -> Path:
    return _LOCK_DIR / SLOT_POOL if SLOT_POOL else _LOCK_DIR


def _try_flock(path: Path):
    """Open path and take a non-blocking exclusive flock; return the handle or None."""
    import fcntl

    try:
        fh = open(path, "a")
    except OSError:
        return None
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


class InflightSlot:
    """Acquire one of MAX_INFLIGHT advisory file-lock slots, cross-process, in FIFO order."""

    def __init__(self, n_slots: int = MAX_INFLIGHT, timeout_s: float | None = None):
        self.n_slots = max(1, n_slots)
        self.timeout_s = SLOT_TIMEOUT_S if timeout_s is None else timeout_s
        self._fh = None
        self.slot = -1
        self.wait_s = 0.0
        self.queue_position = 0

    def _live_ahead(self, waiters: Path, mine: str) -> int:
        """Live tickets older than mine, counting at most n_slots (dead tickets are pruned)."""
        live = 0
        for name in sorted(os.listdir(waiters)):
            if name >= mine:
                break
            if not name.endswith(".w"):
                continue
            p = waiters / name
            fh = _try_flock(p)
            if fh is None:
                live += 1  # owner still holds its ticket lock
                if live >= self.n_slots:
                    break
                continue
            try:  # we got the lock: the owner is gone (or already admitted and unlinked)
                p.unlink()
            except OSError:
                pass
            fh.close()
        return live

    def acquire(self) -> "InflightSlot":
        import fcntl

        pool = _pool_dir()
        waiters = pool / "waiters"
        waiters.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        name = f"{time.time_ns():020d}-{os.getpid():07d}-{threading.get_ident()}.w"
        tmp = waiters / (name + ".tmp")
        ticket = open(tmp, "w")
        fcntl.flock(ticket.fileno(), fcntl.LOCK_EX)
        os.rename(tmp, waiters / name)  # visible only once locked
        try:
            deadline = t0 + self.timeout_s
            while True:
                ahead = self._live_ahead(waiters, name)
                self.queue_position = ahead
                if ahead < self.n_slots:
                    for slot in range(self.n_slots):
                        fh = _try_flock(pool / f"slot{slot}.lock")
                        if fh is not None:
                            self._fh, self.slot = fh, slot
                            self.wait_s = time.time() - t0
                            return self
                if time.time() >= deadline:
                    self.wait_s = time.time() - t0
                    raise SlotStarvationError(
                        f"inflight slot acquire timed out after {self.wait_s:.0f}s "
                        f"(pool={pool}, slots={self.n_slots}, live_ahead={ahead})"
                    )
                time.sleep(0.02 + random.random() * 0.03 + min(0.5, 0.01 * ahead))
        finally:
            try:
                (waiters / name).unlink()
            except OSError:
                pass
            ticket.close()

    def release(self) -> None:
        if self._fh is not None:
            import fcntl

            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def __enter__(self) -> "InflightSlot":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


def fleet_concurrency(task_parallelism: int, per_task_workers: int, concurrent_arms: int = 1) -> int:
    """Upper bound on simultaneously waiting/holding worker processes for a launch."""
    return max(1, task_parallelism) * max(1, per_task_workers) * max(1, concurrent_arms)


def check_fleet_capacity(
    task_parallelism: int,
    per_task_workers: int,
    concurrent_arms: int = 1,
    max_inflight: int | None = None,
    factor: float | None = None,
) -> int:
    """Raise FleetOversubscribedError when sum(workers) > MAX_INFLIGHT x factor (R3 L7)."""
    slots = MAX_INFLIGHT if max_inflight is None else max_inflight
    k = OVERSUBSCRIBE_FACTOR if factor is None else factor
    total = fleet_concurrency(task_parallelism, per_task_workers, concurrent_arms)
    if total > slots * k:
        raise FleetOversubscribedError(
            f"{total} concurrent workers ({task_parallelism} task(s) x {per_task_workers} worker(s) x "
            f"{concurrent_arms} arm(s)) exceed {slots} slots x {k:g}; lower --task-parallelism/"
            f"--per-task-parallelism/--max-workers, run arms sequentially, or set SMASH_CL_SLOT_POOL per arm"
        )
    return total


def _flag(argv: list[str], names: tuple[str, ...], default: int) -> int:
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                return int(argv[i + 1])
            if a.startswith(n + "="):
                return int(a.split("=", 1)[1])
    return default


def parse_launch_concurrency(argv: list[str]) -> tuple[int, int] | None:
    """(task_parallelism, per_task_workers) a clbench CLI invocation will run, or None when the
    command makes no LLM calls. Defaults mirror upstream: run-all -j 4, 12 workers per task."""
    if not argv or "--dry-run" in argv:
        return None
    cmd = argv[0]
    if cmd == "run-all":
        return (_flag(argv, ("--task-parallelism", "-j"), 4), _flag(argv, ("--per-task-parallelism",), 12))
    if cmd == "run":
        return (1, _flag(argv, ("--max-workers",), 12))
    return None


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------

def _retry_after_seconds(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        try:
            val = headers.get("retry-after") or headers.get("Retry-After")
            if val is not None:
                return float(val)
        except Exception:
            pass
    return None


def extract_status(exc: BaseException) -> int | None:
    for attr in ("status_code", "http_status", "code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int) and 100 <= v <= 599:
            return v
    resp = getattr(exc, "response", None)
    if resp is not None:
        v = getattr(resp, "status_code", None)
        if isinstance(v, int) and 100 <= v <= 599:
            return v
    return None


def is_retryable(exc: BaseException) -> bool:
    import litellm

    if isinstance(
        exc,
        (
            litellm.RateLimitError,
            litellm.ServiceUnavailableError,
            litellm.InternalServerError,
            litellm.APIConnectionError,
            litellm.Timeout,
            ConnectionError,
            OSError,
        ),
    ):
        return True
    status = extract_status(exc)
    if status is not None and (status in (408, 425, 429) or status >= 500):
        return True
    return False


# ---------------------------------------------------------------------------
# Guarded completion
# ---------------------------------------------------------------------------

OUTPUT_CAP = int(os.environ.get("SMASH_CL_OUTPUT_CAP", "16384"))


def guarded_completion(original_completion, max_retries: int = 8, **kwargs):
    """Wrap one litellm.completion call with allowlist, slots, backoff, ledger."""
    model = kwargs.get("model") or ""
    canon = assert_model_allowed(model)  # raises BEFORE any API call
    # Cap runaway generation: reasoning models otherwise burn tens of thousands
    # of tokens per call when a response never terminates. Structured benchmark
    # outputs are small (poker/db queries) to moderate (cohort 108-field report
    # fits in ~3-4k tokens); 8192 covers all observed legitimate outputs.
    kwargs = dict(kwargs)
    mt = kwargs.get("max_tokens")
    if mt is None or (isinstance(mt, (int, float)) and mt > OUTPUT_CAP):
        kwargs["max_tokens"] = OUTPUT_CAP
    tags = dict(getattr(_tls, "tags", {}) or {})
    _tls.tags = {}

    usage_payload = None
    last_exc: BaseException | None = None
    t0 = time.time()
    for attempt in range(max_retries + 1):
        slot = InflightSlot()
        try:
            slot.acquire()
        except SlotStarvationError as exc:
            log_ledger({
                "event": "slot_timeout",
                "model": canon,
                "attempt": attempt,
                "slot_wait_s": round(slot.wait_s, 3),
                "live_ahead": slot.queue_position,
                "error": str(exc)[:500],
                **tags,
            })
            raise
        try:
            check_spend_cap(canon, tags)  # after admission: overshoot <= calls already in flight
        except SpendCapError:
            slot.release()
            raise
        call_start = time.time()
        try:
            response = original_completion(**kwargs)
        except Exception as exc:  # noqa: BLE001
            slot.release()
            last_exc = exc
            status = extract_status(exc)
            log_ledger({
                "event": "call_error",
                "model": canon,
                "attempt": attempt,
                "status": status,
                "error": str(exc)[:500],
                "latency_s": round(time.time() - call_start, 3),
                "slot_wait_s": round(slot.wait_s, 3),
                **tags,
            })
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            base = 15.0 if status == 429 else 2.0
            sleep_s = _retry_after_seconds(exc)
            if sleep_s is None:
                sleep_s = min(120.0, base * (2 ** attempt) * (0.5 + random.random()))
            time.sleep(sleep_s)
            continue
        finally:
            slot.release()  # idempotent; slot may already be released on error path

        usage = None
        try:
            u = response.get("usage") if hasattr(response, "get") else getattr(response, "usage", None)
            usage = usage_to_dict(u)
        except Exception:
            usage = None
        cost = estimate_cost_usd(canon, usage)
        log_ledger({
            "event": "call_ok",
            "model": canon,
            "attempt": attempt,
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": (usage or {}).get("completion_tokens"),
            "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            if usage else None,
            "cost_usd": cost,
            "latency_s": round(time.time() - call_start, 3),
            "slot_wait_s": round(slot.wait_s, 3),
            **tags,
        })
        return response

    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Hard spend cap (R5a; design spec section 5.1 item 1)
# ---------------------------------------------------------------------------
# SMASH_CL_SPEND_CAP_TOTAL_USD is compared with the ledger's cumulative call_ok cost before every call
# attempt (after slot admission, so at most n_slots - 1 calls already in flight can overshoot it).
# The ledger is shared by every arm and process, so the cap is a fleet-wide total, not a per-run budget.


class SpendCapError(RuntimeError):
    """The ledger total has reached SMASH_CL_SPEND_CAP_TOTAL_USD. Typed and never retried."""


_ledger_scan: dict = {}  # str(path) -> (byte offset, total usd, unknown-cost call_ok count)


def ledger_total_usd(path: Path | None = None) -> float:
    """Cumulative cost of call_ok records, read incrementally from the last scanned offset."""
    path = Path(path or LEDGER_PATH)
    key = str(path)
    if not path.exists():
        _ledger_scan.pop(key, None)
        return 0.0
    size = path.stat().st_size
    offset, total, unknown = _ledger_scan.get(key, (0, 0.0, 0))
    if size < offset:  # truncated or replaced: rescan
        offset, total, unknown = 0, 0.0, 0
    with open(path, "rb") as f:
        f.seek(offset)
        chunk = f.read(size - offset)
    end = chunk.rfind(b"\n") + 1  # only whole lines; a partial tail is re-read next time
    for line in chunk[:end].splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("event") == "call_ok":
            if rec.get("cost_usd") is None:
                unknown += 1
            total += rec.get("cost_usd") or 0.0
    _ledger_scan[key] = (offset + end, total, unknown)
    return total


def spend_cap_usd() -> float | None:
    raw = os.environ.get("SMASH_CL_SPEND_CAP_TOTAL_USD", "").strip()
    if not raw:
        return None
    cap = float(raw)  # a malformed cap raises ValueError: fail closed, never silently uncapped
    if not cap >= 0:
        raise ValueError(f"SMASH_CL_SPEND_CAP_TOTAL_USD must be >= 0, got {raw!r}")
    return cap


def check_spend_cap(model: str = "", tags: dict | None = None) -> None:
    cap = spend_cap_usd()
    if cap is None:
        return
    total = ledger_total_usd()
    if total >= cap:
        log_ledger({"event": "spend_cap_refused", "model": model, "ledger_total_usd": round(total, 6),
                    "cap_usd": cap, **(tags or {})})
        raise SpendCapError(f"spend cap reached: ledger total ${total:.4f} >= SMASH_CL_SPEND_CAP_TOTAL_USD ${cap:.4f}")


# ---------------------------------------------------------------------------
# Worker shim and post-run coverage (R5a; design spec section 5.1 item 2)
# ---------------------------------------------------------------------------
SHIM_EXIT_CODE = 97


class LedgerCoverageError(RuntimeError):
    """Fewer call_ok ledger records than completed episodes: some worker ran unguarded."""


# R8c: import hooks installed in every worker when the module exists in the experiment dir
# (leak strip for the agent container; Belief Layer B patch of the smash_cl system).
WORKER_HOOK_MODULES = ("clbench_leakfree", "smash_cl_patch")


def sitecustomize_source(experiment_dir: Path | str) -> str:
    """Worker shim. site.py swallows exceptions raised by sitecustomize, so a failed install hard-exits."""
    hooks = "".join(
        f"    import {m} as _h_{m}\n    _h_{m}.install_import_hook()\n"
        for m in WORKER_HOOK_MODULES
        if (Path(experiment_dir) / f"{m}.py").exists()
    )
    return (
        "import os, sys\n"
        f"sys.path.insert(0, {str(experiment_dir)!r})\n"
        "try:\n"
        "    import smash_cl_guard as _g\n"
        "    _g.install()\n"
        + hooks +
        "except BaseException as _e:\n"
        "    sys.stderr.write('[smash-cl] FATAL: guard install failed in worker pid %d: %r\\n' % (os.getpid(), _e))\n"
        "    sys.stderr.flush()\n"
        f"    os._exit({SHIM_EXIT_CODE})\n"
    )


def write_sitecustomize(site_dir: Path, experiment_dir: Path | str) -> Path:
    """(Re)write the shim on every launch; a stale or fail-open copy is never reused."""
    site_dir.mkdir(parents=True, exist_ok=True)
    sc = site_dir / "sitecustomize.py"
    tmp = site_dir / f".sitecustomize.{os.getpid()}.tmp"
    tmp.write_text(sitecustomize_source(experiment_dir))
    os.replace(tmp, sc)
    return sc


def ledger_offset(path: Path | None = None) -> int:
    path = Path(path or LEDGER_PATH)
    return path.stat().st_size if path.exists() else 0


def call_ok_since(offset: int, path: Path | None = None) -> int:
    path = Path(path or LEDGER_PATH)
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        f.seek(offset)
        n = 0
        for line in f:
            try:
                n += json.loads(line).get("event") == "call_ok"
            except json.JSONDecodeError:
                continue
    return n


def completed_episodes_since(results_root: Path, since_ts: float) -> int:
    """Episodes (instance_outcomes) in trace files written at or after since_ts."""
    n = 0
    for p in Path(results_root).glob("*/traces/*/*.json"):
        if not (p.name == "baseline.json" or p.name.startswith("run_")) or p.stat().st_mtime < since_ts:
            continue
        try:
            n += len(json.loads(p.read_text()).get("instance_outcomes") or [])
        except (json.JSONDecodeError, OSError, AttributeError):
            continue
    return n


def assert_ledger_coverage(completed_episodes: int, call_ok: int) -> None:
    if call_ok < completed_episodes:
        raise LedgerCoverageError(
            f"{completed_episodes} completed episode(s) but only {call_ok} call_ok ledger record(s) since launch: "
            f"some worker ran without the guard (allowlist, slots, ledger, spend cap)")


GATEWAY_BASE_URL = os.environ.get("SMASH_CL_GATEWAY", "http://127.0.0.1:3425/v1")
GATEWAY_API_KEY = os.environ.get("SMASH_CL_GATEWAY_KEY", "magpie")


def install() -> None:
    """Idempotently monkeypatch litellm.completion with the guard."""
    global _patched
    # Route litellm's openai/ provider path at the local relay before any import-time use.
    os.environ["OPENAI_API_BASE"] = GATEWAY_BASE_URL
    os.environ["OPENAI_BASE_URL"] = GATEWAY_BASE_URL
    os.environ["OPENAI_API_KEY"] = GATEWAY_API_KEY
    if _patched:
        return
    import litellm

    original = litellm.completion

    def wrapper(*args, **kw):
        return guarded_completion(original, *args, **kw)

    litellm.completion = wrapper
    _patched = True
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    _LOCK_DIR.mkdir(parents=True, exist_ok=True)


def ledger_summary() -> dict:
    """Aggregate the ledger: per-model calls/tokens/cost."""
    out: dict = {"total_cost_usd": 0.0, "by_model": {}, "calls": 0, "errors": 0}
    if not LEDGER_PATH.exists():
        return out
    for line in open(LEDGER_PATH):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("event") == "call_ok":
            out["calls"] += 1
            m = rec.get("model", "?")
            b = out["by_model"].setdefault(m, {"calls": 0, "cost_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
            b["calls"] += 1
            b["cost_usd"] += rec.get("cost_usd") or 0.0
            b["prompt_tokens"] += rec.get("prompt_tokens") or 0
            b["completion_tokens"] += rec.get("completion_tokens") or 0
            out["total_cost_usd"] += rec.get("cost_usd") or 0.0
        elif rec.get("event") == "call_error":
            out["errors"] += 1
    out["total_cost_usd"] = round(out["total_cost_usd"], 4)
    for b in out["by_model"].values():
        b["cost_usd"] = round(b["cost_usd"], 4)
    return out
