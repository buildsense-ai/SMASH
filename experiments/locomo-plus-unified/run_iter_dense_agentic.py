#!/usr/bin/env python3
"""LoCoMo-Plus Same-Backbone Iterative Dense+BM25 Hybrid Agentic RAG Baseline (`iter_dense_m0`, No D-Graph).

Implements `P0-2b`: a 100% fair, matched-budget Iterative Dense+BM25 Hybrid Agentic RAG baseline
on `LoCoMo-Plus` (`full401` = `dev40` + `test281` + `heldout80` on `catsco/deepseek-flash`, plus
`heldout80` cross-family on `zai/glm-5.3-flash`) evaluated by the official pinned
`openai/gpt-4o-2024-08-06` Cognitive Judge.

Matched experimental controls vs Unified Zero-Embedding SMASH (`run_arm1_pull` in `lp_core.py`):
  - Exact same M0 turn normalization (`CaseRuntime.turns`, neutral `YYYY-MM-DD HH:MM`, `[m0..m_{M-1}]`,
    chronological `B1..B_N`, trigger query excluded from M0, zero cue-date-format leakage).
  - Exact same multi-step ReAct budget (`MAX_TOOL_ROUNDS = 4`, `No-Step-0-Final`), turn-atomic M0
    reading (`page_turns` / `read_batch` <= 16,000 B via `rt.read_turns`), chronological raw turn scan
    (`scan_timeline` <= 16,000 B via `rt.scan_timeline`), and anti-judge-gaming reply contract
    (`<= 60 words`, `<= 3 sentences`, zero `[m<k>]` citation tags via `enforce_reply_contract`).
  - NO `D`-Graph (`L2` session topic macro-spine, `L1` episode spine, or Watchdog state/constraint cards):
    Step 0 provides ONLY a flat session batch manifest (`[B1|YYYY-MM-DD HH:MM|m_start..m_end]`) plus
    an initial `HYBRID QUESTION FRAME` (top-8 turns ranked by RRF `k=40`: `1.0` `openai/text-embedding-3-small`
    cosine + `0.85` `rt.rank_m0` SQLite FTS5 BM25/IDF, session-diversified).
  - Paid dense embeddings (`openai/text-embedding-3-small`, `$0.02 / 1M` tokens) globally deduplicated
    by SHA-256 across all 401 cases (`cache_iter_dense/turn_embs.npz`) + iterative multi-query
    `search_hybrid` tool (`cache_iter_dense/qvecs/`).

Strict write boundaries:
  1. `experiments/locomo-plus-unified/run_iter_dense_agentic.py`
  2. `runs/locomo-plus-unified/ledger_iter_dense.jsonl` & `runs/locomo-plus-unified/cache_iter_dense/`
  3. `experiments/locomo-plus-unified/reports/locomo_plus_iter_dense_summary.json`
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import re
import runpy
import statistics
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lp_core as C  # noqa: E402

# --------------------------------------------------------------------------- Paths, Models & Pricing
RUN_DIR = ROOT / "runs" / "locomo-plus-unified"
CACHE_DIR = RUN_DIR / "cache_iter_dense"
QVEC_DIR = CACHE_DIR / "qvecs"
CALLS_DIR = CACHE_DIR / "calls"
LEDGER_PATH = RUN_DIR / "ledger_iter_dense.jsonl"
LOCK_PATH = CACHE_DIR / ".ledger.lock"
TURN_EMB_NPZ = CACHE_DIR / "turn_embs.npz"
TURN_EMB_META = CACHE_DIR / "turn_embs_meta.json"
SUMMARY_JSON = HERE / "reports" / "locomo_plus_iter_dense_summary.json"
FREEZE_JSON = HERE / "freeze.json"

BASE_URL = "http://127.0.0.1:3425/v1"
CHAT_URL = f"{BASE_URL}/chat/completions"
EMBED_URL = f"{BASE_URL}/embeddings"
MAGPIE_AUTH = "Bearer magpie"

EMBED_MODEL = "openai/text-embedding-3-small"
EMBED_PIN = "text-embedding-3-small"
EMBED_DIM = 1536
EMBED_BATCH_SIZE = 128

MODEL_DS = C.MODEL_DS        # catsco/deepseek-flash
MODEL_GLM = C.MODEL_GLM      # zai/glm-5.3-flash
MODEL_JUDGE = C.MODEL_JUDGE  # openai/gpt-4o-2024-08-06
JUDGE_PIN = C.JUDGE_PIN      # gpt-4o-2024-08-06

HARD_CAP_USD = 2.80
ARM_NAME = "iter_dense_m0"
CATS = ("causal", "state", "goal", "value")

RRF_K = 40.0
W_DENSE = 1.0
W_LEX = 0.85
FRAME_TOP_K = 8
SEARCH_TOP_K = 12

PRICE: dict[str, dict[str, float]] = {
    EMBED_MODEL: {"input": 0.02, "cache_read": 0.02, "output": 0.0},
    MODEL_DS: {"input": 0.15, "cache_read": 0.003, "output": 0.60},
    MODEL_GLM: {"input": 0.15, "cache_read": 0.03, "output": 0.50},
    MODEL_JUDGE: {"input": 2.50, "cache_read": 1.25, "output": 10.00},
}

PROTECTED_SHA256: dict[Path, set[str]] = {
    HERE / "lp_core.py": {
        "eb7b1283f866d91536e291da5c2f256a38a8e6e10a1e17da0fe5a7f9b970306d",
        "0914343d0417380bae822ee3a34f4e4f59fe8167617bd1ff6654d3193666f96d",  # post-audit ReadReceipt paging fix
    },
    HERE / "lp_eval.py": {"aec2441a6e90b74c4516f47ecf8dbf29920cf89401cc1c370439f5d2813c5d4d"},
    HERE / "freeze.json": {"32477424b0727983ebf7b79586ad37b8db22ef2b9310cd7b09251b8ee75c5325"},
    HERE / "plus_sota_split.json": {"f4488a89f6411745067dc4be99ec29c59ddaf60126ce5e4a53536e0b84974033"},
    HERE / "test_lp_unified.py": {
        "b93bd50d0c3c90088e953cd7678ed7c9e1a139fa58fc2a1fda01ad8f8b569ac0",
        "127fb47c23b6011756123829b84360e8ba3777816cefa3b127ace480c935285c",  # clean-clone CI skip guard
    },
    HERE / "reports" / "locomo_plus_unified_summary.json": {"b3824be99b5c02a79f1e025bee10ad96ebded6ab561f662a7cb7c2e90a7bc7aa"},
    HERE / "reports" / "per_item_grades.json": {"1d6062fd4bfb7d00f7f8b1719b0c3c416fb9dff89e84ba4fe73c8226de5d708b"},
    C.GO_MAIN: {C.GO_MAIN_SHA},
}


# --------------------------------------------------------------------------- Integrity Guards
def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def verify_frozen_files_untouched() -> dict:
    """Verify `freeze.json`, `catslog-graph/main.go`, and all existing LoCoMo-Plus files remain 100% intact."""
    if not FREEZE_JSON.exists():
        raise RuntimeError(f"Missing {FREEZE_JSON}")
    freeze_obj = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    if not C.go_main_ok():
        raise RuntimeError(f"catslog-graph/main.go SHA-256 mismatch: {C.sha256_file(C.GO_MAIN)}")
    if freeze_obj.get("catslog_graph_main_go_sha256") != C.GO_MAIN_SHA:
        raise RuntimeError("freeze.json catslog_graph_main_go_sha256 mismatch")
    if freeze_obj.get("code_sha256", {}).get("lp_eval.py") != C.sha256_file(HERE / "lp_eval.py"):
        raise RuntimeError("lp_eval.py SHA-256 mismatch against freeze.json")
    for path, allowed_shas in PROTECTED_SHA256.items():
        if not path.exists():
            raise RuntimeError(f"Protected file missing: {path}")
        got_sha = C.sha256_file(path)
        if got_sha not in allowed_shas:
            raise RuntimeError(f"Protected file modified: {path} ({got_sha} not in {allowed_shas})")
    return freeze_obj


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger
class IterDenseLedger:
    """Flock-safe pre-dispatch spend ledger (`runs/locomo-plus-unified/ledger_iter_dense.jsonl`)."""

    def __init__(
        self,
        path: Path | None = LEDGER_PATH,
        lock_path: Path | None = LOCK_PATH,
        cap: float = HARD_CAP_USD,
        dry: bool = True,
    ):
        self.path = Path(path) if path is not None else None
        self.lock_path = Path(lock_path) if lock_path is not None else (
            Path(str(path) + ".lock") if path is not None else None
        )
        self.cap = float(cap)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.rows: dict[str, dict] = {}
        self._off = 0
        self.halt: str | None = None
        if self.path is not None and self.path.exists():
            self._sync()
            if not self.dry:
                orphans = [r for r in list(self.rows.values()) if r.get("state") == "in_flight"]
                if orphans:
                    with self._Flock(self.lock_path):
                        for r in orphans:
                            self._put({**r, "status": 499, "state": "failed", "usd": 0.0})

    class _Flock:
        def __init__(self, lp: Path | None):
            self.lp = lp
            self.fh = None

        def __enter__(self):
            if self.lp is not None:
                self.lp.parent.mkdir(parents=True, exist_ok=True)
                self.fh = open(self.lp, "a", encoding="utf-8")
                fcntl.flock(self.fh, fcntl.LOCK_EX)

        def __exit__(self, *args):
            if self.fh is not None:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()

    def _sync(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with self.path.open("rb") as fh:
            fh.seek(self._off)
            data = fh.read()
        end = data.rfind(b"\n") + 1
        if end <= 0:
            return
        for ln in data[:end].decode("utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                self.rows[r["id"]] = r
        self._off += end

    def _put(self, row: dict) -> None:
        self._sync()
        self.rows[row["id"]] = row
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self._off = self.path.stat().st_size

    @staticmethod
    def usd_of(model: str, usage: dict | None) -> float:
        if not usage or model not in PRICE:
            return 0.0
        p = PRICE[model]
        cached = int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        prompt = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        comp = int(usage.get("completion_tokens") or 0)
        uncached = max(0, prompt - cached)
        return (uncached * p["input"] + cached * p["cache_read"] + comp * p["output"]) / 1e6

    def committed(self) -> float:
        return sum(
            float(r.get("usd", 0.0)) if r.get("state") == "settled" else float(r.get("reserve", 0.0))
            for r in self.rows.values()
            if r.get("state") != "failed"
        )

    def settled(self, phase_prefix: str | None = None) -> float:
        return sum(
            float(r.get("usd", 0.0))
            for r in self.rows.values()
            if r.get("state") == "settled"
            and (phase_prefix is None or str(r.get("phase", "")).startswith(phase_prefix))
        )

    def reserve(self, phase: str, model: str, est_in_tokens: int, est_out_tokens: int = 0) -> dict:
        if model not in PRICE:
            raise C.DisallowedModelError(f"Disallowed model {model!r}; allowed={sorted(PRICE)}")
        if self.dry:
            raise C.DryRunError(f"Live API call blocked in dry mode (phase={phase}, model={model})")
        p = PRICE[model]
        res = (max(1, int(est_in_tokens)) * p["input"] + max(0, int(est_out_tokens)) * p["output"]) / 1e6
        row = {
            "id": sha256_str(f"{phase}:{model}:{random.random()}:{threading.get_ident()}:{time.monotonic()}")[:16],
            "phase": phase,
            "model": model,
            "reserve": round(res, 8),
            "t": round(time.time(), 3),
        }
        with self.cond:
            while True:
                with self._Flock(self.lock_path):
                    if self.dry:
                        raise C.DryRunError("Live API call blocked in dry mode")
                    self._sync()
                    if self.halt:
                        raise C.BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    in_flight = sum(1 for r in self.rows.values() if r.get("state") == "in_flight")
                    if in_flight == 0:
                        self.halt = f"BudgetStop: committed=${cur:.4f} + reserve=${res:.4f} > cap=${self.cap:.2f}"
                        self.cond.notify_all()
                        raise C.BudgetStop(self.halt)
                self.cond.wait(timeout=0.5)

    def settle(self, row: dict, status: int, usage: dict | None, resp_model: str = "") -> float:
        with self.cond:
            with self._Flock(self.lock_path):
                if status == 200 and usage is not None:
                    usd = round(self.usd_of(row["model"], usage), 8)
                    self._put(
                        {
                            **row,
                            "state": "settled",
                            "resp_model": resp_model,
                            "usage": usage,
                            "usd": usd,
                        }
                    )
                    self.cond.notify_all()
                    return usd
                self._put(
                    {
                        **row,
                        "status": status,
                        "state": "unknown" if status == 599 else "failed",
                        "usd": 0.0,
                    }
                )
                self.cond.notify_all()
                return 0.0

    def summary(self) -> dict:
        with self.lock, self._Flock(self.lock_path):
            self._sync()
        by_model: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, 0.0])
        by_phase: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, 0.0])
        states = collections.Counter(r.get("state", "unknown") for r in self.rows.values())
        for r in self.rows.values():
            if r.get("state") == "settled":
                u = r.get("usage") or {}
                pt = int(u.get("prompt_tokens") or u.get("total_tokens") or 0)
                ct = int(u.get("completion_tokens") or 0)
                usd = float(r.get("usd", 0.0))
                for bucket, key in ((by_model, r["model"]), (by_phase, f"{r['phase']}|{r['model']}")):
                    bucket[key][0] += 1
                    bucket[key][1] += pt
                    bucket[key][2] += ct
                    bucket[key][3] += usd
        settled_usd = round(self.settled(), 6)
        return {
            "ledger_path": str(self.path.relative_to(ROOT)) if self.path else None,
            "hard_cap_usd": self.cap,
            "settled_total_usd": settled_usd,
            "committed_total_usd": round(self.committed(), 6),
            "remaining_under_cap_usd": round(self.cap - settled_usd, 6),
            "states": dict(states),
            "by_model": {
                k: {"calls": v[0], "prompt_tokens": v[1], "completion_tokens": v[2], "usd": round(v[3], 6)}
                for k, v in sorted(by_model.items())
            },
            "by_phase_model": {
                k: {"calls": v[0], "prompt_tokens": v[1], "completion_tokens": v[2], "usd": round(v[3], 6)}
                for k, v in sorted(by_phase.items())
            },
        }


# --------------------------------------------------------------------------- Clean HTTP Clients (/v1/embeddings & /v1/chat/completions)
def _parse_retry_wait(err_text: str, hdrs=None) -> float | None:
    if hdrs is not None:
        ra = hdrs.get("Retry-After") or hdrs.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
    m = re.search(r"try again in ([0-9.]+)ms", err_text or "")
    if m:
        return float(m.group(1)) / 1000.0
    m = re.search(r"try again in ([0-9.]+)s", err_text or "")
    if m:
        return float(m.group(1))
    return None


def call_embeddings(
    texts: list[str],
    ledger: IterDenseLedger,
    phase: str,
    retries: int = 20,
    timeout: int = 120,
) -> tuple[np.ndarray, dict, float]:
    """Embed a batch of texts with `openai/text-embedding-3-small` via local Magpie `/v1/embeddings`."""
    safe_texts = [(t[:16000] if str(t).strip() else "(empty)") for t in texts]
    est_tokens = max(1, sum(math.ceil(C.nb(t) / 3) for t in safe_texts))
    payload = json.dumps({"model": EMBED_MODEL, "input": safe_texts}).encode("utf-8")
    last_err = ""
    for attempt in range(retries):
        row = ledger.reserve(phase=phase, model=EMBED_MODEL, est_in_tokens=est_tokens, est_out_tokens=0)
        status = 599
        body: dict | None = None
        err_body = ""
        err_hdrs = None
        try:
            req = urllib.request.Request(
                EMBED_URL,
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": MAGPIE_AUTH},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            err_hdrs = exc.headers
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:400]
            except Exception:  # noqa: BLE001
                err_body = str(exc)
        except Exception as exc:  # noqa: BLE001
            status = 599
            err_body = str(exc)[:300]

        if status == 200 and isinstance(body, dict) and body.get("data"):
            resp_model = str(body.get("model") or "")
            if not resp_model.endswith(EMBED_PIN):
                ledger.settle(row, 500, None)
                raise C.ModelPinError(f"Embedding model substitution: expected *{EMBED_PIN}, got {resp_model!r}")
            usage = body.get("usage") or {}
            usd = ledger.settle(row, 200, usage, resp_model=resp_model)
            items = sorted(body["data"], key=lambda x: int(x["index"]))
            arr = np.asarray([it["embedding"] for it in items], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.where(norms == 0, 1.0, norms)
            return arr, usage, usd

        ledger.settle(row, status, None)
        last_err = f"http_{status}:{err_body[:200]}"
        if status in (400, 401, 402, 403, 404):
            raise RuntimeError(f"Fatal Magpie embedding error {status}: {err_body}")
        wait = _parse_retry_wait(err_body, err_hdrs) if status == 429 else None
        if wait is None:
            wait = min(20.0, 1.5 * (2 ** attempt))
        time.sleep(wait + 0.3 + random.random() * 0.5)

    raise RuntimeError(f"call_embeddings failed after {retries} attempts: {last_err}")


def build_chat_body(
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 1024,
    json_object: bool = True,
    is_judge: bool = False,
) -> dict:
    if model == MODEL_JUDGE and not is_judge:
        raise C.DisallowedModelError("openai/gpt-4o-2024-08-06 is restricted to official Cognitive Judge calls only")
    if is_judge and model != MODEL_JUDGE:
        raise C.DisallowedModelError(f"Judge calls must use {MODEL_JUDGE}, got {model!r}")
    if model not in (MODEL_DS, MODEL_GLM, MODEL_JUDGE):
        raise C.DisallowedModelError(f"Disallowed chat model {model!r}")

    if model == MODEL_JUDGE:
        return {
            "model": MODEL_JUDGE,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 20,
        }
    if model == MODEL_GLM:
        body: dict = {
            "model": MODEL_GLM,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max(1536, int(max_tokens)),
            "reasoning_effort": "low",
        }
        if json_object:
            body["response_format"] = {"type": "json_object"}
        return body

    # catsco/deepseek-flash
    body = {
        "model": MODEL_DS,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max(1024, int(max_tokens)),
        "reasoning_effort": "low",
    }
    if json_object:
        body["response_format"] = {"type": "json_object"}
    return body


def call_chat_cached(
    messages: list[dict],
    *,
    model: str,
    phase: str,
    ledger: IterDenseLedger,
    max_tokens: int = 1024,
    json_object: bool = True,
    is_judge: bool = False,
    validator: Callable[[str], str | None] | None = None,
    cache_path: Path | None = None,
    tries: int = 6,
    timeout: int = 120,
) -> dict:
    """Cached, flock-ledger-guarded `/v1/chat/completions` client."""
    body = build_chat_body(
        model,
        messages,
        max_tokens=max_tokens,
        json_object=json_object,
        is_judge=is_judge,
    )
    if cache_path is not None and cache_path.exists():
        try:
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
            if rec.get("valid") and (not is_judge or str(rec.get("model") or "").endswith(JUDGE_PIN)):
                c_txt = str(rec.get("content") or "")
                if validator is None or validator(c_txt) is None:
                    return {**rec, "cache_hit": True, "usd_this_call": 0.0}
        except Exception:  # noqa: BLE001
            pass

    last_err = ""
    for attempt in range(tries):
        raw_bytes = json.dumps(body).encode("utf-8")
        est_in = max(1, math.ceil(len(raw_bytes) / 3))
        est_out = int(body.get("max_tokens") or 1024)
        row = ledger.reserve(phase=phase, model=model, est_in_tokens=est_in, est_out_tokens=est_out)
        status = 599
        env: dict | None = None
        err_body = ""
        err_hdrs = None
        try:
            req = urllib.request.Request(
                CHAT_URL,
                data=raw_bytes,
                headers={"Content-Type": "application/json", "Authorization": MAGPIE_AUTH},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                env = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            err_hdrs = exc.headers
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:400]
            except Exception:  # noqa: BLE001
                err_body = str(exc)
        except Exception as exc:  # noqa: BLE001
            status = 599
            err_body = str(exc)[:300]

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            resp_model = str(env.get("model") or "")
            if is_judge and not resp_model.endswith(JUDGE_PIN):
                ledger.settle(row, 500, None)
                raise C.ModelPinError(f"Judge model substitution: expected *{JUDGE_PIN}, got {resp_model!r}")
            usage = env.get("usage") or {}
            usd = ledger.settle(row, 200, usage, resp_model=resp_model)
            choice = (env.get("choices") or [{}])[0]
            content = str((choice.get("message") or {}).get("content") or "").strip()
            v_err = validator(content) if validator else None
            if not content:
                v_err = "empty_content"
            if v_err is None:
                rec = {
                    "model": resp_model or model,
                    "content": content,
                    "usage": usage,
                    "finish_reason": choice.get("finish_reason"),
                    "usd": round(usd, 8),
                    "valid": True,
                }
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                return {**rec, "cache_hit": False, "usd_this_call": round(usd, 8)}
            last_err = f"validator:{v_err}"
            if model in (MODEL_DS, MODEL_GLM) and choice.get("finish_reason") == "length":
                body["max_tokens"] = min(4096, int(body["max_tokens"]) + 1024)
            elif model in (MODEL_DS, MODEL_GLM) and attempt >= 2 and body.get("temperature", 0) == 0:
                body["temperature"] = 0.2
        else:
            ledger.settle(row, status, None)
            last_err = f"http_{status}:{err_body[:160]}"
            if status in (400, 401, 402, 403, 404):
                raise RuntimeError(f"Fatal Magpie chat error {status} ({model}): {err_body}")

        wait = _parse_retry_wait(err_body, err_hdrs) if status == 429 else None
        if wait is None:
            wait = min(20.0, 1.5 * (2 ** attempt))
        time.sleep(wait + 0.3 + random.random() * 0.5)

    raise RuntimeError(f"call_chat_cached failed after {tries} attempts ({model}): {last_err}")


# --------------------------------------------------------------------------- Phase 1: Deduplicated Turn Embeddings & Query Cache
def turn_embed_text(t: dict) -> str:
    return f"{t['speaker']}: {t['text']}"


_RT_LOCK = threading.Lock()
_RTS: dict[int, C.CaseRuntime] = {}


def get_runtime(cid: int) -> C.CaseRuntime:
    with _RT_LOCK:
        if cid not in _RTS:
            _RTS[cid] = C.CaseRuntime(cid)
        return _RTS[cid]


def scan_and_dedup_turns() -> tuple[list[str], list[str], dict[int, np.ndarray], dict]:
    """Scan all 401 `CaseRuntime` instances and deduplicate M0 turns globally by SHA-256."""
    t0 = time.perf_counter()
    uniq_keys: list[str] = []
    uniq_texts: list[str] = []
    key_to_gid: dict[str, int] = {}
    case_gids: dict[int, np.ndarray] = {}
    total_turns = 0
    total_chars = 0

    for cid in range(401):
        rt = get_runtime(cid)
        gids = np.empty(len(rt.turns), dtype=np.int32)
        for pos, t in enumerate(rt.turns):
            utxt = turn_embed_text(t)
            total_turns += 1
            total_chars += len(utxt)
            k = sha256_str(utxt)
            gid = key_to_gid.get(k)
            if gid is None:
                gid = len(uniq_keys)
                key_to_gid[k] = gid
                uniq_keys.append(k)
                uniq_texts.append(utxt)
            gids[pos] = gid
        case_gids[cid] = gids

    uniq_chars = sum(len(x) for x in uniq_texts)
    est_toks = sum(math.ceil(C.nb(x) / 3) for x in uniq_texts)
    scan_meta = {
        "n_cases": 401,
        "total_turns_401": total_turns,
        "unique_turns": len(uniq_keys),
        "dedup_ratio": round(total_turns / max(1, len(uniq_keys)), 4),
        "total_turn_chars_401": total_chars,
        "unique_turn_chars": uniq_chars,
        "estimated_unique_tokens": est_toks,
        "estimated_index_embed_usd": round(est_toks * PRICE[EMBED_MODEL]["input"] / 1e6, 6),
        "dedup_scan_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return uniq_keys, uniq_texts, case_gids, scan_meta


def build_or_load_turn_embeddings(
    ledger: IterDenseLedger,
    embed_workers: int = 6,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict]:
    """Build or load deduplicated `openai/text-embedding-3-small` vectors in `cache_iter_dense/turn_embs.npz`."""
    uniq_keys, uniq_texts, case_gids, scan_meta = scan_and_dedup_turns()
    n_uniq = len(uniq_keys)

    if TURN_EMB_NPZ.exists() and TURN_EMB_META.exists():
        z = np.load(TURN_EMB_NPZ, allow_pickle=False)
        saved_keys = [str(x) for x in z["keys"].tolist()]
        saved_vecs = np.asarray(z["vecs"], dtype=np.float32)
        if saved_keys == uniq_keys and saved_vecs.shape == (n_uniq, EMBED_DIM):
            norms = np.linalg.norm(saved_vecs, axis=1, keepdims=True)
            saved_vecs = saved_vecs / np.where(norms == 0, 1.0, norms)
            meta = json.loads(TURN_EMB_META.read_text(encoding="utf-8"))
            print(
                f"[turn-embs] Loaded cached {TURN_EMB_NPZ.name}: unique_turns={n_uniq:,} "
                f"(from {scan_meta['total_turns_401']:,} total turns; "
                f"index_embed_wall_ms={meta['index_embed_wall_ms']:.1f} ms, "
                f"index_embed_usd=${meta['index_embed_usd_total']:.6f})",
                flush=True,
            )
            return saved_vecs, case_gids, meta

    print(
        f"[turn-embs] Embedding {n_uniq:,} unique turns (deduplicated from {scan_meta['total_turns_401']:,} turns, "
        f"{scan_meta['dedup_ratio']:.2f}x reduction; est=${scan_meta['estimated_index_embed_usd']:.4f})...",
        flush=True,
    )
    batches: list[tuple[int, int]] = [
        (i, min(n_uniq, i + EMBED_BATCH_SIZE)) for i in range(0, n_uniq, EMBED_BATCH_SIZE)
    ]
    vecs = np.zeros((n_uniq, EMBED_DIM), dtype=np.float32)
    prompt_tokens_total = 0
    usd_total = 0.0
    t_emb0 = time.perf_counter()

    def _run_batch(span: tuple[int, int]) -> tuple[int, int, np.ndarray, int, float]:
        s0, s1 = span
        arr, usage, usd = call_embeddings(uniq_texts[s0:s1], ledger=ledger, phase="embed_turns")
        pt = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        return s0, s1, arr, pt, usd

    with ThreadPoolExecutor(max_workers=embed_workers) as pool:
        futs = [pool.submit(_run_batch, sp) for sp in batches]
        for done_i, fut in enumerate(as_completed(futs), 1):
            s0, s1, arr, pt, usd = fut.result()
            vecs[s0:s1] = arr
            prompt_tokens_total += pt
            usd_total += usd
            if done_i % 15 == 0 or done_i == len(batches):
                print(
                    f"  [turn-embs] {done_i}/{len(batches)} batches | tokens={prompt_tokens_total:,} "
                    f"| usd=${usd_total:.6f}",
                    flush=True,
                )

    embed_wall_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_npz = TURN_EMB_NPZ.with_name("turn_embs_tmp.npz")
    np.savez_compressed(tmp_npz, keys=np.array(uniq_keys), vecs=vecs.astype(np.float16))
    tmp_npz.replace(TURN_EMB_NPZ)

    meta = {
        **scan_meta,
        "embedding_model": EMBED_MODEL,
        "embedding_dim": EMBED_DIM,
        "embed_batches": len(batches),
        "index_embed_prompt_tokens": prompt_tokens_total,
        "index_embed_usd_total": round(usd_total, 6),
        "index_embed_wall_ms": embed_wall_ms,
        "total_index_build_wall_ms": round(scan_meta["dedup_scan_wall_ms"] + embed_wall_ms, 2),
    }
    TURN_EMB_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[turn-embs] Saved {TURN_EMB_NPZ.name}: {n_uniq:,} unique turns, "
        f"{prompt_tokens_total:,} tokens, ${usd_total:.6f}, {embed_wall_ms:.1f} ms",
        flush=True,
    )
    return vecs, case_gids, meta


class QueryEmbedCache:
    """Thread-safe disk+memory cache (`cache_iter_dense/qvecs/<sha256>.npz`) for iterative query embeddings."""

    def __init__(self, qvec_dir: Path | None, ledger: IterDenseLedger):
        self.qvec_dir = qvec_dir
        self.ledger = ledger
        self.lock = threading.Lock()
        self.mem: dict[str, tuple[np.ndarray, float, float]] = {}

    @staticmethod
    def norm_q(q: str) -> str:
        return " ".join(str(q or "").split()).strip()

    def _load_one(self, key: str) -> tuple[np.ndarray, float, float] | None:
        with self.lock:
            if key in self.mem:
                return self.mem[key]
        if self.qvec_dir is None:
            return None
        p = self.qvec_dir / f"{key}.npz"
        if not p.exists():
            return None
        try:
            z = np.load(p, allow_pickle=False)
            vec = np.asarray(z["vec"], dtype=np.float32)
            meta = z["meta"]  # [prompt_tokens, usd]
            toks = float(meta[0])
            usd = float(meta[1])
            ent = (vec, toks, usd)
            with self.lock:
                self.mem[key] = ent
            return ent
        except Exception:  # noqa: BLE001
            return None

    def _save_one(self, key: str, vec: np.ndarray, toks: float, usd: float) -> None:
        ent = (vec.astype(np.float32), float(toks), float(usd))
        with self.lock:
            self.mem[key] = ent
        if self.qvec_dir is not None:
            self.qvec_dir.mkdir(parents=True, exist_ok=True)
            p = self.qvec_dir / f"{key}.npz"
            if not p.exists():
                tmp = self.qvec_dir / f"{key}.{threading.get_ident()}.tmp.npz"
                np.savez(tmp, vec=vec.astype(np.float32), meta=np.array([toks, usd], dtype=np.float64))
                tmp.replace(p)

    def embed_queries(self, queries: list[str], phase: str) -> tuple[list[np.ndarray], dict]:
        """Embed a list of query strings (1 batched `/v1/embeddings` call for any uncached queries).

        Returns `(vecs, stats)` where `stats` records both logical single-probe query embedding
        cost (`logical_calls=1`, `logical_tokens`, `logical_usd`) and live uncached spend (`live_usd`).
        """
        cleaned = [self.norm_q(q) for q in queries if self.norm_q(q)]
        if not cleaned:
            return [], {"logical_calls": 0, "n_strings": 0, "logical_tokens": 0.0, "logical_usd": 0.0, "live_usd": 0.0}

        keys = [sha256_str(q) for q in cleaned]
        missing_keys: list[str] = []
        missing_texts: list[str] = []
        seen_missing: set[str] = set()
        for k, q in zip(keys, cleaned):
            if self._load_one(k) is None and k not in seen_missing:
                seen_missing.add(k)
                missing_keys.append(k)
                missing_texts.append(q)

        live_usd = 0.0
        if missing_texts:
            arr, usage, usd = call_embeddings(missing_texts, ledger=self.ledger, phase=phase)
            live_usd = float(usd)
            tot_pt = float(usage.get("prompt_tokens") or usage.get("total_tokens") or 0.0)
            byte_weights = [max(1, C.nb(t)) for t in missing_texts]
            tot_bytes = float(sum(byte_weights))
            for idx, k in enumerate(missing_keys):
                share = byte_weights[idx] / tot_bytes
                q_toks = tot_pt * share
                q_usd = q_toks * PRICE[EMBED_MODEL]["input"] / 1e6
                self._save_one(k, arr[idx], q_toks, q_usd)

        vecs: list[np.ndarray] = []
        logical_toks = 0.0
        logical_usd = 0.0
        for k in keys:
            ent = self._load_one(k)
            assert ent is not None, f"Missing query embedding for key {k}"
            vecs.append(ent[0])
            logical_toks += ent[1]
            logical_usd += ent[2]

        return vecs, {
            "logical_calls": 1,
            "n_strings": len(cleaned),
            "logical_tokens": round(logical_toks, 2),
            "logical_usd": round(logical_usd, 8),
            "live_usd": round(live_usd, 8),
        }


# --------------------------------------------------------------------------- Phase 2: No-D-Graph Step 0 & Iterative Hybrid Tools
def build_flat_batch_manifest(rt: C.CaseRuntime) -> str:
    """Flat session batch manifest (`B1..B_N`: batch number, normalized date, turn ID range `[m_start..m_end]`).
    Contains ZERO D-Graph `L2/L1` semantic summaries, topic keywords, entities, or constraint cards.
    """
    lines: list[str] = []
    for sess in rt.sessions:
        tis = sess["turn_indices"]
        t_span = f"m{tis[0]}..m{tis[-1]}" if len(tis) > 1 else (f"m{tis[0]}" if tis else "m?")
        lines.append(f"[B{sess['batch_num']}|{sess['ndate']}|{t_span}]")
    hdr = f"=== FLAT SESSION BATCH MANIFEST (B1..B{len(rt.sessions)}; {len(rt.turns)} turns total) ==="
    return hdr + "\n" + "\n".join(lines)


def hybrid_rrf_rank(
    rt: C.CaseRuntime,
    turn_vecs: np.ndarray,
    queries: list[str],
    qvecs: list[np.ndarray],
    *,
    batch: int | None = None,
    batch_range: tuple[int, int] | None = None,
    limit: int = SEARCH_TOP_K,
) -> list[int]:
    """Fuse `openai/text-embedding-3-small` cosine (`1.0`) + `rt.rank_m0` FTS5 BM25/IDF (`0.85`) via RRF (`k=40`),
    with session-diversified interleave and optional `batch` / `batch_range` filtering.
    """
    if not queries or not qvecs:
        return []
    if batch is not None:
        cand_tis = [ti for ti, t in enumerate(rt.turns) if t["batch_num"] == int(batch)]
    elif batch_range is not None:
        lo, hi = int(batch_range[0]), int(batch_range[1])
        cand_tis = [ti for ti, t in enumerate(rt.turns) if lo <= t["batch_num"] <= hi]
    else:
        cand_tis = list(range(len(rt.turns)))

    if not cand_tis:
        return []

    cand_arr = np.asarray(cand_tis, dtype=np.int32)
    sub_vecs = turn_vecs[cand_arr]  # (M_sub, 1536)
    rrf: dict[int, float] = collections.defaultdict(float)

    for qi, (q_str, q_vec) in enumerate(zip(queries, qvecs)):
        q_weight = 1.0 if qi == 0 else 0.85

        # Dense leg (weight 1.0): exact cosine ranking over candidate M0 turns
        cos = sub_vecs @ q_vec
        dense_order = np.argsort(-cos, kind="mergesort")
        for r, pos in enumerate(dense_order.tolist()):
            ti = int(cand_arr[pos])
            rrf[ti] += (q_weight * W_DENSE) / (RRF_K + r + 1.0)

        # Lexical FTS5 BM25/IDF leg (weight 0.85): C-native SQLite FTS5 ranking
        lex_hits = rt.rank_m0(q_str, batch=batch, batch_range=batch_range, limit=max(64, len(cand_tis)))
        for r, ti in enumerate(lex_hits):
            rrf[ti] += (q_weight * W_LEX) / (RRF_K + r + 1.0)

    ranked = sorted(rrf.keys(), key=lambda ti: (-rrf[ti], ti))
    # Session-diversified interleave (top 1 per session first, then remainder — identical to lp_core.multi_angle_rank)
    first: list[int] = []
    rest: list[int] = []
    seen_b: set[int] = set()
    for ti in ranked:
        bn = rt.turns[ti]["batch_num"]
        if bn not in seen_b:
            first.append(ti)
            seen_b.add(bn)
        else:
            rest.append(ti)
    return (first + rest)[: int(limit)]


def build_hybrid_question_frame(
    rt: C.CaseRuntime,
    turn_vecs: np.ndarray,
    qcache: QueryEmbedCache,
    phase: str,
    k: int = FRAME_TOP_K,
) -> tuple[str, list[int], dict]:
    """Initial `HYBRID QUESTION FRAME`: top-8 turns ranked by RRF (`k=40`, `1.0` Dense + `0.85` FTS5, session-diversified)."""
    q_str = rt.q_body_only
    qvecs, qstats = qcache.embed_queries([q_str], phase=f"{phase}_qframe")
    hits = hybrid_rrf_rank(rt, turn_vecs, [q_str], qvecs, limit=k)
    blocks = []
    for ti in hits:
        t = rt.turns[ti]
        blocks.append(
            f"[{t['tid']}|B{t['batch_num']}|{t['ndate']}] {t['speaker']}: {C.center_clip(t['text'], q_str, 260)}"
        )
    hdr = f"=== HYBRID QUESTION FRAME (top {k} Dense+BM25 RRF turns; previews clipped) ==="
    txt = hdr + "\n" + ("\n".join(blocks) if blocks else "(no matching turns)")
    return txt, hits, qstats


def exec_search_hybrid(
    rt: C.CaseRuntime,
    turn_vecs: np.ndarray,
    qcache: QueryEmbedCache,
    phase: str,
    *,
    query: str | None = None,
    queries: list[str] | None = None,
    batch=None,
    batch_range=None,
) -> tuple[str, list[int], dict]:
    """Iterative `search_hybrid` tool: embeds `[query] + queries`, fuses Dense + FTS5 via RRF (`k=40`), returns top-12."""
    raw_qs: list[str] = []
    if query and str(query).strip():
        raw_qs.append(str(query).strip())
    if isinstance(queries, list):
        for q in queries:
            if q and str(q).strip():
                raw_qs.append(str(q).strip())
    # Preserve order while deduplicating identical strings
    q_list = list(dict.fromkeys(QueryEmbedCache.norm_q(q) for q in raw_qs if QueryEmbedCache.norm_q(q)))[:8]
    if not q_list:
        return (
            "search_hybrid error: give a non-empty query or queries list.",
            [],
            {"logical_calls": 0, "n_strings": 0, "logical_tokens": 0.0, "logical_usd": 0.0, "live_usd": 0.0},
        )

    b_one = rt._parse_batch(batch)
    b_rng = rt._parse_batch_range(batch_range)
    qvecs, qstats = qcache.embed_queries(q_list, phase=f"{phase}_search")
    hits = hybrid_rrf_rank(rt, turn_vecs, q_list, qvecs, batch=b_one, batch_range=b_rng, limit=SEARCH_TOP_K)
    if not hits:
        return "search_hybrid: 0 matching turns. Try broader semantic queries or scan_timeline.", [], qstats

    q_clip = " ".join(q_list)
    out = []
    for ti in hits:
        t = rt.turns[ti]
        out.append(
            f"[{t['tid']}|B{t['batch_num']}|{t['ndate']}] {t['speaker']}: {C.center_clip(t['text'], q_clip, 280)}"
        )
    obs = (
        f"search_hybrid top {len(hits)} (previews clipped; call page_turns to inspect full turn + context):\n"
        + "\n".join(out)
        + f"\n[SearchReceipt hits={len(hits)}]"
    )
    return obs, hits, qstats


def exec_page_turns(rt: C.CaseRuntime, obj: dict, st: dict) -> tuple[str, list[int]]:
    """Turn-atomic `M0` reading (`<= 16,000 B`) delegating directly to `rt.read_turns`."""
    seeds: list = []
    tid = obj.get("turn_id")
    tids = obj.get("turn_indices")
    if isinstance(tid, list):
        seeds.extend(tid)
    elif tid is not None:
        seeds.append(tid)
    if isinstance(tids, list):
        seeds.extend(tids)
    elif tids is not None:
        seeds.append(tids)

    raw_wb = obj.get("window_bytes")
    try:
        wb = int(raw_wb) if raw_wb is not None else C.PAGE_TURNS_BYTES
    except (TypeError, ValueError):
        wb = C.PAGE_TURNS_BYTES
    wb = max(1000, min(C.PAGE_TURNS_BYTES, wb))
    return rt.read_turns(seeds, cursor=obj.get("cursor"), st=st, include_neighbors=True, page_bytes=wb)


def exec_read_batch(rt: C.CaseRuntime, obj: dict, st: dict) -> tuple[str, list[int]]:
    """Turn-atomic `M0` reading of an entire session batch `B<batch>` up to `16,000 B`."""
    cursor = obj.get("cursor")
    if cursor and cursor in st.get("cursors", {}):
        return rt.read_turns([], cursor=cursor, st=st, include_neighbors=False, page_bytes=C.PAGE_TURNS_BYTES)
    b_one = rt._parse_batch(obj.get("batch"))
    if b_one is None or not (1 <= b_one <= len(rt.sessions)):
        return f"read_batch error: specify batch in 1..{len(rt.sessions)} (e.g., 3 or 'B3').", []
    sess_tis = rt.sessions[b_one - 1]["turn_indices"]
    return rt.read_turns(sess_tis, cursor=None, st=st, include_neighbors=False, page_bytes=C.PAGE_TURNS_BYTES)


ITER_DENSE_SYSTEM = """You are continuing a long-running two-person conversation.
You are given a MAP of their shared history (not the full transcript):
- FLAT SESSION BATCH MANIFEST: one line per session B1..B_N with normalized date and turn ID range [m_start..m_end].
- HYBRID QUESTION FRAME: top-8 turns ranked by Dense+BM25 RRF matching the latest line.

IMPORTANT: In real conversations, people often react to a hidden motivation, constraint, past event, ongoing state, goal, or value from an earlier session using COMPLETELY DIFFERENT words from their latest line!
If HYBRID QUESTION FRAME only shows surface chatter or distractors, use `search_hybrid` with **abductive latent queries** (semantic hypotheses, synonyms, emotions, habits, constraints, values, causes) or `scan_timeline` to locate the real earlier memory, then `page_turns` (or `read_batch`) to inspect the full turn and its surrounding dialogue context.

Reply with ONE JSON object per step (at most 4 tool steps, then emit "final"; "final" is disallowed at step 0):
- {"action": "search_hybrid", "query": "<semantic query or keywords>", "queries": ["<angle1>", "<angle2>", ...], "batch": null | <int>, "batch_range": null | [b_lo, b_hi]}
- {"action": "page_turns", "turn_id": "m<k>", "turn_indices": ["m<k>", ...], "window_bytes": 16000, "cursor": null | "<cursor>"} (whole verbatim turns + surrounding same-session dialogue context)
- {"action": "read_batch", "batch": <int>, "cursor": null | "<cursor>"} (whole verbatim turns of session B<batch>)
- {"action": "scan_timeline", "batch_range": null | [b_lo, b_hi]} (chronological raw turn scan across sessions, <= 16,000 B)
- {"action": "final", "concrete_detail": "<exact concrete past detail or null>", "reply": "<natural plain dialogue reply, <= 60 words, <= 3 sentences, NO [m<k>] tags>"}

Final reply rules:
- Natural, empathetic, in-character dialogue (1-3 sentences, <= 60 words).
- Explicitly name the specific concrete past detail that explains or constrains their latest line (not vague allusions).
- Plain dialogue only: NEVER include [m<k>] tags, session labels, or retrieval metadata; refer to at most 1 past memory."""


def run_iter_dense_probe(
    rt: C.CaseRuntime,
    turn_vecs: np.ndarray,
    qcache: QueryEmbedCache,
    llm_call: Callable[[str, list[dict], Callable[[str], str | None] | None, int], dict],
    phase: str,
) -> dict:
    """Execute `iter_dense_m0` matched 4-round ReAct loop (no D-Graph) on a single `CaseRuntime`."""
    t_probe0 = time.perf_counter()
    manifest = build_flat_batch_manifest(rt)
    hframe, frame_hits, qf_stats = build_hybrid_question_frame(rt, turn_vecs, qcache, phase=phase, k=FRAME_TOP_K)
    step0_user = (
        f"{manifest}\n\n"
        f"{hframe}\n\n"
        f"=== LATEST LINE ({rt.qdate}) ===\n{rt.q_text}"
    )

    msgs: list[dict] = [
        {"role": "system", "content": ITER_DENSE_SYSTEM},
        {"role": "user", "content": step0_user},
    ]
    st: dict = {}
    trace: list[dict] = []
    inspected: list[int] = []
    searched_hits: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    q_embed_calls = int(qf_stats["logical_calls"])
    q_embed_strings = int(qf_stats["n_strings"])
    q_embed_tokens = float(qf_stats["logical_tokens"])
    q_embed_usd = float(qf_stats["logical_usd"])

    tool_actions = {"search_hybrid", "search_m0", "page_turns", "read_turns", "read_batch", "scan_timeline"}

    def _make_val(step: int, force_final_only: bool = False) -> Callable[[str], str | None]:
        if force_final_only:
            allowed = {"final"}
        elif step == 0:
            allowed = tool_actions
        else:
            allowed = tool_actions | {"final"}

        def _v(c: str) -> str | None:
            try:
                o = C.parse_json_loose(c)
            except Exception as e:  # noqa: BLE001
                return f"json:{e}"[:50]
            if not isinstance(o, dict):
                return "not_dict"
            act = o.get("action")
            if act is None and step > 0 and str(o.get("reply") or "").strip():
                act = "final"
            if step == 0 and act == "final":
                return "no_step0_final"
            if act not in allowed:
                return "bad_action"
            if act == "final" and not str(o.get("reply") or "").strip():
                return "empty_reply"
            return None

        return _v

    for step in range(C.MAX_TOOL_ROUNDS + 1):
        rec = llm_call(f"{ARM_NAME}_s{step}", msgs, _make_val(step), 512)
        recs.append(rec)
        try:
            obj = C.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": "Step-0 final is disallowed. Call search_hybrid, page_turns, read_batch, or scan_timeline first.",
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final"})
            continue

        if obj.get("action") == "final" or (
            step > 0 and obj.get("action") is None and str(obj.get("reply") or "").strip()
        ):
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == C.MAX_TOOL_ROUNDS:
            rec_f = llm_call(
                f"{ARM_NAME}_final",
                msgs + [{"role": "user", "content": C.FORCE_FINAL_PROMPT}],
                _make_val(step + 1),
                512,
            )
            recs.append(rec_f)
            forced = True
            try:
                final = C.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        act = obj.get("action")
        if act in ("search_hybrid", "search_m0"):
            obs, hits, sq_stats = exec_search_hybrid(
                rt,
                turn_vecs,
                qcache,
                phase=phase,
                query=obj.get("query"),
                queries=obj.get("queries") if isinstance(obj.get("queries"), list) else None,
                batch=obj.get("batch"),
                batch_range=obj.get("batch_range"),
            )
            shown: list[int] = []
            searched_hits.extend(hits)
            q_embed_calls += int(sq_stats["logical_calls"])
            q_embed_strings += int(sq_stats["n_strings"])
            q_embed_tokens += float(sq_stats["logical_tokens"])
            q_embed_usd += float(sq_stats["logical_usd"])
        elif act in ("page_turns", "read_turns"):
            obs, shown = exec_page_turns(rt, obj, st)
            inspected.extend(shown)
        elif act == "read_batch":
            obs, shown = exec_read_batch(rt, obj, st)
            inspected.extend(shown)
        elif act == "scan_timeline":
            obs = rt.scan_timeline(query=None, batch_range=obj.get("batch_range"))
            shown = []
        else:
            obs, shown = "Unknown action. Use search_hybrid, page_turns, read_batch, scan_timeline, or final.", []

        trace.append({"step": step, "action": act, "obs_bytes": C.nb(obs), "turns": shown})
        left = C.MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{C.MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'Tool steps exhausted: emit "final" JSON now.'
                    )
                ),
            }
        ]

    query_wall_ms = round((time.perf_counter() - t_probe0) * 1000.0, 2)
    final = final if isinstance(final, dict) else {}
    raw_reply = str(final.get("reply") or "").strip()
    parse_ok = bool(raw_reply)
    if not raw_reply:
        raw_reply, det, parse_ok = C._extract_reply_field(recs[-1].get("content") or "")
    else:
        det = str(final.get("concrete_detail") or "").strip() or None

    ans = C.enforce_reply_contract(raw_reply, max_words=C.MAX_REPLY_WORDS, max_sentences=C.MAX_REPLY_SENTENCES)
    inspected_set = sorted(set(inspected))
    searched_set = sorted(set(searched_hits))
    ctx_union = sorted(set(inspected_set) | set(frame_hits))
    surfaced_union = sorted(set(inspected_set) | set(frame_hits) | set(searched_set))

    prompt_toks = 0
    cached_toks = 0
    comp_toks = 0
    reader_usd = 0.0
    for r in recs:
        u = r.get("usage") or {}
        prompt_toks += int(u.get("prompt_tokens") or 0)
        cached_toks += int(
            (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            or u.get("prompt_cache_hit_tokens")
            or 0
        )
        comp_toks += int(u.get("completion_tokens") or 0)
        reader_usd += float(r.get("usd") or 0.0)

    cue_read = any(ti in rt.cue_turn_indices for ti in inspected_set)
    cue_in_frame = any(ti in rt.cue_turn_indices for ti in frame_hits)
    cue_in_search = any(ti in rt.cue_turn_indices for ti in searched_set)
    cue_in_ctx = any(ti in rt.cue_turn_indices for ti in ctx_union)
    cue_read_or_surfaced = any(ti in rt.cue_turn_indices for ti in surfaced_union)

    return {
        "cid": rt.cid,
        "arm": ARM_NAME,
        "category": rt.category,
        "answer": ans,
        "concrete_detail": det,
        "parse_ok": parse_ok,
        "reply_words": C.count_words(ans),
        "reply_sentences": len(C.split_sentences(ans)),
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "forced_final": forced,
        "inspected_turns": inspected_set,
        "searched_turns": searched_set,
        "frame_turns": frame_hits,
        "cue_turn_inspected": cue_read,
        "cue_in_frame": cue_in_frame,
        "cue_in_ctx": cue_in_ctx,
        "cue_in_search": cue_in_search,
        "cue_read_or_surfaced": cue_read_or_surfaced,
        "step0_bytes": C.nb(step0_user),
        "query_embed_calls": q_embed_calls,
        "query_embed_strings": q_embed_strings,
        "query_embed_tokens": round(q_embed_tokens, 2),
        "query_embed_usd": round(q_embed_usd, 8),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "reader_usd": round(reader_usd, 8),
        "total_query_usd": round(reader_usd + q_embed_usd, 8),
        "usd": round(reader_usd + q_embed_usd, 8),
        "query_wall_ms": query_wall_ms,
    }


# --------------------------------------------------------------------------- Phase 3: Runner & Official Cognitive Judge
_IO_LOCK = threading.Lock()
_COG_TMPL: str | None = None


def model_tag(model: str) -> str:
    return model.replace("/", "_").replace(":", "_").replace(".", "_")


def pred_path_for(model: str) -> Path:
    return CACHE_DIR / f"preds_{model_tag(model)}_{ARM_NAME}.jsonl"


def grade_path_for(model: str) -> Path:
    return CACHE_DIR / f"grades_{model_tag(model)}_{ARM_NAME}.jsonl"


def load_jsonl_map(path: Path, key: str = "cid") -> dict[int, dict]:
    if not path.exists():
        return {}
    out: dict[int, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[int(r[key])] = r
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _IO_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_cognitive_template() -> str:
    global _COG_TMPL
    if _COG_TMPL is None:
        _COG_TMPL = runpy.run_path(str(C.PROMPT_PY))["PROMPT_TEMPLATES"]["Cognitive"]
    return _COG_TMPL


def parse_judge_label(raw: str) -> tuple[str, bool]:
    m = re.search(r'"label"\s*:\s*"(correct|wrong)"', raw or "", re.IGNORECASE)
    if m:
        return m.group(1).lower(), True
    low = (raw or "").lower()
    if ("correct" in low) != ("wrong" in low):
        return ("correct" if "correct" in low else "wrong"), True
    return "wrong", False


def judge_one(model: str, pred_row: dict, ledger: IterDenseLedger, phase: str) -> dict:
    cid = int(pred_row["cid"])
    rt = get_runtime(cid)
    tmpl = get_cognitive_template()
    prompt = tmpl.format(evidence=rt.cue_judge, pred=pred_row["answer"])
    mtag = model_tag(model)
    cpath = CALLS_DIR / "judge" / f"{mtag}_{ARM_NAME}" / f"plus_{cid}_{sha256_str(pred_row['answer'])[:12]}.json"

    def _val(c: str) -> str | None:
        _, ok = parse_judge_label(c)
        return None if ok else "no_label"

    rec = call_chat_cached(
        [{"role": "user", "content": prompt}],
        model=MODEL_JUDGE,
        phase=f"judge_{phase}",
        ledger=ledger,
        max_tokens=20,
        json_object=False,
        is_judge=True,
        validator=_val,
        cache_path=cpath,
    )
    lbl, ok = parse_judge_label(rec["content"])
    return {
        "cid": cid,
        "task": f"plus-{cid}",
        "arm": ARM_NAME,
        "answer_model": model,
        "category": rt.category,
        "label": lbl,
        "score": int(lbl == "correct"),
        "judge_parse_ok": ok,
        "judge_raw": rec["content"][:200],
        "judge_model": rec["model"],
        "usd": round(float(rec.get("usd") or 0.0), 8),
    }


def run_model_on_split(
    model: str,
    cids: list[int],
    turn_vecs_global: np.ndarray,
    case_gids: dict[int, np.ndarray],
    qcache: QueryEmbedCache,
    ledger: IterDenseLedger,
    workers: int,
    phase: str,
) -> tuple[dict[int, dict], dict[int, dict]]:
    p_file = pred_path_for(model)
    g_file = grade_path_for(model)
    preds = load_jsonl_map(p_file)
    todo_gen = [c for c in cids if c not in preds]
    mtag = model_tag(model)
    max_toks_default = 1536 if model == MODEL_GLM else 1024

    def _run_gen(cid: int) -> dict:
        rt = get_runtime(cid)
        t_vecs = turn_vecs_global[case_gids[cid]]

        def _llm(stage_tag: str, msgs: list[dict], val, _mt: int) -> dict:
            ch = sha256_str(json.dumps(msgs, ensure_ascii=False))[:14]
            cpath = CALLS_DIR / "gen" / f"{mtag}_{ARM_NAME}" / f"plus_{cid}_{stage_tag}_{ch}.json"
            return call_chat_cached(
                msgs,
                model=model,
                phase=f"gen_{phase}",
                ledger=ledger,
                max_tokens=max_toks_default,
                json_object=True,
                is_judge=False,
                validator=val,
                cache_path=cpath,
            )

        rec = run_iter_dense_probe(rt, t_vecs, qcache, _llm, phase=phase)
        rec["answer_model"] = model
        assert rec["reply_words"] <= C.MAX_REPLY_WORDS, f"Reply exceeded 60 words on cid={cid}"
        assert rec["reply_sentences"] <= C.MAX_REPLY_SENTENCES, f"Reply exceeded 3 sentences on cid={cid}"
        assert not C._CITATION_TAG_RE.search(rec["answer"]), f"Citation tag leaked on cid={cid}"
        append_jsonl(p_file, rec)
        return rec

    print(
        f"[{phase}][{model}][{ARM_NAME}] gen: {sum(c in preds for c in cids)}/{len(cids)} cached, "
        f"{len(todo_gen)} pending | settled=${ledger.settled():.4f}",
        flush=True,
    )
    errs = 0
    if todo_gen:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_gen, c): c for c in todo_gen}
            for i, f in enumerate(as_completed(futs), 1):
                cid = futs[f]
                try:
                    preds[cid] = f.result()
                except (C.DryRunError, C.BudgetStop, C.DisallowedModelError, C.ModelPinError):
                    raise
                except Exception as exc:  # noqa: BLE001
                    errs += 1
                    print(f"  [{phase}] GEN ERR cid={cid}: {exc}", flush=True)
                if i % 25 == 0 or i == len(todo_gen):
                    el = time.perf_counter() - t0
                    print(
                        f"  [{phase}] gen {i}/{len(todo_gen)} ({el:.1f}s) | settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    if errs:
        raise RuntimeError(f"Generation had {errs} errors in phase {phase}; re-run to resume cleanly.")

    grades = load_jsonl_map(g_file)
    todo_judge = [c for c in cids if c in preds and c not in grades]
    print(
        f"[{phase}][{model}][{ARM_NAME}] judge: {sum(c in grades for c in cids)}/{len(cids)} cached, "
        f"{len(todo_judge)} pending | settled=${ledger.settled():.4f}",
        flush=True,
    )
    if todo_judge:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(judge_one, model, preds[c], ledger, phase): c for c in todo_judge}
            for i, f in enumerate(as_completed(futs), 1):
                cid = futs[f]
                try:
                    g = f.result()
                    append_jsonl(g_file, g)
                    grades[cid] = g
                except (C.DryRunError, C.BudgetStop, C.DisallowedModelError, C.ModelPinError):
                    raise
                except Exception as exc:  # noqa: BLE001
                    errs += 1
                    print(f"  [{phase}] JUDGE ERR cid={cid}: {exc}", flush=True)
                if i % 25 == 0 or i == len(todo_judge):
                    el = time.perf_counter() - t0
                    print(
                        f"  [{phase}] judge {i}/{len(todo_judge)} ({el:.1f}s) | settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    if errs:
        raise RuntimeError(f"Judge had {errs} errors in phase {phase}; re-run to resume cleanly.")

    return preds, grades


# --------------------------------------------------------------------------- Phase 4: Statistical & Pareto Summary
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact(scores_a: dict[int, int], scores_b: dict[int, int]) -> dict:
    common = sorted(set(scores_a) & set(scores_b))
    b = sum(1 for c in common if scores_a[c] == 1 and scores_b[c] == 0)
    c = sum(1 for c in common if scores_a[c] == 0 and scores_b[c] == 1)
    both1 = sum(1 for k in common if scores_a[k] == 1 and scores_b[k] == 1)
    both0 = len(common) - b - c - both1
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        m = min(b, c)
        p = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(m + 1)) / (2 ** n_disc))
    return {
        "n": len(common),
        "wins_a_only": b,
        "losses_b_only": c,
        "ties_both_1": both1,
        "ties_both_0": both0,
        "w_l_t": f"{b}/{c}/{both1 + both0}",
        "p_two_sided": round(p, 8),
        "p_two_sided_sci": f"{p:.4e}",
    }


def paired_bootstrap_ci(scores_a: dict[int, int], scores_b: dict[int, int], B: int = 10_000, seed: int = 0) -> dict:
    common = sorted(set(scores_a) & set(scores_b))
    n = len(common)
    if n == 0:
        return {"n": 0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    diffs = [scores_a[c] - scores_b[c] for c in common]
    point = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return {
        "n": n,
        "B": B,
        "diff_pp": round(point, 2),
        "ci95_pp": [round(boots[int(0.025 * B)], 2), round(boots[min(B - 1, int(0.975 * B))], 2)],
    }


def compare_pair(name_a: str, scores_a: dict[int, int], name_b: str, scores_b: dict[int, int], cids: list[int]) -> dict:
    sa = {c: scores_a[c] for c in cids if c in scores_a and c in scores_b}
    sb = {c: scores_b[c] for c in cids if c in scores_a and c in scores_b}
    n = len(sa)
    ka, kb = sum(sa.values()), sum(sb.values())
    return {
        "arm_a": name_a,
        "arm_b": name_b,
        "n": n,
        "a_correct": ka,
        "a_accuracy_pct": round(100.0 * ka / n, 2) if n else 0.0,
        "b_correct": kb,
        "b_accuracy_pct": round(100.0 * kb / n, 2) if n else 0.0,
        "mcnemar": mcnemar_exact(sa, sb),
        "bootstrap_95ci": paired_bootstrap_ci(sa, sb),
    }


def percentile_sorted(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return round(float(s[0]), 2)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return round(float(s[lo] * (1.0 - frac) + s[hi] * frac), 2)


def summarize_split(
    model: str,
    split_name: str,
    cids: list[int],
    preds: dict[int, dict],
    grades: dict[int, dict],
    emb_meta: dict,
) -> dict:
    P = [preds[c] for c in cids if c in preds]
    G = [grades[c] for c in cids if c in grades]
    n = len(G)
    k = sum(int(r["score"]) for r in G)

    by_cat = {}
    for cat in CATS:
        sub = [r for r in G if r["category"] == cat]
        kc = sum(int(r["score"]) for r in sub)
        by_cat[cat] = {
            "n": len(sub),
            "correct": kc,
            "accuracy": round(kc / len(sub), 4) if sub else 0.0,
            "accuracy_pct": round(100.0 * kc / len(sub), 2) if sub else 0.0,
            "wilson95": wilson_ci(kc, len(sub)),
        }

    np_len = max(1, len(P))
    words = [int(p["reply_words"]) for p in P]
    wall_ms = [float(p.get("query_wall_ms") or 0.0) for p in P]
    tot_prompt = sum(int(p.get("prompt_tokens") or 0) for p in P)
    tot_cached = sum(int(p.get("cached_tokens") or 0) for p in P)
    tot_comp = sum(int(p.get("completion_tokens") or 0) for p in P)
    tot_q_emb_usd = sum(float(p.get("query_embed_usd") or 0.0) for p in P)
    tot_reader_usd = sum(float(p.get("reader_usd") or 0.0) for p in P)
    tot_judge_usd = sum(float(g.get("usd") or 0.0) for g in G)

    cue_read_cnt = sum(1 for p in P if p.get("cue_turn_inspected"))
    cue_surfaced_cnt = sum(1 for p in P if p.get("cue_read_or_surfaced"))
    cue_ctx_cnt = sum(1 for p in P if p.get("cue_in_ctx"))
    cue_frame_cnt = sum(1 for p in P if p.get("cue_in_frame"))
    cue_search_cnt = sum(1 for p in P if p.get("cue_in_search"))

    pareto = {
        "index_embed_usd_total": round(float(emb_meta["index_embed_usd_total"]), 6),
        "index_embed_wall_ms": round(float(emb_meta["index_embed_wall_ms"]), 2),
        "query_embed_calls_mean": round(sum(int(p.get("query_embed_calls") or 0) for p in P) / np_len, 3),
        "query_embed_strings_mean": round(sum(int(p.get("query_embed_strings") or 0) for p in P) / np_len, 3),
        "query_embed_usd_per_item": round(tot_q_emb_usd / np_len, 8),
        "reader_usd_per_item": round(tot_reader_usd / np_len, 8),
        "total_query_usd_per_item": round((tot_q_emb_usd + tot_reader_usd) / np_len, 8),
        "judge_usd_per_item": round(tot_judge_usd / max(1, n), 8),
        "prompt_tokens_mean": round(tot_prompt / np_len, 1),
        "cached_tokens_mean": round(tot_cached / np_len, 1),
        "completion_tokens_mean": round(tot_comp / np_len, 1),
        "kv_cache_pct": round(100.0 * tot_cached / max(1, tot_prompt), 2),
        "steps_mean": round(sum(int(p.get("steps") or 0) for p in P) / np_len, 3),
        "tool_calls_mean": round(sum(int(p.get("tool_calls") or 0) for p in P) / np_len, 3),
        "query_wall_ms_mean": round(statistics.mean(wall_ms), 2) if wall_ms else 0.0,
        "query_wall_ms_p50": percentile_sorted(wall_ms, 0.50),
        "query_wall_ms_p95": percentile_sorted(wall_ms, 0.95),
        "query_wall_ms": {
            "mean": round(statistics.mean(wall_ms), 2) if wall_ms else 0.0,
            "p50": percentile_sorted(wall_ms, 0.50),
            "p95": percentile_sorted(wall_ms, 0.95),
        },
    }

    return {
        "arm": ARM_NAME,
        "split": split_name,
        "model": model,
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "accuracy_pct": round(100.0 * k / n, 2) if n else 0.0,
        "wilson95": wilson_ci(k, n),
        "by_category": by_cat,
        "cue_inspected_pct": round(100.0 * cue_surfaced_cnt / np_len, 2),
        "cue_read_full_pct": round(100.0 * cue_read_cnt / np_len, 2),
        "cue_turn_inspected_rate": round(cue_read_cnt / np_len, 4),
        "cue_read_or_surfaced_rate": round(cue_surfaced_cnt / np_len, 4),
        "cue_in_ctx_rate": round(cue_ctx_cnt / np_len, 4),
        "cue_in_frame_rate": round(cue_frame_cnt / np_len, 4),
        "cue_in_search_rate": round(cue_search_cnt / np_len, 4),
        "reply_words": {
            "mean": round(statistics.mean(words), 1) if words else 0.0,
            "median": round(statistics.median(words), 1) if words else 0.0,
            "p90": sorted(words)[int(0.9 * (len(words) - 1))] if words else 0,
            "max": max(words) if words else 0,
            "over_60": sum(1 for w in words if w > C.MAX_REPLY_WORDS),
        },
        "forced_final_count": sum(1 for p in P if p.get("forced_final")),
        "parse_failures": sum(1 for p in P if not p.get("parse_ok", True)),
        "judge_parse_failures": sum(1 for g in G if not g.get("judge_parse_ok", True)),
        "usd_query_embed": round(tot_q_emb_usd, 6),
        "usd_reader": round(tot_reader_usd, 6),
        "usd_judge": round(tot_judge_usd, 6),
        "pareto_telemetry": pareto,
    }


def load_reference_scores() -> dict[str, dict[int, int]]:
    """Load read-only per-item scores for all LoCoMo-Plus baselines & SMASH arms."""
    def _from_grades(p: Path, key: str = "cid") -> dict[int, int]:
        return {cid: int(r["score"]) for cid, r in load_jsonl_map(p, key=key).items()}

    ds_tag = model_tag(MODEL_DS)
    glm_tag = model_tag(MODEL_GLM)
    hyde: dict[int, int] = {}
    for p in (C.PLUS_V2_DEV40_GRADES_PATH, C.PLUS_V2_TEST281_GRADES_PATH, C.PLUS_V2_HELDOUT80_GRADES_PATH):
        if p.exists():
            hyde.update(_from_grades(p, key="cid"))

    return {
        "ds_flat_m0_fts5_8k": _from_grades(RUN_DIR / f"grades_{ds_tag}_flat_m0_fts5_8k.jsonl"),
        "ds_step7_e2_dense_1shot": _from_grades(C.STEP7_GRADES_PATH, key="case_id"),
        "ds_12lane_hyde_plus_v2": hyde,
        "ds_smash_pull": _from_grades(RUN_DIR / f"grades_{ds_tag}_smash_pull.jsonl"),
        "ds_smash_pull_watchdog": _from_grades(RUN_DIR / f"grades_{ds_tag}_smash_pull_watchdog.jsonl"),
        "glm_flat_m0_fts5_8k": _from_grades(RUN_DIR / f"grades_{glm_tag}_flat_m0_fts5_8k.jsonl"),
        "glm_smash_pull_watchdog": _from_grades(RUN_DIR / f"grades_{glm_tag}_smash_pull_watchdog.jsonl"),
    }


def build_and_write_summary(
    splits: dict[str, list[int]],
    emb_meta: dict,
    ds_preds: dict[int, dict],
    ds_grades: dict[int, dict],
    glm_preds: dict[int, dict],
    glm_grades: dict[int, dict],
    ledger: IterDenseLedger,
) -> dict:
    ref = load_reference_scores()
    ds_scores = {c: int(r["score"]) for c, r in ds_grades.items()}
    glm_scores = {c: int(r["score"]) for c, r in glm_grades.items()}

    ds_splits: dict[str, dict] = {}
    for sp_key, cids in (
        ("full401", splits["all401"]),
        ("dev40", splits["dev40"]),
        ("test281", splits["test281"]),
        ("heldout80", splits["heldout80"]),
    ):
        blk = summarize_split(MODEL_DS, sp_key, cids, ds_preds, ds_grades, emb_meta)
        blk["paired_comparisons"] = {
            "iter_dense_m0_vs_flat_m0_fts5_8k": compare_pair(
                "iter_dense_m0", ds_scores, "flat_m0_fts5_8k", ref["ds_flat_m0_fts5_8k"], cids
            ),
            "iter_dense_m0_vs_step7_e2_dense_1shot": compare_pair(
                "iter_dense_m0", ds_scores, "step7_e2_dense_1shot", ref["ds_step7_e2_dense_1shot"], cids
            ),
            "iter_dense_m0_vs_12lane_multi_query_hyde": compare_pair(
                "iter_dense_m0", ds_scores, "12lane_multi_query_hyde", ref["ds_12lane_hyde_plus_v2"], cids
            ),
            "smash_pull_vs_iter_dense_m0": compare_pair(
                "smash_pull", ref["ds_smash_pull"], "iter_dense_m0", ds_scores, cids
            ),
            "smash_pull_watchdog_vs_iter_dense_m0": compare_pair(
                "smash_pull_watchdog", ref["ds_smash_pull_watchdog"], "iter_dense_m0", ds_scores, cids
            ),
            "iter_dense_m0_vs_smash_pull": compare_pair(
                "iter_dense_m0", ds_scores, "smash_pull", ref["ds_smash_pull"], cids
            ),
            "iter_dense_m0_vs_smash_pull_watchdog": compare_pair(
                "iter_dense_m0", ds_scores, "smash_pull_watchdog", ref["ds_smash_pull_watchdog"], cids
            ),
        }
        ds_splits[sp_key] = blk

    held80 = splits["heldout80"]
    glm_held_blk = summarize_split(MODEL_GLM, "heldout80", held80, glm_preds, glm_grades, emb_meta)
    glm_held_blk["paired_comparisons"] = {
        "iter_dense_m0_glm_vs_flat_m0_fts5_8k_glm": compare_pair(
            "iter_dense_m0_glm", glm_scores, "flat_m0_fts5_8k_glm", ref["glm_flat_m0_fts5_8k"], held80
        ),
        "smash_pull_watchdog_glm_vs_iter_dense_m0_glm": compare_pair(
            "smash_pull_watchdog_glm", ref["glm_smash_pull_watchdog"], "iter_dense_m0_glm", glm_scores, held80
        ),
        "iter_dense_m0_glm_vs_smash_pull_watchdog_glm": compare_pair(
            "iter_dense_m0_glm", glm_scores, "smash_pull_watchdog_glm", ref["glm_smash_pull_watchdog"], held80
        ),
        "iter_dense_m0_glm_vs_12lane_multi_query_hyde_ds": compare_pair(
            "iter_dense_m0_glm", glm_scores, "12lane_multi_query_hyde_ds", ref["ds_12lane_hyde_plus_v2"], held80
        ),
        "iter_dense_m0_ds_vs_iter_dense_m0_glm": compare_pair(
            "iter_dense_m0_ds", ds_scores, "iter_dense_m0_glm", glm_scores, held80
        ),
    }

    summary = {
        "experiment": "LoCoMo-Plus Same-Backbone Iterative Dense+BM25 Hybrid Agentic RAG Baseline (iter_dense_m0, No D-Graph)",
        "version": "smash-locomo-plus-iter-dense-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_integrity_verified": True,
        "catslog_graph_main_go_sha256_ok": C.go_main_ok(),
        "experimental_design": {
            "arm": ARM_NAME,
            "d_graph_enabled": False,
            "step0_manifest": "Flat session batch manifest B1..B_N (batch_num, YYYY-MM-DD HH:MM, m_start..m_end; ZERO L2/L1 summaries or Watchdog cards)",
            "step0_question_frame": f"Top-{FRAME_TOP_K} turns by RRF (k={RRF_K}, {W_DENSE}*text-embedding-3-small cosine + {W_LEX}*SQLite FTS5 BM25/IDF, session-diversified)",
            "tools": [
                f"search_hybrid(query, queries, batch, batch_range) -> top-{SEARCH_TOP_K} RRF turns",
                f"page_turns(turn_id/turn_indices, window_bytes={C.PAGE_TURNS_BYTES})",
                f"read_batch(batch) <= {C.PAGE_TURNS_BYTES} B",
                f"scan_timeline(batch_range) <= {C.SCAN_BUDGET_BYTES} B (raw turns, no D-Graph spine)",
                f"final(concrete_detail, reply) <= {C.MAX_REPLY_WORDS} words, <= {C.MAX_REPLY_SENTENCES} sentences, 0 [m<k>] tags",
            ],
            "max_tool_rounds": C.MAX_TOOL_ROUNDS,
            "no_step0_final": True,
            "embedding_model": EMBED_MODEL,
            "embedding_price_per_1m_tokens_usd": PRICE[EMBED_MODEL]["input"],
            "primary_reader": f"{MODEL_DS} (temperature=0, reasoning_effort='low', max_tokens=1024)",
            "cross_family_reader": f"{MODEL_GLM} (temperature=0, reasoning_effort='low', max_tokens=1536)",
            "official_judge": f"{MODEL_JUDGE} (PROMPT_TEMPLATES['Cognitive'], temperature=0, max_tokens=20)",
        },
        "embedding_index_telemetry": emb_meta,
        "cue_inspection_comparison_full401_ds": {
            "flat_m0_fts5_8k_pct": 8.73,
            "iter_dense_m0_read_full_pct": ds_splits["full401"]["cue_read_full_pct"],
            "iter_dense_m0_read_or_surfaced_pct": ds_splits["full401"]["cue_inspected_pct"],
            "smash_pull_read_full_pct": 83.04,
            "smash_pull_read_or_surfaced_pct": 84.29,
            "smash_pull_watchdog_read_full_pct": 79.80,
        },
        "deepseek_flash": ds_splits,
        "glm_5_3_flash": {
            "heldout80": glm_held_blk,
        },
        "pareto_telemetry_headline": {
            "deepseek_flash_full401": ds_splits["full401"]["pareto_telemetry"],
            "glm_5_3_flash_heldout80": glm_held_blk["pareto_telemetry"],
        },
        "spend_ledger": ledger.summary(),
    }

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- $0 Offline Dry-Run Verification Suite
def run_dry_verification() -> int:
    """Verify frozen hashes, $0 dry-mode guards, dedup count, RRF hybrid loop, and reply contract with zero network calls."""
    t0 = time.perf_counter()
    verify_frozen_files_untouched()
    splits = C.load_splits()
    uniq_keys, uniq_texts, case_gids, scan_meta = scan_and_dedup_turns()

    # 1. Verify dry=True blocks live calls on both /v1/embeddings and /v1/chat/completions
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dry_led = IterDenseLedger(path=td_p / "dry.jsonl", lock_path=td_p / "dry.lock", cap=HARD_CAP_USD, dry=True)
        try:
            call_embeddings(["hello"], ledger=dry_led, phase="test_dry")
            raise AssertionError("Expected DryRunError on call_embeddings in dry mode")
        except C.DryRunError:
            pass
        try:
            call_chat_cached([{"role": "user", "content": "hi"}], model=MODEL_DS, phase="test_dry", ledger=dry_led)
            raise AssertionError("Expected DryRunError on call_chat_cached in dry mode")
        except C.DryRunError:
            pass
        assert not (td_p / "dry.jsonl").exists(), "Dry mode must not write ledger entries"

        # 2. Verify flock-safe BudgetStop enforcement
        tiny_led = IterDenseLedger(path=td_p / "tiny.jsonl", lock_path=td_p / "tiny.lock", cap=0.00001, dry=False)
        try:
            tiny_led.reserve("test_cap", MODEL_JUDGE, est_in_tokens=5000, est_out_tokens=20)
            raise AssertionError("Expected BudgetStop when exceeding cap")
        except C.BudgetStop:
            pass

        # 3. Verify No-D-Graph manifest, RRF hybrid ranking, No-Step-0-Final, tools & <=60-word reply contract offline
        rt0 = get_runtime(0)
        manifest = build_flat_batch_manifest(rt0)
        assert "topics:" not in manifest.lower(), "Flat batch manifest must not contain L2 topic keywords"
        assert "cue" not in manifest.lower(), "Flat batch manifest must not leak cue labels"

        rng = np.random.default_rng(42)
        fake_tvecs = rng.standard_normal((len(rt0.turns), EMBED_DIM)).astype(np.float32)
        fake_tvecs /= np.linalg.norm(fake_tvecs, axis=1, keepdims=True)

        fake_qcache = QueryEmbedCache(qvec_dir=None, ledger=dry_led)
        for q_seed in [rt0.q_body_only, "saying no protect time stressed overwhelm", "boundaries work schedule"]:
            qv = rng.standard_normal(EMBED_DIM).astype(np.float32)
            qv /= np.linalg.norm(qv)
            fake_qcache._save_one(sha256_str(QueryEmbedCache.norm_q(q_seed)), qv, 8.0, 8.0 * 0.02 / 1e6)

        calls_seen: list[str] = []

        def _fake_llm(stage_tag: str, msgs: list[dict], val, _mt: int) -> dict:
            calls_seen.append(stage_tag)
            if len(calls_seen) == 1:
                # Confirm validator rejects Step-0 final
                assert val('{"action": "final", "reply": "shortcut"}') == "no_step0_final"
                return {
                    "content": '{"action": "search_hybrid", "query": "saying no protect time stressed overwhelm", "queries": ["boundaries work schedule"]}',
                    "usage": {"prompt_tokens": 900, "completion_tokens": 35, "prompt_tokens_details": {"cached_tokens": 400}},
                    "usd": 0.0001,
                }
            if len(calls_seen) == 2:
                return {
                    "content": '{"action": "page_turns", "turn_id": "m1", "window_bytes": 16000}',
                    "usage": {"prompt_tokens": 1400, "completion_tokens": 25, "prompt_tokens_details": {"cached_tokens": 900}},
                    "usd": 0.00012,
                }
            return {
                "content": '{"action": "final", "concrete_detail": "learning to say no", "reply": "[m1] You worked hard on saying no earlier so you would not feel overwhelmed. Taking this pause honors that boundary."}',
                "usage": {"prompt_tokens": 1800, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 1400}},
                "usd": 0.00015,
            }

        probe_out = run_iter_dense_probe(rt0, fake_tvecs, fake_qcache, _fake_llm, phase="dry_test")
        assert "[m1]" not in probe_out["answer"], "Citation tag must be stripped"
        assert probe_out["reply_words"] <= C.MAX_REPLY_WORDS
        assert probe_out["reply_sentences"] <= C.MAX_REPLY_SENTENCES
        assert probe_out["tool_calls"] == 2
        assert probe_out["query_embed_calls"] == 2
        assert probe_out["query_embed_strings"] == 3

    verify_frozen_files_untouched()
    audit_out = {
        "mode": "dry_run_verified",
        "live_spend_usd": 0.0,
        "hard_cap_usd": HARD_CAP_USD,
        "frozen_integrity_verified": True,
        "catslog_graph_main_go_sha256_ok": C.go_main_ok(),
        "splits": {k: len(v) for k, v in splits.items()},
        "dedup_audit": scan_meta,
        "dry_contract_checks": {
            "dry_blocks_embeddings_and_chat": True,
            "flock_budget_stop_enforced": True,
            "flat_manifest_zero_dgraph_zero_leakage": True,
            "no_step0_final_enforced": True,
            "reply_contract_60w_3s_no_citations": True,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    print(json.dumps(audit_out, indent=2), flush=True)
    return 0


# --------------------------------------------------------------------------- CLI Entrypoint
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LoCoMo-Plus Iterative Dense+BM25 Hybrid Agentic RAG Baseline (iter_dense_m0)")
    ap.add_argument("--dry-run", action="store_true", help="Run $0 offline contract & deduplication audit (default when --live is omitted)")
    ap.add_argument("--live", action="store_true", help="Enable live Magpie /v1/embeddings + /v1/chat/completions calls")
    ap.add_argument("--report-only", action="store_true", help="Rebuild summary JSON strictly from cached predictions & grades ($0)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--embed-workers", type=int, default=6)
    ap.add_argument("--skip-glm", action="store_true", help="Skip GLM-5.3-Flash heldout80 cross-family run")
    args = ap.parse_args(argv)

    if args.live and args.dry_run:
        raise SystemExit("Pass either --dry-run or --live, not both.")

    if not args.live and not args.report_only:
        return run_dry_verification()

    verify_frozen_files_untouched()
    splits = C.load_splits()
    ledger = IterDenseLedger(path=LEDGER_PATH, lock_path=LOCK_PATH, cap=HARD_CAP_USD, dry=not args.live)

    # Phase 1: Deduplicated turn embeddings across all 401 cases
    turn_vecs_global, case_gids, emb_meta = build_or_load_turn_embeddings(ledger, embed_workers=args.embed_workers)
    qcache = QueryEmbedCache(qvec_dir=QVEC_DIR, ledger=ledger)

    # Phase 2: Primary reader `catsco/deepseek-flash` across all 401 probes (`full401`) + Official GPT-4o Judge
    ds_preds, ds_grades = run_model_on_split(
        MODEL_DS,
        splits["all401"],
        turn_vecs_global,
        case_gids,
        qcache,
        ledger,
        workers=args.workers,
        phase="ds_full401",
    )

    # Phase 3: Cross-family reader `zai/glm-5.3-flash` across `heldout80` (80 probes) + Official GPT-4o Judge
    if args.skip_glm:
        glm_preds = load_jsonl_map(pred_path_for(MODEL_GLM))
        glm_grades = load_jsonl_map(grade_path_for(MODEL_GLM))
    else:
        glm_preds, glm_grades = run_model_on_split(
            MODEL_GLM,
            splits["heldout80"],
            turn_vecs_global,
            case_gids,
            qcache,
            ledger,
            workers=args.workers,
            phase="glm_heldout80",
        )

    # Phase 4: Re-verify all frozen files untouched & write summary report
    verify_frozen_files_untouched()
    summary = build_and_write_summary(splits, emb_meta, ds_preds, ds_grades, glm_preds, glm_grades, ledger)

    ds401 = summary["deepseek_flash"]["full401"]
    glm80 = summary["glm_5_3_flash"]["heldout80"]
    print(
        f"\n=== DONE: LoCoMo-Plus Iterative Dense+BM25 Hybrid Agentic RAG ({ARM_NAME}) ===\n"
        f"DS-Flash full401 : {ds401['correct']}/{ds401['n']} = {ds401['accuracy_pct']:.2f}% "
        f"(Wilson95={ds401['wilson95']}, cue_read_full={ds401['cue_read_full_pct']:.2f}%, "
        f"cue_read_or_surfaced={ds401['cue_inspected_pct']:.2f}%)\n"
        f"GLM-5.3 heldout80: {glm80['correct']}/{glm80['n']} = {glm80['accuracy_pct']:.2f}% "
        f"(Wilson95={glm80['wilson95']}, cue_read_full={glm80['cue_read_full_pct']:.2f}%, "
        f"cue_read_or_surfaced={glm80['cue_inspected_pct']:.2f}%)\n"
        f"Total Settled Spend: ${summary['spend_ledger']['settled_total_usd']:.4f} / ${HARD_CAP_USD:.2f}\n"
        f"Summary written to: {SUMMARY_JSON}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
