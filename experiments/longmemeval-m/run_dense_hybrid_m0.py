#!/usr/bin/env python3
"""LongMemEval-M (~476.5 sessions, ~1.21M tokens) Same-Backbone Paid Dense-Hybrid M0 Baseline (`e2_dense_m0`).

Resolves peer-reviewer Table 5 (`tab:unified_qa_suite`) critique by evaluating the exact frozen
`LongMemEval-S` paid-embedding `Dense Hybrid M0 (16 kB)` (`e2_dense`) recipe on `LongMemEval-M` `holdout_120`:
  - Units: `run_e2_lme.build_units` turn-level M0 units (`Date`, `Prev`, `Speaker: text`, `Next`).
  - Dense leg: `openai/text-embedding-3-small` ($0.02 / 1M prompt tokens) cosine similarity,
    globally deduplicated across all 120 `holdout_120` items by label-blind content SHA-256
    (`sha256(strip_date_line(truncate_for_embed(embed_text)))`) + reusing on-disk cached
    `openai/text-embedding-3-small` unit vectors from `runs/official-parity/lme_emb_3small/*.npz`.
  - Lexical leg: `run_e2.BM25Index` (`PorterStemmer`, `k1=1.5, b=0.75`) over full unit `embed_text`.
  - Temporal leg: `run_e2_lme.date_window_probe` over exact LongMemEval-M session timestamps.
  - Fusion & Packing: `opta_packer.select_and_pack(..., budget_bytes=16384, mode="e2", neighbor_radius=1)`
    (`k_rrf=40.0`, weights `1.0` dense + `0.85` BM25 + `0.008` date probe, +/-1 same-session neighbor
    expansion, chronological packing strictly <= 16,384 UTF-8 bytes).
  - Readers:
      1. Primary: `catsco/deepseek-flash` (`temperature=0, reasoning_effort="low", max_tokens=1024`)
      2. Cross-family (if budget allows): `zai/glm-5.3-flash` (`max_tokens=1536, reasoning_effort="low"`)
  - Judge: Official `evaluate_qa.py` prompts (`lme_m_core.get_anscheck_prompt`) via pinned
    `openai/gpt-4o-2024-08-06` (`temperature=0, max_tokens=10`).

Hard boundaries:
  - Writes ONLY to:
      1. `experiments/longmemeval-m/run_dense_hybrid_m0.py`
      2. `runs/longmemeval-m/ledger_dense_m0.jsonl` and `runs/longmemeval-m/cache_dense_m0/`
      3. `experiments/longmemeval-m/reports/lme_m_dense_hybrid_summary.json`
  - Enforces hard pre-dispatch spend cap `$1.80` under `fcntl.flock`.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import collections
import concurrent.futures
import fcntl
import hashlib
import importlib
import json
import math
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import tiktoken

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

C = importlib.import_module("experiments.longmemeval-m.lme_m_core")
import opta_packer as packer  # noqa: E402
import run_e2 as e2  # noqa: E402
import run_e2_lme as lme  # noqa: E402

# --------------------------------------------------------------------------- Paths & Constants
RUN_DIR = ROOT / "runs" / "longmemeval-m"
CACHE_DIR = RUN_DIR / "cache_dense_m0"
LEDGER_PATH = RUN_DIR / "ledger_dense_m0.jsonl"
SUMMARY_PATH = HERE / "reports" / "lme_m_dense_hybrid_summary.json"

LME_S_DATA = ROOT / "runs" / "longmemeval-data" / "longmemeval_s_cleaned.json"
LME_S_EMB_DIR = ROOT / "runs" / "official-parity" / "lme_emb_3small"
LME_S_QVEC_PATH = ROOT / "runs" / "official-parity" / "lme_emb_questions" / "qvecs.npz"
LME_S_E2_DS_GRADES = ROOT / "runs" / "official-parity" / "grades_lme500_e2_ds.jsonl"
LME_S_E2_4O_GRADES = ROOT / "runs" / "official-parity" / "grades_lme500_e2_gpt4o.jsonl"

BASE_URL = "http://127.0.0.1:3425/v1"
CHAT_URL = f"{BASE_URL}/chat/completions"
EMBED_URL = f"{BASE_URL}/embeddings"
MAGPIE_AUTH = "Bearer magpie"

EMBED_MODEL = "openai/text-embedding-3-small"
EMBED_SUFFIX = "text-embedding-3-small"
EMBED_DIM = 1536

DS_MODEL = C.DS          # catsco/deepseek-flash
GLM_MODEL = C.GLM        # zai/glm-5.3-flash
JUDGE_MODEL = C.JUDGE    # openai/gpt-4o-2024-08-06
JUDGE_SUFFIX = C.JUDGE_SUFFIX

HARD_CAP_USD = 1.80
BUDGET_BYTES = 16_384
NEIGHBOR_RADIUS = 1

MAX_CHARS = int(7000 * 3.2)  # 22,400 chars (identical to step3a_lme_embed.py)
MAX_EMBED_TOKENS = 7_750     # strict token ceiling below text-embedding-3-small's 8,191 limit
EMBED_BATCH_SIZE = 128
EMBED_MAX_BATCH_TOKENS = 110_000

PRICE = {
    EMBED_MODEL: {"input": 0.02, "cache_read": 0.02, "output": 0.0},
    DS_MODEL: {"input": 0.15, "cache_read": 0.003, "output": 0.60},
    GLM_MODEL: {"input": 0.15, "cache_read": 0.03, "output": 0.50},
    JUDGE_MODEL: {"input": 2.50, "cache_read": 1.25, "output": 10.00},
}

ANSWER_SYSTEM = lme.ANSWER_SYSTEM
ENC = tiktoken.get_encoding("cl100k_base")


# --------------------------------------------------------------------------- Integrity & Formatting Helpers
def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def truncate_for_embed(text: str) -> str:
    """Identical character truncation to `step3a_lme_embed.py`, plus token guard < 8,191 tokens."""
    out = text
    if len(out) > MAX_CHARS:
        half = MAX_CHARS // 2 - 40
        out = out[:half] + "\n... [middle truncated for embedding] ...\n" + out[-half:]
    toks = ENC.encode_ordinary(out)
    if len(toks) > MAX_EMBED_TOKENS:
        mid = ENC.encode_ordinary("\n... [middle truncated for embedding] ...\n")
        keep = (MAX_EMBED_TOKENS - len(mid)) // 2
        out = ENC.decode(toks[:keep] + mid + toks[-keep:])
    return out if out.strip() else "(empty)"


def strip_date_line(et: str) -> str:
    nl = et.find("\n")
    if nl >= 0 and et.startswith("Date: "):
        return et[nl + 1 :]
    return et


def unit_body_key_and_text(u: dict) -> tuple[str, str]:
    """Return `(content_sha256_without_date, safe_embed_text_with_date)`."""
    et = truncate_for_embed(u["embed_text"])
    body = strip_date_line(et)
    return sha256_str(body), et


def verify_frozen_files_untouched() -> dict:
    freeze = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    assert C.go_main_ok(), f"catslog-graph/main.go hash mismatch: {C.go_main_sha()}"
    expected_protected = {
        HERE / "lme_m_core.py": {"158bcea37dfce6c60889ba13e1b93903839f54bbe1b74156abf1c85ecf73a0d7"},
        HERE / "lme_m_eval.py": {
            "de554505f993a2b9d660e4363bbf18f1893c2bfc5a6a05904f57adcf7fa2ceae",
            "a4b38e4ae9a86809703e517ba24005719f104174a0bde5112d3d6f931af18eae",  # post-audit ReadReceipt paging fix
        },
        HERE / "freeze.json": {"21b32534156e8293a8b65d3d22c1df4cb42988d9d877663cfbad566ab21a9a85"},
        HERE / "test_lme_m.py": {
            "b3d23393c1ffe9784d6622f570f533ae9604fd3d0265814664cdff1951b0705a",
            "573fc771b0d1d19fa05a280799186d3cec6ae9b01de3de489426ce9c467b50a9",  # clean-clone CI skip guard
        },
        HERE / "reports" / "lme_m_unified_summary.json": {"9cbb8b223b4c8078c811dd08dc071dbe3301a87d97c709942c2eb9d63922bebb"},
        HERE / "reports" / "per_item_grades.json": {"7eec8b3a8dc01f17f9b83256981ead9d83113c48e3dd5f726c7d9095ababa790"},
    }
    for p, allowed_shas in expected_protected.items():
        actual_sha = C.sha256_file(p)
        assert actual_sha in allowed_shas, f"Protected file {p.name} modified! {actual_sha} not in {allowed_shas}"
    for fname, expected_sha in freeze["data_hashes"].items():
        actual_sha = C.sha256_file(RUN_DIR / fname)
        assert actual_sha == expected_sha, f"Frozen data {fname} modified! {actual_sha} != {expected_sha}"
    return freeze


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger
class DenseLedger:
    """Flock-safe pre-dispatch reservation & settlement ledger (`runs/longmemeval-m/ledger_dense_m0.jsonl`)."""

    def __init__(self, path: Path = LEDGER_PATH, cap: float = HARD_CAP_USD, dry: bool = True):
        self.path = path
        self.cap = float(cap)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.rows: dict[str, dict] = {}
        self._off = 0
        self.halt: str | None = None
        if self.path.exists():
            self._sync()
            # Clean up any orphaned in_flight reservation from a previously killed process
            orphans = [r for r in list(self.rows.values()) if r.get("state") == "in_flight"]
            if orphans:
                with self._Flock(self.path):
                    for r in orphans:
                        self._put({**r, "status": 499, "state": "failed", "usd": 0.0})

    class _Flock:
        def __init__(self, p: Path):
            self.p = p
            self.fh = None

        def __enter__(self):
            self.p.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(str(self.p) + ".lock", "a", encoding="utf-8")
            fcntl.flock(self.fh, fcntl.LOCK_EX)

        def __exit__(self, *args):
            if self.fh is not None:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()

    def _sync(self) -> None:
        if not self.path.exists():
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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self._off = self.path.stat().st_size

    @staticmethod
    def usd_of(model: str, usage: dict | None) -> float:
        if not usage or model not in PRICE:
            return 0.0
        p = PRICE[model]
        cached = (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        prompt = int(usage.get("prompt_tokens", 0) or usage.get("total_tokens", 0) or 0)
        comp = int(usage.get("completion_tokens", 0) or 0)
        uncached = max(0, prompt - int(cached))
        return (uncached * p["input"] + int(cached) * p["cache_read"] + comp * p["output"]) / 1e6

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
        if self.dry:
            raise C.DryRunCall(f"API call blocked in dry mode: phase={phase} model={model}")
        if model not in PRICE:
            raise C.PinnedModelError(f"Disallowed model {model!r}")
        p = PRICE[model]
        res = (est_in_tokens * p["input"] + est_out_tokens * p["output"]) / 1e6
        row = {
            "id": C.sha256_hex(f"{phase}:{model}:{random.random()}:{threading.get_ident()}:{time.time()}")[:16],
            "phase": phase,
            "model": model,
            "reserve": round(res, 8),
            "t": round(time.time(), 2),
        }
        with self.cond:
            while True:
                with self._Flock(self.path):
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
                self.cond.wait(timeout=0.4)

    def settle(self, row: dict, status: int, usage: dict | None, resp_model: str = "") -> float:
        with self.cond:
            with self._Flock(self.path):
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
                self._put({**row, "status": status, "state": "failed", "usd": 0.0})
            self.cond.notify_all()
            return 0.0

    def summary(self) -> dict:
        with self.lock, self._Flock(self.path):
            self._sync()
        by_model: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, 0.0])
        by_phase: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, 0.0])
        states = collections.Counter(r.get("state", "unknown") for r in self.rows.values())
        for r in self.rows.values():
            if r.get("state") == "settled":
                u = r.get("usage") or {}
                pt = int(u.get("prompt_tokens", 0) or u.get("total_tokens", 0) or 0)
                ct = int(u.get("completion_tokens", 0) or 0)
                usd = float(r.get("usd", 0.0))
                for bucket, key in ((by_model, r["model"]), (by_phase, f"{r['phase']}|{r['model']}")):
                    bucket[key][0] += 1
                    bucket[key][1] += pt
                    bucket[key][2] += ct
                    bucket[key][3] += usd
        settled_usd = round(self.settled(), 6)
        return {
            "ledger_path": str(self.path.relative_to(ROOT)),
            "hard_cap_usd": self.cap,
            "settled_usd": round(settled_usd, 4),
            "committed_usd": round(self.committed(), 4),
            "remaining_usd": round(self.cap - settled_usd, 4),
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


# --------------------------------------------------------------------------- HTTP Helpers (Embeddings + Chat)
def _parse_retry_wait(err_text: str, hdrs=None) -> float | None:
    if hdrs is not None:
        ra = hdrs.get("Retry-After") or hdrs.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
    m = re.search(r"try again in ([0-9.]+)ms", err_text)
    if m:
        return float(m.group(1)) / 1000.0
    m = re.search(r"try again in ([0-9.]+)s", err_text)
    if m:
        return float(m.group(1))
    return None


_PACER_LOCK = threading.Lock()
_PACER_NEXT_T = 0.0
EMBED_TARGET_TPM = 950_000.0  # Smoothly pace just under OpenAI's 1,000,000 TPM limit


def _pace_embed_tokens(tokens: int) -> None:
    global _PACER_NEXT_T
    dt_need = max(0.05, float(tokens) / (EMBED_TARGET_TPM / 60.0))
    with _PACER_LOCK:
        now = time.monotonic()
        wait = _PACER_NEXT_T - now
        start_at = _PACER_NEXT_T if wait > 0 else now
        _PACER_NEXT_T = start_at + dt_need
    if wait > 0:
        time.sleep(wait)


def call_embeddings_batch(
    texts: list[str],
    est_tokens: int,
    ledger: DenseLedger,
    phase: str = "embed_units",
    retries: int = 60,
    timeout: int = 180,
) -> tuple[np.ndarray, dict, float]:
    """Call `http://127.0.0.1:3425/v1/embeddings` (`openai/text-embedding-3-small`) with token-bucket pacing & ledger."""
    payload = json.dumps({"model": EMBED_MODEL, "input": texts}).encode("utf-8")
    last_err = ""
    for attempt in range(retries):
        _pace_embed_tokens(est_tokens)
        row = ledger.reserve(phase=phase, model=EMBED_MODEL, est_in_tokens=max(1, est_tokens), est_out_tokens=0)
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
                err_body = exc.read().decode("utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                err_body = str(exc)
        except Exception as exc:  # noqa: BLE001
            status = 599
            err_body = str(exc)

        if status == 200 and isinstance(body, dict) and body.get("data"):
            resp_model = str(body.get("model") or "")
            if not resp_model.endswith(EMBED_SUFFIX):
                ledger.settle(row, 500, None)
                raise C.PinnedModelError(f"Embedding model substitution: requested {EMBED_MODEL}, got {resp_model!r}")
            usage = body.get("usage") or {}
            usd = ledger.settle(row, 200, usage, resp_model=resp_model)
            items = sorted(body["data"], key=lambda x: x["index"])
            arr = np.asarray([it["embedding"] for it in items], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            arr = arr / norms
            return arr, usage, usd

        ledger.settle(row, status, None)
        last_err = f"http_{status}:{err_body[:240]}"
        if status in (400, 401, 402, 403, 404):
            raise RuntimeError(f"Fatal HTTP error on {EMBED_MODEL}: {last_err}")
        if status == 429:
            wait = _parse_retry_wait(err_body, err_hdrs)
            if wait is None:
                wait = min(45.0, 4.0 * (attempt + 1))
            time.sleep(wait + 0.4 + random.random() * 0.6)
        else:
            time.sleep(min(25.0, 2.0**attempt) + random.random() * 0.6)

    raise RuntimeError(f"Embeddings call failed after {retries} retries: {last_err}")


def call_chat_cached(
    body: dict,
    cache_path: Path,
    ledger: DenseLedger,
    phase: str,
    validator: Callable[[str], str | None] | None = None,
    retries: int = 6,
    timeout: int = 180,
) -> dict:
    """Call `http://127.0.0.1:3425/v1/chat/completions` with disk cache and ledger accounting."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("status") == 200 and cached.get("valid", True):
            return cached

    model = str(body["model"])
    if model == DS_MODEL and body.get("temperature", 0) != 0:
        raise ValueError(f"{DS_MODEL} requires temperature=0")
    if model == GLM_MODEL and int(body.get("max_tokens") or 0) < 1024:
        raise ValueError(f"{GLM_MODEL} requires max_tokens >= 1024")
    if model == JUDGE_MODEL and (body.get("temperature") != 0 or int(body.get("max_tokens") or 0) != 10):
        raise ValueError(f"{JUDGE_MODEL} requires temperature=0, max_tokens=10")

    raw_bytes = json.dumps(body).encode("utf-8")
    est_in = math.ceil(len(raw_bytes) / 3)
    est_out = int(body.get("max_tokens") or 1024)
    last_err = ""

    for attempt in range(retries):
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
                err_body = exc.read().decode("utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                err_body = str(exc)
        except Exception as exc:  # noqa: BLE001
            status = 599
            err_body = str(exc)

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            resp_model = str(env.get("model") or "")
            if model == JUDGE_MODEL and not resp_model.endswith(JUDGE_SUFFIX):
                ledger.settle(row, 500, None)
                raise C.PinnedModelError(f"Judge model substitution: requested {model!r}, got {resp_model!r}")
            usage = env.get("usage") or {}
            usd = ledger.settle(row, 200, usage, resp_model=resp_model)
            msg = env["choices"][0].get("message") or {}
            content = (msg.get("content") or "").strip()
            v_err = validator(content) if validator else (None if content else "empty_content")
            if v_err is None or attempt == retries - 1:
                rec = {
                    "status": 200,
                    "valid": v_err is None,
                    "val_error": v_err,
                    "model": resp_model or model,
                    "content": content,
                    "usage": usage,
                    "usd": usd,
                }
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
            last_err = f"validation:{v_err}"
        else:
            ledger.settle(row, status, None)
            last_err = f"http_{status}:{err_body[:200]}"
            if status in (400, 401, 402, 403, 404):
                raise RuntimeError(f"Fatal HTTP error on {model}: {last_err}")

        if status == 429:
            wait = _parse_retry_wait(err_body, err_hdrs) or min(30.0, 3.0 * (attempt + 1))
            time.sleep(wait + 0.4 + random.random() * 0.5)
        else:
            time.sleep(min(20.0, 2.0**attempt) + random.random() * 0.5)

    raise RuntimeError(f"Chat call failed after {retries} retries ({model}): {last_err}")


# --------------------------------------------------------------------------- Phase 1: Deduplicated Embedding Index
def build_or_load_embedding_index(
    holdout_120: list[str],
    items_by_id: dict[str, dict],
    ledger: DenseLedger,
    embed_workers: int = 6,
) -> tuple[np.memmap, dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Deduplicate all M0 units across `holdout_120`, seed from `lme_emb_3small`, and embed remaining unique units."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    idx_dir = CACHE_DIR / "q_unit_idx"
    idx_dir.mkdir(parents=True, exist_ok=True)

    meta_path = CACHE_DIR / "index_meta.json"
    keys_path = CACHE_DIR / "uniq_keys.json"
    texts_path = CACHE_DIR / "pending_texts.jsonl"
    vecs_path = CACHE_DIR / "vecs_fp16.mmap"
    done_path = CACHE_DIR / "done_mask.npy"
    seed_mask_path = CACHE_DIR / "seeded_from_lme_s_mask.npy"

    t_scan0 = time.monotonic()
    if meta_path.exists() and keys_path.exists() and vecs_path.exists() and done_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        uniq_keys: list[str] = json.loads(keys_path.read_text(encoding="utf-8"))
        n_uniq = len(uniq_keys)
        key_to_gid = {k: i for i, k in enumerate(uniq_keys)}
        q_unit_idx = {qid: np.load(idx_dir / f"{qid}.npy") for qid in holdout_120}
        vecs_mm = np.memmap(vecs_path, dtype=np.float16, mode="r+", shape=(n_uniq, EMBED_DIM))
        done_mask = np.load(done_path)
        # Reconcile done_mask with valid unit-norm vectors already flushed in vecs_fp16.mmap
        recovered = 0
        for s0 in range(0, n_uniq, 16384):
            s1 = min(n_uniq, s0 + 16384)
            sub_done = done_mask[s0:s1]
            if not sub_done.all():
                norms = np.linalg.norm(vecs_mm[s0:s1].astype(np.float32), axis=1)
                valid = (norms > 0.95) & (norms < 1.05) & np.isfinite(norms)
                newly = valid & (~sub_done)
                if np.any(newly):
                    recovered += int(newly.sum())
                    done_mask[s0:s1] = sub_done | valid
        if recovered > 0:
            tmp_done = done_path.with_suffix(".tmp.npy")
            np.save(tmp_done, done_mask)
            tmp_done.replace(done_path)
            print(f"[embed-index] Recovered {recovered:,} already-embedded vectors from vecs_fp16.mmap!", flush=True)
        seeded_mask = np.load(seed_mask_path) if seed_mask_path.exists() else np.zeros(n_uniq, dtype=bool)
        print(
            f"[embed-index] Loaded existing index: total_units={meta['total_units']:,} "
            f"unique_units={n_uniq:,} done={int(done_mask.sum()):,}/{n_uniq:,}",
            flush=True,
        )
    else:
        print("[embed-index] Scanning holdout_120 haystacks & deduplicating by SHA-256...", flush=True)
        uniq_keys = []
        key_to_gid: dict[str, int] = {}
        gid_to_text: dict[int, str] = {}
        q_unit_idx: dict[str, np.ndarray] = {}
        total_units = 0
        total_chars = 0

        for qid in holdout_120:
            units = lme.build_units(items_by_id[qid])
            total_units += len(units)
            gids = np.empty(len(units), dtype=np.int32)
            for pos, u in enumerate(units):
                bkey, et = unit_body_key_and_text(u)
                total_chars += len(et)
                gid = key_to_gid.get(bkey)
                if gid is None:
                    gid = len(uniq_keys)
                    key_to_gid[bkey] = gid
                    uniq_keys.append(bkey)
                    gid_to_text[gid] = et
                gids[pos] = gid
            np.save(idx_dir / f"{qid}.npy", gids)
            q_unit_idx[qid] = gids

        n_uniq = len(uniq_keys)
        vecs_mm = np.memmap(vecs_path, dtype=np.float16, mode="w+", shape=(n_uniq, EMBED_DIM))
        done_mask = np.zeros(n_uniq, dtype=bool)
        seeded_mask = np.zeros(n_uniq, dtype=bool)

        # Seed from on-disk LongMemEval-S `openai/text-embedding-3-small` cache where available
        seeded_count = 0
        if LME_S_DATA.exists() and LME_S_EMB_DIR.exists():
            print("[embed-index] Checking on-disk LongMemEval-S `lme_emb_3small` cache for matching units...", flush=True)
            s_dataset = json.loads(LME_S_DATA.read_text(encoding="utf-8"))
            for s_case in s_dataset:
                sqid = s_case["question_id"]
                npz_p = LME_S_EMB_DIR / f"{sqid}.npz"
                if not npz_p.exists():
                    continue
                s_units = lme.build_units(s_case)
                z = np.load(npz_p)
                s_vecs = z["vecs"]
                if len(s_vecs) != len(s_units):
                    continue
                for u, vec in zip(s_units, s_vecs):
                    bkey, _ = unit_body_key_and_text(u)
                    gid = key_to_gid.get(bkey)
                    if gid is not None and not done_mask[gid]:
                        vecs_mm[gid] = vec.astype(np.float16)
                        done_mask[gid] = True
                        seeded_mask[gid] = True
                        seeded_count += 1
                        gid_to_text.pop(gid, None)

        vecs_mm.flush()
        np.save(done_path, done_mask)
        np.save(seed_mask_path, seeded_mask)
        keys_path.write_text(json.dumps(uniq_keys), encoding="utf-8")

        # Persist only uncached texts + exact cl100k_base token counts
        pending_gids = sorted(gid_to_text.keys())
        pending_texts_list = [gid_to_text[g] for g in pending_gids]
        tok_lens = [len(t) for t in ENC.encode_ordinary_batch(pending_texts_list, num_threads=8)]
        with texts_path.open("w", encoding="utf-8") as fh:
            for g, txt, tl in zip(pending_gids, pending_texts_list, tok_lens):
                fh.write(json.dumps({"gid": g, "toks": tl, "text": txt}, ensure_ascii=False) + "\n")

        pending_toks = sum(tok_lens)
        pending_chars = sum(len(t) for t in pending_texts_list)
        meta = {
            "n_questions": len(holdout_120),
            "total_units": total_units,
            "total_chars": total_chars,
            "unique_units": n_uniq,
            "dedup_ratio": round(total_units / max(1, n_uniq), 4),
            "seeded_from_lme_s_units": seeded_count,
            "initial_pending_units": len(pending_gids),
            "initial_pending_chars": pending_chars,
            "initial_pending_cl100k_tokens": pending_toks,
            "estimated_new_embed_usd": round(pending_toks * PRICE[EMBED_MODEL]["input"] / 1e6, 4),
            "scan_elapsed_s": round(time.monotonic() - t_scan0, 2),
            "embed_wall_clock_s": 0.0,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[embed-index] Audit BEFORE dispatch: total_units={total_units:,} -> unique={n_uniq:,} "
            f"(seeded_lme_s={seeded_count:,}, pending_new={len(pending_gids):,}, "
            f"exact_tokens={pending_toks:,}, est_USD=${meta['estimated_new_embed_usd']:.4f})",
            flush=True,
        )

    # Load any remaining pending rows not yet marked True in done_mask
    todo_rows: list[tuple[int, int, str]] = []
    if int(done_mask.sum()) < len(done_mask):
        if not texts_path.exists():
            raise RuntimeError(f"Missing {texts_path} while {len(done_mask) - int(done_mask.sum())} units remain pending!")
        with texts_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                gid = int(obj["gid"])
                if not done_mask[gid]:
                    todo_rows.append((gid, int(obj["toks"]), str(obj["text"])))

    if todo_rows:
        rem_toks = sum(r[1] for r in todo_rows)
        rem_usd = rem_toks * PRICE[EMBED_MODEL]["input"] / 1e6
        print(
            f"[embed-dispatch] Embedding {len(todo_rows):,} unique units "
            f"({rem_toks:,} cl100k tokens, est=${rem_usd:.4f}) with workers={embed_workers}...",
            flush=True,
        )
        # Token-aware batch packing (<= 128 items and <= 110,000 tokens per request)
        batches: list[list[tuple[int, int, str]]] = []
        cur_b: list[tuple[int, int, str]] = []
        cur_t = 0
        for item_t in todo_rows:
            if cur_b and (len(cur_b) >= EMBED_BATCH_SIZE or cur_t + item_t[1] > EMBED_MAX_BATCH_TOKENS):
                batches.append(cur_b)
                cur_b = []
                cur_t = 0
            cur_b.append(item_t)
            cur_t += item_t[1]
        if cur_b:
            batches.append(cur_b)

        t_emb0 = time.monotonic()
        mm_lock = threading.Lock()
        batches_done = 0
        units_done = 0

        def _checkpoint_progress() -> None:
            vecs_mm.flush()
            tmp_done = done_path.with_suffix(".tmp.npy")
            np.save(tmp_done, done_mask)
            tmp_done.replace(done_path)

        def _do_batch(batch_idx: int, b_items: list[tuple[int, int, str]]) -> tuple[int, int, float]:
            nonlocal batches_done, units_done
            gids_b = [x[0] for x in b_items]
            est_t = sum(x[1] for x in b_items)
            txts_b = [x[2] for x in b_items]
            arr, usage, usd = call_embeddings_batch(txts_b, est_tokens=est_t, ledger=ledger, phase="embed_units")
            with mm_lock:
                for k, g in enumerate(gids_b):
                    vecs_mm[g] = arr[k].astype(np.float16)
                    done_mask[g] = True
                batches_done += 1
                units_done += len(gids_b)
                if batches_done % 15 == 0 or batches_done == len(batches):
                    _checkpoint_progress()
                    elapsed = time.monotonic() - t_emb0
                    rate = units_done / max(0.1, elapsed)
                    print(
                        f"  [embed] batches={batches_done}/{len(batches)} units={units_done:,}/{len(todo_rows):,} "
                        f"({elapsed:.1f}s, {rate:.0f} u/s) settled=${ledger.settled():.4f}",
                        flush=True,
                    )
            return batch_idx, len(gids_b), usd

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=embed_workers) as ex:
                futs = [ex.submit(_do_batch, bi, b) for bi, b in enumerate(batches)]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        finally:
            with mm_lock:
                _checkpoint_progress()

        emb_dt = time.monotonic() - t_emb0
        meta["embed_wall_clock_s"] = round(float(meta.get("embed_wall_clock_s", 0.0)) + emb_dt, 2)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    assert bool(done_mask.all()), f"Incomplete unit embeddings: {int(done_mask.sum())}/{len(done_mask)}"

    # Question embeddings (all 120 holdout_120 questions in 1 batch, cross-checked vs lme_emb_questions/qvecs.npz)
    qvec_cache = CACHE_DIR / "qvecs_holdout120.npz"
    if qvec_cache.exists():
        qz = np.load(qvec_cache)
        qvec_map = {str(qid): qz["vecs"][i].astype(np.float32) for i, qid in enumerate(list(qz["ids"]))}
    else:
        q_texts = [truncate_for_embed(items_by_id[qid]["question"]) for qid in holdout_120]
        q_est_toks = sum(len(t) for t in ENC.encode_ordinary_batch(q_texts))
        t_q0 = time.monotonic()
        q_arr, _, _ = call_embeddings_batch(q_texts, est_tokens=q_est_toks, ledger=ledger, phase="embed_questions")
        meta["embed_questions_wall_clock_s"] = round(time.monotonic() - t_q0, 3)
        np.savez_compressed(qvec_cache, vecs=q_arr, ids=np.array(holdout_120))
        qvec_map = {qid: q_arr[i] for i, qid in enumerate(holdout_120)}
        if LME_S_QVEC_PATH.exists():
            sz = np.load(LME_S_QVEC_PATH)
            s_qmap = {str(qid): sz["vecs"][i] for i, qid in enumerate(list(sz["ids"]))}
            cos_checks = [float(qvec_map[q] @ s_qmap[q]) for q in holdout_120 if q in s_qmap]
            meta["qvec_parity_mean_cosine_vs_lme_s"] = round(sum(cos_checks) / max(1, len(cos_checks)), 6)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return vecs_mm, q_unit_idx, qvec_map, meta


# --------------------------------------------------------------------------- Phase 2: Exact E2 16 kB Retrieval & Packing
def build_or_load_contexts(
    holdout_120: list[str],
    items_by_id: dict[str, dict],
    vecs_mm: np.memmap,
    q_unit_idx: dict[str, np.ndarray],
    qvec_map: dict[str, np.ndarray],
) -> tuple[dict[str, dict], float]:
    """Run exact `opta_packer.select_and_pack(..., mode='e2', budget_bytes=16384)` for all 120 holdout questions."""
    ctx_path = CACHE_DIR / "contexts_holdout120_e2_16k.jsonl"
    existing: dict[str, dict] = {}
    if ctx_path.exists():
        for ln in ctx_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing[r["question_id"]] = r
    pending = [q for q in holdout_120 if q not in existing]
    if not pending:
        print(f"[pack-16k] Loaded {len(existing)} cached 16 kB contexts from {ctx_path.name}", flush=True)
        return existing, 0.0

    print(f"[pack-16k] Building E2 Dense-Hybrid 16 kB packs for {len(pending)} questions...", flush=True)
    t0 = time.monotonic()
    with ctx_path.open("a", encoding="utf-8") as fout:
        for idx, qid in enumerate(pending, 1):
            case = items_by_id[qid]
            units = lme.build_units(case)
            gids = q_unit_idx[qid]
            assert len(gids) == len(units), f"Unit count mismatch for {qid}: {len(gids)} != {len(units)}"
            unit_vecs = np.asarray(vecs_mm[gids], dtype=np.float32)
            norms = np.linalg.norm(unit_vecs, axis=1, keepdims=True)
            unit_vecs = unit_vecs / np.where(norms == 0, 1.0, norms)

            bm25 = e2.BM25Index([e2.tokenize(u["embed_text"]) for u in units])
            qdate = lme.parse_session_date(case["question_date"])
            ctx, _, details = packer.select_and_pack(
                case["question"],
                qvec_map[qid],
                qdate,
                units,
                unit_vecs,
                bm25,
                BUDGET_BYTES,
                mode="e2",
                trunc_bytes=1,
                hit_cap=0,
                neighbor_radius=NEIGHBOR_RADIUS,
            )
            if len(ctx.encode("utf-8")) > BUDGET_BYTES:
                lines = ctx.split("\n")
                while len("\n".join(lines).encode("utf-8")) > BUDGET_BYTES and lines:
                    lines.pop()
                ctx = "\n".join(lines)

            selected_indices = details["selected"]
            deliv_sids: list[str] = []
            seen_s: set[str] = set()
            for ui in selected_indices:
                sid = units[ui]["session_id"]
                if sid not in seen_s:
                    seen_s.add(sid)
                    deliv_sids.append(sid)
            gold_set = set(case.get("answer_session_ids") or [])
            rec = {
                "question_id": qid,
                "question_type": case["question_type"],
                "is_abs": "_abs" in qid,
                "qdate_str": qdate.strftime("%Y-%m-%d %H:%M"),
                "ctx": ctx,
                "ctx_bytes": len(ctx.encode("utf-8")),
                "n_units_total": len(units),
                "n_units_selected": len(selected_indices),
                "delivered_session_ids": deliv_sids,
                "gold_any_hit": bool(gold_set & set(deliv_sids)),
                "gold_all_hit": bool(gold_set) and (gold_set <= set(deliv_sids)),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            existing[qid] = rec
            if idx % 20 == 0 or idx == len(pending):
                print(f"  [pack-16k] {idx}/{len(pending)} ({time.monotonic() - t0:.1f}s)", flush=True)

    return existing, round(time.monotonic() - t0, 2)


# --------------------------------------------------------------------------- Phase 3 & 4: Reader + Official GPT-4o Judge
def _make_reader_body(model: str, messages: list[dict]) -> dict:
    if model == DS_MODEL:
        return {
            "model": DS_MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 1024,
            "reasoning_effort": "low",
        }
    if model == GLM_MODEL:
        return {
            "model": GLM_MODEL,
            "messages": messages,
            "max_tokens": 1536,
            "reasoning_effort": "low",
            "thinking": {"type": "enabled"},
        }
    raise ValueError(f"Unsupported reader model: {model}")


def _load_jsonl_map(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["question_id"]] = r
    return out


def run_reader_on_contexts(
    holdout_120: list[str],
    items_by_id: dict[str, dict],
    contexts: dict[str, dict],
    model: str,
    ledger: DenseLedger,
    workers: int = 12,
) -> dict[str, dict]:
    slug = "ds" if model == DS_MODEL else "glm"
    tag = f"holdout120_dense_hybrid_m0_16k_{slug}"
    pred_path = CACHE_DIR / f"preds_{tag}.jsonl"
    preds = _load_jsonl_map(pred_path)
    pending = [q for q in holdout_120 if q not in preds]
    print(f"[reader {tag}] {len(preds)} cached, {len(pending)} pending", flush=True)
    if not pending:
        return preds

    wlock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _gen_one(qid: str) -> dict:
        item = items_by_id[qid]
        c_rec = contexts[qid]
        user_msg = (
            f"Conversation history excerpts (chronological):\n{c_rec['ctx']}\n\n"
            f"---\nCurrent date: {c_rec['qdate_str']}\n"
            f"Question: {item['question']}\nAnswer:"
        )
        msgs = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        body = _make_reader_body(model, msgs)
        cp = CACHE_DIR / "calls" / tag / f"{qid}_{C.sha256_hex(json.dumps(body))[:16]}.json"
        rec = call_chat_cached(
            body,
            cache_path=cp,
            ledger=ledger,
            phase=f"reader_{slug}",
            validator=lambda c: None if c.strip() else "empty",
        )
        u = rec.get("usage") or {}
        cached_toks = (
            (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            or u.get("prompt_cache_hit_tokens")
            or 0
        )
        return {
            "question_id": qid,
            "question_type": item["question_type"],
            "is_abs": "_abs" in qid,
            "arm": "dense_hybrid_m0_16k",
            "model": model,
            "resp_model": rec.get("model", model),
            "answer": str(rec.get("content") or "").strip(),
            "ctx_bytes": c_rec["ctx_bytes"],
            "n_units_selected": c_rec["n_units_selected"],
            "delivered_session_ids": c_rec["delivered_session_ids"],
            "gold_any_hit": c_rec["gold_any_hit"],
            "gold_all_hit": c_rec["gold_all_hit"],
            "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
            "cached_tokens": int(cached_toks),
            "completion_tokens": int(u.get("completion_tokens", 0) or 0),
            "usd": round(float(rec.get("usd") or 0.0), 8),
        }

    with pred_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_gen_one, q): q for q in pending}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with wlock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                preds[rec["question_id"]] = rec
                done += 1
                if done % 20 == 0 or done == len(pending):
                    print(
                        f"  [reader {tag}] {done}/{len(pending)} ({time.monotonic() - t0:.1f}s) "
                        f"settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return preds


def judge_reader_predictions(
    holdout_120: list[str],
    items_by_id: dict[str, dict],
    preds: dict[str, dict],
    model: str,
    ledger: DenseLedger,
    workers: int = 12,
) -> dict[str, dict]:
    """Grade answers with the exact official `openai/gpt-4o-2024-08-06` judge function from `lme_m_eval.py`."""
    slug = "ds" if model == DS_MODEL else "glm"
    tag = f"holdout120_dense_hybrid_m0_16k_{slug}"
    grade_path = CACHE_DIR / f"grades_{tag}.jsonl"
    grades = _load_jsonl_map(grade_path)
    todo = [q for q in holdout_120 if q not in grades]
    print(f"[judge {tag}] {len(grades)} cached, {len(todo)} pending", flush=True)
    if not todo:
        return grades

    wlock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _judge_one(qid: str) -> dict:
        item = items_by_id[qid]
        pred_ans = str(preds[qid]["answer"])
        is_abs = "_abs" in qid
        prompt = C.get_anscheck_prompt(
            item["question_type"],
            item["question"],
            str(item["answer"]),
            pred_ans,
            abstention=is_abs,
        )
        body = {
            "model": JUDGE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 10,
        }
        cp = CACHE_DIR / "calls" / f"judge_{tag}" / f"{qid}_{C.sha256_hex(prompt)[:16]}.json"
        rec = call_chat_cached(
            body,
            cache_path=cp,
            ledger=ledger,
            phase=f"judge_{slug}",
            validator=lambda c: None if c.strip() else "empty",
        )
        raw = str(rec.get("content") or "").strip()
        label = 1 if "yes" in raw.lower() else 0
        return {
            "question_id": qid,
            "question_type": item["question_type"],
            "is_abs": is_abs,
            "raw": raw[:50],
            "score": label,
            "judge_model": rec["model"],
            "usd": round(float(rec.get("usd") or 0.0), 8),
        }

    with grade_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_judge_one, q): q for q in todo}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with wlock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                grades[rec["question_id"]] = rec
                done += 1
                if done % 30 == 0 or done == len(todo):
                    print(
                        f"  [judge {tag}] {done}/{len(todo)} ({time.monotonic() - t0:.1f}s) "
                        f"settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return grades


# --------------------------------------------------------------------------- Statistical Summary & Report Builder
def single_bootstrap_ci(scores: dict[str, int], qids: list[str], B: int = 10_000, seed: int = C.SPLIT_SEED) -> list[float]:
    vals = [float(scores[q]) for q in qids]
    n = len(vals)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    boot = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(boot[int(0.025 * B)], 4), round(boot[min(B - 1, int(0.975 * B))], 4)]


def summarize_slice(qids: list[str], preds: dict[str, dict], grades: dict[str, dict]) -> dict:
    n = len(qids)
    scores = {q: int(grades[q]["score"]) for q in qids}
    k = sum(scores.values())
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for q in qids:
        cat = "abstention" if "_abs" in q else grades[q]["question_type"]
        by_cat[cat].append(scores[q])

    cat_summary = {}
    for cat in (*C.QUESTION_TYPES, "abstention"):
        vals = by_cat.get(cat, [])
        if vals:
            ck = sum(vals)
            cn = len(vals)
            cat_summary[C.CAT_ABBREV[cat]] = {
                "category": cat,
                "k": ck,
                "n": cn,
                "acc": round(ck / cn, 4),
                "wilson95": C.wilson_ci(ck, cn),
            }

    gold_any = sum(1 for q in qids if preds[q].get("gold_any_hit"))
    gold_all = sum(1 for q in qids if preds[q].get("gold_all_hit"))
    non_abs = [q for q in qids if "_abs" not in q]
    gold_any_na = sum(1 for q in non_abs if preds[q].get("gold_any_hit"))
    gold_all_na = sum(1 for q in non_abs if preds[q].get("gold_all_hit"))

    return {
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": C.wilson_ci(k, n),
        "bootstrap95": single_bootstrap_ci(scores, qids),
        "by_category": cat_summary,
        "gold_session_any_recall": round(gold_any / n, 4) if n else 0.0,
        "gold_session_all_recall": round(gold_all / n, 4) if n else 0.0,
        "non_abs_gold_session_any_recall": round(gold_any_na / len(non_abs), 4) if non_abs else 0.0,
        "non_abs_gold_session_all_recall": round(gold_all_na / len(non_abs), 4) if non_abs else 0.0,
        "mean_ctx_bytes": round(sum(preds[q].get("ctx_bytes", 0) for q in qids) / max(1, n), 1),
        "mean_prompt_tokens": round(sum(preds[q].get("prompt_tokens", 0) for q in qids) / max(1, n), 1),
        "mean_cached_tokens": round(sum(preds[q].get("cached_tokens", 0) for q in qids) / max(1, n), 1),
        "mean_completion_tokens": round(sum(preds[q].get("completion_tokens", 0) for q in qids) / max(1, n), 1),
    }


def load_scores_jsonl(path: Path, qids: list[str]) -> dict[str, int]:
    qset = set(qids)
    out: dict[str, int] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["question_id"] in qset:
                out[r["question_id"]] = int(r["score"])
    return out


def paired_comparison(scores_a: dict[str, int], scores_b: dict[str, int]) -> dict:
    return {
        "mcnemar": C.paired_mcnemar(scores_a, scores_b),
        "bootstrap": C.paired_bootstrap_ci(scores_a, scores_b),
    }


def retention_block(m_scores: dict[str, int], s_scores: dict[str, int], qids: list[str], items_by_id: dict[str, dict]) -> dict:
    n = len(qids)
    mk = sum(m_scores[q] for q in qids)
    sk = sum(s_scores[q] for q in qids)
    m_acc = mk / n
    s_acc = sk / n
    by_cat_ret = {}
    for cat in (*C.QUESTION_TYPES, "abstention"):
        sub = [q for q in qids if (("abstention" if "_abs" in q else items_by_id[q]["question_type"]) == cat)]
        if sub:
            cs = sum(s_scores[q] for q in sub) / len(sub)
            cm = sum(m_scores[q] for q in sub) / len(sub)
            by_cat_ret[C.CAT_ABBREV[cat]] = {
                "n": len(sub),
                "lme_s_k": sum(s_scores[q] for q in sub),
                "lme_s_acc": round(cs, 4),
                "lme_m_k": sum(m_scores[q] for q in sub),
                "lme_m_acc": round(cm, 4),
                "delta_pp": round(100.0 * (cm - cs), 2),
                "retention_ratio": round(cm / cs, 4) if cs > 0 else None,
            }
    return {
        "n": n,
        "lme_s_correct": sk,
        "lme_s_acc": round(s_acc, 4),
        "lme_s_wilson95": C.wilson_ci(sk, n),
        "lme_m_correct": mk,
        "lme_m_acc": round(m_acc, 4),
        "lme_m_wilson95": C.wilson_ci(mk, n),
        "retention_ratio": round(m_acc / s_acc, 4) if s_acc > 0 else 0.0,
        "retention_pct": round(100.0 * m_acc / s_acc, 2) if s_acc > 0 else 0.0,
        "delta_pp": round(100.0 * (m_acc - s_acc), 2),
        "mcnemar_m_vs_s": C.paired_mcnemar(m_scores, s_scores),
        "bootstrap_m_vs_s": C.paired_bootstrap_ci(m_scores, s_scores),
        "by_category": by_cat_ret,
    }


def build_and_write_summary(
    splits: dict,
    items_by_id: dict[str, dict],
    emb_meta: dict,
    pack_elapsed_s: float,
    ds_preds: dict[str, dict],
    ds_grades: dict[str, dict],
    glm_preds: dict[str, dict] | None,
    glm_grades: dict[str, dict] | None,
    ledger: DenseLedger,
) -> dict:
    holdout_120 = splits["holdout_120"]
    holdout_100 = splits["holdout_100_ids"]
    holdout_ss20 = splits["holdout_ss20_ids"]

    ds_scores_120 = {q: int(ds_grades[q]["score"]) for q in holdout_120}
    ds_scores_100 = {q: ds_scores_120[q] for q in holdout_100}

    # Existing LongMemEval-M zero-embedding arms (read-only)
    flat_ds_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_flat_m0_fts5_16k_ds.jsonl", holdout_120)
    pull_ds_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_smash_pull_ds.jsonl", holdout_120)
    wd_ds_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_smash_pull_watchdog_ds.jsonl", holdout_120)

    flat_ds_100 = {q: flat_ds_120[q] for q in holdout_100}
    pull_ds_100 = {q: pull_ds_120[q] for q in holdout_100}
    wd_ds_100 = {q: wd_ds_120[q] for q in holdout_100}

    # Existing LongMemEval-S same-system `e2_dense_ds` scores (read-only)
    lme_s_e2_ds_120 = load_scores_jsonl(LME_S_E2_DS_GRADES, holdout_120)
    lme_s_e2_ds_100 = {q: lme_s_e2_ds_120[q] for q in holdout_100}

    paired_120_ds = {
        "smash_pull_vs_dense_hybrid_m0_120": paired_comparison(pull_ds_120, ds_scores_120),
        "smash_pull_watchdog_vs_dense_hybrid_m0_120": paired_comparison(wd_ds_120, ds_scores_120),
        "dense_hybrid_m0_vs_flat_m0_fts5_120": paired_comparison(ds_scores_120, flat_ds_120),
    }
    paired_100_ds = {
        "smash_pull_vs_dense_hybrid_m0_100": paired_comparison(pull_ds_100, ds_scores_100),
        "smash_pull_watchdog_vs_dense_hybrid_m0_100": paired_comparison(wd_ds_100, ds_scores_100),
        "dense_hybrid_m0_vs_flat_m0_fts5_100": paired_comparison(ds_scores_100, flat_ds_100),
    }

    same_system_retention = {
        "holdout_120_paired": retention_block(ds_scores_120, lme_s_e2_ds_120, holdout_120, items_by_id),
        "heldout_subset_100_paired": retention_block(ds_scores_100, lme_s_e2_ds_100, holdout_100, items_by_id),
        "reference_smash_pull_120_vs_lme_s_pull_120": None,
    }
    # Check if LongMemEval-S SMASH Pull grades exist for 10x comparison table
    lme_s_pull_path = ROOT / "runs" / "longmemeval-unified" / "grades_smash_pull_ds.jsonl"
    lme_s_wd_path = ROOT / "runs" / "longmemeval-unified" / "grades_smash_pull_watchdog_ds.jsonl"
    if lme_s_pull_path.exists() and lme_s_wd_path.exists():
        s_pull_120 = load_scores_jsonl(lme_s_pull_path, holdout_120)
        s_wd_120 = load_scores_jsonl(lme_s_wd_path, holdout_120)
        if len(s_pull_120) == 120 and len(s_wd_120) == 120:
            same_system_retention["reference_smash_pull_120"] = retention_block(
                pull_ds_120, s_pull_120, holdout_120, items_by_id
            )
            same_system_retention["reference_smash_pull_watchdog_120"] = retention_block(
                wd_ds_120, s_wd_120, holdout_120, items_by_id
            )

    glm_section: dict | None = None
    if glm_preds is not None and glm_grades is not None and len(glm_grades) == 120:
        glm_scores_120 = {q: int(glm_grades[q]["score"]) for q in holdout_120}
        glm_scores_100 = {q: glm_scores_120[q] for q in holdout_100}
        flat_glm_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_flat_m0_fts5_16k_glm.jsonl", holdout_120)
        wd_glm_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_smash_pull_watchdog_glm.jsonl", holdout_120)
        glm_section = {
            "model": GLM_MODEL,
            "overall_120": summarize_slice(holdout_120, glm_preds, glm_grades),
            "heldout_subset_100": summarize_slice(holdout_100, glm_preds, glm_grades),
            "unseen_single_session_20": summarize_slice(holdout_ss20, glm_preds, glm_grades),
            "paired_tests_120": {
                "smash_pull_watchdog_glm_vs_dense_hybrid_m0_glm_120": paired_comparison(wd_glm_120, glm_scores_120),
                "dense_hybrid_m0_glm_vs_flat_m0_fts5_glm_120": paired_comparison(glm_scores_120, flat_glm_120),
                "dense_hybrid_m0_ds_vs_dense_hybrid_m0_glm_120": paired_comparison(ds_scores_120, glm_scores_120),
            },
            "paired_tests_100": {
                "smash_pull_watchdog_glm_vs_dense_hybrid_m0_glm_100": paired_comparison(
                    {q: wd_glm_120[q] for q in holdout_100}, glm_scores_100
                ),
                "dense_hybrid_m0_glm_vs_flat_m0_fts5_glm_100": paired_comparison(
                    glm_scores_100, {q: flat_glm_120[q] for q in holdout_100}
                ),
            },
        }

    ledger_sum = ledger.summary()
    by_phase = ledger_sum["by_phase_model"]
    embed_ts = [
        float(r["t"])
        for r in ledger.rows.values()
        if r.get("state") == "settled" and str(r.get("phase", "")).startswith("embed_")
    ]
    embed_span_s = round((max(embed_ts) - min(embed_ts)) if len(embed_ts) >= 2 else 0.0, 2)
    embed_tokens_settled = sum(
        v["prompt_tokens"]
        for k, v in by_phase.items()
        if k.startswith("embed_") or k.startswith("probe_")
    )
    embed_usd = round(
        sum(v["usd"] for k, v in by_phase.items() if k.startswith("embed_") or k.startswith("probe_")), 6
    )
    reader_ds_usd = round(sum(v["usd"] for k, v in by_phase.items() if k.startswith("reader_ds|")), 6)
    reader_glm_usd = round(sum(v["usd"] for k, v in by_phase.items() if k.startswith("reader_glm|")), 6)
    judge_ds_usd = round(sum(v["usd"] for k, v in by_phase.items() if k.startswith("judge_ds|")), 6)
    judge_glm_usd = round(sum(v["usd"] for k, v in by_phase.items() if k.startswith("judge_glm|")), 6)

    per_item = []
    for q in holdout_120:
        row = {
            "id": q,
            "category": "abstention" if "_abs" in q else items_by_id[q]["question_type"],
            "question_type": items_by_id[q]["question_type"],
            "is_abs": "_abs" in q,
            "gold_any_hit": ds_preds[q]["gold_any_hit"],
            "gold_all_hit": ds_preds[q]["gold_all_hit"],
            "grades": {
                "lme_s_e2_dense_ds": lme_s_e2_ds_120.get(q),
                "flat_m0_fts5_16k_ds": flat_ds_120.get(q),
                "dense_hybrid_m0_16k_ds": ds_scores_120[q],
                "smash_pull_ds": pull_ds_120.get(q),
                "smash_pull_watchdog_ds": wd_ds_120.get(q),
            },
        }
        if glm_grades is not None and q in glm_grades:
            row["grades"]["dense_hybrid_m0_16k_glm"] = int(glm_grades[q]["score"])
        per_item.append(row)

    summary = {
        "experiment": "LongMemEval-M (~476.5 sessions, ~1.21M tokens) Same-Backbone Paid Dense-Hybrid M0 Baseline (e2_dense_m0)",
        "version": "smash-lme-m-dense-hybrid-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_integrity_verified": True,
        "go_main_sha256": C.go_main_sha(),
        "recipe": {
            "arm": "dense_hybrid_m0_16k (exact LongMemEval-S e2_dense parity)",
            "embedding_model": EMBED_MODEL,
            "embedding_price_per_1m_tokens_usd": 0.02,
            "lexical_index": "run_e2.BM25Index (PorterStemmer, k1=1.5, b=0.75)",
            "temporal_probe": "run_e2_lme.date_window_probe",
            "fusion": "RRF (k_rrf=40.0, weights: dense=1.0, bm25=0.85, date_probe=0.008)",
            "packing": "opta_packer.select_and_pack(mode='e2', budget_bytes=16384, neighbor_radius=1)",
            "context_budget_bytes": BUDGET_BYTES,
            "primary_reader": f"{DS_MODEL} (temperature=0, reasoning_effort='low', max_tokens=1024)",
            "cross_family_reader": f"{GLM_MODEL} (max_tokens=1536, reasoning_effort='low', thinking=enabled)"
            if glm_section
            else None,
            "official_judge": f"{JUDGE_MODEL} (official evaluate_qa.py prompts, temperature=0, max_tokens=10)",
        },
        "embedding_deduplication_and_timing": {
            **emb_meta,
            "ledger_embed_span_s": embed_span_s,
            "settled_embed_prompt_tokens": embed_tokens_settled,
            "pack_16k_wall_clock_s": pack_elapsed_s,
            "new_unique_units_embedded_live": emb_meta["initial_pending_units"],
            "questions_embedded_live": len(holdout_120),
            "embedding_usd": embed_usd,
            "reader_ds_usd": reader_ds_usd,
            "judge_ds_usd": judge_ds_usd,
            "reader_glm_usd": reader_glm_usd,
            "judge_glm_usd": judge_glm_usd,
            "reader_total_usd": round(reader_ds_usd + reader_glm_usd, 6),
            "judge_total_usd": round(judge_ds_usd + judge_glm_usd, 6),
            "total_usd": ledger_sum["settled_usd"],
        },
        "deepseek_flash": {
            "model": DS_MODEL,
            "holdout_120": summarize_slice(holdout_120, ds_preds, ds_grades),
            "heldout_subset_100": summarize_slice(holdout_100, ds_preds, ds_grades),
            "unseen_single_session_20": summarize_slice(holdout_ss20, ds_preds, ds_grades),
            "paired_tests_holdout_120": paired_120_ds,
            "paired_tests_heldout_100": paired_100_ds,
        },
        "same_system_10x_scale_retention_s_to_m": same_system_retention,
        "glm53_flash_cross_family": glm_section,
        "spend_ledger": ledger_sum,
        "per_item_holdout_120": per_item,
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- CLI Entrypoint
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LongMemEval-M Paid Dense-Hybrid M0 (16 kB) Baseline Runner")
    ap.add_argument("--live", action="store_true", help="Enable live Magpie API calls (default is $0 dry audit)")
    ap.add_argument("--embed-workers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-glm", action="store_true", help="Skip optional GLM-5.3-Flash cross-family reader")
    args = ap.parse_args(argv)

    verify_frozen_files_untouched()
    splits = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    holdout_120: list[str] = splits["holdout_120"]
    items_by_id = C.load_lme_m_items()

    ledger = DenseLedger(path=LEDGER_PATH, cap=HARD_CAP_USD, dry=not args.live)

    # Phase 1: Deduplicated embeddings (works up to audit step in dry mode if no uncached calls needed, else dispatches in --live)
    vecs_mm, q_unit_idx, qvec_map, emb_meta = build_or_load_embedding_index(
        holdout_120, items_by_id, ledger, embed_workers=args.embed_workers
    )

    # Phase 2: Exact E2 16 kB context selection & packing (100% CPU, shared across DS and GLM)
    contexts, pack_dt = build_or_load_contexts(holdout_120, items_by_id, vecs_mm, q_unit_idx, qvec_map)

    # Phase 3: Primary reader (`catsco/deepseek-flash`, T=0, workers=12) + Official GPT-4o Judge
    ds_preds = run_reader_on_contexts(holdout_120, items_by_id, contexts, DS_MODEL, ledger, workers=args.workers)
    ds_grades = judge_reader_predictions(holdout_120, items_by_id, ds_preds, DS_MODEL, ledger, workers=args.workers)

    # Phase 4: Optional cross-family reader (`zai/glm-5.3-flash`) on identical 16 kB contexts if budget allows
    glm_preds: dict[str, dict] | None = None
    glm_grades: dict[str, dict] | None = None
    rem_budget = HARD_CAP_USD - ledger.settled()
    if not args.skip_glm and rem_budget >= 0.22:
        print(f"[glm-cross-family] Remaining budget ${rem_budget:.4f} >= $0.22 -> running GLM-5.3-Flash...", flush=True)
        glm_preds = run_reader_on_contexts(holdout_120, items_by_id, contexts, GLM_MODEL, ledger, workers=args.workers)
        glm_grades = judge_reader_predictions(holdout_120, items_by_id, glm_preds, GLM_MODEL, ledger, workers=args.workers)
    else:
        print(f"[glm-cross-family] Skipped (skip_glm={args.skip_glm}, remaining=${rem_budget:.4f})", flush=True)

    # Phase 5: Verify frozen files untouched and write summary JSON
    verify_frozen_files_untouched()
    summary = build_and_write_summary(
        splits, items_by_id, emb_meta, pack_dt, ds_preds, ds_grades, glm_preds, glm_grades, ledger
    )
    ds120 = summary["deepseek_flash"]["holdout_120"]
    ret120 = summary["same_system_10x_scale_retention_s_to_m"]["holdout_120_paired"]
    ret100 = summary["same_system_10x_scale_retention_s_to_m"]["heldout_subset_100_paired"]
    print(
        f"\n=== DONE: LongMemEval-M Dense Hybrid M0 (16 kB) ===\n"
        f"DS-Flash holdout_120: {ds120['correct']}/{ds120['n']} = {ds120['accuracy']*100:.2f}% "
        f"(Wilson95={ds120['wilson95']}, gold_any={ds120['gold_session_any_recall']*100:.2f}%, "
        f"gold_all={ds120['gold_session_all_recall']*100:.2f}%)\n"
        f"10x Retention (120 IDs): LME-S {ret120['lme_s_acc']*100:.2f}% -> LME-M {ret120['lme_m_acc']*100:.2f}% "
        f"(ratio={ret120['retention_ratio']:.4f}, delta={ret120['delta_pp']:+.2f} pp)\n"
        f"10x Retention (100 IDs): LME-S {ret100['lme_s_acc']*100:.2f}% -> LME-M {ret100['lme_m_acc']*100:.2f}% "
        f"(ratio={ret100['retention_ratio']:.4f}, delta={ret100['delta_pp']:+.2f} pp)\n"
        f"Total Settled Spend: ${summary['spend_ledger']['settled_usd']:.4f} / ${HARD_CAP_USD:.2f}\n"
        f"Summary written to: {SUMMARY_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
