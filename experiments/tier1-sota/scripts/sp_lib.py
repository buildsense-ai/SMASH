#!/usr/bin/env python3
"""Shared utilities for the Tier-1 SOTA push (LoCoMo-Plus, LongMemEval-S, LoCoMo).

STRICT rules (inherited from experiments/official-parity/scripts/parity_lib.py):
- Local Magpie gateway at http://127.0.0.1:3425/v1 (Bearer magpie).
- Model snapshot pinning: every OpenAI response `model` field must end with the pinned snapshot id;
  any substitution raises PinnedModelError and aborts the run.
- Every OpenAI call is recorded with exact usage-derived USD in runs/sota-push/openai_spend_ledger.jsonl.
- HARD spend cap: $38.00 across Phases 0-4. The guard aborts *before* a call once cumulative spend
  reaches CAP - SAFETY_MARGIN, so that in-flight parallel calls can never push the total above the cap.
- Public OpenAI pricing (USD per 1M tokens):
    gpt-4o-mini-2024-07-18: input 0.15, cached 0.075, output 0.60
    gpt-4o-2024-08-06:      input 2.50, cached 1.25,  output 10.00
    text-embedding-3-small: input 0.02
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import pathlib
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "sota-push"
BASE_URL = "http://127.0.0.1:3425/v1"
LEDGER_PATH = OUT / "openai_spend_ledger.jsonl"
CAP_USD = 38.00
SAFETY_MARGIN = 0.60  # max plausible in-flight spend with <=16 parallel gpt-4o calls

GPT4O = "openai/gpt-4o-2024-08-06"
GPT4O_PIN = "gpt-4o-2024-08-06"
MINI = "openai/gpt-4o-mini-2024-07-18"
MINI_PIN = "gpt-4o-mini-2024-07-18"
EMBED = "openai/text-embedding-3-small"
EMBED_PIN = "text-embedding-3-small"

PRICING = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.075, 0.60),
    "gpt-4o-2024-08-06": (2.50, 1.25, 10.00),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}

_ledger_lock = threading.Lock()
_ledger_state = {"offset": 0, "total": 0.0}


class PinnedModelError(RuntimeError):
    pass


class SpendCapError(SystemExit):
    pass


def load_jsonl(path) -> list[dict]:
    path = pathlib.Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def price_for(model_field: str) -> tuple[float, float, float]:
    suffix = model_field.split("/", 1)[-1]
    for key in sorted(PRICING, key=len, reverse=True):
        if suffix.endswith(key):
            return PRICING[key]
    raise KeyError(f"no pricing for model {model_field}")


def cost_of_usage(model_field: str, usage: dict) -> float:
    pin, pcache, pout = price_for(model_field)
    prompt = usage.get("prompt_tokens", 0) or usage.get("total_tokens", 0) or 0
    completion = usage.get("completion_tokens", 0) or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return (max(0, prompt - cached) * pin + cached * pcache + completion * pout) / 1e6


def ledger_total_usd() -> float:
    """Incremental read of the shared append-only ledger (multi-process safe)."""
    with _ledger_lock:
        if not LEDGER_PATH.exists():
            return 0.0
        with open(LEDGER_PATH, "rb") as f:
            f.seek(_ledger_state["offset"])
            chunk = f.read()
        # only consume complete lines
        end = chunk.rfind(b"\n")
        if end >= 0:
            for line in chunk[: end + 1].splitlines():
                if line.strip():
                    _ledger_state["total"] += json.loads(line).get("usd", 0.0)
            _ledger_state["offset"] += end + 1
        return _ledger_state["total"]


def raise_if_cap() -> float:
    total = ledger_total_usd()
    if total >= CAP_USD - SAFETY_MARGIN:
        raise SpendCapError(f"HARD SPEND CAP GUARD: ${total:.4f} >= ${CAP_USD - SAFETY_MARGIN:.2f} "
                            f"(cap ${CAP_USD:.2f} minus in-flight margin). Aborting cleanly.")
    return total


def record_usage(script: str, stage: str, model_field: str, usage: dict, key: str = "") -> float:
    usd = cost_of_usage(model_field, usage)
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": script, "stage": stage, "model": model_field, "key": key,
        "prompt_tokens": usage.get("prompt_tokens", 0) or usage.get("total_tokens", 0) or 0,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens", 0) or 0,
        "usd": round(usd, 8),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_PATH, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(row) + "\n")
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return usd


def _retry_wait(exc) -> float | None:
    import re
    try:
        body = exc.read().decode("utf-8", errors="ignore")
    except Exception:
        body = ""
    m = re.search(r"try again in ([0-9.]+)ms", body)
    if m:
        return float(m.group(1)) / 1000.0
    m = re.search(r"try again in ([0-9.]+)s", body)
    if m:
        return float(m.group(1))
    return None


def _post(path: str, payload: dict, timeout: int) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat(model: str, pin: str, messages: list[dict], *, max_tokens: int = 512, temperature: float = 0.0,
         json_mode: bool = False, script: str = "", stage: str = "", key: str = "",
         extra: dict | None = None, timeout: int = 150, retries: int = 12) -> tuple[str, dict, dict]:
    """Pinned chat completion. Returns (content, usage, meta). Records USD to the ledger."""
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if extra:
        payload.update(extra)
    last = None
    for attempt in range(retries):
        raise_if_cap()
        try:
            body = _post("/chat/completions", payload, timeout)
            mf = body.get("model", "") or ""
            usage = body.get("usage") or {}
            if usage:
                record_usage(script, stage, model if mf.endswith(pin) else (mf or model), usage, key)
            if not mf.endswith(pin):
                raise PinnedModelError(f"MODEL SUBSTITUTION: requested {model} got {mf!r}. ABORT.")
            choice = body["choices"][0]
            txt = (choice["message"].get("content") or "").strip()
            return txt, usage, {"model": mf, "system_fingerprint": body.get("system_fingerprint"),
                                "finish_reason": choice.get("finish_reason")}
        except (PinnedModelError, SpendCapError):
            raise
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:
                w = _retry_wait(exc)
                time.sleep((w if w is not None else min(6 * (attempt + 1), 60)) + 0.5 + (attempt % 3))
            elif exc.code in (400, 401, 402, 403, 404):
                try:
                    detail = exc.read().decode("utf-8", errors="ignore")[:500]
                except Exception:
                    detail = ""
                raise RuntimeError(f"HTTP {exc.code}: {detail}")
            else:
                time.sleep(min(2 ** attempt, 20) + 0.4)
        except Exception as exc:  # network / timeout / json
            last = exc
            time.sleep(min(2 ** attempt, 16) + 0.3)
    raise RuntimeError(f"chat failed after {retries} retries: {last}")


def embed(texts: list[str], *, script: str = "", stage: str = "", batch_size: int = 128,
          timeout: int = 120, retries: int = 6):
    """Pinned text-embedding-3-small; returns L2-normalised float32 matrix."""
    import numpy as np
    vecs: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        last = None
        for attempt in range(retries):
            raise_if_cap()
            try:
                body = _post("/embeddings", {"model": EMBED, "input": batch}, timeout)
                mf = body.get("model", "") or ""
                if not mf.endswith(EMBED_PIN):
                    raise PinnedModelError(f"EMBED SUBSTITUTION: got {mf!r}")
                usage = body.get("usage") or {}
                if usage:
                    record_usage(script, stage, EMBED, usage)
                vecs.extend(it["embedding"] for it in sorted(body["data"], key=lambda x: x["index"]))
                break
            except (PinnedModelError, SpendCapError):
                raise
            except Exception as exc:
                last = exc
                time.sleep(min(2 ** attempt, 16) + 0.3)
        else:
            raise RuntimeError(f"embed failed: {last}")
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1.0, norms)


# ---------------- statistics ----------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n))


def paired_mcnemar(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    x = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    y = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    return {"n_shared": len(keys), "first_only": x, "second_only": y, "exact_p": mcnemar_exact_p(x, y),
            "first_acc": round(sum(a[k] for k in keys) / len(keys), 4) if keys else 0.0,
            "second_acc": round(sum(b[k] for k in keys) / len(keys), 4) if keys else 0.0}


def one_sample_z(k: int, n: int, p0: float) -> dict:
    """One-sample z-test of an observed proportion vs a fixed published rate p0 (one-sided upper p)."""
    p = k / n
    se = math.sqrt(p0 * (1 - p0) / n)
    z = (p - p0) / se
    p_one = 0.5 * math.erfc(z / math.sqrt(2))
    return {"k": k, "n": n, "acc": round(p, 4), "p0": p0, "z": round(z, 3), "p_one_sided": p_one}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def append_jsonl(path: pathlib.Path, rec: dict, lock: threading.Lock) -> None:
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
