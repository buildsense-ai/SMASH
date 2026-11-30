#!/usr/bin/env python3
"""Shared utilities for the Official OpenAI Parity + Opt A' pre-registered blind test pipeline.

STRICT rules:
- Magpie gateway at http://127.0.0.1:3425/v1 (Bearer magpie).
- Model snapshot pinning: every OpenAI call asserts body["model"] endswith the pinned snapshot id.
  ABORT on any silent substitution/fallback.
- Hard spend cap: cumulative OpenAI USD across all parity scripts (shared JSONL ledger) must stay
  under $32. Scripts call ledger.raise_if_cap() before every OpenAI call.
- OpenAI pricing (USD per 1M tokens, public official rates):
    gpt-4o-mini-2024-07-18: input 0.15, cached input 0.075, output 0.60
    gpt-4o-2024-08-06:      input 2.50, cached input 1.25, output 10.00
    text-embedding-3-small: input 0.02 (no caching)
- Non-OpenAI models (catsco/deepseek-flash, openrouter/qwen/*) are NOT counted toward the cap.
"""
from __future__ import annotations

import fcntl
import json
import pathlib
import re
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "official-parity"
BASE_URL = "http://127.0.0.1:3425/v1"

LEDGER_PATH = OUT / "openai_spend_ledger.jsonl"
CAP_USD = 32.0

PRICING = {
    # model-suffix -> (input_per_1M, cached_input_per_1M, output_per_1M)
    "gpt-4o-mini-2024-07-18": (0.15, 0.075, 0.60),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o-2024-08-06": (2.50, 1.25, 10.00),
    "gpt-4o": (2.50, 1.25, 10.00),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
}

_lock = threading.Lock()

# process-local throttle: minimum seconds between successive OpenAI API requests
_throttle_lock = threading.Lock()
_throttle_next = 0.0
THROTTLE_INTERVAL = float(__import__('os').environ.get('PARITY_THROTTLE_S', '0.25'))


def throttle():
    global _throttle_next
    if THROTTLE_INTERVAL <= 0:
        return
    with _throttle_lock:
        now = time.monotonic()
        wait = _throttle_next - now
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        _throttle_next = now + THROTTLE_INTERVAL


def retry_wait_from_error(exc) -> float | None:
    """Parse 'Please try again in Xms' / 'in X.XXXs' from OpenAI 429 bodies."""
    try:
        body = exc.read().decode('utf-8', errors='ignore') if hasattr(exc, 'read') else ''
    except Exception:
        body = ''
    import re as _re
    m = _re.search(r'try again in ([0-9.]+)ms', body)
    if m:
        return float(m.group(1)) / 1000.0
    m = _re.search(r'try again in ([0-9.]+)s', body)
    if m:
        return float(m.group(1))
    return None


def load_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def price_for(model_suffix: str) -> tuple[float, float, float]:
    for key in sorted(PRICING, key=len, reverse=True):
        if model_suffix.endswith(key) or model_suffix == key:
            return PRICING[key]
    raise KeyError(f"no pricing for model {model_suffix}")


def cost_of_usage(model_suffix: str, usage: dict) -> float:
    pin, pcache, pout = price_for(model_suffix)
    prompt = usage.get("prompt_tokens", 0) or 0
    completion = usage.get("completion_tokens", 0) or 0
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0) or 0
    uncached = max(0, prompt - cached)
    return (uncached * pin + cached * pcache + completion * pout) / 1e6


def ledger_total_usd() -> float:
    total = 0.0
    for row in load_jsonl(LEDGER_PATH):
        total += row.get("usd", 0.0)
    return total


def raise_if_cap() -> float:
    total = ledger_total_usd()
    if total >= CAP_USD:
        raise SystemExit(f"HARD SPEND CAP REACHED: ${total:.2f} >= ${CAP_USD:.2f}. Aborting cleanly.")
    return total


def record_usage(script: str, stage: str, model_field: str, usage: dict, key: str = "") -> float:
    """Append one usage row to the shared ledger (file-locked). Returns cumulative USD."""
    is_openai = model_field.startswith("openai/") or model_field.startswith("gpt-") or "embedding" in model_field
    if not is_openai:
        return ledger_total_usd()
    suffix = model_field.split("/", 1)[-1] if "/" in model_field else model_field
    usd = cost_of_usage(suffix, usage)
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": script, "stage": stage, "model": model_field, "key": key,
        "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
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
    total = ledger_total_usd()
    if total >= CAP_USD:
        raise SystemExit(f"HARD SPEND CAP EXCEEDED by this call: cumulative ${total:.2f} >= ${CAP_USD:.2f}. Aborting cleanly.")
    return total


class PinnedModelError(RuntimeError):
    pass


def assert_pinned(body: dict, expected_suffix: str, requested_model: str) -> str:
    mf = body.get("model", "") or ""
    if not mf.endswith(expected_suffix):
        raise PinnedModelError(
            f"MODEL SUBSTITUTION DETECTED: requested {requested_model!r} expecting suffix {expected_suffix!r} "
            f"but response model field is {mf!r}. ABORT."
        )
    return mf


def chat(base_url: str, model: str, messages: list[dict], *, temperature: float = 0.0,
         max_tokens: int = 512, reasoning_effort: str | None = None, timeout: int = 120,
         pinned_suffix: str | None = None, script: str = "", stage: str = "", key: str = "",
         extra: dict | None = None, retries: int = 5) -> tuple[str, dict, dict]:
    """POST /chat/completions. Returns (content, usage, body_meta).
    body_meta includes model field, system_fingerprint, created."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        throttle()
        try:
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            mf = body.get("model", "") or ""
            if pinned_suffix:
                assert_pinned(body, pinned_suffix, model)
            txt = (body["choices"][0]["message"].get("content") or "").strip()
            usage = body.get("usage") or {}
            if usage:
                record_usage(script, stage, mf, usage, key=key)
            meta = {
                "model": mf,
                "system_fingerprint": body.get("system_fingerprint"),
                "usage": usage,
            }
            return txt, usage, meta
        except PinnedModelError:
            raise
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 429:
                wait = retry_wait_from_error(exc)
                if wait is None:
                    wait = min(5 * (attempt + 1), 45)
                time.sleep(wait + 0.6)
            elif exc.code >= 500:
                time.sleep(min(2 ** attempt, 20) + 0.4)
            elif exc.code in (400, 401, 402, 403, 404):
                raise
            else:
                time.sleep(min(2 ** attempt, 16) + 0.37)
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 16) + 0.37)
    raise RuntimeError(f"chat failed after {retries} retries: {last_err}")


def embed(base_url: str, model: str, inputs: list[str], *, script: str = "", stage: str = "",
          pinned_suffix: str | None = None, timeout: int = 120, retries: int = 5) -> tuple[list[list[float]], dict]:
    """POST /embeddings for a batch. Returns (embeddings_in_order, usage_total)."""
    payload = {"model": model, "input": inputs}
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        throttle()
        try:
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/embeddings",
                data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            mf = body.get("model", "") or ""
            if pinned_suffix and not mf.endswith(pinned_suffix):
                raise PinnedModelError(f"EMBED MODEL SUBSTITUTION: got {mf!r}, want suffix {pinned_suffix!r}")
            items = sorted(body["data"], key=lambda x: x["index"])
            usage = body.get("usage") or {}
            if usage:
                record_usage(script, stage, "openai/" + mf if not mf.startswith("openai/") else mf, usage)
            return [it["embedding"] for it in items], usage
        except PinnedModelError:
            raise
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 429:
                wait = retry_wait_from_error(exc)
                if wait is None:
                    wait = min(6 * (attempt + 1), 60)
                time.sleep(wait + 0.6)
            elif exc.code in (400, 401, 402, 403, 404):
                raise
            else:
                time.sleep(min(2 ** attempt, 16) + 0.29)
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 16) + 0.29)
    raise RuntimeError(f"embed failed after {retries} retries: {last_err}")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    import math
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: b = first-only correct, c = second-only correct."""
    import math
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n))


def paired_mcnemar(scores_a: dict, scores_b: dict) -> dict:
    keys = sorted(set(scores_a) & set(scores_b))
    b = sum(1 for k in keys if scores_a[k] == 1 and scores_b[k] == 0)
    c = sum(1 for k in keys if scores_a[k] == 0 and scores_b[k] == 1)
    return {
        "n_shared": len(keys), "first_only": b, "second_only": c,
        "exact_p": mcnemar_exact_p(b, c),
        "first_acc": round(sum(scores_a[k] for k in keys) / len(keys), 4) if keys else 0.0,
        "second_acc": round(sum(scores_b[k] for k in keys) / len(keys), 4) if keys else 0.0,
    }


def cohen_kappa(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    n = len(keys)
    if n == 0:
        return {"n": 0, "agreement": 0.0, "kappa": 0.0}
    tp = sum(1 for k in keys if a[k] == 1 and b[k] == 1)
    tn = sum(1 for k in keys if a[k] == 0 and b[k] == 0)
    fp = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    fn = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kap = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    return {"n": n, "agreement": round(po, 4), "kappa": round(kap, 4), "gpt_only": fp, "qwen_only": fn}


def sha256_file(path: pathlib.Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_obj(obj) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


LME_ID_PATTERN = re.compile(r"\bgpt4_[0-9a-z]{8}(?:_abs)?\b|\b[0-9a-f]{8}(?:_abs)?\b")
