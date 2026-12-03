"""Budget-capped gateway client for AppWorld Stage 1.

Every LLM / embedding call is appended to runs/appworld-stage1/ledger.jsonl with
{model, prompt_tokens, cached_tokens, completion_tokens, cost_usd, ...}.
A cross-process file lock serialises the spend check: a call is refused (BudgetExceeded)
if cumulative spend + in-flight reserve would cross HARD_CAP.
Only catsco/deepseek-flash (LLM) and openai/text-embedding-3-small (embeddings) are allowed.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "appworld-stage1"
# Stage 1b: AW_LEDGER=ledger_iter1b.jsonl AW_HARD_CAP=2.50 gives a separate ledger with its own hard cap; the
# Stage 1 ledger (ledger.jsonl, $10 cap) is still counted so the combined spend can never pass $10 either.
STAGE1_LEDGER = RUN / "ledger.jsonl"
STAGE1_CAP = 10.00
LEDGER = RUN / os.environ.get("AW_LEDGER", "ledger.jsonl")
LOCK = RUN / ".ledger.lock"
GATEWAY = "http://127.0.0.1:3425/v1"
AUTH = "Bearer magpie"  # same gateway auth as experiments/feynman-edges/feynman_edges.py
LLM_MODEL = "catsco/deepseek-flash"
EMBED_MODEL = "openai/text-embedding-3-small"
ALLOWED = {LLM_MODEL, EMBED_MODEL}
# USD per 1M tokens; same table as experiments/feynman-edges (catsco/deepseek-flash) + cleaning-ablation (embedding)
PRICE = {LLM_MODEL: {"input": 0.15, "output": 0.6, "cache_read": 0.003},
         EMBED_MODEL: {"input": 0.02, "output": 0.0, "cache_read": 0.02}}
HARD_CAP = float(os.environ.get("AW_HARD_CAP", "10.00"))
RESERVE_PER_CALL = 0.02   # worst-case single call (<=100K prompt uncached + 4K out) => 0.0174
MAX_INFLIGHT = 16
STOP_AT = HARD_CAP - RESERVE_PER_CALL * MAX_INFLIGHT   # refuse new calls beyond $9.68


class BudgetExceeded(RuntimeError):
    pass


def cached_of(u: dict) -> int:
    return int((u.get("prompt_tokens_details") or {}).get("cached_tokens")
               or u.get("prompt_cache_hit_tokens") or 0)


def cost(model: str, u: dict | None) -> float:
    if not u:
        return 0.0
    p = PRICE[model]
    c = cached_of(u)
    return ((u.get("prompt_tokens", 0) - c) * p["input"] + c * p["cache_read"]
            + u.get("completion_tokens", 0) * p["output"]) / 1e6


def _sum(p: Path) -> float:
    if not p.exists():
        return 0.0
    return sum(json.loads(l).get("cost_usd", 0.0) for l in p.read_text().splitlines() if l.strip())


def spent() -> float:
    return _sum(LEDGER)


def combined_spent() -> float:
    return _sum(LEDGER) + (_sum(STAGE1_LEDGER) if LEDGER != STAGE1_LEDGER else 0.0)


def _locked(fn):
    RUN.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return fn()
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def check_budget() -> float:
    s, tot = _locked(lambda: (spent(), combined_spent()))
    if s >= STOP_AT:
        raise BudgetExceeded(f"cumulative spend ${s:.4f} >= stop threshold ${STOP_AT:.2f} (hard cap ${HARD_CAP:.2f}, {LEDGER.name})")
    if tot >= STAGE1_CAP - RESERVE_PER_CALL * MAX_INFLIGHT:
        raise BudgetExceeded(f"combined spend ${tot:.4f} near global ${STAGE1_CAP:.2f} cap")
    return s


def _log(rec: dict) -> None:
    def w():
        with open(LEDGER, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _locked(w)


def _post(path: str, body: dict, timeout: int = 300):
    req = urllib.request.Request(GATEWAY + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": AUTH})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:2000], time.monotonic() - t0
    except Exception as e:  # noqa: BLE001
        return 599, repr(e)[:2000], time.monotonic() - t0


def chat(messages: list[dict], tag: dict, extra: dict | None = None, max_retries: int = 6) -> dict:
    """Returns {'content', 'reasoning_content', 'usage', 'finish_reason', 'raw'}; logs every attempt that bills."""
    body = {"model": LLM_MODEL, "messages": messages, **(extra or {})}
    assert body["model"] in ALLOWED
    last = None
    for attempt in range(max_retries):
        check_budget()
        status, env, dt = _post("/chat/completions", body)
        if status == 200 and isinstance(env, dict) and env.get("choices"):
            u = env.get("usage") or {}
            c = cost(LLM_MODEL, u)
            _log({"ts": time.time(), "model": LLM_MODEL, "prompt_tokens": u.get("prompt_tokens", 0),
                  "cached_tokens": cached_of(u), "completion_tokens": u.get("completion_tokens", 0),
                  "cost_usd": round(c, 8), "latency_s": round(dt, 3), "attempt": attempt, **tag,
                  "raw_usage": u})
            msg = env["choices"][0]["message"]
            return {"content": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content") or "",
                    "usage": u, "finish_reason": env["choices"][0].get("finish_reason"), "cost_usd": c,
                    "upstream_model": env.get("model"), "latency_s": dt}
        last = (status, env)
        _log({"ts": time.time(), "model": LLM_MODEL, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
              "cost_usd": 0.0, "error": f"{status}: {str(env)[:300]}", "attempt": attempt, **tag})
        if status in (400, 401, 403, 404):
            break
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"gateway failed: {last}")


def embed(texts: list[str], tag: dict) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 64):
        batch = [t[:8000] if t.strip() else " " for t in texts[i:i + 64]]
        check_budget()
        status, env, dt = _post("/embeddings", {"model": EMBED_MODEL, "input": batch}, timeout=120)
        if status != 200:
            raise RuntimeError(f"embed failed {status}: {str(env)[:300]}")
        u = env.get("usage") or {}
        _log({"ts": time.time(), "model": EMBED_MODEL, "prompt_tokens": u.get("prompt_tokens", 0), "cached_tokens": 0,
              "completion_tokens": 0, "cost_usd": round(cost(EMBED_MODEL, u), 8), "latency_s": round(dt, 3), **tag})
        out += [d["embedding"] for d in sorted(env["data"], key=lambda d: d["index"])]
    return out
