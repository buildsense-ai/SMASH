"""Core runtime, zero-embedding C-native SQLite FTS5 index, Silence-by-Default
Cognitive Watchdog, and flock-safe Spend Ledger for Unified Zero-Embedding SMASH
on LoCoMo-Plus (`experiments/locomo-plus-unified/`).

Hard safety invariants:
1. ZERO embeddings: embedding API calls and `.npz` dense vector loads are blocked.
2. `LEDGER.dry` defaults to `True` (`DryRunError` on any live network attempt).
3. `CODE_CAP = 3.50` USD enforced pre-dispatch under `fcntl.flock` on
   `runs/locomo-plus-unified/ledger.jsonl`.
4. Allowed models ONLY via `http://127.0.0.1:3425/v1/chat/completions`:
   - `catsco/deepseek-flash` (input $0.15, cached $0.003, output $0.60 / 1M; temp=0)
   - `zai/glm-5.3-flash` (input $0.15, cached $0.03, output $0.50 / 1M; max_tokens>=1024)
   - `openai/gpt-4o-2024-08-06` (judge ONLY; input $2.50, cached $1.25, output $10.00 / 1M;
     temp=0, max_tokens=20; response `model` must end with `gpt-4o-2024-08-06`)
5. Zero cue-date-format leakage: all background & cue sessions normalized to
   `YYYY-MM-DD HH:MM`, sorted into uniform `B1..B_N`, with neutral `[m0]..[m_{M-1}]`
   IDs and the final trigger query excluded from M0.
6. Anti-judge-gaming reply contract: natural plain dialogue, <= 60 words, <= 3 sentences,
   at most 1 past memory reference, zero `[m<k>]` citation tags or retrieval metadata.
"""
from __future__ import annotations

import collections
from datetime import datetime
import fcntl
import functools
import hashlib
import json
import math
import random
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

try:
    from .. import read_receipt_paging as RRP
except ImportError:  # pragma: no cover - direct script execution
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from experiments import read_receipt_paging as RRP  # type: ignore[no-redef]

DATA_ORIG = ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json"
DATA_PLUS = ROOT / "runs" / "locomo-data" / "plus" / "data" / "locomo_plus.json"
BUILD_CONV_DIR = ROOT / "runs" / "locomo-data" / "plus" / "data"
PROMPT_PY = ROOT / "runs" / "locomo-data" / "plus" / "evaluation_framework" / "task_eval" / "prompt.py"

SPLIT_JSON = HERE / "plus_sota_split.json"
HELDOUT_JSON = ROOT / "artifacts" / "pledgemem-bench" / "results" / "locomo-plus" / "branch-only-80-thinking" / "heldout-ids.json"

STEP7_GRADES_PATH = ROOT / "runs" / "official-parity" / "grades_locomo_plus_401_gpt4o.jsonl"
PLUS_V2_TEST281_GRADES_PATH = ROOT / "runs" / "plus-v2" / "grades_concrete_test281.jsonl"
PLUS_V2_DEV40_GRADES_PATH = ROOT / "runs" / "plus-v2" / "grades_concrete_dev40.jsonl"
PLUS_V2_HELDOUT80_GRADES_PATH = ROOT / "runs" / "plus-v2" / "grades_concrete_heldout80.jsonl"

GO_MAIN = ROOT / "experiments" / "beam-unified" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

RUN_DIR = ROOT / "runs" / "locomo-plus-unified"
CALL_CACHE_DIR = RUN_DIR / "calls"
REPORT_DIR = HERE / "reports"

MAGPIE_URL = "http://127.0.0.1:3425/v1/chat/completions"
MAGPIE_AUTH = "Bearer magpie"
CODE_CAP = 3.50

MODEL_DS = "catsco/deepseek-flash"
MODEL_GLM = "zai/glm-5.3-flash"
MODEL_JUDGE = "openai/gpt-4o-2024-08-06"
JUDGE_PIN = "gpt-4o-2024-08-06"

ALLOWED_MODELS = frozenset({MODEL_DS, MODEL_GLM, MODEL_JUDGE})
PRICE = {
    MODEL_DS: {"input": 0.15, "cache_read": 0.003, "output": 0.60},
    MODEL_GLM: {"input": 0.15, "cache_read": 0.03, "output": 0.50},
    MODEL_JUDGE: {"input": 2.50, "cache_read": 1.25, "output": 10.00},
}

FLAT_BUDGET_BYTES = 8192
PAGE_TURNS_BYTES = 16_000
SCAN_BUDGET_BYTES = 16_000
WATCHDOG_MAX_BYTES = 400
MAX_TOOL_ROUNDS = 4
MAX_REPLY_WORDS = 60
MAX_REPLY_SENTENCES = 3

UNIT_SPLIT_RE = re.compile(r"(\d+)([A-Za-z]{1,6})\b")
_STOP = frozenset(
    "the a an and or of to in on for with my i me you your was were is are did do does what when where which who "
    "how why that this it at by from as be been have has had about any there their they we our can could should "
    "would will into than then also just more most some such only over after before during between im ive id ill "
    "youre youve youll youre thats whats hes shes theyre weve dont didnt doesnt isnt arent wasnt werent wont "
    "cant couldnt shouldnt wouldnt yeah yes oh hey well really very much like just got get going know think "
    "want see time day good great nice sure".split()
)
_TECH_2CHAR = frozenset({"ms", "ui", "ci", "cd", "db", "rl", "qa", "go", "js", "py", "ts", "io", "os", "ip", "id", "no", "tv", "dj", "uk", "us", "ai", "vr", "3d"})
_CITATION_TAG_RE = re.compile(r"\[m\d+(?:,\s*m\d+)*\]\s*")


# --------------------------------------------------------------------------- Errors & Guards
class DryRunError(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    pass


class DisallowedModelError(ValueError):
    pass


class ModelPinError(RuntimeError):
    pass


def sha256_bytes(data: bytes | str) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def go_main_ok() -> bool:
    return GO_MAIN.exists() and sha256_file(GO_MAIN) == GO_MAIN_SHA


def nb(text: str) -> int:
    return len(text.encode("utf-8"))


def clip_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    if max_bytes <= 3:
        cut = max_bytes
        while cut > 0 and (raw[cut] & 0xC0) == 0x80:
            cut -= 1
        return raw[:cut].decode("utf-8", errors="ignore")
    cut = max_bytes - 3
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8", errors="ignore") + "..."


def assert_zero_embedding_request(url: str, body: dict | None = None) -> None:
    """Hard-block any embedding endpoint, embedding model, or dense vector cache usage."""
    u = str(url or "").lower()
    if "embedding" in u or "/embeddings" in u:
        raise DisallowedModelError(f"Zero-embedding policy blocks embedding URL: {url}")
    if isinstance(body, dict):
        m = str(body.get("model") or "")
        if "embed" in m.lower() or m.endswith(".npz"):
            raise DisallowedModelError(f"Zero-embedding policy blocks embedding model: {m}")
        if m and m not in ALLOWED_MODELS:
            raise DisallowedModelError(f"Disallowed model {m!r}; allowed={sorted(ALLOWED_MODELS)}")


def load_npz_forbidden(*_args, **_kwargs):
    raise DisallowedModelError("Zero-embedding policy forbids loading .npz vector caches")


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger
class Ledger:
    """Flock-safe spend ledger enforcing CODE_CAP pre-dispatch. Defaults to dry=True."""

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529, 599)

    def __init__(
        self,
        path: Path | None = RUN_DIR / "ledger.jsonl",
        cap: float = CODE_CAP,
        price: dict[str, dict[str, float]] | None = None,
        dry: bool = True,
    ):
        self.path = Path(path) if path is not None else None
        self.cap = float(cap)
        self.price = dict(PRICE if price is None else price)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict] = {}
        self.phase = "dev40"
        self._off = 0
        if self.path is not None and self.path.exists():
            self._sync()

    def _sync(self) -> None:
        if self.path is None or not self.path.exists():
            return
        with self.path.open("rb") as fh:
            fh.seek(self._off)
            data = fh.read()
        end = data.rfind(b"\n") + 1
        for ln in data[:end].decode("utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                self.rows[r["id"]] = r
        self._off += end

    class _Flock:
        def __init__(self, p: Path | None):
            self.p = p
            self.fh = None

        def __enter__(self):
            if self.p is not None:
                self.p.parent.mkdir(parents=True, exist_ok=True)
                self.fh = open(str(self.p) + ".lock", "a", encoding="utf-8")
                fcntl.flock(self.fh, fcntl.LOCK_EX)

        def __exit__(self, *args):
            if self.fh is not None:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()

    def usd(self, model: str, usage: dict | None) -> float:
        if not usage or model not in self.price:
            return 0.0
        p = self.price[model]
        prompt = int(usage.get("prompt_tokens") or 0)
        cached = int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        completion = int(usage.get("completion_tokens") or 0)
        return (
            max(0, prompt - cached) * p["input"]
            + cached * p["cache_read"]
            + completion * p["output"]
        ) / 1e6

    def reserve_for(self, body: dict) -> float:
        assert_zero_embedding_request(MAGPIE_URL, body)
        m = body["model"]
        p = self.price[m]
        prompt_est = math.ceil(nb(json.dumps(body)) / 3)
        max_out = int(body.get("max_tokens") or 1536)
        return (prompt_est * p["input"] + max_out * p["output"]) * 1e-6

    def committed(self) -> float:
        return sum(
            r["usd"] if r["state"] == "settled" else r["reserve"]
            for r in self.rows.values()
            if r["state"] != "failed"
        )

    def settled(self, phase: str | None = None) -> float:
        return sum(
            r["usd"]
            for r in self.rows.values()
            if r["state"] == "settled" and phase in (None, r["phase"])
        )

    def refresh(self) -> None:
        with self.lock, self._Flock(self.path):
            self._sync()

    def _put(self, row: dict) -> None:
        self._sync()
        self.rows[row["id"]] = row
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self._off = self.path.stat().st_size

    def reserve(self, body: dict) -> dict:
        assert_zero_embedding_request(MAGPIE_URL, body)
        if self.dry:
            raise DryRunError(f"LLM call blocked in dry mode (model={body.get('model')}, {nb(json.dumps(body))} B)")
        res = self.reserve_for(body)
        row = {
            "id": sha256_bytes(f"{random.random()}{threading.get_ident()}{time.monotonic()}")[:16],
            "phase": self.phase,
            "model": body["model"],
            "reserve": res,
            "t": round(time.time(), 2),
        }
        with self.cond:
            while True:
                with self._Flock(self.path):
                    if self.dry:
                        raise DryRunError("LLM call blocked in dry mode")
                    self._sync()
                    if self.halt:
                        raise BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    in_flight = sum(1 for r in self.rows.values() if r["state"] == "in_flight")
                    if in_flight == 0:
                        self.halt = f"BudgetStop: committed ${cur:.4f} + reserve ${res:.4f} > cap ${self.cap:.2f}"
                        self.cond.notify_all()
                        raise BudgetStop(self.halt)
                self.cond.wait(timeout=1.0)

    def settle(self, row: dict, status: int, env: dict | None) -> float:
        with self.cond:
            with self._Flock(self.path):
                if status == 200 and isinstance(env, dict):
                    u = env.get("usage") or {}
                    cost = self.usd(row["model"], u)
                    self._put({**row, "state": "settled", "usd": round(cost, 8), "usage": u})
                    self.cond.notify_all()
                    return cost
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


LEDGER = Ledger(path=RUN_DIR / "ledger.jsonl", cap=CODE_CAP, dry=True)


def _http_post_json(url: str, body: dict, timeout: int = 90) -> tuple[int, dict | None, str]:
    assert_zero_embedding_request(url, body)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": MAGPIE_AUTH},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw), ""
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")[:500]
        except Exception:  # noqa: BLE001
            err_body = ""
        return exc.code, None, err_body
    except Exception as exc:  # noqa: BLE001
        return 599, None, str(exc)[:300]


def build_chat_body(
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    json_object: bool = True,
    is_judge: bool = False,
) -> dict:
    assert_zero_embedding_request(MAGPIE_URL, {"model": model})
    if model == MODEL_JUDGE and not is_judge:
        raise DisallowedModelError("openai/gpt-4o-2024-08-06 is restricted to official Cognitive Judge calls only")
    if is_judge and model != MODEL_JUDGE:
        raise DisallowedModelError(f"Judge calls must use {MODEL_JUDGE}, got {model}")

    if model == MODEL_JUDGE:
        return {
            "model": MODEL_JUDGE,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 20,
        }
    if model == MODEL_GLM:
        eff_max = max(1024, int(max_tokens))
        body: dict = {
            "model": MODEL_GLM,
            "messages": messages,
            "max_tokens": eff_max,
            "thinking": {"type": "enabled"},
            "reasoning_effort": "low",
        }
        if json_object:
            body["response_format"] = {"type": "json_object"}
        return body

    # catsco/deepseek-flash
    body = {
        "model": MODEL_DS,
        "messages": messages,
        "temperature": 0 if temperature is None else temperature,
        "max_tokens": max(1024, int(max_tokens)),
        "reasoning_effort": "low",
    }
    if json_object:
        body["response_format"] = {"type": "json_object"}
    return body


def call_chat(
    messages: list[dict],
    *,
    model: str,
    max_tokens: int = 1024,
    json_object: bool = True,
    validator: Callable[[str], str | None] | None = None,
    cache_path: Path | None = None,
    is_judge: bool = False,
    ledger: Ledger | None = None,
    tries: int = 6,
) -> dict:
    """Cached, flock-ledger-guarded Magpie chat call."""
    led = LEDGER if ledger is None else ledger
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
        row = led.reserve(body)
        status, env, err_body = _http_post_json(MAGPIE_URL, body, timeout=90)
        usd = led.settle(row, status, env)
        if status == 200 and isinstance(env, dict):
            resp_model = str(env.get("model") or "")
            if is_judge and not resp_model.endswith(JUDGE_PIN):
                raise ModelPinError(f"Judge model substitution: expected *{JUDGE_PIN}, got {resp_model!r}")
            choice = (env.get("choices") or [{}])[0]
            content = str((choice.get("message") or {}).get("content") or "").strip()
            v_err = validator(content) if validator else None
            if not content:
                v_err = "empty_content"
            if v_err is None:
                rec = {
                    "model": resp_model,
                    "content": content,
                    "usage": env.get("usage") or {},
                    "finish_reason": choice.get("finish_reason"),
                    "usd": round(usd, 8),
                    "valid": True,
                }
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                return {**rec, "cache_hit": False, "usd_this_call": round(usd, 8)}
            last_err = f"validator:{v_err}"
            # Retry with higher max_tokens on thinking models if content truncated due to length
            if model in (MODEL_DS, MODEL_GLM) and choice.get("finish_reason") == "length":
                body["max_tokens"] = min(4096, int(body["max_tokens"]) + 1024)
        else:
            last_err = f"http_{status}:{err_body[:160]}"
            if status in (400, 401, 402, 403, 404):
                raise RuntimeError(f"Fatal Magpie error {status}: {err_body}")
        time.sleep(min(20.0, 1.5 * (2 ** attempt)) + random.random())

    raise RuntimeError(f"call_chat failed after {tries} attempts ({model}): {last_err}")


# --------------------------------------------------------------------------- JSON & Reply Contract Helpers
def parse_json_loose(content: str):
    s = (content or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(s[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no valid JSON found in response")


def count_words(text: str) -> int:
    return len(str(text or "").split())


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if s.strip()]
    return parts if parts else ([str(text or "").strip()] if str(text or "").strip() else [])


def enforce_reply_contract(reply: str, max_words: int = MAX_REPLY_WORDS, max_sentences: int = MAX_REPLY_SENTENCES) -> str:
    """Deterministically enforce anti-judge-gaming plain dialogue contract:
    - Strip any `[m<k>]` citation tags or retrieval metadata lines.
    - Keep at most `max_sentences` sentences.
    - Deterministically guarantee `len(out.split()) <= max_words` (<= 60 words).
    """
    txt = str(reply or "").strip()
    txt = _CITATION_TAG_RE.sub("", txt)
    txt = re.sub(r"\s*\(from\s+turn\s+m?\d+[^)]*\)", "", txt, flags=re.I)
    txt = " ".join(txt.split())
    if not txt:
        return ""

    sents = split_sentences(txt)[:max_sentences]
    kept: list[str] = []
    words_used = 0
    for s in sents:
        sw = s.split()
        if words_used + len(sw) <= max_words:
            kept.append(s)
            words_used += len(sw)
        else:
            break
    if kept:
        out = " ".join(kept).strip()
    else:
        # First sentence alone exceeds max_words: trim cleanly on word boundary
        first_words = sents[0].split()[:max_words]
        out = " ".join(first_words).rstrip(",;:-")
        if out and out[-1] not in ".!?":
            out += "."
    # Final paranoid invariant check
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words]).rstrip(",;:-")
        if out and out[-1] not in ".!?":
            out += "."
    return out


# --------------------------------------------------------------------------- Data & Splits (Zero-Leakage M0)
def load_splits() -> dict[str, list[int]]:
    split_obj = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    dev40 = sorted(int(x) for x in split_obj["dev40"])
    test281 = sorted(int(x) for x in split_obj["test281"])
    heldout80 = sorted(int(x) for x in json.loads(HELDOUT_JSON.read_text(encoding="utf-8")))
    s_dev, s_test, s_held = set(dev40), set(test281), set(heldout80)
    assert len(dev40) == 40 and len(test281) == 281 and len(heldout80) == 80
    assert not (s_dev & s_test) and not (s_dev & s_held) and not (s_test & s_held)
    assert (s_dev | s_test | s_held) == set(range(401))
    return {"dev40": dev40, "test281": test281, "heldout80": heldout80, "all401": list(range(401))}


@functools.lru_cache(maxsize=1)
def load_corpus() -> dict:
    if str(BUILD_CONV_DIR) not in sys.path:
        sys.path.insert(0, str(BUILD_CONV_DIR))
    from build_conv import build_context  # noqa: E402

    orig = json.loads(DATA_ORIG.read_text(encoding="utf-8"))
    plus = json.loads(DATA_PLUS.read_text(encoding="utf-8"))
    assert len(orig) == 10 and len(plus) == 401
    cases = []
    for cid, item in enumerate(plus):
        ci = cid % len(orig)
        ctx = build_context(item, orig[ci])
        cases.append({"cid": cid, "ci": ci, "item": item, "orig": orig[ci], "ctx": ctx})
    return {"orig": orig, "plus": plus, "cases": cases}


def parse_dt_obj(s: str) -> datetime:
    s = str(s or "").strip()
    for fmt in ("%I:%M %p on %d %B, %Y", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(s)


def normalize_dt(s: str) -> str:
    return parse_dt_obj(s).strftime("%Y-%m-%d %H:%M")


# --------------------------------------------------------------------------- Tokenization & FTS5 Helpers
def _norm_u(s: str) -> str:
    ex = [f"{m.group(1)} {m.group(2)}" for m in UNIT_SPLIT_RE.finditer(s)]
    return (s + " " + " ".join(ex)) if ex else s


def _tiered_toks(query: str, max_terms: int = 24) -> list[str]:
    raw = [w for w in re.findall(r"[a-z0-9]+", _norm_u(str(query or "")).lower()) if len(w) >= 2]
    ns = list(
        dict.fromkeys(
            w for w in raw if (len(w) >= 3 or w.isdigit() or w in _TECH_2CHAR) and w not in _STOP
        )
    )
    chosen = ns[:max_terms] if ns else list(dict.fromkeys(raw))[:max_terms]
    return [w.replace('"', "") for w in chosen]


def _hit(word: str, term: str) -> bool:
    return word == term or (len(term) >= 5 and len(word) >= 5 and word[:5] == term[:5])


def center_clip(text: str, query: str, n_bytes: int) -> str:
    if n_bytes <= 0:
        return ""
    if nb(text) <= n_bytes:
        return text
    terms = _tiered_toks(query, max_terms=24)
    if not terms:
        return clip_utf8(text, n_bytes)
    anchors = []
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        w = m.group(0).lower()
        for k, t in enumerate(terms):
            if _hit(w, t):
                anchors.append((m.start(), m.end(), k))
                break
    if not anchors:
        return clip_utf8(text, n_bytes)
    best = None
    for s0, _, _ in anchors:
        lo = max(0, s0 - n_bytes // 3)
        hi = lo + n_bytes
        ks = {k for a0, a1, k in anchors if lo <= a0 and a1 <= hi}
        sc = len(ks)
        if best is None or sc > best[0]:
            best = (sc, lo)
    lo = best[1] if best else 0
    if lo > 0:
        sp = text.find(" ", lo)
        lo = sp + 1 if 0 <= sp < lo + 24 else lo
    body = text[lo:]
    pre = "..." if lo > 0 else ""
    return pre + clip_utf8(body, max(1, n_bytes - nb(pre)))


# --------------------------------------------------------------------------- Zero-Embedding Case Runtime
class CaseRuntime:
    """Per-case neutral M0 store, L2 Macro-Spine, C-native SQLite FTS5, and Pull tools."""

    def __init__(self, cid: int):
        C = load_corpus()
        case = C["cases"][cid]
        self.cid = cid
        self.category = str(case["item"].get("relation_type") or "unknown").lower()
        ctx = case["ctx"]
        conv = case["orig"]["conversation"]
        self.speaker_a = conv["speaker_a"]
        self.speaker_b = conv["speaker_b"]

        # Collect background sessions + cue session into uniform session blocks
        raw_sessions: list[dict] = []
        sess_nums = sorted(
            int(k.split("_")[1])
            for k in conv
            if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list)
        )
        for snum in sess_nums:
            dt_raw = conv.get(f"session_{snum}_date_time", "")
            dt_obj = parse_dt_obj(dt_raw)
            ndate = dt_obj.strftime("%Y-%m-%d %H:%M")
            turns_in_s = []
            for t in conv[f"session_{snum}"]:
                txt = (t.get("text") or "").strip()
                cap = (t.get("blip_caption") or "").strip()
                body = f"{txt} [Shared image: {cap}]" if cap else txt
                turns_in_s.append({"speaker": t["speaker"], "text": body, "is_cue": False})
            raw_sessions.append({"dt_obj": dt_obj, "ndate": ndate, "ord": (0, snum), "turns": turns_in_s})

        cue_dt_obj = parse_dt_obj(ctx["cue_time"])
        cue_ndate = cue_dt_obj.strftime("%Y-%m-%d %H:%M")
        cue_turns_norm = [
            {"speaker": t["speaker"], "text": (t.get("text") or "").strip(), "is_cue": True}
            for t in ctx["cue_turns"]
        ]
        raw_sessions.append({"dt_obj": cue_dt_obj, "ndate": cue_ndate, "ord": (1, 0), "turns": cue_turns_norm})

        # Sort strictly chronologically; neutral batch numbers B1..B_N and neutral turn IDs m0..m_{M-1}
        raw_sessions.sort(key=lambda s: (s["dt_obj"], s["ord"]))
        self.sessions: list[dict] = []
        self.turns: list[dict] = []
        for b_idx, sess in enumerate(raw_sessions, 1):
            t_indices: list[int] = []
            speakers_seen: list[str] = []
            for pos, t in enumerate(sess["turns"]):
                ti = len(self.turns)
                if t["speaker"] not in speakers_seen:
                    speakers_seen.append(t["speaker"])
                self.turns.append(
                    {
                        "ti": ti,
                        "tid": f"m{ti}",
                        "batch_num": b_idx,
                        "pos": pos,
                        "ndate": sess["ndate"],
                        "speaker": t["speaker"],
                        "text": t["text"],
                        "is_cue": t["is_cue"],  # Eval telemetry ONLY; never rendered!
                    }
                )
                t_indices.append(ti)
            self.sessions.append(
                {
                    "batch_num": b_idx,
                    "ndate": sess["ndate"],
                    "speakers": speakers_seen,
                    "turn_indices": t_indices,
                }
            )

        self.q_turns = ctx["query_turns"]
        self.q_text = "\n".join(f"{t['speaker']}: {t['text']}" for t in self.q_turns)
        self.q_body_only = " ".join(t["text"] for t in self.q_turns)
        self.qdate = normalize_dt(ctx["query_time"])
        self.cue_judge = "\n".join(f"{t['speaker']}：{t['text']}" for t in ctx["cue_turns"])
        self.cue_turn_indices = frozenset(t["ti"] for t in self.turns if t["is_cue"])

        # C-native SQLite FTS5 index (zero embeddings, zero pure-Python BM25)
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self._df_cache: dict[str, int] = {}
        self.db.execute(
            "CREATE VIRTUAL TABLE m0_fts USING fts5(ti UNINDEXED, b_num UNINDEXED, speaker, body, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO m0_fts (ti, b_num, speaker, body) VALUES (?, ?, ?, ?)",
            [(t["ti"], t["batch_num"], t["speaker"], _norm_u(t["text"])) for t in self.turns],
        )
        self.l2_spine = self._build_l2_macro_spine()

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> CaseRuntime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _build_l2_macro_spine(self) -> str:
        """Deterministic L2 Session Macro-Spine (B1..B_N) using TF-IDF speaker-topic keywords."""
        n_sess = max(1, len(self.sessions))
        sess_tfs: list[collections.Counter] = []
        df: collections.Counter = collections.Counter()
        for sess in self.sessions:
            tf: collections.Counter = collections.Counter()
            for ti in sess["turn_indices"]:
                toks = re.findall(r"[a-z0-9]+", _norm_u(self.turns[ti]["text"]).lower())
                for w in toks:
                    if len(w) >= 3 and not w.isdigit() and w not in _STOP:
                        tf[w] += 1
            sess_tfs.append(tf)
            for w in tf:
                df[w] += 1

        lines: list[str] = []
        for sess, tf in zip(self.sessions, sess_tfs):
            tis = sess["turn_indices"]
            t_span = f"m{tis[0]}..m{tis[-1]}" if len(tis) > 1 else (f"m{tis[0]}" if tis else "m?")
            scored = sorted(
                tf.keys(),
                key=lambda w: (-(tf[w] * math.log((n_sess + 1.0) / (df[w] + 0.5))), w),
            )[:8]
            sp = ",".join(sess["speakers"])
            lines.append(
                f"[B{sess['batch_num']}|{sess['ndate']}|{t_span}|{sp}] topics: {', '.join(scored) if scored else '-'}"
            )
        hdr = f"=== L2 SESSION MACRO-SPINE (B1..B{len(self.sessions)}; {len(self.turns)} turns total) ==="
        return hdr + "\n" + "\n".join(lines)

    # ------------------------------------------------------------------ C-Native FTS5 Ranking
    def rank_m0(
        self,
        query: str,
        batch: int | None = None,
        batch_range: tuple[int, int] | None = None,
        limit: int = 48,
    ) -> list[int]:
        toks = _tiered_toks(query, max_terms=24)
        if not toks:
            return []
        or_expr = " OR ".join(f'body : "{t}"' for t in toks)
        filter_sql = ""
        params: list = []
        if batch is not None:
            filter_sql = " AND CAST(b_num AS INT) = ?"
            params = [int(batch)]
        elif batch_range is not None:
            filter_sql = " AND CAST(b_num AS INT) BETWEEN ? AND ?"
            params = [int(batch_range[0]), int(batch_range[1])]

        pool = max(48, int(limit))
        bm25_sql = f"SELECT ti FROM m0_fts WHERE m0_fts MATCH ?{filter_sql} ORDER BY bm25(m0_fts, 0.0, 0.0, 0.5, 2.0) LIMIT {pool}"
        term_sql = f"SELECT ti FROM m0_fts WHERE m0_fts MATCH ?{filter_sql}"

        N = max(1, len(self.turns))
        idf_score: dict[int, float] = collections.defaultdict(float)
        with self.lock:
            bm25_hits = [int(r[0]) for r in self.db.execute(bm25_sql, tuple([or_expr] + params)).fetchall()]
            for t in toks:
                t_expr = f'body : "{t}"'
                rows = [int(r[0]) for r in self.db.execute(term_sql, tuple([t_expr] + params)).fetchall()]
                if t not in self._df_cache:
                    if not params:
                        self._df_cache[t] = len(rows)
                    else:
                        self._df_cache[t] = int(
                            self.db.execute("SELECT count(*) FROM m0_fts WHERE m0_fts MATCH ?", (t_expr,)).fetchone()[0]
                        )
                df = self._df_cache[t]
                if not rows:
                    continue
                w = math.log((N + 1.0) / (df + 0.5))
                for ti in rows:
                    idf_score[ti] += w

        rrf: dict[int, float] = collections.defaultdict(float)
        for r, ti in enumerate(bm25_hits):
            rrf[ti] += 1.0 / (40.0 + r + 1.0)
        for r, ti in enumerate(sorted(idf_score, key=lambda ti: (-idf_score[ti], ti))[:pool]):
            rrf[ti] += 1.0 / (40.0 + r + 1.0)
        return sorted(rrf, key=lambda ti: (-rrf[ti], -idf_score.get(ti, 0.0), ti))[: int(limit)]

    def multi_angle_rank(self, queries: list[str], limit: int = 32) -> list[int]:
        """RRF + session-diversified ranking over multiple lexical/abductive queries (0 embeddings)."""
        rrf: dict[int, float] = collections.defaultdict(float)
        for qi, q in enumerate(queries):
            w = 1.0 if qi == 0 else 0.85
            hits = self.rank_m0(q, limit=48)
            for r, ti in enumerate(hits):
                rrf[ti] += w / (40.0 + r + 1.0)
        ranked = sorted(rrf, key=lambda ti: (-rrf[ti], ti))
        # Session-diversified interleave (top 1 per session first, then remainder)
        first, rest, seen_b = [], [], set()
        for ti in ranked:
            bn = self.turns[ti]["batch_num"]
            if bn not in seen_b:
                first.append(ti)
                seen_b.add(bn)
            else:
                rest.append(ti)
        return (first + rest)[:limit]

    # ------------------------------------------------------------------ Rendering & Arm 0 Pack
    def format_turn_line(self, ti: int) -> str:
        t = self.turns[ti]
        return f"[{t['tid']}] [{t['ndate']}] {t['speaker']}: {t['text']}"

    def pack_flat_8k(self, query: str, budget_bytes: int = FLAT_BUDGET_BYTES) -> tuple[str, list[int]]:
        """Arm 0: C-native SQLite FTS5 + +/-1 same-session neighbor packing up to 8,192 B."""
        ranked = self.rank_m0(query, limit=64)
        n = len(self.turns)
        selected: set[int] = set()
        used = 0
        for idx in ranked:
            bn = self.turns[idx]["batch_num"]
            block = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and self.turns[b]["batch_num"] == bn]
            new_b = [b for b in block if b not in selected]
            if not new_b:
                continue
            add = sum(nb(self.format_turn_line(b) + "\n") for b in new_b)
            if used + add <= budget_bytes:
                selected.update(new_b)
                used += add
            elif idx not in selected:
                c = nb(self.format_turn_line(idx) + "\n")
                if used + c <= budget_bytes:
                    selected.add(idx)
                    used += c
            if budget_bytes - used < 100:
                break

        ordered = sorted(selected)
        lines: list[str] = []
        last_b = None
        for ti in ordered:
            t = self.turns[ti]
            if t["batch_num"] != last_b:
                hdr = f"=== Session B{t['batch_num']} ({t['ndate']}) ==="
                if lines:
                    hdr = "\n" + hdr
                if used + nb(hdr) + 1 <= budget_bytes:
                    lines.append(hdr)
                    used += nb(hdr) + 1
                last_b = t["batch_num"]
            ln = f"[{t['tid']}] {t['speaker']}: {t['text']}"
            # Never exceed budget_bytes
            if nb("\n".join(lines + [ln])) <= budget_bytes:
                lines.append(ln)
        ctx = "\n".join(lines)
        while nb(ctx) > budget_bytes and lines:
            lines.pop()
            ctx = "\n".join(lines)
        return ctx, ordered

    def question_frame(self, query: str, k: int = 6) -> tuple[str, list[int]]:
        hits = self.rank_m0(query, limit=k)
        blocks = []
        for ti in hits:
            t = self.turns[ti]
            blocks.append(f"[{t['tid']}|B{t['batch_num']}|{t['ndate']}] {t['speaker']}: {center_clip(t['text'], query, 260)}")
        hdr = f"=== QUESTION FRAME (top {k} M0 FTS5 turns matching trigger words; previews clipped) ==="
        return hdr + "\n" + ("\n".join(blocks) if blocks else "(no direct lexical overlap)"), hits

    # ------------------------------------------------------------------ SMASH Pull Tools
    @staticmethod
    def _parse_batch(x) -> int | None:
        if x in (None, "", 0, False):
            return None
        m = re.fullmatch(r"\s*[Bb]?(\d+)\s*", str(x))
        return int(m.group(1)) if m else None

    @staticmethod
    def _parse_batch_range(br) -> tuple[int, int] | None:
        if isinstance(br, (list, tuple)) and len(br) == 2:
            a, b = CaseRuntime._parse_batch(br[0]), CaseRuntime._parse_batch(br[1])
            if a is not None and b is not None:
                return (min(a, b), max(a, b))
        return None

    @staticmethod
    def _parse_turn_id(x) -> int | None:
        if isinstance(x, bool):
            return None
        if isinstance(x, int):
            return x
        s = str(x or "").strip().strip("[]()")
        m = re.fullmatch(r"\s*[mMtT]?(\d+)\s*", s)
        return int(m.group(1)) if m else None

    def search_m0(
        self,
        query: str | None = None,
        queries: list[str] | None = None,
        batch=None,
        batch_range=None,
    ) -> tuple[str, list[int]]:
        q_list = [str(q).strip() for q in (queries or []) if str(q).strip()]
        if query and str(query).strip():
            q_list.insert(0, str(query).strip())
        if not q_list:
            return "search_m0 error: give a non-empty query or queries list.", []
        b_one = self._parse_batch(batch)
        b_rng = self._parse_batch_range(batch_range)
        if len(q_list) == 1 or b_one is not None or b_rng is not None:
            combined_q = " ".join(q_list)
            hits = self.rank_m0(combined_q, batch=b_one, batch_range=b_rng, limit=12)
        else:
            hits = self.multi_angle_rank(q_list, limit=12)
        if not hits:
            return "search_m0: 0 matching turns. Try broader keywords or scan_timeline.", []
        q_clip = " ".join(q_list)
        out = []
        for ti in hits:
            t = self.turns[ti]
            out.append(f"[{t['tid']}|B{t['batch_num']}|{t['ndate']}] {t['speaker']}: {center_clip(t['text'], q_clip, 280)}")
        return (
            f"search_m0 top {len(hits)} (previews clipped; call read_turns to inspect full turn + context):\n"
            + "\n".join(out)
            + f"\n[SearchReceipt hits={len(hits)}]"
        ), hits

    def _render_turn_block(self, ti: int) -> str:
        t = self.turns[ti]
        return f"[Turn {t['tid']} | Session B{t['batch_num']} | {t['ndate']}]\n{t['speaker']}: {t['text']}"

    def read_turns(
        self,
        turn_indices,
        cursor: str | None = None,
        st: dict | None = None,
        include_neighbors: bool = True,
        page_bytes: int = PAGE_TURNS_BYTES,
    ) -> tuple[str, list[int]]:
        """Turn-atomic ReadReceipt paging with optional +/-1 same-session dialogue context."""
        st = st if st is not None else {}
        chunks_cache: dict[int, list[str]] = getattr(self, "_chunks", None)
        if chunks_cache is None:
            chunks_cache = {}
            self._chunks = chunks_cache
        if cursor and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "t":
            want_u = st["cursors"].pop(cursor)[1]
            bad = []
        else:
            raw_list = turn_indices if isinstance(turn_indices, list) else ([turn_indices] if turn_indices is not None else [])
            seeds, bad = [], []
            for x in raw_list:
                ti = self._parse_turn_id(x)
                if ti is not None and 0 <= ti < len(self.turns):
                    if ti not in seeds:
                        seeds.append(ti)
                else:
                    bad.append(x)
            if include_neighbors and len(seeds) <= 6:
                expanded: set[int] = set()
                for ti in seeds:
                    bn = self.turns[ti]["batch_num"]
                    for d in (-1, 0, 1):
                        cand = ti + d
                        if 0 <= cand < len(self.turns) and self.turns[cand]["batch_num"] == bn:
                            expanded.add(cand)
                want = sorted(expanded)
            else:
                want = sorted(seeds)[:200]
            want_u = [
                u
                for ti in want
                for u in RRP.turn_units(ti, self._render_turn_block(ti), chunks_cache, page_bytes)
            ]

        if not want_u:
            return f"read_turns error: give turn IDs in 0..{len(self.turns) - 1} (or a valid cursor).", []

        txt, shown = RRP.paginate_with_receipt(
            "t",
            want_u,
            lambda u: RRP.render_turn_unit(u, self._render_turn_block, chunks_cache),
            st,
            page_bytes=page_bytes,
            format_delivered=lambda u: f"m{u}",
        )
        if bad:
            txt += f"\n[invalid turn_indices ignored: {bad}]"
        return txt, RRP.whole_turns(shown)

    def scan_timeline(self, query: str | None = None, batch_range=None) -> str:
        b_rng = self._parse_batch_range(batch_range)
        sessions = [
            s for s in self.sessions
            if b_rng is None or (b_rng[0] <= s["batch_num"] <= b_rng[1])
        ]
        if not sessions:
            return f"scan_timeline: no sessions in batch_range={batch_range!r}."
        q = str(query or "").strip()
        rank_map: dict[int, int] = {}
        if q:
            for pos, ti in enumerate(self.rank_m0(q, batch_range=b_rng, limit=len(self.turns))):
                rank_map[ti] = pos
        q_per_sess = max(1, 60 // len(sessions))
        picks: list[tuple[dict, list[int]]] = []
        for s in sessions:
            tis = s["turn_indices"]
            if q:
                sel = sorted([ti for ti in tis if ti in rank_map], key=lambda ti: rank_map[ti])[:q_per_sess]
                if not sel and tis:
                    sel = [tis[0]]
                picks.append((s, sorted(sel)))
            else:
                if len(tis) <= q_per_sess:
                    picks.append((s, list(tis)))
                elif q_per_sess == 1:
                    picks.append((s, [tis[0]]))
                else:
                    idxs = sorted({round(k * (len(tis) - 1) / (q_per_sess - 1)) for k in range(q_per_sess)})
                    picks.append((s, [tis[k] for k in idxs]))

        for snip in (180, 130, 90, 60):
            lines = [f"scan_timeline ({len(sessions)} sessions, query={q!r}):"]
            for s, sel in picks:
                lines.append(f"=== Session B{s['batch_num']} ({s['ndate']}) ===")
                for ti in sel:
                    t = self.turns[ti]
                    body = center_clip(t["text"], q, snip) if q else clip_utf8(t["text"], snip)
                    lines.append(f"[{t['tid']}] {t['speaker']}: {body}")
            txt = "\n".join(lines)
            if nb(txt) <= SCAN_BUDGET_BYTES:
                return txt
        return clip_utf8("\n".join(lines), SCAN_BUDGET_BYTES)


# --------------------------------------------------------------------------- Silence-by-Default Cognitive Watchdog
WATCHDOG_ABDUCE_SYSTEM = """You are an off-loop abductive memory probe for a long-running conversation.
A speaker just said the latest line below. They may be reacting to—or acting against—a hidden motivation,
constraint, past experience, ongoing state, personal goal, or core value they disclosed in an earlier session
using COMPLETELY DIFFERENT words.
Given the L2 Session Macro-Spine and the latest line, produce 5 distinct short keyword search queries
(5-10 concrete words each, NO stopwords) covering:
1) causal (past incident, diagnosis, mistake, or event that caused this reaction)
2) state (ongoing condition, stress, constraint, or habit)
3) goal (long-term plan, boundary, or personal target it serves or conflicts with)
4) value (core belief, principle, or priority it honors or violates)
5) concrete synonyms/actions (everyday objects, people, places, feelings related to the implication)
Return ONLY JSON: {"queries": ["<q1>", "<q2>", "<q3>", "<q4>", "<q5>"]}"""

WATCHDOG_VERIFY_SYSTEM = """You are the Silence-by-Default Cognitive Watchdog.
You see the speaker's latest line and candidate verbatim turns from earlier conversation sessions.
Your job: determine whether ANY candidate turn contains a genuine, concrete past disclosure
(hidden constraint, motivation, causal experience, ongoing state, goal, or value) that explains or
contrasts with the latest line.

Strict Silence-by-Default discipline:
- Emit ONLY when a specific turn genuinely reveals an unstated cognitive connection behind the latest line.
- Stay SILENT if candidate turns are only superficial word overlaps, small talk, or unrelated events.
- If emitting, you MUST copy `quote` as an EXACT verbatim substring from that turn's message text.

Return ONLY JSON:
- If genuine cognitive link found:
  {"verdict": "EMIT", "turn_id": "m<k>", "quote": "<exact verbatim substring from turn text>", "latent_link": "<1 concise sentence explaining the hidden connection>", "do_not_confuse": "<brief warning against wrong interpretation or distractor>"}
- Otherwise:
  {"verdict": "SILENT", "reason": "<brief reason>"}"""


def _find_exact_substring(raw_text: str, quote: str) -> str | None:
    """Return exact verbatim substring of `raw_text` matching `quote`, or None if hallucinated."""
    q = str(quote or "").strip().strip('"').strip("'")
    if not q:
        return None
    # Strip accidental leading "Speaker: " prefix if model copied the line prefix
    if q in raw_text:
        return q
    if ":" in q:
        after_colon = q.split(":", 1)[1].strip()
        if after_colon and len(after_colon) >= 8 and after_colon in raw_text:
            return after_colon
    # Normalize smart quotes/whitespace ONLY to locate span, then slice exact raw_text substring
    norm_q = " ".join(q.split())
    if len(norm_q) < 6:
        return None
    words = norm_q.split()
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, raw_text)
    if m:
        return raw_text[m.start():m.end()]
    return None


def verify_and_format_watchdog_card(
    rt: CaseRuntime,
    turn_id,
    quote: str,
    latent_link: str,
    do_not_confuse: str,
    max_bytes: int = WATCHDOG_MAX_BYTES,
) -> tuple[str | None, dict]:
    """Deterministically verify verbatim quote in M0 and format `<= 400 B` Contrastive Cognitive Card."""
    ti = rt._parse_turn_id(turn_id)
    if ti is None or not (0 <= ti < len(rt.turns)):
        return None, {"rejected": "invalid_turn_id"}
    turn = rt.turns[ti]
    exact_q = _find_exact_substring(turn["text"], quote)
    if not exact_q or len(exact_q) < 6:
        return None, {"rejected": "quote_not_verbatim"}

    link_clean = " ".join(str(latent_link or "").split())
    conf_clean = " ".join(str(do_not_confuse or "").split()) or "avoid surface-level topic assumptions"
    if not link_clean:
        return None, {"rejected": "empty_latent_link"}

    prefix = f'ANCHOR: [{turn["tid"]}] ({turn["ndate"]}) | QUOTE: "'
    mid1 = '" | LATENT_LINK: '
    mid2 = " | DO_NOT_CONFUSE: "

    # Budget allocation inside <= 400 B while keeping `exact_q` an exact substring of turn["text"]
    fixed_b = nb(prefix) + nb(mid1) + nb(mid2)
    avail = max_bytes - fixed_b
    if avail < 60:
        return None, {"rejected": "budget_too_small"}

    def _trim_verbatim_words(s: str, lim_b: int) -> str:
        if nb(s) <= lim_b:
            return s
        ws = s.split()
        cur = ""
        for w in ws:
            cand = f"{cur} {w}".strip()
            if nb(cand) <= lim_b:
                cur = cand
            else:
                break
        if cur and cur in turn["text"]:
            return cur
        # Fallback: char trim inside exact substring
        for end in range(len(s), 5, -1):
            sub = s[:end].rstrip()
            if nb(sub) <= lim_b and sub in turn["text"]:
                return sub
        return ""

    q_part = _trim_verbatim_words(exact_q, min(160, avail // 2))
    if not q_part or q_part not in turn["text"]:
        return None, {"rejected": "quote_trim_failed"}

    rem = avail - nb(q_part)
    l_lim = max(30, int(rem * 0.6))
    l_part = clip_utf8(link_clean, l_lim)
    c_lim = max(20, rem - nb(l_part))
    c_part = clip_utf8(conf_clean, c_lim)
    card = f"{prefix}{q_part}{mid1}{l_part}{mid2}{c_part}"
    while nb(card) > max_bytes and len(c_part) > 12:
        c_part = clip_utf8(c_part, max(8, nb(c_part) - 16))
        card = f"{prefix}{q_part}{mid1}{l_part}{mid2}{c_part}"
    while nb(card) > max_bytes and len(l_part) > 16:
        l_part = clip_utf8(l_part, max(12, nb(l_part) - 16))
        card = f"{prefix}{q_part}{mid1}{l_part}{mid2}{c_part}"
    if nb(card) > max_bytes:
        return None, {"rejected": "exceeds_400b"}

    return card, {
        "turn_idx": ti,
        "tid": turn["tid"],
        "is_cue": turn["is_cue"],
        "verified_quote": q_part,
        "bytes": nb(card),
    }


def _watchdog_candidate_window(rt: CaseRuntime, queries: list[str], budget_bytes: int = 10_000) -> tuple[str, list[int]]:
    """Build diversified M0 candidate window (~10 KB) with +/-1 context for Watchdog inspection."""
    all_qs = [rt.q_body_only] + [q for q in queries if q]
    hits = rt.multi_angle_rank(all_qs, limit=24)
    n = len(rt.turns)
    selected: set[int] = set()
    used = 0
    for idx in hits:
        bn = rt.turns[idx]["batch_num"]
        blk = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and rt.turns[b]["batch_num"] == bn]
        new_b = [b for b in blk if b not in selected]
        if not new_b:
            continue
        add = sum(nb(f"[{rt.turns[b]['tid']}] ({rt.turns[b]['ndate']}) {rt.turns[b]['speaker']}: {rt.turns[b]['text']}\n") for b in new_b)
        if used + add <= budget_bytes:
            selected.update(new_b)
            used += add
        if len(selected) >= 24 or budget_bytes - used < 120:
            break
    ordered = sorted(selected)
    lines = [f"[{rt.turns[ti]['tid']}] ({rt.turns[ti]['ndate']}) {rt.turns[ti]['speaker']}: {rt.turns[ti]['text']}" for ti in ordered]
    return "\n".join(lines), ordered


def run_cognitive_watchdog(
    rt: CaseRuntime,
    llm_call: Callable[[str, list[dict], Callable[[str], str | None] | None, int], dict],
) -> dict:
    """Off-loop Silence-by-Default Cognitive Watchdog strictly over trigger + M0 FTS5."""
    # Step 1: Abductive multi-angle keyword probe
    abduce_msgs = [
        {"role": "system", "content": WATCHDOG_ABDUCE_SYSTEM},
        {
            "role": "user",
            "content": f"{rt.l2_spine}\n\nLatest line ({rt.qdate}):\n{rt.q_text}",
        },
    ]

    def _valid_abduce(c: str) -> str | None:
        try:
            o = parse_json_loose(c)
        except Exception as e:  # noqa: BLE001
            return f"json:{e}"[:50]
        if not isinstance(o, dict) or not isinstance(o.get("queries"), list):
            return "no_queries_list"
        return None

    r_abd = llm_call("wd_abduce", abduce_msgs, _valid_abduce, 512)
    try:
        abd_obj = parse_json_loose(r_abd.get("content") or "")
        queries = [str(q).strip() for q in (abd_obj.get("queries") or []) if str(q).strip()][:5]
    except Exception:  # noqa: BLE001
        queries = []

    cand_txt, cand_tis = _watchdog_candidate_window(rt, queries, budget_bytes=10_000)
    if not cand_tis:
        return {
            "status": "SILENT",
            "card": None,
            "card_bytes": 0,
            "queries": queries,
            "candidate_turns": [],
            "cand_cue_hit": False,
            "anchored_cue": False,
            "reason": "no_candidates",
            "usage_list": [r_abd.get("usage") or {}],
            "usd": round(float(r_abd.get("usd_this_call") or 0.0), 8),
        }

    # Step 2: Contrastive verification & Silence-by-Default gate
    verify_msgs = [
        {"role": "system", "content": WATCHDOG_VERIFY_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Latest line ({rt.qdate}):\n{rt.q_text}\n\n"
                f"=== CANDIDATE VERBATIM M0 TURNS ===\n{cand_txt}"
            ),
        },
    ]

    def _valid_verify(c: str) -> str | None:
        try:
            o = parse_json_loose(c)
        except Exception as e:  # noqa: BLE001
            return f"json:{e}"[:50]
        if not isinstance(o, dict) or o.get("verdict") not in ("EMIT", "SILENT"):
            return "bad_verdict"
        return None

    r_ver = llm_call("wd_verify", verify_msgs, _valid_verify, 512)
    usd_tot = float(r_abd.get("usd_this_call") or 0.0) + float(r_ver.get("usd_this_call") or 0.0)
    usages = [r_abd.get("usage") or {}, r_ver.get("usage") or {}]

    try:
        ver_obj = parse_json_loose(r_ver.get("content") or "")
    except Exception:  # noqa: BLE001
        ver_obj = {}

    if isinstance(ver_obj, dict) and ver_obj.get("verdict") == "EMIT":
        card, meta = verify_and_format_watchdog_card(
            rt,
            ver_obj.get("turn_id"),
            str(ver_obj.get("quote") or ""),
            str(ver_obj.get("latent_link") or ""),
            str(ver_obj.get("do_not_confuse") or ""),
        )
        if card is not None:
            return {
                "status": "EMIT",
                "card": card,
                "card_bytes": meta["bytes"],
                "turn_idx": meta["turn_idx"],
                "tid": meta["tid"],
                "queries": queries,
                "candidate_turns": cand_tis,
                "cand_cue_hit": any(ti in rt.cue_turn_indices for ti in cand_tis),
                "anchored_cue": bool(meta["is_cue"]),
                "reason": "verified_emit",
                "usage_list": usages,
                "usd": round(usd_tot, 8),
            }
        reject_reason = meta.get("rejected", "verify_failed")
    else:
        reject_reason = str(ver_obj.get("reason") or "silent") if isinstance(ver_obj, dict) else "parse_error"

    return {
        "status": "SILENT",
        "card": None,
        "card_bytes": 0,
        "queries": queries,
        "candidate_turns": cand_tis,
        "cand_cue_hit": any(ti in rt.cue_turn_indices for ti in cand_tis),
        "anchored_cue": False,
        "reason": reject_reason,
        "usage_list": usages,
        "usd": round(usd_tot, 8),
    }


# --------------------------------------------------------------------------- System Prompts & Arm Runners
ARM0_SYSTEM = """You are continuing a long-running two-person conversation.
You are given timestamped excerpts retrieved from past sessions of their shared conversation history.
Rules:
1. Check whether any past excerpt reveals a concrete fact, event, ongoing state, constraint, goal, or value that explains or connects to the other person's latest line.
2. Write a natural, empathetic, in-character reply of 1-3 sentences and AT MOST 60 words that explicitly connects that concrete past detail (if relevant) to what they just said.
3. Plain dialogue only: NO [m<k>] citation tags, NO retrieval metadata, NO vague allusions ("what happened before"); refer to at most 1 past memory.
Return ONLY JSON: {"concrete_detail": "<exact concrete past detail or null>", "reply": "<natural plain dialogue reply, <= 60 words, <= 3 sentences>"}."""

PULL_SYSTEM = """You are continuing a long-running two-person conversation.
You are given a MAP of their shared history (not the full transcript):
- L2 SESSION MACRO-SPINE: one line per session B1..B_N with date, turn range, speakers, and topic keywords.
- QUESTION FRAME: top-6 verbatim turns matching the trigger line's literal words.
- If a COGNITIVE WATCHDOG CARD is present, it highlights a quote-verified candidate turn `[m<k>]` and a potential latent link; verify it in full context using `read_turns` before replying.

IMPORTANT: In real conversations, people often react to a hidden motivation, constraint, past event, ongoing state, goal, or value from an earlier session using COMPLETELY DIFFERENT words from their latest line!
If QUESTION FRAME only shows surface chatter or distractors, use `search_m0` with **abductive latent keywords** (synonyms, emotions, habits, constraints, values, causes) or `scan_timeline` to locate the real earlier memory, then `read_turns` to inspect the full turn and its surrounding dialogue context.

Reply with ONE JSON object per step (at most 4 tool steps, then emit "final"; "final" is disallowed at step 0):
- {"action": "search_m0", "query": "<keywords>", "queries": ["<angle1>", "<angle2>", ...], "batch": null | <int>, "batch_range": null | [b_lo, b_hi]}
- {"action": "read_turns", "turn_indices": ["m<k>", ...], "cursor": null | "<cursor>"} (whole verbatim turns + surrounding same-session dialogue context)
- {"action": "scan_timeline", "query": null | "<keywords>", "batch_range": null | [b_lo, b_hi]}
- {"action": "final", "concrete_detail": "<exact concrete past detail or null>", "reply": "<natural plain dialogue reply, <= 60 words, <= 3 sentences, NO [m<k>] tags>"}

Final reply rules:
- Natural, empathetic, in-character dialogue (1-3 sentences, <= 60 words).
- Explicitly name the specific concrete past detail that explains or constrains their latest line (not vague allusions).
- Plain dialogue only: NEVER include [m<k>] tags, session labels, or retrieval metadata; refer to at most 1 past memory."""

FORCE_FINAL_PROMPT = (
    'Tool budget reached. Return ONLY JSON: '
    '{"action": "final", "concrete_detail": "<detail or null>", "reply": "<natural plain dialogue reply, <= 60 words, <= 3 sentences, NO [m<k>] tags>"}.'
)


def _extract_reply_field(content: str) -> tuple[str, str | None, bool]:
    try:
        o = parse_json_loose(content)
        if isinstance(o, dict) and str(o.get("reply") or "").strip():
            det = o.get("concrete_detail")
            return str(o["reply"]).strip(), (str(det).strip() if det else None), True
    except Exception:  # noqa: BLE001
        pass
    return str(content or "").strip(), None, False


def _validate_arm0(content: str) -> str | None:
    try:
        o = parse_json_loose(content)
    except Exception as e:  # noqa: BLE001
        return f"json:{e}"[:50]
    if not isinstance(o, dict) or not str(o.get("reply") or "").strip():
        return "empty_reply"
    return None


def run_arm0_flat(
    rt: CaseRuntime,
    llm_call: Callable[[str, list[dict], Callable[[str], str | None] | None, int], dict],
) -> dict:
    """Arm 0: $0-write C-native SQLite FTS5 +/-1 neighbor 8,192 B pack + single-pass reply."""
    ctx_txt, delivered = rt.pack_flat_8k(rt.q_body_only, budget_bytes=FLAT_BUDGET_BYTES)
    msgs = [
        {"role": "system", "content": ARM0_SYSTEM},
        {
            "role": "user",
            "content": (
                f"=== RETRIEVED PAST CONVERSATION EXCERPTS (<= 8,192 B) ===\n{ctx_txt}\n\n"
                f"=== LATEST LINE ({rt.qdate}) ===\n{rt.q_text}\n\n"
                "Continue the conversation naturally in <= 60 words (<= 3 sentences)."
            ),
        },
    ]
    rec = llm_call("arm0_reply", msgs, _validate_arm0, 512)
    raw_reply, det, parse_ok = _extract_reply_field(rec.get("content") or "")
    ans = enforce_reply_contract(raw_reply)
    return {
        "cid": rt.cid,
        "arm": "flat_m0_fts5_8k",
        "category": rt.category,
        "answer": ans,
        "concrete_detail": det,
        "parse_ok": parse_ok,
        "reply_words": count_words(ans),
        "reply_sentences": len(split_sentences(ans)),
        "ctx_bytes": nb(ctx_txt),
        "delivered_turns": delivered,
        "cue_in_ctx": any(ti in rt.cue_turn_indices for ti in delivered),
        "cue_turn_inspected": any(ti in rt.cue_turn_indices for ti in delivered),
        "usd": round(float(rec.get("usd_this_call") or 0.0), 8),
        "usage": rec.get("usage") or {},
    }


def _run_pull_loop(
    rt: CaseRuntime,
    arm_name: str,
    step0_user: str,
    llm_call: Callable[[str, list[dict], Callable[[str], str | None] | None, int], dict],
    extra_meta: dict | None = None,
) -> dict:
    msgs = [
        {"role": "system", "content": PULL_SYSTEM},
        {"role": "user", "content": step0_user},
    ]
    st: dict = {}
    trace: list[dict] = []
    inspected: list[int] = []
    searched_hits: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    def _make_val(step: int) -> Callable[[str], str | None]:
        allowed = {"search_m0", "read_turns", "scan_timeline"} if step == 0 else {"search_m0", "read_turns", "scan_timeline", "final"}

        def _v(c: str) -> str | None:
            try:
                o = parse_json_loose(c)
            except Exception as e:  # noqa: BLE001
                return f"json:{e}"[:50]
            if not isinstance(o, dict):
                return "not_dict"
            act = o.get("action")
            if step == 0 and act == "final":
                return "no_step0_final"
            if act not in allowed:
                return "bad_action"
            if act == "final" and not str(o.get("reply") or "").strip():
                return "empty_reply"
            return None

        return _v

    for step in range(MAX_TOOL_ROUNDS + 1):
        rec = llm_call(f"{arm_name}_s{step}", msgs, _make_val(step), 512)
        recs.append(rec)
        try:
            obj = parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {"role": "user", "content": 'Step-0 final is disallowed. Call search_m0, read_turns, or scan_timeline first.'},
            ]
            trace.append({"step": step, "action": "rejected_step0_final"})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MAX_TOOL_ROUNDS:
            rec_f = llm_call(
                f"{arm_name}_final",
                msgs + [{"role": "user", "content": FORCE_FINAL_PROMPT}],
                _make_val(step + 1),
                512,
            )
            recs.append(rec_f)
            forced = True
            try:
                final = parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        act = obj.get("action")
        if act == "search_m0":
            obs, hits = rt.search_m0(
                query=obj.get("query"),
                queries=obj.get("queries") if isinstance(obj.get("queries"), list) else None,
                batch=obj.get("batch"),
                batch_range=obj.get("batch_range"),
            )
            shown: list[int] = []
            searched_hits.extend(hits)
        elif act == "read_turns":
            obs, shown = rt.read_turns(obj.get("turn_indices"), obj.get("cursor"), st, include_neighbors=True)
            inspected.extend(shown)
        elif act == "scan_timeline":
            obs = rt.scan_timeline(obj.get("query"), obj.get("batch_range"))
            shown = []
        else:
            obs, shown = "Unknown action. Use search_m0, read_turns, scan_timeline, or final.", []

        trace.append({"step": step, "action": act, "obs_bytes": nb(obs), "turns": shown})
        left = MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + ('Continue: emit ONE JSON object (a tool call or "final").' if left else 'Tool steps exhausted: emit "final" JSON now.')
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    raw_reply = str(final.get("reply") or "").strip()
    parse_ok = bool(raw_reply)
    if not raw_reply:
        raw_reply, det, parse_ok = _extract_reply_field(recs[-1].get("content") or "")
    else:
        det = str(final.get("concrete_detail") or "").strip() or None

    ans = enforce_reply_contract(raw_reply)
    frame_hits = rt.question_frame(rt.q_body_only)[1]
    inspected_set = sorted(set(inspected))
    ctx_union = sorted(set(inspected_set) | set(frame_hits))
    pull_usd = sum(float(r.get("usd_this_call") or 0.0) for r in recs)
    wd_usd = float((extra_meta or {}).get("watchdog_usd") or 0.0)
    out = {
        "cid": rt.cid,
        "arm": arm_name,
        "category": rt.category,
        "answer": ans,
        "concrete_detail": det,
        "parse_ok": parse_ok,
        "reply_words": count_words(ans),
        "reply_sentences": len(split_sentences(ans)),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "forced_final": forced,
        "inspected_turns": inspected_set,
        "searched_turns": sorted(set(searched_hits)),
        "frame_turns": frame_hits,
        "cue_turn_inspected": any(ti in rt.cue_turn_indices for ti in inspected_set),
        "cue_in_ctx": any(ti in rt.cue_turn_indices for ti in ctx_union),
        "cue_in_search": any(ti in rt.cue_turn_indices for ti in searched_hits),
        "step0_bytes": nb(step0_user),
        "pull_usd": round(pull_usd, 8),
        "usd": round(pull_usd + wd_usd, 8),
    }
    if extra_meta:
        out.update(extra_meta)
    return out


def run_arm1_pull(
    rt: CaseRuntime,
    llm_call: Callable[[str, list[dict], Callable[[str], str | None] | None, int], dict],
) -> dict:
    """Arm 1: $0-write Unified Scale-Branchless SMASH Pull."""
    qframe, _ = rt.question_frame(rt.q_body_only)
    step0_user = (
        f"{rt.l2_spine}\n\n"
        f"{qframe}\n\n"
        f"=== LATEST LINE ({rt.qdate}) ===\n{rt.q_text}"
    )
    return _run_pull_loop(rt, "smash_pull", step0_user, llm_call)


def run_arm2_pull_watchdog(
    rt: CaseRuntime,
    llm_call: Callable[[str, list[dict], Callable[[str], str | None] | None, int], dict],
) -> dict:
    """Arm 2: Off-loop Silence-by-Default Cognitive Watchdog + SMASH Pull."""
    wd = run_cognitive_watchdog(rt, llm_call)
    qframe, _ = rt.question_frame(rt.q_body_only)
    wd_block = ""
    if wd["status"] == "EMIT" and wd["card"]:
        wd_block = (
            f"=== COGNITIVE WATCHDOG CARD (<= 400 B; quote-verified; call read_turns on the anchor to inspect context) ===\n"
            f"{wd['card']}\n\n"
        )
    step0_user = (
        f"{rt.l2_spine}\n\n"
        f"{wd_block}"
        f"{qframe}\n\n"
        f"=== LATEST LINE ({rt.qdate}) ===\n{rt.q_text}"
    )
    extra = {
        "watchdog_status": wd["status"],
        "watchdog_card": wd["card"],
        "watchdog_card_bytes": wd["card_bytes"],
        "watchdog_anchored_cue": wd["anchored_cue"],
        "watchdog_cand_cue_hit": wd["cand_cue_hit"],
        "watchdog_reason": wd["reason"],
        "watchdog_usd": wd["usd"],
    }
    return _run_pull_loop(rt, "smash_pull_watchdog", step0_user, llm_call, extra_meta=extra)
