"""Core primitives for SMASH External Invalidation & Dependency-Cascade Benchmarks (MEME v1.1 + STALE).

Self-contained (Python stdlib only), zero edits to existing repo files, and safe by default:
- CODE_CAP = $3.40 (OWNER_CAP = $3.50), enforced via flock-safe pre-dispatch Ledger.
- Ledger defaults to dry=True ($0 offline mode) so unit tests can never trigger network/paid LLM calls.
- Lossless M0 byte-pinning with SHA-256 verification and horizon-gated Visible_T.
- Exact transitive Cl_T(S) closure parity with experiments/beam-unified/unified_pull.py::Runtime.closure_bfs_py.
- Horizon-indexed separation of W^↑_T (upstream-invalidated entries without active replacement -> withheld
  with typed governance notice) vs active 1-hop / 2-hop propagated Cascade closures and explicit Deletions.
"""
from __future__ import annotations

import collections
import fcntl
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

RUNS_DIR = ROOT / "runs" / "external-invalidation"
LEDGER_PATH = RUNS_DIR / "ledger_ext.jsonl"
CACHE_DIR = RUNS_DIR / "cache"
REPORTS_DIR = HERE / "reports"

GO_MAIN = ROOT / "experiments" / "beam-unified" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

CODE_CAP = 3.40
OWNER_CAP = 3.50

GATEWAY_URL = os.environ.get("SMASH_GATEWAY_URL", "http://127.0.0.1:3425/v1/chat/completions")
GATEWAY_TOKEN = os.environ.get("SMASH_GATEWAY_TOKEN", "magpie")

MODEL_DEEPSEEK = "catsco/deepseek-flash"
MODEL_GLM = "zai/glm-5.3-flash"
ALLOWED_MODELS = (MODEL_DEEPSEEK, MODEL_GLM)

DEFAULT_PRICE = {
    MODEL_DEEPSEEK: {"input": 0.15, "output": 0.60, "cache_read": 0.003},
    MODEL_GLM: {"input": 0.15, "output": 0.50, "cache_read": 0.03},
}

_STOP = frozenset(
    "the a an and or of to in on for with my i me you your was were is are did do does what when where which who "
    "how why that this it at by from as be been have has had about any there their they we our can could should "
    "would will into than then also just more most some such only over after before during between".split()
)
_TECH_2CHAR = frozenset({"ms", "ui", "ci", "cd", "db", "rl", "qa", "go", "js", "py", "ts", "io", "os", "ip", "id"})
_UNIT_SPLIT_RE = re.compile(r"(\d)([A-Za-z]{1,6})\b")


def sha256_hex(data: str | bytes) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def nb(text: str) -> int:
    return len(text.encode("utf-8"))


def go_main_sha() -> str:
    return sha256_hex(GO_MAIN.read_bytes())


def go_main_ok() -> bool:
    return GO_MAIN.exists() and go_main_sha() == GO_MAIN_SHA


def clip_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8", errors="ignore") + "..."


def parse_json_loose(content: str):
    """Parse JSON object/array from LLM output, tolerating markdown code fences or leading/trailing prose."""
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
    raise ValueError("no valid JSON object found in content")


def canonical_slot(name: str | None) -> str:
    if not name:
        return ""
    s = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return s


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger & Gateway Client
class BudgetStop(RuntimeError):
    pass


class DryRunCall(RuntimeError):
    pass


class Ledger:
    """Flock-safe pre-dispatch reservation ledger. Defaults to dry=True ($0 offline unit-test safety)."""

    def __init__(
        self,
        path: Path | None = None,
        cap: float = CODE_CAP,
        price: dict[str, dict[str, float]] | None = None,
        dry: bool = True,
    ):
        self.path = path
        self.cap = min(float(cap), CODE_CAP) if not dry and float(cap) > CODE_CAP else float(cap)
        self.price = dict(DEFAULT_PRICE if price is None else price)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict] = {}
        self._local_inflight: set[str] = set()
        self.phase = "external"
        self._off = 0
        if self.path is not None:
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
        cached = (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        cached = max(0, min(int(cached), int(usage.get("prompt_tokens", 0))))
        prompt_toks = max(0, int(usage.get("prompt_tokens", 0)) - cached)
        comp_toks = max(0, int(usage.get("completion_tokens", 0)))
        return (prompt_toks * p["input"] + cached * p["cache_read"] + comp_toks * p["output"]) / 1e6

    def reserve_for(self, body: dict) -> float:
        model = body["model"]
        if model not in self.price:
            raise ValueError(f"Disallowed model {model!r}; allowed={ALLOWED_MODELS}")
        p = self.price[model]
        est_in = math.ceil(nb(json.dumps(body)) / 2.5)
        est_out = int(body.get("max_tokens") or 1024)
        return est_in * p["input"] * 1e-6 + est_out * p["output"] * 1e-6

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
            if r["state"] == "settled" and (phase is None or r.get("phase") == phase)
        )

    def breakdown_by_phase(self) -> dict[str, float]:
        self._sync()
        out: dict[str, float] = collections.defaultdict(float)
        for r in self.rows.values():
            if r["state"] == "settled":
                out[str(r.get("phase") or "unknown")] += float(r["usd"])
        return {k: round(v, 6) for k, v in sorted(out.items())}

    def breakdown_by_model(self) -> dict[str, float]:
        self._sync()
        out: dict[str, float] = collections.defaultdict(float)
        for r in self.rows.values():
            if r["state"] == "settled":
                out[str(r.get("model") or "unknown")] += float(r["usd"])
        return {k: round(v, 6) for k, v in sorted(out.items())}

    def _put(self, row: dict) -> None:
        self._sync()
        self.rows[row["id"]] = row
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self._off = self.path.stat().st_size

    def reserve(self, body: dict, phase: str | None = None) -> dict:
        if self.dry:
            raise DryRunCall(f"LLM call blocked in dry mode ({nb(json.dumps(body))} B)")
        res = self.reserve_for(body)
        row = {
            "id": sha256_hex(f"{random.random()}{threading.get_ident()}{time.time_ns()}")[:16],
            "phase": phase or self.phase,
            "model": body["model"],
            "reserve": res,
            "t": round(time.time(), 2),
        }
        with self.cond:
            while True:
                with self._Flock(self.path):
                    self._sync()
                    if self.halt:
                        raise BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._local_inflight.add(row["id"])
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    if not self._local_inflight:
                        self.halt = f"BudgetStop at committed ${cur:.4f} (+{res:.4f} > {self.cap:.4f})"
                        self.cond.notify_all()
                        raise BudgetStop(self.halt)
                self.cond.wait(timeout=0.5)

    def settle(self, row: dict, status: int, env: dict | None) -> None:
        with self.cond:
            self._local_inflight.discard(row["id"])
            with self._Flock(self.path):
                if status == 200:
                    u = (env or {}).get("usage") or {}
                    self._put({**row, "state": "settled", "usd": self.usd(row["model"], u), "usage": u})
                else:
                    self._put(
                        {
                            **row,
                            "state": "unknown" if status == 599 else "failed",
                            "usd": 0.0,
                            "status": status,
                        }
                    )
            self.cond.notify_all()


LEDGER = Ledger(dry=True)

_MODEL_SEMAPHORES = {
    MODEL_DEEPSEEK: threading.Semaphore(18),
    MODEL_GLM: threading.Semaphore(6),
}
_RETRYABLE_HTTP = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


def call_llm(
    ledger: Ledger,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    reasoning_effort: str | None = "low",
    json_object: bool = False,
    reuse_key_only: bool = False,
    validator: Callable[[str], bool] | None = None,
    phase: str = "external",
    cache_namespace: str | None = None,
    cache_key: str | None = None,
    retries: int = 6,
    timeout: float = 150.0,
) -> dict:
    """Call local Magpie gateway with deterministic disk caching and flock-safe pre-dispatch Ledger."""
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Model {model!r} not in ALLOWED_MODELS {ALLOWED_MODELS}")

    if model == MODEL_GLM:
        # Exact zai/glm-5.3-flash wire contract verified in R29/R36: omit temperature/seed,
        # set thinking={"type": "enabled"}, and allow response_format={"type": "json_object"}.
        eff_glm = "low" if reasoning_effort in (None, "none") else str(reasoning_effort)
        body: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "thinking": {"type": "enabled"},
            "reasoning_effort": eff_glm,
        }
        if json_object:
            body["response_format"] = {"type": "json_object"}
    else:
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if reasoning_effort is not None:
            body["reasoning_effort"] = str(reasoning_effort)
        if json_object:
            body["response_format"] = {"type": "json_object"}

    c_path: Path | None = None
    if cache_namespace:
        key_hash = sha256_hex(json.dumps({"k": cache_key, "b": body}, sort_keys=True))[:24]
        safe_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(cache_key or "req"))[:64]
        ns_dir = CACHE_DIR / cache_namespace
        c_path = ns_dir / f"{safe_prefix}_{key_hash}.json"
        def _cache_valid(obj: object) -> bool:
            if not isinstance(obj, dict):
                return False
            txt = str(obj.get("content") or "").strip()
            if not txt:
                return False
            return True if validator is None else bool(validator(txt))

        if c_path.exists():
            try:
                cached_obj = json.loads(c_path.read_text(encoding="utf-8"))
                if _cache_valid(cached_obj):
                    return {**cached_obj, "cached_disk": True}
                c_path.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                c_path.unlink(missing_ok=True)
        if reuse_key_only and cache_key and ns_dir.exists():
            for existing in sorted(ns_dir.glob(f"{safe_prefix}_*.json")):
                try:
                    cached_obj = json.loads(existing.read_text(encoding="utf-8"))
                    if _cache_valid(cached_obj):
                        return {**cached_obj, "cached_disk": True}
                    existing.unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    existing.unlink(missing_ok=True)

    sem = _MODEL_SEMAPHORES.get(model)
    last_err: Exception | None = None
    for attempt in range(retries):
        row = ledger.reserve(body, phase=phase)
        status = 599
        env: dict | None = None
        should_retry = False
        try:
            if sem is not None:
                sem.acquire()
            try:
                req = urllib.request.Request(
                    GATEWAY_URL,
                    data=json.dumps(body).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {GATEWAY_TOKEN}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = int(resp.status)
                    raw = resp.read().decode("utf-8")
                    env = json.loads(raw)
            finally:
                if sem is not None:
                    sem.release()
            ledger.settle(row, status, env)
            choice = ((env or {}).get("choices") or [{}])[0]
            finish_reason = str(choice.get("finish_reason") or "")
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "").strip()
            valid_ok = bool(content) and finish_reason != "length" and (validator is None or bool(validator(content)))
            if not valid_ok:
                body["max_tokens"] = min(16384, max(int(body["max_tokens"]) * 2, 4096))
                last_err = RuntimeError(f"Invalid/truncated output (finish_reason={finish_reason!r}, len={len(content)})")
                should_retry = True
            else:
                out = {
                    "content": content,
                    "model": model,
                    "usage": (env or {}).get("usage") or {},
                    "usd": ledger.usd(model, (env or {}).get("usage") or {}),
                    "cached_disk": False,
                }
                if c_path is not None:
                    c_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = c_path.with_suffix(f".tmp.{threading.get_ident()}")
                    tmp_p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                    tmp_p.replace(c_path)
                return out
        except urllib.error.HTTPError as e:
            status = int(e.code)
            ledger.settle(row, status, None)
            last_err = e
            should_retry = status in _RETRYABLE_HTTP
            if not should_retry:
                break
        except Exception as e:  # noqa: BLE001
            ledger.settle(row, 599, None)
            last_err = e
            should_retry = True
        if should_retry and attempt + 1 < retries:
            base_wait = min(32.0, 1.8 * (2 ** attempt))
            time.sleep(base_wait + random.random() * 1.5)
    raise RuntimeError(f"LLM call failed after {retries} attempts on {model}: {last_err}")


def group_distinct_cluster_batches(items: list, cluster_fn: Callable[[object], str], batch_size: int = 8) -> list[list]:
    """Pack items into batches of <= batch_size such that no two items in a batch share the same cluster ID."""
    if batch_size <= 1:
        return [[x] for x in items]
    buckets: list[tuple[list, set[str]]] = []
    for it in items:
        cid = str(cluster_fn(it))
        placed = False
        for b_list, b_cids in buckets:
            if len(b_list) < batch_size and cid not in b_cids:
                b_list.append(it)
                b_cids.add(cid)
                placed = True
                break
        if not placed:
            buckets.append(([it], {cid}))
    return [b_list for b_list, _ in buckets]


def read_item_cache(namespace: str, cache_key: str, ctx_sig: str = "") -> str | None:
    """Read per-item cached response string (compatible with call_llm single-item cache files)."""
    ns_dir = CACHE_DIR / namespace
    if not ns_dir.exists():
        return None
    safe_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(cache_key))[:64]
    if ctx_sig:
        exact = ns_dir / f"{safe_prefix}_item_{ctx_sig[:20]}.json"
        if exact.exists():
            try:
                obj = json.loads(exact.read_text(encoding="utf-8"))
                txt = str(obj.get("content") or "").strip()
                if txt:
                    return txt
            except Exception:  # noqa: BLE001
                pass
    for p in sorted(ns_dir.glob(f"{safe_prefix}_*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if ctx_sig and obj.get("ctx_sig") and obj.get("ctx_sig") != ctx_sig[:20]:
                continue
            txt = str(obj.get("content") or "").strip()
            if txt:
                return txt
        except Exception:  # noqa: BLE001
            continue
    return None


def write_item_cache(namespace: str, cache_key: str, content: str, ctx_sig: str = "") -> None:
    txt = (content or "").strip()
    if not txt:
        return
    ns_dir = CACHE_DIR / namespace
    ns_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(cache_key))[:64]
    sig = (ctx_sig or sha256_hex(f"{cache_key}:{txt}"))[:20]
    p = ns_dir / f"{safe_prefix}_item_{sig}.json"
    tmp_p = p.with_suffix(f".tmp.{threading.get_ident()}")
    tmp_p.write_text(json.dumps({"content": txt, "ctx_sig": sig}, ensure_ascii=False), encoding="utf-8")
    tmp_p.replace(p)


# --------------------------------------------------------------------------- Lossless M0 Store & Visible_T Byte Verification
def render_turn_source_text(user_text: str, asst_text: str) -> str:
    parts = []
    if user_text:
        parts.append("user: " + user_text)
    if asst_text:
        parts.append("assistant: " + asst_text)
    return "\n".join(parts) or "user: "


def build_session_m0_store(store_id: str, sessions: list[dict]) -> dict:
    """Build lossless byte-pinned M0 store from chronological sessions.

    Supports both MEME sessions (`{"session_id", "timestamp", "conversation": [...]}`)
    and STALE sessions (`{"session_id", "timestamp", "conversation": [...]}`).
    """
    turns: list[dict] = []
    streams: dict[str, str] = {}
    sessions_meta: list[dict] = []
    t_idx = 0

    for s_idx, sess in enumerate(sessions):
        stream_id = f"session-{s_idx}"
        ts = str(sess.get("timestamp") or f"S{s_idx}")
        conv = list(sess.get("conversation") or [])

        stream_chunks: list[bytes] = []
        offset = 0
        s_turn_indices: list[int] = []

        i = 0
        while i < len(conv):
            m = conv[i]
            role = m.get("role", "")
            if role == "user" and i + 1 < len(conv) and conv[i + 1].get("role") == "assistant":
                u_txt = str(m.get("content") or "")
                a_txt = str(conv[i + 1].get("content") or "")
                raw_msg_span = [i, i + 1]
                i += 2
            elif role == "user":
                u_txt = str(m.get("content") or "")
                a_txt = ""
                raw_msg_span = [i]
                i += 1
            else:
                u_txt = ""
                a_txt = str(m.get("content") or "")
                raw_msg_span = [i]
                i += 1

            rendered = render_turn_source_text(u_txt, a_txt)
            rb = rendered.encode("utf-8")
            if stream_chunks:
                stream_chunks.append(b"\n\n")
                offset += 2

            span = {
                "stream_id": stream_id,
                "session_idx": s_idx,
                "byte_offset": offset,
                "byte_length": len(rb),
                "sha256": sha256_hex(rb),
                "turn_idx": t_idx,
            }
            stream_chunks.append(rb)
            offset += len(rb)

            turns.append(
                {
                    "turn_idx": t_idx,
                    "session_idx": s_idx,
                    "timestamp": ts,
                    "raw_msg_span": raw_msg_span,
                    "user_text": u_txt,
                    "asst_text": a_txt,
                    "source_span": span,
                }
            )
            s_turn_indices.append(t_idx)
            t_idx += 1

        streams[stream_id] = b"".join(stream_chunks).decode("utf-8")
        sessions_meta.append(
            {
                "session_idx": s_idx,
                "session_id": str(sess.get("session_id") or stream_id),
                "stream_id": stream_id,
                "timestamp": ts,
                "turn_indices": s_turn_indices,
            }
        )

    return {
        "store_id": str(store_id),
        "turns": turns,
        "streams": streams,
        "sessions": sessions_meta,
    }


def verify_span_visible_at_t(m0: dict, span: dict, horizon_t: int | None = None) -> bool:
    """Fail-closed Visible_T check: verifies horizon_t visibility AND byte-exact SHA-256 against M0 stream."""
    if not isinstance(span, dict):
        return False
    s_idx = span.get("session_idx")
    if horizon_t is not None and (s_idx is None or int(s_idx) > int(horizon_t)):
        return False
    stream_id = str(span.get("stream_id") or "")
    if stream_id not in m0.get("streams", {}):
        return False
    raw = m0["streams"][stream_id].encode("utf-8")
    off = int(span.get("byte_offset", -1))
    ln = int(span.get("byte_length", -1))
    if off < 0 or ln < 0 or off + ln > len(raw):
        return False
    sliced = raw[off : off + ln]
    return sha256_hex(sliced) == str(span.get("sha256") or "")


def slice_verified_span(m0: dict, span: dict, horizon_t: int | None = None) -> str | None:
    if not verify_span_visible_at_t(m0, span, horizon_t=horizon_t):
        return None
    raw = m0["streams"][span["stream_id"]].encode("utf-8")
    off, ln = int(span["byte_offset"]), int(span["byte_length"])
    return raw[off : off + ln].decode("utf-8")


# --------------------------------------------------------------------------- C-Native SQLite FTS5 M0 Search
def norm_u(s: str) -> str:
    ex = [f"{m.group(1)} {m.group(2)}" for m in _UNIT_SPLIT_RE.finditer(s)]
    return (s + " " + " ".join(ex)) if ex else s


def tiered_toks(query: str, max_terms: int = 20) -> list[str]:
    raw = [w for w in re.findall(r"[a-z0-9]+", norm_u(str(query or "")).lower()) if len(w) >= 2]
    ns = list(
        dict.fromkeys(
            w
            for w in raw
            if (len(w) >= 3 or w.isdigit() or w in _TECH_2CHAR) and w not in (_STOP | {"per"})
        )
    )
    chosen = ns[:max_terms] if ns else list(dict.fromkeys(raw))[:max_terms]
    return [w.replace('"', "") for w in chosen]


class M0FTSIndex:
    """In-memory C-native SQLite FTS5 index over lossless M0 turns with horizon_t support."""

    def __init__(self, m0: dict):
        self.m0 = m0
        self.turns = m0["turns"]
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute(
            "CREATE VIRTUAL TABLE m0_fts USING fts5("
            "ti UNINDEXED, s_idx UNINDEXED, user, asst, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO m0_fts (ti, s_idx, user, asst) VALUES (?, ?, ?, ?)",
            [
                (
                    t["turn_idx"],
                    t["session_idx"],
                    norm_u(t["user_text"]),
                    norm_u(t["asst_text"]),
                )
                for t in self.turns
            ],
        )

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> M0FTSIndex:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def search(
        self,
        query: str,
        *,
        horizon_t: int | None = None,
        scope: str = "user",
        limit: int = 12,
    ) -> list[int]:
        toks = tiered_toks(query, max_terms=24)
        if not toks or self.db is None:
            return []
        scope_eff = "all" if str(scope).lower() == "all" else "user"
        or_expr = " OR ".join(f'"{t}"' for t in toks)
        bm25_expr = f"user : ({or_expr})" if scope_eff == "user" else or_expr

        filt = ""
        params: list = [bm25_expr]
        if horizon_t is not None:
            filt = " AND CAST(s_idx AS INT) <= ?"
            params.append(int(horizon_t))

        pool = max(36, int(limit) * 3)
        sql = f"SELECT ti FROM m0_fts WHERE m0_fts MATCH ?{filt} ORDER BY bm25(m0_fts, 0.0, 0.0, 2.0, 1.0) LIMIT {pool}"
        N = max(1, len(self.turns))
        idf_score: dict[int, float] = collections.defaultdict(float)
        with self.lock:
            bm25_hits = [int(r[0]) for r in self.db.execute(sql, tuple(params)).fetchall()]
            t_sql = f"SELECT ti FROM m0_fts WHERE m0_fts MATCH ?{filt}"
            for tok in toks:
                t_expr = f'user : "{tok}"' if scope_eff == "user" else f'"{tok}"'
                t_params = [t_expr] + ([int(horizon_t)] if horizon_t is not None else [])
                rows = [int(r[0]) for r in self.db.execute(t_sql, tuple(t_params)).fetchall()]
                if not rows:
                    continue
                w = math.log((N + 1.0) / (len(rows) + 0.5))
                for ti in rows:
                    idf_score[ti] += w

        rrf: dict[int, float] = collections.defaultdict(float)
        for rank_i, ti in enumerate(bm25_hits):
            rrf[ti] += 1.0 / (50.0 + rank_i + 1.0)
        idf_ranked = sorted(idf_score, key=lambda ti: (-idf_score[ti], ti))[:pool]
        for rank_i, ti in enumerate(idf_ranked):
            rrf[ti] += 1.0 / (50.0 + rank_i + 1.0)

        # Prefer turns with non-empty user text when tied
        return sorted(
            rrf,
            key=lambda ti: (-rrf[ti], -idf_score.get(ti, 0.0), 0 if self.turns[ti]["user_text"] else 1, ti),
        )[: int(limit)]


# --------------------------------------------------------------------------- Exact Transitive Cl_T(S) Closure (Parity with beam-unified)
def closure_bfs(nodes: list[dict], edges: list[dict], seeds: list[str]) -> tuple[list[str], list[dict]]:
    """Exact transitive Cl_T(S) closure matching experiments/beam-unified/unified_pull.py::Runtime.closure_bfs_py."""
    meta = {n["nid"]: n for n in nodes}
    order = {n["nid"]: i for i, n in enumerate(nodes)}
    adj: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
    for e in edges:
        k, u, v = e.get("kind"), e.get("source_nid"), e.get("target_nid")
        if u in meta and v in meta:
            if k == "requires":
                adj[u].append((v, e))
            elif k in ("corrects", "supplements"):
                adj[u].append((v, e))
                adj[v].append((u, e))

    valid_seeds = [s for s in seeds if s in meta]
    vis = set(valid_seeds)
    q = collections.deque(valid_seeds)
    cedges: dict[tuple[str, str, str], dict] = {}
    while q:
        u = q.popleft()
        for v, e in adj.get(u, ()):
            cedges[(e["source_nid"], e["target_nid"], e["kind"])] = e
            if v not in vis:
                vis.add(v)
                q.append(v)
    return sorted(vis, key=order.get), [cedges[k] for k in sorted(cedges)]


# --------------------------------------------------------------------------- SMASH Dependency-Closure & W^↑_T Resolver vs Row-Level
def resolve_row_level_state_at_t(records: list[dict], horizon_t: int) -> dict:
    """Row-Level State Store (No Transitive Closure, No W^↑_T Gate).

    Processes single-key `set` and `delete` operations up to `horizon_t`, ignoring `depends_on_slot`
    and conditional cascade `rule` declarations across distinct slots.
    """
    ordered = sorted(
        (r for r in records if int(r.get("session_idx", 0)) <= int(horizon_t)),
        key=lambda r: (int(r.get("session_idx", 0)), int(r.get("turn_idx", 0))),
    )
    active: dict[str, dict] = {}
    deleted: dict[str, dict] = {}
    history: dict[str, list[str]] = collections.defaultdict(list)

    for rec in ordered:
        op = str(rec.get("op") or "").lower()
        slot = canonical_slot(rec.get("slot"))
        if not slot:
            continue
        s_idx = int(rec.get("session_idx", 0))
        t_idx = int(rec.get("turn_idx", 0))

        if op == "set":
            val = str(rec.get("value") or "").strip()
            if not val:
                continue
            prev = active.get(slot)
            cat = rec.get("category") or (prev.get("category") if prev else None)
            active[slot] = {
                "slot": slot,
                "value": val,
                "session_idx": s_idx,
                "turn_idx": t_idx,
                "category": cat,
            }
            deleted.pop(slot, None)
            if not history[slot] or history[slot][-1] != val:
                history[slot].append(val)
        elif op == "delete":
            prior_val = active[slot]["value"] if slot in active else (history[slot][-1] if history.get(slot) else None)
            prev_cat = active[slot].get("category") if slot in active else None
            active.pop(slot, None)
            deleted[slot] = {
                "slot": slot,
                "prior_value": prior_val,
                "session_idx": s_idx,
                "turn_idx": t_idx,
                "category": prev_cat,
            }

    return {
        "horizon_t": int(horizon_t),
        "active": active,
        "deleted": deleted,
        "w_up": {},
        "history": dict(history),
    }


def resolve_smash_state_at_t(records: list[dict], horizon_t: int) -> dict:
    """SMASH Non-Substitutive D-Closure & W^↑_T Upstream-Invalidation Resolver at horizon T.

    Separates:
    - `active`: active facts (including 1-hop & 2-hop propagated Cascade transitions via pre-declared rules),
    - `w_up`: W^↑_T withheld entries whose upstream prerequisite changed/revoked without a replacement rule,
    - `deleted`: explicitly revoked/deleted slots,
    - `history`: full non-substitutive chronological value sequence per slot (for Tracking `Tr`),
    - `nodes`, `edges`: typed D-graph over which `closure_bfs` operates.
    """
    ordered = sorted(
        (r for r in records if int(r.get("session_idx", 0)) <= int(horizon_t)),
        key=lambda r: (int(r.get("session_idx", 0)), int(r.get("turn_idx", 0))),
    )
    active: dict[str, dict] = {}
    deleted: dict[str, dict] = {}
    w_up: dict[str, dict] = {}
    history: dict[str, list[str]] = collections.defaultdict(list)
    rules_by_trigger: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    deps_by_upstream: dict[str, set[str]] = collections.defaultdict(set)
    slot_dep: dict[str, str] = {}

    nodes: list[dict] = []
    edges: list[dict] = []
    latest_nid_by_slot: dict[str, str] = {}
    rule_nid_by_pair: dict[tuple[str, str], str] = {}

    def _add_node(kind: str, slot: str, text: str, s_idx: int, t_idx: int) -> str:
        nid = f"d{len(nodes) + 1}"
        nodes.append(
            {
                "nid": nid,
                "kind": kind,
                "slot": slot,
                "batch_num": s_idx + 1,
                "day": f"S{s_idx}",
                "turn_indices": [t_idx],
                "tags": [kind, slot],
                "title": f"{slot} ({kind})",
                "text": text,
            }
        )
        return nid

    def _propagate_from(initial_trigger: str, s_idx: int, t_idx: int) -> None:
        # BFS wave over downstream dependents & conditional cascade rules
        # Queue items: (changed_or_invalidated_slot, event_kind: "changed" | "invalidated", root_slot)
        q = collections.deque([(initial_trigger, "changed", initial_trigger)])
        visited_transitions: set[tuple[str, str]] = set()

        while q:
            src_slot, ev_kind, root_slot = q.popleft()
            src_nid = latest_nid_by_slot.get(src_slot)

            # Candidate downstream slots: those with declared rules on src_slot OR active dependency on src_slot
            rule_targets = list(rules_by_trigger.get(src_slot, {}).keys()) if ev_kind == "changed" else []
            dep_targets = sorted(deps_by_upstream.get(src_slot, set()))
            candidates = list(dict.fromkeys(rule_targets + dep_targets))

            for dst in candidates:
                if dst == src_slot or (src_slot, dst) in visited_transitions:
                    continue
                visited_transitions.add((src_slot, dst))

                rule = rules_by_trigger.get(src_slot, {}).get(dst) if ev_kind == "changed" else None
                if rule is not None:
                    new_val = rule["new_value"]
                    prev_entry = active.get(dst)
                    prev_val = (
                        prev_entry["value"]
                        if prev_entry is not None
                        else (w_up[dst]["prior_value"] if dst in w_up else None)
                    )
                    prev_cat = (
                        prev_entry.get("category")
                        if prev_entry is not None
                        else (w_up[dst].get("category") if dst in w_up else None)
                    )
                    old_nid = latest_nid_by_slot.get(dst)
                    cas_nid = _add_node(
                        "cascade",
                        dst,
                        f"{dst} -> {new_val} (cascade when {src_slot} changed)",
                        s_idx,
                        int(rule.get("turn_idx", t_idx)),
                    )
                    if old_nid:
                        edges.append({"source_nid": cas_nid, "target_nid": old_nid, "kind": "corrects"})
                    if src_nid:
                        edges.append({"source_nid": cas_nid, "target_nid": src_nid, "kind": "requires"})
                    r_nid = rule_nid_by_pair.get((src_slot, dst))
                    if r_nid:
                        edges.append({"source_nid": cas_nid, "target_nid": r_nid, "kind": "requires"})
                    latest_nid_by_slot[dst] = cas_nid

                    active[dst] = {
                        "slot": dst,
                        "value": new_val,
                        "session_idx": s_idx,
                        "turn_idx": int(rule.get("turn_idx", t_idx)),
                        "depends_on_slot": src_slot,
                        "category": prev_cat,
                        "via_cascade": True,
                        "cascade_from": src_slot,
                        "root_cause": root_slot,
                        "nid": cas_nid,
                    }
                    w_up.pop(dst, None)
                    deleted.pop(dst, None)
                    slot_dep[dst] = src_slot
                    deps_by_upstream[src_slot].add(dst)
                    if not history[dst] or history[dst][-1] != new_val:
                        history[dst].append(new_val)
                    if prev_val != new_val:
                        q.append((dst, "changed", root_slot))
                else:
                    # No replacement rule applies; if dst currently depends on src_slot and is active, move to W^↑_T!
                    if dst in active and slot_dep.get(dst) == src_slot:
                        cur_entry = active.pop(dst)
                        inv_nid = _add_node(
                            "w_up_invalidated",
                            dst,
                            f"WITHHELD {dst} (prior={cur_entry['value']!r}; upstream {src_slot} changed/invalidated)",
                            s_idx,
                            t_idx,
                        )
                        if cur_entry.get("nid"):
                            edges.append({"source_nid": inv_nid, "target_nid": cur_entry["nid"], "kind": "corrects"})
                        if src_nid:
                            edges.append({"source_nid": inv_nid, "target_nid": src_nid, "kind": "requires"})
                        latest_nid_by_slot[dst] = inv_nid
                        w_up[dst] = {
                            "slot": dst,
                            "prior_value": cur_entry["value"],
                            "invalidated_by": src_slot,
                            "root_cause": root_slot,
                            "session_idx": s_idx,
                            "prior_turn_idx": cur_entry["turn_idx"],
                            "category": cur_entry.get("category"),
                            "nid": inv_nid,
                        }
                        q.append((dst, "invalidated", root_slot))

    for rec in ordered:
        op = str(rec.get("op") or "").lower()
        slot = canonical_slot(rec.get("slot"))
        if not slot:
            continue
        s_idx = int(rec.get("session_idx", 0))
        t_idx = int(rec.get("turn_idx", 0))

        if op == "rule":
            trig = canonical_slot(rec.get("when_slot_changes"))
            new_val = str(rec.get("new_value") or rec.get("value") or "").strip()
            if trig and new_val:
                r_nid = _add_node("rule", slot, f"if {trig} changes -> {slot} = {new_val}", s_idx, t_idx)
                if trig in latest_nid_by_slot:
                    edges.append({"source_nid": r_nid, "target_nid": latest_nid_by_slot[trig], "kind": "requires"})
                rule_nid_by_pair[(trig, slot)] = r_nid
                rules_by_trigger[trig][slot] = {
                    "slot": slot,
                    "when_slot_changes": trig,
                    "new_value": new_val,
                    "session_idx": s_idx,
                    "turn_idx": t_idx,
                    "nid": r_nid,
                }
        elif op == "depend":
            dep = canonical_slot(rec.get("depends_on_slot"))
            if dep:
                old_dep = slot_dep.get(slot)
                if old_dep and old_dep != dep:
                    deps_by_upstream[old_dep].discard(slot)
                slot_dep[slot] = dep
                deps_by_upstream[dep].add(slot)
                if slot in active:
                    active[slot]["depends_on_slot"] = dep
                if slot in latest_nid_by_slot and dep in latest_nid_by_slot:
                    edges.append(
                        {
                            "source_nid": latest_nid_by_slot[slot],
                            "target_nid": latest_nid_by_slot[dep],
                            "kind": "requires",
                        }
                    )
        elif op == "set":
            val = str(rec.get("value") or "").strip()
            if not val:
                continue
            dep = canonical_slot(rec.get("depends_on_slot"))
            prev = active.get(slot)
            prev_val = prev["value"] if prev is not None else None
            cat = rec.get("category") or (prev.get("category") if prev else None)

            if dep:
                old_dep = slot_dep.get(slot)
                if old_dep and old_dep != dep:
                    deps_by_upstream[old_dep].discard(slot)
                slot_dep[slot] = dep
                deps_by_upstream[dep].add(slot)
            elif prev is not None and prev_val == val and slot_dep.get(slot):
                dep = slot_dep[slot]
            elif prev is not None and prev_val != val and not dep:
                # Explicit direct replacement of slot without stating dependency clears stale dependency unless kept
                old_dep = slot_dep.pop(slot, None)
                if old_dep:
                    deps_by_upstream[old_dep].discard(slot)

            s_nid = _add_node("state", slot, f"{slot} = {val}", s_idx, t_idx)
            old_nid = latest_nid_by_slot.get(slot)
            if old_nid and prev_val is not None and prev_val != val:
                edges.append({"source_nid": s_nid, "target_nid": old_nid, "kind": "corrects"})
            elif old_nid and prev_val == val:
                edges.append({"source_nid": s_nid, "target_nid": old_nid, "kind": "supplements"})
            if dep and dep in latest_nid_by_slot:
                edges.append({"source_nid": s_nid, "target_nid": latest_nid_by_slot[dep], "kind": "requires"})
            latest_nid_by_slot[slot] = s_nid

            active[slot] = {
                "slot": slot,
                "value": val,
                "session_idx": s_idx,
                "turn_idx": t_idx,
                "depends_on_slot": dep or None,
                "category": cat,
                "via_cascade": False,
                "nid": s_nid,
            }
            w_up.pop(slot, None)
            deleted.pop(slot, None)
            if not history[slot] or history[slot][-1] != val:
                history[slot].append(val)

            if prev_val is not None and prev_val != val:
                _propagate_from(slot, s_idx, t_idx)
        elif op == "delete":
            prev = active.pop(slot, None)
            prev_w = w_up.pop(slot, None)
            prior_val = (
                prev["value"]
                if prev is not None
                else (prev_w["prior_value"] if prev_w is not None else (history[slot][-1] if history.get(slot) else None))
            )
            cat = prev.get("category") if prev is not None else (prev_w.get("category") if prev_w is not None else None)
            del_nid = _add_node("deleted", slot, f"DELETED {slot} (prior={prior_val!r})", s_idx, t_idx)
            old_nid = latest_nid_by_slot.get(slot)
            if old_nid:
                edges.append({"source_nid": del_nid, "target_nid": old_nid, "kind": "corrects"})
            latest_nid_by_slot[slot] = del_nid
            deleted[slot] = {
                "slot": slot,
                "prior_value": prior_val,
                "session_idx": s_idx,
                "turn_idx": t_idx,
                "category": cat,
                "nid": del_nid,
            }
            # Downstream dependents of an explicitly deleted slot also lose their prerequisite
            for dst in sorted(deps_by_upstream.get(slot, set())):
                if dst in active and slot_dep.get(dst) == slot:
                    cur_e = active.pop(dst)
                    w_up[dst] = {
                        "slot": dst,
                        "prior_value": cur_e["value"],
                        "invalidated_by": slot,
                        "root_cause": slot,
                        "session_idx": s_idx,
                        "prior_turn_idx": cur_e["turn_idx"],
                        "category": cur_e.get("category"),
                    }

    return {
        "horizon_t": int(horizon_t),
        "active": active,
        "w_up": w_up,
        "deleted": deleted,
        "history": dict(history),
        "rules_by_trigger": {k: dict(v) for k, v in rules_by_trigger.items()},
        "nodes": nodes,
        "edges": edges,
        "latest_nid_by_slot": latest_nid_by_slot,
    }


def count_closure_aware(records: list[dict], horizon_t: int, category: str | None = None) -> int:
    """CountClosureAware: counts active frontier entities at horizon T, excluding deleted AND W^↑_T entries."""
    state = resolve_smash_state_at_t(records, horizon_t=horizon_t)
    items = list(state["active"].values())
    if category is not None:
        items = [x for x in items if x.get("category") == category]
    return len(items)


def count_row_level(records: list[dict], horizon_t: int, category: str | None = None) -> int:
    """CountRowLevel: counts single-key active rows (leaks W^↑_T upstream-invalidated entries)."""
    state = resolve_row_level_state_at_t(records, horizon_t=horizon_t)
    items = list(state["active"].values())
    if category is not None:
        items = [x for x in items if x.get("category") == category]
    return len(items)


# --------------------------------------------------------------------------- Paired McNemar & Cluster Bootstrap 95% CIs
def mcnemar_exact_p(n_a_only: int, n_b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (n_a_only vs n_b_only)."""
    n = int(n_a_only) + int(n_b_only)
    if n == 0:
        return 1.0
    k = min(int(n_a_only), int(n_b_only))
    # Compute cumulative binomial tail sum_{i=0..k} C(n, i) / 2^n safely in log space
    log_half_n = -n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half_n)
    return min(1.0, 2.0 * tail)


def paired_mcnemar_and_bootstrap(
    scores_a: list[int | float],
    scores_b: list[int | float],
    *,
    clusters: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute paired difference (A - B), exact McNemar p-value, and episode-cluster bootstrap 95% CI."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    n = len(scores_a)
    if n == 0:
        return {
            "n": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "a_only": 0,
            "b_only": 0,
            "mcnemar_p": 1.0,
        }

    mean_a = sum(scores_a) / n
    mean_b = sum(scores_b) / n
    diff = mean_a - mean_b
    a_only = sum(1 for a, b in zip(scores_a, scores_b) if a >= 0.5 and b < 0.5)
    b_only = sum(1 for a, b in zip(scores_a, scores_b) if b >= 0.5 and a < 0.5)
    p_val = mcnemar_exact_p(a_only, b_only)

    rng = random.Random(seed)
    if clusters is not None and len(clusters) == n:
        by_cl: dict[str, list[int]] = collections.defaultdict(list)
        for idx, cid in enumerate(clusters):
            by_cl[str(cid)].append(idx)
        cl_keys = sorted(by_cl.keys())
        m_cl = len(cl_keys)
        diffs: list[float] = []
        for _ in range(n_boot):
            tot_diff = 0.0
            tot_cnt = 0
            for _ in range(m_cl):
                ck = cl_keys[rng.randrange(m_cl)]
                for i in by_cl[ck]:
                    tot_diff += float(scores_a[i]) - float(scores_b[i])
                    tot_cnt += 1
            diffs.append(tot_diff / max(1, tot_cnt))
    else:
        diffs = []
        for _ in range(n_boot):
            s = sum(float(scores_a[rng.randrange(n)]) - float(scores_b[rng.randrange(n)]) for _ in range(n))
            diffs.append(s / n)

    diffs.sort()
    lo_idx = max(0, min(len(diffs) - 1, int(0.025 * len(diffs))))
    hi_idx = max(0, min(len(diffs) - 1, int(0.975 * len(diffs))))
    return {
        "n": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "diff": round(diff, 6),
        "ci95_low": round(diffs[lo_idx], 6),
        "ci95_high": round(diffs[hi_idx], 6),
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_p": p_val,
    }


def single_arm_cluster_ci(
    scores: list[int | float],
    *,
    clusters: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    n = len(scores)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals: list[float] = []
    if clusters is not None and len(clusters) == n:
        by_cl: dict[str, list[int]] = collections.defaultdict(list)
        for idx, cid in enumerate(clusters):
            by_cl[str(cid)].append(idx)
        cl_keys = sorted(by_cl.keys())
        m_cl = len(cl_keys)
        for _ in range(n_boot):
            tot, cnt = 0.0, 0
            for _ in range(m_cl):
                ck = cl_keys[rng.randrange(m_cl)]
                for i in by_cl[ck]:
                    tot += float(scores[i])
                    cnt += 1
            vals.append(tot / max(1, cnt))
    else:
        for _ in range(n_boot):
            vals.append(sum(float(scores[rng.randrange(n)]) for _ in range(n)) / n)
    vals.sort()
    return (
        round(vals[int(0.025 * len(vals))], 6),
        round(vals[int(0.975 * len(vals))], 6),
    )
