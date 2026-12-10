"""Core session hypergraph E, flock-safe spend ledger, SWE-ContextBench Lite loader,
zero-leakage auditor, and deterministic ground-truth patch-plan evaluator.

Hard spend & safety invariants:
- CODE_CAP = $2.60 (OWNER_CAP = $2.80), enforced via pre-dispatch flock-safe Ledger.
- LEDGER defaults to dry=True ($0.00 offline unit test safety).
- Allowed models via local Magpie gateway http://127.0.0.1:3425/v1/chat/completions (Bearer magpie):
  - catsco/deepseek-flash (input=0.15, output=0.60, cache_read=0.003 per 1M tokens)
  - zai/glm-5.3-flash (input=0.15, output=0.50, cache_read=0.03 per 1M tokens)
"""
from __future__ import annotations

import collections
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_REAL_TIME = time.time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

RUN_DIR = ROOT / "runs" / "compacted-hypergraph"
LEDGER_PATH = RUN_DIR / "ledger_chg.jsonl"
SWECTX_CACHE_PATH = RUN_DIR / "swectx_lite_raw_cache.json"
SWECTX_DIR = ROOT / "runs" / "bench-recon" / "swectx"
CLBENCH_PY = ROOT / "runs" / "cl-bench" / ".venv" / "bin" / "python"

GO_MAIN = ROOT / "experiments" / "beam-unified" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

CODE_CAP = 2.60
OWNER_CAP = 2.80

GATEWAY_URL = os.environ.get("SMASH_GATEWAY_URL", "http://127.0.0.1:3425/v1/chat/completions")
GATEWAY_AUTH = os.environ.get("SMASH_GATEWAY_AUTH", "Bearer magpie")

ALLOWED_MODELS = ("catsco/deepseek-flash", "zai/glm-5.3-flash")
MODEL_PRICES: dict[str, dict[str, float]] = {
    "catsco/deepseek-flash": {"input": 0.15, "output": 0.60, "cache_read": 0.003},
    "zai/glm-5.3-flash": {"input": 0.15, "output": 0.50, "cache_read": 0.03},
}

STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "when", "where", "what",
        "which", "into", "return", "returns", "true", "false", "none", "self", "cls",
        "def", "class", "import", "pass", "else", "elif", "raise", "assert", "test",
        "tests", "should", "would", "could", "have", "has", "had", "does", "not",
        "only", "also", "using", "used", "use", "file", "files", "line", "lines",
    }
)


class DryRunCall(RuntimeError):
    """Raised when an LLM call is attempted while Ledger.dry is True ($0 safety)."""


class BudgetStop(RuntimeError):
    """Raised when cumulative settled + reserved spend would exceed CODE_CAP."""


def nb(text: str) -> int:
    return len((text or "").encode("utf-8"))


def sha256_hex(data: str | bytes) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_prefixed(data: str | bytes) -> str:
    return "sha256:" + sha256_hex(data)


def go_main_sha() -> str:
    return sha256_hex(GO_MAIN.read_bytes()) if GO_MAIN.exists() else ""


def clip_utf8_exact(text: str, max_bytes: int) -> str:
    """Clip UTF-8 text cleanly on codepoint boundary to strictly <= max_bytes."""
    if max_bytes <= 0:
        return ""
    raw = (text or "").encode("utf-8")
    if len(raw) <= max_bytes:
        return text or ""
    if max_bytes <= 3:
        return "." * max_bytes
    cut = max_bytes - 3
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8", errors="ignore") + "..."


def parse_json_loose(content: str) -> Any:
    """Parse JSON object from model output, tolerating markdown code fences or prose."""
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
    raise ValueError("no valid JSON object found in model output")


# ============================================================================
# Pre-Dispatch Flock-Safe Spend Ledger
# ============================================================================


class Ledger:
    """Flock-safe pre-dispatch reservation ledger (defaults to dry=True -> $0.00)."""

    def __init__(
        self,
        path: Path | None = None,
        cap: float = CODE_CAP,
        price: dict[str, dict[str, float]] | None = None,
        dry: bool = True,
    ) -> None:
        self.path = path
        self.cap = float(cap)
        self.price = dict(MODEL_PRICES if price is None else price)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict[str, Any]] = {}
        self._id_alias: dict[str, str] = {}
        self._off = 0
        if self.path is not None:
            self._sync()

    class _Flock:
        def __init__(self, p: Path | None) -> None:
            self.p = p
            self.fh = None

        def __enter__(self):
            if self.p is not None:
                self.p.parent.mkdir(parents=True, exist_ok=True)
                self.fh = open(str(self.p) + ".lock", "a", encoding="utf-8")
                fcntl.flock(self.fh, fcntl.LOCK_EX)
            return self

        def __exit__(self, *_args) -> None:
            if self.fh is not None:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()

    def _sync(self) -> None:
        if self.path is None or not self.path.exists():
            return
        st_size = self.path.stat().st_size
        if st_size < self._off:
            self._off = 0
            self.rows.clear()
            self._id_alias.clear()
        with self.path.open("rb") as fh:
            fh.seek(self._off)
            buf = fh.read()
        end = buf.rfind(b"\n") + 1
        for idx_ln, ln in enumerate(buf[:end].decode("utf-8", errors="replace").splitlines()):
            if ln.strip():
                r = json.loads(ln)
                raw_id = r["id"]
                if r.get("state") == "in_flight":
                    existing = self.rows.get(raw_id)
                    if existing is not None and existing.get("state") in ("settled", "failed"):
                        alias = f"{raw_id}@{self._off + idx_ln}"
                        self._id_alias[raw_id] = alias
                        self.rows[alias] = r
                    else:
                        self._id_alias.pop(raw_id, None)
                        self.rows[raw_id] = r
                else:
                    target_key = self._id_alias.pop(raw_id, raw_id)
                    existing = self.rows.get(target_key)
                    if existing is not None and existing.get("state") == "settled" and r.get("state") == "settled" and existing != r:
                        target_key = f"{raw_id}@{self._off + idx_ln}"
                    self.rows[target_key] = r
        self._off += end

    @staticmethod
    def cached_tokens(usage: dict | None) -> int:
        if not usage:
            return 0
        return int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )

    def usd(self, model: str, usage: dict | None) -> float:
        if model not in self.price:
            raise ValueError(f"Disallowed model: {model!r}")
        if not usage:
            return 0.0
        p = self.price[model]
        c = self.cached_tokens(usage)
        p_tok = max(0, int(usage.get("prompt_tokens", 0)) - c)
        o_tok = int(usage.get("completion_tokens", 0))
        return (p_tok * p["input"] + c * p["cache_read"] + o_tok * p["output"]) / 1e6

    def reserve_for(self, body: dict) -> float:
        model = body.get("model", "")
        if model not in self.price:
            raise ValueError(f"Disallowed model: {model!r}")
        p = self.price[model]
        est_in_toks = math.ceil(nb(json.dumps(body, ensure_ascii=False)) / 2.5)
        max_out_toks = int(body.get("max_tokens") or 2048)
        return (est_in_toks * p["input"] + max_out_toks * p["output"]) / 1e6

    def _is_active_inflight(self, r: dict[str, Any], now_ts: float | None = None) -> bool:
        if r.get("state") != "in_flight":
            return False
        now = _REAL_TIME() if now_ts is None else now_ts
        ts = float(r.get("ts") or now)
        return 0.0 <= (now - ts) <= 600.0

    def committed(self) -> float:
        now = _REAL_TIME()
        return sum(
            float(r["usd"]) if r["state"] == "settled" else float(r["reserve"])
            for r in self.rows.values()
            if r["state"] == "settled" or self._is_active_inflight(r, now)
        )

    def settled(self, phase: str | None = None) -> float:
        with self._Flock(self.path):
            self._sync()
            return sum(
                float(r["usd"])
                for r in self.rows.values()
                if r["state"] == "settled" and (phase is None or r.get("phase") == phase)
            )

    def summary(self) -> dict[str, Any]:
        with self._Flock(self.path):
            self._sync()
            by_phase: dict[str, float] = collections.defaultdict(float)
            by_model: dict[str, float] = collections.defaultdict(float)
            counts: dict[str, int] = collections.Counter()
            prompt_toks = 0
            cached_toks = 0
            comp_toks = 0
            for r in self.rows.values():
                counts[r["state"]] += 1
                if r["state"] == "settled":
                    u = float(r.get("usd", 0.0))
                    by_phase[str(r.get("phase") or "unknown")] += u
                    by_model[str(r.get("model") or "unknown")] += u
                    usg = r.get("usage") or {}
                    prompt_toks += int(usg.get("prompt_tokens", 0))
                    cached_toks += self.cached_tokens(usg)
                    comp_toks += int(usg.get("completion_tokens", 0))
            tot = sum(by_model.values())
            return {
                "settled_usd": round(tot, 6),
                "code_cap_usd": self.cap,
                "owner_cap_usd": OWNER_CAP,
                "within_code_cap": tot <= self.cap + 1e-9,
                "states": dict(counts),
                "by_phase_usd": {k: round(v, 6) for k, v in sorted(by_phase.items())},
                "by_model_usd": {k: round(v, 6) for k, v in sorted(by_model.items())},
                "prompt_tokens": prompt_toks,
                "cached_tokens": cached_toks,
                "completion_tokens": comp_toks,
            }

    def _put(self, row: dict[str, Any]) -> None:
        self._sync()
        self.rows[row["id"]] = row
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            self._off = self.path.stat().st_size

    def reserve(self, body: dict, phase: str = "chg", meta: dict | None = None) -> dict[str, Any]:
        if self.dry:
            raise DryRunCall(f"LLM call blocked in dry mode ({phase})")
        res = self.reserve_for(body)
        safe_meta = {k: v for k, v in (meta or {}).items() if k not in ("id", "phase", "model", "reserve", "state", "usd")}
        row = {
            **safe_meta,
            "id": os.urandom(8).hex(),
            "phase": phase,
            "model": body["model"],
            "reserve": round(res, 8),
            "ts": round(_REAL_TIME(), 3),
        }
        with self.cond:
            while True:
                with self._Flock(self.path):
                    self._sync()
                    if self.halt:
                        raise BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        in_row = {**row, "state": "in_flight", "usd": 0.0}
                        self._put(in_row)
                        return in_row
                    if not any(self._is_active_inflight(r) for r in self.rows.values()):
                        self.halt = (
                            f"BudgetStop: committed ${cur:.6f} + reserve ${res:.6f} > cap ${self.cap:.2f}"
                        )
                        self.cond.notify_all()
                        raise BudgetStop(self.halt)
                self.cond.wait(timeout=0.5)

    def settle(self, row: dict[str, Any], status: int, env: dict | None, latency_s: float = 0.0) -> float:
        with self.cond:
            with self._Flock(self.path):
                if status == 200 and isinstance(env, dict):
                    u = env.get("usage") or {}
                    c = self.usd(row["model"], u)
                    self._put(
                        {
                            **row,
                            "state": "settled",
                            "usd": round(c, 8),
                            "status": 200,
                            "latency_s": round(latency_s, 3),
                            "usage": {
                                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                                "cached_tokens": self.cached_tokens(u),
                                "completion_tokens": int(u.get("completion_tokens", 0)),
                            },
                        }
                    )
                    self.cond.notify_all()
                    return c
                self._put(
                    {
                        **row,
                        "state": "failed",
                        "usd": 0.0,
                        "status": int(status),
                        "latency_s": round(latency_s, 3),
                    }
                )
            self.cond.notify_all()
            return 0.0


LEDGER = Ledger(path=LEDGER_PATH, cap=CODE_CAP, dry=True)


def chat_completion(
    model: str,
    messages: list[dict[str, str]],
    phase: str = "chg",
    max_tokens: int = 4096,
    temperature: float = 0.0,
    seed: int = 0,
    json_object: bool = False,
    reasoning_effort: str | None = "low",
    meta: dict | None = None,
    ledger: Ledger | None = None,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Execute one pre-dispatch budget-guarded chat completion against local Magpie gateway."""
    led = LEDGER if ledger is None else ledger
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Model {model!r} not in ALLOWED_MODELS={ALLOWED_MODELS}")

    include_effort = (model in ALLOWED_MODELS) and (reasoning_effort is not None)
    cur_effort = reasoning_effort
    use_json_fmt = bool(json_object)
    cur_max_tokens = int(max_tokens)
    disable_thinking = False
    last_err: Any = None
    for attempt in range(max_retries):
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": cur_max_tokens,
        }
        if disable_thinking:
            body["thinking"] = {"type": "disabled"}
        elif include_effort and cur_effort is not None:
            body["reasoning_effort"] = cur_effort
        if use_json_fmt:
            body["response_format"] = {"type": "json_object"}
        row = led.reserve(body, phase=phase, meta={**(meta or {}), "attempt": attempt})
        t0 = time.monotonic()
        status = 599
        env: Any = None
        try:
            req = urllib.request.Request(
                GATEWAY_URL,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": GATEWAY_AUTH},
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                status = resp.status
                env = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            status = e.code
            raw_err = e.read().decode("utf-8", errors="replace")[:1500]
            env = {"error": raw_err}
            if status == 400 and (disable_thinking or include_effort or use_json_fmt):
                if disable_thinking:
                    disable_thinking = False
                    cur_effort = "low"
                elif include_effort and cur_effort == "none":
                    disable_thinking = True
                elif include_effort:
                    include_effort = False
                else:
                    use_json_fmt = False
        except Exception as e:  # noqa: BLE001
            status = 599
            env = {"error": repr(e)[:1500]}
        dt = time.monotonic() - t0

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            cost_usd = led.settle(row, 200, env, latency_s=dt)
            msg = env["choices"][0].get("message") or {}
            content = msg.get("content") or ""
            finish_reason = env["choices"][0].get("finish_reason")
            if finish_reason == "length" and not content.strip() and attempt < max_retries - 1:
                # Switch to non-thinking / higher ceiling on retry so deterministic T=0 thinking loops never starve JSON output
                cur_max_tokens = max(cur_max_tokens, 8192)
                if cur_effort != "none" and not disable_thinking:
                    cur_effort = "none"
                else:
                    disable_thinking = True
                continue
            return {
                "content": content,
                "reasoning_content": msg.get("reasoning_content") or "",
                "usage": env.get("usage") or {},
                "cost_usd": cost_usd,
                "latency_s": round(dt, 3),
                "model": model,
                "finish_reason": finish_reason,
            }

        led.settle(row, status, None, latency_s=dt)
        last_err = (status, env)
        if status in (401, 403, 404):
            break
        if status == 400 and not include_effort and attempt >= 1:
            break
        time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Gateway chat_completion failed for {model}: {last_err}")


# ============================================================================
# Non-Degenerate Session Hypergraph E (Signal 2 + Signal 3)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class ArtifactNode:
    node_id: str
    kind: str  # query | message | tool_call | turn_result | checkpoint
    text: str
    entities: tuple[str, ...] = ()
    byte_hash: str = ""

    def __post_init__(self) -> None:
        if not self.byte_hash:
            object.__setattr__(self, "byte_hash", sha256_prefixed(self.text))


@dataclasses.dataclass(frozen=True)
class Hyperedge:
    call_id: str
    vis_ids: tuple[str, ...]
    out_ids: tuple[str, ...]
    checkpoint_ref: str | None = None


@dataclasses.dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    revision: str
    session_id: str
    previous_checkpoint_ref: str | None
    summary_node_id: str
    summary_sha256: str
    covered_node_ids: tuple[str, ...]
    covered_subgraph_hash: str
    last_message_refs: tuple[str, ...]


class CompactedSessionHypergraph:
    """Directed multi-output Session Hypergraph E with checkpoint ancestry & sibling isolation."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.nodes: dict[str, ArtifactNode] = {}
        self.node_order: list[str] = []
        self.hyperedges: dict[str, Hyperedge] = {}
        self.out_to_hyperedge: dict[str, str] = {}
        self.func_edges: dict[str, str] = {}      # tool_call -> turn_result
        self.rev_func_edges: dict[str, str] = {}  # turn_result -> tool_call
        self.checkpoints: dict[str, CheckpointRecord] = {}

    def add_node(self, node: ArtifactNode) -> None:
        if node.node_id not in self.nodes:
            self.node_order.append(node.node_id)
        self.nodes[node.node_id] = node

    def add_func_edge(self, call_node_id: str, result_node_id: str) -> None:
        self.func_edges[call_node_id] = result_node_id
        self.rev_func_edges[result_node_id] = call_node_id

    def register_checkpoint(self, cp: CheckpointRecord) -> None:
        if cp.summary_node_id not in self.nodes:
            raise ValueError("missing summary node")
        if self.nodes[cp.summary_node_id].byte_hash != cp.summary_sha256:
            raise ValueError("checkpoint summary sha256 mismatch")
        for lm in cp.last_message_refs:
            if lm not in self.out_to_hyperedge:
                raise ValueError(f"forged or non-output last_message_ref: {lm}")
        for nid in cp.covered_node_ids:
            if nid not in self.nodes:
                raise ValueError(f"covered node missing: {nid}")
        if cp.previous_checkpoint_ref is not None and cp.previous_checkpoint_ref not in self.checkpoints:
            raise ValueError("previous_checkpoint_ref missing")
        self.checkpoints[cp.checkpoint_id] = cp

    def add_hyperedge(self, h: Hyperedge) -> None:
        if h.checkpoint_ref is not None:
            cp = self.checkpoints.get(h.checkpoint_ref)
            if cp is None:
                raise ValueError("unknown checkpoint_ref")
            if cp.summary_node_id not in h.vis_ids:
                raise ValueError("checkpoint summary must appear in vis_ids")
            if self.nodes[cp.summary_node_id].byte_hash != cp.summary_sha256:
                raise ValueError("checkpoint summary hash drift")
            for lm in cp.last_message_refs:
                if lm not in self.out_to_hyperedge:
                    raise ValueError("forged last_message_ref")
        self.hyperedges[h.call_id] = h
        for oid in h.out_ids:
            self.out_to_hyperedge[oid] = h.call_id

    def recursive_covered_nodes(self, cp_id: str) -> set[str]:
        out: set[str] = set()
        cur: str | None = cp_id
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            cp = self.checkpoints[cur]
            out.update(cp.covered_node_ids)
            cur = cp.previous_checkpoint_ref
        return out

    def backtrack_from_anchor(self, anchor_id: str, entity_filter: str | None = None) -> dict[str, Any]:
        """Backtrack across hyperedges and compaction checkpoints while isolating out parallel siblings."""
        entry = self.rev_func_edges.get(anchor_id, anchor_id)
        if entry not in self.out_to_hyperedge:
            raise KeyError(f"Anchor {anchor_id!r} (entry={entry!r}) is not a hyperedge output")
        hid0 = self.out_to_hyperedge[entry]
        h0 = self.hyperedges[hid0]
        disclosed_now = set(h0.vis_ids)

        # Track which output(s) justified visiting each hyperedge so co-emitted parallel siblings stay excluded
        excluded_siblings: set[str] = set()
        reachable_ancestors: list[str] = []

        # Queue items: (hyperedge_id, active_out_id)
        queue: list[tuple[str, str]] = [(hid0, entry)]
        visited_pairs: set[tuple[str, str]] = set()

        while queue:
            cur_hid, active_out = queue.pop(0)
            if (cur_hid, active_out) in visited_pairs:
                continue
            visited_pairs.add((cur_hid, active_out))
            ch = self.hyperedges[cur_hid]

            # Signal 2: exclude co-emitted parallel sibling outputs o' in Out(m) \ {active_out}
            for sib in ch.out_ids:
                if sib != active_out:
                    excluded_siblings.add(sib)
                    if sib in self.func_edges:
                        excluded_siblings.add(self.func_edges[sib])

            for vid in ch.vis_ids:
                if vid in excluded_siblings:
                    continue
                if vid not in reachable_ancestors:
                    reachable_ancestors.append(vid)
                src_out = self.rev_func_edges.get(vid, vid)
                if src_out in self.out_to_hyperedge:
                    queue.append((self.out_to_hyperedge[src_out], src_out))

            # Signal 3: cross compaction checkpoint boundary via last_message_refs / frontier_refs
            if ch.checkpoint_ref is not None:
                cp = self.checkpoints[ch.checkpoint_ref]
                for lm in cp.last_message_refs:
                    if lm not in reachable_ancestors:
                        reachable_ancestors.append(lm)
                    queue.append((self.out_to_hyperedge[lm], lm))

        # Remove any node that was never directly in a causal vis chain and only existed as an excluded sibling
        causal_vis_set = set(reachable_ancestors)
        excluded_final = sorted(excluded_siblings - causal_vis_set)

        turn_results = [
            nid
            for nid in reachable_ancestors
            if self.nodes[nid].kind == "turn_result"
            and (entity_filter is None or entity_filter in self.nodes[nid].entities)
        ]
        window_results = [
            nid
            for nid in disclosed_now
            if self.nodes[nid].kind == "turn_result"
            and (entity_filter is None or entity_filter in self.nodes[nid].entities)
        ]
        return {
            "disclosed_now": sorted(disclosed_now),
            "excluded_siblings": excluded_final,
            "reachable_ancestors": reachable_ancestors,
            "reachable_turn_results": turn_results,
            "post_compaction_window_turn_results": window_results,
        }


# ============================================================================
# Study 1: SWE-ContextBench Lite Loader & Compacted-SWE Session Builder
# ============================================================================


def _read_swectx_raw() -> dict[str, list[dict[str, Any]]]:
    """Load SWE-ContextBench Lite tables via pyarrow or cached JSON via cl-bench venv."""
    if SWECTX_CACHE_PATH.exists():
        return json.loads(SWECTX_CACHE_PATH.read_text(encoding="utf-8"))

    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        data = {
            "experience": pq.read_table(SWECTX_DIR / "SWEContextBench_Lite_Experience.parquet").to_pylist(),
            "related": pq.read_table(SWECTX_DIR / "SWEContextBench_Related_Lite.parquet").to_pylist(),
            "links": pq.read_table(SWECTX_DIR / "SWEContextBench_Relationship.parquet").to_pylist(),
        }
    except ImportError:
        script = (
            "import pyarrow.parquet as pq, json, sys\n"
            f"d = {str(SWECTX_DIR)!r}\n"
            "out = {\n"
            "  'experience': pq.read_table(d + '/SWEContextBench_Lite_Experience.parquet').to_pylist(),\n"
            "  'related': pq.read_table(d + '/SWEContextBench_Related_Lite.parquet').to_pylist(),\n"
            "  'links': pq.read_table(d + '/SWEContextBench_Relationship.parquet').to_pylist(),\n"
            "}\n"
            "sys.stdout.write(json.dumps(out, default=str))\n"
        )
        proc = subprocess.run(
            [str(CLBENCH_PY), "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(proc.stdout)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    SWECTX_CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    return data


def _is_doc_or_changelog(path: str) -> bool:
    p = path.lower()
    if p.startswith(("docs/", "doc/")):
        return True
    base = p.rsplit("/", 1)[-1]
    if base.startswith(("changes", "changelog", "whatsnew", "release")):
        return True
    return p.endswith((".rst", ".md", ".txt"))


def parse_unified_patch(patch_text: str, code_only: bool = True) -> dict[str, Any]:
    """Deterministically extract modified files, symbols, hunks, and added identifiers from a git patch."""
    all_files: list[str] = []
    code_files: list[str] = []
    symbols: list[str] = []
    added_lines: list[str] = []
    hunks_by_file: dict[str, list[str]] = collections.defaultdict(list)

    cur_file = ""
    cur_is_code = False
    cur_hunk: list[str] = []

    def _flush_hunk() -> None:
        if cur_file and cur_hunk:
            hunks_by_file[cur_file].append("\n".join(cur_hunk))
            cur_hunk.clear()

    for ln in (patch_text or "").splitlines():
        if ln.startswith("diff --git "):
            _flush_hunk()
            m = re.search(r" b/(\S+)$", ln)
            cur_file = m.group(1) if m else ""
            if cur_file and cur_file not in all_files:
                all_files.append(cur_file)
            cur_is_code = bool(cur_file) and not _is_doc_or_changelog(cur_file)
            if cur_is_code and cur_file not in code_files:
                code_files.append(cur_file)
        elif ln.startswith("@@"):
            _flush_hunk()
            cur_hunk.append(ln)
            if not code_only or cur_is_code:
                m = re.search(r"@@ .*? @@\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
                if m and m.group(1) not in symbols:
                    symbols.append(m.group(1))
        elif cur_hunk:
            cur_hunk.append(ln)
            if (not code_only or cur_is_code) and ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
                for m in re.finditer(r"\b(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln[1:]):
                    if m.group(1) not in symbols:
                        symbols.append(m.group(1))
                if ln.startswith("+"):
                    added_lines.append(ln[1:])
    _flush_hunk()

    target_files = code_files if (code_only and code_files) else all_files
    # Extract informative code identifiers from added lines
    kw_counts: collections.Counter[str] = collections.Counter()
    for aln in added_lines:
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", aln):
            low = tok.lower()
            if low not in STOPWORDS:
                kw_counts[tok] += 1
    keywords = [k for k, _ in kw_counts.most_common(24)]

    return {
        "all_files": all_files,
        "code_files": target_files,
        "symbols": symbols,
        "hunks_by_file": dict(hunks_by_file),
        "keywords": keywords,
    }


def _parse_f2p(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [raw.strip()]
    return []


def load_compacted_swe_dataset() -> dict[str, list[dict[str, Any]]]:
    """Select a clean, deterministic evaluation set of 60 paired (experience_PR, related_PR) tasks:
    10 frozen dev pairs + 50 locked held-out confirmation pairs across real GitHub repos.
    """
    raw = _read_swectx_raw()
    exp_by_id = {r["instance_id"]: r for r in raw["experience"]}
    rel_by_id = {r["instance_id"]: r for r in raw["related"]}

    seen_rel: set[str] = set()
    shared_pool: list[dict[str, Any]] = []
    pkg_pool: list[dict[str, Any]] = []

    sorted_links = sorted(
        raw["links"],
        key=lambda x: (str(x.get("related_instance_id", "")), str(x.get("experience_instance_id", ""))),
    )
    for lk in sorted_links:
        eid = lk["experience_instance_id"]
        rid = lk["related_instance_id"]
        if eid not in exp_by_id or rid not in rel_by_id or rid in seen_rel or eid == rid:
            continue
        e_row = exp_by_id[eid]
        r_row = rel_by_id[rid]
        ep = parse_unified_patch(e_row.get("patch") or "", code_only=True)
        rp = parse_unified_patch(r_row.get("patch") or "", code_only=True)
        etp = parse_unified_patch(e_row.get("test_patch") or "", code_only=False)
        rtp = parse_unified_patch(r_row.get("test_patch") or "", code_only=False)
        if not ep["code_files"] or not rp["code_files"] or not rp["symbols"]:
            continue

        seen_rel.add(rid)
        f2p_rel = _parse_f2p(r_row.get("FAIL_TO_PASS"))
        f2p_exp = _parse_f2p(e_row.get("FAIL_TO_PASS"))

        # Include test-name identifiers in patch keywords for deterministic mechanism rubric
        f2p_toks: list[str] = []
        for tname in f2p_rel:
            leaf = tname.split("::")[-1].split("[")[0]
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", leaf):
                if tok.lower() not in STOPWORDS and tok not in f2p_toks:
                    f2p_toks.append(tok)

        rec = {
            "pair_id": f"{eid}__TO__{rid}",
            "repo": r_row["repo"],
            "experience_instance_id": eid,
            "related_instance_id": rid,
            "exp_problem_statement": (e_row.get("problem_statement") or "").strip(),
            "rel_problem_statement": (r_row.get("problem_statement") or "").strip(),
            "exp_patch": e_row.get("patch") or "",
            "exp_test_patch": e_row.get("test_patch") or "",
            "rel_patch": r_row.get("patch") or "",
            "rel_test_patch": r_row.get("test_patch") or "",
            "exp_code_files": ep["code_files"],
            "exp_all_files": ep["all_files"],
            "exp_symbols": ep["symbols"],
            "exp_test_files": etp["all_files"],
            "exp_test_symbols": etp["symbols"],
            "exp_f2p": f2p_exp,
            "rel_code_files": rp["code_files"],
            "rel_all_files": rp["all_files"],
            "rel_symbols": rp["symbols"],
            "rel_test_files": rtp["all_files"],
            "rel_f2p": f2p_rel,
            "rel_patch_keywords": (rp["keywords"] + f2p_toks)[:24],
            "shared_code_files": sorted(set(ep["code_files"]) & set(rp["code_files"])),
        }
        if rec["shared_code_files"]:
            shared_pool.append(rec)
        else:
            pkg_pool.append(rec)

    # Stratified deterministic selection of 60 pairs across repos:
    # prioritize multi-repo diversity first, taking 44 shared-module pairs + 16 cross-file package pairs = 60
    def _round_robin_by_repo(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        by_repo: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in sorted(pool, key=lambda r: (r["repo"], r["related_instance_id"])):
            by_repo[item["repo"]].append(item)
        out: list[dict[str, Any]] = []
        repos = sorted(by_repo)
        idx = 0
        while len(out) < k and any(by_repo.values()):
            rp_name = repos[idx % len(repos)]
            if by_repo[rp_name]:
                out.append(by_repo[rp_name].pop(0))
            idx += 1
        return out

    chosen_shared = _round_robin_by_repo(shared_pool, 44)
    chosen_pkg = _round_robin_by_repo(pkg_pool, 60 - len(chosen_shared))
    selected_60 = sorted(chosen_shared + chosen_pkg, key=lambda r: (r["repo"], r["related_instance_id"]))
    assert len(selected_60) == 60, f"Expected 60 pairs, got {len(selected_60)}"

    # Deterministic 10 dev (every 6th item: indices 0, 6, 12, ..., 54) + 50 locked held-out
    dev: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    for i, item in enumerate(selected_60):
        if i % 6 == 0 and len(dev) < 10:
            dev.append({**item, "split": "dev"})
        else:
            heldout.append({**item, "split": "heldout"})
    assert len(dev) == 10 and len(heldout) == 50

    # Also build an experience-only distractor pool per repo (strictly from experience table, NEVER related!)
    exp_distractors: list[dict[str, Any]] = []
    for e_row in sorted(raw["experience"], key=lambda r: r["instance_id"]):
        ep = parse_unified_patch(e_row.get("patch") or "", code_only=True)
        etp = parse_unified_patch(e_row.get("test_patch") or "", code_only=False)
        if ep["code_files"]:
            exp_distractors.append(
                {
                    "instance_id": e_row["instance_id"],
                    "repo": e_row["repo"],
                    "code_files": ep["code_files"],
                    "symbols": ep["symbols"],
                    "test_files": etp["all_files"],
                    "test_symbols": etp["symbols"],
                    "patch_excerpt": clip_utf8_exact(e_row.get("patch") or "", 900),
                    "test_excerpt": clip_utf8_exact(e_row.get("test_patch") or "", 700),
                }
            )

    return {"dev": dev, "heldout": heldout, "exp_distractors": exp_distractors}


def _pick_experience_only_siblings(
    pair: dict[str, Any],
    all_pairs_or_distractors: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick 2 sibling distractor modules strictly from OTHER experience_PR artifacts (zero related_PR data)."""
    raw_ds = load_compacted_swe_dataset()["exp_distractors"]
    forbid_files = set(pair["exp_all_files"]) | set(pair["rel_all_files"]) | set(pair["rel_test_files"])
    same_repo = [
        d
        for d in raw_ds
        if d["repo"] == pair["repo"]
        and d["instance_id"] != pair["experience_instance_id"]
        and d["instance_id"] != pair["related_instance_id"]
        and not (set(d["code_files"]) & forbid_files)
    ]
    other_repo = [
        d
        for d in raw_ds
        if d["instance_id"] != pair["experience_instance_id"]
        and d["instance_id"] != pair["related_instance_id"]
        and not (set(d["code_files"]) & forbid_files)
    ]
    pool = same_repo if len(same_repo) >= 2 else (same_repo + other_repo)
    # Deterministic hash offset per experience_instance_id
    h = int(sha256_hex(pair["experience_instance_id"])[:8], 16)
    d1 = pool[h % len(pool)]
    d2 = pool[(h + 1) % len(pool)]
    return d1, d2


def _sanitize_issue_headline(problem_statement: str, forbid_files: list[str], forbid_syms: list[str]) -> str:
    """Create a realistic high-level ticket headline for checkpoint summary that omits low-level file/symbol names."""
    first_ln = next((ln.strip() for ln in problem_statement.splitlines() if ln.strip()), "Resolved repository issue")
    out = re.sub(r"\s+", " ", first_ln)[:140]
    for f in forbid_files:
        out = out.replace(f, "<module>")
        base = f.rsplit("/", 1)[-1]
        out = out.replace(base, "<module>")
    for sym in forbid_syms:
        if len(sym) >= 3:
            out = re.sub(rf"\b{re.escape(sym)}\b", "<symbol>", out)
    return out


def build_wave1_compacted_session(
    pair: dict[str, Any],
    all_pairs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a realistic two-wave compacted coding session hypergraph E + M0 strictly from experience_PR.

    Wave 1 includes:
    - q1: experience_PR problem_statement
    - Parallel sibling exploration hyperedge h1_explore: Vis={q1} -> Out={c1_target_inspect, c1_sib_module, c1_sib_tests}
    - Parallel patch + sibling style-lint hyperedge h1_patch: Vis={q1, c1_target_inspect, r1_target_inspect} -> Out={c1_patch_verify, c1_sib_lint}
    - Post-fix diagnostic/release housekeeping chatter leading to terminal commit m1_commit
    - Compaction Checkpoint cp1 summarizing high-level PR resolution while omitting low-level file/symbol invariants,
      anchored via last_message_refs=('m1_commit',)
    - Post-compaction workspace turns consuming cp1 (establishing 3-way separation: disclosed_now vs covered vs reachable)
    """
    eid = pair["experience_instance_id"]
    repo = pair["repo"]
    sib1, sib2 = _pick_experience_only_siblings(pair, all_pairs or [])

    g = CompactedSessionHypergraph(f"chg-{eid}")

    # 1. Wave-1 user issue query (strictly experience_PR)
    q1_txt = f"[Wave-1 Ticket {eid} in {repo}]\n{clip_utf8_exact(pair['exp_problem_statement'], 1400)}"
    g.add_node(ArtifactNode("q1", "query", q1_txt, tuple(pair["exp_code_files"])))

    # 2. Parallel exploration step: 1 causal target inspection + 2 co-emitted parallel sibling tool calls
    c1_tgt = ArtifactNode(
        "c1_target_inspect",
        "tool_call",
        f"inspect_files(repo={repo!r}, paths={pair['exp_code_files']!r})",
        tuple(pair["exp_code_files"] + pair["exp_symbols"]),
    )
    r1_tgt_body = (
        f"[Wave-1 Target Module Inspection | {eid}]\n"
        f"Repo: {repo}\n"
        f"Modified/inspected files: {', '.join(pair['exp_code_files'])}\n"
        f"Modified/inspected symbols: {', '.join(pair['exp_symbols']) if pair['exp_symbols'] else '(module-level)'}\n"
        f"Donor test files: {', '.join(pair['exp_test_files'][:3])}\n"
        f"Code context & hunks:\n{clip_utf8_exact(pair['exp_patch'], 1250)}"
    )
    r1_tgt = ArtifactNode(
        "r1_target_inspect",
        "turn_result",
        r1_tgt_body,
        tuple(pair["exp_code_files"] + pair["exp_symbols"]),
    )

    c1_sib_mod = ArtifactNode(
        "c1_sib_module",
        "tool_call",
        f"inspect_neighbor_files(repo={sib1['repo']!r}, paths={sib1['code_files']!r})",
        tuple(sib1["code_files"]),
    )
    r1_sib_mod = ArtifactNode(
        "r1_sib_module",
        "turn_result",
        (
            f"[Parallel Sibling Exploration A — Unrelated Module Scan]\n"
            f"Files scanned: {', '.join(sib1['code_files'])}\n"
            f"Symbols seen: {', '.join(sib1['symbols'][:6])}\n"
            f"Excerpt:\n{clip_utf8_exact(sib1['patch_excerpt'], 820)}"
        ),
        tuple(sib1["code_files"] + sib1["symbols"][:6]),
    )

    c1_sib_tst = ArtifactNode(
        "c1_sib_tests",
        "tool_call",
        f"grep_test_fixtures(paths={sib2['test_files'][:2]!r})",
        tuple(sib2["test_files"][:2]),
    )
    r1_sib_tst = ArtifactNode(
        "r1_sib_tests",
        "turn_result",
        (
            f"[Parallel Sibling Exploration B — Unrelated Test Fixture Grep]\n"
            f"Neighbor files: {', '.join(sib2['code_files'][:2] + sib2['test_files'][:2])}\n"
            f"Fixture symbols: {', '.join((sib2['symbols'] + sib2['test_symbols'])[:6])}\n"
            f"Excerpt:\n{clip_utf8_exact(sib2['test_excerpt'] or sib2['patch_excerpt'], 780)}"
        ),
        tuple(sib2["code_files"][:2]),
    )

    for n in (c1_tgt, r1_tgt, c1_sib_mod, r1_sib_mod, c1_sib_tst, r1_sib_tst):
        g.add_node(n)
    g.add_hyperedge(Hyperedge("h1_explore", ("q1",), ("c1_target_inspect", "c1_sib_module", "c1_sib_tests")))
    g.add_func_edge("c1_target_inspect", "r1_target_inspect")
    g.add_func_edge("c1_sib_module", "r1_sib_module")
    g.add_func_edge("c1_sib_tests", "r1_sib_tests")

    # 3. Wave-1 patch verification + parallel sibling lint check
    c1_patch = ArtifactNode(
        "c1_patch_verify",
        "tool_call",
        f"apply_and_run_tests(ticket={eid!r}, files={pair['exp_code_files']!r})",
        tuple(pair["exp_code_files"] + pair["exp_symbols"]),
    )
    r1_patch_body = (
        f"[Wave-1 Verified Patch & Regression Test Run | {eid}]\n"
        f"Patched files: {', '.join(pair['exp_code_files'])}\n"
        f"Patched symbols: {', '.join(pair['exp_symbols'])}\n"
        f"Ticket-specific test files: {', '.join(pair['exp_test_files'][:3])}\n"
        f"Ticket-specific FAIL_TO_PASS: {', '.join(pair['exp_f2p'][:3])}\n"
        f"Verified diff:\n{clip_utf8_exact(pair['exp_patch'], 1150)}\n"
        f"Test diff:\n{clip_utf8_exact(pair['exp_test_patch'], 450)}"
    )
    r1_patch = ArtifactNode(
        "r1_patch_verify",
        "turn_result",
        r1_patch_body,
        tuple(pair["exp_code_files"] + pair["exp_symbols"]),
    )

    c1_lint = ArtifactNode("c1_sib_lint", "tool_call", f"style_audit(paths={sib1['code_files']!r})")
    r1_lint = ArtifactNode(
        "r1_sib_lint",
        "turn_result",
        (
            f"[Parallel Sibling Lint & Coverage Digest]\n"
            f"Audited {len(sib1['code_files']) + len(sib2['code_files'])} neighbor modules "
            f"({', '.join(sib1['code_files'][:2] + sib2['code_files'][:2])}); "
            f"checked symbols {', '.join((sib1['symbols'] + sib2['symbols'])[:6])}. "
            f"Formatting conforms to repository style guide (0 flake8 errors, line-length <= 88).\n"
            f"Audited neighbor hunks:\n{clip_utf8_exact(sib1['patch_excerpt'], 820)}"
        ),
        tuple(sib1["code_files"][:2] + sib2["code_files"][:2]),
    )
    for n in (c1_patch, r1_patch, c1_lint, r1_lint):
        g.add_node(n)
    g.add_hyperedge(
        Hyperedge(
            "h1_patch",
            ("q1", "c1_target_inspect", "r1_target_inspect"),
            ("c1_patch_verify", "c1_sib_lint"),
        )
    )
    g.add_func_edge("c1_patch_verify", "r1_patch_verify")
    g.add_func_edge("c1_sib_lint", "r1_sib_lint")

    # 4. Pre-compaction CI/housekeeping chatter + terminal commit message m1_commit
    c1_ci = ArtifactNode("c1_ci_status", "tool_call", "check_ci_environment()")
    r1_ci = ArtifactNode(
        "r1_ci_status",
        "turn_result",
        (
            f"[CI Runner Telemetry | {repo}]\n"
            "Python virtual environment clean; pytest worker pool warm (8 workers, 0 flaky retries); "
            "git working tree clean and ready for branch commit."
        ),
    )
    m1_commit = ArtifactNode(
        "m1_commit",
        "message",
        f"Committed verified fix for {eid} in {repo}; regression suite passed cleanly.",
    )
    for n in (c1_ci, r1_ci, m1_commit):
        g.add_node(n)
    g.add_hyperedge(
        Hyperedge(
            "h1_housekeep",
            ("q1", "c1_patch_verify", "r1_patch_verify"),
            ("c1_ci_status",),
        )
    )
    g.add_func_edge("c1_ci_status", "r1_ci_status")
    g.add_hyperedge(
        Hyperedge(
            "h1_commit",
            ("q1", "c1_patch_verify", "r1_patch_verify", "c1_ci_status", "r1_ci_status"),
            ("m1_commit",),
        )
    )

    # 5. Lossy Context Compaction Checkpoint cp1 (omits low-level file paths & symbol names!)
    safe_headline = _sanitize_issue_headline(
        pair["exp_problem_statement"],
        pair["exp_all_files"] + pair["exp_test_files"],
        pair["exp_symbols"] + pair["exp_test_symbols"],
    )
    cp_summary_text = (
        f"[Compacted Session Checkpoint cp1 | {repo}]\n"
        f"Prior wave resolved upstream ticket {eid} (\"{safe_headline}\"), ran regression tests, "
        f"and recorded clean commit anchor m1_commit. Low-level tool outputs were compacted."
    )
    cp_node = ArtifactNode("cp1_sum", "checkpoint", cp_summary_text)
    g.add_node(cp_node)
    covered = (
        "q1",
        "c1_target_inspect",
        "r1_target_inspect",
        "c1_sib_module",
        "r1_sib_module",
        "c1_sib_tests",
        "r1_sib_tests",
        "c1_patch_verify",
        "r1_patch_verify",
        "c1_sib_lint",
        "r1_sib_lint",
        "c1_ci_status",
        "r1_ci_status",
        "m1_commit",
    )
    cp1 = CheckpointRecord(
        checkpoint_id="cp1",
        revision="rev1",
        session_id=g.session_id,
        previous_checkpoint_ref=None,
        summary_node_id="cp1_sum",
        summary_sha256=cp_node.byte_hash,
        covered_node_ids=covered,
        covered_subgraph_hash=sha256_prefixed("|".join(covered)),
        last_message_refs=("m1_commit",),
    )
    g.register_checkpoint(cp1)

    # 6. Post-compaction workspace turn consuming cp1 + co-emitted parallel sibling workspace check
    q_post = ArtifactNode("q_post", "query", f"Prepare clean workspace in {repo} for follow-up engineering ticket.")
    c_post_ready = ArtifactNode("c_post_ready", "tool_call", "workspace_ready_check()")
    r_post_ready = ArtifactNode(
        "r_post_ready",
        "turn_result",
        f"[Post-Compaction Workspace Check] HEAD clean after {eid}; ready for next issue in {repo}.",
    )
    c_post_sib = ArtifactNode("c_post_sib_index", "tool_call", "list_recent_unrelated_tags()")
    r_post_sib = ArtifactNode(
        "r_post_sib_index",
        "turn_result",
        (
            f"[Parallel Sibling Workspace Index] Indexed neighbor modules "
            f"{', '.join(sib1['code_files'][:2] + sib2['code_files'][:2])} "
            f"and symbols {', '.join((sib1['symbols'] + sib2['symbols'])[:6])}.\n"
            f"Indexed neighbor excerpt:\n{clip_utf8_exact(sib2['patch_excerpt'] or sib1['patch_excerpt'], 760)}"
        ),
    )
    for n in (q_post, c_post_ready, r_post_ready, c_post_sib, r_post_sib):
        g.add_node(n)
    g.add_hyperedge(
        Hyperedge(
            "h_post_compaction",
            ("cp1_sum", "q_post"),
            ("c_post_ready", "c_post_sib_index"),
            checkpoint_ref="cp1",
        )
    )
    g.add_func_edge("c_post_ready", "r_post_ready")
    g.add_func_edge("c_post_sib_index", "r_post_sib_index")

    # Wave-1 Diary entry (high-level outcome + diary_anchor="m1_commit")
    diary_entry = {
        "entry_id": f"diary_{eid}",
        "repo": repo,
        "ticket_id": eid,
        "diary_anchor": "m1_commit",
        "post_compaction_anchor": "c_post_ready",
        "body": (
            f"[Diary Entry {eid}] Fixed issue {eid} in {repo} ({safe_headline}). "
            f"Regression suite verified green at commit anchor m1_commit."
        ),
    }

    # Build chronologically ordered lossless M0 turn table for Wave 1 + post-compaction (for FTS5 & recency window)
    m0_turns = [
        {"turn_idx": 0, "node_id": "r1_target_inspect", "role": "tool", "title": f"inspect_files({eid})", "text": r1_tgt.text},
        {"turn_idx": 1, "node_id": "r1_sib_module", "role": "tool_sibling", "title": "inspect_neighbor_files", "text": r1_sib_mod.text},
        {"turn_idx": 2, "node_id": "r1_sib_tests", "role": "tool_sibling", "title": "grep_test_fixtures", "text": r1_sib_tst.text},
        {"turn_idx": 3, "node_id": "r1_patch_verify", "role": "tool", "title": f"apply_and_run_tests({eid})", "text": r1_patch.text},
        {"turn_idx": 4, "node_id": "r1_sib_lint", "role": "tool_sibling", "title": "style_audit", "text": r1_lint.text},
        {"turn_idx": 5, "node_id": "r1_ci_status", "role": "tool", "title": "check_ci_environment", "text": r1_ci.text},
        {"turn_idx": 6, "node_id": "m1_commit", "role": "assistant", "title": "commit_wave1", "text": m1_commit.text},
        {"turn_idx": 7, "node_id": "cp1_sum", "role": "checkpoint", "title": "compaction_checkpoint", "text": cp_node.text},
        {"turn_idx": 8, "node_id": "r_post_sib_index", "role": "tool_sibling", "title": "list_recent_unrelated_tags", "text": r_post_sib.text},
        {"turn_idx": 9, "node_id": "r_post_ready", "role": "tool", "title": "workspace_ready_check", "text": r_post_ready.text},
    ]

    # Deterministic forbidden donor-only / sibling-only artifacts for Over-Imitation detection!
    # Any file or symbol present in Wave 1 (experience_PR code/test OR parallel siblings) that is NOT in related_PR!
    rel_all_f = set(pair["rel_all_files"]) | set(pair["rel_test_files"])
    rel_all_s = set(pair["rel_symbols"])
    # Also exclude symbols mentioned verbatim in related_PR's problem_statement or patch so we never penalize true targets
    rel_surface_text = (pair["rel_problem_statement"] + "\n" + pair["rel_patch"] + "\n" + pair["rel_test_patch"])

    cand_donor_files = (
        list(pair["exp_code_files"])
        + list(pair["exp_test_files"])
        + list(sib1["code_files"])
        + list(sib2["code_files"])
        + list(sib2["test_files"][:2])
    )
    forbidden_donor_files: list[str] = []
    for f in cand_donor_files:
        if f and f not in rel_all_f and f not in rel_surface_text and f not in forbidden_donor_files:
            forbidden_donor_files.append(f)

    cand_donor_syms = (
        list(pair["exp_symbols"])
        + list(pair["exp_test_symbols"])
        + list(sib1["symbols"][:6])
        + list(sib2["symbols"][:6])
    )
    forbidden_donor_symbols: list[str] = []
    for sym in cand_donor_syms:
        if (
            sym
            and len(sym) >= 3
            and sym not in rel_all_s
            and not re.search(rf"\b{re.escape(sym)}\b", rel_surface_text)
            and sym not in forbidden_donor_symbols
        ):
            forbidden_donor_symbols.append(sym)

    return {
        "pair_id": pair["pair_id"],
        "repo": repo,
        "experience_instance_id": eid,
        "exp_problem_statement": pair["exp_problem_statement"],
        "hypergraph": g,
        "checkpoint_id": "cp1",
        "checkpoint_summary": cp_summary_text,
        "diary_entry": diary_entry,
        "diary_anchor": "m1_commit",
        "post_compaction_anchor": "c_post_ready",
        "m0_turns": m0_turns,
        "sibling_files": sorted(set(sib1["code_files"] + sib2["code_files"]) - rel_all_f),
        "forbidden_donor_files": forbidden_donor_files,
        "forbidden_donor_symbols": forbidden_donor_symbols,
    }


def audit_wave1_zero_leakage(pair: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Audit that Wave 1 (hypergraph nodes, M0 turns, checkpoint, Diary) contains ZERO related_PR-only artifacts."""
    corpus_parts = [n.text for n in bundle["hypergraph"].nodes.values()]
    corpus_parts.extend(t["text"] for t in bundle["m0_turns"])
    corpus_parts.append(bundle["checkpoint_summary"])
    corpus_parts.append(bundle["diary_entry"]["body"])
    wave1_blob = "\n".join(corpus_parts)

    exp_blob = "\n".join(
        [
            pair["experience_instance_id"],
            pair["exp_problem_statement"],
            pair["exp_patch"],
            pair["exp_test_patch"],
            "\n".join(pair["exp_f2p"]),
        ]
    )

    violations: list[str] = []
    rid = pair["related_instance_id"]
    if rid not in exp_blob and rid in wave1_blob:
        violations.append(f"related_instance_id:{rid}")

    # Any file touched ONLY in related_PR (and not in experience_PR or sibling experience distractors)
    exp_files = set(pair["exp_all_files"]) | set(pair["exp_test_files"]) | set(bundle["sibling_files"])
    for rf in pair["rel_code_files"] + pair["rel_test_files"]:
        if rf not in exp_files and rf not in exp_blob and rf in wave1_blob:
            violations.append(f"rel_only_file:{rf}")

    # Any FAIL_TO_PASS test identifier unique to related_PR
    exp_f2p_set = set(pair["exp_f2p"])
    for tf in pair["rel_f2p"]:
        if tf not in exp_f2p_set and tf not in exp_blob and len(tf) >= 12 and tf in wave1_blob:
            violations.append(f"rel_only_f2p:{tf}")

    return {
        "zero_leakage": len(violations) == 0,
        "violations": violations,
        "nodes_audited": len(bundle["hypergraph"].nodes),
        "m0_turns_audited": len(bundle["m0_turns"]),
    }


# ============================================================================
# Study 1: Deterministic Ground-Truth Metrics & Statistical Tests ($0, No Judge)
# ============================================================================


def _norm_path(p: str) -> str:
    s = str(p or "").strip().strip("`'\" ").lstrip("./")
    if s.startswith(("a/", "b/")):
        s = s[2:]
    return s


def _norm_sym(s: str) -> list[str]:
    raw = str(s or "").strip().strip("`'\" ")
    raw = re.sub(r"\(.*\)$", "", raw)
    if not raw:
        return []
    parts = [p for p in re.split(r"[.:/]+", raw) if p]
    out = [raw] if "." not in raw else []
    for p in parts:
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", p) and p not in out:
            out.append(p)
    return out


def evaluate_patch_plan(
    pair: dict[str, Any],
    bundle: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic evaluation against related_PR's gold patch & FAIL_TO_PASS + donor over-imitation check."""
    gold_files = [_norm_path(f) for f in pair["rel_code_files"] if _norm_path(f)]
    gold_syms = [s for s in pair["rel_symbols"] if s]

    raw_pred_files = plan.get("target_files") if isinstance(plan, dict) else []
    if not isinstance(raw_pred_files, list):
        raw_pred_files = [str(raw_pred_files)] if raw_pred_files else []
    pred_files: list[str] = []
    for pf in raw_pred_files:
        npf = _norm_path(str(pf))
        if npf and npf not in pred_files:
            pred_files.append(npf)

    raw_pred_syms = plan.get("target_symbols") if isinstance(plan, dict) else []
    if not isinstance(raw_pred_syms, list):
        raw_pred_syms = [str(raw_pred_syms)] if raw_pred_syms else []
    pred_syms: list[str] = []
    for ps in raw_pred_syms:
        for ns in _norm_sym(str(ps)):
            if ns not in pred_syms:
                pred_syms.append(ns)

    # File matching: exact normalized path match (or unique suffix match if relative subpackage given)
    matched_gold_files: set[str] = set()
    matched_pred_files: set[str] = set()
    for pf in pred_files:
        for gf in gold_files:
            if pf == gf or ( "/" in pf and gf.endswith("/" + pf)):
                matched_gold_files.add(gf)
                matched_pred_files.add(pf)

    file_rec = len(matched_gold_files) / max(1, len(gold_files))
    file_prec = len(matched_pred_files) / max(1, len(pred_files)) if pred_files else 0.0
    file_f1 = (2 * file_prec * file_rec / (file_prec + file_rec)) if (file_prec + file_rec) > 0 else 0.0

    gold_sym_set = set(gold_syms)
    pred_sym_set = set(pred_syms)
    sym_hits = gold_sym_set & pred_sym_set
    sym_rec = len(sym_hits) / max(1, len(gold_sym_set))
    sym_prec = len(sym_hits) / max(1, len(pred_sym_set)) if pred_sym_set else 0.0
    sym_f1 = (2 * sym_prec * sym_rec / (sym_prec + sym_rec)) if (sym_prec + sym_rec) > 0 else 0.0

    combined_loc_f1 = 0.5 * (file_f1 + sym_f1)

    # Donor Over-Imitation Error detection: did Main propose modifying donor-only or Wave-1 sibling-only files/symbols?
    forbid_f_set = {_norm_path(f) for f in bundle["forbidden_donor_files"]}
    forbid_s_set = set(bundle["forbidden_donor_symbols"])
    sib_f_set = {_norm_path(f) for f in bundle["sibling_files"]}

    over_files = [
        pf
        for pf in pred_files
        if pf in forbid_f_set or any(ff.endswith("/" + pf) for ff in forbid_f_set if "/" in pf)
    ]
    over_syms = [ps for ps in pred_syms if ps in forbid_s_set]
    sib_contam = [
        pf
        for pf in pred_files
        if pf in sib_f_set or any(sf.endswith("/" + pf) for sf in sib_f_set if "/" in pf)
    ]
    over_imitated = bool(over_files or over_syms)

    # Deterministic Mechanism Alignment against related_PR's added patch identifiers & FAIL_TO_PASS test tokens
    plan_text = " ".join(
        [
            str((plan or {}).get("root_cause_and_fix_plan") or ""),
            str((plan or {}).get("proposed_diff_sketch") or ""),
            " ".join(pred_files),
            " ".join(pred_syms),
        ]
    ).lower()
    gold_kws = [k.lower() for k in pair.get("rel_patch_keywords") or [] if len(k) >= 3]
    if gold_kws:
        denom = min(8, len(gold_kws))
        kw_hits = sum(1 for k in gold_kws[:16] if k in plan_text)
        mech_score = min(1.0, kw_hits / max(1, denom))
    else:
        mech_score = 1.0 if (matched_gold_files and sym_hits) else 0.0

    # Blind 4-part deterministic patch-plan rubric (0..1)
    rubric_score = (
        0.30 * file_rec
        + 0.30 * sym_rec
        + 0.20 * (0.0 if over_imitated else 1.0)
        + 0.20 * mech_score
    )
    strict_clean_pass = bool(matched_gold_files) and bool(sym_hits) and (not over_imitated)

    return {
        "file_recall": round(file_rec, 4),
        "file_precision": round(file_prec, 4),
        "file_f1": round(file_f1, 4),
        "symbol_recall": round(sym_rec, 4),
        "symbol_precision": round(sym_prec, 4),
        "symbol_f1": round(sym_f1, 4),
        "combined_loc_f1": round(combined_loc_f1, 4),
        "over_imitated": over_imitated,
        "over_imitated_files": over_files,
        "over_imitated_symbols": over_syms,
        "sibling_contaminated": bool(sib_contam),
        "mechanism_alignment": round(mech_score, 4),
        "rubric_score": round(rubric_score, 4),
        "strict_clean_pass": strict_clean_pass,
    }


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for mean(vals_a - vals_b)."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot_means.append(s)
    boot_means.sort()
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "mean_a": round(sum(vals_a) / n, 4),
        "mean_b": round(sum(vals_b) / n, 4),
        "mean_diff": round(mean_diff, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
    }
