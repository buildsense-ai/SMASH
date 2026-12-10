"""Core primitives, flock-safe spend/latency Ledger, lossless M0 builder, BEAM-10M loader,
and official BEAM judge integration (`catsco/deepseek-flash`) for `experiments/beam-10m/`.

Invariants:
- Write-time LLM cost = $0.0000; External embeddings = 0.
- Runtime caches, SQLite FTS5 DBs, call logs, and `ledger.jsonl` live strictly under `runs/beam-10m-det/`.
- Reports, freeze config, and code live strictly under `experiments/beam-10m/`.
- `LEDGER.dry` defaults to `True` for $0 offline safety in unit tests.
"""
from __future__ import annotations

import ast
import collections
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

RUN_DIR = ROOT / "runs" / "beam-10m-det"
CALLS_DIR = RUN_DIR / "calls"
RES_DIR = RUN_DIR / "results"
DB_DIR = RUN_DIR / "dbs"
JUDGE_C_DIR = RUN_DIR / "judge_c"
JUDGE_S_DIR = RUN_DIR / "judge_s"
REPORT_DIR = HERE / "reports"
RAW_BEAM_10M = ROOT / "runs" / "beam-v2" / "raw" / "beam_10m.json"

DEV_CIDS = ("1", "2")
HELDOUT_CIDS = ("3", "4", "5", "6", "7", "8", "9", "10")
ALL_CIDS = DEV_CIDS + HELDOUT_CIDS

CODE_CAP = 5.00
OWNER_CAP = 5.50
WORKERS = 6

MAGPIE_URL = "http://127.0.0.1:3425/v1/chat/completions"
MAGPIE_AUTH = "Bearer magpie"

GLM = "zai/glm-5.3-flash"
DS = "catsco/deepseek-flash"
PRICE = {
    GLM: {"input": 0.15, "output": 0.50, "cache_read": 0.03},
    DS: {"input": 0.15, "output": 0.60, "cache_read": 0.003},
}

ABSTAIN_PHRASE = "Based on the provided chat, there is no information related to"
VALID_MODES = frozenset({"direct", "chronological_update", "contradiction", "abstain", "ordered_list"})

CATS = (
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
)
AB = {
    "abstention": "ABS",
    "contradiction_resolution": "CR",
    "event_ordering": "EO",
    "information_extraction": "IE",
    "instruction_following": "IF",
    "knowledge_update": "KU",
    "multi_session_reasoning": "MSR",
    "preference_following": "PF",
    "summarization": "SUM",
    "temporal_reasoning": "TR",
}
FACT5 = (
    "information_extraction",
    "knowledge_update",
    "multi_session_reasoning",
    "temporal_reasoning",
    "contradiction_resolution",
)

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

SYNTH_MARKER_RE = re.compile(r"\s*->->\s*\d+\s*,\s*\d+\s*$")
LEAD_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
HEADING_DASH_RE = re.compile(r"^[A-Za-z0-9 /().,'+&-]{2,38}\s+[—–-]\s+(?=[A-Za-z])")
ORDERED_COUNT_RE = re.compile(
    r"\b(?:only\s+and\s+only|only|exact(?:ly)?|mention|list|provide|give)\s+"
    r"(?:only\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)\s+"
    r"(?:items?|events?|stages?|steps?|points?|milestones?|lines?|phases?)\b",
    re.I,
)
ORDERED_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
}


def sha256_hex(data: str | bytes) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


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


def chunk_utf8(text: str, size: int = 24_000) -> list[str]:
    raw = text.encode("utf-8")
    out: list[str] = []
    i = 0
    while i < len(raw):
        j = min(i + size, len(raw))
        while j < len(raw) and (raw[j] & 0xC0) == 0x80:
            j -= 1
        if j <= i:
            j = min(i + size, len(raw))
        out.append(raw[i:j].decode("utf-8"))
        i = j
    return out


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
    raise ValueError("no valid JSON object found in content")


def parse_beam_date(raw_ta: str | None, fallback_batch: int) -> str:
    if raw_ta:
        s = raw_ta.strip().replace(",", " ").replace("-", " ").replace("/", " ")
        parts = [p for p in s.split() if p]
        if len(parts) >= 3:
            m_name = parts[0].lower()
            if m_name in MONTHS:
                try:
                    day = int(re.sub(r"\D", "", parts[1]))
                    year = int(re.sub(r"\D", "", parts[2]))
                    return f"{year:04d}-{MONTHS[m_name]:02d}-{day:02d}"
                except Exception:  # noqa: BLE001
                    pass
        try:
            return dt.date.fromisoformat(raw_ta.strip()[:10]).isoformat()
        except Exception:  # noqa: BLE001
            pass
    return (dt.date(2024, 1, 1) + dt.timedelta(days=fallback_batch - 1)).isoformat()


def render_agent_knowledge_source_text(user_text: str, assistant_text: str) -> str:
    parts = []
    if user_text:
        parts.append("user: " + user_text)
    if assistant_text:
        parts.append("assistant: " + assistant_text)
    return "\n".join(parts)


def extract_requested_item_count(question: str) -> int | None:
    m = ORDERED_COUNT_RE.search(str(question or ""))
    if not m:
        return None
    tok = m.group(1).lower()
    return int(tok) if tok.isdigit() else ORDERED_COUNT_WORDS.get(tok)


def format_final_response(response: str, mode: str, question: str) -> str:
    txt = (response or "").strip()
    n_req = extract_requested_item_count(question)
    q_low = str(question or "").lower()
    is_order_q = mode == "ordered_list" or (
        n_req is not None and ("in order" in q_low or "order in which" in q_low)
    )
    if not is_order_q:
        return txt
    raw_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    item_lines: list[str] = []
    for ln in raw_lines:
        low = ln.lower()
        if ln.endswith(":") and any(
            low.startswith(p)
            for p in ("here ", "in chronological", "below ", "the order", "following ", "based on")
        ):
            continue
        cleaned = LEAD_BULLET_RE.sub("", ln).strip().replace("**", "")
        cleaned = HEADING_DASH_RE.sub("", cleaned).strip()
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:] if len(cleaned) > 1 else cleaned.upper()
            item_lines.append(cleaned)
    if not item_lines:
        item_lines = [ln.replace("**", "").strip() for ln in raw_lines if ln.strip()]
    if n_req is not None and len(item_lines) > n_req:
        item_lines = item_lines[:n_req]
    return "\n".join(item_lines)


def is_abstain(ans: str | None, mode: str | None = None) -> bool:
    return mode == "abstain" or str(ans or "").strip().startswith(ABSTAIN_PHRASE)


# --------------------------------------------------------------------------- Lossless M0 Store & BEAM-10M Loader
def build_m0_store(conv: dict) -> dict:
    cid = str(conv["conversation_id"])
    turns: list[dict] = []
    batches_meta: list[dict] = []
    used_dates: set[str] = set()
    t_idx = 0

    for b_idx, batch in enumerate(conv["chat"]):
        b_num = b_idx + 1
        stream_id = f"batch-{b_num}"
        raw_ta = next((m.get("time_anchor") for m in batch if m.get("time_anchor")), None)
        real_date = parse_beam_date(raw_ta, b_num)
        iso_date = real_date
        while iso_date in used_dates:
            iso_date = (dt.date.fromisoformat(iso_date) + dt.timedelta(days=1)).isoformat()
        used_dates.add(iso_date)
        ta_label = raw_ta or real_date

        offset = 0
        b_turn_indices: list[int] = []
        b_mids: list[int] = []

        i = 0
        while i < len(batch):
            m = batch[i]
            if m["role"] == "user" and i + 1 < len(batch) and batch[i + 1]["role"] == "assistant":
                a = batch[i + 1]
                mids = [int(m["id"]), int(a["id"])]
                u_txt, a_txt = m["content"], a["content"]
                i += 2
            else:
                mids = [int(m["id"])]
                u_txt = m["content"] if m["role"] == "user" else ""
                a_txt = m["content"] if m["role"] != "user" else ""
                i += 1

            rendered = render_agent_knowledge_source_text(u_txt, a_txt) or "user: "
            r_len = len(rendered.encode("utf-8"))
            if b_turn_indices:
                offset += 2
            span = {
                "stream_id": stream_id,
                "byte_offset": offset,
                "byte_length": r_len,
                "turn_idx": t_idx,
            }
            offset += r_len

            turns.append(
                {
                    "turn_idx": t_idx,
                    "batch_num": b_num,
                    "iso_date": iso_date,
                    "real_date": real_date,
                    "time_anchor": ta_label,
                    "msg_ids": mids,
                    "user_text": u_txt,
                    "asst_text": a_txt,
                    "source_span": span,
                }
            )
            b_turn_indices.append(t_idx)
            b_mids.extend(mids)
            t_idx += 1

        batches_meta.append(
            {
                "batch_num": b_num,
                "stream_id": stream_id,
                "iso_date": iso_date,
                "real_date": real_date,
                "time_anchor": ta_label,
                "turn_indices": b_turn_indices,
                "msg_ids": b_mids,
            }
        )

    return {
        "conv_id": cid,
        "turns": turns,
        "batches": batches_meta,
    }


def _flat_ids(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _flat_ids(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _flat_ids(v)
    elif isinstance(x, int) or (isinstance(x, str) and x.strip().isdigit()):
        yield int(x)


def extract_probes(convs: list[dict]) -> list[dict]:
    probes: list[dict] = []
    for c in convs:
        cid = str(c["conversation_id"])
        raw_pq = c.get("probing_questions") or {}
        pqs = ast.literal_eval(raw_pq) if isinstance(raw_pq, str) else raw_pq
        for cat in CATS:
            for q_idx, qobj in enumerate(pqs.get(cat, [])):
                probes.append(
                    {
                        "probe_id": f"c{cid}_{cat}_{q_idx}",
                        "conv_id": cid,
                        "category": cat,
                        "q_idx": q_idx,
                        "question": qobj["question"],
                        "rubric": list(qobj.get("rubric") or []),
                        "ideal_answer": (
                            qobj.get("ideal_answer")
                            or qobj.get("ideal_response")
                            or qobj.get("ideal_summary")
                            or ""
                        ),
                    }
                )
    return probes


def gold_turns_for_convs(convs: list[dict], m0_by_cid: dict[str, dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for c in convs:
        cid = str(c["conversation_id"])
        turns = m0_by_cid[cid]["turns"]
        by_mid = {mid: t["turn_idx"] for t in turns for mid in t["msg_ids"]}
        raw_pq = c.get("probing_questions") or {}
        pqs = ast.literal_eval(raw_pq) if isinstance(raw_pq, str) else raw_pq
        for cat in CATS:
            for i, qo in enumerate(pqs.get(cat, [])):
                out[f"c{cid}_{cat}_{i}"] = sorted(
                    {by_mid[m] for m in _flat_ids(qo.get("source_chat_ids")) if m in by_mid}
                )
    return out


_BEAM_10M_CACHE: dict[str, dict] | None = None
_BEAM_10M_LOCK = threading.Lock()


def load_beam_10m_convs(cids: list[str] | tuple[str, ...] | None = None) -> list[dict]:
    global _BEAM_10M_CACHE
    with _BEAM_10M_LOCK:
        if _BEAM_10M_CACHE is None:
            rows = json.loads(RAW_BEAM_10M.read_text(encoding="utf-8"))
            _BEAM_10M_CACHE = {str(r["conversation_id"]): r for r in rows}
    target = ALL_CIDS if cids is None else tuple(str(c) for c in cids)
    return [_BEAM_10M_CACHE[c] for c in target]


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger
class BudgetStop(RuntimeError):
    pass


class DryRunCall(RuntimeError):
    pass


STATS: collections.Counter = collections.Counter()


class Ledger:
    """Flock-safe pre-dispatch ledger logging every API call to `runs/beam-10m-det/ledger.jsonl`."""

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529, 599)

    def __init__(
        self,
        path: Path | None = RUN_DIR / "ledger.jsonl",
        cap: float = CODE_CAP,
        price: dict[str, dict[str, float]] | None = None,
        dry: bool = True,
    ):
        self.path = path
        self.cap = float(cap)
        self.price = dict(PRICE if price is None else price)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict] = {}
        self.phase = "beam10m"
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
                if "id" in r:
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
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get(
            "prompt_cache_hit_tokens"
        ) or 0
        return (
            (usage.get("prompt_tokens", 0) - cached) * p["input"]
            + cached * p["cache_read"]
            + usage.get("completion_tokens", 0) * p["output"]
        ) / 1e6

    def reserve_for(self, body: dict) -> float:
        assert body["model"] in self.price, f"Disallowed model: {body['model']}"
        p = self.price[body["model"]]
        return (
            math.ceil(nb(json.dumps(body)) / 2) * p["input"] * 1e-6
            + int(body.get("max_tokens") or 16384) * p["output"] * 1e-6
        )

    def committed(self, prefix: str | None = None) -> float:
        return sum(
            r["usd"] if r["state"] == "settled" else r["reserve"]
            for r in self.rows.values()
            if r["state"] != "failed" and (prefix is None or str(r["phase"]).startswith(prefix))
        )

    def settled(self, phase: str | None = None, prefix: str | None = None) -> float:
        return sum(
            r["usd"]
            for r in self.rows.values()
            if r["state"] == "settled"
            and phase in (None, r["phase"])
            and (prefix is None or str(r["phase"]).startswith(prefix))
        )

    def states(self) -> dict[str, int]:
        return dict(collections.Counter(r["state"] for r in self.rows.values()))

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
        if self.dry:
            raise DryRunCall(f"LLM call blocked in dry mode ({nb(json.dumps(body))} B)")
        res = self.reserve_for(body)
        row = {
            "id": sha256_hex(f"{random.random()}{threading.get_ident()}{time.time()}")[:16],
            "phase": self.phase,
            "model": body["model"],
            "reserve": res,
            "effort": body.get("reasoning_effort"),
            "t": round(time.time(), 1),
        }
        with self.cond:
            while True:
                with self._Flock(self.path):
                    if self.dry:
                        raise DryRunCall(f"LLM call blocked in dry mode ({nb(json.dumps(body))} B)")
                    self._sync()
                    if self.halt:
                        raise BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    in_flight = sum(1 for r in self.rows.values() if r["state"] == "in_flight")
                    if in_flight == 0:
                        self.halt = f"BudgetStop at committed ${cur:.4f} (+{res:.4f} > {self.cap:.4f})"
                        self.cond.notify_all()
                        raise BudgetStop(self.halt)
                self.cond.wait(timeout=1.0)

    def settle(self, row: dict, status: int, env: dict | None, latency_ms: int = 0) -> None:
        with self.cond:
            with self._Flock(self.path):
                if status == 200 and isinstance(env, dict):
                    u = env.get("usage") or {}
                    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get(
                        "prompt_cache_hit_tokens"
                    ) or 0
                    r_tok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                    self._put(
                        {
                            **row,
                            "state": "settled",
                            "usd": round(self.usd(row["model"], u), 8),
                            "input_tokens": int(u.get("prompt_tokens") or 0),
                            "output_tokens": int(u.get("completion_tokens") or 0),
                            "cached_tokens": int(cached),
                            "reasoning_tokens": int(r_tok),
                            "latency_ms": int(latency_ms),
                            "usage": u,
                        }
                    )
                else:
                    self._put(
                        {
                            "status": status,
                            **row,
                            "state": "unknown" if status == 599 else "failed",
                            "usd": 0.0,
                            "latency_ms": int(latency_ms),
                        }
                    )
            self.cond.notify_all()

    def post(self, orig_post, body: dict, tries: int = 5):
        status, env, ms = 599, None, 0
        for k in range(tries):
            row = self.reserve(body)
            status, env, ms = orig_post(body)
            self.settle(row, status, env if isinstance(env, dict) else None, latency_ms=ms)
            if status == 200 or status not in self.RETRY_STATUS or k == tries - 1:
                return status, env, ms
            STATS[f"backoff_{status}"] += 1
            time.sleep(min(45.0, 2 ** (k + 1)) + random.random() * (2 ** (k + 1)))
        return status, env, ms


LEDGER = Ledger(path=RUN_DIR / "ledger.jsonl", cap=CODE_CAP, dry=True)


# --------------------------------------------------------------------------- Magpie Transport & Official Judge Wrapper
_BACKENDS: dict[str, object] = {}
_BACKEND_LOCK = threading.Lock()


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved, sys.argv = sys.argv, sys.argv[:1]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


def _patch_fe(fe) -> None:
    orig_post = fe.post
    fe.RUN = RUN_DIR
    fe.SPEND_CAP = OWNER_CAP
    fe.GATEWAY = MAGPIE_URL
    fe.AUTH = MAGPIE_AUTH
    fe.PRICE.update(PRICE)

    def _post_logged(body):
        return LEDGER.post(orig_post, body)

    def call(path, body, valid_fn):
        path = Path(path)
        if path.exists():
            STATS["cache_hit"] += 1
            return json.loads(path.read_text(encoding="utf-8"))
        STATS["paid_call"] += 1
        attempts = []
        while len(attempts) < 3:
            if fe.HALT.is_set() or LEDGER.committed() >= OWNER_CAP:
                fe.HALT.set()
                return None
            status, env, ms = _post_logged(body)
            if status != 200:
                attempts.append({"status": status, "error": env if isinstance(env, str) else None, "latency_ms": ms})
                time.sleep(3 * len(attempts))
                continue
            ch = env["choices"][0]
            content, finish = ch["message"].get("content") or "", ch.get("finish_reason")
            err = "length" if finish == "length" else valid_fn(content)
            attempts.append(
                {
                    "status": 200,
                    "content": content,
                    "finish_reason": finish,
                    "usage": env.get("usage"),
                    "upstream_model": env.get("model"),
                    "latency_ms": ms,
                    "error": err,
                }
            )
            if err is None:
                break
        last = attempts[-1]
        rec = {
            "model": body["model"],
            "valid": last.get("status") == 200 and last.get("error") is None,
            "content": last.get("content", ""),
            "finish_reason": last.get("finish_reason"),
            "usage": last.get("usage"),
            "upstream_model": last.get("upstream_model"),
            "n_attempts": len(attempts),
            "attempts": attempts,
        }
        fe.atomic_write(path, json.dumps(rec, indent=1))
        return rec

    fe.spent = lambda: LEDGER.committed()
    fe.post = _post_logged
    fe.call = call


def _ensure_backends() -> tuple[object, object]:
    with _BACKEND_LOCK:
        if "bc" in _BACKENDS and "bsc" in _BACKENDS:
            return _BACKENDS["bc"], _BACKENDS["bsc"]
        for d in (RUN_DIR, CALLS_DIR, RES_DIR, DB_DIR, JUDGE_C_DIR, JUDGE_S_DIR):
            d.mkdir(parents=True, exist_ok=True)
        bio = _load_mod("beam10m_judge_io", ROOT / "experiments" / "beam-watchdog" / "beam_judge_io.py")
        bc, bsc = bio.build_backends(JUDGE_C_DIR, JUDGE_S_DIR, WORKERS)
        for fe in list({id(f): f for f in (bc.fe, bsc.fe, bsc.bc.fe)}.values()):
            _patch_fe(fe)
        _BACKENDS["bc"] = bc
        _BACKENDS["bsc"] = bsc
        return bc, bsc


def call_cached(path: Path, body: dict, validator=None, tries: int = 4) -> dict:
    bc, _ = _ensure_backends()
    fe = bc.fe

    def chk(c):
        if not (c or "").strip():
            return "empty"
        return validator(c) if validator else None

    for k in range(tries):
        rec0 = fe.call(path, body, chk)
        if rec0 is None and not path.exists():
            raise BudgetStop("fe backstop halted")
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("valid"):
            return rec
        last = (rec.get("attempts") or [{}])[-1]
        if last.get("status") == 200:
            return rec
        path.unlink(missing_ok=True)
        time.sleep(4 * (k + 1) + random.random() * 2)
    raise RuntimeError(f"transport failure x{tries}: {path.name}")


def glm_body(messages: list[dict], effort: str = "max", json_object: bool = True, max_tokens: int = 16384) -> dict:
    body: dict = {
        "model": GLM,
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled"},
        "reasoning_effort": effort,
        "messages": messages,
    }
    if json_object:
        body["response_format"] = {"type": "json_object"}
    return body


def glm_call(
    path: Path,
    messages: list[dict],
    effort: str = "max",
    json_object: bool = True,
    validator=None,
    max_tokens: int = 16384,
) -> dict:
    return call_cached(path, glm_body(messages, effort=effort, json_object=json_object, max_tokens=max_tokens), validator)


def score_probes_10m(probes: list[dict], answers: dict[str, str], judge_model: str = DS) -> dict[str, dict]:
    """Score probes using the exact official BEAM judge (`catsco/deepseek-flash`) & `beam_judge_io.py`."""
    _, bsc = _ensure_backends()
    res = bsc.score_probes_official_and_amb(probes, answers, "10m", judge_model=judge_model)
    return {
        r["probe_id"]: {
            "cat": r["category"],
            "cid": r["conv_id"],
            "off": float(r["official_score"]),
            "item": float(r["amb_score"]),
            **({"eo_tau_f1": float(r["eo_tau_f1"])} if "eo_tau_f1" in r else {}),
        }
        for r in res["per_probe"]
    }


# --------------------------------------------------------------------------- Metrics & Paired Bootstrap
def cat_means(rows: dict[str, dict], key: str) -> dict[str, float]:
    by: dict[str, list[float]] = collections.defaultdict(list)
    for r in rows.values():
        by[r["cat"]].append(float(r[key]))
    return {c: 100.0 * sum(by[c]) / len(by[c]) for c in CATS if by[c]}


def macro10(rows: dict[str, dict], key: str) -> float:
    cm = cat_means(rows, key)
    return sum(cm.values()) / len(cm) if cm else 0.0


def per_item_mean(rows: dict[str, dict], key: str = "item") -> float:
    vals = [float(r[key]) for r in rows.values()]
    return 100.0 * sum(vals) / len(vals) if vals else 0.0


def nine_cat_ex_eo(rows: dict[str, dict], key: str = "off") -> float:
    cm = cat_means(rows, key)
    vals = [v for c, v in cm.items() if c != "event_ordering"]
    return sum(vals) / len(vals) if vals else 0.0


def summarize_rows(rows: dict[str, dict]) -> dict:
    off = cat_means(rows, "off")
    item = cat_means(rows, "item")
    f5 = [item[c] for c in FACT5 if c in item]
    false_abs = sorted(
        pid
        for pid, r in rows.items()
        if r["cat"] != "abstention" and is_abstain(r.get("answer"), r.get("mode"))
    )
    non_abs_n = sum(1 for r in rows.values() if r["cat"] != "abstention")
    return {
        "n": len(rows),
        "per_item_mean": round(per_item_mean(rows, "item"), 2),
        "macro10_per_item": round(macro10(rows, "item"), 2),
        "official_per_item_mean": round(per_item_mean(rows, "off"), 2),
        "official_macro10": round(macro10(rows, "off"), 2),
        "nine_cat_ex_eo": round(nine_cat_ex_eo(rows, "off"), 2),
        "fact5": round(statistics.mean(f5), 2) if f5 else 0.0,
        "eo_per_item": round(item.get("event_ordering", 0.0), 2),
        "eo_tau": round(off.get("event_ordering", 0.0), 2),
        "cats_per_item": {AB[c]: round(v, 2) for c, v in item.items()},
        "cats_official": {AB[c]: round(v, 2) for c, v in off.items()},
        "false_abstentions": false_abs,
        "false_abstention_count": len(false_abs),
        "false_abstention_rate_pct": round(100.0 * len(false_abs) / max(1, non_abs_n), 2),
    }


def paired_bootstrap(arm_rows: dict[str, dict], base_rows: dict[str, dict], key: str, B: int = 10_000, seed: int = 0) -> dict:
    def comp_diff(items: list[tuple[str, float]]) -> float:
        by: dict[str, list[float]] = collections.defaultdict(list)
        for cat, d in items:
            by[cat].append(d)
        return 100.0 * sum(sum(v) / len(v) for v in by.values()) / len(by)

    pc: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    for pid, r in arm_rows.items():
        pc[str(r["cid"])].append((r["cat"], float(r[key]) - float(base_rows[pid][key])))

    point = comp_diff([x for c in pc for x in pc[c]])
    rng = random.Random(seed)
    cl: list[float] = []
    pr: list[float] = []
    bycat: dict[str, list[float]] = collections.defaultdict(list)
    for c in pc:
        for cat, d in pc[c]:
            bycat[cat].append(d)

    c_keys = list(pc)
    for _ in range(B):
        cl.append(comp_diff([x for c in [rng.choice(c_keys) for _ in c_keys] for x in pc[c]]))
        pr.append(comp_diff([(cat, rng.choice(v)) for cat, v in bycat.items() for _ in v]))

    cl.sort()
    pr.sort()
    q = lambda xs, a: round(xs[int(a * B)], 2)  # noqa: E731
    diffs = [float(r[key]) - float(base_rows[pid][key]) for pid, r in arm_rows.items()]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    ties = len(diffs) - wins - losses
    return {
        "diff_pp": round(point, 2),
        "cluster_ci95": [q(cl, 0.025), q(cl, 0.975 - 1e-9)],
        "probe_ci95": [q(pr, 0.025), q(pr, 0.975 - 1e-9)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n": len(diffs),
        "clusters": len(pc),
    }


def spend_summary() -> dict:
    LEDGER.refresh()
    by_phase_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0])
    by_phase: dict[str, float] = collections.defaultdict(float)
    for r in LEDGER.rows.values():
        if r["state"] == "settled":
            k = f"{r['phase']}|{r['model']}|{r.get('effort')}"
            by_phase_model[k][0] += 1
            by_phase_model[k][1] += r["usd"]
            by_phase_model[k][2] += int(r.get("input_tokens") or 0)
            by_phase_model[k][3] += int(r.get("cached_tokens") or 0)
            by_phase_model[k][4] += int(r.get("output_tokens") or 0)
            by_phase[r["phase"]] += r["usd"]
    led_usd = round(LEDGER.settled(), 4)
    return {
        "write_time_llm_usd": 0.0,
        "external_embeddings": 0,
        "settled_usd": led_usd,
        "committed_usd": round(LEDGER.committed(), 4),
        "code_cap_usd": CODE_CAP,
        "states": LEDGER.states(),
        "by_phase_settled_usd": {k: round(v, 4) for k, v in sorted(by_phase.items())},
        "by_phase_model_effort": {
            k: {
                "calls": n,
                "usd": round(v, 4),
                "input_tokens": inp,
                "cached_tokens": ctok,
                "output_tokens": outp,
            }
            for k, (n, v, inp, ctok, outp) in sorted(by_phase_model.items())
        },
    }
