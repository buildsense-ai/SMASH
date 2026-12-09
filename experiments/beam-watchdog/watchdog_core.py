"""Core primitives, flock-safe spend Ledger, M0 builder, BEAM judge wrapper, and paired bootstrap CIs
for `experiments/beam-watchdog/`.

Safety invariants:
- `CODE_CAP = 4.20` (`OWNER_CAP = 4.50`), enforced pre-dispatch under exclusive `fcntl.flock`.
- `LEDGER` defaults to `dry=True` ($0 offline safety in unit tests; any LLM API call raises `DryRunCall`).
- Allowed models ONLY via local Magpie gateway `http://127.0.0.1:3425/v1/chat/completions` (`Bearer magpie`):
    - Reader / Watchdog: `zai/glm-5.3-flash` (`input=0.15, output=0.50, cache_read=0.03` per 1M tokens)
    - Official BEAM Judge: `catsco/deepseek-flash` (`input=0.15, output=0.60, cache_read=0.003` per 1M tokens)
- Strictly writes runtime artifacts inside `runs/beam-watchdog/` and reports inside `experiments/beam-watchdog/`.
"""
from __future__ import annotations

import ast
import collections
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

RUN_DIR = ROOT / "runs" / "beam-watchdog"
RUN_C = RUN_DIR / "catslog"
RUN_S = RUN_DIR / "scale"
RES_DIR = RUN_DIR / "results"
REPORT_DIR = HERE / "reports"

GO_MAIN = ROOT / "experiments" / "beam-catslog" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

CODE_CAP = 4.20
OWNER_CAP = 4.50
WORKERS = 16

MAGPIE_URL = "http://127.0.0.1:3425/v1/chat/completions"
MAGPIE_AUTH = "Bearer magpie"

GLM = "zai/glm-5.3-flash"
DS = "catsco/deepseek-flash"
PRICE = {
    GLM: {"input": 0.15, "output": 0.50, "cache_read": 0.03},
    DS: {"input": 0.15, "output": 0.60, "cache_read": 0.003},
}

# Reserve buffer on GLM calls so DeepSeek judging always has clean headroom under CODE_CAP
JUDGE_RESERVE_BY_PREFIX = {
    "dev_wd": 0.05,
    "virgin_wd": 0.08,
    "m0_100k": 0.25,
    "m0_500k": 0.15,
    "m0_1m": 0.35,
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

VIRGIN_SPLITS = {
    "100k": tuple(str(i) for i in range(11, 21)),
    "500k": ("30", "21", "34", "35"),
    "1m": ("16", "22", "18", "12", "28", "23", "25", "11", "17", "21"),
}
DEV_SPLITS = {
    "100k": ("1", "2", "3", "4"),
    "500k": ("1", "2", "3", "4"),
    "1m": ("1", "2", "3", "4", "5"),
}

DIARY_DIR = {
    "100k": ROOT / "runs" / "beam-catslog" / "diary",
    "500k": ROOT / "runs" / "beam-scale" / "diary" / "500k",
    "1m": ROOT / "runs" / "beam-scale" / "diary" / "1m",
}

DEV_CACHED_PULL_FILES = {
    "100k": ROOT / "runs" / "beam-r43" / "results" / "s1_100k.json",
    "500k": ROOT / "runs" / "beam-r43" / "results" / "s2_500k.json",
    "1m": ROOT / "runs" / "beam-r48" / "results" / "s1_1m.json",
}
VIRGIN_R50_PULL_FILES = {
    "100k": ROOT / "runs" / "beam-r50" / "results" / "s1_100k.json",
    "500k": ROOT / "runs" / "beam-r50" / "results" / "s2_500k.json",
    "1m": ROOT / "runs" / "beam-r50" / "results" / "s3_1m.json",
}
VIRGIN_HIST_BASE_FILES = {
    "100k": ROOT / "runs" / "beam-r50" / "results" / "s0_baseline_rows_100k.json",
    "500k": ROOT / "runs" / "beam-r50" / "results" / "s0_baseline_rows_500k.json",
    "1m": ROOT / "runs" / "beam-r50" / "results" / "s0_baseline_rows_1m.json",
}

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


# --------------------------------------------------------------------------- UTF-8, Hashing & Parsing Helpers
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


def sanitize_tag(tag: str) -> str:
    t = re.sub(r"[^a-z0-9_-]+", "_", str(tag or "").strip().lower()).strip("_")
    return t[:48]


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


# --------------------------------------------------------------------------- Lossless M0 Store & Probes
def build_m0_store(conv: dict) -> dict:
    cid = str(conv["conversation_id"])
    turns: list[dict] = []
    streams: dict[str, str] = {}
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

        stream_chunks: list[bytes] = []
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
            rb = rendered.encode("utf-8")
            if stream_chunks:
                stream_chunks.append(b"\n\n")
                offset += 2
            span = {
                "stream_id": stream_id,
                "byte_offset": offset,
                "byte_length": len(rb),
                "turn_idx": t_idx,
            }
            stream_chunks.append(rb)
            offset += len(rb)

            head = (
                f"[Turn {t_idx} | Batch {b_num} | Date: {real_date} ({ta_label}) | "
                f"ChatIDs: {','.join(map(str, mids))}]"
            )
            turns.append(
                {
                    "turn_idx": t_idx,
                    "batch_num": b_num,
                    "iso_date": iso_date,
                    "real_date": real_date,
                    "time_anchor": ta_label,
                    "msg_ids": mids,
                    "head": head,
                    "user_text": u_txt,
                    "asst_text": a_txt,
                    "source_span": span,
                }
            )
            b_turn_indices.append(t_idx)
            b_mids.extend(mids)
            t_idx += 1

        streams[stream_id] = b"".join(stream_chunks).decode("utf-8")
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

    manifest_lines = []
    for b in batches_meta:
        t_idxs = b["turn_indices"]
        mids = b["msg_ids"]
        if t_idxs and mids:
            manifest_lines.append(
                f"- Batch {b['batch_num']} ({b['real_date']} / {b['time_anchor']}): "
                f"Turns {t_idxs[0]}..{t_idxs[-1]} ({len(t_idxs)} turns), ChatIDs {mids[0]}..{mids[-1]}"
            )

    return {
        "conv_id": cid,
        "turns": turns,
        "streams": streams,
        "batches": batches_meta,
        "manifest": (
            f"=== SESSION BATCH MANIFEST (all {len(batches_meta)} sessions in chronological order) ===\n"
            + "\n".join(manifest_lines)
        ),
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


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger
class BudgetStop(RuntimeError):
    pass


class DryRunCall(RuntimeError):
    pass


STATS: collections.Counter = collections.Counter()


class Ledger:
    """Flock-safe pre-dispatch reservation ledger. Defaults to dry=True ($0 offline safety)."""

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529, 599)

    def __init__(
        self,
        path: Path | None = RUN_DIR / "ledger_watchdog.jsonl",
        cap: float = CODE_CAP,
        price: dict[str, dict[str, float]] | None = None,
        judge_reserve: dict[str, float] | None = None,
        dry: bool = True,
    ):
        self.path = path
        self.cap = float(cap)
        self.price = dict(PRICE if price is None else price)
        self.judge_reserve = dict(JUDGE_RESERVE_BY_PREFIX if judge_reserve is None else judge_reserve)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict] = {}
        self.phase = "watchdog"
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

    def effective_cap(self, phase: str, model: str) -> tuple[float, str]:
        lim = self.cap
        label = f"global(<={lim:.2f})"
        if model == GLM:
            for pref, buf in self.judge_reserve.items():
                if str(phase).startswith(pref):
                    lim = max(0.0, self.cap - buf)
                    label = f"{pref}_glm(<={lim:.2f}, judge_buf=${buf:.2f})"
                    break
        return lim, label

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
                    lim, label = self.effective_cap(self.phase, body["model"])
                    cur = self.committed()
                    if cur + res <= lim + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    in_flight = sum(1 for r in self.rows.values() if r["state"] == "in_flight")
                    if in_flight == 0:
                        self.halt = f"BudgetStop[{label}] at committed ${cur:.4f} (+{res:.4f} > {lim:.4f})"
                        self.cond.notify_all()
                        raise BudgetStop(self.halt)
                self.cond.wait(timeout=1.0)

    def settle(self, row: dict, status: int, env: dict | None) -> None:
        with self.cond:
            with self._Flock(self.path):
                if status == 200 and isinstance(env, dict):
                    u = env.get("usage") or {}
                    self._put({**row, "state": "settled", "usd": self.usd(row["model"], u), "usage": u})
                else:
                    self._put(
                        {
                            "status": status,
                            **row,
                            "state": "unknown" if status == 599 else "failed",
                            "usd": 0.0,
                        }
                    )
            self.cond.notify_all()

    def post(self, orig_post, body: dict, tries: int = 5):
        status, env, ms = 599, None, 0
        for k in range(tries):
            row = self.reserve(body)
            status, env, ms = orig_post(body)
            self.settle(row, status, env if isinstance(env, dict) else None)
            if status == 200 or status not in self.RETRY_STATUS or k == tries - 1:
                return status, env, ms
            STATS[f"backoff_{status}"] += 1
            time.sleep(min(45.0, 2 ** (k + 1)) + random.random() * (2 ** (k + 1)))
        return status, env, ms


LEDGER = Ledger(path=RUN_DIR / "ledger_watchdog.jsonl", cap=CODE_CAP, dry=True)


# --------------------------------------------------------------------------- Lazy BEAM Loader & Judge Integration
_BACKENDS: dict[str, object] = {}
_BACKEND_LOCK = threading.Lock()

READ_THROUGH_SOURCES = {
    RUN_C: [
        ROOT / "runs" / "beam-r50" / "catslog",
        ROOT / "runs" / "beam-r48" / "catslog",
        ROOT / "runs" / "beam-r43" / "catslog",
        ROOT / "runs" / "beam-r40" / "catslog",
        ROOT / "runs" / "beam-catslog",
        ROOT / "runs" / "beam-r25" / "catslog",
    ],
    RUN_S: [
        ROOT / "runs" / "beam-r50" / "scale",
        ROOT / "runs" / "beam-r53-500k" / "scale",
        ROOT / "runs" / "beam-r48" / "scale",
        ROOT / "runs" / "beam-r43" / "scale",
        ROOT / "runs" / "beam-r40" / "scale",
        ROOT / "runs" / "beam-scale",
        ROOT / "runs" / "beam-r25" / "scale",
    ],
}


def _old_for(p: Path) -> list[Path]:
    for new_root, olds in READ_THROUGH_SOURCES.items():
        if p.is_relative_to(new_root):
            rel = p.relative_to(new_root)
            return [o / rel for o in olds]
    return []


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
    orig_post, orig_call = fe.post, fe.call
    fe.RUN = RUN_DIR
    fe.SPEND_CAP = OWNER_CAP
    fe.GATEWAY = MAGPIE_URL
    fe.AUTH = MAGPIE_AUTH
    fe.PRICE.update(PRICE)

    def call(path, body, valid_fn):
        path = Path(path)
        if not path.exists():
            for old in _old_for(path):
                if old.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(old, path)
                    STATS["read_through_hit"] += 1
                    break
        if path.exists():
            STATS["cache_hit"] += 1
        else:
            STATS["paid_call"] += 1
        return orig_call(path, body, valid_fn)

    fe.post = lambda body: LEDGER.post(orig_post, body)
    fe.call = call


def _ensure_backends() -> tuple[object, object]:
    with _BACKEND_LOCK:
        if "bc" in _BACKENDS and "bsc" in _BACKENDS:
            return _BACKENDS["bc"], _BACKENDS["bsc"]
        for d in (RUN_C, RUN_S, RES_DIR):
            d.mkdir(parents=True, exist_ok=True)
        bc = _load_mod("wd_bc", ROOT / "experiments" / "beam-catslog" / "beam_catslog.py")
        bsc = _load_mod("wd_bsc", ROOT / "experiments" / "beam-scale" / "beam_scale.py")
        bc.RUN, bsc.RUN, bsc.bc.RUN = RUN_C, RUN_S, RUN_C
        bc.WORKERS = bsc.WORKERS = bsc.bc.WORKERS = WORKERS
        fes = list({id(f): f for f in (bc.fe, bsc.fe, bsc.bc.fe)}.values())
        for fe in fes:
            _patch_fe(fe)
        _BACKENDS["bc"] = bc
        _BACKENDS["bsc"] = bsc
        return bc, bsc


def load_diary(scale: str, cid: str) -> dict:
    return json.loads((DIARY_DIR[scale] / f"conv_{cid}.json").read_text(encoding="utf-8"))


def load_convs(scale: str, cids: list[str] | tuple[str, ...]) -> list[dict]:
    bc, bsc = _ensure_backends()
    cid_list = [str(c) for c in cids]
    convs = bc.ca.load_beam(cid_list) if scale == "100k" else bsc.load_split_convs(scale, cid_list)
    assert [str(c["conversation_id"]) for c in convs] == cid_list
    return convs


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


def _nugget_ds(bsc, bc, rubric_item: str, ans: str, split: str) -> float:
    prompt = bsc.UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
    p = RUN_S / "calls" / "judge_nuggets_ds" / split / f"{sha256_hex(bsc.MODEL_DS + chr(10) + prompt)[:24]}.json"

    def chk(c):
        try:
            float(bc.parse_json_loose(c)["score"])
            return None
        except Exception:  # noqa: BLE001
            return "bad"

    raw = bsc.llm_call_strict(
        p,
        [{"role": "user", "content": prompt}],
        model=bsc.MODEL_DS,
        validator=chk,
        max_tokens=8192,
        json_object=True,
        reasoning_effort="low",
    )
    return max(0.0, min(1.0, float(bc.parse_json_loose(raw)["score"])))


def prepare_100k_subset_convs(
    convs: list[dict],
    answers: dict[str, str],
) -> tuple[list[dict], dict[str, str], dict[str, str]]:
    """Build subset 100K conv dicts with `repr(sub_pq)` and all 10 category keys for `bc.official_score_probes`."""
    pid_set = set(answers.keys())
    sub_convs: list[dict] = []
    remap_to_orig: dict[str, str] = {}
    sub_ans: dict[str, str] = {}
    for c in convs:
        cid = str(c["conversation_id"])
        raw_pq = c.get("probing_questions") or {}
        pqs = ast.literal_eval(raw_pq) if isinstance(raw_pq, str) else raw_pq
        sub_pq: dict[str, list] = {cat: [] for cat in CATS}
        keep_any = False
        for cat in CATS:
            for q_idx, qo in enumerate(pqs.get(cat, [])):
                orig_pid = f"c{cid}_{cat}_{q_idx}"
                if orig_pid in pid_set:
                    new_idx = len(sub_pq[cat])
                    new_pid = f"c{cid}_{cat}_{new_idx}"
                    sub_pq[cat].append(qo)
                    remap_to_orig[new_pid] = orig_pid
                    sub_ans[new_pid] = answers[orig_pid]
                    keep_any = True
        if keep_any:
            sub_convs.append({**c, "probing_questions": repr(sub_pq)})
    return sub_convs, sub_ans, remap_to_orig


def _nugget_official_100k(bc, rubric_item: str, ans: str) -> float:
    """Exact mirror of `beam_catslog.official_score_probes._nugget_score` (same prompt, cache path, and validator)."""
    prompt = bc.UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
    h = sha256_hex(prompt)[:24]
    p = bc.RUN / "calls" / "official_nuggets" / f"{h}.json"
    sota_p = bc.SOTA_RUN / "calls" / "official_beam_nuggets" / f"{h}.json"
    if not p.exists() and sota_p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sota_p.read_bytes())

    def _chk(c: str):
        try:
            o = bc.parse_json_loose(c)
            if isinstance(o, dict) and "score" in o:
                float(o["score"])
                return None
            return "no_score"
        except Exception:  # noqa: BLE001
            return "bad_json"

    raw = bc.llm_json_call(p, [{"role": "user", "content": prompt}], validator=_chk, max_tokens=4096, json_object=True)
    return float(bc.parse_json_loose(raw)["score"])


def score_probes(scale: str, convs: list[dict], probes: list[dict], answers: dict[str, str]) -> dict[str, dict]:
    """Exact official BEAM + Per-Item scoring matching R50 (`catsco/deepseek-flash`, read-through cached)."""
    assert scale in ("100k", "500k", "1m"), scale
    bc, bsc = _ensure_backends()
    if scale == "100k":
        pid_set = {p["probe_id"] for p in probes}
        full_probes = extract_probes(convs)
        full_answers = {p["probe_id"]: answers.get(p["probe_id"], "") for p in full_probes}
        has_all_cats = len({p["category"] for p in probes}) == len(CATS)
        if pid_set == set(full_answers) or (has_all_cats and any(p["category"] == "event_ordering" for p in probes)):
            if pid_set == set(full_answers):
                off = {
                    r["probe_id"]: r["score"]
                    for r in bc.official_score_probes(convs, full_answers, "watchdog")["per_probe"]
                }
            else:
                sub_convs, sub_ans, remap_to_orig = prepare_100k_subset_convs(
                    convs, {pid: answers[pid] for pid in pid_set}
                )
                raw_off = bc.official_score_probes(sub_convs, sub_ans, "watchdog")["per_probe"]
                off = {remap_to_orig[r["probe_id"]]: r["score"] for r in raw_off}
        else:
            # Partial non-EO subset (e.g., Watchdog changed probes): evaluate exact 100K official nuggets in parallel
            non_eo = [p for p in probes if p["category"] != "event_ordering"]
            jobs = [(ri, answers[p["probe_id"]]) for p in non_eo for ri in p["rubric"]]
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                list(ex.map(lambda j: _nugget_official_100k(bc, j[0], j[1]), jobs))
            off = {
                p["probe_id"]: (
                    sum(_nugget_official_100k(bc, ri, answers[p["probe_id"]]) for ri in p["rubric"]) / len(p["rubric"])
                    if p["rubric"]
                    else 0.0
                )
                for p in non_eo
            }

        eo = [p for p in probes if p["category"] == "event_ordering"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            eo_items = dict(
                zip(
                    [p["probe_id"] for p in eo],
                    ex.map(
                        lambda p: (
                            sum(_nugget_ds(bsc, bc, r_it, answers[p["probe_id"]].strip(), "100k") for r_it in p["rubric"])
                            / len(p["rubric"])
                            if answers[p["probe_id"]].strip()
                            else 0.0
                        ),
                        eo,
                    ),
                )
            )
        rows = {}
        for p in probes:
            pid = p["probe_id"]
            rows[pid] = {
                "cat": p["category"],
                "cid": p["conv_id"],
                "off": float(off[pid]),
                "item": float(eo_items.get(pid, off[pid])),
            }
        return rows

    res = bsc.score_probes_official_and_amb(probes, answers, scale)
    return {
        r["probe_id"]: {
            "cat": r["category"],
            "cid": r["conv_id"],
            "off": float(r["official_score"]),
            "item": float(r["amb_score"]),
        }
        for r in res["per_probe"]
    }


# --------------------------------------------------------------------------- Metrics & Conversation-Cluster Bootstrap
def cat_means(rows: dict[str, dict], key: str) -> dict[str, float]:
    by: dict[str, list[float]] = collections.defaultdict(list)
    for r in rows.values():
        by[r["cat"]].append(float(r[key]))
    return {c: 100.0 * sum(by[c]) / len(by[c]) for c in CATS if by[c]}


def composite(rows: dict[str, dict], key: str) -> float:
    cm = cat_means(rows, key)
    return sum(cm.values()) / len(cm) if cm else 0.0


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
        "per_item": round(composite(rows, "item"), 2),
        "official": round(composite(rows, "off"), 2),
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


def paired_bootstrap(
    groups: list[tuple[dict[str, dict], dict[str, dict]]],
    key: str,
    B: int = 10_000,
    seed: int = 0,
) -> dict:
    """Exact paired conversation-cluster + category-stratified probe bootstrap matching `analyze_r29.paired`.

    `groups` is a list of `(arm_rows, base_rows)` dicts.
    - For a single split (or probe-weighted pooled 480 where conversation IDs are disambiguated by scale),
      pass `[(arm_rows, base_rows)]`.
    - For equal-scale pooled average across scales, pass `[(arm_100k, base_100k), (arm_500k, base_500k), (arm_1m, base_1m)]`.
    """

    def comp_diff(items: list[tuple[str, float]]) -> float:
        by: dict[str, list[float]] = collections.defaultdict(list)
        for cat, d in items:
            by[cat].append(d)
        return 100.0 * sum(sum(v) / len(v) for v in by.values()) / len(by)

    prepared = []
    for arm, base in groups:
        pc: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
        for pid, r in arm.items():
            cluster_key = str(r.get("cluster_id") or r["cid"])
            pc[cluster_key].append((r["cat"], float(r[key]) - float(base[pid][key])))
        prepared.append(pc)

    point = sum(comp_diff([x for c in pc for x in pc[c]]) for pc in prepared) / len(prepared)
    rng = random.Random(seed)
    cl: list[float] = []
    pr: list[float] = []
    for _ in range(B):
        cl.append(
            sum(
                comp_diff([x for c in [rng.choice(list(pc)) for _ in pc] for x in pc[c]])
                for pc in prepared
            )
            / len(prepared)
        )
        tot = 0.0
        for pc in prepared:
            bycat: dict[str, list[float]] = collections.defaultdict(list)
            for c in pc:
                for cat, d in pc[c]:
                    bycat[cat].append(d)
            tot += comp_diff([(cat, rng.choice(v)) for cat, v in bycat.items() for _ in v])
        pr.append(tot / len(prepared))

    cl.sort()
    pr.sort()
    q = lambda xs, a: round(xs[int(a * B)], 2)  # noqa: E731
    diffs = [float(r[key]) - float(base[pid][key]) for arm, base in groups for pid, r in arm.items()]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    ties = len(diffs) - wins - losses
    return {
        "diff_pp": round(point, 2),
        "cluster_ci95": [q(cl, 0.025), q(cl, 0.975 - 1e-9)],
        "cluster_ci90": [q(cl, 0.05), q(cl, 0.95 - 1e-9)],
        "probe_ci95": [q(pr, 0.025), q(pr, 0.975 - 1e-9)],
        "probe_ci90": [q(pr, 0.05), q(pr, 0.95 - 1e-9)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n": len(diffs),
        "clusters": [len(pc) for pc in prepared],
    }


def compare_arms(arm_rows: dict[str, dict], base_rows: dict[str, dict], B: int = 10_000, seed: int = 0) -> dict:
    sa = summarize_rows(arm_rows)
    sb = summarize_rows(base_rows)
    p_item = paired_bootstrap([(arm_rows, base_rows)], "item", B=B, seed=seed)
    p_off = paired_bootstrap([(arm_rows, base_rows)], "off", B=B, seed=seed)
    cat_delta_item = {
        k: round(sa["cats_per_item"][k] - sb["cats_per_item"][k], 2) for k in sa["cats_per_item"]
    }
    cat_delta_off = {
        k: round(sa["cats_official"][k] - sb["cats_official"][k], 2) for k in sa["cats_official"]
    }
    return {
        "arm": sa,
        "base": sb,
        "delta_per_item": round(sa["per_item"] - sb["per_item"], 2),
        "delta_official": round(sa["official"] - sb["official"], 2),
        "delta_nine_cat_ex_eo": round(sa["nine_cat_ex_eo"] - sb["nine_cat_ex_eo"], 2),
        "paired_per_item": p_item,
        "paired_official": p_off,
        "cat_delta_per_item": cat_delta_item,
        "cat_delta_official": cat_delta_off,
    }


def spend_summary() -> dict:
    LEDGER.refresh()
    by_phase_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
    by_phase: dict[str, float] = collections.defaultdict(float)
    for r in LEDGER.rows.values():
        if r["state"] == "settled":
            k = f"{r['phase']}|{r['model']}|{r.get('effort')}"
            by_phase_model[k][0] += 1
            by_phase_model[k][1] += r["usd"]
            by_phase[r["phase"]] += r["usd"]
    fe_path = RUN_DIR / "ledger.jsonl"
    fe_rows = [json.loads(x) for x in fe_path.read_text(encoding="utf-8").splitlines() if x.strip()] if fe_path.exists() else []
    fe_by_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
    for r in fe_rows:
        fe_by_model[r["model"]][0] += 1
        fe_by_model[r["model"]][1] += LEDGER.usd(r["model"], r.get("usage"))
    fe_usd = round(sum(v[1] for v in fe_by_model.values()), 4)
    led_usd = round(LEDGER.settled(), 4)
    return {
        "settled_usd": led_usd,
        "committed_usd": round(LEDGER.committed(), 4),
        "code_cap_usd": CODE_CAP,
        "owner_cap_usd": OWNER_CAP,
        "remaining_before_code_cap_usd": round(CODE_CAP - led_usd, 4),
        "states": LEDGER.states(),
        "by_phase_settled_usd": {k: round(v, 4) for k, v in sorted(by_phase.items())},
        "by_phase_model_effort": {k: [n, round(v, 4)] for k, (n, v) in sorted(by_phase_model.items())},
        "fe_backstop": {
            "rows": len(fe_rows),
            "usd": fe_usd,
            "by_model": {k: [n, round(v, 4)] for k, (n, v) in sorted(fe_by_model.items())},
            "discrepancy_usd": round(abs(led_usd - fe_usd), 4),
        },
    }
