"""Self-contained core primitives for the 100% Unified Zero-Branch SMASH Pull Architecture.

Zero scale branches, zero external dependencies beyond Python stdlib, and zero imports from
untracked experiment folders. Safe by default: Ledger defaults to dry=True ($0 offline mode)
so no paid LLM API call can ever execute unless explicitly enabled by a caller.
"""
from __future__ import annotations

import ast
import collections
import datetime as dt
import fcntl
import hashlib
import json
import math
import random
import re
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

GO_MAIN = ROOT / "experiments" / "beam-unified" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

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
CAT_ABBR = {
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
AB = CAT_ABBR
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


def go_main_sha() -> str:
    return sha256_hex(GO_MAIN.read_bytes())


def go_main_ok() -> bool:
    return GO_MAIN.exists() and go_main_sha() == GO_MAIN_SHA


def clip_utf8(text: str, max_bytes: int) -> str:
    """Clip UTF-8 string cleanly on codepoint boundary to <= max_bytes (plus '...' when clipped)."""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8", errors="ignore") + "..."


def chunk_utf8(text: str, size: int = 24_000) -> list[str]:
    """Split UTF-8 string into byte-exact chunks without splitting multi-byte codepoints."""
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
    """Parse a JSON object from model output, tolerating fenced markdown blocks or surrounding prose."""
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
    """Exact mirror of catslog runtime.RenderAgentKnowledgeSourceText (agent-knowledge-source/1)."""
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
    """Ensure ordered_list / 'ONLY N items' responses have zero preamble, numbering, or blank lines."""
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


def build_m0_store(conv: dict) -> dict:
    """Unified, scale-agnostic lossless M0 store builder.

    Zero pure-Python BM25 (all search runs on C-native SQLite FTS5) and unshifted real_date
    everywhere shown to models.
    """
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
    """Extract probes across all 10 BEAM categories; strips any plan_reference metadata."""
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
    """Map each probe_id to its sorted list of gold M0 turn indices."""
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


class BudgetStop(RuntimeError):
    pass


class DryRunCall(RuntimeError):
    pass


DEFAULT_PRICE = {
    "zai/glm-5.3-flash": {"input": 0.15, "output": 0.50, "cache_read": 0.03},
    "catsco/deepseek-flash": {"input": 0.15, "output": 0.60, "cache_read": 0.003},
}


class Ledger:
    """Flock-safe pre-dispatch reservation ledger. Defaults to dry=True ($0 offline safety)."""

    def __init__(
        self,
        path: Path | None = None,
        cap: float = 0.0,
        price: dict[str, dict[str, float]] | None = None,
        dry: bool = True,
    ):
        self.path = path
        self.cap = float(cap)
        self.price = dict(DEFAULT_PRICE if price is None else price)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict] = {}
        self.phase = "unified"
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
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get(
            "prompt_cache_hit_tokens"
        ) or 0
        return (
            (usage.get("prompt_tokens", 0) - cached) * p["input"]
            + cached * p["cache_read"]
            + usage.get("completion_tokens", 0) * p["output"]
        ) / 1e6

    def reserve_for(self, body: dict) -> float:
        p = self.price[body["model"]]
        return (
            math.ceil(nb(json.dumps(body)) / 2) * p["input"] * 1e-6
            + int(body.get("max_tokens") or 16384) * p["output"] * 1e-6
        )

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

    def states(self) -> dict[str, int]:
        return dict(collections.Counter(r["state"] for r in self.rows.values()))

    def _put(self, row: dict) -> None:
        self._sync()
        self.rows[row["id"]] = row
        if self.path is not None:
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
            "t": round(time.time(), 1),
        }
        with self.cond:
            while True:
                with self._Flock(self.path):
                    self._sync()
                    if self.halt:
                        raise BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    if not any(r["state"] == "in_flight" for r in self.rows.values()):
                        self.halt = f"BudgetStop at committed ${cur:.4f} (+{res:.4f} > {self.cap:.4f})"
                        self.cond.notify_all()
                        raise BudgetStop(self.halt)
                self.cond.wait(timeout=1.0)

    def settle(self, row: dict, status: int, env: dict | None) -> None:
        with self.cond:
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
