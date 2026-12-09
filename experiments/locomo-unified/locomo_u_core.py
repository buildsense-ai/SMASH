"""Unified Zero-Embedding $0-Write SMASH Core for LoCoMo.

Design invariants (verified offline at $0 in test_locomo_unified.py):
1. ZERO external embeddings: hard-blocks any /embeddings HTTP API call and forbids
   loading .npz vector caches.
2. $0 write-time LLM cost: lossless M0 turn store (preserving blip_caption +
   deterministic relative-date hints) and deterministic L2 Macro-Spine + C-native
   SQLite FTS5 index built purely offline at $0.
3. Scale-branchless Pull runtime: L2 Macro-Spine (KV-cached per conversation) +
   QUESTION FRAME (top-6 FTS5 hits), plus search_m0, turn-atomic read_turns
   (ReadReceipt), scan_timeline, and date_diff, with No-Step-0-Final enforcement.
4. Silence-by-Default Speaker/Premise Watchdog: off-loop over pinned M0 turns +
   question; silent by default when speaker & attribute match; emits <= 400 B
   100%-verbatim-quote-verified SPEAKER_PREMISE_ALERT card only on positive
   speaker-swap or premise contradiction.
5. Flock-safe Spend Ledger (runs/locomo-unified/ledger.jsonl): dry=True by
   default for $0 unit tests; hard CODE_CAP = $2.80 USD pre-dispatch under fcntl.flock.
"""
from __future__ import annotations

import bisect
import calendar
import collections
import datetime as dt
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
LOCOMO_JSON = ROOT / "runs" / "locomo-data" / "original" / "data" / "locomo10.json"
RUNS_DIR = ROOT / "runs" / "locomo-unified"
DEFAULT_LEDGER_PATH = RUNS_DIR / "ledger.jsonl"

GO_MAIN = ROOT / "experiments" / "beam-unified" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

BASE_URL = "http://127.0.0.1:3425/v1"
CODE_CAP = 2.80

DEV5_CONVS = frozenset({"conv-26", "conv-30", "conv-41", "conv-42", "conv-43"})
HOLDOUT5_CONVS = frozenset({"conv-44", "conv-47", "conv-48", "conv-49", "conv-50"})

# Exact allowed models and pricing per 1M tokens: (input, cached_input, output)
ALLOWED_MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "catsco/deepseek-flash": (0.15, 0.003, 0.60),
    "zai/glm-5.3-flash": (0.15, 0.03, 0.50),
    "openai/gpt-4o-mini-2024-07-18": (0.15, 0.075, 0.60),
}
JUDGE_MODEL = "openai/gpt-4o-mini-2024-07-18"
JUDGE_PINNED_SUFFIX = "gpt-4o-mini-2024-07-18"

# Budgets & Pull constants
L2_MAX_BYTES = 96_000
FLAT_BUDGET_BYTES = 8_192
PAGE_TURNS = 24_000
CHUNK_OVER = 48_000
CHUNK_SIZE = 24_000
SCAN_BUDGET = 32_000
WATCHDOG_CARD_MAX_BYTES = 400
MAX_TOOL_ROUNDS = 4
FRAME_K = 6
FRAME_SNIP = 300
SEARCH_M0_TOP = 12
PREVIEW_BYTES = 260

ALL_TOOLS = frozenset({"search_m0", "read_turns", "scan_timeline", "date_diff"})
ACTIONS = ALL_TOOLS | {"final"}

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

_STOP = frozenset(
    "a an the is are was were be been being have has had do does did will would shall should "
    "can could may might must to of in for on with at by from as into through during before after "
    "above below between out off over under again further then once here there when where why how "
    "all any both each few more most other some such no nor not only own same so than too very "
    "just now what which who whom this that these those i me my we our you your he him his she her "
    "it its they them their and but if or because about up down get got go went say said tell told "
    "really yeah yes okay oh hey hi haha lol".split()
)
_TECH_2CHAR = frozenset({"uk", "us", "tv", "ai", "dj", "vr", "3d", "2d", "id", "pr", "hr", "er", "la", "ny"})
UNIT_SPLIT_RE = re.compile(r"(\d)([A-Za-z]{1,6})\b")

_MON_RE = (
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_D1 = re.compile(_MON_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?")
_D2 = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON_RE + r"\b\.?(?:,?\s+(\d{4}))?")
_D3 = re.compile(r"\b(20\d\d|19\d\d)-(\d{2})-(\d{2})\b")

# Exact verbatim Mem0 J-protocol judge prompt (identical to runs/e2-m-hybrid/judge_e2.py & step2_locomo_judge.py)
JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""

FLAT_ANSWER_SYSTEM = (
    "You are answering factual questions about a multi-session conversation between two people. "
    "Use ONLY the provided timestamped conversation excerpts. "
    "Pay careful attention to who said what and to the exact session dates to resolve relative time expressions "
    "(e.g., 'yesterday', 'last Friday', 'next month', 'two weeks ago') into specific dates/months/years. "
    "Give the shortest accurate answer supported by the excerpts. "
    "If the excerpts do not contain the answer, reply: No information available."
)

SYSTEM_SMASH_PULL = """You answer a question about a multi-session conversation between two people.
You are given the L2 MACRO-SPINE (one line per session B1..B_N with exact date/time, turn range, per-speaker keywords, and media descriptions) and a QUESTION FRAME (top 6 FTS5 candidate turns; previews clipped).
The verbatim conversation turns (M0) are the only evidence. You MUST call at least one verification tool before emitting "final" ("final" is disallowed at step 0).

Tools (at most 4 tool rounds, then emit "final"):
Respond with ONE raw JSON object only (no XML, no DSML tags, no surrounding prose).
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>"} -> read whole verbatim turns (including [Image: ...] captions and [Date hints: ...]). Tip: read [k-1, k, k+1] around a candidate turn to see who asked and who answered!
- {"action": "search_m0", "query": "<keywords>", "speaker": null | "<name>", "session": null | <int>, "session_range": null | [b_lo, b_hi]} -> top 12 FTS5 matching turns with centered previews.
- {"action": "scan_timeline", "query": null | "<keywords>", "session": null | <int>, "session_range": null | [b_lo, b_hi]} -> session-stratified chronological scan across B1..B_N (or session_range) to trace dates, counts, or multi-hop events.
- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.

Final answer:
{"action": "final", "mode": "direct" | "abstain", "supporting_turns": [<int>, ...], "response": "<shortest accurate answer, or 'No information available.'>"}

Verification rules:
1. Verify WHO experienced, did, said, or owns the queried fact in verbatim M0 turns. In a two-person chat, Speaker B congratulating or asking Speaker A about X does NOT mean Speaker B did X. If the question asks about Speaker A doing/experiencing/owning X, but M0 shows ONLY Speaker B did X (or explicitly contradicts a presupposed detail like grandma vs grandpa or a denial like "never been"), emit mode "abstain" with response "No information available.".
2. If a SPEAKER_PREMISE_ALERT watchdog card is present, verify the cited turn and check whether the queried speaker actually has supporting M0 evidence; if not, abstain with "No information available.".
3. Inference / hypothetical questions ("Would X...", "Could X...", "What ... would X likely..."): if grounded in X's recorded M0 turns, answer concisely from X's turns (do NOT over-abstain merely because a hypothetical outcome was not literally stated).
4. Temporal resolution: use session dates and [Date hints: ...] to resolve relative time ("yesterday", "last Friday", "next month") into specific dates/months/years.
5. Keep "response" concise and direct (a short phrase, date, or one concise sentence; "No information available." when unanswerable)."""

WATCHDOG_SYSTEM = """You are an off-loop Silence-by-Default Speaker/Premise Watchdog.
You receive: (1) the Question, (2) the two conversation speakers, and (3) Pinned M0 turns ([Turn k] (date, Speaker): text).

Default output is SILENT: {"alert": false}

Emit an alert ONLY when the pinned M0 turns POSITIVELY show one of:
1. "speaker_swap": The question asks about Speaker A doing/experiencing/owning/feeling X, and the pinned M0 turns show that X actually belongs to Speaker B (NOT Speaker A) — even if Speaker A asked about or congratulated Speaker B on X.
2. "premise_contradiction": The question presupposes a specific entity, relationship, or event for a speaker, and a pinned M0 turn explicitly denies it (e.g. "never been", "don't have") or states a directly conflicting entity/category (e.g. "grandma" instead of "grandpa", "flowers" instead of "vegetables", "sushi" instead of "pizza").

CRITICAL SILENCE RULES (output {"alert": false}):
- If the named speaker's turns match/support the queried fact -> {"alert": false}.
- If the question is a hypothetical, commonsense, or likelihood inference ("Would X...", "Could X...", "likely") grounded in X's turns -> {"alert": false}.
- If the pinned turns simply do not mention the topic at all (no conflicting speaker turn and no contradiction) -> {"alert": false}.

When firing, output ONE JSON object with an EXACT verbatim substring copied character-for-character from Turn k:
{"alert": true, "kind": "speaker_swap" | "premise_contradiction", "turn": <int k>, "quote": "<EXACT verbatim substring of Turn k>", "contrast": "<short 1-line contrast, <= 100 chars>"}"""


# --------------------------------------------------------------------------- Zero-Embedding & Integrity Guards
class ZeroEmbeddingViolation(RuntimeError):
    pass


class SpendCapExceeded(RuntimeError):
    pass


class PinnedModelError(RuntimeError):
    pass


def forbid_embedding_url(url: str) -> None:
    if "embedding" in str(url or "").lower():
        raise ZeroEmbeddingViolation(f"Zero-embedding invariant violated: blocked URL {url!r}")


def forbid_npz_load(path: str | os.PathLike) -> None:
    if str(path).lower().endswith(".npz"):
        raise ZeroEmbeddingViolation(f"Zero-embedding invariant violated: blocked .npz vector cache {path!r}")


def sha256_hex(data: str | bytes) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def go_main_sha() -> str:
    return sha256_hex(GO_MAIN.read_bytes())


def go_main_ok() -> bool:
    return GO_MAIN.exists() and go_main_sha() == GO_MAIN_SHA


def nb(text: str) -> int:
    return len(text.encode("utf-8"))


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


def clip_utf8_exact(text: str, max_bytes: int) -> str:
    """Clip UTF-8 string cleanly on codepoint boundary WITHOUT adding '...' (preserves verbatim substring!)."""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8", errors="ignore")


def chunk_utf8(text: str, size: int = CHUNK_SIZE) -> list[str]:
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


_DSML_INVOKE_RE = re.compile(
    r"<[|｜\s]*DSML[|｜\s]*invoke\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</[|｜\s]*DSML[|｜\s]*invoke>",
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r"<[|｜\s]*DSML[|｜\s]*parameter\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</[|｜\s]*DSML[|｜\s]*parameter>",
    re.DOTALL,
)


def parse_action_loose(content: str) -> dict:
    """Parse JSON action object or fallback DeepSeek DSML invoke block into an action dict."""
    try:
        obj = parse_json_loose(content)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = _DSML_INVOKE_RE.search(content or "")
    if m:
        out: dict = {"action": m.group(1).strip()}
        for pm in _DSML_PARAM_RE.finditer(m.group(2)):
            k = pm.group(1).strip()
            v_raw = pm.group(2).strip()
            try:
                out[k] = json.loads(v_raw)
            except Exception:
                out[k] = v_raw
        return out
    return {}


# --------------------------------------------------------------------------- Flock-Safe Spend Ledger
def cost_of_usage(model: str, usage: dict) -> float:
    if model not in ALLOWED_MODEL_PRICING:
        raise ValueError(f"Model {model!r} is not in ALLOWED_MODEL_PRICING")
    p_in, p_cache, p_out = ALLOWED_MODEL_PRICING[model]
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    uncached = max(0, prompt - cached)
    return (uncached * p_in + cached * p_cache + completion * p_out) / 1e6


class SpendLedger:
    """Flock-safe JSONL spend ledger defaulting to dry=True ($0 offline mode)."""

    def __init__(
        self,
        path: Path = DEFAULT_LEDGER_PATH,
        cap_usd: float = CODE_CAP,
        dry: bool = True,
        base_url: str = BASE_URL,
    ):
        self.path = Path(path)
        self.cap_usd = float(cap_usd)
        self.dry = bool(dry)
        self.base_url = base_url.rstrip("/")
        self._local_lock = threading.Lock()

    def total_usd(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                total += float(json.loads(line).get("usd") or 0.0)
        return total

    def pre_dispatch_check(self, estimated_usd: float = 0.0) -> float:
        """Under fcntl.flock, check that current spend + estimated_usd < cap_usd."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._local_lock, open(self.path, "a+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0)
                total = sum(float(json.loads(ln).get("usd") or 0.0) for ln in f.read().splitlines() if ln.strip())
                if total + estimated_usd >= self.cap_usd:
                    raise SpendCapExceeded(
                        f"CODE_CAP ${self.cap_usd:.2f} reached/exceeded: current=${total:.4f}, est=${estimated_usd:.4f}"
                    )
                return total
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def record(self, arm: str, stage: str, model: str, usage: dict, key: str = "") -> float:
        usd = cost_of_usage(model, usage)
        details = usage.get("prompt_tokens_details") or {}
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arm": arm,
            "stage": stage,
            "model": model,
            "key": key,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": int(details.get("cached_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "usd": round(usd, 8),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._local_lock, open(self.path, "a+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(json.dumps(row) + "\n")
                f.flush()
                f.seek(0)
                total = sum(float(json.loads(ln).get("usd") or 0.0) for ln in f.read().splitlines() if ln.strip())
                return total
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        timeout: int = 90,
        pinned_suffix: str | None = None,
        arm: str = "",
        stage: str = "",
        key: str = "",
        retries: int = 5,
    ) -> dict:
        if self.dry:
            raise RuntimeError("SpendLedger(dry=True): live HTTP chat calls are disabled in dry mode.")
        if model not in ALLOWED_MODEL_PRICING:
            raise ValueError(f"Disallowed model {model!r}; allowed={sorted(ALLOWED_MODEL_PRICING)}")
        if model == "zai/glm-5.3-flash" and max_tokens < 1024:
            raise ValueError(f"zai/glm-5.3-flash requires max_tokens >= 1024, got {max_tokens}")
        if model == JUDGE_MODEL:
            if temperature != 0 or max_tokens != 100:
                raise ValueError(f"Judge model {JUDGE_MODEL} requires temperature=0, max_tokens=100")
            pinned_suffix = JUDGE_PINNED_SUFFIX

        url = f"{self.base_url}/chat/completions"
        forbid_embedding_url(url)
        self.pre_dispatch_check(estimated_usd=0.0)

        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        data = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(retries):
            self.pre_dispatch_check(estimated_usd=0.0)
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer magpie"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                resp_model = str(body.get("model") or "")
                if pinned_suffix and not resp_model.endswith(pinned_suffix):
                    raise PinnedModelError(
                        f"Expected model ending with {pinned_suffix!r}, got {resp_model!r}"
                    )
                msg = body["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                usage = body.get("usage") or {}
                self.record(arm, stage, model, usage, key=key)
                return {
                    "content": content,
                    "reasoning_content": msg.get("reasoning_content") or "",
                    "usage": usage,
                    "model": resp_model,
                }
            except (PinnedModelError, SpendCapExceeded, ZeroEmbeddingViolation):
                raise
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (400, 401, 402, 403, 404):
                    raise
                time.sleep(min(2 ** attempt, 16) + random.uniform(0.1, 0.5))
            except Exception as exc:
                last_err = exc
                time.sleep(min(2 ** attempt, 16) + random.uniform(0.1, 0.5))
        raise RuntimeError(f"chat failed after {retries} attempts: {last_err}")


# --------------------------------------------------------------------------- LoCoMo Data & Splits
def parse_locomo_datetime(dt_str: str) -> dt.datetime | None:
    try:
        return dt.datetime.strptime(dt_str.strip(), "%I:%M %p on %d %B, %Y")
    except Exception:
        return None


def annotate_relative_time(text: str, parsed_dt: dt.datetime | None) -> str:
    """Zero-LLM deterministic relative-time hints appended cleanly after verbatim text."""
    if parsed_dt is None or not text:
        return text
    low = text.lower()
    hints: list[str] = []
    if re.search(r"\byesterday\b", low):
        hints.append(f"yesterday={(parsed_dt - dt.timedelta(days=1)).strftime('%d %B %Y')}")
    if re.search(r"\btomorrow\b", low):
        hints.append(f"tomorrow={(parsed_dt + dt.timedelta(days=1)).strftime('%d %B %Y')}")
    if re.search(r"\blast week\b", low):
        hints.append(f"last week~={(parsed_dt - dt.timedelta(days=7)).strftime('%d %B %Y')}")
    if re.search(r"\bnext week\b", low):
        hints.append(f"next week~={(parsed_dt + dt.timedelta(days=7)).strftime('%d %B %Y')}")
    if re.search(r"\blast month\b", low):
        m = parsed_dt.month - 1 or 12
        y = parsed_dt.year - (1 if parsed_dt.month == 1 else 0)
        hints.append(f"last month={dt.date(y, m, 1).strftime('%B %Y')}")
    if re.search(r"\bnext month\b", low):
        m = (parsed_dt.month % 12) + 1
        y = parsed_dt.year + (1 if parsed_dt.month == 12 else 0)
        hints.append(f"next month={dt.date(y, m, 1).strftime('%B %Y')}")
    if re.search(r"\blast year\b", low):
        hints.append(f"last year={parsed_dt.year - 1}")
    for m_wd in re.finditer(r"\blast (monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low):
        wd = WEEKDAYS[m_wd.group(1)]
        diff = (parsed_dt.weekday() - wd) % 7 or 7
        hints.append(f"last {m_wd.group(1)}={(parsed_dt - dt.timedelta(days=diff)).strftime('%d %B %Y')}")
    if not hints:
        return text
    return f"{text} [Date hints: {'; '.join(hints[:3])}]"


def extract_locomo_turns(conv_item: dict) -> tuple[list[dict], list[dict]]:
    """Build lossless M0 turns (preserving blip_caption) and session metadata at $0."""
    conv = conv_item["conversation"]
    sess_nums = sorted(
        int(k.split("_")[1])
        for k in conv
        if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list)
    )
    turns: list[dict] = []
    sessions: list[dict] = []
    for snum in sess_nums:
        dt_str = conv.get(f"session_{snum}_date_time", "")
        parsed_dt = parse_locomo_datetime(dt_str)
        iso_date = parsed_dt.date().isoformat() if parsed_dt else ""
        sturns = conv[f"session_{snum}"]
        sess_tis: list[int] = []
        for pos, t in enumerate(sturns):
            raw_txt = (t.get("text") or "").strip()
            cap = (t.get("blip_caption") or "").strip()
            if raw_txt and cap:
                body = f"{raw_txt} [Image: {cap}]"
            elif cap:
                body = f"[Image: {cap}]"
            else:
                body = raw_txt
            annotated = annotate_relative_time(body, parsed_dt)
            ti = len(turns)
            sess_tis.append(ti)
            turns.append({
                "turn_idx": ti,
                "session_num": snum,
                "pos_in_session": pos,
                "date_time": dt_str,
                "iso_date": iso_date,
                "dia_id": t["dia_id"],
                "speaker": t["speaker"],
                "raw_text": raw_txt,
                "blip_caption": cap,
                "text": body,
                "annotated_text": annotated,
                "render": f"[Turn {ti} | {t['dia_id']} | Session B{snum} ({dt_str})]\n{t['speaker']}: {annotated}",
            })
        sessions.append({
            "session_num": snum,
            "date_time": dt_str,
            "iso_date": iso_date,
            "turn_indices": sess_tis,
        })
    return turns, sessions


def load_locomo(path: Path = LOCOMO_JSON, split: str = "all10") -> tuple[dict[str, dict], list[dict]]:
    """Load LoCoMo conversations and QA items for 'dev5', 'holdout5', or 'all10'."""
    if split not in ("dev5", "holdout5", "all10"):
        raise ValueError(f"Unknown split {split!r}")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    convs: dict[str, dict] = {}
    items: list[dict] = []
    for c in data:
        sid = c["sample_id"]
        in_split = (
            split == "all10"
            or (split == "dev5" and sid in DEV5_CONVS)
            or (split == "holdout5" and sid in HOLDOUT5_CONVS)
        )
        if not in_split:
            continue
        convs[sid] = c
        for idx, q in enumerate(c["qa"]):
            task = f"original-{sid}-{idx}"
            evs = [p for e in q.get("evidence", []) for p in re.split(r"[;,\s]+", str(e).strip()) if p]
            items.append({
                "task": task,
                "sample_id": sid,
                "qa_idx": idx,
                "category": int(q["category"]),
                "question": q["question"],
                "answer": str(q.get("answer") if q.get("answer") is not None else ""),
                "adversarial_answer": str(q.get("adversarial_answer") or ""),
                "evidence": evs,
            })
    return convs, items


# --------------------------------------------------------------------------- Tokenization, Dates & Formatting
def _norm_u(s: str) -> str:
    ex = [f"{m.group(1)} {m.group(2)}" for m in UNIT_SPLIT_RE.finditer(s)]
    return (s + " " + " ".join(ex)) if ex else s


def _tiered_toks(query: str, max_terms: int = 24, exclude: set[str] | None = None) -> list[str]:
    excl = _STOP | (exclude or set())
    raw = [w for w in re.findall(r"[a-z0-9]+", _norm_u(str(query or "")).lower()) if len(w) >= 2]
    kept = list(
        dict.fromkeys(
            w for w in raw
            if (len(w) >= 3 or w.isdigit() or w in _TECH_2CHAR) and w not in excl
        )
    )
    chosen = kept[:max_terms] if kept else [w for w in dict.fromkeys(raw) if w not in (exclude or set())][:max_terms]
    return [w.replace('"', "") for w in chosen]


def _hit(word: str, term: str) -> bool:
    return word == term or (len(term) >= 5 and len(word) >= 5 and word[:5] == term[:5])


def match_anchors(text: str, terms: list[str], dates: bool = True) -> list[tuple[int, int, object]]:
    an: list[tuple[int, int, object]] = []
    if terms:
        for m in re.finditer(r"[A-Za-z0-9]+", text):
            w = m.group(0).lower()
            for k, t in enumerate(terms):
                if _hit(w, t):
                    an.append((m.start(), m.end(), k))
                    break
    if dates:
        for rx in (_D1, _D2, _D3):
            an += [(m.start(), m.end(), "D") for m in rx.finditer(text)]
    return sorted(an, key=lambda a: a[0])


def center_clip(text: str, query: str, n_bytes: int, dates: bool = True) -> str:
    if n_bytes <= 0:
        return ""
    if nb(text) <= n_bytes:
        return text
    an = match_anchors(text, _tiered_toks(query, max_terms=24), dates)
    if not an:
        return clip_utf8(text, n_bytes)
    starts = [a[0] for a in an]
    best = None
    for s0, _, _ in an:
        lo = max(0, s0 - n_bytes // 3)
        hi = lo + n_bytes
        i, j = bisect.bisect_left(starts, lo), bisect.bisect_right(starts, hi)
        ks = {a[2] for a in an[i:j] if a[1] <= hi}
        sc = len([k for k in ks if k != "D"]) + (0.5 if "D" in ks else 0.0)
        if best is None or sc > best[0]:
            best = (sc, lo)
    lo = best[1]
    if lo > 0:
        sp = text.find(" ", lo)
        lo = sp + 1 if 0 <= sp < lo + 24 else lo
    body = text[lo:]
    pre = "..." if lo > 0 else ""
    return pre + clip_utf8(body, max(1, n_bytes - nb(pre)))


def date_diff(d1: str, d2: str) -> str:
    try:
        a, b = dt.date.fromisoformat(str(d1).strip()[:10]), dt.date.fromisoformat(str(d2).strip()[:10])
    except ValueError:
        return "date_diff error: give both dates as YYYY-MM-DD."
    lo, hi = sorted((a, b))
    days = (hi - lo).days
    months = (hi.year - lo.year) * 12 + hi.month - lo.month
    if hi.day < lo.day:
        months -= 1
    ay, am = lo.year + (lo.month - 1 + months) // 12, (lo.month - 1 + months) % 12 + 1
    anchor = dt.date(ay, am, min(lo.day, calendar.monthrange(ay, am)[1]))
    rem = (hi - anchor).days
    sign = "" if b >= a else " (d2 is before d1)"
    return (
        f"{a.isoformat()} ({a:%A}) -> {b.isoformat()} ({b:%A}){sign}: {days} days = {days // 7} weeks {days % 7} days; "
        f"calendar: {months} months {rem} days"
    )


def _parse_sess_num(x) -> int | None:
    if x in (None, "", 0, False):
        return None
    m = re.fullmatch(r"\s*[BbSs]?(\d+)\s*", str(x))
    return int(m.group(1)) if m else None


def _parse_sess_range(sr) -> tuple[int, int] | None:
    if isinstance(sr, (list, tuple)) and len(sr) == 2:
        a, b = _parse_sess_num(sr[0]), _parse_sess_num(sr[1])
        if a is not None and b is not None:
            return (min(a, b), max(a, b))
    return None


def named_speakers_in_question(question: str, speaker_a: str, speaker_b: str) -> list[str]:
    """Match speaker names on word boundaries (first name or full name, possessive tolerant)."""
    ql = question.lower()
    out: list[str] = []
    for spk in (speaker_a, speaker_b):
        first = spk.split()[0].lower()
        cands = {spk.lower(), first}
        if any(re.search(r"\b" + re.escape(c) + r"(?:'s|s's|s')?\b", ql) for c in cands):
            out.append(spk)
    return out


# --------------------------------------------------------------------------- Unified Zero-Embedding Runtime
class LocomoRuntime:
    """Zero-embedding $0-write SMASH Pull runtime for a LoCoMo conversation."""

    def __init__(self, conv_item: dict):
        self.sample_id = str(conv_item["sample_id"])
        conv = conv_item["conversation"]
        self.speaker_a = str(conv["speaker_a"])
        self.speaker_b = str(conv["speaker_b"])
        self.turns, self.sessions = extract_locomo_turns(conv_item)
        self.session_nums = [s["session_num"] for s in self.sessions]
        self.session_dt = {s["session_num"]: s["date_time"] for s in self.sessions}
        self.dia_to_ti = {t["dia_id"]: t["turn_idx"] for t in self.turns}

        # C-native SQLite FTS5 over lossless M0 turns
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = threading.Lock()
        self._m0_df: dict[str, int] = {}
        self._chunks: dict[int, list[str]] = {}

        self.db.execute(
            "CREATE VIRTUAL TABLE m0 USING fts5("
            "ti UNINDEXED, sess UNINDEXED, speaker, body, date_str, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO m0 (ti, sess, speaker, body, date_str) VALUES (?, ?, ?, ?, ?)",
            [
                (t["turn_idx"], t["session_num"], t["speaker"], _norm_u(t["annotated_text"]), t["date_time"])
                for t in self.turns
            ],
        )

        self.l2_spine = self.render_l2_macro_spine()
        self.l2_bytes = nb(self.l2_spine)

    def close(self) -> None:
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> LocomoRuntime:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def render_l2_macro_spine(self) -> str:
        """Deterministic $0 L2 Session-Date & Speaker Macro-Spine (B1..B_N, shared KV prefix)."""
        n_sess = max(1, len(self.sessions))
        sess_doc_freq: collections.Counter = collections.Counter()
        sess_spk_tf: dict[tuple[int, str], collections.Counter] = collections.defaultdict(collections.Counter)
        spk_exclude = {self.speaker_a.split()[0].lower(), self.speaker_b.split()[0].lower()}

        for s in self.sessions:
            snum = s["session_num"]
            seen_in_sess: set[str] = set()
            for ti in s["turn_indices"]:
                t = self.turns[ti]
                toks = [
                    w for w in re.findall(r"[a-z0-9]+", t["text"].lower())
                    if len(w) >= 3 and w not in _STOP and w not in spk_exclude
                ]
                for w in toks:
                    sess_spk_tf[(snum, t["speaker"])][w] += 1
                    seen_in_sess.add(w)
            for w in seen_in_sess:
                sess_doc_freq[w] += 1

        lines: list[str] = []
        for s in self.sessions:
            snum = s["session_num"]
            tis = s["turn_indices"]
            t_span = f"T{tis[0]}..T{tis[-1]}" if tis else "T?"

            def _top_kw(spk: str, k: int = 5) -> str:
                tf = sess_spk_tf.get((snum, spk), {})
                if not tf:
                    return "-"
                scored = sorted(
                    tf.items(),
                    key=lambda kv: (-kv[1] * math.log((n_sess + 1.0) / (sess_doc_freq[kv[0]] + 0.5)), kv[0]),
                )
                return ",".join(w for w, _ in scored[:k])

            caps = [
                clip_utf8(" ".join(self.turns[ti]["blip_caption"].split()), 42)
                for ti in tis
                if self.turns[ti]["blip_caption"]
            ]
            media_str = f" | Media: {'; '.join(caps[:3])}" if caps else ""
            lines.append(
                f"[B{snum}|{s['date_time']}|{t_span}|{len(tis)}t] "
                f"{self.speaker_a}: {_top_kw(self.speaker_a)}; "
                f"{self.speaker_b}: {_top_kw(self.speaker_b)}{media_str}"
            )

        last_b = self.session_nums[-1] if self.session_nums else 0
        hdr = (
            f"=== L2 MACRO-SPINE ({len(lines)} sessions B1..B{last_b}; "
            f"speakers: {self.speaker_a} & {self.speaker_b}; 1 line/session) ==="
        )
        out = hdr + "\n" + "\n".join(lines)
        if nb(out) > L2_MAX_BYTES:
            out = clip_utf8(out, L2_MAX_BYTES)
        return out

    # ------------------------------------------------------------------ C-Native SQLite FTS5 Search
    def rank_m0(
        self,
        query: str,
        speaker: str | None = None,
        session: int | None = None,
        session_range: tuple[int, int] | None = None,
        limit: int = 48,
        exclude_speakers: bool = False,
    ) -> list[int]:
        excl = {self.speaker_a.split()[0].lower(), self.speaker_b.split()[0].lower()} if exclude_speakers else set()
        toks = _tiered_toks(query, max_terms=24, exclude=excl)
        if not toks:
            return []

        or_expr = " OR ".join(f'"{t}"' for t in toks)
        col_prefix = "" if speaker else ""
        bm25_expr = f"body : ({or_expr})" if exclude_speakers else or_expr

        filter_parts: list[str] = []
        filter_params: list = []
        if speaker:
            sp_match = self._resolve_speaker(speaker)
            if sp_match:
                filter_parts.append("speaker = ?")
                filter_params.append(sp_match)
        if session is not None:
            filter_parts.append("CAST(sess AS INT) = ?")
            filter_params.append(session)
        elif session_range is not None:
            filter_parts.append("CAST(sess AS INT) BETWEEN ? AND ?")
            filter_params.append(session_range[0])
            filter_params.append(session_range[1])

        filter_sql = (" AND " + " AND ".join(filter_parts)) if filter_parts else ""
        pool = max(48, int(limit))
        bm25_sql = (
            f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql} "
            f"ORDER BY bm25(m0, 0.0, 0.0, 0.8, 2.0, 0.8) LIMIT {pool}"
        )

        N = max(1, len(self.turns))
        idf_score: dict[int, float] = collections.defaultdict(float)
        with self.lock:
            bm25_hits = [
                int(r[0]) for r in self.db.execute(bm25_sql, tuple([bm25_expr] + filter_params)).fetchall()
            ]
            term_sql = f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql}"
            for t in toks:
                t_expr = f'body : "{t}"' if exclude_speakers else f'"{t}"'
                rows = [int(r[0]) for r in self.db.execute(term_sql, tuple([t_expr] + filter_params)).fetchall()]
                if not filter_params and not exclude_speakers:
                    self._m0_df[t] = len(rows)
                elif t not in self._m0_df:
                    self._m0_df[t] = int(
                        self.db.execute("SELECT count(*) FROM m0 WHERE m0 MATCH ?", (f'"{t}"',)).fetchone()[0]
                    )
                df = self._m0_df[t]
                if not rows:
                    continue
                w = math.log((N + 1.0) / (df + 0.5))
                for ti in rows:
                    idf_score[ti] += w

        # Deterministic month/year probe boost for temporal queries
        q_low = query.lower()
        q_months = {m for m in re.findall(r"[a-z]+", q_low) if m in MONTHS and len(m) >= 3}
        q_years = set(re.findall(r"\b20\d{2}\b", q_low))
        date_boost: dict[int, float] = {}
        if q_months or q_years:
            for ti in set(bm25_hits) | set(idf_score):
                dt_low = self.turns[ti]["date_time"].lower()
                b = 0.0
                if any(m in dt_low for m in q_months):
                    b += 0.015
                if any(y in dt_low for y in q_years):
                    b += 0.010
                if b > 0:
                    date_boost[ti] = b

        rrf: dict[int, float] = collections.defaultdict(float)
        for r, ti in enumerate(bm25_hits):
            rrf[ti] += 1.0 / (45.0 + r + 1.0)
        idf_ranked = sorted(idf_score, key=lambda ti: (-idf_score[ti], ti))[:pool]
        for r, ti in enumerate(idf_ranked):
            rrf[ti] += 1.0 / (45.0 + r + 1.0)
        for ti, b in date_boost.items():
            rrf[ti] += b

        return sorted(rrf, key=lambda ti: (-rrf[ti], -idf_score.get(ti, 0.0), ti))[: int(limit)]

    def _resolve_speaker(self, speaker: str) -> str | None:
        s = str(speaker or "").strip().lower()
        if not s:
            return None
        for cand in (self.speaker_a, self.speaker_b):
            if s == cand.lower() or s == cand.split()[0].lower():
                return cand
        return None

    def flat_context_8k(self, question: str, budget_bytes: int = FLAT_BUDGET_BYTES) -> str:
        """Arm 0: $0-write C-native SQLite FTS5 single-pass retrieval with +/-1 same-session neighbors."""
        ranked = self.rank_m0(question, limit=len(self.turns), exclude_speakers=True)
        # Fallback if content-only had 0 hits (e.g. speaker-only query)
        if not ranked:
            ranked = self.rank_m0(question, limit=len(self.turns), exclude_speakers=False)
        selected: set[int] = set()
        used_bytes = 0
        n = len(self.turns)
        for idx in ranked:
            snum = self.turns[idx]["session_num"]
            block = [b for b in (idx - 1, idx, idx + 1) if 0 <= b < n and self.turns[b]["session_num"] == snum]
            new_items = [b for b in block if b not in selected]
            if not new_items:
                continue
            add_bytes = sum(nb(self.turns[b]["render"]) + 2 for b in new_items)
            if used_bytes + add_bytes > budget_bytes:
                if idx not in selected:
                    one_b = nb(self.turns[idx]["render"]) + 2
                    if used_bytes + one_b <= budget_bytes:
                        selected.add(idx)
                        used_bytes += one_b
                if used_bytes > budget_bytes * 0.88:
                    break
                continue
            selected.update(new_items)
            used_bytes += add_bytes
        ordered = sorted(selected)
        return "\n\n".join(self.turns[i]["render"] for i in ordered)

    def question_frame(self, question: str) -> tuple[str, list[int]]:
        """Top-6 FTS5 candidate turns for Step 0 QUESTION FRAME."""
        content_hits = self.rank_m0(question, limit=FRAME_K, exclude_speakers=True)
        named = named_speakers_in_question(question, self.speaker_a, self.speaker_b)
        chosen: list[int] = list(content_hits[:4])
        if len(named) == 1:
            spk_hits = self.rank_m0(question, speaker=named[0], limit=3, exclude_speakers=True)
            for ti in spk_hits:
                if ti not in chosen and len(chosen) < FRAME_K:
                    chosen.append(ti)
        for ti in content_hits:
            if ti not in chosen and len(chosen) < FRAME_K:
                chosen.append(ti)

        blocks = []
        for ti in chosen:
            t = self.turns[ti]
            snip = center_clip(" ".join(t["annotated_text"].split()), question, FRAME_SNIP)
            blocks.append(f"[Turn {ti} | {t['dia_id']} | B{t['session_num']} ({t['date_time']})]\n{t['speaker']}: {snip}")
        hdr = f"=== QUESTION FRAME (top {FRAME_K} FTS5 M0 candidates; previews clipped — read_turns for full context) ==="
        return hdr + "\n" + ("\n\n".join(blocks) if blocks else "(no FTS5 turn matches)"), chosen

    # ------------------------------------------------------------------ Pull Tools
    def search_m0(
        self,
        query: str,
        speaker: str | None = None,
        session=None,
        session_range=None,
    ) -> tuple[str, list[int]]:
        q = str(query or "").strip()
        if not q:
            return "search_m0 error: give a non-empty query.", []
        s_one = _parse_sess_num(session)
        s_rng = _parse_sess_range(session_range)
        hits = self.rank_m0(q, speaker=speaker, session=s_one, session_range=s_rng, limit=SEARCH_M0_TOP)
        if not hits:
            hits = self.rank_m0(q, speaker=speaker, session=s_one, session_range=s_rng, limit=SEARCH_M0_TOP, exclude_speakers=True)
        if not hits:
            return "search_m0: no matching turns.", []
        out = []
        for ti in hits:
            t = self.turns[ti]
            snip = center_clip(t["annotated_text"], q, PREVIEW_BYTES)
            out.append(f"[Turn {ti} | {t['dia_id']} | B{t['session_num']} ({t['date_time']})]\n{t['speaker']}: {snip}")
        return (
            f"search_m0 top {len(hits)} (clipped previews; use read_turns([k-1, k, k+1]) for full turns):\n\n"
            + "\n\n".join(out)
        ), hits

    def scan_timeline(self, query=None, session=None, session_range=None) -> str:
        """Session-stratified scan across B1..B_N (<= 32,000 B)."""
        s_one = _parse_sess_num(session)
        s_rng = _parse_sess_range(session_range)
        turns_by_s: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        for t in self.turns:
            sn = t["session_num"]
            if s_one is not None and sn != s_one:
                continue
            if s_one is None and s_rng is not None and not (s_rng[0] <= sn <= s_rng[1]):
                continue
            turns_by_s.setdefault(sn, []).append(t)

        active = list(turns_by_s.keys())
        if not active:
            return f"scan_timeline: no turns in session={session!r} session_range={session_range!r}."

        nbat = len(active)
        q = str(query or "").strip()
        q_t = max(1, 90 // nbat)
        rank_t: dict[int, int] = {}
        if q:
            for pos, ti in enumerate(self.rank_m0(q, session=s_one, session_range=s_rng, limit=len(self.turns))):
                rank_t[ti] = pos

        picks: collections.OrderedDict[int, list[dict]] = collections.OrderedDict()
        for sn in active:
            ts = turns_by_s[sn]
            if q:
                sel = sorted([t for t in ts if t["turn_idx"] in rank_t], key=lambda t: rank_t[t["turn_idx"]])[:q_t]
                if not sel and ts:
                    sel = [ts[0]]
                picks[sn] = sorted(sel, key=lambda t: t["turn_idx"])
            else:
                if len(ts) <= q_t:
                    picks[sn] = list(ts)
                elif q_t == 1:
                    picks[sn] = [ts[0]]
                else:
                    idxs = sorted({round(k * (len(ts) - 1) / (q_t - 1)) for k in range(q_t)})
                    picks[sn] = [ts[k] for k in idxs]

        n_t = sum(len(v) for v in picks.values())
        hdr = f"scan_timeline: {n_t} turns across {nbat} sessions (query={q!r}); read_turns gives full turns."
        for snip in (180, 140, 100, 70):
            lines = [hdr]
            for sn in active:
                lines.append(f"=== Session B{sn} ({self.session_dt.get(sn, '?')}) ===")
                for t in picks[sn]:
                    body = " ".join(t["annotated_text"].split())
                    s = center_clip(body, q, snip) if q else clip_utf8(body, snip)
                    lines.append(f"[T{t['turn_idx']}|{t['dia_id']}] {t['speaker']}: {s}")
            txt = "\n".join(lines)
            if nb(txt) <= SCAN_BUDGET:
                return txt

        out: list[str] = []
        used = 0
        for ln in lines:
            if used + nb(ln) + 1 > SCAN_BUDGET - 40:
                out.append("[scan_timeline capped at 32,000 B]")
                break
            out.append(ln)
            used += nb(ln) + 1
        return "\n".join(out)

    def _units(self, ti: int) -> list:
        full = self.turns[ti]["render"]
        if nb(full) <= CHUNK_OVER:
            return [ti]
        ch = self._chunks.setdefault(ti, chunk_utf8(full, CHUNK_SIZE))
        return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]

    def _render_unit(self, u) -> str:
        if isinstance(u, int):
            return self.turns[u]["render"]
        ti, kk = u.split("#")
        k, n = map(int, kk.split("/"))
        return (
            f"[Turn {ti} chunk {k}/{n} (turn is {nb(self.turns[int(ti)]['render']):,} B)]\n"
            f"{self._chunks[int(ti)][k - 1]}"
        )

    @staticmethod
    def _whole_turns(shown: list) -> list[int]:
        out: list[int] = []
        for u in shown:
            if isinstance(u, int):
                out.append(u)
            else:
                ti, kk = u.split("#")
                k, n = kk.split("/")
                if k == n:
                    out.append(int(ti))
        return out

    def read_turns(self, idxs, cursor, st: dict) -> tuple[str, list[int]]:
        """Turn-atomic verbatim M0 reader with ReadReceipt."""
        if cursor and cursor in st.get("cursors", {}) and st["cursors"][cursor][0] == "t":
            want_u = st["cursors"].pop(cursor)[1]
            bad = []
        else:
            want, bad = [], []
            for x in idxs if isinstance(idxs, list) else []:
                try:
                    ti = int(x)
                except (TypeError, ValueError):
                    bad.append(x)
                    continue
                if 0 <= ti < len(self.turns):
                    if ti not in want:
                        want.append(ti)
                else:
                    bad.append(x)
            want_u = [u for ti in sorted(want)[:40] for u in self._units(ti)]
        if not want_u:
            return f"read_turns error: give turn_indices in 0..{len(self.turns) - 1} (or a valid cursor).", []

        blocks, shown, used = [], [], 0
        for it in want_u:
            b = self._render_unit(it)
            if blocks and used + nb(b) + 2 > PAGE_TURNS:
                break
            blocks.append(b)
            shown.append(it)
            used += nb(b) + 2
        rest = want_u[len(shown):]
        cur = None
        if rest:
            st["n_cursor"] = st.get("n_cursor", 0) + 1
            cur = f"t{st['n_cursor']}"
            st.setdefault("cursors", {})[cur] = ("t", rest)
        whole = self._whole_turns(shown)
        receipt = (
            f"[ReadReceipt delivered={json.dumps(shown)} whole={len(whole)}/{len(shown)} "
            f"bytes={used} pending={len(rest)} cursor={json.dumps(cur)}]"
        )
        txt = "\n\n".join(blocks + [receipt])
        if bad:
            txt += f"\n[invalid turn_indices ignored: {bad}]"
        return txt, whole

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        act = obj.get("action")
        if act == "read_turns":
            return self.read_turns(obj.get("turn_indices"), obj.get("cursor"), st)
        if act == "search_m0":
            txt, _ = self.search_m0(
                obj.get("query"), obj.get("speaker"), obj.get("session"), obj.get("session_range")
            )
            return txt, []
        if act == "scan_timeline":
            return self.scan_timeline(obj.get("query"), obj.get("session"), obj.get("session_range")), []
        if act == "date_diff":
            return date_diff(obj.get("d1"), obj.get("d2")), []
        return f"Unknown action {act!r}; use one of {sorted(ACTIONS)}.", []


# --------------------------------------------------------------------------- Silence-by-Default Watchdog
def build_watchdog_pinned_turns(rt: LocomoRuntime, question: str, max_turns: int = 8, max_bytes: int = 3200) -> list[int]:
    """Deterministically pin top M0 turns (across content + named speaker + neighbors) at $0."""
    content_hits = rt.rank_m0(question, limit=6, exclude_speakers=True)
    named = named_speakers_in_question(question, rt.speaker_a, rt.speaker_b)
    pinned: list[int] = []

    def _add(ti: int) -> None:
        if 0 <= ti < len(rt.turns) and ti not in pinned:
            pinned.append(ti)

    for ti in content_hits[:4]:
        _add(ti)
    # Include immediate +/-1 neighbor of top content hit to capture Q/A speaker attribution
    if content_hits:
        top0 = content_hits[0]
        s0 = rt.turns[top0]["session_num"]
        for nb_ti in (top0 - 1, top0 + 1):
            if 0 <= nb_ti < len(rt.turns) and rt.turns[nb_ti]["session_num"] == s0:
                _add(nb_ti)
    if len(named) == 1:
        for ti in rt.rank_m0(question, speaker=named[0], limit=4, exclude_speakers=True):
            _add(ti)
    for ti in content_hits[4:]:
        _add(ti)

    # Cap by count and byte budget while preserving priority order
    kept: list[int] = []
    used = 0
    for ti in pinned[:max_turns]:
        b = nb(rt.turns[ti]["render"]) + 2
        if kept and used + b > max_bytes:
            continue
        kept.append(ti)
        used += b
    return sorted(kept)


def verify_and_format_watchdog_card(
    rt: LocomoRuntime,
    question: str,
    pinned_turns: list[int],
    raw_content: str,
) -> tuple[str | None, dict]:
    """Verify Watchdog JSON output strictly against pinned M0 turns; return <= 400 B card or None (silent)."""
    meta: dict = {"fired": False, "rejected_reason": None}
    try:
        obj = parse_json_loose(raw_content)
    except Exception:
        meta["rejected_reason"] = "json_parse_error"
        return None, meta
    if not isinstance(obj, dict) or not obj.get("alert"):
        return None, meta

    kind = str(obj.get("kind") or "").strip()
    if kind not in ("speaker_swap", "premise_contradiction"):
        meta["rejected_reason"] = f"invalid_kind:{kind}"
        return None, meta

    try:
        turn_k = int(obj.get("turn"))
    except (TypeError, ValueError):
        meta["rejected_reason"] = "invalid_turn_type"
        return None, meta
    if turn_k not in pinned_turns:
        meta["rejected_reason"] = f"turn_not_pinned:{turn_k}"
        return None, meta

    t = rt.turns[turn_k]
    quote = str(obj.get("quote") or "").strip()
    if len(quote) < 6:
        meta["rejected_reason"] = "quote_too_short"
        return None, meta

    # 100% verbatim-quote verification against pinned M0 turn text
    if quote not in t["text"]:
        meta["rejected_reason"] = "quote_not_verbatim"
        return None, meta

    named = named_speakers_in_question(question, rt.speaker_a, rt.speaker_b)
    if kind == "speaker_swap" and len(named) == 1 and t["speaker"] == named[0]:
        meta["rejected_reason"] = "speaker_swap_cites_queried_speaker"
        return None, meta

    contrast = " ".join(str(obj.get("contrast") or "").split())
    if not contrast:
        if len(named) == 1 and t["speaker"] != named[0]:
            contrast = f"Fact belongs to {t['speaker']}, NOT {named[0]}"
        else:
            contrast = "Premise contradicted by pinned turn"

    date_short = t["iso_date"] or t["date_time"]
    prefix = f"SPEAKER_PREMISE_ALERT | ANCHOR: [Turn {turn_k}] ({date_short}, {t['speaker']}) | QUOTE: \""
    mid = "\" | CONTRAST: "

    # Fit strictly within WATCHDOG_CARD_MAX_BYTES (400 B) while keeping quote an exact verbatim substring!
    overhead = nb(prefix) + nb(mid)
    if overhead >= WATCHDOG_CARD_MAX_BYTES:
        meta["rejected_reason"] = "overhead_exceeds_budget"
        return None, meta

    # Allocate up to 140 B for contrast, remainder for verbatim quote (or shrink contrast if quote is short)
    q_max = max(32, WATCHDOG_CARD_MAX_BYTES - overhead - min(nb(contrast), 140))
    quote_fit = clip_utf8_exact(quote, q_max)
    if len(quote_fit) < 6 or quote_fit not in t["text"]:
        meta["rejected_reason"] = "quote_clip_failed"
        return None, meta
    c_max = WATCHDOG_CARD_MAX_BYTES - overhead - nb(quote_fit)
    contrast_fit = clip_utf8_exact(contrast, c_max)

    card = f"{prefix}{quote_fit}{mid}{contrast_fit}"
    assert nb(card) <= WATCHDOG_CARD_MAX_BYTES, f"Card exceeded {WATCHDOG_CARD_MAX_BYTES} B: {nb(card)}"
    assert quote_fit in t["text"], "Quote must remain exact verbatim substring"

    meta = {
        "fired": True,
        "kind": kind,
        "turn": turn_k,
        "speaker": t["speaker"],
        "quote": quote_fit,
        "contrast": contrast_fit,
        "card_bytes": nb(card),
        "rejected_reason": None,
    }
    return card, meta


def run_watchdog(
    rt: LocomoRuntime,
    question: str,
    model_call: Callable[[list[dict]], dict],
) -> tuple[str | None, dict]:
    """Run the off-loop Silence-by-Default Speaker/Premise Watchdog strictly over pinned M0 turns."""
    pinned = build_watchdog_pinned_turns(rt, question)
    if not pinned:
        return None, {"fired": False, "pinned_turns": [], "rejected_reason": "no_pinned_turns"}

    turns_block = "\n\n".join(
        f"[Turn {ti}] ({rt.turns[ti]['iso_date'] or rt.turns[ti]['date_time']}, {rt.turns[ti]['speaker']}): {rt.turns[ti]['text']}"
        for ti in pinned
    )
    user_msg = (
        f"Speakers: {rt.speaker_a} and {rt.speaker_b}\n"
        f"Question: {question}\n\n"
        f"Pinned M0 Turns:\n{turns_block}"
    )
    msgs = [
        {"role": "system", "content": WATCHDOG_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    rec = model_call(msgs)
    card, meta = verify_and_format_watchdog_card(rt, question, pinned, rec.get("content") or "")
    usage = rec.get("usage") or {}
    meta["pinned_turns"] = pinned
    meta["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
    meta["cached_tokens"] = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    meta["completion_tokens"] = int(usage.get("completion_tokens") or 0)
    return card, meta


# --------------------------------------------------------------------------- Prompt Assembly & Pull Agent Loop
def step0_messages(rt: LocomoRuntime, question: str, watchdog_card: str | None = None) -> list[dict]:
    """Build Step-0 messages; prefix (SYSTEM + L2_MACRO_SPINE) is 100% shared across probes of same conv."""
    qframe, _ = rt.question_frame(question)
    parts = [rt.l2_spine, qframe]
    if watchdog_card:
        parts.append(f"=== WATCHDOG VERIFICATION CARD ===\n{watchdog_card}")
    parts.append(f"=== QUESTION ===\n{question}")
    return [
        {"role": "system", "content": SYSTEM_SMASH_PULL},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def step0_shared_prefix_bytes(rt: LocomoRuntime) -> int:
    return nb(SYSTEM_SMASH_PULL) + nb(rt.l2_spine) + 2


def answer_smash_pull(
    rt: LocomoRuntime,
    question: str,
    model_call: Callable[[int, list[dict]], dict],
    watchdog_card: str | None = None,
) -> tuple[str, dict]:
    """Execute Scale-Branchless SMASH Pull loop with No-Step-0-Final enforcement."""
    st: dict = {"question": question}
    msgs = step0_messages(rt, question, watchdog_card=watchdog_card)
    step0_bytes = nb(msgs[1]["content"])
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MAX_TOOL_ROUNDS + 1):
        rec = model_call(step, msgs)
        recs.append(rec)
        obj = parse_action_loose(rec.get("content") or "")

        # No-Step-0-Final enforcement
        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        'Step-0 final is disallowed: verify evidence with at least one tool '
                        '(read_turns, search_m0, or scan_timeline) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MAX_TOOL_ROUNDS:
            force_msg = (
                'Tool budget reached. Return ONLY one JSON object: '
                '{"action": "final", "mode": "direct"|"abstain", "supporting_turns": [...], "response": "..."}.'
            )
            rec_f = model_call(step + 1, msgs + [{"role": "user", "content": force_msg}])
            recs.append(rec_f)
            forced = True
            try:
                parsed = parse_json_loose(rec_f.get("content") or "")
                final = parsed if isinstance(parsed, dict) else {}
            except Exception:
                final = {"response": (rec_f.get("content") or "").strip()}
            break

        obs, shown = rt.tool(obj, st)
        delivered.extend(shown)
        trace.append({
            "step": step,
            "action": obj.get("action"),
            "args": {k: v for k, v in obj.items() if k != "action"},
            "obs_bytes": nb(obs),
            "turns": shown,
        })
        left = MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [{
            "role": "user",
            "content": (
                f"### Tool result ({step + 1}/{MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                + (
                    'Continue: emit ONE JSON object (a tool call or "final").'
                    if left
                    else 'No tool steps left: emit the "final" JSON object now.'
                )
            ),
        }]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct").strip().lower()
    if mode not in ("direct", "abstain"):
        mode = "direct"
    resp = str(final.get("response") or "").strip()
    if mode == "abstain" and not resp:
        resp = "No information available."
    usages = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "step0_bytes": step0_bytes,
        "shared_prefix_bytes": step0_shared_prefix_bytes(rt),
        "prompt_tokens": sum(int(u.get("prompt_tokens") or 0) for u in usages),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usages),
        "completion_tokens": sum(int(u.get("completion_tokens") or 0) for u in usages),
    }
    return resp, tele


# --------------------------------------------------------------------------- Grading & Statistics
def strict_parse_judge_label(raw: str) -> str | None:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    try:
        v = str(json.loads(cleaned).get("label", "")).strip().upper()
        if v in ("CORRECT", "WRONG"):
            return v
        return None
    except Exception:
        pass
    m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', cleaned, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def is_cat5_abstention(ans: str) -> bool:
    """Exact upstream LoCoMo evaluation.py category==5 abstention criterion."""
    low = (ans or "").lower()
    return "no information available" in low or "not mentioned" in low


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


def paired_mcnemar(scores_a: dict[str, int], scores_b: dict[str, int]) -> dict:
    keys = sorted(set(scores_a) & set(scores_b))
    b = sum(1 for k in keys if scores_a[k] == 1 and scores_b[k] == 0)
    c = sum(1 for k in keys if scores_a[k] == 0 and scores_b[k] == 1)
    n = len(keys)
    acc_a = sum(scores_a[k] for k in keys) / n if n else 0.0
    acc_b = sum(scores_b[k] for k in keys) / n if n else 0.0
    return {
        "n_shared": n,
        "first_only": b,
        "second_only": c,
        "diff_pp": round(100.0 * (acc_a - acc_b), 2),
        "exact_p": mcnemar_exact_p(b, c),
        "first_acc": round(acc_a, 4),
        "second_acc": round(acc_b, 4),
    }


def cluster_paired_bootstrap_ci(
    rows_a: dict[str, tuple[str, int]],
    rows_b: dict[str, tuple[str, int]] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[float]:
    """Conversation-clustered bootstrap 95% CI for accuracy (or paired accuracy diff if rows_b given)."""
    keys = sorted(set(rows_a) & set(rows_b)) if rows_b is not None else sorted(rows_a)
    if not keys:
        return [0.0, 0.0]
    by_conv: dict[str, list[str]] = collections.defaultdict(list)
    for k in keys:
        by_conv[rows_a[k][0]].append(k)
    clusters = sorted(by_conv.keys())
    m = len(clusters)
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(m)] for _ in range(m)]
        num_a = 0
        num_b = 0
        den = 0
        for cid in picked:
            for k in by_conv[cid]:
                num_a += rows_a[k][1]
                if rows_b is not None:
                    num_b += rows_b[k][1]
                den += 1
        vals.append((num_a - num_b) / den if rows_b is not None else num_a / den)
    vals.sort()
    lo = vals[int(0.025 * (n_boot - 1))]
    hi = vals[int(0.975 * (n_boot - 1))]
    return [round(lo, 4), round(hi, 4)]
