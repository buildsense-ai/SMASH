#!/usr/bin/env python3
"""LongMemEval-M (~476.5 sessions, ~1.21M tokens) Iterative Dense+BM25 Hybrid Agentic RAG Baseline (`iter_dense_m0`).

Implements P0-2a: a 100% fair, same-backbone Iterative Dense+BM25 Hybrid Agentic RAG (no D-Graph)
baseline on `LongMemEval-M` `holdout_120`:
  - Reuses pre-computed `openai/text-embedding-3-small` haystack turn unit vectors from
    `runs/longmemeval-m/cache_dense_m0/` (read-only, $0.00 haystack re-embedding spend;
    amortized `$1.20 / 120 = $0.0100/item` and `30,300 ms/item` index build cost accounted in Pareto telemetry).
  - Caches new in-loop reformulated query embeddings (`openai/text-embedding-3-small`, `$0.02 / 1M` tokens)
    in `runs/longmemeval-m/cache_iter_dense/qvecs/` and accounts for all live calls in
    `runs/longmemeval-m/ledger_iter_dense.jsonl` (pre-dispatch hard spend cap `$2.20` under `fcntl.flock`).
  - Step-0 prompt (zero D-Graph):
      * Flat chronological session range directory (`S1..S_N` with session dates/timestamps & turn counts only;
        zero D-graph semantic titles, entity headers, or consolidated latest-state pins).
      * Initial `QUESTION_FRAME`: top-10 session-diversified turn units from Dense (`text-embedding-3-small` cosine)
        + Porter-BM25 + `date_window_probe` RRF (`k_rrf=40`, weights `1.0` dense + `0.85` BM25 + `0.008` date probe)
        with session ID, turn index, date, and clipped turn preview (`<= 4,500 B`).
  - Matched multi-step ReAct loop (`MAX_TOOL_ROUNDS = 4`, up to 5 LLM calls per question, `No-Step-0-Final`):
      * `search_hybrid(query, queries=None, session_start=None, session_end=None)` -> top-12 session-diversified hits
      * `read_session(session_id, start_turn=0, max_bytes=16000)` -> turn-atomic `ReadReceipt` raw M0 paging (`<= 16,000 B`)
      * `final(answer)` -> requires `step >= 1` and verbatim `read_session` inspection (graceful fallback at max round)
  - Readers:
      1. Primary: `catsco/deepseek-flash` (`temperature=0, reasoning_effort="low", max_tokens=1024`)
      2. Cross-family: `zai/glm-5.3-flash` (`reasoning_effort="low", max_tokens=1536, thinking=enabled`)
  - Judge: Official `lme_m_core.get_anscheck_prompt` via pinned `openai/gpt-4o-2024-08-06` (`temperature=0, max_tokens=10`).

Strict write boundaries:
  1. `experiments/longmemeval-m/run_iter_dense_agentic.py`
  2. `runs/longmemeval-m/ledger_iter_dense.jsonl` and `runs/longmemeval-m/cache_iter_dense/`
  3. `experiments/longmemeval-m/reports/lme_m_iter_dense_summary.json`
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import bisect
import collections
import concurrent.futures
import datetime as dt
import fcntl
import gc
import hashlib
import importlib
import json
import math
import random
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import tiktoken

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
sys.path.insert(0, str(ROOT / "runs" / "e2-longmemeval"))
sys.path.insert(0, str(ROOT / "runs" / "official-parity"))

C = importlib.import_module("experiments.longmemeval-m.lme_m_core")

# --------------------------------------------------------------------------- Porter Stemmer + E2 Tokenize (Exact run_e2 Parity)
try:
    import run_e2 as _e2_mod  # type: ignore[import-not-found]

    E2_MONTHS: dict[str, str] = dict(_e2_mod.MONTHS)
    E2_STOPWORDS: set[str] = set(_e2_mod.STOPWORDS)
    e2_tokenize: Callable[[str], list[str]] = _e2_mod.tokenize
    HAS_RUN_E2 = True
except ModuleNotFoundError:
    HAS_RUN_E2 = False
    E2_STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
        "can", "could", "may", "might", "must", "to", "of", "in", "for", "on", "with",
        "at", "by", "from", "as", "into", "through", "during", "before", "after",
        "above", "below", "between", "out", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
        "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "just",
        "don", "now", "what", "which", "who", "whom", "this", "that", "these", "those",
        "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
        "it", "its", "they", "them", "their", "and", "but", "if", "or", "because",
        "about", "up", "down", "get", "got", "go", "went", "say", "said", "tell", "told",
    }
    E2_MONTHS = {
        "january": "january", "jan": "january",
        "february": "february", "feb": "february",
        "march": "march", "mar": "march",
        "april": "april", "apr": "april",
        "may": "may",
        "june": "june", "jun": "june",
        "july": "july", "jul": "july",
        "august": "august", "aug": "august",
        "september": "september", "sep": "september", "sept": "september",
        "october": "october", "oct": "october",
        "november": "november", "nov": "november",
        "december": "december", "dec": "december",
    }

    class _FallbackPorterStemmer:
        """Pure-Python Martin Porter (1980) NLTK-compatible stemmer fallback when nltk is absent."""

        _vowels = frozenset("aeiou")

        def _is_cons(self, w: str, i: int) -> bool:
            ch = w[i]
            if ch in self._vowels:
                return False
            if ch == "y":
                return True if i == 0 else (not self._is_cons(w, i - 1))
            return True

        def _m(self, stem: str) -> int:
            n = len(stem)
            i = 0
            while i < n and self._is_cons(stem, i):
                i += 1
            m = 0
            while i < n:
                while i < n and not self._is_cons(stem, i):
                    i += 1
                if i >= n:
                    break
                m += 1
                while i < n and self._is_cons(stem, i):
                    i += 1
            return m

        def _has_vowel(self, stem: str) -> bool:
            return any(not self._is_cons(stem, i) for i in range(len(stem)))

        def _double_c(self, stem: str) -> bool:
            return len(stem) >= 2 and stem[-1] == stem[-2] and self._is_cons(stem, len(stem) - 1)

        def _cvc(self, stem: str) -> bool:
            return (
                len(stem) >= 3
                and self._is_cons(stem, len(stem) - 3)
                and not self._is_cons(stem, len(stem) - 2)
                and self._is_cons(stem, len(stem) - 1)
                and stem[-1] not in "wxy"
            )

        def stem(self, word: str) -> str:
            w = word.lower()
            if len(w) <= 2:
                return w
            if w.endswith("sses"):
                w = w[:-2]
            elif w.endswith("ies"):
                w = w[:-2]
            elif not w.endswith("ss") and w.endswith("s"):
                w = w[:-1]

            step1b_flag = False
            if w.endswith("eed"):
                if self._m(w[:-3]) > 0:
                    w = w[:-1]
            elif w.endswith("ed") and self._has_vowel(w[:-2]):
                w = w[:-2]
                step1b_flag = True
            elif w.endswith("ing") and self._has_vowel(w[:-3]):
                w = w[:-3]
                step1b_flag = True

            if step1b_flag:
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif self._double_c(w) and w[-1] not in "lsz":
                    w = w[:-1]
                elif self._m(w) == 1 and self._cvc(w):
                    w += "e"

            if w.endswith("y") and self._has_vowel(w[:-1]):
                w = w[:-1] + "i"

            for suf, rep in (
                ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
                ("izer", "ize"), ("bli", "ble"), ("alli", "al"), ("entli", "ent"),
                ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
                ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
                ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
                ("logi", "log"),
            ):
                if w.endswith(suf):
                    st = w[: -len(suf)]
                    if self._m(st) > 0:
                        w = st + rep
                    break

            for suf, rep in (
                ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
                ("ical", "ic"), ("ful", ""), ("ness", ""),
            ):
                if w.endswith(suf):
                    st = w[: -len(suf)]
                    if self._m(st) > 0:
                        w = st + rep
                    break

            for suf in (
                "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
                "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
            ):
                if w.endswith(suf):
                    st = w[: -len(suf)]
                    if suf == "ion":
                        if st.endswith(("s", "t")) and self._m(st) > 1:
                            w = st
                    elif self._m(st) > 1:
                        w = st
                    break

            if w.endswith("e"):
                st = w[:-1]
                if self._m(st) > 1 or (self._m(st) == 1 and not self._cvc(st)):
                    w = st
            if self._m(w) > 1 and self._double_c(w) and w.endswith("l"):
                w = w[:-1]
            return w

    _FALLBACK_STEMMER = _FallbackPorterStemmer()

    def e2_tokenize(text: str) -> list[str]:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        out = []
        for t in toks:
            if t in E2_STOPWORDS and not t.isdigit():
                continue
            out.append(_FALLBACK_STEMMER.stem(t) if len(t) > 2 and t.isalpha() else t)
        return out


# --------------------------------------------------------------------------- Paths & Constants
RUN_DIR = ROOT / "runs" / "longmemeval-m"
CACHE_DENSE_M0 = RUN_DIR / "cache_dense_m0"  # STRICTLY READ-ONLY
CACHE_DIR = RUN_DIR / "cache_iter_dense"
QVEC_CACHE_DIR = CACHE_DIR / "qvecs"
LEDGER_PATH = RUN_DIR / "ledger_iter_dense.jsonl"
LOCK_PATH = CACHE_DIR / "ledger_iter_dense.lock"
SUMMARY_PATH = HERE / "reports" / "lme_m_iter_dense_summary.json"

LME_S_EMB_DIR = ROOT / "runs" / "official-parity" / "lme_emb_3small"
LME_S_QVEC_PATH = ROOT / "runs" / "official-parity" / "lme_emb_questions" / "qvecs.npz"
LME_S_E2_DS_GRADES = ROOT / "runs" / "official-parity" / "grades_lme500_e2_ds.jsonl"

BASE_URL = "http://127.0.0.1:3425/v1"
CHAT_URL = f"{BASE_URL}/chat/completions"
EMBED_URL = f"{BASE_URL}/embeddings"
MAGPIE_AUTH = "Bearer magpie"

EMBED_MODEL = "openai/text-embedding-3-small"
EMBED_SUFFIX = "text-embedding-3-small"
EMBED_DIM = 1536

DS_MODEL = C.DS          # catsco/deepseek-flash
GLM_MODEL = C.GLM        # zai/glm-5.3-flash
JUDGE_MODEL = C.JUDGE    # openai/gpt-4o-2024-08-06
JUDGE_SUFFIX = C.JUDGE_SUFFIX

HARD_CAP_USD = 2.20

MAX_TOOL_ROUNDS = 4          # up to 5 model calls per question
QUESTION_FRAME_TOP_K = 10
QUESTION_FRAME_MAX_BYTES = 4_500
SEARCH_HYBRID_TOP_K = 12
SEARCH_PREVIEW_BYTES = 260
READ_SESSION_MAX_BYTES = 16_000
MAX_SUBQUERIES_PER_CALL = 6

K_RRF = 40.0
W_DENSE = 1.0
W_BM25 = 0.85
W_DATE_PROBE = 0.008

# Amortized haystack embedding index build cost from `lme_m_dense_hybrid_summary.json`
INDEX_EMBED_TOTAL_USD_120 = 1.198794
INDEX_EMBED_USD_PER_ITEM = 0.0100       # $1.20 / 120
INDEX_WALL_MS_PER_ITEM = 30_300.0       # 30.3 s/item (3636.34s / 120)

MAX_CHARS = int(7000 * 3.2)  # 22,400 chars
MAX_EMBED_TOKENS = 7_750

PRICE = {
    EMBED_MODEL: {"input": 0.02, "cache_read": 0.02, "output": 0.0},
    DS_MODEL: {"input": 0.15, "cache_read": 0.003, "output": 0.60},
    GLM_MODEL: {"input": 0.15, "cache_read": 0.03, "output": 0.50},
    JUDGE_MODEL: {"input": 2.50, "cache_read": 1.25, "output": 10.00},
}

ENC = tiktoken.get_encoding("cl100k_base")

TOOLS = frozenset({"search_hybrid", "read_session"})
ACTIONS = TOOLS | {"final"}

SYSTEM_ITER_DENSE = """You answer a user's question about their long multi-session chat history with an assistant.
At Step 0 you receive:
1. A FLAT CHRONOLOGICAL SESSION DIRECTORY listing all sessions S1..S_N with their exact dates/timestamps and turn counts (no topic titles or summaries).
2. An initial QUESTION_FRAME showing the top-10 session-diversified turn hits ranked by Dense (`text-embedding-3-small`) + BM25 + date-window RRF (with clipped previews).

The clipped previews are NOT the complete evidence. You have up to 4 tool rounds (at most 5 model steps total) to search and inspect verbatim turns in raw M0 sessions before answering.
You MUST call `read_session` at least once to verify verbatim turns before calling `final` (`final` is disallowed at Step 0).

Reply with ONLY ONE JSON object per step using one of these actions:
1. Hybrid Search across all sessions (or an optional chronological session range `[session_start, session_end]`):
   {"action": "search_hybrid", "query": "<focused search query>", "queries": null | ["<alt query 1>", "<alt query 2>"], "session_start": null | <int>, "session_end": null | <int>}
   -> embeds each query with `text-embedding-3-small`, fuses Dense cosine + Porter-BM25 + date-window RRF, and returns top-12 session-diversified hits (`session_id`, `date`, `turn_range`, rank, 260 B preview).
2. Verbatim Session Paging (turn-atomic ReadReceipt up to 16,000 bytes):
   {"action": "read_session", "session_id": <int>, "start_turn": 0, "max_bytes": 16000}
   -> returns verbatim raw M0 turns (`[Turn k] User/Assistant: ...`) from session `session_id` (`1..N`) starting at `start_turn`, plus `[ReadReceipt ... pending=... next_start_turn=...]`. If `pending > 0`, call `read_session` with `start_turn=next_start_turn` (or near `best_turn`) to read further turns.
3. Final Answer (after inspecting verbatim evidence via `read_session`):
   {"action": "final", "answer": "<concise, direct, complete answer>"}

Guidelines:
- Always inspect full verbatim turns with `read_session` before answering; check BOTH User and Assistant messages (especially when asked about assistant recommendations/guides/lists or user preferences).
- Knowledge updates ("current", "latest", "now", or facts that changed over time): search across the timeline (including later sessions after an early match) and clearly state the most recent updated value.
- Multi-session counts, totals, lists, or comparisons: use `search_hybrid` (with `queries` covering synonyms/facets if needed) to find every relevant session, verify each distinct candidate session via `read_session`, and sum/list carefully without double-counting.
- Temporal reasoning ("how many days/weeks/months", "how long ago", event ordering): anchor relative time expressions ("last week", "yesterday", "two weeks ago") to each session's exact date/timestamp and `Current date`, note the exact calendar dates, and compute intervals carefully.
- Personalized preferences: read the session(s) containing the user's stated preferences/background/constraints and tailor your answer directly to them.
- Abstention / false-premise traps: if the specific entity, event, person, or attribute asked about was NEVER established in the chats (even if a similar/adjacent item was mentioned, e.g., cat vs hamster, Korean vs Italian restaurant), do NOT guess or substitute—clearly state that the conversations do not contain that information."""


# --------------------------------------------------------------------------- Integrity Verification
def verify_frozen_files_untouched() -> dict:
    freeze = json.loads((HERE / "freeze.json").read_text(encoding="utf-8"))
    assert C.go_main_ok(), f"catslog-graph/main.go hash mismatch: {C.go_main_sha()}"
    expected_protected = {
        HERE / "lme_m_core.py": {"158bcea37dfce6c60889ba13e1b93903839f54bbe1b74156abf1c85ecf73a0d7"},
        HERE / "lme_m_eval.py": {
            "de554505f993a2b9d660e4363bbf18f1893c2bfc5a6a05904f57adcf7fa2ceae",
            "a4b38e4ae9a86809703e517ba24005719f104174a0bde5112d3d6f931af18eae",  # post-audit ReadReceipt paging fix
        },
        HERE / "run_dense_hybrid_m0.py": {
            "05da9709724fa25c8178361609b16272c50a602ecd358bb5c9f64ccde1ca1373",
            "5063755382d1193037f95f381e9c6fdb99852109c6d7bb53ca6fca551f426480",  # post-audit ReadReceipt paging + clean-clone CI allowlist
        },
        HERE / "freeze.json": {"21b32534156e8293a8b65d3d22c1df4cb42988d9d877663cfbad566ab21a9a85"},
        HERE / "test_lme_m.py": {
            "b3d23393c1ffe9784d6622f570f533ae9604fd3d0265814664cdff1951b0705a",
            "573fc771b0d1d19fa05a280799186d3cec6ae9b01de3de489426ce9c467b50a9",  # clean-clone CI skip guard
        },
        HERE / "reports" / "lme_m_unified_summary.json": {"9cbb8b223b4c8078c811dd08dc071dbe3301a87d97c709942c2eb9d63922bebb"},
        HERE / "reports" / "lme_m_dense_hybrid_summary.json": {"2b3d0c5e9fdd7f2d654975d5f690125f4aefffcdef7a2c120769f3fec1ffa71a"},
        HERE / "reports" / "per_item_grades.json": {"7eec8b3a8dc01f17f9b83256981ead9d83113c48e3dd5f726c7d9095ababa790"},
    }
    for p, allowed_shas in expected_protected.items():
        actual_sha = C.sha256_file(p)
        assert actual_sha in allowed_shas, f"Protected file {p.name} modified! {actual_sha} not in {allowed_shas}"
    for fname, expected_sha in freeze["data_hashes"].items():
        actual_sha = C.sha256_file(RUN_DIR / fname)
        assert actual_sha == expected_sha, f"Frozen data {fname} modified! {actual_sha} != {expected_sha}"
    return freeze


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def truncate_for_embed(text: str) -> str:
    out = str(text or "")
    if len(out) > MAX_CHARS:
        half = MAX_CHARS // 2 - 40
        out = out[:half] + "\n... [middle truncated for embedding] ...\n" + out[-half:]
    toks = ENC.encode_ordinary(out)
    if len(toks) > MAX_EMBED_TOKENS:
        mid = ENC.encode_ordinary("\n... [middle truncated for embedding] ...\n")
        keep = (MAX_EMBED_TOKENS - len(mid)) // 2
        out = ENC.decode(toks[:keep] + mid + toks[-keep:])
    return out if out.strip() else "(empty)"


def strip_date_line(et: str) -> str:
    nl = et.find("\n")
    if nl >= 0 and et.startswith("Date: "):
        return et[nl + 1 :]
    return et


def unit_body_key_and_text(u: dict) -> tuple[str, str]:
    et = truncate_for_embed(u["embed_text"])
    return sha256_str(strip_date_line(et)), et


# --------------------------------------------------------------------------- Memory-Safe JSONL Offset Indexer
def scan_lme_m_offsets(jsonl_path: Path = C.SUBSET_JSONL) -> dict[str, dict]:
    """Index byte offsets + lightweight metadata for all 135 items in <250 KB RAM (zero haystack retention)."""
    index: dict[str, dict] = {}
    with jsonl_path.open("rb") as fh:
        while True:
            off = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            obj = json.loads(raw.decode("utf-8"))
            qid = str(obj["question_id"])
            index[qid] = {
                "question_id": qid,
                "question_type": str(obj["question_type"]),
                "question": str(obj["question"]),
                "question_date": str(obj["question_date"]),
                "answer": str(obj["answer"]),
                "answer_session_ids": list(obj.get("answer_session_ids") or []),
                "n_sessions": len(obj.get("haystack_sessions") or []),
                "offset": off,
                "length": len(raw),
            }
            del obj
    gc.collect()
    return index


def load_single_lme_m_item(meta: dict, jsonl_path: Path = C.SUBSET_JSONL) -> dict:
    """Seek and decode a single LongMemEval-M item on demand."""
    with jsonl_path.open("rb") as fh:
        fh.seek(int(meta["offset"]))
        raw = fh.read(int(meta["length"]))
    return json.loads(raw.decode("utf-8"))


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger ($2.20 Cap)
class IterDenseLedger:
    """Flock-safe pre-dispatch reservation & settlement ledger (`runs/longmemeval-m/ledger_iter_dense.jsonl`)."""

    def __init__(
        self,
        path: Path = LEDGER_PATH,
        lock_path: Path = LOCK_PATH,
        cap: float = HARD_CAP_USD,
        dry: bool = True,
    ):
        self.path = path
        self.lock_path = lock_path
        self.cap = float(cap)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.rows: dict[str, dict] = {}
        self._off = 0
        self.halt: str | None = None
        if self.path.exists():
            self._sync()
            orphans = [r for r in list(self.rows.values()) if r.get("state") == "in_flight"]
            if orphans and not self.dry:
                with self._Flock(self.lock_path):
                    for r in orphans:
                        self._put({**r, "status": 499, "state": "failed", "usd": 0.0})

    class _Flock:
        def __init__(self, lp: Path):
            self.lp = lp
            self.fh = None

        def __enter__(self):
            self.lp.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(self.lp, "a", encoding="utf-8")
            fcntl.flock(self.fh, fcntl.LOCK_EX)

        def __exit__(self, *args):
            if self.fh is not None:
                fcntl.flock(self.fh, fcntl.LOCK_UN)
                self.fh.close()

    def _sync(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("rb") as fh:
            fh.seek(self._off)
            data = fh.read()
        end = data.rfind(b"\n") + 1
        if end <= 0:
            return
        for ln in data[:end].decode("utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                self.rows[r["id"]] = r
        self._off += end

    def _put(self, row: dict) -> None:
        self._sync()
        self.rows[row["id"]] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self._off = self.path.stat().st_size

    @staticmethod
    def usd_of(model: str, usage: dict | None) -> float:
        if not usage or model not in PRICE:
            return 0.0
        p = PRICE[model]
        cached = (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        prompt = int(usage.get("prompt_tokens", 0) or usage.get("total_tokens", 0) or 0)
        comp = int(usage.get("completion_tokens", 0) or 0)
        uncached = max(0, prompt - int(cached))
        return (uncached * p["input"] + int(cached) * p["cache_read"] + comp * p["output"]) / 1e6

    def committed(self) -> float:
        return sum(
            float(r.get("usd", 0.0)) if r.get("state") == "settled" else float(r.get("reserve", 0.0))
            for r in self.rows.values()
            if r.get("state") != "failed"
        )

    def settled(self, phase_prefix: str | None = None) -> float:
        return sum(
            float(r.get("usd", 0.0))
            for r in self.rows.values()
            if r.get("state") == "settled"
            and (phase_prefix is None or str(r.get("phase", "")).startswith(phase_prefix))
        )

    def reserve(self, phase: str, model: str, est_in_tokens: int, est_out_tokens: int = 0) -> dict:
        if self.dry:
            raise C.DryRunCall(f"API call blocked in dry mode: phase={phase} model={model}")
        if model not in PRICE:
            raise C.PinnedModelError(f"Disallowed model {model!r}")
        p = PRICE[model]
        res = (est_in_tokens * p["input"] + est_out_tokens * p["output"]) / 1e6
        row = {
            "id": C.sha256_hex(f"{phase}:{model}:{random.random()}:{threading.get_ident()}:{time.time()}")[:16],
            "phase": phase,
            "model": model,
            "reserve": round(res, 8),
            "t": round(time.time(), 2),
        }
        with self.cond:
            while True:
                with self._Flock(self.lock_path):
                    self._sync()
                    if self.halt:
                        raise C.BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    in_flight = sum(1 for r in self.rows.values() if r.get("state") == "in_flight")
                    if in_flight == 0:
                        self.halt = f"BudgetStop: committed=${cur:.4f} + reserve=${res:.4f} > cap=${self.cap:.2f}"
                        self.cond.notify_all()
                        raise C.BudgetStop(self.halt)
                self.cond.wait(timeout=0.4)

    def settle(self, row: dict, status: int, usage: dict | None, resp_model: str = "") -> float:
        with self.cond:
            with self._Flock(self.lock_path):
                if status == 200 and usage is not None:
                    usd = round(self.usd_of(row["model"], usage), 8)
                    self._put(
                        {
                            **row,
                            "state": "settled",
                            "resp_model": resp_model,
                            "usage": usage,
                            "usd": usd,
                        }
                    )
                    self.cond.notify_all()
                    return usd
                self._put({**row, "status": status, "state": "failed", "usd": 0.0})
            self.cond.notify_all()
            return 0.0

    def summary(self) -> dict:
        if self.path.exists():
            with self.lock, self._Flock(self.lock_path):
                self._sync()
        by_model: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, 0.0])
        by_phase: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0, 0.0])
        states = collections.Counter(r.get("state", "unknown") for r in self.rows.values())
        for r in self.rows.values():
            if r.get("state") == "settled":
                u = r.get("usage") or {}
                pt = int(u.get("prompt_tokens", 0) or u.get("total_tokens", 0) or 0)
                ct = int(u.get("completion_tokens", 0) or 0)
                usd = float(r.get("usd", 0.0))
                for bucket, key in ((by_model, r["model"]), (by_phase, f"{r['phase']}|{r['model']}")):
                    bucket[key][0] += 1
                    bucket[key][1] += pt
                    bucket[key][2] += ct
                    bucket[key][3] += usd
        settled_usd = round(self.settled(), 6)
        return {
            "ledger_path": str(self.path.relative_to(ROOT)),
            "hard_cap_usd": self.cap,
            "settled_usd": round(settled_usd, 4),
            "committed_usd": round(self.committed(), 4),
            "remaining_usd": round(self.cap - settled_usd, 4),
            "states": dict(states),
            "by_model": {
                k: {"calls": v[0], "prompt_tokens": v[1], "completion_tokens": v[2], "usd": round(v[3], 6)}
                for k, v in sorted(by_model.items())
            },
            "by_phase_model": {
                k: {"calls": v[0], "prompt_tokens": v[1], "completion_tokens": v[2], "usd": round(v[3], 6)}
                for k, v in sorted(by_phase.items())
            },
        }


# --------------------------------------------------------------------------- HTTP Helpers (Query Embeddings + Chat)
def _parse_retry_wait(err_text: str, hdrs=None) -> float | None:
    if hdrs is not None:
        ra = hdrs.get("Retry-After") or hdrs.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
    m = re.search(r"try again in ([0-9.]+)ms", err_text)
    if m:
        return float(m.group(1)) / 1000.0
    m = re.search(r"try again in ([0-9.]+)s", err_text)
    if m:
        return float(m.group(1))
    return None


def call_embeddings_batch(
    texts: list[str],
    est_tokens: int,
    ledger: IterDenseLedger,
    phase: str = "embed_query",
    retries: int = 12,
    timeout: int = 120,
) -> tuple[np.ndarray, dict, float]:
    payload = json.dumps({"model": EMBED_MODEL, "input": texts}).encode("utf-8")
    last_err = ""
    for attempt in range(retries):
        row = ledger.reserve(phase=phase, model=EMBED_MODEL, est_in_tokens=max(1, est_tokens), est_out_tokens=0)
        status = 599
        body: dict | None = None
        err_body = ""
        err_hdrs = None
        try:
            req = urllib.request.Request(
                EMBED_URL,
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": MAGPIE_AUTH},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            err_hdrs = exc.headers
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                err_body = str(exc)
        except Exception as exc:  # noqa: BLE001
            status = 599
            err_body = str(exc)

        if status == 200 and isinstance(body, dict) and body.get("data"):
            resp_model = str(body.get("model") or "")
            if not resp_model.endswith(EMBED_SUFFIX):
                ledger.settle(row, 500, None)
                raise C.PinnedModelError(f"Embedding model substitution: requested {EMBED_MODEL}, got {resp_model!r}")
            usage = body.get("usage") or {}
            usd = ledger.settle(row, 200, usage, resp_model=resp_model)
            items = sorted(body["data"], key=lambda x: x["index"])
            arr = np.asarray([it["embedding"] for it in items], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            arr = arr / norms
            return arr, usage, usd

        ledger.settle(row, status, None)
        last_err = f"http_{status}:{err_body[:240]}"
        if status in (400, 401, 402, 403, 404):
            raise RuntimeError(f"Fatal HTTP error on {EMBED_MODEL}: {last_err}")
        if status == 429:
            wait = _parse_retry_wait(err_body, err_hdrs) or min(30.0, 3.0 * (attempt + 1))
            time.sleep(wait + 0.3 + random.random() * 0.5)
        else:
            time.sleep(min(20.0, 2.0**attempt) + random.random() * 0.5)

    raise RuntimeError(f"Embeddings call failed after {retries} retries: {last_err}")


def call_chat_cached(
    body: dict,
    cache_path: Path,
    ledger: IterDenseLedger,
    phase: str,
    validator: Callable[[str], str | None] | None = None,
    retries: int = 5,
    timeout: int = 180,
) -> dict:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("status") == 200 and cached.get("valid", True):
            return cached

    model = str(body["model"])
    if model == DS_MODEL and body.get("temperature", 0) != 0:
        raise ValueError(f"{DS_MODEL} requires temperature=0")
    if model == GLM_MODEL and int(body.get("max_tokens") or 0) < 1024:
        raise ValueError(f"{GLM_MODEL} requires max_tokens >= 1024")
    if model == JUDGE_MODEL and (body.get("temperature") != 0 or int(body.get("max_tokens") or 0) != 10):
        raise ValueError(f"{JUDGE_MODEL} requires temperature=0, max_tokens=10")

    raw_bytes = json.dumps(body).encode("utf-8")
    est_in = math.ceil(len(raw_bytes) / 3.2)
    est_out = int(body.get("max_tokens") or 1024)
    last_err = ""
    val_failures = 0

    for attempt in range(retries):
        row = ledger.reserve(phase=phase, model=model, est_in_tokens=est_in, est_out_tokens=est_out)
        status = 599
        env: dict | None = None
        err_body = ""
        err_hdrs = None
        try:
            req = urllib.request.Request(
                CHAT_URL,
                data=raw_bytes,
                headers={"Content-Type": "application/json", "Authorization": MAGPIE_AUTH},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                env = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            err_hdrs = exc.headers
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                err_body = str(exc)
        except Exception as exc:  # noqa: BLE001
            status = 599
            err_body = str(exc)

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            resp_model = str(env.get("model") or "")
            if model == JUDGE_MODEL and not resp_model.endswith(JUDGE_SUFFIX):
                ledger.settle(row, 500, None)
                raise C.PinnedModelError(f"Judge model substitution: requested {model!r}, got {resp_model!r}")
            usage = env.get("usage") or {}
            usd = ledger.settle(row, 200, usage, resp_model=resp_model)
            msg = env["choices"][0].get("message") or {}
            content = (msg.get("content") or "").strip()
            v_err = validator(content) if validator else (None if content else "empty_content")
            if v_err is None:
                rec = {
                    "status": 200,
                    "valid": True,
                    "val_error": None,
                    "model": resp_model or model,
                    "content": content,
                    "usage": usage,
                    "usd": usd,
                }
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
            val_failures += 1
            last_err = f"validation:{v_err}"
            # Avoid burning 5 deterministic retries on T=0 validation errors
            if val_failures >= 2 or attempt == retries - 1:
                rec = {
                    "status": 200,
                    "valid": False,
                    "val_error": v_err,
                    "model": resp_model or model,
                    "content": content,
                    "usage": usage,
                    "usd": usd,
                }
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
        else:
            ledger.settle(row, status, None)
            last_err = f"http_{status}:{err_body[:200]}"
            if status in (400, 401, 402, 403, 404):
                raise RuntimeError(f"Fatal HTTP error on {model}: {last_err}")

        if status == 429:
            wait = _parse_retry_wait(err_body, err_hdrs) or min(30.0, 3.0 * (attempt + 1))
            time.sleep(wait + 0.4 + random.random() * 0.5)
        else:
            time.sleep(min(15.0, 2.0**attempt) + random.random() * 0.5)

    raise RuntimeError(f"Chat call failed after {retries} retries ({model}): {last_err}")


def make_reader_body(model: str, messages: list[dict]) -> dict:
    if model == DS_MODEL:
        return {
            "model": DS_MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 1024,
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        }
    if model == GLM_MODEL:
        return {
            "model": GLM_MODEL,
            "messages": messages,
            "max_tokens": 1536,
            "reasoning_effort": "low",
            "thinking": {"type": "enabled"},
            "response_format": {"type": "json_object"},
        }
    raise ValueError(f"Unsupported reader model: {model!r}")


# --------------------------------------------------------------------------- Read-Only Haystack Cache & Query Vector Cache
class HaystackVectorStore:
    """Read-only view over `runs/longmemeval-m/cache_dense_m0/` (+ `LME_S_EMB_DIR` fallback if needed)."""

    def __init__(self, holdout_120: list[str]):
        meta_path = CACHE_DENSE_M0 / "index_meta.json"
        vecs_path = CACHE_DENSE_M0 / "vecs_fp16.mmap"
        done_path = CACHE_DENSE_M0 / "done_mask.npy"
        idx_dir = CACHE_DENSE_M0 / "q_unit_idx"
        qvec_path = CACHE_DENSE_M0 / "qvecs_holdout120.npz"

        if not (meta_path.exists() and vecs_path.exists() and done_path.exists()):
            raise RuntimeError(f"Missing precomputed haystack vector cache in {CACHE_DENSE_M0}")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n_uniq = int(self.meta["unique_units"])
        done_mask = np.load(done_path)
        assert len(done_mask) == n_uniq and bool(done_mask.all()), (
            f"Incomplete cache_dense_m0 vectors: {int(done_mask.sum())}/{n_uniq}"
        )

        # Strictly mode='r' so cache_dense_m0 is never modified
        self.vecs_mm = np.memmap(vecs_path, dtype=np.float16, mode="r", shape=(n_uniq, EMBED_DIM))
        self.q_unit_idx: dict[str, np.ndarray] = {}
        for qid in holdout_120:
            p = idx_dir / f"{qid}.npy"
            if p.exists():
                self.q_unit_idx[qid] = np.load(p)

        self.initial_qvecs: dict[str, np.ndarray] = {}
        if qvec_path.exists():
            qz = np.load(qvec_path)
            for i, qid in enumerate(list(qz["ids"])):
                v = qz["vecs"][i].astype(np.float32)
                nrm = float(np.linalg.norm(v))
                self.initial_qvecs[str(qid)] = v / (nrm if nrm > 0 else 1.0)
        if LME_S_QVEC_PATH.exists():
            sz = np.load(LME_S_QVEC_PATH)
            for i, qid in enumerate(list(sz["ids"])):
                sq = str(qid)
                if sq not in self.initial_qvecs:
                    v = sz["vecs"][i].astype(np.float32)
                    nrm = float(np.linalg.norm(v))
                    self.initial_qvecs[sq] = v / (nrm if nrm > 0 else 1.0)

        self._key_to_gid: dict[str, int] | None = None
        self._lock = threading.Lock()

    def unit_vecs_for_item(self, qid: str, units: list[dict]) -> np.ndarray:
        if qid in self.q_unit_idx:
            gids = self.q_unit_idx[qid]
            assert len(gids) == len(units), f"Unit length mismatch for {qid}: {len(gids)} != {len(units)}"
            arr = np.asarray(self.vecs_mm[gids], dtype=np.float32)
        else:
            # Fallback via LME_S_EMB_DIR or uniq_keys content SHA-256
            npz_s = LME_S_EMB_DIR / f"{qid}.npz"
            if npz_s.exists():
                arr = np.load(npz_s)["vecs"].astype(np.float32)
                assert len(arr) == len(units)
            else:
                with self._lock:
                    if self._key_to_gid is None:
                        uk = json.loads((CACHE_DENSE_M0 / "uniq_keys.json").read_text(encoding="utf-8"))
                        self._key_to_gid = {k: i for i, k in enumerate(uk)}
                gids_list = [self._key_to_gid[unit_body_key_and_text(u)[0]] for u in units]
                arr = np.asarray(self.vecs_mm[gids_list], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0, 1.0, norms)


class QueryVectorCache:
    """Thread-safe disk + memory cache for in-loop reformulated query embeddings (`cache_iter_dense/qvecs/`)."""

    def __init__(self, cache_dir: Path = QVEC_CACHE_DIR):
        self.cache_dir = cache_dir
        self.lock = threading.Lock()
        self.mem: dict[str, tuple[np.ndarray, int, float]] = {}

    def get_or_embed_queries(
        self,
        queries: list[str],
        ledger: IterDenseLedger,
        phase: str,
        seed_question_text: str | None = None,
        seed_question_vec: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], dict]:
        """Return unit-norm float32 query vectors + telemetry (`api_calls`, `embedded_strings`, `tokens`, `usd`)."""
        clean_qs = [truncate_for_embed(q) for q in queries]
        keys = [sha256_str(cq)[:24] for cq in clean_qs]
        seed_norm = truncate_for_embed(seed_question_text) if seed_question_text else None

        vecs_by_key: dict[str, np.ndarray] = {}
        toks_by_key: dict[str, int] = {}
        usd_by_key: dict[str, float] = {}
        missing_keys: list[str] = []
        missing_texts: list[str] = []

        with self.lock:
            for cq, k in zip(clean_qs, keys):
                if k in vecs_by_key:
                    continue
                if seed_norm is not None and seed_question_vec is not None and cq == seed_norm:
                    vecs_by_key[k] = seed_question_vec
                    toks_by_key[k] = 0
                    usd_by_key[k] = 0.0
                    continue
                if k in self.mem:
                    v, tk, us = self.mem[k]
                    vecs_by_key[k] = v
                    toks_by_key[k] = tk
                    usd_by_key[k] = us
                    continue
                npy_p = self.cache_dir / f"{k}.npy"
                meta_p = self.cache_dir / f"{k}.json"
                if npy_p.exists():
                    v = np.load(npy_p).astype(np.float32)
                    nrm = float(np.linalg.norm(v))
                    v = v / (nrm if nrm > 0 else 1.0)
                    if meta_p.exists():
                        m = json.loads(meta_p.read_text(encoding="utf-8"))
                        tk = int(m.get("tokens", len(ENC.encode_ordinary(cq))))
                        us = float(m.get("usd", tk * PRICE[EMBED_MODEL]["input"] / 1e6))
                    else:
                        tk = len(ENC.encode_ordinary(cq))
                        us = tk * PRICE[EMBED_MODEL]["input"] / 1e6
                    self.mem[k] = (v, tk, us)
                    vecs_by_key[k] = v
                    toks_by_key[k] = tk
                    usd_by_key[k] = us
                else:
                    missing_keys.append(k)
                    missing_texts.append(cq)

        api_calls = 0
        live_usd = 0.0
        if missing_texts:
            est_toks_each = [max(1, len(ENC.encode_ordinary(t))) for t in missing_texts]
            est_total = sum(est_toks_each)
            arr, usage, usd = call_embeddings_batch(
                missing_texts, est_tokens=est_total, ledger=ledger, phase=phase
            )
            api_calls = 1
            live_usd = usd
            actual_total_toks = int(usage.get("prompt_tokens", 0) or usage.get("total_tokens", 0) or est_total)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with self.lock:
                for idx, (k, cq, et) in enumerate(zip(missing_keys, missing_texts, est_toks_each)):
                    frac = et / max(1, est_total)
                    tk_i = max(1, round(actual_total_toks * frac))
                    us_i = round(usd * frac, 9)
                    v_i = arr[idx].astype(np.float32)
                    npy_p = self.cache_dir / f"{k}.npy"
                    meta_p = self.cache_dir / f"{k}.json"
                    if not npy_p.exists():
                        tmp_npy = self.cache_dir / f"{k}.{threading.get_ident()}.tmp.npy"
                        np.save(tmp_npy, v_i.astype(np.float32))
                        tmp_npy.replace(npy_p)
                        meta_p.write_text(
                            json.dumps({"query": cq, "tokens": tk_i, "usd": us_i}, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    self.mem[k] = (v_i, tk_i, us_i)
                    vecs_by_key[k] = v_i
                    toks_by_key[k] = tk_i
                    usd_by_key[k] = us_i

        # Attribution: every non-seed reformulated query call counts 1 embed call and its query-token USD
        non_seed_keys = [
            k for cq, k in zip(clean_qs, keys) if not (seed_norm is not None and cq == seed_norm)
        ]
        attr_calls = 1 if non_seed_keys else 0
        attr_tokens = sum(toks_by_key[k] for k in dict.fromkeys(non_seed_keys))
        attr_usd = sum(usd_by_key[k] for k in dict.fromkeys(non_seed_keys))

        return [vecs_by_key[k] for k in keys], {
            "live_api_calls": api_calls,
            "live_usd": round(live_usd, 8),
            "attributed_calls": attr_calls,
            "attributed_strings": len(dict.fromkeys(non_seed_keys)),
            "attributed_tokens": attr_tokens,
            "attributed_usd": round(attr_usd, 8),
        }


# --------------------------------------------------------------------------- Fast Bit-Exact Porter BM25 + Date Probe
class FastPorterBM25:
    """Inverted-postings implementation of `run_e2.BM25Index` (bit-exact float32 parity, ~40x faster & compact)."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.N = len(docs_tokens)
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_lens = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avgdl = float(np.mean(self.doc_lens)) if self.N else 1.0

        postings_docs: dict[str, list[int]] = collections.defaultdict(list)
        postings_tfs: dict[str, list[int]] = collections.defaultdict(list)
        for doc_id, toks in enumerate(docs_tokens):
            if not toks:
                continue
            tf_map = collections.Counter(toks)
            for term, tf in tf_map.items():
                postings_docs[term].append(doc_id)
                postings_tfs[term].append(tf)

        self.idf: dict[str, float] = {}
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, d_list in postings_docs.items():
            df = len(d_list)
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            self.postings[term] = (
                np.asarray(d_list, dtype=np.int32),
                np.asarray(postings_tfs[term], dtype=np.float32),
            )

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        if not query_tokens or self.N == 0:
            return scores
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl
        for term in set(query_tokens):
            post = self.postings.get(term)
            if post is None:
                continue
            idf = self.idf[term]
            doc_ids, tfs = post
            dls = self.doc_lens[doc_ids]
            denom = tfs + k1 * (1.0 - b + b * dls / avgdl)
            scores[doc_ids] += idf * (tfs * (k1 + 1.0)) / denom
        return scores


_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)


def compute_date_window_probe(
    query: str,
    qdate: dt.datetime,
    unit_ts: np.ndarray,
    unit_months: np.ndarray,
    unit_years: np.ndarray,
) -> np.ndarray:
    """Vectorized exact equivalent of `run_e2_lme.date_window_probe`."""
    n = len(unit_ts)
    probe = np.zeros(n, dtype=np.float32)
    if n == 0:
        return probe
    q_low = query.lower()
    q_months = {_MONTH_NAMES.index(E2_MONTHS[w]) + 1 for w in re.findall(r"[a-z]+", q_low) if w in E2_MONTHS}
    q_years = {int(y) for y in re.findall(r"\b20\d{2}\b", q_low)}
    # Also detect explicit ISO YYYY-MM in reformulated tool queries (e.g. "2023-08")
    for ym in re.finditer(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", q_low):
        q_years.add(int(ym.group(1)))
        q_months.add(int(ym.group(2)))

    hit_any = False
    if q_months or q_years:
        m_hit = np.isin(unit_months, list(q_months)) if q_months else np.zeros(n, dtype=bool)
        y_hit = np.isin(unit_years, list(q_years)) if q_years else np.zeros(n, dtype=bool)
        both = m_hit & y_hit
        m_only = m_hit & (~y_hit)
        y_only = (~m_hit) & y_hit
        if np.any(both):
            probe[both] += 1.5
            hit_any = True
        if np.any(m_only):
            probe[m_only] += 1.0
            hit_any = True
        if np.any(y_only):
            probe[y_only] += 0.5
            hit_any = True

    now_ts = qdate.timestamp()
    window: tuple[float, float] | None = None
    m = re.search(
        r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|days|week|weeks|month|months)\s+ago",
        q_low,
    )
    if m:
        num_map = {
            "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        }
        num = num_map.get(m.group(1))
        if num is None:
            num = int(m.group(1))
        mult = 1 if "day" in m.group(2) else (7 if "week" in m.group(2) else 30)
        center = now_ts - num * mult * 86400
        window = (center, num * mult * 86400 * 0.75 + 3 * 86400)
    elif "last week" in q_low:
        window = (now_ts - 7 * 86400, 4.5 * 86400)
    elif "last month" in q_low:
        window = (now_ts - 30 * 86400, 15 * 86400)
    elif "yesterday" in q_low:
        window = (now_ts - 86400, 86400)

    if window is not None:
        center, half_w = window
        w_hit = np.abs(unit_ts - center) <= half_w
        if np.any(w_hit):
            probe[w_hit] += 1.0
            hit_any = True

    if not hit_any:
        return np.zeros(n, dtype=np.float32)
    return probe


def center_clip_preview(text: str, query: str, max_bytes: int) -> str:
    """Clip a turn cleanly on UTF-8 boundaries to `<= max_bytes`, centered around matched query tokens."""
    flat = " ".join(str(text or "").split())
    if max_bytes <= 0:
        return ""
    if C.nb(flat) <= max_bytes:
        return flat
    q_terms = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 3 and w not in E2_STOPWORDS][:20]
    anchors: list[tuple[int, int, int]] = []
    if q_terms:
        for m in re.finditer(r"[A-Za-z0-9]+", flat):
            w = m.group(0).lower()
            for ti, qt in enumerate(q_terms):
                if w == qt or (len(qt) >= 5 and len(w) >= 5 and w[:5] == qt[:5]):
                    anchors.append((m.start(), m.end(), ti))
                    break
    if not anchors:
        return C.clip_utf8(flat, max_bytes)
    starts = [a[0] for a in anchors]
    best = None
    for s0, _, _ in anchors:
        lo = max(0, s0 - max_bytes // 3)
        hi = lo + max_bytes
        i = bisect.bisect_left(starts, lo)
        j = bisect.bisect_right(starts, hi)
        uniq_t = len({a[2] for a in anchors[i:j] if a[1] <= hi})
        if best is None or uniq_t > best[0]:
            best = (uniq_t, lo)
    lo = best[1] if best is not None else 0
    if lo > 0:
        sp = flat.find(" ", lo)
        if 0 <= sp < lo + 24:
            lo = sp + 1
    prefix = "..." if lo > 0 else ""
    return prefix + C.clip_utf8(flat[lo:], max(1, max_bytes - C.nb(prefix)))


# --------------------------------------------------------------------------- Per-Item Agentic Hybrid Runtime (No D-Graph)
class IterDenseItemRuntime:
    """Per-item Dense+BM25+Date-Probe RRF runtime + raw M0 turn-atomic session reader (zero D-Graph)."""

    def __init__(self, item: dict, vec_store: HaystackVectorStore):
        self.qid = str(item["question_id"])
        self.question_type = str(item["question_type"])
        self.question = str(item["question"])
        self.qdate = C.parse_lme_date(str(item["question_date"]))
        self.qdate_str = self.qdate.strftime("%Y-%m-%d (%a) %H:%M")
        self.answer_session_ids = list(item.get("answer_session_ids") or [])

        dates = item["haystack_dates"]
        sessions_raw = item["haystack_sessions"]
        sids_raw = item.get("haystack_session_ids") or [f"s{i}" for i in range(len(sessions_raw))]

        rows = [
            (orig_idx, C.parse_lme_date(d), sids_raw[orig_idx], sess)
            for orig_idx, (d, sess) in enumerate(zip(dates, sessions_raw, strict=True))
        ]
        rows.sort(key=lambda r: (r[1], r[0]))

        self.units: list[dict] = []
        self.sessions: list[dict] = []
        for chron_idx, (orig_idx, sdt, raw_sid, sess) in enumerate(rows):
            s_num = chron_idx + 1  # 1-based chronological session_id S1..S_N
            date_hm = sdt.strftime("%Y-%m-%d %H:%M")
            date_day_hm = sdt.strftime("%Y-%m-%d (%a) %H:%M")
            ym = sdt.strftime("%Y-%m")
            md_hm = sdt.strftime("%m-%d %H:%M")
            u_start = len(self.units)
            for pos, turn in enumerate(sess):
                role = str(turn.get("role") or "user")
                content = (turn.get("content") or "").strip()
                speaker = "User" if role == "user" else "Assistant"
                self.units.append(
                    {
                        "unit_idx": len(self.units),
                        "session_num": s_num,
                        "session_idx": orig_idx,
                        "pos": pos,
                        "ts": sdt.timestamp(),
                        "month": sdt.month,
                        "year": sdt.year,
                        "date_time": date_hm,
                        "date_day_hm": date_day_hm,
                        "role": role,
                        "speaker": speaker,
                        "text": content,
                    }
                )
            u_end = len(self.units)
            # Note: raw_sid is stored ONLY for internal gold-session evaluation, NEVER shown to the model
            self.sessions.append(
                {
                    "session_num": s_num,
                    "raw_session_id": str(raw_sid),
                    "date_time": date_hm,
                    "date_day_hm": date_day_hm,
                    "ym": ym,
                    "md_hm": md_hm,
                    "u_start": u_start,
                    "u_end": u_end,
                    "n_turns": u_end - u_start,
                }
            )

        # Build exact `embed_text` matching `run_e2_lme.build_units`
        for i, u in enumerate(self.units):
            parts = [f"Date: {u['date_time']}"]
            if i > 0 and self.units[i - 1]["session_idx"] == u["session_idx"]:
                parts.append(f"Prev - {self.units[i - 1]['speaker']}: {self.units[i - 1]['text'][:180]}")
            parts.append(f"{u['speaker']}: {u['text']}")
            if i + 1 < len(self.units) and self.units[i + 1]["session_idx"] == u["session_idx"]:
                parts.append(f"Next - {self.units[i + 1]['speaker']}: {self.units[i + 1]['text'][:180]}")
            u["embed_text"] = "\n".join(parts)

        self.unit_vecs = vec_store.unit_vecs_for_item(self.qid, self.units)
        self.unit_ts = np.asarray([u["ts"] for u in self.units], dtype=np.float64)
        self.unit_months = np.asarray([u["month"] for u in self.units], dtype=np.int16)
        self.unit_years = np.asarray([u["year"] for u in self.units], dtype=np.int16)
        self.unit_snums = np.asarray([u["session_num"] for u in self.units], dtype=np.int32)
        self.bm25 = FastPorterBM25([e2_tokenize(u["embed_text"]) for u in self.units])
        self.seed_qvec = vec_store.initial_qvecs.get(self.qid)

    def render_flat_session_directory(self) -> str:
        """Flat chronological session directory (`S1..S_N` dates/timestamps & turn counts; zero D-Graph titles/entities)."""
        if not self.sessions:
            return "=== FLAT CHRONOLOGICAL SESSION DIRECTORY (0 sessions) ===\n(empty)"
        by_ym: dict[str, list[str]] = collections.OrderedDict()
        for s in self.sessions:
            by_ym.setdefault(s["ym"], []).append(f"S{s['session_num']}({s['md_hm']},{s['n_turns']}t)")
        lines = [
            f"=== FLAT CHRONOLOGICAL SESSION DIRECTORY "
            f"(N={len(self.sessions)} sessions, S1..S{len(self.sessions)}; timestamps & turn counts only, zero topic summaries) ==="
        ]
        for ym, entries in by_ym.items():
            # Wrap into readable ~140-char lines per month
            for i in range(0, len(entries), 7):
                prefix = f"{ym}: " if i == 0 else f"{ym}+ "
                lines.append(prefix + " ".join(entries[i : i + 7]))
        return "\n".join(lines)

    def rank_hybrid_diversified(
        self,
        queries: list[str],
        q_vecs: list[np.ndarray],
        top_k: int,
        session_start: int | None = None,
        session_end: int | None = None,
    ) -> list[dict]:
        """Fuse Dense cosine + Porter-BM25 + `date_window_probe` RRF (`k_rrf=40`, `1.0` + `0.85` + `0.008`)
        and return `top_k` session-diversified turn hits."""
        n_sess = len(self.sessions)
        if n_sess == 0 or not self.units:
            return []

        lo_s = 1 if session_start is None else max(1, min(n_sess, int(session_start)))
        hi_s = n_sess if session_end is None else max(1, min(n_sess, int(session_end)))
        if lo_s > hi_s:
            lo_s, hi_s = hi_s, lo_s

        if lo_s == 1 and hi_s == n_sess:
            cand_idx = np.arange(len(self.units), dtype=np.int32)
        else:
            mask = (self.unit_snums >= lo_s) & (self.unit_snums <= hi_s)
            cand_idx = np.nonzero(mask)[0].astype(np.int32)

        m = len(cand_idx)
        if m == 0:
            return []

        cand_vecs = self.unit_vecs[cand_idx]
        cand_ts = self.unit_ts[cand_idx]
        cand_months = self.unit_months[cand_idx]
        cand_years = self.unit_years[cand_idx]

        rrf_per_q: list[np.ndarray] = []
        dense_per_q: list[np.ndarray] = []

        for q_str, q_vec in zip(queries, q_vecs):
            d_scores = cand_vecs @ q_vec
            b_scores = self.bm25.score(e2_tokenize(q_str))[cand_idx]

            d_rank = np.empty(m, dtype=np.int32)
            d_rank[np.argsort(-d_scores)] = np.arange(m)
            b_rank = np.empty(m, dtype=np.int32)
            b_rank[np.argsort(-b_scores)] = np.arange(m)

            rrf = W_DENSE / (K_RRF + d_rank) + W_BM25 / (K_RRF + b_rank)
            probe = compute_date_window_probe(q_str, self.qdate, cand_ts, cand_months, cand_years)
            if np.any(probe > 0):
                rrf = rrf + W_DATE_PROBE * probe

            rrf_per_q.append(rrf)
            dense_per_q.append(d_scores)

        if len(rrf_per_q) == 1:
            fused = rrf_per_q[0]
            best_dense = dense_per_q[0]
        else:
            stack = np.vstack(rrf_per_q)
            fused = 0.85 * np.max(stack, axis=0) + 0.15 * np.mean(stack, axis=0)
            best_dense = np.max(np.vstack(dense_per_q), axis=0)

        # Sort descending by fused RRF, breaking ties by dense cosine then chronological unit index
        order = np.lexsort((cand_idx, -best_dense, -fused))

        # Group hits per session in rank order for session diversification
        sess_queues: dict[int, list[int]] = collections.OrderedDict()
        local_score_of: dict[int, float] = {}
        local_rank_of: dict[int, int] = {}
        for global_rank, loc_i in enumerate(order.tolist(), 1):
            u_idx = int(cand_idx[loc_i])
            local_score_of[u_idx] = float(fused[loc_i])
            local_rank_of[u_idx] = global_rank
            s_num = self.units[u_idx]["session_num"]
            sess_queues.setdefault(s_num, []).append(u_idx)

        top_30_set = {int(cand_idx[i]) for i in order[:30].tolist()}
        selected_units: list[int] = []
        depth = 0
        sess_order = list(sess_queues.keys())
        while len(selected_units) < top_k:
            added_this_pass = False
            for s_num in sess_order:
                q_list = sess_queues[s_num]
                if depth < len(q_list):
                    selected_units.append(q_list[depth])
                    added_this_pass = True
                    if len(selected_units) >= top_k:
                        break
            if not added_this_pass:
                break
            depth += 1

        results: list[dict] = []
        for div_rank, u_idx in enumerate(selected_units, 1):
            u = self.units[u_idx]
            s_info = self.sessions[u["session_num"] - 1]
            p = int(u["pos"])
            n_st = int(s_info["n_turns"])
            lo_p = max(0, p - 1)
            hi_p = min(n_st - 1, p + 1)
            # Expand turn_range slightly if another top-30 hit is nearby in the same session
            for other_u in range(s_info["u_start"], s_info["u_end"]):
                if other_u in top_30_set:
                    op = self.units[other_u]["pos"]
                    if abs(op - p) <= 3:
                        lo_p = min(lo_p, op)
                        hi_p = max(hi_p, op)
            results.append(
                {
                    "div_rank": div_rank,
                    "raw_rank": local_rank_of[u_idx],
                    "unit_idx": u_idx,
                    "session_id": u["session_num"],
                    "raw_session_id": s_info["raw_session_id"],
                    "date": u["date_day_hm"],
                    "turn": p,
                    "turn_range": f"{lo_p}..{hi_p}",
                    "session_turns": n_st,
                    "rrf_score": round(local_score_of[u_idx], 5),
                    "speaker": u["speaker"],
                    "text": u["text"],
                }
            )
        return results

    def build_step0_question_frame(
        self,
        ledger: IterDenseLedger,
        qvec_cache: QueryVectorCache,
    ) -> tuple[str, list[dict]]:
        """Build Step-0 `QUESTION_FRAME` (top-10 session-diversified RRF hits, strictly `<= 4,500 B`)."""
        if self.seed_qvec is not None:
            q_vecs = [self.seed_qvec]
        else:
            q_vecs, _ = qvec_cache.get_or_embed_queries([self.question], ledger=ledger, phase="embed_step0_q")

        hits = self.rank_hybrid_diversified(
            queries=[self.question],
            q_vecs=q_vecs,
            top_k=QUESTION_FRAME_TOP_K,
        )

        # Adaptive preview byte cap guaranteeing total QUESTION_FRAME <= 4,500 UTF-8 bytes
        qframe_txt = ""
        for snip_b in (330, 290, 250, 210, 175, 140, 105):
            lines = [
                f"=== QUESTION_FRAME (top-{len(hits)} session-diversified Dense+BM25+Date RRF turn hits; "
                f"previews clipped — call read_session to inspect verbatim M0 turns) ==="
            ]
            for h in hits:
                prev = center_clip_preview(h["text"], self.question, snip_b)
                lines.append(
                    f"[#{h['div_rank']} | session_id={h['session_id']} (S{h['session_id']}) | "
                    f"turn={h['turn']} (range {h['turn_range']} of 0..{max(0, h['session_turns'] - 1)}) | "
                    f"date={h['date']} | rrf={h['rrf_score']:.4f}]\n"
                    f"{h['speaker']}: {prev}"
                )
            candidate = "\n".join(lines)
            if C.nb(candidate) <= QUESTION_FRAME_MAX_BYTES:
                qframe_txt = candidate
                break

        if not qframe_txt:
            qframe_txt = C.clip_utf8(candidate, QUESTION_FRAME_MAX_BYTES)
        assert C.nb(qframe_txt) <= QUESTION_FRAME_MAX_BYTES
        return qframe_txt, hits

    def build_step0_messages(
        self,
        ledger: IterDenseLedger,
        qvec_cache: QueryVectorCache,
    ) -> tuple[list[dict], dict]:
        d0 = self.sessions[0]["date_day_hm"] if self.sessions else "N/A"
        d1 = self.sessions[-1]["date_day_hm"] if self.sessions else "N/A"
        timeline_hdr = (
            f"Current date: {self.qdate_str} | Chronological history: {len(self.sessions)} sessions "
            f"(S1..S{len(self.sessions)}, {d0} .. {d1}), {len(self.units)} total turn units."
        )
        sess_dir = self.render_flat_session_directory()
        qframe, qframe_hits = self.build_step0_question_frame(ledger, qvec_cache)
        user_msg = f"{timeline_hdr}\n\n{sess_dir}\n\n{qframe}\n\n=== USER QUESTION ===\n{self.question}"
        return (
            [
                {"role": "system", "content": SYSTEM_ITER_DENSE},
                {"role": "user", "content": user_msg},
            ],
            {
                "step0_bytes": C.nb(user_msg),
                "session_dir_bytes": C.nb(sess_dir),
                "qframe_bytes": C.nb(qframe),
                "qframe_sessions": [h["session_id"] for h in qframe_hits],
                "qframe_raw_session_ids": [h["raw_session_id"] for h in qframe_hits],
            },
        )

    @staticmethod
    def _parse_session_int(val) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, int):
            return val
        s = str(val).strip()
        m = re.fullmatch(r"[SsBb]?(\d+)", s)
        return int(m.group(1)) if m else None

    def tool_search_hybrid(
        self,
        query: str | None,
        queries: list | None,
        session_start,
        session_end,
        ledger: IterDenseLedger,
        qvec_cache: QueryVectorCache,
        phase: str,
    ) -> tuple[str, list[dict], dict]:
        q_list: list[str] = []
        if query and str(query).strip():
            q_list.append(str(query).strip())
        if isinstance(queries, list):
            for qx in queries:
                if qx and str(qx).strip():
                    qs = str(qx).strip()
                    if qs not in q_list:
                        q_list.append(qs)
        elif isinstance(queries, str) and queries.strip() and queries.strip() not in q_list:
            q_list.append(queries.strip())

        q_list = q_list[:MAX_SUBQUERIES_PER_CALL]
        if not q_list:
            return (
                "search_hybrid error: provide a non-empty `query` string (and optional `queries` list).",
                [],
                {"attributed_calls": 0, "attributed_strings": 0, "attributed_tokens": 0, "attributed_usd": 0.0},
            )

        s_lo = self._parse_session_int(session_start)
        s_hi = self._parse_session_int(session_end)

        q_vecs, emb_meta = qvec_cache.get_or_embed_queries(
            q_list,
            ledger=ledger,
            phase=phase,
            seed_question_text=self.question,
            seed_question_vec=self.seed_qvec,
        )
        hits = self.rank_hybrid_diversified(
            queries=q_list,
            q_vecs=q_vecs,
            top_k=SEARCH_HYBRID_TOP_K,
            session_start=s_lo,
            session_end=s_hi,
        )
        if not hits:
            return (
                f"search_hybrid: 0 matching turns in range ({s_lo}..{s_hi}).",
                [],
                emb_meta,
            )

        joined_q = " ".join(q_list)
        rng_label = f"S{s_lo or 1}..S{s_hi or len(self.sessions)}"
        lines = [
            f"search_hybrid top-{len(hits)} session-diversified hits over {rng_label} "
            f"(queries={q_list}; previews clipped to {SEARCH_PREVIEW_BYTES} B — call read_session for full turns):"
        ]
        for h in hits:
            prev = center_clip_preview(h["text"], joined_q, SEARCH_PREVIEW_BYTES)
            lines.append(
                f"[#{h['div_rank']} | session_id={h['session_id']} (S{h['session_id']}) | "
                f"date={h['date']} | turn_range={h['turn_range']} (best_turn={h['turn']}, session_turns={h['session_turns']}) | "
                f"global_rank={h['raw_rank']} | rrf={h['rrf_score']:.4f}]\n"
                f"{h['speaker']}: {prev}"
            )
        return "\n\n".join(lines), hits, emb_meta

    def tool_read_session(
        self,
        session_id,
        start_turn=0,
        max_bytes=READ_SESSION_MAX_BYTES,
    ) -> tuple[str, list[str]]:
        """Turn-atomic `ReadReceipt` paging over raw M0 turns of `session_id` strictly `<= 16,000 B`."""
        s_num = self._parse_session_int(session_id)
        if s_num is None or not (1 <= s_num <= len(self.sessions)):
            return (
                f"read_session error: invalid session_id={session_id!r}; give an integer in 1..{len(self.sessions)}.",
                [],
            )

        try:
            st_turn = max(0, int(start_turn or 0))
        except (TypeError, ValueError):
            st_turn = 0

        try:
            req_max = int(max_bytes) if max_bytes is not None else READ_SESSION_MAX_BYTES
        except (TypeError, ValueError):
            req_max = READ_SESSION_MAX_BYTES
        eff_max = min(READ_SESSION_MAX_BYTES, max(1_024, req_max))

        s_info = self.sessions[s_num - 1]
        s_units = self.units[s_info["u_start"] : s_info["u_end"]]
        n_st = len(s_units)
        if n_st == 0:
            return f"=== Session S{s_num} | date: {s_info['date_day_hm']} | 0 turns ===\n(empty session)", [
                s_info["raw_session_id"]
            ]
        if st_turn >= n_st:
            return (
                f"read_session error: start_turn={st_turn} out of range for S{s_num} "
                f"(valid turns: 0..{n_st - 1}).",
                [],
            )

        hdr = f"=== Session S{s_num} | date: {s_info['date_day_hm']} | session_turns: {n_st} (0..{n_st - 1}) ==="
        receipt_reserve = 220
        body_cap = max(256, eff_max - C.nb(hdr) - receipt_reserve)

        blocks: list[str] = []
        delivered_pos: list[int] = []
        used = 0
        clipped_single = False

        for p in range(st_turn, n_st):
            u = s_units[p]
            rendered = f"[Turn {p}] {u['speaker']}: {u['text']}"
            add_b = C.nb(rendered) + (2 if blocks else 0)
            if not blocks and add_b > body_cap:
                # Single oversized turn (e.g., >16 KB long-form SSA output): clip cleanly on UTF-8 boundary
                note = f"\n... [Turn {p} clipped at {eff_max} B page cap; full turn={C.nb(rendered)} B]"
                clipped_body = C.clip_utf8(rendered, max(64, body_cap - C.nb(note))) + note
                blocks.append(clipped_body)
                delivered_pos.append(p)
                used = C.nb(clipped_body)
                clipped_single = True
                break
            if used + add_b <= body_cap:
                blocks.append(rendered)
                delivered_pos.append(p)
                used += add_b
            else:
                break

        last_p = delivered_pos[-1]
        pending = max(0, n_st - (last_p + 1))
        next_turn = (last_p + 1) if pending > 0 else None
        whole_tag = f"{0 if clipped_single else len(delivered_pos)}/{len(delivered_pos)}"

        body_str = hdr + "\n\n" + "\n\n".join(blocks)
        receipt = (
            f"[ReadReceipt session_id={s_num} delivered_turns={json.dumps(delivered_pos)} "
            f"whole={whole_tag} session_total_turns={n_st} bytes={C.nb(body_str)} "
            f"pending={pending} next_start_turn={json.dumps(next_turn)}]"
        )
        out = body_str + "\n\n" + receipt
        if C.nb(out) > eff_max:
            # Final strict guard <= eff_max <= 16,000 B
            trim_cap = max(64, eff_max - C.nb(hdr) - C.nb(receipt) - 8)
            trimmed_blocks = C.clip_utf8("\n\n".join(blocks), trim_cap)
            out = hdr + "\n\n" + trimmed_blocks + "\n\n" + receipt
        assert C.nb(out) <= READ_SESSION_MAX_BYTES, f"read_session exceeded 16,000 B: {C.nb(out)}"
        return out, [s_info["raw_session_id"]]


# --------------------------------------------------------------------------- Multi-Step Agentic Loop (`MAX_TOOL_ROUNDS = 4`)
def _extract_action_and_answer(obj: dict) -> tuple[str, str]:
    act = str(obj.get("action") or obj.get("tool") or "").strip()
    ans = str(obj.get("answer") if obj.get("answer") is not None else (obj.get("response") or "")).strip()
    return act, ans


def _make_step_validator(force_final_only: bool) -> Callable[[str], str | None]:
    def _val(content: str) -> str | None:
        if not content or not content.strip():
            return "empty_content"
        try:
            obj = C.parse_json_loose(content)
        except Exception as exc:  # noqa: BLE001
            return f"bad_json:{exc}"[:64]
        if not isinstance(obj, dict):
            return "not_json_object"
        act, ans = _extract_action_and_answer(obj)
        if force_final_only:
            if act != "final" and not ans:
                return "expected_final"
            if not ans:
                return "empty_final_answer"
            return None
        if act not in ACTIONS:
            return f"unknown_action:{act}"[:64]
        if act == "final" and not ans:
            return "empty_final_answer"
        return None

    return _val


def run_iter_dense_agent_on_item(
    rt: IterDenseItemRuntime,
    model: str,
    ledger: IterDenseLedger,
    qvec_cache: QueryVectorCache,
    tag: str,
) -> dict:
    t_q0 = time.perf_counter()
    slug = "ds" if model == DS_MODEL else "glm"
    msgs, s0_meta = rt.build_step0_messages(ledger, qvec_cache)

    trace: list[dict] = []
    recs: list[dict] = []
    read_raw_sids: list[str] = []
    surfaced_raw_sids: list[str] = list(s0_meta["qframe_raw_session_ids"])
    read_receipt_count = 0

    q_embed_calls = 0
    q_embed_strings = 0
    q_embed_tokens = 0
    q_embed_usd = 0.0

    final_answer = ""
    forced_final = False
    draft_fallback = ""

    for step in range(MAX_TOOL_ROUNDS + 1):
        at_max_round = step == MAX_TOOL_ROUNDS
        body = make_reader_body(model, msgs)
        cp = CACHE_DIR / "calls" / tag / f"{rt.qid}_s{step}_{C.sha256_hex(json.dumps(body))[:16]}.json"
        rec = call_chat_cached(
            body,
            cache_path=cp,
            ledger=ledger,
            phase=f"reader_iter_{slug}",
            validator=_make_step_validator(force_final_only=at_max_round),
        )
        recs.append(rec)

        raw_content = str(rec.get("content") or "").strip()
        try:
            obj = C.parse_json_loose(raw_content)
        except Exception:  # noqa: BLE001
            obj = {}
        if not isinstance(obj, dict):
            obj = {}

        act, ans_candidate = _extract_action_and_answer(obj)
        if ans_candidate:
            draft_fallback = ans_candidate

        if at_max_round:
            if act == "final" and ans_candidate:
                final_answer = ans_candidate
            elif ans_candidate:
                final_answer = ans_candidate
                forced_final = True
            elif draft_fallback:
                final_answer = draft_fallback
                forced_final = True
            else:
                final_answer = raw_content if raw_content else "I do not have enough information in the provided conversations."
                forced_final = True
            break

        # Enforce No-Step-0-Final and at least one read_session receipt while tool rounds remain for read + final
        if act == "final":
            need_read = step == 0 or (read_receipt_count == 0 and step < MAX_TOOL_ROUNDS - 1)
            if not need_read and ans_candidate:
                final_answer = ans_candidate
                break
            trace.append(
                {
                    "step": step,
                    "action": "rejected_early_final",
                    "args": {},
                    "obs_bytes": 0,
                }
            )
            rem = MAX_TOOL_ROUNDS - step - 1
            msgs = msgs + [
                {"role": "assistant", "content": raw_content or '{"action": "final"}'},
                {
                    "role": "user",
                    "content": (
                        "Early `final` rejected: you have not called `read_session` yet (`No-Step-0-Final`). "
                        f"You have {rem} tool round(s) remaining — call `read_session(session_id=..., start_turn=0)` "
                        "on your top candidate session to verify the verbatim M0 turns before emitting `final`."
                    ),
                },
            ]
            continue

        # Execute tool round (step in 0..MAX_TOOL_ROUNDS-1 -> tool rounds 1..4)
        if act == "search_hybrid":
            obs, hits, emb_meta = rt.tool_search_hybrid(
                query=obj.get("query"),
                queries=obj.get("queries"),
                session_start=obj.get("session_start"),
                session_end=obj.get("session_end"),
                ledger=ledger,
                qvec_cache=qvec_cache,
                phase=f"embed_query_{slug}",
            )
            q_embed_calls += int(emb_meta["attributed_calls"])
            q_embed_strings += int(emb_meta["attributed_strings"])
            q_embed_tokens += int(emb_meta["attributed_tokens"])
            q_embed_usd += float(emb_meta["attributed_usd"])
            for h in hits:
                if h["raw_session_id"] not in surfaced_raw_sids:
                    surfaced_raw_sids.append(h["raw_session_id"])
            trace.append(
                {
                    "step": step,
                    "action": "search_hybrid",
                    "args": {
                        "query": obj.get("query"),
                        "queries": obj.get("queries"),
                        "session_start": obj.get("session_start"),
                        "session_end": obj.get("session_end"),
                    },
                    "obs_bytes": C.nb(obs),
                    "hit_sessions": [h["session_id"] for h in hits],
                    "embed_tokens": emb_meta["attributed_tokens"],
                }
            )
        elif act == "read_session":
            # Also gracefully handle if model passes `session_ids: [...]` by reading the first unread or specified session
            sid_arg = obj.get("session_id")
            if sid_arg is None and isinstance(obj.get("session_ids"), list) and obj["session_ids"]:
                sid_arg = obj["session_ids"][0]
            obs, r_sids = rt.tool_read_session(
                session_id=sid_arg,
                start_turn=obj.get("start_turn", 0),
                max_bytes=obj.get("max_bytes", READ_SESSION_MAX_BYTES),
            )
            if r_sids:
                read_receipt_count += 1
                for rsid in r_sids:
                    if rsid not in read_raw_sids:
                        read_raw_sids.append(rsid)
                    if rsid not in surfaced_raw_sids:
                        surfaced_raw_sids.append(rsid)
            trace.append(
                {
                    "step": step,
                    "action": "read_session",
                    "args": {
                        "session_id": sid_arg,
                        "start_turn": obj.get("start_turn", 0),
                        "max_bytes": obj.get("max_bytes", READ_SESSION_MAX_BYTES),
                    },
                    "obs_bytes": C.nb(obs),
                }
            )
        else:
            obs = (
                f"Invalid action {act!r}. Emit ONE JSON object with `action` in "
                '["search_hybrid", "read_session", "final"].'
            )
            trace.append({"step": step, "action": f"invalid:{act}", "args": {}, "obs_bytes": C.nb(obs)})

        rounds_used = step + 1
        rounds_left = MAX_TOOL_ROUNDS - rounds_used
        if rounds_left > 0:
            footer = (
                f"Continue ({rounds_left} tool round(s) remaining): emit ONE JSON object "
                '(`search_hybrid`, `read_session`, or `final` after verifying verbatim turns).'
            )
        else:
            footer = (
                "Tool budget reached (4/4 tool rounds used — NO tool calls remaining). "
                'Emit ONLY `{"action": "final", "answer": "<concise direct answer>"}` now.'
            )

        msgs = msgs + [
            {"role": "assistant", "content": raw_content},
            {"role": "user", "content": f"### Tool result ({rounds_used}/{MAX_TOOL_ROUNDS} tool rounds used)\n{obs}\n\n{footer}"},
        ]

    query_wall_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
    gold_set = set(rt.answer_session_ids)
    usages = [r.get("usage") or {} for r in recs]
    prompt_toks = sum(int(u.get("prompt_tokens", 0) or 0) for u in usages)
    cached_toks = sum(
        int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
        for u in usages
    )
    comp_toks = sum(int(u.get("completion_tokens", 0) or 0) for u in usages)
    reader_usd = round(sum(float(r.get("usd") or 0.0) for r in recs), 8)
    real_tool_calls = [t for t in trace if t["action"] in TOOLS]

    return {
        "question_id": rt.qid,
        "question_type": rt.question_type,
        "is_abs": "_abs" in rt.qid,
        "arm": "iter_dense_m0",
        "model": model,
        "answer": final_answer.strip(),
        **s0_meta,
        "steps": len(recs),
        "tool_calls": len(real_tool_calls),
        "search_hybrid_calls": sum(1 for t in real_tool_calls if t["action"] == "search_hybrid"),
        "read_session_calls": sum(1 for t in real_tool_calls if t["action"] == "read_session"),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "forced_final": forced_final,
        "delivered_session_ids": read_raw_sids,
        "surfaced_session_ids": surfaced_raw_sids,
        "gold_any_hit": bool(gold_set & set(read_raw_sids)),
        "gold_all_hit": bool(gold_set) and (gold_set <= set(read_raw_sids)),
        "surfaced_gold_any_hit": bool(gold_set & set(surfaced_raw_sids)),
        "surfaced_gold_all_hit": bool(gold_set) and (gold_set <= set(surfaced_raw_sids)),
        "query_embed_calls": q_embed_calls,
        "query_embed_strings": q_embed_strings,
        "query_embed_tokens": q_embed_tokens,
        "query_embed_usd": round(q_embed_usd, 8),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "reader_usd": reader_usd,
        "total_query_usd": round(reader_usd + q_embed_usd, 8),
        "query_wall_ms": query_wall_ms,
    }


# --------------------------------------------------------------------------- Resumable Evaluation & Official GPT-4o Judge
def _load_jsonl_map(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["question_id"]] = r
    return out


def run_reader_arm(
    holdout_120: list[str],
    item_index: dict[str, dict],
    vec_store: HaystackVectorStore,
    qvec_cache: QueryVectorCache,
    model: str,
    ledger: IterDenseLedger,
    workers: int = 12,
) -> dict[str, dict]:
    slug = "ds" if model == DS_MODEL else "glm"
    tag = f"holdout120_iter_dense_m0_{slug}"
    pred_path = CACHE_DIR / f"preds_{tag}.jsonl"
    preds = _load_jsonl_map(pred_path)
    pending = [q for q in holdout_120 if q not in preds]
    print(f"[iter-reader {tag}] {len(preds)} cached, {len(pending)} pending (workers={workers})", flush=True)
    if not pending:
        return preds

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wlock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _work_one(qid: str) -> dict:
        t_load0 = time.perf_counter()
        item = load_single_lme_m_item(item_index[qid])
        rt = IterDenseItemRuntime(item, vec_store)
        del item
        prep_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
        rec = run_iter_dense_agent_on_item(rt, model=model, ledger=ledger, qvec_cache=qvec_cache, tag=tag)
        rec["local_prep_ms"] = prep_ms
        del rt
        return rec

    with pred_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_work_one, q): q for q in pending}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with wlock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                preds[rec["question_id"]] = rec
                done += 1
                if done % 15 == 0 or done == len(pending):
                    gc.collect()
                    print(
                        f"  [iter-reader {tag}] {done}/{len(pending)} ({time.monotonic() - t0:.1f}s) "
                        f"steps_mean={statistics.mean(r['steps'] for r in preds.values()):.2f} "
                        f"settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    gc.collect()
    return preds


def judge_reader_predictions(
    holdout_120: list[str],
    item_index: dict[str, dict],
    preds: dict[str, dict],
    model: str,
    ledger: IterDenseLedger,
    workers: int = 12,
) -> dict[str, dict]:
    """Grade answers with exact official `lme_m_core.get_anscheck_prompt` via pinned `openai/gpt-4o-2024-08-06` (`T=0`)."""
    slug = "ds" if model == DS_MODEL else "glm"
    tag = f"holdout120_iter_dense_m0_{slug}"
    grade_path = CACHE_DIR / f"grades_{tag}.jsonl"
    grades = _load_jsonl_map(grade_path)
    todo = [q for q in holdout_120 if q not in grades]
    print(f"[judge {tag}] {len(grades)} cached, {len(todo)} pending", flush=True)
    if not todo:
        return grades

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wlock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _judge_one(qid: str) -> dict:
        meta = item_index[qid]
        pred_ans = str(preds[qid]["answer"])
        is_abs = "_abs" in qid
        prompt = C.get_anscheck_prompt(
            meta["question_type"],
            meta["question"],
            str(meta["answer"]),
            pred_ans,
            abstention=is_abs,
        )
        body = {
            "model": JUDGE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 10,
        }
        cp = CACHE_DIR / "calls" / f"judge_{tag}" / f"{qid}_{C.sha256_hex(prompt)[:16]}.json"
        rec = call_chat_cached(
            body,
            cache_path=cp,
            ledger=ledger,
            phase=f"judge_iter_{slug}",
            validator=lambda c: None if c.strip() else "empty",
        )
        raw = str(rec.get("content") or "").strip()
        label = 1 if "yes" in raw.lower() else 0
        return {
            "question_id": qid,
            "question_type": meta["question_type"],
            "is_abs": is_abs,
            "raw": raw[:50],
            "score": label,
            "judge_model": rec["model"],
            "usd": round(float(rec.get("usd") or 0.0), 8),
        }

    with grade_path.open("a", encoding="utf-8") as fout, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_judge_one, q): q for q in todo}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            with wlock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                grades[rec["question_id"]] = rec
                done += 1
                if done % 30 == 0 or done == len(todo):
                    print(
                        f"  [judge {tag}] {done}/{len(todo)} ({time.monotonic() - t0:.1f}s) "
                        f"settled=${ledger.settled():.4f}",
                        flush=True,
                    )
    return grades


# --------------------------------------------------------------------------- Statistics, Pareto Telemetry & Summary Report
def single_bootstrap_ci(scores: dict[str, int], qids: list[str], B: int = 10_000, seed: int = C.SPLIT_SEED) -> list[float]:
    vals = [float(scores[q]) for q in qids]
    n = len(vals)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    boot = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(boot[int(0.025 * B)], 4), round(boot[min(B - 1, int(0.975 * B))], 4)]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 2)
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(float(sorted_vals[lo]), 2)
    w = pos - lo
    return round(float(sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w), 2)


def compute_pareto_telemetry(qids: list[str], preds: dict[str, dict]) -> dict:
    n = max(1, len(qids))
    tot_prompt = sum(int(preds[q].get("prompt_tokens", 0)) for q in qids)
    tot_cached = sum(int(preds[q].get("cached_tokens", 0)) for q in qids)
    tot_comp = sum(int(preds[q].get("completion_tokens", 0)) for q in qids)

    q_emb_calls_mean = sum(float(preds[q].get("query_embed_calls", 0)) for q in qids) / n
    q_emb_strings_mean = sum(float(preds[q].get("query_embed_strings", 0)) for q in qids) / n
    q_emb_tokens_mean = sum(float(preds[q].get("query_embed_tokens", 0)) for q in qids) / n
    q_emb_usd_per_item = sum(float(preds[q].get("query_embed_usd", 0.0)) for q in qids) / n
    reader_usd_per_item = sum(float(preds[q].get("reader_usd", 0.0)) for q in qids) / n
    total_query_usd_per_item = q_emb_usd_per_item + reader_usd_per_item

    wall_ms = sorted(float(preds[q].get("query_wall_ms", 0.0)) for q in qids)
    steps_mean = sum(float(preds[q].get("steps", 0)) for q in qids) / n
    tools_mean = sum(float(preds[q].get("tool_calls", 0)) for q in qids) / n
    search_mean = sum(float(preds[q].get("search_hybrid_calls", 0)) for q in qids) / n
    read_mean = sum(float(preds[q].get("read_session_calls", 0)) for q in qids) / n

    return {
        "haystack_reembed_live_usd_per_item": 0.0,
        "index_embed_usd_per_item": INDEX_EMBED_USD_PER_ITEM,
        "index_embed_usd_exact_per_item": round(INDEX_EMBED_TOTAL_USD_120 / 120.0, 6),
        "index_wall_ms_per_item": INDEX_WALL_MS_PER_ITEM,
        "query_embed_calls_mean": round(q_emb_calls_mean, 3),
        "query_embed_strings_mean": round(q_emb_strings_mean, 3),
        "query_embed_tokens_mean": round(q_emb_tokens_mean, 1),
        "query_embed_usd_per_item": round(q_emb_usd_per_item, 7),
        "reader_usd_per_item": round(reader_usd_per_item, 6),
        "total_query_usd_per_item": round(total_query_usd_per_item, 6),
        "total_amortized_usd_per_item": round(INDEX_EMBED_USD_PER_ITEM + total_query_usd_per_item, 6),
        "prompt_tokens_mean": round(tot_prompt / n, 1),
        "cached_tokens_mean": round(tot_cached / n, 1),
        "completion_tokens_mean": round(tot_comp / n, 1),
        "kv_cache_pct": round(100.0 * tot_cached / max(1, tot_prompt), 2),
        "steps_mean": round(steps_mean, 2),
        "tool_calls_mean": round(tools_mean, 2),
        "search_hybrid_calls_mean": round(search_mean, 2),
        "read_session_calls_mean": round(read_mean, 2),
        "query_wall_ms_mean": round(sum(wall_ms) / len(wall_ms), 1) if wall_ms else 0.0,
        "query_wall_ms_p50": _percentile(wall_ms, 50.0),
        "query_wall_ms_p95": _percentile(wall_ms, 95.0),
    }


def summarize_slice(qids: list[str], preds: dict[str, dict], grades: dict[str, dict]) -> dict:
    n = len(qids)
    scores = {q: int(grades[q]["score"]) for q in qids}
    k = sum(scores.values())
    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for q in qids:
        cat = "abstention" if "_abs" in q else grades[q]["question_type"]
        by_cat[cat].append(scores[q])

    ordered_cats = (
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "knowledge-update",
        "temporal-reasoning",
        "abstention",
    )
    cat_summary_by_name: dict[str, dict] = {}
    cat_summary_by_abbrev: dict[str, dict] = {}
    for cat in ordered_cats:
        vals = by_cat.get(cat, [])
        if vals:
            ck = sum(vals)
            cn = len(vals)
            entry = {
                "category": cat,
                "abbrev": C.CAT_ABBREV[cat],
                "k": ck,
                "n": cn,
                "acc": round(ck / cn, 4),
                "wilson95": C.wilson_ci(ck, cn),
            }
            cat_summary_by_name[cat] = entry
            cat_summary_by_abbrev[C.CAT_ABBREV[cat]] = entry

    gold_any = sum(1 for q in qids if preds[q].get("gold_any_hit"))
    gold_all = sum(1 for q in qids if preds[q].get("gold_all_hit"))
    surf_any = sum(1 for q in qids if preds[q].get("surfaced_gold_any_hit"))
    surf_all = sum(1 for q in qids if preds[q].get("surfaced_gold_all_hit"))
    non_abs = [q for q in qids if "_abs" not in q]
    gold_any_na = sum(1 for q in non_abs if preds[q].get("gold_any_hit"))
    gold_all_na = sum(1 for q in non_abs if preds[q].get("gold_all_hit"))
    surf_any_na = sum(1 for q in non_abs if preds[q].get("surfaced_gold_any_hit"))
    surf_all_na = sum(1 for q in non_abs if preds[q].get("surfaced_gold_all_hit"))

    pareto = compute_pareto_telemetry(qids, preds)
    return {
        "n": n,
        "correct": k,
        "accuracy": round(k / n, 4) if n else 0.0,
        "wilson95": C.wilson_ci(k, n),
        "bootstrap95": single_bootstrap_ci(scores, qids),
        "by_category": cat_summary_by_name,
        "by_category_abbrev": cat_summary_by_abbrev,
        "gold_session_any_recall": round(gold_any / n, 4) if n else 0.0,
        "gold_session_all_recall": round(gold_all / n, 4) if n else 0.0,
        "non_abs_gold_session_any_recall": round(gold_any_na / len(non_abs), 4) if non_abs else 0.0,
        "non_abs_gold_session_all_recall": round(gold_all_na / len(non_abs), 4) if non_abs else 0.0,
        "surfaced_gold_session_any_recall": round(surf_any / n, 4) if n else 0.0,
        "surfaced_gold_session_all_recall": round(surf_all / n, 4) if n else 0.0,
        "non_abs_surfaced_gold_session_any_recall": round(surf_any_na / len(non_abs), 4) if non_abs else 0.0,
        "non_abs_surfaced_gold_session_all_recall": round(surf_all_na / len(non_abs), 4) if non_abs else 0.0,
        "pareto_telemetry": pareto,
    }


def load_scores_jsonl(path: Path, qids: list[str]) -> dict[str, int]:
    qset = set(qids)
    out: dict[str, int] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["question_id"] in qset:
                out[r["question_id"]] = int(r["score"])
    return out


def paired_comparison(scores_a: dict[str, int], scores_b: dict[str, int], label_a: str = "first", label_b: str = "second") -> dict:
    mc = C.paired_mcnemar(scores_a, scores_b)
    bs = C.paired_bootstrap_ci(scores_a, scores_b)
    return {
        "first": label_a,
        "second": label_b,
        "wins": bs["wins"],
        "losses": bs["losses"],
        "ties": bs["ties"],
        "diff_pp": bs["diff_pp"],
        "ci95_pp": bs["ci95_pp"],
        "exact_p": mc["exact_p"],
        "mcnemar": mc,
        "bootstrap": bs,
    }


def retention_block(
    m_scores: dict[str, int],
    s_scores: dict[str, int],
    qids: list[str],
    item_index: dict[str, dict],
) -> dict:
    n = len(qids)
    mk = sum(m_scores[q] for q in qids)
    sk = sum(s_scores[q] for q in qids)
    m_acc = mk / n
    s_acc = sk / n
    by_cat_ret = {}
    for cat in (*C.QUESTION_TYPES, "abstention"):
        sub = [q for q in qids if (("abstention" if "_abs" in q else item_index[q]["question_type"]) == cat)]
        if sub:
            cs = sum(s_scores[q] for q in sub) / len(sub)
            cm = sum(m_scores[q] for q in sub) / len(sub)
            by_cat_ret[cat] = {
                "abbrev": C.CAT_ABBREV[cat],
                "n": len(sub),
                "lme_s_k": sum(s_scores[q] for q in sub),
                "lme_s_acc": round(cs, 4),
                "lme_m_k": sum(m_scores[q] for q in sub),
                "lme_m_acc": round(cm, 4),
                "delta_pp": round(100.0 * (cm - cs), 2),
                "retention_ratio": round(cm / cs, 4) if cs > 0 else None,
            }
    return {
        "n": n,
        "lme_s_correct": sk,
        "lme_s_acc": round(s_acc, 4),
        "lme_s_wilson95": C.wilson_ci(sk, n),
        "lme_m_correct": mk,
        "lme_m_acc": round(m_acc, 4),
        "lme_m_wilson95": C.wilson_ci(mk, n),
        "retention_ratio": round(m_acc / s_acc, 4) if s_acc > 0 else 0.0,
        "retention_pct": round(100.0 * m_acc / s_acc, 2) if s_acc > 0 else 0.0,
        "delta_pp": round(100.0 * (m_acc - s_acc), 2),
        "mcnemar_m_vs_s": C.paired_mcnemar(m_scores, s_scores),
        "bootstrap_m_vs_s": C.paired_bootstrap_ci(m_scores, s_scores),
        "by_category": by_cat_ret,
    }


def build_and_write_summary(
    splits: dict,
    item_index: dict[str, dict],
    ds_preds: dict[str, dict],
    ds_grades: dict[str, dict],
    glm_preds: dict[str, dict],
    glm_grades: dict[str, dict],
    ledger: IterDenseLedger,
) -> dict:
    holdout_120: list[str] = splits["holdout_120"]
    holdout_100: list[str] = splits["holdout_100_ids"]
    holdout_ss20: list[str] = splits["holdout_ss20_ids"]

    ds_scores_120 = {q: int(ds_grades[q]["score"]) for q in holdout_120}
    ds_scores_100 = {q: ds_scores_120[q] for q in holdout_100}
    glm_scores_120 = {q: int(glm_grades[q]["score"]) for q in holdout_120}
    glm_scores_100 = {q: glm_scores_120[q] for q in holdout_100}

    # Read-only baseline grades on holdout_120
    dense1_ds_120 = load_scores_jsonl(CACHE_DENSE_M0 / "grades_holdout120_dense_hybrid_m0_16k_ds.jsonl", holdout_120)
    dense1_glm_120 = load_scores_jsonl(CACHE_DENSE_M0 / "grades_holdout120_dense_hybrid_m0_16k_glm.jsonl", holdout_120)
    flat_ds_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_flat_m0_fts5_16k_ds.jsonl", holdout_120)
    flat_glm_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_flat_m0_fts5_16k_glm.jsonl", holdout_120)
    smash_pull_ds_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_smash_pull_ds.jsonl", holdout_120)
    smash_wd_ds_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_smash_pull_watchdog_ds.jsonl", holdout_120)
    smash_wd_glm_120 = load_scores_jsonl(RUN_DIR / "grades_holdout120_smash_pull_watchdog_glm.jsonl", holdout_120)

    # Read-only LongMemEval-S e2_dense grades for paired 10x retention
    lme_s_e2_ds_120 = load_scores_jsonl(LME_S_E2_DS_GRADES, holdout_120)
    lme_s_e2_ds_100 = {q: lme_s_e2_ds_120[q] for q in holdout_100}

    ds_paired_120 = {
        "iter_dense_m0_vs_dense_hybrid_m0_120": paired_comparison(
            ds_scores_120, dense1_ds_120, "iter_dense_m0_ds", "dense_hybrid_m0_16k_ds"
        ),
        "iter_dense_m0_vs_flat_m0_fts5_120": paired_comparison(
            ds_scores_120, flat_ds_120, "iter_dense_m0_ds", "flat_m0_fts5_16k_ds"
        ),
        "iter_dense_m0_vs_smash_pull_120": paired_comparison(
            ds_scores_120, smash_pull_ds_120, "iter_dense_m0_ds", "smash_pull_ds"
        ),
        "smash_pull_vs_iter_dense_m0_120": paired_comparison(
            smash_pull_ds_120, ds_scores_120, "smash_pull_ds", "iter_dense_m0_ds"
        ),
        "smash_pull_watchdog_vs_iter_dense_m0_120": paired_comparison(
            smash_wd_ds_120, ds_scores_120, "smash_pull_watchdog_ds", "iter_dense_m0_ds"
        ),
    }
    ds_paired_100 = {
        "iter_dense_m0_vs_dense_hybrid_m0_100": paired_comparison(
            ds_scores_100, {q: dense1_ds_120[q] for q in holdout_100}, "iter_dense_m0_ds", "dense_hybrid_m0_16k_ds"
        ),
        "iter_dense_m0_vs_flat_m0_fts5_100": paired_comparison(
            ds_scores_100, {q: flat_ds_120[q] for q in holdout_100}, "iter_dense_m0_ds", "flat_m0_fts5_16k_ds"
        ),
        "smash_pull_vs_iter_dense_m0_100": paired_comparison(
            {q: smash_pull_ds_120[q] for q in holdout_100}, ds_scores_100, "smash_pull_ds", "iter_dense_m0_ds"
        ),
    }

    glm_paired_120 = {
        "iter_dense_m0_vs_dense_hybrid_m0_120": paired_comparison(
            glm_scores_120, dense1_glm_120, "iter_dense_m0_glm", "dense_hybrid_m0_16k_glm"
        ),
        "iter_dense_m0_vs_flat_m0_fts5_120": paired_comparison(
            glm_scores_120, flat_glm_120, "iter_dense_m0_glm", "flat_m0_fts5_16k_glm"
        ),
        "iter_dense_m0_vs_smash_pull_watchdog_120": paired_comparison(
            glm_scores_120, smash_wd_glm_120, "iter_dense_m0_glm", "smash_pull_watchdog_glm"
        ),
        "smash_pull_watchdog_vs_iter_dense_m0_120": paired_comparison(
            smash_wd_glm_120, glm_scores_120, "smash_pull_watchdog_glm", "iter_dense_m0_glm"
        ),
        "iter_dense_m0_ds_vs_iter_dense_m0_glm_120": paired_comparison(
            ds_scores_120, glm_scores_120, "iter_dense_m0_ds", "iter_dense_m0_glm"
        ),
    }
    glm_paired_100 = {
        "iter_dense_m0_vs_dense_hybrid_m0_100": paired_comparison(
            glm_scores_100, {q: dense1_glm_120[q] for q in holdout_100}, "iter_dense_m0_glm", "dense_hybrid_m0_16k_glm"
        ),
        "iter_dense_m0_vs_flat_m0_fts5_100": paired_comparison(
            glm_scores_100, {q: flat_glm_120[q] for q in holdout_100}, "iter_dense_m0_glm", "flat_m0_fts5_16k_glm"
        ),
        "smash_pull_watchdog_vs_iter_dense_m0_100": paired_comparison(
            {q: smash_wd_glm_120[q] for q in holdout_100}, glm_scores_100, "smash_pull_watchdog_glm", "iter_dense_m0_glm"
        ),
    }

    ds_slice_120 = summarize_slice(holdout_120, ds_preds, ds_grades)
    ds_slice_100 = summarize_slice(holdout_100, ds_preds, ds_grades)
    ds_slice_20 = summarize_slice(holdout_ss20, ds_preds, ds_grades)

    glm_slice_120 = summarize_slice(holdout_120, glm_preds, glm_grades)
    glm_slice_100 = summarize_slice(holdout_100, glm_preds, glm_grades)
    glm_slice_20 = summarize_slice(holdout_ss20, glm_preds, glm_grades)

    per_item = []
    for q in holdout_120:
        per_item.append(
            {
                "id": q,
                "category": "abstention" if "_abs" in q else item_index[q]["question_type"],
                "question_type": item_index[q]["question_type"],
                "is_abs": "_abs" in q,
                "ds": {
                    "score": ds_scores_120[q],
                    "steps": ds_preds[q]["steps"],
                    "tool_calls": ds_preds[q]["tool_calls"],
                    "query_embed_calls": ds_preds[q]["query_embed_calls"],
                    "gold_any_hit": ds_preds[q]["gold_any_hit"],
                    "gold_all_hit": ds_preds[q]["gold_all_hit"],
                    "surfaced_gold_any_hit": ds_preds[q]["surfaced_gold_any_hit"],
                    "query_wall_ms": ds_preds[q]["query_wall_ms"],
                    "total_query_usd": ds_preds[q]["total_query_usd"],
                },
                "glm": {
                    "score": glm_scores_120[q],
                    "steps": glm_preds[q]["steps"],
                    "tool_calls": glm_preds[q]["tool_calls"],
                    "query_embed_calls": glm_preds[q]["query_embed_calls"],
                    "gold_any_hit": glm_preds[q]["gold_any_hit"],
                    "gold_all_hit": glm_preds[q]["gold_all_hit"],
                    "surfaced_gold_any_hit": glm_preds[q]["surfaced_gold_any_hit"],
                    "query_wall_ms": glm_preds[q]["query_wall_ms"],
                    "total_query_usd": glm_preds[q]["total_query_usd"],
                },
                "baseline_grades": {
                    "lme_s_e2_dense_ds": lme_s_e2_ds_120.get(q),
                    "flat_m0_fts5_16k_ds": flat_ds_120.get(q),
                    "dense_hybrid_m0_16k_ds": dense1_ds_120.get(q),
                    "smash_pull_ds": smash_pull_ds_120.get(q),
                    "smash_pull_watchdog_ds": smash_wd_ds_120.get(q),
                    "flat_m0_fts5_16k_glm": flat_glm_120.get(q),
                    "dense_hybrid_m0_16k_glm": dense1_glm_120.get(q),
                    "smash_pull_watchdog_glm": smash_wd_glm_120.get(q),
                },
            }
        )

    ledger_sum = ledger.summary()
    summary = {
        "experiment": (
            "LongMemEval-M (~476.5 sessions, ~1.21M tokens) Same-Backbone Iterative Dense+BM25 Hybrid "
            "Agentic RAG Baseline without D-Graph (iter_dense_m0)"
        ),
        "task_id": "P0-2a",
        "version": "smash-lme-m-iter-dense-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_integrity_verified": True,
        "go_main_sha256": C.go_main_sha(),
        "recipe": {
            "arm": "iter_dense_m0 (multi-step Dense+BM25+Date-Probe Agentic RAG, zero D-Graph)",
            "d_graph_enabled": False,
            "max_tool_rounds": MAX_TOOL_ROUNDS,
            "max_llm_steps": MAX_TOOL_ROUNDS + 1,
            "no_step0_final": True,
            "step0_session_directory": "flat chronological S1..S_N dates/timestamps & turn counts only (zero D-graph titles/entities/latest-state pins)",
            "step0_question_frame": f"top-{QUESTION_FRAME_TOP_K} session-diversified Dense+BM25+Date RRF turn hits (<= {QUESTION_FRAME_MAX_BYTES} B)",
            "tools": [
                f"search_hybrid(query, queries=None, session_start=None, session_end=None) -> top-{SEARCH_HYBRID_TOP_K} session-diversified RRF hits ({SEARCH_PREVIEW_BYTES} B preview)",
                f"read_session(session_id, start_turn=0, max_bytes={READ_SESSION_MAX_BYTES}) -> turn-atomic ReadReceipt over raw M0 turns (<= {READ_SESSION_MAX_BYTES} B)",
                "final(answer) -> requires step >= 1 and verbatim read_session inspection (graceful fallback at max round)",
            ],
            "embedding_model": EMBED_MODEL,
            "embedding_price_per_1m_tokens_usd": 0.02,
            "lexical_index": "PorterStemmer BM25 (k1=1.5, b=0.75)",
            "temporal_probe": "date_window_probe",
            "fusion": f"RRF (k_rrf={K_RRF}, weights: dense={W_DENSE}, bm25={W_BM25}, date_probe={W_DATE_PROBE})",
            "primary_reader": f"{DS_MODEL} (temperature=0, reasoning_effort='low', max_tokens=1024)",
            "cross_family_reader": f"{GLM_MODEL} (reasoning_effort='low', max_tokens=1536, thinking=enabled)",
            "official_judge": f"{JUDGE_MODEL} (official evaluate_qa.py prompts, temperature=0, max_tokens=10)",
        },
        "index_cost": {
            "haystack_vectors_source": "runs/longmemeval-m/cache_dense_m0/vecs_fp16.mmap (reused read-only)",
            "haystack_reembed_live_usd": 0.0,
            "amortized_haystack_embed_total_usd_120": INDEX_EMBED_TOTAL_USD_120,
            "index_embed_usd_per_item": INDEX_EMBED_USD_PER_ITEM,
            "index_wall_ms_per_item": INDEX_WALL_MS_PER_ITEM,
            "smash_local_fts5_index_usd_per_item_reference": 0.0,
            "smash_local_fts5_index_wall_ms_per_item_reference": 115.4,
        },
        "deepseek_flash": {
            "model": DS_MODEL,
            "holdout_120": ds_slice_120,
            "heldout_subset_100": ds_slice_100,
            "unseen_single_session_20": ds_slice_20,
            "pareto_per_item_holdout_120": ds_slice_120["pareto_telemetry"],
            "paired_tests_holdout_120": ds_paired_120,
            "paired_tests_heldout_100": ds_paired_100,
            "retention_vs_lme_s_e2_dense": {
                "heldout_subset_100_paired": retention_block(ds_scores_100, lme_s_e2_ds_100, holdout_100, item_index),
                "holdout_120_paired": retention_block(ds_scores_120, lme_s_e2_ds_120, holdout_120, item_index),
            },
        },
        "glm53_flash_cross_family": {
            "model": GLM_MODEL,
            "holdout_120": glm_slice_120,
            "heldout_subset_100": glm_slice_100,
            "unseen_single_session_20": glm_slice_20,
            "pareto_per_item_holdout_120": glm_slice_120["pareto_telemetry"],
            "paired_tests_holdout_120": glm_paired_120,
            "paired_tests_heldout_100": glm_paired_100,
        },
        "reference_arm_comparison_holdout_120": {
            "deepseek_flash": {
                "flat_m0_fts5_16k_acc": round(sum(flat_ds_120.values()) / 120.0, 4),
                "dense_hybrid_m0_16k_acc": round(sum(dense1_ds_120.values()) / 120.0, 4),
                "iter_dense_m0_acc": ds_slice_120["accuracy"],
                "smash_pull_acc": round(sum(smash_pull_ds_120.values()) / 120.0, 4),
                "smash_pull_watchdog_acc": round(sum(smash_wd_ds_120.values()) / 120.0, 4),
            },
            "glm53_flash": {
                "flat_m0_fts5_16k_acc": round(sum(flat_glm_120.values()) / 120.0, 4),
                "dense_hybrid_m0_16k_acc": round(sum(dense1_glm_120.values()) / 120.0, 4),
                "iter_dense_m0_acc": glm_slice_120["accuracy"],
                "smash_pull_watchdog_acc": round(sum(smash_wd_glm_120.values()) / 120.0, 4),
            },
        },
        "spend_ledger": ledger_sum,
        "per_item_holdout_120": per_item,
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- Offline $0 Dry-Run Contract Audit
def run_dry_audit(
    holdout_120: list[str],
    item_index: dict[str, dict],
    vec_store: HaystackVectorStore,
    qvec_cache: QueryVectorCache,
    ledger: IterDenseLedger,
) -> None:
    """Verify $0 dry-run invariants: read-only vector reuse, FastPorterBM25 parity, Step-0 <=4500 B,
    read_session <=16000 B turn-atomic ReadReceipt, DryRunCall blocking, and frozen file hashes."""
    assert ledger.dry, "run_dry_audit requires dry=True"
    assert len(holdout_120) == 120
    assert len(vec_store.q_unit_idx) == 120, f"Expected 120 q_unit_idx files, got {len(vec_store.q_unit_idx)}"
    assert all(q in vec_store.initial_qvecs for q in holdout_120), "Missing pre-cached question vectors!"

    # Test first 3 items end-to-end offline ($0.00)
    for idx, qid in enumerate(holdout_120[:3]):
        item = load_single_lme_m_item(item_index[qid])
        rt = IterDenseItemRuntime(item, vec_store)

        if idx == 0 and HAS_RUN_E2:
            ref_bm25 = _e2_mod.BM25Index([e2_tokenize(u["embed_text"]) for u in rt.units])
            qtoks = e2_tokenize(rt.question)
            max_diff = float(np.max(np.abs(rt.bm25.score(qtoks) - ref_bm25.score(qtoks))))
            assert max_diff < 1e-5, f"FastPorterBM25 mismatch vs run_e2.BM25Index: {max_diff}"

        msgs, s0_meta = rt.build_step0_messages(ledger, qvec_cache)
        assert s0_meta["qframe_bytes"] <= QUESTION_FRAME_MAX_BYTES, (
            f"QUESTION_FRAME exceeded {QUESTION_FRAME_MAX_BYTES} B: {s0_meta['qframe_bytes']}"
        )
        # Ensure zero raw haystack_session_ids ("answer_*") leaked into Step-0 prompt
        for s in rt.sessions:
            if s["raw_session_id"].startswith("answer_"):
                assert s["raw_session_id"] not in msgs[1]["content"], "Leaked raw answer_session_id in Step-0 prompt!"

        # Verify read_session turn-atomic paging & <= 16,000 B cap
        top_s = s0_meta["qframe_sessions"][0]
        page_txt, deliv_raw = rt.tool_read_session(session_id=top_s, start_turn=0, max_bytes=READ_SESSION_MAX_BYTES)
        assert C.nb(page_txt) <= READ_SESSION_MAX_BYTES
        assert "[ReadReceipt " in page_txt
        assert len(deliv_raw) == 1
        if deliv_raw[0].startswith("answer_"):
            assert deliv_raw[0] not in page_txt, "Leaked raw answer_session_id in read_session!"

        # Verify search_hybrid with seed question uses $0 cache, while uncached reformulated query raises DryRunCall
        obs_seed, hits_seed, _ = rt.tool_search_hybrid(
            query=rt.question,
            queries=None,
            session_start=1,
            session_end=len(rt.sessions),
            ledger=ledger,
            qvec_cache=qvec_cache,
            phase="dry_test",
        )
        assert len(hits_seed) == min(SEARCH_HYBRID_TOP_K, len(rt.sessions))
        assert "search_hybrid top-" in obs_seed

        blocked = False
        try:
            rt.tool_search_hybrid(
                query=f"__uncached_dry_probe_{qid}_{time.time()}__",
                queries=None,
                session_start=None,
                session_end=None,
                ledger=ledger,
                qvec_cache=qvec_cache,
                phase="dry_test",
            )
        except C.DryRunCall:
            blocked = True
        assert blocked, "Uncached embedding call was not blocked in dry mode!"

    verify_frozen_files_untouched()
    print(
        f"[dry-run PASS] Verified 120/120 cached haystack vector indices + initial question vectors ($0.00 spend),\n"
        f"  Porter-BM25 bit-exact parity={HAS_RUN_E2}, Step-0 QUESTION_FRAME <= {QUESTION_FRAME_MAX_BYTES} B,\n"
        f"  read_session ReadReceipt <= {READ_SESSION_MAX_BYTES} B, zero raw session_id leakage,\n"
        f"  DryRunCall pre-dispatch guard active, and all frozen SHA-256 hashes intact!",
        flush=True,
    )


# --------------------------------------------------------------------------- CLI Entrypoint
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="LongMemEval-M Same-Backbone Iterative Dense+BM25 Hybrid Agentic RAG Baseline (iter_dense_m0)"
    )
    ap.add_argument("--live", action="store_true", help="Enable live Magpie API calls (default is $0 dry-run audit)")
    ap.add_argument("--dry-run", action="store_true", help="Explicitly run $0 offline contract & cache audit")
    ap.add_argument("--workers", type=int, default=12, help="Concurrent item workers (default: 12)")
    ap.add_argument("--skip-glm", action="store_true", help="Skip GLM-5.3-Flash cross-family evaluation")
    args = ap.parse_args(argv)

    is_live = bool(args.live) and not bool(args.dry_run)

    verify_frozen_files_untouched()
    splits = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    holdout_120: list[str] = splits["holdout_120"]

    print("[init] Scanning lme_m_135.jsonl byte offsets (memory-safe O(1) haystack streaming)...", flush=True)
    item_index = scan_lme_m_offsets()
    vec_store = HaystackVectorStore(holdout_120)
    qvec_cache = QueryVectorCache(QVEC_CACHE_DIR)
    ledger = IterDenseLedger(path=LEDGER_PATH, lock_path=LOCK_PATH, cap=HARD_CAP_USD, dry=not is_live)

    if not is_live:
        run_dry_audit(holdout_120, item_index, vec_store, qvec_cache, ledger)
        return 0

    # Phase 1: Primary reader (`catsco/deepseek-flash`, T=0, low, max_tokens=1024) + Official GPT-4o Judge
    ds_preds = run_reader_arm(
        holdout_120, item_index, vec_store, qvec_cache, model=DS_MODEL, ledger=ledger, workers=args.workers
    )
    ds_grades = judge_reader_predictions(
        holdout_120, item_index, ds_preds, model=DS_MODEL, ledger=ledger, workers=args.workers
    )

    if args.skip_glm:
        verify_frozen_files_untouched()
        print(f"[done-ds-only] DS settled=${ledger.settled():.4f}", flush=True)
        return 0

    # Phase 2: Cross-family reader (`zai/glm-5.3-flash`, low, max_tokens=1536) + Official GPT-4o Judge
    glm_preds = run_reader_arm(
        holdout_120, item_index, vec_store, qvec_cache, model=GLM_MODEL, ledger=ledger, workers=args.workers
    )
    glm_grades = judge_reader_predictions(
        holdout_120, item_index, glm_preds, model=GLM_MODEL, ledger=ledger, workers=args.workers
    )

    # Phase 3: Final integrity verification & summary report
    verify_frozen_files_untouched()
    summary = build_and_write_summary(splits, item_index, ds_preds, ds_grades, glm_preds, glm_grades, ledger)

    ds120 = summary["deepseek_flash"]["holdout_120"]
    glm120 = summary["glm53_flash_cross_family"]["holdout_120"]
    ret100 = summary["deepseek_flash"]["retention_vs_lme_s_e2_dense"]["heldout_subset_100_paired"]
    print(
        f"\n=== DONE: LongMemEval-M Iterative Dense+BM25 Hybrid Agentic RAG (`iter_dense_m0`) ===\n"
        f"DS-Flash holdout_120 : {ds120['correct']}/{ds120['n']} = {ds120['accuracy']*100:.2f}% "
        f"(Wilson95={ds120['wilson95']}, steps={ds120['pareto_telemetry']['steps_mean']}, "
        f"tools={ds120['pareto_telemetry']['tool_calls_mean']})\n"
        f"GLM-5.3  holdout_120 : {glm120['correct']}/{glm120['n']} = {glm120['accuracy']*100:.2f}% "
        f"(Wilson95={glm120['wilson95']}, steps={glm120['pareto_telemetry']['steps_mean']}, "
        f"tools={glm120['pareto_telemetry']['tool_calls_mean']})\n"
        f"100-ID Retention (DS): LME-S e2_dense {ret100['lme_s_acc']*100:.2f}% -> LME-M iter_dense {ret100['lme_m_acc']*100:.2f}% "
        f"(ratio={ret100['retention_ratio']:.4f}, delta={ret100['delta_pp']:+.2f} pp)\n"
        f"Total Live Spend     : ${summary['spend_ledger']['settled_usd']:.4f} / ${HARD_CAP_USD:.2f}\n"
        f"Summary written to   : {SUMMARY_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
