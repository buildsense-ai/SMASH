"""Core primitives, streaming LongMemEval-M extractor, flock-safe spend Ledger,
official LongMemEval judge prompt, and statistical helpers for `experiments/longmemeval-m/`.

Safety invariants:
- `CODE_CAP = 3.20` USD enforced pre-dispatch under exclusive `fcntl.flock` in `runs/longmemeval-m/ledger.jsonl`.
- `LEDGER` defaults to `dry=True` ($0 offline safety in unit tests; any LLM API call raises `DryRunCall`).
- Zero external embeddings: any `/embeddings` endpoint or embedding model raises `EmbeddingBlockedError`.
- Allowed models ONLY via local Magpie gateway `http://127.0.0.1:3425/v1/chat/completions` (`Bearer magpie`):
    - `catsco/deepseek-flash`: input=$0.15, cached=$0.003, output=$0.60 / 1M tokens (`temperature=0`)
    - `zai/glm-5.3-flash`: input=$0.15, cached=$0.03, output=$0.50 / 1M tokens (`max_tokens >= 1024`)
    - `openai/gpt-4o-2024-08-06` (Judge ONLY): input=$2.50, cached=$1.25, output=$10.00 / 1M tokens
      (`temperature=0, max_tokens=10`; asserts `resp["model"].endswith("gpt-4o-2024-08-06")`).
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import fcntl
import gc
import hashlib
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
from typing import Callable, Iterable, Iterator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

EXP_DIR = HERE
RUN_DIR = ROOT / "runs" / "longmemeval-m"
REPORT_DIR = EXP_DIR / "reports"
CALLS_DIR = RUN_DIR / "calls"

GO_MAIN = ROOT / "experiments" / "beam-unified" / "cmd" / "catslog-graph" / "main.go"
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

S_DATA_PATH = ROOT / "runs" / "longmemeval-data" / "longmemeval_s_cleaned.json"
PREREG_PATH = ROOT / "experiments" / "longmemeval-unified" / "lme_split_prereg.json"
HELDOUT_PATH = ROOT / "artifacts" / "p1-live-eval" / "longmemeval" / "heldout_subset.json"

LME_M_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json"
SUBSET_JSONL = RUN_DIR / "lme_m_135.jsonl"
SPLIT_FILE = RUN_DIR / "split_135.json"
GEOMETRY_FILE = RUN_DIR / "geometry_135.json"
LEDGER_PATH = RUN_DIR / "ledger.jsonl"

CODE_CAP = 3.20
WORKERS = 16
STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB chunks

MAGPIE_URL = "http://127.0.0.1:3425/v1/chat/completions"
MAGPIE_AUTH = "Bearer magpie"

DS = "catsco/deepseek-flash"
GLM = "zai/glm-5.3-flash"
JUDGE = "openai/gpt-4o-2024-08-06"
JUDGE_SUFFIX = "gpt-4o-2024-08-06"

PRICE = {
    DS: {"input": 0.15, "cache_read": 0.003, "output": 0.60},
    GLM: {"input": 0.15, "cache_read": 0.03, "output": 0.50},
    JUDGE: {"input": 2.50, "cache_read": 1.25, "output": 10.00},
}

SPLIT_SEED = 20261209

QUESTION_TYPES = (
    "knowledge-update",
    "temporal-reasoning",
    "multi-session",
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
)

CAT_ABBREV = {
    "knowledge-update": "KU",
    "temporal-reasoning": "TR",
    "multi-session": "MS",
    "single-session-user": "SSU",
    "single-session-assistant": "SSA",
    "single-session-preference": "Pref",
    "abstention": "Abs",
}


# --------------------------------------------------------------------------- Integrity & Guard Errors
class DryRunCall(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    pass


class EmbeddingBlockedError(RuntimeError):
    pass


class PinnedModelError(RuntimeError):
    pass


def sha256_hex(data: str | bytes) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def nb(text: str) -> int:
    return len(text.encode("utf-8"))


def go_main_sha() -> str:
    return sha256_file(GO_MAIN)


def go_main_ok() -> bool:
    return GO_MAIN.exists() and go_main_sha() == GO_MAIN_SHA


def assert_no_embeddings(url: str = "", model: str = "") -> None:
    u = str(url or "").lower()
    m = str(model or "").lower()
    if "embedding" in u or "embedding" in m or "text-embedding" in m:
        raise EmbeddingBlockedError(f"Zero-embedding policy violated: url={url!r} model={model!r}")


def clip_utf8(text: str, max_bytes: int) -> str:
    """Clip UTF-8 string cleanly on codepoint boundary to <= max_bytes (plus '...' when clipped)."""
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


# --------------------------------------------------------------------------- Deterministic Split Selection
def select_splits(
    s_metadata: list[dict] | None = None,
    prereg: dict | None = None,
    heldout: dict | None = None,
    seed: int = SPLIT_SEED,
) -> dict:
    """Deterministically build disjoint `dev_15` and `holdout_120` BEFORE streaming LongMemEval-M.

    - `holdout_120`:
        100 IDs from `heldout_subset.json` (KU=30, TR=30, MS=22, Abs=18) +
        20 stratified unseen single-session IDs (SSU=7, SSA=7, Pref=6) sampled from
        `preregistration.json["unseen_ids"]` excluding `heldout_subset.json`.
    - `dev_15`:
        15 stratified IDs from `preregistration.json["seen_ids"]` disjoint from `heldout_subset.json`
        and `unseen_ids`, covering all 6 question types (2 each = 12) + 3 abstention (`_abs`) IDs.
    """
    if s_metadata is None:
        s_metadata = json.loads(S_DATA_PATH.read_text(encoding="utf-8"))
        # Strip heavy haystacks immediately to keep peak RAM minimal
        s_metadata = [{"question_id": x["question_id"], "question_type": x["question_type"]} for x in s_metadata]
        gc.collect()
    if prereg is None:
        prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    if heldout is None:
        heldout = json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))

    by_id = {x["question_id"]: x for x in s_metadata}
    heldout_100 = [q["question_id"] for q in heldout["questions"]]
    heldout_set = set(heldout_100)
    assert len(heldout_100) == 100 and len(heldout_set) == 100

    unseen_set = set(prereg["unseen_ids"])
    seen_set = set(prereg["seen_ids"])
    assert not (unseen_set & heldout_set), "unseen_ids must be disjoint from heldout_subset.json"

    rng = random.Random(seed)

    # 20 unseen single-session IDs for holdout_120
    unseen_ss_quotas = {
        "single-session-user": 7,
        "single-session-assistant": 7,
        "single-session-preference": 6,
    }
    holdout_ss20: list[str] = []
    for qtype, quota in unseen_ss_quotas.items():
        cands = sorted(
            qid
            for qid in unseen_set
            if qid in by_id
            and qid not in heldout_set
            and "_abs" not in qid
            and by_id[qid]["question_type"] == qtype
        )
        assert len(cands) >= quota, f"Insufficient unseen candidates for {qtype}: {len(cands)} < {quota}"
        holdout_ss20.extend(sorted(rng.sample(cands, quota)))

    holdout_120 = heldout_100 + holdout_ss20
    holdout_120_set = set(holdout_120)
    assert len(holdout_120) == 120 and len(holdout_120_set) == 120

    # 15 stratified dev IDs from seen_ids disjoint from heldout_subset.json and unseen_ids
    dev_pool = sorted(qid for qid in seen_set if qid in by_id and qid not in holdout_120_set and qid not in unseen_set)
    dev_15: list[str] = []
    for qtype in QUESTION_TYPES:
        cands = sorted(qid for qid in dev_pool if "_abs" not in qid and by_id[qid]["question_type"] == qtype)
        assert len(cands) >= 2, f"Insufficient dev candidates for {qtype}: {len(cands)}"
        dev_15.extend(sorted(rng.sample(cands, 2)))

    abs_cands = sorted(qid for qid in dev_pool if "_abs" in qid)
    assert len(abs_cands) >= 3, f"Insufficient dev _abs candidates: {len(abs_cands)}"
    dev_15.extend(sorted(rng.sample(abs_cands, 3)))

    dev_15_set = set(dev_15)
    assert len(dev_15) == 15 and len(dev_15_set) == 15
    assert not (dev_15_set & holdout_120_set), "dev_15 and holdout_120 must be strictly disjoint"

    def _breakdown(qids: list[str]) -> dict[str, int]:
        cnt: collections.Counter = collections.Counter()
        for qid in qids:
            if "_abs" in qid:
                cnt["abstention"] += 1
            else:
                cnt[by_id[qid]["question_type"]] += 1
        return dict(sorted(cnt.items()))

    return {
        "seed": seed,
        "dev_15": dev_15,
        "holdout_100_ids": heldout_100,
        "holdout_ss20_ids": holdout_ss20,
        "holdout_120": holdout_120,
        "all_135": dev_15 + holdout_120,
        "dev_15_breakdown": _breakdown(dev_15),
        "holdout_120_breakdown": _breakdown(holdout_120),
    }


# --------------------------------------------------------------------------- Memory-Safe Streaming JSON Array Reader
_JSON_BYTE_SCAN_RE = re.compile(rb'[\\"{}]')


def iter_json_array_stream(chunks: Iterable[bytes]) -> Iterator[dict]:
    """Stream top-level JSON objects `{...}` from a `[...]` byte stream in O(single-object) RAM.

    Scans UTF-8 bytes directly (`0x22="`, `0x5C=\\`, `0x7B={`, `0x7D=}`) because ASCII structural bytes
    never occur inside multi-byte UTF-8 sequences. Safely handles escapes split across chunk boundaries.
    """
    in_string = False
    escape = False
    depth = 0
    buf = bytearray()

    for chunk in chunks:
        if not chunk:
            continue
        n = len(chunk)
        pos = 0
        obj_start = 0 if depth > 0 else -1

        if escape:
            pos = 1
            escape = False

        while pos < n:
            m = _JSON_BYTE_SCAN_RE.search(chunk, pos)
            if m is None:
                break
            idx = m.start()
            b = chunk[idx]
            if in_string:
                if b == 0x5C:  # '\'
                    if idx + 1 < n:
                        pos = idx + 2
                        continue
                    escape = True
                    break
                if b == 0x22:  # '"'
                    in_string = False
                pos = idx + 1
            else:
                if b == 0x22:  # '"'
                    in_string = True
                    pos = idx + 1
                elif b == 0x7B:  # '{'
                    if depth == 0:
                        buf.clear()
                        obj_start = idx
                    depth += 1
                    pos = idx + 1
                elif b == 0x7D:  # '}'
                    if depth > 0:
                        depth -= 1
                        if depth == 0:
                            buf.extend(chunk[obj_start : idx + 1])
                            raw_obj = bytes(buf)
                            buf.clear()
                            obj_start = -1
                            yield json.loads(raw_obj.decode("utf-8"))
                    pos = idx + 1
                else:
                    pos = idx + 1

        if depth > 0 and obj_start >= 0:
            buf.extend(chunk[obj_start:])

    if depth != 0:
        raise ValueError(f"Truncated JSON array stream (unclosed brace depth={depth})")


def _item_geometry(item: dict) -> dict:
    sessions = item.get("haystack_sessions") or []
    n_sess = len(sessions)
    n_turns = sum(len(s) for s in sessions)
    total_bytes = 0
    total_words = 0
    for s in sessions:
        for t in s:
            txt = t.get("content") or ""
            total_bytes += len(txt.encode("utf-8"))
            total_words += len(txt.split())
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "is_abs": "_abs" in item["question_id"],
        "sessions": n_sess,
        "messages": n_turns,
        "paired_turns": sum((len(s) + 1) // 2 for s in sessions),
        "bytes": total_bytes,
        "words": total_words,
        "est_tokens_b4": round(total_bytes / 4.0),
        "est_tokens_w133": round(total_words * 1.33),
    }


def summarize_geometry(per_item: list[dict]) -> dict:
    if not per_item:
        return {"n": 0}

    def _stats(vals: list[float | int]) -> dict:
        sv = sorted(vals)
        return {
            "min": sv[0],
            "median": round(float(statistics.median(sv)), 1),
            "mean": round(float(statistics.mean(sv)), 1),
            "max": sv[-1],
        }

    return {
        "n": len(per_item),
        "sessions": _stats([r["sessions"] for r in per_item]),
        "messages": _stats([r["messages"] for r in per_item]),
        "paired_turns": _stats([r["paired_turns"] for r in per_item]),
        "bytes": _stats([r["bytes"] for r in per_item]),
        "words": _stats([r["words"] for r in per_item]),
        "est_tokens_b4": _stats([r["est_tokens_b4"] for r in per_item]),
        "est_tokens_w133": _stats([r["est_tokens_w133"] for r in per_item]),
    }


def stream_extract_lme_m(
    url: str = LME_M_URL,
    out_jsonl: Path = SUBSET_JSONL,
    split_path: Path = SPLIT_FILE,
    geom_path: Path = GEOMETRY_FILE,
    force: bool = False,
) -> dict:
    """Stream `longmemeval_m_cleaned.json` once in 4 MB chunks and write the 135 matched items."""
    splits = select_splits()
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    target_ids = set(splits["all_135"])
    if out_jsonl.exists() and not force:
        existing = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        got_ids = {x["question_id"] for x in existing}
        if got_ids == target_ids and len(existing) == 135:
            per_item = [_item_geometry(x) for x in existing]
            dev_set = set(splits["dev_15"])
            geom = {
                "jsonl_path": str(out_jsonl.relative_to(ROOT)),
                "jsonl_sha256": sha256_file(out_jsonl),
                "all_135": summarize_geometry(per_item),
                "dev_15": summarize_geometry([r for r in per_item if r["question_id"] in dev_set]),
                "holdout_120": summarize_geometry([r for r in per_item if r["question_id"] not in dev_set]),
                "cached": True,
            }
            geom_path.write_text(json.dumps(geom, indent=2), encoding="utf-8")
            return geom

    assert_no_embeddings(url=url)
    t0 = time.monotonic()
    total_scanned = 0
    matched: dict[str, dict] = {}
    bytes_read = 0

    def _single_stream_chunks():
        nonlocal bytes_read
        req = urllib.request.Request(url, headers={"User-Agent": "SMASH-LME-M-Streamer/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            while True:
                chunk = resp.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                bytes_read += len(chunk)
                yield chunk

    def _parallel_range_chunks(final_url: str, total_size: int, workers: int = 8):
        nonlocal bytes_read
        ranges = [
            (start, min(total_size - 1, start + STREAM_CHUNK_BYTES - 1))
            for start in range(0, total_size, STREAM_CHUNK_BYTES)
        ]

        def _fetch_range(r: tuple[int, int]) -> bytes:
            lo, hi = r
            for attempt in range(5):
                try:
                    rq = urllib.request.Request(
                        final_url,
                        headers={"User-Agent": "SMASH-LME-M-Streamer/1.0", "Range": f"bytes={lo}-{hi}"},
                    )
                    with urllib.request.urlopen(rq, timeout=90) as rsp:
                        data = rsp.read()
                    if len(data) == (hi - lo + 1):
                        return data
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1.0 + attempt)
            raise RuntimeError(f"Range fetch failed for {lo}-{hi}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            next_submit = 0
            inflight: dict[int, concurrent.futures.Future] = {}
            while next_submit < len(ranges) and len(inflight) < workers:
                inflight[next_submit] = ex.submit(_fetch_range, ranges[next_submit])
                next_submit += 1
            for idx in range(len(ranges)):
                chunk = inflight.pop(idx).result()
                if next_submit < len(ranges):
                    inflight[next_submit] = ex.submit(_fetch_range, ranges[next_submit])
                    next_submit += 1
                bytes_read += len(chunk)
                yield chunk

    chunk_iter = _single_stream_chunks()
    try:
        head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "SMASH-LME-M-Streamer/1.0"})
        with urllib.request.urlopen(head_req, timeout=30) as hr:
            clen = int(hr.headers.get("Content-Length") or 0)
            accepts_range = "bytes" in (hr.headers.get("Accept-Ranges") or "").lower()
            if clen > STREAM_CHUNK_BYTES and accepts_range:
                chunk_iter = _parallel_range_chunks(hr.url, clen, workers=10)
    except Exception:  # noqa: BLE001
        pass

    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    last_log = t0
    for obj in iter_json_array_stream(chunk_iter):
        total_scanned += 1
        qid = obj.get("question_id")
        if qid in target_ids and qid not in matched:
            matched[qid] = obj
        now = time.monotonic()
        if total_scanned % 25 == 0 or (now - last_log) >= 15.0 or len(matched) == len(target_ids):
            last_log = now
            print(
                f"[stream] scanned={total_scanned}/500 matched={len(matched)}/{len(target_ids)} "
                f"downloaded={bytes_read / (1024**3):.2f} GiB elapsed={now - t0:.1f}s",
                flush=True,
            )

    missing = sorted(target_ids - set(matched))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} target IDs after streaming {url}: {missing[:5]}")

    ordered_items = [matched[qid] for qid in splits["all_135"]]
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for obj in ordered_items:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(out_jsonl)

    per_item = [_item_geometry(x) for x in ordered_items]
    dev_set = set(splits["dev_15"])
    geom = {
        "source_url": url,
        "total_scanned": total_scanned,
        "downloaded_bytes": bytes_read,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "jsonl_path": str(out_jsonl.relative_to(ROOT)),
        "jsonl_sha256": sha256_file(out_jsonl),
        "all_135": summarize_geometry(per_item),
        "dev_15": summarize_geometry([r for r in per_item if r["question_id"] in dev_set]),
        "holdout_120": summarize_geometry([r for r in per_item if r["question_id"] not in dev_set]),
        "cached": False,
    }
    geom_path.write_text(json.dumps(geom, indent=2), encoding="utf-8")
    return geom


def load_lme_m_items(jsonl_path: Path = SUBSET_JSONL) -> dict[str, dict]:
    items: dict[str, dict] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                obj = json.loads(ln)
                items[obj["question_id"]] = obj
    return items


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger & Gateway
class Ledger:
    """Flock-safe pre-dispatch reservation ledger (`runs/longmemeval-m/ledger.jsonl`).

    Defaults to `dry=True` ($0 offline safety in unit tests).
    """

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529, 599)

    def __init__(
        self,
        path: Path | None = LEDGER_PATH,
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
        self.phase = "eval"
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
        cached = (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        prompt = usage.get("prompt_tokens", 0) or 0
        comp = usage.get("completion_tokens", 0) or 0
        uncached = max(0, prompt - cached)
        return (uncached * p["input"] + cached * p["cache_read"] + comp * p["output"]) / 1e6

    def reserve_for(self, body: dict) -> float:
        model = body["model"]
        assert_no_embeddings(model=model)
        if model not in self.price:
            raise PinnedModelError(f"Disallowed model {model!r}; allowed={sorted(self.price)}")
        p = self.price[model]
        est_in = math.ceil(nb(json.dumps(body)) / 2)
        est_out = int(body.get("max_tokens") or 2048)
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
            if r["state"] == "settled" and phase in (None, r["phase"])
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
        assert_no_embeddings(model=str(body.get("model") or ""))
        if self.dry:
            raise DryRunCall(f"LLM call blocked in dry mode ({nb(json.dumps(body))} B)")
        res = self.reserve_for(body)
        row = {
            "id": sha256_hex(f"{random.random()}{threading.get_ident()}{time.time()}")[:16],
            "phase": self.phase,
            "model": body["model"],
            "reserve": round(res, 8),
            "effort": body.get("reasoning_effort"),
            "t": round(time.time(), 2),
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
                self.cond.wait(timeout=0.5)

    def settle(self, row: dict, status: int, env: dict | None) -> None:
        with self.cond:
            with self._Flock(self.path):
                if status == 200 and isinstance(env, dict):
                    u = env.get("usage") or {}
                    self._put({**row, "state": "settled", "usd": round(self.usd(row["model"], u), 8), "usage": u})
                else:
                    self._put(
                        {
                            **row,
                            "status": status,
                            "state": "unknown" if status == 599 else "failed",
                            "usd": 0.0,
                        }
                    )
            self.cond.notify_all()

    def spend_summary(self) -> dict:
        self.refresh()
        by_phase_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
        by_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
        for r in self.rows.values():
            if r["state"] == "settled":
                k = f"{r['phase']}|{r['model']}"
                by_phase_model[k][0] += 1
                by_phase_model[k][1] += r["usd"]
                by_model[r["model"]][0] += 1
                by_model[r["model"]][1] += r["usd"]
        settled_usd = round(self.settled(), 6)
        return {
            "settled_usd": round(settled_usd, 4),
            "committed_usd": round(self.committed(), 4),
            "code_cap_usd": self.cap,
            "remaining_usd": round(self.cap - settled_usd, 4),
            "states": self.states(),
            "by_model": {k: [n, round(v, 4)] for k, (n, v) in sorted(by_model.items())},
            "by_phase_model": {k: [n, round(v, 4)] for k, (n, v) in sorted(by_phase_model.items())},
        }


LEDGER = Ledger(path=LEDGER_PATH, cap=CODE_CAP, dry=True)


def _http_post_json(url: str, body: dict, timeout: int = 180) -> tuple[int, dict | None]:
    assert_no_embeddings(url=url, model=str(body.get("model") or ""))
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": MAGPIE_AUTH},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            err_body = ""
        return exc.code, {"error": err_body[:500]}
    except Exception as exc:  # noqa: BLE001
        return 599, {"error": str(exc)[:500]}


def call_llm(
    body: dict,
    cache_path: Path | None = None,
    validator: Callable[[str], str | None] | None = None,
    ledger: Ledger = LEDGER,
    tries: int = 5,
    timeout: int = 180,
) -> dict:
    """Execute a pinned, budget-checked LLM call through local Magpie with optional disk cache."""
    model = str(body.get("model") or "")
    assert_no_embeddings(url=MAGPIE_URL, model=model)
    if model not in PRICE:
        raise PinnedModelError(f"Model {model!r} is not in allowed models {sorted(PRICE)}")
    if model == DS:
        if body.get("temperature", 0) != 0:
            raise ValueError(f"{DS} requires temperature=0")
    elif model == GLM:
        if int(body.get("max_tokens") or 0) < 1024:
            raise ValueError(f"{GLM} requires max_tokens >= 1024")
    elif model == JUDGE:
        if body.get("temperature") != 0 or int(body.get("max_tokens") or 0) != 10:
            raise ValueError(f"{JUDGE} requires temperature=0, max_tokens=10")

    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("status") == 200 and cached.get("valid", True):
            return cached

    last_err = ""
    for attempt in range(tries):
        row = ledger.reserve(body)
        status, env = _http_post_json(MAGPIE_URL, body, timeout=timeout)
        ledger.settle(row, status, env if isinstance(env, dict) else None)

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            resp_model = str(env.get("model") or "")
            if model == JUDGE and not resp_model.endswith(JUDGE_SUFFIX):
                raise PinnedModelError(
                    f"Judge model substitution detected: requested {model!r}, got {resp_model!r}"
                )
            msg = env["choices"][0].get("message") or {}
            content = (msg.get("content") or "").strip()
            v_err = validator(content) if validator else None
            if not content and v_err is None:
                v_err = "empty_content"
            if v_err is None:
                rec = {
                    "status": 200,
                    "valid": True,
                    "model": resp_model or model,
                    "content": content,
                    "usage": env.get("usage") or {},
                    "usd": round(ledger.usd(model, env.get("usage") or {}), 8),
                }
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
            last_err = f"validation:{v_err}"
            if attempt == tries - 1:
                rec = {
                    "status": 200,
                    "valid": False,
                    "val_error": v_err,
                    "model": resp_model or model,
                    "content": content,
                    "usage": env.get("usage") or {},
                    "usd": round(ledger.usd(model, env.get("usage") or {}), 8),
                }
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
        else:
            last_err = f"http_{status}:{(env or {}).get('error', '')[:180]}"
            if status in (400, 401, 402, 403, 404):
                raise RuntimeError(f"Fatal HTTP error on {model}: {last_err}")

        time.sleep(min(25.0, 2.0 ** attempt) + random.random() * 0.8)

    raise RuntimeError(f"LLM call failed after {tries} attempts ({model}): {last_err}")


# --------------------------------------------------------------------------- Official LongMemEval Judge Prompt
def get_anscheck_prompt(task: str, question: str, answer: str, response: str, abstention: bool = False) -> str:
    """Verbatim prompt from `runs/longmemeval-data/evaluate_qa_upstream.py` (`evaluate_qa.py`)."""
    if not abstention:
        if task in ("single-session-user", "single-session-assistant", "multi-session"):
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        if task == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
                "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
                "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the "
                "model's response is still correct. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        if task == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, the response "
                "should be considered as correct as long as the updated answer is the required answer.\n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        if task == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
                "The model does not need to reflect all the points in the rubric. The response is correct as long "
                "as it recalls and utilizes the user's personal information correctly.\n\n"
                "Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        raise NotImplementedError(f"Unsupported LongMemEval task type: {task!r}")

    template = (
        "I will give you an unanswerable question, an explanation, and a response from a model. "
        "Please answer yes if the model correctly identifies the question as unanswerable. "
        "The model could say that the information is incomplete, or some other information is given "
        "but the asked information is not.\n\n"
        "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
        "Does the model correctly identify the question as unanswerable? Answer yes or no only."
    )
    return template.format(question, answer, response)


# --------------------------------------------------------------------------- Statistical Helpers
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2**n))


def paired_mcnemar(scores_a: dict[str, int], scores_b: dict[str, int]) -> dict:
    keys = sorted(set(scores_a) & set(scores_b))
    b = sum(1 for k in keys if scores_a[k] == 1 and scores_b[k] == 0)
    c = sum(1 for k in keys if scores_a[k] == 0 and scores_b[k] == 1)
    n = len(keys)
    return {
        "n_shared": n,
        "first_only": b,
        "second_only": c,
        "exact_p": mcnemar_exact_p(b, c),
        "first_acc": round(sum(scores_a[k] for k in keys) / n, 4) if n else 0.0,
        "second_acc": round(sum(scores_b[k] for k in keys) / n, 4) if n else 0.0,
    }


def paired_bootstrap_ci(
    scores_a: dict[str, int],
    scores_b: dict[str, int],
    B: int = 10_000,
    seed: int = SPLIT_SEED,
) -> dict:
    """Paired bootstrap 95% CI (`B=10,000`) for `acc(A) - acc(B)` in percentage points."""
    keys = sorted(set(scores_a) & set(scores_b))
    n = len(keys)
    if n == 0:
        return {"n": 0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0], "wins": 0, "losses": 0, "ties": 0}
    diffs = [float(scores_a[k]) - float(scores_b[k]) for k in keys]
    point = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(B):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot.append(100.0 * s / n)
    boot.sort()
    lo = boot[int(0.025 * B)]
    hi = boot[min(B - 1, int(0.975 * B))]
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    return {
        "n": n,
        "diff_pp": round(point, 2),
        "ci95_pp": [round(lo, 2), round(hi, 2)],
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
    }


def parse_lme_date(raw: str) -> dt.datetime:
    return dt.datetime.strptime(raw.strip(), "%Y/%m/%d (%a) %H:%M")
