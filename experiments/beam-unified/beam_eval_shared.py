"""Shared BEAM ablation ledger, read-through cached gateway client, official BEAM judge scorer,
and paired conversation-cluster bootstrap utilities for `experiments/beam-unified/`.

Safe by default: `AblationLedger` defaults to `dry=True` ($0 offline safety) and refuses any
embedding model requests.
"""
from __future__ import annotations

import collections
import concurrent.futures
import fcntl
import json
import math
import os
import random
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib  # noqa: E402

BJ = importlib.import_module("experiments.beam-watchdog.beam_judge_io")
UC = importlib.import_module("experiments.beam-unified.unified_core")

RUN_DIR = ROOT / "runs" / "beam-unified"

MAGPIE_URL = os.environ.get("SMASH_GATEWAY_URL", "http://127.0.0.1:3425/v1/chat/completions")
MAGPIE_AUTH = os.environ.get("SMASH_GATEWAY_AUTH", "Bearer magpie")

GLM = "zai/glm-5.3-flash"
DS = "catsco/deepseek-flash"
GPT4O_JUDGE = "openai/gpt-4o-2024-08-06"
GPT4O_SUFFIX = "gpt-4o-2024-08-06"

PRICE = {
    GLM: {"input": 0.15, "output": 0.50, "cache_read": 0.03},
    DS: {"input": 0.15, "output": 0.60, "cache_read": 0.003},
    GPT4O_JUDGE: {"input": 2.50, "output": 10.00, "cache_read": 1.25},
}

VIRGIN_SPLITS: dict[str, tuple[str, ...]] = {
    "100k": tuple(str(i) for i in range(11, 21)),
    "500k": ("30", "21", "34", "35"),
    "1m": ("16", "22", "18", "12", "28", "23", "25", "11", "17", "21"),
}

BEAM_DATA_PATHS: dict[str, Path] = {
    "100k": ROOT / "runs" / "cleaning-ablation" / "beam_100k.json",
    "500k": ROOT / "runs" / "beam-scale" / "beam_500k.json",
    "1m": ROOT / "runs" / "beam-scale" / "beam_1m.json",
}

DIARY_DIRS: dict[str, Path] = {
    "100k": ROOT / "runs" / "beam-catslog" / "diary",
    "500k": ROOT / "runs" / "beam-scale" / "diary" / "500k",
    "1m": ROOT / "runs" / "beam-scale" / "diary" / "1m",
}

CACHED_M0_FILES: dict[str, Path] = {
    "100k": ROOT / "runs" / "beam-watchdog" / "results" / "m0_fts5_100k.json",
    "500k": ROOT / "runs" / "beam-watchdog" / "results" / "m0_fts5_500k.json",
    "1m": ROOT / "runs" / "beam-watchdog" / "results" / "m0_fts5_1m.json",
}

CACHED_FULL_PULL_FILES: dict[str, Path] = {
    "100k": ROOT / "runs" / "beam-r50" / "results" / "s1_100k.json",
    "500k": ROOT / "runs" / "beam-r50" / "results" / "s2_500k.json",
    "1m": ROOT / "runs" / "beam-r50" / "results" / "s3_1m.json",
}

CAT_ABBR = UC.CAT_ABBR

BASE_READONLY_100K_NUGGET_DIRS = (
    ROOT / "runs" / "beam-r50" / "catslog" / "calls" / "official_nuggets",
    ROOT / "runs" / "beam-watchdog" / "catslog" / "calls" / "official_nuggets",
    ROOT / "runs" / "beam-sota" / "calls" / "official_beam_nuggets",
    ROOT / "runs" / "beam-catslog" / "calls" / "official_nuggets",
)
BASE_READONLY_100K_EQ_DIRS = (
    ROOT / "runs" / "beam-r50" / "catslog" / "calls" / "official_eq",
    ROOT / "runs" / "beam-watchdog" / "catslog" / "calls" / "official_eq",
    ROOT / "runs" / "beam-sota" / "calls" / "official_beam_eq",
    ROOT / "runs" / "beam-catslog" / "calls" / "official_eq",
)
READONLY_SCALE_JUDGE_ROOTS = (
    ROOT / "runs" / "beam-r50" / "scale" / "calls",
    ROOT / "runs" / "beam-watchdog" / "scale" / "calls",
    ROOT / "runs" / "beam-r53-500k" / "scale" / "calls",
    ROOT / "runs" / "beam-r48" / "scale" / "calls",
    ROOT / "runs" / "beam-scale" / "calls",
)


class AblationLedger:
    """Flock-safe pre-dispatch spend ledger for `experiments/beam-unified/` ablation runners."""

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529, 599)

    def __init__(
        self,
        path: Path,
        lock_path: Path,
        cap: float,
        dry: bool = True,
        price: dict[str, dict[str, float]] | None = None,
    ):
        self.path = path
        self.lock_path = lock_path
        self.cap = float(cap)
        self.price = dict(PRICE if price is None else price)
        self.dry = bool(dry)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.halt: str | None = None
        self.rows: dict[str, dict] = {}
        self.phase = "init"
        self._off = 0
        if self.path.exists():
            self._sync()

    def _sync(self) -> None:
        if not self.path.exists():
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

    def usd(self, model: str, usage: dict | None) -> float:
        if not usage or model not in self.price:
            return 0.0
        p = self.price[model]
        cached = (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        comp = int(usage.get("completion_tokens", 0) or 0)
        uncached = max(0, prompt - int(cached))
        return (uncached * p["input"] + int(cached) * p["cache_read"] + comp * p["output"]) / 1e6

    def reserve_for(self, body: dict) -> float:
        model = body["model"]
        if model not in self.price:
            raise RuntimeError(f"Disallowed model {model!r}; allowed={sorted(self.price)}")
        p = self.price[model]
        est_in = math.ceil(UC.nb(json.dumps(body)) / (3.2 if model == DS else 2.0))
        raw_max = int(body.get("max_tokens") or 4096)
        est_out = min(raw_max, 5000) if model == GLM else min(raw_max, 600 if model == DS else 1500)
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
        with self.lock, self._Flock(self.lock_path):
            self._sync()

    def _put(self, row: dict) -> None:
        self._sync()
        self.rows[row["id"]] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self._off = self.path.stat().st_size

    def reserve(self, body: dict) -> dict:
        if self.dry:
            raise UC.DryRunCall(f"LLM call blocked in dry mode ({UC.nb(json.dumps(body))} B)")
        res = self.reserve_for(body)
        row = {
            "id": UC.sha256_hex(f"{random.random()}{threading.get_ident()}{time.time()}")[:16],
            "phase": self.phase,
            "model": body["model"],
            "reserve": round(res, 8),
            "effort": body.get("reasoning_effort"),
            "t": round(time.time(), 2),
        }
        with self.cond:
            while True:
                with self._Flock(self.lock_path):
                    if self.dry:
                        raise UC.DryRunCall(f"LLM call blocked in dry mode ({UC.nb(json.dumps(body))} B)")
                    self._sync()
                    if self.halt:
                        raise UC.BudgetStop(self.halt)
                    cur = self.committed()
                    if cur + res <= self.cap + 1e-12:
                        self._put({**row, "state": "in_flight", "usd": 0.0})
                        return row
                    in_flight = sum(1 for r in self.rows.values() if r["state"] == "in_flight")
                    if in_flight == 0:
                        self.halt = f"BudgetStop at committed ${cur:.4f} (+{res:.4f} > {self.cap:.4f})"
                        self.cond.notify_all()
                        raise UC.BudgetStop(self.halt)
                self.cond.wait(timeout=0.5)

    def settle(self, row: dict, status: int, env: dict | None) -> None:
        with self.cond:
            with self._Flock(self.lock_path):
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
            "ledger_path": str(self.path.relative_to(ROOT)),
            "settled_usd": round(settled_usd, 4),
            "committed_usd": round(self.committed(), 4),
            "hard_cap_usd": self.cap,
            "remaining_usd": round(self.cap - settled_usd, 4),
            "within_cap": settled_usd <= self.cap + 1e-9,
            "states": self.states(),
            "by_model": {k: {"calls": n, "usd": round(v, 4)} for k, (n, v) in sorted(by_model.items())},
            "by_phase_model": {k: {"calls": n, "usd": round(v, 4)} for k, (n, v) in sorted(by_phase_model.items())},
        }


def http_post_json(body: dict, timeout: int = 240, *, url: str = MAGPIE_URL, auth: str = MAGPIE_AUTH) -> tuple[int, dict | None]:
    m_low = str(body.get("model") or "").lower()
    if "embedding" in m_low:
        raise RuntimeError(f"Zero-embedding policy violated: {body.get('model')!r}")
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": auth},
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


def call_cached_llm_impl(
    cache_path: Path,
    body: dict,
    *,
    ledger: AblationLedger,
    stats: collections.Counter | None = None,
    validator: Callable[[str], str | None] | None = None,
    readonly_fallbacks: tuple[Path, ...] = (),
    tries: int = 5,
    timeout: int = 240,
) -> dict:
    """Read-through cached OpenAI-compatible LLM caller with pre-dispatch ledger reservation."""

    def _bump(key: str) -> None:
        if stats is not None:
            stats[key] += 1

    def _is_valid_rec(rec: dict) -> bool:
        c_txt = (rec.get("content") or "").strip()
        if not c_txt:
            return False
        if not rec.get("valid", True):
            return False
        if validator is not None and validator(c_txt) is not None:
            return False
        return True

    if cache_path.exists():
        try:
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
            if _is_valid_rec(rec):
                _bump("local_cache_hit")
                return rec
        except Exception:  # noqa: BLE001
            pass

    for fb in readonly_fallbacks:
        if fb.exists():
            try:
                rec = json.loads(fb.read_text(encoding="utf-8"))
                if _is_valid_rec(rec):
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(fb, cache_path)
                    _bump("readonly_readthrough_hit")
                    return rec
            except Exception:  # noqa: BLE001
                continue

    model = str(body["model"])
    last_err = ""
    for attempt in range(tries):
        row = ledger.reserve(body)
        status, env = http_post_json(body, timeout=timeout)
        ledger.settle(row, status, env if isinstance(env, dict) else None)
        _bump("paid_api_call")

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            resp_model = str(env.get("model") or "")
            if model == GPT4O_JUDGE and not resp_model.endswith(GPT4O_SUFFIX):
                raise RuntimeError(f"Judge model substitution detected: requested {model!r}, got {resp_model!r}")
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
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                return rec
        else:
            last_err = f"http_{status}:{(env or {}).get('error', '')[:200]}"
            if status in (400, 401, 402, 403, 404):
                raise RuntimeError(f"Fatal HTTP error on {model}: {last_err}")

        time.sleep(min(30.0, 2.0 ** (attempt + 1)) + random.random())

    raise RuntimeError(f"LLM call failed after {tries} attempts ({model}): {last_err}")


def make_glm_reader_body(messages: list[dict], max_tokens: int = 16384) -> dict:
    return {
        "model": GLM,
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled"},
        "reasoning_effort": "max",
        "messages": messages,
        "response_format": {"type": "json_object"},
    }


_CONV_CACHE: dict[str, dict[str, dict]] = {}
_CONV_LOCK = threading.Lock()


def load_beam_convs(scale: str, cids: list[str] | tuple[str, ...]) -> list[dict]:
    with _CONV_LOCK:
        if scale not in _CONV_CACHE:
            rows = json.loads(BEAM_DATA_PATHS[scale].read_text(encoding="utf-8"))
            _CONV_CACHE[scale] = {str(r["conversation_id"]): r for r in rows}
        by_id = _CONV_CACHE[scale]
    return [by_id[str(c)] for c in cids]


def load_beam_diary(scale: str, cid: str) -> dict:
    return json.loads((DIARY_DIRS[scale] / f"conv_{cid}.json").read_text(encoding="utf-8"))


def chk_score_json(c: str) -> str | None:
    try:
        o = BJ.parse_json_loose(c)
        if isinstance(o, dict) and "score" in o:
            float(o["score"])
            return None
        return "no_score"
    except Exception:  # noqa: BLE001
        return "bad_json"


def judge_nugget_100k(
    rubric_item: str,
    ans: str,
    *,
    cache_dir: Path,
    readonly_dirs: tuple[Path, ...],
    ledger: AblationLedger,
    stats: collections.Counter | None = None,
) -> float:
    prompt = BJ.UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
    h = BJ.sha256_hex(prompt)[:24]
    cp = cache_dir / "judge_beam" / "100k_official_nuggets" / f"{h}.json"
    fbs = tuple(d / f"{h}.json" for d in readonly_dirs)
    body = {
        "model": DS,
        "temperature": 0,
        "seed": 0,
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    rec = call_cached_llm_impl(cp, body, ledger=ledger, stats=stats, validator=chk_score_json, readonly_fallbacks=fbs)
    return float(BJ.parse_json_loose(rec["content"])["score"])


def judge_eq_100k(
    r_item: str,
    s_line: str,
    *,
    cache_dir: Path,
    readonly_dirs: tuple[Path, ...],
    ledger: AblationLedger,
    stats: collections.Counter | None = None,
) -> bool:
    if not s_line.strip():
        return False
    u = f"First snippet: {r_item}\nSecond snippet: {s_line}"
    h = BJ.sha256_hex(BJ.EQ_SYSTEM + "\n" + u)[:24]
    cp = cache_dir / "judge_beam" / "100k_official_eq" / f"{h}.json"
    fbs = tuple(d / f"{h}.json" for d in readonly_dirs)
    body = {
        "model": DS,
        "temperature": 0,
        "seed": 0,
        "max_tokens": 2048,
        "reasoning_effort": "low",
        "messages": [{"role": "system", "content": BJ.EQ_SYSTEM}, {"role": "user", "content": u}],
    }
    rec = call_cached_llm_impl(cp, body, ledger=ledger, stats=stats, validator=None, readonly_fallbacks=fbs)
    return "yes" in (rec.get("content") or "").lower()


def judge_nugget_scale(
    scale: str,
    rubric_item: str,
    ans: str,
    *,
    cache_dir: Path,
    readonly_scale_roots: tuple[Path, ...],
    ledger: AblationLedger,
    extra_scale_judge_dir: Path | None = None,
    stats: collections.Counter | None = None,
) -> float:
    prompt = BJ.UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
    h = BJ.sha256_hex(DS + "\n" + prompt)[:24]
    cp = cache_dir / "judge_beam" / f"judge_nuggets_ds_{scale}" / f"{h}.json"
    extra = (extra_scale_judge_dir / f"judge_nuggets_ds_{scale}" / f"{h}.json",) if extra_scale_judge_dir else ()
    fbs = extra + tuple(r / "judge_nuggets_ds" / scale / f"{h}.json" for r in readonly_scale_roots)
    body = {
        "model": DS,
        "temperature": 0,
        "seed": 0,
        "max_tokens": 8192,
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }
    rec = call_cached_llm_impl(cp, body, ledger=ledger, stats=stats, validator=chk_score_json, readonly_fallbacks=fbs)
    return max(0.0, min(1.0, float(BJ.parse_json_loose(rec["content"])["score"])))


def judge_eq_scale(
    scale: str,
    r_item: str,
    s_item: str,
    *,
    cache_dir: Path,
    readonly_scale_roots: tuple[Path, ...],
    ledger: AblationLedger,
    extra_scale_judge_dir: Path | None = None,
    stats: collections.Counter | None = None,
) -> bool:
    user_txt = f"First snippet: {r_item} \n\nSecond snippet: {s_item}"
    h = BJ.sha256_hex(DS + "\n" + BJ.EQ_SYSTEM + "\n" + user_txt)[:24]
    cp = cache_dir / "judge_beam" / f"judge_eo_ds_{scale}" / f"{h}.json"
    extra = (extra_scale_judge_dir / f"judge_eo_ds_{scale}" / f"{h}.json",) if extra_scale_judge_dir else ()
    fbs = extra + tuple(r / "judge_eo_ds" / scale / f"{h}.json" for r in readonly_scale_roots)
    body = {
        "model": DS,
        "temperature": 0,
        "seed": 0,
        "max_tokens": 2048,
        "reasoning_effort": "none",
        "messages": [{"role": "system", "content": BJ.EQ_SYSTEM}, {"role": "user", "content": user_txt}],
    }
    rec = call_cached_llm_impl(cp, body, ledger=ledger, stats=stats, validator=None, readonly_fallbacks=fbs)
    return "yes" in (rec.get("content") or "").strip().lower()


def score_probes_beam_impl(
    scale: str,
    probes: list[dict],
    answers: dict[str, str],
    *,
    cache_dir: Path,
    readonly_100k_nugget_dirs: tuple[Path, ...],
    readonly_100k_eq_dirs: tuple[Path, ...],
    readonly_scale_roots: tuple[Path, ...],
    ledger: AblationLedger,
    extra_scale_judge_dir: Path | None = None,
    stats: collections.Counter | None = None,
    workers: int = 12,
) -> dict[str, dict]:
    """Exact official BEAM + per-item rubric scorer (`catsco/deepseek-flash`, T=0) matching R50 & Watchdog."""
    assert scale in ("100k", "500k", "1m"), scale

    def _jn100(ri: str, a: str) -> float:
        return judge_nugget_100k(
            ri, a, cache_dir=cache_dir, readonly_dirs=readonly_100k_nugget_dirs, ledger=ledger, stats=stats
        )

    def _je100(ri: str, sl: str) -> bool:
        return judge_eq_100k(
            ri, sl, cache_dir=cache_dir, readonly_dirs=readonly_100k_eq_dirs, ledger=ledger, stats=stats
        )

    def _jns(sc: str, ri: str, a: str) -> float:
        return judge_nugget_scale(
            sc,
            ri,
            a,
            cache_dir=cache_dir,
            readonly_scale_roots=readonly_scale_roots,
            ledger=ledger,
            extra_scale_judge_dir=extra_scale_judge_dir,
            stats=stats,
        )

    def _jes(sc: str, ri: str, si: str) -> bool:
        return judge_eq_scale(
            sc,
            ri,
            si,
            cache_dir=cache_dir,
            readonly_scale_roots=readonly_scale_roots,
            ledger=ledger,
            extra_scale_judge_dir=extra_scale_judge_dir,
            stats=stats,
        )

    if scale == "100k":
        non_eo = [p for p in probes if p["category"] != "event_ordering"]
        eo = [p for p in probes if p["category"] == "event_ordering"]

        nugget_jobs = [(ri, answers[p["probe_id"]]) for p in non_eo for ri in p["rubric"]]
        eo_item_jobs = [(ri, answers[p["probe_id"]].strip()) for p in eo if answers[p["probe_id"]].strip() for ri in p["rubric"]]

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda j: _jn100(j[0], j[1]), nugget_jobs))
            list(ex.map(lambda j: _jns("100k", j[0], j[1]), eo_item_jobs))

        def _eval_eo_100k(p: dict) -> tuple[str, float, float]:
            pid = p["probe_id"]
            ans = answers[pid]
            rubric = list(p["rubric"])
            sys_list = ans.split("\n")
            used: set[int] = set()
            sys_canon: list[str] = []
            for s in sys_list:
                matched_idx = None
                for r_i, r in enumerate(rubric):
                    if r_i in used:
                        continue
                    if _je100(r, s):
                        matched_idx = r_i
                        break
                if matched_idx is not None:
                    sys_canon.append(rubric[matched_idx])
                    used.add(matched_idx)
                else:
                    sys_canon.append(s)
            union = list(dict.fromkeys(rubric + sys_canon))
            tie_rank = len(union) + 1
            ref_map = {it: i + 1 for i, it in enumerate(rubric)}
            sys_map = {it: i + 1 for i, it in enumerate(sys_canon)}
            tb = BJ.kendall_tau_b(
                [ref_map.get(u, tie_rank) for u in union],
                [sys_map.get(u, tie_rank) for u in union],
            )
            tau_norm = (tb + 1.0) / 2.0
            ans_s = ans.strip()
            item_sc = sum(_jns("100k", ri, ans_s) for ri in rubric) / len(rubric) if (ans_s and rubric) else 0.0
            return pid, tau_norm, item_sc

        eo_res: dict[str, tuple[float, float]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, workers)) as ex:
            for pid, tn, it_sc in ex.map(_eval_eo_100k, eo):
                eo_res[pid] = (tn, it_sc)

        rows: dict[str, dict] = {}
        for p in probes:
            pid = p["probe_id"]
            if p["category"] == "event_ordering":
                off_sc, item_sc = eo_res[pid]
            else:
                rubs = p["rubric"]
                off_sc = sum(_jn100(ri, answers[pid]) for ri in rubs) / len(rubs) if rubs else 0.0
                item_sc = off_sc
            rows[pid] = {
                "cat": p["category"],
                "cid": p["conv_id"],
                "off": round(float(off_sc), 6),
                "item": round(float(item_sc), 6),
            }
        return rows

    nugget_jobs_s: list[tuple[str, str]] = []
    eo_pairs_s: list[tuple[str, str]] = []
    seen_eo: set[tuple[str, str]] = set()
    for p in probes:
        pid = p["probe_id"]
        ans = (answers.get(pid) or "").strip()
        if ans:
            if p["rubric"]:
                for ri in p["rubric"]:
                    nugget_jobs_s.append((ri, ans))
            elif p["ideal_answer"]:
                nugget_jobs_s.append((str(p["ideal_answer"]), ans))
        if p["category"] == "event_ordering" and ans and len(p["rubric"]) >= 2:
            for s_item in ans.split("\n")[: max(14, len(p["rubric"]) + 4)]:
                for r_item in p["rubric"]:
                    pair = (r_item, s_item)
                    if pair not in seen_eo:
                        seen_eo.add(pair)
                        eo_pairs_s.append(pair)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        if nugget_jobs_s:
            list(ex.map(lambda j: _jns(scale, j[0], j[1]), nugget_jobs_s))
        if eo_pairs_s:
            list(ex.map(lambda xy: _jes(scale, xy[0], xy[1]), eo_pairs_s))

    def _eval_one_scale(p: dict) -> tuple[str, dict]:
        pid = p["probe_id"]
        ans = (answers.get(pid) or "").strip()
        rubs = p["rubric"]
        if not ans:
            rub_sc = 0.0
        elif rubs:
            rub_sc = sum(_jns(scale, ri, ans) for ri in rubs) / len(rubs)
        elif p["ideal_answer"]:
            rub_sc = _jns(scale, str(p["ideal_answer"]), ans)
        else:
            rub_sc = 0.0

        if p["category"] == "event_ordering":
            ref_list = list(rubs)
            sys_list = ans.split("\n")
            if len(ref_list) < 2 or not ans:
                off_sc = 0.0
            else:
                used_ref: set[int] = set()
                sys_canon: list[str] = []
                for s_it in sys_list:
                    matched_idx = None
                    for r_i, r_it in enumerate(ref_list):
                        if r_i in used_ref:
                            continue
                        if _jes(scale, r_it, s_it):
                            matched_idx = r_i
                            break
                    if matched_idx is not None:
                        sys_canon.append(ref_list[matched_idx])
                        used_ref.add(matched_idx)
                    else:
                        sys_canon.append(s_it)
                union = list(dict.fromkeys(ref_list + sys_canon))
                tie_rank = len(union) + 1
                ref_map = {it: i + 1 for i, it in enumerate(ref_list)}
                sys_map = {it: i + 1 for i, it in enumerate(sys_canon)}
                tb = BJ.kendall_tau_b(
                    [ref_map.get(u, tie_rank) for u in union],
                    [sys_map.get(u, tie_rank) for u in union],
                )
                off_sc = (tb + 1.0) / 2.0
        else:
            off_sc = rub_sc

        return pid, {
            "cat": p["category"],
            "cid": p["conv_id"],
            "off": round(float(off_sc), 6),
            "item": round(float(rub_sc), 6),
        }

    out_rows: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for pid, row in ex.map(_eval_one_scale, probes):
            out_rows[pid] = row
    return out_rows


def pool_beam_rows(by_scale: dict[str, dict[str, dict]]) -> dict[str, dict]:
    pooled: dict[str, dict] = {}
    for scale in ("100k", "500k", "1m"):
        for pid, r in by_scale[scale].items():
            pooled[f"{scale}:{pid}"] = {**r, "scale": scale, "cluster_id": f"{scale}:c{r['cid']}"}
    return pooled


def paired_beam_bootstrap(
    arm_rows: dict[str, dict],
    base_rows: dict[str, dict],
    key: str,
    B: int = 10_000,
    seed: int = 0,
) -> dict:
    """Paired conversation-cluster + category-stratified probe bootstrap 95% CIs (B=10,000)."""

    def _comp_diff(pairs: list[tuple[str, float]]) -> float:
        by: dict[str, list[float]] = collections.defaultdict(list)
        for cat, d in pairs:
            by[cat].append(d)
        return 100.0 * sum(sum(v) / len(v) for v in by.values()) / len(by)

    pc: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    bycat: dict[str, list[float]] = collections.defaultdict(list)
    diffs: list[float] = []
    for pid in sorted(arm_rows.keys()):
        r = arm_rows[pid]
        d = float(r[key]) - float(base_rows[pid][key])
        diffs.append(d)
        ck = str(r.get("cluster_id") or r["cid"])
        pc[ck].append((r["cat"], d))
        bycat[r["cat"]].append(d)

    point = _comp_diff([x for c in pc for x in pc[c]])
    rng = random.Random(seed)
    cl_boot: list[float] = []
    pr_boot: list[float] = []
    clusters = list(pc.keys())
    for _ in range(B):
        cl_boot.append(_comp_diff([x for c in (rng.choice(clusters) for _ in clusters) for x in pc[c]]))
        pr_boot.append(_comp_diff([(cat, rng.choice(v)) for cat, v in bycat.items() for _ in v]))

    cl_boot.sort()
    pr_boot.sort()
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    return {
        "diff_pp": round(point, 2),
        "cluster_ci95_pp": [round(cl_boot[int(0.025 * B)], 2), round(cl_boot[int(0.975 * B - 1e-9)], 2)],
        "probe_ci95_pp": [round(pr_boot[int(0.025 * B)], 2), round(pr_boot[int(0.975 * B - 1e-9)], 2)],
        "wins": wins,
        "losses": losses,
        "ties": len(diffs) - wins - losses,
        "n_probes": len(diffs),
        "n_clusters": len(clusters),
    }
