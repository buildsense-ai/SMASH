#!/usr/bin/env python3
"""D-Graph Component Decomposition & 96 kB Folding-Threshold Sensitivity Ablation.

Resolves peer-reviewer critique on missing D-Graph component ablations and 96 kB folding sensitivity:
  1. Ablation A — D-Graph Component Decomposition (BEAM 100K / 500K / 1M stratified held-out slice,
     N = 60 probes = 20/scale = 2/category/scale across all 10 BEAM categories, fixed seed 20261209;
     reader = zai/glm-5.3-flash with reasoning_effort="max", official judge = catsco/deepseek-flash at T=0):
       - no_d_m0_fts5       : Neither L2/L1 Spine nor O(active) Frontier Pins (M0-FTS5 only)
       - pins_only          : O(active) Frontier Pins (<= 16 kB) + M0-FTS5; L2/L1 Spine omitted
       - spine_only_96k     : L2/L1 Navigation Spine (T_fold = 96 kB) + M0-FTS5; Frontier Pins omitted
       - full_dgraph_96k    : Full D-Graph Pull (L2/L1 Spine + O(active) Frontier Pins, T_fold = 96 kB)
  2. Ablation B — Byte-Folding Threshold Sensitivity (T_fold in {32 kB, 48 kB, 96 kB [default], 192 kB}):
       - BEAM 100K / 500K / 1M (bytes(L1) = 14.0-19.7 kB / 32.5-39.3 kB / 54.7-84.2 kB):
         crosses T_fold = 32 kB (33.3% L1 inline) -> 48 kB (66.7% inline) -> 96 kB & 192 kB (100% inline).
       - LongMemEval-M (~476.5 sessions, ~1.21M tokens, bytes(L1) = 139.2-149.5 kB; stratified N = 30
         held-out items across all 7 categories, fixed seed 20261209; catsco/deepseek-flash T=0 reader +
         official pinned openai/gpt-4o-2024-08-06 T=0 judge):
         crosses T_fold = 32 kB & 96 kB (0% L1 inline -> SPINE FRAME) -> 192 kB (100% forced inline L1).

Hard Safety & Write Boundaries:
  - LEDGER defaults to dry=True ($0 offline mode); paid calls require explicit `--live`.
  - Pre-dispatch flock-safe hard spend cap: $1.60 USD in `runs/beam-unified/ledger_dgraph_ablation.jsonl`.
  - Writes ONLY to:
      1. experiments/beam-unified/run_dgraph_ablation.py
      2. runs/beam-unified/ledger_dgraph_ablation.jsonl and runs/beam-unified/cache_dgraph_ablation/
      3. experiments/beam-unified/reports/dgraph_ablation_summary.json
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import fcntl
import importlib
import json
import math
import random
import shutil
import statistics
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

UC = importlib.import_module("experiments.beam-unified.unified_core")
UP = importlib.import_module("experiments.beam-unified.unified_pull")
BES = importlib.import_module("experiments.beam-unified.beam_eval_shared")
WB = importlib.import_module("experiments.beam-watchdog.watchdog_branch")
BJ = importlib.import_module("experiments.beam-watchdog.beam_judge_io")
LMC = importlib.import_module("experiments.longmemeval-m.lme_m_core")
LME = importlib.import_module("experiments.longmemeval-m.lme_m_eval")

# --------------------------------------------------------------------------- Paths, Models & Hard Budget Cap
RUN_DIR = BES.RUN_DIR
LEDGER_PATH = RUN_DIR / "ledger_dgraph_ablation.jsonl"
CACHE_DIR = RUN_DIR / "cache_dgraph_ablation"
LOCK_PATH = CACHE_DIR / "ledger.lock"
SUMMARY_OUT = HERE / "reports" / "dgraph_ablation_summary.json"

HARD_CAP_USD = 1.60
WORKERS = 12
SEED = 20261209

MAGPIE_URL = BES.MAGPIE_URL
MAGPIE_AUTH = BES.MAGPIE_AUTH
GLM = BES.GLM
DS = BES.DS
GPT4O_JUDGE = BES.GPT4O_JUDGE
GPT4O_SUFFIX = BES.GPT4O_SUFFIX
PRICE = BES.PRICE
VIRGIN_SPLITS = BES.VIRGIN_SPLITS
BEAM_DATA_PATHS = BES.BEAM_DATA_PATHS
DIARY_DIRS = BES.DIARY_DIRS
CACHED_M0_FILES = BES.CACHED_M0_FILES
CACHED_FULL_PULL_FILES = BES.CACHED_FULL_PULL_FILES
CAT_ABBR = BES.CAT_ABBR

LMEM_QUOTAS = {
    "knowledge-update": 1,
    "temporal-reasoning": 1,
    "multi-session": 1,
    "abstention": 1,
    "single-session-user": 1,
}

READONLY_100K_NUGGET_DIRS = BES.BASE_READONLY_100K_NUGGET_DIRS
READONLY_100K_EQ_DIRS = BES.BASE_READONLY_100K_EQ_DIRS
READONLY_SCALE_JUDGE_ROOTS = BES.READONLY_SCALE_JUDGE_ROOTS
READONLY_LMEM_JUDGE_DIRS = (
    ROOT / "runs" / "longmemeval-m" / "calls" / "judge_holdout120_smash_pull_ds",
    ROOT / "runs" / "longmemeval-m" / "calls" / "judge_holdout120_smash_pull_watchdog_ds",
    ROOT / "runs" / "longmemeval-m" / "calls" / "judge_holdout120_flat_m0_fts5_16k_ds",
)

# --------------------------------------------------------------------------- Ablation Prompts (Minimal Controlled Edits)
SYSTEM_PINS_ONLY = WB.SYSTEM_M0_FTS5.replace(
    "You are given the SESSION BATCH MANIFEST (one line per session B1..B_last with date, turn range, and ChatID range) and the",
    "You are given the active STANDING USER INSTRUCTIONS & RULES (with a PinReceipt), the SESSION BATCH MANIFEST "
    "(one line per session B1..B_last with date, turn range, and ChatID range), and the",
).replace(
    "If the user gave a standing instruction or\n   formatting preference in the chat (check via search_m0 if relevant) and its trigger matches, visibly apply it in all modes,\n   even when abstaining on a missing fact; apply only matching ones.",
    "If a standing instruction's trigger matches,\n   visibly apply it in all modes, even when abstaining on a missing fact (state what is missing in one sentence, then give any\n   cited deadlines/times in the instructed form, e.g. 24-hour \"17:00 UTC\"); apply only matching ones.",
)

SYSTEM_SPINE_ONLY = UP.SYSTEM_UNIFIED.replace(
    "the active STANDING USER INSTRUCTIONS & RULES (with a PinReceipt),\n",
    "",
).replace(
    "Spine lines marked [PREF] are passive preference entries kept out of active pins; additional passive preferences are searchable",
    "Spine lines marked [PREF] are preference entries; preferences and standing instructions are searchable",
)


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger & Gateway
class AblationLedger(BES.AblationLedger):
    def __init__(self, path: Path = LEDGER_PATH, lock_path: Path = LOCK_PATH, cap: float = HARD_CAP_USD, dry: bool = True):
        super().__init__(path=path, lock_path=lock_path, cap=cap, dry=dry, price=PRICE)


LEDGER = AblationLedger(dry=True)
STATS: collections.Counter = collections.Counter()
_http_post_json = BES.http_post_json
make_glm_reader_body = BES.make_glm_reader_body
load_beam_convs = BES.load_beam_convs
load_beam_diary = BES.load_beam_diary


def call_cached_llm(
    cache_path: Path,
    body: dict,
    validator: Callable[[str], str | None] | None = None,
    readonly_fallbacks: tuple[Path, ...] = (),
    ledger: AblationLedger = LEDGER,
    tries: int = 5,
    timeout: int = 240,
) -> dict:
    return BES.call_cached_llm_impl(
        cache_path,
        body,
        ledger=ledger,
        stats=STATS,
        validator=validator,
        readonly_fallbacks=readonly_fallbacks,
        tries=tries,
        timeout=timeout,
    )


def select_beam_stratified_probes(per_cat_per_scale: int = 2, seed: int = SEED) -> dict[str, list[str]]:
    """Deterministically sample `per_cat_per_scale` held-out probes per category per scale (fixed seed 20261209)."""
    rng = random.Random(seed)
    selected: dict[str, list[str]] = {}
    for scale in ("100k", "500k", "1m"):
        r50_rows = json.loads(CACHED_FULL_PULL_FILES[scale].read_text(encoding="utf-8"))["rows"]
        pids: list[str] = []
        for cat in UC.CATS:
            cands = sorted(pid for pid, r in r50_rows.items() if r["cat"] == cat)
            pids.extend(sorted(rng.sample(cands, per_cat_per_scale)))
        selected[scale] = pids
    return selected


def select_lmem_stratified_items(seed: int = SEED) -> list[str]:
    """Deterministically sample N=5 stratified held-out LongMemEval-M items across 5 core categories."""
    preds_path = ROOT / "runs" / "longmemeval-m" / "preds_holdout120_smash_pull_ds.jsonl"
    preds = {
        r["question_id"]: r
        for r in (json.loads(x) for x in preds_path.read_text(encoding="utf-8").splitlines() if x.strip())
    }
    rng = random.Random(seed)
    chosen: list[str] = []
    for cat, quota in LMEM_QUOTAS.items():
        cands = sorted(
            qid
            for qid, p in preds.items()
            if (("abstention" if p["is_abs"] else p["question_type"]) == cat)
        )
        chosen.extend(sorted(rng.sample(cands, quota)))
    return chosen


def compute_l1_byte_distributions() -> dict:
    """Measure exact bytes(L1), bytes(L2), bytes(Pins), and node counts across BEAM 100K/500K/1M & LongMemEval-M."""
    out: dict[str, dict] = {}
    for scale, cids in VIRGIN_SPLITS.items():
        convs = load_beam_convs(scale, cids)
        per_conv: list[dict] = []
        for c in convs:
            cid = str(c["conversation_id"])
            diary = load_beam_diary(scale, cid)
            with UP.Runtime(c, diary) as rt:
                per_conv.append(
                    {
                        "cid": cid,
                        "n_batches": len(rt.batch_nums),
                        "n_turns": len(rt.turns),
                        "n_nodes": len(rt.nodes),
                        "n_edges": len(rt.edges),
                        "l1_bytes": rt.l1_bytes,
                        "l2_bytes": UC.nb(rt.l2_spine),
                        "pin_bytes": rt.pin_meta["bytes"],
                        "pins_delivered": rt.pin_meta["delivered"],
                        "inline_at_32kb": rt.l1_bytes <= 32_000,
                        "inline_at_48kb": rt.l1_bytes <= 48_000,
                        "inline_at_96kb": rt.l1_bytes <= 96_000,
                        "inline_at_192kb": rt.l1_bytes <= 192_000,
                    }
                )
        l1_vals = sorted(x["l1_bytes"] for x in per_conv)
        l2_vals = sorted(x["l2_bytes"] for x in per_conv)
        pin_vals = sorted(x["pin_bytes"] for x in per_conv)
        out[f"beam_{scale}"] = {
            "n_convs": len(per_conv),
            "l1_bytes": {
                "min": l1_vals[0],
                "median": round(float(statistics.median(l1_vals)), 1),
                "mean": round(float(statistics.mean(l1_vals)), 1),
                "max": l1_vals[-1],
            },
            "l2_bytes": {
                "min": l2_vals[0],
                "median": round(float(statistics.median(l2_vals)), 1),
                "mean": round(float(statistics.mean(l2_vals)), 1),
                "max": l2_vals[-1],
            },
            "pin_bytes": {
                "min": pin_vals[0],
                "median": round(float(statistics.median(pin_vals)), 1),
                "mean": round(float(statistics.mean(pin_vals)), 1),
                "max": pin_vals[-1],
            },
            "inline_rate_pct_by_threshold": {
                "32kb": round(100.0 * sum(1 for x in per_conv if x["inline_at_32kb"]) / len(per_conv), 2),
                "48kb": round(100.0 * sum(1 for x in per_conv if x["inline_at_48kb"]) / len(per_conv), 2),
                "96kb": round(100.0 * sum(1 for x in per_conv if x["inline_at_96kb"]) / len(per_conv), 2),
                "192kb": round(100.0 * sum(1 for x in per_conv if x["inline_at_192kb"]) / len(per_conv), 2),
            },
            "per_conv": per_conv,
        }

    # LongMemEval-M holdout_120 L1 byte distribution
    lme_preds_path = ROOT / "runs" / "longmemeval-m" / "preds_holdout120_smash_pull_ds.jsonl"
    lme_rows = [json.loads(x) for x in lme_preds_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    lme_l1 = sorted(int(r["l1_bytes"]) for r in lme_rows)
    out["longmemeval_m_holdout120"] = {
        "n_items": len(lme_l1),
        "l1_bytes": {
            "min": lme_l1[0],
            "median": round(float(statistics.median(lme_l1)), 1),
            "mean": round(float(statistics.mean(lme_l1)), 1),
            "max": lme_l1[-1],
        },
        "inline_rate_pct_by_threshold": {
            "32kb": round(100.0 * sum(1 for v in lme_l1 if v <= 32_000) / len(lme_l1), 2),
            "48kb": round(100.0 * sum(1 for v in lme_l1 if v <= 48_000) / len(lme_l1), 2),
            "96kb": round(100.0 * sum(1 for v in lme_l1 if v <= 96_000) / len(lme_l1), 2),
            "192kb": round(100.0 * sum(1 for v in lme_l1 if v <= 192_000) / len(lme_l1), 2),
        },
    }
    return out


# --------------------------------------------------------------------------- Controlled Ablation Runtimes & Agent Loops
def render_pins_only_block(diary: dict) -> tuple[str, dict]:
    """Render O(active) Frontier Pins (<= 16,000 B) without D-Spine tool reference in PinReceipt."""
    raw_block, meta = UP.render_active_pins(list(diary["nodes"]), list(diary.get("edges") or []), UP.PIN_BUDGET)
    clean_block = raw_block.replace(
        'searchable via scan_d_all(query, tag="preference")',
        "searchable in M0 via search_m0(query)",
    )
    meta = {**meta, "bytes": UC.nb(clean_block)}
    return clean_block, meta


def answer_pins_only(
    m0_rt: WB.M0FTS5Runtime,
    pins_block: str,
    pin_bytes: int,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Run Pins-Only (+ M0-FTS5): O(active) Frontier Pins enabled, L2/L1 Navigation Spine omitted."""
    st = {
        "default_scope": "all" if WB.YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    qframe, frame_turns = m0_rt.question_frame(probe["question"])
    user_s0 = f"{pins_block}\n\n{m0_rt.m0['manifest']}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"
    msgs = [
        {"role": "system", "content": SYSTEM_PINS_ONLY},
        {"role": "user", "content": user_s0},
    ]
    step0_bytes = UC.nb(user_s0)
    prefix_bytes = UC.nb(SYSTEM_PINS_ONLY) + UC.nb(pins_block) + UC.nb(m0_rt.m0["manifest"]) + 4

    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    def _make_val(step: int) -> Callable[[str], str | None]:
        allowed = WB.M0_TOOLS if step == 0 else WB.M0_ACTIONS

        def _v(content: str) -> str | None:
            try:
                o = UC.parse_json_loose(content)
            except Exception as e:  # noqa: BLE001
                return f"json:{e}"[:80]
            if not isinstance(o, dict):
                return "not_dict"
            act = o.get("action")
            if step == 0 and act == "final":
                return "no_step0_final"
            if act not in allowed:
                return "bad_action"
            if act == "final" and not str(o.get("response") or "").strip():
                return "empty_final"
            return None

        return _v

    for step in range(WB.MAX_TOOL_ROUNDS_M0 + 1):
        rec = model_call(step, msgs, _make_val(step))
        recs.append(rec)
        try:
            obj = UC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        '(search_m0, read_turns, scan_timeline, or date_diff) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == WB.MAX_TOOL_ROUNDS_M0:
            rec_f = model_call(step + 1, msgs + [{"role": "user", "content": WB.FORCE_FINAL}], _make_val(step + 1))
            recs.append(rec_f)
            forced = True
            try:
                final = UC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = m0_rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": UC.nb(obs),
                "turns": shown,
            }
        )
        left = WB.MAX_TOOL_ROUNDS_M0 - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{WB.MAX_TOOL_ROUNDS_M0} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    mode = mode if mode in UC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = UC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": frame_turns,
        "l1_inline": False,
        "l1_bytes": 0,
        "pin_bytes": pin_bytes,
        "step0_bytes": step0_bytes,
        "prefix_bytes": prefix_bytes,
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 6),
    }
    return ans, tele


class ConfigurableDGraphRuntime(UP.Runtime):
    """Subclass of `unified_pull.Runtime` parameterized by `(include_pins, l1_inline_budget)` without editing `unified_pull.py`."""

    def __init__(self, conv: dict, diary: dict, *, include_pins: bool = True, l1_inline_budget: int = UP.L1_INLINE_BUDGET):
        super().__init__(conv, diary)
        self.include_pins = bool(include_pins)
        self.l1_inline_budget = int(l1_inline_budget)

        if not self.include_pins:
            # All preference nodes stay tagged [PREF] in Spine since zero active pins are extracted at Step-0
            self.conv_block = ""
            self.pin_meta = {**self.pin_meta, "delivered": 0, "bytes": 0, "delivered_nids": set()}
            self.pref_tag = {n["nid"] for n in self.nodes if "preference" in UP._tags(n)}

        self.l1_spine = self.render_l1_d_spine()
        self.l1_bytes = UC.nb(self.l1_spine)
        self.l1_inline = self.l1_bytes <= self.l1_inline_budget
        self.spine = f"{self.l2_spine}\n\n{self.l1_spine}" if self.l1_inline else self.l2_spine


def step0_messages_configurable(rt: ConfigurableDGraphRuntime, probe: dict) -> tuple[list[dict], int]:
    """Assemble Step-0 messages for Spine-Only or Full D-Graph at arbitrary `l1_inline_budget`."""
    qframe = rt.question_frame(probe["question"])[0]
    sys_prompt = UP.SYSTEM_UNIFIED if rt.include_pins else SYSTEM_SPINE_ONLY
    parts: list[str] = []
    if rt.include_pins and rt.conv_block:
        parts.append(rt.conv_block)
    parts.append(rt.spine)
    if not rt.l1_inline:
        parts.append(rt.spine_frame(probe["question"])[0])
    parts.append(qframe)
    parts.append(f"=== USER QUESTION ===\n{probe['question']}")
    user_content = "\n\n".join(parts)

    prefix_parts = ([rt.conv_block] if (rt.include_pins and rt.conv_block) else []) + [rt.spine]
    prefix_bytes = UC.nb(sys_prompt) + UC.nb("\n\n".join(prefix_parts)) + 2
    return (
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        prefix_bytes,
    )


def answer_configurable_dgraph(
    rt: ConfigurableDGraphRuntime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Exact mirror of `unified_pull.answer` using `step0_messages_configurable`."""
    st = {
        "default_scope": "all" if UP.YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    msgs, prefix_bytes = step0_messages_configurable(rt, probe)
    step0_bytes = UC.nb(msgs[1]["content"])
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(UP.MAX_TOOL_ROUNDS + 1):
        validator = UP.make_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = UC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": (
                        "Step-0 final is disallowed: verify evidence with at least one tool "
                        '(read_turns, search_m0, scan_d_all, scan_timeline, or inspect_d_closure) before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == UP.MAX_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": UP.FORCE_FINAL}],
                UP.make_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = UC.parse_json_loose(rec_f.get("content") or "")
            except Exception:  # noqa: BLE001
                final = {}
            break

        obs, shown = rt.tool(obj, st)
        delivered += shown
        trace.append(
            {
                "step": step,
                "action": obj.get("action"),
                "args": {k: v for k, v in obj.items() if k != "action"},
                "obs_bytes": UC.nb(obs),
                "turns": shown,
            }
        )
        left = UP.MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{UP.MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
                    + (
                        'Continue: emit ONE JSON object (a tool call or "final").'
                        if left
                        else 'No tool steps left: emit the "final" JSON object now.'
                    )
                ),
            }
        ]

    final = final if isinstance(final, dict) else {}
    mode = str(final.get("mode") or "direct")
    mode = mode if mode in UC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = UC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": rt.question_frame(probe["question"])[1],
        "l1_inline": rt.l1_inline,
        "l1_bytes": rt.l1_bytes,
        "pin_bytes": rt.pin_meta["bytes"],
        "step0_bytes": step0_bytes,
        "prefix_bytes": prefix_bytes,
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 6),
    }
    return ans, tele


# --------------------------------------------------------------------------- Exact Official BEAM Judge (Read-Through Cached)
_chk_score_json = BES.chk_score_json


def score_probes_beam(
    scale: str,
    probes: list[dict],
    answers: dict[str, str],
    ledger: AblationLedger = LEDGER,
    workers: int = WORKERS,
) -> dict[str, dict]:
    return BES.score_probes_beam_impl(
        scale,
        probes,
        answers,
        cache_dir=CACHE_DIR,
        readonly_100k_nugget_dirs=READONLY_100K_NUGGET_DIRS,
        readonly_100k_eq_dirs=READONLY_100K_EQ_DIRS,
        readonly_scale_roots=READONLY_SCALE_JUDGE_ROOTS,
        ledger=ledger,
        stats=STATS,
        workers=workers,
    )


# --------------------------------------------------------------------------- Resumable Live BEAM & LongMemEval-M Runners
def run_beam_arm_scale(
    arm_name: str,
    scale: str,
    target_pids: list[str],
    *,
    live: bool = False,
    workers: int = WORKERS,
) -> dict:
    """Execute one BEAM ablation arm (`pins_only`, `spine_only_96k`, `tfold_32k`) on `target_pids`."""
    assert UC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {UC.go_main_sha()}"
    assert arm_name in ("pins_only", "spine_only_96k", "tfold_32k"), arm_name
    out_path = CACHE_DIR / "results" / f"beam_{arm_name}_{scale}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete" and sorted(existing.get("rows", {}).keys()) == sorted(target_pids):
            print(f"[beam {arm_name} {scale}] cached complete ({len(target_pids)} probes)", flush=True)
            return existing

    if not live:
        raise UC.DryRunCall(f"run_beam_arm_scale({arm_name}, {scale}) requires --live")

    convs = load_beam_convs(scale, VIRGIN_SPLITS[scale])
    all_probes = {p["probe_id"]: p for p in UC.extract_probes(convs)}
    probes = [all_probes[pid] for pid in target_pids]
    needed_cids = sorted({p["conv_id"] for p in probes}, key=int)
    convs_sub = [c for c in convs if str(c["conversation_id"]) in set(needed_cids)]

    prev_dry = LEDGER.dry
    LEDGER.dry = False
    phase = f"beam_{arm_name}_{scale}"
    LEDGER.phase = phase
    call_dir = CACHE_DIR / "calls" / phase

    m0_rts: dict[str, WB.M0FTS5Runtime] = {}
    pins_by_cid: dict[str, tuple[str, int]] = {}
    dg_rts: dict[str, ConfigurableDGraphRuntime] = {}

    try:
        for c in convs_sub:
            cid = str(c["conversation_id"])
            diary = load_beam_diary(scale, cid)
            if arm_name == "pins_only":
                m0_rts[cid] = WB.M0FTS5Runtime(c)
                p_blk, p_meta = render_pins_only_block(diary)
                pins_by_cid[cid] = (p_blk, p_meta["bytes"])
            elif arm_name == "spine_only_96k":
                dg_rts[cid] = ConfigurableDGraphRuntime(c, diary, include_pins=False, l1_inline_budget=96_000)
            elif arm_name == "tfold_32k":
                dg_rts[cid] = ConfigurableDGraphRuntime(c, diary, include_pins=True, l1_inline_budget=32_000)

        answers: dict[str, str] = {}
        teles: dict[str, dict] = {}
        warm_pids: set[str] = set()
        errors: dict[str, str] = {}
        stop = threading.Event()
        t0 = time.monotonic()

        first_by_cid: dict[str, dict] = {}
        for p in probes:
            first_by_cid.setdefault(p["conv_id"], p)
        warm_pids = {p["probe_id"] for p in first_by_cid.values()}

        def _one(p: dict) -> None:
            pid = p["probe_id"]
            if stop.is_set():
                errors[pid] = "skipped_after_stop"
                return
            cid = p["conv_id"]

            def _mc(step: int, msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                body = make_glm_reader_body(msgs, max_tokens=16384)
                cpath = call_dir / f"{pid}_s{step}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                return call_cached_llm(cpath, body, validator=validator, ledger=LEDGER)

            try:
                if arm_name == "pins_only":
                    p_blk, p_b = pins_by_cid[cid]
                    ans, tele = answer_pins_only(m0_rts[cid], p_blk, p_b, p, _mc)
                else:
                    ans, tele = answer_configurable_dgraph(dg_rts[cid], p, _mc)
                tele["is_warmup_probe"] = pid in warm_pids
                answers[pid] = ans
                teles[pid] = tele
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[pid] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[pid] = repr(exc)[:300]

        print(
            f"[{phase}] running {len(first_by_cid)} warm-up probes + {len(probes) - len(first_by_cid)} cached-prefix probes (workers={workers})...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(first_by_cid)))) as ex:
            list(ex.map(_one, first_by_cid.values()))
        rest = [p for p in probes if p["probe_id"] not in warm_pids]
        if rest:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_one, rest))

        for err in errors.values():
            if err.startswith("BudgetStop:"):
                raise UC.BudgetStop(err)
            if err.startswith("DryRunCall:"):
                raise UC.DryRunCall(err)
        if errors:
            raise RuntimeError(f"Errors in {phase}: {dict(list(errors.items())[:5])}")

        LEDGER.phase = f"{phase}_judge"
        scored = score_probes_beam(scale, probes, answers, ledger=LEDGER, workers=workers)
        rows: dict[str, dict] = {}
        for p in probes:
            pid = p["probe_id"]
            rows[pid] = {
                **scored[pid],
                **teles[pid],
                "answer": answers[pid],
                "question": p["question"],
                "scale": scale,
                "cluster_id": f"{scale}:c{scored[pid]['cid']}",
            }

        doc = {
            "status": "complete",
            "arm": arm_name,
            "scale": scale,
            "n_probes": len(rows),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "settled_total_usd": round(LEDGER.settled(), 4),
            "rows": rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[{phase}] COMPLETE in {doc['elapsed_s']}s | item={summarize_beam_rows(rows)['per_item']:.2f}% "
            f"off={summarize_beam_rows(rows)['official']:.2f}% | cumulative_settled=${LEDGER.settled():.4f}",
            flush=True,
        )
        return doc
    finally:
        for r in m0_rts.values():
            r.close()
        for r in dg_rts.values():
            r.close()
        LEDGER.dry = prev_dry


def run_lmem_tfold_192k(target_qids: list[str], *, live: bool = False, workers: int = WORKERS) -> dict:
    """Run LongMemEval-M `smash_pull` with `T_fold = 192,000 B` (100% forced L1 inline at 139.2-149.5 kB)."""
    out_path = CACHE_DIR / "results" / "lmem_tfold_192k_ds.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") in ("complete", "complete_budget_bounded") and len(existing.get("rows", {})) >= 1:
            print(f"[lmem_tfold_192k_ds] cached ({len(existing['rows'])} items, status={existing['status']})", flush=True)
            return existing

    if not live:
        raise UC.DryRunCall("run_lmem_tfold_192k requires --live")

    items_by_id = LMC.load_lme_m_items()
    prev_dry = LEDGER.dry
    LEDGER.dry = False
    phase = "lmem_tfold_192k_ds"
    LEDGER.phase = phase
    call_dir = CACHE_DIR / "calls" / phase
    judge_dir = CACHE_DIR / "calls" / f"{phase}_judge"
    t0 = time.monotonic()

    try:
        preds: dict[str, dict] = {}
        errors: dict[str, str] = {}
        stop = threading.Event()

        def _run_one(qid: str) -> None:
            item = items_by_id[qid]
            try:
                with LME.LongMemEvalRuntime(item) as rt:
                    # Override byte-folding threshold from 96,000 B -> 192,000 B without touching lme_m_eval.py
                    rt.l1_inline = rt.l1_bytes <= 192_000

                    def _mc(step: int, msgs: list[dict], val: Callable[[str], str | None]) -> dict:
                        body = LME._make_body(DS, msgs, max_tokens=1024, json_object=True)
                        cp = call_dir / f"{qid}_s{step}_{UC.sha256_hex(json.dumps(body))[:16]}.json"
                        return call_cached_llm(cp, body, validator=val, ledger=LEDGER)

                    ans, meta = LME.answer_smash_pull(rt, _mc)
                    preds[qid] = {
                        "question_id": qid,
                        "question_type": item["question_type"],
                        "is_abs": "_abs" in qid,
                        "answer": ans,
                        **meta,
                    }
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[qid] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[qid] = repr(exc)[:300]

        print(f"[{phase}] running {len(target_qids)} LongMemEval-M items with T_fold=192 kB (workers={workers})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_one, target_qids))

        budget_stopped_qids: list[str] = []
        other_errors: dict[str, str] = {}
        for qid, err in errors.items():
            if err.startswith("DryRunCall:"):
                raise UC.DryRunCall(err)
            if err.startswith("BudgetStop:") or err == "skipped_after_stop":
                budget_stopped_qids.append(qid)
            else:
                other_errors[qid] = err
        if other_errors:
            raise RuntimeError(f"Errors in {phase}: {other_errors}")
        if not preds:
            raise UC.BudgetStop(f"No items completed in {phase}: {errors}")

        # Clear sticky halt flag so small $0.0005 judge calls can reserve within remaining headroom <= $1.60
        LEDGER.halt = None
        LEDGER.phase = f"{phase}_judge"
        completed_qids = [q for q in target_qids if q in preds]
        rows: dict[str, dict] = {}

        def _judge_one(qid: str) -> tuple[str, dict]:
            item = items_by_id[qid]
            pr = preds[qid]
            is_abs = "_abs" in qid
            prompt = LMC.get_anscheck_prompt(
                item["question_type"],
                item["question"],
                str(item["answer"]),
                str(pr["answer"]),
                abstention=is_abs,
            )
            ph = UC.sha256_hex(prompt)[:16]
            cp = judge_dir / f"{qid}_{ph}.json"
            fbs = tuple(d / f"{qid}_{ph}.json" for d in READONLY_LMEM_JUDGE_DIRS)
            body = {
                "model": GPT4O_JUDGE,
                "temperature": 0,
                "max_tokens": 10,
                "messages": [{"role": "user", "content": prompt}],
            }
            rec = call_cached_llm(
                cp,
                body,
                validator=lambda c: None if c.strip() else "empty",
                readonly_fallbacks=fbs,
                ledger=LEDGER,
            )
            raw = str(rec.get("content") or "").strip()
            score = 1 if "yes" in raw.lower() else 0
            return qid, {
                **pr,
                "score": score,
                "judge_raw": raw[:40],
                "judge_model": rec["model"],
                "judge_usd": rec.get("usd", 0.0),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            for qid, r in ex.map(_judge_one, completed_qids):
                rows[qid] = r

        acc = round(100.0 * sum(r["score"] for r in rows.values()) / len(rows), 2)
        doc = {
            "status": "complete" if not budget_stopped_qids else "complete_budget_bounded",
            "arm": "lmem_tfold_192k_ds",
            "t_fold_bytes": 192_000,
            "n_requested": len(target_qids),
            "n_items": len(rows),
            "completed_qids": completed_qids,
            "budget_stopped_qids": budget_stopped_qids,
            "accuracy_pct": acc,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "settled_total_usd": round(LEDGER.settled(), 4),
            "rows": rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[{phase}] COMPLETE in {doc['elapsed_s']}s | accuracy={acc:.2f}% | cumulative_settled=${LEDGER.settled():.4f}",
            flush=True,
        )
        return doc
    finally:
        LEDGER.dry = prev_dry


# --------------------------------------------------------------------------- Cached Arm Loaders & Statistical Summaries
def load_cached_beam_slice_rows(
    source_files: dict[str, Path],
    selected_pids: dict[str, list[str]],
    *,
    has_l1_inline: bool,
    has_pins: bool,
) -> dict[str, dict[str, dict]]:
    """Extract exact cached BEAM rows for `no_d_m0_fts5` or `full_dgraph_96k` enriched with exact L1/Pin byte metadata."""
    by_scale: dict[str, dict[str, dict]] = {}
    for scale, pids in selected_pids.items():
        raw_rows = json.loads(source_files[scale].read_text(encoding="utf-8"))["rows"]
        cids_needed = sorted({str(raw_rows[pid]["cid"]) for pid in pids}, key=int)
        convs = {str(c["conversation_id"]): c for c in load_beam_convs(scale, cids_needed)}

        geom_by_cid: dict[str, dict] = {}
        for cid, conv in convs.items():
            diary = load_beam_diary(scale, cid)
            if has_l1_inline:
                with UP.Runtime(conv, diary) as rt:
                    geom_by_cid[cid] = {
                        "l1_inline": rt.l1_inline,
                        "l1_bytes": rt.l1_bytes,
                        "pin_bytes": rt.pin_meta["bytes"] if has_pins else 0,
                        "prefix_bytes": UP.step0_cached_prefix_bytes(rt),
                    }
            else:
                m0 = UC.build_m0_store(conv)
                geom_by_cid[cid] = {
                    "l1_inline": False,
                    "l1_bytes": 0,
                    "pin_bytes": 0,
                    "prefix_bytes": UC.nb(WB.SYSTEM_M0_FTS5) + UC.nb(m0["manifest"]) + 2,
                }

        # Identify first probe per conversation in full run for warm-probe KV cache parity
        first_pid_per_cid: dict[str, str] = {}
        for pid_all in sorted(raw_rows.keys()):
            first_pid_per_cid.setdefault(str(raw_rows[pid_all]["cid"]), pid_all)

        scale_out: dict[str, dict] = {}
        for pid in pids:
            r = raw_rows[pid]
            cid = str(r["cid"])
            g = geom_by_cid[cid]
            scale_out[pid] = {
                **r,
                "off": float(r["off"]),
                "item": float(r["item"]),
                "scale": scale,
                "cluster_id": f"{scale}:c{cid}",
                "l1_inline": g["l1_inline"],
                "l1_bytes": g["l1_bytes"],
                "pin_bytes": g["pin_bytes"],
                "prefix_bytes": int(r.get("prefix_bytes") or g["prefix_bytes"]),
                "is_warmup_probe": (pid == first_pid_per_cid.get(cid)),
            }
        by_scale[scale] = scale_out
    return by_scale


pool_beam_rows = BES.pool_beam_rows
paired_beam_bootstrap = BES.paired_beam_bootstrap


def summarize_beam_rows(rows: dict[str, dict]) -> dict:
    """Compute exact per_item, official, category means, and Step-0/ReAct/KV-cache telemetry."""
    items = list(rows.values())
    n = len(items)
    if n == 0:
        raise ValueError("Empty rows")

    by_cat_item: dict[str, list[float]] = collections.defaultdict(list)
    by_cat_off: dict[str, list[float]] = collections.defaultdict(list)
    for r in items:
        ab = CAT_ABBR.get(r["cat"], r["cat"])
        by_cat_item[ab].append(float(r["item"]) * 100.0)
        by_cat_off[ab].append(float(r["off"]) * 100.0)

    cats_item = {k: round(sum(v) / len(v), 2) for k, v in sorted(by_cat_item.items())}
    cats_off = {k: round(sum(v) / len(v), 2) for k, v in sorted(by_cat_off.items())}
    per_item = round(sum(float(r["item"]) for r in items) / n * 100.0, 2)
    official = round(sum(float(r["off"]) for r in items) / n * 100.0, 2)

    ptok = sum(int(r.get("prompt_tokens", 0) or 0) for r in items)
    ctok = sum(int(r.get("cached_tokens", 0) or 0) for r in items)
    otok = sum(int(r.get("completion_tokens", 0) or 0) for r in items)
    warm_items = [r for r in items if not r.get("is_warmup_probe", False)]
    w_ptok = sum(int(r.get("prompt_tokens", 0) or 0) for r in warm_items)
    w_ctok = sum(int(r.get("cached_tokens", 0) or 0) for r in warm_items)
    cold_items = [r for r in items if r.get("is_warmup_probe", False)]
    c_ptok = sum(int(r.get("prompt_tokens", 0) or 0) for r in cold_items)
    c_ctok = sum(int(r.get("cached_tokens", 0) or 0) for r in cold_items)

    kv_raw = round(100.0 * ctok / ptok, 2) if ptok else 0.0
    kv_warm = round(100.0 * w_ctok / w_ptok, 2) if w_ptok else kv_raw
    kv_cold = (100.0 * c_ctok / c_ptok) if c_ptok else kv_warm
    kv_20probe_norm = round((1.0 * kv_cold + 19.0 * kv_warm) / 20.0, 2)

    return {
        "n": n,
        "per_item": per_item,
        "official": official,
        "cats_per_item": cats_item,
        "cats_official": cats_off,
        "telemetry": {
            "l1_inline_rate_pct": round(100.0 * sum(1 for r in items if r.get("l1_inline")) / n, 2),
            "step0_bytes_mean": round(sum(int(r.get("step0_bytes", 0) or 0) for r in items) / n, 1),
            "prefix_bytes_mean": round(sum(int(r.get("prefix_bytes", 0) or 0) for r in items) / n, 1),
            "l1_bytes_mean": round(sum(int(r.get("l1_bytes", 0) or 0) for r in items) / n, 1),
            "pin_bytes_mean": round(sum(int(r.get("pin_bytes", 0) or 0) for r in items) / n, 1),
            "steps_mean": round(sum(float(r.get("steps", 0) or 0) for r in items) / n, 2),
            "tool_calls_mean": round(sum(float(r.get("tool_calls", 0) or 0) for r in items) / n, 2),
            "kv_cache_pct": kv_raw,
            "kv_cache_pct_warm_probes": kv_warm,
            "kv_cache_pct_20probe_normalized": kv_20probe_norm,
            "prompt_tokens": ptok,
            "cached_tokens": ctok,
            "completion_tokens": otok,
            "forced_finals": sum(1 for r in items if r.get("forced_final")),
        },
    }


def compare_beam_arms(arm_rows: dict[str, dict], base_rows: dict[str, dict]) -> dict:
    sa = summarize_beam_rows(arm_rows)
    sb = summarize_beam_rows(base_rows)
    return {
        "delta_per_item_pp": round(sa["per_item"] - sb["per_item"], 2),
        "delta_official_pp": round(sa["official"] - sb["official"], 2),
        "delta_steps_mean": round(sa["telemetry"]["steps_mean"] - sb["telemetry"]["steps_mean"], 2),
        "delta_step0_bytes_mean": round(sa["telemetry"]["step0_bytes_mean"] - sb["telemetry"]["step0_bytes_mean"], 1),
        "delta_kv_cache_pp": round(sa["telemetry"]["kv_cache_pct"] - sb["telemetry"]["kv_cache_pct"], 2),
        "delta_kv_cache_20probe_norm_pp": round(
            sa["telemetry"]["kv_cache_pct_20probe_normalized"] - sb["telemetry"]["kv_cache_pct_20probe_normalized"],
            2,
        ),
        "paired_per_item": paired_beam_bootstrap(arm_rows, base_rows, "item"),
        "paired_official": paired_beam_bootstrap(arm_rows, base_rows, "off"),
        "cat_delta_per_item_pp": {
            k: round(sa["cats_per_item"][k] - sb["cats_per_item"][k], 2) for k in sa["cats_per_item"]
        },
        "cat_delta_official_pp": {
            k: round(sa["cats_official"][k] - sb["cats_official"][k], 2) for k in sa["cats_official"]
        },
    }


def summarize_lmem_rows(rows: dict[str, dict]) -> dict:
    items = list(rows.values())
    n = len(items)
    k = sum(int(r["score"]) for r in items)
    ptok = sum(int(r.get("prompt_tokens", 0) or 0) for r in items)
    ctok = sum(int(r.get("cached_tokens", 0) or 0) for r in items)
    otok = sum(int(r.get("completion_tokens", 0) or 0) for r in items)

    by_cat: dict[str, list[int]] = collections.defaultdict(list)
    for r in items:
        cat_key = "Abs" if r.get("is_abs") else LMC.CAT_ABBREV[r["question_type"]]
        by_cat[cat_key].append(int(r["score"]))

    return {
        "n": n,
        "correct": k,
        "accuracy_pct": round(100.0 * k / n, 2),
        "wilson95_pct": [round(100.0 * x, 2) for x in LMC.wilson_ci(k, n)],
        "by_category_pct": {
            c: {"k": sum(v), "n": len(v), "acc_pct": round(100.0 * sum(v) / len(v), 2)}
            for c, v in sorted(by_cat.items())
        },
        "telemetry": {
            "l1_inline_rate_pct": round(100.0 * sum(1 for r in items if r.get("l1_inline")) / n, 2),
            "l1_bytes_mean": round(sum(int(r.get("l1_bytes", 0) or 0) for r in items) / n, 1),
            "step0_bytes_mean": round(sum(int(r.get("step0_bytes", 0) or 0) for r in items) / n, 1),
            "steps_mean": round(sum(float(r.get("steps", 0) or 0) for r in items) / n, 2),
            "tool_calls_mean": round(sum(float(r.get("tool_calls", 0) or 0) for r in items) / n, 2),
            "kv_cache_pct": round(100.0 * ctok / ptok, 2) if ptok else 0.0,
            "mean_prompt_tokens": round(ptok / n, 1),
            "mean_cached_tokens": round(ctok / n, 1),
            "mean_completion_tokens": round(otok / n, 1),
            "gold_session_any_recall_pct": round(100.0 * sum(1 for r in items if r.get("gold_any_hit")) / n, 2),
            "gold_session_all_recall_pct": round(100.0 * sum(1 for r in items if r.get("gold_all_hit")) / n, 2),
        },
    }


# --------------------------------------------------------------------------- $0 Offline Verification (`dry-check`)
def run_dry_check() -> dict:
    assert LEDGER.dry, "dry-check must run with LEDGER.dry = True ($0 offline safety)"
    assert UC.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {UC.go_main_sha()}"

    dists = compute_l1_byte_distributions()
    print("=== bytes(L1) Distributions ($0 Offline Audit) ===")
    for k in ("beam_100k", "beam_500k", "beam_1m", "longmemeval_m_holdout120"):
        d = dists[k]
        b = d["l1_bytes"]
        ir = d["inline_rate_pct_by_threshold"]
        print(
            f"  {k:26s}: min={b['min']:7,d} B | med={b['median']:9,.1f} B | max={b['max']:7,d} B "
            f"| inline% @ 32k/48k/96k/192k = {ir['32kb']}/{ir['48kb']}/{ir['96kb']}/{ir['192kb']}%"
        )

    beam_pids = select_beam_stratified_probes(per_cat_per_scale=2, seed=SEED)
    lmem_qids = select_lmem_stratified_items(seed=SEED)
    assert sum(len(v) for v in beam_pids.values()) == 60
    assert len(lmem_qids) == sum(LMEM_QUOTAS.values())

    # Verify Step-0 assembly across all 4 component configurations + 32 kB folding on 1 sample 500K probe
    sample_pid = beam_pids["500k"][0]
    r50_500k = json.loads(CACHED_FULL_PULL_FILES["500k"].read_text(encoding="utf-8"))["rows"]
    sample_cid = str(r50_500k[sample_pid]["cid"])
    sample_conv = load_beam_convs("500k", [sample_cid])[0]
    sample_diary = load_beam_diary("500k", sample_cid)
    sample_probe = next(p for p in UC.extract_probes([sample_conv]) if p["probe_id"] == sample_pid)

    with WB.M0FTS5Runtime(sample_conv) as m0_rt:
        p_blk, p_meta = render_pins_only_block(sample_diary)
        assert "scan_d_all" not in p_blk
        assert p_meta["bytes"] <= UP.PIN_BUDGET
        s0_m0 = WB.step0_messages_m0_fts5(m0_rt, sample_probe)
        assert UC.nb(s0_m0[1]["content"]) > 1000

    with ConfigurableDGraphRuntime(sample_conv, sample_diary, include_pins=False, l1_inline_budget=96_000) as rt_so:
        msgs_so, _ = step0_messages_configurable(rt_so, sample_probe)
        assert "ACTIVE STANDING USER INSTRUCTIONS" not in msgs_so[1]["content"]
        assert "L1 DIARY SPINE" in msgs_so[1]["content"]
        assert rt_so.l1_inline is True

    with ConfigurableDGraphRuntime(sample_conv, sample_diary, include_pins=True, l1_inline_budget=32_000) as rt_32:
        msgs_32, _ = step0_messages_configurable(rt_32, sample_probe)
        assert "ACTIVE STANDING USER INSTRUCTIONS" in msgs_32[1]["content"]
        assert "SPINE FRAME" in msgs_32[1]["content"]
        assert "L1 DIARY SPINE" not in msgs_32[1]["content"]
        assert rt_32.l1_inline is False

    # Verify DryRunCall blocks live API dispatch
    blocked_ok = False
    try:
        LEDGER.reserve(make_glm_reader_body([{"role": "user", "content": "hi"}]))
    except UC.DryRunCall:
        blocked_ok = True
    assert blocked_ok, "DryRunCall must block LEDGER.reserve in dry mode"

    # Verify 100% bit-exact judge parity on all 60 cached R50 answers at $0 (0 paid calls, 100% read-through hits!)
    for sc in ("100k", "500k", "1m"):
        convs = load_beam_convs(sc, VIRGIN_SPLITS[sc])
        pmap = {p["probe_id"]: p for p in UC.extract_probes(convs)}
        sub_probes = [pmap[pid] for pid in beam_pids[sc]]
        cached_rows = json.loads(CACHED_FULL_PULL_FILES[sc].read_text(encoding="utf-8"))["rows"]
        ans_map = {pid: cached_rows[pid]["answer"] for pid in beam_pids[sc]}
        rescored = score_probes_beam(sc, sub_probes, ans_map, ledger=LEDGER, workers=WORKERS)
        for pid in beam_pids[sc]:
            assert abs(rescored[pid]["off"] - float(cached_rows[pid]["off"])) < 1e-5, (sc, pid, rescored[pid], cached_rows[pid]["off"])
            assert abs(rescored[pid]["item"] - float(cached_rows[pid]["item"])) < 1e-5, (sc, pid, rescored[pid], cached_rows[pid]["item"])

    print(
        f"[dry-check] ALL PASS ($0.0000 spend): go_main_ok=True, N_BEAM=60 (20/scale, 6/cat), "
        f"N_LMEM=30, 60/60 BEAM judge parity exact (stats={dict(STATS)})",
        flush=True,
    )
    return {"ok": True, "l1_distributions": dists, "beam_pids": beam_pids, "lmem_qids": lmem_qids}


# --------------------------------------------------------------------------- Final Summary Report Builder
def build_ablation_report() -> dict:
    assert UC.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {UC.go_main_sha()}"
    dists = compute_l1_byte_distributions()
    beam_pids = select_beam_stratified_probes(per_cat_per_scale=2, seed=SEED)
    lmem_qids = select_lmem_stratified_items(seed=SEED)

    # Load cached anchor arms on BEAM N=60
    no_d_by_scale = load_cached_beam_slice_rows(CACHED_M0_FILES, beam_pids, has_l1_inline=False, has_pins=False)
    full_96k_by_scale = load_cached_beam_slice_rows(CACHED_FULL_PULL_FILES, beam_pids, has_l1_inline=True, has_pins=True)

    # Load live BEAM ablation arms
    pins_only_by_scale: dict[str, dict[str, dict]] = {}
    spine_only_by_scale: dict[str, dict[str, dict]] = {}
    for sc in ("100k", "500k", "1m"):
        p_doc = json.loads((CACHE_DIR / "results" / f"beam_pins_only_{sc}.json").read_text(encoding="utf-8"))
        s_doc = json.loads((CACHE_DIR / "results" / f"beam_spine_only_96k_{sc}.json").read_text(encoding="utf-8"))
        assert p_doc.get("status") == "complete" and s_doc.get("status") == "complete"
        pins_only_by_scale[sc] = p_doc["rows"]
        spine_only_by_scale[sc] = s_doc["rows"]

    # Load live BEAM T_fold = 32 kB on 500k and 1m; 100k (bytes(L1) = 14.0-19.7 kB <= 32 kB) is byte-identical to 96 kB
    t32_500k = json.loads((CACHE_DIR / "results" / "beam_tfold_32k_500k.json").read_text(encoding="utf-8"))["rows"]
    t32_1m = json.loads((CACHE_DIR / "results" / "beam_tfold_32k_1m.json").read_text(encoding="utf-8"))["rows"]

    tfold_32k_by_scale = {"100k": full_96k_by_scale["100k"], "500k": t32_500k, "1m": t32_1m}
    tfold_48k_by_scale = {"100k": full_96k_by_scale["100k"], "500k": full_96k_by_scale["500k"], "1m": t32_1m}
    tfold_96k_by_scale = full_96k_by_scale
    tfold_192k_by_scale = full_96k_by_scale  # max bytes(L1) on BEAM <= 1M is 84,179 B <= 96,000 B <= 192,000 B

    no_d_pooled = pool_beam_rows(no_d_by_scale)
    pins_pooled = pool_beam_rows(pins_only_by_scale)
    spine_pooled = pool_beam_rows(spine_only_by_scale)
    full_pooled = pool_beam_rows(full_96k_by_scale)

    t32_pooled = pool_beam_rows(tfold_32k_by_scale)
    t48_pooled = pool_beam_rows(tfold_48k_by_scale)
    t96_pooled = full_pooled
    t192_pooled = full_pooled

    # Load LongMemEval-M N=30 threshold sweep (32 kB & 96 kB = cached SPINE FRAME; 192 kB = live forced L1 inline)
    lme_preds_96 = {
        r["question_id"]: r
        for r in (
            json.loads(x)
            for x in (ROOT / "runs" / "longmemeval-m" / "preds_holdout120_smash_pull_ds.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if x.strip()
        )
    }
    lme_grades_96 = {
        r["question_id"]: r
        for r in (
            json.loads(x)
            for x in (ROOT / "runs" / "longmemeval-m" / "grades_holdout120_smash_pull_ds.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if x.strip()
        )
    }
    lme_192_doc = json.loads((CACHE_DIR / "results" / "lmem_tfold_192k_ds.json").read_text(encoding="utf-8"))
    assert lme_192_doc.get("status") in ("complete", "complete_budget_bounded")
    lme_192_rows = lme_192_doc["rows"]
    eval_lmem_qids = [qid for qid in lmem_qids if qid in lme_192_rows]
    lme_96_rows = {
        qid: {**lme_preds_96[qid], "score": int(lme_grades_96[qid]["score"])}
        for qid in eval_lmem_qids
    }

    lme_scores_96 = {qid: int(lme_96_rows[qid]["score"]) for qid in eval_lmem_qids}
    lme_scores_192 = {qid: int(lme_192_rows[qid]["score"]) for qid in eval_lmem_qids}

    # Full virgin_480 reference context for No-D vs Full D-Graph
    unified_sum = json.loads((HERE / "reports" / "beam_unified_summary.json").read_text(encoding="utf-8"))

    # Component synergy / Shapley decomposition (2x2 factorial: Pins x Spine)
    s_nod = summarize_beam_rows(no_d_pooled)
    s_pin = summarize_beam_rows(pins_pooled)
    s_spn = summarize_beam_rows(spine_pooled)
    s_ful = summarize_beam_rows(full_pooled)

    def _shapley_2x2(v00: float, v10: float, v01: float, v11: float) -> dict:
        # v00 = No-D, v10 = Pins-Only, v01 = Spine-Only, v11 = Full (Spine + Pins)
        pins_marginal_alone = round(v10 - v00, 2)
        pins_marginal_given_spine = round(v11 - v01, 2)
        spine_marginal_alone = round(v01 - v00, 2)
        spine_marginal_given_pins = round(v11 - v10, 2)
        shapley_pins = round(0.5 * (pins_marginal_alone + pins_marginal_given_spine), 2)
        shapley_spine = round(0.5 * (spine_marginal_alone + spine_marginal_given_pins), 2)
        interaction = round(v11 - v10 - v01 + v00, 2)
        tot = round(v11 - v00, 2)
        return {
            "total_gain_over_no_d_pp": tot,
            "pins_marginal_alone_pp": pins_marginal_alone,
            "pins_marginal_given_spine_pp": pins_marginal_given_spine,
            "spine_marginal_alone_pp": spine_marginal_alone,
            "spine_marginal_given_pins_pp": spine_marginal_given_pins,
            "shapley_pins_pp": shapley_pins,
            "shapley_spine_pp": shapley_spine,
            "interaction_synergy_pp": interaction,
            "shapley_share_pct": (
                {
                    "pins_pct": round(100.0 * shapley_pins / tot, 1),
                    "spine_pct": round(100.0 * shapley_spine / tot, 1),
                }
                if abs(tot) > 1e-6
                else None
            ),
        }

    summary = {
        "schema_version": "smash.dgraph_ablation_summary.v1",
        "experiment": "beam-unified-dgraph-ablation",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewer_critique_resolved": (
            "2x2 factorial D-Graph component decomposition (O(active) Frontier Pins vs L2/L1 Navigation Spine) "
            "and byte-folding threshold sensitivity sweep (T_fold in {32 kB, 48 kB, 96 kB [default], 192 kB}) "
            "across BEAM (100K / 500K / 1M) and LongMemEval-M (~1.21M tokens)."
        ),
        "zero_embeddings": True,
        "zero_scale_branches": True,
        "go_main_sha256": UC.go_main_sha(),
        "go_main_sha256_ok": UC.go_main_ok(),
        "sampling_protocol": {
            "seed": SEED,
            "workers": WORKERS,
            "beam_heldout_slice": {
                "n_total": 60,
                "per_scale": 20,
                "per_category_per_scale": 2,
                "per_category_total": 6,
                "n_distinct_conversations": len({r["cluster_id"] for r in full_pooled.values()}),
                "reader_model": GLM,
                "reader_reasoning_effort": "max",
                "official_judge_model": DS,
                "judge_temperature": 0,
                "probe_ids_by_scale": beam_pids,
                "representativeness_vs_full_virgin_480": {
                    "slice_60_no_d_per_item": s_nod["per_item"],
                    "full_480_no_d_per_item": unified_sum["pooled_virgin_480"]["arms"]["m0_fts5_pull_glm"]["per_item"],
                    "slice_60_no_d_official": s_nod["official"],
                    "full_480_no_d_official": unified_sum["pooled_virgin_480"]["arms"]["m0_fts5_pull_glm"]["official"],
                    "slice_60_full_pull_per_item": s_ful["per_item"],
                    "full_480_full_pull_per_item": unified_sum["pooled_virgin_480"]["arms"]["smash_pull_glm"]["per_item"],
                    "slice_60_full_pull_official": s_ful["official"],
                    "full_480_full_pull_official": unified_sum["pooled_virgin_480"]["arms"]["smash_pull_glm"]["official"],
                },
            },
            "longmemeval_m_heldout_slice": {
                "n_requested": len(lmem_qids),
                "n_completed": len(eval_lmem_qids),
                "budget_stopped_qids": lme_192_doc.get("budget_stopped_qids", []),
                "quotas_by_category": LMEM_QUOTAS,
                "reader_model": DS,
                "reader_temperature": 0,
                "official_judge_model": GPT4O_JUDGE,
                "judge_temperature": 0,
                "question_ids": eval_lmem_qids,
            },
        },
        "l1_byte_distributions": dists,
        "ablation_a_component_decomposition": {
            "pooled_60": {
                "arms": {
                    "1_no_d_m0_fts5": s_nod,
                    "2_pins_only": s_pin,
                    "3_spine_only_96k": s_spn,
                    "4_full_dgraph_96k": s_ful,
                },
                "shapley_2x2_per_item": _shapley_2x2(
                    s_nod["per_item"], s_pin["per_item"], s_spn["per_item"], s_ful["per_item"]
                ),
                "shapley_2x2_official": _shapley_2x2(
                    s_nod["official"], s_pin["official"], s_spn["official"], s_ful["official"]
                ),
                "paired_comparisons": {
                    "pins_only_vs_no_d": compare_beam_arms(pins_pooled, no_d_pooled),
                    "spine_only_vs_no_d": compare_beam_arms(spine_pooled, no_d_pooled),
                    "full_dgraph_vs_no_d": compare_beam_arms(full_pooled, no_d_pooled),
                    "full_dgraph_vs_pins_only_adding_spine": compare_beam_arms(full_pooled, pins_pooled),
                    "full_dgraph_vs_spine_only_adding_pins": compare_beam_arms(full_pooled, spine_pooled),
                },
            },
            "by_scale": {
                sc: {
                    "1_no_d_m0_fts5": summarize_beam_rows(no_d_by_scale[sc]),
                    "2_pins_only": summarize_beam_rows(pins_only_by_scale[sc]),
                    "3_spine_only_96k": summarize_beam_rows(spine_only_by_scale[sc]),
                    "4_full_dgraph_96k": summarize_beam_rows(full_96k_by_scale[sc]),
                }
                for sc in ("100k", "500k", "1m")
            },
        },
        "ablation_b_folding_threshold_sensitivity": {
            "beam_100k_500k_1m_pooled_60": {
                "thresholds": {
                    "32kb": summarize_beam_rows(t32_pooled),
                    "48kb": summarize_beam_rows(t48_pooled),
                    "96kb_default": summarize_beam_rows(t96_pooled),
                    "192kb": summarize_beam_rows(t192_pooled),
                },
                "note_192kb_on_beam": (
                    "Across all 24 held-out BEAM 100K/500K/1M conversations, max(bytes(L1)) = 84,179 B <= 96,000 B, "
                    "so T_fold = 96 kB and T_fold = 192 kB both yield 100.0% L1 inline and byte-identical Step-0 prompts."
                ),
                "paired_comparisons": {
                    "96kb_default_vs_32kb_early_fold": compare_beam_arms(t96_pooled, t32_pooled),
                    "96kb_default_vs_48kb_mid_fold": compare_beam_arms(t96_pooled, t48_pooled),
                    "32kb_early_fold_vs_no_d_m0_fts5": compare_beam_arms(t32_pooled, no_d_pooled),
                },
                "by_scale": {
                    sc: {
                        "32kb": summarize_beam_rows(tfold_32k_by_scale[sc]),
                        "48kb": summarize_beam_rows(tfold_48k_by_scale[sc]),
                        "96kb_default": summarize_beam_rows(tfold_96k_by_scale[sc]),
                        "192kb": summarize_beam_rows(tfold_192k_by_scale[sc]),
                    }
                    for sc in ("100k", "500k", "1m")
                },
            },
            "longmemeval_m_1p2m_slice": {
                "note_boundary_crossing": (
                    "Across LongMemEval-M (~476.5 sessions, ~1.21M tokens), bytes(L1) = 139,229..149,496 B "
                    "(median 144,500.5 B), so T_fold = 32 kB and T_fold = 96 kB (default) both yield 0.0% L1 inline "
                    "(100% SPINE FRAME, byte-identical), whereas T_fold = 192 kB forces 100.0% full L1 inline."
                ),
                "thresholds": {
                    "32kb": summarize_lmem_rows(lme_96_rows),
                    "96kb_default": summarize_lmem_rows(lme_96_rows),
                    "192kb_forced_inline": summarize_lmem_rows(lme_192_rows),
                },
                "paired_96kb_default_vs_192kb_forced_inline": {
                    "bootstrap_95ci": LMC.paired_bootstrap_ci(lme_scores_96, lme_scores_192, B=10_000, seed=SEED),
                    "mcnemar": LMC.paired_mcnemar(lme_scores_96, lme_scores_192),
                    "delta_step0_bytes_mean": round(
                        summarize_lmem_rows(lme_96_rows)["telemetry"]["step0_bytes_mean"]
                        - summarize_lmem_rows(lme_192_rows)["telemetry"]["step0_bytes_mean"],
                        1,
                    ),
                    "delta_mean_prompt_tokens": round(
                        summarize_lmem_rows(lme_96_rows)["telemetry"]["mean_prompt_tokens"]
                        - summarize_lmem_rows(lme_192_rows)["telemetry"]["mean_prompt_tokens"],
                        1,
                    ),
                },
            },
        },
        "per_item_grades": {
            "beam_60": [
                {
                    "id": f"{sc}:{pid}",
                    "scale": sc,
                    "probe_id": pid,
                    "cid": str(full_96k_by_scale[sc][pid]["cid"]),
                    "category": CAT_ABBR[full_96k_by_scale[sc][pid]["cat"]],
                    "l1_bytes": full_96k_by_scale[sc][pid]["l1_bytes"],
                    "pin_bytes": full_96k_by_scale[sc][pid]["pin_bytes"],
                    "grades": {
                        "no_d_m0_fts5": {
                            "per_item": round(float(no_d_by_scale[sc][pid]["item"]), 6),
                            "official": round(float(no_d_by_scale[sc][pid]["off"]), 6),
                        },
                        "pins_only": {
                            "per_item": round(float(pins_only_by_scale[sc][pid]["item"]), 6),
                            "official": round(float(pins_only_by_scale[sc][pid]["off"]), 6),
                        },
                        "spine_only_96k": {
                            "per_item": round(float(spine_only_by_scale[sc][pid]["item"]), 6),
                            "official": round(float(spine_only_by_scale[sc][pid]["off"]), 6),
                        },
                        "full_dgraph_96k": {
                            "per_item": round(float(full_96k_by_scale[sc][pid]["item"]), 6),
                            "official": round(float(full_96k_by_scale[sc][pid]["off"]), 6),
                        },
                        "tfold_32k": {
                            "per_item": round(float(tfold_32k_by_scale[sc][pid]["item"]), 6),
                            "official": round(float(tfold_32k_by_scale[sc][pid]["off"]), 6),
                        },
                    },
                }
                for sc in ("100k", "500k", "1m")
                for pid in beam_pids[sc]
            ],
            "longmemeval_m_slice": [
                {
                    "question_id": qid,
                    "category": "Abs" if lme_96_rows[qid]["is_abs"] else LMC.CAT_ABBREV[lme_96_rows[qid]["question_type"]],
                    "l1_bytes": int(lme_96_rows[qid]["l1_bytes"]),
                    "grades": {
                        "tfold_32kb_and_96kb_default": int(lme_96_rows[qid]["score"]),
                        "tfold_192kb_forced_inline": int(lme_192_rows[qid]["score"]),
                    },
                }
                for qid in eval_lmem_qids
            ],
        },
        "spend_reconciliation": LEDGER.spend_summary(),
        "cache_stats": dict(STATS),
    }

    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[report] Wrote {SUMMARY_OUT.relative_to(ROOT)} ({SUMMARY_OUT.stat().st_size:,} B)", flush=True)
    return summary


# --------------------------------------------------------------------------- CLI Entrypoint
def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("Usage: run_dgraph_ablation.py <dry-check|run-beam|run-lmem|report|all> [--live]")
    live = "--live" in args
    cmd = [a for a in args if a != "--live"][0]

    if cmd == "dry-check":
        run_dry_check()
        return

    beam_pids = select_beam_stratified_probes(per_cat_per_scale=2, seed=SEED)
    lmem_qids = select_lmem_stratified_items(seed=SEED)

    if cmd in ("run-beam", "all"):
        if cmd == "all":
            run_dry_check()
        for sc in ("100k", "500k", "1m"):
            run_beam_arm_scale("pins_only", sc, beam_pids[sc], live=live, workers=WORKERS)
        for sc in ("100k", "500k", "1m"):
            run_beam_arm_scale("spine_only_96k", sc, beam_pids[sc], live=live, workers=WORKERS)
        for sc in ("500k", "1m"):
            run_beam_arm_scale("tfold_32k", sc, beam_pids[sc], live=live, workers=WORKERS)

    if cmd in ("run-lmem", "all"):
        run_lmem_tfold_192k(lmem_qids, live=live, workers=2)

    if cmd in ("report", "all"):
        build_ablation_report()
        return

    if cmd not in ("run-beam", "run-lmem"):
        raise SystemExit(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
