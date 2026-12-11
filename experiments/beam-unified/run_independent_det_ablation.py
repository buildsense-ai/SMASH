#!/usr/bin/env python3
"""P1-1: Independent, Zero-Overlap 2x2 Component Ablation of $0-Write Deterministic D_det
on Brand-New Unseen BEAM-500K and BEAM-1M Conversations.

Evaluates all 4 cells of the $0-write Deterministic D_det 2x2 factorial (`T_fold = 96,000 B`,
`$0.00` write-time LLM, `0` embeddings, `0` scale branches) on 12 untouched conversations
(6 in BEAM-500K + 6 in BEAM-1M = 240 candidate unseen probes, stratified N = 60 sampled at
seed = 20261210: 30/scale, 3/category/scale, 5/conversation) with 100% programmatic disjointness
from `dev` (1..10), `VIRGIN_SPLITS` (480-probe main table), `500k_13conv_pool_r50_260`, and the
prior 60-probe `dgraph_ablation_summary.json` slice:

  1. `1_no_d_m0_fts5`        : Multi-step M0 SQLite FTS5 loop only (flat B1..B_last manifest;
                               neither deterministic pins nor deterministic L2/L1 spine).
  2. `2_det_pins_only`       : $0 deterministic standing-instruction/preference/update frontier
                               pins (<= 16 kB) + multi-step M0 FTS5 (`SYSTEM_PINS_ONLY`);
                               deterministic L2/L1 spine omitted.
  3. `3_det_spine_only_96k`  : $0 deterministic L2/L1 navigation spine (`T_fold = 96,000 B`,
                               100% inline L1 on 500K/1M) + multi-step M0 FTS5
                               (`SYSTEM_SPINE_ONLY`); frontier pins omitted.
  4. `4_full_det_dgraph_96k` : Full $0 deterministic D_det (deterministic frontier pins <= 16 kB +
                               deterministic L2/L1 spine at `T_fold = 96,000 B` + multi-step M0
                               FTS5, `SYSTEM_UNIFIED`).

Hard Safety & Write Boundaries:
  - LEDGER defaults to dry=True ($0 offline mode); paid calls require explicit `--live`.
  - Pre-dispatch flock-safe hard spend cap: $4.05 USD in `runs/beam-unified/ledger_indep_det_ablation.jsonl`
    (accommodating $1.1040 locked status=599 unknown reservations while keeping actual settled spend <= $2.80).
  - Writes ONLY to:
      1. experiments/beam-unified/run_independent_det_ablation.py
      2. runs/beam-unified/ledger_indep_det_ablation.jsonl and runs/beam-unified/cache_indep_det_ablation/
      3. experiments/beam-unified/reports/beam_independent_det_ablation_summary.json
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import importlib
import itertools
import json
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
DVL = importlib.import_module("experiments.beam-unified.run_det_vs_llm_spine")
RDA = importlib.import_module("experiments.beam-unified.run_dgraph_ablation")
WB = importlib.import_module("experiments.beam-watchdog.watchdog_branch")

# --------------------------------------------------------------------------- Paths, Models & Hard Budget Cap
RUN_DIR = BES.RUN_DIR
LEDGER_PATH = RUN_DIR / "ledger_indep_det_ablation.jsonl"
CACHE_DIR = RUN_DIR / "cache_indep_det_ablation"
LOCK_PATH = CACHE_DIR / "ledger.lock"

ABLATION_REF_JSON = HERE / "reports" / "dgraph_ablation_summary.json"
UNIFIED_REF_JSON = HERE / "reports" / "beam_unified_summary.json"
SUMMARY_OUT = HERE / "reports" / "beam_independent_det_ablation_summary.json"

HARD_CAP_USD = 4.05
WORKERS = 8
SEED = 20261210
SCALES = ("500k", "1m")

UNSEEN_CIDS: dict[str, tuple[str, ...]] = {
    "500k": ("12", "15", "17", "18", "23", "25"),
    "1m": ("13", "14", "15", "19", "20", "24"),
}
DEV_CIDS: tuple[str, ...] = tuple(str(i) for i in range(1, 11))
R50_260_500K_POOL: tuple[str, ...] = ("11", "13", "14", "16", "19", "20", "21", "22", "24", "27", "30", "34", "35")

ARMS: tuple[str, ...] = (
    "1_no_d_m0_fts5",
    "2_det_pins_only",
    "3_det_spine_only_96k",
    "4_full_det_dgraph_96k",
)

GLM = BES.GLM
DS = BES.DS
PRICE = {GLM: BES.PRICE[GLM], DS: BES.PRICE[DS]}
CAT_ABBR = BES.CAT_ABBR
KEY_HIGHLIGHT_CATS = ("ABS", "EO", "IF", "PF", "KU")


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger & Gateway
class IndepDetAblationLedger(BES.AblationLedger):
    """Flock-safe pre-dispatch spend ledger writing strictly to `runs/beam-unified/ledger_indep_det_ablation.jsonl`."""

    def __init__(
        self,
        path: Path = LEDGER_PATH,
        lock_path: Path = LOCK_PATH,
        cap: float = HARD_CAP_USD,
        dry: bool = True,
    ):
        super().__init__(path=path, lock_path=lock_path, cap=cap, dry=dry, price=PRICE)

    def spend_summary(self) -> dict:
        base = super().spend_summary()
        return {
            "ledger_path": base["ledger_path"],
            "write_time_index_llm_usd": 0.0,
            **{k: v for k, v in base.items() if k != "ledger_path"},
        }


LEDGER = IndepDetAblationLedger(dry=True)
STATS: collections.Counter = collections.Counter()
make_glm_reader_body = BES.make_glm_reader_body
load_beam_convs = BES.load_beam_convs


def http_post_sse_json(
    body: dict,
    timeout: int = 180,
    *,
    url: str = BES.MAGPIE_URL,
    auth: str = BES.MAGPIE_AUTH,
) -> tuple[int, dict | None]:
    """SSE streaming OpenAI-compatible POST helper keeping TCP sockets active during long `effort='max'` thinking."""
    m_low = str(body.get("model") or "").lower()
    if "embedding" in m_low:
        raise RuntimeError(f"Zero-embedding policy violated: {body.get('model')!r}")
    stream_body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    data = json.dumps(stream_body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": auth,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                return resp.status, json.loads(resp.read().decode("utf-8"))
            resp_model = str(body.get("model") or "")
            usage: dict = {}
            content_parts: list[str] = []
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="ignore").strip()
                if not ln or ln.startswith(":"):
                    continue
                if not ln.startswith("data:"):
                    continue
                payload = ln[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    return 502, {"error": json.dumps(chunk["error"])[:500]}
                if chunk.get("model"):
                    resp_model = str(chunk["model"])
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or ():
                    delta = (ch.get("delta") if isinstance(ch, dict) else None) or (
                        ch.get("message") if isinstance(ch, dict) else None
                    ) or {}
                    if isinstance(delta, dict) and delta.get("content"):
                        content_parts.append(str(delta["content"]))
            return resp.status, {
                "model": resp_model,
                "choices": [{"message": {"role": "assistant", "content": "".join(content_parts)}}],
                "usage": usage,
            }
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            err_body = ""
        return exc.code, {"error": err_body[:500]}
    except Exception as exc:  # noqa: BLE001
        return 599, {"error": str(exc)[:500]}


def call_cached_llm(
    cache_path: Path,
    body: dict,
    validator: Callable[[str], str | None] | None = None,
    readonly_fallbacks: tuple[Path, ...] = (),
    ledger: IndepDetAblationLedger = LEDGER,
    tries: int = 5,
    timeout: int = 180,
) -> dict:
    """Read-through cached SSE-streaming LLM caller (identical cache key on `body`, zero idle-socket 599 drops)."""

    def _bump(key: str) -> None:
        STATS[key] += 1

    def _is_valid_rec(rec: dict) -> bool:
        c_txt = (rec.get("content") or "").strip()
        if not c_txt or not rec.get("valid", True):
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
        status, env = http_post_sse_json(body, timeout=timeout)
        ledger.settle(row, status, env if isinstance(env, dict) else None)
        _bump("paid_api_call")

        if status == 200 and isinstance(env, dict) and env.get("choices"):
            resp_model = str(env.get("model") or "")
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


# --------------------------------------------------------------------------- Disjointness Audit & Balanced Stratified Sampler
def verify_disjointness_and_sample_probes(seed: int = SEED) -> tuple[dict[str, list[str]], dict]:
    """Programmatically verify 100% zero overlap with dev, VIRGIN_SPLITS (480), r50_260, and prior 60-probe ablation,
    and deterministically sample N = 60 stratified balanced probes (30/scale, 3/cat/scale, 5/conversation).
    """
    # Cross-check canonical reference split definitions from existing reports (read-only)
    assert set(BES.VIRGIN_SPLITS["100k"]) == {str(i) for i in range(11, 21)}
    assert set(BES.VIRGIN_SPLITS["500k"]) == {"21", "30", "34", "35"}
    assert set(BES.VIRGIN_SPLITS["1m"]) == {"11", "12", "16", "17", "18", "21", "22", "23", "25", "28"}

    unified_ref = json.loads(UNIFIED_REF_JSON.read_text(encoding="utf-8"))
    ref_r50_260 = tuple(str(x) for x in unified_ref["scales"]["500k_13conv_pool_r50_260"]["cids"])
    assert set(ref_r50_260) == set(R50_260_500K_POOL), f"r50_260 mismatch: {ref_r50_260} vs {R50_260_500K_POOL}"

    ablation_ref = json.loads(ABLATION_REF_JSON.read_text(encoding="utf-8"))
    prior_60_pids_by_scale = ablation_ref["sampling_protocol"]["beam_heldout_slice"]["probe_ids_by_scale"]
    prior_60_pairs = {
        (sc, pid)
        for sc, pids in prior_60_pids_by_scale.items()
        for pid in pids
    }
    prior_60_conv_pairs = {
        (sc, pid.split("_", 1)[0].lstrip("c"))
        for sc, pids in prior_60_pids_by_scale.items()
        for pid in pids
    }

    dev_set = set(DEV_CIDS)
    overlap_dev = {sc: sorted(set(UNSEEN_CIDS[sc]) & dev_set, key=int) for sc in SCALES}
    overlap_virgin = {sc: sorted(set(UNSEEN_CIDS[sc]) & set(BES.VIRGIN_SPLITS[sc]), key=int) for sc in SCALES}
    overlap_r50_260 = {"500k": sorted(set(UNSEEN_CIDS["500k"]) & set(R50_260_500K_POOL), key=int), "1m": []}

    selected_conv_pairs = {(sc, cid) for sc in SCALES for cid in UNSEEN_CIDS[sc]}
    overlap_prior60_convs = sorted(selected_conv_pairs & prior_60_conv_pairs)

    assert all(len(v) == 0 for v in overlap_dev.values()), f"Dev overlap detected: {overlap_dev}"
    assert all(len(v) == 0 for v in overlap_virgin.values()), f"VIRGIN_SPLITS overlap detected: {overlap_virgin}"
    assert len(overlap_r50_260["500k"]) == 0, f"r50_260 overlap detected: {overlap_r50_260}"
    assert len(overlap_prior60_convs) == 0, f"Prior 60-probe conv overlap detected: {overlap_prior60_convs}"

    # Verify all 12 unseen conversations exist in beam_500k.json / beam_1m.json and carry all 20 probes (10 cats x 2)
    candidate_probes_by_scale: dict[str, dict[str, dict]] = {}
    conv_probe_inventory: dict[str, dict[str, int]] = {}
    total_candidate_probes = 0
    for sc in SCALES:
        convs = load_beam_convs(sc, UNSEEN_CIDS[sc])
        assert len(convs) == 6, f"Expected 6 convs for {sc}, got {len(convs)}"
        probes = UC.extract_probes(convs)
        assert len(probes) == 120, f"Expected 120 candidate probes on {sc}, got {len(probes)}"
        by_cid_cat: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for p in probes:
            assert p["rubric"], f"Missing rubric nuggets on {sc}:{p['probe_id']}"
            by_cid_cat[(p["conv_id"], p["category"])].append(p)
        for cid in UNSEEN_CIDS[sc]:
            for cat in UC.CATS:
                assert len(by_cid_cat[(cid, cat)]) == 2, f"Expected 2 probes for ({sc}, cid={cid}, cat={cat})"
            conv_probe_inventory[f"{sc}:c{cid}"] = 20
        candidate_probes_by_scale[sc] = {p["probe_id"]: p for p in probes}
        total_candidate_probes += len(probes)
    assert total_candidate_probes == 240

    # Deterministic balanced stratified sampling (seed = 20261210):
    # 5 complementary pairs of 3-conversation subsets per scale -> 10 subsets of size 3:
    #   - Every category receives 3 probes across 3 distinct conversations (3 * 10 = 30/scale)
    #   - Every conversation receives 5 probes across 5 distinct categories (5 * 6 = 30/scale)
    rng = random.Random(seed)
    selected_pids: dict[str, list[str]] = {}
    per_conv_counts: dict[str, dict[str, int]] = {}
    per_cat_counts: dict[str, dict[str, int]] = {}

    for sc in SCALES:
        cids = list(UNSEEN_CIDS[sc])
        c0 = cids[0]
        comp_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        for sub in itertools.combinations(cids, 3):
            if c0 in sub:
                comp = tuple(c for c in cids if c not in sub)
                comp_pairs.append((sub, comp))
        assert len(comp_pairs) == 10
        chosen_pairs = rng.sample(comp_pairs, 5)
        cat_conv_blocks: list[tuple[str, ...]] = []
        for s_a, s_b in chosen_pairs:
            cat_conv_blocks.append(s_a)
            cat_conv_blocks.append(s_b)
        rng.shuffle(cat_conv_blocks)
        assert len(cat_conv_blocks) == len(UC.CATS) == 10

        pids_sc: list[str] = []
        c_cnt: collections.Counter = collections.Counter()
        cat_cnt: collections.Counter = collections.Counter()
        for cat, cid_triplet in zip(UC.CATS, cat_conv_blocks):
            for cid in sorted(cid_triplet, key=int):
                q_idx = rng.choice((0, 1))
                pid = f"c{cid}_{cat}_{q_idx}"
                assert pid in candidate_probes_by_scale[sc], f"Missing sampled probe {sc}:{pid}"
                pids_sc.append(pid)
                c_cnt[cid] += 1
                cat_cnt[CAT_ABBR[cat]] += 1

        assert len(pids_sc) == 30 and len(set(pids_sc)) == 30
        assert all(c_cnt[cid] == 5 for cid in cids), f"Unbalanced conversation counts on {sc}: {c_cnt}"
        assert all(cat_cnt[CAT_ABBR[cat]] == 3 for cat in UC.CATS), f"Unbalanced category counts on {sc}: {cat_cnt}"
        selected_pids[sc] = pids_sc
        per_conv_counts[sc] = {cid: int(c_cnt[cid]) for cid in cids}
        per_cat_counts[sc] = {CAT_ABBR[cat]: int(cat_cnt[CAT_ABBR[cat]]) for cat in UC.CATS}

    sampled_pairs = {(sc, pid) for sc in SCALES for pid in selected_pids[sc]}
    overlap_prior60_probes = sorted(sampled_pairs & prior_60_pairs)
    assert len(overlap_prior60_probes) == 0, f"Prior 60-probe overlap detected: {overlap_prior60_probes}"

    disjointness_report = {
        "zero_overlap_with_dev": True,
        "zero_overlap_with_virgin_480": True,
        "zero_overlap_with_r50_260": True,
        "zero_overlap_with_prior_60_ablation": True,
        "selected_unseen_cids": {sc: list(UNSEEN_CIDS[sc]) for sc in SCALES},
        "reference_pools_checked": {
            "dev_cids_all_scales": list(DEV_CIDS),
            "virgin_480_cids": {sc: list(BES.VIRGIN_SPLITS[sc]) for sc in ("100k", "500k", "1m")},
            "r50_260_500k_13conv_pool": list(R50_260_500K_POOL),
            "prior_60_ablation_n_probes": len(prior_60_pairs),
        },
        "intersections": {
            "with_dev_by_scale": overlap_dev,
            "with_virgin_480_by_scale": overlap_virgin,
            "with_r50_260_by_scale": overlap_r50_260,
            "with_prior_60_conversations": overlap_prior60_convs,
            "with_prior_60_probes": overlap_prior60_probes,
        },
        "candidate_unseen_pool": {
            "n_conversations_total": 12,
            "n_conversations_per_scale": {"500k": 6, "1m": 6},
            "n_candidate_probes_total": total_candidate_probes,
            "n_candidate_probes_per_scale": {"500k": 120, "1m": 120},
            "probes_per_conversation_verified": conv_probe_inventory,
        },
        "stratified_sample_balance": {
            "seed": seed,
            "n_sampled_total": 60,
            "n_sampled_per_scale": {"500k": 30, "1m": 30},
            "probes_per_conversation": per_conv_counts,
            "probes_per_category_by_scale": per_cat_counts,
            "probes_per_category_pooled": {
                CAT_ABBR[cat]: per_cat_counts["500k"][CAT_ABBR[cat]] + per_cat_counts["1m"][CAT_ABBR[cat]]
                for cat in UC.CATS
            },
        },
    }
    return selected_pids, disjointness_report


# --------------------------------------------------------------------------- Controlled $0 D_det 2x2 Runtimes
class ConfigurableDetDGraphRuntime(DVL.DeterministicDGraphRuntime):
    """Exact `$0` Deterministic `D_det` runtime parameterized by `(include_pins, l1_inline_budget=96_000)`.

    Inherits `DeterministicDGraphRuntime.render_l2_macro_spine` (Segmented-L2 Macro-Epochs `E01..E_m`
    + per-session TF-IDF entity keywords) so `3_det_spine_only_96k` and `4_full_det_dgraph_96k` share
    the exact same `$0` deterministic L2/L1 navigation spine, isolating frontier pins vs spine cleanly.
    """

    def __init__(
        self,
        conv: dict,
        det_diary: dict | None = None,
        *,
        include_pins: bool = True,
        l1_inline_budget: int = UP.L1_INLINE_BUDGET,
    ):
        super().__init__(conv, det_diary, l1_inline_budget=l1_inline_budget)
        self.include_pins = bool(include_pins)
        if not self.include_pins:
            self.conv_block = ""
            self.pin_meta = {**self.pin_meta, "delivered": 0, "bytes": 0, "delivered_nids": set()}
            self.pref_tag = {n["nid"] for n in self.nodes if "preference" in UP._tags(n)}
            self.l2_spine = self.render_l2_macro_spine()
            self.l1_spine = self.render_l1_d_spine()
            self.l1_bytes = UC.nb(self.l1_spine)
            self.l1_inline = self.l1_bytes <= self.l1_inline_budget
            self.spine = f"{self.l2_spine}\n\n{self.l1_spine}" if self.l1_inline else self.l2_spine


def compute_unseen_det_geometry() -> dict:
    """Audit `$0` Deterministic `D_det` byte geometry across all 12 unseen BEAM-500K and BEAM-1M conversations."""
    geom_cache = CACHE_DIR / f"unseen_geometry_{DVL.DET_SPINE_VERSION}.json"
    if geom_cache.exists():
        return json.loads(geom_cache.read_text(encoding="utf-8"))

    out: dict[str, dict] = {}
    for sc in SCALES:
        convs = load_beam_convs(sc, UNSEEN_CIDS[sc])
        rows: list[dict] = []
        for c in convs:
            cid = str(c["conversation_id"])
            det_diary = DVL.build_deterministic_dgraph(c)
            p_blk, p_only_meta = RDA.render_pins_only_block(det_diary)
            with DVL.DeterministicDGraphRuntime(c, det_diary) as drt, ConfigurableDetDGraphRuntime(
                c, det_diary, include_pins=False
            ) as srt:
                rows.append(
                    {
                        "cid": cid,
                        "n_batches": len(drt.batch_nums),
                        "n_turns": len(drt.turns),
                        "n_nodes": len(drt.nodes),
                        "n_edges": len(drt.edges),
                        "build_ms": det_diary["det_meta"]["build_ms"],
                        "write_llm_calls": 0,
                        "write_llm_usd": 0.0,
                        "l1_bytes_full": drt.l1_bytes,
                        "l1_bytes_spine_only": srt.l1_bytes,
                        "l2_bytes": UC.nb(drt.l2_spine),
                        "pin_bytes_full": drt.pin_meta["bytes"],
                        "pin_bytes_pins_only": p_only_meta["bytes"],
                        "pins_delivered": drt.pin_meta["delivered"],
                        "inline_at_96kb": drt.l1_inline and srt.l1_inline,
                    }
                )
        l1_v = sorted(x["l1_bytes_full"] for x in rows)
        l2_v = sorted(x["l2_bytes"] for x in rows)
        pin_v = sorted(x["pin_bytes_full"] for x in rows)
        out[f"beam_{sc}_unseen6"] = {
            "n_convs": len(rows),
            "l1_bytes": {
                "min": l1_v[0],
                "median": round(float(statistics.median(l1_v)), 1),
                "mean": round(float(statistics.mean(l1_v)), 1),
                "max": l1_v[-1],
            },
            "l2_bytes": {
                "min": l2_v[0],
                "median": round(float(statistics.median(l2_v)), 1),
                "mean": round(float(statistics.mean(l2_v)), 1),
                "max": l2_v[-1],
            },
            "pin_bytes": {
                "min": pin_v[0],
                "median": round(float(statistics.median(pin_v)), 1),
                "mean": round(float(statistics.mean(pin_v)), 1),
                "max": pin_v[-1],
            },
            "build_ms_mean": round(float(statistics.mean(x["build_ms"] for x in rows)), 2),
            "inline_at_96kb_pct": round(100.0 * sum(1 for x in rows if x["inline_at_96kb"]) / len(rows), 2),
            "per_conv": rows,
        }

    geom_cache.parent.mkdir(parents=True, exist_ok=True)
    geom_cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- Shared Cached Official Judge (`catsco/deepseek-flash`, T=0)
def ensure_cached_probe_nuggets_manifest(selected_pids: dict[str, list[str]]) -> dict[str, dict[str, dict]]:
    """Persist & load ground-truth rubric nuggets per unique unseen probe once ($0) so all 4 arms share
    identical probe nuggets cleanly and `CACHE_DIR / 'judge_beam'` deduplicates all grading across arms.
    """
    manifest_path = CACHE_DIR / "judge_beam" / f"probe_nuggets_manifest_seed{SEED}.json"
    probes_by_scale: dict[str, dict[str, dict]] = {}
    serializable: dict[str, dict[str, dict]] = {}
    for sc in SCALES:
        convs = load_beam_convs(sc, UNSEEN_CIDS[sc])
        pmap = {p["probe_id"]: p for p in UC.extract_probes(convs)}
        probes_by_scale[sc] = {pid: pmap[pid] for pid in selected_pids[sc]}
        serializable[sc] = {
            pid: {
                "probe_id": pid,
                "conv_id": pmap[pid]["conv_id"],
                "category": pmap[pid]["category"],
                "question": pmap[pid]["question"],
                "n_nuggets": len(pmap[pid]["rubric"]),
                "rubric": list(pmap[pid]["rubric"]),
            }
            for pid in selected_pids[sc]
        }

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert existing == serializable, "Cached probe nuggets manifest mismatch!"
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(serializable, indent=1), encoding="utf-8")
    return probes_by_scale


def score_probes_unseen_beam(
    scale: str,
    probes: list[dict],
    answers: dict[str, str],
    ledger: IndepDetAblationLedger = LEDGER,
    workers: int = WORKERS,
) -> dict[str, dict]:
    """Official BEAM scorer (`catsco/deepseek-flash`, T=0), sharing `CACHE_DIR / 'judge_beam'` across all 4 arms."""
    return BES.score_probes_beam_impl(
        scale,
        probes,
        answers,
        cache_dir=CACHE_DIR,
        readonly_100k_nugget_dirs=(),
        readonly_100k_eq_dirs=(),
        readonly_scale_roots=(),
        ledger=ledger,
        stats=STATS,
        workers=workers,
    )


# --------------------------------------------------------------------------- Live Resumable 4-Arm Runner (12-Conv Warm-Up + 48-Probe Wave)
def _exact_glm_usd(ptok: int, ctok: int, otok: int) -> float:
    uncached = max(0, int(ptok) - int(ctok))
    p = PRICE[GLM]
    return round((uncached * p["input"] + int(ctok) * p["cache_read"] + int(otok) * p["output"]) / 1e6, 6)


def run_arm_both_scales(
    arm_name: str,
    selected_pids: dict[str, list[str]],
    *,
    live: bool = False,
    workers: int = WORKERS,
) -> dict[str, dict]:
    """Execute one $0 D_det ablation arm across both unseen `500k` (30p) and `1m` (30p) slices.

    Runs 12 conversation warm-up probes (6 @ 500K + 6 @ 1M) in parallel first to warm all 12 KV prefix caches,
    followed immediately by all 48 remaining probes across `workers=14` threads, with incremental checkpointing.
    """
    assert UC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {UC.go_main_sha()}"
    assert arm_name in ARMS, f"Unknown arm {arm_name!r}"

    out_paths = {sc: CACHE_DIR / "results" / f"beam_{arm_name}_{sc}.json" for sc in SCALES}
    cached_docs: dict[str, dict] = {}
    for sc in SCALES:
        if out_paths[sc].exists():
            doc = json.loads(out_paths[sc].read_text(encoding="utf-8"))
            if (
                doc.get("status") == "complete"
                and doc.get("det_spine_version") == DVL.DET_SPINE_VERSION
                and sorted(doc.get("rows", {}).keys()) == sorted(selected_pids[sc])
            ):
                cached_docs[sc] = doc

    if len(cached_docs) == len(SCALES):
        print(f"[{arm_name}] cached complete across 500k (30p) + 1m (30p)", flush=True)
        return cached_docs

    if not live:
        raise UC.DryRunCall(f"run_arm_both_scales({arm_name}) requires --live")

    probes_by_scale = ensure_cached_probe_nuggets_manifest(selected_pids)
    pending_scales = [sc for sc in SCALES if sc not in cached_docs]

    prev_dry = LEDGER.dry
    LEDGER.dry = False
    LEDGER.phase = f"indep_{arm_name}"

    m0_rts: dict[tuple[str, str], WB.M0FTS5Runtime] = {}
    pins_by_key: dict[tuple[str, str], tuple[str, dict]] = {}
    det_rts: dict[tuple[str, str], DVL.DeterministicDGraphRuntime] = {}
    det_meta_by_key: dict[tuple[str, str], tuple[int, int]] = {}

    try:
        # Step 1: Build $0 deterministic D_det & M0 SQLite FTS5 stores (assert $0.0000 write-time LLM spend!)
        settled_before_build = LEDGER.settled()
        for sc in pending_scales:
            convs = load_beam_convs(sc, UNSEEN_CIDS[sc])
            for c in convs:
                cid = str(c["conversation_id"])
                key = (sc, cid)
                if arm_name == "1_no_d_m0_fts5":
                    m0_rts[key] = WB.M0FTS5Runtime(c)
                elif arm_name == "2_det_pins_only":
                    m0_rts[key] = WB.M0FTS5Runtime(c)
                    dd = DVL.build_deterministic_dgraph(c)
                    pins_by_key[key] = RDA.render_pins_only_block(dd)
                    det_meta_by_key[key] = (len(dd["nodes"]), len(dd["edges"]))
                elif arm_name == "3_det_spine_only_96k":
                    dd = DVL.build_deterministic_dgraph(c)
                    det_rts[key] = ConfigurableDetDGraphRuntime(
                        c, dd, include_pins=False, l1_inline_budget=UP.L1_INLINE_BUDGET
                    )
                elif arm_name == "4_full_det_dgraph_96k":
                    dd = DVL.build_deterministic_dgraph(c)
                    det_rts[key] = DVL.DeterministicDGraphRuntime(
                        c, dd, l1_inline_budget=UP.L1_INLINE_BUDGET
                    )
        assert abs(LEDGER.settled() - settled_before_build) < 1e-12, "Write-time indexing must spend $0.0000!"

        # Load any partial per-scale reader checkpoints
        partial_paths = {sc: CACHE_DIR / "results" / f"partial_{arm_name}_{sc}.json" for sc in pending_scales}
        answers_by_sc: dict[str, dict[str, str]] = {sc: {} for sc in pending_scales}
        teles_by_sc: dict[str, dict[str, dict]] = {sc: {} for sc in pending_scales}
        for sc in pending_scales:
            if partial_paths[sc].exists():
                try:
                    pdoc = json.loads(partial_paths[sc].read_text(encoding="utf-8"))
                    for pid, rec in (pdoc.get("probes") or {}).items():
                        if pid in probes_by_scale[sc]:
                            answers_by_sc[sc][pid] = rec["answer"]
                            teles_by_sc[sc][pid] = rec["tele"]
                except Exception:  # noqa: BLE001
                    pass

        ckpt_lock = threading.Lock()
        errors: dict[str, str] = {}
        stop = threading.Event()
        t_arm_start = time.monotonic()
        scale_t0 = {sc: time.monotonic() for sc in pending_scales}

        # Identify 1 deterministic warm-up probe per (scale, cid) -> up to 12 warm-up probes
        first_by_conv: dict[tuple[str, str], dict] = {}
        all_jobs: list[tuple[str, dict]] = []
        for sc in pending_scales:
            for pid in selected_pids[sc]:
                p = probes_by_scale[sc][pid]
                first_by_conv.setdefault((sc, p["conv_id"]), p)
                all_jobs.append((sc, p))
        warm_keys = {(sc, p["probe_id"]) for (sc, _), p in first_by_conv.items()}

        todo_warm = [(sc, p) for (sc, p) in all_jobs if (sc, p["probe_id"]) in warm_keys and p["probe_id"] not in answers_by_sc[sc]]
        todo_rest = [(sc, p) for (sc, p) in all_jobs if (sc, p["probe_id"]) not in warm_keys and p["probe_id"] not in answers_by_sc[sc]]

        def _save_partial(sc: str) -> None:
            p_out = {
                "arm": arm_name,
                "scale": sc,
                "probes": {
                    pid: {"answer": answers_by_sc[sc][pid], "tele": teles_by_sc[sc][pid]}
                    for pid in answers_by_sc[sc]
                },
            }
            partial_paths[sc].parent.mkdir(parents=True, exist_ok=True)
            tmp_p = partial_paths[sc].with_suffix(".tmp")
            tmp_p.write_text(json.dumps(p_out), encoding="utf-8")
            tmp_p.replace(partial_paths[sc])

        def _run_job(job: tuple[str, dict]) -> None:
            sc, p = job
            pid = p["probe_id"]
            job_id = f"{sc}:{pid}"
            if stop.is_set():
                errors[job_id] = "skipped_after_stop"
                return
            cid = p["conv_id"]
            key = (sc, cid)
            call_dir = CACHE_DIR / "calls" / f"beam_{arm_name}_{sc}"

            def _mc(step: int, msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                body = make_glm_reader_body(msgs, max_tokens=16384)
                cpath = call_dir / f"{pid}_s{step}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                return call_cached_llm(cpath, body, validator=validator, ledger=LEDGER)

            t_p0 = time.monotonic()
            try:
                if arm_name == "1_no_d_m0_fts5":
                    m0_rt = m0_rts[key]
                    ans, tele = WB.answer_m0_fts5(m0_rt, p, _mc)
                    tele["l1_inline"] = False
                    tele["l1_bytes"] = 0
                    tele["l2_bytes"] = UC.nb(m0_rt.m0["manifest"])
                    tele["pin_bytes"] = 0
                    tele["pins_delivered"] = 0
                    tele["prefix_bytes"] = UC.nb(WB.SYSTEM_M0_FTS5) + UC.nb(m0_rt.m0["manifest"]) + 2
                elif arm_name == "2_det_pins_only":
                    m0_rt = m0_rts[key]
                    p_blk, p_meta = pins_by_key[key]
                    ans, tele = RDA.answer_pins_only(m0_rt, p_blk, p_meta["bytes"], p, _mc)
                    tele["l2_bytes"] = UC.nb(m0_rt.m0["manifest"])
                    tele["pins_delivered"] = p_meta["delivered"]
                    n_nd, n_ed = det_meta_by_key[key]
                    tele["n_det_nodes"] = n_nd
                    tele["n_det_edges"] = n_ed
                elif arm_name == "3_det_spine_only_96k":
                    rt_so = det_rts[key]
                    assert isinstance(rt_so, ConfigurableDetDGraphRuntime)
                    ans, tele = RDA.answer_configurable_dgraph(rt_so, p, _mc)
                    tele["l2_bytes"] = UC.nb(rt_so.l2_spine)
                    tele["pins_delivered"] = 0
                    tele["n_det_nodes"] = len(rt_so.nodes)
                    tele["n_det_edges"] = len(rt_so.edges)
                else:
                    rt_full = det_rts[key]
                    ans, tele = UP.answer(rt_full, p, _mc)
                    tele["l2_bytes"] = UC.nb(rt_full.l2_spine)
                    tele["pins_delivered"] = rt_full.pin_meta["delivered"]
                    tele["n_det_nodes"] = len(rt_full.nodes)
                    tele["n_det_edges"] = len(rt_full.edges)

                tele["probe_latency_s"] = round(time.monotonic() - t_p0, 3)
                tele["is_warmup_probe"] = (sc, pid) in warm_keys
                tele["usd"] = _exact_glm_usd(
                    tele.get("prompt_tokens", 0),
                    tele.get("cached_tokens", 0),
                    tele.get("completion_tokens", 0),
                )
                with ckpt_lock:
                    answers_by_sc[sc][pid] = ans
                    teles_by_sc[sc][pid] = tele
                    _save_partial(sc)
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[job_id] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[job_id] = repr(exc)[:300]

        print(
            f"[{arm_name}] running {len(todo_warm)} warm-up probes + {len(todo_rest)} cached-prefix probes "
            f"(already checkpointed={sum(len(v) for v in answers_by_sc.values())}, workers={workers})...",
            flush=True,
        )
        if todo_warm:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(todo_warm))) as ex:
                list(ex.map(_run_job, todo_warm))
        if todo_rest and not stop.is_set():
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_run_job, todo_rest))

        for err in errors.values():
            if err.startswith("BudgetStop:"):
                raise UC.BudgetStop(err)
            if err.startswith("DryRunCall:"):
                raise UC.DryRunCall(err)
        if errors:
            raise RuntimeError(f"Errors in {arm_name}: {dict(list(errors.items())[:5])}")

        reader_elapsed_s = round(time.monotonic() - t_arm_start, 2)

        # Judge both scales with official BEAM scorer (`catsco/deepseek-flash`, T=0), sharing `CACHE_DIR / judge_beam`
        for sc in pending_scales:
            t_j0 = time.monotonic()
            LEDGER.phase = f"indep_{arm_name}_{sc}_judge"
            probes_list = [probes_by_scale[sc][pid] for pid in selected_pids[sc]]
            scored = score_probes_unseen_beam(sc, probes_list, answers_by_sc[sc], ledger=LEDGER, workers=workers)

            rows: dict[str, dict] = {}
            for p in probes_list:
                pid = p["probe_id"]
                rows[pid] = {
                    **scored[pid],
                    **teles_by_sc[sc][pid],
                    "answer": answers_by_sc[sc][pid],
                    "question": p["question"],
                    "scale": sc,
                    "cluster_id": f"{sc}:c{scored[pid]['cid']}",
                }

            s_stat = summarize_beam_rows(rows)
            doc = {
                "status": "complete",
                "arm": arm_name,
                "det_spine_version": DVL.DET_SPINE_VERSION,
                "write_llm_usd": 0.0,
                "scale": sc,
                "n_probes": len(rows),
                "arm_reader_wall_clock_s": reader_elapsed_s,
                "judge_wall_clock_s": round(time.monotonic() - t_j0, 2),
                "total_phase_elapsed_s": round(time.monotonic() - scale_t0[sc], 2),
                "settled_total_usd": round(LEDGER.settled(), 4),
                "rows": rows,
            }
            out_paths[sc].parent.mkdir(parents=True, exist_ok=True)
            out_paths[sc].write_text(json.dumps(doc, indent=1), encoding="utf-8")
            partial_paths[sc].unlink(missing_ok=True)
            cached_docs[sc] = doc
            print(
                f"[{arm_name} | {sc}] COMPLETE (reader={reader_elapsed_s}s, judge={doc['judge_wall_clock_s']}s) | "
                f"per_item={s_stat['per_item']:.2f}% official_macro10={s_stat['official_macro10']:.2f}% | "
                f"steps={s_stat['telemetry']['steps_mean']:.2f} kv={s_stat['telemetry']['kv_cache_pct']:.1f}% | "
                f"cumulative_settled=${LEDGER.settled():.4f}",
                flush=True,
            )

        return cached_docs
    finally:
        for r in m0_rts.values():
            r.close()
        for r in det_rts.values():
            r.close()
        LEDGER.dry = prev_dry


# --------------------------------------------------------------------------- Aggregations, Shapley 2x2 & Bootstrap CIs
def pool_unseen_rows(by_scale: dict[str, dict[str, dict]]) -> dict[str, dict]:
    pooled: dict[str, dict] = {}
    for sc in SCALES:
        for pid, r in by_scale[sc].items():
            pooled[f"{sc}:{pid}"] = {**r, "scale": sc, "cluster_id": f"{sc}:c{r['cid']}"}
    return pooled


def summarize_beam_rows(rows: dict[str, dict], *, arm_wall_clock_s: float | None = None) -> dict:
    """Compute exact Per-Item, Official Macro-10, per-category scores, KV-cache, USD/probe & latency telemetry."""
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
    per_item_macro10 = round(UC.macro10(rows, "item"), 2)
    official_macro10 = round(UC.macro10(rows, "off"), 2)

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

    uncached_tok = max(0, ptok - ctok)
    reader_usd = (
        uncached_tok * PRICE[GLM]["input"] + ctok * PRICE[GLM]["cache_read"] + otok * PRICE[GLM]["output"]
    ) / 1e6

    lats = [float(r.get("probe_latency_s", 0.0) or 0.0) for r in items]
    tele = {
        "l1_inline_rate_pct": round(100.0 * sum(1 for r in items if r.get("l1_inline")) / n, 2),
        "step0_bytes_mean": round(sum(int(r.get("step0_bytes", 0) or 0) for r in items) / n, 1),
        "prefix_bytes_mean": round(sum(int(r.get("prefix_bytes", 0) or 0) for r in items) / n, 1),
        "l1_bytes_mean": round(sum(int(r.get("l1_bytes", 0) or 0) for r in items) / n, 1),
        "l2_bytes_mean": round(sum(int(r.get("l2_bytes", 0) or 0) for r in items) / n, 1),
        "pin_bytes_mean": round(sum(int(r.get("pin_bytes", 0) or 0) for r in items) / n, 1),
        "steps_mean": round(sum(float(r.get("steps", 0) or 0) for r in items) / n, 2),
        "tool_calls_mean": round(sum(float(r.get("tool_calls", 0) or 0) for r in items) / n, 2),
        "kv_cache_pct": kv_raw,
        "kv_cache_pct_warm_probes": kv_warm,
        "kv_cache_pct_20probe_normalized": kv_20probe_norm,
        "prompt_tokens": ptok,
        "cached_tokens": ctok,
        "completion_tokens": otok,
        "reader_usd_total": round(reader_usd, 4),
        "reader_usd_per_probe": round(reader_usd / n, 5),
        "probe_latency_s_mean": round(float(statistics.mean(lats)), 2) if lats else 0.0,
        "probe_latency_s_median": round(float(statistics.median(lats)), 2) if lats else 0.0,
        "forced_finals": sum(1 for r in items if r.get("forced_final")),
    }
    if arm_wall_clock_s is not None:
        tele["arm_wall_clock_s"] = round(float(arm_wall_clock_s), 2)

    return {
        "write_cost_per_conv_usd": 0.0,
        "n": n,
        "per_item": per_item,
        "per_item_macro10": per_item_macro10,
        "official": official,
        "official_macro10": official_macro10,
        "highlight_cats_per_item": {c: cats_item[c] for c in KEY_HIGHLIGHT_CATS if c in cats_item},
        "highlight_cats_official": {c: cats_off[c] for c in KEY_HIGHLIGHT_CATS if c in cats_off},
        "cats_per_item": cats_item,
        "cats_official": cats_off,
        "telemetry": tele,
    }


def shapley_2x2_det(v00: float, v10: float, v01: float, v11: float) -> dict:
    """Exact 2x2 Shapley decomposition for $0 Deterministic D_det (`det_pins` x `det_spine`).

    v00 = 1_no_d_m0_fts5
    v10 = 2_det_pins_only
    v01 = 3_det_spine_only_96k
    v11 = 4_full_det_dgraph_96k
    """
    pins_alone = round(v10 - v00, 2)
    pins_given_spine = round(v11 - v01, 2)
    spine_alone = round(v01 - v00, 2)
    spine_given_pins = round(v11 - v10, 2)
    shapley_pins = round(0.5 * (pins_alone + pins_given_spine), 2)
    shapley_spine = round(0.5 * (spine_alone + spine_given_pins), 2)
    interaction = round(v11 - v10 - v01 + v00, 2)
    tot = round(v11 - v00, 2)
    return {
        "total_gain_over_no_d_pp": tot,
        "det_pins_marginal_alone_pp": pins_alone,
        "det_pins_marginal_given_spine_pp": pins_given_spine,
        "det_spine_marginal_alone_pp": spine_alone,
        "det_spine_marginal_given_pins_pp": spine_given_pins,
        "shapley_det_pins_pp": shapley_pins,
        "shapley_det_spine_pp": shapley_spine,
        "interaction_term_pp": interaction,
        "shapley_share_pct": (
            {
                "det_pins_pct": round(100.0 * shapley_pins / tot, 1),
                "det_spine_pct": round(100.0 * shapley_spine / tot, 1),
            }
            if abs(tot) > 1e-6
            else None
        ),
    }


def compare_beam_arms(arm_rows: dict[str, dict], base_rows: dict[str, dict], seed: int = SEED) -> dict:
    sa = summarize_beam_rows(arm_rows)
    sb = summarize_beam_rows(base_rows)
    return {
        "delta_per_item_pp": round(sa["per_item"] - sb["per_item"], 2),
        "delta_official_macro10_pp": round(sa["official_macro10"] - sb["official_macro10"], 2),
        "delta_steps_mean": round(sa["telemetry"]["steps_mean"] - sb["telemetry"]["steps_mean"], 2),
        "delta_step0_bytes_mean": round(sa["telemetry"]["step0_bytes_mean"] - sb["telemetry"]["step0_bytes_mean"], 1),
        "delta_kv_cache_pp": round(sa["telemetry"]["kv_cache_pct"] - sb["telemetry"]["kv_cache_pct"], 2),
        "delta_kv_cache_20probe_norm_pp": round(
            sa["telemetry"]["kv_cache_pct_20probe_normalized"] - sb["telemetry"]["kv_cache_pct_20probe_normalized"],
            2,
        ),
        "delta_reader_usd_per_probe": round(
            sa["telemetry"]["reader_usd_per_probe"] - sb["telemetry"]["reader_usd_per_probe"],
            5,
        ),
        "delta_probe_latency_s_mean": round(
            sa["telemetry"]["probe_latency_s_mean"] - sb["telemetry"]["probe_latency_s_mean"],
            2,
        ),
        "paired_per_item": BES.paired_beam_bootstrap(arm_rows, base_rows, "item", B=10_000, seed=seed),
        "paired_official": BES.paired_beam_bootstrap(arm_rows, base_rows, "off", B=10_000, seed=seed),
        "cat_delta_per_item_pp": {
            k: round(sa["cats_per_item"][k] - sb["cats_per_item"][k], 2) for k in sa["cats_per_item"]
        },
        "cat_delta_official_pp": {
            k: round(sa["cats_official"][k] - sb["cats_official"][k], 2) for k in sa["cats_official"]
        },
    }


def _make_synthetic_ci_conv() -> tuple[dict, dict]:
    """Minimal zero-`runs/` conversation + probe fixture for clean-clone CI `dry-check`."""
    chat = []
    mid = 1
    for b in range(1, 5):
        batch_msgs = []
        for k in range(4):
            u_text = (
                f"Batch {b} turn {k}: always prefer concise markdown tables; schedule latency target is 300ms."
                if k == 0
                else f"Batch {b} turn {k}: updated schedule milestone v{b}.{k} for service pipeline."
            )
            a_text = f"Recorded batch {b} turn {k} schedule milestone and latency target."
            batch_msgs.append({"id": mid, "role": "user", "content": u_text, "time_anchor": f"March {b}, 2024"})
            mid += 1
            batch_msgs.append({"id": mid, "role": "assistant", "content": a_text, "time_anchor": f"March {b}, 2024"})
            mid += 1
        chat.append(batch_msgs)
    conv = {
        "conversation_id": "12",
        "chat": chat,
        "time_anchors": {str(b): f"March {b}, 2024" for b in range(1, 5)},
        "probing_questions": {
            "information_extraction": [
                {
                    "question": "What schedule latency target did I specify?",
                    "rubric": ["300ms"],
                    "ideal_answer": "300ms",
                    "source_chat_ids": [1],
                }
            ]
        },
    }
    probe = UC.extract_probes([conv])[0]
    return conv, probe


# --------------------------------------------------------------------------- $0 Offline Verification (`--dry-check`)
def run_dry_check() -> dict:
    assert LEDGER.dry, "dry-check must run with LEDGER.dry = True ($0 offline safety)"
    assert UC.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {UC.go_main_sha()}"
    settled_before = LEDGER.settled()

    # Zero-`runs/` split disjointness check against committed reference JSON reports
    assert set(BES.VIRGIN_SPLITS["100k"]) == {str(i) for i in range(11, 21)}
    assert set(BES.VIRGIN_SPLITS["500k"]) == {"21", "30", "34", "35"}
    assert set(BES.VIRGIN_SPLITS["1m"]) == {"11", "12", "16", "17", "18", "21", "22", "23", "25", "28"}
    unified_ref = json.loads(UNIFIED_REF_JSON.read_text(encoding="utf-8"))
    assert set(str(x) for x in unified_ref["scales"]["500k_13conv_pool_r50_260"]["cids"]) == set(R50_260_500K_POOL)
    ablation_ref = json.loads(ABLATION_REF_JSON.read_text(encoding="utf-8"))
    prior_60_pids_by_scale = ablation_ref["sampling_protocol"]["beam_heldout_slice"]["probe_ids_by_scale"]
    prior_60_conv_pairs = {
        (sc, pid.split("_", 1)[0].lstrip("c"))
        for sc, pids in prior_60_pids_by_scale.items()
        for pid in pids
    }
    for sc in SCALES:
        assert not (set(UNSEEN_CIDS[sc]) & set(DEV_CIDS))
        assert not (set(UNSEEN_CIDS[sc]) & set(BES.VIRGIN_SPLITS[sc]))
    assert not (set(UNSEEN_CIDS["500k"]) & set(R50_260_500K_POOL))
    assert not ({(sc, cid) for sc in SCALES for cid in UNSEEN_CIDS[sc]} & prior_60_conv_pairs)

    raw_data_present = all(BES.BEAM_DATA_PATHS[sc].exists() for sc in SCALES)
    if raw_data_present:
        selected_pids, disj = verify_disjointness_and_sample_probes(seed=SEED)
        assert disj["zero_overlap_with_dev"] is True
        assert disj["zero_overlap_with_virgin_480"] is True
        assert disj["zero_overlap_with_r50_260"] is True
        assert disj["zero_overlap_with_prior_60_ablation"] is True

        probes_by_scale = ensure_cached_probe_nuggets_manifest(selected_pids)
        geom = compute_unseen_det_geometry()
        print("=== $0 Deterministic D_det Geometry on 12 Unseen Conversations ($0 Offline Audit) ===")
        for sc in SCALES:
            g = geom[f"beam_{sc}_unseen6"]
            print(
                f"  BEAM-{sc.upper():4s} unseen-6 | L1={g['l1_bytes']['min']:6,d}..{g['l1_bytes']['max']:6,d} B "
                f"(med={g['l1_bytes']['median']:8,.1f} B, inline@96k={g['inline_at_96kb_pct']:5.1f}%) | "
                f"L2_med={g['l2_bytes']['median']:6,.1f} B | Pins_med={g['pin_bytes']['median']:6,.1f} B | "
                f"build={g['build_ms_mean']:.1f} ms ($0.00)"
            )
            assert g["inline_at_96kb_pct"] == 100.0, f"Expected 100% L1 inline <= 96 kB on unseen {sc}, got {g}"
        sample_pairs = [
            (
                load_beam_convs(sc, [probes_by_scale[sc][selected_pids[sc][0]]["conv_id"]])[0],
                probes_by_scale[sc][selected_pids[sc][0]],
            )
            for sc in SCALES
        ]
    else:
        assert SUMMARY_OUT.exists(), f"Missing committed summary report: {SUMMARY_OUT}"
        committed = json.loads(SUMMARY_OUT.read_text(encoding="utf-8"))
        disj = committed["disjointness_audit"]
        assert disj["zero_overlap_with_dev"] is True
        assert disj["zero_overlap_with_virgin_480"] is True
        assert disj["zero_overlap_with_r50_260"] is True
        assert disj["zero_overlap_with_prior_60_ablation"] is True
        selected_pids = committed["sampling_protocol"]["probe_ids_by_scale"]
        assert sum(len(v) for v in selected_pids.values()) == 60
        geom = committed["deterministic_d_det_geometry_unseen_12convs"]
        sample_pairs = [_make_synthetic_ci_conv()]

    # Verify Step-0 prompt assembly & in-loop tools across all 4 cells of the $0 D_det 2x2 factorial ($0)
    for sample_conv, sample_probe in sample_pairs:
        det_diary = DVL.build_deterministic_dgraph(sample_conv)

        # Cell 1 & Cell 2: M0-FTS5 & Det-Pins-Only
        with WB.M0FTS5Runtime(sample_conv) as m0_rt:
            s0_m0 = WB.step0_messages_m0_fts5(m0_rt, sample_probe)
            assert s0_m0[0]["content"] == WB.SYSTEM_M0_FTS5
            assert "ACTIVE STANDING USER INSTRUCTIONS" not in s0_m0[1]["content"]
            assert "L1 DIARY SPINE" not in s0_m0[1]["content"]

            p_blk, p_meta = RDA.render_pins_only_block(det_diary)
            assert "scan_d_all" not in p_blk
            assert p_meta["bytes"] <= UP.PIN_BUDGET

        # Cell 3: Det-Spine-Only @ 96 kB
        with ConfigurableDetDGraphRuntime(sample_conv, det_diary, include_pins=False, l1_inline_budget=96_000) as rt_so:
            msgs_so, _ = RDA.step0_messages_configurable(rt_so, sample_probe)
            assert msgs_so[0]["content"] == RDA.SYSTEM_SPINE_ONLY
            assert "ACTIVE STANDING USER INSTRUCTIONS" not in msgs_so[1]["content"]
            assert "L2 MACRO-SESSION SPINE" in msgs_so[1]["content"]
            assert "$0 deterministic D_det" in msgs_so[1]["content"]
            assert "L1 DIARY SPINE" in msgs_so[1]["content"]
            assert rt_so.l1_inline is True
            assert rt_so.pin_meta["bytes"] == 0

        # Cell 4: Full Det-DGraph @ 96 kB (verify byte-exact parity with UP.step0_messages on DeterministicDGraphRuntime)
        with DVL.DeterministicDGraphRuntime(sample_conv, det_diary) as rt_full, ConfigurableDetDGraphRuntime(
            sample_conv, det_diary, include_pins=True, l1_inline_budget=96_000
        ) as rt_cfg_full:
            msgs_full = UP.step0_messages(rt_full, sample_probe)
            msgs_cfg, _ = RDA.step0_messages_configurable(rt_cfg_full, sample_probe)
            assert msgs_full == msgs_cfg, "ConfigurableDetDGraphRuntime(include_pins=True) must match DeterministicDGraphRuntime byte-for-byte"
            assert "ACTIVE STANDING USER INSTRUCTIONS" in msgs_full[1]["content"]
            assert "L2 MACRO-SESSION SPINE" in msgs_full[1]["content"]
            assert "L1 DIARY SPINE" in msgs_full[1]["content"]
            st: dict = {"default_scope": "user", "question": sample_probe["question"]}
            for act_obj in (
                {"action": "search_m0", "query": "schedule"},
                {"action": "read_turns", "turn_indices": [0, 1]},
                {"action": "scan_timeline", "query": "schedule", "batch_range": [1, 5]},
                {"action": "scan_d_all", "query": "schedule"},
                {"action": "inspect_d_closure", "batches": [1, 2]},
                {"action": "date_diff", "d1": "2024-01-10", "d2": "2024-03-15"},
            ):
                obs, _ = rt_full.tool(act_obj, st)
                assert len(obs) > 20

    # Verify DryRunCall blocks live API dispatch
    blocked = False
    try:
        LEDGER.reserve(make_glm_reader_body([{"role": "user", "content": "hi"}]))
    except UC.DryRunCall:
        blocked = True
    assert blocked, "DryRunCall must block LEDGER.reserve in dry mode"
    assert abs(LEDGER.settled() - settled_before) < 1e-12, "dry-check must spend $0.0000!"

    print(
        f"[dry-check] ALL PASS ($0.0000 spend): go_main_sha256_ok=True ({UC.go_main_sha()[:16]}...), "
        f"100% disjointness across dev/virgin_480/r50_260/prior_60 verified, "
        f"N=60 unseen stratified balanced sample (30 @ 500K + 30 @ 1M; 5/conv, 3/cat/scale), "
        f"4/4 D_det 2x2 factorial runtimes & 6 tools verified!",
        flush=True,
    )
    return {
        "ok": True,
        "go_main_sha256": UC.go_main_sha(),
        "go_main_sha256_ok": UC.go_main_ok(),
        "selected_pids": selected_pids,
        "disjointness": disj,
        "geometry": geom,
    }


# --------------------------------------------------------------------------- Final Summary Report Builder
def build_summary_report() -> dict:
    assert UC.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {UC.go_main_sha()}"
    selected_pids, disj = verify_disjointness_and_sample_probes(seed=SEED)
    geom = compute_unseen_det_geometry()

    docs_by_arm_scale: dict[str, dict[str, dict]] = {arm: {} for arm in ARMS}
    rows_by_arm_scale: dict[str, dict[str, dict[str, dict]]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for sc in SCALES:
            p = CACHE_DIR / "results" / f"beam_{arm}_{sc}.json"
            doc = json.loads(p.read_text(encoding="utf-8"))
            assert doc.get("status") == "complete" and sorted(doc["rows"].keys()) == sorted(selected_pids[sc])
            docs_by_arm_scale[arm][sc] = doc
            rows_by_arm_scale[arm][sc] = doc["rows"]

    pooled_by_arm = {arm: pool_unseen_rows(rows_by_arm_scale[arm]) for arm in ARMS}

    arm_wall_pooled = {
        arm: float(docs_by_arm_scale[arm]["500k"].get("arm_reader_wall_clock_s") or 0.0)
        for arm in ARMS
    }
    summaries_pooled = {
        arm: summarize_beam_rows(pooled_by_arm[arm], arm_wall_clock_s=arm_wall_pooled[arm])
        for arm in ARMS
    }

    s1 = summaries_pooled["1_no_d_m0_fts5"]
    s2 = summaries_pooled["2_det_pins_only"]
    s3 = summaries_pooled["3_det_spine_only_96k"]
    s4 = summaries_pooled["4_full_det_dgraph_96k"]

    shap_pooled_item = shapley_2x2_det(s1["per_item"], s2["per_item"], s3["per_item"], s4["per_item"])
    shap_pooled_off = shapley_2x2_det(
        s1["official_macro10"], s2["official_macro10"], s3["official_macro10"], s4["official_macro10"]
    )

    paired_pooled = {
        "4_full_det_dgraph_96k_vs_1_no_d_m0_fts5": compare_beam_arms(
            pooled_by_arm["4_full_det_dgraph_96k"], pooled_by_arm["1_no_d_m0_fts5"]
        ),
        "4_full_det_dgraph_96k_vs_2_det_pins_only": compare_beam_arms(
            pooled_by_arm["4_full_det_dgraph_96k"], pooled_by_arm["2_det_pins_only"]
        ),
        "3_det_spine_only_96k_vs_1_no_d_m0_fts5": compare_beam_arms(
            pooled_by_arm["3_det_spine_only_96k"], pooled_by_arm["1_no_d_m0_fts5"]
        ),
        "2_det_pins_only_vs_1_no_d_m0_fts5": compare_beam_arms(
            pooled_by_arm["2_det_pins_only"], pooled_by_arm["1_no_d_m0_fts5"]
        ),
        "4_full_det_dgraph_96k_vs_3_det_spine_only_96k": compare_beam_arms(
            pooled_by_arm["4_full_det_dgraph_96k"], pooled_by_arm["3_det_spine_only_96k"]
        ),
    }

    by_scale_block: dict[str, dict] = {}
    for sc in SCALES:
        s_sc = {arm: summarize_beam_rows(rows_by_arm_scale[arm][sc]) for arm in ARMS}
        by_scale_block[sc] = {
            "n_probes": 30,
            "n_conversations": 6,
            "cids": list(UNSEEN_CIDS[sc]),
            "arms": s_sc,
            "shapley_2x2_per_item": shapley_2x2_det(
                s_sc["1_no_d_m0_fts5"]["per_item"],
                s_sc["2_det_pins_only"]["per_item"],
                s_sc["3_det_spine_only_96k"]["per_item"],
                s_sc["4_full_det_dgraph_96k"]["per_item"],
            ),
            "shapley_2x2_official_macro10": shapley_2x2_det(
                s_sc["1_no_d_m0_fts5"]["official_macro10"],
                s_sc["2_det_pins_only"]["official_macro10"],
                s_sc["3_det_spine_only_96k"]["official_macro10"],
                s_sc["4_full_det_dgraph_96k"]["official_macro10"],
            ),
            "paired_comparisons": {
                "4_full_det_dgraph_96k_vs_1_no_d_m0_fts5": compare_beam_arms(
                    rows_by_arm_scale["4_full_det_dgraph_96k"][sc],
                    rows_by_arm_scale["1_no_d_m0_fts5"][sc],
                ),
                "4_full_det_dgraph_96k_vs_2_det_pins_only": compare_beam_arms(
                    rows_by_arm_scale["4_full_det_dgraph_96k"][sc],
                    rows_by_arm_scale["2_det_pins_only"][sc],
                ),
                "3_det_spine_only_96k_vs_1_no_d_m0_fts5": compare_beam_arms(
                    rows_by_arm_scale["3_det_spine_only_96k"][sc],
                    rows_by_arm_scale["1_no_d_m0_fts5"][sc],
                ),
                "2_det_pins_only_vs_1_no_d_m0_fts5": compare_beam_arms(
                    rows_by_arm_scale["2_det_pins_only"][sc],
                    rows_by_arm_scale["1_no_d_m0_fts5"][sc],
                ),
                "4_full_det_dgraph_96k_vs_3_det_spine_only_96k": compare_beam_arms(
                    rows_by_arm_scale["4_full_det_dgraph_96k"][sc],
                    rows_by_arm_scale["3_det_spine_only_96k"][sc],
                ),
            },
        }

    # Direct comparison of Spine-on-top-of-Pins effect vs prior D_llm 2x2 ablation (-1.63 pp distraction loss)
    prior_ablation = json.loads(ABLATION_REF_JSON.read_text(encoding="utf-8"))
    prior_shap_item = prior_ablation["ablation_a_component_decomposition"]["pooled_60"]["shapley_2x2_per_item"]
    prior_shap_off = prior_ablation["ablation_a_component_decomposition"]["pooled_60"]["shapley_2x2_official"]
    det_add_spine_item = shap_pooled_item["det_spine_marginal_given_pins_pp"]
    det_add_spine_off = shap_pooled_off["det_spine_marginal_given_pins_pp"]

    summary = {
        "schema_version": "smash.beam_independent_det_ablation_summary.v1",
        "experiment": "P1-1-beam-independent-unseen-det-dgraph-2x2-ablation",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": (
            "Independent, 100% zero-overlap 2x2 factorial component ablation of the final $0-write "
            "deterministic D_det configuration (smash-det-dgraph-v1, T_fold = 96,000 B, PinBudget = 16,000 B, "
            "$0.00 write-time LLM, 0 embeddings) on 12 brand-new unseen BEAM-500K and BEAM-1M conversations "
            "(N = 60 stratified probes = 30 @ 500K + 30 @ 1M, seed = 20261210)."
        ),
        "det_spine_version": DVL.DET_SPINE_VERSION,
        "zero_embeddings": True,
        "zero_scale_branches": True,
        "write_time_llm_calls": 0,
        "write_time_llm_usd": 0.0,
        "t_fold_bytes": UP.L1_INLINE_BUDGET,
        "pin_budget_bytes": UP.PIN_BUDGET,
        "go_main_sha256": UC.go_main_sha(),
        "go_main_sha256_ok": UC.go_main_ok(),
        "disjointness_verification": disj,
        "sampling_protocol": {
            "seed": SEED,
            "workers": WORKERS,
            "n_total": 60,
            "n_scales": 2,
            "scales": list(SCALES),
            "per_scale": 30,
            "per_category_per_scale": 3,
            "per_category_total": 6,
            "per_conversation": 5,
            "n_distinct_conversations": 12,
            "reader_model": GLM,
            "reader_reasoning_effort": "max",
            "official_judge_model": DS,
            "judge_temperature": 0,
            "probe_ids_by_scale": selected_pids,
        },
        "unseen_det_geometry": geom,
        "pooled_unseen_60": {
            "n_probes": 60,
            "n_clusters": 12,
            "arms": summaries_pooled,
            "shapley_2x2_per_item": shap_pooled_item,
            "shapley_2x2_official_macro10": shap_pooled_off,
            "paired_comparisons": paired_pooled,
        },
        "by_scale": by_scale_block,
        "summary_distraction_check_vs_dllm": {
            "prior_dllm_60_ablation": {
                "spine_marginal_given_pins_per_item_pp": prior_shap_item["spine_marginal_given_pins_pp"],
                "spine_marginal_given_pins_official_pp": prior_shap_off["spine_marginal_given_pins_pp"],
                "shapley_pins_per_item_pp": prior_shap_item["shapley_pins_pp"],
                "shapley_spine_per_item_pp": prior_shap_item["shapley_spine_pp"],
                "interaction_synergy_per_item_pp": prior_shap_item["interaction_synergy_pp"],
            },
            "independent_unseen_ddet_60_ablation": {
                "det_spine_marginal_given_pins_per_item_pp": det_add_spine_item,
                "det_spine_marginal_given_pins_official_pp": det_add_spine_off,
                "shapley_det_pins_per_item_pp": shap_pooled_item["shapley_det_pins_pp"],
                "shapley_det_spine_per_item_pp": shap_pooled_item["shapley_det_spine_pp"],
                "interaction_term_per_item_pp": shap_pooled_item["interaction_term_pp"],
                "eliminates_minus_1p63pp_dllm_distraction_loss_per_item": bool(det_add_spine_item >= 0.0),
                "improves_over_minus_1p63pp_dllm_baseline_per_item": bool(det_add_spine_item > -1.63),
                "improvement_over_dllm_spine_given_pins_per_item_pp": round(det_add_spine_item - (-1.63), 2),
                "paired_full_vs_pins_only_per_item": paired_pooled["4_full_det_dgraph_96k_vs_2_det_pins_only"][
                    "paired_per_item"
                ],
                "paired_full_vs_pins_only_official": paired_pooled["4_full_det_dgraph_96k_vs_2_det_pins_only"][
                    "paired_official"
                ],
            },
        },
        "per_item_grades": [
            {
                "id": f"{sc}:{pid}",
                "scale": sc,
                "probe_id": pid,
                "cid": str(rows_by_arm_scale["4_full_det_dgraph_96k"][sc][pid]["cid"]),
                "category": CAT_ABBR[rows_by_arm_scale["4_full_det_dgraph_96k"][sc][pid]["cat"]],
                "det_l1_bytes": rows_by_arm_scale["4_full_det_dgraph_96k"][sc][pid]["l1_bytes"],
                "det_pin_bytes": rows_by_arm_scale["4_full_det_dgraph_96k"][sc][pid]["pin_bytes"],
                "grades": {
                    arm: {
                        "per_item": round(float(rows_by_arm_scale[arm][sc][pid]["item"]), 6),
                        "official": round(float(rows_by_arm_scale[arm][sc][pid]["off"]), 6),
                        "steps": int(rows_by_arm_scale[arm][sc][pid]["steps"]),
                    }
                    for arm in ARMS
                },
            }
            for sc in SCALES
            for pid in selected_pids[sc]
        ],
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
    if not args or args == ["--dry-check"]:
        if args == ["--dry-check"]:
            run_dry_check()
            return
        raise SystemExit(
            "Usage: run_independent_det_ablation.py <--dry-check|dry-check|run|report|all> [--live] [--arm <arm>]"
        )

    live = "--live" in args
    only_arm: str | None = None
    cleaned: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--live":
            i += 1
            continue
        if a == "--arm" and i + 1 < len(args):
            only_arm = args[i + 1]
            i += 2
            continue
        cleaned.append(a)
        i += 1

    cmd = cleaned[0] if cleaned else "all"
    if cmd in ("--dry-check", "dry-check"):
        run_dry_check()
        return

    selected_pids, _ = verify_disjointness_and_sample_probes(seed=SEED)

    if cmd in ("run", "all"):
        if cmd == "all":
            run_dry_check()
        arms_to_run = (only_arm,) if only_arm else ARMS
        for arm in arms_to_run:
            run_arm_both_scales(arm, selected_pids, live=live, workers=WORKERS)

    if cmd in ("report", "all") and only_arm is None:
        build_summary_report()
        return

    if cmd not in ("run", "report", "all"):
        raise SystemExit(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
