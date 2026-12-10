#!/usr/bin/env python3
"""BEAM 100K-1M $0 Deterministic D-Graph (D_det) vs $0.20/conv LLM-Diary D-Graph (D_llm) Ablation.

Resolves peer-reviewer critique asking why BEAM 100K-1M uses a ~$0.20/conv write-time LLM Diary
converger (D_llm) when BEAM-10M and external QA use a $0 write-time deterministic index (D_det),
and whether a single fixed, zero-branch runtime works across all scales with $0 deterministic D_det:

  "Dgraph 有三种构建方式，和 'single fixed / no per-dataset branching' 的说法冲突。BEAM 100K–1M 用 LLM 日记，
   BEAM-10M 用确定性 Segmented-L2，外部问答用会话头确定性生成。审稿人自然会问：既然 $0 的确定性索引在 10M 上更好，
   为什么 1M 还要花 $0.20 用 LLM 日记？最好在 BEAM 100K–1M 上补跑一次确定性索引。"

Controlled Head-to-Head Protocol (100% paired probe-for-probe on the exact 60-probe held-out slice
from `experiments/beam-unified/reports/dgraph_ablation_summary.json`, seed=20261209, 20 probes/scale
across 100K / 500K / 1M, 6 probes/category across all 10 BEAM categories, 22 distinct conversations;
identical `zai/glm-5.3-flash` `reasoning_effort="max"` reader & `catsco/deepseek-flash` `T=0` judge):
  1. `1_no_d_m0_fts5`    ($0.00/conv write): Lossless M0 SQLite FTS5 Pull only (cached anchor: 77.81 / 74.51)
  2. `det_dgraph_96k`    ($0.00/conv write): $0 Deterministic D_det (Segmented-L2 Macro-Epochs & Session
                         Cards + Mechanical L1 Sub-Block Spine with TF-IDF entities/proper-nouns/quotes/
                         metrics/event-dates + $0 Deterministic Standing-Instruction/Preference/Update
                         Frontier Pins <= 16 kB, under the EXACT SAME unified_pull.Runtime, SYSTEM_UNIFIED,
                         in-loop tools, and T_fold = 96,000 B byte-folding threshold; 0 LLM write calls,
                         0 embeddings, 0 scale branches!)
  3. `4_full_dgraph_96k` (~$0.20/conv write): LLM-Draft Diary/Wiki D_llm (cached anchor: 81.47 / 76.93)

Hard Safety & Write Boundaries:
  - LEDGER defaults to dry=True ($0 offline mode); paid calls require explicit `--live`.
  - Pre-dispatch flock-safe hard spend cap: $0.85 USD in `runs/beam-unified/ledger_det_vs_llm.jsonl`.
  - Writes ONLY to:
      1. experiments/beam-unified/run_det_vs_llm_spine.py
      2. runs/beam-unified/ledger_det_vs_llm.jsonl and runs/beam-unified/cache_det_vs_llm/
      3. experiments/beam-unified/reports/beam_det_vs_llm_spine_summary.json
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
import re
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

# --------------------------------------------------------------------------- Paths, Models & Hard Budget Cap
RUN_DIR = BES.RUN_DIR
LEDGER_PATH = RUN_DIR / "ledger_det_vs_llm.jsonl"
CACHE_DIR = RUN_DIR / "cache_det_vs_llm"
LOCK_PATH = CACHE_DIR / "ledger.lock"

ABLATION_REF_JSON = HERE / "reports" / "dgraph_ablation_summary.json"
UNIFIED_REF_JSON = HERE / "reports" / "beam_unified_summary.json"
SUMMARY_OUT = HERE / "reports" / "beam_det_vs_llm_spine_summary.json"

HARD_CAP_USD = 0.85
WORKERS = 12
SEED = 20261209

MAGPIE_URL = BES.MAGPIE_URL
MAGPIE_AUTH = BES.MAGPIE_AUTH
GLM = BES.GLM
DS = BES.DS
PRICE = {GLM: BES.PRICE[GLM], DS: BES.PRICE[DS]}
VIRGIN_SPLITS = BES.VIRGIN_SPLITS
BEAM_DATA_PATHS = BES.BEAM_DATA_PATHS
BEAM_10M_PATH = ROOT / "runs" / "beam-v2" / "raw" / "beam_10m.json"
BEAM_10M_HELDOUT_CIDS = ("3", "4", "5", "6", "7", "8", "9", "10")
DIARY_DIRS = BES.DIARY_DIRS
CACHED_M0_FILES = BES.CACHED_M0_FILES
CACHED_FULL_PULL_FILES = BES.CACHED_FULL_PULL_FILES
CACHED_ABLATION_RESULTS_DIR = RUN_DIR / "cache_dgraph_ablation" / "results"
CAT_ABBR = BES.CAT_ABBR

READONLY_100K_NUGGET_DIRS = (RUN_DIR / "cache_dgraph_ablation" / "judge_beam" / "100k_official_nuggets",) + BES.BASE_READONLY_100K_NUGGET_DIRS
READONLY_100K_EQ_DIRS = (RUN_DIR / "cache_dgraph_ablation" / "judge_beam" / "100k_official_eq",) + BES.BASE_READONLY_100K_EQ_DIRS
READONLY_SCALE_JUDGE_ROOTS = BES.READONLY_SCALE_JUDGE_ROOTS


# --------------------------------------------------------------------------- $0 Deterministic D_det Extractor Constants
DET_SPINE_VERSION = "smash-det-dgraph-v1"
DET_TITLE_MAX_BYTES = 68
DET_USER_TEXT_MAX_BYTES = 340
DET_ASST_TEXT_MAX_BYTES = 140
DET_MAX_TURNS_PER_NODE = 3

_STOP_SPINE = UP._STOP | frozenset(
    "im ive id ill dont doesnt didnt cant wont youre youve theyve were weve lets heres thats whats "
    "trying want need help like make using used use work working worked project projects system systems "
    "issue issues problem problems error errors setup code data process time step steps way sure figure "
    "get set implement implementing implementation optimize optimizing optimization improve improving "
    "improvement handle handling ensure ensuring manage managing build building create creating design "
    "designing test testing check checking look looking currently specific specifically different various "
    "multiple new good best great thanks thank please however example hello hi sorry got let yes no "
    "here there then when where while but if so because since though although maybe perhaps really "
    "actually basically essentially pretty quite bit lot thing things stuff something anything everything "
    "kinda sorta gonna wanna thinking wondering curious worried concerned unsure cool sounds".split()
)

_SENT_START_SKIP = frozenset(
    "Let Got No Yes Yeah Yep Ok Okay Cool Nice Great Right Sure Perfect Awesome Alright Hmm Oh Ah Plus "
    "Sounds Here But Then Do So If When What Why How Maybe Also Still First Next Finally And Or As Living Given "
    "Having Starting Using Looking Thinking Trying Seeing Making Keeping Being Since While Because After "
    "Before During Without Within Overall Meanwhile Instead Actually Basically Essentially Anyway Thanks "
    "Thank Please Hello Hi Hey I Im Ive Id Ill My We Our You Your It Its That Thats This These Those "
    "January February March April May June July August September October November December".split()
)

_BACKTICK_RE = re.compile(r"`([A-Za-z0-9_.:/ +-]{2,40})`")
_QUOTED_RE = re.compile(r"(?:^|[\s(\[:,])'([A-Za-z0-9][A-Za-z0-9_.:/ +-]{2,40})'(?=$|[\s).,;:!?\]])")
_DQUOTED_RE = re.compile(r'"([A-Za-z0-9][A-Za-z0-9_.:/ +-]{2,40})"')
_PROPER_RE = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*(?:\s+[A-Z0-9][A-Za-z0-9_.-]*){0,2})\b")
_METRIC_TOKEN_RE = re.compile(
    r"(?:\$\d+(?:,\d{3})*(?:\.\d+)?[KkMmBb]?|\b\d+(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?%|"
    r"\b\d+-year-old\b|\b[A-Za-z]+[-_./]\d+[A-Za-z0-9._-]*\b|"
    r"\b\d+(?:\.\d+)?\s*(?:ms|fps|GB|MB|TB|KB|grams?|g|kg|lbs?|oz|km|miles?|hours?|hrs?|mins?|minutes?|days?|weeks?|months?|years?)\b)",
    re.I,
)
_BOLD_HEADING_RE = re.compile(r"\*\*([A-Za-z0-9][^*\n]{2,44})\*\*")

_FOLLOWUP_TURN_RE = re.compile(
    r"^(?:thanks|thank\s+you|that\s+sounds|sounds\s+(?:good|great|like|fair|solid|helpful)|"
    r"that's\s+(?:a\s+)?(?:great|good|helpful|interesting|fair|solid|useful|clear|makes)|"
    r"yeah|yes\b|yep|ok\b|okay|cool\b|great\b|got\s+it|makes\s+sense|hmm|right\b|good\s+point|sure\b|perfect|awesome|"
    r"i\s+see\b|alright|nice\b|interesting|oh\s+ok|ah\b|so\s+(?:basically|if\s+i|should\s+i|do\s+i|would|what)|"
    r"also\b|and\s+(?:what|how|do|should|if|for)|what\s+about\b|how\s+about\b|do\s+i\s+need\s+to\b|should\s+i\s+also\b|"
    r"can\s+you\s+(?:also|give\s+me\s+more|elaborate|explain\s+more|break\s+that))",
    re.I,
)

_FILLER_LEAD_RE = re.compile(
    r"^(?:hi\b[,\s]*|hello\b[,\s]*|hey\b[,\s]*|ok\s+cool[,\s]*|okay[,\s]*|ok[,\s]+|hmm[,\s]*|"
    r"thanks[^.!?]{0,45}[.!?,]\s*|thank\s+you[^.!?]{0,45}[.!?,]\s*|"
    r"that\s+sounds[^.!?]{0,55}[.!?,]\s*|that's\s+(?:a\s+)?(?:solid|great|good|interesting|helpful)[^.!?]{0,40}[.!?,]\s*(?:actually[,\s]*)?|"
    r"yeah[,\s]+|yes[,\s]+|"
    r"i'm\s+(?:kinda|sorta|pretty|a\s+bit|really)?\s*(?:worried|curious|wondering|thinking|interested|concerned|unsure|not\s+sure)\s*(?:about|that|if|whether|how|of)?\s*|"
    r"i\s+was\s+(?:wondering|thinking\s+of|curious\s+about)\s*(?:if|whether|how)?\s*|"
    r"i've\s+been\s+thinking\s+(?:of|about)\s*)+",
    re.I,
)

_STANDING_INSTR_RE = re.compile(
    r"^(?:please\s+)?(?:always|never|whenever|from\s+now\s+on|going\s+forward|in\s+(?:the\s+)?future|"
    r"make\s+sure\s+(?:to\s+always|you\s+always)|remember\s+to\s+always)\b"
    r"|(?:^|[.!;]\s+)(?:please\s+)?(?:always|never)\s+(?:provide|include|use|format|give|mention|specify|report|"
    r"confirm|verify|show|list|highlight|summarize|separate|express|state|cite|keep|avoid|write|respond|display|"
    r"round|convert|outline|break\s+down|note|add|attach|present|flag)\b",
    re.I,
)

_PREFERENCE_RE = re.compile(
    r"\b(?:i\s+prefer|i'd\s+prefer|my\s+preference|i\s+like\s+to\b|i'd\s+rather|i\s+favor|"
    r"important\s+(?:thing\s+)?for\s+me\s+is|as\s+someone\s+who\b|"
    r"fit\s+my\s+[\w\s,-]{2,35}\s+(?:attitude|style|approach)|suits?\s+my\s+style|my\s+usual\s+style)\b",
    re.I,
)

_CONTRA_CLAIM_RE = re.compile(
    r"\b(?:i've\s+never|i\s+have\s+never|i\s+never\s+(?:met|used|did|had|went|worked|visited|tried|heard|said|"
    r"been|mentioned|owned|lived|took|attended|bought|started)|never\s+having\s+met)\b",
    re.I,
)

_UPDATE_MARKER_RE = re.compile(
    r"\b(?:rescheduled|moved\s+(?:the|my|our)|changed\s+(?:from|to|my|the)|updated\s+(?:from|to|my|the)|"
    r"switched\s+(?:from|to)|increased\s+(?:from|to|by)|decreased\s+(?:from|to|by)|raised\s+(?:from|to)|"
    r"lowered\s+(?:from|to)|reduced\s+(?:from|to)|bumped\s+(?:up|to)|instead\s+of|no\s+longer|"
    r"now\s+(?:earning|making|living|working|using|targeting|at\s+\$?[\d,.]+))\b",
    re.I,
)

_SCHEDULE_MARKER_RE = re.compile(
    r"\b(?:schedule|scheduled|meeting|deadline|appointment|webinar|conference|timeline|calendar|rescheduled)\b",
    re.I,
)

_WHEN_TRIGGER_RE = re.compile(r"\bwhen(?:ever)?\s+i\s+ask\s+(?:about|for)\s+([^.!?;]{3,60})", re.I)


# --------------------------------------------------------------------------- Flock-Safe Pre-Dispatch Ledger & Gateway
class DetAblationLedger(BES.AblationLedger):
    """Flock-safe pre-dispatch spend ledger writing strictly to `runs/beam-unified/ledger_det_vs_llm.jsonl`."""

    def __init__(self, path: Path = LEDGER_PATH, lock_path: Path = LOCK_PATH, cap: float = HARD_CAP_USD, dry: bool = True):
        super().__init__(path=path, lock_path=lock_path, cap=cap, dry=dry, price=PRICE)

    def spend_summary(self) -> dict:
        base = super().spend_summary()
        return {"ledger_path": base["ledger_path"], "write_time_index_llm_usd": 0.0, **{k: v for k, v in base.items() if k != "ledger_path"}}


LEDGER = DetAblationLedger(dry=True)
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
    ledger: DetAblationLedger = LEDGER,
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


def load_exact_60_probe_ids() -> dict[str, list[str]]:
    """Extract the exact 60 probe IDs (20/scale @ 100K/500K/1M, seed=20261209) from `dgraph_ablation_summary.json`."""
    ref = json.loads(ABLATION_REF_JSON.read_text(encoding="utf-8"))
    by_scale = ref["sampling_protocol"]["beam_heldout_slice"]["probe_ids_by_scale"]

    # Cross-check bit-exact reproducibility against seed=20261209 stratified sampling
    rng = random.Random(SEED)
    for scale in ("100k", "500k", "1m"):
        r50_rows = json.loads(CACHED_FULL_PULL_FILES[scale].read_text(encoding="utf-8"))["rows"]
        regen: list[str] = []
        for cat in UC.CATS:
            cands = sorted(pid for pid, r in r50_rows.items() if r["cat"] == cat)
            regen.extend(sorted(rng.sample(cands, 2)))
        assert regen == list(by_scale[scale]), f"Probe slice mismatch on {scale}: {regen} != {by_scale[scale]}"

    return {sc: list(by_scale[sc]) for sc in ("100k", "500k", "1m")}


# --------------------------------------------------------------------------- $0 Deterministic D_det Graph Builder
def _extract_det_candidates(text: str) -> tuple[list[str], list[str]]:
    """Extract (special_entities_and_metrics, general_terms) from raw text at $0 (zero LLM, zero embeddings)."""
    clean = UC.SYNTH_MARKER_RE.sub("", text)
    prose = re.sub(r"```[\s\S]*?```", " ", clean)
    specials: list[str] = []
    general: list[str] = []

    for rx in (_BACKTICK_RE, _QUOTED_RE, _DQUOTED_RE):
        for m in rx.finditer(prose):
            val = " ".join(m.group(1).split()).strip(".,;:!?")
            if 2 <= len(val) <= 42 and val.lower() not in _STOP_SPINE:
                specials.append(val)

    for m in _METRIC_TOKEN_RE.finditer(prose):
        val = " ".join(m.group(0).split()).strip(".,;:!?")
        if 2 <= len(val) <= 34 and val.lower() not in _STOP_SPINE:
            specials.append(val)

    for m in _PROPER_RE.finditer(prose):
        raw_val = " ".join(m.group(1).split())
        if not raw_val or len(raw_val) < 2 or len(raw_val) > 40:
            continue
        parts = [p for p in raw_val.split() if p]
        while parts and (parts[0] in _SENT_START_SKIP or parts[0].lower() in _STOP_SPINE):
            parts.pop(0)
        while parts and parts[-1].lower() in _STOP_SPINE:
            parts.pop()
        if not parts:
            continue
        val = " ".join(parts)
        if len(val) < 2 or val.isdigit() or val in _SENT_START_SKIP or val.lower() in _STOP_SPINE:
            continue
        specials.append(val)

    for w in re.findall(r"[a-z][a-z0-9_-]{3,28}", prose.lower()):
        if w not in _STOP_SPINE:
            general.append(w)

    return specials, general


def _rank_tfidf_terms(
    tf: collections.Counter,
    df: collections.Counter,
    n_docs: int,
    k: int,
    *,
    only_special: bool = False,
) -> list[str]:
    """Rank extracted terms by batch-level TF-IDF with proper-noun/metric boost and substring deduplication."""
    by_low: dict[str, tuple[float, str]] = {}
    for cand, cnt in tf.items():
        cl = cand.lower()
        is_special = (
            any(ch.isupper() for ch in cand)
            or any(ch.isdigit() for ch in cand)
            or "$" in cand
            or "%" in cand
            or " " in cand
            or "." in cand
        )
        if only_special and not is_special:
            continue
        d = df.get(cl, 1)
        if d >= n_docs and cnt < 3 and not is_special:
            continue
        idf = math.log((n_docs + 1.0) / (d + 0.5)) + (0.35 if is_special else 0.0)
        boost = 1.85 if is_special else 1.0
        sc = cnt * idf * boost
        key = (sc, is_special, len(cand), cand)
        prev = by_low.get(cl)
        if prev is None:
            by_low[cl] = (sc, cand)
        else:
            prev_is_sp = any(ch.isupper() or ch.isdigit() for ch in prev[1])
            if key > (prev[0], prev_is_sp, len(prev[1]), prev[1]):
                by_low[cl] = (sc, cand)

    ranked = [v[1] for v in sorted(by_low.values(), key=lambda x: (-x[0], -len(x[1]), x[1]))]
    chosen: list[str] = []
    chosen_low: list[str] = []
    for item in ranked:
        il = item.lower()
        if any(il == prev or (len(il) >= 4 and il in prev.split()) for prev in chosen_low):
            continue
        chosen.append(item)
        chosen_low.append(il)
        if len(chosen) >= k:
            break
    return chosen


def _extract_asst_highlights(asst_text: str, max_items: int = 6) -> list[str]:
    """Deterministically extract bolded headings or backticked identifiers from Assistant turns ($0)."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _BOLD_HEADING_RE.finditer(asst_text or ""):
        h = " ".join(m.group(1).split()).strip(" :-.,;")
        hl = h.lower()
        if 2 <= len(h) <= 42 and hl not in seen and hl not in _STOP_SPINE:
            seen.add(hl)
            out.append(h)
            if len(out) >= max_items:
                return out
    for m in _BACKTICK_RE.finditer(asst_text or ""):
        h = " ".join(m.group(1).split()).strip(" :-.,;")
        hl = h.lower()
        if 2 <= len(h) <= 36 and hl not in seen and hl not in _STOP_SPINE:
            seen.add(hl)
            out.append(h)
            if len(out) >= max_items:
                return out
    return out


def _segment_batch_turns(turns: list[dict], b_tis: list[int]) -> list[list[int]]:
    """Scale-branchless $0 discourse sub-block grouper (<= 3 turns/node; atomic standing rules & contradiction claims)."""
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_toks: set[str] = set()

    for ti in b_tis:
        u_clean = " ".join(UC.SYNTH_MARKER_RE.sub("", turns[ti]["user_text"]).split())
        rday = turns[ti]["real_date"]
        is_atomic = bool(_STANDING_INSTR_RE.search(u_clean) or _CONTRA_CLAIM_RE.search(u_clean))
        toks = set(UP._tiered_toks(u_clean, max_terms=16))

        if is_atomic:
            if cur:
                groups.append(cur)
            groups.append([ti])
            cur, cur_toks = [], set()
            continue

        has_new_date_or_money = bool(UP.event_dates(u_clean, rday)) or ("$" in u_clean)
        is_followup = bool(cur) and len(cur) < DET_MAX_TURNS_PER_NODE and (
            bool(_FOLLOWUP_TURN_RE.match(u_clean))
            or (len(u_clean) < 120 and len(toks & cur_toks) >= 1)
            or (len(cur) < 2 and len(toks & cur_toks) >= 2 and not has_new_date_or_money)
        )
        if is_followup:
            cur.append(ti)
            cur_toks |= toks
        else:
            if cur:
                groups.append(cur)
            cur = [ti]
            cur_toks = set(toks)

    if cur:
        groups.append(cur)
    return groups


def build_deterministic_dgraph(conv: dict, n_epochs_target: int = 5) -> dict:
    """Build $0-write, zero-embedding, zero-scale-branch Deterministic D-Graph `D_det` from raw M0 turns.

    Produces the exact `{conv_id, nodes, edges, det_meta}` hypergraph schema consumed by `unified_pull.Runtime`:
      - Mechanical L1 sub-blocks with ISO event_dates, TF-IDF proper-nouns/entities/quotes/metrics, and lead anchors
      - Segmented-L2 Macro-Epochs (`E01..E_m`) and per-session `B1..B_last` batch cards (`beam10m_spine.py` recipe)
      - $0 deterministic standing-instruction (`instruction`), preference (`preference`), metric/schedule, and
        `contradiction_claim` node tags
      - $0 deterministic `continues`, `corrects` (same-trigger rule updates & explicit rare-entity updates), and
        cross-batch rare-entity `supplements` edges for `Cl_T(S)` graph closure
    """
    t0 = time.perf_counter()
    m0 = UC.build_m0_store(conv)
    turns = m0["turns"]
    batches = m0["batches"]
    n_b = len(batches)

    raw_blocks: list[dict] = []
    df_b: collections.Counter = collections.Counter()
    b_tf: dict[int, collections.Counter] = {}

    for b in batches:
        bn = int(b["batch_num"])
        rday = b.get("real_date") or b["iso_date"]
        groups = _segment_batch_turns(turns, b["turn_indices"])
        tf_batch: collections.Counter = collections.Counter()
        seen_b: set[str] = set()

        for s_i, g_tis in enumerate(groups):
            tf_sub: collections.Counter = collections.Counter()
            special_sub: list[str] = []
            for ti in g_tis:
                sp, gen = _extract_det_candidates(turns[ti]["user_text"])
                for s_it in sp:
                    if s_it not in special_sub:
                        special_sub.append(s_it)
                for c in set(sp + gen):
                    tf_sub[c] += 1
                    tf_batch[c] += 1
                    seen_b.add(c.lower())
            raw_blocks.append(
                {
                    "bn": bn,
                    "rday": rday,
                    "s_i": s_i,
                    "tis": g_tis,
                    "tf": tf_sub,
                    "specials": special_sub,
                }
            )

        for cl in seen_b:
            df_b[cl] += 1
        b_tf[bn] = tf_batch

    nodes: list[dict] = []
    edges: list[dict] = []
    prev_nid_by_b: dict[int, str] = {}
    node_rare_entities: dict[str, set[str]] = {}
    instr_triggers: list[tuple[str, set[str]]] = []

    for blk in raw_blocks:
        bn = blk["bn"]
        rday = blk["rday"]
        s_i = blk["s_i"]
        g_tis = blk["tis"]
        nid = f"d{bn}_s{s_i}"

        u_parts = [" ".join(UC.SYNTH_MARKER_RE.sub("", turns[ti]["user_text"]).split()) for ti in g_tis]
        u_parts = [p for p in u_parts if p]
        u_joined = " | ".join(u_parts)
        u_first = u_parts[0] if u_parts else ""

        asst_hi: list[str] = []
        for ti in g_tis:
            for h in _extract_asst_highlights(turns[ti]["asst_text"], max_items=6):
                if h not in asst_hi:
                    asst_hi.append(h)
                if len(asst_hi) >= 6:
                    break

        evs: list[str] = []
        for ti in g_tis:
            for iso, _ in UP.event_dates(UC.SYNTH_MARKER_RE.sub("", turns[ti]["user_text"]), rday):
                if iso not in evs:
                    evs.append(iso)

        tags: list[str] = []
        is_instr = bool(_STANDING_INSTR_RE.search(u_joined))
        is_contra = bool(_CONTRA_CLAIM_RE.search(u_joined))
        is_pref = bool(_PREFERENCE_RE.search(u_joined))
        is_update = bool(_UPDATE_MARKER_RE.search(u_joined))

        if is_instr:
            tags.append("instruction")
        if is_contra:
            tags.append("contradiction_claim")
        if is_pref:
            tags.append("preference")
        if evs or _SCHEDULE_MARKER_RE.search(u_joined):
            tags.append("schedule")
        if _METRIC_TOKEN_RE.search(u_joined) or is_update:
            tags.append("metric_update")
        if not tags:
            tags.append("session_block")

        top_sp = _rank_tfidf_terms(blk["tf"], df_b, max(1, n_b), k=4, only_special=True)
        top_kw = _rank_tfidf_terms(blk["tf"], df_b, max(1, n_b), k=5, only_special=False)
        lead_u = _FILLER_LEAD_RE.sub("", u_first).strip() or u_first
        if lead_u:
            lead_u = lead_u[0].upper() + lead_u[1:]

        if is_instr:
            # Find exact turn in g_tis carrying the standing rule
            rule_txt = next((p for p in u_parts if _STANDING_INSTR_RE.search(p)), u_first)
            title = UC.clip_utf8(f"Rule: {rule_txt}", DET_TITLE_MAX_BYTES)
        elif is_contra:
            contra_txt = next((p for p in u_parts if _CONTRA_CLAIM_RE.search(p)), u_first)
            title = UC.clip_utf8(f"Claim: {contra_txt}", DET_TITLE_MAX_BYTES)
        else:
            anchors: list[str] = list(evs[:2])
            for item in top_sp + top_kw:
                if len(anchors) >= 3:
                    break
                if item.lower() not in {a.lower() for a in anchors}:
                    anchors.append(item)
            if (not top_sp or UP.YOU_ASST_RE.search(u_joined)) and asst_hi and len(anchors) < 3:
                for ah in asst_hi[:2]:
                    if len(anchors) >= 3:
                        break
                    if ah.lower() not in {a.lower() for a in anchors}:
                        anchors.append(ah)
            anc_str = ", ".join(anchors)
            if anc_str and UC.nb(anc_str) <= 38:
                title = UC.clip_utf8(f"{anc_str} | {lead_u}", DET_TITLE_MAX_BYTES)
            else:
                title = UC.clip_utf8(lead_u or anc_str, DET_TITLE_MAX_BYTES)

        text_body = "[User] " + UC.clip_utf8(u_joined, DET_USER_TEXT_MAX_BYTES)
        if asst_hi:
            text_body += " [Assistant] " + UC.clip_utf8("; ".join(asst_hi), DET_ASST_TEXT_MAX_BYTES)

        mids = [mid for ti in g_tis for mid in turns[ti]["msg_ids"]]
        nodes.append(
            {
                "nid": nid,
                "day": rday,
                "real_day": rday,
                "batch_num": bn,
                "turn_indices": g_tis,
                "msg_ids": mids,
                "tags": tags,
                "title": title,
                "text": text_body,
                "_is_update": is_update,
            }
        )

        if bn in prev_nid_by_b:
            edges.append({"kind": "continues", "source_nid": nid, "target_nid": prev_nid_by_b[bn]})
        prev_nid_by_b[bn] = nid

        # Track rare proper-noun / technical entities for deterministic cross-session supplements/corrects edges
        rare_ents = {
            s.lower()
            for s in blk["specials"]
            if len(s) >= 3
            and not re.fullmatch(r"[\d$,.% -]+", s)
            and s.lower() not in {"ai", "tv", "uk", "us", "eu", "hr", "it", "ui", "api"}
        }
        node_rare_entities[nid] = rare_ents

        if is_instr and not is_contra:
            m_tr = _WHEN_TRIGGER_RE.search(u_joined)
            tr_toks = set(UP._tiered_toks(m_tr.group(1) if m_tr else u_joined, max_terms=8))
            if tr_toks:
                for prev_nid, prev_tr in reversed(instr_triggers):
                    union = len(tr_toks | prev_tr)
                    if union > 0 and (len(tr_toks & prev_tr) / union) >= 0.6:
                        edges.append({"kind": "corrects", "source_nid": nid, "target_nid": prev_nid})
                        break
                instr_triggers.append((nid, tr_toks))

    # Build node-level document frequency of rare entities for sparse deterministic `corrects` & `supplements` edges
    ent_df: collections.Counter = collections.Counter()
    for ents in node_rare_entities.values():
        for e in ents:
            ent_df[e] += 1
    max_ent_df = max(3, int(0.08 * max(1, len(nodes))))

    last_seen_by_ent: dict[str, str] = {}
    for n in nodes:
        nid = n["nid"]
        is_contra = "contradiction_claim" in n["tags"]
        is_upd = bool(n.pop("_is_update", False))
        ents = sorted(e for e in node_rare_entities.get(nid, set()) if ent_df[e] <= max_ent_df)

        linked_targets: set[str] = set()
        for e in ents:
            prev_nid = last_seen_by_ent.get(e)
            if prev_nid and prev_nid != nid and prev_nid not in linked_targets:
                kind = "corrects" if (is_upd and not is_contra and len(linked_targets) == 0) else "supplements"
                edges.append({"kind": kind, "source_nid": nid, "target_nid": prev_nid})
                linked_targets.add(prev_nid)
                if len(linked_targets) >= 2:
                    break
        for e in ents:
            last_seen_by_ent[e] = nid

    # Build Segmented-L2 Macro-Epochs (E01..E_m) + per-batch TF-IDF entity summaries (`beam10m_spine.py` recipe)
    batch_keywords: dict[int, list[str]] = {
        int(b["batch_num"]): _rank_tfidf_terms(b_tf[int(b["batch_num"])], df_b, max(1, n_b), k=7)
        for b in batches
    }
    n_ep_eff = min(max(1, n_b), max(2, min(20, n_epochs_target if n_b <= 15 else 20)))
    per_epoch = max(1, math.ceil(n_b / max(1, n_ep_eff)))
    epochs: list[dict] = []
    for e_i in range(0, n_b, per_epoch):
        b_slice = batches[e_i : e_i + per_epoch]
        e_num = len(epochs) + 1
        e_tf: collections.Counter = collections.Counter()
        for b in b_slice:
            e_tf.update(b_tf[int(b["batch_num"])])
        b_lo = int(b_slice[0]["batch_num"])
        b_hi = int(b_slice[-1]["batch_num"])
        t_lo = b_slice[0]["turn_indices"][0] if b_slice[0]["turn_indices"] else 0
        t_hi = b_slice[-1]["turn_indices"][-1] if b_slice[-1]["turn_indices"] else 0
        epochs.append(
            {
                "epoch_id": f"E{e_num:02d}",
                "batch_lo": b_lo,
                "batch_hi": b_hi,
                "date_lo": b_slice[0].get("real_date") or b_slice[0]["iso_date"],
                "date_hi": b_slice[-1].get("real_date") or b_slice[-1]["iso_date"],
                "turn_lo": t_lo,
                "turn_hi": t_hi,
                "batch_nums": [int(b["batch_num"]) for b in b_slice],
                "keywords": _rank_tfidf_terms(e_tf, df_b, max(1, n_b), k=8),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "conv_id": str(conv["conversation_id"]),
        "nodes": nodes,
        "edges": edges,
        "det_meta": {
            "version": DET_SPINE_VERSION,
            "write_llm_calls": 0,
            "write_llm_usd": 0.0,
            "embeddings": 0,
            "build_ms": elapsed_ms,
            "n_epochs": len(epochs),
            "epochs": epochs,
            "batch_keywords": {str(k): v for k, v in batch_keywords.items()},
        },
    }


class DeterministicDGraphRuntime(UP.Runtime):
    """Exact `unified_pull.Runtime` instantiated over `$0` Deterministic `D_det` (`T_fold = 96,000 B`).

    Zero prompt changes (`UP.SYSTEM_UNIFIED`), zero tool-schema changes (`search_m0`, `read_turns`,
    `scan_timeline`, `scan_d_all`, `inspect_d_closure`, `date_diff`), zero pin-budget changes (`<= 16,000 B`),
    and zero folding-threshold changes (`L1_INLINE_BUDGET = 96,000 B`). Enriches `render_l2_macro_spine`
    with deterministic Macro-Epochs (`E01..E_m`) and per-session TF-IDF entity keywords from `D_det`.
    """

    def __init__(self, conv: dict, det_diary: dict | None = None, *, l1_inline_budget: int = UP.L1_INLINE_BUDGET):
        dgraph = det_diary if det_diary is not None else build_deterministic_dgraph(conv)
        self.det_meta = dgraph.get("det_meta") or {}
        super().__init__(conv, dgraph)
        self.l1_inline_budget = int(l1_inline_budget)
        self.l2_spine = self.render_l2_macro_spine()
        self.l1_spine = self.render_l1_d_spine()
        self.l1_bytes = UC.nb(self.l1_spine)
        self.l1_inline = self.l1_bytes <= self.l1_inline_budget
        self.spine = f"{self.l2_spine}\n\n{self.l1_spine}" if self.l1_inline else self.l2_spine

    def render_l2_macro_spine(self) -> str:
        det_meta = getattr(self, "det_meta", None) or (self.diary.get("det_meta") or {})
        epochs = det_meta.get("epochs") or []
        b_kws = det_meta.get("batch_keywords") or {}
        if not epochs:
            return super().render_l2_macro_spine()

        by_b: dict[int, list[dict]] = collections.defaultdict(list)
        for n in self.nodes:
            by_b[int(n["batch_num"])].append(n)
        corr_per_b: collections.Counter = collections.Counter()
        for e in self.edges:
            if e.get("kind") == "corrects":
                sn = self.meta.get(e.get("source_nid"))
                if sn is not None:
                    corr_per_b[int(sn["batch_num"])] += 1

        b_meta_map = {int(b["batch_num"]): b for b in self.m0["batches"]}
        lines: list[str] = []
        for ep in epochs:
            lines.append(
                f"## {ep['epoch_id']} [B{ep['batch_lo']}..B{ep['batch_hi']} | {ep['date_lo']}..{ep['date_hi']} | "
                f"T{ep['turn_lo']}..T{ep['turn_hi']}] Key: {', '.join(ep['keywords'][:7])}"
            )
            for b in ep["batch_nums"]:
                bm = b_meta_map[b]
                ns = by_b.get(b, [])
                rday = bm.get("real_date") or bm["iso_date"]
                btis = bm["turn_indices"]
                t_span = f"T{btis[0]}..T{btis[-1]}" if btis else "T?"
                if not ns:
                    lines.append(f"[B{b}|{rday}|{t_span}|0n|0corr|tags:-] (no entries)")
                    continue
                tag_cnt: collections.Counter = collections.Counter()
                for n in ns:
                    for tg in UP._tags(n):
                        if tg not in ("session_turn", "session_block"):
                            tag_cnt[tg] += 1
                top_tags = [tg for tg, _ in tag_cnt.most_common(4)] or ["session"]
                kws = b_kws.get(str(b)) or []
                pick_idxs = list(dict.fromkeys([0, len(ns) - 1]))
                titles: list[str] = []
                for pi in pick_idxs:
                    t_clip = UC.clip_utf8(" ".join(str(ns[pi]["title"]).split()), 34)
                    if t_clip and t_clip not in titles:
                        titles.append(t_clip)
                kw_part = f"Key: {', '.join(kws[:6])} | " if kws else ""
                lines.append(
                    f"[B{b}|{rday}|{t_span}|{len(ns)}n|{corr_per_b[b]}corr|tags:{','.join(top_tags)}] "
                    f"{kw_part}{' ; '.join(titles)}"
                )

        last_b = self.batch_nums[-1] if self.batch_nums else 0
        hdr = (
            f"=== L2 MACRO-SESSION SPINE (all {len(self.batch_nums)} sessions B1..B{last_b} across "
            f"{len(epochs)} Macro-Epochs; $0 deterministic D_det; use scan_d_all / scan_timeline / "
            f"inspect_d_closure to drill in) ==="
        )
        return hdr + "\n" + "\n".join(lines)


# --------------------------------------------------------------------------- Exact Official BEAM Judge (Read-Through Cached)
_chk_score_json = BES.chk_score_json


def score_probes_beam(
    scale: str,
    probes: list[dict],
    answers: dict[str, str],
    ledger: DetAblationLedger = LEDGER,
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
        extra_scale_judge_dir=RUN_DIR / "cache_dgraph_ablation" / "judge_beam",
        stats=STATS,
        workers=workers,
    )


# --------------------------------------------------------------------------- Geometry Audit ($0 Offline Across 100K-10M)
def compute_det_vs_llm_geometry(include_10m: bool = True) -> dict:
    """Measure exact bytes(L1), bytes(L2), bytes(Pins), node/edge counts, and build latency for D_det vs D_llm."""
    geom_cache = CACHE_DIR / f"geometry_{DET_SPINE_VERSION}_{'with10m' if include_10m else 'no10m'}.json"
    if geom_cache.exists():
        return json.loads(geom_cache.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}

    for scale, cids in VIRGIN_SPLITS.items():
        convs = load_beam_convs(scale, cids)
        det_per_conv: list[dict] = []
        llm_per_conv: list[dict] = []

        for c in convs:
            cid = str(c["conversation_id"])
            det_diary = build_deterministic_dgraph(c)
            with DeterministicDGraphRuntime(c, det_diary) as drt:
                det_per_conv.append(
                    {
                        "cid": cid,
                        "n_batches": len(drt.batch_nums),
                        "n_turns": len(drt.turns),
                        "n_nodes": len(drt.nodes),
                        "n_edges": len(drt.edges),
                        "build_ms": det_diary["det_meta"]["build_ms"],
                        "write_llm_usd": 0.0,
                        "l1_bytes": drt.l1_bytes,
                        "l2_bytes": UC.nb(drt.l2_spine),
                        "pin_bytes": drt.pin_meta["bytes"],
                        "pins_delivered": drt.pin_meta["delivered"],
                        "inline_at_32kb": drt.l1_bytes <= 32_000,
                        "inline_at_48kb": drt.l1_bytes <= 48_000,
                        "inline_at_96kb": drt.l1_bytes <= 96_000,
                        "inline_at_192kb": drt.l1_bytes <= 192_000,
                    }
                )

            llm_diary = load_beam_diary(scale, cid)
            with UP.Runtime(c, llm_diary) as lrt:
                llm_per_conv.append(
                    {
                        "cid": cid,
                        "n_batches": len(lrt.batch_nums),
                        "n_turns": len(lrt.turns),
                        "n_nodes": len(lrt.nodes),
                        "n_edges": len(lrt.edges),
                        "l1_bytes": lrt.l1_bytes,
                        "l2_bytes": UC.nb(lrt.l2_spine),
                        "pin_bytes": lrt.pin_meta["bytes"],
                        "pins_delivered": lrt.pin_meta["delivered"],
                        "inline_at_96kb": lrt.l1_bytes <= 96_000,
                    }
                )

        def _agg(rows: list[dict]) -> dict:
            l1_v = sorted(x["l1_bytes"] for x in rows)
            l2_v = sorted(x["l2_bytes"] for x in rows)
            pin_v = sorted(x["pin_bytes"] for x in rows)
            res = {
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
                "inline_at_96kb_pct": round(100.0 * sum(1 for x in rows if x["inline_at_96kb"]) / len(rows), 2),
                "per_conv": rows,
            }
            if "build_ms" in rows[0]:
                bms = [float(x["build_ms"]) for x in rows]
                res["build_ms_mean"] = round(float(statistics.mean(bms)), 2)
                res["inline_rate_pct_by_threshold"] = {
                    "32kb": round(100.0 * sum(1 for x in rows if x["inline_at_32kb"]) / len(rows), 2),
                    "48kb": round(100.0 * sum(1 for x in rows if x["inline_at_48kb"]) / len(rows), 2),
                    "96kb": round(100.0 * sum(1 for x in rows if x["inline_at_96kb"]) / len(rows), 2),
                    "192kb": round(100.0 * sum(1 for x in rows if x["inline_at_192kb"]) / len(rows), 2),
                }
            return res

        out[f"beam_{scale}"] = {
            "det_dgraph": _agg(det_per_conv),
            "llm_dgraph": _agg(llm_per_conv),
        }

    if include_10m and BEAM_10M_PATH.exists():
        raw_10m = {str(r["conversation_id"]): r for r in json.loads(BEAM_10M_PATH.read_text(encoding="utf-8"))}
        det_10m: list[dict] = []
        for cid in BEAM_10M_HELDOUT_CIDS:
            if cid not in raw_10m:
                continue
            c = raw_10m[cid]
            det_diary = build_deterministic_dgraph(c)
            with DeterministicDGraphRuntime(c, det_diary) as drt:
                det_10m.append(
                    {
                        "cid": cid,
                        "n_batches": len(drt.batch_nums),
                        "n_turns": len(drt.turns),
                        "n_nodes": len(drt.nodes),
                        "n_edges": len(drt.edges),
                        "build_ms": det_diary["det_meta"]["build_ms"],
                        "write_llm_usd": 0.0,
                        "l1_bytes": drt.l1_bytes,
                        "l2_bytes": UC.nb(drt.l2_spine),
                        "pin_bytes": drt.pin_meta["bytes"],
                        "pins_delivered": drt.pin_meta["delivered"],
                        "inline_at_96kb": drt.l1_bytes <= 96_000,
                    }
                )
        if det_10m:
            l1_v = sorted(x["l1_bytes"] for x in det_10m)
            l2_v = sorted(x["l2_bytes"] for x in det_10m)
            pin_v = sorted(x["pin_bytes"] for x in det_10m)
            out["beam_10m_heldout_same_zero_branch_builder"] = {
                "n_convs": len(det_10m),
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
                "build_ms_mean": round(float(statistics.mean(x["build_ms"] for x in det_10m)), 2),
                "inline_at_96kb_pct": round(100.0 * sum(1 for x in det_10m if x["inline_at_96kb"]) / len(det_10m), 2),
                "folded_to_l2_plus_spine_frame_at_96kb_pct": round(
                    100.0 * sum(1 for x in det_10m if not x["inline_at_96kb"]) / len(det_10m), 2
                ),
                "per_conv": det_10m,
            }

    geom_cache.parent.mkdir(parents=True, exist_ok=True)
    geom_cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------- Live Resumable `det_dgraph_96k` Runner
def run_det_dgraph_scale(
    scale: str,
    target_pids: list[str],
    *,
    live: bool = False,
    workers: int = WORKERS,
) -> dict:
    """Execute `det_dgraph_96k` ($0 write-time LLM, T_fold = 96,000 B) on `target_pids` for one scale."""
    assert UC.go_main_ok(), f"catslog-graph/main.go hash mismatch: {UC.go_main_sha()}"
    out_path = CACHE_DIR / "results" / f"beam_det_dgraph_96k_{scale}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if (
            existing.get("status") == "complete"
            and existing.get("det_spine_version") == DET_SPINE_VERSION
            and sorted(existing.get("rows", {}).keys()) == sorted(target_pids)
        ):
            print(f"[beam det_dgraph_96k {scale}] cached complete ({len(target_pids)} probes)", flush=True)
            return existing

    if not live:
        raise UC.DryRunCall(f"run_det_dgraph_scale({scale}) requires --live")

    convs = load_beam_convs(scale, VIRGIN_SPLITS[scale])
    all_probes = {p["probe_id"]: p for p in UC.extract_probes(convs)}
    probes = [all_probes[pid] for pid in target_pids]
    needed_cids = sorted({p["conv_id"] for p in probes}, key=int)
    convs_sub = [c for c in convs if str(c["conversation_id"]) in set(needed_cids)]

    prev_dry = LEDGER.dry
    LEDGER.dry = False
    phase = f"beam_det_dgraph_96k_{scale}"
    LEDGER.phase = phase
    call_dir = CACHE_DIR / "calls" / phase

    rts: dict[str, DeterministicDGraphRuntime] = {}
    try:
        # Step 1: Build $0 deterministic D_det for each conversation (0 LLM calls, 0 embeddings!)
        settled_before_build = LEDGER.settled()
        for c in convs_sub:
            cid = str(c["conversation_id"])
            det_diary = build_deterministic_dgraph(c)
            rts[cid] = DeterministicDGraphRuntime(c, det_diary, l1_inline_budget=UP.L1_INLINE_BUDGET)
        assert abs(LEDGER.settled() - settled_before_build) < 1e-12, "D_det indexing must spend $0.0000!"

        answers: dict[str, str] = {}
        teles: dict[str, dict] = {}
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
            rt = rts[cid]

            def _mc(step: int, msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                body = make_glm_reader_body(msgs, max_tokens=16384)
                cpath = call_dir / f"{pid}_s{step}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                return call_cached_llm(cpath, body, validator=validator, ledger=LEDGER)

            try:
                ans, tele = UP.answer(rt, p, _mc)
                tele["l2_bytes"] = UC.nb(rt.l2_spine)
                tele["n_det_nodes"] = len(rt.nodes)
                tele["n_det_edges"] = len(rt.edges)
                tele["is_warmup_probe"] = pid in warm_pids
                answers[pid] = ans
                teles[pid] = tele
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[pid] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[pid] = repr(exc)[:300]

        print(
            f"[{phase}] running {len(first_by_cid)} warm-up probes + {len(probes) - len(first_by_cid)} "
            f"cached-prefix probes (workers={workers})...",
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

        s_stat = summarize_beam_rows(rows)
        doc = {
            "status": "complete",
            "arm": "det_dgraph_96k",
            "det_spine_version": DET_SPINE_VERSION,
            "write_llm_usd": 0.0,
            "scale": scale,
            "n_probes": len(rows),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "settled_total_usd": round(LEDGER.settled(), 4),
            "rows": rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[{phase}] COMPLETE in {doc['elapsed_s']}s | item={s_stat['per_item']:.2f}% "
            f"off={s_stat['official']:.2f}% | cumulative_settled=${LEDGER.settled():.4f}",
            flush=True,
        )
        return doc
    finally:
        for r in rts.values():
            r.close()
        LEDGER.dry = prev_dry


# --------------------------------------------------------------------------- Cached Anchor Loaders & Statistical Summaries
def load_cached_anchor_rows(
    source_files: dict[str, Path],
    selected_pids: dict[str, list[str]],
    *,
    has_l1_inline: bool,
    has_pins: bool,
) -> dict[str, dict[str, dict]]:
    """Load exact cached BEAM rows for `1_no_d_m0_fts5` or `4_full_dgraph_96k` with exact L1/L2/Pin byte metadata."""
    by_scale: dict[str, dict[str, dict]] = {}
    for scale, pids in selected_pids.items():
        raw_rows = json.loads(source_files[scale].read_text(encoding="utf-8"))["rows"]
        cids_needed = sorted({str(raw_rows[pid]["cid"]) for pid in pids}, key=int)
        convs = {str(c["conversation_id"]): c for c in load_beam_convs(scale, cids_needed)}

        geom_by_cid: dict[str, dict] = {}
        for cid, conv in convs.items():
            if has_l1_inline:
                diary = load_beam_diary(scale, cid)
                with UP.Runtime(conv, diary) as rt:
                    geom_by_cid[cid] = {
                        "l1_inline": rt.l1_inline,
                        "l1_bytes": rt.l1_bytes,
                        "l2_bytes": UC.nb(rt.l2_spine),
                        "pin_bytes": rt.pin_meta["bytes"] if has_pins else 0,
                        "prefix_bytes": UP.step0_cached_prefix_bytes(rt),
                    }
            else:
                m0 = UC.build_m0_store(conv)
                geom_by_cid[cid] = {
                    "l1_inline": False,
                    "l1_bytes": 0,
                    "l2_bytes": UC.nb(m0["manifest"]),
                    "pin_bytes": 0,
                    "prefix_bytes": UC.nb(WB.SYSTEM_M0_FTS5) + UC.nb(m0["manifest"]) + 2,
                }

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
                "l2_bytes": g["l2_bytes"],
                "pin_bytes": g["pin_bytes"],
                "prefix_bytes": int(r.get("prefix_bytes") or g["prefix_bytes"]),
                "is_warmup_probe": (pid == first_pid_per_cid.get(cid)),
            }
        by_scale[scale] = scale_out
    return by_scale


def load_cached_component_arm(arm_prefix: str, selected_pids: dict[str, list[str]]) -> dict[str, dict[str, dict]]:
    """Load read-only `pins_only` or `spine_only_96k` rows from `cache_dgraph_ablation/results/`."""
    by_scale: dict[str, dict[str, dict]] = {}
    for scale, pids in selected_pids.items():
        doc = json.loads((CACHED_ABLATION_RESULTS_DIR / f"beam_{arm_prefix}_{scale}.json").read_text(encoding="utf-8"))
        assert doc.get("status") == "complete"
        by_scale[scale] = {
            pid: {
                **doc["rows"][pid],
                "off": float(doc["rows"][pid]["off"]),
                "item": float(doc["rows"][pid]["item"]),
                "scale": scale,
                "cluster_id": f"{scale}:c{doc['rows'][pid]['cid']}",
            }
            for pid in pids
        }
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

    # Exact reader inference USD at GLM-5.3-Flash rates ($0.15/M uncached, $0.03/M cached, $0.50/M output)
    uncached_tok = max(0, ptok - ctok)
    reader_usd = (
        uncached_tok * PRICE[GLM]["input"] + ctok * PRICE[GLM]["cache_read"] + otok * PRICE[GLM]["output"]
    ) / 1e6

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
        "delta_l1_bytes_mean": round(sa["telemetry"]["l1_bytes_mean"] - sb["telemetry"]["l1_bytes_mean"], 1),
        "delta_pin_bytes_mean": round(sa["telemetry"]["pin_bytes_mean"] - sb["telemetry"]["pin_bytes_mean"], 1),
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


# --------------------------------------------------------------------------- $0 Offline Verification (`dry-check`)
def run_dry_check() -> dict:
    assert LEDGER.dry, "dry-check must run with LEDGER.dry = True ($0 offline safety)"
    assert UC.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {UC.go_main_sha()}"

    beam_pids = load_exact_60_probe_ids()
    assert sum(len(v) for v in beam_pids.values()) == 60

    # Verify exact grade parity of cached anchor arms against `dgraph_ablation_summary.json`
    ref = json.loads(ABLATION_REF_JSON.read_text(encoding="utf-8"))
    no_d_by_scale = load_cached_anchor_rows(CACHED_M0_FILES, beam_pids, has_l1_inline=False, has_pins=False)
    full_by_scale = load_cached_anchor_rows(CACHED_FULL_PULL_FILES, beam_pids, has_l1_inline=True, has_pins=True)
    pins_by_scale = load_cached_component_arm("pins_only", beam_pids)
    spine_by_scale = load_cached_component_arm("spine_only_96k", beam_pids)

    s_nod = summarize_beam_rows(pool_beam_rows(no_d_by_scale))
    s_ful = summarize_beam_rows(pool_beam_rows(full_by_scale))
    s_pin = summarize_beam_rows(pool_beam_rows(pins_by_scale))
    s_spn = summarize_beam_rows(pool_beam_rows(spine_by_scale))

    ref_arms = ref["ablation_a_component_decomposition"]["pooled_60"]["arms"]
    assert (s_nod["per_item"], s_nod["official"]) == (
        ref_arms["1_no_d_m0_fts5"]["per_item"],
        ref_arms["1_no_d_m0_fts5"]["official"],
    ), s_nod
    assert (s_pin["per_item"], s_pin["official"]) == (
        ref_arms["2_pins_only"]["per_item"],
        ref_arms["2_pins_only"]["official"],
    ), s_pin
    assert (s_spn["per_item"], s_spn["official"]) == (
        ref_arms["3_spine_only_96k"]["per_item"],
        ref_arms["3_spine_only_96k"]["official"],
    ), s_spn
    assert (s_ful["per_item"], s_ful["official"]) == (
        ref_arms["4_full_dgraph_96k"]["per_item"],
        ref_arms["4_full_dgraph_96k"]["official"],
    ), s_ful

    # Measure $0 Deterministic D_det geometry across BEAM 100K, 500K, 1M, and 10M
    geom = compute_det_vs_llm_geometry(include_10m=True)
    print("=== $0 Deterministic D_det vs $0.20/conv LLM-Diary D_llm Geometry ($0 Offline Audit) ===")
    for sc in ("100k", "500k", "1m"):
        gd = geom[f"beam_{sc}"]["det_dgraph"]
        gl = geom[f"beam_{sc}"]["llm_dgraph"]
        print(
            f"  BEAM {sc:4s} | D_det ($0): L1={gd['l1_bytes']['min']:6,d}..{gd['l1_bytes']['max']:6,d} B "
            f"(med={gd['l1_bytes']['median']:8,.1f} B, inline@96k={gd['inline_at_96kb_pct']:5.1f}%, "
            f"pins_med={gd['pin_bytes']['median']:6,.1f} B, build={gd['build_ms_mean']:.1f}ms) | "
            f"D_llm ($0.20): L1_med={gl['l1_bytes']['median']:8,.1f} B"
        )
        assert gd["inline_at_96kb_pct"] == 100.0, f"Expected 100% L1 inline <= 96 kB on {sc}, got {gd}"

    if "beam_10m_heldout_same_zero_branch_builder" in geom:
        g10 = geom["beam_10m_heldout_same_zero_branch_builder"]
        print(
            f"  BEAM 10m  | D_det ($0): L1={g10['l1_bytes']['min']:6,d}..{g10['l1_bytes']['max']:6,d} B "
            f"(med={g10['l1_bytes']['median']:8,.1f} B, inline@96k={g10['inline_at_96kb_pct']:5.1f}% -> "
            f"100% folded L2 + SPINE FRAME, build={g10['build_ms_mean']:.1f}ms)"
        )
        assert g10["inline_at_96kb_pct"] == 0.0, "Expected 0% L1 inline (> 96 kB -> folded) on BEAM-10M"

    # Verify Step-0 assembly & all 6 in-loop tools on DeterministicDGraphRuntime ($0)
    sample_pid = beam_pids["500k"][0]
    sample_cid = str(full_by_scale["500k"][sample_pid]["cid"])
    sample_conv = load_beam_convs("500k", [sample_cid])[0]
    sample_probe = next(p for p in UC.extract_probes([sample_conv]) if p["probe_id"] == sample_pid)
    with DeterministicDGraphRuntime(sample_conv) as drt:
        s0 = UP.step0_messages(drt, sample_probe)
        assert "ACTIVE STANDING USER INSTRUCTIONS" in s0[1]["content"]
        assert "L2 MACRO-SESSION SPINE" in s0[1]["content"]
        assert "L1 DIARY SPINE" in s0[1]["content"]
        assert drt.l1_inline is True
        st: dict = {"default_scope": "user", "question": sample_probe["question"]}
        for act_obj in (
            {"action": "search_m0", "query": "schedule"},
            {"action": "read_turns", "turn_indices": [0, 1]},
            {"action": "scan_timeline", "query": "schedule", "batch_range": [1, 5]},
            {"action": "scan_d_all", "query": "schedule"},
            {"action": "inspect_d_closure", "batches": [1, 2]},
            {"action": "date_diff", "d1": "2024-01-10", "d2": "2024-03-15"},
        ):
            obs, _ = drt.tool(act_obj, st)
            assert len(obs) > 20

    # Verify DryRunCall blocks live API dispatch
    blocked = False
    try:
        LEDGER.reserve(make_glm_reader_body([{"role": "user", "content": "hi"}]))
    except UC.DryRunCall:
        blocked = True
    assert blocked, "DryRunCall must block LEDGER.reserve in dry mode"

    print(
        f"[dry-check] ALL PASS ($0.0000 spend): go_main_ok=True, N_BEAM=60 exact slice match, "
        f"4/4 cached anchor arms bit-exact, D_det 100K/500K/1M 100% inline <=96kB & 10M 100% folded >96kB",
        flush=True,
    )
    return {"ok": True, "beam_pids": beam_pids, "geometry": geom}


# --------------------------------------------------------------------------- Final Report Builder
def build_summary_report() -> dict:
    assert UC.go_main_ok(), f"catslog-graph/main.go SHA-256 mismatch: {UC.go_main_sha()}"
    beam_pids = load_exact_60_probe_ids()
    geom = compute_det_vs_llm_geometry(include_10m=True)

    no_d_by_scale = load_cached_anchor_rows(CACHED_M0_FILES, beam_pids, has_l1_inline=False, has_pins=False)
    full_llm_by_scale = load_cached_anchor_rows(CACHED_FULL_PULL_FILES, beam_pids, has_l1_inline=True, has_pins=True)
    pins_llm_by_scale = load_cached_component_arm("pins_only", beam_pids)
    spine_llm_by_scale = load_cached_component_arm("spine_only_96k", beam_pids)

    det_by_scale: dict[str, dict[str, dict]] = {}
    for sc in ("100k", "500k", "1m"):
        d_doc = json.loads((CACHE_DIR / "results" / f"beam_det_dgraph_96k_{sc}.json").read_text(encoding="utf-8"))
        assert d_doc.get("status") == "complete" and sorted(d_doc["rows"].keys()) == sorted(beam_pids[sc])
        det_by_scale[sc] = d_doc["rows"]

    no_d_pooled = pool_beam_rows(no_d_by_scale)
    det_pooled = pool_beam_rows(det_by_scale)
    full_llm_pooled = pool_beam_rows(full_llm_by_scale)
    pins_llm_pooled = pool_beam_rows(pins_llm_by_scale)
    spine_llm_pooled = pool_beam_rows(spine_llm_by_scale)

    s_nod = summarize_beam_rows(no_d_pooled)
    s_det = summarize_beam_rows(det_pooled)
    s_llm = summarize_beam_rows(full_llm_pooled)
    s_pin = summarize_beam_rows(pins_llm_pooled)
    s_spn = summarize_beam_rows(spine_llm_pooled)

    unified_sum = json.loads(UNIFIED_REF_JSON.read_text(encoding="utf-8"))

    # Cost-effectiveness / write-time amortization summary
    # LLM Diary write cost across BEAM 100K/500K/1M averages ~$0.08 (100K) to ~$0.20-$0.35 (500K-1M) per conv (~$0.20/conv typical)
    llm_gain_item = round(s_llm["per_item"] - s_nod["per_item"], 2)
    det_gain_item = round(s_det["per_item"] - s_nod["per_item"], 2)
    llm_gain_off = round(s_llm["official"] - s_nod["official"], 2)
    det_gain_off = round(s_det["official"] - s_nod["official"], 2)

    summary = {
        "schema_version": "smash.beam_det_vs_llm_spine_summary.v1",
        "experiment": "beam-unified-det-vs-llm-dgraph-ablation",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewer_critique_resolved": (
            "Controlled 60-probe head-to-head comparison on held-out BEAM 100K / 500K / 1M between "
            "(1) No-D (M0-FTS5 only, $0 write), (2) $0 Deterministic D_det (det_dgraph_96k: mechanical "
            "Segmented-L2 Macro-Epochs + TF-IDF/entity/date L1 Sub-Block Spine + $0 deterministic standing-rule "
            "pins <= 16 kB under the single fixed unified_pull.Runtime with T_fold = 96 kB), and "
            "(3) ~$0.20/conv LLM-Draft Diary/Wiki D_llm (4_full_dgraph_96k), holding prompt, tools, reader "
            "(zai/glm-5.3-flash, effort='max'), and official judge (catsco/deepseek-flash, T=0) 100% identical."
        ),
        "zero_embeddings": True,
        "zero_scale_branches": True,
        "det_write_time_llm_calls": 0,
        "det_write_time_llm_usd": 0.0,
        "go_main_sha256": UC.go_main_sha(),
        "go_main_sha256_ok": UC.go_main_ok(),
        "sampling_protocol": {
            "seed": SEED,
            "workers": WORKERS,
            "n_total": 60,
            "per_scale": 20,
            "per_category_per_scale": 2,
            "per_category_total": 6,
            "n_distinct_conversations": len({r["cluster_id"] for r in full_llm_pooled.values()}),
            "reader_model": GLM,
            "reader_reasoning_effort": "max",
            "official_judge_model": DS,
            "judge_temperature": 0,
            "t_fold_bytes": UP.L1_INLINE_BUDGET,
            "pin_budget_bytes": UP.PIN_BUDGET,
            "probe_ids_by_scale": beam_pids,
            "representativeness_vs_full_virgin_480": {
                "slice_60_no_d_per_item": s_nod["per_item"],
                "full_480_no_d_per_item": unified_sum["pooled_virgin_480"]["arms"]["m0_fts5_pull_glm"]["per_item"],
                "slice_60_no_d_official": s_nod["official"],
                "full_480_no_d_official": unified_sum["pooled_virgin_480"]["arms"]["m0_fts5_pull_glm"]["official"],
                "slice_60_llm_dgraph_per_item": s_llm["per_item"],
                "full_480_llm_dgraph_per_item": unified_sum["pooled_virgin_480"]["arms"]["smash_pull_glm"]["per_item"],
                "slice_60_llm_dgraph_official": s_llm["official"],
                "full_480_llm_dgraph_official": unified_sum["pooled_virgin_480"]["arms"]["smash_pull_glm"]["official"],
            },
        },
        "cross_scale_byte_folding_geometry_100k_to_10m": geom,
        "pooled_60": {
            "arms": {
                "1_no_d_m0_fts5": {"write_cost_per_conv_usd": 0.0, **s_nod},
                "2_det_dgraph_96k": {"write_cost_per_conv_usd": 0.0, **s_det},
                "3_llm_full_dgraph_96k": {"write_cost_per_conv_usd": 0.20, **s_llm},
                "ref_llm_pins_only": {"write_cost_per_conv_usd": 0.20, **s_pin},
                "ref_llm_spine_only_96k": {"write_cost_per_conv_usd": 0.20, **s_spn},
            },
            "gain_capture_vs_no_d": {
                "det_gain_per_item_pp": det_gain_item,
                "llm_gain_per_item_pp": llm_gain_item,
                "det_fraction_of_llm_per_item_gain_pct": (
                    round(100.0 * det_gain_item / llm_gain_item, 1) if abs(llm_gain_item) > 1e-6 else None
                ),
                "det_gain_official_pp": det_gain_off,
                "llm_gain_official_pp": llm_gain_off,
                "det_fraction_of_llm_official_gain_pct": (
                    round(100.0 * det_gain_off / llm_gain_off, 1) if abs(llm_gain_off) > 1e-6 else None
                ),
            },
            "paired_comparisons": {
                "det_dgraph_96k_vs_no_d_m0_fts5": compare_beam_arms(det_pooled, no_d_pooled),
                "llm_full_dgraph_96k_vs_det_dgraph_96k": compare_beam_arms(full_llm_pooled, det_pooled),
                "det_dgraph_96k_vs_llm_full_dgraph_96k": compare_beam_arms(det_pooled, full_llm_pooled),
                "llm_full_dgraph_96k_vs_no_d_m0_fts5": compare_beam_arms(full_llm_pooled, no_d_pooled),
            },
        },
        "by_scale": {
            sc: {
                "arms": {
                    "1_no_d_m0_fts5": summarize_beam_rows(no_d_by_scale[sc]),
                    "2_det_dgraph_96k": summarize_beam_rows(det_by_scale[sc]),
                    "3_llm_full_dgraph_96k": summarize_beam_rows(full_llm_by_scale[sc]),
                    "ref_llm_pins_only": summarize_beam_rows(pins_llm_by_scale[sc]),
                    "ref_llm_spine_only_96k": summarize_beam_rows(spine_llm_by_scale[sc]),
                },
                "paired_comparisons": {
                    "det_dgraph_96k_vs_no_d_m0_fts5": compare_beam_arms(det_by_scale[sc], no_d_by_scale[sc]),
                    "llm_full_dgraph_96k_vs_det_dgraph_96k": compare_beam_arms(full_llm_by_scale[sc], det_by_scale[sc]),
                    "det_dgraph_96k_vs_llm_full_dgraph_96k": compare_beam_arms(det_by_scale[sc], full_llm_by_scale[sc]),
                    "llm_full_dgraph_96k_vs_no_d_m0_fts5": compare_beam_arms(full_llm_by_scale[sc], no_d_by_scale[sc]),
                },
            }
            for sc in ("100k", "500k", "1m")
        },
        "per_item_grades": [
            {
                "id": f"{sc}:{pid}",
                "scale": sc,
                "probe_id": pid,
                "cid": str(full_llm_by_scale[sc][pid]["cid"]),
                "category": CAT_ABBR[full_llm_by_scale[sc][pid]["cat"]],
                "det_l1_bytes": det_by_scale[sc][pid]["l1_bytes"],
                "det_pin_bytes": det_by_scale[sc][pid]["pin_bytes"],
                "llm_l1_bytes": full_llm_by_scale[sc][pid]["l1_bytes"],
                "llm_pin_bytes": full_llm_by_scale[sc][pid]["pin_bytes"],
                "grades": {
                    "1_no_d_m0_fts5": {
                        "per_item": round(float(no_d_by_scale[sc][pid]["item"]), 6),
                        "official": round(float(no_d_by_scale[sc][pid]["off"]), 6),
                    },
                    "2_det_dgraph_96k": {
                        "per_item": round(float(det_by_scale[sc][pid]["item"]), 6),
                        "official": round(float(det_by_scale[sc][pid]["off"]), 6),
                    },
                    "3_llm_full_dgraph_96k": {
                        "per_item": round(float(full_llm_by_scale[sc][pid]["item"]), 6),
                        "official": round(float(full_llm_by_scale[sc][pid]["off"]), 6),
                    },
                    "ref_llm_pins_only": {
                        "per_item": round(float(pins_llm_by_scale[sc][pid]["item"]), 6),
                        "official": round(float(pins_llm_by_scale[sc][pid]["off"]), 6),
                    },
                    "ref_llm_spine_only_96k": {
                        "per_item": round(float(spine_llm_by_scale[sc][pid]["item"]), 6),
                        "official": round(float(spine_llm_by_scale[sc][pid]["off"]), 6),
                    },
                },
            }
            for sc in ("100k", "500k", "1m")
            for pid in beam_pids[sc]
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
    if not args:
        raise SystemExit("Usage: run_det_vs_llm_spine.py <dry-check|run|report|all> [--live]")
    live = "--live" in args
    cmd = [a for a in args if a != "--live"][0]

    if cmd == "dry-check":
        run_dry_check()
        return

    beam_pids = load_exact_60_probe_ids()

    if cmd in ("run", "all"):
        if cmd == "all":
            run_dry_check()
        for sc in ("100k", "500k", "1m"):
            run_det_dgraph_scale(sc, beam_pids[sc], live=live, workers=WORKERS)

    if cmd in ("report", "all"):
        build_summary_report()
        return

    if cmd != "run":
        raise SystemExit(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    main()
