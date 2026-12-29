#!/usr/bin/env python3
"""BEAM 60-Probe Compact Delta-Spine + Paged M0 + Validated Closure-SQL Benchmark.

Solves Step-0 prompt-token bloat of `7_p0_p1_uniform_paged_m0_search_16k` (15,900.9 B Step-0,
4,637,992 prompt tokens vs bare `1_no_d_m0_fts5` 3,031.3 B Step-0, 2,683,513 prompt tokens)
without sacrificing retrieval accuracy or P0/P1 invariants:

  - Inherits `AuthorizedM0Snapshot` (Well-Founded Stratified Fixed-Point D closure),
    `search_m0_paged`, `read_turns_verbatim`, `reduce_result_handle`, zero `YOU_ASST_RE`,
    zero query-type routing regexes, and neutral `SearchReceipt`s from
    `UniformPagedM0DiscriminativeRuntime`.
  - Exposes Go-parity validated `query_hypergraph_sql` (`validate_readonly_closure_sql` +
    SQLite `set_authorizer`) over `v_visible_m0`, `v_active_d`, `v_d_observations`, and
    `v_visible_e` materialized strictly from `AuthorizedM0Snapshot`.
  - Replaces the static 16,000 B Step-0 pin dump + 33-line SPINE FRAME (~12 KB combined D text)
    with a Compact L2 Session Map (~830 B, KV-cached) + Compact Delta-Spine
    (`delta_pin_budget_bytes = 3200`) prioritizing standing response rules, supersessions /
    corrections (`corrects` lineage), contradictions, user preferences/constraints, and top
    lexical frontier entries while keeping full `v_active_d` and M0 queryable on demand.

Defaults to `$0` offline reading of `reports/beam60_delta_spine_opt_summary.json`;
pass `--audit-step0` for `$0` 60-probe Step-0 geometry verification, or `--live` to run against
local Magpie (`catsco/deepseek-flash`, `T=0`, isolated cache & ledger, hard cap `$1.50`).
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import importlib
import json
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UC = importlib.import_module("experiments.beam-unified.unified_core")
UP = importlib.import_module("experiments.beam-unified.unified_pull")
BES = importlib.import_module("experiments.beam-unified.beam_eval_shared")
RDA = importlib.import_module("experiments.beam-unified.run_dgraph_ablation")
RDI = importlib.import_module("experiments.beam-unified.run_discriminative_inline_benchmark")
PMS = importlib.import_module("experiments.beam-unified.paged_m0_search")


def _resolve_shared_runs_root() -> Path:
    """Resolve the shared `runs/` directory whether invoked from main checkout or a git worktree."""
    local_runs = ROOT / "runs"
    if (local_runs / "beam-unified" / "cache_discriminative_inline").is_dir():
        return local_runs
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        common_git = Path(proc.stdout.strip())
        if not common_git.is_absolute():
            common_git = (ROOT / common_git).resolve()
        cand = common_git.parent / "runs"
        if (cand / "beam-unified").is_dir():
            return cand
    except Exception:  # noqa: BLE001
        pass
    for parent in ROOT.parents:
        cand = parent / "runs"
        if (cand / "beam-unified" / "cache_discriminative_inline").is_dir():
            return cand
    return local_runs


RUNS_ROOT = _resolve_shared_runs_root()
RUN_DIR = RUNS_ROOT / "beam-unified"
CACHE_DIR = RUN_DIR / "cache_delta_spine_opt"
LEDGER_PATH = RUN_DIR / "ledger_delta_spine_opt.jsonl"
LOCK_PATH = CACHE_DIR / "ledger.lock"
DISC_INLINE_CACHE = RUN_DIR / "cache_discriminative_inline"
SUMMARY_OUT = HERE / "reports" / "beam60_delta_spine_opt_summary.json"

HARD_CAP_USD = 1.50
WORKERS = 12
SEED = 20261209
READER_MODEL = BES.DS
DEFAULT_DELTA_PIN_BUDGET_BYTES = 3200
MAX_DELTA_TOOL_ROUNDS = 6
ARM_DELTA_SPINE_OPT = "8_delta_spine_3200b_paged_m0_closure_sql"

FROZEN_BASELINE_ARMS = (
    "1_no_d_m0_fts5",
    "3_discriminative_16k_inline_llm_d_search",
    "7_p0_p1_uniform_paged_m0_search_16k",
)

BEAM_DATA_PATHS: dict[str, Path] = {
    "100k": RUNS_ROOT / "cleaning-ablation" / "beam_100k.json",
    "500k": RUNS_ROOT / "beam-scale" / "beam_500k.json",
    "1m": RUNS_ROOT / "beam-scale" / "beam_1m.json",
}
DIARY_DIRS: dict[str, Path] = {
    "100k": RUNS_ROOT / "beam-catslog" / "diary",
    "500k": RUNS_ROOT / "beam-scale" / "diary" / "500k",
    "1m": RUNS_ROOT / "beam-scale" / "diary" / "1m",
}
CACHED_FULL_PULL_FILES: dict[str, Path] = {
    "100k": RUNS_ROOT / "beam-r50" / "results" / "s1_100k.json",
    "500k": RUNS_ROOT / "beam-r50" / "results" / "s2_500k.json",
    "1m": RUNS_ROOT / "beam-r50" / "results" / "s3_1m.json",
}

READONLY_100K_NUGGET_DIRS: tuple[Path, ...] = (
    DISC_INLINE_CACHE / "judge_beam" / "100k_official_nuggets",
    RUN_DIR / "cache_dgraph_ablation" / "judge_beam" / "100k_official_nuggets",
    RUN_DIR / "cache_det_vs_llm" / "judge_beam" / "100k_official_nuggets",
    RUNS_ROOT / "beam-r50" / "catslog" / "calls" / "official_nuggets",
    RUNS_ROOT / "beam-watchdog" / "catslog" / "calls" / "official_nuggets",
    RUNS_ROOT / "beam-sota" / "calls" / "official_beam_nuggets",
    RUNS_ROOT / "beam-catslog" / "calls" / "official_nuggets",
)
READONLY_100K_EQ_DIRS: tuple[Path, ...] = (
    DISC_INLINE_CACHE / "judge_beam" / "100k_official_eq",
    RUN_DIR / "cache_dgraph_ablation" / "judge_beam" / "100k_official_eq",
    RUN_DIR / "cache_det_vs_llm" / "judge_beam" / "100k_official_eq",
    RUNS_ROOT / "beam-r50" / "catslog" / "calls" / "official_eq",
    RUNS_ROOT / "beam-watchdog" / "catslog" / "calls" / "official_eq",
    RUNS_ROOT / "beam-sota" / "calls" / "official_beam_eq",
    RUNS_ROOT / "beam-catslog" / "calls" / "official_eq",
)
READONLY_SCALE_JUDGE_ROOTS: tuple[Path, ...] = (
    DISC_INLINE_CACHE / "judge_beam",
    RUN_DIR / "cache_dgraph_ablation" / "judge_beam",
    RUN_DIR / "cache_det_vs_llm" / "judge_beam",
    RUNS_ROOT / "beam-r50" / "scale" / "calls",
    RUNS_ROOT / "beam-watchdog" / "scale" / "calls",
    RUNS_ROOT / "beam-r53-500k" / "scale" / "calls",
    RUNS_ROOT / "beam-r48" / "scale" / "calls",
    RUNS_ROOT / "beam-scale" / "calls",
)

_DELTA_STOPWORDS = frozenset(
    set(UP._STOP)
    | set(RDI._STOPWORDS)
    | {
        "tell",
        "give",
        "share",
        "please",
        "know",
        "explain",
        "describe",
        "talk",
        "mentioned",
        "discussed",
        "brought",
        "related",
    }
)

_STANDING_RESPONSE_RULE_RE = re.compile(
    r"(?:\bstanding\s+(?:instruction|rule|format)\b"
    r"|\balways\s+(?:include|provide|confirm|specify|mention|report|verify|use|format|give|state|list|show|keep|respond|reply|answer|wear|label|sanitize)\b"
    r"|\bnever\s+(?:include|use|mention|omit)\b"
    r"|\bwhen(?:ever)?\s+(?:i\s+ask|asked\s+about)\b"
    r"|\btrigger(?:\s+condition)?\s*:"
    r"|\b(?:24-hour|\butc\b|bullet\s+points?)\b"
    r"|\bkeep\s+responses?\s+short\b)",
    re.I,
)
_GLOBAL_FORMAT_RULE_RE = re.compile(
    r"(?:\b(?:24-hour|\butc\b|json|markdown|bullet\s+points?)\b|\bkeep\s+responses?\s+short\b|\bevery\s+response\b|\ball\s+responses\b)",
    re.I,
)
_DELTA_LINEAGE_TAGS = frozenset(
    {
        "contradiction_claim",
        "correction",
        "supersedes",
        "metric_update",
        "update",
        "state_change",
        "status_change",
    }
)
_PREF_CONSTRAINT_TAGS = frozenset(
    {
        "preference",
        "constraint",
        "convention",
        "standing_instruction",
        "decision",
        "boundary",
    }
)

DELTA_SPINE_ACTIONS = UP.ACTIONS | {"query_hypergraph_sql", "reduce_result_handle"}

_DELTA_TOOL_DOCS = """- {"action": "search_m0", "query": "<keywords>", "scope": "user" (default) | "assistant" | "all", "mode": "ranked" (default) | "exact_conjunction", "order": "relevance" (default) | "chronological", "batch": null | <int>, "batch_range": null | [b_lo, b_hi], "cursor": null | "<pm0c1:...>"} -> paged turns (12/page) with ReadExcerpt previews + SearchReceipt (exact_matches, unread_batches, next_cursor, result_handle).
- {"action": "read_turns", "turn_indices": [<int>, ...], "cursor": null | "<cursor>"} -> verbatim turns (User + Assistant), 18,000 B/page; ask for at most 5 turns per call.
- {"action": "scan_d_all", "query": "<keywords>", "tag": null | "<tag>", "batch_range": null | [b_lo, b_hi], "cursor": null | "<cursor>"} -> tiered IDF search across ALL active Diary entries (<= 120/page, <= 18 KB) + CompletenessReceipt.
- {"action": "scan_timeline", "query": null | "<keywords>", "batch": null | <int>, "batch_range": null | [b_lo, b_hi]} -> hybrid batch-stratified timeline across B1..B_last (or batch_range) of verbatim user turns + Diary digests (<= 20 KB).
- {"action": "inspect_d_closure", "nids": [<nid>, ...] | null, "query": null | "<keywords>", "batches": null | [<int>, ...], "all_days": false, "cursor": null} -> transitive graph closure Cl_T(S) or batch-stratified Diary overview.
- {"action": "query_hypergraph_sql", "sql": "SELECT ... FROM v_visible_m0 | v_active_d | v_d_observations WHERE ... LIMIT 40"} -> read-only closure-filtered SQL over `v_visible_m0(turn_idx, batch_num, event_date, user_text, asst_text)`, `v_active_d(nid, batch_num, event_date, turn_span, tags, is_pref, title, text)`, and `v_d_observations(obs_id, turn_idx, batch_num, event_date, role, metric_raw, metric_val, snippet)`; Porter-stemmed `fts_match(turn_idx, '<keywords>')` is available. Always verify matched turns with `read_turns`.
- {"action": "reduce_result_handle", "result_handle": "<rh1:...>", "op": "count_turns" | "count_batches" | "count_distinct_entities" | "sum_quantity", "unit": null | "<USD|...>", "dedup_key": "turn_idx" | "batch_num" | "event_key" | "mention"} -> exact unpaged reduction over a `search_m0` result_handle.
- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates."""

_OLD_TOOL_DOCS_SPAN = UP.SYSTEM_UNIFIED[
    UP.SYSTEM_UNIFIED.index('- {"action": "search_m0"') : UP.SYSTEM_UNIFIED.index('Answer: {"action": "final"')
]

SYSTEM_DELTA_SPINE = (
    UP.SYSTEM_UNIFIED.replace(
        "Tools (at most 8 tool steps, then you must answer):",
        f"Tools (at most {MAX_DELTA_TOOL_ROUNDS} tool steps, then you must answer):",
    ).replace(_OLD_TOOL_DOCS_SPAN, _DELTA_TOOL_DOCS + "\n")
)


_LOCAL_CONV_CACHE: dict[str, dict[str, dict]] = {}
_LOCAL_CONV_LOCK = threading.Lock()


def load_beam_convs_from_runs(scale: str, cids: list[str] | tuple[str, ...]) -> list[dict]:
    with _LOCAL_CONV_LOCK:
        if scale not in _LOCAL_CONV_CACHE:
            rows = json.loads(BEAM_DATA_PATHS[scale].read_text(encoding="utf-8"))
            _LOCAL_CONV_CACHE[scale] = {str(r["conversation_id"]): r for r in rows}
        by_id = _LOCAL_CONV_CACHE[scale]
    return [by_id[str(c)] for c in cids]


def load_beam_diary_from_runs(scale: str, cid: str) -> dict:
    return json.loads((DIARY_DIRS[scale] / f"conv_{cid}.json").read_text(encoding="utf-8"))


def select_beam_stratified_probes_from_runs(per_cat_per_scale: int = 2, seed: int = SEED) -> dict[str, list[str]]:
    """Exact mirror of `RDA.select_beam_stratified_probes` bound to resolved `RUNS_ROOT`."""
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


def make_delta_spine_validator(step: int) -> Callable[[str], str | None]:
    def _val(txt: str) -> str | None:
        raw = str(txt or "").strip()
        try:
            obj = json.loads(raw)
        except Exception:  # noqa: BLE001
            try:
                obj = UC.parse_json_loose(raw)
            except Exception as exc:  # noqa: BLE001
                return f"bad_json:{exc}"[:80]
            if isinstance(obj, dict) and obj.get("action") == "final":
                return "unclosed_final_json"
        if not isinstance(obj, dict):
            return "not_dict"
        act = obj.get("action")
        if step == 0 and act == "final":
            return "no_step0_final"
        if act not in DELTA_SPINE_ACTIONS:
            return f"bad_action:{act}"[:80]
        if act == "query_hypergraph_sql":
            err = RDI.validate_readonly_closure_sql(str(obj.get("sql") or ""))
            return f"invalid_closure_sql:{err}"[:120] if err else None
        if act == "reduce_result_handle":
            rh = str(obj.get("result_handle") or "").strip()
            if not rh.startswith("rh1:"):
                return "invalid_result_handle"
        if act == "final" and step > 0:
            resp = str(obj.get("response") or "").strip()
            if not resp:
                return "empty_final_response"
            if resp.endswith(("(", ",", ":", "—", "-")):
                return "truncated_final_response_mid_clause"
        return None

    return _val


class DeltaSpinePagedM0Runtime(RDI.UniformPagedM0DiscriminativeRuntime):
    """Compact Delta-Spine (<= 3,200 B) + AuthorizedM0Snapshot Paged Search + Go-Parity Closure SQL."""

    def __init__(
        self,
        conv: dict,
        comp_llm_diary: dict,
        *,
        delta_pin_budget_bytes: int = DEFAULT_DELTA_PIN_BUDGET_BYTES,
    ):
        super().__init__(conv, comp_llm_diary)
        self.delta_pin_budget_bytes = int(delta_pin_budget_bytes)
        if self.delta_pin_budget_bytes <= 0:
            raise ValueError("delta_pin_budget_bytes must be > 0")

        # Disable static 16 KiB Step-0 pin dump; Step-0 uses query-focused Compact Delta-Spine <= 3,200 B.
        self.include_pins = False
        self.conv_block = ""
        self.l1_inline = False
        self.compact_l2_spine = self.render_compact_l2_spine()
        self.spine = self.compact_l2_spine

        self._standing_rule_clusters = self._build_standing_rule_clusters()
        self._fts_helper_db = sqlite3.connect(":memory:", check_same_thread=False)
        self._fts_match_cache: dict[str, frozenset[int]] = {}
        try:
            self._init_authorized_closure_sql_views()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        try:
            if getattr(self, "_fts_helper_db", None) is not None:
                self._fts_helper_db.close()
                self._fts_helper_db = None
        finally:
            super().close()

    @staticmethod
    def _extract_content_terms(raw_query: str) -> list[str]:
        raw_str = str(raw_query or "").strip()
        if not raw_str:
            return []
        toks = [t for t, _, _ in PMS.analyze_text_with_offsets(raw_str, analyzer="unicode_exact", for_query=True)]
        content = [t for t in toks if t.lower() not in _DELTA_STOPWORDS and len(t) >= 2]
        return list(dict.fromkeys(content or toks))[:16]

    def render_compact_l2_spine(self) -> str:
        """Question-independent 1-line-per-session L2 macro map with session tags (~1.2 KB mean; KV-cached)."""
        by_b: dict[int, list[dict]] = collections.defaultdict(list)
        for n in self.nodes:
            by_b[int(n["batch_num"])].append(n)
        corr_per_b: collections.Counter = collections.Counter()
        for e in self.edges:
            if e.get("kind") == "corrects":
                sn = self.meta.get(e.get("source_nid"))
                if sn is not None:
                    corr_per_b[int(sn["batch_num"])] += 1

        lines: list[str] = []
        for b_meta in self.m0["batches"]:
            b = int(b_meta["batch_num"])
            ns = by_b.get(b, [])
            rday = b_meta.get("real_date") or b_meta["iso_date"]
            btis = [ti for ti in b_meta["turn_indices"] if ti in self.auth_snapshot.authorized_turn_ids]
            t_span = f"T{btis[0]}..T{btis[-1]}" if btis else "T?"
            if not ns:
                lines.append(f"[B{b}|{rday}|{t_span}|0n|0corr|tags:-] -")
                continue
            tag_cnt: collections.Counter = collections.Counter()
            for n in ns:
                for tg in UP._tags(n):
                    if tg != "session_turn":
                        tag_cnt[tg] += 1
            top_tags = [tg for tg, _ in tag_cnt.most_common(3)] or ["session"]
            pick_idxs = list(dict.fromkeys([0, len(ns) - 1]))
            titles: list[str] = []
            for pi in pick_idxs:
                t_clip = UC.clip_utf8(" ".join(str(ns[pi].get("title") or "").split()), 28)
                if t_clip and t_clip not in titles:
                    titles.append(t_clip)
            lines.append(
                f"[B{b}|{rday}|{t_span}|{len(ns)}n|{corr_per_b[b]}corr|tags:{','.join(top_tags)}] {' ; '.join(titles)}"
            )
        last_b = self.batch_nums[-1] if self.batch_nums else 0
        hdr = f"=== L2 MACRO-SESSION SPINE (B1..B{last_b}; 1 line/session) ==="
        return hdr + "\n" + "\n".join(lines)

    @staticmethod
    def _is_standing_response_rule(n: dict) -> bool:
        tgs = UP._tags(n)
        if "standing_instruction" in tgs:
            return True
        if not any(t in UP.INSTR_TAGS for t in tgs):
            return False
        title = str(n.get("title") or "")
        # Inspect title + pre-compaction primary [User] lead only (never [Assistant] or [Compacted conditions:])
        raw_txt = str(n.get("text") or "").split("[Compacted conditions:", 1)[0].split("[Assistant]", 1)[0]
        lead = f"{title} {raw_txt[:180]}"
        return bool(_STANDING_RESPONSE_RULE_RE.search(lead))

    def _build_standing_rule_clusters(self) -> list[dict]:
        """Extract & frontier-compact genuine standing response rules (excluding static life-fact filler)."""
        rule_cands: dict[str, dict] = {}
        for n in self.nodes:
            if self._is_standing_response_rule(n):
                rule_cands[str(n["nid"])] = n

        cand_nids = set(rule_cands.keys())
        superseded: set[str] = set()
        children: dict[str, list[str]] = collections.defaultdict(list)
        for e in self.edges:
            if e.get("kind") != "corrects":
                continue
            u, v = RDI._edge_endpoints(e)
            if u in cand_nids and v in cand_nids and u != v:
                if "contradiction_claim" not in UP._tags(rule_cands[u]):
                    superseded.add(v)
                    children[u].append(v)

        def _span_bounds(nid: str) -> tuple[int, int]:
            vis = {nid}
            q = collections.deque([nid])
            t_lo, t_hi = 10**9, -1
            while q:
                cur = q.popleft()
                tis = UP._tis(rule_cands[cur]) or RDI._node_turns(rule_cands[cur])
                if tis:
                    t_lo = min(t_lo, min(tis))
                    t_hi = max(t_hi, max(tis))
                for ch in children.get(cur, ()):
                    if ch not in vis:
                        vis.add(ch)
                        q.append(ch)
            return t_lo, t_hi

        clusters: list[dict] = []
        for n in self.nodes:
            nid = str(n["nid"])
            if nid not in cand_nids or nid in superseded:
                continue
            toks = UP._rule_tokens(n)
            t_lo, t_hi = _span_bounds(nid)
            merged = False
            if toks:
                for cl in clusters:
                    ct = cl["tokens"]
                    if ct and (len(toks & ct) / len(toks | ct)) >= 0.65:
                        cl["head"] = n
                        cl["first_turn"] = min(cl["first_turn"], t_lo)
                        cl["last_turn"] = max(cl["last_turn"], t_hi)
                        cl["tokens"] = toks
                        cl["member_nids"].add(nid)
                        merged = True
                        break
            if not merged:
                combined = f"{n.get('title', '')} {n.get('text', '')}"
                is_universal = bool(_GLOBAL_FORMAT_RULE_RE.search(combined))
                clusters.append(
                    {
                        "head": n,
                        "first_turn": t_lo,
                        "last_turn": t_hi,
                        "tokens": toks,
                        "is_universal": is_universal,
                        "member_nids": {nid},
                    }
                )
        return clusters

    def _node_discriminative_tier(self, n: dict) -> tuple[str, float]:
        nid = str(n["nid"])
        tgs = set(UP._tags(n))
        txt = str(n.get("text") or "")
        has_corr = bool(self.corr_by_src.get(nid))
        if has_corr or (tgs & _DELTA_LINEAGE_TAGS) or ("[Compacted conditions:" in txt):
            return "DELTA", 1.45
        if tgs & _PREF_CONSTRAINT_TAGS:
            return "PREF", 1.25
        return "D", 1.00

    def _fmt_delta_entry(self, kind: str, n: dict, *, body_bytes: int, span_override: str | None = None) -> str:
        nid = str(n["nid"])
        cr = ("|corr->" + ",".join(self.corr_by_src[nid])) if self.corr_by_src.get(nid) else ""
        if span_override:
            sp = span_override
        else:
            tis = UP._tis(n) or RDI._node_turns(n)
            sp = f"T{tis[0]}..T{tis[-1]}" if len(tis) > 1 else (f"T{tis[0]}" if tis else "T?")
        title = " ".join(str(n.get("title") or "").split())
        if body_bytes <= 0:
            return f"- [{kind}|{nid}|B{n['batch_num']}|{UP.node_day(n)}|{sp}{cr}] {title}"
        raw_txt = " ".join(str(n.get("text") or "").split())
        if "[Compacted conditions:" in raw_txt and body_bytes >= 115:
            head_txt, tail_txt = raw_txt.split("[Compacted conditions:", 1)
            body = (
                UC.clip_utf8(head_txt.strip(), max(80, body_bytes - 75))
                + " [Compacted conditions:"
                + UC.clip_utf8(tail_txt, 110)
            )
        else:
            body = UC.clip_utf8(raw_txt, body_bytes)
        return f"- [{kind}|{nid}|B{n['batch_num']}|{UP.node_day(n)}|{sp}{cr}] {title}: {body}"

    def select_and_render_delta_spine(self, question: str) -> tuple[str, dict]:
        """Pack active standing rules + title-only Delta/Spine Frame strictly within <= 3,200 B while preserving MAP vs RULE separation."""
        budget = self.delta_pin_budget_bytes
        rules_hdr = "=== ACTIVE STANDING USER INSTRUCTIONS & RULES (frontier-compacted; apply ONLY if question matches trigger) ==="
        frame_hdr = (
            f"=== SPINE FRAME (top relevant L1 Diary, supersession & [PREF] entries across {len(self.batch_nums)} sessions "
            f"in time order; call scan_d_all for exhaustive search) ==="
        )
        receipt_reserve = 260

        if not self.nodes:
            pin_rc = '[PinReceipt: delivered=0/0 active rules; passive preferences searchable via scan_d_all(query, tag="preference")]'
            delta_rc = (
                f"[DeltaSpineReceipt: rules=0/0 delta_entries=0 active_d=0 bytes=0/{budget}; "
                f"full closure via scan_d_all / query_hypergraph_sql]"
            )
            out = f"{rules_hdr}\n(none recorded)\n{pin_rc}\n\n{frame_hdr}\n(no matching Diary entries)\n{delta_rc}"
            return out, {
                "bytes": UC.nb(out),
                "budget_bytes": budget,
                "rules_delivered": 0,
                "rules_total": 0,
                "delta_entries_delivered": 0,
                "active_d_total": 0,
                "delivered_nids": [],
            }

        # 1) Compute $0 dual-view (word + char-3gram) IDF + SQLite Porter FTS5 lexical scores across active D
        doc_texts = [
            f"{n.get('title', '')} {n.get('text', '')} {' '.join(UP._tags(n))}"
            for n in self.nodes
        ]
        idf_scores = RDI._dual_view_idf_scores(str(question or ""), doc_texts)
        fts_hits = self._query_diary_fts(str(question or ""), limit=28, only_pref=False)
        fts_pref_hits = set(self._query_diary_fts(str(question or ""), limit=12, only_pref=True))
        fts_bonus_by_idx: dict[int, float] = {}
        for rank, idx in enumerate(fts_hits):
            fts_bonus_by_idx[idx] = 0.35 / (1.0 + 0.25 * rank)
        for idx in fts_pref_hits:
            fts_bonus_by_idx[idx] = fts_bonus_by_idx.get(idx, 0.0) + 0.15

        q_score_by_nid: dict[str, float] = {}
        for idx, n in enumerate(self.nodes):
            nid = str(n["nid"])
            q_score_by_nid[nid] = idf_scores[idx] + fts_bonus_by_idx.get(idx, 0.0)

        top_seeds = sorted(
            (nid for nid, sc in q_score_by_nid.items() if sc > 0.0),
            key=lambda nid: -q_score_by_nid[nid],
        )[:8]
        propagated = dict(q_score_by_nid)
        for u in top_seeds:
            base_u = q_score_by_nid[u]
            for v, edge in self.closure_adj.get(u, ()):
                if edge.get("kind") in ("corrects", "requires") and v in propagated:
                    propagated[v] = max(propagated[v], 0.55 * base_u)

        delivered_nids: set[str] = set()
        used = UC.nb(rules_hdr) + 1 + UC.nb(frame_hdr) + 3

        # 2) Section 1: Genuine Standing Response Rules (~450-1,050 B total across entire conversation)
        rule_sub_cap = max(1250, int(budget * 0.46))
        scored_rules: list[tuple[float, int, dict]] = []
        for idx_r, cl in enumerate(self._standing_rule_clusters):
            rsc = max(propagated.get(m_nid, 0.0) for m_nid in cl["member_nids"])
            univ_bonus = 0.08 if cl["is_universal"] else 0.0
            scored_rules.append((rsc * 2.0 + univ_bonus, idx_r, cl))
        scored_rules.sort(key=lambda x: (-x[0], int(x[2]["head"].get("batch_num") or 0), x[1]))

        rules_delivered = 0
        rule_used = 0
        rule_lines_chrono: list[tuple[int, int, str]] = []
        for _, idx_r, cl in scored_rules:
            head = cl["head"]
            t_lo, t_hi = cl["first_turn"], cl["last_turn"]
            sp = (
                f"T{t_lo}..T{t_hi}"
                if (t_lo < 10**9 and t_hi > t_lo)
                else (f"T{t_lo}" if t_lo < 10**9 else (UP._span(head)))
            )
            raw_rtxt = " ".join(str(head.get("text") or "").split())
            base_rule_ln = f"- [{head['nid']}|B{head['batch_num']}|{UP.node_day(head)}|{sp}] {head['title']}"
            if "[Compacted conditions:" in raw_rtxt:
                _, tail_c = raw_rtxt.split("[Compacted conditions:", 1)
                ln = f"{base_rule_ln} [Compacted conditions:{UC.clip_utf8(tail_c, 110)}"
            else:
                ln = base_rule_ln
            ln_b = UC.nb(ln) + 1
            if used + ln_b + receipt_reserve > budget or rule_used + ln_b > rule_sub_cap:
                continue
            used += ln_b
            rule_used += ln_b
            rules_delivered += 1
            rule_lines_chrono.append((int(head.get("batch_num") or 0), idx_r, ln))
            delivered_nids |= set(cl["member_nids"])
        rule_lines_chrono.sort(key=lambda x: (x[0], x[1]))
        rule_lines = [x[2] for x in rule_lines_chrono] or ["(none recorded)"]

        # 3) Section 2: Title-Only Delta & Frontier SPINE FRAME (max 11 high-SNR lines; MAP only, zero Assistant prose)
        candidates: list[tuple[float, str, dict]] = []
        for n in self.nodes:
            nid = str(n["nid"])
            if nid in delivered_nids:
                continue
            base_sc = propagated.get(nid, 0.0)
            tier, mult = self._node_discriminative_tier(n)
            min_floor = 0.075 if tier in ("DELTA", "PREF") else 0.115
            if base_sc < min_floor:
                continue
            eff_sc = base_sc * mult + (0.08 if tier == "DELTA" else (0.04 if tier == "PREF" else 0.0))
            candidates.append((eff_sc, tier, n))

        candidates.sort(key=lambda x: (-x[0], int(x[2].get("batch_num") or 0), str(x[2]["nid"])))

        batch_counts: dict[int, int] = collections.defaultdict(int)
        admitted_tier_b: list[tuple[int, str, str, dict]] = []
        for _, tier, n in candidates:
            if len(admitted_tier_b) >= 11:
                break
            b = int(n.get("batch_num") or 0)
            if batch_counts[b] >= 2 and tier == "D":
                continue
            nid = str(n["nid"])
            cr = ("|corr->" + ",".join(self.corr_by_src[nid])) if self.corr_by_src.get(nid) else ""
            tis = UP._tis(n) or RDI._node_turns(n)
            sp = f"T{tis[0]}..T{tis[-1]}" if len(tis) > 1 else (f"T{tis[0]}" if tis else "T?")
            pt = "[PREF] " if tier == "PREF" else ("[DELTA] " if tier == "DELTA" else "")
            title = " ".join(str(n.get("title") or "").split())
            ln = f"[{nid}|{UP.node_day(n)}|B{n['batch_num']}|{sp}{cr}] {pt}{title}"
            ln_b = UC.nb(ln) + 1
            if used + ln_b + receipt_reserve > budget:
                continue
            used += ln_b
            batch_counts[b] += 1
            admitted_tier_b.append((self.order.get(n["nid"], 0), tier, ln, n))
            delivered_nids.add(nid)

        admitted_tier_b.sort(key=lambda x: (int(x[3].get("batch_num") or 0), x[0]))
        frame_lines = [x[2] for x in admitted_tier_b] or ["(no matching Diary entries)"]

        def _assemble(r_lns: list[str], f_lns: list[str], n_r: int, n_d: int) -> str:
            pin_rc = (
                f"[PinReceipt: delivered={n_r}/{len(self._standing_rule_clusters)} active rules; "
                f'passive preferences searchable via scan_d_all(query, tag="preference")]'
            )
            sec1 = rules_hdr + "\n" + "\n".join(r_lns) + "\n" + pin_rc
            sec2_head = frame_hdr + "\n" + "\n".join(f_lns)
            tmp_rc = (
                f"[DeltaSpineReceipt: rules={n_r}/{len(self._standing_rule_clusters)} "
                f"delta_entries={n_d} active_d={len(self.nodes)} bytes=0000/{budget}; "
                f"full closure via scan_d_all / query_hypergraph_sql]"
            )
            est_b = UC.nb(sec1) + 2 + UC.nb(sec2_head) + 1 + UC.nb(tmp_rc)
            delta_rc = (
                f"[DeltaSpineReceipt: rules={n_r}/{len(self._standing_rule_clusters)} "
                f"delta_entries={n_d} active_d={len(self.nodes)} bytes={est_b}/{budget}; "
                f"full closure via scan_d_all / query_hypergraph_sql]"
            )
            full_txt = f"{sec1}\n\n{sec2_head}\n{delta_rc}"
            exact_b = UC.nb(full_txt)
            if exact_b != est_b:
                delta_rc = (
                    f"[DeltaSpineReceipt: rules={n_r}/{len(self._standing_rule_clusters)} "
                    f"delta_entries={n_d} active_d={len(self.nodes)} bytes={exact_b}/{budget}; "
                    f"full closure via scan_d_all / query_hypergraph_sql]"
                )
                full_txt = f"{sec1}\n\n{sec2_head}\n{delta_rc}"
            return full_txt

        delta_count = len(admitted_tier_b)
        out = _assemble(rule_lines, frame_lines, rules_delivered, delta_count)
        while UC.nb(out) > budget and (delta_count > 0 or rules_delivered > 0):
            if delta_count > 0 and frame_lines and frame_lines[0] != "(no matching Diary entries)":
                frame_lines.pop()
                delta_count -= 1
                if not frame_lines:
                    frame_lines = ["(no matching Diary entries)"]
            elif rules_delivered > 0 and rule_lines and rule_lines[0] != "(none recorded)":
                rule_lines.pop()
                rules_delivered -= 1
                if not rule_lines:
                    rule_lines = ["(none recorded)"]
            else:
                break
            out = _assemble(rule_lines, frame_lines, rules_delivered, delta_count)

        return out, {
            "bytes": UC.nb(out),
            "budget_bytes": budget,
            "rules_delivered": rules_delivered,
            "rules_total": len(self._standing_rule_clusters),
            "delta_entries_delivered": delta_count,
            "active_d_total": len(self.nodes),
            "delivered_nids": sorted(delivered_nids),
        }

    def question_frame_for_engine(self, question: str, eng: PMS.PagedM0SearchEngine) -> tuple[str, list[int]]:
        """Uniform role='user' Step-0 lexical M0 previews (~1.65 KB, zero YOU_ASST_RE)."""
        terms = self._extract_content_terms(question)
        if not terms:
            return "=== QUESTION FRAME (0 lexical M0 previews) ===\n(no lexical hits)", []
        res = eng.search_m0_paged(
            terms,
            role="user",
            mode="ranked",
            analyzer="porter_en",
            order="relevance",
            page_size=UP.FRAME_K,
            include_facets=False,
            excerpt_chars=240,
            emit_receipt=False,
        )
        hit_ids = sorted(m.turn_idx for m in res.matches)
        if not hit_ids:
            return "=== QUESTION FRAME (0 lexical M0 previews) ===\n(no lexical hits)", []
        blocks = [
            f"{UP.turn_head(self.turns[ti])}\nUser: "
            f"{UP.center_clip(' '.join(UC.SYNTH_MARKER_RE.sub('', self.turns[ti]['user_text']).split()), question, 240)}"
            for ti in hit_ids
        ]
        hdr = (
            f"=== QUESTION FRAME ({len(blocks)} chronological user-turn previews; "
            f"call read_turns for verbatim User+Assistant turns or search_m0 with scope/mode/cursor) ==="
        )
        return hdr + "\n" + "\n\n".join(blocks), hit_ids

    def build_step0_user_content(
        self,
        question: str,
        eng: PMS.PagedM0SearchEngine,
    ) -> tuple[str, dict]:
        """Assemble Step-0 user payload: KV-cached (Standing Rules + Compact L2 Spine) + Delta Spine Frame + Question Frame."""
        delta_block, delta_meta = self.select_and_render_delta_spine(question)
        if "\n\n=== SPINE FRAME" in delta_block:
            rules_sec, frame_rest = delta_block.split("\n\n=== SPINE FRAME", 1)
            frame_sec = "=== SPINE FRAME" + frame_rest
        else:
            rules_sec, frame_sec = delta_block, ""
        qframe, frame_turns = self.question_frame_for_engine(question, eng)
        parts = [rules_sec, self.compact_l2_spine]
        if frame_sec:
            parts.append(frame_sec)
        parts.extend([qframe, f"=== USER QUESTION ===\n{question}"])
        user_content = "\n\n".join(parts)
        prefix_bytes = UC.nb(SYSTEM_DELTA_SPINE) + UC.nb(f"{rules_sec}\n\n{self.compact_l2_spine}") + 2
        return user_content, {
            "step0_bytes": UC.nb(user_content),
            "prefix_bytes": prefix_bytes,
            "l2_bytes": UC.nb(self.compact_l2_spine),
            "pin_bytes": delta_meta["bytes"],
            "qframe_bytes": UC.nb(qframe),
            "frame_turns": frame_turns,
            "delta_meta": delta_meta,
        }

    # ------------------------------------------------------------------ Authorized Closure SQL Views & Tooling
    def _init_authorized_closure_sql_views(self) -> None:
        with self.lock:
            self.db.execute(
                "CREATE TABLE v_visible_m0 ("
                "turn_idx INTEGER PRIMARY KEY, batch_num INTEGER, event_date TEXT, user_text TEXT, asst_text TEXT)"
            )
            m0_rows: list[tuple[int, int, str, str, str]] = []
            obs_rows: list[tuple[int, int, str, str, str, float, str]] = []
            for at in self.auth_snapshot.authorized_turns:
                ti = int(at.turn_idx)
                bn = int(at.batch_num)
                edate = str(at.effective_date or at.recorded_date or "")
                u_clean = " ".join(str(at.user_text or "").split())
                a_clean = " ".join(str(at.asst_text or "").split())
                m0_rows.append((ti, bn, edate, u_clean, a_clean))
                for m in RDI._OBS_QTY_RE.finditer(u_clean):
                    raw_m = m.group(0).strip()
                    num_m = RDI._NUM_PARSE_RE.search(raw_m)
                    if not num_m:
                        continue
                    try:
                        val = float(num_m.group(0).replace(",", ""))
                    except ValueError:
                        continue
                    lo = max(0, m.start() - 50)
                    hi = min(len(u_clean), m.end() + 70)
                    obs_rows.append((ti, bn, edate, "user", raw_m[:64], val, u_clean[lo:hi]))

            if m0_rows:
                self.db.executemany(
                    "INSERT INTO v_visible_m0(turn_idx, batch_num, event_date, user_text, asst_text) VALUES (?, ?, ?, ?, ?)",
                    m0_rows,
                )

            self.db.execute(
                "CREATE TABLE v_active_d ("
                "nid TEXT PRIMARY KEY, batch_num INTEGER, event_date TEXT, turn_span TEXT, "
                "tags TEXT, is_pref INTEGER, title TEXT, text TEXT, slot_key TEXT)"
            )
            d_rows: list[tuple[str, int, str, str, str, int, str, str, str]] = []
            for n in self.nodes:
                nid = str(n["nid"])
                bn = int(n.get("batch_num") or 0)
                nday = UP.node_day(n)
                tis = UP._tis(n) or RDI._node_turns(n)
                tspan = f"T{tis[0]}..T{tis[-1]}" if len(tis) > 1 else (f"T{tis[0]}" if tis else "T?")
                tgs_list = UP._tags(n)
                tgs = ",".join(tgs_list)
                is_pref = 1 if ("preference" in tgs_list or any(t in UP.INSTR_TAGS for t in tgs_list)) else 0
                slot_key = str(n.get("slot_key") or nid)
                d_rows.append(
                    (
                        nid,
                        bn,
                        nday,
                        tspan,
                        tgs,
                        is_pref,
                        str(n.get("title") or ""),
                        str(n.get("text") or ""),
                        slot_key,
                    )
                )
            if d_rows:
                self.db.executemany(
                    "INSERT INTO v_active_d(nid, batch_num, event_date, turn_span, tags, is_pref, title, text, slot_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    d_rows,
                )

            self.db.execute(
                "CREATE TABLE v_visible_e ("
                "id TEXT PRIMARY KEY, nid TEXT, batch_num INTEGER, event_date TEXT, "
                "kind TEXT, source_nid TEXT, target_nid TEXT, title TEXT, score REAL)"
            )
            e_rows: list[tuple[str, str, int, str, str, str, str, str, float]] = []
            for idx_e, e in enumerate(self.edges):
                src, dst = RDI._edge_endpoints(e)
                sn = self.meta.get(src)
                bn = int(sn["batch_num"]) if sn is not None else 0
                eday = UP.node_day(sn) if sn is not None else ""
                etitle = str(sn.get("title") or "") if sn is not None else ""
                kind = str(e.get("kind") or "")
                eid = f"e_{idx_e}_{src}_{kind}_{dst}"
                e_rows.append((eid, src, bn, eday, kind, src, dst, etitle, 1.0))
            if e_rows:
                self.db.executemany(
                    "INSERT INTO v_visible_e(id, nid, batch_num, event_date, kind, source_nid, target_nid, title, score) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    e_rows,
                )

            self.db.execute(
                "CREATE TABLE v_d_observations ("
                "obs_id INTEGER PRIMARY KEY AUTOINCREMENT, turn_idx INTEGER, batch_num INTEGER, "
                "event_date TEXT, role TEXT, metric_raw TEXT, metric_val REAL, snippet TEXT, slot_key TEXT)"
            )
            if obs_rows:
                self.db.executemany(
                    "INSERT INTO v_d_observations(turn_idx, batch_num, event_date, role, metric_raw, metric_val, snippet, slot_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(*r, f"turn_{r[0]}") for r in obs_rows],
                )

            self._fts_helper_db.execute(
                "CREATE VIRTUAL TABLE m0_porter USING fts5(ti UNINDEXED, b_num UNINDEXED, user_text, asst_text, tokenize='porter unicode61')"
            )
            if m0_rows:
                self._fts_helper_db.executemany(
                    "INSERT INTO m0_porter(ti, b_num, user_text, asst_text) VALUES (?, ?, ?, ?)",
                    [(ti, bn, u_txt, a_txt) for (ti, bn, _, u_txt, a_txt) in m0_rows],
                )
            self.db.create_function("fts_match", 2, self._sql_fts_match, deterministic=True)

    def _porter_fts_turn_hits(self, raw_query: str) -> frozenset[int]:
        toks = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{2,}", str(raw_query or ""))
            if w.lower() not in _DELTA_STOPWORDS
        ][:10]
        if not toks:
            return frozenset()
        uniq = list(dict.fromkeys(toks))
        expr = " AND ".join(f'"{t}"' for t in uniq)
        rows = self._fts_helper_db.execute("SELECT ti FROM m0_porter WHERE m0_porter MATCH ?", (expr,)).fetchall()
        if not rows and len(uniq) >= 3:
            scored: list[tuple[int, str]] = []
            for t in uniq:
                cnt = int(
                    self._fts_helper_db.execute(
                        "SELECT count(*) FROM m0_porter WHERE m0_porter MATCH ?",
                        (f'"{t}"',),
                    ).fetchone()[0]
                )
                if cnt > 0:
                    scored.append((cnt, t))
            scored.sort()
            if len(scored) >= 2:
                pair_expr = f'"{scored[0][1]}" AND "{scored[1][1]}"'
                rows = self._fts_helper_db.execute(
                    "SELECT ti FROM m0_porter WHERE m0_porter MATCH ?",
                    (pair_expr,),
                ).fetchall()
        return frozenset(int(r[0]) for r in rows)

    def _sql_fts_match(self, turn_idx: int | None, query_str: str | None) -> int:
        if turn_idx is None or not query_str:
            return 0
        q_key = str(query_str).strip().lower()
        if not q_key:
            return 0
        hits = self._fts_match_cache.get(q_key)
        if hits is None:
            hits = self._porter_fts_turn_hits(q_key)
            self._fts_match_cache[q_key] = hits
        return 1 if int(turn_idx) in hits else 0

    def query_hypergraph_sql(self, sql_query: str, max_rows: int = 40, max_bytes: int = 18_000) -> str:
        err = RDI.validate_readonly_closure_sql(sql_query)
        if err:
            return f"query_hypergraph_sql rejected (fail-closed): {err}"

        def _authorizer(
            action: int,
            arg1: str | None,
            arg2: str | None,
            dbname: str | None,
            source: str | None,
        ) -> int:
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                tbl = (arg1 or "").lower()
                if tbl in RDI._DEFAULT_ALLOWED_CLOSURE_VIEWS or tbl.startswith("sqlite_temp"):
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY

        t_start = time.monotonic()

        def _progress() -> int:
            return 1 if (time.monotonic() - t_start) > 1.5 else 0

        with self.lock:
            self.db.set_authorizer(_authorizer)
            self.db.set_progress_handler(_progress, 20_000)
            try:
                cur = self.db.execute(sql_query)
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(max_rows + 1)
            except Exception as exc:  # noqa: BLE001
                return f"query_hypergraph_sql error: {str(exc)[:220]}"
            finally:
                self.db.set_authorizer(None)
                self.db.set_progress_handler(None, 0)

        truncated_rows = len(rows) > max_rows
        shown_rows = rows[:max_rows]
        lines = [f"query_hypergraph_sql ({len(shown_rows)} rows; columns={cols}):"]
        used = UC.nb(lines[0]) + 1
        delivered = 0
        for r in shown_rows:
            obj = {}
            for c, val in zip(cols, r):
                sval = str(val) if isinstance(val, str) else val
                if isinstance(sval, str) and len(sval) > 320:
                    sval = sval[:317] + "..."
                obj[c] = sval
            ln = json.dumps(obj, ensure_ascii=False)
            if used + UC.nb(ln) + 1 > max_bytes - 220:
                truncated_rows = True
                break
            lines.append(ln)
            used += UC.nb(ln) + 1
            delivered += 1

        lines.append(
            f"[SQLQueryReceipt rows_returned={delivered} truncated={'true' if truncated_rows else 'false'} "
            f"closure_filtered=true]"
        )
        return "\n".join(lines)

    def _render_turn_focused(self, ti: int, *, query: str, full_assistant: bool) -> str:
        """Render 100% verbatim User text + up to 1,950 B head+query-centered Assistant excerpt."""
        t = self.turns[ti]
        u_txt = UC.SYNTH_MARKER_RE.sub("", str(t.get("user_text") or ""))
        a_txt = str(t.get("asst_text") or "")
        body_parts: list[str] = []
        if u_txt:
            body_parts.append(f"User: {u_txt}")
        if a_txt:
            a_bytes = UC.nb(a_txt)
            if full_assistant or a_bytes <= 2000:
                body_parts.append(f"Assistant: {a_txt}")
            else:
                head_part = UC.clip_utf8(a_txt, 1200)
                tail_src = a_txt[len(head_part) :].lstrip()
                mid_part = UP.center_clip(tail_src, query, 750) if (tail_src and query) else UC.clip_utf8(tail_src, 650)
                abridged = f"{head_part}\n...\n{mid_part}\n[Assistant excerpt ~1,950/{a_bytes} B]"
                body_parts.append(f"Assistant: {abridged}")
        return f"{UP.turn_head(t)}\n" + "\n".join(body_parts)

    def _read_turns_focused(self, obj: dict, st: dict, eng: PMS.PagedM0SearchEngine) -> tuple[str, list[int]]:
        idxs = obj.get("turn_indices")
        cursor = obj.get("cursor")
        full_asst = bool(obj.get("full_assistant", False))
        q = str(st.get("question") or "")
        if full_asst or (isinstance(cursor, str) and cursor in st.get("cursors", {})):
            obs, shown = self.read_turns(idxs, cursor, st)
        else:
            want, bad = [], []
            for x in idxs if isinstance(idxs, list) else []:
                try:
                    ti = int(x)
                except (TypeError, ValueError):
                    bad.append(x)
                    continue
                if 0 <= ti < len(self.turns) and ti in self.auth_snapshot.authorized_turn_ids:
                    if ti not in want:
                        want.append(ti)
                else:
                    bad.append(x)
            if not want:
                return f"read_turns error: give turn_indices in 0..{len(self.turns) - 1}.", []
            chosen = sorted(want)[:8]
            rendered_blocks: list[str] = []
            shown: list[int] = []
            used = 0
            page_cap = 18_000
            pending = 0
            for idx_pos, ti in enumerate(chosen):
                blk = self._render_turn_focused(ti, query=q, full_assistant=False)
                blk_b = UC.nb(blk) + 2
                if rendered_blocks and used + blk_b > page_cap:
                    pending = len(chosen) - idx_pos
                    break
                rendered_blocks.append(blk)
                shown.append(ti)
                used += blk_b
            body = "\n\n".join(rendered_blocks)
            obs = (
                f"{body}\n\n"
                f"[ReadReceipt turns={len(shown)} whole={len(shown)}/{len(chosen)} "
                f"bytes={UC.nb(body)} pending={pending} cursor=null]"
                + (f"\n[invalid turn_indices ignored: {bad}]" if bad else "")
            )
        if shown:
            valid_shown = [ti for ti in shown if ti in self.auth_snapshot.authorized_turn_ids]
            if valid_shown:
                eng.read_turns_verbatim(valid_shown, max_bytes=2_000_000)
        return obs, shown

    def _run_paged_search_tool(self, obj: dict, eng: PMS.PagedM0SearchEngine) -> tuple[str, list[int]]:
        raw_q = str(obj.get("query") or "").strip()
        if not raw_q:
            return "search_m0: empty query; provide content keywords.", []
        raw_scope = str(obj.get("scope") or obj.get("role") or "user").strip().lower()
        role = raw_scope if raw_scope in ("user", "assistant", "all") else "user"
        raw_mode = str(obj.get("mode") or "ranked").strip().lower()
        mode = raw_mode if raw_mode in ("ranked", "exact_conjunction") else "ranked"
        raw_order = str(obj.get("order") or "relevance").strip().lower()
        order = raw_order if raw_order in ("relevance", "chronological") else "relevance"
        analyzer = "unicode_exact" if str(obj.get("analyzer") or "").strip().lower() == "unicode_exact" else "porter_en"

        if mode == "exact_conjunction":
            if re.search(r"(?:^|\s)OR(?:\s|$)", raw_q):
                return (
                    "search_m0 error: unsupported_boolean_or_in_exact_conjunction "
                    "(exact_conjunction requires all terms; run separate queries or mode='ranked').",
                    [],
                )
            try:
                terms = list(PMS.canonicalize_query(raw_q, analyzer=analyzer))  # type: ignore[arg-type]
            except ValueError:
                return "search_m0: empty query; provide content keywords.", []
        else:
            terms = self._extract_content_terms(raw_q)
            if not terms:
                return "search_m0: empty query; provide content keywords.", []

        b_range: tuple[int, int] | None = None
        if obj.get("batch") is not None and not isinstance(obj.get("batch"), bool):
            try:
                b_val = int(obj["batch"])
                b_range = (b_val, b_val)
            except (TypeError, ValueError):
                b_range = None
        elif isinstance(obj.get("batch_range"), list) and len(obj["batch_range"]) == 2:
            try:
                lo, hi = int(obj["batch_range"][0]), int(obj["batch_range"][1])
                b_range = (min(lo, hi), max(lo, hi))
            except (TypeError, ValueError):
                b_range = None

        raw_cur = obj.get("cursor")
        cursor = str(raw_cur).strip() if isinstance(raw_cur, str) and raw_cur.strip().startswith("pm0c1:") else None
        try:
            resp = eng.search_m0_paged(
                terms,
                role=role,  # type: ignore[arg-type]
                batch_range=b_range,
                mode=mode,  # type: ignore[arg-type]
                analyzer=analyzer,  # type: ignore[arg-type]
                order=order,  # type: ignore[arg-type]
                page_size=12,
                cursor=cursor,
                include_facets=True,
                excerpt_chars=220,
                emit_receipt=True,
            )
        except ValueError as exc:
            return f"search_m0 error: {exc}", []

        lines = [f"search_m0 ({len(resp.matches)} excerpts shown; scope={role} mode={mode} order={order}):"]
        for m in resp.matches:
            t_meta = self.turns[m.turn_idx]
            m_in = "user" if "user" in m.matched_roles else ("asst_only" if m.matched_roles else role)
            lines.append(f"{UP.turn_head(t_meta)} [matched_in={m_in} score={m.score:.2f}] {m.excerpt}")
        if not resp.matches:
            lines.append("(0 matching turns for this predicate)")

        rc = resp.receipt
        if rc is not None:
            ub = ",".join(f"B{b}" for b in rc.remaining_unread_batches[:16])
            if len(rc.remaining_unread_batches) > 16:
                ub += ",..."
            lines.append(
                f"[SearchReceipt scope={rc.scope_role} mode={rc.mode} exact_matches={rc.exact_total_matches} "
                f"returned={rc.returned_count} remaining_page={rc.remaining_page_matches} "
                f"unread_turns={rc.remaining_unread_turn_count} unread_batches=[{ub or 'none'}] "
                f"completeness={rc.completeness} next_cursor={rc.next_cursor or 'none'} "
                f"result_handle={rc.result_handle}]"
            )
        return "\n".join(lines), []

    def _run_reduce_handle_tool(self, obj: dict, eng: PMS.PagedM0SearchEngine) -> str:
        rh = str(obj.get("result_handle") or "").strip()
        op = str(obj.get("op") or "count_turns").strip()
        raw_unit = obj.get("unit")
        unit = str(raw_unit).strip() if isinstance(raw_unit, str) and raw_unit.strip() else None
        raw_dk = str(obj.get("dedup_key") or "turn_idx").strip()
        dedup_key = raw_dk if raw_dk in ("turn_idx", "batch_num", "event_key", "mention") else "turn_idx"
        ent_cands = obj.get("entity_candidates")
        cands = [str(x) for x in ent_cands] if isinstance(ent_cands, list) else None
        try:
            res = eng.reduce_result_handle(
                rh,
                op=op,  # type: ignore[arg-type]
                unit=unit,
                dedup_key=dedup_key,  # type: ignore[arg-type]
                entity_candidates=cands,
            )
        except ValueError as exc:
            return f"reduce_result_handle error: {exc}"
        payload = {
            "status": res.status,
            "op": res.op,
            "value": res.exact_decimal if res.exact_decimal is not None else res.value,
            "unit": res.unit,
            "dedup_key": res.dedup_key,
            "matched_turn_count": res.matched_turn_count,
            "source_turn_ids": list(res.source_turn_ids[:40]),
        }
        if res.distinct_entities:
            payload["distinct_entities"] = list(res.distinct_entities[:40])
        if res.conflicting_turn_ids:
            payload["conflicting_turn_ids"] = list(res.conflicting_turn_ids[:20])
        return f"reduce_result_handle: {json.dumps(payload, ensure_ascii=False)}"

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        eng: PMS.PagedM0SearchEngine | None = st.get("paged_engine")
        if eng is None:
            eng = PMS.PagedM0SearchEngine(self.auth_snapshot)
            st["paged_engine"] = eng
        act = obj.get("action")
        if act == "query_hypergraph_sql":
            return self.query_hypergraph_sql(str(obj.get("sql") or "")), []
        if act == "reduce_result_handle":
            return self._run_reduce_handle_tool(obj, eng), []
        if act == "read_turns":
            return self._read_turns_focused(obj, st, eng)
        return super().tool(obj, st)


def answer_delta_spine_paged(
    rt: DeltaSpinePagedM0Runtime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    """Uniform 8-round evaluation loop for DeltaSpinePagedM0Runtime (zero query-type regexes, zero YOU_ASST_RE)."""
    eng = PMS.PagedM0SearchEngine(rt.auth_snapshot)
    st = {
        "default_scope": "user",
        "question": probe["question"],
        "paged_engine": eng,
    }
    user_content, s0_meta = rt.build_step0_user_content(probe["question"], eng)
    msgs = [
        {"role": "system", "content": SYSTEM_DELTA_SPINE},
        {"role": "user", "content": user_content},
    ]

    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(MAX_DELTA_TOOL_ROUNDS + 1):
        validator = make_delta_spine_validator(step)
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
                        "(read_turns, search_m0, scan_d_all, scan_timeline, inspect_d_closure, or query_hypergraph_sql) "
                        'before emitting "final".'
                    ),
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == MAX_DELTA_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": UP.FORCE_FINAL}],
                make_delta_spine_validator(step + 1),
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
        left = MAX_DELTA_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{MAX_DELTA_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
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
        "frame_turns": s0_meta["frame_turns"],
        "l1_inline": False,
        "l1_bytes": rt.l1_bytes,
        "pin_bytes": s0_meta["pin_bytes"],
        "l2_bytes": s0_meta["l2_bytes"],
        "qframe_bytes": s0_meta["qframe_bytes"],
        "step0_bytes": s0_meta["step0_bytes"],
        "prefix_bytes": s0_meta["prefix_bytes"],
        "delta_rules_delivered": s0_meta["delta_meta"]["rules_delivered"],
        "delta_entries_delivered": s0_meta["delta_meta"]["delta_entries_delivered"],
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "usd": round(sum(float(r.get("usd") or 0.0) for r in recs), 6),
    }
    return ans, tele


def load_frozen_baseline_arm(arm_name: str, selected_pids: dict[str, list[str]]) -> dict[str, dict[str, dict]]:
    """Read frozen baseline rows strictly READ-ONLY from `cache_discriminative_inline/results/`."""
    by_scale: dict[str, dict[str, dict]] = {}
    for scale in ("100k", "500k", "1m"):
        p = DISC_INLINE_CACHE / "results" / f"{arm_name}_{scale}_ds.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen baseline result file: {p}")
        doc = json.loads(p.read_text(encoding="utf-8"))
        rows = doc["rows"]
        want = sorted(selected_pids[scale])
        if sorted(rows.keys()) != want:
            raise RuntimeError(f"Probe mismatch in frozen {p}: got {len(rows)} vs {len(want)}")
        by_scale[scale] = rows
    return by_scale


def audit_step0_geometry_60() -> dict:
    """Offline $0 audit of Step-0 byte distribution and IF rule coverage across all 60 probes."""
    selected_pids = select_beam_stratified_probes_from_runs(per_cat_per_scale=2, seed=SEED)
    per_scale: dict[str, dict] = {}
    all_step0: list[int] = []
    all_pin: list[int] = []
    if_checks: list[dict] = []

    for scale in ("100k", "500k", "1m"):
        convs = load_beam_convs_from_runs(scale, BES.VIRGIN_SPLITS[scale])
        all_probes = {p["probe_id"]: p for p in UC.extract_probes(convs)}
        probes = [all_probes[pid] for pid in selected_pids[scale]]
        needed_cids = sorted({p["conv_id"] for p in probes}, key=int)
        convs_by_cid = {str(c["conversation_id"]): c for c in convs if str(c["conversation_id"]) in set(needed_cids)}

        s_step0: list[int] = []
        s_pin: list[int] = []
        s_l2: list[int] = []
        s_qf: list[int] = []
        for cid in needed_cids:
            comp_diary, _ = RDI.compact_diary_supplements(load_beam_diary_from_runs(scale, cid), max_supplements=2)
            rt = DeltaSpinePagedM0Runtime(
                convs_by_cid[cid],
                comp_diary,
                delta_pin_budget_bytes=DEFAULT_DELTA_PIN_BUDGET_BYTES,
            )
            try:
                for p in [x for x in probes if str(x["conv_id"]) == cid]:
                    eng = PMS.PagedM0SearchEngine(rt.auth_snapshot)
                    u_txt, meta = rt.build_step0_user_content(p["question"], eng)
                    s_step0.append(meta["step0_bytes"])
                    s_pin.append(meta["pin_bytes"])
                    s_l2.append(meta["l2_bytes"])
                    s_qf.append(meta["qframe_bytes"])
                    if BES.CAT_ABBR.get(p["category"], p["category"]) == "IF":
                        if_checks.append(
                            {
                                "scale": scale,
                                "probe_id": p["probe_id"],
                                "question": p["question"],
                                "rules_delivered": meta["delta_meta"]["rules_delivered"],
                                "pin_bytes": meta["pin_bytes"],
                                "step0_bytes": meta["step0_bytes"],
                                "delta_preview": [
                                    ln for ln in u_txt.splitlines() if ln.startswith("- [RULE|")
                                ],
                            }
                        )
            finally:
                rt.close()

        all_step0.extend(s_step0)
        all_pin.extend(s_pin)
        per_scale[scale] = {
            "n": len(s_step0),
            "step0_bytes_mean": round(sum(s_step0) / len(s_step0), 1),
            "step0_bytes_max": max(s_step0),
            "pin_bytes_mean": round(sum(s_pin) / len(s_pin), 1),
            "pin_bytes_max": max(s_pin),
            "l2_bytes_mean": round(sum(s_l2) / len(s_l2), 1),
            "qframe_bytes_mean": round(sum(s_qf) / len(s_qf), 1),
        }

    return {
        "pooled_step0_bytes_mean": round(sum(all_step0) / len(all_step0), 1),
        "pooled_step0_bytes_max": max(all_step0),
        "pooled_pin_bytes_mean": round(sum(all_pin) / len(all_pin), 1),
        "pooled_pin_bytes_max": max(all_pin),
        "system_prompt_bytes": UC.nb(SYSTEM_DELTA_SPINE),
        "by_scale": per_scale,
        "if_probes": if_checks,
    }


def _run_delta_spine_scale(
    scale: str,
    target_pids: list[str],
    *,
    ledger: BES.AblationLedger,
    stats: collections.Counter,
    workers: int = WORKERS,
) -> dict:
    out_path = CACHE_DIR / "results" / f"{ARM_DELTA_SPINE_OPT}_{scale}_ds.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete" and sorted(existing.get("rows", {}).keys()) == sorted(target_pids):
            print(f"[{ARM_DELTA_SPINE_OPT} {scale} ds] cached complete ({len(target_pids)} probes)", flush=True)
            return existing

    convs = load_beam_convs_from_runs(scale, BES.VIRGIN_SPLITS[scale])
    all_probes = {p["probe_id"]: p for p in UC.extract_probes(convs)}
    probes = [all_probes[pid] for pid in target_pids]
    needed_cids = sorted({p["conv_id"] for p in probes}, key=int)
    convs_sub = [c for c in convs if str(c["conversation_id"]) in set(needed_cids)]

    phase = f"{ARM_DELTA_SPINE_OPT}_{scale}_ds"
    ledger.phase = phase
    call_dir = CACHE_DIR / "calls" / phase

    rts: dict[str, DeltaSpinePagedM0Runtime] = {}
    t0 = time.monotonic()
    try:
        for c in convs_sub:
            cid = str(c["conversation_id"])
            comp_llm, _ = RDI.compact_diary_supplements(load_beam_diary_from_runs(scale, cid), max_supplements=2)
            rts[cid] = DeltaSpinePagedM0Runtime(
                c,
                comp_llm,
                delta_pin_budget_bytes=DEFAULT_DELTA_PIN_BUDGET_BYTES,
            )

        answers: dict[str, str] = {}
        teles: dict[str, dict] = {}
        errors: dict[str, str] = {}
        stop = threading.Event()

        first_by_cid: dict[str, dict] = {}
        for p in probes:
            first_by_cid.setdefault(p["conv_id"], p)
        warm_pids = {p["probe_id"] for p in first_by_cid.values()}

        def _one(p: dict) -> None:
            pid = p["probe_id"]
            if stop.is_set():
                errors[pid] = "skipped_after_stop"
                return
            cid = str(p["conv_id"])

            def _mc(step: int, msgs: list[dict], validator: Callable[[str], str | None]) -> dict:
                body = RDI.make_ds_reader_body(msgs, max_tokens=4096)
                fname = f"{pid}_s{step}_{UC.sha256_hex(json.dumps(body))[:12]}.json"
                return BES.call_cached_llm_impl(
                    call_dir / fname,
                    body,
                    ledger=ledger,
                    stats=stats,
                    validator=validator,
                    readonly_fallbacks=(),
                    tries=4,
                    timeout=90,
                )

            try:
                ans, tele = answer_delta_spine_paged(rts[cid], p, _mc)
                tele["is_warmup_probe"] = pid in warm_pids
                answers[pid] = ans
                teles[pid] = tele
            except (UC.BudgetStop, UC.DryRunCall) as exc:
                errors[pid] = f"{type(exc).__name__}: {exc}"
                stop.set()
            except Exception as exc:  # noqa: BLE001
                errors[pid] = repr(exc)[:300]

        print(f"[{phase}] running {len(probes)} probes (workers={workers})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(first_by_cid)))) as ex:
            list(ex.map(_one, first_by_cid.values()))
        rest = [p for p in probes if p["probe_id"] not in warm_pids]
        if rest:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_one, rest))

        if errors:
            raise RuntimeError(f"Errors in {phase}: {dict(list(errors.items())[:5])}")

        ledger.phase = f"{phase}_judge"
        scored = BES.score_probes_beam_impl(
            scale,
            probes,
            answers,
            cache_dir=CACHE_DIR,
            readonly_100k_nugget_dirs=READONLY_100K_NUGGET_DIRS,
            readonly_100k_eq_dirs=READONLY_100K_EQ_DIRS,
            readonly_scale_roots=READONLY_SCALE_JUDGE_ROOTS,
            extra_scale_judge_dir=DISC_INLINE_CACHE / "judge_beam",
            ledger=ledger,
            stats=stats,
            workers=workers,
        )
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
        summ = RDA.summarize_beam_rows(rows)
        doc = {
            "status": "complete",
            "arm": ARM_DELTA_SPINE_OPT,
            "scale": scale,
            "n_probes": len(rows),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "settled_total_usd": round(ledger.settled(), 4),
            "rows": rows,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[{phase}] COMPLETE in {doc['elapsed_s']}s | item={summ['per_item']:.2f}% off={summ['official']:.2f}% "
            f"| step0={summ['telemetry']['step0_bytes_mean']:.0f}B | ptok={summ['telemetry']['prompt_tokens']:,} "
            f"| settled=${ledger.settled():.4f}",
            flush=True,
        )
        return doc
    finally:
        for r in rts.values():
            r.close()


def _safe_spend_summary(ledger: BES.AblationLedger) -> dict:
    """Worktree-safe ledger spend summary when `LEDGER_PATH` lives in shared `RUNS_ROOT`."""
    ledger.refresh()
    by_phase_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
    by_model: dict[str, list] = collections.defaultdict(lambda: [0, 0.0])
    for r in ledger.rows.values():
        if r["state"] == "settled":
            k = f"{r['phase']}|{r['model']}"
            by_phase_model[k][0] += 1
            by_phase_model[k][1] += r["usd"]
            by_model[r["model"]][0] += 1
            by_model[r["model"]][1] += r["usd"]
    settled_usd = round(ledger.settled(), 6)
    try:
        rel_lp = str(ledger.path.relative_to(RUNS_ROOT.parent))
    except ValueError:
        rel_lp = str(ledger.path)
    return {
        "ledger_path": rel_lp,
        "settled_usd": round(settled_usd, 4),
        "committed_usd": round(ledger.committed(), 4),
        "hard_cap_usd": ledger.cap,
        "remaining_usd": round(ledger.cap - settled_usd, 4),
        "within_cap": settled_usd <= ledger.cap + 1e-9,
        "states": ledger.states(),
        "by_model": {k: {"calls": n, "usd": round(v, 4)} for k, (n, v) in sorted(by_model.items())},
        "by_phase_model": {k: {"calls": n, "usd": round(v, 4)} for k, (n, v) in sorted(by_phase_model.items())},
    }


def run_benchmark(*, live: bool = False) -> dict:
    if not live:
        if not SUMMARY_OUT.is_file():
            raise RuntimeError(f"{SUMMARY_OUT} missing; run with --live first")
        return json.loads(SUMMARY_OUT.read_text(encoding="utf-8"))

    selected_pids = select_beam_stratified_probes_from_runs(per_cat_per_scale=2, seed=SEED)
    baselines_by_scale = {
        arm: load_frozen_baseline_arm(arm, selected_pids) for arm in FROZEN_BASELINE_ARMS
    }

    ledger = BES.AblationLedger(
        path=LEDGER_PATH,
        lock_path=LOCK_PATH,
        cap=HARD_CAP_USD,
        dry=False,
        price={BES.DS: BES.PRICE[BES.DS]},
    )
    stats: collections.Counter = collections.Counter()

    opt_by_scale: dict[str, dict[str, dict]] = {}
    for scale in ("100k", "500k", "1m"):
        doc = _run_delta_spine_scale(
            scale,
            selected_pids[scale],
            ledger=ledger,
            stats=stats,
            workers=WORKERS,
        )
        opt_by_scale[scale] = doc["rows"]

    all_arms_by_scale = {
        **baselines_by_scale,
        ARM_DELTA_SPINE_OPT: opt_by_scale,
    }
    pooled_rows = {arm: BES.pool_beam_rows(by_s) for arm, by_s in all_arms_by_scale.items()}

    p_no_d = pooled_rows["1_no_d_m0_fts5"]
    p_disc16k = pooled_rows["3_discriminative_16k_inline_llm_d_search"]
    p_paged16k = pooled_rows["7_p0_p1_uniform_paged_m0_search_16k"]
    p_delta = pooled_rows[ARM_DELTA_SPINE_OPT]

    summaries_pooled = {arm: RDA.summarize_beam_rows(rows) for arm, rows in pooled_rows.items()}
    s_no_d = summaries_pooled["1_no_d_m0_fts5"]
    s_paged16k = summaries_pooled["7_p0_p1_uniform_paged_m0_search_16k"]
    s_delta = summaries_pooled[ARM_DELTA_SPINE_OPT]

    ptok_delta = int(s_delta["telemetry"]["prompt_tokens"])
    ptok_arm7 = int(s_paged16k["telemetry"]["prompt_tokens"])
    ptok_arm1 = int(s_no_d["telemetry"]["prompt_tokens"])
    step0_delta = float(s_delta["telemetry"]["step0_bytes_mean"])
    step0_arm7 = float(s_paged16k["telemetry"]["step0_bytes_mean"])
    gap_closed_pct = (
        round(100.0 * (ptok_arm7 - ptok_delta) / (ptok_arm7 - ptok_arm1), 2)
        if ptok_arm7 > ptok_arm1
        else 0.0
    )

    report = {
        "schema_version": "smash.delta_spine_opt_benchmark.v1",
        "experiment": "beam-60probe-delta-spine-3200b-paged-m0-closure-sql-ds",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issue_ref": "buildsense-ai/SMASH#46",
        "evaluated_arm": ARM_DELTA_SPINE_OPT,
        "sampling_protocol": {
            "seed": SEED,
            "n_total": 60,
            "per_scale": 20,
            "per_category_total": 6,
            "reader_model": READER_MODEL,
            "reader_temperature": 0,
            "official_judge_model": BES.DS,
            "judge_temperature": 0,
            "l1_inline_budget_bytes": 0,
            "delta_pin_budget_bytes": DEFAULT_DELTA_PIN_BUDGET_BYTES,
            "max_supplements_per_cluster": 2,
            "zero_you_asst_re": True,
            "zero_query_type_routing_regex": True,
            "go_parity_closure_sql_validator": True,
        },
        "efficiency_gains_vs_arm7_16k": {
            "arm7_step0_bytes_mean": step0_arm7,
            "delta_spine_step0_bytes_mean": step0_delta,
            "step0_bytes_reduction_pct": round(100.0 * (step0_arm7 - step0_delta) / step0_arm7, 2),
            "arm7_prompt_tokens": ptok_arm7,
            "delta_spine_prompt_tokens": ptok_delta,
            "arm1_m0_only_prompt_tokens": ptok_arm1,
            "prompt_tokens_saved_vs_arm7": ptok_arm7 - ptok_delta,
            "prompt_token_savings_vs_arm7_pct": round(100.0 * (ptok_arm7 - ptok_delta) / ptok_arm7, 2),
            "prompt_token_ratio_vs_arm1_m0_only": round(ptok_delta / ptok_arm1, 3),
            "arm7_to_arm1_token_overhead_closed_pct": gap_closed_pct,
        },
        "pooled_60": {
            "arms": summaries_pooled,
            "paired_comparisons": {
                "delta_spine_vs_arm7_paged16k_official": BES.paired_beam_bootstrap(p_delta, p_paged16k, "off", seed=SEED),
                "delta_spine_vs_arm7_paged16k_per_item": BES.paired_beam_bootstrap(p_delta, p_paged16k, "item", seed=SEED),
                "delta_spine_vs_arm1_no_d_official": BES.paired_beam_bootstrap(p_delta, p_no_d, "off", seed=SEED),
                "delta_spine_vs_arm1_no_d_per_item": BES.paired_beam_bootstrap(p_delta, p_no_d, "item", seed=SEED),
                "delta_spine_vs_arm3_disc16k_official": BES.paired_beam_bootstrap(p_delta, p_disc16k, "off", seed=SEED),
                "delta_spine_vs_arm3_disc16k_per_item": BES.paired_beam_bootstrap(p_delta, p_disc16k, "item", seed=SEED),
            },
        },
        "by_scale": {
            scale: {arm: RDA.summarize_beam_rows(all_arms_by_scale[arm][scale]) for arm in all_arms_by_scale}
            for scale in ("100k", "500k", "1m")
        },
        "ledger_settled_usd": round(ledger.settled(), 4),
        "ledger_summary": _safe_spend_summary(ledger),
        "call_stats": dict(stats),
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    if "--audit-step0" in sys.argv[1:]:
        print(json.dumps(audit_step0_geometry_60(), indent=2), flush=True)
        return 0
    live = "--live" in sys.argv[1:]
    rep = run_benchmark(live=live)
    arms = rep["pooled_60"]["arms"]
    for name, s in arms.items():
        print(
            f"{name:44s} | item={s['per_item']:6.2f}% | off={s['official']:6.2f}% "
            f"| step0={s['telemetry']['step0_bytes_mean']:7.1f}B | ptok={s['telemetry']['prompt_tokens']:,}",
            flush=True,
        )
    eff = rep["efficiency_gains_vs_arm7_16k"]
    print(
        f"savings_vs_arm7: step0={eff['step0_bytes_reduction_pct']:+.2f}% "
        f"| ptok=-{eff['prompt_token_savings_vs_arm7_pct']:.2f}% "
        f"({eff['delta_spine_prompt_tokens']:,} vs {eff['arm7_prompt_tokens']:,}) "
        f"| settled=${rep.get('ledger_settled_usd', 0.0):.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
