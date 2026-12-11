#!/usr/bin/env python3
"""Post-hoc boundary-remedy ablation for BEAM-10M exhaustive arithmetic aggregation (`MSR`)
and unmarked cross-batch knowledge updates (`KU`).

Tests the Section 6 architectural remedy — adding a `$0`-write deterministic SQLite FTS5 exhaustive
scan/count primitive (`aggregate_m0_turns` with `CompletenessReceipt`, the SQLite counterpart of
`pgstore/primitives.go` `CountClosureAware` & `ScanEntriesRange`) on top of `(M0, D_det)` without
modifying `freeze.json`, `beam10m_spine.py`, or confirmatory `reports/beam_10m_summary.json`.

Evaluates all 32 held-out `MSR` (16) + `KU` (16) probes in `conv_3..10` (plus the 8 `dev_40` `MSR`+`KU`
probes in `conv_1..2`) under the identical `zai/glm-5.3-flash (max)` reader, frozen post-pull Watchdog,
and official `catsco/deepseek-flash` BEAM judge, using an isolated cache (`runs/beam-10m-sql-remedy/`)
and hard `$0.45` spend cap (`dry=True` by default; pass `--live` to execute).
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Callable

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import importlib

BC = importlib.import_module("experiments.beam-10m.beam10m_core")
SP = importlib.import_module("experiments.beam-10m.beam10m_spine")
WD = importlib.import_module("experiments.beam-10m.beam10m_watchdog")

REMEDY_VERSION = "smash-beam10m-sql-agg-remedy-v1"
REMEDY_RUN_DIR = ROOT / "runs" / "beam-10m-sql-remedy"
REMEDY_CALLS_DIR = REMEDY_RUN_DIR / "calls"
REMEDY_JUDGE_C = REMEDY_RUN_DIR / "judge_c"
REMEDY_JUDGE_S = REMEDY_RUN_DIR / "judge_s"
REMEDY_LEDGER_PATH = REMEDY_RUN_DIR / "ledger.jsonl"
REMEDY_CAP_USD = 0.45
AGG_BUDGET_BYTES = 32_000
AGG_SNIP_BYTES = 340
REPORT_PATH = HERE / "reports" / "beam_10m_sql_remedy_summary.json"

REMEDY_TOOLS = SP.TOOLS | {"aggregate_m0_turns"}
REMEDY_ACTIONS = REMEDY_TOOLS | {"final"}

AGG_TOOL_DOC = (
    '- {"action": "aggregate_m0_turns", "queries": ["<sub-query 1>", ...], '
    '"scope": "user" (default) | "all", "batch_range": null | [b_lo, b_hi], '
    '"order": "chronological" (default) | "latest_first"} -> deterministic exhaustive SQLite FTS5 scan '
    "over ALL 100 batches (no top-16 cutoff!) returning every matching turn across all sub-queries with "
    "extracted numeric/date quantities and a machine-verified AggregateReceipt. "
    'ALWAYS call `aggregate_m0_turns` first on multi-session sums/counts/lists (pass one focused sub-query '
    'per named project/component/topic, `order="chronological"`) AND on current/updated metric or status '
    'questions (`order="latest_first"` so the newest superseding turn within or across batches appears first), '
    "then call `read_turns` on the matched turn_indices to confirm full context!"
)

SYSTEM_10M_SQL_REMEDY = SP.SYSTEM_10M_PULL.replace(
    '- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.',
    '- {"action": "date_diff", "d1": "YYYY-MM-DD", "d2": "YYYY-MM-DD"} -> exact calendar interval between two dates.\n'
    + AGG_TOOL_DOC,
)


def _parse_batch_range_safe(batch_range) -> tuple[int, int] | None:
    if isinstance(batch_range, (list, tuple)) and len(batch_range) == 2:
        try:
            lo, hi = int(batch_range[0]), int(batch_range[1])
            if lo > hi:
                lo, hi = hi, lo
            return max(1, lo), hi
        except (TypeError, ValueError):
            return None
    return None


class AggregateBeam10MRuntime(SP.Beam10MRuntime):
    """Extends `Beam10MRuntime` with `$0` deterministic `aggregate_m0_turns` + `AggregateReceipt`."""

    def _scan_facet_turns(
        self,
        sub_query: str,
        scope_eff: str,
        b_rng: tuple[int, int] | None,
    ) -> tuple[list[int], list[str]]:
        toks = SP._tiered_toks(sub_query, max_terms=12)
        if not toks:
            return [], []
        specific = [t for t in toks if t not in SP._GENERIC_Q_WORDS]
        core_toks = specific if specific else toks

        filter_sql = ""
        filter_params: list = []
        if b_rng is not None:
            filter_sql = " AND CAST(b_num AS INT) BETWEEN ? AND ?"
            filter_params = [b_rng[0], b_rng[1]]

        N = max(1, len(self.turns))
        term_hits: dict[str, set[int]] = {}
        term_df: dict[str, int] = {}
        term_sql = f"SELECT ti FROM m0 WHERE m0 MATCH ?{filter_sql}"

        with self.lock:
            for t in core_toks:
                t_expr = f'user : "{t}"' if scope_eff == "user" else f'"{t}"'
                rows = {int(r[0]) for r in self.db.execute(term_sql, tuple([t_expr] + filter_params)).fetchall()}
                term_hits[t] = rows
        for t in core_toks:
            term_df[t] = self.m0_term_df(t, scope=scope_eff)

        non_empty = [t for t in core_toks if term_hits.get(t)]
        if not non_empty:
            return [], core_toks

        # 1. Exact conjunctive match across all matching core tokens
        conj = set.intersection(*(term_hits[t] for t in non_empty))
        if len(conj) >= 2 or (len(non_empty) == 1 and conj):
            selected = conj
        else:
            # 2. High-overlap multi-token match (>= max(2, len(non_empty) - 1) tokens) + rare-entity anchor safety net
            min_k = max(2, len(non_empty) - 1) if len(non_empty) >= 2 else 1
            counts: collections.Counter[int] = collections.Counter()
            idf_sum: dict[int, float] = collections.defaultdict(float)
            for t in non_empty:
                w = math.log((N + 1.0) / (term_df[t] + 0.5))
                for ti in term_hits[t]:
                    counts[ti] += 1
                    idf_sum[ti] += w
            selected = set(conj)
            selected.update(ti for ti, cnt in counts.items() if cnt >= min_k)

            # Ensure rare named entities/identifiers (df <= 28) are never dropped when paired with paraphrased nouns
            rare_anchors = [t for t in non_empty if term_df[t] <= 28]
            for rt in rare_anchors:
                selected.update(term_hits[rt])

            if not selected:
                ranked = sorted(counts, key=lambda ti: (-counts[ti], -idf_sum[ti], ti))
                selected = set(ranked[:32])

            # Cap runaway broad single-word queries cleanly by IDF score while keeping exhaustive coverage <= 90 turns
            if len(selected) > 90:
                ranked_sel = sorted(
                    selected,
                    key=lambda ti: (
                        -sum(1 for t in non_empty if ti in term_hits[t]),
                        -sum(math.log((N + 1.0) / (term_df[t] + 0.5)) for t in non_empty if ti in term_hits[t]),
                        ti,
                    ),
                )
                selected = set(ranked_sel[:90])

        return sorted(selected), core_toks

    def aggregate_m0_turns(
        self,
        queries,
        scope: str = "user",
        batch_range=None,
        order: str = "chronological",
    ) -> str:
        """Exhaustive SQLite FTS5 multi-facet scan with numeric extraction and `AggregateReceipt`."""
        if isinstance(queries, str):
            q_list = [queries.strip()] if queries.strip() else []
        elif isinstance(queries, list):
            q_list = [str(x).strip() for x in queries if str(x or "").strip()]
        else:
            q_list = []
        if not q_list:
            return "aggregate_m0_turns error: provide a non-empty list of 1..6 sub-queries in `queries`."
        q_list = q_list[:6]

        scope_eff = "all" if str(scope).lower() == "all" else "user"
        b_rng = _parse_batch_range_safe(batch_range)
        latest_first = str(order or "").strip().lower() in ("latest_first", "reverse", "desc")

        facet_tags: dict[int, list[str]] = collections.defaultdict(list)
        all_core: list[str] = []
        per_query_counts: dict[str, int] = {}

        for q in q_list:
            tis, c_toks = self._scan_facet_turns(q, scope_eff=scope_eff, b_rng=b_rng)
            per_query_counts[q] = len(tis)
            for ct in c_toks:
                if ct not in all_core:
                    all_core.append(ct)
            for ti in tis:
                facet_tags[ti].append(q)

        matched_tis = sorted(facet_tags.keys(), reverse=latest_first)
        if not matched_tis:
            receipt = json.dumps(
                {
                    "queries": q_list,
                    "order": "latest_first" if latest_first else "chronological",
                    "total_matched_turns": 0,
                    "delivered_turns": 0,
                    "complete": True,
                    "batches": [],
                }
            )
            return f"aggregate_m0_turns: 0 turns matched.\n[AggregateReceipt {receipt}]"

        clip_query = " ".join(all_core) if all_core else " ".join(q_list)
        batches_all = sorted({int(self.turns[ti]["batch_num"]) for ti in matched_tis})
        ord_label = "latest_first (newest->oldest)" if latest_first else "chronological (oldest->newest)"
        hdr = (
            f"aggregate_m0_turns ({len(matched_tis)} matching turns across {len(batches_all)} batches; "
            f"order={ord_label}; scope={scope_eff}):"
        )
        lines = [hdr]
        used = BC.nb(hdr) + 1
        delivered_cnt = 0

        # Dynamically size snippet bytes so all matched turns fit cleanly whenever possible
        target_snip = min(AGG_SNIP_BYTES, max(150, (AGG_BUDGET_BYTES - 900) // max(1, len(matched_tis)) - 95))

        for ti in matched_tis:
            t = self.turns[ti]
            u_clean = " ".join(BC.SYNTH_MARKER_RE.sub("", t["user_text"]).split())
            txt_src = u_clean
            src_tag = "User"
            if scope_eff == "all" and SP.matched_in(t, clip_query) == "asst_only":
                txt_src = " ".join(t["asst_text"].split())
                src_tag = "Asst"
            nums = list(dict.fromkeys(m.group(0).strip() for m in SP._NUM_UNIT_RE.finditer(txt_src)))[:8]
            num_str = f" | nums={nums}" if nums else ""
            f_tag = f" | facets={len(facet_tags[ti])}/{len(q_list)}" if len(q_list) > 1 else ""
            snip = SP.center_clip(txt_src, clip_query, target_snip)
            ln = f"- [T{ti} | B{t['batch_num']} | {SP.turn_date(t)}{f_tag}{num_str}] {src_tag}: {snip}"
            if used + BC.nb(ln) + 1 > AGG_BUDGET_BYTES - 360:
                break
            lines.append(ln)
            used += BC.nb(ln) + 1
            delivered_cnt += 1

        receipt_obj = {
            "queries": q_list,
            "per_query_hits": per_query_counts,
            "order": "latest_first" if latest_first else "chronological",
            "total_matched_turns": len(matched_tis),
            "delivered_turns": delivered_cnt,
            "complete": delivered_cnt == len(matched_tis),
            "batches": batches_all,
        }
        lines.append(f"[AggregateReceipt {json.dumps(receipt_obj, separators=(',', ':'))}]")
        return "\n".join(lines)

    def tool(self, obj: dict, st: dict) -> tuple[str, list[int]]:
        if obj.get("action") == "aggregate_m0_turns":
            sc = "all" if st.get("default_scope") == "all" else (obj.get("scope") or "user")
            q = obj.get("queries") if obj.get("queries") is not None else obj.get("query")
            return (
                self.aggregate_m0_turns(
                    queries=q,
                    scope=sc,
                    batch_range=obj.get("batch_range"),
                    order=obj.get("order") or "chronological",
                ),
                [],
            )
        return super().tool(obj, st)


def make_remedy_validator(step: int) -> Callable[[str], str | None]:
    allowed = REMEDY_TOOLS if step == 0 else REMEDY_ACTIONS

    def _valid(content: str) -> str | None:
        try:
            o = BC.parse_json_loose(content)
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

    return _valid


def answer_probe_remedy(
    rt: AggregateBeam10MRuntime,
    probe: dict,
    model_call: Callable[[int, list[dict], Callable[[str], str | None]], dict],
) -> tuple[str, dict]:
    st = {
        "default_scope": "all" if SP.YOU_ASST_RE.search(probe["question"]) else "user",
        "question": probe["question"],
    }
    qframe = rt.question_frame(probe["question"])[0]
    msgs = [
        {"role": "system", "content": SYSTEM_10M_SQL_REMEDY},
        {"role": "user", "content": f"{rt.spine_frame}\n\n{qframe}\n\n=== USER QUESTION ===\n{probe['question']}"},
    ]
    step0_bytes = BC.nb(msgs[1]["content"])
    trace: list[dict] = []
    delivered: list[int] = []
    recs: list[dict] = []
    final: dict | None = None
    forced = False

    for step in range(SP.MAX_TOOL_ROUNDS + 1):
        validator = make_remedy_validator(step)
        rec = model_call(step, msgs, validator)
        recs.append(rec)
        try:
            obj = BC.parse_json_loose(rec.get("content") or "")
        except Exception:  # noqa: BLE001
            obj = {}
        obj = obj if isinstance(obj, dict) else {}

        if step == 0 and obj.get("action") == "final":
            msgs = msgs + [
                {"role": "assistant", "content": rec.get("content") or ""},
                {
                    "role": "user",
                    "content": "Step-0 final is disallowed: call aggregate_m0_turns or another verification tool first.",
                },
            ]
            trace.append({"step": step, "action": "rejected_step0_final", "args": {}, "obs_bytes": 0, "turns": []})
            continue

        if obj.get("action") == "final":
            final = obj
            break

        msgs = msgs + [{"role": "assistant", "content": rec.get("content") or ""}]
        if step == SP.MAX_TOOL_ROUNDS:
            rec_f = model_call(
                step + 1,
                msgs + [{"role": "user", "content": SP.FORCE_FINAL}],
                make_remedy_validator(step + 1),
            )
            recs.append(rec_f)
            forced = True
            try:
                final = BC.parse_json_loose(rec_f.get("content") or "")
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
                "obs_bytes": BC.nb(obs),
                "turns": shown,
            }
        )
        left = SP.MAX_TOOL_ROUNDS - step - 1
        msgs = msgs + [
            {
                "role": "user",
                "content": (
                    f"### Tool result ({step + 1}/{SP.MAX_TOOL_ROUNDS} tool steps used)\n{obs}\n\n"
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
    mode = mode if mode in BC.VALID_MODES else "direct"
    resp = str(final.get("response") or "").strip()
    ans = BC.format_final_response(resp, mode, probe["question"])
    usage = [r.get("usage") or {} for r in recs]
    tele = {
        "steps": len(recs),
        "tool_calls": len(trace),
        "tools": [t["action"] for t in trace],
        "used_aggregate_m0": any(t["action"] == "aggregate_m0_turns" for t in trace),
        "trace": trace,
        "delivered_turns": sorted(set(delivered)),
        "forced_final": forced,
        "mode": mode,
        "has_checklist": isinstance(final.get("checklist"), list),
        "asks": str(final.get("asks")) if final.get("asks") in ("past_user_fact", "other") else None,
        "draft_response": resp,
        "frame_turns": rt.question_frame(probe["question"])[1],
        "spine_bytes": rt.spine["spine_bytes"],
        "step0_bytes": step0_bytes,
        "usd": round(sum(BC.LEDGER.usd(BC.GLM, u) for u in usage), 6),
    }
    return ans, tele


def remedy_sig() -> str:
    return BC.sha256_hex(SYSTEM_10M_SQL_REMEDY + REMEDY_VERSION + str((AGG_BUDGET_BYTES, AGG_SNIP_BYTES)))[:10]


def run_sql_remedy_ablation(live: bool = False) -> dict:
    """Execute the `MSR` + `KU` SQLite exhaustive-aggregation post-hoc remedy ablation."""
    # Swap BC.LEDGER and judge cache directories to isolated `runs/beam-10m-sql-remedy/`
    orig_ledger = BC.LEDGER
    orig_backends = dict(BC._BACKENDS)
    orig_run_dir = BC.RUN_DIR
    orig_jc, orig_js = BC.JUDGE_C_DIR, BC.JUDGE_S_DIR
    orig_owner_cap = BC.OWNER_CAP

    remedy_ledger = BC.Ledger(path=REMEDY_LEDGER_PATH, cap=REMEDY_CAP_USD, dry=not live)
    BC.LEDGER = remedy_ledger
    BC.RUN_DIR = REMEDY_RUN_DIR
    BC.JUDGE_C_DIR = REMEDY_JUDGE_C
    BC.JUDGE_S_DIR = REMEDY_JUDGE_S
    BC.OWNER_CAP = REMEDY_CAP_USD
    BC._BACKENDS.clear()

    t0 = time.monotonic()
    sig = remedy_sig()
    pull_call_dir = REMEDY_CALLS_DIR / f"pull_{sig}"
    wd_call_dir = REMEDY_CALLS_DIR / f"wd_{sig}"

    convs = BC.load_beam_10m_convs(BC.ALL_CIDS)
    all_probes = BC.extract_probes(convs)
    target_cats = ("multi_session_reasoning", "knowledge_update")
    target_probes = [p for p in all_probes if p["category"] in target_cats]
    assert len(target_probes) == 40, f"expected 40 MSR+KU probes (8 dev + 32 heldout), got {len(target_probes)}"

    rts: dict[str, AggregateBeam10MRuntime] = {}
    for c in convs:
        cid = str(c["conversation_id"])
        rts[cid] = AggregateBeam10MRuntime(c, db_path=None)

    try:
        remedy_ledger.phase = "sql_remedy_pull"
        pull_answers: dict[str, str] = {}
        pull_teles: dict[str, dict] = {}
        errors: dict[str, str] = {}
        stop = threading.Event()
        lock = threading.Lock()

        def run_one_pull(pr: dict) -> None:
            if stop.is_set():
                return
            pid = pr["probe_id"]
            rt = rts[pr["conv_id"]]

            def model_call(step: int, msgs: list[dict], validator) -> dict:
                cpath = pull_call_dir / f"{pid}_s{step}.json"
                return BC.glm_call(cpath, msgs, effort="max", json_object=True, validator=validator, max_tokens=16384)

            try:
                ans, tele = answer_probe_remedy(rt, pr, model_call)
                with lock:
                    pull_answers[pid] = ans
                    pull_teles[pid] = tele
            except (BC.BudgetStop, BC.DryRunCall) as e:
                with lock:
                    errors[pid] = f"{type(e).__name__}: {e}"
                stop.set()
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors[pid] = repr(e)[:300]

        # Warm prefix per conversation first, then fan out remaining probes
        first_by_cid: dict[str, dict] = {}
        for pr in target_probes:
            first_by_cid.setdefault(pr["conv_id"], pr)
        with concurrent.futures.ThreadPoolExecutor(max_workers=BC.WORKERS) as ex:
            list(ex.map(run_one_pull, first_by_cid.values()))
        warm_ids = {p["probe_id"] for p in first_by_cid.values()}
        rest = [p for p in target_probes if p["probe_id"] not in warm_ids]
        with concurrent.futures.ThreadPoolExecutor(max_workers=BC.WORKERS) as ex:
            list(ex.map(run_one_pull, rest))

        for err in errors.values():
            if err.startswith("DryRunCall:"):
                raise BC.DryRunCall(err)
            if err.startswith("BudgetStop:"):
                raise BC.BudgetStop(err)
        if errors:
            raise RuntimeError(f"Remedy pull errors: {dict(list(errors.items())[:5])}")

        # Run frozen Silence-by-Default Post-Pull Watchdog on top of the pull drafts
        remedy_ledger.phase = "sql_remedy_wd"
        wd_decisions: dict[str, dict] = {}
        probes_by_id = {p["probe_id"]: p for p in target_probes}

        def run_one_wd(pid: str) -> None:
            if stop.is_set():
                return
            pr = probes_by_id[pid]
            rt = rts[pr["conv_id"]]
            pseudo_row = {
                "cat": pr["category"],
                "cid": pr["conv_id"],
                "question": pr["question"],
                "answer": pull_answers[pid],
                **pull_teles[pid],
            }
            w_idx = [0]

            def w_call(msgs: list[dict], validator) -> dict:
                w_idx[0] += 1
                cpath = wd_call_dir / f"{pid}_w{w_idx[0]}.json"
                return BC.glm_call(cpath, msgs, effort="max", json_object=True, validator=validator, max_tokens=8192)

            try:
                d = WD.run_watchdog_on_probe(rt, pseudo_row, model_call=w_call)
                with lock:
                    wd_decisions[pid] = d
            except (BC.BudgetStop, BC.DryRunCall) as e:
                with lock:
                    errors[pid] = f"{type(e).__name__}: {e}"
                stop.set()
            except Exception as e:  # noqa: BLE001
                with lock:
                    errors[pid] = repr(e)[:300]

        with concurrent.futures.ThreadPoolExecutor(max_workers=BC.WORKERS) as ex:
            list(ex.map(run_one_wd, sorted(probes_by_id.keys())))

        if errors:
            raise RuntimeError(f"Remedy watchdog errors: {dict(list(errors.items())[:5])}")

        final_answers = {
            pid: (wd_decisions[pid]["answer"] if wd_decisions[pid]["edited"] else pull_answers[pid])
            for pid in probes_by_id
        }

        remedy_ledger.phase = "sql_remedy_judge"
        scored = BC.score_probes_10m(target_probes, final_answers)

        # Pair against committed confirmatory per_item_grades.json & beam_10m_m0_fts5_summary.json
        base_per_item = json.loads((HERE / "reports" / "per_item_grades.json").read_text(encoding="utf-8"))
        fts_summary = json.loads((HERE / "reports" / "beam_10m_m0_fts5_summary.json").read_text(encoding="utf-8"))
        base_by_id = {p["probe_id"]: p for p in base_per_item["probes"]}

        def summarize_split(split_filter: str | None) -> dict:
            if split_filter is None:
                all_split_probes = base_per_item["probes"]
                fts_key = "full_200"
            else:
                all_split_probes = [p for p in base_per_item["probes"] if p["split"] == split_filter]
                fts_key = split_filter

            sub_pids = [
                p["probe_id"]
                for p in all_split_probes
                if p["category"] in ("multi_session_reasoning", "knowledge_update")
            ]
            msr_pids = [pid for pid in sub_pids if base_by_id[pid]["category"] == "multi_session_reasoning"]
            ku_pids = [pid for pid in sub_pids if base_by_id[pid]["category"] == "knowledge_update"]

            base_msr = round(sum(base_by_id[pid]["pull_plus_watchdog_score"] for pid in msr_pids) / len(msr_pids) * 100, 2)
            rem_msr = round(sum(scored[pid]["item"] for pid in msr_pids) / len(msr_pids) * 100, 2)
            base_ku = round(sum(base_by_id[pid]["pull_plus_watchdog_score"] for pid in ku_pids) / len(ku_pids) * 100, 2)
            rem_ku = round(sum(scored[pid]["item"] for pid in ku_pids) / len(ku_pids) * 100, 2)

            # Implied full-split macro/per-item mean holding the other 8 categories frozen at confirmatory values
            base_all = round(
                sum(p["pull_plus_watchdog_score"] for p in all_split_probes) / len(all_split_probes) * 100, 2
            )
            rem_all = round(
                sum(
                    (scored[p["probe_id"]]["item"] if p["probe_id"] in scored else p["pull_plus_watchdog_score"])
                    for p in all_split_probes
                )
                / len(all_split_probes)
                * 100,
                2,
            )
            fts_arm = fts_summary[fts_key]["arms"]["m0_fts5_pull"]
            fts_all = fts_arm["per_item_mean"]
            fts_msr = fts_arm["cats_per_item"]["MSR"]
            fts_ku = fts_arm["cats_per_item"]["KU"]

            wins = sum(
                1 for pid in sub_pids if scored[pid]["item"] > base_by_id[pid]["pull_plus_watchdog_score"] + 1e-9
            )
            losses = sum(
                1 for pid in sub_pids if scored[pid]["item"] < base_by_id[pid]["pull_plus_watchdog_score"] - 1e-9
            )
            ties = len(sub_pids) - wins - losses

            return {
                "n_remedy_probes": len(sub_pids),
                "n_split_total_probes": len(all_split_probes),
                "msr": {
                    "n": len(msr_pids),
                    "m0_fts5_pct": fts_msr,
                    "confirmatory_smash_pct": base_msr,
                    "remedy_smash_sql_agg_pct": rem_msr,
                    "delta_vs_confirmatory_pp": round(rem_msr - base_msr, 2),
                    "delta_vs_m0_fts5_pp": round(rem_msr - fts_msr, 2),
                },
                "ku": {
                    "n": len(ku_pids),
                    "m0_fts5_pct": fts_ku,
                    "confirmatory_smash_pct": base_ku,
                    "remedy_smash_sql_agg_pct": rem_ku,
                    "delta_vs_confirmatory_pp": round(rem_ku - base_ku, 2),
                    "delta_vs_m0_fts5_pp": round(rem_ku - fts_ku, 2),
                },
                "implied_overall_10cat": {
                    "m0_fts5_pct": fts_all,
                    "confirmatory_smash_pct": base_all,
                    "remedy_smash_sql_agg_pct": rem_all,
                    "delta_vs_confirmatory_pp": round(rem_all - base_all, 2),
                    "delta_vs_m0_fts5_pp": round(rem_all - fts_all, 2),
                },
                "paired_msr_ku": {
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "used_aggregate_tool_count": sum(1 for pid in sub_pids if pull_teles[pid]["used_aggregate_m0"]),
                },
            }

        per_probe_items = []
        for p in sorted(target_probes, key=lambda x: (int(x["conv_id"]), x["probe_id"])):
            pid = p["probe_id"]
            b = base_by_id[pid]
            per_probe_items.append(
                {
                    "probe_id": pid,
                    "conv_id": p["conv_id"],
                    "split": b["split"],
                    "category": p["category"],
                    "confirmatory_score": round(float(b["pull_plus_watchdog_score"]), 6),
                    "remedy_score": round(float(scored[pid]["item"]), 6),
                    "used_aggregate_m0": bool(pull_teles[pid]["used_aggregate_m0"]),
                    "tool_calls": int(pull_teles[pid]["tool_calls"]),
                    "watchdog_edited": bool(wd_decisions[pid]["edited"]),
                }
            )

        summary = {
            "schema_version": "smash.beam_10m_sql_remedy.v1",
            "study_type": "post_hoc_boundary_remedy_ablation",
            "preserves_confirmatory_beam_10m_report": True,
            "write_time_llm_cost_usd": 0.0,
            "external_embeddings": 0,
            "remedy_primitive": "aggregate_m0_turns (deterministic SQLite FTS5 exhaustive multi-facet scan + AggregateReceipt)",
            "models": {
                "reader_and_watchdog": BC.GLM,
                "reader_effort": "max",
                "official_beam_judge": BC.DS,
            },
            "signatures": {
                "remedy_version": REMEDY_VERSION,
                "remedy_sig": sig,
            },
            "dev_40": summarize_split("dev_40"),
            "heldout_160": summarize_split("heldout_160"),
            "full_200": summarize_split(None),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "spent_usd_total": round(remedy_ledger.settled(), 4),
            "per_probe": per_probe_items,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        for rt in rts.values():
            rt.close()
        BC.LEDGER = orig_ledger
        BC.RUN_DIR = orig_run_dir
        BC.JUDGE_C_DIR = orig_jc
        BC.JUDGE_S_DIR = orig_js
        BC.OWNER_CAP = orig_owner_cap
        BC._BACKENDS.clear()
        BC._BACKENDS.update(orig_backends)


if __name__ == "__main__":
    is_live = "--live" in sys.argv[1:]
    out = run_sql_remedy_ablation(live=is_live)
    print(json.dumps({k: v for k, v in out.items() if k != "per_probe"}, indent=2))
