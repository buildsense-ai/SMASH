"""NeurIPS 2026 MEME v1.1 2x2 Presentation-Control Deconfounding Ablation.

Isolates the causal contribution of transitive dependency closure (`Cl_T(S) + W^↑_T`) vs.
lossless M0 verbatim turn presentation (`--- LOSSLESS M0 BYTE-VERIFIED TURNS ---`) on the
exact same 100 episodes / 684 post-change questions / 2,476 zero-template generic records
(377 dependency links) from `meme_generic_ablation.py`:

2x2 Factorial Design ({No Cl_T, +Cl_T} x {No M0 Spans, +M0 Spans}, Budget = 2,600 B, T = 0):
1. `generic_row_level_store`          (No Cl_T, No M0 Spans)  -- reused from cache ($0)
2. `generic_row_level_plus_m0_spans`  (No Cl_T, +M0 Spans)     -- NEW matched-presentation baseline
3. `generic_smash_closure_no_m0_spans`(+Cl_T,  No M0 Spans)  -- NEW pure-closure ablation
4. `generic_smash_d_closure`          (+Cl_T,  +M0 Spans)     -- reused from cache ($0)

Isolation & Spend Safety:
- Hard `SPEND_CAP = 0.90` USD enforced via flock-safe Ledger in `runs/external-invalidation-pres-ctrl/`.
- Never modifies `meme_v11_summary.json`, `meme_generic_ablation.json`, `stale_summary.json`,
  `per_item_grades.json`, `runs/external-invalidation/cache_meme_generic/`, or `paper/`.
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import re
from pathlib import Path

try:
    from . import ext_core as E
    from . import meme_eval as M
    from . import meme_generic_ablation as G
except ImportError:  # pragma: no cover
    import ext_core as E  # type: ignore[no-redef]
    import meme_eval as M  # type: ignore[no-redef]
    import meme_generic_ablation as G  # type: ignore[no-redef]

PRES_CTRL_RUNS_DIR = E.ROOT / "runs" / "external-invalidation-pres-ctrl"
PRES_CTRL_LEDGER_PATH = PRES_CTRL_RUNS_DIR / "ledger_pres_ctrl.jsonl"
PRES_CTRL_CACHE_DIR = PRES_CTRL_RUNS_DIR / "cache"
PRES_CTRL_GRADES_PATH = PRES_CTRL_RUNS_DIR / "per_item_grades_pres_ctrl.json"
PRES_CTRL_REPORT_PATH = E.REPORTS_DIR / "meme_presentation_control.json"
SPEND_CAP = 0.90

# Keep ext_core global CACHE_DIR pointed to isolated pres-ctrl cache dir (never mutate generic cache)
E.CACHE_DIR = PRES_CTRL_CACHE_DIR
M.E.CACHE_DIR = PRES_CTRL_CACHE_DIR

ARMS_PRES_CTRL = (
    "generic_row_level_store",
    "generic_row_level_plus_m0_spans",
    "generic_smash_closure_no_m0_spans",
    "generic_smash_d_closure",
)
BASELINE_CACHED_ARMS = frozenset({"generic_row_level_store", "generic_smash_d_closure"})
MEME_CTX_BUDGET = M.MEME_CTX_BUDGET
TASK_TYPES = M.TASK_TYPES


# --------------------------------------------------------------------------- Read-Only Cache Helpers
def _read_item_cache_in_dir(cache_dir: Path, namespace: str, cache_key: str, ctx_sig: str = "") -> str | None:
    """Read-only lookup in a specified cache directory without mutating global CACHE_DIR."""
    ns_dir = cache_dir / namespace
    if not ns_dir.exists():
        return None
    safe_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(cache_key))[:64]
    if ctx_sig:
        exact = ns_dir / f"{safe_prefix}_item_{ctx_sig[:20]}.json"
        if exact.exists():
            try:
                obj = json.loads(exact.read_text(encoding="utf-8"))
                txt = str(obj.get("content") or "").strip()
                if txt:
                    return txt
            except Exception:  # noqa: BLE001
                pass
    for p in sorted(ns_dir.glob(f"{safe_prefix}_*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if ctx_sig and obj.get("ctx_sig") and obj.get("ctx_sig") != ctx_sig[:20]:
                continue
            txt = str(obj.get("content") or "").strip()
            if txt:
                return txt
        except Exception:  # noqa: BLE001
            continue
    return None


def _read_cached_write_extract(eid: str) -> list[dict]:
    """Load pre-extracted generic raw records from `cache_meme_generic/meme_generic_write_extract_v1` at $0."""
    ns_dir = G.GENERIC_CACHE_DIR / "meme_generic_write_extract_v1"
    safe_prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(eid))[:64]
    if not ns_dir.exists():
        raise FileNotFoundError(f"Generic write-extract cache dir missing: {ns_dir}")
    for p in sorted(ns_dir.glob(f"{safe_prefix}_*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            txt = str(obj.get("content") or "").strip()
            if txt and M.valid_meme_extract_json(txt):
                parsed = E.parse_json_loose(txt)
                raw_recs = parsed.get("records", []) if isinstance(parsed, dict) else parsed
                if isinstance(raw_recs, list):
                    return raw_recs
        except Exception:  # noqa: BLE001
            continue
    raise FileNotFoundError(f"Missing cached generic write extraction for episode {eid!r} in {ns_dir}")


def load_cached_generic_episode(ep: dict) -> dict:
    """Reconstruct exact zero-template indexed episode from cached write extraction ($0.00)."""
    clean_ep = M.strip_meme_episode_for_indexing(ep)
    eid = clean_ep["episode_id"]
    m0 = E.build_session_m0_store(eid, clean_ep["sessions"])
    raw_recs = _read_cached_write_extract(eid)
    records = G.canonicalize_generic_records(raw_recs, m0)
    return {
        "episode_id": eid,
        "m0": m0,
        "records": records,
    }


# --------------------------------------------------------------------------- 2x2 Matched-Presentation Context Builders
def _pack_with_m0_spans(
    lines: list[str],
    active_entries: dict[str, dict],
    ordered_slots: list[str],
    matched: list[str],
    m0: dict,
    fts: E.M0FTSIndex,
    question: str,
    horizon_t: int,
    max_bytes: int,
) -> str:
    """Attach `--- LOSSLESS M0 BYTE-VERIFIED TURNS ---` using the exact packing rule of `generic_smash_d_closure`."""
    verbatim_pulls: list[str] = []
    for sl in ordered_slots:
        if sl not in active_entries:
            continue
        ent = active_entries[sl]
        val = str(ent.get("value") or "")
        if (sl in matched[:2] or len(val) >= 80) and len(verbatim_pulls) < 2:
            t_idx = int(ent.get("turn_idx", -1))
            if 0 <= t_idx < len(m0["turns"]):
                span = m0["turns"][t_idx]["source_span"]
                sliced = E.slice_verified_span(m0, span, horizon_t=horizon_t)
                if sliced:
                    u_only = m0["turns"][t_idx]["user_text"].strip()
                    verbatim_pulls.append(f"[M0 Visible_T SHA256-Verified Turn {t_idx} ({sl})]: {u_only}")

    if not matched:
        for ti in fts.search(question, horizon_t=horizon_t, scope="user", limit=2):
            span = m0["turns"][ti]["source_span"]
            if E.verify_span_visible_at_t(m0, span, horizon_t=horizon_t):
                verbatim_pulls.append(f"[M0 Visible_T SHA256-Verified Turn {ti}]: {m0['turns'][ti]['user_text'].strip()}")

    base_txt = "\n".join(lines)
    if verbatim_pulls and E.nb(base_txt) + 120 < max_bytes:
        rem = max_bytes - E.nb(base_txt) - 60
        v_block = "--- LOSSLESS M0 BYTE-VERIFIED TURNS ---\n" + "\n".join(verbatim_pulls)
        if E.nb(v_block) <= rem:
            return f"{base_txt}\n\n{v_block}"
        if "verbatim" in question.lower() or "exact" in question.lower():
            keep_base = max(400, max_bytes - E.nb(v_block) - 20)
            return E.clip_utf8(f"{E.clip_utf8(base_txt, keep_base)}\n\n{v_block}", max_bytes)
        return f"{base_txt}\n\n{E.clip_utf8(v_block, rem)}"
    return E.clip_utf8(base_txt, max_bytes)


def _render_row_level_lines(records: list[dict], question: str, horizon_t: int) -> tuple[dict, list[str], list[str], list[str]]:
    st = E.resolve_row_level_state_at_t(records, horizon_t=horizon_t)
    all_slots = sorted(set(st["active"]) | set(st["deleted"]) | set(st["history"]))
    matched = M._match_slots_for_question(question, all_slots)
    ordered_slots = matched + [s for s in all_slots if s not in matched]

    lines = ["=== ROW-LEVEL KEY-VALUE STATE STORE (single-key updates & deletions) ==="]
    for sl in ordered_slots:
        if sl in st["deleted"]:
            lines.append(f"- {sl}: [DELETED AT USER REQUEST]")
        elif sl in st["active"]:
            val = st["active"][sl]["value"]
            hist = st["history"].get(sl, [])
            if len(hist) > 1:
                lines.append(f"- {sl}: CURRENT = {val} | REVISION HISTORY (earliest -> latest): {' -> '.join(hist)}")
            else:
                lines.append(f"- {sl}: {val}")
    return st, matched, ordered_slots, lines


def _render_smash_closure_lines(records: list[dict], question: str, horizon_t: int) -> tuple[dict, list[str], list[str], list[str]]:
    st = E.resolve_smash_state_at_t(records, horizon_t=horizon_t)
    all_slots = sorted(set(st["active"]) | set(st["w_up"]) | set(st["deleted"]) | set(st["history"]))
    matched = M._match_slots_for_question(question, all_slots)
    ordered_slots = matched + [s for s in all_slots if s not in matched]

    seed_nids = [st["latest_nid_by_slot"][sl] for sl in matched[:4] if sl in st["latest_nid_by_slot"]]
    cl_nids, _ = E.closure_bfs(st["nodes"], st["edges"], seed_nids) if seed_nids else ([], [])

    lines = [
        f"=== SMASH D-CLOSURE & PROVENANCE VIEW (horizon T={horizon_t}; |Cl_T|={len(cl_nids)} nodes) ==="
    ]
    gov_lines = []
    for sl in ordered_slots:
        if sl in st["w_up"]:
            w = st["w_up"][sl]
            gov_lines.append(
                f"- [WITHHELD W^↑_T | PREREQUISITE CHANGED] {sl}: prior value {w['prior_value']!r} relied on "
                f"'{w['invalidated_by']}', which changed in session {w['session_idx']} with no replacement declared."
            )
        elif sl in st["deleted"]:
            gov_lines.append(f"- [DELETED AT USER REQUEST] {sl}: deleted at user request.")
    if gov_lines:
        lines.append("--- GOVERNANCE & PREREQUISITE NOTICES ---")
        lines.extend(gov_lines)

    lines.append("--- ACTIVE CLOSURE-RESOLVED FACTS ---")
    for sl in ordered_slots:
        if sl not in st["active"]:
            continue
        ent = st["active"][sl]
        val = ent["value"]
        hist = st["history"].get(sl, [])
        cas_tag = f" [propagated via D-closure cascade when '{ent['cascade_from']}' changed]" if ent.get("via_cascade") else ""
        if len(hist) > 1:
            lines.append(
                f"- {sl}: CURRENT = {val}{cas_tag} | FULL CHRONOLOGICAL HISTORY (earliest -> latest): {' -> '.join(hist)}"
            )
        else:
            lines.append(f"- {sl}: {val}{cas_tag}")
    return st, matched, ordered_slots, lines


def build_pres_ctrl_context(
    arm: str,
    indexed: dict,
    fts: E.M0FTSIndex,
    question: str,
    horizon_t: int,
    max_bytes: int = MEME_CTX_BUDGET,
) -> str:
    """Build equal-budget (<= 2,600 B) context for one of the 4 cells in the 2x2 factorial."""
    if arm in BASELINE_CACHED_ARMS:
        return G.build_generic_arm_context(arm, indexed, fts, question, horizon_t, max_bytes=max_bytes)

    m0 = indexed["m0"]
    records = indexed["records"]

    if arm == "generic_row_level_plus_m0_spans":
        st, matched, ordered_slots, lines = _render_row_level_lines(records, question, horizon_t)
        return _pack_with_m0_spans(
            lines, st["active"], ordered_slots, matched, m0, fts, question, horizon_t, max_bytes
        )

    if arm == "generic_smash_closure_no_m0_spans":
        _, _, _, lines = _render_smash_closure_lines(records, question, horizon_t)
        return E.clip_utf8("\n".join(lines), max_bytes)

    raise ValueError(f"Unknown presentation-control arm {arm!r}")


# --------------------------------------------------------------------------- Reader & Blind Judge Runner
def _lookup_read_cache(model_tag: str, arm: str, job_key: str, ctx_sig: str) -> str | None:
    if arm in BASELINE_CACHED_ARMS:
        ns_base = f"meme_generic_read_{model_tag}_{arm}_v1"
        hit = _read_item_cache_in_dir(G.GENERIC_CACHE_DIR, ns_base, job_key, ctx_sig=ctx_sig)
        if hit is not None:
            return hit
    ns_ctrl = f"meme_pres_ctrl_read_{model_tag}_{arm}_v1"
    return _read_item_cache_in_dir(PRES_CTRL_CACHE_DIR, ns_ctrl, job_key, ctx_sig=ctx_sig)


def _lookup_judge_cache(blind_id: str) -> str | None:
    for cdir in (PRES_CTRL_CACHE_DIR, G.GENERIC_CACHE_DIR):
        hit = _read_item_cache_in_dir(cdir, "meme_judge_v1", f"j_{blind_id}")
        if hit is not None:
            return hit
    return None


def _run_model_reader_and_judge(
    model: str,
    arms: tuple[str, ...],
    eval_jobs: list[dict],
    ctx_cache: dict[tuple[str, str], str],
    ledger: E.Ledger,
    *,
    workers: int = 12,
) -> dict[tuple[str, str, str], dict]:
    """Run batched reader + deterministic scorer + blind judge for one model across the 2x2 arms."""
    E.CACHE_DIR = PRES_CTRL_CACHE_DIR
    M.E.CACHE_DIR = PRES_CTRL_CACHE_DIR
    m_tag = "ds" if "deepseek" in model else "glm"
    responses_by_key: dict[tuple[str, str, str], str] = {}
    batch_jobs: list[tuple[str, str, list[dict]]] = []

    for arm in arms:
        uncached: list[dict] = []
        for job in eval_jobs:
            ctx = ctx_cache[(arm, job["job_key"])]
            csig = E.sha256_hex(ctx)[:20]
            hit = _lookup_read_cache(m_tag, arm, job["job_key"], csig)
            if hit is not None:
                responses_by_key[(model, arm, job["job_key"])] = hit
            else:
                uncached.append(job)
        batches = E.group_distinct_cluster_batches(uncached, cluster_fn=lambda j: j["eid"], batch_size=16)
        for b in batches:
            batch_jobs.append((model, arm, b))

    def _run_read_batch(mdl: str, arm_name: str, batch: list[dict]) -> list[tuple[tuple[str, str, str], str]]:
        ns_name = f"meme_pres_ctrl_read_{m_tag}_{arm_name}_v1"
        phase_name = f"meme_pres_ctrl_read_{m_tag}_{arm_name}"
        if len(batch) == 1:
            j0 = batch[0]
            ctx0 = ctx_cache[(arm_name, j0["job_key"])]
            res0 = E.call_llm(
                ledger,
                mdl,
                [
                    {"role": "system", "content": G.SYSTEM_GENERIC_READER},
                    {"role": "user", "content": f"=== MEMORY CONTEXT ===\n{ctx0}\n\n=== USER QUESTION ===\n{j0['q']['question']}"},
                ],
                max_tokens=1024,
                temperature=0.0,
                phase=phase_name,
            )
            E.write_item_cache(ns_name, j0["job_key"], res0["content"], ctx_sig=E.sha256_hex(ctx0)[:20])
            return [((mdl, arm_name, j0["job_key"]), res0["content"])]

        item_blocks = []
        for idx_i, jb in enumerate(batch, start=1):
            ctx_i = ctx_cache[(arm_name, jb["job_key"])]
            item_blocks.append(
                f"=== [ITEM {idx_i} MEMORY CONTEXT] ===\n{ctx_i}\n"
                f"=== [ITEM {idx_i} QUESTION] ===\n{jb['q']['question']}"
            )

        def _valid_batch_ans(txt: str) -> bool:
            try:
                o = E.parse_json_loose(txt)
                ans = o.get("answers") if isinstance(o, dict) else None
                return isinstance(ans, dict) and all(str(k) in ans and str(ans[str(k)]).strip() for k in range(1, len(batch) + 1))
            except Exception:  # noqa: BLE001
                return False

        out_pairs: list[tuple[tuple[str, str, str], str]] = []
        ans_map: dict[str, str] = {}
        try:
            res_b = E.call_llm(
                ledger,
                mdl,
                [
                    {"role": "system", "content": G.SYSTEM_GENERIC_BATCH_READER},
                    {"role": "user", "content": "\n\n".join(item_blocks)},
                ],
                max_tokens=4096,
                temperature=0.0,
                json_object=True,
                validator=_valid_batch_ans,
                phase=phase_name,
            )
            parsed_b = E.parse_json_loose(res_b["content"])
            ans_map = {str(k): str(v).strip() for k, v in (parsed_b.get("answers") or {}).items()}
        except E.BudgetStop:
            raise
        except E.DryRunCall:
            raise
        except Exception:  # noqa: BLE001
            ans_map = {}

        for idx_i, jb in enumerate(batch, start=1):
            ctx_i = ctx_cache[(arm_name, jb["job_key"])]
            a_txt = ans_map.get(str(idx_i), "").strip()
            if not a_txt:
                r1 = E.call_llm(
                    ledger,
                    mdl,
                    [
                        {"role": "system", "content": G.SYSTEM_GENERIC_READER},
                        {"role": "user", "content": f"=== MEMORY CONTEXT ===\n{ctx_i}\n\n=== USER QUESTION ===\n{jb['q']['question']}"},
                    ],
                    max_tokens=1024,
                    temperature=0.0,
                    phase=phase_name,
                )
                a_txt = r1["content"]
            E.write_item_cache(ns_name, jb["job_key"], a_txt, ctx_sig=E.sha256_hex(ctx_i)[:20])
            out_pairs.append(((mdl, arm_name, jb["job_key"]), a_txt))
        return out_pairs

    pool_workers = min(workers, 6 if model == E.MODEL_GLM else 12)
    if batch_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futs = [pool.submit(_run_read_batch, m, a, b) for m, a, b in batch_jobs]
            for fut in concurrent.futures.as_completed(futs):
                for k, txt in fut.result():
                    responses_by_key[k] = txt

    # Identical deterministic scorer + blind judge from meme_eval.py
    raw_outputs: dict[tuple[str, str, str], dict] = {}
    pending_judges: list[tuple[tuple[str, str, str], dict, str]] = []

    for arm in arms:
        for job in eval_jobs:
            k = (model, arm, job["job_key"])
            resp_txt = responses_by_key.get(k, "")
            ctx = ctx_cache[(arm, job["job_key"])]
            det = M.score_meme_deterministic(job["q"], resp_txt, is_before=job["is_before"])
            if not det["needs_judge"]:
                raw_outputs[k] = {
                    "response": resp_txt,
                    "det_correct": det["correct"],
                    "det_reason": det["reason"],
                    "judged": False,
                    "correct": int(bool(det["correct"])),
                    "ctx_bytes": E.nb(ctx),
                }
            else:
                tt = str(job["q"].get("task_type") or "")
                gold = str(job["q"].get("expected_answer") if job["is_before"] else job["q"].get("gold_answer") or "")
                blind_id = E.sha256_hex(
                    json.dumps({"tt": tt, "b": job["is_before"], "q": job["q"].get("question"), "g": gold, "r": resp_txt}, sort_keys=True)
                )[:20]
                cached_j = _lookup_judge_cache(blind_id)
                if cached_j is not None:
                    try:
                        j_ok = bool(E.parse_json_loose(cached_j).get("correct"))
                    except Exception:  # noqa: BLE001
                        j_ok = cached_j.strip().lower() == "true"
                    raw_outputs[k] = {
                        "response": resp_txt,
                        "det_correct": det["correct"],
                        "det_reason": det["reason"],
                        "judged": True,
                        "correct": int(j_ok),
                        "ctx_bytes": E.nb(ctx),
                    }
                else:
                    pending_judges.append((k, job, blind_id))
                    raw_outputs[k] = {
                        "response": resp_txt,
                        "det_correct": det["correct"],
                        "det_reason": det["reason"],
                        "judged": True,
                        "correct": int(bool(det["correct"])),
                        "ctx_bytes": E.nb(ctx),
                    }

    by_blind: dict[str, list[tuple[tuple[str, str, str], dict]]] = collections.defaultdict(list)
    for k, job, bid in pending_judges:
        by_blind[bid].append((k, job))
    unique_blind_items = [(bid, items[0][1], raw_outputs[items[0][0]]["response"]) for bid, items in sorted(by_blind.items())]
    judge_batches = [unique_blind_items[i : i + 10] for i in range(0, len(unique_blind_items), 10)]

    def _run_judge_batch(jbatch: list[tuple[str, dict, str]]) -> list[tuple[str, bool]]:
        blocks = []
        for idx_i, (_, jb, r_txt) in enumerate(jbatch, start=1):
            q = jb["q"]
            tt = "before_check" if jb["is_before"] else str(q.get("task_type") or "")
            gold = str(q.get("expected_answer") if jb["is_before"] else (q.get("gold_answer") or ""))
            ev = q.get("entity_values") or {}
            blocks.append(
                f"[ITEM {idx_i}]\nTASK_TYPE: {tt}\nQUESTION: {q.get('question')}\n"
                f"GOLD_RUBRIC: {gold}\nENTITY_VALUES: {json.dumps(ev, ensure_ascii=False)}\n"
                f"CANDIDATE_RESPONSE: {r_txt}"
            )

        def _valid_j(txt: str) -> bool:
            try:
                o = E.parse_json_loose(txt)
                v = o.get("verdicts") if isinstance(o, dict) else None
                return isinstance(v, dict) and all(str(i) in v for i in range(1, len(jbatch) + 1))
            except Exception:  # noqa: BLE001
                return False

        v_map: dict[str, bool] = {}
        try:
            res_j = E.call_llm(
                ledger,
                E.MODEL_DEEPSEEK,
                [
                    {"role": "system", "content": M.SYSTEM_MEME_BATCH_JUDGE},
                    {"role": "user", "content": "\n\n".join(blocks)},
                ],
                max_tokens=2048,
                temperature=0.0,
                reasoning_effort="none",
                json_object=True,
                validator=_valid_j,
                phase="meme_pres_ctrl_judge",
            )
            v_raw = E.parse_json_loose(res_j["content"]).get("verdicts") or {}
            v_map = {str(k): bool(val) for k, val in v_raw.items()}
        except (E.BudgetStop, E.DryRunCall):
            raise
        except Exception:  # noqa: BLE001
            v_map = {}

        out_v: list[tuple[str, bool]] = []
        for idx_i, (bid, jb, r_txt) in enumerate(jbatch, start=1):
            if str(idx_i) in v_map:
                ok_v = bool(v_map[str(idx_i)])
            else:
                ok_v = M.judge_meme_response(ledger, jb["job_key"], jb["q"], r_txt, is_before=jb["is_before"])
            E.write_item_cache("meme_judge_v1", f"j_{bid}", json.dumps({"correct": ok_v}))
            out_v.append((bid, ok_v))
        return out_v

    if judge_batches:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 12)) as j_pool:
            jfuts = [j_pool.submit(_run_judge_batch, jb) for jb in judge_batches]
            for fut in concurrent.futures.as_completed(jfuts):
                for bid, ok_v in fut.result():
                    for k, _ in by_blind[bid]:
                        raw_outputs[k]["correct"] = int(ok_v)

    return raw_outputs


# --------------------------------------------------------------------------- 2x2 Shapley Decomposition & Paired Comparisons
def compute_2x2_shapley(
    vec_00: list[int | float],
    vec_01: list[int | float],
    vec_10: list[int | float],
    vec_11: list[int | float],
) -> dict:
    """Exact two-player Shapley decomposition over {No Cl_T, +Cl_T} x {No M0, +M0}.

    - `vec_00`: generic_row_level_store           (No Cl_T, No M0)
    - `vec_01`: generic_row_level_plus_m0_spans   (No Cl_T, +M0)
    - `vec_10`: generic_smash_closure_no_m0_spans (+Cl_T,  No M0)
    - `vec_11`: generic_smash_d_closure           (+Cl_T,  +M0)
    """
    n = len(vec_00)
    if not (len(vec_01) == n and len(vec_10) == n and len(vec_11) == n):
        raise ValueError("All four 2x2 score vectors must have equal length")
    if n == 0:
        return {"n": 0}

    acc_00 = sum(vec_00) / n
    acc_01 = sum(vec_01) / n
    acc_10 = sum(vec_10) / n
    acc_11 = sum(vec_11) / n

    total_gain = acc_11 - acc_00
    cl_no_m0 = acc_10 - acc_00
    cl_plus_m0 = acc_11 - acc_01
    m0_no_cl = acc_01 - acc_00
    m0_with_cl = acc_11 - acc_10

    shap_cl = 0.5 * (cl_no_m0 + cl_plus_m0)
    shap_m0 = 0.5 * (m0_no_cl + m0_with_cl)
    interaction = cl_plus_m0 - cl_no_m0

    return {
        "n": n,
        "acc_no_cl_no_m0": round(acc_00, 6),
        "acc_no_cl_plus_m0": round(acc_01, 6),
        "acc_plus_cl_no_m0": round(acc_10, 6),
        "acc_plus_cl_plus_m0": round(acc_11, 6),
        "total_gain": round(total_gain, 6),
        "marginal_closure_kv_only": round(cl_no_m0, 6),
        "marginal_closure_plus_m0": round(cl_plus_m0, 6),
        "marginal_m0_without_closure": round(m0_no_cl, 6),
        "marginal_m0_with_closure": round(m0_with_cl, 6),
        "interaction_superadditivity": round(interaction, 6),
        "shapley_closure_cl_t_w_up": round(shap_cl, 6),
        "shapley_m0_verbatim_spans": round(shap_m0, 6),
        "shapley_share_closure": round(shap_cl / total_gain, 6) if abs(total_gain) > 1e-12 else None,
        "shapley_share_m0_spans": round(shap_m0 / total_gain, 6) if abs(total_gain) > 1e-12 else None,
    }


def _paired_bundle(
    vec_a_filt: list[int],
    vec_a_raw: list[int],
    vec_b_filt: list[int],
    vec_b_raw: list[int],
    after_jobs: list[dict],
    clusters_all: list[str],
) -> dict:
    per_cat = {}
    for tt in TASK_TYPES:
        idxs = [i for i, j in enumerate(after_jobs) if j["q"]["task_type"] == tt]
        if idxs:
            per_cat[tt] = E.paired_mcnemar_and_bootstrap(
                [vec_a_filt[i] for i in idxs],
                [vec_b_filt[i] for i in idxs],
                clusters=[clusters_all[i] for i in idxs],
            )
    return {
        "filtered": E.paired_mcnemar_and_bootstrap(vec_a_filt, vec_b_filt, clusters=clusters_all),
        "raw": E.paired_mcnemar_and_bootstrap(vec_a_raw, vec_b_raw, clusters=clusters_all),
        "by_category_filtered": per_cat,
    }


def evaluate_presentation_control(
    episodes: list[dict],
    ledger: E.Ledger,
    *,
    models: tuple[str, ...] = (E.MODEL_DEEPSEEK, E.MODEL_GLM),
    arms: tuple[str, ...] = ARMS_PRES_CTRL,
    workers: int = 12,
    include_trivial_pass: bool = True,
) -> dict:
    """Run 2x2 presentation-control ablation reusing cached generic extraction & baseline arms."""
    E.CACHE_DIR = PRES_CTRL_CACHE_DIR
    M.E.CACHE_DIR = PRES_CTRL_CACHE_DIR
    # Run constraint checks while preserving PRES_CTRL_CACHE_DIR
    orig_cache_dir = E.CACHE_DIR
    try:
        E.CACHE_DIR = G.GENERIC_CACHE_DIR
        audit_checks = G.verify_generic_prompt_constraints()
    finally:
        E.CACHE_DIR = orig_cache_dir
        M.E.CACHE_DIR = orig_cache_dir

    # Phase 1: Reconstruct indexed episodes from cached generic write extraction ($0.00)
    indexed_by_eid: dict[str, dict] = {ep["episode_id"]: load_cached_generic_episode(ep) for ep in episodes}

    op_counts: dict[str, int] = collections.Counter()
    unique_slots_per_ep: list[int] = []
    dep_links_count = 0
    for idx_obj in indexed_by_eid.values():
        recs = idx_obj["records"]
        slots_ep = set()
        for r in recs:
            op_counts[str(r.get("op"))] += 1
            if r.get("slot"):
                slots_ep.add(str(r["slot"]))
            if r.get("depends_on_slot"):
                dep_links_count += 1
        unique_slots_per_ep.append(len(slots_ep))

    # Build evaluation jobs: 684 after_questions + 384 Cas/Abs/Del before_questions
    eval_jobs: list[dict] = []
    for ep in episodes:
        eid = ep["episode_id"]
        pos_before = int(ep["before_questions"]["position_after_session"])
        pos_after = int(ep["after_questions"]["position_after_session"])

        if include_trivial_pass:
            for qi, bq in enumerate(ep["before_questions"]["questions"]):
                if bq["task_type"] in ("Cas", "Abs", "Del"):
                    b_key = f"{eid}::before::{bq['task_type']}::{','.join(bq.get('entity') or [])}::{bq.get('hop', 0)}"
                    eval_jobs.append(
                        {
                            "job_key": b_key,
                            "eid": eid,
                            "q_idx": qi,
                            "is_before": True,
                            "horizon_t": pos_before,
                            "q": bq,
                        }
                    )

        for qi, aq in enumerate(ep["after_questions"]["questions"]):
            a_key = f"{eid}::after::{qi}::{aq['task_type']}"
            b_match_key = f"{eid}::before::{aq['task_type']}::{','.join(aq.get('entity') or [])}::{aq.get('hop', 0)}"
            eval_jobs.append(
                {
                    "job_key": a_key,
                    "before_key": b_match_key if aq["task_type"] in ("Cas", "Abs", "Del") else None,
                    "eid": eid,
                    "domain": ep.get("domain", ""),
                    "q_idx": qi,
                    "is_before": False,
                    "horizon_t": pos_after,
                    "q": aq,
                }
            )

    # Pre-build deterministic contexts across all 4 arms with presentation/smuggling assertions
    ctx_cache: dict[tuple[str, str], str] = {}
    fts_by_eid = {eid: E.M0FTSIndex(idx_obj["m0"]) for eid, idx_obj in indexed_by_eid.items()}
    try:
        for job in eval_jobs:
            eid = job["eid"]
            for arm in arms:
                ctx = build_pres_ctrl_context(
                    arm,
                    indexed_by_eid[eid],
                    fts_by_eid[eid],
                    job["q"]["question"],
                    job["horizon_t"],
                    max_bytes=MEME_CTX_BUDGET,
                )
                header_only = ctx.split("--- LOSSLESS M0 BYTE-VERIFIED TURNS ---")[0]
                assert "UNCERTAIN" not in header_only, f"Smuggled UNCERTAIN in {arm} / {job['job_key']}"
                assert "EXPLICITLY REMOVED FROM MEMORY" not in header_only
                if arm in ("generic_row_level_store", "generic_smash_closure_no_m0_spans"):
                    assert "--- LOSSLESS M0 BYTE-VERIFIED TURNS ---" not in ctx
                ctx_cache[(arm, job["job_key"])] = ctx
    finally:
        for fts in fts_by_eid.values():
            fts.close()

    # Phase 2: Model reader inference + scoring + blind judging
    raw_outputs: dict[tuple[str, str, str], dict] = {}
    completed_models: list[str] = []
    skipped_models: dict[str, str] = {}

    for idx_m, model in enumerate(models):
        if idx_m > 0 and not ledger.dry:
            rem_usd = ledger.cap - ledger.settled()
            if rem_usd < 0.15:
                skipped_models[model] = f"Skipped due to remaining budget ${rem_usd:.4f} < $0.15 safety floor"
                continue
        model_outs = _run_model_reader_and_judge(
            model,
            arms,
            eval_jobs,
            ctx_cache,
            ledger,
            workers=workers,
        )
        raw_outputs.update(model_outs)
        completed_models.append(model)

    # Phase 3: Aggregate per-arm, paired McNemar, and 2x2 Shapley decomposition
    after_jobs = [j for j in eval_jobs if not j["is_before"]]
    before_jobs = [j for j in eval_jobs if j["is_before"]]
    clusters_all = [j["eid"] for j in after_jobs]

    results_by_model: dict[str, dict] = {}
    per_item_records: list[dict] = [
        {
            "id": j["job_key"],
            "eid": j["eid"],
            "task_type": j["q"]["task_type"],
            "hop": j["q"].get("hop"),
            "grades": {},
        }
        for j in after_jobs
    ]

    for model in completed_models:
        m_prefix = "ds" if "deepseek" in model else "glm"
        arm_tables: dict[str, dict] = {}
        arm_vectors_filtered: dict[str, list[int]] = {}
        arm_vectors_raw: dict[str, list[int]] = {}

        for arm in arms:
            vec_raw: list[int] = []
            vec_filt: list[int] = []
            by_cat_raw: dict[str, list[int]] = collections.defaultdict(list)
            by_cat_filt: dict[str, list[int]] = collections.defaultdict(list)
            by_cat_cl: dict[str, list[str]] = collections.defaultdict(list)
            ctx_bytes_list: list[int] = []
            m0_span_count = 0

            for idx_j, j in enumerate(after_jobs):
                out = raw_outputs[(model, arm, j["job_key"])]
                c_raw = int(out["correct"])
                b_key = j.get("before_key")
                if include_trivial_pass and b_key and (model, arm, b_key) in raw_outputs:
                    b_ok = int(raw_outputs[(model, arm, b_key)]["correct"])
                    c_filt = 1 if (c_raw == 1 and b_ok == 1) else 0
                else:
                    c_filt = c_raw

                per_item_records[idx_j]["grades"][f"{m_prefix}__{arm}"] = {
                    "filtered": c_filt,
                    "raw": c_raw,
                }

                tt = j["q"]["task_type"]
                hop = j["q"].get("hop")
                vec_raw.append(c_raw)
                vec_filt.append(c_filt)
                ctx_bytes_list.append(out["ctx_bytes"])
                if "--- LOSSLESS M0 BYTE-VERIFIED TURNS ---" in ctx_cache[(arm, j["job_key"])]:
                    m0_span_count += 1

                for bucket in ([tt, f"{tt}_hop{hop}"] if hop in (1, 2) else [tt]):
                    by_cat_raw[bucket].append(c_raw)
                    by_cat_filt[bucket].append(c_filt)
                    by_cat_cl[bucket].append(j["eid"])

            arm_vectors_raw[arm] = vec_raw
            arm_vectors_filtered[arm] = vec_filt

            cat_summary = {}
            for bucket in ("ER", "Agg", "Tr", "Del", "Cas", "Cas_hop1", "Cas_hop2", "Abs", "Abs_hop1", "Abs_hop2"):
                if bucket not in by_cat_filt:
                    continue
                n_b = len(by_cat_filt[bucket])
                f_mean = sum(by_cat_filt[bucket]) / max(1, n_b)
                r_mean = sum(by_cat_raw[bucket]) / max(1, n_b)
                ci_lo, ci_hi = E.single_arm_cluster_ci(by_cat_filt[bucket], clusters=by_cat_cl[bucket])
                cat_summary[bucket] = {
                    "n": n_b,
                    "filtered_acc": round(f_mean, 4),
                    "raw_acc": round(r_mean, 4),
                    "filtered_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                }

            ov_lo, ov_hi = E.single_arm_cluster_ci(vec_filt, clusters=clusters_all)
            raw_lo, raw_hi = E.single_arm_cluster_ci(vec_raw, clusters=clusters_all)
            present_types = [t for t in TASK_TYPES if t in cat_summary]
            macro_6_filt = sum(cat_summary[t]["filtered_acc"] for t in present_types) / max(1, len(present_types))
            macro_6_raw = sum(cat_summary[t]["raw_acc"] for t in present_types) / max(1, len(present_types))

            arm_tables[arm] = {
                "n_questions": len(vec_filt),
                "overall_filtered_acc": round(sum(vec_filt) / max(1, len(vec_filt)), 4),
                "overall_filtered_ci95": [round(ov_lo, 4), round(ov_hi, 4)],
                "overall_raw_acc": round(sum(vec_raw) / max(1, len(vec_raw)), 4),
                "overall_raw_ci95": [round(raw_lo, 4), round(raw_hi, 4)],
                "macro_6type_filtered_acc": round(macro_6_filt, 4),
                "macro_6type_raw_acc": round(macro_6_raw, 4),
                "mean_reader_context_bytes": round(sum(ctx_bytes_list) / max(1, len(ctx_bytes_list)), 1),
                "questions_with_m0_spans": m0_span_count,
                "by_category": cat_summary,
            }

        comparisons: dict[str, dict] = {}
        pairs_to_compare = [
            ("closure_no_m0_vs_row_level", "generic_smash_closure_no_m0_spans", "generic_row_level_store"),
            ("full_smash_vs_row_level_plus_m0", "generic_smash_d_closure", "generic_row_level_plus_m0_spans"),
            ("row_level_plus_m0_vs_row_level", "generic_row_level_plus_m0_spans", "generic_row_level_store"),
            ("full_smash_vs_closure_no_m0", "generic_smash_d_closure", "generic_smash_closure_no_m0_spans"),
            ("full_smash_vs_row_level", "generic_smash_d_closure", "generic_row_level_store"),
        ]
        for label, arm_a, arm_b in pairs_to_compare:
            if arm_a in arm_vectors_filtered and arm_b in arm_vectors_filtered:
                comparisons[label] = _paired_bundle(
                    arm_vectors_filtered[arm_a],
                    arm_vectors_raw[arm_a],
                    arm_vectors_filtered[arm_b],
                    arm_vectors_raw[arm_b],
                    after_jobs,
                    clusters_all,
                )

        shapley: dict[str, dict] = {}
        if all(a in arm_vectors_filtered for a in ARMS_PRES_CTRL):
            shapley["overall_filtered"] = compute_2x2_shapley(
                arm_vectors_filtered["generic_row_level_store"],
                arm_vectors_filtered["generic_row_level_plus_m0_spans"],
                arm_vectors_filtered["generic_smash_closure_no_m0_spans"],
                arm_vectors_filtered["generic_smash_d_closure"],
            )
            shapley["overall_raw"] = compute_2x2_shapley(
                arm_vectors_raw["generic_row_level_store"],
                arm_vectors_raw["generic_row_level_plus_m0_spans"],
                arm_vectors_raw["generic_smash_closure_no_m0_spans"],
                arm_vectors_raw["generic_smash_d_closure"],
            )
            shapley_by_cat: dict[str, dict] = {}
            for tt in TASK_TYPES:
                idxs = [i for i, j in enumerate(after_jobs) if j["q"]["task_type"] == tt]
                if idxs:
                    shapley_by_cat[tt] = compute_2x2_shapley(
                        [arm_vectors_filtered["generic_row_level_store"][i] for i in idxs],
                        [arm_vectors_filtered["generic_row_level_plus_m0_spans"][i] for i in idxs],
                        [arm_vectors_filtered["generic_smash_closure_no_m0_spans"][i] for i in idxs],
                        [arm_vectors_filtered["generic_smash_d_closure"][i] for i in idxs],
                    )
            shapley["by_category_filtered"] = shapley_by_cat

        results_by_model[model] = {
            "arms": arm_tables,
            "paired_comparisons": comparisons,
            "shapley_2x2_decomposition": shapley,
        }

    by_phase = ledger.breakdown_by_phase()
    write_usd = round(sum(v for k, v in by_phase.items() if "write" in k), 6)
    read_usd = round(sum(v for k, v in by_phase.items() if "read" in k), 6)
    judge_usd = round(sum(v for k, v in by_phase.items() if "judge" in k), 6)

    report = {
        "benchmark": "NeurIPS 2026 MEME v1.1 — 2x2 Presentation-Control Deconfounding Ablation (meme_nofiller.json)",
        "factorial_design": {
            "generic_row_level_store": {"cl_t_closure": False, "m0_verbatim_spans": False},
            "generic_row_level_plus_m0_spans": {"cl_t_closure": False, "m0_verbatim_spans": True},
            "generic_smash_closure_no_m0_spans": {"cl_t_closure": True, "m0_verbatim_spans": False},
            "generic_smash_d_closure": {"cl_t_closure": True, "m0_verbatim_spans": True},
        },
        "n_episodes": len(episodes),
        "n_after_questions": len(after_jobs),
        "n_before_questions_evaluated": len(before_jobs),
        "reader_context_budget_bytes": MEME_CTX_BUDGET,
        "trivial_pass_filter_enabled": include_trivial_pass,
        "zero_leakage_verified": True,
        "go_main_sha256_ok": E.go_main_ok(),
        "ablation_controls_verified": audit_checks,
        "extraction_diagnostics": {
            "total_records": sum(op_counts.values()),
            "records_by_op": dict(sorted(op_counts.items())),
            "explicit_dependency_links": dep_links_count,
            "mean_unique_slots_per_episode": round(
                sum(unique_slots_per_ep) / max(1, len(unique_slots_per_ep)), 2
            ),
            "reused_cached_write_extract_usd": 0.0,
        },
        "models": results_by_model,
        "skipped_models": skipped_models,
        "ledger_path": str(PRES_CTRL_LEDGER_PATH.relative_to(E.ROOT)),
        "cache_dir": str(PRES_CTRL_CACHE_DIR.relative_to(E.ROOT)),
        "budget_cap_usd": SPEND_CAP,
        "spend_usd_grouped": {
            "write_usd": write_usd,
            "read_usd": read_usd,
            "judge_usd": judge_usd,
            "total_settled_usd": round(ledger.settled(), 6),
        },
        "spend_usd_by_phase": by_phase,
        "spend_usd_by_model": ledger.breakdown_by_model(),
        "total_ledger_settled_usd": round(ledger.settled(), 6),
    }

    return {"report": report, "per_item_records": per_item_records}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run 2x2 presentation-control ablation on MEME v1.1.")
    ap.add_argument("--limit-episodes", type=int, default=100, help="Number of episodes to evaluate (default: 100)")
    ap.add_argument("--workers", type=int, default=12, help="Thread concurrency for Magpie gateway calls")
    ap.add_argument("--cap", type=float, default=SPEND_CAP, help=f"Hard USD spend cap (<= ${SPEND_CAP:.2f})")
    ap.add_argument("--out", type=Path, default=PRES_CTRL_REPORT_PATH)
    ap.add_argument("--self-check-only", action="store_true", help="Run $0 offline check and exit")
    args = ap.parse_args()

    E.CACHE_DIR = PRES_CTRL_CACHE_DIR
    M.E.CACHE_DIR = PRES_CTRL_CACHE_DIR
    if args.self_check_only:
        E.CACHE_DIR = G.GENERIC_CACHE_DIR
        checks = G.verify_generic_prompt_constraints()
        E.CACHE_DIR = PRES_CTRL_CACHE_DIR
        print(json.dumps({"self_check_ok": True, "spend_cap": SPEND_CAP, **checks}, indent=2))
        return

    hard_cap = min(float(args.cap), SPEND_CAP)
    episodes = json.loads(M.MEME_DATA_PATH.read_text(encoding="utf-8"))[: args.limit_episodes]
    ledger = E.Ledger(path=PRES_CTRL_LEDGER_PATH, cap=hard_cap, dry=False)
    out = evaluate_presentation_control(
        episodes,
        ledger,
        models=(E.MODEL_DEEPSEEK, E.MODEL_GLM),
        arms=ARMS_PRES_CTRL,
        workers=args.workers,
        include_trivial_pass=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out["report"], indent=2, ensure_ascii=False), encoding="utf-8")

    PRES_CTRL_GRADES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRES_CTRL_GRADES_PATH.write_text(
        json.dumps({"items": out["per_item_records"]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Saved MEME presentation-control report to {args.out} | "
        f"settled = ${ledger.settled():.4f} / ${hard_cap:.2f}"
    )


if __name__ == "__main__":
    main()
