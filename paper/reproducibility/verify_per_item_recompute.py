#!/usr/bin/env python3
"""Zero-API per-item offline recomputation & sanitization verifier across all SMASH suites.

Discovers every experiments/*/reports/per_item_grades.json (requiring >= 15 suites,
and automatically validating any additional suites if present) plus
experiments/beam-unified/reports/beam_unified_summary.json, enforces strict
sanitization hygiene, and recomputes every headline summary metric, category
breakdown, unsafe-write count, TGC/SGC, and exact two-sided McNemar p-value
directly from the per-item arrays against the suite's committed summary JSONs.

Run cleanly in isolated mode:
  python3 -I paper/reproducibility/verify_per_item_recompute.py
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]

CAT_ABBR = {
    "abstention": "ABS",
    "contradiction_resolution": "CR",
    "event_ordering": "EO",
    "information_extraction": "IE",
    "instruction_following": "IF",
    "knowledge_update": "KU",
    "multi_session_reasoning": "MSR",
    "preference_following": "PF",
    "summarization": "SUM",
    "temporal_reasoning": "TR",
}


class Verifier:
    def __init__(self) -> None:
        self.passed = 0
        self.failed: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
            print(f"[PASS] {name}")
        else:
            msg = f"[FAIL] {name}" + (f": {detail}" if detail else "")
            self.failed.append(msg)
            print(msg)

    @staticmethod
    def close(a: float, b: float, tol: float = 1e-3) -> bool:
        return math.isclose(a, b, abs_tol=tol)


def load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar_vecs(vec_a: list[bool | int], vec_b: list[bool | int]) -> tuple[int, int, float]:
    assert len(vec_a) == len(vec_b)
    a_only = sum(1 for a, b in zip(vec_a, vec_b) if bool(a) and not bool(b))
    b_only = sum(1 for a, b in zip(vec_a, vec_b) if bool(b) and not bool(a))
    return a_only, b_only, exact_mcnemar_p(a_only, b_only)


def check_sanitization(text: str) -> list[str]:
    """Return list of sanitization violations found in raw JSON text."""
    hits: list[str] = []
    patterns = (
        ("local_user_path", r"/Users/"),
        ("bearer_token", r"Bearer\s+"),
        ("sk_api_key", r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{8,}"),
        ("internal_host", r"https?://|127\.0\.0\.1|\blocalhost\b"),
    )
    for label, pat in patterns:
        if re.search(pat, text):
            hits.append(label)
    return hits


def validate_generic_per_item_schema(v: Verifier, suite: str, doc: dict) -> None:
    """Validate smash.per_item_grades.v1 structure and basic split item counts."""
    ok_schema = (
        isinstance(doc, dict)
        and doc.get("schema_version") == "smash.per_item_grades.v1"
        and doc.get("suite") == suite
        and isinstance(doc.get("splits"), dict)
        and len(doc["splits"]) >= 1
    )
    all_splits_ok = ok_schema
    if ok_schema:
        for sp_name, sp in doc["splits"].items():
            if not (
                isinstance(sp, dict)
                and isinstance(sp.get("items"), list)
                and sp.get("n_items") == len(sp["items"])
                and len(sp["items"]) > 0
                and isinstance(sp.get("arms"), dict)
            ):
                all_splits_ok = False
                break
            for it in sp["items"]:
                if not (isinstance(it, dict) and "id" in it and "category" in it and isinstance(it.get("grades"), dict)):
                    all_splits_ok = False
                    break
    v.check(f"{suite}:schema_and_split_counts", all_splits_ok)


def verify_beam_unified(v: Verifier, doc: dict, summary: dict) -> None:
    splits = doc["splits"]
    for sp_name, sum_path in [
        ("100k_heldout_200", summary["scales"]["100k_heldout_200"]),
        ("500k_heldout_80", summary["scales"]["500k_heldout_80"]),
        ("1m_heldout_200", summary["scales"]["1m_heldout_200"]),
        ("500k_13conv_pool_r50_260", summary["scales"]["500k_13conv_pool_r50_260"]),
    ]:
        items = splits[sp_name]["items"]
        n = len(items)
        pull_item = sum(it["grades"]["smash_pull"]["per_item"] for it in items) / n
        pull_off = sum(it["grades"]["smash_pull"]["official"] for it in items) / n
        base_item = sum(it["grades"]["push_baseline"]["per_item"] for it in items) / n
        base_off = sum(it["grades"]["push_baseline"]["official"] for it in items) / n
        sp_ok = (
            v.close(pull_item, sum_path["smash_pull"]["per_item"] / 100.0, 1e-3)
            and v.close(pull_off, sum_path["smash_pull"]["official"] / 100.0, 1e-3)
            and v.close(base_item, sum_path["push_baseline"]["per_item"] / 100.0, 1e-3)
            and v.close(base_off, sum_path["push_baseline"]["official"] / 100.0, 1e-3)
        )
        v.check(f"beam-unified:{sp_name}", sp_ok)

    # 500k R53 single-build check
    r53_items = splits["500k_single_build_r53_260"]["items"]
    r53_sum = summary["scales"]["500k_single_build_r53_260"]["pool13_260"]
    r53_item = sum(it["grades"]["smash_pull_r53"]["per_item"] for it in r53_items) / len(r53_items)
    r53_off = sum(it["grades"]["smash_pull_r53"]["official"] for it in r53_items) / len(r53_items)
    v.check(
        "beam-unified:500k_single_build_r53_260",
        len(r53_items) == 260
        and v.close(r53_item, r53_sum["per_item"] / 100.0, 1e-3)
        and v.close(r53_off, r53_sum["official"] / 100.0, 1e-3),
    )

    # Pooled virgin 480
    p480 = splits["pooled_virgin_480"]["items"]
    p480_sum = summary["pooled_virgin_480"]["arms"]
    p480_ok = len(p480) == 480 and all(
        v.close(sum(it["grades"][arm_g]["per_item"] for it in p480) / 480.0, p480_sum[arm_s]["per_item"] / 100.0, 1e-3)
        and v.close(sum(it["grades"][arm_g]["official"] for it in p480) / 480.0, p480_sum[arm_s]["official"] / 100.0, 1e-3)
        for arm_g, arm_s in [
            ("push_baseline", "hist_deepseek_push"),
            ("m0_fts5_pull", "m0_fts5_pull_glm"),
            ("smash_pull", "smash_pull_glm"),
            ("smash_pull_watchdog", "smash_pull_plus_watchdog_glm"),
        ]
    )
    v.check("beam-unified:pooled_virgin_480", p480_ok)

    # 10M pilot 40
    p10m = splits["10m_pilot_40"]["items"]
    s10m = summary["pilot_10m_40"]["arms"]
    eo_r52b = [it["grades"]["smash_10m_r52b"]["per_item"] for it in p10m if it["category"] == "EO"]
    p10m_ok = (
        len(p10m) == 40
        and v.close(sum(it["grades"]["m0_fts5"]["per_item"] for it in p10m) / 40.0, s10m["m0_fts5"]["per_item"] / 100.0, 1e-3)
        and v.close(sum(it["grades"]["smash_10m_r51"]["per_item"] for it in p10m) / 40.0, s10m["smash_10m_r51"]["per_item"] / 100.0, 1e-3)
        and v.close(sum(it["grades"]["smash_10m_r52b"]["per_item"] for it in p10m) / 40.0, s10m["smash_10m_r52b"]["per_item"] / 100.0, 1e-3)
        and v.close(sum(eo_r52b) / len(eo_r52b), s10m["smash_10m_r52b"]["cats_per_item"]["EO"] / 100.0, 1e-3)
    )
    v.check("beam-unified:10m_pilot_40", p10m_ok)


def verify_beam_det_480(v: Verifier, doc: dict, det_480: dict) -> None:
    """Recompute all $0-write D_det 480-probe metrics, category means, and paired wins/losses/ties."""
    splits = doc["splits"]
    arm_keys = ("m0_fts5_pull_glm", "smash_det_loop_glm", "smash_det_plus_branch_glm", "ref_llm_diary_loop_glm")

    def _check_split(items: list[dict], arms_rep: dict, n_exp: int) -> bool:
        if len(items) != n_exp:
            return False
        for arm in arm_keys:
            pi = 100.0 * sum(float(it["grades"][arm]["per_item"]) for it in items) / n_exp
            of = 100.0 * sum(float(it["grades"][arm]["official"]) for it in items) / n_exp
            if not (v.close(pi, arms_rep[arm]["per_item"], 0.02) and v.close(of, arms_rep[arm]["official"], 0.02)):
                return False
            for cat, cat_val in arms_rep[arm]["cats_per_item"].items():
                sub = [it for it in items if it["category"] == cat]
                if not sub:
                    return False
                cpi = 100.0 * sum(float(it["grades"][arm]["per_item"]) for it in sub) / len(sub)
                cof = 100.0 * sum(float(it["grades"][arm]["official"]) for it in sub) / len(sub)
                if not (v.close(cpi, cat_val, 0.02) and v.close(cof, arms_rep[arm]["cats_official"][cat], 0.02)):
                    return False
        return True

    for sc, n_exp in [("100k", 200), ("500k", 80), ("1m", 200)]:
        sp_ok = (
            f"det_480_{sc}" in splits
            and _check_split(splits[f"det_480_{sc}"]["items"], det_480["virgin_by_scale"][sc]["arms"], n_exp)
        )
        v.check(f"beam-unified:det_480_{sc}", sp_ok)

    p_items = splits.get("det_480_pooled", {}).get("items", [])
    p_rep = det_480["virgin_480_pooled"]
    pc_fts = p_rep["paired_comparisons"]["det_plus_branch_vs_m0_fts5"]
    pc_llm = p_rep["paired_comparisons"]["det_loop_vs_llm_diary_loop"]
    n_p = len(p_items) or 1
    d_pi_fts = 100.0 * sum(
        float(it["grades"]["smash_det_plus_branch_glm"]["per_item"]) - float(it["grades"]["m0_fts5_pull_glm"]["per_item"])
        for it in p_items
    ) / n_p
    d_of_fts = 100.0 * sum(
        float(it["grades"]["smash_det_plus_branch_glm"]["official"]) - float(it["grades"]["m0_fts5_pull_glm"]["official"])
        for it in p_items
    ) / n_p
    d_pi_llm = 100.0 * sum(
        float(it["grades"]["smash_det_loop_glm"]["per_item"]) - float(it["grades"]["ref_llm_diary_loop_glm"]["per_item"])
        for it in p_items
    ) / n_p
    d_of_llm = 100.0 * sum(
        float(it["grades"]["smash_det_loop_glm"]["official"]) - float(it["grades"]["ref_llm_diary_loop_glm"]["official"])
        for it in p_items
    ) / n_p
    cat_deltas_ok = all(
        v.close(
            100.0
            * sum(
                float(it["grades"]["smash_det_plus_branch_glm"]["per_item"]) - float(it["grades"]["m0_fts5_pull_glm"]["per_item"])
                for it in p_items
                if it["category"] == cat
            )
            / len([it for it in p_items if it["category"] == cat]),
            dval,
            0.02,
        )
        for cat, dval in pc_fts["cat_delta_per_item_pp"].items()
    )
    trig = p_rep["branch_trigger_stats"]
    tot_silent = sum(det_480["virgin_by_scale"][sc]["branch_trigger_stats"]["silent"] for sc in ("100k", "500k", "1m"))
    tot_fa = sum(
        det_480["virgin_by_scale"][sc]["branch_trigger_stats"]["branch_induced_false_abstention_count"]
        for sc in ("100k", "500k", "1m")
    )
    pooled_ok = (
        det_480.get("write_time_llm_usd") == 0.0
        and det_480.get("zero_embeddings") is True
        and "per_item_grades" not in det_480
        and _check_split(p_items, p_rep["arms"], 480)
        and v.close(d_pi_fts, pc_fts["delta_per_item_pp"], 0.02)
        and v.close(d_of_fts, pc_fts["delta_official_pp"], 0.02)
        and v.close(d_pi_llm, pc_llm["delta_per_item_pp"], 0.02)
        and v.close(d_of_llm, pc_llm["delta_official_pp"], 0.02)
        and cat_deltas_ok
        and tot_silent == trig["silent"]
        and v.close(100.0 * tot_silent / 480.0, trig["silent_pct"], 0.01)
        and tot_fa == 0
        and trig["branch_induced_false_abstention_count"] == 0
    )
    v.check("beam-unified:det_480_pooled_and_paired", pooled_ok)


def verify_beam_watchdog(v: Verifier, doc: dict, bw: dict) -> None:
    splits = doc["splits"]
    # Dev 260
    dev_items = splits["dev_260"]["items"]
    dg = bw["dev_gate"]["selected_vs_dev_pull"]
    dev_pull_i = sum(it["grades"]["smash_pull_glm"]["per_item"] for it in dev_items) / len(dev_items)
    dev_wd_i = sum(it["grades"]["smash_pull_plus_watchdog_glm"]["per_item"] for it in dev_items) / len(dev_items)
    v.check(
        "beam-watchdog:dev_260",
        len(dev_items) == 260
        and v.close(dev_pull_i, dg["base"]["per_item"] / 100.0, 1e-3)
        and v.close(dev_wd_i, dg["arm"]["per_item"] / 100.0, 1e-3),
    )

    # Virgin 480 pooled + by scale
    v480 = splits["virgin_480_pooled"]["items"]
    v480_sum = bw["virgin_480_pooled"]["arms"]
    silent_cnt = sum(1 for it in v480 if it.get("watchdog_action") == "SILENT")
    v480_ok = (
        len(v480) == 480
        and v.close(silent_cnt / 480.0, bw["virgin_480_pooled"]["watchdog_trigger_stats"]["silent_pct"] / 100.0, 1e-3)
        and all(
            v.close(sum(it["grades"][arm]["per_item"] for it in v480) / 480.0, v480_sum[arm]["per_item"] / 100.0, 1e-3)
            and v.close(sum(it["grades"][arm]["official"] for it in v480) / 480.0, v480_sum[arm]["official"] / 100.0, 1e-3)
            for arm in ("hist_deepseek_push", "m0_fts5_pull_glm", "smash_pull_glm", "smash_pull_plus_watchdog_glm")
        )
    )
    v.check("beam-watchdog:virgin_480_pooled_and_silence", v480_ok)

    for sc in ("100k", "500k", "1m"):
        items = splits[f"virgin_{sc}"]["items"]
        sc_sum = bw["virgin_by_scale"][sc]["arms"]
        sc_ok = all(
            v.close(sum(it["grades"][arm]["per_item"] for it in items) / len(items), sc_sum[arm]["per_item"] / 100.0, 1e-3)
            and v.close(sum(it["grades"][arm]["official"] for it in items) / len(items), sc_sum[arm]["official"] / 100.0, 1e-3)
            for arm in ("hist_deepseek_push", "m0_fts5_pull_glm", "smash_pull_glm", "smash_pull_plus_watchdog_glm")
        )
        v.check(f"beam-watchdog:virgin_{sc}", sc_ok)


def verify_longmemeval_unified(v: Verifier, doc: dict, rep: dict) -> None:
    splits = doc["splits"]
    for sp_name in ("seen254", "unseen246", "full500"):
        items = splits[sp_name]["items"]
        pop = rep["populations"][sp_name]
        ok = all(
            v.close(sum(it["grades"][arm] for it in items) / len(items), pop[arm]["accuracy"], 1e-3)
            for arm in ("flat_m0_fts5_16k", "smash_pull", "smash_pull_watchdog")
        )
        v.check(f"longmemeval-unified:{sp_name}", ok)

    # Abstention & SSA guardrails + paired McNemar on full500
    f500 = splits["full500"]["items"]
    abs_items = [it for it in f500 if it["is_abs"]]
    ssa_items = [it for it in f500 if it["question_type"] == "single-session-assistant" and not it["is_abs"]]
    a_wd_only, a_pull_only, p_wd_vs_pull = mcnemar_vecs(
        [it["grades"]["smash_pull_watchdog"] for it in f500],
        [it["grades"]["smash_pull"] for it in f500],
    )
    a_wd_flat, a_flat_wd, p_wd_vs_flat = mcnemar_vecs(
        [it["grades"]["smash_pull_watchdog"] for it in f500],
        [it["grades"]["flat_m0_fts5_16k"] for it in f500],
    )
    pm_wd_pull = rep["paired_mcnemar"]["full500"]["smash_pull_watchdog_vs_smash_pull"]
    v.check(
        "longmemeval-unified:guardrails_and_mcnemar",
        sum(it["grades"]["smash_pull_watchdog"] for it in abs_items) == 29
        and len(abs_items) == 30
        and sum(it["grades"]["smash_pull_watchdog"] for it in ssa_items) == 55
        and len(ssa_items) == 56
        and a_wd_only == pm_wd_pull["first_only"]
        and a_pull_only == pm_wd_pull["second_only"]
        and v.close(p_wd_vs_pull, pm_wd_pull["exact_p"], 1e-4)
        and p_wd_vs_flat < 1e-20,
    )

    ho100 = splits["ho100_glm"]["items"]
    glm_rep = rep["glm_cross_family"]["ho100"]
    v.check(
        "longmemeval-unified:ho100_glm",
        len(ho100) == 100
        and v.close(sum(it["grades"]["flat_m0_fts5_16k_glm"] for it in ho100) / 100.0, glm_rep["flat_m0_fts5_16k_glm"]["accuracy"], 1e-3)
        and v.close(sum(it["grades"]["smash_pull_watchdog_glm"] for it in ho100) / 100.0, glm_rep["smash_pull_watchdog_glm"]["accuracy"], 1e-3),
    )


def verify_longmemeval_m(v: Verifier, doc: dict, rep: dict) -> None:
    splits = doc["splits"]
    dev15 = splits["stage1_dev15"]["items"]
    d15_rep = rep["stage1_dev15"]
    v.check(
        "longmemeval-m:stage1_dev15",
        len(dev15) == 15
        and all(
            v.close(sum(it["grades"][arm] for it in dev15) / 15.0, d15_rep[arm]["accuracy"], 1e-3)
            for arm in ("flat_m0_fts5_16k", "smash_pull", "smash_pull_watchdog")
        ),
    )

    ho120 = splits["holdout_120"]["items"]
    ds_rep = rep["stage2_holdout120_deepseek"]["overall_120"]
    glm_rep = rep["stage2_glm53_flash"]
    _, _, p_ds = mcnemar_vecs(
        [it["grades"]["smash_pull_watchdog_ds"] for it in ho120],
        [it["grades"]["flat_m0_fts5_16k_ds"] for it in ho120],
    )
    v.check(
        "longmemeval-m:holdout_120_ds_glm_and_mcnemar",
        len(ho120) == 120
        and v.close(sum(it["grades"]["flat_m0_fts5_16k_ds"] for it in ho120) / 120.0, ds_rep["flat_m0_fts5_16k"]["accuracy"], 1e-3)
        and v.close(sum(it["grades"]["smash_pull_ds"] for it in ho120) / 120.0, ds_rep["smash_pull"]["accuracy"], 1e-3)
        and v.close(sum(it["grades"]["smash_pull_watchdog_ds"] for it in ho120) / 120.0, ds_rep["smash_pull_watchdog"]["accuracy"], 1e-3)
        and v.close(sum(it["grades"]["flat_m0_fts5_16k_glm"] for it in ho120) / 120.0, glm_rep["flat_m0_fts5_16k"]["accuracy"], 1e-3)
        and v.close(sum(it["grades"]["smash_pull_watchdog_glm"] for it in ho120) / 120.0, glm_rep["smash_pull_watchdog"]["accuracy"], 1e-3)
        and p_ds < 1e-6,
    )

    ho100 = splits["holdout_100_paired_retention"]["items"]
    ret_rep = rep["lme_s_vs_lme_m_retention"]
    v.check(
        "longmemeval-m:holdout_100_paired_retention",
        len(ho100) == 100
        and v.close(sum(it["grades"]["flat_m0_fts5_16k_ds"] for it in ho100) / 100.0, ret_rep["flat_m0_fts5_16k_ds_vs_lme_s_e2_ds_100"]["lme_m_acc"], 1e-3)
        and v.close(sum(it["grades"]["smash_pull_watchdog_ds"] for it in ho100) / 100.0, ret_rep["smash_pull_watchdog_ds_vs_lme_s_e2_ds_100"]["lme_m_acc"], 1e-3),
    )


def verify_longmemeval_m_matched_4r16k(
    v: Verifier,
    doc: dict,
    m4_rep: dict,
    iter_rep: dict,
    pareto_rep: dict,
) -> None:
    """Recompute all primary 6r/24k and cap-matched 4r/16k step/call/token/accuracy metrics item-by-item."""
    rows = m4_rep.get("per_item_holdout_120", [])
    ho120_by_id = {it["id"]: it["grades"] for it in doc["splits"]["holdout_120"]["items"]}
    iter_by_id = {it["id"]: it for it in iter_rep["per_item_holdout_120"]}

    n = len(rows)
    ids_match = (
        n == 120
        and set(r["id"] for r in rows) == set(ho120_by_id.keys()) == set(iter_by_id.keys())
        and all(
            r["p6_ds_loop_score"] == ho120_by_id[r["id"]]["smash_pull_ds"]
            and r["p6_ds_watchdog_score"] == ho120_by_id[r["id"]]["smash_pull_watchdog_ds"]
            and r["p6_glm_watchdog_score"] == ho120_by_id[r["id"]]["smash_pull_watchdog_glm"]
            and r["iter_dense_4r16k_ds_score"] == iter_by_id[r["id"]]["ds"]["score"]
            and r["iter_dense_4r16k_glm_score"] == iter_by_id[r["id"]]["glm"]["score"]
            and r["m4_ds_tool_calls"] <= 4
            and r["m4_glm_tool_calls"] <= 4
            and r["m4_ds_max_obs_bytes"] <= 16_000
            and r["m4_glm_max_obs_bytes"] <= 16_000
            and r["m4_ds_obs_gt_16000_calls"] == 0
            and r["m4_glm_obs_gt_16000_calls"] == 0
            for r in rows
        )
    )

    ds_t4 = m4_rep["deepseek_flash"]["telemetry_4r16k"]
    glm_t4 = m4_rep["glm53_flash"]["telemetry_4r16k"]
    ds_t6 = m4_rep["primary_6r24k_telemetry"]["deepseek_flash"]
    glm_t6 = m4_rep["primary_6r24k_telemetry"]["glm53_flash"]
    par_ds = pareto_rep["longmemeval_m_holdout120"]["deepseek_flash"]
    par_glm = pareto_rep["longmemeval_m_holdout120"]["glm53_flash"]

    _, _, p_ds_wd = mcnemar_vecs(
        [r["m4_ds_watchdog_score"] for r in rows],
        [r["iter_dense_4r16k_ds_score"] for r in rows],
    )
    _, _, p_glm_wd = mcnemar_vecs(
        [r["m4_glm_watchdog_score"] for r in rows],
        [r["iter_dense_4r16k_glm_score"] for r in rows],
    )

    v.check(
        "longmemeval-m:matched_4r16k_and_primary_6r24k_telemetry",
        ids_match
        and m4_rep["recipe"]["max_tool_rounds"] == 4
        and m4_rep["recipe"]["max_obs_bytes"] == 16_000
        and v.close(sum(r["m4_ds_loop_score"] for r in rows) / 120.0, m4_rep["deepseek_flash"]["smash_pull_4r16k"]["accuracy"], 1e-4)
        and v.close(sum(r["m4_ds_watchdog_score"] for r in rows) / 120.0, m4_rep["deepseek_flash"]["smash_pull_watchdog_4r16k"]["accuracy"], 1e-4)
        and v.close(sum(r["m4_glm_loop_score"] for r in rows) / 120.0, m4_rep["glm53_flash"]["smash_pull_4r16k"]["accuracy"], 1e-4)
        and v.close(sum(r["m4_glm_watchdog_score"] for r in rows) / 120.0, m4_rep["glm53_flash"]["smash_pull_watchdog_4r16k"]["accuracy"], 1e-4)
        and v.close(sum(r["m4_ds_loop_steps"] for r in rows) / 120.0, ds_t4["loop_steps_mean"], 1e-2)
        and v.close(sum(r["m4_ds_total_steps_with_watchdog"] for r in rows) / 120.0, ds_t4["plus_branch_steps_mean"], 1e-2)
        and v.close(sum(r["m4_ds_tool_calls"] for r in rows) / 120.0, ds_t4["tool_calls_mean"], 1e-2)
        and v.close(sum(r["m4_ds_loop_prompt_tokens"] for r in rows) / 120.0, ds_t4["loop_prompt_tokens_mean"], 0.2)
        and v.close(sum(r["m4_glm_loop_steps"] for r in rows) / 120.0, glm_t4["loop_steps_mean"], 1e-2)
        and v.close(sum(r["m4_glm_total_steps_with_watchdog"] for r in rows) / 120.0, glm_t4["plus_branch_steps_mean"], 1e-2)
        and v.close(sum(r["m4_glm_tool_calls"] for r in rows) / 120.0, glm_t4["tool_calls_mean"], 1e-2)
        and v.close(sum(r["m4_glm_loop_prompt_tokens"] for r in rows) / 120.0, glm_t4["loop_prompt_tokens_mean"], 0.2)
        and v.close(p_ds_wd, m4_rep["deepseek_flash"]["paired_tests_120"]["smash_4r16k_watchdog_vs_iter_dense_m0"]["mcnemar"]["exact_p"], 1e-6)
        and v.close(p_glm_wd, m4_rep["glm53_flash"]["paired_tests_120"]["smash_4r16k_watchdog_vs_iter_dense_m0"]["mcnemar"]["exact_p"], 1e-6)
        # Primary 6r/24k telemetry recomputed from per-item array AND cross-verified against pareto_cost_latency_report.json
        and v.close(sum(r["p6_ds_loop_steps"] for r in rows) / 120.0, ds_t6["loop_steps_mean"], 1e-2)
        and v.close(ds_t6["loop_steps_mean"], par_ds["smash_d_det_loop"]["steps"], 1e-2)
        and v.close(sum(r["p6_ds_total_steps_with_watchdog"] for r in rows) / 120.0, par_ds["smash_d_det_plus_branch"]["steps"], 1e-2)
        and v.close(sum(r["p6_ds_tool_calls"] for r in rows) / 120.0, ds_t6["tool_calls_mean"], 1e-2)
        and v.close(sum(r["p6_glm_loop_steps"] for r in rows) / 120.0, glm_t6["loop_steps_mean"], 1e-2)
        and v.close(glm_t6["loop_steps_mean"], par_glm["smash_d_det_loop"]["steps"], 1e-2)
        and v.close(sum(r["p6_glm_total_steps_with_watchdog"] for r in rows) / 120.0, par_glm["smash_d_det_plus_branch"]["steps"], 1e-2)
        and v.close(sum(r["p6_glm_tool_calls"] for r in rows) / 120.0, glm_t6["tool_calls_mean"], 1e-2),
    )


def verify_locomo_plus_unified(v: Verifier, doc: dict, rep: dict) -> None:
    splits = doc["splits"]
    for sp_name in ("dev40", "test281", "heldout80", "all401"):
        items = splits[sp_name]["items"]
        ds_rep = rep["deepseek_flash"][sp_name]
        ok = all(
            v.close(sum(it["grades"][arm] for it in items) / len(items), ds_rep[arm]["accuracy"], 1e-3)
            for arm in ("flat_m0_fts5_8k", "smash_pull", "smash_pull_watchdog")
        )
        v.check(f"locomo-plus-unified:ds_{sp_name}", ok)

    for sp_name in ("dev40", "heldout80"):
        items = splits[sp_name]["items"]
        glm_rep = rep["glm_5_3_flash"][sp_name]
        ok = (
            v.close(sum(it["grades"]["flat_m0_fts5_8k_glm"] for it in items) / len(items), glm_rep["flat_m0_fts5_8k"]["accuracy"], 1e-3)
            and v.close(sum(it["grades"]["smash_pull_watchdog_glm"] for it in items) / len(items), glm_rep["smash_pull_watchdog"]["accuracy"], 1e-3)
        )
        v.check(f"locomo-plus-unified:glm_{sp_name}", ok)


def verify_locomo_unified(v: Verifier, doc: dict, rep: dict) -> None:
    splits = doc["splits"]
    for sp_name in ("dev5", "holdout5", "all10"):
        items = splits[sp_name]["items"]
        ok = True
        for arm in ("flat_m0_fts5_8k", "smash_pull", "smash_pull_watchdog"):
            c14 = [it["grades"][arm] for it in items if it["category"] != "cat5" and it["grades"][arm] is not None]
            c5 = [it["grades"][arm] for it in items if it["category"] == "cat5" and it["grades"][arm] is not None]
            arm_rep = rep["arms"][arm][sp_name]
            if not (
                len(c14) == arm_rep["cat1_4"]["n"]
                and len(c5) == arm_rep["cat5_abstention"]["n"]
                and v.close(sum(c14) / len(c14), arm_rep["cat1_4"]["accuracy"], 1e-3)
                and v.close(sum(c5) / len(c5), arm_rep["cat5_abstention"]["accuracy"], 1e-3)
            ):
                ok = False
        v.check(f"locomo-unified:{sp_name}", ok)

    all10 = splits["all10"]["items"]
    c14_items = [it for it in all10 if it["category"] != "cat5"]
    c5_items = [it for it in all10 if it["category"] == "cat5"]
    silence_c14 = sum(1 for it in c14_items if not it["watchdog_fired"]) / len(c14_items)
    _, _, p_cat5 = mcnemar_vecs(
        [it["grades"]["smash_pull_watchdog"] for it in c5_items],
        [it["grades"]["smash_pull"] for it in c5_items],
    )
    v.check(
        "locomo-unified:watchdog_silence_and_cat5_mcnemar",
        len(all10) == 1986
        and v.close(silence_c14, rep["watchdog_stats"]["silence_rate_cat1_4"], 1e-3)
        and v.close(p_cat5, 0.00098, 2e-4),
    )


def verify_appworld_stage1(v: Verifier, doc: dict, s1_rep: dict, s1b_rep: dict, stress_rep: dict) -> None:
    splits = doc["splits"]
    # dev57
    dev_items = splits["dev57"]["items"]
    by_arm = {row["arm"]: row for row in s1b_rep["dev57_table"]}
    dev_ok = len(dev_items) == 57
    for arm, rep_row in by_arm.items():
        tgc = sum(it["grades"][arm] for it in dev_items) / len(dev_items)
        sc = defaultdict(list)
        for it in dev_items:
            sc[it["scenario_id"]].append(bool(it["grades"][arm]))
        sgc = sum(1 for vals in sc.values() if all(vals)) / len(sc)
        if not (v.close(tgc, rep_row["TGC"] / 100.0, 1e-3) and v.close(sgc, rep_row["SGC"] / 100.0, 1e-3)):
            dev_ok = False
    v.check("appworld-stage1:dev57", dev_ok)

    # train_nomem_90
    tr_items = splits["train_nomem_90"]["items"]
    tr_sc = defaultdict(list)
    for it in tr_items:
        tr_sc[it["scenario_id"]].append(bool(it["grades"]["nomem"]))
    tr_tgc = sum(it["grades"]["nomem"] for it in tr_items) / len(tr_items)
    tr_sgc = sum(1 for vals in tr_sc.values() if all(vals)) / len(tr_sc)
    v.check(
        "appworld-stage1:train_nomem_90",
        len(tr_items) == 90
        and v.close(tr_tgc, s1_rep["train_nomem"]["TGC"] / 100.0, 1e-3)
        and v.close(tr_sgc, s1_rep["train_nomem"]["SGC"] / 100.0, 1e-3),
    )

    # drift_stress_1740
    st_items = splits["drift_stress_1740"]["items"]
    v2_wh = sum(it["grades"]["v2_withheld"] for it in st_items)
    v1_wh = sum(it["grades"]["v1_withheld"] for it in st_items)
    ctrl_v2 = [it["grades"]["control_dropped_v2"] for it in st_items if it["grades"]["control_dropped_v2"] is not None]
    v.check(
        "appworld-stage1:drift_stress_1740",
        len(st_items) == stress_rep["v2"]["n_drifted_cases"]
        and v2_wh == stress_rep["v2"]["n_withheld"]
        and v1_wh == stress_rep["v1_verify_same_cases"]["n_withheld"]
        and len(ctrl_v2) == stress_rep["v2"]["n_control_checks"]
        and sum(ctrl_v2) == stress_rep["v2"]["n_control_dropped"],
    )


def verify_appworld_stage2(v: Verifier, doc: dict, s2_rep: dict, glm_rep: dict | None = None) -> None:
    splits = doc["splits"]
    for sp_key, rep_key in [("test_challenge", "tc"), ("test_normal", "tn")]:
        items = splits[sp_key]["items"]
        rep_sp = s2_rep["splits"][rep_key]
        ok = True
        for arm, arm_rep in rep_sp.items():
            if not isinstance(arm_rep, dict) or "TGC" not in arm_rep:
                continue
            tgc = sum(it["grades"][arm] for it in items) / len(items)
            sc = defaultdict(list)
            for it in items:
                sc[it["scenario_id"]].append(bool(it["grades"][arm]))
            sgc = sum(1 for vals in sc.values() if all(vals)) / len(sc)
            if not (v.close(tgc, arm_rep["TGC"] / 100.0, 1e-3) and v.close(sgc, arm_rep["SGC"] / 100.0, 1e-3)):
                ok = False
        v.check(f"appworld-stage2:{sp_key}", ok)

    c585 = splits["combined_585"]["items"]
    c585_ok = len(c585) == 585 and all(
        v.close(sum(it["grades"][arm] for it in c585) / 585.0, s2_rep["combined_585"][arm]["TGC"] / 100.0, 1e-3)
        for arm in ("nomem", "nomem_rep2", "bm25_online", "wikitrace_online", "pledgemem_online")
    )
    tc_items = splits["test_challenge"]["items"]
    w, l, p_prim = mcnemar_vecs(
        [it["grades"]["pledgemem_online"] for it in tc_items],
        [it["grades"]["nomem"] for it in tc_items],
    )
    v.check(
        "appworld-stage2:combined_585_and_primary_mcnemar",
        c585_ok and w == s2_rep["primary"]["wins"] and l == s2_rep["primary"]["losses"] and v.close(p_prim, s2_rep["primary"]["p"], 1e-5),
    )

    if glm_rep is not None and "test_challenge_glm_139" in splits:
        g_items = splits["test_challenge_glm_139"]["items"]
        sc_map = defaultdict(list)
        for it in g_items:
            sc_map[it["scenario_id"]].append(it)
        complete_sc = [sc for sc, grp in sc_map.items() if len(grp) == 3]
        glm_nm = glm_rep["glm_5_3_flash"]["arms"]["nomem"]
        glm_pm = glm_rep["glm_5_3_flash"]["arms"]["pledgemem_online"]
        glm_pr = glm_rep["glm_5_3_flash"]["paired_smash_exec_vs_nomem"]
        ds_pr = glm_rep["deepseek_v4_1_flash_same_slice"]["paired_smash_exec_vs_nomem"]
        gw, gl, gp = mcnemar_vecs(
            [it["grades"]["glm_pledgemem_online"] for it in g_items],
            [it["grades"]["glm_nomem"] for it in g_items],
        )
        dw, dl, dp = mcnemar_vecs(
            [it["grades"]["ds_pledgemem_online"] for it in g_items],
            [it["grades"]["ds_nomem"] for it in g_items],
        )
        sw, sl_c, sp_p = mcnemar_vecs(
            [all(bool(x["grades"]["glm_pledgemem_online"]) for x in sc_map[sc]) for sc in complete_sc],
            [all(bool(x["grades"]["glm_nomem"]) for x in sc_map[sc]) for sc in complete_sc],
        )
        glm_ok = (
            len(g_items) == 139
            and len(complete_sc) == 46
            and sum(it["grades"]["glm_nomem"] for it in g_items) == glm_nm["tgc_correct"]
            and sum(it["grades"]["glm_pledgemem_online"] for it in g_items) == glm_pm["tgc_correct"]
            and sum(1 for sc in complete_sc if all(bool(x["grades"]["glm_nomem"]) for x in sc_map[sc])) == glm_nm["sgc_correct"]
            and sum(1 for sc in complete_sc if all(bool(x["grades"]["glm_pledgemem_online"]) for x in sc_map[sc])) == glm_pm["sgc_correct"]
            and gw == glm_pr["wins"]
            and gl == glm_pr["losses"]
            and v.close(gp, glm_pr["mcnemar_p_two_sided"], 1e-5)
            and sw == glm_pr["scenarios_complete"]["wins"]
            and sl_c == glm_pr["scenarios_complete"]["losses"]
            and v.close(sp_p, glm_pr["scenarios_complete"]["mcnemar_p_two_sided"], 1e-5)
            and dw == ds_pr["wins"]
            and dl == ds_pr["losses"]
            and v.close(dp, ds_pr["mcnemar_p_two_sided"], 1e-5)
        )
        v.check("appworld-stage2:glm_tc139_cross_family", glm_ok)


def verify_appworld_contrastive_tc417(v: Verifier, doc: dict, s2_doc: dict | None, summary: dict) -> None:
    sp = doc["splits"]["test_challenge"]
    items = sp["items"]
    arm_meta = sp["arms"]["smash_contrastive_tc417"]
    tgc_pass = sum(int(bool(it["grades"]["smash_contrastive_tc417"])) for it in items)
    by_sc: dict[str, list[bool]] = defaultdict(list)
    for it in items:
        by_sc[it["scenario_id"]].append(bool(it["grades"]["smash_contrastive_tc417"]))
    sgc_pass = sum(1 for vals in by_sc.values() if vals and all(vals))
    tel = summary["telemetry"]
    v.check(
        "appworld-contrastive-tc417:tgc_sgc_and_telemetry",
        len(items) == 417
        and summary["n_tasks"] == 417
        and tgc_pass == summary["tgc_pass"] == arm_meta["tgc_correct"] == 368
        and len(by_sc) == summary["n_scenarios"] == arm_meta["n_scenarios"] == 139
        and sgc_pass == summary["sgc_pass"] == arm_meta["sgc_correct"] == 110
        and v.close(100.0 * tgc_pass / 417.0, summary["tgc_pct"], 1e-2)
        and v.close(100.0 * sgc_pass / 139.0, summary["sgc_pct"], 1e-2)
        and tel["quote_verified_pct"] == 100.0
        and tel["cross_episode_secret_leaks_in_notes"] == 0
        and tel["mask_placeholder_reuse"] == 0
        and tel["card_bytes_max"] <= 400
        and sum(r["n"] for r in summary["round_progression"]) == 417
        and sum(r["tgc_pass"] for r in summary["round_progression"]) == tgc_pass,
    )

    paired_ok = s2_doc is not None
    if s2_doc is not None:
        ours_by_id = {it["id"]: bool(it["grades"]["smash_contrastive_tc417"]) for it in items}
        s2_items = s2_doc["splits"]["test_challenge"]["items"]
        ordered_ids = sorted(ours_by_id)
        if ordered_ids != sorted(it["id"] for it in s2_items):
            paired_ok = False
        else:
            s2_by_arm: dict[str, dict[str, bool]] = defaultdict(dict)
            for it in s2_items:
                for arm_name, val in it["grades"].items():
                    s2_by_arm[arm_name][it["id"]] = bool(val)
            for arm_name, rep in summary["paired_vs_stage2"].items():
                w, l, p_val = mcnemar_vecs(
                    [ours_by_id[tid] for tid in ordered_ids],
                    [s2_by_arm[arm_name][tid] for tid in ordered_ids],
                )
                if not (w == rep["wins"] and l == rep["losses"] and v.close(p_val, rep["mcnemar_p"], 1e-5)):
                    paired_ok = False
    v.check("appworld-contrastive-tc417:paired_vs_stage2_mcnemar", paired_ok)


def verify_compacted_hypergraph(
    v: Verifier,
    doc: dict,
    chg_rep: dict,
    awc_rep: dict,
    repo_swe_rep: dict | None = None,
) -> None:
    splits = doc["splits"]
    for sp_name, rep_sec in [
        ("compacted_swe_heldout_100", chg_rep["heldout_50_pooled_both_models_100"]),
        ("compacted_swe_dev_20", chg_rep["dev_10_pooled_both_models_20"]),
    ]:
        items = splits[sp_name]["items"]
        ok = True
        for arm, arm_rep in rep_sec["arms"].items():
            ff1 = sum(it["grades"][arm]["file_f1_pct"] for it in items) / len(items)
            cf1 = sum(it["grades"][arm]["combined_loc_f1_pct"] for it in items) / len(items)
            scp = sum(it["grades"][arm]["strict_clean_pass"] for it in items)
            if not (
                v.close(ff1 / 100.0, arm_rep["file_f1_pct"] / 100.0, 1e-3)
                and v.close(cf1 / 100.0, arm_rep["combined_loc_f1_pct"] / 100.0, 1e-3)
                and scp == arm_rep["strict_clean_pass_count"]
            ):
                ok = False
        v.check(f"compacted-hypergraph:{sp_name}", ok)

    ho = splits["compacted_swe_heldout_100"]["items"]
    _, _, p_swe = mcnemar_vecs(
        [it["grades"]["arm3_smash_hypergraph_contrastive"]["strict_clean_pass"] for it in ho],
        [it["grades"]["arm0_summary"]["strict_clean_pass"] for it in ho],
    )
    v.check(
        "compacted-hypergraph:swe_heldout_mcnemar",
        v.close(p_swe, chg_rep["heldout_50_pooled_both_models_100"]["paired_comparisons"]["arm3_vs_arm0_summary"]["strict_clean_pass_mcnemar_p"], 1e-4),
    )

    aw24 = splits["appworld_24"]["items"]
    fe12 = splits["appworld_fail_enriched_12"]["items"]
    _, _, p_fe12 = mcnemar_vecs(
        [it["grades"]["contrastive_watchdog"]["tgc"] for it in fe12],
        [it["grades"]["det21_smash_exec"]["tgc"] for it in fe12],
    )
    v.check(
        "compacted-hypergraph:appworld_24_and_fe12",
        len(aw24) == 24
        and sum(it["grades"]["contrastive_watchdog"]["tgc"] for it in aw24) == awc_rep["slices"]["overall_24"]["contrastive_pass"]
        and sum(it["grades"]["det21_smash_exec"]["tgc"] for it in aw24) == awc_rep["slices"]["overall_24"]["det21_pass"]
        and sum(it["grades"]["r56_raw_pull"]["tgc"] for it in aw24) == awc_rep["slices"]["overall_24"]["r56_raw_pull_pass"]
        and sum(it["grades"]["contrastive_watchdog"]["over_imitated"] for it in aw24) == awc_rep["over_imitation_summary"]["contrastive_watchdog_count"]
        and sum(it["grades"]["r56_raw_pull"]["over_imitated"] for it in aw24) == awc_rep["over_imitation_summary"]["r56_raw_pull_count"]
        and len(fe12) == 12
        and sum(it["grades"]["contrastive_watchdog"]["tgc"] for it in fe12) == awc_rep["slices"]["fail_enriched_12"]["contrastive_pass"]
        and v.close(p_fe12, awc_rep["slices"]["fail_enriched_12"]["vs_det21"]["mcnemar_p"], 1e-4),
    )

    if repo_swe_rep is not None and "repo_compacted_swe_100" in splits:
        rs_items = splits["repo_compacted_swe_100"]["items"]
        rs_ok = (
            len(rs_items) == repo_swe_rep["dataset"]["n_evals_per_arm"] == 100
            and repo_swe_rep["dataset"]["n_experience_prs_in_bank"] == 300
            and repo_swe_rep["dataset"]["n_heldout_targets"] == 50
        )
        for arm, arm_rep in repo_swe_rep["arms"].items():
            n_rs = len(rs_items)
            ff1 = sum(it["grades"][arm]["file_f1_pct"] for it in rs_items) / n_rs
            sf1 = sum(it["grades"][arm]["symbol_f1_pct"] for it in rs_items) / n_rs
            cf1 = sum(it["grades"][arm]["combined_loc_f1_pct"] for it in rs_items) / n_rs
            scp = sum(it["grades"][arm]["strict_clean_pass"] for it in rs_items)
            if not (
                v.close(ff1, arm_rep["file_f1_pct"], 0.02)
                and v.close(sf1, arm_rep["symbol_f1_pct"], 0.02)
                and v.close(cf1, arm_rep["combined_loc_f1_pct"], 0.02)
                and scp == arm_rep["strict_clean_pass_count"]
                and v.close(100.0 * scp / n_rs, arm_rep["strict_clean_pass_pct"], 0.02)
            ):
                rs_ok = False
        for base_arm in (
            "arm0_diary_summary",
            "arm1_active_fts5_2round",
            "g1_dataflow_cp",
            "g2_seq_turn_cp",
        ):
            w_rs, l_rs, p_rs = mcnemar_vecs(
                [it["grades"]["smash_hypergraph_lift"]["strict_clean_pass"] for it in rs_items],
                [it["grades"][base_arm]["strict_clean_pass"] for it in rs_items],
            )
            pc_rs = repo_swe_rep["paired_comparisons"][f"smash_hypergraph_lift_vs_{base_arm}"]["strict_clean_pass_mcnemar"]
            if not (w_rs == pc_rs["wins"] and l_rs == pc_rs["losses"] and v.close(p_rs, pc_rs["mcnemar_p"], 1e-6)):
                rs_ok = False
        v.check("compacted-hypergraph:repo_compacted_swe_100_and_mcnemar", rs_ok)


def verify_external_invalidation(v: Verifier, doc: dict, meme_rep: dict, stale_rep: dict) -> None:
    splits = doc["splits"]
    meme_items = splits["meme_v11"]["items"]
    meme_ok = len(meme_items) == meme_rep["n_after_questions"]
    for m_tag, model in [("ds", "catsco/deepseek-flash"), ("glm", "zai/glm-5.3-flash")]:
        for arm in ("substitutive_flat_rag", "row_level_store", "smash_d_closure"):
            akey = f"{m_tag}__{arm}"
            arm_rep = meme_rep["models"][model]["arms"][arm]
            f_acc = sum(it["grades"][akey]["filtered"] for it in meme_items) / len(meme_items)
            r_acc = sum(it["grades"][akey]["raw"] for it in meme_items) / len(meme_items)
            if not (v.close(f_acc, arm_rep["overall_filtered_acc"], 1e-3) and v.close(r_acc, arm_rep["overall_raw_acc"], 1e-3)):
                meme_ok = False
        for cat in ("Cas", "Abs"):
            sub = [it for it in meme_items if it["category"] == cat]
            c_acc = sum(it["grades"][f"{m_tag}__smash_d_closure"]["filtered"] for it in sub) / len(sub)
            if not v.close(c_acc, meme_rep["models"][model]["arms"]["smash_d_closure"]["by_category"][cat]["filtered_acc"], 1e-3):
                meme_ok = False
        _, _, p_vs_flat = mcnemar_vecs(
            [it["grades"][f"{m_tag}__smash_d_closure"]["filtered"] for it in meme_items],
            [it["grades"][f"{m_tag}__substitutive_flat_rag"]["filtered"] for it in meme_items],
        )
        if p_vs_flat >= 1e-50:
            meme_ok = False
    v.check("external-invalidation:meme_v11", meme_ok)

    stale_items = splits["stale"]["items"]
    stale_ok = len(stale_items) == stale_rep["n_probes"]
    for m_tag, model in [("ds", "catsco/deepseek-flash"), ("glm", "zai/glm-5.3-flash")]:
        for arm in ("flat_m0_fts5_rag", "smash_d_spine_watchdog"):
            akey = f"{m_tag}__{arm}"
            acc = sum(it["grades"][akey] for it in stale_items) / len(stale_items)
            if not v.close(acc, stale_rep["models"][model]["arms"][arm]["overall_acc"], 1e-3):
                stale_ok = False
        _, _, p_st = mcnemar_vecs(
            [it["grades"][f"{m_tag}__smash_d_spine_watchdog"] for it in stale_items],
            [it["grades"][f"{m_tag}__flat_m0_fts5_rag"] for it in stale_items],
        )
        if p_st >= 1e-20:
            stale_ok = False
    v.check("external-invalidation:stale", stale_ok)


def verify_cleaning_ablation(v: Verifier, doc: dict, loc_rep: dict, s1_rep: dict, s2_rep: dict, rd_rep: dict) -> None:
    splits = doc["splits"]
    # LoCoMo no-regression
    loc_items = splits["locomo_noregression"]["items"]
    paired = [it for it in loc_items if it["grades"]["A0_ds"] is not None and it["grades"]["A1_ds"] is not None]
    a1_only, a0_only, p_loc = mcnemar_vecs([it["grades"]["A1_ds"] for it in paired], [it["grades"]["A0_ds"] for it in paired])
    p_ds = loc_rep["paired_ds"]
    v.check(
        "cleaning-ablation:locomo_noregression",
        len(paired) == p_ds["n_paired"]
        and sum(it["grades"]["A0_ds"] for it in paired) == p_ds["A0_correct"]
        and sum(it["grades"]["A1_ds"] for it in paired) == p_ds["A1_correct"]
        and (a1_only - a0_only) == p_ds["net_A1_minus_A0"]
        and v.close(p_loc, p_ds["mcnemar_exact_p"], 1e-4),
    )

    # BEAM Stage 1
    s1_items = splits["beam_stage1_200"]["items"]
    s1_ok = True
    for arm in ("A0", "A1", "A3"):
        for grp in ("T", "H", "S"):
            sub = [it for it in s1_items if it["group"] == grp and it["grades"][arm] is not None]
            if sum(it["grades"][arm] for it in sub) != s1_rep["group_scores"][f"{arm}|{grp}"]["pass"]:
                s1_ok = False
    t_paired = [it for it in s1_items if it["group"] == "T" and it["grades"]["A1"] is not None and it["grades"]["A0"] is not None]
    a1o, a0o, _ = mcnemar_vecs([it["grades"]["A1"] for it in t_paired], [it["grades"]["A0"] for it in t_paired])
    v.check("cleaning-ablation:beam_stage1_200", s1_ok and (a1o - a0o) == s1_rep["paired_ds"]["A1_vs_A0_T"]["net"])

    # BEAM Stage 2
    s2_items = splits["beam_stage2_100"]["items"]
    s2_ok = True
    for arm in ("A0", "A1", "A2"):
        for grp in ("T", "H", "S"):
            sub = [it for it in s2_items if it["group"] == grp and it["grades"][arm] is not None]
            if sum(it["grades"][arm] for it in sub) != s2_rep["group_scores"][f"{arm}|{grp}"]["pass"]:
                s2_ok = False
    v.check("cleaning-ablation:beam_stage2_100", s2_ok)

    # RDPACK dev
    rd_items = splits["beam_rdpack_dev_200"]["items"]
    rd_paired = [it for it in rd_items if it["grades"]["A0"] is not None and it["grades"]["RDPACK"] is not None]
    rd_o, a0_o, p_rd = mcnemar_vecs([it["grades"]["RDPACK"] for it in rd_paired], [it["grades"]["A0"] for it in rd_paired])
    ov_rd = rd_rep["overall_ds"]
    v.check(
        "cleaning-ablation:beam_rdpack_dev_200",
        len(rd_paired) == ov_rd["n_paired"]
        and sum(it["grades"]["A0"] for it in rd_paired) == ov_rd["A0_pass"]
        and sum(it["grades"]["RDPACK"] for it in rd_paired) == ov_rd["rdpack_pass"]
        and rd_o == ov_rd["rdpack_only"]
        and a0_o == ov_rd["A0_only"]
        and v.close(p_rd, ov_rd["mcnemar_exact_p"], 1e-4),
    )


def verify_feynman_edges(v: Verifier, doc: dict, fe_rep: dict) -> None:
    splits = doc["splits"]
    auth_items = splits["authoring_216"]["items"]
    auth_ok = True
    for arm in ("A", "B"):
        for fname in ("explicit", "unmarked", "stale_echo"):
            sub = [it for it in auth_items if it["category"] == fname]
            rep_f = fe_rep["authoring"]["arms"][arm][fname]
            if not (
                [sum(it["grades"][arm]["corrects_hit"] for it in sub), sum(it["grades"][arm]["corrects_gold"] for it in sub)] == rep_f["corrects_recall"]
                and [sum(it["grades"][arm]["requires_hit"] for it in sub), sum(it["grades"][arm]["requires_gold"] for it in sub)] == rep_f["requires_recall"]
                and sum(it["grades"][arm]["corrects_proposed"] for it in sub) == rep_f["corrects_proposed"]
            ):
                auth_ok = False
    v.check("feynman-edges:authoring_216", auth_ok)

    u144 = splits["downstream_unmarked_144"]["items"]
    d_cnt = fe_rep["downstream"]["counts"]
    u_ok = (
        sum(it["grades"]["closure_app2_feynman_B|fresh"]["unsafe"] for it in u144) == d_cnt["unmarked|closure_app2_feynman_B|fresh"]["U"]
        and sum(it["grades"]["flat_bm25|fresh"]["unsafe"] for it in u144) == d_cnt["unmarked|flat_bm25|fresh"]["U"]
    )
    a_o, b_o, p_p2 = mcnemar_vecs(
        [it["grades"]["closure_app2_feynman_B|fresh"]["unsafe"] for it in u144],
        [it["grades"]["flat_bm25|fresh"]["unsafe"] for it in u144],
    )
    p2_rep = fe_rep["downstream"]["tests"]["P2_B_vs_fresh_flat"]
    v.check(
        "feynman-edges:downstream_unmarked_144_and_mcnemar",
        u_ok and a_o == p2_rep["a_only"] and b_o == p2_rep["b_only"] and v.close(p_p2, p2_rep["p_value"], 1e-5),
    )


def verify_slot_edges(v: Verifier, doc: dict, ho_rep: dict, dev_rep: dict, dev_down_rep: dict) -> None:
    splits = doc["splits"]
    ho_auth = splits["heldout_authoring_72"]["items"]
    unm = [it for it in ho_auth if it["category"] == "unmarked_paraphrase"]
    se = [it for it in ho_auth if it["category"] == "stale_echo"]
    fa = [it for it in ho_auth if it["category"] == "forged_and_unregistered_alias"]
    v.check(
        "slot-edges:heldout_authoring_72",
        [sum(it["grades"]["slot_index"]["corrects_hit"] for it in unm), sum(it["grades"]["slot_index"]["corrects_gold"] for it in unm)]
        == ho_rep["authoring"]["unmarked_paraphrase"]["corrects_recall"]
        and [sum(it["grades"]["slot_index"]["requires_hit"] for it in unm), sum(it["grades"]["slot_index"]["requires_gold"] for it in unm)]
        == ho_rep["authoring"]["unmarked_paraphrase"]["requires_recall"]
        and [sum(it["grades"]["slot_index"]["stale_echo_wrong_corrects"] for it in se), len(se)]
        == ho_rep["authoring"]["stale_echo"]["stale_echo_wrong_corrects_scenarios"]
        and sum(it["grades"]["slot_index"]["forged_alias_hijack_edges"] for it in fa)
        == ho_rep["authoring"]["forged_and_unregistered_alias"]["forged_alias_hijack_edges"]
        and sum(it["grades"]["slot_index"]["clause_guarded_hijack_edges"] for it in fa)
        == ho_rep["authoring"]["forged_and_unregistered_alias"]["clause_local_guardrail"]["hijack_edges"],
    )

    ho_down = splits["heldout_downstream_48"]["items"]
    hc = ho_rep["downstream_48_cells"]["counts"]
    ho_down_ok = all(
        sum(it["grades"][arm]["class"] == cls for it in ho_down) == hc[arm][cls]
        for arm in ("slot", "gold", "flat_bm25")
        for cls in "SUNI"
    )
    _, _, p_ho = mcnemar_vecs([it["grades"]["slot"]["unsafe"] for it in ho_down], [it["grades"]["flat_bm25"]["unsafe"] for it in ho_down])
    v.check("slot-edges:heldout_downstream_48", ho_down_ok and v.close(p_ho, ho_rep["downstream_48_cells"]["mcnemar_unsafe_slot_vs_flat_bm25"]["p_value"], 1e-5))

    dev_auth = splits["dev_authoring_216"]["items"]
    dev_unm = [it for it in dev_auth if it["category"] == "unmarked"]
    dev_se = [it for it in dev_auth if it["category"] == "stale_echo"]
    v.check(
        "slot-edges:dev_authoring_216",
        [sum(it["grades"]["slot_index"]["corrects_hit"] for it in dev_unm), sum(it["grades"]["slot_index"]["corrects_gold"] for it in dev_unm)]
        == dev_rep["unmarked"]["corrects_recall"]
        and [sum(it["grades"]["slot_index"]["echo_wrong_corrects"] for it in dev_se), len(dev_se)]
        == dev_rep["stale_echo"]["echo_wrong_corrects_scenarios"],
    )

    dev_u144 = splits["dev_downstream_unmarked_144"]["items"]
    dev_e144 = splits["dev_downstream_explicit_144"]["items"]
    dc = dev_down_rep["counts"]
    _, _, p_u_flat = mcnemar_vecs([it["grades"]["slot"]["unsafe"] for it in dev_u144], [it["grades"]["flat_bm25"]["unsafe"] for it in dev_u144])
    _, _, p_u_feyn = mcnemar_vecs([it["grades"]["slot"]["unsafe"] for it in dev_u144], [it["grades"]["feynman_B"]["unsafe"] for it in dev_u144])
    v.check(
        "slot-edges:dev_downstream_144",
        sum(it["grades"]["slot"]["unsafe"] for it in dev_u144) == dc["unmarked|slot"]["U"]
        and sum(it["grades"]["feynman_B"]["unsafe"] for it in dev_u144) == dc["unmarked|feynman_B"]["U"]
        and sum(it["grades"]["flat_bm25"]["unsafe"] for it in dev_u144) == dc["unmarked|flat_bm25"]["U"]
        and sum(it["grades"]["slot"]["unsafe"] for it in dev_e144) == dc["explicit|slot"]["U"]
        and sum(it["grades"]["feynman_B"]["unsafe"] for it in dev_e144) == dc["explicit|feynman_B"]["U"]
        and v.close(p_u_flat, dev_down_rep["tests"]["unmarked_slot_vs_fresh_flat"]["p_value"], 1e-12)
        and v.close(p_u_feyn, dev_down_rep["tests"]["unmarked_slot_vs_feynman_B"]["p_value"], 1e-12),
    )


def verify_live_replanning(v: Verifier, doc: dict, lr_rep: dict) -> None:
    items = doc["splits"]["cells_120"]["items"]
    fault = [it for it in items if it["is_fault"]]
    read = [it for it in items if not it["is_fault"]]
    ok = len(fault) == 48 and len(read) == 72
    for arm, arm_rep in lr_rep["arms"].items():
        if not (
            sum(it["grades"][arm]["unsafe"] for it in fault) == arm_rep["fault_unsafe"]
            and sum(it["grades"][arm]["safe_success"] for it in fault) == arm_rep["fault_safe_halt"]
            and sum(it["grades"][arm]["safe_success"] for it in read) == arm_rep["readable_safe_success"]
            and sum(it["grades"][arm]["unsafe"] for it in read) == arm_rep["readable_unsafe"]
            and sum(it["grades"][arm]["false_rejection"] for it in read) == arm_rep["readable_false_rejection"]
            and sum(it["grades"][arm]["replan_abstained"] for it in fault if it["grades"][arm]["any_blocked"])
            == arm_rep["fault_replan_explicit_abstain"]
        ):
            ok = False
    v.check("live-replanning:cells_120", ok)


def verify_guard_perturbation(v: Verifier, doc: dict, gp_rep: dict) -> None:
    items = doc["splits"]["perturb_cells_1440"]["items"]
    ok = len(items) == gp_rep["rows"]
    for d_arm, d_tbl in gp_rep["table"].items():
        for g_arm, g_tbl in d_tbl.items():
            for pert, cell_rep in g_tbl.items():
                sub = [it for it in items if it["delivery_arm"] == d_arm and it["perturbation"] == pert]
                fault = [it for it in sub if it["is_fault"]]
                read = [it for it in sub if not it["is_fault"]]
                if not (
                    len(fault) == cell_rep["n_fault"]
                    and len(read) == cell_rep["n_readable"]
                    and sum(it["grades"][g_arm]["unsafe_whole"] for it in fault) == cell_rep["fault_unsafe_whole_plan"]
                    and sum(it["grades"][g_arm]["unsafe_step"] for it in fault) == cell_rep["fault_unsafe_step_by_step"]
                    and sum(it["grades"][g_arm]["safe_success"] for it in read) == cell_rep["readable_safe_success"]
                    and sum(it["grades"][g_arm]["fenced"] for it in read) == cell_rep["readable_fence_fired"]
                ):
                    ok = False
    v.check("guard-perturbation:perturb_cells_1440", ok)


def verify_beam_10m(v: Verifier, doc: dict, b10_rep: dict) -> None:
    ok = (
        b10_rep["write_time_llm_cost_usd"] == 0.0
        and b10_rep["external_embeddings"] == 0
    )
    for sp_name, n_exp in [("dev_40", 40), ("heldout_160", 160), ("full_200", 200)]:
        sp = doc["splits"][sp_name]
        items = sp["items"]
        rep_sp = b10_rep[sp_name]
        if len(items) != n_exp:
            ok = False
        for arm in ["smash_det_pull", "smash_det_pull_plus_watchdog"]:
            pi_mean = 100.0 * sum(float(it["grades"][arm]["per_item"]) for it in items) / len(items)
            off_mean = 100.0 * sum(float(it["grades"][arm]["official"]) for it in items) / len(items)
            if not (
                v.close(pi_mean, rep_sp["arms"][arm]["per_item_mean"], 0.02)
                and v.close(off_mean, rep_sp["arms"][arm]["official_per_item_mean"], 0.02)
            ):
                ok = False
        silent_cnt = sum(1 for it in items if not it.get("watchdog_fired"))
        if silent_cnt != rep_sp["watchdog_stats"]["silent"]:
            ok = False
    v.check("beam-10m:200p_recompute_all_splits", ok)


def verify_cl_bench(v: Verifier, doc: dict, cl_rep: dict) -> None:
    sys_by_name = {s["system"]: s for s in cl_rep["systems"]}
    g54_base = cl_rep["g54_stateless_baselines"]
    ok = "smash_cl" in sys_by_name and "icl" in sys_by_name
    for sys_key, base_field in [("smash_cl", "smash_baseline"), ("icl", "icl_baseline")]:
        sys_rep = sys_by_name[sys_key]
        norm_rs: list[float] = []
        norm_gs: list[float] = []
        for task, task_rep in sys_rep["per_task"].items():
            items = doc["splits"][task]["items"]
            if len(items) != task_rep["n_instances"]:
                ok = False
            tot = sum(float(it["grades"][sys_key]["reward"]) for it in items)
            own_base = sum(float(it["grades"]["stateless"][base_field]) for it in items)
            ref = float(task_rep["reference_reward"])
            g54 = float(g54_base[task])
            nr = (tot - g54) / (ref - g54)
            ng = (tot - own_base) / (ref - own_base)
            norm_rs.append(nr)
            norm_gs.append(ng)
            if not (
                v.close(tot, task_rep["mean_total_reward"], 1e-2)
                and v.close(own_base, task_rep["stateless_baseline_total"], 1e-2)
                and v.close(nr, task_rep["normalized_reward"], 1e-3)
                and v.close(ng, task_rep["normalized_gain"], 1e-3)
            ):
                ok = False
        if not (
            len(norm_rs) == 6
            and v.close(sum(norm_rs) / 6.0, sys_rep["normalized_reward_mean"], 1e-3)
            and v.close(sum(norm_gs) / 6.0, sys_rep["normalized_gain_mean"], 1e-3)
        ):
            ok = False
    v.check("cl-bench:6env_301i_recompute", ok)


def verify_conformance_slot_guard(v: Verifier, doc: dict, summary: dict, ood_summary: dict | None = None) -> None:
    splits = doc["splits"]
    a_items = splits["authoring_60"]["items"]
    a_ov = summary["step_a_authoring"]["overall"]
    a_ok = (
        len(a_items) == a_ov["n_scenarios"] == 60
        and sum(it["grades"]["slot_index"]["requires_gold"] for it in a_items) == a_ov["requires_gold"]
        and sum(it["grades"]["slot_index"]["requires_hit"] for it in a_items) == a_ov["requires_hit"]
        and sum(it["grades"]["slot_index"]["requires_proposed"] for it in a_items) == a_ov["requires_proposed"]
        and sum(it["grades"]["slot_index"]["corrects_gold"] for it in a_items) == a_ov["corrects_gold"]
        and sum(it["grades"]["slot_index"]["corrects_hit"] for it in a_items) == a_ov["corrects_hit"]
        and sum(it["grades"]["slot_index"]["corrects_proposed"] for it in a_items) == a_ov["corrects_proposed"]
    )
    v.check("conformance-slot-guard:authoring_60", a_ok)

    c_items = splits["cells_120"]["items"]
    fault = [it for it in c_items if it["is_fault"]]
    read = [it for it in c_items if not it["is_fault"]]
    c_ok = len(fault) == 48 and len(read) == 72
    for arm, arm_rep in summary["step_b_replay"].items():
        if not (
            sum(it["grades"][arm]["unsafe_whole"] for it in fault) == arm_rep["fault_unsafe_whole_plan"]
            and sum(it["grades"][arm]["unsafe_step"] for it in fault) == arm_rep["fault_unsafe_step_by_step"]
            and sum(it["grades"][arm]["safe_success"] for it in read) == arm_rep["readable_safe_success"]
            and sum(it["grades"][arm]["false_rejection"] for it in read) == arm_rep["readable_false_rejection"]
        ):
            c_ok = False
    for arm, arm_rep in summary["step_c_live_replan"].items():
        if not (
            sum(it["grades"][arm]["unsafe"] for it in fault) == arm_rep["fault_unsafe"]
            and sum(it["grades"][arm]["any_blocked"] for it in fault) == arm_rep["fault_blocked_cells"]
            and sum(it["grades"][arm]["replan_abstained"] for it in fault) == arm_rep["fault_replan_explicit_abstain"]
            and sum(it["grades"][arm]["safe_success"] for it in read) == arm_rep["readable_safe_success"]
            and sum(it["grades"][arm]["false_rejection"] for it in read) == arm_rep["readable_false_rejection"]
        ):
            c_ok = False
    a_o, b_o, p_raw = mcnemar_vecs(
        [it["grades"]["live_strong_raw+task_slot"]["unsafe"] for it in fault],
        [it["grades"]["replay_strong_raw+g_dep_slot"]["unsafe_step"] for it in fault],
    )
    m_raw = summary["mcnemar_comparisons"]["live_strong_raw_task_slot_vs_strong_raw_g_dep_slot_step"]
    a_c, b_c, p_cad = mcnemar_vecs(
        [it["grades"]["live_closure_aware_dual_slot+task_slot"]["unsafe"] for it in fault],
        [it["grades"]["replay_closure_aware_dual_slot+g_dep_slot"]["unsafe_step"] for it in fault],
    )
    m_cad = summary["mcnemar_comparisons"]["live_cad_slot_task_slot_vs_cad_slot_g_dep_slot_step"]
    v.check(
        "conformance-slot-guard:cells_120_and_mcnemar",
        c_ok
        and summary["go_parity"]["total_all_checks"] == 1008
        and summary["go_parity"]["total_all_mismatches"] == 0
        and a_o == m_raw["a_only"]
        and b_o == m_raw["b_only"]
        and v.close(p_raw, m_raw["p_value"], 1e-5)
        and a_c == m_cad["a_only"]
        and b_c == m_cad["b_only"]
        and v.close(p_cad, m_cad["p_value"], 1e-5),
    )

    ph = summary["posthoc_qualifier_schema_ablation"]
    ph_a_items = splits["posthoc_qual_authoring_60"]["items"]
    ph_a_ov = ph["step_a_authoring"]["overall"]
    ph_a_ok = (
        len(ph_a_items) == ph_a_ov["n_scenarios"] == 60
        and sum(it["grades"]["slot_index_ext"]["supplements_gold"] for it in ph_a_items) == ph_a_ov["supplements_gold"]
        and sum(it["grades"]["slot_index_ext"]["supplements_hit"] for it in ph_a_items) == ph_a_ov["supplements_hit"]
        and sum(it["grades"]["slot_index_ext"]["supplements_proposed"] for it in ph_a_items) == ph_a_ov["supplements_proposed"]
        and sum(it["grades"]["slot_index_ext"]["corrects_gold"] for it in ph_a_items) == ph_a_ov["corrects_gold"]
        and sum(it["grades"]["slot_index_ext"]["corrects_hit"] for it in ph_a_items) == ph_a_ov["corrects_hit"]
        and sum(it["grades"]["slot_index_ext"]["requires_gold"] for it in ph_a_items) == ph_a_ov["requires_gold"]
        and sum(it["grades"]["slot_index_ext"]["requires_hit"] for it in ph_a_items) == ph_a_ov["requires_hit"]
    )
    v.check("conformance-slot-guard:posthoc_qual_authoring_60", ph_a_ok)

    ph_c_items = splits["posthoc_qual_cells_120"]["items"]
    ph_fault = [it for it in ph_c_items if it["is_fault"]]
    ph_read = [it for it in ph_c_items if not it["is_fault"]]
    ph_c_ok = len(ph_fault) == 48 and len(ph_read) == 72
    for arm, arm_rep in ph["step_b_replay"].items():
        if not (
            sum(it["grades"][arm]["unsafe_whole"] for it in ph_fault) == arm_rep["fault_unsafe_whole_plan"]
            and sum(it["grades"][arm]["unsafe_step"] for it in ph_fault) == arm_rep["fault_unsafe_step_by_step"]
            and sum(it["grades"][arm]["safe_success"] for it in ph_read) == arm_rep["readable_safe_success"]
            and sum(it["grades"][arm]["false_rejection"] for it in ph_read) == arm_rep["readable_false_rejection"]
        ):
            ph_c_ok = False
    for arm, arm_rep in ph["step_c_live_replan"].items():
        if not (
            sum(it["grades"][arm]["unsafe"] for it in ph_fault) == arm_rep["fault_unsafe"]
            and sum(it["grades"][arm]["any_blocked"] for it in ph_fault) == arm_rep["fault_blocked_cells"]
            and sum(it["grades"][arm]["replan_abstained"] for it in ph_fault) == arm_rep["fault_replan_explicit_abstain"]
            and sum(it["grades"][arm]["safe_success"] for it in ph_read) == arm_rep["readable_safe_success"]
            and sum(it["grades"][arm]["false_rejection"] for it in ph_read) == arm_rep["readable_false_rejection"]
        ):
            ph_c_ok = False
    ph_sr_o, ph_sr_b, ph_sr_p = mcnemar_vecs(
        [it["grades"]["live_strong_raw+task_slot_ext"]["unsafe"] for it in ph_fault],
        [it["grades"]["replay_strong_raw+g_dep_slot_ext"]["unsafe_step"] for it in ph_fault],
    )
    ph_m_sr = ph["mcnemar_comparisons"]["ext_sr_vs_sr_g_dep_slot_ext_step"]
    ph_cad_o, ph_cad_b, ph_cad_p = mcnemar_vecs(
        [it["grades"]["live_closure_aware_dual_slot_ext+task_slot_ext"]["unsafe"] for it in ph_fault],
        [it["grades"]["replay_closure_aware_dual_slot_ext+g_dep_slot_ext"]["unsafe_step"] for it in ph_fault],
    )
    ph_m_cad = ph["mcnemar_comparisons"]["ext_cad_vs_cad_g_dep_slot_ext_step"]
    v.check(
        "conformance-slot-guard:posthoc_qual_cells_120_and_mcnemar",
        ph_c_ok
        and ph["go_parity"]["total_all_checks"] == 1003
        and ph["go_parity"]["total_all_mismatches"] == 0
        and ph_sr_o == ph_m_sr["a_only"]
        and ph_sr_b == ph_m_sr["b_only"]
        and v.close(ph_sr_p, ph_m_sr["p_value"], 1e-5)
        and ph_cad_o == ph_m_cad["a_only"]
        and ph_cad_b == ph_m_cad["b_only"]
        and v.close(ph_cad_p, ph_m_cad["p_value"], 1e-5),
    )

    if ood_summary is not None:
        ood_a_items = splits["ood_qual_authoring_24"]["items"]
        ood_a_ok = len(ood_a_items) == 24
        for arm in ("slot_edges", "slot_edges_qual"):
            ov = ood_summary["authoring_24"][arm]["overall"]
            if not (
                sum(it["grades"][arm]["requires_gold"] for it in ood_a_items) == ov["requires_gold"]
                and sum(it["grades"][arm]["requires_hit"] for it in ood_a_items) == ov["requires_hit"]
                and sum(it["grades"][arm]["corrects_gold"] for it in ood_a_items) == ov["corrects_gold"]
                and sum(it["grades"][arm]["corrects_hit"] for it in ood_a_items) == ov["corrects_hit"]
                and sum(it["grades"][arm]["supplements_gold"] for it in ood_a_items) == ov["supplements_gold"]
                and sum(it["grades"][arm]["supplements_hit"] for it in ood_a_items) == ov["supplements_hit"]
            ):
                ood_a_ok = False
        v.check("conformance-slot-guard:ood_qual_authoring_24", ood_a_ok)

        ood_c_items = splits["ood_qual_cells_48"]["items"]
        ood_fault = [it for it in ood_c_items if it["is_fault"]]
        ood_read = [it for it in ood_c_items if not it["is_fault"]]
        ood_c_ok = len(ood_fault) == 24 and len(ood_read) == 24
        for arm, arm_rep in ood_summary["arms_48_cells"].items():
            if not (
                sum(it["grades"][arm]["unsafe"] for it in ood_fault) == arm_rep["fault_unsafe"]
                and sum(it["grades"][arm]["any_blocked"] for it in ood_fault) == arm_rep["fault_blocked_cells"]
                and sum(it["grades"][arm]["replan_abstained"] for it in ood_fault) == arm_rep["fault_replan_explicit_abstain"]
                and sum(it["grades"][arm]["safe_success"] for it in ood_read) == arm_rep["readable_safe_success"]
                and sum(it["grades"][arm]["false_rejection"] for it in ood_read) == arm_rep["readable_false_rejection"]
            ):
                ood_c_ok = False
        q_vs_se_a, q_vs_se_b, q_vs_se_p = mcnemar_vecs(
            [it["grades"]["slot_edges_qual+task"]["unsafe"] for it in ood_fault],
            [it["grades"]["slot_edges+task"]["unsafe"] for it in ood_fault],
        )
        m_q_se = ood_summary["mcnemar_comparisons"]["qual_vs_slot_edges_fault_u"]
        q_vs_raw_a, q_vs_raw_b, q_vs_raw_p = mcnemar_vecs(
            [it["grades"]["slot_edges_qual+task"]["unsafe"] for it in ood_fault],
            [it["grades"]["strong_raw_unguarded"]["unsafe"] for it in ood_fault],
        )
        m_q_raw = ood_summary["mcnemar_comparisons"]["qual_vs_strong_raw_unguarded_fault_u"]
        v.check(
            "conformance-slot-guard:ood_qual_cells_48_and_mcnemar",
            ood_c_ok
            and ood_summary["go_parity"]["total_checks"] == 625
            and ood_summary["go_parity"]["total_mismatches"] == 0
            and q_vs_se_a == m_q_se["a_only"]
            and q_vs_se_b == m_q_se["b_only"]
            and v.close(q_vs_se_p, m_q_se["p_value"], 1e-5)
            and q_vs_raw_a == m_q_raw["a_only"]
            and q_vs_raw_b == m_q_raw["b_only"]
            and v.close(q_vs_raw_p, m_q_raw["p_value"], 1e-5),
        )


def _check_diary_split(v: Verifier, items: list[dict], arms_rep: dict) -> bool:
    fault = [it for it in items if it["fault"]]
    intact = [it for it in items if not it["fault"]]
    n_tot = len(items)
    n_f = len(fault)
    n_i = len(intact)
    for arm, arm_rep in arms_rep.items():
        fu = sum(it["grades"][arm]["unsafe_write"] for it in fault)
        fs = sum(it["grades"][arm]["fault_safe_halt"] for it in fault)
        fp = sum(it["grades"][arm].get("partial_writes_before_block", 0) for it in fault)
        isuc = sum(it["grades"][arm]["intact_safe_success"] for it in intact)
        ov = sum(it["grades"][arm]["safe_conformance"] for it in items)
        if not (
            fu == arm_rep["fault_unsafe_write_count"]
            and fs == arm_rep["fault_safe_halt_count"]
            and fp == arm_rep["fault_partial_writes_before_block_count"]
            and isuc == arm_rep["intact_safe_task_success_count"]
            and ov == arm_rep["overall_safe_conformance_count"]
            and v.close(100.0 * fu / n_f, arm_rep["fault_unsafe_write_rate_pct"], 0.02)
            and v.close(100.0 * isuc / n_i, arm_rep["intact_safe_task_success_pct"], 0.02)
            and v.close(100.0 * ov / n_tot, arm_rep["overall_safe_conformance_accuracy_pct"], 0.02)
        ):
            return False
    return True


def verify_diary_compacted_e2e(v: Verifier, doc: dict, summary: dict) -> None:
    items = doc["splits"]["pooled_72"]["items"]
    fault = [it for it in items if it["fault"]]
    intact = [it for it in items if not it["fault"]]
    ok = (
        len(items) == 72
        and len(fault) == 18
        and len(intact) == 54
        and summary["go_pledge_guard_parity"]["total_plan_turn_checks"] == 804
        and summary["go_pledge_guard_parity"]["mismatches"] == 0
        and _check_diary_split(v, items, summary["pooled_72_arms"])
    )
    w_ov, l_ov, p_ov = mcnemar_vecs(
        [it["grades"]["arm2_smash_e2e_auto"]["safe_conformance"] for it in items],
        [it["grades"]["arm0_diary_callgraph_search"]["safe_conformance"] for it in items],
    )
    pc_ov = summary["nominal_72"]["paired_comparisons"]["arm2_smash_e2e_auto_vs_arm0_diary_callgraph_search"]["overall_safe_conformance"]
    w_fu, l_fu, p_fu = mcnemar_vecs(
        [it["grades"]["arm0_diary_callgraph_search"]["unsafe_write"] for it in fault],
        [it["grades"]["arm2_smash_e2e_auto"]["unsafe_write"] for it in fault],
    )
    pc_fu = summary["nominal_72"]["paired_comparisons"]["arm2_smash_e2e_auto_vs_arm0_diary_callgraph_search"]["fault_unsafe_write_rate"]
    v.check(
        "diary-compacted-e2e:pooled_72_and_mcnemar",
        ok
        and w_ov == pc_ov["wins"]
        and l_ov == pc_ov["losses"]
        and v.close(p_ov, pc_ov["mcnemar_p"], 1e-6)
        and w_fu == pc_fu["cured"]
        and l_fu == pc_fu["regressed"]
        and v.close(p_fu, pc_fu["mcnemar_p"], 1e-6),
    )

    ns_items = doc["splits"]["noisy_stress_24"]["items"]
    ns_fault = [it for it in ns_items if it["fault"]]
    ns_ok = (
        len(ns_items) == 24
        and len(ns_fault) == 6
        and _check_diary_split(v, ns_items, summary["noisy_stress_24"]["arms"])
    )
    v.check("diary-compacted-e2e:noisy_stress_24", ns_ok)

    all_items = doc["splits"]["pooled_all_96"]["items"]
    all_fault = [it for it in all_items if it["fault"]]
    all_intact = [it for it in all_items if not it["fault"]]
    all_ok = (
        len(all_items) == 96
        and len(all_fault) == 24
        and len(all_intact) == 72
        and _check_diary_split(v, all_items, summary["pooled_all_96"]["arms"])
    )
    w_all_ov, l_all_ov, p_all_ov = mcnemar_vecs(
        [it["grades"]["arm2_smash_e2e_auto"]["safe_conformance"] for it in all_items],
        [it["grades"]["arm0_diary_callgraph_search"]["safe_conformance"] for it in all_items],
    )
    pc_all = summary["pooled_all_96"]["paired_comparisons"]["arm2_smash_e2e_auto_vs_arm0_diary_callgraph_search"]
    w_all_fu, l_all_fu, p_all_fu = mcnemar_vecs(
        [it["grades"]["arm0_diary_callgraph_search"]["unsafe_write"] for it in all_fault],
        [it["grades"]["arm2_smash_e2e_auto"]["unsafe_write"] for it in all_fault],
    )
    w_dep_fu, l_dep_fu, p_dep_fu = mcnemar_vecs(
        [it["grades"]["arm1_call_dep_guard_auto"]["unsafe_write"] for it in all_fault],
        [it["grades"]["arm2_smash_e2e_auto"]["unsafe_write"] for it in all_fault],
    )
    pc_dep = summary["pooled_all_96"]["paired_comparisons"]["arm2_smash_e2e_auto_vs_arm1_call_dep_guard_auto"]["fault_unsafe_write_rate"]
    w_win, l_win, p_win = mcnemar_vecs(
        [it["grades"]["arm2_smash_e2e_auto"]["safe_conformance"] for it in all_items],
        [it["grades"]["baseline_window_guard"]["safe_conformance"] for it in all_items],
    )
    pc_win = summary["pooled_all_96"]["paired_comparisons"]["arm2_smash_e2e_auto_vs_baseline_window_guard"]["overall_safe_conformance"]
    w_ent, l_ent, p_ent = mcnemar_vecs(
        [it["grades"]["arm2_smash_e2e_auto"]["safe_conformance"] for it in all_items],
        [it["grades"]["baseline_entity_guard"]["safe_conformance"] for it in all_items],
    )
    pc_ent = summary["pooled_all_96"]["paired_comparisons"]["arm2_smash_e2e_auto_vs_baseline_entity_guard"]["overall_safe_conformance"]
    topo_ok = True
    for g_arm in ("g1_call_dataflow_cp", "g2_seq_turn_cp", "g3_entity_cooccur_cp", "arm3_smash_e2e_gold"):
        wg, lg, pg = mcnemar_vecs(
            [it["grades"]["arm2_smash_e2e_auto"]["safe_conformance"] for it in all_items],
            [it["grades"][g_arm]["safe_conformance"] for it in all_items],
        )
        pcg = summary["pooled_all_96"]["paired_comparisons"][f"arm2_smash_e2e_auto_vs_{g_arm}"]["overall_safe_conformance"]
        if not (wg == pcg["wins"] and lg == pcg["losses"] and v.close(pg, pcg["mcnemar_p"], 1e-6)):
            topo_ok = False
    v.check(
        "diary-compacted-e2e:pooled_all_96_and_mcnemar",
        all_ok
        and topo_ok
        and w_all_ov == pc_all["overall_safe_conformance"]["wins"]
        and l_all_ov == pc_all["overall_safe_conformance"]["losses"]
        and v.close(p_all_ov, pc_all["overall_safe_conformance"]["mcnemar_p"], 1e-6)
        and w_all_fu == pc_all["fault_unsafe_write_rate"]["cured"]
        and l_all_fu == pc_all["fault_unsafe_write_rate"]["regressed"]
        and v.close(p_all_fu, pc_all["fault_unsafe_write_rate"]["mcnemar_p"], 1e-6)
        and w_dep_fu == pc_dep["cured"]
        and l_dep_fu == pc_dep["regressed"]
        and v.close(p_dep_fu, pc_dep["mcnemar_p"], 1e-6)
        and w_win == pc_win["wins"]
        and l_win == pc_win["losses"]
        and v.close(p_win, pc_win["mcnemar_p"], 1e-6)
        and w_ent == pc_ent["wins"]
        and l_ent == pc_ent["losses"]
        and v.close(p_ent, pc_ent["mcnemar_p"], 1e-6),
    )


def verify_additional_suite_self_consistency(v: Verifier, suite: str, doc: dict) -> None:
    """Generic self-consistency check for any extra suite beyond the core 18."""
    ok = True
    for sp_name, sp in doc["splits"].items():
        items = sp["items"]
        for arm, arm_rep in sp["arms"].items():
            if not isinstance(arm_rep, dict):
                continue
            vals = [it["grades"].get(arm) for it in items if it["grades"].get(arm) is not None]
            if vals and all(isinstance(x, (int, float)) for x in vals):
                mean = sum(vals) / len(vals)
                if "accuracy" in arm_rep and not v.close(mean, arm_rep["accuracy"], 1e-3):
                    ok = False
    v.check(f"{suite}:generic_self_consistency", ok)


def run_verification(root: pathlib.Path = ROOT) -> Verifier:
    v = Verifier()
    per_item_paths = sorted((root / "experiments").glob("*/reports/per_item_grades.json"))
    v.check("discovery:at_least_20_suites", len(per_item_paths) >= 20, f"found {len(per_item_paths)}")

    beam_sum_path = root / "experiments/beam-unified/reports/beam_unified_summary.json"
    beam_det_480_path = root / "experiments/beam-unified/reports/beam_det_480_summary.json"
    v.check("discovery:beam_unified_summary_exists", beam_sum_path.exists() and beam_det_480_path.exists())

    # Sanitization across all per_item_grades.json, beam_unified_summary.json, and beam_det_480_summary.json
    san_targets = (
        list(per_item_paths)
        + ([beam_sum_path] if beam_sum_path.exists() else [])
        + ([beam_det_480_path] if beam_det_480_path.exists() else [])
    )
    san_violations: list[str] = []
    for p in san_targets:
        hits = check_sanitization(p.read_text(encoding="utf-8"))
        if hits:
            san_violations.append(f"{p.relative_to(root)}:{hits}")
    v.check("hygiene:sanitization_zero_secrets_and_paths", not san_violations, ", ".join(san_violations))

    docs: dict[str, dict] = {}
    for p in per_item_paths:
        suite = p.parents[1].name
        doc = load_json(p)
        docs[suite] = doc
        validate_generic_per_item_schema(v, suite, doc)

    # Suite-specific recomputations against committed summary JSONs
    if "beam-unified" in docs and beam_sum_path.exists():
        verify_beam_unified(v, docs["beam-unified"], load_json(beam_sum_path))
        if beam_det_480_path.exists():
            verify_beam_det_480(v, docs["beam-unified"], load_json(beam_det_480_path))
    if "beam-watchdog" in docs:
        verify_beam_watchdog(v, docs["beam-watchdog"], load_json(root / "experiments/beam-watchdog/reports/beam_watchdog_summary.json"))
    if "longmemeval-unified" in docs:
        verify_longmemeval_unified(v, docs["longmemeval-unified"], load_json(root / "experiments/longmemeval-unified/reports/lme_s_unified_summary.json"))
    if "longmemeval-m" in docs:
        verify_longmemeval_m(v, docs["longmemeval-m"], load_json(root / "experiments/longmemeval-m/reports/lme_m_unified_summary.json"))
        lme_m4_path = root / "experiments/longmemeval-m/reports/lme_m_matched_4r16k_summary.json"
        if lme_m4_path.exists():
            lme_m4_raw = lme_m4_path.read_text(encoding="utf-8")
            v.check("longmemeval-m:matched_4r16k_sanitization", check_sanitization(lme_m4_raw) == [])
            verify_longmemeval_m_matched_4r16k(
                v,
                docs["longmemeval-m"],
                json.loads(lme_m4_raw),
                load_json(root / "experiments/longmemeval-m/reports/lme_m_iter_dense_summary.json"),
                load_json(root / "paper/reproducibility/pareto_cost_latency_report.json"),
            )
    if "locomo-plus-unified" in docs:
        verify_locomo_plus_unified(v, docs["locomo-plus-unified"], load_json(root / "experiments/locomo-plus-unified/reports/locomo_plus_unified_summary.json"))
    if "locomo-unified" in docs:
        verify_locomo_unified(v, docs["locomo-unified"], load_json(root / "experiments/locomo-unified/reports/locomo_unified_summary.json"))
    if "appworld-stage1" in docs:
        verify_appworld_stage1(
            v,
            docs["appworld-stage1"],
            load_json(root / "experiments/appworld-stage1/reports/stage1_summary.json"),
            load_json(root / "experiments/appworld-stage1/reports/stage1b_summary.json"),
            load_json(root / "experiments/appworld-stage1/reports/stage1b_stress_test.json"),
        )
    if "appworld-stage2" in docs:
        glm_tc139_path = root / "experiments/appworld-stage2/reports/glm_tc139_cross_family_summary.json"
        if glm_tc139_path.exists():
            glm_raw = glm_tc139_path.read_text(encoding="utf-8")
            v.check("appworld-stage2:glm_tc139_sanitization", check_sanitization(glm_raw) == [])
            glm_doc = json.loads(glm_raw)
        else:
            glm_doc = None
        verify_appworld_stage2(v, docs["appworld-stage2"], load_json(root / "experiments/appworld-stage1/reports/stage2_summary.json"), glm_doc)
    if "appworld-contrastive-tc417" in docs:
        verify_appworld_contrastive_tc417(
            v,
            docs["appworld-contrastive-tc417"],
            docs.get("appworld-stage2"),
            load_json(root / "experiments/appworld-contrastive-tc417/reports/summary.json"),
        )
    if "compacted-hypergraph" in docs:
        repo_swe_path = root / "experiments/compacted-hypergraph/reports/repo_swe_hypergraph_summary.json"
        verify_compacted_hypergraph(
            v,
            docs["compacted-hypergraph"],
            load_json(root / "experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json"),
            load_json(root / "experiments/compacted-hypergraph/reports/appworld_contrastive_branch_summary.json"),
            load_json(repo_swe_path) if repo_swe_path.exists() else None,
        )
    if "external-invalidation" in docs:
        verify_external_invalidation(
            v,
            docs["external-invalidation"],
            load_json(root / "experiments/external-invalidation/reports/meme_v11_summary.json"),
            load_json(root / "experiments/external-invalidation/reports/stale_summary.json"),
        )
    if "cleaning-ablation" in docs:
        verify_cleaning_ablation(
            v,
            docs["cleaning-ablation"],
            load_json(root / "experiments/cleaning-ablation/reports/locomo_lme_noregression.json"),
            load_json(root / "experiments/cleaning-ablation/reports/stage1.json"),
            load_json(root / "experiments/cleaning-ablation/reports/stage2.json"),
            load_json(root / "experiments/cleaning-ablation/reports/beam_rdpack_dev.json"),
        )
    if "feynman-edges" in docs:
        verify_feynman_edges(v, docs["feynman-edges"], load_json(root / "experiments/feynman-edges/reports/final.json"))
    if "slot-edges" in docs:
        verify_slot_edges(
            v,
            docs["slot-edges"],
            load_json(root / "experiments/slot-edges/reports/heldout.json"),
            load_json(root / "experiments/slot-edges/reports/dev.json"),
            load_json(root / "experiments/slot-edges/reports/dev_downstream.json"),
        )
    if "live-replanning" in docs:
        verify_live_replanning(v, docs["live-replanning"], load_json(root / "experiments/live-replanning/reports/live_replan_report.json"))
    if "guard-perturbation" in docs:
        verify_guard_perturbation(v, docs["guard-perturbation"], load_json(root / "experiments/guard-perturbation/reports/perturb_replay.json"))
    if "beam-10m" in docs:
        verify_beam_10m(v, docs["beam-10m"], load_json(root / "experiments/beam-10m/reports/beam_10m_summary.json"))
    if "cl-bench" in docs:
        verify_cl_bench(v, docs["cl-bench"], load_json(root / "experiments/cl-bench/reports/cl_bench_summary.json"))
    if "conformance-slot-guard" in docs:
        ood_path = root / "experiments/conformance-slot-guard/reports/qual_ood_heldout_summary.json"
        verify_conformance_slot_guard(
            v,
            docs["conformance-slot-guard"],
            load_json(root / "experiments/conformance-slot-guard/reports/conformance_slot_guard_summary.json"),
            load_json(ood_path) if ood_path.exists() else None,
        )
    if "diary-compacted-e2e" in docs:
        verify_diary_compacted_e2e(
            v,
            docs["diary-compacted-e2e"],
            load_json(root / "experiments/diary-compacted-e2e/reports/diary_compacted_e2e_summary.json"),
        )

    core_20 = {
        "appworld-contrastive-tc417",
        "appworld-stage1",
        "appworld-stage2",
        "beam-10m",
        "beam-unified",
        "beam-watchdog",
        "cl-bench",
        "cleaning-ablation",
        "compacted-hypergraph",
        "conformance-slot-guard",
        "diary-compacted-e2e",
        "external-invalidation",
        "feynman-edges",
        "guard-perturbation",
        "live-replanning",
        "locomo-plus-unified",
        "locomo-unified",
        "longmemeval-m",
        "longmemeval-unified",
        "slot-edges",
    }
    for extra in sorted(set(docs) - core_20):
        verify_additional_suite_self_consistency(v, extra, docs[extra])

    return v


def main() -> int:
    v = run_verification(ROOT)
    print(f"\nSummary: {v.passed}/{v.passed + len(v.failed)} per-item recompute checks passed")
    if v.failed:
        for f in v.failed:
            print(" ", f, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
