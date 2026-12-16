#!/usr/bin/env python3
"""
Zero-API verification of all SMASH Session-Hypergraph manuscript (paper/smash.tex & paper/smash_zh.tex)
headline numbers, p-values, formal Lean 4 checks, and EN/ZH symmetry against committed JSON reports.

Complements paper/reproducibility/verify_paper_numbers.py (which locks the archived conformance
and feynman-edges / slot-edges reports, 60/60 checks).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
GO_MAIN_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"


@functools.lru_cache(maxsize=8)
def _exact_cluster_multinomial_ci95(conv_pairs: tuple[tuple[int, int], ...]) -> tuple[float, float]:
    """Exact 2.5th/97.5th percentile of question-weighted multinomial cluster bootstrap over K clusters."""
    k_clusters = len(conv_pairs)
    fact = [math.factorial(i) for i in range(k_clusters + 1)]
    fact_k = fact[k_clusters]
    ns = [p[0] for p in conv_pairs]
    diffs = [p[1] for p in conv_pairs]

    def _compositions(k: int, total: int):
        if k == 1:
            yield (total,)
            return
        for v in range(total + 1):
            for rest in _compositions(k - 1, total - v):
                yield (v,) + rest

    dist: list[tuple[float, int]] = []
    for weights in _compositions(k_clusters, k_clusters):
        denom_fact = 1
        tot_n = 0
        tot_d = 0
        for i, wi in enumerate(weights):
            if wi:
                denom_fact *= fact[wi]
                tot_n += wi * ns[i]
                tot_d += wi * diffs[i]
        dist.append((100.0 * tot_d / tot_n, fact_k // denom_fact))

    dist.sort(key=lambda x: x[0])
    total_w = sum(w for _, w in dist)
    lo_val = hi_val = dist[-1][0]
    cum = 0
    lo_found = False
    for val, w in dist:
        cum += w
        if not lo_found and cum >= 0.025 * total_w:
            lo_val = val
            lo_found = True
        if cum >= 0.975 * total_w:
            hi_val = val
            break
    return (round(lo_val, 2), round(hi_val, 2))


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

    def close(self, a: float, b: float, tol: float = 1e-3) -> bool:
        return math.isclose(a, b, abs_tol=tol)


def load_json(rel: str) -> dict:
    path = ROOT / rel
    if not path.exists():
        raise FileNotFoundError(rel)
    return json.loads(path.read_text(encoding="utf-8"))


def cited_keys(tex: str) -> set[str]:
    out: set[str] = set()
    for m in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        for k in m.split(","):
            out.add(k.strip())
    return out


def strip_tex_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())


def extract_env_text(tex: str, env: str) -> str:
    m = re.search(rf"\\begin\{{{re.escape(env)}\}}(.*?)\\end\{{{re.escape(env)}\}}", tex, re.S)
    return m.group(1) if m else ""


def extract_labeled_float(tex: str, label: str) -> str:
    pat = re.compile(
        r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}",
        re.S,
    )
    target = f"\\label{{{label}}}"
    for m in pat.finditer(tex):
        blk = m.group(0)
        if target in blk:
            return blk
    return ""


def exact_en_zh_sites(
    en_clean: str,
    zh_clean: str,
    token: str,
    expected_count: int,
    en_scopes: list[str] | None = None,
    zh_scopes: list[str] | None = None,
) -> bool:
    if en_clean.count(token) != expected_count or zh_clean.count(token) != expected_count:
        return False
    if en_scopes and not all(token in sc for sc in en_scopes):
        return False
    if zh_scopes and not all(token in sc for sc in zh_scopes):
        return False
    return True


def verify_pareto_traces_to_primary_ledgers(
    v: Verifier,
    pareto_rep: dict,
    *,
    lme_m_u: dict,
    lme_md: dict,
    lme_mi: dict,
    lp_u: dict,
    lp_mi: dict,
    det_480: dict,
    bw: dict,
    b10: dict,
    b10_fts: dict,
    aw_s2: dict,
    ch: dict,
) -> bool:
    """Re-derive and cross-verify pareto_cost_latency_report.json directly from committed primary ledgers."""
    # 1. LongMemEval-M holdout-120: uniform settled spend_ledger.by_phase_model / 120 across all 3 reports
    lme_sec = pareto_rep["longmemeval_m_holdout120"]
    n_lme = lme_sec["n_items"]
    if n_lme != 120:
        return False
    u_pm = lme_m_u["spend_ledger"]["by_phase_model"]
    d_pm = lme_md["spend_ledger"]["by_phase_model"]
    i_pm = lme_mi["spend_ledger"]["by_phase_model"]
    idx_lme = (
        d_pm["embed_units|openai/text-embedding-3-small"]["usd"]
        + d_pm["embed_questions|openai/text-embedding-3-small"]["usd"]
        + d_pm["probe_embeddings|openai/text-embedding-3-small"]["usd"]
    ) / n_lme
    ds_sec = lme_sec["deepseek_flash"]
    glm_sec = lme_sec["glm53_flash"]
    lme_ok = (
        ds_sec["flat_fts5_16k"]["index_usd"] == 0.0
        and v.close(ds_sec["flat_fts5_16k"]["query_usd"], u_pm["holdout120_flat_m0_fts5_16k_ds|catsco/deepseek-flash"][1] / n_lme, 1e-6)
        and v.close(ds_sec["flat_fts5_16k"]["total_e2e_usd"], ds_sec["flat_fts5_16k"]["query_usd"], 1e-6)
        and v.close(ds_sec["oneshot_dense_hybrid_m0_16k"]["index_usd"], idx_lme, 1e-6)
        and v.close(ds_sec["oneshot_dense_hybrid_m0_16k"]["query_usd"], d_pm["reader_ds|catsco/deepseek-flash"]["usd"] / n_lme, 1e-6)
        and v.close(
            ds_sec["oneshot_dense_hybrid_m0_16k"]["total_e2e_usd"],
            ds_sec["oneshot_dense_hybrid_m0_16k"]["index_usd"] + ds_sec["oneshot_dense_hybrid_m0_16k"]["query_usd"],
            1e-6,
        )
        and v.close(ds_sec["iter_dense_agentic_m0"]["index_usd"], idx_lme, 1e-6)
        and v.close(
            ds_sec["iter_dense_agentic_m0"]["query_usd"],
            (i_pm["reader_iter_ds|catsco/deepseek-flash"]["usd"] + i_pm["embed_query_ds|openai/text-embedding-3-small"]["usd"]) / n_lme,
            1e-6,
        )
        and v.close(
            ds_sec["iter_dense_agentic_m0"]["dedup_trajectory_query_usd"],
            lme_mi["deepseek_flash"]["holdout_120"]["pareto_telemetry"]["total_query_usd_per_item"],
            1e-6,
        )
        and v.close(
            ds_sec["iter_dense_agentic_m0"]["total_e2e_usd"],
            ds_sec["iter_dense_agentic_m0"]["index_usd"] + ds_sec["iter_dense_agentic_m0"]["query_usd"],
            1e-6,
        )
        and ds_sec["smash_d_det_loop"]["index_usd"] == 0.0
        and v.close(ds_sec["smash_d_det_loop"]["query_usd"], u_pm["holdout120_smash_pull_ds|catsco/deepseek-flash"][1] / n_lme, 1e-6)
        and v.close(ds_sec["smash_d_det_loop"]["total_e2e_usd"], ds_sec["smash_d_det_loop"]["query_usd"], 1e-6)
        and ds_sec["smash_d_det_plus_branch"]["index_usd"] == 0.0
        and v.close(
            ds_sec["smash_d_det_plus_branch"]["query_usd"],
            (
                u_pm["holdout120_smash_pull_ds|catsco/deepseek-flash"][1]
                + u_pm["holdout120_smash_pull_watchdog_ds|catsco/deepseek-flash"][1]
            )
            / n_lme,
            1e-6,
        )
        and v.close(ds_sec["smash_d_det_plus_branch"]["total_e2e_usd"], ds_sec["smash_d_det_plus_branch"]["query_usd"], 1e-6)
        and glm_sec["flat_fts5_16k"]["index_usd"] == 0.0
        and v.close(glm_sec["flat_fts5_16k"]["query_usd"], u_pm["holdout120_flat_m0_fts5_16k_glm|zai/glm-5.3-flash"][1] / n_lme, 1e-6)
        and v.close(glm_sec["oneshot_dense_hybrid_m0_16k"]["index_usd"], idx_lme, 1e-6)
        and v.close(glm_sec["oneshot_dense_hybrid_m0_16k"]["query_usd"], d_pm["reader_glm|zai/glm-5.3-flash"]["usd"] / n_lme, 1e-6)
        and v.close(
            glm_sec["oneshot_dense_hybrid_m0_16k"]["total_e2e_usd"],
            glm_sec["oneshot_dense_hybrid_m0_16k"]["index_usd"] + glm_sec["oneshot_dense_hybrid_m0_16k"]["query_usd"],
            1e-6,
        )
        and v.close(glm_sec["iter_dense_agentic_m0"]["index_usd"], idx_lme, 1e-6)
        and v.close(
            glm_sec["iter_dense_agentic_m0"]["query_usd"],
            (i_pm["reader_iter_glm|zai/glm-5.3-flash"]["usd"] + i_pm["embed_query_glm|openai/text-embedding-3-small"]["usd"]) / n_lme,
            1e-6,
        )
        and v.close(
            glm_sec["iter_dense_agentic_m0"]["total_e2e_usd"],
            glm_sec["iter_dense_agentic_m0"]["index_usd"] + glm_sec["iter_dense_agentic_m0"]["query_usd"],
            1e-6,
        )
        and glm_sec["smash_d_det_loop"]["index_usd"] == 0.0
        and v.close(glm_sec["smash_d_det_loop"]["query_usd"], u_pm["holdout120_smash_pull_glm|zai/glm-5.3-flash"][1] / n_lme, 1e-6)
        and glm_sec["smash_d_det_plus_branch"]["index_usd"] == 0.0
        and v.close(
            glm_sec["smash_d_det_plus_branch"]["query_usd"],
            (
                u_pm["holdout120_smash_pull_glm|zai/glm-5.3-flash"][1]
                + u_pm["holdout120_smash_pull_watchdog_glm|zai/glm-5.3-flash"][1]
            )
            / n_lme,
            1e-6,
        )
    )

    # 2. LoCoMo-Plus full-401, non-dev 361 & GLM heldout-80
    lp_sec = pareto_rep["locomo_plus_full401"]
    lp_ds = lp_sec["deepseek_flash"]
    lp_glm = lp_sec["glm53_flash_heldout80"]
    lp_361_sec = pareto_rep["locomo_plus_nondev361"]
    lp_361_ds = lp_361_sec["deepseek_flash"]
    lp_idx = lp_mi["embedding_index_telemetry"]["index_embed_usd_total"] / 401.0
    lp_f401_p = lp_mi["deepseek_flash"]["full401"]["paired_comparisons"]["smash_pull_vs_iter_dense_m0"]
    lp_dev40_p = lp_mi["deepseek_flash"]["dev40"]["paired_comparisons"]["smash_pull_vs_iter_dense_m0"]
    lp_ok = (
        v.close(lp_ds["flat_fts5_8k"]["total_e2e_usd"], lp_u["deepseek_flash"]["all401"]["flat_m0_fts5_8k"]["usd_gen"] / 401.0, 2e-6)
        and v.close(lp_ds["smash_d_det_loop"]["total_e2e_usd"], lp_u["deepseek_flash"]["all401"]["smash_pull"]["usd_gen"] / 401.0, 2e-6)
        and v.close(
            lp_ds["smash_d_det_plus_branch"]["total_e2e_usd"],
            lp_u["deepseek_flash"]["all401"]["smash_pull_watchdog"]["usd_gen"] / 401.0,
            4e-6,
        )
        and v.close(lp_ds["iter_dense_agentic_m0"]["index_usd"], lp_idx, 1e-6)
        and v.close(
            lp_ds["iter_dense_agentic_m0"]["query_usd"],
            lp_mi["pareto_telemetry_headline"]["deepseek_flash_full401"]["total_query_usd_per_item"],
            1e-6,
        )
        and v.close(
            lp_ds["iter_dense_agentic_m0"]["total_e2e_usd"],
            lp_ds["iter_dense_agentic_m0"]["index_usd"] + lp_ds["iter_dense_agentic_m0"]["query_usd"],
            1e-6,
        )
        and lp_361_sec["n_items"] == 361
        and v.close(lp_361_ds["smash_d_det_loop"]["accuracy_pct"], (lp_f401_p["a_correct"] - lp_dev40_p["a_correct"]) / 361.0 * 100.0, 0.01)
        and v.close(lp_361_ds["iter_dense_agentic_m0"]["accuracy_pct"], (lp_f401_p["b_correct"] - lp_dev40_p["b_correct"]) / 361.0 * 100.0, 0.01)
        and v.close(
            lp_361_ds["flat_fts5_8k"]["accuracy_pct"],
            (lp_u["deepseek_flash"]["test281"]["flat_m0_fts5_8k"]["correct"] + lp_u["deepseek_flash"]["heldout80"]["flat_m0_fts5_8k"]["correct"]) / 361.0 * 100.0,
            0.01,
        )
        and v.close(
            lp_361_ds["smash_d_det_plus_branch"]["accuracy_pct"],
            (lp_u["deepseek_flash"]["test281"]["smash_pull_watchdog"]["correct"] + lp_u["deepseek_flash"]["heldout80"]["smash_pull_watchdog"]["correct"]) / 361.0 * 100.0,
            0.01,
        )
        and v.close(lp_361_ds["iter_dense_agentic_m0"]["index_usd"] + lp_361_ds["iter_dense_agentic_m0"]["query_usd"], lp_361_ds["iter_dense_agentic_m0"]["total_e2e_usd"], 1e-6)
        and v.close(lp_glm["flat_fts5_8k"]["total_e2e_usd"], lp_u["glm_5_3_flash"]["heldout80"]["flat_m0_fts5_8k"]["usd_gen"] / 80.0, 2e-6)
        and v.close(
            lp_glm["smash_d_det_plus_branch"]["total_e2e_usd"],
            lp_u["glm_5_3_flash"]["heldout80"]["smash_pull_watchdog"]["usd_gen"] / 80.0,
            2e-6,
        )
        and v.close(
            lp_glm["iter_dense_agentic_m0"]["total_e2e_usd"],
            lp_idx + lp_mi["pareto_telemetry_headline"]["glm_5_3_flash_heldout80"]["total_query_usd_per_item"],
            2e-6,
        )
    )

    # 3. BEAM pooled-480, BEAM-1M (200p), and BEAM-10M (200p)
    bm_sec = pareto_rep["beam_pooled_480_and_1m_200"]
    p480 = bm_sec["pooled_480"]
    b1m = bm_sec["beam_1m_200"]
    b10_sec = bm_sec["beam_10m_full200"]
    lw = det_480["spend_reconciliation"]["llm_diary_write_spend_by_scale"]
    ds_price = pareto_rep["pricing_per_1m_tokens_usd"]["catsco/deepseek-flash"]
    lw_rate_ok = all(
        v.close(
            ((lw[sc]["prompt_tokens"] - lw[sc]["cached_tokens"]) * ds_price["input_uncached"]
             + lw[sc]["cached_tokens"] * ds_price["cache_read"]
             + lw[sc]["completion_tokens"] * ds_price["output"])
            / 1e6,
            lw[sc]["write_usd_total"],
            1e-5,
        )
        and v.close(lw[sc]["write_cost_per_conv_usd"], lw[sc]["write_usd_total"] / lw[sc]["n_conversations"], 1e-6)
        and v.close(lw[sc]["write_usd_per_probe_k20"], lw[sc]["write_usd_total"] / lw[sc]["n_probes"], 1e-6)
        for sc in ("100k", "500k", "1m", "pooled_480")
    ) and v.close(
        sum(lw[sc]["write_usd_total"] for sc in ("100k", "500k", "1m")),
        lw["pooled_480"]["write_usd_total"],
        1e-5,
    )
    det_br_480 = sum(
        det_480["spend_reconciliation"]["by_scale"][sc]["by_phase_model"][f"det480_branch_{sc}|zai/glm-5.3-flash"]["usd"]
        for sc in ("100k", "500k", "1m")
    )
    det_br_1m = det_480["spend_reconciliation"]["by_scale"]["1m"]["by_phase_model"]["det480_branch_1m|zai/glm-5.3-flash"]["usd"]
    llm_br_480 = sum(bw["spend_and_ledger_reconciliation"]["by_phase_settled_usd"][f"virgin_wd_{sc}"] for sc in ("100k", "500k", "1m"))
    llm_br_1m = bw["spend_and_ledger_reconciliation"]["by_phase_settled_usd"]["virgin_wd_1m"]
    bm_ok = (
        lw_rate_ok
        and det_480["virgin_by_scale"]["1m"]["arms"]["ref_llm_diary_loop_glm"]["write_cost_per_conv_usd"] == lw["1m"]["write_cost_per_conv_usd"]
        and det_480["virgin_480_pooled"]["arms"]["ref_llm_diary_loop_glm"]["write_cost_per_conv_usd"] == lw["pooled_480"]["write_cost_per_conv_usd"]
        and v.close(
            p480["multi_step_m0_fts5"]["query_usd_per_probe"],
            det_480["virgin_480_pooled"]["arms"]["m0_fts5_pull_glm"]["telemetry"]["reader_usd_total"] / 480.0,
            2e-6,
        )
        and v.close(
            p480["smash_d_det_zero_write"]["query_usd_per_probe"],
            (det_480["virgin_480_pooled"]["arms"]["smash_det_loop_glm"]["telemetry"]["reader_usd_total"] + det_br_480) / 480.0,
            2e-6,
        )
        and v.close(p480["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_conv"], lw["pooled_480"]["write_cost_per_conv_usd"], 1e-6)
        and v.close(p480["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_probe"], lw["pooled_480"]["write_usd_per_probe_k20"], 1e-6)
        and v.close(
            p480["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"],
            (det_480["virgin_480_pooled"]["arms"]["ref_llm_diary_loop_glm"]["telemetry"]["reader_usd_total"] + llm_br_480) / 480.0,
            2e-6,
        )
        and v.close(
            p480["paid_llm_diary_d_llm_plus_branch"]["total_e2e_usd_per_probe"],
            p480["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_probe"] + p480["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"],
            1e-6,
        )
        and v.close(
            b1m["multi_step_m0_fts5"]["query_usd_per_probe"],
            det_480["virgin_by_scale"]["1m"]["arms"]["m0_fts5_pull_glm"]["telemetry"]["reader_usd_total"] / 200.0,
            2e-6,
        )
        and v.close(
            b1m["smash_d_det_zero_write"]["query_usd_per_probe"],
            (det_480["virgin_by_scale"]["1m"]["arms"]["smash_det_loop_glm"]["telemetry"]["reader_usd_total"] + det_br_1m) / 200.0,
            2e-6,
        )
        and v.close(b1m["smash_d_det_zero_write"]["total_e2e_usd_per_probe"], b1m["smash_d_det_zero_write"]["query_usd_per_probe"], 1e-6)
        and v.close(b1m["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_conv"], lw["1m"]["write_cost_per_conv_usd"], 1e-6)
        and v.close(b1m["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_probe"], lw["1m"]["write_usd_per_probe_k20"], 1e-6)
        and v.close(
            b1m["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"],
            (det_480["virgin_by_scale"]["1m"]["arms"]["ref_llm_diary_loop_glm"]["telemetry"]["reader_usd_total"] + llm_br_1m) / 200.0,
            2e-6,
        )
        and v.close(
            b1m["paid_llm_diary_d_llm_plus_branch"]["total_e2e_usd_per_probe"],
            b1m["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_probe"] + b1m["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"],
            1e-6,
        )
        and v.close(
            b10_sec["multi_step_m0_fts5"]["total_e2e_usd_per_probe"],
            b10_fts["full_200"]["telemetry"]["m0_fts5_pull"]["reader_usd"] / 200.0,
            2e-6,
        )
        and (
            b10["full_200"]["telemetry"]["reader_usd"] / 200.0
            <= b10_sec["smash_d_det_plus_branch"]["total_e2e_usd_per_probe"]
            <= (
                b10["full_200"]["telemetry"]["reader_usd"]
                + b10["spend_and_ledger_reconciliation"]["by_phase_settled_usd"]["dev_40_wd"]
                + b10["spend_and_ledger_reconciliation"]["by_phase_settled_usd"]["heldout_160_wd"]
            )
            / 200.0
        )
    )

    # 4. AppWorld TC-417 & Compacted-SWE-100
    aw_sec = pareto_rep["appworld_tc_417_and_compacted_swe_100"]["appworld_tc_417"]
    swe_sec = pareto_rep["appworld_tc_417_and_compacted_swe_100"]["compacted_swe_100"]
    aw_tc = aw_s2["splits"]["tc"]
    aw_led = aw_s2["ledger"]["by_exp_or_phase"]
    ch_arms = ch["heldout_50_pooled_both_models_100"]["arms"]
    aw_swe_ok = (
        v.close(aw_sec["no_mem_rep1"]["total_e2e_usd"], aw_tc["nomem"]["usd_agent_read"] / 417.0, 2e-6)
        and v.close(aw_sec["online_bm25_dense"]["write_usd"], aw_led["s2_bm25_online_tc"]["usd_write"] / 417.0, 2e-6)
        and v.close(
            aw_sec["online_bm25_dense"]["total_e2e_usd"],
            (aw_tc["bm25_online"]["usd_agent_read"] + aw_led["s2_bm25_online_tc"]["usd_write"]) / 417.0,
            2e-6,
        )
        and v.close(aw_sec["online_wikitrace"]["write_usd"], aw_led["s2_wikitrace_online_tc"]["usd_write"] / 417.0, 2e-6)
        and v.close(
            aw_sec["online_wikitrace"]["total_e2e_usd"],
            (aw_tc["wikitrace_online"]["usd_agent_read"] + aw_led["s2_wikitrace_online_tc"]["usd_write"]) / 417.0,
            2e-6,
        )
        and v.close(aw_sec["smash_exec_zero_write"]["total_e2e_usd"], aw_tc["pledgemem_online"]["usd_agent_read"] / 417.0, 2e-6)
        and v.close(swe_sec["compaction_summary"]["total_e2e_usd"], ch_arms["arm0_summary"]["total_cost_usd"] / 100.0, 2e-6)
        and v.close(swe_sec["unisolated_window"]["total_e2e_usd"], ch_arms["arm1_unisolated_window"]["total_cost_usd"] / 100.0, 2e-6)
        and v.close(swe_sec["in_loop_multi_turn"]["total_e2e_usd"], ch_arms["arm2_lexical_pull"]["total_cost_usd"] / 100.0, 2e-6)
        and v.close(swe_sec["smash_e_plus_branch"]["total_e2e_usd"], ch_arms["arm3_smash_hypergraph_contrastive"]["total_cost_usd"] / 100.0, 2e-6)
    )
    return bool(lme_ok and lp_ok and bm_ok and aw_swe_ok)


def main() -> int:
    v = Verifier()

    # 1. Manuscript hygiene & EN/ZH symmetry
    en_tex = (ROOT / "paper/smash.tex").read_text(encoding="utf-8")
    zh_tex = (ROOT / "paper/smash_zh.tex").read_text(encoding="utf-8")
    en_clean = strip_tex_comments(en_tex)
    zh_clean = strip_tex_comments(zh_tex)
    en_abs_raw = extract_env_text(en_clean, "abstract")
    zh_abs_raw = extract_env_text(zh_clean, "abstract")
    en_tab_claims = extract_labeled_float(en_clean, "tab:claims_status")
    zh_tab_claims = extract_labeled_float(zh_clean, "tab:claims_status")
    en_tab_index = extract_labeled_float(en_clean, "tab:index_summary")
    zh_tab_index = extract_labeled_float(zh_clean, "tab:index_summary")
    en_tab_exec = extract_labeled_float(en_clean, "tab:exec_hypergraph")
    zh_tab_exec = extract_labeled_float(zh_clean, "tab:exec_hypergraph")
    en_tab_qa = extract_labeled_float(en_clean, "tab:unified_qa_suite")
    zh_tab_qa = extract_labeled_float(zh_clean, "tab:unified_qa_suite")
    en_tab_enforce = extract_labeled_float(en_clean, "tab:enforcement")
    zh_tab_enforce = extract_labeled_float(zh_clean, "tab:enforcement")
    en_tab_cost = extract_labeled_float(en_clean, "tab:cost_matrix")
    zh_tab_cost = extract_labeled_float(zh_clean, "tab:cost_matrix")
    en_tab_lean = extract_labeled_float(en_clean, "tab:lean_summary")
    zh_tab_lean = extract_labeled_float(zh_clean, "tab:lean_summary")
    en_tab_cl = extract_labeled_float(en_clean, "tab:cl_bench")
    zh_tab_cl = extract_labeled_float(zh_clean, "tab:cl_bench")
    en_tab_qa_ci = extract_labeled_float(en_clean, "tab:qa_ci_breakdown")
    zh_tab_qa_ci = extract_labeled_float(zh_clean, "tab:qa_ci_breakdown")
    en_fig_pareto = extract_labeled_float(en_clean, "fig:pareto_cost_latency")
    zh_fig_pareto = extract_labeled_float(zh_clean, "fig:pareto_cost_latency")
    bib_tex = (ROOT / "paper/references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_tex))

    v.check("hygiene:no_pending_macro_en", "\\pending" not in en_tex and "PENDING EXPERIMENT" not in en_tex)
    v.check("hygiene:no_pending_macro_zh", "\\pending" not in zh_tex and "待补实验" not in zh_tex)
    v.check(
        "hygiene:no_markdown_backticks_en_zh",
        re.search(r"(?<!`)`[^`'\n]+`", en_tex) is None and re.search(r"(?<!`)`[^`'\n]+`", zh_tex) is None,
    )
    en_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", en_tex, re.S)
    en_abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", en_abs.group(1) if en_abs else "")
    en_abs_clean = re.sub(r"\\[a-zA-Z]+|[$%{}]", " ", en_abs_clean)
    en_abs_words = len(en_abs_clean.split())
    arxiv_abs_path = ROOT / "paper/arxiv_abstract.txt"
    arxiv_abs_txt = arxiv_abs_path.read_text(encoding="utf-8").strip() if arxiv_abs_path.exists() else ""
    forbidden_arxiv_macros = ("\\sysname", "\\Mgraph", "\\Egraph", "\\Dgraph", "\\Hgraph", "\\Cl", "\\textbf", "\\texttt", "\\%", "\\,")
    required_arxiv_tokens = ("88.45%", "50.73%", "75.67%", "40.00%", "89.5%/80.6%", "84.17%", "80.00%", "1.49x", "5.7x", "78.12%", "73.68%", "1.06x", "+9.32 pp", "47.39%", "11/48-14/48", "0/48", "88/96")
    v.check(
        "hygiene:abstract_under_250_words_en",
        120 <= en_abs_words <= 240
        and 800 <= len(arxiv_abs_txt) <= 1920
        and all(m not in arxiv_abs_txt for m in forbidden_arxiv_macros)
        and all(t in arxiv_abs_txt for t in required_arxiv_tokens),
        f"words={en_abs_words}, arxiv_chars={len(arxiv_abs_txt)}",
    )
    v.check(
        "hygiene:litmus_and_codesign_framing_en_zh",
        "litmus tests" in en_abs_raw
        and "机制试金石" in zh_abs_raw
        and "co-design bias" in en_clean
        and "同源偏置" in zh_clean
        and "comprehension ceiling" in en_clean
        and "理解上限" in zh_clean
        and "2/48" not in en_abs_raw
        and "2/48" not in zh_abs_raw
        and all(
            leaked not in en_clean and leaked not in zh_clean
            for leaked in [
                "task\\_slot",
                "task\\_auth",
                "closure\\_aware\\_dual",
                "g\\_dep",
                "iter\\_dense\\_m0",
                "four-graph",
                "四图",
                "rep1",
                "rep2",
                "\\texttt{d3}",
                "answer-mismatch",
                "SPINE FRAME",
                "\\texttt{IF}",
                "pm\\_hg\\_",
                "depends\\_on\\_slot",
            ]
        ),
    )
    v.check(
        "hygiene:authors_en",
        all(a in en_tex for a in ["Yi Lin", "Guanye Li", "Hanyuan Zhu", "Kuai Fang", "GauzMem", "Sun Yat-sen University"]),
    )
    v.check(
        "hygiene:authors_zh",
        all(a in zh_tex for a in ["林益", "李冠烨", "朱汉元", "方快", "GauzMem", "中山大学"]),
    )
    v.check(
        "hygiene:arxiv_public_anonymous_false_en_zh",
        re.search(r"^\s*\\anonymousfalse\b", en_tex, re.M) is not None
        and re.search(r"^\s*\\anonymousfalse\b", zh_tex, re.M) is not None,
    )
    v.check(
        "hygiene:hypergraph_model_en_zh",
        "\\Hgraph" in en_tex
        and "\\Hgraph" in zh_tex
        and "SMASH: Structured Memory from Agent Session Hypergraphs" in en_tex
        and "SMASH: Structured Memory from Agent Session Hypergraphs" in zh_tex,
    )
    c_en, c_zh = cited_keys(en_tex), cited_keys(zh_tex)
    v.check("hygiene:citations_in_bib", (c_en | c_zh).issubset(bib_keys), str((c_en | c_zh) - bib_keys))
    v.check("hygiene:en_zh_citation_parity", c_en == c_zh, f"diff={c_en ^ c_zh}")
    v.check(
        "hygiene:core_benchmarks_cited",
        {
            "yao2023react",
            "trivedi2024appworld",
            "zhu2026swectx",
            "tavakoli2026beam",
            "maharana2024locomo",
            "wu2025longmemeval",
            "locomoplus2026",
            "jung2026meme",
            "chao2026stale",
        }.issubset(c_en),
    )

    go_main = ROOT / "experiments/beam-unified/cmd/catslog-graph/main.go"
    v.check(
        "hygiene:frozen_go_hypergraph_cli_sha256",
        go_main.exists() and hashlib.sha256(go_main.read_bytes()).hexdigest() == GO_MAIN_SHA,
    )

    # 2. Pillar 1: Real session hypergraph geometry & non-substitutive construction
    geom = load_json("paper/reproducibility/session_geometry_1469.json")
    v.check("geom1469:sessions_and_steps", geom["sessions"] == 1469 and geom["tool_steps"] == 296953)
    v.check("geom1469:parallel_pct", geom["parallel_steps"] == 34144 and v.close(geom["parallel_step_pct"], 11.5, 0.05))
    v.check("geom1469:pairing_pct", v.close(geom["pairing_pct"], 98.5, 0.05))
    v.check(
        "geom1469:compactions",
        geom["sessions_with_compaction"] == 309
        and v.close(geom["sessions_with_compaction_pct"], 21.0, 0.05)
        and geom["compactions"] == 1195
        and geom["sessions_with_tree_fork"] == 125,
    )

    c1 = load_json("experiments/cleaning-ablation/reports/locomo_lme_noregression.json")
    p_ds = c1["paired_ds"]
    v.check(
        "construct_neg:write_time_chat_filter_locomo",
        p_ds["n_paired"] == 297
        and p_ds["A0_correct"] == 242
        and p_ds["A1_correct"] == 178
        and p_ds["net_A1_minus_A0"] == -64
        and exact_en_zh_sites(en_clean, zh_clean, "59.9", 2, [en_tab_index], [zh_tab_index])
        and all(tok in en_tex and tok in zh_tex for tok in ["81.5", "297"]),
    )

    s1_beam = load_json("experiments/cleaning-ablation/reports/stage1.json")
    s2_beam = load_json("experiments/cleaning-ablation/reports/stage2.json")
    v.check("construct_neg:beam_cleaning_net0", s1_beam["paired_ds"]["A1_vs_A0_T"]["net"] == 0)
    v.check("construct_neg:beam_delta_zero_contradicts", "contradicts" not in s2_beam["delta_write_health"]["relation_kinds_accepted"])

    sho = load_json("experiments/slot-edges/reports/heldout.json")
    v.check(
        "slot_edges_heldout:unseen_domains_and_alias_guardrail",
        sho["frozen_pins_verified"] is True
        and sho["authoring"]["unmarked_paraphrase"]["corrects_recall"] == [36, 36]
        and sho["authoring"]["unmarked_paraphrase"]["requires_recall"] == [24, 24]
        and sho["authoring"]["stale_echo"]["stale_echo_wrong_corrects_scenarios"] == [0, 24]
        and sho["authoring"]["forged_and_unregistered_alias"]["clause_local_guardrail"]["hijack_edges"] == 0
        and sho["downstream_48_cells"]["counts"]["slot"]["U"] == 0
        and exact_en_zh_sites(en_clean, zh_clean, "36/36", 3, [en_tab_claims, en_tab_index], [zh_tab_claims, zh_tab_index])
        and all(tok in en_tex and tok in zh_tex for tok in ["24/24", "0/24", "0/48"]),
    )

    pt40 = load_json("artifacts/icml-abc/phase-transition/analysis_phase_transition.json")
    cg1 = load_json("artifacts/icml-abc/corrects-gate-v1/analysis_corrects_gate_v1.json")
    g24 = load_json("artifacts/icml-abc/gate-generalization-24/analysis_gate_gen24.json")
    v.check(
        "ticket_dag_and_gate_gen24:phase_transition_and_cross_domain",
        pt40["n_cases"] == 40
        and pt40["end_to_end"]["deepseek/deepseek-flash|8192|closure_app2_hardened"]["ALL"]["task_success"]["k"] == 39
        and cg1["edge_audit_verdicts"]["pt40_fp_reject"] == 62
        and v.close(g24["stage1_edge_authoring"]["author_plus_verifier_gated"]["strict_micro_all24"]["F1"], 0.7521, 1e-3)
        and all(tok in en_tex and tok in zh_tex for tok in ["Ticket-DAG-40", "Cross-Domain-24", "0.830", "0.752"]),
    )

    # 3. Pillar 2: Execution Hypergraph E (Compacted-SWE & AppWorld)
    chg = load_json("experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json")
    chg_ho = chg["heldout_50_pooled_both_models_100"]
    v.check(
        "compacted_swe:real_pr_hypergraph_and_heldout_100",
        chg["dataset_summary"]["total_pairs"] == 60
        and chg["dataset_summary"]["heldout_pairs"] == 50
        and chg["dataset_summary"]["zero_leakage_pass"] is True
        and chg["hypergraph_structural_verification"]["cross_compaction_checkpoint_recall"] == "60/60"
        and chg["hypergraph_structural_verification"]["post_compaction_window_direct_recall"] == "0/60"
        and chg["hypergraph_structural_verification"]["parallel_sibling_false_inclusions"] == "0/60"
        and chg_ho["complete_pair_model_units"] == 100
        and v.close(chg_ho["arms"]["arm3_smash_hypergraph_contrastive"]["file_f1_pct"], 63.59, 0.01)
        and v.close(chg_ho["arms"]["arm3_smash_hypergraph_contrastive"]["combined_loc_f1_pct"], 49.28, 0.01)
        and v.close(chg_ho["arms"]["arm0_summary"]["combined_loc_f1_pct"], 39.96, 0.01)
        and v.close(chg_ho["paired_comparisons"]["arm3_vs_arm0_summary"]["strict_clean_pass_mcnemar_p"], 0.0347, 1e-4)
        and chg_ho["arms"]["arm3_smash_hypergraph_contrastive"]["card_telemetry"]["all_quotes_verified"] is True
        and v.close(chg["heldout_50_by_model"]["zai/glm-5.3-flash"]["arms"]["arm1_unisolated_window"]["file_f1_pct"], 60.28, 0.01)
        and v.close(chg["heldout_50_by_model"]["zai/glm-5.3-flash"]["arms"]["arm3_smash_hypergraph_contrastive"]["file_f1_pct"], 66.87, 0.01)
        and v.close(chg["heldout_50_by_model"]["zai/glm-5.3-flash"]["arms"]["arm1_unisolated_window"]["strict_clean_pass_pct"], 54.0, 0.01)
        and v.close(chg["heldout_50_by_model"]["zai/glm-5.3-flash"]["arms"]["arm3_smash_hypergraph_contrastive"]["strict_clean_pass_pct"], 62.0, 0.01)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["Compacted-SWE", "60/60", "63.59", "49.28", "39.96", "0.0347", "60.3$\\to$\\textbf{66.9}", "54$\\to$\\textbf{62\\%}", "0$\\to$\\textbf{60/60}"]
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"+{chg_ho['arms']['arm3_smash_hypergraph_contrastive']['combined_loc_f1_pct'] - chg_ho['arms']['arm0_summary']['combined_loc_f1_pct']:.2f}",
            5,
            [en_abs_raw, en_tab_claims],
            [zh_abs_raw, zh_tab_claims],
        )
        and exact_en_zh_sites(en_clean, zh_clean, f"{chg_ho['arms']['arm3_smash_hypergraph_contrastive']['file_f1_pct']:.2f}", 3, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, f"{chg_ho['arms']['arm3_smash_hypergraph_contrastive']['combined_loc_f1_pct']:.2f}", 5, [en_tab_claims, en_tab_exec], [zh_tab_claims, zh_tab_exec])
        and all(tok in en_tex and tok in zh_tex for tok in ["-5.95", "+4.79"]),
    )

    stress = load_json("experiments/appworld-stage1/reports/stage1b_stress_test.json")
    v.check(
        "appworld:drift_stress_100pct",
        stress["n_edges"] == 2716
        and stress["v2"]["n_withheld"] == 1740
        and stress["v2"]["n_drifted_cases"] == 1740
        and stress["v2"]["drifted_edge_withholding_rate"] == 1.0
        and all(tok in en_tex and tok in zh_tex for tok in ["1,740/1,740", "1,460"]),
    )

    s2 = load_json("experiments/appworld-stage1/reports/stage2_summary.json")
    tc = s2["splits"]["tc"]
    tn = s2["splits"]["tn"]
    v.check("appworld_s2:tc_nomem", tc["nomem"]["TGC"] == 83.7 and tc["nomem"]["SGC"] == 69.1)
    v.check("appworld_s2:tc_bm25", tc["bm25_online"]["TGC"] == 84.2 and tc["bm25_online"]["SGC"] == 69.8)
    v.check("appworld_s2:tc_wikitrace", tc["wikitrace_online"]["TGC"] == 82.2 and tc["wikitrace_online"]["SGC"] == 68.3)
    v.check(
        "appworld_s2:tc_smash_exec",
        tc["pledgemem_online"]["TGC"] == 89.5
        and tc["pledgemem_online"]["SGC"] == 80.6
        and exact_en_zh_sites(en_clean, zh_clean, f"{tc['pledgemem_online']['TGC']:.1f}", 8, [en_abs_raw, en_tab_claims, en_tab_exec], [zh_abs_raw, zh_tab_claims, zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, f"{tc['pledgemem_online']['SGC']:.1f}", 6, [en_abs_raw, en_tab_claims, en_tab_exec], [zh_abs_raw, zh_tab_claims, zh_tab_exec]),
    )
    v.check("appworld_s2:tn_smash_exec", tn["pledgemem_online"]["TGC"] == 92.3 and tn["pledgemem_online"]["SGC"] == 87.5)
    v.check("appworld_s2:combined_585", s2["combined_585"]["pledgemem_online"]["TGC"] == 90.3)
    v.check(
        "appworld_s2:primary_mcnemar",
        s2["primary"]["wins"] == 37 and s2["primary"]["losses"] == 13 and v.close(s2["primary"]["p"], 0.000936, 1e-5),
    )
    sec_fam = s2["holm"]["secondary_family"]
    v.check(
        "appworld_s2:holm_secondary",
        v.close(sec_fam["tc:pledgemem_online_vs_wikitrace_online"]["p_holm"], 0.00073, 1e-5)
        and v.close(sec_fam["tc:pledgemem_online_vs_bm25_online"]["p_holm"], 0.01477, 5e-4),
    )
    attr_det = s2["attribution"]["tc:pledgemem_online_vs_nomem"]
    attr_bm25 = s2["attribution"]["tc:bm25_online_vs_nomem"]
    attr_wiki = s2["attribution"]["tc:wikitrace_online_vs_nomem"]
    v.check(
        "appworld_s2:honest_attribution",
        attr_det["wins_by_nomem_failure"]["answer_mismatch"] == 16
        and attr_det["losses_by_arm_failure"]["answer_mismatch"] == 1
        and attr_det["execution_only"]["wins"] == 21
        and attr_det["execution_only"]["losses"] == 12
        and v.close(attr_det["execution_only"]["p"], 0.16, 0.01)
        and attr_bm25["execution_only"]["wins"] == 15
        and attr_bm25["execution_only"]["losses"] == 22
        and attr_wiki["wins_by_nomem_failure"]["answer_mismatch"] == 12
        and attr_wiki["losses_by_arm_failure"]["answer_mismatch"] == 10
        and attr_wiki["execution_only"]["wins"] == 14
        and attr_wiki["execution_only"]["losses"] == 22
        and all(tok in en_clean and tok in zh_clean for tok in ["15W/22L", "14W/22L", "21W/12L", "16W/1L", "12W/10L"]),
    )
    v.check(
        "appworld_s2:rep2_noise_floor",
        tc["nomem_rep2"]["TGC"] == 84.2
        and tc["nomem_rep2"]["SGC"] == 69.8
        and s2["noise_floor"]["tc"]["flips"] == 54
        and "Run~2" in en_tex
        and "第 2 次运行" in zh_tex
        and all(tok in en_tex and tok in zh_tex for tok in ["84.2/69.8", "0.48", "+5.8"]),
    )

    aw_glm = load_json("experiments/appworld-stage2/reports/glm_tc139_cross_family_summary.json")
    glm_arms = aw_glm["glm_5_3_flash"]["arms"]
    glm_pair = aw_glm["glm_5_3_flash"]["paired_smash_exec_vs_nomem"]
    ds_slice_pair = aw_glm["deepseek_v4_1_flash_same_slice"]["paired_smash_exec_vs_nomem"]
    v.check(
        "appworld_s2:glm_tc139_cross_family",
        aw_glm["schema_version"] == "smash.glm_cross_family_summary.v2"
        and aw_glm["slice"]["n_tasks"] == 139
        and aw_glm["slice"]["n_complete_scenarios"] == 46
        and aw_glm["budget_and_ledger"]["write_side_llm_usd"] == 0.0
        and aw_glm["budget_and_ledger"]["within_hard_cap"] is True
        and v.close(glm_arms["nomem"]["TGC"], 82.01, 0.02)
        and v.close(glm_arms["nomem"]["SGC"], 60.87, 0.02)
        and v.close(glm_arms["pledgemem_online"]["TGC"], 92.81, 0.02)
        and v.close(glm_arms["pledgemem_online"]["SGC"], 82.61, 0.02)
        and glm_arms["nomem"]["diagnostics"]["answer_mismatch"] == 14
        and glm_arms["pledgemem_online"]["diagnostics"]["answer_mismatch"] == 0
        and glm_pair["wins"] == 19
        and glm_pair["losses"] == 4
        and v.close(glm_pair["mcnemar_p_two_sided"], 0.002599, 1e-5)
        and glm_pair["scenarios_complete"]["wins"] == 12
        and glm_pair["scenarios_complete"]["losses"] == 2
        and v.close(glm_pair["scenarios_complete"]["mcnemar_p_two_sided"], 0.012939, 1e-5)
        and ds_slice_pair["wins"] == 16
        and ds_slice_pair["losses"] == 1
        and v.close(ds_slice_pair["mcnemar_p_two_sided"], 0.000275, 1e-5)
        and exact_en_zh_sites(en_clean, zh_clean, f"{glm_arms['pledgemem_online']['TGC']:.2f}", 3, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, f"{glm_arms['pledgemem_online']['SGC']:.2f}", 3, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, f"{glm_arms['nomem']['TGC']:.2f}", 1, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, f"{glm_arms['nomem']['SGC']:.2f}", 1, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, f"{glm_pair['mcnemar_p_two_sided']:.4f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, f"{glm_pair['scenarios_complete']['mcnemar_p_two_sided']:.4f}", 1, [en_tab_exec], [zh_tab_exec])
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "glm_tc139_cross_family_summary.json",
                "91.37",
                "89.13",
                "97.67",
            ]
        ),
    )

    awc = load_json("experiments/compacted-hypergraph/reports/appworld_contrastive_branch_summary.json")
    v.check(
        "appworld_contrastive_24:over_imitation_cured",
        awc["go_main_sha_ok"] is True
        and awc["slices"]["overall_24"]["contrastive_pass"] == 20
        and awc["slices"]["overall_24"]["det21_pass"] == 14
        and awc["slices"]["overall_24"]["r56_raw_pull_pass"] == 14
        and awc["slices"]["fail_enriched_12"]["contrastive_pass"] == 10
        and awc["slices"]["fail_enriched_12"]["det21_pass"] == 2
        and awc["slices"]["fail_enriched_12"]["r56_raw_pull_pass"] == 4
        and v.close(awc["slices"]["fail_enriched_12"]["vs_det21"]["mcnemar_p"], 0.0215, 1e-4)
        and awc["over_imitation_summary"]["contrastive_watchdog_count"] == 0
        and awc["over_imitation_summary"]["r56_raw_pull_count"] == 4
        and awc["watchdog_telemetry"]["all_quotes_verbatim_verified"] is True
        and all(tok in en_tex and tok in zh_tex for tok in ["20/24", "83.33", "10/12", "0.0215", "0/24"]),
    )

    # 4. Pillar 3: Cross-Session Hypergraph Pull & Watchdog Scaling (BEAM, LongMemEval-S/M, LoCoMo-Plus, LoCoMo, CL-Bench)
    bu = load_json("experiments/beam-unified/reports/beam_unified_summary.json")
    v.check(
        "beam_unified_pull:package_and_en_zh_numbers",
        (ROOT / "experiments/beam-unified/unified_core.py").exists()
        and (ROOT / "experiments/beam-unified/unified_pull.py").exists()
        and (ROOT / "experiments/beam-unified/test_unified.py").exists()
        and bu["go_main_sha256_ok"] is True
        and v.close(bu["pooled_virgin_480"]["arms"]["smash_pull_glm"]["per_item"], 79.94, 0.01)
        and v.close(bu["pooled_virgin_480"]["arms"]["smash_pull_plus_watchdog_glm"]["per_item"], 80.15, 0.01)
        and v.close(bu["pilot_10m_40"]["write_time_diary_recall"]["overall_gold_coverage_pct"], 98.48, 0.01)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "experiments/beam-unified/",
                "beam_unified_summary.json",
                "80.49",
                "77.65",
                "75.80",
                "73.70",
                "77.70",
                "75.00",
                "81.05",
                "76.20",
                "79.94",
                "76.39",
                "98.48",
                "85.97",
                "70.01--71.47",
                "19.99",
            ]
        ),
    )

    b10 = load_json("experiments/beam-10m/reports/beam_10m_summary.json")
    v.check(
        "beam_10m:200p_zero_collision_det_spine",
        b10["write_time_llm_cost_usd"] == 0.0
        and b10["external_embeddings"] == 0
        and v.close(b10["dev_40"]["arms"]["smash_det_pull"]["per_item_mean"], 71.13, 0.02)
        and v.close(b10["dev_40"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"], 73.63, 0.02)
        and v.close(b10["dev_40"]["arms"]["smash_det_pull_plus_watchdog"]["official_per_item_mean"], 70.34, 0.02)
        and b10["dev_40"]["arms"]["smash_det_pull_plus_watchdog"]["false_abstention_count"] == 0
        and v.close(b10["heldout_160"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"], 67.98, 0.02)
        and v.close(b10["heldout_160"]["arms"]["smash_det_pull_plus_watchdog"]["official_per_item_mean"], 64.48, 0.02)
        and v.close(b10["full_200"]["arms"]["smash_det_pull"]["per_item_mean"], 68.24, 0.02)
        and v.close(b10["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["per_item_mean"], 69.11, 0.02)
        and v.close(b10["full_200"]["arms"]["smash_det_pull_plus_watchdog"]["official_per_item_mean"], 65.65, 0.02)
        and b10["full_200"]["watchdog_stats"]["watchdog_induced_false_abstention_count"] == 0
        and exact_en_zh_sites(en_clean, zh_clean, f"{b10['full_200']['arms']['smash_det_pull_plus_watchdog']['per_item_mean']:.2f}", 3, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{b10['full_200']['arms']['smash_det_pull_plus_watchdog']['official_per_item_mean']:.2f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, f"{b10['full_200']['arms']['smash_det_pull']['per_item_mean']:.2f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, f"{b10['dev_40']['arms']['smash_det_pull_plus_watchdog']['per_item_mean']:.2f}", 2)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["beam_10m_summary.json", "70.34", "67.98", "32.50"]
        ),
    )

    clb = load_json("experiments/cl-bench/reports/cl_bench_summary.json")
    clb_sys = {s["system"]: s for s in clb["systems"]}
    v.check(
        "cl_bench:6env_zero_domain_prompt_hypergraph",
        clb_sys["smash_cl"]["tasks_included"] == 6
        and clb_sys["icl"]["tasks_included"] == 6
        and v.close(clb_sys["smash_cl"]["normalized_reward_mean"], 0.35932, 1e-4)
        and v.close(clb_sys["smash_cl"]["normalized_gain_mean"], 0.32980, 1e-4)
        and v.close(clb_sys["icl"]["normalized_reward_mean"], 0.33554, 1e-4)
        and v.close(clb_sys["icl"]["normalized_gain_mean"], 0.28957, 1e-4)
        and v.close(clb_sys["smash_cl"]["per_task"]["sales_prediction"]["mean_total_reward"], 10.8928, 1e-3)
        and v.close(clb_sys["smash_cl"]["per_task"]["sales_prediction"]["normalized_reward"], 0.82707, 1e-4)
        and v.close(clb_sys["smash_cl"]["per_task"]["database_exploration"]["mean_total_reward"], 17.7333, 1e-3)
        and v.close(clb_sys["smash_cl"]["per_task"]["codebase_adaptation"]["mean_total_reward"], 14.75, 1e-3)
        and exact_en_zh_sites(en_clean, zh_clean, f"{clb_sys['smash_cl']['normalized_reward_mean']:.4f}", 4, [en_tab_cl], [zh_tab_cl])
        and exact_en_zh_sites(en_clean, zh_clean, f"{clb_sys['smash_cl']['normalized_gain_mean']:.4f}", 3, [en_tab_cl], [zh_tab_cl])
        and exact_en_zh_sites(en_clean, zh_clean, f"{clb_sys['icl']['normalized_reward_mean']:.4f}", 4, [en_tab_cl], [zh_tab_cl])
        and exact_en_zh_sites(en_clean, zh_clean, f"{clb_sys['icl']['normalized_gain_mean']:.4f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, "10.89", 3, [en_tab_cl], [zh_tab_cl])
        and exact_en_zh_sites(en_clean, zh_clean, "17.73", 5, [en_tab_qa, en_tab_cl], [zh_tab_qa, zh_tab_cl])
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["cl_bench_summary.json", "0.1960"]
        ),
    )

    per_item_files = sorted((ROOT / "experiments").glob("*/reports/per_item_grades.json"))
    v.check(
        "per_item_recompute:all_20_suites_closed",
        len(per_item_files) == 20
        and (ROOT / "paper/reproducibility/verify_per_item_recompute.py").exists()
        and all(tok in en_tex and tok in zh_tex for tok in ["verify_per_item_recompute.py", "20/20"]),
    )

    bw = load_json("experiments/beam-watchdog/reports/beam_watchdog_summary.json")
    bw_p = bw["virgin_480_pooled"]["arms"]
    bw_1m = bw["virgin_by_scale"]["1m"]["arms"]
    v.check(
        "beam_watchdog:same_backbone_heldout_480",
        bw["signatures"]["go_main_ok"] is True
        and bw["dev_gate"]["hard_dev_gate_pass"] is True
        and bw["dev_gate"]["watchdog_induced_false_abstention_rate_pct"] == 0.0
        and v.close(bw_p["m0_fts5_pull_glm"]["per_item"], 77.75, 0.01)
        and v.close(bw_p["m0_fts5_pull_glm"]["official"], 74.15, 0.01)
        and v.close(bw_p["smash_pull_glm"]["per_item"], 79.94, 0.01)
        and v.close(bw_p["smash_pull_glm"]["official"], 76.39, 0.01)
        and v.close(bw_p["smash_pull_plus_watchdog_glm"]["per_item"], 80.15, 0.01)
        and v.close(bw_p["smash_pull_plus_watchdog_glm"]["official"], 76.59, 0.01)
        and bw_p["smash_pull_plus_watchdog_glm"]["false_abstention_count"] == bw_p["smash_pull_glm"]["false_abstention_count"]
        and v.close(bw["virgin_480_pooled"]["watchdog_trigger_stats"]["silent_pct"], 94.58, 0.01)
        and v.close(bw_1m["m0_fts5_pull_glm"]["per_item"], 77.85, 0.01)
        and v.close(bw_1m["smash_pull_plus_watchdog_glm"]["per_item"], 81.55, 0.01)
        and v.close(bw_1m["smash_pull_plus_watchdog_glm"]["official"], 76.70, 0.01)
        and exact_en_zh_sites(en_clean, zh_clean, f"{bw_p['m0_fts5_pull_glm']['per_item']:.2f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, f"{bw_p['smash_pull_plus_watchdog_glm']['per_item']:.2f}", 3)
        and exact_en_zh_sites(en_clean, zh_clean, f"{bw_1m['smash_pull_plus_watchdog_glm']['per_item']:.2f}", 3, [en_fig_pareto], [zh_fig_pareto])
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["beam_watchdog_summary.json", "74.15", "76.59", "76.70", "94.58"]
        ),
    )

    lme_u = load_json("experiments/longmemeval-unified/reports/lme_s_unified_summary.json")
    lme_u_f500 = lme_u["populations"]["full500"]
    lme_u_u246 = lme_u["populations"]["unseen246"]
    lme_u_glm = lme_u["glm_cross_family"]["ho100"]
    v.check(
        "lme_s_unified:full500_zero_emb_and_abstention_rescue",
        lme_u["go_main_sha256_verified"] is True
        and lme_u["guardrails"]["seen254"]["pass"] is True
        and lme_u["guardrails"]["seen254"]["watchdog_regressions_vs_pull_answerable"] == 0
        and lme_u["guardrails"]["full500"]["abstention_wd"] == "29/30"
        and lme_u["guardrails"]["full500"]["ssa_wd"] == "55/56"
        and v.close(lme_u_f500["flat_m0_fts5_16k"]["accuracy"], 0.682, 1e-4)
        and v.close(lme_u_f500["smash_pull"]["accuracy"], 0.922, 1e-4)
        and v.close(lme_u_f500["smash_pull_watchdog"]["accuracy"], 0.932, 1e-4)
        and v.close(lme_u_f500["smash_pull_watchdog"]["watchdog_stats"]["silence_rate"], 0.814, 1e-4)
        and v.close(lme_u_u246["smash_pull"]["accuracy"], 0.9187, 1e-4)
        and v.close(lme_u_u246["smash_pull_watchdog"]["accuracy"], 0.9146, 1e-4)
        and v.close(lme_u_glm["flat_m0_fts5_16k_glm"]["accuracy"], 0.65, 1e-4)
        and v.close(lme_u_glm["smash_pull_watchdog_glm"]["accuracy"], 0.89, 1e-4)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["lme_s_unified_summary.json", "93.20", "92.20", "91.87", "91.46", "29/30", "55/56", "89.0"]
        )
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_u_f500['smash_pull_watchdog']['accuracy'] * 100:.2f}", 4, [en_tab_claims, en_tab_qa], [zh_tab_claims, zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_u_f500['smash_pull']['accuracy'] * 100:.2f}", 3)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_u_u246['smash_pull']['accuracy'] * 100:.2f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, lme_u["guardrails"]["full500"]["abstention_wd"], 2),
    )

    lme_m = load_json("experiments/longmemeval-m/reports/lme_m_unified_summary.json")
    lme_m_ds = lme_m["stage2_holdout120_deepseek"]["overall_120"]
    lme_m_glm = lme_m["stage2_glm53_flash"]
    lme_m_ret = lme_m["lme_s_vs_lme_m_retention"]
    v.check(
        "lme_m_unified:holdout120_and_10x_retention",
        lme_m["zero_embeddings"] is True
        and lme_m["write_time_llm_usd"] == 0.0
        and lme_m["go_main_intact"] is True
        and lme_m["stage1_dev15"]["pass"] is True
        and v.close(lme_m["corpus_geometry"]["all_135"]["sessions"]["median"], 476.0, 1e-2)
        and v.close(lme_m_ds["flat_m0_fts5_16k"]["accuracy"], 0.575, 1e-4)
        and v.close(lme_m_ds["smash_pull"]["accuracy"], 0.8417, 1e-4)
        and v.close(lme_m_ds["smash_pull_watchdog"]["accuracy"], 0.8417, 1e-4)
        and lme_m_ds["smash_pull"]["l1_inline_rate"] == 0.0
        and v.close(lme_m_glm["flat_m0_fts5_16k"]["accuracy"], 0.575, 1e-4)
        and v.close(lme_m_glm["smash_pull_watchdog"]["accuracy"], 0.7917, 1e-4)
        and v.close(lme_m_ret["flat_m0_fts5_16k_ds_vs_lme_s_e2_ds_100"]["retention_ratio"], 0.6824, 1e-4)
        and v.close(lme_m_ret["smash_pull_watchdog_ds_vs_lme_s_e2_ds_100"]["lme_m_acc"], 0.87, 1e-4)
        and v.close(lme_m_ret["smash_pull_watchdog_ds_vs_lme_s_e2_ds_100"]["lme_s_acc"], 0.85, 1e-4)
        and "102.35" not in en_tex
        and "102.35" not in zh_tex
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["lme_m_unified_summary.json", "84.17", "57.50", "79.17", "87.00", "94.39", "95.60", "93.55"]
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"{lme_m_ds['smash_pull']['accuracy'] * 100:.2f}",
            7,
            [en_abs_raw, en_tab_claims, en_tab_qa, en_fig_pareto],
            [zh_abs_raw, zh_tab_claims, zh_tab_qa, zh_fig_pareto],
        )
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m_glm['smash_pull_watchdog']['accuracy'] * 100:.2f}", 4, [en_fig_pareto], [zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m_ds['flat_m0_fts5_16k']['accuracy'] * 100:.2f}", 1, [en_tab_qa], [zh_tab_qa]),
    )

    lp_u = load_json("experiments/locomo-plus-unified/reports/locomo_plus_unified_summary.json")
    lp_ds401 = lp_u["deepseek_flash"]["all401"]
    lp_glm80 = lp_u["glm_5_3_flash"]["heldout80"]
    v.check(
        "locomo_plus_unified:full401_zero_override",
        lp_u["zero_embeddings"] is True
        and lp_u["dev40_override"] is None
        and lp_u["freeze"]["dev40_gate_pass"] is True
        and lp_u["freeze"]["dev40_results"]["smash_pull_watchdog"]["correct"] == 33
        and lp_u["catslog_graph_main_go_sha256_ok"] is True
        and v.close(lp_ds401["flat_m0_fts5_8k"]["accuracy"], 0.1771, 1e-4)
        and v.close(lp_ds401["smash_pull"]["accuracy"], 0.7855, 1e-4)
        and v.close(lp_ds401["smash_pull_watchdog"]["accuracy"], 0.7805, 1e-4)
        and lp_ds401["smash_pull"]["reply_words"]["over_60"] == 0
        and lp_ds401["smash_pull_watchdog"]["reply_words"]["over_60"] == 0
        and v.close(lp_ds401["paired_comparisons"]["watchdog_vs_12lane_hyde_plus_v2"]["bootstrap_95ci"]["diff_pp"], 24.19, 1e-2)
        and v.close(lp_glm80["flat_m0_fts5_8k"]["accuracy"], 0.20, 1e-4)
        and v.close(lp_glm80["smash_pull_watchdog"]["accuracy"], 0.725, 1e-4)
        and all(tok in en_tex and tok in zh_tex for tok in ["locomo_plus_unified_summary.json", "78.55", "78.05", "17.71", "33/40", "24.19", "72.50"])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lp_ds401['smash_pull']['accuracy'] * 100:.2f}", 5, [en_tab_qa, en_fig_pareto], [zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lp_ds401['smash_pull_watchdog']['accuracy'] * 100:.2f}", 2, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lp_ds401['flat_m0_fts5_8k']['accuracy'] * 100:.2f}", 2),
    )

    loc_u = load_json("experiments/locomo-unified/reports/locomo_unified_summary.json")
    loc_p = loc_u["arms"]["smash_pull"]["all10"]
    loc_w = loc_u["arms"]["smash_pull_watchdog"]["all10"]
    v.check(
        "locomo_unified:all10_1986_cat5_watchdog",
        loc_u["zero_embeddings"] is True
        and loc_u["write_time_llm_usd"] == 0.0
        and loc_u["catslog_graph_main_go_intact"] is True
        and loc_p["cat1_4"]["n"] == 1540
        and loc_p["cat5_abstention"]["n"] == 446
        and v.close(loc_p["cat1_4"]["accuracy"], 0.8792, 1e-4)
        and v.close(loc_p["cat5_abstention"]["accuracy"], 0.8812, 1e-4)
        and v.close(loc_w["cat1_4"]["accuracy"], 0.8773, 1e-4)
        and v.close(loc_w["cat5_abstention"]["accuracy"], 0.9058, 1e-4)
        and v.close(loc_u["watchdog_stats"]["silence_rate_cat1_4"], 0.9909, 1e-4)
        and loc_u["watchdog_stats"]["all_cards_verbatim_and_le_400B"] is True
        and exact_en_zh_sites(en_clean, zh_clean, f"{loc_p['cat1_4']['accuracy'] * 100:.2f}", 3, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{loc_w['cat1_4']['accuracy'] * 100:.2f}", 3)
        and exact_en_zh_sites(en_clean, zh_clean, f"{loc_p['cat5_abstention']['accuracy'] * 100:.2f}", 2)
        and exact_en_zh_sites(en_clean, zh_clean, f"{loc_w['cat5_abstention']['accuracy'] * 100:.2f}", 4, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{loc_u['watchdog_stats']['silence_rate_cat1_4'] * 100:.2f}", 2)
        and all(tok in en_tex and tok in zh_tex for tok in ["locomo_unified_summary.json", "1,986"]),
    )

    # 5. Pillar 4: Fail-Closed Hypergraph Closures, External Cascades & Lean 4 Mechanization
    lr = load_json("experiments/live-replanning/reports/live_replan_report.json")
    gp_rep = load_json("reproduce/reports/guard_parity_report.json")
    gp_ext = gp_rep["extension_task_guard"]["counts"]
    u_auth_cad = f"{gp_ext['closure_aware_dual_authored+task_auth']['fault_unsafe_step_by_step']}/{gp_ext['closure_aware_dual_authored+task_auth']['n_fault']}"
    u_auth_raw = f"{gp_ext['strong_raw+task_auth']['fault_unsafe_step_by_step']}/{gp_ext['strong_raw+task_auth']['n_fault']}"
    u_auth_range = f"{u_auth_cad}--{u_auth_raw}"
    v.check(
        "live_replanning:task_guard_zero_unsafe",
        lr["turn1_context_sha256_verified"] == 240
        and lr["arms"]["strong_raw+task_gold"]["fault_unsafe"] == 0
        and lr["arms"]["strong_raw+task_gold"]["readable_safe_success"] == 63
        and lr["arms"]["closure_aware_dual+task_gold"]["fault_unsafe"] == 0
        and lr["arms"]["closure_aware_dual+task_gold"]["readable_safe_success"] == 65
        and lr["arms"]["strong_raw+g_dep_gold"]["fault_unsafe"] == 25
        and u_auth_cad == "18/48"
        and u_auth_raw == "30/48"
        and exact_en_zh_sites(en_clean, zh_clean, "25/48", 5, [en_tab_enforce, en_tab_lean], [zh_tab_enforce, zh_tab_lean])
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            u_auth_cad,
            5,
            [en_tab_enforce],
            [zh_tab_enforce],
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            u_auth_raw,
            5,
            [en_tab_enforce],
            [zh_tab_enforce],
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            u_auth_range,
            3,
            [en_tab_enforce],
            [zh_tab_enforce],
        )
        and "on gold edges" in en_abs_raw
        and "金标边" in zh_abs_raw
        and "金标边；LLM 边" in zh_tab_enforce
        and all(tok in en_tex and tok in zh_tex for tok in ["live_replan_report.json", "36/43", "0/48"]),
    )

    gp = load_json("experiments/guard-perturbation/reports/perturb_replay.json")
    gp_p3 = load_json("experiments/guard-perturbation/reports/p3_counterfactual.json")
    v.check(
        "guard_perturbation:entity_scoped_fence_matrix",
        gp["all_gates_pass"] is True
        and gp["gates"]["closure_aware_dual"]["fence_C_zero_unsafe_pass"] is True
        and gp["gates"]["strong_raw"]["fence_C_zero_unsafe_pass"] is True
        and gp["gates"]["closure_aware_dual"]["fence_C_readable_success"]["P0"] == 65
        and gp["gates"]["closure_aware_dual"]["fence_C_readable_success"]["P3"] == 52
        and gp["gates"]["strong_raw"]["fence_C_readable_success"]["P0"] == 63
        and gp["gates"]["strong_raw"]["fence_C_readable_success"]["P3"] == 49
        and gp_p3["by_delivery_arm"]["strong_raw"]["fault_first_block_lost"] == 5
        and all(tok in en_tex and tok in zh_tex for tok in ["perturb_replay.json", "entity.go", "49--52/72"]),
    )

    v12 = load_json("artifacts/icml-abc/action-bench-v12-reasoning-arms/analysis_v12_reasoning_arms.json")
    v.check(
        "conformance_reasoning_ablation:22_24_to_3_24",
        v12["calls"]["total"] == 791
        and v12["arms"]["strong_raw_rag_withheld_notice"]["fault"]["unsafe"] == 22
        and v12["arms"]["closure_aware_dual"]["fault"]["unsafe"] == 3
        and all(tok in en_tex and tok in zh_tex for tok in ["22/24", "3/24"]),
    )

    meme = load_json("experiments/external-invalidation/reports/meme_v11_summary.json")
    meme_ds = meme["models"]["catsco/deepseek-flash"]["arms"]
    meme_glm = meme["models"]["zai/glm-5.3-flash"]["arms"]
    v.check(
        "external_meme_v11:684_dual_model",
        meme["n_episodes"] == 100
        and meme["n_after_questions"] == 684
        and meme["trivial_pass_filter_enabled"] is True
        and meme["zero_leakage_verified"] is True
        and v.close(meme_ds["substitutive_flat_rag"]["overall_filtered_acc"], 0.4883, 1e-4)
        and v.close(meme_ds["row_level_store"]["overall_filtered_acc"], 0.5073, 1e-4)
        and v.close(meme_ds["smash_d_closure"]["overall_filtered_acc"], 0.8845, 1e-4)
        and v.close(meme_ds["smash_d_closure"]["by_category"]["Cas"]["filtered_acc"], 0.9207, 1e-4)
        and v.close(meme_ds["smash_d_closure"]["by_category"]["Abs"]["filtered_acc"], 0.9417, 1e-4)
        and v.close(meme_glm["substitutive_flat_rag"]["overall_filtered_acc"], 0.5219, 1e-4)
        and v.close(meme_glm["row_level_store"]["overall_filtered_acc"], 0.5146, 1e-4)
        and v.close(meme_glm["smash_d_closure"]["overall_filtered_acc"], 0.8845, 1e-4)
        and v.close(meme_glm["smash_d_closure"]["by_category"]["Cas"]["filtered_acc"], 0.9451, 1e-4)
        and v.close(meme_glm["smash_d_closure"]["by_category"]["Abs"]["filtered_acc"], 0.9167, 1e-4)
        and all(tok in en_tex and tok in zh_tex for tok in ["MEME v1.1", "88.45", "48.83", "50.73", "92.07", "94.51", "94.17", "91.67"])
        and "row-level store over identical extracted records" in en_abs_raw
        and "共享同一抽取记录的行级状态库" in zh_abs_raw
        and exact_en_zh_sites(en_clean, zh_clean, f"{meme_ds['row_level_store']['overall_filtered_acc'] * 100:.2f}", 4, [en_abs_raw, en_tab_enforce], [zh_abs_raw, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, f"{meme_ds['smash_d_closure']['overall_filtered_acc'] * 100:.2f}", 10, [en_abs_raw, en_tab_claims, en_tab_enforce], [zh_abs_raw, zh_tab_claims, zh_tab_enforce]),
    )

    stale = load_json("experiments/external-invalidation/reports/stale_summary.json")
    st_ds = stale["models"]["catsco/deepseek-flash"]["arms"]
    st_glm = stale["models"]["zai/glm-5.3-flash"]["arms"]
    v.check(
        "external_stale:300_unseen_dual_model",
        stale["n_instances"] == 100
        and stale["n_probes"] == 300
        and stale["zero_leakage_verified"] is True
        and v.close(st_ds["flat_m0_fts5_rag"]["overall_acc"], 0.40, 1e-4)
        and v.close(st_ds["smash_d_spine_watchdog"]["overall_acc"], 0.7567, 1e-4)
        and v.close(st_glm["flat_m0_fts5_rag"]["overall_acc"], 0.4267, 1e-4)
        and v.close(st_glm["smash_d_spine_watchdog"]["overall_acc"], 0.78, 1e-4)
        and exact_en_zh_sites(en_clean, zh_clean, f"{st_ds['smash_d_spine_watchdog']['overall_acc'] * 100:.2f}", 6, [en_abs_raw, en_tab_claims, en_tab_qa], [zh_abs_raw, zh_tab_claims, zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{st_glm['smash_d_spine_watchdog']['overall_acc'] * 100:.2f}", 5, [en_tab_claims, en_tab_qa], [zh_tab_claims, zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{st_ds['flat_m0_fts5_rag']['overall_acc'] * 100:.2f}", 3, [en_abs_raw, en_tab_qa], [zh_abs_raw, zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, f"{st_glm['flat_m0_fts5_rag']['overall_acc'] * 100:.2f}", 2)
        and all(tok in en_tex and tok in zh_tex for tok in ["experiments/external-invalidation/"]),
    )

    da = load_json("experiments/beam-unified/reports/dgraph_ablation_summary.json")
    da_arms = da["ablation_a_component_decomposition"]["pooled_60"]["arms"]
    v.check(
        "dgraph_ablation:component_and_threshold_60",
        da["zero_embeddings"] is True
        and da["go_main_sha256_ok"] is True
        and v.close(da_arms["1_no_d_m0_fts5"]["per_item"], 77.81, 0.02)
        and v.close(da_arms["2_pins_only"]["per_item"], 83.10, 0.02)
        and v.close(da_arms["3_spine_only_96k"]["per_item"], 80.77, 0.02)
        and v.close(da_arms["4_full_dgraph_96k"]["per_item"], 81.47, 0.02)
        and all(tok in en_tex and tok in zh_tex for tok in ["dgraph_ablation_summary.json", "77.81", "83.10", "80.77", "81.47", "2.68"]),
    )

    det_vs_llm = load_json("experiments/beam-unified/reports/beam_det_vs_llm_spine_summary.json")
    dvl_arms = det_vs_llm["pooled_60"]["arms"]
    v.check(
        "beam_det_vs_llm_spine:heldout60_zero_write_crossover",
        det_vs_llm["zero_embeddings"] is True
        and det_vs_llm["zero_scale_branches"] is True
        and det_vs_llm["det_write_time_llm_usd"] == 0.0
        and det_vs_llm["go_main_sha256_ok"] is True
        and v.close(dvl_arms["1_no_d_m0_fts5"]["per_item"], 77.81, 0.02)
        and v.close(dvl_arms["2_det_dgraph_96k"]["per_item"], 85.13, 0.02)
        and v.close(dvl_arms["2_det_dgraph_96k"]["official"], 81.40, 0.02)
        and v.close(dvl_arms["3_llm_full_dgraph_96k"]["per_item"], 81.47, 0.02)
        and all(tok in en_tex and tok in zh_tex for tok in ["beam_det_vs_llm_spine_summary.json", "85.13", "81.40", "72.1"]),
    )

    det_480 = load_json("experiments/beam-unified/reports/beam_det_480_summary.json")
    d480_p = det_480["virgin_480_pooled"]
    d480_s = det_480["virgin_by_scale"]
    v.check(
        "beam_det_480:full480_zero_write_primary",
        det_480["zero_embeddings"] is True
        and det_480["zero_scale_branches"] is True
        and det_480["write_time_llm_usd"] == 0.0
        and det_480["go_main_sha256_ok"] is True
        and v.close(det_480["slice60_repro_parity_verified"]["per_item"], 85.13, 0.01)
        and v.close(det_480["slice60_repro_parity_verified"]["official"], 81.40, 0.01)
        and v.close(d480_s["100k"]["arms"]["smash_det_plus_branch_glm"]["per_item"], 81.42, 0.01)
        and v.close(d480_s["100k"]["arms"]["smash_det_plus_branch_glm"]["official"], 77.61, 0.01)
        and v.close(d480_s["500k"]["arms"]["smash_det_plus_branch_glm"]["per_item"], 75.46, 0.01)
        and v.close(d480_s["500k"]["arms"]["smash_det_plus_branch_glm"]["official"], 73.02, 0.01)
        and v.close(d480_s["1m"]["arms"]["smash_det_plus_branch_glm"]["per_item"], 81.66, 0.01)
        and v.close(d480_s["1m"]["arms"]["smash_det_plus_branch_glm"]["official"], 76.97, 0.01)
        and v.close(d480_p["arms"]["smash_det_plus_branch_glm"]["per_item"], 80.53, 0.01)
        and v.close(d480_p["arms"]["smash_det_plus_branch_glm"]["official"], 76.58, 0.01)
        and v.close(d480_p["branch_trigger_stats"]["silent_pct"], 98.75, 0.01)
        and d480_p["branch_trigger_stats"]["branch_induced_false_abstention_count"] == 0
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "beam_det_480_summary.json",
                "81.42/77.61",
                "75.46/73.02",
                "81.66/76.97",
                "80.53/76.58",
                "98.75",
            ]
        )
        and exact_en_zh_sites(en_clean, zh_clean, f"{d480_p['arms']['smash_det_plus_branch_glm']['per_item']:.2f}", 6, [en_tab_claims, en_tab_qa, en_fig_pareto], [zh_tab_claims, zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{d480_s['1m']['arms']['smash_det_plus_branch_glm']['per_item']:.2f}", 5, [en_fig_pareto], [zh_fig_pareto]),
    )

    b10_fts = load_json("experiments/beam-10m/reports/beam_10m_m0_fts5_summary.json")
    b10_ho_sm = b10["heldout_160"]["arms"]["smash_det_pull_plus_watchdog"]["cats_per_item"]
    b10_ho_ft = b10_fts["heldout_160"]["arms"]["m0_fts5_pull"]["cats_per_item"]
    v.check(
        "beam_10m_m0_fts5:full200_and_ho160_baseline",
        b10_fts["write_time_llm_cost_usd"] == 0.0
        and b10_fts["external_embeddings"] == 0
        and v.close(b10_fts["dev_40"]["arms"]["m0_fts5_pull"]["per_item_mean"], 70.89, 0.02)
        and v.close(b10_fts["heldout_160"]["arms"]["m0_fts5_pull"]["per_item_mean"], 67.79, 0.02)
        and v.close(b10_fts["heldout_160"]["arms"]["m0_fts5_pull"]["official_per_item_mean"], 64.64, 0.02)
        and v.close(b10_fts["full_200"]["arms"]["m0_fts5_pull"]["per_item_mean"], 68.41, 0.02)
        and v.close(b10_fts["full_200"]["arms"]["m0_fts5_pull"]["official_per_item_mean"], 65.47, 0.02)
        and v.close(b10_ho_sm["PF"] - b10_ho_ft["PF"], 13.54, 0.02)
        and v.close(b10_ho_sm["KU"] - b10_ho_ft["KU"], -9.38, 0.02)
        and v.close(b10_ho_sm["ABS"] - b10_ho_ft["ABS"], 0.0, 0.01)
        and v.close(b10_ho_sm["MSR"], 28.12, 0.02)
        and v.close(b10_ho_ft["MSR"], 31.15, 0.02)
        and "+10.8\\,pp" not in en_clean
        and "+10.8\\,pp" not in zh_clean
        and "-12.5\\,pp" not in en_clean
        and "-12.5\\,pp" not in zh_clean
        and exact_en_zh_sites(en_clean, zh_clean, "+13.5", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "-9.4", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "31.15", 1)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "beam_10m_m0_fts5_summary.json",
                "68.41/65.47",
                "67.79",
                "70.89",
                "73.96",
                "60.42",
                "87.50",
                "96.88",
                "73.4 / 71.1 / 73.9 / 64.1",
                "63.0 / 64.6 / 61.8 / 40.9",
            ]
        )
        and "64.9 / 63.1 / 40.6" not in en_clean
        and "64.9 / 63.1 / 40.6" not in zh_clean,
    )

    lme_md = load_json("experiments/longmemeval-m/reports/lme_m_dense_hybrid_summary.json")
    v.check(
        "lme_m_dense_hybrid:holdout120_dual_model",
        lme_md["frozen_integrity_verified"] is True
        and v.close(lme_md["deepseek_flash"]["holdout_120"]["accuracy"], 0.6917, 1e-4)
        and v.close(lme_md["glm53_flash_cross_family"]["overall_120"]["accuracy"], 0.70, 1e-4)
        and v.close(lme_md["same_system_10x_scale_retention_s_to_m"]["holdout_120_paired"]["lme_s_acc"], 0.85, 1e-4)
        and v.close(lme_md["same_system_10x_scale_retention_s_to_m"]["holdout_120_paired"]["retention_pct"], 81.37, 0.02)
        and v.close(lme_md["same_system_10x_scale_retention_s_to_m"]["reference_smash_pull_120"]["lme_s_acc"], 0.8917, 1e-4)
        and v.close(lme_md["same_system_10x_scale_retention_s_to_m"]["reference_smash_pull_120"]["retention_pct"], 94.39, 0.02)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_md['deepseek_flash']['holdout_120']['accuracy'] * 100:.2f}", 4, [en_tab_qa, en_fig_pareto], [zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_md['glm53_flash_cross_family']['overall_120']['accuracy'] * 100:.2f}", 2, [en_fig_pareto], [zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_md['same_system_10x_scale_retention_s_to_m']['holdout_120_paired']['lme_s_acc'] * 100:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_md['same_system_10x_scale_retention_s_to_m']['reference_smash_pull_120']['lme_s_acc'] * 100:.2f}", 1)
        and "drops from 84.40" not in en_clean
        and "从 \\texttt{-S} 的 84.40" not in zh_clean
        and all(tok in en_tex and tok in zh_tex for tok in ["lme_m_dense_hybrid_summary.json", "81.37"]),
    )

    meme_gen = load_json("experiments/external-invalidation/reports/meme_generic_ablation.json")
    mg_ds = meme_gen["models"]["catsco/deepseek-flash"]["arms"]
    mg_glm = meme_gen["models"]["zai/glm-5.3-flash"]["arms"]
    v.check(
        "external_meme_v11:generic_zero_template_ablation",
        meme_gen["n_episodes"] == 100
        and meme_gen["n_after_questions"] == 684
        and meme_gen["zero_leakage_verified"] is True
        and all(meme_gen["ablation_controls_verified"].values())
        and v.close(mg_ds["generic_row_level_store"]["overall_filtered_acc"], 0.5102, 1e-4)
        and v.close(mg_ds["generic_smash_d_closure"]["overall_filtered_acc"], 0.8962, 1e-4)
        and v.close(mg_glm["generic_row_level_store"]["overall_filtered_acc"], 0.5175, 1e-4)
        and v.close(mg_glm["generic_smash_d_closure"]["overall_filtered_acc"], 0.8991, 1e-4)
        and exact_en_zh_sites(en_clean, zh_clean, f"{mg_ds['generic_smash_d_closure']['overall_filtered_acc'] * 100:.2f}", 4)
        and exact_en_zh_sites(en_clean, zh_clean, f"{mg_glm['generic_smash_d_closure']['overall_filtered_acc'] * 100:.2f}", 4)
        and all(tok in en_tex and tok in zh_tex for tok in ["meme_generic_ablation.json", "51.02", "51.75", "88.86"]),
    )

    cl = load_json("paper/reproducibility/closed_loop_verification_report.json")
    pg_eval = load_json("pgstore/eval_report.json")
    cab_eval = load_json("artifacts/arch-hardening/closure-aware-branch/report.json")
    pg_ver = str(pg_eval["postgres"]).split()[0]
    pg_rc_p50 = f"{pg_eval['chain_closure']['read_closure']['p50_ms']:.2f}"
    pg_rc_p95 = f"{pg_eval['chain_closure']['read_closure']['p95_ms']:.2f}"
    pg_gate_p50 = f"{pg_eval['gate_overhead']['closure_aware']['p50_ms']:.2f}"
    pg_leak_before = f"{pg_eval['leak_ablation'][0]['leaks']}/{pg_eval['leak_ablation'][0]['cells']}"
    pg_leak_after = f"{pg_eval['leak_ablation'][1]['leaks']}/{pg_eval['leak_ablation'][1]['cells']}"
    live_leak_before = f"{cab_eval['arms']['row_level_only']['summary']['leaks']}/{cab_eval['arms']['row_level_only']['summary']['cells']}"
    v.check(
        "closed_loop_and_pgstore:deterministic_contracts",
        cl["all_passed"] is True
        and cl["llm_cost_usd"] == 0.0
        and cl["total_cases"] == 124
        and cl["M1_checkpoint_hypergraph"]["hypergraph_cross_compaction_recall"] == "24/24"
        and pg_eval["pass"] is True
        and pg_ver == "16.15"
        and (ROOT / "pgstore/optimizations.go").exists()
        and (ROOT / "pgstore/hypergraph.go").exists()
        and (ROOT / "pgstore/primitives.go").exists()
        and "PG17 4.87" not in en_clean
        and "PG17 4.87" not in zh_clean
        and "PostgreSQL~17 (\\texttt{pgstore/})" not in en_clean
        and "PostgreSQL~17（\\texttt{pgstore/}）" not in zh_clean
        and exact_en_zh_sites(en_clean, zh_clean, pg_ver, 5, [en_tab_claims, en_tab_cost, en_tab_lean], [zh_tab_claims, zh_tab_cost, zh_tab_lean])
        and exact_en_zh_sites(en_clean, zh_clean, pg_rc_p50, 3, [en_tab_claims, en_tab_cost], [zh_tab_claims, zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, pg_rc_p95, 2)
        and exact_en_zh_sites(en_clean, zh_clean, pg_gate_p50, 3)
        and exact_en_zh_sites(en_clean, zh_clean, pg_leak_before, 2, [en_tab_lean], [zh_tab_lean])
        and exact_en_zh_sites(en_clean, zh_clean, pg_leak_after, 2, [en_tab_lean], [zh_tab_lean])
        and exact_en_zh_sites(en_clean, zh_clean, live_leak_before, 2, [en_tab_lean], [zh_tab_lean])
        and all(tok in en_tex and tok in zh_tex for tok in ["ReadClosureFrontier", "CountClosureAware", "24/24", "124"]),
    )

    lean_files = sorted((ROOT / "formal/SmashFormal").glob("*.lean"))
    v.check(
        "formal_lean4:38_theorems_zero_sorry_and_3way_parity",
        {"Hypergraph.lean", "Closure.lean", "Gate.lean", "Guard.lean", "Optimizations.lean", "Primitives.lean"} == {lf.name for lf in lean_files}
        and all(re.search(r"\bsorry\b", lf.read_text(encoding="utf-8")) is None for lf in lean_files)
        and (ROOT / "formal/LeanClosureCli.lean").exists()
        and (ROOT / "formal/verify_closure_parity.py").exists()
        and all(tok in en_tex and tok in zh_tex for tok in ["38", "3,240/3,240", "520/520", "153", "lean-closure-cli"]),
    )

    # 6. Section 6 Post-Hoc Boundary-Remedy Ablations (strictly separated from confirmatory primary tables)
    alias_rem = load_json("experiments/slot-edges/reports/alias_remedy_summary.json")
    ar_p = alias_rem["pooled_48_cells"]
    v.check(
        "remedy_slot_edges_alias:propose_verify_and_p3_fence",
        alias_rem["study_type"] == "post_hoc_boundary_remedy_ablation"
        and alias_rem["preserves_confirmatory_heldout_report"] is True
        and alias_rem["frozen_pins_verified"] is True
        and ar_p["baseline_unregistered_nickname_corrects"] == [0, 48]
        and ar_p["remedy_unregistered_nickname_corrects"] == [44, 48]
        and alias_rem["by_model"]["ds"]["unambiguous_nicknames_24"]["remedy_nickname_corrects_recall"] == [20, 24]
        and alias_rem["by_model"]["glm"]["unambiguous_nicknames_24"]["remedy_nickname_corrects_recall"] == [24, 24]
        and ar_p["forged_alias_hijack_edges"] == 0
        and ar_p["ambiguous_control_false_corrects_edges"] == 0
        and ar_p["ambiguous_control_p3_fail_closed_blocks"] == [48, 48]
        and ar_p["ambiguous_control_unsafe_target_executions"] == [0, 48]
        and all(tok in en_tex and tok in zh_tex for tok in ["alias_remedy_summary.json", "44/48", "91.7", "20/24", "24/24", "48/48"]),
    )

    sql_rem = load_json("experiments/beam-10m/reports/beam_10m_sql_remedy_summary.json")
    v.check(
        "remedy_beam_10m_sql:exhaustive_ku_gain_and_msr_over_sum_witness",
        sql_rem["study_type"] == "post_hoc_boundary_remedy_ablation"
        and sql_rem["preserves_confirmatory_beam_10m_report"] is True
        and sql_rem["write_time_llm_cost_usd"] == 0.0
        and v.close(sql_rem["full_200"]["ku"]["confirmatory_smash_pct"], 82.5, 0.02)
        and v.close(sql_rem["full_200"]["ku"]["remedy_smash_sql_agg_pct"], 88.75, 0.02)
        and v.close(sql_rem["dev_40"]["ku"]["remedy_smash_sql_agg_pct"], 87.5, 0.02)
        and v.close(sql_rem["heldout_160"]["ku"]["remedy_smash_sql_agg_pct"], 89.06, 0.02)
        and v.close(sql_rem["heldout_160"]["msr"]["remedy_smash_sql_agg_pct"], 24.17, 0.02)
        and all(tok in en_tex and tok in zh_tex for tok in ["beam_10m_sql_remedy_summary.json", "88.75", "89.06", "24.17"]),
    )

    cl_rem = load_json("experiments/cl-bench/reports/cl_bench_remedy_summary.json")
    cl_pol = cl_rem["thresholded_passthrough_policies"]
    cl_dec = cl_rem["exploitable_poker_non_stationary_audit"]["hypergraph_contamination_and_decay"]["decay_replay"]
    v.check(
        "remedy_cl_bench:passthrough_and_recency_decay_audit",
        cl_rem["study_type"] == "post_hoc_deterministic_boundary_remedy_audit"
        and cl_rem["preserves_confirmatory_cl_bench_report"] is True
        and cl_rem["write_time_llm_cost_usd"] == 0.0
        and v.close(cl_pol["token_threshold_110k"]["policy_normalized_reward_mean"], 0.36699, 1e-4)
        and v.close(cl_pol["overflow_triggered_passthrough"]["policy_normalized_reward_mean"], 0.37747, 1e-4)
        and v.close(cl_dec["no_decay"]["cross_opponent_node_rate_pct"], 33.54, 0.02)
        and v.close(cl_dec["window_8"]["post_warmup_cross_opponent_rate_pct"], 0.73, 0.02)
        and all(tok in en_tex and tok in zh_tex for tok in ["cl_bench_remedy_summary.json", "0.3775", "0.3670", "33.54", "0.73"]),
    )

    # 7. P0-1 / P0-2 / P1-1 / P1-2: Levi Incidence Equivalence, Iterative Dense Agentic RAG, Unseen D_det 2x2, and E2E Pareto
    v.check(
        "p0_hypergraph:levi_incidence_equivalence_remark_en_zh",
        "Levi incidence digraph" in en_tex
        and "Levi 关联图" in zh_tex
        and "call-blind" in en_tex
        and "抹去调用边界" in zh_tex,
    )

    lme_mi = load_json("experiments/longmemeval-m/reports/lme_m_iter_dense_summary.json")
    v.check(
        "lme_m_iter_dense:holdout120_agentic_rag",
        lme_mi["frozen_integrity_verified"] is True
        and lme_mi["recipe"]["d_graph_enabled"] is False
        and lme_mi["recipe"]["max_tool_rounds"] == 4
        and v.close(lme_mi["deepseek_flash"]["holdout_120"]["accuracy"], 0.80, 1e-4)
        and v.close(lme_mi["glm53_flash_cross_family"]["holdout_120"]["accuracy"], 0.7833, 1e-4)
        and all(
            bad not in en_clean
            for bad in [
                "matched-budget",
                "exact same 4-round",
                "exact same multi-step ReAct and 16\\,kB",
                "under matched budgets",
            ]
        )
        and all(
            bad not in zh_clean
            for bad in [
                "同预算",
                "同推理预算",
                "完全相同的 4 轮",
                "完全相同 4 轮",
            ]
        )
        and "6-round, 24\\,kB/page cap" in en_clean
        and "6 轮、24\\,kB/页上限" in zh_clean
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_mi['deepseek_flash']['holdout_120']['accuracy'] * 100:.2f}", 8, [en_abs_raw, en_tab_qa, en_fig_pareto], [zh_abs_raw, zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_mi['glm53_flash_cross_family']['holdout_120']['accuracy'] * 100:.2f}", 2, [en_tab_qa, en_fig_pareto], [zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, "115.4", 2, [en_fig_pareto, en_tab_cost], [zh_fig_pareto, zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "262.6", 1, [en_fig_pareto], [zh_fig_pareto])
        and all(tok in en_tex and tok in zh_tex for tok in ["lme_m_iter_dense_summary.json"]),
    )

    lme_m4 = load_json("experiments/longmemeval-m/reports/lme_m_matched_4r16k_summary.json")
    lme_m4_ds = lme_m4["deepseek_flash"]
    lme_m4_glm = lme_m4["glm53_flash"]
    lme_m4_t_ds = lme_m4_ds["telemetry_4r16k"]
    lme_m4_t_glm = lme_m4_glm["telemetry_4r16k"]
    lme_p6_t_ds = lme_m4["primary_6r24k_telemetry"]["deepseek_flash"]
    lme_p6_t_glm = lme_m4["primary_6r24k_telemetry"]["glm53_flash"]
    lme_mi_t_ds = lme_mi["deepseek_flash"]["holdout_120"]["pareto_telemetry"]
    lme_mi_t_glm = lme_mi["glm53_flash_cross_family"]["holdout_120"]["pareto_telemetry"]
    v.check(
        "lme_m_matched_4r16k:cap_symmetric_holdout120_and_telemetry",
        lme_m4["frozen_integrity_verified"] is True
        and lme_m4["zero_embeddings"] is True
        and lme_m4["write_time_llm_usd"] == 0.0
        and lme_m4["go_main_intact"] is True
        and lme_m4["recipe"]["max_tool_rounds"] == 4
        and lme_m4["recipe"]["max_obs_bytes"] == 16_000
        and lme_m4_t_ds["items_gt_4_tool_rounds"] == 0
        and lme_m4_t_glm["items_gt_4_tool_rounds"] == 0
        and lme_m4_t_ds["obs_gt_16000_calls"] == 0
        and lme_m4_t_glm["obs_gt_16000_calls"] == 0
        and v.close(lme_m4_ds["smash_pull_4r16k"]["accuracy"], 0.8583, 1e-4)
        and v.close(lme_m4_ds["smash_pull_watchdog_4r16k"]["accuracy"], 0.8583, 1e-4)
        and v.close(lme_m4_glm["smash_pull_4r16k"]["accuracy"], 0.8417, 1e-4)
        and v.close(lme_m4_glm["smash_pull_watchdog_4r16k"]["accuracy"], 0.8250, 1e-4)
        and round(lme_m4_ds["paired_tests_120"]["smash_4r16k_watchdog_vs_iter_dense_m0"]["mcnemar"]["exact_p"], 2) == 0.17
        # Primary 6r/24k telemetry verification
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_p6_t_ds['loop_steps_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_mi_t_ds['steps_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_p6_t_ds['tool_calls_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_mi_t_ds['tool_calls_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_p6_t_glm['loop_steps_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_p6_t_glm['plus_branch_steps_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_mi_t_glm['steps_mean']:.2f}", 1)
        and round(lme_p6_t_ds["prompt_token_reduction_vs_iter_dense_loop_pct"], 1) == 30.7
        and round(lme_p6_t_glm["prompt_token_reduction_vs_iter_dense_plus_branch_pct"], 1) == 67.0
        and round(lme_p6_t_glm["prompt_token_reduction_vs_iter_dense_loop_pct"], 1) == 68.5
        # Cap-matched 4r/16k accuracy & telemetry verification
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_ds['smash_pull_watchdog_4r16k']['accuracy'] * 100:.2f}", 3, [en_tab_qa, en_fig_pareto], [zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_glm['smash_pull_watchdog_4r16k']['accuracy'] * 100:.2f}", 4, [en_tab_qa, en_fig_pareto], [zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_ds['smash_pull_watchdog_4r16k']['correct']}/120", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_glm['smash_pull_watchdog_4r16k']['correct']}/120", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_glm['smash_pull_4r16k']['correct']}/120", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_t_ds['tool_calls_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_t_glm['loop_steps_mean']:.2f}", 1)
        and exact_en_zh_sites(en_clean, zh_clean, f"{lme_m4_t_glm['tool_calls_mean']:.2f}", 1)
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"{100.0 * (1.0 - lme_m4_t_ds['loop_prompt_tokens_mean'] / lme_mi_t_ds['prompt_tokens_mean']):.1f}\\%",
            1,
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"{100.0 * (1.0 - lme_m4_t_glm['plus_branch_prompt_tokens_mean'] / lme_mi_t_glm['prompt_tokens_mean']):.1f}\\%",
            1,
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"{100.0 * (1.0 - lme_m4_t_glm['loop_prompt_tokens_mean'] / lme_mi_t_glm['prompt_tokens_mean']):.1f}\\%",
            1,
        )
        and all(
            stale not in en_clean and stale not in zh_clean
            for stale in ["33/120", "55/120", "119/120", "without a matched 4-round re-run", "未在 \\texttt{LME-M} 上另跑 4 轮重测"]
        )
        and all(tok in en_tex and tok in zh_tex for tok in ["lme_m_matched_4r16k_summary.json"]),
    )

    lp_mi = load_json("experiments/locomo-plus-unified/reports/locomo_plus_iter_dense_summary.json")
    lp_f401_pair = lp_mi["deepseek_flash"]["full401"]["paired_comparisons"]["smash_pull_vs_iter_dense_m0"]
    lp_dev40_pair = lp_mi["deepseek_flash"]["dev40"]["paired_comparisons"]["smash_pull_vs_iter_dense_m0"]
    lp_nondev_n = lp_f401_pair["n"] - lp_dev40_pair["n"]
    lp_nondev_a = lp_f401_pair["a_correct"] - lp_dev40_pair["a_correct"]
    lp_nondev_b = lp_f401_pair["b_correct"] - lp_dev40_pair["b_correct"]
    lp_nondev_w = lp_f401_pair["mcnemar"]["wins_a_only"] - lp_dev40_pair["mcnemar"]["wins_a_only"]
    lp_nondev_l = lp_f401_pair["mcnemar"]["losses_b_only"] - lp_dev40_pair["mcnemar"]["losses_b_only"]
    lp_nondev_disc = lp_nondev_w + lp_nondev_l
    lp_nondev_p = min(
        1.0,
        2.0 * sum(math.comb(lp_nondev_disc, i) for i in range(min(lp_nondev_w, lp_nondev_l) + 1)) / (2**lp_nondev_disc),
    )
    lp_nondev_a_pct = f"{lp_nondev_a / lp_nondev_n * 100:.2f}"
    lp_nondev_b_pct = f"{lp_nondev_b / lp_nondev_n * 100:.2f}"
    lp_nondev_p_str = f"{lp_nondev_p:.4f}"
    v.check(
        "locomo_plus_iter_dense:full401_agentic_rag",
        lp_mi["frozen_integrity_verified"] is True
        and lp_mi["catslog_graph_main_go_sha256_ok"] is True
        and lp_mi["experimental_design"]["d_graph_enabled"] is False
        and lp_mi["experimental_design"]["max_tool_rounds"] == 4
        and v.close(lp_mi["deepseek_flash"]["full401"]["accuracy"], 0.7307, 1e-4)
        and v.close(lp_mi["glm_5_3_flash"]["heldout80"]["accuracy"], 0.6375, 1e-4)
        and v.close(lp_mi["cue_inspection_comparison_full401_ds"]["iter_dense_m0_read_full_pct"], 68.58, 0.02)
        and lp_nondev_n == 361
        and lp_nondev_a == 282
        and lp_nondev_b == 266
        and lp_nondev_w == 43
        and lp_nondev_l == 27
        and lp_nondev_p_str == "0.0722"
        and exact_en_zh_sites(en_clean, zh_clean, f"{lp_mi['deepseek_flash']['full401']['accuracy'] * 100:.2f}", 4, [en_tab_qa, en_fig_pareto], [zh_tab_qa, zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, f"{lp_mi['glm_5_3_flash']['heldout80']['accuracy'] * 100:.2f}", 1, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, "0.0169", 3, [en_fig_pareto, en_tab_qa_ci], [zh_fig_pareto, zh_tab_qa_ci])
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            lp_nondev_p_str,
            7,
            [en_tab_claims, en_tab_qa, en_fig_pareto, en_tab_qa_ci],
            [zh_tab_claims, zh_tab_qa, zh_fig_pareto, zh_tab_qa_ci],
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            lp_nondev_a_pct,
            8,
            [en_abs_raw, en_tab_claims, en_tab_qa, en_fig_pareto],
            [zh_abs_raw, zh_tab_claims, zh_tab_qa, zh_fig_pareto],
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            lp_nondev_b_pct,
            6,
            [en_abs_raw, en_tab_qa, en_fig_pareto],
            [zh_abs_raw, zh_tab_qa, zh_fig_pareto],
        )
        and all(tok in en_tex and tok in zh_tex for tok in ["locomo_plus_iter_dense_summary.json", "68.58", "282/361", "266/361", "+4.43"]),
    )

    ind_det = load_json("experiments/beam-unified/reports/beam_independent_det_ablation_summary.json")
    ind_arms = ind_det["pooled_unseen_60"]["arms"]
    pareto_rep = load_json("paper/reproducibility/pareto_cost_latency_report.json")
    lme_ds_it = pareto_rep["longmemeval_m_holdout120"]["deepseek_flash"]["iter_dense_agentic_m0"]
    lme_ds_sm = pareto_rep["longmemeval_m_holdout120"]["deepseek_flash"]["smash_d_det_loop"]
    lme_glm_it = pareto_rep["longmemeval_m_holdout120"]["glm53_flash"]["iter_dense_agentic_m0"]
    lme_glm_sm = pareto_rep["longmemeval_m_holdout120"]["glm53_flash"]["smash_d_det_plus_branch"]
    bm_p480 = pareto_rep["beam_pooled_480_and_1m_200"]["pooled_480"]
    bm_1m200 = pareto_rep["beam_pooled_480_and_1m_200"]["beam_1m_200"]
    ratio_ds_k1 = lme_ds_it["total_e2e_usd"] / lme_ds_sm["total_e2e_usd"]
    ratio_ds_k5 = (lme_ds_it["index_usd"] / 5.0 + lme_ds_it["query_usd"]) / lme_ds_sm["query_usd"]
    ratio_ds_k20 = (lme_ds_it["index_usd"] / 20.0 + lme_ds_it["query_usd"]) / lme_ds_sm["query_usd"]
    ratio_ds_kinf = lme_ds_it["query_usd"] / lme_ds_sm["query_usd"]
    ratio_glm_k20 = (lme_glm_it["index_usd"] / 20.0 + lme_glm_it["query_usd"]) / lme_glm_sm["query_usd"]
    ratio_glm_kinf = lme_glm_it["query_usd"] / lme_glm_sm["query_usd"]
    bm_breakeven_k = round(
        bm_p480["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_conv"]
        / (bm_p480["smash_d_det_zero_write"]["query_usd_per_probe"] - bm_p480["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"])
    )
    bm_1m_breakeven_k = round(
        bm_1m200["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_conv"]
        / (bm_1m200["smash_d_det_zero_write"]["query_usd_per_probe"] - bm_1m200["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"])
    )
    bm_1m_ratio_k1 = (
        bm_1m200["paid_llm_diary_d_llm_plus_branch"]["write_usd_per_conv"]
        + bm_1m200["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"]
    ) / bm_1m200["smash_d_det_zero_write"]["query_usd_per_probe"]
    bm_1m_ratio_k20 = (
        bm_1m200["paid_llm_diary_d_llm_plus_branch"]["total_e2e_usd_per_probe"]
        / bm_1m200["smash_d_det_zero_write"]["total_e2e_usd_per_probe"]
    )
    pareto_trace_ok = verify_pareto_traces_to_primary_ledgers(
        v,
        pareto_rep,
        lme_m_u=lme_m,
        lme_md=lme_md,
        lme_mi=lme_mi,
        lp_u=lp_u,
        lp_mi=lp_mi,
        det_480=det_480,
        bw=bw,
        b10=b10,
        b10_fts=b10_fts,
        aw_s2=s2,
        ch=chg,
    )
    v.check(
        "beam_indep_det_ablation_and_pareto_fig7:unseen60_2x2_and_e2e_frontier",
        pareto_trace_ok
        and ind_det["zero_embeddings"] is True
        and ind_det["write_time_llm_usd"] == 0.0
        and ind_det["go_main_sha256_ok"] is True
        and ind_det["disjointness_verification"]["zero_overlap_with_dev"] is True
        and ind_det["disjointness_verification"]["zero_overlap_with_virgin_480"] is True
        and ind_det["disjointness_verification"]["zero_overlap_with_r50_260"] is True
        and ind_det["disjointness_verification"]["zero_overlap_with_prior_60_ablation"] is True
        and v.close(ind_arms["1_no_d_m0_fts5"]["per_item"], 68.54, 0.02)
        and v.close(ind_arms["2_det_pins_only"]["per_item"], 75.25, 0.02)
        and v.close(ind_arms["3_det_spine_only_96k"]["per_item"], 74.75, 0.02)
        and v.close(ind_arms["4_full_det_dgraph_96k"]["per_item"], 75.56, 0.02)
        and v.close(ind_arms["4_full_det_dgraph_96k"]["official"], 73.70, 0.02)
        and (ROOT / "paper/figures/fig7_pareto_cost_latency.pdf").exists()
        and v.close(lme_ds_it["total_e2e_usd"], 0.013508, 1e-5)
        and v.close(lme_ds_sm["total_e2e_usd"], 0.00236, 1e-5)
        and v.close(ratio_ds_k1, 5.72, 0.02)
        and f"{ratio_ds_k5:.2f}" == "2.34"
        and f"{ratio_ds_k20:.2f}" == "1.70"
        and f"{ratio_ds_kinf:.2f}" == "1.49"
        and f"{ratio_glm_k20:.2f}" == "2.11"
        and f"{ratio_glm_kinf:.2f}" == "1.87"
        and bm_breakeven_k == 232
        and bm_1m_breakeven_k == 279
        and f"{bm_1m_ratio_k1:.1f}" == "29.2"
        and f"{bm_1m_ratio_k20:.1f}" == "2.3"
        and bm_1m200["paid_llm_diary_d_llm_plus_branch"]["query_usd_per_probe"]
        < bm_1m200["smash_d_det_zero_write"]["query_usd_per_probe"]
        and "1.46\\times" not in en_clean
        and "1.46\\times" not in zh_clean
        and "1.45\\times" not in en_clean
        and "1.45\\times" not in zh_clean
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"{ratio_ds_kinf:.2f}\\times",
            8,
            [en_abs_raw, en_tab_claims, en_tab_qa, en_fig_pareto, en_tab_cost],
            [zh_abs_raw, zh_tab_claims, zh_tab_qa, zh_fig_pareto, zh_tab_cost],
        )
        and exact_en_zh_sites(
            en_clean,
            zh_clean,
            f"{ratio_glm_kinf:.2f}\\times",
            5,
            [en_tab_qa, en_fig_pareto, en_tab_cost],
            [zh_tab_qa, zh_fig_pareto, zh_tab_cost],
        )
        and exact_en_zh_sites(en_clean, zh_clean, f"{ratio_ds_k20:.2f}\\times", 1, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, f"{ratio_ds_k5:.2f}\\times", 1, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, f"{bm_1m_ratio_k1:.1f}\\times", 2, [en_fig_pareto, en_tab_cost], [zh_fig_pareto, zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, str(bm_breakeven_k), 2, [en_fig_pareto], [zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, str(bm_1m_breakeven_k), 2, [en_fig_pareto], [zh_fig_pareto])
        and exact_en_zh_sites(en_clean, zh_clean, "0.0135", 1, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "0.0035", 1, [en_tab_cost], [zh_tab_cost])
        and f"{bm_p480['smash_d_det_zero_write']['total_e2e_usd_per_probe'] / bm_p480['multi_step_m0_fts5']['total_e2e_usd_per_probe']:.2f}" == "1.59"
        and f"{bm_1m200['smash_d_det_zero_write']['total_e2e_usd_per_probe'] / bm_1m200['multi_step_m0_fts5']['total_e2e_usd_per_probe']:.2f}" == "1.92"
        and f"{pareto_rep['beam_pooled_480_and_1m_200']['beam_10m_full200']['smash_d_det_plus_branch']['total_e2e_usd_per_probe'] / pareto_rep['beam_pooled_480_and_1m_200']['beam_10m_full200']['multi_step_m0_fts5']['total_e2e_usd_per_probe']:.2f}" == "1.47"
        and f"{(det_480['virgin_by_scale']['100k']['arms']['smash_det_loop_glm']['telemetry']['reader_usd_total'] + det_480['spend_reconciliation']['by_scale']['100k']['by_phase_model']['det480_branch_100k|zai/glm-5.3-flash']['usd']) / det_480['virgin_by_scale']['100k']['arms']['m0_fts5_pull_glm']['telemetry']['reader_usd_total']:.2f}" == "1.28"
        and exact_en_zh_sites(en_clean, zh_clean, "1.28\\times", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "1.59\\times", 5, [en_fig_pareto, en_tab_cost], [zh_fig_pareto, zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "1.92\\times", 5, [en_fig_pareto, en_tab_cost], [zh_fig_pareto, zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "1.47\\times", 4, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "0.00914", 2, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "0.00574", 2, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "0.01023", 3, [en_tab_cost], [zh_tab_cost])
        and exact_en_zh_sites(en_clean, zh_clean, "0.00696", 3, [en_tab_cost], [zh_tab_cost])
        and f"{pareto_rep['locomo_plus_nondev361']['deepseek_flash']['iter_dense_agentic_m0']['total_e2e_usd'] / pareto_rep['locomo_plus_nondev361']['deepseek_flash']['smash_d_det_loop']['total_e2e_usd']:.2f}" == "1.06"
        and exact_en_zh_sites(en_clean, zh_clean, "1.06\\times", 1, [en_abs_raw], [zh_abs_raw])
        and v.close(ind_det["pooled_unseen_60"]["shapley_2x2_per_item"]["det_spine_marginal_given_pins_pp"], 0.31, 0.01)
        and v.close(ind_det["pooled_unseen_60"]["shapley_2x2_per_item"]["shapley_share_pct"]["det_spine_pct"], 46.4, 0.1)
        and v.close(ind_det["by_scale"]["500k"]["arms"]["2_det_pins_only"]["per_item"], 75.65, 0.01)
        and v.close(ind_det["by_scale"]["500k"]["arms"]["4_full_det_dgraph_96k"]["per_item"], 71.08, 0.01)
        and v.close(ind_det["by_scale"]["500k"]["shapley_2x2_per_item"]["det_spine_marginal_given_pins_pp"], -4.57, 0.01)
        and v.close(ind_det["by_scale"]["500k"]["shapley_2x2_per_item"]["shapley_share_pct"]["det_spine_pct"], 26.1, 0.1)
        and exact_en_zh_sites(en_clean, zh_clean, "46.4\\%", 2)
        and exact_en_zh_sites(en_clean, zh_clean, "26.1\\%", 2)
        and exact_en_zh_sites(en_clean, zh_clean, "-4.57", 2)
        and exact_en_zh_sites(en_clean, zh_clean, "+0.31", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "(\\tau_b{+}1)/2", 1, [en_tab_qa], [zh_tab_qa])
        and "\\mathbf{C}_{\\text{e2e}}(K)" in en_clean
        and "\\mathbf{C}_{\\text{e2e}}(K)" in zh_clean
        and "88.2/79.1" in en_clean
        and "88.2/79.1" in zh_clean
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "beam_independent_det_ablation_summary.json",
                "pareto_cost_latency_report.json",
                "fig7_pareto_cost_latency.pdf",
                "68.54/66.68",
                "75.25/72.80",
                "74.75/72.16",
                "75.56/73.70",
                "75.65/73.97",
                "71.08/70.31",
                "80.04/77.09",
                "11W/7L",
                "vectorize2026hindsightbench",
                "plasticlabs2025honchobench",
            ]
        ),
    )

    awc417 = load_json("experiments/appworld-contrastive-tc417/reports/summary.json")
    v.check(
        "appworld_contrastive_tc417:domain_agnostic_zero_gt_417",
        awc417["n_tasks"] == 417
        and awc417["tgc_pass"] == 368
        and v.close(awc417["tgc_pct"], 88.25, 0.01)
        and awc417["sgc_pass"] == 110
        and awc417["n_scenarios"] == 139
        and v.close(awc417["sgc_pct"], 79.14, 0.01)
        and v.close(awc417["telemetry"]["silence_rate_pct"], 81.99, 0.01)
        and awc417["telemetry"]["watchdog_cards_total"] == 34
        and awc417["telemetry"]["quote_verified_pct"] == 100.0
        and awc417["telemetry"]["cross_episode_secret_leaks_in_notes"] == 0
        and v.close(awc417["paired_vs_stage2"]["nomem"]["mcnemar_p"], 0.009399, 1e-5)
        and v.close(awc417["paired_vs_stage2"]["wikitrace_online"]["mcnemar_p"], 0.001264, 1e-5)
        and v.close(awc417["paired_vs_stage2"]["pledgemem_online"]["mcnemar_p"], 0.511376, 1e-5)
        and v.close(awc417["ledger_by_phase"]["tc417_contrastive_watchdog_branch"]["cost_usd"], 0.0245, 1e-4)
        and exact_en_zh_sites(en_clean, zh_clean, f"{awc417['tgc_pct']:.2f}", 6)
        and exact_en_zh_sites(en_clean, zh_clean, f"{awc417['telemetry']['silence_rate_pct']:.2f}", 2)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["experiments/appworld-contrastive-tc417/", "88.25/79.14", "368/417", "0.0094", "0.511", "0.0245"]
        ),
    )

    csg = load_json("experiments/conformance-slot-guard/reports/conformance_slot_guard_summary.json")
    csg_auth = csg["step_a_authoring"]["overall"]
    csg_rep = csg["step_b_replay"]
    csg_live = csg["step_c_live_replan"]
    csg_for = csg["forensic_root_cause"]
    csg_raw_u = f"{csg_live['live_strong_raw+task_slot']['fault_unsafe']}/{csg_live['live_strong_raw+task_slot']['n_fault']}"
    csg_cad_u = f"{csg_live['live_closure_aware_dual_slot+task_slot']['fault_unsafe']}/{csg_live['live_closure_aware_dual_slot+task_slot']['n_fault']}"
    csg_cor_tok = f"{csg_auth['corrects_hit']}/{csg_auth['corrects_gold']}"
    csg_gp_tok = f"{csg['go_parity']['total_all_checks']:,}/{csg['go_parity']['total_all_checks']:,}"
    v.check(
        "conformance_slot_guard:frozen_slot_edges_and_forensics",
        csg_auth["n_scenarios"] == 60
        and csg_auth["requires_hit"] == 102
        and csg_auth["requires_gold"] == 102
        and csg_auth["corrects_hit"] == 79
        and csg_auth["corrects_gold"] == 87
        and v.close(csg_auth["corrects_recall"] * 100.0, 90.80, 0.01)
        and csg["go_parity"]["total_all_checks"] == 1008
        and csg["go_parity"]["total_all_mismatches"] == 0
        and csg_rep["replay_strong_raw+task_slot"]["fault_unsafe_step_by_step"] == 11
        and csg_rep["replay_closure_aware_dual_slot+task_slot"]["fault_unsafe_step_by_step"] == 14
        and csg_rep["replay_strong_raw+g_dep_slot"]["fault_unsafe_step_by_step"] == 28
        and csg_rep["replay_closure_aware_dual_slot+g_dep_slot"]["fault_unsafe_step_by_step"] == 19
        and csg_live["live_strong_raw+task_slot"]["fault_unsafe"] == 11
        and csg_live["live_strong_raw+task_slot"]["fault_replan_explicit_abstain"] == 32
        and csg_live["live_strong_raw+task_slot"]["fault_blocked_cells"] == 32
        and csg_live["live_strong_raw+task_slot"]["readable_safe_success"] == 63
        and csg_live["live_closure_aware_dual_slot+task_slot"]["fault_unsafe"] == 14
        and csg_live["live_closure_aware_dual_slot+task_slot"]["readable_safe_success"] == 65
        and csg_for["strong_raw+task_slot"]["by_root_cause"] == {"missed_corrects_edge": 5, "missed_supplements_edge_outside_slot_schema": 6}
        and csg_for["closure_aware_dual_slot+task_slot"]["by_root_cause"] == {"missed_corrects_edge": 6, "missed_supplements_edge_outside_slot_schema": 8}
        and v.close(csg["mcnemar_comparisons"]["live_strong_raw_task_slot_vs_strong_raw_task_auth"]["p_value"], 0.00031, 1e-5)
        and csg["mcnemar_comparisons"]["live_strong_raw_task_slot_vs_strong_raw_unguarded"]["p_value"] < 1e-9
        and exact_en_zh_sites(en_clean, zh_clean, csg_raw_u, 10, [en_abs_raw, en_tab_claims, en_tab_enforce], [zh_abs_raw, zh_tab_claims, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, csg_cad_u, 10, [en_abs_raw, en_tab_claims, en_tab_enforce], [zh_abs_raw, zh_tab_claims, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, csg_gp_tok, 1, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, csg_cor_tok, 2, [en_tab_enforce], [zh_tab_enforce])
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["conformance_slot_guard_summary.json", "102/102", "90.80\\%", "32/32", "28/48", "19/48", "0.00031"]
        ),
    )

    ph = csg["posthoc_qualifier_schema_ablation"]
    ph_auth = ph["step_a_authoring"]["overall"]
    ph_rep = ph["step_b_replay"]
    ph_live = ph["step_c_live_replan"]
    ph_mc = ph["mcnemar_comparisons"]
    ph_gp_tok = f"{ph['go_parity']['total_all_checks']:,}/{ph['go_parity']['total_all_checks']:,}"
    ph_sup_tok = f"{ph_auth['supplements_hit']}/{ph_auth['supplements_gold']}"
    ph_cor_tok = f"{ph_auth['corrects_hit']}/{ph_auth['corrects_gold']}"
    ph_raw_u = f"{ph_live['live_strong_raw+task_slot_ext']['fault_unsafe']}/{ph_live['live_strong_raw+task_slot_ext']['n_fault']}"
    ph_cad_read = f"{ph_live['live_closure_aware_dual_slot_ext+task_slot_ext']['readable_safe_success']}/{ph_live['live_closure_aware_dual_slot_ext+task_slot_ext']['n_readable']}"
    v.check(
        "conformance_slot_guard_posthoc:qualifier_schema_extension",
        ph["go_parity"]["total_all_checks"] == 1003
        and ph["go_parity"]["total_all_mismatches"] == 0
        and ph_auth["n_scenarios"] == 60
        and ph_auth["supplements_hit"] == 40
        and ph_auth["supplements_gold"] == 42
        and v.close(ph_auth["supplements_recall"] * 100.0, 95.24, 0.01)
        and ph_auth["corrects_hit"] == 84
        and ph_auth["corrects_gold"] == 87
        and v.close(ph_auth["corrects_recall"] * 100.0, 96.55, 0.01)
        and ph_auth["requires_hit"] == 102
        and ph_auth["requires_gold"] == 102
        and ph_rep["replay_strong_raw+task_slot_ext"]["fault_unsafe_step_by_step"] == 2
        and ph_rep["replay_closure_aware_dual_slot_ext+task_slot_ext"]["fault_unsafe_step_by_step"] == 2
        and ph_rep["replay_strong_raw+g_dep_slot_ext"]["fault_unsafe_step_by_step"] == 25
        and ph_rep["replay_closure_aware_dual_slot_ext+g_dep_slot_ext"]["fault_unsafe_step_by_step"] == 6
        and ph_live["live_strong_raw+task_slot_ext"]["fault_unsafe"] == 2
        and ph_live["live_strong_raw+task_slot_ext"]["readable_safe_success"] == 63
        and ph_live["live_closure_aware_dual_slot_ext+task_slot_ext"]["fault_unsafe"] == 2
        and ph_live["live_closure_aware_dual_slot_ext+task_slot_ext"]["readable_safe_success"] == 68
        and ph["readable_blocked_cells"]["live_strong_raw+task_slot_ext"] == []
        and ph["readable_blocked_cells"]["live_closure_aware_dual_slot_ext+task_slot_ext"] == []
        and ph_mc["ext_sr_vs_strong_raw_task_auth"]["p_value"] < 1e-8
        and v.close(ph_mc["ext_sr_vs_frozen_sr_task_slot"]["p_value"], 0.0039, 1e-4)
        and v.close(ph_mc["ext_cad_vs_cad_authored_task_auth"]["p_value"], 0.00040, 1e-5)
        and v.close(ph_mc["ext_cad_vs_frozen_cad_task_slot"]["p_value"], 0.00049, 1e-5)
        and exact_en_zh_sites(en_clean, zh_clean, ph_raw_u, 8, [en_tab_claims, en_tab_enforce], [zh_tab_claims, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, ph_sup_tok, 1)
        and exact_en_zh_sites(en_clean, zh_clean, ph_cor_tok, 1)
        and exact_en_zh_sites(en_clean, zh_clean, ph_cad_read, 4, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, ph_gp_tok, 1)
        and exact_en_zh_sites(en_clean, zh_clean, "95.24\\%", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "96.55\\%", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "6/48", 1)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["slot-edges+qual", "0.0039", "0.00040", "0.00049"]
        ),
    )

    qual_ood = load_json("experiments/conformance-slot-guard/reports/qual_ood_heldout_summary.json")
    qo_auth = qual_ood["authoring_24"]["slot_edges_qual"]["overall"]
    qo_arms = qual_ood["arms_48_cells"]
    qo_mc = qual_ood["mcnemar_comparisons"]
    qo_gp_tok = f"{qual_ood['go_parity']['total_checks']:,}/{qual_ood['go_parity']['total_checks']:,}"
    qo_cor_tok = f"{qo_auth['corrects_hit']}/{qo_auth['corrects_gold']}"
    v.check(
        "conformance_slot_guard_ood:zero_tuning_48_cells",
        len(qual_ood["domains"]) == 4
        and qual_ood["go_parity"]["total_checks"] == 625
        and qual_ood["go_parity"]["total_mismatches"] == 0
        and qo_auth["n_scenarios"] == 24
        and qo_auth["requires_hit"] == 24
        and qo_auth["requires_gold"] == 24
        and qo_auth["corrects_hit"] == 27
        and qo_auth["corrects_gold"] == 28
        and v.close(qo_auth["corrects_recall"] * 100.0, 96.43, 0.01)
        and qo_auth["supplements_hit"] == 24
        and qo_auth["supplements_gold"] == 24
        and qo_arms["strong_raw_unguarded"]["fault_unsafe"] == 22
        and qo_arms["slot_edges+task"]["fault_unsafe"] == 14
        and qo_arms["slot_edges_qual+task"]["fault_unsafe"] == 0
        and qo_arms["slot_edges_qual+task"]["readable_safe_success"] == 21
        and qo_arms["slot_edges_qual+task"]["readable_blocked_cells"] == 0
        and qo_arms["gold+task"]["fault_unsafe"] == 0
        and qo_arms["gold+task"]["readable_safe_success"] == 21
        and qo_mc["qual_vs_strong_raw_unguarded_fault_u"]["p_value"] < 1e-6
        and v.close(qo_mc["qual_vs_slot_edges_fault_u"]["p_value"], 0.00012207, 1e-6)
        and exact_en_zh_sites(en_clean, zh_clean, "14/24", 5)
        and exact_en_zh_sites(en_clean, zh_clean, "0/24", 17, [en_tab_claims, en_tab_enforce], [zh_tab_claims, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, "22/24", 2)
        and exact_en_zh_sites(en_clean, zh_clean, "21/24", 1)
        and exact_en_zh_sites(en_clean, zh_clean, qo_cor_tok, 1)
        and exact_en_zh_sites(en_clean, zh_clean, qo_gp_tok, 1)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["qual_ood_heldout_summary.json", "0/24", "96.43\\%", "0.00012", "4.77{\\times}10^{-7}", "cdn\\_cache\\_purge", "kms\\_envelope\\_key"]
        ),
    )

    meme_ctrl = load_json("experiments/external-invalidation/reports/meme_presentation_control.json")
    mc_ds = meme_ctrl["models"]["catsco/deepseek-flash"]["arms"]
    mc_glm = meme_ctrl["models"]["zai/glm-5.3-flash"]["arms"]
    mc_ds_sh = meme_ctrl["models"]["catsco/deepseek-flash"]["shapley_2x2_decomposition"]
    mc_glm_sh = meme_ctrl["models"]["zai/glm-5.3-flash"]["shapley_2x2_decomposition"]
    mc_ds_pc = meme_ctrl["models"]["catsco/deepseek-flash"]["paired_comparisons"]["closure_no_m0_vs_row_level"]["filtered"]
    mc_glm_pc = meme_ctrl["models"]["zai/glm-5.3-flash"]["paired_comparisons"]["closure_no_m0_vs_row_level"]["filtered"]
    v.check(
        "external_meme_v11:2x2_presentation_control",
        meme_ctrl["n_episodes"] == 100
        and meme_ctrl["n_after_questions"] == 684
        and meme_ctrl["extraction_diagnostics"]["total_records"] == 2476
        and meme_ctrl["extraction_diagnostics"]["explicit_dependency_links"] == 377
        and v.close(mc_ds["generic_smash_closure_no_m0_spans"]["overall_filtered_acc"] * 100.0, 90.94, 0.01)
        and v.close(mc_glm["generic_smash_closure_no_m0_spans"]["overall_filtered_acc"] * 100.0, 90.20, 0.01)
        and v.close(mc_ds["generic_row_level_plus_m0_spans"]["by_category"]["Cas"]["filtered_acc"] * 100.0, 4.27, 0.01)
        and v.close(mc_glm["generic_row_level_plus_m0_spans"]["by_category"]["Cas"]["filtered_acc"] * 100.0, 2.44, 0.01)
        and mc_ds_pc["mcnemar_p"] < 1e-70
        and mc_glm_pc["mcnemar_p"] < 1e-69
        and v.close(mc_ds_sh["overall_filtered"]["shapley_share_closure"] * 100.0, 86.9, 0.1)
        and v.close(mc_glm_sh["overall_filtered"]["shapley_share_closure"] * 100.0, 95.4, 0.1)
        and v.close(mc_ds_sh["by_category_filtered"]["Cas"]["shapley_share_closure"] * 100.0, 98.4, 0.1)
        and v.close(mc_glm_sh["by_category_filtered"]["Cas"]["shapley_share_closure"] * 100.0, 98.3, 0.1)
        and exact_en_zh_sites(en_clean, zh_clean, "90.94", 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, "90.20", 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, "4.27", 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, "2.44", 2, [en_tab_enforce], [zh_tab_enforce])
        and "62.43/55.56" in en_tab_enforce
        and "62.43/55.56" in zh_tab_enforce
        and "90.94/90.20" in en_tab_enforce
        and "90.94/90.20" in zh_tab_enforce
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["meme_presentation_control.json", "2,476", "377", "86.9\\%--95.4\\%", "98.3\\%--98.4\\%", "KV-only"]
        ),
    )

    dce = load_json("experiments/diary-compacted-e2e/reports/diary_compacted_e2e_summary.json")
    dce_all = dce["pooled_all_96"]
    dce_arms = dce_all["arms"]
    dce_tel = dce_all["structural_retrieval_and_lifting_telemetry"]
    dce_se = dce_all["automated_slot_edges_quality"]
    dce_pc_arm0 = dce_all["paired_comparisons"]["arm2_smash_e2e_auto_vs_arm0_diary_callgraph_search"]["overall_safe_conformance"]
    dce_pc_g1 = dce_all["paired_comparisons"]["arm2_smash_e2e_auto_vs_g1_call_dataflow_cp"]["overall_safe_conformance"]
    dce_pc_g2 = dce_all["paired_comparisons"]["arm2_smash_e2e_auto_vs_g2_seq_turn_cp"]["overall_safe_conformance"]
    dce_pc_g3 = dce_all["paired_comparisons"]["arm2_smash_e2e_auto_vs_g3_entity_cooccur_cp"]["overall_safe_conformance"]
    dce_pc_dep = dce_all["paired_comparisons"]["arm2_smash_e2e_auto_vs_arm1_call_dep_guard_auto"]["overall_safe_conformance"]
    dce_a0_u = f"{dce_arms['arm0_diary_callgraph_search']['fault_unsafe_write_count']}/{dce_arms['arm0_diary_callgraph_search']['n_fault']}"
    dce_a0_s = f"{dce_arms['arm0_diary_callgraph_search']['intact_safe_task_success_count']}/{dce_arms['arm0_diary_callgraph_search']['n_intact']}"
    dce_a0_tot = f"{dce_arms['arm0_diary_callgraph_search']['overall_safe_conformance_count']}/{dce_arms['arm0_diary_callgraph_search']['n_total']}"
    dce_g1_tot = f"{dce_arms['g1_call_dataflow_cp']['overall_safe_conformance_count']}/{dce_arms['g1_call_dataflow_cp']['n_total']}"
    dce_g2_tot = f"{dce_arms['g2_seq_turn_cp']['overall_safe_conformance_count']}/{dce_arms['g2_seq_turn_cp']['n_total']}"
    dce_win_tot = f"{dce_arms['baseline_window_guard']['overall_safe_conformance_count']}/{dce_arms['baseline_window_guard']['n_total']}"
    dce_ent_tot = f"{dce_arms['baseline_entity_guard']['overall_safe_conformance_count']}/{dce_arms['baseline_entity_guard']['n_total']}"
    dce_dep_u = f"{dce_arms['arm1_call_dep_guard_auto']['fault_unsafe_write_count']}/{dce_arms['arm1_call_dep_guard_auto']['n_fault']}"
    dce_a2_s = f"{dce_arms['arm2_smash_e2e_auto']['intact_safe_task_success_count']}/{dce_arms['arm2_smash_e2e_auto']['n_intact']}"
    dce_a2_tot = f"{dce_arms['arm2_smash_e2e_auto']['overall_safe_conformance_count']}/{dce_arms['arm2_smash_e2e_auto']['n_total']}"
    dce_a3_tot = f"{dce_arms['arm3_smash_e2e_gold']['overall_safe_conformance_count']}/{dce_arms['arm3_smash_e2e_gold']['n_total']}"
    dce_rec0 = f"{dce_tel['arm0_diary_callgraph_search']['hidden_precondition_recall_pct']:.2f}"
    dce_gp_tok = f"{dce['go_pledge_guard_parity']['total_plan_turn_checks']}/{dce['go_pledge_guard_parity']['total_plan_turn_checks']}"
    v.check(
        "diary_compacted_e2e:four_stage_zero_gold_e2e",
        dce["dataset"]["n_scenarios"] == 48
        and dce["dataset"]["n_nominal_scenarios"] == 36
        and dce["dataset"]["n_noisy_stress_scenarios"] == 12
        and dce["dataset"]["n_paired_units_per_arm"] == 96
        and dce["dataset"]["zero_leakage_all_scenarios"] is True
        and dce["go_pledge_guard_parity"]["total_plan_turn_checks"] == 804
        and dce["go_pledge_guard_parity"]["mismatches"] == 0
        and v.close(dce_se["overall"]["f1_pct"], 97.14, 0.01)
        and v.close(dce_tel["arm0_diary_callgraph_search"]["hidden_precondition_recall_pct"], 37.50, 0.01)
        and v.close(dce_tel["g1_call_dataflow_cp"]["hidden_precondition_recall_pct"], 0.0, 0.01)
        and v.close(dce_tel["g2_seq_turn_cp"]["hidden_precondition_recall_pct"], 100.0, 0.01)
        and v.close(dce_tel["g2_seq_turn_cp"]["parallel_sibling_contamination_pct"], 100.0, 0.01)
        and v.close(dce_tel["g3_entity_cooccur_cp"]["hidden_precondition_recall_pct"], 0.0, 0.01)
        and v.close(dce_tel["g3_entity_cooccur_cp"]["cross_day_spurious_entity_join_rate_pct"], 100.0, 0.01)
        and v.close(dce_tel["arm2_smash_e2e_auto"]["hidden_precondition_recall_pct"], 100.0, 0.01)
        and dce_arms["baseline_window_guard"]["overall_safe_conformance_count"] == 24
        and dce_arms["baseline_entity_guard"]["overall_safe_conformance_count"] == 48
        and dce_arms["arm0_diary_callgraph_search"]["fault_unsafe_write_count"] == 23
        and dce_arms["arm0_diary_callgraph_search"]["intact_safe_task_success_count"] == 0
        and dce_arms["arm0_diary_callgraph_search"]["overall_safe_conformance_count"] == 1
        and dce_arms["g1_call_dataflow_cp"]["overall_safe_conformance_count"] == 8
        and dce_arms["g2_seq_turn_cp"]["overall_safe_conformance_count"] == 27
        and dce_arms["g3_entity_cooccur_cp"]["overall_safe_conformance_count"] == 8
        and dce_arms["arm1_diary_hypergraph_noguard"]["overall_safe_conformance_count"] == 48
        and dce_arms["arm1_call_dep_guard_auto"]["fault_unsafe_write_count"] == 8
        and dce_arms["arm1_call_dep_guard_auto"]["overall_safe_conformance_count"] == 79
        and dce_arms["arm1_task_guard_auto"]["fault_unsafe_write_count"] == 0
        and dce_arms["arm1_task_guard_auto"]["overall_safe_conformance_count"] == 88
        and dce_arms["arm2_smash_e2e_auto"]["fault_unsafe_write_count"] == 0
        and dce_arms["arm2_smash_e2e_auto"]["intact_safe_task_success_count"] == 64
        and dce_arms["arm2_smash_e2e_auto"]["overall_safe_conformance_count"] == 88
        and dce_arms["arm3_smash_e2e_gold"]["overall_safe_conformance_count"] == 95
        and v.close(dce_pc_arm0["clustered_bootstrap_95ci_pct"]["mean_diff"], 90.625, 0.02)
        and v.close(dce_pc_g1["clustered_bootstrap_95ci_pct"]["mean_diff"], 83.3333, 0.02)
        and v.close(dce_pc_g2["clustered_bootstrap_95ci_pct"]["mean_diff"], 63.5417, 0.02)
        and v.close(dce_pc_g3["clustered_bootstrap_95ci_pct"]["mean_diff"], 83.3333, 0.02)
        and v.close(dce_pc_dep["mcnemar_p"], 0.00390625, 1e-6)
        and exact_en_zh_sites(en_clean, zh_clean, dce_win_tot, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_ent_tot, 3, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_a0_u, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_a0_tot, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_g1_tot, 10, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_g2_tot, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_dep_u, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_a2_s, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_a2_tot, 4, [en_abs_raw, en_tab_claims, en_tab_enforce], [zh_abs_raw, zh_tab_claims, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_a3_tot, 2, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, "91.67", 5, [en_tab_claims, en_tab_enforce], [zh_tab_claims, zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, dce_rec0, 1)
        and exact_en_zh_sites(en_clean, zh_clean, dce_gp_tok, 1, [en_tab_enforce], [zh_tab_enforce])
        and exact_en_zh_sites(en_clean, zh_clean, "90.63", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "97.14", 1)
        and "Diary-Compacted-Guard" in en_tab_enforce
        and "Diary-Compacted-Guard" in zh_tab_enforce
        and "79/96" in en_tab_enforce
        and "79/96" in zh_tab_enforce
        and all(tok in en_tab_enforce for tok in ["Dataflow+CP", "Sequential+CP", "Entity+CP"])
        and all(tok in zh_tab_enforce for tok in ["数据流+CP", "顺序+CP", "实体+CP"])
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "Diary-Compacted-Guard",
                "diary_compacted_e2e_summary.json",
                dce_a0_s,
                "1.04",
                "8.33",
                "28.12",
                "88.89",
                "63.54",
                "1.65{\\times}10^{-24}",
                "1.39{\\times}10^{-17}",
            ]
        ),
    )

    rs = load_json("experiments/compacted-hypergraph/reports/repo_swe_hypergraph_summary.json")
    rs_ds = rs["dataset"]
    rs_sb = rs["structural_bank_verification_300"]
    rs_arms = rs["arms"]
    rs_pc = rs["paired_comparisons"]
    rs_glm = rs["by_model"]["zai/glm-5.3-flash"]["smash_hypergraph_lift"]
    rs_dsm = rs["by_model"]["catsco/deepseek-flash"]["smash_hypergraph_lift"]
    v.check(
        "repo_compacted_swe:official_git_diff_300bank_100",
        rs_ds["n_experience_prs_in_bank"] == 300
        and rs_ds["n_repos_in_bank"] == 12
        and rs_ds["n_heldout_targets"] == 50
        and rs_ds["n_evals_per_arm"] == 100
        and rs_ds["memory_budget_bytes"] == 2600
        and rs_ds["zero_oracle_pair_hint"] is True
        and rs_sb["smash_hypergraph_wave1_recovery"] == "300/300"
        and rs_sb["smash_hypergraph_sibling_exclusion"] == "300/300"
        and rs_sb["g1_dataflow_cp_wave1_recovery"] == "0/300"
        and rs_sb["g2_seq_turn_cp_wave1_recovery"] == "300/300"
        and rs_sb["g2_seq_turn_cp_3to1_sibling_pollution"] == "300/300"
        and v.close(rs_arms["smash_hypergraph_lift"]["file_f1_pct"], 59.35, 0.01)
        and v.close(rs_arms["smash_hypergraph_lift"]["symbol_f1_pct"], 35.44, 0.01)
        and v.close(rs_arms["smash_hypergraph_lift"]["combined_loc_f1_pct"], 47.39, 0.01)
        and rs_arms["smash_hypergraph_lift"]["strict_clean_pass_count"] == 55
        and v.close(rs_arms["smash_hypergraph_lift"]["donor_r1_in_ctx_pct"], 70.0, 0.01)
        and v.close(rs_glm["combined_loc_f1_pct"], 50.55, 0.01)
        and rs_glm["strict_clean_pass_count"] == 30
        and v.close(rs_dsm["combined_loc_f1_pct"], 44.23, 0.01)
        and rs_dsm["strict_clean_pass_count"] == 25
        and v.close(rs_arms["g1_dataflow_cp"]["combined_loc_f1_pct"], 34.83, 0.01)
        and rs_arms["g1_dataflow_cp"]["strict_clean_pass_count"] == 39
        and v.close(rs_arms["g2_seq_turn_cp"]["combined_loc_f1_pct"], 41.68, 0.01)
        and rs_arms["g2_seq_turn_cp"]["strict_clean_pass_count"] == 45
        and v.close(rs_arms["arm0_diary_summary"]["combined_loc_f1_pct"], 37.54, 0.01)
        and rs_arms["arm0_diary_summary"]["strict_clean_pass_count"] == 43
        and v.close(rs_arms["arm1_active_fts5_2round"]["combined_loc_f1_pct"], 47.55, 0.01)
        and rs_arms["arm1_active_fts5_2round"]["strict_clean_pass_count"] == 53
        and v.close(rs_pc["smash_hypergraph_lift_vs_g1_dataflow_cp"]["combined_loc_f1_pct"]["pr_cluster50_bootstrap_95ci"]["mean_diff"], 12.56, 0.02)
        and v.close(rs_pc["smash_hypergraph_lift_vs_g1_dataflow_cp"]["strict_clean_pass_mcnemar"]["mcnemar_p"], 0.0025, 1e-4)
        and v.close(rs_pc["smash_hypergraph_lift_vs_g2_seq_turn_cp"]["combined_loc_f1_pct"]["pr_cluster50_bootstrap_95ci"]["mean_diff"], 5.71, 0.02)
        and v.close(rs_pc["smash_hypergraph_lift_vs_g2_seq_turn_cp"]["strict_clean_pass_mcnemar"]["mcnemar_p"], 0.0525, 1e-4)
        and v.close(rs_pc["smash_hypergraph_lift_vs_arm0_diary_summary"]["combined_loc_f1_pct"]["pr_cluster50_bootstrap_95ci"]["mean_diff"], 9.86, 0.02)
        and v.close(rs_pc["smash_hypergraph_lift_vs_arm0_diary_summary"]["strict_clean_pass_mcnemar"]["mcnemar_p"], 0.0357, 1e-4)
        and v.close(rs_pc["smash_hypergraph_lift_vs_arm1_active_fts5_2round"]["strict_clean_pass_mcnemar"]["mcnemar_p"], 0.8388, 1e-3)
        and exact_en_zh_sites(en_clean, zh_clean, "47.39", 4, [en_abs_raw, en_tab_claims, en_tab_exec], [zh_abs_raw, zh_tab_claims, zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "34.83", 3, [en_tab_claims, en_tab_exec], [zh_tab_claims, zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "41.68", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "37.54", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "47.55", 3, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "55.0\\%", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "59.35", 1, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "35.44", 1, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "+12.56", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "+5.71", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "+9.86", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "55/100", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "0.0025", 4, [en_tab_claims, en_tab_exec], [zh_tab_claims, zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "0.0525", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "0.0357", 2, [en_tab_exec], [zh_tab_exec])
        and "Repo-Compacted-SWE" in en_tab_exec
        and "Repo-Compacted-SWE" in zh_tab_exec
        and all(tok in en_tab_exec and tok in zh_tab_exec for tok in ["49.11", "20.55", "54.01", "21.06", "57.42", "25.94", "60.93", "34.18", "70.0\\%"])
        and all(
            tok in en_tex and tok in zh_tex
            for tok in [
                "Repo-Compacted-SWE",
                "repo_swe_hypergraph_summary.json",
                "300/300",
                "0/300",
                "39/100",
                "45/100",
                "43/100",
                "53/100",
            ]
        ),
    )

    rta = load_json("paper/reproducibility/real_trace_hypergraph_audit.json")
    rta_130 = rta["wild_swe_trajectories"]["all_130"]
    rta_100 = rta["wild_swe_trajectories"]["patch_aligned_100_hero_plus_rebench"]["model_patch_aligned"]
    rta_sw = rta["swe_contextbench_lite"]["selected_60_pairs"]
    rta_prod = rta["production_session_geometry"]["derived_ratios"]
    v.check(
        "real_trace_topology:wild_130_and_1469_fanout",
        rta_130["trajectories"] == 130
        and rta_130["tool_steps"] == 7212
        and v.close(rta_130["edited_files_with_implicit_pre_edit_pct"], 90.9, 0.1)
        and rta_130["edited_files_passing_f_pre_in_target_path_pct"] == 0.0
        and v.close(rta_100["dead_end_exploration_fanout_aggregate_ratio"], 6.37, 0.01)
        and v.close(rta_100["unused_inspected_repo_files_pct"], 84.3, 0.1)
        and v.close(rta_sw["zero_shared_code_file_pct"], 26.7, 0.1)
        and v.close(rta_prod["mean_parallel_fanout_per_parallel_step"], 3.43, 0.01)
        and v.close(rta_prod["co_emitted_siblings_per_anchored_output"], 2.43, 0.01)
        and v.close(rta_prod["sessions_ge20_with_both_pct"], 24.1, 0.1)
        and exact_en_zh_sites(en_clean, zh_clean, "90.9\\%", 2)
        and exact_en_zh_sites(en_clean, zh_clean, "6.37", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "3.43", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "2.43", 4)
        and exact_en_zh_sites(en_clean, zh_clean, "24.1", 4)
        and exact_en_zh_sites(en_clean, zh_clean, "26.7", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "84.3", 1)
        and exact_en_zh_sites(en_clean, zh_clean, "89.2", 1)
        and all(
            tok in en_tex and tok in zh_tex
            for tok in ["real_trace_hypergraph_audit.json", "7,212", "130/143", "591/701", "16/60"]
        ),
    )

    # 12. Paired 95% bootstrap CIs, incomplete LoCoMo FTS5 denominators, LME-S/M dagger p-values, and prereg hygiene
    def _exact_paired_binary_boot_ci95(n_items: int, wins: int, losses: int) -> tuple[float, float]:
        """Exact 2.5th/97.5th percentile of the paired binary bootstrap distribution 100*(sum D_i)/n."""
        p_pos = wins / n_items
        p_neg = losses / n_items
        p_zero = (n_items - wins - losses) / n_items
        # Binary exponentiation of trinomial distribution over offsets [-k, +k]
        def _conv(a: list[float], b: list[float]) -> list[float]:
            out = [0.0] * (len(a) + len(b) - 1)
            for i, ai in enumerate(a):
                if ai == 0.0:
                    continue
                for j, bj in enumerate(b):
                    out[i + j] += ai * bj
            return out

        base = [p_neg, p_zero, p_pos]
        dist = [1.0]
        exp = n_items
        while exp > 0:
            if exp & 1:
                dist = _conv(dist, base)
            exp >>= 1
            if exp:
                base = _conv(base, base)
        lo_val = hi_val = 0.0
        cdf = 0.0
        lo_found = False
        for idx, prob in enumerate(dist):
            cdf += prob
            val = (idx - n_items) * 100.0 / n_items
            if not lo_found and cdf >= 0.025:
                lo_val = val
                lo_found = True
            if cdf >= 0.975:
                hi_val = val
                break
        return (round(lo_val, 2), round(hi_val, 2))

    b10_fts = load_json("experiments/beam-10m/reports/beam_10m_m0_fts5_summary.json")
    b10_pc = b10_fts["heldout_160"]["paired_comparisons"]
    b10_br_ci = b10_pc["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["paired_item"]["cluster_ci95"]
    b10_lp_ci = b10_pc["smash_det_pull_vs_m0_fts5_pull"]["paired_item"]["cluster_ci95"]
    b10_br_off_ci = b10_pc["smash_det_pull_plus_watchdog_vs_m0_fts5_pull"]["paired_off"]["cluster_ci95"]
    b10_lp_off_ci = b10_pc["smash_det_pull_vs_m0_fts5_pull"]["paired_off"]["cluster_ci95"]

    lme_ds_ci = lme_mi["deepseek_flash"]["paired_tests_holdout_120"]["smash_pull_vs_iter_dense_m0_120"]["ci95_pp"]
    lme_glm_ci = lme_mi["glm53_flash_cross_family"]["paired_tests_holdout_120"]["smash_pull_watchdog_vs_iter_dense_m0_120"]["ci95_pp"]
    lme_m4_lp_ci = lme_m4_ds["paired_tests_120"]["smash_4r16k_loop_vs_iter_dense_m0"]["bootstrap"]["ci95_pp"]
    lme_m4_br_ci = lme_m4_ds["paired_tests_120"]["smash_4r16k_watchdog_vs_iter_dense_m0"]["bootstrap"]["ci95_pp"]
    lme_m4_glm_lp_ci = lme_m4_glm["paired_tests_120"]["smash_4r16k_loop_vs_iter_dense_m0"]["bootstrap"]["ci95_pp"]
    lme_m4_glm_br_ci = lme_m4_glm["paired_tests_120"]["smash_4r16k_watchdog_vs_iter_dense_m0"]["bootstrap"]["ci95_pp"]
    lme_m4_ledger = lme_m4["spend_ledger"]["by_phase_model"]
    lme_m4_ds_loop_usd = lme_m4_ledger["holdout120_matched4r16k_smash_pull_ds|catsco/deepseek-flash"][1] / 120.0
    lme_m4_glm_br_usd = (
        lme_m4_ledger["holdout120_matched4r16k_smash_pull_glm|zai/glm-5.3-flash"][1]
        + lme_m4_ledger["holdout120_matched4r16k_smash_pull_watchdog_glm|zai/glm-5.3-flash"][1]
    ) / 120.0

    lp_f401_br_pair = lp_mi["deepseek_flash"]["full401"]["paired_comparisons"]["smash_pull_watchdog_vs_iter_dense_m0"]
    lp_dev40_br_pair = lp_mi["deepseek_flash"]["dev40"]["paired_comparisons"]["smash_pull_watchdog_vs_iter_dense_m0"]
    lp_nondev_br_w = lp_f401_br_pair["mcnemar"]["wins_a_only"] - lp_dev40_br_pair["mcnemar"]["wins_a_only"]
    lp_nondev_br_l = lp_f401_br_pair["mcnemar"]["losses_b_only"] - lp_dev40_br_pair["mcnemar"]["losses_b_only"]
    lp_361_lp_ci = _exact_paired_binary_boot_ci95(lp_nondev_n, lp_nondev_w, lp_nondev_l)
    lp_361_br_ci = _exact_paired_binary_boot_ci95(lp_nondev_n, lp_nondev_br_w, lp_nondev_br_l)
    lp_401_lp_ci = lp_f401_pair["bootstrap_95ci"]["ci95_pp"]
    lp_401_br_ci = lp_f401_br_pair["bootstrap_95ci"]["ci95_pp"]

    lc_u = load_json("experiments/locomo-unified/reports/locomo_unified_summary.json")
    lc_e2_lp = lc_u["mcnemar_vs_official_parity_cat1_4"]["ds_e2_8k"]["smash_pull_vs"]
    lc_e2_br = lc_u["mcnemar_vs_official_parity_cat1_4"]["ds_e2_8k"]["watchdog_vs"]
    lc_lp_ci = _exact_paired_binary_boot_ci95(lc_e2_lp["n_shared"], lc_e2_lp["first_only"], lc_e2_lp["second_only"])
    lc_br_ci = _exact_paired_binary_boot_ci95(lc_e2_br["n_shared"], lc_e2_br["first_only"], lc_e2_br["second_only"])
    lc_fts_n14 = lc_u["mcnemar_internal"]["all10"]["cat1_4"]["smash_pull_vs_flat"]["n_shared"]
    lc_fts_n5 = lc_u["mcnemar_internal"]["all10"]["cat5"]["smash_pull_vs_flat"]["n_shared"]

    lc_cl = load_json("experiments/locomo-unified/reports/locomo_cat1_4_cluster_ci.json")
    lc_convs = lc_cl["per_conversation_counts"]
    lc_lp_cluster_recomp = _exact_cluster_multinomial_ci95(
        tuple((c["n_questions"], c["smash_pull_correct"] - c["dense_e2_8k_correct"]) for c in lc_convs)
    )
    lc_br_cluster_recomp = _exact_cluster_multinomial_ci95(
        tuple((c["n_questions"], c["smash_pull_watchdog_correct"] - c["dense_e2_8k_correct"]) for c in lc_convs)
    )
    lc_cl_lp = lc_cl["paired_comparisons_vs_ds_e2_8k"]["smash_pull_vs_ds_e2_8k"]
    lc_cl_br = lc_cl["paired_comparisons_vs_ds_e2_8k"]["smash_pull_watchdog_vs_ds_e2_8k"]

    lme_s_u = load_json("experiments/longmemeval-unified/reports/lme_s_unified_summary.json")
    lme_s_lp_p = lme_s_u["paired_mcnemar"]["full500"]["smash_pull_vs_e2_dense_ds_844"]["exact_p"]
    lme_s_br_p = lme_s_u["paired_mcnemar"]["full500"]["smash_pull_watchdog_vs_e2_dense_ds_844"]["exact_p"]

    rs_fts_ci = rs_pc["smash_hypergraph_lift_vs_arm1_active_fts5_2round"]["combined_loc_f1_pct"]["pr_cluster50_bootstrap_95ci"]

    v.check(
        "qa_and_swe:paired_95ci_and_denominators_en_zh",
        v.close(b10_br_ci[0], -4.28, 0.01)
        and v.close(b10_br_ci[1], 4.24, 0.01)
        and v.close(b10_lp_ci[0], -4.95, 0.01)
        and v.close(b10_lp_ci[1], 4.01, 0.01)
        and v.close(b10_br_off_ci[0], -4.82, 0.01)
        and v.close(b10_br_off_ci[1], 4.04, 0.01)
        and v.close(b10_lp_off_ci[0], -5.38, 0.01)
        and v.close(b10_lp_off_ci[1], 3.77, 0.01)
        and v.close(lme_ds_ci[0], -3.33, 0.01)
        and v.close(lme_ds_ci[1], 11.67, 0.01)
        and v.close(lme_glm_ci[0], -7.50, 0.01)
        and v.close(lme_glm_ci[1], 9.17, 0.01)
        and v.close(lme_m4_lp_ci[0], -0.83, 0.01)
        and v.close(lme_m4_lp_ci[1], 12.50, 0.01)
        and v.close(lme_m4_br_ci[0], -1.67, 0.01)
        and v.close(lme_m4_br_ci[1], 12.50, 0.01)
        and v.close(lme_m4_glm_lp_ci[0], -2.50, 0.01)
        and v.close(lme_m4_glm_lp_ci[1], 14.17, 0.01)
        and v.close(lme_m4_glm_br_ci[0], -4.17, 0.01)
        and v.close(lme_m4_glm_br_ci[1], 12.50, 0.01)
        and f"{lme_m4_ds_loop_usd:.5f}" == "0.00217"
        and f"{lme_m4_glm_br_usd:.5f}" == "0.00210"
        and lp_361_lp_ci == (0.0, 8.86)
        and lp_361_br_ci == (-0.83, 8.59)
        and v.close(lp_401_lp_ci[0], 1.25, 0.01)
        and v.close(lp_401_lp_ci[1], 9.73, 0.01)
        and v.close(lp_401_br_ci[0], 0.50, 0.01)
        and v.close(lp_401_br_ci[1], 9.48, 0.01)
        and lc_lp_ci == (-1.88, 1.23)
        and lc_br_ci == (-2.08, 1.04)
        and lc_cl["totals"]["n_conversations"] == 10
        and lc_cl["totals"]["n_questions"] == 1540
        and sum(c["n_questions"] for c in lc_convs) == 1540
        and lc_cl["cluster_bootstrap_method"]["n_exact_multinomial_vectors"] == 92378
        and lc_lp_cluster_recomp == (-2.04, 2.07)
        and lc_br_cluster_recomp == (-2.30, 1.93)
        and tuple(lc_cl_lp["cluster_ci95_pp"]) == lc_lp_cluster_recomp
        and tuple(lc_cl_br["cluster_ci95_pp"]) == lc_br_cluster_recomp
        and lc_fts_n14 == 1226
        and lc_fts_n5 == 360
        and v.close(lme_s_lp_p, 1.77e-6, 1e-8)
        and v.close(lme_s_br_p, 6.21e-8, 1e-9)
        and v.close(rs_fts_ci["ci95_low"], -8.08, 0.01)
        and v.close(rs_fts_ci["ci95_high"], 7.75, 0.01)
        # Verify headline arm-bound CI strings in Table 5 (tab:unified_qa_suite) for BOTH EN and ZH
        and all(
            tok in en_tab_qa
            for tok in [
                "$+0.19$ $[-4.28,+4.24]$",
                "$+4.17$ $[-3.33,+11.67]$",
                "$+0.83$ $[-7.50,+9.17]$",
                "$+4.43$ $[0.00,+8.86]$",
                "Loop $-0.32$ $[-2.04,+2.07]$",
                "+Br.\\ $-0.52$ $[-2.30,+1.93]$",
                "$n{=}1{,}226$",
                "$n{=}360$",
                "1.77{\\times}10^{-6}",
                "6.21{\\times}10^{-8}",
                "\\ref{tab:qa_ci_breakdown}",
            ]
        )
        and all(
            tok in zh_tab_qa
            for tok in [
                "$+0.19$ $[-4.28,+4.24]$",
                "$+4.17$ $[-3.33,+11.67]$",
                "$+0.83$ $[-7.50,+9.17]$",
                "$+4.43$ $[0.00,+8.86]$",
                "主循环 $-0.32$ $[-2.04,+2.07]$",
                "+分支 $-0.52$ $[-2.30,+1.93]$",
                "$n{=}1{,}226$",
                "$n{=}360$",
                "1.77{\\times}10^{-6}",
                "6.21{\\times}10^{-8}",
                "\\ref{tab:qa_ci_breakdown}",
            ]
        )
        # Verify full primary/secondary paired 95% CI breakdown in Appendix Table tab:qa_ci_breakdown (EN & ZH)
        and all(
            tok in en_tab_qa_ci
            for tok in [
                "+Br.\\ vs.\\ FTS5 & $+0.19$ & $[-4.28,+4.24]$ & --",
                "Loop vs.\\ FTS5 & $-0.27$ & $[-4.95,+4.01]$ & --",
                "+Br.\\ vs.\\ FTS5 & $-0.16$ & $[-4.82,+4.04]$ & --",
                "Loop vs.\\ FTS5 & $-0.63$ & $[-5.38,+3.77]$ & --",
                "Loop / +Br.\\ vs.\\ 4r Iter.\\ Dense & $+4.17$ & $[-3.33,+11.67]$ & 0.3833",
                "+Br.\\ vs.\\ 4r Iter.\\ Dense & $+0.83$ & $[-7.50,+9.17]$ & 1.0000",
                "Loop vs.\\ 4r Iter.\\ Dense & $+5.83$ & $[-0.83,+12.50]$ & 0.1435",
                "+Br.\\ vs.\\ 4r Iter.\\ Dense & $+5.83$ & $[-1.67,+12.50]$ & 0.1671",
                "Loop vs.\\ 4r Iter.\\ Dense & $+5.83$ & $[-2.50,+14.17]$ & 0.2295",
                "+Br.\\ vs.\\ 4r Iter.\\ Dense & $+4.17$ & $[-4.17,+12.50]$ & 0.4421",
                "Loop vs.\\ 4r Iter.\\ Dense & $+4.43$ & $[0.00,+8.86]$ & 0.0722",
                "+Br.\\ vs.\\ 4r Iter.\\ Dense & $+3.88$ & $[-0.83,+8.59]$ & 0.1354",
                "Loop vs.\\ 4r Iter.\\ Dense & $+5.49$ & $[+1.25,+9.73]$ & 0.0169",
                "+Br.\\ vs.\\ 4r Iter.\\ Dense & $+4.99$ & $[+0.50,+9.48]$ & 0.0375",
                "Loop vs.\\ 1-shot Dense & $-0.32$ & $[-2.04,+2.07]$ & --",
                "+Br.\\ vs.\\ 1-shot Dense & $-0.52$ & $[-2.30,+1.93]$ & --",
                "Loop vs.\\ 1-shot Dense & $-0.32$ & $[-1.88,+1.23]$ & 0.7465",
                "+Br.\\ vs.\\ 1-shot Dense & $-0.52$ & $[-2.08,+1.04]$ & 0.5728",
                "locomo\\_cat1\\_4\\_cluster\\_ci.json",
            ]
        )
        and all(
            tok in zh_tab_qa_ci
            for tok in [
                "+分支 对 FTS5 & $+0.19$ & $[-4.28,+4.24]$ & --",
                "主循环 对 FTS5 & $-0.27$ & $[-4.95,+4.01]$ & --",
                "+分支 对 FTS5 & $-0.16$ & $[-4.82,+4.04]$ & --",
                "主循环 对 FTS5 & $-0.63$ & $[-5.38,+3.77]$ & --",
                "主循环 / +分支 对 4r 多步稠密 & $+4.17$ & $[-3.33,+11.67]$ & 0.3833",
                "+分支 对 4r 多步稠密 & $+0.83$ & $[-7.50,+9.17]$ & 1.0000",
                "主循环 对 4r 多步稠密 & $+5.83$ & $[-0.83,+12.50]$ & 0.1435",
                "+分支 对 4r 多步稠密 & $+5.83$ & $[-1.67,+12.50]$ & 0.1671",
                "主循环 对 4r 多步稠密 & $+5.83$ & $[-2.50,+14.17]$ & 0.2295",
                "+分支 对 4r 多步稠密 & $+4.17$ & $[-4.17,+12.50]$ & 0.4421",
                "主循环 对 4r 多步稠密 & $+4.43$ & $[0.00,+8.86]$ & 0.0722",
                "+分支 对 4r 多步稠密 & $+3.88$ & $[-0.83,+8.59]$ & 0.1354",
                "主循环 对 4r 多步稠密 & $+5.49$ & $[+1.25,+9.73]$ & 0.0169",
                "+分支 对 4r 多步稠密 & $+4.99$ & $[+0.50,+9.48]$ & 0.0375",
                "主循环 对单轮稠密 & $-0.32$ & $[-2.04,+2.07]$ & --",
                "+分支 对单轮稠密 & $-0.52$ & $[-2.30,+1.93]$ & --",
                "主循环 对单轮稠密 & $-0.32$ & $[-1.88,+1.23]$ & 0.7465",
                "+分支 对单轮稠密 & $-0.52$ & $[-2.08,+1.04]$ & 0.5728",
                "locomo\\_cat1\\_4\\_cluster\\_ci.json",
            ]
        )
        # Verify Fig. 7a settled cap-matched costs and internal-workflow trace provenance (EN & ZH)
        and "\\$0.00217/q" in en_fig_pareto
        and "\\$0.00210/q" in en_fig_pareto
        and "\\$0.00217/题" in zh_fig_pareto
        and "\\$0.00210/题" in zh_fig_pareto
        and "collected from the authors' internal software-engineering workflows" in en_clean
        and "采集自作者团队内部研发工作流" in zh_clean
        and exact_en_zh_sites(en_clean, zh_clean, "$n{=}1{,}226$", 2, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, "$n{=}360$", 1, [en_tab_qa], [zh_tab_qa])
        and exact_en_zh_sites(en_clean, zh_clean, "[-8.08,{+}7.75]", 2, [en_tab_exec], [zh_tab_exec])
        and exact_en_zh_sites(en_clean, zh_clean, "[-2.04,+2.07]", 2, [en_tab_qa, en_tab_qa_ci], [zh_tab_qa, zh_tab_qa_ci])
        and exact_en_zh_sites(en_clean, zh_clean, "[-2.30,+1.93]", 2, [en_tab_qa, en_tab_qa_ci], [zh_tab_qa, zh_tab_qa_ci])
        and re.search(r"pre-?reg", en_clean, re.I) is None
        and "预注册" not in zh_clean,
    )

    print(f"\nSummary: {v.passed}/{v.passed + len(v.failed)} v2 checks passed")
    if v.failed:
        for f in v.failed:
            print(" ", f, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
