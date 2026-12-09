"""End-to-end runner & report builder for Track A:
1. Study 1: Real-LLM Compacted Coding Hypergraph Benchmark (`Compacted-SWE`, 10 dev + 50 held-out
   real SWE-ContextBench Lite PR pairs x 4 matched-budget arms x 2 models:
   `catsco/deepseek-flash` and `zai/glm-5.3-flash`).
2. Study 2: AppWorld Live Execution (`AppWorld-24` Stratified `TC-dev`, `catsco/deepseek-flash`)
   with `<400 B` quote-pinned Contrastive Watchdog Cards vs cached `Det v2.1` and `R56 Raw-Pull`.

Writes final reports strictly to:
- `experiments/compacted-hypergraph/reports/compacted_hypergraph_summary.json`
- `experiments/compacted-hypergraph/reports/appworld_contrastive_branch_summary.json`
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aw_contrastive as awc  # noqa: E402
import chg_branch as branch  # noqa: E402
import chg_core as core  # noqa: E402

REPORTS_DIR = HERE / "reports"
STUDY1_REPORT_PATH = REPORTS_DIR / "compacted_hypergraph_summary.json"
STUDY2_REPORT_PATH = REPORTS_DIR / "appworld_contrastive_branch_summary.json"
STUDY1_CACHE_PATH = core.RUN_DIR / "study1" / "study1_runs.jsonl"

_WRITE_LOCK = threading.Lock()


def _load_study1_cache() -> dict[tuple[str, str, str], dict[str, Any]]:
    if not STUDY1_CACHE_PATH.exists():
        return {}
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ln in STUDY1_CACHE_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[(r["pair_id"], r["arm"], r["model"])] = r
    return out


def _append_study1_row(row: dict[str, Any]) -> None:
    with _WRITE_LOCK:
        STUDY1_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with STUDY1_CACHE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()


def run_study1(split: str = "all", models: list[str] | None = None, workers: int = 8) -> dict[str, Any]:
    """Execute Study 1 (dev and/or 50 held-out) across all 4 matched-budget arms and allowed models."""
    ds = core.load_compacted_swe_dataset()
    all_pairs = ds["dev"] + ds["heldout"]
    if split == "dev":
        target_pairs = ds["dev"]
    elif split == "heldout":
        target_pairs = ds["heldout"]
    else:
        target_pairs = all_pairs

    use_models = list(models or core.ALLOWED_MODELS)
    for m in use_models:
        assert m in core.ALLOWED_MODELS, f"Disallowed model: {m}"

    # Pre-build and zero-leakage audit all 60 Wave-1 hypergraphs ($0)
    bundles: dict[str, dict[str, Any]] = {}
    leak_audits = 0
    for p in all_pairs:
        b = core.build_wave1_compacted_session(p, all_pairs)
        aud = core.audit_wave1_zero_leakage(p, b)
        assert aud["zero_leakage"], f"Zero-leakage invariant failed on {p['pair_id']}: {aud['violations']}"
        bundles[p["pair_id"]] = b
        leak_audits += 1

    cached = _load_study1_cache()
    jobs: list[tuple[dict[str, Any], str, str]] = []
    for m in use_models:
        for p in target_pairs:
            for arm in branch.ARMS:
                if (p["pair_id"], arm, m) not in cached:
                    jobs.append((p, arm, m))

    core.LEDGER.dry = False
    print(
        f"[Study 1] split={split} | pairs={len(target_pairs)} | models={use_models} | "
        f"cached={len(cached)} | todo={len(jobs)} | settled=${core.LEDGER.settled():.4f}",
        flush=True,
    )

    done_count = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(branch.run_study1_arm, p, bundles[p["pair_id"]], arm, m, core.LEDGER): (p["pair_id"], arm, m)
                for p, arm, m in jobs
            }
            for fut in as_completed(futs):
                key = futs[fut]
                res = fut.result()
                _append_study1_row(res)
                cached[key] = res
                done_count += 1
                if done_count % 25 == 0 or done_count == len(jobs):
                    print(
                        f"[Study 1] progress {done_count}/{len(jobs)} | settled=${core.LEDGER.settled():.4f}",
                        flush=True,
                    )

    return summarize_study1(ds, bundles, cached, leak_audits)


def summarize_study1(
    ds: dict[str, list[dict[str, Any]]],
    bundles: dict[str, dict[str, Any]],
    cached: dict[tuple[str, str, str], dict[str, Any]],
    leak_audits: int,
) -> dict[str, Any]:
    """Compute exact deterministic metrics, paired McNemar p-values, and 10,000-sample bootstrap 95% CIs."""

    def _agg_subset(pairs: list[dict[str, Any]], models: list[str]) -> dict[str, Any]:
        by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in branch.ARMS}
        complete_keys = 0
        for m in models:
            for p in pairs:
                if all((p["pair_id"], a, m) in cached for a in branch.ARMS):
                    complete_keys += 1
                    for a in branch.ARMS:
                        by_arm[a].append(cached[(p["pair_id"], a, m)])

        arm_tables: dict[str, Any] = {}
        for a in branch.ARMS:
            rows = by_arm[a]
            if not rows:
                continue
            n = len(rows)
            arm_tables[a] = {
                "n_evals": n,
                "file_recall_pct": round(100.0 * sum(r["metrics"]["file_recall"] for r in rows) / n, 2),
                "file_f1_pct": round(100.0 * sum(r["metrics"]["file_f1"] for r in rows) / n, 2),
                "symbol_recall_pct": round(100.0 * sum(r["metrics"]["symbol_recall"] for r in rows) / n, 2),
                "symbol_f1_pct": round(100.0 * sum(r["metrics"]["symbol_f1"] for r in rows) / n, 2),
                "combined_loc_f1_pct": round(100.0 * sum(r["metrics"]["combined_loc_f1"] for r in rows) / n, 2),
                "donor_over_imitation_rate_pct": round(100.0 * sum(1 for r in rows if r["metrics"]["over_imitated"]) / n, 2),
                "donor_over_imitation_count": sum(1 for r in rows if r["metrics"]["over_imitated"]),
                "sibling_contamination_rate_pct": round(100.0 * sum(1 for r in rows if r["metrics"]["sibling_contaminated"]) / n, 2),
                "rubric_score_pct": round(100.0 * sum(r["metrics"]["rubric_score"] for r in rows) / n, 2),
                "strict_clean_pass_pct": round(100.0 * sum(1 for r in rows if r["metrics"]["strict_clean_pass"]) / n, 2),
                "strict_clean_pass_count": sum(1 for r in rows if r["metrics"]["strict_clean_pass"]),
                "mean_injected_bytes": round(sum(r["injected_memory_bytes"] for r in rows) / n, 1),
                "max_injected_bytes": max(r["injected_memory_bytes"] for r in rows),
                "total_cost_usd": round(sum(float(r["cost_usd"]) for r in rows), 6),
            }
            if a == "arm3_smash_hypergraph_contrastive":
                cards = [r["contrastive_card_meta"] for r in rows if r.get("contrastive_card_meta")]
                arm_tables[a]["card_telemetry"] = {
                    "mean_card_bytes": round(sum(c["bytes"] for c in cards) / max(1, len(cards)), 1),
                    "max_card_bytes": max((c["bytes"] for c in cards), default=0),
                    "card_byte_cap": branch.CARD_MAX_BYTES,
                    "all_quotes_verified": all(c["quote_verified"] for c in cards),
                    "repinned_quotes": sum(1 for c in cards if c.get("repinned_hallucinated_quote")),
                }

        # Paired comparisons of Arm 3 vs Arm 0, Arm 1, Arm 2
        paired_vs_arm3: dict[str, Any] = {}
        rows_a3 = by_arm["arm3_smash_hypergraph_contrastive"]
        if rows_a3:
            for base_arm in ("arm0_summary", "arm1_unisolated_window", "arm2_lexical_pull"):
                rows_b = by_arm[base_arm]
                wins_pass = sum(
                    1
                    for r3, rb in zip(rows_a3, rows_b)
                    if r3["metrics"]["strict_clean_pass"] and not rb["metrics"]["strict_clean_pass"]
                )
                loss_pass = sum(
                    1
                    for r3, rb in zip(rows_a3, rows_b)
                    if rb["metrics"]["strict_clean_pass"] and not r3["metrics"]["strict_clean_pass"]
                )
                # Over-imitation cure count (base over-imitated, Arm 3 did NOT)
                oi_cured = sum(
                    1
                    for r3, rb in zip(rows_a3, rows_b)
                    if rb["metrics"]["over_imitated"] and not r3["metrics"]["over_imitated"]
                )
                oi_regressed = sum(
                    1
                    for r3, rb in zip(rows_a3, rows_b)
                    if r3["metrics"]["over_imitated"] and not rb["metrics"]["over_imitated"]
                )
                paired_vs_arm3[f"arm3_vs_{base_arm}"] = {
                    "n_paired": len(rows_a3),
                    "strict_clean_pass_wins": wins_pass,
                    "strict_clean_pass_losses": loss_pass,
                    "strict_clean_pass_net": wins_pass - loss_pass,
                    "strict_clean_pass_mcnemar_p": round(core.exact_mcnemar_p(wins_pass, loss_pass), 6),
                    "over_imitation_cured": oi_cured,
                    "over_imitation_new": oi_regressed,
                    "over_imitation_mcnemar_p": round(core.exact_mcnemar_p(oi_cured, oi_regressed), 6),
                    "rubric_pct_bootstrap_95ci": core.paired_bootstrap_ci(
                        [100.0 * r["metrics"]["rubric_score"] for r in rows_a3],
                        [100.0 * r["metrics"]["rubric_score"] for r in rows_b],
                    ),
                    "combined_loc_f1_pct_bootstrap_95ci": core.paired_bootstrap_ci(
                        [100.0 * r["metrics"]["combined_loc_f1"] for r in rows_a3],
                        [100.0 * r["metrics"]["combined_loc_f1"] for r in rows_b],
                    ),
                    "over_imitation_pct_bootstrap_95ci": core.paired_bootstrap_ci(
                        [100.0 * float(r["metrics"]["over_imitated"]) for r in rows_a3],
                        [100.0 * float(r["metrics"]["over_imitated"]) for r in rows_b],
                    ),
                }

        return {
            "complete_pair_model_units": complete_keys,
            "arms": arm_tables,
            "paired_comparisons": paired_vs_arm3,
        }

    # Structural hypergraph verification across all 60 Wave-1 graphs ($0 deterministic stats)
    hg_cross_cp_hits = 0
    hg_window_hits = 0
    hg_sibling_leaks = 0
    for b in bundles.values():
        bt = b["hypergraph"].backtrack_from_anchor(b["post_compaction_anchor"])
        if "r1_target_inspect" in bt["reachable_turn_results"] and "r1_patch_verify" in bt["reachable_turn_results"]:
            hg_cross_cp_hits += 1
        if "r1_target_inspect" in bt["post_compaction_window_turn_results"]:
            hg_window_hits += 1
        if any(s in bt["reachable_turn_results"] for s in ("r1_sib_module", "r1_sib_tests", "r1_sib_lint", "r_post_sib_index")):
            hg_sibling_leaks += 1

    repos_counter = collections.Counter(p["repo"] for p in ds["dev"] + ds["heldout"])

    report = {
        "benchmark": "Compacted-SWE (SWE-ContextBench Lite Real GitHub PR Pairs)",
        "dataset_summary": {
            "total_pairs": 60,
            "dev_pairs": len(ds["dev"]),
            "heldout_pairs": len(ds["heldout"]),
            "repos": dict(sorted(repos_counter.items())),
            "zero_leakage_audited_pairs": leak_audits,
            "zero_leakage_pass": leak_audits == 60,
            "memory_budget_bytes": branch.MEMORY_BUDGET_BYTES,
            "contrastive_card_max_bytes": branch.CARD_MAX_BYTES,
        },
        "hypergraph_structural_verification": {
            "cross_compaction_checkpoint_recall": f"{hg_cross_cp_hits}/60",
            "post_compaction_window_direct_recall": f"{hg_window_hits}/60",
            "parallel_sibling_false_inclusions": f"{hg_sibling_leaks}/60",
        },
        "heldout_50_pooled_both_models_100": _agg_subset(ds["heldout"], list(core.ALLOWED_MODELS)),
        "heldout_50_by_model": {
            m: _agg_subset(ds["heldout"], [m])
            for m in core.ALLOWED_MODELS
        },
        "dev_10_pooled_both_models_20": _agg_subset(ds["dev"], list(core.ALLOWED_MODELS)),
        "dev_10_by_model": {
            m: _agg_subset(ds["dev"], [m])
            for m in core.ALLOWED_MODELS
        },
        "ledger": core.LEDGER.summary(),
        "go_main_sha256": core.go_main_sha(),
        "go_main_sha_ok": core.go_main_sha() == core.GO_MAIN_SHA,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    STUDY1_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s1 = sub.add_parser("study1")
    p_s1.add_argument("--split", choices=("dev", "heldout", "all"), default="all")
    p_s1.add_argument("--models", nargs="*", default=list(core.ALLOWED_MODELS))
    p_s1.add_argument("--workers", type=int, default=8)

    p_s2 = sub.add_parser("study2-run")
    p_s2.add_argument("--workers", type=int, default=4)
    p_s2.add_argument("--limit", type=int, default=0)

    sub.add_parser("study2-eval")
    sub.add_parser("ledger")

    args = ap.parse_args()
    if args.cmd == "study1":
        rep = run_study1(split=args.split, models=args.models, workers=args.workers)
        print(json.dumps(rep["heldout_50_pooled_both_models_100"], indent=2))
    elif args.cmd == "study2-run":
        awc.run_appworld24_live(workers=args.workers, limit=args.limit)
    elif args.cmd == "study2-eval":
        rep2 = awc.evaluate_appworld24_paired()
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        STUDY2_REPORT_PATH.write_text(json.dumps(rep2, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep2.items() if k != "per_task"}, indent=2))
    elif args.cmd == "ledger":
        print(json.dumps(core.LEDGER.summary(), indent=2))


if __name__ == "__main__":
    main()
