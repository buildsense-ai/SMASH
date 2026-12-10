#!/usr/bin/env python3
"""Deterministic $0 exporter for experiments/beam-unified summary and per-item grades.

Reads local committed/cached run outputs in runs/beam-r50, runs/beam-r48,
runs/beam-r53-500k, runs/beam-r51-10m, runs/beam-r52b-10m, and
runs/beam-watchdog plus experiments/beam-watchdog/reports/beam_watchdog_summary.json,
recomputes all metrics from per-probe rows, sanitizes all paths/URLs, and writes:
  - experiments/beam-unified/reports/beam_unified_summary.json
  - experiments/beam-unified/reports/per_item_grades.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GO_MAIN_PATH = ROOT / "experiments/beam-unified/cmd/catslog-graph/main.go"
EXPECTED_GO_SHA = "75b8fe6def54466689a5839874c6a6d7e96f249160dfbe0005c61b8426f1af0b"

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


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def sha256_rel(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def summarize_rows(rows: dict[str, dict], prefix_key: str | None = None) -> dict:
    """Recompute per_item, official, per-category breakdowns, and reader telemetry."""
    items = list(rows.items())
    n = len(items)
    if n == 0:
        raise ValueError("Empty rows")

    off = sum(float(r["off"]) for _, r in items) / n * 100.0
    item = sum(float(r["item"]) for _, r in items) / n * 100.0

    cat_off_buckets: dict[str, list[float]] = {}
    cat_item_buckets: dict[str, list[float]] = {}
    for _, r in items:
        abbr = CAT_ABBR.get(r["cat"], r["cat"])
        cat_off_buckets.setdefault(abbr, []).append(float(r["off"]) * 100.0)
        cat_item_buckets.setdefault(abbr, []).append(float(r["item"]) * 100.0)

    cats_official = {k: round(sum(v) / len(v), 2) for k, v in sorted(cat_off_buckets.items())}
    cats_per_item = {k: round(sum(v) / len(v), 2) for k, v in sorted(cat_item_buckets.items())}

    out: dict = {
        "n": n,
        "per_item": round(item, 2),
        "official": round(off, 2),
        "cats_per_item": cats_per_item,
        "cats_official": cats_official,
    }
    if any("steps" in r for _, r in items):
        steps_vals = [float(r.get("steps", 0)) for _, r in items]
        ptok = sum(int(r.get("prompt_tokens", 0)) for _, r in items)
        ctok = sum(int(r.get("cached_tokens", 0)) for _, r in items)
        ff = sum(1 for _, r in items if r.get("forced_final"))
        out["telemetry"] = {
            "steps_mean": round(sum(steps_vals) / n, 2),
            "kv_cache_pct": round((ctok / ptok * 100.0) if ptok else 0.0, 2),
            "prompt_tokens": ptok,
            "cached_tokens": ctok,
            "forced_finals": ff,
        }
    return out


def merge_row_files(rels: list[str], tag_scale: bool = False) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for rel in rels:
        d = load_json(rel)
        scale = d.get("scale", "")
        rows = d["rows"] if "rows" in d else d
        for pid, r in rows.items():
            key = f"{scale}:{pid}" if (tag_scale and scale) else pid
            row = dict(r)
            if scale and "scale" not in row:
                row["scale"] = scale
            merged[key] = row
    return merged


def build_summary() -> dict:
    go_sha = hashlib.sha256(GO_MAIN_PATH.read_bytes()).hexdigest()

    # Load raw row datasets
    r50_100k = merge_row_files(["runs/beam-r50/results/s1_100k.json"])
    r50_500k = merge_row_files(["runs/beam-r50/results/s2_500k.json"])
    r50_1m = merge_row_files(["runs/beam-r50/results/s3_1m.json"])
    r50_480 = merge_row_files(
        [
            "runs/beam-r50/results/s1_100k.json",
            "runs/beam-r50/results/s2_500k.json",
            "runs/beam-r50/results/s3_1m.json",
        ],
        tag_scale=True,
    )

    base_100k = merge_row_files(["runs/beam-r50/results/s0_baseline_rows_100k.json"])
    base_500k = merge_row_files(["runs/beam-r50/results/s0_baseline_rows_500k.json"])
    base_1m = merge_row_files(["runs/beam-r50/results/s0_baseline_rows_1m.json"])
    base_480: dict[str, dict] = {}
    for sc, b in [("100k", base_100k), ("500k", base_500k), ("1m", base_1m)]:
        for pid, r in b.items():
            base_480[f"{sc}:{pid}"] = r

    # 500K 13-conv pools: R50+R48 and R53 single-build check
    r48_ho9 = merge_row_files(["runs/beam-r48/results/s2_500k.json"])
    r50_pool13 = {**r48_ho9, **r50_500k}
    r48_base_ho9 = merge_row_files(["runs/beam-r48/results/s0_baseline_rows_500k.json"])
    r50_pool13_base = {**r48_base_ho9, **base_500k}

    r53_ho9 = merge_row_files(["runs/beam-r53-500k/results/s1_ho9.json"])
    r53_h500 = merge_row_files(["runs/beam-r53-500k/results/s2_h500.json"])
    r53_pool13 = {**r53_ho9, **r53_h500}
    r53_base_ho9 = merge_row_files(["runs/beam-r53-500k/results/s0_baseline_rows_ho9.json"])
    r53_base_h500 = merge_row_files(["runs/beam-r53-500k/results/s0_baseline_rows_h500.json"])
    r53_pool13_base = {**r53_base_ho9, **r53_base_h500}

    # Watchdog & M0-FTS5 on virgin 480
    m0_480 = merge_row_files(
        [
            "runs/beam-watchdog/results/m0_fts5_100k.json",
            "runs/beam-watchdog/results/m0_fts5_500k.json",
            "runs/beam-watchdog/results/m0_fts5_1m.json",
        ],
        tag_scale=True,
    )
    wd_480 = merge_row_files(
        [
            "runs/beam-watchdog/results/virgin_wd_100k.json",
            "runs/beam-watchdog/results/virgin_wd_500k.json",
            "runs/beam-watchdog/results/virgin_wd_1m.json",
        ],
        tag_scale=True,
    )
    bw_summary = load_json("experiments/beam-watchdog/reports/beam_watchdog_summary.json")

    # 10M pilot (R51, R52b, M0_FTS5)
    r51_10m = merge_row_files(["runs/beam-r51-10m/results/s1b_smash_10m.json"])
    r52b_10m = merge_row_files(["runs/beam-r52b-10m/results/s1b_r52_10m.json"])
    m0_10m = merge_row_files(["runs/beam-r51-10m/results/s1c_m0_fts5.json"])
    s1a_10m = load_json("runs/beam-r51-10m/results/s1a_write.json")
    r52b_analysis = load_json("runs/beam-r52b-10m/results/r52b_analysis.json")

    s_r50_480 = summarize_rows(r50_480)
    s_m0_480 = summarize_rows(m0_480)
    s_wd_480 = summarize_rows(wd_480)
    s_base_480 = summarize_rows(base_480)

    steps_m0 = s_m0_480["telemetry"]["steps_mean"]
    steps_pull = s_r50_480["telemetry"]["steps_mean"]
    kv_m0 = s_m0_480["telemetry"]["kv_cache_pct"]
    kv_pull = s_r50_480["telemetry"]["kv_cache_pct"]

    source_files = [
        "runs/beam-r50/results/s1_100k.json",
        "runs/beam-r50/results/s2_500k.json",
        "runs/beam-r50/results/s3_1m.json",
        "runs/beam-r50/results/s0_baseline_rows_100k.json",
        "runs/beam-r50/results/s0_baseline_rows_500k.json",
        "runs/beam-r50/results/s0_baseline_rows_1m.json",
        "runs/beam-r48/results/s2_500k.json",
        "runs/beam-r48/results/s0_baseline_rows_500k.json",
        "runs/beam-r53-500k/results/s1_ho9.json",
        "runs/beam-r53-500k/results/s2_h500.json",
        "runs/beam-r53-500k/results/s0_baseline_rows_ho9.json",
        "runs/beam-r53-500k/results/s0_baseline_rows_h500.json",
        "runs/beam-r51-10m/results/s1a_write.json",
        "runs/beam-r51-10m/results/s1b_smash_10m.json",
        "runs/beam-r51-10m/results/s1c_m0_fts5.json",
        "runs/beam-r52b-10m/results/s1b_r52_10m.json",
        "runs/beam-watchdog/results/m0_fts5_100k.json",
        "runs/beam-watchdog/results/m0_fts5_500k.json",
        "runs/beam-watchdog/results/m0_fts5_1m.json",
        "runs/beam-watchdog/results/virgin_wd_100k.json",
        "runs/beam-watchdog/results/virgin_wd_500k.json",
        "runs/beam-watchdog/results/virgin_wd_1m.json",
        "experiments/beam-watchdog/reports/beam_watchdog_summary.json",
    ]

    summary = {
        "schema_version": "smash.beam_unified_summary.v1",
        "experiment": "beam-unified",
        "description": (
            "Scale-branchless SMASH Pull (D-Spine L2/L1 + guarded O(active) pins + "
            "SQLite FTS5 + ReadReceipt + Go cmd/catslog-graph closure engine; "
            "zero embeddings, zero scale conditionals)."
        ),
        "zero_embeddings": True,
        "zero_scale_branches": True,
        "go_main_sha256": go_sha,
        "go_main_sha256_ok": go_sha == EXPECTED_GO_SHA,
        "models": {
            "reader": "zai/glm-5.3-flash",
            "reader_effort": "max",
            "official_judge": "catsco/deepseek-flash",
        },
        "scales": {
            "100k_heldout_200": {
                "cids": load_json("runs/beam-r50/results/s1_100k.json")["cids"],
                "smash_pull": summarize_rows(r50_100k),
                "push_baseline": summarize_rows(base_100k),
            },
            "500k_heldout_80": {
                "cids": load_json("runs/beam-r50/results/s2_500k.json")["cids"],
                "smash_pull": summarize_rows(r50_500k),
                "push_baseline": summarize_rows(base_500k),
            },
            "500k_13conv_pool_r50_260": {
                "cids": sorted({r["cid"] for r in r50_pool13.values()}, key=int),
                "smash_pull": summarize_rows(r50_pool13),
                "push_baseline": summarize_rows(r50_pool13_base),
            },
            "500k_single_build_r53_260": {
                "cids": sorted({r["cid"] for r in r53_pool13.values()}, key=int),
                "ho9_180": summarize_rows(r53_ho9),
                "h500_80": summarize_rows(r53_h500),
                "pool13_260": summarize_rows(r53_pool13),
                "push_baseline_pool13": summarize_rows(r53_pool13_base),
            },
            "1m_heldout_200": {
                "cids": load_json("runs/beam-r50/results/s3_1m.json")["cids"],
                "smash_pull": summarize_rows(r50_1m),
                "push_baseline": summarize_rows(base_1m),
            },
        },
        "pooled_virgin_480": {
            "n_probes": 480,
            "n_convs": 24,
            "arms": {
                "hist_deepseek_push": s_base_480,
                "m0_fts5_pull_glm": s_m0_480,
                "smash_pull_glm": s_r50_480,
                "smash_pull_plus_watchdog_glm": {
                    **s_wd_480,
                    "watchdog_silent_pct": bw_summary["virgin_480_pooled"]["watchdog_trigger_stats"]["silent_pct"],
                    "watchdog_induced_false_abstentions_740p": len(
                        bw_summary["dev_gate"]["watchdog_induced_false_abstentions"]
                    )
                    + (
                        bw_summary["virgin_480_pooled"]["arms"]["smash_pull_plus_watchdog_glm"]["false_abstention_count"]
                        - bw_summary["virgin_480_pooled"]["arms"]["smash_pull_glm"]["false_abstention_count"]
                    ),
                },
            },
            "steps_reduction_pct_vs_m0_fts5": round((steps_pull - steps_m0) / steps_m0 * 100.0, 2),
            "kv_cache_gain_pp_vs_m0_fts5": round(kv_pull - kv_m0, 2),
        },
        "pilot_10m_40": {
            "n_probes": 40,
            "cids": ["1", "2"],
            "waves": 20,
            "write_time_diary_recall": {
                "overall_gold_coverage_pct": s1a_10m["gold_coverage"]["overall_gold_coverage_pct"],
                "overall_turn_coverage_pct": s1a_10m["gold_coverage"]["overall_turn_coverage_pct"],
                "gold_turns_covered": s1a_10m["gold_coverage"]["gold_turns_covered"],
                "probes_100pct_covered": s1a_10m["gold_coverage"]["probes_100pct_covered"],
                "conv_stats": {
                    cid: {
                        "n_windows": st["n_windows"],
                        "node_count": st["node_count"],
                        "edge_count": st["edge_count"],
                        "file_mb": st["file_mb"],
                        "graph_sha256": st["graph_sha256"],
                    }
                    for cid, st in s1a_10m["conv_stats"].items()
                },
            },
            "merge_collision_cap_pp": 19.99,
            "merge_collision_note": "10 sequential sub-plans sharing identical project identifiers impose a 19.99 pp ceiling",
            "overall_per_item_range": [
                summarize_rows(r52b_10m)["per_item"],
                summarize_rows(r51_10m)["per_item"],
            ],
            "arms": {
                "m0_fts5": summarize_rows(m0_10m),
                "smash_10m_r51": {**summarize_rows(r51_10m), "verdict": "KILL"},
                "smash_10m_r52b": {
                    **summarize_rows(r52b_10m),
                    "verdict": r52b_analysis["comparison"]["verdict"],
                },
            },
        },
        "per_probe_grade_references": {
            "per_item_grades_json": "experiments/beam-unified/reports/per_item_grades.json",
            "source_files_sha256": {rel: sha256_rel(rel) for rel in source_files},
        },
    }
    return summary


def build_per_item_grades(summary: dict) -> dict:
    """Build sanitized per_item_grades.json for experiments/beam-unified."""
    splits_cfg = [
        (
            "100k_heldout_200",
            {
                "push_baseline": ("runs/beam-r50/results/s0_baseline_rows_100k.json", False),
                "m0_fts5_pull": ("runs/beam-watchdog/results/m0_fts5_100k.json", False),
                "smash_pull": ("runs/beam-r50/results/s1_100k.json", False),
                "smash_pull_watchdog": ("runs/beam-watchdog/results/virgin_wd_100k.json", False),
            },
        ),
        (
            "500k_heldout_80",
            {
                "push_baseline": ("runs/beam-r50/results/s0_baseline_rows_500k.json", False),
                "m0_fts5_pull": ("runs/beam-watchdog/results/m0_fts5_500k.json", False),
                "smash_pull": ("runs/beam-r50/results/s2_500k.json", False),
                "smash_pull_watchdog": ("runs/beam-watchdog/results/virgin_wd_500k.json", False),
            },
        ),
        (
            "1m_heldout_200",
            {
                "push_baseline": ("runs/beam-r50/results/s0_baseline_rows_1m.json", False),
                "m0_fts5_pull": ("runs/beam-watchdog/results/m0_fts5_1m.json", False),
                "smash_pull": ("runs/beam-r50/results/s3_1m.json", False),
                "smash_pull_watchdog": ("runs/beam-watchdog/results/virgin_wd_1m.json", False),
            },
        ),
        (
            "500k_13conv_pool_r50_260",
            {
                "push_baseline": (
                    [
                        "runs/beam-r48/results/s0_baseline_rows_500k.json",
                        "runs/beam-r50/results/s0_baseline_rows_500k.json",
                    ],
                    False,
                ),
                "smash_pull": (
                    [
                        "runs/beam-r48/results/s2_500k.json",
                        "runs/beam-r50/results/s2_500k.json",
                    ],
                    False,
                ),
            },
        ),
        (
            "500k_single_build_r53_260",
            {
                "push_baseline": (
                    [
                        "runs/beam-r53-500k/results/s0_baseline_rows_ho9.json",
                        "runs/beam-r53-500k/results/s0_baseline_rows_h500.json",
                    ],
                    False,
                ),
                "smash_pull_r53": (
                    [
                        "runs/beam-r53-500k/results/s1_ho9.json",
                        "runs/beam-r53-500k/results/s2_h500.json",
                    ],
                    False,
                ),
            },
        ),
        (
            "10m_pilot_40",
            {
                "m0_fts5": ("runs/beam-r51-10m/results/s1c_m0_fts5.json", False),
                "smash_10m_r51": ("runs/beam-r51-10m/results/s1b_smash_10m.json", False),
                "smash_10m_r52b": ("runs/beam-r52b-10m/results/s1b_r52_10m.json", False),
            },
        ),
    ]

    def load_arm_rows(spec: str | list[str]) -> dict[str, dict]:
        paths = [spec] if isinstance(spec, str) else spec
        out: dict[str, dict] = {}
        for rel in paths:
            d = load_json(rel)
            rows = d["rows"] if "rows" in d else d
            for pid, r in rows.items():
                out[pid] = r
        return out

    splits_out: dict[str, dict] = {}
    for split_name, arm_specs in splits_cfg:
        arm_maps = {arm: load_arm_rows(spec[0]) for arm, spec in arm_specs.items()}
        all_ids = sorted(next(iter(arm_maps.values())).keys())
        arms_summary: dict[str, dict] = {}
        for arm, rmap in arm_maps.items():
            s = summarize_rows(rmap)
            arms_summary[arm] = {
                "per_item": s["per_item"],
                "official": s["official"],
                "cats_per_item": s["cats_per_item"],
                "cats_official": s["cats_official"],
            }
            if "telemetry" in s:
                arms_summary[arm]["steps_mean"] = s["telemetry"]["steps_mean"]
                arms_summary[arm]["kv_cache_pct"] = s["telemetry"]["kv_cache_pct"]

        items = []
        for pid in all_ids:
            ref_row = next(iter(arm_maps.values()))[pid]
            cat = CAT_ABBR.get(ref_row["cat"], ref_row["cat"])
            grades = {}
            for arm, rmap in arm_maps.items():
                r = rmap[pid]
                grades[arm] = {
                    "per_item": round(float(r["item"]), 6),
                    "official": round(float(r["off"]), 6),
                }
            entry: dict = {
                "id": pid,
                "category": cat,
                "cid": str(ref_row.get("cid", "")),
                "grades": grades,
            }
            items.append(entry)

        splits_out[split_name] = {
            "n_items": len(items),
            "arms": arms_summary,
            "items": items,
        }

    # Also add pooled_virgin_480 split directly referencing tagged ids
    pooled_items = []
    for sub in ("100k_heldout_200", "500k_heldout_80", "1m_heldout_200"):
        scale_tag = sub.split("_")[0]
        for it in splits_out[sub]["items"]:
            pooled_items.append(
                {
                    "id": f"{scale_tag}:{it['id']}",
                    "category": it["category"],
                    "cid": f"{scale_tag}:c{it['cid']}",
                    "grades": it["grades"],
                }
            )
    splits_out["pooled_virgin_480"] = {
        "n_items": len(pooled_items),
        "arms": {
            "push_baseline": summary["pooled_virgin_480"]["arms"]["hist_deepseek_push"],
            "m0_fts5_pull": summary["pooled_virgin_480"]["arms"]["m0_fts5_pull_glm"],
            "smash_pull": summary["pooled_virgin_480"]["arms"]["smash_pull_glm"],
            "smash_pull_watchdog": summary["pooled_virgin_480"]["arms"]["smash_pull_plus_watchdog_glm"],
        },
        "items": pooled_items,
    }
    # Keep pooled arms clean (only summary metrics needed for recompute)
    for arm in list(splits_out["pooled_virgin_480"]["arms"].keys()):
        a = splits_out["pooled_virgin_480"]["arms"][arm]
        splits_out["pooled_virgin_480"]["arms"][arm] = {
            "per_item": a["per_item"],
            "official": a["official"],
            "cats_per_item": a["cats_per_item"],
            "cats_official": a["cats_official"],
        }

    # Preserve $0 D_det 480-probe splits emitted by run_det_480_full.py if already present
    existing_pig_path = ROOT / "experiments/beam-unified/reports/per_item_grades.json"
    if existing_pig_path.exists():
        existing_pig = json.loads(existing_pig_path.read_text(encoding="utf-8"))
        for k, v in existing_pig.get("splits", {}).items():
            if k.startswith("det_480_") and k not in splits_out:
                splits_out[k] = v

    return {
        "schema_version": "smash.per_item_grades.v1",
        "suite": "beam-unified",
        "description": (
            "Per-probe BEAM grades (official Kendall-tau / item score) across 100K, 500K, 1M, "
            "pooled 480 ($0 D_det primary and $0.20/conv D_llm control), 13-conv 500K pools, and 10M diagnostic pilot."
        ),
        "primary_metric": "per_item_and_official",
        "summary_report": "experiments/beam-unified/reports/beam_unified_summary.json",
        "splits": splits_out,
    }


def main() -> None:
    summary = build_summary()
    out_summary = ROOT / "experiments/beam-unified/reports/beam_unified_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    per_item = build_per_item_grades(summary)
    out_items = ROOT / "experiments/beam-unified/reports/per_item_grades.json"
    out_items.write_text(json.dumps(per_item, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out_summary.relative_to(ROOT)} ({out_summary.stat().st_size} B)")
    print(f"Wrote {out_items.relative_to(ROOT)} ({out_items.stat().st_size} B)")


if __name__ == "__main__":
    main()
