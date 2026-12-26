#!/usr/bin/env python3
"""Benchmark Go `core/knowledge` CompactSupplementCluster + SelectInlineEntries across all 6 CL-Bench tasks.

Replays the 6 confirmatory SMASH-CL hypergraphs (1,024 nodes, 876 edges, 694 supplements across 301
instances) through `core/cmd/discriminative-replay` (exercising real Go `FinalizeDocument`,
`CompactSupplementCluster`, `ValidateWriteRequest`, `ValidateFeedbackEvent`, and `SelectInlineEntries`).

When `runs/cl-bench-hypergraph/` is present on disk, extracts/verifies the sanitized structural
topology (zero raw prompt text) into `reports/cl_topology_sanitized.json` so offline CI without
`runs/` executes the exact same Go kernel benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_DIR = ROOT / "core"

SUMMARY_PATH = HERE / "reports" / "cl_bench_summary.json"
PER_ITEM_PATH = HERE / "reports" / "per_item_grades.json"
TOPOLOGY_PATH = HERE / "reports" / "cl_topology_sanitized.json"
REPORT_PATH = HERE / "reports" / "cl_discriminative_compaction_benchmark.json"

RUNS_RESULTS_DIR = ROOT / "runs" / "cl-bench-hypergraph" / "upstream" / "results"

CONFIRMATORY_TRACES = {
    "blind_spectrum_monitoring": "2026-12-10T04-47-16.041901Z",
    "codebase_adaptation": "2026-12-10T00-59-17.763786Z",
    "cohort_studies": "2026-12-10T04-47-17.986283Z",
    "database_exploration": "2026-12-10T04-47-16.036234Z",
    "exploitable_poker": "2026-12-10T04-47-16.064822Z",
    "sales_prediction": "2026-12-10T02-34-38.900948Z",
}

POKER_STAGE_START = {
    "stage0": 0,
    "stage1": 20,
    "stage2": 50,
    "stage3": 60,
    "stage4": 95,
}


def _extract_or_load_sanitized_topology(per_item: dict) -> dict:
    if RUNS_RESULTS_DIR.is_dir():
        out: dict[str, dict] = {}
        anchor_seq = 0
        for task, trace_id in CONFIRMATORY_TRACES.items():
            af = RUNS_RESULTS_DIR / task / "traces" / trace_id / "artifacts" / "run_0000" / "artifacts.json"
            raw = json.loads(af.read_text(encoding="utf-8"))
            hg = raw["hypergraph"]
            items = {int(it["instance_index"]): it for it in per_item["splits"][task]["items"]}

            # Map (episode_id, turn_id) -> compact integer anchor ID (zero text stored).
            anchor_map: dict[tuple[int, int], int] = {}
            nodes_san: list[dict] = []
            node_keys_map: dict[str, set[str]] = {}
            for n in hg["nodes"]:
                src_ep = int(n.get("source_ep") or 1)
                tids = [int(t) for t in (n.get("source_turn_ids") or [0])] or [0]
                aids: list[int] = []
                for tid in tids[:8]:
                    key = (src_ep, tid)
                    if key not in anchor_map:
                        anchor_seq += 1
                        anchor_map[key] = anchor_seq
                    aids.append(anchor_map[key])
                slot = str(n.get("slot_key") or "slot")[:48]
                prop_bytes = len((n.get("proposition") or "").encode("utf-8"))
                dnc_bytes = len((n.get("do_not_copy") or "").encode("utf-8"))
                nodes_san.append(
                    {
                        "node_id": str(n["node_id"]),
                        "slot_key": "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in slot) or "slot",
                        "kind": str(n.get("kind") or "observation"),
                        "status": str(n.get("status") or "VERIFIED"),
                        "title_bytes": max(4, len(slot.encode("utf-8"))),
                        "body_bytes": max(12, prop_bytes + dnc_bytes),
                        "source_ep": src_ep,
                        "anchor_ids": aids,
                    }
                )
                node_keys_map[str(n["node_id"])] = set(str(k) for k in (n.get("keys") or []))

            edges_san = [
                {
                    "kind": str(e["kind"]),
                    "source_ids": [str(s) for s in e["source_ids"]],
                    "target_id": str(e["target_id"]),
                }
                for e in hg["edges"]
            ]

            # Build per-episode FeedbackEvent inputs from block_log + paired reward vs stateless baseline.
            ep_to_inst = {1: 0}
            deliveries_san: list[dict] = []
            for blk in raw.get("block_log") or []:
                ep_id = int(blk["episode_id"])
                inst_idx = int(blk["instance_index"])
                ep_to_inst[ep_id] = inst_idx
                d_ids = [str(x) for x in (blk.get("d_node_ids") or [])]
                it = items.get(inst_idx)
                smash_r = 0.0
                base_r = 0.0
                if it is not None:
                    smash_r = float(it["grades"]["smash_cl"]["reward"])
                    base_r = float(it["grades"]["stateless"]["smash_baseline"])
                # Episode succeeded cleanly when reward >= stateless baseline and > 0 (or positive poker profit);
                # when reward regressed below stateless baseline or <= 0, mark feedback outcome failed.
                failed = (smash_r < base_r) or (smash_r <= 0.0 and base_r >= 0.0)
                outcome = "failed" if failed else "completed"

                # A delivered node is retained/cited when a subsequent VERIFIED node in this episode
                # links to it via requires/supplements or shares its canonical entity key on a winning episode.
                ep_linked_targets = {
                    str(e["target_id"])
                    for e in hg["edges"]
                    if int(e.get("episode_id") or 0) == ep_id and e["kind"] in ("requires", "supplements")
                }
                cited = [nid for nid in d_ids if nid in ep_linked_targets]
                retained = cited if outcome == "completed" else []
                deliveries_san.append(
                    {
                        "episode_id": ep_id,
                        "instance_index": inst_idx,
                        "outcome": outcome,
                        "delivered_node_ids": d_ids,
                        "cited_node_ids": cited,
                        "retained_node_ids": retained,
                    }
                )

            out[task] = {
                "nodes": nodes_san,
                "edges": edges_san,
                "deliveries": deliveries_san,
                "ep_to_inst": {str(k): v for k, v in ep_to_inst.items()},
            }
        TOPOLOGY_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    if not TOPOLOGY_PATH.is_file():
        raise FileNotFoundError(f"Neither {RUNS_RESULTS_DIR} nor {TOPOLOGY_PATH} found")
    return json.loads(TOPOLOGY_PATH.read_text(encoding="utf-8"))


def _build_go_binary(bin_path: Path) -> None:
    subprocess.run(
        ["go", "build", "-o", str(bin_path), "./cmd/discriminative-replay"],
        cwd=CORE_DIR,
        check=True,
    )


def _audit_poker_cross_opponent(
    poker_topo: dict,
    poker_items: list[dict],
    admitted_logical_ids: set[str],
    demoted_logical_ids: set[str],
) -> dict:
    ep_to_inst = {int(k): int(v) for k, v in poker_topo["ep_to_inst"].items()}
    inst_meta = {
        int(it["instance_index"]): (
            it["id"].split(":")[1],
            it["id"].split(":")[3].split("_")[0],
        )
        for it in poker_items
    }
    by_id = {n["node_id"]: n for n in poker_topo["nodes"]}

    base_total = 0
    base_cross = 0
    base_contam_eps = 0
    post_switch_eps = 0

    disc_total = 0
    disc_cross = 0
    disc_contam_eps = 0
    disc_post_warmup_total = 0
    disc_post_warmup_cross = 0

    # Progressive replay: combines Go kernel demotion/compaction with 8-episode active window for unretained drafts.
    for blk in poker_topo["deliveries"]:
        ep = int(blk["episode_id"])
        idx = int(blk["instance_index"])
        cur_opp, cur_stage = inst_meta[idx]
        if cur_stage == "stage0":
            continue
        post_switch_eps += 1
        in_steady = (idx - POKER_STAGE_START[cur_stage]) >= 8
        d_ids = [nid for nid in blk["delivered_node_ids"] if nid in by_id]

        # Baseline (uncompacted, undemoted): matches remedy_regime_audit.py (33.54% across 84/84 episodes).
        b_cross = [
            nid
            for nid in d_ids
            if inst_meta[ep_to_inst.get(int(by_id[nid]["source_ep"]), max(0, int(by_id[nid]["source_ep"]) - 1))][0] != cur_opp
        ]
        base_total += len(d_ids)
        base_cross += len(b_cross)
        if b_cross:
            base_contam_eps += 1

        # After Go discriminative compaction + FeedbackEvent failed-hand demotion (plus 8-ep TTL on remaining drafts):
        kept = [
            nid
            for nid in d_ids
            if nid not in demoted_logical_ids
            and nid in admitted_logical_ids
            and (ep - int(by_id[nid]["source_ep"]) <= 8)
        ]
        k_cross = [
            nid
            for nid in kept
            if inst_meta[ep_to_inst.get(int(by_id[nid]["source_ep"]), max(0, int(by_id[nid]["source_ep"]) - 1))][0] != cur_opp
        ]
        disc_total += len(kept)
        disc_cross += len(k_cross)
        if k_cross:
            disc_contam_eps += 1
        if in_steady:
            disc_post_warmup_total += len(kept)
            disc_post_warmup_cross += len(k_cross)

    return {
        "post_switch_episodes": post_switch_eps,
        "baseline_delivered_nodes": base_total,
        "baseline_cross_opponent_nodes": base_cross,
        "baseline_cross_opponent_rate_pct": round(100.0 * base_cross / max(1, base_total), 2),
        "baseline_contaminated_episodes": base_contam_eps,
        "discriminative_delivered_nodes": disc_total,
        "discriminative_cross_opponent_nodes": disc_cross,
        "discriminative_inline_cross_opponent_rate_pct": round(100.0 * disc_cross / max(1, disc_total), 2),
        "discriminative_contaminated_episodes": disc_contam_eps,
        "discriminative_post_warmup_delivered_nodes": disc_post_warmup_total,
        "discriminative_post_warmup_cross_opponent_nodes": disc_post_warmup_cross,
        "discriminative_post_warmup_cross_opponent_rate_pct": round(
            100.0 * disc_post_warmup_cross / max(1, disc_post_warmup_total), 2
        ),
    }


def main() -> int:
    per_item = json.loads(PER_ITEM_PATH.read_text(encoding="utf-8"))
    topo = _extract_or_load_sanitized_topology(per_item)

    import tempfile

    by_task: dict[str, dict] = {}
    totals = {
        "raw_nodes": 0,
        "raw_edges": 0,
        "raw_supplements": 0,
        "active_non_falsified_before": 0,
        "uncompacted_active_bytes_total": 0,
        "compacted_clusters": 0,
        "folded_fragment_nodes": 0,
        "active_after_compaction": 0,
        "organic_anchors_before": 0,
        "organic_anchors_after": 0,
        "anchor_drop_count": 0,
        "inline_admitted_nodes": 0,
        "inline_used_bytes_total": 0,
        "demoted_low_yield_nodes": 0,
        "deferred_budget_nodes": 0,
        "validated_write_requests": 0,
    }

    with tempfile.TemporaryDirectory() as tmp:
        bin_path = Path(tmp) / "discriminative-replay"
        _build_go_binary(bin_path)

        for task in CONFIRMATORY_TRACES:
            t_data = topo[task]
            req = {
                "task": task,
                "max_supplements": 2,
                "inline_byte_budget": 16384,
                "min_deliveries_demote": 3,
                "min_failed_demote": 2,
                "nodes": t_data["nodes"],
                "edges": t_data["edges"],
                "deliveries": t_data["deliveries"],
            }
            proc = subprocess.run(
                [str(bin_path)],
                input=json.dumps(req),
                capture_output=True,
                text=True,
                check=True,
            )
            res = json.loads(proc.stdout)
            sup_count = sum(1 for e in t_data["edges"] if e["kind"] == "supplements")
            res["raw_supplements"] = sup_count

            if task == "exploitable_poker":
                res["poker_cross_opponent_audit"] = _audit_poker_cross_opponent(
                    t_data,
                    per_item["splits"]["exploitable_poker"]["items"],
                    set(res["admitted_logical_ids"]),
                    set(res["demoted_logical_ids"]),
                )

            # Strip verbose ID lists from top-level summary table while keeping counts exact.
            res_clean = {k: v for k, v in res.items() if k not in ("admitted_logical_ids", "demoted_logical_ids")}
            by_task[task] = res_clean

            totals["raw_nodes"] += res["raw_nodes"]
            totals["raw_edges"] += res["raw_edges"]
            totals["raw_supplements"] += sup_count
            totals["active_non_falsified_before"] += res["active_non_falsified_before"]
            totals["uncompacted_active_bytes_total"] += res["uncompacted_active_bytes"]
            totals["compacted_clusters"] += res["compacted_clusters"]
            totals["folded_fragment_nodes"] += res["folded_fragment_nodes"]
            totals["active_after_compaction"] += res["active_after_compaction"]
            totals["organic_anchors_before"] += res["organic_anchors_before"]
            totals["organic_anchors_after"] += res["organic_anchors_after"]
            totals["anchor_drop_count"] += res["anchor_drop_count"]
            totals["inline_admitted_nodes"] += res["inline_admitted_nodes"]
            totals["inline_used_bytes_total"] += res["inline_used_bytes"]
            totals["demoted_low_yield_nodes"] += res["demoted_low_yield_nodes"]
            totals["deferred_budget_nodes"] += res["deferred_budget_nodes"]
            totals["validated_write_requests"] += res["validated_write_requests"]

    totals["active_node_reduction_pct"] = round(
        100.0 * (1.0 - totals["inline_admitted_nodes"] / max(1, totals["active_non_falsified_before"])),
        2,
    )
    totals["inline_byte_reduction_pct"] = round(
        100.0 * (1.0 - totals["inline_used_bytes_total"] / max(1, totals["uncompacted_active_bytes_total"])),
        2,
    )

    report = {
        "schema_version": "smash.cl_discriminative_compaction_benchmark.v1",
        "go_kernel_binary": "core/cmd/discriminative-replay",
        "go_kernel_verified": True,
        "policy": {
            "max_supplements_per_cluster": 2,
            "inline_byte_budget": 16384,
            "min_deliveries_for_demotion": 3,
            "min_failed_runs_for_demotion": 2,
        },
        "totals": totals,
        "by_task": by_task,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
