"""Analyze SMASH AppWorld 417-TC Contrastive Branch results against Stage-2 baselines.

Produces sanitized:
  - reports/per_item_grades.json
  - reports/summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STAGE2_GRADES = HERE.parent / "appworld-stage2" / "reports" / "per_item_grades.json"


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def scenario_of(tid: str) -> str:
    return tid.split("_")[0]


def sgc_stats(grades: dict[str, bool]) -> tuple[int, int]:
    by_sc: dict[str, list[bool]] = defaultdict(list)
    for tid, ok in grades.items():
        by_sc[scenario_of(tid)].append(bool(ok))
    passed = sum(1 for sc, vals in by_sc.items() if vals and all(vals))
    return passed, len(by_sc)


def paired_compare(ours: dict[str, bool], base: dict[str, bool]) -> dict[str, Any]:
    common = sorted(set(ours) & set(base))
    wins = [t for t in common if ours[t] and not base[t]]
    losses = [t for t in common if (not ours[t]) and base[t]]
    both_pass = sum(1 for t in common if ours[t] and base[t])
    both_fail = sum(1 for t in common if (not ours[t]) and (not base[t]))
    p_val = mcnemar_exact(len(wins), len(losses))
    our_tgc = sum(1 for t in common if ours[t])
    base_tgc = sum(1 for t in common if base[t])
    our_sgc, n_sc = sgc_stats({t: ours[t] for t in common})
    base_sgc, _ = sgc_stats({t: base[t] for t in common})
    return {
        "n": len(common),
        "ours_tgc": our_tgc,
        "base_tgc": base_tgc,
        "delta_tgc_pp": round(100.0 * (our_tgc - base_tgc) / max(1, len(common)), 2),
        "ours_sgc": our_sgc,
        "base_sgc": base_sgc,
        "n_scenarios": n_sc,
        "delta_sgc_pp": round(100.0 * (our_sgc - base_sgc) / max(1, n_sc), 2),
        "wins": len(wins),
        "losses": len(losses),
        "net": len(wins) - len(losses),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_p": round(p_val, 6),
        "win_ids": wins,
        "loss_ids": losses,
    }


def summarize_ledger(ledger_path: Path) -> dict[str, Any]:
    by_phase: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    )
    if ledger_path.exists():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            st = by_phase[r.get("phase") or "unknown"]
            st["calls"] += 1
            st["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
            st["cached_tokens"] += int(r.get("cached_tokens") or 0)
            st["completion_tokens"] += int(r.get("completion_tokens") or 0)
            st["cost_usd"] += float(r.get("cost_usd") or 0.0)
    out = {}
    for ph, st in sorted(by_phase.items()):
        pt = st["prompt_tokens"]
        ct = st["cached_tokens"]
        out[ph] = {
            **st,
            "cost_usd": round(st["cost_usd"], 4),
            "cache_hit_pct": round(100.0 * ct / max(1, pt), 2),
        }
    return out


def analyze(run_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = run_dir / "evals" / "tc417_contrastive"
    rec_dir = run_dir / "receipts" / "tc417_contrastive"
    train_eval_dir = run_dir / "evals" / "train_seed"

    grades: dict[str, bool] = {}
    for ep in sorted(eval_dir.glob("*.eval.json")):
        tid = ep.name.removesuffix(".eval.json")
        ev = json.loads(ep.read_text(encoding="utf-8"))
        grades[tid] = bool(ev.get("success"))

    train_grades: dict[str, bool] = {}
    if train_eval_dir.exists():
        for ep in sorted(train_eval_dir.glob("*.eval.json")):
            tid = ep.name.removesuffix(".eval.json")
            ev = json.loads(ep.read_text(encoding="utf-8"))
            train_grades[tid] = bool(ev.get("success"))

    # Telemetry from receipts
    total_steps = 0
    silent_steps = 0
    card_bytes: list[int] = []
    quote_verified = 0
    cards_total = 0
    tasks_with_card: set[str] = set()
    stale_secrets = 0
    placeholder_reuse = 0
    read_turns_calls = 0
    backtraces_4xx = 0
    pagination_alerts = 0
    auth_notes = 0
    pitfall_notes = 0
    step_counts: list[int] = []
    cc_decisions = Counter()
    watchdog_by_api = Counter()
    rec_by_tid: dict[str, dict[str, Any]] = {}

    for rp in sorted(rec_dir.glob("*.json")):
        rec = json.loads(rp.read_text(encoding="utf-8"))
        tid = rec["task_id"]
        rec_by_tid[tid] = rec
        step_counts.append(int(rec.get("n_steps") or 0))
        ml = rec.get("memory_log") or {}
        total_steps += int(ml.get("total_steps") or 0)
        silent_steps += int(ml.get("silent_steps") or 0)
        stale_secrets += int(ml.get("stale_secret_reuse") or 0)
        placeholder_reuse += int(ml.get("mask_placeholder_reuse") or 0)
        read_turns_calls += int(ml.get("read_turns_calls") or 0)
        backtraces_4xx += int(ml.get("backtraces_4xx") or 0)
        pagination_alerts += int(ml.get("pagination_alerts") or 0)
        auth_notes += int(ml.get("auth_notes") or 0)
        pitfall_notes += int(ml.get("pitfall_notes") or 0)
        if ml.get("cc_decision"):
            cc_decisions[str(ml["cc_decision"])] += 1
        cards = ml.get("watchdog_cards") or []
        if cards:
            tasks_with_card.add(tid)
        for c in cards:
            cards_total += 1
            card_bytes.append(int(c.get("bytes") or 0))
            if c.get("quote_verified"):
                quote_verified += 1
            watchdog_by_api[f"{c.get('app')}.{c.get('api')}"] += 1

    tgc_pass = sum(1 for v in grades.values() if v)
    sgc_pass, n_sc = sgc_stats(grades)

    # Compare against Stage-2 arms
    s2_raw = json.loads(STAGE2_GRADES.read_text(encoding="utf-8"))
    s2_items = ((s2_raw.get("splits") or {}).get("test_challenge") or {}).get("items") or []
    s2_tc: dict[str, dict[str, bool]] = defaultdict(dict)
    for item in s2_items:
        tid = item["id"]
        for arm_name, val in (item.get("grades") or {}).items():
            s2_tc[arm_name][tid] = bool(val)
    comparisons = {}
    for arm_name, arm_grades in sorted(s2_tc.items()):
        comparisons[arm_name] = paired_compare(grades, arm_grades)

    # Subgroup analysis on tasks where Watchdog actually fired vs stayed silent
    fired_vs_smash = {}
    silent_vs_smash = {}
    fired_vs_nomem = {}
    if "pledgemem_online" in s2_tc:
        pm = s2_tc["pledgemem_online"]
        fired_ids = sorted(tasks_with_card & set(grades) & set(pm))
        silent_ids = sorted((set(grades) - tasks_with_card) & set(pm))
        fired_vs_smash = paired_compare({t: grades[t] for t in fired_ids}, {t: pm[t] for t in fired_ids})
        silent_vs_smash = paired_compare({t: grades[t] for t in silent_ids}, {t: pm[t] for t in silent_ids})
    if "nomem" in s2_tc:
        nm = s2_tc["nomem"]
        fired_ids = sorted(tasks_with_card & set(grades) & set(nm))
        fired_vs_nomem = paired_compare({t: grades[t] for t in fired_ids}, {t: nm[t] for t in fired_ids})

    # Per-round progression (6 rounds)
    meta_tc = (run_dir / "meta" / "datasets" / "test_challenge.txt").read_text(encoding="utf-8").splitlines()
    tc_ids = [x.strip() for x in meta_tc if x.strip()]
    round_prog = []
    for r in range(6):
        r_ids = tc_ids[r * len(tc_ids) // 6 : (r + 1) * len(tc_ids) // 6]
        r_pass = sum(1 for t in r_ids if grades.get(t))
        r_cards = sum(int((rec_by_tid.get(t, {}).get("memory_log") or {}).get("watchdog_cards_emitted") or 0) for t in r_ids)
        round_prog.append(
            {
                "round": r,
                "n": len(r_ids),
                "tgc_pass": r_pass,
                "tgc_pct": round(100.0 * r_pass / max(1, len(r_ids)), 2),
                "watchdog_cards": r_cards,
            }
        )

    # Verify true cross-episode secret leakage in injected notes (excluding current task's own supervisor)
    meta_dir = run_dir / "meta"
    m0_tc_dir = run_dir / "m0" / "tc417_contrastive"
    all_sup_vals: set[str] = set()
    sup_by_tid: dict[str, set[str]] = {}
    if (meta_dir / "tasks").exists():
        for sp in (meta_dir / "tasks").glob("*/specs.json"):
            sup = json.loads(sp.read_text(encoding="utf-8")).get("supervisor") or {}
            vals = {v for k in ("email", "phone_number") if isinstance((v := sup.get(k)), str) and len(v) >= 6}
            sup_by_tid[sp.parent.name] = vals
            all_sup_vals |= vals
    cross_ep_note_leaks = 0
    if m0_tc_dir.exists() and all_sup_vals:
        for tid in grades:
            tp = m0_tc_dir / tid / "trajectory.json"
            if not tp.exists():
                continue
            tr = json.loads(tp.read_text(encoding="utf-8"))
            notes = (tr.get("begin_note") or "") + "\n" + "\n".join(st.get("note_appended_next") or "" for st in (tr.get("steps") or []))
            if not notes.strip():
                continue
            other_vals = all_sup_vals - sup_by_tid.get(tid, set())
            for s in other_vals:
                if s in notes:
                    cross_ep_note_leaks += 1

    summary = {
        "experiment": "tc417_contrastive",
        "split": "test_challenge",
        "n_tasks": len(grades),
        "tgc_pass": tgc_pass,
        "tgc_pct": round(100.0 * tgc_pass / max(1, len(grades)), 2),
        "sgc_pass": sgc_pass,
        "n_scenarios": n_sc,
        "sgc_pct": round(100.0 * sgc_pass / max(1, n_sc), 2),
        "train_seed": {
            "n": len(train_grades),
            "tgc_pass": sum(1 for v in train_grades.values() if v),
            "tgc_pct": round(100.0 * sum(1 for v in train_grades.values() if v) / max(1, len(train_grades)), 2),
        },
        "telemetry": {
            "total_steps": total_steps,
            "mean_steps_per_task": round(statistics.mean(step_counts), 2) if step_counts else 0.0,
            "silent_steps": silent_steps,
            "silence_rate_pct": round(100.0 * silent_steps / max(1, total_steps), 2),
            "tasks_with_watchdog_card": len(tasks_with_card),
            "watchdog_cards_total": cards_total,
            "card_bytes_mean": round(statistics.mean(card_bytes), 1) if card_bytes else 0.0,
            "card_bytes_max": max(card_bytes) if card_bytes else 0,
            "quote_verified_pct": round(100.0 * quote_verified / max(1, cards_total), 2) if cards_total else 100.0,
            "cross_episode_secret_leaks_in_notes": cross_ep_note_leaks,
            "mask_placeholder_reuse": placeholder_reuse,
            "read_turns_calls": read_turns_calls,
            "backtraces_4xx": backtraces_4xx,
            "pagination_alerts": pagination_alerts,
            "auth_notes": auth_notes,
            "pitfall_notes": pitfall_notes,
            "cc_decisions": dict(cc_decisions),
            "top_watchdog_apis": watchdog_by_api.most_common(15),
        },
        "round_progression": round_prog,
        "paired_vs_stage2": comparisons,
        "subgroup_vs_smash_exec": {
            "watchdog_fired_tasks": fired_vs_smash,
            "watchdog_silent_tasks": silent_vs_smash,
            "watchdog_fired_vs_nomem": fired_vs_nomem,
        },
        "ledger_by_phase": summarize_ledger(run_dir / "ledger.jsonl"),
    }

    # Emit in SMASH's canonical smash.per_item_grades.v1 schema for automatic offline verification
    s2_cat_by_id = {it["id"]: it.get("category", "unknown") for it in s2_items}
    v1_items = [
        {
            "id": tid,
            "category": s2_cat_by_id.get(tid, "unknown"),
            "scenario_id": scenario_of(tid),
            "grades": {"smash_contrastive_tc417": 1 if grades[tid] else 0},
        }
        for tid in sorted(grades)
    ]
    v1_doc = {
        "schema_version": "smash.per_item_grades.v1",
        "suite": "appworld-contrastive-tc417",
        "description": "Full 417-task AppWorld Test-Challenge evaluation of SMASH domain-agnostic Off-Loop Contrastive Watchdog Branch (DeepSeek-V4.1-Flash, 6-round zero-GT online streaming, official evaluator).",
        "primary_metric": "TGC_and_SGC",
        "summary_report": "experiments/appworld-contrastive-tc417/reports/summary.json",
        "splits": {
            "test_challenge": {
                "n_items": len(v1_items),
                "arms": {
                    "smash_contrastive_tc417": {
                        "n_tasks": len(v1_items),
                        "tgc_correct": tgc_pass,
                        "TGC": round(100.0 * tgc_pass / max(1, len(v1_items)), 2),
                        "n_scenarios": n_sc,
                        "sgc_correct": sgc_pass,
                        "SGC": round(100.0 * sgc_pass / max(1, n_sc), 2),
                    }
                },
                "items": v1_items,
            }
        },
    }
    (out_dir / "per_item_grades.json").write_text(
        json.dumps(v1_doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", default=str(HERE / "reports"))
    args = ap.parse_args()
    s = analyze(Path(args.run_dir), Path(args.out_dir))
    print(json.dumps({k: s[k] for k in ("n_tasks", "tgc_pass", "tgc_pct", "sgc_pass", "sgc_pct", "telemetry", "ledger_by_phase")}, indent=2))
    for k, v in s["paired_vs_stage2"].items():
        print(f"vs {k}: {v['wins']}W/{v['losses']}L (net {v['net']:+d}, delta_TGC={v['delta_tgc_pp']:+.2f}pp, delta_SGC={v['delta_sgc_pp']:+.2f}pp, p={v['mcnemar_p']})")


if __name__ == "__main__":
    main()
