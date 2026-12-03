"""Stage 1b analysis: all Stage 1 dev arms + PledgeMem v2 (train-only / online), official TGC/SGC, lenient TGC, paired
McNemar, injected chars per task, error breakdown, Stage 1b ledger audit, offline stress test.

  python -I analyze_s1b.py   -> experiments/appworld-stage1/reports/stage1b_summary.json  (stage1_summary.json untouched)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as an  # noqa: E402
import index as ix  # noqa: E402

RUN = ix.RUN
LEDGER_1B = RUN / "ledger_iter1b.jsonl"
HARD_CAP_1B = 2.50
EXPS = {"nomem": "s1_nomem_dev", "nomem_rep2": "s1_nomem_dev_rep2", "bm25": "s1_bm25_dev", "wikitrace": "s1_wikitrace_dev",
        "pledgemem_v1": "s1_pledgemem_dev", "pledgemem_v2_trainonly": "s1b_pledgemem_trainonly_dev",
        "pledgemem_v2_online": "s1b_pledgemem_online_dev"}
V2 = ("pledgemem_v2_trainonly", "pledgemem_v2_online")


def injected_chars(exp, tids):
    """Chars actually sent to the model per task: begin note + every after_step note that was followed by another step."""
    tot, n = 0, 0
    for t in tids:
        p = ix.task_dir(f"{exp}/{t}") / "m0" / "trajectory.json"
        if not p.exists():
            continue
        tr = json.loads(p.read_text())
        tot += len(tr.get("begin_note") or "") + sum(len(s.get("note_appended_next") or "") for s in tr["steps"][:-1])
        n += 1
    return round(tot / max(1, n))


def answer_mismatch(exp):
    ind = an.load_eval(exp)["individual"]
    return sorted(t for t, v in ind.items() if any(f["requirement"] == "assert answers match." for f in v["failures"]))


def ledger_1b():
    L = [json.loads(l) for l in LEDGER_1B.read_text().splitlines() if l.strip()]
    ag = [r for r in L if r.get("phase") == "agent"]
    by = Counter()
    for r in L:
        by[r.get("exp", "?")] += r.get("cost_usd", 0)
    P, C = sum(r["prompt_tokens"] for r in ag), sum(r["cached_tokens"] for r in ag)
    return {"file": str(LEDGER_1B.relative_to(ix.ROOT)), "total_usd": round(sum(r.get("cost_usd", 0) for r in L), 4),
            "hard_cap_usd": HARD_CAP_1B, "n_records": len(L), "n_errors": sum(1 for r in L if r.get("error")),
            "models": sorted({r["model"] for r in L}), "by_exp_usd": {k: round(v, 4) for k, v in sorted(by.items())},
            "agent_prompt_tokens": P, "agent_cached_tokens": C, "agent_cache_hit_rate": round(C / max(1, P), 4),
            "note": "s1b_pledgemem_trainonly_dev includes a 1-task smoke run (3ab5b8b_2) that was kept as that task's result"}


def main():
    tids = an.ids("dev")
    arms = {}
    for name, exp in EXPS.items():
        b = an.arm_block(None, exp=exp)
        if b is None:
            print(f"missing eval: {exp}")
            continue
        b["mean_injected_chars"] = injected_chars(exp, tids)
        b["answer_mismatch_tasks"] = answer_mismatch(exp)
        b["answer_mismatch"] = len(b["answer_mismatch_tasks"])
        arms[name] = b
    paired = {}
    for x in V2:
        for y in ("nomem", "nomem_rep2", "bm25", "wikitrace", "pledgemem_v1"):
            if x in arms and y in arms:
                paired[f"{x}_vs_{y}"] = an.paired(arms[x], arms[y])
    if all(v in arms for v in V2):
        paired["pledgemem_v2_online_vs_pledgemem_v2_trainonly"] = an.paired(arms[V2[1]], arms[V2[0]])
    table = []
    for name, b in arms.items():
        d = b["diagnostics"]
        table.append({"arm": name, "exp": b["exp"], "n": b["n_eval"], "TGC": b["TGC"], "SGC": b["SGC"], "TGC_lenient": b["TGC_lenient"],
                      "n_success": b["n_success"], "mean_injected_chars": b["mean_injected_chars"],
                      "answer_mismatch": b["answer_mismatch"], "calls_401": d.get("401", 0), "calls_422": d.get("422", 0),
                      "tasks_401": d.get("tasks_with_401", 0), "tasks_422": d.get("tasks_with_422", 0),
                      "pagination_miss_calls": d.get("pagination_miss", 0), "pagination_miss_tasks": d.get("tasks_pagination_miss", 0),
                      "no_op_pass_fail_tasks": d.get("tasks_no_op_pass_fail", 0), "mean_interactions": b["mean_interactions"],
                      "usd": b["usd"], "cache_hit_rate": b["cache_hit_rate"]})
    led = ledger_1b()
    st = HERE / "reports" / "stage1b_stress_test.json"
    stress = json.loads(st.read_text()) if st.exists() else None
    per = sum(arms[v]["usd"] for v in V2 if v in arms) / max(1, sum(arms[v]["n_run"] for v in V2 if v in arms))
    out = {"ledger_iter1b": led, "dev57_table": table, "paired": paired,
           "memory_log_v2": {v: arms[v]["memory_log"] for v in V2 if v in arms},
           "stress_test": None if stress is None else {
               "clean_world": stress["clean_world"],
               "v2": {k: stress["v2"][k] for k in ("drifted_edge_withholding_rate", "n_drifted_cases", "healthy_control_false_drop_rate",
                                                   "n_control_checks", "by_class", "by_perturbation")},
               "v1_verify_same_cases": {k: stress["v1_verify_same_cases"][k] for k in ("drifted_edge_withholding_rate", "healthy_control_false_drop_rate", "by_perturbation")},
               "full": "experiments/appworld-stage1/reports/stage1b_stress_test.json"},
           "stage2_projection": {"usd_per_task_run_v2_dev": round(per, 5), "TC_417": round(per * 417, 2), "TN_168": round(per * 168, 2),
                                 "TC_plus_TN_one_arm": round(per * 585, 2), "note": "dev lower bound; test_challenge is harder, x1.5 margin advisable"},
           "arms": {k: {kk: vv for kk, vv in v.items()} for k, v in arms.items()}}
    for b in out["arms"].values():
        b["success"] = {t: int(v) for t, v in b["success"].items()}
    (HERE / "reports" / "stage1b_summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"ledger_iter1b": led, "dev57_table": table,
                      "paired": {k: {kk: vv for kk, vv in v.items() if kk not in ("win_tasks", "loss_tasks")} | {"W": v["win_tasks"], "L": v["loss_tasks"]} for k, v in paired.items()},
                      "answer_mismatch": {k: v["answer_mismatch_tasks"] for k, v in arms.items()},
                      "memory_log_v2": out["memory_log_v2"], "stage2_projection": out["stage2_projection"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
