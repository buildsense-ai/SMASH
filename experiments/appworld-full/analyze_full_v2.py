"""PledgeMem-Full v2 analysis -> experiments/appworld-full/reports/full_v2_tc60_summary.json ($0).

Run with PM_FULL_LEDGER=ledger_full_v2.jsonl (the v2 iteration's own ledger). Reuses analyze_full.py helpers read-only; the v1
report (full_pilot_summary.json) and v1 ledger are not written. Official eval JSON is read here for ANALYSIS ONLY.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fenv  # noqa: E402

fenv.setup()
import analyze_full as af  # noqa: E402

OUT = HERE / "reports" / "full_v2_tc60_summary.json"
V2 = "full_v2_pledgemem_tc60"
ARMS = {**af.TC_BASE,
        "full_llmclean_only_tc60 (LLM-clean only)": af.RF / "full_llmclean_only_tc60.eval.json",
        "full_pledgemem_tc60 (Full v1)": af.RF / "full_pledgemem_tc60.eval.json",
        V2: af.RF / f"{V2}.eval.json"}
FOCUS = ["476b213_2", "476b213_3", "5238afc_2", "1c4bd27_2", "245cb43_1"]
V1_REGRESSIONS = ["5238afc_2", "1c4bd27_2", "476b213_2", "476b213_3"]


def traj(exp: str, t: str) -> dict | None:
    p = fenv.OUTPUTSF / exp / "tasks" / t / "m0" / "trajectory.json"
    return json.loads(p.read_text()) if p.exists() else None


def telemetry_v2(tids: list[str]) -> dict:
    base = af.telemetry(V2, tids)
    trig, sup, wq = Counter(), Counter(), Counter()
    sem_calls, sem_cost, qtasks = 0, 0.0, 0
    for t in tids:
        tr = traj(V2, t)
        if not tr:
            continue
        ml = tr.get("memory_log") or {}
        trig.update(ml.get("branch_triggers") or {})
        sup.update(ml.get("branch_triggers_suppressed") or {})
        sem_calls += ml.get("branch_semverify_calls", 0) or 0
        sem_cost += ml.get("branch_semverify_cost_usd", 0.0) or 0.0
        qtasks += bool(ml.get("query_task"))
        if ml.get("query_task"):
            wq.update(ml.get("branch_items_withheld") or {})
    return {**base, "branch_triggers": dict(trig), "branch_triggers_suppressed": dict(sup),
            "branch_semverify_calls": sem_calls, "branch_semverify_cost_usd": round(sem_cost, 6),
            "query_tasks (cc v2.1)": qtasks, "branch_items_withheld_on_query_tasks": dict(wq)}


def focus(I: dict, tids: list[str]) -> dict:
    out = {}
    for t in FOCUS:
        row = {k: (bool(v[t]["success"]) if v and t in v else None) for k, v in I.items()}
        tr = traj(V2, t)
        if tr:
            ml = tr.get("memory_log") or {}
            row["v2_memory"] = {k: ml.get(k) for k in ("cc_form", "cc_decision", "query_task", "branch_triggers",
                                                     "branch_triggers_suppressed", "branch_calls", "branch_items_proposed",
                                                     "branch_items_delivered", "branch_items_withheld", "branch_semverify_calls")}
            row["v2_branch_runs"] = [{k: r.get(k) for k in ("trigger", "detail", "step", "targets", "query_task", "verdicts", "late", "error")}
                                     for r in ml.get("branch_runs") or []]
            row["v2_n_steps"] = len(tr.get("steps") or [])
        if I.get(V2) and t in I[V2] and not I[V2][t]["success"]:
            row["v2_failures"] = [f["requirement"] for f in I[V2][t]["failures"]][:6]
            row["v2_failure_kind"] = af.kind(I[V2][t]["failures"])
        out[t] = row
    return out


def main():
    tc60 = json.loads((fenv.INDEXF / "tc60_tasks.json").read_text())
    ids = tc60["tasks"]
    I = {k: af.ind(p) for k, p in ARMS.items()}
    missing = [k for k, v in I.items() if v is None]
    out = {"ledger_v2": af.ledger(), "code_sha256_16": af.code_hashes(), "experiment": V2, "missing_arms": missing,
           "metrics": {k: af.metrics(v, ids) for k, v in I.items() if v}, "paired": {}, "focus_tasks": focus(I, ids)}
    if I.get(V2):
        for bk, bv in I.items():
            if bk != V2 and bv:
                out["paired"][f"{V2} vs {bk}"] = af.paired(I[V2], bv, ids)
        out["telemetry"] = {V2: telemetry_v2(ids),
                            "full_pledgemem_tc60 (Full v1)": af.telemetry("full_pledgemem_tc60", ids),
                            "full_llmclean_only_tc60": af.telemetry("full_llmclean_only_tc60", ids)}
        v2 = I[V2]
        out["v1_branch_regressions_in_v2"] = {t: bool(v2[t]["success"]) for t in V1_REGRESSIONS if t in v2}
    rs = af.RF / f"{V2}.jsonl"
    if rs.exists():
        rows = [json.loads(l) for l in rs.read_text().splitlines() if l.strip()]
        out["run_status"] = dict(Counter(r.get("status") for r in rows))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"ledger_total": out["ledger_v2"]["total_usd"], "metrics": out["metrics"],
                      "missing": missing}, indent=1))


if __name__ == "__main__":
    main()
