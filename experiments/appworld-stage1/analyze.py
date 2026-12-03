"""Stage 1 analysis: official TGC/SGC, lenient TGC, paired McNemar, efficiency, diagnostics, spend & cache audit.

  python -I analyze.py   -> experiments/appworld-stage1/reports/stage1_summary.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import index as ix  # noqa: E402
import llm  # noqa: E402

RUN = ix.RUN
ARMS = ("nomem", "bm25", "wikitrace", "pledgemem")
REPORTS = HERE / "reports"


def ids(split):
    return [l.strip() for l in (ix.DATA / "datasets" / f"{split}.txt").read_text().splitlines() if l.strip()]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_eval(exp):
    p = RUN / "results" / f"{exp}.eval.json"
    return json.loads(p.read_text()) if p.exists() else None


def latest_results(exp):
    p = RUN / "results" / f"{exp}.jsonl"
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                out[r["task_id"]] = r
    return out


def diag(exp, tids):
    c = Counter()
    for t in tids:
        calls = [x for x in ix.m0_calls(f"{exp}/{t}") if x.get("app") and x.get("app") != "api_docs"]
        st = Counter(x["status"] for x in calls)
        c["calls"] += len(calls)
        c["401"] += st.get(401, 0)
        c["422"] += st.get(422, 0)
        c["4xx"] += sum(v for k, v in st.items() if 400 <= int(k) < 500)
        c["tasks_with_401"] += st.get(401, 0) > 0
        c["tasks_with_422"] += st.get(422, 0) > 0
        # pagination miss: a list call returned exactly page_limit items and no later page of the same endpoint
        for i, x in enumerate(calls):
            if x["status"] != 200 or not isinstance(x["response_body"], list):
                continue
            lim = (x.get("args") or {}).get("page_limit", ix.page_limit_default(x["app"], x["api"]))
            if lim is None or len(x["response_body"]) != lim:
                continue
            pi = (x.get("args") or {}).get("page_index", 0)
            if not any((y["app"], y["api"]) == (x["app"], x["api"]) and (y.get("args") or {}).get("page_index", 0) > pi for y in calls[i + 1:]):
                c["pagination_miss"] += 1
    return dict(c)


def pagination_miss_tasks(exp, tids):
    n = 0
    for t in tids:
        calls = [x for x in ix.m0_calls(f"{exp}/{t}") if x.get("app") and x.get("app") != "api_docs"]
        miss = False
        for i, x in enumerate(calls):
            if x["status"] != 200 or not isinstance(x["response_body"], list):
                continue
            lim = (x.get("args") or {}).get("page_limit", ix.page_limit_default(x["app"], x["api"]))
            if lim is None or len(x["response_body"]) != lim:
                continue
            pi = (x.get("args") or {}).get("page_index", 0)
            if not any((y["app"], y["api"]) == (x["app"], x["api"]) and (y.get("args") or {}).get("page_index", 0) > pi for y in calls[i + 1:]):
                miss = True
        n += miss
    return n


def arm_block(arm, split="dev", tag="", exp=None):
    exp = exp or f"s1_{arm}_{split}" + (f"_{tag}" if tag else "")
    ev = load_eval(exp)
    res = latest_results(exp)
    tids = ids(split)
    if ev is None:
        return None
    ind = ev["individual"]
    succ = {t: bool(ind[t]["success"]) for t in tids if t in ind}
    lenient = {t: all(f.get("label") == "no_op_pass" for f in ind[t]["failures"]) for t in tids if t in ind}
    nopass_fail = {t: any(f.get("label") == "no_op_pass" for f in ind[t]["failures"]) for t in tids if t in ind}
    rr = [res[t] for t in tids if t in res]
    n = len(rr)
    pt = sum(r.get("prompt_tokens", 0) for r in rr)
    ct = sum(r.get("cached_tokens", 0) for r in rr)
    d = diag(exp, tids)
    d["tasks_pagination_miss"] = pagination_miss_tasks(exp, tids)
    d["tasks_no_op_pass_fail"] = sum(nopass_fail.values())
    # memory-side logs
    mem = Counter()
    for t in tids:
        p = ix.task_dir(f"{exp}/{t}") / "m0" / "trajectory.json"
        if p.exists():
            ml = json.loads(p.read_text()).get("memory_log") or {}
            for k, v in ml.items():
                if isinstance(v, (int, float)):
                    mem[k] += v
                elif k == "drill_downs":
                    mem["drill_downs"] += len(v)
                    mem["tasks_with_drill"] += bool(v)
                elif k == "withheld_reasons":
                    for kk, vv in v.items():
                        mem[f"withheld:{kk}"] += vv
    return {"exp": exp, "n_eval": len(succ), "n_run": n,
            "TGC": ev["aggregate"].get("task_goal_completion"),
            "SGC": ev["aggregate"].get("scenario_goal_completion"),
            "TGC_lenient": round(100 * sum(lenient.values()) / max(1, len(lenient)), 2),
            "n_success": sum(succ.values()), "success": succ,
            "mean_interactions": round(sum(r.get("n_steps", 0) for r in rr) / max(1, n), 2),
            "mean_prompt_tokens": round(pt / max(1, n)), "mean_cached_tokens": round(ct / max(1, n)),
            "mean_output_tokens": round(sum(r.get("completion_tokens", 0) for r in rr) / max(1, n)),
            "cache_hit_rate": round(ct / max(1, pt), 4), "usd": round(sum(r.get("cost_usd", 0) for r in rr), 4),
            "mean_wall_s": round(sum(r.get("wall_s", 0) for r in rr) / max(1, n), 1),
            "statuses": dict(Counter(r.get("status") for r in rr)), "diagnostics": d, "memory_log": dict(mem)}


def paired(a, b):
    ts = sorted(set(a["success"]) & set(b["success"]))
    w = [t for t in ts if a["success"][t] and not b["success"][t]]
    l = [t for t in ts if b["success"][t] and not a["success"][t]]
    return {"n": len(ts), "wins": len(w), "losses": len(l), "net": len(w) - len(l), "mcnemar_p": round(mcnemar_exact(len(w), len(l)), 4),
            "win_tasks": w, "loss_tasks": l}


def ledger_audit():
    L = [json.loads(l) for l in llm.LEDGER.read_text().splitlines() if l.strip()]
    by_phase = Counter()
    for r in L:
        by_phase[r.get("phase", "?") + "|" + r.get("arm", "")] += r.get("cost_usd", 0)
    ag = [r for r in L if r.get("phase") == "agent" and r.get("model") == llm.LLM_MODEL]
    P = sum(r["prompt_tokens"] for r in ag)
    C = sum(r["cached_tokens"] for r in ag)
    llm_all = [r for r in L if r.get("model") == llm.LLM_MODEL]
    return {"total_usd": round(sum(r.get("cost_usd", 0) for r in L), 4), "n_records": len(L),
            "n_errors": sum(1 for r in L if r.get("error")),
            "by_phase_arm_usd": {k: round(v, 4) for k, v in sorted(by_phase.items())},
            "agent_prompt_tokens": P, "agent_cached_tokens": C, "agent_cache_hit_rate": round(C / max(1, P), 4),
            "all_llm_cache_hit_rate": round(sum(r["cached_tokens"] for r in llm_all) / max(1, sum(r["prompt_tokens"] for r in llm_all)), 4),
            "price_table_usd_per_M": llm.PRICE, "hard_cap": llm.HARD_CAP, "stop_at": llm.STOP_AT}


def main():
    REPORTS.mkdir(exist_ok=True)
    out = {"ledger": ledger_audit(), "arms": {}, "paired": {}}
    tr = arm_block("nomem", "train")
    if tr:
        tr = {k: v for k, v in tr.items() if k != "success"}
        out["train_nomem"] = tr
    for a in ARMS:
        b = arm_block(a)
        if b:
            out["arms"][a] = b
    A = out["arms"]
    for x, y in [("bm25", "nomem"), ("wikitrace", "nomem"), ("pledgemem", "nomem"), ("pledgemem", "bm25"), ("pledgemem", "wikitrace")]:
        if x in A and y in A:
            out["paired"][f"{x}_vs_{y}"] = paired(A[x], A[y])
    rep = arm_block("nomem", "dev", "rep2")
    if rep and "nomem" in A:
        pr = paired(rep, A["nomem"])
        stable_fail = sorted(t for t in rep["success"] if not rep["success"][t] and not A["nomem"]["success"][t])
        out["noise_floor"] = {"nomem_rep2": {k: v for k, v in rep.items() if k != "success"},
                              "rep2_vs_rep1": pr, "flips": pr["wins"] + pr["losses"],
                              "nomem_stable_failures_both_reps": stable_fail,
                              "stable_failures_fixed_by_arm": {a: [t for t in stable_fail if A[a]["success"].get(t)] for a in A if a != "nomem"},
                              "paired_vs_rep2": {f"{a}_vs_nomem_rep2": {k: v for k, v in paired(A[a], rep).items()} for a in A if a != "nomem"}}
        rep["success"] = {t: int(v) for t, v in rep["success"].items()}
    # answer-mismatch failures (agent passed answer= on an action task, or wrong answer)
    am = {}
    for a in list(A) + (["nomem_rep2"] if rep else []):
        exp = f"s1_{a}_dev" if a != "nomem_rep2" else "s1_nomem_dev_rep2"
        ind = load_eval(exp)["individual"]
        am[a] = sorted(t for t, v in ind.items() if any(f["requirement"] == "assert answers match." for f in v["failures"]))
    out["answer_mismatch_failures"] = am
    # stage 2 projection from measured dev cost per task-run (mean over the arms run)
    runs = [(b["usd"], b["n_run"]) for b in A.values() if b["n_run"]]
    per = sum(u for u, _ in runs) / max(1, sum(n for _, n in runs))
    out["stage2_projection"] = {"usd_per_task_run_dev_mean": round(per, 5), "TN_168_TC_417_tasks": 585,
                                "usd_one_arm": round(per * 585, 2), "usd_four_arms": round(per * 585 * 4, 2),
                                "note": "test_challenge tasks are harder (more steps); treat as lower bound, x1.5 margin advisable"}
    for b in A.values():
        b["success"] = {t: int(v) for t, v in b["success"].items()}
    (REPORTS / "stage1_summary.json").write_text(json.dumps(out, indent=1, default=str))
    show = {k: v for k, v in out.items() if k != "arms"}
    show["arms"] = {a: {k: v for k, v in b.items() if k != "success"} for a, b in A.items()}
    print(json.dumps(show, indent=1, default=str))


if __name__ == "__main__":
    main()
