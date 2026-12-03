"""Stage 2 analysis -> experiments/appworld-stage1/reports/stage2_summary.json

Official TGC / SGC (appworld evaluator), lenient TGC, difficulty strata, combined 585, paired exact McNemar + Holm,
noise floor, online per-round curve, diagnostics, mechanism counters, ledger audit (write vs read, cache), case lists.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s2env  # noqa: E402

s2env.setup()
import analyze as an  # noqa: E402  (stage 1 helpers: mcnemar_exact, diag, pagination_miss_tasks)
import analyze_s1b as a1b  # noqa: E402
import arms2  # noqa: E402
import index as ix  # noqa: E402
import llm  # noqa: E402

RES = s2env.RUN2 / "results"
OUT = s2env.S1 / "reports" / "stage2_summary.json"
ARMS = {"nomem": "s2_nomem_{s}", "bm25_online": "s2_bm25_online_{s}", "wikitrace_online": "s2_wikitrace_online_{s}",
        "pledgemem_online": "s2_pledgemem_online_{s}", "nomem_rep2": "s2_nomem_rep2_{s}", "pledgemem_trainonly": "s2_pledgemem_trainonly_{s}"}
SPL = {"tc": "test_challenge", "tn": "test_normal"}


def diff_of(t):
    return json.loads((ix.DATA / "tasks" / t / "ground_truth" / "metadata.json").read_text())["difficulty"]  # analysis only


def latest(exp):
    p = RES / f"{exp}.jsonl"
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("status") == "ok" or r["task_id"] not in out:
                    out[r["task_id"]] = r
    return out


def block(exp, split):
    p = RES / f"{exp}.eval.json"
    if not p.exists():
        return None
    ev = json.loads(p.read_text())
    ind = ev["individual"]
    tids = s2env.task_ids(split)
    succ = {t: bool(ind[t]["success"]) for t in tids if t in ind}
    lenient = {t: all(f.get("label") == "no_op_pass" for f in ind[t]["failures"]) for t in tids if t in ind}
    res = latest(exp)
    rr = [res[t] for t in tids if t in res]
    n = len(rr)
    P, C = sum(r.get("prompt_tokens", 0) for r in rr), sum(r.get("cached_tokens", 0) for r in rr)
    d = an.diag(exp, tids)
    d["tasks_pagination_miss"] = an.pagination_miss_tasks(exp, tids)
    d["tasks_no_op_pass_fail"] = sum(any(f.get("label") == "no_op_pass" for f in ind[t]["failures"]) for t in tids if t in ind)
    am = sorted(t for t in tids if t in ind and any(f["requirement"] == "assert answers match." for f in ind[t]["failures"]))
    mem = Counter()
    for t in tids:
        tp = ix.task_dir(f"{exp}/{t}") / "m0" / "trajectory.json"
        if tp.exists():
            ml = json.loads(tp.read_text()).get("memory_log") or {}
            for k, v in ml.items():
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)):
                    mem[k] += v
                elif k == "drill_downs":
                    mem["drill_down_calls"] += len(v)
                    mem["tasks_with_drill_down"] += bool(v)
                elif k == "withheld_reasons":
                    for kk, vv in v.items():
                        mem[f"withheld:{kk}"] += vv
                elif k == "cc_decision":
                    mem[f"cc_decision:{v}"] += 1
                elif k == "cc_form":
                    mem[f"cc_form:{v}"] += 1
    strata = {}
    for dl in (1, 2, 3):
        ts = [t for t in succ if diff_of(t) == dl]
        strata[f"d{dl}"] = {"n": len(ts), "TGC": round(100 * sum(succ[t] for t in ts) / max(1, len(ts)), 1)}
    return {"exp": exp, "n_eval": len(succ), "n_run": n, "TGC": ev["aggregate"].get("task_goal_completion"),
            "SGC": ev["aggregate"].get("scenario_goal_completion"), "n_success": sum(succ.values()),
            "TGC_lenient": round(100 * sum(lenient.values()) / max(1, len(lenient)), 2), "difficulty": strata,
            "mean_interactions": round(sum(r.get("n_steps", 0) for r in rr) / max(1, n), 2),
            "mean_injected_chars": a1b.injected_chars(exp, tids),
            "mean_prompt_tokens": round(P / max(1, n)), "mean_cached_tokens": round(C / max(1, n)),
            "mean_output_tokens": round(sum(r.get("completion_tokens", 0) for r in rr) / max(1, n)),
            "cache_hit_rate_agent": round(C / max(1, P), 4), "usd_agent_read": round(sum(r.get("cost_usd", 0) for r in rr), 4),
            "statuses": dict(Counter(r.get("status") for r in rr)), "diagnostics": d, "answer_mismatch": len(am),
            "answer_mismatch_tasks": am, "memory_log": dict(mem), "success": succ}


def paired(a, b):
    ts = sorted(set(a["success"]) & set(b["success"]))
    w = [t for t in ts if a["success"][t] and not b["success"][t]]
    l = [t for t in ts if b["success"][t] and not a["success"][t]]
    return {"n": len(ts), "wins": len(w), "losses": len(l), "net": len(w) - len(l),
            "p": round(an.mcnemar_exact(len(w), len(l)), 6), "win_tasks": w, "loss_tasks": l}


def holm(tests: dict) -> dict:
    ks = sorted(tests, key=lambda k: tests[k]["p"])
    m, out, run_max = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        adj = min(1.0, (m - i) * tests[k]["p"])
        run_max = max(run_max, adj)
        out[k] = {"p": tests[k]["p"], "p_holm": round(run_max, 6), "reject_0.05": run_max < 0.05}
    return out


def ledger():
    L = [json.loads(l) for l in llm.LEDGER.read_text().splitlines() if l.strip()]
    by = defaultdict(lambda: Counter())
    for r in L:
        k = r.get("exp") or r.get("phase", "?")
        ph = r.get("phase", "?")
        kind = "read_agent" if ph == "agent" else ("write" if ph.startswith(("distill", "embed_bm25_online", "embed_wikitrace_online")) else ph)
        by[k][f"usd_{kind}"] += r.get("cost_usd", 0)
        by[k]["calls"] += 1
        by[k]["errors"] += bool(r.get("error"))
        if r.get("model") == llm.LLM_MODEL:
            by[k]["prompt_tokens"] += r.get("prompt_tokens", 0)
            by[k]["cached_tokens"] += r.get("cached_tokens", 0)
    per = {}
    for k, c in sorted(by.items()):
        d = {kk: (round(v, 4) if kk.startswith("usd") else v) for kk, v in c.items()}
        d["usd_total"] = round(sum(v for kk, v in c.items() if kk.startswith("usd")), 4)
        d["cache_hit_rate_llm"] = round(c["cached_tokens"] / max(1, c["prompt_tokens"]), 4)
        per[k] = d
    llm_all = [r for r in L if r.get("model") == llm.LLM_MODEL]
    return {"file": str(llm.LEDGER.relative_to(s2env.ROOT)), "total_usd": round(sum(r.get("cost_usd", 0) for r in L), 4),
            "hard_cap_usd": s2env.HARD_CAP, "stop_at_usd": s2env.STOP_AT, "n_records": len(L),
            "n_error_records": sum(1 for r in L if r.get("error")), "models": sorted({r["model"] for r in L}),
            "llm_cache_hit_rate": round(sum(r["cached_tokens"] for r in llm_all) / max(1, sum(r["prompt_tokens"] for r in llm_all)), 4),
            "usd_write_total": round(sum(r.get("cost_usd", 0) for r in L if str(r.get("phase", "")).startswith(("distill", "embed_bm25_online", "embed_wikitrace_online"))), 4),
            "usd_agent_total": round(sum(r.get("cost_usd", 0) for r in L if r.get("phase") == "agent"), 4),
            "by_exp_or_phase": per}


def online_curve(b, exp, split):
    out = []
    for r, ts in enumerate(arms2.schedule(split)):
        s = [b["success"][t] for t in ts if t in b["success"]]
        out.append({"round": r, "n": len(s), "TGC": round(100 * sum(s) / max(1, len(s)), 1)})
    acc = RES / f"{exp}.accumulate.jsonl"
    if acc.exists():
        A = {}
        for l in acc.read_text().splitlines():
            if l.strip():
                x = json.loads(l)
                A[x["round"]] = x
        for row in out:
            row["memory"] = {k: v for k, v in A.get(row["round"], {}).items() if k not in ("round", "ts")}
    return out


def main():
    out = {"ledger": ledger(), "splits": {}, "paired": {}, "holm": {}}
    blocks = {}
    for s, split in SPL.items():
        for a, pat in ARMS.items():
            b = block(pat.format(s=s), split)
            if b:
                blocks[(s, a)] = b
    for s in SPL:
        out["splits"][s] = {a: {k: v for k, v in b.items() if k != "success"} for (ss, a), b in blocks.items() if ss == s}
        for a in ("bm25_online", "wikitrace_online", "pledgemem_online"):
            if (s, a) in blocks:
                out["splits"][s][a]["online_curve"] = online_curve(blocks[(s, a)], ARMS[a].format(s=s), SPL[s])
        if (s, "nomem") in blocks:
            out["splits"][s]["nomem"]["online_curve_reference"] = online_curve(blocks[(s, "nomem")], "", SPL[s])
    # combined 585
    comb = {}
    for a in ARMS:
        if ("tc", a) in blocks and ("tn", a) in blocks:
            sc = {**{f"tc:{t}": v for t, v in blocks[("tc", a)]["success"].items()}, **{f"tn:{t}": v for t, v in blocks[("tn", a)]["success"].items()}}
            comb[a] = {"n": len(sc), "TGC": round(100 * sum(sc.values()) / len(sc), 1), "success": sc}
    out["combined_585"] = {a: {k: v for k, v in c.items() if k != "success"} for a, c in comb.items()}
    P = {}
    for s in SPL:
        for x, y in [("bm25_online", "nomem"), ("wikitrace_online", "nomem"), ("pledgemem_online", "nomem"),
                     ("pledgemem_trainonly", "nomem"), ("pledgemem_online", "bm25_online"), ("pledgemem_online", "wikitrace_online"),
                     ("pledgemem_online", "pledgemem_trainonly"), ("nomem_rep2", "nomem"), ("bm25_online", "nomem_rep2"),
                     ("wikitrace_online", "nomem_rep2"), ("pledgemem_online", "nomem_rep2"), ("pledgemem_trainonly", "nomem_rep2")]:
            if (s, x) in blocks and (s, y) in blocks:
                P[f"{s}:{x}_vs_{y}"] = paired(blocks[(s, x)], blocks[(s, y)])
    for x, y in [("bm25_online", "nomem"), ("wikitrace_online", "nomem"), ("pledgemem_online", "nomem"),
                 ("pledgemem_online", "bm25_online"), ("pledgemem_online", "wikitrace_online"), ("nomem_rep2", "nomem"),
                 ("pledgemem_online", "pledgemem_trainonly")]:
        if x in comb and y in comb:
            P[f"all585:{x}_vs_{y}"] = paired(comb[x], comb[y])
    out["paired"] = P
    pr = json.loads((s2env.S1 / "reports" / "stage2_prereg.json").read_text())
    prim = pr["endpoints"]["primary"]["id"]
    out["primary"] = {"id": prim, **P.get(prim.replace("pledgemem_online_vs_nomem", "pledgemem_online_vs_nomem"), {})}
    fam = {k: P[k] for k in pr["endpoints"]["secondary_family_holm"]["tests"] if k in P}
    out["holm"] = {"secondary_family": holm(fam),
                   "not_run": [k for k in pr["endpoints"]["secondary_family_holm"]["tests"] if k not in P],
                   "all_vs_nomem_incl_primary": holm({k: v for k, v in P.items() if k.endswith("_vs_nomem") and not k.startswith("all585")
                                                      and "rep2" not in k})}
    # noise floor
    nf = {}
    for s in SPL:
        if (s, "nomem_rep2") in blocks and (s, "nomem") in blocks:
            pr2 = P[f"{s}:nomem_rep2_vs_nomem"]
            r1, r2 = blocks[(s, "nomem")]["success"], blocks[(s, "nomem_rep2")]["success"]
            nf[s] = {"flips": pr2["wins"] + pr2["losses"], "rep2_vs_rep1": {k: v for k, v in pr2.items()},
                     "stable_fail_both": sum(1 for t in r1 if not r1[t] and not r2.get(t, True))}
    out["noise_floor"] = nf
    out["wikitrace_subset_note"] = ("WikiTrace 111 / 99 subsets: test_normal difficulty>=2 has exactly 111 tasks (48+63) but no union of "
                                    "difficulty levels in test_challenge (72/150/195) gives 99, so the subset definition cannot be "
                                    "reproduced deterministically from official eval JSONs; we report difficulty strata instead "
                                    "(TN d>=2 shown as a labelled, unconfirmed match).")
    for s in SPL:
        for a in ARMS:
            if (s, a) in blocks:
                sc = blocks[(s, a)]["success"]
                if s == "tn":
                    ts = [t for t in sc if diff_of(t) >= 2]
                    out["splits"][s][a]["TN_d>=2_111_TGC"] = round(100 * sum(sc[t] for t in ts) / max(1, len(ts)), 1)
    # attribution of paired wins / losses vs No-Mem rep1: failure kind of the arm that failed (official eval)
    def kind(ev_ind, t):
        fs = ev_ind[t]["failures"]
        return "answer_mismatch" if any(f["requirement"] == "assert answers match." for f in fs) else "execution_or_state"
    att = {}
    for s in SPL:
        if (s, "nomem") not in blocks:
            continue
        ind_n = json.loads((RES / f"{blocks[(s, 'nomem')]['exp']}.eval.json").read_text())["individual"]
        for a in ("bm25_online", "wikitrace_online", "pledgemem_online", "pledgemem_trainonly", "nomem_rep2"):
            if (s, a) not in blocks:
                continue
            ind_a = json.loads((RES / f"{blocks[(s, a)]['exp']}.eval.json").read_text())["individual"]
            pr_ = P[f"{s}:{a}_vs_nomem"]
            w = Counter(kind(ind_n, t) for t in pr_["win_tasks"])
            l = Counter(kind(ind_a, t) for t in pr_["loss_tasks"])
            att[f"{s}:{a}_vs_nomem"] = {"wins_by_nomem_failure": dict(w), "losses_by_arm_failure": dict(l),
                                         "execution_only": {"wins": w["execution_or_state"], "losses": l["execution_or_state"],
                                                            "p": round(an.mcnemar_exact(w["execution_or_state"], l["execution_or_state"]), 6)}}
    out["attribution"] = att
    # post hoc (analysis only, never fed to any agent): per-round paired W/L of PledgeMem online vs No-Mem rep1, and
    # cc v2.1 prescription accuracy against ground_truth/answer.json
    ph = {}
    for s, split in SPL.items():
        if (s, "pledgemem_online") not in blocks or (s, "nomem") not in blocks:
            continue
        p_, n_ = blocks[(s, "pledgemem_online")]["success"], blocks[(s, "nomem")]["success"]
        rows = []
        for r, ts in enumerate(arms2.schedule(split)):
            rows.append({"round": r, "n": len(ts), "wins": sum(p_[t] and not n_[t] for t in ts), "losses": sum(n_[t] and not p_[t] for t in ts)})
        cc = Counter()
        wrong = []
        exp = ARMS["pledgemem_online"].format(s=s)
        for t in s2env.task_ids(split):
            gold = "query" if json.loads((ix.DATA / "tasks" / t / "ground_truth" / "answer.json").read_text()) is not None else "action"
            d = (json.loads((ix.task_dir(f"{exp}/{t}") / "m0" / "trajectory.json").read_text()).get("memory_log") or {}).get("cc_decision")
            cc["abstain" if d == "abstain" else ("correct" if d == gold else "wrong")] += 1
            if d not in ("abstain", None) and d != gold:
                wrong.append({"task_id": t, "prescribed": d, "gold": gold, "pm_success": p_[t]})
        ph[s] = {"pledgemem_online_vs_nomem_by_round": rows, "cc_v21_prescriptions": dict(cc), "cc_v21_wrong": wrong}
    out["post_hoc"] = ph
    OUT.write_text(json.dumps(out, indent=1, default=str))
    show = {"ledger": {k: v for k, v in out["ledger"].items() if k != "by_exp_or_phase"},
            "table": {s: {a: {k: b.get(k) for k in ("n_eval", "TGC", "SGC", "TGC_lenient", "mean_interactions", "mean_injected_chars",
                                                    "usd_agent_read", "cache_hit_rate_agent", "answer_mismatch")} for a, b in v.items()}
                      for s, v in out["splits"].items()},
            "combined": out["combined_585"], "primary": out["primary"],
            "paired": {k: {kk: v[kk] for kk in ("n", "wins", "losses", "net", "p")} for k, v in P.items()}, "holm": out["holm"]}
    print(json.dumps(show, indent=1, default=str))


if __name__ == "__main__":
    main()
