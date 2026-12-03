"""Feynman v2 + pointer-only faithful Branch analysis -> experiments/appworld-full/reports/feynman_v2_tc120_summary.json ($0).

Reads: ledger_feynman_v2.jsonl, fv2 results/eval JSON, M0 trajectories, Feynman v2 graphs, Stage-2 baseline eval JSON (same
120 tasks), Step 0 audit. Official eval JSON / difficulty metadata are read here for ANALYSIS ONLY (never by an agent).

  python -I analyze_feynman_v2.py

Definitions (pre-registered in the task prompt; fixed here before looking at arm results):
  cited_by_main_agent  an item delivered at step s (begin = 0) is cited if the main agent's code at step s+1 calls one of
                       the item's endpoints (`apis.<app>.<api>`) or contains one of the item's values (len >= 4, not a masked
                       placeholder, not already in the task instruction). `cited_strict` = value match only; `cited_w3` =
                       either match within steps s+1..s+3. supervisor.complete_task / show_account_passwords endpoints and
                       <app>.login are excluded from the endpoint match (every task calls them).
  late %               late_items / (delivered_items + late_items): pointers gated after the task ended (never shown).
  gate check           non-inferior net (wins - losses) >= -2 vs fv2_llmclean_tc120, late < 5%, citation >= 30%.
  unseen-app subset    scenarios whose Stage-2 No-Mem M0 run used an app with no seed147 memory (amazon, gmail, splitwise,
                       todoist; gmail has 1 seed node). failure-recovery subset: tasks whose Stage-2 No-Mem M0 run had >= 1
                       4xx response (same task set for every arm -> paired).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fv2env  # noqa: E402

fv2env.setup()
import analyze_full as af  # noqa: E402  (helpers only; its main() is never called)
import fenv  # noqa: E402
import index as ix  # noqa: E402
import llm  # noqa: E402

OUT = HERE / "reports" / "feynman_v2_tc120_summary.json"
RES = fv2env.RESULTS
L, A, B = "fv2_llmclean_tc120", "fv2_branch_faithful_tc120", "fv2_branch_hybrid_tc120"
NEW = {L: "Feynman v2 + Det v2.1 (llmclean, no Branch)", A: "A-faithful Branch (Diary+cc main loop)",
       B: "B-hybrid Branch (Det v2.1 main loop)"}
PRIOR_TC60 = {"full_llmclean_only_tc60 (TC-60 v1 LLM-clean)": af.RF / "full_llmclean_only_tc60.eval.json",
              "full_pledgemem_tc60 (TC-60 Full v1)": af.RF / "full_pledgemem_tc60.eval.json",
              "full_v2_pledgemem_tc60 (TC-60 Full v2)": af.RF / "full_v2_pledgemem_tc60.eval.json"}
UNSEEN = {"amazon", "gmail", "splitwise", "todoist"}
EP_SKIP = {("supervisor", "complete_task"), ("supervisor", "show_account_passwords")}


def traj(exp: str, t: str) -> dict | None:
    p = fv2env.OUTPUTS / exp / "tasks" / t / "m0" / "trajectory.json"
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ ledger
def ledger() -> dict:
    rows = [json.loads(l) for l in llm.LEDGER.read_text().splitlines() if l.strip()]

    def group(r):
        ph, exp, arm = r.get("phase", "?"), r.get("exp", "?") or "?", r.get("arm", "")
        if ph == "agent":
            return "main_agent"
        if ph.startswith("branch"):
            return "branch"
        if arm == "fv2_clean_online":
            return "feynman_v2_online_clean"
        if arm == "fv2_seed":
            return "feynman_v2_seed_build (incl. pilot4 + repair)"
        if ph.startswith("reconcile"):
            return "reconcile_upper_bound"
        return "other (query embeddings, probes)"
    G = defaultdict(Counter)
    by_exp = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        g = group(r)
        key = r.get("exp", "?")
        for k in ("cost_usd", "prompt_tokens", "cached_tokens", "completion_tokens"):
            G[g][k] += r.get(k, 0) or 0
            by_exp[key][g][k] += r.get(k, 0) or 0
        G[g]["calls"] += 1
        by_exp[key][g]["calls"] += 1

    def fmt(c):
        return {"usd": round(c["cost_usd"], 4), "calls": c["calls"], "prompt_tokens": c["prompt_tokens"],
                "cache_hit": round(c["cached_tokens"] / c["prompt_tokens"], 4) if c["prompt_tokens"] else None,
                "completion_tokens": c["completion_tokens"]}
    return {"total_usd": round(sum(r.get("cost_usd", 0) for r in rows), 4), "hard_cap_usd": fenv.HARD_CAP, "stop_at_usd": fenv.STOP_AT,
            "records": len(rows), "models": dict(Counter(r["model"] for r in rows)),
            "by_group": {g: fmt(c) for g, c in sorted(G.items())},
            "by_exp": {e: {g: fmt(c) for g, c in gs.items()} for e, gs in sorted(by_exp.items())}}


# ------------------------------------------------------------------ graphs
def graphs() -> dict:
    import feynman_v2 as fv
    out = {}
    for p in sorted(fv2env.INDEX.glob("fv2graph_*.json")):
        name = p.stem[len("fv2graph_"):]
        if name.endswith("prerepair") or name.startswith("pilot") or name.startswith("unit"):
            continue
        g = json.loads(p.read_text())
        out[name] = {**fv.graph_stats(g), "builds": [{k: b.get(k) for k in ("base", "exp", "n_episodes", "round", "author_cost_usd",
                                                                           "verify_cost_usd", "parse_fail", "llm_reject", "det_reject")}
                                                    for b in g.get("builds", [])]}
    old = fenv.INDEXF / "dclean_train.json"
    if old.exists():
        g = json.loads(old.read_text())
        act = [n for n in g["nodes"] if n["status"] == "active"]
        out["OLD dclean_train (reference)"] = {"nodes_total": len(g["nodes"]), "nodes_active": len(act),
                                               "pitfall_nodes": sum(n["kind"] == "pitfall" for n in act),
                                               "relations_by_kind": dict(Counter(r["kind"] for r in g["relations"]))}
    return out


# ------------------------------------------------------------------ subsets
def subsets(ids: list[str]) -> dict:
    sel = json.loads((fv2env.INDEX / "tc120_tasks.json").read_text())
    apps = sel["apps_s2_nomem"]
    # every TC-120 scenario touches amazon/gmail/splitwise -> "any unseen app" == all tasks; split instead by whether the
    # scenario ALSO uses an app with seed147 memory (phone/venmo/spotify/file_system/simple_note)
    unseen = [t for t in ids if not (set(apps[t.rsplit("_", 1)[0]]) - UNSEEN - {"supervisor"})]
    rec = []
    for t in ids:
        try:
            if any(ix.is_4xx(c) for c in ix.m0_calls(f"s2_nomem_tc/{t}") if c.get("app") not in (None, "api_docs")):
                rec.append(t)
        except Exception:  # noqa: BLE001
            pass
    diff = {t: sel["difficulty"][t.rsplit("_", 1)[0]] for t in ids}
    out = {"unseen_apps_only": unseen, "with_seed_covered_app": [t for t in ids if t not in unseen], "failure_recovery": rec,
           "tc60_overlap": [t for t in ids if t.rsplit("_", 1)[0] in set(sel["tc60_scenarios"])],
           "new60": [t for t in ids if t.rsplit("_", 1)[0] not in set(sel["tc60_scenarios"])]}
    for d in (1, 2, 3):
        out[f"difficulty_{d}"] = [t for t in ids if diff[t] == d]
    return out


# ------------------------------------------------------------------ citation / observability
def _ep_match(code: str, eps) -> bool:
    for e in eps or []:
        app, _, api = str(e).partition(".")
        if (app, api) in EP_SKIP or api == "login":
            continue
        if re.search(rf"apis\.{re.escape(app)}\.{re.escape(api)}\b", code):
            return True
    return False


def _val_match(code: str, vals, instr: str) -> bool:
    for v in vals or []:
        v = str(v)
        if len(v) >= 4 and "{{" not in v and v not in instr and v in code:
            return True
    return False


def cite(items: list[dict], steps: list[dict], instr: str) -> list[dict]:
    codes = [s.get("code") or "" for s in steps]
    out = []
    for it in items:
        s = it.get("delivered_step")
        if s is None:
            continue
        nxt = codes[s] if s < len(codes) else ""
        w3 = "\n".join(codes[s:s + 3])
        ep, val = _ep_match(nxt, it.get("endpoints")), _val_match(nxt, it.get("values"), instr)
        out.append({**{k: it.get(k) for k in ("key", "type", "origin", "delivered_step", "tags")}, "cited": ep or val,
                    "cited_strict": val, "cited_w3": _ep_match(w3, it.get("endpoints")) or _val_match(w3, it.get("values"), instr)})
    return out


def observability(exp: str, ids: list[str], I: dict | None) -> dict:
    agg, orig, typ, wh = Counter(), Counter(), Counter(), Counter()
    cited_by_origin = defaultdict(Counter)
    per_task = {}
    lat = []
    for t in ids:
        tr = traj(exp, t)
        if not tr:
            continue
        ml = tr.get("memory_log") or {}
        b = ml.get("branch")
        instr = (tr.get("messages") or [{}])[-1].get("content", "") if False else ""
        sp = ix.DATA / "tasks" / t / "specs.json"
        instr = json.loads(sp.read_text())["instruction"] if sp.exists() else ""
        agg["tasks"] += 1
        u = [s["usage"] for s in tr["steps"]]
        agg["agent_prompt_tokens"] += sum(x.get("prompt_tokens", 0) for x in u)
        agg["agent_cached_tokens"] += sum(llm.cached_of(x) for x in u)
        agg["steps"] += len(tr["steps"])
        agg["det_notes"] += ml.get("notes", 0) or 0
        agg["det_note_chars"] += ml.get("note_chars", 0) or 0
        agg["fv2_chars"] += ml.get("fv2_chars", 0) or 0
        items = []
        if b:
            for k in ("step0_candidates", "step0_gated", "llm_runs", "llm_calls", "submitted_pointers", "gated_items", "deduped",
                      "delivered_items", "late_runs", "late_items", "parse_fail", "block_chars", "streamed_cues_used",
                      "candidates_shown", "r2_coerced_submit"):
                agg[k] += b.get(k, 0) or 0
            agg["branch_cost_usd"] += b.get("cost_usd", 0.0) or 0.0
            agg["tasks_with_branch_delivery"] += bool(b.get("delivered_items"))
            agg["branch_run_errors"] += sum(1 for r in b.get("runs") or [] if r.get("error"))
            wh.update(b.get("withheld") or {})
            lat += [x for x in b.get("latency_s") or [] if x is not None]
            items = b.get("items") or []
        else:
            items = ml.get("fv2_items") or []
            agg["delivered_items"] += len(items)
        agg["branch_errors_main_loop"] += len(ml.get("branch_errors") or [])
        cs = cite(items, tr["steps"], instr)
        for c in cs:
            orig[c["origin"]] += 1
            typ[(c.get("type") or "?").split(":")[0] + ":" + (c.get("type") or "?").split(":")[-1]] += 1
            for kk in ("cited", "cited_strict", "cited_w3"):
                cited_by_origin[c["origin"]][kk] += bool(c[kk])
            cited_by_origin[c["origin"]]["n"] += 1
        n = len(cs)
        agg["items_scored"] += n
        agg["cited"] += sum(c["cited"] for c in cs)
        agg["cited_strict"] += sum(c["cited_strict"] for c in cs)
        agg["cited_w3"] += sum(c["cited_w3"] for c in cs)
        per_task[t] = {"success": bool(I[t]["success"]) if I and t in I else None, "items": cs}
    d = agg["delivered_items"] + agg["late_items"]
    out = {**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in agg.items()},
           "agent_cache_hit": round(agg["agent_cached_tokens"] / agg["agent_prompt_tokens"], 4) if agg["agent_prompt_tokens"] else None,
           "late_pct": round(100 * agg["late_items"] / d, 2) if d else None,
           "late_run_pct": round(100 * agg["late_runs"] / agg["llm_runs"], 2) if agg["llm_runs"] else None,
           "cited_pct": round(100 * agg["cited"] / agg["items_scored"], 1) if agg["items_scored"] else None,
           "cited_strict_pct": round(100 * agg["cited_strict"] / agg["items_scored"], 1) if agg["items_scored"] else None,
           "cited_w3_pct": round(100 * agg["cited_w3"] / agg["items_scored"], 1) if agg["items_scored"] else None,
           "items_by_origin": dict(orig), "items_by_type": dict(typ), "withheld": dict(wh),
           "cited_by_origin": {o: {**dict(c), "pct": round(100 * c["cited"] / c["n"], 1) if c["n"] else None}
                               for o, c in cited_by_origin.items()},
           "branch_latency_s_median": sorted(lat)[len(lat) // 2] if lat else None}
    if I:
        cited_tasks = [t for t, v in per_task.items() if any(c["cited"] for c in v["items"])]
        out["success_rate_tasks_with_cited_item"] = round(100 * sum(per_task[t]["success"] for t in cited_tasks) / len(cited_tasks), 1) \
            if cited_tasks else None
        out["success_rate_tasks_without_cited_item"] = round(100 * sum(per_task[t]["success"] for t in per_task if t not in cited_tasks)
                                                             / max(1, len(per_task) - len(cited_tasks)), 1)
    return out, per_task


# ------------------------------------------------------------------ case studies
def cases(I: dict, per_task: dict, exp: str, ref: dict, k: int = 3) -> dict:
    def show(t):
        tr = traj(exp, t)
        b = (tr.get("memory_log") or {}).get("branch") or {}
        txt = {}
        for it in b.get("items") or []:
            txt[str(it.get("key"))] = it.get("text", "")[:700] if it.get("text") else None
        cs = [c for c in per_task[t]["items"] if c["cited"]] or per_task[t]["items"][:2]
        return {"task": t, "instruction": json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())["instruction"][:300],
                "arm_success": per_task[t]["success"], "ref_success": bool(ref[t]["success"]) if t in ref else None,
                "arm_failure_kind": af.kind(I[t]["failures"]) if t in I and not I[t]["success"] else None,
                "items": [{**c, "next_code": ((tr["steps"][c["delivered_step"]]["code"] or "")[:400]
                                             if c["delivered_step"] < len(tr["steps"]) else None),
                           "text": txt.get(str(c["key"]))} for c in cs[:3]]}
    wins = [t for t, v in per_task.items() if v["success"] and t in ref and not ref[t]["success"] and any(c["cited"] for c in v["items"])]
    losses = [t for t, v in per_task.items() if v["success"] is False and t in ref and ref[t]["success"] and v["items"]]
    return {"wins_cited": [show(t) for t in wins[:k]], "losses_with_delivery": [show(t) for t in losses[:k]],
            "n_wins_cited": len(wins), "n_losses_with_delivery": len(losses)}


# ------------------------------------------------------------------ main
def main():
    import run_feynman_v2 as R
    all_ids = R.tc120_ids()
    # tasks cut by the $4.72 hard stop (budget_stop mid-task / budget_skip) are excluded, never scored as failures:
    # every comparison uses the tasks that finished status=ok in ALL three new arms
    status = {}
    for e in NEW:
        p = RES / f"{e}.jsonl"
        last = {}
        if p.exists():
            for l in p.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    last[r["task_id"]] = r.get("status")
        status[e] = last
    ids = [t for t in all_ids if all(status[e].get(t) == "ok" for e in NEW)]
    excluded = {e: sorted(t for t in all_ids if status[e].get(t) != "ok") for e in NEW}
    tc60 = set(json.loads((fenv.INDEXF / "tc60_tasks.json").read_text())["tasks"])
    I = {**{k: af.ind(p) for k, p in af.TC_BASE.items()}, **{e: af.ind(RES / f"{e}.eval.json") for e in NEW}}
    P = {k: af.ind(p) for k, p in PRIOR_TC60.items()}
    have = {k: v for k, v in I.items() if v}
    S = subsets(ids)
    out = {"ledger": ledger(), "code_sha256_16": {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()[:16]
                                                   for p in sorted(HERE.glob("*.py")) if "fv2" in p.name or "feynman" in p.name
                                                   or "faithful" in p.name},
           "arms": NEW, "missing": [k for k, v in I.items() if not v],
           "n_tasks_scored": len(ids), "n_tasks_tc120": len(all_ids),
           "excluded_not_ok_by_arm": {e: {"n": len(v), "tasks": v} for e, v in excluded.items()},
           "rounds_scored": dict(Counter(min(2, all_ids.index(t) * 3 // len(all_ids)) for t in ids)),
           "step0": {k: json.loads((fv2env.FV2 / f"{k}.json").read_text()) for k in ("step0_replay", "step0_audit")
                     if (fv2env.FV2 / f"{k}.json").exists()},
           "graphs": graphs(), "subset_sizes": {k: len(v) for k, v in S.items()},
           "metrics": {k: af.metrics(v, ids) for k, v in have.items()},
           "metrics_by_subset": {s: {k: af.metrics(v, ts) for k, v in have.items()} for s, ts in S.items()},
           "metrics_tc60_overlap_incl_prior": {k: af.metrics(v, sorted(tc60 & set(ids))) for k, v in {**have, **{k: v for k, v in P.items() if v}}.items()},
           "paired": {}, "paired_by_subset": {}, "observability": {}, "gate_check": {}, "case_studies": {}}
    for e in NEW:
        if not I.get(e):
            continue
        for bk, bv in have.items():
            if bk != e:
                out["paired"][f"{e} vs {bk}"] = af.paired(I[e], bv, ids)
        for s in ("unseen_apps_only", "with_seed_covered_app", "failure_recovery", "tc60_overlap", "new60"):
            out["paired_by_subset"].setdefault(s, {})
            for bk in (L, "nomem (s2)", "pledgemem_det_v21_online (s2)"):
                if bk != e and I.get(bk):
                    out["paired_by_subset"][s][f"{e} vs {bk}"] = {k: v for k, v in af.paired(I[e], I[bk], S[s]).items()
                                                                  if k not in ("win_tasks", "loss_tasks")}
        if I.get("nomem (s2)") and I.get("nomem_rep2 (s2)"):
            out["paired"]["nomem_rep2 (s2) vs nomem (s2) [noise floor, same 120]"] = af.paired(I["nomem_rep2 (s2)"], I["nomem (s2)"], ids)
    ov = sorted(tc60 & set(ids))
    out["paired_tc60_overlap_vs_prior"] = {f"{e} vs {pk}": {k: v for k, v in af.paired(I[e], pv, ov).items()}
                                           for e in NEW if I.get(e) for pk, pv in P.items() if pv}
    rs = {}
    for e in NEW:
        p = RES / f"{e}.jsonl"
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            last = {r["task_id"]: r for r in rows}
            rs[e] = {"rows": len(rows), "final_status": dict(Counter(r.get("status") for r in last.values())),
                     "tasks_with_trajectory": sum(1 for t in ids if traj(e, t))}
        obs, per = observability(e, ids, I.get(e))
        out["observability"][e] = obs
        if e in (A, B) and I.get(e) and I.get(L):
            out["case_studies"][e] = cases(I[e], per, e, I[L])
    out["run_status"] = rs
    for e in (A, B):
        if I.get(e) and I.get(L):
            pr = af.paired(I[e], I[L], ids)
            ob = out["observability"][e]
            net = pr["wins"] - pr["losses"]
            out["gate_check"][e] = {"net_vs_llmclean": net, "wins": pr["wins"], "losses": pr["losses"], "p": pr["p_mcnemar"],
                                    "non_inferior(net>=-2)": net >= -2, "late_pct": ob["late_pct"],
                                    "late<5%": ob["late_pct"] is not None and ob["late_pct"] < 5,
                                    "cited_pct": ob["cited_pct"], "citation>=30%": ob["cited_pct"] is not None and ob["cited_pct"] >= 30}
            g = out["gate_check"][e]
            g["PASS"] = bool(g["non_inferior(net>=-2)"] and g["late<5%"] and g["citation>=30%"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False))
    print(json.dumps({"ledger_total": out["ledger"]["total_usd"], "by_group": {g: c["usd"] for g, c in out["ledger"]["by_group"].items()},
                      "metrics": out["metrics"], "gate_check": out["gate_check"], "missing": out["missing"],
                      "run_status": rs}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
