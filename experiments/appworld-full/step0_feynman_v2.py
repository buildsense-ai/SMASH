"""Step 0 ($0, no paid call): (a) offline replay of the TC-60 v1/v2 Branch logs through the pointer-only faithful gate
(gate_faithful: Steps 1-4 source/hash/closure re-proof + Step 5 ordering/tagging only) and (b) Feynman coverage audit inputs.

  python -I step0_feynman_v2.py replay      -> runs/appworld-full/feynman_v2/step0_replay.json
  python -I step0_feynman_v2.py audit-dump  -> runs/appworld-full/feynman_v2/step0_audit_dump.md   (read by the auditor)

Replay notes (documented approximations, $0):
  * proposals = the `final` submit_evidence items in each logged branch run (late runs included and reported separately);
    each item becomes pointers: its node_ids + its source_anchors (episode, call_idx, sha). The LLM claim is dropped.
  * `seen` (Step 2) is reconstructed by replaying the logged tool calls: trace_execution / read_m0 are deterministic and
    replayed exactly; search_clean_graph is replayed BM25-only (its dense half needs a paid embedding) - so `not_read` here
    is an upper bound. Node pointers are additionally checked against the nodes those searches listed.
  * graph per task = the D_clean graph that run used (round 0: train, round r: <exp>_r<r>).
  * targets = endpoints the main agent had called / doc-inspected up to the trigger step; active apps likewise.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
from clean_graph import GraphIndex, load_graph, load_vecs  # noqa: E402
from gate_faithful import FaithfulGate  # noqa: E402

OUT = fenv.RUNF / "feynman_v2"
EXPS = {"v1": "full_pledgemem_tc60", "v2": "full_v2_pledgemem_tc60"}
_G = {}


def graph_for(exp: str, r: int):
    name = "train" if r == 0 else f"{exp}_r{r}"
    if name not in _G:
        g = load_graph(name)
        E = ixf.load_jsonl(fenv.INDEXF / "E_train_full.jsonl") + (ixf.load_jsonl(fenv.INDEXF / f"E_{exp}_r{r}.jsonl") if r else [])
        eba = defaultdict(list)
        for e in E:
            for k in ixf.ANCHOR_KEYS:
                if k in e:
                    eba[(e[k]["episode"], e[k]["call_idx"])].append(e)
        _G[name] = (g, GraphIndex(g, load_vecs(name)), FaithfulGate(g), eba)
    return _G[name]


def replay_seen(gi, eba, tools: list[dict]):
    from branch_agent import BranchTools
    bt = BranchTools(gi, eba, {})
    seen_nodes = set()
    for t in tools:
        if "tool" not in t:
            continue
        a = t.get("args") or {}
        try:
            if t["tool"] == "search_clean_graph":
                ids = gi.search(str(a.get("query", ""))[:300], None, app=a.get("app") or None, k=5)
                for nid in ids:
                    seen_nodes.add(nid)
                    for kind, d, other in gi.nbr.get(nid, [])[:6]:
                        if not a.get("rel_type") or kind == a.get("rel_type"):
                            seen_nodes.add(other)
                    for an in gi.by_id[nid]["source_anchors"]:
                        bt.seen.add((an["episode"], an["call_idx"]))
            elif t["tool"] in ("trace_execution", "read_m0"):
                bt.dispatch(t["tool"], a)
        except Exception:  # noqa: BLE001
            pass
    seen_calls = {}
    for ep, idx in bt.seen:
        c = ixf.m0_by_idx(ep).get(idx)
        if c is not None:
            seen_calls[(ep, idx)] = ix.call_sha(c)
    return seen_calls, seen_nodes


def targets_upto(episode: str, step: int):
    tg, apps = set(), set()
    for c in ix.m0_calls(episode):
        if c["step"] > step:
            break
        if c.get("app") == "api_docs":
            a = c.get("args") or {}
            if c.get("api") == "show_api_doc" and a.get("app_name") and a.get("api_name"):
                tg.add((a["app_name"], a["api_name"]))
            if a.get("app_name"):
                apps.add(a["app_name"])
        elif c.get("app"):
            tg.add((c["app"], c["api"]))
            apps.add(c["app"])
    return tg, apps


def replay():
    out = {}
    for ver, exp in EXPS.items():
        rounds = {}
        for l in (fenv.RESULTSF / f"{exp}.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("status") == "ok":
                    rounds[r["task_id"]] = r["round"]
        agg = Counter()
        wh, types, tags, old = Counter(), Counter(), Counter(), Counter()
        wh_strict = Counter()
        per_task = {}
        for tid, r in sorted(rounds.items()):
            p = fenv.OUTPUTSF / exp / "tasks" / tid / "m0" / "trajectory.json"
            if not p.exists():
                continue
            ml = json.loads(p.read_text()).get("memory_log") or {}
            g, gi, fg, eba = graph_for(exp, r)
            main_nodes = set(ml.get("dclean_ids") or [])
            delivered = set()          # task-level dedup across branch runs
            td = Counter()
            for v in (ml.get("branch_items_withheld") or {}).items():
                old[v[0]] += v[1]
            old["delivered"] += ml.get("branch_items_delivered", 0) or 0
            for run in ml.get("branch_runs") or []:
                tools = run.get("tools") or []
                finals = [x for t in tools if "final" in t for x in t["final"]]
                if not finals and not run.get("late"):
                    agg["runs_no_proposal"] += 1
                agg["runs"] += 1
                agg["late_runs"] += bool(run.get("late"))
                seen_calls, seen_nodes = replay_seen(gi, eba, tools)
                tg, apps = targets_upto(f"{exp}/{tid}", run.get("step", 0))
                if run.get("targets"):
                    tg |= {tuple(x.split(".", 1)) for x in run["targets"]}
                qt = bool(ml.get("query_task")) if "query_task" in ml else ml.get("cc_decision") == "query"
                for prop in finals:
                    agg["proposals"] += 1
                    agg["proposals_late"] += bool(run.get("late"))
                    ptrs = [{"node_id": str(n)} for n in (prop.get("node_ids") or [])]
                    ptrs += [a for a in (prop.get("source_anchors") or []) if isinstance(a, dict)]
                    agg["pointers"] += len(ptrs)
                    # lenient Step 2 (as the old gate: tool-returned anchors + anchors of cited nodes; node read-check off)
                    node_anchor = {(a["episode"], a["call_idx"]): a.get("sha") for n in (prop.get("node_ids") or [])
                                   if str(n) in fg.nodes for a in fg.nodes[str(n)]["source_anchors"]}
                    items, lg = fg.gate(ptrs, seen_calls={**node_anchor, **seen_calls}, seen_nodes=None, targets=tg,
                                        active_apps=apps, query_task=qt, exclude=delivered, budget=10 ** 9)
                    _, lg_s = fg.gate(ptrs, seen_calls=seen_calls, seen_nodes=seen_nodes, targets=tg, active_apps=apps,
                                      query_task=qt, exclude=set(), budget=10 ** 9)
                    wh.update(lg["withheld"])
                    wh_strict.update(lg_s["withheld"])
                    agg["pointers_passed_1_4"] += lg["passed_1_4"]
                    agg["pointers_passed_1_4_strict_read_check"] += lg_s["passed_1_4"]
                    agg["pointers_deduped_within_task"] += lg["deduped"]
                    dl = lg["delivered"]
                    agg["proposals_with_deliverable_pointer"] += bool(dl)
                    agg["proposals_with_deliverable_pointer_late"] += bool(dl) and bool(run.get("late"))
                    for d in dl:
                        k = d["key"] if isinstance(d["key"], str) else tuple(d["key"])
                        delivered.add(k)
                        agg["pointers_deliverable"] += 1
                        agg["pointers_deliverable_on_time"] += not run.get("late")
                        agg["pointers_deliverable_also_main_loop_node"] += isinstance(k, str) and k in main_nodes
                        types[d["type"]] += 1
                        for t in d["tags"]:
                            tags[t.split(":")[0]] += 1
                        td["deliverable"] += 1
                        td["chars"] += d["chars"]
            per_task[tid] = dict(td)
        out[ver] = {"experiment": exp, "counts": dict(agg), "withheld_new_gate": dict(wh),
                    "withheld_new_gate_strict_read_check": dict(wh_strict), "deliverable_types": dict(types),
                    "deliverable_tags": dict(tags), "old_gate_verdicts": dict(old),
                    "tasks_with_deliverable": sum(1 for v in per_task.values() if v.get("deliverable")),
                    "mean_deliverable_chars_per_task_with_delivery": round(
                        sum(v.get("chars", 0) for v in per_task.values()) / max(1, sum(1 for v in per_task.values() if v.get("deliverable"))))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step0_replay.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ (b) coverage audit inputs
R2 = fenv.ROOT / "runs" / "appworld-stage2" / "results"


def audit_tasks():
    tc = json.loads((fenv.INDEXF / "tc60_tasks.json").read_text())["tasks"]
    nm = json.loads((R2 / "s2_nomem_tc.eval.json").read_text())["individual"]
    dt = json.loads((R2 / "s2_pledgemem_online_tc.eval.json").read_text())["individual"]
    return [t for t in tc if not nm[t]["success"] or not dt[t]["success"]], nm, dt


def audit_dump():
    from clean_graph import node_doc
    import memory as m1
    tids, nm, dt = audit_tasks()
    g = load_graph("train")
    act = [n for n in g["nodes"] if n["status"] == "active"]
    bm = m1.BM25([node_doc(n) for n in act])
    lines = [f"# Step 0b audit dump ({len(tids)} TC-60 tasks where s2 No-Mem or s2 Det v2.1 failed); dclean_train active nodes {len(act)}"]
    for t in tids:
        spec = json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())
        lines += ["", f"## {t}  nomem={'P' if nm[t]['success'] else 'F'} det={'P' if dt[t]['success'] else 'F'}",
                  f"instruction: {spec['instruction']}"]
        for who, I, exp in (("nomem", nm, "s2_nomem_tc"), ("det", dt, "s2_pledgemem_online_tc")):
            if I[t]["success"]:
                continue
            fs = I[t]["failures"]
            lines.append(f"{who} failures: " + " | ".join(f["requirement"][:140] + " :: " + f["trace"].split("----------")[-1].strip()[:200].replace("\n", " ")
                                                         for f in fs[:3]))
            calls = [c for c in ix.m0_calls(f"{exp}/{t}") if c.get("app") not in (None, "api_docs")]
            apps = sorted({c["app"] for c in calls})
            errs = [f"{c['app']}.{c['api']}->{c['status']} {str((c['response_body'] or {}).get('message') if isinstance(c['response_body'], dict) else c['response_body'])[:80]}"
                    for c in calls if ix.is_4xx(c)][:5]
            writes = [f"{c['app']}.{c['api']}({json.dumps(c.get('args'), default=str)[:90]})" for c in calls if c["method"] in ix.WRITE
                      and c["api"] not in ("login",)][:8]
            lines.append(f"  {who} apps {apps}; 4xx {errs}; writes {writes}; n_calls {len(calls)}")
        sc = bm.scores(spec["instruction"])
        top = sorted(range(len(act)), key=lambda i: -sc[i])[:6]
        lines.append("  dclean_train BM25 top-6 for instruction:")
        for i in top:
            n = act[i]
            lines.append(f"    [{n['id']}|{n['kind']}|{n['app']}.{'/'.join(n['apis'])}] {n['text'][:200]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step0_audit_dump.md").write_text("\n".join(lines))
    print(OUT / "step0_audit_dump.md", len(tids))


if __name__ == "__main__":
    {"replay": replay, "audit-dump": audit_dump}[sys.argv[1]]()
