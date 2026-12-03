"""Feynman v2 + pointer-only faithful Branch driver (DeepSeek-V4.1-Flash + text-embedding-3-small only;
ledger runs/appworld-full/ledger_feynman_v2.jsonl, $5.00 hard cap, new calls refused at $4.72).

  python -I run_feynman_v2.py seed-index                 # $0: D/E of train 90 + dev 57 (official labels) -> index/*_seed147
  python -I run_feynman_v2.py tc120                      # $0: deterministic 120-task stratified test_challenge subset
  python -I run_feynman_v2.py queries --split tc120      # query embeddings (one batch)
  python -I feynman_v2.py seed147                        # Feynman v2 graph on the 147 seed episodes
  python -I run_feynman_v2.py run --arm llmclean|faithful|hybrid [--rounds 3] [--workers 8] [--limit N --exp NAME]
                                  [--min-remaining USD]
  python -I run_feynman_v2.py eval --exp fv2_llmclean_tc120

Online stream (no labels): tc120 cut into 3 contiguous rounds of 40 (official order). Round r memory = seed147 + this arm's
episodes of rounds < r (E/D rebuilt at $0; Feynman v2 cleans the previous round's episodes into a copy of the graph).
tc120 = the 20 tc60 scenarios + 20 new scenarios (all 3 tasks each, test_challenge only). New scenarios: 6 d1 / 7 d2 / 7 d3
(-> 13/14/13 overall), order = sha256("pledgemem-fv2-tc120:" + scenario); first pass guarantees >= 3 new scenarios using each
of splitwise, todoist, gmail, amazon (apps as used by the Stage-2 No-Mem M0 run of that scenario's tasks; selection metadata
only, never shown to an agent), second pass fills the difficulty quotas in sha order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fv2env  # noqa: E402

fv2env.setup()
import fenv  # noqa: E402
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402

INDEX, RESULTS = fv2env.INDEX, fv2env.RESULTS
TC120_FILE = INDEX / "tc120_tasks.json"
NEW_PER_DIFF = {1: 6, 2: 7, 3: 7}
COVER_APPS = ("splitwise", "todoist", "gmail", "amazon")
EXP = {"llmclean": "fv2_llmclean_", "faithful": "fv2_branch_faithful_", "hybrid": "fv2_branch_hybrid_"}


# ------------------------------------------------------------------ E/D (fv2 index dir)
def build(exp_tids: list[tuple[str, str]], labels: dict | None, out: str) -> dict:
    D, E, dropped = [], [], 0
    for exp, t in exp_tids:
        ep = ixf.load_episode(exp, t)
        if ep is None:
            continue
        d = ix.build_D(ep, labels.get(f"{exp}/{t}") if labels is not None else None)
        D.append(d)
        for e in ixf.build_E_full(ep):
            e["source_status"] = d["status"]
            if not ixf.pin(e):
                dropped += 1
                continue
            E.append(e)
    for i, e in enumerate(E):
        e["id"] = f"{out}:E{i}"
    ixf.write_jsonl(INDEX / f"D_{out}.jsonl", D)
    ixf.write_jsonl(INDEX / f"E_{out}.jsonl", E)
    st = {"episodes": len(D), "edges": dict(Counter(e["type"] for e in E)), "status": dict(Counter(d["status"] for d in D)),
          "edges_dropped_unresolvable_anchor": dropped}
    (INDEX / f"stats_{out}.json").write_text(json.dumps(st, indent=1))
    return st


def cmd_seed_index(a):
    labels = {}
    for exp in ("s1_nomem_train", "s1_nomem_dev"):
        for t, v in json.loads((ix.RUN / "results" / f"{exp}.eval.json").read_text())["individual"].items():
            labels[f"{exp}/{t}"] = v
    pairs = [("s1_nomem_train", t) for t in fenv.task_ids("train")] + [("s1_nomem_dev", t) for t in fenv.task_ids("dev")]
    print(json.dumps(build(pairs, labels, "seed147"), indent=1))


# ------------------------------------------------------------------ tc120
def tc120_ids() -> list[str]:
    if TC120_FILE.exists():
        return json.loads(TC120_FILE.read_text())["tasks"]
    ids = fenv.task_ids("test_challenge")
    tc60 = json.loads((fenv.INDEXF / "tc60_tasks.json").read_text())
    scen = defaultdict(list)
    for t in ids:
        scen[t.rsplit("_", 1)[0]].append(t)
    diff = {s: json.loads((ix.DATA / "tasks" / ts[0] / "ground_truth" / "metadata.json").read_text())["difficulty"]
            for s, ts in scen.items() if len(ts) == 3}
    apps = {s: sorted({a for t in scen[s] for a in ix.apps_called(ix.m0_calls(f"s2_nomem_tc/{t}"))} - {"supervisor"}) for s in diff}
    old = set(tc60["scenarios"])
    order = sorted((s for s in diff if s not in old), key=lambda s: hashlib.sha256(f"pledgemem-fv2-tc120:{s}".encode()).hexdigest())
    pick, cnt = [], Counter()

    def take(s):
        pick.append(s)
        cnt[diff[s]] += 1
    for app in COVER_APPS:
        for s in order:
            if sum(app in apps[x] for x in pick) >= 3:
                break
            if s not in pick and app in apps[s] and cnt[diff[s]] < NEW_PER_DIFF[diff[s]]:
                take(s)
    for s in order:
        if s not in pick and cnt[diff[s]] < NEW_PER_DIFF[diff[s]]:
            take(s)
    chosen = old | set(pick)
    tasks = [t for t in ids if t.rsplit("_", 1)[0] in chosen]
    assert len(tasks) == 120, len(tasks)
    TC120_FILE.write_text(json.dumps({
        "rule": __doc__.split("tc120 = ")[1].strip(), "tc60_scenarios": sorted(old), "new_scenarios": pick,
        "difficulty": {s: diff[s] for s in sorted(chosen)}, "apps_s2_nomem": {s: apps[s] for s in sorted(chosen)},
        "difficulty_counts": dict(Counter(diff[s] for s in chosen)),
        "new_app_coverage": {a: sum(a in apps[s] for s in pick) for a in COVER_APPS + ("spotify", "venmo", "phone", "file_system", "simple_note")},
        "tasks": tasks}, indent=1))
    return tasks


def split_ids(split: str) -> list[str]:
    return tc120_ids() if split == "tc120" else fenv.task_ids(split)


def schedule(split: str, n: int) -> list[list[str]]:
    ids = split_ids(split)
    return [ids[i * len(ids) // n:(i + 1) * len(ids) // n] for i in range(n)]


def cmd_queries(a):
    p = INDEX / f"emb_queries_{a.split}.json"
    if p.exists():
        print("exists", p)
        return
    ids = split_ids(a.split)
    texts = [json.loads((ix.DATA / "tasks" / t / "specs.json").read_text())["instruction"] for t in ids]
    vecs = llm.embed(texts, {"phase": f"embed_queries_{a.split}"})
    out = {}
    for t, v in zip(ids, vecs):
        n = sum(x * x for x in v) ** 0.5 or 1.0
        out[t] = [x / n for x in v]
    p.write_text(json.dumps(out))
    print(len(out), "query embeddings", f"spent=${llm.spent():.4f}")


# ------------------------------------------------------------------ run
_MEM = None


def _init_worker(mode, split, exp, r, graph):
    global _MEM
    sys.path.insert(0, str(HERE))
    import fv2env as f
    f.setup()
    import arms_fv2
    _MEM = arms_fv2.load_arm(mode, split, exp, r, graph)


def _work(task_id, exp, mode):
    import agent
    import llm as L
    if L.spent() >= L.STOP_AT:
        return {"task_id": task_id, "arm": mode, "status": "budget_skip"}
    _MEM.reset_task()
    return agent.run_task(task_id, exp, mode, _MEM, fv2env.FV2)


def accumulate(exp: str, split: str, n_rounds: int, r: int) -> dict:
    import feynman_v2 as fv
    sched = schedule(split, n_rounds)
    before = [(exp, t) for rr in sched[:r] for t in rr]
    st = {"round": r, "det_index": build(before, None, f"{exp}_r{r}")}
    base = "seed147" if r == 1 else f"{exp}_r{r - 1}"
    short = {"fv2_llmclean_": "L", "fv2_branch_faithful_": "A", "fv2_branch_hybrid_": "B"}.get(exp.rsplit("_", 1)[0] + "_", "X")
    st["clean"] = fv.clean_episodes(base, f"{exp}_r{r}", exp, sched[r - 1], fv.self_reported_status, f"{short}{r}", r,
                                    {"arm": "fv2_clean_online", "exp": exp, "round": r}, INDEX / f"fv2log_{exp}.jsonl")
    return st


def cmd_run(a):
    exp = a.exp or EXP[a.arm] + a.split
    assert exp.startswith(fv2env.EXP_PREFIX)
    spent = llm.spent()
    if a.min_remaining and fenv.STOP_AT - spent < a.min_remaining:
        sys.exit(f"[{exp}] refused: ${fenv.STOP_AT - spent:.4f} left before the ${fenv.STOP_AT:.2f} stop < required ${a.min_remaining:.2f}")
    res_path = RESULTS / f"{exp}.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(l)["task_id"] for l in res_path.read_text().splitlines() if l.strip() and json.loads(l).get("status") == "ok"}
    sched = schedule(a.split, a.rounds)
    if a.limit:
        sched = [sched[0][:a.limit]]
    print(f"[{exp}] {sum(map(len, sched))} tasks ({len(done)} ok), {len(sched)} round(s); ledger {llm.LEDGER.name} spent ${spent:.4f} "
          f"(hard cap ${fenv.HARD_CAP:.2f}, stop at ${fenv.STOP_AT:.2f})", flush=True)
    for r, chunk in enumerate(sched):
        todo = [t for t in chunk if t not in done]
        graph = (a.graph or "seed147") if r == 0 else f"{exp}_r{r}"
        with (RESULTS / f"{exp}.rounds.jsonl").open("a") as fh:
            fh.write(json.dumps({"round": r, "tasks": chunk, "todo": len(todo), "graph": graph, "ts": time.time()}) + "\n")
        if r > 0 and not (INDEX / f"fv2graph_{graph}.json").exists():
            st = accumulate(exp, a.split, a.rounds, r)
            with (RESULTS / f"{exp}.accumulate.jsonl").open("a") as fh:
                fh.write(json.dumps({**st, "ts": time.time()}) + "\n")
            c = st["clean"]
            print(f"[{exp}] round {r} memory: E {json.dumps(st['det_index']['edges'])}; Feynman v2 active {c['nodes_active']} "
                  f"{c['nodes_by_layer']} clean ${c.get('author_cost_usd', 0) + c.get('verify_cost_usd', 0):.4f}", flush=True)
        for attempt in range(3):
            if not todo:
                break
            retry = []
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, initargs=(a.arm, a.split, exp, r, graph)) as ex:
                futs = {ex.submit(_work, t, exp, a.arm): t for t in todo}
                for f in as_completed(futs):
                    try:
                        out = f.result()
                    except Exception as e:  # noqa: BLE001
                        out = {"task_id": futs[f], "arm": a.arm, "status": "crash", "error": repr(e)[:500]}
                    out.update(round=r, exp=exp, attempt=attempt)
                    with res_path.open("a") as fh:
                        fh.write(json.dumps(out) + "\n")
                    print(json.dumps({k: out.get(k) for k in ("task_id", "status", "completed", "n_steps", "cost_usd", "wall_s")}),
                          f"r={r} spent=${llm.spent():.4f}", flush=True)
                    if out.get("status") == "crash" or (out.get("status") == "error" and "gateway failed" in (out.get("error") or "")):
                        retry.append(out["task_id"])
            todo = retry
        if llm.spent() >= llm.STOP_AT:
            print("HARD STOP: budget threshold reached", flush=True)
            break
    print(f"[{exp}] DONE spent=${llm.spent():.4f}", flush=True)


def cmd_eval(a):
    from appworld.evaluator import evaluate_tasks
    ids = split_ids(a.split)
    have = [t for t in ids if (fv2env.OUTPUTS / a.exp / "tasks" / t / "m0" / "trajectory.json").exists()]
    print(f"evaluating {len(have)}/{len(ids)} tasks", flush=True)
    res = evaluate_tasks(task_ids=have, experiment_name=a.exp)
    (RESULTS / f"{a.exp}.eval.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "individual"}, indent=1, default=str)[:1500])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["seed-index", "tc120", "queries", "run", "eval"])
    p.add_argument("--arm", choices=list(EXP))
    p.add_argument("--split", default="tc120")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--exp", default="")
    p.add_argument("--min-remaining", type=float, default=0.0)
    p.add_argument("--graph", default="")
    a = p.parse_args()
    if a.cmd == "tc120":
        tc120_ids()
        d = json.loads(TC120_FILE.read_text())
        print(json.dumps({k: v for k, v in d.items() if k not in ("tasks", "apps_s2_nomem", "difficulty")}, indent=1))
        return
    {"seed-index": cmd_seed_index, "queries": cmd_queries, "run": cmd_run, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
