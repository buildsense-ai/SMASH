"""PledgeMem-Full driver (catsco/deepseek-flash + text-embedding-3-small only, $6.00 hard cap in ledger_full.jsonl).

  python -I run_full.py queries --split dev|tc60
  python -I run_full.py run  --arm llmclean|full --split dev|tc60 [--rounds 3] [--workers 6] [--limit N --exp NAME]
                             [--min-remaining 3.00]
  python -I run_full.py eval --exp full_pledgemem_dev --split dev

Experiments: full_llmclean_only_<split>, full_pledgemem_<split>. Online: the split is cut into `rounds` contiguous rounds in
official order; round r memory = train 90 (M0+E, D_clean) + this run's episodes of rounds < r, NO evaluator labels
(status = agent self-report). At each round boundary: E/D rebuilt ($0) and the previous round's episodes are LLM-cleaned
(Author+Verifier) incrementally into a copy of the previous D_clean graph.
tc60: deterministic pre-fixed 60-task stratified subset of test_challenge (20 scenarios x 3 tasks; 7 d1 / 7 d2 / 6 d3
scenarios; scenario order = sha256("pledgemem-full-tc60:" + scenario)); difficulty metadata used for selection only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fenv  # noqa: E402

fenv.setup()
import index as ix  # noqa: E402
import index_full as ixf  # noqa: E402
import llm  # noqa: E402

RESULTS = fenv.RESULTSF
TC60_FILE = fenv.INDEXF / "tc60_tasks.json"
TC60_PER_DIFF = {1: 7, 2: 7, 3: 6}


def tc60_ids() -> list[str]:
    if TC60_FILE.exists():
        return json.loads(TC60_FILE.read_text())["tasks"]
    ids = fenv.task_ids("test_challenge")
    scen = defaultdict(list)
    for t in ids:
        scen[t.rsplit("_", 1)[0]].append(t)
    diff = {s: json.loads((ix.DATA / "tasks" / ts[0] / "ground_truth" / "metadata.json").read_text())["difficulty"]
            for s, ts in scen.items() if len(ts) == 3}       # selection metadata only, never shown to any agent
    order = sorted(diff, key=lambda s: hashlib.sha256(f"pledgemem-full-tc60:{s}".encode()).hexdigest())
    pick, cnt = set(), defaultdict(int)
    for s in order:
        if cnt[diff[s]] < TC60_PER_DIFF[diff[s]]:
            pick.add(s)
            cnt[diff[s]] += 1
    tasks = [t for t in ids if t.rsplit("_", 1)[0] in pick]
    TC60_FILE.write_text(json.dumps({"rule": __doc__.split("tc60:")[1].strip(), "scenarios": sorted(pick),
                                     "difficulty": {s: diff[s] for s in sorted(pick)}, "tasks": tasks}, indent=1))
    return tasks


def split_ids(split: str) -> list[str]:
    return tc60_ids() if split == "tc60" else fenv.task_ids(split)


def schedule(split: str, n: int) -> list[list[str]]:
    ids = split_ids(split)
    return [ids[i * len(ids) // n:(i + 1) * len(ids) // n] for i in range(n)]


def exp_name(arm: str, split: str) -> str:
    return {"llmclean": "full_llmclean_only_", "full": "full_pledgemem_", "full2": "full_v2_pledgemem_"}[arm] + split


def cmd_queries(a):
    p = fenv.INDEXF / f"emb_queries_{a.split}.json"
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
    print(len(out), "query embeddings", a.split, f"spent=${llm.spent():.4f}")


_MEM = None


def _init_worker(arm, split, exp, r, graph):
    global _MEM
    sys.path.insert(0, str(HERE))
    import fenv as f
    f.setup()
    import arms_full
    _MEM = arms_full.load_arm(arm, split, exp, r, graph)


def _work(task_id, exp, arm):
    import agent
    import llm as L
    if L.spent() >= L.STOP_AT:
        return {"task_id": task_id, "arm": arm, "status": "budget_skip"}
    _MEM.reset_task()
    return agent.run_task(task_id, exp, arm, _MEM, fenv.RUNF)


def accumulate(exp: str, split: str, n_rounds: int, r: int) -> dict:
    import clean_graph as cg
    sched = schedule(split, n_rounds)
    before = [t for rr in sched[:r] for t in rr]
    st = {"round": r, "det_index": ixf.build(exp, before, None, f"{exp}_r{r}")}
    base = "train" if r == 1 else f"{exp}_r{r - 1}"
    short = {"full_llmclean_only_": "L", "full_pledgemem_": "F", "full_v2_pledgemem_": "V"}.get(exp.rsplit("_", 1)[0] + "_", "X")
    lp = fenv.INDEXF / f"cleanlog_{exp}.jsonl"
    st["clean"] = cg.clean_episodes(base, f"{exp}_r{r}", exp, sched[r - 1], cg.self_reported_status, f"{short}{r}:", r,
                                    {"arm": "clean_online", "exp": exp, "round": r}, lp)
    return st


def cmd_run(a):
    exp = a.exp or exp_name(a.arm, a.split)
    if exp.startswith("full_v2_") or a.arm == "full2":   # v2 iteration: own ledger + $1.50 hard ceiling, never the v1 ledger
        assert llm.LEDGER.name == "ledger_full_v2.jsonl" and fenv.HARD_CAP <= 1.50, \
            "set PM_FULL_LEDGER=ledger_full_v2.jsonl PM_FULL_HARD_CAP=1.50 PM_FULL_MAX_INFLIGHT=14"
    spent = llm.spent()
    if a.min_remaining and fenv.HARD_CAP - spent < a.min_remaining:
        sys.exit(f"[{exp}] refused: remaining ${fenv.HARD_CAP - spent:.4f} < required ${a.min_remaining:.2f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    res_path = RESULTS / f"{exp}.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(l)["task_id"] for l in res_path.read_text().splitlines() if l.strip() and json.loads(l).get("status") == "ok"}
    sched = schedule(a.split, a.rounds)
    if a.limit:
        sched = [sched[0][:a.limit]]
    print(f"[{exp}] {sum(map(len, sched))} tasks ({len(done)} already ok), {len(sched)} round(s); ledger {llm.LEDGER.name} "
          f"spent ${spent:.4f} (hard cap ${fenv.HARD_CAP:.2f}, stop at ${fenv.STOP_AT:.2f})", flush=True)
    for r, chunk in enumerate(sched):
        todo = [t for t in chunk if t not in done]
        graph = (a.graph or "train") if r == 0 else f"{exp}_r{r}"
        with (RESULTS / f"{exp}.rounds.jsonl").open("a") as fh:
            fh.write(json.dumps({"round": r, "tasks": chunk, "todo": len(todo), "graph": graph, "ts": time.time()}) + "\n")
        if r > 0 and not (fenv.INDEXF / f"dclean_{graph}.json").exists():
            st = accumulate(exp, a.split, a.rounds, r)
            with (RESULTS / f"{exp}.accumulate.jsonl").open("a") as fh:
                fh.write(json.dumps({**st, "ts": time.time()}) + "\n")
            print(f"[{exp}] round {r} memory: E {json.dumps(st['det_index']['edges'])}; D_clean nodes "
                  f"{st['clean']['nodes_total']} (+{st['clean'].get('accepted_records', 0)} accepted), "
                  f"clean ${st['clean'].get('author_cost_usd', 0) + st['clean'].get('verify_cost_usd', 0):.4f}", flush=True)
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
    have = [t for t in ids if (fenv.OUTPUTSF / a.exp / "tasks" / t / "m0" / "trajectory.json").exists()]
    print(f"evaluating {len(have)}/{len(ids)} tasks", flush=True)
    res = evaluate_tasks(task_ids=have, experiment_name=a.exp)
    (RESULTS / f"{a.exp}.eval.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "individual"}, indent=1, default=str)[:1500])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["queries", "run", "eval", "tc60"])
    p.add_argument("--arm", choices=["llmclean", "full", "full2"])
    p.add_argument("--split", choices=["dev", "tc60"], default="dev")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--exp", default="")
    p.add_argument("--min-remaining", type=float, default=0.0)
    p.add_argument("--graph", default="", help="round-0 D_clean graph (default: train)")
    a = p.parse_args()
    if a.cmd == "tc60":
        print(json.dumps(json.loads(TC60_FILE.read_text()) if tc60_ids() else {}, indent=1)[:3000])
        return
    {"queries": cmd_queries, "run": cmd_run, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
