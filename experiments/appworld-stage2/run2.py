"""AppWorld Stage 2 driver (test_challenge 417 / test_normal 168, catsco/deepseek-flash only, $25.00 hard cap).

  python -I run2.py queries --split test_challenge                      # instruction embeddings (bm25 / wikitrace)
  python -I run2.py run  --arm nomem     --mode none     --split test_challenge [--tag rep2] --workers 8
  python -I run2.py run  --arm bm25      --mode online   --split test_challenge --workers 8
  python -I run2.py run  --arm wikitrace --mode online   --split test_challenge --workers 8
  python -I run2.py run  --arm pledgemem --mode online|train-only --split test_challenge --workers 8
  python -I run2.py eval --exp s2_nomem_tc --split test_challenge

Experiments: s2_nomem_tc, s2_nomem_rep2_tc, s2_bm25_online_tc, s2_wikitrace_online_tc, s2_pledgemem_online_tc,
s2_pledgemem_trainonly_tc (and *_tn). Online arms use arms2.schedule(split): 6 contiguous rounds in official order;
round r memory = train 90 + this run's episodes of rounds < r, with NO evaluator labels.
The run refuses to start any test call unless experiments/appworld-stage1/reports/stage2_prereg.json exists and the
code hashes recorded there still match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s2env  # noqa: E402

s2env.setup()
RUN2 = s2env.RUN2
RESULTS = RUN2 / "results"
PREREG = s2env.S1 / "reports" / "stage2_prereg.json"
CODE_FILES = [s2env.S1 / f for f in ("agent.py", "m0.py", "index.py", "memory.py", "llm.py", "prep.py")] + \
             [HERE / f for f in ("s2env.py", "cc21.py", "arms2.py", "run2.py", "pipeline.py")] + [s2env.S1 / "vendor_official" / "instructions.txt"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_hashes() -> dict:
    return {str(p.relative_to(s2env.ROOT)): sha256(p) for p in CODE_FILES}


def check_prereg():
    assert PREREG.exists(), "stage2_prereg.json must be frozen before any test call"
    want = dict(json.loads(PREREG.read_text())["code_sha256"])
    for am in sorted(PREREG.parent.glob("stage2_prereg_amendment*.json")):  # documented infra-only amendments
        want.update(json.loads(am.read_text())["code_sha256_after"])
    now = code_hashes()
    drift = {k: (v, now.get(k)) for k, v in want.items() if now.get(k) != v}
    assert not drift, f"code changed after pre-registration: {drift}"


def exp_name(arm, mode, split, tag=""):
    s = s2env.SPLIT_SHORT[split]
    if arm == "nomem":
        return f"s2_nomem_{tag + '_' if tag else ''}{s}"
    return f"s2_{arm}_{mode.replace('-', '')}_{s}"


_MEM = None


def _init_worker(arm, mode, split, exp, r):
    global _MEM
    sys.path.insert(0, str(HERE))
    import s2env as e
    e.setup()
    import arms2
    _MEM = arms2.load_arm(arm, mode, split, exp, r)


def _work(task_id, exp, arm):
    import agent
    import llm
    if llm.spent() >= llm.STOP_AT:
        return {"task_id": task_id, "arm": arm, "status": "budget_skip"}
    _MEM.reset_task()
    return agent.run_task(task_id, exp, arm, _MEM, RUN2)


def cmd_queries(a):
    check_prereg()
    import arms2
    print(len(arms2.query_embeddings(a.split)), "query embeddings for", a.split)


def cmd_run(a):
    check_prereg()
    import arms2
    import llm
    exp = exp_name(a.arm, a.mode, a.split, a.tag)
    if a.arm == "nomem":
        assert a.mode == "none"
    else:
        assert a.mode in ("online", "train-only")
        assert a.mode == "online" or a.arm == "pledgemem", "train-only ablation is PledgeMem only"
    RESULTS.mkdir(parents=True, exist_ok=True)
    res_path = RESULTS / f"{exp}.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(l)["task_id"] for l in res_path.read_text().splitlines() if l.strip() and json.loads(l).get("status") == "ok"}
    sched = arms2.schedule(a.split) if a.mode == "online" else [s2env.task_ids(a.split)]
    if a.limit:
        sched = [sched[0][:a.limit]]
    print(f"[{exp}] {sum(map(len, sched))} tasks ({len(done)} already ok), {len(sched)} round(s); ledger {llm.LEDGER.name} "
          f"spent ${llm.spent():.4f} (hard cap ${llm.HARD_CAP:.2f}, stop at ${llm.STOP_AT:.2f})", flush=True)
    for r, chunk in enumerate(sched):
        todo = [t for t in chunk if t not in done]
        if a.mode == "online":
            with (RESULTS / f"{exp}.rounds.jsonl").open("a") as fh:
                fh.write(json.dumps({"round": r, "tasks": chunk, "todo": len(todo), "ts": time.time()}) + "\n")
            if r > 0:
                st = arms2.accumulate(a.arm, exp, a.split, r)
                with (RESULTS / f"{exp}.accumulate.jsonl").open("a") as fh:
                    fh.write(json.dumps({"round": r, **st, "ts": time.time()}) + "\n")
                print(f"[{exp}] round {r} memory: {json.dumps(st)}", flush=True)
        # infrastructure retries (same round => same memory): only tasks that died on a gateway failure / worker crash
        for attempt in range(3):
            if not todo:
                break
            retry = []
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, initargs=(a.arm, a.mode, a.split, exp, r)) as ex:
                futs = {ex.submit(_work, t, exp, a.arm): t for t in todo}
                for f in as_completed(futs):
                    try:
                        out = f.result()
                    except Exception as e:  # noqa: BLE001
                        out = {"task_id": futs[f], "arm": a.arm, "status": "crash", "error": repr(e)[:500]}
                    out["round"] = r
                    out["exp"] = exp
                    out["attempt"] = attempt
                    with res_path.open("a") as fh:
                        fh.write(json.dumps(out) + "\n")
                    print(json.dumps({k: out.get(k) for k in ("task_id", "status", "completed", "n_steps", "cost_usd", "wall_s")}),
                          f"r={r} spent=${llm.spent():.4f}", flush=True)
                    if out.get("status") == "crash" or (out.get("status") == "error" and "gateway failed" in (out.get("error") or "")):
                        retry.append(out["task_id"])
            todo = retry
            if retry:
                print(f"[{exp}] round {r}: retrying {len(retry)} infra-failed tasks", flush=True)
        if llm.spent() >= llm.STOP_AT:
            print("HARD STOP: budget threshold reached", flush=True)
            break
    print(f"[{exp}] DONE spent=${llm.spent():.4f}", flush=True)


def cmd_eval(a):
    from appworld.evaluator import evaluate_dataset, evaluate_tasks
    ids = s2env.task_ids(a.split)
    have = [t for t in ids if (s2env.OUTPUTS2 / a.exp / "tasks" / t / "m0" / "trajectory.json").exists()]
    if len(have) == len(ids):
        res = evaluate_dataset(experiment_name=a.exp, dataset_name=a.split, print_report=False)
    else:
        print(f"partial: {len(have)}/{len(ids)} tasks -> evaluate_tasks", flush=True)
        res = evaluate_tasks(task_ids=have, experiment_name=a.exp)
    out = RESULTS / f"{a.exp}.eval.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "individual"}, indent=1, default=str)[:1500])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["queries", "run", "eval"])
    p.add_argument("--arm", choices=["nomem", "bm25", "wikitrace", "pledgemem"])
    p.add_argument("--mode", choices=["none", "online", "train-only"], default="none")
    p.add_argument("--split", choices=s2env.SPLITS, required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--exp", default="")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"queries": cmd_queries, "run": cmd_run, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
