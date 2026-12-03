"""AppWorld Stage 1 driver.

  python -I run.py run  --arm nomem --split dev [--limit 1] [--workers 8] [--rounds 1]
  python -I run.py eval --arm nomem --split dev

Split hygiene: only task ids listed in data/datasets/{train,dev}.txt are ever loaded.
Outputs: runs/appworld-stage1/aw_root/experiments/outputs/s1_<arm>_<split>/tasks/<id>/{logs,dbs,m0/}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs" / "appworld-stage1"
AW_ROOT = RUN / "aw_root"
DATA_SRC = ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
ALLOWED_SPLITS = ("train", "dev")
ARMS = ("nomem", "bm25", "wikitrace", "pledgemem")


def setup_env():
    AW_ROOT.mkdir(parents=True, exist_ok=True)
    link = AW_ROOT / "data"
    if not link.exists():
        link.symlink_to(DATA_SRC)
    os.environ["APPWORLD_ROOT"] = str(AW_ROOT)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))


def task_ids(split: str) -> list[str]:
    assert split in ALLOWED_SPLITS, f"split {split!r} is forbidden in Stage 1"
    return [l.strip() for l in (DATA_SRC / "datasets" / f"{split}.txt").read_text().splitlines() if l.strip()]


def exp_name(arm: str, split: str, tag: str = "", memory: str | None = None) -> str:
    if memory:  # Stage 1b PledgeMem v2: s1b_pledgemem_{trainonly,online}_dev
        return f"s1b_{arm}_{memory.replace('-', '')}_{split}" + (f"_{tag}" if tag else "")
    return f"s1_{arm}_{split}" + (f"_{tag}" if tag else "")


_MEM = None


def _init_worker(arm: str, split: str, round_idx: int, mem_mode=None):
    global _MEM
    setup_env()
    import memory
    _MEM = memory.load_arm(arm, split=split, round_idx=round_idx, memory=mem_mode)


def _work(task_id: str, experiment: str, arm: str):
    import agent
    import llm
    if llm.spent() >= llm.STOP_AT:
        return {"task_id": task_id, "arm": arm, "status": "budget_skip"}
    _MEM.reset_task()
    return agent.run_task(task_id, experiment, arm, _MEM, RUN)


def cmd_run(a):
    setup_env()
    ids = task_ids(a.split)
    if a.tasks:
        want = a.tasks.split(",")
        assert all(t in ids for t in want), "task not in allowed split"
        ids = want
    if a.limit:
        ids = ids[: a.limit]
    exp = exp_name(a.arm, a.split, a.tag, a.memory)
    res_path = RUN / "results" / f"{exp}.jsonl"
    if a.memory == "online":
        assert not res_path.exists(), f"{res_path} exists: online stream runs are not resumable"
    if a.memory == "train-only":
        assert a.rounds == 1, "train-only memory never accumulates dev episodes"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if res_path.exists():
        done = {json.loads(l)["task_id"] for l in res_path.read_text().splitlines()
                if l.strip() and json.loads(l).get("status") == "ok"}
    todo = [t for t in ids if t not in done]
    # deterministic online rounds (pledgemem): round r sees train + dev tasks of rounds < r
    rounds = [todo] if a.rounds <= 1 else [todo[i * len(todo) // a.rounds:(i + 1) * len(todo) // a.rounds] for i in range(a.rounds)]
    import llm
    print(f"[{exp}] {len(todo)} tasks, {len(rounds)} round(s), ledger {llm.LEDGER.name} spent so far ${llm.spent():.4f} "
          f"(hard cap ${llm.HARD_CAP:.2f}, stop at ${llm.STOP_AT:.2f})", flush=True)
    for r, chunk in enumerate(rounds):
        if not chunk:
            continue
        if a.rounds > 1:
            (RUN / "results" / f"{exp}.rounds.jsonl").open("a").write(json.dumps({"round": r, "tasks": chunk}) + "\n")
            if a.arm == "pledgemem" and r > 0:
                import memory
                memory.accumulate_online(a.split, upto_round=r, v2=a.memory == "online")
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, initargs=(a.arm, a.split, r, a.memory)) as ex:
            futs = {ex.submit(_work, t, exp, a.arm): t for t in chunk}
            for f in as_completed(futs):
                try:
                    out = f.result()
                except Exception as e:  # noqa: BLE001
                    out = {"task_id": futs[f], "arm": a.arm, "status": "crash", "error": repr(e)[:500]}
                out["round"] = r
                with res_path.open("a") as fh:
                    fh.write(json.dumps(out) + "\n")
                print(json.dumps({k: out.get(k) for k in ("task_id", "status", "completed", "n_steps", "cost_usd", "wall_s")}),
                      f"spent=${llm.spent():.4f}", flush=True)
                if out.get("status") in ("budget_stop", "budget_skip"):
                    print("BUDGET STOP", flush=True)
        if llm.spent() >= llm.STOP_AT:
            print("HARD STOP: budget threshold reached", flush=True)
            break


def cmd_eval(a):
    setup_env()
    from appworld.evaluator import evaluate_dataset, evaluate_tasks
    exp = exp_name(a.arm, a.split, a.tag, a.memory)
    ids = task_ids(a.split)
    have = [t for t in ids if (AW_ROOT / "experiments/outputs" / exp / "tasks" / t / "m0" / "trajectory.json").exists()]
    if len(have) == len(ids):
        res = evaluate_dataset(experiment_name=exp, dataset_name=a.split, print_report=False)
    else:
        print(f"partial: {len(have)}/{len(ids)} tasks -> evaluate_tasks", flush=True)
        res = evaluate_tasks(task_ids=have, experiment_name=exp)
    out = RUN / "results" / f"{exp}.eval.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "individuals"}, indent=1, default=str)[:2000])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "eval"])
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--split", choices=ALLOWED_SPLITS, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tasks", default="")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--tag", default="", help="replicate tag, e.g. rep2 (noise-floor re-run)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--train-only", dest="memory", action="store_const", const="train-only",
                   help="Stage 1b PledgeMem v2, memory from train M0 only -> s1b_pledgemem_trainonly_<split>")
    g.add_argument("--online", dest="memory", action="store_const", const="online",
                   help="Stage 1b PledgeMem v2, train + online dev stream (no labels) -> s1b_pledgemem_online_<split>")
    p.add_argument("--ledger", default="", help="ledger file name under runs/appworld-stage1 (Stage 1b: ledger_iter1b.jsonl)")
    p.add_argument("--hard-cap", type=float, default=0.0, help="hard USD cap for --ledger")
    a = p.parse_args()
    if a.memory:
        assert a.arm == "pledgemem", "--train-only/--online are PledgeMem v2 options"
        assert a.ledger and a.hard_cap, "Stage 1b runs need --ledger and --hard-cap"
    if a.ledger:  # must be set before llm is imported (also inherited by worker processes)
        os.environ["AW_LEDGER"] = a.ledger
        os.environ["AW_HARD_CAP"] = str(a.hard_cap or 10.0)
    (cmd_run if a.cmd == "run" else cmd_eval)(a)


if __name__ == "__main__":
    main()
