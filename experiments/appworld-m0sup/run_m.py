"""R33 driver over the existing agent.run_task + official AppWorld evaluator (TC-dev 138 tasks, frozen bank).
  python -I run_m.py run  --arm diary|supp --rep 1|2 [--workers 4] [--limit N]
  python -I run_m.py eval --arm diary|supp --rep 1|2
Refuses to start unless runs/appworld-m0sup/prereg_r33.json (written by a passing test_m.py) matches the code hashes.
Spend: ledger_r33.jsonl, pre-dispatch reservation per call, new calls refused past $4.35 (hard cap $4.50)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bank  # noqa: E402

bank.setup()
RESULTS = bank.RUNM / "results"
_MEM = None


def exp_name(arm: str, rep: int) -> str:
    return f"m0sup_{arm}_rep{rep}"


def check_prereg():
    import test_m
    p = bank.RUNM / "prereg_r33.json"
    assert p.exists(), "Phase 0 must pass first (test_m.py)"
    want, now = json.loads(p.read_text())["code_sha256"], test_m.code_hashes()
    drift = {k: v for k, v in want.items() if now.get(k) != v}
    assert not drift, f"code changed after Phase 0: {sorted(drift)}"


def _init(arm):
    global _MEM
    sys.path.insert(0, str(HERE))
    import bank as b
    b.setup()
    import arm_m
    _MEM = arm_m.DetM(arm == "supp")


def _work(tid, exp, arm):
    import agent
    s = bank.spent()
    if s + bank.RESERVE > bank.CODE_STOP:
        return {"task_id": tid, "arm": arm, "status": "budget_skip"}
    _MEM.reset_task()
    return agent.run_task(tid, exp, f"detm_{arm}", _MEM, bank.RUNM)


def cmd_run(a):
    check_prereg()
    import split
    exp = exp_name(a.arm, a.rep)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rp = RESULTS / f"{exp}.jsonl"
    rows = [json.loads(l) for l in rp.read_text().splitlines() if l.strip()] if rp.exists() else []
    done = {r["task_id"] for r in rows if r.get("status") == "ok"}
    tids = split.load()["tc_dev"][: a.limit or None]
    todo = [t for t in tids if t not in done]
    print(f"[{exp}] {len(tids)} tasks, {len(done)} done; settled ${bank.spent():.4f} (stop ${bank.CODE_STOP}, cap ${bank.HARD_CAP})", flush=True)
    for attempt in range(3):
        if not todo:
            break
        retry = []
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.arm,)) as ex:
            futs = {ex.submit(_work, t, exp, a.arm): t for t in todo}
            for f in as_completed(futs):
                try:
                    out = f.result()
                except Exception as e:  # noqa: BLE001
                    out = {"task_id": futs[f], "arm": a.arm, "status": "crash", "error": repr(e)[:500]}
                out.update(exp=exp, attempt=attempt, ts=time.time())
                with rp.open("a") as fh:
                    fh.write(json.dumps(out) + "\n")
                print(json.dumps({k: out.get(k) for k in ("task_id", "status", "completed", "n_steps", "cost_usd")}),
                      f"settled=${bank.spent():.4f}", flush=True)
                if out.get("status") == "crash" or (out.get("status") == "error" and "gateway failed" in (out.get("error") or "")):
                    retry.append(out["task_id"])
        todo = retry
    print(f"[{exp}] DONE settled=${bank.spent():.4f}", flush=True)


def cmd_eval(a):
    import split
    from appworld.evaluator import evaluate_tasks
    exp = exp_name(a.arm, a.rep)
    rp = RESULTS / f"{exp}.jsonl"
    ok = {json.loads(l)["task_id"] for l in rp.read_text().splitlines() if l.strip() and json.loads(l).get("status") == "ok"}
    have = [t for t in split.load()["tc_dev"] if t in ok and (bank.OUTPUTSM / exp / "tasks" / t / "m0" / "trajectory.json").exists()]
    res = evaluate_tasks(task_ids=have, experiment_name=exp)
    (RESULTS / f"{exp}.eval.json").write_text(json.dumps(res, indent=1, default=str))
    print(exp, len(have), "tasks", json.dumps(res.get("aggregate")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "eval"])
    p.add_argument("--arm", choices=["diary", "supp"], required=True)
    p.add_argument("--rep", type=int, choices=[1, 2], required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"run": cmd_run, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
