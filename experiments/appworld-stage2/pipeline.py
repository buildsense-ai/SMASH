"""Stage 2 orchestrator: Step 1 (TC 4 arms) -> Step 2 (TN 4 arms) -> Step 3 (budget-gated noise floor + train-only).

  nohup python -I pipeline.py [--from-step 1] [--workers 8] > runs/appworld-stage2/logs/pipeline.log 2>&1 &

Arms of one step run concurrently (one subprocess each); a step starts only after the previous step's arms finished
and were evaluated with the official evaluator. Step 3 arms are started (in priority order) only while
spent + projected cost < s2env.STEP3_GATE, projected = (Stage 2 ledger cost of the matching Step 1/2 arm) x 1.25.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s2env  # noqa: E402

s2env.setup()
import llm  # noqa: E402

PY = str(s2env.ROOT / "runs" / "bench-recon" / "appworld-check" / ".venv" / "bin" / "python")
LOGS = s2env.RUN2 / "logs"
CORE = [("nomem", "none", ""), ("bm25", "online", ""), ("wikitrace", "online", ""), ("pledgemem", "online", "")]


def exp_of(arm, mode, split, tag=""):
    import run2
    return run2.exp_name(arm, mode, split, tag)


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def run_arms(specs, split, workers):
    procs = []
    for arm, mode, tag in specs:
        exp = exp_of(arm, mode, split, tag)
        cmd = [PY, "-I", str(HERE / "run2.py"), "run", "--arm", arm, "--mode", mode, "--split", split, "--workers", str(workers)]
        if tag:
            cmd += ["--tag", tag]
        fh = (LOGS / f"{exp}.log").open("a")
        procs.append((exp, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(HERE))))
        log(f"started {exp} pid={procs[-1][1].pid}")
    for exp, p in procs:
        rc = p.wait()
        log(f"finished {exp} rc={rc} spent=${llm.spent():.4f}")
    for exp, _ in procs:
        rc = subprocess.call([PY, "-I", str(HERE / "run2.py"), "eval", "--exp", exp, "--split", split],
                             stdout=(LOGS / f"{exp}.eval.log").open("w"), stderr=subprocess.STDOUT, cwd=str(HERE))
        log(f"evaluated {exp} rc={rc}")


def exp_cost(exp):
    return sum(json.loads(l).get("cost_usd", 0) for l in llm.LEDGER.read_text().splitlines() if l.strip() and json.loads(l).get("exp") == exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-step", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    for split in s2env.SPLITS:
        subprocess.check_call([PY, "-I", str(HERE / "run2.py"), "queries", "--split", split], cwd=str(HERE))
    if a.from_step <= 1:
        log("STEP 1: test_challenge core 4 arms")
        run_arms(CORE, "test_challenge", a.workers)
    if a.from_step <= 2:
        log("STEP 2: test_normal core 4 arms")
        run_arms(CORE, "test_normal", a.workers)
    log("STEP 3: budget-gated noise floor + train-only ablation")
    cand = [(("nomem", "none", "rep2"), "test_challenge", "s2_nomem_tc"), (("nomem", "none", "rep2"), "test_normal", "s2_nomem_tn"),
            (("pledgemem", "train-only", ""), "test_challenge", "s2_pledgemem_online_tc"),
            (("pledgemem", "train-only", ""), "test_normal", "s2_pledgemem_online_tn")]
    spent = llm.spent()
    chosen, proj_total = [], 0.0
    for spec, split, ref in cand:
        proj = exp_cost(ref) * 1.25
        ok = spent + proj_total + proj < s2env.STEP3_GATE
        log(f"gate {exp_of(*spec[:2], split, spec[2])}: spent ${spent:.4f} + queued ${proj_total:.4f} + projected ${proj:.4f} "
            f"-> {'RUN' if ok else 'SKIP'} (gate ${s2env.STEP3_GATE:.2f})")
        if ok:
            chosen.append((spec, split))
            proj_total += proj
    # run all chosen Step 3 arms concurrently (TC and TN in separate groups launched together)
    groups = {sp: [s for s, x in chosen if x == sp] for sp in s2env.SPLITS}
    procs = []
    for sp, specs in groups.items():
        if specs:
            procs.append(subprocess.Popen([PY, "-I", "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import pipeline; "
                                           f"pipeline.run_arms({specs!r}, {sp!r}, {a.workers})"], cwd=str(HERE)))
    for p in procs:
        p.wait()
    log(f"PIPELINE DONE spent=${llm.spent():.4f}")


if __name__ == "__main__":
    main()
