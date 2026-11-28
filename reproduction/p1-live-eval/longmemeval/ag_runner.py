"""Answers + 3 grading passes for given systems over the 52Q diagnostic subset (resumable).
usage: LME_WORK=<dir> LME_PROXY=<proxy> python ag_runner.py <systems,comma> [answer-model]
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from common import HERE, WORK, subset_ids

FROZEN = {(HERE / 'work' / d).resolve() for d in ('run', 'dual', 'dual_v2', 'dual_v2p')}
assert WORK.resolve() not in FROZEN, 'refusing to write into a frozen baseline'
systems, model = sys.argv[1].split(','), (sys.argv[2] if len(sys.argv) > 2 else None)
qids = subset_ids()
(WORK / 'logs').mkdir(parents=True, exist_ok=True)


def run(args, log):
    with open(WORK / 'logs' / log, 'a') as f:
        return subprocess.run([sys.executable, *args], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode


with ThreadPoolExecutor(int(os.environ.get("AG_WORKERS", "12"))) as ex:
    jobs = [(s, q) for s in systems for q in qids if not (WORK / 'answers' / s / f'{q}.json').exists()]
    cmd = (lambda s, q: ['answer_family.py', model, s, q]) if model else (lambda s, q: ['answer.py', s, q])
    for j, rc in zip(jobs, ex.map(lambda j: run(cmd(*j), 'answers.log'), jobs)):
        print(json.dumps(['answer', *j, rc]), flush=True)
    jobs = [(p, s, q) for p in ('pass1', 'pass2', 'pass3') for s in systems for q in qids
            if (WORK / 'answers' / s / f'{q}.json').exists() and not (WORK / 'grades' / p / s / f'{q}.json').exists()]
    for j, rc in zip(jobs, ex.map(lambda j: run(['grade.py', *j], 'grades.log'), jobs)):
        print(json.dumps(['grade', *j, rc]), flush=True)
