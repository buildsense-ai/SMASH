"""Branch staging for the held-out Dual: run the pinned dual_v2/dual_v2p build_context early
(placeholder non-empty Diary -> branch_cap = BRANCH_BUDGET) through replay_proxy.py so every model
call is made once and recorded; the authoritative run with the real Diary (heldout_driver.py
contexts2) replays them. Also answers/grades the staged Branch-only context early; heldout_driver
reuses those files only if strip(final Dual) is byte-identical to the staged Branch-only context.
usage: LME_WORK=$PWD/work/heldout100/branch-stage LME_PROXY=http://127.0.0.1:3491 \
       .venv/bin/python branch_stage.py [stage|answer|grade|all]
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import HERE, PROXY, atomic_write_text

W = HERE / 'work' / 'heldout100'
STAGE = W / 'branch-stage'
BO = 'pledgemem_branch_only'
PLACEHOLDER = '[branch-stage placeholder: non-empty Diary => branch_cap = BRANCH_BUDGET; the real Diary is applied at finalize]'
assert PROXY.endswith(':3491'), 'Branch stages must go through the record/replay proxy'


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def ensure_staged(q):
    """Exactly one process makes the upstream Branch calls for q (O_EXCL lock); peers wait."""
    import dual_v2
    import dual_v2p
    done = STAGE / 'done' / q
    lock = STAGE / 'locks' / q
    lock.parent.mkdir(parents=True, exist_ok=True)
    while not done.exists():
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(lock.read_text() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and not alive(pid):
                lock.unlink(missing_ok=True)
            time.sleep(3)
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        try:
            g = STAGE / 'contexts' / 'pledgemem_graph' / f'{q}.json'
            if not g.exists():
                atomic_write_text(g, json.dumps({'question_id': q, 'context': PLACEHOLDER}))
            dual_v2.build_context(q, STAGE, STAGE)
            dual_v2p.build_context(q, STAGE, STAGE, STAGE)
            atomic_write_text(done, str(time.time()))
            return 'staged'
        finally:
            lock.unlink(missing_ok=True)
    return 'staged-cached'


def qids():
    return [q['question_id'] for q in json.loads((HERE / 'heldout_subset.json').read_text())['questions']]


def pending(q):
    return not (W / 'contexts' / 'pledgemem_dual_v2' / f'{q}.json').exists()


def run(args, env_extra, log):
    with open(log, 'a') as f:
        return subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env={**os.environ, **env_extra}).returncode


def stage_all(qs):
    import branch_strip  # writes under LME_WORK = STAGE
    assert Path(os.environ['LME_WORK']).resolve() == STAGE.resolve()

    def one(q):
        st = ensure_staged(q)
        return q, st, branch_strip.build(q, STAGE)
    with ThreadPoolExecutor(int(os.environ.get('BS_WORKERS', '8'))) as ex:
        for r in ex.map(one, [q for q in qs if pending(q)]):
            print(json.dumps(['stage', *r]), flush=True)


def answer_all(qs):
    jobs = [q for q in qs if (STAGE / 'contexts' / BO / f'{q}.json').exists() and not (STAGE / 'answers' / BO / f'{q}.json').exists()]

    def one(q):  # skip if the authoritative Branch-only context already exists (answered there instead)
        if (W / 'contexts' / BO / f'{q}.json').exists():
            return q, 'skip-final-exists'
        return q, run([sys.executable, 'answer.py', BO, q], {'LME_WORK': str(STAGE), 'LME_PROXY': 'http://127.0.0.1:3494'},
                      STAGE / 'answers.log')
    with ThreadPoolExecutor(16) as ex:
        for r in ex.map(one, jobs):
            print(json.dumps(['answer', *r]), flush=True)


def grade_all(qs):
    jobs = [(p, q) for p in ('pass1', 'pass2', 'pass3') for q in qs
            if (STAGE / 'answers' / BO / f'{q}.json').exists() and not (STAGE / 'grades' / p / BO / f'{q}.json').exists()]

    def one(j):
        p, q = j
        if (W / 'contexts' / BO / f'{q}.json').exists():
            return p, q, 'skip-final-exists'
        return p, q, run([sys.executable, 'grade.py', p, BO, q], {'LME_WORK': str(STAGE), 'LME_PROXY': 'http://127.0.0.1:3492'},
                         STAGE / 'grades.log')
    with ThreadPoolExecutor(int(os.environ.get('BS_GRADE_WORKERS', '6'))) as ex:
        for r in ex.map(one, jobs):
            print(json.dumps(['grade', *r]), flush=True)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    qs = qids()
    if what in ('stage', 'all'):
        stage_all(qs)
    if what in ('answer', 'all'):
        answer_all(qs)
    if what in ('grade', 'all'):
        grade_all(qs)
