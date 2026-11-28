"""Selective-3Way live driver (FAILURE-MODES.md). One accounting proxy on :3492 (unmodified proxy.py, ledger work/ledger.jsonl).
usage: longmemeval/.venv/bin/python driver.py stage_a <dev|ood100|p2_50> | p2 [contexts|answers|grades|all]
Two live arms on P2-50 only: flat_rag and pledgemem_branch_only (Always-On Branch, P1 code path). Stage-A re-embeds for dev / OOD-100.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / 'p1-live-eval'
LME = P1 / 'longmemeval'
WORK = HERE / 'work'
PROXY = 'http://127.0.0.1:3492'
LEDGER = WORK / 'ledger.jsonl'
sys.path.insert(0, str(P1 / 'pareto-audit'))
sys.path.insert(0, str(P1 / 'p1-selective-branch'))
from p1_driver import PINNED  # noqa: E402  (read-only import of P1's pinned-hash table)
from pareto_audit import PRICES  # noqa: E402

ARMS = ('flat_rag', 'pledgemem_branch_only')
V2, V2P, BO = 'pledgemem_dual_v2', 'pledgemem_dual_v2p', 'pledgemem_branch_only'
CTX_KEYS = {'flat_rag': [('flat_rag', 'index'), ('flat_rag', 'retrieve')],
            BO: [(V2, 'index'), (V2, 'retrieve'), (V2, 'facet_plan'), (V2, 'branch_select'), (V2P, 'branch_select')]}
DISCARDED_STAGE = (V2, 'branch_select')
SPEND_HALT = 1.10
HALT = threading.Event()
QLOCK = threading.Lock()
START = time.time()
DATASET_SHA = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'


def read(p):
    return json.loads(Path(p).read_text())


def split_qids(split):
    if split == 'dev':
        return [q['question_id'] for f in ('subset.json', 'heldout_subset.json') for q in read(LME / f)['questions']]
    assert (HERE / 'frozen_rule.json').exists(), 'F1: rule must be frozen before any OOD-100 / P2-50 access'
    if split == 'ood100':
        return [q['question_id'] for q in read(P1 / 'pareto-audit' / 'p1_fresh_slice_n100.json')['questions']]
    if split == 'p2_50':
        sl = read(HERE / 'p2_unseen_50.json')
        assert sl['rule_spec_sha256'] == read(HERE / 'frozen_rule.json')['rule_sha256']
        return [q['question_id'] for q in sl['questions']]
    raise SystemExit(split)


def pinned():
    for f, h in PINNED.items():
        assert hashlib.sha256((LME / f).read_bytes()).hexdigest() == h, f'{f} changed'


def rows():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def usd(r):
    u = r.get('usage') or {}
    if u.get('cost') is not None:
        return float(u['cost'])
    p = PRICES.get(r.get('model'))
    return ((u.get('prompt_tokens') or 0) * p['input'] + (u.get('completion_tokens') or 0) * p['output']) / 1e6 if p and u else 0.0


def last_status():
    out = {}
    for r in rows():
        out[(r['system'], r['qid'], r['stage'])] = r['status']
    return out


def quarantine(keys, why, move=()):
    with QLOCK:
        ts = time.time()
        p = WORK / 'quarantine.json'
        d = json.loads(p.read_text()) if p.exists() else {}
        for k in keys:
            d['/'.join(k)] = ts
        p.write_text(json.dumps(d, indent=1, sort_keys=True) + '\n')
        dest = WORK / 'quarantine' / str(int(ts * 1000))
        moved = []
        for f in move:
            if f.exists():
                (dest / f.relative_to(WORK)).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), dest / f.relative_to(WORK))
                moved.append(str(f.relative_to(WORK)))
        with open(WORK / 'quarantine.log', 'a') as f:
            f.write(json.dumps({'ts': ts, 'keys': ['/'.join(k) for k in keys], 'why': why, 'moved': moved}) + '\n')


def env():
    e = os.environ.copy()
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        e[v] = '1'
    e.update(LME_WORK=str(WORK), LME_PROXY=PROXY, PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    e.pop('PLEDGEMEM_EVAL_PROVIDER_KEY', None)
    return e


def job(args, log):
    if HALT.is_set():
        return 'halted'
    with open(WORK / 'logs' / log, 'a') as f:
        f.write(json.dumps({'ts': time.time(), 'job': args}) + '\n')
        f.flush()
        return subprocess.run([sys.executable, str(HERE / 'run.py'), *args], stdout=f, stderr=subprocess.STDOUT,
                              cwd=HERE, env=env()).returncode


def monitor():
    while not HALT.is_set():
        rs = rows()
        bad = [r for r in rs[-300:] if r['ts'] > START and r['status'] in (401, 402, 403)
               and (r['status'] != 402 or not str(r.get('model', '')).startswith('openrouter/'))]
        gem = [r for r in rs if 'gemini' in str(r.get('model', '')).lower()]
        spend = sum(usd(r) for r in rs)
        if bad or gem or spend > SPEND_HALT:
            print(json.dumps(['HALT', 'auth' if bad else 'gemini' if gem else 'spend', round(spend, 4)]), flush=True)
            HALT.set()
            subprocess.run(['pkill', '-f', 'selective-3way/run.py'])
        time.sleep(10)


def prep(qs):
    d = WORK / 'cases'
    missing = [q for q in qs if not (d / f'{q}.json').exists()]
    if missing:
        src = LME / 'data' / 'longmemeval_s_cleaned.json'
        assert hashlib.sha256(src.read_bytes()).hexdigest() == DATASET_SHA
        allc = {c['question_id']: c for c in json.load(open(src))}
        d.mkdir(parents=True, exist_ok=True)
        for q in missing:
            tmp = d / f'{q}.json.tmp'
            tmp.write_text(json.dumps(allc[q], ensure_ascii=False))
            os.replace(tmp, d / f'{q}.json')
    print(json.dumps(['prep', len(qs), 'written', len(missing)]), flush=True)


def stage_a(split, qs, workers=8, rounds=4):
    for rnd in range(1, rounds + 1):
        todo = [q for q in qs if not (WORK / 'stage_a' / f'{q}.json').exists()]
        print(json.dumps(['stage_a-round', split, rnd, len(todo)]), flush=True)
        if not todo or HALT.is_set():
            break
        if rnd > 1:
            time.sleep(30)
        with ThreadPoolExecutor(workers) as ex:
            for q, rc in zip(todo, ex.map(lambda q: job(['stage_a', 'diag52' if q in DIAG else 'heldout100' if split == 'dev' else split, q],
                                                         f'stage_a-{split}.log'), todo)):
                if rc:
                    print(json.dumps(['stage_a', q, rc]), flush=True)


def ctx_file(arm, q):
    return WORK / 'contexts' / arm / f'{q}.json'


def ctx_ok(arm, q, last, allow_discarded=False):
    if not ctx_file(arm, q).exists():
        return False
    if arm == 'flat_rag' and not (WORK / 'stage_a' / f'{q}.json').exists():
        return False
    for s, st in CTX_KEYS[arm]:
        v = last.get((s, q, st))
        if v != 200 and not (allow_discarded and (s, st) == DISCARDED_STAGE and v is not None):
            return False
    return True


def contexts(qs, workers=8, rounds=5):
    for rnd in range(1, rounds + 1):
        last = last_status()
        todo = []
        for arm in ARMS:
            for q in qs:
                if ctx_ok(arm, q, last, allow_discarded=rnd == rounds):
                    continue
                files = ([ctx_file(arm, q), WORK / 'stage_a' / f'{q}.json'] if arm == 'flat_rag'
                         else [ctx_file(a, q) for a in (V2, V2P, BO)])
                if any(f.exists() for f in files) or any((s, q, st) in last for s, st in CTX_KEYS[arm]):
                    quarantine([(s, q, st) for s, st in CTX_KEYS[arm]], f'contexts round {rnd}: final non-200 or missing',
                               [f for f in files if f.exists()])
                todo.append((arm, q))
        print(json.dumps(['contexts-round', rnd, len(todo)]), flush=True)
        if not todo or HALT.is_set():
            break
        if rnd > 1:
            time.sleep(60)
        with ThreadPoolExecutor(workers) as ex:
            for (arm, q), rc in zip(todo, ex.map(lambda j: job(['flat' if j[0] == 'flat_rag' else 'branch', j[1]], f'ctx-{j[0]}.log'), todo)):
                print(json.dumps(['ctx', arm, q, rc]), flush=True)


def ans_file(arm, q):
    return WORK / 'answers' / arm / f'{q}.json'


def answers(qs, workers=8, rounds=5):
    for rnd in range(1, rounds + 1):
        last = last_status()
        todo = []
        for arm in ARMS:
            for q in qs:
                if not ctx_file(arm, q).exists():
                    continue
                f = ans_file(arm, q)
                if f.exists() and read(f)['error'] is None and last.get((arm, q, 'answer')) == 200:
                    continue
                if f.exists() or (arm, q, 'answer') in last:
                    quarantine([(arm, q, 'answer')], f'answers round {rnd}: error or final non-200', [f])
                todo.append((arm, q))
        print(json.dumps(['answers-round', rnd, len(todo)]), flush=True)
        if not todo or HALT.is_set():
            break
        if rnd > 1:
            time.sleep(60)
        with ThreadPoolExecutor(workers) as ex:
            for j, rc in zip(todo, ex.map(lambda j: job(['answer', *j], 'answers.log'), todo)):
                print(json.dumps(['answer', *j, rc]), flush=True)


def grades(qs, workers=6, rounds=5):
    for rnd in range(1, rounds + 1):
        todo = [(p, a, q) for p in ('pass1', 'pass2', 'pass3') for a in ARMS for q in qs
                if ans_file(a, q).exists() and not (WORK / 'grades' / p / a / f'{q}.json').exists()]
        print(json.dumps(['grades-round', rnd, len(todo)]), flush=True)
        if not todo or HALT.is_set():
            break
        if rnd > 1:
            time.sleep(60)
        with ThreadPoolExecutor(workers) as ex:
            for j, rc in zip(todo, ex.map(lambda j: job(['grade', *j], 'grades.log'), todo)):
                if rc:
                    print(json.dumps(['grade', *j, rc]), flush=True)


DIAG = {q['question_id'] for q in read(LME / 'subset.json')['questions']}


def main(cmd, arg):
    (WORK / 'logs').mkdir(parents=True, exist_ok=True)
    pinned()
    threading.Thread(target=monitor, daemon=True).start()
    if cmd == 'stage_a':
        qs = split_qids(arg)
        prep(qs)
        stage_a(arg, qs)
    elif cmd == 'p2':
        qs = split_qids('p2_50')
        prep(qs)
        if arg in ('contexts', 'all'):
            contexts(qs)
        if arg in ('answers', 'all') and not HALT.is_set():
            answers(qs)
        if arg in ('grades', 'all') and not HALT.is_set():
            grades(qs)
    pinned()
    print(json.dumps(['done', cmd, arg, 'halted' if HALT.is_set() else 'ok', round(sum(usd(r) for r in rows()), 6)]), flush=True)
    HALT.set()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'all')
