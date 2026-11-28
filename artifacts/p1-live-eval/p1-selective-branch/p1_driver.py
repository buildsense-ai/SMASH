"""P1 live run driver (FAILURE-MODES.md here; spec pareto-audit/P1-SELECTIVE-BRANCH-SPEC.md §5, pre-registered at 31d8f11).
Two live arms only: flat_rag and pledgemem_branch_only (Always-On Branch). Selective-R1 is derived offline (analyze_p1.py).
usage: longmemeval/.venv/bin/python p1_driver.py [prep|contexts|answers|grades|all] [qid ...]
Needs proxies: system ledger on :3488 (work/ledger.jsonl), judge ledger on :3487 (work/ledger-judge.jsonl).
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
LME = HERE.parent / 'longmemeval'
WORK = HERE / 'work'
SLICE = HERE.parent / 'pareto-audit' / 'p1_fresh_slice_n100.json'
SLICE_SHA = 'b5b57bc7ccde88f8bd9cb664b0ef1fe573ec1963a2c95a8fd45c3ea159c68af4'
SYS_PROXY, JUDGE_PROXY = 'http://127.0.0.1:3488', 'http://127.0.0.1:3487'
LEDGER, JLEDGER = WORK / 'ledger.jsonl', WORK / 'ledger-judge.jsonl'
ARMS = ('flat_rag', 'pledgemem_branch_only')
V2, V2P, BO = 'pledgemem_dual_v2', 'pledgemem_dual_v2p', 'pledgemem_branch_only'
CTX_KEYS = {'flat_rag': [('flat_rag', 'index'), ('flat_rag', 'retrieve')],
            BO: [(V2, 'index'), (V2, 'retrieve'), (V2, 'facet_plan'), (V2, 'branch_select'), (V2P, 'branch_select')]}
DISCARDED_STAGE = (V2, 'branch_select')   # output replaced by dual_v2p (as executed, not deployable)
PINNED = {'answer.py': '7420e50218c29ff3a489c825e4b2f6270d397ed75bd437ee0de25abb1f8c4180',
          'grade.py': '8fc245a8e70e9d1789c181c8e9efc1356c14010fceccb392ea84b95c4888d681',
          'common.py': '4d7def4034196e1fd5db8019d9a0b512393965dfacd83d21d50d9368e2919727',
          'dual_branch.py': 'c2513a67397d662169f770d7e0aa09fc752aceca648ff28affd0645f14b6231b',
          'dual_v2.py': '30a63b21f62ca800ac7cd5dbd63824b2cbda9d04aabbe806927dad19f23dc352',
          'dual_v2p.py': '6ef198b0708a91a9b50746888a1db4239096d2cbc1702d2e6e888b6d54735e5e',
          'systems.py': '732db4a886a8e7f6fe4143e27e9a33df478716a8e39b7057feb5c848b6cf47ab',
          'proxy.py': 'b6b592088a5bba0dfc37e34d80898c3bfeacc271b00bb14386107f420e4a8c27',
          'branch_strip.py': '249dfba33c2e1a102f2ece5e8e68f49e70727fc0d9e821c6c50a4c9567833859',
          'data/evaluate_qa.py': 'ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251'}
HALT = threading.Event()
QLOCK = threading.Lock()
START = time.time()


def qids():
    assert hashlib.sha256(SLICE.read_bytes()).hexdigest() == SLICE_SHA, 'slice changed'
    return [q['question_id'] for q in json.loads(SLICE.read_text())['questions']]


def pinned():
    for f, h in PINNED.items():
        assert hashlib.sha256((LME / f).read_bytes()).hexdigest() == h, f'{f} changed'


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def last_status(p, judge=False):
    out = {}
    for r in rows(p):
        out[(r['qid'], r['stage']) if judge else (r['system'], r['qid'], r['stage'])] = r['status']
    return out


def quarantine(keys, why, move=()):
    """Ledger rows of each (system, qid, stage) with ts <= cut belong to an abandoned attempt (reported, not counted)."""
    with QLOCK:
        ts = time.time()
        p = WORK / 'quarantine.json'
        d = json.loads(p.read_text()) if p.exists() else {}
        for k in keys:
            d['/'.join(k)] = ts
        p.write_text(json.dumps(d, indent=1, sort_keys=True) + '\n')
        dest = WORK / 'quarantine' / str(int(ts * 1000))
        for f in move:
            if f.exists():
                (dest / f.relative_to(WORK)).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), dest / f.relative_to(WORK))
        with open(WORK / 'quarantine.log', 'a') as f:
            f.write(json.dumps({'ts': ts, 'keys': ['/'.join(k) for k in keys], 'why': why,
                                'moved': [str(m.relative_to(WORK)) for m in move if (dest / m.relative_to(WORK)).exists()]}) + '\n')


def env(proxy):
    e = os.environ.copy()
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        e[v] = '1'
    e.update(LME_WORK=str(WORK), LME_PROXY=proxy, PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    e.pop('PLEDGEMEM_EVAL_PROVIDER_KEY', None)   # clients never hold the key; only the proxies do
    return e


def job(args, proxy, log):
    if HALT.is_set():
        return 'halted'
    with open(WORK / 'logs' / log, 'a') as f:
        f.write(json.dumps({'ts': time.time(), 'job': args}) + '\n')
        f.flush()
        return subprocess.run([sys.executable, str(HERE / 'p1_run.py'), *args], stdout=f, stderr=subprocess.STDOUT,
                              cwd=HERE, env=env(proxy)).returncode


def monitor():
    """Halt on billing/auth errors from non-OpenRouter models (OpenRouter 402 = in-flight cap, retried)."""
    while not HALT.is_set():
        for p in (LEDGER, JLEDGER):
            bad = [r for r in rows(p)[-200:] if r['ts'] > START and r['status'] in (401, 402, 403)
                   and (r['status'] != 402 or not str(r.get('model', '')).startswith('openrouter/'))]
            if bad:
                print(json.dumps(['HALT', 'auth/billing', p.name, bad[-1]['status'], bad[-1]['model']]), flush=True)
                HALT.set()
                subprocess.run(['pkill', '-f', 'p1-selective-branch/p1_run.py'])
        time.sleep(10)


def prep(qs):
    """Write case shards for the fresh questions under work/cases (never under longmemeval/)."""
    d = WORK / 'cases'
    missing = [q for q in qs if not (d / f'{q}.json').exists()]
    if missing:
        allc = {c['question_id']: c for c in json.load(open(LME / 'data' / 'longmemeval_s_cleaned.json'))}
        for q in missing:
            tmp = d / f'{q}.json.tmp'
            d.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(allc[q], ensure_ascii=False))
            os.replace(tmp, d / f'{q}.json')
    sl = {q['question_id']: q['question_type'] for q in json.loads(SLICE.read_text())['questions']}
    for q in qs:
        assert json.loads((d / f'{q}.json').read_text())['question_type'] == sl[q], q
    print(json.dumps(['prep', len(qs), 'shards', len(missing), 'written']), flush=True)


def ctx_file(arm, q):
    return WORK / 'contexts' / arm / f'{q}.json'


def ctx_ok(arm, q, last, allow_discarded=False):
    if not ctx_file(arm, q).exists():
        return False
    for s, st in CTX_KEYS[arm]:
        v = last.get((s, q, st))
        if v != 200 and not (allow_discarded and (s, st) == DISCARDED_STAGE and v is not None):
            return False
    return True


def contexts(qs, workers=int(os.environ.get('P1_CTX_WORKERS', '8')), rounds=int(os.environ.get('P1_ROUNDS', '5'))):
    for rnd in range(1, rounds + 1):
        last = last_status(LEDGER)
        todo = []
        for arm in ARMS:
            for q in qs:
                if ctx_ok(arm, q, last, allow_discarded=rnd == rounds):
                    continue
                files = [ctx_file(arm, q)] if arm == 'flat_rag' else [ctx_file(a, q) for a in (V2, V2P, BO)]
                if any(f.exists() for f in files) or any((s, q, st) in last for s, st in CTX_KEYS[arm]):
                    quarantine([(s, q, st) for s, st in CTX_KEYS[arm]], f'contexts round {rnd}: final non-200 or missing',
                               [f for f in files if f.exists()])
                todo.append((arm, q))
        print(json.dumps(['contexts-round', rnd, len(todo)]), flush=True)
        if not todo or HALT.is_set():
            break
        if rnd > 1:
            time.sleep(60)   # let a transient upstream outage clear before retrying
        with ThreadPoolExecutor(workers) as ex:
            for (arm, q), rc in zip(todo, ex.map(lambda j: job(['flat' if j[0] == 'flat_rag' else 'branch', j[1]], SYS_PROXY,
                                                                  f'ctx-{j[0]}.log'), todo)):
                print(json.dumps(['ctx', arm, q, rc]), flush=True)


def ans_file(arm, q):
    return WORK / 'answers' / arm / f'{q}.json'


def answers(qs, workers=int(os.environ.get('P1_ANS_WORKERS', '8')), rounds=int(os.environ.get('P1_ROUNDS', '5'))):
    for rnd in range(1, rounds + 1):
        last = last_status(LEDGER)
        todo = []
        for arm in ARMS:
            for q in qs:
                if not ctx_file(arm, q).exists():
                    continue
                f = ans_file(arm, q)
                if f.exists() and json.loads(f.read_text())['error'] is None and last.get((arm, q, 'answer')) == 200:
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
            for j, rc in zip(todo, ex.map(lambda j: job(['answer', *j], SYS_PROXY, 'answers.log'), todo)):
                print(json.dumps(['answer', *j, rc]), flush=True)


def grades(qs, workers=int(os.environ.get('P1_GRADE_WORKERS', '6')), rounds=int(os.environ.get('P1_ROUNDS', '5'))):
    for rnd in range(1, rounds + 1):
        todo = [(p, a, q) for p in ('pass1', 'pass2', 'pass3') for a in ARMS for q in qs
                if ans_file(a, q).exists() and not (WORK / 'grades' / p / a / f'{q}.json').exists()]
        print(json.dumps(['grades-round', rnd, len(todo)]), flush=True)
        if not todo or HALT.is_set():
            break
        with ThreadPoolExecutor(workers) as ex:
            for j, rc in zip(todo, ex.map(lambda j: job(['grade', *j], JUDGE_PROXY, 'grades.log'), todo)):
                print(json.dumps(['grade', *j, rc]), flush=True)
        if rnd < rounds:
            time.sleep(60)


def main(stage, sel):
    (WORK / 'logs').mkdir(parents=True, exist_ok=True)
    pinned()
    qs = qids()
    if sel:
        assert set(sel) <= set(qs)
        qs = [q for q in qs if q in sel]
    prep(qs)
    threading.Thread(target=monitor, daemon=True).start()
    if stage in ('contexts', 'all'):
        contexts(qs)
    if stage in ('answers', 'all') and not HALT.is_set():
        answers(qs)
    if stage in ('grades', 'all') and not HALT.is_set():
        grades(qs)
    pinned()
    print(json.dumps(['done', stage, 'halted' if HALT.is_set() else 'ok']), flush=True)
    HALT.set()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all', sys.argv[2:])
