"""Held-out 100Q driver (judge calls go through a separate proxy/ledger: LME_PROXY for grades = ledger-judge.jsonl) (FAILURE-MODES-ICML-P0P1.md, Package 3). Zero tuning: the Dual is the
unmodified dual_v2.build_context + dual_v2p.build_context, called with held-out paths only.
Arms: no_memory, flat_rag, topic_wiki (systems.py), pledgemem_graph (frozen pledgemem-arm binary),
pledgemem_dual_v2p (Dual), pledgemem_branch_only (branch_strip.py). Resumable; skips finished work.
usage: LME_WORK=$PWD/work/heldout100 LME_PROXY=http://127.0.0.1:3494 PLEDGEMEM_PG_TEST_DSN=... \
       .venv/bin/python heldout_driver.py [contexts|answers|grades|all]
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

from common import CASES_DIR, CONTEXT_BYTES, HERE, PROXY, WORK, BASE_MODEL, save_context

FROZEN = {(HERE / 'work' / d).resolve() for d in ('run', 'dual', 'dual_v2', 'dual_v2p')}
if WORK.resolve() in FROZEN or WORK.resolve() != (HERE / 'work' / 'heldout100').resolve():
    raise SystemExit(f'refusing LME_WORK={WORK}')
SUBSET = HERE / 'heldout_subset.json'
SUBSET_SHA = 'e97e555113b7299d93402b81145adb2469b6b13a070acccbbd540260ddb7b609'
ARM_SHA = '20b0eaee7116a1029408cf7d9f2f1ee355a804d0548f4af75ea204267bf6ab5e'
ARMS = ('no_memory', 'flat_rag', 'topic_wiki', 'pledgemem_graph', 'pledgemem_dual_v2p', 'pledgemem_branch_only')
PAR = {'no_memory': 2, 'flat_rag': 4, 'topic_wiki': 8, 'pledgemem_graph': int(os.environ.get('HO_PLEDGEMEM', '14'))}
ARM_BIN = WORK / 'bin' / 'pledgemem-arm'
ARM_PATTERN = '[w]ork/heldout100/bin/pledgemem-arm'
LOG = WORK / 'logs'
HALT = threading.Event()
GATE = threading.Lock()


def env():
    e = os.environ.copy()
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'ORT_NUM_THREADS'):
        e[v] = '1'
    e.update(TOKENIZERS_PARALLELISM='false', GOMAXPROCS='2', GOGC='50')
    return e


def qids():
    assert hashlib.sha256(SUBSET.read_bytes()).hexdigest() == SUBSET_SHA, 'heldout_subset.json changed'
    return [q['question_id'] for q in json.loads(SUBSET.read_text())['questions']]


def free_ratio():
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    pages = {k.strip(): int(v.strip().rstrip('.')) for k, v in (l.split(':') for l in out.splitlines()[1:] if ':' in l)}
    total = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout) // 16384
    return (pages['Pages free'] + pages['Pages inactive'] + pages['Pages speculative'] + pages.get('Pages purgeable', 0)) / total


def running(pattern):
    return len(subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True).stdout.split())


def monitor():
    """Resource log + auth/billing halt (>= 5 of the last 50 ledger rows after start are 401/402/403)."""
    start, ledger = time.time(), WORK / 'ledger.jsonl'
    while not HALT.is_set():
        pg = subprocess.run(['psql', os.environ['PLEDGEMEM_PG_TEST_DSN'], '-Atc', 'select count(*) from pg_stat_activity'],
                            capture_output=True, text=True).stdout.strip()
        row = {'ts': time.time(), 'free_ratio': round(free_ratio(), 3), 'pg_conns': pg, 'pledgemem_arms': running(ARM_PATTERN)}
        with open(WORK / 'resources.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        if ledger.exists():
            tail = ledger.read_text().splitlines()[-50:]
            bad = sum(1 for l in tail if (r := json.loads(l))['ts'] > start and r['status'] in (401, 402, 403)
                      and not str(r.get('model', '')).startswith('openrouter/'))  # OpenRouter 402 = in-flight cap
            if bad >= 5:
                print(json.dumps(['HALT', 'auth/billing', bad]), flush=True)
                HALT.set()
                subprocess.run(['pkill', '-f', ARM_PATTERN])
        time.sleep(30)


def run(args, log):
    with open(log, 'a') as f:
        return subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=env()).returncode


def ctx_path(system, q):
    return WORK / 'contexts' / system / f'{q}.json'


def python_arm(system, q):
    if ctx_path(system, q).exists() or HALT.is_set():
        return system, q, 'cached'
    return system, q, run([sys.executable, 'systems.py', system, q], LOG / f'{system}-{q}.log')


def pledgemem_then_dual(q):
    import dual_v2
    import dual_v2p
    import branch_strip
    status = 'cached'
    if not ctx_path('pledgemem_graph', q).exists():
        raw = WORK / 'pledgemem-raw' / f'{q}.json'
        for attempt in range(3):
            if raw.exists() or HALT.is_set():
                break
            with GATE:
                while running(ARM_PATTERN) >= PAR['pledgemem_graph'] or free_ratio() < 0.15:
                    time.sleep(5)
                p = subprocess.Popen([str(ARM_BIN), '-dsn', os.environ['PLEDGEMEM_PG_TEST_DSN'], '-data', str(CASES_DIR / f'{q}.json'),
                                      '-qid', q, '-proxy', PROXY, '-model', BASE_MODEL, '-budget', str(CONTEXT_BYTES), '-out', str(raw)],
                                     stdout=open(LOG / f'pledgemem_graph-{q}.log', 'a'), stderr=subprocess.STDOUT, cwd=HERE, env=env())
                time.sleep(0.5)
            rc = p.wait()
            status = f'rc={rc},attempt={attempt + 1}'
        if not raw.exists():
            return 'pledgemem_graph', q, f'failed({status})'
        r = json.loads(raw.read_text())
        save_context('pledgemem_graph', q, r['context'], {'index': {k: v for k, v in r['index'].items() if k != 'jobs'},
                                                        'retrieval': r['retrieval'], 'retrieval_latency_ms': r['retrieval']['latency_ms'],
                                                        'index_elapsed_ms': r['index']['elapsed_ms']})
    if HALT.is_set():
        return 'pledgemem_graph', q, 'halted'
    s1 = dual_v2.build_context(q, WORK, WORK)[1]
    s2 = dual_v2p.build_context(q, WORK, WORK, WORK)[1]
    s3 = branch_strip.build(q, WORK)
    return 'pledgemem_dual_v2p', q, f'{status}|v2:{s1}|v2p:{s2}|bo:{s3}'


ARM_PROXY = 'http://127.0.0.1:3494'   # pledgemem-arm talks to the accounting proxy directly (never the replay proxy)
LAUNCH = threading.Lock()
QLOCK = threading.Lock()


def pg_conns():
    out = subprocess.run(['psql', os.environ['PLEDGEMEM_PG_TEST_DSN'], '-Atc', 'select count(*) from pg_stat_activity'],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 999


def quarantine(system, q, ts, why):
    """Ledger rows of (system, q) with ts <= cut belong to an abandoned attempt (reported, not counted)."""
    with QLOCK:
        p = WORK / 'quarantine.json'
        d = json.loads(p.read_text()) if p.exists() else {}
        d[f'{system}/{q}'] = max(ts, d.get(f'{system}/{q}', 0))
        p.write_text(json.dumps(d, indent=1) + '\n')
        with open(WORK / 'quarantine.log', 'a') as f:
            f.write(json.dumps({'ts': ts, 'key': f'{system}/{q}', 'why': why}) + '\n')


def pledgemem_v2(q):
    """contexts2: same frozen arm binary/flags; cross-process cap PAR['pledgemem_graph'] over ALL pledgemem-arm
    processes (adopts arms orphaned by the first driver); Dual = pinned build_context via replay_proxy."""
    import branch_stage
    import branch_strip
    import dual_v2
    import dual_v2p
    status = 'cached'
    if not ctx_path('pledgemem_graph', q).exists():
        raw = WORK / 'pledgemem-raw' / f'{q}.json'
        while running(f'[w]ork/heldout100/bin/pledgemem-arm .*-qid {q} '):
            status = 'adopted'
            time.sleep(10)
        for attempt in range(3):
            if raw.exists() or HALT.is_set():
                break
            with LAUNCH:
                while running(ARM_PATTERN) >= PAR['pledgemem_graph'] or free_ratio() < 0.15 or pg_conns() > int(os.environ.get('HO_PG_MAX', '80')):
                    time.sleep(5)
                p = subprocess.Popen([str(ARM_BIN), '-dsn', os.environ['PLEDGEMEM_PG_TEST_DSN'], '-data', str(CASES_DIR / f'{q}.json'),
                                      '-qid', q, '-proxy', ARM_PROXY, '-model', BASE_MODEL, '-budget', str(CONTEXT_BYTES), '-out', str(raw)],
                                     stdout=open(LOG / f'pledgemem_graph-{q}.log', 'a'), stderr=subprocess.STDOUT, cwd=HERE, env=env())
                time.sleep(float(os.environ.get('HO_LAUNCH_SPACING_S', '20')))  # let the new arm's PG conns show up before the next check
            rc = p.wait()
            status = f'rc={rc},attempt={attempt + 1}'
            if not raw.exists():
                quarantine('pledgemem_graph', q, time.time(), f'arm attempt {attempt + 1} rc={rc} wrote no output')
        if not raw.exists():
            return 'pledgemem_graph', q, f'failed({status})'
        r = json.loads(raw.read_text())
        save_context('pledgemem_graph', q, r['context'], {'index': {k: v for k, v in r['index'].items() if k != 'jobs'},
                                                        'retrieval': r['retrieval'], 'retrieval_latency_ms': r['retrieval']['latency_ms'],
                                                        'index_elapsed_ms': r['index']['elapsed_ms']})
    if HALT.is_set():
        return 'pledgemem_graph', q, 'halted'
    st = branch_stage.ensure_staged(q) if not ctx_path('pledgemem_dual_v2', q).exists() else 'real-v2-exists'
    s1 = dual_v2.build_context(q, WORK, WORK)[1]
    s2 = dual_v2p.build_context(q, WORK, WORK, WORK)[1]
    reuse = 'none'
    if not ctx_path('pledgemem_branch_only', q).exists():
        final_bo = branch_strip.strip(json.loads(ctx_path('pledgemem_dual_v2p', q).read_text()))
        staged = branch_stage.STAGE / 'contexts' / 'pledgemem_branch_only' / f'{q}.json'
        if staged.exists():
            if json.loads(staged.read_text())['context'] == final_bo:
                copied = []
                for rel in [Path('answers') / 'pledgemem_branch_only' / f'{q}.json'] + \
                           [Path('grades') / p / 'pledgemem_branch_only' / f'{q}.json' for p in ('pass1', 'pass2', 'pass3')]:
                    src, dst = branch_stage.STAGE / rel, WORK / rel
                    if src.exists() and not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst.with_name(dst.name + '.tmp'))
                        os.replace(dst.with_name(dst.name + '.tmp'), dst)
                        copied.append(str(rel.parent))
                reuse = f'identical:{",".join(copied) or "nothing-yet"}'
            else:
                reuse = 'MISMATCH(re-answered)'
    s3 = branch_strip.build(q, WORK)
    with QLOCK, open(WORK / 'finalize.jsonl', 'a') as f:
        f.write(json.dumps({'ts': time.time(), 'qid': q, 'diary': status, 'stage': st, 'v2': s1, 'v2p': s2, 'bo': s3, 'bo_reuse': reuse}) + '\n')
    return 'pledgemem_dual_v2p', q, f'{status}|stage:{st}|v2:{s1}|v2p:{s2}|bo:{s3}|reuse:{reuse}'


def contexts2(qs):
    from concurrent.futures import as_completed
    assert PROXY.endswith(':3491'), 'contexts2 must route Branch stages through replay_proxy.py'
    assert hashlib.sha256(ARM_BIN.read_bytes()).hexdigest() == ARM_SHA
    todo = [q for q in qs if not ctx_path('pledgemem_branch_only', q).exists()]
    with ThreadPoolExecutor(max(1, len(todo))) as ex:
        for f in as_completed([ex.submit(pledgemem_v2, q) for q in todo]):
            try:
                print(json.dumps(f.result()), flush=True)
            except Exception as e:
                print(json.dumps(['error', repr(e)[:300]]), flush=True)


def contexts(qs):
    ARM_BIN.parent.mkdir(parents=True, exist_ok=True)
    if not ARM_BIN.exists():
        shutil.copy2(HERE / 'work' / 'run' / 'bin' / 'pledgemem-arm', ARM_BIN)
    assert hashlib.sha256(ARM_BIN.read_bytes()).hexdigest() == ARM_SHA
    pools = {s: ThreadPoolExecutor(PAR[s]) for s in ('no_memory', 'flat_rag', 'topic_wiki')}
    dual_pool = ThreadPoolExecutor(PAR['pledgemem_graph'] + 2)
    futs = [dual_pool.submit(pledgemem_then_dual, q) for q in qs]
    futs += [pools[s].submit(python_arm, s, q) for s in pools for q in qs]
    for f in futs:
        try:
            print(json.dumps(f.result()), flush=True)
        except Exception as e:
            print(json.dumps(['error', repr(e)[:300]]), flush=True)


def answers(qs, workers=16):
    jobs = [(s, q) for s in ARMS for q in qs if ctx_path(s, q).exists() and not (WORK / 'answers' / s / f'{q}.json').exists()]
    with ThreadPoolExecutor(workers) as ex:
        for (s, q), rc in zip(jobs, ex.map(lambda j: run([sys.executable, 'answer.py', *j], LOG / 'answers.log'), jobs)):
            print(json.dumps(['answer', s, q, rc]), flush=True)


def grades(qs, workers=int(os.environ.get('HO_GRADE_WORKERS', '6'))):
    jobs = [(p, s, q) for p in ('pass1', 'pass2', 'pass3') for s in ARMS for q in qs
            if (WORK / 'answers' / s / f'{q}.json').exists() and not (WORK / 'grades' / p / s / f'{q}.json').exists()]
    with ThreadPoolExecutor(workers) as ex:
        for j, rc in zip(jobs, ex.map(lambda j: run([sys.executable, 'grade.py', *j], LOG / 'grades.log'), jobs)):
            print(json.dumps(['grade', *j, rc]), flush=True)


def main(stage):
    LOG.mkdir(parents=True, exist_ok=True)
    qs = qids()
    threading.Thread(target=monitor, daemon=True).start()
    if stage in ('contexts', 'all'):
        contexts(qs)
    if stage == 'contexts2':
        contexts2(qs)
    if stage in ('answers', 'all') and not HALT.is_set():
        answers(qs)
    if stage in ('grades', 'all') and not HALT.is_set():
        grades(qs)
    HALT.set()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
