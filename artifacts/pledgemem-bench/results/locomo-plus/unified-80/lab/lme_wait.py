"""Run LongMemEval questions concurrently with a live, version-specific memory build."""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WaitTimeout
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time

from agent_bench import ARMS, invoke
from lme_memory import build_graph
from lme_prepare import author, save
from obelisk_memory import cli
from run import encode

CORPUS = Path('obelisk/.pi/agent/sessions/--longmemeval--')


def inventory(directory):
    result = {}
    for file in directory.glob('*.jsonl'):
        data = file.read_bytes()
        session = json.loads(data.split(b'\n', 1)[0])['id']
        if session in result:
            raise ValueError('Duplicate native session ID')
        result[session] = (hashlib.sha256(data).hexdigest(), file.name)
    return result


def cut_id(files):
    return hashlib.sha256(encode({key: value[0] for key, value in files.items()}).encode()).hexdigest()


def publish(args, backend, state, prefix_notes, appended, expected, start):
    began = time.monotonic()
    tokens = 0
    if backend == 'pledgemem':
        delta = author(args, appended)
        if delta['status'] != 'stop':
            raise RuntimeError(f"Author did not complete: {delta['status']}")
        tokens = delta['tokens']
        database = build_graph(state, prefix_notes + [delta])
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
            indexed = {r[0] for r in db.execute('SELECT DISTINCT session FROM execution')}
    else:
        result = cli(args.obelisk, state/'obelisk', '--build')
        database = state/'obelisk/index/obelisk.sqlite'
        if not result.get('ok') or database.resolve() != Path(result['db']).resolve():
            raise RuntimeError('Obelisk did not publish the expected database')
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
            indexed = {r[0].split(':')[1] for r in db.execute('SELECT id FROM sessions')}
    actual = inventory(state/CORPUS)
    if indexed != expected.keys() or actual != expected:
        raise RuntimeError('Published session inventory does not match requested cut')
    now = time.monotonic()
    return {'cut': cut_id(actual), 'readyMs': round((now-start)*1000),
            'buildMs': round((now-began)*1000), 'authorTokens': tokens}


def answer(args, arm, offset, start, future, required, state, question):
    arrival = start + offset
    time.sleep(max(0, arrival-time.monotonic()))
    # Arrival is scheduled relative to the durable append. Scheduler delay counts too.
    row = {'arm': arm, 'offsetSeconds': offset, 'requiredCut': required if future else None,
           'servedCut': None, 'answerMs': 0, 'calls': [], 'text': '', 'tokens': 0}
    try:
        if future:
            deadline = arrival + args.wait_cap
            receipt = future.result(timeout=max(0, deadline-time.monotonic()))
            if receipt['readyMs'] > round((deadline-start)*1000):
                raise WaitTimeout()
            if receipt['cut'] != required:
                raise RuntimeError('Wrong publication receipt')
            row['servedCut'] = receipt['cut']
        row['waitMs'] = round((time.monotonic()-arrival)*1000)
        with tempfile.TemporaryDirectory() as cwd:
            result = invoke(args.pi, args, arm, encode(question), cwd, state)
        row.update(result, answerMs=result['ms'])
    except WaitTimeout:
        row.update(status='memory_pending', waitMs=round((time.monotonic()-arrival)*1000),
                   userMessage='Memory is still updating. Please try again shortly.')
    except Exception as exc:
        row['status'] = 'build_failed' if future and row['servedCut'] is None else 'runtime_error'
        row.update(errorType=type(exc).__name__, userMessage='The query did not complete.')
        row.setdefault('waitMs', round((time.monotonic()-arrival)*1000))
    row['totalMs'] = round((time.monotonic()-arrival)*1000)
    row['within30s'] = row['status']=='answered' and row['totalMs'] <= 30000
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pi', default='pi'); parser.add_argument('--obelisk', default='obelisk')
    parser.add_argument('--wait-cap', type=float, default=90, help='Maximum seconds to await publication')
    parser.add_argument('--offsets', nargs='+', type=int, default=[0, 5])
    args = parser.parse_args()
    if args.wait_cap < 0 or min(args.offsets)<0 or len(set(args.offsets)) != len(args.offsets):
        parser.error('Supply nonnegative wait and distinct nonnegative offsets')
    args.pi = str(Path(shutil.which(args.pi)).resolve()); args.obelisk = str(Path(shutil.which(args.obelisk)).resolve())
    root, out = args.work.resolve(), args.out.resolve()
    manifest = json.loads((root/'manifest.json').read_text()); question = json.loads((root/'question.json').read_text())
    for binary, ver in ((args.pi, manifest['pi']), (args.obelisk,manifest['obelisk'])):
        if subprocess.check_output([binary,'--version'], text=True).strip() != ver:
            parser.error('Prepared corpus and runtime versions differ')
    args.provider, args.model, args.lme = manifest['provider'], manifest['model'], True
    prefix, final = root/'prefix', root/'final'
    before, after = inventory(prefix/CORPUS), inventory(final/CORPUS)
    if not before.items() <= after.items() or len(after)!=len(before)+1:
        parser.error('Expected one native session appended to the prepared corpus')
    added, = after.keys()-before.keys()
    target = cut_id(after)
    prefix_notes = json.loads((prefix/'notes.json').read_text())
    out.mkdir(exist_ok=False, parents=True)
    report = {'protocol':'live-wait-v1','case':manifest['case'],'type':manifest['type'],'question':question,
              'pi':manifest['pi'],'obelisk':manifest['obelisk'],'model':args.model,'datasetRevision':manifest['datasetRevision'],
              'priorSessions':len(before),'requiredSessions':len(after),'requiredCut':target,'priorCut':cut_id(before),
              'offsets':args.offsets,'waitCapSeconds':args.wait_cap,'softSloSeconds':30,'runs':[],'publications':{}}
    with tempfile.TemporaryDirectory() as directory:
        state = Path(directory)
        shutil.copytree(prefix/'obelisk', state/'obelisk')
        appended = state/CORPUS/after[added][1]
        shutil.copyfile(final/CORPUS/appended.name, appended)
        if inventory(state/CORPUS)!=after:
            raise RuntimeError('Wrong staged corpus')
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as builds, ThreadPoolExecutor(max_workers=len(ARMS)*len(args.offsets)) as readers:
            publications = {backend:builds.submit(publish,args,backend,state,prefix_notes,appended,after,start)
                            for backend in ('pledgemem','obelisk')}
            jobs = [readers.submit(answer,args,arm,offset,start,
                                   None if arm=='plain' else publications['obelisk' if arm=='obelisk' else 'pledgemem'],
                                   target,state,question) for offset in args.offsets for arm in ARMS]
            for job in jobs:
                row = job.result()
                save(out/f"t{row['offsetSeconds']}-{row['arm']}.json", row)
                report['runs'].append({k:v for k,v in row.items() if k not in ('calls',)})
            for backend, future in publications.items():
                try:
                    report['publications'][backend] = future.result()
                except Exception as exc:
                    report['publications'][backend] = {'errorType':type(exc).__name__}
    save(out/'summary.json', report)
    print(out/'summary.json')


if __name__ == '__main__': main()
