"""Build a portable three-arm memory replay. Python stdlib, SQLite FTS5."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ARMS = ('plain', 'pledgemem', 'sqlite')
SYSTEM = ('Answer using only the supplied records. Return one JSON object with value '
          '(the exact requested field including units) and cite (its evidence ID). '
          'For insufficient evidence return {"value":"unknown","cite":null}. '
          'Use day to resolve revisions of the same subject, field and condition.')


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def build_layers(history):
    nodes, heads = [], {}
    for event in sorted(history, key=lambda e: e['day']):
        key = tuple(event[k] for k in ('subject', 'field', 'condition'))
        body = {k: event[k] for k in ('id', 'subject', 'field', 'value', 'day', 'condition')}
        pin = 'M-' + digest(event)[:12]
        nodes.append({'pin': pin, 'body': body, 'source_digest': digest(event),
                      'replaces': heads.get(key, {}).get('anchor')})
        heads[key] = {**body, 'anchor': pin}
    return nodes, list(heads.values())


def create_index(db, table, records, tokenize=None):
    # Table identifiers are internal constants. Only the search text is indexed.
    option = f", tokenize='{tokenize}'" if tokenize else ''
    db.execute(f'CREATE VIRTUAL TABLE {table} USING fts5(body UNINDEXED, terms{option})')
    db.executemany(f'INSERT INTO {table} VALUES (?, ?)',
                   [(encode(r), ' '.join(f'{k} {v}' for k, v in r.items())) for r in records])


def archive(path, events):
    if path and path.exists():
        db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        existing = [json.loads(row[0]) for row in db.execute('SELECT body FROM raw ORDER BY rowid')]
        if existing != events:
            db.close()
            raise ValueError('Archive content differs from fixture. Select a fresh --archive path.')
        return db
    db = sqlite3.connect(path or ':memory:')
    with db:
        db.execute('BEGIN')
        create_index(db, 'raw', events)
    return db


def ranked(db, table, question, k):
    stop = set('what is the for which does use of a in during s'.split())
    terms = sorted(set(re.findall(r'[a-z0-9]+', question.lower())) - stop)
    if not terms:
        return []
    query = ' OR '.join(f'"{term}"' for term in terms)
    rows = db.execute(f'SELECT body FROM {table} WHERE {table} MATCH ? ORDER BY rank, rowid DESC LIMIT ?',
                      (query, k))
    return [json.loads(row[0]) for row in rows]


def pack(current, candidates, budget):
    context, dropped = list(current), []
    limit = len(encode(current).encode()) + budget
    for row in candidates:
        if len(encode(context + [row]).encode()) <= limit:
            context.append(row)
        else:
            dropped.append(row['id'])
    return context, dropped


def answer_with_pi(binary, model, directory, question, context, expected, evidence, supported):
    prompt = encode({'question': question, 'records': context})
    command = [binary, '-p', '--no-session', '--no-tools', '--no-extensions', '--no-skills',
               '--no-context-files', '--no-prompt-templates', '--model', model,
               '--system-prompt', SYSTEM, '--', prompt]
    start = time.monotonic()
    try:
        result = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'correct': None}
    elapsed = round((time.monotonic() - start) * 1000)
    if result.returncode:
        return {'status': f'pi exit {result.returncode}', 'correct': None, 'ms': elapsed}
    try:
        parsed = json.loads(result.stdout)
        if not isinstance(parsed, dict) or not {'value', 'cite'} <= parsed.keys():
            raise ValueError()
    except ValueError:
        return {'status': 'invalid JSON answer', 'correct': False, 'ms': elapsed, 'raw': result.stdout[:2000]}
    correct = parsed['value'] == expected and parsed['cite'] == evidence and supported is not False
    return {'status': 'answered', 'output': parsed, 'correct': correct, 'ms': elapsed}


def run(args, fixture, directory):
    events = fixture['events']
    by_id = {e['id']: e for e in events}
    if len(events) != len(by_id):
        raise ValueError('Evidence IDs must be unique')
    history = [e for e in events if e['session'] != 'current']
    current = [e for e in events if e['session'] == 'current']
    nodes, diary = build_layers(history)
    binary, version = None, None
    if args.model:
        binary = shutil.which(args.pi)
        if not binary:
            raise ValueError('Pi executable unavailable')
        binary = str(Path(binary).resolve())
        version = subprocess.check_output([binary, '--version'], text=True, timeout=15).strip()
    report = {'schema': 'memory-lab/1', 'suite': fixture['suite'], 'fixtureHash': digest(fixture),
              'budget': args.budget, 'k': args.k, 'model': args.model, 'piVersion': version,
              'sqliteVersion': sqlite3.sqlite_version, 'events': events, 'memory': nodes,
              'diary': diary, 'cases': []}
    with closing(archive(args.archive, history)) as raw, closing(sqlite3.connect(':memory:')) as docs:
        create_index(docs, 'diary', diary)
        for case in fixture['cases']:
            evidence, key = case['evidence'], case['key']
            expected = by_id[evidence][key] if evidence else 'unknown'
            results = {}
            for arm in ARMS:
                candidates = []
                if arm != 'plain':
                    db, table = (raw, 'raw') if arm == 'sqlite' else (docs, 'diary')
                    candidates = ranked(db, table, case['question'], args.k)
                context, dropped = pack(current, candidates, args.budget)
                supported = any(r['id'] == evidence and r.get(key) == expected for r in context) if evidence else None
                results[arm] = {'context': context, 'ranked': [r['id'] for r in candidates], 'dropped': dropped,
                                'bytes': len(encode(context).encode()), 'supported': supported, 'answer': None}
                if binary:
                    results[arm]['answer'] = answer_with_pi(binary, args.model, directory, case['question'],
                                                             context, expected, evidence, supported)
            report['cases'].append({**case, 'expected': expected, 'arms': results})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=HERE / 'fixture.json')
    parser.add_argument('--archive', type=Path, help='Create once or read existing fixture SQLite archive read-only')
    parser.add_argument('--budget', type=int, default=720, help='Maximum added serialized bytes beyond the shared current transcript')
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--model', help='Enable real Pi calls with this provider/model')
    parser.add_argument('--pi', default='pi')
    parser.add_argument('--out', type=Path, default=HERE.parent / 'lab.html')
    parser.add_argument('--json', type=Path, help='Also write machine-readable results')
    args = parser.parse_args()
    if min(args.budget, args.k) < 1:
        parser.error('budget and k must be positive')
    with tempfile.TemporaryDirectory() as directory:
        report = run(args, json.loads(args.fixture.read_text()), directory)
    data = encode(report)
    template = (HERE / 'view.html').read_text()
    args.out.write_text(template.replace('<!-- LAB_DATA -->', data.replace('<', '\\u003c')))
    if args.json:
        args.json.write_text(data + '\n')
    print(args.out.resolve())


if __name__ == '__main__':
    main()
