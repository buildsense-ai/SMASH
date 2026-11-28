"""Matched-budget Flat RAG baseline on the full LoCoMo original suite (n=1,986).

Usage: flat_rag.py index|retrieve|answer|grade [--workers N] [--limit N]

Matched to locomo-full-02: same pinned LoCoMo checkout, same Pi 1.5.2 harness and LME system prompt as the
Plain/Diary/Obelisk arms, same answer model, same instruction, same upstream category-specific F1 scorer.
Retrieval is the LongMemEval flat_rag recipe: dated rounds split into <=2000-char chunks, embedded with
openrouter/qwen/qwen3-embedding-8b, cosine top-k packed greedily into a 16,384-byte context, chronological order.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import numpy

root = Path(__file__).resolve().parent
INDEX = root.parent / 'locomo-flat-rag/index'  # chunk embeddings reused read-only
runs = root.parent
frozen = runs / 'locomo-full-02'
rt = root / 'recovery'
sys.path[:0] = [str(root / 'lab'), str(rt / 'plus/data')]
from agent_bench import invoke
from build_conv import analyze_conversation
from locomo_bench import ORIGINAL
from locomo_grade import scorer
from run import encode

CHUNK_CHARS = 2000
CONTEXT_BYTES = 8192  # matched to the locomo-full-02 8 KiB main-session budget (LAB_BYTES=8192)
EMBED_MODEL = 'openrouter/qwen/qwen3-embedding-8b'
INSTRUCTION = 'Give the shortest supported answer. If unsupported, answer No information available.'
cfg = json.loads((root / 'config.json').read_text())  # model = deepseek/deepseek-flash (see config substitution)
provider = json.loads((Path.home() / '.pi/agent/models.json').read_text())['providers'][cfg['provider']]
ledger_lock = threading.Lock()


def atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def ledger(**row):
    row['utc'] = datetime.now(timezone.utc).isoformat()
    with ledger_lock, (root / 'ledger.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def conversations():
    path = rt / 'original/data/locomo10.json'
    raw = path.read_bytes()
    import subprocess
    pinned = subprocess.check_output(['git', '-C', rt / 'original', 'show', f'{ORIGINAL}:data/locomo10.json'])
    assert raw == pinned, 'LoCoMo data differs from the pinned revision'
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def tasks():
    data, _ = conversations()
    out = []
    for c in data:
        for i, qa in enumerate(c['qa']):
            out.append((f'original-{c["sample_id"]}-{i}', c['sample_id'], qa))
    return out


def embed(texts, stage, key, batch=64):
    vectors = []
    for start in range(0, len(texts), batch):
        body = json.dumps({'model': EMBED_MODEL, 'input': texts[start:start + batch], 'encoding_format': 'float'}).encode()
        for attempt in range(5):
            try:
                request = urllib.request.Request(provider['baseUrl'] + '/embeddings', data=body, headers={
                    'Authorization': 'Bearer ' + provider['apiKey'], 'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    env = json.load(response)
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                code = getattr(exc, 'code', None)
                ledger(stage=stage, key=key, model=EMBED_MODEL, status=code or repr(exc)[:120], attempt=attempt)
                if code not in (None, 429, 500, 502, 503, 504) or attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        rows = sorted(env['data'], key=lambda d: d['index'])
        assert len(rows) == len(texts[start:start + batch])
        usage = env.get('usage') or {}
        ledger(stage=stage, key=key, model=EMBED_MODEL, returnedModel=env.get('model'), status=200, items=len(rows),
               promptTokens=usage.get('prompt_tokens'), totalTokens=usage.get('total_tokens'), costUSD=usage.get('cost'))
        vectors += [r['embedding'] for r in rows]
    matrix = numpy.asarray(vectors, dtype=numpy.float32)
    return matrix / numpy.linalg.norm(matrix, axis=1, keepdims=True)


def chunk(conv):
    """LongMemEval flat_rag chunking: one round = a speaker-A turn plus following turns; <=2000-char pieces, dated."""
    a, _, sessions, dates = analyze_conversation(conv['conversation'])
    chunks = []
    for idx, (date, turns) in enumerate(zip(dates, sessions, strict=True)):
        stamp = date.strftime('%Y-%m-%d %H:%M')
        rounds, current = [], []
        for turn in turns:
            if turn['speaker'] == a and current:
                rounds.append(current)
                current = []
            current.append(turn)
        if current:
            rounds.append(current)
        for rnd in rounds:
            lines = []
            for turn in rnd:  # same message rendering as the Pi adapter (speaker names + image captions)
                line = f"{turn['speaker']}: {turn['text']}"
                if turn.get('blip_caption'):
                    line += ' [Shared image: ' + turn['blip_caption'] + ']'
                lines.append(line)
            text = '\n'.join(lines)
            for i in range(0, len(text), CHUNK_CHARS):
                chunks.append({'session': idx + 1, 'date': date.isoformat(), 'dia': [t['dia_id'] for t in rnd],
                               'text': f'[session {stamp}] ' + text[i:i + CHUNK_CHARS]})
    return chunks


def pack(order, chunks):
    """Admit whole chunks by similarity rank while the joined context fits; then restore chronological order."""
    chosen, used = [], 0
    for i in order:
        size = len(chunks[i]['text'].encode()) + 1
        if used + size <= CONTEXT_BYTES:
            chosen.append(int(i))
            used += size
    chosen.sort()
    context = '\n'.join(chunks[i]['text'] for i in chosen)
    assert len(context.encode()) <= CONTEXT_BYTES
    return context, chosen


def index(_args):
    raise SystemExit('Chunk embeddings are reused read-only from ' + str(INDEX))


def _unused_index(_args):
    data, sha = conversations()
    for c in data:
        dest = root / 'index' / f'{c["sample_id"]}.npz'
        if dest.exists():
            continue
        chunks = chunk(c)
        vectors = embed([x['text'] for x in chunks], 'index', c['sample_id'])
        numpy.savez(dest, vectors=vectors)
        atomic(root / 'index' / f'{c["sample_id"]}.json', chunks)
        print(c['sample_id'], len(chunks), 'chunks', flush=True)
    atomic(root / 'index' / 'manifest.json', {'locomo10SHA256': sha, 'original': ORIGINAL, 'embedModel': EMBED_MODEL,
                                               'chunkChars': CHUNK_CHARS, 'contextBytes': CONTEXT_BYTES})


def retrieve(_args):
    all_tasks = tasks()
    pending = [t for t in all_tasks if not (root / 'contexts' / f'{t[0]}.json').exists()]
    if not pending:
        return
    # Question vectors were not persisted by locomo-flat-rag; embed the questions once and keep them.
    qfile = root / 'question-vectors.npz'
    if qfile.exists():
        saved = numpy.load(qfile)
        assert list(saved['tasks']) == [t[0] for t in all_tasks]
        queries = saved['vectors'][[k for k, t in enumerate(all_tasks) if t in pending]]
    else:
        assert len(pending) == len(all_tasks)
        queries = embed([qa['question'] for _, _, qa in pending], 'retrieve', 'questions')
        numpy.savez(qfile, tasks=numpy.array([t[0] for t in all_tasks]), vectors=queries)
    cache = {}
    for (task, conv, qa), q in zip(pending, queries, strict=True):
        if conv not in cache:
            cache[conv] = (numpy.load(INDEX / f'{conv}.npz')['vectors'],
                           json.loads((INDEX / f'{conv}.json').read_text()))
        vectors, chunks = cache[conv]
        scores = vectors @ q
        order = numpy.argsort(-scores, kind='stable')
        context, chosen = pack(order, chunks)
        delivered = sorted({d for i in chosen for d in chunks[i]['dia']})
        evidence = {p.strip() for e in qa.get('evidence', []) for p in e.split(';') if p.strip()}
        atomic(root / 'contexts' / f'{task}.json', dict(task=task, context=context, contextBytes=len(context.encode()),
               chunks=chosen, k=len(chosen), totalChunks=len(chunks), topScore=float(scores[order[0]]),
               evidence=sorted(evidence), evidenceDelivered=sorted(evidence & set(delivered))))
    print('contexts', len(list((root / 'contexts').glob('*.json'))), flush=True)


def answer(args):
    lock = (root / 'answer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(PI_CODING_AGENT_DIR=str(root / 'config'), LAB_THINKING=cfg['thinking'])
    pi_args = SimpleNamespace(model=cfg['model'], provider=cfg['provider'], version=cfg['pi'], lme=True, obelisk='',
                              pi=str(rt / 'pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js'))
    todo = [t for t in tasks() if not (root / 'predictions' / f'{t[0]}.json').exists()][:args.limit]

    def run(task):
        name, _, qa = task
        prompt = {'question': qa['question'], 'instruction': INSTRUCTION}
        frozen_prompt = json.loads((frozen / 'predictions' / f'{name}-plain.json').read_text())['prompt']
        assert prompt == frozen_prompt, f'{name}: prompt differs from locomo-full-02'
        context = json.loads((root / 'contexts' / f'{name}.json').read_text())['context']
        text = encode(prompt) + '\n\nRetrieved historical records:\n' + context
        for attempt in range(1, args.attempts + 1):
            with tempfile.TemporaryDirectory() as cwd:
                row = invoke(pi_args.pi, pi_args, 'plain', text, cwd, root / 'index')
            usage = row.get('usage') or {}
            ledger(stage='answer', key=name, model=cfg['model'], status=row['status'], attempt=attempt,
                   returnedModel=row.get('model'), inputTokens=usage.get('input'), outputTokens=usage.get('output'),
                   cacheReadTokens=usage.get('cacheRead'), totalTokens=row.get('tokens'), ms=row['ms'])
            if row['status'] == 'answered':
                break
            time.sleep(10 * attempt)
        row.update(task=name, arm='flat_rag', prompt=prompt, attempts=attempt)
        atomic(root / 'predictions' / f'{name}.json', row)
        return name, row['status']

    with ThreadPoolExecutor(max_workers=min(16, args.workers)) as pool:
        futures = [pool.submit(run, t) for t in todo]
        for n, f in enumerate(as_completed(futures), 1):
            try:
                name, status = f.result()
                if status != 'answered' or n % 50 == 0:
                    print(n, '/', len(todo), name, status, flush=True)
            except Exception as exc:
                print('failed', type(exc).__name__, str(exc)[:300], flush=True)


def upstream(path, names, revision):
    """Load named top-level functions/assignments from a pinned upstream file (no side-effecting imports)."""
    import ast, subprocess
    repo = rt / ('plus' if revision != ORIGINAL else 'original')
    source = subprocess.check_output(['git', '-C', repo, 'show', f'{revision}:{path}'], text=True)
    tree = ast.parse(source)
    keep = lambda n: (isinstance(n, ast.FunctionDef) and n.name in names) or \
        (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in names for t in n.targets))
    tree.body = [n for n in tree.body if keep(n)]
    import re
    ns = {'re': re, 'json': json}
    exec(compile(tree, path, 'exec'), ns)
    return ns


def grade(_args):
    """Primary metric: the exact upstream F1 scorer used for locomo-full-02 Table 2."""
    score = scorer(rt / 'original')
    for name, _, qa in tasks():
        row = json.loads((root / 'predictions' / f'{name}.json').read_text())
        result = dict(task=name, arm='flat_rag', category=qa['category'], status=row['status'], tokens=row.get('tokens'),
                      score=score(qa, row['text']) if row['status'] == 'answered' else 0.0)
        atomic(root / 'grades' / f'{name}.json', result)
    print('graded', len(list((root / 'grades').glob('*.json'))), flush=True)


def judge(args):
    """Secondary metric: upstream LoCoMo-Plus llm_as_judge (per-category prompts, correct=1/partial=.5/wrong=0)."""
    from locomo_bench import PLUS
    tpl = upstream('evaluation_framework/task_eval/prompt.py', {'PROMPT_TEMPLATES'}, PLUS)['PROMPT_TEMPLATES']
    fx = upstream('evaluation_framework/task_eval/llm_as_judge.py',
                  {'LABEL_TO_SCORE', 'get_judge_prompt', 'label_to_score', '_parse_judge_response'}, PLUS)
    fx['PROMPT_TEMPLATES'] = tpl
    ux = upstream('data/unified_input.py', {'LOCOMO_CATEGORY_NAMES', '_parse_evidence_list', '_evidence_to_text'}, PLUS)
    data, _ = conversations()
    convs = {c['sample_id']: c['conversation'] for c in data}
    model = cfg['judge']
    out = root / 'judge'
    out.mkdir(exist_ok=True)

    def run(task):
        name, conv, qa = task
        dest = out / f'{name}.json'
        if dest.exists():
            return name, 'cached'
        row = json.loads((root / 'predictions' / f'{name}.json').read_text())
        category = ux['LOCOMO_CATEGORY_NAMES'].get(qa['category'], f"category_{qa['category']}")
        evidence = ux['_evidence_to_text'](convs[conv], ux['_parse_evidence_list'](qa.get('evidence') or []))
        prompt = fx['get_judge_prompt'](category, evidence, row['text'], str(qa.get('answer', '') or ''))
        body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.0,
                           'max_tokens': 512}).encode()
        for attempt in range(1, 6):
            try:
                request = urllib.request.Request(provider['baseUrl'] + '/chat/completions', data=body, headers={
                    'Authorization': 'Bearer ' + provider['apiKey'], 'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    env = json.load(response)
                raw = env['choices'][0]['message'].get('content') or ''
                label, reason = fx['_parse_judge_response'](raw)
                if label.strip().lower() not in fx['LABEL_TO_SCORE']:
                    raise ValueError('unparsed judge label: ' + raw[:120])
                break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                code = getattr(exc, 'code', None)
                ledger(stage='judge', key=name, model=model, status=code or repr(exc)[:160], attempt=attempt)
                if code in (400, 401, 402, 403) or attempt == 5:
                    raise
                time.sleep(5 * attempt)
        usage = env.get('usage') or {}
        ledger(stage='judge', key=name, model=model, returnedModel=env.get('model'), status=200, attempt=attempt,
               inputTokens=usage.get('prompt_tokens'), outputTokens=usage.get('completion_tokens'),
               totalTokens=usage.get('total_tokens'), costUSD=usage.get('cost'))
        score = fx['label_to_score'](label) if row['status'] == 'answered' else 0.0
        atomic(dest, dict(task=name, category=qa['category'], categoryName=category, model=model, returnedModel=env.get('model'),
                          label=label, reason=reason, score=score, raw=raw))
        return name, label

    todo = tasks()[:args.limit]
    with ThreadPoolExecutor(max_workers=min(16, args.workers)) as pool:
        futures = [pool.submit(run, t) for t in todo]
        for n, f in enumerate(as_completed(futures), 1):
            try:
                name, label = f.result()
                if n % 200 == 0:
                    print('judged', n, '/', len(todo), flush=True)
            except Exception as exc:
                print('judge failed', type(exc).__name__, str(exc)[:300], flush=True)
    print('judged', len(list(out.glob('*.json'))), flush=True)


if __name__ == '__main__':
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', ORT_NUM_THREADS='1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('index', 'retrieve', 'answer', 'grade', 'judge'))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--attempts', type=int, default=3)
    args = parser.parse_args()
    globals()[args.stage](args)
