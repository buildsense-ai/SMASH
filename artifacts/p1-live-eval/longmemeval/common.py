"""Shared, frozen settings for every LongMemEval condition (pre-registered)."""
import json
import os
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data' / 'longmemeval_s_cleaned.json'
CASES_DIR = HERE / 'data' / 'cases'
SUBSET = HERE / 'subset.json'
WORK = Path(os.environ.get('LME_WORK', HERE / 'work' / 'run'))
PROXY = os.environ.get('LME_PROXY', 'http://127.0.0.1:3499')

BASE_MODEL = 'deepseek/deepseek-flash'            # indexing + answering, every system
EMBED_MODEL = 'openrouter/qwen/qwen3-embedding-8b'  # every embedding-based system
JUDGE_MODEL = 'openrouter/qwen/qwen4-max'           # third family; grading only
CONTEXT_BYTES = 16384                               # retrieved-memory budget, every system
ANSWER_MAX_TOKENS = 4096                            # same answer output cap, every system
SYSTEMS = ('no_memory', 'flat_rag', 'topic_wiki', 'mem0', 'pledgemem_graph')

_cases = None


def cases():
    global _cases
    if _cases is None:
        _cases = {c['question_id']: c for c in json.load(open(DATA))}
    return _cases


def load_case(qid):
    """Load one question (~500 KB shard) without parsing the 277 MB monolith."""
    shard = CASES_DIR / f'{qid}.json'
    if shard.exists():
        return json.loads(shard.read_text())
    return cases()[qid]


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def subset_ids():
    return [q['question_id'] for q in json.load(open(SUBSET))['questions']]


def base_url(system, qid, stage):
    return f'{PROXY}/t/{system}/{qid}/{stage}/v1'


def post(system, qid, stage, endpoint, body, timeout=600, attempts=4):
    """POST through the accounting proxy; retries only transport/5xx/429."""
    data = json.dumps(body).encode()
    last = None
    for i in range(attempts):
        req = urllib.request.Request(base_url(system, qid, stage) + endpoint, data=data, method='POST',
                                     headers={'content-type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code}: {e.read()[:300]!r}'
            if e.code not in (429, 500, 502, 503, 504, 599):
                break
        except Exception as e:
            last = repr(e)
        time.sleep(5 * (i + 1))
    raise RuntimeError(last)


def chat(system, qid, stage, messages, max_tokens, json_mode=True, model=BASE_MODEL):
    body = {'model': model, 'temperature': 0, 'seed': 0, 'max_tokens': max_tokens, 'messages': messages}
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    env = post(system, qid, stage, '/chat/completions', body)
    return env['choices'][0]['message'].get('content') or '', env.get('usage')


def embed(system, qid, stage, texts, batch=64):
    out = []
    for i in range(0, len(texts), batch):
        env = post(system, qid, stage, '/embeddings', {'model': EMBED_MODEL, 'input': texts[i:i + batch], 'encoding_format': 'float'})
        rows = sorted(env['data'], key=lambda d: d['index'])
        assert len(rows) == len(texts[i:i + batch])
        out += [r['embedding'] for r in rows]
    return out


def session_date(raw):
    return datetime.strptime(raw, '%Y/%m/%d (%a) %H:%M')


def sessions(case):
    """[(index, datetime, turns)] in chronological order (stable on ties)."""
    rows = [(i, session_date(d), s) for i, (d, s) in enumerate(zip(case['haystack_dates'], case['haystack_sessions'], strict=True))]
    return sorted(rows, key=lambda r: (r[1], r[0]))


def pack(items, budget=CONTEXT_BYTES):
    """items: [(score_order_key, sort_key, text)] already in priority order.
    Admit whole items greedily by priority while the joined context fits."""
    chosen, used = [], 0
    for prio, sort_key, text in items:
        size = len(text.encode()) + 1
        if used + size <= budget:
            chosen.append((sort_key, text))
            used += size
    chosen.sort(key=lambda x: x[0])
    ctx = '\n'.join(t for _, t in chosen)
    assert len(ctx.encode()) <= budget
    return ctx, len(chosen)


def save_context(system, qid, context, meta):
    d = WORK / 'contexts' / system
    assert len(context.encode()) <= CONTEXT_BYTES, f'{system}/{qid} context over budget'
    atomic_write_text(d / f'{qid}.json', json.dumps({'question_id': qid, 'system': system, 'context': context,
                                                     'context_bytes': len(context.encode()), **meta}, ensure_ascii=False, indent=1))
