"""v11 revision-form live driver (v10 run.py with this directory's fixtures). Every call goes through the unmodified accounting proxy (longmemeval/proxy_hdr.py)
on port 3498 with its ledger at <work>/ledger.jsonl. One call per (model, arm, cell), cached by messages sha256;
retries only on transport/429/5xx; 401/402/403 halts; spend guard from the ledger (FAILURE-MODES.md I5, I6, L1-L4).
usage: python3 run.py smoke | all        [V11_MODELS=m1,m2] [V11_WORKERS=5] [V11_WORK=work|work-stub]
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import form as G

B = G.B
PROXY = os.environ.get('V11_PROXY', 'http://127.0.0.1:3498')
assert PROXY.rstrip('/').endswith(':3498'), 'L1: dedicated port 3498 only'
WORKERS = max(1, min(6, int(os.environ.get('V11_WORKERS', '5'))))
RUN_MODELS = [m for m in os.environ.get('V11_MODELS', 'm1,m2').split(',') if m in G.MODELS]
HALT = threading.Event()
LOCK = threading.Lock()


class Halt(Exception):
    pass


def post(system, qid, body, attempts=4):
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system}/{qid}/act/v1/chat/completions'
    last = None
    for i in range(attempts):
        if HALT.is_set():
            raise Halt('halted')
        with LOCK:
            spent = G.ledger_usd()
        if spent >= G.SPEND_GUARD:
            HALT.set()
            raise Halt(f'I6 spend guard ${spent:.4f}')
        req = urllib.request.Request(url, data=data, method='POST', headers={'content-type': 'application/json'})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read()), round((time.monotonic() - t0) * 1000, 1), i + 1
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code}: {e.read()[:300]!r}'
            if e.code in (401, 402, 403):
                HALT.set()
                raise Halt(last)
            if e.code not in (429, 500, 502, 503, 504, 599):
                raise RuntimeError(last)
        except Exception as e:
            last = repr(e)
        time.sleep(5 * (i + 1))
    raise RuntimeError(last)


def chat(prepared, m, arm, cell_key):
    p = G.call_path(m, arm, cell_key)
    messages = G.messages_for(prepared, cell_key, arm)
    msha = G.sha(json.dumps(messages, sort_keys=True))
    if p.exists():
        rec = json.loads(p.read_text())
        assert rec['messages_sha256'] == msha, f'I5: prompt changed for cached {p}'
        return rec
    body = {'model': G.MODELS[m], 'temperature': 0, 'seed': 0, 'max_tokens': B.MAX_TOKENS, 'messages': messages,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': B.REASONING_EFFORT}
    env, latency, tries = post(arm, f"{m}-{cell_key.replace('|', '_')}", body)
    up = str(env.get('model') or '')
    if up.startswith('stub') != G.STUB:   # I7
        HALT.set()
        raise Halt(f'I7: upstream {up!r} does not match work directory {G.WORK.name!r}')
    msg = env['choices'][0]['message']
    rec = {'model': G.MODELS[m], 'upstream_model': env.get('model'), 'arm': arm, 'cell': cell_key, 'messages_sha256': msha,
           'content': msg.get('content') or '', 'finish_reason': env['choices'][0].get('finish_reason'), 'usage': env.get('usage'),
           'latency_ms': latency, 'attempts': tries, 'prompt_bytes': sum(len(x['content'].encode()) for x in messages)}
    G.atomic_write(p, json.dumps(rec, indent=1))
    return rec


def jobs(prepared, smoke=False):
    out = []
    cells = prepared['cells']
    for key in sorted(cells, key=lambda k: (cells[k]['sid'], cells[k]['variant'])):   # L4: variants and models interleaved by scenario
        for m in RUN_MODELS:
            for arm in G.ARMS:
                out.append((m, arm, key))
    if smoke:   # one new cell per model, arm and new variant
        seen, keep = set(), []
        for m, arm, key in out:
            v = cells[key]['variant']
            if v != 'e' and (m, arm, v) not in seen:
                seen.add((m, arm, v))
                keep.append((m, arm, key))
        out = keep
    return out


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    assert what in ('smoke', 'all')
    prepared = G.load_prepared()
    js = jobs(prepared, smoke=what == 'smoke')
    errors, done = [], 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(chat, prepared, *j) for j in js]
        for j, f in zip(js, futs):
            try:
                rec = f.result()
                done += 1
                if what == 'smoke':
                    print(json.dumps({'job': j, 'upstream': rec['upstream_model'], 'finish': rec['finish_reason'], 'usage': rec['usage'],
                                      'latency_ms': rec['latency_ms'], 'content': rec['content'][:300]}), flush=True)
            except Halt as e:
                errors.append(f'HALT {e}')
            except Exception as e:
                errors.append(f'{j}: {e!r}')
    print(json.dumps({'mode': what, 'jobs': len(js), 'done': done, 'errors': errors[:8], 'n_errors': len(errors), 'halted': HALT.is_set(),
                      'ledger_rows': len(G.ledger_rows()), 'usd': round(G.ledger_usd(), 4), 'work': G.WORK.name}))
    sys.exit(1 if errors or HALT.is_set() else 0)
