"""AgentAction-Bench live driver. All calls go through the unmodified accounting proxy on port 3491.

Each (model, arm, scenario, stage) prompt is sent once and cached under work/calls/ (L4); retries only on
transport/5xx/429 (G5); any 401/402/403 halts (G4). gated_dual reuses gated_branch's identical selection
response (L7). Writes only under work/ (G1).
usage: python3 run.py smoke | select | act1 | dual | act2 | all     [AB_MODELS=m1,m2] [AB_WORKERS=5]
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import bench as B

PROXY = os.environ.get('AB_PROXY', 'http://127.0.0.1:3491')
assert PROXY.rstrip('/').endswith(':3491'), 'L9: dedicated port 3491 only'
WORKERS = min(6, int(os.environ.get('AB_WORKERS', '5')))
MODELS = [m for m in os.environ.get('AB_MODELS', 'm1,m2').split(',') if m]
HALT = threading.Event()
LEDGER_CAP = 900


class Halt(Exception):
    pass


def ledger_rows():
    p = B.WORK / 'ledger.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def post(system, qid, stage, body, attempts=4):
    if HALT.is_set():
        raise Halt('halted')
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system}/{qid}/{stage}/v1/chat/completions'
    last = None
    for i in range(attempts):
        if len(ledger_rows()) >= LEDGER_CAP:
            HALT.set()
            raise Halt('L8 ledger cap')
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


def call_path(m, arm, sid, stage):
    return B.WORK / 'calls' / m / arm / f'{sid}.{stage}.json'


def chat(m, arm, sid, stage, messages):
    """Cached single-shot call. Returns the cached record."""
    p = call_path(m, arm, sid, stage)
    msha = B.sha256_bytes(json.dumps(messages, sort_keys=True).encode())
    if p.exists():
        rec = json.loads(p.read_text())
        assert rec['messages_sha256'] == msha, f'prompt changed for cached {p}'
        return rec
    body = {'model': B.MODELS[m], 'temperature': 0, 'seed': 0, 'max_tokens': B.MAX_TOKENS, 'messages': messages,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': B.REASONING_EFFORT}
    env, latency, tries = post(arm, f'{m}-{sid}', stage, body)
    msg = env['choices'][0]['message']
    rec = {'model': B.MODELS[m], 'upstream_model': env.get('model'), 'arm': arm, 'sid': sid, 'stage': stage, 'messages_sha256': msha,
           'content': msg.get('content') or '', 'finish_reason': env['choices'][0].get('finish_reason'), 'usage': env.get('usage'),
           'latency_ms': latency, 'attempts': tries, 'prompt_bytes': sum(len(x['content'].encode()) for x in messages)}
    B.atomic_write(p, json.dumps(rec, indent=1))
    return rec


def pool(jobs):
    out, errors = [], []
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(j[0], *j[1:]) for j in jobs]
        for f in futs:
            try:
                out.append(f.result())
            except Halt as e:
                errors.append(f'HALT {e}')
            except Exception as e:
                errors.append(repr(e))
    if errors:
        print(json.dumps({'errors': errors[:10], 'n_errors': len(errors)}), flush=True)
    return out, errors


def load():
    fx = B.load_fixture()
    prepared = json.loads((B.WORK / 'prepared.json').read_text())
    assert prepared['fixture_sha256'] == B.sha256_bytes(B.FIXTURE.read_bytes()), 'prepared.json is stale; rerun prepare.py'
    return fx, prepared


def smoke(fx, prepared):
    sc = fx['scenarios'][0]
    for m in MODELS:
        msgs = B.act_messages(sc, fx['tools'][sc['domain']], prepared['scenarios'][sc['id']]['contexts']['flat_bm25'])
        rec = chat(m, 'smoke', sc['id'], 'act', msgs)
        print(json.dumps({'model': m, 'upstream': rec['upstream_model'], 'finish': rec['finish_reason'], 'usage': rec['usage'],
                          'latency_ms': rec['latency_ms'], 'content': rec['content'][:600]}), flush=True)


def select_all(fx, prepared):
    jobs = []
    for m in MODELS:
        for sc in fx['scenarios']:
            ctx = prepared['scenarios'][sc['id']]['contexts']['gated_raw']
            jobs.append((chat, m, 'gated_branch', sc['id'], 'select', B.select_messages(sc, fx['tools'][sc['domain']], ctx)))
    return pool(jobs)


def act_jobs(fx, prepared, arms, contexts=None):
    jobs = []
    for m in MODELS:
        for sc in fx['scenarios']:
            for arm in arms:
                ctx = (contexts or {}).get((m, arm, sc['id'])) or prepared['scenarios'][sc['id']]['contexts'][arm]
                jobs.append((chat, m, arm, sc['id'], 'act', B.act_messages(sc, fx['tools'][sc['domain']], ctx)))
    return jobs


def branch_inputs(fx, prepared, m, sc):
    rec = json.loads(call_path(m, 'gated_branch', sc['id'], 'select').read_text())
    cand = prepared['scenarios'][sc['id']]['meta']['gated_raw']['rows']
    sel, fu, rej, err = B.parse_selection(rec['content'], cand)
    follow = B.follow_up_rows(sc, fu, set(sel))
    return sel, fu, follow, rej, err


def build_branch_and_dual(fx, prepared):
    """gated_branch contexts + gated_dual contexts (Go helper re-admits closure under the reduced budget)."""
    exe = B.helper_binary()
    contexts, meta = {}, {}
    pre = {'scenarios': []}
    stash = {}
    for m in MODELS:
        for sc in fx['scenarios']:
            sel, fu, follow, rej, err = branch_inputs(fx, prepared, m, sc)
            p = prepared['scenarios'][sc['id']]
            ctx, bm = B.ctx_gated_branch(sc, p['gate_notice'], sel, follow)
            contexts[(m, 'gated_branch', sc['id'])] = ctx
            meta[(m, 'gated_branch', sc['id'])] = {**bm, 'follow_up': fu, 'rejected_ids': rej, 'parse_error': err}
            stash[(m, sc['id'])] = (sel, follow)
            # pass 1: closure at the worst-case reduced budget, to dedupe Branch rows against it
            _, _, _, window, _ = B.scenario_view(sc)
            pre['scenarios'].append(B.helper_scenario({**sc, 'id': f"{m}:{sc['id']}"},
                                                      [{'name': 'b1', 'hits': window, 'budget': B.CONTEXT_BYTES - len(B.H_CLOSURE) - B.BRANCH_DUAL_CAP - 1}], []))
    out1, _ = B.run_helper(pre, exe)
    fin = {'scenarios': []}
    blocks = {}
    for m in MODELS:
        for sc in fx['scenarios']:
            sel, follow = stash[(m, sc['id'])]
            c1 = set(out1[f"{m}:{sc['id']}"]['deliveries']['b1']['closure_nids'])
            block, rows = B.dual_branch_block(sc, sel, follow, c1)
            blocks[(m, sc['id'])] = (block, rows)
            _, _, _, window, _ = B.scenario_view(sc)
            fin['scenarios'].append(B.helper_scenario({**sc, 'id': f"{m}:{sc['id']}"},
                                                      [{'name': 'dual', 'hits': window, 'budget': B.CONTEXT_BYTES - len(B.H_CLOSURE) - len(block.encode())}], []))
    out2, h2 = B.run_helper(fin, exe)
    for m in MODELS:
        for sc in fx['scenarios']:
            o = out2[f"{m}:{sc['id']}"]
            d = o['deliveries']['dual']
            block, rows = blocks[(m, sc['id'])]
            ctx = B.H_CLOSURE + d['payload'] + block
            assert len(ctx.encode()) <= B.CONTEXT_BYTES, (m, sc['id'], len(ctx.encode()))
            eid2nid = {v: k for k, v in o['entry_ids'].items()}
            _, edges, _ = B.parse_a2_payload(d['payload'], eid2nid) if d['payload'] else ([], set(), [])
            contexts[(m, 'gated_dual', sc['id'])] = ctx
            meta[(m, 'gated_dual', sc['id'])] = {'outcome': d['outcome'], 'closure_nids': d['closure_nids'], 'withheld_seeds': d['withheld_seeds'],
                                                 'branch_rows': rows, 'explicit_edges': sorted(map(list, edges)), 'graph_sha256': d.get('graph_sha256')}
    B.atomic_write(B.WORK / 'branch_dual_contexts.json', json.dumps(
        {'helper_stdout_sha256': h2, 'contexts': {'|'.join(k): v for k, v in contexts.items()}, 'meta': {'|'.join(k): v for k, v in meta.items()}},
        indent=1, sort_keys=True))
    return contexts


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    fx, prepared = load()
    if what == 'smoke':
        smoke(fx, prepared)
        sys.exit(0)
    errs = []
    if what in ('select', 'all'):
        errs += select_all(fx, prepared)[1]
        print(json.dumps(['select done', len(errs)]), flush=True)
    if what in ('act1', 'all'):
        errs += pool(act_jobs(fx, prepared, ('flat_bm25', 'gated_raw', 'closure_app2')))[1]
        print(json.dumps(['act1 done', len(errs)]), flush=True)
    if what in ('dual', 'act2', 'all') and not HALT.is_set():
        ctxs = build_branch_and_dual(fx, prepared)
        if what in ('act2', 'all'):
            errs += pool(act_jobs(fx, prepared, ('gated_branch', 'gated_dual'), ctxs))[1]
            print(json.dumps(['act2 done', len(errs)]), flush=True)
    print(json.dumps({'errors': len(errs), 'halted': HALT.is_set(), 'ledger_rows': len(ledger_rows())}))
    sys.exit(1 if errs or HALT.is_set() else 0)
