"""v9 stage 1: strip links -> LLM edge authoring (deepseek/deepseek-flash, T=0) -> deterministic
schema/quote/order/acyclicity validation -> independent Verifier pass -> authored edge sets.

usage: python3 strip_and_author.py [dry|author|verify|all]    # proxy must run on 3496
  dry    : build stripped payloads + messages only, no network; prints audit
  author : run + cache author calls
  verify : run + cache verifier calls (needs authored edges)
  all    : author then verify then write authored_edges_{s48,u12}.json + per_prompt_authored.jsonl

Every call goes through the accounting proxy on port 3496 (FAILURE-MODES.md G4); cached by
messages sha256 under work/calls/auth/ (F5). No gold ever enters a prompt (F2/F3 guards in
common_v9.leak_audit run on every scenario before any call).
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import common_v9 as C

FB = C.FB
PROXY = os.environ.get('V9_PROXY', 'http://127.0.0.1:3496')
assert PROXY.rstrip('/').endswith(':3496'), 'G4: dedicated port 3496 only'
WORKERS = max(4, min(6, int(os.environ.get('V9_WORKERS', '5'))))
AUTHOR_MAX_TOKENS = 8192
VERIFIER_MAX_TOKENS = 8192
HALT = threading.Event()
LOCK = threading.Lock()


class Halt(Exception):
    pass


def post(system, qid, stage, endpoint, body, attempts=4):
    if HALT.is_set():
        raise Halt('halted')
    assert body['model'] == C.AUTHOR_MODEL and 'gemini' not in body['model'].lower(), 'F4/G3'
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system}/{qid}/{stage}/v1{endpoint}'
    last = None
    for i in range(attempts):
        with LOCK:
            spent = C.ledger_usd()
        if spent >= C.SPEND_GUARD:
            HALT.set()
            raise Halt(f'G4 spend guard ${spent:.4f}')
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


def call_path(fixture, sid, stage):
    return C.WORK / 'calls' / 'auth' / fixture / f'{sid}.{stage}.json'


def chat(fixture, sid, stage, messages, max_tokens):
    p = call_path(fixture, sid, stage)
    msha = C.msgs_sha(messages)
    if p.exists():
        rec = json.loads(p.read_text())
        assert rec['messages_sha256'] == msha, f'F5: prompt changed for cached {p}'
        return rec
    body = {'model': C.AUTHOR_MODEL, 'temperature': 0, 'seed': 0, 'max_tokens': max_tokens, 'messages': messages,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': 'none'}
    env, latency, tries = post('edge_author', f'{fixture}-{sid}', stage, '/chat/completions', body)
    msg = env['choices'][0]['message']
    rec = {'model': C.AUTHOR_MODEL, 'upstream_model': env.get('model'), 'fixture': fixture, 'sid': sid, 'stage': stage,
           'messages_sha256': msha, 'messages': messages, 'content': msg.get('content') or '',
           'finish_reason': env['choices'][0].get('finish_reason'), 'usage': env.get('usage'),
           'latency_ms': latency, 'attempts': tries,
           'prompt_bytes': sum(len(x['content'].encode()) for x in messages)}
    C.atomic_write(p, json.dumps(rec, indent=1))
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


# ---------------------------------------------------------------- prepare
def prepare():
    """Returns {fixture: {'fxd':.., 'scenarios':.., 'recs':{sid:recs}, 'audit':{sid:audit}}}."""
    out = {}
    for name, loader in (('s48', C.load_frozen_fixture), ('u12', C.load_unseen_fixture)):
        fxd = loader()
        recs, audit = {}, {}
        for sc in fxd['scenarios']:
            r = C.strip_scenario(sc)
            audit[sc['id']] = C.leak_audit(sc, r)
            recs[sc['id']] = r
        out[name] = {'fxd': fxd, 'recs': recs, 'audit': audit}
    return out


def dry(prep):
    for name, d in prep.items():
        n_bytes = sum(len(a['payload'].encode()) for a in d['audit'].values())
        print(json.dumps({'fixture': name, 'scenarios': len(d['recs']),
                          'records': sum(len(r) for r in d['recs'].values()),
                          'total_payload_bytes': n_bytes,
                          'max_payload_bytes': max(len(a['payload'].encode()) for a in d['audit'].values())}))
        sid = d['fxd']['scenarios'][0]['id']
        msgs = C.author_messages(d['recs'][sid])
        print('--- sample author user head ---')
        print(msgs[1]['content'][:600])


# ---------------------------------------------------------------- author pass
def author_pass(prep):
    jobs = []
    for name, d in prep.items():
        for sc in d['fxd']['scenarios']:
            jobs.append((chat, name, sc['id'], 'author', C.author_messages(d['recs'][sc['id']]), AUTHOR_MAX_TOKENS))
    return pool(jobs)[1]


def authored(prep, sid_map_fixture):
    """Validated author edges per scenario. Returns {sid: {'edges':..,'dropped':..,'parse_error':..,'finish':..}}."""
    name = sid_map_fixture
    d = prep[name]
    res = {}
    for sc in d['fxd']['scenarios']:
        rec = json.loads(call_path(name, sc['id'], 'author').read_text())
        raw, perr = C.parse_author_edges(rec['content'])
        if raw is None:
            res[sc['id']] = {'edges': [], 'dropped': {'parse_error': 1}, 'parse_error': perr,
                             'finish_reason': rec['finish_reason'], 'n_proposed': 0}
            continue
        edges, dropped = C.validate_edges(d['recs'][sc['id']], raw)
        res[sc['id']] = {'edges': edges, 'dropped': dropped, 'parse_error': None,
                         'finish_reason': rec['finish_reason'], 'n_proposed': len(raw)}
    return res


# ---------------------------------------------------------------- verifier pass
def verifier_pass(prep):
    jobs = []
    for name, d in prep.items():
        au = authored(prep, name)
        for sc in d['fxd']['scenarios']:
            edges = au[sc['id']]['edges']
            if not edges:
                continue
            jobs.append((chat, name, sc['id'], 'verify', C.verifier_messages(d['recs'][sc['id']], edges), VERIFIER_MAX_TOKENS))
    return pool(jobs)[1]


def verified_edges(prep):
    """author_plus_verifier edge sets: only edges with explicit 'accept' survive (A6)."""
    res = {}
    for name, d in prep.items():
        au = authored(prep, name)
        res[name] = {}
        for sc in d['fxd']['scenarios']:
            edges = au[sc['id']]['edges']
            recs = {'author_only': [dict(e) for e in edges], 'verifier': None}
            if edges:
                rec = json.loads(call_path(name, sc['id'], 'verify').read_text())
                vs, verr = C.parse_verdicts(rec['content'], len(edges))
                kept = [e for e, v in zip(edges, vs) if v == 'accept']
                n_rej = sum(v == 'reject' for v in vs)
                n_nov = sum(v is None for v in vs)
                recs.update({'author_plus_verifier': kept, 'verifier': {'verdicts': vs, 'parse_error': verr,
                             'finish_reason': rec['finish_reason'], 'rejected': n_rej, 'no_verdict_dropped': n_nov}})
            else:
                recs['author_plus_verifier'] = []
            res[name][sc['id']] = recs
    return res


# ---------------------------------------------------------------- outputs
def write_outputs(prep):
    ver = verified_edges(prep)
    for name, d in prep.items():
        out = {'contract': 'edge-authoring-e2e/1', 'fixture': name, 'author_model': C.AUTHOR_MODEL,
               'author_prompt_sha256': C.sha(C.AUTHOR_SYSTEM), 'verifier_prompt_sha256': C.sha(C.VERIFIER_SYSTEM),
               'scenarios': {}}
        au = authored(prep, name)
        for sc in d['fxd']['scenarios']:
            v = ver[name][sc['id']]
            out['scenarios'][sc['id']] = {
                'author_only': v['author_only'], 'author_plus_verifier': v['author_plus_verifier'],
                'n_proposed': au[sc['id']]['n_proposed'], 'dropped': au[sc['id']]['dropped'],
                'parse_error': au[sc['id']]['parse_error'], 'verifier': v['verifier'],
                'stripped_sha256': d['audit'][sc['id']]['payload_sha256']}
        C.atomic_write(C.HERE / f'authored_edges_{name}.json', json.dumps(out, indent=1, sort_keys=True) + '\n')
    # per_prompt ledger lines: every raw author/verifier output, re-gradable offline
    lines = []
    for name, d in prep.items():
        for sc in d['fxd']['scenarios']:
            for stage in ('author', 'verify'):
                p = call_path(name, sc['id'], stage)
                if not p.exists():
                    continue
                rec = json.loads(p.read_text())
                lines.append({'kind': 'authoring', 'fixture': name, 'id': sc['id'], 'stage': stage,
                              'model': rec['model'], 'upstream_model': rec['upstream_model'],
                              'finish_reason': rec['finish_reason'], 'usage': rec['usage'],
                              'latency_ms': rec['latency_ms'], 'attempts': rec['attempts'],
                              'prompt_bytes': rec['prompt_bytes'], 'messages_sha256': rec['messages_sha256'],
                              'system_prompt_sha256': C.sha(rec['messages'][0]['content']),
                              'stripped_sha256': d['audit'][sc['id']]['payload_sha256'],
                              'raw_output': rec['content'], 'messages': rec['messages']})
    C.atomic_write(C.HERE / 'per_prompt_authored.jsonl',
                   ''.join(json.dumps(x, sort_keys=True) + '\n' for x in lines))
    return ver


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    prep = prepare()
    if what == 'dry':
        dry(prep)
        sys.exit(0)
    errs = []
    if what in ('author', 'all'):
        errs += author_pass(prep)
        print(json.dumps(['author done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
    if what in ('verify', 'all') and not errs:
        errs += verifier_pass(prep)
        print(json.dumps(['verify done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
    if not errs:
        write_outputs(prep)
        print(json.dumps({'outputs': 'authored_edges_s48.json, authored_edges_u12.json, per_prompt_authored.jsonl',
                          'usd': round(C.ledger_usd(), 6)}))
    sys.exit(1 if errs or HALT.is_set() else 0)
