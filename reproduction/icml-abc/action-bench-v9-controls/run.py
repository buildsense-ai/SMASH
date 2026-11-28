"""v9 controls live driver. Every call goes through the unmodified accounting proxy on port 3495
(FAILURE-MODES.md G4/L3). Each (model, arm, scenario, stage) prompt is sent once and cached under
work/calls/ keyed by messages sha256; retries only on transport/5xx/429; 401/402/403 halts;
no new call once v9 ledger spend >= $2.30 (G5).

Arm 1 (strong_raw_rag_withheld_notice) is byte-identical to v8 strong_raw_rag (prepare.py asserts);
its cells reuse v8 outputs — live only for pre-registered deviations. Arm 2
(strong_raw_rag_inline_edges) runs live on all 48+12 scenarios x 2 models.

usage: python3 run.py smoke | embed | act | all      [V9_WORKERS=5]
"""
import array
import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import common as C

FB = C.FB
V8C = C.V8C
PROXY = os.environ.get('V9_PROXY', 'http://127.0.0.1:3495')
assert PROXY.rstrip('/').endswith(':3495'), 'L3: dedicated port 3495 only'
WORKERS = max(4, min(6, int(os.environ.get('V9_WORKERS', '5'))))
RUN_MODELS = [m for m in os.environ.get('V9_MODELS', 'm1,m2').split(',') if m in C.MODELS]
HALT = threading.Event()
LOCK = threading.Lock()


class Halt(Exception):
    pass


def post(system, qid, stage, endpoint, body, attempts=4):
    if HALT.is_set():
        raise Halt('halted')
    assert body['model'] in C.ALLOWED_MODELS and 'gemini' not in body['model'].lower(), 'G3'
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system}/{qid}/{stage}/v1{endpoint}'
    last = None
    for i in range(attempts):
        with LOCK:
            spent = C.ledger_usd()
        if spent >= C.SPEND_GUARD:
            HALT.set()
            raise Halt(f'G5 spend guard ${spent:.4f}')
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
    return C.WORK / 'calls' / m / arm / f'{sid}.{stage}.json'


def chat(m, arm, sid, stage, messages):
    p = call_path(m, arm, sid, stage)
    msha = C.msgs_sha(messages)
    if p.exists():
        rec = json.loads(p.read_text())
        assert rec['messages_sha256'] == msha, f'prompt changed for cached {p}'
        return rec
    body = {'model': C.MODELS[m], 'temperature': 0, 'seed': 0, 'max_tokens': FB.MAX_TOKENS, 'messages': messages,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': FB.REASONING_EFFORT}
    env, latency, tries = post(arm, f'{m}-{sid}', stage, '/chat/completions', body)
    msg = env['choices'][0]['message']
    rec = {'model': C.MODELS[m], 'upstream_model': env.get('model'), 'arm': arm, 'sid': sid, 'stage': stage, 'messages_sha256': msha,
           'content': msg.get('content') or '', 'finish_reason': env['choices'][0].get('finish_reason'), 'usage': env.get('usage'),
           'latency_ms': latency, 'attempts': tries, 'prompt_bytes': sum(len(x['content'].encode()) for x in messages)}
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


# ---------------------------------------------------------------- data
def load():
    fx, ux = C.load_fixtures()
    prepared = json.loads((C.WORK / 'prepared_v9.json').read_text())
    assert prepared['frozen_fixture_sha256'] == C.sha((C.FROZEN / 'scenarios_48.json').read_bytes()), 'F1'
    assert prepared['unseen_fixture_sha256'] == C.sha(C.UNSEEN.read_bytes()), 'U5'
    return fx, ux, prepared


def acquire_lock():
    p = C.WORK / 'run.lock'
    if p.exists():
        pid = int(p.read_text().strip())
        try:
            os.kill(pid, 0)
            raise SystemExit(f'L3: another v9 run.py is alive (pid {pid})')
        except (ProcessLookupError, PermissionError):
            pass
    C.atomic_write(p, str(os.getpid()))


# ---------------------------------------------------------------- embeddings
def embed_scenario(fixture, sc):
    """v8 cache is read-only; embed via 3495 only for a miss, into v9/work/emb/ (L4)."""
    if C.emb_path_v8(fixture, sc['id']).exists() or C.emb_path(fixture, sc['id']).exists():
        C.load_emb(fixture, sc)   # verifies text shas
        return
    texts = [C.EMBED_INSTRUCT + sc['request']] + [n['text'] for n in sc['nodes']]
    vecs = []
    for i in range(0, len(texts), 64):
        env, _, _ = post('embed', f'{fixture}-{sc["id"]}', f'b{i // 64}', '/embeddings',
                         {'model': C.EMBED_MODEL, 'input': texts[i:i + 64], 'encoding_format': 'float'})
        rows = sorted(env['data'], key=lambda d: d['index'])
        assert len(rows) == len(texts[i:i + 64])
        vecs += [r['embedding'] for r in rows]
    enc = lambda v: base64.b64encode(array.array('d', v).tobytes()).decode()
    rec = {'query_sha256': C.sha(texts[0]), 'vectors': {'query': enc(vecs[0]), **{n['nid']: enc(v) for n, v in zip(sc['nodes'], vecs[1:])}},
           'text_sha256': {n['nid']: C.sha(n['text']) for n in sc['nodes']}, 'dim': len(vecs[0])}
    C.atomic_write(C.emb_path(fixture, sc['id']), json.dumps(rec))


def embed_all(fx, ux):
    jobs = [(embed_scenario, 's48', sc) for sc in fx['scenarios']] + [(embed_scenario, 'u12', sc) for sc in ux['scenarios']]
    return pool(jobs)


# ---------------------------------------------------------------- rerank resolution (shared by both arms)
def rerank_record(fxd, fixture, m, sc, cands):
    """Return the rerank call record. v8 cache read-only when its messages sha matches (A5);
    otherwise live on 3495, cached in v9."""
    rmsgs = V8C.rerank_messages(sc, fxd['tools'][sc['domain']], cands)
    rp8 = C.V8 / 'work' / 'calls' / m / 'strong_raw_rag' / f'{sc["id"]}.rerank.json'
    if rp8.exists():
        rec = json.loads(rp8.read_text())
        assert rec['messages_sha256'] == C.msgs_sha(rmsgs), ('A5', m, sc['id'])
        return rec, 'v8'
    rec = chat(m, 'srr_rerank', sc['id'], 'rerank', rmsgs)
    return rec, 'live'


def reranked_ids(fxd, fixture, m, sc, cands):
    rec, src = rerank_record(fxd, fixture, m, sc, cands)
    rer, rej, err = V8C.parse_rerank(rec['content'], cands)
    return (rer if rer else []), src   # S2: empty -> dense order


# ---------------------------------------------------------------- stages
def smoke(fx):
    sc = fx['scenarios'][0]
    ctx = FB.H_GATED + ''.join(FB.row(n) for n in sc['nodes'][:10])
    for m in RUN_MODELS:
        rec = chat(m, 'smoke', sc['id'], 'act', FB.act_messages(sc, fx['tools'][sc['domain']], ctx))
        print(json.dumps({'model': m, 'upstream': rec['upstream_model'], 'finish': rec['finish_reason'],
                          'content': rec['content'][:200]}), flush=True)
    env, _, _ = post('smoke', 'embed', 'smoke', '/embeddings',
                     {'model': C.EMBED_MODEL, 'input': ['smoke test'], 'encoding_format': 'float'})
    print(json.dumps({'embed_model': env.get('model'), 'dim': len(env['data'][0]['embedding'])}), flush=True)


def act_stage(fx, ux, prepared, exe):
    jobs = []
    nm = {}
    for fixture, fxd, scs in (('s48', fx, fx['scenarios']), ('u12', ux, ux['scenarios'])):
        nm[fixture] = C.srr_notice_map(fixture, scs, exe)
        for sc in scs:
            sid = sc['id']
            ranked, cands, ww, notice = nm[fixture][sid]
            for m in RUN_MODELS:
                key = f'{fixture}|{m}|{sid}'
                # shared rerank (v8 cache or one live call)
                msgs = V8C.rerank_messages(sc, fxd['tools'][sc['domain']], cands)
                rp8 = C.V8 / 'work' / 'calls' / m / 'strong_raw_rag' / f'{sid}.rerank.json'
                if not rp8.exists():
                    jobs.append((chat, m, 'srr_rerank', sid, 'rerank', msgs))
    errs = pool(jobs)[1]
    if errs:
        return errs
    # rebuild contexts exactly as prepare.py did and assert sha agreement (A1/A6)
    jobs = []
    live_arm1 = []
    for fixture, fxd, scs in (('s48', fx, fx['scenarios']), ('u12', ux, ux['scenarios'])):
        for sc in scs:
            sid = sc['id']
            ranked, cands, ww, notice = nm[fixture][sid]
            for m in RUN_MODELS:
                key = f'{fixture}|{m}|{sid}'
                rer, _ = reranked_ids(fxd, fixture, m, sc, cands)
                ctx1, _ = C.srr_context(sc, nm[fixture][sid], rer)
                assert C.sha(ctx1) == prepared['arms'][C.ARM_WN][key]['ctx_sha256'], ('determinism', key)
                ctx2, _ = C.ctx_srr_inline_edges(sc, ranked, rer, notice)
                assert C.sha(ctx2) == prepared['arms'][C.ARM_IE][key]['ctx_sha256'], ('determinism', key)
                if not prepared['arms'][C.ARM_WN][key]['matches_v8_srr']:
                    live_arm1.append((chat, m, C.ARM_WN, sid, 'act', FB.act_messages(sc, fxd['tools'][sc['domain']], ctx1)))
                jobs.append((chat, m, C.ARM_IE, sid, 'act', FB.act_messages(sc, fxd['tools'][sc['domain']], ctx2)))
    errs = pool(live_arm1)[1]
    if errs:
        return errs
    return pool(jobs)[1]


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    acquire_lock()
    try:
        fx, ux, prepared = load()
        exe = C.helper_binary()
        errs = []
        if what == 'smoke':
            smoke(fx)
        if what in ('embed', 'all'):
            errs += embed_all(fx, ux)[1]
            print(json.dumps(['embed done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
        if what in ('act', 'all') and not errs:
            errs += act_stage(fx, ux, prepared, exe)
            print(json.dumps(['act done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
        print(json.dumps({'errors': len(errs), 'halted': HALT.is_set(), 'ledger_rows': len(C.ledger_rows()),
                          'usd': round(C.ledger_usd(), 6)}))
        sys.exit(1 if errs or HALT.is_set() else 0)
    finally:
        lp = C.WORK / 'run.lock'
        if lp.exists():
            lp.unlink()
