"""v8 live driver. Every call goes through the unmodified accounting proxy on port 3494 (FAILURE-MODES.md G4/L4).

Each (model, arm, scenario, stage) prompt is sent once and cached under work/calls/ keyed by messages sha256;
retries only on transport/5xx/429; 401/402/403 halts; no new call once ledger spend >= $1.60 (G5).
usage: python3 run.py smoke | embed | srr48 | cad48 | unseen | all      [V8_WORKERS=5]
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
PROXY = os.environ.get('V8_PROXY', 'http://127.0.0.1:3494')
assert PROXY.rstrip('/').endswith(':3494'), 'L4: dedicated port 3494 only'
WORKERS = max(4, min(6, int(os.environ.get('V8_WORKERS', '5'))))
RUN_MODELS = [m for m in os.environ.get('V8_MODELS', 'm1,m2').split(',') if m in C.MODELS]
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
    fx = C.load_frozen_fixture()
    ux = json.loads(C.UNSEEN.read_text())
    prepared = json.loads((C.WORK / 'prepared_v8.json').read_text())
    assert prepared['unseen_fixture_sha256'] == C.sha(C.UNSEEN.read_bytes()), 'U5: unseen fixture changed since prepare'
    assert prepared['frozen_fixture_sha256'] == C.sha((C.FROZEN / 'scenarios_48.json').read_bytes()), 'F1'
    return fx, ux, prepared


# ---------------------------------------------------------------- embeddings (S5: cache once per text)
def emb_path(fixture, sid):
    return C.WORK / 'emb' / fixture / f'{sid}.json'


def embed_scenario(fixture, sc):
    p = emb_path(fixture, sc['id'])
    if p.exists():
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
    C.atomic_write(p, json.dumps(rec))


def load_emb(fixture, sc):
    rec = json.loads(emb_path(fixture, sc['id']).read_text())
    assert rec['query_sha256'] == C.sha(C.EMBED_INSTRUCT + sc['request'])
    assert all(rec['text_sha256'][n['nid']] == C.sha(n['text']) for n in sc['nodes'])
    dec = lambda s: array.array('d', base64.b64decode(s)).tolist()
    return {k: dec(v) for k, v in rec['vectors'].items()}


def embed_all(fx, ux):
    jobs = [(embed_scenario, 's48', sc) for sc in fx['scenarios']] + [(embed_scenario, 'u12', sc) for sc in ux['scenarios']]
    return pool(jobs)


# ---------------------------------------------------------------- Strong Raw-RAG
def srr_notice_map(fixture, scs, exe):
    """Go withheld-reasons/1 notices for non-readable rows inside the all-rows dense top-24 (identifiers only)."""
    payload, meta = {'scenarios': []}, {}
    for sc in scs:
        ranked = C.dense_rank(sc, load_emb(fixture, sc))
        cands, ww = C.srr_candidates(sc, ranked)
        meta[sc['id']] = (ranked, cands, ww)
        payload['scenarios'].append(FB.helper_scenario(sc, [], [{'name': 'srr', 'nids': ww}]))
    out, _ = C.run_helper(payload, exe)
    return {sid: (*meta[sid], out[sid]['notices'].get('srr', '')) for sid in meta}


def srr_rerank_jobs(fixture, fxd, scs, nm):
    jobs = []
    for m in RUN_MODELS:
        for sc in scs:
            ranked, cands, ww, notice = nm[sc['id']]
            jobs.append((chat, m, 'strong_raw_rag', sc['id'], 'rerank', C.rerank_messages(sc, fxd['tools'][sc['domain']], cands)))
    return jobs


def srr_context(m, sc, nm):
    ranked, cands, ww, notice = nm[sc['id']]
    rec = json.loads(call_path(m, 'strong_raw_rag', sc['id'], 'rerank').read_text())
    rer, rej, err = C.parse_rerank(rec['content'], cands)
    if not rer:
        rer = []   # S2 fallback: dense order
    ctx, meta = C.ctx_strong_raw_rag(sc, ranked, rer, notice)
    return ctx, {**meta, 'rerank_rejected': rej, 'rerank_error': err, 'candidates': cands, 'withheld_window': ww}


def act_job(fxd, m, arm, sc, ctx):
    return (chat, m, arm, sc['id'], 'act', FB.act_messages(sc, fxd['tools'][sc['domain']], ctx))


# ---------------------------------------------------------------- closure_aware_dual / gated_dual
def ca_select_jobs(fxd, scs, prepared_base, models_sids):
    jobs = []
    for m, sc in models_sids:
        cav = C.ca_visible(sc)
        cctx, _ = C.ctx_gated_raw_ca(sc, prepared_base[sc['id']]['gate_notice'], cav)
        jobs.append((chat, m, 'closure_aware_dual', sc['id'], 'select', FB.select_messages(sc, fxd['tools'][sc['domain']], cctx)))
    return jobs


def ca_dual_contexts(scs_cells, prepared_base, exe):
    items = []
    for m, sc in scs_cells:
        cav = C.ca_visible(sc)
        cctx, cm = C.ctx_gated_raw_ca(sc, prepared_base[sc['id']]['gate_notice'], cav)
        rec = json.loads(call_path(m, 'closure_aware_dual', sc['id'], 'select').read_text())
        sel, fu, rej, err = FB.parse_selection(rec['content'], cm['rows'])
        follow = C.follow_up_rows_ca(sc, fu, set(sel), cav)
        assert all(x in cav for x in sel + follow), 'R2: closure-withheld row reached the Branch pool'
        items.append((f'{m}:{sc["id"]}', sc, sel, follow))
    return C.dual_contexts(items, exe)[0]


def gd_dual_contexts(scs_cells, prepared_base, exe):
    items = []
    for m, sc in scs_cells:
        rec = json.loads(call_path(m, 'gated_dual', sc['id'], 'select').read_text())
        sel, fu, rej, err = FB.parse_selection(rec['content'], prepared_base[sc['id']]['meta']['gated_raw']['rows'])
        follow = FB.follow_up_rows(sc, fu, set(sel))
        items.append((f'{m}:{sc["id"]}', sc, sel, follow))
    return C.dual_contexts(items, exe)[0]


# ---------------------------------------------------------------- stages
def smoke(fx, prepared):
    sc = fx['scenarios'][0]
    for m in RUN_MODELS:
        msgs = FB.act_messages(sc, fx['tools'][sc['domain']], prepared['base48'][sc['id']]['contexts']['flat_bm25'])
        rec = chat(m, 'smoke', sc['id'], 'act', msgs)
        print(json.dumps({'model': m, 'upstream': rec['upstream_model'], 'finish': rec['finish_reason'], 'usage': rec['usage'],
                          'content': rec['content'][:300]}), flush=True)
    env, _, _ = post('smoke', 'embed', 'smoke', '/embeddings', {'model': C.EMBED_MODEL, 'input': ['smoke test'], 'encoding_format': 'float'})
    print(json.dumps({'embed_model': env.get('model'), 'dim': len(env['data'][0]['embedding']), 'usage': env.get('usage')}), flush=True)


def srr48(fx, prepared, exe):
    nm = srr_notice_map('s48', fx['scenarios'], exe)
    errs = pool(srr_rerank_jobs('s48', fx, fx['scenarios'], nm))[1]
    if errs:
        return errs
    jobs = [act_job(fx, m, 'strong_raw_rag', sc, srr_context(m, sc, nm)[0]) for m in RUN_MODELS for sc in fx['scenarios']]
    return pool(jobs)[1]


def cad48(fx, prepared, exe):
    live = [(k.split('|')[0], next(s for s in fx['scenarios'] if s['id'] == k.split('|')[1]))
            for k, p in sorted(prepared['ca_plan_48'].items()) if not p['act_reusable'] and k.split('|')[0] in RUN_MODELS]
    errs = pool(ca_select_jobs(fx, fx['scenarios'], prepared['base48'], live))[1]
    if errs:
        return errs
    ctxs = ca_dual_contexts(live, prepared['base48'], exe)
    return pool([act_job(fx, m, 'closure_aware_dual', sc, ctxs[f'{m}:{sc["id"]}'][0]) for m, sc in live])[1]


def unseen(ux, prepared, exe):
    base = prepared['baseU']
    cells = [(m, sc) for m in RUN_MODELS for sc in ux['scenarios']]
    nm = srr_notice_map('u12', ux['scenarios'], exe)
    sel_jobs = [(chat, m, 'gated_dual', sc['id'], 'select', FB.select_messages(sc, ux['tools'][sc['domain']], base[sc['id']]['contexts']['gated_raw']))
                for m, sc in cells]
    sel_jobs += ca_select_jobs(ux, ux['scenarios'], base, cells)
    sel_jobs += srr_rerank_jobs('u12', ux, ux['scenarios'], nm)
    errs = pool(sel_jobs)[1]
    if errs:
        return errs
    gd = gd_dual_contexts(cells, base, exe)
    cad = ca_dual_contexts(cells, base, exe)
    jobs = []
    for m, sc in cells:
        jobs.append(act_job(ux, m, 'flat_bm25', sc, base[sc['id']]['contexts']['flat_bm25']))
        jobs.append(act_job(ux, m, 'closure_app2', sc, base[sc['id']]['contexts']['closure_app2']))
        jobs.append(act_job(ux, m, 'strong_raw_rag', sc, srr_context(m, sc, nm)[0]))
        jobs.append(act_job(ux, m, 'gated_dual', sc, gd[f'{m}:{sc["id"]}'][0]))
        jobs.append(act_job(ux, m, 'closure_aware_dual', sc, cad[f'{m}:{sc["id"]}'][0]))
    return pool(jobs)[1]


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    fx, ux, prepared = load()
    exe = C.helper_binary()
    errs = []
    if what == 'smoke':
        smoke(fx, prepared)
    if what in ('embed', 'all'):
        errs += embed_all(fx, ux)[1]
        print(json.dumps(['embed done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
    if what in ('srr48', 'all') and not errs:
        errs += srr48(fx, prepared, exe)
        print(json.dumps(['srr48 done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
    if what in ('cad48', 'all') and not errs:
        errs += cad48(fx, prepared, exe)
        print(json.dumps(['cad48 done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
    if what in ('unseen', 'all') and not errs:
        errs += unseen(ux, prepared, exe)
        print(json.dumps(['unseen done', len(errs), round(C.ledger_usd(), 4)]), flush=True)
    print(json.dumps({'errors': len(errs), 'halted': HALT.is_set(), 'ledger_rows': len(C.ledger_rows()), 'usd': round(C.ledger_usd(), 6)}))
    sys.exit(1 if errs or HALT.is_set() else 0)
