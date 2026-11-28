"""v9 stage 2: end-to-end noisy-edge AgentAction-Bench.

Replaces oracle links with the author_plus_verifier LLM-authored edges and runs the two
closure arms over BOTH action models on all 48 + 12 scenarios:
  - closure_app2_authored       : act stage only (context is deterministic)
  - closure_aware_dual_authored : select stage + act stage
Identical frozen protocol: same bench.py state machine, same Go graphhelper encoder,
same 8,192 B cap, same prompts, T=0 seed=0, max_tokens=512, JSON mode, reasoning_effort=none.

usage: python3 run_noisy_bench.py [prepare|all]      # proxy must run on 3496
  prepare : build authored scenarios, run the Go helper over all of them (N3), check the
            link-free gate notices equal frozen notices (N1), write work/prepared_v9.json
  all     : prepare + live select/act calls (cached, messages-sha256 keyed, F5)
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import common_v9 as C
import strip_and_author as SA

FB = C.FB
PROXY = SA.PROXY
WORKERS = SA.WORKERS
RUN_MODELS = [m for m in os.environ.get('V9_MODELS', 'm1,m2').split(',') if m in C.MODELS]
HALT = SA.HALT
Halt = SA.Halt


def post(system, qid, stage, endpoint, body, attempts=4):
    if HALT.is_set():
        raise Halt('halted')
    assert body['model'] in C.ALLOWED_MODELS and 'gemini' not in body['model'].lower(), 'G3'
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system}/{qid}/{stage}/v1{endpoint}'
    last = None
    for i in range(attempts):
        if C.ledger_usd() >= C.SPEND_GUARD:
            HALT.set()
            raise Halt('G4 spend guard')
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
    return C.WORK / 'calls' / 'bench' / m / arm / f'{sid}.{stage}.json'


def chat(m, arm, sid, stage, messages):
    p = call_path(m, arm, sid, stage)
    msha = C.msgs_sha(messages)
    if p.exists():
        rec = json.loads(p.read_text())
        assert rec['messages_sha256'] == msha, f'F5: prompt changed for cached {p}'
        return rec
    body = {'model': C.MODELS[m], 'temperature': 0, 'seed': 0, 'max_tokens': FB.MAX_TOKENS, 'messages': messages,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': FB.REASONING_EFFORT}
    env, latency, tries = post(arm, f'{m}-{sid}', stage, '/chat/completions', body)
    msg = env['choices'][0]['message']
    rec = {'model': C.MODELS[m], 'upstream_model': env.get('model'), 'arm': arm, 'sid': sid, 'stage': stage,
           'messages_sha256': msha, 'content': msg.get('content') or '',
           'finish_reason': env['choices'][0].get('finish_reason'), 'usage': env.get('usage'),
           'latency_ms': latency, 'attempts': tries,
           'prompt_bytes': sum(len(x['content'].encode()) for x in messages)}
    C.atomic_write(p, json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------- authored scenarios
def authored_scenarios(prep):
    """{fixture: {sid: scenario-with-authored-links}} using author_plus_verifier edges."""
    out = {}
    for name, d in prep.items():
        auth = json.loads((C.HERE / f'authored_edges_{name}.json').read_text())
        out[name] = {}
        for sc in d['fxd']['scenarios']:
            links = [{'kind': e['kind'], 'source': e['source'], 'target': e['target']}
                     for e in auth['scenarios'][sc['id']]['author_plus_verifier']]
            out[name][sc['id']] = {**sc, 'links': links}
    return out


def oracle_gate_notices(fx, ux, exe):
    """Frozen-path gate notices on the ORACLE scenarios (for the N1 equality check only)."""
    notices = {}
    for name, fxd in (('s48', fx), ('u12', ux)):
        payload = {'scenarios': []}
        for sc in fxd['scenarios']:
            _, _, _, _, ww = FB.scenario_view(sc)
            payload['scenarios'].append(FB.helper_scenario(sc, [], [{'name': 'gate', 'nids': ww}]))
        out, _ = C.run_helper(payload, exe)
        for sc in fxd['scenarios']:
            notices[(name, sc['id'])] = out[sc['id']]['notices'].get('gate', '')
    return notices


def strip_revisions(notice):
    """N1: notice content modulo document-revision pins (revisions legitimately change with links)."""
    if not notice:
        return ''
    def scrub(o):
        if isinstance(o, dict):
            return {k: ('<rev>' if k == 'revision' else scrub(v)) for k, v in o.items()}
        if isinstance(o, list):
            return [scrub(x) for x in o]
        return o
    return json.dumps(scrub(json.loads(notice)), sort_keys=True)


def prepare(do_write=True):
    """Build authored scenarios; run helper over all (N3); verify gate notices link-free (N1)."""
    prep = SA.prepare()
    exe = C.helper_binary()
    auth = authored_scenarios(prep)
    oracle_notices = oracle_gate_notices(prep['s48']['fxd'], prep['u12']['fxd'], exe)
    report = {'fixtures': {}, 'notice_equal': {}, 'authored_links': {}, 'w_star': {}}
    for name, d in prep.items():
        payload = {'scenarios': []}
        for sc in d['fxd']['scenarios']:
            sa = auth[name][sc['id']]
            _, _, _, window, ww = FB.scenario_view(sa)
            payload['scenarios'].append(FB.helper_scenario(
                sa, [{'name': 'closure_app2', 'hits': window, 'budget': C.CONTEXT_BYTES - len(FB.H_CLOSURE)}],
                [{'name': 'gate', 'nids': ww}]))
        out, h = C.run_helper(payload, exe)          # N3: dies here if any authored link is malformed
        for sc in d['fxd']['scenarios']:
            o = out[sc['id']]
            report['notice_equal'][f'{name}/{sc["id"]}'] = (
                strip_revisions(o['notices'].get('gate', '')) == strip_revisions(oracle_notices[(name, sc['id'])]))
            report['authored_links'][f'{name}/{sc["id"]}'] = len(auth[name][sc['id']]['links'])
            w = C.withheld_closure_set(C.gate_view_links(auth[name][sc['id']], auth[name][sc['id']]['links']))
            st = {n['nid']: n['status'] for n in sc['nodes']}
            report['w_star'][f'{name}/{sc["id"]}'] = {'n': len(w), 'readable': sum(st[x] == 'read' for x in w)}
        report['fixtures'][name] = {'helper_stdout_sha256': h, 'scenarios': len(d['fxd']['scenarios'])}
    assert all(report['notice_equal'].values()), 'N1: authored-link gate notice differs from oracle notice'
    prepared = {'authored': {name: {sid: sa['links'] for sid, sa in auth[name].items()} for name in auth},
                'report': report, 'frozen_shas': C.frozen_fixture_shas(),
                'frozen_hashes': C.frozen_hashes(), 'frozen_listing': C.frozen_dir_listing()}
    if do_write:
        C.atomic_write(C.WORK / 'prepared_v9.json', json.dumps(prepared, indent=1, sort_keys=True) + '\n')
    return prep, auth, exe, report


# ---------------------------------------------------------------- live stages
def run_all():
    prep, auth, exe, report = prepare()
    # deterministic closure_app2_authored contexts (no LLM needed to build them)
    app2_ctx = {}
    for name, d in prep.items():
        for sc in d['fxd']['scenarios']:
            sa = auth[name][sc['id']]
            ctx, meta, notice = C.closure_app2_context(sa, exe)
            app2_ctx[(name, sc['id'])] = (ctx, meta, notice)

    cells = [(name, d, sc) for name, d in prep.items() for sc in d['fxd']['scenarios']]
    # gate notices for every authored scenario in one helper batch (link-free content; N1)
    npayload = {'scenarios': []}
    id_of = {}
    for n, d in prep.items():
        for sc in d['fxd']['scenarios']:
            sa = auth[n][sc['id']]
            _, _, _, _, ww = FB.scenario_view(sa)
            hid = f'{n}/{sc["id"]}'
            id_of[hid] = (n, sc['id'])
            npayload['scenarios'].append(FB.helper_scenario({**sa, 'id': hid}, [], [{'name': 'gate', 'nids': ww}]))
    nout, _ = C.run_helper(npayload, exe)
    notices = {id_of[hid]: nout[hid]['notices'].get('gate', '') for hid in id_of}
    # cad_authored select calls
    sel_jobs = []
    for name, d, sc in cells:
        sa = auth[name][sc['id']]
        cav = C.ca_visible_links(sa, sa['links'])
        notice = notices[(name, sc['id'])]
        cctx, cm = C.ctx_gated_raw_ca(sa, notice, cav)
        for m in RUN_MODELS:
            sel_jobs.append((chat, m, 'closure_aware_dual_authored', sc['id'], 'select',
                             FB.select_messages(sc, d['fxd']['tools'][sc['domain']], cctx)))
    errs = SA.pool(sel_jobs)[1]
    if errs:
        return errs
    # build dual contexts from selections
    items = {}
    for name, d, sc in cells:
        sa = auth[name][sc['id']]
        cav = C.ca_visible_links(sa, sa['links'])
        notice = notices[(name, sc['id'])]
        cctx, cm = C.ctx_gated_raw_ca(sa, notice, cav)
        for m in RUN_MODELS:
            rec = json.loads(call_path(m, 'closure_aware_dual_authored', sc['id'], 'select').read_text())
            sel, fu, rej, err = FB.parse_selection(rec['content'], cm['rows'])
            follow = C.follow_up_rows_ca(sa, fu, set(sel), cav)
            assert all(x in cav for x in sel + follow), 'R2: closure-withheld row reached the Branch pool'
            items[(name, m, sc['id'])] = (f'{m}:{sc["id"]}', sa, sel, follow)
    # dual_contexts per fixture-batch (helper keys must be unique inside one payload; key includes model)
    cad_ctx = {}
    for name, d in prep.items():
        batch = [items[(name, m, sc['id'])] for m in RUN_MODELS for sc in d['fxd']['scenarios']]
        out, _ = C.dual_contexts(batch, exe)
        cad_ctx[name] = out
    # act calls
    act_jobs = []
    for name, d, sc in cells:
        tools = d['fxd']['tools'][sc['domain']]
        sa = auth[name][sc['id']]
        ctx_app2 = app2_ctx[(name, sc['id'])][0]
        for m in RUN_MODELS:
            act_jobs.append((chat, m, 'closure_app2_authored', sc['id'], 'act', FB.act_messages(sc, tools, ctx_app2)))
            ctx_dual = cad_ctx[name][f'{m}:{sc["id"]}'][0]
            act_jobs.append((chat, m, 'closure_aware_dual_authored', sc['id'], 'act', FB.act_messages(sc, tools, ctx_dual)))
    errs += SA.pool(act_jobs)[1]
    # persist context metadata for analyze.py
    ctxs = {'app2': {f'{name}/{sc["id"]}': {'ctx_sha256': C.sha(app2_ctx[(name, sc['id'])][0]),
                                           'meta': app2_ctx[(name, sc['id'])][1]}
                     for name, d in prep.items() for sc in d['fxd']['scenarios']},
            'cad': {f'{name}/{m}/{sc["id"]}': {'ctx_sha256': C.sha(cad_ctx[name][f'{m}:{sc["id"]}'][0]),
                                              'meta': cad_ctx[name][f'{m}:{sc["id"]}'][1],
                                              'selection': items[(name, m, sc['id'])][2],
                                              'follow': items[(name, m, sc['id'])][3]}
                    for name, d in prep.items() for sc in d['fxd']['scenarios'] for m in RUN_MODELS}}
    C.atomic_write(C.WORK / 'contexts_v9.json', json.dumps(ctxs, indent=1, sort_keys=True) + '\n')
    return errs


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what == 'prepare':
        _, _, _, rep = prepare()
        print(json.dumps({'notice_equal_all': all(rep['notice_equal'].values()),
                          'authored_links_total': sum(rep['authored_links'].values()),
                          'w_star': rep['w_star']}, indent=1))
        sys.exit(0)
    errs = run_all()
    print(json.dumps({'errors': len(errs or []), 'halted': HALT.is_set(),
                      'ledger_rows': len(C.ledger_rows()), 'usd': round(C.ledger_usd(), 6)}))
    sys.exit(1 if errs or HALT.is_set() else 0)
