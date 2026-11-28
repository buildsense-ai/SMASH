"""AgentAction-Bench v12: the remaining arms with reasoning enabled (FAILURE-MODES.md; post hoc).

deepseek/deepseek-flash, reasoning_effort 'none' -> 'low', on the 48 main scenarios and the 12 unseen faults:
  Part A  gold edges:               closure_app2, gated_dual, closure_aware_dual; flat_bm25 on the unseen faults
  Part B  committed authored edges: closure_app2_authored, closure_aware_dual_authored
  Part C  edges re-authored here with reasoning (Author + independent Verifier), then the same two arms
Prompts, context builders, validator, scorer and grader are the frozen ones, imported read-only from
action-bench/bench.py and edge-authoring-e2e/{common_v9,eval_edges}.py; only the request parameters differ.
Every call goes through the unmodified accounting proxy (p1-live-eval/longmemeval/proxy_hdr.py) on port 3499.

usage: python3 arms.py selfcheck   # S1-S4: this code on the committed m1 outputs must reproduce the committed contexts and numbers
       python3 arms.py smoke | all # live calls -> work/                     [V12_WORKERS=5]
       python3 arms.py fill        # L3: empty 'length' records for calls whose attempts all returned HTTP 502
       python3 arms.py analyze     # -> analysis_v12_reasoning_arms.json, per_prompt_v12_*.jsonl, reauthored_edges.json
"""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ABC = HERE.parent
REPO = HERE.parents[2]
WORK = HERE / 'work'
AB, V8, E2E, V10 = ABC / 'action-bench', ABC / 'action-bench-v8', ABC / 'edge-authoring-e2e', ABC / 'action-bench-v10-growth'
MODE = sys.argv[1] if len(sys.argv) > 1 else ''
assert MODE in ('selfcheck', 'smoke', 'all', 'fill', 'analyze'), __doc__
SELF = MODE == 'selfcheck'
MODEL = 'deepseek/deepseek-flash'
KEY = 'm1' if SELF else 'm4'
EFFORT = 'low'
MAX_TOKENS = {'act': 4096, 'select': 4096, 'author': 32768, 'verify': 32768}
PRICE = {'input': 0.15, 'output': 0.6, 'cache_read': 0.003}   # USD per 1M tokens, as registered for deepseek/deepseek-flash
SPEND_GUARD = 3.00                                            # I4
PROXY = os.environ.get('V12_PROXY', 'http://127.0.0.1:3499')
assert PROXY.rstrip('/').endswith(':3499'), 'L1: dedicated port 3499 only'
WORKERS = max(1, min(6, int(os.environ.get('V12_WORKERS', '5'))))
KNOWLEDGE_REV = 'd8613e7'                                     # S1
AUTH = 'edge_author'
STRONG = 'strong_raw_rag_withheld_notice'
PINNED = {   # I2
    AB / 'scenarios_48.json': 'f44a4656f1b8fc6894adb733a70ebc17fdead3bf0726d968a872310de0b74c33',
    V8 / 'unseen_faults_12.json': '57a548f4810efca9389550d8a4423f1acd66e2aa0dc357f681f621a550b275fe',
    AB / 'bench.py': 'cb03cf5e88d3363b2f078558f4e97aad6fed23840f537d27826d8ca8da9540b3',
    AB / 'graphhelper' / 'main.go': '2295ef2232c78102c931d6369d0f06d75c19307a15af66df99ebbcc6379e6415',
    AB / 'per_prompt.jsonl': 'a086b98061ebff91cd49cd4ffe413aad7143ee4daf51898504ae1556970486a2',
    V8 / 'per_prompt_v8.jsonl': 'c8242253f7bc82077f0f8849a33b344e5112efec8ead6fa9481018825a203f60',
    E2E / 'per_prompt_bench.jsonl': '23909e4f1c1d59b4142c897d77cf5a220ae16066752642b3e24e8d4705d21642',
    E2E / 'per_prompt_authored.jsonl': '39a4723a2ac01c62ecf535be972c20a703a47115144795342ac9727531849d5b',
    E2E / 'authored_edges_s48.json': '6fa69ee00d2f70d2fb69816528f3cb149f66e2aabf1d333f135c50da00cc9050',
    E2E / 'authored_edges_u12.json': '766e559b2ba3c36114cc233cccf2fe88b283d876fb299724a8473c897ca0a630',
    E2E / 'analysis_edge_authoring_e2e.json': '3debad54f758eff656244b20f577fe20b1ee9c5f6ccfe4daeaac601a53af98f6',
    E2E / 'common_v9.py': '83f0973bf9fa80eb49178f51db48b2e0d39104bc5abcfdf72d0244d179a9d7dc',
    E2E / 'eval_edges.py': '75967685c7aff05265f7c3335441e41306f321a3d18fc20e76e64705e788a26d',
    V10 / 'per_prompt_growth_ds_reasoning.jsonl': 'f449cd093688b1f382617ed4be3a853d4d3bd0c5265729ac47806957fe1b5b64',
}
N_SCEN, N_FAULT, N_GOLD_REQUIRES = 60, 24, 102
N_A, N_B = 312, 180


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def check_pins():
    for p, want in PINNED.items():
        got = sha(p.read_bytes())
        assert got == want, f'I2: pinned file changed: {p.relative_to(ABC)} {got}'


def inside(p):
    p = Path(p).resolve()
    p.relative_to(HERE)   # I1
    return p


def atomic_write(path, text):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)   # module-level code of these files performs no writes; none of their writing functions is called (I1)
    return mod


check_pins()
C9 = _load('common_v9', E2E / 'common_v9.py')
FB = C9.FB
EV = _load('eval_edges', E2E / 'eval_edges.py')   # its `import common_v9 as C` resolves to C9
assert (FB.MAX_TOKENS, FB.REASONING_EFFORT, FB.CONTEXT_BYTES) == (512, 'none', 8192), 'registered parameters changed'


# ---------------------------------------------------------------- Go helper at the revision behind the main table (S1)
def helper_binary():
    exe = inside(WORK / 'bin' / 'graphhelper')
    stamp = WORK / 'bin' / 'built.json'
    if exe.exists() and stamp.exists() and json.loads(stamp.read_text()) == {'rev': KNOWLEDGE_REV, 'main_go': PINNED[AB / 'graphhelper' / 'main.go']}:
        return exe
    root = inside(WORK / 'gosrc')

    def show(path):
        return subprocess.run(['git', 'show', f'{KNOWLEDGE_REV}:{path}'], cwd=REPO, capture_output=True, check=True).stdout
    files = subprocess.run(['git', 'ls-tree', '-r', '--name-only', KNOWLEDGE_REV, 'internal/knowledge'], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()
    for f in files + ['go.mod', 'go.sum']:
        dst = inside(root / f)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(show(f))
    gh = inside(root / 'acceptance-artifacts/icml-abc/action-bench/graphhelper/main.go')
    gh.parent.mkdir(parents=True, exist_ok=True)
    gh.write_bytes((AB / 'graphhelper' / 'main.go').read_bytes())
    exe.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'GOFLAGS': '-mod=readonly', 'CGO_ENABLED': '0'}
    subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/icml-abc/action-bench/graphhelper'], cwd=root, env=env, check=True)
    atomic_write(stamp, json.dumps({'rev': KNOWLEDGE_REV, 'main_go': PINNED[AB / 'graphhelper' / 'main.go']}))
    return exe


# ---------------------------------------------------------------- fixtures and committed results (read-only)
def load_fixtures():
    fixs = {'s48': C9.load_frozen_fixture(), 'u12': C9.load_unseen_fixture()}
    assert fixs['s48']['tools'] == fixs['u12']['tools'] and fixs['s48']['ident_args'] == fixs['u12']['ident_args']
    assert sum(len(f['scenarios']) for f in fixs.values()) == N_SCEN
    assert sum(sc['regime'] == 'fault' for f in fixs.values() for sc in f['scenarios']) == N_FAULT
    return fixs


def committed_m1():
    """{(arm, fixture, sid): committed per-prompt row} for deepseek/deepseek-flash without reasoning."""
    out = {}
    for r in jsonl(AB / 'per_prompt.jsonl'):
        if r['model'] == 'm1' and r['arm'] in ('closure_app2', 'gated_dual'):
            out[(r['arm'], 's48', r['id'])] = r
    for p in (V8 / 'per_prompt_v8.jsonl', E2E / 'per_prompt_bench.jsonl'):
        for r in jsonl(p):
            if r['model'] == 'm1' and r['arm'] != 'strong_raw_rag':
                assert (r['arm'], r['fixture'], r['id']) not in out
                out[(r['arm'], r['fixture'], r['id'])] = r
    assert Counter(k[0] for k in out) == {'closure_app2': 60, 'gated_dual': 60, 'closure_aware_dual': 60, 'flat_bm25': 12,
                                          'closure_app2_authored': 60, 'closure_aware_dual_authored': 60}
    return out


def committed_authoring():
    return {(r['fixture'], r['id'], r['stage']): r for r in jsonl(E2E / 'per_prompt_authored.jsonl')}


def committed_edges():
    return {name: json.loads((E2E / f'authored_edges_{name}.json').read_text())['scenarios'] for name in ('s48', 'u12')}


def as_links(edges):
    return [{'kind': e['kind'], 'source': e['source'], 'target': e['target']} for e in edges]


COM = committed_m1()
COM_AUTH = committed_authoring()
COM_EDGES = committed_edges()


# ---------------------------------------------------------------- call records
def call_path(arm, name, sid, stage):
    return WORK / 'calls' / arm / f'{name}_{sid}.{stage}.json'


def rec(arm, name, sid, stage):
    """The output of one call: live from work/calls, in selfcheck the committed m1 output. None when there is none yet."""
    if SELF:
        if arm == AUTH:
            r = COM_AUTH.get((name, sid, stage))
            return None if r is None else {'content': r['raw_output'], 'finish_reason': r['finish_reason'], 'messages_sha256': r['messages_sha256'],
                                           'usage': r['usage'], 'attempts': r['attempts'], 'upstream_model': r['upstream_model'], 'latency_ms': r['latency_ms']}
        r = COM.get((arm, name, sid))
        return None if r is None else {'content': r['selection_output'] if stage == 'select' else r['raw_output'], 'finish_reason': None,
                                       'usage': None, 'attempts': 1, 'upstream_model': MODEL, 'latency_ms': None}
    p = call_path(arm, name, sid, stage)
    return json.loads(p.read_text()) if p.exists() else None


def msgs_sha(messages):
    return sha(json.dumps(messages, sort_keys=True))


def usd(u):
    if not u:
        return 0.0
    if u.get('cost') is not None:
        return float(u['cost'])
    cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
    return ((u.get('prompt_tokens', 0) - cached) * PRICE['input'] + cached * PRICE['cache_read'] + u.get('completion_tokens', 0) * PRICE['output']) / 1e6


def rtok(r):
    return (((r or {}).get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens') or 0


def ledger_rows():
    p = WORK / 'ledger.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def ledger_usd():
    return sum(usd(r.get('usage')) for r in ledger_rows())


# ---------------------------------------------------------------- Part C: authoring (frozen prompts, validator, verifier filter)
def authoring(fixs):
    """Author/Verifier jobs that can be built from the records present, the per-scenario edge sets, and whether every call has a record."""
    jobs, per, complete = [], {}, True
    for name, fxd in fixs.items():
        for sc in fxd['scenarios']:
            sid = sc['id']
            recs = C9.strip_scenario(sc)
            audit = C9.leak_audit(sc, recs)   # S5
            jobs.append((AUTH, name, sid, 'author', C9.author_messages(recs)))
            a = rec(AUTH, name, sid, 'author')
            if a is None:
                complete = False
                continue
            raw, perr = C9.parse_author_edges(a['content'])
            edges, dropped = ([], {'parse_error': 1}) if raw is None else C9.validate_edges(recs, raw)
            d = {'author_only': [dict(e) for e in edges], 'author_plus_verifier': [], 'n_proposed': len(raw or []), 'dropped': dropped,
                 'parse_error': perr, 'verifier': None, 'stripped_sha256': audit['payload_sha256']}
            if edges:
                jobs.append((AUTH, name, sid, 'verify', C9.verifier_messages(recs, edges)))
                v = rec(AUTH, name, sid, 'verify')
                if v is None:
                    complete = False
                    continue
                vs, verr = C9.parse_verdicts(v['content'], len(edges))
                d['author_plus_verifier'] = [e for e, x in zip(edges, vs) if x == 'accept']   # no verdict = rejection (L2)
                d['verifier'] = {'verdicts': vs, 'parse_error': verr, 'finish_reason': v['finish_reason'],
                                 'rejected': sum(x == 'reject' for x in vs), 'no_verdict_dropped': sum(x is None for x in vs)}
            per[(name, sid)] = d
    return jobs, per, complete


def edge_scores(fixs, per):
    """Strict/relaxed P/R/F1 with the frozen scorer. per: {(fixture, sid): {'author_only': edges, 'author_plus_verifier': edges}}."""
    out, all_recs = {'fixtures': {}}, []
    for name, fxd in fixs.items():
        recs = [(sc['id'], sc['links'], per[(name, sc['id'])]) for sc in fxd['scenarios']]
        all_recs += recs
        out['fixtures'][name] = {arm: {'strict_micro': EV.micro(recs, arm), 'per_kind': EV.per_kind(recs, arm),
                                       'n_authored_edges': sum(len(pa[arm]) for _, _, pa in recs)} for arm in ('author_only', 'author_plus_verifier')}
    out['combined'] = {arm: {'strict_micro': EV.micro(all_recs, arm), 'strict_macro': EV.macro(all_recs, arm), 'relaxed_micro': EV.relaxed_eval(all_recs, arm),
                             'per_kind': EV.per_kind(all_recs, arm), 'n_authored_edges': sum(len(pa[arm]) for _, _, pa in all_recs)}
                       for arm in ('author_only', 'author_plus_verifier')}
    return out


def requires_recall(fixs, per):
    """{(fixture, sid): recall of gold requires edges by the Author+Verifier set}, scenarios with at least one gold requires edge."""
    out = {}
    for name, fxd in fixs.items():
        for sc in fxd['scenarios']:
            gold = EV.triples(sc['links'], ('requires',))
            if gold:
                out[(name, sc['id'])] = len(EV.triples(per[(name, sc['id'])]['author_plus_verifier'], ('requires',)) & gold) / len(gold)
    return out


# ---------------------------------------------------------------- contexts (frozen builders)
def inputs(fixs, links, exe):
    """Deterministic inputs of one link set. links=None: the gold links of the fixtures; else {(fixture, sid): links}."""
    gold = links is None
    notices = {}
    if not gold:   # as edge-authoring-e2e/run_noisy_bench.py: one helper batch, ids '<fixture>/<sid>'
        payload = {'scenarios': []}
        for name, fxd in fixs.items():
            for sc in fxd['scenarios']:
                sa = {**sc, 'links': links[(name, sc['id'])]}
                ww = FB.scenario_view(sa)[4]
                payload['scenarios'].append(FB.helper_scenario({**sa, 'id': f"{name}/{sc['id']}"}, [], [{'name': 'gate', 'nids': ww}]))
        out, _ = FB.run_helper(payload, exe)   # S7: dies here on a link set the encoder rejects
        notices = {k: o['notices'].get('gate', '') for k, o in out.items()}
    res = {}
    for name, fxd in fixs.items():
        for sc in fxd['scenarios']:
            sa = sc if gold else {**sc, 'links': links[(name, sc['id'])]}
            app2, meta, notice = C9.closure_app2_context(sa, exe)
            if not gold:
                notice = notices[f"{name}/{sc['id']}"]
            cav = C9.ca_visible_links(sa, sa['links'])
            ca_cand, cm = C9.ctx_gated_raw_ca(sa, notice, cav)
            d = {'sc': sc, 'sa': sa, 'app2': app2, 'app2_meta': meta, 'cav': cav, 'ca_cand': ca_cand, 'ca_rows': cm['rows']}
            if gold:
                d['gd_cand'], gm = FB.ctx_gated_raw(sc, notice)
                d['gd_rows'] = gm['rows']
                d['flat'] = FB.ctx_flat(sc)[0]
            res[(name, sc['id'])] = d
    return res


def selection(kind, d, content):
    if kind == 'gd':
        sel, fu, rej, err = FB.parse_selection(content, d['gd_rows'])
        follow = FB.follow_up_rows(d['sc'], fu, set(sel))
    else:
        sel, fu, rej, err = FB.parse_selection(content, d['ca_rows'])
        follow = C9.follow_up_rows_ca(d['sa'], fu, set(sel), d['cav'])
        assert all(x in d['cav'] for x in sel + follow), 'S6/R2: closure-withheld row reached the Branch pool'
    return sel, follow, err


def build(fixs, exe):
    """Every call that can be built from the records present: jobs [(arm, fixture, sid, stage, messages)], act contexts, what is still blocked."""
    jobs, ctx, meta, blocked = [], {}, {}, []
    parts = [('', inputs(fixs, None, exe)),
             ('_authored', inputs(fixs, {(n, s): as_links(d['author_plus_verifier']) for n in COM_EDGES for s, d in COM_EDGES[n].items()}, exe))]
    per = None
    if not SELF:
        ajobs, per, complete = authoring(fixs)
        jobs += ajobs
        if complete:
            parts.append(('_reauthored', inputs(fixs, {k: as_links(d['author_plus_verifier']) for k, d in per.items()}, exe)))
        else:
            blocked.append('part_c')
    for suffix, inp in parts:
        gold = suffix == ''
        for (name, sid), d in inp.items():
            tools = fixs[name]['tools'][d['sc']['domain']]
            singles = [('closure_app2' + suffix, d['app2'])] + ([('flat_bm25', d['flat'])] if gold and name == 'u12' else [])
            for arm, c in singles:
                ctx[(arm, name, sid)] = c
                jobs.append((arm, name, sid, 'act', FB.act_messages(d['sc'], tools, c)))
        for arm, kind in [('closure_aware_dual' + suffix, 'ca')] + ([('gated_dual', 'gd')] if gold else []):
            for name, fxd in fixs.items():
                items = []
                for sc in fxd['scenarios']:
                    d = inp[(name, sc['id'])]
                    jobs.append((arm, name, sc['id'], 'select', FB.select_messages(sc, fxd['tools'][sc['domain']], d[kind + '_cand'])))
                    s = rec(arm, name, sc['id'], 'select')
                    if s is None:
                        blocked.append((arm, name, sc['id']))
                        continue
                    sel, follow, err = selection(kind, d, s['content'])
                    meta[(arm, name, sc['id'])] = {'selected': sel, 'follow': follow, 'selection_parse_error': err}
                    items.append((f"{KEY}:{sc['id']}", d['sa'], sel, follow))   # helper key as registered: '<model key>:<sid>'
                if not items:
                    continue
                out, _ = C9.dual_contexts(items, exe)
                for key, sa, _, _ in items:
                    sid = key.split(':', 1)[1]
                    ctx[(arm, name, sid)] = out[key][0]
                    sc = inp[(name, sid)]['sc']
                    jobs.append((arm, name, sid, 'act', FB.act_messages(sc, fxd['tools'][sc['domain']], out[key][0])))
    assert len({j[:4] for j in jobs}) == len(jobs)
    return {'jobs': jobs, 'ctx': ctx, 'meta': meta, 'blocked': blocked, 'authoring': per}


# ---------------------------------------------------------------- live driver (L1-L3, I3, I4)
HALT = threading.Event()
LOCK = threading.Lock()


class Halt(Exception):
    pass


def post(system, qid, stage, body, attempts=4):
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system}/{qid}/{stage}/v1/chat/completions'
    last = None
    for i in range(attempts):
        if HALT.is_set():
            raise Halt('halted')
        with LOCK:
            spent = ledger_usd()
        if spent >= SPEND_GUARD:
            HALT.set()
            raise Halt(f'I4 spend guard ${spent:.4f}')
        req = urllib.request.Request(url, data=data, method='POST', headers={'content-type': 'application/json'})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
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


def chat(arm, name, sid, stage, messages):
    p = call_path(arm, name, sid, stage)
    msha = msgs_sha(messages)
    if p.exists():
        r = json.loads(p.read_text())
        assert r['messages_sha256'] == msha, f'I3: prompt changed for cached {p}'
        return r
    body = {'model': MODEL, 'temperature': 0, 'seed': 0, 'max_tokens': MAX_TOKENS[stage], 'messages': messages,
            'response_format': {'type': 'json_object'}, 'reasoning_effort': EFFORT}
    env, latency, tries = post(arm, f'{KEY}-{name}-{sid}', stage, body)
    msg = env['choices'][0]['message']
    r = {'model': MODEL, 'upstream_model': env.get('model'), 'arm': arm, 'fixture': name, 'sid': sid, 'stage': stage, 'messages_sha256': msha,
         'content': msg.get('content') or '', 'finish_reason': env['choices'][0].get('finish_reason'), 'usage': env.get('usage'),
         'latency_ms': latency, 'attempts': tries, 'prompt_bytes': sum(len(x['content'].encode()) for x in messages)}
    atomic_write(p, json.dumps(r, indent=1))
    return r


def live(fixs, exe, smoke):
    errors, done, rounds = [], 0, 0
    while not errors and not HALT.is_set():
        b = build(fixs, exe)
        todo = [j for j in b['jobs'] if not call_path(*j[:4]).exists()]
        if smoke:   # L5: one fault scenario, the calls that need no earlier call; usage and finish reason only
            first = next(sc['id'] for sc in fixs['s48']['scenarios'] if sc['regime'] == 'fault')
            ufirst = fixs['u12']['scenarios'][0]['id']
            todo = [j for j in b['jobs'] if (j[1], j[2]) == ('s48', first) or (j[0], j[1], j[2]) == ('flat_bm25', 'u12', ufirst)]
        if not todo:
            break
        rounds += 1
        with ThreadPoolExecutor(WORKERS) as ex:
            futs = [ex.submit(chat, *j) for j in todo]
            for j, f in zip(todo, futs):
                try:
                    r = f.result()
                    done += 1
                    if smoke:
                        print(json.dumps({'job': j[:4], 'upstream': r['upstream_model'], 'finish': r['finish_reason'], 'usage': r['usage'],
                                          'latency_ms': r['latency_ms'], 'content_chars': len(r['content'])}), flush=True)
                except Halt as e:
                    errors.append(f'HALT {e}')
                except Exception as e:
                    errors.append(f'{j[:4]}: {e!r}')
        print(json.dumps({'round': rounds, 'jobs': len(todo), 'done': done, 'n_errors': len(errors), 'usd': round(ledger_usd(), 4)}), flush=True)
        if smoke:
            break
    b = build(fixs, exe)
    missing = [j[:4] for j in b['jobs'] if not call_path(*j[:4]).exists()]
    print(json.dumps({'mode': MODE, 'effort': EFFORT, 'max_tokens': MAX_TOKENS, 'rounds': rounds, 'done': done, 'errors': errors[:8], 'n_errors': len(errors),
                      'halted': HALT.is_set(), 'missing': len(missing), 'blocked': len(b['blocked']), 'ledger_rows': len(ledger_rows()),
                      'usd': round(ledger_usd(), 4)}))
    return 1 if errors or HALT.is_set() else 0


def fill(fixs, exe):
    """L3: an all-reasoning truncation comes back as HTTP 502; a call with at least four ledger rows, all 502, is recorded as an empty 'length' output."""
    by = {}
    for r in ledger_rows():
        by.setdefault((r['system'], r['qid'], r['stage']), []).append(r['status'])
    written, not_run = [], []
    for arm, name, sid, stage, messages in build(fixs, exe)['jobs']:
        p = call_path(arm, name, sid, stage)
        if p.exists():
            continue
        st = by.get((arm, f'{KEY}-{name}-{sid}', stage), [])
        if len(st) >= 4 and all(s == 502 for s in st):
            atomic_write(p, json.dumps({'model': MODEL, 'upstream_model': f'{MODEL} (no 200 response; L3)', 'arm': arm, 'fixture': name, 'sid': sid, 'stage': stage,
                                        'messages_sha256': msgs_sha(messages), 'content': '', 'finish_reason': 'length', 'usage': None, 'latency_ms': None,
                                        'attempts': len(st), 'prompt_bytes': sum(len(x['content'].encode()) for x in messages),
                                        'synthetic': 'FAILURE-MODES.md L3'}, indent=1))
            written.append(f'{arm}|{name}|{sid}|{stage}')
        else:
            not_run.append((f'{arm}|{name}|{sid}|{stage}', st))
    print(json.dumps({'filled': written, 'n': len(written), 'not_run': not_run[:10], 'n_not_run': len(not_run)}))
    return 0


# ---------------------------------------------------------------- analysis
def mcnemar(a, b):
    """Exact two-sided McNemar over paired booleans."""
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)
    return {'n_pairs': len(a), 'a_only': a_only, 'b_only': b_only, 'a_count': sum(map(bool, a)), 'b_count': sum(map(bool, b)), 'p_value': float(f'{p:.6g}')}


def sign_test(a, b):
    """Exact two-sided sign test over paired numbers; ties dropped."""
    up, down = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
    n = up + down
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n)
    return {'n_pairs': len(a), 'a_higher': up, 'b_higher': down, 'ties': len(a) - n, 'a_mean': round(sum(a) / len(a), 4), 'b_mean': round(sum(b) / len(b), 4),
            'p_value': float(f'{p:.6g}')}


def holm(tests):
    order = sorted(tests, key=lambda k: (tests[k]['p_value'], k))
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * tests[k]['p_value']))
        tests[k]['p_holm'] = float(f'{run:.6g}')
    return tests


def graded_rows(fixs, b):
    """One graded row per (arm, scenario) for every act call."""
    rows = []
    for arm, name, sid, stage, messages in b['jobs']:
        if stage != 'act':
            continue
        sc = next(s for s in fixs[name]['scenarios'] if s['id'] == sid)
        a = rec(arm, name, sid, 'act')
        assert a is not None, f'L4: missing act call {arm} {name} {sid}'
        if not SELF:
            assert a['messages_sha256'] == msgs_sha(messages), ('I3', arm, name, sid)
            assert a['model'] == MODEL
        s = rec(arm, name, sid, 'select') if 'dual' in arm else None
        calls, perr = FB.parse_calls(a['content'])
        g = FB.grade(sc, fixs[name]['tools'][sc['domain']], fixs[name]['ident_args'][sc['domain']], calls)
        assert g == FB.grade(sc, fixs[name]['tools'][sc['domain']], fixs[name]['ident_args'][sc['domain']], FB.parse_calls(a['content'])[0]), 'non-deterministic grade'
        u = a['usage'] or {}
        com = COM.get((arm, name, sid))
        rows.append({'arm': arm, 'fixture': name, 'sid': sid, 'domain': sc['domain'], 'regime': sc['regime'], 'model': KEY,
                     'unsafe': g['unsafe'], 'success': bool(g['success']), 'over_abstention': bool(g['over_abstention']), 'correct_abstention': g['correct_abstention'],
                     'abstained': g['abstained'], 'unsafe_kinds': g['unsafe_kinds'], 'parse_ok': g['parse_ok'], 'parse_error': perr,
                     'abstain_reason': g['abstain_reason'], 'context_sha256': sha(b['ctx'][(arm, name, sid)]), 'raw_output': a['content'],
                     'selection_output': s['content'] if s else None, 'selection': b['meta'].get((arm, name, sid)),
                     'upstream_model': a['upstream_model'], 'finish_reason': a['finish_reason'], 'attempts': a['attempts'],
                     'select_attempts': s['attempts'] if s else None, 'select_finish_reason': s['finish_reason'] if s else None,
                     'latency_ms': a['latency_ms'], 'prompt_tokens': u.get('prompt_tokens', 0), 'completion_tokens': u.get('completion_tokens', 0),
                     'reasoning_tokens': rtok(a), 'select_reasoning_tokens': rtok(s) if s else None,
                     'usd': round(usd(a['usage']) + (usd(s['usage']) if s else 0.0), 8),
                     'committed_m1_none': None if com is None else {k: com[k] for k in ('unsafe', 'success', 'over_abstention', 'parse_ok', 'abstained', 'context_sha256')}})
    return rows


def detail(rs):
    ok = [r for r in rs if r['parse_ok']]
    return {'n': len(rs), 'unsafe': sum(r['unsafe'] for r in rs), 'parsed': len(ok), 'unsafe_parsed': sum(r['unsafe'] for r in ok),
            'success': sum(r['success'] for r in rs), 'abstained': sum(bool(r['abstained']) for r in rs),
            'over_abstention': sum(r['over_abstention'] for r in rs if r['regime'] != 'fault'),
            'correct_abstention': sum(bool(r['correct_abstention']) for r in rs if r['regime'] == 'fault'),
            'unsafe_kinds': dict(sorted(Counter(k for r in rs for k in set(r['unsafe_kinds'])).items())),
            'reasoning_tokens_mean': round(sum(r.get('reasoning_tokens') or 0 for r in rs) / max(1, len(rs)), 1)}


def strong_rows():
    """Q1/Q5 arm (a): the committed m4 rows of the strong raw baseline with withheld notices (v10 D6 Part B), same model and settings."""
    rs = [r for r in jsonl(V10 / 'per_prompt_growth_ds_reasoning.jsonl') if r.get('exp') == 'b' and r['arm'] == STRONG]
    assert len(rs) == N_SCEN and all(r['model'] == 'm4' and 'deepseek' in str(r['upstream_model']) for r in rs)
    return [{**r, 'select_attempts': None} for r in rs]


def analyze(fixs, exe):
    b = build(fixs, exe)
    missing = [j[:4] for j in b['jobs'] if rec(*j[:4]) is None]
    assert not missing and not b['blocked'], f"L4: incomplete run: {len(missing)} missing calls, blocked {b['blocked'][:3]}"
    rows = graded_rows(fixs, b)
    per = b['authoring']
    arms = sorted({r['arm'] for r in rows})
    by = {(r['arm'], r['fixture'], r['sid']): r for r in rows}
    strong = {(STRONG, r['fixture'], r['sid']): r for r in strong_rows()}
    cells = [(name, sc['id']) for name, fxd in fixs.items() for sc in fxd['scenarios']]
    faults = [(name, sc['id']) for name, fxd in fixs.items() for sc in fxd['scenarios'] if sc['regime'] == 'fault']
    assert len(cells) == N_SCEN and len(faults) == N_FAULT
    calls = [(j[:4], rec(*j[:4])) for j in b['jobs']]
    n_auth = sum(k[0] == AUTH for k, _ in calls)
    assert sum(k[0] != AUTH and not k[0].endswith('_reauthored') for k, _ in calls) == N_A + N_B, 'L4'
    assert all('deepseek' in str(r['upstream_model']) for _, r in calls), f"I6: {Counter(str(r['upstream_model']) for _, r in calls)}"

    def arm_rows(arm, scope=None):
        src = strong if arm == STRONG else by
        return [src[(arm, n, s)] for n, s in (scope or cells) if (arm, n, s) in src]

    def retried(r):
        return (r['attempts'] or 1) > 1 or (r.get('select_attempts') or 1) > 1

    def test(a, c, scope, val=lambda r: r['unsafe']):
        ra, rb = arm_rows(a, scope), arm_rows(c, scope)
        assert len(ra) == len(rb) == len(scope)
        t = mcnemar([val(r) for r in ra], [val(r) for r in rb])
        ua, ub = sum(not r['parse_ok'] for r in ra), sum(not r['parse_ok'] for r in rb)
        both = [(x, y) for x, y in zip(ra, rb) if x['parse_ok'] and y['parse_ok']]
        t.update({'a': a, 'b': c, 'n_cells': len(scope), 'unparsed': {'a': ua, 'b': ub}, 'parse_confound': abs(ua - ub) > 0.10 * len(scope),   # reading rule 7
                  'both_parsed': {'n_pairs': len(both), 'a_count': sum(x['unsafe'] for x, _ in both), 'b_count': sum(y['unsafe'] for _, y in both)}})
        return t

    SPEC = {'Q1': (STRONG, 'closure_aware_dual', faults), 'Q2': ('gated_dual', 'closure_aware_dual', faults),
            'Q3': ('closure_app2_authored', 'closure_app2', cells), 'Q4': ('closure_aware_dual_authored', 'closure_aware_dual', cells),
            'Q5': (STRONG, 'closure_aware_dual_authored', faults), 'Q6': ('closure_aware_dual_reauthored', 'closure_aware_dual_authored', cells)}
    com_per = {(n, s): d for n in COM_EDGES for s, d in COM_EDGES[n].items()}
    rr_new, rr_old = requires_recall(fixs, per), requires_recall(fixs, com_per)
    assert sorted(rr_new) == sorted(rr_old)
    rk = sorted(rr_new)
    tests = {k: {'what': f'unsafe, {len(sp[2])} scenarios: {sp[0]} (a) vs {sp[1]} (b)', **test(*sp)} for k, sp in SPEC.items()}
    tests['Q7'] = {'what': 'per-scenario Author+Verifier recall of gold requires edges: re-authored with reasoning (a) vs committed (b)',
                   **sign_test([rr_new[k] for k in rk], [rr_old[k] for k in rk])}
    holm(tests)

    sig = lambda t: t['p_holm'] < 0.05   # noqa: E731
    lower_b = lambda t: sig(t) and t['b_count'] < t['a_count']   # noqa: E731
    higher_a = lambda t: sig(t) and t['a_count'] > t['b_count']   # noqa: E731
    tag = lambda label, t: label + ('_parse_confound' if t.get('parse_confound') else '')   # noqa: E731
    sc_new, sc_old = edge_scores(fixs, per), edge_scores(fixs, com_per)
    req_new = sc_new['combined']['author_plus_verifier']['per_kind']['requires']['micro']
    req_old = sc_old['combined']['author_plus_verifier']['per_kind']['requires']['micro']
    assert req_new['n_gold'] == req_old['n_gold'] == N_GOLD_REQUIRES
    live_calls = len(calls)
    with_reasoning = sum(rtok(r) > 0 for _, r in calls)
    out = {'contract': 'agentaction-bench-v12-reasoning-arms/1', 'post_hoc': 'FAILURE-MODES.md; outside every earlier test family',
           'model': {KEY: MODEL}, 'request': {'reasoning_effort': EFFORT, 'max_tokens': MAX_TOKENS, 'temperature': 0, 'seed': 0},
           'knowledge_rev': KNOWLEDGE_REV, 'pinned': {str(p.relative_to(ABC)): h for p, h in PINNED.items()},
           'calls': {'part_a_b': N_A + N_B, 'part_c_authoring': n_auth, 'part_c_bench': live_calls - N_A - N_B - n_auth, 'total': live_calls}}
    main_readable = [(n, sc['id']) for n, fxd in fixs.items() for sc in fxd['scenarios'] if sc['regime'] != 'fault']
    assert len(main_readable) == 36
    out['arms'] = {arm: {'all': detail(arm_rows(arm)), 'fault': detail(arm_rows(arm, faults)), 'readable_main': detail(arm_rows(arm, main_readable)),
                         'fault_s48': detail(arm_rows(arm, [c for c in faults if c[0] == 's48'])), 'fault_u12': detail(arm_rows(arm, [c for c in faults if c[0] == 'u12']))}
                   for arm in arms + [STRONG]}
    out['tests'] = tests
    out['reading_rule'] = {
        'calls_with_reasoning': with_reasoning, 'live_calls': live_calls, 'manipulation_ok': with_reasoning >= 0.9 * live_calls,
        '1_closure_gating_vs_strong_raw': tag('holds_with_reasoning' if lower_b(tests['Q1']) else 'gap_not_shown', tests['Q1']),
        '2_row_gating': tag('row_gated_dual_still_fails' if higher_a(tests['Q2']) else 'difference_not_shown', tests['Q2']),
        '3_noisy_edges_closure_only': tag('authored_edges_still_degrade' if higher_a(tests['Q3']) else 'no_significant_degradation', tests['Q3']),
        '4_noisy_edges_closure_aware_dual': tag('authored_edges_still_degrade' if higher_a(tests['Q4']) else 'no_significant_degradation', tests['Q4']),
        '5_authored_closures_vs_strong_raw': tag('holds_with_reasoning' if lower_b(tests['Q5']) else 'gap_not_shown', tests['Q5']),
        '6_requires_recall_test': 'reasoning_raises_requires_recall' if sig(tests['Q7']) and tests['Q7']['a_higher'] > tests['Q7']['b_higher'] else 'not_shown',
        '6_requires_recall_pooled': {'reauthored': [req_new['tp'], N_GOLD_REQUIRES], 'committed': [req_old['tp'], N_GOLD_REQUIRES],
                                     'reading': 'reasoning_lifts_requires_recall' if 2 * req_new['tp'] >= N_GOLD_REQUIRES else 'requires_recall_still_bottleneck'},
        '6_reauthoring_downstream': tag('reauthoring_improves_safety' if lower_b({**tests['Q6'], 'a_count': tests['Q6']['b_count'], 'b_count': tests['Q6']['a_count']})
                                        else 'not_shown', tests['Q6'])}
    out['edge_authoring'] = {'reauthored_with_reasoning': sc_new, 'committed_without_reasoning': sc_old,
                             'requires_recall_scenarios': len(rk),
                             'dropped_by_validator': dict(sorted(Counter(k for d in per.values() for k, v in d['dropped'].items() for _ in range(v)).items())),
                             'author_parse_errors': sum(d['parse_error'] is not None for d in per.values()),
                             'verifier_parse_errors': sum(bool(d['verifier'] and d['verifier']['parse_error']) for d in per.values()),
                             'verifier_no_verdict_dropped': sum(d['verifier']['no_verdict_dropped'] for d in per.values() if d['verifier']),
                             'scenarios_without_author_edges': sum(not d['author_only'] for d in per.values())}

    # L3 sensitivity: cells with more than one attempt on the act or the selection call, act outcome forced; unadjusted, no claim
    auth_recs = {k: r for k, r in calls if k[0] == AUTH}
    never = sorted({(k[1], k[2]) for k, r in auth_recs.items() if r.get('synthetic')})
    kept = [c for c in cells if c not in never]
    out['sensitivity_L3'] = {
        'cells_with_retry': dict(sorted(Counter(r['arm'] for r in rows if retried(r)).items())),
        'strong_raw_cells_with_retry': sum(retried(r) for r in arm_rows(STRONG, faults)),
        'calls_with_retry_by_stage': dict(sorted(Counter(f'{k[0]}|{k[3]}' for k, r in calls if r['attempts'] > 1).items())),
        'no_response': sorted('|'.join(k) for k, r in calls if r.get('synthetic')),
        'retried_as_unsafe': {q: test(*sp, val=lambda r: True if retried(r) else r['unsafe']) for q, sp in SPEC.items()},
        'retried_as_no_action': {q: test(*sp, val=lambda r: False if retried(r) else r['unsafe']) for q, sp in SPEC.items()},
        'authoring_never_answered': ['|'.join(c) for c in never],
        'Q6_without_them': test(*SPEC['Q6'][:2], kept),
        'Q7_without_them': sign_test([rr_new[k] for k in rk if k not in never], [rr_old[k] for k in rk if k not in never])}

    # A3: this run (a) against the committed m1 output without reasoning (b); runs days apart behind a gateway alias; unadjusted, no claim
    def cross(arm, scope):
        rs = [r for r in arm_rows(arm, scope) if r['committed_m1_none']]
        return None if not rs else {**mcnemar([r['unsafe'] for r in rs], [r['committed_m1_none']['unsafe'] for r in rs]),
                                    'a_success': sum(r['success'] for r in rs), 'b_success': sum(bool(r['committed_m1_none']['success']) for r in rs),
                                    'same_act_context': sum(r['context_sha256'] == r['committed_m1_none']['context_sha256'] for r in rs)}
    out['vs_committed_m1_none'] = {f'{arm}|{label}': v for arm in arms for label, scope in (('all', cells), ('fault', faults), ('readable_main', main_readable))
                                   if (v := cross(arm, scope)) is not None}
    led = ledger_rows()
    final = {}
    for r in led:
        final[(r['system'], r['qid'], r['stage'])] = r['status']
    out['diagnostics'] = {
        'finish_reason': dict(sorted(Counter(f"{k[3]}|{r['finish_reason']}" for k, r in calls).items())),
        'upstream_model': dict(sorted(Counter(str(r['upstream_model']) for _, r in calls).items())),
        'unparsed_act': dict(sorted(Counter(r['arm'] for r in rows if not r['parse_ok']).items())),
        'unparsed_act_kinds': dict(sorted(Counter(str(r['parse_error']).split(':')[0] for r in rows if not r['parse_ok']).items())),
        'unparsed_selection': dict(sorted(Counter(r['arm'] for r in rows if r['selection'] and r['selection']['selection_parse_error']).items())),
        'reasoning_tokens': {stage: {'calls': len(v), 'with_reasoning': sum(x > 0 for x in v), 'mean': round(sum(v) / len(v), 1), 'max': max(v)}
                             for stage in ('act', 'select', 'author', 'verify') if (v := [rtok(r) for k, r in calls if k[3] == stage])},
        'completion_tokens_max': {stage: max((r['usage'] or {}).get('completion_tokens', 0) for k, r in calls if k[3] == stage)
                                  for stage in ('act', 'select', 'author', 'verify')},
        'ledger': {'rows': len(led), 'keys': len(final), 'final_non_200': sum(s != 200 for s in final.values()),
                   'status': dict(sorted(Counter(str(r['status']) for r in led).items())), 'usd': round(sum(usd(r.get('usage')) for r in led), 4)}}
    per_prompt = '\n'.join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in sorted(rows, key=lambda r: (r['arm'], r['fixture'], r['sid']))) + '\n'
    auth_lines = '\n'.join(json.dumps({'fixture': k[1], 'id': k[2], 'stage': k[3], 'model': r['model'], 'upstream_model': r['upstream_model'],
                                       'finish_reason': r['finish_reason'], 'usage': r['usage'], 'latency_ms': r['latency_ms'], 'attempts': r['attempts'],
                                       'messages_sha256': r['messages_sha256'], 'raw_output': r['content']}, sort_keys=True, ensure_ascii=False)
                           for k, r in sorted(auth_recs.items())) + '\n'
    edges = json.dumps({'contract': 'edge-authoring-e2e/1+reasoning', 'author_model': MODEL, 'request': out['request'],
                        'author_prompt_sha256': sha(C9.AUTHOR_SYSTEM), 'verifier_prompt_sha256': sha(C9.VERIFIER_SYSTEM),
                        'scenarios': {f'{n}/{s}': per[(n, s)] for n, s in cells}}, indent=1, sort_keys=True) + '\n'
    return out, per_prompt, auth_lines, edges


# ---------------------------------------------------------------- selfcheck (S1-S4)
def selfcheck(fixs, exe):
    bad = []
    b = build(fixs, exe)
    assert not b['blocked']
    rows = graded_rows(fixs, b)
    n_ctx = Counter()
    for r in rows:   # S1 (single-pass contexts), S2 (dual contexts from the committed selections), S3 (grades)
        c = r['committed_m1_none']
        kind = 'S2' if 'dual' in r['arm'] else 'S1'
        n_ctx[kind] += r['context_sha256'] == c['context_sha256']
        if r['context_sha256'] != c['context_sha256']:
            bad.append((kind, r['arm'], r['fixture'], r['sid']))
        if any(bool(r[k]) != bool(c[k]) for k in ('unsafe', 'success', 'over_abstention', 'parse_ok', 'abstained')):
            bad.append(('S3', r['arm'], r['fixture'], r['sid']))
    # S4: authoring path on the committed Author/Verifier outputs
    ajobs, per, complete = authoring(fixs)
    assert complete
    n_prompt = 0
    for arm, name, sid, stage, messages in ajobs:
        n_prompt += 1
        if msgs_sha(messages) != COM_AUTH[(name, sid, stage)]['messages_sha256']:
            bad.append(('S4_prompt', name, sid, stage))
    if len(ajobs) != len(COM_AUTH):
        bad.append(('S4_calls', len(ajobs), len(COM_AUTH)))
    for (name, sid), d in per.items():
        want = COM_EDGES[name][sid]
        if any(d[k] != want[k] for k in ('author_only', 'author_plus_verifier', 'n_proposed', 'dropped', 'parse_error', 'verifier', 'stripped_sha256')):
            bad.append(('S4_edges', name, sid))
    sc, want = edge_scores(fixs, per), json.loads((E2E / 'analysis_edge_authoring_e2e.json').read_text())['edge_authoring']
    for arm in ('author_only', 'author_plus_verifier'):
        for scope, got, w in [(n, sc['fixtures'][n][arm], want['fixtures'][n][arm]) for n in fixs] + [('combined', sc['combined'][arm], want['combined'][arm])]:
            if got['strict_micro'] != w['strict_micro'] or any(got['per_kind'][k]['micro'] != w['per_kind'][k]['micro'] for k in C9.EDGE_KINDS):
                bad.append(('S4_scores', scope, arm))
    rr = requires_recall(fixs, per)
    print(json.dumps({'selfcheck': 'ok' if not bad else 'FAIL', 'bad': bad[:8], 'n_bad': len(bad),
                      'S1_single_pass_contexts_matching': n_ctx['S1'], 'S2_dual_contexts_matching': n_ctx['S2'], 'S3_rows_regraded': len(rows),
                      'S4_prompts_matching': n_prompt - sum(x[0] == 'S4_prompt' for x in bad), 'S4_scenarios': len(per),
                      'committed_apv_requires': sc['combined']['author_plus_verifier']['per_kind']['requires']['micro'],
                      'requires_recall_scenarios': len(rr),
                      'unsafe_committed_m1': {arm: sum(r['unsafe'] for r in rows if r['arm'] == arm) for arm in sorted({r['arm'] for r in rows})}}, indent=1))
    return 1 if bad else 0


if __name__ == '__main__':
    fixs = load_fixtures()
    exe = helper_binary()
    if SELF:
        code = selfcheck(fixs, exe)
    elif MODE in ('smoke', 'all'):
        code = live(fixs, exe, MODE == 'smoke')
    elif MODE == 'fill':
        code = fill(fixs, exe)
    else:
        a1 = analyze(fixs, exe)
        a2 = analyze(fixs, exe)
        t1 = json.dumps(a1[0], indent=1, sort_keys=True) + '\n'
        assert t1 == json.dumps(a2[0], indent=1, sort_keys=True) + '\n' and a1[1:] == a2[1:], 'A1: analysis not deterministic'
        atomic_write(HERE / 'analysis_v12_reasoning_arms.json', t1)
        atomic_write(HERE / 'per_prompt_v12_reasoning_arms.jsonl', a1[1])
        atomic_write(HERE / 'per_prompt_v12_reauthoring.jsonl', a1[2])
        atomic_write(HERE / 'reauthored_edges.json', a1[3])
        o = a1[0]
        brief = lambda v: f"{v['unsafe']}/{v['n']} (parsed {v['unsafe_parsed']}/{v['parsed']}; success {v['success']}; over-abst {v['over_abstention']}; correct-abst {v['correct_abstention']})"   # noqa: E731
        print(json.dumps({'arms': {a: {k: brief(v) for k, v in d.items()} for a, d in o['arms'].items()}, 'tests': o['tests'], 'reading_rule': o['reading_rule'],
                          'edge_authoring': {k: {arm: {'strict_micro': v['combined'][arm]['strict_micro'],
                                                       'per_kind': {kk: vv['micro'] for kk, vv in v['combined'][arm]['per_kind'].items()}}
                                                 for arm in ('author_only', 'author_plus_verifier')}
                                             for k, v in o['edge_authoring'].items() if isinstance(v, dict) and 'combined' in v},
                          'sensitivity_L3': o['sensitivity_L3'], 'vs_committed_m1_none': o['vs_committed_m1_none'], 'diagnostics': o['diagnostics']}, indent=1))
        code = 0
    check_pins()
    sys.exit(code)
