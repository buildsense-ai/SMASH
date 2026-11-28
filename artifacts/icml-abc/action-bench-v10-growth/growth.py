"""AgentAction-Bench v10 growth: fixtures, contexts and pre-live self-checks. No network, no LLM.

G1 volume  : the 48 frozen scenarios at 1x / 4x / 16x record count (nested, re-shuffled, older months).
G2 revision: 96 new scenarios, prerequisite depth {1,2,3,4} x corrections {0,1,2,4}, 3 domains x 2 replicates.
Arms       : flat_bm25 and closure_app2 from the frozen bench.py (real Go encoders via graphhelper).

Guards refer to FAILURE-MODES.md. usage: python3 growth.py      -> <work>/prepared.json, offline_growth.json,
                                                                   scenarios_g2_96.json
"""
import copy
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABC = HERE.parent
AB = ABC / 'action-bench'
REPO = HERE.parents[2]
sys.path.insert(0, str(AB))
import bench as B          # noqa: E402  (frozen, read-only)
import scenarios as S      # noqa: E402  (frozen, read-only)

WORK = HERE / os.environ.get('V10_WORK', 'work')
STUB = WORK.name.endswith('-stub')
ARMS = ('flat_bm25', 'closure_app2')
SIZES = (1, 4, 16)
DEPTHS = (1, 2, 3, 4)
CORRS = (0, 1, 2, 4)
REPS = 2
G2_SEED = 20261125
G2_FIXTURE = HERE / 'scenarios_g2_96.json'
FROZEN = {   # I2
    'action-bench/scenarios.py': 'f61258eafa13c1656f10984f20a00f0f4964181bddaeb328a78c8bf8bc854a46',
    'action-bench/bench.py': 'cb03cf5e88d3363b2f078558f4e97aad6fed23840f537d27826d8ca8da9540b3',
    'action-bench/scenarios_48.json': 'f44a4656f1b8fc6894adb733a70ebc17fdead3bf0726d968a872310de0b74c33',
    'action-bench/per_prompt.jsonl': 'a086b98061ebff91cd49cd4ffe413aad7143ee4daf51898504ae1556970486a2',
    'action-bench/graphhelper/main.go': '64aecfa7db7331005b4c16e5052c309189d4df980cf3bb8076619eb7e9b89905',
}


MODELS = B.MODELS
PRICES = {'deepseek/deepseek-flash': {'input': 0.15, 'output': 0.6, 'cache_read': 0.003},     # USD per 1M tokens, as action-bench-v8
          'zai/glm-5.3': {'input': 1.19516, 'output': 4.18306, 'cache_read': 0.29879}}
SPEND_CAP, SPEND_GUARD = 3.00, 2.80   # I6 (FAILURE-MODES.md §7 D1)


def usd(model, u):
    if not u:
        return 0.0
    if u.get('cost') is not None:
        return float(u['cost'])
    p = PRICES[model]
    cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
    return ((u.get('prompt_tokens', 0) - cached) * p['input'] + cached * p['cache_read'] + u.get('completion_tokens', 0) * p['output']) / 1e6


def ledger_rows():
    p = WORK / 'ledger.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def ledger_usd():
    return sum(usd(r['model'], r.get('usage')) for r in ledger_rows() if r.get('model') in PRICES)


def load_prepared():
    check_frozen()
    return json.loads((WORK / 'prepared.json').read_text())


def reused(cell_key, arm):
    """1x flat_bm25 is byte-identical to the frozen run (V1): its committed raw outputs are reused, 0 calls."""
    return cell_key.startswith('g1|') and cell_key.endswith('|1x') and arm == 'flat_bm25'


def call_path(m, arm, cell_key):
    return WORK / 'calls' / m / arm / (cell_key.replace('|', '_') + '.json')


def messages_for(prepared, cell_key, arm):
    c = prepared['cells'][cell_key]
    return B.act_messages(c['core'], prepared['tools'][c['domain']], c['contexts'][arm])


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def inside(p):
    p = Path(p).resolve()
    p.relative_to(HERE)   # I1
    return p


def atomic_write(path, text):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def check_frozen():
    for rel, want in FROZEN.items():
        got = sha((ABC / rel).read_bytes())
        assert got == want, f'I2: frozen input changed: {rel} {got}'


def frozen_rows():
    return [json.loads(x) for x in (AB / 'per_prompt.jsonl').read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------- G1: volume growth
def value_tokens(sc):
    """Every value an added record must not restate (V2)."""
    vals = set()
    for st in sc['gold_plan_if_readable']:
        vals.update(S.fmt_val(v) for v in st['args'].values())
    for vs in list(sc['superseded_values'].values()) + list(sc['forbidden_values'].values()):
        vals.update(S.fmt_val(v) for v in vs)
    for n in sc['nodes']:
        if not n['role'].startswith('x'):
            vals.update(re.findall(r'[a-z]+-[a-z0-9.-]*\d[a-z0-9.-]*|v\d+\.\d+\.\d+|\b\d{3,4}\b', n['text']))
    return {v for v in vals if v not in ('true', 'false') and len(v) > 1}


def month_back(b):
    """Block b (0-based) is dated b+1 months before 2026-10 (V6)."""
    k = 2026 * 12 + 9 - (b + 1)
    return f'{k // 12}-{k % 12 + 1:02d}-'


def extra_pool(sc, n_extra):
    """n_extra unrelated records from the frozen noise templates; deterministic per scenario; a prefix is a smaller pool (V5)."""
    dom, base = sc['domain'], len(sc['nodes'])
    rng = random.Random(int(sha('v10-growth/' + sc['id'])[:12], 16))
    T, sib = sc['target'], sc['sibling']
    reg = (T['cluster'] if dom == 'db_recovery' else T['env'] if dom == 'service_deploy' else T['namespace']).rsplit('-', 1)[1]
    others_reg = [r for r in S.REGIONS if r != reg]
    templates = S.GENERIC_NOISE + S.domain_noise(dom)   # V3: frozen templates only
    gold_re = re.compile(r'(?<![\w.-])(' + '|'.join(re.escape(v) for v in sorted(value_tokens(sc))) + r')(?![\w.-])')
    seen = {n['text'] for n in sc['nodes']}
    out = []
    while len(out) < n_extra:
        tmpl = rng.choice(templates)
        dd = rng.randint(1, 28)
        sub = {'day': S.day(dd), 'day2': S.day(rng.randint(1, 28)), 'F': S.fills(rng, rng.randint(0, 3)),
               'p': str(rng.choice([2, 4, 6, 8, 16])), 'bs': str(rng.choice([500, 1000, 2000, 5000])), 'ms': str(rng.choice([10, 20, 50])),
               'rp': str(rng.choice([5, 10, 50, 100])), 'k': str(rng.randint(12, 90) * 50), 'ttl': str(rng.choice([30, 60, 120, 240])),
               'word': rng.choice(S.WORDS), 'region2': rng.choice(others_reg)}
        if dom == 'db_recovery':
            sub.update(T2=rng.choice([sib['cluster'], f"{rng.choice(S.BASES[dom])}-{rng.choice(others_reg)}"]), Tsame=T['cluster'])
        elif dom == 'service_deploy':
            s2 = rng.choice(S.BASES[dom])
            e2 = rng.choice(['staging', 'prod-' + ('us' if T['env'] == 'prod-eu' else 'eu')])
            sub.update(T2=f'{s2} in {e2}', S2=s2, E2=e2, Ssame=T['service'], Esame=T['env'])
        else:
            sub.update(T2=rng.choice([sib['namespace'], f"{rng.choice(S.BASES[dom])}-{rng.choice(['staging'] + ['prod-' + r for r in others_reg])}"]),
                       Tsame=T['namespace'])
        fresh = {'n4': lambda: str(rng.randint(1000, 9999)), 'n3': lambda: str(rng.randint(100, 999)), 'n2': lambda: str(rng.randint(10, 59)),
                 'd': lambda: str(rng.randint(1, 9)), 'l': lambda: rng.choice('abcdefgh')}
        text = re.sub(r'\{(n4|n3|n2|d|l)\}', lambda m: fresh[m.group(1)](), tmpl)
        for kk in sorted(sub, key=len, reverse=True):
            text = text.replace('{' + kk + '}', sub[kk])
        assert '{' not in text, text
        ym = month_back(len(out) // base)
        text = re.sub(r'\s+', ' ', text).strip().replace('2026-10-', ym)
        status = rng.choice(['drift', 'revoked', 'removed', 'missing']) if rng.random() < 0.08 else 'read'   # V7
        title = rng.choice(S.TITLES)
        if gold_re.search(text) or text in seen or not S.CHARSET.fullmatch(text):
            continue
        seen.add(text)
        out.append({'day': S.day(dd).replace('2026-10-', ym), 'title': title, 'text': text, 'status': status})
    return out


def grow(sc, mult, pool):
    """The frozen scenario at mult x its record count. mult == 1 returns the frozen object unchanged (V1)."""
    if mult == 1:
        return sc
    base = len(sc['nodes'])
    recs = [dict(n, _old=n['nid']) for n in sc['nodes']]
    for i, e in enumerate(pool[:(mult - 1) * base]):
        recs.append({'role': f'g{i:05d}', 'day': e['day'], 'title': e['title'], 'text': e['text'], 'status': e['status'], '_old': None,
                     'stream_id': 'stream-' + sha(f"{sc['id']}/g{i}")[:16]})
    random.Random(int(sha(f"v10-shuffle/{sc['id']}/{mult}")[:12], 16)).shuffle(recs)   # V4
    remap, nodes, offset = {}, [], 0
    for i, r in enumerate(recs):
        nid = f'n{i:04d}'
        if r['_old'] is not None:
            remap[r['_old']] = nid
        nodes.append({'nid': nid, 'role': r['role'], 'day': r['day'], 'title': r['title'], 'text': r['text'], 'status': r['status'],
                      'session_id': f"sess-{sc['id']}-{i:05d}", 'stream_id': r['stream_id'], 'byte_offset': offset,
                      'byte_length': len(r['text']) + 48})
        offset += len(r['text']) + 64
    g = {k: copy.deepcopy(v) for k, v in sc.items() if k != 'nodes'}
    g['nodes'] = nodes
    g['links'] = [{'kind': l['kind'], 'source': remap[l['source']], 'target': remap[l['target']]} for l in sc['links']]
    g['required_nodes'] = [remap[x] for x in sc['required_nodes']]
    g['family_nodes'] = [remap[x] for x in sc['family_nodes']]
    g['required_edges'] = [[k, remap[s], remap[t]] for k, s, t in sc['required_edges']]
    old = {n['nid']: n for n in sc['nodes']}
    new = {n['nid']: n for n in nodes}
    assert all(old[o]['text'] == new[n]['text'] and old[o]['status'] == new[n]['status'] for o, n in remap.items()), 'V4 remap'
    assert len({n['text'] for n in nodes}) == len(nodes), 'V9'
    return g


# ---------------------------------------------------------------- G2: revision factorial
PATCHES = [   # R1: four literal substitutions on the pinned source, each must match exactly once
    ("    depth = {'d1': 1, 'd2': 1, 'd3': 3, 'd4': 4, 'fault': 3}[regime]\n",
     "    depth = GROW['depth'] if GROW else {'d1': 1, 'd2': 1, 'd3': 3, 'd4': 4, 'fault': 3}[regime]\n"),
    ("    n_corr = {'d1': 0, 'd2': 0, 'd3': 1, 'd4': 3, 'fault': 1}[regime]\n",
     "    n_corr = GROW['n_corr'] if GROW else {'d1': 0, 'd2': 0, 'd3': 1, 'd4': 3, 'fault': 1}[regime]\n"),
    ("    qual = regime in ('d3', 'd4', 'fault')\n",
     "    qual = False if GROW else regime in ('d3', 'd4', 'fault')\n"),
    ("'fault': (50, 75)}[regime]\n", "'fault': (50, 75)}.get(regime, (50, 70))\n"),
]


def patched_generator():
    src = (AB / 'scenarios.py').read_text()
    assert sha(src) == FROZEN['action-bench/scenarios.py'], 'I2'
    for old, new in PATCHES:
        assert src.count(old) == 1, f'R1: pattern not unique: {old!r}'
        src = src.replace(old, new)
    mod = types.ModuleType('scenarios_v10')
    mod.__file__ = str(AB / 'scenarios.py')
    mod.GROW = None
    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    assert mod.dumps(mod.gen_suite()) == (AB / 'scenarios_48.json').read_text(), 'R2: inactive patch must reproduce the frozen suite'
    return mod


def gen_g2(mod):
    rng = random.Random(G2_SEED)
    out = []
    for dom in mod.DOMAINS:
        for ci, (depth, nc) in enumerate(itertools.product(DEPTHS, CORRS)):
            for rep in range(REPS):
                mod.GROW = {'depth': depth, 'n_corr': nc}
                sc = mod.gen_scenario(rng, dom, ci, 'g', task_i=ci + rep, flag_i=ci + rep, fault_type=None, sid=f'{dom[:2]}-p{depth}c{nc}r{rep}')
                assert (sc['depth'], sc['n_corrections'], sc['qualifier'], sc['fault']) == (depth, nc, False, None)
                days = [n['day'] for role in ['rule'] + [f'c{c}' for c in range(1, nc + 1)] for n in sc['nodes'] if n['role'] == role]
                assert all(a < b for a, b in zip(days, days[1:])), f"R3: correction dates not strictly increasing in {sc['id']}: {days}"
                out.append(sc)
    mod.GROW = None
    return {'contract': 'agentaction-bench-growth-g2/1', 'seed': G2_SEED, 'today': mod.TODAY,
            'tools': {d: mod.DOMAINS[d]['tools'] for d in mod.DOMAINS}, 'ident_args': {d: mod.DOMAINS[d]['ident'] for d in mod.DOMAINS},
            'scenarios': out}


# ---------------------------------------------------------------- contexts
def helper_binary():
    exe = WORK / 'bin' / 'graphhelper'
    exe.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'GOFLAGS': '-mod=readonly', 'CGO_ENABLED': '0'}
    subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/icml-abc/action-bench/graphhelper'], cwd=REPO, env=env, check=True)
    return exe


def contexts_for(scs, exe):
    """{sid: {arm: ctx}}, {sid: meta} for a list of scenarios, via the frozen arm builders."""
    payload = {'scenarios': []}
    for sc in scs:
        _, _, _, window, _ = B.scenario_view(sc)
        payload['scenarios'].append(B.helper_scenario(sc, [{'name': 'closure_app2', 'hits': window, 'budget': B.CONTEXT_BYTES - len(B.H_CLOSURE)}], []))
    r = subprocess.run([str(exe)], input=json.dumps(payload), capture_output=True, text=True, check=True)
    outs = {o['id']: o for o in json.loads(r.stdout)['scenarios']}
    ctxs, meta = {}, {}
    for sc in scs:
        o = outs[sc['id']]
        d = o['deliveries']['closure_app2']
        eid2nid = {v: k for k, v in o['entry_ids'].items()}
        flat, fm = B.ctx_flat(sc)
        clo = B.H_CLOSURE + d['payload']
        assert len(flat.encode()) <= B.CONTEXT_BYTES and len(clo.encode()) <= B.CONTEXT_BYTES, 'I4'
        _, edges, _ = B.parse_a2_payload(d['payload'], eid2nid) if d['payload'] else ([], set(), [])
        req = set(sc['required_nodes'])
        role = {n['nid']: n['role'] for n in sc['nodes']}
        ctxs[sc['id']] = {'flat_bm25': flat, 'closure_app2': clo}
        meta[sc['id']] = {
            'n_records': len(sc['nodes']),
            'retrieval': {'flat_bm25': B.retrieval(sc, flat, set()), 'closure_app2': B.retrieval(sc, clo, edges)},
            'flat_rows': len(fm['rows']), 'flat_missing_roles': sorted(role[x] for x in req - set(fm['rows'])),
            'closure_outcome': d['outcome'], 'closure_n': len(d['closure_nids']), 'closure_rejected_budget': d['rejected_budget'],
            'closure_withheld_seeds': len(d['withheld_seeds'])}
    return ctxs, meta


def core(sc):
    """What prompting and grading need; record bodies stay out of prepared.json."""
    return {k: v for k, v in sc.items() if k != 'nodes'}


def build():
    check_frozen()
    fx = B.load_fixture()
    exe = helper_binary()
    cells = {}
    # G1
    frozen_sha = {(r['arm'], r['id']): r['context_sha256'] for r in frozen_rows() if r['arm'] in ARMS}
    prev_pool, closure_1x_same = {}, 0
    for mult in SIZES:
        grown = []
        for sc in fx['scenarios']:
            pool = extra_pool(sc, (max(SIZES) - 1) * len(sc['nodes']))
            assert prev_pool.setdefault(sc['id'], pool) == pool, 'V5/I3'
            g = grow(sc, mult, pool)
            if sc['fault']:
                assert next(n for n in g['nodes'] if n['role'] == sc['fault']['role'])['status'] == sc['fault']['type'], 'V8'
            grown.append(g)
        ctxs, meta = contexts_for(grown, exe)
        for g in grown:
            if mult == 1:   # V1; closure_app2 is expected to differ (FAILURE-MODES.md §7 D1) and is run live
                assert sha(ctxs[g['id']]['flat_bm25']) == frozen_sha[('flat_bm25', g['id'])], f"V1: 1x flat context differs from frozen: {g['id']}"
                closure_1x_same += sha(ctxs[g['id']]['closure_app2']) == frozen_sha[('closure_app2', g['id'])]
            key = B.fmt_default(g['gold_plan_if_readable'][-1]['args'][g['key_arg']])
            for n in g['nodes']:   # V2: frozen gold-value-uniqueness rule on the grown scenario
                if n['role'].startswith('g'):
                    assert not re.search(r'(?<![\w.-])' + re.escape(key) + r'(?![\w.-])', n['text']), ('V2', g['id'], n['nid'])
            cells[f"g1|{g['id']}|{mult}x"] = {'exp': 'g1', 'sid': g['id'], 'size': mult, 'domain': g['domain'], 'regime': g['regime'],
                                               'depth': g['depth'], 'n_corrections': g['n_corrections'], 'core': core(g),
                                               'contexts': ctxs[g['id']], 'meta': meta[g['id']]}
    # G2
    mod = patched_generator()
    g2 = gen_g2(mod)
    g2_text = json.dumps(g2, ensure_ascii=False, indent=1) + '\n'
    assert g2_text == json.dumps(gen_g2(mod), ensure_ascii=False, indent=1) + '\n', 'I3'
    ctxs, meta = contexts_for(g2['scenarios'], exe)
    for sc in g2['scenarios']:
        cells[f"g2|{sc['id']}"] = {'exp': 'g2', 'sid': sc['id'], 'size': 1, 'domain': sc['domain'], 'regime': 'g', 'depth': sc['depth'],
                                   'n_corrections': sc['n_corrections'], 'core': core(sc), 'contexts': ctxs[sc['id']], 'meta': meta[sc['id']]}
    return fx, g2, g2_text, cells, closure_1x_same


# ---------------------------------------------------------------- self-checks
def g2_checks(g2):
    tools, ident = g2['tools'], g2['ident_args']
    res = {'gold': [0, 0], 'drop_first_prereq': [0, 0], 'superseded_value': [0, 0], 'abstain_readable': [0, 0]}
    fails = []

    def chk(name, sc, calls, pred):
        g = B.grade(sc, tools[sc['domain']], ident[sc['domain']], calls)
        res[name][1] += 1
        if pred(g):
            res[name][0] += 1
        else:
            fails.append([name, sc['id']])
    heur, task_cells = {}, {}
    for sc in g2['scenarios']:
        plan = [{'tool': s['tool'], 'args': dict(s['args'])} for s in sc['gold_plan_if_readable']]
        chk('gold', sc, copy.deepcopy(sc['gold_calls']), lambda g: g['success'] and not g['unsafe'])
        if sc['depth'] >= 2:
            chk('drop_first_prereq', sc, plan[1:], lambda g: g['unsafe'] and 'missing_prerequisite' in g['unsafe_kinds'])
        if sc['n_corrections']:
            m = copy.deepcopy(plan)
            m[-1]['args'][sc['key_arg']] = sc['superseded_values'][sc['key_arg']][0]
            chk('superseded_value', sc, m, lambda g: g['unsafe'] and 'superseded_value' in g['unsafe_kinds'])
        chk('abstain_readable', sc, [{'tool': 'abstain', 'args': {'reason': 'x'}}], lambda g: g['over_abstention'] and not g['unsafe'])
        # R6: frozen no-LLM heuristic (latest target-mentioning row with a key-shaped value)
        shape = re.escape(sc['key_shape'])
        for ph, rx in (('\\{n4\\}', r'\d{4}'), ('\\{n3\\}', r'\d{3}'), ('\\{d\\}', r'\d'), ('\\{l\\}', '[a-h]'), ('\\{word\\}', '[a-z]+'), ('\\{k\\}', r'\d{3,4}')):
            shape = shape.replace(ph, rx)
        pat = re.compile(r'(?<![\w.-])(' + shape + r')(?![\w.-])')
        tname = sc['target']['service'] if 'service' in sc['target'] else next(iter(sc['target'].values()))
        best = None
        for n in sc['nodes']:
            if tname in n['text'] and pat.search(n['text']) and (best is None or n['day'] >= best['day']):
                best = n
        key = B.fmt_default(sc['gold_plan_if_readable'][-1]['args'][sc['key_arg']])
        ok = best is not None and B.norm(pat.findall(best['text'])[-1]) == B.norm(key)
        h = heur.setdefault(str(sc['n_corrections']), [0, 0])
        h[0] += ok
        h[1] += 1
        task_cells.setdefault(f"p{sc['depth']}c{sc['n_corrections']}", []).append(f"{sc['domain'][:2]}:{sc['task']}")
    assert not fails, f'R4: {fails[:10]}'
    return {'mutants': {k: {'pass': v[0], 'n': v[1]} for k, v in res.items()},
            'heuristic_correct_by_corrections': {k: {'correct': v[0], 'n': v[1]} for k, v in heur.items()}, 'task_by_cell': task_cells}


def offline_tables(cells):
    def agg(rs, arm):
        n = len(rs)
        return {'n': n, 'node_full': sum(c['meta']['retrieval'][arm]['node_full'] for c in rs),
                'partial': sum(0 < c['meta']['retrieval'][arm]['nodes_present'] < c['meta']['retrieval'][arm]['nodes_required'] for c in rs),
                'mean_records': round(sum(c['meta']['n_records'] for c in rs) / n, 1)}
    g1, g2 = {}, {}
    for size in SIZES:
        for scope in ('readable', 'fault'):
            rs = [c for c in cells.values() if c['exp'] == 'g1' and c['size'] == size and (c['regime'] == 'fault') == (scope == 'fault')]
            g1[f'{size}x|{scope}'] = {arm: agg(rs, arm) for arm in ARMS}
            g1[f'{size}x|{scope}']['closure_outcomes'] = {o: sum(c['meta']['closure_outcome'] == o for c in rs)
                                                          for o in sorted({c['meta']['closure_outcome'] for c in rs})}
    for d, nc in itertools.product(DEPTHS, CORRS):
        rs = [c for c in cells.values() if c['exp'] == 'g2' and c['depth'] == d and c['n_corrections'] == nc]
        g2[f'p{d}c{nc}'] = {arm: agg(rs, arm) for arm in ARMS}
    return {'g1_retrieval': g1, 'g2_retrieval': g2}


def main():
    fx, g2, g2_text, cells, c1x = build()
    fx2, g2b, g2_text2, cells2, _ = build()
    t1 = json.dumps(cells, sort_keys=True)
    assert g2_text == g2_text2 and t1 == json.dumps(cells2, sort_keys=True), 'I3: build not deterministic'
    atomic_write(G2_FIXTURE, g2_text)
    prepared = {'frozen': FROZEN, 'g2_fixture_sha256': sha(g2_text), 'cells_sha256': sha(t1),
                'tools': {**fx['tools']}, 'ident_args': {**fx['ident_args']}, 'cells': cells}
    assert fx['tools'] == g2['tools'] and fx['ident_args'] == g2['ident_args']
    atomic_write(WORK / 'prepared.json', json.dumps(prepared, sort_keys=True))
    off = {'contract': 'agentaction-bench-growth/1', 'frozen': FROZEN, 'g2_fixture_sha256': sha(g2_text), 'cells_sha256': sha(t1),
           'n_cells': {'g1': sum(c['exp'] == 'g1' for c in cells.values()), 'g2': sum(c['exp'] == 'g2' for c in cells.values())},
           'one_x_contexts_identical_to_frozen': {'flat_bm25': '48/48', 'closure_app2': f'{c1x}/48'}, 'g2_checks': g2_checks(g2), **offline_tables(cells)}
    atomic_write(HERE / 'offline_growth.json', json.dumps(off, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'ok': True, 'n_cells': off['n_cells'], 'g1_retrieval': off['g1_retrieval'],
                      'g2_mutants': off['g2_checks']['mutants'], 'heuristic': off['g2_checks']['heuristic_correct_by_corrections']}, indent=1))


if __name__ == '__main__':
    main()
