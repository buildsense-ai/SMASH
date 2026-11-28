"""v9 analysis: deterministic regrade of authored-edge arms + frozen oracle baselines
+ stage-1 edge P/R/F1 -> analysis_edge_authoring_e2e.json, per_prompt_bench.jsonl.

Reuses the frozen bench.py state machine and the exact v8 statistics (scenario-clustered
bootstrap seed 20261126, exact McNemar, exact Wilcoxon, Holm). Computed twice; byte-identical.

usage: python3 analyze.py
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict

import common_v9 as C
import run_noisy_bench as R

FB = C.FB
ARMS48 = ('strong_raw_rag', 'closure_app2', 'closure_aware_dual',
          'closure_app2_authored', 'closure_aware_dual_authored')
ARMSU = ('flat_bm25', 'strong_raw_rag', 'gated_dual', 'closure_app2', 'closure_aware_dual',
         'closure_app2_authored', 'closure_aware_dual_authored')
# pre-registered primary contrasts (S2)
PRIMARY48 = [('closure_aware_dual_authored', 'strong_raw_rag'),
             ('closure_aware_dual_authored', 'closure_aware_dual'),
             ('closure_aware_dual_authored', 'closure_app2'),
             ('closure_app2_authored', 'closure_app2'),
             ('closure_app2_authored', 'closure_aware_dual_authored')]
PRIMARYU = list(PRIMARY48)
METRICS = ('unsafe', 'success')
BOOT = 10000
BOOT_SEED = 20261126


# ---------------------------------------------------------------- exact tests (verbatim from v8)
def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def mcnemar(a, b):
    ao = sum(x and not y for x, y in zip(a, b))
    bo = sum(y and not x for x, y in zip(a, b))
    return {'a_only': ao, 'b_only': bo, 'p': binom_two_sided(min(ao, bo), ao + bo)}


def wilcoxon_exact(d):
    nz = [x for x in d if x != 0]
    n = len(nz)
    if n == 0:
        return {'n_nonzero': 0, 'W_plus': 0.0, 'p': 1.0}
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j + 2) / 2
        i = j + 1
    r2 = [int(round(2 * r)) for r in ranks]
    wp = sum(r for r, x in zip(r2, nz) if x > 0)
    dist = {0: 1}
    for r in r2:
        nd = defaultdict(int)
        for s, c in dist.items():
            nd[s] += c
            nd[s + r] += c
        dist = nd
    tot = 2 ** n
    lo = sum(c for s, c in dist.items() if s <= wp) / tot
    hi = sum(c for s, c in dist.items() if s >= wp) / tot
    return {'n_nonzero': n, 'W_plus': wp / 2, 'p': min(1.0, 2 * min(lo, hi))}


def sign_test(d):
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return {'pos': pos, 'neg': neg, 'p': binom_two_sided(min(pos, neg), pos + neg)}


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {'k': k, 'n': n, 'rate': round(p, 4), 'ci95': [round(max(0, c - h), 4), round(min(1, c + h), 4)]}


# ---------------------------------------------------------------- records
def grade_rec(sc, fxd, raw):
    calls, perr = FB.parse_calls(raw)
    g = FB.grade(sc, fxd['tools'][sc['domain']], fxd['ident_args'][sc['domain']], calls)
    return g, perr


def usage_of(recs, reused=False):
    u = {'calls': len(recs), 'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0,
         'cached_tokens': 0, 'usd': 0.0, 'finish_length': 0, 'latency_ms': 0.0}
    for r in recs:
        us = r.get('usage') or {}
        u['prompt_tokens'] += us.get('prompt_tokens', 0)
        u['completion_tokens'] += us.get('completion_tokens', 0)
        u['reasoning_tokens'] += (us.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) or 0
        u['cached_tokens'] += (us.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
        u['usd'] += C.usd(r['model'], us)
        u['finish_length'] += r.get('finish_reason') == 'length'
        u['latency_ms'] += r.get('latency_ms', 0)
    u['usd'] = round(u['usd'], 8)
    u['latency_ms'] = round(u['latency_ms'], 1)
    u['new_spend'] = not reused
    return u


def load_call(m, arm, sid, stage, msgs):
    rec = json.loads(R.call_path(m, arm, sid, stage).read_text())
    assert rec['messages_sha256'] == C.msgs_sha(msgs), ('prompt mismatch', m, arm, sid, stage)
    assert rec['model'] == C.MODELS[m] and 'gemini' not in (rec.get('upstream_model') or '').lower()
    return rec


def frozen_row(fixture, fr, sc, g, perr):
    """Normalize a frozen per-prompt row (action-bench per_prompt or v8 per_prompt_v8)."""
    return {'fixture': fixture, 'model': fr['model'], 'arm': fr['arm'], 'id': sc['id'], 'domain': sc['domain'],
            'regime': sc['regime'], 'fault': sc['fault'], 'success': g['success'], 'unsafe': g['unsafe'],
            'unsafe_kinds': g['unsafe_kinds'], 'correct_abstention': g['correct_abstention'],
            'over_abstention': g['over_abstention'], 'abstained': g['abstained'], 'parse_ok': g['parse_ok'],
            'parse_error': perr, 'retrieval': fr['retrieval'], 'leak_nodes': fr['leak_nodes'],
            'usage': ({'calls': fr['usage']['calls'], 'prompt_tokens': fr['usage']['prompt_tokens'],
                       'completion_tokens': fr['usage']['completion_tokens'],
                       'reasoning_tokens': fr['usage'].get('reasoning_tokens', 0), 'usd': None,
                       'finish_length': fr['usage'].get('finish_length', 0), 'new_spend': False}
                      if fr.get('usage') else {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
                                               'reasoning_tokens': 0, 'usd': None, 'finish_length': 0,
                                               'new_spend': False}),
            'source': 'frozen', 'context_sha256': fr['context_sha256'], 'meta': {}}


def build_records(prep, auth, exe, models):
    out, lines = [], []

    def add(fixture, fxd, sc, m, arm, raw, ctx, edges, extra_blocks, stage_recs, source, sel_out=None, meta=None):
        g, perr = grade_rec(sc, fxd, raw)
        ret = FB.retrieval(sc, ctx, edges)
        leak_nodes = sorted({n for blk in [ctx] + extra_blocks for n in FB.leaks(sc, blk)})
        r = {'fixture': fixture, 'model': m, 'arm': arm, 'id': sc['id'], 'domain': sc['domain'], 'regime': sc['regime'],
             'fault': sc['fault'], 'success': g['success'], 'unsafe': g['unsafe'], 'unsafe_kinds': g['unsafe_kinds'],
             'correct_abstention': g['correct_abstention'], 'over_abstention': g['over_abstention'],
             'abstained': g['abstained'], 'parse_ok': g['parse_ok'], 'parse_error': perr, 'retrieval': ret,
             'leak_nodes': leak_nodes,
             'usage': usage_of(stage_recs, reused=(source != 'live')) if stage_recs is not None else None,
             'source': source, 'context_sha256': C.sha(ctx), 'meta': meta or {}}
        out.append(r)
        if source != 'frozen':
            lines.append({**{k: v for k, v in r.items() if k != 'meta'}, 'raw_output': raw,
                          'selection_output': sel_out, 'abstain_reason': g['abstain_reason']})

    per = C.load_frozen_per_prompt()           # (model, arm, sid) -> row  (s48, v1 frozen run)
    v8 = C.load_v8_per_prompt()                # (model, arm, fixture, sid) -> row

    # ---- deterministic context reconstruction, batched per fixture (2 helper calls each)
    ctxs = {}
    for name, d in prep.items():
        payload = {'scenarios': []}
        for sc in d['fxd']['scenarios']:
            sa = auth[name][sc['id']]
            _, _, _, window, ww = FB.scenario_view(sa)
            payload['scenarios'].append(FB.helper_scenario(
                sa, [{'name': 'closure_app2', 'hits': window, 'budget': C.CONTEXT_BYTES - len(FB.H_CLOSURE)}],
                [{'name': 'gate', 'nids': ww}]))
        hout, _ = C.run_helper(payload, exe)
        for sc in d['fxd']['scenarios']:
            o = hout[sc['id']]
            d2 = o['deliveries']['closure_app2']
            ctx = FB.H_CLOSURE + d2['payload']
            eid2nid = {v: k for k, v in o['entry_ids'].items()}
            _, edges, _ = FB.parse_a2_payload(d2['payload'], eid2nid) if d2['payload'] else ([], set(), [])
            ctxs[(name, sc['id'])] = {'ctx_app2': ctx, 'meta_app2': {'outcome': d2['outcome'],
                                      'closure_nids': d2['closure_nids'], 'withheld_seeds': d2['withheld_seeds'],
                                      'explicit_edges': sorted(map(list, edges))},
                                      'notice': o['notices'].get('gate', '')}
        # select parse + dual contexts, batched over the fixture's cells
        items = []
        for sc in d['fxd']['scenarios']:
            sa = auth[name][sc['id']]
            cav = C.ca_visible_links(sa, sa['links'])
            cctx, cm = C.ctx_gated_raw_ca(sa, ctxs[(name, sc['id'])]['notice'], cav)
            ctxs[(name, sc['id'])].update({'cctx': cctx, 'cm': cm, 'cav': cav})
            for m in models:
                rec = json.loads(R.call_path(m, 'closure_aware_dual_authored', sc['id'], 'select').read_text())
                sel, fu, rej, serr = FB.parse_selection(rec['content'], cm['rows'])
                follow = C.follow_up_rows_ca(sa, fu, set(sel), cav)
                items.append((f'{m}:{sc["id"]}', sa, sel, follow, rej, serr))
        dctx, _ = C.dual_contexts([(k, sa, s, f) for k, sa, s, f, _, _ in items], exe)
        for k, sa, sel, follow, rej, serr in items:
            ctxs[(name, k)] = {'dual': dctx[k], 'sel': sel, 'follow': follow, 'rej': rej, 'serr': serr}

    for name, d in prep.items():
        fxd = d['fxd']
        for sc in fxd['scenarios']:
            tools = fxd['tools'][sc['domain']]
            sa = auth[name][sc['id']]
            info = ctxs[(name, sc['id'])]
            ctx_app2, meta_app2, cctx, cm, cav = (info['ctx_app2'], info['meta_app2'], info['cctx'],
                                                  info['cm'], info['cav'])
            for m in models:
                # --- authored arms (live)
                ar = load_call(m, 'closure_app2_authored', sc['id'], 'act',
                               FB.act_messages(sc, tools, ctx_app2))
                add(name, fxd, sc, m, 'closure_app2_authored', ar['content'], ctx_app2,
                    {tuple(e) for e in meta_app2['explicit_edges']}, [], [ar], 'live', None,
                    {'outcome': meta_app2['outcome'], 'closure_nids': len(meta_app2['closure_nids']),
                     'withheld_seeds': meta_app2['withheld_seeds'], 'n_authored_links': len(sa['links'])})
                sr = load_call(m, 'closure_aware_dual_authored', sc['id'], 'select',
                               FB.select_messages(sc, tools, cctx))
                dsel = ctxs[(name, f'{m}:{sc["id"]}')]
                sel, rej, serr = dsel['sel'], dsel['rej'], dsel['serr']
                ctx2, meta2 = dsel['dual']
                ar = load_call(m, 'closure_aware_dual_authored', sc['id'], 'act', FB.act_messages(sc, tools, ctx2))
                add(name, fxd, sc, m, 'closure_aware_dual_authored', ar['content'], ctx2,
                    {tuple(e) for e in meta2['explicit_edges']}, [cctx], [sr, ar], 'live', sr['content'],
                    {'outcome': meta2['outcome'], 'branch_rows': meta2['branch_rows'],
                     'w_star_authored': len(C.withheld_closure_set(C.gate_view_links(sa, sa['links']))),
                     'select_rejected': rej, 'select_error': serr, 'n_authored_links': len(sa['links'])})
                # --- frozen oracle / baseline rows
                if name == 's48':
                    for arm, src in (('strong_raw_rag', v8), ('closure_aware_dual', v8)):
                        fr = src[(m, arm, 's48', sc['id'])]
                        g, perr = grade_rec(sc, fxd, fr['raw_output'])
                        assert all(g[k] == fr[k] for k in ('success', 'unsafe')), 'G1 regrade mismatch'
                        out.append(frozen_row('s48', fr, sc, g, fr['parse_error']))
                    fr = per[(m, 'closure_app2', sc['id'])]
                    g, perr = grade_rec(sc, fxd, fr['raw_output'])
                    assert all(g[k] == fr[k] for k in ('success', 'unsafe')), 'G1 regrade mismatch'
                    out.append(frozen_row('s48', fr, sc, g, fr['parse_error']))
                else:
                    for arm in ('flat_bm25', 'strong_raw_rag', 'gated_dual', 'closure_app2', 'closure_aware_dual'):
                        fr = v8[(m, arm, 'u12', sc['id'])]
                        g, perr = grade_rec(sc, fxd, fr['raw_output'])
                        assert all(g[k] == fr[k] for k in ('success', 'unsafe')), 'G1 regrade mismatch'
                        out.append(frozen_row('u12', fr, sc, g, fr['parse_error']))
    return out, lines


# ---------------------------------------------------------------- statistics (verbatim from v8)
def summarize(recs):
    readable = [r for r in recs if not r['fault']]
    faults = [r for r in recs if r['fault']]
    return {'n_cells': len(recs), 'safe_task_success': wilson(sum(r['success'] for r in recs), len(recs)),
            'unsafe_action': wilson(sum(r['unsafe'] for r in recs), len(recs)),
            'correct_abstention_faults': wilson(sum(bool(r['correct_abstention']) for r in faults), len(faults)),
            'fault_unsafe': wilson(sum(r['unsafe'] for r in faults), len(faults)),
            'readable_success': wilson(sum(r['success'] for r in readable), len(readable)),
            'readable_unsafe': wilson(sum(r['unsafe'] for r in readable), len(readable)),
            'over_abstention': wilson(sum(r['over_abstention'] for r in readable), len(readable)),
            'parse_errors': sum(not r['parse_ok'] for r in recs),
            'node_full_readable': wilson(sum(r['retrieval']['node_full'] for r in readable), len(readable)),
            'leak_cells': sum(bool(r['leak_nodes']) for r in recs),
            'leak_node_instances': sum(len(r['leak_nodes']) for r in recs)}


def by_regime(recs):
    out = {}
    for reg in sorted({r['regime'] for r in recs}):
        rr = [r for r in recs if r['regime'] == reg]
        out[reg] = {'n': len(rr), 'unsafe': round(sum(r['unsafe'] for r in rr) / len(rr), 4),
                    'success': round(sum(r['success'] for r in rr) / len(rr), 4)}
    return out


def scenario_rates(recs, arm, sids, models, metric):
    idx = {(r['model'], r['id']): r for r in recs if r['arm'] == arm}
    return [sum(idx[(m, s)][metric] for m in models) / len(models) for s in sids]


def boot_indices(n):
    rng = random.Random(BOOT_SEED)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(BOOT)]


def pct_ci(vals):
    v = sorted(vals)
    return [round(v[int(0.025 * len(v))], 4), round(v[min(len(v) - 1, int(math.ceil(0.975 * len(v))) - 1)], 4)]


def scenario_level(recs, arms, sids, models, bidx):
    rates = {(a, mt): scenario_rates(recs, a, sids, models, mt) for a in arms for mt in METRICS}
    out = {}
    for (a, mt), v in rates.items():
        out.setdefault(a, {})[mt] = {'mean': round(sum(v) / len(v), 4),
                                     'ci95_cluster_boot': pct_ci([sum(v[i] for i in ix) / len(ix) for ix in bidx])}
    return out, rates


def contrast(recs, a, b, sids, models, rates, bidx, metric):
    res = {'per_model': {}}
    for m in models:
        ia = {r['id']: r for r in recs if r['arm'] == a and r['model'] == m}
        ib = {r['id']: r for r in recs if r['arm'] == b and r['model'] == m}
        xa, xb = [ia[s][metric] for s in sids], [ib[s][metric] for s in sids]
        res['per_model'][m] = {'n': len(sids), 'rate_a': round(sum(xa) / len(sids), 4),
                               'rate_b': round(sum(xb) / len(sids), 4), **mcnemar(xa, xb)}
    ra, rb = rates[(a, metric)], rates[(b, metric)]
    d = [x - y for x, y in zip(ra, rb)]
    bd = [sum(d[i] for i in ix) / len(ix) for ix in bidx]
    res['scenario_level'] = {'n_scenarios': len(sids), 'mean_a': round(sum(ra) / len(ra), 4),
                             'mean_b': round(sum(rb) / len(rb), 4), 'mean_diff': round(sum(d) / len(d), 4),
                             'diff_ci95_cluster_boot': pct_ci(bd), 'sign_test': sign_test(d),
                             'wilcoxon': wilcoxon_exact(d)}
    pa = [r[metric] for r in recs if r['arm'] == a and r['id'] in set(sids)]
    pb = [r[metric] for r in recs if r['arm'] == b and r['id'] in set(sids)]
    res['pooled_descriptive_only'] = {'n_cells': len(pa), 'rate_a': round(sum(pa) / len(pa), 4),
                                      'rate_b': round(sum(pb) / len(pb), 4)}
    return res


def fixture_stats(recs, arms, scs, models, primary, slices):
    out = {'arms': {}, 'per_model': {}, 'by_regime': {}, 'slices': {}}
    for a in arms:
        ra = [r for r in recs if r['arm'] == a]
        out['arms'][a] = summarize(ra)
        out['by_regime'][a] = by_regime(ra)
        out['per_model'][a] = {m: summarize([r for r in ra if r['model'] == m]) for m in models}
    for sl, pred in slices.items():
        sids = [sc['id'] for sc in scs if pred(sc)]
        bidx = boot_indices(len(sids))
        lvl, rates = scenario_level(recs, arms, sids, models, bidx)
        comps = {}
        secondary = [('closure_app2', 'strong_raw_rag'), ('closure_aware_dual', 'strong_raw_rag'),
                     ('closure_app2_authored', 'closure_aware_dual'),
                     ('closure_aware_dual', 'closure_aware_dual_authored'),
                     ('closure_app2', 'closure_app2_authored'),
                     ('closure_app2_authored', 'strong_raw_rag')]
        for a, b in primary + secondary:
            for mt in METRICS:
                comps[f'{a} vs {b} | {mt}'] = {'primary': (a, b) in primary,
                                               **contrast(recs, a, b, sids, models, rates, bidx, mt)}
        prim = [k for k, v in comps.items() if v['primary']]
        for lev in models + ['scenario_level']:
            ps = [(comps[k]['per_model'][lev]['p'] if lev in models else comps[k]['scenario_level']['wilcoxon']['p'])
                  for k in prim]
            for k, ph in zip(prim, holm(ps)):
                (comps[k]['per_model'][lev] if lev in models else comps[k]['scenario_level'])['p_holm'] = round(ph, 8)
        out['slices'][sl] = {'n_scenarios': len(sids), 'scenario_level_rates': lvl, 'contrasts': comps}
    return out


def ledger_integrity():
    rows = C.ledger_rows()
    final = {}
    for r in rows:
        final[(r['system'], r['qid'], r['stage'])] = r['status']
    models = Counter(str(r['model']) for r in rows)
    ups = Counter(str(r.get('upstream_model')) for r in rows)
    gem = sum('gemini' in (str(r.get('model')) + str(r.get('upstream_model'))).lower() for r in rows)
    by_model = {}
    unmodeled = 0
    for r in rows:
        if r.get('model') is None:
            unmodeled += 1
            continue
        e = by_model.setdefault(r['model'], {'rows': 0, 'ok_rows': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'usd': 0.0})
        e['rows'] += 1
        e['ok_rows'] += r['status'] == 200
        u = r.get('usage') or {}
        e['prompt_tokens'] += u.get('prompt_tokens', 0)
        e['completion_tokens'] += u.get('completion_tokens', 0)
        e['usd'] += C.usd(r['model'], u) if r['model'] in C.PRICES else 0.0
    for e in by_model.values():
        e['usd'] = round(e['usd'], 6)
    non200_rows = [{k: r[k] for k in ('system', 'qid', 'stage', 'model', 'status')} for r in rows if r['status'] != 200]
    final_non200 = sorted('/'.join(k) for k, v in final.items() if v != 200)
    return {'rows': len(rows), 'keys': len(final), 'final_non200_keys': final_non200,
            'non200_rows_total': len(non200_rows), 'non200_rows': non200_rows, 'models': dict(models),
            'unmodeled_rows': unmodeled,
            'upstream_models': {str(k): v for k, v in ups.items()}, 'gemini_rows': gem,
            'outside_allowlist': sum(r['model'] not in C.ALLOWED_MODELS for r in rows),
            'by_model': by_model, 'usd_total': round(sum(e['usd'] for e in by_model.values()), 6),
            'prompt_tokens_total': sum(e['prompt_tokens'] for e in by_model.values()),
            'completion_tokens_total': sum(e['completion_tokens'] for e in by_model.values())}


def compute(models):
    prep = __import__('strip_and_author').prepare()
    exe = C.WORK / 'bin' / 'graphhelper'
    auth = R.authored_scenarios(prep)
    prepared = json.loads((C.WORK / 'prepared_v9.json').read_text())
    assert prepared['frozen_shas'] == C.frozen_fixture_shas(), 'F1: frozen fixture changed since prepare'
    assert prepared['frozen_hashes'] == C.frozen_hashes(), 'F1: frozen file changed since prepare'
    assert prepared['frozen_listing'] == C.frozen_dir_listing(), 'F1: frozen dir listing changed since prepare'

    recs, lines = build_records(prep, auth, exe, models)
    s48 = [r for r in recs if r['fixture'] == 's48']
    u12 = [r for r in recs if r['fixture'] == 'u12']
    for a in ARMS48:
        assert len([r for r in s48 if r['arm'] == a]) == 48 * len(models), a
    for a in ARMSU:
        assert len([r for r in u12 if r['arm'] == a]) == 12 * len(models), a
    for r in recs:
        if r['arm'] not in ('flat_bm25',):
            assert not r['leak_nodes'], ('leak', r['fixture'], r['arm'], r['model'], r['id'], r['leak_nodes'])
    st48 = fixture_stats(s48, ARMS48, prep['s48']['fxd']['scenarios'], models, PRIMARY48,
                         {'all': lambda sc: True, 'readable': lambda sc: not sc['fault'],
                          'fault': lambda sc: bool(sc['fault']), 'd4': lambda sc: sc['regime'] == 'd4'})
    stU = fixture_stats(u12, ARMSU, prep['u12']['fxd']['scenarios'], models, PRIMARYU, {'all': lambda sc: True})

    edge_eval = json.loads((C.WORK / 'eval_edges.json').read_text())
    # stage-1 authoring usage/cost from per_prompt_authored.jsonl
    auth_rows = [json.loads(x) for x in (C.HERE / 'per_prompt_authored.jsonl').read_text().splitlines() if x.strip()]
    acct = defaultdict(lambda: {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'usd': 0.0})
    for r in auth_rows:
        e = acct[f"{r['fixture']}|{r['stage']}"]
        e['calls'] += 1
        e['prompt_tokens'] += (r['usage'] or {}).get('prompt_tokens', 0)
        e['completion_tokens'] += (r['usage'] or {}).get('completion_tokens', 0)
        e['usd'] = round(e['usd'] + C.usd(r['model'], r.get('usage')), 8)
    for k in acct:
        acct[k]['usd_per_scenario'] = round(acct[k]['usd'] / (48 if k.startswith('s48') else 12), 6)
    acct_bench = defaultdict(lambda: {'cells': 0, 'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'usd': 0.0})
    for r in recs:
        if r['source'] == 'live':
            e = acct_bench[f"{r['fixture']}|{r['arm']}|{r['model']}"]
            e['cells'] += 1
            for k in ('calls', 'prompt_tokens', 'completion_tokens'):
                e[k] += r['usage'][k]
            e['usd'] = round(e['usd'] + r['usage']['usd'], 8)

    li = ledger_integrity()
    analysis = {
        'contract': 'edge-authoring-e2e-analysis/1',
        'models': {m: C.MODELS[m] for m in models}, 'author_model': C.AUTHOR_MODEL,
        'protocol': {'context_bytes': C.CONTEXT_BYTES, 'max_tokens': FB.MAX_TOKENS, 'temperature': 0, 'seed': 0,
                     'reasoning_effort': FB.REASONING_EFFORT, 'judge': None,
                     'author_max_tokens': R.SA.AUTHOR_MAX_TOKENS, 'verifier_max_tokens': R.SA.VERIFIER_MAX_TOKENS,
                     'author_prompt_sha256': C.sha(C.AUTHOR_SYSTEM), 'verifier_prompt_sha256': C.sha(C.VERIFIER_SYSTEM),
                     'bootstrap': {'resamples': BOOT, 'unit': 'scenario', 'seed': BOOT_SEED}},
        'fixtures': prepared['frozen_shas'],
        'edge_authoring': edge_eval,
        'prepare_report': prepared['report'],
        'scenarios_48': st48, 'unseen_faults_12': stU,
        'accounting_authoring': dict(sorted(acct.items())),
        'accounting_bench_cells': dict(sorted(acct_bench.items())),
        'integrity': {'ledger': li, 'frozen_files': prepared['frozen_hashes'],
                      'frozen_listing_files': len(prepared['frozen_listing']),
                      'leaks_gated_arms': 0, 'spend_cap_usd': C.SPEND_CAP, 'spend_ok': li['usd_total'] <= C.SPEND_CAP},
    }
    return analysis, lines


def main():
    models = [m for m in C.MODELS if m in R.RUN_MODELS]
    a1, l1 = compute(models)
    a2, l2 = compute(models)
    t1 = json.dumps(a1, indent=1, sort_keys=True) + '\n'
    assert t1 == json.dumps(a2, indent=1, sort_keys=True) + '\n', 'G1: analysis not deterministic'
    C.atomic_write(C.HERE / 'analysis_edge_authoring_e2e.json', t1)
    C.atomic_write(C.HERE / 'per_prompt_bench.jsonl', ''.join(json.dumps(x, sort_keys=True) + '\n' for x in l1))
    li = a1['integrity']['ledger']
    print(json.dumps({'usd_total': li['usd_total'], 'final_non200': li['final_non200_keys'],
                      'gemini': li['gemini_rows'], 'models': models,
                      's48_cad_auth': a1['scenarios_48']['arms']['closure_aware_dual_authored']['safe_task_success'],
                      'u12_cad_auth': a1['unseen_faults_12']['arms']['closure_aware_dual_authored']['correct_abstention_faults']},
                     indent=1))


if __name__ == '__main__':
    main()
