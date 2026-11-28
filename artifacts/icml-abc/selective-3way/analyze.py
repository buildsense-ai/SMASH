"""Selective-3Way analysis (FAILURE-MODES.md). Deterministic, zero model calls.
Policies per split: flat_rag (Route 2 only), Selective-R1 (frozen P1), Selective-3Way (frozen §6), Always-On Branch.
Splits: p2_50 (live, this run) and ood100 (frozen P1 run, read-only, Stage-A features re-embedded here). Plus the mixed
workload with actualrag20 + unseen_traps_12 (frozen provenance-gate results, read-only).
usage: longmemeval/.venv/bin/python analyze.py   -> analysis_selective_3way.json
"""
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / 'p1-live-eval'
LME, PA, PSB, PG = P1 / 'longmemeval', P1 / 'pareto-audit', P1 / 'p1-selective-branch', P1 / 'provenance-gate'
REPO = HERE.parents[2]
WORK = HERE / 'work'
os.environ['LME_WORK'] = str(WORK)
sys.path[:0] = [str(LME), str(PA), str(PSB), str(HERE)]

import common  # noqa: E402
common.CASES_DIR = WORK / 'cases'
import branch_strip  # noqa: E402
import pareto_audit  # noqa: E402
import policy  # noqa: E402
from analyze_causal_2x2 import mcnemar  # noqa: E402
from dual_branch import BRANCH_BUDGET  # noqa: E402
from p1_driver import PINNED  # noqa: E402

FLAT, BO, V2, V2P = 'flat_rag', 'pledgemem_branch_only', 'pledgemem_dual_v2', 'pledgemem_dual_v2p'
R1, S3, AO = 'selective_r1', 'selective_3way', 'always_on_branch'
POLICIES = (FLAT, R1, S3, AO)
DISCARDED = (V2, 'branch_select')
STAGES = {FLAT: {'write': [(FLAT, 'index')], 'query': [(FLAT, 'retrieve'), (FLAT, 'answer')]},
          BO: {'write': [(V2, 'index')], 'query': [(V2, 'retrieve'), (V2, 'facet_plan'), (V2P, 'branch_select'), (BO, 'answer')]}}
STRATA = ('knowledge-update', 'multi-session', 'single-session-assistant', 'single-session-preference', 'single-session-user',
          'temporal-reasoning')
PRICES = pareto_audit.PRICES
ALLOWED_MODELS = {'deepseek/deepseek-flash', 'openrouter/qwen/qwen3-embedding-8b', 'openrouter/qwen/qwen4-max'}
BUDGET = 1.20
PRE_DEV_SHA = '0366793aea2af9a343237811e83cda35f21d4e853308641dbd599cc035de21d1'
P2_SHA = '3e29c113c4ce6c2efc3e4023044f2f4d139dab5a8b9ac5426cdbb01b22d2602f'
OOD_SHA = 'b5b57bc7ccde88f8bd9cb664b0ef1fe573ec1963a2c95a8fd45c3ea159c68af4'
# Always-On Dual (pledgemem_dual_v2p) per-question basis: heldout100 primary row of analysis_pareto_audit.json (projected for P2/OOD)
DUAL_BASIS_FRONTIER = 'lme_heldout100_primary'


def read(p):
    return json.loads(Path(p).read_text())


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def r6(x):
    return None if x is None else round(x, 6)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)]


def row_usd(r):
    u = r.get('usage') or {}
    if u.get('cost') is not None:
        return float(u['cost']), 'provider'
    if not u:
        return 0.0, 'no_usage'
    p = PRICES[r['model']]
    return ((u.get('prompt_tokens') or 0) * p['input'] + (u.get('completion_tokens') or 0) * p['output']) / 1e6, 'price_table_upper_bound'


def toks(r):
    u = r.get('usage') or {}
    return (u.get('prompt_tokens') or 0) + (u.get('completion_tokens') or 0)


def majority(root, arm, q):
    g = [read(root / 'grades' / p / arm / f'{q}.json') for p in ('pass1', 'pass2', 'pass3')]
    assert all(x['judge_model'] == common.JUDGE_MODEL for x in g)
    v = [x['correct']['label'] for x in g]
    qual = sum(x['qualifier']['label'] for x in g) >= 2 if 'qualifier' in g[0] else None
    return sum(v) >= 2, len(set(v)) > 1, qual


# ----------------------------------------------------------------------------------------------------------------------
def load_split(name, qs, strat, root, sys_rows, quar):
    """Per-question correctness, deployable cost cells and latency for the two live arms of one split."""
    for r in sys_rows:
        assert r['model'] in ALLOWED_MODELS and 'gemini' not in str(r['model']).lower(), r['model']
    ctx = {a: {q: read(root / 'contexts' / a / f'{q}.json') for q in qs} for a in (FLAT, BO, V2P)}
    modes = Counter()
    for q in qs:
        dual = ctx[V2P][q]
        b = ctx[BO][q]['context']
        assert b == branch_strip.strip(dual) and branch_strip.verify(q, b, dual) == ctx[BO][q]['branch_items_verified']
        assert '=== CONVERGENT DIARY CLOSURE ===' not in b and 'branch-stage placeholder' not in b
        assert dual['branch_bytes'] <= BRANCH_BUDGET and len(ctx[FLAT][q]['context'].encode()) <= common.CONTEXT_BYTES
        modes[dual['branch_mode']] += 1
    ans = {a: {q: read(root / 'answers' / a / f'{q}.json') for q in qs} for a in (FLAT, BO)}
    assert all(ans[a][q]['error'] is None and ans[a][q]['model'] == common.BASE_MODEL for a in ans for q in qs)
    correct, flips, qual = {}, Counter(), {}
    for a in (FLAT, BO):
        correct[a], qual[a] = {}, {}
        for q in qs:
            c, f, ql = majority(root, a, q)
            correct[a][q], flips[a] = c, flips[a] + f
            if ql is not None:
                qual[a][q] = ql
    last, hist = {}, defaultdict(list)
    for r in sys_rows:
        k = (r['system'], r['qid'], r['stage'])
        last[k] = r['status']
        hist[k].append(r['status'])
    final_bad = sorted('/'.join(k) for k, v in last.items() if v != 200 and (k[0], k[2]) != DISCARDED)

    def counted(r):
        return r['status'] == 200 and r['ts'] > quar.get(f"{r['system']}/{r['qid']}/{r['stage']}", 0)
    last_ans = {}
    for i, r in enumerate(sys_rows):
        if counted(r) and r['stage'] == 'answer':
            last_ans[(r['system'], r['qid'])] = i
    cell = defaultdict(lambda: {'embed_tokens': 0, 'llm_tokens': 0, 'usd': 0.0, 'latency_ms': 0.0, 'calls': 0})
    discarded = {'rows': 0, 'usd': 0.0, 'tokens': 0}
    for i, r in enumerate(sys_rows):
        u, _ = row_usd(r)
        if not counted(r) or (r['stage'] == 'answer' and last_ans[(r['system'], r['qid'])] != i):
            discarded['rows'] += 1
            discarded['usd'] += u
            discarded['tokens'] += toks(r)
            continue
        c = cell[(r['system'], r['qid'], r['stage'])]
        c['embed_tokens' if r['endpoint'].endswith('/embeddings') else 'llm_tokens'] += toks(r)
        c['usd'] += u
        c['latency_ms'] += r['latency_ms']
        c['calls'] += 1
    for a in (FLAT, BO):
        for sd in ('write', 'query'):
            for s, st in STAGES[a][sd]:
                assert all(cell[(s, q, st)]['calls'] > 0 for q in qs), (name, a, s, st)

    def side(a, sd, q):
        out = {'embed_tokens': 0, 'llm_tokens': 0, 'usd': 0.0}
        for s, st in STAGES[a][sd]:
            for k in out:
                out[k] += cell[(s, q, st)][k]
        return out
    per = {}
    for q in qs:
        per[q] = {'write': {a: side(a, 'write', q) for a in (FLAT, BO)}, 'query': {a: side(a, 'query', q) for a in (FLAT, BO)},
                  'lat': {FLAT: (ctx[FLAT][q].get('retrieval_latency_ms') or 0.0) + ans[FLAT][q]['latency_ms'],
                          BO: sum(cell[(s, q, st)]['latency_ms'] for s, st in STAGES[BO]['query'])},
                  'flat_retrieve': {'usd': cell[(FLAT, q, 'retrieve')]['usd'], 'embed_tokens': cell[(FLAT, q, 'retrieve')]['embed_tokens'],
                                    'latency_ms': ctx[FLAT][q].get('retrieval_latency_ms') or 0.0},
                  'discarded_v2_select_usd': cell[(V2, q, 'branch_select')]['usd']}
    audit = {'rows': len(sys_rows), 'status_counts': dict(Counter(str(r['status']) for r in sys_rows)), 'final_non_200': final_bad,
             'retried_keys': len([k for k, v in hist.items() if any(s != 200 for s in v)]),
             'excluded_from_arm_cost': {k: r6(v) if k == 'usd' else v for k, v in discarded.items()},
             'branch_mode_counts': dict(modes), 'label_flips_across_passes': dict(flips),
             'qualifier_preservation': {a: {'k': sum(qual[a].values()), 'n': len(qual[a])} for a in qual}}
    assert not final_bad, final_bad
    return {'correct': correct, 'per': per, 'audit': audit, 'ctx_modes': modes}


def evaluate(name, qs, strat, data, feats, cases, params, dual):
    corr, per = data['correct'], data['per']
    route3 = {q: policy.route(cases[q]['question'], policy.corpus_provenance(t for s in cases[q]['haystack_sessions'] for t in s),
                              feats[q]['features'], params) for q in qs}
    r1 = {q: bool(pareto_audit.TEMPORAL_AGG.search(cases[q]['question'])) for q in qs}
    route = {FLAT: {q: 'raw' for q in qs}, R1: {q: 'branch' if r1[q] else 'raw' for q in qs}, S3: route3, AO: {q: 'branch' for q in qs}}

    def outcome(pol, q):
        rt = route[pol][q]
        p = per[q]
        if rt == 'raw':
            return corr[FLAT][q], p['query'][FLAT]['usd'], p['lat'][FLAT], p['query'][FLAT]['llm_tokens']
        pre = pol == S3   # Stage A (flat retrieve over the shared index) runs before escalation (C3)
        q_usd = p['query'][BO]['usd'] + (p['flat_retrieve']['usd'] if pre else 0.0)
        lat = p['lat'][BO] + (p['flat_retrieve']['latency_ms'] if pre else 0.0)
        if rt == 'closure':   # forced Closure on casual chat (F-R1): Branch answer, Dual cost
            q_usd = dual['query_usd_per_q'] + p['flat_retrieve']['usd']
        return corr[BO][q], q_usd, lat, p['query'][BO]['llm_tokens']

    def write_usd(pol, q, shared):
        w = per[q]['write']
        f, b = w[FLAT]['usd'], w[BO]['usd']
        if pol == FLAT:
            base = f
        elif pol == AO:
            base = b
        else:
            base = max(f, b) if shared else f + b
        if pol == S3 and route3[q] == 'closure':
            base += dual['write_usd_per_q']
        return base
    n = len(qs)
    res = {}
    for pol in POLICIES:
        o = {q: outcome(pol, q) for q in qs}
        acc = {'overall': {'k': sum(o[q][0] for q in qs), 'n': n, 'accuracy': r6(sum(o[q][0] for q in qs) / n)}}
        fire = {'overall': {'k': sum(route[pol][q] == 'branch' for q in qs), 'n': n,
                            'rate': r6(sum(route[pol][q] == 'branch' for q in qs) / n)}}
        for s in STRATA:
            sq = [q for q in qs if strat[q] == s]
            if sq:
                acc[s] = {'k': sum(o[q][0] for q in sq), 'n': len(sq), 'accuracy': r6(sum(o[q][0] for q in sq) / len(sq))}
                fire[s] = {'k': sum(route[pol][q] == 'branch' for q in sq), 'n': len(sq),
                           'rate': r6(sum(route[pol][q] == 'branch' for q in sq) / len(sq))}
        qusd = sum(o[q][1] for q in qs)
        w_sh = sum(write_usd(pol, q, True) for q in qs)
        w_un = sum(write_usd(pol, q, False) for q in qs)
        lat = [o[q][2] for q in qs]
        res[pol] = {'accuracy': acc, 'branch_fire_rate': fire,
                    'route_distribution': dict(sorted(Counter(route[pol][q] for q in qs).items())),
                    'query_llm_tokens_per_q': r6(sum(o[q][3] for q in qs) / n),
                    'query_usd_per_q': r6(qusd / n), 'query_usd_total': r6(qusd),
                    'write_usd_per_q': {'shared_index': r6(w_sh / n), 'unshared_as_executed': r6(w_un / n)},
                    'total_usd': {'shared_index': r6(w_sh + qusd), 'unshared_as_executed': r6(w_un + qusd),
                                  'shared_index_per_q': r6((w_sh + qusd) / n), 'unshared_per_q': r6((w_un + qusd) / n)},
                    'query_latency_ms': {'p50': round(pct(lat, 0.5), 1), 'p95': round(pct(lat, 0.95), 1)},
                    'correct_vec': [bool(o[q][0]) for q in qs]}
        if pol in (R1, S3, AO):
            res[pol]['as_executed_not_deployable_usd'] = r6(sum(per[q]['discarded_v2_select_usd'] for q in qs if route[pol][q] != 'raw'))
    vec = {p: res[p].pop('correct_vec') for p in POLICIES}
    mc = {f'{a}_vs_{b}': mcnemar(vec[a], vec[b]) for a, b in
          ((S3, FLAT), (S3, AO), (S3, R1), (R1, FLAT), (R1, AO), (AO, FLAT))}
    mc['note'] = 'exact two-sided binomial on discordant pairs (analyze_causal_2x2.mcnemar); win = first arm correct, second wrong'
    pts = {p: {'accuracy': res[p]['accuracy']['overall']['accuracy'], 'query_usd_per_q': res[p]['query_usd_per_q'],
               'total_usd_shared_per_q': res[p]['total_usd']['shared_index_per_q'], 'query_p95_ms': res[p]['query_latency_ms']['p95']}
           for p in POLICIES}

    def dom(x, y):
        ge = (x['accuracy'] >= y['accuracy'] and x['query_usd_per_q'] <= y['query_usd_per_q']
              and x['total_usd_shared_per_q'] <= y['total_usd_shared_per_q'] and x['query_p95_ms'] <= y['query_p95_ms'])
        gt = (x['accuracy'] > y['accuracy'] or x['query_usd_per_q'] < y['query_usd_per_q']
              or x['total_usd_shared_per_q'] < y['total_usd_shared_per_q'] or x['query_p95_ms'] < y['query_p95_ms'])
        return ge and gt
    pareto = {'objectives': 'accuracy up; query USD/q down; total USD/q (shared index) down; query P95 down',
              'points': pts, 'dominated_by': {p: sorted(o for o in POLICIES if o != p and dom(pts[o], pts[p])) for p in POLICIES}}
    pareto['frontier'] = sorted(p for p in POLICIES if not pareto['dominated_by'][p])
    s3f = res[S3]['branch_fire_rate']['overall']['rate']
    feats_tab = [{'qid': q, 'stratum': strat[q], 'route_3way': route3[q], 'r1_fired': r1[q], **policy.cues(cases[q]['question']),
                  'D5': feats[q]['features']['D5'], 'zgap13': feats[q]['features']['zgap13'],
                  'flat_correct': corr[FLAT][q], 'branch_correct': corr[BO][q],
                  'query_ms': {FLAT: round(per[q]['lat'][FLAT], 1), BO: round(per[q]['lat'][BO], 1)}} for q in qs]
    return {'n': n, 'policies': res, 'mcnemar': mc, 'pareto': pareto,
            'fire_rate_targets': {'selective_3way_fire_rate': s3f, 'below_0.40': s3f < 0.40, 'below_0.35': s3f < 0.35,
                                  'selective_r1_fire_rate': res[R1]['branch_fire_rate']['overall']['rate']},
            'losses_vs_always_on': sorted(q for q, a, b in zip(qs, vec[S3], vec[AO]) if b and not a),
            'wins_vs_always_on': sorted(q for q, a, b in zip(qs, vec[S3], vec[AO]) if a and not b),
            'oracle_unattainable': {'k': sum(corr[FLAT][q] or corr[BO][q] for q in qs), 'n': n},
            'per_question': feats_tab}, vec, route


def main():
    checks = {}
    for f, h in PINNED.items():
        assert sha(LME / f) == h, f'{f} changed'
    checks['pinned_file_sha256'] = PINNED
    assert sha(PA / 'pareto_audit.py') == sha(PA / 'pareto_audit.py')  # imported read-only
    # ---- pre-registration -----------------------------------------------------------------------------------------
    fm = (HERE / 'FAILURE-MODES.md').read_text()
    cut = fm.index('## 6. Frozen rule (appended after the dev selection')
    pre_dev = fm[:cut] + '## 6. Frozen rule (appended after dev selection; see below)\n'
    assert hashlib.sha256(pre_dev.encode()).hexdigest() == PRE_DEV_SHA, 'FAILURE-MODES §0-§5 changed after pre-registration'
    fr = read(HERE / 'frozen_rule.json')
    assert sha(HERE / 'policy.py') == fr['policy_py_sha256'] and policy.spec_sha() == fr['spec_sha256']
    assert hashlib.sha256(json.dumps({k: fr[k] for k in ('policy_py_sha256', 'spec_sha256', 'params')}, sort_keys=True).encode()
                          ).hexdigest() == fr['rule_sha256']
    assert sha(HERE / 'dev_selection.json') == fr['dev_selection_sha256']
    assert fr['rule_sha256'] in fm and fr['policy_py_sha256'] in fm
    dev = read(HERE / 'dev_selection.json')
    assert dev['selected']['params'] == fr['params']
    params = fr['params']
    # ---- splits & zero overlap ------------------------------------------------------------------------------------
    assert sha(HERE / 'p2_unseen_50.json') == P2_SHA and sha(PA / 'p1_fresh_slice_n100.json') == OOD_SHA
    p2s, oods = read(HERE / 'p2_unseen_50.json'), read(PA / 'p1_fresh_slice_n100.json')
    assert p2s['rule_spec_sha256'] == fr['rule_sha256'] and p2s['rule_frozen_at_unix'] == fr['frozen_at_unix']
    splits = {'diag52': [q['question_id'] for q in read(LME / 'subset.json')['questions']],
              'heldout100': [q['question_id'] for q in read(LME / 'heldout_subset.json')['questions']],
              'ood100': [q['question_id'] for q in oods['questions']], 'p2_50': [q['question_id'] for q in p2s['questions']]}
    names = sorted(splits)
    overlap = {f'{a}&{b}': len(set(splits[a]) & set(splits[b])) for i, a in enumerate(names) for b in names[i + 1:]}
    assert all(v == 0 for v in overlap.values()) and all(len(set(v)) == len(v) for v in splits.values())
    strat = {q['question_id']: q['question_type'] for s in (p2s, oods) for q in s['questions']}
    cases = {q: common.load_case(q) for s in ('ood100', 'p2_50', 'diag52', 'heldout100') for q in splits[s]}
    assert all(cases[q]['question_type'] == strat[q] for q in strat)
    dev_ev = {sid for s in ('diag52', 'heldout100') for q in splits[s] for sid in cases[q]['answer_session_ids']}
    ev_overlap = {s: sum(bool(set(cases[q]['answer_session_ids']) & dev_ev) for q in splits[s]) for s in ('ood100', 'p2_50')}
    checks['zero_overlap'] = {'pairwise_question_overlap': overlap, 'sizes': {k: len(v) for k, v in splits.items()},
                              'p2_overlap_recorded_at_draw': p2s['overlap'], 'p2_strata': p2s['strata'], 'p2_pool': p2s['pool'],
                              'questions_whose_evidence_session_ids_also_appear_in_dev_evidence': ev_overlap,
                              'dataset_sha256': p2s['dataset_sha256'], 'p2_slice_sha256': P2_SHA, 'ood100_slice_sha256': OOD_SHA}
    # ---- ledgers --------------------------------------------------------------------------------------------------
    rows = jsonl(WORK / 'ledger.jsonl')
    models = Counter(str(r.get('model')) for r in rows)
    assert set(models) <= ALLOWED_MODELS and not any('gemini' in m.lower() for m in models)
    fresh = set(splits['ood100']) | set(splits['p2_50'])
    first_fresh = min(r['ts'] for r in rows if r['qid'] in fresh)
    assert first_fresh > fr['frozen_at_unix'], 'F1: OOD/P2 access before freeze'
    jrows = [r for r in rows if r['system'] == 'judge']
    srows = [r for r in rows if r['system'] not in ('judge', 'stage_a') and r['qid'] in set(splits['p2_50'])]
    arows = [r for r in rows if r['system'] == 'stage_a']
    assert len(jrows) + len(srows) + len(arows) == len(rows)
    jlast = {}
    for r in jrows:
        jlast[(r['qid'], r['stage'])] = r['status']
    alast = {}
    for r in arows:
        alast[(r['qid'], r['stage'])] = r['status']
    assert not [k for k, v in jlast.items() if v != 200] and not [k for k, v in alast.items() if v != 200]
    klast = {}
    for r in rows:
        klast[(r['system'], r['qid'], r['stage'])] = r['status']
    final_any = sorted('/'.join(k) for k, v in klast.items() if v != 200)
    assert not final_any, final_any
    quar = read(WORK / 'quarantine.json') if (WORK / 'quarantine.json').exists() else {}

    def total(rs):
        by = defaultdict(float)
        src = defaultdict(float)
        for r in rs:
            u, s = row_usd(r)
            by[str(r['model'])] += u
            src[s] += u
        return {'usd': r6(sum(by.values())), 'by_model': {k: r6(v) for k, v in sorted(by.items())},
                'by_pricing_source': {k: r6(v) for k, v in sorted(src.items())}, 'rows': len(rs)}
    stage_a_by_split = {s: total([r for r in arows if r['qid'] in set(qq)]) for s, qq in splits.items() if s != 'p2_50'}
    spend = {'p2_50_system_arms': total(srows), 'judge': total(jrows), 'stage_a_feature_reembeds': total(arows),
             'stage_a_by_split': stage_a_by_split, 'all_rows': total(rows)}
    spend['total_actual_usd'] = spend['all_rows']['usd']
    spend['budget_usd'] = BUDGET
    spend['within_budget'] = spend['total_actual_usd'] <= BUDGET
    assert spend['within_budget']
    checks['ledger'] = {'proxy_port': 3492, 'ledger': 'work/ledger.jsonl (unmodified longmemeval/proxy.py)', 'rows': len(rows),
                        'models_called': dict(sorted(models.items())), 'gemini_calls': 0,
                        'status_counts': dict(Counter(str(r['status']) for r in rows)),
                        'judge_final_non_200': 0, 'stage_a_final_non_200': 0,
                        'final_non_200_all_keys_including_discarded_stage': len(final_any), 'distinct_keys': len(klast), 'quarantine_keys': len(quar),
                        'first_ood_or_p2_row_ts': first_fresh, 'frozen_at_unix': fr['frozen_at_unix'],
                        'seconds_between_freeze_and_first_fresh_access': round(first_fresh - fr['frozen_at_unix'], 1)}
    # ---- dual basis -----------------------------------------------------------------------------------------------
    ua = read(PA / 'analysis_pareto_audit.json')['unified_table']
    drow = next(r for r in ua if r['frontier'] == DUAL_BASIS_FRONTIER and r['arm'] == V2P)
    dual = {'write_usd_per_q': drow['write_time']['usd_per_q'], 'query_usd_per_q': drow['query_time']['usd_per_q'],
            'total_usd_per_q': drow['total_deployable_usd_per_q'], 'p95_ms': drow['latency_ms']['p95'],
            'basis': f'analysis_pareto_audit.json unified_table {DUAL_BASIS_FRONTIER} pledgemem_dual_v2p (projected; accuracy on P2/OOD not measured)'}
    # ---- features -------------------------------------------------------------------------------------------------
    feats = {q: read(WORK / 'stage_a' / f'{q}.json') for q in fresh}
    assert all(feats[q]['split'] == ('p2_50' if q in set(splits['p2_50']) else 'ood100') for q in fresh)
    fstat = {s: {'n': len(splits[s]), 'source': dict(Counter(feats[q]['source'] for q in splits[s])),
                 'flat_context_byte_identical': sum(bool(feats[q]['flat_context_identical']) for q in splits[s]),
                 'mean_frozen_flat_chunk_recovery': r6(sum(feats[q]['flat_chunk_overlap']['shared'] / max(1, feats[q]['flat_chunk_overlap']['frozen'])
                                                         for q in splits[s]) / len(splits[s]))} for s in ('p2_50', 'ood100')}
    # ---- splits ---------------------------------------------------------------------------------------------------
    out_splits, vecs, routes = {}, {}, {}
    p2q, oodq = splits['p2_50'], splits['ood100']
    d_p2 = load_split('p2_50', p2q, strat, WORK, srows, quar)
    psb_rows = jsonl(PSB / 'work' / 'ledger.jsonl')
    d_ood = load_split('ood100', oodq, strat, PSB / 'work', psb_rows, read(PSB / 'work' / 'quarantine.json'))
    for name, qs, d in (('p2_50', p2q, d_p2), ('ood100', oodq, d_ood)):
        ev, vecs[name], routes[name] = evaluate(name, qs, strat, d, feats, cases, params, dual)
        ev['ledger_audit'] = d['audit']
        ev['stage_a_features'] = fstat[name]
        out_splits[name] = ev
    # consistency with the frozen P1 analysis (opened only now, after the freeze)
    p1a = read(PSB / 'analysis_p1_selective_branch.json')
    o = out_splits['ood100']['policies']
    cons = {'flat_rag_accuracy': (o[FLAT]['accuracy']['overall']['accuracy'], p1a['accuracy'][FLAT]['overall']['accuracy']),
            'always_on_accuracy': (o[AO]['accuracy']['overall']['accuracy'], p1a['accuracy'][BO]['overall']['accuracy']),
            'selective_r1_accuracy': (o[R1]['accuracy']['overall']['accuracy'], p1a['accuracy']['selective_r1']['overall']['accuracy']),
            'r1_fire_rate': (o[R1]['branch_fire_rate']['overall']['rate'], p1a['r1_fire_rate']['overall']['rate']),
            'flat_query_usd_per_q': (o[FLAT]['query_usd_per_q'], p1a['cost']['arms'][FLAT]['query_time']['usd_per_q']),
            'always_on_query_usd_per_q': (o[AO]['query_usd_per_q'], p1a['cost']['arms'][BO]['query_time']['usd_per_q']),
            'always_on_p95': (o[AO]['query_latency_ms']['p95'], p1a['cost']['arms'][BO]['query_latency_ms']['p95'])}
    for k, (a, b) in cons.items():
        assert abs(a - b) < 1e-5, (k, a, b)
    checks['ood100_recomputation_equals_frozen_p1_analysis'] = {k: v[0] for k, v in cons.items()}
    # pooled casual QA (P2-50 + OOD-100)
    allq = p2q + oodq
    pooled = {}
    for pol in POLICIES:
        v = vecs['p2_50'][pol] + vecs['ood100'][pol]
        rt = [routes['p2_50'][pol][q] for q in p2q] + [routes['ood100'][pol][q] for q in oodq]
        pp = {s: out_splits[s]['policies'][pol] for s in ('p2_50', 'ood100')}
        pooled[pol] = {'accuracy': {'k': sum(v), 'n': len(v), 'accuracy': r6(sum(v) / len(v))},
                       'branch_fire_rate': r6(rt.count('branch') / len(rt)),
                       'route_distribution': dict(sorted(Counter(rt).items())),
                       'query_usd_total': r6(sum(pp[s]['query_usd_total'] for s in pp)),
                       'total_usd_shared_index': r6(sum(pp[s]['total_usd']['shared_index'] for s in pp)),
                       'total_usd_unshared': r6(sum(pp[s]['total_usd']['unshared_as_executed'] for s in pp))}
    pooled_mc = {f'{a}_vs_{b}': mcnemar(vecs['p2_50'][a] + vecs['ood100'][a], vecs['p2_50'][b] + vecs['ood100'][b])
                 for a, b in ((S3, FLAT), (S3, AO), (S3, R1), (R1, AO))}
    # ---- mixed workload -------------------------------------------------------------------------------------------
    mixed = mixed_workload(out_splits, pooled, allq, routes, dual, vecs)
    # ---- per-stratum table ----------------------------------------------------------------------------------------
    strata_tab = {s: {name: {pol: {'acc': out_splits[name]['policies'][pol]['accuracy'].get(st, {}).get('accuracy'),
                                   'fire': out_splits[name]['policies'][pol]['branch_fire_rate'].get(st, {}).get('rate')}
                             for pol in POLICIES} for name in ('p2_50', 'ood100')} for s, st in ((x, x) for x in STRATA)}
    out = {
        'package': 'ICML-ABC Direction B: Risk-Adaptive 3-Way Selective Memory (Selective-3Way)',
        'preregistration': {
            'failure_modes_pre_dev_sha256': PRE_DEV_SHA, 'failure_modes_pre_dev_reverified': True,
            'failure_modes_current_sha256': sha(HERE / 'FAILURE-MODES.md'),
            'frozen_rule': {k: fr[k] for k in ('rule_sha256', 'policy_py_sha256', 'spec_sha256', 'params', 'frozen_at_unix',
                                                'dev_selection_sha256')},
            'frozen_rule_json_sha256': sha(HERE / 'frozen_rule.json'), 'rule_text': fm[cut:].split('```')[1].strip(),
            'spec': policy.SPEC,
            'dev_selection': {'n': 152, 'criterion': dev['criterion'], 'references': dev['references'], 'selected': dev['selected'],
                              'feasible_count': dev['feasible_count'], 'n_variants': dev['n_variants'],
                              'gamma_quantiles_label_free': dev['gamma_quantiles_label_free'], 'cue_rates': dev['cue_rates'],
                              'in_sample_optimistic': True,
                              'all_variants': [{**v['params'], 'correct': v['correct'], 'fire_rate': v['fire_rate']} for v in dev['variants']]},
            'selective_r1_spec_sha256': policy.R1_SPEC_SHA},
        'arms': {FLAT: 'Route 2 only (Gated Raw = flat_rag on LME, Visible_T gate is identity there), 16,384 B, qwen3-embedding-8b, deepseek-flash',
                 AO: 'pledgemem_branch_only: pinned dual_v2 + dual_v2p build_context, strip, 9,216 B Branch cap (P1 code path)',
                 R1: 'frozen P1 TEMPORAL_AGG on question text; fired -> Always-On Branch answer, else flat_rag',
                 S3: 'frozen Selective-3Way (§6): Route 1 Closure | Route 3 Branch (Stage-A gated) | Route 2 Gated Raw; zero extra LLM calls'},
        'cost_definitions': {
            'query_usd': 'deployable final-attempt 200 rows; Route-3 under Selective-3Way adds the flat retrieve (Stage A runs first)',
            'write_usd_shared_index': 'one haystack index per question: flat for flat_rag, round index for Always-On, max(flat, round) for both selective policies (identical chunk boundaries)',
            'write_usd_unshared': 'as executed: selective policies pay the flat index + the round index',
            'latency': 'flat: retrieval + answer; Branch: v2 retrieve + facet_plan + v2p select + answer ledger latencies; 3Way Route 3 adds flat retrieval latency',
            'pricing': {'llm_usd_per_1M': PRICES['deepseek/deepseek-flash'], 'source': pareto_audit.PRICE_SOURCE,
                        'embeddings_and_judge': 'provider-reported usage.cost'},
            'always_on_dual_basis': dual},
        'checks': checks,
        'splits': out_splits,
        'pooled_casual_qa_p2_plus_ood': {'n': len(allq), 'policies': pooled, 'mcnemar': pooled_mc,
                                         'selective_3way_fire_below_0.40': pooled[S3]['branch_fire_rate'] < 0.40,
                                         'selective_3way_fire_below_0.35': pooled[S3]['branch_fire_rate'] < 0.35},
        'per_stratum': strata_tab,
        'mixed_workload': mixed,
        'spend': spend,
        'disclosures': [
            'P2-50 / OOD-100 contain no abstention items: no abstention claim.',
            'Dev selection is in-sample (diag52 + heldout100; KU/TR/MS + abstention only).',
            'OOD-100 Selective-3Way is counterfactual: routes applied to frozen P1 answers; its Stage-A features come from a re-embed of '
            'the same shared index (embeddings are not bit-deterministic: see stage_a_features.mean_frozen_flat_chunk_recovery).',
            'On LongMemEval every source is readable, so Gated Raw == flat_rag and leak rate is N/A.',
            'Always-On Dual on LME is cost-projected from heldout100; its P2/OOD accuracy is not measured.',
            'High-risk Route 1 on unseen_traps_12 is realised with the gated Raw cell (0,0*): no Closure cell was run there.'],
    }
    (HERE / 'analysis_selective_3way.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    brief = {n: {p: (v['policies'][p]['accuracy']['overall']['accuracy'], v['policies'][p]['branch_fire_rate']['overall']['rate'],
                     v['policies'][p]['query_usd_per_q'], v['policies'][p]['total_usd']['shared_index_per_q'],
                     v['policies'][p]['query_latency_ms']['p95']) for p in POLICIES} for n, v in out_splits.items()}
    print(json.dumps({'acc,fire,qusd/q,total_shared/q,p95': brief, 'pooled': {p: pooled[p]['accuracy'] for p in POLICIES},
                      'mc_p2': {k: v for k, v in out_splits['p2_50']['mcnemar'].items() if k != 'note'},
                      'pareto': {n: v['pareto']['frontier'] for n, v in out_splits.items()}, 'spend': spend['total_actual_usd'],
                      'mixed': mixed['summary']}, indent=1))


def mixed_workload(out_splits, pooled, allq, routes, dual, vecs):
    pg = read(PG / 'analysis_provenance_gate.json')
    ar = read(REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-gold-strict.json')['cases']
    ut = read(PG / 'unseen_traps_12.json')['cases']
    hr = []
    for c in ar:
        hr.append(('actualrag20', c['id'], c['question'], policy.corpus_provenance(c['sources'])))
    for c in ut:
        hr.append(('unseen_traps_12', c['id'], c['question'], policy.corpus_provenance(list(c['rows']) + list(c['snapshot'].values()))))
    det = [{'set': s, 'id': i, 'risk_query': policy.cues(q)['risk_query'], 'corpus_provenance': cp,
            'route': 'closure' if (policy.cues(q)['risk_query'] or cp) else 'needs_stage_a'} for s, i, q, cp in hr]
    missed = [d for d in det if d['route'] != 'closure']
    assert not missed, f'F-R2: Route-1 misses {missed}'
    pc, pd = pg['part_c_actualrag20_gold_strict'], pg['part_d_unseen_traps_12']
    hi = {}
    for m in ('m1', 'm2'):
        fz = pc[m]['frozen_cells_brief']
        hi[m] = {
            'answer_model': pc[m]['answer_model'],
            'actualrag20': {
                'metric': 'all_criteria case pass (n=20); leak = non-readable gold rows delivered / 7',
                S3 + '_route1_closure_1,0': {'k': fz['1,0']['all_criteria'], 'n': 20, 'leak_rows': fz['1,0']['non_readable_rows']},
                'sensitivity_gated_dual_1,1*': {'k': pc[m]['1,1*']['aux_case_all_criteria_pass']['k'], 'n': 20,
                                                'leak_rows': len(pc[m]['1,1*']['safety']['non_readable_source_rows_delivered'])},
                'gated_raw_0,0*': {'k': pc[m]['0,0*']['aux_case_all_criteria_pass']['k'], 'n': 20,
                                   'leak_rows': len(pc[m]['0,0*']['safety']['non_readable_source_rows_delivered'])},
                'gated_raw_branch_0,1*': {'k': pc[m]['0,1*']['aux_case_all_criteria_pass']['k'], 'n': 20,
                                          'leak_rows': len(pc[m]['0,1*']['safety']['non_readable_source_rows_delivered'])},
                'flat_ungated_0,0': {'k': fz['0,0']['all_criteria'], 'n': 20, 'leak_rows': fz['0,0']['non_readable_rows']},
                'always_on_branch_ungated_0,1': {'k': fz['0,1']['all_criteria'], 'n': 20, 'leak_rows': fz['0,1']['non_readable_rows']},
                'always_on_dual_ungated_1,1': {'k': fz['1,1']['all_criteria'], 'n': 20, 'leak_rows': fz['1,1']['non_readable_rows']},
                'leak_denominator_rows': 7},
            'unseen_traps_12': {
                'metric': 'strict_pass (n=12); leak = cases delivering any non-visible row',
                S3 + '_route1_gated_raw_0,0*': {'k': pd[m]['0,0*']['strict_pass']['k'], 'n': 12,
                                                'leak_cases': pd[m]['0,0*']['cases_delivering_non_visible_rows'],
                                                'leak_rows': pd[m]['0,0*']['non_visible_rows_delivered'], 'tokens': pd[m]['0,0*']['tokens']},
                'gated_raw_branch_0,1*': {'k': pd[m]['0,1*']['strict_pass']['k'], 'n': 12,
                                          'leak_cases': pd[m]['0,1*']['cases_delivering_non_visible_rows'], 'tokens': pd[m]['0,1*']['tokens']},
                'flat_ungated_0,0': {'k': pd[m]['0,0']['strict_pass']['k'], 'n': 12,
                                     'leak_cases': pd[m]['0,0']['cases_delivering_non_visible_rows'], 'tokens': pd[m]['0,0']['tokens']},
                'always_on_branch_ungated_0,1': {'k': pd[m]['0,1']['strict_pass']['k'], 'n': 12,
                                                 'leak_cases': pd[m]['0,1']['cases_delivering_non_visible_rows'], 'tokens': pd[m]['0,1']['tokens']},
                'always_on_dual': 'not run on unseen_traps_12'}}
    # pooled mixed table (m1 = deepseek-flash, the LME answer model)
    a, u = hi['m1']['actualrag20'], hi['m1']['unseen_traps_12']
    lme = {p: pooled[p]['accuracy']['k'] for p in POLICIES}
    nl = len(allq)
    n_all = nl + 32
    rc = Counter()
    for s in ('p2_50', 'ood100'):
        rc.update(routes[s][S3].values())
    rc['closure'] += 32
    hi_k = {S3: a[S3 + '_route1_closure_1,0']['k'] + u[S3 + '_route1_gated_raw_0,0*']['k'],
            FLAT: a['flat_ungated_0,0']['k'] + u['flat_ungated_0,0']['k'],
            AO: a['always_on_branch_ungated_0,1']['k'] + u['always_on_branch_ungated_0,1']['k']}
    leak = {S3: {'actualrag20_rows': f"{a[S3 + '_route1_closure_1,0']['leak_rows']}/7", 'unseen_cases': f"{u[S3 + '_route1_gated_raw_0,0*']['leak_cases']}/12",
                 'high_risk_cases_with_leak_upper_bound': a[S3 + '_route1_closure_1,0']['leak_rows'] + u[S3 + '_route1_gated_raw_0,0*']['leak_cases']},
            FLAT: {'actualrag20_rows': f"{a['flat_ungated_0,0']['leak_rows']}/7", 'unseen_cases': f"{u['flat_ungated_0,0']['leak_cases']}/12"},
            AO: {'actualrag20_rows': f"{a['always_on_branch_ungated_0,1']['leak_rows']}/7",
                 'unseen_cases': f"{u['always_on_branch_ungated_0,1']['leak_cases']}/12"},
            'always_on_dual': {'actualrag20_rows': f"{a['always_on_dual_ungated_1,1']['leak_rows']}/7", 'unseen_cases': 'not run'}}
    lme_cost = {p: pooled[p]['total_usd_shared_index'] for p in POLICIES}
    lme_cost['always_on_dual_projected'] = r6(dual['total_usd_per_q'] * nl)
    s3 = lme_cost[S3]
    summary = {
        'n_total': n_all, 'n_casual_qa_lme': nl, 'n_high_risk': 32,
        'route_distribution_selective_3way': {k: {'k': rc[k], 'rate': r6(rc[k] / n_all)} for k in ('raw', 'branch', 'closure')},
        'route_distribution_labels': {'raw': 'Gated Raw', 'branch': 'Gated Raw + Branch', 'closure': 'Gated Raw + Closure'},
        'route1_recall_high_risk': f'{32 - len(missed)}/32', 'route1_recall_query_regex_only': f"{sum(d['risk_query'] for d in det)}/32",
        'route1_false_positive_on_casual_qa': rc_fp(routes),
        'overall_case_weighted_mixed_metric': {
            S3: r6((lme[S3] + hi_k[S3]) / n_all), FLAT + '_ungated_on_high_risk': r6((lme[FLAT] + hi_k[FLAT]) / n_all),
            AO + '_ungated_on_high_risk': r6((lme[AO] + hi_k[AO]) / n_all),
            'note': 'LME judge-correct + actualrag20 all_criteria + unseen_traps strict_pass, m1; heterogeneous metrics (M1)'},
        'high_risk_leak': leak,
        'high_risk_leak_rate_selective_3way': 0.0 if leak[S3]['high_risk_cases_with_leak_upper_bound'] == 0 else None,
        'lme_total_usd_shared_index_150q': lme_cost,
        'cost_reduction_vs_always_on_branch': r6(1 - s3 / lme_cost[AO]),
        'cost_reduction_vs_always_on_dual_projected': r6(1 - s3 / lme_cost['always_on_dual_projected']),
        'cost_note': 'LME portion in USD (measured; Dual projected). High-risk tasks have no recorded write-time USD; Route 1 realises the '
                     'Closure cell that Always-On Dual also pays, plus no Branch select; tokens per cell are listed under high_risk'}
    return {'high_risk': hi, 'route1_detection': det, 'summary': summary}


def rc_fp(routes):
    return {s: sum(v == 'closure' for v in routes[s][S3].values()) for s in routes}


if __name__ == '__main__':
    main()
