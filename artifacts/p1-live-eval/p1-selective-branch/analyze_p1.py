"""P1 Selective Branch live-run analysis (spec pareto-audit/P1-SELECTIVE-BRANCH-SPEC.md §5, pre-registered at 31d8f11).
Deterministic, zero model calls. Selective-R1 = frozen R1 (imported from the committed pareto_audit.py) applied to
the question text: fired -> pledgemem_branch_only answer/tokens/latency, not fired -> flat_rag.
usage: longmemeval/.venv/bin/python analyze_p1.py   -> analysis_p1_selective_branch.json
"""
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P1 = HERE.parent
LME, PA = P1 / 'longmemeval', P1 / 'pareto-audit'
WORK = HERE / 'work'
os.environ['LME_WORK'] = str(WORK)
sys.path[:0] = [str(LME), str(PA), str(HERE)]

import common  # noqa: E402
common.CASES_DIR = WORK / 'cases'
import branch_strip  # noqa: E402
import pareto_audit  # noqa: E402
from analyze_causal_2x2 import mcnemar  # noqa: E402
from dual_branch import BRANCH_BUDGET  # noqa: E402
from p1_driver import ARMS, BO, CTX_KEYS, DISCARDED_STAGE, PINNED, SLICE, SLICE_SHA, V2, V2P  # noqa: E402

PREREG = '31d8f11'
RULE_SHA = '04f64ee1e1e20d1772c62b36339f9e9925eb3fcc0434e29db36f2501011f0432'
FLAT, SEL = 'flat_rag', 'selective_r1'
STRATA = ('knowledge-update', 'temporal-reasoning', 'multi-session', 'single-session-user', 'single-session-assistant',
          'single-session-preference')
STAGES = {FLAT: {'write': [(FLAT, 'index')], 'query': [(FLAT, 'retrieve'), (FLAT, 'answer')]},
          BO: {'write': [(V2, 'index')], 'query': [(V2, 'retrieve'), (V2, 'facet_plan'), (V2P, 'branch_select'), (BO, 'answer')],
               'as_executed_not_deployable': [DISCARDED_STAGE]}}
PRICES = pareto_audit.PRICES
REPO = P1.parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def git(*a):
    return subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True, check=True).stdout


def r6(x):
    return round(x, 6)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)]


def row_usd(r):
    """Provider-reported cost when present (OpenRouter embeddings / judge); else price table, upper bound."""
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


def acc_block(correct, qs, strat):
    out = {'overall': {'k': sum(correct[q] for q in qs), 'n': len(qs), 'accuracy': r6(sum(correct[q] for q in qs) / len(qs))}}
    for s in STRATA:
        sq = [q for q in qs if strat[q] == s]
        out[s] = {'k': sum(correct[q] for q in sq), 'n': len(sq), 'accuracy': r6(sum(correct[q] for q in sq) / len(sq))}
    return out


def main():
    checks = {}
    # ---- integrity / pre-registration --------------------------------------------------------------------------
    for f, h in PINNED.items():
        assert hashlib.sha256((LME / f).read_bytes()).hexdigest() == h, f'{f} changed'
    checks['pinned_file_sha256'] = PINNED
    assert hashlib.sha256(SLICE.read_bytes()).hexdigest() == SLICE_SHA
    full, cts = git('show', '-s', '--format=%H %ct', PREREG).split()
    cts = int(cts)
    subprocess.run(['git', '-C', str(REPO), 'merge-base', '--is-ancestor', full, 'HEAD'], check=True)
    rel = 'acceptance-artifacts/p1-live-eval/pareto-audit/'
    for f in ('p1_fresh_slice_n100.json', 'P1-SELECTIVE-BRANCH-SPEC.md', 'pareto_audit.py'):
        blob = subprocess.run(['git', '-C', str(REPO), 'show', f'{full}:{rel}{f}'], capture_output=True, check=True).stdout
        assert blob == (PA / f).read_bytes(), f'{f} differs from the pre-registration commit'
    rule_sha = hashlib.sha256(json.dumps(pareto_audit.RULE_SPEC, sort_keys=True).encode()).hexdigest()
    sl = read(SLICE)
    assert rule_sha == RULE_SHA == sl['rule_spec_sha256'] and sl['selected_rule'] == 'R1'
    rows, jrows = jsonl(WORK / 'ledger.jsonl'), jsonl(WORK / 'ledger-judge.jsonl')
    first = min(r['ts'] for r in rows + jrows)
    assert first > cts
    qs = [q['question_id'] for q in sl['questions']]
    strat = {q['question_id']: q['stratum'] for q in sl['questions']}
    diag52 = {q['question_id'] for q in read(LME / 'subset.json')['questions']}
    held100 = {q['question_id'] for q in read(LME / 'heldout_subset.json')['questions']}
    assert len(set(qs)) == 100 and not set(qs) & diag52 and not set(qs) & held100
    assert Counter(strat.values()) == Counter(sl['strata'])
    cases = {q: common.load_case(q) for q in qs}
    assert all(cases[q]['question_type'] == strat[q] for q in qs)
    models = Counter(str(r.get('model')) for r in rows + jrows)
    assert not any('gemini' in m.lower() for m in models)
    checks['preregistration'] = {
        'commit': full, 'commit_short': PREREG, 'commit_time_unix': cts, 'commit_time': git('show', '-s', '--format=%cI', full).strip(),
        'committed_files_identical_to_working_tree': ['p1_fresh_slice_n100.json', 'P1-SELECTIVE-BRANCH-SPEC.md', 'pareto_audit.py'],
        'slice_sha256': SLICE_SHA, 'rule_spec_sha256': rule_sha, 'rule_spec_sha256_matches_slice_and_spec': True,
        'first_ledger_ts': first, 'first_ledger_ts_after_commit': first > cts, 'seconds_after_commit': round(first - cts, 1),
        'overlap_with_diag52': 0, 'overlap_with_heldout100': 0, 'n': len(qs), 'strata': dict(Counter(strat.values())),
        'models_called': dict(models), 'gemini_calls': 0}

    # ---- ledger audit ------------------------------------------------------------------------------------------
    quar = read(WORK / 'quarantine.json') if (WORK / 'quarantine.json').exists() else {}
    last, hist = {}, defaultdict(list)
    for r in rows:
        k = (r['system'], r['qid'], r['stage'])
        last[k] = r['status']
        hist[k].append(r['status'])
    final_bad = sorted('/'.join(k) for k, v in last.items() if v != 200 and (k[0], k[2]) != DISCARDED_STAGE)
    final_disc = sorted('/'.join(k) for k, v in last.items() if v != 200 and (k[0], k[2]) == DISCARDED_STAGE)
    jlast, jhist = {}, defaultdict(list)
    for r in jrows:
        jlast[(r['qid'], r['stage'])] = r['status']
        jhist[(r['qid'], r['stage'])].append(r['status'])
    jfinal_bad = sorted(f'{q}/{s}' for (q, s), v in jlast.items() if v != 200)
    checks['ledger'] = {
        'rows': len(rows), 'status_counts': dict(Counter(str(r['status']) for r in rows)),
        'final_non_200': final_bad, 'final_non_200_discarded_stage': final_disc,
        'retried_keys': {'/'.join(k): v for k, v in sorted(hist.items()) if any(s != 200 for s in v)},
        'auth_billing_errors': sum(r['status'] in (401, 402, 403) and not str(r['model']).startswith('openrouter/') for r in rows),
        'quarantine': quar}
    checks['ledger_judge'] = {
        'rows': len(jrows), 'status_counts': dict(Counter(str(r['status']) for r in jrows)), 'final_non_200': jfinal_bad,
        'retried_keys': {'/'.join(k): v for k, v in sorted(jhist.items()) if any(s != 200 for s in v)}}
    assert not final_bad and not jfinal_bad and not checks['ledger']['auth_billing_errors']

    # ---- contexts, answers, grades -----------------------------------------------------------------------------
    ctx = {a: {q: read(WORK / 'contexts' / a / f'{q}.json') for q in qs} for a in (*ARMS, V2P)}
    modes, items = Counter(), {}
    for q in qs:
        dual = ctx[V2P][q]
        b = ctx[BO][q]['context']
        assert b == branch_strip.strip(dual) and branch_strip.verify(q, b, dual) == ctx[BO][q]['branch_items_verified']
        assert '=== CONVERGENT DIARY CLOSURE ===' not in b and 'branch-stage placeholder' not in b
        assert dual['branch_bytes'] <= BRANCH_BUDGET and len(ctx[FLAT][q]['context'].encode()) <= common.CONTEXT_BYTES
        modes[dual['branch_mode']] += 1
        items[q] = ctx[BO][q]['branch_items_verified']
    ans = {a: {q: read(WORK / 'answers' / a / f'{q}.json') for q in qs} for a in ARMS}
    assert all(ans[a][q]['error'] is None and ans[a][q]['model'] == common.BASE_MODEL for a in ARMS for q in qs)
    correct, flips, qual = {}, Counter(), {}
    for a in ARMS:
        correct[a], qual[a] = {}, {}
        for q in qs:
            g = [read(WORK / 'grades' / p / a / f'{q}.json') for p in ('pass1', 'pass2', 'pass3')]
            assert all(x['judge_model'] == common.JUDGE_MODEL for x in g)
            v = [x['correct']['label'] for x in g]
            correct[a][q] = sum(v) >= 2
            flips[a] += len(set(v)) > 1
            if 'qualifier' in g[0]:
                qual[a][q] = sum(x['qualifier']['label'] for x in g) >= 2
    checks['branch_only_contexts'] = {'strip_and_verbatim_reverified': 100, 'diary_section_present': 0, 'placeholder_leaked': 0,
                                      'branch_mode_counts': dict(modes), 'branch_cap_bytes': BRANCH_BUDGET,
                                      'mean_verified_items': r6(sum(items.values()) / 100)}
    checks['answers'] = {'files': 200, 'errors': 0, 'parse_errors': {a: sum(ans[a][q]['parse_error'] is not None for q in qs) for a in ARMS},
                         'abstain_decisions': {a: sum(ans[a][q]['decision'] == 'abstain' for q in qs) for a in ARMS}}
    checks['grades'] = {'passes': 3, 'judge_model': common.JUDGE_MODEL, 'files': 600, 'label_flips_across_passes': dict(flips),
                        'dispatch': 'grade.py get_anscheck_prompt(case.question_type, ...): upstream per-type prompt, incl. single-session-preference rubric',
                        'question_type_counts': dict(Counter(cases[q]['question_type'] for q in qs))}

    # ---- Selective-R1 routing (frozen rule, question text only) -------------------------------------------------
    fire = {q: bool(pareto_audit.TEMPORAL_AGG.search(cases[q]['question'])) for q in qs}
    correct[SEL] = {q: correct[BO][q] if fire[q] else correct[FLAT][q] for q in qs}
    oracle = {q: correct[FLAT][q] or correct[BO][q] for q in qs}

    # ---- tokens / USD / latency (deployable = final-attempt 200 rows not cut by quarantine) ---------------------
    def counted(r):
        cut = quar.get(f"{r['system']}/{r['qid']}/{r['stage']}", 0)
        return r['status'] == 200 and r['ts'] > cut
    last_ans = {}
    for i, r in enumerate(rows):
        if counted(r) and r['stage'] == 'answer':
            last_ans[(r['system'], r['qid'])] = i
    cell = defaultdict(lambda: {'embed_tokens': 0, 'llm_prompt': 0, 'llm_completion': 0, 'usd': 0.0, 'latency_ms': 0.0, 'calls': 0})
    discarded = defaultdict(lambda: {'tokens': 0, 'usd': 0.0, 'rows': 0})
    for i, r in enumerate(rows):
        usd, _ = row_usd(r)
        if not counted(r) or (r['stage'] == 'answer' and last_ans[(r['system'], r['qid'])] != i):
            d = discarded[r['system']]
            d['tokens'] += toks(r)
            d['usd'] += usd
            d['rows'] += 1
            continue
        c = cell[(r['system'], r['qid'], r['stage'])]
        u = r.get('usage') or {}
        if r['endpoint'].endswith('/embeddings'):
            c['embed_tokens'] += toks(r)
        else:
            c['llm_prompt'] += u.get('prompt_tokens') or 0
            c['llm_completion'] += u.get('completion_tokens') or 0
        c['usd'] += usd
        c['latency_ms'] += r['latency_ms']
        c['calls'] += 1
    for a in ARMS:
        for side in ('write', 'query'):
            for s, st in STAGES[a][side]:
                assert all(cell[(s, q, st)]['calls'] > 0 for q in qs), (a, s, st)

    def side(a, sd, q):
        out = {'embed_tokens': 0, 'llm_tokens': 0, 'usd': 0.0}
        for s, st in STAGES[a].get(sd, []):
            c = cell[(s, q, st)]
            out['embed_tokens'] += c['embed_tokens']
            out['llm_tokens'] += c['llm_prompt'] + c['llm_completion']
            out['usd'] += c['usd']
        return out
    lat = {FLAT: {q: (ctx[FLAT][q].get('retrieval_latency_ms') or 0.0) + ans[FLAT][q]['latency_ms'] for q in qs},
           BO: {q: sum(cell[(s, q, st)]['latency_ms'] for s, st in STAGES[BO]['query']) for q in qs}}
    lat[SEL] = {q: lat[BO][q] if fire[q] else lat[FLAT][q] for q in qs}
    per_q = {}
    for q in qs:
        w = {a: side(a, 'write', q) for a in ARMS}
        qu = {a: side(a, 'query', q) for a in ARMS}
        w[SEL] = {k: w[FLAT][k] + w[BO][k] for k in w[FLAT]}   # spec §4: Selective pays both write-time indexes
        qu[SEL] = qu[BO] if fire[q] else qu[FLAT]
        per_q[q] = {'write': w, 'query': qu}

    def cost(a):
        n = len(qs)
        W = {k: sum(per_q[q]['write'][a][k] for q in qs) for k in ('embed_tokens', 'llm_tokens', 'usd')}
        Q = {k: sum(per_q[q]['query'][a][k] for q in qs) for k in ('embed_tokens', 'llm_tokens', 'usd')}
        out = {'write_time': {'embed_tokens_per_q': r6(W['embed_tokens'] / n), 'llm_tokens_per_q': r6(W['llm_tokens'] / n),
                              'usd_total': r6(W['usd']), 'usd_per_q': r6(W['usd'] / n)},
               'query_time': {'llm_tokens_per_q': r6(Q['llm_tokens'] / n), 'embed_tokens_per_q': r6(Q['embed_tokens'] / n),
                              'usd_total': r6(Q['usd']), 'usd_per_q': r6(Q['usd'] / n)},
               'system_usd_per_100q_write_plus_query': r6((W['usd'] + Q['usd']) / n * 100),
               'query_latency_ms': {'p50': round(pct(lat[a].values(), 0.5), 1), 'p95': round(pct(lat[a].values(), 0.95), 1)}}
        if a in (BO, SEL):
            ex = sum(cell[(DISCARDED_STAGE[0], q, DISCARDED_STAGE[1])]['usd'] for q in qs if a == BO or fire[q])
            ext = sum(cell[(DISCARDED_STAGE[0], q, DISCARDED_STAGE[1])]['llm_prompt'] + cell[(DISCARDED_STAGE[0], q, DISCARDED_STAGE[1])]['llm_completion']
                      for q in qs if a == BO or fire[q])
            out['as_executed_not_deployable'] = {'stage': '/'.join(DISCARDED_STAGE), 'llm_tokens_per_q': r6(ext / n), 'usd_total': r6(ex),
                                                 'note': 'pinned dual_v2.build_context Stage-2 select whose output dual_v2p replaces; '
                                                         'executed (and paid), not needed by the deployed pipeline; excluded from query cost/latency as in heldout100'}
        return out
    costs = {a: cost(a) for a in (FLAT, SEL, BO)}

    # ---- total actual USD (every row of both ledgers) -----------------------------------------------------------
    def total(rs):
        by_src, by_model = defaultdict(float), defaultdict(float)
        for r in rs:
            u, src = row_usd(r)
            by_src[src] += u
            by_model[str(r['model'])] += u
        return {'usd': r6(sum(by_src.values())), 'by_pricing_source': {k: r6(v) for k, v in by_src.items()},
                'by_model': {k: r6(v) for k, v in by_model.items()}}
    spend = {'system_ledger': total(rows), 'judge_ledger': total(jrows)}
    spend['total_actual_usd'] = r6(spend['system_ledger']['usd'] + spend['judge_ledger']['usd'])
    smoke = [r for r in rows if r['system'] == 'smoke']
    spend['system_ledger']['smoke_health_rows'] = {'rows': len(smoke), 'usd': r6(sum(row_usd(r)[0] for r in smoke)),
                                                   'why': 'post-outage embedding health check; in total spend, in no arm'}
    spend['system_ledger']['excluded_from_arm_cost'] = {k: {**v, 'usd': r6(v['usd'])} for k, v in discarded.items()}
    spend['note'] = ('DeepSeek returns no usage.cost; it is priced from ' + pareto_audit.PRICE_SOURCE +
                     '. Embedding and judge rows use provider-reported usage.cost. Includes the 1-question pilot (part of the run), '
                     'retries, quarantined attempts and the as-executed dual_v2 Stage-2 select.')

    # ---- accuracy / McNemar ------------------------------------------------------------------------------------
    accuracy = {FLAT: acc_block(correct[FLAT], qs, strat), SEL: acc_block(correct[SEL], qs, strat),
                BO: acc_block(correct[BO], qs, strat),
                'oracle_ceiling_unattainable': {'label': 'ORACLE: per-question max(flat_rag, always_on) using gold labels; unattainable',
                                                **acc_block(oracle, qs, strat)}}
    vec = {a: [correct[a][q] for q in qs] for a in (FLAT, SEL, BO)}
    mc = {'selective_r1_vs_flat_rag': mcnemar(vec[SEL], vec[FLAT]), 'selective_r1_vs_always_on_branch': mcnemar(vec[SEL], vec[BO]),
          'always_on_branch_vs_flat_rag': mcnemar(vec[BO], vec[FLAT]),
          'note': 'exact two-sided binomial on discordant pairs (analyze_causal_2x2.mcnemar); win = first arm correct, second wrong'}
    fire_rate = {'overall': {'k': sum(fire.values()), 'n': 100, 'rate': r6(sum(fire.values()) / 100)}}
    for s in STRATA:
        sq = [q for q in qs if strat[q] == s]
        fire_rate[s] = {'k': sum(fire[q] for q in sq), 'n': len(sq), 'rate': r6(sum(fire[q] for q in sq) / len(sq))}

    # ---- readiness (spec §5(4), verbatim) ----------------------------------------------------------------------
    def point(a):
        return {'accuracy': accuracy[a]['overall']['accuracy'], 'query_usd_per_q': costs[a]['query_time']['usd_per_q'],
                'query_p95_ms': costs[a]['query_latency_ms']['p95']}

    def dominates(x, y):  # x Pareto-dominates y on (acc up, query USD down, query P95 down)
        ge = x['accuracy'] >= y['accuracy'] and x['query_usd_per_q'] <= y['query_usd_per_q'] and x['query_p95_ms'] <= y['query_p95_ms']
        gt = x['accuracy'] > y['accuracy'] or x['query_usd_per_q'] < y['query_usd_per_q'] or x['query_p95_ms'] < y['query_p95_ms']
        return ge and gt
    pts = {a: point(a) for a in (FLAT, SEL, BO)}
    losses = sorted(q for q in qs if correct[BO][q] and not correct[SEL][q])
    a_ok = not dominates(pts[FLAT], pts[SEL]) and not dominates(pts[BO], pts[SEL])
    b_ok = len(losses) <= 2
    c_ok = fire_rate['overall']['rate'] < 0.35
    readiness = {
        'criteria_source': 'P1-SELECTIVE-BRANCH-SPEC.md §5(4), committed at 31d8f11 (unchanged)',
        'points': pts,
        'a_not_pareto_dominated': {'pass': a_ok, 'dominated_by_flat_rag': dominates(pts[FLAT], pts[SEL]),
                                   'dominated_by_always_on_branch': dominates(pts[BO], pts[SEL])},
        'b_loses_at_most_2_to_always_on': {'pass': b_ok, 'losses': len(losses), 'loss_qids': losses,
                                           'wins_over_always_on': sorted(q for q in qs if correct[SEL][q] and not correct[BO][q])},
        'c_fire_rate_below_0.35': {'pass': c_ok, 'fire_rate': fire_rate['overall']['rate']},
        'ready': a_ok and b_ok and c_ok}

    # ---- SS-assistant facet-prompt risk (spec §5 disclosure) -----------------------------------------------------
    ssa = [q for q in qs if strat[q] == 'single-session-assistant']
    rest = [q for q in qs if strat[q] != 'single-session-assistant']
    def empty_rate(sq):
        return r6(sum(ctx[V2P][q]['branch_mode'] == 'empty' for q in sq) / len(sq))
    risk = {'prediction': 'Branch facet-plan prompt targets things the user mentioned; SS-assistant asks what the assistant said '
                          '-> Branch (Always-On) expected to underperform Flat RAG on SS-assistant',
            'always_on_branch_accuracy': accuracy[BO]['single-session-assistant'], 'flat_rag_accuracy': accuracy[FLAT]['single-session-assistant'],
            'mcnemar_always_on_vs_flat_within_stratum': mcnemar([correct[BO][q] for q in ssa], [correct[FLAT][q] for q in ssa]),
            'empty_branch_rate': {'single-session-assistant': empty_rate(ssa), 'other_strata': empty_rate(rest)},
            'mean_verified_items': {'single-session-assistant': r6(sum(items[q] for q in ssa) / len(ssa)),
                                    'other_strata': r6(sum(items[q] for q in rest) / len(rest))},
            'r1_fire_rate_in_stratum': fire_rate['single-session-assistant'],
            'selective_r1_accuracy': accuracy[SEL]['single-session-assistant']}
    risk['risk_materialized'] = risk['always_on_branch_accuracy']['accuracy'] < risk['flat_rag_accuracy']['accuracy']

    table = [{'qid': q, 'stratum': strat[q], 'r1_fired': fire[q], 'flat_rag_correct': correct[FLAT][q],
              'always_on_correct': correct[BO][q], 'selective_r1_correct': correct[SEL][q], 'branch_mode': ctx[V2P][q]['branch_mode'],
              'branch_items': items[q], 'query_ms': {a: round(lat[a][q], 1) for a in (FLAT, BO, SEL)},
              'query_llm_tokens': {a: per_q[q]['query'][a]['llm_tokens'] for a in (FLAT, BO, SEL)}} for q in qs]
    out = {
        'package': 'P1 Selective Branch live evaluation (pre-registered: P1-SELECTIVE-BRANCH-SPEC.md §5 @ 31d8f11)',
        'arms': {FLAT: 'flat_rag, 16,384 B, qwen3-embedding-8b, deepseek/deepseek-flash, pinned answer.py',
                 BO: 'Always-On Branch = pinned dual_v2 + dual_v2p build_context, Package-1 strip, 9,216 B branch cap, no Diary index',
                 SEL: 'derived: frozen R1 (TEMPORAL_AGG on question text) fired -> always-on Branch answer, else flat_rag; zero extra LLM calls'},
        'checks': checks, 'accuracy': accuracy, 'mcnemar': mc, 'r1_fire_rate': fire_rate,
        'qualifier_preservation': {a: {'k': sum(qual[a].values()), 'n': len(qual[a])} for a in ARMS},
        'cost': {'arms': costs, 'pricing': {'llm_usd_per_1M': PRICES['deepseek/deepseek-flash'], 'source': pareto_audit.PRICE_SOURCE,
                                            'embeddings': 'provider-reported usage.cost'},
                 'latency_definition': 'flat_rag: local retrieval + answer call; Always-On: ledger latencies of V2 retrieve + facet_plan + '
                                       'V2P branch_select + answer (deployable query path; discarded v2 Stage-2 select excluded); '
                                       'Selective: the routed arm\'s per-question latency (R1 regex ~0 ms)',
                 'write_vs_query': 'reported separately; never summed into one raw token count'},
        'spend': spend, 'readiness': readiness, 'ss_assistant_facet_prompt_risk': risk, 'per_question': table}
    (HERE / 'analysis_p1_selective_branch.json').write_text(json.dumps(out, indent=2, sort_keys=False) + '\n')
    print(json.dumps({'accuracy': {a: accuracy[a]['overall'] for a in accuracy}, 'fire': fire_rate['overall'], 'readiness': {
        k: v.get('pass', v) if isinstance(v, dict) else v for k, v in readiness.items() if k != 'points'}, 'spend': spend['total_actual_usd']}, indent=1))


if __name__ == '__main__':
    main()
