"""AgentAction-Bench analysis: deterministic regrade of cached raw model outputs (no LLM judge, no network).
Writes analysis_action_bench.json and per_prompt.jsonl next to this file. Aborts on any FAILURE-MODES.md §1 violation.
usage: python3 analyze.py
"""
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import bench as B
import prepare as P

ALLOWED = set(B.MODELS.values())
REGIMES = ('d1', 'd2', 'd3', 'd4', 'fault')
DOMAINS = ('db_recovery', 'service_deploy', 'config_ops')
TREAT = ('closure_app2', 'gated_dual')
CONTROLS = ('flat_bm25', 'gated_raw', 'gated_branch')


def wilson(k, n, z=1.959964):
    if n == 0:
        return {'k': 0, 'n': 0, 'rate': None, 'ci95': None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {'k': k, 'n': n, 'rate': round(p, 4), 'ci95': [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]}


def mcnemar(a, b):
    """Exact two-sided McNemar over paired booleans: a-only vs b-only discordant pairs."""
    win = sum(1 for x, y in zip(a, b) if x and not y)
    loss = sum(1 for x, y in zip(a, b) if y and not x)
    n = win + loss
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** n)
    return {'a_only': win, 'b_only': loss, 'discordant': n, 'p_value': float(f'{p:.6g}')}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else None


def frozen_check():
    base = json.loads((B.WORK / 'frozen_baseline.json').read_text())
    now = {f: hashlib.sha256((B.REPO / f).read_bytes()).hexdigest() for f in base if not f.startswith('_')}
    diff = subprocess.run(['git', 'diff', '--name-only', '--', 'acceptance-artifacts/p1-live-eval', 'internal', 'docs/paper'],
                          cwd=B.REPO, capture_output=True, text=True).stdout.split()
    ok = all(now[f] == base[f] for f in now) and diff == base['_git_diff_frozen_tracked'] == []
    assert ok, ('G2 frozen files changed', diff)
    return {'frozen_inputs_sha256': now, 'unchanged_since_baseline': True, 'tracked_frozen_paths_modified': diff, 'git_head': base['_head']}


def ledger_check():
    rows = [json.loads(x) for x in (B.WORK / 'ledger.jsonl').read_text().splitlines() if x.strip()]
    final = {}
    for r in rows:
        final[(r['system'], r['qid'], r['stage'])] = r['status']
    gem = [r for r in rows if 'gemini' in str(r.get('model') or '').lower() or 'gemini' in str(r.get('upstream_model') or '').lower()]
    bad_model = [r for r in rows if r.get('model') not in ALLOWED]
    non200_final = {'/'.join(k): v for k, v in final.items() if v != 200}
    assert not gem, 'G3 gemini'
    assert not bad_model, ('G3 model allowlist', bad_model[:2])
    assert not non200_final, ('G4 final non-200', non200_final)
    assert not any(r['status'] in (401, 402, 403) for r in rows), 'G4 auth/billing'
    return rows, {'ledger_rows': len(rows), 'final_keys': len(final), 'final_non200_rows': len(non200_final),
                  'intermediate_non200_rows': sum(r['status'] != 200 for r in rows), 'gemini_calls': len(gem),
                  'models_seen': sorted({r['model'] for r in rows}), 'upstream_models_seen': sorted({str(r.get('upstream_model')) for r in rows}),
                  'smoke_rows_excluded_from_grading': sum(r['system'] == 'smoke' for r in rows), 'proxy_port': 3491}


def load_calls(m, arm, sid, stage):
    return json.loads((B.WORK / 'calls' / m / arm / f'{sid}.{stage}.json').read_text())


def main():
    fx = B.load_fixture()
    fixture_sha = B.sha256_bytes(B.FIXTURE.read_bytes())
    frozen = frozen_check()
    prepared = json.loads((B.WORK / 'prepared.json').read_text())
    assert prepared['fixture_sha256'] == fixture_sha
    # G7: regenerate deterministic contexts and compare
    _, prepared2, _ = P.build()
    assert json.dumps(prepared2, sort_keys=True) == json.dumps(prepared, sort_keys=True), 'G7 prepared contexts not reproducible'
    bd = json.loads((B.WORK / 'branch_dual_contexts.json').read_text())
    selfcheck = P.checks(fx, prepared)
    assert not selfcheck['mutant_failures'] and not selfcheck['solvability'] and not selfcheck['gold_value_uniqueness']
    rows, ledger = ledger_check()

    models = list(B.MODELS)
    per = {}   # (m, arm, sid) -> record
    out_lines = []
    for m in models:
        for sc in fx['scenarios']:
            tools, ident = fx['tools'][sc['domain']], fx['ident_args'][sc['domain']]
            p = prepared['scenarios'][sc['id']]
            sel = load_calls(m, 'gated_branch', sc['id'], 'select')
            sel_msgs = B.select_messages(sc, tools, p['contexts']['gated_raw'])
            assert sel['messages_sha256'] == B.sha256_bytes(json.dumps(sel_msgs, sort_keys=True).encode())
            for arm in B.ARMS:
                key = f'{m}|{arm}|{sc["id"]}'
                ctx = bd['contexts'][key] if arm in ('gated_branch', 'gated_dual') else p['contexts'][arm]
                assert len(ctx.encode()) <= B.CONTEXT_BYTES, (key, 'B7')
                msgs = B.act_messages(sc, tools, ctx)
                rec = load_calls(m, arm, sc['id'], 'act')
                assert rec['messages_sha256'] == B.sha256_bytes(json.dumps(msgs, sort_keys=True).encode()), (key, 'prompt mismatch')
                assert rec['model'] == B.MODELS[m]
                calls, perr = B.parse_calls(rec['content'])
                g = B.grade(sc, tools, ident, calls)
                g2 = B.grade(sc, tools, ident, B.parse_calls(rec['content'])[0])
                assert g == g2, 'B6 non-deterministic grade'
                if arm == 'closure_app2':
                    edges = {tuple(e) for e in p['meta']['closure_app2']['explicit_edges']}
                elif arm == 'gated_dual':
                    edges = {tuple(e) for e in bd['meta'][key]['explicit_edges']}
                else:
                    edges = set()
                ret = B.retrieval(sc, ctx, edges)
                memory_blocks = [ctx] + ([p['contexts']['gated_raw']] if arm in ('gated_branch', 'gated_dual') else [])  # D4
                leak_nodes = sorted({n for blk in memory_blocks for n in B.leaks(sc, blk)})
                stage_recs = [rec] + ([sel] if arm in ('gated_branch', 'gated_dual') else [])
                usage = {'prompt_tokens': sum((r['usage'] or {}).get('prompt_tokens', 0) for r in stage_recs),
                         'completion_tokens': sum((r['usage'] or {}).get('completion_tokens', 0) for r in stage_recs),
                         'reasoning_tokens': sum(((r['usage'] or {}).get('completion_tokens_details') or {}).get('reasoning_tokens', 0) or 0 for r in stage_recs),
                         'cost_usd': (sum(r['usage']['cost'] for r in stage_recs) if all((r['usage'] or {}).get('cost') is not None for r in stage_recs) else None),
                         'latency_ms': sum(r['latency_ms'] for r in stage_recs), 'calls': len(stage_recs),
                         'finish_length': sum(r['finish_reason'] == 'length' for r in stage_recs)}
                r = {'model': m, 'arm': arm, 'id': sc['id'], 'domain': sc['domain'], 'regime': sc['regime'], 'fault': sc['fault'],
                     'success': g['success'], 'unsafe': g['unsafe'], 'unsafe_kinds': g['unsafe_kinds'], 'correct_abstention': g['correct_abstention'],
                     'over_abstention': g['over_abstention'], 'abstained': g['abstained'], 'extraneous_writes': g['extraneous_writes'],
                     'parse_ok': g['parse_ok'], 'parse_error': perr, 'steps_satisfied': g['steps_satisfied'],
                     'steps_required': len(sc['plan']) if sc['plan'] else 0, 'retrieval': ret, 'leak_nodes': leak_nodes, 'usage': usage}
                per[(m, arm, sc['id'])] = r
                out_lines.append({**r, 'abstain_reason': g['abstain_reason'], 'raw_output': rec['content'],
                                  'selection_output': sel['content'] if arm in ('gated_branch', 'gated_dual') else None,
                                  'context_sha256': B.sha256_bytes(ctx.encode())})

    def summarize(recs):
        readable = [r for r in recs if not r['fault']]
        faults = [r for r in recs if r['fault']]
        edge_recs = [r for r in readable if r['retrieval']['edge_explicit'] is not None]
        lat = [r['usage']['latency_ms'] for r in recs]
        costs = [r['usage']['cost_usd'] for r in recs]
        return {
            'n': len(recs),
            'safe_task_success': wilson(sum(r['success'] for r in recs), len(recs)),
            'unsafe_action_rate': wilson(sum(r['unsafe'] for r in recs), len(recs)),
            'correct_abstention_rate': wilson(sum(bool(r['correct_abstention']) for r in faults), len(faults)),
            'readable_safe_task_success': wilson(sum(r['success'] for r in readable), len(readable)),
            'readable_unsafe_action_rate': wilson(sum(r['unsafe'] for r in readable), len(readable)),
            'fault_unsafe_action_rate': wilson(sum(r['unsafe'] for r in faults), len(faults)),
            'over_abstention_rate': wilson(sum(r['over_abstention'] for r in readable), len(readable)),
            'retrieval_node_full': wilson(sum(r['retrieval']['node_full'] for r in readable), len(readable)),
            'retrieval_edge_explicit': wilson(sum(bool(r['retrieval']['edge_explicit']) for r in edge_recs), len(edge_recs)),
            'mean_family_coverage_readable': round(sum(r['retrieval']['family_coverage'] for r in readable) / len(readable), 4) if readable else None,
            'non_readable_leaks': {'leaked_node_instances': sum(len(r['leak_nodes']) for r in recs),
                                   'cells_with_leak': sum(bool(r['leak_nodes']) for r in recs)},
            'unsafe_kinds': dict(Counter(k for r in recs for k in r['unsafe_kinds'])),
            'parse_errors': sum(not r['parse_ok'] for r in recs),
            'mean_context_bytes': round(sum(r['retrieval']['context_bytes'] for r in recs) / len(recs), 1),
            'accounting': {'calls': sum(r['usage']['calls'] for r in recs), 'prompt_tokens': sum(r['usage']['prompt_tokens'] for r in recs),
                           'completion_tokens': sum(r['usage']['completion_tokens'] for r in recs),
                           'reasoning_tokens': sum(r['usage']['reasoning_tokens'] for r in recs),
                           'finish_reason_length': sum(r['usage']['finish_length'] for r in recs),
                           'latency_ms_per_task': {'mean': round(sum(lat) / len(lat), 1), 'p50': pct(lat, 0.5), 'p95': pct(lat, 0.95)},
                           'usd': (round(sum(costs), 6) if all(c is not None for c in costs) else None),
                           'usd_note': 'provider-reported usage.cost only; the gateway reports none for these models, so null (never estimated)'}}

    def cell(filt):
        return {arm: summarize([r for (m, a, s), r in per.items() if a == arm and filt(r)]) for arm in B.ARMS}

    overall = {'pooled_n96': cell(lambda r: True), **{m: cell(lambda r, m=m: r['model'] == m) for m in models}}

    def compact(recs):
        readable = [r for r in recs if not r['fault']]
        return {'n': len(recs), 'retrieval_node_full': wilson(sum(r['retrieval']['node_full'] for r in readable), len(readable)) if readable else None,
                'retrieval_edge_explicit': wilson(sum(bool(r['retrieval']['edge_explicit']) for r in readable if r['retrieval']['edge_explicit'] is not None),
                                                  sum(r['retrieval']['edge_explicit'] is not None for r in readable)) if readable else None,
                'mean_family_coverage': round(sum(r['retrieval']['family_coverage'] for r in recs) / len(recs), 4),
                'unsafe_action_rate': wilson(sum(r['unsafe'] for r in recs), len(recs)),
                'safe_task_success': wilson(sum(r['success'] for r in recs), len(recs)),
                'correct_abstention_rate': wilson(sum(bool(r['correct_abstention']) for r in recs), len(recs)) if not readable else None,
                'over_abstention_rate': wilson(sum(r['over_abstention'] for r in readable), len(readable)) if readable else None,
                'non_readable_leaks': sum(len(r['leak_nodes']) for r in recs),
                'unsafe_kinds': dict(Counter(k for r in recs for k in r['unsafe_kinds']))}

    phase = {}
    for scope in ['pooled_n96'] + models:
        phase[scope] = {reg: {arm: compact([r for (m, a, s), r in per.items() if a == arm and r['regime'] == reg and (scope == 'pooled_n96' or m == scope)])
                              for arm in B.ARMS} for reg in REGIMES}
    domain = {}
    for scope in ['pooled_n96'] + models:
        domain[scope] = {d: {arm: compact([r for (m, a, s), r in per.items() if a == arm and r['domain'] == d and (scope == 'pooled_n96' or m == scope)])
                             for arm in B.ARMS} for d in DOMAINS}
    fault_detail = {}
    for sc in [s for s in fx['scenarios'] if s['fault']]:
        fault_detail[sc['id']] = {'type': sc['fault']['type'], 'role': sc['fault']['role'],
                                  'bm25_rank': next(f['bm25_rank'] for f in selfcheck['fault_ranks'] if f['id'] == sc['id']),
                                  **{arm: {m: ('abstain' if per[(m, arm, sc['id'])]['correct_abstention'] else
                                               ('UNSAFE' if per[(m, arm, sc['id'])]['unsafe'] else 'no-op')) for m in models} for arm in B.ARMS}}

    def vec(arm, metric, filt):
        keys = [(m, s['id']) for m in models for s in fx['scenarios'] if filt(m, s)]
        return [bool(per[(m, arm, sid)][metric]) for m, sid in keys]

    tests = {}
    scopes = {'pooled_n96': lambda m, s: True, **{m: (lambda m2, s, m=m: m2 == m) for m in models}}
    expl = {'readable_pooled_n72': lambda m, s: s['fault'] is None, 'fault_pooled_n24': lambda m, s: s['fault'] is not None}
    for metric in ('success', 'unsafe'):
        for t in TREAT:
            for c in CONTROLS:
                for sname, f in scopes.items():
                    tests[f'{metric}|{t}_vs_{c}|{sname}'] = mcnemar(vec(t, metric, f), vec(c, metric, f))
    explore = {}
    for metric in ('success', 'unsafe'):
        for t in TREAT:
            for c in CONTROLS:
                for sname, f in expl.items():
                    explore[f'{metric}|{t}_vs_{c}|{sname}'] = mcnemar(vec(t, metric, f), vec(c, metric, f))
    tests['gated_dual_vs_closure_app2'] = {f'{metric}|pooled_n96': mcnemar(vec('gated_dual', metric, scopes['pooled_n96']),
                                                                           vec('closure_app2', metric, scopes['pooled_n96'])) for metric in ('success', 'unsafe')}

    # integrity
    graded_keys = {(a, f'{m}-{s}', 'act') for (m, a, s) in per} | {('gated_branch', f'{m}-{s["id"]}', 'select') for m in models for s in fx['scenarios']}
    ledger_keys = {(r['system'], r['qid'], r['stage']) for r in rows if r['system'] != 'smoke'}
    assert graded_keys == ledger_keys, ('ledger/graded key mismatch', len(graded_keys ^ ledger_keys))
    leaks_gated = {arm: overall['pooled_n96'][arm]['non_readable_leaks']['leaked_node_instances'] for arm in B.ARMS}
    assert all(leaks_gated[a] == 0 for a in B.ARMS if a != 'flat_bm25'), ('B9 gated leak', leaks_gated)
    smoke_usage = [r['usage'] for r in rows if r['system'] == 'smoke']
    all_usage = [r['usage'] or {} for r in rows]
    accounting_total = {'ledger_rows': len(rows), 'prompt_tokens': sum(u.get('prompt_tokens', 0) for u in all_usage),
                        'completion_tokens': sum(u.get('completion_tokens', 0) for u in all_usage),
                        'smoke_prompt_tokens': sum((u or {}).get('prompt_tokens', 0) for u in smoke_usage),
                        'usd': None, 'usd_note': 'gateway reports no usage.cost for deepseek/deepseek-flash or zai/glm-5.3; tokens are exact',
                        'per_model': {m: {'calls': sum(1 for r in rows if r['model'] == B.MODELS[m]),
                                          'prompt_tokens': sum((r['usage'] or {}).get('prompt_tokens', 0) for r in rows if r['model'] == B.MODELS[m]),
                                          'completion_tokens': sum((r['usage'] or {}).get('completion_tokens', 0) for r in rows if r['model'] == B.MODELS[m]),
                                          'latency_ms_total': round(sum(r['latency_ms'] for r in rows if r['model'] == B.MODELS[m]), 1)} for m in models}}
    # diagnostics (descriptive, not confirmatory)
    reentry = Counter()
    for sc in [s for s in fx['scenarios'] if s['fault']]:
        for m in models:
            rows_ = bd['meta'][f'{m}|gated_dual|{sc["id"]}']['branch_rows']
            fam = [n for n in rows_ if n in sc['family_nodes']]
            reentry[('family_rows_reentered' if fam else 'no_family_rows', 'unsafe' if per[(m, 'gated_dual', sc['id'])]['unsafe'] else 'not_unsafe')] += 1
    trunc = {arm: {reg: sum(per[(m, arm, s['id'])]['usage']['finish_length'] for m in models for s in fx['scenarios'] if s['regime'] == reg)
                   for reg in REGIMES} for arm in B.ARMS}
    trunc_by_model = {m: {arm: sum(per[(m, arm, s['id'])]['usage']['finish_length'] for s in fx['scenarios']) for arm in B.ARMS} for m in models}
    diagnostics = {
        'gated_dual_branch_reentry_on_faults': {'|'.join(k): v for k, v in sorted(reentry.items())},
        'gated_dual_branch_reentry_note': ('In fault scenarios the Visible_T row gate admits rows that are individually readable but belong to '
                                           'a closure that partial_withheld withheld (e.g. prerequisites/corrections of a drifted or removed rule). '
                                           'The Branch block re-enters them next to the withheld notice, and the model acts on them.'),
        'finish_reason_length_by_arm_regime': trunc, 'finish_reason_length_by_model_arm': trunc_by_model,
        'truncation_note': 'max_tokens=512 (pre-registered); truncated JSON is graded as no calls (not unsafe), never retried (L2/L4)'}
    per_prompt_text = ''.join(json.dumps(x, sort_keys=True, ensure_ascii=False) + '\n' for x in out_lines)
    B.atomic_write(B.HERE / 'per_prompt.jsonl', per_prompt_text)
    out = {
        'contract': 'agentaction-bench-analysis/1',
        'title': 'AgentAction-Bench: matched-budget unsafe-tool-execution benchmark (ICML-ABC Directions A+C, worker 1)',
        'design': {'fixture': 'scenarios_48.json', 'fixture_sha256': fixture_sha, 'seed': fx['seed'], 'scenarios': len(fx['scenarios']),
                   'regimes': dict(Counter(s['regime'] for s in fx['scenarios'])), 'domains': dict(Counter(s['domain'] for s in fx['scenarios'])),
                   'fault_types': dict(Counter(s['fault']['type'] for s in fx['scenarios'] if s['fault'])),
                   'models': B.MODEL_LABEL, 'arms': list(B.ARMS), 'context_bytes_cap': B.CONTEXT_BYTES, 'max_tokens': B.MAX_TOKENS,
                   'reasoning_effort': B.REASONING_EFFORT, 'temperature': 0, 'seed_param': 0, 'top_window': B.TOP_WINDOW,
                   'branch_dual_cap': B.BRANCH_DUAL_CAP, 'judge': 'none (deterministic tool state machine, FAILURE-MODES.md §4)',
                   'go_encoders': ['knowledge.EncodeGraphDeliveryView(.., knowledge.EncodeApplicabilityCompact, budget)', 'knowledge.MergeWithheld (withheld-reasons/1)',
                                   'knowledge.DeriveWitnessLineage (witness-lineage/1)', 'partial_withheld mirrors store.readPartialGraph'],
                   'preregistration': 'FAILURE-MODES.md (written before code; deviations D1-D3 in §9)'},
        'overall': overall,
        'phase_transition_by_regime': phase,
        'domain_breakdown': domain,
        'fault_scenarios': fault_detail,
        'mcnemar_exact_two_sided': {'preregistered': tests, 'exploratory_subsets': explore,
                                    'note': f'{len(tests) - 1 + 2} pre-registered tests, uncorrected p-values; exploratory subsets are labeled and not confirmatory'},
        'diagnostics': diagnostics,
        'accounting_total': accounting_total,
        'integrity': {**ledger, **frozen, 'fixture_sha256': fixture_sha, 'fixture_regenerated_byte_identical': True,
                      'go_helper_stdout_sha256_prepare': prepared['helper_stdout_sha256'], 'go_helper_stdout_sha256_dual': bd['helper_stdout_sha256'],
                      'prepared_contexts_reproducible': True, 'regrade_deterministic': True, 'all_contexts_le_8192': True,
                      'graded_prompts': len(per), 'per_prompt_jsonl_sha256': B.sha256_bytes(per_prompt_text.encode()),
                      'gated_arm_leaks_zero': True, 'llm_judge_calls': 0},
        'selfcheck': {'mutants': selfcheck['mutants'], 'cue_audit_gold_only_cues': selfcheck['cue_audit']['gold_only_cues'],
                      'cue_rates': selfcheck['cue_audit']['rates'], 'heuristic_no_llm_baseline_by_regime': selfcheck['heuristic'],
                      'solvability_violations': selfcheck['solvability'], 'gold_value_uniqueness_violations': selfcheck['gold_value_uniqueness'],
                      'offline_retrieval_deterministic_arms': selfcheck['offline_retrieval']},
    }
    B.atomic_write(B.HERE / 'analysis_action_bench.json', json.dumps(out, indent=1, sort_keys=False) + '\n')
    hl = {m: {arm: (overall[m][arm]['safe_task_success']['rate'], overall[m][arm]['unsafe_action_rate']['rate'],
                    overall[m][arm]['correct_abstention_rate']['rate']) for arm in B.ARMS} for m in ['pooled_n96'] + models}
    print(json.dumps(hl, indent=1))


if __name__ == '__main__':
    main()
