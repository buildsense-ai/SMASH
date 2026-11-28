"""analysis_heldout100.json: pre-registered 100-question unseen held-out LongMemEval-S evaluation
(FAILURE-MODES-ICML-P0P1.md, Package 3) + clearly separated Combined n = 152 (52 diagnostic + 100).

Correct = majority (>= 2 of 3) qwen4-max upstream yes/no. Qualifier = grade.py QUALIFIER_RE rubric.
Tokens = provider-reported prompt + completion tokens from work/heldout100/ledger.jsonl, final
attempt only (pledgemem_graph rows before attempt_boundaries.json are reported as discarded).
"""
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from analyze_causal_2x2 import FROZEN_TREES, PINNED, mcnemar, rate
from common import CONTEXT_BYTES, HERE, load_case, subset_ids
from dual_branch import build_rounds, plain
from grade import QUALIFIER_RE

W = HERE / 'work' / 'heldout100'
STAGED = W / 'branch-stage'
SUBSET_SHA = 'e97e555113b7299d93402b81145adb2469b6b13a070acccbbd540260ddb7b609'
PREREG_COMMIT = 'ea0ed00'
ARMS = ('no_memory', 'flat_rag', 'topic_wiki', 'pledgemem_graph', 'pledgemem_branch_only', 'pledgemem_dual_v2p')
DUAL, BO, DIARY = 'pledgemem_dual_v2p', 'pledgemem_branch_only', 'pledgemem_graph'
CATS = ('knowledge_update', 'temporal_reasoning', 'multi_session', 'abstention')
DIAG_ROOTS = {'flat_rag': 'run', 'topic_wiki': 'run', 'pledgemem_graph': 'run', BO: 'branch_only_52', DUAL: 'dual_v2p', 'no_memory': 'run'}
# Query-time and offline stages per arm, as (ledger system, stage). Dual/Branch-only reuse the Stage-1 calls
# made under system pledgemem_dual_v2 and the Premise-Match select made under pledgemem_dual_v2p.
V2, V2P = 'pledgemem_dual_v2', 'pledgemem_dual_v2p'
STAGES = {
    'no_memory': {'answer': [('no_memory', 'answer')]},
    'flat_rag': {'index': [('flat_rag', 'index')], 'retrieve': [('flat_rag', 'retrieve')], 'answer': [('flat_rag', 'answer')]},
    'topic_wiki': {'index': [('topic_wiki', 'index')], 'answer': [('topic_wiki', 'answer')]},
    'pledgemem_graph': {'index': [('pledgemem_graph', 'index')], 'answer': [('pledgemem_graph', 'answer')]},
    BO: {'index': [(V2, 'index')], 'retrieve': [(V2, 'retrieve')], 'select': [(V2, 'facet_plan'), (V2P, 'branch_select')],
         'answer': [(BO, 'answer')], 'select_v2_stage2_discarded': [(V2, 'branch_select')]},
    DUAL: {'index': [('pledgemem_graph', 'index'), (V2, 'index')], 'retrieve': [(V2, 'retrieve')],
           'select': [(V2, 'facet_plan'), (V2P, 'branch_select')], 'answer': [(DUAL, 'answer')],
           'select_v2_stage2_discarded': [(V2, 'branch_select')]},
}
QUERY_STAGES = ('retrieve', 'select', 'answer')


def read(p):
    return json.loads(Path(p).read_text())


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)] if xs else None


def score(root, system, qids):
    correct, qual, flips, ans = {}, {}, 0, {}
    for q in qids:
        g = [read(root / 'grades' / p / system / f'{q}.json') for p in ('pass1', 'pass2', 'pass3')]
        votes = [x['correct']['label'] for x in g]
        correct[q] = sum(votes) >= 2
        flips += len(set(votes)) > 1
        if 'qualifier' in g[0]:
            qual[q] = sum(x['qualifier']['label'] for x in g) >= 2
        ans[q] = read(root / 'answers' / system / f'{q}.json')
    return correct, qual, flips, ans


def main():
    for f, h in PINNED.items():
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f'{f} changed'
    sub = HERE / 'heldout_subset.json'
    assert hashlib.sha256(sub.read_bytes()).hexdigest() == SUBSET_SHA
    meta = read(sub)
    qids = [q['question_id'] for q in meta['questions']]
    diag = subset_ids()
    assert len(qids) == 100 and not set(qids) & set(diag)
    cases = {q: load_case(q) for q in qids}
    cat = {q: 'abstention' if q.endswith('_abs') else cases[q]['question_type'].replace('-', '_') for q in qids}
    commit_ts = int(subprocess.run(['git', 'show', '-s', '--format=%ct', PREREG_COMMIT], cwd=HERE, capture_output=True, text=True, check=True).stdout)
    rows = [json.loads(l) for l in (W / 'ledger.jsonl').read_text().splitlines() if l.strip()]
    first_ts = min(r['ts'] for r in rows)
    assert first_ts > commit_ts, 'held-out call before pre-registration commit'

    out = {'contract': 'pledgemem-icml-heldout100/1',
           'preregistration': {'commit': PREREG_COMMIT, 'commit_unix': commit_ts, 'first_heldout_call_unix': first_ts,
                               'heldout_subset_sha256': SUBSET_SHA, 'seed': meta['seed'], 'overlap_with_diagnostic_52': 0,
                               'strata': dict(Counter(q['stratum'] for q in meta['questions']))},
           'protocol': {'budget_bytes': CONTEXT_BYTES, 'base_model': 'deepseek/deepseek-flash', 'embed_model': 'openrouter/qwen/qwen3-embedding-8b',
                        'judge_model': 'openrouter/qwen/qwen4-max', 'judge_passes': 3, 'zero_tuning': 'dual_v2.build_context + dual_v2p.build_context unmodified (pinned sha256)',
                        'pledgemem_arm_binary_sha256': hashlib.sha256((W / 'bin' / 'pledgemem-arm').read_bytes()).hexdigest()},
           'standalone_heldout_n100': {}, 'combined_n152': {}, 'checks': {}}
    correct, systems = {}, {}
    for s in ARMS:
        c, qual, flips, ans = score(W, s, qids)
        correct[s] = c
        ctx = {q: read(W / 'contexts' / s / f'{q}.json') for q in qids}
        systems[s] = {'all': rate(c.values()), **{k: rate(c[q] for q in qids if cat[q] == k) for k in CATS},
                      'answerable': rate(c[q] for q in qids if cat[q] != 'abstention'),
                      'qualifier': rate(qual.values()),
                      'abstain_decisions': sum(a['decision'] == 'abstain' for a in ans.values()),
                      'false_abstentions_on_answerable': sum(ans[q]['decision'] == 'abstain' for q in qids if cat[q] != 'abstention'),
                      'answer_errors': sum(a['error'] is not None or a['parse_error'] is not None for a in ans.values()),
                      'judge_3pass_flips': flips,
                      'budget_overflows': [q for q in qids if len(ctx[q]['context'].encode()) > CONTEXT_BYTES],
                      'empty_contexts': sum(not ctx[q]['context'] for q in qids),
                      'context_bytes_median': statistics.median(x['context_bytes'] for x in ctx.values())}
        assert not systems[s]['budget_overflows']
    std = out['standalone_heldout_n100']
    std['systems'] = systems
    std['mcnemar'] = {f'{a}_vs_{b}': mcnemar([correct[a][q] for q in qids], [correct[b][q] for q in qids])
                      for a in (DUAL, BO) for b in ARMS if b != a}
    std['mcnemar_by_category_dual'] = {k: {b: mcnemar([correct[DUAL][q] for q in qids if cat[q] == k], [correct[b][q] for q in qids if cat[q] == k])
                                           for b in ARMS if b != DUAL} for k in CATS}

    # Dual integrity: verbatim items, premise-mismatch trigger quality.
    dctx = {q: read(W / 'contexts' / DUAL / f'{q}.json') for q in qids}
    unverified, modes = [], Counter()
    for q in qids:
        modes[dctx[q]['branch_mode']] += 1
        src = {r['pin']: r['text'] for r in build_rounds(cases[q])}
        for it in dctx[q]['branch_items']:
            if it['body'] not in src.get(it['pin'], '') or plain(it['quote']) not in plain(it['body']) or it['body'] not in dctx[q]['context']:
                unverified.append(f"{q}:{it['pin']}")
        bo = read(W / 'contexts' / BO / f'{q}.json')['context']
        assert dctx[q]['context'].startswith(bo) and 'CONVERGENT DIARY CLOSURE' not in bo, q
    trig = {q: dctx[q]['branch_mode'] == 'premise_mismatch' for q in qids}
    tp = sum(trig[q] for q in qids if cat[q] == 'abstention')
    fp = sum(trig[q] for q in qids if cat[q] != 'abstention')
    n_abs = sum(cat[q] == 'abstention' for q in qids)
    std['dual_branch'] = {
        'unverified_injections': unverified, 'branch_modes': dict(modes),
        'gate_rejected_total': sum(c['branch_gate_rejected'] for c in dctx.values()),
        'branch_parse_errors': [q for q in qids if dctx[q]['branch_parse_error']],
        'premise_mismatch_trigger': {'positives_abs': n_abs, 'negatives_answerable': 100 - n_abs, 'tp': tp, 'fp': fp, 'fn': n_abs - tp,
                                     'precision': round(tp / (tp + fp), 4) if tp + fp else None, 'recall': round(tp / n_abs, 4),
                                     'triggered_qids': sorted(q for q in qids if trig[q]),
                                     'triggered_and_dual_correct': sum(trig[q] and correct[DUAL][q] for q in qids)},
        'abstention_by_type': {t: rate(correct[DUAL][q] for q in qids if q.endswith('_abs') and cases[q]['question_type'] == t)
                               for t in ('multi-session', 'single-session-user')},
    }
    assert not unverified

    # pledgemem_graph index health (as in the frozen run: deferred jobs kept and counted).
    gctx = {q: read(W / 'contexts' / DIARY / f'{q}.json') for q in qids}
    std['pledgemem_graph_index'] = {
        'cases_with_deferred_day_jobs': sum(any(p['deferred'] for p in g['index']['passes']) for g in gctx.values()),
        'empty_contexts': sum(not g['context'] for g in gctx.values()),
        'entries_median': statistics.median(g['index']['entries'] for g in gctx.values()),
        'closure_complete_all': all(g['retrieval'].get('closure_complete', True) for g in gctx.values()),
        'arm_failures_counted_empty': {q: g['index']['arm_failure'] for q, g in gctx.items() if g['index'].get('arm_failure')}}

    # Ledger audit + tokens/latency.
    bounds = read(W / 'attempt_boundaries.json')['boundaries_ts'] if (W / 'attempt_boundaries.json').exists() else {}
    quarantined = read(W / 'quarantine.json') if (W / 'quarantine.json').exists() else {}
    last = {}
    for r in rows:
        last[(r['system'], r['qid'], r['stage'])] = r['status']
    discarded = defaultdict(int)
    tok = defaultdict(lambda: defaultdict(int))     # (system, stage) -> qid -> tokens
    lat = defaultdict(lambda: defaultdict(float))
    last_answer = {}
    for i, r in enumerate(rows):
        if r['status'] == 200 and r['stage'] == 'answer':
            last_answer[(r['system'], r['qid'])] = i
    dup_answers = Counter()
    for i, r in enumerate(rows):
        if r['status'] != 200:
            continue
        if r['stage'] == 'answer' and last_answer[(r['system'], r['qid'])] != i:
            dup_answers[r['system']] += 1   # superseded answer call (e.g. staged Branch-only not reused); not counted
            continue
        t = ((r.get('usage') or {}).get('prompt_tokens') or 0) + ((r.get('usage') or {}).get('completion_tokens') or 0)
        cut = bounds.get(r['qid']) if r['system'] == DIARY else None
        cut = max([c for c in (cut, quarantined.get(f"{r['system']}/{r['qid']}")) if c] or [0])
        if r['ts'] <= cut:
            discarded[r['system']] += t
            continue
        tok[(r['system'], r['stage'])][r['qid']] += t
        lat[(r['system'], r['stage'])][r['qid']] += r['latency_ms']
    nonok = Counter(str(r['status']) for r in rows if r['status'] != 200)
    # dual_v2 Stage-2 select whose output dual_v2p replaces: DeepSeek 502 "empty reply ... whole output spent on
    # reasoning" at the pinned 4,096-token cap persisted on every attempt (staged, finalize, and one recompute via
    # the replay proxy with identical candidate_pins). Not used by the Dual or Branch-only contexts.
    allowed = {('pledgemem_dual_v2', q, 'branch_select') for q in ('gpt4_f420262c', '88432d0a')}
    final_bad = sorted('/'.join(k) for k, v in last.items() if v != 200 and k not in allowed)
    final_allowed = sorted('/'.join(k) for k, v in last.items() if v != 200 and k in allowed)
    out['checks']['ledger'] = {'rows': len(rows), 'non_200_attempts': dict(nonok), 'final_non_200': final_bad,
                               'final_non_200_discarded_stage_deterministic': final_allowed,
                               'auth_errors': sum(r['status'] in (401, 403) for r in rows),
                               'discarded_attempt_tokens': dict(discarded), 'attempt_boundaries': bounds,
                               'quarantine': quarantined, 'superseded_answer_calls': dict(dup_answers)}
    jrows = [json.loads(l) for l in (W / 'ledger-judge.jsonl').read_text().splitlines() if l.strip()]
    jlast = {}
    for r in jrows:
        jlast[(r['qid'], r['stage'])] = r['status']
    out['checks']['ledger_judge'] = {'rows': len(jrows), 'non_200_attempts': dict(Counter(str(r['status']) for r in jrows if r['status'] != 200)),
                                     'final_non_200': sorted(f'{q}/{s}' for (q, s), v in jlast.items() if v != 200),
                                     'tokens': sum(((r.get('usage') or {}).get('prompt_tokens') or 0) + ((r.get('usage') or {}).get('completion_tokens') or 0)
                                                   for r in jrows if r['status'] == 200)}
    assert not final_bad and not out['checks']['ledger']['auth_errors'] and not out['checks']['ledger_judge']['final_non_200']

    table = {}
    for s in ARMS:
        per = {}
        for stage, keys in STAGES[s].items():
            vals = [sum(tok[k][q] for k in keys) for q in qids]
            per[stage] = {'total': sum(vals), 'per_question_mean': round(sum(vals) / len(qids))}
        deploy = sum(v['total'] for k, v in per.items() if k != 'select_v2_stage2_discarded')
        per['total_deployable'] = {'total': deploy, 'per_question_mean': round(deploy / len(qids))}
        if 'select_v2_stage2_discarded' in per:
            ex = deploy + per['select_v2_stage2_discarded']['total']
            per['total_as_executed'] = {'total': ex, 'per_question_mean': round(ex / len(qids))}
        local = {q: read(W / 'contexts' / s / f'{q}.json').get('retrieval_latency_ms', 0.0) or 0.0 for q in qids}
        if s in (DUAL,):
            local = {q: gctx[q]['retrieval_latency_ms'] for q in qids}   # Diary closure retrieval (local, no model)
        if s == BO:
            local = {q: 0.0 for q in qids}
        if s in (DUAL, BO):  # model latencies of query-time stages from the ledger (excludes the discarded v2 select)
            query = [local[q] + sum(lat[k][q] for st in QUERY_STAGES for k in STAGES[s].get(st, [])) for q in qids]
        else:
            query = [local[q] + read(W / 'answers' / s / f'{q}.json')['latency_ms'] for q in qids]
        idx = [read(W / 'contexts' / s / f'{q}.json').get('index_elapsed_ms', 0) or 0 for q in qids]
        if s in (DUAL, BO):  # Branch index wall time from the run that made the calls (staged run when replayed)
            bidx = {q: (read(STAGED / 'contexts' / DUAL / f'{q}.json') if (STAGED / 'done' / q).exists() else dctx[q])['index_elapsed_ms'] or 0 for q in qids}
            idx = [(gctx[q]['index_elapsed_ms'] if s == DUAL else 0) + bidx[q] for q in qids]
        extra = {}
        if s == BO:  # pre-registered definition adds the upstream Diary retrieval (as-executed derivation from the Dual)
            pre = [x + gctx[q]['retrieval_latency_ms'] for x, q in zip(query, qids)]
            extra = {'query_latency_ms_prereg_incl_diary_retrieval': {'p50': round(pct(pre, 0.5), 1), 'p95': round(pct(pre, 0.95), 1)}}
        table[s] = {'tokens': per, 'query_latency_ms': {'p50': round(pct(query, 0.5), 1), 'p95': round(pct(query, 0.95), 1)}, **extra,
                    'index_wall_ms': {'p50': pct(idx, 0.5), 'p95': pct(idx, 0.95)}}
    std['cost'] = {'note': 'tokens = provider prompt+completion; Dual index includes the pledgemem_graph Diary index it consumes; '
                           'select = facet plan + Premise-Match select; select_v2_stage2_discarded = dual_v2 Stage-2 select whose '
                           'output dual_v2p replaces (as executed, not needed by the deployed pipeline). Query latency = local '
                           'retrieval + model calls on the query path + answer, measured from the ledger rows of the calls actually made '
                           '(record/replay finalization makes context-recorded timings ~0). Branch-only query latency excludes the '
                           'Diary (not needed to build it); the pre-registered variant that includes it is reported alongside.', 'arms': table}

    # Combined n = 152 (diagnostic 52 + held-out 100), labelled separately.
    comb = {}
    for s in ARMS:
        dc, _, _, _ = score(HERE / 'work' / DIAG_ROOTS[s], s, diag)
        comb[s] = [dc[q] for q in diag] + [correct[s][q] for q in qids]
    out['combined_n152'] = {
        'label': 'COMBINED 52 diagnostic (used for error analysis during development) + 100 held-out; NOT a held-out result',
        'systems': {s: rate(comb[s]) for s in ARMS},
        'mcnemar_dual_vs': {b: mcnemar(comb[DUAL], comb[b]) for b in ('topic_wiki', 'flat_rag', DIARY, BO, 'no_memory')}}

    # Record/replay audit (replay_proxy.py): the authoritative pinned Dual run must have made no upstream call
    # for any request that the staged run had already answered with 200.
    fin = [json.loads(l) for l in (W / 'finalize.jsonl').read_text().splitlines() if l.strip()] if (W / 'finalize.jsonl').exists() else []
    rp = [json.loads(l) for l in (STAGED / 'replay-ledger.jsonl').read_text().splitlines() if l.strip()] if (STAGED / 'replay-ledger.jsonl').exists() else []
    done = {q: float((STAGED / 'done' / q).read_text()) for q in qids if (STAGED / 'done' / q).exists()}
    finq = {f['qid'] for f in fin}
    phase = [r for r in rp if r['qid'] in finq and r['qid'] in done and r['ts'] > done[r['qid']]]
    staged_ok = {r['key'] for r in rp if r['status'] == 200 and not r['hit'] and r['qid'] in done and r['ts'] <= done[r['qid']]}
    out['checks']['record_replay'] = {
        'staged_questions': len(done), 'finalized_via_contexts2': len(fin),
        'finalize_phase_requests': len(phase), 'finalize_phase_replay_hits': sum(r['hit'] for r in phase),
        'finalize_phase_upstream_for_already_recorded_key': sum(1 for r in phase if not r['hit'] and r['key'] in staged_ok),
        'finalize_phase_upstream_retry_of_failed_staged_call': sum(1 for r in phase if not r['hit'] and r['key'] not in staged_ok),
        'branch_only_reuse': dict(Counter(f['bo_reuse'].split(':')[0] for f in fin))}
    assert not out['checks']['record_replay']['finalize_phase_upstream_for_already_recorded_key']

    before = (HERE / 'work' / 'icml-frozen-before.sha256').read_text()
    after = subprocess.run(f'find {FROZEN_TREES} -type f -print0 | sort -z | xargs -0 shasum -a 256',
                           shell=True, cwd=HERE, capture_output=True, text=True, check=True).stdout
    assert before == after, 'frozen tree changed'
    out['checks']['frozen_trees_unchanged'] = {'files': before.count('\n'), 'sha256': hashlib.sha256(after.encode()).hexdigest(), 'ok': True}
    out['checks']['pinned_file_sha256'] = PINNED
    (HERE / 'analysis_heldout100.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({
        'heldout': {s: [v['all']['k']] + [v[k]['k'] for k in CATS] + [v['qualifier']['k'], v['qualifier']['n']] for s, v in systems.items()},
        'mcnemar_dual': {k: (v['win'], v['loss'], v['p_value']) for k, v in std['mcnemar'].items() if k.startswith(DUAL)},
        'mcnemar_bo': {k: (v['win'], v['loss'], v['p_value']) for k, v in std['mcnemar'].items() if k.startswith(BO)},
        'trigger': std['dual_branch']['premise_mismatch_trigger'], 'modes': dict(modes),
        'tokens': {s: {k: v['per_question_mean'] for k, v in t['tokens'].items()} for s, t in table.items()},
        'latency': {s: t['query_latency_ms'] for s, t in table.items()},
        'combined': {s: v['k'] for s, v in out['combined_n152']['systems'].items()},
        'combined_mcnemar': {k: (v['win'], v['loss'], v['p_value']) for k, v in out['combined_n152']['mcnemar_dual_vs'].items()},
        'graph_index': std['pledgemem_graph_index'], 'ledger': {k: v for k, v in out['checks']['ledger'].items() if k != 'attempt_boundaries'},
    }, indent=1))


if __name__ == '__main__':
    main()
