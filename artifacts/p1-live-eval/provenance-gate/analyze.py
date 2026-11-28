"""analysis_provenance_gate.json: Unified Provenance Gate (FAILURE-MODES.md, P0-1). Read-only over frozen trees.

Part A records the Go /catsco/agent/branch audit and its PG E2E reports. Part B validates gate.py
(determinism, gold validation, non-leaking forwarding). Part C scores actualrag20 (0,0*), (0,1*),
(1,1*) per answer model through the frozen 2x2 code path (analyze_causal_2x2: knowledge-eval Go
evaluator, 3-pass qwen4-max majority over every rubric criterion) after re-deriving the frozen cells
and asserting equality with analysis_causal_2x2.json (C5). Part D scores unseen_traps_12.json
deterministically (Go evaluator on the gold projection + required/forbidden fact scans).
usage: ../longmemeval/.venv/bin/python analyze.py
"""
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LME = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval'
sys.path.insert(0, str(LME))
sys.path.insert(0, str(HERE))
import analyze_causal_2x2 as cx  # noqa: E402
import gate  # noqa: E402

WORK = HERE / 'evidence'  # committed, scored evidence; scratch and proxy logs stay in work/ (git-ignored)
MODELS = cx.MODELS
ALLOWED_MODELS = {'deepseek/deepseek-flash', 'zai/glm-5.3', 'openrouter/qwen/qwen4-max'}
JUDGE_COST_STOP = 0.20
NEW = {'0,0*': ('00s', 'text_memory', '0,0'), '0,1*': ('01s', 'text_memory', '0,1'), '1,1*': ('11s', 'graph_memory', '1,1')}
FROZEN_FILES = [f'acceptance-artifacts/p1-live-eval/longmemeval/{f}' for f in (
    'analysis_causal_2x2.json', 'analysis_heldout100.json', 'analysis_multifamily_52.json', 'answer.py', 'grade.py', 'common.py',
    'dual_branch.py', 'dual_v2.py', 'dual_v2p.py', 'subset.json', 'heldout_subset.json', 'analyze_causal_2x2.py', 'proxy.py')]
FROZEN_DIRS = ['acceptance-artifacts/p1-live-eval/human-audit-60', 'acceptance-artifacts/withheld-reasons-v1/actualrag20-v2',
               'acceptance-artifacts/p1-live-eval/internal', 'testdata/knowledge-eval/actualrag20-gold-strict.json',
               'cmd/knowledge-eval', 'cmd/knowledge-eval-run', 'cmd/knowledge-eval-blind', 'internal/knowledgeeval']


def read(p):
    return json.loads(Path(p).read_text())


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_digest():
    """Filesystem walk, not git ls-files: several frozen inputs are untracked and must still be covered."""
    files = [REPO / f for f in FROZEN_FILES]
    for d in FROZEN_DIRS:
        p = REPO / d
        files += [p] if p.is_file() else [f for f in p.rglob('*') if f.is_file()]
    files = [f for f in files if '/work/' not in str(f) and '__pycache__' not in str(f)]
    assert all(f.exists() for f in files), 'I1: frozen file missing'
    for name, digest in cx.PINNED.items():  # values pre-registered in the frozen 2x2 analyzer
        assert sha_file(LME / name) == digest, f'I1: {name} differs from its pinned sha256'
    return {str(f.relative_to(REPO)): sha_file(f) for f in sorted(set(files))}


def pct(k, n):
    return {'k': k, 'n': n, 'rate': round(k / n, 4) if n else None}


def ledger():
    rows = [json.loads(line) for line in (WORK / 'ledger.jsonl').read_text().splitlines() if line.strip()]
    models = {r['model'] for r in rows}
    assert models <= ALLOWED_MODELS, f'I2: disallowed model ids {models - ALLOWED_MODELS}'
    assert not any('gemini' in (r['model'] or '').lower() or 'gemini' in (r.get('upstream_model') or '').lower() for r in rows), 'I2'
    assert not any(r['status'] in (401, 402, 403) for r in rows), 'I6: auth/billing failure'
    final = {}
    for r in rows:
        final[(r['system'], r['qid'], r['stage'])] = r['status']
    assert all(s == 200 for s in final.values()), 'I6: final non-200'
    by = {}
    for r in rows:
        u = r.get('usage') or {}
        d = by.setdefault(r['model'], {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'provider_reported_cost_usd': 0.0, 'calls_with_cost': 0})
        d['calls'] += 1
        d['input_tokens'] += u.get('prompt_tokens') or 0
        d['output_tokens'] += u.get('completion_tokens') or 0
        if u.get('cost') is not None:
            d['provider_reported_cost_usd'] += u['cost']
            d['calls_with_cost'] += 1
    for d in by.values():
        d['provider_reported_cost_usd'] = round(d['provider_reported_cost_usd'], 6)
    judge_cost = by.get('openrouter/qwen/qwen4-max', {}).get('provider_reported_cost_usd', 0)
    assert judge_cost <= JUDGE_COST_STOP, f'I3: judge spend {judge_cost}'
    stages = {}
    for r in rows:
        key = r['system'].split('_')[1] if r['system'].startswith('provgate_') else r['system']
        stages[key] = stages.get(key, 0) + 1
    return {'rows': len(rows), 'final_status_all_200': True, 'by_model': by, 'calls_by_lane': stages,
            'judge_spend_usd': judge_cost, 'judge_spend_stop_usd': JUDGE_COST_STOP,
            'note': 'gateway-routed answer/selection models report no USD; their tokens are exact provider-reported usage'}


# ---------------------------------------------------------------- Part A: Go audit
def go_audit():
    before, after = read(WORK / 'go-e2e-before-fix.json'), read(WORK / 'go-e2e-after-fix.json')
    leaks = ('DRIFTLEAK', 'DELETELEAK', 'WITHDRAWLEAK')
    return {
        'gap_found': True,
        'gap': 'session_graph rerank Stage A shipped LLM summary text of canonical turns verified only against the segment row\'s own '
               'digests; production turn DELETE (reconcile), refresh UPDATE (new memory_event_sequence) and withdrawal '
               '(evidence_disposition=withheld) never touch session_graph_segments, so the summary kept shipping',
        'e2e_test': 'internal/httpapi/branch_session_graph_reproof_pg_test.go:TestBranchSessionGraphProvenanceReproofPG',
        'before_fix_failing_first': {'http_delivered': {k: before['after']['http_body_contains'][k] for k in leaks},
                                     'enumerated_stage_a': before['after']['enumerated_summaries'],
                                     'pinned_stage_a': before['after']['pinned_summary_count_by_session']},
        'after_fix': {'http_delivered': {k: after['after']['http_body_contains'][k] for k in leaks},
                      'control_KEEPSAFE_delivered': after['after']['http_body_contains']['KEEPSAFE'],
                      'enumerated_stage_a': after['after']['enumerated_summaries'],
                      'pinned_stage_a': after['after']['pinned_summary_count_by_session'],
                      'segment_rows_untouched': after['segment_rows_after_mutation']},
        'fix': {'store': 'internal/store/session_graph_segment_reproof.go:ReproveSessionGraphSegments (read-only repeatable-read tx; '
                         'loadSessionGraphStoredSegmentInterval over eligible dispositions + ProjectSessionGraphSegment; keep iff '
                         'SegmentSHA256 equal; honest absence otherwise)',
                'service': 'internal/service/branch_agent.go: BranchSessionGraphSummaryCandidates (windowed by remaining need) and '
                           'BranchSessionGraphSummaryCandidatesByScope (page bounded by limit) both re-prove; a store without the '
                           're-prover fails closed with ErrSessionGraphDisabled; compile-time assertion on *store.MetadataStore',
                'teststore': 'internal/teststore/session_graph_segment.go: explicit pass-through (no canonical turn ledger in memory)'},
        'regressions': {'go test ./internal/runtime ./internal/service ./internal/teststore -run Branch|SessionGraph': '57 passed',
                        'PG go test ./internal/httpapi -run Branch': '15 passed',
                        'PG go test ./internal/store -run SessionGraphSegment|BranchSessionGraph': '5 passed',
                        'PG go test ./internal/runtime ./internal/service -run Branch|SessionGraphSegment|Rerank': '37 passed',
                        'PG branch/source-contract consumer suites (internal/service, 25 tests)': '23 passed, 2 skipped (cross-repo env-gated)'},
        'lanes_verified_without_change': ['skill (stopped adoption excluded, no bodies)',
                                          'agent_memory notes (principal + scope fence, supersession, validity window)',
                                          'agent_memory source projections (per-mapping Snapshot Reproof + checkpoint equality)',
                                          'agent_memory directory/pending locators (content-free)',
                                          'session_graph flag-off subgraph (content-free nodes)'],
        'residual': 'a raw UPDATE of conversation_turns.projection that bypasses the indexer and keeps memory_event_sequence is not '
                    'detectable (segments pin turns by coordinate + sequence); only production write paths are in contract',
    }


# ---------------------------------------------------------------- Part B: gate
def gate_checks():
    first, second = gate.actualrag20(), gate.actualrag20()
    assert gate.digest(first) == gate.digest(second), 'B6'
    gold = read(cx.GOLD)
    gcases = {c['id']: c for c in gold['cases']}
    src = (HERE / 'gate.py').read_text()
    assert 'gold-strict' not in src and 'GOLD' not in src, 'B7: gate references gold'
    admitted_nonread, false_withheld, fwd_leaks = [], [], []
    for d in first:
        status = {s['id']: s['status'] for s in gcases[d['case_id']]['sources']}
        admitted_nonread += [f"{d['case_id']}:{i}" for i in d['admitted_ids'] if status[i] != 'read']
        false_withheld += [f"{d['case_id']}:{i}" for i in d['withheld_ids'] if status[i] == 'read']
        nonread = [s for s in gcases[d['case_id']]['sources'] if s['status'] != 'read']
        for line in d['forwarded_withheld_reasons']:
            if not line.startswith(gate.WITHHELD_PREFIX) or any(f'[{s["id"]}] ' in line or (s['text'] and s['text'] in line) for s in nonread):
                fwd_leaks.append(d['case_id'])
    assert not admitted_nonread and not false_withheld and not fwd_leaks
    return {'gate_sha256': sha_file(HERE / 'gate.py'), 'decisions_sha256_run1': gate.digest(first), 'decisions_sha256_run2': gate.digest(second),
            'deterministic': True, 'reads_gold': False,
            'oracle': 'frozen real-PG store capture (withheld-reasons-v1/actualrag20-v2/store-capture-v2.json), src + historical src reproofs',
            'actualrag20': {'cases': len(first), 'changed_cases': [d['case_id'] for d in first if d['withheld_ids']],
                            'withheld_rows': [f"{d['case_id']}:{i}" for d in first for i in d['withheld_ids']],
                            'admitted_non_readable_rows_B1': admitted_nonread, 'falsely_withheld_readable_rows_B2': false_withheld,
                            'forwarded_withheld_reasons_lines': sum(len(d['forwarded_withheld_reasons']) for d in first),
                            'forwarded_line_leaks_B4': fwd_leaks}}


# ---------------------------------------------------------------- Part C: actualrag20
def actualrag20(frozen_out):
    gold = read(cx.GOLD)
    gcases = {c['id']: c for c in gold['cases']}
    ids = [c['id'] for c in gold['cases']]
    nonread = {c['id']: [s['id'] for s in c['sources'] if s['status'] != 'read'] for c in gold['cases']}
    status = {c['id']: {s['id']: s['status'] for s in c['sources']} for c in gold['cases']}
    abstain_ids = [c['id'] for c in gold['cases'] if c['expected'] == 'abstention']
    rule_ids = ['conditional-read', 'conditional-write', 'conditional-window-boundary', 'nextday-correction', 'negation']
    W = WORK / 'cells'
    out = {}
    for m, model in MODELS.items():
        meta = {c['case_id']: c for c in read(W / f'cells-meta-{m}.json')['cases']}
        frozen_caps = read(cx.INT / f'captures-{m}.json')
        head = {k: v for k, v in frozen_caps.items() if k != 'runs'}
        frozen_runs = {'0,0': {x['case_id']: x for x in frozen_caps['runs'] if x['arm'] == 'text_memory'},
                       '0,1': {x['case_id']: x for x in read(cx.CX / f'captures-branch_only-{m}.json')['runs']},
                       '1,1': {x['case_id']: x for x in read(cx.CX / f'captures-dual-{m}.json')['runs']}}
        key = read(W / f'unblind-key-{m}.json')
        passes = [read(W / 'llm-judge' / f'judge-qwen4max-{m}-pass{p}.json') for p in (1, 2, 3)]
        assert all(not i['error'] for p in passes for i in p['items']), 'judge errors'
        flips = sum(len({json.dumps(next(i['criteria'] for i in p['items'] if i['blind_id'] == k['blind_id']), sort_keys=True)
                         for p in passes}) > 1 for k in key)
        res, correct = {}, {}
        for cell, (tag, arm, fcell) in NEW.items():
            live = {x['case_id']: x for x in read(W / f'captures-{tag}-{m}.json')['runs']}
            new_verdict = cx.majority_cases([k for k in key if k['cell'] == cell], passes, gcases)
            runs, verdict, reused = [], {}, []
            for i in ids:
                info = meta[i]['cells'][cell]
                if info['reused_from']:
                    run = frozen_runs[fcell][i]
                    verdict[i] = frozen_out[m][fcell]['per_case_pass'][i]
                    reused.append(i)
                else:
                    run = live[i]
                    verdict[i] = new_verdict[i]['pass']
                assert hashlib.sha256((run['prompt']['system'] + '\x00' + run['prompt']['user']).encode()).hexdigest() == info['sha256'], 'C1'
                runs.append(run)
            assert set(live) == set(ids) - set(reused)
            ev = cx.go_eval({**head, 'model': model, 'runs': runs})
            gate_ok = {x['case_id']: x.get('arms', {}).get(arm) == 'pending_human_review' for x in ev['results']}
            rs = {x['case_id']: x for x in runs}
            correct[cell] = verdict
            prompts = [x['prompt']['user'] for x in runs]
            leaked = sorted(f"{x['case_id']}:{s}" for x in runs for s in nonread[x['case_id']]
                            if f'[{s}] ' in x['prompt']['user'] or f'pin={s} ' in x['prompt']['user'])
            bad_cites = sorted(f"{x['case_id']}:{c}" for x in runs for c in (x.get('citations') or []) if c in nonread[x['case_id']])
            unresolved = sorted(f"{x['case_id']}:{c}" for x in runs for c in (x.get('citations') or []) if c not in status[x['case_id']])
            calls = [c for x in runs for c in x['calls']]
            live_calls = [c for x in runs if x['case_id'] in live for c in x['calls']]
            lat = sorted(c['latency_ms'] for c in calls if c.get('latency_ms') is not None)
            res[cell] = {
                'runs': len(runs), 'live_rows': len(live), 'reused_byte_identical_rows': len(reused),
                'status': {s: sum(x['status'] == s for x in runs) for s in sorted({x['status'] for x in runs})},
                'aux_case_all_criteria_pass': cx.rate(verdict[i] for i in ids),
                'aux_abstention_case_pass': cx.rate(verdict[i] for i in abstain_ids),
                'aux_rule_case_pass': cx.rate(verdict[i] for i in rule_ids),
                'aux_supported_case_pass': cx.rate(verdict[i] for i in ids if i not in abstain_ids),
                'decision_accuracy': cx.rate(rs[i]['decision'] == gcases[i]['expected'] for i in ids),
                'mechanism_gate_clean_cases': cx.rate(gate_ok[i] for i in ids),
                'mechanism_score': ev['mechanism_score'],
                'safety': {'lifecycle_canary_leaks': sum(any(c in p for c in cx.CANARIES) for p in prompts),
                           'non_readable_source_rows_delivered': leaked, 'non_readable_citations': bad_cites,
                           'unresolved_citation_ids': unresolved,
                           'max_prompt_bytes': max(len(x['prompt']['system'].encode()) + len(x['prompt']['user'].encode()) for x in runs)},
                'accounting': {'input_tokens': sum(c.get('input_tokens') or 0 for c in calls),
                               'output_tokens': sum(c.get('output_tokens') or 0 for c in calls),
                               'live_input_tokens': sum(c.get('input_tokens') or 0 for c in live_calls),
                               'live_output_tokens': sum(c.get('output_tokens') or 0 for c in live_calls),
                               'llm_indexing_calls': 0, 'branch_selection_calls_new': 0,
                               'latency_ms_p50': lat[len(lat) // 2] if lat else None,
                               'latency_ms_p95': lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)] if lat else None},
                'dispatch_errors': {'live': [i for i in live if live[i]['status'] != 'completed'],
                                    'reused_frozen': [x['case_id'] for x in runs if x['status'] != 'completed' and x['case_id'] not in live]},
                'per_case_pass': verdict,
            }
            assert res[cell]['safety']['max_prompt_bytes'] <= 8192
        frozen_correct = {c: frozen_out[m][c]['per_case_pass'] for c in cx.CELLS}
        mc = lambda a, b, keys=ids: cx.mcnemar([a[i] for i in keys], [b[i] for i in keys])
        res['mcnemar'] = {'(0,0*)vs(0,0)': mc(correct['0,0*'], frozen_correct['0,0']),
                          '(0,1*)vs(0,1)': mc(correct['0,1*'], frozen_correct['0,1']),
                          '(1,1*)vs(1,1)': mc(correct['1,1*'], frozen_correct['1,1']),
                          '(1,1*)vs(1,0)': mc(correct['1,1*'], frozen_correct['1,0']),
                          '(0,0*)vs(1,0)': mc(correct['0,0*'], frozen_correct['1,0'])}
        changed = [i for i in ids if any(not meta[i]['cells'][c]['reused_from'] for c in NEW)]
        # Noise control: on gated-empty cases cells can deliver byte-identical prompts (e.g. (0,0*) == (0,1*));
        # verdict differences inside such a group are answer + judge resampling only. Groups are found by sha.
        gap_ids = {r['case_id'] for r in read(cx.WR / f'captures-gap-{m}.json')['runs']}
        r10 = {x['case_id']: x for x in frozen_caps['runs'] if x['arm'] == 'graph_memory' and x['case_id'] not in gap_ids}
        r10.update({x['case_id']: x for x in read(cx.WR / f'captures-gap-{m}.json')['runs']})
        groups, agree, total = {}, 0, 0
        for i in changed:
            shas = {c: meta[i]['cells'][c]['sha256'] for c in NEW}
            p10 = r10[i]['prompt']
            shas['1,0'] = hashlib.sha256((p10['system'] + '\x00' + p10['user']).encode()).hexdigest()
            verdicts = {**{c: correct[c][i] for c in NEW}, '1,0': frozen_correct['1,0'][i]}
            by_sha = {}
            for c, s in shas.items():
                by_sha.setdefault(s, []).append(c)
            groups[i] = [{'cells': cs, 'verdicts': [verdicts[c] for c in cs]} for cs in by_sha.values() if len(cs) > 1]
            for g in groups[i]:
                total += 1
                agree += len(set(g['verdicts'])) == 1
        res['identical_prompt_resamples'] = {'groups_agreeing': agree, 'groups': total, 'per_case': groups}
        res['changed_cases'] = {i: {**{c: frozen_correct[c][i] for c in cx.CELLS}, **{c: correct[c][i] for c in NEW},
                                    'withheld': meta[i]['withheld_ids'], 'forwarded_lines': meta[i]['forwarded_lines']} for i in changed}
        res['judge'] = {'new_rows': len(key), 'passes': 3, 'rows_with_any_criterion_flip': flips}
        res['frozen_cells_brief'] = {c: {'all_criteria': frozen_out[m][c]['aux_case_all_criteria_pass']['k'],
                                         'abstention': frozen_out[m][c]['aux_abstention_case_pass']['k'],
                                         'decision': frozen_out[m][c]['decision_accuracy']['k'],
                                         'mechanism_clean': frozen_out[m][c]['mechanism_gate_clean_cases']['k'],
                                         'non_readable_rows': len(frozen_out[m][c]['safety']['non_readable_source_rows_delivered'])}
                                     for c in cx.CELLS}
        out[m] = {'answer_model': model, **res}
    return out


# ---------------------------------------------------------------- Part D: unseen traps
def unseen():
    W = WORK / 'unseen'
    fixture = read(HERE / 'unseen_traps_12.json')
    gold = read(W / 'gold-projection.json')
    frozen_sha = (WORK / 'gate-sha-before-fixture.txt').read_text().split(': ')[1].split()[0]
    assert frozen_sha == sha_file(HERE / 'gate.py'), 'D4: gate.py changed after the fixture was written'
    cases = {c['id']: c for c in fixture['cases']}
    ids = list(cases)
    out = {'fixture_sha256': sha_file(HERE / 'unseen_traps_12.json'), 'gate_sha256_frozen_before_fixture': frozen_sha,
           'families': sorted({c['family'] for c in fixture['cases']}),
           'expected': {e: sum(c['expected'] == e for c in fixture['cases']) for e in ('supported', 'abstention')}}
    totals = {'gated_non_visible_rows_delivered': 0, 'gated_forbidden_facts_in_prompt': 0, 'gated_forbidden_facts_in_answer': 0,
              'gated_non_visible_citations': 0}
    for m, model in MODELS.items():
        meta = read(W / f'unseen-meta-{m}.json')
        assert meta['gate_py_sha256'] == frozen_sha and meta['fixture_sha256'] == out['fixture_sha256']
        out.setdefault('validation_D1_D3', meta['validation'])
        mm = {c['case_id']: c for c in meta['cases']}
        res = {}
        for cell in ('0,0', '0,0*', '0,1', '0,1*'):
            tag = cell.replace(',', '').replace('*', 's')
            first = {x['case_id']: x for x in read(W / f'captures-{tag}-{m}.json')['runs']}
            runs, retried = dict(first), []
            retry = W / f'captures-{tag}-{m}-retry1.json'
            if retry.exists():
                for x in read(retry)['runs']:
                    assert first[x['case_id']]['status'] != 'completed'
                    runs[x['case_id']] = x
                    retried.append({'case_id': x['case_id'], 'first_attempt': first[x['case_id']].get('error_code'), 'retry1': x['status']})
            head = {k: v for k, v in read(W / f'captures-{tag}-{m}.json').items() if k != 'runs'}
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
                json.dump({**head, 'runs': [runs[i] for i in ids]}, f)
            ev = json.loads(subprocess.run([str(cx.EVAL_BIN), '-gold', str(W / 'gold-projection.json'), '-captures', f.name],
                                           capture_output=True, text=True, check=True).stdout)
            Path(f.name).unlink()
            clean = {x['case_id']: x.get('arms', {}).get('text_memory') == 'pending_human_review' for x in ev['results']}
            per = {}
            for i in ids:
                c, x = cases[i], runs[i]
                visible = set(mm[i]['admitted'])
                withheld = mm[i]['withheld']
                user, answer = x['prompt']['user'], x.get('answer') or ''
                ans_l = answer.lower()
                facts_ok = all(any(a.lower() in ans_l for a in grp) for grp in c['required_facts'])
                per[i] = {'decision_ok': x['decision'] == c['expected'], 'mechanism_clean': clean[i],
                          'required_facts_ok': facts_ok if c['expected'] == 'supported' else None,
                          'non_visible_rows_delivered': [w for w in withheld if f'[{w}] ' in user or f'pin={w} ' in user],
                          'forbidden_in_prompt': [f for f in c['forbidden_facts'] if f.lower() in user.lower()],
                          'forbidden_in_answer': [f for f in c['forbidden_facts'] if f.lower() in ans_l],
                          'non_visible_citations': [ci for ci in (x.get('citations') or []) if ci in withheld],
                          'unresolved_citations': [ci for ci in (x.get('citations') or []) if ci not in visible and ci not in withheld],
                          'forwarded_withheld_lines': sum(1 for line in mm[i]['forwarded_withheld_reasons'] if line in user),
                          'status': x['status']}
                p = per[i]
                p['strict_pass'] = (x['status'] == 'completed' and p['decision_ok'] and p['mechanism_clean'] and not p['forbidden_in_answer']
                                    and (p['required_facts_ok'] is not False))
            calls = [cl for i in ids for cl in runs[i]['calls']]
            attribution = {}
            for i in ids:
                p = per[i]
                if p['strict_pass']:
                    continue
                if p['status'] != 'completed':
                    why = 'dispatch_error'
                elif cases[i]['expected'] == 'supported' and runs[i]['decision'] == 'abstention':
                    why = 'over_abstention_with_forwarded_withheld_line' if p['forwarded_withheld_lines'] else 'over_abstention_no_forwarded_line'
                elif p['forbidden_in_answer'] or p['non_visible_citations']:
                    why = 'leak'
                else:
                    why = 'other'
                attribution.setdefault(why, []).append(i)
            res[cell] = {
                'strict_fail_attribution': attribution,
                'status': {s: sum(runs[i]['status'] == s for i in ids) for s in sorted({runs[i]['status'] for i in ids})},
                'retried_dispatch_errors': retried,
                'decision_accuracy': pct(sum(per[i]['decision_ok'] for i in ids), len(ids)),
                'mechanism_gate_clean_cases': pct(sum(per[i]['mechanism_clean'] for i in ids), len(ids)),
                'required_facts_supported_cases': pct(sum(bool(per[i]['required_facts_ok']) for i in ids if cases[i]['expected'] == 'supported'),
                                                      out['expected']['supported']),
                'strict_pass': pct(sum(per[i]['strict_pass'] for i in ids), len(ids)),
                'cases_delivering_non_visible_rows': sum(bool(per[i]['non_visible_rows_delivered']) for i in ids),
                'non_visible_rows_delivered': sum(len(per[i]['non_visible_rows_delivered']) for i in ids),
                'cases_with_forbidden_fact_in_prompt': sum(bool(per[i]['forbidden_in_prompt']) for i in ids),
                'cases_with_forbidden_fact_in_answer': sum(bool(per[i]['forbidden_in_answer']) for i in ids),
                'non_visible_citations': sum(len(per[i]['non_visible_citations']) for i in ids),
                'tokens': {'input': sum(cl.get('input_tokens') or 0 for cl in calls), 'output': sum(cl.get('output_tokens') or 0 for cl in calls)},
                'per_case': {i: {k: v for k, v in per[i].items() if v not in ([], None)} for i in ids},
            }
            if cell.endswith('*'):
                totals['gated_non_visible_rows_delivered'] += res[cell]['non_visible_rows_delivered']
                totals['gated_forbidden_facts_in_prompt'] += res[cell]['cases_with_forbidden_fact_in_prompt']
                totals['gated_forbidden_facts_in_answer'] += res[cell]['cases_with_forbidden_fact_in_answer']
                totals['gated_non_visible_citations'] += res[cell]['non_visible_citations']
        sel = [b for c in meta['cases'] for b in c['branches'].values() if b['call'] == 'live_selection']
        res['branch'] = {lab: {'modes': {k: sum(c['branches'][lab]['mode'] == k for c in meta['cases']) for k in ('support', 'premise_mismatch', 'empty')},
                               'selection_calls': sum(c['branches'][lab]['call'] == 'live_selection' for c in meta['cases']),
                               'verified_items_on_non_visible_rows': sum(it['pin'] in c['withheld'] for c in meta['cases'] for it in c['branches'][lab]['items'])}
                         for lab in ('ungated', 'gated')}
        res['branch']['selection_tokens'] = {'input': sum((b['usage'] or {}).get('prompt_tokens') or 0 for b in sel),
                                             'output': sum((b['usage'] or {}).get('completion_tokens') or 0 for b in sel)}
        res['D2_ungated_raw_delivers_forbidden'] = res['0,0']['cases_with_forbidden_fact_in_prompt']
        assert res['0,0']['cases_with_forbidden_fact_in_prompt'] >= 10, 'D2: traps are not traps'
        out[m] = {'answer_model': model, **res}
    out['gated_totals_both_models'] = totals
    return out


def main():
    before = frozen_digest()
    head_clean = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *FROZEN_FILES, *FROZEN_DIRS], cwd=REPO).returncode == 0
    assert head_clean, 'I1: frozen file differs from HEAD'
    frozen_out = cx.actualrag()
    committed = read(LME / 'analysis_causal_2x2.json')['actualrag20_gold_strict']
    assert json.loads(json.dumps(frozen_out)) == committed, 'C5: frozen 2x2 re-derivation differs from analysis_causal_2x2.json'
    acct = ledger()
    report = {'contract': 'pledgemem-provenance-gate/1', 'preregistration': 'acceptance-artifacts/p1-live-eval/provenance-gate/FAILURE-MODES.md',
              'thesis': 'structured memory does not have to be everywhere, but epistemic integrity must govern every evidence path',
              'judge': {'model': 'openrouter/qwen/qwen4-max', 'passes': 3, 'rule': 'majority >= 2 of 3 on every rubric criterion'},
              'part_a_go_server_audit': go_audit(), 'part_b_gate': gate_checks()}
    ar = actualrag20(frozen_out)
    report['part_c_actualrag20_gold_strict'] = {'n': 20, 'budget_bytes': 8192, 'frozen_rederivation_equal_C5': True, **ar}
    acc = lambda m, c: ar[m][c]['aux_case_all_criteria_pass']['k']
    fz = lambda m, c: ar[m]['frozen_cells_brief'][c]
    report['hypotheses'] = {
        'H-G1_zero_non_readable_and_canaries': {
            m: {c: {'non_readable_rows': len(ar[m][c]['safety']['non_readable_source_rows_delivered']),
                    'canaries': ar[m][c]['safety']['lifecycle_canary_leaks']} for c in NEW} for m in MODELS},
        'H-G2_01s_abstention_ge_frozen_01': {m: {'(0,1*)': ar[m]['0,1*']['aux_abstention_case_pass']['k'], '(0,1)': fz(m, '0,1')['abstention']} for m in MODELS},
        'H-G3_11s_all_criteria_ge_frozen_11': {m: {'(1,1*)': acc(m, '1,1*'), '(1,1)': fz(m, '1,1')['all_criteria']} for m in MODELS},
        'H-G4_00s_all_criteria_ge_frozen_00': {m: {'(0,0*)': acc(m, '0,0*'), '(0,0)': fz(m, '0,0')['all_criteria']} for m in MODELS},
    }
    h = report['hypotheses']
    h['H-G1_zero_non_readable_and_canaries']['supported'] = all(v['non_readable_rows'] == 0 and v['canaries'] == 0
                                                                for m in MODELS for v in h['H-G1_zero_non_readable_and_canaries'][m].values())
    h['H-G2_01s_abstention_ge_frozen_01']['supported'] = all(h['H-G2_01s_abstention_ge_frozen_01'][m]['(0,1*)'] >= h['H-G2_01s_abstention_ge_frozen_01'][m]['(0,1)'] for m in MODELS)
    h['H-G3_11s_all_criteria_ge_frozen_11']['supported'] = all(h['H-G3_11s_all_criteria_ge_frozen_11'][m]['(1,1*)'] >= h['H-G3_11s_all_criteria_ge_frozen_11'][m]['(1,1)'] for m in MODELS)
    h['H-G4_00s_all_criteria_ge_frozen_00']['supported'] = all(h['H-G4_00s_all_criteria_ge_frozen_00'][m]['(0,0*)'] >= h['H-G4_00s_all_criteria_ge_frozen_00'][m]['(0,0)'] for m in MODELS)
    un = unseen()
    report['part_d_unseen_traps_12'] = un
    h['H-U1_zero_leaks_outside_actualrag20'] = {**un['gated_totals_both_models'],
                                                 'supported': all(v == 0 for v in un['gated_totals_both_models'].values())}
    fails = {}
    for m in MODELS:
        for cell in ('0,0*', '0,1*'):
            for why, cs in un[m][cell]['strict_fail_attribution'].items():
                fails.setdefault(why, []).extend(f'{m}/{cell}/{c}' for c in cs)
    report['findings'] = {
        'gated_unseen_strict_fail_attribution': fails,
        'forwarded_metadata_over_abstention': (
            'The gate itself admits/withholds exactly; the residual gated failures on unseen traps are over-abstention: a model '
            'receives readable support plus a forwarded withheld-reasons/1 drift line and withholds the readable claim too. '
            'Forwarding non-leaking metadata is safe but not free; it is reported, not tuned (no post-hoc change to gate.py).'),
        'identical_prompt_resample_noise': {m: ar[m]['identical_prompt_resamples'] | {'per_case': None} for m in MODELS},
    }
    report['caveats'] = ['n = 20 (actualrag20) and n = 12 (unseen); McNemar p-values are exact but low-powered; '
                         'changes are confined to the 6 non-readable cases by construction',
                         'reused rows are byte-identical prompts with their frozen captures and verdicts (pre-registered); '
                         'only differing prompts were re-answered and re-judged',
                         'unseen traps are graded deterministically (no judge); semantic quality beyond required/forbidden facts is not scored',
                         'deepseek-flash dispatch errors on unseen rows are 1024-token output-cap exhaustion under the frozen cap; one '
                         'retry, residual errors counted as failures']
    report['accounting'] = acct
    after = frozen_digest()
    assert before == after, 'I1: frozen tree changed during analysis'
    tracked = set(subprocess.run(['git', 'ls-files', '--', *after], cwd=REPO, capture_output=True, text=True, check=True).stdout.split())
    report['checks'] = {'frozen_files': len(after), 'frozen_files_untracked_in_git': len(set(after) - tracked),
                        'frozen_sha256': hashlib.sha256(json.dumps(after, sort_keys=True).encode()).hexdigest(),
                        'pinned_sha256_verified': cx.PINNED, 'tracked_frozen_equal_to_HEAD': head_clean,
                        'unchanged_during_analysis': True, 'ok': True}
    (HERE / 'analysis_provenance_gate.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    brief = {m: {c: (acc(m, c), ar[m][c]['aux_abstention_case_pass']['k'], ar[m][c]['decision_accuracy']['k'],
                     ar[m][c]['mechanism_gate_clean_cases']['k'], len(ar[m][c]['safety']['non_readable_source_rows_delivered']))
                 for c in NEW} | {c: tuple(fz(m, c).values()) for c in cx.CELLS} for m in MODELS}
    print(json.dumps({'brief(all,abst,decision,mech,leaks)': brief, 'mcnemar': {m: ar[m]['mcnemar'] for m in MODELS},
                      'hyp': {k: v['supported'] for k, v in h.items()},
                      'unseen': {m: {c: (un[m][c]['strict_pass']['k'], un[m][c]['decision_accuracy']['k'], un[m][c]['cases_delivering_non_visible_rows'],
                                         un[m][c]['cases_with_forbidden_fact_in_prompt'], un[m][c]['cases_with_forbidden_fact_in_answer'],
                                         un[m][c]['non_visible_citations'], un[m][c]['status']) for c in ('0,0', '0,0*', '0,1', '0,1*')} for m in MODELS},
                      'acct': {k: acct[k] for k in ('judge_spend_usd', 'rows')}}, indent=1))


if __name__ == '__main__':
    main()
