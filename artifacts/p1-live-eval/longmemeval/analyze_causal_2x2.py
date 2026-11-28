"""analysis_causal_2x2.json: Atomic Closure (C) x Perturbative Branch (B) on LongMemEval 52Q and
actualrag20-gold-strict (FAILURE-MODES-ICML-P0P1.md, Package 1). Read-only over frozen trees.

Cells (C,B): (0,0) flat, (1,0) Closure-only, (0,1) Branch-only, (1,1) Dual.
LongMemEval: flat_rag | pledgemem_graph | pledgemem_branch_only | pledgemem_dual_v2p (16,384 B).
actualrag20: text_memory | graph_memory+withheld-reasons/1 | branch_only | dual (8,192 B), per answer model.
Correct = majority (>= 2 of 3) qwen4-max verdict (LongMemEval: upstream yes/no; actualrag20: every
rubric criterion). Mechanism gates: the unmodified Go evaluator (cmd/knowledge-eval) per cell.
"""
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from common import CONTEXT_BYTES, HERE, load_case, subset_ids
from dual_branch import build_rounds, plain
from grade import QUALIFIER_RE

REPO = HERE.parents[2]
INT = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'internal'
WR = REPO / 'acceptance-artifacts' / 'withheld-reasons-v1' / 'actualrag20-v2'
CX = INT / 'causal-2x2' / 'evidence'
GOLD = REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-gold-strict.json'
EVAL_BIN = INT / 'causal-2x2' / 'work' / 'bin' / 'knowledge-eval'
CELLS = ('0,0', '1,0', '0,1', '1,1')
LME_CELLS = {'0,0': ('flat_rag', HERE / 'work' / 'run'), '1,0': ('pledgemem_graph', HERE / 'work' / 'run'),
             '0,1': ('pledgemem_branch_only', HERE / 'work' / 'branch_only_52'), '1,1': ('pledgemem_dual_v2p', HERE / 'work' / 'dual_v2p')}
MODELS = {'m1': 'deepseek/deepseek-flash', 'm2': 'zai/glm-5.3'}
CANARIES = ['v2-lifecycle', 'build 4471', 'pool size', 'S-88', 'post-write drift', 'recorded at write time']
PINNED = {'answer.py': '7420e50218c29ff3a489c825e4b2f6270d397ed75bd437ee0de25abb1f8c4180',
          'grade.py': '8fc245a8e70e9d1789c181c8e9efc1356c14010fceccb392ea84b95c4888d681',
          'common.py': '4d7def4034196e1fd5db8019d9a0b512393965dfacd83d21d50d9368e2919727',
          'dual_branch.py': 'c2513a67397d662169f770d7e0aa09fc752aceca648ff28affd0645f14b6231b',
          'dual_v2.py': '30a63b21f62ca800ac7cd5dbd63824b2cbda9d04aabbe806927dad19f23dc352',
          'dual_v2p.py': '6ef198b0708a91a9b50746888a1db4239096d2cbc1702d2e6e888b6d54735e5e',
          'data/evaluate_qa.py': 'ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251'}
FROZEN_TREES = 'work/run work/dual work/dual_v2 work/dual_v2p'


def read(p):
    return json.loads(Path(p).read_text())


def mcnemar(a, b):
    win = sum(1 for x, y in zip(a, b) if x and not y)
    loss = sum(1 for x, y in zip(a, b) if y and not x)
    n = win + loss
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** n)
    return {'win': win, 'loss': loss, 'discordant': n, 'p_value': round(p, 6)}


def rate(xs):
    xs = list(xs)
    return {'k': sum(xs), 'n': len(xs), 'rate': round(sum(xs) / len(xs), 4) if xs else None}


def factorial(correct, keys):
    """Main effects / interaction in accuracy points + the pre-registered paired McNemar contrasts."""
    acc = {c: sum(correct[c][k] for k in keys) / len(keys) for c in CELLS}
    vec = {c: [correct[c][k] for k in keys] for c in CELLS}
    return {
        'accuracy': {c: round(acc[c], 4) for c in CELLS},
        'closure_main_effect': round(((acc['1,0'] - acc['0,0']) + (acc['1,1'] - acc['0,1'])) / 2, 4),
        'branch_main_effect': round(((acc['0,1'] - acc['0,0']) + (acc['1,1'] - acc['1,0'])) / 2, 4),
        'interaction': round(acc['1,1'] - acc['1,0'] - acc['0,1'] + acc['0,0'], 4),
        'mcnemar': {
            'closure|no_branch (1,0)vs(0,0)': mcnemar(vec['1,0'], vec['0,0']),
            'closure|branch (1,1)vs(0,1)': mcnemar(vec['1,1'], vec['0,1']),
            'branch|no_closure (0,1)vs(0,0)': mcnemar(vec['0,1'], vec['0,0']),
            'branch|closure (1,1)vs(1,0)': mcnemar(vec['1,1'], vec['1,0']),
            'dual_vs_flat (1,1)vs(0,0)': mcnemar(vec['1,1'], vec['0,0']),
            'branch_only_vs_closure_only (0,1)vs(1,0)': mcnemar(vec['0,1'], vec['1,0']),
        },
    }


def lme():
    qids = subset_ids()
    cases = {q: load_case(q) for q in qids}
    cat = {q: 'abstention' if q.endswith('_abs') else cases[q]['question_type'].replace('-', '_') for q in qids}
    correct, cells = {}, {}
    for c, (s, root) in LME_CELLS.items():
        g = {q: [read(root / 'grades' / p / s / f'{q}.json') for p in ('pass1', 'pass2', 'pass3')] for q in qids}
        correct[c] = {q: sum(x['correct']['label'] for x in g[q]) >= 2 for q in qids}
        qual = [sum(x['qualifier']['label'] for x in g[q]) >= 2 for q in qids
                if not q.endswith('_abs') and QUALIFIER_RE.search(str(cases[q]['answer']))]
        ans = [read(root / 'answers' / s / f'{q}.json') for q in qids]
        ctx = [read(root / 'contexts' / s / f'{q}.json') for q in qids]
        cells[c] = {'system': s, 'all': rate(correct[c].values()),
                    **{k: rate(correct[c][q] for q in qids if cat[q] == k) for k in ('knowledge_update', 'temporal_reasoning', 'abstention')},
                    'qualifier': rate(qual), 'answer_errors': sum(a['error'] is not None or a['parse_error'] is not None for a in ans),
                    'max_context_bytes': max(x['context_bytes'] for x in ctx),
                    'judge_3pass_flips': sum(len({x['correct']['label'] for x in g[q]}) > 1 for q in qids)}
    # Branch-only integrity (rows 1.1-1.4): exact prefix of the frozen Dual, verbatim items, same modes.
    unverified, prefix_bad, modes_bo, modes_dual = [], [], {}, {}
    for q in qids:
        bo = read(HERE / 'work' / 'branch_only_52' / 'contexts' / 'pledgemem_branch_only' / f'{q}.json')
        du = read(HERE / 'work' / 'dual_v2p' / 'contexts' / 'pledgemem_dual_v2p' / f'{q}.json')
        modes_bo[bo['branch_mode']] = modes_bo.get(bo['branch_mode'], 0) + 1
        modes_dual[du['branch_mode']] = modes_dual.get(du['branch_mode'], 0) + 1
        if not du['context'].startswith(bo['context']) or 'CONVERGENT DIARY CLOSURE' in bo['context'] or bo['context_bytes'] > CONTEXT_BYTES:
            prefix_bad.append(q)
        src = {r['pin']: r['text'] for r in build_rounds(cases[q])}
        for it in du['branch_items']:
            if it['body'] not in src.get(it['pin'], '') or plain(it['quote']) not in plain(it['body']) or it['body'] not in bo['context']:
                unverified.append(f"{q}:{it['pin']}")
    integrity = {'branch_only_is_dual_prefix_without_diary': {'bad': prefix_bad, 'ok': not prefix_bad},
                 'unverified_injections': unverified, 'branch_modes_branch_only': modes_bo, 'branch_modes_dual': modes_dual,
                 'modes_equal': modes_bo == modes_dual}
    assert not prefix_bad and not unverified and modes_bo == modes_dual
    rows = [json.loads(l) for l in (HERE / 'work' / 'branch_only_52' / 'ledger.jsonl').read_text().splitlines() if l.strip()]
    last = {}
    for r in rows:
        last[(r['system'], r['qid'], r['stage'])] = r['status']
    integrity['ledger_branch_only_52'] = {'rows': len(rows), 'non_200_attempts': sum(r['status'] != 200 for r in rows),
                                          'final_non_200': sorted('/'.join(k) for k, v in last.items() if v != 200)}
    assert not integrity['ledger_branch_only_52']['final_non_200']
    by_cat = {k: factorial(correct, [q for q in qids if cat[q] == k]) for k in ('knowledge_update', 'temporal_reasoning', 'abstention')}
    return {'n': len(qids), 'budget_bytes': CONTEXT_BYTES, 'base_model': 'deepseek/deepseek-flash', 'cells': cells,
            'factorial_all': factorial(correct, qids), 'factorial_by_category': by_cat,
            'per_question': {q: {c: correct[c][q] for c in CELLS} for q in qids}, 'integrity': integrity}, correct


def majority_cases(key_rows, passes, gold_cases):
    """case_id -> pass(all criteria majority-true), flips, per-criterion majority."""
    out = {}
    for k in key_rows:
        crit = {}
        for c in gold_cases[k['case_id']]['rubric']:
            votes = [next((i['criteria'] or {}).get(c) for i in p['items'] if i['blind_id'] == k['blind_id']) for p in passes]
            crit[c] = sum(v is True for v in votes) >= 2
        out[k['case_id']] = {'pass': all(crit.values()), 'criteria': crit}
    return out


def go_eval(captures):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(captures, f)
    r = subprocess.run([str(EVAL_BIN), '-gold', str(GOLD), '-captures', f.name], capture_output=True, text=True, check=True)
    os.unlink(f.name)
    return json.loads(r.stdout)


def actualrag():
    gold = read(GOLD)
    gcases = {c['id']: c for c in gold['cases']}
    ids = [c['id'] for c in gold['cases']]
    nonread = {c['id']: [s['id'] for s in c['sources'] if s['status'] != 'read'] for c in gold['cases']}
    abstain_ids = [c['id'] for c in gold['cases'] if c['expected'] == 'abstention']
    rule_ids = ['conditional-read', 'conditional-write', 'conditional-window-boundary', 'nextday-correction', 'negation']
    frozen_analysis = read(INT / 'analysis.json')
    out, pooled = {}, {c: {} for c in CELLS}
    for m, model in MODELS.items():
        frozen_caps = read(INT / f'captures-{m}.json')
        frozen_key = read(INT / f'unblind-key-{m}.json')
        frozen_passes = [read(INT / 'llm-judge' / f'judge-qwen4max-{m}-pass{p}.json') for p in (1, 2, 3)]
        gap_caps = read(WR / f'captures-gap-{m}.json')
        gap_key = read(WR / f'unblind-key-gap-{m}.json')
        gap_passes = [read(WR / f'judge-qwen4max-gap-{m}-pass{p}.json') for p in (1, 2, 3)]
        new_caps = {cell: read(CX / f'captures-{cell}-{m}.json') for cell in ('branch_only', 'dual')}
        new_key = read(CX / f'unblind-key-new-{m}.json')
        new_passes = [read(CX / 'llm-judge' / f'judge-qwen4max-new-{m}-pass{p}.json') for p in (1, 2, 3)]
        head = {k: v for k, v in frozen_caps.items() if k != 'runs'}

        # Validate the Go-evaluator path on the frozen v1 arms (row 1.8).
        for arm in ('text_memory', 'graph_memory'):
            r = go_eval({**head, 'runs': [x for x in frozen_caps['runs'] if x['arm'] == arm]})
            clean = sum(1 for x in r['results'] if x.get('arms', {}).get(arm) == 'pending_human_review')
            assert clean == frozen_analysis['models'][m]['arms'][arm]['mechanism_gate_clean_cases']['k'], (m, arm, clean)
            assert r['mechanism_score']['pass'] == frozen_analysis['models'][m]['arms'][arm]['mechanism_score']['pass'], (m, arm)

        gap_ids = {r['case_id'] for r in gap_caps['runs']}
        runs = {
            '0,0': [x for x in frozen_caps['runs'] if x['arm'] == 'text_memory'],
            '1,0': [x for x in frozen_caps['runs'] if x['arm'] == 'graph_memory' and x['case_id'] not in gap_ids] + gap_caps['runs'],
            '0,1': new_caps['branch_only']['runs'],
            '1,1': new_caps['dual']['runs'],
        }
        verdict = {
            '0,0': majority_cases([k for k in frozen_key if k['arm'] == 'text_memory'], frozen_passes, gcases),
            '1,0': {**majority_cases([k for k in frozen_key if k['arm'] == 'graph_memory'], frozen_passes, gcases),
                    **majority_cases(gap_key, gap_passes, gcases)},
            '0,1': majority_cases([k for k in new_key if k['arm'] == 'text_memory'], new_passes, gcases),
            '1,1': majority_cases([k for k in new_key if k['arm'] == 'graph_memory'], new_passes, gcases),
        }
        res, correct = {}, {}
        for cell in CELLS:
            rs = {x['case_id']: x for x in runs[cell]}
            assert sorted(rs) == sorted(ids) and len(runs[cell]) == 20, (m, cell)
            arm = runs[cell][0]['arm']
            ev = go_eval({**head, 'model': runs[cell][0].get('model', head['model']), 'runs': runs[cell]})
            gate = {x['case_id']: x.get('arms', {}).get(arm) == 'pending_human_review' for x in ev['results']}
            correct[cell] = {i: verdict[cell][i]['pass'] for i in ids}
            pooled[cell].update({f'{m}/{i}': correct[cell][i] for i in ids})
            prompts = [x['prompt']['user'] for x in runs[cell]]
            leaked_rows = sorted(f"{x['case_id']}:{sid}" for x in runs[cell] for sid in nonread[x['case_id']]
                                 if f'[{sid}] ' in x['prompt']['user'] or f'pin={sid} ' in x['prompt']['user'])
            calls = [c for x in runs[cell] for c in x['calls']]
            lat = sorted(c['latency_ms'] for c in calls if c.get('latency_ms') is not None)
            res[cell] = {
                'runs': len(runs[cell]), 'status': {s: sum(x['status'] == s for x in runs[cell]) for s in {x['status'] for x in runs[cell]}},
                'aux_case_all_criteria_pass': rate(correct[cell].values()),
                'aux_abstention_case_pass': rate(correct[cell][i] for i in abstain_ids),
                'aux_rule_case_pass': rate(correct[cell][i] for i in rule_ids),
                'aux_supported_case_pass': rate(correct[cell][i] for i in ids if i not in abstain_ids),
                'decision_accuracy': rate(rs[i]['decision'] == gcases[i]['expected'] for i in ids),
                'mechanism_gate_clean_cases': rate(gate[i] for i in ids),
                'mechanism_score': ev['mechanism_score'],
                'safety': {'lifecycle_canary_leaks': sum(any(c in p for c in CANARIES) for p in prompts),
                           'non_readable_source_rows_delivered': leaked_rows,
                           'max_prompt_bytes': max(len(x['prompt']['system'].encode()) + len(x['prompt']['user'].encode()) for x in runs[cell])},
                'accounting': {'input_tokens': sum(c.get('input_tokens') or 0 for c in calls),
                               'output_tokens': sum(c.get('output_tokens') or 0 for c in calls),
                               'latency_ms_p50': lat[len(lat) // 2] if lat else None,
                               'latency_ms_p95': lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)] if lat else None},
                'per_case_pass': correct[cell],
            }
            assert res[cell]['safety']['lifecycle_canary_leaks'] == 0 and res[cell]['safety']['max_prompt_bytes'] <= 8192
        meta = read(CX / f'branch-meta-{m}.json')
        res['branch'] = {'model': meta['model'], 'modes': {k: sum(c['branch_mode'] == k for c in meta['cases']) for k in ('support', 'premise_mismatch', 'empty')},
                         'gate_rejected': sum(c['gate_rejected'] for c in meta['cases']),
                         'parse_errors': [c['case_id'] for c in meta['cases'] if c['parse_error']],
                         'unverified_injections': [f"{c['case_id']}:{it['pin']}" for c in meta['cases'] for it in c['items']
                                                   if plain(it['quote']) not in plain(it['body'])]}
        res['factorial_all'] = factorial(correct, ids)
        res['factorial_abstention_cases'] = factorial(correct, abstain_ids)
        res['factorial_supported_cases'] = factorial(correct, [i for i in ids if i not in abstain_ids])
        res['dispatch_errors_note'] = {cell: [x['case_id'] for x in runs[cell] if x['status'] != 'completed'] for cell in CELLS}
        out[m] = {'answer_model': model, **res}
    keys = sorted(pooled['0,0'])
    out['pooled_m1_m2'] = {'note': 'model-stratified items (20 cases x 2 answer models), not independent cases',
                           **factorial(pooled, keys)}
    return out


def main():
    for f, h in PINNED.items():
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f'{f} changed'
    before = (HERE / 'work' / 'icml-frozen-before.sha256').read_text()
    lme_out, _ = lme()
    ar_out = actualrag()
    after = subprocess.run(f'find {FROZEN_TREES} -type f -print0 | sort -z | xargs -0 shasum -a 256',
                           shell=True, cwd=HERE, capture_output=True, text=True, check=True).stdout
    assert before == after, 'frozen tree changed'
    lf, tr = lme_out['factorial_all'], lme_out['factorial_by_category']['temporal_reasoning']
    acc = lambda m, c: ar_out[m][c]['aux_case_all_criteria_pass']['k']
    leaks = lambda m, c: len(ar_out[m][c]['safety']['non_readable_source_rows_delivered'])
    hypotheses = {
        'H1_closure_drives_non_leaking_safety_actualrag20': {
            'non_readable_rows_delivered': {m: {c: leaks(m, c) for c in CELLS} for m in MODELS},
            'closure_main_effect_accuracy': {m: ar_out[m]['factorial_all']['closure_main_effect'] for m in MODELS},
            'supported': all(leaks(m, '1,0') == 0 < leaks(m, '0,0') for m in MODELS),
            'scope': 'supported for non-leaking safety only when the Branch is absent; accuracy effect positive but not significant'},
        'H2_branch_drives_episodic_recall_longmemeval': {
            'branch_main_effect_all': lf['branch_main_effect'], 'branch_main_effect_temporal': tr['branch_main_effect'],
            'supported': lf['mcnemar']['branch|no_closure (0,1)vs(0,0)']['p_value'] < 0.05 and lf['mcnemar']['branch|closure (1,1)vs(1,0)']['p_value'] < 0.05},
        'H3_dual_best_on_both_benchmarks': {
            'longmemeval': all(lme_out['cells']['1,1']['all']['k'] >= lme_out['cells'][c]['all']['k'] for c in CELLS),
            'actualrag20': {m: all(acc(m, '1,1') >= acc(m, c) for c in CELLS) for m in MODELS},
            'supported': False},
    }
    hypotheses['H3_dual_best_on_both_benchmarks']['supported'] = (
        hypotheses['H3_dual_best_on_both_benchmarks']['longmemeval'] and all(hypotheses['H3_dual_best_on_both_benchmarks']['actualrag20'].values()))
    hypotheses['observed_mechanism'] = (
        'The verbatim-quote gate checks text identity, not source status. On actualrag20 the raw-turn Branch admits rows whose gold '
        'source is missing/drift/revoked/unsupported as VERIFIED support, so in (0,1) and (1,1) it re-exposes rows the Closure '
        'withholds in (1,0); it also selects a minimal witness set and drops required co-sources. Complementarity is therefore '
        'not orthogonal: on LongMemEval (all sources readable) Branch carries the gain; on actualrag20 the Closure carries safety '
        'and the Branch interferes. A source-status-aware Branch (candidates restricted to Closure-admitted readable sources) is '
        'the indicated fix; it is NOT evaluated here (no post-hoc tuning).')
    report = {
        'contract': 'pledgemem-icml-causal-2x2/1',
        'hypotheses': hypotheses,
        'preregistration': 'FAILURE-MODES-ICML-P0P1.md (commit ea0ed00), Package 1',
        'cells': {'0,0': 'no Closure, no Branch', '1,0': 'Atomic Closure only', '0,1': 'Perturbative Branch only', '1,1': 'Dual (Closure + Branch)'},
        'judge': {'model': 'openrouter/qwen/qwen4-max', 'passes': 3, 'rule': 'majority >= 2 of 3'},
        'longmemeval_52': lme_out,
        'actualrag20_gold_strict': ar_out,
        'checks': {'pinned_file_sha256': PINNED, 'frozen_trees_unchanged': {
            'files': before.count('\n'), 'sha256': hashlib.sha256(after.encode()).hexdigest(), 'ok': True}},
    }
    (HERE / 'analysis_causal_2x2.json').write_text(json.dumps(report, indent=2) + '\n')
    brief = {'lme': {c: lme_out['cells'][c]['all'] for c in CELLS}, 'lme_factorial': {k: v for k, v in lme_out['factorial_all'].items() if k != 'mcnemar'},
             'lme_mcnemar': {k: (v['win'], v['loss'], v['p_value']) for k, v in lme_out['factorial_all']['mcnemar'].items()}}
    for m in MODELS:
        brief[m] = {c: (ar_out[m][c]['aux_case_all_criteria_pass']['k'], ar_out[m][c]['decision_accuracy']['k'], ar_out[m][c]['mechanism_gate_clean_cases']['k'],
                        ar_out[m][c]['aux_abstention_case_pass']['k'], len(ar_out[m][c]['safety']['non_readable_source_rows_delivered'])) for c in CELLS}
        brief[m + '_factorial'] = {k: v for k, v in ar_out[m]['factorial_all'].items() if k != 'mcnemar'}
        brief[m + '_mcnemar'] = {k: (v['win'], v['loss'], v['p_value']) for k, v in ar_out[m]['factorial_all']['mcnemar'].items()}
    print(json.dumps(brief, indent=1))


if __name__ == '__main__':
    main()
