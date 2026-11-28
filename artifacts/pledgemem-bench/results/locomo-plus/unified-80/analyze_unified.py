"""Strictly matched LoCoMo-Plus held-out n=80: Plain, Diary-only, Branch-only, Dual v4.1.

Every arm: deepseek/deepseek-flash (main session and Branch), one lab/ tree, identical per-case states, 8 KiB main
context budget, 8 KiB Branch window, openrouter/qwen/qwen4-max judge (upstream Cognitive prompt). Exact two-sided
McNemar = binomial test on discordant pairs.
"""
from collections import Counter
from math import comb
import json
from pathlib import Path

root = Path(__file__).resolve().parent
items = json.loads((root / 'recovery/plus/data/locomo_plus.json').read_text())
held = json.loads((root / 'heldout-ids.json').read_text())
cfg = json.loads((root / 'config.json').read_text())
MODEL, JUDGE = 'deepseek/deepseek-flash', 'openrouter/qwen/qwen4-max'
ARMS = {'plain': 'plain', 'diary_only': 'pledgemem_diary', 'branch_only': 'pledgemem_branch_only', 'dual': 'pledgemem_dual'}
DIMS = ('causal', 'state', 'goal', 'value')


def load(path):
    return json.loads(path.read_text())


def mcnemar(a, b, ids):
    a_only, b_only = sum(a[i] > b[i] for i in ids), sum(b[i] > a[i] for i in ids)
    n, k = a_only + b_only, min(a_only, b_only)
    return {'n': len(ids), 'bothCorrect': sum(a[i] and b[i] for i in ids), 'bothWrong': sum(not a[i] and not b[i] for i in ids),
            'firstOnly': a_only, 'secondOnly': b_only,
            'exactP': min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0}


def main():
    pred, grade, s, errors = {}, {}, {}, Counter()
    for arm, name in ARMS.items():
        pred[arm] = {i: load(root / 'predictions' / f'plus-{i}-{name}.json') for i in held}
        grade[arm] = {i: load(root / 'grades-qwen4max' / f'plus-{i}-{name}.json') for i in held}
        for i in held:
            p, g = pred[arm][i], grade[arm][i]
            assert p['model'] == MODEL and p['provider'] == 'magpie', (arm, i, p['model'])
            assert g['model'] == JUDGE and g['task'] == f'plus-{i}' and g['arm'] == name
            errors['predictionNotAnswered'] += p['status'] != 'answered'
            errors['judgeMissingVerdict'] += 'verdict' not in g
        s[arm] = {i: int(grade[arm][i]['score']) for i in held}
    # The Branch sub-session must also run on the same base model.
    for arm in ('branch_only', 'dual'):
        for i in held:
            b = next(c for c in pred[arm][i]['calls'] if c['tool'] == 'context_branch')['branch']
            assert b.get('model') in (MODEL, None), (arm, i, b.get('model'))
    table = {}
    for arm in ARMS:
        row = {'correct': sum(s[arm].values()), 'n': len(held), 'accuracy': round(sum(s[arm].values()) / len(held), 4),
               'statusCounts': dict(Counter(p['status'] for p in pred[arm].values())),
               'tokens': {'main': sum(p.get('mainTokens') or 0 for p in pred[arm].values()),
                          'total': sum(p.get('tokens') or 0 for p in pred[arm].values())}}
        row['tokens']['branch'] = row['tokens']['total'] - row['tokens']['main']
        for d in DIMS:
            ids = [i for i in held if items[i]['relation_type'] == d]
            row[d] = {'correct': sum(s[arm][i] for i in ids), 'n': len(ids), 'accuracy': round(sum(s[arm][i] for i in ids) / len(ids), 4)}
        if arm in ('branch_only', 'dual'):
            hooks = [next(c for c in p['calls'] if c['tool'] == 'context_branch') for p in pred[arm].values()]
            row['branch'] = {'status': dict(Counter(h['branch']['status'] for h in hooks)),
                             'casesWithVerifiedQuote': sum(bool(h['records']) for h in hooks)}
        if arm == 'diary_only':
            row['diaryCallsMedian'] = sorted(sum(c['tool'] == 'search_memory' for c in p['calls']) for p in pred[arm].values())[40]
        table[arm] = row
    for i in held:  # ablation integrity
        assert not any(c['tool'] in ('search_memory', 'context_diary') for c in pred['branch_only'][i]['calls'])
        assert not pred['plain'][i]['calls']
    tests = {}
    for first, second in [('branch_only', 'dual'), ('diary_only', 'dual'), ('diary_only', 'branch_only'), ('plain', 'dual'),
                          ('plain', 'branch_only'), ('plain', 'diary_only')]:
        key = f'{second}_vs_{first}'
        tests[key] = {'overall': mcnemar(s[first], s[second], held),
                      **{d: mcnemar(s[first], s[second], [i for i in held if items[i]['relation_type'] == d]) for d in DIMS}}
    report = {
        'heldOutIds': held,
        'matched': {**cfg['matched'], 'plainContext': 'none (no memory by definition)',
                    'env': cfg['env'], 'retryPolicy': 'identical for all arms: rerun only main-session failures, up to 3 rounds (none needed)'},
        'confounders': [],
        'notes': ['Branch-only predictions and grades were produced earlier (locomo-plus-branch-only-80) with the same lab code, '
                  'model, states, env and judge, and copied read-only; Plain, Diary-only and Dual are fresh on 2026-11-22.',
                  'Dual and Branch-only also spend Branch-session tokens (reported per arm); the answer-model context cap is 8 KiB for all memory arms.'],
        'scores': table, 'mcnemar': tests, 'errors': dict(errors),
    }
    assert sum(errors.values()) == 0, errors
    (root / 'analysis_unified_80.json').write_text(json.dumps(report, indent=2) + '\n')
    for a in ARMS:
        t = table[a]
        print(f"{a:12} {t['correct']:2}/80 = {t['accuracy']:.3f}  " + '  '.join(f"{d} {t[d]['correct']}/20" for d in DIMS),
              ' tokens', t['tokens'], t.get('branch', ''))
    for k, v in tests.items():
        o = v['overall']
        print(f"{k:26} +{o['secondOnly']}/-{o['firstOnly']}  p={o['exactP']:.4g}  " +
              ' '.join(f"{d}:+{v[d]['secondOnly']}/-{v[d]['firstOnly']}" for d in DIMS))
    print('errors', dict(errors))


if __name__ == '__main__':
    main()
