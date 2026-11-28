"""Held-out n=80: Plain vs Diary-only vs Branch-only vs Dual v4.1, all re-graded by one judge (openrouter/qwen/qwen4-max).

Predictions (read-only copies in frozen-predictions/): Plain = locomo-full-02, Diary-only = locomo-plus-401-v4-pilot,
Dual v4.1 = locomo-plus-401-v41 (all opencode-go/deepseek-v4.1-flash). Branch-only = predictions/ (deepseek/deepseek-flash).
Exact two-sided McNemar = binomial test on discordant pairs. Judge cross-check vs frozen codex/gpt-6-luna verdicts.
"""
from collections import Counter
from math import comb
import json
from pathlib import Path

root = Path(__file__).resolve().parent
runs = root.parent
items = json.loads((root / 'recovery/plus/data/locomo_plus.json').read_text())
held = json.loads((root / 'heldout-ids.json').read_text())
cfg = json.loads((root / 'config.json').read_text())
JUDGE = 'openrouter/qwen/qwen4-max'
NAMES = {'plain': 'plain', 'diary_only': 'pledgemem_diary', 'branch_only': 'pledgemem_branch_only', 'dual': 'pledgemem_dual'}
LUNA = {'diary_only': runs / 'locomo-plus-401-v4-pilot/grades', 'dual': runs / 'locomo-plus-401-v41/grades'}
DIMS = ('causal', 'state', 'goal', 'value')


def load(path):
    return json.loads(path.read_text())


def exact(a_only, b_only):
    n, k = a_only + b_only, min(a_only, b_only)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def mcnemar(a, b, ids):
    a_only = sum(a[i] > b[i] for i in ids)
    b_only = sum(b[i] > a[i] for i in ids)
    return {'n': len(ids), 'bothCorrect': sum(a[i] and b[i] for i in ids), 'bothWrong': sum(not a[i] and not b[i] for i in ids),
            'firstOnly': a_only, 'secondOnly': b_only, 'exactP': exact(a_only, b_only)}


def kappa(x, y):
    n = len(x)
    po = sum(p == q for p, q in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return {'n': n, 'agreement': round(po, 4), 'cohenKappa': round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0,
            'qwenCorrectLunaWrong': sum(p and not q for p, q in zip(x, y)),
            'qwenWrongLunaCorrect': sum(q and not p for p, q in zip(x, y))}


def main():
    grades, s = {}, {}
    for arm, name in NAMES.items():
        grades[arm] = {}
        for i in held:
            g = load(root / 'grades-qwen4max' / f'plus-{i}-{name}.json')
            assert g['model'] == JUDGE and g['task'] == f'plus-{i}' and g['arm'] == name
            assert g['status'] != 'answered' or 'verdict' in g, f'ungraded {arm} {i}'
            grades[arm][i] = g
        s[arm] = {i: int(grades[arm][i]['score']) for i in held}
    table = {}
    for arm in NAMES:
        pred_dir = root / ('predictions' if arm == 'branch_only' else 'frozen-predictions')
        model = Counter(load(pred_dir / f'plus-{i}-{NAMES[arm]}.json')['model'] for i in held)
        row = {'correct': sum(s[arm].values()), 'n': len(held), 'accuracy': round(sum(s[arm].values()) / len(held), 4),
               'answerModel': dict(model), 'statusCounts': dict(Counter(grades[arm][i]['status'] for i in held))}
        for d in DIMS:
            ids = [i for i in held if items[i]['relation_type'] == d]
            row[d] = {'correct': sum(s[arm][i] for i in ids), 'n': len(ids), 'accuracy': round(sum(s[arm][i] for i in ids) / len(ids), 4)}
        table[arm] = row
    tests = {}
    for first, second in [('branch_only', 'dual'), ('diary_only', 'branch_only'), ('plain', 'branch_only'),
                          ('diary_only', 'dual'), ('plain', 'dual'), ('plain', 'diary_only')]:
        key = f'{second}_vs_{first}'
        tests[key] = {'overall': mcnemar(s[first], s[second], held)}
        for d in DIMS:
            ids = [i for i in held if items[i]['relation_type'] == d]
            tests[key][d] = mcnemar(s[first], s[second], ids)
    # Judge cross-check on identical frozen predictions.
    cross, luna_table, pooled_q, pooled_l = {}, {}, [], []
    for arm, folder in LUNA.items():
        luna = {i: load(folder / f'plus-{i}-{NAMES[arm]}.json') for i in held}
        assert all(g['model'] == 'codex/gpt-6-luna' for g in luna.values())
        q, l = [s[arm][i] for i in held], [int(luna[i]['score']) for i in held]
        cross[arm] = kappa(q, l)
        pooled_q += q
        pooled_l += l
        luna_table[arm] = {'correct': sum(l), 'accuracy': round(sum(l) / len(l), 4),
                           **{d: sum(int(luna[i]['score']) for i in held if items[i]['relation_type'] == d) for d in DIMS}}
    cross['pooled'] = kappa(pooled_q, pooled_l)
    luna_s = {arm: {i: int(load(LUNA[arm] / f'plus-{i}-{NAMES[arm]}.json')['score']) for i in held} for arm in LUNA}
    luna_table['dual_vs_diary_only_mcnemar'] = mcnemar(luna_s['diary_only'], luna_s['dual'], held)
    branch, tokens, quoted = Counter(), Counter(), 0
    for i in held:
        r = load(root / 'predictions' / f'plus-{i}-pledgemem_branch_only.json')
        hook = next(c for c in r['calls'] if c['tool'] == 'context_branch')
        assert 'diary' not in hook and not any(c['tool'] in ('search_memory', 'context_diary') for c in r['calls'])
        branch[hook['branch']['status']] += 1
        quoted += bool(hook['records'])
        tokens['mainTokens'] += r.get('mainTokens') or 0
        tokens['totalTokens'] += r.get('tokens') or 0
    tokens['branchTokens'] = tokens['totalTokens'] - tokens['mainTokens']
    report = {
        'heldOutIds': held,
        'disclosure': {
            'judge': f'All four arms graded by {JUDGE} (upstream LoCoMo-Plus Cognitive prompt, temperature 0, max_tokens 1000) on '
                     'identical prediction files. The frozen runs used codex/gpt-6-luna, quota-blocked until 2026-11-24.',
            'answerModel': 'Branch-only predictions: deepseek/deepseek-flash (main + Branch). Plain, Diary-only and Dual predictions are '
                           'frozen opencode-go/deepseek-v4.1-flash outputs (that route hit a weekly HTTP 429 on 2026-11-22). Branch-only '
                           'comparisons therefore confound the ablation with a base-model change; Plain/Diary-only/Dual comparisons '
                           'among themselves are fully matched.',
            'config': cfg.get('substitution'),
        },
        'scores_qwen4max': table, 'mcnemar_qwen4max': tests,
        'judgeCrossCheck_qwen4max_vs_gpt6luna': cross, 'frozen_gpt6luna_reference': luna_table,
        'branchOnly': {'branchStatus': dict(branch), 'casesWithVerifiedQuote': quoted, 'tokens': dict(tokens),
                       'ablation': 'Dual v4.1 contextual hook with the Diary closure read removed and search_memory disabled; only '
                                   'Branch verbatim-quote selections (branch_selection.py) are injected. Same 8 KiB window, 100 s Branch '
                                   'deadline and 2 KiB reserve as Dual with an empty Diary; verifier off as in v4.1.'},
    }
    (root / 'analysis_branch_only_80.json').write_text(json.dumps(report, indent=2) + '\n')
    for a in NAMES:
        print(f"{a:12} {table[a]['correct']:2}/80 = {table[a]['accuracy']:.3f}  " +
              '  '.join(f"{d} {table[a][d]['correct']}/{table[a][d]['n']}" for d in DIMS))
    for k, v in tests.items():
        o = v['overall']
        print(f"{k:26} +{o['secondOnly']}/-{o['firstOnly']}  p={o['exactP']:.4g}  " +
              ' '.join(f"{d}:+{v[d]['secondOnly']}/-{v[d]['firstOnly']}" for d in DIMS))
    print('kappa', cross)
    print('luna ref', luna_table)
    print(dict(branch), 'quoted', quoted, dict(tokens))


if __name__ == '__main__':
    main()
