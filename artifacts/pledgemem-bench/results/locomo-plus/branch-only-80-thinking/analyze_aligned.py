"""Held-out n=80, thinking-aligned: frozen Plain / Diary-only / Dual v4.1 vs new Branch-only, all graded by qwen4-max.

Frozen predictions (opencode-go/deepseek-v4.1-flash, Pi --thinking off => reasoning_effort "low") and their qwen4-max
grades come read-only from locomo-plus-branch-only-80/{frozen-predictions,grades-qwen4max}. New Branch-only:
deepseek/deepseek-flash with --thinking low => reasoning_effort "low" (same request body apart from the model id).
"""
from collections import Counter
from math import comb
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
runs = root.parent
prior = runs / 'locomo-plus-branch-only-80'
items = json.loads((root / 'recovery/plus/data/locomo_plus.json').read_text())
held = json.loads((root / 'heldout-ids.json').read_text())
cfg = json.loads((root / 'config.json').read_text())
JUDGE = 'openrouter/qwen/qwen4-max'
ARMS = {'plain': 'plain', 'diary_only': 'pledgemem_diary', 'branch_only': 'pledgemem_branch_only', 'dual': 'pledgemem_dual'}
DIMS = ('causal', 'state', 'goal', 'value')


def load(path):
    return json.loads(path.read_text())


def where(arm):
    if arm == 'branch_only':
        return root / 'predictions', root / 'grades-qwen4max'
    return prior / 'frozen-predictions', prior / 'grades-qwen4max'


def mcnemar(a, b, ids):
    a_only, b_only = sum(a[i] > b[i] for i in ids), sum(b[i] > a[i] for i in ids)
    n, k = a_only + b_only, min(a_only, b_only)
    return {'n': len(ids), 'bothCorrect': sum(a[i] and b[i] for i in ids), 'bothWrong': sum(not a[i] and not b[i] for i in ids),
            'firstOnly': a_only, 'secondOnly': b_only,
            'exactP': min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0}


def branch_tokens(p):
    return (p.get('tokens') or 0) - (p.get('mainTokens') or 0)


def main():
    pred, s, errors = {}, {}, Counter()
    for arm, name in ARMS.items():
        pdir, gdir = where(arm)
        pred[arm] = {i: load(pdir / f'plus-{i}-{name}.json') for i in held}
        grades = {i: load(gdir / f'plus-{i}-{name}.json') for i in held}
        for i in held:
            assert grades[i]['model'] == JUDGE and grades[i]['arm'] == name and grades[i]['task'] == f'plus-{i}'
            errors['predictionNotAnswered'] += pred[arm][i]['status'] != 'answered'
            errors['judgeMissingVerdict'] += 'verdict' not in grades[i]
        s[arm] = {i: int(grades[i]['score']) for i in held}
    assert sum(errors.values()) == 0, errors
    table = {}
    for arm in ARMS:
        ps = list(pred[arm].values())
        row = {'correct': sum(s[arm].values()), 'n': 80, 'accuracy': round(sum(s[arm].values()) / 80, 4),
               'answerModel': dict(Counter(p['model'] for p in ps)),
               'meanMainTokens': round(statistics.mean(p.get('mainTokens') or 0 for p in ps), 1)}
        for d in DIMS:
            ids = [i for i in held if items[i]['relation_type'] == d]
            row[d] = {'correct': sum(s[arm][i] for i in ids), 'n': len(ids), 'accuracy': round(sum(s[arm][i] for i in ids) / len(ids), 4)}
        if arm in ('branch_only', 'dual'):
            hooks = [next(c for c in p['calls'] if c['tool'] == 'context_branch') for p in ps]
            row['meanBranchTokens'] = round(statistics.mean(branch_tokens(p) for p in ps), 1)
            row['branch'] = {'status': dict(Counter(h['branch']['status'] for h in hooks)),
                             'casesWithVerifiedQuote': sum(bool(h['records']) for h in hooks)}
        table[arm] = row
    new = list(pred['branch_only'].values())
    for p in new:
        assert not any(c['tool'] in ('search_memory', 'context_diary') for c in p['calls'])
    # Thinking-mode parity: same Branch prompt/window/states in frozen Dual and new Branch-only, so Branch-session
    # token use should track the reasoning effort (unified-80 used reasoning_effort "none").
    none_run = runs / 'locomo-plus-unified-80/predictions'
    none_bo = [load(none_run / f'plus-{i}-pledgemem_branch_only.json') for i in held]
    parity = {
        'requestCapture': cfg['thinkingEvidence'],
        'meanBranchSessionTokensPerCase': {
            'frozenDual_opencodeGo_low': table['dual']['meanBranchTokens'],
            'newBranchOnly_deepseekFlash_low': table['branch_only']['meanBranchTokens'],
            'unified80BranchOnly_deepseekFlash_none': round(statistics.mean(branch_tokens(p) for p in none_bo), 1)},
        'newBranchOnlyReasoningTokens': {
            'mainMeanPerCase': round(statistics.mean((p.get('usage') or {}).get('reasoning', 0) for p in new), 1),
            'branchMeanPerCase': round(statistics.mean(
                (next(c for c in p['calls'] if c['tool'] == 'context_branch')['branch'].get('usage') or {}).get('reasoning', 0)
                for p in new), 1),
            'casesWithMainReasoning': sum(bool((p.get('usage') or {}).get('reasoning')) for p in new)},
        'meanMainTokensFrozenLowVsUnified80None': {arm: {'frozen_low': table[arm]['meanMainTokens'],
            'unified80_none': round(statistics.mean(load(none_run / f'plus-{i}-{ARMS[arm]}.json').get('mainTokens') or 0 for i in held), 1)}
            for arm in ('plain', 'diary_only', 'dual')},
        'note': 'Frozen predictions record only total tokens; reasoning tokens are itemised for the new arm only. Frozen main-session '
                'tokens exceed the reasoning_effort "none" reruns on identical prompts, consistent with reasoning being on in the frozen runs.'}
    tests = {}
    for first, second in [('branch_only', 'dual'), ('diary_only', 'branch_only'), ('diary_only', 'dual'), ('plain', 'dual'),
                          ('plain', 'branch_only'), ('plain', 'diary_only')]:
        tests[f'{second}_vs_{first}'] = {'overall': mcnemar(s[first], s[second], held),
                                         **{d: mcnemar(s[first], s[second], [i for i in held if items[i]['relation_type'] == d]) for d in DIMS}}
    report = {
        'heldOutIds': held,
        'matched': {'weights': 'DeepSeek-V4.1-Flash for all arms (opencode-go route for frozen arms, deepseek route for Branch-only)',
                    'reasoningEffort': 'low for all arms (captured request bodies)', 'mainContextBytes': 8192,
                    'branchWindowBytes': 8192, 'judge': JUDGE + ' (upstream Cognitive prompt, temperature 0, max_tokens 1000)',
                    'states': 'identical per-case v4.1 states', 'env': cfg['env']},
        'residualDifferences': [
            'Serving route: frozen arms via opencode-go/deepseek-v4.1-flash ("DeepSeek V4.1 Flash 1017"), Branch-only via '
            'deepseek/deepseek-flash ("DeepSeek-V4.1-Flash"). Same model family per models.json; weight identity is not verifiable from here.',
            'Lab code: frozen Plain came from the locomo-full-02 runner and frozen Diary-only from locomo-plus-401-v4-pilot. Their '
            'Plain/Diary code paths (system prompt, tools, 8 KiB budget, 120 s deadline) match v4.1; differences touch only Branch, verifier and PowerContext code.',
            'Run dates differ (frozen runs 2026-11-20/21; Branch-only 2026-11-22).',
            'One Branch sub-session (plus-48) re-called collect_evidence after it was deactivated and was marked runtime error; the main '
            'answer completed, and the same rule applies to the frozen Dual (one invalid selection there).'],
        'scores': table, 'mcnemar': tests, 'thinkingParity': parity, 'errors': dict(errors),
    }
    (root / 'analysis_branch_only_80_thinking.json').write_text(json.dumps(report, indent=2) + '\n')
    for a in ARMS:
        t = table[a]
        print(f"{a:12} {t['correct']:2}/80 = {t['accuracy']:.3f}  " + '  '.join(f"{d} {t[d]['correct']}/20" for d in DIMS),
              ' meanMain', t['meanMainTokens'], ' meanBranch', t.get('meanBranchTokens', '-'), t.get('branch', ''))
    for k, v in tests.items():
        o = v['overall']
        print(f"{k:26} +{o['secondOnly']}/-{o['firstOnly']}  p={o['exactP']:.4g}  " +
              ' '.join(f"{d}:+{v[d]['secondOnly']}/-{v[d]['firstOnly']}" for d in DIMS))
    print(json.dumps(parity['meanBranchSessionTokensPerCase']), parity['newBranchOnlyReasoningTokens'], parity['meanMainTokensFrozenLowVsUnified80None'])


if __name__ == '__main__':
    main()
