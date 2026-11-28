"""LoCoMo original (n=1,986): Flat RAG vs the frozen locomo-full-02 arms on the same upstream F1 scorer.

Per-question scores are continuous F1 (category 5 = adversarial abstention, 0/1). McNemar needs binary outcomes,
so each question is "correct" when its score >= 0.5; the exact two-sided test is a binomial test on discordant pairs.
The paired sign test on raw score differences and a paired bootstrap CI of the mean difference are reported alongside.
"""
from collections import Counter
from math import comb
import json
from pathlib import Path
import random

root = Path(__file__).resolve().parent
frozen = root.parent / 'locomo-full-02/grades'
ARMS = {'plain': 'plain', 'obelisk': 'obelisk', 'diary_only': 'pledgemem_diary', 'dual': 'pledgemem_dual'}
THRESHOLD = 0.5


def binom_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    flat = {p.stem: json.loads(p.read_text()) for p in (root / 'grades').glob('original-*.json')}
    tasks = sorted(flat)
    assert len(tasks) == 1986
    scores = {'flat_rag': {t: flat[t]['score'] for t in tasks}}
    status = {'flat_rag': Counter(flat[t]['status'] for t in tasks)}
    category = {t: flat[t]['category'] for t in tasks}
    for arm, name in ARMS.items():
        rows = {t: json.loads((frozen / f'{t}-{name}.json').read_text()) for t in tasks}
        assert all(rows[t]['category'] == category[t] for t in tasks)
        scores[arm] = {t: rows[t]['score'] for t in tasks}
        status[arm] = Counter(rows[t]['status'] for t in tasks)
    table = {}
    for arm, s in scores.items():
        row = {'mean': round(sum(s.values()) / len(tasks), 4), 'n': len(tasks),
               f'accuracyAtF1>={THRESHOLD}': round(sum(v >= THRESHOLD for v in s.values()) / len(tasks), 4),
               'statusCounts': dict(status[arm])}
        for c in range(1, 6):
            ids = [t for t in tasks if category[t] == c]
            row[f'cat{c}'] = {'n': len(ids), 'mean': round(sum(s[t] for t in ids) / len(ids), 4)}
        table[arm] = row
    rng = random.Random(0)
    tests = {}
    for arm in ARMS:
        a, b = scores['flat_rag'], scores[arm]
        hit = lambda s, t: s[t] >= THRESHOLD
        flat_only = sum(hit(a, t) and not hit(b, t) for t in tasks)
        other_only = sum(hit(b, t) and not hit(a, t) for t in tasks)
        diffs = [a[t] - b[t] for t in tasks]
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(2000))
        per_cat = {}
        for c in range(1, 6):
            ids = [t for t in tasks if category[t] == c]
            fo = sum(hit(a, t) and not hit(b, t) for t in ids)
            oo = sum(hit(b, t) and not hit(a, t) for t in ids)
            per_cat[f'cat{c}'] = {'flatOnly': fo, 'otherOnly': oo, 'exactP': binom_p(fo, oo)}
        tests[f'flat_rag_vs_{arm}'] = {
            'meanDifference': round(sum(diffs) / len(diffs), 4), 'bootstrap95CI': [round(boots[49], 4), round(boots[1949], 4)],
            'mcnemar': {'threshold': THRESHOLD, 'flatOnly': flat_only, 'otherOnly': other_only, 'exactP': binom_p(flat_only, other_only)},
            'signTest': {'flatHigher': wins, 'otherHigher': losses, 'exactP': binom_p(wins, losses)}, 'byCategory': per_cat}
    ledger = [json.loads(line) for line in (root / 'ledger.jsonl').read_text().splitlines()]
    answers = [r for r in ledger if r['stage'] == 'answer']
    embeds = [r for r in ledger if r['stage'] in ('index', 'retrieve') and r['status'] == 200]
    final = {}
    for r in answers:
        final[r['key']] = r
    contexts = [json.loads((root / 'contexts' / f'{t}.json').read_text()) for t in tasks]
    cfg = json.loads((root / 'config.json').read_text())
    # Secondary: upstream LoCoMo-Plus LLM judge on Flat RAG only (frozen arms have no original-suite judge grades).
    verdicts = {t: json.loads((root / 'judge' / f'{t}.json').read_text()) for t in tasks}
    assert all(v['model'] == cfg['judge'] for v in verdicts.values())
    jscore = {t: verdicts[t]['score'] for t in tasks}
    judge_block = {'model': cfg['judge'], 'route': cfg['judgeRoute'], 'n': len(tasks),
                   'protocol': 'LoCoMo-Plus evaluation_framework/task_eval/llm_as_judge.py @059f4e3 per-category prompts, '
                               'temperature 0, max_tokens 512; correct=1, partial=0.5, wrong=0',
                   'mean': round(sum(jscore.values()) / len(tasks), 4),
                   'labels': dict(Counter(v['label'] for v in verdicts.values())),
                   **{f'cat{c}': round(sum(jscore[t] for t in tasks if category[t] == c) / sum(category[t] == c for t in tasks), 4)
                      for c in range(1, 6)},
                   'agreementWithF1>=0.5': round(sum((jscore[t] >= 0.5) == (scores['flat_rag'][t] >= THRESHOLD) for t in tasks) / len(tasks), 4),
                   'comparability': 'Not comparable to Table 2: locomo-full-02 scored the original suite with the upstream F1 '
                                    'scorer only (its llama judge graded LoCoMo-Plus Cognitive items). Paired tests use F1.'}
    report = {
        'disclosure': {'answerModel': cfg['model'], 'frozenArmsAnswerModel': cfg['substitution']['frozenModel'],
                       'note': cfg['substitution']['note'] + ' Flat RAG vs frozen-arm differences therefore mix retrieval '
                               'method and base model.', 'primaryMetric': cfg['originalMetric']},
        'config': cfg, 'scores_F1': table, 'tests_F1': tests, 'judge_secondary': judge_block,
        'retrieval': {'contextBytesMax': max(c['contextBytes'] for c in contexts),
                      'kMedian': sorted(c['k'] for c in contexts)[len(contexts) // 2],
                      'allEvidenceDelivered': round(sum(set(c['evidence']) <= set(c['evidenceDelivered']) for c in contexts if c['evidence'])
                                                    / sum(bool(c['evidence']) for c in contexts), 4)},
        'tokens': {'embedding': sum(r['totalTokens'] or 0 for r in embeds),
                   'embeddingCostUSD': round(sum(r.get('costUSD') or 0 for r in embeds), 6),
                   'answerInput': sum(r['inputTokens'] or 0 for r in answers),
                   'answerOutput': sum(r['outputTokens'] or 0 for r in answers),
                   'answerCacheRead': sum(r['cacheReadTokens'] or 0 for r in answers),
                   'answerTotalAllAttempts': sum(r['totalTokens'] or 0 for r in answers),
                   'answerTotalFinal': sum(flat[t]['tokens'] or 0 for t in tasks),
                   'answerAttempts': len(answers)},
        'errors': {'finalNonAnswered': sum(r['status'] != 'answered' for r in final.values()),
                   'retriedTasks': sum(r['attempt'] > 1 for r in final.values()),
                   'ledgerKeysCovered': len(final)},
    }
    judged = [r for r in ledger if r['stage'] == 'judge']
    jfinal = {}
    for r in judged:
        jfinal[r['key']] = r
    report['tokens'].update(judgeInput=sum(r.get('inputTokens') or 0 for r in judged if r['status'] == 200),
                            judgeOutput=sum(r.get('outputTokens') or 0 for r in judged if r['status'] == 200),
                            judgeCostUSD=round(sum(r.get('costUSD') or 0 for r in judged if r['status'] == 200), 6))
    report['errors'].update(judgeFinalNon200=sum(r['status'] != 200 for r in jfinal.values()), judgeKeysCovered=len(jfinal),
                            judgeTransientRetries=sum(r['status'] != 200 for r in judged),
                            embedNon200=sum(r['status'] != 200 for r in ledger if r['stage'] in ('index', 'retrieve')),
                            finalErrorsAllStages=sum(r['status'] != 'answered' for r in final.values()) +
                                                 sum(r['status'] != 200 for r in jfinal.values()))
    assert len(final) == len(jfinal) == 1986 and report['errors']['finalErrorsAllStages'] == 0, report['errors']
    (root / 'analysis_locomo_flat_rag.json').write_text(json.dumps(report, indent=2) + '\n')
    for arm, row in table.items():
        print(f"{arm:10} {row['mean']:.4f}  " + '  '.join(f"c{c} {row[f'cat{c}']['mean']:.3f}" for c in range(1, 6)))
    for k, v in tests.items():
        print(k, v['meanDifference'], v['bootstrap95CI'], 'McNemar p=%.3g' % v['mcnemar']['exactP'], 'sign p=%.3g' % v['signTest']['exactP'])
    print('judge', {k: v for k, v in judge_block.items() if k not in ('protocol', 'comparability', 'route')})
    print(report['tokens'], report['errors'])


if __name__ == '__main__':
    main()
