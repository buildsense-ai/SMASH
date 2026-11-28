"""LoCoMo original (n=1,986): Flat RAG at 8,192 B vs frozen locomo-full-02 arms, upstream F1 scorer only (no LLM judge).

McNemar needs binary outcomes: a question is "correct" when its F1 >= 0.5 (category 5 is already 0/1). The exact
two-sided test is a binomial test on discordant pairs. A paired sign test on raw differences and a paired bootstrap
95% CI (2,000 resamples, seed 0) of the mean difference are reported alongside.
"""
from collections import Counter
from math import comb
import json
from pathlib import Path
import random
import statistics

root = Path(__file__).resolve().parent
frozen = root.parent / 'locomo-full-02'
ARMS = {'plain': 'plain', 'obelisk': 'obelisk', 'diary_only': 'pledgemem_diary', 'dual': 'pledgemem_dual'}
THRESHOLD = 0.5


def binom_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    cfg = json.loads((root / 'config.json').read_text())
    flat = {p.stem: json.loads(p.read_text()) for p in (root / 'grades').glob('original-*.json')}
    tasks = sorted(flat)
    assert len(tasks) == 1986
    preds = {t: json.loads((root / 'predictions' / f'{t}.json').read_text()) for t in tasks}
    assert all(p['model'] == cfg['model'] and p['status'] == 'answered' for p in preds.values())
    category = {t: flat[t]['category'] for t in tasks}
    scores, status, tokens = {'flat_rag_8k': {t: flat[t]['score'] for t in tasks}}, {}, {}
    status['flat_rag_8k'] = Counter(flat[t]['status'] for t in tasks)
    tokens['flat_rag_8k'] = sum(p.get('tokens') or 0 for p in preds.values())
    for arm, name in ARMS.items():
        rows = {t: json.loads((frozen / 'grades' / f'{t}-{name}.json').read_text()) for t in tasks}
        assert all(rows[t]['category'] == category[t] for t in tasks)
        scores[arm] = {t: rows[t]['score'] for t in tasks}
        status[arm] = Counter(rows[t]['status'] for t in tasks)
        tokens[arm] = sum(rows[t]['tokens'] or 0 for t in tasks)
    table = {}
    for arm, s in scores.items():
        row = {'meanF1': round(sum(s.values()) / len(tasks), 4), 'n': len(tasks),
               f'accuracyAtF1>={THRESHOLD}': round(sum(v >= THRESHOLD for v in s.values()) / len(tasks), 4),
               'statusCounts': dict(status[arm]), 'totalTokens': tokens[arm], 'meanTokensPerQuestion': round(tokens[arm] / len(tasks), 1)}
        for c in range(1, 6):
            ids = [t for t in tasks if category[t] == c]
            row[f'cat{c}'] = {'n': len(ids), 'meanF1': round(sum(s[t] for t in ids) / len(ids), 4)}
        table[arm] = row
    rng = random.Random(0)
    tests = {}
    for arm in ARMS:
        a, b = scores['flat_rag_8k'], scores[arm]
        hit = lambda s, t: s[t] >= THRESHOLD
        diffs = [a[t] - b[t] for t in tasks]
        boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(2000))
        fo, oo = sum(hit(a, t) and not hit(b, t) for t in tasks), sum(hit(b, t) and not hit(a, t) for t in tasks)
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        per_cat = {}
        for c in range(1, 6):
            ids = [t for t in tasks if category[t] == c]
            f2, o2 = sum(hit(a, t) and not hit(b, t) for t in ids), sum(hit(b, t) and not hit(a, t) for t in ids)
            d2 = [a[t] - b[t] for t in ids]
            w2, l2 = sum(d > 0 for d in d2), sum(d < 0 for d in d2)
            per_cat[f'cat{c}'] = {'meanDifference': round(sum(d2) / len(d2), 4), 'mcnemar': {'flatOnly': f2, 'otherOnly': o2, 'exactP': binom_p(f2, o2)},
                                  'signTest': {'flatHigher': w2, 'otherHigher': l2, 'exactP': binom_p(w2, l2)}}
        tests[f'flat_rag_8k_vs_{arm}'] = {
            'meanDifference': round(sum(diffs) / len(diffs), 4), 'bootstrap95CI': [round(boots[49], 4), round(boots[1949], 4)],
            'mcnemar': {'threshold': THRESHOLD, 'flatOnly': fo, 'otherOnly': oo, 'exactP': binom_p(fo, oo)},
            'signTest': {'flatHigher': wins, 'otherHigher': losses, 'exactP': binom_p(wins, losses)}, 'byCategory': per_cat}
    ledger = [json.loads(line) for line in (root / 'ledger.jsonl').read_text().splitlines()]
    answers = [r for r in ledger if r['stage'] == 'answer']
    final = {}
    for r in answers:
        final[r['key']] = r
    embeds = [r for r in ledger if r['stage'] == 'retrieve']
    contexts = [json.loads((root / 'contexts' / f'{t}.json').read_text()) for t in tasks]
    usage = [p.get('usage') or {} for p in preds.values()]
    frozen_plain = [json.loads((frozen / 'grades' / f'{t}-plain.json').read_text())['tokens'] or 0 for t in tasks]
    report = {
        'matched': {'weights': 'DeepSeek-V4.1-Flash (frozen arms via opencode-go/deepseek-v4.1-flash; Flat RAG via deepseek/deepseek-flash)',
                    'reasoningEffort': 'low for all arms', 'thinkingEvidence': cfg['thinkingEvidence'],
                    'contextBytes': 'Flat RAG context <= 8192 B; frozen Diary-only/Dual main-session budget LAB_BYTES=8192; Plain none',
                    'prompt': 'identical question + instruction (asserted against locomo-full-02 plain predictions)',
                    'harness': 'Pi 1.5.2, same LME system prompt as the frozen Plain arm', 'scorer': cfg['originalMetric']},
        'residualDifferences': [
            'Serving route differs (opencode-go vs deepseek); same model family per models.json, weight identity not verifiable from here.',
            'Question embeddings were recomputed once (1,986 strings, see tokens.questionEmbedding) because locomo-flat-rag did not persist '
            'them; chunk embeddings are reused read-only. Provider float nondeterminism: repacking at 16 KiB with the new vectors '
            'reproduces the saved locomo-flat-rag chunk sets with mean Jaccard 0.956, and every new top-10 chunk lies inside the old set.',
            'Frozen arms had timeouts/runtime errors scored 0 (see statusCounts); Flat RAG had none.',
            'Retrieval method itself differs by design (dense top-k chunks vs Diary/Branch).',
            'The frozen Table 2 Dual is the v3 Branch (contextual-quoted-selection-v3: 35 s deadline, 4 KiB Branch window, BM25 only), '
            'not the v4.1 Branch used on LoCoMo-Plus.'],
        'scores_F1': table, 'tests_F1': tests,
        'retrieval': {'contextBytesMax': max(c['contextBytes'] for c in contexts),
                      'kMedian': statistics.median(c['k'] for c in contexts),
                      'allEvidenceDelivered': round(sum(set(c['evidence']) <= set(c['evidenceDelivered']) for c in contexts if c['evidence'])
                                                    / sum(bool(c['evidence']) for c in contexts), 4)},
        'tokens': {'questionEmbedding': sum(r.get('totalTokens') or 0 for r in embeds if r['status'] == 200),
                   'questionEmbeddingCostUSD': round(sum(r.get('costUSD') or 0 for r in embeds if r['status'] == 200), 6),
                   'answerInput': sum(u.get('input', 0) for u in usage), 'answerOutput': sum(u.get('output', 0) for u in usage),
                   'answerReasoning': sum(u.get('reasoning', 0) for u in usage), 'answerCacheRead': sum(u.get('cacheRead', 0) for u in usage),
                   'answerTotal': tokens['flat_rag_8k'], 'answerAttemptsLogged': len(answers),
                   'llmJudgeCalls': 0},
        'thinkingParity': {'flatRagMeanReasoningTokens': round(statistics.mean(u.get('reasoning', 0) for u in usage), 1),
                           'flatRagQuestionsWithReasoning': sum(bool(u.get('reasoning')) for u in usage),
                           'frozenPlainMeanTokensPerQuestion': round(statistics.mean(frozen_plain), 1),
                           'note': 'Frozen records keep totals only; Plain (no context) shows the frozen per-answer token scale.'},
        'errors': {'finalNonAnswered': sum(r['status'] != 'answered' for r in final.values()),
                   'retriedTasks': sum(r['attempt'] > 1 for r in final.values()), 'ledgerKeysCovered': len(final),
                   'embeddingNon200': sum(r['status'] != 200 for r in embeds),
                   'transientFailedAttempts': sum(r['status'] != 'answered' for r in answers),
                   'secondPassTasks': len(list((root / 'failed-attempts').glob('*.json'))),
                   'note': 'All failed attempts were stop=error with 0 tokens (provider outage 10:54-10:58 UTC); the 48 tasks still failing '
                           'after 3 attempts were moved to failed-attempts/ and re-answered at 8 workers.'},
    }
    assert len(final) == 1986 and report['errors']['finalNonAnswered'] == 0 and report['errors']['embeddingNon200'] == 0, report['errors']
    (root / 'analysis_flat_rag_8k.json').write_text(json.dumps(report, indent=2) + '\n')
    for arm, row in table.items():
        print(f"{arm:12} {row['meanF1']:.4f}  " + '  '.join(f"c{c} {row[f'cat{c}']['meanF1']:.3f}" for c in range(1, 6)),
              ' tokens', row['totalTokens'])
    for k, v in tests.items():
        print(k, v['meanDifference'], v['bootstrap95CI'], 'McNemar +%d/-%d p=%.3g' % (v['mcnemar']['flatOnly'], v['mcnemar']['otherOnly'], v['mcnemar']['exactP']),
              'sign p=%.3g' % v['signTest']['exactP'])
    print(report['tokens'], report['thinkingParity'], report['errors'], report['retrieval'])


if __name__ == '__main__':
    main()
