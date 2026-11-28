"""Draw the triple-zero-overlap P2-50 slice (FAILURE-MODES.md §4). Only question_id and question_type are read.
Refuses to run before the rule is frozen, and refuses to overwrite. usage: python3 -I make_slice.py
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / 'p1-live-eval'
LME = P1 / 'longmemeval'
DATA = LME / 'data' / 'longmemeval_s_cleaned.json'
DATA_SHA = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
OUT = HERE / 'p2_unseen_50.json'
SEED, N = 20261124, 50


def ids(p):
    return {q['question_id'] for q in json.loads(Path(p).read_text())['questions']}


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT.name} exists; frozen')
    rule = json.loads((HERE / 'frozen_rule.json').read_text())
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA_SHA
    meta = [(c['question_id'], c['question_type']) for c in json.loads(raw)]
    prior = {'diag52': ids(LME / 'subset.json'), 'heldout100': ids(LME / 'heldout_subset.json'),
             'ood100': ids(P1 / 'pareto-audit' / 'p1_fresh_slice_n100.json')}
    assert [len(v) for v in prior.values()] == [52, 100, 100]
    names = sorted(prior)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not prior[a] & prior[b], (a, b)
    used = set().union(*prior.values())
    stratum = {q: t + ('_abs' if q.endswith('_abs') else '') for q, t in meta}
    pool = sorted(q for q, _ in meta if q not in used)
    counts = Counter(stratum[q] for q in pool)
    strata = sorted(counts)
    assert len(strata) == 6 and not any(s.endswith('_abs') for s in strata), counts
    quota = {s: N // 6 for s in strata}
    for s in strata[:N - sum(quota.values())]:
        quota[s] += 1
    rng = random.Random(SEED)
    picked = []
    for s in strata:
        picked += [(s, q) for q in rng.sample([q for q in pool if stratum[q] == s], quota[s])]
    qids = {q for _, q in picked}
    assert len(qids) == N
    overlap = {k: len(qids & v) for k, v in prior.items()}
    assert all(v == 0 for v in overlap.values())
    doc = {'dataset': DATA.name, 'dataset_sha256': DATA_SHA, 'seed': SEED, 'n': N,
           'excludes': {k: f'{len(v)} qids' for k, v in prior.items()},
           'pool': {'n': len(pool), 'by_stratum': dict(sorted(counts.items()))},
           'allocation': 'balanced: floor(50/6)=8 each; 2 remainder slots to the first strata in sorted name order',
           'strata': dict(sorted(quota.items())), 'overlap': overlap,
           'rule_spec_sha256': rule['rule_sha256'], 'rule_frozen_at_unix': rule['frozen_at_unix'],
           'questions': [{'question_id': q, 'question_type': s, 'stratum': s} for s, q in picked]}
    OUT.write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps({'written': OUT.name, 'sha256': hashlib.sha256(OUT.read_bytes()).hexdigest(), 'pool': doc['pool'],
                      'strata': doc['strata'], 'overlap': overlap}, indent=1))


if __name__ == '__main__':
    main()
