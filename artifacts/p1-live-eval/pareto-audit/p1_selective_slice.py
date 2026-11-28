"""Pre-register the fresh n = 100 LongMemEval-S slice for the P1 Selective Branch test (FAILURE-MODES.md section 4).

Pool = questions in neither subset.json (52 diagnostic) nor heldout_subset.json (100 held-out), sorted by question_id.
Strata = question_type (+ '_abs'); proportional allocation by largest remainder (ties by stratum name);
random.Random(20261124).sample per stratum, strata in sorted order. Only question_id and question_type are accessed:
no question text, answer or haystack of the untouched pool is read (C2). The trigger spec is frozen first: its sha256 and
the selected rule are copied from analysis_pareto_audit.json. Refuses to overwrite.
usage: python3 -I p1_selective_slice.py   (after pareto_audit.py; then re-run pareto_audit.py for the projection)
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LME = HERE.parent / 'longmemeval'
DATA = LME / 'data' / 'longmemeval_s_cleaned.json'
DATA_SHA = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
OUT = HERE / 'p1_fresh_slice_n100.json'
SEED, N = 20261124, 100


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT.name} already exists; it is pre-registered and frozen')
    audit = json.loads((HERE / 'analysis_pareto_audit.json').read_text())['headroom']['b_query_time_selective_branch']
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA_SHA
    meta = [(c['question_id'], c['question_type']) for c in json.loads(raw)]   # id + type only
    diag = {q['question_id'] for q in json.loads((LME / 'subset.json').read_text())['questions']}
    held = {q['question_id'] for q in json.loads((LME / 'heldout_subset.json').read_text())['questions']}
    assert len(meta) == 500 and len(diag) == 52 and len(held) == 100 and not diag & held
    stratum = {q: t + ('_abs' if q.endswith('_abs') else '') for q, t in meta}
    pool = sorted(q for q, _ in meta if q not in diag and q not in held)
    counts = Counter(stratum[q] for q in pool)
    exact = {s: N * c / len(pool) for s, c in counts.items()}
    quota = {s: int(v) for s, v in exact.items()}
    for s in sorted(exact, key=lambda s: (-(exact[s] - quota[s]), s))[:N - sum(quota.values())]:
        quota[s] += 1
    rng = random.Random(SEED)
    picked = []
    for s in sorted(quota):
        picked += [(s, q) for q in rng.sample([q for q in pool if stratum[q] == s], quota[s])]
    qids = [q for _, q in picked]
    assert len(qids) == len(set(qids)) == N and not set(qids) & (diag | held)
    doc = {
        'dataset': DATA.name, 'dataset_sha256': DATA_SHA, 'seed': SEED, 'n': N,
        'excludes': ['subset.json (52 diagnostic)', 'heldout_subset.json (100 held-out)'],
        'untouched_pool': {'n': len(pool), 'by_stratum': dict(sorted(counts.items()))},
        'allocation': 'proportional to the untouched pool, largest remainder, ties by stratum name',
        'strata': dict(sorted(quota.items())),
        'overlap_with_diag52': 0, 'overlap_with_heldout100': 0,
        'rule_spec_sha256': audit['rule_spec_sha256'], 'selected_rule': audit['selected_rule'],
        'questions': [{'question_id': q, 'question_type': s.removesuffix('_abs'), 'stratum': s} for s, q in picked],
    }
    OUT.write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps({'written': OUT.name, 'sha256': hashlib.sha256(OUT.read_bytes()).hexdigest(),
                      'pool': doc['untouched_pool'], 'strata': doc['strata']}, indent=1))


if __name__ == '__main__':
    main()
