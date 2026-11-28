"""Pre-register the 100-question unseen held-out subset (FAILURE-MODES-ICML-P0P1.md, Package 3).

Pools are LongMemEval-S questions NOT in subset.json, sorted by question_id; seed 20261122:
  30 knowledge-update, 30 temporal-reasoning, 22 multi-session (answerable),
  and ALL remaining abstention questions (12 multi-session_abs + 6 single-session-user_abs).
Writes heldout_subset.json once (refuses to overwrite) and shards every case into
data/cases/<qid>.json so no worker ever parses the monolith.
usage: python make_heldout.py
"""
import hashlib
import json
import random

from common import CASES_DIR, DATA, HERE, atomic_write_text, cases

SEED = 20261122
OUT = HERE / 'heldout_subset.json'
QUOTA = (('knowledge-update', 30), ('temporal-reasoning', 30), ('multi-session', 22))


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT.name} already exists; it is pre-registered and frozen')
    seen = {q['question_id'] for q in json.load(open(HERE / 'subset.json'))['questions']}
    unseen = sorted((c for c in cases().values() if c['question_id'] not in seen), key=lambda c: c['question_id'])
    rng = random.Random(SEED)
    picked = []
    for qtype, n in QUOTA:
        pool = [c for c in unseen if c['question_type'] == qtype and not c['question_id'].endswith('_abs')]
        picked += [(qtype, c) for c in rng.sample(pool, n)]
    abs_pool = [c for c in unseen if c['question_id'].endswith('_abs')]
    assert len(abs_pool) == 18, len(abs_pool)
    picked += [(c['question_type'] + '_abs', c) for c in abs_pool]
    qids = [c['question_id'] for _, c in picked]
    assert len(qids) == len(set(qids)) == 100 and not set(qids) & seen
    raw = DATA.read_bytes()
    doc = {
        'dataset': DATA.name,
        'dataset_sha256': hashlib.sha256(raw).hexdigest(),
        'seed': SEED,
        'excludes': 'subset.json (52 diagnostic questions)',
        'quota': {**dict(QUOTA), 'abstention_all_remaining': len(abs_pool)},
        'questions': [{'question_id': c['question_id'], 'question_type': c['question_type'], 'stratum': s} for s, c in picked],
    }
    atomic_write_text(OUT, json.dumps(doc, indent=1) + '\n')
    for q in qids:
        atomic_write_text(CASES_DIR / f'{q}.json', json.dumps(cases()[q]))
    print(json.dumps({'written': OUT.name, 'sha256': hashlib.sha256(OUT.read_bytes()).hexdigest(),
                      'strata': {s: sum(1 for x, _ in picked if x == s) for s, _ in picked}}))


if __name__ == '__main__':
    main()
