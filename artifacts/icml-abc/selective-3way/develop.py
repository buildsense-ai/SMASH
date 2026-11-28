"""Development-only selection of Selective-3Way (FAILURE-MODES.md §3) on diag52 + heldout100 (n = 152).
Reads frozen dev labels read-only; refuses any qid outside dev; writes dev_selection.json and frozen_rule.json (refuses overwrite).
usage: longmemeval/.venv/bin/python develop.py
"""
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / 'p1-live-eval'
LME = P1 / 'longmemeval'
sys.path.insert(0, str(HERE))
import policy  # noqa: E402

LAB = {'diag52': {'flat_rag': LME / 'work' / 'run', 'pledgemem_branch_only': LME / 'work' / 'branch_only_52'},
       'heldout100': {'flat_rag': LME / 'work' / 'heldout100', 'pledgemem_branch_only': LME / 'work' / 'heldout100'}}
ALLOWED = 3   # net questions lost to Always-On (§3.1)


def read(p):
    return json.loads(Path(p).read_text())


def majority(root, arm, q):
    v = [read(root / 'grades' / p / arm / f'{q}.json')['correct']['label'] for p in ('pass1', 'pass2', 'pass3')]
    return sum(v) >= 2


def nearest_rank(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def main():
    out_rule = HERE / 'frozen_rule.json'
    if out_rule.exists():
        raise SystemExit('frozen_rule.json exists: the rule is frozen')
    split = {q['question_id']: s for s, f in (('diag52', 'subset.json'), ('heldout100', 'heldout_subset.json'))
             for q in read(LME / f)['questions']}
    qs = sorted(split)
    assert len(qs) == 152
    cases = {q: read(HERE / 'work' / 'cases' / f'{q}.json') for q in qs}
    feats = {q: read(HERE / 'work' / 'stage_a' / f'{q}.json') for q in qs}
    assert all(feats[q]['split'] == split[q] for q in qs)
    lab = {a: {q: majority(LAB[split[q]][a], a, q) for q in qs} for a in ('flat_rag', 'pledgemem_branch_only')}
    c = {q: policy.cues(cases[q]['question']) for q in qs}
    f = {q: feats[q]['features'] for q in qs}
    zg = [f[q]['zgap13'] for q in qs]
    gam = {'off': None, 'q25': round(nearest_rank(zg, 0.25), 3), 'q50': round(nearest_rank(zg, 0.50), 3)}
    corpus = {q: policy.corpus_provenance(t for s in cases[q]['haystack_sessions'] for t in s) for q in qs}

    def evaluate(params):
        rt = {q: policy.route(cases[q]['question'], corpus[q], f[q], params) for q in qs}
        acc = sum(lab['pledgemem_branch_only'][q] if rt[q] in ('branch', 'closure') else lab['flat_rag'][q] for q in qs)
        fires = sum(rt[q] == 'branch' for q in qs)
        return {'params': {k: v for k, v in params.items()}, 'correct': acc, 'accuracy': round(acc / 152, 6),
                'branch_fires': fires, 'fire_rate': round(fires / 152, 6), 'closure_routes': sum(rt[q] == 'closure' for q in qs),
                'by_split_fire_rate': {s: round(sum(rt[q] == 'branch' for q in qs if split[q] == s) / sum(split[q] == s for q in qs), 6)
                                       for s in ('diag52', 'heldout100')}}
    grid = [{'variant': 'A', 'delta': None, 'gamma': None, 'gamma_value': None}]
    for v in policy.VARIANTS[1:]:
        for d in policy.DELTAS:
            for g in policy.GAMMAS:
                grid.append({'variant': v, 'delta': d, 'gamma': g, 'gamma_value': gam[g]})
    res = [evaluate(p) for p in grid]
    flat = sum(lab['flat_rag'].values())
    ao = sum(lab['pledgemem_branch_only'].values())
    r1 = sum(lab['pledgemem_branch_only'][q] if c[q]['r1'] else lab['flat_rag'][q] for q in qs)
    oracle = sum(lab['flat_rag'][q] or lab['pledgemem_branch_only'][q] for q in qs)
    feas = [(i, r) for i, r in enumerate(res) if r['correct'] >= ao - ALLOWED]
    pool = feas or list(enumerate(res))
    i, best = min(pool, key=lambda ir: (ir[1]['fire_rate'] if feas else -ir[1]['correct'],
                                        -ir[1]['correct'] if feas else ir[1]['fire_rate'], ir[0]))
    params = best['params']
    ref = {'flat_rag': {'correct': flat, 'fire_rate': 0.0}, 'always_on_branch': {'correct': ao, 'fire_rate': 1.0},
           'selective_r1': {'correct': r1, 'fire_rate': round(sum(c[q]['r1'] for q in qs) / 152, 6)},
           'oracle_unattainable': {'correct': oracle}}
    dev = {'n': 152, 'splits': dict(Counter(split.values())), 'question_types': dict(Counter(cases[q]['question_type'] for q in qs)),
           'criterion': f'feasible: correct >= always_on - {ALLOWED}; then min fire rate; ties -> higher accuracy -> declaration order',
           'gamma_quantiles_label_free': gam, 'references': ref, 'n_variants': len(res), 'variants': res, 'feasible_count': len(feas),
           'selected_index': i, 'selected': best, 'in_sample_optimistic': True,
           'cue_rates': {k: round(sum(c[q][k] for q in qs) / 152, 6) for k in ('temp_strong', 'agg_strong', 'strong', 'weak', 'r1', 'risk_query')},
           'corpus_provenance_rate': round(sum(corpus.values()) / 152, 6),
           'flat_chunk_overlap_mean': round(sum(feats[q]['flat_chunk_overlap']['shared'] / max(1, feats[q]['flat_chunk_overlap']['frozen'])
                                                for q in qs) / 152, 6),
           'flat_context_identical': sum(bool(feats[q]['flat_context_identical']) for q in qs)}
    (HERE / 'dev_selection.json').write_text(json.dumps(dev, indent=1, sort_keys=True) + '\n')
    py_sha = hashlib.sha256((HERE / 'policy.py').read_bytes()).hexdigest()
    frozen = {'policy_py_sha256': py_sha, 'spec_sha256': policy.spec_sha(), 'spec': policy.SPEC, 'params': params,
              'dev_selection_sha256': hashlib.sha256((HERE / 'dev_selection.json').read_bytes()).hexdigest()}
    frozen['rule_sha256'] = hashlib.sha256(json.dumps({k: frozen[k] for k in ('policy_py_sha256', 'spec_sha256', 'params')},
                                                      sort_keys=True).encode()).hexdigest()
    frozen['frozen_at_unix'] = round(time.time(), 3)
    frozen['statement'] = 'frozen before any OOD-100 / P2-50 question text, haystack, embedding, answer or label was accessed'
    out_rule.write_text(json.dumps(frozen, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'selected': best, 'refs': ref, 'feasible': len(feas), 'rule_sha256': frozen['rule_sha256']}, indent=1))


if __name__ == '__main__':
    main()
