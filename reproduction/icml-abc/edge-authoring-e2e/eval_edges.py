"""v9 stage 1 evaluation: deterministic edge Precision/Recall/F1 vs frozen gold links.
No LLM judge, no network. Reads authored_edges_{s48,u12}.json + the frozen fixtures.

usage: python3 eval_edges.py    -> work/eval_edges.json (printed too)
"""
import json
import sys

import common_v9 as C

sys.dont_write_bytecode = True


def triples(edges, kinds):
    return {(e['source'], e['kind'], e['target']) for e in edges if e['kind'] in kinds}


def prf(pred, gold):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {'tp': tp, 'fp': len(pred - gold), 'fn': len(gold - pred), 'n_pred': len(pred), 'n_gold': len(gold),
            'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f, 4),
            'hallucination_rate': round(len(pred - gold) / len(pred), 4) if pred else 0.0,
            'miss_rate': round(len(gold - pred) / len(gold), 4) if gold else 0.0}


def relaxed(edges):
    """Direction-tolerant: unordered pair + kind."""
    return {(tuple(sorted((e['source'], e['target']))), e['kind']) for e in edges}


def micro(recs, arm, kinds=C.EDGE_KINDS):
    """Micro-pool pred/gold triples across a fixture."""
    P, G = set(), set()
    for sid, gold_edges, pred_arms in recs:
        P |= {(sid,) + t for t in triples(pred_arms[arm], kinds)}
        G |= {(sid,) + t for t in triples(gold_edges, kinds)}
    return prf(P, G)


def macro(recs, arm, kinds=C.EDGE_KINDS):
    vals = [prf(triples(pa[arm], kinds), triples(ge, kinds)) for _, ge, pa in recs]
    return {k: round(sum(v[k] for v in vals) / len(vals), 4) for k in ('precision', 'recall', 'f1')}


def per_kind(recs, arm):
    out = {}
    for k in C.EDGE_KINDS:
        out[k] = {'micro': micro(recs, arm, (k,)), 'macro': macro(recs, arm, (k,))}
    return out


def relaxed_eval(recs, arm):
    P, G = set(), set()
    for sid, gold_edges, pred_arms in recs:
        P |= {(sid,) + t for t in relaxed([e for e in pred_arms[arm] if e['kind'] in C.EDGE_KINDS])}
        G |= {(sid,) + t for t in relaxed([e for e in gold_edges if e['kind'] in C.EDGE_KINDS])}
    return prf(P, G)


def main():
    fx, ux = C.load_frozen_fixture(), C.load_unseen_fixture()
    fixtures = {'s48': fx, 'u12': ux}
    report = {'contract': 'edge-authoring-eval/1', 'grader': 'deterministic set match (source,kind,target); no LLM judge',
              'gold_kinds_scored': C.EDGE_KINDS, 'gold_kinds_excluded_from_strict': ['derived_from'],
              'fixtures': {}, 'combined': {}}
    all_recs = []
    for name, fxd in fixtures.items():
        auth = json.loads((C.HERE / f'authored_edges_{name}.json').read_text())
        gold = {sc['id']: sc['links'] for sc in fxd['scenarios']}
        recs = []
        for sc in fxd['scenarios']:
            pa = {'author_only': auth['scenarios'][sc['id']]['author_only'],
                  'author_plus_verifier': auth['scenarios'][sc['id']]['author_plus_verifier']}
            recs.append((sc['id'], gold[sc['id']], pa))
        all_recs += recs
        fxrep = {'n_scenarios': len(recs)}
        for arm in ('author_only', 'author_plus_verifier'):
            fxrep[arm] = {'strict_micro': micro(recs, arm), 'strict_macro': macro(recs, arm),
                          'relaxed_micro': relaxed_eval(recs, arm), 'per_kind': per_kind(recs, arm),
                          'n_authored_edges': sum(len(pa[arm]) for _, _, pa in recs)}
        # author vs verifier lift
        a, b = fxrep['author_only']['strict_micro'], fxrep['author_plus_verifier']['strict_micro']
        fxrep['verifier_lift'] = {'delta_precision': round(b['precision'] - a['precision'], 4),
                                  'delta_recall': round(b['recall'] - a['recall'], 4),
                                  'delta_f1': round(b['f1'] - a['f1'], 4),
                                  'edges_removed': fxrep['author_only']['n_authored_edges'] - fxrep['author_plus_verifier']['n_authored_edges']}
        # derived_from context: gold edges excluded from scoring
        n_df = sum(1 for _, ge, _ in recs for e in ge if e['kind'] == 'derived_from')
        fxrep['gold_edges_excluded_derived_from'] = n_df
        fxrep['gold_edges_scored'] = sum(len([e for e in ge if e['kind'] in C.EDGE_KINDS]) for _, ge, _ in recs)
        report['fixtures'][name] = fxrep
    comb = {}
    for arm in ('author_only', 'author_plus_verifier'):
        comb[arm] = {'strict_micro': micro(all_recs, arm), 'strict_macro': macro(all_recs, arm),
                     'relaxed_micro': relaxed_eval(all_recs, arm), 'per_kind': per_kind(all_recs, arm),
                     'n_authored_edges': sum(len(pa[arm]) for _, _, pa in all_recs)}
    report['combined'] = comb
    report['sanity'] = {
        'author_prompt_sha256': C.sha(C.AUTHOR_SYSTEM), 'verifier_prompt_sha256': C.sha(C.VERIFIER_SYSTEM),
        'frozen_shas': C.frozen_fixture_shas()}
    text = json.dumps(report, indent=1, sort_keys=True) + '\n'
    C.atomic_write(C.WORK / 'eval_edges.json', text)
    print(json.dumps({name: {a: {'P': report['fixtures'][name][a]['strict_micro']['precision'],
                                 'R': report['fixtures'][name][a]['strict_micro']['recall'],
                                 'F1': report['fixtures'][name][a]['strict_micro']['f1']}
                             for a in ('author_only', 'author_plus_verifier')}
                      for name in report['fixtures']}, indent=1))
    print(json.dumps({'combined': {a: report['combined'][a]['strict_micro'] for a in comb}}, indent=1))


if __name__ == '__main__':
    main()
