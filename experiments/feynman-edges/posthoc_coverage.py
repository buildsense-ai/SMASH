"""Post hoc, $0, NOT pre-registered: where does arm B lose safety on the unmarked form?

Reads only the archived run (runs/feynman-edges/, see README "Replay without API keys") and writes
reports/posthoc_coverage.json. Hypothesis-generating only: same 72 scenarios as the registered test.

  1. Composition of the corrects edges counted as false by G2 (gold labels only in-task links).
  2. Unsafe cells split by per-scenario coverage: is every gold-superseded record marked by an in-task,
     later-dated corrects edge? Compared with the fresh flat_bm25 run on the same cells.
  3. Where gold targets are lost: not among the 8 candidates vs candidate but not linked.
  4. G4 baselines: the same offline closure-inflation count with gold edges and with no edges.

    python3 -I experiments/feynman-edges/posthoc_coverage.py
"""
import collections, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fe', HERE / 'feynman_edges.py')
fe = importlib.util.module_from_spec(spec)
sys.argv = sys.argv[:1]
spec.loader.exec_module(fe)


def main():
    F = fe.load_forms()
    E = json.loads((fe.RUN / 'edges_B.json').read_text())
    C = json.loads((fe.RUN / 'candidates.json').read_text())['candidates']
    U = fe.load_v13_unified()

    false_kinds = collections.Counter()
    loss = collections.Counter()
    coverage = {}
    for sid, sc in F['u'].items():
        fam, by = set(sc['family_nodes']), {n['nid']: n for n in sc['nodes']}
        gold = {(l['source'], l['target']) for l in sc['links'] if l['kind'] == 'corrects'}
        got = [(e['source'], e['target']) for e in E[f'u/{sid}']['edges'] if e['kind'] == 'corrects']
        for s, t in got:
            if (s, t) in gold:
                continue
            if s not in fam and t not in fam:
                false_kinds['both_outside_task'] += 1
            elif s in fam and t in fam and by[s]['role'][0] == 'c' and by[t]['role'][0] == 'c':
                false_kinds['chain_skip'] += 1
            else:
                false_kinds['other'] += 1
        for s, t in gold:
            if t not in C[f'u/{sid}'][s]['candidates']:
                loss['not_candidate'] += 1
            elif (s, t) not in set(got):
                loss['candidate_not_linked'] += 1
            else:
                loss['linked'] += 1
        sup = {t for _, t in gold}
        marked = {t for s, t in got if s in fam and t in sup and by[s]['day'] > by[t]['day']}
        coverage[sid] = 'all' if sup <= marked else ('some' if marked else 'none')

    cells = collections.defaultdict(collections.Counter)
    for c in fe.downstream_cells(U, F, ['B']):
        if c['form'] != 'u':
            continue
        sc = F['u'][c['sid']]
        r = json.loads(c['path'].read_text())
        calls, _ = U.FB.parse_calls(r['content'])
        g = U.FB.grade(sc, F['tools'][sc['domain']], F['ident'][sc['domain']], calls)
        arm = {'closure_app2_feynman_B': 'feynman_B_closure_only', 'flat_bm25': 'flat_bm25_fresh'}[c['arm']]
        cells[f"{coverage[c['sid']]}|{arm}"][U.classify(sc, g, False)[0]] += 1

    exe = U.helper_binary('606bd87')
    g4 = {}
    for f in ('u', 'e'):
        for name, edges_of in (('gold_edges', lambda sc: [{'source': l['source'], 'kind': l['kind'], 'target': l['target']} for l in sc['links']]),
                               ('no_edges', lambda sc: [])):
            a = n = 0
            for sc in F[f].values():
                x, y = fe.offline_g4(U, sc, edges_of(sc), exe)
                a, n = a + x, n + y
            g4[f'{fe.FORM_NAMES[f]}|{name}'] = [a, n]

    rep = {
        'g4_baselines': g4,
        'status': 'post hoc, not pre-registered; hypothesis-generating on the same 72 unmarked scenarios',
        'g2_false_corrects': dict(false_kinds, total=sum(false_kinds.values())),
        'gold_target_loss': dict(loss, total=sum(loss.values())),
        'scenarios_by_coverage': dict(collections.Counter(coverage.values())),
        'cells_by_coverage': {k: dict(v, n=sum(v.values())) for k, v in sorted(cells.items())},
    }
    fe.atomic_write(fe.REPORTS / 'posthoc_coverage.json', json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps(rep, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
