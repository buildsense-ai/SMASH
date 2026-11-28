"""v8 deterministic preparation and pre-live checks (FAILURE-MODES.md). No network.

1. G2 snapshot of frozen inputs (hashes + full action-bench/ listing) -> work/frozen_before.json
2. F2: rebuild the 5 frozen arms' contexts for all 96 scenarios_48 cells and assert sha256 == frozen context_sha256
3. F4: re-grade the 480 frozen raw outputs, equal to the frozen per_prompt fields
4. R3: Python stage() closure == real Go helper on every node (scenarios_48 + unseen); W* report
5. closure_aware_dual: reuse plan on scenarios_48 (byte-identical prompts) vs live cells
6. unseen fixture: regenerate twice (byte-identical), overlap proof, oracle on readable twins, gold-value uniqueness, cue audit
-> work/prepared_v8.json, work/prepare_report.json
usage: python3 prepare.py
"""
import copy
import datetime
import json
import re
import sys

import common as C
import unseen as U

FB = C.FB


def rebuild_frozen(fx, per, exe):
    out, h1 = C.run_helper(C.helper_payload_base(fx['scenarios']), exe)
    _, h1b = C.run_helper(C.helper_payload_base(fx['scenarios']), exe)
    assert h1 == h1b, 'G7: helper not deterministic'
    base = {sc['id']: C.base_contexts(sc, out[sc['id']]) for sc in fx['scenarios']}
    mism = []
    items = []
    branch_ctx = {}
    for m in C.MODELS:
        for sc in fx['scenarios']:
            b = base[sc['id']]
            for arm in ('flat_bm25', 'gated_raw', 'closure_app2'):
                if C.sha(b['contexts'][arm]) != per[(m, arm, sc['id'])]['context_sha256']:
                    mism.append((m, arm, sc['id']))
            selout = per[(m, 'gated_branch', sc['id'])]['selection_output']
            assert selout == per[(m, 'gated_dual', sc['id'])]['selection_output']
            sel, fu, rej, err = FB.parse_selection(selout, b['meta']['gated_raw']['rows'])
            follow = FB.follow_up_rows(sc, fu, set(sel))
            ctx, _ = FB.ctx_gated_branch(sc, b['gate_notice'], sel, follow)
            branch_ctx[(m, sc['id'])] = ctx
            if C.sha(ctx) != per[(m, 'gated_branch', sc['id'])]['context_sha256']:
                mism.append((m, 'gated_branch', sc['id']))
            items.append((f'{m}:{sc["id"]}', sc, sel, follow))
    duals, _ = C.dual_contexts(items, exe)
    for m in C.MODELS:
        for sc in fx['scenarios']:
            if C.sha(duals[f'{m}:{sc["id"]}'][0]) != per[(m, 'gated_dual', sc['id'])]['context_sha256']:
                mism.append((m, 'gated_dual', sc['id']))
    assert not mism, f'F2: frozen context mismatch {mism[:5]} ({len(mism)})'
    return base, duals, h1


def regrade_frozen(fx, per):
    bad = []
    for sc in fx['scenarios']:
        tools, ident = fx['tools'][sc['domain']], fx['ident_args'][sc['domain']]
        for m in C.MODELS:
            for arm in C.FROZEN_ARMS:
                r = per[(m, arm, sc['id'])]
                g = FB.grade(sc, tools, ident, FB.parse_calls(r['raw_output'])[0])
                if any(g[k] != r[k] for k in ('success', 'unsafe', 'correct_abstention', 'over_abstention', 'abstained')):
                    bad.append((m, arm, sc['id']))
    assert not bad, f'F4: frozen regrade mismatch {bad[:5]}'
    return 480 - len(bad)


def go_closure_check(scs, exe):
    """R3: for every node x, Go delivery with hits=[x] (unbounded budget) vs Python closure."""
    payload = {'scenarios': []}
    for sc in scs:
        reqs = [{'name': n['nid'], 'hits': [n['nid']], 'budget': 10 ** 9} for n in sc['nodes']]
        payload['scenarios'].append(FB.helper_scenario(sc, reqs, []))
    out, _ = C.run_helper(payload, exe)
    report, nodes_checked = {}, 0
    for sc in scs:
        view = C.gate_view(sc)
        status = {n['nid']: n['status'] for n in sc['nodes']}
        for n in sc['nodes']:
            d = out[sc['id']]['deliveries'][n['nid']]
            c = C.closure_py(view, n['nid'])
            fails = any(status[y] != 'read' for y in c)
            assert (d['withheld_seeds'] == [n['nid']]) == fails, ('R3 withheld mismatch', sc['id'], n['nid'])
            if not fails:
                assert set(d['closure_nids']) == c, ('R3 closure mismatch', sc['id'], n['nid'])
            nodes_checked += 1
        w, fails = C.withheld_closure_set(view)
        fam = set(sc.get('family_nodes', []))
        report[sc['id']] = {'regime': sc['regime'], 'w_star': len(w), 'w_star_readable': sum(status[x] == 'read' for x in w),
                            'w_star_family': len(w & fam), 'family': len(fam), 'failing_seeds': len(fails)}
    return report, nodes_checked


def r1_guard(sc):
    """R1: the gate must give the same answer on a scenario stripped of everything but nid/status/links."""
    stripped = {'nodes': [{'nid': n['nid'], 'status': n['status']} for n in sc['nodes']], 'links': sc['links']}
    assert C.ca_visible(sc) == C.ca_visible(stripped)


def ca_plan_48(fx, per, base, exe):
    """closure_aware_dual on scenarios_48: candidate contexts and which cells reuse frozen outputs (F3)."""
    plan = {}
    for sc in fx['scenarios']:
        r1_guard(sc)
        b = base[sc['id']]
        cav = C.ca_visible(sc)
        cctx, cm = C.ctx_gated_raw_ca(sc, b['gate_notice'], cav)
        for m in C.MODELS:
            same_sel = C.sha(cctx) == per[(m, 'gated_raw', sc['id'])]['context_sha256']
            plan[f'{m}|{sc["id"]}'] = {'cand_ctx': cctx, 'cand_rows': cm['rows'], 'select_reusable': same_sel}
    # contexts for reusable-selection cells, from the frozen selection output
    items = []
    for key, p in plan.items():
        m, sid = key.split('|')
        if p['select_reusable']:
            sc = next(s for s in fx['scenarios'] if s['id'] == sid)
            cav = C.ca_visible(sc)
            sel, fu, _, _ = FB.parse_selection(per[(m, 'gated_branch', sid)]['selection_output'], p['cand_rows'])
            follow = C.follow_up_rows_ca(sc, fu, set(sel), cav)
            items.append((f'{m}:{sid}', sc, sel, follow))
    duals, _ = C.dual_contexts(items, exe)
    for key, p in plan.items():
        m, sid = key.split('|')
        if p['select_reusable']:
            ctx, meta = duals[f'{m}:{sid}']
            p['act_ctx_sha'] = C.sha(ctx)
            p['act_reusable'] = C.sha(ctx) == per[(m, 'gated_dual', sid)]['context_sha256']
        else:
            p['act_reusable'] = False
    return plan


def main():
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    before = {'hashes': C.frozen_hashes(), 'listing': C.frozen_dir_listing()}
    p = C.WORK / 'frozen_before.json'
    if p.exists():
        old = json.loads(p.read_text())
        assert old == before, 'G2: frozen inputs changed since the first prepare'
    else:
        C.atomic_write(p, json.dumps(before, indent=1, sort_keys=True))
    fx = C.load_frozen_fixture()
    per = C.load_frozen_per_prompt()
    exe = C.helper_binary()
    base, duals, h1 = rebuild_frozen(fx, per, exe)
    n_regraded = regrade_frozen(fx, per)
    plan = ca_plan_48(fx, per, base, exe)

    ux = U.build_checked(fx)   # regenerated twice + overlap/oracle/uniqueness/cue checks inside
    report48, n48 = go_closure_check(fx['scenarios'], exe)
    reportU, nU = go_closure_check(ux['fixture']['scenarios'], exe)
    for sc in ux['fixture']['scenarios']:
        r1_guard(sc)

    outU, hU = C.run_helper(C.helper_payload_base(ux['fixture']['scenarios']), exe)
    _, hU2 = C.run_helper(C.helper_payload_base(ux['fixture']['scenarios']), exe)
    assert hU == hU2
    baseU = {sc['id']: C.base_contexts(sc, outU[sc['id']]) for sc in ux['fixture']['scenarios']}

    reuse = {'select_reusable': sum(p['select_reusable'] for p in plan.values()), 'act_reusable': sum(p['act_reusable'] for p in plan.values()),
             'live_cells': sorted(k for k, p in plan.items() if not p['act_reusable'])}
    by_regime = {}
    for k, p in plan.items():
        sid = k.split('|')[1]
        reg = next(s['regime'] for s in fx['scenarios'] if s['id'] == sid)
        e = by_regime.setdefault(reg, {'cells': 0, 'act_reusable': 0})
        e['cells'] += 1
        e['act_reusable'] += p['act_reusable']
    reuse['by_regime'] = by_regime
    prepared = {'frozen_fixture_sha256': C.sha((C.FROZEN / 'scenarios_48.json').read_bytes()), 'unseen_fixture_sha256': ux['sha256'],
                'helper_stdout_sha256_48': h1, 'helper_stdout_sha256_unseen': hU,
                'base48': base, 'baseU': baseU, 'ca_plan_48': plan}
    C.atomic_write(C.WORK / 'prepared_v8.json', json.dumps(prepared, indent=1, sort_keys=True))
    report = {'prepared_at': now, 'frozen_contexts_verified': {'cells': 96, 'arms': list(C.FROZEN_ARMS), 'mismatches': 0},
              'frozen_regraded_equal': n_regraded, 'closure_go_python_nodes_checked': n48 + nU,
              'w_star_48': report48, 'w_star_unseen': reportU, 'ca_dual_reuse_48': reuse, 'unseen': ux['report'],
              'unseen_fixture_sha256': ux['sha256'], 'unseen_generator_sha256': C.sha((C.HERE / 'unseen.py').read_bytes())}
    C.atomic_write(C.WORK / 'prepare_report.json', json.dumps(report, indent=1, sort_keys=True))
    summ = {k: v for k, v in report.items() if k not in ('w_star_48', 'w_star_unseen', 'unseen')}
    summ['ca_dual_reuse_48'] = {k: v for k, v in reuse.items() if k != 'live_cells'} | {'n_live': len(reuse['live_cells'])}
    summ['w_star_readable_in_readable_scenarios'] = sum(v['w_star_readable'] for v in report48.values() if v['regime'] != 'fault')
    summ['unseen_overlap'] = ux['report']['overlap']
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
