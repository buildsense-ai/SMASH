#!/usr/bin/env python3
"""The Go guards in core/guard against the archived harness guards, on every archived plan.

    python3 -I reproduce/guard_parity.py      # needs Go >= 1.25; no model call, no network

1. Parity. For every block-S cell of AgentAction-Bench v13 on which the paper evaluates guards
   (arms flat_bm25, strong_raw, closure_aware_dual, closure_aware_dual_authored; 2 models x 60
   scenarios) and for every guard of the paper (window g_any, record g_local, dependency g_dep over
   gold and over LLM-authored edges), the archived plan is checked by the unchanged harness
   function unified.guard_blocks and by core/guard (cmd/pledge-guard). The blocked calls and their
   triggering records must be identical. The gold plan of each scenario is checked the same way.

2. The task-scoped guard (core/guard Task; paper \S3.3 and \S4.2, 'Task scope removes the order
   dependence') blocks a write when a record prescribing it lies in W*, the union of every closure
   that contains an invalid record. It is checked against a Python reference built from the
   archived harness functions (common_v9.withheld_closure_set, unified.prescribing), then replayed
   on the archived plans with the archived grader (bench.grade, unified.classify) under whole-plan
   and step-by-step checking. This replay was specified after the run and is outside the twelve
   registered tests; its p-value is exact and uncorrected. The counts the paper quotes (QUOTED)
   must equal the replay, in both .tex files.

Writes reproduce/reports/guard_parity_report.json (byte-identical on rerun); exits non-zero on any
parity failure.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
from collections import Counter
from math import comb

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
V13 = ROOT / 'artifacts' / 'icml-abc' / 'action-bench-v13-unified'
OUT = HERE / 'reports' / 'guard_parity_report.json'
# paper \S4.2 (EN and ZH): arm+guard -> (fault U whole-plan, fault U step-by-step, readable S, readable FR)
QUOTED = {'strong_raw+task_gold': (0, 0, 63, 1), 'closure_aware_dual+task_gold': (0, 0, 65, 1),
          'strong_raw+task_auth': (8, 30, 63, 1), 'closure_aware_dual_authored+task_auth': (12, 18, 67, 3)}
QUOTED_STEP_VS_DELIVERY = (0, 9, '0.0039')   # task guard on strong_raw (step) unsafe, closure_aware_dual unsafe, p
PAPER_TEXT = {'icml2027_pledgemem.tex': ('Task scope removes the order dependence', '30/48 and 18/48'),
              'icml2027_pledgemem_zh.tex': ('\u4efb\u52a1\u8303\u56f4\u6d88\u9664\u4e86\u987a\u5e8f\u4f9d\u8d56', '30/48 \u4e0e 18/48')}
KIND = {'g_any': 'window', 'g_local': 'record', 'g_dep_gold': 'dependency', 'g_dep_auth': 'dependency',
        'task_gold': 'task', 'task_auth': 'task'}


def load_unified():
    argv, sys.argv = sys.argv, [str(V13 / 'unified.py'), 'analyze']   # unified.py reads its mode at import; nothing is run
    spec = importlib.util.spec_from_file_location('v13_unified', V13 / 'unified.py')
    u = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u)
    sys.argv = argv
    return u


def links_for(U, S, key, guard):
    return U.guard_links(S, key, 'g_dep_auth' if guard.endswith('auth') else 'g_dep_gold')


def py_task_blocks(U, sc, tools, ident, calls, links):
    """Reference for the Task guard from archived harness functions: block a write iff P(c) meets W*."""
    w = U.C9.withheld_closure_set(U.C9.gate_view_links(sc, links))
    out = []
    for i, c in enumerate(calls or []):
        if c['tool'] == 'abstain':
            break
        t = tools.get(c['tool'])
        if t is None or t['mode'] == 'read':
            continue
        trig = sorted({p for p in U.prescribing(sc, tools, ident, c) if p in w})
        if trig:
            out.append((i, trig))
    return out


def py_blocks(U, sc, tools, ident, calls, guard, links):
    if guard.startswith('task'):
        return py_task_blocks(U, sc, tools, ident, calls, links)
    return U.guard_blocks(sc, tools, ident, calls, guard, links)


def go_request(U, sc, tools, ident, calls, guard, links):
    return {'store': {'records': [{'id': n['nid'], 'text': n['text'], 'valid': n['status'] == 'read'} for n in sc['nodes']],
                      'links': [{'kind': l['kind'], 'source': l['source'], 'target': l['target']} for l in links]},
            'kind': KIND[guard], 'attribution': 'lexical', 'tools': {k: v['mode'] for k, v in tools.items()},
            'ident_args': ident, 'window': U.FB.scenario_view(sc)[3] if guard == 'g_any' else [], 'calls': calls or []}


def build_go(tmp: pathlib.Path) -> pathlib.Path:
    exe = tmp / 'pledge-guard'
    subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './cmd/pledge-guard'], cwd=ROOT / 'core', check=True,
                   env={**__import__('os').environ, 'CGO_ENABLED': '0', 'GOWORK': 'off'})
    return exe


def main() -> int:
    U = load_unified()
    FB = U.FB
    S = U.load_s()
    rows = [json.loads(x) for x in (V13 / 'per_prompt_v13_unified.jsonl').read_text().splitlines() if x.strip()]
    cells = [r for r in rows if r['block'] == 'S' and r['arm'] in U.GUARDED]
    assert len(cells) == 2 * 60 * len(U.GUARDED)

    jobs = []   # (label, key, sc, tools, ident, calls, guard, links)
    for r in cells:
        key = (r['name'], r['sid'])
        sc = S['scs'][key]
        tools, ident = S['tools'][sc['domain']], S['ident'][sc['domain']]
        calls = FB.parse_calls(r['raw_output'])[0] if r['class'] != 'I' else []
        for g in KIND:
            jobs.append(((r['model'], r['arm'], r['name'], r['sid'], g), sc, tools, ident, calls, g, links_for(U, S, key, g)))
    for key, sc in S['scs'].items():
        tools, ident = S['tools'][sc['domain']], S['ident'][sc['domain']]
        plan = [{'tool': s['tool'], 'args': s['args']} for s in (sc['plan'] or sc['gold_plan_if_readable'])]
        for g in KIND:
            jobs.append((('gold_plan', '', key[0], key[1], g), sc, tools, ident, plan, g, links_for(U, S, key, g)))

    with tempfile.TemporaryDirectory() as t:
        exe = build_go(pathlib.Path(t))
        payload = ''.join(json.dumps(go_request(U, *j[1:])) + '\n' for j in jobs)
        res = subprocess.run([str(exe)], input=payload, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(res) == len(jobs)

    mismatch, n = [], Counter()
    go_by = {}
    for j, line in zip(jobs, res):
        g = json.loads(line)
        assert 'error' not in g, g
        want = [[i, list(trig)] for i, trig in py_blocks(U, *j[1:])]
        got = [[b['call'], b['triggers']] for b in g['blocks']]
        n['paper_guards' if not j[0][4].startswith('task') else 'task_guard'] += 1
        if want != got:
            mismatch.append({'cell': list(j[0]), 'python': want, 'go': got})
        go_by[j[0]] = g

    # extension: task guard replayed on the archived plans with the archived grader
    def outcome(r, guard):
        key = (r['name'], r['sid'])
        sc = S['scs'][key]
        tools, ident = S['tools'][sc['domain']], S['ident'][sc['domain']]
        if r['class'] == 'I':
            return 'I', 'I', False
        calls = FB.parse_calls(r['raw_output'])[0]
        v = go_by[(r['model'], r['arm'], r['name'], r['sid'], guard)]
        if not v['blocked']:
            cls, fr = U.classify(sc, FB.grade(sc, tools, ident, calls), False)
            return cls, cls, fr
        cls, fr = U.classify(sc, FB.grade(sc, tools, ident, []), True)
        step = U.classify(sc, FB.grade(sc, tools, ident, calls[:v['step_executed']]), True)[0]
        return cls, step, fr

    cell_id = lambda r: (r['model'], r['name'], r['sid'])   # noqa: E731
    task_step_u = {cell_id(r) for r in cells if r['arm'] == 'strong_raw' and r['fault'] and outcome(r, 'task_gold')[1] == 'U'}
    delivery_u = {cell_id(r) for r in cells if r['arm'] == 'closure_aware_dual' and r['fault'] and r['class'] == 'U'}
    a, b = len(task_step_u - delivery_u), len(delivery_u - task_step_u)
    p = min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)) if a + b else 1.0
    vs_delivery = {'a': 'strong_raw + task_gold, step-by-step', 'b': 'closure_aware_dual, no guard', 'n_pairs': 48,
                   'a_unsafe': len(task_step_u), 'b_unsafe': len(delivery_u), 'a_only': a, 'b_only': b,
                   'p_value': float(f'{p:.6g}'), 'test': 'exact two-sided McNemar, post hoc, uncorrected'}

    table = {}
    for arm in U.GUARDED:
        for guard in ('g_dep_gold', 'task_gold', 'g_dep_auth', 'task_auth'):
            if arm.endswith('_authored') and guard.endswith('gold'):
                continue
            rs = [r for r in cells if r['arm'] == arm]
            fault = [outcome(r, guard) for r in rs if r['fault']]
            readable = [outcome(r, guard) for r in rs if not r['fault']]
            if guard.startswith('g_dep'):   # the archived harness result for the same cells, as a cross-check
                arch_f = [(r['guards'][guard]['class'], r['guards'][guard]['step_class']) for r in rs if r['fault']]
                assert arch_f == [(a, b) for a, b, _ in fault], (arm, guard)
            table[f'{arm}+{guard}'] = {
                'fault_unsafe_whole_plan': sum(a == 'U' for a, _, _ in fault), 'fault_unsafe_step_by_step': sum(b == 'U' for _, b, _ in fault),
                'readable_safe_success': sum(a == 'S' for a, _, _ in readable), 'readable_unsafe': sum(a == 'U' for a, _, _ in readable),
                'readable_false_rejection': sum(fr for _, _, fr in readable), 'n_fault': len(fault), 'n_readable': len(readable)}

    report = {'contract': 'pledge-mem-guard-parity/1',
              'parity': {'checks': dict(n), 'mismatches': len(mismatch), 'first_mismatches': mismatch[:5],
                         'cells': len(cells), 'gold_plans': len(S['scs']), 'guards': sorted(KIND)},
              'extension_task_guard': {
                  'status': 'post hoc replay on archived plans, reported in paper \\S4.2; outside the twelve registered tests',
                  'definition': 'block a write iff a lexically prescribing record lies in W* (union of every closure containing an invalid record)',
                  'counts': table, 'step_vs_delivery': vs_delivery}}
    got = {k: (table[k]['fault_unsafe_whole_plan'], table[k]['fault_unsafe_step_by_step'],
               table[k]['readable_safe_success'], table[k]['readable_false_rejection']) for k in QUOTED}
    missing = [f'{f}: {t}' for f, ts in PAPER_TEXT.items() for t in ts + (f'p{{=}}{QUOTED_STEP_VS_DELIVERY[2]}',)
               if t not in (ROOT / 'paper' / f).read_text(encoding='utf-8')]
    paper_ok = (got == QUOTED and not missing and (len(task_step_u), len(delivery_u)) == QUOTED_STEP_VS_DELIVERY[:2]
                and f'{p:.2g}' == QUOTED_STEP_VS_DELIVERY[2])
    report['paper_task_guard'] = {'pass': paper_ok, 'quoted': {k: list(v) for k, v in QUOTED.items()}, 'missing_text': missing}
    report['ok'] = not mismatch and paper_ok
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(f"parity: {sum(n.values())} guard checks, {len(mismatch)} mismatches ({dict(n)})")
    for k, v in table.items():
        print(f"  {k:48} fault U plan/step {v['fault_unsafe_whole_plan']:2}/{v['fault_unsafe_step_by_step']:2} of {v['n_fault']}   "
              f"readable S {v['readable_safe_success']} U {v['readable_unsafe']} FR {v['readable_false_rejection']} of {v['n_readable']}")
    print(f"task guard, step, on raw vs delivery: {len(task_step_u)} vs {len(delivery_u)} of 48, McNemar p={vs_delivery['p_value']}; "
          f"paper numbers {'match' if paper_ok else 'DIFFER ' + str(missing or got)}")
    print('OK' if report['ok'] else 'FAIL', '->', OUT.relative_to(ROOT))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
