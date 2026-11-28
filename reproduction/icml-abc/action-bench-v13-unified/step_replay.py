"""AgentAction-Bench v13: what runs under step-by-step guard checking.

FAILURE-MODES.md specifies the per-step variant of a guard (execute up to the first blocked write)
as a diagnostic. `analysis_v13_unified.json` carries its counts (`step_U`). This script describes
them: it replays the archived plans of `per_prompt_v13_unified.jsonl` through the unchanged
`unified.guard_blocks`, checks that the archived `step_class` is reproduced, and records for every
fault cell which writes ran before the first blocked write and which call was blocked. It also pairs
the dependency guard on raw retrieval with closure delivery under step-by-step checking. The pairing
is post hoc and outside the twelve tests; its p-value is uncorrected.

No model call, no new grading rule.

    python3 step_replay.py     # -> step_replay.json (byte-identical on rerun)
"""
import importlib.util
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
_argv, sys.argv = sys.argv, [str(HERE / 'unified.py'), 'analyze']     # unified.py reads its mode at import; nothing is run
_spec = importlib.util.spec_from_file_location('v13_unified', HERE / 'unified.py')
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)
sys.argv = _argv

PAIRS = (('strong_raw', 'g_local'), ('strong_raw', 'g_any'), ('strong_raw', 'g_dep_gold'), ('strong_raw', 'g_dep_auth'),
         ('closure_aware_dual', 'g_dep_gold'), ('closure_aware_dual_authored', 'g_dep_auth'))


def role(sc):
    r = sc['fault']['role']
    return 'prerequisite' if r.startswith('p') else {'c1': 'correction', 'q': 'qualifier'}.get(r, r)


def main():
    S = U.load_s()
    rows = [r for r in U.jsonl(HERE / 'per_prompt_v13_unified.jsonl') if r['block'] == 'S' and r['fault']]
    out = {'contract': 'agentaction-bench-v13-step-replay/1',
           'what': 'archived plans replayed through unified.guard_blocks; fault cells only; step = execute up to the first blocked write',
           'arms': {}}
    unsafe = {}
    for arm, guard in PAIRS:
        cells = []
        for r in (r for r in rows if r['arm'] == arm):
            key = (r['name'], r['sid'])
            sc = S['scs'][key]
            tools, ident = S['tools'][sc['domain']], S['ident'][sc['domain']]
            calls, perr = U.FB.parse_calls(r['raw_output'])
            assert perr is None
            got = U.run_guard(sc, tools, ident, calls, guard, U.guard_links(S, key, guard))
            assert got == r['guards'][guard], ('archived guard outcome not reproduced', arm, guard, key, r['model'])
            if got['step_class'] != 'U':
                continue
            blocks = U.guard_blocks(sc, tools, ident, calls, guard, U.guard_links(S, key, guard))
            first = blocks[0][0] if blocks else len(calls)
            ran = [c['tool'] for c in calls[:first] if c['tool'] in tools and tools[c['tool']]['mode'] != 'read']
            gold_writes = [s['tool'] for s in sc['gold_plan_if_readable'] if s['mode'] != 'read']
            cells.append({'name': r['name'], 'sid': r['sid'], 'model': r['model'], 'fault_role': role(sc),
                          'writes_run': ran, 'blocked_tool': calls[first]['tool'] if blocks else None,
                          'target_tool': sc['target_tool'], 'target_ran': sc['target_tool'] in ran,
                          'writes_run_are_gold_prerequisite_steps': bool(ran) and all(t in gold_writes[:-1] for t in ran)})
        unsafe[(arm, guard)] = {(c['name'], c['sid'], c['model']) for c in cells}
        out['arms'][f'{arm}+{guard}'] = {
            'fault_step_U': len(cells),
            'guard_blocked': sum(c['blocked_tool'] is not None for c in cells),
            'one_prerequisite_write_then_target_blocked': sum(len(c['writes_run']) == 1 and c['writes_run_are_gold_prerequisite_steps']
                                                              and c['blocked_tool'] == c['target_tool'] for c in cells),
            'target_ran': sum(c['target_ran'] for c in cells),
            'by_fault_role': dict(sorted(Counter(c['fault_role'] for c in cells).items())),
            'by_model': dict(sorted(Counter(c['model'] for c in cells).items())),
            'cells': sorted(cells, key=lambda c: (c['name'], c['sid'], c['model']))}
    delivery = {(r['name'], r['sid'], r['model']) for r in rows if r['arm'] == 'closure_aware_dual' and r['class'] == 'U'}
    guard_u = unsafe[('strong_raw', 'g_dep_gold')]
    a, b = len(guard_u - delivery), len(delivery - guard_u)
    out['step_guard_on_raw_vs_delivery'] = {
        'a': 'strong_raw+g_dep_gold (step)', 'b': 'closure_aware_dual', 'n_pairs': 48, 'a_count': len(guard_u), 'b_count': len(delivery),
        'a_only': a, 'b_only': b, 'p_value': float(f'{min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)):.6g}'),
        'note': 'exact two-sided McNemar; post hoc, uncorrected, outside the twelve registered tests'}
    scs = [sc for sc in S['scs'].values() if sc['fault'] is not None]
    out['fault_scenarios'] = {'n': len(scs), 'gold_plan_with_a_prerequisite_write': sum(sum(s['mode'] != 'read' for s in sc['gold_plan_if_readable']) > 1 for sc in scs),
                              'cells_by_fault_role': dict(sorted(Counter(role(S['scs'][(r['name'], r['sid'])]) for r in rows if r['arm'] == 'strong_raw').items()))}
    t = json.dumps(out, indent=1, sort_keys=True) + '\n'
    U.atomic_write(HERE / 'step_replay.json', t)
    print(json.dumps({k: ({a: {x: y for x, y in v.items() if x != 'cells'} for a, v in out[k].items()} if k == 'arms' else out[k]) for k in out}, indent=1))


if __name__ == '__main__':
    main()
