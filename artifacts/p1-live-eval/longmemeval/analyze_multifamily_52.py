"""analysis_multifamily_52.json: the 5 frozen 16,384 B context sets answered by three base-model
families (FAILURE-MODES-ICML-P0P1.md, Package 2). DeepSeek = frozen answers/grades; GLM and Gemini =
work/multifamily_52/<family>/ (answer_family.py over the unmodified answer.py, unmodified grade.py).
"""
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from analyze_causal_2x2 import FROZEN_TREES, PINNED, mcnemar, rate
from common import HERE, load_case, subset_ids
from grade import QUALIFIER_RE

MF = HERE / 'work' / 'multifamily_52'
ARMS = ('flat_rag', 'topic_wiki', 'pledgemem_graph', 'pledgemem_branch_only', 'pledgemem_dual_v2p')
DUAL = 'pledgemem_dual_v2p'
SRC = {'flat_rag': 'run', 'topic_wiki': 'run', 'pledgemem_graph': 'run', 'pledgemem_branch_only': 'branch_only_52', DUAL: 'dual_v2p'}
FAMILIES = {
    'deepseek': {'model': 'deepseek/deepseek-flash', 'roots': {a: HERE / 'work' / SRC[a] for a in ARMS}, 'ledgers': None},
    'glm': {'model': 'auto/glm-5.3', 'roots': {a: MF / 'glm-5.3' for a in ARMS}, 'ledgers': MF / 'glm-5.3' / 'ledger.jsonl'},
    'gemini': {'model': 'auto/gemini-3.5-flash', 'roots': {a: MF / 'gemini-3.5-flash' for a in ARMS},
               'ledgers': MF / 'gemini-3.5-flash' / 'ledger.jsonl'},
}


def read(p):
    return json.loads(Path(p).read_text())


def ledger_audit(path, model):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    last = {}
    for r in rows:
        last[(r['system'], r['qid'], r['stage'])] = r['status']
    answer_rows = [r for r in rows if r['stage'] == 'answer' and r['status'] == 200]
    return {
        'rows': len(rows),
        'non_200_attempts': dict(Counter(str(r['status']) for r in rows if r['status'] != 200)),
        'final_non_200': sorted('/'.join(k) for k, v in last.items() if v != 200),
        'auth_errors': sum(r['status'] in (401, 403) for r in rows),
        # OpenRouter 402 "in_flight_budget_exhausted" is a concurrency cap, not an empty balance: every such
        # (system, qid, stage) was recomputed to 200 (final_non_200 == []) and no grade file is written on failure.
        'transient_402_recomputed': {'attempts': sum(r['status'] == 402 for r in rows),
                                     'models': dict(Counter(r['model'] for r in rows if r['status'] == 402)),
                                     'window_utc_s': [min((r['ts'] for r in rows if r['status'] == 402), default=None),
                                                      max((r['ts'] for r in rows if r['status'] == 402), default=None)],
                                     'unresolved': sum(1 for k, v in last.items() if v == 402)},
        'answer_requested_model': dict(Counter(r['model'] for r in answer_rows)),
        'answer_concrete_upstream': dict(Counter(f"{r.get('route_provider')}:{r.get('route_model')}" for r in answer_rows)),
        'judge_concrete_upstream': dict(Counter(f"{r.get('route_provider')}:{r.get('route_model')}" for r in rows
                                                if r['system'] == 'judge' and r['status'] == 200)),
        'answer_tokens': {'prompt': sum((r.get('usage') or {}).get('prompt_tokens', 0) or 0 for r in answer_rows),
                          'completion': sum((r.get('usage') or {}).get('completion_tokens', 0) or 0 for r in answer_rows)},
    }


def main():
    for f, h in PINNED.items():
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f'{f} changed'
    qids = subset_ids()
    cases = {q: load_case(q) for q in qids}
    cat = {q: 'abstention' if q.endswith('_abs') else cases[q]['question_type'].replace('-', '_') for q in qids}
    qual_q = [q for q in qids if not q.endswith('_abs') and QUALIFIER_RE.search(str(cases[q]['answer']))]
    copy_bad = [f'{a}/{q}' for a in ARMS for q in qids
                if (MF / 'contexts' / a / f'{q}.json').read_bytes() != (HERE / 'work' / SRC[a] / 'contexts' / a / f'{q}.json').read_bytes()]
    assert not copy_bad, copy_bad
    out = {'contract': 'pledgemem-icml-multifamily-52/1', 'preregistration': 'FAILURE-MODES-ICML-P0P1.md (ea0ed00), Package 2',
           'questions': len(qids), 'budget_bytes': 16384, 'judge_model': 'openrouter/qwen/qwen4-max', 'judge_passes': 3,
           'families': {}, 'checks': {'context_copies_byte_identical': {'files': len(ARMS) * len(qids), 'mismatch': copy_bad}}}
    pooled = {a: [] for a in ARMS}
    for fam, spec in FAMILIES.items():
        correct, arms = {}, {}
        for a in ARMS:
            root = spec['roots'][a]
            g = {q: [read(root / 'grades' / p / a / f'{q}.json') for p in ('pass1', 'pass2', 'pass3')] for q in qids}
            ans = {q: read(root / 'answers' / a / f'{q}.json') for q in qids}
            assert all(x['model'] == spec['model'] for x in ans.values()), (fam, a)
            correct[a] = [sum(x['correct']['label'] for x in g[q]) >= 2 for q in qids]
            pooled[a] += correct[a]
            row = dict(zip(qids, correct[a]))
            arms[a] = {'all': rate(correct[a]),
                       **{k: rate(row[q] for q in qids if cat[q] == k) for k in ('knowledge_update', 'temporal_reasoning', 'abstention')},
                       'qualifier': rate(sum(x['qualifier']['label'] for x in g[q]) >= 2 for q in qual_q),
                       'parse_errors': sum(x['parse_error'] is not None for x in ans.values()),
                       'call_errors': sum(x['error'] is not None for x in ans.values()),
                       'abstain_decisions': sum(x['decision'] == 'abstain' for x in ans.values()),
                       'judge_3pass_flips': sum(len({x['correct']['label'] for x in g[q]}) > 1 for q in qids)}
        fam_out = {'answer_model': spec['model'], 'arms': arms,
                   'mcnemar_dual_vs': {b: mcnemar(correct[DUAL], correct[b]) for b in ARMS if b != DUAL}}
        if spec['ledgers']:
            fam_out['ledger'] = ledger_audit(spec['ledgers'], spec['model'])
            assert not fam_out['ledger']['final_non_200'] and not fam_out['ledger']['auth_errors'], fam_out['ledger']
            assert not fam_out['ledger']['transient_402_recomputed']['unresolved']
        else:
            fam_out['ledger'] = 'frozen DeepSeek answers/grades (work/run, work/dual_v2p) + Package 1 branch_only_52 ledger'
        out['families'][fam] = fam_out
    out['pooled_3_families'] = {
        'note': '52 questions x 3 answer families, model-stratified items, not independent questions',
        'arms': {a: rate(pooled[a]) for a in ARMS},
        'mcnemar_dual_vs': {b: mcnemar(pooled[DUAL], pooled[b]) for b in ARMS if b != DUAL}}
    out['rank_of_dual'] = {fam: {'rank': 1 + sum(v['arms'][a]['all']['k'] > v['arms'][DUAL]['all']['k'] for a in ARMS),
                                 'tied_with': [a for a in ARMS if a != DUAL and v['arms'][a]['all']['k'] == v['arms'][DUAL]['all']['k']]}
                           for fam, v in out['families'].items()}
    before = (HERE / 'work' / 'icml-frozen-before.sha256').read_text()
    after = subprocess.run(f'find {FROZEN_TREES} -type f -print0 | sort -z | xargs -0 shasum -a 256',
                           shell=True, cwd=HERE, capture_output=True, text=True, check=True).stdout
    assert before == after, 'frozen tree changed'
    out['checks']['frozen_trees_unchanged'] = {'files': before.count('\n'), 'sha256': hashlib.sha256(after.encode()).hexdigest(), 'ok': True}
    out['checks']['pinned_file_sha256'] = PINNED
    (HERE / 'analysis_multifamily_52.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({fam: {a: (v['arms'][a]['all']['k'], v['arms'][a]['knowledge_update']['k'], v['arms'][a]['temporal_reasoning']['k'],
                                v['arms'][a]['abstention']['k'], v['arms'][a]['qualifier']['k'], v['arms'][a]['parse_errors']) for a in ARMS}
                      | {'mcnemar': {b: (m['win'], m['loss'], m['p_value']) for b, m in v['mcnemar_dual_vs'].items()}}
                      for fam, v in out['families'].items()} | {'pooled': out['pooled_3_families']['mcnemar_dual_vs']}, indent=1))


if __name__ == '__main__':
    main()
