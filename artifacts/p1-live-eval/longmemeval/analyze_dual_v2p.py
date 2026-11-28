"""analysis_dual_v2p.json: pledgemem_dual_v2p (Premise-Match Gate) vs pledgemem_dual_v2 & all frozen arms on 52Q."""
import hashlib
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

from common import CONTEXT_BYTES, HERE, load_case, subset_ids
from dual_branch import build_rounds, plain
from grade import QUALIFIER_RE

V2P = 'pledgemem_dual_v2p'
WORK = Path(os.environ.get('LME_WORK', HERE / 'work' / 'dual_v2p'))
ROOTS = {s: HERE / 'work' / 'run' for s in ('no_memory', 'flat_rag', 'topic_wiki', 'mem0', 'pledgemem_graph')}
ROOTS['pledgemem_dual'] = HERE / 'work' / 'dual'
ROOTS['pledgemem_dual_v2'] = HERE / 'work' / 'dual_v2'
ROOTS[V2P] = WORK
BASELINES = ('pledgemem_dual_v2', 'pledgemem_dual', 'topic_wiki', 'mem0', 'flat_rag', 'pledgemem_graph', 'no_memory')


def mcnemar(a, b):
    win = sum(1 for x, y in zip(a, b) if x and not y)
    loss = sum(1 for x, y in zip(a, b) if y and not x)
    n = win + loss
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** n)
    return {'win': win, 'loss': loss, 'discordant': n, 'p_value': p}


def rate(k, n):
    return {'k': k, 'n': n, 'rate': round(k / n, 4) if n else None}


def category(qid, case):
    if qid.endswith('_abs'):
        return 'abstention'
    return case['question_type'].replace('-', '_')


def grades(system, qid):
    return [json.loads((ROOTS[system] / 'grades' / p / system / f'{qid}.json').read_text()) for p in ('pass1', 'pass2', 'pass3')]


def tree_manifest():
    return subprocess.run(
        "find work/run work/dual work/dual_v2 -type f -print0 | sort -z | xargs -0 shasum -a 256",
        shell=True, cwd=HERE, capture_output=True, text=True, check=True,
    ).stdout


def main():
    qids = subset_ids()
    cases = {q: load_case(q) for q in qids}
    out = {
        'contract': 'pledgemem-p1-longmemeval-dual-v2p-analysis/1',
        'questions': len(qids),
        'budget_bytes': CONTEXT_BYTES,
        'base_model': 'deepseek/deepseek-flash',
        'embed_model': 'openrouter/qwen/qwen3-embedding-8b',
        'judge_model': 'openrouter/qwen/qwen4-max',
        'judge_passes': 3,
        'systems': {},
        'checks': {},
    }
    correct = {}
    for s in ROOTS:
        row = {}
        cats, flips, quals, abstain, errors = {}, 0, [], 0, 0
        for q in qids:
            g = grades(s, q)
            votes = [x['correct']['label'] for x in g]
            row[q] = sum(votes) >= 2
            flips += len(set(votes)) > 1
            cats.setdefault(category(q, cases[q]), []).append(row[q])
            if not q.endswith('_abs') and QUALIFIER_RE.search(str(cases[q]['answer'])):
                quals.append(sum(x['qualifier']['label'] for x in g) >= 2)
            a = json.loads((ROOTS[s] / 'answers' / s / f'{q}.json').read_text())
            abstain += a['decision'] == 'abstain'
            errors += a['error'] is not None or a['parse_error'] is not None
        correct[s] = row
        out['systems'][s] = {
            'all': rate(sum(row.values()), len(qids)),
            **{c: rate(sum(v), len(v)) for c, v in sorted(cats.items())},
            'qualifier': rate(sum(quals), len(quals)),
            'abstain_decisions': abstain,
            'answer_errors': errors,
            'judge_3pass_flips': flips,
        }

    # Verify frozen arms reproduce analysis_dual_v2.json exactly
    frozen = json.loads((HERE / 'analysis_dual_v2.json').read_text())
    mismatch = []
    for s in ROOTS:
        if s == V2P:
            continue
        for k in ('all', 'knowledge_update', 'temporal_reasoning', 'abstention', 'qualifier'):
            if out['systems'][s][k]['k'] != frozen['systems'][s][k]['k']:
                mismatch.append(f'{s}.{k}')
    out['checks']['frozen_arms_reproduce_analysis_dual_v2'] = {'ok': not mismatch, 'mismatch': mismatch}
    assert not mismatch, mismatch

    out['mcnemar_dual_v2p'] = {
        f'{V2P}_vs_{b}': mcnemar([correct[V2P][q] for q in qids], [correct[b][q] for q in qids])
        for b in BASELINES
    }
    out['per_question_vs_pledgemem_dual_v2'] = {
        'gained': sorted(q for q in qids if correct[V2P][q] and not correct['pledgemem_dual_v2'][q]),
        'lost': sorted(q for q in qids if correct['pledgemem_dual_v2'][q] and not correct[V2P][q]),
    }
    out['per_question_vs_pledgemem_dual'] = {
        'gained': sorted(q for q in qids if correct[V2P][q] and not correct['pledgemem_dual'][q]),
        'lost': sorted(q for q in qids if correct['pledgemem_dual'][q] and not correct[V2P][q]),
    }

    ctx = {q: json.loads((WORK / 'contexts' / V2P / f'{q}.json').read_text()) for q in qids}
    unverified, header_missing = [], []
    mode_counts = {}
    mismatch_qids = []
    for q in qids:
        m = ctx[q]['branch_mode']
        mode_counts[m] = mode_counts.get(m, 0) + 1
        if m == 'premise_mismatch':
            mismatch_qids.append(q)
        chunks = {r['pin']: r['text'] for r in build_rounds(cases[q])}
        for item in ctx[q]['branch_items']:
            src = chunks.get(item['pin'])
            if src is None or item['body'] not in src or plain(item['quote']) not in plain(item['body']) or item['body'] not in ctx[q]['context']:
                unverified.append(f"{q}:{item['pin']}")
            if f"| pin={item['pin']} | verified_quote=" not in ctx[q]['context']:
                header_missing.append(f"{q}:{item['pin']}")

    def stats(xs):
        return {'min': min(xs), 'median': statistics.median(xs), 'mean': round(statistics.mean(xs), 1), 'max': max(xs)}

    out['context'] = {
        'max_context_bytes': max(c['context_bytes'] for c in ctx.values()),
        'over_budget': [q for q in qids if len(ctx[q]['context'].encode()) > CONTEXT_BYTES],
        'gate_rejected_total': sum(c['branch_gate_rejected'] for c in ctx.values()),
        'unverified_injections': unverified,
        'items_missing_session_header': header_missing,
        'branch_parse_errors': [q for q in qids if ctx[q]['branch_parse_error']],
        'branch_modes': mode_counts,
        'premise_mismatch_qids': sorted(mismatch_qids),
        'branch_delivered': stats([c['branch_delivered_count'] for c in ctx.values()]),
        'branch_bytes': stats([c['branch_bytes'] for c in ctx.values()]),
        'diary_bytes': stats([c['diary_bytes'] for c in ctx.values()]),
    }

    rows = [json.loads(line) for line in (WORK / 'ledger.jsonl').read_text().splitlines() if line.strip()]
    last, nonok = {}, {}
    for r in rows:
        last[(r['qid'], r['stage'])] = r['status']
        if r['status'] != 200:
            nonok[str(r['status'])] = nonok.get(str(r['status']), 0) + 1
    final_bad = sorted(f'{q}/{s}={st}' for (q, s), st in last.items() if st != 200)
    tok = lambda stage: sum((r.get('usage') or {}).get('prompt_tokens', 0) or 0 for r in rows if r['stage'] == stage)
    out['ledger'] = {
        'rows': len(rows),
        'non_200_attempts': nonok,
        'final_non_200': final_bad,
        'billing_or_auth_errors': sum(nonok.get(c, 0) for c in ('401', '402', '403')),
        'prompt_tokens': {st: tok(st) for st in ('branch_select', 'answer')},
    }
    assert not final_bad and not out['ledger']['billing_or_auth_errors'], out['ledger']

    before = (WORK / 'frozen-before.sha256').read_text()
    after = tree_manifest()
    out['checks']['frozen_trees_unchanged'] = {
        'files': before.count('\n'),
        'before_sha256': hashlib.sha256(before.encode()).hexdigest(),
        'after_sha256': hashlib.sha256(after.encode()).hexdigest(),
        'ok': before == after,
    }
    assert before == after, 'work/run, work/dual, or work/dual_v2 changed'
    out['checks']['abstention_12_of_12'] = out['systems'][V2P]['abstention']['k'] == 12 and out['systems'][V2P]['abstention']['n'] == 12

    (HERE / 'analysis_dual_v2p.json').write_text(json.dumps(out, indent=2) + '\n')
    s = out['systems'][V2P]
    print(json.dumps({
        'all': s['all'], 'ku': s['knowledge_update'], 'tr': s['temporal_reasoning'],
        'abs': s['abstention'], 'qual': s['qualifier'],
        'modes': mode_counts, 'premise_mismatch_qids': sorted(mismatch_qids),
        'vs_v2': out['per_question_vs_pledgemem_dual_v2'],
        'vs_v1': out['per_question_vs_pledgemem_dual'],
        'mcnemar': {k: (v['win'], v['loss'], round(v['p_value'], 5)) for k, v in out['mcnemar_dual_v2p'].items()},
    }, indent=2))


if __name__ == '__main__':
    main()
