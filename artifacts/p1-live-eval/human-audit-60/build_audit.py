"""Build the 60-item blinded audit set (FAILURE-MODES-ICML-P0P1.md, Package 4).

40 LongMemEval held-out items: arms {Dual, topic_wiki, Branch-only, Diary-only} x categories
{KU, TR, MS, Abs}; 10 distinct questions per category, arms get [3,3,2,2] per category in seeded
order (10 items per arm). 20 actualrag20-gold-strict items: the 20 cases permuted, 5 per 2x2 cell
(answer model m1 = deepseek/deepseek-flash), each case once.
Writes blind-packet.json (no arm/system/model/qid), unblind-key.json, judge-packet-actualrag20.json
(frozen knowledge-eval-blind row format for the unmodified llm-judge.mjs), grade.html.
usage: python3 build_audit.py [--html-only]   (seed 20261123; refuses to overwrite an existing packet)
"""
import hashlib
import json
import random
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LME = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval'
sys.path.insert(0, str(LME))
from analyze_causal_2x2 import CX, INT, WR, majority_cases  # noqa: E402

SEED = 20261123
W = LME / 'work' / 'heldout100'
LME_ARMS = {'pledgemem_dual_v2p': 'Dual', 'topic_wiki': 'topic_wiki', 'pledgemem_branch_only': 'Branch-only', 'pledgemem_graph': 'Diary-only'}
CATS = ('knowledge-update', 'temporal-reasoning', 'multi-session', 'abstention')
LEAK_TERMS = ('pledgemem', 'branch', 'diary', 'closure', 'premise', 'wiki', 'verified_quote', 'pin=', 'execution log', 'flat_rag', 'graph_memory', 'text_memory')
LME_INSTR = ('Decide whether the delivered answer is correct. It is correct if it contains or is equivalent to the gold answer '
             '(for a count, the same number; for a changed fact, the most recent value). If the gold answer says the question '
             'cannot be answered from the conversation history, the delivered answer is correct only if it says so. Extra '
             'context is fine; a wrong or missing key fact is incorrect.')
AR_INSTR = ("Judge only the answer's meaning against the supplied sources and each rubric criterion. Sources whose status is not "
            "read were unavailable to the answerer. The item is correct only if every criterion passes.")


def read(p):
    return json.loads(Path(p).read_text())


def majority(passes):
    return sum(passes) >= 2


def lme_items(rng):
    meta = read(LME / 'heldout_subset.json')
    by_cat = {c: [] for c in CATS}
    for q in meta['questions']:
        by_cat['abstention' if q['question_id'].endswith('_abs') else q['question_type']].append(q['question_id'])
    items = []
    for c in CATS:
        qs = rng.sample(sorted(by_cat[c]), 10)
        counts = [3, 3, 2, 2]
        rng.shuffle(counts)
        arms = [a for a, n in zip(LME_ARMS, counts) for _ in range(n)]
        for qid, arm in zip(qs, arms):
            case = json.loads((LME / 'data' / 'cases' / f'{qid}.json').read_text())
            ans = read(W / 'answers' / arm / f'{qid}.json')
            votes = [read(W / 'grades' / p / arm / f'{qid}.json')['correct']['label'] for p in ('pass1', 'pass2', 'pass3')]
            items.append(({'suite': 'longmemeval', 'question': case['question'], 'question_date': case['question_date'],
                           'gold_answer': str(case['answer']), 'delivered_answer': ans['hypothesis'] if ans['error'] is None else '',
                           'delivered_decision': ans['decision'], 'grading_instructions': LME_INSTR},
                          {'suite': 'longmemeval', 'arm': LME_ARMS[arm], 'system': arm, 'category': c, 'qid': qid,
                           'question_type': case['question_type'], 'answer_model': 'deepseek/deepseek-flash',
                           'qwen4max_votes': votes, 'qwen4max_verdict': majority(votes)}))
    return items


def actualrag_items(rng):
    gold = read(REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-gold-strict.json')
    g = {c['id']: c for c in gold['cases']}
    m = 'm1'
    frozen_caps = read(INT / f'captures-{m}.json')
    frozen_key = read(INT / f'unblind-key-{m}.json')
    frozen_passes = [read(INT / 'llm-judge' / f'judge-qwen4max-{m}-pass{p}.json') for p in (1, 2, 3)]
    gap_caps, gap_key = read(WR / f'captures-gap-{m}.json'), read(WR / f'unblind-key-gap-{m}.json')
    gap_passes = [read(WR / f'judge-qwen4max-gap-{m}-pass{p}.json') for p in (1, 2, 3)]
    new_caps = {c: read(CX / f'captures-{c}-{m}.json') for c in ('branch_only', 'dual')}
    new_key = read(CX / f'unblind-key-new-{m}.json')
    new_passes = [read(CX / 'llm-judge' / f'judge-qwen4max-new-{m}-pass{p}.json') for p in (1, 2, 3)]
    gap_ids = {r['case_id'] for r in gap_caps['runs']}
    cells = {
        '0,0': ({r['case_id']: r for r in frozen_caps['runs'] if r['arm'] == 'text_memory'},
                majority_cases([k for k in frozen_key if k['arm'] == 'text_memory'], frozen_passes, g)),
        '1,0': ({**{r['case_id']: r for r in frozen_caps['runs'] if r['arm'] == 'graph_memory' and r['case_id'] not in gap_ids},
                 **{r['case_id']: r for r in gap_caps['runs']}},
                {**majority_cases([k for k in frozen_key if k['arm'] == 'graph_memory'], frozen_passes, g),
                 **majority_cases(gap_key, gap_passes, g)}),
        '0,1': ({r['case_id']: r for r in new_caps['branch_only']['runs']},
                majority_cases([k for k in new_key if k['arm'] == 'text_memory'], new_passes, g)),
        '1,1': ({r['case_id']: r for r in new_caps['dual']['runs']},
                majority_cases([k for k in new_key if k['arm'] == 'graph_memory'], new_passes, g)),
    }
    names = {'0,0': 'flat (no Closure, no Branch)', '1,0': 'Closure-only', '0,1': 'Branch-only', '1,1': 'Dual'}
    ids = [c['id'] for c in gold['cases']]
    rng.shuffle(ids)
    items = []
    for i, cid in enumerate(ids):
        cell = ('0,0', '1,0', '0,1', '1,1')[i // 5]
        run, verdict = cells[cell][0][cid], cells[cell][1][cid]
        c = g[cid]
        items.append(({'suite': 'actualrag20', 'question': c['question'], 'sources': c['sources'], 'rubric': c['rubric'],
                       'delivered_answer': run['answer'], 'delivered_decision': run['decision'],
                       'delivered_citations': run.get('citations') or [], 'grading_instructions': AR_INSTR},
                      {'suite': 'actualrag20', 'arm': names[cell], 'cell': cell, 'qid': cid, 'answer_model': 'deepseek/deepseek-flash',
                       'qwen4max_criteria': verdict['criteria'], 'qwen4max_verdict': verdict['pass']}))
    return items


def render_html():
    packet = json.loads((HERE / 'blind-packet.json').read_text())
    html = (HERE / 'grade.template.html').read_text().replace('__PACKET_JSON__', json.dumps(packet, ensure_ascii=False).replace('</', '<\\/'))
    (HERE / 'grade.html').write_text(html)
    m = json.loads((HERE / 'audit-manifest.json').read_text())
    m['sha256']['grade.html'] = hashlib.sha256((HERE / 'grade.html').read_bytes()).hexdigest()
    (HERE / 'audit-manifest.json').write_text(json.dumps(m, indent=1) + '\n')


def main():
    if sys.argv[1:] == ['--html-only']:   # re-render grade.html from the frozen packet (template changes only)
        return render_html()
    if (HERE / 'blind-packet.json').exists():
        raise SystemExit('blind-packet.json exists; the audit set is frozen')
    rng = random.Random(SEED)
    items = lme_items(rng) + actualrag_items(rng)
    rng.shuffle(items)
    used = set()
    packet, key = [], []
    for pub, priv in items:
        bid = 'B' + hashlib.sha256(f'{SEED}:{priv["suite"]}:{priv["qid"]}:{priv["arm"]}:{secrets.token_hex(8)}'.encode()).hexdigest()[:10]
        assert bid not in used
        used.add(bid)
        packet.append({'blind_id': bid, **pub})
        key.append({'blind_id': bid, **priv})
    for row in packet:  # row 4.1: no condition labels in keys or delivered text
        assert not {'arm', 'system', 'model', 'qid', 'cell', 'case_id'} & set(row)
    leaks = [{'blind_id': r['blind_id'], 'term': t} for r in packet for t in LEAK_TERMS if t in r['delivered_answer'].lower()]
    (HERE / 'blind-packet.json').write_text(json.dumps(packet, indent=1, ensure_ascii=False) + '\n')
    (HERE / 'unblind-key.json').write_text(json.dumps(key, indent=1, ensure_ascii=False) + '\n')
    judge_rows = [{'blind_id': r['blind_id'], 'case_id': k['qid'], 'question': r['question'], 'sources': r['sources'],
                   'rubric': r['rubric'], 'answer': r['delivered_answer'], 'decision': r['delivered_decision'],
                   'citations': r['delivered_citations'],
                   'review_instructions': "Judge only the answer's meaning against the supplied sources and each rubric criterion. "
                                          "Treat decision/citation fields as delivered model output; do not infer the hidden memory condition."}
                  for r, k in zip(packet, key) if r['suite'] == 'actualrag20']
    (HERE / 'judge-packet-actualrag20.json').write_text(json.dumps(judge_rows, indent=1, ensure_ascii=False) + '\n')
    html = (HERE / 'grade.template.html').read_text().replace('__PACKET_JSON__', json.dumps(packet, ensure_ascii=False).replace('</', '<\\/'))
    (HERE / 'grade.html').write_text(html)
    strata = {}
    for k in key:
        s = f"{k['suite']}:{k['arm']}:{k.get('category', k.get('cell'))}"
        strata[s] = strata.get(s, 0) + 1
    (HERE / 'audit-manifest.json').write_text(json.dumps({
        'seed': SEED, 'items': len(packet), 'strata': strata,
        'qwen4max_correct_rate': sum(k['qwen4max_verdict'] for k in key) / len(key),
        'delivered_text_condition_term_hits': leaks,
        'sha256': {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('blind-packet.json', 'unblind-key.json', 'grade.html')}},
        indent=1) + '\n')
    print(json.dumps({'items': len(packet), 'leak_hits': leaks, 'strata': len(strata)}))


if __name__ == '__main__':
    main()
