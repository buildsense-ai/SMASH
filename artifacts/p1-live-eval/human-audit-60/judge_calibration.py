"""Second LLM judge family on the 60 blinded items + agreement with qwen4-max (Package 4).

LongMemEval items: the upstream get_anscheck_prompt (grade.py's verbatim extraction) and yes-rule,
3 passes, majority. actualrag20 items: the unmodified llm-judge.mjs over judge-packet-actualrag20.json,
3 passes, per-criterion majority, item correct iff every criterion passes. Inputs are built only from
blind-packet.json (+ question_type / abstention flag, which the upstream prompt requires).
usage: LME_PROXY=http://127.0.0.1:3493 python3 judge_calibration.py [run|analyze]
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LME = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval'
sys.path.insert(0, str(LME))
sys.path.insert(0, str(HERE))
from common import chat  # noqa: E402
from grade import get_anscheck_prompt  # noqa: E402
from score_human import kappa_stats  # noqa: E402

JUDGE2 = os.environ.get('JUDGE2_MODEL', 'claude/claude-sonnet-5-5')   # pre-registered (FAILURE-MODES Package 4)
OUT = HERE / 'work' / 'judge2'
PROXY = os.environ.get('LME_PROXY', 'http://127.0.0.1:3493')


def read(p):
    return json.loads(Path(p).read_text())


def lme_prompt(item, k):
    return get_anscheck_prompt(k['question_type'], item['question'], item['gold_answer'], item['delivered_answer'],
                               abstention=k['qid'].endswith('_abs'))


def run():
    packet, key = read(HERE / 'blind-packet.json'), {k['blind_id']: k for k in read(HERE / 'unblind-key.json')}
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(p, it) for p in ('pass1', 'pass2', 'pass3') for it in packet if it['suite'] == 'longmemeval'
            and not (OUT / 'lme' / p / f"{it['blind_id']}.json").exists()]

    def one(job):
        p, it = job
        prompt = lme_prompt(it, key[it['blind_id']])
        raw, usage = chat('judge2', it['blind_id'], p, [{'role': 'user', 'content': prompt}], 512, json_mode=False, model=JUDGE2)
        d = OUT / 'lme' / p
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{it['blind_id']}.json").write_text(json.dumps({
            'blind_id': it['blind_id'], 'pass': p, 'judge_model': JUDGE2, 'label': 'yes' in raw.strip().lower(), 'raw': raw.strip()[:400],
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'usage': usage}, indent=1))
        return p, it['blind_id']
    with ThreadPoolExecutor(5) as ex:
        for r in ex.map(one, jobs):
            print(json.dumps(['lme', *r]), flush=True)
    for p in ('pass1', 'pass2', 'pass3'):
        out = OUT / f'judge2-actualrag20-{p}.json'
        if not out.exists():
            subprocess.run(['node', str(REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'internal' / 'scripts' / 'llm-judge.mjs'),
                            str(HERE / 'judge-packet-actualrag20.json'), f'{PROXY}/t/judge2/actualrag20/{p}/v1', JUDGE2, p, str(out)],
                           check=True, env={**os.environ, 'PLEDGEMEM_EVAL_PROVIDER_KEY': 'proxy-injected'})


def analyze():
    packet = {it['blind_id']: it for it in read(HERE / 'blind-packet.json')}
    key = {k['blind_id']: k for k in read(HERE / 'unblind-key.json')}
    ar = [read(OUT / f'judge2-actualrag20-{p}.json') for p in ('pass1', 'pass2', 'pass3')]
    j2, detail, crit_pairs = {}, {}, []
    for bid, k in key.items():
        if k['suite'] == 'longmemeval':
            g = [read(OUT / 'lme' / p / f'{bid}.json') for p in ('pass1', 'pass2', 'pass3')]
            votes = [x['label'] for x in g]
            j2[bid] = sum(votes) >= 2
            detail[bid] = {'judge2_votes': votes, 'judge2_raw': g[0]['raw'][:200]}
        else:
            rows = [next(i for i in p['items'] if i['blind_id'] == bid) for p in ar]
            assert all(r['error'] is None for r in rows), (bid, [r['error'] for r in rows])
            crit = {c: sum(r['criteria'][c] for r in rows) >= 2 for c in packet[bid]['rubric']}
            j2[bid] = all(crit.values())
            crit_pairs += [(crit[c], k['qwen4max_criteria'][c]) for c in crit]
            detail[bid] = {'judge2_criteria': crit, 'judge2_rationale': rows[0]['rationale'][:300]}
    pairs = lambda f: [(j2[b], key[b]['qwen4max_verdict']) for b in key if f(key[b])]
    ledger = [json.loads(l) for l in (HERE / 'work' / 'ledger.jsonl').read_text().splitlines() if l.strip()]
    judged = [r for r in ledger if r['system'] == 'judge2']
    last = {}
    for r in judged:
        last[(r['qid'], r['stage'])] = r['status']
    report = {
        'contract': 'pledgemem-icml-judge-calibration-60/1',
        'preregistration': 'FAILURE-MODES-ICML-P0P1.md (ea0ed00), Package 4',
        'reference_judge': 'openrouter/qwen/qwen4-max (majority of 3)', 'second_judge': JUDGE2,
        'second_judge_substitution': None if JUDGE2 == 'claude/claude-sonnet-5-5' else f'{JUDGE2} used instead of the pre-registered claude/claude-sonnet-5-5',
        'second_judge_concrete_upstream': sorted({f"{r.get('route_provider')}:{r.get('route_model')}" for r in judged if r['status'] == 200}),
        'items': len(key), 'human_labels': 'none collected; blind-packet.json + grade.html + score_human.py are ready for a human rater',
        'overall': kappa_stats(pairs(lambda k: True)),
        'by_suite': {s: kappa_stats(pairs(lambda k, s=s: k['suite'] == s)) for s in ('longmemeval', 'actualrag20')},
        'by_arm': {a: kappa_stats(pairs(lambda k, a=a: f"{k['suite']}:{k['arm']}" == a)) for a in sorted({f"{k['suite']}:{k['arm']}" for k in key.values()})},
        'actualrag20_criterion_level': kappa_stats(crit_pairs),
        'judge2_3pass_flips_longmemeval': sum(len(set(detail[b]['judge2_votes'])) > 1 for b in key if key[b]['suite'] == 'longmemeval'),
        'disagreements': [{'blind_id': b, 'suite': key[b]['suite'], 'arm': key[b]['arm'], 'qid': key[b]['qid'],
                           'question': packet[b]['question'][:200], 'gold_or_rubric': packet[b].get('gold_answer') or packet[b].get('rubric'),
                           'delivered_answer': packet[b]['delivered_answer'][:400],
                           'qwen4max': key[b]['qwen4max_verdict'], 'qwen4max_votes': key[b].get('qwen4max_votes'),
                           'qwen4max_criteria': key[b].get('qwen4max_criteria'), 'judge2': j2[b], **detail[b]}
                          for b in sorted(key) if j2[b] != key[b]['qwen4max_verdict']],
        'ledger': {'judge2_rows': len(judged), 'non_200_attempts': sum(r['status'] != 200 for r in judged),
                   'final_non_200': sorted(f'{q}/{s}' for (q, s), v in last.items() if v != 200)},
    }
    assert not report['ledger']['final_non_200']
    # Self-check of the human kappa path with the LLM rater (row 4.2): must reproduce report['overall'].
    rater = {'contract': 'pledgemem-human-audit-60/1', 'rater': JUDGE2, 'rater_kind': f'llm:{JUDGE2} (NOT HUMAN)',
             'labels': {b: {'correct': j2[b]} for b in key}}
    (OUT / 'llm-rater-scores.json').write_text(json.dumps(rater, indent=1) + '\n')
    r = subprocess.run([sys.executable, str(HERE / 'score_human.py'), 'kappa', str(OUT / 'llm-rater-scores.json')],
                       capture_output=True, text=True, check=True)
    via_cli = json.loads(r.stdout)['overall']
    report['score_human_kappa_path_selfcheck'] = {'rater_kind': rater['rater_kind'], 'cli_overall': via_cli, 'matches': via_cli == report['overall']}
    assert via_cli == report['overall']
    (HERE / 'analysis_judge_calibration_60.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in ('overall', 'by_suite', 'actualrag20_criterion_level')} |
                     {'disagreements': [(d['blind_id'], d['suite'], d['arm'], d['qwen4max'], d['judge2']) for d in report['disagreements']]}, indent=1))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1] if len(sys.argv) > 1 else 'run']()
