#!/usr/bin/env python3
"""Blinded human audit of 60 delivered answers, and agreement with the qwen4-max judge.

  python3 score_human.py grade [--rater NAME] [--out human-scores.json]
      Interactive, resumable CLI. Shows one blinded item at a time from blind-packet.json and
      records your verdict. The arm, system and model are never shown; do not open
      unblind-key.json until you have finished.
  python3 score_human.py kappa human-scores.json [--out human-vs-qwen4max.json]
      Unblinds and reports percent agreement and Cohen's kappa against the qwen4-max majority
      verdict, overall, per suite and per arm (2x2 tables included).

Verdict rules (identical to the LLM judges):
  longmemeval  - correct = the response contains / is equivalent to the gold answer (for an
                 abstention item: it correctly says the question cannot be answered).
  actualrag20  - mark every rubric criterion pass/fail against the sources; the item is correct
                 only if every criterion passes.
Standard library only; no network.
"""
import argparse
import datetime
import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(Path(p).read_text())


def save(path, doc):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def wrap(text, indent='    '):
    return '\n'.join(textwrap.fill(line, 100, initial_indent=indent, subsequent_indent=indent) or indent
                     for line in str(text).splitlines() or [''])


def ask(prompt, allowed):
    while True:
        ans = input(prompt).strip().lower()
        if ans in allowed:
            return ans
        print(f'  please answer one of: {", ".join(allowed)}')


def show(i, n, item):
    print('\n' + '=' * 100)
    print(f'[{i}/{n}] {item["blind_id"]}  suite={item["suite"]}')
    print(wrap(item['grading_instructions']))
    print('QUESTION:')
    print(wrap(item['question']))
    if item.get('question_date'):
        print(f'    (asked on {item["question_date"]})')
    if item['suite'] == 'longmemeval':
        print('GOLD ANSWER:')
        print(wrap(item['gold_answer']))
    else:
        print('SOURCES (status other than read = unavailable to the answerer):')
        for s in item['sources']:
            print(wrap(f'[{s["id"]}] status={s["status"]} original={s["original"]}: {s["text"]}'))
    print(f'DELIVERED ANSWER (decision={item.get("delivered_decision")}, citations={item.get("delivered_citations")}):')
    print(wrap(item['delivered_answer']))


def grade(args):
    packet = load(HERE / 'blind-packet.json')
    out = Path(args.out)
    doc = load(out) if out.exists() else {'contract': 'pledgemem-human-audit-60/1', 'rater': args.rater, 'labels': {}}
    if doc.get('rater') in (None, '') and args.rater:
        doc['rater'] = args.rater
    if not doc.get('rater'):
        doc['rater'] = input('Your name or initials (recorded in the scores file): ').strip() or 'anonymous'
    todo = [it for it in packet if it['blind_id'] not in doc['labels']]
    print(f'{len(packet) - len(todo)} of {len(packet)} already scored; {len(todo)} to go. Ctrl-C saves and quits.')
    try:
        for it in todo:
            show(len(doc['labels']) + 1, len(packet), it)
            label = {'scored_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
            if it['suite'] == 'longmemeval':
                label['correct'] = ask('Correct? [y/n/s=skip] ', ('y', 'n', 's'))
                if label['correct'] == 's':
                    continue
                label['correct'] = label['correct'] == 'y'
            else:
                crit = {}
                for c in it['rubric']:
                    crit[c] = ask(f'  criterion "{c}" passes? [y/n] ', ('y', 'n')) == 'y'
                label['criteria'], label['correct'] = crit, all(crit.values())
            note = input('Optional note (enter to skip): ').strip()
            if note:
                label['note'] = note
            doc['labels'][it['blind_id']] = label
            save(out, doc)
    except (KeyboardInterrupt, EOFError):
        print('\nsaved; rerun the same command to resume')
    save(out, doc)
    print(f'{len(doc["labels"])}/{len(packet)} scored -> {out}')


def kappa_stats(pairs):
    """pairs: [(rater_bool, reference_bool)] -> agreement, Cohen's kappa, 2x2 table."""
    n = len(pairs)
    t = {'both_correct': 0, 'rater_correct_ref_wrong': 0, 'rater_wrong_ref_correct': 0, 'both_wrong': 0}
    for a, b in pairs:
        t[('both_correct' if b else 'rater_correct_ref_wrong') if a else ('rater_wrong_ref_correct' if b else 'both_wrong')] += 1
    if not n:
        return {'n': 0, 'agreement': None, 'cohen_kappa': None, 'table': t}
    po = (t['both_correct'] + t['both_wrong']) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = None if pe == 1 else (po - pe) / (1 - pe)
    return {'n': n, 'agreement': round(po, 4), 'cohen_kappa': None if k is None else round(k, 4),
            'kappa_undefined_reason': 'both raters constant on the same class' if k is None else None, 'table': t}


def kappa(args):
    scores = load(args.scores)
    key = {k['blind_id']: k for k in load(HERE / 'unblind-key.json')}
    rows = [(bid, lab['correct'], key[bid]) for bid, lab in scores['labels'].items() if isinstance(lab.get('correct'), bool)]
    missing = sorted(set(key) - set(scores['labels']))
    group = lambda f: {g: kappa_stats([(a, k['qwen4max_verdict']) for _, a, k in rows if f(k) == g])
                       for g in sorted({f(k) for _, _, k in rows})}
    report = {
        'contract': 'pledgemem-human-audit-60-agreement/1',
        'rater': scores.get('rater'), 'rater_kind': scores.get('rater_kind', 'human'),
        'reference': 'openrouter/qwen/qwen4-max, majority of 3 passes',
        'scored': len(rows), 'unscored': missing,
        'overall': kappa_stats([(a, k['qwen4max_verdict']) for _, a, k in rows]),
        'by_suite': group(lambda k: k['suite']),
        'by_arm': group(lambda k: f"{k['suite']}:{k['arm']}"),
        'disagreements': [{'blind_id': b, 'suite': k['suite'], 'arm': k['arm'], 'qid': k['qid'], 'rater': a,
                           'qwen4max': k['qwen4max_verdict']} for b, a, k in rows if a != k['qwen4max_verdict']],
    }
    text = json.dumps(report, indent=1, ensure_ascii=False) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    sys.stdout.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('grade')
    g.add_argument('--rater', default='')
    g.add_argument('--out', default=str(HERE / 'human-scores.json'))
    k = sub.add_parser('kappa')
    k.add_argument('scores')
    k.add_argument('--out', default='')
    args = ap.parse_args()
    {'grade': grade, 'kappa': kappa}[args.cmd](args)


if __name__ == '__main__':
    main()
