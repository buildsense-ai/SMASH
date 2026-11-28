#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.5.5", "regex==2026.11.25", "nltk==3.10.4"]
# ///
"""Tie every archived LoCoMo and LoCoMo-Plus grade to the model's archived answer (no model calls).

    uv run reproduce/locomo_rescore.py [--data DIR]

selfcheck.py re-derives the paper's LoCoMo numbers from the per-question grades. This script
checks the grades themselves against the archived predictions, using the two public datasets at
the revisions the runs pinned (cloned into DIR, default runs/locomo-data, on first use; their
SHA-256 are verified):

1. LoCoMo (tab:locomo): every grade of the three rows (Flat RAG, Diary-Only, Dual; 3 x 1,986)
   equals the upstream LoCoMo F1 scorer applied to the prediction's text. Unanswered questions
   score 0. The scorer's functions are taken unchanged from the pinned task_eval/evaluation.py,
   as in lab/locomo_grade.py.
2. LoCoMo-Plus n = 80 (Pareto audit frontiers): every qwen4-max grade carries
   sha256(judge model + judge prompt + status), where the judge prompt is the upstream Cognitive
   template filled with the cue and the prediction's text (lab/locomo_ds_grade.py). This proves
   which answer each grade judged. Re-asking the judge is a live step and is not done here.

Writes reproduce/reports/locomo_rescore_report.json and exits non-zero on any mismatch.
"""
from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import hashlib
import io
import json
import pathlib
import runpy
import string
import subprocess
import sys

import numpy as np
import regex
from nltk.stem import PorterStemmer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / 'artifacts' / 'catslog-memory-bench'
OUT = HERE / 'reports' / 'locomo_rescore_report.json'

DATASETS = {   # name: (public repository, pinned revision, data file, SHA-256), as in lab/locomo_bench.py
    'original': ('https://github.com/snap-research/locomo.git', '3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376',
                 'data/locomo10.json', '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'),
    'plus': ('https://github.com/xjtuleeyf/Locomo-Plus.git', '059f4e3d38f7f1f96765e8e2cb7de3097551bffb',
             'data/locomo_plus.json', 'af2fc6e5e0e88735e28d8dd1ef474b718861a73beb21779809e3b9e1a4fe3d23'),
}
LOCOMO_RUNS = {'flat_rag_8k': ('results/locomo/flat-rag-8k', ''),          # one arm per run: no suffix
               'diary_only': ('results/locomo/full-02', 'catslog_diary'),
               'dual': ('results/locomo/full-02', 'catslog_dual')}
PLUS_GRADES = ['results/locomo-plus/unified-80', 'results/locomo-plus/branch-only-80',
               'results/locomo-plus/branch-only-80-thinking']   # each holds grades-qwen4max/ and its predictions


def checkout(data: pathlib.Path, name: str) -> pathlib.Path:
    url, rev, path, want = DATASETS[name]
    repo = data / name
    if not repo.exists():
        subprocess.run(['git', 'clone', '-q', url, str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '-q', rev], check=True)
    got = hashlib.sha256((repo / path).read_bytes()).hexdigest()
    if got != want:
        sys.exit(f'{name}: {path} has SHA-256 {got}, expected {want}')
    return repo


def upstream_f1(original: pathlib.Path):
    tree = ast.parse((original / 'task_eval/evaluation.py').read_text())
    keep = {'normalize_answer', 'f1_score', 'f1', 'eval_question_answering'}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns = dict(ps=PorterStemmer(), np=np, regex=regex, Counter=collections.Counter, string=string)
    exec(compile(tree, 'evaluation.py', 'exec'), ns)

    def score(qa: dict, text: str) -> float:
        with contextlib.redirect_stdout(io.StringIO()):   # upstream prints a line per call
            return float(ns['eval_question_answering']([{**qa, 'answer': qa.get('answer', ''), 'prediction': text}])[0][0])
    return score


def load(p: pathlib.Path):
    return json.loads(p.read_text())


def check_locomo(original: pathlib.Path) -> dict:
    score = upstream_f1(original)
    qa = {c['sample_id']: c['qa'] for c in load(original / 'data/locomo10.json')}
    out, fails = {}, []
    for arm, (run, suffix) in LOCOMO_RUNS.items():
        n = 0
        for g in sorted((BENCH / run / 'grades').glob(f'*-{suffix}.json' if suffix else '*.json')):
            grade, pred = load(g), load(BENCH / run / 'predictions' / g.name)
            _, conv, sample, i = grade['task'].split('-')            # original-conv-26-0
            item = qa[f'{conv}-{sample}'][int(i)]
            want = score(item, pred['text']) if pred['status'] == 'answered' else 0.0
            n += 1
            if (pred['task'], pred['status']) != (grade['task'], grade['status']) or want != grade['score']:
                fails.append(f'{run}/grades/{g.name}: scorer gives {want}, grade {grade["score"]}')
        out[arm] = {'grades': n, 'run': run}
        if n != 1986:
            fails.append(f'{arm}: {n} grades, expected 1986')
    return {'pass': not fails, 'failures': fails[:20], 'arms': out}


def check_locomo_plus(original: pathlib.Path, plus: pathlib.Path) -> dict:
    sys.path.insert(0, str(plus / 'data'))
    from build_conv import build_context
    template = runpy.run_path(str(plus / 'evaluation_framework/task_eval/prompt.py'))['PROMPT_TEMPLATES']['Cognitive']
    conversations, cues = load(original / 'data/locomo10.json'), load(plus / 'data/locomo_plus.json')
    out, fails = {}, []
    for run in PLUS_GRADES:
        bound = collections.Counter()
        for g in sorted((BENCH / run / 'grades-qwen4max').glob('plus-*.json')):
            grade = load(g)
            i = int(grade['task'].split('-')[1])
            ctx = build_context(cues[i], conversations[i % len(conversations)])
            cue = '\n'.join(t['speaker'] + '：' + t['text'] for t in ctx['cue_turns'])
            match = []
            for folder in ('predictions', 'frozen-predictions'):
                p = BENCH / run / folder / g.name
                if p.exists():
                    pred = load(p)
                    prompt = template.format(evidence=cue, pred=pred['text'])
                    if hashlib.sha256((grade['model'] + prompt + pred['status']).encode()).hexdigest() == grade['digest']:
                        match.append(folder)
            if match:
                bound[match[0]] += 1
            else:
                fails.append(f'{run}/grades-qwen4max/{g.name}: no archived prediction gives its digest')
        out[run] = dict(sorted(bound.items()))
    return {'pass': not fails, 'failures': fails[:20], 'grades_bound_to_predictions': out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=pathlib.Path, default=ROOT / 'runs/locomo-data',
                    help='where the two public datasets are cloned (default: runs/locomo-data)')
    args = ap.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    original, plus = checkout(args.data, 'original'), checkout(args.data, 'plus')
    report = {'contract': 'pledge-mem-locomo-rescore/1',
              'datasets': {k: {'repository': v[0], 'revision': v[1], 'file': v[2], 'sha256': v[3]} for k, v in DATASETS.items()},
              'locomo': check_locomo(original), 'locomo_plus': check_locomo_plus(original, plus)}
    report['ok'] = report['locomo']['pass'] and report['locomo_plus']['pass']
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    lo, lp = report['locomo'], report['locomo_plus']
    print(f"LoCoMo: grades equal to the upstream F1 of the archived answer: "
          f"{ {a: v['grades'] for a, v in lo['arms'].items()} }; failures={len(lo['failures'])}")
    print(f"LoCoMo-Plus: grades bound by digest to an archived answer: {lp['grades_bound_to_predictions']}; "
          f"failures={len(lp['failures'])}")
    print('OK' if report['ok'] else 'FAIL', '->', OUT.relative_to(ROOT))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
