"""Score frozen Plus predictions with the same DeepSeek Cognitive rubric across arms."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from urllib.request import Request, urlopen


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--extra-predictions', type=Path)
    parser.add_argument('--output', type=Path, help='Separate grade cache and report directory')
    parser.add_argument('--reuse-grades', type=Path, help='Reuse previously judged identical inputs')
    parser.add_argument('--judge-model', help='Judge independent of the answer model (requires separate --output)')
    args = parser.parse_args()
    if args.judge_model and not args.output:
        parser.error('--judge-model requires a separate --output directory')
    root = args.work.resolve()
    config = load(root / 'config.json')
    judge = args.judge_model or config['model']
    provider = load(Path.home() / '.pi/agent/models.json')['providers'][config['provider']]
    checkout = root / 'recovery/plus'
    assert subprocess.check_output(['git','-C',checkout,'rev-parse','HEAD'],text=True).strip() == config['plus']
    sys.path.insert(0, str(checkout / 'data'))
    from build_conv import build_context
    template = runpy.run_path(str(checkout / 'evaluation_framework/task_eval/prompt.py'))['PROMPT_TEMPLATES']['Cognitive']
    original = load(root / 'recovery/original/data/locomo10.json')
    plus = load(checkout / 'data/locomo_plus.json')
    out = args.output or root / 'deepseek-cognitive'
    out.mkdir(parents=True, exist_ok=True)
    paths = list((root / 'predictions').glob('plus-*.json'))
    if args.extra_predictions:
        paths.extend(args.extra_predictions.glob('plus-*.json'))

    def grade(path):
        row = load(path)
        i = int(row['task'].split('-')[1])
        context = build_context(plus[i], original[i % len(original)])
        question = '\n'.join(t['speaker']+': '+t['text'] for t in context['query_turns'])
        assert row['prompt']['question'] == question
        cue = '\n'.join(t['speaker']+'：'+t['text'] for t in context['cue_turns'])
        prompt = template.format(evidence=cue, pred=row['text'])
        digest = hashlib.sha256((judge + prompt + row['status']).encode()).hexdigest()
        dest = out / path.name
        if dest.exists() and load(dest)['digest'] == digest:
            return load(dest)
        if args.reuse_grades:
            prior = args.reuse_grades / path.name
            if prior.exists():
                cached = load(prior)
                if cached['digest'] == digest and (cached['task'], cached['arm']) == (row['task'], row['arm']):
                    save(dest, cached)
                    return cached
        record = dict(task=row['task'], arm=row['arm'], status=row['status'], category=plus[i]['relation_type'],
                      digest=digest, model=judge, score=0)
        if row['status'] == 'answered':
            payload = dict(model=judge, messages=[dict(role='user',content=prompt)],
                           temperature=0, max_tokens=1000 if args.judge_model else 500)
            if not args.judge_model:
                payload['thinking'] = {'type':'disabled'}
            request = Request(provider['baseUrl']+'/chat/completions', data=json.dumps(payload).encode(),
                              headers={'Authorization':'Bearer '+provider['apiKey'], 'Content-Type':'application/json'})
            with urlopen(request, timeout=60) as response:
                completion = json.load(response)
            raw = completion['choices'][0]['message']['content'].strip()
            if raw.startswith('```'):
                raw = '\n'.join(raw.splitlines()[1:-1])
            verdict = json.loads(raw)
            if verdict['label'] not in ('correct','wrong'):
                raise ValueError(verdict)
            record.update(verdict=verdict, score=int(verdict['label']=='correct'), returnedModel=completion['model'])
        save(dest,record)
        return record

    by_arm = defaultdict(dict)
    def checked(path):
        try:
            return grade(path)
        except Exception as exc:
            print(path.name,type(exc).__name__,str(exc)[:160],flush=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('LAB_JUDGE_WORKERS', '4'))) as pool:
        for r in pool.map(checked, sorted(paths)):
            if r:
                by_arm[r['arm']][r['task']] = r
    arms = ('plain', 'pledgemem_diary', 'pledgemem_dual', 'obelisk')
    paired = set.intersection(*(set(by_arm[a]) for a in arms))
    summary = dict(predictions=len(paths), graded=sum(map(len,by_arm.values())), pairedCases=sorted(paired),
                   pairedScores={a:sum(by_arm[a][k]['score'] for k in paired) for a in arms},
                   pairedCategories={c:sum(plus[int(k.split('-')[1])]['relation_type']==c for k in paired)
                                     for c in sorted({x['relation_type'] for x in plus})})
    if 'powercontext' in by_arm:
        ids = sorted(paired.intersection(by_arm['powercontext']))
        summary['headToHead'] = {k:{a:by_arm[a][k]['score'] for a in ('pledgemem_dual','powercontext')} for k in ids}
    if 'pi_powercontext' in by_arm:
        five = (*arms, 'pi_powercontext')
        ids = sorted(paired.intersection(by_arm['pi_powercontext']))
        summary['fiveArmComparison'] = {
            'pairedCases': ids,
            'passed': {a:sum(by_arm[a][k]['score'] for k in ids) for a in five},
            'answered': {a:sum(by_arm[a][k]['status']=='answered' for k in ids) for a in five},
            'scoresByCase': {k:{a:by_arm[a][k]['score'] for a in five} for k in ids},
        }
    save(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
