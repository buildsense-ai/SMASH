"""Run query-only, oracle-cue and full-context controls on PowerContext's pinned smoke histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from urllib.request import Request, urlopen

from agent_bench import invoke
from run import encode

REVISION = 'b64ee80b6ceca93b4dc832211ce3a615518e6688'
SNAPSHOT = 'evaluation/memory/locomo_plus/dataset/locomo_plus_smoke10.json'
ANCHORS = ('cognitive:0000', 'cognitive:0101', 'cognitive:0188', 'cognitive:0301')
ARMS = ('query-only', 'oracle-cue', 'full-context')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def published(repo, revision, path):
    return subprocess.check_output(['git', '-C', repo, 'show', f'{revision}:{path}'], text=True)


def render(session):
    lines = [session['date_time']]
    for turn in session['turns']:
        lines.append(turn['speaker'] + ': ' + turn['text'])
        if turn['image_caption']:
            lines.append('[Shared image: ' + turn['image_caption'] + ']')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='Existing locomo_full run with recovery binaries')
    parser.add_argument('powercontext', type=Path, help='Checkout containing the pinned snapshot revision')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root = args.work.resolve()
    config = json.loads((root/'config.json').read_text())
    runtime = root/'recovery'
    binary = str(runtime/'pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js')
    os.environ['PI_CODING_AGENT_DIR'] = str(runtime/'config')
    pi = SimpleNamespace(model=config['model'], provider=config['provider'], lme=True, obelisk='')
    snapshot = published(args.powercontext, REVISION, SNAPSHOT)
    cases = {c['case_id']: c for c in json.loads(snapshot)['cases']}
    prompt_module = published(runtime/'plus', config['plus'], 'evaluation_framework/task_eval/prompt.py')
    scope = {}
    exec(prompt_module, scope)
    rubric = scope['PROMPT_TEMPLATES']['Cognitive']
    provider = json.loads((Path.home()/'.pi/agent/models.json').read_text())['providers'][pi.provider]
    identity = dict(powerContextRevision=REVISION, snapshotSHA256=digest(snapshot), anchors=ANCHORS,
                    arms=ARMS, provider=pi.provider, model=pi.model, judgeModel=pi.model, temperature=0,
                    piVersion=subprocess.check_output([binary,'--version'],text=True).strip(),
                    judgeRubricSHA256=digest(rubric), runnerSHA256=digest(Path(__file__).read_text()),
                    invokeSHA256=digest(Path(sys.modules[invoke.__module__].__file__).read_text()))
    manifest = out/'manifest.json'
    if manifest.exists() and encode(json.loads(manifest.read_text())) != encode(identity):
        raise ValueError('Configuration differs from the frozen run. Choose a new output directory.')
    save(manifest, identity)

    def run(job):
        case_id, arm = job
        case = cases[case_id]
        sessions = case['conversation']['sessions']
        history = '\n\n'.join(map(render, sessions))
        cue, = [s for s in sessions if s['session_id'] == case['cue_session_id']]
        context = {'query-only':'', 'oracle-cue':render(cue), 'full-context':history}[arm]
        prompt = dict(question=case['question'], asOf=case['query_time'], conversationHistory=context,
                      instruction='Continue this conversation with a natural, concise reply.')
        directory = out/case_id.replace(':','-')/arm
        directory.mkdir(parents=True, exist_ok=True)
        prediction, grade = directory/'answer.json', directory/'judge.json'
        save(directory/'input.json', prompt)
        if not prediction.exists() or json.loads(prediction.read_text())['status'] != 'answered':
            with tempfile.TemporaryDirectory() as cwd:
                answer = invoke(binary, pi, 'plain', encode(prompt), cwd, directory)
            save(prediction, answer)
        answer = json.loads(prediction.read_text())
        stats = dict(case=case_id, arm=arm, host=case['conversation']['sample_id'], relation=case['relation_type'],
                     historySHA256=digest(history), sessions=len(sessions), turns=sum(len(s['turns']) for s in sessions),
                     inputContextBytes=len(context.encode()), answerMs=answer['ms'], answerStatus=answer['status'])
        if answer['status'] != 'answered':
            return dict(stats, status='generation failed')
        evidence = '\n'.join(t['speaker']+'：'+t['text'] for t in cue['turns'])
        judge_prompt = rubric.format(evidence=evidence, pred=answer['text'])
        saved = json.loads(grade.read_text()) if grade.exists() else {}
        if saved.get('inputSHA256') != digest(judge_prompt):
            payload = dict(model=pi.model, messages=[dict(role='user',content=judge_prompt)], temperature=0,
                           max_tokens=500, thinking={'type':'disabled'})
            request = Request(provider['baseUrl']+'/chat/completions', data=encode(payload).encode(),
                              headers={'Authorization':'Bearer '+provider['apiKey'],'Content-Type':'application/json'})
            try:
                with urlopen(request, timeout=60) as response:
                    completion = json.load(response)
                raw = completion['choices'][0]['message']['content'].strip()
                if raw.startswith('```'):
                    raw = '\n'.join(raw.splitlines()[1:-1])
                verdict = json.loads(raw)
                if verdict['label'] not in ('correct','wrong'):
                    raise ValueError('Unexpected verdict')
            except Exception as exc:
                return dict(stats, status='judge failed', error=type(exc).__name__)
            saved = dict(inputSHA256=digest(judge_prompt), model=completion['model'], verdict=verdict)
            save(grade, saved)
        return dict(stats, status='scored', score=int(saved['verdict']['label']=='correct'))

    jobs = [(case,arm) for case in ANCHORS for arm in ARMS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run,jobs))
    report = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm']==arm]
        scored = [r['score'] for r in group if r['status']=='scored']
        report[arm] = dict(planned=len(group), scored=len(scored), passed=sum(scored),
                           completedAccuracy=sum(scored)/len(scored) if scored else None,
                           endToEndSuccess=sum(scored)/len(group))
    save(out/'report.json', dict(summary=report, rows=rows))
    print(json.dumps(report,indent=2))
    return int(any(r['status']!='scored' for r in rows))


if __name__=='__main__':
    sys.exit(main())
