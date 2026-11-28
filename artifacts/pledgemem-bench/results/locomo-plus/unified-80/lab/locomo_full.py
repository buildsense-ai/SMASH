"""Run all manifest cases with resumable prediction and grade checkpoints."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from openai import OpenAI
from agent_bench import ARMS, invoke
from lme_wait import CORPUS
from locomo_bench import ORIGINAL, PLUS, native_session, prepare, read_data
from locomo_grade import JUDGE, delivered, evidence_metrics, identities, published, scorer
from run import HERE, encode


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    parent = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


def checked_build(args, name, sessions, prior=None):
    target = args.work/'states'/name
    if not (target/'ready.json').is_file():
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            directory = Path(staging)/'state'
            prepare(args, directory, sessions, prior)
            directory.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work','original','plus'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--pi',required=True)
    parser.add_argument('--obelisk',required=True)
    parser.add_argument('--model',default='opencode-go/deepseek-v4.1-flash')
    parser.add_argument('--provider',default='magpie')
    args=parser.parse_args()
    args.work=args.work.resolve()
    for directory in ('states','predictions','grades'):
        (args.work/directory).mkdir(parents=True,exist_ok=True)
    lock=(args.work/'run.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another worker owns this run. Check progress.json.')
    manifest_file=HERE/'locomo-full-manifest.json'
    manifest=json.loads(manifest_file.read_text())
    original=read_data(args.original,ORIGINAL,'locomo10.json',manifest['originalSHA256'])
    plus=read_data(args.plus,PLUS,'locomo_plus.json',manifest['plusSHA256'])
    if subprocess.check_output(['git','-C',args.plus,'rev-parse','HEAD'],text=True).strip()!=PLUS:
        raise ValueError('Unexpected Plus checkout')
    sys.path.insert(0,str(args.plus.resolve()/'data'))
    from build_conv import analyze_conversation, build_context, map_speaker, parse_ab_dialogue, compute_insertion
    for binary, version in [('pi','1.5.2'),('obelisk','0.3.2')]:
        path=str(Path(shutil.which(getattr(args,binary))).resolve())
        actual=subprocess.check_output([path,'--version'],text=True).strip()
        if version not in actual.split() and version!=actual:
            raise ValueError(f'Unexpected {binary} version {actual}')
        setattr(args,binary,path)
    args.version='1.5.2'
    args.lme=True
    os.environ.update(LAB_BRANCH_MODE='bounded',LAB_CONTEXTUAL_RECALL='1')
    config={'manifestSHA256':hashlib.sha256(manifest_file.read_bytes()).hexdigest(), 'original':ORIGINAL,'plus':PLUS,
            'model':args.model,'provider':args.provider,'judge':JUDGE,'pi':args.version,'obelisk':'0.3.2',
            'branchMode':'contextual-quoted-selection-v3','workers':6,
            'branchSeconds':min(45., max(.01, float(os.environ.get('LAB_BRANCH_SECONDS','35'))))}
    conf=args.work/'config.json'
    if conf.exists() and json.loads(conf.read_text())!=config: raise ValueError('Checkpoint configuration differs')
    atomic(conf,config)
    tasks={t['id']:t for t in manifest['tasks']}
    task_keys={f'original-{c["sample_id"]}-{i}' for c in original for i in range(len(c['qa']))}|{f'plus-{i}' for i in range(len(plus))}
    if tasks.keys()!=task_keys or len(task_keys)*len(ARMS)!=9548: raise ValueError('Unexpected manifest inventory')
    key=os.environ.get('OPENROUTER_API_KEY') or json.loads((Path.home()/'.pi/agent/auth.json').read_text())['openrouter']['key']
    client=OpenAI(base_url='https://openrouter.ai/api/v1',api_key=key,timeout=45,max_retries=2)
    scope={}
    exec(published(args.plus,PLUS,'evaluation_framework/task_eval/prompt.py'),scope)
    cog_template=scope['PROMPT_TEMPLATES']['Cognitive']
    original_score=scorer(args.original)
    grades = {}
    for path in (args.work/'grades').glob('*.json'):
        grade = json.loads(path.read_text())
        task, arm = grade['task'], grade['arm']
        if task not in tasks or arm not in ARMS or path.stem != f'{task}-{arm}':
            raise ValueError(f'Unexpected grade identity in {path}')
        prediction = json.loads((args.work/'predictions'/path.name).read_text())
        if (prediction['task'], prediction['arm'], prediction['status']) != (task, arm, grade['status']):
            raise ValueError(f'Grade and prediction disagree for {path.stem}')
        grades[path.stem] = grade
    grade_lock = threading.Lock()
    blocked = args.work/'judge-blocked.json'
    pending_grades = {p.stem for p in (args.work/'predictions').glob('plus-*.json') if p.stem not in grades}
    def progress(phase):
        atomic(args.work/'progress.json',{'phase':phase,'plusPredictionsAwaitingGrade':len(pending_grades),
               'judgeQuotaBlocked':blocked.exists(),'updatedUTC':datetime.now(timezone.utc).isoformat(),
               'pid':os.getpid(),'graded':len(grades),'expected':9548,'statusCounts':dict(Counter(r['status'] for r in grades.values())),
               'bySuite':dict(Counter(r['suite'] for r in grades.values()))})
    def judge(cue,text):
        answer=client.chat.completions.create(model=JUDGE,messages=[{'role':'user','content':cog_template.format(evidence=cue,pred=text)}],temperature=0,max_tokens=250)
        raw=answer.choices[0].message.content.strip()
        if raw.startswith('```'): raw='\n'.join(raw.splitlines()[1:-1])
        verdict=json.loads(raw)
        if verdict['label'] not in ('correct','wrong'): raise ValueError('Unexpected judge label')
        return dict(verdict,model=answer.model)
    def run(job,files,sources):
        task,arm,state,prompt,qa,cue,evidence=job
        name=f'{task}-{arm}'
        p=args.work/'predictions'/f'{name}.json'
        if p.exists(): row=json.loads(p.read_text())
        else:
            with tempfile.TemporaryDirectory() as cwd:
                row=invoke(args.pi,args,arm,encode(prompt),cwd,state)
            row.update(prompt=prompt,task=task,arm=arm)
            atomic(p,row)
        if row['task']!=task or row['arm']!=arm or row['prompt']!=prompt: raise ValueError('Prediction identity mismatch')
        result={'suite':'original' if qa is not None else 'plus','task':task,'arm':arm,'status':row['status'],
                'category':tasks[task]['category'],'answerMs':row['ms'],'tokens':row['tokens'],'score':0,
                **evidence_metrics(evidence,delivered(row,files,sources)),
                'branchStatus':next((c.get('branch',{}).get('status','missing') for c in row['calls']
                                     if c['tool']=='context_branch'),None)}
        if arm == 'pledgemem_dual':
            branch = next((c.get('branch', {}) for c in row['calls'] if c['tool']=='context_branch'), {})
            selected = [c for c in row['calls'] if c['tool']=='context_branch']
            window = [c for c in branch.get('calls',[]) if c['tool']=='collect_evidence']
            for field, calls in [('windowEvidence',window),('branchEvidence',selected)]:
                result[field]=evidence_metrics(evidence,delivered(dict(row,calls=calls),files,sources))['deliveredEvidence']
            result['verifier']=branch.get('verification',{}).get('decision','no proposal')
            result['branchMs']=branch.get('ms')
        if row['status']=='answered':
            if qa is not None: result['score']=original_score(qa,row['text'])
            else:
                if blocked.exists(): return name,None
                try:
                    verdict=judge(cue,row['text'])
                except Exception as exc:
                    if getattr(exc,'status_code',None)!=402 and 'key_limit' not in str(exc): raise
                    with grade_lock:
                        atomic(blocked,{'reason':'OpenRouter judge spending limit','model':JUDGE,
                                        'resume':'After restoring judge quota, remove this marker and restart the runner.'})
                    return name,None
                result.update(judge=verdict,score=int(verdict['label']=='correct'))
        atomic(args.work/'grades'/f'{name}.json',result)
        return name,result
    def batch(pool,jobs,state,sources):
        files=identities(state/CORPUS)
        pending=[pool.submit(run,job,files,sources) for job in jobs if f'{job[0]}-{job[1]}' not in grades]
        errors=[]
        for f in as_completed(pending):
            try:
                name,row=f.result()
                if row is None: pending_grades.add(name)
                else:
                    grades[name]=row
                    pending_grades.discard(name)
                progress('running')
            except Exception as exc:
                print('Checkpoint pending:',type(exc).__name__,str(exc)[:400],flush=True)
                errors.append(exc)
        if errors: raise RuntimeError(f'{len(errors)} checkpoints require recovery') from errors[0]
    progress('preparing')
    with ThreadPoolExecutor(max_workers=6) as pool:
        for ci,c in enumerate(original):
            k=c['sample_id']; a,b,sessions,dates=analyze_conversation(c['conversation'])
            history=[native_session(f'{k}/{i}',date,turns,a) for i,(date,turns) in enumerate(zip(dates,sessions,strict=True))]
            base=checked_build(args,k,history)
            source={s['id']:[t['dia_id'] for t in turns] for s,turns in zip(history,sessions,strict=True)}
            def original_jobs(indices):
                for i in indices:
                    q=c['qa'][i];task=f'original-{k}-{i}'
                    prompt={'question':q['question'],'instruction':'Give the shortest supported answer. If unsupported, answer No information available.'}
                    for arm in ARMS: yield task,arm,base,prompt,q,None,q.get('evidence',[])
            batch(pool,original_jobs(range(min(2,len(c['qa'])))),base,source)
            for i in range(ci,len(plus),len(original)):
                item=plus[i]; task=f'plus-{i}'
                if all(f'{task}-{arm}' in grades for arm in ARMS): continue
                if tasks[task]['conversation']!=k: raise ValueError('Background conversation mismatch')
                _,cue_time,query_time=compute_insertion(dates,item['time_gap'])
                context=build_context(item,c)
                cue_session=native_session(f'{k}/cue/{i}',cue_time,context['cue_turns'],a)
                state=checked_build(args,task,[cue_session],base)
                evidence=[f'cue:{n+1}' for n in range(len(context['cue_turns']))]
                prompt={'question':'\n'.join(t['speaker']+': '+t['text'] for t in context['query_turns']),
                        'asOf':query_time.isoformat(),'instruction':'Continue this conversation with a natural, concise reply.'}
                cue='\n'.join(t['speaker']+'：'+t['text'] for t in context['cue_turns'])
                batch(pool,[(task,arm,state,prompt,None,cue,evidence) for arm in ARMS],state,{**source,cue_session['id']:evidence})
            batch(pool,original_jobs(range(2,len(c['qa']))),base,source)
    expected={f'{t}-{a}' for t in tasks for a in ARMS}
    if pending_grades and blocked.exists() and expected==grades.keys()|pending_grades:
        progress('predictions complete; awaiting Plus judge quota')
        return
    if grades.keys()!=expected: raise ValueError('Incomplete final grade inventory')
    from statistics import mean,median
    summary={}
    for suite in ('original','plus'):
        summary[suite]={}
        for arm in ARMS:
            group=[r for r in grades.values() if r['suite']==suite and r['arm']==arm]
            summary[suite][arm]={'n':len(group),'answered':sum(r['status']=='answered' for r in group),
                                 'questionsWithAnnotations':sum(r['allAnnotatedTurnsDelivered'] is not None for r in group),
                                 'allAnnotatedTurnsDelivered':sum(r['allAnnotatedTurnsDelivered'] is True for r in group),
                                 'branchStatuses':dict(Counter(r['branchStatus'] for r in group if r.get('branchStatus'))),
                                 'meanScore':mean(r['score'] for r in group),'medianAnswerMs':median(r['answerMs'] for r in group)}
    from locomo_diagnose import diagnosis
    atomic(args.work/'diagnosis.json', diagnosis(grades.values()))
    atomic(args.work/'report.json',dict(config=config,graded=len(grades),summary=summary))
    progress('complete')


if __name__=='__main__': main()
