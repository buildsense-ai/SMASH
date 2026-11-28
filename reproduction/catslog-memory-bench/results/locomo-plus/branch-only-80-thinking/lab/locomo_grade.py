"""Score frozen LoCoMo pilot predictions and audit which evidence reached the main Pi."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import string
import subprocess
import sys
import uuid

import numpy as np
import regex
from nltk.stem import PorterStemmer
from openai import OpenAI

from agent_bench import ARMS
from lme_prepare import save
from lme_wait import CORPUS
from locomo_bench import ORIGINAL, PLUS

CATEGORIES = ['multi-hop', 'temporal', 'common-sense', 'single-hop', 'adversarial']
JUDGE = 'meta-llama/llama-3.1-70b-instruct'


def published(repo, revision, path):
    return subprocess.check_output(['git','-C',repo,'show',revision+':'+path],text=True)


def scorer(repo):
    path = 'task_eval/evaluation.py'
    tree = ast.parse(published(repo,ORIGINAL,path))
    names = {'normalize_answer','f1_score','f1','eval_question_answering'}
    tree.body = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    ns = dict(ps=PorterStemmer(),np=np,regex=regex,Counter=Counter,string=string)
    exec(compile(tree,path,'exec'),ns)
    return lambda qa,text: float(ns['eval_question_answering']([{**qa,'answer':qa.get('answer',''),'prediction':text}])[0][0])


def evidence_metrics(evidence, hits):
    required = {part.strip() for raw in evidence for part in raw.split(';') if part.strip()}
    matched = required.intersection(hits)
    return {'evidence':sorted(required), 'deliveredEvidence':sorted(matched),
            'allAnnotatedTurnsDelivered':matched == required if required else None}


def identities(path):
    ids = {}
    for file in path.glob('*.jsonl'):
        with file.open() as stream:
            sid=json.loads(next(stream))['id']
            ids[sid]={json.loads(line)['id']:n for n,line in enumerate(stream,1)}
    return ids


def delivered(row, files, sources):
    found=set()
    for call in row['calls']:
        if call['error']: continue
        for record in call['records']:
            sid=record.get('session')
            if sid not in sources: continue
            if row['arm']=='obelisk':
                match=re.search(r':entry:(\d+):message:block:',record['id'])
                if not match: raise ValueError('Unexpected Obelisk ID')
                ordinal=int(match[1])
            else:
                ordinal=files[sid][record['id']]
            found.add(sources[sid][ordinal-1])
    return sorted(found)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original','plus','work','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    root=args.work
    report=json.loads((root/'manifest.json').read_text())
    base=json.loads(published(args.original,ORIGINAL,'data/locomo10.json'))[0]
    extras=json.loads(published(args.plus,PLUS,'data/locomo_plus.json'))
    assert report['baseConversation']==base['sample_id'] and report['plusRevision']==PLUS and report['originalRevision']==ORIGINAL
    score=scorer(args.original)
    prompt_scope={}
    exec(published(args.plus,PLUS,'evaluation_framework/task_eval/prompt.py'),prompt_scope)
    sys.path.insert(0,str(args.plus.resolve()/'data'))
    from build_conv import build_context
    key=os.environ.get('OPENROUTER_API_KEY') or json.loads((Path.home()/'.pi/agent/auth.json').read_text())['openrouter']['key']
    client=OpenAI(base_url='https://openrouter.ai/api/v1',api_key=key,timeout=45,max_retries=2)
    conv=base['conversation']; uid=lambda label:str(uuid.uuid5(uuid.NAMESPACE_URL,'locomo/'+report['baseConversation']+'/'+label))
    sources={uid(str(i)):[turn['dia_id'] for turn in conv[f'session_{i+1}']] for i in range(report['sessions'])}
    item_ids=[next(i for i,q in enumerate(base['qa']) if q['category']==cat) for cat in range(1,6)]
    plus_ids=list({item['relation_type']:i for i,item in reversed(list(enumerate(extras)))}.values())
    tasks=[('original',i) for i in item_ids]+[('plus',i) for i in sorted(plus_ids)]
    def grade(job):
        suite,i,arm=job
        task=f'{suite}-{i}'; row=json.loads((root/f'{task}-{arm}.json').read_text()); assert row['arm']==arm and row['task']==task
        original=suite=='original'
        state=root/('base' if original else task)
        available=sources.copy()
        result={'task':task,'suite':suite,'arm':arm,'prompt':row['prompt'],'answer':row['text'],'status':row['status'],
                'answerMs':row['ms'],'tokens':row['tokens'],'tools':[c['tool'] for c in row['calls']]}
        if original:
            qa=base['qa'][i]; gold=qa.get('answer'); evidence=qa['evidence']
            result.update(category=CATEGORIES[qa['category']-1],reference=gold,
                          score=score(qa,row['text']) if row['status']=='answered' else 0.)
        else:
            item=extras[i]; context=build_context(item,base); turns=context['cue_turns']
            cue='\n'.join(t['speaker']+'：'+t['text'] for t in turns)
            evidence=[f'cue:{k}' for k in range(1,len(turns)+1)]
            available[uid('cue/'+str(i))]=evidence
            result.update(category=item['relation_type'],cue=cue,timeGap=item['time_gap'],cueTime=context['cue_time'],queryTime=context['query_time'])
            if row['status']=='answered':
                prompt=prompt_scope['PROMPT_TEMPLATES']['Cognitive'].format(evidence=cue,pred=row['text'])
                judgment=client.chat.completions.create(model=JUDGE,messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=250)
                raw=judgment.choices[0].message.content.strip()
                if raw.startswith('```'):
                    raw='\n'.join(raw.splitlines()[1:-1])
                verdict=json.loads(raw)
                if verdict['label'] not in ('correct','wrong'):raise ValueError(verdict)
                result.update(score=float(verdict['label']=='correct'),judge=verdict,judgeModel=judgment.model)
            else:
                result['score']=0.
        hits=delivered(row,identities(state/CORPUS),available)
        result.update(evidence_metrics(evidence,hits))
        return result
    jobs=[(s,i,a) for s,i in tasks for a in ARMS]
    with ThreadPoolExecutor(max_workers=4) as pool: report['runs']=list(pool.map(grade,jobs))
    report.update(selection='First source conversation, first question per original category, first cue per Plus relation. Each Plus cue uses its own history.',
                  timing='Prepared-history answer latency includes retrieval and Branch calls. Build receipts are recorded separately.',
                  originalMetric='Upstream category-specific F1 and adversarial abstention rule. End-to-end failures receive zero.',
                  plusMetric='Upstream Cognitive judge prompt with '+JUDGE+' via OpenRouter, temperature 0. End-to-end failures receive zero.',summary={})
    for suite in ('original','plus'):
        report['summary'][suite]={}
        for arm in ARMS:
            rows=[r for r in report['runs'] if r['arm']==arm and r['suite']==suite]
            report['summary'][suite][arm]={'n':len(rows),'answered':sum(r['status']=='answered' for r in rows),
                'meanScore':mean(r['score'] for r in rows),'medianMs':median(r['answerMs'] for r in rows),
                'questionsWithAnnotations':sum(r['allAnnotatedTurnsDelivered'] is not None for r in rows),
                'allAnnotatedTurnsDelivered':sum(r['allAnnotatedTurnsDelivered'] is True for r in rows),
                'anyAnnotatedTurnDelivered':sum(bool(r['deliveredEvidence']) for r in rows)}
    save(args.output,report)
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__': main()
