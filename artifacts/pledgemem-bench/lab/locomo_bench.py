"""Prepare one full LoCoMo conversation and isolated, time-stitched LoCoMo-Plus variants."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from agent_bench import ARMS, invoke
from lme_prepare import author, ms, save
from lme_memory import build_graph
from lme_wait import CORPUS
from obelisk_memory import cli
from run import HERE, encode

ORIGINAL = '3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376'
PLUS = '059f4e3d38f7f1f96765e8e2cb7de3097551bffb'


def read_data(repo, revision, filename, sha):
    raw = subprocess.check_output(['git','-C',repo,'show',f'{revision}:data/{filename}'])
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f'Unexpected dataset hash for {filename}')
    return json.loads(raw)


def native_session(key, date, turns, speaker_a):
    messages = []
    for turn in turns:
        content = f"{turn['speaker']}: {turn['text']}"
        if turn.get('blip_caption'):
            content += ' [Shared image: ' + turn['blip_caption'] + ']'
        messages.append({'role':'user' if turn['speaker']==speaker_a else 'assistant','content':content})
    return {'id':str(uuid.uuid5(uuid.NAMESPACE_URL,'locomo/'+key)),
            'timestamp':int(date.replace(tzinfo=timezone.utc).timestamp()*1000),'turns':messages}


def prepare(args, state, sessions, prior=None):
    start = time.monotonic()
    state.mkdir()
    if prior:
        shutil.copytree(prior/'obelisk', state/'obelisk')
    corpus = state/CORPUS
    subprocess.run(['node',HERE/'native-corpus.mjs',args.pi,args.version,corpus,'chat'],input=encode(sessions),text=True,check=True)
    ids = {session['id'] for session in sessions}
    files = []
    for file in sorted(corpus.glob('*.jsonl')):
        with file.open() as stream:
            if json.loads(next(stream))['id'] in ids:
                files.append(file)
    if len(files)!=len(sessions):
        raise ValueError('Session inventory mismatch')
    tick = time.monotonic()
    indexed = cli(args.obelisk,state/'obelisk','--build')
    if not indexed['ok']:
        raise ValueError('Obelisk build failed')
    obelisk_ms = ms(tick)
    tick = time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool:
        notes = list(pool.map(lambda file: author(args,file),files))
    if any(note['status']!='stop' for note in notes):
        raise ValueError('Incomplete Author run')
    tokens = sum(note['tokens'] for note in notes)
    if prior:
        notes = json.loads((prior/'notes.json').read_text()) + notes
    build_graph(state,notes)
    save(state/'notes.json',notes)
    receipt = {'newSessions':len(files),'indexedSessions':len(notes),'obeliskMs':obelisk_ms,
               'pledgememMs':ms(tick),'authorTokens':tokens,'prepareWallMs':ms(start)}
    save(state/'ready.json',receipt)
    print(state.name,receipt,flush=True)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('original','plus','work'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('pi','obelisk','provider','model'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    for name in ('pi','obelisk'):
        setattr(args,name,str(Path(shutil.which(getattr(args,name))).resolve()))
    args.version=subprocess.check_output([args.pi,'--version'],text=True).strip()
    args.lme=True
    os.environ['LAB_BRANCH_MODE']='bounded'
    base=read_data(args.original,ORIGINAL,'locomo10.json','79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4')[0]
    extras=read_data(args.plus,PLUS,'locomo_plus.json','af2fc6e5e0e88735e28d8dd1ef474b718861a73beb21779809e3b9e1a4fe3d23')
    if subprocess.check_output(['git','-C',args.plus,'rev-parse','HEAD'],text=True).strip()!=PLUS:
        raise ValueError('Check out the pinned LoCoMo-Plus revision')
    sys.path.insert(0,str(args.plus.resolve()/'data'))
    from build_conv import analyze_conversation, compute_insertion, parse_ab_dialogue, map_speaker
    speaker_a,speaker_b,sessions,dates=analyze_conversation(base['conversation'])
    key=base['sample_id']
    root=args.work.resolve(); root.mkdir(exist_ok=False)
    base_state=root/'base'
    history=[native_session(f'{key}/{i}',day,turns,speaker_a) for i,(day,turns) in enumerate(zip(dates,sessions,strict=True))]
    builds={'base':prepare(args,base_state,history)}
    tasks=[]
    for category in range(1,6):
        ix,q=next((i,q) for i,q in enumerate(base['qa']) if q['category']==category)
        tasks.append((f'original-{ix}',base_state,{'question':q['question'],
                    'instruction':'Give the shortest supported answer. If unsupported, answer No information available.'}))
    seen=set()
    for ix,item in enumerate(extras):
        relation=item['relation_type']
        if relation in seen: continue
        seen.add(relation)
        _,cue_time,query_time=compute_insertion(dates,item['time_gap'])
        cue=map_speaker(parse_ab_dialogue(item['cue_dialogue']),speaker_a,speaker_b)
        trigger=map_speaker(parse_ab_dialogue(item['trigger_query']),speaker_a,speaker_b)
        state=root/f'plus-{ix}'
        builds[state.name]=prepare(args,state,[native_session(f'{key}/cue/{ix}',cue_time,cue,speaker_a)],base_state)
        tasks.append((state.name,state,{'question':'\n'.join(t['speaker']+': '+t['text'] for t in trigger),
                     'asOf':query_time.isoformat(),'instruction':'Continue this conversation with a natural, concise reply.'}))
    save(root/'manifest.json',{'originalRevision':ORIGINAL,'plusRevision':PLUS,'baseConversation':key,
         'sessions':len(history),'baseTurns':sum(len(s['turns']) for s in history),'model':args.model,'provider':args.provider,
         'pi':args.version,'obelisk':subprocess.check_output([args.obelisk,'--version'],text=True).strip(),'builds':builds})
    def answer(job):
        task,state,prompt,arm=job
        with tempfile.TemporaryDirectory() as cwd:
            row=invoke(args.pi,args,arm,encode(prompt),cwd,state)
        save(root/f'{task}-{arm}.json',dict(row,arm=arm,task=task,prompt=prompt))
        print(task,arm,row['status'],row['ms'],flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(answer,[(task,state,prompt,arm) for task,state,prompt in tasks for arm in ARMS]))


if __name__=='__main__': main()
