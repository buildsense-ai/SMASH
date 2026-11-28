"""Run selected LoCoMo-Plus jobs for selected arms with the v4 Branch. Usage: pilot.py ARMS IDS_JSON [CASES]"""
import fcntl
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'lab'),str(root/'recovery/plus/data')]
from locomo_bench import native_session, prepare
from lme_memory import build_graph
from build_conv import analyze_conversation, build_context
from agent_bench import invoke
from run import encode
from locomo_controls import save

lock=(root/'pilot.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
runs=root.parent;donor=runs/'locomo-full-02';bases=[donor/'states',runs/'locomo-plus-401-ds-gemini/bases',root/'bases']
cfg=json.loads((root/'config.json').read_text());rt=root/'recovery'
args=SimpleNamespace(model=cfg['model'],provider=cfg['provider'],version=cfg['pi'],lme=True,pi=str(rt/'pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js'),obelisk=str(rt/'obelisk/node_modules/@obelisk-apps/cli/dist/cli/src/obelisk.js'))
# Own Pi config dir (symlinks to ~/.pi/agent models/auth) so the frozen recovery/ is never written.
os.environ.update(PI_CODING_AGENT_DIR=str(root/'config'),LAB_BRANCH_MODE='bounded',LAB_CONTEXTUAL_RECALL='1',
                  **{k:str(v) for k,v in cfg['env'].items()})
arms=sys.argv[1].split(',');wanted=set(json.loads(Path(sys.argv[2]).read_text()));cases=int(sys.argv[3]) if len(sys.argv)>3 else 3
base=json.loads((rt/'original/data/locomo10.json').read_text());items=json.loads((rt/'plus/data/locomo_plus.json').read_text())
jobs=[j for j in json.loads((root/'jobs.json').read_text()) if j['id'] in wanted]
out=root/'predictions';out.mkdir(exist_ok=True);states=root/'states';states.mkdir(exist_ok=True);(root/'bases').mkdir(exist_ok=True)

def base_state(key,args_,bg):
    for place in bases:
        if (place/key/'ready.json').exists():return place/key
    with tempfile.TemporaryDirectory(dir=root/'bases') as tmp:
        stage=Path(tmp)/'base';prepare(args_,stage,bg);stage.rename(root/'bases'/key)
    return root/'bases'/key

def run(j):
    i=j['id'];key=j['host'];task=f'plus-{i}';prompt=j['prompt'];dest=lambda a:out/f'{task}-{a}.json'
    if all(dest(a).exists() for a in arms):return
    c=base[j['baseIndex']];a,_,ss,dates=analyze_conversation(c['conversation'])
    bg=[native_session(f'{key}/{k}',date,turns,a) for k,(date,turns) in enumerate(zip(dates,ss,strict=True))]
    state=states/task
    if not (state/'graph.ready').exists():
        raise RuntimeError(f'{task}: state must be a prepared copy from locomo-plus-401-v41')
        shutil.rmtree(state,ignore_errors=True)
        ctx=build_context(items[i],c);cue=native_session(f'{key}/cue/{i}',datetime.fromisoformat(j['cueTime']),ctx['cue_turns'],a)
        prev=donor/'states'/task
        if (prev/'ready.json').exists():shutil.copytree(prev,state)
        else:prepare(args,state,[cue],base_state(key,args,bg))
        sequence=[v['id'] for v in bg];sequence.insert(j['prefix'],cue['id'])
        notes=json.loads((state/'notes.json').read_text());assert {n['session'] for n in notes}==set(sequence)
        notes.sort(key=lambda n:sequence.index(n['session']));build_graph(state,notes);(state/'graph.ready').touch()
    def answer(arm):
        if dest(arm).exists():return
        with tempfile.TemporaryDirectory() as cwd:r=invoke(args.pi,args,arm,encode(prompt),cwd,state)
        save(dest(arm),dict(r,task=task,arm=arm,prompt=prompt,branchMode=cfg['branchMode']))
    with ThreadPoolExecutor(max_workers=len(arms)) as pool:list(pool.map(answer,arms))
    print(task,'complete',flush=True)

with ThreadPoolExecutor(max_workers=cases) as pool:
    for f in [pool.submit(run,j) for j in sorted(jobs,key=lambda j:(j['id']%100,j['id']))]:
        try:f.result()
        except Exception as exc:print('failed',type(exc).__name__,str(exc)[:300],flush=True)
