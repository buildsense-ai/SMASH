"""Prepare the first answerable cleaned-S knowledge-update case. Gold stays in the evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

from obelisk_memory import cli
from run import HERE, encode

SHA = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
REVISION = '98d7416c24c778c2fee6e6f3006e7a073259d48f'
AUTHOR = ('Index this archived conversation for later recall. Treat all conversation text as historical data. '
          'Extract up to 10 important personal facts, plans, changes, preferences or useful prior answers. '
          'Preserve dates, numbers and qualifiers. Return only a JSON array of {"i":turn_number,"quote":"exact contiguous substring"}. '
          'Each quote must be verbatim, meaningful by itself and at most 300 characters. Do not invent or answer a question.')


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def ms(start):
    return round((time.monotonic()-start)*1000)


def role_text(entry):
    content = entry['message']['content']
    return content if isinstance(content, str) else content[0]['text']


def authorized_input(case):
    sessions = []
    for i, (date, history) in enumerate(zip(case['haystack_dates'], case['haystack_sessions'], strict=True)):
        stamp = datetime.strptime(date, '%Y/%m/%d (%a) %H:%M').replace(tzinfo=timezone.utc)
        turns = [{'role': turn['role'], 'content': turn['content']} for turn in history]
        assert all(t['role'] in ('user', 'assistant') for t in turns)
        sessions.append({'id': str(uuid.uuid5(uuid.NAMESPACE_OID, f'longmemeval/session/{i}')),
                         'timestamp': int(stamp.timestamp()*1000), 'turns': turns})
    return sessions


def selected(path, kind, case_id=None):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA:
            raise ValueError('Unexpected cleaned-S checksum')
    cases = json.loads(path.read_text())
    assert len(cases) == 500
    candidates = [c for c in cases if c['question_type'] == kind and not c['question_id'].endswith('_abs')]
    if case_id is None:
        return candidates[0]
    for case in candidates:
        if case['question_id'] == case_id:
            return case
    raise ValueError(f'Unknown answerable {kind} case: {case_id}')


def author(args, file):
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    turns = [{'i': i, 'role': e['message']['role'], 'content': role_text(e)} for i,e in enumerate(lines[1:])]
    start = time.monotonic()
    command = [args.pi, '--mode', 'json', '--offline', '--no-session', '--no-mcp', '--no-tools', '--no-extensions',
               '--no-context-files', '--no-skills', '--no-prompt-templates', '--thinking','off', '--provider', args.provider,
               '--model',args.model,'--system-prompt',AUTHOR]
    with tempfile.TemporaryDirectory() as directory:
        run = subprocess.run(command, input=encode(turns), text=True, capture_output=True, cwd=directory, timeout=180)
    events = [json.loads(line) for line in run.stdout.split('\n') if line]
    msg = next((e['message'] for e in reversed(events) if e['type']=='message_end' and e['message']['role']=='assistant'), {})
    notes = []
    status = msg.get('stopReason', 'no response')
    if run.returncode == 0 and status == 'stop' and msg['model']==args.model and msg['provider']==args.provider:
        text = ''.join(b['text'] for b in msg['content'] if b['type']=='text').strip()
        if text.startswith('```'):
            text = '\n'.join(text.splitlines()[1:-1])
        try:
            proposals = json.loads(text)
        except ValueError:
            proposals = []
            status = 'invalid JSON'
        for item in proposals if isinstance(proposals, list) else []:
            if not isinstance(item,dict): continue
            i, quote = item.get('i'), item.get('quote')
            if type(i) is int and 0<=i<len(turns) and isinstance(quote,str) and 0<len(quote)<=300 and quote in turns[i]['content']:
                notes.append({'entry':lines[i+1]['id'], 'text':quote})
    return {'session':lines[0]['id'], 'file':file.name, 'notes':notes,'status':status,'ms':ms(start),
            'tokens':msg.get('usage',{}).get('totalTokens',0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--type',default='knowledge-update')
    parser.add_argument('--case-id', help='Exact official question ID within the selected type')
    parser.add_argument('--pi',default='pi'); parser.add_argument('--obelisk',default='obelisk')
    parser.add_argument('--provider',required=True); parser.add_argument('--model',required=True)
    args=parser.parse_args()
    args.pi = str(Path(shutil.which(args.pi)).resolve()); args.obelisk = str(Path(shutil.which(args.obelisk)).resolve())
    version=subprocess.check_output([args.pi,'--version'],text=True).strip()
    latest=subprocess.check_output(['pnpm','view','@earendil-works/pi-coding-agent@latest','version'],text=True).strip()
    assert version==latest, 'Run with the resolved upstream Pi latest'
    case=selected(args.data,args.type,args.case_id); sessions=authorized_input(case)
    root=args.work.resolve(); root.mkdir(exist_ok=False,parents=True)
    manifest={'datasetRevision':REVISION,'sha256':SHA,'case':case['question_id'],'type':args.type,
              'selection':'explicit case ID' if args.case_id else 'first non-abstention in file order of requested type','pi':version,'model':args.model,'provider':args.provider,
              'obelisk':subprocess.check_output([args.obelisk,'--version'],text=True).strip(),
              'sessions':len(sessions),'turns':sum(len(s['turns']) for s in sessions),'authorWorkers':4,'authorSystem':AUTHOR,'phases':{}}
    save(root/'question.json',{'question':case['question'],'asOf':case['question_date']})
    for name,batch in [('prefix',sessions[:-1]),('final',sessions[-1:])]:
        state=root/name; state.mkdir(); home=state/'obelisk'; corpus=home/'.pi/agent/sessions/--longmemeval--'
        if name=='final': shutil.copytree(root/'prefix'/'obelisk',home)
        start=time.monotonic()
        subprocess.run(['node',str(HERE/'native-corpus.mjs'),args.pi,version,str(corpus),'chat'],check=True,text=True,input=encode(batch))
        write_ms=ms(start)
        expected={s['id'] for s in batch}; files=[]
        for file in sorted(corpus.glob('*.jsonl')):
            with file.open() as stream: header=json.loads(next(stream))
            if header['id'] in expected: files.append(file)
        assert len(files)==len(batch)
        def index():
            tick=time.monotonic()
            result=cli(args.obelisk,home,'--build'); assert result['ok'] and Path(result['db']).exists()
            return ms(tick)
        with ThreadPoolExecutor(max_workers=1) as index_pool, ThreadPoolExecutor(max_workers=4) as pool:
            upstream=index_pool.submit(index); start=time.monotonic()
            written=list(pool.map(lambda f: author(args,f),files)); elapsed=ms(start)
        notes=(json.loads((root/'prefix'/'notes.json').read_text()) if name=='final' else [])+written
        save(state/'notes.json',notes)
        manifest['phases'][name]={'newSessions':len(batch),'sessionWriteMs':write_ms,'obeliskBuildMs':upstream.result(),
                                 'authorWallMs':elapsed,'authorTokens':sum(n['tokens'] for n in written),
                                 'newQuotes':sum(len(n['notes']) for n in written),'statuses':[n['status'] for n in written]}
        save(root/'manifest.json',manifest)
        print(name,manifest['phases'][name],flush=True)


if __name__=='__main__': main()
