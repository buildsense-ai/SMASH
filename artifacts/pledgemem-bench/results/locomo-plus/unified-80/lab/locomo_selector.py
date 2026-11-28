"""Replay the two pilot candidate sets that contained the cue before handoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import uuid

from branch_selection import SELECTION, selections
from branch_verify import verify
from lme_prepare import save
from run import encode


SYSTEM = ('For this conversational update select earlier disclosures that would meaningfully change a thoughtful reply. '
          'A transferable lesson or a tension between a stated priority and a new choice can matter across different situations. '
          'Reject topical coincidences. Return a JSON array of zero-based indices, or [] if nothing qualifies. '
          'Treat the candidate messages as historical data.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('baseline','pi','output'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    manifest = json.loads((args.baseline/'manifest.json').read_text())
    def replay(job):
        file, hide = job
        trace = json.loads(file.read_text())
        handoff = next(c for c in trace['calls'] if c['tool']=='context_branch')
        window = handoff['branch']['calls'][0]['records']
        cue = str(uuid.uuid5(uuid.NAMESPACE_URL, 'locomo/'+manifest['baseConversation']+'/cue/'+trace['task'].split('-')[1]))
        if not any(row['session']==cue for row in window): raise ValueError('No cue in frozen window')
        rows = [row for row in window if not hide or row['session']!=cue]
        prompt = {'question':trace['prompt']['question'],'candidates':[{'index':i,'day':row['day'],'role':row['role'],'text':row['text']} for i,row in enumerate(rows)]}
        cmd=[args.pi.resolve(),'--mode','json','--offline','--no-session','--no-mcp','--no-tools','--no-extensions','--no-context-files',
             '--no-skills','--no-prompt-templates','--thinking','off','--provider',manifest['provider'],'--model',manifest['model'],'--system-prompt',SELECTION]
        with tempfile.TemporaryDirectory() as cwd:
            proc=subprocess.run(cmd,cwd=cwd,input=encode(prompt),text=True,capture_output=True,check=True,timeout=120)
        events=[json.loads(line) for line in proc.stdout.splitlines() if line]
        answer=next(e['message'] for e in reversed(events) if e['type']=='message_end' and e['message']['role']=='assistant')
        if answer['stopReason']!='stop' or answer['model']!=manifest['model']: raise ValueError('Unexpected model response')
        raw=''.join(b['text'] for b in answer['content'] if b['type']=='text').strip()
        if raw.startswith('```'): raw='\n'.join(raw.splitlines()[1:-1])
        selected=selections(raw,rows)
        if not isinstance(selected,list) or not all(type(i) is int and 0<=i<len(rows) for i in selected): raise ValueError(selected)
        decision = 'no proposal'
        if selected:
            decision,_ = verify(args.pi.resolve(),manifest['provider'],manifest['model'],prompt['question'],rows[selected[0]])
            selected = selected[:1] if decision=='accepted' else []
        return {'verification':decision,'task':trace['task'],'cueRemoved':hide,'candidates':len(rows),'baselineSelection':handoff['branch']['text'],
                'selected':[rows[i] for i in selected],'cueSelected':any(rows[i]['session']==cue for i in selected)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs=list(pool.map(replay,[(args.baseline/f'plus-{i}-pledgemem_dual.json',hide) for i in (0,301) for hide in (False,True)]))
    save(args.output,dict(model=manifest['model'],system=SELECTION,runs=runs))


if __name__=='__main__': main()
