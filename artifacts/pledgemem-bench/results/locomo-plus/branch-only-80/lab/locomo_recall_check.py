"""Exercise a real Branch timeout and a normal dual run on copied LoCoMo states."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

from agent_bench import invoke
from run import encode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    root=args.baseline.resolve()
    config=json.loads((root/'config.json').read_text())
    recovery=root/'recovery'
    pi=str(recovery/'pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js')
    settings=SimpleNamespace(lme=True,model=config['model'],provider=config['provider'],obelisk=str(recovery/'obelisk/node_modules/@obelisk-apps/cli/dist/cli/src/obelisk.js'))
    os.environ.update(PI_CODING_AGENT_DIR=str(recovery/'config'),LAB_BRANCH_MODE='bounded',LAB_CONTEXTUAL_RECALL='1')
    rows=[]
    with tempfile.TemporaryDirectory() as scratch:
        folder=Path(scratch)
        for task,limit in [('plus-50','0.05'),('plus-130','35'),('original-conv-26-0','35')]:
            prompt=json.loads((root/'predictions'/f'{task}-pledgemem_dual.json').read_text())['prompt']
            state=folder/task
            shutil.copytree(root/'states'/(task if task.startswith('plus-') else 'conv-26'),state)
            cwd=folder/(task+'-session'); cwd.mkdir()
            os.environ['LAB_BRANCH_SECONDS']=limit
            result=invoke(pi,settings,'pledgemem_dual',encode(prompt),cwd,state)
            branch=next(c for c in result['calls'] if c['tool']=='context_branch')
            diary=next(c for c in result['calls'] if c['tool']=='context_diary')
            assert result['status']=='answered' and result['text'] and diary['records'], result
            if task=='plus-50':
                assert branch['branch']['status']=='timeout' and branch['error'] and not branch['records']
            if task.startswith('original-'):
                assert branch['branch']['status']=='answered' and branch['records'], result
            rows.append({'task':task,'branchLimitSeconds':float(limit),'status':result['status'],'branchStatus':branch['branch']['status'],
                         'calls':[{'tool':c['tool'],'arguments':c['args'],'count':len(c['records'])} for c in result['calls']],
                         'answer':result['text'],'elapsedMs':result['ms']})
    args.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()
