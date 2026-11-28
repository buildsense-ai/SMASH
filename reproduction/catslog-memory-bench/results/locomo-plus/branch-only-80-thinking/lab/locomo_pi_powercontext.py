"""Add the native Pi + PowerContext arm to a frozen LoCoMo-Plus run with prepared scopes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

from agent_bench import invoke
from locomo_controls import REVISION, digest, save
from run import encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('server_scratch', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--url', default='http://127.0.0.1:39670')
    args = parser.parse_args()
    root = args.work.resolve()
    donor = root/'powercontext-ds/run'
    runtime = root/'recovery'
    receipts = args.server_scratch/'receipts.jsonl'
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    predictions = out/'predictions'
    predictions.mkdir(exist_ok=True)
    ext = 'integrations/pi/plugins/powercontext/extensions/powercontext.ts'
    config = json.loads((root/'config.json').read_text())
    revision = subprocess.check_output(['git','-C',args.checkout,'rev-parse','HEAD'],text=True).strip()
    if revision != REVISION or subprocess.call(['git','-C',args.checkout,'diff','--quiet','HEAD','--','integrations/pi/plugins/powercontext']):
        raise ValueError('Checkout differs from the pinned PowerContext plugin')
    binary = str(runtime/'pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js')
    os.environ['PI_CODING_AGENT_DIR'] = str(runtime/'config')
    run = json.loads((donor/'run.json').read_text())
    ingested = json.loads((donor/'ingestion.json').read_text())
    scopes = {r['case_id']:r['scope_id'] for r in map(json.loads,(donor/'observations.jsonl').read_text().splitlines()) if r.get('scope_id')}
    identity = dict(revision=revision, donorSHA256=digest((donor/'run.json').read_text()), model=config['model'],
                    provider=config['provider'], pi=subprocess.check_output([binary,'--version'],text=True).strip(),
                    capturePrompts=False, tools=['pc_search'], cases=run['selection']['case_ids'])
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text()) != identity:
        raise ValueError('Incompatible run directory')
    save(out/'manifest.json',identity)
    def answer(case):
        scope = scopes.get(case)
        task = 'plus-'+str(int(case.split(':')[1]))
        state = ingested.get(scope,{})
        expected = next(v['session_count'] for k,v in run['selection']['histories'].items() if k.endswith(':'+case))
        if state.get('status') != 'ok' or state.get('session_count') != expected:
            return dict(case=case,status='ingestion incomplete')
        prompt = json.loads((root/'predictions'/f'{task}-plain.json').read_text())['prompt']
        dest = predictions/f'{task}-pi_powercontext.json'
        if dest.exists():
            old = json.loads(dest.read_text())
            if old['status'] == 'answered' and old['prompt']==prompt and old['scope']==scope:
                return dict(case=case,status='answered')
        settings = SimpleNamespace(**{k:config[k] for k in ('model','provider')}, lme=True, obelisk='',
                                   powercontext_url=args.url, powercontext_scope=scope,
                                   powercontext_extension=(args.checkout/ext).resolve())
        offset = receipts.stat().st_size if receipts.exists() else 0
        with tempfile.TemporaryDirectory() as cwd:
            row = invoke(binary,settings,'pi_powercontext',encode(prompt),cwd,root)
            diagnostics = Path(cwd)/'plugin-diagnostics.jsonl'
            diagnostics = diagnostics.read_text().splitlines() if diagnostics.exists() else []
        matching = []
        if receipts.exists():
            with receipts.open('rb') as stream:
                stream.seek(offset)
                for line in stream:
                    rec = json.loads(line)
                    if rec['request'].get('scope_id')==scope and rec['request'].get('query')==encode(prompt):
                        matching.append(rec['response'])
        if len(matching)!=1 or matching[0].get('schema')!='powercontext.prepared-context.v1' or diagnostics:
            row['status']='plugin recall failed'
        row.update(task=task,arm='pi_powercontext',scope=scope,prompt=prompt,prepared=matching,diagnostics=diagnostics)
        save(dest,row)
        return dict(case=case,status=row['status'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(answer,identity['cases']))
    print(json.dumps(result))
    return int(any(r['status']!='answered' for r in result))


if __name__=='__main__':
    raise SystemExit(main())
