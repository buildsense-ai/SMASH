"""Grade frozen Pi answers using LongMemEval's pinned prompt and supported Llama judge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import ast

from openai import OpenAI
from lme_prepare import selected, save

OFFICIAL_SCRIPT = 'ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251'
MODEL = 'meta-llama/llama-3.1-70b-instruct'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','answers','scorer','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args=parser.parse_args()
    if hashlib.sha256(args.scorer.read_bytes()).hexdigest()!=OFFICIAL_SCRIPT:
        raise ValueError('Unexpected upstream evaluate_qa.py')
    # The upstream prompt function is pure. Load just that function so scoring
    # doesn't require the upstream CLI's unrelated NumPy/tqdm/backoff imports.
    tree = ast.parse(args.scorer.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'get_anscheck_prompt']
    namespace = {}
    exec(compile(tree, str(args.scorer), 'exec'), namespace)
    prompt = namespace['get_anscheck_prompt']
    report=json.loads((args.answers/'summary.json').read_text())
    case=selected(args.data,report['type'],report['case']); assert case['question_id']==report['case']
    from agent_bench import ARMS
    offsets = report['offsets'] if report.get('protocol') == 'live-wait-v1' else [None,0,5,30,120]
    expected = {(arm,offset) for arm in ARMS for offset in offsets}
    actual = {(r['arm'],r['offsetSeconds']) for r in report['runs']}
    if actual != expected or len(report['runs']) != len(expected):
        raise ValueError('Missing or duplicate comparison runs')
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:
        key=json.loads((Path.home()/'.pi/agent/auth.json').read_text())['openrouter']['key']
    client=OpenAI(base_url='https://openrouter.ai/api/v1',api_key=key,timeout=45,max_retries=2)
    def label(row):
        if row['status']!='answered': return {**row,'judgeText':None,'correct':False}
        question=prompt(case['question_type'],case['question'],case['answer'],row['text'],case['question_id'].endswith('_abs'))
        response=client.chat.completions.create(model=MODEL,messages=[{'role':'user','content':question}],n=1,temperature=0,max_tokens=10)
        assert response.model==MODEL
        verdict=response.choices[0].message.content.strip()
        result=dict(row,judgeText=verdict,correct='yes' in verdict.lower())
        name='full' if row['offsetSeconds'] is None else f"t{row['offsetSeconds']}"
        trace=json.loads((args.answers/f"{name}-{row['arm']}.json").read_text())
        result['branchCalls']=sum(c['tool'] in ('ask_branch', 'context_branch') for c in trace['calls'])
        return result
    with ThreadPoolExecutor(max_workers=4) as pool: report['runs']=list(pool.map(label,report['runs']))
    for row in report['runs']:
        row['correctWithin30s'] = bool(row['correct'] and row['within30s'])
    report.update(reference=case['answer'],officialJudge={'model':MODEL,'endpoint':'OpenRouter','promptAndYesRule':'upstream evaluate_qa.py',
                  'scriptSha256':OFFICIAL_SCRIPT,'scorerCommit':'9e0b455f4ef0e2ab8f2e582289761153549043fc'})
    save(args.output,report)


if __name__=='__main__': main()
