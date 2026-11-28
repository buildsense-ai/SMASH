"""Launch the bounded Pi Memory Branch and validate its chosen citation."""
from argparse import Namespace
import json
import os
from pathlib import Path
import sys

from agent_bench import invoke
from branch_selection import selections
from branch_verify import verify
from run import encode


def main():
    seeds = json.loads(sys.argv[1])
    budget = int(sys.argv[2])
    request = {'question': os.environ['LAB_QUESTION'], 'seeds': seeds}
    args = Namespace(obelisk='', provider=os.environ['LAB_PROVIDER'], model=os.environ['LAB_MODEL'],
                     lme=os.environ.get('LAB_LME') == '1')
    os.environ['LAB_SEEDS'] = encode(seeds)
    trace = invoke(os.environ['LAB_PI'], args, 'branch', encode(request), Path.cwd(), Path(os.environ['LAB_GRAPH']))
    trace['input'] = request
    records = []
    if trace['status'] == 'answered':
        try:
            choice = json.loads(trace['text'])
        except ValueError:
            choice = None
        if args.lme and os.environ.get('LAB_BRANCH_MODE') == 'bounded':
            source_call = next((call for call in trace['calls'] if call['tool']=='collect_evidence' and not call['error']), None)
            sources = source_call['records'] if source_call else []
            if os.environ.get('LAB_CONTEXTUAL_RECALL') == '1':
                try:
                    if source_call is None:
                        raise ValueError('Missing source read')
                    choice = selections(trace['text'], sources)
                except ValueError as exc:
                    trace.update(status='invalid selection', selectionError=str(exc))
                    choice = []
            if isinstance(choice,list):
                for index in choice:
                    if type(index) is int and 0 <= index < len(sources):
                        source = sources[index]
                        if source not in records and len(encode(records+[source]).encode()) <= budget:
                            records.append(source)
        elif args.lme and os.environ.get('LAB_BATCH_BRANCH') == '1' and isinstance(choice,dict):
            sources = {row['pin']:row for call in trace['calls'] if call['tool'] in ('read_sources','read_source') and not call['error'] for row in call['records']}
            selected = choice.get('citations')
            seen = set()
            for item in selected if isinstance(selected,list) else []:
                if not isinstance(item,dict): continue
                pin, quote = item.get('pin'), item.get('quote')
                if not isinstance(pin,str) or pin not in sources or pin in seen: continue
                source = sources[pin]
                if not isinstance(quote,str) or not quote.strip() or quote not in source['text']: continue
                citation = {key:source[key] for key in ('session','id','pin','day','role')}
                citation['text'] = quote
                if len(encode(records+[citation]).encode()) <= budget:
                    records.append(citation)
                    seen.add(pin)
        elif isinstance(choice, dict):
            field = choice.get('field')
            for call in trace['calls']:
                if call['tool'] != 'read_source' or call['error']:
                    continue
                for row in call['records']:
                    if row['pin'] == choice.get('pin') and isinstance(field, str) and field in row:
                        citation = {k: row[k] for k in ('id', 'pin', 'day', field)}
                        if len(encode([citation]).encode()) <= budget:
                            records = [citation]
    if os.environ.get('LAB_VERIFY_DISCLOSURE') == '1' and records:
        decision, tokens = verify(os.environ['LAB_PI'], args.provider, args.model, request['question'], records[0],
                                  timeout=float(os.environ.get('LAB_VERIFY_SECONDS', '15')))
        trace['verification'] = {'decision':decision,'tokens':tokens,'proposedPins':[r['pin'] for r in records]}
        trace['tokens'] = (trace.get('tokens') or 0) + (tokens or 0)
        records = records[:1] if decision=='accepted' else []
        if decision not in ('accepted','rejected'):
            trace['status'] = 'verification '+decision
    print(encode({'records': records, 'branch': trace}))


if __name__ == '__main__':
    main()
