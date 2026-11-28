"""Replay frozen Branch windows and compare annotated source-turn coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
import uuid

from lme_memory import evidence_window
from lme_wait import CORPUS
from locomo_grade import ORIGINAL, delivered, evidence_metrics, identities, published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=args.baseline.resolve()
    base=json.loads(published(root/'recovery/original',ORIGINAL,'data/locomo10.json'))[0]
    key=base['sample_id']; state=root/'states'/key
    files=identities(state/CORPUS)
    sources={str(uuid.uuid5(uuid.NAMESPACE_URL,f'locomo/{key}/{i}')):[t['dia_id'] for t in base['conversation'][f'session_{i+1}']] for i in range(len(files))}
    def metrics(records, evidence):
        hits=delivered({'arm':'pledgemem_dual','calls':[{'records':records,'error':False}]},files,sources)
        return evidence_metrics(evidence,hits)
    cases=[]
    totals=Counter()
    for i,q in enumerate(base['qa']):
        if q['category']==5: continue
        task=f'original-{key}-{i}'
        trace=json.loads((root/'predictions'/f'{task}-pledgemem_dual.json').read_text())
        for call in trace['calls']:
            for nested in call.get('branch',{}).get('calls',[]):
                if nested['tool']!='collect_evidence' or nested['error']: continue
                old=metrics(nested['records'],q['evidence'])
                new=metrics(evidence_window(state,call['handoff']['seeds'],nested['args']['queries']),q['evidence'])
                for name, data in [('before',old),('after',new)]:
                    totals[name+'Any']+=bool(data['deliveredEvidence'])
                    totals[name+'All']+=data['allAnnotatedTurnsDelivered'] is True
                cases.append({'task':task,'before':old,'after':new})
    args.output.write_text(json.dumps({'unit':'Annotated turns in the Branch candidate window','windows':len(cases),
                                     'summary':totals,'cases':cases},indent=2)+'\n')


if __name__=='__main__': main()
