"""Audit the evidence that reached each main Pi after LongMemEval scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import uuid

from lme_prepare import SHA, save
from lme_wait import CORPUS


def evidence_map(case, prepared):
    gold_sessions = set(case['answer_session_ids'])
    evidence = {}
    entry_lookup = {}
    for i, (session_id, history) in enumerate(zip(case['haystack_session_ids'], case['haystack_sessions'], strict=True)):
        native_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f'longmemeval/session/{i}'))
        if session_id in gold_sessions:
            evidence[native_id] = {'sessionIndex': i, 'datasetSessionId': session_id,
                                   'annotatedTurns': [j for j, msg in enumerate(history) if msg.get('has_answer')]}
    for file in (prepared/'final'/CORPUS).glob('*.jsonl'):
        header, *entries = map(json.loads, file.read_text().splitlines())
        sid = header['id']
        for j, entry in enumerate(entries):
            entry_lookup[(sid, entry['id'])] = j
    return evidence, entry_lookup


def audit(case, path):
    report = json.loads((path/'graded.json').read_text())
    if report['case'] != case['question_id'] or report['question']['question'] != case['question']:
        raise ValueError('Mismatched official case')
    manifest = json.loads((path/'prepared/manifest.json').read_text())
    gold, entries = evidence_map(case, path/'prepared')
    rows = []
    for run in report['runs']:
        trace = json.loads((path/'answers'/f"t{run['offsetSeconds']}-{run['arm']}.json").read_text())
        if run['arm'] != 'plain' and trace['status'] == 'answered' and trace['requiredCut'] != trace['servedCut']:
            raise ValueError('Main received the wrong history cut')
        matched_sessions, matched_turns = set(), set()
        excerpts = []
        calls = []
        for call in trace['calls']:
            info = {'tool':call['tool'],'args':call['args'],'error':call['error'], 'deliveredRecords':len(call['records'])}
            if 'branch' in call:
                branch = call['branch']
                info.update(branchStatus=branch['status'], branchTools=[{'tool':nested['tool'], 'records':len(nested['records']),
                             'error':nested['error']} for nested in branch['calls']])
                if any(nested['tool'] == 'collect_evidence' for nested in branch['calls']):
                    opened = [row for nested in branch['calls'] if nested['tool'] == 'collect_evidence'
                              and not nested['error'] for row in nested['records']]
                    if any(row not in opened for row in call['records']):
                        raise ValueError('Branch handed off a record outside its evidence window')
                    info['verifiedSourceCount'] = len(call['records'])
                    info['queries'] = [nested['args']['queries'] for nested in branch['calls']
                                       if nested['tool'] == 'collect_evidence']
            calls.append(info)
            if call['error']:
                continue
            for record in call['records']:
                sid = record.get('session')
                if sid is None:
                    # Branch handoff contains an observed source pin and entry ID.
                    sid = next((src['session'] for nested in call.get('branch',{}).get('calls',[])
                                if nested['tool']=='read_source' and not nested['error']
                                for src in nested['records'] if src.get('pin')==record.get('pin') and
                                src['id']==record['id']), None)
                if sid not in gold:
                    continue
                source = gold[sid]; index = source['sessionIndex']
                matched_sessions.add(index)
                entry = record['id']
                if run['arm']=='obelisk':
                    match = re.search(r':entry:(\d+):message:block:',entry)
                    if not match: raise ValueError(f'Unexpected Obelisk UUID {entry}')
                    turn = int(match.group(1))-1
                else:
                    turn = entries[sid, entry]
                if turn in source['annotatedTurns']:
                    matched_turns.add((index,turn))
                    excerpt = {'sessionIndex':index,'turn':turn,'tool':call['tool'],'text':record.get('text','')}
                    if excerpt not in excerpts: excerpts.append(excerpt)
        rows.append({**run, 'calls':calls, 'goldSessionsDelivered':sorted(matched_sessions),
                     'annotatedTurnsDelivered':sorted(matched_turns), 'deliveredExcerpts':excerpts})
    return {'id':case['question_id'],'question':case['question'],'reference':case['answer'],
            'sessions':manifest['sessions'],'turns':manifest['turns'],'goldSessions':list(gold.values()),
            'pi':report['pi'],'model':report['model'],'obelisk':report['obelisk'],'judge':report['officialJudge'],
            'publications':report['publications'],'priorPreparation':manifest['phases']['prefix'], 'runs':rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True); parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with args.data.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA: raise ValueError('Dataset checksum mismatch')
    dataset=json.loads(args.data.read_text())
    candidates=[c for c in dataset if c['question_type']=='multi-session' and not c['question_id'].endswith('_abs')]
    cases=sorted(candidates,key=lambda c:-len(set(c['answer_session_ids'])))[:2]
    results=[audit(case,args.root/case['question_id']) for case in cases]
    counts = {len(case['runs']) // 4 for case in results}
    if len(counts) != 1:
        raise ValueError('Inconsistent replicate count across cases')
    save(args.output,{'suite':'LongMemEval-S cleaned','datasetSha256':SHA,
                      'selection':'First two answerable multi-session questions sorted by descending distinct gold session count, ties in dataset order.',
                      'evidenceMetric':'Counts annotated sessions and turns represented in tool results actually delivered to the main Pi. Excerpts can be partial.',
                      'protocol':'live-wait-v1','answersPerArmPerCase':counts.pop(),'cases':results})


if __name__=='__main__': main()
