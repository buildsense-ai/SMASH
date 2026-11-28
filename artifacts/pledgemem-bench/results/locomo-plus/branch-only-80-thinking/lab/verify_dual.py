"""Verify a live four-arm report. Run against the synthetic orchard suite.

A Diary-only result must never see source tools. A branch result must originate
in a separate, metered Pi run with only pinned seeds and the user's question.
In the detail case, trace the actual returned receipt to an observed source read.
"""
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
runs = report['runs']
assert len(runs) == 16 and all(r['status'] == 'answered' for r in runs)
assert len({(r['case'], r['arm']) for r in runs}) == 16
for run in runs:
    branches = [c['branch'] for c in run['calls'] if 'branch' in c]
    assert run['tokens'] == run['mainTokens'] + sum(b['tokens'] for b in branches)
    if run['arm'] != 'pledgemem_dual':
        assert not branches
    seen = set()
    for call in run['calls']:
        if call['tool'] == 'search_memory':
            seen.update(row['anchor'] for row in call['records'] if 'anchor' in row)
        if 'branch' in call:
            branch = call['branch']
            assert set(branch['input']) == {'question', 'seeds'}
            assert set(branch['input']['seeds']) <= seen
            assert all(c['tool'] in ('search_nodes', 'read_source') for c in branch['calls'])
            reads = {row['pin']: row for c in branch['calls'] if c['tool'] == 'read_source' for row in c['records']}
            for record in call['records']:
                source = reads[record['pin']]
                assert all(source[k] == v for k, v in record.items())
detail = next(r for r in runs if r['arm'] == 'pledgemem_dual' and r['case'] == 'detail')
assert any(c.get('branch', {}).get('input', {}).get('seeds') and
                                 any(row.get('receipt') == 'ACK-217' for row in c['records']) for c in detail['calls'])
assert detail['correct'] == (json.loads(detail['text']) == {'value': 'ACK-217', 'cite': 'E4'})
if len(sys.argv) > 2:
    from native_graph import project
    from run import digest

    folder = Path(sys.argv[2])
    graph, _ = project(folder / 'corpus')
    assert digest(graph) == report['graphHash'] == digest(json.loads((folder / 'graph.json').read_text()))
    for run in runs:
        snapshots = folder / run['sessionId']
        sessions = list(snapshots.glob('*-sessions/*.jsonl'))
        by_id = {}
        for file in sessions:
            header, *entries = [json.loads(line) for line in file.read_text().splitlines()]
            assert header['type'] == 'session' and header['version'] == 3
            by_id[header['id']] = entries
        main = by_id[run['sessionId']]
        results = {e['message']['toolCallId']: e['message'] for e in main
                   if e.get('message', {}).get('role') == 'toolResult'}
        for call in run['calls']:
            if 'branch' not in call:
                continue
            handoff = call['handoff']
            assert handoff['event'] == 'context' and handoff['sessionId'] == run['sessionId']
            pins = {row['anchor'] for cid in handoff['toolCalls'] for block in results[cid]['content']
                    for row in json.loads(block['text'])}
            assert set(handoff['seeds']) == pins == set(call['branch']['input']['seeds'])
            child = by_id[call['branch']['sessionId']]
            assert child is not main
            user, = [e['message'] for e in child if e.get('message', {}).get('role') == 'user']
            content = user['content']
            assert json.loads(content if isinstance(content, str) else content[0]['text']) == call['branch']['input']
    print('PASS: graph rebuilt from Pi JSONL and hook handoffs matched parent/child sessions')
print('PASS: 16 live runs, verified pinned evidence delivery and token accounting. Receipt answer correct:', detail['correct'])
