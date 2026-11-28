"""Build the lab's three linked graphs from successful, call-bound Pi outputs."""
import json

from run import build_layers


def project(directory):
    execution, edges, history, origins = [], [], [], {}
    for file in sorted(directory.glob('*.jsonl')):
        header, *entries = [json.loads(line) for line in file.read_text().splitlines()]
        session = header['id']
        by_id = {}
        for entry in entries:
            key = f"{session}/{entry['id']}"
            parent = entry['parentId']
            if parent is not None:
                if parent not in by_id:
                    raise ValueError('Unknown session parent')
                edges.append({'from': f'{session}/{parent}', 'to': key, 'kind': 'parent'})
            by_id[entry['id']] = entry
            msg = entry.get('message', {})
            execution.append({'id': key, 'kind': msg.get('role', entry['type'])})
            if msg.get('role') != 'toolResult' or msg.get('toolName') != 'ledger_read' or msg['isError']:
                continue
            # Resolve on this ancestry only. Never infer a call by file adjacency.
            while parent is not None:
                ancestor = by_id[parent]
                am = ancestor.get('message', {})
                if am.get('role') == 'assistant' and any(b.get('type') == 'toolCall' and
                        b['id'] == msg['toolCallId'] and b['name'] == msg['toolName'] for b in am['content']):
                    break
                parent = ancestor['parentId']
            if parent is None:
                raise ValueError('Source result has no matching call')
            edges.append({'from': f'{session}/{parent}', 'to': key, 'kind': 'call_result', 'callId': msg['toolCallId']})
            row = json.loads(msg['content'][0]['text'])
            if row['id'] in origins:
                raise ValueError('Duplicate fixture evidence')
            history.append(row)
            origins[row['id']] = {'session': session, 'entry': entry['id'], 'file': file.name,
                                  'block': 0, 'callId': msg['toolCallId']}
    memory, heads = build_layers(history)
    docs, links, mappings = [], [], []
    for node in memory:
        body, pin = node['body'], node['pin']
        node['origin'] = origins[body['id']]
        mappings.append({'from': pin, 'kind': 'derived_from', 'to': f"{node['origin']['session']}/{node['origin']['entry']}"})
        docs.append({**body, 'doc': f"D-{body['day']}/{pin}", 'anchor': pin})
        if node['replaces']:
            old = next(d for d in docs if d['anchor'] == node['replaces'])
            links.append({'from': docs[-1]['doc'], 'to': old['doc'], 'kind': 'corrects'})
    return {'execution': {'nodes': execution, 'edges': edges},
            'memory': {'nodes': memory, 'mappings': mappings, 'edges': [
                {'from': n['pin'], 'to': n['replaces'], 'kind': 'replaces'} for n in memory if n['replaces']]},
            'diary': {'entries': docs, 'links': links, 'heads': [r['anchor'] for r in heads]}}, history


def diary_closures(diary):
    # 'corrects' discloses both ends. Overlapping closures share their rows.
    by_doc = {d['doc']: d for d in diary['entries']}
    for item in diary['entries']:
        if item['anchor'] not in diary['heads']:
            continue
        found, queue = {}, [item['doc']]
        while queue:
            doc = queue.pop()
            if doc in found:
                continue
            found[doc] = by_doc[doc]
            for edge in diary['links']:
                if doc in (edge['from'], edge['to']):
                    queue.extend([edge['from'], edge['to']])
        yield item, list(found.values())
