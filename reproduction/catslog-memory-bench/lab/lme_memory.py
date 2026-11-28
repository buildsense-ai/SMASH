"""Read natural-language Diary entries and verified Pi session evidence."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import tempfile
import sqlite3
import shutil
import sys

from obelisk_memory import cli
from run import create_index, digest, encode, pack, ranked


def native_text(message):
    content = message['content']
    return content if isinstance(content, str) else content[0]['text']


def build_graph(state, notes):
    corpus = state/'obelisk/.pi/agent/sessions/--longmemeval--'
    database = state/'lme.sqlite'
    with tempfile.NamedTemporaryFile(dir=state, suffix='.sqlite') as staged, closing(sqlite3.connect(staged.name)) as db, db:
        db.execute('CREATE TABLE origin(pin TEXT PRIMARY KEY, path TEXT, entry TEXT, hash TEXT, session TEXT)')
        db.execute('CREATE TABLE execution(session TEXT, entry TEXT, parent TEXT, role TEXT)')
        documents, nodes = [], []
        for session in notes:
            anchors = {}
            lines = (corpus/session['file']).read_text().splitlines()
            assert json.loads(lines[0])['id'] == session['session']
            for line in lines[1:]:
                entry = json.loads(line)
                msg = entry['message']
                text = native_text(msg)
                sha = hashlib.sha256(text.encode()).hexdigest()
                pin = 'M-' + digest([session['session'], entry['id'],sha])[:20]
                date = datetime.fromtimestamp(msg['timestamp']/1000, timezone.utc).strftime('%Y-%m-%d %H:%M')
                node = {'id':entry['id'], 'session':session['session'], 'day':date, 'role':msg['role'], 'pin':pin}
                nodes.append({**node, 'text':text[:600]})
                db.execute('INSERT INTO execution VALUES (?,?,?,?)',(session['session'],entry['id'],entry['parentId'],msg['role']))
                db.execute('INSERT INTO origin VALUES (?,?,?,?,?)',(pin,session['file'],entry['id'],sha,session['session']))
                anchors[entry['id']] = (node, text)
            for quote in session['notes']:
                node, text = anchors[quote['entry']]
                assert quote['text'] and quote['text'] in text
                documents.append({'id':node['id'],'session':node['session'],'day':node['day'],'role':node['role'],
                                  'anchor':node['pin'],'text':quote['text']})
        create_index(db,'nodes',nodes)
        create_index(db,'diary',documents)
        db.commit()
        # Publish after all indexed rows and source pins have committed.
        shutil.copyfile(staged.name, database.with_suffix('.new'))
        database.with_suffix('.new').replace(database)
    return database


def read_source(db, state, pin):
    origin = db.execute('SELECT path,entry,hash,session FROM origin WHERE pin=?',(pin,)).fetchone()
    if origin is None: return []
    path,ident,sha,session = origin
    lines=(state/'obelisk/.pi/agent/sessions/--longmemeval--'/path).read_text().splitlines()
    assert json.loads(lines[0])['id']==session
    entry=next(e for e in map(json.loads,lines[1:]) if e['id']==ident)
    msg=entry['message']; text=native_text(msg)
    if hashlib.sha256(text.encode()).hexdigest()!=sha: raise ValueError('Pinned content changed')
    return [{'id':ident,'session':session,'pin':pin,'role':msg['role'],
             'day':datetime.fromtimestamp(msg['timestamp']/1000,timezone.utc).strftime('%Y-%m-%d %H:%M'),
             'text':text[:3000], 'truncated':len(text)>3000}]


def evidence_window(state, seeds, queries, budget=12288):
    """Interleave seed-session openings and independent keyword rankings under one byte cap."""
    with closing(sqlite3.connect((state/'lme.sqlite').as_uri()+'?mode=ro', uri=True)) as db:
        lanes = [seeds]
        openings = []
        for pin in seeds:
            row = db.execute('SELECT session FROM origin WHERE pin=?', (pin,)).fetchone()
            if row:
                first = db.execute('SELECT pin FROM origin WHERE session=? ORDER BY rowid LIMIT 1', row).fetchone()
                openings.append(first[0])
        lanes.append(openings)
        for query in queries:
            hits = ranked(db, 'nodes', query, 48)
            # Preserve topical coverage before spending bytes on repeated turns from the same session.
            first, rest, sessions = [], [], set()
            for hit in hits:
                (rest if hit['session'] in sessions else first).append(hit['pin'])
                sessions.add(hit['session'])
            lanes.append(first + rest)
        seen, records = set(), []
        for candidates in zip_longest(*lanes):
            for pin in candidates:
                if pin is None or pin in seen:
                    continue
                seen.add(pin)
                source, = read_source(db,state,pin)
                if len(source['text']) > 600:
                    source.update(text=source['text'][:600], truncated=True)
                if len(encode(records + [source]).encode()) <= budget:
                    records.append(source)
        return records


def search(mode, path, query, budget):
    provenance = None
    if mode == 'window':
        queries = json.loads(query)
        if not isinstance(queries,list) or not 1 <= len(queries) <= 4 or not all(isinstance(q,str) and 0 < len(q) <= 192 for q in queries):
            raise ValueError('Invalid evidence queries')
        return {'records':evidence_window(path,json.loads(os.environ['LAB_SEEDS']),queries,budget)}
    if mode == 'obelisk':
        args=['--search',query,'--source','pi','--limit','6','--context-limit','0','--snippet-tokens','64']
        hits=cli(os.environ['LAB_OBELISK'],path/'obelisk',*args)
        rows=[]
        for hit in hits:
            msg=hit['message']; session=hit['session']['id'].split(':')[1]
            rows.append({'id':msg['uuid'],'session':session,'day':msg['timestamp'],'role':msg['role'],'text':msg['text']})
        provenance={'args':args,'hitCount':len(hits)}
    else:
        with closing(sqlite3.connect((path/'lme.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
            if mode == 'sources':
                pins = json.loads(query)
                if not isinstance(pins,list) or len(pins)>12: raise ValueError('Invalid source batch')
                rows = [row for pin in pins for row in read_source(db,path,pin)]
            elif mode == 'source': rows=read_source(db,path,query)
            else: rows=ranked(db,'nodes' if mode=='nodes' else 'diary',query,6)
    records,_=pack([],rows,max(0,budget-2))
    result={'records':records}
    if provenance: result['obelisk']=provenance
    return result


if __name__=='__main__':
    state,budget,query,*extra=sys.argv[1:]
    mode=extra[0] if extra else os.environ['LME_READER_MODE']
    print(encode(search(mode,Path(state),query,int(budget))))
