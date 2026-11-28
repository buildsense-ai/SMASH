"""Summarise the v4 pilot: held-out diary vs dual v4, and dual v4 vs v3 arms on the tuning cases."""
from collections import Counter
from math import comb
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent;v3=root.parent/'locomo-plus-401-ds-gemini'
items=json.loads((root/'recovery/plus/data/locomo_plus.json').read_text())
load=lambda p:json.loads(p.read_text())

def score(run,i,arm):
    p=run/'grades'/f'plus-{i}-{arm}.json'
    return load(p)['score'] if p.exists() else None

def sign_test(wins,losses):
    n=wins+losses;k=min(wins,losses)
    return min(1.0,2*sum(comb(n,j) for j in range(k+1))/2**n) if n else 1.0

def branch(i):
    p=root/'predictions'/f'plus-{i}-pledgemem_dual.json'
    if not p.exists():return None
    r=load(p);hook=next(c for c in r['calls'] if c['tool']=='context_branch');b=hook['branch']
    cue=[l.split(': ',1)[1][:40] for l in items[i]['cue_dialogue'].splitlines()]
    delivered=[x for x in hook['records'] if any(c in x['text'] for c in cue)]
    return dict(status=b['status'],ms=b.get('ms'),verdict=(b.get('verification') or {}).get('decision'),
                cue=bool(delivered),wrong=len(hook['records'])-len(delivered),mainMs=r.get('ms'),completed=b.get('completedTools'))

def compare(name,ids,a,b):
    pairs=[(x,y) for x,y in ((a(i),b(i)) for i in ids) if x is not None and y is not None]
    wins=sum(y>x for x,y in pairs);losses=sum(x>y for x,y in pairs)
    print(f'{name}: n={len(pairs)}  {sum(x for x,_ in pairs)} -> {sum(y for _,y in pairs)}  '
          f'(+{wins}/-{losses}, sign p={sign_test(wins,losses):.3f})')

def branches(name,ids):
    rows=[r for r in map(branch,ids) if r]
    if not rows:return
    print(f'{name} branch: {dict(Counter(r["status"] for r in rows))}  verdicts {dict(Counter(r["verdict"] for r in rows))}')
    print(f'  cue delivered {sum(r["cue"] for r in rows)}/{len(rows)}  wrong records {sum(r["wrong"] for r in rows)}  '
          f'branch ms median {statistics.median(r["ms"] for r in rows if r["ms"])}  main ms median {statistics.median(r["mainMs"] for r in rows if r["mainMs"])}')
    stalls=Counter(tuple(r['completed'] or ()) for r in rows if r['status']=='timeout')
    if stalls:print('  timeouts by completed tools',dict(stalls))

held=load(root/'heldout-ids.json');tune=load(root/'tuning-ids.json')
compare('held-out  diary -> dual v4',held,lambda i:score(root,i,'pledgemem_diary'),lambda i:score(root,i,'pledgemem_dual'))
branches('held-out',held)
compare('tuning    dual v3 -> dual v4',tune,lambda i:score(v3,i,'pledgemem_dual'),lambda i:score(root,i,'pledgemem_dual'))
compare('tuning    diary v3 -> dual v4',tune,lambda i:score(v3,i,'pledgemem_diary'),lambda i:score(root,i,'pledgemem_dual'))
branches('tuning',tune)
for rel in ('causal','state','goal','value'):
    ids=[i for i in held if items[i]['relation_type']==rel]
    compare(f'  held-out {rel:6}',ids,lambda i:score(root,i,'pledgemem_diary'),lambda i:score(root,i,'pledgemem_dual'))
