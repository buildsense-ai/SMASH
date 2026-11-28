"""Exit 0 when every given Magpie model answers a 1-token probe (no route substitution)."""
import json, sys, urllib.request, urllib.error
from pathlib import Path
p = json.loads((Path.home()/'.pi/agent/models.json').read_text())['providers']['magpie']
for model in sys.argv[1:]:
    body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': 'ok'}], 'max_tokens': 1}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(p['baseUrl']+'/chat/completions', data=body, headers={
            'Authorization': 'Bearer '+p['apiKey'], 'Content-Type': 'application/json'}), timeout=60).read()
    except urllib.error.HTTPError as e:
        print(model, 'blocked', e.code, e.read()[:160].decode(errors='replace'), flush=True); sys.exit(1)
    print(model, 'available', flush=True)
