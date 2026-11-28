"""Read one bounded FTS5 result for Pi's memory tool."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import sys

from run import encode, ranked

path, budget, query = sys.argv[1:]
with closing(sqlite3.connect(Path(path).as_uri() + '?mode=ro', uri=True)) as db:
    candidates = ranked(db, 'records', query, 3)
    records = []
    for head in candidates:
        group = db.execute('SELECT body FROM closures WHERE pin = ?', (head['anchor'],)).fetchone()
        closure = json.loads(group[0])
        seen = {r['doc'] for r in records}
        combined = records + [r for r in closure if r['doc'] not in seen]
        if len(encode(combined).encode()) <= int(budget):
            records = combined
    print(encode(records))
