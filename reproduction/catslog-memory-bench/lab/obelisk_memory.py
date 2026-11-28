"""Index synthetic Pi sessions and retrieve them with the official Obelisk CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys

from run import encode, pack


def cli(binary, home, *args):
    # Obelisk discovers several agents' sessions relative to HOME. Expose only
    # the fixture home and PATH, never the user's real session or config dirs.
    env = {'HOME': str(home), 'OBELISK_HOME': str(home / 'index'), 'PATH': os.environ['PATH']}
    output = subprocess.check_output([binary, *args], cwd=home, env=env, text=True, timeout=15)
    return json.loads(output)


def build(binary, home, events):
    result = cli(binary, home, '--build')
    if result.get('ok') is not True or Path(result['db']).resolve() != (home / 'index/obelisk.sqlite').resolve():
        raise RuntimeError('Obelisk did not publish the fixture index')
    # Prove every supplied record round-trips through upstream ingestion and search.
    for event in events:
        if event not in search(binary, home, event['id'], 720)['records']:
            raise RuntimeError(f"Obelisk could not retrieve fixture record {event['id']}")


def search(binary, home, query, budget):
    args = ['--search', query, '--source', 'pi', '--limit', '3', '--context-limit', '0', '--snippet-tokens', '64']
    hits = cli(binary, home, *args)
    records = []
    for hit in hits:
        text = hit['message']['text']
        try:
            row = json.loads(text)
        except ValueError:
            row = None
        if not isinstance(row, dict) or 'id' not in row:
            row = {'id': hit['message']['uuid'], 'text': text}
        records.append(row)
    packed, _ = pack([], records, max(0, budget - 2))
    return {'records': packed, 'obelisk': {'args': args, 'hits': [
        {'uuid': hit['message']['uuid'], 'record': row['id'], 'rank': hit['rank']}
        for hit, row in zip(hits, records)]}}


if __name__ == '__main__':
    path, budget, query = sys.argv[1:]
    print(encode(search(os.environ['LAB_OBELISK'], Path(path), query, int(budget))))
