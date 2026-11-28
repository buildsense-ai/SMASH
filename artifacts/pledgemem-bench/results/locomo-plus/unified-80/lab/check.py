"""CLI journey: replay, repeat, inspect the same archive, then change the evidence.

Failures to catch: current/history bleed, an old revision winning, counting a
citation without the requested field, grading missing evidence as recall, a stale
SQLite archive silently serving another fixture, and fabricated model scores.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def run(folder, *args, succeeds=True):
    output = folder / 'review.html'
    proc = subprocess.run([sys.executable, str(HERE / 'run.py'), '--out', str(output), *args],
                          capture_output=True, text=True)
    if not succeeds:
        assert proc.returncode != 0, 'stale archive was accepted'
        return
    assert proc.returncode == 0, proc.stderr
    page = output.read_text()
    payload = page.split('<script id="report" type="application/json">', 1)[1].split('</script>', 1)[0]
    return json.loads(payload)


with tempfile.TemporaryDirectory() as temp:
    folder = Path(temp)
    archive = folder / 'archive.sqlite'
    first = run(folder, '--archive', str(archive))
    assert first == run(folder, '--archive', str(archive))
    cases = {case['id']: case['arms'] for case in first['cases']}
    assert cases['revision']['pledgemem']['supported'] is True
    assert cases['revision']['plain']['supported'] is False
    assert cases['detail']['sqlite']['supported'] is True
    assert cases['detail']['pledgemem']['supported'] is False
    assert all(arm['supported'] for arm in cases['current'].values())
    assert all(arm['supported'] is None for arm in cases['missing'].values())
    assert all(arm['answer'] is None for arms in cases.values() for arm in arms.values())
    assert '8 workers' not in str(cases['revision']['pledgemem']['context'])
    assert run(folder, '--budget', '1')['cases'][0]['arms']['pledgemem']['supported'] is False
    fixture = json.loads((HERE / 'fixture.json').read_text())
    fixture['events'][3]['value'] = '11 workers'
    variant = folder / 'variant.json'
    variant.write_text(json.dumps(fixture))
    run(folder, '--fixture', str(variant), '--archive', str(archive), succeeds=False)
    changed = run(folder, '--fixture', str(variant))['cases'][0]
    assert changed['expected'] == '11 workers' and '11 workers' in str(changed['arms']['pledgemem']['context'])
    assert '3 workers' not in str(changed['arms']['pledgemem']['context'])
    # Exercise the CLI process boundary without a model call or credentials.
    fake = folder / 'pi-stub'
    fake.write_text('#!/bin/sh\nif [ "$1" = --version ]; then echo test-double; else echo \'{"value":"3 workers","cite":"E4"}\'; fi\n')
    fake.chmod(0o755)
    live = run(folder, '--model', 'test/stub', '--pi', str(fake))['cases'][0]['arms']
    assert live['pledgemem']['answer']['correct'] and not live['plain']['answer']['correct']
print('PASS · deterministic offline report, SQLite reuse, budget, counterfactual, Pi CLI scoring')
