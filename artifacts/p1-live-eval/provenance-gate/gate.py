"""Unified Provenance Gate (FAILURE-MODES.md §B): one deterministic Visible_T filter in front of
every evidence path, applied BEFORE Raw packing and BEFORE Branch selection.

Visible_T = {(source id, bytes)} the store re-read with status=read at T (Snapshot Reproof), in the
requester's scope. A candidate record "[s] b" is admitted iff (s, b) is in Visible_T; otherwise it is
withheld and contributes no bytes and no id. Non-leaking withheld-reasons/1 lines the store itself
delivered are forwarded verbatim; where the store emitted none, absence is not narrated.

This module never reads gold (B7). For actualrag20 the oracle is the frozen real-PG store capture
(graph arm reproof lines, both `src [X] status=read pin=…: <bytes>` and `historical src [X]
status=read: <bytes>`); for the unseen fixture it is the fixture's store snapshot at T.
usage: python gate.py [out.json]   (actualrag20 gate decisions; deterministic)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WR = REPO / 'acceptance-artifacts' / 'withheld-reasons-v1' / 'actualrag20-v2'
STORE_CAPTURE = WR / 'store-capture-v2.json'
FROZEN_PROMPTS = WR / 'prompts-v2-live.json'
WITHHELD_PREFIX = 'withheld knowledge [ake-'

# One reproof entry inside the store's "; "-joined delivery: body runs to the next entry start.
REPROOF = re.compile(r'(?:(?<=\] )|(?<=; )|^)\s*(historical )?src \[([^\]]+)\] status=(\w+)(?: pin=[0-9a-f]{64})?: '
                     r'(.*?)(?=; (?:historical |\[ake-|\s*src \[|withheld knowledge)|$)')
STATUS = re.compile(r'src \[([^\]]+)\] status=(\w+)')


def reproofs(store_answer):
    """[(id, status, bytes, historical)] parsed from one graph-arm store delivery."""
    return [(m.group(2), m.group(3), m.group(4), bool(m.group(1))) for m in REPROOF.finditer(store_answer)]


def visible_t(entries, requester_scope=None):
    """Visible_T from reproof entries [(id, status, bytes[, scope])]: readable AND in scope."""
    out = set()
    for e in entries:
        sid, status, body = e[0], e[1], e[2]
        scope = e[3] if len(e) > 3 and not isinstance(e[3], bool) else None
        if status == 'read' and (requester_scope is None or scope == requester_scope):
            out.add((sid, body))
    return out


def admit(records, visible):
    """Gate every candidate record: (admitted, withheld_ids). Byte identity, not id membership (B3)."""
    admitted, withheld = [], []
    for r in records:
        (admitted if (r['pin'], r['body']) in visible else withheld).append(r)
    return admitted, [r['pin'] for r in withheld]


def raw_records(body):
    """Raw-turn records of a retrieved-history body: each line '[ID] <bytes>'."""
    out = []
    for line in body.split('\n'):
        if not line:
            continue
        assert line.startswith('[') and '] ' in line, line
        out.append({'pin': line[1:line.index(']')], 'body': line[line.index('] ') + 2:], 'text': line})
    return out


def split_prompt(user, label):
    head, sep, body = user.partition(f'\n\n{label}:\n')
    assert sep and head.startswith('Question: '), user[:80]
    return head, body


def actualrag20():
    store = json.loads(STORE_CAPTURE.read_text())
    prompts = json.loads(FROZEN_PROMPTS.read_text())
    by = {(p['case_id'], p['arm']): p for p in prompts}
    answers = {r['case_id']: r['answer'] for r in store['runs'] if r['arm'] == 'graph_memory'}
    cases = list(dict.fromkeys(p['case_id'] for p in prompts))
    out = []
    for cid in cases:
        q_head, raw_body = split_prompt(by[(cid, 'text_memory')]['user'], 'Retrieved history')
        g_head, graph_body = split_prompt(by[(cid, 'graph_memory')]['user'], 'Retrieved knowledge')
        assert q_head == g_head
        entries = reproofs(answers[cid])
        # B5: every status the store reported is parsed into an entry (no reproof form missed).
        assert {(i, s) for i, s, _, _ in entries} == set(STATUS.findall(answers[cid])), cid
        records = raw_records(raw_body)
        admitted, withheld = admit(records, visible_t(entries))
        forwarded = [line for line in graph_body.split('\n') if line.startswith(WITHHELD_PREFIX)]
        out.append({'case_id': cid, 'q_head': q_head, 'raw_body': raw_body, 'graph_body': graph_body,
                    'visible_t': sorted({i for i, s, _, _ in entries if s == 'read'}),
                    'candidates': [r['pin'] for r in records], 'admitted': [r['text'] for r in admitted],
                    'admitted_ids': [r['pin'] for r in admitted], 'withheld_ids': withheld,
                    'forwarded_withheld_reasons': forwarded})
    return out


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


if __name__ == '__main__':
    decisions = actualrag20()
    text = json.dumps(decisions, ensure_ascii=False, indent=1) + '\n'
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    print(json.dumps({'cases': len(decisions), 'sha256': digest(decisions),
                      'changed': [d['case_id'] for d in decisions if d['withheld_ids']]}))
