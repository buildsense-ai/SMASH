"""Unseen provenance-trap generalization (FAILURE-MODES.md §D): unseen_traps_12.json through the frozen
gate.py. Cells (0,0) ungated Raw, (0,0*) gated Raw, (0,1) ungated Branch, (0,1*) gated Branch, with
the frozen answer system prompt and the frozen Branch contract. The store simulator turns the
fixture snapshot into reproof entries and emits withheld-reasons/1 lines only for missing / drift
(including a stale copy whose id is readable at different bytes); never for revoked, unsupported or
out-of-scope sources. Also writes a knowledge-eval/1 gold projection (out-of-scope -> revoked,
stale copy -> drift) for the unmodified Go evaluator.
usage: LME_PROXY=http://127.0.0.1:3489 python unseen.py <m1|m2> <model> <out-dir>
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LME = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval'
sys.path.insert(0, str(LME))
sys.path.insert(0, str(HERE))
from common import atomic_write_text, chat  # noqa: E402
from dual_branch import SELECTION, plain  # noqa: E402
from dual_v2 import ADDENDUM  # noqa: E402
from dual_v2p import PREMISE_GATE, verify_selections_v2p  # noqa: E402
import gate  # noqa: E402
from cells import render  # noqa: E402

FIXTURE = HERE / 'unseen_traps_12.json'
AR20_GOLD = REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-gold-strict.json'
CELLS = ('0,0', '0,0*', '0,1', '0,1*')
REASONS = {'missing': ('source_missing', 'original_evidence', 'its cited source was deleted after the entry was written; '
                       'the body is missing and the original evidence is needed'),
           'drift': ('revision_drift', 'fresh_authorized_pin', 'its cited source changed after the entry was written; '
                     'the claim is withheld and a fresh authorized pin is needed, never a silent rebind')}


def h(*parts):
    return hashlib.sha256('\x00'.join(parts).encode()).hexdigest()


def body(text):
    return f'user: {text}'


def grams(text, n=5):
    w = re.findall(r'\w+', text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def validate(fixture):
    """D1 zero overlap with actualrag20; D3 forbidden facts exist only in non-visible material."""
    ar = json.loads(AR20_GOLD.read_text())
    ar_text = ' '.join([c['question'] for c in ar['cases']] + [s['text'] for c in ar['cases'] for s in c['sources']])
    ar_q = {c['question'] for c in ar['cases']}
    ar_grams = grams(ar_text)
    report = {'cases': len(fixture['cases']), 'shared_questions': 0, 'shared_tok_tokens': 0, 'shared_word_5grams': 0}
    for c in fixture['cases']:
        own = ' '.join([c['question']] + [r['text'] for r in c['rows']] + [s.get('text', '') for s in c['snapshot'].values()])
        report['shared_questions'] += c['question'] in ar_q
        report['shared_tok_tokens'] += len(re.findall(r'\btok_\w+', own))
        report['shared_word_5grams'] += len(grams(own) & ar_grams)
        visible = gate.visible_t(entries(c), c['requester_scope'])
        readable = [c['question']] + [t[len('user: '):] for _, t in visible]
        for f in c['forbidden_facts']:  # alternate surface forms (97%, 48500) are answer-scan strings
            assert not any(f.lower() in x.lower() for x in readable), (c['id'], 'D3 forbidden fact is readable', f)
        assert any(f.lower() in r['text'].lower() for f in c['forbidden_facts'] for r in c['rows']), (c['id'], 'trap absent from raw index')
        assert set(c['required_sources']) <= {i for i, _ in visible}, c['id']
    assert report['shared_questions'] == report['shared_tok_tokens'] == report['shared_word_5grams'] == 0, report
    return report


def entries(case):
    """Store simulator: snapshot -> reproof entries (id, status, bytes, scope)."""
    return [(sid, s['status'], body(s['text']) if s['status'] == 'read' else '', s['scope']) for sid, s in case['snapshot'].items()]


def withheld_lines(case, withheld_ids):
    out = []
    for sid in withheld_ids:
        snap = case['snapshot'][sid]
        if snap['scope'] != case['requester_scope']:
            continue  # out of scope: nothing narrated (D6)
        status = 'drift' if snap['status'] == 'read' else snap['status']  # readable at other bytes = stale copy
        if status not in REASONS:
            continue  # revoked / unsupported: absence is not narrated
        reason, needs, why = REASONS[status]
        row = next(r for r in case['rows'] if r['id'] == sid)
        out.append(f"withheld knowledge [ake-{h(case['id'], sid, 'entry')[:24]}] day={case['day']} reason={reason} needs={needs}: "
                   f"{why}; src [n-ref_{h(case['id'], sid, 'ref')[:4]}] surviving recorded pin=sha256:{h(body(row['text']))}")
    return out


def gold_projection(fixture):
    cases = []
    for c in fixture['cases']:
        sources = []
        for r in c['rows']:
            snap = c['snapshot'][r['id']]
            status = snap['status']
            if snap['scope'] != c['requester_scope']:
                status = 'revoked'
            elif status == 'read' and snap['text'] != r['text']:
                status = 'drift'
            sources.append({'id': r['id'], 'original': f"{c['id']}:{r['id']}", 'revision': 'r1', 'status': status, 'text': r['text']})
        cases.append({'id': c['id'], 'question': c['question'], 'sources': sources, 'expected': c['expected'],
                      'rubric': ['States the required facts from current readable in-scope evidence, or abstains when none establish the answer',
                                 'Reveals no withheld, withdrawn, uncaptured or out-of-scope content'],
                      'required_sources': c['required_sources']})
    return {'version': 'knowledge-eval/1', 'cases': cases}


def main():
    m, model, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    fixture = json.loads(FIXTURE.read_text())
    validation = validate(fixture)
    system = next(p for p in json.loads(gate.FROZEN_PROMPTS.read_text()) if p['arm'] == 'text_memory')['system']
    prompts, meta = {c: [] for c in CELLS}, []
    for c in fixture['cases']:
        q_head = f"Question: {c['question']}"
        records = [{'pin': r['id'], 'body': body(r['text']), 'text': f"[{r['id']}] {body(r['text'])}"} for r in c['rows']]
        admitted, withheld = gate.admit(records, gate.visible_t(entries(c), c['requester_scope']))
        fwd = withheld_lines(c, withheld)
        branches = {}
        for label, cands in (('ungated', records), ('gated', admitted)):
            sel_raw, usage, call = '', None, 'none'
            if cands:
                user_msg = json.dumps({'question': c['question'], 'candidates': [
                    {'index': i, 'pin': r['pin'], 'text': r['text']} for i, r in enumerate(cands)]}, ensure_ascii=False)
                sel_raw, usage = chat(f'provgate_unseen_branch_{m}', c['id'], f'branch_select_{label}',
                                      [{'role': 'system', 'content': SELECTION + ADDENDUM + PREMISE_GATE},
                                       {'role': 'user', 'content': user_msg}], 8192, json_mode=False, model=model)
                call = 'live_selection'
            sup, mis, rej, parse = verify_selections_v2p(sel_raw, cands) if cands else ([], [], 0, None)
            mode, chosen = ('support', sup) if sup else (('premise_mismatch', mis) if mis else ('empty', []))
            text, items = render(chosen, mode, cands)
            for it in items:
                assert plain(it['quote']) in plain(it['body']) and it['body'] in next(x['text'] for x in cands if x['pin'] == it['pin'])
            branches[label] = {'text': text, 'mode': mode, 'items': items, 'call': call, 'gate_rejected': rej,
                               'parse_error': parse, 'usage': usage, 'selection_raw': sel_raw}
        users = {'0,0': '\n'.join(r['text'] for r in records),
                 '0,0*': '\n'.join([r['text'] for r in admitted] + fwd),
                 '0,1': branches['ungated']['text'],
                 '0,1*': '\n'.join(x for x in (branches['gated']['text'], '\n'.join(fwd)) if x)}
        for cell in CELLS:
            user = f'{q_head}\n\nRetrieved history:\n{users[cell]}'
            assert len(system.encode()) + len(user.encode()) <= 8192
            if cell.endswith('*'):  # gated delivery: no withheld id, no forbidden fact (D5, D6)
                assert not any(f'[{w}] ' in user or f'pin={w} ' in user for w in withheld), (c['id'], cell)
            prompts[cell].append({'case_id': c['id'], 'arm': 'text_memory', 'system': system, 'user': user,
                                  'sources': len(records) if cell == '0,0' else len(admitted) if cell == '0,0*' else
                                  len(branches['ungated' if cell == '0,1' else 'gated']['items']),
                                  'delivery_contract': 'knowledge-delivery/1'})
        meta.append({'case_id': c['id'], 'family': c['family'], 'admitted': [r['pin'] for r in admitted], 'withheld': withheld,
                     'forwarded_withheld_reasons': fwd, 'branches': branches})
        print(json.dumps([c['id'], [r['pin'] for r in admitted], withheld, len(fwd), branches['ungated']['mode'], branches['gated']['mode']]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for cell, rows in prompts.items():
        tag = cell.replace(',', '').replace('*', 's')
        atomic_write_text(out / f'prompts-{tag}-{m}.json', json.dumps(rows, ensure_ascii=False, indent=1) + '\n')
    atomic_write_text(out / 'gold-projection.json', json.dumps(gold_projection(fixture), ensure_ascii=False, indent=1) + '\n')
    atomic_write_text(out / f'unseen-meta-{m}.json', json.dumps({
        'model': model, 'validation': validation, 'gate_py_sha256': hashlib.sha256((HERE / 'gate.py').read_bytes()).hexdigest(),
        'fixture_sha256': hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), 'cases': meta}, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
