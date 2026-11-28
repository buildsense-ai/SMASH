"""actualrag20-gold-strict 2x2 cells (0,1) Branch-only and (1,1) Dual (FAILURE-MODES-ICML-P0P1.md, Package 1).

The Branch is the frozen LongMemEval Branch contract, imported unmodified: system prompt
SELECTION + ADDENDUM + PREMISE_GATE, gate verify_selections_v2p, Support / Premise-Mismatch
headers, quote_window. Candidates are the raw turns the frozen text_memory retrieval delivered
(prompts-v2-live.json), one record per "[ID] user: ..." line, pin = canonical source id.
One selection call per case and model; (0,1) and (1,1) share that verified Branch.
(1,1) = Branch + "=== CONVERGENT DIARY CLOSURE ===" + frozen graph_memory (withheld-reasons/1)
knowledge body, the LongMemEval Dual layout. Prompts keep the frozen answer system prompt.
usage: LME_PROXY=http://127.0.0.1:3495 python build_cells.py <m1|m2> <model> <out-dir>
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LME = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval'
sys.path.insert(0, str(LME))
from common import atomic_write_text, chat  # noqa: E402
from dual_branch import SELECTION, plain  # noqa: E402
from dual_v2 import ADDENDUM, quote_window  # noqa: E402
from dual_v2p import MISMATCH_HEADER, PREMISE_GATE, SUPPORT_HEADER, verify_selections_v2p  # noqa: E402

FROZEN_PROMPTS = REPO / 'acceptance-artifacts' / 'withheld-reasons-v1' / 'actualrag20-v2' / 'prompts-v2-live.json'
FROZEN_SHA = None  # recorded in the cell meta; frozen file is git-tracked
DIARY_HEADER = '\n\n=== CONVERGENT DIARY CLOSURE ===\n'
CANARIES = ['v2-lifecycle', 'build 4471', 'pool size', 'S-88', 'post-write drift', 'recorded at write time']
BUDGET = 8192


def split_prompt(user, label):
    head, sep, body = user.partition(f'\n\n{label}:\n')
    assert sep and head.startswith('Question: '), user[:80]
    return head, body


def records(body):
    """Raw-turn records: each line '[ID] role: text' of the frozen text_memory body."""
    out = []
    for line in body.split('\n'):
        if not line:
            continue
        assert line.startswith('[') and '] ' in line, line
        out.append({'pin': line[1:line.index(']')], 'text': line})
    return out


def render(chosen, mode, cands):
    header = SUPPORT_HEADER if mode == 'support' else MISMATCH_HEADER
    blocks, items = [], []
    for idx, quote in sorted(chosen):
        r = cands[idx]
        win = quote_window(r['text'], quote)
        body = win if win is not None else r['text']
        blocks.append(f"[pin={r['pin']} | verified_quote=\"{quote}\"]\n{body}")
        items.append({'pin': r['pin'], 'quote': quote, 'body': body, 'role': mode})
    return (header + '\n\n'.join(blocks)) if blocks else '', items


def main():
    m, model, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    prompts = json.loads(FROZEN_PROMPTS.read_text())
    by = {(p['case_id'], p['arm']): p for p in prompts}
    cases = sorted({p['case_id'] for p in prompts}, key=[p['case_id'] for p in prompts].index)
    cells, meta = {'branch_only': [], 'dual': []}, []
    for cid in cases:
        text_p, graph_p = by[(cid, 'text_memory')], by[(cid, 'graph_memory')]
        q_head, raw_body = split_prompt(text_p['user'], 'Retrieved history')
        g_head, graph_body = split_prompt(graph_p['user'], 'Retrieved knowledge')
        assert q_head == g_head
        cands = records(raw_body)
        assert len(cands) == (text_p.get('sources') or 0), (cid, len(cands), text_p.get('sources'))
        question = q_head.removeprefix('Question: ')
        user_msg = json.dumps({'question': question, 'candidates': [{'index': i, 'pin': r['pin'], 'text': r['text']}
                                                                     for i, r in enumerate(cands)]}, ensure_ascii=False)
        sel_raw, sel_err, usage = '', None, None
        if cands:
            try:
                sel_raw, usage = chat(f'causal_branch_{m}', cid, 'branch_select',
                                      [{'role': 'system', 'content': SELECTION + ADDENDUM + PREMISE_GATE},
                                       {'role': 'user', 'content': user_msg}], 8192, json_mode=False, model=model)
            except Exception as e:
                sel_err = repr(e)[:200]
        sup, mis, rej, parse = verify_selections_v2p(sel_raw, cands) if not sel_err else ([], [], 0, sel_err)
        mode, chosen = ('support', sup) if sup else (('premise_mismatch', mis) if mis else ('empty', []))
        branch, items = render(chosen, mode, cands)
        for it in items:  # 0 unverified injections
            assert plain(it['quote']) in plain(it['body']) and it['body'] in next(c['text'] for c in cands if c['pin'] == it['pin'])
        bo_user = f'{q_head}\n\nRetrieved history:\n{branch}'
        closure = graph_body
        merged = (branch + DIARY_HEADER + closure if branch else closure) if closure else branch
        dual_user = f'{q_head}\n\nRetrieved knowledge:\n{merged}'
        for cell, user, arm in (('branch_only', bo_user, 'text_memory'), ('dual', dual_user, 'graph_memory')):
            size = len(text_p['system'].encode()) + len(user.encode())
            assert size <= BUDGET, (cid, cell, size)
            assert not any(c in user for c in CANARIES), (cid, cell)
            cells[cell].append({'case_id': cid, 'arm': arm, 'system': text_p['system'], 'user': user,
                                'sources': len(items) if cell == 'branch_only' else graph_p.get('sources', 0),
                                'delivery_contract': text_p['delivery_contract']})
        meta.append({'case_id': cid, 'candidates': len(cands), 'branch_mode': mode, 'support_verified': len(sup),
                     'mismatch_verified': len(mis), 'gate_rejected': rej, 'parse_error': parse, 'items': items,
                     'branch_bytes': len(branch.encode()), 'selection_raw': sel_raw, 'selection_usage': usage})
        print(json.dumps([cid, mode, len(items), rej]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for cell, rows in cells.items():
        atomic_write_text(out / f'prompts-{cell}-{m}.json', json.dumps(rows, ensure_ascii=False, indent=1) + '\n')
    atomic_write_text(out / f'branch-meta-{m}.json', json.dumps({
        'model': model, 'frozen_prompts': str(FROZEN_PROMPTS.relative_to(REPO)),
        'frozen_prompts_sha256': hashlib.sha256(FROZEN_PROMPTS.read_bytes()).hexdigest(),
        'cell_arm_labels': {'branch_only': 'text_memory', 'dual': 'graph_memory'}, 'cases': meta}, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
