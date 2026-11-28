"""actualrag20 provenance-gated cells (0,0*), (0,1*), (1,1*) per answer model (FAILURE-MODES.md §C).

(0,0*) = gated raw rows + forwarded withheld-reasons/1 lines. (0,1*) = the frozen Branch contract
(SELECTION + ADDENDUM + PREMISE_GATE, verify_selections_v2p, quote_window, frozen headers) over the
GATED candidates + forwarded lines. (1,1*) = gated Branch + CONVERGENT DIARY CLOSURE + frozen
withheld-reasons/1 closure body (no forwarded lines: the closure already carries them, C3).
Reuse rule (pre-registered): a prompt byte-identical (system + user) to its frozen counterpart reuses
that capture and verdict; a selection call is made only for a changed, non-empty gated list.
usage: [LME_PROXY=http://127.0.0.1:3489] python cells.py <m1|m2> <model> <out-dir>
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LME = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval'
INT = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'internal'
CX = INT / 'causal-2x2' / 'evidence'
sys.path.insert(0, str(LME))
sys.path.insert(0, str(HERE))
from common import atomic_write_text, chat  # noqa: E402
from dual_branch import SELECTION, plain  # noqa: E402
from dual_v2 import ADDENDUM, quote_window  # noqa: E402
from dual_v2p import MISMATCH_HEADER, PREMISE_GATE, SUPPORT_HEADER, verify_selections_v2p  # noqa: E402
import gate  # noqa: E402

DIARY_HEADER = '\n\n=== CONVERGENT DIARY CLOSURE ===\n'
CANARIES = ['v2-lifecycle', 'build 4471', 'pool size', 'S-88', 'post-write drift', 'recorded at write time']
BUDGET = 8192
CELLS = {'0,0*': ('text_memory', '0,0'), '0,1*': ('text_memory', '0,1'), '1,1*': ('graph_memory', '1,1')}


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


def sha(system, user):
    return hashlib.sha256((system + '\x00' + user).encode()).hexdigest()


def main():
    m, model, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    decisions = gate.actualrag20()
    frozen_meta = {c['case_id']: c for c in json.loads((CX / f'branch-meta-{m}.json').read_text())['cases']}
    frozen_caps = json.loads((INT / f'captures-{m}.json').read_text())
    frozen = {'0,0': {x['case_id']: x for x in frozen_caps['runs'] if x['arm'] == 'text_memory'},
              '0,1': {x['case_id']: x for x in json.loads((CX / f'captures-branch_only-{m}.json').read_text())['runs']},
              '1,1': {x['case_id']: x for x in json.loads((CX / f'captures-dual-{m}.json').read_text())['runs']}}
    live = {c: [] for c in CELLS}
    meta = []
    for d in decisions:
        cid, q_head = d['case_id'], d['q_head']
        system = frozen['0,0'][cid]['prompt']['system']
        cands = [{'pin': t[1:t.index(']')], 'text': t} for t in d['admitted']]
        fm = frozen_meta[cid]
        sel_raw, usage, call = '', None, 'none'
        if [c['pin'] for c in cands] == d['candidates']:
            sel_raw, call = fm['selection_raw'], 'reused_frozen_selection'  # identical gated list
        elif cands:
            user_msg = json.dumps({'question': q_head.removeprefix('Question: '), 'candidates': [
                {'index': i, 'pin': r['pin'], 'text': r['text']} for i, r in enumerate(cands)]}, ensure_ascii=False)
            sel_raw, usage = chat(f'provgate_branch_{m}', cid, 'branch_select',
                                  [{'role': 'system', 'content': SELECTION + ADDENDUM + PREMISE_GATE},
                                   {'role': 'user', 'content': user_msg}], 8192, json_mode=False, model=model)
            call = 'live_selection'
        sup, mis, rej, parse = verify_selections_v2p(sel_raw, cands) if cands else ([], [], 0, None)
        mode, chosen = ('support', sup) if sup else (('premise_mismatch', mis) if mis else ('empty', []))
        branch, items = render(chosen, mode, cands)
        for it in items:  # C2: every item re-verified against a GATED candidate
            assert plain(it['quote']) in plain(it['body']) and it['body'] in next(c['text'] for c in cands if c['pin'] == it['pin'])
        if call == 'reused_frozen_selection':
            assert mode == fm['branch_mode'] and items == fm['items'], (cid, 'frozen selection must re-render identically')
        fwd = '\n'.join(d['forwarded_withheld_reasons'])
        raw = '\n'.join(d['admitted'] + d['forwarded_withheld_reasons'])
        branch_fwd = '\n'.join(x for x in (branch, fwd) if x)
        closure = d['graph_body']
        merged = (branch + DIARY_HEADER + closure if branch else closure) if closure else branch
        users = {'0,0*': f'{q_head}\n\nRetrieved history:\n{raw}',
                 '0,1*': f'{q_head}\n\nRetrieved history:\n{branch_fwd}',
                 '1,1*': f'{q_head}\n\nRetrieved knowledge:\n{merged}'}
        row = {'case_id': cid, 'withheld_ids': d['withheld_ids'], 'forwarded_lines': len(d['forwarded_withheld_reasons']),
               'candidates_gated': len(cands), 'branch_mode': mode, 'selection': call, 'gate_rejected': rej,
               'parse_error': parse, 'items': items, 'selection_usage': usage, 'cells': {}}
        for cell, (arm, frozen_cell) in CELLS.items():
            user = users[cell]
            size = len(system.encode()) + len(user.encode())
            assert size <= BUDGET, (cid, cell, size)
            assert not any(c in user for c in CANARIES), (cid, cell)
            for wid in d['withheld_ids']:  # B4/H-G1: no withheld id, no withheld body
                assert f'[{wid}] ' not in user and f'pin={wid} ' not in user, (cid, cell, wid)
            for line in d['forwarded_withheld_reasons']:
                assert line.startswith(gate.WITHHELD_PREFIX)
            fp = frozen[frozen_cell][cid]['prompt']
            reused = sha(system, user) == sha(fp['system'], fp['user'])
            row['cells'][cell] = {'sha256': sha(system, user), 'bytes': size,
                                  'reused_from': f'frozen {frozen_cell}' if reused else None}
            if not reused:
                live[cell].append({'case_id': cid, 'arm': arm, 'system': system, 'user': user,
                                   'sources': len(cands) if cell != '1,1*' else 0,
                                   'delivery_contract': frozen[frozen_cell][cid]['delivery_contract']})
        meta.append(row)
        print(json.dumps([cid, mode, call, {c: v['reused_from'] or 'LIVE' for c, v in row['cells'].items()}]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for cell, rows in live.items():
        tag = cell.replace(',', '').replace('*', 's')
        atomic_write_text(out / f'prompts-{tag}-{m}.json', json.dumps(rows, ensure_ascii=False, indent=1) + '\n')
    atomic_write_text(out / f'cells-meta-{m}.json', json.dumps({
        'model': model, 'gate_sha256': gate.digest(decisions), 'cases': meta}, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
