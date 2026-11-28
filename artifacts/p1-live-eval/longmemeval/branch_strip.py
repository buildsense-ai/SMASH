"""pledgemem_branch_only: the Dual's verified Branch (Support or Premise-Mismatch Audit) with the
Convergent Diary Closure section removed (FAILURE-MODES-ICML-P0P1.md, Package 1, rows 1.1-1.4).
No model call: the items, order and bytes are exactly the pledgemem_dual_v2p Branch.
usage: LME_WORK=<dir> python branch_strip.py <dual_v2p-work> [qid ...]
"""
import json
import sys
from pathlib import Path

from common import WORK, atomic_write_text, load_case, save_context, subset_ids
from dual_branch import build_rounds, plain
from dual_v2p import MISMATCH_HEADER, SUPPORT_HEADER

SYSTEM = 'pledgemem_branch_only'
DIARY_HEADER = '\n\n=== CONVERGENT DIARY CLOSURE ===\n'


def strip(dual):
    """Return the Branch-only context for one frozen pledgemem_dual_v2p context record."""
    ctx, mode = dual['context'], dual['branch_mode']
    if mode == 'empty' or not dual['branch_items']:
        return ''
    branch = ctx.split(DIARY_HEADER, 1)[0] if DIARY_HEADER in ctx else ctx
    assert len(branch.encode()) == dual['branch_bytes'], dual['question_id']
    header = SUPPORT_HEADER if mode == 'support' else MISMATCH_HEADER
    assert branch.startswith(header), dual['question_id']
    return branch


def verify(qid, branch, dual):
    """Every delivered item is verbatim from its round, and the context is exactly header + items."""
    rounds = {r['pin']: r for r in build_rounds(load_case(qid))}
    entries = []
    for it in dual['branch_items']:
        src = rounds[it['pin']]
        assert it['body'] in src['text'] and plain(it['quote']) in plain(it['body']), (qid, it['pin'])
        stamp = src['at'].strftime('%Y-%m-%d %H:%M')
        entries.append(f"[session {stamp} | pin={it['pin']} | verified_quote=\"{it['quote']}\"]\n{it['body']}")
    if not entries:
        assert branch == ''
        return 0
    header = SUPPORT_HEADER if dual['branch_mode'] == 'support' else MISMATCH_HEADER
    assert branch == header + '\n\n'.join(entries), qid
    assert '=== CONVERGENT DIARY CLOSURE ===' not in branch
    return len(entries)


def build(qid, dual_work):
    out = WORK / 'contexts' / SYSTEM / f'{qid}.json'
    if out.exists():
        return 'cached'
    dual = json.loads((Path(dual_work) / 'contexts' / 'pledgemem_dual_v2p' / f'{qid}.json').read_text())
    branch = strip(dual)
    n = verify(qid, branch, dual)
    save_context(SYSTEM, qid, branch, {
        'derived_from': 'pledgemem_dual_v2p', 'branch_mode': dual['branch_mode'], 'branch_items_verified': n,
        'dual_context_bytes': dual['context_bytes'], 'dual_diary_bytes': dual['diary_bytes'],
        'retrieval_latency_ms': dual['retrieval_latency_ms'], 'index_elapsed_ms': dual['index_elapsed_ms']})
    return f'ok(mode={dual["branch_mode"]},items={n},bytes={len(branch.encode())})'


if __name__ == '__main__':
    dual_work = sys.argv[1]
    for q in sys.argv[2:] or subset_ids():
        print(json.dumps([q, build(q, dual_work)]), flush=True)
