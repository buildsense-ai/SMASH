"""pledgemem_dual_v2: pledgemem_dual with facet/anchor Stage-1 discovery, a
multi-evidence selection addendum, and quote-window packing.

Everything that defines the epistemic contract is imported verbatim from
dual_branch.py: chunking (build_rounds), BM25, the SELECTION contract, the
plain(quote) in plain(source) gate (verify_selections) and whole-component
Diary packing. Same base model, embedding model, 16,384 B budget, answer.py
and 3-pass grade.py. Writes only under LME_WORK (default work/dual_v2/).

Pre-registered in FAILURE-MODES-V2.md (track 2) before any run:
  Stage 1 = v1 base pass (dense top-16 + BM25 top-12, cap 24) +
            one question-only plan call -> <= 6 facets and an optional anchor
            (facets steer retrieval only; never rendered) +
            per facet: dense top-4 + BM25 top-3, <= 2 chunks per session +
            anchor hop: anchor chunk, then <= 4 chunks from sessions strictly
            before/after it ranked by facet/question similarity, <= 2 per session;
            union capped at 40 candidates, chronological.
  Stage 2 = SELECTION verbatim + ADDENDUM; gate unchanged.
  Packing = per verified item: [session stamp | pin] header, the verified quote,
            and a verbatim window of the chunk (quote +- 500 chars), re-verified
            to contain plain(quote); Branch <= 9,216 B; Diary gets the rest.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'ORT_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402  (thread caps must precede import)

from common import CONTEXT_BYTES, HERE, atomic_write_text, chat, embed, load_case, subset_ids  # noqa: E402
from dual_branch import (BRANCH_BUDGET, QUOTES, SELECTION, bm25, build_rounds, pack_diary_within, plain,  # noqa: E402
                         verify_selections)

SYSTEM = 'pledgemem_dual_v2'
MAX_FACETS = 6
FACET_DENSE, FACET_BM25, PER_SESSION = 4, 3, 2
HOP_K = 4
CAND_CAP = 40
WINDOW = 500

PLAN = (
    'You plan retrieval over a user\'s past chat sessions. You see only the question. '
    'Return exactly one JSON object {"facets": [...], "anchor": null or {"text": "...", "direction": "before" or "after"}}. '
    'facets: up to 6 short search phrases for things the user may have mentioned that would answer the question. '
    'When the question uses a category word, name concrete members of that category as separate facets '
    '(for example, for "outdoor hobbies": "hiking trip", "kayaking", "rock climbing gym"). '
    'When the question counts, lists or orders events, include phrasings of how each kind of event might be mentioned in passing. '
    'anchor: when the question asks about something before or after a specific named event or item, give that event or item '
    'as text and the direction; otherwise null. Do not answer the question.'
)

ADDENDUM = (
    ' When the question counts, lists, orders or compares several events or items, select one record for each distinct '
    'event or item the question asks about, including a record that mentions it only in passing. When the question links '
    'two events or facts, select a record for each of them. A record that only shares the topic without establishing one '
    'of the asked-for events or facts still does not qualify.'
)


def parse_plan(raw):
    try:
        obj = json.loads(raw.strip().removeprefix('```json').removesuffix('```'))
    except Exception as e:
        return [], None, f'plan_json:{e!r}'[:120]
    if not isinstance(obj, dict):
        return [], None, 'plan_not_object'
    facets = [f.strip() for f in obj.get('facets') or [] if isinstance(f, str) and f.strip()][:MAX_FACETS]
    anchor = obj.get('anchor')
    if not (isinstance(anchor, dict) and isinstance(anchor.get('text'), str) and anchor['text'].strip()
            and anchor.get('direction') in ('before', 'after')):
        anchor = None
    return facets, anchor, None


def quote_window(raw, quote):
    """Verbatim window of raw around quote, or None when it cannot be proven.
    Positions are mapped through plain() so the window always re-verifies."""
    t = raw.translate(QUOTES)  # 1:1 character mapping, offsets stay aligned
    chars, index, prev_space = [], [], True
    for i, ch in enumerate(t):
        if ch.isspace():
            if not prev_space:
                chars.append(' ')
                index.append(i)
            prev_space = True
        else:
            chars.append(ch)
            index.append(i)
            prev_space = False
    q = plain(quote)
    k = ''.join(chars).find(q)
    if not q or k < 0:
        return None
    start, end = index[k], index[k + len(q) - 1] + 1
    body = raw.find('] ') + 2 if raw.startswith('[session ') else 0
    if start < body:
        return None
    window = raw[max(body, start - WINDOW):min(len(raw), end + WINDOW)]
    if window not in raw or q not in plain(window):
        return None
    return window


def build_context(qid, run_work, work):
    out_path = work / 'contexts' / SYSTEM / f'{qid}.json'
    if out_path.exists():
        return qid, 'cached'
    case = load_case(qid)
    diary_ctx = json.loads((run_work / 'contexts' / 'pledgemem_graph' / f'{qid}.json').read_text())['context']

    t0 = time.monotonic()
    rounds = build_rounds(case)
    texts = [r['text'] for r in rounds]
    vecs = np.asarray(embed(SYSTEM, qid, 'index', texts), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    index_ms = round((time.monotonic() - t0) * 1000)

    t1 = time.monotonic()
    plan_raw, plan_err = '', None
    try:
        plan_raw, _ = chat(SYSTEM, qid, 'facet_plan', [{'role': 'system', 'content': PLAN},
                                                       {'role': 'user', 'content': case['question']}], 1024)
    except Exception as e:
        plan_err = repr(e)[:200]
    facets, anchor, parse_err = parse_plan(plan_raw) if not plan_err else ([], None, plan_err)

    queries = [case['question']] + facets + ([anchor['text']] if anchor else [])
    qv = np.asarray(embed(SYSTEM, qid, 'retrieve', queries), dtype=np.float32)
    qv /= np.linalg.norm(qv, axis=1, keepdims=True) + 1e-12
    sims = qv @ vecs.T  # (queries, rounds)

    def bm_rank(query):
        s = bm25(query, texts)
        return [i for i in sorted(range(len(rounds)), key=lambda i: -s[i]) if s[i] > 0]

    # v1 base pass, byte-for-byte the same ranking rule.
    dense0 = list(np.argsort(-sims[0], kind='stable'))
    base, seen = [], set()
    for i in [int(x) for x in dense0[:16]] + bm_rank(case['question'])[:12]:
        if i not in seen:
            seen.add(i)
            base.append(i)
        if len(base) >= 24:
            break

    def capped(ranked, k):
        per, out = {}, []
        for i in ranked:
            if per.get(rounds[i]['sidx'], 0) >= PER_SESSION:
                continue
            per[rounds[i]['sidx']] = per.get(rounds[i]['sidx'], 0) + 1
            out.append(i)
            if len(out) >= k:
                break
        return out

    facet_lists = []
    for f_i, facet in enumerate(facets, start=1):
        dense = [int(x) for x in np.argsort(-sims[f_i], kind='stable')]
        facet_lists.append(capped(dense, FACET_DENSE) + capped(bm_rank(facet), FACET_BM25))

    hop, anchor_pin = [], None
    if anchor:
        a_row = len(queries) - 1
        lexical = bm_rank(anchor['text'])
        a_idx = lexical[0] if lexical else int(np.argmax(sims[a_row]))
        anchor_pin = rounds[a_idx]['pin']
        a_at, a_s = rounds[a_idx]['at'], rounds[a_idx]['sidx']
        window = [i for i in range(len(rounds)) if rounds[i]['sidx'] != a_s and
                  (rounds[i]['at'] < a_at if anchor['direction'] == 'before' else rounds[i]['at'] > a_at)]
        score = sims[:len(queries) - 1].max(axis=0)
        hop = [a_idx] + capped(sorted(window, key=lambda i: -float(score[i])), HOP_K)

    cand_ids, seen = [], set()

    def admit(i):
        if i not in seen and len(cand_ids) < CAND_CAP:
            seen.add(i)
            cand_ids.append(i)
    for i in base:
        admit(i)
    for i in hop:
        admit(i)
    for rank in range(max([len(x) for x in facet_lists] or [0])):  # round-robin across facets
        for lst in facet_lists:
            if rank < len(lst):
                admit(lst[rank])
    cand_ids.sort(key=lambda i: (rounds[i]['at'], rounds[i]['sidx'], rounds[i]['rno'], rounds[i]['off']))
    cands = [rounds[i] for i in cand_ids]

    user_msg = json.dumps({'question_date': case['question_date'], 'question': case['question'],
                           'candidates': [{'index': i, 'pin': r['pin'], 'text': r['text']} for i, r in enumerate(cands)]},
                          ensure_ascii=False)
    sel_raw, sel_err = '', None
    try:
        sel_raw, _ = chat(SYSTEM, qid, 'branch_select', [{'role': 'system', 'content': SELECTION + ADDENDUM},
                                                         {'role': 'user', 'content': user_msg}], 4096, json_mode=False)
    except Exception as e:
        sel_err = repr(e)[:200]
    verified, gate_rejected, sel_parse = verify_selections(sel_raw, cands) if not sel_err else ([], 0, sel_err)

    branch_cap = CONTEXT_BYTES if not diary_ctx else BRANCH_BUDGET
    header = '=== VERIFIED MEMORY BRANCH EVIDENCE (verbatim-quote & pin gated from Execution Log) ===\n'
    blocks, used, items, windowed = [], len(header.encode()), [], 0
    for idx, quote in sorted(verified, key=lambda x: x[0]):
        r = cands[idx]
        win = quote_window(r['text'], quote)
        body = win if win is not None else r['text']
        stamp = r['at'].strftime('%Y-%m-%d %H:%M')
        entry = f"[session {stamp} | pin={r['pin']} | verified_quote=\"{quote}\"]\n{body}"
        size = len(entry.encode()) + 2
        if used + size <= branch_cap:
            blocks.append(entry)
            used += size
            windowed += win is not None
            items.append({'pin': r['pin'], 'quote': quote, 'body': body, 'windowed': win is not None})
    branch_text = (header + '\n\n'.join(blocks)) if blocks else ''
    diary_header = '\n\n=== CONVERGENT DIARY CLOSURE ===\n' if branch_text else ''
    remaining = CONTEXT_BYTES - len(branch_text.encode()) - len(diary_header.encode())
    diary_packed, diary_nodes = pack_diary_within(diary_ctx, remaining)
    final = (branch_text + diary_header + diary_packed if branch_text else diary_packed) if diary_packed else branch_text
    assert len(final.encode()) <= CONTEXT_BYTES, f'budget overflow on {qid}'

    atomic_write_text(out_path, json.dumps({
        'question_id': qid, 'system': SYSTEM, 'context': final, 'context_bytes': len(final.encode()),
        'branch_bytes': len(branch_text.encode()), 'diary_bytes': len(diary_packed.encode()), 'diary_nodes_kept': diary_nodes,
        'facets': facets, 'anchor': anchor, 'anchor_pin': anchor_pin, 'plan_error': parse_err,
        'candidates_base': len(base), 'candidates_offered': len(cands), 'candidate_pins': [r['pin'] for r in cands],
        'branch_verified_count': len(verified), 'branch_delivered_count': len(items), 'branch_windowed_count': windowed,
        'branch_gate_rejected': gate_rejected, 'branch_parse_error': sel_parse, 'branch_items': items,
        'index_elapsed_ms': index_ms, 'retrieval_latency_ms': round((time.monotonic() - t1) * 1000, 1),
    }, ensure_ascii=False, indent=1))
    return qid, f'ok(c={len(cands)},br={len(items)},rej={gate_rejected},f={len(facets)},hop={bool(anchor)})'


def main():
    run_work = HERE / 'work' / 'run'
    work = Path(os.environ.get('LME_WORK', HERE / 'work' / 'dual_v2'))
    if work.resolve() in ((HERE / 'work' / 'run').resolve(), (HERE / 'work' / 'dual').resolve()):
        raise SystemExit('refusing to write into a frozen baseline')
    work.mkdir(parents=True, exist_ok=True)
    qids = sys.argv[2:] or subset_ids()
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    workers = min(8, int(os.environ.get('DUAL_WORKERS', '8')))
    env = {**os.environ, 'LME_WORK': str(work)}

    def run(args):
        return subprocess.run([sys.executable, *args], cwd=HERE, env=env, capture_output=True, text=True).returncode

    with ThreadPoolExecutor(workers) as ex:
        if stage in ('contexts', 'all'):
            def ctx(q):
                try:
                    return build_context(q, run_work, work)
                except Exception as e:
                    return q, f'error:{e!r}'[:200]
            for q, status in ex.map(ctx, qids):
                print(json.dumps(['context', q, status]), flush=True)
        if stage in ('answers', 'all'):
            jobs = [q for q in qids if (work / 'contexts' / SYSTEM / f'{q}.json').exists() and not (work / 'answers' / SYSTEM / f'{q}.json').exists()]
            for q, rc in ex.map(lambda q: (q, run(['answer.py', SYSTEM, q])), jobs):
                print(json.dumps(['answer', q, rc]), flush=True)
        if stage in ('grades', 'all'):
            jobs = [(p, q) for p in ('pass1', 'pass2', 'pass3') for q in qids
                    if (work / 'answers' / SYSTEM / f'{q}.json').exists() and not (work / 'grades' / p / SYSTEM / f'{q}.json').exists()]
            for (p, q), rc in ex.map(lambda j: (j, run(['grade.py', j[0], SYSTEM, j[1]])), jobs):
                print(json.dumps(['grade', p, q, rc]), flush=True)


if __name__ == '__main__':
    main()
