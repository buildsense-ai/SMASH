"""pledgemem_dual_v2p: Controlled Stage-2 Epistemic Premise-Match Gate ablation on top of pledgemem_dual_v2.

Holds Stage-1 discovery 100% identical to pledgemem_dual_v2 (deterministically reconstructing the
exact same candidate chunks from build_rounds(case) via frozen work/dual_v2 candidate_pins,
read-only), keeps the exact same plain(quote) in plain(source) deterministic verification gate,
exact same 16,384 B total context budget, exact same answer.py and 3-pass grade.py.

Writes ONLY under LME_WORK (default work/dual_v2p/). Never touches work/run/, work/dual/, or work/dual_v2/.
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

from common import CONTEXT_BYTES, HERE, atomic_write_text, chat, load_case, subset_ids  # noqa: E402
from dual_branch import BRANCH_BUDGET, SELECTION, build_rounds, pack_diary_within, plain  # noqa: E402
from dual_v2 import ADDENDUM, quote_window  # noqa: E402

SYSTEM = 'pledgemem_dual_v2p'

PREMISE_GATE = (
    ' PREMISE-MATCH AUDIT: Before selecting any record as supporting evidence, verify that every specific named '
    'entity or hard qualifier in the question (exact job title/role, city/neighborhood/location, person name, '
    'company/organization, or distinct named product/model) actually matches the record. General category words '
    'or action paraphrases (such as "kitchen gadget" for Instant Pot, "charity events" for a charity run/gala, '
    '"concerts" for a specific show, or "fixed/serviced" for installing/upgrading parts) ARE valid matches and '
    'MUST be selected as "support". However, if the question asks about a SPECIFIC title, place, person, company, '
    'or product X, and NO candidate establishes X — while a candidate explicitly establishes a DIFFERENT neighboring '
    'title, place, person, company, or product Y (for example, asking about one job title when the record states a '
    'different job title, or asking about one city/neighborhood/company when the record states a different one) — '
    'do NOT select it as supporting evidence. Instead, mark that JSON object with "role":"premise_mismatch" '
    '(otherwise omit "role" or set "role":"support"). Every object still requires integer "index" and a short '
    'verbatim "quote" from that record. Return [] when there is neither supporting evidence nor a specific '
    'premise-mismatch record.'
)

SUPPORT_HEADER = '=== VERIFIED MEMORY BRANCH EVIDENCE (verbatim-quote & pin gated from Execution Log) ===\n'
MISMATCH_HEADER = (
    '=== VERIFIED PREMISE-MISMATCH AUDIT (verbatim-quote & pin gated from Execution Log) ===\n'
    'No verified execution-log record matches the exact entity, title, location, or named attribute asked in the question.\n'
    'The closest verified execution-log record(s) instead establish a different entity/qualifier:\n'
)


def verify_selections_v2p(text, rows):
    """Deterministic verbatim-quote & pin verification gate with support vs premise_mismatch tagging.
    Returns (supports, mismatches, rejected_count, parse_error). Never injects unverified text.
    """
    if not text or not text.strip() or 'DSML' in text:
        return [], [], 0, None
    start, end = text.find('['), text.rfind(']')
    if start < 0 or end < start:
        return [], [], 0, 'no_json_array'
    try:
        items = json.loads(text[start:end + 1])
    except Exception as e:
        return [], [], 0, f'json_error:{e!r}'[:120]
    if not isinstance(items, list):
        return [], [], 0, 'not_a_list'

    supports, mismatches, seen_sup, seen_mis, rejected = [], [], set(), set(), 0
    for item in items:
        if not isinstance(item, dict):
            rejected += 1
            continue
        index, quote = item.get('index'), item.get('quote')
        role = item.get('role', 'support')
        if role not in ('support', 'premise_mismatch'):
            rejected += 1
            continue
        if type(index) is not int or not (0 <= index < len(rows)):
            rejected += 1
            continue
        if not isinstance(quote, str) or not quote.strip() or plain(quote) not in plain(rows[index]['text']):
            rejected += 1
            continue
        if role == 'support':
            if index not in seen_sup:
                seen_sup.add(index)
                supports.append((index, quote.strip()))
        else:
            if index not in seen_mis:
                seen_mis.add(index)
                mismatches.append((index, quote.strip()))
    return supports, mismatches, rejected, None


def build_context(qid, run_work, v2_work, work):
    out_path = work / 'contexts' / SYSTEM / f'{qid}.json'
    if out_path.exists():
        return qid, 'cached'

    case = load_case(qid)
    diary_ctx = json.loads((run_work / 'contexts' / 'pledgemem_graph' / f'{qid}.json').read_text())['context']
    v2_meta = json.loads((v2_work / 'contexts' / 'pledgemem_dual_v2' / f'{qid}.json').read_text())

    # Deterministically reconstruct exact frozen Stage-1 candidates from build_rounds(case).
    rounds = build_rounds(case)
    by_pin = {r['pin']: r for r in rounds}
    cands = [by_pin[pin] for pin in v2_meta['candidate_pins']]

    t1 = time.monotonic()
    user_msg = json.dumps({
        'question_date': case['question_date'],
        'question': case['question'],
        'candidates': [{'index': i, 'pin': r['pin'], 'text': r['text']} for i, r in enumerate(cands)],
    }, ensure_ascii=False)

    sel_raw, sel_err = '', None
    try:
        sel_raw, _ = chat(
            SYSTEM, qid, 'branch_select',
            [{'role': 'system', 'content': SELECTION + ADDENDUM + PREMISE_GATE},
             {'role': 'user', 'content': user_msg}],
            8192, json_mode=False,
        )
    except Exception as e:
        sel_err = repr(e)[:200]

    if sel_err:
        supports, mismatches, gate_rejected, sel_parse = [], [], 0, sel_err
    else:
        supports, mismatches, gate_rejected, sel_parse = verify_selections_v2p(sel_raw, cands)

    # Strict precedence: if ANY verified support exists, emit standard Branch evidence.
    # Emit Premise-Mismatch Audit ONLY when support == 0 and mismatch > 0.
    if supports:
        mode = 'support'
        chosen = supports
        header = SUPPORT_HEADER
    elif mismatches:
        mode = 'premise_mismatch'
        chosen = mismatches
        header = MISMATCH_HEADER
    else:
        mode = 'empty'
        chosen = []
        header = ''

    branch_cap = CONTEXT_BYTES if not diary_ctx else BRANCH_BUDGET
    blocks, used, items, windowed = [], len(header.encode()), [], 0
    for idx, quote in sorted(chosen, key=lambda x: x[0]):
        r = cands[idx]
        win = quote_window(r['text'], quote)
        body = win if win is not None else r['text']
        stamp = r['at'].strftime('%Y-%m-%d %H:%M')
        entry = f"[session {stamp} | pin={r['pin']} | verified_quote=\"{quote}\"]\n{body}"
        size = len(entry.encode()) + 2
        if used + size <= branch_cap:
            blocks.append(entry)
            used += size
            windowed += int(win is not None)
            items.append({'pin': r['pin'], 'quote': quote, 'body': body, 'windowed': win is not None, 'role': mode})

    branch_text = (header + '\n\n'.join(blocks)) if blocks else ''
    diary_header = '\n\n=== CONVERGENT DIARY CLOSURE ===\n' if branch_text else ''
    remaining = CONTEXT_BYTES - len(branch_text.encode()) - len(diary_header.encode())
    diary_packed, diary_nodes = pack_diary_within(diary_ctx, remaining)
    final = (branch_text + diary_header + diary_packed if branch_text else diary_packed) if diary_packed else branch_text
    assert len(final.encode()) <= CONTEXT_BYTES, f'budget overflow on {qid}'

    atomic_write_text(out_path, json.dumps({
        'question_id': qid,
        'system': SYSTEM,
        'context': final,
        'context_bytes': len(final.encode()),
        'branch_mode': mode,
        'branch_bytes': len(branch_text.encode()),
        'diary_bytes': len(diary_packed.encode()),
        'diary_nodes_kept': diary_nodes,
        'facets': v2_meta['facets'],
        'anchor': v2_meta['anchor'],
        'anchor_pin': v2_meta['anchor_pin'],
        'candidates_base': v2_meta['candidates_base'],
        'candidates_offered': len(cands),
        'candidate_pins': [r['pin'] for r in cands],
        'branch_support_verified': len(supports),
        'branch_mismatch_verified': len(mismatches),
        'branch_verified_count': len(chosen),
        'branch_delivered_count': len(items),
        'branch_windowed_count': windowed,
        'branch_gate_rejected': gate_rejected,
        'branch_parse_error': sel_parse,
        'branch_items': items,
        'index_elapsed_ms': v2_meta['index_elapsed_ms'],
        'retrieval_latency_ms': round((time.monotonic() - t1) * 1000, 1),
    }, ensure_ascii=False, indent=1))
    return qid, f'ok(mode={mode},br={len(items)},sup={len(supports)},mis={len(mismatches)},rej={gate_rejected})'


def main():
    run_work = HERE / 'work' / 'run'
    v2_work = HERE / 'work' / 'dual_v2'
    work = Path(os.environ.get('LME_WORK', HERE / 'work' / 'dual_v2p'))
    frozen_dirs = {(HERE / 'work' / d).resolve() for d in ('run', 'dual', 'dual_v2')}
    if work.resolve() in frozen_dirs:
        raise SystemExit('refusing to write into a frozen baseline')
    work.mkdir(parents=True, exist_ok=True)
    qids = sys.argv[2:] or subset_ids()
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    workers = min(8, int(os.environ.get('DUAL_WORKERS', '6')))
    env = {**os.environ, 'LME_WORK': str(work)}

    def run(args):
        return subprocess.run([sys.executable, *args], cwd=HERE, env=env, capture_output=True, text=True).returncode

    with ThreadPoolExecutor(workers) as ex:
        if stage in ('contexts', 'all'):
            def ctx(q):
                try:
                    return build_context(q, run_work, v2_work, work)
                except Exception as e:
                    return q, f'error:{e!r}'[:200]
            for q, status in ex.map(ctx, qids):
                print(json.dumps(['context', q, status]), flush=True)
        if stage in ('answers', 'all'):
            jobs = [q for q in qids if (work / 'contexts' / SYSTEM / f'{q}.json').exists()
                    and not (work / 'answers' / SYSTEM / f'{q}.json').exists()]
            for q, rc in ex.map(lambda q: (q, run(['answer.py', SYSTEM, q])), jobs):
                print(json.dumps(['answer', q, rc]), flush=True)
        if stage in ('grades', 'all'):
            jobs = [(p, q) for p in ('pass1', 'pass2', 'pass3') for q in qids
                    if (work / 'answers' / SYSTEM / f'{q}.json').exists()
                    and not (work / 'grades' / p / SYSTEM / f'{q}.json').exists()]
            for (p, q), rc in ex.map(lambda j: (j, run(['grade.py', j[0], SYSTEM, j[1]])), jobs):
                print(json.dumps(['grade', p, q, rc]), flush=True)


if __name__ == '__main__':
    main()
