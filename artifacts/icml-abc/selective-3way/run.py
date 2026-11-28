"""One job in a fresh process. Imports the pinned longmemeval modules unmodified (read-only); rebinds
common.CASES_DIR to work/cases so nothing is written outside selective-3way/work.
usage: LME_WORK=<here>/work LME_PROXY=http://127.0.0.1:3492 python run.py
         stage_a <split> <qid>        re-embed the shared Flat/Gated-Raw index (system=stage_a) -> Stage-A features
         flat <qid>                   pinned systems.flat_rag; its own embeddings captured in-process -> Stage-A features ($0 extra)
         branch <qid>                 pinned dual_v2 -> dual_v2p -> branch_strip with the P1 placeholder Diary
         answer <system> <qid> | grade <pass> <system> <qid>
"""
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / 'p1-live-eval'
LME = P1 / 'longmemeval'
sys.path.insert(0, str(LME))
WORK = Path(os.environ['LME_WORK']).resolve()
assert WORK == (HERE / 'work').resolve(), f'refusing LME_WORK={WORK}'
assert os.environ.get('LME_PROXY', '').endswith(':3492'), 'proxy must be :3492'

import common  # noqa: E402

common.CASES_DIR = WORK / 'cases'
PLACEHOLDER_RUN = WORK / 'placeholder-diary'
PLACEHOLDER = '[branch-stage placeholder: non-empty Diary => branch_cap = BRANCH_BUDGET; the real Diary is applied at finalize]'
FROZEN_FLAT = {'diag52': LME / 'work' / 'run' / 'contexts' / 'flat_rag',
               'heldout100': LME / 'work' / 'heldout100' / 'contexts' / 'flat_rag',
               'ood100': P1 / 'p1-selective-branch' / 'work' / 'contexts' / 'flat_rag',
               'p2_50': WORK / 'contexts' / 'flat_rag'}


def chunks(case):
    """Byte-identical to systems.flat_rag chunking."""
    import systems
    out = []
    for idx, at, turns in common.sessions(case):
        stamp = at.strftime('%Y-%m-%d %H:%M')
        rnd = []
        for t in turns + [{'role': 'user', 'content': None}]:
            if t['role'] == 'user' and rnd:
                text = '\n'.join(f"{r['role']}: {r['content']}" for r in rnd)
                for i in range(0, len(text), systems.CHUNK_CHARS):
                    out.append((at, idx, f'[session {stamp}] ' + text[i:i + systems.CHUNK_CHARS]))
                rnd = []
            if t['content'] is not None:
                rnd.append(t)
    return out


def cos(a, b):  # identical formula to systems.flat_rag
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) + 1e-12)


def save_features(split, q, case, ch, vecs, qv, source):
    sys.path.insert(0, str(HERE))
    from dual_branch import bm25
    import policy
    cs = [cos(qv, v) for v in vecs]
    scored = sorted(((c, i) for i, c in enumerate(cs)), reverse=True)
    ctx, _ = common.pack([(rank, (ch[i][0], ch[i][1], i), ch[i][2]) for rank, (s, i) in enumerate(scored)])
    frozen = FROZEN_FLAT[split] / f'{q}.json'
    match, overlap = None, None
    if frozen.exists():
        fctx = json.loads(frozen.read_text())['context']
        match = fctx == ctx
        mine = {i for i, c in enumerate(ch) if c[2] in ctx}
        theirs = {i for i, c in enumerate(ch) if c[2] in fctx}
        overlap = {'mine': len(mine), 'frozen': len(theirs), 'shared': len(mine & theirs)}
    bm = bm25(case['question'], [c[2] for c in ch])
    sess = [c[1] for c in ch]
    f = policy.features(cs, sess, bm)
    common.atomic_write_text(WORK / 'stage_a' / f'{q}.json', json.dumps({
        'question_id': q, 'split': split, 'source': source, 'features': f, 'flat_context_identical': match, 'flat_chunk_overlap': overlap,
        'cos': [round(c, 6) for c in cs], 'sess': sess, 'bm25': [round(b, 4) for b in bm]}))


def main(job, *args):
    if job == 'stage_a':
        split, q = args
        case = common.load_case(q)
        ch = chunks(case)
        vecs = common.embed('stage_a', q, 'index', [c[2] for c in ch])
        qv = common.embed('stage_a', q, 'retrieve', [case['question']])[0]
        save_features(split, q, case, ch, vecs, qv, 'stage_a re-embed of the shared index')
    elif job == 'flat':
        import systems
        q, = args
        case = common.load_case(q)
        cap, orig = {}, systems.embed

        def capture(system, qid, stage, texts, batch=64):
            v = orig(system, qid, stage, texts, batch)
            cap[stage] = (list(texts), v)
            return v
        systems.embed = capture
        systems.flat_rag(q, case)
        ch = chunks(case)
        assert cap['index'][0] == [c[2] for c in ch] and cap['retrieve'][0] == [case['question']]
        save_features('p2_50', q, case, ch, cap['index'][1], cap['retrieve'][1][0], 'captured from the flat_rag arm (shared index, $0 extra)')
    elif job == 'branch':
        import branch_strip
        import dual_v2
        import dual_v2p
        q, = args
        assert (common.CASES_DIR / f'{q}.json').exists()
        common.atomic_write_text(PLACEHOLDER_RUN / 'contexts' / 'pledgemem_graph' / f'{q}.json',
                                 json.dumps({'question_id': q, 'context': PLACEHOLDER}))
        print(json.dumps([q, dual_v2.build_context(q, PLACEHOLDER_RUN, WORK)[1],
                          dual_v2p.build_context(q, PLACEHOLDER_RUN, WORK, WORK)[1], branch_strip.build(q, WORK)]), flush=True)
    elif job == 'answer':
        import answer
        assert (common.CASES_DIR / f'{args[1]}.json').exists()
        answer.run(*args)
    elif job == 'grade':
        import grade
        assert (common.CASES_DIR / f'{args[2]}.json').exists()
        grade.run(*args)
    else:
        raise SystemExit(f'unknown job {job}')


if __name__ == '__main__':
    main(*sys.argv[1:])
