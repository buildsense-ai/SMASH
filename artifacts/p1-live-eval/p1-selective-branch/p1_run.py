"""One P1 job in a fresh process. Imports the pinned longmemeval modules unmodified; only rebinds
common.CASES_DIR to work/cases (shards of the 100 fresh questions) so nothing is written under longmemeval/.
usage: LME_WORK=<p1>/work LME_PROXY=http://127.0.0.1:<port> python p1_run.py flat <qid>
       ... p1_run.py branch <qid> | answer <system> <qid> | grade <pass> <system> <qid>
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LME = HERE.parent / 'longmemeval'
sys.path.insert(0, str(LME))
WORK = Path(os.environ['LME_WORK']).resolve()
assert WORK == (HERE / 'work').resolve(), f'refusing LME_WORK={WORK}'

import common  # noqa: E402

common.CASES_DIR = WORK / 'cases'
PLACEHOLDER_RUN = WORK / 'placeholder-diary'   # run_work for dual_v2/dual_v2p: non-empty Diary => branch_cap = BRANCH_BUDGET
PLACEHOLDER = '[branch-stage placeholder: non-empty Diary => branch_cap = BRANCH_BUDGET; the real Diary is applied at finalize]'


def main(job, *args):
    if job == 'flat':
        import systems
        q, = args
        assert (common.CASES_DIR / f'{q}.json').exists()
        systems.flat_rag(q, common.load_case(q))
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
