"""Replay a measured append against immutable prefix/full snapshots, plus the full-history QA run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile
import time

from agent_bench import ARMS, invoke
from lme_memory import build_graph
from lme_prepare import save, ms
from run import encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--pi', default='pi'); parser.add_argument('--obelisk', default='obelisk')
    args = parser.parse_args()
    root=args.work.resolve(); out=args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    report=json.loads((root/'manifest.json').read_text()); question=json.loads((root/'question.json').read_text())
    args.pi=str(Path(shutil.which(args.pi)).resolve()); args.obelisk=str(Path(shutil.which(args.obelisk)).resolve())
    args.provider=report['provider']; args.model=report['model']; args.lme=True
    report.update(question=question, officialJudge='pending', fullHistoryRuns=4,
                  freshnessProtocol='Independent Pi sessions on frozen cuts selected by recorded build wall times. Offset is replayed. Deadline is 30000 ms.',
                  diary='Question-blind verbatim quote author, deterministic source-span verification, joint publication of Memory and Diary. No semantic verifier.',
                  mainBytes=8192,branchInternalBytes=12288)
    for name in ('prefix','final'):
        state=root/name; start=time.monotonic()
        build_graph(state,json.loads((state/'notes.json').read_text()))
        phase=report['phases'][name]
        phase['graphIndexMs']=ms(start)
        phase['pledgememBuildMs']=phase['authorWallMs']+phase['graphIndexMs']
    final=report['phases']['final']
    def run(arm,offset):
        publish=final['obeliskBuildMs'] if arm=='obelisk' else final['pledgememBuildMs']
        cut='final' if offset is None or offset*1000>=publish else 'prefix'
        with tempfile.TemporaryDirectory() as cwd:
            result=invoke(args.pi,args,arm,encode(question),cwd,root/cut)
        result.update(arm=arm,offsetSeconds=offset,cut=cut if arm!='plain' else 'no history',
                      within30s=result['ms']<=30000,question_id=report['case'])
        name='full' if offset is None else f't{offset}'
        save(out/f'{name}-{arm}.json',result)
        print(name,arm,cut,result['status'],result['ms'],repr(result['text'])[:100],flush=True)
        if offset is None:
            (out/f'{arm}.hyp.jsonl').write_text(encode({'question_id':report['case'],'hypothesis':result['text']})+'\n')
        return {k:result[k] for k in ('arm','offsetSeconds','cut','status','ms','within30s','text','tokens') if k in result}
    runs=[]
    for offset in (None,0,5,30,120):
        with ThreadPoolExecutor(max_workers=4) as pool:
            runs.extend(pool.map(lambda arm:run(arm,offset),ARMS))
        report['runs']=runs
        save(out/'summary.json',report)


if __name__=='__main__': main()
