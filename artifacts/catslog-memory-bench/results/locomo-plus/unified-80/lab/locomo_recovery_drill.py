"""Exercise an interrupted scoring run using eight real checkpoints in a temporary directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    runtime = work/'recovery'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join([str(runtime/'runner'), *map(str,(runtime/'wheels').glob('*.whl'))]))
    with tempfile.TemporaryDirectory() as directory:
        copy = Path(directory)
        for name in ('predictions','grades','states'):
            (copy/name).mkdir()
        (copy/'states/conv-26').symlink_to(work/'states/conv-26')
        shutil.copy(work/'config.json', copy/'config.json')
        names = sorted(p.name for p in (work/'grades').glob('original-conv-26-*.json') if p.name.split('-')[3] in ('0','1'))
        assert len(names)==8
        for name in names:
            for kind in ('predictions','grades'):
                shutil.copy(work/kind/name,copy/kind/name)
        missing = names[0]
        (copy/'grades'/missing).unlink()
        def snapshot():
            return {str(p.relative_to(copy)):(p.stat().st_mtime_ns,p.read_bytes()) for kind in ('grades','predictions') for p in (copy/kind).glob('*.json')}
        before=snapshot()
        child = '''import os,sys
from pathlib import Path
import locomo_full as run
original=run.atomic
def atomic(path,data):
    original(path,data)
    if path.parent.name=='grades' and os.environ['DRILL_CRASH']=='1': os._exit(73)
run.atomic=atomic
def forbidden(*args,**kwargs): raise AssertionError('Unexpected prediction or paid request')
run.invoke=forbidden
def reached_next_unbuilt(*args,**kwargs): raise SystemExit(74)
run.prepare=reached_next_unbuilt
sys.addaudithook(lambda event,args: forbidden() if event=='socket.connect' else None)
run.main()
'''
        command=[sys.executable,'-c',child,'--work',copy,'--original',runtime/'original','--plus',runtime/'plus','--pi',runtime/'pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js','--obelisk',runtime/'obelisk/node_modules/@obelisk-apps/cli/dist/cli/src/obelisk.js']
        for crash, expected in [('1',73),('0',74)]:
            proc=subprocess.run(command,env=dict(env, DRILL_CRASH=crash),capture_output=True,text=True,timeout=30)
            assert proc.returncode==expected, proc.stderr
            after=snapshot()
            assert all(after[key]==value for key,value in before.items())
            assert json.loads((copy/'grades'/missing).read_text())==json.loads((work/'grades'/missing).read_text())
            before=after
        report={'fixture':'First two original questions across all four arms','predictionsReused':8,'gradedBeforeRecovery':7,'gradesRecovered':1,'gradedAfterRestart':8,'paidRequests':0,'forcedExitAfterGradeCommit':73,'secondPassReachedNextUnbuiltState':True}
        print(json.dumps(report,indent=2))


if __name__=='__main__': main()
