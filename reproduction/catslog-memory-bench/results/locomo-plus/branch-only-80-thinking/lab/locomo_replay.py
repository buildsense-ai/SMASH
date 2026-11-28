"""Repeat the four Pi configurations against a frozen LoCoMo pilot corpus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from agent_bench import ARMS, invoke
from lme_prepare import save
from run import encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--pi', default='pi')
    parser.add_argument('--obelisk', default='obelisk')
    args = parser.parse_args()
    base = args.baseline.resolve()
    out = args.work.resolve()
    manifest = json.loads((base/'manifest.json').read_text())
    for name in ('pi', 'obelisk'):
        binary = str(Path(shutil.which(getattr(args, name))).resolve())
        if subprocess.check_output([binary, '--version'], text=True).strip() != manifest[name]:
            raise ValueError(f'Expected {name} {manifest[name]}')
        setattr(args, name, binary)
    args.lme, args.model, args.provider = True, manifest['model'], manifest['provider']
    os.environ.update(LAB_BRANCH_MODE='bounded', LAB_CONTEXTUAL_RECALL='1')
    out.mkdir(parents=True, exist_ok=False)
    for name in manifest['builds']:
        (out/name).symlink_to(base/name, target_is_directory=True)
    save(out/'manifest.json', dict(manifest, recallMode='proactive-contextual', buildReuse=True))
    jobs = []
    for file in sorted(base.glob('*-plain.json')):
        task = file.name.removesuffix('-plain.json')
        prompt = json.loads(file.read_text())['prompt']
        jobs.extend((task, prompt, arm) for arm in ARMS)
    if len(jobs) != 36:
        raise ValueError('Expected nine complete pilot prompts')

    def answer(job):
        task, prompt, arm = job
        state = out/(task if task.startswith('plus-') else 'base')
        with tempfile.TemporaryDirectory() as cwd:
            row = invoke(args.pi, args, arm, encode(prompt), cwd, state)
        save(out/f'{task}-{arm}.json', dict(row, arm=arm, task=task, prompt=prompt))
        print(task, arm, row['status'], row['ms'], flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(answer, jobs))


if __name__ == '__main__': main()
