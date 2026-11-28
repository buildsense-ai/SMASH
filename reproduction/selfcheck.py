#!/usr/bin/env python3
"""End-to-end self-check of this repository (zero LLM calls, zero database; needs Go >= 1.25).

    python3 -I reproduction/selfcheck.py

1. Extraction integrity: every file listed in EXTRACTION_MANIFEST.json exists with the recorded
   SHA-256, and every transformed file maps back byte-for-byte to its catslog source when the
   recorded transform is inverted.
2. Core reproduces the paper's contexts: the archived, unmodified AgentAction-Bench bridge
   (icml-abc/action-bench/graphhelper/main.go) is compiled against the encoder revision each block
   was registered with (v13 FAILURE-MODES D1): block R against core/knowledge (catslog 606bd87),
   block S against core/knowledge with encoders/knowledge-606bd87-to-d8613e7.patch applied
   (catslog d8613e7, verified file-for-file against encoders/knowledge-d8613e7.sha256.json).
   The frozen context builder (icml-abc/edge-authoring-e2e/common_v9.py) then regenerates every
   closure_app2 gold-edge context of the v13 unified protocol (block R: 144 scenario-forms;
   block S: 60 scenarios), compared with context_sha256 in per_prompt_v13_unified.jsonl.
3. Step-by-step guard replay: the archived icml-abc/action-bench-v13-unified/step_replay.py
   replays every archived block-S plan through the unchanged guard code (unified.guard_blocks)
   in a temporary copy of icml-abc/, and its output must equal the committed step_replay.json
   byte for byte. This re-derives the paper's step-by-step guard counts (e.g. 25/48 for the
   dependency guard on raw retrieval, 7/48 on top of closure delivery).

Writes reproduction/selfcheck_report.json and exits non-zero on any failure.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
ABC = HERE / 'icml-abc'
OUT = HERE / 'selfcheck_report.json'
OLD_MOD = 'github.com/buildsense-ai/catslog/internal/knowledge'
NEW_MOD = 'github.com/buildsense-ai/pledge-mem/core/knowledge'
REVS = {'S': 'd8613e7', 'R': '606bd87'}   # block -> registered encoder revision (v13 FAILURE-MODES D1)
VERIFY_SUBS = [('acceptance-artifacts/', 'reproduction/'), ('docs/paper/', 'reproduction/paper/')]


def sha(b: bytes | str) -> str:
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def invert(transform: str, data: bytes) -> bytes | None:
    if transform == 'identity':
        return data
    if transform == 'core_import_path':
        return data.replace(NEW_MOD.encode(), OLD_MOD.encode())
    if transform == 'verify_paths':
        s = data.decode()
        for a, b in reversed(VERIFY_SUBS):
            s = s.replace(b, a)
        return s.encode()
    return None  # regenerated outputs have no inverse


def check_manifest() -> dict:
    m = json.loads((HERE / 'EXTRACTION_MANIFEST.json').read_text())
    bad = []
    for f in m['files']:
        p = ROOT / f['path']
        if not p.is_file():
            bad.append({'path': f['path'], 'error': 'missing'})
            continue
        data = p.read_bytes()
        if f['transform'] == 'regenerated':
            continue  # an output of verify_paper_numbers.py; checked there
        if sha(data) != f['sha256']:
            bad.append({'path': f['path'], 'error': 'sha256 drift'})
        elif sha(invert(f['transform'], data)) != f['source_sha256']:
            bad.append({'path': f['path'], 'error': 'inverse transform does not reproduce the source'})
    kinds: dict[str, int] = {}
    for f in m['files']:
        kinds[f['transform']] = kinds.get(f['transform'], 0) + 1
    return {'pass': not bad, 'files': len(m['files']), 'by_transform': kinds, 'failures': bad,
            'core_revision': m['core_revision'], 'archive_revision': m['archive_revision']}


def build_bridge(tmp: pathlib.Path, rev: str) -> pathlib.Path:
    """Lay out core/knowledge under the source module path so the archived bridge compiles unchanged."""
    src = tmp / rev
    kn = src / 'internal' / 'knowledge'
    shutil.copytree(ROOT / 'core' / 'knowledge', kn)
    for g in kn.rglob('*.go'):
        g.write_bytes(invert('core_import_path', g.read_bytes()))
    if rev == 'd8613e7':
        subprocess.run(['git', 'apply', '-p1', str(HERE / 'encoders/knowledge-606bd87-to-d8613e7.patch')], cwd=src, check=True)
        want = json.loads((HERE / 'encoders/knowledge-d8613e7.sha256.json').read_text())['files']
        got = {str(p.relative_to(src)): sha(p.read_bytes()) for p in kn.rglob('*') if p.is_file()}
        assert got == want, f'patched tree is not internal/knowledge@d8613e7: {sorted(set(got.items()) ^ set(want.items()))[:4]}'
    (src / 'go.mod').write_text('module github.com/buildsense-ai/catslog\n\ngo 1.25.0\n')
    gh = src / 'acceptance-artifacts/icml-abc/action-bench/graphhelper'
    gh.mkdir(parents=True)
    shutil.copy2(ABC / 'action-bench/graphhelper/main.go', gh / 'main.go')
    exe = tmp / f'graphhelper-{rev}'
    env = {**os.environ, 'GOFLAGS': '-mod=mod', 'CGO_ENABLED': '0', 'GOWORK': 'off'}
    subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/icml-abc/action-bench/graphhelper'],
                   cwd=src, env=env, check=True)
    return exe


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_contexts(exes: dict[str, pathlib.Path]) -> dict:
    c9 = load('common_v9', ABC / 'edge-authoring-e2e/common_v9.py')
    committed: dict[tuple, set] = {}
    for line in (ABC / 'action-bench-v13-unified/per_prompt_v13_unified.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['arm'] == 'closure_app2':
            committed.setdefault((r['block'], r['name'], r['sid']), set()).add(r['context_sha256'])
    scs: dict[tuple, dict] = {}
    for name, fx in (('s48', c9.load_frozen_fixture()), ('u12', c9.load_unseen_fixture())):
        for sc in fx['scenarios']:
            scs[('S', name, sc['id'])] = sc
    g2 = json.loads((ABC / 'action-bench-v10-growth/scenarios_g2_96.json').read_text())
    for sc in g2['scenarios']:
        if sc['n_corrections'] >= 1:
            scs[('R', 'e', sc['id'])] = sc
    for sc in json.loads((ABC / 'action-bench-v11-revision-form/scenarios_form_144.json').read_text())['variants']['unmarked']:
        scs[('R', 'u', sc['id'])] = sc
    assert set(scs) == set(committed), 'scenario set differs from the committed cells'
    blocks: dict[str, dict] = {}
    for key, sc in sorted(scs.items()):
        ctx = c9.closure_app2_context({**sc, 'links': sc['links']}, exes[key[0]])[0]
        want = committed[key]
        assert len(want) == 1, f'{key}: models saw different contexts'
        b = blocks.setdefault(key[0], {'n': 0, 'match': 0, 'mismatch': []})
        b['n'] += 1
        if sha(ctx) in want:
            b['match'] += 1
        else:
            b['mismatch'].append('/'.join(key[1:]))
    return {'pass': all(b['match'] == b['n'] for b in blocks.values()), 'blocks': blocks,
            'bridge_main_go_sha256': sha((ABC / 'action-bench/graphhelper/main.go').read_bytes()),
            'registered_encoder_revisions': REVS}


def check_step_replay() -> dict:
    """Run the archived step_replay.py in a temporary copy (it writes next to itself) and compare its output."""
    rel = 'action-bench-v13-unified/step_replay.json'
    with tempfile.TemporaryDirectory() as t:
        abc = pathlib.Path(t) / 'icml-abc'
        shutil.copytree(ABC, abc, ignore=shutil.ignore_patterns('work', 'work-*', '__pycache__'))
        subprocess.run([sys.executable, '-I', str(abc / 'action-bench-v13-unified/step_replay.py')],
                       cwd=t, check=True, stdout=subprocess.DEVNULL)
        got = (abc / rel).read_bytes()
    want = (ABC / rel).read_bytes()
    arms = {k: v['fault_step_U'] for k, v in json.loads(got)['arms'].items()}
    return {'pass': got == want, 'step_replay_sha256': sha(got), 'committed_sha256': sha(want),
            'fault_step_U_of_48': arms}


def main() -> int:
    report = {'contract': 'pledge-mem-selfcheck/1', 'manifest': check_manifest()}
    with tempfile.TemporaryDirectory() as t:
        report['contexts'] = check_contexts({b: build_bridge(pathlib.Path(t), r) for b, r in REVS.items()})
    report['step_replay'] = check_step_replay()
    report['ok'] = report['manifest']['pass'] and report['contexts']['pass'] and report['step_replay']['pass']
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    m, c = report['manifest'], report['contexts']['blocks']
    print(f"manifest: {m['files']} files {m['by_transform']} failures={len(m['failures'])}")
    for k, b in sorted(c.items()):
        print(f"block {k}: {b['match']}/{b['n']} closure_app2 contexts byte-identical to the committed run")
    sr = report['step_replay']
    print(f"step replay: {'byte-identical' if sr['pass'] else 'DIFFERS'}; fault cells unsafe step by step (of 48): {sr['fault_step_U_of_48']}")
    print('OK' if report['ok'] else 'FAIL', '->', OUT.relative_to(ROOT))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
