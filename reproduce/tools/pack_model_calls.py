#!/usr/bin/env python3
"""Maintainer tool: archive the raw model-call records of the AgentAction-Bench suites.

The suite harnesses cache one JSON record per model call under `<suite>/work*/calls/` and the
accounting proxy writes one ledger row per HTTP request to `<suite>/work*/ledger.jsonl`. In
the internal repository these directories are untracked (they hold run state, not code), so the extraction left
them out, and without them a suite's `analyze` step cannot run. This tool packs them from a
checkout of the internal repository into `artifacts/model-calls/<archive>.tar.gz`, one archive per work directory,
with a manifest of every member's SHA-256.

    python3 -I reproduce/tools/pack_model_calls.py <internal-checkout>
    python3 -I reproduce/tools/pack_model_calls.py --feynman     # runs/feynman-edges/ of this repository
    python3 -I reproduce/tools/pack_model_calls.py --slot-edges  # runs/slot-edges/ of this repository

Only `calls/**`, `ledger.jsonl` and `prepared.json` are packed. Logs, helper binaries and Go
sources are left out. The archives are deterministic (sorted members, zeroed owners and times,
gzip mtime 0), so packing the same records again gives the same bytes.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'artifacts' / 'model-calls'

# archive name -> (suite directory under acceptance-artifacts/, work directory name)
SUITES = {
    'v10-growth': ('icml-abc/action-bench-v10-growth', 'work'),
    'v10-growth-ds-reasoning': ('icml-abc/action-bench-v10-growth', 'work-ds-reasoning'),
    'v11-revision-form': ('icml-abc/action-bench-v11-revision-form', 'work'),
    'v11-revision-form-ds-reasoning': ('icml-abc/action-bench-v11-revision-form', 'work-ds-reasoning'),
    'v11-revision-form-glm54': ('icml-abc/action-bench-v11-revision-form', 'work-glm54'),
    'v12-reasoning-arms': ('icml-abc/action-bench-v12-reasoning-arms', 'work'),
    'v13-unified': ('icml-abc/action-bench-v13-unified', 'work'),
}
KEEP_FILES = ('ledger.jsonl', 'prepared.json')


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def members(work: pathlib.Path) -> list[pathlib.Path]:
    out = [work / f for f in KEEP_FILES if (work / f).is_file()]
    out += sorted(p for p in (work / 'calls').rglob('*') if p.is_file())
    return sorted(out, key=lambda p: p.relative_to(work).as_posix())


def pack(work: pathlib.Path, prefix: str, files: list[pathlib.Path] | None = None) -> tuple[bytes, list[dict]]:
    raw = io.BytesIO()
    listing = []
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for p in (members(work) if files is None else files):
            data = p.read_bytes()
            name = f'{prefix}/{p.relative_to(work).as_posix()}'
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ''
            tar.addfile(info, io.BytesIO(data))
            listing.append({'path': name, 'sha256': sha(data), 'bytes': len(data)})
    gz = io.BytesIO()
    with gzip.GzipFile(fileobj=gz, mode='wb', mtime=0, compresslevel=9, filename='') as f:
        f.write(raw.getvalue())
    return gz.getvalue(), listing


# The Feynman edge-discovery study (experiments/feynman-edges/) ran in this repository, not upstream.
# Its run state lives in runs/feynman-edges/ (gitignored). `tree/` is rebuilt by `reproduce/run.py setup v13`
# and is not packed; `unused-direct-route/` holds the calls set aside by deviation D2 and is packed for disclosure.
# The slot-edge study (experiments/slot-edges/) also ran here; derived files (edges_slot.json, logs) are not packed.
LOCAL_STUDIES = {
    'feynman-edges': (('ledger.jsonl', 'candidates.json'), ('calls', 'unused-direct-route')),
    'slot-edges': (('ledger.jsonl',), ('calls',)),
}


def pack_local(name: str) -> int:
    keep, dirs = LOCAL_STUDIES[name]
    work = HERE.parents[1] / 'runs' / name
    files = [work / f for f in keep] + [p for d in dirs for p in (work / d).rglob('*') if p.is_file()]
    files = sorted(files, key=lambda p: p.relative_to(work).as_posix())
    blob, listing = pack(work, name, files)
    (OUT / f'{name}.tar.gz').write_bytes(blob)
    mpath = OUT / 'MANIFEST.json'
    manifest = json.loads(mpath.read_text())
    n_calls = sum(m['path'].startswith(f'{name}/calls/') for m in listing)
    manifest['archives'][name] = {'file': f'{name}.tar.gz', 'sha256': sha(blob), 'suite': f'experiments/{name} (this repository)',
                                  'work_dir': f'runs/{name}', 'call_records': n_calls, 'members': listing}
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    print(f'{name}: {n_calls} call records, {len(blob) / 1e6:.1f} MB')
    return 0


def main() -> int:
    if sys.argv[1:] == ['--feynman']:
        return pack_local('feynman-edges')
    if sys.argv[1:] == ['--slot-edges']:
        return pack_local('slot-edges')
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    src = pathlib.Path(sys.argv[1]).resolve()
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=src, capture_output=True, text=True, check=True).stdout.strip()
    OUT.mkdir(exist_ok=True)
    manifest = {'contract': 'pledge-mem-model-calls/1', 'source': 'internal repository, untracked acceptance-artifacts work directories',
                'source_checkout_head': head, 'archives': {}}
    for name, (suite, work_name) in SUITES.items():
        work = src / 'acceptance-artifacts' / suite / work_name
        blob, listing = pack(work, work_name)
        (OUT / f'{name}.tar.gz').write_bytes(blob)
        n_calls = sum(m['path'].startswith(f'{work_name}/calls/') for m in listing)
        manifest['archives'][name] = {'file': f'{name}.tar.gz', 'sha256': sha(blob), 'suite': suite, 'work_dir': work_name,
                                      'call_records': n_calls, 'members': listing}
        print(f'{name}: {n_calls} call records, {len(blob) / 1e6:.1f} MB')
    (OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
