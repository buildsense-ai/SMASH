#!/usr/bin/env python3
"""Run the archived AgentAction-Bench harnesses from this repository, offline or live.

The harnesses under artifacts/icml-abc/ are archived as they ran (see PROVENANCE.json) and pin their
own SHA-256, so they are never edited. They expect their original layout (`acceptance-artifacts/`,
`internal/knowledge`, a git history for the encoder revision) and their uncommitted run state
(`work*/calls`, `ledger.jsonl`). This launcher builds that layout in a separate directory from
this repository alone:

  * `internal/knowledge` and the Go helper binaries come from core/ (internal revision 606bd87) and, for the
    revision d8613e7, from artifacts/encoders/knowledge-606bd87-to-d8613e7.patch, verified file by file;
    helpers that would otherwise be built with `git show <rev>` are placed with the stamp the
    harness checks, so it uses them as it would its own cache;
  * the run state comes from artifacts/model-calls/*.tar.gz (one record per model call, plus the
    accounting ledger), verified against model-calls/MANIFEST.json.

Usage
    python3 -I reproduce/run.py list
    python3 -I reproduce/run.py replay [SUITE ...]   # offline: rerun every analysis step on the
                                                        # archived model calls; every file a step
                                                        # writes must equal the committed one
    python3 -I reproduce/run.py wire [v13]           # offline: a fresh v13 run over HTTP, through
                                                        # the archived accounting proxy and
                                                        # gateway/router.py in replay mode; every
                                                        # prompt must hit the archive and the
                                                        # analysis must equal the committed one
    python3 -I reproduce/run.py live SUITE DIR --config my-router.json [--smoke] [--yes]
                                                        # live: run the benchmark suite against
                                                        # real models through gateway/router.py
                                                        # and the accounting proxy, then compare
                                                        # with the committed analysis; rerun to
                                                        # resume (calls are cached in DIR)
    python3 -I reproduce/run.py compare SUITE DIR    # the comparison step on its own
    python3 -I reproduce/run.py setup SUITE DIR      # the tree of `live` only; prints the
                                                        # commands to run each step by hand

`replay` needs Python >= 3.10 and Go >= 1.25, and makes no network call. It writes
reproduce/reports/replay_report.json, which is byte-identical on rerun.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
ART = ROOT / 'artifacts'                 # archived evidence (see artifacts/README.md)
CALLS = ART / 'model-calls'
REPORT = HERE / 'reports' / 'replay_report.json'
COPY = ('icml-abc', 'p1-live-eval', 'arch-hardening')   # placed under acceptance-artifacts/
MAIN_GO = 'icml-abc/action-bench/graphhelper/main.go'

# Each suite: its directory, the archives restored into it, the helper binaries placed in its work
# directory (path, encoder revision, stamp path, stamp revision field), the replay steps in order,
# and the live port its README registers. A step is (argv, extra environment).
SUITES = {
    'v10': {
        'dir': 'icml-abc/action-bench-v10-growth', 'paper': 'App. B.3, Table 5 (growth) and its post hoc reasoning-mode rerun',
        'archives': ['v10-growth', 'v10-growth-ds-reasoning'], 'helpers': [], 'port': 3497,
        'steps': [(['growth.py'], {}), (['analyze.py'], {}), (['reasoning.py', 'selfcheck'], {}), (['reasoning.py', 'analyze'], {})],
        'live': [('prep', ['growth.py']), ('smoke', ['run.py', 'smoke']), ('all', ['run.py', 'all']), ('analyze', ['analyze.py'])],
        'analysis': 'analysis_growth.json',
    },
    'v11': {
        'dir': 'icml-abc/action-bench-v11-revision-form', 'paper': 'App. B.3, Table 6 (revision form), GLM-5.4 replication, reasoning-mode test',
        'archives': ['v11-revision-form', 'v11-revision-form-ds-reasoning', 'v11-revision-form-glm54'], 'helpers': [], 'port': 3498,
        'steps': [(['form.py'], {}), (['analyze.py'], {}), (['reasoning.py', 'selfcheck'], {}), (['reasoning.py', 'analyze'], {}),
                  (['replicate.py', 'selfcheck'], {}), (['replicate.py', 'analyze'], {})],
        'live': [('prep', ['form.py']), ('smoke', ['run.py', 'smoke']), ('all', ['run.py', 'all']), ('analyze', ['analyze.py'])],
        'analysis': 'analysis_form.json',
    },
    'v12': {
        'dir': 'icml-abc/action-bench-v12-reasoning-arms', 'paper': 'App. B.3, B.4, B.7 (closure arms and edge authoring with reasoning)',
        'archives': ['v12-reasoning-arms'], 'port': 3499,
        'helpers': [('work/bin/graphhelper', 'd8613e7', 'work/bin/built.json')],
        'steps': [(['arms.py', 'selfcheck'], {}), (['arms.py', 'analyze'], {})],
        'live': [('prep', ['arms.py', 'selfcheck']), ('smoke', ['arms.py', 'smoke']), ('all', ['arms.py', 'all']),
                 ('fill', ['arms.py', 'fill']), ('analyze', ['arms.py', 'analyze'])],
        'analysis': 'analysis_v12_reasoning_arms.json',
    },
    'v13': {
        'dir': 'icml-abc/action-bench-v13-unified', 'paper': 'Tables 1-2, Sections 4.2-4.3 (unified protocol)',
        'archives': ['v13-unified'], 'port': 3500,
        'helpers': [('work/bin/graphhelper-d8613e7', 'd8613e7', 'work/bin/built-d8613e7.json'),
                    ('work/bin/graphhelper-606bd87', '606bd87', 'work/bin/built-606bd87.json')],
        'steps': [(['unified.py', 'selfcheck'], {}), (['unified.py', 'offline'], {}), (['unified.py', 'analyze'], {}), (['step_replay.py'], {})],
        'live': [('prep', ['unified.py', 'selfcheck']), ('smoke', ['unified.py', 'smoke']), ('all', ['unified.py', 'all']),
                 ('analyze', ['unified.py', 'analyze'])],
        'analysis': 'analysis_v13_unified.json',
    },
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _selfcheck():
    spec = importlib.util.spec_from_file_location('pledge_selfcheck', HERE / 'selfcheck.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # defines functions only
    return mod


def go_env() -> dict:
    return {**os.environ, 'CGO_ENABLED': '0', 'GOWORK': 'off', 'GOFLAGS': '-mod=mod'}


# ---------------------------------------------------------------- layout
def build_layout(dest: pathlib.Path, suites: list[str]) -> None:
    """dest becomes a tree in the original layout: go.mod, internal/knowledge (606bd87), acceptance-artifacts/."""
    sc = _selfcheck()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'go.mod').write_text('module github.com/buildsense-ai/pledgemem\n\ngo 1.25.0\n')
    kn = dest / 'internal' / 'knowledge'
    shutil.copytree(ROOT / 'core' / 'knowledge', kn)
    for g in kn.rglob('*.go'):
        g.write_bytes(sc.invert('core_import_path', g.read_bytes()))
    aa = dest / 'acceptance-artifacts'
    for d in COPY:
        shutil.copytree(ART / d, aa / d, ignore=shutil.ignore_patterns('work', 'work-*', '__pycache__'))
    main_go_sha = sha((ART / MAIN_GO).read_bytes())
    with tempfile.TemporaryDirectory() as t:
        built: dict[str, pathlib.Path] = {}
        for s in suites:
            for rel, rev, stamp in SUITES[s]['helpers']:
                if rev not in built:
                    built[rev] = sc.build_bridge(pathlib.Path(t), rev)
                exe = aa / SUITES[s]['dir'] / rel
                exe.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(built[rev], exe)
                (aa / SUITES[s]['dir'] / stamp).write_text(json.dumps({'rev': rev, 'main_go': main_go_sha}))


def restore_calls(suite_dir: pathlib.Path, names: list[str]) -> int:
    manifest = json.loads((CALLS / 'MANIFEST.json').read_text())['archives']
    n = 0
    for name in names:
        m = manifest[name]
        blob = (CALLS / m['file']).read_bytes()
        assert sha(blob) == m['sha256'], f'model-calls/{m["file"]}: SHA-256 differs from MANIFEST.json'
        want = {x['path']: x['sha256'] for x in m['members']}
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(blob)), mode='r:') as tar:
            for info in tar.getmembers():
                assert info.isfile() and info.name in want and '..' not in info.name.split('/'), f'unexpected member {info.name}'
                data = tar.extractfile(info).read()
                assert sha(data) == want.pop(info.name), f'{name}: {info.name} differs from MANIFEST.json'
                out = suite_dir / info.name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
                n += 1
        assert not want, f'{name}: members missing from the archive: {sorted(want)[:3]}'
    return n


# ---------------------------------------------------------------- replay
def _files(d: pathlib.Path) -> list[pathlib.Path]:
    return [p for p in sorted(d.rglob('*'))
            if p.is_file() and not p.relative_to(d).parts[0].startswith('work') and '__pycache__' not in p.parts]


def tree(d: pathlib.Path) -> dict[str, str]:
    return {p.relative_to(d).as_posix(): sha(p.read_bytes()) for p in _files(d)}


def mtimes(d: pathlib.Path) -> dict[str, int]:
    return {p.relative_to(d).as_posix(): p.stat().st_mtime_ns for p in _files(d)}


def replay(names: list[str]) -> int:
    report = {'contract': 'pledge-mem-replay/1', 'model_calls': 0, 'network': 'none', 'suites': {}}
    ok = True
    with tempfile.TemporaryDirectory() as t:
        root = pathlib.Path(t) / 'tree'
        print(f'building the original-layout tree and Go helpers in {root} ...', flush=True)
        build_layout(root, names)
        for name in names:
            s = SUITES[name]
            d = root / 'acceptance-artifacts' / s['dir']
            n_files = restore_calls(d, s['archives'])
            before, t_before = tree(d), mtimes(d)
            committed = tree(ART / s['dir'])
            assert before == committed, f'{name}: layout copy differs from the repository'
            steps = []
            for argv, extra in s['steps']:
                print(f'[{name}] python3 {" ".join(argv)}', flush=True)
                r = subprocess.run([sys.executable, '-E', '-s', *argv], cwd=d, env={**go_env(), **extra},
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                steps.append({'argv': argv, 'exit': r.returncode})
                if r.returncode != 0:
                    print(r.stdout[-4000:])
                    break
            after = tree(d)
            regenerated = sorted(k for k, v in mtimes(d).items() if t_before.get(k) != v)
            changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            prepared = []
            for arch in s['archives']:
                m = json.loads((CALLS / 'MANIFEST.json').read_text())['archives'][arch]
                for x in m['members']:
                    if x['path'].endswith('/prepared.json'):
                        prepared.append({'file': x['path'], 'reproduced': sha((d / x['path']).read_bytes()) == x['sha256']})
            passed = (all(st['exit'] == 0 for st in steps) and len(steps) == len(s['steps']) and not changed and bool(regenerated)
                      and all(p['reproduced'] for p in prepared))
            ok &= passed
            report['suites'][name] = {
                'suite': s['dir'], 'paper': s['paper'], 'archives': s['archives'], 'restored_files': n_files,
                'steps': steps, 'files_rewritten_by_steps': regenerated, 'files_differing_from_committed': changed, 'prepared_json': prepared, 'pass': passed}
            print(f'[{name}] {"PASS" if passed else "FAIL"}: {len(steps)} steps; '
                  f'{len(regenerated)} files rewritten, {len(changed)} differ from committed; prepared.json reproduced: {[p["reproduced"] for p in prepared]}', flush=True)
    report['ok'] = ok
    if names == list(SUITES):
        REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        print('report ->', REPORT.relative_to(ROOT))
    print('OK' if ok else 'FAIL')
    return 0 if ok else 1


# ---------------------------------------------------------------- wire check (live code path, replayed responses)
WIRE = {'v13': {'run': [['unified.py', 'all']], 'analyze': [['unified.py', 'analyze']],
                'outputs': ['analysis_v13_unified.json', 'per_prompt_v13_unified.jsonl', 'per_prompt_v13_authoring.jsonl', 'authored_edges_form.json']}}


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _wait_port(port: int, proc) -> None:
    import socket
    import time
    for _ in range(100):
        if proc.poll() is not None:
            raise SystemExit(f'process on port {port} exited')
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                return
        time.sleep(0.1)
    raise SystemExit(f'nothing listening on {port}')


def wire(name: str) -> int:
    import socket
    s, w = SUITES[name], WIRE[name]
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', s['port'])) == 0:
            print(f'port {s["port"]} (registered for {name}) is in use')
            return 1
    procs = []
    try:
        with tempfile.TemporaryDirectory() as t:
            root = pathlib.Path(t) / 'tree'
            build_layout(root, [name])
            d = root / 'acceptance-artifacts' / s['dir']
            (d / 'work').mkdir(exist_ok=True)
            rport = _free_port()
            archives = [str(CALLS / f'{a}.tar.gz') for a in s['archives']]
            procs.append(subprocess.Popen([sys.executable, '-I', str(HERE / 'gateway' / 'router.py'), '--replay', *archives, '--port', str(rport)],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            _wait_port(rport, procs[-1])
            procs.append(subprocess.Popen([sys.executable, '-I', '../../p1-live-eval/longmemeval/proxy_hdr.py', str(s['port']),
                                           f'http://127.0.0.1:{rport}/v1', 'work/ledger.jsonl'], cwd=d,
                                          env={**os.environ, 'PLEDGEMEM_EVAL_PROVIDER_KEY': 'unused'},
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            _wait_port(s['port'], procs[-1])
            for argv in w['run'] + w['analyze']:
                print(f'[{name}] python3 {" ".join(argv)}', flush=True)
                r = subprocess.run([sys.executable, '-E', '-s', *argv], cwd=d, env=go_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if r.returncode != 0:
                    print(r.stdout[-4000:])
                    return 1
            ledger = [json.loads(x) for x in (d / 'work' / 'ledger.jsonl').read_text().splitlines() if x.strip()]
            not_found = sum(x['status'] == 404 for x in ledger)
            same = {f: (d / f).read_bytes() == (ART / s['dir'] / f).read_bytes() for f in w['outputs']}
    finally:
        for p in procs:
            p.terminate()
            p.wait()
    ok = not_found == 0 and all(same.values())
    print(f'[{name}] {len(ledger)} HTTP requests through the accounting proxy, {not_found} prompts missing from the archive')
    for f, v in same.items():
        print(f'[{name}] {f}: {"byte-identical" if v else "DIFFERS"}')
    print('OK' if ok else 'FAIL')
    return 0 if ok else 1


# ---------------------------------------------------------------- live setup
def setup(name: str, dest: pathlib.Path) -> int:
    s = SUITES[name]
    if dest.exists() and any(dest.iterdir()):
        print(f'{dest} is not empty')
        return 1
    build_layout(dest, [name])
    d = dest / 'acceptance-artifacts' / s['dir']
    work = 'work'
    print(f"""original-layout tree ready: {dest}

`python3 -I {ROOT}/reproduce/run.py live {name} DIR --config my-router.json` does all of the
following for you in a fresh DIR. To run the steps by hand, a fresh live run of {name}
({s['paper']}) is:

  # 1. the model router (reproduce/gateway/README.md): maps the registered model aliases to
  #    your providers; keys are read from the environment variables named in its config
  python3 {ROOT}/reproduce/gateway/router.py --config my-router.json --port 3510 &

  # 2. the archived accounting proxy on the suite's registered port, in front of the router
  cd {d}
  mkdir -p {work}
  PLEDGEMEM_EVAL_PROVIDER_KEY=unused python3 ../../p1-live-eval/longmemeval/proxy_hdr.py {s['port']} http://127.0.0.1:3510/v1 {work}/ledger.jsonl &

  # 3. the suite (see its README.md for the full protocol and the recorded spend)
""" + '\n'.join(f'  python3 {" ".join(argv)}' for _, argv in s['live']) + f"""

Outputs are written next to the scripts in {d}; compare them with the committed ones in
{ART / s['dir']}. Model versions behind the providers change over time, so
expect the direction of the results, not identical counts.""")
    return 0


# ---------------------------------------------------------------- live run
MARKER = '.pledge-mem-live.json'


def _usd(analysis: dict):
    u = analysis.get('diagnostics', {}).get('ledger', {}).get('usd')
    return u.get('total') if isinstance(u, dict) else u


def _step(name: str, d: pathlib.Path, argv: list[str]) -> int:
    print(f'\n[{name}] python3 {" ".join(argv)}', flush=True)
    return subprocess.run([sys.executable, '-E', '-s', *argv], cwd=d, env=go_env()).returncode


def live(name: str, dest: pathlib.Path, config: pathlib.Path, smoke_only: bool, yes: bool) -> int:
    """Run one suite against real models: build (or resume) the tree in dest, start the router with
    the caller's config and the archived accounting proxy, run the suite's live steps in order, and
    compare the fresh analysis with the committed one."""
    import socket
    s = SUITES[name]
    d = dest / 'acceptance-artifacts' / s['dir']
    if not config.is_file():
        print(f'{config}: no such router config (copy reproduce/gateway/router.example.json)')
        return 2
    if dest.exists() and any(dest.iterdir()):
        marker = dest / MARKER
        if not marker.is_file() or json.loads(marker.read_text()).get('suite') != name:
            print(f'{dest} is not empty and is not a live run of {name}')
            return 1
        print(f'[{name}] resuming in {dest}: calls already made are reused from {d / "work"}')
    else:
        print(f'[{name}] building the tree in {dest}', flush=True)
        build_layout(dest, [name])
        (dest / MARKER).write_text(json.dumps({'contract': 'pledge-mem-live/1', 'suite': name}) + '\n')
    committed = json.loads((ART / s['dir'] / s['analysis']).read_text())
    print(f"""[{name}] {s['paper']}
  The original run cost ${_usd(committed)} at the harness's registered prices; your provider bills its
  own prices. The harness stops itself at its registered spend guard. Calls are cached, so an
  interrupted run resumes where it stopped when you run the same command again.""")
    if not yes:
        if not sys.stdin.isatty():
            print('pass --yes to start model calls without a prompt')
            return 1
        if input('Start live model calls? [y/N] ').strip().lower() not in ('y', 'yes'):
            return 1
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', s['port'])) == 0:
            print(f'port {s["port"]} (registered for {name}) is in use')
            return 1
    logs = dest / 'logs'
    logs.mkdir(exist_ok=True)
    (d / 'work').mkdir(exist_ok=True)
    procs = []
    try:
        rport = _free_port()
        with open(logs / 'router.log', 'ab') as rlog:
            procs.append(subprocess.Popen([sys.executable, '-I', str(HERE / 'gateway' / 'router.py'), '--config', str(config), '--port', str(rport)],
                                          stdout=rlog, stderr=rlog))
        try:
            _wait_port(rport, procs[-1])
        except SystemExit:
            print('router did not start:\n' + (logs / 'router.log').read_text()[-2000:])
            return 1
        with open(logs / 'proxy.log', 'ab') as plog:
            procs.append(subprocess.Popen([sys.executable, '-I', '../../p1-live-eval/longmemeval/proxy_hdr.py', str(s['port']),
                                           f'http://127.0.0.1:{rport}/v1', 'work/ledger.jsonl'], cwd=d,
                                          env={**os.environ, 'PLEDGEMEM_EVAL_PROVIDER_KEY': 'unused'}, stdout=plog, stderr=plog))
        _wait_port(s['port'], procs[-1])
        steps = dict(s['live'])
        for role, argv in s['live']:
            if role == 'fill' or (smoke_only and role in ('all', 'analyze')):
                continue
            rc = _step(name, d, argv)
            if role == 'all' and rc != 0 and 'fill' in steps:
                # the suite's own rule (L3): record calls whose every attempt returned 502, then finish the rest
                if _step(name, d, steps['fill']) == 0:
                    rc = _step(name, d, argv)
            if rc != 0:
                print(f'\n[{name}] step `{" ".join(argv)}` exited {rc}. Its output above says why. Run the same command again '
                      f'to resume; logs are in {logs}.')
                return rc
    finally:
        for p in procs:
            p.terminate()
            p.wait()
    if smoke_only:
        print(f'\n[{name}] smoke run done. Check the outputs above, then run again without --smoke for the full suite.')
        return 0
    return compare(name, dest)


def _pair(t: dict):
    for a, b in (('a_count', 'b_count'), ('a_k', 'b_k'), ('a_rate', 'b_rate'), ('a_mean', 'b_mean')):
        if a in t:
            return t.get(a), t.get(b)
    if 'slope' in t:   # a trend test: its direction is the sign of the slope
        return t['slope'], 0
    return None, None


def _sign(a, b):
    return None if a is None or b is None else (a > b) - (a < b)


def compare(name: str, dest: pathlib.Path) -> int:
    """Compare a fresh analysis with the committed one: every registered test (counts, Holm-adjusted p,
    direction) and every reading-rule verdict. Model updates behind the providers mean counts are
    expected to move; the direction and the verdicts are what a re-run can confirm."""
    s = SUITES[name]
    fresh_p = dest / 'acceptance-artifacts' / s['dir'] / s['analysis']
    if not fresh_p.is_file():
        print(f'{fresh_p}: not written yet; finish the live run first')
        return 1
    fresh, comm = json.loads(fresh_p.read_text()), json.loads((ART / s['dir'] / s['analysis']).read_text())
    tests = []
    for k, tc in comm.get('tests', {}).items():
        tf = fresh.get('tests', {}).get(k) or {}
        (ca, cb), (fa, fb) = _pair(tc), _pair(tf)
        cp, fp = tc.get('p_holm'), tf.get('p_holm')
        tests.append({'test': k, 'what': tc.get('what') or f"{tc.get('a')} (a) vs {tc.get('b')} (b), {tc.get('quantity', '')}".rstrip(', '),
                      'committed': {'a': ca, 'b': cb, 'p_holm': cp, 'verdict': tc.get('verdict')},
                      'fresh': {'a': fa, 'b': fb, 'p_holm': fp, 'verdict': tf.get('verdict')},
                      'same_direction': None if _sign(ca, cb) is None else _sign(ca, cb) == _sign(fa, fb),
                      'slope': 'slope' in tc and 'a_count' not in tc,
                      'same_significance': None if cp is None or fp is None else (cp < 0.05) == (fp < 0.05)})
    rules = [{'rule': k, 'committed': v, 'fresh': fresh.get('reading_rule', {}).get(k), 'same': fresh.get('reading_rule', {}).get(k) == v}
             for k, v in comm.get('reading_rule', {}).items() if isinstance(v, str)]
    report = {'contract': 'pledge-mem-live-compare/1', 'suite': s['dir'], 'paper': s['paper'], 'analysis': s['analysis'],
              'byte_identical': fresh_p.read_bytes() == (ART / s['dir'] / s['analysis']).read_bytes(),
              'usd': {'committed': _usd(comm), 'fresh': _usd(fresh)},
              'upstream_models': fresh.get('diagnostics', {}).get('upstream_model'),
              'tests': tests, 'reading_rules': rules,
              'summary': {'tests': len(tests), 'same_direction': sum(t['same_direction'] is True for t in tests),
                          'same_significance': sum(t['same_significance'] is True for t in tests),
                          'reading_rules': len(rules), 'same_reading_rules': sum(r['same'] for r in rules)}}
    out = dest / f'compare_{name}.json'
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    fmt = lambda x: '-' if x is None else (f'{x:.3g}' if isinstance(x, float) else str(x))
    print(f'\n[{name}] fresh run vs committed ({s["analysis"]})')
    for t in tests:
        c, f = t['committed'], t['fresh']
        mark = {True: 'same direction', False: 'DIRECTION CHANGED', None: 'no a/b quantities to compare'}[t['same_direction']]
        q = f"slope {fmt(c['a'])} -> {fmt(f['a'])}" if t['slope'] else f"a/b {fmt(c['a'])}/{fmt(c['b'])} -> {fmt(f['a'])}/{fmt(f['b'])}"
        print(f"  {t['test']:4} {q}   p_holm {fmt(c['p_holm'])} -> {fmt(f['p_holm'])}   {mark}")
        print(f"       {t['what']}")
    for r in rules:
        print(f"  {r['rule']}: {r['committed']}" + ('' if r['same'] else f' -> {r["fresh"]}  CHANGED'))
    sm = report['summary']
    if report['byte_identical']:
        print('  the fresh analysis is byte-identical to the committed one')
    print(f"  {sm['same_direction']}/{sm['tests']} tests keep their direction, {sm['same_significance']}/{sm['tests']} their significance at 0.05, "
          f"{sm['same_reading_rules']}/{sm['reading_rules']} reading rules their verdict; spend ${fmt(report['usd']['fresh'])} "
          f"(original ${fmt(report['usd']['committed'])})\n  report -> {out}")
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == 'list':
        for k, s in SUITES.items():
            print(f"{k:4} {s['dir']:44} {s['paper']}")
        return 0
    if cmd == 'replay':
        names = rest or list(SUITES)
        bad = [n for n in names if n not in SUITES]
        if bad:
            print(f'unknown suite(s): {bad}; choose from {list(SUITES)}')
            return 2
        return replay(names)
    if cmd == 'wire':
        name = rest[0] if rest else 'v13'
        if name not in WIRE:
            print(f'wire supports {list(WIRE)}')
            return 2
        return wire(name)
    if cmd == 'setup' and len(rest) == 2 and rest[0] in SUITES:
        return setup(rest[0], pathlib.Path(rest[1]).resolve())
    if cmd == 'live':
        import argparse
        ap = argparse.ArgumentParser(prog='run.py live')
        ap.add_argument('suite', choices=list(SUITES))
        ap.add_argument('dir', type=pathlib.Path, help='run directory; created, or resumed if it holds a live run of the suite')
        ap.add_argument('--config', type=pathlib.Path, required=True, help='router config (see gateway/router.example.json)')
        ap.add_argument('--smoke', action='store_true', help='run only the preparation and smoke steps')
        ap.add_argument('--yes', action='store_true', help='start model calls without asking')
        a = ap.parse_args(rest)
        return live(a.suite, a.dir.resolve(), a.config.resolve(), a.smoke, a.yes)
    if cmd == 'compare' and len(rest) == 2 and rest[0] in SUITES:
        return compare(rest[0], pathlib.Path(rest[1]).resolve())
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
