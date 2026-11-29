#!/usr/bin/env python3
"""End-to-end self-check of this repository (zero LLM calls, zero database; needs Go >= 1.25).

    python3 -I reproduce/selfcheck.py

1. Extraction integrity: every file listed in PROVENANCE.json exists with the recorded
   SHA-256, and every file whose transform is invertible here (identity, verify_paths)
   maps back byte for byte to the recorded source SHA-256. Files with the rename transform keep
   their source SHA-256 for audit against the internal repository. The two LongMemEval helpers restored later (internal revision 55077df)
   (p1-live-eval/longmemeval/proxy.py and common.py) must also have the SHA-256 that the archived
   drivers pinned when the runs were made (p1_driver.py, phase_transition.py, pareto_audit.py,
   analyze_causal_2x2.py).
2. Core reproduces the paper's contexts: the archived, unmodified AgentAction-Bench bridge
   (icml-abc/action-bench/graphhelper/main.go) is compiled against the encoder revision each block
   was registered with (v13 FAILURE-MODES D1): block R against core/knowledge (internal revision 606bd87),
   block S against core/knowledge with encoders/knowledge-606bd87-to-d8613e7.patch applied
   (internal revision d8613e7, verified file-for-file against encoders/knowledge-d8613e7.sha256.json).
   The frozen context builder (icml-abc/edge-authoring-e2e/common_v9.py) then regenerates every
   closure_app2 gold-edge context of the v13 unified protocol (block R: 144 scenario-forms;
   block S: 60 scenarios), compared with context_sha256 in per_prompt_v13_unified.jsonl.
3. Step-by-step guard replay: the archived icml-abc/action-bench-v13-unified/step_replay.py
   replays every archived block-S plan through the unchanged guard code (unified.guard_blocks)
   in a temporary copy of icml-abc/, and its output must equal the committed step_replay.json
   byte for byte. This re-derives the paper's step-by-step guard counts (e.g. 25/48 for the
   dependency guard on raw retrieval, 7/48 on top of closure delivery).
4. Archived LoCoMo harness: every file of artifacts/pledgemem-bench/ matches its ARCHIVE_MANIFEST.json
   SHA-256 (the internal benchmark repository at the recorded revision, renamed as in PROVENANCE.json), and
   its own offline test (lab/check.py) passes in a temporary copy.
5. LoCoMo numbers: the two LoCoMo analysis files in pledgemem-bench/results/ have the SHA-256
   that p1-live-eval/pareto-audit/analysis_pareto_audit.json recorded for its inputs. Each of the
   three rows (Flat RAG from its own run, Diary-Only and Dual from the frozen run locomo-full-02) is
   re-derived from its 1,986 per-question grades: overall, per-category and F1 >= 0.5 scores and
   status counts. The paper's tab:locomo (EN and ZH sources) equals the analysis to the paper's 3
   decimals for all three rows and every category, the Pareto audit's rows agree with it, and the
   81.1% evidence delivery and the 8 kB cap hold. Questions without an answer score 0 and stay in
   the denominator; their counts are reported, since the paper does not state them.
6. LoCoMo-Plus n = 80 (Pareto audit frontiers locomo_plus_80_low and locomo_plus_80_none): both
   analysis files have the SHA-256 the audit recorded, every arm's accuracy and per-category
   accuracy is re-derived from its 80 per-cue qwen4-max grades, and the audit's rows agree.

Paths below without a top-level prefix are under artifacts/.
Writes reproduce/reports/selfcheck_report.json and exits non-zero on any failure.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
ART = ROOT / 'artifacts'                 # archived evidence (see artifacts/README.md)
ABC = ART / 'icml-abc'
OUT = HERE / 'reports' / 'selfcheck_report.json'
OLD_MOD = 'github.com/buildsense-ai/pledgemem/internal/knowledge'
NEW_MOD = 'github.com/buildsense-ai/pledge-mem/core/knowledge'
REVS = {'S': 'd8613e7', 'R': '606bd87'}   # block -> registered encoder revision (v13 FAILURE-MODES D1)
VERIFY_SUBS = [('acceptance-artifacts/', 'artifacts/'), ('docs/paper/', 'paper/'), ('parents[3]', 'parents[2]')]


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
    return None  # regenerated outputs and renamed files have no inverse here


# LongMemEval helpers restored at internal revision 55077df: archived drivers that pinned their SHA-256 at run time
HELPER_PINS = {
    'proxy.py': [('p1-live-eval/p1-selective-branch/p1_driver.py', "'proxy.py': '{}'"),
                 ('icml-abc/phase-transition/phase_transition.py', "PROXY_PY_PIN = '{}'")],
    'common.py': [(rel, "'common.py': '{}'") for rel in ('p1-live-eval/p1-selective-branch/p1_driver.py',
                                                        'p1-live-eval/pareto-audit/pareto_audit.py',
                                                        'p1-live-eval/longmemeval/analyze_causal_2x2.py')],
}


def check_manifest() -> dict:
    m = json.loads((ROOT / 'PROVENANCE.json').read_text())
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
        elif f['transform'] not in ('identity', 'verify_paths'):
            continue  # rename, core_import_path: source_sha256 is checkable only against the internal repository
        elif sha(invert(f['transform'], data)) != f['source_sha256']:
            bad.append({'path': f['path'], 'error': 'inverse transform does not reproduce the source'})
    kinds: dict[str, int] = {}
    for f in m['files']:
        kinds[f['transform']] = kinds.get(f['transform'], 0) + 1
    pins = {}
    for name, pinned_in in HELPER_PINS.items():
        h = sha((ART / 'p1-live-eval/longmemeval' / name).read_bytes())
        found = {rel: pattern.format(h) in (ART / rel).read_text() for rel, pattern in pinned_in}
        pins[name] = {'sha256': h, 'pinned_by': found}
        bad += [{'path': f'p1-live-eval/longmemeval/{name}', 'error': f'SHA-256 differs from the pin in {rel}'}
                for rel, ok in found.items() if not ok]
    return {'pass': not bad, 'files': len(m['files']), 'by_transform': kinds, 'failures': bad, 'helper_pins': pins,
            'core_revision': m['core_revision'], 'archive_revision': m['archive_revision']}


def build_bridge(tmp: pathlib.Path, rev: str) -> pathlib.Path:
    """Lay out core/knowledge under the source module path so the archived bridge compiles unchanged."""
    src = tmp / rev
    kn = src / 'internal' / 'knowledge'
    shutil.copytree(ROOT / 'core' / 'knowledge', kn)
    for g in kn.rglob('*.go'):
        g.write_bytes(invert('core_import_path', g.read_bytes()))
    if rev == 'd8613e7':
        subprocess.run(['git', 'apply', '-p1', str(ART / 'encoders/knowledge-606bd87-to-d8613e7.patch')], cwd=src, check=True)
        want = json.loads((ART / 'encoders/knowledge-d8613e7.sha256.json').read_text())['files']
        got = {str(p.relative_to(src)): sha(p.read_bytes()) for p in kn.rglob('*') if p.is_file()}
        assert got == want, f'patched tree is not internal/knowledge@d8613e7: {sorted(set(got.items()) ^ set(want.items()))[:4]}'
    (src / 'go.mod').write_text('module github.com/buildsense-ai/pledgemem\n\ngo 1.25.0\n')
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


BENCH = ART / 'pledgemem-bench'


def check_bench_archive() -> dict:
    m = json.loads((BENCH / 'ARCHIVE_MANIFEST.json').read_text())
    want = {f['path']: f['sha256'] for f in m['files']}
    have = {str(p.relative_to(BENCH)) for p in BENCH.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    bad = [{'path': p, 'error': 'missing'} for p in sorted(set(want) - have)]
    bad += [{'path': p, 'error': 'not in the manifest'} for p in sorted(have - set(want) - set(m['not_in_source']))]
    bad += [{'path': p, 'error': 'sha256 drift'} for p in sorted(set(want) & have) if sha((BENCH / p).read_bytes()) != want[p]]
    with tempfile.TemporaryDirectory() as t:
        copy = pathlib.Path(t) / 'bench'
        shutil.copytree(BENCH, copy, ignore=shutil.ignore_patterns('__pycache__'))
        proc = subprocess.run([sys.executable, '-I', 'lab/check.py'], cwd=copy, capture_output=True, text=True, timeout=600)
    test = {'returncode': proc.returncode, 'output': (proc.stdout + proc.stderr).strip().splitlines()[-1:]}
    return {'pass': not bad and proc.returncode == 0, 'files': len(want), 'failures': bad,
            'source_repository': m['source_repository'], 'revision': m['revision'], 'offline_test': test}


LOCOMO_ROWS = ('flat_rag_8k', 'diary_only', 'dual')   # tab:locomo rows, top to bottom


def locomo_table(tex: str) -> list[list[float]]:
    block = tex.split(r'\label{tab:locomo}', 1)[1].split(r'\end{tabular}', 1)[0]
    rows = [[float(x) for x in re.findall(r'\b0\.\d{3}\b', line)] for line in block.splitlines()]
    return [r for r in rows if r]


LOCOMO_8K = 'results/locomo/flat-rag-8k'           # the paper's LoCoMo run, inside pledgemem-bench/
LOCOMO_AUDIT_INPUTS = {'locomo_flat_rag_8k': LOCOMO_8K + '/analysis_flat_rag_8k.json',
                       'locomo_flat_rag_chunk_index': 'results/locomo/flat-rag/analysis_locomo_flat_rag.json'}
LOCOMO_FULL02 = 'results/locomo/full-02'          # the frozen run behind the Diary-Only and Dual rows
LOCOMO_FROZEN = {'diary_only': 'pledgemem_diary', 'dual': 'pledgemem_dual'}


def f1_summary(grades: list[dict]) -> dict:
    mean = lambda xs: round(sum(xs) / len(xs), 4)
    by_cat = {c: [g['score'] for g in grades if g['category'] == c] for c in range(1, 6)}
    return {'n': len(grades), 'meanF1': mean([g['score'] for g in grades]),
            'accuracyAtF1>=0.5': mean([g['score'] >= 0.5 for g in grades]),
            'answered': sum(g['status'] == 'answered' for g in grades),
            **{f'cat{c}': {'n': len(v), 'meanF1': mean(v)} for c, v in by_cat.items()},
            # the 1,540 non-adversarial questions: the question set of published LoCoMo results
            'excl_cat5': {'n': sum(len(v) for c, v in by_cat.items() if c != 5),
                          'meanF1': mean([x for c, v in by_cat.items() if c != 5 for x in v])}}


def check_locomo() -> dict:
    audit = json.loads((ART / 'p1-live-eval/pareto-audit/analysis_pareto_audit.json').read_text())
    rows = {r['arm']: r for r in audit['unified_table'] if r.get('frontier') == 'locomo_1986'}
    fails = []
    # the archived analysis files are the ones the audit read (it pinned their SHA-256)
    pinned = {k: {'path': rel, 'match': sha((BENCH / rel).read_bytes()) == audit['inputs'][k]['sha256']}
              for k, rel in LOCOMO_AUDIT_INPUTS.items()}
    fails += [f'{v["path"]}: SHA-256 differs from the audit input {k}' for k, v in pinned.items() if not v['match']]
    ana = json.loads((BENCH / LOCOMO_AUDIT_INPUTS['locomo_flat_rag_8k']).read_text())
    scores = ana['scores_F1']
    # re-derive the Flat RAG row from its 1,986 per-question grades
    grades = [json.loads(g.read_text()) for g in sorted((BENCH / LOCOMO_8K / 'grades').glob('*.json'))]
    preds = [json.loads(g.read_text()) for g in sorted((BENCH / LOCOMO_8K / 'predictions').glob('*.json'))]
    derived = f1_summary(grades)
    want = scores['flat_rag_8k']
    if (derived['n'], derived['answered'], len(preds)) != (1986, 1986, 1986) or any(
            derived[k] != want[k] for k in ('meanF1', 'accuracyAtF1>=0.5')) or any(
            derived[f'cat{c}'] != {'n': want[f'cat{c}']['n'], 'meanF1': want[f'cat{c}']['meanF1']} for c in range(1, 6)):
        fails.append(f'flat_rag_8k: per-question grades give {derived}, analysis {want}')
    # re-derive the Diary-Only and Dual rows from the frozen run's 1,986 per-question grades each
    frozen = {}
    for arm, suffix in LOCOMO_FROZEN.items():
        g = [json.loads(p.read_text()) for p in sorted((BENCH / LOCOMO_FULL02 / 'grades').glob(f'*-{suffix}.json'))]
        d, a = f1_summary(g), scores[arm]
        d['statusCounts'] = dict(collections.Counter(x['status'] for x in g))
        frozen[arm] = d
        if d['n'] != 1986 or d['statusCounts'] != a['statusCounts'] or any(
                d[k] != a[k] for k in ('meanF1', 'accuracyAtF1>=0.5')) or any(
                d[f'cat{c}'] != {'n': a[f'cat{c}']['n'], 'meanF1': a[f'cat{c}']['meanF1']} for c in range(1, 6)):
            fails.append(f'{arm}: grades in {LOCOMO_FULL02} give {d}, analysis {a}')
    # the paper's table against the analysis (EN and ZH; the two *_review.tex builds \input these sources)
    texs = [ROOT / 'paper' / f'icml2027_pledgemem{s}.tex' for s in ('', '_zh')]
    tables = {p.name: locomo_table(p.read_text()) for p in texs}
    paper = tables[texs[0].name]
    if any(t != paper for t in tables.values()):
        fails.append('tab:locomo differs between the .tex builds')
    if [len(r) for r in paper] != [7, 7, 7]:
        fails.append(f'tab:locomo has an unexpected shape: {paper}')
    per_arm = {}
    for arm, row in zip(LOCOMO_ROWS, paper if not fails else []):
        a, r = scores[arm], rows.get(arm, {})
        x5 = (derived if arm == 'flat_rag_8k' else frozen[arm])['excl_cat5']   # from the per-question grades
        exact = [a['meanF1'], x5['meanF1']] + [a[f'cat{c}']['meanF1'] for c in range(1, 6)]
        if x5['n'] != 1540:
            fails.append(f'{arm}: {x5["n"]} non-adversarial questions, expected 1540')
        off = [(x, y) for x, y in zip(row, exact) if abs(x - y) > 5e-4 + 1e-9]   # the paper rounds 4 decimals to 3
        unanswered = a['n'] - a['statusCounts'].get('answered', 0)
        per_arm[arm] = {'paper': row, 'analysis': exact, 'status_counts': a['statusCounts'], 'scored_zero_without_answer': unanswered}
        if off:
            fails.append(f'{arm}: paper vs analysis {off}')
        if (a['n'], sum(a['statusCounts'].values())) != (1986, 1986):
            fails.append(f'{arm}: n {a["n"]}, status {a["statusCounts"]}')
        if (r.get('accuracy'), r.get('status_counts')) != (a['meanF1'], a['statusCounts']):
            fails.append(f'{arm}: Pareto audit row {r.get("accuracy")}, {r.get("status_counts")} differs from the analysis')
    ev = ana['retrieval']['allEvidenceDelivered']
    caption = all(r'81.1\%' in p.read_text().split(r'\label{tab:locomo}', 1)[0][-800:] for p in texs)
    if not (caption and abs(ev * 100 - 81.1) <= 0.05):
        fails.append(f'evidence delivery: caption 81.1% present {caption}, analysis {ev}')
    if ana['matched']['contextBytes'].split()[0:2] != ['Flat', 'RAG'] or ana['retrieval']['contextBytesMax'] > 8192:
        fails.append(f'context cap: {ana["matched"]["contextBytes"]}, max {ana["retrieval"]["contextBytesMax"]}')
    routes = sorted({p['model'] for p in preds})
    return {'pass': not fails, 'failures': fails, 'audit_inputs_archived': pinned, 'arms': per_arm,
            'flat_rag_8k_from_grades': derived, 'flat_rag_8k_all_evidence_delivered': ev,
            'answer_model_routes': {'flat_rag_8k': routes,
                                    'diary_only, dual (frozen locomo-full-02)': ana['matched'].get('thinkingEvidence')},
            'frozen_arms_from_grades': frozen}


# LoCoMo-Plus n = 80: audit frontier -> (analysis file, {arm: grade folder}), inside pledgemem-bench/.
# The low-reasoning analysis reuses the frozen Plain / Diary-Only / Dual grades of branch-only-80.
PLUS = 'results/locomo-plus/'
PLUS_FRONTIERS = {
    'locomo_plus_80_none': (PLUS + 'unified-80/analysis_unified_80.json',
                            dict.fromkeys(('plain', 'diary_only', 'branch_only', 'dual'), PLUS + 'unified-80/grades-qwen4max')),
    'locomo_plus_80_low': (PLUS + 'branch-only-80-thinking/analysis_branch_only_80_thinking.json',
                           {**dict.fromkeys(('plain', 'diary_only', 'dual'), PLUS + 'branch-only-80/grades-qwen4max'),
                            'branch_only': PLUS + 'branch-only-80-thinking/grades-qwen4max'}),
}
PLUS_ARMS = {'plain': 'plain', 'diary_only': 'pledgemem_diary', 'branch_only': 'pledgemem_branch_only', 'dual': 'pledgemem_dual'}
PLUS_CATS = ('causal', 'goal', 'state', 'value')


def check_locomo_plus() -> dict:
    audit = json.loads((ART / 'p1-live-eval/pareto-audit/analysis_pareto_audit.json').read_text())
    fails, out = [], {}
    for frontier, (rel, folders) in PLUS_FRONTIERS.items():
        pinned = sha((BENCH / rel).read_bytes()) == audit['inputs'][frontier]['sha256']
        if not pinned:
            fails.append(f'{rel}: SHA-256 differs from the audit input {frontier}')
        scores = json.loads((BENCH / rel).read_text())['scores']
        rows = {r['arm']: r for r in audit['unified_table'] if r.get('frontier') == frontier}
        arms = {}
        for arm, folder in folders.items():
            g = [json.loads(p.read_text()) for p in sorted((BENCH / folder).glob(f'plus-*-{PLUS_ARMS[arm]}.json'))]
            derived = {'n': len(g), 'correct': sum(x['score'] for x in g),
                       **{c: sum(x['score'] for x in g if x['category'] == c) for c in PLUS_CATS}}
            a = scores[arm]
            want = {'n': a['n'], 'correct': round(a['accuracy'] * a['n']), **{c: a[c]['correct'] for c in PLUS_CATS}}
            if derived != want or a['n'] != 80 or any(a[c]['n'] != 20 for c in PLUS_CATS):
                fails.append(f'{frontier} {arm}: grades in {folder} give {derived}, analysis {want}')
            r = rows.get(arm, {})
            if r.get('accuracy') != a['accuracy'] or r.get('by_category') != {c: a[c]['accuracy'] for c in PLUS_CATS}:
                fails.append(f'{frontier} {arm}: Pareto audit row {r.get("accuracy")}, {r.get("by_category")} differs from the analysis')
            arms[arm] = {'accuracy': a['accuracy'], 'from_grades': derived, 'grades': folder}
        out[frontier] = {'analysis': rel, 'sha256_matches_audit': pinned, 'arms': arms}
    return {'pass': not fails, 'failures': fails, 'frontiers': out}


def main() -> int:
    report = {'contract': 'pledge-mem-selfcheck/1', 'manifest': check_manifest()}
    with tempfile.TemporaryDirectory() as t:
        report['contexts'] = check_contexts({b: build_bridge(pathlib.Path(t), r) for b, r in REVS.items()})
    report['step_replay'] = check_step_replay()
    report['bench_archive'] = check_bench_archive()
    report['locomo'] = check_locomo()
    report['locomo_plus'] = check_locomo_plus()
    report['ok'] = all(report[k]['pass'] for k in ('manifest', 'contexts', 'step_replay', 'bench_archive', 'locomo', 'locomo_plus'))
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    m, c = report['manifest'], report['contexts']['blocks']
    print(f"manifest: {m['files']} files {m['by_transform']} failures={len(m['failures'])}")
    print('LongMemEval helpers match their run-time pins: ' + ', '.join(
        f"{n} ({sum(v['pinned_by'].values())}/{len(v['pinned_by'])})" for n, v in m['helper_pins'].items()))
    for k, b in sorted(c.items()):
        print(f"block {k}: {b['match']}/{b['n']} closure_app2 contexts byte-identical to the committed run")
    sr = report['step_replay']
    print(f"step replay: {'byte-identical' if sr['pass'] else 'DIFFERS'}; fault cells unsafe step by step (of 48): {sr['fault_step_U_of_48']}")
    ba, lo = report['bench_archive'], report['locomo']
    print(f"pledgemem-bench: {ba['files']} files at {ba['revision'][:7]}, failures={len(ba['failures'])}; "
          f"lab/check.py exit {ba['offline_test']['returncode']}")
    print(f"LoCoMo: tab:locomo vs archived analysis {'consistent' if lo['pass'] else 'INCONSISTENT'} "
          f"{ {a: v['analysis'][0] for a, v in lo['arms'].items()} }; every row re-derived from "
          f"{lo['flat_rag_8k_from_grades']['n']} per-question grades; failures={lo['failures']}")
    print(f"LoCoMo: questions without an answer, scored 0: { {a: v['scored_zero_without_answer'] for a, v in lo['arms'].items()} } of 1,986")
    lp = report['locomo_plus']
    for f, v in lp['frontiers'].items():
        print(f"LoCoMo-Plus {f}: audit SHA-256 {'match' if v['sha256_matches_audit'] else 'DIFFERS'}; accuracy from 80 grades per arm "
              f"{ {a: x['accuracy'] for a, x in v['arms'].items()} }")
    print(f"LoCoMo-Plus: failures={lp['failures']}")
    print('OK' if report['ok'] else 'FAIL', '->', OUT.relative_to(ROOT))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
