"""AgentAction-Bench v9 controls shared library (FAILURE-MODES.md). No network here.

Imports the frozen action-bench bench.py and the v8 common.py READ-ONLY (bytecode disabled, their
module-level code performs no writes). Everything v9 writes resolves under this directory (G1).
The Go helper binary already built at v8/work/bin/graphhelper is executed read-only; if absent, the
frozen-time source tree (v8/work/gosrc, read-only) is copied into v9/work/gosrc and built there.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # G2: never create __pycache__ next to frozen/v8 files

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FROZEN = HERE.parent / 'action-bench'
V8 = HERE.parent / 'action-bench-v8'
WORK = HERE / 'work'


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V8C = _load(V8 / 'common.py', 'v8common')
FB = V8C.FB                              # frozen action-bench/bench.py
CONTEXT_BYTES = FB.CONTEXT_BYTES
MODELS = FB.MODELS                       # m1 deepseek/deepseek-flash, m2 zai/glm-5.3
MODEL_LABEL = FB.MODEL_LABEL
EMBED_MODEL = V8C.EMBED_MODEL
ALLOWED_MODELS = V8C.ALLOWED_MODELS
DENSE_K, RERANK_K = V8C.DENSE_K, V8C.RERANK_K
EMBED_INSTRUCT = V8C.EMBED_INSTRUCT
PRICES = V8C.PRICES
SPEND_CAP = 2.50
SPEND_GUARD = 2.30
EDGE_KINDS = ('requires', 'corrects', 'supplements')

ARM_WN = 'strong_raw_rag_withheld_notice'
ARM_IE = 'strong_raw_rag_inline_edges'
V9_ARMS = (ARM_WN, ARM_IE)
REF_ARMS_48 = ('flat_bm25', 'gated_raw', 'gated_branch', 'closure_app2', 'gated_dual', 'strong_raw_rag', 'closure_aware_dual')
REF_ARMS_U12 = V8C.UNSEEN_ARMS
UNSEEN = V8 / 'unseen_faults_12.json'
PER_PROMPT_V8 = V8 / 'per_prompt_v8.jsonl'

FROZEN_FILES = ['action-bench/scenarios_48.json', 'action-bench/analysis_action_bench.json', 'action-bench/per_prompt.jsonl',
                'action-bench/bench.py', 'action-bench/graphhelper/main.go',
                'action-bench-v8/unseen_faults_12.json', 'action-bench-v8/per_prompt_v8.jsonl',
                'action-bench-v8/common.py', 'action-bench-v8/prepare.py', 'action-bench-v8/run.py',
                'action-bench-v8/analyze.py', 'action-bench-v8/unseen.py', 'action-bench-v8/analysis_action_bench_v8.json']
FROZEN_DIRS = [FROZEN, V8]


def inside(p):
    p = Path(p).resolve()
    p.relative_to(HERE)   # G1
    return p


def atomic_write(path, text):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def msgs_sha(messages):
    return sha(json.dumps(messages, sort_keys=True).encode())


def frozen_hashes():
    out = {f: sha((HERE.parent / f).read_bytes()) for f in FROZEN_FILES}
    out['p1-live-eval/longmemeval/proxy.py'] = sha((REPO / 'acceptance-artifacts/p1-live-eval/longmemeval/proxy.py').read_bytes())
    for p in sorted((REPO / 'internal/knowledge').glob('*.go')):
        if not p.name.endswith('_test.go'):
            out[str(p.relative_to(REPO))] = sha(p.read_bytes())
    return out


def frozen_dir_listing():
    out = {}
    for root in FROZEN_DIRS:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                out[str(p.relative_to(root.parent))] = [p.stat().st_size, sha(p.read_bytes())]
    return out


def load_fixtures():
    fx = V8C.load_frozen_fixture()              # asserts frozen sha prefix
    ux = json.loads(UNSEEN.read_text())
    return fx, ux


def load_per_prompt_v8():
    rows = [json.loads(x) for x in PER_PROMPT_V8.read_text().splitlines() if x.strip()]
    return {(r['model'], r['arm'], r['fixture'], r['id']): r for r in rows}


def helper_binary():
    """Execute the already-built frozen-time helper read-only; else copy gosrc into v9/work and build."""
    exe = V8 / 'work' / 'bin' / 'graphhelper'
    if exe.exists():
        return exe
    exe = inside(WORK / 'bin' / 'graphhelper')
    src = V8 / 'work' / 'gosrc'
    dst = inside(WORK / 'gosrc')
    if not dst.exists():
        shutil.copytree(src, dst)   # reads v8, writes only v9
    exe.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'GOFLAGS': '-mod=readonly', 'CGO_ENABLED': '0'}
    subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/icml-abc/action-bench/graphhelper'],
                   cwd=dst, env=env, check=True)
    return exe


def run_helper(payload, exe):
    return FB.run_helper(payload, exe)


# ---------------------------------------------------------------- embeddings (v8 cache read-only, v9 cache for misses)
def emb_path_v8(fixture, sid):
    return V8 / 'work' / 'emb' / fixture / f'{sid}.json'


def emb_path(fixture, sid):
    return WORK / 'emb' / fixture / f'{sid}.json'


def load_emb(fixture, sc):
    """Read v8 cached vectors when present (verifying text sha); else v9 cache."""
    import array
    import base64
    p8, p9 = emb_path_v8(fixture, sc['id']), emb_path(fixture, sc['id'])
    rec = None
    for p in (p8, p9):
        if p.exists():
            rec = json.loads(p.read_text())
            break
    assert rec, f'no cached embeddings for {fixture}/{sc["id"]} (run `python3 run.py embed`)'
    assert rec['query_sha256'] == sha(EMBED_INSTRUCT + sc['request'])
    assert all(rec['text_sha256'][n['nid']] == sha(n['text']) for n in sc['nodes'])
    dec = lambda s: array.array('d', base64.b64decode(s)).tolist()
    return {k: dec(v) for k, v in rec['vectors'].items()}


# ---------------------------------------------------------------- v8 Strong Raw-RAG (read-only reuse)
def srr_notice_map(fixture, scs, exe):
    """v8 semantics: Go withheld-reasons/1 notice for non-readable rows inside the all-rows dense top-24."""
    payload, meta = {'scenarios': []}, {}
    for sc in scs:
        ranked = V8C.dense_rank(sc, load_emb(fixture, sc))
        cands, ww = V8C.srr_candidates(sc, ranked)
        meta[sc['id']] = (ranked, cands, ww)
        payload['scenarios'].append(FB.helper_scenario(sc, [], [{'name': 'srr', 'nids': ww}]))
    out, _ = run_helper(payload, exe)
    return {sid: (*meta[sid], out[sid]['notices'].get('srr', '')) for sid in meta}


def srr_context(sc, nm_entry, reranked):
    ranked, cands, ww, notice = nm_entry
    ctx, meta = V8C.ctx_strong_raw_rag(sc, ranked, reranked, notice)
    return ctx, {**meta, 'candidates': cands, 'withheld_window': ww}


# ---------------------------------------------------------------- arm 2: inline edge annotations (R1/A2/A3)
def typed_links(sc):
    by = {n['nid']: n for n in sc['nodes']}
    return by, [l for l in sc['links'] if l['kind'] in EDGE_KINDS]


def edges_map(sc, delivered):
    """nid -> sorted [(kind, other)] for typed links whose BOTH endpoints are delivered."""
    _, links = typed_links(sc)
    em = {nid: [] for nid in delivered}
    for l in links:
        s, t, k = l['source'], l['target'], l['kind']
        if s in delivered and t in delivered:
            em[s].append((k, t))
            em[t].append((k, s))
    for v in em.values():
        v.sort()
    return em


def annotated_row(n, edges):
    r = FB.row(n).rstrip('\n')
    if edges:
        r += '  {edges: ' + ', '.join(f'{k}>{t}' for k, t in edges) + '}'
    return r + '\n'


def ctx_srr_inline_edges(sc, ranked_all, reranked, notice):
    """Arm 2 (FAILURE-MODES.md §2): SRR packing + inline typed-edge annotations on delivered rows.
    Edge set computed against the delivered set; packed to a monotone fixpoint (A3/A4)."""
    by = {n['nid']: n for n in sc['nodes']}
    visible_dense = [nid for nid in ranked_all if by[nid]['status'] == 'read']
    order = list(reranked) + [n for n in visible_dense if n not in reranked]
    assert all(by[n]['status'] == 'read' for n in order)
    tail = (FB.H_NOTICE + notice + '\n') if notice else ''
    budget = CONTEXT_BYTES - len(FB.H_GATED) - len(tail)
    srr_set = FB.pack_rows(order, by, budget)           # arm-1 delivered set (unannotated lengths)
    prev, cur = None, list(srr_set)
    while prev != cur:
        prev = cur
        em = edges_map(sc, set(cur))
        used, cur = 0, []
        for nid in order:
            rb = len(annotated_row(by[nid], em.get(nid, [])).encode())
            if used + rb <= budget:
                cur.append(nid)
                used += rb
    em = edges_map(sc, set(cur))
    ctx = FB.H_GATED + ''.join(annotated_row(by[n], em.get(n, [])) for n in cur) + tail
    assert len(ctx.encode()) <= CONTEXT_BYTES
    # diagnostics (A3)
    _, links = typed_links(sc)
    cset = set(cur)
    d_wh = sum(1 for l in links if (l['source'] in cset) != (l['target'] in cset) and
               by[l['source'] if l['source'] not in cset else l['target']]['status'] != 'read')
    d_wh += sum(1 for l in links if l['source'] not in cset and l['target'] not in cset and
                (by[l['source']]['status'] != 'read' or by[l['target']]['status'] != 'read'))
    d_bg = sum(1 for l in links if (l['source'] in cset) != (l['target'] in cset) and
               by[l['source'] if l['source'] not in cset else l['target']]['status'] == 'read')
    meta = {'rows': cur, 'reranked': list(reranked), 'srr_rows': srr_set,
            'rows_dropped_vs_srr': [n for n in srr_set if n not in cset],
            'n_edges_annotated': sum(len(v) for v in em.values()) // 2,
            'n_edges_dropped_withheld': d_wh, 'n_edges_dropped_budget': d_bg}
    return ctx, meta


# ---------------------------------------------------------------- accounting
usd = V8C.usd


def ledger_rows():
    p = WORK / 'ledger.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def ledger_usd(rows=None):
    return sum(usd(r['model'], r.get('usage')) for r in (rows if rows is not None else ledger_rows()) if r.get('model') in PRICES)
