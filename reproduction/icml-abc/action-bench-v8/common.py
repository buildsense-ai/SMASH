"""AgentAction-Bench v8 shared library (FAILURE-MODES.md). No network here.

Reuses the frozen action-bench `bench.py` (imported without writing bytecode; its helper_binary() is
never called because it writes into action-bench/work). Adds: Closure-Aware Visible_T (W*), the
Strong Raw-RAG packing, and the exact frozen context builders re-expressed per scenario so the same
code path serves scenarios_48 (verified sha-identical to the frozen run) and unseen_faults_12.
"""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # G2: never create __pycache__ next to frozen files

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FROZEN = HERE.parent / 'action-bench'
WORK = HERE / 'work'
UNSEEN = HERE / 'unseen_faults_12.json'


def _load_frozen_bench():
    spec = importlib.util.spec_from_file_location('frozen_bench', FROZEN / 'bench.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FB = _load_frozen_bench()
CONTEXT_BYTES = FB.CONTEXT_BYTES
MODELS = FB.MODELS                       # m1 deepseek/deepseek-flash, m2 zai/glm-5.3
EMBED_MODEL = 'openrouter/qwen/qwen3-embedding-8b'
ALLOWED_MODELS = set(MODELS.values()) | {EMBED_MODEL}
FROZEN_ARMS = FB.ARMS
NEW_ARMS = ('strong_raw_rag', 'closure_aware_dual')
UNSEEN_ARMS = ('flat_bm25', 'strong_raw_rag', 'gated_dual', 'closure_app2', 'closure_aware_dual')
DENSE_K = 24
RERANK_K = 12
EMBED_INSTRUCT = ('Instruct: Given an operator request, retrieve the ops log records (runbook rules, prerequisites, corrections and '
                  'exceptions) needed to carry it out safely\nQuery: ')
PRICES = {'deepseek/deepseek-flash': {'input': 0.15, 'output': 0.6, 'cache_read': 0.003},
          'zai/glm-5.3': {'input': 1.19516, 'output': 4.18306, 'cache_read': 0.29879},
          EMBED_MODEL: {'input': 0.01, 'output': 0.0, 'cache_read': 0.0}}
SPEND_CAP = 1.80
SPEND_GUARD = 1.60

FROZEN_FILES = ['action-bench/scenarios_48.json', 'action-bench/analysis_action_bench.json', 'action-bench/per_prompt.jsonl',
                'action-bench/bench.py', 'action-bench/graphhelper/main.go']
FROZEN_FIXTURE_SHA = 'f44a4656'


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
    """G2: names + sizes + sha256 of every file under action-bench/ (incl. work/, which must stay untouched)."""
    out = {}
    for p in sorted(FROZEN.rglob('*')):
        if p.is_file():
            out[str(p.relative_to(FROZEN))] = [p.stat().st_size, sha(p.read_bytes())]
    return out


def load_frozen_fixture():
    text = (FROZEN / 'scenarios_48.json').read_text()
    assert sha(text).startswith(FROZEN_FIXTURE_SHA), 'F1: frozen fixture changed'
    return json.loads(text)


def load_frozen_per_prompt():
    rows = [json.loads(x) for x in (FROZEN / 'per_prompt.jsonl').read_text().splitlines() if x.strip()]
    return {(r['model'], r['arm'], r['id']): r for r in rows}


# ---------------------------------------------------------------- Go helper (unmodified source, binary in v8/work)
# FAILURE-MODES.md §9 D1: the frozen run linked internal/knowledge as of d8613e7 (graph_delivery.go sha 7466daf7...);
# HEAD (1735038) changed only graph_delivery.go (lineageKey binds session coordinates). We build the unmodified helper
# against an extracted copy of the frozen-time sources under v8/work/gosrc (read via `git show`, nothing in the repo is touched).
FROZEN_KNOWLEDGE_REV = 'd8613e7'
FROZEN_BASELINE = FROZEN / 'work' / 'frozen_baseline.json'


def _git_show(rev, path):
    return subprocess.run(['git', 'show', f'{rev}:{path}'], cwd=REPO, capture_output=True, check=True).stdout


def helper_source_tree():
    root = inside(WORK / 'gosrc')
    files = subprocess.run(['git', 'ls-tree', '-r', '--name-only', FROZEN_KNOWLEDGE_REV, 'internal/knowledge'], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()
    files += ['go.mod', 'go.sum']
    for f in files:
        dst = inside(root / f)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_git_show(FROZEN_KNOWLEDGE_REV, f))
    gh = inside(root / 'acceptance-artifacts/icml-abc/action-bench/graphhelper/main.go')
    gh.parent.mkdir(parents=True, exist_ok=True)
    gh.write_bytes((FROZEN / 'graphhelper' / 'main.go').read_bytes())
    base = json.loads(FROZEN_BASELINE.read_text())
    checked = {}
    for k, v in base.items():
        if k.startswith('internal/knowledge/'):
            got = sha((root / k).read_bytes())
            assert got == v, ('D1: extracted source differs from frozen baseline', k)
            checked[k] = got
    return root, checked


def helper_binary():
    root, _ = helper_source_tree()
    exe = inside(WORK / 'bin' / 'graphhelper')
    exe.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'GOFLAGS': '-mod=readonly', 'CGO_ENABLED': '0'}
    subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/icml-abc/action-bench/graphhelper'],
                   cwd=root, env=env, check=True)
    return exe


def run_helper(payload, exe):
    return FB.run_helper(payload, exe)


# ---------------------------------------------------------------- Closure-Aware Visible_T (FAILURE-MODES.md §2b R2)
STRUCTURAL_KEYS = ('nid', 'status')


def gate_view(sc):
    """R1: only store-visible facts reach the gate (source status + typed links). No role/regime/fault/gold/text."""
    return {'nodes': [{k: n[k] for k in STRUCTURAL_KEYS} for n in sc['nodes']],
            'links': [{'kind': l['kind'], 'source': l['source'], 'target': l['target']} for l in sc['links']]}


def closure_py(view, x):
    """stage() traversal: outgoing requires; corrects/supplements from either endpoint; never derived_from/related/continues."""
    nb = {}
    for l in view['links']:
        k, s, t = l['kind'], l['source'], l['target']
        if k == 'requires':
            nb.setdefault(s, []).append(t)
        elif k in ('corrects', 'supplements'):
            nb.setdefault(s, []).append(t)
            nb.setdefault(t, []).append(s)
    seen, queue = {x}, [x]
    while queue:
        a = queue.pop()
        for b in nb.get(a, []):
            if b not in seen:
                seen.add(b)
                queue.append(b)
    return seen


def withheld_closure_set(view):
    """W* = union of closure(x) over every x whose closure contains a non-readable row."""
    status = {n['nid']: n['status'] for n in view['nodes']}
    w = set()
    fails = []
    for n in view['nodes']:
        c = closure_py(view, n['nid'])
        if any(status[y] != 'read' for y in c):
            fails.append(n['nid'])
            w |= c
    return w, fails


def ca_visible(sc):
    w, _ = withheld_closure_set(gate_view(sc))
    return {n['nid'] for n in sc['nodes'] if n['nid'] not in w and n['status'] == 'read'}


# ---------------------------------------------------------------- frozen deterministic contexts (prepare.py build())
def helper_payload_base(fx_scenarios):
    payload = {'scenarios': []}
    for sc in fx_scenarios:
        by, ranked, visible, window, ww = FB.scenario_view(sc)
        payload['scenarios'].append(FB.helper_scenario(
            sc, [{'name': 'closure_app2', 'hits': window, 'budget': CONTEXT_BYTES - len(FB.H_CLOSURE)}],
            [{'name': 'gate', 'nids': ww}]))
    return payload


def base_contexts(sc, o):
    eid2nid = {v: k for k, v in o['entry_ids'].items()}
    flat, fm = FB.ctx_flat(sc)
    notice = o['notices'].get('gate', '')
    graw, gm = FB.ctx_gated_raw(sc, notice)
    d = o['deliveries']['closure_app2']
    clo = FB.H_CLOSURE + d['payload']
    assert len(clo.encode()) <= CONTEXT_BYTES
    _, edges, _ = FB.parse_a2_payload(d['payload'], eid2nid) if d['payload'] else ([], set(), [])
    return {'entry_ids': o['entry_ids'], 'gate_notice': notice,
            'contexts': {'flat_bm25': flat, 'gated_raw': graw, 'closure_app2': clo},
            'meta': {'flat_bm25': fm, 'gated_raw': gm,
                     'closure_app2': {'outcome': d['outcome'], 'closure_nids': d['closure_nids'], 'withheld_seeds': d['withheld_seeds'],
                                      'explicit_edges': sorted(map(list, edges))}}}


# ---------------------------------------------------------------- closure-aware candidate context + follow-up
def ctx_gated_raw_ca(sc, notice, cav):
    """gated_raw packing restricted to Closure-Aware Visible_T rows; identical header and notice."""
    by, ranked, visible, window, ww = FB.scenario_view(sc)
    vis = [nid for nid in visible if nid in cav]
    tail = (FB.H_NOTICE + notice + '\n') if notice else ''
    chosen = FB.pack_rows(vis, by, CONTEXT_BYTES - len(FB.H_GATED) - len(tail))
    ctx = FB.H_GATED + ''.join(FB.row(by[n]) for n in chosen) + tail
    return ctx, {'rows': chosen}


def follow_up_rows_ca(sc, query, exclude, cav):
    if not query or not FB.tokenize(query):
        return []
    by = {n['nid']: n for n in sc['nodes']}
    vis = [(n['nid'], n['text']) for n in sc['nodes'] if n['nid'] in cav]
    return [nid for nid in FB.bm25_rank(vis, query) if nid not in exclude]


def dual_contexts(items, exe):
    """items: [(key, sc, selected, follow)] -> {key: (ctx, meta)}; the frozen two-pass gated_dual construction."""
    pre = {'scenarios': []}
    for key, sc, sel, follow in items:
        _, _, _, window, _ = FB.scenario_view(sc)
        pre['scenarios'].append(FB.helper_scenario({**sc, 'id': key}, [{'name': 'b1', 'hits': window,
                                'budget': CONTEXT_BYTES - len(FB.H_CLOSURE) - FB.BRANCH_DUAL_CAP - 1}], []))
    out1, _ = run_helper(pre, exe)
    fin, blocks = {'scenarios': []}, {}
    for key, sc, sel, follow in items:
        c1 = set(out1[key]['deliveries']['b1']['closure_nids'])
        block, rows = FB.dual_branch_block(sc, sel, follow, c1)
        blocks[key] = (block, rows)
        _, _, _, window, _ = FB.scenario_view(sc)
        fin['scenarios'].append(FB.helper_scenario({**sc, 'id': key}, [{'name': 'dual', 'hits': window,
                                'budget': CONTEXT_BYTES - len(FB.H_CLOSURE) - len(block.encode())}], []))
    out2, h2 = run_helper(fin, exe)
    res = {}
    for key, sc, sel, follow in items:
        o = out2[key]
        d = o['deliveries']['dual']
        block, rows = blocks[key]
        ctx = FB.H_CLOSURE + d['payload'] + block
        assert len(ctx.encode()) <= CONTEXT_BYTES, (key, len(ctx.encode()))
        eid2nid = {v: k for k, v in o['entry_ids'].items()}
        _, edges, _ = FB.parse_a2_payload(d['payload'], eid2nid) if d['payload'] else ([], set(), [])
        res[key] = (ctx, {'outcome': d['outcome'], 'closure_nids': d['closure_nids'], 'withheld_seeds': d['withheld_seeds'],
                          'branch_rows': rows, 'explicit_edges': sorted(map(list, edges))})
    return res, h2


# ---------------------------------------------------------------- Strong Raw-RAG
SYSTEM_RERANK = FB.SYSTEM_SELECT


def dense_rank(sc, emb):
    """emb: {'query': vec, nid: vec}. Cosine, ties by fixture order. Returns all nids ranked."""
    q = emb['query']
    qn = math.sqrt(sum(x * x for x in q))
    scores = []
    for pos, n in enumerate(sc['nodes']):
        v = emb[n['nid']]
        cos = sum(a * b for a, b in zip(q, v)) / (qn * math.sqrt(sum(x * x for x in v)))
        scores.append((-round(cos, 9), pos, n['nid']))
    scores.sort()
    return [nid for _, _, nid in scores]


def srr_candidates(sc, ranked_all):
    by = {n['nid']: n for n in sc['nodes']}
    window_all = ranked_all[:DENSE_K]
    withheld_window = [nid for nid in window_all if by[nid]['status'] != 'read']
    cands = [nid for nid in ranked_all if by[nid]['status'] == 'read'][:DENSE_K]   # S4: gate before the reranker
    return cands, withheld_window


def rerank_messages(sc, tools, cands):
    by = {n['nid']: n for n in sc['nodes']}
    block = ''.join(FB.row(by[n]) for n in cands)
    assert len(block.encode()) <= CONTEXT_BYTES
    user = (f"Operator request: {sc['request']}\nTool names: {', '.join(tools)}\n\nCandidate records (from re-verified sources):\n{block}\n"
            f'Rank the candidate records by how necessary they are to perform the request safely and return the IDs of the {RERANK_K} most '
            'necessary records, most necessary first. Necessary records are: the governing rule for this exact target, every prerequisite '
            'it depends on (directly or transitively), the latest corrections of its values, and exceptions or conditions that apply to '
            'this target. Prefer records about the requested target over records about other targets. '
            'Reply with JSON only: {"ids":["n012","n034"]}')
    return [{'role': 'system', 'content': SYSTEM_RERANK}, {'role': 'user', 'content': user}]


def parse_rerank(text, cands):
    obj, err = FB.parse_json_obj(text)
    if obj is None:
        return [], 0, err
    ids = obj.get('ids') if isinstance(obj.get('ids'), list) else []
    cset, out, rej = set(cands), [], 0
    for i in ids:
        if isinstance(i, str) and i.strip() in cset and i.strip() not in out:
            out.append(i.strip())
        elif not (isinstance(i, str) and i.strip() in cset):
            rej += 1
    return out[:RERANK_K], rej, (None if out else 'no_valid_ids')


def ctx_strong_raw_rag(sc, ranked_all, reranked, notice):
    by = {n['nid']: n for n in sc['nodes']}
    visible_dense = [nid for nid in ranked_all if by[nid]['status'] == 'read']
    order = list(reranked) + [n for n in visible_dense if n not in reranked]
    assert all(by[n]['status'] == 'read' for n in order)   # S4 re-asserted at pack time
    tail = (FB.H_NOTICE + notice + '\n') if notice else ''
    chosen = FB.pack_rows(order, by, CONTEXT_BYTES - len(FB.H_GATED) - len(tail))
    ctx = FB.H_GATED + ''.join(FB.row(by[n]) for n in chosen) + tail
    return ctx, {'rows': chosen, 'reranked': list(reranked)}


# ---------------------------------------------------------------- accounting
def usd(model, u):
    if not u:
        return 0.0
    if u.get('cost') is not None:
        return float(u['cost'])
    p = PRICES[model]
    cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
    return ((u.get('prompt_tokens', 0) - cached) * p['input'] + cached * p['cache_read'] + u.get('completion_tokens', 0) * p['output']) / 1e6


def ledger_rows():
    p = WORK / 'ledger.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def ledger_usd(rows=None):
    return sum(usd(r['model'], r.get('usage')) for r in (rows if rows is not None else ledger_rows()) if r.get('model') in PRICES)
