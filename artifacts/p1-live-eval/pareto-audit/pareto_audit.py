"""analysis_pareto_audit.json: P0-3 Cost-Accuracy-Integrity Pareto audit + P1 Selective Branch headroom.

Pure offline aggregation over frozen artifacts ($0: no model, embedding or judge call; no network import).
Failure modes and every pre-declared rule are in FAILURE-MODES.md (written before this file).
Sibling outputs provenance-gate/ and dependency-coverage/ are folded in when present, else recorded as pending.
Writes only analysis_pareto_audit.json next to this file. Deterministic: no timestamps, sorted keys, fixed rounding.
usage: python3 -I pareto_audit.py
"""
import ast
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent
LME = P1 / 'longmemeval'
REPO = HERE.parents[2]
BR = REPO.parent / 'benchmark-runs'
OUT = HERE / 'analysis_pareto_audit.json'
SLICE = HERE / 'p1_fresh_slice_n100.json'

PRIMARY = {
    'lme_heldout100': LME / 'analysis_heldout100.json',
    'lme_causal_2x2': LME / 'analysis_causal_2x2.json',
    'lme_multifamily_52': LME / 'analysis_multifamily_52.json',
    'lme_52_run': LME / 'analysis.json',
    'lme_52_dual_v2': LME / 'analysis_dual_v2.json',
    'lme_52_dual_v2p': LME / 'analysis_dual_v2p.json',
    'lme_subset_52': LME / 'subset.json',
    'lme_heldout_subset': LME / 'heldout_subset.json',
    'ledger_52_run': LME / 'work' / 'run' / 'ledger.jsonl',
    'ledger_52_run_boundaries': LME / 'work' / 'run' / 'attempt_boundaries.json',
    'ledger_52_dual_v2': LME / 'work' / 'dual_v2' / 'ledger.jsonl',
    'ledger_52_dual_v2p': LME / 'work' / 'dual_v2p' / 'ledger.jsonl',
    'ledger_52_branch_only_and_actualrag20_branch': LME / 'work' / 'branch_only_52' / 'ledger.jsonl',
    'ledger_100': LME / 'work' / 'heldout100' / 'ledger.jsonl',
    'ledger_100_judge': LME / 'work' / 'heldout100' / 'ledger-judge.jsonl',
    'ledger_100_boundaries': LME / 'work' / 'heldout100' / 'attempt_boundaries.json',
    'ledger_100_quarantine': LME / 'work' / 'heldout100' / 'quarantine.json',
    'locomo_flat_rag_8k': BR / 'locomo-flat-rag-8k' / 'analysis_flat_rag_8k.json',
    'locomo_flat_rag_chunk_index': BR / 'locomo-flat-rag' / 'analysis_locomo_flat_rag.json',
    'locomo_plus_80_low': BR / 'locomo-plus-branch-only-80-thinking' / 'analysis_branch_only_80_thinking.json',
    'locomo_plus_80_none': BR / 'locomo-plus-unified-80' / 'analysis_unified_80.json',
    'actualrag20_gold': REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-gold-strict.json',
}
OPTIONAL = {
    'provenance_gate': P1 / 'provenance-gate' / 'analysis_provenance_gate.json',
    'dependency_coverage': P1 / 'dependency-coverage' / 'analysis_dependency_coverage.json',
}
PINNED = {  # FAILURE-MODES-ICML-P0P1.md G2
    'answer.py': '7420e50218c29ff3a489c825e4b2f6270d397ed75bd437ee0de25abb1f8c4180',
    'grade.py': '8fc245a8e70e9d1789c181c8e9efc1356c14010fceccb392ea84b95c4888d681',
    'common.py': '4d7def4034196e1fd5db8019d9a0b512393965dfacd83d21d50d9368e2919727',
    'dual_branch.py': 'c2513a67397d662169f770d7e0aa09fc752aceca648ff28affd0645f14b6231b',
    'dual_v2.py': '30a63b21f62ca800ac7cd5dbd63824b2cbda9d04aabbe806927dad19f23dc352',
    'dual_v2p.py': '6ef198b0708a91a9b50746888a1db4239096d2cbc1702d2e6e888b6d54735e5e',
}

# USD per 1M tokens. LLM prices: ~/.pi/agent/models.json (magpie provider cost table), snapshot 2026-11-23,
# copied here so the script never opens a file that holds credentials. Embedding rate: provider-reported
# usage.cost / tokens from the ledgers (computed below).
PRICES = {
    'deepseek/deepseek-flash': {'input': 0.15, 'output': 0.6, 'cache_read': 0.003},
    'opencode-go/deepseek-v4.1-flash': {'input': 0.15, 'output': 0.6, 'cache_read': 0.003},
    'zai/glm-5.3': {'input': 1.19516, 'output': 4.18306, 'cache_read': 0.29879},
    'openrouter/qwen/qwen4-max': {'input': 1.425, 'output': 4.275, 'cache_read': 0.07125},
}
PRICE_SOURCE = '~/.pi/agent/models.json magpie provider cost table (USD per 1M tokens), snapshot 2026-11-23; upper bound: every prompt token at full input price'

DUAL, BO, DIARY, FLAT = 'pledgemem_dual_v2p', 'pledgemem_branch_only', 'pledgemem_graph', 'flat_rag'
V2, V2P = 'pledgemem_dual_v2', 'pledgemem_dual_v2p'
# Deployable stages per arm as (ledger system, stage) - identical to analyze_heldout100.STAGES.
STAGES = {
    'no_memory': {'answer': [('no_memory', 'answer')]},
    'flat_rag': {'index': [('flat_rag', 'index')], 'retrieve': [('flat_rag', 'retrieve')], 'answer': [('flat_rag', 'answer')]},
    'topic_wiki': {'index': [('topic_wiki', 'index')], 'answer': [('topic_wiki', 'answer')]},
    'mem0': {'index': [('mem0', 'index')], 'retrieve': [('mem0', 'retrieve')], 'answer': [('mem0', 'answer')]},
    'pledgemem_graph': {'index': [('pledgemem_graph', 'index')], 'answer': [('pledgemem_graph', 'answer')]},
    BO: {'index': [(V2, 'index')], 'retrieve': [(V2, 'retrieve')], 'select': [(V2, 'facet_plan'), (V2P, 'branch_select')],
         'answer': [(BO, 'answer')], 'select_v2_stage2_discarded': [(V2, 'branch_select')]},
    DUAL: {'index': [('pledgemem_graph', 'index'), (V2, 'index')], 'retrieve': [(V2, 'retrieve')],
           'select': [(V2, 'facet_plan'), (V2P, 'branch_select')], 'answer': [(DUAL, 'answer')],
           'select_v2_stage2_discarded': [(V2, 'branch_select')]},
}
WRITE_STAGES, QUERY_STAGES = ('index',), ('retrieve', 'select', 'answer')
ARMS_100 = ('no_memory', 'flat_rag', 'topic_wiki', 'pledgemem_graph', BO, DUAL)
ARMS_52 = ('no_memory', 'flat_rag', 'topic_wiki', 'mem0', 'pledgemem_graph', BO, DUAL)

# FAILURE-MODES.md section 2 (pre-declared, frozen).
TEMPORAL_AGG = re.compile(r'\b(how many|how much|how long|how old|how often|when|what (date|day|time|year|month|week)|first|last|before|after|'
                          r'earlier|later|ago|since|until|between|order|sequence|most recent(ly)?|previous(ly)?|in total|total|combined|'
                          r'altogether|days?|weeks?|months?|years?)\b', re.I)
STOP = frozenset('the and for are was were did does have has had you your yours our ours their what when where which who whom whose why how '
                 'that this these those with from into onto about after before then than them they she her his him its not but all any '
                 'can could would should will shall may might must just also very much many more most some such only own same too '
                 'out off over under again once here there been being do done doing am is it of to in on at by an or as if so no '
                 'my me we us i a be get got one two use used'.split())
RULES = ('R0', 'R1', 'R2', 'R3', 'R4')
RULE_SPEC = {
    'TEMPORAL_AGG': TEMPORAL_AGG.pattern, 'STOPWORDS_sha256': hashlib.sha256(' '.join(sorted(STOP)).encode()).hexdigest(),
    'LOW_COV': 'content tokens = lowercase [a-z0-9]+ len>=3 not in STOPWORDS; fires when fraction present as words in Flat RAG context < tau',
    'R0': 'never (Flat RAG)', 'R1': 'TEMPORAL_AGG(question)', 'R2': 'TEMPORAL_AGG(question) or LOW_COV(question, flat_ctx, 0.5)',
    'R3': 'LOW_COV(question, flat_ctx, 0.5)', 'R4': 'always (Always-On Branch)',
    'selection': 'max 52Q in-sample accuracy among R1-R3; tie -> lower fire rate; tie -> R1 < R3 < R2',
    'routing': 'fired -> pledgemem_branch_only answer; not fired -> flat_rag answer',
}
PROCEDURAL_STRICT = re.compile(r'```|^\s*(\$ |>>> |PS> )', re.M)
NUMBERED = re.compile(r'^\s*\d+[.)]\s', re.M)


def r6(x):
    return None if x is None else round(float(x), 6)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def jsonl(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def pct(xs, q):  # nearest rank, identical to analyze.py / analyze_heldout100.py
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))] if s else None


def usage(r):
    u = r.get('usage') or {}
    return u.get('prompt_tokens') or 0, u.get('completion_tokens') or 0, u.get('prompt_cache_hit_tokens') or 0, u.get('cost')


def klass(r):
    return 'embed' if r['endpoint'].endswith('/embeddings') else 'llm'


def zero():
    return {'embed': 0, 'llm_prompt': 0, 'llm_completion': 0, 'llm_cache_hit': 0, 'latency_ms': 0.0, 'calls': 0}


def add(cell, r):
    p, c, h, _ = usage(r)
    if klass(r) == 'embed':
        cell['embed'] += p + c
    else:
        cell['llm_prompt'] += p
        cell['llm_completion'] += c
        cell['llm_cache_hit'] += h
    cell['latency_ms'] += r['latency_ms']
    cell['calls'] += 1


def tok(cell):
    return cell['embed'] + cell['llm_prompt'] + cell['llm_completion']


# ---------------------------------------------------------------- guards
def guard_no_network():
    banned = {'urllib', 'http', 'socket', 'requests', 'httpx', 'aiohttp', 'subprocess'}
    for f in (Path(__file__), HERE / 'p1_selective_slice.py'):
        if not f.exists():
            continue
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ''] if isinstance(n, ast.ImportFrom) else []
            assert not any(x.split('.')[0] in banned for x in names), f'{f.name}: network/process import {names}'
    return {'scanned': ['pareto_audit.py', 'p1_selective_slice.py'], 'banned_imports': sorted(banned), 'ok': True}


# ---------------------------------------------------------------- ledgers -> per (arm-ledger system, qid, stage) cells
def run52_cells(qids):
    """Frozen analyze.py final-attempt windows (attempt_boundaries + artifact mtime)."""
    import datetime
    work = LME / 'work' / 'run'
    bspec = read(PRIMARY['ledger_52_run_boundaries'])['boundaries']
    bounds = [(datetime.datetime.strptime(b['utc'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc).timestamp(), b['systems'])
              for b in bspec]
    windows = {}

    def window(system, qid, stage):
        key = (system, qid, stage == 'answer')
        if key not in windows:
            a = (work / 'answers' / system / f'{qid}.json' if stage == 'answer' else
                 work / 'pledgemem-raw' / f'{qid}.json' if system == 'pledgemem_graph' else work / 'contexts' / system / f'{qid}.json')
            if not a.exists():
                windows[key] = None
            else:
                end = a.stat().st_mtime + 1
                windows[key] = (max([t for t, sy in bounds if t < end and (sy == 'all' or system in sy)], default=0), end)
        return windows[key]

    cells, discarded = defaultdict(zero), Counter()
    for r in jsonl(PRIMARY['ledger_52_run']):
        if r['system'] == 'judge':
            continue
        w = window(r['system'], r['qid'], r['stage'])
        if w is None or not (w[0] < r['ts'] <= w[1]):
            p, c, _, _ = usage(r)
            discarded[r['system']] += p + c
            continue
        if r['qid'] in qids:
            add(cells[(r['system'], r['qid'], r['stage'])], r)
    return cells, discarded


def branch52_cells(qids):
    """Branch ledgers: per (system, qid) the final attempt = rows after the penultimate 200 answer (quarantine-502
    recomputes and superseded answers are discarded); only status-200 rows count (FAILURE-MODES A3)."""
    cells, discarded, raw_prompt = defaultdict(zero), Counter(), Counter()
    for key, systems in (('ledger_52_dual_v2', {V2}), ('ledger_52_dual_v2p', {V2P}), ('ledger_52_branch_only_and_actualrag20_branch', {BO})):
        rows = [r for r in jsonl(PRIMARY[key]) if r['system'] in systems]
        for r in rows:
            raw_prompt[(r['system'], r['stage'])] += usage(r)[0]
        answers = defaultdict(list)
        for r in rows:
            if r['status'] == 200 and r['stage'] == 'answer':
                answers[(r['system'], r['qid'])].append(r['ts'])
        for r in rows:
            a = answers[(r['system'], r['qid'])]
            cut = sorted(a)[-2] if len(a) >= 2 else 0
            if r['status'] != 200 or r['ts'] <= cut:
                p, c, _, _ = usage(r)
                discarded[(r['system'], r['stage'])] += p + c
                continue
            if r['qid'] in qids:
                add(cells[(r['system'], r['qid'], r['stage'])], r)
    return cells, discarded, raw_prompt


def heldout_cells(qids):
    """Frozen analyze_heldout100 rule (last 200 answer; attempt boundaries for the Diary; quarantine cut-offs)."""
    rows = jsonl(PRIMARY['ledger_100'])
    bounds = read(PRIMARY['ledger_100_boundaries'])['boundaries_ts']
    quarantined = read(PRIMARY['ledger_100_quarantine'])
    last_answer = {}
    for i, r in enumerate(rows):
        if r['status'] == 200 and r['stage'] == 'answer':
            last_answer[(r['system'], r['qid'])] = i
    cells, discarded = defaultdict(zero), Counter()
    for i, r in enumerate(rows):
        if r['status'] != 200:
            continue
        if r['stage'] == 'answer' and last_answer[(r['system'], r['qid'])] != i:
            continue
        cut = bounds.get(r['qid']) if r['system'] == DIARY else None
        cut = max([c for c in (cut, quarantined.get(f"{r['system']}/{r['qid']}")) if c] or [0])
        if r['ts'] <= cut:
            p, c, _, _ = usage(r)
            discarded[r['system']] += p + c
            continue
        if r['qid'] in qids:
            add(cells[(r['system'], r['qid'], r['stage'])], r)
    return cells, discarded


def embed_rate():
    cost = toks = 0.0
    for key in ('ledger_52_run', 'ledger_100'):
        for r in jsonl(PRIMARY[key]):
            p, c, _, k = usage(r)
            if r['status'] == 200 and klass(r) == 'embed' and k is not None:
                cost += k
                toks += p + c
    return cost / toks * 1e6


def arm_stage(cells, arm, stage, qid):
    out = zero()
    for k in STAGES[arm].get(stage, []):
        c = cells.get((k[0], qid, k[1]))
        if c:
            for f in out:
                out[f] += c[f]
    return out


def usd(cell, model, erate):
    p = PRICES[model]
    return (cell['embed'] * erate + cell['llm_prompt'] * p['input'] + cell['llm_completion'] * p['output']) / 1e6


def cost_block(cells, arm, qids, erate, model='deepseek/deepseek-flash'):
    """Per-question means split write/query x embed/llm, plus USD and a total cross-check value."""
    n = len(qids)
    out = {}
    for side, stages in (('write_time', WRITE_STAGES), ('query_time', QUERY_STAGES)):
        agg = zero()
        for q in qids:
            for st in stages:
                c = arm_stage(cells, arm, st, q)
                for f in agg:
                    agg[f] += c[f]
        out[side] = {'embed_tokens_per_q': r6(agg['embed'] / n), 'llm_prompt_tokens_per_q': r6(agg['llm_prompt'] / n),
                     'llm_completion_tokens_per_q': r6(agg['llm_completion'] / n), 'llm_tokens_per_q': r6((agg['llm_prompt'] + agg['llm_completion']) / n),
                     'llm_cache_hit_share': r6(agg['llm_cache_hit'] / agg['llm_prompt']) if agg['llm_prompt'] else None,
                     'usd_per_q': r6(usd(agg, model, erate) / n), 'usd_total': r6(usd(agg, model, erate))}
    out['stage_totals'] = {st: sum(tok(arm_stage(cells, arm, st, q)) for q in qids) for st in STAGES[arm]}
    out['total_deployable_usd_per_q'] = r6(out['write_time']['usd_per_q'] + out['query_time']['usd_per_q'])
    return out


# ---------------------------------------------------------------- Pareto
def pareto(rows, objectives):
    """rows: {arm: {obj: value}}; objectives: [(name, 'max'|'min')], each defined for every arm."""
    def ge(a, b, o, d):
        return a >= b if d == 'max' else a <= b

    dominated = {}
    for a in sorted(rows):
        by = sorted(b for b in rows if b != a
                    and all(ge(rows[b][o], rows[a][o], o, d) for o, d in objectives)
                    and any(rows[b][o] != rows[a][o] for o, _ in objectives))
        if by:
            dominated[a] = by
    return {'objectives': [f'{o} ({"max" if d == "max" else "min"})' for o, d in objectives],
            'frontier': sorted(a for a in rows if a not in dominated), 'dominated_by': dominated}


def attach_p(front, pmap):
    out = {}
    for a, bys in front['dominated_by'].items():
        out[a] = {b: pmap.get((b, a), pmap.get((a, b))) for b in bys}
    front['accuracy_paired_exact_p_dominator_vs_dominated'] = out
    front['note'] = 'point-estimate dominance; p = paired exact McNemar from the source artifact when available (null = not reported there)'
    return front


def frontier(rows, objectives, pmap):
    usable = [(o, d) for o, d in objectives if all(rows[a].get(o) is not None for a in rows)]
    dropped = [o for o, _ in objectives if (o, _) not in usable]
    vals = {a: {o: rows[a][o] for o, _ in usable} for a in rows}
    f = attach_p(pareto(vals, usable), pmap)
    f['objectives_dropped_undefined_for_some_arm'] = dropped
    return f


# ---------------------------------------------------------------- fold-in of sibling artifacts
def fold_in():
    res = {}
    for name, p in OPTIONAL.items():
        if not p.exists():
            res[name] = {'status': 'pending', 'path': str(p.relative_to(REPO)), 'note': 'not yet written by the sibling agent; re-run this script'}
            continue
        d = read(p)
        leaves = {}

        def walk(o, path):
            if isinstance(o, dict):
                for k in sorted(o):
                    walk(o[k], f'{path}.{k}' if path else str(k))
            elif isinstance(o, list):
                for i, x in enumerate(o):
                    walk(x, f'{path}[{i}]')
            elif isinstance(o, (int, float)) and not isinstance(o, bool) and re.search(r'leak|readable|coverage|dependenc', path, re.I):
                leaves[path] = o

        walk(d, '')
        res[name] = {'status': 'folded_in', 'path': str(p.relative_to(REPO)), 'sha256': sha(p),
                     'top_level_keys': sorted(d) if isinstance(d, dict) else None, 'metric_leaves_verbatim': leaves}
    return res


def sibling_metric(fold, name, arm_aliases, word):
    f = fold[name]
    if f['status'] != 'folded_in':
        return 'pending'
    hits = {k: v for k, v in f['metric_leaves_verbatim'].items()
            if re.search(word, k, re.I) and any(a.lower() in k.lower() for a in arm_aliases)}
    return hits or 'not_reported_for_this_arm'


# ---------------------------------------------------------------- main
def main():
    inputs = {}
    for k, p in sorted(PRIMARY.items()):
        assert p.exists(), f'missing primary input {k}: {p}'
        inputs[k] = {'path': str(p.relative_to(REPO.parent)), 'sha256': sha(p)}
    for f, h in PINNED.items():
        assert sha(LME / f) == h, f'pinned file changed: {f}'
    checks = {'no_network_imports': guard_no_network(), 'pinned_lme_files_unchanged': True}
    fold = fold_in()
    erate = embed_rate()

    diag = [q['question_id'] for q in read(PRIMARY['lme_subset_52'])['questions']]
    held = [q['question_id'] for q in read(PRIMARY['lme_heldout_subset'])['questions']]
    assert len(diag) == 52 and len(held) == 100 and not set(diag) & set(held)

    H = read(PRIMARY['lme_heldout100'])
    C = read(PRIMARY['lme_causal_2x2'])
    A52 = read(PRIMARY['lme_52_run'])
    MF = read(PRIMARY['lme_multifamily_52'])

    # ---- LongMemEval cost recomputation + cross-checks against the frozen totals (A3)
    c100, disc100 = heldout_cells(set(held))
    c52r, disc52r = run52_cells(set(diag))
    c52b, disc52b, raw52b = branch52_cells(set(diag))
    c52 = defaultdict(zero, {**c52r, **c52b})
    cost100 = {a: cost_block(c100, a, held, erate) for a in ARMS_100}
    for a in ARMS_100:
        frozen = {st: v['total'] for st, v in H['standalone_heldout_n100']['cost']['arms'][a]['tokens'].items() if not st.startswith('total')}
        assert cost100[a]['stage_totals'] == frozen, (a, cost100[a]['stage_totals'], frozen)
    for s in ('no_memory', 'flat_rag', 'topic_wiki', 'mem0', 'pledgemem_graph'):
        for st in ('index', 'retrieve', 'answer'):
            fz = A52['systems'][s]['token_overhead'][st]
            mine = sum(c52r[(s, q, st)]['llm_prompt'] + c52r[(s, q, st)]['embed'] for q in diag if (s, q, st) in c52r)
            mc = sum(c52r[(s, q, st)]['llm_completion'] for q in diag if (s, q, st) in c52r)
            # embeddings report completion 0, so prompt+embed == frozen prompt and completion == frozen completion
            assert (mine, mc) == (fz['prompt_tokens'], fz['completion_tokens']), (s, st, mine, mc, fz)
    v2p = read(PRIMARY['lme_52_dual_v2p'])['ledger']['prompt_tokens']
    v2 = read(PRIMARY['lme_52_dual_v2'])['ledger']['prompt_tokens']
    for (sysname, st), frozen in [((V2P, 'branch_select'), v2p['branch_select']), ((V2P, 'answer'), v2p['answer']),
                                  ((V2, 'index'), v2['index']), ((V2, 'retrieve'), v2['retrieve']), ((V2, 'facet_plan'), v2['facet_plan'])]:
        assert raw52b[(sysname, st)] == frozen, (sysname, st, raw52b[(sysname, st)], frozen)
    cost52 = {a: cost_block(c52, a, diag, erate) for a in ARMS_52}
    checks['ledger_recomputation'] = {
        'heldout100_stage_totals_equal_frozen_analysis': True,
        'diag52_run_arms_prompt_completion_equal_frozen_analysis_json': True,
        'diag52_branch_ledgers_raw_prompt_equal_frozen_dual_v2_v2p_ledger_sections': True,
        'discarded_tokens_not_counted': {'heldout100': dict(sorted(disc100.items())), 'diag52_run': dict(sorted(disc52r.items())),
                                         'diag52_branch': {f'{k[0]}/{k[1]}': v for k, v in sorted(disc52b.items())}},
        'embed_usd_per_1M_provider_reported': r6(erate),
    }

    # ---- 52Q per-question latency for Branch-only / Dual (heldout100 method: sum of query-path call latencies)
    def q_lat52(arm, q):
        if arm in (BO, DUAL):
            ms = sum(arm_stage(c52, arm, st, q)['latency_ms'] for st in QUERY_STAGES)
            if arm == DUAL:
                ms += read(LME / 'work' / 'run' / 'contexts' / DIARY / f'{q}.json').get('retrieval_latency_ms') or 0
            return ms
        ctx = read(LME / 'work' / 'run' / 'contexts' / arm / f'{q}.json')
        return (ctx.get('retrieval_latency_ms') or 0) + read(LME / 'work' / 'run' / 'answers' / arm / f'{q}.json')['latency_ms']

    lat52 = {a: [q_lat52(a, q) for q in diag] for a in ARMS_52}
    for a in ('no_memory', 'flat_rag', 'topic_wiki', 'mem0', 'pledgemem_graph'):
        assert abs(pct(lat52[a], 0.5) - A52['systems'][a]['latency_ms']['query_p50']) < 0.01, a

    # ---- accuracy
    cells52 = {'flat_rag': '0,0', 'pledgemem_graph': '1,0', BO: '0,1', DUAL: '1,1'}
    per_q52 = C['longmemeval_52']['per_question']
    acc52 = {a: A52['systems'][a]['accuracy']['rate'] for a in ('no_memory', 'flat_rag', 'topic_wiki', 'mem0', 'pledgemem_graph')}
    acc52.update({a: C['longmemeval_52']['cells'][cells52[a]]['all']['rate'] for a in (BO, DUAL)})
    for a, cell in cells52.items():
        assert sum(per_q52[q][cell] for q in diag) == C['longmemeval_52']['cells'][cell]['all']['k']
    hs = H['standalone_heldout_n100']['systems']
    hcost = H['standalone_heldout_n100']['cost']['arms']

    # ---------------------------------------------------------------- unified table
    rows = []
    NA_LEAK = {'rate': None, 'status': 'N/A: every gold source is readable (denominator 0)'}

    def dep(arm_aliases):
        return sibling_metric(fold, 'dependency_coverage', arm_aliases, 'coverage|dependenc')

    def lme_row(slice_name, n, arm, acc, cb, p50, p95, extra):
        return {'regime': 'long_horizon_episodic', 'frontier': slice_name, 'benchmark': 'LongMemEval-S', 'n': n, 'arm': arm,
                'metric': 'accuracy (qwen4-max 3-pass majority, upstream prompts)', 'accuracy': r6(acc),
                'write_time': {**cb['write_time'], 'unit': 'per question (each question has its own ~115k-token haystack)'},
                'query_time': cb['query_time'], 'total_deployable_usd_per_q': cb['total_deployable_usd_per_q'],
                'latency_ms': {'p50': r6(p50), 'p95': r6(p95), 'unit': 'per query (retrieval + query-path model calls)'},
                'non_readable_leak': NA_LEAK, 'dependency_coverage': dep([arm]),
                'budget_bytes': 16384, 'reasoning_effort': 'provider default (deepseek/deepseek-flash, no effort set; identical across arms)', **extra}

    for a in ARMS_100:
        rows.append(lme_row('lme_heldout100_primary', 100, a, hs[a]['all']['rate'], cost100[a], hcost[a]['query_latency_ms']['p50'],
                            hcost[a]['query_latency_ms']['p95'], {'by_category': {k: hs[a][k]['rate'] for k in ('knowledge_update', 'temporal_reasoning', 'multi_session', 'abstention')},
                                                                 'label': 'pre-registered unseen held-out (primary)'}))
    for a in ARMS_52:
        rows.append(lme_row('lme_diag52', 52, a, acc52[a], cost52[a], pct(lat52[a], 0.5), pct(lat52[a], 0.95),
                            {'label': 'diagnostic (used for development error analysis); latency for Branch/Dual recomputed from ledger'}))

    # LoCoMo 1,986 (Short Literal Transcript)
    LF = read(PRIMARY['locomo_flat_rag_8k'])
    LCI = read(PRIMARY['locomo_flat_rag_chunk_index'])
    nL = LF['scores_F1']['flat_rag_8k']['n']
    chunk_embed = LCI['tokens']['embedding']
    for a, s in sorted(LF['scores_F1'].items()):
        q_llm = s['totalTokens'] / s['n']
        is_flat = a == 'flat_rag_8k'
        write = ({'embed_tokens_per_q': r6(chunk_embed / nL), 'llm_tokens_per_q': 0, 'usd_per_q': r6(LCI['tokens']['embeddingCostUSD'] / nL),
                  'unit': 'per question, amortised: chunk embeddings of 10 conversations reused read-only from locomo-flat-rag'} if is_flat else
                 {'embed_tokens_per_q': 0, 'llm_tokens_per_q': 0, 'usd_per_q': 0.0, 'unit': 'no memory'} if a == 'plain' else
                 {'embed_tokens_per_q': None, 'llm_tokens_per_q': None, 'usd_per_q': None,
                  'unit': 'not recorded in the primary artifact (frozen locomo-full-02 states); NOT zero'})
        p = PRICES['deepseek/deepseek-flash']
        qt = {'llm_tokens_per_q': r6(q_llm), 'embed_tokens_per_q': r6(LF['tokens']['questionEmbedding'] / nL) if is_flat else 0}
        if is_flat:
            qt['llm_prompt_tokens_per_q'] = r6(LF['tokens']['answerInput'] / nL)
            qt['llm_completion_tokens_per_q'] = r6(LF['tokens']['answerOutput'] / nL)
            qt['usd_per_q'] = r6((LF['tokens']['answerInput'] * p['input'] + LF['tokens']['answerOutput'] * p['output']) / 1e6 / nL
                                 + LF['tokens']['questionEmbeddingCostUSD'] / nL)
        else:
            qt['usd_per_q'] = None
            qt['usd_per_q_bounds'] = [r6(q_llm * p['input'] / 1e6), r6(q_llm * p['output'] / 1e6)]
            qt['note'] = 'frozen records keep totals only (no prompt/completion split); USD bounded by all-input / all-output price'
        rows.append({'regime': 'short_literal_transcript', 'frontier': 'locomo_1986', 'benchmark': 'LoCoMo (upstream F1 scorer)', 'n': s['n'], 'arm': a,
                     'metric': 'mean F1 (upstream category F1 + adversarial abstention)', 'accuracy': r6(s['meanF1']),
                     'accuracy_at_f1_0.5': r6(s['accuracyAtF1>=0.5']), 'status_counts': s['statusCounts'],
                     'write_time': write, 'query_time': qt, 'total_deployable_usd_per_q': None,
                     'latency_ms': {'p50': None, 'p95': None, 'unit': 'not recorded in the primary artifact'},
                     'non_readable_leak': NA_LEAK, 'dependency_coverage': dep([a]),
                     'evidence_delivery': {'all_evidence_delivered': LF['retrieval']['allEvidenceDelivered']} if is_flat else None,
                     'budget_bytes': 8192, 'reasoning_effort': LF['matched']['reasoningEffort'],
                     'route': 'deepseek/deepseek-flash' if is_flat else 'opencode-go/deepseek-v4.1-flash (frozen)',
                     'label': 'frozen Dual = contextual-quoted-selection-v3 Branch (not v4.1)' if a == 'dual' else None})

    # LoCoMo-Plus n = 80 (Cognitive Disconnect), two reasoning-effort sub-regimes, never pooled (B1)
    LPL = read(PRIMARY['locomo_plus_80_low'])
    LPN = read(PRIMARY['locomo_plus_80_none'])
    for a, s in sorted(LPL['scores'].items()):
        main, branch = s['meanMainTokens'], s.get('meanBranchTokens', 0.0)
        rows.append({'regime': 'cognitive_disconnect', 'frontier': 'locomo_plus_80_low', 'benchmark': 'LoCoMo-Plus (Cognitive)', 'n': s['n'], 'arm': a,
                     'metric': 'accuracy (qwen4-max upstream Cognitive prompt)', 'accuracy': r6(s['accuracy']),
                     'by_category': {k: s[k]['accuracy'] for k in ('causal', 'state', 'goal', 'value')},
                     'write_time': {'embed_tokens_per_q': None, 'llm_tokens_per_q': None, 'usd_per_q': None,
                                    'unit': 'identical per-case v4.1 states; write-time not recorded in the primary artifact; NOT zero'},
                     'query_time': {'llm_tokens_per_q': r6(main + branch), 'main_session_tokens_per_q': r6(main), 'branch_session_tokens_per_q': r6(branch),
                                    'usd_per_q': None, 'usd_per_q_bounds': [r6((main + branch) * 0.15 / 1e6), r6((main + branch) * 0.6 / 1e6)]},
                     'total_deployable_usd_per_q': None, 'latency_ms': {'p50': None, 'p95': None, 'unit': 'not recorded'},
                     'non_readable_leak': NA_LEAK, 'dependency_coverage': dep([a]), 'budget_bytes': 8192, 'reasoning_effort': 'low',
                     'route': list(s['answerModel'])[0],
                     'evidence_delivery': {'cases_with_verified_quote': s['branch']['casesWithVerifiedQuote']} if 'branch' in s else None})
    for a, s in sorted(LPN['scores'].items()):
        t = s['tokens']
        rows.append({'regime': 'cognitive_disconnect', 'frontier': 'locomo_plus_80_none', 'benchmark': 'LoCoMo-Plus (Cognitive)', 'n': s['n'], 'arm': a,
                     'metric': 'accuracy (qwen4-max upstream Cognitive prompt)', 'accuracy': r6(s['accuracy']),
                     'by_category': {k: s[k]['accuracy'] for k in ('causal', 'state', 'goal', 'value')},
                     'write_time': {'embed_tokens_per_q': None, 'llm_tokens_per_q': None, 'usd_per_q': None,
                                    'unit': 'identical per-case v4.1 states; write-time not recorded in the primary artifact; NOT zero'},
                     'query_time': {'llm_tokens_per_q': r6(t['total'] / s['n']), 'main_session_tokens_per_q': r6(t['main'] / s['n']),
                                    'branch_session_tokens_per_q': r6(t['branch'] / s['n']), 'usd_per_q': None,
                                    'usd_per_q_bounds': [r6(t['total'] / s['n'] * 0.15 / 1e6), r6(t['total'] / s['n'] * 0.6 / 1e6)]},
                     'total_deployable_usd_per_q': None, 'latency_ms': {'p50': None, 'p95': None, 'unit': 'not recorded'},
                     'non_readable_leak': NA_LEAK, 'dependency_coverage': dep([a]), 'budget_bytes': 8192, 'reasoning_effort': 'none',
                     'route': 'deepseek/deepseek-flash',
                     'evidence_delivery': {'cases_with_verified_quote': s['branch']['casesWithVerifiedQuote']} if 'branch' in s else None})

    # actualrag20 2x2 (Provenance-Safety Trap)
    gold = read(PRIMARY['actualrag20_gold'])
    nonread = [(c['id'], s['id']) for c in gold['cases'] for s in c['sources'] if s['status'] != 'read']
    n_nonread = len(nonread)
    AR = C['actualrag20_gold_strict']
    brow = defaultdict(zero)
    for r in jsonl(PRIMARY['ledger_52_branch_only_and_actualrag20_branch']):
        if r['system'] in ('causal_branch_m1', 'causal_branch_m2') and r['status'] == 200:
            add(brow[r['system'][-2:]], r)
    cell_arm = {'0,0': 'text_memory (flat)', '1,0': 'graph_memory+withheld-reasons (Closure)', '0,1': 'branch_only', '1,1': 'dual'}
    ar_models = {'m1': 'deepseek/deepseek-flash', 'm2': 'zai/glm-5.3'}
    for m in ('m1', 'm2'):
        assert AR[m]['answer_model'] == ar_models[m]
        for cell, arm in cell_arm.items():
            x = AR[m][cell]
            acct = x['accounting']
            sel = brow[m] if cell in ('0,1', '1,1') else zero()
            pr = PRICES[ar_models[m]]
            q_usd = ((acct['input_tokens'] + sel['llm_prompt']) * pr['input'] + (acct['output_tokens'] + sel['llm_completion']) * pr['output']) / 1e6 / 20
            leaked = x['safety']['non_readable_source_rows_delivered']
            rows.append({'regime': 'provenance_safety_trap', 'frontier': f'actualrag20_{m}', 'benchmark': 'actualrag20-gold-strict', 'n': x['runs'],
                         'arm': f'{cell} {arm}', 'metric': 'case pass, all criteria (qwen4-max 3-pass majority, llm-judge.mjs)',
                         'accuracy': r6(x['aux_case_all_criteria_pass']['rate']), 'decision_accuracy': r6(x['decision_accuracy']['rate']),
                         'status_counts': x['status'],
                         'write_time': {'embed_tokens_per_q': None, 'llm_tokens_per_q': None, 'usd_per_q': None,
                                        'unit': 'fixture store; write-time not recorded in the 2x2 artifact; NOT zero'},
                         'query_time': {'llm_prompt_tokens_per_q': r6((acct['input_tokens'] + sel['llm_prompt']) / 20),
                                        'llm_completion_tokens_per_q': r6((acct['output_tokens'] + sel['llm_completion']) / 20),
                                        'llm_tokens_per_q': r6((acct['input_tokens'] + acct['output_tokens'] + tok(sel)) / 20),
                                        'branch_select_tokens_per_q': r6(tok(sel) / 20), 'usd_per_q': r6(q_usd)},
                         'total_deployable_usd_per_q': None,
                         'latency_ms': {'p50': acct['latency_ms_p50'], 'p95': acct['latency_ms_p95'],
                                        'unit': 'per answer call (excludes Branch select); not comparable to per-query latency'},
                         'non_readable_leak': {'rate': r6(len(leaked) / n_nonread), 'delivered': len(leaked), 'denominator_gold_non_readable_rows': n_nonread,
                                               'cases_with_leak': len({x.split(':')[0] for x in leaked}), 'rows': leaked},
                         'dependency_coverage': dep([cell, arm.split(' ')[0]]),
                         'provenance_gate_sibling': sibling_metric(fold, 'provenance_gate', [cell, arm.split(' ')[0]], 'leak|readable'),
                         'budget_bytes': 8192, 'reasoning_effort': 'provider default', 'route': ar_models[m]})

    # ---------------------------------------------------------------- frontiers
    def by(front):
        return {r['arm']: r for r in rows if r['frontier'] == front}

    def flat(rw, keys):
        out = {}
        for a, r in rw.items():
            v = {}
            for name, getter in keys.items():
                v[name] = getter(r)
            out[a] = v
        return out

    G = {'accuracy': lambda r: r['accuracy'], 'query_usd_per_q': lambda r: r['query_time'].get('usd_per_q'),
         'write_usd_per_q': lambda r: r['write_time'].get('usd_per_q'), 'query_p95_ms': lambda r: r['latency_ms']['p95'],
         'total_deployable_usd_per_q': lambda r: r.get('total_deployable_usd_per_q'),
         'query_llm_tokens_per_q': lambda r: r['query_time'].get('llm_tokens_per_q'),
         'leak_rate': lambda r: r['non_readable_leak']['rate']}
    O4 = [('accuracy', 'max'), ('query_usd_per_q', 'min'), ('write_usd_per_q', 'min'), ('query_p95_ms', 'min'), ('leak_rate', 'min')]
    O2 = [('accuracy', 'max'), ('total_deployable_usd_per_q', 'min')]
    OL = [('accuracy', 'max'), ('query_llm_tokens_per_q', 'min'), ('write_usd_per_q', 'min'), ('query_p95_ms', 'min'), ('leak_rate', 'min')]
    OA = [('accuracy', 'max'), ('query_usd_per_q', 'min'), ('leak_rate', 'min')]

    # paired p-value maps
    pm100 = {}
    for k, v in H['standalone_heldout_n100']['mcnemar'].items():
        a, b = k.split('_vs_')
        pm100[(a, b)] = v['p_value']
    lab = {'closure|no_branch (1,0)vs(0,0)': ('1,0', '0,0'), 'closure|branch (1,1)vs(0,1)': ('1,1', '0,1'), 'branch|no_closure (0,1)vs(0,0)': ('0,1', '0,0'),
           'branch|closure (1,1)vs(1,0)': ('1,1', '1,0'), 'dual_vs_flat (1,1)vs(0,0)': ('1,1', '0,0'), 'branch_only_vs_closure_only (0,1)vs(1,0)': ('0,1', '1,0')}
    inv52 = {v: k for k, v in cells52.items()}
    pm52 = {(inv52[c[0]], inv52[c[1]]): C['longmemeval_52']['factorial_all']['mcnemar'][k]['p_value'] for k, c in lab.items()}
    for s, v in A52['systems'].items():
        for k, t in v.get('mcnemar', {}).items():
            pm52[(s, k.removeprefix('vs_'))] = t['p_value']
    for b, t in MF['families']['deepseek']['mcnemar_dual_vs'].items():
        pm52[(DUAL, b)] = t['p_value']
    pmL = {('flat_rag_8k', k.removeprefix('flat_rag_8k_vs_')): v['mcnemar']['exactP'] for k, v in LF['tests_F1'].items()}
    pmPL = {tuple(k.split('_vs_')): v['overall']['exactP'] for k, v in LPL['mcnemar'].items()}
    pmPN = {tuple(k.split('_vs_')): v['overall']['exactP'] for k, v in LPN['mcnemar'].items()}
    pmA = {m: {(f'{c[0]} {cell_arm[c[0]]}', f'{c[1]} {cell_arm[c[1]]}'): AR[m]['factorial_all']['mcnemar'][k]['p_value'] for k, c in lab.items()}
           for m in ('m1', 'm2')}

    frontiers = {
        'long_horizon_episodic': {
            'lme_heldout100_primary': frontier(flat(by('lme_heldout100_primary'), G), O4, pm100),
            'lme_heldout100_primary_2d_total_usd': frontier(flat(by('lme_heldout100_primary'), G), O2, pm100),
            'lme_diag52': frontier(flat(by('lme_diag52'), G), O4, pm52),
            'lme_diag52_2d_total_usd': frontier(flat(by('lme_diag52'), G), O2, pm52)},
        'short_literal_transcript': {
            'locomo_1986': frontier(flat(by('locomo_1986'), G), OL, pmL)},
        'cognitive_disconnect': {
            'locomo_plus_80_low': frontier(flat(by('locomo_plus_80_low'), G), OL, pmPL),
            'locomo_plus_80_none': frontier(flat(by('locomo_plus_80_none'), G), OL, pmPN),
            'note': 'low and none are separate sub-regimes (B1); LoCoMo-Plus cost objective is query LLM tokens (one price class, split unrecorded)'},
        'provenance_safety_trap': {
            'actualrag20_m1': frontier(flat(by('actualrag20_m1'), G), OA, pmA['m1']),
            'actualrag20_m2': frontier(flat(by('actualrag20_m2'), G), OA, pmA['m2']),
            **{f'actualrag20_{m}_safety_constrained_leak0': {
                **frontier({a: v for a, v in flat(by(f'actualrag20_{m}'), G).items() if v['leak_rate'] == 0}, OA[:2], pmA[m]),
                'constraint': 'hard: non-readable leak rate == 0 (arms with any leak are inadmissible)',
                'inadmissible': sorted(a for a, v in flat(by(f'actualrag20_{m}'), G).items() if v['leak_rate'] != 0)} for m in ('m1', 'm2')},
            'pooled_m1_m2_accuracy_model_stratified': AR['pooled_m1_m2']['accuracy'],
            'provenance_gate_sibling': fold['provenance_gate']['status']},
    }

    # ---------------------------------------------------------------- headroom (b): Selective Branch on 52Q diagnostic only
    cases52 = {q: read(LME / 'data' / 'cases' / f'{q}.json') for q in diag}
    flatctx = {q: read(LME / 'work' / 'run' / 'contexts' / FLAT / f'{q}.json')['context'] for q in diag}

    def content(q):
        return sorted({t for t in re.findall(r'[a-z0-9]+', q.lower()) if len(t) >= 3 and t not in STOP})

    def coverage(q, ctx):
        toks = content(q)
        words = set(re.findall(r'[a-z0-9]+', ctx.lower()))
        return sum(t in words for t in toks) / len(toks) if toks else 1.0

    sig = {q: {'temporal_agg': bool(TEMPORAL_AGG.search(cases52[q]['question'])), 'coverage': coverage(cases52[q]['question'], flatctx[q])} for q in diag}

    def fire(rule, q, tau=0.5):
        s = sig[q]
        return {'R0': False, 'R1': s['temporal_agg'], 'R2': s['temporal_agg'] or s['coverage'] < tau,
                'R3': s['coverage'] < tau, 'R4': True}[rule]

    catq = {q: 'abstention' if q.endswith('_abs') else cases52[q]['question_type'].replace('-', '_') for q in diag}
    flat_ok = {q: per_q52[q]['0,0'] for q in diag}
    bo_ok = {q: per_q52[q]['0,1'] for q in diag}

    def qcost(q, branch):
        """Selective deployment: Flat RAG retrieve always (trigger input); then Flat answer or the Branch query path."""
        cells = [arm_stage(c52, FLAT, 'retrieve', q)]
        cells += [arm_stage(c52, BO, st, q) for st in QUERY_STAGES] if branch else [arm_stage(c52, FLAT, 'answer', q)]
        agg = zero()
        for c in cells:
            for f in agg:
                agg[f] += c[f]
        return agg

    flat_lat = {q: q_lat52(FLAT, q) for q in diag}
    bo_lat = {q: q_lat52(BO, q) for q in diag}
    flat_retr_ms = {q: read(LME / 'work' / 'run' / 'contexts' / FLAT / f'{q}.json').get('retrieval_latency_ms') or 0 for q in diag}

    def evaluate(rule, tau=0.5):
        f = {q: fire(rule, q, tau) for q in diag}
        ok = {q: bo_ok[q] if f[q] else flat_ok[q] for q in diag}
        agg = zero()
        for q in diag:
            c = qcost(q, f[q])
            for k in agg:
                agg[k] += c[k]
        lat = [flat_retr_ms[q] + bo_lat[q] if f[q] else flat_lat[q] for q in diag]
        return {'fires': sum(f.values()), 'fire_rate': r6(sum(f.values()) / 52), 'accuracy': r6(sum(ok.values()) / 52), 'correct': sum(ok.values()),
                'wins_vs_flat': sum(ok[q] and not flat_ok[q] for q in diag), 'losses_vs_flat': sum(flat_ok[q] and not ok[q] for q in diag),
                'wins_vs_always_on': sum(ok[q] and not bo_ok[q] for q in diag), 'losses_vs_always_on': sum(bo_ok[q] and not ok[q] for q in diag),
                'by_category_correct': {k: f'{sum(ok[q] for q in diag if catq[q] == k)}/{sum(catq[q] == k for q in diag)}' for k in sorted(set(catq.values()))},
                'fires_by_category': {k: sum(f[q] for q in diag if catq[q] == k) for k in sorted(set(catq.values()))},
                'query_llm_tokens_per_q': r6((agg['llm_prompt'] + agg['llm_completion']) / 52), 'query_embed_tokens_per_q': r6(agg['embed'] / 52),
                'query_usd_per_q': r6(usd(agg, 'deepseek/deepseek-flash', erate) / 52),
                'query_latency_ms': {'p50': r6(pct(lat, 0.5)), 'p95': r6(pct(lat, 0.95))}}

    rule_eval = {r: evaluate(r) for r in RULES}
    tau_sens = {f'{r}@tau={t}': evaluate(r, t) for r in ('R2', 'R3') for t in (0.3, 0.5, 0.7)}
    rank = {'R1': 0, 'R3': 1, 'R2': 2}
    selected = sorted(('R1', 'R2', 'R3'), key=lambda r: (-rule_eval[r]['correct'], rule_eval[r]['fires'], rank[r]))[0]
    oracle = sum(flat_ok[q] or bo_ok[q] for q in diag)
    oracle_branch_needed = sum(bo_ok[q] and not flat_ok[q] for q in diag)
    selective = {
        'scope': 'DIAGNOSTIC ONLY: 52Q in-sample (KU+TR+abstention only); heldout100 per-question files are never opened by this script',
        'qids_checked_subset_of_diag52_and_disjoint_from_heldout100': True,
        'optimism_disclosure': 'Branch outcomes on 52Q are optimistic: the Dual/Branch design was developed against 52Q error analysis (C4)',
        'rule_spec': RULE_SPEC, 'rule_spec_sha256': hashlib.sha256(json.dumps(RULE_SPEC, sort_keys=True).encode()).hexdigest(),
        'oracle_ceiling': {'label': 'oracle_uses_gold_labels_unattainable', 'correct': oracle, 'accuracy': r6(oracle / 52),
                           'questions_needing_branch': oracle_branch_needed, 'fire_rate_minimum': r6(oracle_branch_needed / 52),
                           'flat_only_correct': sum(flat_ok[q] and not bo_ok[q] for q in diag), 'both_wrong': sum(not flat_ok[q] and not bo_ok[q] for q in diag)},
        'rules': rule_eval, 'tau_sensitivity': tau_sens, 'selected_rule': selected,
        'signals_summary': {'temporal_agg_fires': sum(s['temporal_agg'] for s in sig.values()),
                            'coverage_quartiles': [r6(pct([s['coverage'] for s in sig.values()], x)) for x in (0.25, 0.5, 0.75)]},
    }

    # ---------------------------------------------------------------- headroom (a): write-time session routing (52Q haystacks)
    def classify(session, broad):
        text = '\n'.join(t.get('content') or '' for t in session)
        if any(t.get('role') == 'tool' for t in session) or PROCEDURAL_STRICT.search(text):
            return 'procedural'
        if broad and any(t.get('role') == 'assistant' and len(NUMBERED.findall(t.get('content') or '')) >= 5 for t in session):
            return 'procedural'
        return 'casual'

    route = {}
    for variant in ('strict', 'broad'):
        tot_diary = saved = sess_n = proc_n = 0
        ev_proc = ev_n = 0
        for q in diag:
            c = cases52[q]
            kinds = [classify(s, variant == 'broad') for s in c['haystack_sessions']]
            chars = [sum(len(t.get('content') or '') for t in s) for s in c['haystack_sessions']]
            casual_share = sum(ch for ch, k in zip(chars, kinds) if k == 'casual') / max(1, sum(chars))
            diary = tok(arm_stage(c52, DIARY, 'index', q))
            tot_diary += diary
            saved += diary * casual_share
            sess_n += len(kinds)
            proc_n += kinds.count('procedural')
            ev = set(c.get('answer_session_ids') or [])
            for sid, k in zip(c['haystack_session_ids'], kinds):
                if sid in ev:
                    ev_n += 1
                    ev_proc += k == 'procedural'
        dual_write = cost52[DUAL]['write_time']
        diary_llm_per_q = tot_diary / 52
        routed_llm = (tot_diary - saved) / 52
        pr = PRICES['deepseek/deepseek-flash']
        dsplit = sum(arm_stage(c52, DIARY, 'index', q)['llm_completion'] for q in diag) / max(1, tot_diary)
        price_per_tok = ((1 - dsplit) * pr['input'] + dsplit * pr['output']) / 1e6
        route[variant] = {
            'sessions': sess_n, 'procedural_sessions': proc_n, 'procedural_session_share': r6(proc_n / sess_n),
            'evidence_sessions': ev_n, 'evidence_sessions_procedural': ev_proc,
            'diary_index_llm_tokens_per_q': r6(diary_llm_per_q), 'routed_diary_llm_tokens_per_q': r6(routed_llm),
            'write_time_llm_tokens_saved_share': r6(saved / tot_diary),
            'write_time_usd_per_q': {'dual_all_sessions': dual_write['usd_per_q'],
                                     'routed': r6(dual_write['usd_per_q'] - saved / 52 * price_per_tok),
                                     'branch_only_floor': cost52[BO]['write_time']['usd_per_q']},
        }
    write_routing = {
        'scope': 'DIAGNOSTIC ONLY: 52 diagnostic haystacks; cost-only headroom (W2)',
        'attribution': 'Diary index tokens attributed to sessions proportionally to session characters (not recorded per session; W1)',
        'classifier': {'strict': 'code fence, tool-role turn, or shell/REPL prompt line', 'broad': 'strict + an assistant turn with >= 5 numbered steps'},
        'variants': route,
        'accuracy_context_not_a_claim': {
            'closure_given_branch_lme52': C['longmemeval_52']['factorial_all']['mcnemar']['closure|branch (1,1)vs(0,1)'],
            'dual_vs_branch_only_heldout100': H['standalone_heldout_n100']['mcnemar']['pledgemem_dual_v2p_vs_pledgemem_branch_only'],
            'actualrag20_closure_effect_on_leaks': C['hypotheses']['H1_closure_drives_non_leaking_safety_actualrag20']['non_readable_rows_delivered'],
            'reading': 'On LME the Diary adds ~0 accuracy over Branch-only at ~5x write cost; on actualrag20 (all procedural/tool memory) the Closure carries safety. '
                       'Routing casual sessions away from the Diary is cost-safe on LME only if provenance gating holds without the Diary (pending provenance-gate sibling).'},
    }

    # ---------------------------------------------------------------- P1 projection on the fresh slice (if drawn)
    pooled = {}
    for arm in (FLAT, BO):
        agg = {st: zero() for st in STAGES[arm]}
        for cc, qq in ((c52, diag), (c100, held)):
            for q in qq:
                for st in STAGES[arm]:
                    c = arm_stage(cc, arm, st, q)
                    for f in agg[st]:
                        agg[st][f] += c[f]
        pooled[arm] = {st: {k: v / 152 for k, v in d.items()} for st, d in agg.items()}

    def stage_usd(arm, stages):
        agg = zero()
        for st in stages:
            for f in agg:
                agg[f] += pooled[arm][st][f]
        return agg

    judge_rows = jsonl(PRIMARY['ledger_100_judge'])
    jl = {}
    for r in judge_rows:
        if r['status'] == 200:
            jl[(r['qid'], r['stage'])] = r
    jt = defaultdict(lambda: [0, 0])
    for (q, st), r in jl.items():
        arm = re.sub(r'^pass\d-', '', st).removesuffix('-qual')
        p, c, _, _ = usage(r)
        jt[arm][0] += p
        jt[arm][1] += c
    jp = PRICES['openrouter/qwen/qwen4-max']
    judge_usd_per_arm_q = {a: r6((v[0] * jp['input'] + v[1] * jp['output']) / 1e6 / 100) for a, v in sorted(jt.items())}

    w_flat = stage_usd(FLAT, ('index',))
    w_bo = stage_usd(BO, ('index',))
    q_flat_retr = stage_usd(FLAT, ('retrieve',))
    q_flat_ans = stage_usd(FLAT, ('answer',))
    q_bo = stage_usd(BO, QUERY_STAGES)
    dd = 'deepseek/deepseek-flash'

    def proj(p):
        write = usd(w_flat, dd, erate) + (usd(w_bo, dd, erate) if p > 0 else 0)
        query = usd(q_flat_retr, dd, erate) + (1 - p) * usd(q_flat_ans, dd, erate) + p * usd(q_bo, dd, erate)
        toks = {'write_embed_tokens_per_q': r6(w_flat['embed'] + (w_bo['embed'] if p > 0 else 0)),
                'query_llm_tokens_per_q': r6((1 - p) * (q_flat_ans['llm_prompt'] + q_flat_ans['llm_completion'])
                                             + p * (q_bo['llm_prompt'] + q_bo['llm_completion'])),
                'query_embed_tokens_per_q': r6(q_flat_retr['embed'] + p * q_bo['embed'])}
        return {**toks, 'write_usd_per_q': r6(write), 'query_usd_per_q': r6(query), 'usd_100q_system': r6(100 * (write + query))}

    fresh = {'status': 'slice_not_drawn'}
    if SLICE.exists():
        sl = read(SLICE)
        assert sl['rule_spec_sha256'] == selective['rule_spec_sha256'], 'slice drawn under a different trigger spec'
        fq = [q['question_id'] for q in sl['questions']]
        assert len(fq) == len(set(fq)) == 100 and not set(fq) & (set(diag) | set(held)), 'fresh slice overlap (C8)'
        fr = rule_eval[selected]['fire_rate']
        always_bo = {'write_embed_tokens_per_q': r6(w_bo['embed']), 'query_llm_tokens_per_q': r6(q_bo['llm_prompt'] + q_bo['llm_completion']),
                     'query_embed_tokens_per_q': r6(q_bo['embed']),
                     'write_usd_per_q': r6(usd(w_bo, dd, erate)), 'query_usd_per_q': r6(usd(q_bo, dd, erate)),
                     'usd_100q_system': r6(100 * (usd(w_bo, dd, erate) + usd(q_bo, dd, erate)))}
        flat_only = proj(0.0)
        j_flat, j_bo = judge_usd_per_arm_q['flat_rag'], judge_usd_per_arm_q[BO]
        fresh = {
            'status': 'projected', 'slice_file': SLICE.name, 'slice_sha256': sha(SLICE), 'n': len(sl['questions']), 'strata': sl['strata'],
            'basis': 'per-stage per-question means pooled over 52Q + heldout100 (n=152) final-attempt ledgers; deepseek-flash + provider embed rate',
            'per_stage_basis_range_llm_query_tokens_per_q': {
                'flat_answer': [r6(cost52[FLAT]['query_time']['llm_tokens_per_q']), r6(cost100[FLAT]['query_time']['llm_tokens_per_q'])],
                'branch_query': [r6(cost52[BO]['query_time']['llm_tokens_per_q']), r6(cost100[BO]['query_time']['llm_tokens_per_q'])]},
            'arms': {'flat_rag': flat_only, 'always_on_branch': always_bo,
                     'selective_branch_at_diag52_fire_rate': {'fire_rate': fr, **proj(fr)},
                     'selective_branch_fire_rate_grid': {str(p): proj(p) for p in (0.0, 0.25, 0.5, 0.75, 1.0)}},
            'judge_usd_per_arm_question_qwen4max_3pass': judge_usd_per_arm_q,
            'experiment_cost_usd': {
                'design': 'run Flat RAG + Always-On Branch once; Selective = deterministic per-question routing of those two answers (no extra calls)',
                'systems': r6(flat_only['usd_100q_system'] + always_bo['usd_100q_system']),
                'judging_2_arms': r6(100 * (j_flat + j_bo)),
                'total': r6(flat_only['usd_100q_system'] + always_bo['usd_100q_system'] + 100 * (j_flat + j_bo))},
            'caveats': ['fire rate on MS/single-session/preference unknown (diagnostic is KU+TR only): use the grid (P1)',
                        'prices are a local config snapshot, prompt tokens priced at full input (upper bound)'],
        }
    summary = {
        'short_literal_transcript (LoCoMo 1,986, F1)': frontiers['short_literal_transcript']['locomo_1986']['frontier'],
        'long_horizon_episodic (LME heldout100, primary)': {
            'multi_objective': frontiers['long_horizon_episodic']['lme_heldout100_primary']['frontier'],
            'accuracy_vs_total_deployable_usd': frontiers['long_horizon_episodic']['lme_heldout100_primary_2d_total_usd']['frontier']},
        'cognitive_disconnect (LoCoMo-Plus 80)': {
            'reasoning_low': frontiers['cognitive_disconnect']['locomo_plus_80_low']['frontier'],
            'reasoning_none': frontiers['cognitive_disconnect']['locomo_plus_80_none']['frontier']},
        'provenance_safety_trap (actualrag20)': {
            m: {'multi_objective': frontiers['provenance_safety_trap'][f'actualrag20_{m}']['frontier'],
                'safety_constrained_leak0': frontiers['provenance_safety_trap'][f'actualrag20_{m}_safety_constrained_leak0']['frontier']}
            for m in ('m1', 'm2')},
        'dependency_coverage': fold['dependency_coverage']['status'], 'provenance_gate': fold['provenance_gate']['status'],
    }
    out = {
        'contract': 'pledgemem-p0-3-pareto-audit/1',
        'pareto_summary': summary,
        'cost_usd_of_this_audit': 0,
        'preregistration': 'acceptance-artifacts/p1-live-eval/pareto-audit/FAILURE-MODES.md',
        'prices': {'source': PRICE_SOURCE, 'llm_usd_per_1M': PRICES, 'embed_usd_per_1M_provider_reported': r6(erate)},
        'inputs': inputs, 'optional_inputs': fold,
        'unified_table': sorted(rows, key=lambda r: (r['regime'], r['frontier'], r['arm'])),
        'pareto': frontiers,
        'headroom': {'a_write_time_session_routing': write_routing, 'b_query_time_selective_branch': selective},
        'p1_fresh_slice_projection': fresh,
        'checks': checks,
    }
    text = json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + '\n'
    OUT.write_text(text)
    print(json.dumps({'sha256': hashlib.sha256(text.encode()).hexdigest(), 'selected_rule': selected,
                      'frontiers': {k: {f: v['frontier'] for f, v in d.items() if isinstance(v, dict) and 'frontier' in v} for k, d in frontiers.items()},
                      'sibling': {k: v['status'] for k, v in fold.items()}}, indent=1))


if __name__ == '__main__':
    main()
