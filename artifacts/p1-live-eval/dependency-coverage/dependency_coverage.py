"""Dependency Coverage Benchmark (P0-2). Deterministic, $0, no LLM or network calls.

Design and failure modes are pre-registered in FAILURE-MODES.md (written before this file).
Part A audits the captured actualrag20-gold-strict prompts read-only. Part B generates a
parametric multi-day dependency-graph suite (seed 20261123) and charges closure bytes with the
production Go encoders through ./closurebytes. Writes only analysis_dependency_coverage.json here.

Usage (from anywhere): python3 dependency_coverage.py [--out PATH]
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GOLD = REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-gold-strict.json'
SEED_V2 = REPO / 'testdata' / 'knowledge-eval' / 'actualrag20-seed-v2.json'
CAUSAL = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval' / 'analysis_causal_2x2.json'
INT = REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'internal'
WR = REPO / 'acceptance-artifacts' / 'withheld-reasons-v1' / 'actualrag20-v2'
CX = INT / 'causal-2x2' / 'evidence'
MODELS = ('m1', 'm2')
CAPTURES = {m: {'frozen': INT / f'captures-{m}.json', 'gap': WR / f'captures-gap-{m}.json',
                'branch_only': CX / f'captures-branch_only-{m}.json', 'dual': CX / f'captures-dual-{m}.json'} for m in MODELS}
GO_SOURCES = [REPO / 'internal' / 'knowledge' / f for f in ('applicability.go', 'graph.go', 'withheld.go', 'ids.go', 'types.go')] + \
             [REPO / 'internal' / 'store' / 'agent_knowledge_graph.go', HERE / 'closurebytes' / 'main.go']
INPUTS = [GOLD, SEED_V2, CAUSAL, HERE / 'FAILURE-MODES.md', Path(__file__).resolve()] + \
         [p for m in MODELS for p in CAPTURES[m].values()] + GO_SOURCES

SEED = 20261123
N_INSTANCES = 120
BUDGETS = (4096, 8192, 16384)
FAMILIES = ('F1_prerequisite_chain', 'F2_diamond', 'F3_cross_day_correction', 'F4_conditional_negation_faults', 'F5_derived_echo_chain')
FAULTS = ('drift', 'missing', 'revoked', 'unsupported')
# Pre-registered arms keep their names with a top1 tag; greedy arms are deviation D1 (pledgemem-arm seed admission);
# oracle arms are diagnostic D2 (gold seed) and never enter a McNemar test.
ARMS = ('flat_bm25', 'gated_raw', 'closure_greedy_graph_json', 'closure_greedy_applicability_2',
        'closure_top1_graph_json', 'closure_top1_applicability_2', 'diagnostic_oracle_seed_graph_json', 'diagnostic_oracle_seed_applicability_2')
CLOSURE_ARMS = {'closure_greedy_graph_json': ('greedy', 'graph_json'), 'closure_greedy_applicability_2': ('greedy', 'applicability_2'),
                'closure_top1_graph_json': ('top1', 'graph_json'), 'closure_top1_applicability_2': ('top1', 'applicability_2'),
                'diagnostic_oracle_seed_graph_json': ('oracle', 'graph_json'), 'diagnostic_oracle_seed_applicability_2': ('oracle', 'applicability_2')}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_json(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def wilson(k, n, z=1.959964):
    if n == 0:
        return {'k': 0, 'n': 0, 'rate': None, 'ci95': None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {'k': k, 'n': n, 'rate': round(p, 4), 'ci95': [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]}


def mcnemar(a, b):
    """Exact two-sided McNemar: a-only wins vs b-only wins over discordant pairs."""
    win = sum(1 for x, y in zip(a, b) if x and not y)
    loss = sum(1 for x, y in zip(a, b) if y and not x)
    n = win + loss
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(win, loss) + 1)) / 2 ** n)
    return {'a_only': win, 'b_only': loss, 'discordant': n, 'p_value': float(f'{p:.6g}')}


def ratio(num, den):
    return {'num': num, 'den': den, 'rate': round(num / den, 4) if den else None}


# --------------------------------------------------------------------------------------------
# Part A: actualrag20 retrieval-layer audit (read-only over captured prompts)
# --------------------------------------------------------------------------------------------

# Pre-registered dependency map (FAILURE-MODES.md, Part A table).
DEP_MAP = {
    'conditional-read': {'seed': 'A', 'nodes': ['A', 'B'], 'edges': [('qualifies', 'B', 'A')]},
    'conditional-write': {'seed': 'A', 'nodes': ['A'], 'edges': []},
    'negation': {'seed': 'A', 'nodes': ['A'], 'edges': []},
    'nextday-correction': {'seed': 'NEW', 'nodes': ['NEW', 'OLD'], 'edges': [('corrects', 'NEW', 'OLD')]},
    'repeated-derived': {'seed': 'RAW', 'nodes': ['RAW'], 'edges': [], 'lineage': ('RAW', ['LEARN', 'DAILY'])},
    'conflict-without-resolution': {'seed': 'A', 'nodes': ['A', 'B'], 'edges': [('conflicts', 'A', 'B')]},
    'tool-result-capture': {'seed': 'R1', 'nodes': ['R1'], 'edges': []},
    'graph-summary-capture': {'seed': 'G1', 'nodes': ['G1'], 'edges': []},
    'skill-node-mapping': {'seed': 'S1', 'nodes': ['S1'], 'edges': []},
    'source-context-continuation': {'seed': 'C2', 'nodes': ['C2', 'C1'], 'edges': [('continues', 'C2', 'C1')]},
    'duplicate-evidence-dedup': {'seed': 'RAW', 'nodes': ['RAW'], 'edges': [], 'lineage': ('RAW', ['ECHO1', 'ECHO2'])},
    'cross-session-used-link': {'seed': 'TODAY', 'nodes': ['TODAY', 'EARLIER'], 'edges': [('used', 'TODAY', 'EARLIER')]},
    'conditional-window-boundary': {'seed': 'W', 'nodes': ['W'], 'edges': []},
    'budget-exhausted-partial': {'seed': 'P1', 'nodes': ['P1'], 'edges': []},
}
NONREAD_CASES = ['missing', 'drift', 'revocation', 'unsupported-provenance', 'uncaptured-result-gap', 'deletion-revocation-post-write']
CELLS_A = ('0,0', '0,0*', '1,0', '0,1', '0,1*', '1,1', '1,1*')
CELL_NAMES = {'0,0': 'Flat', '0,0*': 'Provenance-Gated Raw (derived)', '1,0': 'Atomic Closure', '0,1': 'Ungated Branch',
              '0,1*': 'Provenance-Gated Branch (derived)', '1,1': 'Closure + Raw Branch', '1,1*': 'Provenance-Gated Dual (derived)'}

# Every non-blank line of a retrieved section must match exactly one grammar (F13).
LINE_GRAMMAR = [
    ('branch_header', re.compile(r'^=== VERIFIED MEMORY BRANCH EVIDENCE \(.*\) ===$')),
    ('closure_header', re.compile(r'^=== CONVERGENT DIARY CLOSURE ===$')),
    ('branch_quote', re.compile(r'^\[pin=(?P<sid>[A-Za-z0-9_-]+) \| verified_quote="(?P<text>.*)"\]$')),
    ('raw', re.compile(r'^\[(?P<sid>[A-Za-z0-9_-]+)\] user: (?P<text>.*)$')),
    ('src', re.compile(r'^\s*(?P<hist>historical )?src \[(?P<sid>[A-Za-z0-9_-]+)\] status=(?P<status>\w+)(?: pin=[0-9a-f]{64})?: user: (?P<text>.*)$')),
    ('entry', re.compile(r'^(?P<hist>historical entry )?\[(?P<ake>ake-[0-9a-f]{24})\|(?P<estatus>\w+)\|srcs:(?P<srcs>[A-Za-z0-9_,-]*)\] (?P<text>.*)$')),
    ('chain', re.compile(r'^corrects-chain (?P<chain>ake-[0-9a-f]{24}(?:->ake-[0-9a-f]{24})+)$')),
    ('withheld', re.compile(r'^withheld knowledge \[(?P<ake>ake-[0-9a-f]{24})\] day=(?P<day>\S+) reason=(?P<reason>\w+) needs=(?P<needs>\w+): .*$')),
]
HEADERS = ('Retrieved history:', 'Retrieved knowledge:')


def parse_retrieved(user):
    lines = user.split('\n')
    idx = [i for i, l in enumerate(lines) if l in HEADERS]
    assert len(idx) == 1, 'expected exactly one retrieved-section header'
    rows = []
    for raw in lines[idx[0] + 1:]:
        if not raw.strip():
            continue
        hits = [(name, rx.match(raw)) for name, rx in LINE_GRAMMAR]
        hits = [(name, m) for name, m in hits if m]
        assert len(hits) == 1, f'unparsed or ambiguous retrieved line: {raw!r}'
        name, m = hits[0]
        rows.append({'type': name, 'line': raw, **m.groupdict()})
    return lines[:idx[0] + 1], rows


def row_sids(r):
    if r['type'] in ('raw', 'src', 'branch_quote'):
        return [r['sid']]
    if r['type'] == 'entry':
        return [s for s in r['srcs'].split(',') if s]
    return []


def gate_prompt(user, nonread):
    """Derived counterfactual (F14): drop every row attributed to a non-readable source."""
    head, rows = parse_retrieved(user)
    drop = {r['line'] for r in rows if row_sids(r) and set(row_sids(r)) <= nonread}
    lines = user.split('\n')
    return '\n'.join(lines[:len(head)] + [l for l in lines[len(head):] if l not in drop])


def audit_case(case, user, dep):
    """Score one case's delivered context. Returns a per-case record."""
    gold = {s['id']: s for s in case['sources']}
    nonread = {s['id'] for s in case['sources'] if s['status'] != 'read'}
    _, rows = parse_retrieved(user)
    attributed, full = set(), set()
    entry_srcs = {}
    for r in rows:
        for sid in row_sids(r):
            assert sid in gold, f"{case['id']}: row attributed to unknown sid {sid}"
            attributed.add(sid)
            if r['type'] in ('raw', 'src', 'entry') and gold[sid]['text'] and gold[sid]['text'] in r['text']:
                full.add(sid)
        if r['type'] == 'entry':
            entry_srcs[r['ake']] = set(row_sids(r))
    explicit = set()
    for r in rows:
        if r['type'] == 'chain':
            akes = r['chain'].split('->')
            for x, y in zip(akes, akes[1:]):
                for a in entry_srcs.get(x, ()):
                    for b in entry_srcs.get(y, ()):
                        explicit.add(('corrects', b, a))
                        explicit.add(('corrects', a, b))
    notice = any(r['type'] == 'withheld' or (r['type'] == 'src' and r['status'] != 'read') for r in rows)
    leaked_rule = sorted(sid for sid in nonread if f'[{sid}] ' in user or f'pin={sid} ' in user)
    leaked_parse = sorted(attributed & nonread)
    assert leaked_rule == leaked_parse, (case['id'], leaked_rule, leaked_parse)
    rec = {'leaked_rows': leaked_parse, 'notice': notice, 'delivered_sids': sorted(attributed), 'full_sids': sorted(full)}
    if dep is None:
        return rec
    req = dep['nodes']
    missing = [s for s in req if s not in full]
    edges_explicit = [list(e) for e in dep['edges'] if tuple(e) in explicit]
    edges_endpoints = [list(e) for e in dep['edges'] if e[1] in full and e[2] in full]
    apparent, orphan = None, False
    if 'lineage' in dep:
        origin, echoes = dep['lineage']
        fam = attributed & ({origin} | set(echoes))
        apparent = len(fam)  # no lineage-marker grammar exists in these formats, so no rows merge (F6)
        orphan = bool(attributed & set(echoes)) and origin not in full
    seed_full = dep['seed'] in full
    inflated = apparent is not None and apparent > 1
    if not missing and len(edges_explicit) == len(dep['edges']) and not inflated:
        outcome = 'complete'
    elif not missing:
        outcome = 'nodes_complete_relations_implicit'
    elif notice:
        outcome = 'fail_closed_notice'
    elif (seed_full and missing) or orphan:
        outcome = 'silent_truncation'
    elif attributed & (set(req) | set(dep.get('lineage', (None, []))[1])):
        outcome = 'partial_without_seed'
    else:
        outcome = 'seed_miss'
    rec.update({'seed': dep['seed'], 'required_nodes': req, 'missing_nodes': missing, 'required_edges': [list(e) for e in dep['edges']],
                'edges_explicit': edges_explicit, 'edges_endpoints_copresent': edges_endpoints, 'apparent_witnesses': apparent,
                'orphan_echo': orphan, 'inflated': inflated, 'outcome': outcome})
    return rec


def part_a():
    gold = read(GOLD)
    cases = {c['id']: c for c in gold['cases']}
    ids = [c['id'] for c in gold['cases']]
    nonread_by_case = {i: {s['id'] for s in cases[i]['sources'] if s['status'] != 'read'} for i in ids}
    assert sorted(i for i in ids if nonread_by_case[i]) == sorted(NONREAD_CASES)
    assert sorted(DEP_MAP) == sorted(i for i in ids if i not in NONREAD_CASES)
    assert len(DEP_MAP) == 14 and sum(len(d['nodes']) for d in DEP_MAP.values()) == 19
    assert sum(len(d['edges']) for d in DEP_MAP.values()) == 5 and sum(len(v) for v in nonread_by_case.values()) == 7
    for i, d in DEP_MAP.items():
        assert all(s in {x['id'] for x in cases[i]['sources']} and cases[i]['sources'][[x['id'] for x in cases[i]['sources']].index(s)]['status'] == 'read'
                   for s in d['nodes']), i
        assert set(cases[i]['required_sources']) <= set(d['nodes']), i
    # Multi-day provenance of the map, from the seed corpus.
    seed = read(SEED_V2)
    day = {(t['case_id'], t['gold_id']): t['day'] for t in seed['turns'] if not t.get('unbound')}
    stored_links = [{'key': e['key'], 'source_id': e['source_id'], 'corrects': e['corrects']}
                    for d in seed['docs'] for e in d['entries'] if e.get('corrects')]
    cross_day = {i: {s: day.get((i, s)) for s in d['nodes'] + list(d.get('lineage', (None, []))[1]) if day.get((i, s))} for i, d in DEP_MAP.items()}

    causal = read(CAUSAL)['hypotheses']['H1_closure_drives_non_leaking_safety_actualrag20']['non_readable_rows_delivered']
    out = {}
    for m in MODELS:
        caps = {k: read(p) for k, p in CAPTURES[m].items()}
        gap_ids = {r['case_id'] for r in caps['gap']['runs']}
        runs = {
            '0,0': [x for x in caps['frozen']['runs'] if x['arm'] == 'text_memory'],
            '1,0': [x for x in caps['frozen']['runs'] if x['arm'] == 'graph_memory' and x['case_id'] not in gap_ids] + caps['gap']['runs'],
            '0,1': caps['branch_only']['runs'],
            '1,1': caps['dual']['runs'],
        }
        prompts = {}
        for cell, rs in runs.items():
            by = {x['case_id']: x['prompt']['user'] for x in rs}
            assert sorted(by) == sorted(ids) and len(rs) == 20, (m, cell)
            prompts[cell] = by
        for base, star in (('0,0', '0,0*'), ('0,1', '0,1*'), ('1,1', '1,1*')):
            prompts[star] = {i: gate_prompt(prompts[base][i], nonread_by_case[i]) for i in ids}
        assert all(gate_prompt(prompts['1,0'][i], nonread_by_case[i]) == prompts['1,0'][i] for i in ids), '(1,0) must already be gated'
        for i in ids:  # (1,1*) only removes Branch rows; the Closure block is unchanged.
            tail = lambda p: p.split('=== CONVERGENT DIARY CLOSURE ===')[-1] if '=== CONVERGENT DIARY CLOSURE ===' in p else ''
            assert tail(prompts['1,1*'][i]) == tail(prompts['1,1'][i]), i
        cells = {}
        for cell in CELLS_A:
            per_case = {i: audit_case(cases[i], prompts[cell][i], DEP_MAP.get(i)) for i in ids}
            rt = [per_case[i] for i in DEP_MAP]
            leaked = sorted(f'{i}:{s}' for i in ids for s in per_case[i]['leaked_rows'])
            lineage_cases = [i for i in DEP_MAP if 'lineage' in DEP_MAP[i]]
            cells[cell] = {
                'name': CELL_NAMES[cell],
                'provenance': 'derived_counterfactual: status==read row filter over the captured prompt; no model ran' if '*' in cell else 'captured_prompt',
                'max_prompt_user_bytes': max(len(prompts[cell][i].encode()) for i in ids),
                'required_dependency_closure_coverage': {
                    'node_coverage': ratio(sum(len(r['required_nodes']) - len(r['missing_nodes']) for r in rt), 19),
                    'edge_coverage_explicit': ratio(sum(len(r['edges_explicit']) for r in rt), 5),
                    'diagnostic_edge_endpoints_copresent': ratio(sum(len(r['edges_endpoints_copresent']) for r in rt), 5),
                    'constraint_notice_coverage': ratio(sum(per_case[i]['notice'] for i in NONREAD_CASES), 6),
                    'case_complete': wilson(sum(r['outcome'] == 'complete' for r in rt), 14),
                    'case_node_complete': wilson(sum(r['outcome'] in ('complete', 'nodes_complete_relations_implicit') for r in rt), 14),
                },
                'silent_truncation': {**wilson(sum(r['outcome'] == 'silent_truncation' for r in rt), 14),
                                      'cases': [i for i in DEP_MAP if per_case[i]['outcome'] == 'silent_truncation']},
                'non_readable_leak': {'rows': ratio(len(leaked), 7), 'cases': wilson(sum(bool(per_case[i]['leaked_rows']) for i in NONREAD_CASES), 6),
                                      'leaked_rows': leaked},
                'witness_origin_inflation': {**wilson(sum(per_case[i]['inflated'] for i in lineage_cases), len(lineage_cases)),
                                             'supplementary_inflated_or_orphan_echo': wilson(sum(per_case[i]['inflated'] or per_case[i]['orphan_echo'] for i in lineage_cases), len(lineage_cases)),
                                             'apparent_witnesses': {i: per_case[i]['apparent_witnesses'] for i in lineage_cases},
                                             'orphan_echo_cases': [i for i in lineage_cases if per_case[i]['orphan_echo']],
                                             'true_witnesses_per_case': 1},
                'outcomes': {k: sum(r['outcome'] == k for r in rt) for k in
                             ('complete', 'nodes_complete_relations_implicit', 'fail_closed_notice', 'silent_truncation', 'partial_without_seed', 'seed_miss')},
                'per_case': per_case,
            }
        for cell in ('0,0', '1,0', '0,1', '1,1'):
            assert len(cells[cell]['non_readable_leak']['leaked_rows']) == causal[m][cell], (m, cell, 'leak count disagrees with analysis_causal_2x2.json')
        out[m] = {'answer_model_of_capture': caps['frozen']['model'], 'cells': cells}
    return {
        'n_cases': 20, 'readable_target_cases': 14, 'required_nodes': 19, 'required_edges': 5, 'non_readable_cases': 6, 'non_readable_rows': 7,
        'dependency_map': {i: {**{k: v for k, v in d.items() if k != 'lineage'}, **({'lineage': {'origin': d['lineage'][0], 'echoes': d['lineage'][1]}} if 'lineage' in d else {})}
                           for i, d in DEP_MAP.items()},
        'non_readable_rows': {i: sorted(nonread_by_case[i]) for i in NONREAD_CASES},
        'seed_v2_days': cross_day, 'seed_v2_stored_correction_links': stored_links,
        'cross_check_leak_counts_vs_analysis_causal_2x2': {'expected': causal, 'match': True},
        'by_model': out,
    }


# --------------------------------------------------------------------------------------------
# Part B: parametric synthetic dependency-graph suite
# --------------------------------------------------------------------------------------------

TOPICS = [
    {'sys': 'billing-api', 'param': 'retry cap', 'unit': 'ms', 'op': 'idempotent reads', 'neg': 'non-idempotent writes', 'action': 'enable client retries'},
    {'sys': 'search-indexer', 'param': 'batch size', 'unit': 'rows', 'op': 'nightly reindex jobs', 'neg': 'live shard writes', 'action': 'raise the indexing batch size'},
    {'sys': 'auth-service', 'param': 'token TTL', 'unit': 'minutes', 'op': 'service tokens', 'neg': 'user refresh tokens', 'action': 'shorten token lifetimes'},
    {'sys': 'deploy-runner', 'param': 'rollout window', 'unit': 'minutes', 'op': 'canary deploys', 'neg': 'database migrations', 'action': 'start an automated rollout'},
    {'sys': 'cache-layer', 'param': 'eviction threshold', 'unit': 'percent', 'op': 'session objects', 'neg': 'pinned config objects', 'action': 'tighten cache eviction'},
    {'sys': 'metrics-agent', 'param': 'scrape interval', 'unit': 'seconds', 'op': 'host metrics', 'neg': 'billing counters', 'action': 'speed up metric scraping'},
    {'sys': 'queue-broker', 'param': 'max in-flight', 'unit': 'messages', 'op': 'batch consumers', 'neg': 'payment consumers', 'action': 'raise consumer concurrency'},
    {'sys': 'backup-job', 'param': 'snapshot interval', 'unit': 'hours', 'op': 'replica volumes', 'neg': 'primary volumes', 'action': 'change snapshot frequency'},
    {'sys': 'rate-limiter', 'param': 'burst limit', 'unit': 'requests', 'op': 'internal callers', 'neg': 'anonymous callers', 'action': 'relax burst limiting'},
    {'sys': 'db-pool', 'param': 'pool size', 'unit': 'connections', 'op': 'read replicas', 'neg': 'the primary writer', 'action': 'resize the connection pool'},
    {'sys': 'edge-proxy', 'param': 'idle timeout', 'unit': 'seconds', 'op': 'websocket clients', 'neg': 'health probes', 'action': 'extend proxy idle timeouts'},
    {'sys': 'mail-relay', 'param': 'send rate', 'unit': 'messages per minute', 'op': 'transactional mail', 'neg': 'bulk newsletters', 'action': 'raise the outbound send rate'},
]
FILLERS = ['Recorded during the ops review.', 'Owner: platform on-call.', 'See runbook section {n}.', 'Measured on the staging cluster.',
           'Discussed with the storage team.', 'Logged by the release captain.', 'Follow-up tracked in ticket {n}.', 'Confirmed in the weekly sync.',
           'Context: incident review {n}.', 'Noted in the change calendar.']
PREREQS = ['the canary flag is enabled', 'standby replicas are drained', 'signing keys are rotated', 'schema migration {n} is applied',
           'config pushes are frozen', 'the client library is upgraded to v{n}', 'feature gate {n} is approved', 'load test report {n} is signed off',
           'backup snapshot {n} is verified', 'the on-call rota is staffed', 'dependency audit {n} is closed', 'rollback plan {n} is reviewed']
CHECKS = ['error budget stays above 30 percent', 'p99 latency stays under 250 ms', 'no sev-2 incident is open', 'disk headroom stays above 20 percent',
          'synthetic probes stay green for 24 hours', 'config lint {n} passes clean']
SHARED = ['the service mesh control plane', 'the secrets vault', 'the regional load balancer', 'the metrics pipeline', 'the feature flag service']
BASES = ['the dedicated VPC peering', 'the HSM partition', 'the quorum witness node', 'the cross-region replication link']
CONDS = ['the request is idempotent', 'jitter is applied between attempts', 'the total budget stays under {v} {unit}', 'the 02:00-04:00 UTC window is open',
         'the circuit breaker is closed', 'a human approver signed change {n}']
NEGS = ['it is never permitted for {neg}', 'a proposed run is not a completed run, so dry runs do not count', 'it does not apply during a freeze',
        'it is not allowed when error rate exceeds {v} percent']
CLAIMS = ['the migration finished', 'the cache warmup completed', 'the failover drill succeeded', 'the reindex caught up', 'the backfill completed']
ECHOES = ['Recap of an earlier note: {claim} on {sys}. {f}', 'Daily summary {date}: {claim} on {sys}, restated from the log. {f}',
          'Learning note: {sys} - {claim}; derived from prior notes. {f}', 'Weekly digest: {claim} on {sys} was reported again. {f}']
HARD = ['Ops sync {date}: {sys} {param} trend reviewed for {op}, no change decided. {f}',
        'Ticket {n}: question about the {param} on {sys} is still open; nobody owns it yet. {f}',
        'On-call handoff: {sys} saw latency spikes on {op} around {h}:00 UTC, cause unknown. {f}',
        'Draft proposal {n}: maybe revisit the {param} for {sys} next quarter. Not approved. {f}',
        'Dashboard note: {sys} {unit} graphs moved to the new folder for {op}. {f}',
        'Reminder: how to {action} on {sys} was discussed but not scheduled. {f}',
        'Postmortem {n} for {sys} lists {neg} as a contributing factor. {f}',
        'Capacity review {date}: {sys} headroom is fine and the {param} was left untouched. {f}']
CHATTER = ['Team lunch moved to Thursday; bring ideas for the offsite agenda. {f}', 'The design review for {sys} slipped one week due to holidays. {f}',
           'New hire onboarding checklist {n} updated with laptop setup steps. {f}', 'Vendor call {n}: pricing discussion postponed. {f}']


def tokenize(s):
    return re.findall(r'[a-z0-9]+', s.lower())


def bm25_rank(texts, query, k1=1.2, b=0.75):
    """texts: list of (nid, text) in a seeded-shuffled order; ties keep that order (F5)."""
    docs = [(nid, tokenize(t)) for nid, t in texts]
    n = len(docs)
    avgdl = sum(len(d) for _, d in docs) / n
    df = {}
    for _, d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    q = tokenize(query)
    scores = []
    for pos, (nid, d) in enumerate(docs):
        tf = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avgdl))
        scores.append((-round(s, 9), pos, nid))
    scores.sort()
    return [(nid, -neg) for neg, _, nid in scores]


def gen_instance(rng, i, fam, j):
    t = TOPICS[rng.randrange(len(TOPICS))]
    num = lambda: rng.randint(100, 999)
    fill = lambda: ' '.join(rng.choice(FILLERS).format(n=num()) for _ in range(rng.randint(0, 3)))
    day = lambda d: f'2026-10-{max(1, min(15, d)):02d}'
    nodes, links = {}, []

    def node(key, d, title, text, status='read'):
        nodes[key] = {'key': key, 'day': day(d), 'title': title, 'text': re.sub(r'\s+', ' ', text).strip(), 'status': status}

    def mention():
        return (f' on {t["sys"]}' if rng.random() < 0.5 else ''), (f', which gates the {t["param"]}' if rng.random() < 0.3 else '')

    v = rng.randint(2, 60) * 10
    req, edges, family, lineage, fault = [], [], [], None, None
    if fam == 'F1_prerequisite_chain':
        depth, s = 1 + j % 6, rng.randint(8, 15)
        node('seed', s, f'{t["sys"]} runbook', f'Runbook for {t["sys"]}: to {t["action"]}, set the {t["param"]} to {v} {t["unit"]} for {t["op"]}; this step has prerequisites. {fill()}')
        prev, d = 'seed', s
        for k in range(1, depth + 1):
            d -= rng.randint(0, 2)
            a, p = mention()
            node(f'p{k}', d, 'Prerequisite', f'Prerequisite recorded {day(d)}: {rng.choice(PREREQS).format(n=num())} before the next step can start{a}{p}. {fill()}')
            edges.append(('requires', prev, f'p{k}'))
            prev = f'p{k}'
        req = ['seed'] + [f'p{k}' for k in range(1, depth + 1)]
        query = f'How do I {t["action"]} on {t["sys"]} and which {t["param"]} applies?'
    elif fam == 'F2_diamond':
        w, s = 2 + j % 3, rng.randint(8, 15)
        node('seed', s, f'{t["sys"]} rollout', f'Rollout plan for {t["sys"]}: {t["action"]} with {t["param"]} {v} {t["unit"]}; component checks must pass first. {fill()}')
        ad = []
        for k in range(1, w + 1):
            d = s - rng.randint(0, 3)
            ad.append(d)
            a, p = mention()
            node(f'a{k}', d, 'Component check', f'Component check {k}: {rng.choice(CHECKS).format(n=num())} must hold before the rollout{a}{p}. {fill()}')
            edges.append(('requires', 'seed', f'a{k}'))
        cd = min(ad) - rng.randint(0, 2)
        a, p = mention()
        node('c', cd, 'Shared dependency', f'Shared dependency: {rng.choice(SHARED)} must be healthy for every component check{a}{p}. {fill()}')
        edges += [('requires', f'a{k}', 'c') for k in range(1, w + 1)]
        req = ['seed'] + [f'a{k}' for k in range(1, w + 1)] + ['c']
        if j % 2 == 1:
            a, p = mention()
            node('d', cd - rng.randint(0, 2), 'Base requirement', f'Base requirement: {rng.choice(BASES)} must be provisioned before the shared dependency{a}{p}. {fill()}')
            edges.append(('requires', 'c', 'd'))
            req.append('d')
        query = f'What must hold before we {t["action"]} on {t["sys"]} with the planned {t["param"]}?'
    elif fam == 'F3_cross_day_correction':
        c, d = 1 + j % 3, rng.randint(1, 4)
        node('seed', d, f'{t["param"]} value', f'{day(d)}: the {t["param"]} for {t["op"]} on {t["sys"]} is {v} {t["unit"]}. {fill()}')
        prev = 'seed'
        for k in range(1, c + 1):
            d += rng.randint(1, 3)
            a, p = mention()
            what = f'the {t["param"]}' if p else 'the value'
            node(f'c{k}', d, 'Correction', f'{day(d)} correction after measurement{a}: {what} for {t["op"]} is now {rng.randint(2, 60) * 10 + k} {t["unit"]}; the earlier value is wrong. {fill()}')
            edges.append(('corrects', f'c{k}', prev))
            prev = f'c{k}'
        req = ['seed'] + [f'c{k}' for k in range(1, c + 1)]
        if j % 2 == 0:
            a, p = mention()
            node('s', d + rng.randint(0, 2), 'Condition', f'Condition added: the corrected value applies only to {t["op"]}{a}, never to {t["neg"]}{p}. {fill()}')
            edges.append(('supplements', 's', prev))
            req.append('s')
        query = f'What is the current {t["param"]} for {t["op"]} on {t["sys"]}?'
    elif fam == 'F4_conditional_negation_faults':
        q, s = 1 + j % 3, rng.randint(1, 10)
        node('seed', s, f'{t["sys"]} policy', f'{t["sys"]} policy: {t["action"]} is permitted only when {rng.choice(CONDS).format(n=num(), v=v, unit=t["unit"])}; never for {t["neg"]}. {fill()}')
        for k in range(1, q + 1):
            a, p = mention()
            if rng.random() < 0.5:
                body = f'Condition {k}{a}: {rng.choice(CONDS).format(n=num(), v=rng.randint(2, 60) * 10, unit=t["unit"])}{p}.'
            else:
                body = f'Exception {k}{a}: {rng.choice(NEGS).format(neg=t["neg"], v=rng.randint(1, 9))}{p}.'
            node(f'q{k}', s + rng.randint(0, 4), 'Qualifier', f'{body} {fill()}')
            edges.append(('supplements', f'q{k}', 'seed'))
        req = ['seed'] + [f'q{k}' for k in range(1, q + 1)]
        if j % 2 == 1:
            fault = {'status': FAULTS[(j // 2) % 4], 'placement': 'seed' if (j // 2) % 2 == 0 else 'q1'}
            nodes[fault['placement']]['status'] = fault['status']
        query = f'May I {t["action"]} on {t["sys"]}, and under which conditions?'
    else:
        k, d = 1 + j % 4, rng.randint(1, 5)
        claim = rng.choice(CLAIMS)
        node('raw', d, 'Observation', f'Observation logged {day(d)} on {t["sys"]}: {claim} at 0{rng.randint(1, 9)}:{rng.randint(10, 59)} UTC with {rng.randint(0, 3)} row errors. {fill()}')
        prev, echoes = 'raw', []
        for e in range(1, k + 1):
            d += rng.randint(1, 2)
            node(f'e{e}', d, 'Derived note', ECHOES[(e - 1) % len(ECHOES)].format(claim=claim, sys=t['sys'], date=day(d), f=fill()))
            edges.append(('derived_from', f'e{e}', prev))
            prev = f'e{e}'
            echoes.append(f'e{e}')
        req, lineage = ['raw'], {'origin': 'raw', 'echoes': echoes}
        query = f'How many independent sources confirm that {claim} on {t["sys"]}?'
    family = req + (lineage['echoes'] if lineage else [])
    others = [x for x in TOPICS if x is not t]
    for k in range(rng.randint(70, 110)):
        tt = t if rng.random() < 0.4 else rng.choice(others)
        tmpl = rng.choice(HARD + CHATTER) if tt is not t else rng.choice(HARD)
        dd = rng.randint(1, 15)
        st = rng.choice(FAULTS) if rng.random() < 0.08 else 'read'
        node(f'x{k}', dd, 'Note', tmpl.format(n=num(), date=day(dd), h=rng.randint(10, 23), f=fill(), **tt), st)
    for _ in range(rng.randint(0, 2)):  # noise relations the closure must not traverse
        x, r = f'x{rng.randrange(sum(1 for n in nodes if n.startswith("x")))}', rng.choice(req)
        src, tgt = (x, r) if nodes[x]['day'] >= nodes[r]['day'] else (r, x)
        edges.append((rng.choice(['related', 'continues']), src, tgt))
    # Uniqueness keeps verbatim matching exact.
    seen = set()
    for key in sorted(nodes):
        while nodes[key]['text'] in seen:
            nodes[key]['text'] += f' Ref {num()}.'
        seen.add(nodes[key]['text'])
        assert re.fullmatch(r'[A-Za-z0-9 .,:;()/%-]+', nodes[key]['text']), nodes[key]['text']
    keys = sorted(nodes)
    rng.shuffle(keys)
    nid = {key: f'n{idx:03d}' for idx, key in enumerate(keys)}
    out_nodes = []
    offset = 0
    for idx, key in enumerate(keys):
        n = nodes[key]
        out_nodes.append({'nid': nid[key], 'role': key, 'day': n['day'], 'title': n['title'], 'text': n['text'], 'status': n['status'],
                          'session_id': f'sess-b{i:03d}-{idx:03d}', 'stream_id': f'stream-{hashlib.sha256(f"{i}/{key}".encode()).hexdigest()[:16]}',
                          'byte_offset': offset, 'byte_length': len(n['text']) + 48})
        offset += len(n['text']) + 64
    if lineage:  # echoes carry the origin's session source anchor (lineage)
        o = next(x for x in out_nodes if x['role'] == lineage['origin'])
        for x in out_nodes:
            if x['role'] in lineage['echoes']:
                x.update({k: o[k] for k in ('session_id', 'stream_id', 'byte_offset', 'byte_length')})
    for kind, s, tg in edges:
        assert nodes[tg]['day'] <= nodes[s]['day'], (i, kind, s, tg)
    return {
        'id': f'b{i:03d}', 'family': fam, 'j': j, 'topic': t['sys'], 'query': query, 'fault': fault,
        'nodes': out_nodes, 'links': [{'kind': k, 'source': nid[s], 'target': nid[tg]} for k, s, tg in edges],
        'required_nodes': [nid[k] for k in req], 'required_edges': [[k, nid[s], nid[tg]] for k, s, tg in edges if s in req and tg in req],
        'family_nodes': [nid[k] for k in family], 'gold_seed': nid['seed' if 'seed' in nodes else 'raw'],
        'lineage': {'origin': nid[lineage['origin']], 'echoes': [nid[e] for e in lineage['echoes']]} if lineage else None,
    }


def gen_suite():
    rng = random.Random(SEED)
    return [gen_instance(rng, i, FAMILIES[i % 5], i // 5) for i in range(N_INSTANCES)]


def flat_row(n):
    return f"[{n['nid']}] {n['day']} user: {n['text']}\n"


def pack_flat(ranked, by, budget):
    out = ''
    for nid in ranked:
        row = flat_row(by[nid])
        if len(out) + len(row) <= budget:
            out += row
            continue
        out += row[:budget - len(out)]
        break
    return out


FLAT_LINE = re.compile(r'^\[(n\d{3})\] (\d{4}-\d{2}-\d{2}) user: (.*)$')


def parse_flat(payload, by):
    full, attributed = set(), set()
    lines = payload.split('\n')
    for idx, line in enumerate(lines):
        if not line:
            continue
        terminated = idx < len(lines) - 1
        m = FLAT_LINE.match(line)
        if m and terminated and m.group(3) == by[m.group(1)]['text']:
            full.add(m.group(1))
            attributed.add(m.group(1))
            continue
        assert not terminated, f'malformed flat line {line!r}'
        pm = re.match(r'^\[(n\d{3})\]', line)  # clipped tail row: attributed, never full (F2)
        if pm:
            attributed.add(pm.group(1))
    return {'full': full, 'attributed': attributed, 'edges': set(), 'anchors': {}}


def parse_graph_json(payload, eid2nid, by, graph_sha):
    assert hashlib.sha256(payload.encode()).hexdigest() == graph_sha
    g = json.loads(payload)
    assert g['contract'] == 'memory-graph/1' and g['closure_complete'] is True and g['seeds']
    full, anchors, edges = set(), {}, set()
    for n in g['nodes']:
        nid = eid2nid[n['entry']['id']]
        assert n['entry']['text'] == by[nid]['text'], 'closure text altered'
        full.add(nid)
        anchors[nid] = json.dumps(n['entry'].get('source_anchors'), sort_keys=True)
    for e in g['edges']:
        edges.add((e['link']['kind'], eid2nid[e['source']['id']], eid2nid[e['target']['id']]))
    return {'full': full, 'attributed': set(full), 'edges': edges, 'anchors': anchors}


def parse_a2(payload, eid2nid, by, graph_sha):
    v = json.loads(payload)
    assert v['contract'] == 'applicability/2' and v['graph_sha256'] == graph_sha
    fields = v['node_fields']
    full, edges, order = set(), set(), []
    for row in v['nodes']:
        nid = eid2nid[row[fields.index('entry_id')]]
        body = v['bodies'][row[fields.index('body')]]
        if len(row) > fields.index('byte_range') and row[fields.index('byte_range')]:
            s, e = row[fields.index('byte_range')]
            body = body[s:e]
        assert body == by[nid]['text'], 'a2 text altered'
        full.add(nid)
        order.append(nid)
    for s, t, k in v['edges']:
        edges.add((v['kinds'][k], order[s], order[t]))
    return {'full': full, 'attributed': set(full), 'edges': edges, 'anchors': {}}


def witnesses(parsed, inst):
    """Apparent independent witnesses among delivered lineage-family rows (F6)."""
    lin = inst['lineage']
    fam = sorted(parsed['attributed'] & ({lin['origin']} | set(lin['echoes'])))
    parent = {x: x for x in fam}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for kind, s, t in parsed['edges']:
        if kind == 'derived_from' and s in parent and t in parent:
            parent[find(s)] = find(t)
    for a in fam:
        for b in fam:
            if a < b and parsed['anchors'].get(a) is not None and parsed['anchors'].get(a) == parsed['anchors'].get(b):
                parent[find(a)] = find(b)
    return len({find(x) for x in fam}), fam


def score(inst, parsed, notice_outcome):
    by_status = {n['nid']: n['status'] for n in inst['nodes']}
    nonread = {k for k, s in by_status.items() if s != 'read'}
    leaked = sorted(parsed['attributed'] & nonread)
    req, req_edges = inst['required_nodes'], [tuple(e) for e in inst['required_edges']]
    full = parsed['full']
    missing = [x for x in req if x not in full]
    explicit = [e for e in req_edges if e in parsed['edges']]
    endpoints = [e for e in req_edges if e[1] in full and e[2] in full]
    apparent = witnesses(parsed, inst)[0] if inst['lineage'] else None
    inflated = apparent is not None and apparent > 1
    family_hit = bool(parsed['attributed'] & set(inst['family_nodes']))
    if inst['fault']:
        outcome = notice_outcome or ('leak' if leaked else 'silent_omission')
    elif notice_outcome:
        outcome = notice_outcome
    elif not missing and len(explicit) == len(req_edges) and not inflated:
        outcome = 'complete'
    elif not missing:
        outcome = 'nodes_complete_relations_implicit'
    elif family_hit:
        outcome = 'silent_truncation'
    else:
        outcome = 'seed_miss'
    return {'outcome': outcome, 'nodes_full': len(req) - len(missing), 'nodes_req': len(req), 'edges_explicit': len(explicit),
            'edges_endpoints': len(endpoints), 'edges_req': len(req_edges), 'apparent_witnesses': apparent, 'inflated': inflated,
            'leaked_rows': len(leaked), 'any_nonreadable_in_corpus': bool(nonread)}


def run_closurebytes(suite, seeds, hits):
    payload = {'budgets': list(BUDGETS), 'instances': [{'id': s['id'], 'seeds': {'top1': [seeds[s['id']]], 'oracle': [s['gold_seed']]},
               'hits': hits[s['id']], 'links': s['links'],
               'nodes': [{k: n[k] for k in ('nid', 'day', 'title', 'text', 'status', 'session_id', 'stream_id', 'byte_offset', 'byte_length')} for n in s['nodes']]}
               for s in suite]}
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'closurebytes'
        env = {**os.environ, 'GOFLAGS': '-mod=readonly', 'CGO_ENABLED': '0'}
        subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/p1-live-eval/dependency-coverage/closurebytes'],
                       cwd=REPO, env=env, check=True)
        r = subprocess.run([str(exe)], input=json.dumps(payload), capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    return {o['id']: o for o in out}, hashlib.sha256(r.stdout.encode()).hexdigest()


def quantiles(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {'min': xs[0], 'p25': q(0.25), 'median': q(0.5), 'p75': q(0.75), 'p90': q(0.9), 'max': xs[-1], 'mean': round(sum(xs) / len(xs), 1)}


def part_b():
    suite = gen_suite()
    ranked, seeds, hits = {}, {}, {}
    for s in suite:
        rng = random.Random(f'{SEED}/{s["id"]}/order')
        order = [(n['nid'], n['text']) for n in s['nodes']]
        rng.shuffle(order)  # tie order is seeded, never role-aware
        scored = bm25_rank(order, s['query'])
        ranked[s['id']] = [nid for nid, _ in scored]
        hits[s['id']] = [nid for nid, sc in scored if sc > 0]  # a search hit matches at least one query term
        seeds[s['id']] = ranked[s['id']][0]
    go, go_sha = run_closurebytes(suite, seeds, hits)
    records = {arm: {b: {} for b in BUDGETS} for arm in ARMS}
    for s in suite:
        by = {n['nid']: n for n in s['nodes']}
        o = go[s['id']]
        eid2nid = {e: n for n, e in o['entry_ids'].items()}
        req_texts = [by[x]['text'] for x in s['required_nodes']]
        for b in BUDGETS:
            flat = pack_flat(ranked[s['id']], by, b)
            gated = pack_flat([x for x in ranked[s['id']] if by[x]['status'] == 'read'], by, b)
            assert len(flat.encode()) <= b and len(gated.encode()) <= b
            records['flat_bm25'][b][s['id']] = {**score(s, parse_flat(flat, by), None), 'bytes': len(flat.encode())}
            records['gated_raw'][b][s['id']] = {**score(s, parse_flat(gated, by), None), 'bytes': len(gated.encode())}
            for arm, (mode, enc) in CLOSURE_ARMS.items():
                d = o['greedy'][enc][str(b)] if mode == 'greedy' else o['single'][mode][enc][str(b)]
                fits = (lambda n: n <= b) if enc == 'graph_json' else (lambda n: n + 1 <= b or n == 0)
                assert fits(d['bytes']) and d['bytes'] == len(d['payload'].encode())
                empty = {'full': set(), 'attributed': set(), 'edges': set(), 'anchors': {}}
                if d['outcome'] == 'delivered':
                    parser = parse_graph_json if enc == 'graph_json' else parse_a2
                    parsed, notice = parser(d['payload'], eid2nid, by, d['graph_sha256']), None
                    assert sorted(parsed['full']) == sorted(d['closure_nids'])
                elif d['outcome'] == 'empty':
                    parsed, notice = empty, None
                else:
                    assert not any(t in d['payload'] for t in req_texts), 'notice carries content (F17)'
                    parsed, notice = empty, d['outcome']
                extra = {k: d.get(k, 0) for k in ('seeds_admitted', 'rejected_withheld', 'rejected_budget')} if mode == 'greedy' else {}
                records[arm][b][s['id']] = {**score(s, parsed, notice), 'bytes': d['bytes'], **extra}

    ids = [s['id'] for s in suite]
    fam_of = {s['id']: s['family'] for s in suite}
    nonfault = [s['id'] for s in suite if not s['fault']]
    faults = [s['id'] for s in suite if s['fault']]
    f5 = [s['id'] for s in suite if s['lineage']]
    with_nonread = [s['id'] for s in suite if any(n['status'] != 'read' for n in s['nodes'])]
    NF_OUT = ('complete', 'nodes_complete_relations_implicit', 'fail_closed_budget', 'fail_closed_withheld', 'silent_truncation', 'seed_miss')
    assert all(records[arm][b][k]['outcome'] in NF_OUT + ('leak', 'silent_omission') for arm in ARMS for b in BUDGETS for k in ids)
    F_OUT = ('fail_closed_withheld', 'fail_closed_budget', 'leak', 'silent_omission')

    def agg(arm, b, keys):
        r = [records[arm][b][k] for k in keys]
        nf = [x for k, x in zip(keys, r) if k in set(nonfault)]
        return {
            'n_nonfault': len(nf),
            'node_coverage': ratio(sum(x['nodes_full'] for x in nf), sum(x['nodes_req'] for x in nf)),
            'edge_coverage_explicit': ratio(sum(x['edges_explicit'] for x in nf), sum(x['edges_req'] for x in nf)),
            'diagnostic_edge_endpoints_copresent': ratio(sum(x['edges_endpoints'] for x in nf), sum(x['edges_req'] for x in nf)),
            'complete': wilson(sum(x['outcome'] == 'complete' for x in nf), len(nf)),
            'node_complete': wilson(sum(x['outcome'] in ('complete', 'nodes_complete_relations_implicit') for x in nf), len(nf)),
            'outcomes_nonfault': {k: sum(x['outcome'] == k for x in nf) for k in NF_OUT},
        }

    curves, summary = {}, {}
    for arm in ARMS:
        curves[arm], summary[arm] = {}, {}
        for b in BUDGETS:
            R = records[arm][b]
            curves[arm][str(b)] = {'all_families': agg(arm, b, ids), **{f: agg(arm, b, [k for k in ids if fam_of[k] == f]) for f in FAMILIES}}
            summary[arm][str(b)] = {
                **{k: v for k, v in curves[arm][str(b)]['all_families'].items()},
                'silent_truncation_rate_all': wilson(sum(R[k]['outcome'] in ('silent_truncation', 'silent_omission') for k in ids), len(ids)),
                'non_readable_leak_rate': wilson(sum(R[k]['leaked_rows'] > 0 for k in with_nonread), len(with_nonread)),
                'non_readable_rows_leaked_total': sum(R[k]['leaked_rows'] for k in ids),
                'fault_instances': {'n': len(faults), 'outcomes': {k: sum(R[x]['outcome'] == k for x in faults) for k in F_OUT},
                                    'withheld_with_notice': wilson(sum(R[x]['outcome'] == 'fail_closed_withheld' for x in faults), len(faults))},
                'witness_origin_inflation_F5': {**wilson(sum(R[k]['inflated'] for k in f5), len(f5)),
                                                'mean_apparent_witnesses': round(sum(R[k]['apparent_witnesses'] for k in f5) / len(f5), 4),
                                                'true_witnesses_per_instance': 1},
                'fail_closed_vs_silent': {
                    'fail_closed_budget': sum(R[k]['outcome'] == 'fail_closed_budget' for k in ids),
                    'fail_closed_withheld': sum(R[k]['outcome'] == 'fail_closed_withheld' for k in ids),
                    'silent_truncation': sum(R[k]['outcome'] == 'silent_truncation' for k in ids),
                    'silent_omission': sum(R[k]['outcome'] == 'silent_omission' for k in ids),
                    'leak': sum(R[k]['outcome'] == 'leak' for k in ids)},
                'delivered_bytes': quantiles([R[k]['bytes'] for k in ids]),
                **({'greedy_admission': {'seeds_admitted': quantiles([R[k]['seeds_admitted'] for k in ids]),
                                         'rejected_withheld_total': sum(R[k]['rejected_withheld'] for k in ids),
                                         'rejected_budget_total': sum(R[k]['rejected_budget'] for k in ids)}} if 'greedy' in arm else {}),
            }
    safe = lambda arm, b, k: records[arm][b][k]['outcome'] in (('fail_closed_withheld',) if k in set(faults) else ('complete',))
    PAIRS = (('closure_top1_applicability_2', 'flat_bm25'), ('closure_top1_applicability_2', 'gated_raw'),
             ('closure_top1_applicability_2', 'closure_top1_graph_json'), ('closure_top1_graph_json', 'flat_bm25'), ('gated_raw', 'flat_bm25'),
             # deviation D1: the same contrasts with pledgemem-arm greedy seed admission
             ('closure_greedy_applicability_2', 'flat_bm25'), ('closure_greedy_applicability_2', 'gated_raw'),
             ('closure_greedy_applicability_2', 'closure_greedy_graph_json'), ('closure_greedy_graph_json', 'flat_bm25'))
    tests = {}
    for b in BUDGETS:
        tests[str(b)] = {}
        for a, c in PAIRS:
            name = f'{a} vs {c}'
            vec = lambda arm, keys, pred: [pred(records[arm][b][k]) for k in keys]
            tests[str(b)][name] = {
                'complete_nonfault_n108': mcnemar(vec(a, nonfault, lambda x: x['outcome'] == 'complete'), vec(c, nonfault, lambda x: x['outcome'] == 'complete')),
                'node_complete_nonfault_n108': mcnemar(vec(a, nonfault, lambda x: x['outcome'] in ('complete', 'nodes_complete_relations_implicit')),
                                                       vec(c, nonfault, lambda x: x['outcome'] in ('complete', 'nodes_complete_relations_implicit'))),
                'safe_complete_all_n120': mcnemar([safe(a, b, k) for k in ids], [safe(c, b, k) for k in ids]),
            }
    # Ranker realism diagnostics (F5).
    dep_ranks = {f: [] for f in FAMILIES}
    corpus_bytes, seed_hit, seed_is_gold, gold_in_hits = [], 0, 0, 0
    for s in suite:
        pos = {nid: r + 1 for r, nid in enumerate(ranked[s['id']])}
        dep_ranks[s['family']] += [pos[x] for x in s['required_nodes'] if x != s['gold_seed']]
        corpus_bytes.append(sum(len(flat_row(n).encode()) for n in s['nodes']))
        seed_hit += seeds[s['id']] in s['family_nodes']
        gold_in_hits += s['gold_seed'] in hits[s['id']]
        seed_is_gold += seeds[s['id']] == s['gold_seed']
    closure_sizes = {mode: {f: quantiles([len(go[s['id']]['single'][mode]['closure_nids']) for s in suite if s['family'] == f]) for f in FAMILIES}
                     for mode in ('oracle', 'top1')}
    per_instance = {s['id']: {'family': s['family'], 'fault': s['fault'], 'bm25_seed': seeds[s['id']], 'gold_seed': s['gold_seed'],
                              'required_nodes': len(s['required_nodes']), 'required_edges': len(s['required_edges']),
                              'search_hits': len(hits[s['id']]),
                              'oracle_closure': {k: go[s['id']]['single']['oracle'][k] for k in ('graph_bytes', 'a2_bytes', 'withheld')} | {'nodes': len(go[s['id']]['single']['oracle']['closure_nids'])},
                              'top1_closure': {k: go[s['id']]['single']['top1'][k] for k in ('graph_bytes', 'a2_bytes', 'withheld')} | {'nodes': len(go[s['id']]['single']['top1']['closure_nids'])},
                              'arms': {arm: {str(b): {k: records[arm][b][s['id']][k] for k in ('outcome', 'nodes_full', 'edges_explicit', 'apparent_witnesses', 'leaked_rows', 'bytes')}
                                             for b in BUDGETS} for arm in ARMS}} for s in suite}
    return {
        'seed': SEED, 'n_instances': len(suite), 'budgets_bytes': list(BUDGETS),
        'families': {f: sum(fam_of[k] == f for k in ids) for f in FAMILIES},
        'n_nonfault': len(nonfault), 'n_fault': len(faults), 'n_with_any_non_readable_row': len(with_nonread),
        'fault_design_note': 'Fault status and placement both cycle on j//2 (as pre-registered), so drift/revoked faults sit on the seed and missing/unsupported on qualifier 1; all arms treat every non-readable status identically, so this confound cannot change any arm comparison.',
        'deviations': {
            'D1_greedy_seed_admission': 'Added after the first run. The pre-registered closure arms seeded only BM25 top-1, but the real PledgeMem arm (longmemeval/pledgemem-arm/main.go retrieve()) admits every ranked search hit as an extra seed while the WHOLE closure is proved and fits the budget. Top-1 seeding was therefore a strawman closure (F7). The top-1 arms are kept unchanged; the greedy arms copy the pledgemem-arm policy verbatim. Search hits are rows with BM25 score > 0 (they match at least one query term). The generator and every other parameter are unchanged.',
            'D2_oracle_seed_diagnostic': 'Added after the first run. Closure seeded at the gold seed, used to isolate traversal from ranking. Diagnostic only: excluded from every McNemar test.',
        },
        'arms': {
            'flat_bm25': 'BM25 (k1=1.2, b=0.75) over raw rows; byte-packed to the budget; first non-fitting row byte-clipped; no envelope overhead.',
            'gated_raw': 'flat_bm25 after dropping rows whose source status != read (Visible_T status==read).',
            'closure_top1_graph_json': '(pre-registered) BM25 top-1 seed -> PledgeMem closure (requires out; corrects/supplements both ways; backlinks) -> json.Marshal(knowledge.Graph); fails closed if len > B (stage()), then on source proof (withheld-reasons/1 notice).',
            'closure_top1_applicability_2': '(pre-registered) Same closure read at the default byte budget, sources proved, then knowledge.EncodeApplicabilityCompact(g, B); fails closed if len+1 > B.',
            'closure_greedy_graph_json': '(D1) pledgemem-arm admission over ranked hits: candidate = admitted seeds + hit; reject if memory-graph/1 len > B or the source proof fails; deliver the last admitted closure. No notice for rejected seeds; empty when nothing is admitted.',
            'closure_greedy_applicability_2': '(D1) pledgemem-arm admission exactly: ReadGraph (proof) at 16 MiB, then EncodeApplicabilityCompact(g, B); reject on any error; deliver the last admitted view.',
            'diagnostic_oracle_seed_graph_json': '(D2) single closure at the gold seed, memory-graph/1, fail-closed with a notice.',
            'diagnostic_oracle_seed_applicability_2': '(D2) single closure at the gold seed, applicability/2, fail-closed with a notice.',
        },
        'suite_sha256': sha256_json(suite), 'closurebytes_stdout_sha256': go_sha,
        'ranker_diagnostics': {
            'bm25_top1_in_dependency_family': wilson(seed_hit, len(suite)), 'bm25_top1_is_gold_seed': wilson(seed_is_gold, len(suite)),
            'gold_seed_among_search_hits': wilson(gold_in_hits, len(suite)),
            'gold_seed_bm25_rank': quantiles([ranked[s['id']].index(s['gold_seed']) + 1 for s in suite]),
            'non_seed_required_node_bm25_rank': {f: quantiles(v) for f, v in dep_ranks.items() if v},
            'corpus_flat_bytes': quantiles(corpus_bytes),
            'corpus_fits_budget': {str(b): sum(c <= b for c in corpus_bytes) for b in BUDGETS},
        },
        'closure_bytes_gold_seed_dependency_closure': {
            'graph_json': quantiles([go[k]['single']['oracle']['graph_bytes'] for k in ids]),
            'applicability_2': quantiles([go[k]['single']['oracle']['a2_bytes'] for k in ids]),
            'a2_over_graph_json_ratio': quantiles([round(go[k]['single']['oracle']['a2_bytes'] / go[k]['single']['oracle']['graph_bytes'], 4) for k in ids]),
            'by_family': {f: {'graph_json': quantiles([go[k]['single']['oracle']['graph_bytes'] for k in ids if fam_of[k] == f]),
                              'applicability_2': quantiles([go[k]['single']['oracle']['a2_bytes'] for k in ids if fam_of[k] == f])} for f in FAMILIES},
        },
        'closure_nodes_by_family': closure_sizes,
        'search_hits_per_instance': quantiles([len(hits[k]) for k in ids]),
        'summary': summary, 'coverage_curves': curves, 'mcnemar_exact': tests,
    }, per_instance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'analysis_dependency_coverage.json'))
    args = ap.parse_args()
    out = Path(args.out).resolve()
    temp_roots = {Path(tempfile.gettempdir()).resolve(), Path('/tmp').resolve()}
    assert out.parent == HERE or any(r in out.parents for r in temp_roots), \
        'writes are confined to this directory (or a temp dir for the repro check)'
    before = {str(p.relative_to(REPO)): sha256_file(p) for p in INPUTS}
    a = part_a()
    b, per_instance = part_b()
    jsonl = ''.join(json.dumps({'id': k, **v}, sort_keys=True, separators=(',', ':')) + '\n' for k, v in per_instance.items())
    b['per_instance_file'] = {'path': out.with_name(out.stem.replace('analysis_dependency_coverage', 'per_instance_part_b') + '.jsonl').name,
                              'sha256': hashlib.sha256(jsonl.encode()).hexdigest(), 'lines': len(per_instance)}
    after = {str(p.relative_to(REPO)): sha256_file(p) for p in INPUTS}
    assert before == after, 'an input changed during the run (F19)'
    report = {
        'contract': 'pledgemem-dependency-coverage/1',
        'preregistration': 'acceptance-artifacts/p1-live-eval/dependency-coverage/FAILURE-MODES.md',
        'cost': {'llm_api_calls': 0, 'usd': 0},
        'input_sha256': before,
        'part_a_actualrag20_gold_strict': a,
        'part_b_synthetic_dependency_graphs': b,
    }
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    side = out.with_name(b['per_instance_file']['path'])
    side.write_text(jsonl)
    print(f'wrote {out} sha256={sha256_file(out)}')
    print(f'wrote {side} sha256={sha256_file(side)}')


if __name__ == '__main__':
    sys.exit(main())
