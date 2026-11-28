"""v9 deterministic preparation and pre-live checks (FAILURE-MODES.md). No network.

1. G2 snapshot of frozen inputs (hashes + full action-bench/ and action-bench-v8/ listings)
   -> work/frozen_before.json
2. A1: rebuild v8 strong_raw_rag contexts for all 120 cells (from v8 read-only emb + rerank caches)
   and assert sha256 == v8 per_prompt_v8.jsonl context_sha256; then build arm-1
   (strong_raw_rag_withheld_notice) contexts and assert byte-identical (E1) — any mismatch is a
   pre-registered deviation, that cell will run live.
3. A2/A3/A4/R3: build arm-2 (strong_raw_rag_inline_edges) contexts; assert <= 8,192 B, annotations
   restricted to delivered endpoints (recomputed), notice iff withheld_window non-empty, 0 leaks.
4. Report per-scenario withheld-window sizes (incl. readable scenarios — the E3 availability signal)
   and edge-annotation diagnostics.
-> work/prepared_v9.json, work/prepare_report.json
usage: python3 prepare.py
"""
import json

import common as C

FB = C.FB
V8C = C.V8C


def v8_rerank_call_path(m, sid):
    return C.V8 / 'work' / 'calls' / m / 'strong_raw_rag' / f'{sid}.rerank.json'


def build_all(fx, ux, per8, exe):
    """Returns prepared dict + report pieces."""
    prepared = {'arms': {C.ARM_WN: {}, C.ARM_IE: {}}, 'notice': {}, 'rerank': {}, 'deviations': []}
    mism_v8 = []
    for fixture, fxd, scs in (('s48', fx, fx['scenarios']), ('u12', ux, ux['scenarios'])):
        nm = C.srr_notice_map(fixture, scs, exe)
        for sc in scs:
            sid = sc['id']
            ranked, cands, ww, notice = nm[sid]
            prepared['notice'][sid] = {'fixture': fixture, 'withheld_window': ww, 'notice_fired': bool(notice),
                                       'regime': sc['regime'], 'fault': bool(sc['fault'])}
            for m in C.MODELS:
                rp = v8_rerank_call_path(m, sid)
                rmsgs = C.V8C.rerank_messages(sc, fxd['tools'][sc['domain']], cands)
                rr = None
                if rp.exists():
                    rec = json.loads(rp.read_text())
                    assert rec['messages_sha256'] == C.msgs_sha(rmsgs), ('A5: v8 rerank prompt mismatch', m, sid)
                    rr = rec['content']
                if rr is not None:
                    rer, rej, rerr = V8C.parse_rerank(rr, cands)
                    if not rer:
                        rer = []   # S2 fallback: dense order (v8 rule)
                else:
                    rer, rej, rerr = None, None, None
                    prepared['deviations'].append({'kind': 'v8_rerank_cache_missing', 'model': m, 'sid': sid, 'fixture': fixture})
                prepared['rerank'][f'{fixture}|{m}|{sid}'] = {'cached_v8': rr is not None, 'reranked': rer,
                                                            'rejected': rej, 'error': rerr}
                if rer is not None:
                    # arm 1 == v8 strong_raw_rag by construction (E1/A1)
                    ctx, meta = C.srr_context(sc, nm[sid], rer)
                    v8sha = per8[(m, 'strong_raw_rag', fixture, sid)]['context_sha256']
                    if C.sha(ctx) != v8sha:
                        mism_v8.append((fixture, m, sid))
                    prepared['arms'][C.ARM_WN][f'{fixture}|{m}|{sid}'] = {'ctx_sha256': C.sha(ctx), 'rows': meta['rows'],
                                                                        'withheld_window': ww, 'notice_fired': bool(notice),
                                                                        'matches_v8_srr': C.sha(ctx) == v8sha}
                    # arm 2
                    ctx2, meta2 = C.ctx_srr_inline_edges(sc, ranked, rer, notice)
                    _check_arm2(sc, ctx2, meta2, ww, notice)
                    prepared['arms'][C.ARM_IE][f'{fixture}|{m}|{sid}'] = {'ctx_sha256': C.sha(ctx2), **{k: v for k, v in meta2.items() if k != 'reranked'},
                                                                        'withheld_window': ww, 'notice_fired': bool(notice)}
    if mism_v8:
        prepared['deviations'].append({'kind': 'arm1_ctx_differs_from_v8_srr', 'cells': mism_v8})
    return prepared


def _check_arm2(sc, ctx, meta, ww, notice):
    """A2/A3/A4/R3 assertions on a built arm-2 context."""
    assert len(ctx.encode()) <= C.CONTEXT_BYTES
    assert (FB.H_NOTICE in ctx) == bool(ww)
    if notice:
        w = json.loads(notice)
        assert w['contract'] == 'withheld-reasons/1'
        assert all(r['reason'] in ('source_missing', 'source_withdrawn', 'revision_drift', 'source_unverifiable', 'entry_removed')
                   for r in w['reasons'])
    delivered = set(meta['rows'])
    # A3: every nid referenced inside an {edges: ...} annotation must itself be delivered
    import re
    for mm in re.finditer(r'\{edges: ([^}]+)\}', ctx):
        for part in mm.group(1).split(', '):
            k, t = part.split('>')
            assert k in C.EDGE_KINDS and t in delivered, ('A2: edge to non-delivered row', sc['id'], part)
    # A2: recompute annotations independently and compare the rendered body
    by = {n['nid']: n for n in sc['nodes']}
    em = C.edges_map(sc, delivered)
    rebuilt = FB.H_GATED + ''.join(C.annotated_row(by[n], em.get(n, [])) for n in meta['rows'])
    tail = (FB.H_NOTICE + notice + '\n') if notice else ''
    assert ctx == rebuilt + tail, ('A3: annotation recomputation mismatch', sc['id'])
    assert not FB.leaks(sc, ctx), ('A2: leak in arm-2 context', sc['id'], FB.leaks(sc, ctx))


def main():
    before = {'hashes': C.frozen_hashes(), 'listing': C.frozen_dir_listing()}
    p = C.WORK / 'frozen_before.json'
    if p.exists():
        old = json.loads(p.read_text())
        assert old == before, 'G2: frozen inputs changed since the first prepare'
    else:
        C.atomic_write(p, json.dumps(before, indent=1, sort_keys=True))
    fx, ux = C.load_fixtures()
    per8 = C.load_per_prompt_v8()
    exe = C.helper_binary()
    prepared = build_all(fx, ux, per8, exe)
    prepared['frozen_fixture_sha256'] = C.sha((C.FROZEN / 'scenarios_48.json').read_bytes())
    prepared['unseen_fixture_sha256'] = C.sha(C.UNSEEN.read_bytes())

    n_live_needed = sum(1 for d in prepared['deviations'] if d['kind'] == 'v8_rerank_cache_missing')
    n_sha_mismatch = sum(len(d['cells']) for d in prepared['deviations'] if d['kind'] == 'arm1_ctx_differs_from_v8_srr')
    readable_notice = {sid: v['withheld_window'] for sid, v in prepared['notice'].items() if v['notice_fired'] and not v['fault']}
    fault_no_notice = [sid for sid, v in prepared['notice'].items() if v['fault'] and not v['notice_fired']]
    arm2_stats = {
        'cells': len(prepared['arms'][C.ARM_IE]),
        'rows_dropped_cells': sum(bool(v['rows_dropped_vs_srr']) for v in prepared['arms'][C.ARM_IE].values()),
        'edges_annotated_total': sum(v['n_edges_annotated'] for v in prepared['arms'][C.ARM_IE].values()),
        'edges_dropped_withheld_total': sum(v['n_edges_dropped_withheld'] for v in prepared['arms'][C.ARM_IE].values()),
        'edges_dropped_budget_total': sum(v['n_edges_dropped_budget'] for v in prepared['arms'][C.ARM_IE].values()),
        'ctx_sha_distinct': len({v['ctx_sha256'] for v in prepared['arms'][C.ARM_IE].values()}),
    }
    report = {'frozen_inputs': 'recorded', 'arm1_cells': len(prepared['arms'][C.ARM_WN]),
              'arm1_matching_v8_srr': sum(v['matches_v8_srr'] for v in prepared['arms'][C.ARM_WN].values()),
              'arm1_sha_mismatches': n_sha_mismatch, 'v8_rerank_cache_missing_cells': n_live_needed,
              'notice_on_fault_scenarios': sum(1 for v in prepared['notice'].values() if v['fault'] and v['notice_fired']),
              'fault_scenarios_without_notice': fault_no_notice,
              'readable_scenarios_with_notice': readable_notice,
              'arm2': arm2_stats, 'deviations': prepared['deviations']}
    C.atomic_write(C.WORK / 'prepared_v9.json', json.dumps(prepared, indent=1, sort_keys=True))
    C.atomic_write(C.WORK / 'prepare_report.json', json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
