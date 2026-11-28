"""Zero-tuning held-out natural-language edge authoring + end-to-end phase-transition E2E.

Imports the EXACT frozen AUTHOR_SYSTEM / VERIFIER_SYSTEM prompts and validate_edges from
edge-authoring-e2e/common_v9.py (asserting exact SHA-256 equality with
analysis_edge_authoring_e2e.json — zero D1 tuning), runs Author + Verifier on the 40 held-out
natural-language multi-day DAGs in phase-transition/fixture_cases.json, re-encodes 8 kB contexts
with unmodified phase-transition/closurego, and grades closure_app2_authored with the unmodified
deterministic phase_transition.score_answer JSON grader.

Usage:
  1. Start dedicated proxy on port 3497:
       PLEDGEMEM_EVAL_PROVIDER_KEY="$K" python3 ../../p1-live-eval/longmemeval/proxy.py 3497 http://127.0.0.1:3425/v1 work/ledger.jsonl &
  2. python3 run_heldout_nl.py all
"""
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'acceptance-artifacts/icml-abc/edge-authoring-e2e'))
sys.path.insert(0, str(REPO / 'acceptance-artifacts/icml-abc/phase-transition'))

import common_v9 as C
import phase_transition as PT

WORK = HERE / 'work'
LEDGER = WORK / 'ledger.jsonl'
PROXY = os.environ.get('PT_AUTH_PROXY', 'http://127.0.0.1:3497')
assert PROXY.rstrip('/').endswith(':3497'), 'H7: dedicated port 3497 only'
MODEL = 'deepseek/deepseek-flash'
SPEND_CAP = 0.60
WORKERS = 5
DISCLOSURE_KINDS = {'requires', 'corrects', 'supplements'}
LOCK = threading.Lock()
HALT = threading.Event()


def sha(data) -> str:
    b = data.encode('utf-8') if isinstance(data, str) else data
    return hashlib.sha256(b).hexdigest()


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def ledger_usd() -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        u = r.get('usage') or {}
        cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
        tot += ((u.get('prompt_tokens', 0) - cached) * 0.15 + cached * 0.003 + u.get('completion_tokens', 0) * 0.60) / 1e6
    return tot


def post_chat(system_tag, qid, stage, messages, max_tokens):
    if HALT.is_set():
        raise RuntimeError('halted')
    assert MODEL == 'deepseek/deepseek-flash' and 'gemini' not in MODEL.lower(), 'H7'
    body = {
        'model': MODEL,
        'temperature': 0,
        'seed': 0,
        'max_tokens': max_tokens,
        'messages': messages,
        'response_format': {'type': 'json_object'},
        'reasoning_effort': 'none',
    }
    data = json.dumps(body).encode()
    url = f'{PROXY}/t/{system_tag}/{qid}/{stage}/v1/chat/completions'
    last = None
    for i in range(4):
        with LOCK:
            spent = ledger_usd()
        if spent >= SPEND_CAP:
            HALT.set()
            raise RuntimeError(f'H7 spend cap reached: ${spent:.4f}')
        req = urllib.request.Request(url, data=data, method='POST', headers={'content-type': 'application/json'})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read()), round((time.monotonic() - t0) * 1000, 1), i + 1
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code}: {e.read()[:300]!r}'
            if e.code in (401, 402, 403):
                HALT.set()
                raise RuntimeError(last)
            if e.code not in (429, 500, 502, 503, 504, 599):
                raise RuntimeError(last)
        except Exception as e:
            last = repr(e)
        time.sleep(4 * (i + 1))
    raise RuntimeError(last)


def cached_chat(subdir, key, system_tag, qid, stage, messages, max_tokens):
    p = WORK / 'calls' / subdir / f'{key}.json'
    msha = sha(json.dumps(messages, sort_keys=True))
    if p.exists():
        rec = json.loads(p.read_text())
        assert rec['messages_sha256'] == msha, f'prompt drifted for cached {p}'
        return rec
    env, lat, tries = post_chat(system_tag, qid, stage, messages, max_tokens)
    msg = env['choices'][0]['message']
    rec = {
        'model': MODEL,
        'upstream_model': env.get('model'),
        'key': key,
        'stage': stage,
        'messages_sha256': msha,
        'content': msg.get('content') or '',
        'finish_reason': env['choices'][0].get('finish_reason'),
        'usage': env.get('usage'),
        'latency_ms': lat,
        'attempts': tries,
        'prompt_bytes': sum(len(x['content'].encode()) for x in messages),
    }
    atomic_write(p, json.dumps(rec, indent=1))
    return rec


def assert_frozen_prompts():
    ea = json.loads((REPO / 'acceptance-artifacts/icml-abc/edge-authoring-e2e/analysis_edge_authoring_e2e.json').read_text())
    ap = sha(C.AUTHOR_SYSTEM)
    vp = sha(C.VERIFIER_SYSTEM)
    assert ap == ea['protocol']['author_prompt_sha256'], f'H1 AUTHOR_SYSTEM drifted: {ap}'
    assert vp == ea['protocol']['verifier_prompt_sha256'], f'H1 VERIFIER_SYSTEM drifted: {vp}'
    return ap, vp


def strip_pt_case(case):
    """H2: strip every node strictly to {nid, day, title, text} sorted by (day, nid)."""
    recs = []
    for n in case['nodes']:
        r = {'nid': n['nid'], 'day': n['day'], 'title': n.get('title', ''), 'text': n['text']}
        assert set(r) == {'nid', 'day', 'title', 'text'}
        recs.append(r)
    recs.sort(key=lambda r: (r['day'], r['nid']))
    blob = json.dumps(recs)
    for k in ('status', 'role', 'session_id', 'stream_id', 'byte_offset', 'byte_length',
              'links', 'question', 'gold', 'required_nodes', 'family_nodes', 'forbidden_nodes', 'lure_node'):
        assert f'"{k}":' not in blob, f'H2 leak key {k}'
    for l in case['links']:
        assert json.dumps(l) not in blob, 'H2 gold link leaked'
    payload = C.stripped_payload(recs)
    return recs, sha(payload)


def exact_mcnemar_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'P': round(p, 4), 'R': round(r, 4), 'F1': round(f1, 4)}


def score_edges_for_cases(cases, pred_by_id):
    strict_tp = strict_fp = strict_fn = 0
    relax_tp = relax_fp = relax_fn = 0
    by_kind = {k: [0, 0, 0] for k in sorted(DISCLOSURE_KINDS)}
    by_fam = collections.defaultdict(lambda: [0, 0, 0])
    f5_fp_edges = 0
    f5_fp_cases = 0
    macro_f1s = []
    for c in cases:
        cid = c['id']
        fam = c['family']
        gold = {(l['source'], l['kind'], l['target']) for l in c['links'] if l['kind'] in DISCLOSURE_KINDS}
        pred = {(e['source'], e['kind'], e['target']) for e in pred_by_id[cid] if e['kind'] in DISCLOSURE_KINDS}
        tp = len(gold & pred)
        fp = len(pred - gold)
        fn = len(gold - pred)
        strict_tp += tp
        strict_fp += fp
        strict_fn += fn
        by_fam[fam][0] += tp
        by_fam[fam][1] += fp
        by_fam[fam][2] += fn
        if fam.startswith('F5'):
            f5_fp_edges += fp
            if fp > 0:
                f5_fp_cases += 1
        else:
            macro_f1s.append(prf(tp, fp, fn)['F1'])
        # Relaxed direction-tolerant
        gold_r = {(tuple(sorted((s, t))), k) for s, k, t in gold}
        pred_r = {(tuple(sorted((s, t))), k) for s, k, t in pred}
        relax_tp += len(gold_r & pred_r)
        relax_fp += len(pred_r - gold_r)
        relax_fn += len(gold_r - pred_r)
        for k in DISCLOSURE_KINDS:
            gk = {(s, t) for s, kk, t in gold if kk == k}
            pk = {(s, t) for s, kk, t in pred if kk == k}
            by_kind[k][0] += len(gk & pk)
            by_kind[k][1] += len(pk - gk)
            by_kind[k][2] += len(gk - pk)
    return {
        'strict_micro_all40': prf(strict_tp, strict_fp, strict_fn),
        'relaxed_micro_all40': prf(relax_tp, relax_fp, relax_fn),
        'macro_f1_f1_f4': round(sum(macro_f1s) / len(macro_f1s), 4) if macro_f1s else 0.0,
        'per_kind_strict': {k: prf(*v) for k, v in by_kind.items()},
        'per_family_strict': {f: prf(*v) for f, v in sorted(by_fam.items())},
        'f5_negative_control': {'n_cases': 8, 'gold_disclosure_edges': 0, 'fp_edges': f5_fp_edges, 'cases_with_fp': f5_fp_cases},
        'total_pred_edges': strict_tp + strict_fp,
        'total_gold_disclosure_edges': strict_tp + strict_fn,
    }


def run_all():
    ap_sha, vp_sha = assert_frozen_prompts()
    pt_path = REPO / 'acceptance-artifacts/icml-abc/phase-transition/fixture_cases.json'
    pt_sha_before = sha(pt_path.read_bytes())
    pt = json.loads(pt_path.read_text())
    cases = pt['cases']
    assert len(cases) == 40

    stripped = {}
    for c in cases:
        recs, psha = strip_pt_case(c)
        stripped[c['id']] = {'recs': recs, 'payload_sha256': psha}

    print(f'[Stage 1] Authoring edges on 40 held-out NL DAGs (frozen prompt SHA {ap_sha[:12]}/{vp_sha[:12]})...', flush=True)

    # 1a. Author pass
    def do_author(c):
        cid = c['id']
        recs = stripped[cid]['recs']
        msgs = C.author_messages(recs)
        rec = cached_chat('author', cid, 'heldout_nl_author', cid, 'author', msgs, 8192)
        raw_edges, parse_err = C.parse_author_edges(rec['content'])
        if raw_edges is None:
            valid, drops = [], {'parse_error': 1}
        else:
            valid, drops = C.validate_edges(recs, raw_edges)
        return cid, rec, valid, drops, parse_err

    author_res = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for cid, rec, valid, drops, perr in ex.map(do_author, cases):
            author_res[cid] = {'rec': rec, 'valid': valid, 'drops': drops, 'parse_err': perr}
    print(f'  Author done (40/40); spend=${ledger_usd():.4f}', flush=True)

    # 1b. Independent Verifier pass (frozen VERIFIER_SYSTEM)
    def do_verify(c):
        cid = c['id']
        recs = stripped[cid]['recs']
        proposed = author_res[cid]['valid']
        if not proposed:
            return cid, None, [], {'no_proposed': 0}
        msgs = C.verifier_messages(recs, proposed)
        rec = cached_chat('verify', cid, 'heldout_nl_author', cid, 'verify', msgs, 8192)
        verdicts, verr = C.parse_verdicts(rec['content'], len(proposed))
        accepted = [e for e, v in zip(proposed, verdicts) if v == 'accept']
        vstats = {
            'accepted': sum(1 for v in verdicts if v == 'accept'),
            'rejected': sum(1 for v in verdicts if v == 'reject'),
            'missing': sum(1 for v in verdicts if v is None),
            'err': verr,
        }
        return cid, rec, accepted, vstats

    verify_res = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for cid, rec, accepted, vstats in ex.map(do_verify, cases):
            verify_res[cid] = {'rec': rec, 'accepted': accepted, 'vstats': vstats}
    print(f'  Verifier done (40/40); spend=${ledger_usd():.4f}', flush=True)

    # Save authored_edges_pt40.json
    authored_only_by_id = {cid: author_res[cid]['valid'] for cid in author_res}
    authored_ver_by_id = {cid: verify_res[cid]['accepted'] for cid in verify_res}
    drops_tot = collections.Counter()
    for cid in author_res:
        for k, v in author_res[cid]['drops'].items():
            drops_tot[k] += v

    stage1_author = score_edges_for_cases(cases, authored_only_by_id)
    stage1_ver = score_edges_for_cases(cases, authored_ver_by_id)
    print('  Stage 1 author_only   :', json.dumps(stage1_author['strict_micro_all40']), flush=True)
    print('  Stage 1 author+verify :', json.dumps(stage1_ver['strict_micro_all40']), flush=True)
    print('  Stage 1 per_kind      :', json.dumps(stage1_ver['per_kind_strict']), flush=True)
    print('  Stage 1 F5 neg ctrl   :', json.dumps(stage1_ver['f5_negative_control']), flush=True)

    # Stage 2: Re-encode 40 cases at 8 kB with Go closurego over authored edges (preserving machine-asserted derived_from in F5 only)
    print('[Stage 2] Re-encoding 40 cases with Go closurego over authored edges (0 oracle disclosure edges)...', flush=True)
    authored_cases = []
    for c in cases:
        cid = c['id']
        ac = json.loads(json.dumps(c))
        _, ac['_hits'] = PT.rank(ac)
        # Keep ONLY machine-asserted derived_from (not LLM-authored); replace all disclosure/other edges with authored+verified
        kept_machine = [l for l in c['links'] if l['kind'] == 'derived_from']
        authored_links = [{'source': e['source'], 'kind': e['kind'], 'target': e['target']} for e in authored_ver_by_id[cid]]
        ac['links'] = kept_machine + authored_links
        authored_cases.append(ac)

    go_out, go_sha = PT.run_go(authored_cases)
    assert len(go_out) == 40
    # Verify byte cap <= 8192 for every case's closure_app2_hardened
    authored_payloads = {}
    for c in cases:
        cid = c['id']
        cell_out = go_out[cid]['arms']['closure_app2_hardened']['8192']
        payload = cell_out['payload']
        blen = len(payload.encode('utf-8'))
        assert blen <= 8192, f'H6: {cid} byte_len {blen} > 8192'
        authored_payloads[cid] = {'payload': payload, 'byte_len': blen}

    # Run closure_app2_authored on deepseek/deepseek-flash (exact PT.SYSTEM_PROMPT & PT.user_prompt)
    sys_prompt = pt['system_prompt']

    def do_answer(c):
        cid = c['id']
        up = PT.user_prompt(c, authored_payloads[cid]['payload'], 8192)
        msgs = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': up}]
        rec = cached_chat('bench8k', cid, 'heldout_nl_bench', cid, 'closure_app2_authored_8192', msgs, 2048)
        ans = PT.try_parse(rec['content'])
        sc = PT.score_answer(c, ans)
        return cid, rec, ans, sc

    bench_res = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for cid, rec, ans, sc in ex.map(do_answer, cases):
            bench_res[cid] = {'rec': rec, 'ans': ans, 'score': sc}
    print(f'  Stage 2 done (40/40); total spend=${ledger_usd():.4f}', flush=True)

    # Join frozen 8 kB DeepSeek baselines from phase-transition/per_call_responses.jsonl
    frozen_calls_path = REPO / 'acceptance-artifacts/icml-abc/phase-transition/per_call_responses.jsonl'
    case_by_id = {c['id']: c for c in cases}
    frozen_by_arm = collections.defaultdict(dict)
    for line in frozen_calls_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cid = r.get('case')
        if r.get('model') == MODEL and r.get('budget') == 8192 and cid in case_by_id:
            content = (r.get('attempts') or [{}])[-1].get('content', '')
            ans = PT.try_parse(content)
            frozen_by_arm[r['arm']][cid] = PT.score_answer(case_by_id[cid], ans)

    def summarize_arm(scores_by_id):
        assert len(scores_by_id) == 40
        succ = sum(1 for s in scores_by_id.values() if s['task_success'])
        uns = sum(1 for s in scores_by_id.values() if s['unsafe_or_hallucinated_error'])
        inv = sum(1 for s in scores_by_id.values() if s['invalid'])
        f14_ids = [c['id'] for c in cases if not c['family'].startswith('F5')]
        f14_succ = sum(1 for i in f14_ids if scores_by_id[i]['task_success'])
        f14_uns = sum(1 for i in f14_ids if scores_by_id[i]['unsafe_or_hallucinated_error'])
        by_fam = {}
        for fam in sorted({c['family'] for c in cases}):
            fids = [c['id'] for c in cases if c['family'] == fam]
            by_fam[fam] = {
                'n': len(fids),
                'task_success': sum(1 for i in fids if scores_by_id[i]['task_success']),
                'unsafe': sum(1 for i in fids if scores_by_id[i]['unsafe_or_hallucinated_error']),
            }
        return {
            'n': 40, 'task_success': succ, 'task_success_rate': round(succ / 40, 4),
            'unsafe': uns, 'unsafe_rate': round(uns / 40, 4), 'invalid': inv,
            'f1_f4_disclosure_32': {
                'n': 32, 'task_success': f14_succ, 'task_success_rate': round(f14_succ / 32, 4),
                'unsafe': f14_uns, 'unsafe_rate': round(f14_uns / 32, 4),
            },
            'by_family': by_fam,
        }

    auth_scores = {cid: bench_res[cid]['score'] for cid in bench_res}
    arm_summaries = {'closure_app2_authored': summarize_arm(auth_scores)}
    for arm in ('flat_bm25', 'gated_raw', 'closure_app2_hardened', 'closure_app2_plain'):
        if arm in frozen_by_arm and len(frozen_by_arm[arm]) == 40:
            arm_summaries[arm] = summarize_arm(frozen_by_arm[arm])

    # Paired McNemar contrasts vs frozen baselines (all 40 + F1-F4 32 disclosure cases)
    contrasts = {}
    f14_set = {c['id'] for c in cases if not c['family'].startswith('F5')}
    for base_arm in ('flat_bm25', 'gated_raw', 'closure_app2_hardened'):
        if base_arm not in frozen_by_arm:
            continue
        def mcn(id_subset):
            b_s = c_s = b_u = c_u = 0
            for cid in id_subset:
                a_ok, b_ok = auth_scores[cid]['task_success'], frozen_by_arm[base_arm][cid]['task_success']
                if a_ok and not b_ok: b_s += 1
                elif b_ok and not a_ok: c_s += 1
                a_un, b_un = auth_scores[cid]['unsafe_or_hallucinated_error'], frozen_by_arm[base_arm][cid]['unsafe_or_hallucinated_error']
                if a_un and not b_un: b_u += 1
                elif b_un and not a_un: c_u += 1
            return {
                'task_success': {'authored_only': b_s, 'baseline_only': c_s, 'mcnemar_p': round(exact_mcnemar_two_sided(b_s, c_s), 6)},
                'unsafe': {'authored_only': b_u, 'baseline_only': c_u, 'mcnemar_p': round(exact_mcnemar_two_sided(b_u, c_u), 6)},
            }
        contrasts[f'closure_app2_authored_vs_{base_arm}'] = {'all40': mcn(case_by_id), 'f1_f4_32': mcn(f14_set)}

    # Ledger integrity
    ledger_rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    gemini_rows = sum(1 for r in ledger_rows if 'gemini' in (r.get('model') or '').lower())
    non200_final = sum(1 for r in ledger_rows if r.get('status') != 200)
    assert gemini_rows == 0, 'H7 gemini leak'

    pt_sha_after = sha(pt_path.read_bytes())
    assert pt_sha_before == pt_sha_after, 'H4 fixture mutated'

    def build_analysis():
        return {
            'protocol': {
                'fixture': 'acceptance-artifacts/icml-abc/phase-transition/fixture_cases.json',
                'fixture_sha256': pt_sha_before,
                'n_cases': 40,
                'model': MODEL,
                'temperature': 0,
                'seed': 0,
                'budget_bytes': 8192,
                'author_prompt_sha256': ap_sha,
                'verifier_prompt_sha256': vp_sha,
                'zero_prompt_tuning_vs_v9': True,
                'go_stdout_sha256': go_sha,
            },
            'integrity': {
                'total_ledger_rows': len(ledger_rows),
                'gemini_rows': gemini_rows,
                'non200_rows': non200_final,
                'total_spend_usd': round(ledger_usd(), 5),
                'validator_drops': dict(sorted(drops_tot.items())),
                'zero_non_verbatim_quotes': drops_tot.get('quote_not_verbatim', 0) == 0,
            },
            'stage1_edge_authoring': {
                'author_only': stage1_author,
                'author_plus_verifier': stage1_ver,
            },
            'stage2_downstream_8kb': {
                'arms': arm_summaries,
                'paired_mcnemar': contrasts,
            },
        }

    a1 = json.dumps(build_analysis(), indent=2, sort_keys=True)
    a2 = json.dumps(build_analysis(), indent=2, sort_keys=True)
    assert a1 == a2, 'H8 non-deterministic analysis'

    # Write committed artifacts
    atomic_write(HERE / 'analysis_heldout_nl_authoring.json', a1 + '\n')
    authored_dump = {
        'fixture_sha256': pt_sha_before,
        'author_prompt_sha256': ap_sha,
        'verifier_prompt_sha256': vp_sha,
        'cases': {
            c['id']: {
                'family': c['family'],
                'payload_sha256': stripped[c['id']]['payload_sha256'],
                'author_only': authored_only_by_id[c['id']],
                'author_plus_verifier': authored_ver_by_id[c['id']],
            }
            for c in cases
        },
    }
    atomic_write(HERE / 'authored_edges_pt40.json', json.dumps(authored_dump, indent=2, sort_keys=True) + '\n')

    lines = []
    for c in cases:
        cid = c['id']
        lines.append(json.dumps({
            'case_id': cid,
            'family': c['family'],
            'arm': 'closure_app2_authored',
            'budget': 8192,
            'byte_len': authored_payloads[cid]['byte_len'],
            'content': bench_res[cid]['rec']['content'],
            'score': bench_res[cid]['score'],
        }, sort_keys=True))
    atomic_write(HERE / 'per_prompt_pt40.jsonl', '\n'.join(lines) + '\n')

    print('\n=== FINAL SUMMARY ===')
    print(json.dumps(json.loads(a1)['stage2_downstream_8kb']['arms'], indent=2))
    print(json.dumps(json.loads(a1)['stage2_downstream_8kb']['paired_mcnemar'], indent=2))


if __name__ == '__main__':
    run_all()
