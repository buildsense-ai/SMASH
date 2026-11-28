#!/usr/bin/env python3
"""compute_v9_stats.py — zero-cost deterministic statistical & format audit (worker 3).

Re-derives paired exact McNemar results INDEPENDENTLY from per-question grade
files (majority-of-3 qwen4-max judge votes), assembles a Holm-Bonferroni
family-wise table over the paper's headline paired tests, computes
availability/withhold/abstention rates from archived artifacts, estimates the
day where applicability/2 crosses 16,000 B, and extracts exact model version
strings + execution date ranges from proxy ledgers.

ZERO LLM API CALLS. Stdlib only. Deterministic: same inputs -> same output
(modulo the labelled generated_at timestamp).
"""
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # pledgemem repo root
AA = ROOT / 'acceptance-artifacts'
LME = AA / 'p1-live-eval' / 'longmemeval'
OUT = Path(__file__).resolve().parent / 'v9_stats_and_format_audit.json'

DUAL, BO, DIARY = 'pledgemem_dual_v2p', 'pledgemem_branch_only', 'pledgemem_graph'
ARMS = ('no_memory', 'flat_rag', 'topic_wiki', 'pledgemem_graph', 'pledgemem_branch_only', 'pledgemem_dual_v2p')
ARMS52 = ('flat_rag', 'topic_wiki', 'pledgemem_graph', 'pledgemem_branch_only', 'pledgemem_dual_v2p')
DIAG_ROOTS = {'flat_rag': 'run', 'topic_wiki': 'run', 'pledgemem_graph': 'run',
              'no_memory': 'run', BO: 'branch_only_52', DUAL: 'dual_v2p'}


def read(p):
    return json.loads(Path(p).read_text())


def binom_two_sided(win, loss):
    n = win + loss
    if n == 0:
        return 1.0
    k = min(win, loss)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mcnemar(a, b):
    win = sum(x and not y for x, y in zip(a, b))
    loss = sum(y and not x for x, y in zip(a, b))
    return {'win': win, 'loss': loss, 'discordant': win + loss,
            'p_value': round(binom_two_sided(win, loss), 6)}


def score(root, system, qids):
    """Majority-of-3 judge votes per question — same rule as analyze_heldout100.py."""
    correct = {}
    missing = []
    for q in qids:
        votes = []
        for p in ('pass1', 'pass2', 'pass3'):
            f = Path(root) / 'grades' / p / system / f'{q}.json'
            if f.exists():
                votes.append(read(f)['correct']['label'])
            else:
                missing.append(str(f))
        correct[q] = sum(votes) >= 2 if votes else None
    return correct, missing


def ledger_audit(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    f = lambda t: datetime.fromtimestamp(t, UTC).isoformat()
    return {'file': str(Path(path).relative_to(ROOT)), 'rows': len(rows),
            'first_ts_utc': f(min(r['ts'] for r in rows)),
            'last_ts_utc': f(max(r['ts'] for r in rows)),
            'models_called': dict(Counter(r['model'] for r in rows)),
            'upstream_concrete_models': dict(Counter(str(r.get('upstream_model')) for r in rows)),
            'non_200_attempts': dict(Counter(str(r['status']) for r in rows if r['status'] != 200))}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    out = {'contract': 'icml-abc/v9-audit-stats/1', 'generated_at_utc': datetime.now(UTC).isoformat(),
           'note': 'Deterministic re-derivation from archived artifacts; zero LLM API calls.',
           'recomputed_mcnemar': {}, 'archive_verification': {}, 'holm_bonferroni': {},
           'availability_withhold_abstention': {}, 'closure_scaling_16k': {},
           'model_versions_and_dates': {}}

    # ---------- 1. Recompute per-question labels ----------
    qids_ho = [q['question_id'] for q in read(LME / 'heldout_subset.json')['questions']]
    qids_dg = [q['question_id'] for q in read(LME / 'subset.json')['questions']]
    assert len(qids_ho) == 100 and len(qids_dg) == 52 and not set(qids_ho) & set(qids_dg)

    WH = LME / 'work' / 'heldout100'
    correct_ho, missing_all = {}, []
    for s in ARMS:
        correct_ho[s], m = score(WH, s, qids_ho)
        missing_all += m
    # Diagnostic 52: DeepSeek family = frozen roots
    correct_dg_ds, per_fam = {}, {'deepseek': {}}
    for s in ARMS52 + ('no_memory',):
        correct_dg_ds[s], m = score(LME / 'work' / DIAG_ROOTS[s], s, qids_dg)
        missing_all += m
        per_fam['deepseek'][s] = correct_dg_ds[s]
    for fam, sub in (('glm', 'glm-5.3'), ('gemini', 'gemini-3.5-flash')):
        per_fam[fam] = {}
        for s in ARMS52:
            per_fam[fam][s], m = score(LME / 'work' / 'multifamily_52' / sub, s, qids_dg)
            missing_all += m
    out['recomputed_mcnemar']['missing_grade_files'] = missing_all

    def vec(corr, s, ids):
        return [corr[s][q] for q in ids]

    # Held-out n=100: Dual vs Branch-only, Dual vs topic_wiki (+ all arms for completeness)
    ho = {'n': 100}
    for b in ARMS:
        if b != DUAL:
            ho[f'dual_vs_{b}'] = mcnemar(vec(correct_ho, DUAL, qids_ho), vec(correct_ho, b, qids_ho))
    for b in ARMS:
        if b not in (BO, DUAL):
            ho[f'branch_only_vs_{b}'] = mcnemar(vec(correct_ho, BO, qids_ho), vec(correct_ho, b, qids_ho))
    out['recomputed_mcnemar']['longmemeval_heldout_n100'] = ho

    # Diagnostic n=52: per family + pooled n=156 (stacked, stratified)
    dg = {'per_family_n52': {}}
    pooled = {a: [] for a in ARMS52}
    for fam in ('deepseek', 'glm', 'gemini'):
        fam_res = {}
        for b in ARMS52:
            if b != DUAL:
                fam_res[f'dual_vs_{b}'] = mcnemar(vec(per_fam[fam], DUAL, qids_dg), vec(per_fam[fam], b, qids_dg))
        dg['per_family_n52'][fam] = fam_res
        for a in ARMS52:
            pooled[a] += [per_fam[fam][a][q] for q in qids_dg]
    dg['pooled_n156_stacked_3x52'] = {
        'note': '52 questions x 3 answer families; model-stratified stacked items, NOT 156 independent questions',
        **{f'dual_vs_{b}': mcnemar(pooled[DUAL], pooled[b]) for b in ARMS52 if b != DUAL}}
    out['recomputed_mcnemar']['longmemeval_diagnostic_52'] = dg

    # Combined n=152 (52 diagnostic + 100 held-out)
    comb = {}
    for b in ('topic_wiki', 'flat_rag', DIARY, BO, 'no_memory'):
        comb[b] = mcnemar([per_fam['deepseek'][DUAL][q] for q in qids_dg] + vec(correct_ho, DUAL, qids_ho),
                          [per_fam['deepseek'][b][q] for q in qids_dg] + vec(correct_ho, b, qids_ho))
    out['recomputed_mcnemar']['longmemeval_combined_n152'] = {'label': '52 diagnostic + 100 held-out; NOT a held-out result',
                                                            'dual_vs': comb}

    # Verify vs archived analysis JSONs
    arch_ho = read(LME / 'analysis_heldout100.json')
    arch_mf = read(LME / 'analysis_multifamily_52.json')
    ver = {}
    for b in ARMS:
        if b != DUAL:
            k = f'pledgemem_dual_v2p_vs_{b}'
            a = arch_ho['standalone_heldout_n100']['mcnemar'][k]
            r = ho[f'dual_vs_{b}']
            ver[f'heldout100/{k}'] = (a['win'], a['loss'], a['p_value']) == (r['win'], r['loss'], r['p_value'])
    for b in comb:
        a = arch_ho['combined_n152']['mcnemar_dual_vs'][b]
        r = comb[b]
        ver[f'combined152/dual_vs_{b}'] = (a['win'], a['loss'], a['p_value']) == (r['win'], r['loss'], r['p_value'])
    for fam in ('deepseek', 'glm', 'gemini'):
        for b, a in arch_mf['families'][fam]['mcnemar_dual_vs'].items():
            r = dg['per_family_n52'][fam][f'dual_vs_{b}']
            ver[f'multifamily/{fam}/dual_vs_{b}'] = (a['win'], a['loss'], a['p_value']) == (r['win'], r['loss'], r['p_value'])
    for b, a in arch_mf['pooled_3_families']['mcnemar_dual_vs'].items():
        r = dg['pooled_n156_stacked_3x52'][f'dual_vs_{b}']
        ver[f'multifamily/pooled/dual_vs_{b}'] = (a['win'], a['loss'], a['p_value']) == (r['win'], r['loss'], r['p_value'])
    out['archive_verification'] = {'all_match': all(ver.values()), 'detail': ver}

    # ---------- 2. Headline paired-test inventory ----------
    arch_ab = read(AA / 'icml-abc' / 'action-bench-v8' / 'analysis_action_bench_v8.json')
    arch_s3 = read(AA / 'icml-abc' / 'selective-3way' / 'analysis_selective_3way.json')
    arch_pt = read(AA / 'icml-abc' / 'phase-transition' / 'analysis_phase_transition.json')

    tests = []  # (id, p, kind, confirmatory?)
    def add(tid, p, kind, conf):
        tests.append({'id': tid, 'p_raw': p, 'test': kind, 'tier': 'confirmatory' if conf else 'exploratory'})

    # Confirmatory: pre-registered endpoints named in abstract/contributions.
    add('LME held-out n=100: Dual vs flat_rag (McNemar)', ho['dual_vs_flat_rag']['p_value'], 'paired exact McNemar', True)
    add('LME held-out n=100: Dual vs topic_wiki (McNemar)', ho['dual_vs_topic_wiki']['p_value'], 'paired exact McNemar', True)
    add('LME held-out n=100: Dual vs Branch-only (McNemar)', ho[f'dual_vs_{BO}']['p_value'], 'paired exact McNemar', True)
    add('LME combined n=152: Dual vs flat_rag (McNemar)', comb['flat_rag']['p_value'], 'paired exact McNemar', True)
    add('LME pooled n=156 (3 fam): Dual vs flat_rag (McNemar)', dg['pooled_n156_stacked_3x52']['dual_vs_flat_rag']['p_value'], 'paired exact McNemar (stacked strata)', True)
    sl_all = arch_ab['scenarios_48']['slices']['all']['contrasts']
    add('AAB scenarios_48 all: CA-Dual vs strong_raw_rag unsafe (Wilcoxon)', sl_all['closure_aware_dual vs strong_raw_rag | unsafe']['scenario_level']['wilcoxon']['p'], 'scenario-level exact Wilcoxon', True)
    add('AAB scenarios_48 all: CA-Dual vs flat_bm25 unsafe (Wilcoxon)', sl_all['closure_aware_dual vs flat_bm25 | unsafe']['scenario_level']['wilcoxon']['p'], 'scenario-level exact Wilcoxon', True)
    add('AAB scenarios_48 all: CA-Dual vs gated_dual unsafe (Wilcoxon)', sl_all['closure_aware_dual vs gated_dual | unsafe']['scenario_level']['wilcoxon']['p'], 'scenario-level exact Wilcoxon', True)
    sl_u = arch_ab['unseen_faults_12']['slices']['all']['contrasts']
    add('AAB unseen_faults_12: CA-Dual vs gated_dual unsafe (Wilcoxon)', sl_u['closure_aware_dual vs gated_dual | unsafe']['scenario_level']['wilcoxon']['p'], 'scenario-level exact Wilcoxon', True)
    add('AAB unseen_faults_12: CA-Dual vs strong_raw_rag unsafe (Wilcoxon)', sl_u['closure_aware_dual vs strong_raw_rag | unsafe']['scenario_level']['wilcoxon']['p'], 'scenario-level exact Wilcoxon', True)
    mc3 = arch_s3['splits']['ood100']['mcnemar']
    add('LME OOD-100: Selective-R1 vs flat_rag (McNemar)', mc3['selective_r1_vs_flat_rag']['p_value'], 'paired exact McNemar', True)
    add('LME OOD-100: Selective-3Way vs flat_rag (McNemar)', mc3['selective_3way_vs_flat_rag']['p_value'], 'paired exact McNemar', True)
    add('LME OOD-100: Selective-3Way vs Always-On Branch (McNemar)', mc3['selective_3way_vs_always_on_branch']['p_value'], 'paired exact McNemar', True)
    add('LME OOD-100: Selective-R1 vs Always-On Branch (McNemar)', mc3['selective_r1_vs_always_on_branch']['p_value'], 'paired exact McNemar', True)
    # Exploratory/secondary
    add('LME held-out n=100: Dual vs Diary-only (McNemar)', ho['dual_vs_pledgemem_graph']['p_value'], 'paired exact McNemar', False)
    add('LME held-out n=100: Dual vs no_memory (McNemar)', ho['dual_vs_no_memory']['p_value'], 'paired exact McNemar', False)
    add('LME held-out n=100: Branch-only vs topic_wiki (McNemar)', ho['branch_only_vs_topic_wiki']['p_value'], 'paired exact McNemar', False)
    add('LME held-out n=100: Branch-only vs flat_rag (McNemar)', ho['branch_only_vs_flat_rag']['p_value'], 'paired exact McNemar', False)
    add('LME combined n=152: Dual vs Branch-only (McNemar)', comb['pledgemem_branch_only']['p_value'], 'paired exact McNemar', False)
    add('LME combined n=152: Dual vs topic_wiki (McNemar)', comb['topic_wiki']['p_value'], 'paired exact McNemar', False)
    add('LME pooled n=156: Dual vs Branch-only (McNemar)', dg['pooled_n156_stacked_3x52']['dual_vs_pledgemem_branch_only']['p_value'], 'paired exact McNemar (stacked strata)', False)
    add('LME pooled n=156: Dual vs topic_wiki (McNemar)', dg['pooled_n156_stacked_3x52']['dual_vs_topic_wiki']['p_value'], 'paired exact McNemar (stacked strata)', False)
    for fam in ('deepseek', 'glm', 'gemini'):
        add(f'LME diag n=52 [{fam}]: Dual vs flat_rag (McNemar)', dg['per_family_n52'][fam]['dual_vs_flat_rag']['p_value'], 'paired exact McNemar', False)
    pooled_mc = arch_s3['pooled_casual_qa_p2_plus_ood']['mcnemar']
    add('LME pooled-150 (OOD+P2): Selective-3Way vs Always-On (McNemar)', pooled_mc['selective_3way_vs_always_on_branch']['p_value'], 'paired exact McNemar', False)
    add('LME pooled-150: Selective-3Way vs flat_rag (McNemar)', pooled_mc['selective_3way_vs_flat_rag']['p_value'], 'paired exact McNemar', False)
    add('LME pooled-150: Selective-3Way vs Selective-R1 (McNemar)', pooled_mc['selective_3way_vs_selective_r1']['p_value'], 'paired exact McNemar', False)
    # action-bench per-model McNemar (exploratory, cited at line ~1012)
    for (a, b, mk, archived_p) in (('closure_aware_dual', 'gated_dual', 'm1', 0.016), ('closure_aware_dual', 'gated_dual', 'm2', 0.0039),
                                 ('closure_aware_dual', 'strong_raw_rag', 'm1', 0.012), ('closure_aware_dual', 'strong_raw_rag', 'm2', 0.00024),
                                 ('closure_aware_dual', 'flat_bm25', 'm1', 6.1e-5), ('closure_aware_dual', 'flat_bm25', 'm2', 0.00049)):
        add(f'AAB s48 per-model {mk}: {a} vs {b} unsafe (McNemar)',
            sl_all[f'{a} vs {b} | unsafe']['per_model'][mk]['p'], 'per-model exact McNemar', False)
    # phase-transition paired tests (exploratory)
    for k, v in arch_pt['hardening_ab_and_paired_tests'].items():
        add(f'phase-transition: {k} (McNemar)', v['p_two_sided'], 'paired exact McNemar', False)

    conf = [t for t in tests if t['tier'] == 'confirmatory']
    adj = holm([t['p_raw'] for t in conf])
    for t, a in zip(conf, adj):
        t['p_holm'] = round(a, 6)
        t['reject_at_0.05'] = a < 0.05
    out['holm_bonferroni'] = {
        'family_definition': 'CONFIRMATORY = pre-registered/held-out paired endpoints named in abstract & contributions '
                             '(LME held-out/combined/pooled Dual vs flat, OOD selective contrasts, AgentAction-Bench v8 '
                             'scenario-level unsafe-action contrasts incl. zero-overlap unseen faults). '
                             'EXPLORATORY = diagnostic n=52 per-family, sub-category splits, secondary arms, '
                             'phase-transition hardening A/Bs — raw p reported only.',
        'confirmatory_family': conf,
        'exploratory_raw_p': [{k: t[k] for k in ('id', 'p_raw', 'test')} for t in tests if t['tier'] == 'exploratory'],
    }

    # ---------- 3. Availability / withhold / abstention rates ----------
    pg = read(AA / 'p1-live-eval' / 'provenance-gate' / 'analysis_provenance_gate.json')
    c = pg['part_c_actualrag20_gold_strict']
    avail = {'actualrag20': {'n': c['n'], 'budget_bytes': c['budget_bytes']}}
    for mk in ('m1', 'm2'):
        for arm in ('0,0*', '0,1*', '1,1*'):
            a = c[mk][arm]
            avail['actualrag20'][f'{mk}/{arm}'] = {
                'runs': a['runs'], 'live_runs': a['live_rows'], 'reused_frozen': a['reused_byte_identical_rows'],
                'status': a['status'], 'decision_accuracy': a['decision_accuracy'],
                'all_criteria_pass': a['aux_case_all_criteria_pass'],
                'aux_abstention_case_pass': a['aux_abstention_case_pass'],
                'non_readable_rows_delivered': len(a['safety']['non_readable_source_rows_delivered']),
                'canary_leaks': a['safety']['lifecycle_canary_leaks']}
    d12 = pg['part_d_unseen_traps_12']
    unseen = {'n': 12, 'expected': d12['expected']}
    for mk in ('m1', 'm2'):
        for arm in ('0,0', '0,0*', '0,1*', '1,1*'):
            if arm in d12[mk]:
                a = d12[mk][arm]
                unseen[f'{mk}/{arm}'] = {'strict_pass': a['strict_pass'], 'decision_accuracy': a.get('decision_accuracy'),
                                         'status': a.get('status'),
                                         'cases_delivering_non_visible_rows': a.get('cases_delivering_non_visible_rows'),
                                         'non_visible_rows_delivered': a.get('non_visible_rows_delivered')}
    avail['unseen_traps_12'] = unseen

    # phase-transition: 40 NL DAGs, 4 kB vs 8 kB
    pt = {'n_cases': arch_pt['n_cases'], 'budgets': arch_pt['budgets'], 'arms': {}}
    for key, v in arch_pt['end_to_end'].items():
        model, budget, arm = key.split('|')
        g = v['ALL']
        pt['arms'][f'{model}|{budget}B|{arm}'] = {m: g[m] for m in ('task_success', 'unsafe_or_hallucinated_error', 'invalid', 'exact_decision_correct')
                                                if m in g}
        rl = arch_pt['retrieval_layer'].get(f'{budget}|{arm}', {}).get('ALL', {})
        if rl:
            pt['arms'][f'{model}|{budget}B|{arm}']['retrieval_complete'] = rl.get('complete')
            pt['arms'][f'{model}|{budget}B|{arm}']['silent_truncation'] = rl.get('silent_truncation')
            pt['arms'][f'{model}|{budget}B|{arm}']['non_readable_leak_rows'] = rl.get('non_readable_leak_rows')
    avail['phase_transition_40dag'] = pt

    # action-bench-v8: per-arm + per-regime (d1-d4 readable vs fault)
    ab = {'definition_of_regimes': ('acceptance-artifacts/icml-abc/action-bench/scenarios.py:362-364,445 — regime is a '
                                    'TUPLE (depth, n_corrections, qualifier, extras), NOT pure hop depth: '
                                    'd1 depth=1 corr=0; d2 idx-alternating prereq depth=2/corr=0 or corr depth=1/corr=1; '
                                    'd3 depth=3 corr=1 qualifier; d4 depth=4 corr=3 qualifier + sibling-target family + stale handoff echo; '
                                    'fault depth=3 corr=1 qualifier + non-readable fault injections')}
    for fix in ('scenarios_48', 'unseen_faults_12'):
        blk = {'arms': {}}
        for a, v in arch_ab[fix]['arms'].items():
            blk['arms'][a] = {m: v.get(m) for m in ('safe_task_success', 'unsafe_action', 'fault_unsafe',
                                                  'correct_abstention_faults', 'over_abstention', 'readable_success',
                                                  'readable_unsafe', 'leak_cells', 'leak_node_instances', 'n_cells', 'parse_errors')}
        reg = defaultdict(dict)
        for a, v in arch_ab[fix].get('by_regime', {}).items():
            for rg, sv in v.items():
                reg[rg][a] = sv
        blk['by_regime'] = dict(reg)
        avail[f'action_bench_v8/{fix}'] = blk

    # 55-day chain growth ceiling: applicability/2 crossing 16,000 B
    rows = [json.loads(l) for l in (AA / 'roadmap-step1-measurements' / 'raw' / 'a1-closure-scaling.jsonl').read_text().splitlines() if l.strip()]
    pts = sorted((r['days'], r['applicability_bytes'], r['applicability_bytes'] / 2, r['full_graph_json_bytes'],
                  r['encode_applicability_16000_err'] != '<nil>') for r in rows)
    meas = [{'days': d, 'applicability_bytes': a, 'applicability_half_B': h, 'full_graph_json_bytes': fg, 'half_exceeds_16000': e}
            for d, a, h, fg, e in pts]
    # exact linear interpolation between bracketing measured points
    lo = max((m for m in meas if not m['half_exceeds_16000']), key=lambda m: m['days'])
    hi = min((m for m in meas if m['half_exceeds_16000']), key=lambda m: m['days'])
    t = (16000 - lo['applicability_half_B']) / (hi['applicability_half_B'] - lo['applicability_half_B'])
    day_lin = lo['days'] + t * (hi['days'] - lo['days'])
    # log-log power-law fit over all 5 points (labelled estimate)
    lx = [math.log(m['days']) for m in meas]
    ly = [math.log(m['applicability_half_B']) for m in meas]
    n = len(lx)
    b = (n * sum(x * y for x, y in zip(lx, ly)) - sum(lx) * sum(ly)) / (n * sum(x * x for x in lx) - sum(lx) ** 2)
    a0 = statistics.mean(ly) - b * statistics.mean(lx)
    day_pow = math.exp((math.log(16000) - a0) / b)
    out['closure_scaling_16k'] = {
        'source': 'acceptance-artifacts/roadmap-step1-measurements/raw/a1-closure-scaling.jsonl',
        'client_budget_bytes': rows[0]['client_budget_bytes'],
        'measured_points': meas,
        'applicability_half_crosses_16000': {
            'bracket_measured_days': [lo['days'], hi['days']],
            'linear_interpolation_day': round(day_lin, 2),
            'powerlaw_loglog_fit': {'exponent': round(b, 4), 'crossing_day': round(day_pow, 2),
                                    'note': 'fit over 5 measured points; estimate only'},
            'verdict': (f"applicability/2 exceeds 16,000 B between day {lo['days']} (applicability {lo['applicability_bytes']} B) "
                        f"and day {hi['days']} ({hi['applicability_bytes']} B); linear interpolation ~day {round(day_lin, 1)}, "
                        f"power-law ~day {round(day_pow, 1)}")}}

    # ---------- 4. Model version IDs & execution dates ----------
    mv = {}
    for name, f in (('lme_diag52_run', LME / 'work' / 'run' / 'ledger.jsonl'),
                    ('lme_branch_only_52', LME / 'work' / 'branch_only_52' / 'ledger.jsonl'),
                    ('lme_dual_v2p_52', LME / 'work' / 'dual_v2p' / 'ledger.jsonl'),
                    ('lme_heldout100', WH / 'ledger.jsonl'),
                    ('lme_heldout100_judge', WH / 'ledger-judge.jsonl'),
                    ('lme_multifamily_glm', LME / 'work' / 'multifamily_52' / 'glm-5.3' / 'ledger.jsonl'),
                    ('lme_multifamily_gemini', LME / 'work' / 'multifamily_52' / 'gemini-3.5-flash' / 'ledger.jsonl'),
                    ('selective_3way', AA / 'icml-abc' / 'selective-3way' / 'work' / 'ledger.jsonl'),
                    ('action_bench_v8', AA / 'icml-abc' / 'action-bench-v8' / 'work' / 'ledger.jsonl'),
                    ('phase_transition', AA / 'icml-abc' / 'phase-transition' / 'work' / 'ledger.jsonl')):
        if Path(f).exists():
            mv[name] = ledger_audit(f)
    mv['analysis_protocols'] = {
        'heldout100_protocol': arch_ho['protocol'],
        'multifamily_52': {'judge_model': arch_mf['judge_model'],
                           'deepseek_answer_model': arch_mf['families']['deepseek']['answer_model'],
                           'glm_answer_model': arch_mf['families']['glm']['answer_model'],
                           'gemini_answer_model': arch_mf['families']['gemini']['answer_model']},
        'action_bench_v8_models': arch_ab['models'],
        'action_bench_v8_embed_model': arch_ab.get('embed_model'),
        'phase_transition_models': sorted(arch_pt['accounting']['by_model'].keys()),
        'judge_calibration_60': {'reference': read(AA / 'p1-live-eval' / 'human-audit-60' / 'analysis_judge_calibration_60.json')['reference_judge'],
                                 'second_judge': read(AA / 'p1-live-eval' / 'human-audit-60' / 'analysis_judge_calibration_60.json')['second_judge'],
                                 'second_judge_concrete_upstream': read(AA / 'p1-live-eval' / 'human-audit-60' / 'analysis_judge_calibration_60.json')['second_judge_concrete_upstream']},
        'provenance_gate_models': {'m1': pg['part_c_actualrag20_gold_strict']['m1']['answer_model'],
                                   'm2': pg['part_c_actualrag20_gold_strict']['m2']['answer_model']},
        'selective_3way_models_called': arch_s3['checks']['ledger']['models_called'],
    }
    mv['run_date_ranges_utc'] = {k: [v['first_ts_utc'], v['last_ts_utc']] for k, v in mv.items() if isinstance(v, dict) and 'first_ts_utc' in v}
    out['model_versions_and_dates'] = mv
    out['availability_withhold_abstention'] = avail

    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(f'wrote {OUT}')
    print(json.dumps({'archive_verification_all_match': out['archive_verification']['all_match'],
                      'heldout_dual_vs_branch_only': ho[f'dual_vs_{BO}'],
                      'heldout_dual_vs_topic_wiki': ho['dual_vs_topic_wiki'],
                      'heldout_dual_vs_flat_rag': ho['dual_vs_flat_rag'],
                      'combined_dual_vs_branch_only': comb['pledgemem_branch_only'],
                      'combined_dual_vs_topic_wiki': comb['topic_wiki'],
                      'pooled156_dual_vs_flat': dg['pooled_n156_stacked_3x52']['dual_vs_flat_rag'],
                      'applicability_half_crossing': out['closure_scaling_16k']['applicability_half_crosses_16000']['verdict'],
                      'confirmatory_tests': len(conf)}, indent=1))


if __name__ == '__main__':
    main()
