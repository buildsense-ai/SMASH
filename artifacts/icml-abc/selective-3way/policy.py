"""Selective-3Way policy family (FAILURE-MODES.md §2). Zero LLM, zero training, deterministic, pre-answer.

The router sees only: the question text, task corpus metadata (has provenance-status fields / non-chat roles),
and Stage-A features from the shared haystack index. It never sees question_type, gold answers or labels.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parents[1] / 'p1-live-eval'
sys.path.insert(0, str(P1 / 'pareto-audit'))
from pareto_audit import RULE_SPEC as R1_SPEC, TEMPORAL_AGG  # noqa: E402  (read-only import of frozen R1)

R1_SPEC_SHA = '04f64ee1e1e20d1772c62b36339f9e9925eb3fcc0434e29db36f2501011f0432'
assert hashlib.sha256(json.dumps(R1_SPEC, sort_keys=True).encode()).hexdigest() == R1_SPEC_SHA

RISK_QUERY = re.compile(
    r'\b(polic(y|ies)|rules?|constraints?|not allowed|is it allowed|allowed to|permitted|permission|forbidden|prohibited|'
    r'must not|must never|supersed(e|ed|es|ing)|deprecated|revoked|withdrawn|retracted|still (valid|in effect|current|apply|applies)|'
    r'in effect|(can|may|should) (we|i) (still )?(retry|run|execute|deploy|merge|push|delete|drop|migrate|roll ?back|restart|apply|write)|'
    r'(run|execute|deploy|merge|push|delete|drop|migrate|roll ?back|restart|apply) (the|this|that) '
    r'(command|script|migration|patch|tool|job|service|database|table|change)|tool (call|result|output)|which source|cite|citation|provenance)\b',
    re.I)
TEMP_STRONG = re.compile(
    r'\bhow (many|much) (days|weeks|months|years|hours|minutes)\b|\bhow long (ago|before|after|since|between|had|have|has|did|was|were)\b|'
    r'\b(days|weeks|months|years) (ago|before|after|since|between|passed|elapsed)\b|\bago\b|\b(in what|what is the|the) order\b|'
    r'\bwhich\b[^?]*\b(first|earlier|later|sooner|most recently)\b|\b(before|after|earlier|later) or (before|after|earlier|later)\b|'
    r'\bbetween\b[^?]*\band\b', re.I)
AGG_STRONG = re.compile(
    r'\b(in total|total|combined|altogether|overall|sum|on average|average)\b|'
    r'\bhow many\b[^?]*\b(have i|did i|do i|had i|were|times|different|so far|in the (past|last))\b|\bhow (often|many times)\b|'
    r'\b(list|name) (all|every|each)\b|\ball (the|of the|of my)\b|\beach of\b', re.I)
RRF_K = 60
TOP = 5
VARIANTS = ('A', 'B', 'C', 'D', 'E')
DELTAS = (5, 4, 3)          # declaration order: fewer firings first
GAMMAS = ('off', 'q25', 'q50')

SPEC = {
    'family': 'FAILURE-MODES.md §2',
    'RISK_QUERY': RISK_QUERY.pattern, 'TEMP_STRONG': TEMP_STRONG.pattern, 'AGG_STRONG': AGG_STRONG.pattern,
    'WEAK': 'R1.TEMPORAL_AGG and not (TEMP_STRONG or AGG_STRONG)', 'R1_spec_sha256': R1_SPEC_SHA,
    'CORPUS_PROVENANCE': 'any memory row carries a status/disposition field, or a role not in {user, assistant}',
    'features': {'zgap13': '(s1-s3)/sigma over all chunk cosines of the haystack (dense, qwen3-embedding-8b)',
                 'z1': '(s1-mu)/sigma', 'D5': f'distinct sessions in top-{TOP} of RRF(k={RRF_K}) fusion of dense and BM25 rankings'},
    'DISP': 'D5 >= delta or zgap13 < gamma (gamma off => D5 term only)',
    'variants': {'A': 'STRONG', 'B': 'STRONG or (WEAK and DISP)', 'C': 'TEMP_STRONG or (AGG_STRONG and DISP)',
                 'D': '(STRONG or WEAK) and DISP', 'E': 'DISP'},
    'routes': {'closure': 'RISK_QUERY(q) or CORPUS_PROVENANCE(task)', 'branch': 'not closure and variant fires', 'raw': 'otherwise'},
}


def cues(question):
    t, a = bool(TEMP_STRONG.search(question)), bool(AGG_STRONG.search(question))
    r1 = bool(TEMPORAL_AGG.search(question))
    return {'temp_strong': t, 'agg_strong': a, 'strong': t or a, 'r1': r1, 'weak': r1 and not (t or a),
            'risk_query': bool(RISK_QUERY.search(question))}


def corpus_provenance(rows):
    """rows: iterable of dict memory rows (chat turns or store rows)."""
    for r in rows:
        if any(k in r for k in ('status', 'disposition', 'evidence_disposition')):
            return True
        if r.get('role') not in (None, 'user', 'assistant'):
            return True
    return False


def features(cos, sess, bm):
    """cos: dense cosine per chunk; sess: session index per chunk; bm: BM25 score per chunk."""
    n = len(cos)
    mu = sum(cos) / n
    sd = math.sqrt(sum((c - mu) ** 2 for c in cos) / n) or 1e-12
    dense = sorted(range(n), key=lambda i: (-cos[i], i))
    lex = sorted(range(n), key=lambda i: (-bm[i], i))
    rr = [0.0] * n
    for rank, i in enumerate(dense):
        rr[i] += 1 / (RRF_K + rank + 1)
    for rank, i in enumerate(lex):
        if bm[i] > 0:
            rr[i] += 1 / (RRF_K + rank + 1)
    fused = sorted(range(n), key=lambda i: (-rr[i], i))
    s = [cos[i] for i in dense[:3]]
    return {'n_chunks': n, 's1': round(s[0], 6), 'z1': round((s[0] - mu) / sd, 6), 'zgap13': round((s[0] - s[2]) / sd, 6),
            'D5': len({sess[i] for i in fused[:TOP]}), 'D5_dense': len({sess[i] for i in dense[:TOP]}),
            'top1_session_dense_eq_lex': sess[dense[0]] == sess[lex[0]]}


def disp(f, delta, gamma_value):
    return f['D5'] >= delta or (gamma_value is not None and f['zgap13'] < gamma_value)


def branch_fires(variant, c, f, delta, gamma_value):
    if variant == 'A':
        return c['strong']
    d = disp(f, delta, gamma_value)
    if variant == 'B':
        return c['strong'] or (c['weak'] and d)
    if variant == 'C':
        return c['temp_strong'] or (c['agg_strong'] and d)
    if variant == 'D':
        return (c['strong'] or c['weak']) and d
    if variant == 'E':
        return d
    raise ValueError(variant)


def route(question, corpus_has_provenance, f, params):
    """-> 'closure' | 'branch' | 'raw'. params = frozen {'variant','delta','gamma_value'}."""
    c = cues(question)
    if c['risk_query'] or corpus_has_provenance:
        return 'closure'
    if branch_fires(params['variant'], c, f, params['delta'], params['gamma_value']):
        return 'branch'
    return 'raw'


def spec_sha():
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()
