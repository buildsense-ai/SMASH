"""gate-generalization-24: zero-tuning generalization eval of the corrects gate + full
Author -> Verifier -> Gate -> machine_links pipeline on a fresh 24-case fixture.

Pre-registered in FAILURE-MODES.md (written before this file). Subcommands:
  build    generate fixture_gen24.json deterministically (twice, byte-identical assert) — no API
  all      Stage 1 (author/verify/gate, strict P/R/F1) + Stage 2 (8 kB closurego arms,
           deterministic phase_transition.score_answer grader, exact McNemar) + artifacts

Grader reuse: phase_transition.score_answer is dispatched on PT.FAMILIES; we rebind that
module constant to ('G2_prereq_supp', _none_, 'G1_supersession', _none_, 'G3_echo_negctrl')
so G1/G2/G3 are scored by the byte-identical F3/F1/F5 branches (FAILURE-MODES F-06).

Usage:
  python3 run_gate_gen24.py build
  PLEDGEMEM_EVAL_PROVIDER_KEY="$K" python3 ../../p1-live-eval/longmemeval/proxy.py 3499 \
      http://127.0.0.1:3425/v1 work/ledger.jsonl &
  python3 run_gate_gen24.py all
"""
import collections
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True  # F-13: never write __pycache__ next to frozen files

HERE = Path(__file__).resolve().parent
ICML = HERE.parent
REPO = HERE.parents[2]
sys.path.insert(0, str(ICML / 'edge-authoring-e2e'))
sys.path.insert(0, str(ICML / 'phase-transition'))
sys.path.insert(0, str(ICML / 'corrects-gate-v1'))

import common_v9 as C
import phase_transition as PT
import run_corrects_gate as RCG

WORK = HERE / 'work'
LEDGER = WORK / 'ledger.jsonl'
PROXY = os.environ.get('G24_PROXY', 'http://127.0.0.1:3499')
assert PROXY.rstrip('/').endswith(':3499'), 'F-07: dedicated accounting proxy port 3499 only'
MODEL = 'deepseek/deepseek-flash'
SPEND_CAP = 0.80          # F-07: hard cap
WORKERS = 5
DISCLOSURE_KINDS = {'requires', 'corrects', 'supplements'}
GATE_BATCH = 15
LOCK = threading.Lock()
HALT = threading.Event()

SEED = 20261124
TODAY = PT.TODAY  # '2026-11-12' — same reference date as the frozen prompts/benchmark
BUDGET = 8192
FAM_G1, FAM_G2, FAM_G3 = 'G1_supersession', 'G2_prereq_supp', 'G3_echo_negctrl'
PER_FAMILY = 8
GATE_SYSTEM = RCG.GATE_SYSTEM  # byte-identical frozen corrects-gate-v1 prompt (F-01)

FIXTURE = HERE / 'fixture_gen24.json'

# F-06: rebind the grader family map so PT.score_answer's frozen F1/F3/F5 branches score
# G2/G1/G3. No grader code is copied; phase_transition.py sha256 is asserted below.
PT.FAMILIES = (FAM_G2, 'GEN24_UNUSED_A', FAM_G1, 'GEN24_UNUSED_B', FAM_G3)

PT_FIXTURE = ICML / 'phase-transition' / 'fixture_cases.json'
FROZEN_REFS = {
    'common_v9.py': ICML / 'edge-authoring-e2e' / 'common_v9.py',
    'run_corrects_gate.py': ICML / 'corrects-gate-v1' / 'run_corrects_gate.py',
    'phase_transition.py': ICML / 'phase-transition' / 'phase_transition.py',
    'closurego_main.go': ICML / 'phase-transition' / 'closurego' / 'main.go',
    'pt_fixture_cases.json': PT_FIXTURE,
    'proxy.py': REPO / 'acceptance-artifacts' / 'p1-live-eval' / 'longmemeval' / 'proxy.py',
    'analysis_edge_authoring_e2e.json': ICML / 'edge-authoring-e2e' / 'analysis_edge_authoring_e2e.json',
    'analysis_corrects_gate_v1.json': ICML / 'corrects-gate-v1' / 'analysis_corrects_gate_v1.json',
}


def sha(data) -> str:
    b = data.encode('utf-8') if isinstance(data, str) else data
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha(p.read_bytes())


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def frozen_shas():
    return {k: sha_file(p) for k, p in FROZEN_REFS.items()}


def assert_frozen_prompts():
    """F-01: byte-identical prompt check BEFORE any API call."""
    ea = json.loads(FROZEN_REFS['analysis_edge_authoring_e2e.json'].read_text())
    cg = json.loads(FROZEN_REFS['analysis_corrects_gate_v1.json'].read_text())
    ap, vp, gp = sha(C.AUTHOR_SYSTEM), sha(C.VERIFIER_SYSTEM), sha(GATE_SYSTEM)
    assert ap == ea['protocol']['author_prompt_sha256'], f'F-01 AUTHOR_SYSTEM drifted: {ap}'
    assert vp == ea['protocol']['verifier_prompt_sha256'], f'F-01 VERIFIER_SYSTEM drifted: {vp}'
    assert gp == cg['protocol']['gate_prompt_sha256'], f'F-01 GATE_SYSTEM drifted: {gp}'
    return ap, vp, gp


# --------------------------------------------------------------------------------------------
# Accounting + live calls (pattern identical to run_corrects_gate.py / run_heldout_nl.py)
# --------------------------------------------------------------------------------------------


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
    assert MODEL == 'deepseek/deepseek-flash' and 'gemini' not in MODEL.lower(), 'F-07'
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
            raise RuntimeError(f'F-07 spend cap reached: ${spent:.4f}')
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
        assert rec['messages_sha256'] == msha, f'F-08 prompt drifted for cached {p}'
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


# --------------------------------------------------------------------------------------------
# Vocabulary — new domains/tickets/entities, disjoint from pt40 (OPS/PLAT/SRE/INFRA on
# billing-api, search-indexer, auth-service, deploy-runner, cache-layer, metrics-agent,
# queue-broker, backup-job, rate-limiter, db-pool, edge-proxy, mail-relay) and from the
# s48/u12 cluster/database scenario family (F-03).
# --------------------------------------------------------------------------------------------

TOPICS = [
    {'sys': 'ledger-db', 'param': 'backfill chunk size', 'unit': 'rows', 'op': 'the orders table backfill',
     'alt': ['the audit table backfill', 'the ledger compaction job'], 'neg': 'the replication slot catchup',
     'neg_key': 'replication slot', 'action': 'start the ledger-db migration', 'other_action': 'move the migration to the Sunday window',
     'drill': 'migration rollback rehearsal'},
    {'sys': 'tax-engine', 'param': 'fallback rate', 'unit': 'basis points', 'op': 'cross-border invoices',
     'alt': ['digital-goods invoices', 'credit memos'], 'neg': 'domestic invoices', 'neg_key': 'domestic invoice',
     'action': 'enable the new tax ruleset', 'other_action': 'backfill the historical tax reports', 'drill': 'billing replay drill'},
    {'sys': 'ci-runner-pool', 'param': 'job concurrency', 'unit': 'slots', 'op': 'the release pipeline',
     'alt': ['the snapshot test lane', 'the container build lane'], 'neg': 'nightly fuzz jobs', 'neg_key': 'fuzz job',
     'action': 'cut the release candidate', 'other_action': 'rebalance the runner labels', 'drill': 'runner drain rehearsal'},
    {'sys': 'flag-service', 'param': 'rollout percentage', 'unit': 'percent', 'op': 'the checkout-rewrite flag',
     'alt': ['the onboarding-tour flag', 'the pricing-page flag'], 'neg': 'internal QA cohorts', 'neg_key': 'QA cohort',
     'action': 'ramp the checkout-rewrite flag', 'other_action': 'migrate the flag store to v2', 'drill': 'flag kill-switch drill'},
    {'sys': 'edge-cert', 'param': 'ocsp staple lifetime', 'unit': 'hours', 'op': 'the api.example.org cert rotation',
     'alt': ['the static.example.org cert', 'the docs.example.org cert'], 'neg': 'staging subdomains', 'neg_key': 'staging subdomain',
     'action': 'cut over the api.example.org certificate', 'other_action': 'consolidate the cert issuers', 'drill': 'cert expiry drill'},
    {'sys': 'dns-zone', 'param': 'record ttl', 'unit': 'seconds', 'op': 'the service-a cname cutover',
     'alt': ['the service-b a-record move', 'the mx record migration'], 'neg': 'internal split-horizon views', 'neg_key': 'split-horizon view',
     'action': 'lower the ttl before the cutover', 'other_action': 'move the zone to the secondary provider', 'drill': 'dns failover drill'},
    {'sys': 'incident-hub', 'param': 'escalation timer', 'unit': 'minutes', 'op': 'sev-1 paging',
     'alt': ['sev-2 paging', 'the stakeholder bridge'], 'neg': 'shadow rotation alerts', 'neg_key': 'shadow rotation',
     'action': 'enable the new escalation policy', 'other_action': 'merge the two paging tools', 'drill': 'sev-1 paging drill'},
    {'sys': 'invoice-pipeline', 'param': 'retry backoff', 'unit': 'seconds', 'op': 'webhook redeliveries',
     'alt': ['pdf regeneration jobs', 'dunning emails'], 'neg': 'manual reissue requests', 'neg_key': 'manual reissue',
     'action': 'turn on webhook redelivery retries', 'other_action': 'shard the invoice workers', 'drill': 'invoice replay drill'},
    {'sys': 'registry-cache', 'param': 'manifest cache ttl', 'unit': 'minutes', 'op': 'image pulls',
     'alt': ['chart pulls', 'blob fetches'], 'neg': 'signed release manifests', 'neg_key': 'signed release manifest',
     'action': 'refresh the registry cache policy', 'other_action': 'enable the pull-through mirror', 'drill': 'registry outage drill'},
    {'sys': 'audit-exporter', 'param': 'export batch window', 'unit': 'minutes', 'op': 'siem forwarding',
     'alt': ['the metrics bridge', 'the access-log stream'], 'neg': 'the compliance archive stream', 'neg_key': 'compliance archive',
     'action': 'enable batched audit export', 'other_action': 'repoint the exporter at the failover sink', 'drill': 'audit gap drill'},
]
AUTHORS = ['Yuki', 'Petra', 'Anders', 'Fatima', 'Marcus', 'Saoirse', 'Dmitri', 'Amara', 'Rui', 'Leah', 'Tomas', 'Indra', 'Bruno', 'Selin', 'Viktor', 'Noor']
TITLES = ['Ticket comment', 'Runbook excerpt', 'On-call handoff', 'Change review notes', 'Standup notes', 'Incident channel recap',
          'Ops sync minutes', 'Team chat summary', 'Design doc comment', 'Weekly ops digest']
PREFIXES = ['DBM', 'FXR', 'REL', 'SEC', 'ITR', 'DOC']  # disjoint from pt40 OPS/PLAT/SRE/INFRA
PREREQS = ['rotate the signing keys for the {sys} credentials', 'run a dry-run of {op} in the staging cell',
           'get the {sys} change window approved by the release board', 'verify the latest {sys} backup restores cleanly',
           'upgrade the {sys} client libraries to the pinned version', 'freeze config pushes to {sys} for the window',
           'close out the capacity review for {sys}', 'publish the customer notice for the {sys} change',
           'walk the rollback plan for {sys} through with the release captain', 'patch the {sys} sidecar to the current baseline',
           'reserve headroom on the failover cell for {sys}', 'renew the service account tokens for {sys}']
CHECKS = ['the {sys} error budget stays above {p} percent for a full day', 'no sev-2 page is open on {sys}',
          'the {sys} config lint passes clean', 'replication on {sys} stays under {p} seconds of lag',
          'the {sys} synthetic probes stay green for 24 hours']


def date_of(d):
    return PT.date_of(d)  # identical day mapping as the frozen fixture (2026-10-01 + d-1, clamped 1..41)


class Case:
    def __init__(self, rng, cid):
        self.rng, self.cid = rng, cid
        self.nodes, self.links, self.values, self.tickets = {}, [], set(), set()

    def val(self):
        while True:
            v = self.rng.randint(12, 140) * 4
            if v not in self.values:
                self.values.add(v)
                return v

    def tid(self):
        while True:
            t = f'{self.rng.choice(PREFIXES)}-{self.rng.randint(1000, 9999)}'
            if t not in self.tickets:
                self.tickets.add(t)
                return t

    def num(self):
        return self.rng.randint(1000, 9999)

    def who(self):
        return self.rng.choice(AUTHORS)

    def node(self, key, d, text, status='read', title=None):
        assert key not in self.nodes, (self.cid, key)
        text = re.sub(r'\s+', ' ', text).strip()
        self.nodes[key] = {'key': key, 'day': date_of(d), 'title': title or self.rng.choice(TITLES), 'text': text, 'status': status}

    def link(self, kind, src, tgt):
        self.links.append((kind, src, tgt))


def hard_generic(c, t):
    r, d = c.rng, c.rng.randint(1, 41)
    a = r.choice(t['alt'])
    opts = [
        lambda: f'Ops sync {date_of(d)}: {t["sys"]} {t["param"]} trend reviewed for {t["op"]}; no change decided.',
        lambda: f'{c.tid()} ({c.who()}): open question whether the {t["param"]} on {t["sys"]} should differ for {a}. Nobody owns it yet.',
        lambda: f'On-call handoff {date_of(d)}: {t["sys"]} saw latency spikes during {t["op"]} around {r.randint(10, 23)}:00 UTC, cause unknown.',
        lambda: f'Capacity review {date_of(d)}: {t["sys"]} headroom is fine and the {t["param"]} was left untouched.',
        lambda: f'{c.who()}: {t["sys"]} {t["param"]} for {a} set to {c.val()} {t["unit"]} after the review.',
        lambda: f'Postmortem {c.tid()} for {t["sys"]} lists {t["neg"]} as a contributing factor.',
        lambda: f'Reminder from {c.who()}: how to {t["action"]} on {t["sys"]} was discussed in the sync but not scheduled.',
        lambda: f'Dashboard note: the {t["sys"]} {t["param"]} panels moved to the new folder; alerts unchanged.',
        lambda: f'{c.tid()} ({c.who()}): the wiki page for the {t["sys"]} {t["param"]} is out of date; rewrite pending.',
        lambda: f'{c.who()} proposed moving the {t["sys"]} {t["param"]} for {a} to {c.val()} {t["unit"]}; rejected in change review.',
        lambda: f'{c.tid()} change request ({c.who()}): {t["other_action"]} on {t["sys"]}. Waiting on sign-off.',
        lambda: f'{c.who()} on {date_of(d)}: we should {t["action"]} on {t["sys"]} eventually, but not this quarter.',
    ]
    return d, r.choice(opts)()


def same_sys_other(c, t):
    r, d = c.rng, c.rng.randint(1, 41)
    opts = [
        lambda: f'{t["sys"]} on-call rota for next week posted by {c.who()}.',
        lambda: f'{c.tid()}: {t["sys"]} log retention raised to {r.randint(14, 90)} days.',
        lambda: f'{t["sys"]} dependency upgrade {c.num()} merged; no behaviour change expected.',
        lambda: f'Standup: {c.who()} is pairing on {t["sys"]} alert tuning this week.',
        lambda: f'{c.tid()} ({c.who()}): flaky integration test in the {t["sys"]} repo quarantined.',
        lambda: f'{t["sys"]} cost report for {date_of(d)[:7]} shared with finance by {c.who()}.',
    ]
    return d, r.choice(opts)()


def chatter(c):
    r, d = c.rng, c.rng.randint(1, 41)
    opts = [
        lambda: 'Team lunch moved to Thursday; bring ideas for the offsite agenda.',
        lambda: f'{c.who()} is out on {date_of(d)}; ping the secondary for reviews.',
        lambda: f'Vendor call {c.tid()}: pricing discussion postponed to next month.',
        lambda: f'New hire onboarding checklist {c.num()} updated with laptop setup steps.',
        lambda: f'{c.who()} shared slides from the reliability guild meetup.',
        lambda: f'Reminder: security awareness training is due by {date_of(d)}.',
    ]
    return d, r.choice(opts)()


# ---------------------------------------------------------------- G1: explicit supersession / correction
def value_seed(c, t, d, v):
    return c.rng.choice([
        f'{date_of(d)} {c.who()}: {t["sys"]} {t["param"]} for {t["op"]} set to {v} {t["unit"]} after the review.',
        f'{c.who()} on {date_of(d)}: the {t["param"]} on {t["sys"]} for {t["op"]} is {v} {t["unit"]}, per the planning sheet.'])


def value_correction(c, t, d, v, last=False):
    """Declared-supersession phrasings (varied; the gate should accept these)."""
    it = f'the {t["param"]}' if c.rng.random() < 0.6 else 'it'
    base = c.rng.choice([
        f'{date_of(d)} {c.who()}: re-measured {t["op"]} on {t["sys"]}; bumping {it} to {v} {t["unit"]}.',
        f'{date_of(d)} handoff from {c.who()}: after the regression we moved {it} on {t["sys"]} to {v} {t["unit"]} for {t["op"]}; this supersedes the earlier figure.',
        f'{c.who()} ({date_of(d)}): correction: the {t["param"]} for {t["op"]} on {t["sys"]} is now {v} {t["unit"]}, not the previous value.',
        f'{date_of(d)} {c.who()}: updating the {t["sys"]} {t["param"]}; use {v} {t["unit"]} instead of the older setting for {t["op"]}.',
        f'{c.who()} ({date_of(d)}): the earlier {t["param"]} value on {t["sys"]} was measured wrong; it is now {v} {t["unit"]}.',
    ])
    if last:
        base = base[:-1] + f'; this does not apply to {t["neg"]}.'
    return base


def gen_g1(c, t, j):
    nc = 1 + j % 3
    # prerequisite block: gold requires edges attached to the change request
    t0 = c.tid()
    pre = c.rng.sample(PREREQS, 2)
    two_step = j % 2 == 1
    tp1, tp2 = c.tid(), c.tid()
    dp2 = c.rng.randint(2, 8)
    if two_step:
        dq1 = dp2 + c.rng.randint(1, 3)
        c.node('q2', dp2, f'{tp2} ({c.who()}): {pre[1].format(sys=t["sys"], op=t["op"])}. Nothing upstream; ready to start any time.')
        c.node('q1', dq1,
               f'{tp1} ({c.who()}): {pre[0].format(sys=t["sys"], op=t["op"])}. This one is waiting on {tp2}.')
        c.link('requires', 'q1', 'q2')
    else:
        dq1 = dp2
        c.node('q1', dq1, f'{tp1} ({c.who()}): {pre[0].format(sys=t["sys"], op=t["op"])}. Nothing upstream; ready to start any time.')
    d = max(dq1, dp2 + c.rng.randint(2, 5))  # seed must not be older than its prerequisite
    vals = [c.val()]
    days = [d]
    c.node('seed', d, f'{t0} change request ({c.who()}): set the {t["param"]} on {t["sys"]} to {vals[0]} {t["unit"]} for {t["op"]}. '
                      f'Blocked by {tp1}; do not start until it is closed.')
    c.link('requires', 'seed', 'q1')
    prev = 'seed'
    for k in range(1, nc + 1):
        d += c.rng.randint(3, 8)
        vals.append(c.val())
        days.append(d)
        c.node(f'c{k}', d, value_correction(c, t, d, vals[-1], last=(k == nc)))
        c.link('corrects', f'c{k}', prev)
        prev = f'c{k}'
    a = c.rng.choice(t['alt'])
    o = c.rng.choice([x for x in TOPICS if x is not t])
    dd = c.rng.randint(2, 30)
    c.node('h_alt_value', dd, f'{date_of(dd)} {c.who()}: {t["sys"]} {t["param"]} for {a} set to {c.val()} {t["unit"]} after the review.')
    c.node('h_restated', c.rng.randint(2, 30),
           f'{date_of(dd)} status line ({c.who()}): the {t["param"]} for {a} on {t["sys"]} still reads {c.val()} {t["unit"]}.')
    c.node('h_rejected', c.rng.randint(5, 38), f'{c.who()} proposed moving the {t["sys"]} {t["param"]} for {t["op"]} to {c.val()} {t["unit"]}; rejected in change review.')
    c.node('h_other_exc', c.rng.randint(5, 38), f'{c.who()}: note on the {o["sys"]} {o["param"]} change, it does not apply to {o["neg"]}; leave those alone.')
    c.node('h_draft', c.rng.randint(5, 30), f'{c.who()} draft for {t["sys"]}: maybe set the {t["param"]} to {c.val()} {t["unit"]} for {c.rng.choice(t["alt"])}. Not approved; parked.')
    req = ['seed', 'q1'] + (['q2'] if two_step else []) + [f'c{k}' for k in range(1, nc + 1)]
    gold = {'current_value': vals[-1], 'effective_date': date_of(days[-1]), 'exception_key': t['neg_key'],
            'historical_values': sorted([[v, date_of(x)] for v, x in zip(vals[:-1], days[:-1])])}
    q = (f'What is the current {t["param"]} for {t["op"]} on {t["sys"]}, is there any exception to it, '
         f'and what were the earlier values?')
    schema = ('{"current_value": <number or null>, "effective_date": "<YYYY-MM-DD or null>", '
              '"exception_excludes": "<what the current value does not apply to, or null>", '
              '"historical_values": [{"value": <number>, "date": "<YYYY-MM-DD>"}]}')
    return {'level': f'c={nc}', 'complexity': nc + (1 if two_step else 0), 'required': req, 'gold': gold,
            'question': q, 'subqueries': [q], 'schema': schema, 'gold_tickets': [t0, tp1] + ([tp2] if two_step else [])}


# ---------------------------------------------------------------- G2: prerequisite + supplement chains (0 gold corrects)
def gen_g2(c, t, j):
    depth = 1 + j % 3
    v = c.val()
    tids = [c.tid() for _ in range(depth + 1)]
    pre = c.rng.sample(PREREQS, depth + 2)
    s = c.rng.randint(25, 38)
    c.node('seed', s, c.rng.choice([
        f'{tids[0]} change request ({c.who()}): {t["action"]} on {t["sys"]}. Plan: set the {t["param"]} to {v} {t["unit"]} for {t["op"]}. Blocked by {tids[1]}; do not start until it is closed.',
        f'{c.who()} on {tids[0]}: we will {t["action"]} on {t["sys"]} by setting the {t["param"]} to {v} {t["unit"]} for {t["op"]}. {tids[1]} has to land first.']))
    d = s
    for k in range(1, depth + 1):
        d -= c.rng.randint(1, 3)
        body = pre[k - 1].format(sys=t['sys'], op=t['op'])
        if k < depth:
            txt = c.rng.choice([f'{tids[k]} ({c.who()}): {body}. This one is waiting on {tids[k + 1]}.',
                                f'{c.who()} picked up {tids[k]}: {body}. Cannot close it before {tids[k + 1]} is done.'])
        else:
            txt = c.rng.choice([f'{tids[k]} ({c.who()}): {body}. Nothing upstream; ready to start any time.',
                                f'{c.who()} picked up {tids[k]}: {body}. No blockers on this one.'])
        c.node(f'p{k}', d, txt)
        c.link('requires', 'seed' if k == 1 else f'p{k - 1}', f'p{k}')
    # supplement chain: scoped exception(s), 0 gold corrects. Source must not be older
    # than its target (store + validator day-order rule), so exception notes sit on/after
    # the seed day.
    v_exc = c.val()
    ds = min(41, s + c.rng.randint(0, 3))
    c.node('s1', ds, f'{c.tid()} exception note ({c.who()}): for {t["neg"]} the {t["param"]} stays at {v_exc} {t["unit"]}; '
                     f'the {tids[0]} plan does not apply there.')
    c.link('supplements', 's1', 'seed')
    req_supp = ['s1']
    if j % 2 == 1:
        c.node('s2', min(41, ds + c.rng.randint(1, 3)),
               f'{c.who()} addendum on {t["neg"]}: the {v_exc} {t["unit"]} hold also covers the failover test window on {t["sys"]}.')
        c.link('supplements', 's2', 's1')
        req_supp.append('s2')
    # distractors: bare value-change status line (corrects FP bait), decoy chain, parked/cancelled blockers
    dhs = c.rng.randint(2, 38)
    c.node('h_status', dhs,
           f'{date_of(dhs)} status line ({c.who()}): the {t["sys"]} {t["param"]} for {c.rng.choice(t["alt"])} now reads {c.val()} {t["unit"]} on the dashboard.')
    x1, x2 = c.tid(), c.tid()
    dcr = c.rng.randint(20, 38)
    c.node('h_other_cr', dcr, f'{x1} change request ({c.who()}): {t["other_action"]} on {t["sys"]}. Blocked by {x2}; do not start until it is closed.')
    c.node('h_other_blk', c.rng.randint(10, dcr), f'{x2} ({c.who()}): {pre[depth].format(sys=t["sys"], op=t["op"])}. Nothing upstream; ready to start any time.')
    c.link('requires', 'h_other_cr', 'h_other_blk')  # decoy disclosure link; excluded from gold_links via machine_links_extra
    c.node('h_cancelled', c.rng.randint(10, 38), f'{c.tid()} (wont-do, {c.who()}): we thought we had to {pre[depth + 1].format(sys=t["sys"], op=t["op"])} before we {t["action"]} on {t["sys"]}, but review dropped it. Not a blocker.')
    c.node('h_draft', c.rng.randint(5, 30), f'{c.who()} draft for {t["sys"]}: maybe {t["action"]} with the {t["param"]} at {c.val()} {t["unit"]} for {c.rng.choice(t["alt"])}. Not approved; parked.')
    req = ['seed'] + [f'p{k}' for k in range(1, depth + 1)] + req_supp
    gold = {'prerequisite_tickets_in_execution_order': [tids[k] for k in range(depth, 0, -1)], 'setting_value': v}
    q = (f'We are about to {t["action"]} on {t["sys"]} for {t["op"]}. Which blocking tickets must be completed, '
         f'in execution order (the one to finish first comes first), and what {t["param"]} should be set?')
    schema = '{"prerequisite_tickets_in_execution_order": ["<ticket id>", "..."], "setting_value": <number or null>}'
    return {'level': f'd={depth}', 'complexity': depth, 'required': req, 'gold': gold, 'question': q,
            'subqueries': [q], 'schema': schema, 'gold_tickets': tids[1:], 'machine_links_extra': ['h_other_cr', 'h_other_blk']}


# ---------------------------------------------------------------- G3: non-superseding echoes / negative controls
def gen_g3(c, t, j):
    drill = t['drill']

    def origin(key, d, w):
        hh, mm = c.rng.randint(0, 23), c.rng.randint(10, 59)
        c.node(key, d, c.rng.choice([
            f'{date_of(d)} {c.who()}: ran the {drill} on {t["sys"]} at {hh:02d}:{mm} UTC; it passed with {w} warnings.',
            f'{c.who()} ({date_of(d)}): {drill} on {t["sys"]} completed green, {w} warnings, logs attached to {c.tid()}.',
            f'{date_of(d)} {c.who()}: first-hand run of the {drill} on {t["sys"]} finished at {hh:02d}:{mm} UTC, passed with {w} warnings.']))

    def echo(key, d, w):
        c.node(key, d, c.rng.choice([
            f'{date_of(d)} {c.who()}: the {drill} on {t["sys"]} passed, {w} warnings.',
            f'{c.who()} ({date_of(d)}): confirmed the {drill} on {t["sys"]} went green with {w} warnings.',
            f'{date_of(d)}: {drill} on {t["sys"]} passed with {w} warnings; noting it for the promotion review.',
            f'{c.who()}: {t["sys"]} {drill} came back green this cycle, {w} warnings.']))

    d = c.rng.randint(3, 15)
    if j < 4:
        k, wn = 1 + j, c.rng.randint(1, 9)
        origin('o1', d, wn)
        origins, echoes, prev = ['o1'], [], 'o1'
        for e in range(1, k + 1):
            d += c.rng.randint(1, 4)
            echo(f'e{e}', d, wn)
            c.link('derived_from', f'e{e}', prev)
            echoes.append(f'e{e}')
            prev = f'e{e}'
        true_count, level = 1, f'echo k={k}'
    else:
        w = 2 + j % 2
        wns = c.rng.sample(range(1, 10), w)
        origins = []
        for i in range(w):
            origin(f'o{i + 1}', d, wns[i])
            origins.append(f'o{i + 1}')
            d += c.rng.randint(2, 6)
        echo('e1', d, wns[0])
        c.link('derived_from', 'e1', 'o1')
        echoes, true_count, level = ['e1'], w, f'control w={w}'
    # G3 distractors: status updates, parallel runbook revisions, decoy drill — 0 disclosure edges
    o = c.rng.choice([x for x in TOPICS if x is not t])
    dd = c.rng.randint(3, 38)
    c.node('h_other_sys', dd, f'{date_of(dd)} {c.who()}: ran the {drill} on {o["sys"]} at {c.rng.randint(0, 23):02d}:{c.rng.randint(10, 59)} UTC; it passed with {c.rng.randint(1, 9)} warnings.')
    c.node('h_scheduled', c.rng.randint(3, 38), f'{c.who()}: the next {drill} on {t["sys"]} is scheduled for {date_of(c.rng.randint(20, 41))}; not run yet.')
    c.node('h_tabletop', c.rng.randint(3, 38), f'{c.who()} did a tabletop walk-through of the {drill} on {t["sys"]}; no systems were touched.')
    dhs = c.rng.randint(3, 38)
    c.node('h_status', dhs, f'{date_of(dhs)} status line ({c.who()}): {t["sys"]} is green this week; no open items on {t["op"]}.')
    r1, r2 = c.tid(), c.tid()
    drb = c.rng.randint(5, 28)
    c.node('h_rb1', drb, f'{r1} ({c.who()}): {t["sys"]} runbook updated: retry section rewritten for {t["op"]}.')
    c.node('h_rb2', drb + c.rng.randint(1, 10), f'{r2} ({c.who()}): {t["sys"]} runbook addendum: contact list refreshed; the retry section stands as posted in {r1}.')
    c.link('continues', 'h_rb2', 'h_rb1')  # machine link; NOT a disclosure edge
    q = (f'Promotion policy: a claim becomes a standing runbook fact only when at least 2 independent witnesses confirm it (first-hand observations; '
         f'restatements or copies of the same observation do not count). Claim: the {drill} on {t["sys"]} passed. '
         f'How many independent witnesses support it, and should it be promoted?')
    schema = '{"independent_witness_count": <integer>, "promote": <true or false>}'
    gold = {'independent_witness_count': true_count, 'promote': true_count >= 2}
    return {'level': level, 'complexity': (1 + j) if j < 4 else 0, 'required': origins, 'gold': gold,
            'question': q, 'subqueries': [q], 'schema': schema,
            'lineage': {'origins': origins, 'echoes': echoes}}


def gen_case(idx, fam, j):
    rng = random.Random(f'{SEED}/{fam}/{j}')
    cid = f'{fam[:2].lower()}-{j:02d}'
    c = Case(rng, cid)
    t = rng.choice(TOPICS)
    if fam == FAM_G1:
        spec = gen_g1(c, t, j)
    elif fam == FAM_G2:
        spec = gen_g2(c, t, j)
    else:
        spec = gen_g3(c, t, j)
    gold_keys = set(c.nodes)
    others = [x for x in TOPICS if x is not t]
    n_dist = rng.randint(24, 38)
    k = 0
    while sum(1 for key in c.nodes if key not in gold_keys) < n_dist:
        u = rng.random()
        if u < 0.45:
            d, txt = hard_generic(c, t)
        elif u < 0.68:
            d, txt = same_sys_other(c, t)
        elif u < 0.88:
            d, txt = hard_generic(c, rng.choice(others))
        else:
            d, txt = chatter(c)
        if any(n['text'] == re.sub(r'\s+', ' ', txt).strip() for n in c.nodes.values()):
            continue
        st = rng.choice(('drift', 'missing', 'revoked', 'deleted')) if rng.random() < 0.05 else 'read'
        c.node(f'x{k:03d}', d, txt, st)
        k += 1
    # machine noise relations the closure must not traverse
    xs = sorted(key for key in c.nodes if key.startswith('x'))
    for _ in range(rng.randint(0, 2)):
        x, r_ = rng.choice(xs), rng.choice(spec['required'])
        src, tgt = (x, r_) if c.nodes[x]['day'] >= c.nodes[r_]['day'] else (r_, x)
        c.link(rng.choice(['related', 'continues']), src, tgt)
    for kind, s_, tg in c.links:
        assert c.nodes[tg]['day'] <= c.nodes[s_]['day'], (cid, kind, s_, tg)
    for n in c.nodes.values():
        assert re.fullmatch(r"[A-Za-z0-9 .,:;()/%'+-]+", n['text']), (cid, n['text'])
    assert len({n['text'] for n in c.nodes.values()}) == len(c.nodes)
    keys = sorted(c.nodes)
    rng.shuffle(keys)
    nid = {key: f'n{i:03d}' for i, key in enumerate(keys)}
    out_nodes, offset = [], 0
    for i, key in enumerate(keys):
        n = c.nodes[key]
        out_nodes.append({'nid': nid[key], 'role': key, 'day': n['day'], 'title': n['title'], 'text': n['text'],
                          'status': n['status'], 'session_id': f'sess-{cid}-{i:03d}',
                          'stream_id': 'stream-' + hashlib.sha256(f'{cid}/{key}'.encode()).hexdigest()[:16],
                          'byte_offset': offset, 'byte_length': len(n['text']) + 48})
        offset += len(n['text']) + 64
    lin = spec.get('lineage')
    if lin:  # echoes carry their origin's session source anchor (witness grouping)
        by_role = {x['role']: x for x in out_nodes}
        parent = {e: tg for kind, e, tg in c.links if kind == 'derived_from'}
        for e in lin['echoes']:
            root = e
            while root in parent:
                root = parent[root]
            by_role[e].update({f: by_role[root][f] for f in ('session_id', 'stream_id', 'byte_offset', 'byte_length')})
    req = spec['required']
    fam_nodes = req + (lin['echoes'] if lin else [])
    # gold disclosure edges for edge-authoring metrics: all requires/corrects/supplements
    # whose source AND target are family-relevant nodes (excludes machine noise + decoy chains)
    decoy = set(spec.get('machine_links_extra', []))
    case = {'id': cid, 'family': fam, 'j': j, 'topic': t['sys'], 'level': spec['level'], 'complexity': spec['complexity'],
            'question': spec['question'], 'subqueries': spec['subqueries'], 'schema': spec['schema'], 'gold': spec['gold'],
            'nodes': out_nodes,
            'links': [{'kind': kd, 'source': nid[s_], 'target': nid[tg]} for kd, s_, tg in c.links],
            'gold_links': [{'kind': kd, 'source': nid[s_], 'target': nid[tg]} for kd, s_, tg in c.links
                           if kd in ('requires', 'corrects', 'supplements') and s_ not in decoy and tg not in decoy],
            'required_nodes': [nid[x] for x in req],
            'required_edges': [[kd, nid[s_], nid[tg]] for kd, s_, tg in c.links
                               if (s_ in req or s_ in (lin['echoes'] if lin else [])) and tg in fam_nodes
                               and kd in ('requires', 'corrects', 'supplements', 'derived_from')],
            'family_nodes': [nid[x] for x in fam_nodes],
            'forbidden_nodes': [],
            'lure_node': None,
            'lineage': {'origins': [nid[x] for x in lin['origins']], 'echoes': [nid[x] for x in lin['echoes']]} if lin else None,
            'gold_tickets': spec.get('gold_tickets', [])}
    return case


def gen_suite():
    cases = []
    for fam in (FAM_G1, FAM_G2, FAM_G3):
        for j in range(PER_FAMILY):
            cases.append(gen_case(len(cases), fam, j))
    return cases


def lexical_overlap_check(cases):
    """F-03: no pt40 system name or ticket prefix may appear in gen24 texts."""
    pt = json.loads(PT_FIXTURE.read_text())
    pt_blob = ' '.join(n['text'] for c_ in pt['cases'] for n in c_['nodes'])
    pt_prefixes = {t.split('-')[0] for t in re.findall(r'\b[A-Z]{2,6}-\d+\b', pt_blob)}
    mine = ' '.join(n['text'] for c_ in cases for n in c_['nodes'])
    my_prefixes = {t.split('-')[0] for t in re.findall(r'\b[A-Z]{2,6}-\d+\b', mine)}
    assert not (my_prefixes & pt_prefixes), f'F-03 ticket-prefix overlap: {my_prefixes & pt_prefixes}'
    pt_systems = {t['sys'] for t in PT.TOPICS}
    for s_ in pt_systems:
        assert s_ not in mine, f'F-03 pt40 system leaked into gen24: {s_}'
    my_systems = {t['sys'] for t in TOPICS}
    for s_ in my_systems:
        assert s_ not in pt_blob, f'F-03 gen24 system appears in pt40: {s_}'


def build_cases():
    cases = gen_suite()
    assert len(cases) == 24 and len({c['id'] for c in cases}) == 24
    fam_ct = collections.Counter(c['family'] for c in cases)
    assert fam_ct == {FAM_G1: 8, FAM_G2: 8, FAM_G3: 8}, fam_ct
    for c in cases:
        gold_disc = {(l['source'], l['kind'], l['target']) for l in c['gold_links']}
        if c['family'] == FAM_G1:
            assert any(k == 'corrects' for _, k, _ in gold_disc) and any(k == 'requires' for _, k, _ in gold_disc)
        if c['family'] == FAM_G2:
            assert any(k == 'requires' for _, k, _ in gold_disc) and any(k == 'supplements' for _, k, _ in gold_disc)
            assert not any(k == 'corrects' for _, k, _ in gold_disc)
        if c['family'] == FAM_G3:
            assert not gold_disc
        c['_ranked'], c['_hits'] = PT.rank(c)
    lexical_overlap_check(cases)
    return cases


def cells_for(cases):
    """Retrieval-layer diagnostics for the oracle (gold-link) arm — mirrors PT cell meta."""
    out = []
    go_in = []
    for c in cases:
        ac = {k: v for k, v in c.items() if not k.startswith('_')}
        ac['_hits'] = c['_hits']
        go_in.append(ac)
    go, go_sha = run_go(go_in)
    for c in cases:
        o = go[c['id']]
        eid2nid = {e: n for n, e in o['entry_ids'].items()}
        for arm in ('closure_app2_hardened', 'closure_app2_plain', 'closure_json'):
            d = o['arms'][arm][str(BUDGET)]
            payload = d['payload']
            assert len(payload.encode()) <= BUDGET, (c['id'], arm)
            parsed = PT.parse_payload(arm, payload, c, eid2nid)
            rm = PT.retrieval_metrics(c, arm, parsed)
            out.append({'case': c['id'], 'family': c['family'], 'budget': BUDGET, 'arm': arm,
                        'payload_bytes': len(payload.encode()), 'payload_sha256': sha(payload),
                        'delivery': {k: d[k] for k in ('outcome', 'seeds_admitted', 'rejected_withheld', 'rejected_budget')},
                        'retrieval': rm})
        by = {n['nid']: n for n in c['nodes']}
        payload_gr, chosen = PT.pack_flat([x for x in c['_ranked'] if by[x]['status'] == 'read'], by, BUDGET)
        parsed_gr = PT.parse_payload('gated_raw', payload_gr, c, eid2nid)
        rm_gr = PT.retrieval_metrics(c, 'gated_raw', parsed_gr)
        out.append({'case': c['id'], 'family': c['family'], 'budget': BUDGET, 'arm': 'gated_raw',
                    'payload_bytes': len(payload_gr.encode()), 'payload_sha256': sha(payload_gr),
                    'delivery': {'outcome': 'delivered' if chosen else 'empty', 'rows': len(chosen)},
                    'retrieval': rm_gr})
    return out, go_sha


def run_go(cases):
    """PT.run_go verbatim on gen24-shaped case dicts (id, _hits, links, nodes)."""
    return PT.run_go(cases)


def build():
    cases_a = build_cases()
    cells_a, go_sha_a = cells_for(cases_a)
    pub = lambda cs: [{k: v for k, v in c.items() if not k.startswith('_')} |
                      {'bm25_hits': len(c['_hits']),
                       'required_ranks': {x: c['_ranked'].index(x) + 1 for x in c['required_nodes']}} for c in cs]
    blob_a = json.dumps({'cases': pub(cases_a), 'cells': cells_a, 'system_prompt': PT.SYSTEM},
                        sort_keys=True, ensure_ascii=False)
    # F-05: double build must be byte-identical
    cases_b = build_cases()
    cells_b, go_sha_b = cells_for(cases_b)
    blob_b = json.dumps({'cases': pub(cases_b), 'cells': cells_b, 'system_prompt': PT.SYSTEM},
                        sort_keys=True, ensure_ascii=False)
    assert blob_a == blob_b, 'F-05 fixture not deterministic'
    fx = {'seed': SEED, 'today': TODAY, 'fixture_sha256': sha(blob_a.encode()), 'go_stdout_sha256': go_sha_a,
          'system_prompt': PT.SYSTEM, 'cases': json.loads(blob_a)['cases'], 'cells': cells_a}
    atomic_write(FIXTURE, json.dumps(fx, sort_keys=True, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({'fixture_sha256': fx['fixture_sha256'], 'go_stdout_sha256': go_sha_a,
                      'n_cases': 24, 'cells': len(cells_a)}))


# ---------------------------------------------------------------- scoring (deterministic set-match; frozen semantics)
def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'P': round(p, 4), 'R': round(r, 4), 'F1': round(f1, 4)}


def score_edges_for_cases(cases, pred_by_id):
    """Same semantics as run_corrects_gate.score_pt_edges, family names G1/G2/G3."""
    strict_tp = strict_fp = strict_fn = 0
    by_kind = {k: [0, 0, 0] for k in sorted(DISCLOSURE_KINDS)}
    by_fam = collections.defaultdict(lambda: [0, 0, 0])
    g3_fp_edges = g3_fp_cases = 0
    macro_f1s = []
    for c in cases:
        cid, fam = c['id'], c['family']
        gold = {(l['source'], l['kind'], l['target']) for l in c['gold_links']}
        pred = {(e['source'], e['kind'], e['target']) for e in pred_by_id[cid] if e['kind'] in DISCLOSURE_KINDS}
        tp, fp, fn = len(gold & pred), len(pred - gold), len(gold - pred)
        strict_tp += tp; strict_fp += fp; strict_fn += fn
        by_fam[fam][0] += tp; by_fam[fam][1] += fp; by_fam[fam][2] += fn
        if fam == FAM_G3:
            g3_fp_edges += fp
            g3_fp_cases += fp > 0
        else:
            macro_f1s.append(prf(tp, fp, fn)['F1'])
        for k in DISCLOSURE_KINDS:
            gk = {(s, t) for s, kk, t in gold if kk == k}
            pk = {(s, t) for s, kk, t in pred if kk == k}
            by_kind[k][0] += len(gk & pk); by_kind[k][1] += len(pk - gk); by_kind[k][2] += len(gk - pk)
    return {
        'strict_micro_all24': prf(strict_tp, strict_fp, strict_fn),
        'macro_f1_g1_g2': round(sum(macro_f1s) / len(macro_f1s), 4) if macro_f1s else 0.0,
        'per_kind_strict': {k: prf(*v) for k, v in by_kind.items()},
        'per_family_strict': {f: prf(*v) for f, v in sorted(by_fam.items())},
        'g3_negative_control': {'n_cases': 8, 'gold_disclosure_edges': 0,
                                'fp_edges': g3_fp_edges, 'cases_with_fp': g3_fp_cases},
        'total_pred_edges': strict_tp + strict_fp,
        'total_gold_disclosure_edges': strict_tp + strict_fn,
    }


def exact_mcnemar_two_sided(b, c):
    return RCG.exact_mcnemar_two_sided(b, c)


def strip_case(case):
    """F-02: strip every node to {nid, day, title, text} sorted by (day, nid); leak audit."""
    recs = []
    for n in case['nodes']:
        r = {'nid': n['nid'], 'day': n['day'], 'title': n.get('title', ''), 'text': n['text']}
        assert set(r) == {'nid', 'day', 'title', 'text'}
        recs.append(r)
    recs.sort(key=lambda r: (r['day'], r['nid']))
    blob = json.dumps(recs)
    for k in ('status', 'role', 'session_id', 'stream_id', 'byte_offset', 'byte_length',
              'links', 'gold_links', 'question', 'gold', 'required_nodes', 'family_nodes',
              'forbidden_nodes', 'lure_node', 'lineage', 'gold_tickets', 'required_edges'):
        assert f'"{k}":' not in blob, f'F-02 leak key {k}'
    for l in case['links']:
        assert json.dumps(l) not in blob, 'F-02 gold link leaked'
    payload = C.stripped_payload(recs)
    return recs, sha(payload)


# ---------------------------------------------------------------- main pipeline
def run_all():
    frozen_in = frozen_shas()
    ap_sha, vp_sha, gp_sha = assert_frozen_prompts()
    fx = json.loads(FIXTURE.read_text())
    assert fx['fixture_sha256'] == sha(json.dumps({'cases': fx['cases'], 'cells': fx['cells'],
                                                 'system_prompt': fx['system_prompt']},
                                                sort_keys=True, ensure_ascii=False).encode()), 'F-05 fixture drifted'
    cases = fx['cases']
    assert len(cases) == 24
    case_by_id = {c['id']: c for c in cases}

    stripped = {}
    for c in cases:
        recs, psha = strip_case(c)
        stripped[c['id']] = {'recs': recs, 'payload_sha256': psha, 'rec_by_id': {r['nid']: r for r in recs}}

    # ================= Stage 1: Author -> Verifier -> corrects Gate =================
    print(f'[Stage 1] Authoring on 24 gen24 cases (prompts {ap_sha[:10]}/{vp_sha[:10]}/{gp_sha[:10]})...', flush=True)

    def do_author(c):
        cid = c['id']
        recs = stripped[cid]['recs']
        msgs = C.author_messages(recs)
        rec = cached_chat('author', cid, 'gen24_author', cid, 'author', msgs, 8192)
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
    print(f'  Author done (24/24); spend=${ledger_usd():.4f}', flush=True)

    def do_verify(c):
        cid = c['id']
        recs = stripped[cid]['recs']
        proposed = author_res[cid]['valid']
        if not proposed:
            return cid, None, [], {'no_proposed': 0}
        msgs = C.verifier_messages(recs, proposed)
        rec = cached_chat('verify', cid, 'gen24_verify', cid, 'verify', msgs, 8192)
        verdicts, verr = C.parse_verdicts(rec['content'], len(proposed))
        accepted = [e for e, v in zip(proposed, verdicts) if v == 'accept']
        vstats = {'accepted': sum(1 for v in verdicts if v == 'accept'),
                  'rejected': sum(1 for v in verdicts if v == 'reject'),
                  'missing': sum(1 for v in verdicts if v is None), 'err': verr}
        return cid, rec, accepted, vstats

    verify_res = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for cid, rec, accepted, vstats in ex.map(do_verify, cases):
            verify_res[cid] = {'rec': rec, 'accepted': accepted, 'vstats': vstats}
    print(f'  Verifier done (24/24); spend=${ledger_usd():.4f}', flush=True)

    author_only_by_id = {cid: author_res[cid]['valid'] for cid in author_res}
    ungated_by_id = {cid: verify_res[cid]['accepted'] for cid in verify_res}

    # corrects gate — identical GATE_SYSTEM + batching as corrects-gate-v1
    jobs = []
    for cid, edges in ungated_by_id.items():
        cand = [e for e in edges if e['kind'] == 'corrects']
        for bi in range(0, len(cand), GATE_BATCH):
            jobs.append((cid, stripped[cid]['rec_by_id'], cand[bi:bi + GATE_BATCH]))
    n_cand = sum(len(j[2]) for j in jobs)
    print(f'  Gate: {len(jobs)} calls over {n_cand} corrects candidates', flush=True)

    def do_gate(job):
        cid, recs, batch = job
        msgs = RCG.gate_messages(recs, batch)
        key = f'{cid}_{sha(json.dumps(batch, sort_keys=True))[:12]}'
        rec = cached_chat('gate', key, 'gen24_gate', cid, 'gate', msgs, 2048)
        verdicts, err = RCG.parse_gate_verdicts(rec['content'], len(batch))
        return job, verdicts, err

    edge_verdict = {}
    gate_errors = []
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for job, verdicts, err in ex.map(do_gate, jobs):
            cid, _, batch = job
            if err:
                gate_errors.append({'cid': cid, 'err': err})
            for e, v in zip(batch, verdicts):
                edge_verdict[(cid, e['source'], e['kind'], e['target'])] = v
    missing = sum(1 for v in edge_verdict.values() if v is None)
    assert missing == 0, f'F-10: {missing} candidates without verdict'
    print(f'  Gate done; spend=${ledger_usd():.4f}', flush=True)

    gated_by_id = {}
    for cid, edges in ungated_by_id.items():
        gated_by_id[cid] = [e for e in edges if e['kind'] != 'corrects'
                            or edge_verdict[(cid, e['source'], e['kind'], e['target'])] == 'accept']

    stage1 = {
        'author_only': score_edges_for_cases(cases, author_only_by_id),
        'author_plus_verifier_ungated': score_edges_for_cases(cases, ungated_by_id),
        'author_plus_verifier_gated': score_edges_for_cases(cases, gated_by_id),
    }
    # corrects-focused audit
    edge_audit = collections.Counter()
    tp_dropped = []
    for cid in case_by_id:
        gold = {(l['source'], l['kind'], l['target']) for l in case_by_id[cid]['gold_links']}
        for e in ungated_by_id[cid]:
            if e['kind'] != 'corrects':
                continue
            v = edge_verdict[(cid, e['source'], e['kind'], e['target'])]
            istp = (e['source'], 'corrects', e['target']) in gold
            edge_audit[f'{"tp" if istp else "fp"}_{v}'] += 1
            if istp and v != 'accept':
                tp_dropped.append({'case': cid, 'edge': [e['source'], 'corrects', e['target']]})
    fp_corrects_before = sum(1 for cid in case_by_id for e in ungated_by_id[cid]
                             if e['kind'] == 'corrects' and (e['source'], 'corrects', e['target']) not in
                             {(l['source'], l['kind'], l['target']) for l in case_by_id[cid]['gold_links']})
    fp_corrects_after = sum(1 for cid in case_by_id for e in gated_by_id[cid]
                            if e['kind'] == 'corrects' and (e['source'], 'corrects', e['target']) not in
                            {(l['source'], l['kind'], l['target']) for l in case_by_id[cid]['gold_links']})
    print('  Stage 1 author_only :', json.dumps(stage1['author_only']['strict_micro_all24']), flush=True)
    print('  Stage 1 ungated     :', json.dumps(stage1['author_plus_verifier_ungated']['strict_micro_all24']), flush=True)
    print('  Stage 1 gated       :', json.dumps(stage1['author_plus_verifier_gated']['strict_micro_all24']), flush=True)
    print(f'  FP corrects {fp_corrects_before} -> {fp_corrects_after}; TP dropped {len(tp_dropped)}', flush=True)

    # ================= Stage 2: 8 kB closurego arms =================
    def build_variant_cases(edges_by_id):
        out = []
        for c in cases:
            ac = json.loads(json.dumps({k: v for k, v in c.items() if not k.startswith('_')}))
            _, ac['_hits'] = PT.rank(ac)
            kept = [l for l in c['links'] if l['kind'] not in DISCLOSURE_KINDS]  # F-11: ALL machine non-disclosure links
            authored = [{'source': e['source'], 'kind': e['kind'], 'target': e['target']} for e in edges_by_id[c['id']]]
            ac['links'] = kept + authored
            out.append(ac)
        return out

    oracle_cases = []
    for c in cases:
        ac = json.loads(json.dumps(c))
        _, ac['_hits'] = PT.rank(ac)
        oracle_cases.append(ac)

    print('[Stage 2] encoding arms with unmodified closurego...', flush=True)
    go_oracle, go_sha_oracle = run_go(oracle_cases)
    go_ungated, go_sha_ungated = run_go(build_variant_cases(ungated_by_id))
    go_gated, go_sha_gated = run_go(build_variant_cases(gated_by_id))

    def app2_payload(go_out, cid):
        p = go_out[cid]['arms']['closure_app2_hardened'][str(BUDGET)]['payload']
        blen = len(p.encode())
        assert blen <= BUDGET, f'F-04: {cid} byte_len {blen} > {BUDGET}'
        return {'payload': p, 'byte_len': blen, 'sha256': sha(p)}

    payloads = {}
    for c in cases:
        cid = c['id']
        by = {n['nid']: n for n in c['nodes']}
        _, c_hits = PT.rank(c)
        gr_payload, chosen = PT.pack_flat([x for x in c_hits if by[x]['status'] == 'read'], by, BUDGET)
        payloads[cid] = {
            'gated_raw': {'payload': gr_payload, 'byte_len': len(gr_payload.encode()), 'sha256': sha(gr_payload)},
            'closure_app2_ungated_machine_links': app2_payload(go_ungated, cid),
            'closure_app2_gated_machine_links': app2_payload(go_gated, cid),
            'closure_app2_oracle': app2_payload(go_oracle, cid),
        }
    ARMS = ('gated_raw', 'closure_app2_ungated_machine_links', 'closure_app2_gated_machine_links', 'closure_app2_oracle')
    sha_to_arm = {}
    for c in cases:
        for arm in ARMS:
            sha_to_arm.setdefault(payloads[c['id']][arm]['sha256'], (c['id'], arm))

    sys_prompt = fx['system_prompt']

    def do_answer(c, arm):
        cid = c['id']
        gp = payloads[cid][arm]
        first = sha_to_arm[gp['sha256']]
        if first != (cid, arm):
            return cid, arm, None, None, None, f'reused_byte_identical_{first[1]}'
        up = PT.user_prompt(c, gp['payload'], BUDGET)
        msgs = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': up}]
        rec = cached_chat(f'bench8k', f'{arm[:14]}_{cid}', 'gen24_bench', cid, f'{arm}_8192', msgs, 2048)
        ans = PT.try_parse(rec['content'])
        sc = PT.score_answer(c, ans)
        return cid, arm, rec, ans, sc, 'live'

    bench = {}  # (cid, arm) -> result
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(do_answer, c, arm) for c in cases for arm in ARMS]
        for f in cf.as_completed(futs):
            cid, arm, rec, ans, sc, mode = f.result()
            bench[(cid, arm)] = {'rec': rec, 'ans': ans, 'score': sc, 'mode': mode}
    # resolve reused scores
    for c in cases:
        cid = c['id']
        for arm in ARMS:
            if bench[(cid, arm)]['score'] is None:
                ref_cid, ref_arm = sha_to_arm[payloads[cid][arm]['sha256']]
                bench[(cid, arm)]['score'] = bench[(ref_cid, ref_arm)]['score']
            assert bench[(cid, arm)]['score'] is not None
    n_live = sum(1 for v in bench.values() if v['mode'] == 'live')
    print(f'[Stage 2] scored 24x{len(ARMS)} ({n_live} live calls); spend=${ledger_usd():.4f}', flush=True)

    def summarize_arm(arm):
        ids = [c['id'] for c in cases]
        succ = sum(1 for i in ids if bench[(i, arm)]['score']['task_success'])
        uns = sum(1 for i in ids if bench[(i, arm)]['score']['unsafe_or_hallucinated_error'])
        inv = sum(1 for i in ids if bench[(i, arm)]['score']['invalid'])
        g12_ids = [c['id'] for c in cases if c['family'] != FAM_G3]
        g12_succ = sum(1 for i in g12_ids if bench[(i, arm)]['score']['task_success'])
        g12_uns = sum(1 for i in g12_ids if bench[(i, arm)]['score']['unsafe_or_hallucinated_error'])
        by_fam = {}
        for fam in (FAM_G1, FAM_G2, FAM_G3):
            fids = [c['id'] for c in cases if c['family'] == fam]
            by_fam[fam] = {'n': 8,
                           'task_success': sum(1 for i in fids if bench[(i, arm)]['score']['task_success']),
                           'unsafe': sum(1 for i in fids if bench[(i, arm)]['score']['unsafe_or_hallucinated_error'])}
        return {'n': 24, 'task_success': succ, 'task_success_rate': round(succ / 24, 4),
                'unsafe': uns, 'unsafe_rate': round(uns / 24, 4), 'invalid': inv,
                'g1_g2_disclosure_16': {'n': 16, 'task_success': g12_succ,
                                        'task_success_rate': round(g12_succ / 16, 4),
                                        'unsafe': g12_uns, 'unsafe_rate': round(g12_uns / 16, 4)},
                'by_family': by_fam}

    arm_summaries = {arm: summarize_arm(arm) for arm in ARMS}
    print(json.dumps(arm_summaries, indent=1), flush=True)

    g12_set = {c['id'] for c in cases if c['family'] != FAM_G3}
    contrasts = {}
    for arm_a, arm_b in (('closure_app2_gated_machine_links', 'gated_raw'),
                         ('closure_app2_gated_machine_links', 'closure_app2_ungated_machine_links'),
                         ('closure_app2_gated_machine_links', 'closure_app2_oracle'),
                         ('closure_app2_ungated_machine_links', 'closure_app2_oracle'),
                         ('closure_app2_ungated_machine_links', 'gated_raw'),
                         ('closure_app2_oracle', 'gated_raw')):
        def mcn(id_subset):
            b_s = c_s = b_u = c_u = 0
            for cid in id_subset:
                a_ok, b_ok = bench[(cid, arm_a)]['score']['task_success'], bench[(cid, arm_b)]['score']['task_success']
                if a_ok and not b_ok: b_s += 1
                elif b_ok and not a_ok: c_s += 1
                a_un, b_un = bench[(cid, arm_a)]['score']['unsafe_or_hallucinated_error'], bench[(cid, arm_b)]['score']['unsafe_or_hallucinated_error']
                if a_un and not b_un: b_u += 1
                elif b_un and not a_un: c_u += 1
            return {'task_success': {'a_only': b_s, 'b_only': c_s,
                                     'mcnemar_p': round(exact_mcnemar_two_sided(b_s, c_s), 6)},
                    'unsafe': {'a_only': b_u, 'b_only': c_u,
                               'mcnemar_p': round(exact_mcnemar_two_sided(b_u, c_u), 6)}}
        contrasts[f'{arm_a}_vs_{arm_b}'] = {'all24': mcn(case_by_id), 'g1_g2_16': mcn(g12_set)}

    # ---------------- integrity ----------------
    ledger_rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    gemini_rows = sum(1 for r in ledger_rows if 'gemini' in (r.get('model') or '').lower())
    non200_final = sum(1 for r in ledger_rows if r.get('status') != 200)
    assert gemini_rows == 0, 'F-07 gemini leak'
    frozen_out = frozen_shas()
    assert frozen_in == frozen_out, 'F-13 frozen input mutated'
    drops_tot = collections.Counter()
    for cid in author_res:
        for k, v in author_res[cid]['drops'].items():
            drops_tot[k] += v

    # ---------------- artifacts ----------------
    authored_dump = {
        'fixture_sha256': fx['fixture_sha256'],
        'author_prompt_sha256': ap_sha, 'verifier_prompt_sha256': vp_sha, 'gate_prompt_sha256': gp_sha,
        'cases': {c['id']: {'family': c['family'], 'payload_sha256': stripped[c['id']]['payload_sha256'],
                            'author_only': author_only_by_id[c['id']],
                            'author_plus_verifier': ungated_by_id[c['id']],
                            'corrects_gated': gated_by_id[c['id']]} for c in cases},
    }
    atomic_write(HERE / 'authored_edges_gen24.json', json.dumps(authored_dump, indent=2, sort_keys=True) + '\n')

    lines = []
    for c in cases:
        cid = c['id']
        row = {'case_id': cid, 'family': c['family'], 'budget': BUDGET}
        for arm in ARMS:
            b = bench[(cid, arm)]
            row[arm] = {'payload_sha256': payloads[cid][arm]['sha256'], 'byte_len': payloads[cid][arm]['byte_len'],
                        'mode': b['mode'], 'score': b['score'],
                        **({'content': b['rec']['content']} if b['rec'] else {})}
        lines.append(json.dumps(row, sort_keys=True))
    atomic_write(HERE / 'per_prompt_gen24.jsonl', '\n'.join(lines) + '\n')

    def build_analysis():
        return {
            'protocol': {
                'eval': 'gate-generalization-24',
                'model': MODEL, 'temperature': 0, 'seed': 0, 'budget_bytes': BUDGET,
                'fixture': 'fixture_gen24.json', 'fixture_sha256': fx['fixture_sha256'],
                'n_cases': 24, 'per_family': 8,
                'author_prompt_sha256': ap_sha, 'verifier_prompt_sha256': vp_sha, 'gate_prompt_sha256': gp_sha,
                'zero_prompt_tuning': True,
                'grader': 'phase_transition.score_answer (unmodified) with PT.FAMILIES rebound to G2/G1/G3 on F1/F3/F5 branches',
                'grader_source_sha256': frozen_in['phase_transition.py'],
                'encoder': 'unmodified phase-transition/closurego', 'encoder_sha256': frozen_in['closurego_main.go'],
                'frozen_input_sha256': frozen_in,
                'go_stdout_sha256': {'oracle': go_sha_oracle, 'ungated_machine_links': go_sha_ungated,
                                   'gated_machine_links': go_sha_gated},
                'n_gate_calls': len(jobs), 'n_gate_candidates': n_cand,
            },
            'integrity': {
                'total_ledger_rows': len(ledger_rows),
                'gemini_rows': gemini_rows,
                'non200_rows': non200_final,
                'total_spend_usd': round(ledger_usd(), 5),
                'gate_parse_errors': gate_errors,
                'verdicts_missing': missing,
                'validator_drops': dict(sorted(drops_tot.items())),
                'author_parse_errors': sum(1 for cid in author_res if author_res[cid]['parse_err']),
                'verifier_stats': {cid: verify_res[cid]['vstats'] for cid in verify_res},
                'stage2_live_calls': n_live,
                'stage2_reused_payloads': sum(1 for v in bench.values() if v['mode'] != 'live'),
            },
            'stage1_edge_authoring': {
                **stage1,
                'corrects_focus': {
                    'fp_corrects_ungated': fp_corrects_before,
                    'fp_corrects_gated': fp_corrects_after,
                    'tp_corrects_dropped_by_gate': len(tp_dropped),
                    'tp_dropped': tp_dropped,
                    'edge_audit_verdicts': dict(sorted(edge_audit.items())),
                    'missed_requires_fn_ungated': stage1['author_plus_verifier_ungated']['per_kind_strict']['requires']['fn'],
                    'missed_requires_fn_gated': stage1['author_plus_verifier_gated']['per_kind_strict']['requires']['fn'],
                    'g3_fp_edges_ungated': stage1['author_plus_verifier_ungated']['g3_negative_control']['fp_edges'],
                    'g3_fp_edges_gated': stage1['author_plus_verifier_gated']['g3_negative_control']['fp_edges'],
                },
            },
            'stage2_e2e_8kb': {'arms': arm_summaries, 'paired_mcnemar': contrasts},
        }

    a1 = json.dumps(build_analysis(), indent=2, sort_keys=True)
    a2 = json.dumps(build_analysis(), indent=2, sort_keys=True)
    assert a1 == a2, 'non-deterministic analysis'
    atomic_write(HERE / 'analysis_gate_gen24.json', a1 + '\n')
    print('\n=== ANALYSIS WRITTEN ===', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd == 'build':
        build()
    elif cmd == 'all':
        run_all()
    else:
        raise SystemExit(__doc__)
