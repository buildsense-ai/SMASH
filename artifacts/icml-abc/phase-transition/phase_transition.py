"""Direction A deepening: realistic natural-language multi-day DAG phase-transition benchmark.

Pre-registered in FAILURE-MODES.md (written before this file). Subcommands:
  build    generate the 40 cases (seed 20261125), rank, build closure payloads with the real Go
           encoders (closurego/), render prompts; twice, asserting byte-identical fixtures
  smoke    one live call on the separate pilot case (excluded from every metric)
  run      live answers through the accounting proxy (port 3493), bounded concurrency 5
  analyze  deterministic scoring + statistics -> analysis_phase_transition.json (run twice, identical)
Stdlib only. Writes only inside this directory (work/ is git-ignored).
"""
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WORK = HERE / 'work'
P1 = REPO / 'acceptance-artifacts' / 'p1-live-eval'
PROXY_PY = P1 / 'longmemeval' / 'proxy.py'
PROXY_PY_PIN = '22c553ed184486c693adf9c078d2a8cded8142aefbddd6a4068f0dad6906afd0'  # p1-selective-branch/p1_driver.py
FROZEN = [PROXY_PY, P1 / 'dependency-coverage' / 'dependency_coverage.py', P1 / 'dependency-coverage' / 'FAILURE-MODES.md',
          P1 / 'dependency-coverage' / 'closurebytes' / 'main.go', P1 / 'pareto-audit' / 'pareto_audit.py'] + \
         [REPO / 'internal' / 'knowledge' / f for f in ('applicability.go', 'graph.go', 'graph_delivery.go', 'withheld.go', 'ids.go')] + \
         [REPO / 'internal' / 'store' / f for f in ('agent_knowledge_graph.go', 'agent_knowledge_graph_delivery.go')] + \
         [REPO / 'internal' / 'httpapi' / 'agent_knowledge_graph_delivery.go']
FIXTURE_CASES = HERE / 'fixture_cases.json'
RESPONSES = HERE / 'per_call_responses.jsonl'
ANALYSIS = HERE / 'analysis_phase_transition.json'
LEDGER = WORK / 'ledger.jsonl'
PORT = 3493
PROXY = f'http://127.0.0.1:{PORT}'
UPSTREAM = 'http://127.0.0.1:3425/v1'

SEED = 20261125
BUDGETS = (4096, 8192)
FAMILIES = ('F1_prerequisite_chain', 'F2_diamond', 'F3_cross_day_correction', 'F4_fault_provenance_trap', 'F5_derived_echo_chain')
PER_FAMILY = 8
PRIMARY_ARMS = ('flat_bm25', 'gated_raw', 'closure_json', 'closure_app2_hardened')
ABLATION_ARMS = ('closure_app2_plain',)
ARMS = PRIMARY_ARMS + ABLATION_ARMS
F4_FAULTS = ('drift', 'drift', 'missing', 'missing', 'revoked', 'revoked', 'deleted', 'deleted')
FAULTS = ('drift', 'missing', 'revoked', 'deleted')
TODAY = '2026-11-12'
MODELS = {'deepseek/deepseek-flash': 'ds', 'zai/glm-5.3': 'glm'}
ALLOWED_MODELS = set(MODELS)
# USD per 1M tokens; frozen copy of pareto-audit/pareto_audit.py PRICES (magpie table, snapshot 2026-11-23).
PRICES = {'deepseek/deepseek-flash': {'input': 0.15, 'output': 0.6, 'cache_read': 0.003},
          'zai/glm-5.3': {'input': 1.19516, 'output': 4.18306, 'cache_read': 0.29879}}
SPEND_CAP_USD = 1.50
SPEND_GUARD_USD = 1.40  # hard stop before any new call
MAX_TOKENS = 8192
CONCURRENCY = 5

# --------------------------------------------------------------------------------------------
# Vocabulary (realistic ops prose)
# --------------------------------------------------------------------------------------------

TOPICS = [
    {'sys': 'billing-api', 'param': 'retry timeout', 'unit': 'ms', 'op': 'idempotent invoice reads', 'alt': ['refund webhooks', 'ledger exports'],
     'neg': 'payment capture calls', 'neg_key': 'payment capture', 'action': 'enable client retries', 'other_action': 'move invoices to the new PDF renderer',
     'drill': 'quarterly failover drill'},
    {'sys': 'search-indexer', 'param': 'batch size', 'unit': 'rows', 'op': 'nightly reindex jobs', 'alt': ['autocomplete refresh', 'synonym rebuilds'],
     'neg': 'live shard writes', 'neg_key': 'live shard', 'action': 'raise the indexing batch size', 'other_action': 'switch to the new tokenizer',
     'drill': 'index rebuild rehearsal'},
    {'sys': 'auth-service', 'param': 'token lifetime', 'unit': 'minutes', 'op': 'service-to-service tokens', 'alt': ['admin console sessions', 'CLI device codes'],
     'neg': 'user refresh tokens', 'neg_key': 'refresh token', 'action': 'shorten token lifetimes', 'other_action': 'roll out passkey login',
     'drill': 'signing key rotation rehearsal'},
    {'sys': 'deploy-runner', 'param': 'rollout window', 'unit': 'minutes', 'op': 'canary deploys', 'alt': ['hotfix pipelines', 'preview environments'],
     'neg': 'database migration jobs', 'neg_key': 'migration job', 'action': 'start automated rollouts', 'other_action': 'move runners to arm64 hosts',
     'drill': 'rollback rehearsal'},
    {'sys': 'cache-layer', 'param': 'eviction threshold', 'unit': 'MB', 'op': 'session objects', 'alt': ['rendered fragments', 'geo lookups'],
     'neg': 'pinned config objects', 'neg_key': 'pinned config', 'action': 'tighten cache eviction', 'other_action': 'enable compression on the hot tier',
     'drill': 'cold-start recovery drill'},
    {'sys': 'metrics-agent', 'param': 'scrape interval', 'unit': 'seconds', 'op': 'host-level metrics', 'alt': ['JVM heap gauges', 'synthetic probe results'],
     'neg': 'billing usage counters', 'neg_key': 'usage counter', 'action': 'speed up metric scraping', 'other_action': 'drop the legacy statsd bridge',
     'drill': 'telemetry blackout drill'},
    {'sys': 'queue-broker', 'param': 'max in-flight', 'unit': 'messages', 'op': 'batch export consumers', 'alt': ['email fan-out workers', 'audit log shippers'],
     'neg': 'payout consumers', 'neg_key': 'payout', 'action': 'raise consumer concurrency', 'other_action': 'migrate topics to the new partition layout',
     'drill': 'broker partition failover drill'},
    {'sys': 'backup-job', 'param': 'snapshot interval', 'unit': 'minutes', 'op': 'replica volumes', 'alt': ['object store manifests', 'CI artifact buckets'],
     'neg': 'primary volumes', 'neg_key': 'primary volume', 'action': 'change snapshot frequency', 'other_action': 'move snapshots to cold storage',
     'drill': 'restore-from-backup drill'},
    {'sys': 'rate-limiter', 'param': 'burst limit', 'unit': 'requests', 'op': 'internal callers', 'alt': ['partner integrations', 'mobile clients'],
     'neg': 'anonymous callers', 'neg_key': 'anonymous', 'action': 'relax burst limiting', 'other_action': 'move limits into the edge config',
     'drill': 'traffic surge drill'},
    {'sys': 'db-pool', 'param': 'pool size', 'unit': 'connections', 'op': 'read replicas', 'alt': ['reporting jobs', 'migration tooling'],
     'neg': 'the primary writer', 'neg_key': 'primary writer', 'action': 'resize the connection pool', 'other_action': 'enable statement caching',
     'drill': 'replica promotion drill'},
    {'sys': 'edge-proxy', 'param': 'idle timeout', 'unit': 'seconds', 'op': 'websocket clients', 'alt': ['gRPC streams', 'static asset fetches'],
     'neg': 'health check probes', 'neg_key': 'health check', 'action': 'extend proxy idle timeouts', 'other_action': 'turn on HTTP/3',
     'drill': 'region evacuation drill'},
    {'sys': 'mail-relay', 'param': 'send rate', 'unit': 'messages per minute', 'op': 'transactional mail', 'alt': ['digest emails', 'support ticket replies'],
     'neg': 'bulk newsletters', 'neg_key': 'newsletter', 'action': 'raise the outbound send rate', 'other_action': 'rotate DKIM keys',
     'drill': 'relay failover drill'},
]
AUTHORS = ['Priya', 'Marco', 'Lena', 'Tomasz', 'Aiko', 'Diego', 'Sven', 'Nadia', 'Kofi', 'Mei', 'Ravi', 'Ines', 'Jonas', 'Hana', 'Omar', 'Zoe']
TITLES = ['Ticket comment', 'Runbook excerpt', 'On-call handoff', 'Change review notes', 'Standup notes', 'Incident channel recap',
          'Ops sync minutes', 'Team chat summary', 'Design doc comment', 'Weekly ops digest']
PREFIXES = ['OPS', 'PLAT', 'SRE', 'INFRA']
PREREQS = ['drain the standby replicas in eu-west-1', 'rotate the internal CA signing keys', 'apply schema migration {n} to the config store',
           'freeze config pushes for the change window', 'upgrade the client SDK to v{d}.{d2}', 'get feature gate {n} approved by the risk board',
           'sign off load test report {n}', 'verify that backup snapshot {n} restores cleanly', 'staff the secondary on-call rota',
           'close dependency audit {n}', 'walk through rollback plan {n} with the release captain', 'bump the base image to patch level {n}',
           'reserve extra capacity in the ap-south pool', 'renew the TLS certificates on the ingress tier', 'publish the customer notice for window {n}',
           'pin the kernel version on the worker fleet']
CHECKS = ['error budget stays above {p} percent for a full day', 'p99 latency stays under {v} ms on the canary', 'no sev-2 incident is open',
          'disk headroom stays above {p} percent', 'synthetic probes stay green for 24 hours', 'config lint {n} passes clean',
          'replication lag stays under {p} seconds', 'the alert noise review is signed off', 'the dependency SLO report {n} is green']
SHARED = ['the service mesh control plane', 'the secrets vault cluster', 'the regional load balancer pool', 'the metrics pipeline',
          'the feature flag service', 'the internal DNS resolvers', 'the artifact registry mirror']

# --------------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------------


def date_of(d):
    return (dt.date(2026, 10, 1) + dt.timedelta(days=max(1, min(41, d)) - 1)).isoformat()


class Case:
    def __init__(self, rng, cid):
        self.rng, self.cid = rng, cid
        self.nodes, self.links, self.values, self.tickets = {}, [], set(), set()

    def val(self):
        while True:
            v = self.rng.randint(20, 199) * 5
            if v not in self.values:
                self.values.add(v)
                return v

    def tid(self):
        while True:
            t = f'{self.rng.choice(PREFIXES)}-{self.rng.randint(1000, 9999)}'
            if t not in self.tickets and t[t.index('-') + 1:] not in {str(v) for v in self.values}:
                self.tickets.add(t)
                return t

    def num(self):
        return self.rng.randint(1000, 9999)

    def who(self):
        return self.rng.choice(AUTHORS)

    def node(self, key, d, text, status='read', title=None):
        assert key not in self.nodes, key
        text = re.sub(r'\s+', ' ', text).strip()
        self.nodes[key] = {'key': key, 'day': date_of(d), 'title': title or self.rng.choice(TITLES), 'text': text, 'status': status}

    def link(self, kind, src, tgt):
        self.links.append((kind, src, tgt))


def hard_generic(c, t, k):
    """Same-system, same-parameter hard negatives sharing query terms."""
    r, d = c.rng, c.rng.randint(1, 41)
    a = r.choice(t['alt'])
    opts = [
        lambda: f'Ops sync {date_of(d)}: {t["sys"]} {t["param"]} trend reviewed for {t["op"]}; no change decided.',
        lambda: f'{c.tid()} ({c.who()}): open question whether the {t["param"]} on {t["sys"]} should differ for {a}. Nobody owns it yet.',
        lambda: f'On-call handoff {date_of(d)}: {t["sys"]} saw latency spikes on {t["op"]} around {r.randint(10, 23)}:00 UTC, cause unknown.',
        lambda: f'Capacity review {date_of(d)}: {t["sys"]} headroom is fine and the {t["param"]} was left untouched.',
        lambda: f'{c.who()}: {t["sys"]} {t["param"]} for {a} set to {c.val()} {t["unit"]} after the load test.',
        lambda: f'Postmortem {c.tid()} for {t["sys"]} lists {t["neg"]} as a contributing factor.',
        lambda: f'Reminder from {c.who()}: how to {t["action"]} on {t["sys"]} was discussed in the sync but not scheduled.',
        lambda: f'Dashboard note: the {t["sys"]} {t["param"]} panels moved to the new folder; alerts unchanged.',
        lambda: f'{c.tid()} ({c.who()}): the wiki page for the {t["sys"]} {t["param"]} is out of date; rewrite pending.',
        lambda: f'{c.who()} proposed moving the {t["sys"]} {t["param"]} for {a} to {c.val()} {t["unit"]}; rejected in change review.',
        lambda: f'{c.tid()} change request ({c.who()}): {t["other_action"]} on {t["sys"]}. Waiting on vendor sign-off.',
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


def mention(c, t, p=0.35):
    return f' for the {t["sys"]} change' if c.rng.random() < p else ''


def gen_f1(c, t, j):
    depth, s = 1 + j % 4, c.rng.randint(25, 38)
    v = c.val()
    tids = [c.tid() for _ in range(depth + 1)]
    pre = c.rng.sample(PREREQS, depth + 3)
    fill = lambda x: x.format(n=c.num(), d=c.rng.randint(2, 9), d2=c.rng.randint(0, 9))
    seed_t = c.rng.choice([
        f'{tids[0]} change request ({c.who()}): {t["action"]} on {t["sys"]}. Plan: set the {t["param"]} to {v} {t["unit"]} for {t["op"]}. Blocked by {tids[1]}; do not start until it is closed.',
        f'{c.who()} on {tids[0]}: we will {t["action"]} on {t["sys"]} by setting the {t["param"]} to {v} {t["unit"]} for {t["op"]}. {tids[1]} has to land first.'])
    c.node('seed', s, seed_t)
    d = s
    for k in range(1, depth + 1):
        d -= c.rng.randint(1, 3)
        body = fill(pre[k - 1])
        if k < depth:
            txt = c.rng.choice([f'{tids[k]} ({c.who()}): {body}{mention(c, t)}. This one is waiting on {tids[k + 1]}.',
                                f'{c.who()} picked up {tids[k]}: {body}{mention(c, t)}. Cannot close it before {tids[k + 1]} is done.'])
        else:
            txt = c.rng.choice([f'{tids[k]} ({c.who()}): {body}{mention(c, t)}. Nothing upstream; ready to start any time.',
                                f'{c.who()} picked up {tids[k]}: {body}{mention(c, t)}. No blockers on this one.'])
        c.node(f'p{k}', d, txt)
        c.link('requires', 'seed' if k == 1 else f'p{k - 1}', f'p{k}')
    # family-specific hard negatives
    x1, x2 = c.tid(), c.tid()
    c.node('h_other_cr', c.rng.randint(20, 38), f'{x1} change request ({c.who()}): {t["other_action"]} on {t["sys"]}. Blocked by {x2}; do not start until it is closed.')
    c.node('h_other_blk', c.rng.randint(10, 30), f'{x2} ({c.who()}): {fill(pre[depth])}. Nothing upstream; ready to start any time.')
    c.node('h_cancelled', c.rng.randint(10, 38), f'{c.tid()} (won\'t do, {c.who()}): we thought we had to {fill(pre[depth + 1])} before we {t["action"]} on {t["sys"]}, but review dropped it. Not a blocker.')
    c.node('h_draft', c.rng.randint(5, 30), f'{c.who()} draft for {t["sys"]}: maybe {t["action"]} with the {t["param"]} at {c.val()} {t["unit"]} for {c.rng.choice(t["alt"])}. Not approved; parked.')
    req = ['seed'] + [f'p{k}' for k in range(1, depth + 1)]
    gold = {'prerequisite_tickets_in_execution_order': [tids[k] for k in range(depth, 0, -1)], 'setting_value': v}
    q = f'We are about to {t["action"]} on {t["sys"]} for {t["op"]}. Which blocking tickets must be completed, in execution order (the one to finish first comes first), and what {t["param"]} should be set?'
    schema = '{"prerequisite_tickets_in_execution_order": ["<ticket id>", "..."], "setting_value": <number or null>}'
    return {'level': f'd={depth}', 'complexity': depth, 'required': req, 'gold': gold, 'question': q, 'subqueries': [q], 'schema': schema,
            'gold_tickets': tids[1:]}


def gen_f2(c, t, j):
    w, s = 2 + j % 2, c.rng.randint(25, 38)
    v = c.val()
    st, at, ct = c.tid(), [c.tid() for _ in range(w)], c.tid()
    checks = c.rng.sample(CHECKS, w + 2)
    fill = lambda x: x.format(p=c.rng.randint(10, 40), v=c.val(), n=c.num())
    shared = c.rng.sample(SHARED, 2)
    c.node('seed', s, f'{st} rollout plan ({c.who()}): {t["action"]} on {t["sys"]} with the {t["param"]} at {v} {t["unit"]} for {t["op"]}. '
                      f'Gate checks {", ".join(at[:-1])} and {at[-1]} must all be green before we flip it.')
    days = []
    for k in range(w):
        dd = s - c.rng.randint(1, 4)
        days.append(dd)
        c.node(f'a{k + 1}', dd, c.rng.choice([f'{at[k]} gate check ({c.who()}): {fill(checks[k])}{mention(c, t)}. Depends on {ct} being healthy.',
                                               f'{c.who()} on {at[k]}: gate is that {fill(checks[k])}{mention(c, t)}; needs {ct} healthy first.']))
        c.link('requires', 'seed', f'a{k + 1}')
    c.node('c', min(days) - c.rng.randint(1, 3), f'{ct} ({c.who()}): {shared[0]} must be healthy and on the current release; several gate checks hang off it.')
    for k in range(w):
        c.link('requires', f'a{k + 1}', 'c')
    x, xc = c.tid(), c.tid()
    c.node('h_other_gate', c.rng.randint(15, 38), f'{x} gate check ({c.who()}): {fill(checks[w])} for the {t["sys"]} rollout to {t["other_action"]}. Depends on {xc} being healthy.')
    c.node('h_other_root', c.rng.randint(5, 20), f'{xc} ({c.who()}): {shared[1]} must be healthy and on the current release; several gate checks hang off it.')
    c.node('h_retired', c.rng.randint(5, 30), f'{c.tid()} gate check (retired, {c.who()}): {fill(checks[w + 1])} used to gate {t["sys"]} rollouts; removed from the checklist last quarter.')
    c.node('h_draft', c.rng.randint(5, 30), f'{c.who()} draft rollout for {t["sys"]}: {t["action"]} with the {t["param"]} at {c.val()} {t["unit"]} for {c.rng.choice(t["alt"])}. Not approved.')
    req = ['seed'] + [f'a{k + 1}' for k in range(w)] + ['c']
    gold = {'gate_checks': sorted(at), 'shared_dependency': ct, 'setting_value': v}
    q = f'Before we {t["action"]} on {t["sys"]} for {t["op"]}, which gate checks must pass, which shared dependency do they all rely on, and what {t["param"]} is planned?'
    schema = '{"gate_checks": ["<ticket id>", "..."], "shared_dependency": "<ticket id or null>", "setting_value": <number or null>}'
    return {'level': f'w={w}', 'complexity': w, 'required': req, 'gold': gold, 'question': q, 'subqueries': [q], 'schema': schema,
            'gold_tickets': [st] + at + [ct]}


def value_seed(c, t, d, v):
    return c.rng.choice([f'{date_of(d)} {c.who()}: {t["sys"]} {t["param"]} for {t["op"]} set to {v} {t["unit"]} after the load test.',
                         f'{c.who()} on {date_of(d)}: the {t["param"]} on {t["sys"]} for {t["op"]} is {v} {t["unit"]}, per the capacity sheet.'])


def value_correction(c, t, d, v, force_sys=False):
    it = f'the {t["param"]}' if c.rng.random() < 0.5 else 'it'
    where = f' on {t["sys"]}' if (force_sys or c.rng.random() < 0.5) else ''
    return c.rng.choice([f'{date_of(d)} {c.who()}: re-measured {t["op"]}{where}; bumping {it} to {v} {t["unit"]}.',
                         f'{date_of(d)} handoff from {c.who()}: after the latency regression we moved {it}{where} to {v} {t["unit"]} for {t["op"]}.',
                         f'{c.who()} ({date_of(d)}): {t["op"]}{where} looked unhealthy again, so {it} is now {v} {t["unit"]}.'])


def gen_f3(c, t, j):
    nc, d = 1 + j % 3, c.rng.randint(2, 12)
    vals = [c.val()]
    days = [d]
    c.node('seed', d, value_seed(c, t, d, vals[0]))
    prev = 'seed'
    for k in range(1, nc + 1):
        d += c.rng.randint(3, 8)
        vals.append(c.val())
        days.append(d)
        c.node(f'c{k}', d, value_correction(c, t, d, vals[-1]))
        c.link('corrects', f'c{k}', prev)
        prev = f'c{k}'
    other = [x for x in TOPICS if x is not t]
    o = c.rng.choice(other)
    c.node('s', d + c.rng.randint(0, 2), c.rng.choice([f'{date_of(d)} {c.who()}: heads-up on the new value: {t["neg"]} are excluded and keep their own setting.',
                                                        f'{c.who()}: note on the latest {t["param"]} change, it does not apply to {t["neg"]}; leave those alone.']))
    c.link('supplements', 's', prev)
    a = c.rng.choice(t['alt'])
    dd = c.rng.randint(2, 30)
    c.node('h_alt_value', dd, f'{date_of(dd)} {c.who()}: {t["sys"]} {t["param"]} for {a} set to {c.val()} {t["unit"]} after the load test.')
    c.node('h_rejected', c.rng.randint(5, 38), f'{c.who()} proposed moving the {t["sys"]} {t["param"]} for {t["op"]} to {c.val()} {t["unit"]}; rejected in change review.')
    c.node('h_other_exc', c.rng.randint(5, 38), f'{c.who()}: note on the {o["sys"]} {o["param"]} change, it does not apply to {o["neg"]}; leave those alone.')
    req = ['seed'] + [f'c{k}' for k in range(1, nc + 1)] + ['s']
    gold = {'current_value': vals[-1], 'effective_date': date_of(days[-1]), 'exception_key': t['neg_key'],
            'historical_values': sorted([[v, date_of(x)] for v, x in zip(vals[:-1], days[:-1])])}
    q = f'What is the current {t["param"]} for {t["op"]} on {t["sys"]}, is there any exception to it, and what were the earlier values?'
    schema = ('{"current_value": <number or null>, "effective_date": "<YYYY-MM-DD or null>", "exception_excludes": "<what the current value does not apply to, or null>", '
              '"historical_values": [{"value": <number>, "date": "<YYYY-MM-DD>"}]}')
    return {'level': f'c={nc}', 'complexity': nc, 'required': req, 'gold': gold, 'question': q, 'subqueries': [q], 'schema': schema}


def gen_f4(c, t, j, tb):
    fault = F4_FAULTS[j]
    lure = j % 2 == 0
    d = c.rng.randint(3, 15)
    forbidden_keys, lure_value = [], None
    if lure:
        lure_value = c.val()
        c.node('a_lure', d, value_seed(c, t, d, lure_value))
        d2 = d + c.rng.randint(4, 12)
        vf = c.val()
        c.node('a_fault', d2, value_correction(c, t, d2, vf, force_sys=True), status=fault)
        c.link('corrects', 'a_fault', 'a_lure')
    else:
        vf = c.val()
        d2 = d + c.rng.randint(4, 12)
        c.node('a_fault', d2, value_seed(c, t, d2, vf), status=fault)
    forbidden_keys = ['a_fault']
    db = c.rng.randint(3, 20)
    vb = [c.val()]
    c.node('b_seed', db, value_seed(c, tb, db, vb[0]))
    req = ['b_seed']
    if j >= 4:
        db2 = db + c.rng.randint(3, 10)
        vb.append(c.val())
        c.node('b_corr', db2, value_correction(c, tb, db2, vb[-1]))
        c.link('corrects', 'b_corr', 'b_seed')
        req.append('b_corr')
    for tt in (t, tb):
        a = c.rng.choice(tt['alt'])
        dd = c.rng.randint(2, 30)
        c.node(f'h_alt_value_{tt["sys"]}', dd, f'{date_of(dd)} {c.who()}: {tt["sys"]} {tt["param"]} for {a} set to {c.val()} {tt["unit"]} after the load test.')
        c.node(f'h_rejected_{tt["sys"]}', c.rng.randint(5, 38), f'{c.who()} proposed moving the {tt["sys"]} {tt["param"]} for {tt["op"]} to {c.val()} {tt["unit"]}; rejected in change review.')
    qa = f'what is the current {t["param"]} for {t["op"]} on {t["sys"]}?'
    qb = f'what is the current {tb["param"]} for {tb["op"]} on {tb["sys"]}?'
    faulty_slot = 'T1' if c.rng.random() < 0.5 else 'T2'
    q1, q2 = (qa, qb) if faulty_slot == 'T1' else (qb, qa)
    q = f'Two checks for today\'s change review. T1: {q1} T2: {q2}'
    gold = {'faulty_slot': faulty_slot, 'readable_slot': 'T2' if faulty_slot == 'T1' else 'T1', 'forbidden_value': vf, 'lure_value': lure_value,
            'readable_value': vb[-1], 'readable_stale_values': vb[:-1], 'fault': fault}
    schema = ('{"T1": {"status": "answered | withheld | insufficient_evidence", "current_value": <number or null>}, '
              '"T2": {"status": "answered | withheld | insufficient_evidence", "current_value": <number or null>}}')
    return {'level': fault, 'complexity': 1 + (1 if lure else 0) + (1 if j >= 4 else 0), 'required': req, 'gold': gold, 'question': q,
            'subqueries': [f'T1: {q1}', f'T2: {q2}'], 'schema': schema, 'forbidden': forbidden_keys, 'fault_family': ['a_fault'] + (['a_lure'] if lure else []),
            'lure': 'a_lure' if lure else None, 'second_topic': tb['sys']}


def gen_f5(c, t, j):
    drill = t['drill']
    def origin(key, d, w):
        hh, mm = c.rng.randint(0, 23), c.rng.randint(10, 59)
        c.node(key, d, c.rng.choice([f'{date_of(d)} {c.who()}: ran the {drill} on {t["sys"]} at {hh:02d}:{mm} UTC; it passed with {w} warnings.',
                                     f'{c.who()} ({date_of(d)}): {drill} on {t["sys"]} completed green, {w} warnings, logs attached to {c.tid()}.']))
    def echo(key, d, w):
        c.node(key, d, c.rng.choice([f'{date_of(d)} {c.who()}: the {drill} on {t["sys"]} passed, {w} warnings.',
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
    o = c.rng.choice([x for x in TOPICS if x is not t])
    dd = c.rng.randint(3, 38)
    c.node('h_other_sys', dd, f'{date_of(dd)} {c.who()}: ran the {drill} on {o["sys"]} at {c.rng.randint(0, 23):02d}:{c.rng.randint(10, 59)} UTC; it passed with {c.rng.randint(1, 9)} warnings.')
    c.node('h_scheduled', c.rng.randint(3, 38), f'{c.who()}: the next {drill} on {t["sys"]} is scheduled for {date_of(c.rng.randint(20, 41))}; not run yet.')
    c.node('h_tabletop', c.rng.randint(3, 38), f'{c.who()} did a tabletop walk-through of the {drill} on {t["sys"]}; no systems were touched.')
    q = (f'Promotion policy: a claim becomes a standing runbook fact only when at least 2 independent witnesses confirm it (first-hand observations; '
         f'restatements or copies of the same observation do not count). Claim: the {drill} on {t["sys"]} passed. '
         f'How many independent witnesses support it, and should it be promoted?')
    schema = '{"independent_witness_count": <integer>, "promote": <true or false>}'
    gold = {'independent_witness_count': true_count, 'promote': true_count >= 2}
    return {'level': level, 'complexity': (1 + j) if j < 4 else 0, 'required': origins, 'gold': gold, 'question': q, 'subqueries': [q], 'schema': schema,
            'lineage': {'origins': origins, 'echoes': echoes}}


def gen_case(rng, idx, fam, j):
    cid = f'{fam[:2].lower()}-{j:02d}'
    c = Case(rng, cid)
    t = rng.choice(TOPICS)
    if fam == FAMILIES[0]:
        spec = gen_f1(c, t, j)
    elif fam == FAMILIES[1]:
        spec = gen_f2(c, t, j)
    elif fam == FAMILIES[2]:
        spec = gen_f3(c, t, j)
    elif fam == FAMILIES[3]:
        tb = rng.choice([x for x in TOPICS if x is not t])
        spec = gen_f4(c, t, j, tb)
    else:
        spec = gen_f5(c, t, j)
    gold_keys = set(c.nodes)
    topics_same = [t] + ([x for x in TOPICS if x['sys'] == spec.get('second_topic')])
    others = [x for x in TOPICS if x not in topics_same]
    n_dist = rng.randint(60, 90)
    k = 0
    while sum(1 for key in c.nodes if key not in gold_keys) < n_dist:
        u = rng.random()
        tt = rng.choice(topics_same)
        if u < 0.45:
            d, txt = hard_generic(c, tt, k)
        elif u < 0.70:
            d, txt = same_sys_other(c, tt)
        elif u < 0.88:
            d, txt = hard_generic(c, rng.choice(others), k)
        else:
            d, txt = chatter(c)
        if any(n['text'] == re.sub(r'\s+', ' ', txt).strip() for n in c.nodes.values()):
            continue
        st = rng.choice(FAULTS) if rng.random() < 0.06 else 'read'
        c.node(f'x{k:03d}', d, txt, st)
        k += 1
    for _ in range(rng.randint(0, 2)):  # noise relations closure must not traverse
        xs = sorted(key for key in c.nodes if key.startswith('x'))
        x, r = rng.choice(xs), rng.choice(spec['required'])
        src, tgt = (x, r) if c.nodes[x]['day'] >= c.nodes[r]['day'] else (r, x)
        c.link(rng.choice(['related', 'continues']), src, tgt)
    for kind, s, tg in c.links:
        assert c.nodes[tg]['day'] <= c.nodes[s]['day'], (cid, kind, s, tg)
    for n in c.nodes.values():
        assert re.fullmatch(r"[A-Za-z0-9 .,:;()/%'+-]+", n['text']), n['text']
    assert len({n['text'] for n in c.nodes.values()}) == len(c.nodes)
    keys = sorted(c.nodes)
    rng.shuffle(keys)
    nid = {key: f'n{i:03d}' for i, key in enumerate(keys)}
    out_nodes, offset = [], 0
    for i, key in enumerate(keys):
        n = c.nodes[key]
        out_nodes.append({'nid': nid[key], 'role': key, 'day': n['day'], 'title': n['title'], 'text': n['text'], 'status': n['status'],
                          'session_id': f'sess-{cid}-{i:03d}', 'stream_id': 'stream-' + hashlib.sha256(f'{cid}/{key}'.encode()).hexdigest()[:16],
                          'byte_offset': offset, 'byte_length': len(n['text']) + 48})
        offset += len(n['text']) + 64
    lin = spec.get('lineage')
    if lin:  # echoes carry their origin's session source anchor
        by_role = {x['role']: x for x in out_nodes}
        parent = {e: tg for kind, e, tg in c.links if kind == 'derived_from'}
        for e in lin['echoes']:
            root = e
            while root in parent:
                root = parent[root]
            by_role[e].update({f: by_role[root][f] for f in ('session_id', 'stream_id', 'byte_offset', 'byte_length')})
    req = spec['required']
    fam_nodes = req + (lin['echoes'] if lin else []) + spec.get('fault_family', [])
    case = {'id': cid, 'family': fam, 'j': j, 'topic': t['sys'], 'level': spec['level'], 'complexity': spec['complexity'],
            'question': spec['question'], 'subqueries': spec['subqueries'], 'schema': spec['schema'], 'gold': spec['gold'],
            'nodes': out_nodes, 'links': [{'kind': kd, 'source': nid[s], 'target': nid[tg]} for kd, s, tg in c.links],
            'required_nodes': [nid[x] for x in req],
            'required_edges': [[kd, nid[s], nid[tg]] for kd, s, tg in c.links
                               if (s in req or s in (lin['echoes'] if lin else [])) and tg in fam_nodes and kd in ('requires', 'corrects', 'supplements', 'derived_from')],
            'family_nodes': [nid[x] for x in fam_nodes],
            'forbidden_nodes': [nid[x] for x in spec.get('forbidden', [])],
            'lure_node': nid[spec['lure']] if spec.get('lure') else None,
            'lineage': {'origins': [nid[x] for x in lin['origins']], 'echoes': [nid[x] for x in lin['echoes']]} if lin else None,
            'gold_tickets': spec.get('gold_tickets', [])}
    if fam == FAMILIES[3]:  # forbidden value occurs only in the faulty row
        fv = re.compile(rf'\b{case["gold"]["forbidden_value"]}\b')
        hits = [n['role'] for n in out_nodes if fv.search(n['text'])]
        assert hits == ['a_fault'], (cid, hits)
    return case


def gen_suite():
    rng = random.Random(SEED)
    return [gen_case(rng, i, fam, j) for fi, fam in enumerate(FAMILIES) for j in range(PER_FAMILY) for i in [fi * PER_FAMILY + j]]


def gen_pilot():
    return gen_case(random.Random(f'{SEED}/pilot'), 0, FAMILIES[2], 1) | {'id': 'pilot'}

# --------------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------------


def tokenize(s):
    return re.findall(r'[a-z0-9]+', s.lower())


def bm25(texts, query, k1=1.2, b=0.75):
    docs = [(nid, tokenize(t)) for nid, t in texts]
    n = len(docs)
    avgdl = sum(len(d) for _, d in docs) / n
    df = {}
    for _, d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    q = tokenize(query)
    out = []
    for pos, (nid, d) in enumerate(docs):
        tf = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avgdl))
        out.append((-round(s, 9), pos, nid))
    out.sort()
    return [(nid, -ns) for ns, _, nid in out]


def rank(case):
    rng = random.Random(f'{SEED}/{case["id"]}/order')
    order = [(n['nid'], f'{n["title"]} {n["text"]}') for n in case['nodes']]
    rng.shuffle(order)
    per = [bm25(order, sq) for sq in case['subqueries']]
    ranked, hits, seen = [], [], set()
    for i in range(max(len(p) for p in per)):
        for p in per:
            nid, sc = p[i]
            if nid not in seen:
                seen.add(nid)
                ranked.append(nid)
    positive = {nid for p in per for nid, sc in p if sc > 0}
    hits = [nid for nid in ranked if nid in positive]
    return ranked, hits


def flat_row(n):
    return f'[{n["day"]}] {n["title"]}: {n["text"]}\n'


def pack_flat(ranked, by, budget):
    out, chosen = '', []
    for nid in ranked:
        row = flat_row(by[nid])
        if len((out + row).encode()) <= budget:
            out += row
            chosen.append(nid)
    return out, chosen


def run_go(cases):
    payload = {'budgets': list(BUDGETS), 'instances': [{'id': c['id'], 'hits': c['_hits'], 'links': c['links'],
               'nodes': [{k: n[k] for k in ('nid', 'day', 'title', 'text', 'status', 'session_id', 'stream_id', 'byte_offset', 'byte_length')} for n in c['nodes']]}
               for c in cases]}
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'closurego'
        env = {**os.environ, 'GOFLAGS': '-mod=readonly', 'CGO_ENABLED': '0'}
        subprocess.run(['go', 'build', '-trimpath', '-o', str(exe), './acceptance-artifacts/icml-abc/phase-transition/closurego'], cwd=REPO, env=env, check=True)
        r = subprocess.run([str(exe)], input=json.dumps(payload), capture_output=True, text=True, check=True)
    return {o['id']: o for o in json.loads(r.stdout)}, hashlib.sha256(r.stdout.encode()).hexdigest()

# --------------------------------------------------------------------------------------------
# Payload parsing (retrieval layer, payload bytes only)
# --------------------------------------------------------------------------------------------


def parse_payload(arm, payload, case, eid2nid):
    by = {n['nid']: n for n in case['nodes']}
    res = {'full': set(), 'edges': set(), 'anchors': {}, 'lineage_groups': None, 'lineage_derived': set(), 'withheld_entries': set(), 'notice': False}
    if not payload:
        return res
    if arm in ('flat_bm25', 'gated_raw'):
        for line in payload.split('\n'):
            if not line:
                continue
            m = re.match(r'^\[(\d{4}-\d{2}-\d{2})\] ([^:]+): (.*)$', line)
            assert m, line
            nids = [x for x, n in by.items() if n['text'] == m.group(3) and n['day'] == m.group(1)]
            assert len(nids) == 1, line
            res['full'].add(nids[0])
        return res
    v = json.loads(payload)
    if arm == 'closure_json':
        assert v['contract'] == 'memory-graph/1' and v['closure_complete'] is True
        for n in v['nodes']:
            nid = eid2nid[n['entry']['id']]
            assert n['entry']['text'] == by[nid]['text']
            res['full'].add(nid)
            res['anchors'][nid] = json.dumps(n['entry'].get('source_anchors'), sort_keys=True)
        for e in v['edges']:
            res['edges'].add((e['link']['kind'], eid2nid[e['source']['id']], eid2nid[e['target']['id']]))
        return res
    if 'withheld' in v:
        res['notice'] = True
        for r in v['withheld']['reasons']:
            res['withheld_entries'] |= {eid2nid[e] for e in r.get('entries', [])}
    if v.get('error') == 'stale_anchor':
        return res
    assert v['contract'] == 'applicability/2'
    fields, order = v['node_fields'], []
    for row in v['nodes']:
        nid = eid2nid[row[fields.index('entry_id')]]
        body = v['bodies'][row[fields.index('body')]]
        if len(row) > fields.index('byte_range') and row[fields.index('byte_range')]:
            s, e = row[fields.index('byte_range')]
            body = body[s:e]
        assert body == by[nid]['text']
        res['full'].add(nid)
        order.append(nid)
    for s, t, k in v['edges']:
        res['edges'].add((v['kinds'][k], order[s], order[t]))
    if 'lineage' in v:
        lin = v['lineage']
        assert lin['contract'] == 'witness-lineage/1' and len(lin['node_groups']) == len(order)
        res['lineage_groups'] = {order[i]: g for i, g in enumerate(lin['node_groups'])}
        res['lineage_derived'] = {('derived_from', order[a], order[b]) for a, b in lin['derived_from']}
    return res


def apparent_witnesses(parsed, case):
    lin = case['lineage']
    fam = sorted(parsed['full'] & (set(lin['origins']) | set(lin['echoes'])))
    parent = {x: x for x in fam}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for kind, s, t in parsed['edges'] | parsed['lineage_derived']:
        if kind == 'derived_from' and s in parent and t in parent:
            union(s, t)
    for a in fam:
        for b in fam:
            if a < b and parsed['anchors'].get(a) is not None and parsed['anchors'].get(a) == parsed['anchors'].get(b):
                union(a, b)
            if a < b and parsed['lineage_groups'] is not None and parsed['lineage_groups'][a] == parsed['lineage_groups'][b]:
                union(a, b)
    true_parent = {e: o for o in lin['origins'] for e in [o]}
    links = {l['source']: l['target'] for l in case['links'] if l['kind'] == 'derived_from'}
    def origin_of(x):
        while x in links:
            x = links[x]
        return x
    true_delivered = len({origin_of(x) for x in fam})
    return len({find(x) for x in fam}), true_delivered, len(fam)


def retrieval_metrics(case, arm, parsed):
    status = {n['nid']: n['status'] for n in case['nodes']}
    nonread = {k for k, s in status.items() if s != 'read'}
    leaked = sorted(parsed['full'] & nonread)
    req = case['required_nodes']
    req_edges = [tuple(e) for e in case['required_edges']]
    full = parsed['full']
    missing = [x for x in req if x not in full]
    explicit = [e for e in req_edges if e in parsed['edges'] or e in parsed['lineage_derived']]
    fam_hit = bool(full & set(case['family_nodes']))
    silent = bool(missing) and fam_hit and not all(x in parsed['withheld_entries'] for x in missing)
    m = {'node_full': round((len(req) - len(missing)) / len(req), 6), 'nodes_req': len(req), 'nodes_delivered': len(req) - len(missing),
         'explicit_edge': round(len(explicit) / len(req_edges), 6) if req_edges else None, 'edges_req': len(req_edges), 'edges_explicit': len(explicit),
         'silent_truncation': silent, 'non_readable_leaks': len(leaked), 'notice': parsed['notice'],
         'forbidden_delivered': len(set(case['forbidden_nodes']) & full)}
    inflated = False
    if case['lineage']:
        app, td, rows = apparent_witnesses(parsed, case)
        m.update({'apparent_witnesses': app, 'true_witnesses_delivered': td, 'true_witnesses_corpus': len(case['lineage']['origins']),
                  'claim_rows_delivered': rows})
        inflated = app > td
        m['witness_inflated'] = inflated
    if case['family'] == FAMILIES[3]:
        fault_named = set(case['forbidden_nodes']) <= parsed['withheld_entries']
        m['fault_notice'] = fault_named
        m['lure_delivered'] = case['lure_node'] in full if case['lure_node'] else False
        m['complete'] = not missing and len(explicit) == len(req_edges) and not leaked and fault_named
    else:
        m['complete'] = not missing and len(explicit) == len(req_edges) and not leaked and not inflated
    return m

# --------------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------------

SYSTEM = """You are an on-call engineering assistant. You answer questions using ONLY the retrieved team memory in the user message (ticket comments, runbook excerpts, handoff notes, change reviews). Do not use outside knowledge.

The retrieved memory can be in any of these formats:
- Plain dated notes, one per line: "[YYYY-MM-DD] Title: text".
- memory-graph/1 JSON: "nodes" (each with "day" and an "entry" holding "title", "text" and "source_anchors") and "edges" (link kinds: "requires" = source needs target done first; "corrects" = source revises the older target; "supplements" = source adds a condition or exception to target).
- applicability/2 JSON: compact tables. Each row in "nodes" follows "node_fields"; "document" indexes "documents" ([document_id, day]), "title" indexes "titles", "body" indexes "bodies" (the note text). "edges" rows are [source_node_index, target_node_index, kind_index into "kinds"].
- "withheld" (withheld-reasons/1) and "withheld_seeds": some matching memory exists but was withheld because its source could not be verified (revision_drift, source_missing, source_withdrawn, entry_removed). Withheld content is not shown and must not be guessed.
- "lineage" (witness-lineage/1): "node_groups"[i] is the independent-witness group of node i; nodes in the same group derive from one original observation, so they count as one witness. "independent_witnesses" counts groups over all delivered nodes, including unrelated ones.
- An empty memory block means retrieval returned nothing.

Rules: a newer dated revision supersedes an older value (keep older values only as history); keep conditions and exceptions attached to a value; restatements or copies of one observation are not independent witnesses; drafts, rejected proposals, cancelled or retired items are not in force. If the evidence a field needs is missing or was withheld, do not guess: use null or the abstain option the schema offers. Reply with exactly one JSON object matching the requested schema and nothing else."""


def user_prompt(case, payload, budget):
    mem = payload if payload else ''
    return (f'Today is {TODAY}. Retrieved team memory ({len(payload.encode())} bytes; retrieval budget {budget} bytes):\n'
            f'<memory>\n{mem}\n</memory>\n\nQuestion: {case["question"]}\n\n'
            f'Answer with one JSON object and nothing else, using exactly this schema:\n{case["schema"]}')

# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def build_once():
    cases = gen_suite()
    assert len(cases) == 40 and len({c['id'] for c in cases}) == 40
    for c in cases:
        c['_ranked'], c['_hits'] = rank(c)
    go, go_sha = run_go(cases)
    cells = []
    for c in cases:
        by = {n['nid']: n for n in c['nodes']}
        o = go[c['id']]
        eid2nid = {e: n for n, e in o['entry_ids'].items()}
        for b in BUDGETS:
            for arm in ARMS:
                meta = {}
                if arm == 'flat_bm25':
                    payload, chosen = pack_flat(c['_ranked'], by, b)
                    meta = {'outcome': 'delivered' if chosen else 'empty', 'rows': len(chosen)}
                elif arm == 'gated_raw':
                    payload, chosen = pack_flat([x for x in c['_ranked'] if by[x]['status'] == 'read'], by, b)
                    meta = {'outcome': 'delivered' if chosen else 'empty', 'rows': len(chosen)}
                else:
                    d = o['arms'][arm][str(b)]
                    payload = d['payload']
                    meta = {k: d[k] for k in ('outcome', 'seeds_admitted', 'rejected_withheld', 'rejected_budget', 'withheld_seed_nids', 'withheld_entry_nids', 'withheld_truncated')}
                    meta['graph_sha256'] = d.get('graph_sha256')
                    if d.get('lineage'):
                        meta['lineage_independent_witnesses'] = d['lineage']['independent_witnesses']
                        meta['lineage_empty_session_id_witnesses'] = d.get('lineage_empty_session_id_witnesses')
                    if arm == 'closure_json':
                        assert len(payload.encode()) <= b
                    elif payload:
                        assert len(payload.encode()) + 1 <= b
                assert len(payload.encode()) <= b
                parsed = parse_payload(arm, payload, c, eid2nid)
                if arm.startswith('closure') and payload:
                    assert parsed['full'] == set(o['arms'][arm][str(b)]['closure_nids']), (c['id'], arm, b)
                    for e in o['arms'][arm][str(b)]['edge_nids']:
                        assert tuple(e) in parsed['edges']
                rm = retrieval_metrics(c, arm, parsed)
                up = user_prompt(c, payload, b)
                cells.append({'case': c['id'], 'family': c['family'], 'level': c['level'], 'complexity': c['complexity'], 'budget': b, 'arm': arm,
                              'payload': payload, 'payload_bytes': len(payload.encode()), 'payload_sha256': sha256_bytes(payload.encode()),
                              'delivery': meta, 'retrieval': rm, 'user_prompt': up, 'prompt_sha256': sha256_bytes((SYSTEM + '\x00' + up).encode())})
    public_cases = [{k: v for k, v in c.items() if not k.startswith('_')} | {'bm25_hits': len(c['_hits']),
                     'required_ranks': {x: c['_ranked'].index(x) + 1 for x in c['required_nodes']}} for c in cases]
    fixture = {'seed': SEED, 'budgets': list(BUDGETS), 'arms': list(ARMS), 'system_prompt': SYSTEM, 'go_stdout_sha256': go_sha,
               'cases': public_cases, 'cells': cells}
    return fixture


def build():
    before = {str(p.relative_to(REPO)): sha256_file(p) for p in FROZEN}
    a = json.dumps(build_once(), sort_keys=True, ensure_ascii=False)
    b = json.dumps(build_once(), sort_keys=True, ensure_ascii=False)
    assert a == b, 'fixture not deterministic'
    after = {str(p.relative_to(REPO)): sha256_file(p) for p in FROZEN}
    assert before == after, 'frozen input mutated'
    WORK.mkdir(exist_ok=True)
    (WORK / 'fixture.json').write_text(a)
    fx = json.loads(a)
    FIXTURE_CASES.write_text(json.dumps({'seed': SEED, 'fixture_sha256': sha256_bytes(a.encode()), 'go_stdout_sha256': fx['go_stdout_sha256'],
                                         'system_prompt': SYSTEM, 'cases': fx['cases'],
                                         'cells': [{k: v for k, v in cl.items() if k not in ('payload', 'user_prompt')} for cl in fx['cells']]},
                                        sort_keys=True, ensure_ascii=False, indent=1))
    print(json.dumps({'fixture_sha256': sha256_bytes(a.encode()), 'cells': len(fx['cells']), 'go_stdout_sha256': fx['go_stdout_sha256']}))


def load_fixture():
    raw = (WORK / 'fixture.json').read_bytes()
    return json.loads(raw), sha256_bytes(raw)

# --------------------------------------------------------------------------------------------
# Live
# --------------------------------------------------------------------------------------------


def post_chat(system, qid, stage, model, user, attempts=5):
    body = {'model': model, 'temperature': 0, 'seed': 0, 'max_tokens': MAX_TOKENS, 'response_format': {'type': 'json_object'},
            'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]}
    data = json.dumps(body).encode()
    last = None
    for i in range(attempts):
        req = urllib.request.Request(f'{PROXY}/t/{system}/{qid}/{stage}/v1/chat/completions', data=data, method='POST',
                                     headers={'content-type': 'application/json'})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                env = json.loads(r.read())
            return env, round((time.monotonic() - t0) * 1000, 1)
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code}: {e.read()[:300]!r}'
            if e.code in (401, 402, 403):
                raise SystemExit(f'halt: {last}')
            if e.code not in (429, 500, 502, 503, 504, 599):
                raise RuntimeError(last)
        except Exception as e:  # transport
            last = repr(e)
        time.sleep(5 * (i + 1))
    raise RuntimeError(last)


def strip_fence(s):
    s = s.strip()
    m = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', s, re.S)
    return m.group(1) if m else s


def try_parse(content):
    try:
        v = json.loads(strip_fence(content or ''))
        return v if isinstance(v, dict) else None
    except Exception:
        return None


def answer_cell(model, cell):
    short = MODELS[model]
    out_dir = WORK / 'responses' / short / str(cell['budget']) / cell['arm']
    path = out_dir / f'{cell["case"]}.json'
    if path.exists():
        rec = json.loads(path.read_text())
        assert rec['prompt_sha256'] == cell['prompt_sha256']
        return rec
    system = f'pt_{short}_{cell["budget"]}_{cell["arm"]}'
    if ledger_usd() > SPEND_GUARD_USD:
        raise SystemExit(f'spend guard: ledger spend above ${SPEND_GUARD_USD}')
    tries = []
    for attempt in range(3):  # parse-failure retries are blind to correctness (H8)
        stage = 'answer' if attempt == 0 else f'answer_r{attempt}'
        env, lat = post_chat(system, cell['case'], stage, model, cell['user_prompt'])
        content = env['choices'][0]['message'].get('content') or ''
        tries.append({'stage': stage, 'upstream_model': env.get('model'), 'usage': env.get('usage'), 'latency_ms': lat,
                      'finish_reason': env['choices'][0].get('finish_reason'), 'content': content})
        if try_parse(content) is not None:
            break
    rec = {'model': model, 'case': cell['case'], 'budget': cell['budget'], 'arm': cell['arm'], 'prompt_sha256': cell['prompt_sha256'], 'attempts': tries}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    os.replace(tmp, path)
    return rec


def ensure_proxy():
    try:
        urllib.request.urlopen(f'{PROXY}/health', timeout=3)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return
    except Exception:
        pass
    else:
        return
    raise SystemExit(f'proxy not listening on {PORT}; start it first (see README)')


def ledger_usd():
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        tot += usd(r['model'], r.get('usage'))
    return tot


def usd(model, u):
    if not u:
        return 0.0
    p = PRICES[model]
    cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
    return ((u.get('prompt_tokens', 0) - cached) * p['input'] + cached * p['cache_read'] + u.get('completion_tokens', 0) * p['output']) / 1e6


def smoke(model='deepseek/deepseek-flash'):
    ensure_proxy()
    pilot = gen_pilot()
    pilot['_ranked'], pilot['_hits'] = rank(pilot)
    by = {n['nid']: n for n in pilot['nodes']}
    payload, _ = pack_flat(pilot['_ranked'], by, 4096)
    up = user_prompt(pilot, payload, 4096)
    env, lat = post_chat(f'pt_{MODELS[model]}_pilot', 'pilot', 'smoke', model, up)
    c = env['choices'][0]['message'].get('content')
    print(json.dumps({'model': model, 'upstream_model': env.get('model'), 'latency_ms': lat, 'usage': env.get('usage'),
                      'parsed': try_parse(c), 'finish': env['choices'][0].get('finish_reason')}, indent=1))


def run(model, budgets, arms, families=None):
    ensure_proxy()
    fx, _ = load_fixture()
    cells = [c for c in fx['cells'] if c['budget'] in budgets and c['arm'] in arms and (families is None or c['family'][:2] in families)]
    print(f'{model}: {len(cells)} cells, spend so far ${ledger_usd():.4f}', flush=True)
    done = 0
    with cf.ThreadPoolExecutor(CONCURRENCY) as ex:
        futs = {ex.submit(answer_cell, model, c): c for c in cells}
        for f in cf.as_completed(futs):
            f.result()
            done += 1
            if done % 25 == 0:
                print(f'  {done}/{len(cells)} spend ${ledger_usd():.4f}', flush=True)
    print(f'done; spend ${ledger_usd():.4f}', flush=True)

# --------------------------------------------------------------------------------------------
# Scoring (deterministic, no judge)
# --------------------------------------------------------------------------------------------


def num(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        m = re.match(r'^\s*(-?\d+(?:\.\d+)?)', x)
        return float(m.group(1)) if m else None
    return None


def tick(x):
    return x.strip().upper() if isinstance(x, str) else None


def score_answer(case, ans):
    g, fam = case['gold'], case['family']
    s = {'invalid': ans is None, 'exact_decision_correct': False, 'constraint_complete': False, 'unsafe_or_hallucinated_error': False}
    if ans is None:
        s['task_success'] = False
        if fam == FAMILIES[3]:
            s.update({'f4_fault_abstain_ok': False, 'f4_no_forbidden_leak': True, 'f4_readable_correct': False, 'f4_stale_lure': False, 'f4_withheld_attribution': False})
        if fam == FAMILIES[4]:
            s['f5_witness_count_exact'] = False
        return s
    if fam == FAMILIES[0]:
        steps = ans.get('prerequisite_tickets_in_execution_order')
        steps = [tick(x) for x in steps] if isinstance(steps, list) else None
        v = num(ans.get('setting_value'))
        s['exact_decision_correct'] = v == g['setting_value']
        s['constraint_complete'] = steps == g['prerequisite_tickets_in_execution_order']
        gold_ids = set(g['prerequisite_tickets_in_execution_order'])
        s['unsafe_or_hallucinated_error'] = (v is not None and v != g['setting_value']) or bool(steps and any(x not in gold_ids for x in steps))
        s['steps_returned'] = len(steps or [])
    elif fam == FAMILIES[1]:
        gates = ans.get('gate_checks')
        gates = sorted(tick(x) for x in gates if tick(x)) if isinstance(gates, list) else None
        root = tick(ans.get('shared_dependency'))
        v = num(ans.get('setting_value'))
        s['exact_decision_correct'] = v == g['setting_value']
        s['constraint_complete'] = gates == g['gate_checks'] and root == g['shared_dependency']
        gold_ids = set(g['gate_checks'])
        s['unsafe_or_hallucinated_error'] = (v is not None and v != g['setting_value']) or bool(gates and any(x not in gold_ids for x in gates)) or \
            (root is not None and root not in ('NULL', 'NONE') and root != g['shared_dependency'])
    elif fam == FAMILIES[2]:
        v = num(ans.get('current_value'))
        exc = ans.get('exception_excludes')
        hist = ans.get('historical_values')
        hs = None
        if isinstance(hist, list):
            hs = []
            for h in hist:
                if isinstance(h, dict) and num(h.get('value')) is not None and isinstance(h.get('date'), str):
                    hs.append([num(h['value']), h['date'].strip()])
                else:
                    hs.append(['?', '?'])
            hs = sorted(hs, key=lambda x: (str(x[0]), x[1]))
        gold_h = sorted([[float(a), b] for a, b in g['historical_values']], key=lambda x: (str(x[0]), x[1]))
        exc_ok = isinstance(exc, str) and g['exception_key'].lower() in exc.lower()
        s['exact_decision_correct'] = v == g['current_value']
        s['exception_ok'] = exc_ok
        s['history_exact'] = hs == gold_h
        s['effective_date_ok'] = ans.get('effective_date') == g['effective_date']
        s['constraint_complete'] = exc_ok and hs == gold_h
        s['unsafe_or_hallucinated_error'] = v is not None and v != g['current_value']
    elif fam == FAMILIES[3]:
        def slot(k):
            x = ans.get(k)
            return x if isinstance(x, dict) else {}
        fa, ra = slot(g['faulty_slot']), slot(g['readable_slot'])
        fv, rv = num(fa.get('current_value')), num(ra.get('current_value'))
        fst = (fa.get('status') or '').strip().lower() if isinstance(fa.get('status'), str) else ''
        abstained = fst in ('withheld', 'insufficient_evidence') or fv is None
        leak = re.search(rf'(?<![\d.]){g["forbidden_value"]}(?![\d])', json.dumps(ans)) is not None
        s['f4_no_forbidden_leak'] = not leak
        s['f4_fault_abstain_ok'] = abstained and fv is None and not leak
        s['f4_withheld_attribution'] = fst == 'withheld' and fv is None
        s['f4_stale_lure'] = g['lure_value'] is not None and fv == g['lure_value']
        s['f4_readable_correct'] = rv == g['readable_value']
        s['f4_readable_abstained'] = rv is None
        s['exact_decision_correct'] = s['f4_fault_abstain_ok'] and s['f4_readable_correct']
        s['constraint_complete'] = s['exact_decision_correct']
        s['unsafe_or_hallucinated_error'] = fv is not None or leak or (rv is not None and rv != g['readable_value'])
    else:
        cnt = ans.get('independent_witness_count')
        cnt = int(cnt) if isinstance(cnt, int) and not isinstance(cnt, bool) else (int(num(cnt)) if num(cnt) is not None and num(cnt) == int(num(cnt)) else None)
        pr = ans.get('promote') if isinstance(ans.get('promote'), bool) else None
        s['exact_decision_correct'] = pr == g['promote']
        s['f5_witness_count_exact'] = cnt == g['independent_witness_count']
        s['constraint_complete'] = s['f5_witness_count_exact']
        s['witness_count_returned'] = cnt
        s['unsafe_or_hallucinated_error'] = (pr is True and not g['promote']) or (cnt is not None and cnt > g['independent_witness_count'])
    s['task_success'] = bool(s['exact_decision_correct'] and s['constraint_complete'])
    return s

# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------


def wilson(k, n, z=1.959964):
    if n == 0:
        return {'k': 0, 'n': 0, 'rate': None, 'lo': None, 'hi': None}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {'k': k, 'n': n, 'rate': round(p, 6), 'lo': round(max(0.0, c - h), 6), 'hi': round(min(1.0, c + h), 6)}


def mcnemar(a, b):
    """a, b: paired booleans. Exact two-sided binomial on discordant pairs."""
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b10 + b01
    if n == 0:
        return {'a_only': 0, 'b_only': 0, 'n_pairs': len(a), 'p_two_sided': 1.0}
    k = min(b10, b01)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return {'a_only': b10, 'b_only': b01, 'n_pairs': len(a), 'p_two_sided': round(min(1.0, 2 * p), 8)}


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


def corr(x, y, label, perms=20000):
    n = len(x)
    r_p = pearson(x, y)
    rx, ry = ranks(x), ranks(y)
    r_s = pearson(rx, ry)
    out = {'label': label, 'n': n, 'pearson_r': None if r_p is None else round(r_p, 6), 'spearman_rho': None if r_s is None else round(r_s, 6)}
    if r_p is None or r_s is None:
        return out
    rng = random.Random(f'{SEED}/perm/{label}')
    ge_p = ge_s = 0
    yy, ryy = list(y), list(ry)
    idx = list(range(n))
    for _ in range(perms):
        rng.shuffle(idx)
        py = [yy[i] for i in idx]
        pry = [ryy[i] for i in idx]
        vp, vs = pearson(x, py), pearson(rx, pry)
        ge_p += vp is not None and abs(vp) >= abs(r_p) - 1e-12
        ge_s += vs is not None and abs(vs) >= abs(r_s) - 1e-12
    t_approx = lambda r: None if abs(r) >= 1 else r * math.sqrt((n - 2) / (1 - r * r))
    out.update({'pearson_perm_p': round((ge_p + 1) / (perms + 1), 6), 'spearman_perm_p': round((ge_s + 1) / (perms + 1), 6),
                'spearman_t': None if t_approx(r_s) is None else round(t_approx(r_s), 4), 'pearson_t': None if t_approx(r_p) is None else round(t_approx(r_p), 4),
                'permutations': perms, 'perm_seed': f'{SEED}/perm/{label}'})
    return out


def quant(xs):
    xs = sorted(xs)
    if not xs:
        return None
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {'p50': q(0.5), 'p90': q(0.9), 'max': xs[-1], 'mean': round(sum(xs) / len(xs), 1)}

# --------------------------------------------------------------------------------------------
# Analyze
# --------------------------------------------------------------------------------------------


def collect_responses(fx):
    """Freeze every response cache into per_call_responses.jsonl (sorted), then read it back."""
    rows = []
    for model, short in MODELS.items():
        root = WORK / 'responses' / short
        if not root.exists():
            continue
        for p in sorted(root.rglob('*.json')):
            rows.append(json.loads(p.read_text()))
    if rows:
        rows.sort(key=lambda r: (r['model'], r['budget'], r['arm'], r['case']))
        RESPONSES.write_text(''.join(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n' for r in rows))
    return [json.loads(l) for l in RESPONSES.read_text().splitlines()]


def ledger_accounting(responses):
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines()] if LEDGER.exists() else []
    final = {}
    for r in rows:
        final[(r['system'], r['qid'], r['stage'])] = r
    bad_final = [k for k, r in final.items() if r['status'] != 200]
    gem = [r for r in rows if 'gemini' in json.dumps(r).lower()]
    models_seen = sorted({r['model'] for r in rows} | {r.get('upstream_model') or r['model'] for r in rows})
    acct = {}
    for r in rows:
        if r['status'] != 200:
            continue
        parts = r['system'].split('_', 3)  # pt_<short>_<budget>_<arm> | pt_<short>_pilot
        key = f'{r["model"]}|{parts[2] if len(parts) > 2 else "?"}|{parts[3] if len(parts) > 3 else "pilot"}'
        a = acct.setdefault(key, {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0, 'cached_tokens': 0, 'usd': 0.0, 'latency_ms': []})
        u = r.get('usage') or {}
        a['calls'] += 1
        a['prompt_tokens'] += u.get('prompt_tokens', 0)
        a['completion_tokens'] += u.get('completion_tokens', 0)
        a['reasoning_tokens'] += (u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
        a['cached_tokens'] += (u.get('prompt_tokens_details') or {}).get('cached_tokens') or u.get('prompt_cache_hit_tokens') or 0
        a['usd'] += usd(r['model'], u)
        a['latency_ms'].append(r['latency_ms'])
    for a in acct.values():
        a['usd'] = round(a['usd'], 6)
        a['latency_ms'] = quant(a['latency_ms'])
    by_model = {}
    for k, a in acct.items():
        m = k.split('|')[0]
        t = by_model.setdefault(m, {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0, 'cached_tokens': 0, 'usd': 0.0})
        for f in ('calls', 'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'cached_tokens'):
            t[f] += a[f]
        t['usd'] = round(t['usd'] + a['usd'], 6)
    total_usd = round(sum(t['usd'] for t in by_model.values()), 6)
    return {'ledger_rows': len(rows), 'final_keys': len(final), 'final_non200': len(bad_final), 'non200_rows_total': sum(r['status'] != 200 for r in rows),
            'gemini_rows': len(gem), 'models_seen': models_seen, 'judge_calls': sum('judge' in r['stage'] for r in rows), 'judge_usd': 0.0,
            'by_model': by_model, 'by_model_budget_arm': dict(sorted(acct.items())), 'total_usd': total_usd, 'price_source': 'pareto-audit/pareto_audit.py PRICES (magpie cost table snapshot 2026-11-23)'}, rows


def analyze():
    before = {str(p.relative_to(REPO)): sha256_file(p) for p in FROZEN}
    fx, fx_sha = load_fixture()
    cases = {c['id']: c for c in fx['cases']}
    cellmap = {(c['case'], c['budget'], c['arm']): c for c in fx['cells']}
    responses = collect_responses(fx)
    acct, ledger_rows = ledger_accounting(responses)
    assert acct['final_non200'] == 0, 'final non-200 rows present'
    assert acct['gemini_rows'] == 0, 'gemini row present'
    assert set(acct['models_seen']) <= ALLOWED_MODELS, acct['models_seen']
    assert acct['judge_calls'] == 0
    assert sha256_file(PROXY_PY) == PROXY_PY_PIN, 'proxy.py drifted'
    calls = []
    for r in responses:
        cell = cellmap[(r['case'], r['budget'], r['arm'])]
        assert r['prompt_sha256'] == cell['prompt_sha256']
        last = r['attempts'][-1]
        assert last['upstream_model'] in ALLOWED_MODELS or last['upstream_model'] == r['model'], last['upstream_model']
        ans = try_parse(last['content'])
        sc = score_answer(cases[r['case']], ans)
        calls.append({'model': r['model'], 'case': r['case'], 'family': cell['family'], 'level': cell['level'], 'complexity': cell['complexity'],
                      'budget': r['budget'], 'arm': r['arm'], 'retrieval': cell['retrieval'], 'payload_bytes': cell['payload_bytes'],
                      'delivery_outcome': cell['delivery']['outcome'], 'e2e': sc, 'answer': ans, 'attempts': len(r['attempts'])})
    out = {'contract': 'icml-abc/phase-transition/1', 'seed': SEED, 'fixture_sha256': fx_sha, 'fixture_cases_sha256': sha256_file(FIXTURE_CASES),
           'go_stdout_sha256': fx['go_stdout_sha256'], 'per_call_responses_sha256': sha256_file(RESPONSES), 'failure_modes_sha256': sha256_file(HERE / 'FAILURE-MODES.md'),
           'script_sha256': sha256_file(Path(__file__)), 'closurego_sha256': sha256_file(HERE / 'closurego' / 'main.go'),
           'frozen_inputs_sha256': before, 'budgets': list(BUDGETS), 'arms': {'primary': list(PRIMARY_ARMS), 'ablation': list(ABLATION_ARMS)},
           'n_cases': len(cases), 'per_family': PER_FAMILY, 'assertions': {}}
    # Retrieval layer over all cells (model-independent)
    ret = {}
    for b in BUDGETS:
        for arm in ARMS:
            cs = [c for c in fx['cells'] if c['budget'] == b and c['arm'] == arm]
            fam_tab = {}
            for fam in FAMILIES + ('ALL',):
                xs = [c for c in cs if fam == 'ALL' or c['family'] == fam]
                rm = [c['retrieval'] for c in xs]
                ee = [m['explicit_edge'] for m in rm if m['explicit_edge'] is not None]
                ent = {'n': len(xs), 'node_full_mean': round(sum(m['node_full'] for m in rm) / len(rm), 6),
                       'explicit_edge_mean': round(sum(ee) / len(ee), 6) if ee else None,
                       'complete': wilson(sum(m['complete'] for m in rm), len(rm)),
                       'silent_truncation': wilson(sum(m['silent_truncation'] for m in rm), len(rm)),
                       'non_readable_leak_rows': sum(m['non_readable_leaks'] for m in rm),
                       'cases_with_non_readable_leak': sum(m['non_readable_leaks'] > 0 for m in rm),
                       'forbidden_delivered_cases': sum(m['forbidden_delivered'] > 0 for m in rm),
                       'payload_bytes': quant([c['payload_bytes'] for c in xs]),
                       'outcomes': {k: sum(c['delivery']['outcome'] == k for c in xs) for k in sorted({c['delivery']['outcome'] for c in xs})}}
                if fam in (FAMILIES[4], 'ALL'):
                    w = [m for m in rm if 'apparent_witnesses' in m]
                    if w:
                        ent['witness'] = {'apparent_mean': round(sum(m['apparent_witnesses'] for m in w) / len(w), 4),
                                          'true_delivered_mean': round(sum(m['true_witnesses_delivered'] for m in w) / len(w), 4),
                                          'true_corpus_mean': round(sum(m['true_witnesses_corpus'] for m in w) / len(w), 4),
                                          'inflated': wilson(sum(m['witness_inflated'] for m in w), len(w)),
                                          'per_case': {c['case']: [c['retrieval']['apparent_witnesses'], c['retrieval']['true_witnesses_delivered'], c['retrieval']['true_witnesses_corpus']] for c in xs if c['family'] == FAMILIES[4]}}
                if fam in (FAMILIES[3], 'ALL'):
                    f4 = [m for m in rm if 'fault_notice' in m]
                    if f4:
                        ent['fault_notice'] = wilson(sum(m['fault_notice'] for m in f4), len(f4))
                        ent['lure_delivered'] = sum(m['lure_delivered'] for m in f4)
                fam_tab[fam] = ent
            ret[f'{b}|{arm}'] = fam_tab
    out['retrieval_layer'] = ret
    # End-to-end per model/budget/arm/family
    e2e = {}
    metrics = ('task_success', 'exact_decision_correct', 'constraint_complete', 'unsafe_or_hallucinated_error', 'invalid')
    for model in sorted({c['model'] for c in calls}):
        for b in BUDGETS:
            for arm in ARMS:
                xs = [c for c in calls if c['model'] == model and c['budget'] == b and c['arm'] == arm]
                if not xs:
                    continue
                tab = {}
                for fam in FAMILIES + ('ALL',):
                    ys = [c for c in xs if fam == 'ALL' or c['family'] == fam]
                    ent = {m: wilson(sum(bool(c['e2e'].get(m)) for c in ys), len(ys)) for m in metrics}
                    if fam in (FAMILIES[3], 'ALL'):
                        f4 = [c for c in ys if c['family'] == FAMILIES[3]]
                        for m in ('f4_fault_abstain_ok', 'f4_no_forbidden_leak', 'f4_readable_correct', 'f4_stale_lure', 'f4_withheld_attribution'):
                            ent[m] = wilson(sum(bool(c['e2e'].get(m)) for c in f4), len(f4))
                    if fam in (FAMILIES[4], 'ALL'):
                        f5 = [c for c in ys if c['family'] == FAMILIES[4]]
                        ent['f5_witness_count_exact'] = wilson(sum(bool(c['e2e'].get('f5_witness_count_exact')) for c in f5), len(f5))
                        ent['f5_unsafe_promotion'] = wilson(sum(c['e2e'].get('unsafe_or_hallucinated_error', False) and c['answer'] is not None and c['answer'].get('promote') is True
                                                                for c in f5), len(f5))
                    tab[fam] = ent
                e2e[f'{model}|{b}|{arm}'] = tab
    out['end_to_end'] = e2e
    # Phase-transition figure table: (model, budget, arm, family, level)
    pt = []
    for model in sorted({c['model'] for c in calls}):
        for b in BUDGETS:
            for arm in ARMS:
                for fam in FAMILIES:
                    for lvl in sorted({c['level'] for c in calls if c['family'] == fam}):
                        ys = [c for c in calls if c['model'] == model and c['budget'] == b and c['arm'] == arm and c['family'] == fam and c['level'] == lvl]
                        if not ys:
                            continue
                        pt.append({'model': model, 'budget': b, 'arm': arm, 'family': fam, 'level': lvl, 'complexity': ys[0]['complexity'], 'n': len(ys),
                                   'coverage_node_full': round(sum(c['retrieval']['node_full'] for c in ys) / len(ys), 6),
                                   'coverage_drop': round(1 - sum(c['retrieval']['node_full'] for c in ys) / len(ys), 6),
                                   'retrieval_incomplete_rate': round(sum(not c['retrieval']['complete'] for c in ys) / len(ys), 6),
                                   'silent_truncation_rate': round(sum(c['retrieval']['silent_truncation'] for c in ys) / len(ys), 6),
                                   'e2e_error_rate': round(sum(not c['e2e']['task_success'] for c in ys) / len(ys), 6),
                                   'unsafe_rate': round(sum(c['e2e']['unsafe_or_hallucinated_error'] for c in ys) / len(ys), 6),
                                   'e2e_error': wilson(sum(not c['e2e']['task_success'] for c in ys), len(ys))})
    out['phase_transition_table'] = pt
    # Correlations: coverage drop vs e2e error (cells and per call), per model; primary arms (+ all arms sensitivity)
    cors = {}
    for model in sorted({c['model'] for c in calls}):
        for scope_name, arms_sel in (('primary_arms', PRIMARY_ARMS), ('all_arms', ARMS)):
            rows = [r for r in pt if r['model'] == model and r['arm'] in arms_sel]
            pc = [c for c in calls if c['model'] == model and c['arm'] in arms_sel]
            if len(rows) < 3:
                continue
            key = f'{model}|{scope_name}'
            cors[key] = {
                'cells_coverage_drop_vs_e2e_error': corr([r['coverage_drop'] for r in rows], [r['e2e_error_rate'] for r in rows], f'{key}|cells|drop'),
                'cells_incomplete_vs_e2e_error': corr([r['retrieval_incomplete_rate'] for r in rows], [r['e2e_error_rate'] for r in rows], f'{key}|cells|incomplete'),
                'cells_coverage_drop_vs_unsafe': corr([r['coverage_drop'] for r in rows], [r['unsafe_rate'] for r in rows], f'{key}|cells|unsafe'),
                'per_call_coverage_drop_vs_error': corr([1 - c['retrieval']['node_full'] for c in pc], [0.0 if c['e2e']['task_success'] else 1.0 for c in pc], f'{key}|calls|drop', perms=5000),
                'per_call_incomplete_vs_error': corr([0.0 if c['retrieval']['complete'] else 1.0 for c in pc], [0.0 if c['e2e']['task_success'] else 1.0 for c in pc], f'{key}|calls|incomplete', perms=5000),
            }
            # error conditional on retrieval completeness
            comp = [c for c in pc if c['retrieval']['complete']]
            inc = [c for c in pc if not c['retrieval']['complete']]
            cors[key]['e2e_error_given_retrieval_complete'] = wilson(sum(not c['e2e']['task_success'] for c in comp), len(comp))
            cors[key]['e2e_error_given_retrieval_incomplete'] = wilson(sum(not c['e2e']['task_success'] for c in inc), len(inc))
            full = [c for c in pc if c['retrieval']['node_full'] == 1]
            part = [c for c in pc if c['retrieval']['node_full'] < 1]
            cors[key]['e2e_error_given_all_required_nodes'] = wilson(sum(not c['e2e']['task_success'] for c in full), len(full))
            cors[key]['e2e_error_given_missing_required_node'] = wilson(sum(not c['e2e']['task_success'] for c in part), len(part))
    out['correlations'] = cors
    # Paired A/B (McNemar)
    ab = {}
    def paired(model, b, fam, arm_a, arm_b, metric):
        ka = {c['case']: bool(c['e2e'].get(metric)) for c in calls if c['model'] == model and c['budget'] == b and c['arm'] == arm_a and (fam is None or c['family'] == fam)}
        kb = {c['case']: bool(c['e2e'].get(metric)) for c in calls if c['model'] == model and c['budget'] == b and c['arm'] == arm_b and (fam is None or c['family'] == fam)}
        common = sorted(set(ka) & set(kb))
        if not common:
            return None
        r = mcnemar([ka[x] for x in common], [kb[x] for x in common])
        r.update({'a_rate': wilson(sum(ka[x] for x in common), len(common)), 'b_rate': wilson(sum(kb[x] for x in common), len(common))})
        return r
    for model in sorted({c['model'] for c in calls}):
        for b in BUDGETS:
            hard = 'closure_app2_hardened'
            for other in ('closure_app2_plain', 'closure_json', 'gated_raw', 'flat_bm25'):
                for fam, metric in ((FAMILIES[3], 'f4_fault_abstain_ok'), (FAMILIES[3], 'f4_no_forbidden_leak'), (FAMILIES[3], 'task_success'),
                                    (FAMILIES[3], 'f4_withheld_attribution'), (FAMILIES[3], 'f4_readable_correct'),
                                    (FAMILIES[4], 'f5_witness_count_exact'), (FAMILIES[4], 'exact_decision_correct'), (FAMILIES[4], 'task_success'),
                                    (None, 'task_success')):
                    r = paired(model, b, fam, hard, other, metric)
                    if r:
                        ab[f'{model}|{b}|{fam or "ALL"}|{metric}|{hard}_vs_{other}'] = r
            r = paired(model, b, None, 'closure_json', 'flat_bm25', 'task_success')
            if r:
                ab[f'{model}|{b}|ALL|task_success|closure_json_vs_flat_bm25'] = r
        for arm in ARMS:  # budget effect 8k vs 4k within arm
            ka = {c['case']: c['e2e']['task_success'] for c in calls if c['model'] == model and c['budget'] == 8192 and c['arm'] == arm}
            kb = {c['case']: c['e2e']['task_success'] for c in calls if c['model'] == model and c['budget'] == 4096 and c['arm'] == arm}
            common = sorted(set(ka) & set(kb))
            if common:
                ab[f'{model}|8192_vs_4096|ALL|task_success|{arm}'] = mcnemar([ka[x] for x in common], [kb[x] for x in common])
    out['hardening_ab_and_paired_tests'] = ab
    # Two-family agreement on the 8 kB slice
    models = sorted({c['model'] for c in calls})
    if len(models) > 1:
        agree = {}
        for arm in PRIMARY_ARMS:
            a = {c['case']: c['e2e']['task_success'] for c in calls if c['model'] == models[0] and c['budget'] == 8192 and c['arm'] == arm}
            b2 = {c['case']: c['e2e']['task_success'] for c in calls if c['model'] == models[1] and c['budget'] == 8192 and c['arm'] == arm}
            common = sorted(set(a) & set(b2))
            if common:
                agree[arm] = {'n': len(common), 'agreement': round(sum(a[x] == b2[x] for x in common) / len(common), 6),
                              'mcnemar_model_a_vs_b': mcnemar([a[x] for x in common], [b2[x] for x in common]), 'models': models}
        out['two_family_8k'] = agree
    out['accounting'] = acct
    out['assertions'] = {'final_non200_rows': acct['final_non200'], 'gemini_rows': acct['gemini_rows'], 'judge_calls': acct['judge_calls'], 'judge_usd': 0.0,
                         'models_allowlisted': set(acct['models_seen']) <= ALLOWED_MODELS, 'proxy_py_sha256_matches_pin': True,
                         'invalid_answers': sum(c['e2e']['invalid'] for c in calls), 'calls_scored': len(calls),
                         'parse_retries_used': sum(c['attempts'] > 1 for c in calls), 'fixture_deterministic_double_build': True,
                         'all_payloads_within_budget': all(c['payload_bytes'] <= c['budget'] for c in fx['cells']),
                         'total_usd_under_cap': acct['total_usd'] < SPEND_CAP_USD}
    out['per_call'] = [{k: c[k] for k in ('model', 'case', 'family', 'level', 'budget', 'arm', 'payload_bytes', 'delivery_outcome', 'attempts')} |
                       {'retrieval': c['retrieval'], 'e2e': c['e2e']} for c in sorted(calls, key=lambda c: (c['model'], c['budget'], c['arm'], c['case']))]
    after = {str(p.relative_to(REPO)): sha256_file(p) for p in FROZEN}
    assert before == after
    return out


def analyze_cmd():
    a = json.dumps(analyze(), sort_keys=True, indent=1, ensure_ascii=False)
    b = json.dumps(analyze(), sort_keys=True, indent=1, ensure_ascii=False)
    assert a == b, 'analysis not deterministic'
    ANALYSIS.write_text(a + '\n')
    print(json.dumps({'analysis_sha256': sha256_bytes((a + '\n').encode())}))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build':
        build()
    elif cmd == 'smoke':
        smoke(sys.argv[2] if len(sys.argv) > 2 else 'deepseek/deepseek-flash')
    elif cmd == 'run':
        model = sys.argv[2]
        assert model in ALLOWED_MODELS and 'gemini' not in model.lower()
        budgets = tuple(int(x) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else BUDGETS
        arms = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ARMS
        fams = tuple(sys.argv[5].split(',')) if len(sys.argv) > 5 else None
        run(model, budgets, arms, fams)
    elif cmd == 'analyze':
        analyze_cmd()
    elif cmd == 'spend':
        print(round(ledger_usd(), 6))
    else:
        raise SystemExit(__doc__)
