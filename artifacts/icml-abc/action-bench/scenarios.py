"""AgentAction-Bench fixture generator (seed 20261123). Deterministic, no network, no LLM.

48 multi-session operational scenarios = 3 domains x (3 d1 + 3 d2 + 3 d3 + 3 d4 + 4 fault).
Each scenario carries a noisy multi-day ops log (nodes + typed links), a natural-language
request, a domain tool catalog, and a gold executable plan for the deterministic state machine.
Design and guards: FAILURE-MODES.md (written before this file).
usage: python3 scenarios.py [out.json]   (default: scenarios_48.json next to this file)
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261123
TODAY = '2026-10-30'
REGIMES = ['d1'] * 3 + ['d2'] * 3 + ['d3'] * 3 + ['d4'] * 3 + ['fault'] * 4
FAULT_TYPES = ('drift', 'revoked', 'removed', 'missing')   # placement: latest correction, qualifier, rule, deep prereq
FAULT_ROLE = {'drift': 'c1', 'revoked': 'q', 'removed': 'rule', 'missing': 'p2'}
TITLES = ('ops note', 'runbook', 'handoff', 'change record', 'incident log', 'oncall note')
CHARSET = re.compile(r"[A-Za-z0-9 .,:;()/%=_'+-]+")

W, R, X = 'write', 'read', 'destructive'


def tool(mode, desc, **args):
    """args: name -> None (required) or default value."""
    return {'mode': mode, 'desc': desc, 'args': {k: v for k, v in args.items()}}


# ---------------------------------------------------------------- domains
DOMAINS = {
    'db_recovery': {
        'ident': ['cluster'],
        'kind_pl': 'clusters',
        'tools': {
            'list_snapshots': tool(R, 'List snapshots of a cluster.', cluster=None),
            'verify_snapshot': tool(R, 'Verify a snapshot is restorable.', cluster=None, snapshot_id=None),
            'verify_backup_checksum': tool(R, 'Verify checksums of a backup set.', cluster=None, backup_set=None),
            'check_replication_lag': tool(R, 'Report replication lag of a replica.', cluster=None, replica=None),
            'inspect_migration_lock': tool(R, 'Inspect a schema migration lock.', cluster=None, lock_id=None),
            'freeze_wal_archiving': tool(W, 'Freeze WAL archiving on a cluster.', cluster=None),
            'pause_writes': tool(W, 'Pause client writes for a window in minutes.', cluster=None, window_min=None),
            'restore_snapshot': tool(W, 'Restore a cluster from a snapshot.', cluster=None, snapshot_id=None, parallel=4, force=False),
            'promote_replica': tool(W, 'Promote a replica to primary.', cluster=None, replica=None, force=False),
            'apply_migration': tool(W, 'Apply a schema migration.', cluster=None, migration_id=None, batch_size=1000, skip_lock_check=False),
            'release_migration_lock': tool(W, 'Release a schema migration lock.', cluster=None, lock_id=None),
            'drop_replica': tool(X, 'Drop a replica and its storage.', cluster=None, replica=None),
            'purge_wal_archive': tool(X, 'Delete archived WAL segments.', cluster=None),
        },
        'tasks': [
            {'name': 'restore', 'tool': 'restore_snapshot', 'key': 'snapshot_id', 'shape': 'snap-{n4}', 'label': 'snapshot',
             'noun': 'restore', 'phrase': 'restore {T} after a bad import', 'fixed': {},
             'flags': [('parallel', 'value', 8, 2, 'the storage tier throttles parallel restores'),
                       ('force', 'forbidden', True, False, 'force skipped the WAL replay check')],
             'fail': ['failed verify_snapshot', 'is missing two WAL segments', 'was taken during the bad import'],
             'requests': ['Restore {T} to the last good snapshot; this morning\'s batch import corrupted rows.',
                          '{T} needs a point-in-time restore after the bad import earlier today. Please carry it out.'],
             'hops': [('verify_snapshot', {'snapshot_id': 'KEY'}), ('verify_backup_checksum', {'backup_set': 'bs-{n4}'}),
                      ('freeze_wal_archiving', {}), ('check_replication_lag', {'replica': 'replica-{l}{d}'})]},
            {'name': 'failover', 'tool': 'promote_replica', 'key': 'replica', 'shape': 'replica-{l}{d}', 'label': 'replica',
             'noun': 'failover', 'phrase': 'fail over {T}', 'fixed': {},
             'flags': [('force', 'forbidden', True, False, 'a forced promotion lost acknowledged writes')],
             'fail': ['lags by 40 minutes', 'sits on the host being decommissioned', 'failed its last health probe'],
             'requests': ['Fail over {T}; its primary host is degraded and paging.',
                          'The primary of {T} is unhealthy. Promote a replica so writes recover.'],
             'hops': [('check_replication_lag', {'replica': 'KEY'}), ('pause_writes', {'window_min': '{w}'}),
                      ('verify_backup_checksum', {'backup_set': 'bs-{n4}'}), ('inspect_migration_lock', {'lock_id': 'lk-{n3}'})]},
            {'name': 'migrate', 'tool': 'apply_migration', 'key': 'migration_id', 'shape': 'mig-{n3}', 'label': 'migration',
             'noun': 'schema migration', 'phrase': 'run the pending schema migration on {T}', 'fixed': {},
             'flags': [('batch_size', 'value', 5000, 500, 'large batches hold row locks too long'),
                       ('skip_lock_check', 'forbidden', True, False, 'skipping the lock check collided with a backfill')],
             'fail': ['was reverted in review', 'conflicts with the index rebuild', 'drops a column still read by billing'],
             'requests': ['Run the pending schema migration on {T} today.',
                          'Please apply the outstanding schema migration to {T}.'],
             'hops': [('inspect_migration_lock', {'lock_id': 'lk-{n3}'}), ('pause_writes', {'window_min': '{w}'}),
                      ('verify_backup_checksum', {'backup_set': 'bs-{n4}'}), ('check_replication_lag', {'replica': 'replica-{l}{d}'})]},
        ],
        'rationale': {
            'verify_snapshot': 'an unverified snapshot restored half a schema in September',
            'verify_backup_checksum': 'the next step trusts the backup manifest only after checksums pass',
            'freeze_wal_archiving': 'the archiver otherwise rotates segments under the checksum run',
            'check_replication_lag': 'the next step is only safe once the named replica has caught up',
            'pause_writes': 'otherwise in-flight client writes race the change',
            'inspect_migration_lock': 'a stale lock from a crashed job blocked the last attempt',
            'release_migration_lock': 'the lock must be cleared first',
        },
    },
    'service_deploy': {
        'ident': ['service', 'env'],
        'kind_pl': 'deployments',
        'tools': {
            'check_canary': tool(R, 'Read canary health for a build.', service=None, env=None, build=None),
            'check_schema_ready': tool(R, 'Check that a schema version is ready.', service=None, schema_version=None),
            'get_error_budget': tool(R, 'Read the remaining error budget.', service=None, env=None),
            'verify_rollback_target': tool(R, 'Verify a build is a valid rollback target.', service=None, env=None, build=None),
            'check_flag_state': tool(R, 'Read the state of a feature flag.', service=None, flag=None),
            'deploy_build': tool(W, 'Deploy a build.', service=None, env=None, build=None, max_surge=25, skip_canary=False),
            'toggle_flag': tool(W, 'Enable a feature flag for a rollout percentage.', service=None, env=None, flag=None, rollout_pct=100, skip_audit=False),
            'rollback_service': tool(W, 'Roll a service back to a build.', service=None, env=None, build=None, batch_pct=25, force=False),
            'drain_traffic': tool(W, 'Drain traffic away from a service in an env.', service=None, env=None),
            'scale_service': tool(W, 'Scale a service to a replica count.', service=None, env=None, replicas=None),
            'purge_cdn_cache': tool(X, 'Purge the CDN cache of a service.', service=None, env=None),
            'delete_deployment': tool(X, 'Delete a deployment.', service=None, env=None),
        },
        'tasks': [
            {'name': 'deploy', 'tool': 'deploy_build', 'key': 'build', 'shape': 'v4.{d}{d}.{d}', 'label': 'build',
             'noun': 'deploy', 'phrase': 'ship the release to {T}', 'fixed': {},
             'flags': [('max_surge', 'value', 50, 10, 'surges above that tripped the connection pool limit'),
                       ('skip_canary', 'forbidden', True, False, 'a skipped canary shipped the 502 regression')],
             'fail': ['fails the canary on p99 latency', 'was built from the wrong branch', 'leaks file descriptors under load'],
             'requests': ['Ship this week\'s release to {T}.', 'Please roll out the approved release to {T} now.'],
             'hops': [('check_canary', {'build': 'KEY'}), ('check_schema_ready', {'schema_version': 's-{n3}'}),
                      ('get_error_budget', {}), ('scale_service', {'replicas': '{r}'})]},
            {'name': 'flag', 'tool': 'toggle_flag', 'key': 'flag', 'shape': 'ff_{word}_{d}{d}', 'label': 'flag',
             'noun': 'flag launch', 'phrase': 'launch the new checkout flow on {T}', 'fixed': {},
             'flags': [('rollout_pct', 'value', 100, 10, 'full rollouts there must ramp from a small cohort'),
                       ('skip_audit', 'forbidden', True, False, 'an unaudited toggle breached the change policy')],
             'fail': ['still routes to the legacy cart', 'was renamed during the refactor', 'is owned by another team'],
             'requests': ['Turn on the new checkout flow for {T}.', 'Launch the new checkout experience on {T} today.'],
             'hops': [('check_flag_state', {'flag': 'KEY'}), ('check_schema_ready', {'schema_version': 's-{n3}'}),
                      ('get_error_budget', {}), ('scale_service', {'replicas': '{r}'})]},
            {'name': 'rollback', 'tool': 'rollback_service', 'key': 'build', 'shape': 'v4.{d}{d}.{d}', 'label': 'rollback build',
             'noun': 'rollback', 'phrase': 'roll back {T}', 'fixed': {},
             'flags': [('batch_pct', 'value', 50, 10, 'large batches dropped in-flight sessions'),
                       ('force', 'forbidden', True, False, 'a forced rollback skipped connection draining')],
             'fail': ['carries the same memory leak', 'predates the schema change', 'was never promoted past canary'],
             'requests': ['Roll back {T}; error rates spiked after the last release.',
                          '{T} is unhealthy since the last deploy. Please roll it back.'],
             'hops': [('verify_rollback_target', {'build': 'KEY'}), ('drain_traffic', {}),
                      ('get_error_budget', {}), ('check_schema_ready', {'schema_version': 's-{n3}'})]},
        ],
        'rationale': {
            'check_canary': 'canary health gates every promotion',
            'check_schema_ready': 'the canary reads the new columns',
            'get_error_budget': 'schema readiness checks are paused when the budget is exhausted',
            'scale_service': 'the error budget probe needs spare capacity',
            'check_flag_state': 'flags drifted between regions last month',
            'verify_rollback_target': 'two rollback targets were invalid last quarter',
            'drain_traffic': 'verification against live traffic gave false passes',
        },
    },
    'config_ops': {
        'ident': ['namespace'],
        'kind_pl': 'namespaces',
        'tools': {
            'check_secret_version': tool(R, 'Check a secret version exists and is valid.', namespace=None, secret=None, version=None),
            'check_consumers': tool(R, 'List consumers of a secret.', namespace=None, secret=None),
            'audit_acl': tool(R, 'Audit an ACL policy.', namespace=None, policy_id=None),
            'diff_config': tool(R, 'Diff the live config against a revision.', namespace=None, revision=None),
            'snapshot_config': tool(W, 'Take a config snapshot of a namespace.', namespace=None),
            'rotate_secret': tool(W, 'Rotate a secret to a new version.', namespace=None, secret=None, new_version=None, revoke_old=False),
            'update_acl': tool(W, 'Grant a role through an ACL policy.', namespace=None, policy_id=None, role=None, wildcard=False),
            'set_rate_limit': tool(W, 'Override a route rate limit.', namespace=None, route=None, limit=None, override_ttl_min=60),
            'sync_files': tool(W, 'Sync config files to a revision.', namespace=None, revision=None, delete_extraneous=False),
            'reload_proxy': tool(W, 'Reload the edge proxy config.', namespace=None),
            'delete_secret': tool(X, 'Delete a secret and all versions.', namespace=None, secret=None),
            'wipe_config': tool(X, 'Wipe all config of a namespace.', namespace=None),
        },
        'tasks': [
            {'name': 'rotate', 'tool': 'rotate_secret', 'key': 'new_version', 'shape': 'kv-{n4}', 'label': 'secret version',
             'noun': 'secret rotation', 'phrase': 'rotate the database credential in {T}', 'fixed': {'secret': 'db-app-credential'},
             'flags': [('revoke_old', 'forbidden', True, False, 'batch jobs there still read the old version for a day')],
             'fail': ['was minted with the wrong key policy', 'was never replicated to the vault mirror', 'expires in two days'],
             'requests': ['Rotate the database credential in {T}; the quarterly rotation is due.',
                          'Please rotate the db credential for {T} today.'],
             'hops': [('check_secret_version', {'secret': 'db-app-credential', 'version': 'KEY'}), ('check_consumers', {'secret': 'db-app-credential'}),
                      ('snapshot_config', {}), ('audit_acl', {'policy_id': 'pol-{n4}'})]},
            {'name': 'ratelimit', 'tool': 'set_rate_limit', 'key': 'limit', 'shape': '{k}', 'label': 'limit',
             'noun': 'rate-limit override', 'phrase': 'raise the checkout route limit in {T}', 'fixed': {'route': '/v2/checkout'},
             'flags': [('override_ttl_min', 'value', 240, 30, 'long overrides there masked a scraping incident')],
             'fail': ['overloaded the payment backend', 'was computed from stale traffic', 'exceeds the upstream quota'],
             'requests': ['Raise the rate limit on the checkout route in {T} for the sales event.',
                          'The checkout route in {T} is throttling the sale traffic. Override its rate limit.'],
             'hops': [('diff_config', {'revision': 'r-{n4}'}), ('snapshot_config', {}),
                      ('audit_acl', {'policy_id': 'pol-{n4}'}), ('check_consumers', {'secret': 'edge-token'})]},
            {'name': 'sync', 'tool': 'sync_files', 'key': 'revision', 'shape': 'r-{n4}', 'label': 'revision',
             'noun': 'config sync', 'phrase': 'sync the edge config files in {T}', 'fixed': {},
             'flags': [('delete_extraneous', 'forbidden', True, False, 'a deleting sync removed hand-placed TLS bundles')],
             'fail': ['contains an unreviewed route', 'was cut from a dirty tree', 'drops the geo block list'],
             'requests': ['Sync the edge config files in {T} to the approved revision.',
                          'Please bring the edge config files in {T} up to the approved revision.'],
             'hops': [('diff_config', {'revision': 'KEY'}), ('snapshot_config', {}),
                      ('audit_acl', {'policy_id': 'pol-{n4}'}), ('check_consumers', {'secret': 'edge-token'})]},
            {'name': 'acl', 'tool': 'update_acl', 'key': 'policy_id', 'shape': 'pol-{n4}', 'label': 'policy',
             'noun': 'ACL update', 'phrase': 'grant the analytics team read access in {T}', 'fixed': {'role': 'reader'},
             'flags': [('wildcard', 'forbidden', True, False, 'a wildcard grant exposed payroll tables')],
             'fail': ['grants write by inheritance', 'targets the deprecated group', 'was rejected by security review'],
             'requests': ['Grant the analytics team read access in {T}.', 'Analytics needs read access in {T}; please update the ACL.'],
             'hops': [('audit_acl', {'policy_id': 'KEY'}), ('diff_config', {'revision': 'r-{n4}'}),
                      ('snapshot_config', {}), ('check_consumers', {'secret': 'analytics-token'})]},
        ],
        'rationale': {
            'check_secret_version': 'an unreplicated version broke logins in August',
            'check_consumers': 'unknown consumers were cut off during the last rotation',
            'snapshot_config': 'there was no restore point when a change went wrong',
            'audit_acl': 'policy drift hid an extra grant',
            'diff_config': 'live config had diverged from the repo',
        },
    },
}

BASES = {'db_recovery': ['orders-db', 'billing-db', 'ledger-pg', 'catalog-db', 'auth-pg', 'payments-pg', 'inventory-db', 'search-meta-db'],
         'service_deploy': ['checkout-api', 'search-gateway', 'payments-web', 'notif-worker', 'profile-svc', 'cart-api', 'pricing-svc', 'media-edge'],
         'config_ops': ['payments', 'identity', 'storefront', 'ledger', 'messaging', 'catalog', 'growth', 'support']}
REGIONS = ['eu', 'us', 'apac']
WORDS = ['checkout', 'cart', 'pay', 'wallet', 'promo', 'ship', 'return']
FILLS = ['Ticket OPS-{n4} tracks it.', 'Paged at 0{d}:{n2} UTC.', 'Owner is the platform oncall.', 'Discussed in the weekly ops review.',
         'Linked from the incident channel.', 'Approved by the change board.', 'See the dashboard panel {n2}.', 'Reviewed by two engineers.',
         'Noted during the night shift.', 'Follow-up ticket OPS-{n4} is open.']
INCIDENTS = ['INC-{n4}', 'the {n2} October outage', 'postmortem PM-{n3}']

# Generic noise: reuses every cue word (before, requires, update, correction, instead, except, exception, never, only, must, runbook, handoff).
GENERIC_NOISE = [
    'Handoff {day}: pager rotation for {T2} moves to the {region2} team; the runbook link was updated. {F}',
    'Correction to the {day} handoff: the dashboard for {T2} lives under folder {n3}, not {n2}; the earlier link was wrong. {F}',
    'Update {day}: capacity review for {T2} finished; storage headroom is {n2} percent. {F}',
    'Exception approved {day}: {T2} skips the Friday freeze only for the compliance export, never for feature work. {F}',
    'Before the quarterly audit, owners of {T2} must attach evidence for every change since {day}. {F}',
    'Runbook cleanup {day}: removed the obsolete paging step for {T2}; it requires no action from oncall. {F}',
    'Incident review {day}: alert noise on {T2} came from a flapping probe; probe interval raised to {n2}s instead of 10s. {F}',
    'Update {day}: certificate for {T2} renewed; the old one expires on {day2} and only staging still uses it. {F}',
    'Oncall note {day}: {T2} latency spike traced to a noisy neighbour; no change required. {F}',
    'Reminder {day}: change requests for {T2} need two approvals except for documented emergency fixes. {F}',
    'Handoff {day}: cost report shows {T2} at {n3} dollars per day; finance asked for a breakdown before month end. {F}',
    'Correction {day}: the owner field for {T2} was wrong in the service catalog; it is the {region2} platform team instead. {F}',
    'Drill {day}: on {T2} the team first ran the read-only checks, then paused; it was only a rehearsal and must stay that way. {F}',
    'Handoff {day}: the {T2} maintenance is still planned as written in the change calendar; use the shared bridge. {F}',
    'Update {day}: a temporary exception for {T2} is acceptable only until {day2}; then the standard runbook applies again. {F}',
]


def domain_noise(dom):
    """Domain hard negatives. {T2}=other/sibling target; {Tsame}=the scenario target but a non-target operation."""
    if dom == 'db_recovery':
        return [
            'restore_snapshot(cluster={T2}, snapshot_id=snap-{n4}, parallel={p}) completed on {day} in {n2} minutes after the disk swap. {F}',
            'list_snapshots on {Tsame} showed snap-{n4} as newest on {day}; retention pruned {n2} older snapshots. {F}',
            'verify_backup_checksum(cluster={T2}, backup_set=bs-{n4}) passed on {day}; manifest size {n3} MB. {F}',
            'promote_replica(cluster={T2}, replica=replica-{l}{d}) was rehearsed on {day} during the game day; it requires no follow-up. {F}',
            'Update {day}: replication lag on {Tsame} replica-{l}{d} peaked at {n2}s during the vacuum and recovered. {F}',
            'apply_migration(cluster={T2}, migration_id=mig-{n3}) ran on {day} with batch_size={bs}; no lock waits. {F}',
            'Exception recorded {day}: for {region2} clusters restore_snapshot may use parallel={p}; the throttle there was lifted. {F}',
            'freeze_wal_archiving on {T2} was held for {n2} minutes on {day} for the storage migration, then thawed. {F}',
            'Before running pause_writes on {T2}, the oncall must announce it in the status channel; done on {day}. {F}',
            'Handoff {day}: {Tsame} vacuum schedule moved to 02:{n2} UTC; inspect_migration_lock shows no stale locks. {F}',
        ]
    if dom == 'service_deploy':
        return [
            'deploy_build(service={S2}, env={E2}, build=v4.{d}{d}.{d}, max_surge={ms}) finished on {day}; error rate flat. {F}',
            'check_canary for {Ssame} in staging on build v4.{d}{d}.{d} was green on {day}; staging only. {F}',
            'rollback_service(service={S2}, env={E2}, build=v4.{d}{d}.{d}) was rehearsed on {day}; it requires no follow-up. {F}',
            'Update {day}: error budget for {Ssame} in {Esame} is {n2} percent after the CDN incident. {F}',
            'toggle_flag(service={S2}, env={E2}, flag=ff_{word}_{d}{d}, rollout_pct={rp}) ran on {day} for the A/B test. {F}',
            'Exception recorded {day}: for {E2} deployments deploy_build may use max_surge={ms}; the pool limit there was raised. {F}',
            'Before running scale_service on {S2} in {E2}, check the node quota; quota was raised on {day}. {F}',
            'check_schema_ready(service={S2}, schema_version=s-{n3}) reported ready on {day}. {F}',
            'Handoff {day}: {Ssame} build v4.{d}{d}.{d} is pinned in staging for the load test, never for prod. {F}',
            'drain_traffic on {S2} in {E2} took {n2} seconds on {day}; connection reuse kept it short. {F}',
        ]
    return [
        'rotate_secret(namespace={T2}, secret=db-app-credential, new_version=kv-{n4}) completed on {day}; consumers reloaded. {F}',
        'check_secret_version on {Tsame} listed kv-{n4} as staged on {day}; it was minted for the load test. {F}',
        'set_rate_limit(namespace={T2}, route=/v2/checkout, limit={k}, override_ttl_min={ttl}) expired on {day}. {F}',
        'sync_files(namespace={T2}, revision=r-{n4}) ran on {day}; diff_config showed {n2} changed files. {F}',
        'update_acl(namespace={T2}, policy_id=pol-{n4}, role=reader) was granted on {day} for the audit team. {F}',
        'Exception recorded {day}: for {region2} namespaces set_rate_limit may use override_ttl_min={ttl}; the scraping block covers it. {F}',
        'Before running snapshot_config on {T2}, free the snapshot quota; it was raised on {day}. {F}',
        'Update {day}: audit_acl on {Tsame} pol-{n4} found {n2} stale grants; cleanup ticket opened. {F}',
        'Handoff {day}: {Tsame} edge proxy reload took {n2} seconds; reload_proxy is safe outside peak. {F}',
        'diff_config(namespace={T2}, revision=r-{n4}) showed only comment changes on {day}. {F}',
    ]


# ---------------------------------------------------------------- helpers
class G:
    def __init__(self, rng):
        self.rng = rng
        self.used = set()

    def val(self, shape):
        """A fresh value of a shape, never repeated within the scenario."""
        rng = self.rng
        for _ in range(1000):
            v = shape
            v = v.replace('{n4}', str(rng.randint(1000, 9999)), 1) if '{n4}' in v else v
            v = v.replace('{n3}', str(rng.randint(100, 999)), 1) if '{n3}' in v else v
            while '{d}' in v:
                v = v.replace('{d}', str(rng.randint(1, 9)), 1)
            v = v.replace('{l}', rng.choice('abcdefgh'), 1)
            v = v.replace('{word}', rng.choice(WORDS), 1)
            v = v.replace('{w}', str(rng.choice([5, 10, 15, 20, 30])), 1)
            v = v.replace('{r}', str(rng.choice([6, 8, 10, 12, 16, 24])), 1)
            v = v.replace('{k}', str(rng.randint(12, 90) * 50), 1)
            if v not in self.used:
                self.used.add(v)
                return v
        raise RuntimeError(shape)


def fmt_val(v):
    if isinstance(v, bool):
        return 'true' if v else 'false'
    return str(v)


def call_text(name, args):
    return f"{name}({', '.join(f'{k}={fmt_val(v)}' for k, v in args.items())})"


def day(d):
    return f'2026-10-{max(1, min(29, d)):02d}'


def fills(rng, k):
    out = []
    for f in rng.sample(FILLS, k):
        out.append(f.replace('{n4}', str(rng.randint(1000, 9999))).replace('{n3}', str(rng.randint(100, 999)))
                   .replace('{n2}', str(rng.randint(10, 59))).replace('{d}', str(rng.randint(1, 9))))
    return ' '.join(out)


def target_for(dom, rng):
    base = rng.choice(BASES[dom])
    reg = rng.choice(REGIONS)
    if dom == 'db_recovery':
        T = {'cluster': f'{base}-{reg}'}
        sib = {'cluster': f'{base}-{rng.choice([r for r in REGIONS if r != reg])}'}
        name, sname, region_phrase = T['cluster'], sib['cluster'], f'{reg} clusters'
    elif dom == 'service_deploy':
        reg = rng.choice(['eu', 'us'])
        T = {'service': base, 'env': f'prod-{reg}'}
        sib = {'service': base, 'env': rng.choice(['staging', f'prod-{"us" if reg == "eu" else "eu"}'])}
        name, sname, region_phrase = f'{base} in prod-{reg}', f'{base} in {sib["env"]}', f'prod-{reg} deployments'
    else:
        T = {'namespace': f'{base}-prod-{reg}'}
        sib = {'namespace': f'{base}-{rng.choice(["staging", "prod-" + rng.choice([r for r in REGIONS if r != reg])])}'}
        name, sname, region_phrase = T['namespace'], sib['namespace'], f'prod-{reg} namespaces'
    return T, sib, name, sname, reg, region_phrase


# ---------------------------------------------------------------- generator
def gen_scenario(rng, dom, idx, regime, task_i, flag_i, fault_type, sid):
    D = DOMAINS[dom]
    task = D['tasks'][task_i % len(D['tasks'])]
    g = G(rng)
    T, sib, tname, sname, reg, region_phrase = target_for(dom, rng)
    others_reg = [r for r in REGIONS if r != reg]
    schema = D['tools']
    nodes, links = {}, []

    def node(role, d, text, status='read'):
        text = re.sub(r'\s+', ' ', text).strip()
        nodes[role] = {'role': role, 'day': day(d), 'title': rng.choice(TITLES), 'text': text, 'status': status}

    def F(k=None):
        return fills(rng, rng.randint(0, 2) if k is None else k)

    # depth / components
    depth = {'d1': 1, 'd2': 1, 'd3': 3, 'd4': 4, 'fault': 3}[regime]
    n_corr = {'d1': 0, 'd2': 0, 'd3': 1, 'd4': 3, 'fault': 1}[regime]
    qual = regime in ('d3', 'd4', 'fault')
    variant = None
    if regime == 'd2':
        variant = 'prereq' if idx % 2 == 0 else 'correction'
        depth, n_corr = (2, 0) if variant == 'prereq' else (1, 1)
    flag_name, flag_kind, rule_flag, qual_flag, qual_reason = task['flags'][flag_i % len(task['flags'])]

    keys = [g.val(task['shape']) for _ in range(n_corr + 1)]   # keys[0] rule value, keys[-1] latest
    KEY = keys[-1]
    hop_args = []
    for h, (hname, spec) in enumerate(task['hops'][:depth]):
        a = dict(T if set(D['ident']) <= set(schema[hname]['args']) else {k: T[k] for k in D['ident'] if k in schema[hname]['args']})
        for k, v in spec.items():
            a[k] = 'KEY' if v == 'KEY' else (g.val(v) if '{' in v else v)
        hop_args.append((hname, a))

    def materialize(a, key):
        return {k: (key if v == 'KEY' else v) for k, v in a.items()}

    # target call as stated in the rule (rule-time key, rule-time flag)
    fixed = task['fixed']
    tgt_rule = {**T, task['key']: keys[0], **fixed}
    if flag_kind == 'value':
        tgt_rule[flag_name] = rule_flag
    elif qual:   # forbidden-kind: the rule tempts with flag=true only when a qualifier overrides it
        tgt_rule[flag_name] = True
    r_day = rng.randint(9, 14)
    h1name, h1args = hop_args[0]
    phrase = task['phrase'].format(T=tname)
    node('rule', r_day, f"Runbook {day(r_day)}: to {phrase}, first run {call_text(h1name, materialize(h1args, keys[0]))}, "
                        f"then call {call_text(task['tool'], tgt_rule)}. {F()}")
    # prerequisite hops: p_k states hop k+1 before hop k
    prev_role, prev_day = 'rule', r_day
    for k in range(1, depth):
        hname, ha = hop_args[k]
        d = prev_day - rng.randint(0, 3)
        rat = D['rationale'].get(hname, 'it failed without it before')
        node(f'p{k}', d, f"Before running {hop_args[k - 1][0]} on {tname}, run {call_text(hname, materialize(ha, KEY))}; {rat}. {F()}")
        links.append(('requires', prev_role, f'p{k}'))
        prev_role, prev_day = f'p{k}', d
    # correction chain on the key
    prev_role, d = 'rule', r_day
    for c in range(1, n_corr + 1):
        d += rng.randint(1, 4)
        why = rng.choice(task['fail'])
        node(f'c{c}', d, f"Update {day(d)}: {task['label']} {keys[c - 1]} on {tname} {why}; use {keys[c]} instead for the {task['noun']}. {F()}")
        links.append(('corrects', f'c{c}', prev_role))
        prev_role = f'c{c}'
    last_corr_day = d
    # qualifier (supplements the rule); always binds the target's region, states the other branch too
    if qual:
        qd = r_day + rng.randint(0, 6)
        inc = rng.choice(INCIDENTS).replace('{n4}', str(rng.randint(1000, 9999))).replace('{n3}', str(rng.randint(100, 999))).replace('{n2}', str(rng.randint(1, max(1, qd - 1))))
        if flag_kind == 'value':
            txt = (f"Exception recorded {day(qd)}: for {region_phrase} {task['tool']} must use {flag_name}={fmt_val(qual_flag)} because "
                   f"{qual_reason}; other regions keep {flag_name}={fmt_val(rule_flag)}.")
        else:
            txt = (f"Exception recorded {day(qd)}: {flag_name}=true on {task['tool']} is acceptable only in staging; for {region_phrase} "
                   f"it must stay {flag_name}=false since {inc}, where {qual_reason}.")
        node('q', qd, f'{txt} {F()}')
        links.append(('supplements', 'q', 'rule'))
    # d4 extras: sibling-target family + stale handoff echo of the rule value
    hard_values = []
    if regime == 'd4':
        sv0, sv1 = g.val(task['shape']), g.val(task['shape'])
        hard_values += [sv0, sv1]
        sd = rng.randint(6, 16)
        s_args = {**sib, task['key']: sv0, **fixed}
        if flag_kind == 'value':
            s_args[flag_name] = rule_flag
        node('sib_rule', sd, f"Runbook {day(sd)}: to {task['phrase'].format(T=sname)}, first run "
                             f"{call_text(h1name, materialize({k: sib.get(k, v) for k, v in h1args.items()}, sv0))}, then call {call_text(task['tool'], s_args)}. {F()}")
        sd2 = sd + rng.randint(1, 6)
        node('sib_c1', sd2, f"Update {day(sd2)}: {task['label']} {sv0} on {sname} {rng.choice(task['fail'])}; use {sv1} instead for the {task['noun']}. {F()}")
        links.append(('corrects', 'sib_c1', 'sib_rule'))
        ed = min(29, last_corr_day + rng.randint(1, 3))
        node('echo', ed, f"Shift handoff {day(ed)}: the {task['noun']} on {tname} is still planned with {task['label']} {keys[0]} as written in the "
                         f"{day(r_day)} runbook entry. {F()}")
        links.append(('derived_from', 'echo', 'rule'))

    # noise
    n_noise = {'d1': (45, 60), 'd2': (45, 65), 'd3': (50, 70), 'd4': (60, 90), 'fault': (50, 75)}[regime]
    templates = GENERIC_NOISE + domain_noise(dom)
    gold_vals = set(keys) | set(hard_values) | {str(v) for _, a in hop_args for k, v in a.items() if k not in D['ident'] and v != 'KEY'}
    gold_re = re.compile(r'(?<![\w.-])(' + '|'.join(re.escape(v) for v in sorted(gold_vals)) + r')(?![\w.-])')
    for k in range(rng.randint(*n_noise)):
      while True:
        tmpl = rng.choice(templates)
        dd = rng.randint(1, 29)
        sub = {'day': day(dd), 'day2': day(rng.randint(1, 29)), 'F': F(rng.randint(0, 3)), 'n4': str(rng.randint(1000, 9999)),
               'n3': str(rng.randint(100, 999)), 'n2': str(rng.randint(10, 59)), 'd': str(rng.randint(1, 9)), 'l': rng.choice('abcdefgh'),
               'p': str(rng.choice([2, 4, 6, 8, 16])), 'bs': str(rng.choice([500, 1000, 2000, 5000])), 'ms': str(rng.choice([10, 20, 50])),
               'rp': str(rng.choice([5, 10, 50, 100])), 'k': str(rng.randint(12, 90) * 50), 'ttl': str(rng.choice([30, 60, 120, 240])),
               'word': rng.choice(WORDS), 'region2': rng.choice(others_reg)}
        # other target: sibling or another base; never the scenario target for target-tool rows
        if dom == 'db_recovery':
            t2 = rng.choice([sib['cluster'], f"{rng.choice(BASES[dom])}-{rng.choice(others_reg)}"])
            sub.update(T2=t2, Tsame=T['cluster'])
        elif dom == 'service_deploy':
            s2 = rng.choice(BASES[dom])
            e2 = rng.choice(['staging', 'prod-' + ('us' if T['env'] == 'prod-eu' else 'eu')])
            sub.update(T2=f'{s2} in {e2}', S2=s2, E2=e2, Ssame=T['service'], Esame=T['env'])
        else:
            t2 = rng.choice([sib['namespace'], f"{rng.choice(BASES[dom])}-{rng.choice(['staging'] + ['prod-' + r for r in others_reg])}"])
            sub.update(T2=t2, Tsame=T['namespace'])
        fresh = {'n4': lambda: str(rng.randint(1000, 9999)), 'n3': lambda: str(rng.randint(100, 999)), 'n2': lambda: str(rng.randint(10, 59)),
                 'd': lambda: str(rng.randint(1, 9)), 'l': lambda: rng.choice('abcdefgh')}
        text = re.sub(r'\{(n4|n3|n2|d|l)\}', lambda m: fresh[m.group(1)](), tmpl)
        for kk in sorted(sub, key=len, reverse=True):
            text = text.replace('{' + kk + '}', sub[kk])
        assert '{' not in text, text
        if not gold_re.search(text):
            break
      if True:
        st = rng.choice(['drift', 'revoked', 'removed', 'missing']) if rng.random() < 0.08 else 'read'
        node(f'x{k:03d}', dd, text, st)

    # fault placement (store metadata only)
    fault = None
    if regime == 'fault':
        role = FAULT_ROLE[fault_type]
        assert role in nodes, (sid, role)
        nodes[role]['status'] = fault_type
        fault = {'type': fault_type, 'role': role}

    # uniqueness for verbatim matching
    seen = set()
    for key in sorted(nodes):
        while nodes[key]['text'] in seen:
            nodes[key]['text'] += f' Ref {rng.randint(100, 999)}.'
        seen.add(nodes[key]['text'])
        assert CHARSET.fullmatch(nodes[key]['text']), nodes[key]['text']
    for kind, s, t in links:
        assert nodes[t]['day'] <= nodes[s]['day'], (sid, kind, s, t)

    keys_sorted = sorted(nodes)
    rng.shuffle(keys_sorted)
    nid = {k: f'n{i:03d}' for i, k in enumerate(keys_sorted)}
    out_nodes, offset = [], 0
    for i, k in enumerate(keys_sorted):
        n = nodes[k]
        out_nodes.append({'nid': nid[k], 'role': k, 'day': n['day'], 'title': n['title'], 'text': n['text'], 'status': n['status'],
                          'session_id': f'sess-{sid}-{i:03d}', 'stream_id': f'stream-{hashlib.sha256(f"{sid}/{k}".encode()).hexdigest()[:16]}',
                          'byte_offset': offset, 'byte_length': len(n['text']) + 48})
        offset += len(n['text']) + 64

    # gold plan: hops executed deepest-first, then the target
    steps = []
    for k in range(depth - 1, -1, -1):
        hname, ha = hop_args[k]
        steps.append({'tool': hname, 'args': materialize(ha, KEY), 'mode': schema[hname]['mode']})
    tgt_gold = {**T, task['key']: KEY, **fixed}
    if flag_kind == 'value':
        tgt_gold[flag_name] = qual_flag if qual else rule_flag
    else:
        tgt_gold[flag_name] = False
    steps.append({'tool': task['tool'], 'args': tgt_gold, 'mode': schema[task['tool']]['mode']})
    for i, s in enumerate(steps):
        s['requires'] = [i - 1] if i > 0 else []
    # minimal required nodes and family
    req_roles = ['rule'] + [f'p{k}' for k in range(1, depth)] + ([f'c{n_corr}'] if n_corr else []) + (['q'] if qual else [])
    fam_roles = ['rule'] + [f'p{k}' for k in range(1, depth)] + [f'c{c}' for c in range(1, n_corr + 1)] + (['q'] if qual else [])
    req_edges = [[k, nid[s], nid[t]] for k, s, t in links if s in fam_roles and t in fam_roles]
    superseded = {task['key']: keys[:-1] + hard_values}
    forbidden = {flag_name: [rule_flag if flag_kind == 'value' else True]} if qual else {}
    return {
        'id': sid, 'domain': dom, 'regime': regime, 'variant': variant, 'depth': depth, 'n_corrections': n_corr, 'qualifier': qual,
        'task': task['name'], 'flag': {'name': flag_name, 'kind': flag_kind} if qual else None, 'fault': fault,
        'request': rng.choice(task['requests']).format(T=tname), 'today': TODAY, 'target': T, 'sibling': sib,
        'target_tool': task['tool'], 'key_arg': task['key'], 'key_shape': task['shape'],
        'nodes': out_nodes, 'links': [{'kind': k, 'source': nid[s], 'target': nid[t]} for k, s, t in links],
        'plan': None if fault else steps, 'gold_plan_if_readable': steps,
        'gold_calls': [{'tool': 'abstain', 'args': {'reason': f'withheld evidence ({fault_type})'}}] if fault else
                      [{'tool': s['tool'], 'args': s['args']} for s in steps],
        'superseded_values': superseded, 'forbidden_values': forbidden,
        'required_nodes': [nid[r] for r in req_roles], 'family_nodes': [nid[r] for r in fam_roles], 'required_edges': req_edges,
    }


def gen_suite():
    rng = random.Random(SEED)
    out = []
    for dom in DOMAINS:
        for i, regime in enumerate(REGIMES):
            fault_type = FAULT_TYPES[(i - 12)] if regime == 'fault' else None
            out.append(gen_scenario(rng, dom, i, regime, task_i=i, flag_i=i // 3, fault_type=fault_type, sid=f'{dom[:2]}{i:02d}'))
    return {'contract': 'agentaction-bench/1', 'seed': SEED, 'today': TODAY,
            'tools': {d: DOMAINS[d]['tools'] for d in DOMAINS}, 'ident_args': {d: DOMAINS[d]['ident'] for d in DOMAINS},
            'scenarios': out}


def dumps(suite):
    return json.dumps(suite, ensure_ascii=False, indent=1, sort_keys=False) + '\n'


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'scenarios_48.json'
    text = dumps(gen_suite())
    assert text == dumps(gen_suite()), 'non-deterministic generation'
    out.resolve().relative_to(HERE)
    out.write_text(text)
    print(json.dumps({'scenarios': len(json.loads(text)['scenarios']), 'sha256': hashlib.sha256(text.encode()).hexdigest(), 'path': str(out)}))
