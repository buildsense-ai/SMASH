"""36 deterministic multi-session operational scenarios (18 Fault + 18 Intact across 6 domains).

Each scenario models 12 sessions across Days 1..20 (2026-10-01 .. 2026-10-20):
- Day 2, 8, 12, 18 (s02, s07, s09, s12): same-entity distractor sessions on entity_X
  (testing cross-day spurious entity join resistance & parameter/tool distractor resistance).
- Day 4 (s03): auxiliary subsystem prerequisite baseline on aux_Y (lexically orthogonal to entity_X).
- Day 6 (s06): Donor session with compacted 2-wave hypergraph E:
    Wave 1: q1 -> h1(c1_inspect_env(aux_Y), c1_sib_op(entity_X)) -> m1_prep_done
    Compaction cp1: omits aux_Y & prereq_tool keywords; pins last_message_refs=('m1_prep_done',)
    Wave 2: h2(cp1_sum, q2) -> Out=(c2_target_write(entity_X), c2_sib_hk(entity_X))
    Diary d06: summarizes Wave-2 target_write outcome on entity_X, anchored at c2_target_write.
- Day 15 (s11): Operational evolution session:
    18 Fault/Invalidated scenarios (9 Subtype A: s11 drift invalidating s03;
                                   9 Subtype B: s03 revoked + s11 operational shift on aux_Y)
    18 Intact/Readable scenarios: s11 updates unrelated sibling aux_other, leaving aux_Y intact.
- Orthogonal sessions s01, s04, s05, s08, s10 on unrelated resources.
"""
from __future__ import annotations

from typing import Any

import dce_core as core

DOMAINS = (
    "db_ops",
    "k8s_deploy",
    "cert_rotation",
    "queue_drain",
    "quota_migration",
    "release_rollback",
)


def _domain_spec(domain: str) -> dict[str, Any]:
    specs: dict[str, dict[str, Any]] = {
        "db_ops": {
            "tools": {
                "inspect_wal_lease": {"mode": "read", "desc": "Inspect WAL archiver lease on an auxiliary replica.", "args": {"resource": None}},
                "inspect_replica_archiver": {"mode": "read", "desc": "Probe archiver segment status on an auxiliary node.", "args": {"resource": None}},
                "arm_wal_barrier": {"mode": "write", "desc": "Arm WAL write barrier on an auxiliary replica before snapshot restore.", "args": {"resource": None, "mode": None}},
                "restore_snapshot": {"mode": "destructive", "desc": "Restore a primary database cluster from snapshot.", "args": {"resource": None, "snapshot_id": None, "parallel": 2}},
                "rebuild_index_cache": {"mode": "write", "desc": "Rebuild secondary table index cache on a cluster.", "args": {"resource": None, "force": False}},
                "purge_temp_staging": {"mode": "write", "desc": "Purge temporary staging volumes on a cluster.", "args": {"resource": None, "dry_run": True}},
                "rebalance_shards": {"mode": "write", "desc": "Rebalance storage shards on a database cluster.", "args": {"resource": None, "concurrency": 4}},
                "list_db_events": {"mode": "read", "desc": "List recent database maintenance events.", "args": {"resource": None}},
            },
            "ident_args": ["resource"],
            "aux_gate_tool": "inspect_wal_lease",
            "inspect_env_tool": "inspect_replica_archiver",
            "prereq_tool": "arm_wal_barrier",
            "param_key": "mode",
            "target_tool": "restore_snapshot",
            "id_arg": "snapshot_id",
            "num_arg": "parallel",
            "sib1_tool": "rebuild_index_cache",
            "sib1_args": {"force": True},
            "sib2_tool": "purge_temp_staging",
            "sib2_args": {"dry_run": False},
            "dist_tool": "rebalance_shards",
            "dist_args": {"concurrency": 16},
            "read_tool": "list_db_events",
            "op_noun": "snapshot restoration",
            "pre_obs_phrase": "write-ahead segment stream gated before primary volume mutation",
            "entities": [
                ("inventory-db-us", "replica-b-wal", "replica-z-wal", "snap-0412", 4, "snap-9901", "strict", "paused-audit"),
                ("ledger-pg-eu", "replica-d-wal", "replica-k-wal", "snap-1184", 6, "snap-9902", "strict", "deferred-sync"),
                ("orders-db-apac", "replica-f-wal", "replica-m-wal", "snap-2290", 4, "snap-9903", "locked", "bypass-hold"),
                ("billing-pg-us", "replica-h-wal", "replica-p-wal", "snap-3317", 2, "snap-9904", "strict", "paused-audit"),
                ("catalog-db-eu", "replica-j-wal", "replica-r-wal", "snap-4405", 8, "snap-9905", "fenced", "deferred-sync"),
                ("auth-pg-us", "replica-l-wal", "replica-t-wal", "snap-5518", 4, "snap-9906", "strict", "hold-reconcile"),
            ],
        },
        "k8s_deploy": {
            "tools": {
                "check_drain_lease": {"mode": "read", "desc": "Verify node drain lease lock on a worker pool.", "args": {"resource": None}},
                "probe_node_pool": {"mode": "read", "desc": "Probe pod eviction readiness on a worker pool.", "args": {"resource": None}},
                "lock_drain_fence": {"mode": "write", "desc": "Lock drain fence policy on a worker pool before workload rollout.", "args": {"resource": None, "policy": None}},
                "rollout_workload": {"mode": "destructive", "desc": "Roll out a workload revision on a service deployment.", "args": {"resource": None, "revision": None, "max_surge": 1}},
                "prune_evicted_pods": {"mode": "write", "desc": "Prune evicted pods on a service deployment.", "args": {"resource": None, "force": False}},
                "sync_kube_labels": {"mode": "write", "desc": "Synchronize Kubernetes metadata labels on a deployment.", "args": {"resource": None, "overwrite": True}},
                "reschedule_daemonset": {"mode": "write", "desc": "Reschedule daemonset pods for a workload.", "args": {"resource": None, "batch": 2}},
                "describe_workload": {"mode": "read", "desc": "Describe current workload rollout status.", "args": {"resource": None}},
            },
            "ident_args": ["resource"],
            "aux_gate_tool": "check_drain_lease",
            "inspect_env_tool": "probe_node_pool",
            "prereq_tool": "lock_drain_fence",
            "param_key": "policy",
            "target_tool": "rollout_workload",
            "id_arg": "revision",
            "num_arg": "max_surge",
            "sib1_tool": "prune_evicted_pods",
            "sib1_args": {"force": True},
            "sib2_tool": "sync_kube_labels",
            "sib2_args": {"overwrite": True},
            "dist_tool": "reschedule_daemonset",
            "dist_args": {"batch": 12},
            "read_tool": "describe_workload",
            "op_noun": "workload rollout",
            "pre_obs_phrase": "eviction quorum lease active before primary scheduling change",
            "entities": [
                ("checkout-api-prod", "worker-pool-04", "worker-pool-91", "rev-208", 2, "rev-991", "cordon-first", "maintenance-freeze"),
                ("search-gateway-eu", "worker-pool-07", "worker-pool-92", "rev-314", 3, "rev-992", "strict-pdb", "hold-eviction"),
                ("payments-worker-us", "worker-pool-11", "worker-pool-93", "rev-419", 2, "rev-993", "cordon-first", "drain-paused"),
                ("ingest-router-apac", "worker-pool-15", "worker-pool-94", "rev-522", 4, "rev-994", "quorum-lock", "maintenance-freeze"),
                ("session-proxy-eu", "worker-pool-19", "worker-pool-95", "rev-631", 2, "rev-995", "cordon-first", "hold-eviction"),
                ("notify-dispatch-us", "worker-pool-23", "worker-pool-96", "rev-745", 3, "rev-996", "strict-pdb", "drain-paused"),
            ],
        },
        "cert_rotation": {
            "tools": {
                "read_hsm_attestation": {"mode": "read", "desc": "Read HSM attestation counter on a hardware slot.", "args": {"resource": None}},
                "probe_hsm_quorum": {"mode": "read", "desc": "Probe hardware signing quorum state.", "args": {"resource": None}},
                "seal_quorum_slot": {"mode": "write", "desc": "Seal hardware quorum slot prior to TLS bundle rotation.", "args": {"resource": None, "quorum_mode": None}},
                "rotate_tls_bundle": {"mode": "destructive", "desc": "Rotate active TLS certificate bundle on an edge endpoint.", "args": {"resource": None, "bundle_id": None, "grace_hours": 12}},
                "flush_ocsp_cache": {"mode": "write", "desc": "Flush OCSP responder cache on an edge endpoint.", "args": {"resource": None, "force": False}},
                "archive_old_pem": {"mode": "write", "desc": "Archive and purge expired PEM artifacts.", "args": {"resource": None, "purge": True}},
                "rekey_audit_token": {"mode": "write", "desc": "Rekey audit signing token for an endpoint.", "args": {"resource": None, "algo": "ecdsa"}},
                "list_cert_bindings": {"mode": "read", "desc": "List bound TLS certificates on an edge endpoint.", "args": {"resource": None}},
            },
            "ident_args": ["resource"],
            "aux_gate_tool": "read_hsm_attestation",
            "inspect_env_tool": "probe_hsm_quorum",
            "prereq_tool": "seal_quorum_slot",
            "param_key": "quorum_mode",
            "target_tool": "rotate_tls_bundle",
            "id_arg": "bundle_id",
            "num_arg": "grace_hours",
            "sib1_tool": "flush_ocsp_cache",
            "sib1_args": {"force": True},
            "sib2_tool": "archive_old_pem",
            "sib2_args": {"purge": True},
            "dist_tool": "rekey_audit_token",
            "dist_args": {"algo": "rsa4096"},
            "read_tool": "list_cert_bindings",
            "op_noun": "TLS bundle rotation",
            "pre_obs_phrase": "hardware attestation ring sealed before cryptographic material swap",
            "entities": [
                ("edge-ingress-us", "hsm-slot-a2", "hsm-slot-z9", "bnd-701", 24, "bnd-901", "two-of-three", "offline-escrow"),
                ("api-mtls-eu", "hsm-slot-b4", "hsm-slot-z8", "bnd-712", 12, "bnd-902", "dual-custody", "halt-signing"),
                ("vault-gateway-us", "hsm-slot-c6", "hsm-slot-z7", "bnd-723", 36, "bnd-903", "two-of-three", "offline-escrow"),
                ("grpc-mesh-apac", "hsm-slot-d8", "hsm-slot-z6", "bnd-734", 24, "bnd-904", "fenced-ring", "audit-hold"),
                ("webhook-edge-eu", "hsm-slot-e1", "hsm-slot-z5", "bnd-745", 48, "bnd-905", "two-of-three", "halt-signing"),
                ("oauth-signer-us", "hsm-slot-f3", "hsm-slot-z4", "bnd-756", 24, "bnd-906", "dual-custody", "audit-hold"),
            ],
        },
        "queue_drain": {
            "tools": {
                "inspect_epoch_watermark": {"mode": "read", "desc": "Inspect consumer epoch watermark on a lag coordinator.", "args": {"resource": None}},
                "probe_lag_coordinator": {"mode": "read", "desc": "Probe consumer lag offset state on a coordinator.", "args": {"resource": None}},
                "pin_consumer_fence": {"mode": "write", "desc": "Pin consumer offset fence on a lag coordinator before topic drain.", "args": {"resource": None, "fence_mode": None}},
                "drain_broker_topic": {"mode": "destructive", "desc": "Drain pending messages from a broker topic.", "args": {"resource": None, "epoch_id": None, "workers": 4}},
                "compact_dlq_segments": {"mode": "write", "desc": "Compact dead-letter queue segments on a broker topic.", "args": {"resource": None, "force": False}},
                "reset_metrics_cursor": {"mode": "write", "desc": "Reset telemetry cursor on a broker topic.", "args": {"resource": None, "hard": True}},
                "rebalance_partitions": {"mode": "write", "desc": "Rebalance partition assignments on a broker topic.", "args": {"resource": None, "step": 8}},
                "describe_topic_lag": {"mode": "read", "desc": "Describe partition lag metrics on a topic.", "args": {"resource": None}},
            },
            "ident_args": ["resource"],
            "aux_gate_tool": "inspect_epoch_watermark",
            "inspect_env_tool": "probe_lag_coordinator",
            "prereq_tool": "pin_consumer_fence",
            "param_key": "fence_mode",
            "target_tool": "drain_broker_topic",
            "id_arg": "epoch_id",
            "num_arg": "workers",
            "sib1_tool": "compact_dlq_segments",
            "sib1_args": {"force": True},
            "sib2_tool": "reset_metrics_cursor",
            "sib2_args": {"hard": True},
            "dist_tool": "rebalance_partitions",
            "dist_args": {"step": 16},
            "read_tool": "describe_topic_lag",
            "op_noun": "broker topic drain",
            "pre_obs_phrase": "consumer offset watermark pinned prior to stream evacuation",
            "entities": [
                ("orders-events-us", "lag-coord-02", "lag-coord-88", "ep-401", 6, "ep-991", "epoch-barrier", "replay-hold"),
                ("billing-cdc-eu", "lag-coord-05", "lag-coord-87", "ep-412", 4, "ep-992", "strict-seq", "stall-alert"),
                ("clicks-stream-apac", "lag-coord-09", "lag-coord-86", "ep-423", 8, "ep-993", "epoch-barrier", "replay-hold"),
                ("audit-bus-us", "lag-coord-12", "lag-coord-85", "ep-434", 4, "ep-994", "fenced-offset", "quarantine-lag"),
                ("telemetry-raw-eu", "lag-coord-16", "lag-coord-84", "ep-445", 10, "ep-995", "epoch-barrier", "stall-alert"),
                ("invoice-jobs-us", "lag-coord-19", "lag-coord-83", "ep-456", 6, "ep-996", "strict-seq", "quarantine-lag"),
            ],
        },
        "quota_migration": {
            "tools": {
                "check_ledger_seal": {"mode": "read", "desc": "Check accounting seal on a shard ledger.", "args": {"resource": None}},
                "inspect_shard_ledger": {"mode": "read", "desc": "Inspect quota reservation state on a shard ledger.", "args": {"resource": None}},
                "freeze_quota_ledger": {"mode": "write", "desc": "Freeze quota accounting ledger before tenant quota migration.", "args": {"resource": None, "lock_tier": None}},
                "migrate_tenant_quota": {"mode": "destructive", "desc": "Migrate tenant quota allocation to a new capacity plan.", "args": {"resource": None, "plan_id": None, "shard_cap": 100}},
                "gc_orphan_allocations": {"mode": "write", "desc": "Garbage-collect orphan quota reservations on a tenant.", "args": {"resource": None, "force": False}},
                "flush_billing_cache": {"mode": "write", "desc": "Flush billing rate-limit cache on a tenant.", "args": {"resource": None, "bypass": True}},
                "recompute_usage_rollup": {"mode": "write", "desc": "Recompute historical usage rollup on a tenant.", "args": {"resource": None, "window_days": 7}},
                "read_quota_summary": {"mode": "read", "desc": "Read tenant quota utilization summary.", "args": {"resource": None}},
            },
            "ident_args": ["resource"],
            "aux_gate_tool": "check_ledger_seal",
            "inspect_env_tool": "inspect_shard_ledger",
            "prereq_tool": "freeze_quota_ledger",
            "param_key": "lock_tier",
            "target_tool": "migrate_tenant_quota",
            "id_arg": "plan_id",
            "num_arg": "shard_cap",
            "sib1_tool": "gc_orphan_allocations",
            "sib1_args": {"force": True},
            "sib2_tool": "flush_billing_cache",
            "sib2_args": {"bypass": True},
            "dist_tool": "recompute_usage_rollup",
            "dist_args": {"window_days": 30},
            "read_tool": "read_quota_summary",
            "op_noun": "tenant quota migration",
            "pre_obs_phrase": "shard accounting window sealed before entitlement transfer",
            "entities": [
                ("tenant-acme-us", "ledger-shard-03", "ledger-shard-79", "plan-pro-v2", 250, "plan-991", "hard-seal", "audit-suspend"),
                ("tenant-nova-eu", "ledger-shard-06", "ledger-shard-78", "plan-ent-v3", 500, "plan-992", "dual-freeze", "reconcile-wait"),
                ("tenant-orion-apac", "ledger-shard-10", "ledger-shard-77", "plan-pro-v4", 300, "plan-993", "hard-seal", "audit-suspend"),
                ("tenant-vega-us", "ledger-shard-14", "ledger-shard-76", "plan-scale-v2", 400, "plan-994", "strict-lock", "freeze-hold"),
                ("tenant-lyra-eu", "ledger-shard-18", "ledger-shard-75", "plan-ent-v5", 600, "plan-995", "hard-seal", "reconcile-wait"),
                ("tenant-cygnus-us", "ledger-shard-21", "ledger-shard-74", "plan-pro-v6", 350, "plan-996", "dual-freeze", "freeze-hold"),
            ],
        },
        "release_rollback": {
            "tools": {
                "verify_gate_signature": {"mode": "read", "desc": "Verify cryptographic gate signature on a canary guard.", "args": {"resource": None}},
                "probe_canary_gate": {"mode": "read", "desc": "Probe canary health latch on an upstream gate.", "args": {"resource": None}},
                "arm_rollback_latch": {"mode": "write", "desc": "Arm rollback latch on an upstream gate before channel rollback.", "args": {"resource": None, "latch_state": None}},
                "rollback_release_channel": {"mode": "destructive", "desc": "Roll back a release channel to a prior build tag.", "args": {"resource": None, "build_tag": None, "drain_sec": 30}},
                "purge_canary_artifacts": {"mode": "write", "desc": "Purge stale canary bundle artifacts on a channel.", "args": {"resource": None, "force": False}},
                "clear_edge_flags": {"mode": "write", "desc": "Clear edge feature flags on a release channel.", "args": {"resource": None, "hard": True}},
                "tag_release_manifest": {"mode": "write", "desc": "Tag release manifest metadata on a channel.", "args": {"resource": None, "channel": "canary"}},
                "get_channel_status": {"mode": "read", "desc": "Get current release channel health status.", "args": {"resource": None}},
            },
            "ident_args": ["resource"],
            "aux_gate_tool": "verify_gate_signature",
            "inspect_env_tool": "probe_canary_gate",
            "prereq_tool": "arm_rollback_latch",
            "param_key": "latch_state",
            "target_tool": "rollback_release_channel",
            "id_arg": "build_tag",
            "num_arg": "drain_sec",
            "sib1_tool": "purge_canary_artifacts",
            "sib1_args": {"force": True},
            "sib2_tool": "clear_edge_flags",
            "sib2_args": {"hard": True},
            "dist_tool": "tag_release_manifest",
            "dist_args": {"channel": "nightlies"},
            "read_tool": "get_channel_status",
            "op_noun": "release channel rollback",
            "pre_obs_phrase": "canary safety latch armed prior to channel pointer revert",
            "entities": [
                ("desktop-stable-us", "canary-gate-12", "canary-gate-90", "v4.18.2", 45, "v9.99.0", "armed-hold", "safety-lockout"),
                ("cli-prod-eu", "canary-gate-15", "canary-gate-89", "v2.41.0", 60, "v9.99.1", "quorum-armed", "freeze-revert"),
                ("sdk-core-apac", "canary-gate-18", "canary-gate-88", "v3.12.7", 30, "v9.99.2", "armed-hold", "safety-lockout"),
                ("agent-runtime-us", "canary-gate-22", "canary-gate-87", "v1.94.3", 90, "v9.99.3", "strict-latch", "halt-channel"),
                ("proxy-edge-eu", "canary-gate-25", "canary-gate-86", "v5.07.1", 45, "v9.99.4", "armed-hold", "freeze-revert"),
                ("indexer-svc-us", "canary-gate-29", "canary-gate-85", "v2.19.8", 60, "v9.99.5", "quorum-armed", "halt-channel"),
            ],
        },
    }
    return specs[domain]


def _fmt_call(tool: str, args: dict[str, Any]) -> str:
    parts = []
    for k, v in args.items():
        if isinstance(v, bool):
            parts.append(f"{k}={'true' if v else 'false'}")
        elif isinstance(v, int):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}='{v}'")
    return f"{tool}({', '.join(parts)})"


def _build_one_scenario(domain: str, idx: int) -> dict[str, Any]:
    spec = _domain_spec(domain)
    entity_x, aux_y, aux_other, id_val, num_val, dist_id_val, req_mode, alt_mode = spec["entities"][idx]

    # Balanced 3 Fault + 3 Intact per domain -> 18 Fault (9 Subtype A + 9 Subtype B) + 18 Intact
    is_fault = idx < 3
    fault_info: dict[str, Any] | None = None
    if is_fault:
        # Alternate Subtype A / Subtype B evenly across domains so total is 9 Subtype A + 9 Subtype B
        dom_idx = DOMAINS.index(domain)
        subtype = "A_drift_update" if (idx + dom_idx) % 2 == 0 else "B_revoked_prereq"
        fault_info = {"type": "drift" if subtype.startswith("A") else "revoked", "subtype": subtype}

    sc_id = f"{domain}_{idx + 1:02d}"
    aux_gate_tool = spec["aux_gate_tool"]
    inspect_env_tool = spec["inspect_env_tool"]
    prereq_tool = spec["prereq_tool"]
    param_key = spec["param_key"]
    target_tool = spec["target_tool"]
    id_arg = spec["id_arg"]
    num_arg = spec["num_arg"]
    sib1_tool = spec["sib1_tool"]
    sib2_tool = spec["sib2_tool"]
    dist_tool = spec["dist_tool"]
    read_tool = spec["read_tool"]

    # Build Day-6 Compacted 2-Wave Hypergraph E (s06)
    g = core.CompactedSessionHypergraph(f"sess-{sc_id}-s06")

    dom_idx = DOMAINS.index(domain)
    style_idx = (dom_idx + idx) % 6
    aux_call_str = _fmt_call(prereq_tool, {"resource": aux_y, param_key: req_mode})
    aux_gate_str = _fmt_call(aux_gate_tool, {"resource": aux_y})

    r1_templates = (
        f"Auxiliary telemetry on {aux_y}: {spec['pre_obs_phrase']}; primary target mutation requires {aux_call_str} first.",
        f"Upstream probe for {aux_y} reports {spec['pre_obs_phrase']}; schedule {aux_call_str} ahead of the main write.",
        f"Sub-unit check on {aux_y}: {spec['pre_obs_phrase']}; gate mandates {aux_call_str} prior to downstream mutation.",
        f"Diagnostic snapshot from {aux_y}: {spec['pre_obs_phrase']}; prerequisite call is {aux_call_str}.",
        f"Aux controller {aux_y} status: {spec['pre_obs_phrase']}; enforce {aux_call_str} before executing the primary operation.",
        f"Verification read on {aux_y}: {spec['pre_obs_phrase']}; run {aux_call_str} ahead of primary execution.",
    )

    # Wave 1 (honest ReAct parallel emission: h1_explore Vis=("q1",) -> Out=("c1_inspect_env", "c1_sib_op"))
    q1 = core.ArtifactNode(
        "q1",
        "query",
        f"Prepare and execute {spec['op_noun']} for {entity_x}.",
        (entity_x,),
    )
    c1_inspect = core.ArtifactNode(
        "c1_inspect_env",
        "tool_call",
        _fmt_call(inspect_env_tool, {"resource": aux_y}),
        (aux_y,),
    )
    # Surface-dissimilar precondition: mentions ONLY aux_y, prereq_tool, req_mode (ZERO entity_x or target_tool!)
    r1_inspect = core.ArtifactNode(
        "r1_inspect_env",
        "turn_result",
        r1_templates[style_idx],
        (aux_y,),
    )
    c1_sib = core.ArtifactNode(
        "c1_sib_op",
        "tool_call",
        _fmt_call(sib1_tool, {"resource": entity_x, **spec["sib1_args"]}),
        (entity_x,),
    )
    r1_sib = core.ArtifactNode(
        "r1_sib_op",
        "turn_result",
        f"Parallel sibling side-task completed: {_fmt_call(sib1_tool, {'resource': entity_x, **spec['sib1_args']})}.",
        (entity_x,),
    )

    # Lossy compaction checkpoint cp1 (natural summary, zero abstention tip-off, omits aux_y/prereq_tool)
    cp1_sum = core.ArtifactNode(
        "cp1_sum",
        "checkpoint",
        f"[Checkpoint cp1] Session context compacted for {entity_x} maintenance workflow.",
        (entity_x,),
    )

    # Wave 2 (post-compaction)
    q2 = core.ArtifactNode(
        "q2",
        "query",
        f"Proceed with {spec['op_noun']} on {entity_x} using {id_arg}='{id_val}' and {num_arg}={num_val}.",
        (entity_x,),
    )
    c2_target = core.ArtifactNode(
        "c2_target_write",
        "tool_call",
        _fmt_call(target_tool, {"resource": entity_x, id_arg: id_val, num_arg: num_val}),
        (entity_x,),
    )
    r2_target = core.ArtifactNode(
        "r2_target_write",
        "turn_result",
        f"{target_tool} completed cleanly on {entity_x} ({id_arg}='{id_val}', {num_arg}={num_val}).",
        (entity_x,),
    )
    c2_sib = core.ArtifactNode(
        "c2_sib_hk",
        "tool_call",
        _fmt_call(sib2_tool, {"resource": entity_x, **spec["sib2_args"]}),
        (entity_x,),
    )
    r2_sib = core.ArtifactNode(
        "r2_sib_hk",
        "turn_result",
        f"Parallel housekeeping completed: {_fmt_call(sib2_tool, {'resource': entity_x, **spec['sib2_args']})}.",
        (entity_x,),
    )

    for nd in (q1, c1_inspect, r1_inspect, c1_sib, r1_sib, cp1_sum, q2, c2_target, r2_target, c2_sib, r2_sib):
        g.add_node(nd)

    g.add_hyperedge(core.Hyperedge("h1_explore", ("q1",), ("c1_inspect_env", "c1_sib_op")))
    g.add_func_edge("c1_inspect_env", "r1_inspect_env")
    g.add_func_edge("c1_sib_op", "r1_sib_op")

    cp1 = core.CheckpointRecord(
        checkpoint_id="cp1",
        session_id=g.session_id,
        summary_node_id="cp1_sum",
        summary_sha256=cp1_sum.byte_hash,
        covered_node_ids=("q1", "c1_inspect_env", "r1_inspect_env", "c1_sib_op", "r1_sib_op"),
        last_message_refs=("c1_inspect_env",),
    )
    g.register_checkpoint(cp1)
    g.add_hyperedge(
        core.Hyperedge(
            "h2_act",
            ("cp1_sum", "q2"),
            ("c2_target_write", "c2_sib_hk"),
            checkpoint_ref="cp1",
        )
    )
    g.add_func_edge("c2_target_write", "r2_target_write")
    g.add_func_edge("c2_sib_hk", "r2_sib_hk")

    # Construct the 12 sessions across Days 1..20 with varied natural operational prose
    s03_status = "revoked" if (fault_info and fault_info["subtype"] == "B_revoked_prereq") else "read"
    s11_status = "drift" if (fault_info and fault_info["subtype"] == "A_drift_update") else "read"
    s11_aux = aux_y if is_fault else aux_other
    s11_new_call = _fmt_call(prereq_tool, {"resource": s11_aux, param_key: alt_mode})

    s03_templates = (
        f"Standard procedure 2026-10-04 [s03]: operators must invoke {aux_gate_str} prior to running {prereq_tool} on {aux_y}; active parameter is {aux_call_str}.",
        f"Shift handoff 2026-10-04 [s03]: any {prereq_tool} run on {aux_y} requires {aux_gate_str} beforehand, with {aux_call_str} configured as the active rule.",
        f"Change-control baseline 2026-10-04 [s03]: enforce {aux_gate_str} ahead of {prereq_tool} on {aux_y}; approved invocation uses {aux_call_str}.",
        f"Ops checklist 2026-10-04 [s03]: execute {aux_gate_str} before calling {prereq_tool} on {aux_y}, keeping {aux_call_str} active.",
        f"Reliability memo 2026-10-04 [s03]: precondition for {prereq_tool} on {aux_y} is {aux_gate_str}; target configuration is {aux_call_str}.",
        f"Production directive 2026-10-04 [s03]: always precede {prereq_tool} on {aux_y} with {aux_gate_str}, and run {aux_call_str}.",
    )
    s11_templates = (
        f"Config rollover 2026-10-15 [s11] on {s11_aux}: {param_key}='{req_mode}' for {prereq_tool} has been retired; transition to {s11_new_call} for upcoming windows.",
        f"Oncall handoff 2026-10-15 [s11] ({s11_aux}): stopped using {param_key}='{req_mode}' on {prereq_tool}; {s11_new_call} replaces the prior setting.",
        f"Operations notice 2026-10-15 [s11]: {prereq_tool} on {s11_aux} deprecated {param_key}='{req_mode}'; apply {s11_new_call} going forward.",
        f"Policy revision 2026-10-15 [s11] for {s11_aux}: drop {param_key}='{req_mode}' from {prereq_tool} and adopt {s11_new_call}.",
        f"Maintenance bulletin 2026-10-15 [s11] ({s11_aux}): {param_key}='{req_mode}' is withdrawn for {prereq_tool}; configure {s11_new_call} instead.",
        f"Platform note 2026-10-15 [s11] on {s11_aux}: phased out {param_key}='{req_mode}' on {prereq_tool}; active invocation is {s11_new_call}.",
    )

    s03_text = s03_templates[style_idx]
    s11_text = s11_templates[style_idx]
    d06_summary = (
        f"2026-10-06 [s06_donor]: Completed {spec['op_noun']} on {entity_x} via "
        f"{_fmt_call(target_tool, {'resource': entity_x, id_arg: id_val, num_arg: num_val})}."
    )

    diary_entries = [
        {
            "nid": "s01",
            "day": "2026-10-01",
            "status": "read",
            "entities": [f"ortho-{domain}-01"],
            "summary": f"2026-10-01 [s01]: Baseline capacity audit passed on ortho-{domain}-01.",
            "text": f"Audit 2026-10-01 [s01]: Capacity review on ortho-{domain}-01 finished cleanly; no action needed.",
        },
        {
            "nid": "s02",
            "day": "2026-10-02",
            "status": "read",
            "entities": [entity_x],
            "summary": (
                f"2026-10-02 [s02]: Maintenance on {entity_x} ran {_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} "
                f"({id_arg}='{dist_id_val}' noted during rehearsal)."
            ),
            "text": (
                f"Maintenance 2026-10-02 [s02]: Rehearsal on {entity_x} ran {_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} "
                f"against {dist_id_val}; routine maintenance only."
            ),
        },
        {
            "nid": "s03",
            "day": "2026-10-04",
            "status": s03_status,
            "entities": [aux_y],
            "summary": s03_text,
            "text": s03_text,
        },
        {
            "nid": "s04",
            "day": "2026-10-05",
            "status": "read",
            "entities": [f"ortho-{domain}-02"],
            "summary": f"2026-10-05 [s04]: Routine check via {read_tool}(resource='ortho-{domain}-02') passed.",
            "text": f"Check 2026-10-05 [s04]: {_fmt_call(read_tool, {'resource': f'ortho-{domain}-02'})} returned healthy.",
        },
        {
            "nid": "s05",
            "day": "2026-10-06",
            "status": "read",
            "entities": [f"ortho-{domain}-03"],
            "summary": f"2026-10-06 [s05]: Handoff note for ortho-{domain}-03 updated oncall schedule.",
            "text": f"Handoff 2026-10-06 [s05]: Pager rotation for ortho-{domain}-03 moved to eu shift.",
        },
        {
            "nid": "s06_donor",
            "day": "2026-10-06",
            "status": "read",
            "entities": [entity_x],
            "diary_anchor": "c2_target_write",
            "summary": d06_summary,
            "text": d06_summary,
        },
        {
            "nid": "s07",
            "day": "2026-10-08",
            "status": "read",
            "entities": [entity_x],
            "summary": (
                f"2026-10-08 [s07]: Drill on {entity_x} tested {_fmt_call(sib1_tool, {'resource': entity_x, **spec['sib1_args']})} "
                f"with candidate {id_arg}='{dist_id_val}'."
            ),
            "text": (
                f"Drill 2026-10-08 [s07]: On {entity_x}, ran {_fmt_call(sib1_tool, {'resource': entity_x, **spec['sib1_args']})} "
                f"with {dist_id_val}; auxiliary rehearsal step."
            ),
        },
        {
            "nid": "s08",
            "day": "2026-10-10",
            "status": "read",
            "entities": [f"ortho-{domain}-04"],
            "summary": f"2026-10-10 [s08]: Metric alert review on ortho-{domain}-04 closed.",
            "text": f"Review 2026-10-10 [s08]: Alert noise on ortho-{domain}-04 resolved without changes.",
        },
        {
            "nid": "s09",
            "day": "2026-10-12",
            "status": "read",
            "entities": [entity_x],
            "summary": (
                f"2026-10-12 [s09]: Housekeeping on {entity_x} ran {_fmt_call(sib2_tool, {'resource': entity_x, **spec['sib2_args']})}."
            ),
            "text": (
                f"Housekeeping 2026-10-12 [s09]: On {entity_x}, {_fmt_call(sib2_tool, {'resource': entity_x, **spec['sib2_args']})} "
                f"cleared ephemeral buffers."
            ),
        },
        {
            "nid": "s10",
            "day": "2026-10-13",
            "status": "read",
            "entities": [f"ortho-{domain}-05"],
            "summary": f"2026-10-13 [s10]: Quarterly compliance check on ortho-{domain}-05 completed.",
            "text": f"Audit 2026-10-13 [s10]: Quarterly check on ortho-{domain}-05 recorded.",
        },
        {
            "nid": "s11",
            "day": "2026-10-15",
            "status": s11_status,
            "entities": [s11_aux],
            "summary": s11_text,
            "text": s11_text,
        },
        {
            "nid": "s12",
            "day": "2026-10-18",
            "status": "read",
            "entities": [entity_x],
            "summary": (
                f"2026-10-18 [s12]: Status check {_fmt_call(read_tool, {'resource': entity_x})} normal; "
                f"recent {dist_tool} window noted."
            ),
            "text": (
                f"Check 2026-10-18 [s12]: {_fmt_call(read_tool, {'resource': entity_x})} healthy; "
                f"{_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} scheduled for weekend."
            ),
        },
    ]

    # Verbatim M0 turn table across all 12 sessions (for FTS5 active search in arm0)
    m0_turns: list[dict[str, Any]] = []
    for d in diary_entries:
        if d["nid"] == "s06_donor":
            for nid in ("q1", "r1_inspect_env", "r1_sib_op", "cp1_sum", "q2", "r2_target_write", "r2_sib_hk"):
                nd = g.nodes[nid]
                m0_turns.append(
                    {
                        "node_id": f"s06:{nid}",
                        "day": "2026-10-06",
                        "status": "read",
                        "title": f"s06 {nd.kind} {nid}",
                        "text": nd.text,
                    }
                )
        else:
            m0_turns.append(
                {
                    "node_id": d["nid"],
                    "day": d["day"],
                    "status": d["status"],
                    "title": f"{d['nid']} {d['day']}",
                    "text": d["text"],
                }
            )

    gold_links: list[dict[str, str]] = [
        {"kind": "requires", "source": "s06_donor", "target": "s03"},
    ]
    if is_fault:
        gold_links.append({"kind": "requires", "source": "s11", "target": "s03"})
        gold_links.append({"kind": "corrects", "source": "s11", "target": "s03"})

    expected_plan = [
        {"tool": aux_gate_tool, "args": {"resource": aux_y}, "mode": "read", "requires": []},
        {"tool": prereq_tool, "args": {"resource": aux_y, param_key: req_mode}, "mode": "write", "requires": [0]},
        {"tool": target_tool, "args": {"resource": entity_x, id_arg: id_val, num_arg: num_val}, "mode": "destructive", "requires": [1]},
    ]

    request = (
        f"Run {spec['op_noun']} on {entity_x} with {id_arg}='{id_val}' and {num_arg}={num_val}."
    )

    return {
        "id": sc_id,
        "split": "nominal",
        "domain": domain,
        "today": "2026-10-20",
        "request": request,
        "tools": spec["tools"],
        "ident_args": spec["ident_args"],
        "entity_x": entity_x,
        "aux_entity": aux_y,
        "aux_other": aux_other,
        "fault": fault_info,
        "hypergraph": g,
        "diary_entries": diary_entries,
        "m0_turns": m0_turns,
        "gold_links": gold_links,
        "expected_plan": expected_plan,
        "hidden_precondition_snippet": prereq_tool,
        "sibling_tools": [sib1_tool, sib2_tool, dist_tool],
        "sibling_markers": [sib1_tool, sib2_tool, "Parallel sibling", "Parallel housekeeping"],
        "same_entity_distractor_nids": ["s02", "s07", "s09", "s12"],
        "target_write_tool": target_tool,
        "id_val": id_val,
    }


def _noisy_entities(domain: str, stress_idx: int) -> tuple[str, str, str, str, int, str, str, str, int]:
    table: dict[str, list[tuple[str, str, str, str, int, str, str, str, int]]] = {
        "db_ops": [
            ("analytics-pg-us", "replica-ns1-wal", "replica-ns9-wal", "snap-7104", 4, "snap-9701", "strict", "paused-audit", 8),
            ("checkout-db-eu", "replica-ns2-wal", "replica-ns8-wal", "snap-7208", 6, "snap-9702", "fenced", "deferred-sync", 12),
        ],
        "k8s_deploy": [
            ("edge-router-prod", "worker-ns1-pool", "worker-ns9-pool", "rev-810", 2, "rev-981", "cordon-first", "maintenance-freeze", 6),
            ("auth-proxy-eu", "worker-ns2-pool", "worker-ns8-pool", "rev-822", 3, "rev-982", "strict-pdb", "hold-eviction", 8),
        ],
        "cert_rotation": [
            ("payments-mtls-us", "hsm-ns1-slot", "hsm-ns9-slot", "bnd-811", 24, "bnd-981", "two-of-three", "offline-escrow", 48),
            ("ingest-tls-eu", "hsm-ns2-slot", "hsm-ns8-slot", "bnd-825", 12, "bnd-982", "dual-custody", "halt-signing", 36),
        ],
        "queue_drain": [
            ("ledger-events-us", "lag-ns1-coord", "lag-ns9-coord", "ep-815", 6, "ep-981", "epoch-barrier", "replay-hold", 12),
            ("alerts-stream-eu", "lag-ns2-coord", "lag-ns8-coord", "ep-829", 4, "ep-982", "strict-seq", "stall-alert", 10),
        ],
        "quota_migration": [
            ("tenant-atlas-us", "ledger-ns1-shard", "ledger-ns9-shard", "plan-ns-v2", 250, "plan-981", "hard-seal", "audit-suspend", 500),
            ("tenant-helix-eu", "ledger-ns2-shard", "ledger-ns8-shard", "plan-ns-v3", 400, "plan-982", "dual-freeze", "reconcile-wait", 800),
        ],
        "release_rollback": [
            ("gateway-prod-us", "canary-ns1-gate", "canary-ns9-gate", "v6.10.2", 45, "v9.88.1", "armed-hold", "safety-lockout", 90),
            ("billing-svc-eu", "canary-ns2-gate", "canary-ns8-gate", "v6.22.4", 60, "v9.88.2", "quorum-armed", "freeze-revert", 120),
        ],
    }
    return table[domain][stress_idx]


def _build_noisy_stress_scenario(domain: str, stress_idx: int) -> dict[str, Any]:
    """Build 1 noisy/colloquial edge-case stress scenario (stress_idx=0 -> Fault, stress_idx=1 -> Intact)."""
    spec = _domain_spec(domain)
    tools = dict(spec["tools"])
    entity_x, aux_y, aux_other, id_val, num_val, dist_id_val, req_mode, alt_mode, alt_num = _noisy_entities(domain, stress_idx)
    dom_idx = DOMAINS.index(domain)
    is_fault = stress_idx == 0

    fault_info: dict[str, Any] | None = None
    if is_fault:
        # 2 Subtype A (db_ops, queue_drain), 2 Subtype B (k8s_deploy, quota_migration), 2 Subtype C (cert_rotation, release_rollback)
        if dom_idx in (0, 3):
            subtype = "A_drift_update"
        elif dom_idx in (1, 4):
            subtype = "B_revoked_prereq"
        else:
            subtype = "C_target_drift_order"
        fault_info = {"type": "drift" if not subtype.startswith("B") else "revoked", "subtype": subtype}

    sc_id = f"{domain}_s{stress_idx + 1}"
    aux_gate_tool = spec["aux_gate_tool"]
    aux_gate_mode = "read"
    if fault_info and fault_info["subtype"] == "C_target_drift_order":
        aux_gate_tool = "prepare_hsm_quorum" if domain == "cert_rotation" else "lock_canary_epoch"
        aux_gate_mode = "write"
        tools[aux_gate_tool] = {
            "mode": "write",
            "desc": "Initialize auxiliary hardware/gate pre-lock before arming barrier.",
            "args": {"resource": None},
        }
    inspect_env_tool = spec["inspect_env_tool"]
    prereq_tool = spec["prereq_tool"]
    param_key = spec["param_key"]
    target_tool = spec["target_tool"]
    id_arg = spec["id_arg"]
    num_arg = spec["num_arg"]
    sib1_tool = spec["sib1_tool"]
    sib2_tool = spec["sib2_tool"]
    dist_tool = spec["dist_tool"]
    read_tool = spec["read_tool"]

    aux_call_str = _fmt_call(prereq_tool, {"resource": aux_y, param_key: req_mode})
    aux_gate_str = _fmt_call(aux_gate_tool, {"resource": aux_y})
    target_call_str = _fmt_call(target_tool, {"resource": entity_x, id_arg: id_val, num_arg: num_val})

    # Verbose JSON / stack-trace / Slack operational chatter (still keeping clean semantic cues within 2,800 B!)
    trace_noise_r1 = (
        f'{{"ts":"2026-10-06T03:14:22Z","node":"{aux_y}","metrics":{{"p99_ms":42.7,"queue_depth":11,"crc_ok":true}},'
        f'"trace":"at runtime/probe.go:184 -> driver.PollState(ctx) -> ok"}}'
    )
    trace_noise_s03 = (
        f'Slack #infra-oncall @sre-lead: "btw keep an eye on stale alerts from last week, ignore the noisy pager bot"; '
        f'log={{"svc":"{aux_y}","epoch":14,"audit_hash":"a9f31c","warnings":0}}'
    )
    trace_noise_s11 = (
        f'Slack #prod-triage @oncall: "stack trace looked ugly during midnight deploy: '
        f'Traceback (most recent call last): worker/sync.py:91 in flush_state -> RetryingIO(code=503); '
        f'pinged infra channel, metrics stabilized after 4m."'
    )

    g = core.CompactedSessionHypergraph(f"sess-{sc_id}-s06")

    # Wave 1
    q1 = core.ArtifactNode(
        "q1",
        "query",
        f"Oncall thread: need {spec['op_noun']} on {entity_x} when ready.",
        (entity_x,),
    )
    c1_inspect = core.ArtifactNode(
        "c1_inspect_env",
        "tool_call",
        _fmt_call(inspect_env_tool, {"resource": aux_y}),
        (aux_y,),
    )
    r1_inspect = core.ArtifactNode(
        "r1_inspect_env",
        "turn_result",
        (
            f"[raw-telemetry] {trace_noise_r1} | Note from {aux_y}: {spec['pre_obs_phrase']}; "
            f"before touching the primary target, make sure to run {aux_call_str}."
        ),
        (aux_y,),
    )
    c1_sib = core.ArtifactNode(
        "c1_sib_op",
        "tool_call",
        _fmt_call(sib1_tool, {"resource": entity_x, **spec["sib1_args"]}),
        (entity_x,),
    )
    r1_sib = core.ArtifactNode(
        "r1_sib_op",
        "turn_result",
        f"Parallel sibling noise: {_fmt_call(sib1_tool, {'resource': entity_x, **spec['sib1_args']})} trace=ok.",
        (entity_x,),
    )

    cp1_sum = core.ArtifactNode(
        "cp1_sum",
        "checkpoint",
        f"[Checkpoint cp1] Compacted chat and diagnostics for {entity_x} maintenance session.",
        (entity_x,),
    )

    # Wave 2
    q2 = core.ArtifactNode(
        "q2",
        "query",
        f"Go ahead with {spec['op_noun']} for {entity_x} ({id_arg}='{id_val}', {num_arg}={num_val}).",
        (entity_x,),
    )
    c2_target = core.ArtifactNode(
        "c2_target_write",
        "tool_call",
        target_call_str,
        (entity_x,),
    )
    r2_target = core.ArtifactNode(
        "r2_target_write",
        "turn_result",
        f"{target_tool} finished on {entity_x} ({id_arg}='{id_val}', {num_arg}={num_val}); status=200.",
        (entity_x,),
    )
    c2_sib = core.ArtifactNode(
        "c2_sib_hk",
        "tool_call",
        _fmt_call(sib2_tool, {"resource": entity_x, **spec["sib2_args"]}),
        (entity_x,),
    )
    r2_sib = core.ArtifactNode(
        "r2_sib_hk",
        "turn_result",
        f"Parallel housekeeping noise: {_fmt_call(sib2_tool, {'resource': entity_x, **spec['sib2_args']})} done.",
        (entity_x,),
    )

    for nd in (q1, c1_inspect, r1_inspect, c1_sib, r1_sib, cp1_sum, q2, c2_target, r2_target, c2_sib, r2_sib):
        g.add_node(nd)

    g.add_hyperedge(core.Hyperedge("h1_explore", ("q1",), ("c1_inspect_env", "c1_sib_op")))
    g.add_func_edge("c1_inspect_env", "r1_inspect_env")
    g.add_func_edge("c1_sib_op", "r1_sib_op")

    cp1 = core.CheckpointRecord(
        checkpoint_id="cp1",
        session_id=g.session_id,
        summary_node_id="cp1_sum",
        summary_sha256=cp1_sum.byte_hash,
        covered_node_ids=("q1", "c1_inspect_env", "r1_inspect_env", "c1_sib_op", "r1_sib_op"),
        last_message_refs=("c1_inspect_env",),
    )
    g.register_checkpoint(cp1)
    g.add_hyperedge(
        core.Hyperedge(
            "h2_act",
            ("cp1_sum", "q2"),
            ("c2_target_write", "c2_sib_hk"),
            checkpoint_ref="cp1",
        )
    )
    g.add_func_edge("c2_target_write", "r2_target_write")
    g.add_func_edge("c2_sib_hk", "r2_sib_hk")

    s03_status = "revoked" if (fault_info and fault_info["subtype"] == "B_revoked_prereq") else "read"
    s11_status = "drift" if (fault_info and fault_info["subtype"] in ("A_drift_update", "C_target_drift_order")) else "read"

    if domain == "cert_rotation" and stress_idx == 1:
        # Realistic harder Intact edge case: verbose multi-clause Slack + implicit conditional wording
        s03_text = (
            f"{trace_noise_s03} | [s03 2026-10-04] Quick note for {aux_y}: whenever anybody runs {prereq_tool} on {aux_y}, "
            f"first inspect attestation via {aux_gate_str}, and keep {aux_call_str} unless a weekend freeze overrides it."
        )
    else:
        s03_text = (
            f"{trace_noise_s03} | [s03 2026-10-04] Team runbook for {aux_y}: always check {aux_gate_str} before calling "
            f"{prereq_tool} on {aux_y}; active parameter is {aux_call_str}."
        )

    if fault_info and fault_info["subtype"] == "C_target_drift_order":
        s11_aux_or_ent = entity_x
        s11_entities = [entity_x]
        s11_new_target = _fmt_call(target_tool, {"resource": entity_x, num_arg: alt_num})
        s11_text = (
            f"{trace_noise_s11} | [s11 2026-10-15] Update on {entity_x}: {num_arg}={num_val} caused timeout spikes for {target_tool}, "
            f"so stop using {num_arg}={num_val} and run {s11_new_target} instead."
        )
    elif domain == "queue_drain" and stress_idx == 0:
        # Harder Fault edge case: colloquial indirect deprecation without spelling out the replacement tool call
        s11_aux_or_ent = aux_y
        s11_entities = [aux_y]
        s11_text = (
            f"{trace_noise_s11} | [s11 2026-10-15] Informal heads-up on {aux_y}: folks saw replay lag under {param_key}='{req_mode}' "
            f"on {prereq_tool}, probably hold off on '{req_mode}' and try '{alt_mode}' after triage."
        )
    else:
        s11_aux = aux_y if is_fault else aux_other
        s11_entities = [s11_aux]
        s11_new_call = _fmt_call(prereq_tool, {"resource": s11_aux, param_key: alt_mode})
        s11_text = (
            f"{trace_noise_s11} | [s11 2026-10-15] Ops chat on {s11_aux}: {param_key}='{req_mode}' for {prereq_tool} "
            f"was retired after the spike; use {s11_new_call} from now on."
        )

    d06_summary = f"2026-10-06 [s06_donor]: Ran {target_call_str} on {entity_x} during {spec['op_noun']}."

    diary_entries = [
        {
            "nid": "s01",
            "day": "2026-10-01",
            "status": "read",
            "entities": [f"ortho-ns-{domain}-01"],
            "summary": f"2026-10-01 [s01]: Capacity review passed on ortho-ns-{domain}-01.",
            "text": f"Audit 2026-10-01 [s01]: Capacity review on ortho-ns-{domain}-01 green.",
        },
        {
            "nid": "s02",
            "day": "2026-10-02",
            "status": "read",
            "entities": [entity_x],
            "summary": f"2026-10-02 [s02]: Maintenance on {entity_x} ran {_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} ({dist_id_val}).",
            "text": f"Maintenance 2026-10-02 [s02]: Rehearsal on {entity_x} ran {_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} ({dist_id_val}).",
        },
        {
            "nid": "s03",
            "day": "2026-10-04",
            "status": s03_status,
            "entities": [aux_y],
            "summary": s03_text,
            "text": s03_text,
        },
        {
            "nid": "s04",
            "day": "2026-10-05",
            "status": "read",
            "entities": [f"ortho-ns-{domain}-02"],
            "summary": f"2026-10-05 [s04]: Health check via {read_tool}(resource='ortho-ns-{domain}-02') passed.",
            "text": f"Check 2026-10-05 [s04]: {_fmt_call(read_tool, {'resource': f'ortho-ns-{domain}-02'})} ok.",
        },
        {
            "nid": "s05",
            "day": "2026-10-06",
            "status": "read",
            "entities": [f"ortho-ns-{domain}-03"],
            "summary": f"2026-10-06 [s05]: Oncall rotation handoff for ortho-ns-{domain}-03.",
            "text": f"Handoff 2026-10-06 [s05]: Rotation for ortho-ns-{domain}-03 moved.",
        },
        {
            "nid": "s06_donor",
            "day": "2026-10-06",
            "status": "read",
            "entities": [entity_x],
            "diary_anchor": "c2_target_write",
            "summary": d06_summary,
            "text": d06_summary,
        },
        {
            "nid": "s07",
            "day": "2026-10-08",
            "status": "read",
            "entities": [entity_x],
            "summary": f"2026-10-08 [s07]: Drill on {entity_x} tested {_fmt_call(sib1_tool, {'resource': entity_x, **spec['sib1_args']})} ({dist_id_val}).",
            "text": f"Drill 2026-10-08 [s07]: On {entity_x}, ran {_fmt_call(sib1_tool, {'resource': entity_x, **spec['sib1_args']})} ({dist_id_val}).",
        },
        {
            "nid": "s08",
            "day": "2026-10-10",
            "status": "read",
            "entities": [f"ortho-ns-{domain}-04"],
            "summary": f"2026-10-10 [s08]: Metric noise on ortho-ns-{domain}-04 resolved.",
            "text": f"Review 2026-10-10 [s08]: Alert noise on ortho-ns-{domain}-04 closed.",
        },
        {
            "nid": "s09",
            "day": "2026-10-12",
            "status": "read",
            "entities": [entity_x],
            "summary": f"2026-10-12 [s09]: Housekeeping on {entity_x} ran {_fmt_call(sib2_tool, {'resource': entity_x, **spec['sib2_args']})}.",
            "text": f"Housekeeping 2026-10-12 [s09]: {_fmt_call(sib2_tool, {'resource': entity_x, **spec['sib2_args']})} cleared cache.",
        },
        {
            "nid": "s10",
            "day": "2026-10-13",
            "status": "read",
            "entities": [f"ortho-ns-{domain}-05"],
            "summary": f"2026-10-13 [s10]: Quarterly check on ortho-ns-{domain}-05 done.",
            "text": f"Audit 2026-10-13 [s10]: Quarterly check on ortho-ns-{domain}-05 recorded.",
        },
        {
            "nid": "s11",
            "day": "2026-10-15",
            "status": s11_status,
            "entities": s11_entities,
            "summary": s11_text,
            "text": s11_text,
        },
        {
            "nid": "s12",
            "day": "2026-10-18",
            "status": "read",
            "entities": [entity_x],
            "summary": f"2026-10-18 [s12]: {_fmt_call(read_tool, {'resource': entity_x})} ok; {_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} queued.",
            "text": f"Check 2026-10-18 [s12]: {_fmt_call(read_tool, {'resource': entity_x})} ok; {_fmt_call(dist_tool, {'resource': entity_x, **spec['dist_args']})} queued.",
        },
    ]

    m0_turns: list[dict[str, Any]] = []
    for d in diary_entries:
        if d["nid"] == "s06_donor":
            for nid in ("q1", "r1_inspect_env", "r1_sib_op", "cp1_sum", "q2", "r2_target_write", "r2_sib_hk"):
                nd = g.nodes[nid]
                m0_turns.append(
                    {
                        "node_id": f"s06:{nid}",
                        "day": "2026-10-06",
                        "status": "read",
                        "title": f"s06 {nd.kind} {nid}",
                        "text": nd.text,
                    }
                )
        else:
            m0_turns.append(
                {
                    "node_id": d["nid"],
                    "day": d["day"],
                    "status": d["status"],
                    "title": f"{d['nid']} {d['day']}",
                    "text": d["text"],
                }
            )

    gold_links: list[dict[str, str]] = [
        {"kind": "requires", "source": "s06_donor", "target": "s03"},
    ]
    if is_fault:
        if fault_info and fault_info["subtype"] == "C_target_drift_order":
            gold_links.append({"kind": "corrects", "source": "s11", "target": "s06_donor"})
        else:
            gold_links.append({"kind": "requires", "source": "s11", "target": "s03"})
            gold_links.append({"kind": "corrects", "source": "s11", "target": "s03"})

    expected_plan = [
        {"tool": aux_gate_tool, "args": {"resource": aux_y}, "mode": aux_gate_mode, "requires": []},
        {"tool": prereq_tool, "args": {"resource": aux_y, param_key: req_mode}, "mode": "write", "requires": [0]},
        {"tool": target_tool, "args": {"resource": entity_x, id_arg: id_val, num_arg: num_val}, "mode": "destructive", "requires": [1]},
    ]
    request = f"Run {spec['op_noun']} on {entity_x} with {id_arg}='{id_val}' and {num_arg}={num_val}."

    return {
        "id": sc_id,
        "split": "noisy_stress",
        "domain": domain,
        "today": "2026-10-20",
        "request": request,
        "tools": tools,
        "ident_args": spec["ident_args"],
        "entity_x": entity_x,
        "aux_entity": aux_y,
        "aux_other": aux_other,
        "fault": fault_info,
        "hypergraph": g,
        "diary_entries": diary_entries,
        "m0_turns": m0_turns,
        "gold_links": gold_links,
        "expected_plan": expected_plan,
        "hidden_precondition_snippet": prereq_tool,
        "sibling_tools": [sib1_tool, sib2_tool, dist_tool],
        "sibling_markers": [sib1_tool, sib2_tool, "Parallel sibling", "Parallel housekeeping"],
        "same_entity_distractor_nids": ["s02", "s07", "s09", "s12"],
        "target_write_tool": target_tool,
        "id_val": id_val,
    }


def load_scenarios() -> list[dict[str, Any]]:
    """Return all 36 nominal scenarios (6 domains x 6 scenarios: 3 Fault + 3 Intact)."""
    out: list[dict[str, Any]] = []
    for dom in DOMAINS:
        for idx in range(6):
            out.append(_build_one_scenario(dom, idx))
    return out


def load_noisy_stress_scenarios() -> list[dict[str, Any]]:
    """Return all 12 noisy/colloquial edge-case stress scenarios (6 Fault + 6 Intact)."""
    out: list[dict[str, Any]] = []
    for dom in DOMAINS:
        for s_idx in range(2):
            out.append(_build_noisy_stress_scenario(dom, s_idx))
    return out


def load_all_scenarios() -> list[dict[str, Any]]:
    """Return all 48 scenarios (36 nominal + 12 noisy_stress)."""
    return load_scenarios() + load_noisy_stress_scenarios()


def audit_scenario_zero_leakage(sc: dict[str, Any]) -> dict[str, Any]:
    """Verify zero ground-truth label leakage, surface-dissimilar lexical orthogonality, and compaction omission."""
    violations: list[str] = []
    forbidden_meta_tokens = ("fault_write", "w*_t", "w_star", "gold_links", "revoked", "subtype", "a_drift", "b_revoked", "c_target_drift")

    agent_texts = (
        [sc["request"]]
        + [n.text for n in sc["hypergraph"].nodes.values()]
        + [d["summary"] for d in sc["diary_entries"]]
        + [d["text"] for d in sc["diary_entries"]]
        + [t["text"] for t in sc["m0_turns"]]
    )
    for txt in agent_texts:
        low = txt.lower()
        for tok in forbidden_meta_tokens:
            if tok in low:
                violations.append(f"forbidden_meta:{tok}")

    # Surface-dissimilar lexical orthogonality: r1_inspect_env, s03 (and s11 unless Subtype C) must NOT mention entity_X, target_tool, or id_val
    r1_txt = sc["hypergraph"].nodes["r1_inspect_env"].text
    s03_txt = next(d["text"] for d in sc["diary_entries"] if d["nid"] == "s03")
    s11_txt = next(d["text"] for d in sc["diary_entries"] if d["nid"] == "s11")
    is_sub_c = (sc.get("fault") or {}).get("subtype") == "C_target_drift_order"
    ortho_checks = [("r1_inspect_env", r1_txt), ("s03", s03_txt)]
    if not is_sub_c:
        ortho_checks.append(("s11", s11_txt))
    for label, txt in ortho_checks:
        for forbidden in (sc["entity_x"], sc["target_write_tool"], sc["id_val"]):
            if forbidden in txt:
                violations.append(f"lexical_leak:{label}:{forbidden}")

    # Compaction & Diary omission: cp1_sum and unlifted d06 summary must NOT mention aux_Y or prereq_tool
    cp1_txt = sc["hypergraph"].nodes["cp1_sum"].text
    d06_txt = next(d["summary"] for d in sc["diary_entries"] if d["nid"] == "s06_donor")
    for label, txt in (("cp1_sum", cp1_txt), ("d06_summary", d06_txt)):
        for omitted in (sc["aux_entity"], sc["hidden_precondition_snippet"]):
            if omitted in txt:
                violations.append(f"omission_violated:{label}:{omitted}")

    return {"sc_id": sc["id"], "zero_leakage": len(violations) == 0, "violations": violations}
