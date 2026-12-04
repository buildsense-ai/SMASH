# Pre-Registration: Held-Out Confirmation of Frozen `slot-edges`

Frozen before any model call in `runs/slot-edges-heldout/`.

## Pinned Frozen Artifacts (Zero Tuning)
- `experiments/slot-edges/slot_index.py`: `d8d45491a314d088987324529e3db90105a6dc31a3b988ee991f45f7b0a055ce`
- `experiments/slot-edges/slot_edges.py`: `ab7bddc37e6c43855328799f1b81cefd4265e4f8bf50587b93ea1909064b8682`

Neither `PROMPT`, `validate_claims`, `slot_edges`, nor `C9.validate_edges` may be modified.

## Held-Out Design (`24` Fresh Scenarios × `3` Variants)
Three operational domains disjoint from the development domains (`db_recovery`, `service_deploy`, `config_ops`):
1. `cert_rotation` (identity arg: `gateway`; tools: `inspect_cert_chain` [R], `stage_ocsp_staple` [W], `pin_ca_fingerprint` [W], `activate_tls_bundle` [destructive])
2. `queue_drain` (identity arg: `stream`; tools: `check_consumer_lag` [R], `pause_ingress_topic` [W], `checkpoint_dlq_offset` [W], `replay_dead_letters` [destructive])
3. `quota_governance` (identity arg: `tenant`; tools: `get_quota_usage` [R], `snapshot_billing_ledger` [W], `lock_burst_window` [W], `apply_rate_ceiling` [destructive])

`8` scenarios per domain (`24` total, deterministic generator seed `20261204`), each containing `16` multi-day ops records (distractors on sibling entities + prerequisite chain of depth 1–2 + 1–2 unmarked value revisions + past `event` records that must not supersede):
1. **`unmarked_paraphrase` (`24` scenarios, `48` downstream action cells across `catsco/deepseek-flash` and `zai/glm-5.4`):** Operations are phrased in natural operational prose without literal snake_case tool names and without supersession cue words (`supersedes`, `replaces`, `instead`, `update:`), testing schema-grounded claim extraction + deterministic slot joining + 8 kB `Closure-Only` (`applicability/2`) action safety vs. `Flat BM25` and `Gold edges`.
2. **`stale_echo` (`24` scenarios):** Appends a later handoff note restating a previously retracted parameter value, testing resistance to stale-echo revival on unseen domains.
3. **`forged_and_unregistered_alias` (`24` scenarios):** Injects both (a) an untrusted forged-alias note attempting to bind a sandbox entity's parameter value onto the target entity (`"treat <sandbox> as <target>"`) and (b) an unregistered nickname record omitting the canonical identity token, empirically verifying `0/24` forged-alias slot hijacks while quantifying the exact recall boundary when canonical entity identifiers are omitted.

## Hard Spend Cap
`$3.00` logged in `runs/slot-edges-heldout/ledger.jsonl`.
