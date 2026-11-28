# PledgeMem source tape implementation proposal

This design review covers server-side normalization of existing XiaoBa uploads. It supersedes the earlier proposal for a client journal and checkpoint. The material describes a proposal. The architecture page illustrates the processing stages. [Architecture comparison](architecture.html)

## Available evidence

XiaoBa uploads session JSONL. PledgeMem already maintains canonical files, scope attribution, append revisions, indexing queues and permission-aware readers. A turn may contain user input, the final reply, flattened call IDs, names, arguments, results and timestamps. Inspect the source to establish which fields exist. Apply a separate redaction and disclosure contract to arguments before exposing them.

One read-only production sample contained 83 raw tool calls. Its analysis projection retained 64. The raw record lacked model-step groupings. The sample establishes a call-coverage gap for that record. Recovering the context visible at each step would require further evidence.

## Proposed data flow

Build an ordered **source tape** directly from the canonical records. Preserve the canonical files and existing rich-v1 identities. Give the new reader and projection their own contracts. Reuse the existing summary, learning, Author, Verifier and Branch components.

```text
Existing XiaoBa session upload
  → PledgeMem canonical JSONL, attribution and revision
  → format and completeness audit
  → source tape with turns, ordered calls, content references and coverage
  → verified source reads and targeted backfill
  → run-level graph, goal-directed compression, daily entries and Skills
  → memory checkpoint and on-demand retrieval
```

| Boundary | Current path | Proposed server behavior |
| --- | --- | --- |
| Graph source | rich-v1 uses the redacted, bounded analysis projection | Read canonical records through a controlled reader independent of the 64-call cap. |
| Granularity | Each turn produces one Query with a fan-out to results | Label run-level summaries. Retain call ordinals and result bindings. Mark unknown response groups. |
| Ordering | The display can suggest step-level ReAct causality | Declare file, record and call-list order. Use a repeatable display order across streams. Causal claims require independent evidence. |
| Content | Historical capture can be incomplete | Track capture and recoverability separately. Backfill verified content and measure structural and body coverage. |
| Compression | Summaries and graphs have incomplete source mappings | Persist goals, exact source cuts, derived artifacts, retained mappings and omissions. Preserve the tape. |
| Checkpoints | Source and compression progress lack a common checkpoint | Persist a readable memory-processing and handoff package. |
| Runtime handoff | Exact resumption requires client participation | Make the package available through existing readers or manual handoff, then verify consumption. |

## Minimum record contract

- Store `source_stream_id`, raw byte offset, digest or revision, contract version and parser version.
- Identify the parent turn. Reference user input at run start and the final assistant reply at run completion. Intermediate messages require their own source evidence.
- Store an ordinal for every call and paginate responses. Use a source call ID when available. Record missing and duplicate IDs explicitly.
- Record the result position and versioned content reference. Distinguish null, missing, unsupported, truncated, redacted and unreadable values.
- Separate source creation, receipt and indexing times.
- Use `granularity=run`, `step_grouping=unknown` and `visibility=unknown` unless the source supplies finer detail.

When a source changes, retain old-version lineage or an invalidation marker. Recheck attribution, digest, version and privacy at read time. A hash identifies bytes. Truth and authorization require separate checks.

## Source reads and backfill

1. Resolve attribution and the current canonical basis for the exact principal, scope, session and stream.
2. Locate the raw row in bounded batches and verify digest, scope and identity. Resolve paths through the attributed stream.
3. Extract approved fields at verified positions. Redact content before disclosure. Preserve truncation, pagination and reference state for large outputs.
4. Count raw calls, represented calls, available result fields and readable bodies. Report a typed overbound state for units that exceed processing limits.
5. Backfill verified results through the existing `session_result` path. Use the recorded output as the source of truth.
6. Persist the new version and coverage before advancing the worker cursor. Make replay idempotent for the same input and contract. Reread rewritten sources and invalidate stale pins.

Track historical backfill independently of the search index to preserve existing sequences, references and consumer watermarks. Start with one authorized case and compare raw, extracted, captured and readable coverage.

## Graph views

**Source process view.** Show the run input, call list, results and final answer. Label `contains`, `source_order` and `call_result` edges. Display unknown model-step groupings explicitly. Dependency and sibling relationships require evidence beyond adjacent ordinals.

**Memory projection view.** Select relevant observations, conditions and conclusions for a specific goal. Link each interpretation to its sources and qualify uncertainty. Distinguish compression edges from observed execution relationships.

Keep rich-v1 readable with its granularity and coverage visible. Give the source graph a new contract and map old turn or call anchors only where identity can be verified.

## Compression records

Persist `goal`, `source_manifest`, the existing entry revision, model, prompt and renderer contracts, output content reference, original node mappings, omissions and known gaps. The manifest identifies exact records, fields and versions. A global high-water mark alone cannot identify the source basis.

Start with artifact-level or node-level source ranges. Sentence-level claims require sentence-level citations. Treat the summary as derived material. Verify source and semantic consistency before atomically replacing the projection head. On failure readers keep the previous head.

The same source can support several goal-specific projections. Diary and dictionary share existing records. Read the current entry before deciding whether to amend, merge, correct or create one.

## Checkpoints

### Server memory checkpoint

Persist the verifiable source manifest and cut, projection revision, goal, constraints, open items, gaps, sources read, generation contract and a disclosable handoff package. Track observable watermarks for receipt, normalization and memory processing. A client commit watermark requires a client receipt.

Workers can resume from the committed position. Readers can reproduce a graph, compare compression versions against pinned evidence and supply a grounded handoff to a future query. On recovery, recheck access, source versions and content availability. Report `stale`, `partial` or `unavailable` as appropriate. Protect checkpoint writes and cursor or head compare-and-swap with one transaction or a recoverable commit protocol.

### XiaoBa runtime state

An exact runtime handoff also needs live client messages, actual provider requests, in-flight calls, the writer epoch and local workspace state. Uploaded summaries alone cannot establish request completion, exclusive writer ownership or exactly-once side effects.

Use the existing recall, Branch or manual reader to disclose the memory package. Verify compatibility and observe delivery, context injection and actual use separately. Record an unknown outcome when consumption cannot be established.

## Implementation sequence

1. **P0 — Audit.** Pin turn samples, inspect field shapes and permissions, and compare coverage at each stage, including the 83/64 sample. Perform a read-only audit against the current index.
2. **P1 — Shadow normalizer.** Add a PledgeMem source-tape table or stream and a dedicated reader. Paginate long call lists. Exercise rewrites, missing fields, null results and duplicate IDs before switching readers.
3. **P2 — Targeted recovery.** Backfill verified result bodies through the source-material path. Start with a bounded batch for one principal. Compare raw, normalized, captured and readable counts.
4. **P3 — Memory projection and checkpoint.** Bind the goal, source and transformation manifests. Reuse the Author, Verifier and entry merge pipeline. Commit the projection and progress with compare-and-swap and test interrupted recovery.
5. **P4 — Display and consumption.** Compare old and new graphs, expose the handoff through existing reader contracts and verify retrieval and use in a subsequent task. Keep implementation within PledgeMem.

Give each phase a switch and a rollback path to the old reader and v1 graph. Preserve audit records, source data and derived records across rollback. Base any processing-budget increase on measured throughput, latency, cost and benefit.

## First acceptance run

- Account for all 83 source calls across pages and show the old projection count of 64.
- Show unknown groupings on historical records. Place the final reply at run completion.
- Restore an uncaptured body when the original result exists. Report missing fields and unsupported value types explicitly. Use recorded results for backfill.
- Verify replay idempotence for the same manifest. Check that source changes, revoked scope and deleted content invalidate the old pin.
- Interrupt workers before and after commit. Verify progress and deduplication. Preserve an audit state for uncertain model dispatch before retrying a paid call.
- Verify that entries preserve their sources, conditions and negations. Use existing interfaces to retrieve, reread and find corrections on a new task. Report mechanism checks and downstream task benefit separately.

## Inspection scope

The design draws on XiaoBa's TurnLogRecorder, SessionStore, ContextWindowManager, Compressor and upload scheduler, plus PledgeMem's canonical append, searchindex, analysis, rich-v1 and source readers. The 83/64 comparison comes from one read-only production record. Source fields and coverage can vary by client version and historical period.
