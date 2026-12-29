# `core/tracelift` — Deterministic $(\mathcal{M}_0, \mathcal{E})$ Organic Trace & Harbor `ATIF-v1.8` Lifter

`tracelift` is a zero-dependency Go standard-library package (importing only `github.com/buildsense-ai/pledge-mem/core/knowledge`) that deterministically lifts raw coding-agent execution logs into SMASH's two-layer provenance substrate $(\mathcal{M}_0, \mathcal{E})$.

## Closing SMASH §6's Ingestion & Organic Compaction Gap

Prior evaluations constructed $(\mathcal{M}_0, \mathcal{E})$ either from linear synthetic benchmark transcripts or without native ingestion of public agent-harness trajectories and append-only tree-rewound coding sessions. `core/tracelift` closes both gaps cleanly under Apache-2.0:

1. **Exact Raw Byte-Span Provenance ($\mathcal{M}_0$) & Fail-Closed `Visible_T` Reproof**:
   - Every `LiftedProjection` records exact `[ByteStart, ByteEnd)` offsets and `SHA256` over the **unmodified `raw []byte` input** (`sha256.Sum256(raw[ByteStart:ByteEnd]) == SHA256`).
   - `VerifyProjections(raw, projs)` re-verifies every span and fails closed on 1-byte mutations, out-of-bounds spans, or truncated raw files.
   - `ToReadTurns(raw, projs, opts)` converts active non-meta projections into `knowledge.ReadTurn` items, marking any drifted projection `Withheld: true` (with nil `Body`) so `knowledge.PageTurns` emits `ReadWithheldPolicy` with zero leaked bytes.

2. **Standard Harbor `ATIF-v1.8` Trajectory Ingestion (`LiftATIF`)**:
   - Parses raw `ATIF-v1.x` (`"ATIF-v1."` schema prefix) JSON using `encoding/json.Decoder.InputOffset()` to anchor exact `[ByteStart, ByteEnd)` byte spans for every `steps[i]` JSON object.
   - Separates `system` / `extra.is_meta` artifacts from organic user/agent window turns.
   - Builds sibling-isolated multi-way hyperedges $h_m = (\mathrm{Vis}(m) \to \mathrm{Out}(m))$ where $\mathrm{Out}(m)$ holds the agent message and all parallel `tool_calls[]`, `FnEdges` pairs each `tool_call_id` with its matching `observation.results[].source_call_id`, and `tool_return` artifacts enter the active window strictly after $\mathrm{Out}(m)$.
   - Extracts subagent `Delegations` from `observation.results[].subagent_trajectory_ref[]` and models organic compaction steps (`extra.compaction_summary`, `extra.frontier_step_ids`, `extra.last_step_id`) as `LiftedCheckpoint` boundaries.

3. **Organically Compacted & Rewound Tree-JSONL Coding Logs (`LiftOrganicTreeJSONL`)**:
   - Scans append-only coding-agent JSONL line-by-line with exact `[lineStart, lineEnd)` byte spans and SHA-256 digests.
   - Resolves the active head leaf (`leaf_id` header/footer or last non-meta leaf) and computes ancestor closure along `parent_id` plus compaction `first_kept_id` / `frontier_ids` linkage, partitioning events into `BranchState: "active"` vs. abandoned/rewound `BranchState: "inactive"`.
   - Constructs post-compaction active hyperedges whose $\mathrm{Vis}(m')$ starts from `[compaction_summary, first_kept_id..]` while preserving pre-compaction lineage via `LiftedCheckpoint.FrontierRefs`, alongside `inactive` hyperedges on rewound forks inheriting the exact pre-fork visible prefix.

4. **Active-Only Cross-Compaction `Backtrace` & `$0` Rewound Contrast Extraction**:
   - `(*LiftedTrajectory).Backtrace(raw, outputID, queryEntities)` verifies `VerifyProjections` first, then traverses `Vis(m)`, `FnEdges`, and `Checkpoint.FrontierRefs` to recover Wave-1 pre-compaction `tool_return` prerequisites while excluding co-emitted parallel siblings and `inactive` rewound branches.
   - `(*LiftedTrajectory).ExtractRewoundContrasts()` locates fork points (`parent_id`) where an `inactive` branch and the `active` branch diverged, emits validated `knowledge.Anchor` slices, and invokes `knowledge.DiffCallVisibility` to produce `$0` deterministic contrastive pairs ready for `knowledge.BuildContrastiveLearningDraft`.

## Public API Summary

```go
// Provenance verification & ReadReceipt integration
func VerifyProjections(raw []byte, projs []LiftedProjection) error
func ToReadTurns(raw []byte, projs []LiftedProjection, opts ReadTurnOpts) []knowledge.ReadTurn

// Deterministic lifters
func LiftATIF(sourceID string, raw []byte) (*LiftedTrajectory, error)
func LiftOrganicTreeJSONL(sourceID string, raw []byte) (*LiftedTrajectory, error)

// Cross-compaction active causal recovery & $0 fork contrasts
func (t *LiftedTrajectory) Backtrace(raw []byte, outputID string, queryEntities []string) ([]LiftedArtifact, error)
func (t *LiftedTrajectory) ExtractRewoundContrasts() ([]RewoundContrast, error)
```
