# Pre-Registration: Authentic `catslog` Three-Layer Architecture on BEAM-100K (`experiments/beam-catslog/`)

- **Date Locked**: 2026-12-03
- **Base LLM (Write + Branch + Main Reader)**: `catsco/deepseek-flash` (`temperature=0, seed=0`)
- **Dense Embedding Model**: `openai/text-embedding-3-small`
- **Official Evaluator**: Upstream `mohammadtavakoli78/BEAM` (`unified_llm_judge_base_prompt` per rubric nugget + `kendalltau(variant="b")` `tau_norm` on `event_ordering`)
- **Split Discipline**:
  - **Dev (`conv 1–10`, 200 probes)**: Used for pipeline verification and dev gate checks.
  - **Held-out Confirmation (`conv 11–20`, 200 probes)**: Strictly untouched until `freeze.json` pins all Go + Python code and prompt SHA-256 digests and all dev gates pass; evaluated in a single locked pass.

---

## 1. Architectural Alignment (`catslog` ADR 0023 + `agent-knowledge-daily-v1` + `core/knowledge`)

Instead of ad-hoc flat fact extraction or `$0`-write $\mathcal{M}_0$-only `grep`, this experiment instantiates the complete three-layer `catslog` / SMASH closed loop:

1. **Layer $\mathcal{M}_0$ (Lossless Session Stream & `agent-knowledge-source/1`)**:
   - Deterministic turn stream rendered via `RenderAgentKnowledgeSourceText(userText, assistantText)` with exact byte coordinates (`AnchorKindSessionQuery`: `SessionID`, `SessionType="direct"`, `StreamID`, `ByteOffset`, `ByteLength`) and `sha256:<64hex>` content digests.
2. **Layer $\mathcal{D}$ (`Agent Daily Knowledge` OKF v0.2 + `memory-graph/1` via Go `core/knowledge`)**:
   - Each BEAM session batch corresponds to its civil **Event Day** (`DayKey{Date: YYYY-MM-DD, Timezone: "UTC"}`).
   - **Write-time (`Daily Knowledge Converger`)**: Follows `catslog` `agent-knowledge-daily-v1` (`AgentKnowledgeConvergeRequest` / `AgentKnowledgeConvergeResponse`):
     - Discloses chronological same-day windows under call-local `E1..En` aliases (`SourceRoleOrganic`) plus prior-day `History` entries (`SourceRoleKnowledge`) and same-day `Existing` entries, with bounded 1-round `read_back` for abridged turns.
     - Emits immutable `Document` revisions (`DeriveDocumentID`, `DeriveEntryID`, `DeriveLinkID`, `DeriveRevision`, `ValidateDocument`) containing `Entry` nodes (preserving speaker attribution `[User]` vs `[Assistant]`, concrete values, schedules, standing `instruction`/`preference` conventions, and explicit negations) and single-row directed `Link` edges (`requires`, `corrects`, `supplements`, `continues`, `related`) without overwriting prior entries.
3. **Recall Layering (`ADR 0023` §4: Main Agent Converges on $\mathcal{D}$, Memory Branch Diverges on $\mathcal{M}_0$)**:
   - **Main Agent ($\mathcal{D}$ Convergence)**:
     - Searches $\mathcal{D}$ entries (BM25 + dense RRF) and invokes the real Go `core/knowledge` bridge (`cmd/catslog-graph`) to compute the fail-closed **Closure $\mathrm{Cl}_T(S)$** (`requires` out + `corrects`/`supplements` **both directions** + `Visible_T` SHA-256 re-proof + `WitnessLineage`) plus `continues` timeline expansion, active conditional `instruction`/`preference` entries, and the compact chronological Day/Wiki spine.
   - **Memory Branch ($\mathcal{M}_0$ Divergence)**:
     - Receives **only** the question (+ `dual_v2` multi-facet plan / temporal hop) and the **pinned `source_anchors`** from $\mathrm{Cl}_T(S)$ (**never** Diary prose as prior truth, per ADR 0023 §4).
     - Retrieves lossless $\mathcal{M}_0$ candidate turns and enforces the deterministic `dual_v2p` verbatim-quote & SHA-256 verification gate (`plain(quote) in plain(source)` + `support` vs `premise_mismatch`).
   - **Bounded Foreground Tool Loop (up to 2 rounds)**:
     - Main Agent may call `read_diary_day` (inspect full OKF v0.2 Day/Topic entries), `expand_closure` (run Go `core/knowledge` $\mathrm{Cl}_T(S)$ + `continues` expansion on additional $\mathcal{D}$ entries), or `branch_read_m0` (verify exact raw $\mathcal{M}_0$ turns by `source_anchors` or query cue) before emitting the final response.

---

## 2. Pre-Registered Dev Gates (`conv 1–10`, 200 probes)

Before unlocking held-out `conv 11–20`:
1. **Go `core/knowledge` Contract Parity**: `go test ./...` passes on `cmd/catslog-graph`, verifying `ValidateDocument`, `RenderOKFWithLinks`, `Visible_T` SHA-256 drift rejection (`WithheldError`), and bidirectional `corrects`/`supplements` + outgoing `requires` closure $\mathrm{Cl}_T(S)$.
2. **Official Upstream BEAM Dev Gate**: Under the identical `catsco/deepseek-flash` official `mohammadtavakoli78/BEAM` evaluator, `dev` (`conv 1–10`) must beat both `A0` (`47.45%`) and `$0`-write $\mathcal{M}_0$ (`72.79%`) by achieving **`>= 75.5%`** overall with `abstention >= 85.0%` and double-digit gains on `multi_session_reasoning` and `temporal_reasoning`.
3. **Spend Guard**: Single-pass `dev` + `confirm` spend $\le \$4.00$; cumulative workspace ledger (including dev ablations + official evaluation across all 400 probes) $\le \$10.00$.
