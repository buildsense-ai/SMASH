# Pre-Registration: Long-Horizon Scaling on `BEAM-500K` & `BEAM-1M` (`100K → 500K → 1M`)

## 1. Objective & Strict Model Constraint
Evaluate how SMASH's non-substitutive three-layer architecture ($\mathcal{M}_0 \to \mathcal{D}$ `OKF v0.2` Diary/Wiki + Go `core/knowledge` fail-closed closure $\mathrm{Cl}_T(S)$ + pinned-anchor $\mathcal{M}_0$ Branch) scales from `100K` (~150K tokens) to **`500K`** (~540K tokens/conv, 35 conversations, 700 probes) and **`1M`** (~1.09M median tokens/conv, up to ~1.84M tokens, 35 conversations, 700 probes) against `$0`-write lossless $\mathcal{M}_0$ baselines under an identical backbone.

- **Strict Model Allowlist (`ALLOWED_MODELS`)**: **`{"catsco/deepseek-flash", "zai/glm-5.4"}` ONLY**.
  - Zero OpenAI models and **zero external embedding API calls** (`text-embedding-3-small` is completely removed; candidate indexing uses deterministic pure-stdlib word BM25 + user-only BM25 + morphological stem/prefix BM25 RRF alongside $\mathcal{D}$ structure).
  - Primary write, branch, synthesis, and official rubric judge model: `catsco/deepseek-flash` (`T=0, seed=0`).
  - Independent cross-judge audit (20% stratified random sample = 140 probes on `500K` and 140 probes on `1M`, seeded deterministically before scoring): `zai/glm-5.4` (`T=0, seed=0`).

## 2. Splits & Locked One-Pass Protocol
For both `Mohammadta/BEAM` `500K` (`35` conversations × `20` probes = `700` probes) and `1M` (`35` conversations × `20` probes = `700` probes):
- **Development split (`dev`)**: `conversation_id` `1..10` (`200` probes per scale). Used to verify bounded latency, prompt/tool byte budgets, and `Cl_T(S)` closure telemetry.
- **Code & Prompt Freeze (`freeze.json`)**: Records SHA-256 digests of `beam_scale.py`, Go `cmd/catslog-graph/main.go`, and all system prompts before touching `11..35`.
- **Untouched Held-Out Confirmation (`confirm`)**: `conversation_id` `11..35` (`500` probes per scale, one-pass locked execution; refuses to run if any SHA-256 in `freeze.json` diverges).
- **Zero-Embedding `100K` Bridge**: Also evaluates the identical zero-embedding code path on `BEAM-100K` (`400` probes) so the `100K → 500K → 1M` curve (`1,800` probes total) has an exact single-protocol trajectory in addition to the hybrid-indexed `100K` benchmark point.

## 3. Paired Experimental Arms (Matched `catsco/deepseek-flash` Backbone)
1. **`A0` (`M0-flat`, `$0` write)**: Single-shot 16 KB `rdpack` (`K=2` full turns + `600B/350B` query-matched windows) over lossless $\mathcal{M}_0$ turns ranked by word + user + stem/prefix BM25 RRF.
2. **`A1` (`M0-active`, `$0` write)**: Bounded 3-round single-agent active recall (`search_memory`, `scan_timeline`, `read_turns` with `<= 44 KB` per-observation cap) over lossless $\mathcal{M}_0$.
3. **`A2` (`catslog` $\mathcal{D}+\mathcal{M}_0$, non-substitutive)**:
   - **Write-time (`agent-knowledge-daily-v1`)**: 20-turn Event-Day convergence windows validated by Go `core/knowledge.FinalizeDocument` (`cmd/catslog-graph`), with BM25+stem scoped `existing` (`X1..X10`) and `history` (`H1..H16`) linking (`requires`, `corrects`, `supplements`, `continues`, `related`).
   - **Bounded Two-Level `Memory Index -> Spine` (`<= 14 KB`)**: Full standing `[User]` `instruction`/`preference` Wiki block + 10-Day Event Directory + up to 75 query/facet-ranked chronological Spine entries with `corrects`/`supplements`/`requires` link badges.
   - **Go `core/knowledge` Fail-Closed Closure $\mathrm{Cl}_T(S)$ (`Visible_T` SHA-256 re-proved)** + **Pinned-Anchor $\mathcal{M}_0$ Branch (`dual_v2p`, verbatim-quote gated, never sees Diary prose)** + 2-round foreground tool loop (`read_diary`, `expand_graph`, `branch_read_m0`, `scan_m0_turns`).

## 4. Primary Endpoints & Hypotheses
- **H1 (Non-Substitutive Gain at Scale)**: On untouched held-out conversations (`11..35`, $n=500$ probes per scale) at both `500K` and `1M`, `A2` (`catslog` $\mathcal{D}+\mathcal{M}_0$) outperforms `$0`-write `A1` (`M0-active`) and `A0` (`M0-flat`) on official `mohammadtavakoli78/BEAM` score ($p < 0.01$, paired two-sided $t$-test across probes, Holm-Bonferroni corrected across `500K` and `1M`).
- **H2 (Graceful Scaling & Abstention Preservation)**: Moving from `100K` to `500K` and `1M` (`~7×`–`12×` raw conversation bytes), `A2` retains $\ge 80\%$ abstention accuracy and records `< 5%` `budget_exceeded` closure refusals under fixed `CLOSURE_BUDGET_BYTES = 6656`.
- **H3 (Cross-Judge Robustness)**: On the pre-seeded 20% `zai/glm-5.4` re-judge audit (`140` probes per scale), the directional gain `A2 > A1 > A0` holds with $\ge 85\%$ score agreement.
