# `beam-catslog`: Authentic `catslog` Three-Layer Architecture on BEAM-100K

This directory implements and evaluates the complete three-layer `catslog` / SMASH architecture (`ADR 0023` + `agent-knowledge-daily-v1` + Go `core/knowledge` `memory-graph/1`) on BEAM-100K using `catsco/deepseek-flash` across all write-time and read-time stages:

1. **Layer $\mathcal{M}_0$ (`agent-knowledge-source/1`)**: Lossless session streams (`user: ...\nassistant: ...`) with byte-exact `AnchorKindSessionQuery` coordinates and SHA-256 content pins.
2. **Layer $\mathcal{D}$ (`Agent Daily Knowledge` OKF v0.2 + `memory-graph/1`)**: Per-Event-Day convergence (`Daily Knowledge Converger`) validated and finalized by the real Go domain kernel (`cmd/catslog-graph/main.go` -> `core/knowledge.FinalizeDocument`), preserving speaker attribution (`[User]` vs `[Assistant]`), standing `instruction`/`preference` conventions, and single-row directed links (`requires`, `corrects`, `supplements`, `continues`, `related`) without overwriting history.
3. **Recall Layering (`ADR 0023` §4)**:
   - **Main Agent ($\mathcal{D}$ Convergence)**: Standing Instructions/Preferences Wiki view + Chronological Diary Spine + Go `core/knowledge` fail-closed bidirectional Closure $\mathrm{Cl}_T(S)$ (`Visible_T` SHA-256 re-proved) + multi-facet Day-stratified $\mathcal{D}$ entries.
   - **Memory Branch ($\mathcal{M}_0$ Divergence, `dual_v2p`)**: Receives **only** question + facets + pinned `source_anchors` (**never** Diary prose as prior truth), gating every selected raw turn by `plain(quote) in plain(source)`.
   - **Bounded Foreground Tool Loop (up to 2 rounds)**: `read_diary`, `expand_graph`, `branch_read_m0`, `scan_m0_turns`.

## Headline Results (`DeepSeek-V4.1-Flash`, 400 probes across 20 conversations)

- **Official `BEAM` evaluator (`mohammadtavakoli78/BEAM`)**: **76.90%** overall (`dev` conv 1–10: **76.85%**, untouched `held-out` conv 11–20: **76.95%**, 9 non-`event_ordering` categories: **82.92%**, `instruction_following`: **100.0%**, `abstention`: **85.0%**), vs **$0-write $\mathcal{M}_0$-active** **72.19%** (`+4.71` pp, paired *t* = 3.20, *p* = 0.0014) and single-shot flat **47.26%**; total write cost **$1.30** across 332 Event-Day converger calls (`reports/confirm_official_400.json`, `reports/paper_beam_summary.json`).
- **Public `AMB` all-rubric evaluator (`vectorize-io/agent-memory-benchmark`)**: **80.56%** (`dev` **81.57%**, `held-out` **79.54%**; `reports/amb_leaderboard_eval_400.json`).

## Commands

```bash
# 1. Run Go core/knowledge contract tests
cd experiments/beam-catslog/cmd/catslog-graph && go test -v ./...

# 2. Run offline Python TDD unit tests (zero LLM calls)
python3 -I -m unittest discover -s experiments/beam-catslog -v

# 3. Smoke / Freeze / Dev (conv 1-10) / Locked Confirmation (conv 11-20)
python3 -I experiments/beam-catslog/beam_catslog.py smoke
python3 -I experiments/beam-catslog/beam_catslog.py freeze
python3 -I experiments/beam-catslog/beam_catslog.py dev
python3 -I experiments/beam-catslog/beam_catslog.py confirm
```
