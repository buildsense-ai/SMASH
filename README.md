# SMASH

[中文](README.zh-CN.md) · [Paper (EN PDF)](paper/smash.pdf) ([Review 1-col](paper/smash_review.pdf)) · [论文 (中文 PDF)](paper/smash_zh.pdf) ([单栏带行号](paper/smash_zh_review.pdf)) · [Theorem-to-Code Audit](paper/reproducibility/THEOREM_CODE_AUDIT.md) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs**.

SMASH is a zero-embedding, provenance-anchored memory architecture for long-horizon LLM agents. Flat chunk search misses preconditions hidden in surface-dissimilar tool returns or behind context-compaction summaries; lossy write-time LLM summarization discards verbatim details before future queries exist; and row-by-row filtering still delivers downstream conclusions or allows side-effecting tool writes after an underlying prerequisite fails.

SMASH organizes agent work history as a **raw-log-anchored session hypergraph** $\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})$:

- $\mathcal{M}_0$ — **Append-only raw session log** (`$0` write LLM, `0` embeddings): Keeps every message and tool record intact; every derived node or edge carries an immutable `(doc_id, [b_start, b_end), sha256)` byte anchor into $\mathcal{M}_0$.
- $\mathcal{E}$ — **Intra-session execution hypergraph** (`$0` write LLM): Mechanically indexes multi-way model-call hyperedges $h_m = (\mathrm{Vis}(m) \to \mathrm{Out}(m))$, tool call-to-return pairs $F_{\mathcal{E}}$, and context-compaction checkpoints (`last_message_ref` / `frontier_refs`), isolating parallel sibling calls while preserving pre-compaction ancestry.
- $\mathcal{D}$ — **Cross-session hierarchical index & dependency graph**: Organizes sessions into an `L2`/`L1` directory (built either at `$0` from deterministic turn headers $\mathcal{D}_{\text{det}}$ or via optional bounded drafts $\mathcal{D}_{\text{llm}}$) connected by closed-schema `slot-edges` (`requires`, `corrects`, `supplements`).

## Reproduce

Toolchains (**Go**, **Python**, **Lean 4.36.0**) and all offline verification tasks are pinned in [`mise.toml`](mise.toml) (optional **PostgreSQL ≥ 14** for live `pgstore` integration tests, and TeX Live for `mise run pdf`). Every command below runs offline with **zero LLM or embedding API calls**:

```bash
# With mise (one-command toolchain & offline suite runner; `mise tasks` lists all targets)
mise install
mise run check    # runs `go` + `verify` + `test` + `docs` (all Go modules, manuscript/provenance checks, & 22 Python unit suites)
mise run formal   # builds 38 zero-sorry Lean 4 theorems + 3,240/3,240 guard & 520/520 3-way closure parity

# Or run the underlying commands directly (Go ≥ 1.25, Python ≥ 3.10 stdlib):
# 1. Go core kernel (closures, ReadReceipt, tool-boundary guards) & PostgreSQL reference store
(cd core && go vet ./... && go test ./...)
(cd pgstore && go vet ./... && go test ./...)   # set PGSTORE_REQUIRE_PG=1 when PostgreSQL is installed

# 2. Verify all 75/75 manuscript checks, 20/20 per-item recomputations (99/99), lifecycle invariants (124/124), & archived conformance numbers (60/60)
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. Verify archived provenance (468 SHA-256 pins + byte-identical closure contexts) & guard replay parity
python3 -I reproduce/selfcheck.py
python3 -I reproduce/guard_parity.py

# 4. Verify Go-to-Lean guard parity (3,240/3,240) & 3-way Lean/Python/Go closure parity (520/520)
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

For full live benchmark re-runs with your own model keys, see [`experiments/README.md`](experiments/README.md) and [`reproduce/README.md`](reproduce/README.md#live-re-runs).

## Where to Start

| Goal | Entry Point |
|---|---|
| Read the full manuscript and formal audit | [`paper/smash.pdf`](paper/smash.pdf) ([1-col review](paper/smash_review.pdf), EN) · [`paper/smash_zh.pdf`](paper/smash_zh.pdf) ([1-col review](paper/smash_zh_review.pdf), ZH) · [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](paper/reproducibility/THEOREM_CODE_AUDIT.md) |
| Embed or inspect the Go closure & guard kernel | [`core/`](core/README.md) (`applicability/2`, `ReadReceipt`, task-scoped `pledge-guard` & entity-scoped notice fence; `0` third-party deps) |
| Run the PostgreSQL session-hypergraph store | [`pgstore/`](pgstore/README.md) (`Backtrace`, `BacktraceFromEntry`, `ReadClosure`, `ReadClosureFrontier`, `CountClosureAware`, `SearchFTS`, `SearchProjectionsFTS`) |
| Check the 38 zero-`sorry` Lean 4 proofs | [`formal/`](formal/README.md) (`SmashFormal/*.lean` + `3,240/3,240` guard & `520/520` 3-way Lean/Python/Go parity) |
| Explore all 20 experiment suites & archives | [`experiments/`](experiments/README.md) (`20/20` per-item offline recompute) · [`reproduce/`](reproduce/README.md) · [`artifacts/`](artifacts/README.md) |

## How SMASH Operates

<p align="center">
  <img src="paper/figures/fig2_architecture.png" width="100%" alt="SMASH Operations Over Session Hypergraph H = (M0, E, D)">
</p>

| Stage | Paper | Runtime Contract |
|---|---|---|
| **1. Construct** | §3.1 | Mechanically derive $\mathcal{M}_0$ and $\mathcal{E}$ from raw logs (`$0` LLM, `0` embeddings); build cross-session `L2`/`L1` indices ($\mathcal{D}_{\text{det}}$ at `$0` or $\mathcal{D}_{\text{llm}}$ drafts) and closed-schema `slot-edges` byte-anchored to $\mathcal{M}_0$. |
| **2. Traverse** | §3.2 | Main loop browses `<= 16 kB` latest-state entries + `96 kB`-folded `L2`/`L1` views and pages turn-atomic $\mathcal{M}_0$ spans via SQLite FTS5 (`< 3 ms`); an asynchronous recall branch (`67.5%–99.1%` silent) checks unverified premises or emits `< 400 B` contrastive notes (`INVARIANT` / `DO_NOT_COPY` / `POINTER`) across $\mathcal{E}$ checkpoints. |
| **3. Enforce** | §3.3 | Re-verify $\mathcal{M}_0$ SHA-256 byte spans ($\mathrm{Visible}_T$), enforce all-or-nothing closures $\mathrm{Cl}_T(S)$ across cross-track and SQL count gates ($W^{\uparrow}_T$), and block dependent write calls via the order-independent task guard ($W^*_T \supseteq W^{\uparrow}_T$) and entity-scoped notice fence. |

## Headline Results

Every figure below is checked automatically against committed per-item JSON artifacts by [`paper/reproducibility/verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py) (`75/75`) and [`paper/reproducibility/verify_per_item_recompute.py`](paper/reproducibility/verify_per_item_recompute.py) (`99/99` across `20/20` suites). Full protocols and cost ledgers appear in [`paper/smash.pdf`](paper/smash.pdf) (§§4–6) and [`experiments/README.md`](experiments/README.md).

| Operation & Layer | Benchmarks & Splits | Key Empirical Findings | Verification |
|---|---|---|---|
| **1. Construct** ($\mathcal{M}_0, \mathcal{E}, \mathcal{D}$; §4.1) | 514 + 1,469 non-public internal-workflow logs (aggregate-only); `LoCoMo` (297); `BEAM-100K`; `slot-edges` (72 dev + 24 unseen) | Non-public logs collected from the authors' internal software-engineering workflows exhibit **11.5–15.9%** parallel hyperedges and **21.0%** compacted sessions (zero raw content released). Lossy write-time chat filtering drops `LoCoMo` **81.5% → 59.9%** (*p* < $10^{-4}$) and pairwise LLM linking fails (*p* = 0.26), whereas closed-schema **`slot-edges`** recover **36/36** `corrects` and **24/24** `requires` with **0/48** unsafe writes on unseen domains | Negative results under specified criteria + held-out confirmation |
| **2. Traverse** ($\mathcal{E}$ + contrastive branch; §4.2) | 130 wild SWE + 1,469 non-public logs; `Compacted-SWE` (60 PR pairs × 2); `Repo-Compacted-SWE` (300 PR bank → 50 held-out × 2 = 100 official GT); `AppWorld` (585 + 139 `GLM` + `AppWorld-24`) | Wild audit: **90.9%** cross-file pre-edit reads (**0.0%** arg links, **6.37×** fan-out), **3.43** calls/parallel hyperedge. `Compacted-SWE`: **60/60** checkpoint recall (`0/60` window, `0/60` sibling leaks), File F1 **63.59%**, Loc F1 **49.28%** (`+9.32 pp`, Clean Pass *p* = 0.0347). `Repo-Compacted-SWE` (human `git diff` GT, 0 search turns): Loc F1 **47.39%** (**55.0%** Clean Pass, **300/300** Wave-1, **70.0%** `r1_view` in ctx) vs **34.83% / 39.0%** `Dataflow+CP` (Clean *p* = 0.0025), **41.68% / 45.0%** `Sequential+CP` (Clean *p* = 0.0525), **37.54% / 43.0%** `arm0` (Clean *p* = 0.0357), within 0.16 pp Loc F1 of 2-round FTS5 **47.55% / 53.0%** (Clean *p* = 0.84). `AppWorld`: `$0`-write **SMASH-Exec** lifts `Test-Challenge` (417) from 83.7/69.1 to **89.5/80.6** (*p* = 0.00094; `rep2` drift `0.48 pp`; all 585 **90.3%**) and `GLM-5.3-Flash` `TC-139` from 82.01/60.87 to **92.81/82.61** (`+10.80/+21.74 pp`, *p* = 0.0026, `answer-mismatch` `14 → 0`); `< 400 B` contrastive notes lift `AppWorld-24` from **14/24 → 20/24** (pitfalls **2/12 → 10/12**, *p* = 0.0215, **0/24** over-imitations) | Wild trace audit + official GT + dual-family & paired ablation |
| **3. Cross-session search, state updates & CL** ($\mathcal{D} + \mathcal{M}_0$, `0` embeddings; §4.3, App. A) | Held-out `BEAM 100K–1M` (480p + unseen-conv 60p $2\times2$) & `10M` (200p); `LongMemEval-S` (500) & `-M` (120, 1.21M tok); `LoCoMo-Plus` (401); `LoCoMo` (1,986); `STALE` (300p); `CL-Bench` (6 envs, 301i) | `BEAM 100K–1M` (`$0` $\mathcal{D}_{\text{det}}$): **80.53/76.58** (`1M` **81.66/76.97**, `+3.81/+3.71 pp` vs FTS5, `81.6%` KV cache, `98.75%` silent; unseen-conv 60p $2\times2$: **75.56/73.70** vs 68.54/66.68 No-$\mathcal{D}$, `+7.01* pp`); `BEAM-10M` (`$0` $\mathcal{D}_{\text{det}}$): **69.11/65.65** (`ho-160` 67.98 vs 67.79 FTS5, CI `[-4.28, +4.24] pp`, `+24.7 pp` KV cache). `$0`-write QA: `LongMemEval-S` **93.20%** (Abs **29/30**); `LongMemEval-M` **84.17%** vs **80.00%** same-backbone 4-round Iter. Dense (`+4.17 [-3.33, +11.67] pp`, *p* = 0.38, `30.7%` fewer prompt tokens, `5.7×` cheaper @ *K* = 1 / `1.49×` query-only as *K* → ∞, `263×` faster index) & **69.17%** 1-shot Dense (`+15.00 pp`, *p* = $4.0 \times 10^{-5}$); `LoCoMo-Plus` **78.55%** vs **73.07%** 4-round Iter. Dense (full-401 `+5.49 [+1.25, +9.73] pp`, *p* = 0.0169; non-dev 361q **78.12%** vs **73.68%**, `+4.43 [0.00, +8.86] pp`, *p* = 0.0722) & 53.87% HyDE; `LoCoMo` Cat 1–4 **87.92%** vs 88.25% paid Dense (`-0.32 [-2.04, +2.07] pp` 10-conv cluster CI), Cat 5 **90.58%**; `STALE` **75.67/78.00%**. `CL-Bench` (App. Table 10): **0.3593** NormR vs 0.3355 ICL (`sales` **0.827 vs 0.409**) | Frozen dev → locked unseen + dual-family |
| **4. Enforce closures, guards & 4-stage E2E** ($\mathrm{Cl}_T(S), W^{\uparrow}_T, W^*_T$; §4.4–4.5) | NeurIPS'26 `MEME v1.1` (684q, canonical, generic & $2{\times}2$ ctrl); **Controlled fault-injection litmus suites**: `SMASH-Conformance` (120c + 48c OOD + `P0–P5`), `Diary-Compacted-Guard` (48 sc./96u, 4-class, 0 gold); PostgreSQL (`pgstore/` 16.15 & PG17) | `MEME v1.1`: **89.62% / 89.91%** generic (**88.45%** canonical; **90.94% / 90.20%** `KV-only`) vs 51.02% Row-Level (*p* < $10^{-66}$; Cascade **95.73% / 92.07%** vs `Row+M0` **4.27% / 2.44%**). `SMASH-Conformance`: unsafe writes **43/48 → 9/48 → 0/48** on gold edges (**11/48–14/48** frozen `slot-edges`; **2/48** post-hoc `+qualifier` with **63–68/72** readable and **0/24** OOD across 4 unseen domains vs **14/24** without qualifiers & **22/24** unguarded; 18/48–30/48 LLM edges). `Diary-Compacted-Guard` (0 gold edges, **804/804** Go parity): **88/96 (91.67%**, **0/24** unsafe, **64/72** intact) vs **1/96** active FTS5 (`23/24` Class-1 unsafe), **8/96** `Dataflow+CP`, **27/96** `Sequential+CP`, **8/96** `Entity+CP`, **24/96** Window & **48/96** Entity guards (**95/96** gold). Cross-track leaks **64/90 → 0/90** PG17 (**14/34 → 0/34** `pgstore/`, `ReadClosure` **4.87 ms** P50) | Official GT (`MEME`), OOD, $2{\times}2$ ctrl, controlled fault-inj.\ + **38** Lean 4 theorems (**520/520** parity) |

## Scope Boundaries & Architectural Remedies

SMASH's guarantees are subject to four explicit scope boundaries, each paired with its verified architectural remedy (§6 of [`paper/smash.pdf`](paper/smash.pdf)):

1. **Intra-session $\mathcal{E}$ scope & single-window histories:** $\mathcal{E}$ connects execution records within a session (including across compactions); active $\mathcal{E}$ backtracking + `< 400 B` contrastive notes lift `AppWorld-24` multi-API pitfalls from `2/12` to **10/12** (*p* = 0.0215), and when an entire multi-episode trajectory fits un-truncated inside one context window (`<= 75K–125K` tokens), overflow-triggered $\mathcal{M}_0$ passthrough raises `CL-Bench` 6-task macro normalized reward from `0.3593` (`ICL` `0.3355`) to **0.3775** ([`cl_bench_remedy_summary.json`](experiments/cl-bench/reports/cl_bench_remedy_summary.json)).
2. **Cluster power, 10M-token arithmetic aggregation & non-stationary regimes:** On `BEAM 100K–1M`, pooled cluster variance stems from `500K`'s small cluster count (*K* = 4; `16/24` clusters positive overall, `1M` cluster 95% CI `[+1.05, +7.22] pp`). On `BEAM-10M`, `$0` $\mathcal{D}_{\text{det}}$ reaches similar held-out point estimates to multi-step FTS5 (`67.98 vs 67.79` on `heldout-160`, cluster 95% CI `[-4.28, +4.24] pp`, `+24.7 pp` KV cache); adding a `$0` exhaustive SQLite scan (`latest_first` + `AggregateReceipt`) lifts `KU` from `82.50%` to **88.75%** on `full-200`, whereas flat lexical scanning without $\mathcal{D}$ sub-plan/`corrects` filtering over-sums homonymous drafts on `MSR` (`28.12% → 24.17%`), showing that homonymous drafts must be grouped by typed sub-plan/slot before closure-aware counting (`CountClosureAware` over $\mathcal{H} \setminus W^{\uparrow}_T$, keeping intact shared prerequisites countable; [`beam_10m_sql_remedy_summary.json`](experiments/beam-10m/reports/beam_10m_sql_remedy_summary.json)). On 120-hand `exploitable_poker`, an 8-episode sliding recency-decay window cuts post-warmup cross-opponent rule contamination from `33.54%` to **0.73%**.
3. **Given-encoded-edges & canonical-identifier bounds:** Deterministic closure ($\mathrm{Cl}_T(S)$) and write-guard ($W^*_T$) guarantees hold *given encoded dependency edges* and verify log provenance ($\mathrm{Visible}_T$) rather than external world truth. Pairing a domain-agnostic LLM candidate proposer over the closed entity registry with a deterministic Stage-2 verifier and Go `core/guard`'s `P3` fail-closed fence lifts unregistered-nickname `corrects` recall from `0/48` to **44/48 (91.7%)** with **0** forged-alias hijacks and blocks **48/48** destructive writes across 24 ambiguous-nickname controls ([`alias_remedy_summary.json`](experiments/slot-edges/reports/alias_remedy_summary.json)).
4. **Online pruning & $T > 0$ sampling:** Long-horizon hypergraph pruning that preserves $\mathrm{Cl}_T(S)$ frontier completeness (via `ReadClosureFrontier`) and multi-seed $T > 0$ variance remain open future work.

## Repository Map

| Directory | Role | Documentation |
|---|---|---|
| [`paper/`](paper/README.md) | English ([`smash.pdf`](paper/smash.pdf)) & Chinese ([`smash_zh.pdf`](paper/smash_zh.pdf)) manuscripts, vector figures, and `$0` reproducibility verifiers | [`paper/README.md`](paper/README.md) · [`THEOREM_CODE_AUDIT.md`](paper/reproducibility/THEOREM_CODE_AUDIT.md) |
| [`core/`](core/README.md) | Zero-dependency Go library: `applicability/2` closure encoder, turn-atomic `ReadReceipt`, `ClosureReceipt`, and `pledge-guard` ($W^*_T$ + entity-scoped notice fence) | [`core/README.md`](core/README.md) |
| [`pgstore/`](pgstore/README.md) | Standalone PostgreSQL reference store (PG ≥ 14; benchmarked on 16.15) implementing $\mathcal{D} \to \mathcal{E} \to \mathcal{M}_0$ `Backtrace` / `BacktraceFromEntry`, `ReadClosure`, `ReadClosureFrontier`, `CountClosureAware`, `SearchFTS`, and `SearchProjectionsFTS` | [`pgstore/README.md`](pgstore/README.md) |
| [`formal/`](formal/README.md) | 38 zero-`sorry` Lean 4 (`v4.36.0`) theorems across 6 modules + `3,240/3,240` guard and `520/520` three-way Lean/Python/Go parity harnesses | [`formal/README.md`](formal/README.md) |
| [`experiments/`](experiments/README.md) | All **20** self-contained experiment suites with committed JSON reports, frozen split manifests, and `$0` per-item grade tables | [`experiments/README.md`](experiments/README.md) |
| [`reproduce/`](reproduce/README.md) & [`artifacts/`](artifacts/README.md) | Deterministic replay router, SHA-256 provenance verifier ([`PROVENANCE.json`](PROVENANCE.json)), and immutable archived conformance harnesses | [`reproduce/README.md`](reproduce/README.md) · [`artifacts/README.md`](artifacts/README.md) |

> [!NOTE]
> **Archived identifiers:** To preserve SHA-256 provenance pins in [`PROVENANCE.json`](PROVENANCE.json) and byte-identical replay in [`reproduce/selfcheck.py`](reproduce/selfcheck.py), Go module paths (`github.com/buildsense-ai/pledge-mem/...`), CLI binary names (`pledge-guard`, `catslog-graph`), and immutable archived suites under [`artifacts/`](artifacts/README.md) (`AgentAction-Bench v8–v13`, referred to as `SMASH-Conformance` in the paper) retain their original pre-publication identifiers.

## License

[Apache License 2.0](LICENSE).
