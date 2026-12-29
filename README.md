<h1 align="center">SMASH</h1>

<p align="center">
  <strong>Structured Memory from Agent Session Hypergraphs</strong><br>
  Zero-embedding, provenance-anchored memory architecture and Go / PostgreSQL / Lean 4 reference implementation for long-horizon LLM agents.
</p>

<p align="center">
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/Docs-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-475569" alt="简体中文"></a>
  <a href="https://arxiv.org/abs/2612.38062"><img src="https://img.shields.io/badge/arXiv-2612.38062-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2612.38062"></a>
  <a href="paper/smash.pdf"><img src="https://img.shields.io/badge/Paper-PDF-2c4f82" alt="Paper (PDF)"></a>
  <a href="paper/smash_review.pdf"><img src="https://img.shields.io/badge/Review-1--col_PDF-64748b" alt="1-col Review"></a>
  <a href="formal/README.md"><img src="https://img.shields.io/badge/Lean_4-39_Theorems-0f5449" alt="Lean 4: 39 Theorems"></a>
  <a href="paper/reproducibility/THEOREM_CODE_AUDIT.md"><img src="https://img.shields.io/badge/Audit-Theorem--Code-8a4b15" alt="Theorem-Code Audit"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-334155" alt="Apache-2.0"></a>
</p>

Long-horizon agents fail along two memory lanes when reusing past work: flat chunk search and write-time summarization drop preconditions hidden in surface-dissimilar tool outputs or behind context-compaction checkpoints (while nearby-turn windows pull in concurrent sibling calls), and row-by-row filtering leaves downstream conclusions readable or lets individually valid write calls execute inside an invalidated multi-step procedure.

SMASH layers intra-session execution hyperedges and cross-session dependency links directly above unmodified logs as a **raw-log-anchored session hypergraph** $`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})`$:

- $`\mathcal{M}_0`$ — **Append-only raw session log** (`$0` write LLM, `0` embeddings): Preserves every message and tool record intact; every derived node or edge carries an immutable `(doc_id, [b_start, b_end), sha256)` byte anchor into $`\mathcal{M}_0`$.
- $`\mathcal{E}`$ — **Intra-session execution hypergraph** (`$0` write LLM): Mechanically indexes multi-way model-call hyperedges $`h_m = (\mathrm{Vis}(m) \to \mathrm{Out}(m))`$, tool call-to-return pairs $`F_{\mathcal{E}}`$, and context-compaction checkpoints (`last_message_ref` / `frontier_refs`), recovering pre-compaction context while isolating parallel sibling calls.
- $`\mathcal{D}`$ — **Cross-session directory & dependency graph**: Organizes sessions into an `L2`/`L1` directory—built either at `$0` from deterministic turn headers ($`\mathcal{D}_{\text{det}}`$) or via optional bounded drafts ($`\mathcal{D}_{\text{llm}}`$)—connected by closed-schema `slot-edges` (`requires`, `corrects`, `supplements`).

## Quick Usage

Run the standalone zero-dependency Go write guard ([`core/cmd/pledge-guard`](core/README.md)) on the paper's §2.1 database-recovery scenario (`Go ≥ 1.25`, `0` API keys): runbook `e1` requires snapshot `e2` (superseded by `e3`) and replication-lag check `e4` (`valid: false`). Call-scoped `"dependency"` guarding lets `restore_snapshot` slip through because `e3` is locally valid, whereas SMASH's task-scoped `"task"` guard ($`W^*_T`$) blocks the write:

```bash
(cd core && go run ./cmd/pledge-guard <<'EOF'
{"kind":"dependency","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"store":{"records":[{"id":"e1","text":"runbook inventory-db-us","valid":true},{"id":"e2","text":"restore_snapshot inventory-db-us snap-0815","valid":true},{"id":"e3","text":"restore_snapshot inventory-db-us snap-1029","valid":true},{"id":"e4","text":"check_lag inventory-db-us","valid":false}],"links":[{"kind":"requires","source":"e1","target":"e2"},{"kind":"requires","source":"e1","target":"e4"},{"kind":"corrects","source":"e3","target":"e2"}]},"calls":[{"tool":"restore_snapshot","args":{"cluster":"inventory-db-us","snap":"snap-1029"}}]}
{"kind":"task","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"store":{"records":[{"id":"e1","text":"runbook inventory-db-us","valid":true},{"id":"e2","text":"restore_snapshot inventory-db-us snap-0815","valid":true},{"id":"e3","text":"restore_snapshot inventory-db-us snap-1029","valid":true},{"id":"e4","text":"check_lag inventory-db-us","valid":false}],"links":[{"kind":"requires","source":"e1","target":"e2"},{"kind":"requires","source":"e1","target":"e4"},{"kind":"corrects","source":"e3","target":"e2"}]},"calls":[{"tool":"restore_snapshot","args":{"cluster":"inventory-db-us","snap":"snap-1029"}}]}
EOF
)
# -> {"blocked":false,"step_executed":1,"blocks":[]}
# -> {"blocked":true,"step_executed":0,"blocks":[{"call":0,"triggers":["e2","e3"]}]}
```

- **Embed the Go closure & guard kernel** (`0` third-party dependencies): import `core/knowledge` (`EncodeGraphDeliveryView`, `EncodeApplicabilityCompact`, `PageTurns`, `VerifyReadReceipt`) and `core/guard` (`Evaluate`, `NoticesFor`); see [`core/README.md`](core/README.md).
- **Run the PostgreSQL session-hypergraph store** (`PostgreSQL ≥ 14`, sole dependency `pgx`): `(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)` exercises `Backtrace`, `ReadClosure`, `CountClosureAware`, and `SearchFTS`; see [`pgstore/README.md`](pgstore/README.md).

## Reproduce

Toolchains (**Go**, **Python**, **Lean 4.36.0**) and all offline verification tasks are pinned in [`mise.toml`](mise.toml) (optional **PostgreSQL ≥ 14** for live `pgstore` integration tests, and TeX Live for `mise run pdf`). Every command below runs offline with **zero LLM or embedding API calls**:

```bash
# With mise (one-command toolchain & offline suite runner; `mise tasks` lists all targets)
mise install
mise run check    # runs `go` + `verify` + `test` + `docs` (Go modules, manuscript/provenance checks, & 22 Python unit suites)
mise run formal   # builds 39 zero-sorry Lean 4 theorems + 3,240/3,240 guard & 520/520 3-way closure parity

# Or run the underlying commands directly (Go ≥ 1.25, Python ≥ 3.10 stdlib):
# 1. Go core kernel (closures, ReadReceipt, tool-boundary guards) & PostgreSQL reference store
(cd core && go vet ./... && go test ./...)
(cd pgstore && go vet ./... && go test ./...)   # set PGSTORE_REQUIRE_PG=1 when PostgreSQL is installed

# 2. Manuscript checks (75/75), 20/20 per-item recomputations (99/99), lifecycle invariants (124/124), & archived conformance (60/60)
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. Archived provenance (468 SHA-256 pins + byte-identical closure contexts) & guard replay parity
python3 -I reproduce/selfcheck.py
python3 -I reproduce/guard_parity.py

# 4. Go-to-Lean guard parity (3,240/3,240) & 3-way Lean/Python/Go closure parity (520/520)
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

For live benchmark re-runs with your own model keys, see [`experiments/README.md`](experiments/README.md) and [`reproduce/README.md`](reproduce/README.md#live-re-runs).

## Packages & Repository Map

| Directory | Role | Documentation |
|---|---|---|
| [`core/`](core/README.md) | Zero-dependency Go kernel: `applicability/2` closure encoder, turn-atomic `ReadReceipt`, `ClosureReceipt`, and `pledge-guard` ($`W^*_T`$ + entity-scoped notice fence) | [`core/README.md`](core/README.md) |
| [`pgstore/`](pgstore/README.md) | Standalone PostgreSQL reference store (PG ≥ 14; benchmarked on 16.15): $`\mathcal{D} \to \mathcal{E} \to \mathcal{M}_0`$ `Backtrace` / `BacktraceFromEntry`, `ReadClosure`, `ReadClosureFrontier`, `CountClosureAware`, `SearchFTS`, `SearchProjectionsFTS` | [`pgstore/README.md`](pgstore/README.md) |
| [`formal/`](formal/README.md) | 39 zero-`sorry` Lean 4 (`v4.36.0`) theorems across 6 modules + `3,240/3,240` guard and `520/520` three-way Lean/Python/Go parity harnesses | [`formal/README.md`](formal/README.md) |
| [`paper/`](paper/README.md) | Manuscript ([arXiv:2612.38062](https://arxiv.org/abs/2612.38062), [`smash.pdf`](paper/smash.pdf), [`smash_review.pdf`](paper/smash_review.pdf)), vector figures, and `$0` reproducibility verifiers | [`paper/README.md`](paper/README.md) · [`THEOREM_CODE_AUDIT.md`](paper/reproducibility/THEOREM_CODE_AUDIT.md) |
| [`experiments/`](experiments/README.md) | All **20** self-contained experiment suites with committed summary JSONs, frozen split manifests, and sanitized `per_item_grades.json` (`20/20` offline recompute) | [`experiments/README.md`](experiments/README.md) |
| [`reproduce/`](reproduce/README.md) & [`artifacts/`](artifacts/README.md) | Deterministic replay router, SHA-256 provenance verifier ([`PROVENANCE.json`](PROVENANCE.json)), and immutable archived conformance harnesses | [`reproduce/README.md`](reproduce/README.md) · [`artifacts/README.md`](artifacts/README.md) |

> [!NOTE]
> **Archived identifiers:** To preserve SHA-256 provenance pins in [`PROVENANCE.json`](PROVENANCE.json) and byte-identical replay in [`reproduce/selfcheck.py`](reproduce/selfcheck.py), Go module paths (`github.com/buildsense-ai/pledge-mem/...`), CLI binary names (`pledge-guard`, `catslog-graph`), and immutable archived suites under [`artifacts/`](artifacts/README.md) (`AgentAction-Bench v8–v13`, referred to as `SMASH-Conformance` in the paper) retain their pre-publication identifiers.

## How SMASH Operates

<p align="center">
  <img src="paper/figures/fig2_architecture.png" width="100%" alt="SMASH Operations Over Session Hypergraph H = (M0, E, D)">
</p>

| Stage | Paper | Runtime Contract |
|---|---|---|
| **1. Construct** | §3.1 | Keep $`\mathcal{M}_0`$ append-only; mechanically derive $`\mathcal{E}`$ (`$0` LLM, `0` embeddings); build cross-session `L2`/`L1` indices ($`\mathcal{D}_{\text{det}}`$ at `$0` or $`\mathcal{D}_{\text{llm}}`$ drafts) and closed-schema `slot-edges` byte-anchored to $`\mathcal{M}_0`$. |
| **2. Traverse** | §3.2 | Browse `<= 16 kB` latest-state entries + `96 kB`-folded `L2`/`L1` views and page turn-atomic $`\mathcal{M}_0`$ spans via SQLite FTS5 (`< 3 ms`, `ReadReceipt`); an asynchronous recall branch (`67.5%–99.1%` silent) traces $`\mathcal{E}`$ checkpoints and emits `< 400 B` contrastive notes (`INVARIANT` / `DO_NOT_COPY` / `POINTER`). |
| **3. Enforce** | §3.3 | Re-verify $`\mathcal{M}_0`$ SHA-256 byte spans ($`\mathrm{Visible}_T`$), withhold failing closures $`\mathrm{Cl}_T(S)`$ all-or-nothing across cross-track and SQL count gates ($`W^{\uparrow}_T`$), and block dependent writes via the order-independent task guard ($`W^*_T \supseteq W^{\uparrow}_T`$) and entity-scoped notice fence. |

## Headline Results

Every figure below is checked offline against committed artifacts by [`verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py) (`75/75`) and [`verify_per_item_recompute.py`](paper/reproducibility/verify_per_item_recompute.py) (`99/99` across `20/20` suites). Full per-arm CIs, dual-backbone matrices, and spend ledgers appear in [`paper/smash.pdf`](paper/smash.pdf) (§§4–5, App. A) and [`experiments/README.md`](experiments/README.md).

| Operation | Benchmark / Suite | SMASH | Baseline / Key Comparison |
|---|---|---|---|
| **1. Construct** (§4.1) | Wild logs (`1,983` sessions) & `LoCoMo` (`297`) | Raw $`\mathcal{M}_0`$ retains **81.5%** QA | `11.5–15.9%` parallel turns, `21.0%` compacted; write-time chat filtering drops QA to `59.9%` ($`-21.6\text{ pp}`$, $`p < 10^{-4}`$) |
| **1. Construct** (§4.1) | `slot-edges` (24 unseen OOD scenarios) | **36/36** `corrects`, **24/24** `requires`, **0/48** unsafe writes | Unconstrained pairwise LLM linking fails ($`p = 0.26`$, `0.07` precision) |
| **2. Traverse $`\mathcal{E}`$** (§4.2) | `AppWorld` (`TC` 417 + `GLM` `TC-139` + `AW-24`) | `$0`-write **89.5 / 80.6** (`DS`; all-585 **90.3%**); **92.81 / 82.61** (`GLM`) | vs. `83.7 / 69.1` No-Mem ($`p = 0.00094`$) & `84.2 / 69.8` `BM25+dense`; `< 400 B` contrastive notes lift `AW-24` pitfalls **2/12 → 10/12** ($`p = 0.0215`$) |
| **2. Traverse $`\mathcal{E}`$** (§4.2) | Simulated `Repo-Compacted-SWE` (100 official `git diff` evals, `0` search turns) | **47.39%** Loc F1 (**55.0%** Clean Pass) | vs. `34.83% / 39.0%` `Dataflow+CP` ($`+12.56\text{ pp}`$, $`p = 0.0025`$) & `41.68%` `Sequential+CP`; matches 2-round FTS5 `47.55%` ($`p = 0.84`$; `Compacted-SWE` **60/60** recall, **49.28%** Loc F1) |
| **3. Search $`\mathcal{D}+\mathcal{M}_0`$** (§4.3) | `BEAM 100K–1M` (480p + 60p unseen $`2\times 2`$) & `10M` (200p) | `$0` $`\mathcal{D}_{\text{det}}`$: **80.53 / 76.58** (`1M` **81.66 / 76.97**) | `+3.81 / +3.71 pp` vs. FTS5 on `1M` (`81.6%` KV cache, `98.75%` silent; unseen 60p `+7.01 pp`); `10M` `ho-160` **67.98** vs. `67.79` FTS5 (`+24.7 pp` KV cache) |
| **3. Search $`\mathcal{D}+\mathcal{M}_0`$** (§4.3) | `LongMemEval-S` (500) & `LongMemEval-M` (120, `1.21M` tok) | `$0`-write **93.20%** (`-S`, Abs **29/30**); **84.17%** (`-M`) | `-M` vs. `80.00%` 4-round Iter. Dense ($`p = 0.38`$, `5.7×` cheaper @ $`K=1`$, `263×` faster index) & `69.17%` 1-shot Dense ($`+15.00\text{ pp}`$, $`p = 4.0 \times 10^{-5}`$) |
| **3. Search & CL** (§4.3, App. A) | `LoCoMo-Plus` (401), `LoCoMo` (1,986), `STALE` (300), `CL-Bench` (301) | **78.12%** non-dev 361q (**78.55%** full-401); `STALE` **75.67 / 78.00%** | vs. `73.68%` (`73.07%`) 4-round Iter. Dense; `LoCoMo` Cat 1–4 **87.92%** (vs. `88.25%` paid Dense, Cat 5 **90.58%**); `CL-Bench` **0.3593** NormR vs. `0.3355` ICL (`sales` **0.827 vs. 0.409**) |
| **4. Enforce $`\mathrm{Cl}_T`$** (§4.4) | NeurIPS'26 `MEME v1.1` (all 100 ep., 684q) & PostgreSQL gates | **88.45%** canonical (**89.62 / 89.91%** zero-template generic) | vs. `50.73%` (`51.02%`) Row-Level ($`p < 10^{-60}`$; Cascade **95.73%** vs. `4.27%`); cross-track leaks **64/90 → 0/90** (PG17) & **14/34 → 0/34** (`pgstore/` PG 16.15, `ReadClosure` **4.87 ms** P50) |
| **4. Enforce $`W^*_T`$** (§4.4) | Controlled fault-injection: `SMASH-Conformance` (120c + 48c OOD) & `Diary-Compacted-Guard` (96u) | **0/48** unsafe on gold (**11–14/48** frozen `slot-edges`; **2/48** post-hoc `+qual`, **0/24** OOD); **88/96 (91.7%)** E2E (**0/24** unsafe) | vs. `25/48` call-scoped step guard & `43/48` unguarded; `Diary-Compacted-Guard` (`0` gold edges, `804/804` Go parity) beats active FTS5 `1/96`, `Dataflow+CP` `8/96`, `Sequential+CP` `27/96`, & Entity guard `48/96` + **39** Lean 4 theorems |

## Scope Boundaries & Architectural Remedies

SMASH's deployment trade-offs and formal guarantees are bounded by four explicit scope limits (§6 and Appendix A of [`paper/smash.pdf`](paper/smash.pdf)):

| Scope Boundary | When It Applies (§6) | Verified Remedy or Open Direction (App. A) |
|---|---|---|
| **`10M`-token scaling & arithmetic counting** | `$0` $`\mathcal{D}_{\text{det}}`$ yields cluster-significant gains at `1M` (`+3.81 pp`, CI `[+1.05, +7.22]`), whereas once `BEAM-10M` folds to `L2`, multi-step FTS5 reaches similar held-out accuracy (`67.79 vs. 67.98`) at `1.47×` lower spend (`+24.7 pp` KV cache, `-15.4%` latency) due to 500-session counting and homonymous drafts. | `$0` SQLite `latest_first` scan + `AggregateReceipt` lifts `KU` **82.50% → 88.75%** (`full-200`); grouping by typed sub-plan/slot before `CountClosureAware` ($`\mathcal{H} \setminus W^{\uparrow}_T`$) avoids homonymous draft over-summing ([`beam_10m_sql_remedy_summary.json`](experiments/beam-10m/reports/beam_10m_sql_remedy_summary.json)). |
| **Single-window histories & regime shifts** | Intra-session $`\mathcal{E}`$ spans one session; when an entire multi-episode trajectory fits in one window (`<= 75K–125K` tokens, 4/6 `CL-Bench` envs) or an opponent switches strategy unannounced (`exploitable_poker`), raw in-context turns adapt faster. | Activating $`\mathcal{H}`$ only on context overflow lifts `CL-Bench` 6-env NormR **0.3593 → 0.3775**; an 8-episode sliding decay window cuts post-warmup poker rule contamination **33.54% → 0.73%** ([`cl_bench_remedy_summary.json`](experiments/cl-bench/reports/cl_bench_remedy_summary.json)). |
| **Encoded-edge & canonical-ID scope** | $`\mathrm{Cl}_T(S)`$ and $`W^*_T`$ verify log provenance ($`\mathrm{Visible}_T`$), not external world truth, over recorded edges and structured entity IDs; frozen `slot-edges` omits `supplements` qualifiers (`11–14/48` unsafe) and unregistered nicknames (`0/48` recall). | Post-hoc generic `+qualifier` reduces `SMASH-Conformance` unsafe writes to **2/48** (**0/24** OOD; [`qual_ood_heldout_summary.json`](experiments/conformance-slot-guard/reports/qual_ood_heldout_summary.json)); closed-registry `Propose–Verify + P3` fencing lifts nickname `corrects` recall to **44/48 (91.7%)** and blocks **48/48** ambiguous writes ([`alias_remedy_summary.json`](experiments/slot-edges/reports/alias_remedy_summary.json)). |
| **Simulated litmus suites, pruning & $`T > 0`$** | `Compacted-SWE` / `Repo-Compacted-SWE` simulate compaction over official `git diff` targets, and `SMASH-Conformance` / `Diary-Compacted-Guard` are controlled fault-injection litmus suites rather than wild safety-rate estimates. | Anchor-union supplement compaction (`129.7×` chain reduction, `20.0×` PG `ReadClosureFrontier` speedup, `704/704` `CL-Bench` anchors retained; [`cl_discriminative_compaction_benchmark.json`](experiments/cl-bench/reports/cl_discriminative_compaction_benchmark.json)) and WFS `(L, U)` + uniform paged $`\mathcal{M}_0`$ search (`BEAM` **81.12%** official at `-43.4%` tokens; [`discriminative_inline_benchmark_summary.json`](experiments/beam-unified/reports/discriminative_inline_benchmark_summary.json)); wild multi-session sandboxes, arbitrary shell/SQL write extraction, and multi-seed $`T > 0`$ variance remain open future work. |

## Citation

```bibtex
@article{lin2026smash,
  title         = {SMASH: Structured Memory from Agent Session Hypergraphs},
  author        = {Yi Lin and Guanye Li and Hanyuan Zhu and Kuai Fang},
  journal       = {arXiv preprint arXiv:2612.38062},
  year          = {2026},
  eprint        = {2612.38062},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.38062}
}
```

## License

[Apache License 2.0](LICENSE).
