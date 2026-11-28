# PATCH_SPEC — ICML v9 Mechanical / Terminology / Consistency / Blind Audit

**Target files:** `docs/paper/icml2027_epistemic_graph_memory.tex` (EN, 1,168 lines) and
`docs/paper/icml2027_epistemic_graph_memory_zh.tex` (ZH, line numbers noted where located).
**Basis:** deterministic audit (`compute_v9_stats.py` → `v9_stats_and_format_audit.json`),
PyMuPDF font walk, and three scratch compile variants in `work/` (never touch `docs/paper/` directly).
**Severity legend:** P0 = must fix before submission; P1 = strongly recommended; P2 = polish.

---

## A. Double-blind / anonymization leaks

| # | Sev | File:line | Defect | Fix |
|---|-----|-----------|--------|-----|
| A1 | P0 | EN:147 | `\section{Introduction}` — anonymization placeholder never expanded; renders literally | `\section{Introduction}` |
| A2 | P0 | EN:154 | `experiential learning` — placeholder word left in intro | `experiential learning` (or intended term) |
| A3 | P0 | EN:665, 977 | `conservative` placeholder used as adjective ("conservative full-input upper bounds") | replace with `conservative` (or delete) in both places |
| A4 | P0 | EN:70, 84 | `\texttt{anonymous@submission.org}`, `\texttt{catslog@buildsense.ai}` — placeholder tokens in author block | set real anonymized/non-anonymized contact before camera-ready |
| A5 | P1 | EN:965 | `\texttt{31d8f11}` — raw internal commit hash for the OOD slice preregistration | replace with "pre-registered at the archived commit (see Reproducibility Statement)" or an artifact DOI/hash appendix ref |
| A6 | P1 | ZH:924 | same `\texttt{31d8f11}` | mirror A5 |
| A7 | P1 | EN:980, ZH:929 | internal question id `\texttt{852ce960}` readable as infrastructure detail | keep only if Reproducibility lists the frozen subset sha256; otherwise "one held-out question" |
| A8 | P2 | EN:72–73 | real commit refs `4112ea54` / `e7d56854` guarded by `\ifanonymous` — verified safe while `\anonymoustrue` (line 14) | ensure camera-ready toggle is deliberate; no action needed for blind review |
| A9 | P2 | EN/ZH | no other 7-hex tokens found; sha256s appear only as pinned-file audit notes | none |

## B. Notation bugs

| # | Sev | File:line | Defect | Fix |
|---|-----|-----------|--------|-----|
| B1 | P0 | EN:824–825 | `$Q_0$` is **both** the first query row (`Q_0,\dots,Q_{Q-1}`) **and** the count of call-free queries (`Q_0 = |\{i:n_i=0\}|`); `$S_i$` is used but never defined (the intended node is the sink `open`) | rename the count to `$q_0$` (matching Prop. statement at EN:265–266 which already uses `$Q_0$` for the count — actually invert: make rows `$q_1,\dots,q_Q$` or keep rows `$Q_i$` and count `$N_0$`); replace `S_i` with `\texttt{open}` in both message-edge clauses |
| B2 | P1 | ZH:789 | ZH proof uses `$Q_i$` rows + `$Q_0$` count — same collision | mirror B1 |
| B3 | P1 | EN:449 | `\text{Offered} \supseteq \text{Delivered} \supseteq \text{Submitted} \not\Rightarrow \text{Cited} \not\Rightarrow \text{Causally Used}` — chains set-inclusion (⊇) into a non-implication chain (⇏), mixing relations | split: `Offered ⊇ Delivered ⊇ Submitted; Delivered ⇏ Cited ⇏ Causally Used` |
| B4 | P1 | EN:356 + EN:362 (caption) | Figure 2 node **D** is styled `corr` (orange "correction") and contains "Unsafe under active writes" but edge label says `supplements`, caption says "incoming supplement D" | either relabel edge/caption `corrects` (consistent with orange `corr` style + corrective content), or restyle node to qualifier blue + keep `supplements`. Pick one; caption must match |
| B5 | P1 | ZH:339 | same `(D) -- node[left]{supplements} (A)` | mirror whichever B4 resolution is chosen |
| B6 | P0 | EN:1033 (tab `live_bench` col headers) | LoCoMo columns named `C1`–`C5` collide with Appendix C "C1–C4 Cross-Stream Link Overlay" extension ids (EN:876, 292, 799) | rename LoCoMo categories to `cat1`–`cat5` or `L1`–`L5` and note in caption; keep C1–C4 exclusively for the unimplemented overlay |
| B7 | P2 | EN:325 | `L_{\mathsf{req}} \sqcup L_{\mathsf{supp}} \sqcup L_{\mathsf{corr}} \sqcup L_{\mathsf{weak}}` — fine, but `L_{\mathsf{weak}}` members listed as `\texttt{related},\texttt{continues},\texttt{derived\_from},\texttt{used}` while EN:441 mentions `\texttt{formal}`/`experiential` epistemic mode gate using `continues`; consistent, no change needed | none |

## C. Metric & naming inconsistencies

| # | Sev | File:line | Defect | Fix |
|---|-----|-----------|--------|-----|
| C1 | P0 | EN:664 | "Selective-R1 reaches 89.0% on P1 … **at 75.3% fire rate**" — 75.3% is the *pooled-150* fire rate; OOD-100 fire rate is **79.0%** (archive: `selective_3way/analysis_selective_3way.json` `ood100.selective_r1_fire_rate=0.79`, `pooled=0.7533`) | "at 79.0% fire rate (75.3% pooled across P1+P2)" |
| C2 | P0 | EN:490, 1001 | table row `Selective-R1 (75% fire)` under OOD-100/P2-50 columns — same pooled-vs-split ambiguity | label `(0.79 OOD / 0.68 P2 / 0.75 pooled fire)` |
| C3 | P1 | ZH:620 | ZH repeats "75.3% 触发" for the P1 claim | mirror C1 |
| C4 | P1 | EN:639 vs 650 | arm `closure_app2` vs `Cl-app/2` vs `closure_greedy_app/2` (EN:1018) vs `applicability/2` (EN:659, 753) — 4 spellings of the applicability-2 closure arm/serializer | unify prose to `\texttt{closure\_app/2}`; reserve `applicability/2` for the serializer metric; add one definitional sentence at first use |
| C5 | P1 | EN:611–619 | `(0,0*)` cell notation: `*` = "all evidence paths pass the Unified Provenance Gate" — only inferable from EN:936; first use at EN:611 lacks gloss | add "(a,b) = (closure?, branch?) with `*` = unified gate applied" footnote under Table 3 |
| C6 | P1 | EN:1036 | `\texttt{Obelisk} (CLI)` — never expanded; "CLI" unexplained in this context (is it a baseline? a harness?) | expand at first use, e.g., `\texttt{Obelisk}` (external CLI memory baseline); also ZH:976 says "(外部基线)" — keep consistent |
| C7 | P1 | EN:1048–1050, 1058–1068 | `(Dir. A)` tag on `gated_raw` rows — never defined (presumably "Direction A" ablation, raw+row-gate) | define in `tab:depcov` caption: "Dir. A = row-level Visible_T gate only (no closure)" |
| C8 | P2 | EN:434 | `\textsc{JEV}` introduced as "Bounded Structured Judgment" — never spelled out (JEV = Judgmental Evidence Verifier? define) | give expansion at first use EN:173 or 434 |
| C9 | P2 | EN:654, 937, 970 | `Stage-A` used for the session-graph segment summarization stage — defined only implicitly in §4 | define "Stage-A = offline session-graph segment summary" at first eval use |
| C10 | P2 | EN:709 | figure legend `Active-only LB-A` — undefined abbreviation | spell "Active-only lower bound (LB-A)" in Figure 4 caption (EN:732) |
| C11 | P2 | EN:611 | `\texttt{act20} Aux.` — shorthand for actualrag20 | expand or use `\texttt{actualrag20}`; table 3 header already tight |
| C12 | P2 | EN:615 vs 639 | `(1,0) Closure-only` vs `closure_app2` vs `Closure-only` — the (1,0) ablation cell and the closure_app2 arm are different things; ensure readers don't conflate | caption note under Table 3 and Table 4 |

## D. Engineering clutter to demote to Appendix (main text → App.~\ref{app:repro} or new app)

| # | Sev | File:line | Item | Suggested demotion |
|---|-----|-----------|------|--------------------|
| D1 | P1 | EN:654 | "137 PG tests green" | move to Reproducibility Statement (keep "closed by snapshot reproof") |
| D2 | P1 | EN:760 | "394+31 pass" in Table (manifest/vertical test suite row) | keep table, but gloss "394 unit + 31 PG tests" |
| D3 | P1 | EN:796, 938 | HTTP `403`/`branch_capability_required`, opt-in flag details | appendix-only |
| D4 | P2 | EN:937–938 | `ReproveSessionGraphSegments`, `line_digest`, `memory_event_sequence` symbol-level detail in appendix prose is acceptable; but `line_digest` also appears at EN:795 main text | main text → "per-segment digest binding" |
| D5 | P2 | EN:980 | `852ce960`, `65,536 B search_text`, `81,996 B turn` — low-level implementation trivia | compress to "one oversize turn; hardening deployed" |
| D6 | P2 | EN:1020–1021 | `lineageKey` collision, `partial_withheld`, `witness-lineage/1`, `graph_sha256` | appendix-only |
| D7 | P2 | EN:979 | "11/11 parity", "synthesis calls 14→8" mixed-E2E detail | appendix |

## E. Abstract & headline claim corrections (verified numbers)

From `v9_stats_and_format_audit.json` (all recomputations **match archived analyses exactly**):

| Claim (EN line) | Current text | Verified value | Issue / fix |
|-----------------|--------------|----------------|-------------|
| 140 abstract | "87.5% safe success … 8.3% (p=0.00061)" | safe 0.875, unsafe 0.0833, Wilcoxon p=0.00061 ✓ | keep; cite scenario-level (n=48 scenarios) not cells |
| 140 abstract | "31.3% (matched-budget … Strong Raw-RAG; 100% on faults)" | 30/96 cells unsafe=31.3%; 24/24 fault cells=100% ✓ | keep |
| 140 abstract | "ranks #1 on LongMemEval-S" | Dual 84.0% HO-100 (rank 1 of 6 arms), #1 in each of 3 families n=52, 88.5% pooled ✓ | keep, but say "highest accuracy on held-out n=100 and all 3 diagnostic model families" (drop bare `#1`) |
| 140 abstract | "26.8% lower retrieval cost" | $0.503 vs $0.686 shared-index total (−26.8%) ✓ | attribute: "Selective-3Way vs Always-On Branch" |
| 662 | "#1 at 84.0% … combined n=152: 86.8% vs Flat 74.3%, p=0.0009" | recomputed win25/loss6, p=0.000878 ✓; but combined ≠ held-out — label already says combined | keep label; add Holm-adjusted note (p_adj=0.0097) |
| 662 | "pooled 88.5%, p=0.0002" | p=0.000157 vs flat_rag, stacked 3×52 strata ✓ | say "stratified McNemar" |
| 664 | "Selective-3Way … P1 83.0% vs 87.0% Always-On … pooled 81.3%" | pooled policies: 3way 0.813, Always-On 0.84 ✓ (81.3% vs 84.0% tradeoff exact) | keep; add "the −2.7pp gap is the cost of 31.3% fire rate" |
| 657 | fault unsafe "92%→25% … 70.8%→20.8%" | gated_dual fault 22/24=91.7%, CA-dual 6/24=25%; unseen 17/24=70.8%→5/24=20.8% ✓ | keep; note 91.7%≈92% |
| 968 | "Selective-R1 … +13/-1 vs flat, p=0.0018; +2/-0 vs Always-On" | discordant 13/1 (p=0.001831) and 2/0 ✓ exact | keep |
| 1013 | "Holm p=0.023" on unseen faults | archived Holm over primary family p=0.0234 ✓ | keep; our confirmatory-family Holm gives 0.0352 (both <0.05) |
| 1018–1019 | "100% coverage p=1e-25; 97.5%/100% app2 vs flat 72.5%" | phase-transition archive: hardened 35/40=87.5% 4kB task-success, 8kB coverage 100% ✓ | keep but see D6 |
| 770 | judge calibration "97.5% κ=0.942 … 90.0% κ=0.757" | analysis_judge_calibration_60 ✓ | keep |

**Holm–Bonferroni confirmatory family (14 tests)** — full table in `v9_stats_and_format_audit.json:holm_bonferroni`. Headline-surviving after correction (α=0.05): Dual>flat combined/pooled; all AAB scenario-level unsafe contrasts (CA-Dual vs strong_raw/flat/gated); unseen-fault contrasts (p_adj=0.0352); Selective-R1 vs flat (p_adj=0.0183). **Not surviving:** Dual vs flat on HO-100 alone (p_adj=0.262), Selective-3Way vs flat (p_adj=0.1875), all Dual-vs-Branch/topic_wiki null results. **Abstract must not imply Dual>flat on the 100-question held-out slice is significant; only combined/pooled tests survive.**

**Rewritten abstract guidance (100% honest):** state "Dual achieves the highest accuracy on every LongMemEval-S slice evaluated (84.0% held-out n=100; 88.5% pooled across three model families, +12.2pp over Flat, stratified McNemar p<0.001)"; drop "ranks #1" rank language; keep 87.5/8.3 AAB + 20.8% unseen fault + 64→0 leaks; attribute 26.8% to Selective-3Way-vs-Always-On; state the −2.7pp tradeoff for 31.3% fire.

## F. Format compliance findings

| Item | Finding |
|------|---------|
| Type 3 fonts (EN PDF) | **3 Type-3 fonts, all encoding only char 36 (`$`)**: F105 (tcrm 10pt) pages 6,7,13,14; F103 (tcrm 7pt) pages 7,14; F109 pages 14. Cause: `\$` routed to TS1 tcrm (bitmap). |
| Fix verified | `\DeclareTextSymbolDefault{\textdollar}{OT1}` **fails** (`\UseTextSymbol` is not `\foreach`-safe inside TikZ at line ~510 → `grouping levels=255`). Two **verified working** fixes in `work/`: (a) `font_fix`: `\DeclareFontFamily{TS1}{cmr}{}` + `\DeclareFontShape{TS1}{cmr}{m}{n}{<->ssub*lmr/m/n}{}` (+it/bx/sc substitutions) → 16 pages, **0 Type 3**; (b) `lmodern_fix`: `\usepackage[T1]{fontenc}\usepackage{lmodern}` → 16 pages, **0 Type 3** (global font change — visual diff slightly larger). Prefer (a). |
| ZH PDF | 13 pages, **0 Type 3** already (xeCJK path). |
| ICML geometry | no `icml20xx.sty` on this TeXLive or in repo. Official dims applied via `geometry`: `textwidth=6.75in, textheight=9.0in, columnsep=0.25in, top=1.0in, left=0.875in` → **18 pages total; main body ends ~456/648pt down the right column of page 9 ⇒ body ≈ 8.75 pages → +0.75 page overflow** (≈ 22 two-column lines) vs the 8-page limit. Compile clean: 0 overfull, 132 underfull warnings (aesthetic only). |
| Current geometry | `margin=0.7in` → body exactly 8 pages. The ICML geometry change alone costs ≈ 0.75 page; mitigation: trim ~22 lines or move §5.3 calibration paragraph / Table 3 to appendix. |
| `\textfloatsep` | paper uses 7pt; ICML default 20.0pt ± stretch — under official geometry the spacing change was already included in the +0.75 measurement (document's own values kept; stock ICML spacing would add slightly more). |

## G. d1–d4 exact definition (for paper text)

`d1`–`d4` are **regimes, not pure hop depth** (`action-bench/scenarios.py:362–364,445`):
`d1` depth=1, corrections=0, no qualifier; `d2` alternating variants (prereq depth=2/corr=0 or corr depth=1/corr=1), no qualifier; `d3` depth=3, corr=1, +exception qualifier; `d4` depth=4, corr=3, qualifier + sibling-target family + stale handoff-echo distractor; `fault` depth=3, corr=1, qualifier + non-readable fault injections. Noise rows 45–90. **Paper must replace "depth d=1..4" phrasing with this tuple definition** (one sentence + pointer).

## H. ZH parity deltas

- ZH:147-equivalent section title is correct (`Introduction` absent) ✓
- ZH:339 needs the same Figure-2 `supplements`/`corrects` decision (B5)
- ZH:620 repeats the 75.3% pooled-vs-OOD error (C3); ZH:581/578 keep `(0,0*)`/`act20` shorthand — mirror C5/C11
- ZH:663 legend "仅活跃下界 LB-A" — add same expansion (C10)
- ZH:929 includes `852ce960` and `line_digest` trivia — mirror A7/D5
- ZH introduces `n=182 mixed` + routing-mode detail at ZH:929 not present verbatim in EN:979 — keep but check parity of claims (14→8 calls vs EN's "11/11 parity" text)

## I. JSON cross-references

- `recomputed_mcnemar`: all per-question pairings (win/loss/discordant/exact p) — verified `archive_verification.all_match = true`
- `availability_withhold_abstention`: actualrag20 (per model/cell status, decision accuracy, aux abstention), unseen_traps_12 strict pass per arm, phase-transition per budget arm metrics, action-bench-v8 per arm + regime
- `closure_scaling_16k.applicability_half_crosses_16000`: literal `applicability_bytes/2` (naive halving, as the brief asks) measured 3,096 B (d5) → 33,289 B (d55); crosses 16,000 B **between day 20 (12,149 B) and day 35 (21,204 B)** — linear interp ≈ **day 26.4**, log-log power-law (exponent 2.14) ≈ **day 26.3**. Caveat for the paper: Figure 4's `applicability/2` curve (1.98–15.51 kB) is the **identity-interned** variant, not `applicability_bytes/2`; at day 55 the interned curve (15.5 kB) stays under the 16 kB cap while the naive halving (33.3 kB) is already over. The figure caption says "interns identity tables" but the crossing-day claim in prose must specify *which* applicability/2 variant it refers to — see Task note F6/G-figure.
- `model_versions_and_dates`: exact upstream strings + UTC ranges (e.g., heldout100 2026-11-22T08:35→12:35Z, multifamily 08:48→09:23Z, action-bench 2026-11-23T06:41→07:10Z, judge `claude:claude/claude-sonnet-5-5`, upstream `group/auto-glm-5-3`, `group/auto-gemini-3-5-flash`)
