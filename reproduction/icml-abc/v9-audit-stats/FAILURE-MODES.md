# FAILURE-MODES — icml-v9-stats-fmt (Worker 3)

Documented per `AGENTS.md` (committed alongside run artifacts). This mission is pure deterministic
re-derivation from already-archived JSON/JSONL artifacts plus LaTeX/PDF inspection.
**Zero LLM API calls. No `git commit`/`push`. Never edit `docs/paper/*.tex`.**

## Mission scope (what we must produce)

1. `compute_v9_stats.py` → `v9_stats_and_format_audit.json`:
   - Paired exact McNemar (two-sided binomial on discordant pairs) re-derived
     *independently* from per-question grade files (not copied from archived
     analysis JSONs): Dual vs Branch-only and Dual vs `topic_wiki` on
     LongMemEval-S Held-Out n=100, Diagnostic n=52 per family + pooled n=156,
     and Combined n=152.
   - Holm–Bonferroni FWER table over all headline paired tests reported in the
     paper, with confirmatory-vs-exploratory labels.
   - Availability / withhold / abstention rates for `actualrag20`,
     `unseen_traps_12`, `phase-transition` (4 kB/8 kB), `action-bench-v8`
     (d1–d4 vs fault), and the day index where `applicability/2` crosses
     16,000 B in `a1-closure-scaling.jsonl`.
   - Exact model version IDs, upstream concrete model strings, and execution
     date ranges from archived ledgers.
2. Type 3 font inventory of `docs/paper/icml2027_epistemic_graph_memory.pdf`
   + scratch rebuild in `work/` with (a) `\DeclareTextSymbolDefault{\textdollar}{OT1}`
   or `lmodern`+`fontenc` → target 0 Type 3 fonts; (b) official ICML geometry
   (6.75in×9.0in text block, 0.25in columnsep) → measure exact page overflow.
3. `PATCH_SPEC.md`: line-numbered defect inventory (blind leaks, notation bugs,
   metric/name inconsistencies, undefined acronyms, engineering clutter,
   abstract-honesty numbers) for EN + parity notes for `_zh.tex`.

## Enumerated failure modes & mitigations

### F1 — Grade-aggregation semantics drift
**Risk:** The final label is majority-of-3 judge passes; reconstructing labels
from only pass1 or a different voting rule silently changes discordant counts.
**Mitigate:** Reuse the exact scoring rule from `analyze_heldout100.py`
(`sum(votes) >= 2`) and **cross-check k/n against the archived analysis JSONs**
before trusting our recomputed discordants. Any mismatch → record in JSON and
report; do not paper over.

### F2 — Missing/renamed grade files or quarantined rows
**Risk:** Some qids have `_abs` suffixes, retries, or quarantine directories;
`glob` may miss or double-count questions.
**Mitigate:** Build qid lists strictly from `heldout_subset.json` /
`subset.json` (the pre-registered lists), assert len == 100 / 52, assert every
grade file exists across pass1–3 for every arm before computing.

### F3 — "n=156 pooled" treated as independent samples
**Risk:** Pooled multifamily results are model-stratified items over the same
52 questions, not 156 independent items; McNemar p on pooled is valid only as a
stratified/stacked test and must be labelled as such.
**Mitigate:** Report per-family n=52 McNemar as the primary diagnostic numbers;
label pooled n=156 explicitly "model-stratified, 3×52 stacked" in the JSON.

### F4 — Holm–Bonferroni family definition arbitrary
**Risk:** Choosing which tests sit in the confirmatory family changes adjusted
decisions.
**Mitigate:** Two tiers in the table: **confirmatory** = pre-registered
held-out/verdict-level comparisons stated in abstract/contributions;
**exploratory** = diagnostic, pooled, category-level and secondary splits.
Apply Holm within the confirmatory family; report raw p for exploratory rows
with a marker. List every included test explicitly.

### F5 — Exact binomial implementation edge cases
**Risk:** `2*sum(comb(n,i))/2**n` under/overflows or mis-handles win==loss.
**Mitigate:** Use `math.comb` with exact integers; clip p to 1.0; n=0 → p=1.0;
validate against the archived `mcnemar()` outputs (must match exactly where
the same pairing is already archived).

### F6 — "applicability/2 crosses 16,000 B" interpolation error
**Risk:** Only 5 measured days (5,10,20,35,55); a naive linear fit on days is
wrong because growth is superlinear.
**Mitigate:** Report measured points verbatim; fit on `days` vs
`applicability_bytes/2` and give the crossing under *explicitly stated*
interpolation (linear between bracketing measured points, plus optional
power-law fit labelled as estimate). Report the day as a range, never a
false-precision scalar.

### F7 — Type 3 font detection false negatives
**Risk:** `pdffonts` is not installed; parsing PDF resources by hand can miss
fonts inside XObjects.
**Mitigate:** Use two independent detectors: (a) recursive PDF object walk
(`/Subtype /Type3`, `/Subtype/Type3` incl. compressed object streams via
zlib decode), (b) Ghostscript `gs -o /dev/null -sDEVICE=nullpage` +
`pdffonts` equivalent via `mutool info` if present, else PyMuPDF
(`fitz.Page.get_fonts()`) if installed — check availability first, record
which detector ran.

### F8 — Compile-fix conflates geometry with font change
**Risk:** Changing fontenc and geometry in one build makes page-count deltas
unattributable.
**Mitigate:** Two separate scratch builds: `work/font_fix/` (font fix only,
current geometry) and `work/icml_geometry/` (font fix + ICML dims). Record
page counts of: current PDF, font-fixed build, ICML-geometry build.

### F9 — ICML "official" dims uncertainty
**Risk:** No `icml2027.sty` exists in TeXLive/repo; "official" geometry must
be stated as the ICML proceedings spec (textwidth 6.75in, textheight 9.0in,
top 1.0in, left 0.875in, columnsep 0.25in) — approximated via `geometry`,
explicitly labelled "geometry-equivalent, not the .sty".
**Mitigate:** Search kpsewhich + repo for icml20xx.sty first; if absent, use
the explicit dimen block and say so in the report.

### F10 — PATCH_SPEC line numbers drift between EN/ZH
**Risk:** `_zh.tex` is a parallel file with different line numbers.
**Mitigate:** For every EN line reference, search `_zh.tex` for the
corresponding content and give the ZH line or "absent" — never assume parity.

### F11 — Scratch-work dirties the repo or leaks into the real build
**Risk:** aux/pdf files written next to `docs/paper/` or `work/` committed.
**Mitigate:** All builds inside `acceptance-artifacts/icml-abc/v9-audit-stats/work/`;
`.gitignore` covers `work/` and `__pycache__/`; compile with
`-output-directory` and `-interaction=nonstopmode`; verify `git status` clean
for `docs/paper` at the end.

### F12 — Determinism: timestamps/absolute paths in output JSON
**Risk:** Output JSON embeds machine-specific paths or run timestamps making
diffs noisy.
**Mitigate:** Store repo-relative paths only; include a fixed `contract`
string and the UTC run timestamp clearly marked as generation metadata.

### F13 — `math.comb` p-value vs archived "p_value": rounding
**Risk:** Archived values are `round(p,6)`; ours must match after same
rounding to claim verification.
**Mitigate:** Round identically; store `verified_matches_archive: bool` per test.

### F14 — d1–d4 / F4/F5 regime definitions taken on faith
**Risk:** Brief says "d1–d4 is not pure hop depth"; defining it wrongly in
PATCH_SPEC misleads the coordinator.
**Mitigate:** Locate the authoritative definition in the action-bench
generator (`scenarios.py` or equivalent under `work/gosrc/` or analysis
script) and quote it verbatim with path+line in PATCH_SPEC/JSON.

### F15 — Script run with wrong Python
**Risk:** `.venv` inside longmemeval may shadow; system python may differ.
**Mitigate:** Use only stdlib (`json`, `math`, `zlib`, `pathlib`,
`collections`); run with `python3` (mise 3.14); no third-party imports in
`compute_v9_stats.py`.
