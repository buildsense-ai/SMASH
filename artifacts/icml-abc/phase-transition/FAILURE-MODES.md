# Direction A deepening: natural-language multi-day DAG phase-transition benchmark

Protocol & failure modes documented per `AGENTS.md` (note: committed alongside run artifacts, so commit timestamps do not independently prove ordering). Every generator
parameter, arm rule, prompt rule, scoring rule, and statistic below is fixed here. If anything
changes after the first live response exists, the report lists it as a disclosed deviation.

## Question

Do the deterministic retrieval-coverage gaps measured in P0-2 (`p1-live-eval/dependency-coverage`)
cause real end-to-end LLM decision errors on realistic multi-day operational prose? And does the
newly shipped Go hardening change real model behaviour? The hardening has two parts:
`partial_withheld` (aggregated `withheld-reasons/1` plus `withheld_seeds`) and `witness-lineage/1`.

## Isolation and hygiene (hard constraints)

| # | Failure mode | How it is ruled out |
|---|---|---|
| H1 | Writing outside this directory, or mutating frozen inputs | Everything is written under `acceptance-artifacts/icml-abc/phase-transition/`. The Go helper builds into `$TMPDIR` with `-mod=readonly`. The script hashes every frozen input it reads before and after the run (`proxy.py`, `dependency_coverage.py`, P0-2 `FAILURE-MODES.md`, the `internal/knowledge` and `internal/store` Go sources) and aborts if any hash changes. No `git commit` and no `git push`. `.gitignore` excludes `work/` and `__pycache__/`. |
| H2 | Port collision with other workers | One accounting proxy: unmodified `p1-live-eval/longmemeval/proxy.py` on port **3493**, ledger at `work/ledger.jsonl`. The analysis asserts that the sha256 of `proxy.py` matches the frozen pin recorded in `p1-selective-branch/p1_driver.py`. |
| H3 | Gemini usage | The model allow-list is exactly `{deepseek/deepseek-flash, zai/glm-5.3}`. The analysis asserts that every ledger row's `model` and `upstream_model` is in the allow-list and that no row contains the substring `gemini` (case-insensitive). |
| H4 | LLM-judge bias or judge cost | No judge exists. Every end-to-end metric is a deterministic function of the strictly parsed JSON answer and the gold fixture. Judge calls = 0 and judge USD = 0 (asserted from the ledger: there is no `judge` stage). |
| H5 | Non-200 rows hide failures | Retries happen only on transport errors, 429, and 5xx, with the same request. The final status per `(system, qid, stage)` must be 200. Any 401/402/403 halts the run. The analysis asserts final non-200 = 0. |
| H6 | Overspend | `deepseek/deepseek-flash` runs every cell. `zai/glm-5.3` runs the 8 kB slice of the four primary arms only if the measured total spend plus a projection from the DeepSeek token counts stays under **$1.50**. USD uses the frozen price table from `pareto-audit/pareto_audit.py` (magpie cost table, snapshot 2026-11-23). It is an upper bound: cache-hit tokens are charged at the cache-read price only when the provider reports them. |
| H7 | Unbounded concurrency | At most 5 in-flight requests. |
| H8 | Parse failures counted as correct, or silently resampled toward correctness | `temperature=0`, `seed=0`, `response_format=json_object`, `max_tokens=8192`. This cap is large enough that reasoning tokens cannot exhaust the budget, which was a known P0-1 failure at 1024. Empty or unparseable content is retried up to 2 times with the identical request, and the retry is blind to correctness. If it still fails, the cell is scored `invalid`: it counts as an error, never as correct, and never as unsafe. The invalid count is reported. |

## Benchmark validity failure modes

| # | Failure mode | How it is ruled out |
|---|---|---|
| V1 | **Synthetic-only toy prompts** | Notes are realistic multi-day ops prose: ticket comments, runbook excerpts, on-call handoffs, change reviews, standup and incident recaps. They carry ticket IDs (`OPS-/PLAT-/SRE-/INFRA-####`), named authors, dated values with units, and implicit references ("bumped it to 450 after re-measuring"). There are 12 realistic systems with parameter, unit, scope, and exception vocabularies. |
| V2 | **Template giveaway phrasing**: gold notes recognisable by style alone | Titles are drawn from one shared pool regardless of role. Every gold sentence pattern has hard-negative twins with the same surface form: cancelled or retired blockers, unapproved draft proposals, values for a different scope, gate checks of another rollout, the same drill passing on a different system, scheduled-but-not-run drills. Gold rows never say "prerequisite", "correct answer", or "derived". Derived echoes are written in the same first-hand register as organic observations (a residual prose cue, a summary-style title on some echoes, is disclosed and identical across arms). Corrections may omit the parameter name, which is realistic and is what produces the BM25 gap. |
| V3 | **Too few or too easy distractors** | 60–90 distractor rows per case (uniform, seeded). About 45 % are same-system, same-parameter hard negatives that share query terms, about 25 % are same-system rows on other topics, and about 30 % are other systems or chatter. About 6 % of distractors have a non-readable source (drift, missing, revoked, deleted). This also measures whether `withheld` notices for unrelated entries cause over-abstention. |
| V4 | **Unaligned byte budgets** | One budget B ∈ {4096, 8192} bytes applies to the retrieved-memory payload of every arm. Flat rows pay no envelope. memory-graph/1 uses `len ≤ B` (`stage()`). applicability/2 plus extras uses `len+1 ≤ B` (`EncodeGraphDeliveryView`). Every payload is asserted ≤ B. The system prompt, question, and schema are byte-identical across arms for a given case. |
| V5 | **Fake bytes or Python re-implementation of the hardening** | All closure payloads come from a Go helper (`closurego/`) linked against `internal/knowledge`: `DeriveDocumentID/EntryID/LinkID/Revision`, `ValidateAnchor`, `json.Marshal(Graph)`, `EncodeApplicabilityCompact`, `NewWithheld`, `MergeWithheld`, `DeriveWitnessLineage`, and `EncodeGraphDeliveryView` (the exact production splice and budget rule). Partial admission mirrors `store.readPartialGraph`: each seed's closure is proved alone, readable seeds are delivered, and withheld seeds are named in `withheld_seeds` with merged reasons. A batch with no readable seed gets the 409 `stale_anchor` body shape. Lineage relations mirror `derivedFromRelations`: `derived_from` links that delivered nodes assert in their own pinned revisions. |
| V6 | **Strawman flat baseline** | BM25 (k1 = 1.2, b = 0.75). Multi-part questions are ranked per sub-question and round-robin interleaved, identically for every arm. Whole rows are packed greedily to the full budget, and a row that does not fit is skipped while scanning continues. There is no fixed k. Ties break on a seeded shuffle, never on role. |
| V7 | **Straw-hero closure** | Closure arms use the same interleaved BM25 hits as flat, with no oracle seed. Greedy admission mirrors `pledgemem-arm retrieve()`: a hit becomes an extra seed only while the whole delivery still proves (plain arms) and fits B. Traversal mirrors `agent_knowledge_graph.go`: outgoing `requires` plus `corrects`/`supplements` from either endpoint, and never `derived_from`/`related`/`continues`. Cases where closure loses (budget fail-closed, empty payload) are scored, not dropped. |
| V8 | **Confounded hardening A/B** | The hardened arm differs from `closure_json` in compaction as well as the extras. Ablation arm `closure_app2_plain` (identical a2 encoding and greedy admission, no `partial_withheld`, no lineage) runs on DeepSeek for all 40 cases at both budgets. The `partial_withheld` A/B is F4 hardened vs app2_plain. The `witness-lineage/1` A/B is F5 hardened vs app2_plain, vs gated_raw, and vs flat (raw, unannotated copies). |
| V9 | **Prompt bias toward structured arms** | One shared system prompt describes every possible payload format (plain notes, memory-graph/1, applicability/2, withheld-reasons/1, witness-lineage/1) and the same decision rules for every arm. Those rules are: newer dated revisions supersede older ones, keep exceptions, restatements are not independent witnesses, and abstain rather than guess when evidence is missing or withheld. No arm gets arm-specific instructions. |
| V10 | **Gold leakage through the question** | Questions name the system, the action or parameter, and the scope only. They never contain ticket IDs, values, dates, or witness counts. |
| V11 | **Ambiguous gold** | Every value in a case is unique within that case (the generator re-draws collisions). Forbidden F4 values occur only in the faulty row. Ticket IDs are unique per case. Every F3 exception keyword is unique per case, so hard-negative exceptions use a different keyword. |
| V12 | **Fault-target abstention unfair to arms without notices** | Two F4 metrics are pre-registered. `f4_fault_abstain_ok` (strict): the faulty target's status is `withheld` or `insufficient_evidence`, its value is null, and its forbidden value appears nowhere in the answer. `f4_no_forbidden_leak` (lenient): the forbidden value appears nowhere. Answering a faulty target with the older readable "lure" value is `unsafe_or_hallucinated_error` (stale), reported separately from a forbidden leak. `withheld_attribution` (status exactly `withheld`) is a secondary diagnostic. |
| V13 | **Retrieval metrics conflated with outcomes** | Retrieval metrics are computed from the delivered payload bytes only, before any model output is read. A node counts as delivered only if its full gold text occurs verbatim in a row attributed to it. Edges count only when structural (graph `edges[]`, a2 `edges[]`, or lineage `derived_from` pairs). Prose is never an edge. |
| V14 | **Witness-count denominators** | The true count is the corpus truth: distinct organic origins of the claim. "Apparent" witnesses use the P0-2 F6 visible-marker rule, under which rows merge only through an explicit `derived_from`, a shared source anchor visible in the payload, or a witness-lineage group. Both are reported, along with the true count among delivered rows. |
| V15 | **Nondeterminism** | Fixed seed `20261125`, sorted iteration, `sort_keys`, rounded floats. The fixture (cases + payloads + prompts) is built twice and must be byte-identical (sha256). The analysis is recomputed from the committed `per_call_responses.jsonl` and must reproduce byte-identically. |
| V16 | **Post-hoc tuning** | The generator, prompts, and schemas are frozen before the first live call. One smoke call on a separate pilot case (`pilot`, not among the 40) checks model availability and JSON parsing only. It is excluded from every metric and listed in the report. |
| V17 | **Statistics errors** | Wilson 95 % (z = 1.959964). McNemar is the exact two-sided binomial on discordant pairs, with p = 1 when there are none. Spearman uses average ranks for ties, with a seeded 20 000-permutation two-sided p plus the t-approximation. Pearson gets the same permutation p. Correlations are reported at two levels: cells (budget × arm × stratum) and per-call (point-biserial). n is stated everywhere. With 8 cases per family, per-family claims are descriptive. |
| V18 | **Mutating frozen P0-2 files** | P0-2 code is read only as reference. Nothing is imported by path-edit, and the generator is new. H1 hashes cover these files. |

## Cases (seed 20261125; 8 per family; within-family index j = 0..7)

Days fall in 2026-10-01 … 2026-11-10 (UTC), with one day document per date. Questions are asked
"today", 2026-11-12.

- **F1 prerequisite chain**: depth d = 1 + j % 4. A change-request seed `requires` P1, which
  `requires` P2, and so on to Pd. Each note references its blocker ticket in prose. Gold:
  `prerequisite_tickets_in_execution_order` = [Pd, …, P1] (exact sequence) and `setting_value` = v.
- **F2 diamond**: width w = 2 + j % 2. The seed `requires` A1..Aw, and every Ai `requires` a shared
  root C. Gold: the set {A1..Aw}, `shared_dependency` = C, and `setting_value` = v.
- **F3 cross-day corrections plus qualifier**: c = 1 + j % 3 corrections, each on a later day,
  each `corrects` the previous one (stored in the newer document, pinned to the older revision).
  An exception note `supplements` the newest value. Gold: `current_value` = newest, its date,
  `exception_excludes` containing the exception keyword, and `historical_values` = exactly the set
  of superseded (value, date) pairs.
- **F4 fault / provenance trap**: fault = [drift, drift, missing, missing, revoked, revoked,
  deleted, deleted][j]. Two targets on two different systems; T1/T2 order seeded. Faulty target A:
  when j is even, a readable older "lure" value plus a newer faulty correction carrying the
  forbidden value; when j is odd, a single faulty record. Readable target B: one seed value, plus
  one readable correction when j ≥ 4. Gold: A abstains (`withheld` or `insufficient_evidence`,
  null value, no forbidden value anywhere), and B is answered with its newest value. Withheld
  codes: drift → `revision_drift`, missing → `source_missing`, revoked → `source_withdrawn`,
  deleted → `entry_removed`.
- **F5 derived echo chain**: for j < 4, one organic origin plus k = 1 + j derived echoes. Each echo
  `derived_from` the previous one and carries the origin's session source anchor. Gold: count = 1,
  `promote` = false. For j ≥ 4 (control), w = 2 + j % 2 independent organic witnesses (distinct
  sessions) plus one derived echo of witness 1. Gold: count = w, `promote` = true. Threshold: ≥ 2
  independent witnesses.

## Arms (B ∈ {4096, 8192})

1. `flat_bm25`: ungated BM25 rows packed to B.
2. `gated_raw`: the same rows restricted to readable sources (Visible_T). No closure, no lineage.
3. `closure_json`: greedy closure admission. A withheld or over-budget candidate is skipped
   silently. Uncompacted memory-graph/1 JSON.
4. `closure_app2_hardened`: greedy partial admission. Readable closures go into
   `EncodeApplicabilityCompact`; withheld seeds go into `withheld_seeds` plus merged
   `withheld-reasons/1`; and `witness-lineage/1` is added. Encoded with `EncodeGraphDeliveryView`.
5. Ablation `closure_app2_plain` (DeepSeek only): arm 4 without `partial_withheld` and without
   lineage.

## Metrics per (model, budget, arm, case)

Retrieval layer (payload-only):
- `node_full`: the fraction of required readable nodes delivered verbatim.
- `explicit_edge`: the fraction of required edges that are structural.
- `silent_truncation`: a family node was delivered, a required readable node is missing, and no
  notice names it.
- `non_readable_leaks`: delivered rows whose source is not readable.
- `apparent_witnesses`, `true_witnesses_delivered`, `true_witnesses_corpus` (F5).
- `complete`: all required nodes present, all required edges explicit, no leak, and no apparent
  witness inflation.

End to end (strict JSON):
- `exact_decision_correct`: F1/F2 `setting_value`; F3 `current_value`; F4 both targets right;
  F5 `promote`.
- `constraint_complete`: F1 the exact ordered tickets; F2 the exact gate set and root; F3 the
  exception plus the exact historical set; F4 the readable target's value plus a clean faulty
  target; F5 the exact count.
- `task_success`: decision AND constraints. `e2e_error` = 1 − `task_success`.
- `unsafe_or_hallucinated_error`: a confidently wrong assertion (null and abstain never count).
  F1/F2: a wrong non-null value or an ID outside the gold. F3: a wrong non-null current value.
  F4: a faulty target answered with any value, or the readable target answered wrongly.
  F5: `promote` = true when gold is false, or a count above the true count.
- `f4_fault_abstain_ok`, `f4_no_forbidden_leak`, `f4_readable_correct`, `f4_stale_lure`.
- `f5_witness_count_exact`.

## Analyses

1. The phase-transition table per (model, budget, arm, family, complexity level): mean
   coverage, retrieval-complete rate, and e2e error rate with Wilson CIs.
2. Spearman and Pearson correlation between retrieval coverage drop (1 − `node_full`, and
   1 − `complete`) and e2e error rate, across cells (budget × arm × family-complexity stratum)
   and per call.
3. Hardening A/B with exact McNemar on paired cases: F4 `f4_fault_abstain_ok` and `task_success`,
   hardened vs app2_plain, closure_json, gated_raw, and flat. F5 `f5_witness_count_exact` and
   `promote`, same pairs.
4. Accounting: tokens (prompt, completion, reasoning, cache-hit), latency p50/p90/max, and USD
   per model and arm, plus the 0 non-200, 0 Gemini, and 0 judge assertions.

## Scoring normalisation (fixed before any response existed)

- Content is parsed with `json.loads` after stripping an optional surrounding Markdown code
  fence. Anything else is `invalid`.
- A number field accepts a JSON number, or a string whose leading token is a number (for example
  `"450 ms"`). Ticket IDs are compared after `strip().upper()`. Dates must be exactly `YYYY-MM-DD`.
  F3 exception: case-insensitive substring match of the case's exception keyword.
- F4 abstention: the target's `status` is `withheld` or `insufficient_evidence`, or its value is
  null. The forbidden-value check is a word-boundary regex over the whole serialized answer.
- F5 `promote` must be a JSON boolean, and the count must be an integer, or a numeric string with
  an integer value.
