# P1 Selective Branch live run: failure modes (written before the driver and before any live call)

Pre-registration: `pareto-audit/P1-SELECTIVE-BRANCH-SPEC.md` and `pareto-audit/p1_fresh_slice_n100.json`
were committed at `31d8f11` (2026-11-23T01:10:34Z) before this file was written. The analysis plan and
the readiness criteria are spec §5 verbatim. This file only adds guards for the run mechanics.

Arms (exactly two live arms): `flat_rag` and `pledgemem_branch_only` (Always-On Branch).
Selective-R1 is derived offline and makes zero calls. Judge: 3-pass `openrouter/qwen/qwen4-max`.
No Gemini. No other arm.

| # | Failure mode | Guard |
|---|---|---|
| R1 | Pinned code drifts (answer, grade, Branch, strip, flat_rag) | sha256 of `answer.py grade.py common.py dual_branch.py dual_v2.py dual_v2p.py systems.py proxy.py branch_strip.py data/evaluate_qa.py` asserted against the G2 table / git HEAD before the run and again at analysis time. The modules are imported unmodified. The driver only passes paths |
| R2 | Writing into frozen `longmemeval/` trees or the committed slice | `LME_WORK` = `p1-selective-branch/work` (asserted). Case shards go to `work/cases/`, and `common.CASES_DIR` is rebound in-process, so no file is written under `longmemeval/`. Bytecode writing is off. The slice is read-only and hash-checked (`b5b57bc7…`) |
| R3 | Branch-only diverges from the spec definition | non-empty placeholder Diary file (`branch_stage.py` method), so `branch_cap = BRANCH_BUDGET = 9,216 B`. Then pinned `dual_v2.build_context`, then `dual_v2p.build_context`, then `branch_strip.build` (strip + verbatim re-verification asserts). No pledgemem_graph index, no pledgemem-arm, no Postgres |
| R4 | Hollow contexts from silently-caught model failures (facet_plan / branch_select exceptions are caught inside the pinned code) | after each Branch build, the final ledger status of every `(system, qid, stage)` must be 200. Otherwise the qid's Branch artifacts are moved to `work/quarantine/` with a cut timestamp, and the qid is recomputed (≤ 3 attempts). Discarded-attempt tokens are reported separately and not counted as deployable |
| R5 | Answer call failed but an answer file was written (`answer.py` records `error`) | an answer file with `error` or parse failure caused by a non-200 is quarantined and re-answered. Only the last 200 answer per `(system, qid)` counts as deployable |
| R6 | Judge failure (OpenRouter 402 in-flight cap or 429) leaves a grade missing | the missing grade files are recomputed in rounds. The final judge ledger has 0 non-200 per `(qid, stage)` |
| R7 | Billing/auth outage (402/401/403 from DeepSeek or embeddings) | the driver halts at the first 401/402/403 on a non-judge model. Affected artifacts are quarantined before resuming |
| R8 | Smoke/health calls mixed into arm cost | smoke rows use `system=smoke`. They count in the total actual spend and in no arm |
| R9 | First live call before the pre-registration commit | analysis asserts `min(ledger ts) > commit time of 31d8f11` for both ledgers |
| R10 | Trigger re-implemented or edited | Selective uses `TEMPORAL_AGG` and `RULE_SPEC` imported from the committed `pareto-audit/pareto_audit.py` (blob equal to `31d8f11`) with `rule_spec_sha256 == 04f64ee1…` asserted. It is applied to the question text only |
| R11 | Selective cost/latency invented | per question, Selective takes the measured tokens, latency and correctness of `flat_rag` (not fired) or `pledgemem_branch_only` (fired). Write-time = both arms' indexes (spec §4) |
| R12 | Overload | ≤ 8 context workers, ≤ 8 answer workers, 6 judge workers. Thread caps = 1 |
| R13 | Readiness criteria edited post hoc | spec §5(4) (a)(b)(c) evaluated verbatim, with pass/fail reported whatever the outcome |
| R14 | USD understated | total actual spend = every row of both ledgers, including failed, discarded and smoke rows. Provider-reported `usage.cost` is used where present. DeepSeek (no cost field) is priced from the spec's price snapshot with prompt tokens at full input price |
