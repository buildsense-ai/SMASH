# SMASH-CL on CL-Bench — Protocol & Compliance

## 1. Environment & Gateway Invariants

- **Model**: `catsco/deepseek-flash` routed identically for `stateless`, `icl` (`provider_mode=litellm_chat`), and `smash_cl` via local OpenAI-compatible gateway `http://127.0.0.1:3425/v1` (`Bearer magpie`).
- **Allowlist**: `smash_cl_guard.py::assert_model_allowed` enforces `{"catsco/deepseek-flash", "zai/glm-5.3-flash", "zai/glm-5.4"}` before every `litellm.completion` call (parent and all spawned workers via `sitecustomize.py`).
- **Zero External Embeddings**: Retrieval uses SQLite FTS5 (`porter unicode61`) + entity-key canonicalization + hypergraph closure only.
- **Empty-Content Resilience**: `guarded_completion` inspects `choices[0].message` and retries empty-content / empty-tool-call responses internally (bumping `max_tokens` to 24,576–32,768 and setting `temperature=0.2`), logging `call_empty` events to `ledger.jsonl`.
- **Spend & Pricing**: `catsco/deepseek-flash` logged at `$0.15/1M` uncached input, `$0.003/1M` cached input, `$0.60/1M` output.

## 2. Zero Domain Prompts & Leak-Free Git Stripping

- **Universal Engine**: `smash_cl.py` and `SmashCLSystem` use one identical system prompt, consolidator prompt, and closure algorithm across all 6 environments. Enforced by `TestZeroDomainLeakage`.
- **Git History Stripping (`codebase_adaptation`)**: `clbench_leakfree.py` hooks `CodebaseAdaptationTask._initialize_generic_pr_workspace` for both `icl` and `smash_cl`, detaching `HEAD` at `base_commit`, deleting all refs/tags/reflogs/commit-graphs, running `git gc --prune=now`, and failing closed unless `refs=0 extra=0 orphan_commits=0` (`LEAKFREE_OK`). Evaluation containers remain untouched.
- **Dataset-Order Residual (Upstream)**: `jd__tenacity-614`'s `base_commit` is upstream PR #615's merged fix (present in the base commit itself, not strippable from git history). Both `icl` and `smash_cl` experience the identical upstream dataset.

## 3. Official Metrics & Protocol Accounting

Formulas matching `continual-learning-bench` leaderboard:
- `reference_reward(task) = r_max * n_instances`
- `normalized_gain = (mean_total_reward - own_stateless_baseline_total) / (reference_reward - own_stateless_baseline_total)`
- `normalized_reward = (mean_total_reward - g54_stateless_baseline_total) / (reference_reward - g54_stateless_baseline_total)`
- `agg_reward` / `agg_gain` = unweighted macro-mean over the 6 environments.

Official `r_max` and `g54_stateless_baseline_total` constants:
- `blind_spectrum_monitoring`: `r_max=1.0`, `n=90`, `g54=19.761`
- `codebase_adaptation`: `r_max=1.0`, `n=19`, `g54=9.45`
- `cohort_studies`: `r_max=0.162202`, `n=20`, `g54=-0.097713`
- `database_exploration`: `r_max=1.0`, `n=40`, `g54=5.5333333`
- `exploitable_poker`: `r_max=9.4875`, `n=120`, `g54=133.6`
- `sales_prediction`: `r_max=1.0`, `n=12`, `g54=5.5973`

**Run Count Note**: Each environment was evaluated with `--runs 1` (1 full sequential rollout across all instances + full paired per-instance stateless baseline across all 301 instances) for both `icl` and `smash_cl` on `catsco/deepseek-flash` (whereas official leaderboard entries average 5 runs). All artifacts live under `runs/cl-bench-hypergraph/`.

## 4. Reflection Gating & Adaptive Batch Consolidation

- Reflection runs ONLY when `instance_complete and next_query is not None` (`0` wasted consolidation calls on stateless baseline workers or terminal episodes).
- Short episodes (`<= 2` turns and no generic error) batch up to `3` episodes per consolidation call; multi-turn or error episodes consolidate immediately.
- Consolidator outputs strict Pydantic `HGUpdate` (`nodes`, `edges`) verified against $\mathcal{M}_0$ turn indices and transcript quotes, and receives the top-45 relevance-sorted active frontier nodes so `corrects` edges fire across long trajectories.
