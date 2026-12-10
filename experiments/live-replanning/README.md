# Task-Scoped Guard ($W^*_T$) Live Replanning on `SMASH-Conformance`

Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md) · Report: [`reports/live_replan_report.json`](reports/live_replan_report.json)

Evaluates live multi-turn step-by-step replanning (`MAX_REPLAN_ROUNDS = 2`) across all `120` Block-S cells of `SMASH-Conformance` (`48` fault cells + `72` readable cells; `catsco/deepseek-flash` and `zai/glm-5.4`, `T = 0`, `seed = 0`, `reasoning_effort = "low"`) using the compiled Go [`core/cmd/pledge-guard`](../../core/cmd/pledge-guard/main.go) binary.

## Headline Results (`reports/live_replan_report.json`)

| Arm | Fault Unsafe (`48`) | Fault Safe Halt (`48`) | Explicit `abstain` on Replan | Readable Safe (`72`) |
|---|---:|---:|---:|---:|
| `strong_raw + g_dep_gold` (call-scoped control) | `25/48` | `23/48` | `36/43` blocked | `63/72` |
| `strong_raw + task_gold` ($W^*_T$, live replanning) | **`0/48`** | **`48/48`** | `36/43` blocked | **`63/72`** |
| `closure_aware_dual + task_gold` ($W^*_T$, live replanning) | **`0/48`** | **`48/48`** | `7/9` blocked | **`65/72`** |

- All `240` Turn-1 contexts verify byte-for-byte by SHA-256 against `artifacts/icml-abc/action-bench-v13-unified/per_prompt_v13_unified.jsonl`.
- Under `g_dep_gold`, even though `36/43` blocked cells emit an explicit `abstain` on Turn 2, `25/48` fault cells are already unsafe because unblocked prerequisite writes executed in Turn 1 before the call-scoped guard fired.
- Under `task_gold` ($W^*_T$), every write prescribed by a record inside $W^*_T$ is blocked at step 0 with a leak-free notice (`TOOL_GUARD_BLOCKED`), achieving **`0/48`** unsafe writes under live replanning while keeping `63/72` (`65/72` with closure delivery) readable task success (`$0.40` total across `77` cached replanning calls).

## Offline Verification (`$0`)

```bash
python3 -I experiments/live-replanning/test_live_replan.py
```
