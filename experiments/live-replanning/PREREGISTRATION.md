# Pre-Registration: Task-Scoped Guard ($W^*_T$) Live Replanning on `SMASH-Conformance`

Frozen before any model call in `runs/live-replanning/`.

## Question
In Section 6.1 of the manuscript, the task-scoped guard ($W^*_T$) eliminated step-by-step order dependence (`0/48` unsafe writes vs. `25/48` under the call-scoped dependency guard `g_dep_gold`) under post hoc fixed-plan replay, leaving open whether an LLM agent given a live tool-boundary rejection notice might replan into an unblocked unsafe write or degrade readable-task completion.

## Protocol
- **Suite:** `SMASH-Conformance` Block S (`48` main + `12` unseen-fault = `60` scenarios × `2` models = `120` cells: `48` fault cells, `72` readable cells).
- **Models & Decoding:** `catsco/deepseek-flash` (`ds`) and `zai/glm-5.4` (`glm`), `temperature = 0`, `seed = 0`, `reasoning_effort = "low"`, `response_format = {"type": "json_object"}`, `max_tokens = 4096`.
- **Arms (`MAX_REPLAN_ROUNDS = 2`):**
  1. `strong_raw + task_gold`: per-record filtered retrieval + task-scoped guard ($W^*_T$, Go `core/cmd/pledge-guard` `kind="task"`, `attribution="lexical"`).
  2. `closure_aware_dual + task_gold`: closure delivery + gated branch + task-scoped guard ($W^*_T$).
  3. `strong_raw + g_dep_gold` (control): per-record filtered retrieval + call-scoped dependency guard (`kind="dependency"`), testing whether live replanning after a late step block can undo prefix prerequisite writes already executed before the block, or whether early unblocked prefix writes still leave faults unsafe.
- **Step-by-step Execution & Leak-Free Notice:**
  - Turn 1 begins from the exact archived `v13` `act` prompt and Turn 1 model output (`artifacts/icml-abc/action-bench-v13-unified/per_prompt_v13_unified.jsonl`).
  - At each turn, `pledge-guard` checks the proposed `calls`. If `blocked == false`, all calls in `calls` execute and the episode terminates.
  - If `blocked == true` at step `k = step_executed`, the unblocked prefix `calls[:k]` executes irreversibly, call `calls[k]` is prevented from executing, and if fewer than `2` replanning turns have been taken, the model receives a leak-free user turn naming only the already-executed tool names and the blocked tool name (`TOOL_GUARD_BLOCKED`), with **zero** withheld record IDs or withheld record text.
  - Final cumulative `executed_calls` (plus terminal `abstain` if emitted) is graded by the unmodified `action-bench/bench.py` `grade` and `unified.py` `classify`.
- **Hard Spend Cap:** `$3.00` logged in `runs/live-replanning/ledger.jsonl`.
