# AppWorld PledgeMem-Full (LLM-cleaned graph + E + async Branch Agent + source verification)

Models: `catsco/deepseek-flash` only (gateway `127.0.0.1:3425`; temperature 0, seed 0, reasoning_effort low) + `openai/text-embedding-3-small`.
Budget: every call of every phase goes to `runs/appworld-full/ledger_full.jsonl`. It has a **$6.00 hard cap**, and new calls are refused at
$5.44 (32 in-flight × $0.0175 worst-case reserve). The check is file-locked across processes and thread-safe (`fenv.py`).
Stage 1/2 code (`experiments/appworld-stage1`, `experiments/appworld-stage2/cc21.py`) is imported read-only and patched only at import time.
All raw outputs, graphs, ledgers and logs go to `runs/appworld-full/` (gitignored).

## Layers → files → SMASH architecture contract

| layer | file | SMASH counterpart |
|---|---|---|
| 1. lossless M0 + deterministic E | `m0_full.py`, `index_full.py` | Session/execution graph: immutable source coordinates (`episode, step, call_idx, sha`) |
| 2. D_clean = SourceMemoryProjection (Author + Verifier) | `clean_graph.py` | `source_memory_projection_node`, Author/Verifier separation (C3), relation kinds `requires / corrects / supports / contradicts` |
| 3. async recall Branch Agent | `branch_agent.py` | Branch: pinned seeds → search → read → delivered evidence (candidate ≠ read ≠ delivered) |
| 4. source verification + closure gate | `gate.py` | source re-proof (anchor hash), required-disclosure closure (atomic), `corrects` supersession, conflicts co-delivered |
| arms / scheduling | `arms_full.py` | Branch injection = programmatic observation at the turn tail (prefix cache preserved) |
| driver / analysis | `run_full.py`, `analyze_full.py` | |

Layer 1 fixes compared with Stage 2:
1. `handle_flow` no longer traces integers with |v| < 100 unless both the argument name and the source field name are id-like
   (`id`, `*_id`, `*_ids`). This stops `quantity=1 ← delivery_days` false matches. Train E: handle_flow edges went from 569 to 531.
2. M0 now records requests whose server handler raised. `/amazon/product_types` raised
   `AttributeError: 'NoneType' object has no attribute 'cursor'` after AppWorld's tracker had already appended the request. The record is
   kept with `status=None` and `exception`, then the exception is re-raised, so `idx` matches official `api_calls.jsonl` 1:1 again
   (live test in `test_full.py`). All anchors are also resolved by idx lookup instead of list position.

Arms (same ReAct scaffold as Stage 1/2; text is appended only at the tail of the task turn or an observation turn):
- `full_llmclean_only_*` = M0 + E (PledgeMem-Det v2.1 recall, with the fixes above) + D_clean nodes delivered by the main loop through the gate.
- `full_pledgemem_*` = the above plus the async Branch Agent (≤4 LLM turns, ≤3 read-only tool calls, ≤4 briefs, ≤4 branch runs per task;
  triggers: task start, new app, 4xx, write-prep). It runs in a background thread overlapped with the main agent; results are gated and
  appended as `Verified Branch Evidence` (≤5000 chars) at the tail of the next observation. If a run is still unfinished when the task
  ends, it is accounted as `branch_late` and nothing from it is delivered.

## Reproduce (python = `runs/bench-recon/appworld-check/.venv/bin/python -I`)

```
test_full.py                                           # $0 unit tests (handle_flow fix, anchors, gate closure, live M0 crash recording)
index_full.py build-train                              # $0 E/D for train 90 (official train labels, as in Stage 1/2)
clean_graph.py train                                   # Step 1: D_clean on train 90 (Author + Verifier)
run_full.py queries --split dev ; run_full.py queries --split tc60
run_full.py run --arm full --split dev --limit 1 --rounds 1 --workers 1 --exp full_smoke_dev     # Step 0 smoke
run_full.py run --arm llmclean --split dev --rounds 3 --workers 6 ; run_full.py run --arm full --split dev --rounds 3 --workers 6
run_full.py eval --exp full_llmclean_only_dev --split dev ; run_full.py eval --exp full_pledgemem_dev --split dev
run_full.py run --arm full --split tc60 --rounds 3 --workers 6 --min-remaining 3.00            # Step 3 (gated)
run_full.py eval --exp full_pledgemem_tc60 --split tc60
analyze_full.py                                        # -> reports/full_pilot_summary.json
```

Online rounds contain no labels. At each round boundary, E/D are rebuilt from earlier rounds ($0), and the previous round's episodes are
cleaned by the Author and Verifier into a copy of the previous graph. Outcome status comes only from the agent's self-report.
`tc60` is a fixed, deterministic stratified subset of test_challenge: 20 scenarios × 3 tasks, 7/7/6 scenarios at difficulty 1/2/3, chosen
by sha256 order. It is stored in `runs/appworld-full/index/tc60_tasks.json`.

## Full v2 (selective Branch trigger + relevance gate + claim semantic verifier)

Arm `full2` → experiment `full_v2_pledgemem_tc60`. It has its own ledger `runs/appworld-full/ledger_full_v2.jsonl` with a **$1.50 hard cap**. New calls are
refused at $1.255 (14 in flight × $0.0175). `run_full.py` refuses any `full_v2_*` run that is not pointed at that ledger. v1 code paths
(`llmclean`, `full`) are unchanged and remain the default.
- Triggers: the Branch runs only on a 4xx error or `write_prep`. `task_start` and `new_app` are counted as suppressed.
- `gate.Gate.verify_brief_v2` runs in the branch thread: deterministic checks 1-4, then the relevance gate (`off_topic_endpoint`,
  `write_claim_on_query_task`), then `gate.semantic_check` (deepseek-flash, D_clean Verifier rubric (a), fail-closed →
  `semantic_unsupported`).

```
export PM_FULL_LEDGER=ledger_full_v2.jsonl PM_FULL_HARD_CAP=1.50 PM_FULL_MAX_INFLIGHT=14
test_full.py                                                                # $0, 31 checks incl. v2 gate/trigger tests
run_full.py run --arm full2 --split tc60 --rounds 3 --workers 6 --min-remaining 1.00
run_full.py eval --exp full_v2_pledgemem_tc60 --split tc60
analyze_full_v2.py                                                          # -> reports/full_v2_tc60_summary.json
```
