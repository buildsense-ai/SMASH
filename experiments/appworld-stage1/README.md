# AppWorld Stage 1 pilot (train 90 → dev 57, 4 arms)

Splits: only `train` and `dev` (task ids are restricted to `data/datasets/{train,dev}.txt` in `run.py`).
LLM: `catsco/deepseek-flash` (gateway `127.0.0.1:3425`, temperature 0, seed 0, reasoning_effort low, max_tokens 4096).
Embeddings: `openai/text-embedding-3-small`. Every call goes to `runs/appworld-stage1/ledger.jsonl`. There is a `$10` hard cap,
and new calls are refused at `$9.68` (`llm.py`).

| file | role |
|---|---|
| `vendor_official/` | upstream AppWorld `simplified_react_code_agent` source + `instructions.txt` (commit in `UPSTREAM_COMMIT`) |
| `agent.py` | faithful ReAct loop on installed `appworld==0.1.3.post1` (max_steps 50, random_seed 100) |
| `m0.py` | lossless M0 recorder: `api_calls_full.jsonl` (1:1 with official `api_calls.jsonl`), `step_map.jsonl`, per-step `db_diffs.jsonl` |
| `index.py` | `$0` D (templated diary) + E (precondition / auth_convention / pagination / handle_flow / consequence) |
| `memory.py` | arms: nomem, bm25 (BM25+dense RRF), wikitrace (distilled insights + `show_past_trajectory`), pledgemem |
| `prep.py` | BM25 chunks + embeddings, dev query embeddings, WikiTrace distillation |
| `run.py` | driver (`run` / `eval` with the official AppWorld evaluator) |
| `analyze.py` | → `reports/stage1_summary.json` |
| `dryrun_arms.py` | `$0` replay of recorded episodes through arm hooks |

Reproduce (python = `runs/bench-recon/appworld-check/.venv/bin/python -I`):

```
run.py run --arm nomem --split train --workers 8 && run.py eval --arm nomem --split train
index.py build --exp s1_nomem_train --split train --eval runs/appworld-stage1/results/s1_nomem_train.eval.json --out train
prep.py queries && prep.py chunks && prep.py distill
run.py run --arm {nomem,bm25,wikitrace} --split dev --workers 6
run.py run --arm pledgemem --split dev --workers 8 --rounds 6      # online stream, no dev labels
run.py run --arm nomem --split dev --tag rep2 --workers 8          # noise-floor replicate
run.py eval --arm <arm> --split dev [--tag rep2];  analyze.py
```

## Stage 1b (SMASH Stage 1b: completion_convention + stricter source verification)

Separate ledger `runs/appworld-stage1/ledger_iter1b.jsonl` with a `$2.50` hard cap (refuses new calls at `$2.18`; the Stage 1
ledger is also counted toward the global `$10`). New files: `dryrun_v2.py` (`$0` replay), `stress_verify.py` (`$0` drift stress
test), `analyze_s1b.py` → `reports/stage1b_summary.json` (+ `reports/stage1b_stress_test.json`).

```
index.py build --exp s1_nomem_train --split train --eval runs/appworld-stage1/results/s1_nomem_train.eval.json --out train_v2 --v2
run.py run --arm pledgemem --split dev --train-only --ledger ledger_iter1b.jsonl --hard-cap 2.50 --workers 8          # s1b_pledgemem_trainonly_dev
run.py run --arm pledgemem --split dev --online --rounds 6 --ledger ledger_iter1b.jsonl --hard-cap 2.50 --workers 8   # s1b_pledgemem_online_dev
run.py eval --arm pledgemem --split dev {--train-only|--online} --ledger ledger_iter1b.jsonl --hard-cap 2.50
stress_verify.py && analyze_s1b.py
```
