# Pi memory comparison lab

## PledgeMem finite-bound benchmarks

Set `PLEDGEMEM_PG_TEST_DSN` to a UTF-8 test database. Run `python3 lab/finite_bounds.py ../pledgemem ../benchmark-runs/finite-bounds-01` with a new output directory. `events.jsonl` contains the matched-budget graph reads and execution record boundary results.

## Run the upstream Pi coding agent

Run the commands from the repository root. Choose a provider and model configured for your Pi installation.

```sh
pnpm --package=@earendil-works/pi-coding-agent@latest --package=@obelisk-apps/cli@0.3.2 dlx python3 \
  lab/agent_bench.py \
  --provider magpie --model opencode-go/deepseek-v4.1-flash \
  --artifacts /tmp/pi-native-run --json /tmp/pi-memory-benchmark.json
```

Each question starts four main Pi sessions with the same model, system prompt, question and current records. Plain Pi starts a new session. Diary-only reads the latest entry for each subject, field and condition. The two-layer configuration also has an independent Memory Branch. The Obelisk configuration indexes native Pi messages with the official CLI and retrieves them through `--build` and `--search`.

In the synthetic benchmark, the main agent can delegate after reading the Diary. The Branch receives the question and revision references from those reads. It can search historical revisions and open pinned sources. The runner accepts a cited field only when the Branch actually read it. Each main session has a 720-byte history budget. The two-layer configuration can make one Branch call with a separate 1,440-byte internal record budget. The report records main-session token usage in `mainTokens` and combined usage in `tokens`. Elapsed time includes the Branch call.

The runner checks the CLI version against its registry tag and reads answers, model identifiers, tool arguments, results and usage from Pi JSON events. For a pinned run, change both the Pi package and `--version` to `1.5.2`. The artifact directory must be new. It receives the native corpus, `graph.json` and the individual sessions. The recorded run includes session IDs, hook handoffs and answers. [Native session report](pi-native-results.json)

Verify the local run and inspect earlier comparisons:

```sh
python3 lab/verify_dual.py /tmp/pi-memory-benchmark.json /tmp/pi-native-run
python3 lab/verify_dual.py lab/pi-dual-results.json
```

[Earlier two-layer traces](pi-dual-results.json) · [Official Obelisk comparison](pi-1.5.2-obelisk-0.3.2.json) · [Local FTS5 comparison](pi-1.5.2-results.json)

## LoCoMo and LoCoMo-Plus pilot

The pilot uses Pi 1.5.2, Obelisk 0.3.2 and the first LoCoMo conversation (`conv-26`, 19 sessions and 419 utterances). It runs the first question in each of five QA categories and the first cue in each of four Cognitive relation types. Each cue has a separate history with its original time gap. All four configurations receive the same current query. Plain Pi starts a fresh session. Source messages retain speaker names and available image captions. The adapter maps the two speakers to Pi user and assistant roles. It measures answer latency after publication and records build times separately. [Pilot answers, evidence, judge reasons and timings](locomo-pilot.json)

The original uses the upstream category-specific F1 and adversarial abstention rules. The adversarial prompt uses free-form abstention. The Plus score uses the published Cognitive prompt and its binary labels. This run used Llama 3.1 70B Instruct via OpenRouter because the example GPT-4o-mini endpoint returned a regional availability error. Protocol failures receive zero. The evidence audit matches source message IDs delivered to the main Pi and can include partial text from the matched message.

To reproduce, use Python with `numpy`, `regex`, `nltk==3.8.1` and `openai`. Configure Pi with the provider and model used for the run, make the pinned Pi and Obelisk executables available on PATH, and configure OpenRouter credentials for grading. Run from the repository root.

```sh
work=$(mktemp -d)
git clone https://github.com/snap-research/locomo.git "$work/original"
git -C "$work/original" checkout 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376
git clone https://github.com/xjtuleeyf/Locomo-Plus.git "$work/plus"
git -C "$work/plus" checkout 059f4e3d38f7f1f96765e8e2cb7de3097551bffb
python3 lab/locomo_bench.py --original "$work/original" --plus "$work/plus" --work "$work/run" \
  --pi pi --obelisk obelisk --provider magpie --model opencode-go/deepseek-v4.1-flash
python3 lab/locomo_grade.py --original "$work/original" --plus "$work/plus" --work "$work/run" --output "$work/report.json"
```

### Five-arm comparison with the native PowerContext Pi plugin

`locomo_pi_powercontext.py` adds `pi_powercontext` to a prepared LoCoMo-Plus run. It loads the upstream Pi extension at PowerContext revision `b64ee80b6ceca93b4dc832211ce3a615518e6688`. Before each answer, the extension requests prepared context for the case's scope. Pi also has access to `pc_search`. Automatic capture of benchmark questions is disabled. Each answer records the Server response and any search calls. Incomplete ingestion is reported separately.

The commands below reuse a matched `powercontext-ds/run` ingestion and the four frozen Pi arms. Use the same embedding encoder and environment that created the donor database. The tested fixture uses the local 512-dimensional Apple English encoder. The server requires the PowerContext Server Python dependencies. The pinned Pi package and `typebox` must be resolvable from the upstream extension. Run the server in one shell and the comparison in another.

```sh
PYTHONPATH="$pc_checkout/src" "$pc_python" lab/powercontext_fixture_server.py \
  "$work/powercontext-ds/run" "$work/native-server" --embed "$work/powercontext-ds/embed"
```

```sh
python3 lab/locomo_pi_powercontext.py "$work" "$pc_checkout" "$work/native-server" "$work/native-plugin"
python3 lab/locomo_ds_grade.py "$work" --reuse-grades "$work/deepseek-cognitive" \
  --extra-predictions "$work/native-plugin/predictions" --output "$work/native-plugin/grades"
```

`fiveArmComparison` contains the item IDs, scores and answer counts on the common set. The fixture server serves the upstream HTTP API against a disposable SQLite copy. The native plugin remains in the query path throughout. History coverage comes from the donor inputs, so compare compact and full histories in separate runs.

### Repeat on the frozen history

The contextual recall run starts a Diary read and a single Branch during context preparation. The Branch can search for a speaker's underlying constraint or priority and select earlier disclosures that would change the reply. All four configurations reuse the same prepared histories and current prompts. The report includes fresh predictions and judge verdicts. [Contextual recall results](locomo-contextual.json)

```sh
python3 lab/locomo_replay.py --baseline "$work/run" --work "$work/replay" --pi pi --obelisk obelisk
python3 lab/locomo_grade.py --original "$work/original" --plus "$work/plus" --work "$work/replay" --output "$work/contextual.json"
python3 lab/locomo_selector.py --baseline "$work/run" --pi "$(command -v pi)" --output "$work/selector.json"
```

The selector check reuses the two original candidate lists that contained an annotated cue. It repeats selection after removing the cue to expose competing choices. [Candidate selection results](locomo-selector.json)

### Speaker coverage and Branch recovery

The contextual Branch searches both speakers' source messages and retains their recorded roles. The main Pi can refine its Diary query up to three times using the shared 8 KiB budget. At least 2 KiB of the remaining budget is reserved for follow-up reads when available. The default Branch deadline is 35 seconds. A timed-out or failed Branch returns an empty source list with its status, and the main Pi can answer from its Diary reads. A missing handoff receipt remains a runtime error. The full runner uses a new configuration identity for these changes.

The report records whether all annotated source turns reached the main Pi. A question without annotations receives a null value. A delivered turn may contain a partial excerpt. [Frozen Branch candidate replay](locomo-window-check.json) and [live fallback checks](locomo-recall-check.json).

### Verifying conversational evidence

The Branch returns source indices and verbatim excerpts. The runner validates each excerpt against the opened message. For conversational updates, a second Pi pass checks whether one proposed disclosure supports the specific choice or difficulty in the update. A rejected proposal contributes no Branch record. The main session keeps its Diary and follow-up budget. [Frozen candidate and cue-removal checks](locomo-selector-grounded-15s.json)

The full runner saves candidate evidence, selected evidence, verifier decisions and main-session coverage with each grade. Use `python3 lab/locomo_diagnose.py RUN_DIRECTORY` for a progress snapshot. After all grades are present, `diagnosis.json` records paired Diary and Branch outcomes and example task IDs for each failure pattern. If the judge key reaches its spending limit, predictions continue to disk for later grading with the same judge.

## LongMemEval-S cleaned

The pilot uses the first answerable knowledge-update question for both the full-history evaluation and the timed replay. Download the pinned dataset and scorer. Grading requires the Python `openai` client and configured OpenRouter credentials. [Twenty pilot answers, verdicts and timings](longmemeval-s-pilot.json)

```sh
lab=lab
work=$(mktemp -d)
curl -fL https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json -o "$work/s.json"
curl -fL https://raw.githubusercontent.com/xiaowu0162/LongMemEval/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py -o "$work/evaluate_qa.py"
pnpm --package=@earendil-works/pi-coding-agent@latest --package=@obelisk-apps/cli@0.3.2 dlx python3 "$lab/lme_prepare.py" --data "$work/s.json" --work "$work/prepared" --provider magpie --model opencode-go/deepseek-v4.1-flash
pnpm --package=@earendil-works/pi-coding-agent@latest --package=@obelisk-apps/cli@0.3.2 dlx python3 "$lab/lme_bench.py" --work "$work/prepared" --out "$work/answers"
python3 "$lab/lme_grade.py" --data "$work/s.json" --answers "$work/answers" --scorer "$work/evaluate_qa.py" --output "$work/graded.json"
```

Preparation verifies the dataset SHA-256. By default it selects the first answerable question of the requested type in file order. The memory systems receive dates, roles and message text. Four concurrent Authors extract excerpts. The adapter validates each against the original text and publishes Memory and Diary together. The replay selects frozen versions using measured authoring and indexing times. Independent Pi sessions produce retrieval traces and hypotheses in `answers/`. Grading uses the upstream prompt and affirmative-verdict rule with Llama 3.1 70B Instruct.

### Wait for a new history version

In the pilot, `lme_wait.py` starts with 39 published sessions and appends the 40th native Pi session. It starts one PledgeMem build and one official Obelisk index update. Each memory request waits for the version that includes the new session. The PledgeMem configurations share a publication notification. Plain Pi can answer immediately. The default wait cap is 90 seconds. On expiry the runner records `memory_pending`. The 30-second service target starts at question arrival. Late answers still count toward overall accuracy. [Live-wait report](longmemeval-s-wait.json)

```sh
pnpm --package=@earendil-works/pi-coding-agent@1.5.2 --package=@obelisk-apps/cli@0.3.2 dlx python3 "$lab/lme_wait.py" --work "$work/prepared" --out "$work/wait" --offsets 0 5 --wait-cap 90
python3 "$lab/lme_grade.py" --data "$work/s.json" --answers "$work/wait" --scorer "$work/evaluate_qa.py" --output "$work/wait-graded.json"
```

### Multi-session tasks with five evidence sessions

Rank answerable multi-session questions by the number of distinct annotated evidence sessions, using dataset order to break ties. Take the first two and supply their complete histories. The evaluator uses the annotations for selection and post-run auditing. [Scores, delivered excerpts and wait times](longmemeval-s-multisession.json)

For each ID (`28dc39ac` and `gpt4_7fce9456`), add `--type multi-session --case-id "$id"` to preparation and set `--work "$work/$id/prepared"` for preparation and the live wait. Run the wait with `--out "$work/$id/answers" --offsets 0 --wait-cap 90`. Use that answers directory for grading and write the verdicts to `"$work/$id/graded.json"`. Aggregate the results with the audit command below.

```sh
python3 "$lab/lme_multisession_audit.py" --data "$work/s.json" --root "$work" --output "$work/multi-session.json"
```

For batch reads, set `LAB_BATCH_BRANCH=1` when running `lme_wait.py`. Keep each run in its own output directory. The Branch can open several discovered pins in one call and return multiple verbatim excerpts. Each run rebuilds the last session and calls the model again. [Batch-read report](longmemeval-s-multisession-batch.json)

For automatic handoff, set `LAB_BRANCH_MODE=bounded` and pass `--offsets 0 5`. Both arrivals share one publication per question. The main Pi context hook extracts references from delivered Diary results and starts a Branch. Within 12 KiB, the Branch reads referenced messages, session openings and results from up to four keyword searches. It selects excerpts by index. The report records the handoff as `context_branch`. [Bounded Branch report](longmemeval-s-multisession-bounded.json)

## Offline replay and interactive report

The replay uses fixed queries on synthetic release records. Inspect the three layers and the records each configuration receives. Live Pi reports contain the queries the model actually issued. [Interactive replay](../lab.html)

Use Python 3 with SQLite FTS5 from the repository root.

```sh
python3 lab/run.py \
  --archive /tmp/orchard-v1.sqlite --json /tmp/orchard-replay.json
python3 lab/check.py
```

The first run writes the archive. Later runs open it read-only and verify the corpus. Omitting `--archive` uses an in-memory database. Set `--fixture` to change questions, `--budget` to change the UTF-8 history budget and `--k` to change the retrieval limit. The report includes the full experiment inputs.

## Pi answers with fixed retrieval inputs

Choose a configured model. Four questions across three configurations require twelve calls.

```sh
python3 lab/run.py \
  --pi pi --model provider/model \
  --out /tmp/orchard-pi.html --json /tmp/orchard-pi.json
```

Each answer runs in an independent print-mode process using the same binary, model, instructions and current-session excerpt. Each process receives the question and retrieved records with tools, persistence, extensions and project context disabled. The evaluator holds the reference answers. Select a compatible executable with `--pi /path/to/pi`. The report records the answer, citation, verdict and process time. Failed calls retain a status and are excluded from the graded count.

## Prototype coverage

The synthetic lab uses deterministic projections. Pi SDK `SessionManager` writes and reopens the corpus. Execution links messages and observations through `parentId` and `toolCallId`. Memory binds revisions to the session, entry, content block and digest. Diary points to Memory revisions and delivers both ends of a `corrects` relation. The main agent reads current Diary entries, and its context hook derives handoff pins from the visible tool results. The synthetic fixture exercises successful ledger calls. Full production Diary closure, current visibility checks and local session-neighborhood traversal require separate validation. [PledgeMem ADR 0023](https://github.com/buildsense-ai/pledgemem/blob/main/docs/adr/0023-three-layer-memory-and-recall-layering.md)

Offline scoring checks that both the required source and requested field fit within the record budget. Questions with missing evidence are scored separately. Model scoring also checks the value and citation. For missing evidence it requires `unknown` and a null citation. The four synthetic questions test mechanism behavior. Estimating downstream task performance requires independent questions and repeated runs.
