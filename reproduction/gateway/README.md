# gateway: model router for re-running the suites

[`router.py`](router.py) stands in for the private gateway the original runs used. The archived
harnesses send every model request to the archived accounting proxy
(`p1-live-eval/longmemeval/proxy_hdr.py`) on the suite's registered port. The proxy writes the
spend ledger and forwards to one OpenAI-compatible base URL. The router is that base URL:

```
harness  ->  proxy_hdr.py :<suite port>  ->  router.py :3510  ->  provider APIs
```

Standard library only. It listens on 127.0.0.1 and logs no request or response body.

## Replay (no key, no cost)

```bash
python3 -I reproduction/gateway/router.py --replay reproduction/model-calls/v13-unified.tar.gz
```

It answers from the archived call records, matched on (alias, SHA-256 of the canonical messages).
A prompt that is not in the archive gets HTTP 404. `python3 -I reproduction/run.py wire v13` runs
this end to end. It starts the router and the proxy, runs `unified.py all` and `analyze` over
HTTP, and checks that all 2,175 requests hit the archive and that the analysis equals the
committed one.

## Live (your keys)

1. Copy [`router.example.json`](router.example.json) to `my-router.json`. For each alias, set
   `model` to the provider's ID for the model the alias stood for:

   | alias | model in the paper | used by |
   |---|---|---|
   | `deepseek/deepseek-flash` | DeepSeek-V4.1-Flash | v10, v11, v12, v13 |
   | `zai/glm-5.3` | GLM-5.3 | v10, v11 (registered runs) |
   | `zai/glm-5.4` | GLM-5.4 | v13 (Tables 1–2), v11 replication |

   `drop_params` removes request fields a provider rejects (the suites send `temperature`, `seed`,
   `max_tokens`, `response_format` and `reasoning_effort`). `set_params` adds or overrides
   fields.
2. Export the keys named in `api_key_env` (`DEEPSEEK_API_KEY`, `ZHIPU_API_KEY`).
3. Run the suite:

   ```bash
   python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json --smoke   # a few calls first
   python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json           # the whole suite
   ```

   `live` builds a catslog-shaped tree in `runs/v13` and states the original cost before any call.
   It then starts this router and the archived accounting proxy, runs the suite's steps (for v13:
   `unified.py selfcheck`, `smoke`, `all`, `analyze`), and compares the fresh analysis with the
   committed one. The comparison covers every registered test's counts, its Holm-adjusted p and its
   direction, plus every reading-rule verdict, and is written to `runs/v13/compare_v13.json`.
   Each harness stops at its registered spend guard. Calls are cached in the run directory, so
   running the same command again resumes an interrupted run. `run.py setup` builds the same tree
   and prints the steps for running them by hand.

The original v13 run cost about $7.53 (v10 $2.50, v11 $2.24, v12 $1.48), at the prices the
harnesses register. Your provider bills its own prices. Providers update the models behind an ID,
and the original runs already drifted between days (paper App. B, "Scope Notes on the Earlier
Runs"): 126 identical DeepSeek prompts shared by v10 and v11 got different answers in the two runs.
A live re-run should reproduce the direction of the results, not identical counts.

## Benchmarking another model

Point an alias at any OpenAI-compatible model in `my-router.json`, e.g. `deepseek/deepseek-flash`
→ your model. The suite runs unchanged and labels results with the alias. That is outside the
registered protocol, which allows only the two aliases (v13 `FAILURE-MODES.md`, P6). Report it as
such. The request parameters (`temperature` 0, `seed` 0, `reasoning_effort`, JSON output) stay
the suite's. Use `drop_params` only for fields your provider rejects.

## Trying the live path at no cost

A replay router can stand in for the provider, so `live` runs end to end without a key:

```bash
python3 -I reproduction/gateway/router.py --replay reproduction/model-calls/v13-unified.tar.gz --port 3581 &
# my-router.json: every alias -> {"base_url": "http://127.0.0.1:3581/v1", "model": "<the alias>",
#                                  "api_key_env": "ANY_SET_VARIABLE"}
python3 -I reproduction/run.py live v13 runs/v13-replay --config my-router.json --yes
```

Serve one suite's archive at a time, since suites share prompts. This reproduces v13 and v11
byte-for-byte. v10 matches in every result, but not in the transport diagnostics (5 × 402 and
1 × 429 in the original ledger). v12 cannot be replayed over HTTP: its dual arms sent the same
selection prompt from several arms and got different answers, and a replay cannot tell which arm
is asking.
