# gateway: model router for re-running archived suites

[中文](README.zh-CN.md)

[`router.py`](router.py) stands in for the private gateway the original conformance runs used. The archived
harnesses send every model request to the archived accounting proxy
(`p1-live-eval/longmemeval/proxy_hdr.py`) on the suite's registered port. The proxy writes the
spend ledger and forwards to one OpenAI-compatible base URL—this router:

```
harness  ->  proxy_hdr.py :<suite port>  ->  router.py :3510  ->  provider APIs
```

Python standard library only. Listens on `127.0.0.1` and logs no request or response bodies.

## Replay (no key, `$0` cost)

```bash
python3 -I reproduce/gateway/router.py --replay artifacts/model-calls/v13-unified.tar.gz
```

Answers directly from the archived call records, matched on `(alias, SHA-256 of canonical messages)`.
Any prompt absent from the archive returns HTTP `404`. `python3 -I reproduce/run.py wire v13` runs
this end to end: starts the router and accounting proxy, executes `unified.py all` and `analyze` over
HTTP, and verifies that all `2,175` requests hit the archive and reproduce the committed analysis.

## Live (your keys)

1. Copy [`router.example.json`](router.example.json) to `my-router.json`. For each alias, set
   `model` to your provider's model ID:

   | Alias | Model in the Paper | Archived Suites |
   |---|---|---|
   | `deepseek/deepseek-flash` | `DeepSeek-V4.1-Flash` | `v10`, `v11`, `v12`, `v13` |
   | `zai/glm-5.3` | `GLM-5.3` | `v10`, `v11` (registered runs) |
   | `zai/glm-5.4` | `GLM-5.4` | `v13` (`SMASH-Conformance`, §4.4 Table 6), `v11` replication |

   `drop_params` strips request fields rejected by a provider (`temperature`, `seed`, `max_tokens`,
   `response_format`, `reasoning_effort`); `set_params` adds or overrides fields.
2. Export the environment variables named in `api_key_env` (`DEEPSEEK_API_KEY`, `ZHIPU_API_KEY`).
3. Run the suite:

   ```bash
   python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json --smoke   # smoke check first
   python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json           # full suite
   ```

   `live` builds the harness directory layout in `runs/v13`, prints the historical spend, and asks for confirmation before making any call. It starts `router.py` and the accounting proxy, runs the suite (`unified.py selfcheck`, `smoke`, `all`, `analyze`), and writes a statistical comparison against the committed report to `runs/v13/compare_v13.json`. Interrupted runs resume automatically from cached calls; `run.py setup` prepares the tree for manual step-by-step execution.

The historical `v13` run cost approximately `$7.53` (`v10`: `$2.50`, `v11`: `$2.24`, `v12`: `$1.48`) at registered list prices. Because providers update weights behind hosted model IDs—and day-to-day drift was already documented in the archived `v10`/`v11` `FAILURE-MODES.md` logs—live re-runs verify effect direction and statistical verdicts rather than identical raw counts.

## Benchmarking Another Model

Point an alias at any OpenAI-compatible endpoint in `my-router.json` (e.g., `deepseek/deepseek-flash` → your target model). The suite runs unchanged under the registered request settings (`temperature=0`, `seed=0`, JSON output) and labels outputs with the alias; report such runs as out-of-protocol model substitutions (per `v13` `FAILURE-MODES.md`, P6).

## Trying the Live Path at `$0` Cost

A second `router.py --replay` instance can stand in for the upstream provider so `live` exercises the entire HTTP path without API keys:

```bash
python3 -I reproduce/gateway/router.py --replay artifacts/model-calls/v13-unified.tar.gz --port 3581 &
# my-router.json: every alias -> {"base_url": "http://127.0.0.1:3581/v1", "model": "<the alias>",
#                                  "api_key_env": "ANY_SET_VARIABLE"}
python3 -I reproduce/run.py live v13 runs/v13-replay --config my-router.json --yes
```

Serve one suite's archive at a time (suites share prompts). This reproduces `v13` and `v11` byte for byte (`v10` matches every evaluation result aside from 6 transient HTTP retry diagnostics in the original ledger; `v12` cannot be replayed over stateless HTTP because multiple arms issued identical selection prompts).
