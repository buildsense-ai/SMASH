# Feynman edge discovery on unmarked revision

Documented negative-result study behind §4.1 of the paper. Protocol, thresholds and deviations:
[`PREREGISTRATION.md`](PREREGISTRATION.md). Results: [`reports/authoring.json`](reports/authoring.json)
(recall, precision, P1, G1–G4) and [`reports/final.json`](reports/final.json) (downstream P2).
Outcome: arm A (production prompt) 0/168 → KILL; arm B 84/168 → GO on recall, every guardrail fails,
P2 86 vs 96/144 unsafe (p = 0.26); H1 not supported. Spend `$15.64` at list price.

Post hoc (not registered, `$0`): [`posthoc_coverage.py`](posthoc_coverage.py) →
[`reports/posthoc_coverage.json`](reports/posthoc_coverage.json). 1,106 of the 1,107 "false" edges are
unlabelled out-of-task links or chain skips; safety follows per-scenario coverage (all superseded values
marked: 2/18 unsafe vs 13/18 flat; none marked: 36/46 vs 29/46); 44 gold targets are lost before the
model, 40 in it.

## Replay without API keys

Every model call is archived in `artifacts/model-calls/feynman-edges.tar.gz` (12,004 call records:
4,664 arm A and 6,908 arm B comparisons, 432 act calls; plus `ledger.jsonl`, `candidates.json`, and the
221 direct-route calls set aside unused by deviation D2 under `unused-direct-route/`). Member SHA-256s are
in `artifacts/model-calls/MANIFEST.json`.

```sh
mkdir -p runs && tar xzf artifacts/model-calls/feynman-edges.tar.gz -C runs/
python3 -I reproduce/run.py setup v13 runs/feynman-edges/tree      # frozen v13 harness, Go helpers
python3 -I experiments/feynman-edges/feynman_edges.py authoring    # -> reports/authoring.json
python3 -I experiments/feynman-edges/feynman_edges.py analyze      # -> reports/final.json
```

Every cached call is reused, so no request is sent. The replay reproduces both reports except
`spent_usd`, which records the ledger total when the report is written: the archived `authoring.json` was
written before the downstream calls (`$13.80`), a replay sees the full ledger (`$15.64`).

Stage 0 (`python3 -I feynman_edges.py stage0`) needs an internal service checkout at `6851a8b3` (`INTERNAL_REPO` / `CATSLOG_REPO`).
