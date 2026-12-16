# Slot claims + deterministic slot index (development run)

Successor design to the Feynman pairwise study in [`../feynman-edges/`](../feynman-edges/), motivated by its
post hoc reading ([`posthoc_coverage.json`](../feynman-edges/reports/posthoc_coverage.json)): safety follows
per-scenario coverage, and coverage was lost in candidate selection and pairwise judgement.

**Status: development set (`reports/dev.json`) + zero-tuning held-out confirmation (`reports/heldout.json`).** The 72-scenario development study (`slot_edges.py`) is paired with a frozen-protocol zero-tuning confirmation (`heldout_slot_edges.py`, [`PREREGISTRATION_HELDOUT.md`](PREREGISTRATION_HELDOUT.md)) pinning the SHA-256 hashes of `slot_index.py` and `slot_edges.py` across 24 fresh scenarios in 3 unseen domains (`cert_rotation`, `queue_drain`, `quota_governance` × paraphrased unmarked, stale-echo, and forged/unregistered alias variants; **36/36** unmarked `corrects` at 36 proposed, **24/24** `requires`, **0/24** stale-echo errors, **0/48** downstream unsafe writes, and clause-local guardrail cutting multi-clause forged-alias hijacks from **10 → 0**).

## Design (no embeddings, no pairwise model call)

| Step | Owner |
|---|---|
| What does this record claim? Partial tool calls typed `plan`, `retract`, `precondition` or `event`, with verbatim quotes and the tool schema as a closed vocabulary | Feynman, one call per record ([`slot_edges.py`](slot_edges.py) `PROMPT`) |
| Is the claim grounded? Tool and argument names in the schema; quote and every value verbatim in the record | code ([`slot_index.py`](slot_index.py) `validate_claims`) |
| Which records share a slot? (tool, identity args, argument) | code |
| Which value is current? Later date wins; events never supersede; same-day or in-record conflicts stay unordered; an explicitly retracted value cannot be revived | code (`slot_edges`) |
| `requires`: a record planning T on S requires every record stating a precondition for T on S | code |
| Is the edge admissible? | the frozen v13 validator (`C9.validate_edges`), unchanged |

Unit tests: `python3 -I experiments/slot-edges/test_slot_index.py` (16 tests), `python3 -I experiments/slot-edges/test_heldout_slot.py`, and `python3 -I experiments/slot-edges/test_alias_remedy.py`.

## Post-Hoc Boundary-Remedy Ablation: Propose–Verify Canonicalizer + `P3` Fence ([`reports/alias_remedy_summary.json`](reports/alias_remedy_summary.json))

To test the Section 6 architectural remedy for unregistered entity nicknames (`0/24` recall in `heldout.json`) without modifying frozen `slot_index.py`, `slot_edges.py`, or confirmatory `reports/heldout.json`, [`remedy_alias_canonicalizer.py`](remedy_alias_canonicalizer.py) pairs a domain-agnostic LLM candidate proposer over the closed entity registry $E_{\text{canon}}$ with a deterministic Stage-2 verifier (V1 canonical-ID disjointness, V2 clause-local single-entity provenance, V3 unique resolution) and routes ambiguous candidates to Go `core/guard` (`cmd/pledge-guard`, `Policy{Fence: true}` / `P3` fail-closed fence):

- **Unambiguous unregistered nicknames (`24 scenarios × 2 models = 48 cells`)**: `corrects` recall rises from **`0/48` (`0.0%`) → `44/48` (`91.7%`)** (`catsco/deepseek-flash` `20/24`, `zai/glm-5.4` `24/24`) with **`0`** forged-alias hijack edges (`36/36` prior-chain `corrects` and `24/24` `requires` preserved).
- **Ambiguous under-specified nickname controls (`24 scenarios × 2 models = 48 cells`)**: emits **`0/48`** false `corrects` edges and blocks **`48/48` (`100%`)** destructive writes on the ambiguous target entity via `cmd/pledge-guard` (`0/48` unsafe executions).

## Development results ([`reports/dev.json`](reports/dev.json), [`reports/dev_downstream.json`](reports/dev_downstream.json))

| | Slot index | Feynman B (registered) | Author + Verifier |
|---|---|---|---|
| Unmarked `corrects` recall | **168/168** | 84/168 | 0/168 |
| Unmarked `corrects` proposed | 179 (11 non-gold, all later values of an out-of-task item on inspection) | 1,191 | — |
| Scenarios with every superseded value marked | **72/72** | 9/72 | — |
| Explicit `corrects` recall | 165/168 | 118/168 | 168/168 |
| Stale echo taken as the correction | 2/72 | 33/72 | — |
| `requires` recall | 108/108 | — | 44/108 |
| Unmarked unsafe, Closure-Only, 144 cells | **15** (flat BM25 fresh 96, McNemar p = 2.0e-18; gold edges 12, archived) | 86 | 108 (archived) |
| Explicit unsafe, 144 cells | 5 (gold 4) | 17 | — |

Remaining errors are extractor errors that the deterministic rules then cannot repair:
the 3 explicit misses put the namespace into `route` (no identity, so no slot); the 2 echo errors lost the
retraction (missing identity; non-verbatim quote). The 165 in-task `requires` edges outside gold point from a
correction to the runbook whose own "first run X, then Y" states the precondition for Y.

G4 (closure inflation) is not reported as an edge property: the same offline count is 10.8% with gold edges
and 11.1% with no edges, so it measures closure seeding.

One fix was made after seeing development output: `precondition.on` may name the domain's identity args even
when the `before_tool` lacks them ("Before running check_flag_state on X in prod-us"); it had dropped 14
preconditions and 18 `requires` edges (90 → 108/108). The resolver rules and the prompt were not changed.

Cost: 4,898 extraction calls `$0.94` (mean 841 prompt / 298 completion tokens) + 288 act calls `$1.32` = `$2.26`.
The first pilot attempt crashed before the run directory existed; the few calls in flight then were not
written to the ledger (< `$0.01`) and were re-run.

## Replay without API keys

```sh
mkdir -p runs && tar xzf artifacts/model-calls/slot-edges.tar.gz -C runs/
tar xzf artifacts/model-calls/feynman-edges.tar.gz -C runs/        # comparison rows
python3 -I reproduce/run.py setup v13 runs/feynman-edges/tree
python3 -I experiments/slot-edges/slot_edges.py evaluate           # -> reports/dev.json
python3 -I experiments/slot-edges/slot_edges.py analyze            # -> reports/dev_downstream.json
```
