# PledgeMem

[中文](README.zh-CN.md)

**PledgeMem**: **P**rovenance-**L**inked **E**pistemic **D**ependency **G**raph **E**nforcement
for agent **Mem**ory. Memory gives an agent only what it can still stand behind: a record is
delivered together with everything it depends on, or withheld.

Code and reproduction archive for the paper

> **Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation**
> (manuscript in [`reproduction/paper/`](reproduction/paper/))

Tool-using agents act on memory written in earlier sessions. When a record a task depends on fails
verification, retrieval that filters the invalid record still executes an unsafe write in 43 of 48
fault cells. What must be enforced is the **typed dependency closure of the task**, and where it is
enforced matters:

- **At delivery:** PledgeMem withholds the whole closure before the agent acts, which leaves 9,
  whatever order the calls run in.
- **At the tool boundary:** a deterministic guard that checks the same closure leaves 0 when it can
  vet the whole plan up front, with no loss of task success. When writes are checked one at a time
  it leaves 25, because an intact prerequisite write runs before the blocked one.
- **Both together** are strongest under either execution model (0 and 7).

## Layout

| folder | what it is |
|---|---|
| [`core/`](core/) | The mechanism, as a Go module with no third-party dependencies. `core/knowledge` encodes, delivers and withholds dependency closures (`memory-graph/1`, `applicability/2`/`/3`, `withheld-reasons/1`, `witness-lineage/1`) and holds the `corrects` gate. `core/guard` holds the tool-boundary guards of Tables 1–2. |
| [`pgstore/`](pgstore/) | A PostgreSQL reference store for the storage guarantees: Algorithm 1 (snapshot-atomic closures under budgets), snapshot re-proof, search filtered before `LIMIT`, and the closure-aware gate, with tests and its own leak and latency evaluation. |
| [`reproduction/`](reproduction/) | Everything behind the numbers: the paper (EN/ZH), the 21 suites with frozen fixtures, harnesses, per-prompt logs and analysis files, every model call of the AgentAction-Bench runs, and the scripts that verify, replay and re-run them. |

## Reproduce

Requires Go ≥ 1.25 and Python ≥ 3.10 (standard library only). Steps 1–5 need no API key and make
no network call. Step 6 needs uv and downloads the two public LoCoMo datasets once. Step 7 needs
PostgreSQL. Step 8 needs your own provider keys.

```bash
# 1. Core builds and its tests pass
(cd core && go vet ./... && go test ./...)

# 2. Every headline number in the paper reconciles with the archived artifacts (52 checks)
python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py

# 3. Every archived file matches its recorded provenance (480 files), core/ regenerates the
#    paper's closure contexts byte-for-byte (204 contexts), and the step-by-step guard replay
#    reproduces its committed output; the archived LoCoMo harness matches its manifest, and the
#    paper's LoCoMo table and the LoCoMo-Plus audit rows re-derive from per-question grades
python3 -I reproduction/selfcheck.py

# 4. Re-run every analysis step of v10-v13 (Tables 1-2, 5, 6) on the archived model calls.
#    Every file a step writes must equal the committed one.
python3 -I reproduction/run.py replay
#    ...and a fresh v13 run over HTTP through the archived accounting proxy, with the model
#    router answering from the archive (2,175 calls)
python3 -I reproduction/run.py wire v13

# 5. The Go guards in core/guard make the same decisions as the archived harness on every
#    block-S plan and gold plan (480 cells + 60 plans, 4 guards, 0 mismatches)
python3 -I reproduction/guard_parity.py

# 6. Every LoCoMo grade equals the upstream F1 scorer on the archived answer (3 x 1,986), and
#    every LoCoMo-Plus grade is bound by digest to the answer it judged (640); clones the public
#    datasets at their pinned revisions into runs/locomo-data
uv run reproduction/locomo_rescore.py

# 7. The storage guarantees on PostgreSQL (initdb/pg_ctl on PATH, or PGSTORE_DSN)
(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)

# 8. Run the benchmark live with your own keys (a few calls with --smoke first; see
#    reproduction/gateway/README.md for the config). Compares the fresh analysis with the paper's.
python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json
```

Steps 2–6 write JSON reports (`verification_report.json`, `selfcheck_report.json`,
`replay_report.json`, `guard_parity_report.json`, `locomo_rescore_report.json`). A re-run reproduces each one byte-for-byte.
[`reproduction/README.md`](reproduction/README.md) explains what each level shows.

## What is and is not reproduced here

- **Tables 1–2 and the controlled studies (App. B)** are reproduced from archived model outputs
  (steps 3–5). A live re-run (step 8) calls today's models behind the same aliases. Providers
  update those models, so expect the direction of the results, not identical counts. The original
  v13 run cost about $7.53.
- **The live-store numbers** (64 → 0 leaks over 90 cells, 4.4 ms closures, 16–31 ms search) were
  measured on the CatsLog service, which is not public. `pgstore/` re-implements the algorithm and
  invariants and checks them on its own fixtures (14 → 0 leaks over 34 cells, 4.9 ms P50 for a
  32-node closure). It does not reproduce CatsLog's exact counts.
  [`pgstore/README.md`](pgstore/README.md) lists what is not carried over.
- **LongMemEval and the other conversational QA studies** (`reproduction/p1-live-eval/`) are
  archived with their analyses and checked by step 2. Re-running their harnesses still needs a
  catslog checkout. The held-out 100 LongMemEval study can be re-run; the 52-question diagnostic
  studies cannot, because their question list (`longmemeval/subset.json`) is lost (see
  [`reproduction/README.md`](reproduction/README.md)).

## Provenance

The extracted contents come from the CatsLog service repository (`buildsense-ai/catslog`):

- `core/knowledge` is `internal/knowledge` at catslog `606bd87`. The only edit is the Go import path.
- `reproduction/` is `acceptance-artifacts/{icml-abc,p1-live-eval,arch-hardening/closure-aware-branch}`
  at catslog `443fba3` (main, 2026-11-28), and `docs/paper` at catslog `56d3db5` (that commit plus
  the rename of the method from EGM to PledgeMem and a presentation pass; no numbers changed).
  Every file is byte-identical except the verifier's path prefixes. The archived suite documents
  keep the name they were written with (EGM).

[`reproduction/EXTRACTION_MANIFEST.json`](reproduction/EXTRACTION_MANIFEST.json) records the source
path, the source revision, and both SHA-256 hashes for every extracted file, and `selfcheck.py`
checks it.

Written for this repository, and not extracted: `core/guard`, `core/cmd/pledge-guard`,
`pgstore/`, `reproduction/run.py`, `reproduction/guard_parity.py`, `reproduction/gateway/`, and
`reproduction/model-calls/` (the uncommitted run state of v10–v13, packed from the original
working directories by `reproduction/tools/pack_model_calls.py`).

## License

[Apache License 2.0](LICENSE).
