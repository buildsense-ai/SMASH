# PledgeMem

[中文](README.zh-CN.md)

**PledgeMem**: **P**rovenance-**L**inked **E**pistemic **D**ependency **G**raph **E**nforcement
for agent **Mem**ory. Memory gives an agent only what it can still stand behind: a record is
delivered together with everything it depends on, or withheld.

Code and reproduction archive for the paper

> **Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation**
> (ICML 2027 submission; manuscript in [`reproduction/paper/`](reproduction/paper/))

Tool-using agents act on memory written in earlier sessions. When a record a task depends on fails
verification, retrieval that filters the invalid record still executes an unsafe write in 43 of 48
fault cells. Enforcing the **typed dependency closure** removes these writes. Delivering memory as
fail-closed atomic closures (Epistemic-Graph Memory, EGM) leaves 9, and a deterministic guard that
checks the same closure before each write leaves 0, with no loss of task success.

## Layout

| folder | what it is |
|---|---|
| [`core/`](core/) | The mechanism: the Go package that encodes, delivers, and withholds dependency closures (`memory-graph/1`, `applicability/2`/`/3`, `withheld-reasons/1`, `witness-lineage/1`) and the declared-supersession `corrects` gate. Standalone Go module with no third-party dependencies. |
| [`reproduction/`](reproduction/) | Everything behind the numbers: the paper (EN/ZH), the 21 benchmark suites with frozen fixtures, harnesses, per-prompt logs, and analysis files, the zero-API verifier, and a self-check that ties `core/` to the paper's results. |

## Quick start

Requires Go ≥ 1.25 and Python ≥ 3.10 (standard library only). No API keys and no database.

```bash
# 1. Core builds and its tests pass
(cd core && go test ./...)

# 2. Every headline number in the paper reconciles with the archived artifacts (52 checks)
python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py

# 3. core/ regenerates the paper's closure contexts byte-for-byte (204 contexts),
#    and every archived file matches its recorded provenance (476 files)
python3 -I reproduction/selfcheck.py
```

Each command writes a JSON report next to itself
(`verification_report.json`, `selfcheck_report.json`). A re-run reproduces both reports
byte-for-byte.

## Provenance

The contents were extracted from the CatsLog service repository (`buildsense-ai/catslog`):

- `core/knowledge` is `internal/knowledge` at catslog `606bd87`. The only edit is the Go import path.
- `reproduction/` is `acceptance-artifacts/{icml-abc,p1-live-eval,arch-hardening/closure-aware-branch}`
  at catslog `a584a48`, and `docs/paper` at catslog `b0498b7` (the commit that renamed the method
  from EGM to PledgeMem). Every file is byte-identical except the verifier's path prefixes. The
  archived suite documents keep the name they were written with (EGM).

[`reproduction/EXTRACTION_MANIFEST.json`](reproduction/EXTRACTION_MANIFEST.json) records the source
path, the source revision, and both SHA-256 hashes for every file, and `selfcheck.py` checks it.
See [`reproduction/README.md`](reproduction/README.md) for what can and cannot be re-run from this
repository alone.
