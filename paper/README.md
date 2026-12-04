# paper

[中文](README.zh-CN.md)

## Current manuscript (v2)

**SMASH: Structured Memory from Agent Session Hypergraphs** — *Agent Memory from the Structure of Prior Sessions*

| file | content |
|---|---|
| [`smash.pdf`](smash.pdf) (`.tex`) | v2 preprint, English |
| [`smash_zh.pdf`](smash_zh.pdf) (`.tex`) | v2 preprint, Chinese |
| `references.bib` | Bibliography (shared with v1) |
| `reproducibility/verify_v2_paper_numbers.py` | Zero-API verifier checking v2 headline tables, p-values, costs, closed-loop invariants, and citation parity |
| `reproducibility/verify_closed_loop_mechanisms.py` | Zero-API deterministic verification of M1–M4 closed-loop contracts (`closed_loop_verification_report.json`) |

The experiments behind v2 are indexed in [`../experiments/README.md`](../experiments/README.md), with the
section, status, report and entrypoint for each folder.

Build from this directory (English needs `pdflatex`; Chinese needs `xelatex` with `xeCJK` and `ctex`):

```bash
pdflatex -interaction=nonstopmode smash && bibtex smash \
  && pdflatex -interaction=nonstopmode smash && pdflatex -interaction=nonstopmode smash
xelatex -interaction=nonstopmode smash_zh && bibtex smash_zh \
  && xelatex -interaction=nonstopmode smash_zh && xelatex -interaction=nonstopmode smash_zh
```

The committed PDFs build with 0 errors, 0 overfull boxes, 0 undefined references and 0 BibTeX warnings.

## Archived v1 manuscript (frozen)

**Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation**

| file | content |
|---|---|
| `icml2027_pledgemem.{tex,pdf}` | v1 manuscript, English |
| `icml2027_pledgemem_zh.{tex,pdf}` | v1 manuscript, Chinese |
| `*_review.{tex,pdf}` | Line-numbered review builds of the v1 text (the `.tex` files are wrappers around the main sources) |
| `reproducibility/verify_paper_numbers.py` | Checks every headline number against the archived analyses (step 2 of the [top-level README](../README.md#reproduce); currently **60/60**) and writes `verification_report.json` |
| `reproducibility/README.md` | Per-suite index: split, controls, scoring, and the artifact behind each table |
| `reproducibility/THEOREM_CODE_AUDIT.md` | Maps each formal statement to the code that implements it; §0 gives the counterparts in this repository |

The v1 files are not edited further. They come from `docs/paper/` at revision `56d3db5` of the
authors' internal repository. Edits made here are recorded in [`../PROVENANCE.json`](../PROVENANCE.json):
the naming edit, the repo paths in `reproducibility/verify_paper_numbers.py` and its report, and, for
this release, a code-availability paragraph after the conclusion, a complete suite-to-directory table
(App. F), and a section in `THEOREM_CODE_AUDIT.md` mapping each formal statement to `pgstore/` and
`core/`, a LoCoMo column without the adversarial category, a Limitations sentence on frontier models,
the task-scoped guard with its post hoc replay (§3.3, §4.2; checked by `../reproduce/guard_parity.py`),
wording that no longer claims an "if and only if", and related work on tool-call guards and knowledge
editing. The PDFs are rebuilt from these sources; no existing number changed.

## Internal audit notes (Chinese)

Working notes from writing the v1 paper. They are kept for the record and are not part of either manuscript.

- [`contradiction-audit.md`](contradiction-audit.md): consistency audit of the v1 drafts against the real implementation (implemented vs. proposed, algorithm order, over-absolute wording).
- [`finite-bounds-audit.md`](finite-bounds-audit.md): what each layer's fixed byte or count budget bounds, and when a full disclosure must be refused.
- [`live-eval-playbook.md`](live-eval-playbook.md): runbook for the live-model blind evaluation and public-benchmark comparisons.
- [`logic-reorganization.md`](logic-reorganization.md): narrative and structure blueprint that consolidated the internal ADRs, specs and evaluations into the v1 paper.

The notes and the audit cite paths in the internal repository. `acceptance-artifacts/` there is
[`../artifacts/`](../artifacts/) here. Links into the internal service (`internal/…`, `docs/adr/…`)
do not resolve in this repository.
