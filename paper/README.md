# paper

[中文](README.zh-CN.md)

The manuscript, from `docs/paper/` at revision `56d3db5` of the authors' internal repository. Edits
made here are recorded in [`../PROVENANCE.json`](../PROVENANCE.json): the naming edit, the repo
paths in `reproducibility/verify_paper_numbers.py` and its report, and, for this release, a
code-availability paragraph after the conclusion, a complete suite-to-directory table (App. F),
and a section in `THEOREM_CODE_AUDIT.md` mapping each formal statement to `pgstore/` and
`core/`, a LoCoMo column without the adversarial category, a Limitations sentence on frontier
models, the task-scoped guard with its post hoc replay (§3.3, §4.2; checked by
`../reproduce/guard_parity.py`), wording that no longer claims an "if and only if", and related
work on tool-call guards and knowledge editing. The PDFs are rebuilt from these sources; no existing number changed.

| file | content |
|---|---|
| `icml2027_pledgemem_v2.{tex,pdf}` | Current v2 draft (English): *SMASH: Structured Memory from Agent Session Hypergraphs — Agent Memory from the Structure of Prior Sessions* |
| `icml2027_pledgemem_v2_zh.{tex,pdf}` | Current v2 draft (Chinese) |
| `icml2027_pledgemem.{tex,pdf}` | Archived v1 manuscript (English, PledgeMem) |
| `icml2027_pledgemem_zh.{tex,pdf}` | Archived v1 manuscript (Chinese, PledgeMem) |
| `*_review.{tex,pdf}` | Line-numbered review builds of the same text |
| `references.bib` | Bibliography |
| `reproducibility/verify_paper_numbers.py` | Checks every headline number against the archived analyses (step 2 of the [top-level README](../README.md#reproduce)) and writes `verification_report.json` |
| `reproducibility/README.md` | Per-suite index: split, controls, scoring, and the artifact behind each table |
| `reproducibility/THEOREM_CODE_AUDIT.md` | Maps each formal statement to the code that implements it; §0 gives the counterparts in this repository |
| `contradiction-audit.md`, `finite-bounds-audit.md`, `logic-reorganization.md`, `live-eval-playbook.md` | Working notes from writing the paper, in Chinese |

The notes and the audit cite paths in the internal repository. `acceptance-artifacts/` there is
[`../artifacts/`](../artifacts/) here. Links into the internal service (`internal/…`,
`docs/adr/…`) do not resolve in this repository.

Build: `pdflatex` (English) or `xelatex` (Chinese, needs `xeCJK` and `ctex`), plus `bibtex`.
