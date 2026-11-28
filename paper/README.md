# paper

[中文](README.zh-CN.md)

The manuscript, copied byte for byte from `docs/paper/` at CatsLog `56d3db5`. It is not edited
here, except for the repo paths in `reproducibility/verify_paper_numbers.py` and its report.

| file | content |
|---|---|
| `icml2027_epistemic_graph_memory.{tex,pdf}` | The paper (English) |
| `icml2027_epistemic_graph_memory_zh.{tex,pdf}` | The paper (Chinese) |
| `*_review.{tex,pdf}` | Line-numbered review builds of the same text |
| `references.bib` | Bibliography |
| `reproducibility/verify_paper_numbers.py` | Checks every headline number against the archived analyses (step 2 of the [top-level README](../README.md#reproduce)) and writes `verification_report.json` |
| `reproducibility/README.md` | Per-suite index: split, controls, scoring, and the artifact behind each table |
| `reproducibility/THEOREM_CODE_AUDIT.md` | Maps each formal statement to the code that implements it |
| `contradiction-audit.md`, `finite-bounds-audit.md`, `logic-reorganization.md`, `live-eval-playbook.md` | Working notes from writing the paper, in Chinese |

The notes and the audit cite CatsLog paths. `acceptance-artifacts/` there is
[`../artifacts/`](../artifacts/) here. Links into the CatsLog service (`internal/…`, `docs/adr/…`)
do not resolve in this repository.

Build: `pdflatex` (English) or `xelatex` (Chinese, needs `xeCJK` and `ctex`), plus `bibtex`.
