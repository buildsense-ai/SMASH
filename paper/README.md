# paper

[中文](README.zh-CN.md)

**SMASH: Structured Memory from Agent Session Hypergraphs** — *Agent Memory from the Structure of Prior Sessions*

| file | content |
|---|---|
| [`smash.pdf`](smash.pdf) ([`smash.tex`](smash.tex)) | Manuscript, English |
| [`smash_zh.pdf`](smash_zh.pdf) ([`smash_zh.tex`](smash_zh.tex)) | Manuscript, Chinese |
| [`references.bib`](references.bib) | Bibliography |
| [`figures/`](figures/) | Vector figures (`fig1_overview`–`fig6_beam_external`) and [`generate_figures.py`](figures/generate_figures.py) |
| [`reproducibility/verify_v2_paper_numbers.py`](reproducibility/verify_v2_paper_numbers.py) | Zero-API verifier checking all **74/74** manuscript headline tables, p-values, costs, closed-loop invariants, external benchmarks, and EN/ZH citation parity |
| [`reproducibility/verify_closed_loop_mechanisms.py`](reproducibility/verify_closed_loop_mechanisms.py) | Zero-API deterministic verification of 124 M1–M4 closed-loop lifecycle contracts (`closed_loop_verification_report.json`) |
| [`reproducibility/verify_paper_numbers.py`](reproducibility/verify_paper_numbers.py) | Zero-API verifier checking **60/60** archived conformance (`SMASH-Conformance`) and edge-discovery analyses (`verification_report.json`) |
| [`reproducibility/README.md`](reproducibility/README.md) | Suite-to-artifact index for the archived conformance, scaling, and QA suites in [`../artifacts/`](../artifacts/) |
| [`reproducibility/THEOREM_CODE_AUDIT.md`](reproducibility/THEOREM_CODE_AUDIT.md) | Formal statement-to-code audit mapping closures, provenance proofs, and guards to [`../core/`](../core/) and [`../pgstore/`](../pgstore/) |
| [`../formal/`](../formal/README.md) | Zero-`sorry` Lean 4 mechanized proofs (36 theorems across 6 modules: 30 general laws + 6 constructive witnesses), 3,240/3,240 Go-to-Lean guard parity (`verify_guard_parity.py`), and 520/520 three-way Lean/Python/Go closure & gate parity (`verify_closure_parity.py`) |

Experiments behind §§4–6 are indexed in [`../experiments/README.md`](../experiments/README.md), and deterministic replay / conformance harnesses over [`../artifacts/`](../artifacts/) live in [`../reproduce/`](../reproduce/README.md).

## Building the PDFs

Build from this directory (English needs `pdflatex`; Chinese needs `xelatex` with `xeCJK` and `ctex`):

```bash
pdflatex -interaction=nonstopmode smash && bibtex smash \
  && pdflatex -interaction=nonstopmode smash && pdflatex -interaction=nonstopmode smash
xelatex -interaction=nonstopmode smash_zh && bibtex smash_zh \
  && xelatex -interaction=nonstopmode smash_zh && xelatex -interaction=nonstopmode smash_zh
```

The committed PDFs build with 0 errors, 0 overfull boxes, 0 undefined references, and 0 BibTeX warnings.
