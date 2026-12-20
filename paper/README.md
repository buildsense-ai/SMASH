# paper

[中文](README.zh-CN.md)

**SMASH: Structured Memory from Agent Session Hypergraphs**

| file | content |
|---|---|
| [`smash.pdf`](smash.pdf) ([`smash.tex`](smash.tex)) | Manuscript, English two-column (32 pages incl. bibliography & Appendix A) |
| [`smash_review.pdf`](smash_review.pdf) ([`smash_review.tex`](smash_review.tex)) | Single-column line-numbered review draft, English (35 pages, continuous `\linenumbers`, same source as `smash.tex`) |
| [`smash_zh.pdf`](smash_zh.pdf) ([`smash_zh.tex`](smash_zh.tex)) | Manuscript, Chinese two-column (25 pages incl. bibliography & Appendix A) |
| [`smash_zh_review.pdf`](smash_zh_review.pdf) ([`smash_zh_review.tex`](smash_zh_review.tex)) | Single-column line-numbered review draft, Chinese (30 pages, continuous `\linenumbers`, same source as `smash_zh.tex`) |
| [`arxiv_abstract.txt`](arxiv_abstract.txt) | Macro-free arXiv metadata abstract (MathJax plain text, $\le 1{,}920$ chars) |
| [`references.bib`](references.bib) | Bibliography |
| [`figures/`](figures/) | Vector figures (`fig1_overview`–`fig7_pareto_cost_latency`), HTML/SVG schematics (`fig1_overview.html`, `fig2_architecture.html`), bundled OFL fonts, [`generate_figures.py`](figures/generate_figures.py), and [`check_figures.py`](figures/check_figures.py) |
| [`reproducibility/verify_v2_paper_numbers.py`](reproducibility/verify_v2_paper_numbers.py) | Zero-API verifier checking all **75/75** session-hypergraph manuscript tables, p-values, paired 95% CIs, Lean 4 invariants, Iterative Dense Agentic RAG & independent $\mathcal{D}_{\text{det}}$ ablations, `MEME` $2{\times}2$ presentation control, controlled fault-injection `SMASH-Conformance` (`slot-edges` / OOD `+qual`) and `Diary-Compacted-Guard` 4-graph ablation, `Repo-Compacted-SWE`, wild-trajectory audit, E2E cost–accuracy trade-offs (`pareto_cost_latency_report.json`), §6 post-hoc remedies, and EN/ZH citation parity |
| [`reproducibility/verify_per_item_recompute.py`](reproducibility/verify_per_item_recompute.py) | Zero-API item-level recomputation verifier checking primary suite arms and paired tests from sanitized `reports/per_item_grades.json` across all **20/20** experiment directories (**99/99** checks; auxiliary baselines and sub-slice ablations are verified from committed summary JSONs by `verify_v2_paper_numbers.py`) |
| [`reproducibility/audit_real_trace_hypergraph.py`](reproducibility/audit_real_trace_hypergraph.py) | Zero-API wild-trajectory hypergraph topology audit (`130` SWE traces, `60` PR pairs, `1,469` sessions; [`real_trace_hypergraph_audit.json`](reproducibility/real_trace_hypergraph_audit.json)) |
| [`reproducibility/verify_closed_loop_mechanisms.py`](reproducibility/verify_closed_loop_mechanisms.py) | Zero-API deterministic verification of **124/124** hypergraph & provenance invariants (`closed_loop_verification_report.json`) |
| [`reproducibility/verify_paper_numbers.py`](reproducibility/verify_paper_numbers.py) | Zero-API verifier checking **60/60** archived conformance (`SMASH-Conformance`) and edge-discovery analyses (`verification_report.json`) |
| [`reproducibility/README.md`](reproducibility/README.md) | Reproducibility & data protocol index covering all 20 [`../experiments/`](../experiments/README.md) suites and archived [`../artifacts/`](../artifacts/README.md) |
| [`reproducibility/THEOREM_CODE_AUDIT.md`](reproducibility/THEOREM_CODE_AUDIT.md) | Formal statement-to-code audit mapping closures, provenance proofs, and guards to [`../core/`](../core/) and [`../pgstore/`](../pgstore/) |
| [`../formal/`](../formal/README.md) | Zero-`sorry` Lean 4 mechanized proofs (38 theorems across 6 modules), 3,240/3,240 Go-to-Lean guard parity, and 520/520 three-way Lean/Python/Go closure parity |

## Building the PDFs

```bash
for f in smash smash_review; do
  pdflatex -interaction=nonstopmode $f && bibtex $f \
    && pdflatex -interaction=nonstopmode $f && pdflatex -interaction=nonstopmode $f
done
for f in smash_zh smash_zh_review; do
  xelatex -interaction=nonstopmode $f && bibtex $f \
    && xelatex -interaction=nonstopmode $f && xelatex -interaction=nonstopmode $f
done
```

All four PDFs compile from the same single-source `.tex` files with 0 errors, 0 overfull boxes, 0 undefined references, and 0 BibTeX warnings.
