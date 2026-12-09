# paper

[English](README.md)

**SMASH: Structured Memory from Agent Session Hypergraphs** —— *Agent Memory from the Structure of Prior Sessions*（基于智能体会话超图的结构化记忆）

| 文件 | 内容 |
|---|---|
| [`smash.pdf`](smash.pdf)（[`smash.tex`](smash.tex)） | 论文主稿，英文 |
| [`smash_zh.pdf`](smash_zh.pdf)（[`smash_zh.tex`](smash_zh.tex)） | 论文主稿，中文 |
| [`references.bib`](references.bib) | 参考文献 |
| [`figures/`](figures/) | 矢量插图（`fig1_overview`–`fig6_beam_external`）与生成脚本 [`generate_figures.py`](figures/generate_figures.py) |
| [`reproducibility/verify_v2_paper_numbers.py`](reproducibility/verify_v2_paper_numbers.py) | 零 API 校验脚本，核验主稿全部 **63/63** 项核心表格、p 值、成本、闭环不变量、外部基准与中英文引用对称性 |
| [`reproducibility/verify_closed_loop_mechanisms.py`](reproducibility/verify_closed_loop_mechanisms.py) | 零 API 确定性核验脚本，覆盖 124 个 M1–M4 闭环生命周期契约（写出 `closed_loop_verification_report.json`） |
| [`reproducibility/verify_paper_numbers.py`](reproducibility/verify_paper_numbers.py) | 零 API 校验脚本，核验归档一致性套件（`SMASH-Conformance`）与边发现实验全部 **60/60** 项数字（写出 `verification_report.json`） |
| [`reproducibility/README.md`](reproducibility/README.md) | [`../artifacts/`](../artifacts/) 中归档一致性、缩放与问答套件的数据划分与产物索引 |
| [`reproducibility/THEOREM_CODE_AUDIT.md`](reproducibility/THEOREM_CODE_AUDIT.md) | 形式化命题—代码映射审计，对应 [`../core/`](../core/) 与 [`../pgstore/`](../pgstore/) 实现 |
| [`../formal/`](../formal/README.zh-CN.md) | 零 `sorry` 的 Lean 4 机械化形式化证明（6 模块共 36 条定理：30 条一般性定律 + 6 条构造性见证）、3,240/3,240 项 Go–Lean 守卫差分对拍（`verify_guard_parity.py`）与 520/520 项 Lean/Python/Go 三方闭包及门控对拍（`verify_closure_parity.py`） |

主稿第 4–6 节对应的实验索引见 [`../experiments/README.md`](../experiments/README.md)；针对 [`../artifacts/`](../artifacts/) 归档产物的确定性重放与守卫对拍工具见 [`../reproduce/`](../reproduce/README.zh-CN.md)。

## 构建 PDF

在本目录下构建（英文需要 `pdflatex`；中文需要 `xelatex` 以及 `xeCJK` 和 `ctex`）：

```bash
pdflatex -interaction=nonstopmode smash && bibtex smash \
  && pdflatex -interaction=nonstopmode smash && pdflatex -interaction=nonstopmode smash
xelatex -interaction=nonstopmode smash_zh && bibtex smash_zh \
  && xelatex -interaction=nonstopmode smash_zh && xelatex -interaction=nonstopmode smash_zh
```

已提交的 PDF 构建结果为：0 错误、0 个 Overfull 盒子、0 个未定义引用、0 条 BibTeX 警告。
