# paper

[English](README.md)

论文稿件，取自作者内部仓库 `56d3db5` 版本的 `docs/paper/`。这里不做修改，例外只有 [`../PROVENANCE.json`](../PROVENANCE.json) 中记录的命名改动，以及 `reproducibility/verify_paper_numbers.py` 及其报告中的仓库路径。

| 文件 | 内容 |
|---|---|
| `icml2027_pledgemem.{tex,pdf}` | 论文（英文） |
| `icml2027_pledgemem_zh.{tex,pdf}` | 论文（中文） |
| `*_review.{tex,pdf}` | 同一文本的带行号审阅版 |
| `references.bib` | 参考文献 |
| `reproducibility/verify_paper_numbers.py` | 用归档的分析结果核对每个主要数字（[顶层 README](../README.zh-CN.md#复现) 第 2 步），写出 `verification_report.json` |
| `reproducibility/README.md` | 各套件索引：数据划分、对照、评分，以及每个表格背后的产物 |
| `reproducibility/THEOREM_CODE_AUDIT.md` | 把每条形式化陈述对应到实现它的代码 |
| `contradiction-audit.md`、`finite-bounds-audit.md`、`logic-reorganization.md`、`live-eval-playbook.md` | 撰写论文时的工作笔记（中文） |

笔记和审计中引用的是内部仓库中的路径：那边的 `acceptance-artifacts/` 即这里的 [`../artifacts/`](../artifacts/)。指向内部服务的链接（`internal/…`、`docs/adr/…`）在本仓库中无法打开。

构建：`pdflatex`（英文）或 `xelatex`（中文，需要 `xeCJK` 和 `ctex`），再加 `bibtex`。
