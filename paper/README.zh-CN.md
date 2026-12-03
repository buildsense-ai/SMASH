# paper

[English](README.md)

论文稿件，取自作者内部仓库 `56d3db5` 版本的 `docs/paper/`。这里的改动都记录在 [`../PROVENANCE.json`](../PROVENANCE.json) 中：命名改动，`reproducibility/verify_paper_numbers.py` 及其报告中的仓库路径，以及为本次发布新增的结论后代码可用性段落、补全的套件–目录映射表（附录 F），`THEOREM_CODE_AUDIT.md` 中把每条形式化陈述对应到 `pgstore/` 与 `core/` 的一节，LoCoMo 表中去掉对抗类的一列，局限性一节中关于前沿模型的一句，任务级守卫及其事后重放（第 3.3、4.2 节，由 `../reproduce/guard_parity.py` 核对），不再声称“当且仅当”的措辞，以及关于工具调用守卫与知识编辑的相关工作。PDF 由这些源文件重新构建，原有数字没有任何改动。

| 文件 | 内容 |
|---|---|
| `icml2027_pledgemem_v2.{tex,pdf}` | 当前 v2 稿件（英文）：*SMASH: Structured Memory from Agent Session Hypergraphs — Agent Memory from the Structure of Prior Sessions* |
| `icml2027_pledgemem_v2_zh.{tex,pdf}` | 当前 v2 稿件（中文） |
| `icml2027_pledgemem.{tex,pdf}` | 归档 v1 稿件（英文，PledgeMem） |
| `icml2027_pledgemem_zh.{tex,pdf}` | 归档 v1 稿件（中文，PledgeMem） |
| `*_review.{tex,pdf}` | 同一文本的带行号审阅版 |
| `references.bib` | 参考文献 |
| `reproducibility/verify_paper_numbers.py` | 用归档的分析结果核对每个主要数字（[顶层 README](../README.zh-CN.md#复现) 第 2 步），写出 `verification_report.json` |
| `reproducibility/README.md` | 各套件索引：数据划分、对照、评分，以及每个表格背后的产物 |
| `reproducibility/THEOREM_CODE_AUDIT.md` | 把每条形式化陈述对应到实现它的代码；§0 给出本仓库中的对应实现 |
| `contradiction-audit.md`、`finite-bounds-audit.md`、`logic-reorganization.md`、`live-eval-playbook.md` | 撰写论文时的工作笔记（中文） |

笔记和审计中引用的是内部仓库中的路径：那边的 `acceptance-artifacts/` 即这里的 [`../artifacts/`](../artifacts/)。指向内部服务的链接（`internal/…`、`docs/adr/…`）在本仓库中无法打开。

构建：`pdflatex`（英文）或 `xelatex`（中文，需要 `xeCJK` 和 `ctex`），再加 `bibtex`。
