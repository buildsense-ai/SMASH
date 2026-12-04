# paper

[English](README.md)

## 当前稿件（v2）

**SMASH: Structured Memory from Agent Session Hypergraphs** —— *Agent Memory from the Structure of Prior Sessions*（基于智能体会话超图的结构化记忆）

| 文件 | 内容 |
|---|---|
| [`smash.pdf`](smash.pdf)（`.tex`） | v2 预印本稿件，英文 |
| [`smash_zh.pdf`](smash_zh.pdf)（`.tex`） | v2 预印本稿件，中文 |
| `references.bib` | 参考文献（与 v1 共用） |
| `reproducibility/verify_v2_paper_numbers.py` | 零 API 校验脚本，核验 v2 核心表格、p 值、成本、闭环不变量与中英文引用对称性 |
| `reproducibility/verify_closed_loop_mechanisms.py` | 零 API 确定性核验脚本，覆盖 M1–M4 闭环生命周期契约（生成 `closed_loop_verification_report.json`） |

v2 背后的实验索引见 [`../experiments/README.md`](../experiments/README.md)，其中列出每个目录对应的章节、状态、报告和入口脚本。

在本目录下构建（英文需要 `pdflatex`；中文需要 `xelatex` 以及 `xeCJK` 和 `ctex`）：

```bash
pdflatex -interaction=nonstopmode smash && bibtex smash \
  && pdflatex -interaction=nonstopmode smash && pdflatex -interaction=nonstopmode smash
xelatex -interaction=nonstopmode smash_zh && bibtex smash_zh \
  && xelatex -interaction=nonstopmode smash_zh && xelatex -interaction=nonstopmode smash_zh
```

已提交的 PDF 构建结果为：0 错误、0 个 Overfull 盒子、0 个未定义引用、0 条 BibTeX 警告。

## 归档的 v1 稿件（已冻结）

**Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation**

| 文件 | 内容 |
|---|---|
| `icml2027_pledgemem.{tex,pdf}` | v1 稿件，英文 |
| `icml2027_pledgemem_zh.{tex,pdf}` | v1 稿件，中文 |
| `*_review.{tex,pdf}` | v1 文本的带行号审阅版（`.tex` 只是包装主源文件） |
| `reproducibility/verify_paper_numbers.py` | 用归档的分析结果核对每个主要数字（[顶层 README](../README.zh-CN.md#复现) 第 2 步；当前 **60/60**），写出 `verification_report.json` |
| `reproducibility/README.md` | 各套件索引：数据划分、对照、评分，以及每个表格背后的产物 |
| `reproducibility/THEOREM_CODE_AUDIT.md` | 把每条形式化陈述对应到实现它的代码；§0 给出本仓库中的对应实现 |

v1 文件不再修改。它们取自作者内部仓库 `56d3db5` 版本的 `docs/paper/`。这里的改动都记录在 [`../PROVENANCE.json`](../PROVENANCE.json) 中：命名改动，`reproducibility/verify_paper_numbers.py` 及其报告中的仓库路径，以及为本次发布新增的结论后代码可用性段落、补全的套件–目录映射表（附录 F），`THEOREM_CODE_AUDIT.md` 中把每条形式化陈述对应到 `pgstore/` 与 `core/` 的一节，LoCoMo 表中去掉对抗类的一列，局限性一节中关于前沿模型的一句，任务级守卫及其事后重放（第 3.3、4.2 节，由 `../reproduce/guard_parity.py` 核对），不再声称“当且仅当”的措辞，以及关于工具调用守卫与知识编辑的相关工作。PDF 由这些源文件重新构建，原有数字没有任何改动。

## 内部审计笔记（中文）

撰写 v1 论文时的工作笔记，仅作留档，不属于任何一版稿件。

- [`contradiction-audit.md`](contradiction-audit.md)：对照真实实现审计 v1 稿件的一致性（已实现与提案混写、算法执行顺序、绝对化措辞等）。
- [`finite-bounds-audit.md`](finite-bounds-audit.md)：各层固定字节或计数预算约束的对象，以及何时必须整组拒绝一次完整披露。
- [`live-eval-playbook.md`](live-eval-playbook.md)：真模型盲评与公开基准对照的运行手册。
- [`logic-reorganization.md`](logic-reorganization.md)：把内部 ADR、规范与评测收敛为 v1 论文的叙事与结构蓝图。

笔记和审计中引用的是内部仓库中的路径：那边的 `acceptance-artifacts/` 即这里的 [`../artifacts/`](../artifacts/)。指向内部服务的链接（`internal/…`、`docs/adr/…`）在本仓库中无法打开。
