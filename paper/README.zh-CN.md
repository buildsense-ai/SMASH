# paper

[English](README.md)

**SMASH: Structured Memory from Agent Session Hypergraphs**（基于智能体会话超图的结构化记忆，[arXiv:2612.38062](https://arxiv.org/abs/2612.38062)）

| 文件 | 内容 |
|---|---|
| [`smash.pdf`](smash.pdf)（[`smash.tex`](smash.tex)） | 最新权威论文主稿，双栏版（31 页，含参考文献与附录 A；在 `v2` arXiv 发布版基础上补充保源锚点压缩与 WFS 判别式消融） |
| [`smash_review.pdf`](smash_review.pdf)（[`smash_review.tex`](smash_review.tex)） | 审稿草稿，单栏带连续行号版（36 页，与 `smash.tex` 同源编译） |
| [`arxiv_abstract.txt`](arxiv_abstract.txt) | 去自定义宏的 arXiv 元数据纯文本摘要（兼容 MathJax，$`\le 1{,}920`$ 字符） |
| [`references.bib`](references.bib) | 参考文献（`AuthorYear` 引用键，共 63 条） |
| [`v1/`](v1/) | 冻结 `v1` 修订里程碑归档（`smash_review_v1.{tex,pdf}`、`references_v1.bib`、[`diff_orig_vs_v1.md`](v1/diff_orig_vs_v1.md)） |
| [`v2/`](v2/) | 冻结 `v2` arXiv 发布里程碑与 `v1 → v2` 差异对照归档（`smash_review_v2.{tex,pdf}`、`references_v2.bib`、`diff_v2.{tex,pdf}`） |
| [`figures/`](figures/) | 矢量插图（`fig1_overview`–`fig7_pareto_cost_latency`）、HTML/SVG 架构图源（`fig1_overview.html`、`fig2_architecture.html`）、内置 OFL 字体、[`generate_figures.py`](figures/generate_figures.py) 与质检脚本 [`check_figures.py`](figures/check_figures.py) |
| [`reproducibility/verify_v2_paper_numbers.py`](reproducibility/verify_v2_paper_numbers.py) | 零 API 校验脚本，核验会话超图主稿全部 **75/75** 项核心表格、p 值、配对 95% 置信区间、Lean 4 不变量、同循环多步稠密 Agentic RAG 与全新未见 $\mathcal{D}_{\text{det}}$ 消融、`MEME` $2{\times}2$ 呈现对照、受控故障注入试金石 `SMASH-Conformance`（槽位与域外 `+qual`）及四阶段 `Diary-Compacted-Guard` 4-图消融、`Repo-Compacted-SWE`、野生轨迹审计、端到端成本—准确率权衡（`pareto_cost_latency_report.json`）及第 6 节事后边界对策（含保源锚点补充链压缩与 WFS 判别式消融） |
| [`reproducibility/verify_per_item_recompute.py`](reproducibility/verify_per_item_recompute.py) | 零 API 逐题离线重算校验器，从全部 **20/20** 个实验目录的脱敏 `reports/per_item_grades.json` 逐题重算各主评测臂与配对检验（**99/99** 项检查；后续辅助基线与子切片消融由 `verify_v2_paper_numbers.py` 对照已提交汇总 JSON 核验） |
| [`reproducibility/audit_real_trace_hypergraph.py`](reproducibility/audit_real_trace_hypergraph.py) | 零 API 野生轨迹超图拓扑审计（`130` 条 SWE 轨迹、`60` 组 PR 对、`1,469` 份会话；[`real_trace_hypergraph_audit.json`](reproducibility/real_trace_hypergraph_audit.json)） |
| [`reproducibility/verify_closed_loop_mechanisms.py`](reproducibility/verify_closed_loop_mechanisms.py) | 零 API 确定性核验脚本，覆盖 **124/124** 项超图与溯源不变量（`closed_loop_verification_report.json`） |
| [`reproducibility/verify_paper_numbers.py`](reproducibility/verify_paper_numbers.py) | 零 API 校验脚本，核验归档一致性套件（`SMASH-Conformance`）与边发现实验全部 **60/60** 项数字（`verification_report.json`） |
| [`reproducibility/README.md`](reproducibility/README.md) | 覆盖全部 20 组 [`../experiments/`](../experiments/README.zh-CN.md) 套件与 [`../artifacts/`](../artifacts/README.md) 归档证据的可复现性与数据协议索引 |
| [`reproducibility/THEOREM_CODE_AUDIT.md`](reproducibility/THEOREM_CODE_AUDIT.md) | 形式化命题—代码映射审计，对应 [`../core/`](../core/) 与 [`../pgstore/`](../pgstore/) |
| [`../formal/`](../formal/README.zh-CN.md) | 零 `sorry` 的 Lean 4 机械化证明（6 模块共 39 条定理）、3,240/3,240 Go–Lean 守卫对拍与 520/520 Lean/Python/Go 三方闭包对拍 |

## 构建 PDF

```bash
for f in smash smash_review; do
  pdflatex -interaction=nonstopmode $f && bibtex $f \
    && pdflatex -interaction=nonstopmode $f && pdflatex -interaction=nonstopmode $f
done
```

两份 PDF 由同一份 `smash.tex` 单源编译生成，构建结果均为：0 错误、0 个 Overfull 盒子、0 个未定义引用、0 条 BibTeX 警告。
