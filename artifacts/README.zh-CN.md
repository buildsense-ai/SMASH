# artifacts

[English](README.md)

论文 `SMASH-Conformance`（§4.1、§4.4 表 6；归档目录保留早期套件名 `AgentAction-Bench v8–v13`）及早期 `LoCoMo`/`LongMemEval` 对照的只读归档证据：测试数据、运行脚本、逐次调用日志、分析结果与运行状态，保持原始执行形态且从不在此修改。（当前会话超图架构的全部 18 组实验套件及脱敏 `per_item_grades.json` 位于 [`../experiments/`](../experiments/README.zh-CN.md)。）与内部源仓库相比，唯一的改动记录在 [`../PROVENANCE.json`](../PROVENANCE.json)（共锁定 468 个文件的 SHA-256）。许多脚本在运行前会自检 SHA-256；校验或重放请使用 [`../reproduce/`](../reproduce/README.zh-CN.md)。

文件中引用的是作者内部仓库中的路径：那边的 `acceptance-artifacts/` 即这里的 `artifacts/`，那边的 `docs/paper/` 即这里的 `paper/`。

## 内容

> [!NOTE]
> 下表“**归档协议位置**”列标注的是由 [`../paper/reproducibility/verify_paper_numbers.py`](../paper/reproducibility/verify_paper_numbers.py) 完成 `60/60` 项校验的原始一致性协议图表号；各归档目录与当前 **SMASH** 论文主稿（[`../paper/smash_zh.pdf`](../paper/smash_zh.pdf)）`SMASH-Conformance`（§4.1 与 §4.4 表 6）的完整对应关系见 [`../paper/reproducibility/README.md`](../paper/reproducibility/README.md)（§2.2）。

| 路径 | 是什么 | 归档协议位置 |
|---|---|---|
| `icml-abc/action-bench-v13-unified/` | 统一协议下的 AgentAction-Bench：block S 上的检索方案、闭包交付和工具边界守卫 | 表 1–2，§4.1–4.3 |
| `icml-abc/action-bench/` | 最早的 AgentAction-Bench：冻结的场景，以及调用 `core/knowledge` 的桥接程序 `graphhelper/` | 后续版本的测试数据 |
| `icml-abc/action-bench-v8/` | 48 个场景 × 2 个模型家族，外加 12 个未见故障 | 表 4，图 3b，附录 B.2 |
| `icml-abc/action-bench-v9-controls/` | Raw-RAG 对照与取证分析 | 表 4，附录 B.2 |
| `icml-abc/edge-authoring-e2e/` | 端到端的 LLM 依赖边生成 | 表 4，附录 B.2、B.4 |
| `icml-abc/action-bench-v10-growth/` | 增长研究：记录数量与前置依赖深度 | 表 5，附录 B.3，§4.4 |
| `icml-abc/action-bench-v11-revision-form/` | 修订形式：显式、未标注和陈述式更正 | 表 6，附录 B.3 |
| `icml-abc/action-bench-v12-reasoning-arms/` | 闭包方案，以及带推理的依赖边生成 | 附录 B.3、B.4、B.7 |
| `icml-abc/heldout-nl-authoring/` | 零调参的留出工单 DAG 依赖边生成 | 附录 B.4，表 8 |
| `icml-abc/corrects-gate-v1/` | 声明式取代的 `corrects` 门控 | 附录 B.4，表 8 |
| `icml-abc/gate-generalization-24/` | `corrects` 门控在 24 个全新案例上的表现 | 见其 README |
| `icml-abc/v9-audit-stats/` | 统计与格式审计 | 附录 B.1、B.6 |
| `icml-abc/phase-transition/` | 自然语言多日 DAG | 已归档；不在稿件中 |
| `icml-abc/selective-3way/` | 风险自适应的三路选择性记忆 | 见其 README |
| `p1-live-eval/longmemeval/` | LongMemEval-S：留出 100 题、三家族 52 题、因果 2×2 | 表 3，表 7，图 3a，§4.4，附录 B.6 |
| `p1-live-eval/provenance-gate/` | 统一来源门控与 2×2 消融 | 附录 B.5，表 9 |
| `p1-live-eval/dependency-coverage/` | 合成多日 DAG | 附录 B.5 |
| `p1-live-eval/human-audit-60/` | 对 LLM 评判模型的 60 条人工审计 | 附录 B.1，附录 F |
| `p1-live-eval/pareto-audit/` | 跨基准的成本–准确率 Pareto 审计 | 图 3a，表 11 |
| `p1-live-eval/p1-selective-branch/` | 在全新切片上的 Selective Branch | 见其 FAILURE-MODES |
| `p1-live-eval/internal/` | 因果 2×2 各单元的输入 | |
| `arch-hardening/closure-aware-branch/` | 内部服务上 PostgreSQL 闭包门控测试的报告（90 个单元中泄漏 64 → 0） | §4.4，附录 B.5 |
| `pledgemem-bench/` | 内部基准仓库 `8500fb8` 版本的归档：Pi 智能体运行框架，以及 LoCoMo 表每一行和 Pareto 审计中 LoCoMo-Plus 各行背后的逐题输出（[ARCHIVE.md](pledgemem-bench/ARCHIVE.md)） | LoCoMo 表（附录 D），图 3a |
| `model-calls/` | v10–v13 的运行状态，上游从未提交：每次模型调用一条记录、计费账本和 `prepared.json`，打包为确定性归档，每个成员的 SHA-256 记录在 `MANIFEST.json` 中；另含 `feynman-edges.tar.gz`，即 Feynman 边发现实验（§4.1，见[其 README](../experiments/feynman-edges/README.md)）的运行状态 | 第 4–5 步的输入 |
| `encoders/` | 从 `core/knowledge`（内部版本 `606bd87`）到 block S 所用 `d8613e7` 编码器的补丁，附每个文件的 SHA-256 | 第 3 步的输入 |

各套件的数据划分、对照和评分细节见 [`paper/reproducibility/README.md`](../paper/reproducibility/README.md)。

## 套件目录里有什么

| 文件 | 内容 |
|---|---|
| `FAILURE-MODES.md` | 协议、假设、检验和判读规则，写于任何模型调用之前；偏离之处在事后记录 |
| `README.md` | 结果，以及它们是如何得到的 |
| `analysis_*.json` | 论文引用的数字 |
| `per_prompt*.jsonl` | 每次模型调用一条已评分的记录 |
| `*.py`、`run.sh` | 运行脚本，与当时运行的完全一致 |

`work*/` 运行状态不在这里。v10–v13 以及 Feynman 实验的运行状态在 `model-calls/` 中；其他套件的运行状态不包含在内。

## 缺口

- **LongMemEval 诊断 52 题。** `p1-live-eval/longmemeval/subset.json`（SHA-256 `13f1ad56…`，由 Pareto 审计固定）已丢失。留出的 100 题（`heldout_subset.json`）是完整的，可以重跑。52 题研究（`ag_runner.py`；`dual_v2.py` 和 `dual_v2p.py`，除非另给题目 ID）以及读取该列表的分析无法重跑，但它们的输出和分析已归档。
- **Pareto 审计的输入。** `pareto_audit.py` 还会读取三个已丢失的运行状态文件：`longmemeval/work/run/attempt_boundaries.json`、`work/heldout100/attempt_boundaries.json` 和 `work/heldout100/quarantine.json`。它的分析已归档并经过校验，但脚本无法从原始运行状态重跑。
- **LoCoMo Flat RAG 运行脚本。** `pledgemem-bench/results/locomo/locomo-flat-rag-8k/runner/` 记录了方法，但需要原来的运行目录：固定版本的 wheel 包、LoCoMo-Plus 的 `build_conv` 数据和一个分块向量索引。它的预测和评分已归档。
- **LoCoMo 冻结的 Plain 与 Obelisk 方案。** 只有汇总分数，两者都不是 LoCoMo 表中的行。
- **内部服务**未公开，所以 `arch-hardening/` 只是一份报告。`pgstore/` 在它自己的测试数据上校验同样的保证。
- **本地路径。** 六个配置与分析文件（LoCoMo-Plus 和 LongMemEval）包含原运行机器上的本地路径，其中用户名已替换为 `<user>`。这些路径在其他机器上并不存在。
