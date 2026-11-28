# reproduction

[English](README.md)

论文中所有数字的来源：稿件、冻结的测试数据、运行脚本、每次模型调用的评分记录、分析文件，以及把它们串起来的校验脚本。

## 内容

| 路径 | 内容 |
|---|---|
| `paper/` | 中英文稿件（`.tex`、`.pdf`，包括双栏版和带行号的审稿版）、`references.bib` 以及内部审查记录。 |
| `paper/reproducibility/` | 套件清单（[README](paper/reproducibility/README.md)：套件 → 论文位置 → 数据划分 → 对照设置 → 评分方式 → 产物）、零 API 成本的校验脚本及其报告。`THEOREM_CODE_AUDIT.md` 把每条形式化陈述对应到具体代码。 |
| `icml-abc/` | AgentAction-Bench 及后续实验：v8 至 v13（v13 是表 1–2 所用的统一协议）、边生成、留出的工单 DAG 生成、`corrects` 门控、门控泛化、相变实验、selective 三路对比、统计审计。 |
| `p1-live-eval/` | 对话问答与来源追溯研究（LongMemEval 留出集与多模型家族、依赖覆盖、来源门控、Pareto 审计、对 LLM 评审的 60 条人工核查、selective Branch）。 |
| `arch-hardening/closure-aware-branch/` | 生产环境 PostgreSQL 闭包门控端到端测试的归档报告（90 个单元中泄漏从 64 降到 0）。 |
| `catslog-memory-bench/` | `buildsense-ai/catslog-memory-bench` 在 `8500fb8` 的逐字节归档：Pi 智能体 LoCoMo 与 LoCoMo-Plus 运行脚本、`tab:locomo` 每一行背后的逐题输出，以及帕累托审计所报告的 LoCoMo-Plus n = 80 运行（见 [ARCHIVE.md](catslog-memory-bench/ARCHIVE.md)）。 |
| `encoders/` | 从 `core/knowledge`（catslog `606bd87`）还原到 block S 所用编码器 `d8613e7` 的补丁，附每个文件的 SHA-256。 |
| `selfcheck.py` | 仓库自检（见下文）。 |
| `run.py` | 在本仓库中运行归档的 v10–v13 运行脚本：`replay` 和 `wire` 离线运行，`setup` 用于在线重跑（见下文）。 |
| `guard_parity.py` | 在每份归档计划上，把 `core/guard` 中的 Go 守卫与归档运行脚本中的守卫逐一对照。 |
| `gateway/` | `router.py`：替代原私有网关的 OpenAI 兼容模型路由，可从归档重放，也可用你自己的密钥在线调用（[README](gateway/README.md)）。 |
| `model-calls/` | catslog 从未提交的 v10–v13 运行状态：每次模型调用一条记录、计费台账和 `prepared.json`，以确定性归档保存，并附每个成员的 SHA-256 清单。 |
| `tools/pack_model_calls.py` | 维护者工具，用于从 catslog 检出中打包 `model-calls/`。 |
| `EXTRACTION_MANIFEST.json` | 480 个提取文件中每个文件的源路径、源版本以及提取前后的 SHA-256。 |

每个套件目录都有 `README.md`（结果和复现方法）和 `FAILURE-MODES.md`（协议、假设、检验方法和结果解读规则，都在第一次调用模型之前写定，事后的偏差另行登记）。`analysis_*.json` 存放数字，`per_prompt*.jsonl` 中每次模型调用对应一条评分记录。

## 本仓库内可运行的内容

| 层级 | 命令 | 依赖 | 检查内容 |
|---|---|---|---|
| 1. 数字 | `python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py` | Python | 52 项检查：24 个主要产物存在且 SHA-256 与记录一致；表 1–14 和图 3 中每个主要数字都能对上。 |
| 2. 机制 | `python3 -I reproduction/selfcheck.py` | Python、Go ≥ 1.25、git | 清单校验通过（480 个文件）；归档的桥接程序分别用两个登记过的编码器版本链接 `core/` 编译后，逐字节重新生成 v13 协议的全部 204 个 `closure_app2` 上下文；归档的 `step_replay.py` 把 block S 的每份计划送入未改动的守卫代码重放，逐字节复现 `step_replay.json`，从而重新推导出逐步守卫的计数（25/48、7/48）。`catslog-memory-bench/` 归档与其清单一致（17,809 个文件），自带的离线测试通过；Pareto 审计读取的其中四个分析文件，SHA-256 与审计记录的一致；论文 LoCoMo 表的每一行都由各自 1,986 条逐题评分重新推导，表中（中英文）每个单元格都与分析文件一致；两条 LoCoMo-Plus n = 80 前沿的每一组都由其 80 条评分重新推导，审计各行与之一致。 |
| 3. 分析 | `python3 -I reproduction/run.py replay` | Python、Go ≥ 1.25 | 在临时目录中搭建 catslog 布局，恢复归档的模型调用，用未改动的运行脚本跑完 v10、v11、v12、v13 的每个分析步骤。每个步骤写出的文件都与已提交的文件相同，v10 和 v11 的 `prepared.json` 也被原样重新生成。报告：`replay_report.json`。 |
| 4. 链路 | `python3 -I reproduction/run.py wire v13` | Python、Go ≥ 1.25、空闲的 3500 端口 | 全新运行一次 `unified.py all` 和 `analyze`（表 1–2）：全部 2,175 个请求经 HTTP 走归档的计费代理，到达重放模式下的 `gateway/router.py`。每个 prompt 都必须命中归档，输出必须与已提交的文件相同。 |
| 5. 守卫 | `python3 -I reproduction/guard_parity.py` | Python、Go ≥ 1.25 | 在 block S 的 480 个单元和 60 份标准计划上，对 `g_any`、`g_local` 以及基于标准边和生成边的 `g_dep`，`core/guard` 与归档运行脚本中的守卫（`unified.guard_blocks`）拦截的调用和触发记录完全一致。另有一个扩展（任务范围守卫，不在论文中）做事后重放。报告：`guard_parity_report.json`。 |
| 6. 答案 | `uv run reproduction/locomo_rescore.py` | Python、uv、git，首次运行需联网 | 在固定版本上克隆公开的 LoCoMo 与 LoCoMo-Plus 数据集并校验其 SHA-256。`tab:locomo` 背后的每条 LoCoMo 评分（3 × 1,986）都等于上游 F1 评分器作用于归档答案的结果；每条 LoCoMo-Plus n = 80 评分（640 条）都带有由其归档答案构造的评判提示的摘要。报告：`locomo_rescore_report.json`。 |
| 7. 在线 | `python3 -I reproduction/run.py live SUITE DIR --config my-router.json` | Python、Go ≥ 1.25、模型服务密钥 | 用真实模型运行一个套件，并把新的分析结果与已提交的结果对比（见下文）。 |
| 8. 存储 | `cd pgstore && go test ./... && go run ./cmd/pgstore-eval` | Go ≥ 1.25、PostgreSQL | 在参考存储上检验存储层保证，见 [`pgstore/README.zh-CN.md`](../pgstore/README.zh-CN.md)。 |
| 9. 论文 | 对 `paper/*.tex` 运行 `pdflatex`（英文）或 `xelatex`（中文），再运行 `bibtex` | TeX Live | 英文稿使用标准 `article` 文档类，中文稿需要 `xeCJK` 和 `ctex`。PDF 已提交在仓库中。 |

所有报告都是确定性的，重复运行得到的报告逐字节相同。

## 重跑实验

各套件的运行脚本（`*.py`、`run.sh`）是 catslog 原始文件的**逐字节归档**。其中很多脚本在执行任何操作之前，会先核对自身和相邻文件的 SHA-256，因此从不修改它们。它们要求 catslog 的布局：本目录叫 `acceptance-artifacts/`，编码器在 `internal/knowledge` 并用 `git show <rev>` 构建，另外还需要未提交的 `work*/` 运行状态。`run.py` 只靠本仓库就能搭出这一布局：编码器来自 `core/`（`d8613e7` 版本另加 `encoders/` 中的补丁），放在运行脚本查找构建缓存的位置；运行状态来自 `model-calls/`。

**在线运行基准（AgentAction-Bench v10–v13）。** 使用你自己的模型服务密钥：

```bash
cp reproduction/gateway/router.example.json my-router.json   # 为每个别名填入服务商的模型 ID
export DEEPSEEK_API_KEY=... ZHIPU_API_KEY=...
python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json --smoke   # 先跑少量调用
python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json           # 表 1–2
```

`live` 会搭好目录树，在任何调用之前说明原始花费并请你确认，然后在该套件登记的端口上启动 `gateway/router.py` 和归档的计费代理，用未改动的运行脚本跑完套件的各个步骤。最后它把新的分析结果与已提交的结果对比（每个登记检验的计数、Holm 校正后的 p 值和方向，以及每条解读规则的结论），写出 `runs/v13/compare_v13.json`。中断后重新运行同一条命令即可续跑，已完成的调用缓存在运行目录中；`run.py compare SUITE DIR` 只重做对比。服务商会更新同一 ID 背后的模型，因此应期待结果方向一致，而不是计数完全相同。如何评测其他模型，或如何对着重放路由零成本地走通整条在线链路，见 [`gateway/README.md`](gateway/README.md)。

**LoCoMo。** `catslog-memory-bench/results/locomo/` 收录了 `tab:locomo` 背后的分析文件，以及表中每一行各 1,986 题的逐题预测与评分：Flat RAG 在 `flat-rag-8k/`，Diary-Only 与 Dual 在冻结运行 `full-02/`。第 2 层用这些评分重新推导全部三行，并把表中每个单元格与分析文件对照；第 6 层把每条评分与归档答案对照。未给出答案的问题记 0 分：Diary-Only 1,986 题中 208 题（均为超时），Dual 10 题（9 题超时、1 题运行错误）。Flat RAG 的代码归档在 `locomo-flat-rag-8k/runner/`，但它依赖源仓库中没有的固定版本 wheel 包和分块向量索引，因此用于说明方法，不能原样重跑。

**LoCoMo-Plus。** `catslog-memory-bench/results/locomo-plus/` 收录了帕累托审计中两条 LoCoMo-Plus 前沿（推理强度 `none` 与 `low`）背后的两次 n = 80 运行。第 2 层校验这两个分析文件正是审计读取的文件，并用每组 80 条 qwen4-max 评分重新推导各组的准确率及分类准确率；第 6 层把每条评分与它所评判的答案绑定（见 [ARCHIVE.md](catslog-memory-bench/ARCHIVE.md)）。

**其他套件**（v8、v9、边生成、`p1-live-eval/`、`arch-hardening/`）连同分析结果一起归档，论文从中引用的数字在第 1 层校验；但重跑它们的运行脚本仍需要 `buildsense-ai/catslog` 的 `443fba3` 检出。443fba3 缺少的两个 LongMemEval 共享辅助文件 `p1-live-eval/longmemeval/proxy.py`（计费代理）和 `common.py`（共享设置与代理客户端）已在 catslog `55077df` 中恢复，并收录于本仓库；第 2 层校验它们的 SHA-256 与归档驱动脚本在运行时固定的哈希一致。仍缺一个输入：`p1-live-eval/longmemeval/subset.json`，即 52 道 LongMemEval 诊断题（SHA-256 `13f1ad56…`，由 Pareto 审计固定）。留出的 100 题（`heldout_subset.json`）完整，因此该研究可以重跑；52 题的研究（`ag_runner.py`，以及未指定题目 ID 时的 `dual_v2.py` 与 `dual_v2p.py`）和读取该子集的分析脚本无法重跑，但它们的归档输出与分析文件是完整的。`arch-hardening/closure-aware-branch/run.sh` 要在 PostgreSQL 17 上驱动完整的 CatsLog 服务；第 8 层在 `pgstore/` 上检验同样的保证。
