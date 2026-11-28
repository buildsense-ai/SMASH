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
| `encoders/` | 从 `core/knowledge`（catslog `606bd87`）还原到 block S 所用编码器 `d8613e7` 的补丁，附每个文件的 SHA-256。 |
| `selfcheck.py` | 仓库自检（见下文）。 |
| `EXTRACTION_MANIFEST.json` | 478 个提取文件中每个文件的源路径、源版本以及提取前后的 SHA-256。 |

每个套件目录都有 `README.md`（结果和复现方法）和 `FAILURE-MODES.md`（协议、假设、检验方法和结果解读规则，都在第一次调用模型之前写定，事后的偏差另行登记）。`analysis_*.json` 存放数字，`per_prompt*.jsonl` 中每次模型调用对应一条评分记录。

## 本仓库内可运行的内容

| 层级 | 命令 | 依赖 | 检查内容 |
|---|---|---|---|
| 1. 数字 | `python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py` | Python | 52 项检查：24 个主要产物存在且 SHA-256 与记录一致；表 1–14 和图 3 中每个主要数字都能对上。 |
| 2. 机制 | `python3 -I reproduction/selfcheck.py` | Python、Go ≥ 1.25、git | 清单校验通过（478 个文件）；归档的桥接程序分别用两个登记过的编码器版本链接 `core/` 编译后，逐字节重新生成 v13 协议的全部 204 个 `closure_app2` 上下文；归档的 `step_replay.py` 把 block S 的每份计划送入未改动的守卫代码重放，逐字节复现 `step_replay.json`，从而重新推导出逐步守卫的计数（25/48、7/48）。 |
| 3. 论文 | 对 `paper/*.tex` 运行 `pdflatex`（英文）或 `xelatex`（中文），再运行 `bibtex` | TeX Live | 英文稿使用标准 `article` 文档类，中文稿需要 `xeCJK` 和 `ctex`。PDF 已提交在仓库中。 |

两份报告（`paper/reproducibility/verification_report.json`、`selfcheck_report.json`）都是确定性的，重复运行得到的报告逐字节相同。

## 重跑实验本身

各套件的运行脚本（`*.py`、`run.sh`）是 catslog 原始文件的**逐字节归档**，有意没有改成适配本仓库的布局。其中很多脚本在执行任何操作之前，会先核对自身和相邻文件的 SHA-256，任何改动都会触发这些检查。因此这些脚本：

- 按 catslog 的目录布局解析路径：本目录在那里叫 `acceptance-artifacts/`，编码器在 `internal/knowledge`；
- 通过 `git show <rev>:internal/knowledge/...` 构建登记版本的 Go 编码器，这需要 catslog 的 git 历史；
- 通过 `p1-live-eval/longmemeval/proxy.py`（一个 OpenAI 兼容网关）调用模型，密钥从 `CATSLOG_EVAL_PROVIDER_KEY` 读取。各套件的 README 写明了所用端口、模型和记录在案的花费。

如需离线重跑某个套件（重新生成测试数据、运行自检、对缓存输出重新评分）或在线重跑，请检出 `buildsense-ai/catslog` 的 `443fba3` 版本（`icml-abc/action-bench-v13-unified/step_replay.py` 除外，它可以直接在本仓库运行，见第 2 层），然后在 `acceptance-artifacts/<suite>/` 下按该套件的 README 操作。`arch-hardening/closure-aware-branch/run.sh` 还需要本地的 PostgreSQL 17，因为它要驱动完整的 CatsLog 服务。

审阅论文时请用第 1、2 层。它们能证明归档的数字就是论文中的数字，并且 `core/` 正是生成模型所见上下文的代码。
