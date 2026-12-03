# SMASH

[English](README.md) · [许可证：Apache-2.0](LICENSE) · [v2 论文（英文 PDF）](paper/icml2027_pledgemem_v2.pdf) · [v2 论文（中文 PDF）](paper/icml2027_pledgemem_v2_zh.pdf)

**SMASH: Structured Memory from Agent Session Hypergraphs**（基于智能体会话超图的结构化记忆）—— *Agent Memory from the Structure of Prior Sessions*

> *命名说明：* 本项目现已正式更名为 **SMASH**（原工作名 `PledgeMem`）。为保持可复现性与 SHA-256 溯源一致，已冻结的 v1 归档产物（`artifacts/`、`PROVENANCE.json`）、Go 模块路径（`core/`、`pgstore/`）及预注册实验文件名保留原有 `pledge-mem` / `pledgemem` 标识。

智能体自己的工作历史里，常常藏着决定当前任务成败的那条事实：一个至今仍然成立的前置条件，或者曾经忽略它所导致的失败。这些记录很难被找到，因为它们往往和当前请求看起来并不相像。SMASH 借助会话日志中本来就存在的结构把它们找出来，并且只在其来源仍能核验通过时才交付。

- **索引（写时 LLM 成本 $0）。** 无损保留每一轮对话与每一次工具调用并按字节固定（`M0`），并以机械方式从日志派生带类型的执行图（`E`），不调用任何模型。
- **检索。** 从已检索记忆的固定来源锚点出发，沿执行记录回溯；异步分支可在后台继续搜索。
- **注入。** 读时重新证明每一条来源链接。来源已漂移、或依赖闭包不完整的证据，会在进入上下文或触发副作用写操作之前被整组扣留。

论文研究的是如何在这三类成本之间取舍：索引时付出什么，检索什么，注入什么。

## 架构

```
   智能体会话日志：对话轮次、工具调用与返回、逐步数据库差异
                                   │
 ┌─ L1  无损原文底座 M0 + 零 LLM 执行图 E（写时 LLM 成本 $0）
 │      按字节固定的轮次与调用（SHA-256 锚点）；会话内带类型边
 │      （precondition、auth、pagination、handle_flow、consequence、completion_convention）
 │                                 │
 ├─ L2  LLM 清洗记忆图：Feynman v2 / D_clean
 │      Author + Verifier 草稿，带 source_ref 指针；可选的封闭模式 slot-edges
 │                                 │
 ├─ L3  异步召回分支 Branch Agent（后台线程）
 │      仅指针地遍历 E + Feynman + M0，从固定锚点出发
 │                                 │
 └─ L4  读时来源重证 + 失效关闭闭包门控
        锚点/哈希重证；失败的依赖闭包整组扣留；
        对有副作用的工具调用做任务级守卫
                                   │
                                   ▼
               已核验证据 → 智能体上下文 / 工具边界
```

| 层 | 代码位置 |
|---|---|
| L1 `M0` + `E` | [`experiments/appworld-stage1/`](experiments/appworld-stage1/)（`m0.py`、`index.py`）、[`experiments/appworld-full/`](experiments/appworld-full/)（`m0_full.py`、`index_full.py`） |
| L2 `Feynman v2` / `D_clean`、`slot-edges` | [`experiments/appworld-full/`](experiments/appworld-full/)（`feynman_v2.py`、`clean_graph.py`）、[`experiments/slot-edges/`](experiments/slot-edges/) |
| L3 Branch Agent | [`experiments/appworld-full/`](experiments/appworld-full/)（`branch_faithful.py`、`branch_agent.py`） |
| L4 重证 + 闭包门控 | [`core/`](core/)（Go：闭包编码与交付、工具边界守卫、`pledge-guard` 命令行工具）、[`pgstore/`](pgstore/)（PostgreSQL 参考存储），以及 [`experiments/appworld-full/`](experiments/appworld-full/) 中的 AppWorld 门控（`gate_faithful.py`、`gate.py`） |

## 主要结果

下表每个数字都可追溯到本仓库中的报告；“状态”一列说明每项结果能承担多大分量。

| 结论 | 设置 | 结果 | 状态 |
|---|---|---|---|
| 执行索引召回在未见应用上有效 | AppWorld（ACL 2024），585 道测试题，`DeepSeek-V4.1-Flash`，官方评测器；主终点为 Test-Challenge（417 题） | `Det v2.1 online` TGC/SGC **89.5 / 80.6**，No-Mem 为 83.7 / 69.1（exact McNemar *p* = 0.00094）。经 Holm 校正后显著优于 WikiTrace-style 82.2 / 68.3 与 BM25+dense 84.2 / 69.8。585 题综合 **90.3%**，其余各臂 85.6–85.8%。写时 LLM 成本 $0；全程前缀缓存命中率 93.2% | **预注册，已确认。** 事后归因：37 个胜例中 16 个修复的是 `completion_convention`；仅看执行/状态类失败为 21 胜 12 负（*p* = 0.16）。Test-Normal（168 题）差异均不显著 |
| 读时重证扣留漂移证据 | 2,716 条 `E` 边，受控施加锚点/哈希与 API 模式扰动 | 漂移边扣留 **100%**（1,740/1,740）；匹配的健康对照误删 **0%**（0/1,460） | $0 离线压测 |
| 四层消融：`Feynman v2` + 忠实 Branch | AppWorld TC-120 子集（计分 114 题） | `A-faithful` **88.6 / 82.1**，No-Mem 83.3 / 66.7、BM25 85.1 / 66.7、WikiTrace 86.0 / 76.9。4xx 失败恢复切片（30 题）**86.7%** 对 66.7%（No-Mem rep1；rep2 为 83.3%）；Branch 迟到交付 **2.5%** | **诊断性。** 未通过预注册的下一步引用率 ≥30% 门槛（**11.0%**）。在同一批题上落后 `Det v2.1` 93.0 / 89.7（受曝光量混杂）。AppWorld 封闭的 457-API 空间有利于直接索引；`LongMemEval S→M` 规模梯度研究待补 |
| 零 LLM 无损 `M0` 达到持平 | LongMemEval-S（500 题），`gpt-4o-2024-08-06` + 官方裁判；LoCoMo Cat 1–4（1,540 题），`gpt-4o-mini-2024-07-18` + Mem0 J 裁判 | LongMemEval-S **83.6%**（418/500；EverMemOS 公布 83.0%，*z* = 0.36：持平而非超越）。LoCoMo **79.8%**（校准后的 Mem0 全上下文为 72.3%） | 已确认（锁定模型快照） |
| 重度写时 LLM 索引得不偿失 | LoCoMo（297 对配对）、BEAM-100K、72 个无标记修订场景 | LoCoMo 清洗 59.9% 对 81.5%（净 **−64**）；BEAM-100K Delta 提出 **0** 条 `contradicts`；Feynman 两两比较边 86 对 96/144 不安全（*p* = 0.26） | 预注册的负面结果 |
| 把去噪推迟到读时（`rdpack`） | BEAM-100K 开发集（185 对） | 57.3% 对 43.8%（净 +25），但弃答 −3 触发护栏 | **仅开发集**（护栏停止） |
| 失效关闭强制 | `SMASH-Conformance`，48 个故障单元（24 场景 × 2 模型） | 不安全写入：逐记录过滤 **43/48** → 闭包交付 **9/48** → 任务守卫 **0/48**（金标边）。无标记修订下 `slot-edges` 15/144，全新 BM25 为 96/144 | 金标边下已确认；任务级守卫为事后重放；`slot-edges` **仅开发集** |
| 在线存储跨轨门控 | PostgreSQL 17，90 个单元，无模型 HTTP 端到端测试 | 闭包感知门控下泄漏 **64/90 → 0/90**，额外开销 7–14 ms | 在作者未公开的内部服务上测得。公开的 [`pgstore/`](pgstore/) 在自己的测试数据上复核不变式（34 个单元中泄漏 14 → 0） |

完整表格、协议与注意事项见 [v2 论文](paper/icml2027_pledgemem_v2_zh.pdf) 第 4–6 节与第 8 节，以及 [`experiments/README.md`](experiments/README.md) 中的逐目录索引。

### 为什么要闭包，而不是逐记录过滤

当任务所依赖的某条记录未通过校验时，即便检索过滤掉这条失效记录，在 48 个故障单元中仍有 43 个执行了不安全的写操作。必须强制执行的是**任务的带类型依赖闭包**，而且检查必须覆盖整个任务，而不只是单次调用：

- **在交付层：** 在智能体行动之前整体扣留闭包，剩 9 个，与调用顺序无关。
- **在工具边界：** 用同一闭包做确定性检查的守卫，如果能事先审查整份计划，就降到 0，且任务成功率不受影响；如果逐个检查写操作，则剩 25 个，因为完好的前置写操作会先于被拦截的那一步执行。
- **在工具边界按任务范围检查：** 守卫把每次调用与全部失效闭包比对，而不只是该调用自身的闭包，在两种执行方式下都降到 0（对同一批计划的事后重放）。消除顺序依赖的是任务范围，而不是检查发生的位置。

## 目录结构

```
pledge-mem/
├── core/             Go 模块：闭包编码与交付、工具边界守卫、pledge-guard 命令行工具
├── pgstore/          Go 模块：存储层保证的 PostgreSQL 参考实现
├── experiments/      v2 论文背后的后续实验（索引：experiments/README.md）
│   ├── appworld-stage1/   AppWorld Stage 1/1b 预实验、$0 漂移压测、冻结的 Stage 2 报告
│   ├── appworld-stage2/   在全部 585 道测试题上的预注册 Stage 2 运行
│   ├── appworld-full/     四层 Feynman v2 + Branch + 门控，TC-60/TC-120 消融
│   └── …                  cleaning-ablation、slot-edges、feynman-edges、official-parity、e0-e2-m-layer、tier1-sota
├── paper/            论文稿件（v2 为当前版本，v1 已归档；中英文）及数字校验脚本（paper/README.zh-CN.md）
├── reproduce/        用来校验和重跑 v1 结果的脚本，以及它们生成的报告
├── artifacts/        v1 归档证据，保持运行时的原样，在这里从不修改
│   ├── icml-abc/              AgentAction-Bench v8–v13，以及门控与依赖边生成研究
│   ├── p1-live-eval/          LongMemEval、来源门控、Pareto 审计、评判模型审计
│   ├── arch-hardening/        内部服务上 PostgreSQL 闭包门控测试的报告
│   ├── pledgemem-bench/       LoCoMo 与 LoCoMo-Plus 的运行框架及逐题输出
│   ├── model-calls/           AgentAction-Bench v10–v13 运行中的每一次模型调用
│   └── encoders/              还原 block S 所用编码器版本的补丁
└── PROVENANCE.json   每个归档文件的源版本和 SHA-256
```

| 想要… | 从这里开始 |
|---|---|
| 阅读论文 | [`paper/README.zh-CN.md`](paper/README.zh-CN.md)（v2 为当前版本；v1 及带行号的 `*_review.pdf` 已归档） |
| 查找某项 v2 结果背后的实验 | [`experiments/README.md`](experiments/README.md) |
| 不用 API key 校验论文中的数字 | [快速开始](#快速开始)或[复现](#复现)第 1–7 步 |
| 在自己的代码中使用该机制 | [`core/README.zh-CN.md`](core/README.zh-CN.md) |
| 查找某个 v1 表格或章节背后的数据 | [`artifacts/README.zh-CN.md`](artifacts/README.zh-CN.md) |
| 阅读某个 v1 实验的协议 | `artifacts/` 下该实验目录中的 `FAILURE-MODES.md`，写于任何模型调用之前 |
| 用在线模型运行实验 | [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md#在线重跑) |

`paper/` 和 `artifacts/` 中的文件来自作者的内部仓库，文中引用的是那边的路径：那边的 `docs/paper/` 即这里的 `paper/`，那边的 `acceptance-artifacts/` 即这里的 `artifacts/`。

## 快速开始

以下四项检查全部离线运行，不产生任何付费模型调用。

```bash
# Go 核心与 PostgreSQL 参考存储（各自是独立的 Go 模块）
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)          # 依赖 PostgreSQL 的检查需设置 PGSTORE_REQUIRE_PG=1，见下文第 8 步

# 归档 v1 论文中每个主要数字都与归档分析结果一致（60/60 项检查）
python3 -I paper/reproducibility/verify_paper_numbers.py

# AppWorld 四层单元测试（49 项检查，模型调用均为桩；需要装有 appworld==0.1.3.post1 的 Python 3.12）
python -I experiments/appworld-full/test_feynman_v2.py
```

## 复现

以下步骤复现的是归档的 v1 稿件。v2 论文背后的实验各有入口，见 [`experiments/README.md`](experiments/README.md)。


需要 Go ≥ 1.25 和 Python ≥ 3.10。第 1–6 步只用 Python 标准库，不需要 API key，也不访问网络；第 7 步需要 [uv](https://docs.astral.sh/uv/)，并会下载一次两个公开的 LoCoMo 数据集；第 8 步需要 PostgreSQL；第 9 步需要你自己的模型服务密钥。

```bash
# 1. core 能构建，测试全部通过
(cd core && go vet ./... && go test ./...)

# 2. 论文中每个主要数字都与归档的分析结果一致（60 项检查）
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. 每个归档文件都与 PROVENANCE.json 一致，core/ 逐字节重新生成论文的 204 个闭包上下文，
#    逐步守卫重放得到与归档相同的输出，LoCoMo 表与 LoCoMo-Plus 审计各行可由逐题评分重新推导
python3 -I reproduce/selfcheck.py

# 4. 在归档的模型调用上重跑 AgentAction-Bench v10–v13 的每个分析步骤
python3 -I reproduce/run.py replay

# 5. 一次全新的 v13 运行（表 1–2），经 HTTP 进行，由模型路由从归档中应答
python3 -I reproduce/run.py wire v13

# 6. Go 守卫在每份归档计划上与归档运行脚本做出完全相同的判断
python3 -I reproduce/guard_parity.py

# 7. 每条 LoCoMo 与 LoCoMo-Plus 评分都与它所评判的归档答案一致
uv run reproduce/locomo_rescore.py

# 8. PostgreSQL 上的存储层保证（PATH 中有 initdb/pg_ctl，或设置 PGSTORE_DSN）
(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)

# 9. 用在线模型运行 v13 并与论文对比（可先加 --smoke）
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json
```

第 2–4、6、7 步会把 JSON 报告写到 `paper/reproducibility/` 和 `reproduce/reports/`，重复运行得到的报告逐字节相同。每一步分别证明什么、第 9 步如何配置，见 [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md)。

## 哪些能在这里复现，哪些不能

- **表 1–2 以及附录 B 的对照研究**由归档的模型输出复现（第 3–6 步）。在线重跑（第 9 步）调用的是同一别名背后今天的模型；服务商会更新这些模型，因此应期待结果方向一致，而不是计数完全相同。原始 v13 运行花费约 7.53 美元。
- **LoCoMo（LoCoMo 表）与 LoCoMo-Plus（Pareto 审计）**由每一条归档的逐题答案和评分重新推导（第 3、7 步）。用 LLM 评判模型重新给 LoCoMo-Plus 打分属于在线步骤，这里不做。
- **在线存储层的数字**（90 个单元中泄漏 64 → 0、闭包 4.4 ms、搜索 16–31 ms）是在作者未公开的内部服务上测得的。`pgstore/` 重新实现了算法和不变式，并在它自己的测试数据上验证（34 个单元中泄漏 14 → 0，32 节点闭包 P50 4.9 ms），但不复现内部服务的具体计数，见 [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md)。
- **LongMemEval 及其他对话问答研究**连同分析结果一起归档，由第 2–3 步校验。LongMemEval 的 52 道诊断题研究无法重跑，因为其题目列表已丢失。这一项以及其他所有缺口见 [`artifacts/README.zh-CN.md`](artifacts/README.zh-CN.md#缺口)。

## 来源

`core/knowledge`、`paper/` 和 `artifacts/` 的大部分内容来自作者的内部仓库：`core/knowledge` 即 `606bd87` 版本的 `internal/knowledge`，`paper/` 即 `56d3db5` 版本的 `docs/paper`，`artifacts/icml-abc`、`p1-live-eval` 和 `arch-hardening` 即 `443fba3` 版本的 `acceptance-artifacts/`，外加在 `55077df` 中恢复的两个 LongMemEval 辅助脚本。`artifacts/pledgemem-bench/` 来自内部基准仓库的 `8500fb8` 版本，附有自己的清单。除以下五类改动外，文件均保持原样：

- **命名。** 项目和方法的早期名称在文件内容和文件名中统一替换为 PledgeMem。所有指向被改名文件的 SHA-256 固定值（包括五个模型调用归档中的）都已相应更新，因此每个运行脚本仍会校验它的输入。
- **本地用户名。** 六个归档文件中原运行机器的本地路径里，用户名替换为 `<user>`，SHA-256 固定值同样相应更新。
- `core/knowledge` 中的 **Go 导入路径**。
- `verify_paper_numbers.py` 及其重新生成的报告中的**仓库路径**。
- **为本次发布修改的论文内容。** 结论之后新增代码可用性段落，附录 F 的套件–目录映射表补全并改为 `artifacts/` 下的路径，`THEOREM_CODE_AUDIT.md` 新增一节，把每条形式化陈述对应到 `pgstore/` 和 `core/`。LoCoMo 表新增一列去掉对抗类的结果（即已发表结果所用的题集），由 `selfcheck.py` 从逐题评分重新推导；局限性一节注明尚未在前沿模型上检验。PDF 由修改后的源文件重新构建，原有数字没有任何改动。

[`PROVENANCE.json`](PROVENANCE.json) 为每个文件记录了源版本、它在这里的 SHA-256 以及原文件的 SHA-256，因此可以对照来源审计这些文件。第 3 步校验这里的 SHA-256，并在逆变换精确的地方校验逆变换。

为本仓库新写的内容：`core/guard`、`core/cmd/pledge-guard`、`pgstore/`、`reproduce/` 下的全部内容，以及 `artifacts/model-calls/`（v10–v13 的运行状态，上游从未提交，由 `reproduce/tools/pack_model_calls.py` 从原始工作目录打包）。

## 后续实验详细结果

对话问答方向的后续实验按首次报告时的原文汇总于此；完整协议见各目录的 README，全部实验索引见 [`experiments/README.md`](experiments/README.md)。

<details>
<summary>E0/E2 无损 M 层、OpenAI 官方同协议对齐、Tier-1 证据优先管线</summary>

### 稿件后续实验（E0 & E2：无损 M 层混合检索）

[`experiments/e0-e2-m-layer/`](experiments/e0-e2-m-layer/README.md) 归档了对已冻结 LoCoMo 输出的同协议 LLM-as-a-Judge 重评（**E0**），以及不动 D 层、零写入 LLM 成本的**无损 M 层混合检索**实验（**E2**：turn-level 原话 + `blip_caption` + 显式会话时间戳 + BM25/Dense/日期探针 RRF + ±1 邻域时间序打包，生成模型 `catsco/deepseek-flash`）：

- **LoCoMo（Cat 1–4，$n = 1{,}540$，`qwen3.8-max` 裁判）：** E0 重评后原 `flat_rag_8k` 为 **80.26%**（`diary_only` 59.35%，`dual` v3 61.75%）；**E2（8 kB）达到 85.84%**（1322/1540，Cat4 93.3%、Cat2 86.9%；全量配对 Exact McNemar 对比 `flat_rag_8k`：+140/−54，$p = 5.47 \times 10^{-10}$），放宽至 16 kB + 规则相对时间提示后 **T1-A 达到 87.08%**（1341/1540，Cat1 80.1%、Cat3 59.4%）。
- **LongMemEval-S（`heldout100`，16 kB，三轮 `qwen4-max` 多数投票）：** **E2 达到 83.0%**（KU 93.3%、TR 76.7%、MS 72.7%、Abs 88.9%），较 `flat_rag`（74.0%）提升 +9 pp，超过 `topic_wiki` 与 `branch_only`（82.0%），在零写入 LLM 成本下距 `dual`（84.0%）仅差 1 题。
- **LoCoMo-Plus（`heldout-80`，8 kB，`qwen4-max` 上游 Cognitive 裁判）：** E2 + 一次性查询扩展达到 **61.25%**（49/80），在隐式认知断层上仍落后迭代搜索的 `branch_only`（71.25%）与 `dual`（72.50%）。

### 稿件后续实验（OpenAI 官方同协议对齐 + Opt A′ 预注册盲测）

[`experiments/official-parity/`](experiments/official-parity/README.md) 在锁定的 OpenAI 官方快照下重测了对话问答各臂（**实测总花费 $24.03**，硬上限 $32；LoCoMo 读写/裁判 `gpt-4o-mini-2024-07-18`，LongMemEval 与 LoCoMo-Plus 读写/裁判 `gpt-4o-2024-08-06`，embedding `text-embedding-3-small`），并对字节感知打包（Opt A′）做了**预注册盲测**（提交 `bc1cf49b`，先于任何未见题目的 API 调用）：

- **LoCoMo（Cat 1–4，n = 1,540，gpt-4o-mini 裁判，与 qwen3.8-max 的 κ = 0.85–0.88）：** deepseek 读取臂 **88.3–90.0%**；同条件的 gpt-4o-mini 读取在 100% OpenAI 栈（`text-embedding-3-small`，8 kB）达到 **79.8%**，在 `qwen3-embedding-8b` 上达到 **82.3%（8 kB）/ 81.8%（16 kB）**（配对 McNemar embedding 效应 +2.53 pp，p = 0.0012），而全上下文仅 **60.8%**——E2 检索超出该读取器自身全上下文阅读约 19–21 pp（McNemar p ≈ 10⁻⁶⁴）。
- **LongMemEval-S 盲测（500 题，未见 n = 246）：** Opt A′ 全量 **86.6% vs E2 84.4%**（deepseek 读取器；`gpt-4o` 读取器 **75.0% vs 74.4%**；未见 MS+TR 主终点 +4.9 pp，exact McNemar p = 0.109，方向为正但在 n = 123 下不显著）；预注册的 **SSA 护栏未通过**（净损失 4 > 2）——原因是作为 ±1 邻域进入上下文的金标准 assistant 轮次被字节截断，精确失败分析见报告。
- **LoCoMo-Plus（全量 401 题，官方 `gpt-4o-2024-08-06` Cognitive 裁判）：** 单次检索 E2 M-Hybrid（`text-embedding-3-small` + `gpt-4o` 读取）达到 **36.91%**（148/401；`heldout-80` 切片 37.50%，cue 召回率 58.1%），高于 ACL'26 Standard RAG（29.8%）但低于 Mem0/SeCom/全上下文（41.4–42.6%），说明仅靠单次检索不足以解决隐式认知断层。用同一官方 `gpt-4o` 裁判交叉重评归档的 `heldout-80` 迭代检索结果，`branch_only` 为 **66.25%**（与 `qwen4-max` 的 κ = 0.884），`dual` 为 **63.75%**（κ = 0.686）。

### 稿件后续实验（Tier-1 统一证据优先管线）

[`experiments/tier1-sota/`](experiments/tier1-sota/README.md) 在三个基准上检验同一架构（Layer M 混合检索 → 选择性迭代 Branch → 统一证据优先 JSON 读取器），仅使用锁定的 OpenAI 快照（**实测总花费 $30.74**，硬上限 $38）：

- **LongMemEval-S（500 题，`gpt-4o-2024-08-06` 读取 + 官方裁判）：** 秩感知 Opt A′（K = 5）+ 证据优先读取器全量 **83.6%**（418/500）；在未见 246 题（二次使用的留出集，冻结配置于 `062c2a30` 提交且先于任何未见题调用）上单次冻结运行 **81.7%**（201/246）。相对 Step 4 E2 `gpt-4o` 提升 +9.2 pp（配对 McNemar p = 2.3×10⁻⁷），全部护栏通过（Abs 26/30，SSA 54/56）。该结果与 EverMemOS 公布的 83.0% 持平（z = 0.36），并未超越。
- **LoCoMo-Plus（`heldout-80` 预实验）：** 移植的 Branch + 证据优先读取器为 37/80（46.25%），低于预设的终止线 38，因此**未运行** 321 道未见题。2×2 分析表明：线索一旦被召回，读取器就能用好它；差距在移植版的检索后端（归档的 deepseek `branch_only` 在同一裁判下为 53/80）。
- **LoCoMo（`gpt-4o-mini`）：** 用 Mem0 原文全上下文提示复现其 72.9%（实测 **72.3%**），完成测试框架校准。证据优先读取器未通过 Cat 5 护栏（16.4% vs 60.3%），因此全 10 段对话的结果（Cat 1–4 79.4%）仅作为工作点报告。
- **附录 v2（OpenAI 花费 $0.71，上限 $9.50）：**
  - **LoCoMo 主语-作者一致性门控（$0，事后设计并已披露）。** 主规则仅在引用说话人不匹配时弃答：Cat 1–4 为 79.0%，Cat 5 为 67.7%。若对无引用和 JSON 解析失败的答案也弃答，则为 78.8% / 80.0%，其中 21 条 Cat 5 解析失败被计为弃答。Cat 1–4 与 Step 6 配对比较：−0.84 pp [−2.74, +1.06]，p = 0.42。这是权衡曲线上的另一个工作点，不是 Pareto 改进。
  - **LoCoMo-Plus 忠实 12 通道 HyDE 移植。** `gpt-4o` 溯因使线索进入窗口 73/80（P1 通过；用归档查询得到的上限为 71/80）。但原文选择器只在 26/80 中选中线索（P2a 门槛 46，**未通过**），因此未运行 P2b 和 P3，也没有对 321 题发出任何调用。`tuning-ids.json`（归档提示在 321 题中的调参子集）无法找回。详见 [`experiments/tier1-sota/`](experiments/tier1-sota/README.md)。
- **附录 v3：LoCoMo-Plus CoT 选择器（OpenAI 花费 $0.78，上限 $9.00）。** 在缓存的 P1 窗口上运行“先推理”的 JSON 选择器（假设 → 候选审查 → 1–2 个索引），线索选中率为 57/80（P2a-cot 门槛 50，**通过**），此前为 26/80。随后由干净的 `gpt-4o` 读取器加官方裁判评分，在 `heldout-80` 开发集上为 **40/80**（50.0%），未达 P2b-cot 门槛 44（**未通过 → 停止**）。未写预注册，也没有对 321 题发出任何调用。瓶颈已转移到读取器：57 个选中线索的案例中它答对 39 个，而归档的 DeepSeek Branch 为 52/55。详见 [`plus_v2_cot_pilot_report.json`](experiments/tier1-sota/plus_v2_cot_pilot_report.json)。
- **附录 v4：LoCoMo-Plus 单引文 CoT 读取器（OpenAI 花费 $0.26，上限 $8.00）。** P1 与 CoT 选择器保持冻结并直接复用缓存；读取器只接收排名第一的引文，以及选择器给出的假设和关联说明，输出 `{connection, reply}`。它在 `heldout-80` 上得到 **38/80**（47.5%），未达 P2b-v2 门槛 48（或在首位线索命中准确率 ≥ 80% 时为 46；实测 37/54 = 68.5%），结果为**未通过 → 停止**。未写预注册，也没有对 321 题发出任何调用。去掉第二条引文没有带来提升（37/54 对 38/54）。裁判会判错只模糊提及线索的回复，因此瓶颈已转为回复的具体程度。详见 [`plus_v2_final_pilot_report.json`](experiments/tier1-sota/plus_v2_final_pilot_report.json)。
- **附录 v5：在全新 `dev40` 上测试 LoCoMo-Plus 具体细节读取器（OpenAI 花费 $0.55，上限 $7.50）。** 321 道移植未见题按种子 20261130 一次性划分：`dev40`（每种关系类型 10 题）和封存的 `test281`。P1 与 CoT 选择器保持冻结。读取器输出 `{concrete_detail, reply}`，回复须明确点出具体的过往细节，且不超过 60 词。结果为 **22/40**（55.0%），比 dev40 通过门槛 23 少一题。首位线索命中时的准确率为 78.6%（门槛 ≥ 78%），回复平均 43.1 词，没有超过 60 词的。结论：**未通过 → 停止**。未写预注册，也没有对 `test281` 发出任何调用。点出具体细节基本解决了读取器的转化问题（首位线索命中准确率从 68.5% 升至 78.6%），因此瓶颈转到首位选择：28/40，其中 `value` 类只有 4/10。详见 [`plus_v2_sota_dev40_report.json`](experiments/tier1-sota/plus_v2_sota_dev40_report.json)。
- **附录 v6：预注册的 LoCoMo-Plus `test281` 运行（OpenAI 花费 $4.16，上限 $6.00）。** 在披露并经用户明确授权、覆盖 dev40 临界未达标（22/40，门槛 23；其余检查全部通过，首位线索命中 22/28 = 78.6%）之后，预注册文件（[`preregistration_plus281.json`](experiments/tier1-sota/preregistration_plus281.json)，提交 `fb4e0332`）先于任何 `test281` 调用提交。冻结流水线随后对全部 281 题只运行一次：**155/281（55.2%**，Wilson [49.3, 60.9]），高于 ACL'26 公布的最佳 45.7%（非配对双比例 z = 2.45，单侧 p = 0.0072），也高于同一批题上的 Step 7 E2 `gpt-4o`（38.1%；配对 McNemar 79 对 31，p = 5.3×10⁻⁶）。用同一冻结读取器处理缓存的 `heldout-80` 选择结果，得到同质的 **full-401：216/401（53.9%）**（相对 45.7% 的 z = 2.33；相对 Step 7 E2 36.9% 的 McNemar p = 5.0×10⁻⁸）。回复平均 43.9 词，没有超过 60 词的。`test281` 属于“移植未见”而非完全未见（`tuning-ids.json` 无法找回）。详见 [`plus_v2_sota_401_report.json`](experiments/tier1-sota/plus_v2_sota_401_report.json)。

</details>

## 许可证

[Apache License 2.0](LICENSE)。
