# SMASH

[English](README.md) · [论文（英文 PDF）](paper/smash.pdf) · [论文（中文 PDF）](paper/smash_zh.pdf) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs**（基于智能体会话超图的结构化记忆）—— *Agent Memory from the Structure of Prior Sessions*。

决定当前任务成败的关键信息，往往藏在 agent 过去的工作记录里：一条至今有效的前置条件，或上次忽略它之后踩过的坑。这类记录和当前 prompt 表面上并不相似，单纯靠文本检索很容易漏掉。SMASH 以 **零写时 LLM 成本（$0）** 直接索引会话日志里天然存在的执行结构，沿着固定的来源锚点回溯检索，并在读时核验来源与依赖闭包——只要核验失败，就整组扣留。

- **索引（写时 LLM 成本 $0）：** 原样留存每一轮对话与工具调用（按字节固定为 `M0`），直接从日志机械构建带类型的会话内执行图（`E`）。
- **检索：** 从已召回记忆的固定来源锚点出发，沿执行图回溯关联证据，可选配后台线程运行的仅指针异步分支（Branch Agent）。
- **注入（失效关闭）：** 读时重新校验每一条来源链接；来源漂移或依赖闭包不完整的证据，会在进入上下文或放行写操作前整组拦截。

## 快速开始

依赖 **Go ≥ 1.25** 和 **Python ≥ 3.10**（仅用标准库）。以下命令全部离线运行，不消耗任何 API 额度。

```bash
# 1. Go 核心库（闭包编码、交付与工具边界守卫）及 PostgreSQL 参考存储
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)          # PostgreSQL 相关测试需设置 PGSTORE_REQUIRE_PG=1（见下文第 8 步）

# 2. 核对主稿全部核心指标、闭环生命周期契约（M1-M4）及归档一致性套件全部 60 项数字
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
# -> Summary: 54/54 v2 checks passed
python3 -I paper/reproducibility/verify_paper_numbers.py
# -> Summary: 60/60 checks passed -> paper/reproducibility/verification_report.json

# 3. AppWorld 四层架构离线单元测试（49 项检查，模型调用均打桩；
#    需 Python 3.12 及 appworld==0.1.3.post1）
python -I experiments/appworld-full/test_feynman_v2.py
# -> 49/49 passed
```

想把闭包编码器或工具边界守卫接入自己的 Go 服务？直接看 [`core/README.zh-CN.md`](core/README.zh-CN.md) 和 [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md)。

## 架构

SMASH 围绕严格单向派生的三层核心图架构（**`E`** 执行超图与压缩 checkpoint、**`M0` / `M`** 无损原文底座与可选精确切面 N:M 清洗投影、**`D`** 跨会话 Diary 与 Wiki 双视图）构建完整四阶段闭环：

```
   agent 会话日志：对话轮次、工具调用/返回、压缩 checkpoint、逐步数据库变更
                                   │
 ┌─ 1. 索引（E + M0 写时 LLM 成本 $0；受控清洗契约）
 │  E:       会话内执行超图 + 跨压缩 checkpoint 祖先链
 │  M0 / M:  无损字节锚底座 + 可选 N:M 子图收缩 / 主动式 Feynman 桥接
 │  D:       Diary（按日）与 Wiki（按主题）双视图（三跳或直连锚点、slot-edges）
 │                                 │
 ├─ 2. 检索（主线收敛 + 多轮持续发散）
 │  主循环查询 D 必披露闭包 + 将实时 tool_result 线索持续喂给异步分支
 │  后台异步 Branch Agent（仅指针遍历 E + M/M0，只排序不丢弃候选的类型化重排）
 │                                 │
 ├─ 3. 注入与守卫（失效关闭）
 │  读时来源重证 + 原子依赖闭包门控（W*_T）
 │  对有副作用的工具调用做任务级守卫
 │                                 │
 └─ 4. 四级反馈证据与跨会话引用写回
    Observed >= Delivered >= {Cited, Retained}（普通交付 != used）
    双端快照重证 session_graph_citations 将新执行记录接回历史修订
```

| 阶段 / 组件 | 代码位置 |
|---|---|
| 索引（`M0` + `E`） | [`experiments/appworld-stage1/`](experiments/appworld-stage1/)（`m0.py`、`index.py`）、[`experiments/appworld-full/`](experiments/appworld-full/)（`m0_full.py`、`index_full.py`） |
| 索引（`D` / `slot-edges` / `Feynman v2`） | [`experiments/slot-edges/`](experiments/slot-edges/)、[`experiments/appworld-full/`](experiments/appworld-full/)（`feynman_v2.py`、`clean_graph.py`）、[`experiments/beam-catslog/`](experiments/beam-catslog/)（`OKF v0.2` + `core/knowledge` $\mathrm{Cl}_T(S)$） |
| 检索（异步 Branch Agent） | [`experiments/appworld-full/`](experiments/appworld-full/)（`branch_faithful.py`、`branch_agent.py`）、[`experiments/beam-catslog/`](experiments/beam-catslog/)（`beam_catslog.py`）、[`experiments/beam-scale/`](experiments/beam-scale/)（`beam_scale.py`）、[`experiments/beam-sota/`](experiments/beam-sota/)（`beam_sota.py`） |
| 注入（重证、闭包门控与守卫） | [`core/`](core/)（Go 闭包编码、守卫、`pledge-guard` CLI）、[`pgstore/`](pgstore/)（PostgreSQL 参考存储）、[`experiments/appworld-full/`](experiments/appworld-full/)（`gate_faithful.py`、`gate.py`） |

## 主要结果

表中所有数据均可追溯到仓库内对应报告，“状态”一列标明了每项结论的证据强度。完整表格、实验协议与边界条件见 [论文主稿](paper/smash_zh.pdf)（§4–§6、§8）及 [`experiments/README.md`](experiments/README.md)。

| 核心发现 | 基准与设置 | 主要结果 | 状态 |
|---|---|---|---|
| 执行索引召回在未见应用上有效 | AppWorld（585 道测试题，主终点 Test-Challenge 417 题，`DeepSeek-V4.1-Flash`） | `Det v2.1 online` TGC/SGC **89.5 / 80.6**，No-Mem 为 83.7 / 69.1（*p* = 0.00094）；Holm 校正后显著优于 BM25+dense（84.2 / 69.8）与 WikiTrace-style（82.2 / 68.3）；585 题综合 **90.3%**；写时 LLM 成本 $0，前缀缓存命中率 93.2% | **预注册，已确认**（37 胜中 16 例修复 `completion_convention`；仅看执行/状态类失败为 21 胜 12 负，*p* = 0.16；Test-Normal 差异不显著） |
| 读时重证拦截漂移证据 | 2,716 条 `E` 边，受控注入锚点/哈希与 API 模式扰动 | 漂移边扣留 **100%**（1,740/1,740）；健康对照误删 **0%**（0/1,460） | $0 离线压测 |
| 四层消融（`Feynman v2` + Branch） | AppWorld TC-120 子集（计分 114 题） | `A-faithful` **88.6 / 82.1**，高于 No-Mem（83.3 / 66.7）、BM25（85.1 / 66.7）和 WikiTrace（86.0 / 76.9）；4xx 失败恢复 **86.7%** vs 66.7%（rep1；rep2 为 83.3%）；迟到交付 **2.5%** | **诊断性**（引用率 11.0% < 30% 门槛；在 AppWorld 封闭 457-API 空间上低于 `Det v2.1` 93.0 / 89.7；`LongMemEval S→M` 待补） |
| 非替代 `D + M0` 长程记忆召回 | `BEAM-100K`（20 组 150K-token 对话共 400 题，`DeepSeek-V4.1-Flash`） | 官方 `BEAM` **76.90%**（`dev` 76.85%、留出集 **76.95%**、非排序 9 类 **82.92%**；`AMB` 全量规约 **80.56%**），显著优于 $0 写时 `M0`-active **72.19%**（*p* = 0.0014）与平铺 47.26%；写时成本 $1.30 | **已确认**（`dev` 1–10 经 `freeze.json` 锁定后再单遍运行留出集 11–20） |
| 零外部向量 500K–1M 扩展 | `BEAM-500K` + `BEAM-1M`（70 组对话共 1,400 题，最高约 1.84M token，`DS-Flash` + 20% `GLM-5.4` 盲评） | 官方 **71.35% / 71.16%** 显著优于平铺 62.20% / 60.06%（*p* < $10^{-12}$，逾 `LIGHT` 35.9% / 33.6% 两倍）；锁定留出集（每档 500 题）对 $0 写时 `M0`-active：500K 为 70.61% vs 68.85%（*p* = 0.17），1M 为 **71.05% vs 71.96%**（−0.91 pp，*p* = 0.42，71 胜 / 104 负）；`AMB` **73.58% / 75.06%**（*事后检验，未列入 `PREREGISTRATION.md`*：合并 **74.32%** 胜 `M0`-active 72.42%，*p* = 0.0089；5 类结构题 **81.30%** vs 76.87%，*p* = $7.0 \times 10^{-6}$）；**1,398/1,400** 题返回非空闭包视图（最高 890 节点 / 1,384 边），但受贪心种子级截断（43.7% 的前 5 种子槽位被跳过且均未报告） | **已预注册；H1（对 `M0`-active）与 H2 未达成**（`dev` 1–10 锁定后单遍运行留出集 11–35；H1 仅对平铺成立；H2 留出集弃答 65.0% / 76.0% < 80% 门槛） |
| 零 LLM 无损 `M0` 达到问答持平 | LongMemEval-S（500 题，`gpt-4o-2024-08-06`）；LoCoMo Cat 1–4（1,540 题，`gpt-4o-mini-2024-07-18`） | LongMemEval-S **83.6%**（418/500；与 EverMemOS 83.0% 持平，*z* = 0.36）；LoCoMo **79.8%**（校准后 Mem0 全上下文为 72.3%） | 已确认（锁定 OpenAI 快照） |
| 重度写时 LLM 索引得不偿失 | LoCoMo（297 对）、BEAM-100K、72 个无标记修订场景 | LoCoMo 清洗 59.9% vs 81.5%（净 **−64**）；BEAM-100K Delta 提出 **0** 条 `contradicts`；Feynman 两两建边 86 vs 96/144 不安全（*p* = 0.26） | 预注册负面结果 |
| 读时去噪（`rdpack`） | BEAM-100K 开发集（185 对） | 57.3% vs 43.8%（净 +25），因弃答护栏（−3）触发停止 | **仅开发集**（护栏停止） |
| 失效关闭的闭包强制 | `SMASH-Conformance`（48 个故障单元 = 24 场景 × 2 模型） | 不安全写入：逐记录过滤 **43/48** → 闭包交付 **9/48** → 任务级守卫 **0/48**（金标边）；无标记修订下 `slot-edges` 15/144 vs BM25 96/144 | 金标边与词法归因下已确认；任务级守卫为事后重放；`slot-edges` **仅开发集**。适用范围：守卫不检查未登记的工具，也不检查标识参数未出现在记录文本中的写调用；`Hybrid`/`Cited` 归因尚未在模型上实测 |
| 在线存储跨轨门控 | PostgreSQL 17，90 单元（内部服务 HTTP E2E） | 泄漏 **64/90 → 0/90**，额外开销 7–14 ms | 内部服务实测；公开 [`pgstore/`](pgstore/) 在自有测试集复核不变式（34 单元中泄漏 14 → 0） |
| 闭环生命周期契约（M1–M4） | `core/knowledge` + 124 个确定性用例（`verify_closed_loop_mechanisms.py`） | 跨压缩回溯 **24/24**（窗口 **0/24**）；三跳与反链越权 **0/30**；Feynman/重排丢失 **0/40**；双端重证引用边 **30/30**（**0/30** 泄漏） | **$0 机制核验** |

**为什么必须按闭包拦截，而不是逐条过滤？** 只过滤掉失效的那条记录，在 48 个故障单元里仍有 **43 个**会执行不安全写入。改为在交付层整组扣留任务依赖闭包，无论调用顺序如何都能压到 **9/48**。在工具边界加上确定性守卫后，若能事先审查整份计划可降到 **0/48**（逐条审查则剩 **25/48**，因为完好的前置写入会先执行）；把守卫检查范围扩大到整个任务的所有失效闭包后，两种执行方式都能稳定归 **0/48**。

## 复现

以下步骤用于校验 `artifacts/` 中归档的一致性套件（`SMASH-Conformance`）、缩放与问答产物（需 Go ≥ 1.25、Python ≥ 3.10；第 1–6 步全离线且只用标准库，第 7 步需 [uv](https://docs.astral.sh/uv/)，第 8 步需 PostgreSQL，第 9 步需自备模型 API key）。`experiments/` 下全部实验套件的入口见 [`experiments/README.md`](experiments/README.md)。

```bash
# 1. core 构建并通过全部测试
(cd core && go vet ./... && go test ./...)

# 2. 核对归档一致性套件与边发现实验全部 60 项数字
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. 校验 PROVENANCE.json 全部 468 个文件、core/ 逐字节复现 204 个闭包上下文、
#    逐步守卫重放输出一致，以及从逐题评分重算 LoCoMo / LoCoMo-Plus 结果
python3 -I reproduce/selfcheck.py

# 4. 基于归档的模型调用重跑 AgentAction-Bench v10–v13 全部统计分析
python3 -I reproduce/run.py replay

# 5. 通过本地模型路由从归档应答，经 HTTP 完整跑一遍 v13（表 1–2）
python3 -I reproduce/run.py wire v13

# 6. 验证 Go 守卫在每份归档计划上的决策与原测试框架完全一致
python3 -I reproduce/guard_parity.py

# 7. 校验每条 LoCoMo 与 LoCoMo-Plus 评分与其对应的归档答案一致
uv run reproduce/locomo_rescore.py

# 8. 在 PostgreSQL 上验证存储层保证（PATH 含 initdb/pg_ctl，或设置 PGSTORE_DSN）
(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)

# 9. 对接真实在线模型重跑 v13 并与论文对比（建议先加 --smoke 冒烟）
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json
```

第 2–4、6、7 步会在 `paper/reproducibility/` 和 `reproduce/reports/` 生成逐字节稳定的 JSON 报告。每一步具体验证的内容及第 9 步配置方式见 [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md)。

## 导航

| 目标 | 入口 |
|---|---|
| 阅读 SMASH 论文（中英文）与校验说明 | [`paper/README.zh-CN.md`](paper/README.zh-CN.md) |
| 查看所有实验目录、协议与运行入口 | [`experiments/README.md`](experiments/README.md) |
| 在自己的 Go 代码中接入闭包编码与守卫 | [`core/README.zh-CN.md`](core/README.zh-CN.md) |
| 查看 PostgreSQL 参考存储实现与基准测试 | [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md) |
| 查看零 `sorry` 的 Lean 4 机械化形式化证明 | [`formal/README.zh-CN.md`](formal/README.zh-CN.md) |
| 执行归档套件重放或对接在线模型重跑 | [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md) |
| 审计归档数据集、模型调用与已知缺口 | [`artifacts/README.zh-CN.md`](artifacts/README.zh-CN.md) |

## 注意事项与溯源

- **命名说明：** 本项目现正式定名为 **SMASH**（原工作名 `PledgeMem`）。为保证精确复现与 SHA-256 溯源一致，已冻结的 v1 归档（`artifacts/`、`PROVENANCE.json`）、Go 模块路径（`github.com/buildsense-ai/pledge-mem/{core,pgstore}`）、`core/cmd/pledge-guard` 及预注册实验文件名保留了原有的 `pledge-mem` / `pledgemem` 标识。
- **在线重跑与归档重放的区别：** 第 3–6 步对归档的模型输出做确定性重放；第 9 步（原始 v13 运行花费约 $7.53）调用的是同名别名背后当前的在线模型，由于服务商会更新模型，重跑时应关注结论方向而非逐项计数一致。
- **内部服务数据与已知缺口：** 90 单元的在线存储泄漏测试在作者私有服务上完成（公开的 `pgstore/` 在独立测试集上复核了同一不变式）；用 LLM 裁判重评 LoCoMo-Plus 属于在线步骤；52 题诊断用 LongMemEval 子集因题目列表未归档而无法重跑。所有缺口均列在 [`artifacts/README.zh-CN.md#缺口`](artifacts/README.zh-CN.md#缺口)。
- **审计追踪：** [`PROVENANCE.json`](PROVENANCE.json) 记录了每个归档文件的源版本、原始 SHA-256 与变换后的 SHA-256，`reproduce/selfcheck.py` 会核验哈希并在可逆处检查精确逆变换。

## 许可证

[Apache License 2.0](LICENSE)。
