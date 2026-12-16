# SMASH

[English](README.md) · [Paper (EN PDF)](paper/smash.pdf) ([Review 1-col](paper/smash_review.pdf)) · [论文 (中文 PDF)](paper/smash_zh.pdf) ([单栏带行号](paper/smash_zh_review.pdf)) · [定理—代码映射审计](paper/reproducibility/THEOREM_CODE_AUDIT.md) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs**（基于智能体会话超图的结构化记忆）。

SMASH 是一套零外部向量依赖、锚定原始日志字节区间的长周期智能体记忆架构。扁平分块检索会漏掉藏在字面不相似工具返回或上下文压缩摘要背后的前置条件；写时有损 LLM 摘要会在未来查询未知前抹去关键细节；而逐条过滤则会在底层前提失效后照常放行下游派生结论或产生副作用的工具写调用。

SMASH 将智能体的多会话工作历史组织为一张**锚定原始日志的会话超图** $\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})$：

- $\mathcal{M}_0$ —— **只追加原始会话日志**（`$0` 写时 LLM，`0` 外部向量）：完整保留所有消息与工具记录；上层所有派生节点与边均携带指向 $\mathcal{M}_0$ 精确字节区间的不可变锚点 `(doc_id, [b_start, b_end), sha256)`。
- $\mathcal{E}$ —— **会话内执行超图**（`$0` 写时 LLM）：从日志机械派生多路模型调用超边 $h_m = (\mathrm{Vis}(m) \to \mathrm{Out}(m))$、工具调用—返回配对边 $F_{\mathcal{E}}$ 以及上下文压缩检查点（`last_message_ref` / `frontier_refs`），在隔离同轮并行兄弟调用的同时保留压缩前因果血缘。
- $\mathcal{D}$ —— **跨会话层级目录与依赖图**：将历史归纳为 `L2`/`L1` 二级会话目录（既可由轮次头以 `$0` 确定性生成 $\mathcal{D}_{\text{det}}$，也可按需启用有界摘要 $\mathcal{D}_{\text{llm}}$），并通过闭词表槽位抽取（`slot-edges`）连接 `requires`、`corrects`、`supplements` 有向依赖边。

## 复现

工具链（**Go**、**Python**、**Lean 4.36.0**）与全部离线核验任务均统一声明在根目录 [`mise.toml`](mise.toml) 中（运行 `pgstore` 实库集成测试需安装 **PostgreSQL ≥ 14**，运行 `mise run pdf` 编译论文需安装 TeX Live）。以下命令全部离线执行，**不发起任何 LLM 或 Embedding API 调用**：

```bash
# 方式一：通过 mise 一键安装工具链并执行核验任务（运行 `mise tasks` 查看全部任务）
mise install
mise run check    # 依次执行 `go` + `verify` + `test` + `docs`（全部 Go 模块、主稿/溯源核验及 22 组 Python 单元测试）
mise run formal   # 编译 38 条零 sorry Lean 4 定理 + 3,240/3,240 守卫对拍与 520/520 三方闭包对拍

# 方式二：无 mise 环境下直接执行原生命令（需 Go ≥ 1.25 与 Python ≥ 3.10 标准库）：
# 1. Go 核心库（依赖闭包编码、ReadReceipt、工具边界守卫）与 PostgreSQL 参考存储
(cd core && go vet ./... && go test ./...)
(cd pgstore && go vet ./... && go test ./...)   # 已安装 PostgreSQL 时可加 PGSTORE_REQUIRE_PG=1

# 2. 核验论文全部 75/75 项主稿指标、20/20 实验目录逐题离线重算（99/99）、闭环不变量（124/124）与归档一致性数字（60/60）
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. 核验归档溯源清单（468 项 SHA-256 锁定 + 逐字节重建闭包上下文）与归档守卫重放对拍
python3 -I reproduce/selfcheck.py
python3 -I reproduce/guard_parity.py

# 4. 核验 Go–Lean 守卫对拍（3,240/3,240）与 Lean/Python/Go 三方闭包对拍（520/520）
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

使用自有 API 密钥重跑在线基准评测的步骤见 [`experiments/README.zh-CN.md`](experiments/README.zh-CN.md) 与 [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md#在线重跑)。

## 快速导航

| 目标 | 推荐入口 |
|---|---|
| 阅读完整中英文论文与形式化审计 | [`paper/smash_zh.pdf`](paper/smash_zh.pdf)（[单栏带行号](paper/smash_zh_review.pdf)，中文）· [`paper/smash.pdf`](paper/smash.pdf)（[单栏带行号](paper/smash_review.pdf)，英文）· [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](paper/reproducibility/THEOREM_CODE_AUDIT.md) |
| 接入或查看 Go 依赖闭包与写守卫内核 | [`core/`](core/README.zh-CN.md)（`applicability/2`、`ReadReceipt`、任务级 `pledge-guard` 与实体作用域围栏；`0` 第三方依赖） |
| 运行 PostgreSQL 会话超图参考存储 | [`pgstore/`](pgstore/README.zh-CN.md)（`Backtrace`、`BacktraceFromEntry`、`ReadClosure`、`ReadClosureFrontier`、`CountClosureAware`、`SearchFTS`、`SearchProjectionsFTS`） |
| 核查 38 条零 `sorry` Lean 4 形式化证明 | [`formal/`](formal/README.zh-CN.md)（`SmashFormal/*.lean` + `3,240/3,240` 守卫对拍与 `520/520` Lean/Python/Go 三方对拍） |
| 浏览全部 20 组实验套件与归档重放 | [`experiments/`](experiments/README.zh-CN.md)（`20/20` 逐题离线复算）· [`reproduce/`](reproduce/README.zh-CN.md) · [`artifacts/`](artifacts/README.zh-CN.md) |

## 会话超图运行流程

<p align="center">
  <img src="paper/figures/fig2_architecture.png" width="100%" alt="SMASH 在会话超图 H = (M0, E, D) 上的三阶段操作">
</p>

| 阶段 | 章节 | 运行契约 |
|---|---|---|
| **1. 构造（Construct）** | §3.1 | 以 `$0` 写时 LLM 与 `0` 外部向量从原始日志机械派生 $\mathcal{M}_0$ 与 $\mathcal{E}$；在其上构建锚定 $\mathcal{M}_0$ 字节区间的跨会话 `L2`/`L1` 目录（`$0` 确定性 $\mathcal{D}_{\text{det}}$ 或按批摘要 $\mathcal{D}_{\text{llm}}$）与闭词表 `slot-edges`。 |
| **2. 遍历（Traverse）** | §3.2 | 主循环浏览 `<= 16 kB` 最新状态条目与按 `96 kB` 阈值自动折叠的 `L2`/`L1` 目录，经 SQLite FTS5（`< 3 ms`）与轮次原子化分页（`ReadReceipt`）按需读取 $\mathcal{M}_0$ 原文；异步回忆分支在 `67.5%–99.1%` 轮次保持静默，仅在前提存疑或高危写操作前沿 $\mathcal{E}$ 检查点回查并返回 `< 400 B` 对比注记（`INVARIANT` / `DO_NOT_COPY` / `POINTER`）。 |
| **3. 强制（Enforce）** | §3.3 | 读时核验 $\mathcal{M}_0$ 字节区间 SHA-256（$\mathrm{Visible}_T$），在跨轨检索与 SQL 计数门控上强制全有或全无依赖闭包 $\mathrm{Cl}_T(S)$（门控集 $W^{\uparrow}_T$），并在工具边界由顺序无关的任务级写守卫（$W^*_T \supseteq W^{\uparrow}_T$）与实体作用域提示围栏阻断失据写调用。 |

## 核心实证结果

下表所有指标均由 [`paper/reproducibility/verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py)（`75/75`）与 [`paper/reproducibility/verify_per_item_recompute.py`](paper/reproducibility/verify_per_item_recompute.py)（覆盖 `20/20` 套实验共 `99/99` 项检查）对照已提交逐题 JSON 报告自动核验。完整协议与成本账本见 [`paper/smash_zh.pdf`](paper/smash_zh.pdf)（第 4–6 节）与 [`experiments/README.zh-CN.md`](experiments/README.zh-CN.md)。

| 操作与层级 | 评测基准与划分 | 核心实证发现 | 核验性质 |
|---|---|---|---|
| **1. 构造**（$\mathcal{M}_0, \mathcal{E}, \mathcal{D}$；§4.1） | 514 + 1,469 份内部研发工作流非公开日志（仅聚合统计）；`LoCoMo` (297)；`BEAM-100K`；`slot-edges`（72 开发 + 24 未见） | 采集自作者团队内部研发工作流的非公开日志含 **11.5–15.9%** 并行超边与 **21.0%** 压缩会话（不发布原始内容）。写时有损对话过滤使 `LoCoMo` 从 **81.5% 跌至 59.9%**（*p* < $10^{-4}$），两两开放式 LLM 建边失效（*p* = 0.26）；闭词表 **`slot-edges`** 在未见领域实现 **36/36** `corrects`、**24/24** `requires` 与 **0/48** 不安全写入 | 预设判据负结果 + 留出集确认 |
| **2. 遍历**（$\mathcal{E}$ + 对比分支；§4.2） | 130 野生 SWE + 1,469 非公开日志；`Compacted-SWE`（60 组 PR 对 × 2 模型）；`Repo-Compacted-SWE`（300 PR 库 → 50 留出 × 2 = 100 次官方真值评测）；`AppWorld`（585 + 139 `GLM` + `AppWorld-24`） | 野生轨迹审计：**90.9%** 跨文件写前读（**0.0%** 参数传递、**6.37×** 扇出），**3.43** 次调用/并行超边。`Compacted-SWE`：跨压缩召回 **60/60**（窗口 `0/60`，兄弟泄漏 `0/60`），File F1 **63.59%**，Loc F1 **49.28%**（较压缩摘要 `+9.32 pp`，Clean Pass *p* = 0.0347）。`Repo-Compacted-SWE`（人类 `git diff` 真值、零搜索轮次）：Loc F1 **47.39%**（Clean Pass **55.0%**，Wave-1 **300/300**，上下文中 `r1_view` **70.0%**）胜 `Dataflow+CP` **34.83% / 39.0%**（Clean *p* = 0.0025）、`Sequential+CP` **41.68% / 45.0%**（Clean *p* = 0.0525）、`arm0` **37.54% / 43.0%**（Clean *p* = 0.0357），与 2 轮 FTS5 **47.55% / 53.0%** 的 Loc F1 差距在 0.16 pp 内（Clean *p* = 0.84）。`AppWorld`：`$0` 写时 **SMASH-Exec** 将 `Test-Challenge`（417 题）从 83.7/69.1 提至 **89.5/80.6**（*p* = 0.00094；`rep2` 漂移 `0.48 pp`；全集 585 题 **90.3%**），并在 `GLM-5.3-Flash` `TC-139` 从 82.01/60.87 提至 **92.81/82.61**（`+10.80/+21.74 pp`，*p* = 0.0026，`answer-mismatch` `14 → 0`）；`< 400 B` 对比注记将 `AppWorld-24` 从 **14/24 提至 20/24**（陷阱题 **2/12 → 10/12**，*p* = 0.0215，**0/24** 过度模仿） | 野生轨迹审计 + 官方真值 + 双模型与配对消融 |
| **3. 跨会话搜索、状态更新与持续学习**（$\mathcal{D} + \mathcal{M}_0$，`0` 向量；§4.3，附录 A） | 留出 `BEAM 100K–1M`（480p + 未见会话 60p $2\times2$）与 `10M` (200p)；`LongMemEval-S` (500) 与 `-M` (120, 1.21M tok)；`LoCoMo-Plus` (401)；`LoCoMo` (1,986)；`STALE` (300p)；`CL-Bench`（6 环境 301 实例） | `BEAM 100K–1M`（`$0` $\mathcal{D}_{\text{det}}$）：**80.53/76.58**（`1M` **81.66/76.97**，较 FTS5 `+3.81/+3.71 pp`，KV 缓存 `81.6%`，`98.75%` 静默；未见会话 60p $2\times2$：**75.56/73.70** vs 无 $\mathcal{D}$ 68.54/66.68，`+7.01* pp`）；`BEAM-10M`（`$0` $\mathcal{D}_{\text{det}}$）：**69.11/65.65**（`ho-160` 67.98 vs 67.79 FTS5，CI `[-4.28, +4.24] pp`，KV 缓存 `+24.7 pp`）。`$0` 写时 QA：`LongMemEval-S` **93.20%**（弃权 **29/30**）；`LongMemEval-M` **84.17%** vs 同基座 4 轮迭代 Dense Agentic RAG **80.00%**（`+4.17 [-3.33, +11.67] pp`，*p* = 0.38，提示 token 少 `30.7%`、*K* = 1 总成本低 `5.7×` / *K* → ∞ 纯查询低 `1.49×`、建库快 `263×`）及单次 Dense **69.17%**（`+15.00 pp`，*p* = $4.0 \times 10^{-5}$）；`LoCoMo-Plus` **78.55%** vs 4 轮迭代 Dense Agentic RAG **73.07%**（全 401 题 `+5.49 [+1.25, +9.73] pp`，*p* = 0.0169；非开发 361 题 **78.12%** vs **73.68%**，`+4.43 [0.00, +8.86] pp`，*p* = 0.0722）及 HyDE 53.87%；`LoCoMo` Cat 1–4 **87.92%** vs 付费 Dense 88.25%（`-0.32 [-2.04, +2.07] pp`，10 会话聚类 CI）、Cat 5 **90.58%**；`STALE` **75.67/78.00%**。`CL-Bench`（附录表 10）：**0.3593** NormR vs 0.3355 ICL（`sales` **0.827 vs 0.409**） | 开发集冻结 → 未见集 + 双模型族 |
| **4. 依赖闭包、写守卫与四阶段端到端**（$\mathrm{Cl}_T(S), W^{\uparrow}_T, W^*_T$；§4.4–4.5） | NeurIPS'26 `MEME v1.1`（684 题，标准、通用与 $2{\times}2$ 对照）；**受控故障注入机制试金石**：`SMASH-Conformance`（120c + 48c 域外 + `P0–P5`）、`Diary-Compacted-Guard`（48 场景/96u，4 类矩阵，0 金标）；PostgreSQL（`pgstore/` 16.15 与在线 PG17） | `MEME v1.1`：通用版 **89.62% / 89.91%**（标准版 **88.45%**；`KV-only` **90.94% / 90.20%**）vs 行级存储 51.02%（*p* < $10^{-66}$；级联 `Cascade` **95.73% / 92.07%** vs `Row+M0` **4.27% / 2.44%**）。`SMASH-Conformance`：不安全写入 **43/48 → 9/48 → 金标 0/48**（冻结 `slot-edges` **11/48–14/48**；事后 `+qualifier` **2/48**，可读 **63–68/72**，4 个新域域外泛化 **0/24** vs 无限定 **14/24** 与无守卫 **22/24**；无约束 LLM 边 **18/48–30/48**）。`Diary-Compacted-Guard`（0 金标边，**804/804** Go 对拍）：**88/96（91.67%**，**0/24** 不安全，**64/72** 正常完成）胜主动 FTS5 **1/96**（`23/24` 1 类不安全）、`Dataflow+CP` **8/96**、`Sequential+CP` **27/96**、`Entity+CP` **8/96**、窗口守卫 **24/96** 与实体守卫 **48/96**（金标 **95/96**）。跨轨泄漏 PG17 **64/90 → 0/90**（`pgstore/` **14/34 → 0/34**，`ReadClosure` **4.87 ms** P50） | 官方真值（`MEME`）、域外、$2{\times}2$ 对照、受控故障注入 + **38** 条 Lean 4 定理（**520/520** 对拍） |

## 适用边界与架构对策

SMASH 的保证受以下四项明确边界约束，每项均配有经实证核验的架构对策（详见 [`paper/smash_zh.pdf`](paper/smash_zh.pdf) 第 6 节）：

1. **会话内 $\mathcal{E}$ 范围与单窗口历史：** $\mathcal{E}$ 超边连接同一会话内（含跨压缩）的执行记录；主动 $\mathcal{E}$ 超边回溯配合 `< 400 B` 对比分支提示可将 `AppWorld-24` 多 API 陷阱修复率从 `2/12` 提升至 **10/12**（*p* = 0.0215）；当完整多轮轨迹（`<= 75K–125K` tokens）未触发窗口截断时，采用溢出触发的 $\mathcal{M}_0$ 原文直通可将 `CL-Bench` 6 环境宏平均归一化奖励从 `0.3593`（`ICL` `0.3355`）提升至 **0.3775**（[`cl_bench_remedy_summary.json`](experiments/cl-bench/reports/cl_bench_remedy_summary.json)）。
2. **会话簇统计功效、千万 token 算术聚合与非平稳博弈：** `BEAM 100K–1M` 合并聚类置信区间贴近零界源于 `500K` 档仅 *K* = 4 段会话（全集 `16/24` 簇为正，`1M` 单档聚类 95% CI `[+1.05, +7.22] pp`）。在 `BEAM-10M` 下，`$0` $\mathcal{D}_{\text{det}}$ 与多步 FTS5 留出集点估计相近（`heldout-160` `67.98 vs 67.79`，聚类 95% CI `[-4.28, +4.24] pp`，KV 缓存 `+24.7 pp`）；引入带 `AggregateReceipt` 的 `$0` SQLite 逆序全量扫描（`latest_first`）可将 `full-200` 的 `KU` 从 `82.50%` 提升至 **88.75%**，而无 $\mathcal{D}$ 子计划/`corrects` 过滤的扁平词法扫描在 `MSR` 上会跨同名词旧草稿重复累加（`28.12% → 24.17%`），表明同名草稿需先按类型化子计划与槽位分组，再执行排除 $W^{\uparrow}_T$（保留完好共享前提可统计性）的 `CountClosureAware` 计数（[`beam_10m_sql_remedy_summary.json`](experiments/beam-10m/reports/beam_10m_sql_remedy_summary.json)）。在 120 手 `exploitable_poker` 上，`W = 8` 滑动近期衰减窗口可将切换适应期后的跨对手旧规则污染率从 `33.54%` 压降至 **0.73%**。
3. **已编码依赖边与规范标识符前提：** 确定性闭包（$\mathrm{Cl}_T(S)$）与写守卫（$W^*_T$）保证在**给定已编码依赖边**下成立，核验的是日志来源可见性（$\mathrm{Visible}_T$）而非外部世界真值。将基于封闭实体注册表的领域无关 LLM 候选提议与确定性二阶段核验及 Go `core/guard` `P3` 失败闭合围栏耦合，可将未登记昵称 `corrects` 召回率从 `0/48` 提升至 **44/48（91.7%）**（**0** 伪造别名劫持），并在 24 个欠定歧义昵称对照场景上实现 **48/48** 破坏性写拦截（[`alias_remedy_summary.json`](experiments/slot-edges/reports/alias_remedy_summary.json)）。
4. **长期在线裁剪与 $T > 0$ 多随机种子采样：** 通过商图前沿压缩（`ReadClosureFrontier`）保持 $\mathrm{Cl}_T(S)$ 完整性的在线裁剪及 $T > 0$ 多随机种子方差评估留作后续工作。

## 仓库目录导航

| 目录 | 职责说明 | 文档入口 |
|---|---|---|
| [`paper/`](paper/README.zh-CN.md) | 中文（[`smash_zh.pdf`](paper/smash_zh.pdf)）与英文（[`smash.pdf`](paper/smash.pdf)）论文、矢量图表与 `$0` 自动核验脚本 | [`paper/README.zh-CN.md`](paper/README.zh-CN.md) · [`THEOREM_CODE_AUDIT.md`](paper/reproducibility/THEOREM_CODE_AUDIT.md) |
| [`core/`](core/README.zh-CN.md) | 零第三方依赖 Go 核心库：`applicability/2` 闭包编码器、轮次原子化 `ReadReceipt`、`ClosureReceipt` 与 `pledge-guard`（$W^*_T$ + 实体作用域提示围栏） | [`core/README.zh-CN.md`](core/README.zh-CN.md) |
| [`pgstore/`](pgstore/README.zh-CN.md) | 独立 PostgreSQL 会话超图参考存储（PG ≥ 14，基准实测于 16.15），实现 $\mathcal{D} \to \mathcal{E} \to \mathcal{M}_0$ 跨层 `Backtrace` / `BacktraceFromEntry`、`ReadClosure`、`ReadClosureFrontier`、`CountClosureAware`、`SearchFTS` 与 `SearchProjectionsFTS` | [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md) |
| [`formal/`](formal/README.zh-CN.md) | 6 模块共 38 条零 `sorry` Lean 4（`v4.36.0`）机械化定理 + `3,240/3,240` 守卫与 `520/520` Lean/Python/Go 三方闭包对拍工具 | [`formal/README.zh-CN.md`](formal/README.zh-CN.md) |
| [`experiments/`](experiments/README.zh-CN.md) | 全部 **20** 组自包含实验套件，含已提交汇总 JSON、冻结划分清单与 `$0` 逐题评分表 | [`experiments/README.zh-CN.md`](experiments/README.zh-CN.md) |
| [`reproduce/`](reproduce/README.zh-CN.md) 与 [`artifacts/`](artifacts/README.zh-CN.md) | 确定性重放路由、SHA-256 溯源校验器（[`PROVENANCE.json`](PROVENANCE.json)）与不可变归档一致性套件 | [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md) · [`artifacts/README.zh-CN.md`](artifacts/README.zh-CN.md) |

> [!NOTE]
> **归档标识符说明：** 为保持 [`PROVENANCE.json`](PROVENANCE.json) 中的 SHA-256 哈希锚定以及 [`reproduce/selfcheck.py`](reproduce/selfcheck.py) 的逐字节重放不变性，Go 模块路径（`github.com/buildsense-ai/pledge-mem/...`）、CLI 工具名（`pledge-guard`、`catslog-graph`）及 [`artifacts/`](artifacts/README.zh-CN.md) 下的只读归档套件（`AgentAction-Bench v8–v13`，对应论文中的 `SMASH-Conformance`）保留了项目早期标识符。

## 许可证

[Apache License 2.0](LICENSE)。
