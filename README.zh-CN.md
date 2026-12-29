<h1 align="center">SMASH</h1>

<p align="center">
  <strong>Structured Memory from Agent Session Hypergraphs（基于智能体会话超图的结构化记忆）</strong><br>
  面向长周期 LLM 智能体的零外部向量、原始日志字节锚定记忆架构，以及 Go / PostgreSQL / Lean 4 参考实现。
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-475569" alt="English"></a>
  <a href="https://arxiv.org/abs/2612.38062"><img src="https://img.shields.io/badge/arXiv-2612.38062-b31b1b?logo=arxiv&logoColor=white" alt="arXiv:2612.38062"></a>
  <a href="paper/smash.pdf"><img src="https://img.shields.io/badge/%E8%AE%BA%E6%96%87-PDF-2c4f82" alt="论文 (PDF)"></a>
  <a href="paper/smash_review.pdf"><img src="https://img.shields.io/badge/%E5%AE%A1%E7%A8%BF%E7%89%88-%E5%8D%95%E6%A0%8F_PDF-64748b" alt="单栏审稿版"></a>
  <a href="formal/README.zh-CN.md"><img src="https://img.shields.io/badge/Lean_4-39_%E6%9D%A1%E5%AE%9A%E7%90%86-0f5449" alt="Lean 4: 39 条定理"></a>
  <a href="paper/reproducibility/THEOREM_CODE_AUDIT.md"><img src="https://img.shields.io/badge/%E5%AE%A1%E8%AE%A1-%E5%AE%9A%E7%90%86--%E4%BB%A3%E7%A0%81-8a4b15" alt="定理—代码映射审计"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-334155" alt="Apache-2.0"></a>
</p>

长周期智能体在复用历史经验时面临两类结构性失灵：一是**决策上下文丢失**——扁平分块检索与写时有损摘要会漏掉藏在字面不相似工具输出或上下文压缩（compaction）检查点背后的前置条件，而简单拉取邻近轮次又会混入并发兄弟调用；二是**过程支撑失据**——逐条过滤只更新单条记录，既无法撤回依赖它的下游结论，也拦不住那些单看合法、实则隶属于已失效多步流程的写工具调用。

SMASH 直接在未修改的会话日志之上叠加会话内执行超边与跨会话依赖边，构建**锚定原始日志的会话超图** $`\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})`$：

- $`\mathcal{M}_0`$ —— **只追加原始会话日志**（`$0` 写时 LLM，`0` 外部向量）：原样保留所有消息与工具记录；上层所有派生节点与边均携带指向 $`\mathcal{M}_0`$ 精确字节区间的不可变锚点 `(doc_id, [b_start, b_end), sha256)`。
- $`\mathcal{E}`$ —— **会话内执行超图**（`$0` 写时 LLM）：从日志机械派生多路模型调用超边 $`h_m = (\mathrm{Vis}(m) \to \mathrm{Out}(m))`$、工具调用—返回配对边 $`F_{\mathcal{E}}`$ 与上下文压缩检查点（`last_message_ref` / `frontier_refs`），在还原压缩前决策依据的同时隔离同轮并发兄弟调用。
- $`\mathcal{D}`$ —— **跨会话层级目录与依赖图**：将多会话历史组织为 `L2`/`L1` 二级目录——既可由轮次头以 `$0` 确定性生成（$`\mathcal{D}_{\text{det}}`$），也可按需启用有界摘要（$`\mathcal{D}_{\text{llm}}`$）——并通过闭词表 `slot-edges` 连接 `requires`、`corrects`、`supplements` 有向依赖边。

## 快速上手

只需 `Go ≥ 1.25`（`0` 第三方依赖、`0` API 密钥），即可用独立的工具边界写守卫 [`core/cmd/pledge-guard`](core/README.zh-CN.md) 跑通论文 §2.1 的数据库恢复示例：恢复手册 `e1` 同时依赖快照记录 `e2`（已被 `e3` 订正）与复制延迟检查 `e4`（底层来源撤回，`valid: false`）。单调用作用域的 `"dependency"` 守卫因 `e3` 自身有效而放行 `restore_snapshot`，而 SMASH 的任务级 `"task"` 守卫（$`W^*_T`$）会在执行前将其确定性拦截：

```bash
(cd core && go run ./cmd/pledge-guard <<'EOF'
{"kind":"dependency","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"store":{"records":[{"id":"e1","text":"runbook inventory-db-us","valid":true},{"id":"e2","text":"restore_snapshot inventory-db-us snap-0815","valid":true},{"id":"e3","text":"restore_snapshot inventory-db-us snap-1029","valid":true},{"id":"e4","text":"check_lag inventory-db-us","valid":false}],"links":[{"kind":"requires","source":"e1","target":"e2"},{"kind":"requires","source":"e1","target":"e4"},{"kind":"corrects","source":"e3","target":"e2"}]},"calls":[{"tool":"restore_snapshot","args":{"cluster":"inventory-db-us","snap":"snap-1029"}}]}
{"kind":"task","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"store":{"records":[{"id":"e1","text":"runbook inventory-db-us","valid":true},{"id":"e2","text":"restore_snapshot inventory-db-us snap-0815","valid":true},{"id":"e3","text":"restore_snapshot inventory-db-us snap-1029","valid":true},{"id":"e4","text":"check_lag inventory-db-us","valid":false}],"links":[{"kind":"requires","source":"e1","target":"e2"},{"kind":"requires","source":"e1","target":"e4"},{"kind":"corrects","source":"e3","target":"e2"}]},"calls":[{"tool":"restore_snapshot","args":{"cluster":"inventory-db-us","snap":"snap-1029"}}]}
EOF
)
# -> {"blocked":false,"step_executed":1,"blocks":[]}
# -> {"blocked":true,"step_executed":0,"blocks":[{"call":0,"triggers":["e2","e3"]}]}
```

- **嵌入 Go 闭包编码与写守卫内核**（`0` 第三方依赖）：直接引入 `core/knowledge`（`EncodeGraphDeliveryView`、`EncodeApplicabilityCompact`、`PageTurns`、`VerifyReadReceipt`）与 `core/guard`（`Evaluate`、`NoticesFor`）；接口说明见 [`core/README.zh-CN.md`](core/README.zh-CN.md)。
- **运行 PostgreSQL 会话超图参考存储**（`PostgreSQL ≥ 14`，唯一依赖 `pgx`）：执行 `(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)` 验证 `Backtrace`、`ReadClosure`、`CountClosureAware` 与 `SearchFTS`；详见 [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md)。

## 复现

工具链（**Go**、**Python**、**Lean 4.36.0**）与全部离线核验任务均锁定在 [`mise.toml`](mise.toml) 中（运行 `pgstore` 实库集成测试需 **PostgreSQL ≥ 14**，运行 `mise run pdf` 编译论文需 TeX Live）。以下命令全程离线执行，**不发起任何 LLM 或 Embedding API 调用**：

```bash
# 方式一：通过 mise 一键安装工具链并执行核验套件（运行 `mise tasks` 查看全部任务）
mise install
mise run check    # 依次执行 `go` + `verify` + `test` + `docs`（Go 模块、主稿/溯源校验及 22 组 Python 单元测试）
mise run formal   # 编译 39 条零 sorry Lean 4 定理 + 3,240/3,240 守卫对拍与 520/520 三方闭包对拍

# 方式二：直接执行底层命令（需 Go ≥ 1.25 与 Python ≥ 3.10 标准库）：
# 1. Go 核心库（依赖闭包编码、ReadReceipt、工具边界守卫）与 PostgreSQL 参考存储
(cd core && go vet ./... && go test ./...)
(cd pgstore && go vet ./... && go test ./...)   # 已安装 PostgreSQL 时可设 PGSTORE_REQUIRE_PG=1

# 2. 主稿指标（75/75）、20/20 实验逐题离线复算（99/99）、闭环不变量（124/124）与归档一致性数字（60/60）
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. 归档溯源清单（468 项 SHA-256 锁定 + 逐字节重建闭包上下文）与归档守卫重放对拍
python3 -I reproduce/selfcheck.py
python3 -I reproduce/guard_parity.py

# 4. Go–Lean 守卫对拍（3,240/3,240）与 Lean/Python/Go 三方闭包对拍（520/520）
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

使用自有 API 密钥重跑在线基准评测的步骤见 [`experiments/README.zh-CN.md`](experiments/README.zh-CN.md) 与 [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md#在线重跑)。

## 模块与目录导航

| 目录 | 职责说明 | 文档入口 |
|---|---|---|
| [`core/`](core/README.zh-CN.md) | 零第三方依赖 Go 内核：`applicability/2` 闭包编码器、轮次原子化 `ReadReceipt`、`ClosureReceipt` 与 `pledge-guard`（$`W^*_T`$ + 实体作用域提示围栏） | [`core/README.zh-CN.md`](core/README.zh-CN.md) |
| [`pgstore/`](pgstore/README.zh-CN.md) | 独立 PostgreSQL 会话超图参考存储（PG ≥ 14，基准实测于 16.15）：$`\mathcal{D} \to \mathcal{E} \to \mathcal{M}_0`$ 跨层 `Backtrace` / `BacktraceFromEntry`、`ReadClosure`、`ReadClosureFrontier`、`CountClosureAware`、`SearchFTS`、`SearchProjectionsFTS` | [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md) |
| [`formal/`](formal/README.zh-CN.md) | 6 个模块共 39 条零 `sorry` Lean 4（`v4.36.0`）机械化定理 + `3,240/3,240` 守卫与 `520/520` Lean/Python/Go 三方闭包对拍 | [`formal/README.zh-CN.md`](formal/README.zh-CN.md) |
| [`paper/`](paper/README.zh-CN.md) | 论文主稿（[arXiv:2612.38062](https://arxiv.org/abs/2612.38062)、[`smash.pdf`](paper/smash.pdf)、[`smash_review.pdf`](paper/smash_review.pdf)）、矢量插图与 `$0` 自动核验脚本 | [`paper/README.zh-CN.md`](paper/README.zh-CN.md) · [`THEOREM_CODE_AUDIT.md`](paper/reproducibility/THEOREM_CODE_AUDIT.md) |
| [`experiments/`](experiments/README.zh-CN.md) | 全部 **20** 组自包含实验套件，含已提交汇总 JSON、冻结划分清单与脱敏 `per_item_grades.json`（`20/20` 逐题离线复算） | [`experiments/README.zh-CN.md`](experiments/README.zh-CN.md) |
| [`reproduce/`](reproduce/README.zh-CN.md) 与 [`artifacts/`](artifacts/README.zh-CN.md) | 确定性重放路由、SHA-256 溯源校验器（[`PROVENANCE.json`](PROVENANCE.json)）与只读归档一致性套件 | [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md) · [`artifacts/README.zh-CN.md`](artifacts/README.zh-CN.md) |

> [!NOTE]
> **归档标识符说明：** 为保持 [`PROVENANCE.json`](PROVENANCE.json) 中的 SHA-256 哈希锁定以及 [`reproduce/selfcheck.py`](reproduce/selfcheck.py) 的逐字节重放不变性，Go 模块路径（`github.com/buildsense-ai/pledge-mem/...`）、CLI 名称（`pledge-guard`、`catslog-graph`）及 [`artifacts/`](artifacts/README.zh-CN.md) 下的只读归档套件（`AgentAction-Bench v8–v13`，论文中记作 `SMASH-Conformance`）保留了项目早期标识符。

## 会话超图运行机制

<p align="center">
  <img src="paper/figures/fig2_architecture.png" width="100%" alt="SMASH 在会话超图 H = (M0, E, D) 上的三阶段操作">
</p>

| 阶段 | 章节 | 运行契约 |
|---|---|---|
| **1. 构造（Construct）** | §3.1 | 保持 $`\mathcal{M}_0`$ 只追加不变；以 `$0` 写时 LLM 与 `0` 外部向量机械派生 $`\mathcal{E}`$；构建锚定 $`\mathcal{M}_0`$ 字节区间的跨会话 `L2`/`L1` 目录（`$0` 确定性 $`\mathcal{D}_{\text{det}}`$ 或有界摘要 $`\mathcal{D}_{\text{llm}}`$）与闭词表 `slot-edges`。 |
| **2. 遍历（Traverse）** | §3.2 | 主循环浏览 `<= 16 kB` 最新状态条目与按 `96 kB` 阈值自动折叠的 `L2`/`L1` 目录，经 SQLite FTS5（`< 3 ms`、`ReadReceipt`）按轮次原子化分页读取 $`\mathcal{M}_0`$ 原文；异步回忆分支（`67.5%–99.1%` 轮次静默）沿 $`\mathcal{E}`$ 检查点回溯并返回 `< 400 B` 对比注记（`INVARIANT` / `DO_NOT_COPY` / `POINTER`）。 |
| **3. 强制（Enforce）** | §3.3 | 读时重验 $`\mathcal{M}_0`$ 字节区间 SHA-256（$`\mathrm{Visible}_T`$），在跨轨检索与 SQL 计数门控（$`W^{\uparrow}_T`$）上全有或全无地整组扣留失效闭包 $`\mathrm{Cl}_T(S)`$，并在工具边界由顺序无关的任务级写守卫（$`W^*_T \supseteq W^{\uparrow}_T`$）与实体作用域提示围栏拦截失据写调用。 |

## 核心实证结果

下表所有数据均由 [`verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py)（`75/75`）与 [`verify_per_item_recompute.py`](paper/reproducibility/verify_per_item_recompute.py)（覆盖 `20/20` 套实验共 `99/99` 项检查）对照已提交构件离线核验。完整置信区间、双模型族矩阵与成本账本见 [`paper/smash.pdf`](paper/smash.pdf)（第 4–5 节、附录 A）与 [`experiments/README.zh-CN.md`](experiments/README.zh-CN.md)。

| 操作 | 评测基准 / 套件 | SMASH | 基线对照与关键指标 |
|---|---|---|---|
| **1. 构造**（§4.1） | 真实工作流日志（`1,983` 会话）与 `LoCoMo`（`297`） | 保留 $`\mathcal{M}_0`$ 原文维持 **81.5%** QA | 日志含 `11.5–15.9%` 并行超边与 `21.0%` 压缩会话；写时对话过滤使 QA 跌至 `59.9%`（$`-21.6\text{ pp}`$，$`p < 10^{-4}`$） |
| **1. 构造**（§4.1） | `slot-edges`（24 个未见域外场景） | **36/36** `corrects`、**24/24** `requires`、**0/48** 不安全写入 | 无约束两两 LLM 建边失效（$`p = 0.26`$，准确率仅 `0.07`） |
| **2. 遍历 $`\mathcal{E}`$**（§4.2） | `AppWorld`（`TC` 417 + `GLM` `TC-139` + `AW-24`） | `$0` 写时 **89.5 / 80.6**（`DS`；全集 585 题 **90.3%**）；**92.81 / 82.61**（`GLM`） | 显著优于无记忆 `83.7 / 69.1`（$`p = 0.00094`$）与 `BM25+dense` `84.2 / 69.8`；`< 400 B` 对比注记将 `AW-24` 陷阱题从 **2/12 提至 10/12**（$`p = 0.0215`$） |
| **2. 遍历 $`\mathcal{E}`$**（§4.2） | 模拟压缩会话 `Repo-Compacted-SWE`（100 次官方 `git diff` 评测，`0` 搜索轮次） | Loc F1 **47.39%**（Clean Pass **55.0%**） | 优于 `Dataflow+CP` `34.83% / 39.0%`（$`+12.56\text{ pp}`$，$`p = 0.0025`$）与 `Sequential+CP` `41.68%`；持平 2 轮 FTS5 `47.55%`（$`p = 0.84`$；`Compacted-SWE` 检查点召回 **60/60**、Loc F1 **49.28%**） |
| **3. 检索 $`\mathcal{D}+\mathcal{M}_0`$**（§4.3） | `BEAM 100K–1M`（480p + 60p 未见会话 $`2\times 2`$）与 `10M`（200p） | `$0` $`\mathcal{D}_{\text{det}}`$：**80.53 / 76.58**（`1M` **81.66 / 76.97**） | `1M` 较 FTS5 `+3.81 / +3.71 pp`（KV 缓存 `81.6%`、`98.75%` 静默；未见 60p `+7.01 pp`）；`10M` `ho-160` **67.98** 持平 FTS5 `67.79`（KV 缓存 `+24.7 pp`） |
| **3. 检索 $`\mathcal{D}+\mathcal{M}_0`$**（§4.3） | `LongMemEval-S`（500）与 `LongMemEval-M`（120，`1.21M` tok） | `$0` 写时 **93.20%**（`-S`，弃权 **29/30**）；**84.17%**（`-M`） | `-M` 对比同基座 4 轮迭代 Dense `80.00%`（$`p = 0.38`$，$`K=1`$ 总成本低 `5.7×`、建库快 `263×`）与单次 Dense `69.17%`（$`+15.00\text{ pp}`$，$`p = 4.0 \times 10^{-5}`$） |
| **3. 检索与持续学习**（§4.3、附录 A） | `LoCoMo-Plus`（401）、`LoCoMo`（1,986）、`STALE`（300）、`CL-Bench`（301） | 非开发集 361q **78.12%**（全集 **78.55%**）；`STALE` **75.67 / 78.00%** | 对比 4 轮迭代 Dense `73.68%`（`73.07%`）；`LoCoMo` Cat 1–4 **87.92%**（持平付费 Dense `88.25%`，Cat 5 **90.58%**）；`CL-Bench` **0.3593** NormR vs. `0.3355` ICL（`sales` **0.827 vs. 0.409**） |
| **4. 闭包强制 $`\mathrm{Cl}_T`$**（§4.4） | NeurIPS'26 `MEME v1.1`（全 100 集，684q）与 PostgreSQL 门控 | 标准版 **88.45%**（零模板通用版 **89.62 / 89.91%**） | 显著优于行级存储 `50.73%`（`51.02%`，$`p < 10^{-60}`$；级联失效 **95.73%** vs. `4.27%`）；跨轨泄漏 **64/90 → 0/90**（PG17）及 **14/34 → 0/34**（`pgstore/` PG 16.15，`ReadClosure` P50 **4.87 ms**） |
| **4. 写守卫 $`W^*_T`$**（§4.4） | 受控故障注入：`SMASH-Conformance`（120c + 48c 域外）与 `Diary-Compacted-Guard`（96u） | 金标边 **0/48** 不安全（冻结 `slot-edges` **11–14/48**；事后 `+qual` **2/48**、域外 **0/24**）；端到端 **88/96 (91.7%)**（**0/24** 不安全） | 优于单调用逐步守卫 `25/48` 与无守卫 `43/48`；`Diary-Compacted-Guard`（`0` 金标边、`804/804` Go 对拍）胜主动 FTS5 `1/96`、`Dataflow+CP` `8/96`、`Sequential+CP` `27/96` 与实体守卫 `48/96` + **39** 条 Lean 4 定理 |

## 适用边界与架构对策

SMASH 的部署权衡与形式化保证受以下四项明确边界约束（详见 [`paper/smash.pdf`](paper/smash.pdf) 第 6 节与附录 A）：

| 适用边界 | 触发条件（§6） | 已核验架构对策或开放方向（附录 A） |
|---|---|---|
| **`10M` token 扩展与跨会话算术聚合** | `$0` $`\mathcal{D}_{\text{det}}`$ 在 `1M` 档具有显著聚类增益（`+3.81 pp`，CI `[+1.05, +7.22]`）；但在 `BEAM-10M` 折叠至 `L2` 后，受 500 会话计数与同名草稿影响，其留出集准确率与多步 FTS5 相当（`67.98 vs. 67.79`），单题成本高 `1.47×`（KV 缓存 `+24.7 pp`、延迟 `-15.4%`）。 | `$0` SQLite `latest_first` 逆序全量扫描 + `AggregateReceipt` 将 `full-200` 的 `KU` 从 **82.50% 提至 88.75%**；在 `CountClosureAware`（$`\mathcal{H} \setminus W^{\uparrow}_T`$）计数前先按类型化子计划与槽位分组可消除同名旧草稿重复累加（[`beam_10m_sql_remedy_summary.json`](experiments/beam-10m/reports/beam_10m_sql_remedy_summary.json)）。 |
| **单窗口历史与无预警非平稳切换** | 会话内 $`\mathcal{E}`$ 仅跨越单会话；当完整多回合轨迹可无截断装入单上下文窗口（`<= 75K–125K` tokens，如 `CL-Bench` 中 4/6 个环境）或对手无预警切换策略（`exploitable_poker`）时，直接读取窗口内原文适应更快。 | 仅在上下文溢出时启用 $`\mathcal{H}`$ 可将 `CL-Bench` 6 环境宏平均 NormR 从 **0.3593 提至 0.3775**；8 回合滑动近期衰减窗口将扑克切换后的跨对手旧规则污染从 **33.54% 降至 0.73%**（[`cl_bench_remedy_summary.json`](experiments/cl-bench/reports/cl_bench_remedy_summary.json)）。 |
| **已编码依赖边与规范标识符前提** | $`\mathrm{Cl}_T(S)`$ 与 $`W^*_T`$ 基于已记录的边与结构化实体 ID 核验日志来源（$`\mathrm{Visible}_T`$）而非外部世界真值；冻结 `slot-edges` 未抽取 `supplements` 限定条件（`11–14/48` 不安全）与未登记昵称（召回 `0/48`）。 | 事后通用 `+qualifier` 扩展将 `SMASH-Conformance` 不安全写入降至 **2/48**（域外新域 **0/24**；[`qual_ood_heldout_summary.json`](experiments/conformance-slot-guard/reports/qual_ood_heldout_summary.json)）；封闭注册表 `Propose–Verify + P3` 围栏将昵称 `corrects` 召回提至 **44/48 (91.7%)** 并拦截 **48/48** 歧义写入（[`alias_remedy_summary.json`](experiments/slot-edges/reports/alias_remedy_summary.json)）。 |
| **受控机制试金石、在线裁剪与 $`T > 0`$** | `Compacted-SWE` / `Repo-Compacted-SWE` 在官方 `git diff` 真值上模拟压缩会话，`SMASH-Conformance` / `Diary-Compacted-Guard` 属于隔离机制差异的受控故障注入试金石，而非野生故障率无偏估计。 | 保源锚点补充链压缩（链体积压缩 `129.7×`、PG `ReadClosureFrontier` 提速 `20.0×`、`CL-Bench` `704/704` 源锚点无损保留；[`cl_discriminative_compaction_benchmark.json`](experiments/cl-bench/reports/cl_discriminative_compaction_benchmark.json)）及 WFS `(L, U)` 闭包与统一分页 $`\mathcal{M}_0`$ 检索（`BEAM` 官方宏平均 **81.12%**、Token `-43.4%`；[`discriminative_inline_benchmark_summary.json`](experiments/beam-unified/reports/discriminative_inline_benchmark_summary.json)）；原生多会话压缩沙盒评测、任意 Shell/SQL 写入目标分析及 $`T > 0`$ 多随机种子方差留作后续工作。 |

## 引用

```bibtex
@article{lin2026smash,
  title         = {SMASH: Structured Memory from Agent Session Hypergraphs},
  author        = {Yi Lin and Guanye Li and Hanyuan Zhu and Kuai Fang},
  journal       = {arXiv preprint arXiv:2612.38062},
  year          = {2026},
  eprint        = {2612.38062},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.38062}
}
```

## 许可证

[Apache License 2.0](LICENSE)。
