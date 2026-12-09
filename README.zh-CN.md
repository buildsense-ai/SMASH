# SMASH

[English](README.md) · [论文（英文 PDF）](paper/smash.pdf) · [论文（中文 PDF）](paper/smash_zh.pdf) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs**（基于智能体会话超图的结构化记忆）—— *Agent Memory from the Structure of Prior Sessions*。

决定当前任务成败的关键信息，往往藏在智能体过去的工作记录里：一条至今有效的前置条件、一次覆盖了旧规则的隐式变更，或上次忽略它之后踩过的坑。这类记录在字面上很少与当前 prompt 相似，平铺文本检索极易漏掉；而在写时让 LLM 做有损摘要，又会抹掉后续真正需要的原文细节。SMASH 以 **零写时 LLM 成本（`$0`）** 保留无损原文与会话内执行结构（且全程**零外部向量模型依赖**），在检索侧通过**无尺度分支统一拉取架构（Scale-Branchless Pull）**配合后台**默认静默守望分支（Silence-by-Default Watchdog）**按需回溯原文，并在注入与工具边界强制执行经 **Lean 4 形式化验证**的**失效关闭依赖闭包门控**——任何来源漂移或依赖链不完整的证据都会在污染上下文或触发副作用写调用前被整组拦截。

- **索引（`M0 + E` 写时 LLM 成本 `$0`，零外部向量依赖）：** 按字节锚定留存每一轮对话、工具调用与压缩检查点（`M0`），从日志机械派生带类型的会话内执行超图（`E`），并在不覆盖 `M0` 的前提下投射跨会话 **Diary/Wiki 知识图**（`D`）与封闭模式**槽位修订边**（`corrects` / `requires`）。
- **检索（无尺度分支统一拉取 + 默认静默守望分支）：** 用同一套无分支协议贯穿 `100K` 至 `1M+` token（`D`-Spine 骨架 + 同层受控 `O(active)` 直连钉选 + 无损 `M0` SQLite FTS5 原文拉取），后台配仅指针异步守望分支（静默率 `67.5%–99.1%`），仅在核实存在时间线/跨会话遗漏、旧值覆盖、弃答陷阱或 `< 400 B` 对比式反例卡片（`INVARIANT` + `DO_NOT_COPY` + `POINTER`）时才精准补位。
- **注入与守卫（失效关闭，Lean 4 机械化证明）：** 读时重新核验每条来源锚点，强制执行原子依赖闭包门控（$W^\uparrow_T$）、任务级写调用守卫（$W^*_T$）与实体作用域提示围栏，由 **36 条零 `sorry` Lean 4 定理**及 **520/520** 项 Lean/Python/Go 三方差分对拍背书。

## 快速开始

依赖 **Go ≥ 1.25** 和 **Python ≥ 3.10**（仅用标准库）。以下命令全部离线运行，不消耗任何 API 额度。

```bash
# 1. Go 核心库（闭包编码、交付与工具边界守卫）及 PostgreSQL 参考存储
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)          # PostgreSQL 相关测试需设置 PGSTORE_REQUIRE_PG=1（见下文第 8 步）

# 2. 核对主稿全部核心指标（74/74）、闭环生命周期契约（124/124）及归档一致性套件（60/60）
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
# -> Summary: 124/124 deterministic M1-M4 checks passed
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
# -> Summary: 74/74 v2 checks passed
python3 -I paper/reproducibility/verify_paper_numbers.py
# -> Summary: 60/60 checks passed -> paper/reproducibility/verification_report.json

# 3. 核验 Go–Lean 守卫差分对拍（3,240/3,240）及 Lean/Python/Go 三方闭包与门控对拍（520/520）
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

想把闭包编码器或工具边界守卫接入自己的 Go 服务？直接阅读 [`core/README.zh-CN.md`](core/README.zh-CN.md)、[`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md) 与 [`formal/README.zh-CN.md`](formal/README.zh-CN.md)。

## 架构

SMASH 围绕严格非替代的三层超图体系（**`E`** 会话内执行超图与跨压缩检查点、**`M0` / `M`** 无损字节锚原文底座与可选精确切面 `N:M` 清洗投影、**`D`** 跨会话 Diary 与 Wiki 双视图）构建完整四阶段闭环：

```
   agent 会话日志：对话轮次、工具调用/返回、压缩 checkpoint、逐步数据库变更
                                   │
 ┌─ 1. 索引（E + M0 写时 LLM 成本 $0；全程零外部向量模型）
 │  E:       会话内执行超图 + 跨压缩 checkpoint 祖先链
 │  M0 / M:  无损字节锚底座 + 可选 N:M 子图收缩 / 主动引文桥提问笔记
 │  D:       Diary（按日）与 Wiki（按主题）双视图（L2 宏观骨架 + L1 情节、slot-edges）
 │                                 │
 ├─ 2. 检索（无尺度分支统一拉取 + 后台默认静默守望分支）
 │  主循环阅读器：D-Spine（<= 96 KB 自动内联 L1）+ O(active) 直连钉选 + M0 FTS5 拉取
 │  后台守望分支：仅指针核查完整性/旧值覆盖/弃答陷阱，以及 < 400 B 对比式守望卡片
 │                                 │
 ├─ 3. 注入与守卫（失效关闭，36 条零 sorry Lean 4 定理）
 │  读时来源重证 + 原子依赖闭包门控（W^↑_T）
 │  有副作用写调用的任务级守卫（W*_T）+ 实体作用域提示围栏
 │                                 │
 └─ 4. 四级反馈证据与跨会话引用写回
    Observed >= Delivered >= {Cited, Retained}（普通交付 != used）
    双端快照重证 session_graph_citations 将新执行记录接回历史修订
```

| 阶段 / 组件 | 代码位置 |
|---|---|
| 索引（`M0` + `E`，**SMASH-Exec**） | [`experiments/appworld-stage1/`](experiments/appworld-stage1/)、[`experiments/appworld-stage2/`](experiments/appworld-stage2/)、[`experiments/compacted-hypergraph/`](experiments/compacted-hypergraph/) |
| 索引（`D`-Spine、**Diary/Wiki 知识图**、**槽位边**） | [`experiments/beam-unified/`](experiments/beam-unified/)、[`experiments/slot-edges/`](experiments/slot-edges/)、[`experiments/appworld-full/`](experiments/appworld-full/) |
| 检索（**无尺度分支统一拉取** + **默认静默守望分支**） | [`experiments/beam-unified/`](experiments/beam-unified/)、[`experiments/beam-watchdog/`](experiments/beam-watchdog/)、[`experiments/longmemeval-unified/`](experiments/longmemeval-unified/)、[`experiments/longmemeval-m/`](experiments/longmemeval-m/)、[`experiments/locomo-plus-unified/`](experiments/locomo-plus-unified/)、[`experiments/locomo-unified/`](experiments/locomo-unified/) |
| 注入、守卫与形式化证明（`core/`、`pgstore/`、Lean 4） | [`core/`](core/)（Go 闭包编码、守卫、`pledge-guard` CLI）、[`pgstore/`](pgstore/)（PostgreSQL 参考存储）、[`formal/`](formal/)（36 条 Lean 4 定理 + 三方对拍）、[`experiments/external-invalidation/`](experiments/external-invalidation/)、[`experiments/live-replanning/`](experiments/live-replanning/)、[`experiments/guard-perturbation/`](experiments/guard-perturbation/) |

## 主要结果

表中所有数字均可追溯到已提交的 JSON 报告，并由 [`paper/reproducibility/verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py)（**74/74**）自动核验。完整表格、实验协议、统一术语对照表与适用边界见 [中文论文主稿](paper/smash_zh.pdf)（§3–§8）及 [`experiments/README.md`](experiments/README.md)。

| 核心发现 | 基准与设置 | 主要结果 | 状态 |
|---|---|---|---|
| 无尺度分支 `100K–1M` 长程记忆召回 + 默认静默守望分支 | `BEAM-100K/500K/1M`（480 道未触碰留出题 + 260 道开发校准题，最高约 1.84M token；`GLM-5.3-Flash` 阅读器，官方 `DS-Flash` 裁判） | 同基座 `$0` 写时 `M0-FTS5 Pull` **77.75 / 74.15** → **无尺度分支 SMASH Pull** **79.94 / 76.39** → **+默认静默守望分支** **80.15 / 76.59**（`+2.40/+2.44 pp`，双指标簇自助法 CI > 0；留出 `1M` 200 题达 **81.55 / 76.70**，较早期推送+分支架构高 `+5.00/+4.68 pp`；**94.58%** 守望静默率，740 题上守望诱导误弃答为 **0**，阅读步数 −30%，KV 缓存命中 +43.0 pp） | **已确认**（260 道缓存开发题锁定门槛后再跑 480 道未触碰留出题；`10M` 诊断实验 `70.01–71.47`，Diary 召回率 `98.48%`） |
| 零向量 `$0` 写时统一架构在长对话与认知断层基准上显著胜出 | `LongMemEval-S`（500 题）与 `LongMemEval-M`（120 题，~1.21M token，10× 规模扩展）；`LoCoMo-Plus`（401 题，`<= 60` 词反投机约束）；`LoCoMo`（1,986 题 = 1,540 Cat 1–4 + 446 Cat 5），均采用官方锁定 OpenAI 裁判 | `LongMemEval-S`：平铺 FTS5 68.20% → `SMASH Pull` **92.20%** → `+Watchdog` **93.20%**（较稠密混检 `M0` 84.40% 提升 **+8.80 pp**，*p* = $6.21 \times 10^{-8}$；弃答题 24/30 → **29/30**）。`LongMemEval-M`：57.50% → **84.17%**（**+26.67 pp**，*p* = $6.68 \times 10^{-8}$；相对 `-S` 稠密混检 `M0` 保持率达 **102.35%**；`GLM-5.3` 达 **79.17%**）。`LoCoMo-Plus`：17.71% → **78.55%**（较多查询 HyDE 53.87% 提升 **+24.19 pp**，*p* < $10^{-16}$；`GLM-5.3` `heldout80` 达 **72.50%**）。`LoCoMo`：Cat 1–4 达 **87.92%**（`+Watchdog` **87.73%**，**99.09%** 静默率，零向量持平稠密混检 `M0` 88.25%），Cat 5 对抗弃答升至 **90.58%**（较 `Pull` *p* = 0.00098） | **已确认**（开发集经 `freeze.json` 冻结后再单遍运行未见测试集；官方锁定裁判） |
| `$0` 写时执行索引召回与 `< 400 B` 对比式守望卡片提升真实 API 执行 | `AppWorld` Stage 2（585 道测试题，主终点 `Test-Challenge` 417 题，`DS-Flash`）+ `AppWorld-24` 富含失败陷阱的 `TC-dev` 在线执行 | Stage 2 **SMASH-Exec**：`TC` TGC/SGC **89.5 / 80.6** vs No-Mem 83.7 / 69.1（*p* = 0.00094；Holm 校正后显著优于 BM25+dense 84.2 / 69.8 与 WikiTrace 82.2 / 68.3；585 题综合 **90.3%**，93.2% 前缀缓存）。`AppWorld-24`：**对比式守望卡片**将 TGC 从 **14/24（58.33%）**（**SMASH-Exec** 与**循环内原码拉取**）提升至 **20/24（83.33%）**，原码过度模仿从 **4/24 降至 0/24**（陷阱子集 2/12 → **10/12**，*p* = 0.0215） | **预注册，已确认**（Stage 2：37 胜中 16 例修复 `completion_convention`；仅执行/状态类为 21 胜 12 负，*p* = 0.16）+ **配对在线消融**（`AppWorld-24`） |
| 真实代码库跨上下文压缩的执行超图回溯 | `Compacted-SWE`（取自 `SWE-ContextBench Lite` 的 11 个 GitHub 仓库共 60 组多 PR 任务对：10 开发 + 50 留出 × 2 模型，`<= 2,400 B` 注入上限） | 跨压缩检查点召回 **60/60**（滑动窗口 0/60，兄弟分支泄漏 0/60）；留出集文件定位 F1 **63.59%**（#1）、函数/代码块定位 F1 **49.28%**（较压缩摘要提升 `+9.32 pp`，Clean Pass *p* = 0.0347；以零主循环工具轮次追平循环内多轮拉取） | **已确认**（50 组未见任务对 × `DS-Flash` 与 `GLM-5.3-Flash`） |
| 第三方依赖级联失效与隐式过期基准 | NeurIPS 2026 `MEME v1.1`（100 组事件、684 道变更后问题）与未见集 `STALE`（`holdout_100` = 300 题），`DS-Flash` / `GLM-5.3-Flash` | `MEME v1.1`：SMASH（$\mathcal{M}_0 + \mathrm{Cl}_T(S) + W^\uparrow_T$）达 **88.45% / 88.45%**，大幅领先 Flat-RAG（48.83% / 52.19%）与行级状态库（50.73% / 51.46%，*p* < $10^{-60}$；级联失效题 **92.07% / 94.51%**）。`STALE`：SMASH（`D`-Spine + Watchdog）达 **75.67% / 78.00%** vs 平铺 FTS5 40.00% / 42.67%（*p* < $10^{-20}$） | **已确认**（双模型未见集评测） |
| 重度写时 LLM 摘要与无约束两两建边得不偿失 | `LoCoMo`（297 对）、`BEAM-100K`、72 个无标记修订场景 | **写时对话过滤**使 `LoCoMo` 从 81.5% 跌至 59.9%（净 **−64**）；**写时清洗+跨会话 Delta** 提出 **0** 条 `contradicts` 边；**无约束两两 LLM 建边**仍留 **86/144** 次不安全写入（BM25 为 96/144，*p* = 0.26），而封闭模式**槽位边**在冻结未见领域上实现 **36/36** `corrects`、**24/24** `requires` 与 **0/48** 不安全写入 | **预注册负面结果** + **已确认**留出集 `slot-edges` |
| 失效关闭闭包强制、多轮在线重规划与提示围栏 | `SMASH-Conformance`（120 单元 = 48 故障 + 72 可读）、`live-replanning/`、`guard-perturbation/`、2,716 边漂移压测、PostgreSQL 17 | 不安全写入：逐记录过滤 **43/48** → 闭包交付 **9/48** → 任务级守卫（$W^*_T$）**0/48**（一次性审查与两轮在线逐步重规划下均归零，并保留 **63–65/72** 可读成功率；单调用守卫下仍留 **25/48**）；**实体作用域提示围栏**在 `P0–P3` 保持 **0/48** 不安全写入且在 `P0/P1/P2/P5` 保持 **0/72** 误拦；漂移压测 **100%**（1,740/1,740）拦截且 **0%** 误删；在线存储泄漏 **64/90 → 0/90** | **已确认** + **36 条零 `sorry` Lean 4 定理**、**3,240/3,240** 守卫对拍、**520/520** 三方闭包对拍及 **124/124** 项 M1–M4 闭环核验 |

**为什么必须按闭包拦截，而不是逐条过滤？** 只过滤掉直接失效的那条记录，下游派生摘要仍留在上下文中，48 个故障单元里仍有 **43 个**会执行不安全写入。改为在交付层整组扣留任务依赖闭包（$W^\uparrow_T$），无论调用顺序如何都能降到 **9/48**。再配合工具边界上的任务级确定性守卫（$W^*_T$），无论是一次性审查整份计划还是多轮逐步在线重规划（`live-replanning/`），不安全写入都能稳定归 **0/48**（若只做单调用级守卫，完好的前置写调用会先落库，仍会留下 **25/48** 次不安全写入）。

## 复现

以下步骤用于校验 `artifacts/` 中归档的一致性套件（`SMASH-Conformance`）、缩放与问答产物（需 Go ≥ 1.25、Python ≥ 3.10；第 1–6 步全离线且只用标准库，第 7 步需 [uv](https://docs.astral.sh/uv/)，第 8 步需 PostgreSQL，第 9 步需自备模型 API key）。`experiments/` 下全部 24 组实验套件的入口见 [`experiments/README.md`](experiments/README.md)。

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

# 5. 通过本地模型路由从归档应答，经 HTTP 完整跑一遍 v13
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
| 查看全部 24 组实验目录、术语对照表、协议与运行入口 | [`experiments/README.md`](experiments/README.md) |
| 在自己的 Go 代码中接入闭包编码与守卫 | [`core/README.zh-CN.md`](core/README.zh-CN.md) |
| 查看 PostgreSQL 参考存储实现与基准测试 | [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md) |
| 查看 36 条零 `sorry` Lean 4 机械化证明与三方对拍脚本 | [`formal/README.zh-CN.md`](formal/README.zh-CN.md) |
| 执行归档套件重放或对接在线模型重跑 | [`reproduce/README.zh-CN.md`](reproduce/README.zh-CN.md) |
| 审计归档数据集、模型调用与已知缺口 | [`artifacts/README.zh-CN.md`](artifacts/README.zh-CN.md) |

## 注意事项与溯源

- **命名与术语对照：** 本项目正式定名为 **SMASH**（原工作名 `PledgeMem`）。为保证精确复现与 SHA-256 溯源一致，已冻结的归档（`artifacts/`、`PROVENANCE.json`）、Go 模块路径（`github.com/buildsense-ai/pledge-mem/{core,pgstore}`）、`core/cmd/pledge-guard` 及预注册 JSON 字段保留了历史标识符；[`experiments/README.md`](experiments/README.md) 提供了论文统一术语与代码/报告键名的完整对照表。
- **在线重跑与归档重放的区别：** 第 3–6 步对归档的模型输出做确定性重放；第 9 步（原始一致性运行花费约 $7.53）调用的是同名别名背后当前的在线模型，由于服务商会更新模型，重跑时应关注结论方向而非逐项计数一致。
- **内部服务数据与已知缺口：** 90 单元的在线存储泄漏测试在作者私有服务上完成（公开的 `pgstore/` 在独立测试集上复核了同一不变式）。早期归档中的所有已知缺口均列在 [`artifacts/README.zh-CN.md#缺口`](artifacts/README.zh-CN.md#缺口)。
- **审计追踪：** [`PROVENANCE.json`](PROVENANCE.json) 记录了每个归档文件的源版本、原始 SHA-256 与变换后的 SHA-256，`reproduce/selfcheck.py` 会核验哈希并在可逆处检查精确逆变换。

## 许可证

[Apache License 2.0](LICENSE)。
