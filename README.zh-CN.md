# SMASH

[English](README.md) · [论文（英文 PDF）](paper/smash.pdf) · [论文（中文 PDF）](paper/smash_zh.pdf) · [Apache-2.0](LICENSE)

**Structured Memory from Agent Session Hypergraphs**（基于智能体会话超图的结构化记忆）—— *Agent Memory from the Structure of Prior Sessions*。

智能体的工作历史既不是彼此独立的扁平文本块，也不是简单的两两实体三元组链，而是一张**多尺度有向超图**。扁平检索会漏掉藏在字面不相似工具返回或上下文压缩边界之后的前置条件；写时有损摘要会在未来问题未知前抹去关键原文；逐条过滤则会在底层前提失效时照常放行下游派生结论。

**SMASH** 在共享字节锚接口之上，将多会话历史统一建模为一张**非替代会话超图** $\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})$：

1. **构造（Construct：$\mathcal{M}_0, \mathcal{E}, \mathcal{D}$）：** 以 `$0` 写时 LLM 成本与零外部向量依赖保留不可变字节锚原文底座 $\mathcal{M}_0$，从日志机械派生会话内**执行超图** $\mathcal{E}$（多路执行超边 $h_m = (\mathsf{Vis}(m) \to \mathsf{Out}(m))$ 与跨压缩 checkpoint，`$0` 写时 LLM），并单向投射向下锚定 $\Mgraph_0$ 的跨会话 **$\mathcal{D}$-Spine 骨架**（`L2`/`L1`）与封闭模式**槽位超边**（`slot-edges`：`corrects`、`requires`、`supplements`）。
2. **遍历（Traverse：无尺度分支拉取 + 默认静默哨兵）：** 循环内用同一套零外部向量、零尺度分支阅读器贯穿 `100K` 至 `10M+` token（200 题 `BEAM-10M` 约 1 亿语料 token）及 6 个持续学习环境（`CL-Bench`）（$\mathcal{D}$-Spine + $O(\text{active})$ 置顶 + $\mathcal{M}_0$ SQLite FTS5 与轮次原子化 `ReadReceipt`）；主循环外配仅指针**默认静默哨兵**（`67.5%–99.1%` 静默），沿 $\mathcal{E}$ 压缩检查点回溯并投递 `< 400 B` **对比哨兵卡片**（`INVARIANT` + `DO_NOT_COPY` + `POINTER`）或前提修正，消除原码过度模仿。
3. **强制（Enforce：Lean 4 证明的失效关闭依赖闭包）：** 读时核验字节锚可见性（$\mathsf{Visible}_T$），在跨轨披露与聚合计数上强制全有或全无必披露闭包 $\mathrm{Cl}_T(S)$（门控集 $W^\uparrow_T$），并在工具边界执行无顺序依赖的任务级写守卫（$W^*_T \supseteq W^\uparrow_T$）——由 **36 条零 `sorry` Lean 4 定理**与 **520/520** 项 Lean/Python/Go 三方对拍机械化验证。

## 快速开始

依赖 **Go ≥ 1.25** 和 **Python ≥ 3.10**（仅用标准库）。以下命令全部离线运行，不消耗任何 API 额度。

```bash
# 1. Go 核心库（超图闭包编码、交付与工具边界守卫）及 PostgreSQL 参考存储
(cd core && go vet ./... && go test ./...)
(cd pgstore && go test ./...)

# 2. 核对会话超图主稿全部核心指标、17/17 实验目录逐题离线复算、超图闭环不变量（124/124）及归档一致性套件（60/60）
python3 -I paper/reproducibility/verify_v2_paper_numbers.py
python3 -I paper/reproducibility/verify_per_item_recompute.py
python3 -I paper/reproducibility/verify_closed_loop_mechanisms.py
python3 -I paper/reproducibility/verify_paper_numbers.py

# 3. 核验 Go–Lean 守卫对拍（3,240/3,240）及 Lean/Python/Go 三方闭包对拍（520/520）
python3 -I formal/verify_guard_parity.py
python3 -I formal/verify_closure_parity.py
```

## 会话超图架构

```
   原始会话日志：对话轮次、并行工具调用/返回、上下文压缩 checkpoint
                                       │
 ┌─ 1. 构造（Construct）：非替代会话超图 H = (M0, E, D)
 │  M0: 无损字节锚原文底座（$0 写时 LLM，零外部向量模型）
 │  E:  多路执行超边 h_m = (Vis(m) -> Out(m)) + 跨压缩 checkpoint（$0）
 │  D:  Diary/Wiki L2->L1 骨架 + 封闭模式槽位超边（requires, corrects, supplements）
 │                                     │
 ├─ 2. 遍历（Traverse）：无尺度分支拉取 + 主循环外默认静默哨兵
 │  循环内 Pull：D-Spine（<= 96 KB 内联 L1 / 自动 SPINE FRAME）+ 置顶 + M0 SQLite FTS5
 │  循环外哨兵（68-99% 静默）：E 跨压缩回溯 + < 400 B 对比哨兵卡片 / 前提核查
 │                                     │
 └─ 3. 强制（Enforce）：失效关闭超图依赖闭包（36 条零 sorry Lean 4 定理）
    Visible_T 字节锚重证 -> 原子依赖闭包 Cl_T(S)（门控 W^↑_T）-> 任务级写守卫 W*_T
```

## 四大超图支柱核心结果

所有数据均由 [`paper/reproducibility/verify_v2_paper_numbers.py`](paper/reproducibility/verify_v2_paper_numbers.py) 自动核验。完整实验协议与适用边界见 [中文论文主稿](paper/smash_zh.pdf) 与 [`experiments/README.md`](experiments/README.md)（15 组核心超图实验套件）。

| 会话超图支柱 | 评测基准 | 核心结果 | 状态 |
|---|---|---|---|
| **1. 非替代超图构造**（$\mathcal{M}_0, \mathcal{E}, \mathcal{D}$） | 1,983 份真实编码日志；`LoCoMo` (297)；`BEAM-100K`；`slot-edges` (72 开发 + 24 未见) | 真实日志含 **11.5–15.9%** 并行超边与 **21.0%** 压缩会话。写时有损对话过滤使 `LoCoMo` 暴跌 **81.5% → 59.9%**（*p* < $10^{-4}$），两两 LLM 建边失效（*p* = 0.26）；闭词表 **`slot-edges`** 在冻结未见领域实现 **36/36** `corrects`、**24/24** `requires` 与 **0/48** 不安全写入 | 预注册负结果 + **已确认**留出集 |
| **2. 执行超图遍历**（$\mathcal{E}$ + 对比哨兵） | `Compacted-SWE`（60 组 GitHub 多 PR 对 × 2 模型）；`AppWorld`（585 测试题 + `AppWorld-24`） | `Compacted-SWE`：跨压缩召回 **60/60**（窗口 0/60，兄弟泄漏 0/60），File F1 **63.59%**（#1），Loc F1 **49.28%**（较压缩摘要 `+9.32 pp`，*p* = 0.0347）。`AppWorld`：`$0` 写时 **SMASH-Exec** 将 `TC`（417 题）提至 **89.5 / 80.6** vs No-Mem 83.7 / 69.1（*p* = 0.00094；585 题 **90.3%**，漂移边 **100%** 扣留）；`< 400 B` **对比哨兵卡片**将 `AppWorld-24` 从 **14/24 提至 20/24**（陷阱 **2/12 → 10/12**，*p* = 0.0215，**0/24** 过度模仿） | **已确认** + 配对在线消融 |
| **3. 跨会话超图 Pull + 静默哨兵**（$\mathcal{D} + \mathcal{M}_0$，零向量） | 未触碰留出 `BEAM-100K/500K/1M`（480 题）；`LongMemEval-S` (500) 与 `-M` (120, 1.21M tok)；`LoCoMo-Plus` (401)；`LoCoMo` (1,986) | `BEAM`（同基座 `GLM-5.3`）：`M0-FTS5` 77.75 / 74.15 → `Pull+哨兵` **80.15 / 76.59**（`1M` **81.55 / 76.70**，**94.58%** 静默，740 题 **0** 假弃权，步数 −30%）。官方 OpenAI 裁判（`$0` 写，零向量）：`LongMemEval-S` **93.20%**（弃权 **29/30**）；`LongMemEval-M` **84.17%**（十倍扩展保持率 **102.35%**）；`LoCoMo-Plus` **78.55%**（平铺 FTS5 17.71%）；`LoCoMo` Cat 1–4 **87.92%**、Cat 5 **90.58%**（**99.09%** 静默） | **已确认**（开发集冻结 → 未见集） |
| **4. 失效关闭依赖闭包**（$\mathrm{Cl}_T(S), W^\uparrow_T, W^*_T$） | `SMASH-Conformance`（120c + 在线重规划 + `P0–P5`）；NeurIPS'26 `MEME v1.1` (684q)；`STALE` (300p)；PostgreSQL 17；Lean 4 | 不安全写入：逐记录 **43/48** → 闭包交付 **9/48** → 任务级守卫 $W^*_T$ **0/48**（重放与在线重规划均归零，可读 **63–65/72**，单调用逐步守卫仍留 **25/48**）。`MEME v1.1`：**88.45% / 88.45%** vs 平铺 48.83% & 行级库 50.73%（*p* < $10^{-60}$，级联 **92.07% / 94.51%**）。`STALE`：**75.67% / 78.00%** vs 40.00% / 42.67%（*p* < $10^{-20}$）。PG 跨轨泄漏 **64/90 → 0/90** | **已确认** + **36** 条 Lean 4 定理（**520/520** 三方对拍） |

## 仓库目录导航

| 目录 | 内容说明 |
|---|---|
| [`paper/`](paper/README.zh-CN.md) | 英文（[`smash.pdf`](paper/smash.pdf)）与中文（[`smash_zh.pdf`](paper/smash_zh.pdf)）论文、矢量图表与 `$0` 自动核验脚本 |
| [`core/`](core/README.zh-CN.md) | Go 依赖闭包编码（`applicability/2`）、`ReadReceipt` 与 `pledge-guard`（$W^*_T$ + 实体作用域提示围栏） |
| [`pgstore/`](pgstore/README.zh-CN.md) | PostgreSQL 17 会话超图参考存储（`Backtrace`、`ReadClosureFrontier`、`CountClosureAware`、`SearchFTS`） |
| [`formal/`](formal/README.zh-CN.md) | 6 模块共 36 条零 `sorry` Lean 4 机械化定理 + `3,240/3,240` 守卫与 `520/520` 三方闭包对拍工具 |
| [`experiments/`](experiments/README.md) | 围绕会话超图四大支柱组织的 15 组自包含实验套件 |
| [`reproduce/`](reproduce/README.zh-CN.md) & [`artifacts/`](artifacts/README.zh-CN.md) | 确定性重放框架与经 `PROVENANCE.json` SHA-256 锁定的归档一致性产物 |

## 许可证

[Apache License 2.0](LICENSE)。
