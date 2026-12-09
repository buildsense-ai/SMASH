# `formal/` — SMASH 的 Lean 4 机械化证明与差分对拍

[English](README.md)

基于 **Lean 4（`v4.36.0`）** 对 **SMASH** 核心离散理论（会话超图可见性、必披露闭包最小不动点、深度 16 溯源重证、有界去重 BFS 全有或全无交付与反向完备充要条件、跨轨门控 $W^*_T$、任务级工具边界守卫顺序无关性）及四项架构演进优化进行零外部依赖的机器检验形式化证明（对应 [`paper/smash_zh.tex`](../paper/smash_zh.tex) 第 2–3 节与 [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)）。

全部 6 个模块共 **36 条定理**仅依赖 Lean 4 标准库（无需下载 `mathlib`），**零 `sorry`**、**零自定义 `axiom`**；同时提供 [`lean-guard`](LeanGuardCli.lean) 与 [`lean-closure-cli`](LeanClosureCli.lean) CLI 可执行程序，分别在 `AgentAction-Bench v13` 全部 **3,240/3,240** 个真实归档评测上与 Go [`core/cmd/pledge-guard`](../core/cmd/pledge-guard) 实现逐项 0 偏差对拍，以及在 **520/520** 个图实例（含 153 个严格 $W^\uparrow_T \subsetneq W^*_T$ 见证）上与 Python [`closure_bfs_py`](../experiments/beam-unified/unified_core.py) 和 Go [`core/guard`](../core/guard/guard.go) 实现三方集合精确闭包与门控 0 偏差对拍（[`verify_closure_parity.py`](verify_closure_parity.py)）。

36 条定理中 **30 条为一般性定律**，**6 条为构造性见证**——在固定测试实例上（经 `decide` 或显式存在量词）证明的反例或分离结论：`searchPostLimit_can_false_empty`, `rowLevel_leaks_while_closureAware_blocks`, `rowLevelCount_leaks_faulted_closure_siblings`, `dependency_guard_order_dependent`, `polarized_eliminates_bridge_contagion`, `entryManifest_eliminates_same_day_false_drop`。这些见证说明某种失效模式确实存在，或某一设计在具体存储上可避免它，并非全称量化的不变式。

## 快速验证（安装工具链后完全离线）

使用 [`mise`](https://mise.jdx.dev/)（版本锁定于 [`mise.toml`](mise.toml)）或 [`elan`](https://github.com/leanprover/elan)（锁定于 [`lean-toolchain`](lean-toolchain)）：

```bash
cd formal
mise install                            # 首次安装 Lean 4.36.0 工具链
mise exec -- lake build                 # 编译全部 6 个证明模块与 `lean-guard` CLI
mise exec -- lake test                  # 核验全部 36 条定理签名、#print axioms 公理审计与内置测试
python3 -I verify_guard_parity.py       # 跑通 3,240/3,240 归档用例 Lean `lean-guard` vs Go `pledge-guard` 差分对拍
python3 -I verify_closure_parity.py     # 跑通 520/520 图实例 Lean vs Python vs Go 三方闭包与 W_up <= W_star 对拍
```

## 论文命题 — Go/SQL 实现 — Lean 4 定理映射

### 1. 论文核心系统不变量（`Hypergraph`、`Closure`、`Gate`、`Guard`）

| 论文定义 / 不变量 | 仓库参考实现 | Lean 4 模块与核心定理 |
|---|---|---|
| **定义 1 & §3.2**：会话超图 $\mathcal{E}$、并行兄弟隔离、跨压缩 checkpoint 溯源可达性 | [`pgstore/hypergraph.go`](../pgstore/hypergraph.go) `PutArtifact`、`AppendHyperedge`、`AppendCheckpoint`、`Backtrace` | [`SmashFormal/Hypergraph.lean`](SmashFormal/Hypergraph.lean)：`parallel_sibling_not_visible`、`backtrace_excludes_parallel_siblings`、`compaction_preserves_ancestor_reachability`、`strict_reach_irreflexive` |
| **定义 2**：必披露闭包 $\mathrm{Cl}_T(S)$ 最小不动点、弱边排除、种子并集可加性 | [`pgstore/closure.go`](../pgstore/closure.go) `stage` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`closure_least_fixed_point`、`weak_links_excluded_from_closure`、`closure_union_additive` |
| **注 2（`rem:asymmetry`）**：噪声自动建边下的单调性与误差夹逼 | §3.4 / RQ3 建边误差分析 | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`closure_monotone_links`、`closure_error_bracketing` |
| **不变量 2(a)**：快照溯源 $\mathsf{Visible}_T$ 与深度 16 血缘上界护栏 | [`pgstore/schema.sql`](../pgstore/schema.sql) `pm_projection_reason`、`pm_revision_reason` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`checkProjectionChain_isNone_iff`、`projectionVisible_depth16_rejected` |
| **算法 1 & 不变量 1**：含环/菱形图 $B_V$ 步终止、全有或全无交付、无误拒反向完备充要条件（`iff`）、`partial_withheld` 多选种子隔离 | [`pgstore/closure.go`](../pgstore/closure.go) `ReadClosure`、`ReadDelivery` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`bfsStageLoop_terminates_in_node_budget`、`readClosure_all_or_nothing`、`readClosure_complete`、`readClosure_ok_iff`、`readDelivery_sound_and_closed` |
| **不变量 2(b)**：`LIMIT` 前置溯源过滤（零过期泄漏、零虚假空页） | [`pgstore/search.go`](../pgstore/search.go) `Search` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean)：`searchPreLimit_no_leak_and_nonempty`、`searchPostLimit_can_false_empty` |
| **不变量 2(c) & 附录 A.2**：跨轨闭包门控 $W^*_T$ 与并集快路径回退零误杀 | [`pgstore/gate.go`](../pgstore/gate.go) `Gate` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean)：`gateClosureAware_sound_and_complete`、`union_fast_path_sound`、`rowLevel_leaks_while_closureAware_blocks` |
| **§3.3 & 表 1–2**：单调用依赖守卫执行顺序依赖 vs. 任务级守卫（$W^*$）任意顺序零不安全写入 | [`core/guard/guard.go`](../core/guard/guard.go) + [`LeanGuardCli.lean`](LeanGuardCli.lean) | [`SmashFormal/Guard.lean`](SmashFormal/Guard.lean)：`withheld_contains_entire_faulted_closure`、`dependency_guard_order_dependent`、`task_guard_step_blocks_any_order`、`task_guard_preserves_healthy_writes` |

### 2. 结构化读取原语（[`SmashFormal/Primitives.lean`](SmashFormal/Primitives.lean)）

| 论文定义 / 不变量 | 仓库参考实现 | Lean 4 定理 |
|---|---|---|
| **不变量 2(d)**：`LIMIT` 前置时间线范围扫描严格有序、零越界/不可见泄漏、零虚假空页 | [`pgstore/primitives.go`](../pgstore/primitives.go) `ScanProjectionsTimeline`、`ScanEntriesRange` | `timelineRangeScan_strict_order_and_visible` |
| **不变量 2(e)**：朴素行级 `COUNT(*)` 泄漏故障闭包兄弟条目（$W^*_T$ 侧信道污染跨会话总量） | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountRowLevel` vs `CountClosureAware` | `rowLevelCount_leaks_faulted_closure_siblings`（构造性见证：活跃 `e1` 强制依赖已撤回 `e2`，`countRowLevel > 0` 而 `countClosureAware = 0`） |
| **不变量 2(e)**：闭包感知计数对增删/篡改 $W^*_T$ 条目严格不变（零侧信道泄漏），且对健康闭包精确无误漏 | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountClosureAware` | `closureAwareCount_non_leakage_and_exact` |
| **不变量 2(e′)**：任意覆盖性去重桶键上分桶闭包感知计数之和精确等于全局总数（`multi_session_reasoning`） | [`pgstore/primitives.go`](../pgstore/primitives.go) `GroupCountByDocClosureAware` | `closureAwareGroupCount_partition_additive` |

### 3. 四项理论与架构演进优化（[`SmashFormal/Optimizations.lean`](SmashFormal/Optimizations.lean)）

| 优化机制 | 仓库 Go / SQL 参考实现 | 解决的理论/系统边界 | 形式化定理 |
|---|---|---|---|
| **极性有向闭包（Polarized Closure）** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadPolarizedClosure` | 消除共享 `supplements`/`corrects` 修饰语将无关规则焊成同一故障连坐分量 | `polarized_subset_unpolarized`、`polarized_preserves_modifiers_and_prereqs`、`polarized_eliminates_bridge_contagion` |
| **条目级溯源清单（Entry-Granularity Manifest）** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `CommitEntries`、`ReadEntryClosure`；[`pgstore/gate.go`](../pgstore/gate.go) `GateEntryAware` | 消除按日文档修订 `(doc, rev)` 同日多条目陪绑误杀（注 `rem:granularity`） | `entryGate_sound_and_complete`、`entryManifest_eliminates_same_day_false_drop` |
| **全量取代商集折叠（Supersession Quotient）** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadClosureFrontier`（365 天 `<1 kB`） | 解决长周期每日线性修订链约 57 天触顶 16 kB 预算拒收难题 | `supersessionQuotient_preserves_maximal_active`、`supersessionChain_constant_one_for_all_days`（对任意 $\text{days} \in \mathbb{N}$ 交付节点数恒为 $1$） |
| **混合凭证守卫（`Lexical ∪ Cite-to-Act`）** | [`core/guard/guard.go`](../core/guard/guard.go) `Hybrid` | 堵住高危 `Destructive` 工具在参数别名/间接传递下绕过纯词法归因的缺口 | `hybridGuard_subsumes_lexical_and_cited`、`hybridGuard_blocks_uncited_or_faulted_destructive` |

## 适用边界说明

1. **函数式规范验证 + 3,240 用例守卫对拍 + 520 用例三方闭包/门控对拍**：Lean 模块证明的是 Go/SQL/Python 参考实现的纯函数式规范模型。[`verify_guard_parity.py`](verify_guard_parity.py) 在全部 3,240 个归档评测上交叉验证编译后的 `lean-guard` 与 Go `pledge-guard` 行为 100% 一致；[`verify_closure_parity.py`](verify_closure_parity.py) 在 520 个含环、菱形、多修订及故障图实例（含 153 个严格 $W^\uparrow_T \subsetneq W^*_T$ 见证）上交叉验证编译后的 [`LeanClosureCli.lean`](LeanClosureCli.lean)（`lean-closure-cli`）、Python `beam-unified` `Runtime.closure_bfs_py` 与 Go `core/guard` 行为 100% 一致（0 偏差）；检索与计数的 SQL↔Lean 对应审计见 [`THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)。PostgreSQL `REPEATABLE READ` 隔离与 SHA-256 抗碰撞性作为显式环境前提建模。
2. **经验结论归属实验复现**：`AppWorld`、`LongMemEval`、`LoCoMo` 的准确率提升及 LLM 自动建边 $F_1$ 属于统计实证结论，由 [`reproduce/`](../reproduce/) 与 [`experiments/`](../experiments/) 验证。
