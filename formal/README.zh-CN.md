# formal

[English](README.md)

基于 **Lean 4（`v4.36.0`）** 对 **SMASH** 会话超图回溯、必披露依赖闭包、快照溯源核验、双集合扣留门控（$`W^{\uparrow}_T \subseteq W^*_T`$）、任务级工具边界写守卫及五项结构优化的零外部依赖机械化证明（对应 [`paper/smash.tex`](../paper/smash.tex) 第 2–3 节、附录 A 表 8 与 [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)）。

全部 6 个模块共 **39 条机器检验定理**仅依赖 Lean 4 标准库（无需 `mathlib`，**`0` `sorry`**，**`0` 自定义 `axiom`**）：其中 **32 条为全称量化的一般性定律**，**7 条为固定实例上的构造性见证**（`searchPostLimit_can_false_empty`、`rowLevel_leaks_while_closureAware_blocks`、`withheldUp_strict_subset_withheldUnion`、`rowLevelCount_leaks_faulted_closure_siblings`、`dependency_guard_order_dependent`、`polarized_eliminates_bridge_contagion`、`entryManifest_eliminates_same_day_false_drop`）。

## 快速验证（安装工具链后完全离线）

使用 [`mise`](https://mise.jdx.dev/)（锁定于 [`../mise.toml`](../mise.toml)）或 [`elan`](https://github.com/leanprover/elan)（锁定于 [`lean-toolchain`](lean-toolchain)）：

```bash
mise install && mise run formal         # 在仓库根目录一键编译 39 条定理并执行全部对拍校验
# 或在 formal/ 目录下分步执行：
cd formal
mise exec -- lake build                 # 编译全部 6 个证明模块及 `lean-guard` 与 `lean-closure-cli`
mise exec -- lake test                  # 核验全部 39 条定理签名、#print axioms 公理审计与内置测试
python3 -I verify_guard_parity.py       # 3,240/3,240 归档用例 Lean `lean-guard` vs Go `pledge-guard` 差分对拍
python3 -I verify_closure_parity.py     # 520/520 图实例 Lean vs Python vs Go 三方闭包与 W_up <= W_star 对拍
```

## 论文命题 — 代码实现 — Lean 4 定理映射

### 1. 论文核心系统不变量（`Hypergraph`、`Closure`、`Gate`、`Guard`）

| SMASH 论文命题 | Go / SQL / Python 实现 | Lean 4 模块与核心定理 |
|---|---|---|
| **§2.2 定义 2 & §3.2**：执行超图 $\mathcal{E}$、并行兄弟隔离、跨压缩检查点可达性 | [`pgstore/hypergraph.go`](../pgstore/hypergraph.go) `PutArtifact`、`AppendHyperedge`、`AppendCheckpoint`、`Backtrace` | [`SmashFormal/Hypergraph.lean`](SmashFormal/Hypergraph.lean)：`parallel_sibling_not_visible`、`backtrace_excludes_parallel_siblings`、`compaction_preserves_ancestor_reachability`、`strict_reach_irreflexive` |
| **§2.2 定义 3**：必披露闭包 $\mathrm{Cl}_T(S)$ 最小不动点、种子并集可加性、弱边排除 | [`pgstore/closure.go`](../pgstore/closure.go) `stage`；[`experiments/beam-unified/unified_pull.py`](../experiments/beam-unified/unified_pull.py) `closure_bfs_py` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`closure_least_fixed_point`、`weak_links_excluded_from_closure`、`closure_union_additive` |
| **§4.1 & 附录 A**：有噪建边下的边集单调性与闭包误差夹逼 | [`core/knowledge/corrects_gate.go`](../core/knowledge/corrects_gate.go) `EvaluateCorrectsGate` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`closure_monotone_links`（辅助引理）、`closure_error_bracketing` |
| **§3.3（`Visible_T`）**：快照字节区间溯源重证与深度 16 血缘上界 | [`pgstore/schema.sql`](../pgstore/schema.sql) `pm_projection_reason`、`pm_revision_reason` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`checkProjectionChain_isNone_iff`（辅助引理）、`projectionVisible_depth16_rejected` |
| **§3.3 系统不变量 1**：含环/菱形图 $B_V$ 步终止、全有或全无交付、无误拒充要条件（`iff`）、多种子 `partial_withheld` | [`pgstore/closure.go`](../pgstore/closure.go) `ReadClosure`、`ReadDelivery` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`bfsStageLoop_terminates_in_node_budget`、`readClosure_all_or_nothing`、`readClosure_complete`、`readClosure_ok_iff`、`readDelivery_sound_and_closed` |
| **§3.2 & 附录 A**：`LIMIT` 前置溯源过滤（零过期泄漏、零虚假空页） | [`pgstore/search.go`](../pgstore/search.go) `Search` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean)：`searchPreLimit_no_leak_and_nonempty`、`searchPostLimit_can_false_empty` |
| **§3.3（$`W^{\uparrow}_T \subseteq W^*_T`$）**：跨轨闭包感知披露门控 $`W^{\uparrow}_T`$、双集合包含与严格真包含分离 $`W^{\uparrow}_T \subsetneq W^*_T`$ 及并集快路径回退 | [`pgstore/gate.go`](../pgstore/gate.go) `Gate` + [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean) `checkEntriesFastFallback`（附录 A 多种子并集快路径与逐条 `closureHealthy` 回退）+ [`LeanClosureCli.lean`](LeanClosureCli.lean) | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean)：`gateClosureAware_sound_and_complete`、`withheldUp_subset_withheldUnion`、`withheldUp_strict_subset_withheldUnion`、`union_fast_path_sound`、`rowLevel_leaks_while_closureAware_blocks` |
| **§3.3 & §4.4 表 6**：单调用 `Dependency` 顺序依赖反例 vs. 任务级 `Task`（$`W^*_T`$）任意顺序零不安全写入 | [`core/guard/guard.go`](../core/guard/guard.go) `Withheld`、`Check`、`Evaluate` + [`LeanGuardCli.lean`](LeanGuardCli.lean) | [`SmashFormal/Guard.lean`](SmashFormal/Guard.lean)：`withheld_contains_entire_faulted_closure`、`dependency_guard_order_dependent`、`task_guard_step_blocks_any_order`、`task_guard_preserves_healthy_writes` |

### 2. 结构化读取与聚合统计原语（[`SmashFormal/Primitives.lean`](SmashFormal/Primitives.lean)）

| SMASH 论文命题 | Go / SQL 实现 | Lean 4 定理 |
|---|---|---|
| **§3.2（`scan_timeline`）**：`LIMIT` 前置时间线范围扫描严格有序、零越界泄漏、零虚假空页 | [`pgstore/primitives.go`](../pgstore/primitives.go) `ScanProjectionsTimeline`、`ScanEntriesRange` | `timelineRangeScan_strict_order_and_visible` |
| **§3.3（`CountClosureAware`）**：朴素行级 `COUNT(*)` 泄漏故障闭包可读兄弟条目（$`W^{\uparrow}_T`$ 侧信道） | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountRowLevel` vs. `CountClosureAware` | `rowLevelCount_leaks_faulted_closure_siblings` |
| **§3.3（`CountClosureAware`）**：闭包感知计数对增删/篡改 $W^{\uparrow}_T$ 条目严格不变，且对健康闭包精确无误漏 | [`pgstore/primitives.go`](../pgstore/primitives.go) `CountClosureAware` | `closureAwareCount_non_leakage_and_exact` |
| **附录 A 表 8**：任意去重覆盖桶键上的分桶闭包感知计数之和恒等于全局总数 | [`pgstore/primitives.go`](../pgstore/primitives.go) `GroupCountByDocClosureAware` | `closureAwareGroupCount_partition_additive` |

### 3. 四项形式化结构优化（[`SmashFormal/Optimizations.lean`](SmashFormal/Optimizations.lean)）

| 优化机制 | Go / SQL 实现 | 解决的结构瓶颈 | 形式化定理 |
|---|---|---|---|
| **极性有向闭包（Polarized Closure）** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadPolarizedClosure` | 共享 `supplements`/`corrects` 修饰节点将无关规则连入同一故障分量 | `polarized_subset_unpolarized`、`polarized_preserves_modifiers_and_prereqs`、`polarized_eliminates_bridge_contagion` |
| **条目级溯源清单（Entry-Granularity Manifest）** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `CommitEntries`、`ReadEntryClosure`；[`pgstore/gate.go`](../pgstore/gate.go) `GateEntryAware` | 按日文档修订 `(doc, rev)` 共驻导致的同日误扣 | `entryGate_sound_and_complete`、`entryManifest_eliminates_same_day_false_drop` |
| **覆盖前沿商集折叠（Supersession Quotient）** | [`pgstore/optimizations.go`](../pgstore/optimizations.go) `ReadClosureFrontier`（365 天 `< 1 kB`） | 跨月每日线性覆盖链字节线性膨胀 | `supersessionQuotient_preserves_maximal_active`、`supersessionChain_constant_one_for_all_days`（$`\forall\,\text{days} \in \mathbb{N}`$，交付节点数 $`= 1`$） |
| **混合凭证守卫（`Lexical ∪ Cited`）** | [`core/guard/guard.go`](../core/guard/guard.go) `Hybrid` | 高危 `Destructive` 工具在参数别名传递下绕过纯词法归因 | `hybridGuard_subsumes_lexical_and_cited`、`hybridGuard_blocks_uncited_or_faulted_destructive` |
| **锚点并集补充链定容折叠（Anchor-Union Compaction）** | [`core/knowledge/discriminative.go`](../core/knowledge/discriminative.go) `CompactSupplementCluster`；[`pgstore/discriminative.go`](../pgstore/discriminative.go) `CompactSupplementChain` | 消除 `supplements` 单调补丁膨胀并 100% 保持底层 $\mathcal{M}_0$ 失效扣留等价性 | `anchorUnionCompaction_preserves_entryVisibility` |

## 适用边界

1. **函数式规范验证与三方差分对拍（`3,240/3,240` & `520/520`）**：Lean 模块证明的是 Go/SQL/Python 内核的纯函数式规范模型。[`verify_guard_parity.py`](verify_guard_parity.py) 在全部 `3,240` 个归档评测上核验编译后的 `lean-guard` 与 Go [`core/cmd/pledge-guard`](../core/cmd/pledge-guard) 行为 `0` 偏差；[`verify_closure_parity.py`](verify_closure_parity.py) 在 `520` 个含环、菱形及故障多文档图实例（含 `153` 个严格 $W^{\uparrow}_T \subsetneq W^*_T$ 见证）与 6 个多修订及深度 16 边界单元测试上核验编译后的 [`LeanClosureCli.lean`](LeanClosureCli.lean)（`lean-closure-cli`）、Python [`unified_pull.py`](../experiments/beam-unified/unified_pull.py)（`Runtime.closure_bfs_py`）与 Go [`core/guard`](../core/guard/guard.go) 三方集合精确一致（`0` 偏差）；逐条款 SQL↔Lean 审计见 [`THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)。PostgreSQL `REPEATABLE READ` 隔离与 SHA-256 抗碰撞性作为显式环境前提建模。
2. **基准评测准确率属于统计实证**：下游基准（`AppWorld`、`BEAM`、`LongMemEval`、`LoCoMo`、`MEME`、`STALE`、`CL-Bench`）上的准确率提升由 [`experiments/`](../experiments/README.zh-CN.md) 与 [`reproduce/`](../reproduce/README.zh-CN.md) 实证检验，不属于演绎定理范畴。
