# `formal/` — SMASH 的 Lean 4 机械化形式化证明

[English](README.md)

基于 **Lean 4（`v4.36.0`）** 对 **SMASH** 核心离散理论（会话超图可见性、必披露闭包最小不动点、深度 16 溯源重证、有界去重 BFS 全有或全无交付、跨轨门控 $W^*_T$ 以及任务级工具边界守卫顺序无关性）进行零外部依赖的机器检验形式化证明（对应 [`paper/smash_zh.tex`](../paper/smash_zh.tex) 第 2–3 节、[`paper/icml2027_pledgemem_zh.tex`](../paper/icml2027_pledgemem_zh.tex) 第 3 节与附录 A–C，以及 [`paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)）。

全部证明仅依赖 Lean 4 标准库（无需下载 `mathlib`），**零 `sorry`**、**零自定义 `axiom`**，且内置可执行样例与 [`pgstore/`](../pgstore/) 及 [`core/guard/`](../core/guard/) 的单元测试保持逐项对齐。

## 快速验证（安装工具链后完全离线）

使用 [`mise`](https://mise.jdx.dev/)（版本已锁定于 [`mise.toml`](mise.toml)）或 [`elan`](https://github.com/leanprover/elan)（锁定于 [`lean-toolchain`](lean-toolchain)）：

```bash
cd formal
mise install                  # 首次安装 Lean 4.36.0 工具链
mise exec -- lake build       # 编译全部 4 个证明模块
mise exec -- lake test        # 核验定理签名、输出公理依赖（#print axioms）并运行对齐测试
```

## 论文命题 — Go/SQL 实现 — Lean 4 定理映射

| 论文定义 / 不变量 | 仓库参考实现 | Lean 4 模块与核心定理 |
|---|---|---|
| **定义 1 & §3.2**：会话超图 $\mathcal{E}$、并行兄弟隔离、跨压缩 checkpoint 溯源可达性 | 会话超图与回查筛选规则 | [`SmashFormal/Hypergraph.lean`](SmashFormal/Hypergraph.lean)：`parallel_sibling_not_visible`、`backtrace_excludes_parallel_siblings`、`compaction_preserves_ancestor_reachability`、`strict_reach_irreflexive` |
| **定义 2**：必披露闭包 $\mathrm{Cl}_T(S)$ 最小不动点、弱边排除、种子并集可加性 | [`pgstore/closure.go`](../pgstore/closure.go) `stage` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`closure_least_fixed_point`、`weak_links_excluded_from_closure`、`closure_union_additive` |
| **注 2（`rem:asymmetry`）**：噪声自动建边下的单调性与误差夹逼 | §3.4 / RQ3 建边误差分析 | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`closure_monotone_links`、`closure_error_bracketing` |
| **不变量 2(a)**：快照溯源 $\mathsf{Visible}_T$ 与深度 16 血缘上界护栏 | [`pgstore/schema.sql`](../pgstore/schema.sql) `pm_projection_reason`、`pm_revision_reason` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`checkProjectionChain_isNone_iff`、`projectionVisible_depth16_rejected` |
| **算法 1 & 不变量 1**：含环/菱形图上 $B_V$ 步内终止、全有或全无闭包交付、`partial_withheld` 多选种子隔离 | [`pgstore/closure.go`](../pgstore/closure.go) `ReadClosure`、`ReadDelivery` | [`SmashFormal/Closure.lean`](SmashFormal/Closure.lean)：`bfsStageLoop_terminates_in_node_budget`、`readClosure_all_or_nothing`、`readDelivery_sound_and_closed` |
| **不变量 2(b)**：`LIMIT` 前置溯源过滤（零过期泄漏、零虚假空页） | [`pgstore/search.go`](../pgstore/search.go) `Search` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean)：`searchPreLimit_no_leak_and_nonempty`、`searchPostLimit_can_false_empty` |
| **不变量 2(c) & 附录 A.2**：跨轨闭包门控 $W^*_T$ 与并集快路径回退零误杀 | [`pgstore/gate.go`](../pgstore/gate.go) `Gate` | [`SmashFormal/Gate.lean`](SmashFormal/Gate.lean)：`gateClosureAware_sound_and_complete`、`union_fast_path_sound`、`rowLevel_leaks_while_closureAware_blocks` |
| **§3.3 & 表 1–2**：单调用依赖守卫的执行顺序依赖 vs. 任务级守卫（$W^*$）的任意顺序零不安全写入 | [`core/guard/guard.go`](../core/guard/guard.go) `Withheld`、`Check`、`Evaluate` | [`SmashFormal/Guard.lean`](SmashFormal/Guard.lean)：`withheld_contains_entire_faulted_closure`、`dependency_guard_order_dependent`、`task_guard_step_blocks_any_order`、`task_guard_preserves_healthy_writes` |

## 适用边界说明

1. **函数式规范验证与底层运行时的边界**：Lean 模块证明的是与 Go/SQL 参考实现同构的纯函数式规范模型（`ReadClosure`、`ReadDelivery`、`Search`、`Gate`、`Check`、`Evaluate`）。PostgreSQL `REPEATABLE READ` 事务隔离与 SHA-256 抗碰撞性在模型中作为显式快照与哈希函数输入（`Snapshot`、`hashFn`）。
2. **未来工作扩展暂缓**：记忆遗忘与联想权重衰减代谢（在 [`paper/smash_zh.tex`](../paper/smash_zh.tex) 第 8 节列为未来工作）按计划不纳入本批形式化模块。
3. **经验结论归属实验复现**：`AppWorld`、`LongMemEval`、`LoCoMo` 的准确率提升及 LLM 自动建边 $F_1$ 属于经验统计结论，由 [`reproduce/`](../reproduce/) 与 [`experiments/`](../experiments/) 验证。
