# core

[English](README.md)

**SMASH** 的零第三方依赖 Go 核心内核：实现依赖闭包紧凑编码（`applicability/2`）、轮次原子化日志分页（`ReadReceipt`）以及确定性工具边界写守卫（`pledge-guard`）。

## 使用与测试

依赖 **Go ≥ 1.25**（`0` 第三方依赖，完全离线运行）：

```bash
cd core
go vet ./...
go test ./...

# 通过标准输入运行独立的工具边界写守卫 CLI（每行一条 JSON 请求）
echo '{"kind":"task","tools":{"restore_snapshot":"write"},"ident_args":["cluster"],"store":{"records":[{"id":"e1","text":"restore_snapshot db1","valid":false}]},"calls":[{"tool":"restore_snapshot","args":{"cluster":"db1"}}]}' | go run ./cmd/pledge-guard
```

构建按日文档并调用 `EncodeGraphDeliveryView`、`MergeWithheld` 与 `DeriveWitnessLineage` 的完整 Go 示例见 [`../artifacts/icml-abc/action-bench/graphhelper/main.go`](../artifacts/icml-abc/action-bench/graphhelper/main.go)。

## 包接口说明

### 1. `knowledge/` —— 依赖闭包、分页收据与字节锚校验

| 文件 | 契约与在 SMASH 中的职责 |
|---|---|
| `graph.go` | `memory-graph/1` 类型化依赖闭包契约（$`\mathrm{Cl}_T(S)`$）及节点/边/字节预算上限（§2.2 定义 3、§3.3 系统不变量 1）。 |
| `graph_delivery.go` | `EncodeGraphDeliveryView`：全有或全无原子闭包交付（任一预算超限或溯源失败即整体扣留）。`MergeWithheld` 与 `DeriveWitnessLineage` 生成 `withheld-reasons/1` 与 `witness-lineage/1`。 |
| `applicability.go` | `EncodeApplicabilityCompact`（`applicability/2`）：驻留二元组紧凑无损编码（§3.3、图 5b）；`EncodeApplicabilityInterned`（`applicability/3`）提供按闭包驻留变体。 |
| `withheld.go` | 零内容泄漏的封闭扣留原因码（仅返回原因码、所需补充证据与标识符）。 |
| `read_receipt.go` | `PageTurns`、`RenderReadPage`、`VerifyReadReceipt`：$`\mathcal{M}_0`$ 轮次原子化分页（§3.2），无静默截断，恢复游标绑定请求 SHA-256 哈希。 |
| `closure_receipt.go` | `ClosureReceipt`：多种子闭包组装分类收据（`admitted`、`dropped_budget`、`withheld`、`top5_dropped`；§3.3）。 |
| `corrects_gate.go` | `EvaluateCorrectsGate`：对自动抽取 `corrects` 边执行确定性声明式取代核验（§4.1 脚注）。 |
| `discriminative.go` | `DiffCallVisibility`、`BuildContrastiveLearningDraft`、`CompactSupplementCluster`、`SelectInlineEntries`、`ClassifyFeedbackAttribution`、`EvenSplitHopCaps`、`BuildCoverageReceipt`、`BuildConjunctiveCoverageReceipt`、`BuildPagedSearchReceipt`、`VerifyPagedSearchCursor`、`SelectContextRoute`、`ShouldReverifyPreChangepoint`、`VerifyPostChangepointSupport`、`VerifyPostChangepointSupportAt`、`ValidateAnchoredObservation`、`ValidateReadOnlyClosureSQL`、`FilterVisibleObservations`：并行兄弟隔离可见集对称差分、`Offered` 闭合 `draft` 对比规则构建、内部冲突拒绝且保持锚点并集的 `Superseded + MergedInto` 补充链定容折叠、`FeedbackEvent` 执行器干扰与漏召回二分归因、首轮盲区诊断遥测、与授权命中集严格求交并追踪批次元数据缺失的 `ReadExcerpt`/`ReadVerbatim` 作用域绑定分页检索收据（`paged-search-receipt/1`）及 SHA-256 绑定游标校验、带决策轮次截断与 SHA-256 摘要表核验的类型化环境见证突变点后支持核验的 §6 双态上下文直通路由、闭包安全只读 SQL 视图守卫、严格限制 `environment`/`tool_result` 角色与 `session_result` 字节锚点的结构化数值观测及 16 KiB 首轮内联装箱。 |
| `validate.go`, `types.go`, `ids.go`, `daykey.go`, `okf*.go`, `vocab/` | 文档、边与字节区间锚点校验；类型化边词表（`requires`、`corrects`、`supplements`、`continues`、`related`）。 |

### 2. `guard/` 与 `cmd/pledge-guard/` —— 工具边界写守卫与提示围栏

`guard/` 实现 SMASH §3.3、§4.4（表 6）与附录 A（表 8）评测的写调用执行前确定性拦截机制：

- **守卫作用域：** `Window`（`g_any`）、`Record`（`g_local`）、单调用 `Dependency`（`g_dep`）以及顺序无关的任务级 **`Task`**（$`W^*_T`$，拦截支撑依据与失效闭包并集相交的一切写调用），支持整份计划审查与逐步执行审查。
- **归因模式：** `Lexical`（工具名与标识参数词元边界匹配）、`Cited`（显式引用授权）与 `Hybrid`（`Lexical ∪ Cited` 叠加对 `Destructive` 高危调用强制要求携带位于 $W^*_T$ 之外的健康引用，对应 [`../formal/SmashFormal/Optimizations.lean`](../formal/SmashFormal/Optimizations.lean)）。
- **实体作用域提示围栏（`guard/entity.go`）：** 不含 `"*"` 通配符的别名感知围栏——仅约束扣留提示中指明的已登记写工具，并在参数匹配规范实体别名或槽位指向不明时实施拦截（对应 [`../experiments/guard-perturbation/`](../experiments/guard-perturbation/README.md) 中的 `P0–P5` 扰动矩阵）。

[`../reproduce/guard_parity.py`](../reproduce/guard_parity.py) 与 [`../formal/verify_guard_parity.py`](../formal/verify_guard_parity.py) 驱动 `cmd/pledge-guard` 在全部 `3,240 / 3,240` 项归档评测上完成 `0` 偏差对拍。PostgreSQL 存储与跨轨披露门控（$`W^{\uparrow}_T`$）位于 [`../pgstore/`](../pgstore/README.zh-CN.md)。

## 溯源锁定与归档编码器版本

> [!NOTE]
> Go 模块路径 `github.com/buildsense-ai/pledge-mem/core` 及 `knowledge/` 中的辅助契约文件（`delivery.go`、`feedback.go`、`session_*.go`、`source*.go`、`skill_source.go`、`runtime_observation.go`）保持内部版本 `606bd87`，以确保 [`../reproduce/selfcheck.py`](../reproduce/selfcheck.py) 通过 [`../PROVENANCE.json`](../PROVENANCE.json) 校验并逐字节复现所有归档闭包上下文。

| 编码器版本 | 对应的归档 `SMASH-Conformance`（`AgentAction-Bench`）套件 |
|---|---|
| `606bd87`（当前目录） | `v10` 规模增长、`v11` 修订形式、`v13` block R |
| `d8613e7`（[还原补丁](../artifacts/encoders/knowledge-606bd87-to-d8613e7.patch)） | `v8`、`v9`、边生成、`v12`、`v13` block S（§4.4 表 6；仅 `lineageKey` 会话坐标绑定不同） |
