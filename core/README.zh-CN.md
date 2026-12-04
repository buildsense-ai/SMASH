# core：PledgeMem 依赖闭包编码器与守卫

[English](README.md)

Go 模块 `github.com/buildsense-ai/pledge-mem/core`，不依赖任何第三方库（`go test ./...` 可离线运行）。包含两个包：

- `knowledge/` 即作者内部仓库 `606bd87` 版本的 `internal/knowledge`。改动只有 Go 导入路径，以及少数输出字符串（OKF 渲染器和反馈引用）中的项目名。两者都不会进入闭包上下文：`reproduce/selfcheck.py` 会逐字节重建论文中的每个上下文。
- `guard/` 是表 1–2 中的工具边界守卫，为本仓库新写（见下文）。

## 论文用到的部分（`knowledge/`）

| 文件 | 在论文中的作用 |
|---|---|
| `graph.go` | `memory-graph/1` 闭包契约与上限：定义什么是带类型的依赖闭包、闭包最大能有多大。 |
| `graph_delivery.go` | `EncodeGraphDeliveryView` 以原子方式交付闭包，要么整体交付，要么完全不交付（fail-closed）。`MergeWithheld` 和 `DeriveWitnessLineage` 生成 `withheld-reasons/1` 和 `witness-lineage/1` 两段内容。 |
| `applicability.go` | `EncodeApplicabilityCompact`（`applicability/2`）是所有 `closure_*` 实验组使用的 prompt 视图；`EncodeApplicabilityInterned` 是 `applicability/3` 按闭包做 interning 的变体。 |
| `withheld.go` | fail-closed 读取的封闭原因码。不携带内容，只给出原因、调用方需要补充的证据和标识符。 |
| `corrects_gate.go` | `EvaluateCorrectsGate`：对生成的 `corrects` 边做确定性的声明式取代门控（附录 B.4，`corrects-gate-v1`）。 |
| `validate.go`、`types.go`、`ids.go`、`daykey.go`、`okf*.go`、`vocab/` | 文档、链接和锚点校验；带类型的链接词表（`requires`、`corrects`、`supplements`、`derived_from` 等）。 |

其余文件（`delivery.go`、`feedback.go`、`session_*.go`、`source*.go`、`skill_source.go`、`runtime_observation.go` 等）是同一个包里的其他契约。保留它们是为了让这个包保持实验实际运行的版本。

## 守卫（`guard/`、`cmd/pledge-guard/`）

`guard` 实现论文在写调用执行前运行的确定性检查：`Window`（`g_any`）、`Record`（`g_local`）、`Dependency`（`g_dep`，基于标准边或 LLM 生成的边）以及 `Task`（$W^*_T$，拦截所有失效闭包并集内记录所规定的写操作），支持整份计划检查和逐步检查，以及三种归因模式：`Lexical`（工具名与标识参数词元匹配）、`Cited`（显式引用声明）与 `Hybrid`（`Lexical ∪ Cited` 叠加对 `Destructive` 调用要求携带至少一条有效且位于 $W^*_T$ 之外的声明引用，与 `SmashFormal/Optimizations.lean` 完全一致）。`reproduce/guard_parity.py` 与 `formal/verify_guard_parity.py` 驱动 `cmd/pledge-guard` 完成全部 3,240 项归档 block S 对拍。

不在本模块中的部分：PostgreSQL 上的闭包读取、搜索和闭包感知门控。内部服务运行它们；[`pgstore/`](../pgstore/) 是一份独立的参考实现，内部服务的端到端测试报告归档在 `artifacts/arch-hardening/closure-aware-branch/`。

## 编码器版本

实验用到了这个包的两个版本（见 v13 `FAILURE-MODES.md` 偏差 D1）。两者的输出只在 `lineageKey` 上不同：`1735038` 版本 把会话坐标纳入了见证（witness）标识。

| 版本 | 用于 |
|---|---|
| `606bd87`（本模块） | v10 增长实验、v11 修订形式实验、v13 block R |
| `d8613e7` | v8、v9、边生成实验、v12、v13 block S（源失效，表 1–2） |

`artifacts/encoders/knowledge-606bd87-to-d8613e7.patch` 可以精确还原 `d8613e7`。`reproduce/selfcheck.py` 会构建这两个版本，并复现每一个登记过的闭包上下文。

## 构建与测试

```bash
cd core
go vet ./...
go test ./...
```

完整的调用示例见 `artifacts/icml-abc/action-bench/graphhelper/main.go`：它为 AgentAction-Bench 场景构建按天组织的文档，并依次调用 `EncodeGraphDeliveryView`、`MergeWithheld` 和 `DeriveWitnessLineage`。
