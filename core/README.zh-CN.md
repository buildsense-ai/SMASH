# core：依赖闭包编码器

[English](README.md)

Go 模块 `github.com/buildsense-ai/dependency-closure-memory/core`，不依赖任何第三方库（`go test ./...` 可离线运行）。这个包即 catslog `606bd87` 版本的 `internal/knowledge`，唯一改动是 Go 导入路径，因此其余每个字节都与生成论文 block R 上下文的编码器相同。

## 论文用到的部分

| 文件 | 在论文中的作用 |
|---|---|
| `graph.go` | `memory-graph/1` 闭包契约与上限：定义什么是带类型的依赖闭包、闭包最大能有多大。 |
| `graph_delivery.go` | `EncodeGraphDeliveryView` 以原子方式交付闭包，要么整体交付，要么完全不交付（fail-closed）。`MergeWithheld` 和 `DeriveWitnessLineage` 生成 `withheld-reasons/1` 和 `witness-lineage/1` 两段内容。 |
| `applicability.go` | `EncodeApplicabilityCompact`（`applicability/2`）是所有 `closure_*` 实验组使用的 prompt 视图；`EncodeApplicabilityInterned` 是 `applicability/3` 按闭包做 interning 的变体。 |
| `withheld.go` | fail-closed 读取的封闭原因码。不携带内容，只给出原因、调用方需要补充的证据和标识符。 |
| `corrects_gate.go` | `EvaluateCorrectsGate`：对生成的 `corrects` 边做确定性的声明式取代门控（附录 B.4，`corrects-gate-v1`）。 |
| `validate.go`、`types.go`、`ids.go`、`daykey.go`、`okf*.go`、`vocab/` | 文档、链接和锚点校验；带类型的链接词表（`requires`、`corrects`、`supplements`、`derived_from` 等）。 |

其余文件（`delivery.go`、`feedback.go`、`session_*.go`、`source*.go`、`skill_source.go`、`runtime_observation.go` 等）是同一个包里 CatsLog 的其他契约。保留它们是为了让这个包与实验实际运行的版本逐字节一致。

不在本模块中的部分：

- **依赖感知的动作守卫**（`g_local`、`g_any`、`g_dep`，表 1–2）是基准测试脚本中的确定性计划级检查，位于 `reproduction/icml-abc/action-bench-v13-unified/unified.py`（`guard_blocks`、`run_guard`）。
- **生产环境集成**，即 CatsLog Agent Knowledge 读取路径上基于 PostgreSQL 的闭包门控（`internal/store/agent_knowledge_graph*.go`、`agent_knowledge_closure_gate.go`、`internal/service/branch_closure_gate.go`），保留在 catslog 中，需要完整的服务和数据库才能运行。它的端到端测试报告归档在 `reproduction/arch-hardening/closure-aware-branch/`。

## 编码器版本

实验用到了这个包的两个版本（见 v13 `FAILURE-MODES.md` 偏差 D1）。两者的输出只在 `lineageKey` 上不同：catslog `1735038` 把会话坐标纳入了见证（witness）标识。

| 版本 | 用于 |
|---|---|
| `606bd87`（本模块） | v10 增长实验、v11 修订形式实验、v13 block R |
| `d8613e7` | v8、v9、边生成实验、v12、v13 block S（源失效，表 1–2） |

`reproduction/encoders/knowledge-606bd87-to-d8613e7.patch` 可以精确还原 `d8613e7`。`reproduction/selfcheck.py` 会构建这两个版本，并复现每一个登记过的闭包上下文。

## 构建与测试

```bash
cd core
go vet ./...
go test ./...
```

完整的调用示例见 `reproduction/icml-abc/action-bench/graphhelper/main.go`：它为 AgentAction-Bench 场景构建按天组织的文档，并依次调用 `EncodeGraphDeliveryView`、`MergeWithheld` 和 `DeriveWitnessLineage`。
