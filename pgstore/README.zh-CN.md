# pgstore：PostgreSQL 参考实现

[English](README.md)

Go 模块 `github.com/buildsense-ai/pledge-mem/pgstore`，唯一依赖是 [pgx](https://github.com/jackc/pgx)。它是论文存储读路径在 PostgreSQL 上的一份全新的最小实现，目的是让外部读者能运行并测试论文陈述的每一条存储层保证。

论文中在线存储的数字（90 个单元中泄漏 64 → 0、闭包 P50 4.4 ms、搜索 16–31 ms）是在作者未公开的内部服务上测得的。本模块用约 1.2k 行（含测试与评测约 2.4k 行）重新实现了同样的算法和不变式，并在**自己的**测试数据上报告**自己的**数字。它用来检验这些保证，而不是复现内部服务的具体计数。

## 内容

| 论文 | 代码 |
|---|---|
| E → M → D 三层（§3.1、附录 A.1），只追加 | `schema.sql`：源（E）可能漂移、被撤回或被删除；投影（M）用 SHA-256 固定源中的一段字节窗口；修订、条目、链接和清单（D）通过触发器拒绝 `UPDATE`/`DELETE`；文档头只能前移。 |
| `Visible_T`（不变式 2） | `schema.sql` 中的 `pm_projection_reason`、`pm_revision_reason`：重新计算每个固定窗口的哈希，沿父投影追溯至深度 16，超出即失败关闭。 |
| 定义 1、算法 1、不变式 1 | `closure.go` `ReadClosure`：在一个只读 `REPEATABLE READ` 事务内做广度优先暂存，沿出向 `requires`、相邻的 `supplements`/`corrects` 以及当前头修订中的入向 `supplements`/`corrects` 展开，检查每个条目的实时头状态，并执行节点、边、读取字节和编码字节预算；随后用一条 SQL 语句重新证明暂存修订清单的并集。结果要么是完整闭包，要么是一个不含任何内容的错误。 |
| 多种子的部分扣留 | `closure.go` `ReadDelivery`：每个出故障的种子，其闭包被整体扣留，只返回标识符和原因码。 |
| 不变式 2b：搜索在 `LIMIT` 之前应用 `Visible_T` | `search.go` `Search`：键集分页，游标用 HMAC 绑定（作用域、查询、位置）。`FilterAfterLimit` 是消融对照。 |
| 不变式 2c：闭包感知门控 `W*_T` | `gate.go` `Gate`：一个 Memory Branch 候选被放行，当且仅当它自身能重新证明，且引用其支撑键的活跃头条目中没有闭包失败的条目。在单一快照中执行，有候选数和条目数上限，只返回布尔值。`GateRowLevel` 是消融对照；`GateEntryAware` 支持条目级清单（`pm_entry_manifest`）。 |
| 会话执行超图 `E`（§2.1 定义 1、§3.2） | `hypergraph.go`（`PutArtifact`、`AppendHyperedge`、`AppendCheckpoint`、`Backtrace`）与 `schema.sql` 中的只追加 `pm_hg_*` 表：有向超边 `Vis(m) -> Out(m)`、配对 `F_E` 函数边、带 SHA-256 校验的压缩 checkpoint，以及按实体数据流排序、隔离并行兄弟并跨压缩 `frontier_refs` 回溯的快照回查。 |
| Lean 形式化验证的闭包与清单优化 | `optimizations.go`：`ReadPolarizedClosure`（消除共享修饰节点引发的跨规则传染）、`CommitEntries` / `ReadEntryClosure` / `GateEntryAware`（消除同日同文档修订共驻误删），以及 `ReadClosureFrontier`（在 365+ 天长链上保持 `O(1)` 自包含 `supersedes` 活跃前沿，并在前沿漂移时失败关闭）。 |
| 零嵌入结构化检索 | `primitives.go` `SearchFTS`：基于生成的 `body_tsv` tsvector 列（`schema.sql`，GIN 索引）和 `websearch_to_tsquery` 的全文搜索——精确 `"短语"`、`OR` 与 `-否定`，无需任何外部嵌入 API。在 `LIMIT` 前应用 `Visible_T`（不变式 2b），键集分页，HMAC 游标做了域分离（`"fts\x00"+query`），`Search` 与 `SearchFTS` 的游标无法交叉重放。 |
| 时序时间线与范围扫描 | `primitives.go` `ScanEntriesRange`：跨 Event-Day 文档的闭区间 `(doc_id, eid)` 范围扫描，在 `LIMIT` 前应用 `Visible_T`；`ScanProjectionsTimeline`：利用 `seq bigserial` 坐标对 M 层做严格单调的追加序扫描，漂移/撤回/缺失的投影在 `ORDER BY seq ASC LIMIT` 之前即被排除。 |
| 闭包感知门控聚合 | `primitives.go` `CountClosureAware` / `GroupCountByDocClosureAware`：在一个 `REPEATABLE READ` 快照内，统计 `Visible_T` 且必备闭包完整成功（`e ∉ W*_T`）的活跃头条目（可用 websearch FTS 查询过滤）；`CountRowLevel` 是消融对照，会把故障闭包中仍可读的兄弟条目泄漏进跨会话总计数。 |

## 运行

需要 Go ≥ 1.25 和 PostgreSQL ≥ 14（已在 16.15 上测试）。要么把 `initdb` 和 `pg_ctl` 放进 `PATH`（例如 `brew install postgresql@16`），此时会在 127.0.0.1 上创建并在结束后删除一个临时集群；要么把 `PGSTORE_DSN` 设为一个允许当前角色创建 schema 的数据库。

```bash
cd pgstore
go vet ./...
PGSTORE_REQUIRE_PG=1 go test ./...          # 21 个测试（含存储、超图、优化、原语与评测）；没有 PostgreSQL 时跳过
go run ./cmd/pgstore-eval -out eval_report.json
```

任何一条保证不成立时，`pgstore-eval` 以非零状态退出。计数是确定的，耗时取决于机器。

## 测试

`store_test.go` 覆盖论文的贯穿示例（e4 出故障时 `{e1,…,e5}` 被整体扣留）、环与菱形拓扑、每一个预算维度、漂移/撤回/缺失的源、头修订中条目被撤回或删除、投影深度上限、只追加触发器、多种子交付，以及搜索分页与游标。有两个测试专门守住机制本身：

- `TestSnapshotIsolation` 在**暂存与重新证明之间**让一个源漂移。在 `REPEATABLE READ` 下读取看到的是自己的快照；把事务改成 `READ COMMITTED`，这个测试就会失败。
- `TestLeakAblation`（在 `evaluation/` 中）：如果绕过 `Gate` 中的闭包检查，它会以 14 次泄漏失败。

`primitives_test.go` 覆盖零嵌入 FTS 短语、`OR` 与 `-否定`、跨原语游标重放拒绝、`FilterBeforeLimit` 与 `FilterAfterLimit` 对照、按严格单调 `seq` 排序且在漂移后立即排除的时序扫描，以及闭包感知聚合侧信道：在贯穿示例中 e4 漂移后，行级计数泄漏了可读的兄弟条目，而闭包感知计数将故障闭包中的每个条目整体扣留，且 `GroupCountByDocClosureAware` 的分组之和恰好等于 `CountClosureAware`。

## 结果（`eval_report.json`：PostgreSQL 16.15，Apple M2 Max，Go 1.27）

| 工作负载 | 结果 |
|---|---|
| 泄漏测试数据：{requires, corrects} × {漂移, 撤回, 缺失}、一个 corrects 环、一个健康对照、一个无关会话；每种 4 个候选（两个会话各自的轮次和笔记） | 行级门控：34 个单元中 **14 次泄漏**（漂移 6、撤回 4、缺失 4），0 次误删；闭包感知门控：**0 次泄漏，0 次误删** |
| 门控开销，一次调用 34 个候选 | 行级 1.3 ms，闭包感知 6.0 ms（P50） |
| 32 节点 / 31 跳 `requires` 链 | `ReadClosure` 4.9 / 5.2 ms（P50 / P95，20 次） |
| 在 12,000 个条目上搜索，10 % 的文档漂移，1,543 个可见匹配，每页 20 条 | 在 `LIMIT` 前应用 `Visible_T`：78 个满页返回全部 1,543 条，0 条不可见行，首页 P50 32 ms；在 `LIMIT` 后应用：返回一页 17 条后就停止 |

## 未从内部服务移植的部分

- **服务层。** 没有 HTTP API、认证和作用域解析：调用方直接传入作用域（算法 1 第 1 行和第 11 行属于嵌入它的服务）。空作用域会失败关闭。
- **Memory Branch 本身。** 这里只有它的门控。内部服务在三个注入点（枚举页、固定页、笔记页）运行门控；本模块只有一个入口，所以测试数据是 34 个单元而不是 90 个。
- **更完整的 `Visible_T`。** 内部服务还会检查会话身份、角色，以及渲染后的 UTF-8 窗口与原始摘要是否一致；这里一个投影只固定其源中的一段原始字节窗口。
- **编码。** 闭包以排序后的普通 JSON 返回。论文测量的紧凑编码 `applicability/2` 在 `core/knowledge`（`EncodeApplicabilityCompact`）中。
- **预算。** 编码字节预算只在完整载荷上检查一次（算法 1 第 9 行），暂存过程中不做估算。
- **搜索排序。** 分页按键集顺序 `(doc, eid)`，不做排名；游标不绑定反馈快照。
