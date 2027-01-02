# pgstore

[English](README.md)

**SMASH** 的独立 **PostgreSQL** 会话超图参考存储（对应论文 §§2.2、3.2–3.3、4.4–4.5 与 [`../paper/reproducibility/THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md)；支持 PostgreSQL ≥ 14，[`eval_report.json`](eval_report.json) 基准实测于 16.15），完整实现只追加字节锚溯源核验（$`\mathrm{Visible}_T`$）、会话内执行超图回溯（$`\mathcal{E}`$）、全有或全无依赖闭包（$`\mathrm{Cl}_T(S)`$）、闭包感知跨轨与计数门控（$`W^{\uparrow}_T`$）以及零外部向量全文检索（`SearchFTS`）。

## 运行与测试

依赖 **Go ≥ 1.25**（唯一外部依赖为 [`pgx`](https://github.com/jackc/pgx)）与 **PostgreSQL ≥ 14**（已在 16.15 与 17 上验证）。可将 `initdb` 与 `pg_ctl` 加入 `PATH`（如 `brew install postgresql@17`，测试会在 `127.0.0.1` 自动拉起并销毁临时实例），或将 `PGSTORE_DSN` 指向允许当前角色创建 schema 的数据库：

```bash
cd pgstore
go vet ./...
PGSTORE_REQUIRE_PG=1 go test ./...          # 数据库集成测试（未安装 PostgreSQL 且未设该变量时自动跳过）
go run ./cmd/pgstore-eval -out eval_report.json
```

任一存储保证未满足时 `pgstore-eval` 以非零状态退出；计数结果严格确定，延迟数值取决于运行硬件。

## 存储层保证与代码映射

> [!NOTE]
> **Schema 与论文主稿符号对照：** `schema.sql` 中的只追加原始源与 SHA-256 字节窗口投影（`pm_source` / `pm_projection`，SQL 注释中记为 `E → M`）对应论文的**原始会话日志与来源锚点 $\mathcal{M}_0$**（§2.2 定义 1）；`pm_hg_*` 系列表对应**会话内执行超图 $\mathcal{E}$**（§2.2 定义 2）；`pm_document` / `pm_entry` / `pm_link` 对应**跨会话依赖图 $\mathcal{D}$** 与披露门控集 $W^{\uparrow}_T$（§2.2 定义 3、§3.3）。[`THEOREM_CODE_AUDIT.md`](../paper/reproducibility/THEOREM_CODE_AUDIT.md) 中引用的静态代码行号精确对应已冻结的 [`arxiv-2612.38062v1`](https://github.com/buildsense-ai/SMASH/releases/tag/arxiv-2612.38062v1) 发布标签。

| SMASH 论文契约 | PostgreSQL / Go 实现 |
|---|---|
| **只追加 $\mathcal{M}_0$ 与 $\mathcal{D}$ 存储**（§2.2 定义 1 & 3） | `schema.sql`：底层源可发生漂移或撤回；投影以 SHA-256 锁定精确字节区间；修订、条目、边与清单通过触发器拒绝 `UPDATE`/`DELETE`。 |
| **执行超图 $\mathcal{E}$ 与 `Backtrace` / `BacktraceFromEntry`**（§2.2 定义 2、§3.2、图 1a） | `hypergraph.go`（支持可选 `ProjectionID` 锚定的 `PutArtifact`、`AppendHyperedge`、`AppendCheckpoint`、`Backtrace`、`BacktraceFromEntry`）+ `pm_hg_*` 表：多路超边 $\mathrm{Vis}(m) \to \mathrm{Out}(m)$、配对 $F_{\mathcal{E}}$ 边、SHA-256 压缩检查点、并行兄弟隔离、$`\mathcal{M}_0`$ 锚定构件的 $`\mathrm{Visible}_T`$ 核验，以及经 $`W^{\uparrow}_T`$ 门控的 $`\mathcal{D} \to \mathcal{E} \to \mathcal{M}_0`$ 端到端回溯。 |
| **读时来源核验 $\mathrm{Visible}_T$**（§3.3） | `schema.sql` 中的 `pm_projection_reason`、`pm_revision_reason`：重算每个字节窗口 SHA-256，核验严格深度 `< 16` 的父投影链，超界或撤回即失败关闭。 |
| **全有或全无依赖闭包 $\mathrm{Cl}_T(S)$**（§2.2 定义 3、§3.3 系统不变量 1） | `closure.go` `ReadClosure`：在只读 `REPEATABLE READ` 事务内沿出向 `requires` 与当前头入向 `corrects`/`supplements` 执行有界去重 BFS，随后单条 SQL 批量重证清单并集；要么返回完整闭包，要么返回零残缺节点错误。 |
| **多种子部分扣留交付**（§3.3、附录 A） | `closure.go` `ReadDelivery`：将故障种子的闭包整组扣留（仅返回标识符与封闭原因码），同时完整交付健康种子的闭包并集。 |
| **跨轨披露门控 $W^{\uparrow}_T$**（§3.3） | `gate.go` `Gate`：次级通道候选仅在自身满足 $\mathrm{Visible}_T$ 且不支撑任何处于 $W^{\uparrow}_T$ 中的活跃头条目时放行（`GateRowLevel` 为单行消融对照；`GateEntryAware` 细化至条目级清单）。 |
| **零向量 FTS 与 `LIMIT` 前置过滤**（§3.2、附录 A） | `search.go` `Search`、`primitives.go` `SearchFTS`（$`\mathcal{D}`$ 层）与 `SearchProjectionsFTS`（$`\mathcal{M}_0`$ 层）：基于 GIN `tsvector` 与 `websearch_to_tsquery`（精确 `"短语"`、`OR`、`-否定`），在 `LIMIT` 之前强制执行 $\mathrm{Visible}_T$，游标采用域分离 HMAC 认证（`FilterAfterLimit` 为消融对照）。 |
| **单调时间线与范围扫描**（§3.2、附录 A） | `primitives.go` `ScanEntriesRange` 与 `ScanProjectionsTimeline`：基于 `seq bigserial` 的严格单调扫描，在 `ORDER BY seq ASC LIMIT` 之前剔除漂移或撤回记录。 |
| **闭包感知 SQL 聚合统计**（§3.3、附录 A） | `primitives.go` `CountClosureAware` 与 `GroupCountByDocClosureAware`：在单一快照内仅统计满足 $\mathrm{Visible}_T$ 且位于 $W^{\uparrow}_T$ 之外的活跃头条目（`CountRowLevel` 为泄漏兄弟条目的消融对照）。 |
| **Lean 证明的结构优化**（§4.4、附录 A 表 8） | `optimizations.go`：`ReadPolarizedClosure`（消除共享修饰节点引发的跨规则传染）、`CommitEntries` / `ReadEntryClosure`（消除同日修订共驻误删）与 `ReadClosureFrontier`（365 天覆盖链压缩至 `< 1 kB` 的 $O(1)$ 活跃前沿）。 |
| **物理存储、查询计划与 `WithTx` 优化**（语义同构表示） | `hypergraph_vis*.go`（`pm_hg_vis_specs` / `pm_hg_vis_deltas` 因果前缀差分编码，逻辑同构于三表 Levi 视图 `pm_hg_vis_effective`，支持 `SetCompactVisDisabled` 切换）、`source_chunks.go`（64 KiB 内容寻址 $`\mathcal{M}_0`$ 分块去重）、`content_reuse.go`（按作用域共享 `pm_projection_bodies` / `pm_artifact_bodies` 与 GIN 索引）、`search_verify.go`（`force_custom_plan` + 批量快照 `Visible_T` 校验）与 `store.go` `WithTx`（基于 `SAVEPOINT` 的 $`\mathcal{M}_0 + \mathcal{E}`$ 跨层原子写入），均附带在线校验迁移与无损回滚。 |

## 测试覆盖

- `store_test.go` 与 `hypergraph_test.go`：贯穿示例（`e4` 失效将 `{e1,…,e5}` 整组扣留）、环与菱形拓扑、四维预算上限、漂移/撤回/缺失源、深度 16 拒收、只追加触发器、多种子交付及跨压缩超图 `Backtrace`。
- `TestSnapshotIsolation`：在**暂存与重证之间**篡改底层源——在 `REPEATABLE READ` 下保持快照一致，若降级为 `READ COMMITTED` 则立即报错。
- `TestLeakAblation`（`evaluation/`）：若绕过 `Gate` 中的闭包门控，将以 `14` 次跨轨泄漏失败。
- `primitives_test.go` 与 `optimizations_test.go`：零向量 FTS 查询、跨原语游标重放拒绝、`LIMIT` 前置/后置过滤对照、`GroupCountByDocClosureAware == CountClosureAware` 分桶可加性以及 365 天 `ReadClosureFrontier` 折叠。

## 参考基准实测结果（`eval_report.json`，Apple M2 Max）

| 工作负载 | 实测结果 |
|---|---|
| 跨轨泄漏测试集（`{requires, corrects}` × `{漂移, 撤回, 缺失}`、环、健康对照、无关会话；34 单元） | 行级门控：**14 / 34 次泄漏**，`0` 误删；闭包感知门控（$`W^{\uparrow}_T`$）：**0 / 34 次泄漏**，**`0` 误删** |
| 门控耗时（单快照 34 个候选） | 行级门控：**1.3 ms** P50；闭包感知门控（$`W^{\uparrow}_T`$）：**5.97 ms** P50 |
| 32 节点 / 31 跳 `requires` 依赖链 | `ReadClosure`：**4.87 ms** P50 / **5.22 ms** P95（20 次运行） |
| 12,000 条目检索（10% 漂移，1,543 条可见匹配，每页 20 条） | `LIMIT` 前置 $\mathrm{Visible}_T$：78 页完整返回 **1,543** 条（`0` 泄漏，首页 P50 32 ms）；`LIMIT` 后置：仅返回 17 条即提前截断 |

## 与作者内部在线服务的范围边界

论文主稿报告的在线服务端到端数据（3 个 HTTP 注入点共 90 单元泄漏 `64/90 → 0/90`，P50 `4.4 ms`；报告归档于 [`../artifacts/arch-hardening/closure-aware-branch/`](../artifacts/README.zh-CN.md)）测自未公开的内部服务。本模块（`github.com/buildsense-ai/pledge-mem/pgstore`，约 3.2k 行核心代码）在独立测试集上复现相同的 SQL/Go 核心算法与不变量，不包含外部 HTTP/鉴权包装层，闭包直接输出排序 JSON（紧凑 `applicability/2` 编码位于 [`../core/`](../core/README.zh-CN.md)）。
