# 有限上界审计

2026-11-21 · CatsLog 服务实现、客户端合同与本地基准

**固定预算限制的是一次完整披露。** 在快照 $T$ 中，若某个 seed 的必读闭包编码需要 $b_T$ 字节且 $b_T>B$，预算为 $B$ 的 graph 请求会整组拒绝。在来源始终可见、其他预算充足的前提下，若 $b_T$ 持续增长且无界，最终会越过任何固定的 $B$。只增加读取次数可以让 $b_T$ 保持不变。判断高频条目是否更容易超限，需要按 seed 热度观察闭包和请求预算的分布。[闭包实现](../../internal/store/agent_knowledge_graph.go) · [论文定理 1](icml2027_epistemic_graph_memory_zh.tex)

## 各层上界约束的对象

| 路径 | 约束与可观察结果 |
|---|---|
| 服务端 graph | 默认配置下，完整 Graph JSON 默认预算为 2 MiB，可请求至 16 MiB。读取不可变 revision 载荷另计，默认最多 64 MiB。默认节点和边预算各为 16,384，上限各为 131,072，均由相应字节数除以 128 派生。部署可配置策略，请求也可单独收紧计数。遍历逐节点、逐边计费，最终复核完整信封。资源护栏覆盖这些计量对象，峰值内存与 SQL 用时需另测。[策略与请求](../../internal/knowledge/graph.go) |
| XiaoBa Branch | 客户端合同记录 Graph 与 Projection 共用整轮 16,000 UTF-8 字节及两次搜索、两次扩展。调用方可将剩余额度传入已有 `byte_budget`，最终还需按实际注入形式核算。应分别记录请求预算、服务端 422 和客户端保留失败。[消费合同](../daily-memory-graph.md) |
| 强闭包 | 出向 `requires` 与两端的 `corrects` / `supplements` 递归展开。入向修正按稳定身份在来源文档当前 head 中发现，保留目标原始 pin。日记 P5 的修订追加约束可以保留历史，某个 seed 的实际增长仍取决于新增关系。[P5](../diary-memory-projection-proposal.md) |
| 来源回证 | Go flatten 的深度、访问与叶子预算为 16 / 1,024 / 512。graph 的整份 manifest 回证走 SQL，可见性谓词在深度 16 拒绝仍需展开的知识节点等。两条路径需分别验收。每日修正都直接引用当天原始见证时，修正链可跨越 16 天而保持浅血缘。[flatten](../../internal/store/agent_knowledge_source_flatten.go) · [graph 回证](../../internal/store/agent_knowledge_graph_proof.go) · [递归 SQL](../../internal/store/agent_knowledge_learning_node_visibility.go) |
| Layer 1 执行图 | 服务按 `stream_id` 校验来源、读取整流，超过 4 MiB 直接拒绝。解析器限制单行 256 KiB、4,096 条匹配的执行图记录和 8,192 个节点。第 4,097 条匹配记录触发停止扫描，先前可用的图以 `runtime_metadata_partial` 返回。[服务入口](../../internal/service/source_execution_graph.go) · [解析器](../../internal/executiongraph/read.go) |
| 其他计数 | 单条 Link 最多 8 个 supporting anchors，C4 要求完整支持集。Projection Author 的输出数量、JEV 的窗口和候选数、Pattern Wiki 的 32 active / 96 total 各自约束不同操作。评估时应统计有完整依据却被数量挡下的候选，并测量放宽后的验证成本。[链接校验](../../internal/knowledge/validate.go) · [Projection 操作合同](../source-memory-projection-operations.md) · [Pattern Wiki](../../CONTEXT.md#pattern-wiki) |

## 本地 benchmark-run

下表记录受控 fixture 的一次观测。前两行固定同一数据库、同一 seed 及所有关系，只改变请求的 `byte_budget`。后两行重复有效 checkpoint 记录以固定图大小，从而单独触发记录数限制。

| 入口与输入 | 观测结果 |
|---|---|
| PG `ReadGraph`，55 天，每天一条必要条件，相邻日交替修正或补充，默认预算 | 完整返回 110 节点、109 边，Graph JSON 为 195,144 B |
| 同一闭包，显式 16,000 B | `ErrGraphBudget`，0 节点、0 边 |
| 执行图解析器，4,096 条，1,114,112 B | `runtime_metadata_only`，1 个去重 checkpoint |
| 执行图解析器，4,097 条，1,114,384 B | `runtime_metadata_partial`，保留该 checkpoint |

复跑时，从 CatsLog 根目录执行以下命令。`CATSLOG_PG_TEST_DSN` 指向允许创建临时 schema 的 UTF-8 测试库。JSONL 中三个具名用例均须为 `pass`，`skip` 表示缺少该项证据。第三个用例另外验证超长行和超过 4 MiB 的解析输入。

```sh
: "${CATSLOG_PG_TEST_DSN:?set a test PostgreSQL DSN}"
go test -json -count=1 \
  -run '^(TestAgentKnowledgeGraphFiftyFiveDayCorrectionClosurePostgres|TestScopedReaderEventBudget|TestReadRuntimeEventsBoundsMalformedAndTruncatedRecords)$' \
  ./internal/store ./internal/executiongraph > events.jsonl
```

论文 §5.5 的 32 节点 P50/P95 来自历史低并发样本，保留原测量口径。本次 16,000 B 结果在 store 请求层测得。端到端预算实验还需同一请求的 wire 参数、HTTP 结果、Branch 剩余额度及父 Agent 实际保留字节。[历史基准](../memory-graph-retrieval.md#验证)

## 优化与验收条件

1. **预算诊断。** 优先记录触发的预算维度。遍历早停时闭包成员仍未知，暂存节点尚待来源回证。若另设清单查询，须在独立资源预算内完成发现、授权与回证后才能返回标题等元数据。验收同时覆盖预算用尽和祖先撤权，检查错误响应是否泄露节点身份或标题。
2. **适用态折叠。** graph 请求支持 `"view":"applicability/1"` 与 `view_byte_budget`。服务先按原 `byte_budget` 在同一快照完整回证，再对视图计量（含结尾换行）。`nodes[i].body` 是 `bodies` 的零基索引，可选 `byte_range` 是该 UTF-8 正文的半开字节区间。逐字相同的正文共享存储。已明确合并的条目若出现在同版本后继的正文中，可引用精确字节区间。各条目的 pin、日期、状态及有向关系保留。完整图的 Go JSON 编码 SHA-256 绑定原始支持集合，审计时可用同一 seeds 重读并比较摘要。不同措辞的约束各自占用预算。
3. **撤权和血缘。** v146 为新写入的单条目、单有机来源日记及其同形派生建立血缘索引。子记录通过外键依赖父版本，祖先正文或 manifest 更新会级联失效。读取时回证当前 scope、根见证字节和撤权记录。运维在事务内调用 `catslog_withdraw_knowledge_witness(principal, source_scope, stream, byte_offset, raw_sha256)` 即可撤销精确版本，撤权随提交生效。原始删除、scope 变化与内容漂移继续接受实时校验。已有未封存历史和多来源图走递归证明路径。Go flatten 保留中间来源、访问和叶子数量护栏。使用墓碑后，服务回滚应选择支持 v146 撤权的版本。
4. **按 checkpoint 分段读取。** `execution_graph` 接受可选 `epoch` 对象，含半开字节范围 `start`、`end` 和首条 checkpoint 的 `checkpoint_id`。请求须固定 `source_revision`。每窗口最多 4 MiB，整流最多 64 MiB，每次读取仍需扫描并核对完整文件摘要。返回的来源坐标是原始流的绝对坐标，覆盖状态仅适用于所选窗口。真实 PG 回归 `TestExecutionGraphCheckpointEpochPG` 上传 6,000 条记录，按两个相邻窗口复核 checkpoint 链接，并验证错误 pin、错误 checkpoint 和非行边界均拒收。
