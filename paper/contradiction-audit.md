# 论文一致性与矛盾点审计

> 记录日期：2026-11-21
> 审计对象：`docs/paper/icml2027_epistemic_graph_memory.tex`、`icml2027_epistemic_graph_memory_zh.tex`、`icml2027_epistemic_graph_memory_zh.md`（2026-11-21 由 2026 前缀更名；下文章节号与行号对应审计时版本） 与 `references.bib`，逐条核对 CatsLog 真实实现与设计合同。
>
> **目标**：消除论文中“已实现 vs. 提案混写”“同名组件错接”“算法/定理与真实代码执行序偏差”“时间线归因越界”与“绝对化措辞”等审稿高风险点，确保每一句声明均可回溯到确切代码或合同状态。

---

## 初稿审计与本次修订

英文 LaTeX、中文 LaTeX 与中文 Markdown 已按 M1–M8 同步修订。下文的「论文现状」、引文和论文行号保留初稿定位。当前稿可按节名、定理名与算法名定位。

| 编号 | 级别 | 矛盾类别 | 涉及论文位置 | 核心代码/合同依据 |
| :--- | :---: | :--- | :--- | :--- |
| **M1** | **P0** | 已实现主干与待实现提案（C1–C4）混用现在时态 | §1, §2.3, §3.2, Fig. 1, §4.3 | `docs/diary-memory-projection-proposal.md:3-5` |
| **M2** | **P0** | 两个 “Branch” 与 Layer 3 GIN 索引错接 | Fig. 1, §4.1–§4.2, App. B Alg. 2 | `docs/adr/0023-three-layer-memory-and-recall-layering.md:116-128`, `docs/adr/0020`, `docs/memory-graph-retrieval.md:50-56` |
| **M3** | **P0** | Algorithm 1 执行模型与真实两阶段 `stage + proveSources` 不符；Theorem 2 (a) 与深度 16 表述冲突 | §3.1 Alg. 1, Thm. 1–2, App. A | `internal/store/agent_knowledge_graph.go:174-340`, `agent_knowledge_graph_proof.go:33-66`, `agent_knowledge_learning_node_visibility.go:140-150` |
| **M4** | **P1** | §5.2 `bot-3332` 生产时间窗（2026-07~08）早于三层日记闭包，归因边界模糊 | Abstract, §1, §5.2 Table 2 | `docs/analysis-bot-3332-vs-peers.md:5-12` |
| **M5** | **P1** | Layer 2 (`memory-graph/3`) 遗漏 `output_refs` 支撑的 `{message, tool_call}` 节点 | §2.2 | `docs/graph-canonical-contract.md:19`, `internal/store/agent_knowledge_learning_node_visibility.go:43-72` |
| **M6** | **P1** | Abstract / §7 结论 “eliminates ...” 措辞超出已证明与已落地边界 | Abstract, §7 Conclusion | `docs/paper/finite-bounds-audit.md`, `docs/diary-memory-projection-proposal.md` |
| **M7** | **P2** | 参考文献占位作者（`Harness Authors`）与 Table 5 证据层级混排 | §5.5 Table 5, `references.bib (`harness2026`)` | `docs/skill-execution-probe.md:125`, `docs/paper/references.bib` |
| **M8** | **P0** | 配对校准推断越过样本证据 | 摘要、§1、§5.3、§6 | [配对复测报告](../calibration-report-2026-09-25-rerun.md) |

---

## 逐项详细分析与修订方案

### M1（P0）：已实现主干 vs. 获批待实现提案（C1–C4）混写

- **论文现状**：
  - §2.3（`icml2027_epistemic_graph_memory.tex` 审计时版本第 267–271 行）：用现在时态陈述 *"Each Diary entry therefore partitions its immutable `source_anchors` into disjoint support groups..."*、*"cross-stream relations (C3) are adjudicated inside $\mathcal{M}$ and projected onto $\mathcal{D}$ (C4)"*；
  - §3.2（`tex:378-414`）：用实现口吻陈述 *"At write time, `PutDocument` classifies each citation site..."* 以及 Table 1（Link Eligibility Overlay）；
  - 图 1 将 C1 / C2 / C3 / C4 画作与服务端三层主干同级实线流程。
- **真实状态**：
  - [diary-memory-projection-proposal.md](../diary-memory-projection-proposal.md#L3-L5) 明确标注为 **Revision 9 — implementation authorized... this document does not claim implemented behavior**；
  - 论文自身 §5.6 亦说明 Arms A–D（对应 C1–C4）为预注册消融，尚未部署实测。
- **修订建议**：
  1. 分别标明已有服务端三层路径、所核对的 XiaoBa 功能分支 `4112ea54` 和获批设计 C1–C4。当时的客户端主线 `e7d56854` 尚无该日记工具。客户端生产部署需要对应版本证据。
  2. 将 §2.3 的 C1/C3/C4 段落、§3.2（Link Eligibility Overlay）以及 §4.3 的 C3 跨流独立性明确标注为 *Proposed / Authorized Extension*，并用设计时态（*"we specify / design..."*）表述；
  3. 图 1 中对 C1–C4 组件使用虚线框或显式角标（如 `[Ext.]`），避免与已验证的 $\mathcal{E} \to \mathcal{M} \to \mathcal{D}$ 主干混淆。

---

### M2（P0）：两个 “Branch” 与 Layer 3 GIN 索引的错接

- **论文现状**：
  - 图 1 下半部分把异步 Branch 框写成 *"Bounded parallel search + JEV rerank; Explores $\mathcal{M}$ & $\mathcal{E}$; no $\mathcal{D}$ bodies"*；
  - §4.2（`tex:442`）与附录 B 算法 2 把 JEV Stage A 描述为 *"via multi-script GIN indexes + literal match"*，并挂在“异步 Branch 运行时”名下。
- **真实状态**：
  - [ADR 0023 §6](../adr/0023-three-layer-memory-and-recall-layering.md#L116-L128) 明确区分了两个完全不同的 “Branch”：
    1. **服务端三源协调器 `/catsco/agent/branch`**（ADR 0019 + ADR 0020）：扇出 `skill`、`session_graph`、`agent_memory` 三源，且 **JEV Listwise 重排仅运行在 `session_graph` 分支内**，不服务 `memory-graph/3` 投影节点，也不服务日记；
    2. **客户端异步记忆分支（XiaoBa `MemorySearchBranchSession`）**：主智能体读取日记后以 `source_anchors` 为种子触发，调用 `/catsco/agent/knowledge/source/read` 等接口探索 $\mathcal{M}/\mathcal{E}$，**不经过 ADR 0019/0020 协调器与 JEV Listwise 重排**；
  - **多语种 GIN 索引**（`pg_trgm` + Han n-gram + lowercased ASCII n-gram）建在 Layer 3 日记表 `agent_knowledge_entries` 上（[memory-graph-retrieval.md](../memory-graph-retrieval.md#L50-L56)），用于日记候选搜索，而非 `session_graph` 摘要重排池的 Stage A。
- **修订建议**：
  1. 在 §4.1 明确区分 **客户端异步记忆探索分支（Client Memory Branch，探索 $\mathcal{M}/\mathcal{E}$）** 与 **服务端多源检索协调器（Server Branch Coordinator，ADR 0019/0020）**；
  2. 修改图 1 的 Branch 框文字，去掉该框里的 `JEV rerank`（改为 `Bounded parallel source/projection reads`）；
  3. §4.2 与算法 2 的 Stage A 按来源原有顺序选取作用域内最多 20 条会话摘要。日记 GIN 用于日记搜索。同步修改相关工作与局限性。[候选构造实现](../../internal/runtime/branch_agent_sources.go)

---

### M3（P0）：Algorithm 1 与真实实现不符 & Theorem 2 (a) 与深度上限冲突

- **论文现状**：
  1. **Algorithm 1 第 7 行**（`tex:347`）在 `while` 循环中逐节点调用 `LoadAndReproveDoc_T`，第 15 行在循环全部结束后才检查 `bytes(P) > B_bytes`；
  2. **Algorithm 1 第 9 行**（`tex:349`）只枚举了出向 `u -> v`；
  3. **Theorem 2 (a)**（`tex:369-371`）在前提中写了 *"with a depth bound of 16 on recursive expansion"*，却在结论 (a) 写了 *"any mutation, silent source rewrite, or withdrawal at **any** ancestor hop causes the entire dependent closure to fail closed"*。
- **真实代码**：
  1. [agent_knowledge_graph.go:174-183](../../internal/store/agent_knowledge_graph.go#L174-L183) 采用**两阶段结构**：
     - **阶段一 `stage()`**：使用 `readGraphEntryPayloadTx` / `readGraphLinkPayloadTx` 仅拉取相关条目与链接（不加载无关条目，也不逐文档跑来源回证），在 `addEdge` 与 `out.Nodes` 追加时**实时累计 `payloadBytes` 并在超 `ByteBudget` 时提前中止**，同时用 `entryHead(ctx, a)` 验证该稳定身份在当前 head 中未被移除；
     - **阶段二 `proveSources()`**（[agent_knowledge_graph_proof.go:33-66](../../internal/store/agent_knowledge_graph_proof.go#L33-L66)）：将全部暂存文档版本的 `manifest` 取去重并集，在单个 SQL 语句中统一执行可见性与递归血缘回证（此两阶段结构也是 `finite-bounds-audit.md` 第 42 行指出“早停时暂存节点尚待来源回证”的直接原因）；
  2. [agent_knowledge_graph.go:292-294](../../internal/store/agent_knowledge_graph.go#L292-L294) 对当前文档内的 `requires` 仅按 `source == a` 出向展开，而对 `corrects / supplements` 按 `source == a || target == a` **双向展开**；
  3. [agent_knowledge_learning_node_visibility.go:145-148](../../internal/store/agent_knowledge_learning_node_visibility.go#L145-L148) 明确：递归 CTE 到达深度 16 仍存在未终结节点时**直接拒绝**（亦顺带保证了环检测与终止性）。
- **修订建议**：
  1. 更新 Algorithm 1 使其精确反映两阶段实现：`stage`（含实时 `payloadBytes` 早停、同文档 `corrects/supplements` 双向展开、`entryHead` 检查）$\to$ 最终完整信封字节核验 $\to$ `proveSources`（全图去重 manifest 单次 SQL 回证）$\to$ 作用域重验；
  2. 定理及证明以成功交付为断言。来源谓词为假时拒绝交付，深度 16 仍需展开的路径也被拒绝。暂存可能先触发 `ErrGraphBudget`。缺少原始 pin 的遗留证据仅绑定披露窗口。提交前的作用域核验通过 store resolver 发起。

---

### M4（P1）：§5.2 `bot-3332` 生产舰队观测与三层日记闭包的时间线错位

- **论文现状**：
  - Abstract、§1 与 §5.2 将 `bot-3332`（4.6% 纠正率 vs. `uid2` 18.1%）放在“评估认知图记忆架构”的实证小节中，未说明其所处版本阶段。
- **真实状态**：
  - [analysis-bot-3332-vs-peers.md:5-12](../analysis-bot-3332-vs-peers.md#L5-L12) 观测窗口为 **2026-07-29 至 2026-08-31**，彼时上线运行的是 CatsLog 的 **Runtime Learning（Skill 蒸馏）+ Branch memory 注入 + Reviewer 子代理门禁**，尚未启用 2026-10/11 才落地的 `memory-graph/1` 日记闭包与三层投影。
- **修订建议**：
  - 保留早期队列作为研究动机。流级汇总与纠正率的时间窗分列；纠正率指 08-24 至 08-31 后续人类消息命中纠正关键词的轮次占比。工作负载、审查配置等差异限制了归因。

---

### M5（P1）：Layer 2 (`memory-graph/3`) 遗漏 `{message, tool_call}` 输出型节点

- **论文现状**：
  - §2.2（`tex:248`）只列出了 `assertion / condition / omission` 三类节点。
- **真实合同与代码**：
  - [graph-canonical-contract.md:19](../graph-canonical-contract.md#L19) 与 [agent_knowledge_learning_node_visibility.go:43-72](../../internal/store/agent_knowledge_learning_node_visibility.go#L43-L72) 定义了两套互斥的节点声明形态：
    - `source_refs` 支撑的 `{assertion, condition, omission}`；
    - `output_refs` 支撑的 `{message, tool_call}`（含独立 `output_proofs` 与 `generation_contexts`，直接对应 Layer 1 的模型调用输出超边，且单条声明禁止混用两个字段）。
- **修订建议**：
  - 在 §2.2 补齐这两类互斥节点形态与 `source_refs` / `output_refs` 隔离规则，使 Layer 2 与 Layer 1 的超边桥接逻辑闭环。

---

### M6（P1）：Abstract / §7 结论中的绝对化措辞超出已证明边界

- **论文现状**：
  - §7 Conclusion（`tex:706` / `zh.tex:681`）使用 *"eliminates condition-stripping truncation, circular corroboration, and silent source drift at production latencies"*。
- **边界核查**：
  1. **条件截断**：并非无代价“消除”，而是通过 Fail-Closed 将“静默截断”转化为显式 `ErrGraphBudget`（安全性优先于超预算单次可用性）；
  2. **循环佐证**：目前原始叶去重已在 Derived Skill 路径实现，跨流 C3 证据独立性属于待实现的扩展契约（见 M1）；
  3. **静默来源漂移**：在递归深度 $\le 16$ 且绑定 pin/hash 覆盖范围内成立；缺少历史 raw pin 的遗留记录仅证明原披露窗口字节（[memory-graph-retrieval.md:83](../memory-graph-retrieval.md#L83)）。
- **修订建议**：
  - 收敛为精确、可辩护的学术表述：*“在快照边界内结构性阻断静默条件截断（超预算即 Fail-Closed）、在有界递归深度与已绑定摘要范围内防范静默来源漂移，并通过原始见证溯源将独立证据与派生复述分离”*。

---

### M7（P2）：参考文献占位作者与 Table 5 证据层级混排

- 已从 [arXiv:2610.14224](https://arxiv.org/abs/2610.14224) 核对题名 *Harness²: Recursive Agent Harnessing for an Open World* 和 Ruiyao Xu 等九位作者，并更新 `harness2026`。
- **Table 5 证据层级**：当前 Table 5 把四类不同口径的数字混在同一表格段内：
  1. **线上生产实测**（回填水位探测 `>6,000 ms → 54.8 ms`）；
  2. **本地 PostgreSQL 基准**（32 节点 4.4/15.0 ms、55 天 195,144 B vs. 16,000 B 拒绝、12,001 条 GIN 0.008–0.018 ms / 16–31 ms、193 流 98.8k 行脏键扫描 17.0 ms）；
  3. **受控夹具编码缩减**（共享输入清单 `-10.76%`、`synthesis-child/v2` `-15.0–17.5%`）；
  4. **端到端机制回归通过率**（394/394 + 31/31）。
- **修订建议**：在 Table 5 中增加分组小标题（如 `\emph{Production}` / `\emph{Local PostgreSQL Benchmarks}` / `\emph{Fixture Encoding \& E2E Suites}`）或新增一列 `Setting`，让审稿人一眼看清每项数据的测量环境，避免把本地低并发延迟误读为生产 SLA。

---

## M8（P0）与校准推断

配对的 20 项中，同模型裁判与共识一致 10 项，第三模型族裁判一致 11 项，新增 4 项、减少 3 项，精确 McNemar 检验 `p=1.0`。这一样本保留了同模型偏差大小的不确定性。同模型在另一次复测中翻转 7/21，论文现以观测比例报告。[原始配对计数](../calibration-report-2026-09-25-rerun.md#L113)

## 核验入口

- [三层路径及两个 Branch](../adr/0023-three-layer-memory-and-recall-layering.md) 与 [客户端版本及扩展授权范围](../diary-memory-projection-proposal.md)。
- [图读取与提交](../../internal/store/agent_knowledge_graph.go)、[清单回证](../../internal/store/agent_knowledge_graph_proof.go) 与 [有界递归](../../internal/store/agent_knowledge_learning_node_visibility.go)。
- [回填实验报告](../../acceptance-artifacts/graph-backfill-performance/results.md) 分开记录了生产水位查询 54.835 ms 和本地 193 流脏键夹具约 17 ms。生产原查询在六秒处取消。
- [中文稿](icml2027_epistemic_graph_memory_zh.md)、[英文 PDF](icml2027_epistemic_graph_memory.pdf)、[中文 PDF](icml2027_epistemic_graph_memory_zh.pdf)。
