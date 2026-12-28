# SMASH → KDD 2027 Draft 1.1：给指导人的审阅说明 / Advisor Review Note

> **Draft 1.1 更新说明 / Draft 1.1 Update (Advisor Alignment)**：根据指导人审阅反馈，**Abstract 与 §1 Introduction 已按 arXiv v2 零数学符号终稿原样恢复**（0 个未定义数学符号，仅保留 2 处微语法修正与 KDD 章节交叉引用），并将精简后的 `inventory-db-us` 示例与 Fig. 1 统一置于 **§2.1**（`\label{sec:running_example}`）。同时全稿统一采用克制严谨的经典学术表述（清除内部比喻/口号词，每条指标提升均显式写明对比基线）。**指导人无需重改第 1–2 页，可直接从 §2–§6 开始审阅打磨！**
>
> **交付物 / Deliverables**：`paper/submission/smash_kdd_draft1.pdf`（官方 `acmart [sigconf,review]` 带行号审阅版，~8.5 页正文 + 参考文献 + 附录 A–D；0 错误、0 Overfull >10pt），原始 arXiv v1 (`paper/smash.tex`) 保持只读未改动。  
> **本版定位 / Purpose**：完成 KDD 8 页结构裁切、数据全量核验与 4 批 `$0` 现成仓库数据拉入，供指导人用约 1 周时间进行 §2–§6 逐句学术打磨与战略拍板（随后我们在 1/12 冻结可选补测并压页至 `<= 8.00p`，按 1/18 Abstract / 1/25 Full Paper 匿名提交）。

---

## 1. 结构重塑与风格对齐（Draft 1.1 vs. arXiv v2）

- **零未定义符号铁律与克制学术风格**：
  1. **Abstract & §1 Introduction（原样继承指导人 arXiv v2 精修版）**：0 个数学符号，保留“先分评后联评”摘要开场、保留因果闭环句与三条贡献表述，仅修正 2 处微语法（Contribution 2 `this traversal improves`、Contribution 3 `to 0/48 with gold dependencies`）并映射 KDD 章节标签。
  2. **§2 Model（§2.1 精简示例 + §2.2 形式化）**：将 `inventory-db-us` 压缩为 5–6 句紧贴 **Fig. 1** 的 §2.1；§2.2 新增单栏 **Table 1 符号表（10 行）**、拆短的 Def. 3/4（独立 3 条规则定义 `Cl_T(S)`），确保全稿每个数学符号先定义后使用。
  3. **§3 Operations & §4–§6**：保留 3 节点 `W_up ⊊ W*` 反例、单栏 **Algorithm 1（16 行）**、Theorem 1 + `Interpretation.` + 4 行 `Assumptions & Verification Scope`；§4 按 **RQ1（跨会话执行守卫）→ RQ2（构图负结果与执行超图 `E`）→ RQ3（跨会话零嵌入检索与成本权衡）** 展开，清除内部口号词，每条提升均显式标注对比基线。
- **卫生清零与四大防 Overclaim 锚点**：全文清零 `pre-registered`（9 处全改）与旧名 `pledge-guard`（改 `smash-guard`），展开 `EverMind2026` 11 位个人作者；正文原始代码路径统一迁入 Appendix A。四大防过誉边界（Lean 4 固定依赖与归因前提、`AppWorld` 1-hop 与非格式 `21W/12L, p=0.16`、`BEAM` 对裸 FTS5 `1.47–1.92×` 成本权衡、`Conformance` `0/48` 金边与 `11–14/48` 冻结抽取同框且 `2/48` 标明 `post-hoc` 并移出摘要/贡献）100% 保留。

---

## 2. 正文留存 vs. 附录分流 / Main-Body vs. Appendix Triage

| 模块 | 正文留存（~8.5 页） | 完整移入附录（Appendix A–D） |
| :--- | :--- | :--- |
| **形式化与系统** | §2.1 示例、Def. 1–4、Table 1、Alg. 1、Thm. 1 + 4 行 Scope | **App. A**：Lean 4 38 定理表、520/3,240 差分校验、`P0–P5` + `P3` 反事实、PG16.15 与代码路径表 |
| **实验与统计** | **Table 2**（Enforcement）、**Table 3**（`E`-layer）、**Table 4**（QA Pareto）+ **Fig. 1–4** | **App. B**：全量总表、写时负结果详表、完整 paired 95% CI 表（`tab:qa_ci_breakdown`）、`LME` KU & `STALE` T2 审计、三阶段成本详表、跨底座已发表矩阵 |
| **消融与边界** | §4.2 简述 `AppWorld-24`；§4.3 简述 `CL-Bench`；§6 整合 6 条 `E`-layer 局限 | **App. C**：原 Fig. 4/5、`BEAM` 12-conv 零重叠 `2×2`、6 环境 `CL-Bench`、4 项 `post-hoc` 诊断（含 `+qualifier 2/48` 与 OOD `0/24`）<br>**App. D**：514/1,469 内部工作流来源声明、GenAI 披露占位、Tier 1–4 复现指南 |

---

## 3. 全部 20 个 Open Issues 处置总览 / Deferred & Handled Open Issues Tracker

### 3.1 已在 Draft 1.1 中 `$0` 落地 / Handled in Draft 1.1 (`$0` repo pull-ins)
- **`#25`（Stage 1 骨架）**：完成 KDD `acmart [sigconf,review]` 8p 结构重写与 Appendix A–D 分流。
- **`#27 Phase 1`**：拉入 `MEME v1.1` 1-hop（`90/100`, `93/100` vs `2/100`）与 2-hop（`61/64`, `62/64` vs `1/64`）Cascade 拆解进 Table 2；`LME-S/M` KU 拆解进 App. B。
- **`#23 Items 1–3`**：纠正 `Diary-Compacted-Guard arm2`（`64/72`）为真实 **`0` 次 guard block**；补齐 `P3` 反事实（放宽丢 5 个故障拦截）与 `STALE` T2 审计（`43/49` 已触发 watchdog）入 App. A/B。
- **`#41 Items 1–4`**：展开 `EverMind2026` 11 位作者；清零 `pre-registered`；补齐 514/1,469 内部软件工程工作流来源声明；补齐 Table 4 95% CI、`LoCoMo` 有效分母（`1,226`/`360`）、`Repo-SWE` 50-PR CI（`[-8.08,+7.75]`）、Fig. 4a `4r/16kB` 成本注（`$0.00217/q` / `$0.00210/q`）与 App. B `tab:qa_ci_breakdown`。
- **`#28` / `#32` / `#36`**：§6 整合 6 条 `E`-layer 边界；App. C 区分 `420p` probe-level 与 `12 convs` conv-level 留出；§5 补齐 WSDM'27 `EPGM`（`Wang2026a`）精准对比。

### 3.2 留待 1/25 KDD 投稿前完成（暂未进 Draft 1.1）/ Deferred Before Jan 25 Submission
- **`#30` + `#31`（复现包与代码清理）**：补齐 `BEAM-10M` `m0_fts5` per-item grades、清理 `experiments/` 中对 `runs/` 的依赖、导出洁净 5–15 MB 匿名复现包（不影响导师审稿，安排在导师返修后执行）。
- **`#25 Stage 2`（终稿定型）**：提交 `verify_short_submission.py`、将正文自然压拢至 `<= 8.00p`、切换 `main.tex` 为 `[sigconf,review,anonymous]` 并填妥 GenAI 披露。
- **`#20 Phase 1` + 可选 P1 补测（`#19A` / `#20P2` / `#21P1`，预算约 `$35–$80`）**：待指导人拍板决定是否执行；若确认跑新 API 实验，必须先冻结 `PROTOCOL.md`（硬冻结线 **1/12**）：
  - `#19A`（约 `$15–$35`，3 人日）：在 `STALE ho100` + `MEME v1.1` 补同底座 Occam Temporal-Validity 控件及 `Mem0` / `Graphiti (Zep)`；
  - `#20P2`（约 `$15–$40`，1.5 人日）：固定抽取，换 1 个前沿模型 Reader（`GPT-4o` / `Claude` / 满血 `DeepSeek`）复现 `MEME` + `STALE`；
  - `#21P1`（`$0`）：100 条盲审 Judge 人工核验。
- **`#35`（ICLR 2027 新录用相关工作）+ AAAI-27 `HarnessKG` (`arXiv:2612.19018`)**：`Compaction-Friendly`、`SOIN`、`Cave`、`JitMem`、`GrepSeek`、`ReFold`、`EvoGraph` 及 `HarnessKG` 尚未写入 `references_kdd.bib`——请指导人圈定 §5 需要正式引用的条目。

### 3.3 明确延后至 1/25 之后（Rebuttal / Camera-Ready / vNext）/ Deferred Post-Jan 25
- **`#18`**（`AppWorld` 主动上下文压缩评估）、**`#22`**（`+qual+alias` 48 场景盲测）、**`#24`**（`τ²-bench` 与 SQL/shell TCB 边界）、**`#29`**（全量 480p `BEAM` 去混杂；若 P1 提前完成可仅加跑 60p mini-arm）、**`#33` & `#34`**（`pgstore` 工程加固）、**`#41 Item 5`**（可选表格行底色条纹美化）。

---

## 4. 待指导人拍板清单 / Decisions Awaiting Advisor (~1 Week Polish)

1. **标题终审 / Title Polish**：当前暂定 `SMASH: Minimal Session Hypergraphs for Zero-Embedding Retrieval and Dependency-Safe Agent Memory`，请定夺最终措辞。
2. **§2–§6 逐句精修重点 / Sentence-Level Polish**：Pages 1–2（Abstract & §1）已按您 arXiv v2 稿恢复，可直接跳过；重点打磨 §2.1–§2.2 过渡、§3.3 反例与 Theorem 1 `Interpretation.`、以及 §6 三条 Scope Boundaries。
3. **P1 补测与新文献取舍**：确认是否执行 `#19A` / `#20P2` / `#21P1`（1/12 冻结），并圈定 `#35`（ICLR'27）与 `HarnessKG`（AAAI'27）中拟引用的条目。
4. **后续时间线 / Timeline**：回收导师 diff 意见 → 1/12 冻结可选补测并压页至 `<= 8.00p` + 导出匿名包 → **1/18 Abstract / 1/25 Full Paper 提交**。
