# SMASH → KDD 2027 Draft 1：给指导人的审阅说明 / Advisor Review Note

> **交付物 / Deliverables**：`paper/submission/smash_kdd_draft1.pdf`（官方 `acmart [sigconf,review]` 带行号审阅版，正文 **8.57 页** + 参考文献 1.5 页 + 附录 A–D 6 页，共 16 页；0 错误、0 Overfull >10pt），原始 arXiv v1 (`paper/smash.tex`) 保持只读未改动。  
> **本版定位 / Purpose**：完成结构裁切、融合 B 叙事落地、数据全量核验与 4 批 `$0` 现成仓库数据拉入，供指导人用约 1 周时间进行逐句学术打磨与战略拍板（随后我们在 1/12 冻结可选补测并压页至 `<= 8.00p`，按 1/18 Abstract / 1/25 Full Paper 匿名提交）。

---

## 1. 叙事主线与结构重塑（Fusion-B vs. arXiv v1）

- **单轨四步逻辑（消除“两篇论文硬拼”感）**：
  1. **痛点先入场（§1 第 1 段）**：删掉原稿重复的 §2.1，用 3 行 `inventory-db-us` 微案例直挂 Fig. 1，引出“前提丢失 + 规矩过期”双失效。
  2. **第一性原理手术刀（§1 第 2 段）**：点出三类现有方案（覆写式写时总结 `-21.6 pp`、黑盒稠密向量 `262.6×` 慢且“语义相似 ≠ 因果可见性/逻辑有效性”、无约束两两 LLM 猜边 `0.07` 精度）的共同根因——把结构化不可变日志拍扁了。严格保留 4 条护栏（不误伤可选非破坏性 `slot-edges`、删掉旧口号、将 KV-Cache 降级为工程红利）。
  3. **最小日志锚定超图与双向对偶（§2–§3）**：新增对标 KDD Best Paper (`SCOPE`) 风格的单栏 **Table 1 符号表（10 行）**、拆短的 Def. 3/4、3 节点直觉反例引出 `W_up ⊊ W*`、单栏 **Algorithm 1（16 行）**、以及 Theorem 1 + 大白话 `Interpretation.` + 4 行 `Assumptions & Verification Scope`。
  4. **实验攻守阵型（§4 RQ1–RQ3）**：**RQ1 主矛**（Enforcement + Write Guards + PG 4.87ms）→ **RQ2 副矛**（写时负结果 + `E`-layer 零轮回溯与兄弟隔离）→ **RQ3 盾牌**（静态 QA 零嵌入与成本 Pareto）。
- **卫生清零与四大防 Overclaim 锚点**：全文清零 `pre-registered`（9 处全改）与旧名 `pledge-guard`（改 `smash-guard`），展开 `EverMind2026` 11 位个人作者；正文原始代码路径统一迁入 Appendix A。四大防过誉边界（Lean 4 固定依赖与归因前提、`AppWorld` 1-hop 与非格式 `21W/12L, p=0.16`、`BEAM` 对裸 FTS5 `1.47–1.92×` 成本权衡、`Conformance` `0/48` 金边与 `11–14/48` 冻结抽取同框且 `2/48` 标明 `post-hoc` 并移出摘要/贡献）100% 保留。

---

## 2. 正文留存 vs. 附录分流 / Main-Body vs. Appendix Triage

| 模块 | 正文留存（8.57 页） | 完整移入附录（Appendix A–D） |
| :--- | :--- | :--- |
| **形式化与系统** | Def. 1–4、Table 1、Alg. 1、Thm. 1 + 4 行 Scope | **App. A**：Lean 4 38 定理表、520/3,240 差分校验、`P0–P5` + `P3` 反事实、PG16.15 与代码路径表 |
| **实验与统计** | **Table 2**（Enforcement）、**Table 3**（`E`-layer）、**Table 4**（QA Pareto）+ **Fig. 1–4** | **App. B**：全量总表、写时负结果详表、完整 paired 95% CI 表（`tab:qa_ci_breakdown`）、`LME` KU & `STALE` T2 审计、三阶段成本详表、跨底座已发表矩阵 |
| **消融与边界** | §4.2 简述 `AppWorld-24`；§4.3 简述 `CL-Bench`；§6 整合 6 条 `E`-layer 局限 | **App. C**：原 Fig. 4/5、`BEAM` 12-conv 零重叠 `2×2`、6 环境 `CL-Bench`、4 项 `post-hoc` 诊断（含 `+qualifier 2/48` 与 OOD `0/24`）<br>**App. D**：514/1,469 内部工作流来源声明、GenAI 披露占位、Tier 1–4 复现指南 |

---

## 3. 全部 20 个 Open Issues 处置总览 / Deferred & Handled Open Issues Tracker

### 3.1 已在 Draft 1 中 `$0` 落地 / Handled in Draft 1 (`$0` repo pull-ins)
- **`#25`（Stage 1 骨架）**：完成 KDD `acmart [sigconf,review]` 8p 融合 B 结构重写与 Appendix A–D 分流。
- **`#27 Phase 1`**：拉入 `MEME v1.1` 1-hop（`90/100`, `93/100` vs `2/100`）与 2-hop（`61/64`, `62/64` vs `1/64`）Cascade 拆解进 Table 2；`LME-S/M` KU 拆解进 App. B。
- **`#23 Items 1–3`**：纠正 `Diary-Compacted-Guard arm2`（`64/72`）为真实 **`0` 次 guard block**；补齐 `P3` 反事实（放宽丢 5 个故障拦截）与 `STALE` T2 审计（`43/49` 已触发 watchdog）入 App. A/B。
- **`#41 Items 1–4`**：展开 `EverMind2026` 11 位作者；清零 `pre-registered`；补齐 514/1,469 内部软件工程工作流来源声明；补齐 Table 4 95% CI、`LoCoMo` 有效分母（`1,226`/`360`）、`Repo-SWE` 50-PR CI（`[-8.08,+7.75]`）、Fig. 4a `4r/16kB` 成本注（`$0.00217/q` / `$0.00210/q`）与 App. B `tab:qa_ci_breakdown`。
- **`#28` / `#32` / `#36`**：§6 整合 6 条 `E`-layer 边界；App. C 区分 `420p` probe-level 与 `12 convs` conv-level 留出；§5 补齐 WSDM'27 `EPGM`（`Wang2026a`）精准对比。

### 3.2 留待 1/25 KDD 投稿前完成（暂未进 Draft 1）/ Deferred Before Jan 25 Submission
- **`#30` + `#31`（复现包与代码清理）**：补齐 `BEAM-10M` `m0_fts5` per-item grades、清理 `experiments/` 中对 `runs/` 的依赖、导出洁净 5–15 MB 匿名复现包（不影响导师审稿，安排在导师返修后执行）。
- **`#25 Stage 2`（终稿定型）**：提交 `verify_short_submission.py`、将正文从 `8.57p` 自然压拢至 `<= 8.00p`、切换 `main.tex` 为 `[sigconf,review,anonymous]` 并填妥 GenAI 披露。
- **`#20 Phase 1` + 可选 P1 补测（`#19A` / `#20P2` / `#21P1`，预算约 `$35–$80`）**：待指导人拍板决定是否执行；若确认跑新 API 实验，必须先冻结 `PROTOCOL.md`（硬冻结线 **1/12**）：
  - `#19A`（约 `$15–$35`，3 人日）：在 `STALE ho100` + `MEME v1.1` 补同底座 Occam Temporal-Validity 控件及 `Mem0` / `Graphiti (Zep)`；
  - `#20P2`（约 `$15–$40`，1.5 人日）：固定抽取，换 1 个前沿模型 Reader（`GPT-4o` / `Claude` / 满血 `DeepSeek`）复现 `MEME` + `STALE`；
  - `#21P1`（`$0`）：100 条盲审 Judge 人工核验。
- **`#35`（ICLR 2027 新录用相关工作）**：`Compaction-Friendly`、`SOIN`、`Cave`、`JitMem`、`GrepSeek`、`ReFold`、`EvoGraph` 尚未写入 `references_kdd.bib`——请指导人圈定 §5 需要正式引用的条目。

### 3.3 明确延后至 1/25 之后（Rebuttal / Camera-Ready / vNext）/ Deferred Post-Jan 25
- **`#18`**（`AppWorld` 主动上下文压缩评估）、**`#22`**（`+qual+alias` 48 场景盲测）、**`#24`**（`τ²-bench` 与 SQL/shell TCB 边界）、**`#29`**（全量 480p `BEAM` 去混杂；若 P1 提前完成可仅加跑 60p mini-arm）、**`#33` & `#34`**（`pgstore` 工程加固）、**`#41 Item 5`**（可选表格行底色条纹美化）。

---

## 4. 待指导人拍板清单 / Decisions Awaiting Advisor (~1 Week Polish)

1. **标题终审 / Title Polish**：当前暂定 `SMASH: Minimal Session Hypergraphs for Zero-Embedding Retrieval and Dependency-Safe Agent Memory`，请定夺最终措辞。
2. **逐句精修重点 / Sentence-Level Polish**：重点打磨 §1 第 2 段第一性原理批判、§3.3 反例与 Theorem 1 `Interpretation.`、以及 §6 三条 Scope Boundaries 的节奏与措辞。
3. **P1 补测与 ICLR'27 文献取舍**：确认是否执行 `#19A` / `#20P2` / `#21P1`（1/12 冻结），并圈定 `#35` 中拟引用的 ICLR'27 论文。
4. **后续时间线 / Timeline**：回收导师 diff 意见 → 1/12 冻结可选补测并压页至 `<= 8.00p` + 导出匿名包 → **1/18 Abstract / 1/25 Full Paper 提交**。
