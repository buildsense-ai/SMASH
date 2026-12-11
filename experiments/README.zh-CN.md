# experiments（实验套件总览）

[English](README.md)

支撑论文 **SMASH: Structured Memory from Agent Session Hypergraphs**（[英文 PDF](../paper/smash.pdf) · [中文 PDF](../paper/smash_zh.pdf)）的全部自包含实验套件，围绕**锚定原始日志的会话超图** $\mathcal{H} = (\mathcal{M}_0, \mathcal{E}, \mathcal{D})$ 的四大操作组织。

归档一致性评测（`SMASH-Conformance`）的原始调用与证据保存在 [`../artifacts/`](../artifacts/README.zh-CN.md)，由 [`../reproduce/`](../reproduce/README.zh-CN.md) 确定性重放；Lean 4 机械化证明及 Lean/Python/Go 三方差分对拍位于 [`../formal/`](../formal/README.zh-CN.md)。在线运行产生的临时账本与原始缓存写入 `runs/<experiment>/`（已 gitignore），而每个实验目录均在版本库中提交了最终汇总 JSON、脱敏逐题评分 `reports/per_item_grades.json`、冻结划分清单与复现脚本。

---

## 四大会话超图操作下的 17 组实验套件（`17/17` 逐题离线复算）

### 1. 超图构造 vs. 写时有损过滤与两两建边（§4.1，3 组）

| 实验目录 | 论文章节 | 实验目的与核心结论 | 状态 | 关键报告与离线测试 |
|---|---|---|---|---|
| [`slot-edges/`](slot-edges/README.md) | §3.1, §4.1, §6 | 单记录闭词表槽位抽取 + 确定性 `(tool, identity_args, slot)` 时序连接（`corrects` / `requires`）。开发集（72 场景）：无标注 `corrects` 召回 **168/168**，不安全写入 **15/144**（平铺 BM25 为 96/144）。冻结未见集（24 场景，3 个新领域）：**36/36** `corrects`、**24/24** `requires`、**0/24** 旧值回声复活、**0/48** 不安全写入；子句局部单实体检查将跨子句伪造别名从 **10 降至 0**。第 6 节事后 `Propose–Verify + P3` 对策将未登记昵称从 **0/48 提至 44/48（91.7%）** 并拦截 **48/48** 歧义写入 | 开发集 + **已确认**留出集（SHA-256 锁定）+ 第 6 节事后对策 | [`reports/heldout.json`](slot-edges/reports/heldout.json), [`reports/alias_remedy_summary.json`](slot-edges/reports/alias_remedy_summary.json)；`test_slot_index.py`, `test_heldout_slot.py`, `test_alias_remedy.py` |
| [`cleaning-ablation/`](cleaning-ablation/README.md) | §4.1 | 写时有损 LLM 过滤为何失效：`LoCoMo` 写时对话过滤使问答准确率从 **81.5% 跌至 59.9%**（净损 **−64**，*n* = 297，*p* < $10^{-4}$）；`BEAM-100K` 写时清洗（Stage 1 净增 `0/60`）与跨会话增量 Delta（Stage 2 检出 **0** 条 `contradicts` 边）均触发预注册终止门 | **预注册负结果**（[`PREREGISTRATION.md`](cleaning-ablation/PREREGISTRATION.md)） | [`reports/locomo_lme_noregression.json`](cleaning-ablation/reports/locomo_lme_noregression.json), [`reports/stage1.json`](cleaning-ablation/reports/stage1.json), [`reports/stage2.json`](cleaning-ablation/reports/stage2.json) |
| [`feynman-edges/`](feynman-edges/README.md) | §4.1 | 无约束两两 LLM 修订建边为何失效：标准提示词召回 **0/168** `corrects`；放宽提示词以 **0.07 准确率**召回 84/168，仍留 **86/144** 不安全写入（平铺 BM25 为 96/144，*p* = 0.26，花费 `$15.64`） | **预注册负结果** | [`reports/final.json`](feynman-edges/reports/final.json), [`reports/posthoc_coverage.json`](feynman-edges/reports/posthoc_coverage.json) |

### 2. 执行超图遍历（$\mathcal{E}$ + 异步对比回忆分支，§4.2，3 组）

| 实验目录 | 论文章节 | 实验目的与核心结论 | 状态 | 关键报告与离线测试 |
|---|---|---|---|---|
| [`compacted-hypergraph/`](compacted-hypergraph/README.md) | §3.2, §4.2 | **研究 1（`Compacted-SWE`）**：11 个 GitHub 仓库共 60 组真实多 PR 任务对（`SWE-ContextBench Lite`，50 留出 × 2 模型 = 100 次未见评测，`<= 2,400 B`）：跨压缩检查点召回 **60/60**（窗口 `0/60`，兄弟泄漏 `0/60`），File F1 **63.59%**，Loc F1 **49.28%**（较压缩摘要 `+9.32 pp`，Clean Pass *p* = 0.0347）。**研究 2（`AppWorld-24`）**：`< 400 B` 对比分支注记（`INVARIANT` + `DO_NOT_COPY` + `POINTER`，74.7% 静默）将 TGC 从 **14/24 (58.33%)** 提至 **20/24 (83.33%)**，陷阱题从 **2/12 提至 10/12**（*p* = 0.0215，**0/24** 过度模仿 vs 原码粘贴 4/24） | **已确认**（`Compacted-SWE`）+ **配对在线消融**（`AppWorld-24`） | [`reports/compacted_hypergraph_summary.json`](compacted-hypergraph/reports/compacted_hypergraph_summary.json), [`reports/appworld_contrastive_branch_summary.json`](compacted-hypergraph/reports/appworld_contrastive_branch_summary.json)；`test_*.py`（17 项检查） |
| [`appworld-stage2/`](appworld-stage2/README.md) | §4.2, §4.5 | 预注册 585 题 `AppWorld` 全量评测（`Test-Challenge` 417 + `Test-Normal` 168，`DeepSeek-V4.1-Flash`，官方评测器）、全量 `No-Mem rep2` 噪声底线审计（TC 漂移仅 `0.48 pp`）及 139 题 / 46 整场景 `GLM-5.3-Flash`（`effort=max`，应用作用域日记门控）跨模型族复现：`$0` 写时 **SMASH-Exec** 将 `DS-Flash` TC 从 83.7 / 69.1 提至 **89.5 / 80.6**（*p* = 0.00094；Holm 校正后显著优于 `BM25+dense` 84.2 / 69.8 与 `WikiTrace` 82.2 / 68.3；585 题合并 **90.3%**），并将 `GLM-5.3` `TC-139` 从 82.01 / 60.87 提至 **92.81 / 82.61**（`+10.80 / +21.74 pp`，*p* = 0.0026，`answer-mismatch` `14 → 0`） | **已确认**（预注册 SHA-256 + 双模型族） | [`../appworld-stage1/reports/stage2_summary.json`](appworld-stage1/reports/stage2_summary.json), [`reports/glm_tc139_cross_family_summary.json`](appworld-stage2/reports/glm_tc139_cross_family_summary.json), [`reports/per_item_grades.json`](appworld-stage2/reports/per_item_grades.json)；`test_glm_cross_family.py` |
| [`appworld-stage1/`](appworld-stage1/README.md) | §4.2 | 机械式 $\mathcal{M}_0 + \mathcal{E}$ 执行超图索引器（`m0.py`, `index.py`）、开发集预实验（`train 90 → dev 57`）及 2,716 条 $\mathcal{E}$ 边上的 `$0` 离线锚点/Schema 漂移压力测试：**100%**（1,740/1,740）漂移边被扣留，**0%**（0/1,460）误删 | `$0` 离线压力测试 + 索引器 | [`reports/stage1b_stress_test.json`](appworld-stage1/reports/stage1b_stress_test.json)；`stress_verify.py` |

### 3. 跨会话搜索、10M 规模扩展与持续学习（$\mathcal{D} + \mathcal{M}_0$，零外部向量，§4.3，8 组）

| 实验目录 | 论文章节 | 实验目的与核心结论 | 状态 | 关键报告与离线测试 |
|---|---|---|---|---|
| [`beam-unified/`](beam-unified/README.md) | §3.2, §4.3 | **主循环 `$0` 写时 $\mathcal{D}_{\text{det}}$ 与 $\mathcal{D}_{\text{llm}}$ 按需搜索**（`96 kB` 自动折叠 `L2`/`L1` 目录 + 最新状态条目 + SQLite FTS5 + `ReadReceipt` + Go `cmd/catslog-graph`）：`$0` 写时 $\mathcal{D}_{\text{det}}$ + 分支在 480 道留出题合并达 **80.53/76.58**（`100K` **81.42/77.61**、`500K` **75.46/73.02**、`1M` **81.66/76.97**，较 FTS5 `+3.81/+3.71 pp`，KV 缓存 `81.6%`，`98.75%` 静默，**0** 诱导假弃权），持平 `$0.20`/会话 $\mathcal{D}_{\text{llm}}$（主循环 `79.94/76.39` / +分支 `80.15/76.59`；`500K` 260 题池 **77.70/75.00**，`R53` 漂移 `0.26 pp`）。含零重叠未见会话 60 题 `$0` $\mathcal{D}_{\text{det}}$ $2 \times 2$ 独立消融（**75.56/73.70** vs 无 $\mathcal{D}$ **68.54/66.68**，`+7.01* pp`）、$\mathcal{D}_{\text{llm}}$/$T_{\text{fold}}$ 消融与 60 题 **`$0` $\mathcal{D}_{\text{det}}$ (85.13) vs. $\mathcal{D}_{\text{llm}}$ (81.47)** 对照 | **已确认** + 组件消融 | [`reports/beam_det_480_summary.json`](beam-unified/reports/beam_det_480_summary.json), [`reports/beam_independent_det_ablation_summary.json`](beam-unified/reports/beam_independent_det_ablation_summary.json), [`reports/dgraph_ablation_summary.json`](beam-unified/reports/dgraph_ablation_summary.json), [`reports/beam_det_vs_llm_spine_summary.json`](beam-unified/reports/beam_det_vs_llm_spine_summary.json)；`test_unified.py` |
| [`beam-watchdog/`](beam-watchdog/README.md) | §3.2, §4.3 | 480 道未触碰留出 `BEAM-100K/500K/1M` 问题上的**同基座 `M0-FTS5` vs. `SMASH 主循环` vs. `+ 异步回忆分支`**对照（`GLM-5.3-Flash (max)`，官方 `DS-Flash` 裁判）：`77.75/74.15` → `79.94/76.39` → **80.15/76.59**（`+2.40/+2.44 pp`；`1M` **81.55/76.70**，**94.58%** 静默，740 题 **0** 假弃权，步数 −30%，KV 缓存 `+43.0 pp`） | **已确认**（260 开发 → 480 未触碰留出） | [`reports/beam_watchdog_summary.json`](beam-watchdog/reports/beam_watchdog_summary.json)；`test_watchdog.py`（19 项检查） |
| [`beam-10m/`](beam-10m/README.md) | §4.3, §6 | **`BEAM-10M` 全量 10 会话 / 200 题边界压力测试（~1 亿语料 token）**：`$0.00` 写时确定性分段 `L2` 目录（$\mathcal{D}_{\text{det}}$）+ SQLite FTS5 + 异步分支（`GLM-5.3-Flash (max)`）：`dev-40` 达 **73.63/70.34**（优于 `$6.82` 20 波 LLM 日记 `70.01–71.47`），`heldout-160` 达 **67.98/64.48**（统计持平多步 `M0-FTS5` **67.79/64.64**），全集 200 题 **69.11/65.65** vs **68.41/65.47**（KV 缓存 `+24.7 pp`，**0/200** 假弃权）。第 6 节事后 SQL 全量逆序扫描将 `KU` 从 **82.50% 提至 88.75%** | **已确认**（`dev-40` 冻结 → `heldout-160` + `full-200`）+ 第 6 节事后对策 | [`reports/beam_10m_summary.json`](beam-10m/reports/beam_10m_summary.json), [`reports/beam_10m_m0_fts5_summary.json`](beam-10m/reports/beam_10m_m0_fts5_summary.json), [`reports/beam_10m_sql_remedy_summary.json`](beam-10m/reports/beam_10m_sql_remedy_summary.json)；`test_*.py` |
| [`cl-bench/`](cl-bench/README.md) | §4.3, §6, 附录 A | **`CL-Bench` 零领域提示词跨回合持续学习（全部 6 个有状态环境，301 个配对实例）**（`DS-Flash`，零向量，`codebase_adaptation` 剥离未来 git 提交防泄漏）：**SMASH-CL**（$\mathcal{M}_0 + \mathcal{E} + \mathcal{D}$ + $\mathrm{Cl}_T$，1,024 节点，876 条边）达 **0.3593** NormR / **0.3298** Gain vs 同基座 `Official ICL` **0.3355 / 0.2896**（在 2/6 长程累积环境胜出；`sales_prediction` **0.8271 vs 0.4094**，*p* = 0.0029；附录表 10）。第 6 节事后溢出直通达 **0.3775** NormR，`W = 8` 近期衰减将跨对手规则污染从 **33.54% 降至 0.73%** | **已确认**（全 6 环境）+ `$0` 第 6 节事后审计 | [`reports/cl_bench_summary.json`](cl-bench/reports/cl_bench_summary.json), [`reports/cl_bench_remedy_summary.json`](cl-bench/reports/cl_bench_remedy_summary.json)；`test_smash_cl.py`, `test_cl_remedy.py` |
| [`longmemeval-unified/`](longmemeval-unified/README.md) | §4.3 | **`LongMemEval-S` 全量 500 题**零向量 `$0` 写时 SMASH（官方 `gpt-4o-2024-08-06` 裁判，`seen-254` → 锁定 `unseen-246`）：平铺 FTS5 68.20% & 同基座付费 Dense 84.40% → `SMASH 主循环` **92.20%**（`unseen-246` **91.87%**）→ `+ 分支` **93.20%**（较付费 Dense `+8.80 pp`，弃权 **29/30**，**81.40%** 静默；`GLM-5.3` `ho100` `65.0% → 89.0%`） | **已确认**（`freeze.json` 锁定） | [`reports/lme_s_unified_summary.json`](longmemeval-unified/reports/lme_s_unified_summary.json)；`test_lme_unified.py`（19 项检查） |
| [`longmemeval-m/`](longmemeval-m/README.md) | §4.3, §4.5 | **`LongMemEval-M`（~476 会话 / 1.21M tokens）** 零向量 `$0` 写时 SMASH（官方 `gpt-4o-2024-08-06` 裁判，`dev_15` → 锁定 `holdout_120`，100% 自动折叠 `L2`）：`DS-Flash` **84.17%** vs 4 轮迭代 Dense Agentic RAG **80.00%**（成本低 `5.7×`、建库快 `263×`、时序推理 `+13.34 pp`）及单次 Dense **69.17%**（`+15.00 pp`，*p* = $4.01 \times 10^{-5}$；`GLM-5.3` **79.17%** vs 迭代 Dense **78.33%** & 单次 Dense **70.00%**，端到端快 `5.7×`）及平铺 FTS5 57.50%；十倍保持率 **94.39%** | **已确认**（双模型 + 单次与 4 轮迭代 Dense） | [`reports/lme_m_unified_summary.json`](longmemeval-m/reports/lme_m_unified_summary.json), [`reports/lme_m_iter_dense_summary.json`](longmemeval-m/reports/lme_m_iter_dense_summary.json), [`reports/lme_m_dense_hybrid_summary.json`](longmemeval-m/reports/lme_m_dense_hybrid_summary.json)；`test_lme_m.py`（17 项检查） |
| [`locomo-plus-unified/`](locomo-plus-unified/README.md) | §4.3, §4.5 | **`LoCoMo-Plus` 全量 401 题**认知断层评测（官方 `gpt-4o-2024-08-06` 裁判与 `<= 60` 词回复上限，`dev40` **33/40 = 82.5%** 零豁免过门）：平铺 FTS5 17.71%、12 路 HyDE 53.87% 与 4 轮迭代 Dense Agentic RAG **73.07%** → `SMASH 主循环` **78.55%**（较迭代 Dense `+5.49 pp`，*p* = 0.0169，线索轮阅读率 `83.04% vs 68.58%`；`+ 分支` **78.05%**，*p* = 0.0375；`GLM-5.3` `heldout80` **72.50%** vs 迭代 Dense **63.75%**） | **已确认**（双模型 + 4 轮迭代 Dense） | [`reports/locomo_plus_unified_summary.json`](locomo-plus-unified/reports/locomo_plus_unified_summary.json), [`reports/locomo_plus_iter_dense_summary.json`](locomo-plus-unified/reports/locomo_plus_iter_dense_summary.json)；`test_lp_unified.py`（15 项检查） |
| [`locomo-unified/`](locomo-unified/README.md) | §4.3 | **`LoCoMo` 全量 10 会话（1,986 题）**（官方 `gpt-4o-mini-2024-07-18` J-judge，`dev5` → 锁定 `holdout5`）：Cat 1–4 **87.92%**（`+ 分支` **87.73%**，**99.09%** 静默，统计持平付费 Dense 88.25%，*p* = 0.57），Cat 5 对抗假前提弃权 **90.58%**（较主循环 `+2.47 pp`，*p* = 0.00098；较说话人门控 Dense `+10.6 pp`） | **已确认**（官方裁判） | [`reports/locomo_unified_summary.json`](locomo-unified/reports/locomo_unified_summary.json)；`test_locomo_unified.py`（17 项检查） |

### 4. 失效关闭依赖闭包与工具边界守卫（$\mathrm{Cl}_T(S), W^\uparrow_T, W^*_T$，§4.4，3 组）

| 实验目录 | 论文章节 | 实验目的与核心结论 | 状态 | 关键报告与离线测试 |
|---|---|---|---|---|
| [`external-invalidation/`](external-invalidation/README.md) | §4.3, §4.4 | 第三方依赖级联与隐式失效基准（`DS-Flash` / `GLM-5.3-Flash`）：NeurIPS 2026 **`MEME v1.1`**（684 题）零模板通用提示词 **89.62% / 89.91%**（标准提示词 **88.45% / 88.45%**）vs 行级存储 51.02% / 51.75%（*p* < $10^{-66}$；级联 `Cascade` **95.73% / 92.07%**）；未见集 **`STALE`**（300 题）**75.67% / 78.00%** vs 平铺 FTS5 40.00% / 42.67%（*p* < $10^{-20}$） | **已确认**（双模型 + 零模板消融） | [`reports/meme_v11_summary.json`](external-invalidation/reports/meme_v11_summary.json), [`reports/meme_generic_ablation.json`](external-invalidation/reports/meme_generic_ablation.json), [`reports/stale_summary.json`](external-invalidation/reports/stale_summary.json)；`test_external.py`（20 项检查） |
| [`live-replanning/`](live-replanning/README.md) | §4.4 | Go `pledge-guard` 下的 120 单元 `SMASH-Conformance` 在线两轮多步重规划（`DS-Flash` + `GLM-5.4`）：任务级守卫 $W^*_T$ 实现 **0/48** 不安全写入（可读成功 **63–65/72**），而单调用逐步依赖守卫仍留 **25/48** 不安全写入 | **已确认**（240/240 首轮 SHA 核验） | [`reports/live_replan_report.json`](live-replanning/reports/live_replan_report.json)；`test_live_replan.py` |
| [`guard-perturbation/`](guard-perturbation/README.md) | §3.3, §4.4, 附录 A | `$0` **实体作用域提示围栏**（`core/guard/entity.go`）在 120 个一致性单元 × `P0–P5` 参数/别名扰动上的确定性重放：`P0–P3` 实现 **0/48** 不安全写入，`P0/P1/P2/P5` **0/72** 误拦（可读 **63–65/72**；`P3` 槽位未解析默认拦截 **49–52/72**） | `$0` 确定性重放 | [`reports/perturb_replay.json`](guard-perturbation/reports/perturb_replay.json), [`reports/p3_counterfactual.json`](guard-perturbation/reports/p3_counterfactual.json) |

---

## 自动化离线校验（`$0` API 成本）

- [`../paper/reproducibility/verify_v2_paper_numbers.py`](../paper/reproducibility/verify_v2_paper_numbers.py) —— 核验论文主稿全部 **64/64** 项表格指标、p 值、Lean 4 定理、第 6 节事后边界对策消融、端到端 Pareto 账本及中英文对称性。
- [`../paper/reproducibility/verify_per_item_recompute.py`](../paper/reproducibility/verify_per_item_recompute.py) —— 从全部 **17/17** 组实验的脱敏 `reports/per_item_grades.json` 离线逐题重算所有核心指标（**82/82** 项检查）。
- [`../paper/reproducibility/verify_paper_numbers.py`](../paper/reproducibility/verify_paper_numbers.py) —— 核验归档一致性套件（`SMASH-Conformance`）与边生成实验的全部 **60/60** 项数字。
- [`../paper/reproducibility/verify_closed_loop_mechanisms.py`](../paper/reproducibility/verify_closed_loop_mechanisms.py) —— 核验 **124/124** 项确定性会话超图闭环不变量。
- [`../formal/verify_closure_parity.py`](../formal/verify_closure_parity.py) 与 [`../formal/verify_guard_parity.py`](../formal/verify_guard_parity.py) —— 核验 **520/520** 项 Lean/Python/Go 三方闭包对拍与 **3,240/3,240** 项 Go–Lean 守卫对拍。

## 在线重跑网关与端点配置

全部离线校验与单元测试默认开启 `dry=True`（`0` 网络请求）。使用自有 API 密钥重跑在线基准评测时，所有实验套件（含 SHA-256 冻结的预注册脚本）默认连接本地 OpenAI 兼容路由 `http://127.0.0.1:3425/v1`：

```bash
# 将论文模型别名（catsco/deepseek-flash, zai/glm-5.3-flash, openai/gpt-4o-2024-08-06）转发至你的供应商密钥
python3 -I reproduce/gateway/router.py --live my-router.json --port 3425
```

供应商映射配置示例见 [`../reproduce/gateway/README.zh-CN.md`](../reproduce/gateway/README.zh-CN.md) 与 [`../reproduce/gateway/router.example.json`](../reproduce/gateway/router.example.json)；未冻结实验套件同时支持通过 `SMASH_GATEWAY_URL`、`SMASH_CL_GATEWAY` 或 `FEYNMAN_GATEWAY` 环境变量覆盖端点。
