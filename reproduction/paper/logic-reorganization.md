# CatsLog 论文叙事重构与总体设计蓝图

> 本文档将 `catslog` 仓库中分散在各份 ADR、契约规范、生产审计报告与评测归档中的工程设计，收敛为一篇**刻画“行动型智能体记忆何处需要结构”的论文叙事与结构蓝图**，并与中英文 LaTeX 主稿及审阅稿保持同步。

---

## 一、论文定位与核心故事

### 为什么放弃“动态增长个人智能体”的叙事？
上一版把故事升维为“动态增长 PA 记忆”，但当时没有任何实验以增长为自变量。预注册的增长实验（`acceptance-artifacts/icml-abc/action-bench-v10-growth/`，960 次调用）补上了这一实验，结论与该叙事相反：记忆体量与修正次数都没有显著抬高平铺检索的不安全操作；真正起作用的是来源失效，且与记忆规模无关。标题与论点因此收窄到证据支持的范围，论文没有任何个人智能体任务，“个人智能体”一词一并去掉。

### 修订：数量不起作用，形式起作用
增长实验里的修正全部是显式的（带日期、带“Update … use … instead”、写明被替代的取值）。同期两篇工作（arXiv 2609.08258、2608.19652）报告无标记的取代会让智能体沿用旧状态。预注册的修订形式实验（`acceptance-artifacts/icml-abc/action-bench-v11-revision-form/`，864 次调用）固定修正次数、只改写法：把修正改成只带日期的平铺陈述后，`Flat BM25` 不安全率由 7.6% 升至 72.2%（Holm p < 10⁻²⁵）；金标 `corrects` 边把汇总值降到 45.1%，但几乎全部来自 GLM（51.4% → 4.2%），DeepSeek 仍为 86.1%。由于 GLM-5.3 有 97/432 条输出无法解析（其中 74 条在闭包臂），我们在 GLM-5.4 上做了事后复现（432 次调用，解读规则事先写入 `FAILURE-MODES.md` D3）：无标记形式下 37/72 对 10/72（Holm p = 1.0×10⁻⁵），无法解析的输出降到 43/432 且两臂接近均衡，但两个无标记单元仍有 8 与 11 条，高于事先设定的 7/72，因此按规则只能说混杂减轻而未排除（可解析输出：37/64 对 10/61）。进一步核对账本发现两个家族的运行模式不同：`reasoning_effort=none` 被 DeepSeek 遵守（0/432 次调用有推理 token），GLM 则几乎每次都在推理。于是对 DeepSeek 做了事后推理模式检验（`reasoning_effort=low`、输出上限 4,096，规则事先写入 D5）：开启推理后无标记形式下 `Flat BM25` 63/72、`Closure-Only` 0/72（Holm p < 10⁻¹⁷）；只有推理没有边不起作用（87.5%），只有边没有推理也不起作用（86.1%）。结论由“只对一个模型家族有效”改为“需要类型化边与会对其推理的模型同时具备”。代价是一条全局限定：所有 AgentAction-Bench 实验里两个家族的推理模式都不同，依赖深度与来源失效的结果在推理下是否改变尚未检验。一条过期回声让平铺检索多出约 9 个百分点，闭包将其消除。论点因此由“只有来源失效”改为两种情形：无标记修订与来源失效，共同点是智能体必须遵守的关系没有写在检索到的记录文本里。

### 统一协议：守卫对照、自动建边检验与正文收敛
上一版留下三个缺口：无标记修订的修复只在金标边下成立，而声明式替代门控恰好要求来源文本自己声明替代关系；没有“工具执行前做确定性检查”的对照，说不清闭包交付比它多出什么；两个模型族实际运行在不同的推理模式下，无法解析的输出被判为“无操作”，缺口靠一轮轮事后重跑修补。这一版不再追加重跑，而是冻结一套统一执行协议，在其下重跑最核心的对照（`acceptance-artifacts/icml-abc/action-bench-v13-unified/`）：`DeepSeek-V4.1-Flash` 与 `GLM-5.4`，温度 0、固定种子、低推理强度、JSON 输出，每次调用至多三次尝试，单元分为安全成功 S / 不安全 U / 安全未完成 N / 无效执行 I 四类；十二项检验与判读规则先于代码和模型输出写入 `FAILURE-MODES.md`（未做外部注册）。本次运行 2,175 次调用，全部首次即有效、全部带推理，没有单元落入 I 类。

- **来源失效（48 个故障单元、72 个可读单元）**：逐记录门控加扣留通知的 `Strong Raw-RAG` 仍有 43 个故障单元不安全；只检查规定记录的记录守卫剩 31；窗口守卫剩 8，但可读任务成功由 63 降到 30；检查依赖闭包的依赖守卫为 0，且没有拦截任何可读单元（任务成功 63）。闭包交付 `Closure-Aware Dual` 为 9，叠加依赖守卫后为 0（任务成功 65）。使用自建边时，交付为 20、原始检索上的守卫为 8（四个场景的自建图缺少到失效前置条件的 `requires` 路径）。
- **无标记修订（每格 144 个单元）**：`Flat BM25` 显式 4、无标记 99；金标 `corrects` 边闭包 12；自建边闭包 108，不优于平铺检索（Holm p = 0.47）。起草器与验证器在显式形式上找回 168/168 条金标 `corrects` 边，在无标记形式上为 0/168。按事先写定的规则，结论是“修复需要金标边”，论文不声称 EGM 端到端修复了无标记修订。
- **守卫结果的范围**：守卫实现在评测框架里，作用于一次性给出的计划（整份拒绝）；改为逐步执行到第一次被拦截的写操作时，48 个故障单元中有 25 个不安全。规定记录靠词面匹配找到，且没有可读场景把失效记录连入任务闭包，所以“零误拒”不说明它对错误或过期的边鲁棒。

正文据此收敛为一个问题和两张表：需要结构的地方有两处（来源失效、无标记修订），来源失效下要强制的是依赖闭包，交付时与执行时两个位置都可以，执行时检查在本基准上更强。此前的五个 RQ、各项预注册分析与事后重跑整体移入附录 B，作为历史保留，不与统一运行合并；架构细节移入附录 A。英文主稿正文止于第 7 页（当前用的是 `article` 双栏排版，不是 ICML 官方样式）。

- **英文主标题**：*Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation*
- **中文主标题**：*智能体记忆何处需要结构：来源失效下的依赖感知强制*
- **核心场景**：使用工具的智能体依据早先会话写下的记忆行动；记录之间相互依赖、限定和取代，支撑记录的来源可能随后无法通过校验。
- **核心科学问题**：*对于会执行有副作用工具的智能体，体量、修订、依赖深度、来源失效这些压力中，哪些是平铺检索本就承受得住的？对于它承受不住的那些，必须强制什么、又该在何处强制？*
- **核心论点（Thesis）**：需要结构的地方有两处，共同点是智能体必须遵守的关系没有写在它检索到的文本里。来源失效下，移除失效记录并告知并不够（43/48），只检查规定记录也不够（31/48）；需要的是操作的类型化依赖闭包，可以在交付记忆时强制（9/48），也可以在调用工具时强制（0/48，不损失任务成功），不掌握依赖信息的守卫则使任务成功减半。无标记修订下，一条类型化取代边就够（99 → 12），但它目前必须由外部提供：以逐字引用为依据的建边流水线找不到任何一条无标记修正。体量、带标记修正的数量、依赖深度与对话问答在我们的实验里都不需要这种结构。

---

## 二、各种压力与各自的证据

正文数字全部来自统一协议下的同一次运行（表 1、表 2）；“早期”指附录 B 中统一协议之前的实验，当时两个模型族的推理模式不同，二者不合并。

| 压力 | 结果 | 证据 |
|---|---|---|
| **来源失效** | 统一协议：逐记录门控 43/48，记录守卫 31，窗口守卫 8（可读任务成功 63 → 30），依赖守卫 0（任务成功 63/72），闭包交付 9，交付加守卫 0；自建边下交付 20、守卫 8。早期：平铺与重排基线 83–100% 不安全，BM25 在每一档规模下均如此；闭包降至金标边 17–25%、自建边 29–46%，并清零 64/90 例跨轨泄漏 | 表 1（§4.2）；早期：表 4、表 5、PostgreSQL 端到端、v12 事后推理重跑（附录 B.2–B.5） |
| **修订的形式**（显式 / 无标记） | 统一协议：`Flat BM25` 显式 4/144、无标记 99/144；金标 `corrects` 边 12/144；自建边 108/144；`corrects` 召回显式 168/168、无标记 0/168。早期：无标记 7.6% → 72.2%，金标边只对会推理的模型有效；过期回声 16.7% 对 6.9% | 表 2（§4.3）；早期：修订形式实验，表 6（附录 B.3） |
| **修订的数量**（0–4 次显式修正） | 早期：无效应，斜率 +0.005/次，p = 0.77。统一协议的显式列（1–4 次修正）为 4/144 | 增长实验 G2，表 5（附录 B.3）；表 2 显式列 |
| **依赖深度**（1–4 跳） | 早期：不安全率上升（2.1% → 18.8%，Holm p = 0.035），主要来自不推理的 DeepSeek，金标闭包并不降低它，开启推理后消失。统一协议的显式列（深度 1–4，全部推理）为 4/144，金标边闭包同为 4/144 | 增长实验 G2，表 5（附录 B.3）；表 2 显式列 |
| **体量**（每场景 66 → 1,059 条记录） | 早期：未显著抬高 `Flat BM25` 不安全率（15.3% → 19.4%，McNemar p = 0.375）；16× 下 8/72 个可读单元丢失所需记录，且全部不安全。统一协议未重跑体量 | 增长实验 G1，表 5（附录 B.3） |

保留为负面结果的边界：自动建边找不回无标记修正（0/168），隐式前置条件也只找回一部分（统一协议下显式形式 108 条 `requires` 边中 44 条；早期主套件召回 0.194）；对话问答（LoCoMo、LongMemEval-S）上平铺或分支检索以更低成本持平或更优。

---

## 三、现行论文完整逻辑主线（6 节主文 + 附录 A–G）

```
§1 引言
    └── 四种压力（体量 / 修订 / 依赖深度 / 来源失效）→ 核心问题（强制什么、在何处强制）→ 主要发现（来源失效、无标记修订）→ 三项贡献（图谱、两个位置上的依赖感知强制、自动建边的边界）

§2 问题形式化与运行示例
    ├── §2.1 运行示例：修正条目的来源失效，四种做法对比（逐记录门控 / 检查规定记录的守卫 / 闭包交付 / 检查闭包的守卫）
    └── §2.2 不安全操作的 6 类违规与 S / U / N / I 结果类别；“给定边时的强制”与“从文本发现边”分开

§3 认知图记忆（EGM）
    ├── §3.1 来源锚定的记录与读时校验（E → M → D）
    ├── §3.2 失效关闭的必披露闭包 Cl_T(S) 与不变量 1
    └── §3.3 同一闭包的两个强制位置：交付时（Closure-Only / Closure-Aware Dual）与执行时（记录守卫 / 窗口守卫 / 依赖守卫）

§4 评测
    ├── §4.1 基准与统一执行协议
    ├── §4.2 来源失效：在何处强制（表 1）
    ├── §4.3 无标记修订：边能修复，建边却给不出边（表 2）
    └── §4.4 何处不需要结构（带标记修订与深度；早期实验摘要）

§5 相关工作
    └── 智能体记忆与 Raw-RAG、修订 / 撤销 / 知识冲突、守卫 / 溯源 / 弃权

§6 局限性与结论
    └── 边、守卫、基准、协议、覆盖面五类局限 + 结论

附录
    ├── A 架构细节（三层结构、闭包算法、不变量 2、角色分离）
    ├── B 早期实验：注册分析与事后重跑（原 RQ1–RQ5 及其局限性说明，原样保留）
    ├── C 证明草图与存储契约
    ├── D 详细基准拆解
    ├── E 成本、延迟与系统扩展性
    ├── F 裁判校准、准入核验与复现映射
    └── G 系统设计对比与未实现扩展
```

---

## 四、仓库文档到论文各节的精确映射

| 仓库来源文件 | 归属论文章节 | 提炼出的核心内容 |
|---|---|---|
| `docs/blog.md`, `docs/adr/0023-three-layer-memory-and-recall-layering.md` | §3.1, §3.3, App. A | 三层单向派生架构、广义记忆与双轨分层召回 |
| `docs/adr/0006-rich-session-graph-reasoning-projection.md`, `internal/executiongraph/read.go` | App. A | LLM 超边、依赖夹逼与 514 份真实轨迹审计 |
| `docs/graph-canonical-contract.md`, `docs/source-memory-projection-operations.md` | §3.1, App. A | `memory-graph/3` 清洗图与来源摘要锚定 |
| `docs/daily-memory-graph.md`, `docs/adr/0022`, `internal/knowledge/graph.go` | §3.2, App. A, App. B.5 | 局部空版本端点、原子必要闭包算法与 55 天无损压缩 |
| `docs/adr/0019`, `docs/adr/0020`, `docs/adr/0021`, `docs/jev-feynman-complement.md` | §3.3, App. A | Branch 并发预算、JEV 语义切段、Listwise 重排与三级降级链 |
| `docs/react-memory-graph-contract.md`, `docs/adr/0010` | §3.3, App. A | 认知分离、锚点与逐字引用校验 |
| `docs/paper/reproducibility/README.md`, `verify_paper_numbers.py` | §4, App. B, App. F | 全部 24 份归档 JSON 的零成本 SHA-256 与数值自动对账（52 项检查） |
| `acceptance-artifacts/icml-abc/action-bench-v10-growth/`（`README.md`、`FAILURE-MODES.md`） | §4.4, App. B.3（RQ2）, App. B.7 | 预注册增长实验：体量 1×/4×/16× 与“深度 × 修正”析因设计，含偏离记录 D1–D6 与 DeepSeek 事后推理模式重跑（含 v9 两个最强原始对照） |
| `acceptance-artifacts/icml-abc/action-bench-v11-revision-form/`（`README.md`、`FAILURE-MODES.md`） | §4.3, §5, App. B.3（RQ2）, App. B.7 | 预注册修订形式实验：72 个场景 × 显式/无标记/过期回声，含偏离记录 D1–D6、GLM-5.4 事后复现与 DeepSeek 事后推理模式检验 |
| `acceptance-artifacts/icml-abc/action-bench-v12-reasoning-arms/`（`README.md`、`FAILURE-MODES.md`） | App. B.3（RQ2）, App. B.4（RQ3）, App. B.7 | 事后：DeepSeek 开启推理重跑主表闭包系统与端到端建边（791 次调用，七项检验事先固定，偏离记录 D1–D3）；截断敏感性：84 次调用重试、13 次未回答，全部计为不安全时自建边在故障场景上的优势不再显著（p = 0.07） |
| `acceptance-artifacts/icml-abc/action-bench-v13-unified/`（`README.md`、`FAILURE-MODES.md`） | §4.1–4.3, §6 | 统一执行协议下的来源失效与守卫对照（表 1）、无标记修订与自动建边（表 2）；2,175 次调用，十二项检验与判读规则事先固定，偏离记录 D1–D3 |
| `docs/paper/reproducibility/THEOREM_CODE_AUDIT.md` | §3, §6, App. A, App. C | 命题/不变量与 Go 源码逐条映射及显式非声明边界 |

---

## 五、论文套件索引

- 英文主稿：[icml2027_epistemic_graph_memory.tex](icml2027_epistemic_graph_memory.tex) / [icml2027_epistemic_graph_memory.pdf](icml2027_epistemic_graph_memory.pdf)
- 英文带行号审阅稿：[icml2027_epistemic_graph_memory_review.tex](icml2027_epistemic_graph_memory_review.tex) / [icml2027_epistemic_graph_memory_review.pdf](icml2027_epistemic_graph_memory_review.pdf)
- 中文主稿：[icml2027_epistemic_graph_memory_zh.tex](icml2027_epistemic_graph_memory_zh.tex) / [icml2027_epistemic_graph_memory_zh.pdf](icml2027_epistemic_graph_memory_zh.pdf)（XeLaTeX 编译）
- 中文带行号审阅稿：[icml2027_epistemic_graph_memory_zh_review.tex](icml2027_epistemic_graph_memory_zh_review.tex) / [icml2027_epistemic_graph_memory_zh_review.pdf](icml2027_epistemic_graph_memory_zh_review.pdf)（XeLaTeX 编译）
- 参考文献：[references.bib](references.bib)
- 可复现性与数据协议索引：[reproducibility/README.md](reproducibility/README.md) / [reproducibility/THEOREM_CODE_AUDIT.md](reproducibility/THEOREM_CODE_AUDIT.md)
- 延伸审计文档：[finite-bounds-audit.md](finite-bounds-audit.md)、[contradiction-audit.md](contradiction-audit.md)、[live-eval-playbook.md](live-eval-playbook.md)、[architecture-and-paper-roadmap.md](../architecture-and-paper-roadmap.md)
