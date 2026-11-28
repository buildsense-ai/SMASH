# PledgeMem

[English](README.md)

**PledgeMem**：**P**rovenance-**L**inked **E**pistemic **D**ependency **G**raph **E**nforcement for agent **Mem**ory（基于来源关联的认知依赖图强制执行的智能体记忆）。记忆只交给智能体它仍然担保得了的内容：一条记录要么连同它依赖的全部记录一起交付，要么整体扣留。

论文代码与复现归档：

> **Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation**
> （中英文稿件见 [`reproduction/paper/`](reproduction/paper/)）

使用工具的智能体依据早期会话写下的记忆行事。当任务所依赖的某条记录未通过校验时，即便检索过滤掉这条失效记录，在 48 个故障单元中仍有 43 个执行了不安全的写操作。必须强制执行的是**任务的带类型依赖闭包**，而在哪里强制同样重要：

- **在交付层：** PledgeMem 在智能体行动之前整体扣留闭包，剩 9 个，与调用顺序无关。
- **在工具边界：** 用同一闭包做确定性检查的守卫，如果能事先审查整份计划，就降到 0，且任务成功率不受影响；如果逐个检查写操作，则剩 25 个，因为完好的前置写操作会先于被拦截的那一步执行。
- **两者叠加**在两种执行方式下都最强（0 和 7）。

## 目录结构

| 目录 | 内容 |
|---|---|
| [`core/`](core/) | 机制本身，一个不依赖任何第三方库的 Go 模块。`core/knowledge` 负责编码、交付和扣留（withhold）依赖闭包（`memory-graph/1`、`applicability/2`/`/3`、`withheld-reasons/1`、`witness-lineage/1`），并包含 `corrects` 门控；`core/guard` 是表 1–2 中的工具边界守卫。 |
| [`pgstore/`](pgstore/) | 存储层保证的 PostgreSQL 参考实现：算法 1（预算约束下、单一快照内原子地读取闭包）、快照内重新证明、在 `LIMIT` 之前过滤的分页搜索，以及闭包感知门控；附测试和独立的泄漏与延迟评测。 |
| [`reproduction/`](reproduction/) | 论文中所有数字的来源：论文（中英文）、21 个基准套件（含冻结的测试数据、运行脚本、逐条 prompt 日志和分析文件）、AgentAction-Bench 各次运行的全部模型调用记录，以及用来校验、重放和重跑它们的脚本。 |

## 复现

需要 Go ≥ 1.25 和 Python ≥ 3.10（只用标准库）。第 1–5 步不需要 API key，也不访问网络；第 6 步需要 uv，并会下载一次两个公开的 LoCoMo 数据集；第 7 步需要 PostgreSQL；第 8 步需要你自己的模型服务密钥。

```bash
# 1. core 能构建，测试全部通过
(cd core && go vet ./... && go test ./...)

# 2. 论文中每个主要数字都与归档产物一致（52 项检查）
python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py

# 3. 每个归档文件都与记录的来源一致（480 个文件），core/ 逐字节重新生成论文中的
#    闭包上下文（204 个），且逐步守卫重放得到与归档完全相同的输出；归档的 LoCoMo 运行脚本
#    与其清单一致，论文的 LoCoMo 表与 LoCoMo-Plus 审计各行可由逐题评分重新推导
python3 -I reproduction/selfcheck.py

# 4. 在归档的模型调用上重跑 v10–v13 的每个分析步骤（表 1–2、5、6），
#    每个步骤写出的文件都必须与已提交的文件相同
python3 -I reproduction/run.py replay
#    ……以及一次全新的 v13 运行：经 HTTP 走归档的计费代理，由模型路由从归档中应答（2,175 次调用）
python3 -I reproduction/run.py wire v13

# 5. core/guard 中的 Go 守卫在 block S 的每份计划和标准计划上，与归档运行脚本做出相同判断
#    （480 个单元 + 60 份计划，4 种守卫，0 处不一致）
python3 -I reproduction/guard_parity.py

# 6. 每条 LoCoMo 评分都等于上游 F1 评分器作用于归档答案的结果（3 × 1,986），每条
#    LoCoMo-Plus 评分都通过摘要与它所评判的答案绑定（640 条）；公开数据集按固定版本克隆到 runs/locomo-data
uv run reproduction/locomo_rescore.py

# 7. PostgreSQL 上的存储层保证（PATH 中有 initdb/pg_ctl，或设置 PGSTORE_DSN）
(cd pgstore && PGSTORE_REQUIRE_PG=1 go test ./... && go run ./cmd/pgstore-eval)

# 8. 用自己的密钥在线运行基准（可先加 --smoke 跑少量调用；配置见 reproduction/gateway/README.md），
#    并把新的分析结果与论文的结果对比
python3 -I reproduction/run.py live v13 runs/v13 --config my-router.json
```

第 2–6 步会写出 JSON 报告（`verification_report.json`、`selfcheck_report.json`、`replay_report.json`、`guard_parity_report.json`、`locomo_rescore_report.json`），重复运行得到的报告逐字节相同。每一层分别证明什么，见 [`reproduction/README.zh-CN.md`](reproduction/README.zh-CN.md)。

## 哪些能在这里复现，哪些不能

- **表 1–2 以及附录 B 的对照研究**由归档的模型输出复现（第 3–5 步）。在线重跑（第 8 步）调用的是同一别名背后今天的模型；服务商会更新这些模型，因此应期待结果方向一致，而不是计数完全相同。原始 v13 运行花费约 7.53 美元。
- **在线存储层的数字**（90 个单元中泄漏 64 → 0、闭包 4.4 ms、搜索 16–31 ms）是在未公开的 CatsLog 服务上测得的。`pgstore/` 重新实现了算法和不变式，并在它自己的测试数据上验证（34 个单元中泄漏 14 → 0，32 节点闭包 P50 4.9 ms），但不复现 CatsLog 的具体计数。未移植的部分见 [`pgstore/README.zh-CN.md`](pgstore/README.zh-CN.md)。
- **LongMemEval 及其他对话问答研究**（`reproduction/p1-live-eval/`）连同分析结果一起归档，由第 2 步校验；重跑它们的运行脚本仍需要 catslog 检出。LongMemEval 留出的 100 题研究可以重跑；52 道诊断题的研究无法重跑，因为其题目列表（`longmemeval/subset.json`）已丢失（见 [`reproduction/README.zh-CN.md`](reproduction/README.zh-CN.md)）。

## 来源

提取的内容来自 CatsLog 服务仓库（`buildsense-ai/catslog`）：

- `core/knowledge` 即 catslog `606bd87` 版本的 `internal/knowledge`，唯一改动是 Go 导入路径。
- `reproduction/` 即 catslog `443fba3` 版本（main，2026-11-28）的 `acceptance-artifacts/{icml-abc,p1-live-eval,arch-hardening/closure-aware-branch}`，以及 catslog `56d3db5` 版本（在该提交之上把方法名从 EGM 改为 PledgeMem，并做了一轮排版与措辞修订，数值未变）的 `docs/paper`。除校验脚本的路径前缀外，所有文件逐字节相同。归档的各套件文档保留撰写时的名称（EGM）。

[`reproduction/EXTRACTION_MANIFEST.json`](reproduction/EXTRACTION_MANIFEST.json) 为每个提取的文件记录了源路径、源版本和改动前后的 SHA-256，由 `selfcheck.py` 负责校验。

以下内容是为本仓库新写的，不属于提取内容：`core/guard`、`core/cmd/pledge-guard`、`pgstore/`、`reproduction/run.py`、`reproduction/guard_parity.py`、`reproduction/gateway/`，以及 `reproduction/model-calls/`（v10–v13 未提交的运行状态，由 `reproduction/tools/pack_model_calls.py` 从原始工作目录打包）。

## 许可证

[Apache License 2.0](LICENSE)。
