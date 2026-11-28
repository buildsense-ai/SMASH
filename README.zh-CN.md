# PledgeMem

[English](README.md)

**PledgeMem**：**P**rovenance-**L**inked **E**pistemic **D**ependency **G**raph **E**nforcement for agent **Mem**ory（基于来源关联的认知依赖图强制执行的智能体记忆）。记忆只交给智能体它仍然担保得了的内容：一条记录要么连同它依赖的全部记录一起交付，要么整体扣留。

论文代码与复现归档：

> **Where Agent Memory Needs Structure: Dependency-Aware Enforcement Under Source Invalidation**
> （ICML 2027 投稿；中英文稿件见 [`reproduction/paper/`](reproduction/paper/)）

使用工具的智能体依据早期会话写下的记忆行事。当任务所依赖的某条记录未通过校验时，即便检索过滤掉这条失效记录，在 48 个故障单元中仍有 43 个执行了不安全的写操作。必须强制执行的是**任务的带类型依赖闭包**，而在哪里强制同样重要：

- **在交付层：** PledgeMem 在智能体行动之前整体扣留闭包，剩 9 个，与调用顺序无关。
- **在工具边界：** 用同一闭包做确定性检查的守卫，如果能事先审查整份计划，就降到 0，且任务成功率不受影响；如果逐个检查写操作，则剩 25 个，因为完好的前置写操作会先于被拦截的那一步执行。
- **两者叠加**在两种执行方式下都最强（0 和 7）。

## 目录结构

| 目录 | 内容 |
|---|---|
| [`core/`](core/) | 机制本身：编码、交付和扣留（withhold）依赖闭包的 Go 包（`memory-graph/1`、`applicability/2`/`/3`、`withheld-reasons/1`、`witness-lineage/1`），以及声明式取代的 `corrects` 门控。独立的 Go 模块，不依赖任何第三方库。 |
| [`reproduction/`](reproduction/) | 论文中所有数字的来源：论文（中英文）、21 个基准套件（含冻结的测试数据、运行脚本、逐条 prompt 日志和分析文件）、零 API 成本的校验脚本，以及把 `core/` 与论文结果对应起来的自检脚本。 |

## 快速开始

需要 Go ≥ 1.25 和 Python ≥ 3.10（只用标准库）。不需要 API key，也不需要数据库。

```bash
# 1. core 能构建，测试全部通过
(cd core && go test ./...)

# 2. 论文中每个主要数字都与归档产物一致（52 项检查）
python3 -I reproduction/paper/reproducibility/verify_paper_numbers.py

# 3. 每个归档文件都与记录的来源一致（478 个文件），core/ 逐字节重新生成论文中的
#    闭包上下文（204 个），且逐步守卫重放得到与归档完全相同的输出
python3 -I reproduction/selfcheck.py
```

每条命令都会在旁边写出一份 JSON 报告（`verification_report.json`、`selfcheck_report.json`），重复运行得到的报告逐字节相同。

## 来源

内容提取自 CatsLog 服务仓库（`buildsense-ai/catslog`）：

- `core/knowledge` 即 catslog `606bd87` 版本的 `internal/knowledge`，唯一改动是 Go 导入路径。
- `reproduction/` 即 catslog `443fba3` 版本（main，2026-11-28）的 `acceptance-artifacts/{icml-abc,p1-live-eval,arch-hardening/closure-aware-branch}`，以及 catslog `56d3db5` 版本（在该提交之上把方法名从 EGM 改为 PledgeMem，并做了一轮排版与措辞修订，数值未变）的 `docs/paper`。除校验脚本的路径前缀外，所有文件逐字节相同。归档的各套件文档保留撰写时的名称（EGM）。

[`reproduction/EXTRACTION_MANIFEST.json`](reproduction/EXTRACTION_MANIFEST.json) 为每个文件记录了源路径、源版本和改动前后的 SHA-256，由 `selfcheck.py` 负责校验。哪些部分能只靠本仓库重跑、哪些不能，见 [`reproduction/README.zh-CN.md`](reproduction/README.zh-CN.md)。
