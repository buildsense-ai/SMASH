# reproduce

[English](README.md)

这里的脚本用于校验并重跑 [`../artifacts/`](../artifacts/) 中的归档一致性套件（论文中的 `SMASH-Conformance`，归档目录名为 `AgentAction-Bench v8–v13`）。（20 组会话超图实验套件与论文主稿 `$0` 校验脚本见 [`../experiments/README.zh-CN.md`](../experiments/README.zh-CN.md) 与 [`../paper/README.zh-CN.md`](../paper/README.zh-CN.md)。）请在仓库根目录运行以下命令；它们从不修改 `artifacts/`。

| 文件 | 作用 | 报告 |
|---|---|---|
| `selfcheck.py` | 来源、闭包上下文、守卫重放和 LoCoMo 数字（第 3 步） | `reports/selfcheck_report.json` |
| `run.py` | 运行归档的 AgentAction-Bench v10–v13 运行脚本：`replay`、`wire`、`live`、`compare`、`setup`、`list`（第 4、5、9 步） | `reports/replay_report.json` |
| `guard_parity.py` | 把 `core/guard` 中的 Go 守卫与归档运行脚本中的守卫对比（第 6 步） | `reports/guard_parity_report.json` |
| `locomo_rescore.py` | 用归档答案核对每条 LoCoMo 与 LoCoMo-Plus 评分（第 7 步） | `reports/locomo_rescore_report.json` |
| `gateway/` | `router.py`，一个兼容 OpenAI 接口的模型路由，替代原来的私有网关：从归档中重放，或转发给你的模型服务（[README](gateway/README.zh-CN.md)） | |
| `tools/pack_model_calls.py` | 维护者工具，从内部仓库的检出中打包 `artifacts/model-calls/`（`--feynman` / `--slot-edges`：从本仓库打包 Feynman 与 slot-edges 实验的运行状态） | |

## 每一步证明什么

步骤编号与[顶层 README](../README.zh-CN.md#复现) 相同。

| 步骤 | 命令 | 需要 | 校验内容 |
|---|---|---|---|
| 1. Core | `(cd core && go vet ./... && go test ./...)` | Go ≥ 1.25 | 机制与守卫的单元测试，围绕论文中的贯穿示例构建。 |
| 2. 数字 | `python3 -I paper/reproducibility/verify_paper_numbers.py` | Python | 60 项检查：核验主要归档一致性套件（`SMASH-Conformance`）、缩放与边发现产物及其记录的 SHA-256。报告：`paper/reproducibility/verification_report.json`。 |
| 3. 机制 | `python3 -I reproduce/selfcheck.py` | Python、Go ≥ 1.25、git | `PROVENANCE.json` 中的全部 468 个文件一致，两个恢复的 LongMemEval 辅助脚本与归档驱动脚本固定的 SHA-256 一致。归档的桥接程序在两个登记过的编码器版本上针对 `core/` 编译，逐字节重新生成 v13 协议的全部 204 个 `closure_app2` 上下文。归档的 `step_replay.py` 用未改动的守卫代码重放 block S 的每份计划，复现 `step_replay.json`，从而重新推导逐步守卫的计数（25/48、7/48）。`pledgemem-bench/` 与它自己的清单一致（17,809 个文件），其离线测试通过。归档 LoCoMo 的每个实验臂都由其 1,986 条逐题评分重新推导并与分析结果一致。Pareto 审计中两条 LoCoMo-Plus n = 80 前沿上的每个方案都由其 80 条评分重新推导。 |
| 4. 分析 | `python3 -I reproduce/run.py replay` | Python、Go ≥ 1.25 | 恢复归档的模型调用，用未改动的运行脚本跑 v10、v11、v12、v13 的每个分析步骤。每个步骤写出的文件都与已提交的文件相同，v10 和 v11 的 `prepared.json` 也被完全相同地重新生成。 |
| 5. 线路 | `python3 -I reproduce/run.py wire v13` | Python、Go ≥ 1.25、空闲端口 3500 | 全新运行 `unified.py all` 和 `analyze`（`SMASH-Conformance`，§4.4 表 6）：全部 2,175 个请求经 HTTP 通过归档的计费代理发送到重放模式的 `gateway/router.py`。每个 prompt 都必须在归档中，输出必须与已提交的相同。 |
| 6. 守卫 | `python3 -I reproduce/guard_parity.py` | Python、Go ≥ 1.25 | `core/guard` 与归档运行脚本的守卫（`unified.guard_blocks`）在 480 个 block S 单元和 60 份标准计划上，对 `g_any`、`g_local` 以及基于标准边和生成边的 `g_dep`，拦截相同的调用、给出相同的触发记录。第 3.3 与 4.4 节（表 6）的任务级守卫在同一批计划上事后重放，其计数必须与论文引用的数字一致。 |
| 7. 答案 | `uv run reproduce/locomo_rescore.py` | Python、uv、git、首次运行需联网 | 按固定版本把公开的 LoCoMo 和 LoCoMo-Plus 数据集克隆到 `runs/locomo-data`，并校验其 SHA-256。LoCoMo 表背后的每条 LoCoMo 评分（3 × 1,986）都等于上游 F1 评分器作用于归档答案的结果。每条 LoCoMo-Plus n = 80 评分（640 条）都带有由其归档答案构建的评判 prompt 的摘要。 |
| 8. 存储 | `(cd pgstore && go test ./... && go run ./cmd/pgstore-eval)` | Go ≥ 1.25、PostgreSQL | 参考存储上的存储层保证（[`pgstore/README.zh-CN.md`](../pgstore/README.zh-CN.md)）。 |
| 9. 在线 | `python3 -I reproduce/run.py live SUITE DIR --config my-router.json` | Python、Go ≥ 1.25、模型服务密钥 | 用真实模型运行一个套件，并把结果与已提交的分析对比（[见下文](#在线重跑)）。 |

报告是确定性的：重复运行得到的每份报告逐字节相同。要构建论文，对 `paper/*.tex` 运行 `pdflatex`（英文）或 `xelatex`（中文，需要 `xeCJK` 和 `ctex`）以及 `bibtex`。PDF 已提交。

## 归档运行脚本如何不经修改地运行

`artifacts/` 下的运行脚本（`*.py`、`run.sh`）保持运行时的原样。很多脚本在做任何事之前都会校验自己和相邻文件的 SHA-256，所以从不修改它们。它们期望原来的目录布局：`artifacts/` 名为 `acceptance-artifacts/`，编码器位于 `internal/knowledge` 并用 `git show <rev>` 构建，还需要它们未提交的 `work*/` 运行状态。`run.py` 只用本仓库就能搭出这个布局：编码器取自 `core/`（`d8613e7` 版本还要加上 `artifacts/encoders/`），运行状态取自 `artifacts/model-calls/`。

## 在线重跑

**AgentAction-Bench v10–v13。** 使用你的模型服务密钥：

```bash
cp reproduce/gateway/router.example.json my-router.json   # 为每个别名填写服务商的模型 ID
export DEEPSEEK_API_KEY=... ZHIPU_API_KEY=...
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json --smoke   # 先跑少量调用
python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json           # SMASH-Conformance（§4.4 表 6）
```

`live` 会搭建目录，说明原始运行的花费并在任何调用前征求确认，在套件登记的端口上启动 `gateway/router.py` 和归档的计费代理，再用未改动的运行脚本执行套件的各个步骤。之后它把新的分析与已提交的分析对比（每个登记检验的计数、Holm 校正后的 p 值和方向，以及每条判读规则的结论），写出 `runs/v13/compare_v13.json`。再次运行同一命令即可断点续跑；调用结果缓存在运行目录中。`run.py compare SUITE DIR` 只重做对比，`run.py list` 列出所有套件。应期待结果方向一致，而不是计数完全相同：服务商会更新某个 ID 背后的模型。要评测其他模型，或在重放路由上零成本走通整个在线流程，见 [`gateway/README.zh-CN.md`](gateway/README.zh-CN.md)。

**LoCoMo 与 LoCoMo-Plus。** 记忆方案在 `artifacts/pledgemem-bench/lab/` 中运行，需要 Pi 1.5.2、Obelisk 0.3.2 和你自己的密钥，见其 [`lab/README.md`](../artifacts/pledgemem-bench/lab/README.md)。`results/locomo-plus/` 中的每次 LoCoMo-Plus 运行也保留了它当时所用 `lab/` 的完整副本。

**其他套件**（v8、v9、依赖边生成、门控研究、`p1-live-eval/`、`arch-hardening/`）无法在本仓库中重跑：它们的运行状态和所驱动的服务都是内部的。它们归档的输出和分析是完整的，论文从中取用的数字由第 2–3 步校验。`arch-hardening/closure-aware-branch/run.sh` 在 PostgreSQL 17 上驱动内部服务；第 8 步在 `pgstore/` 上校验同样的保证。

哪些无法重跑及其原因，见 `artifacts/README.zh-CN.md` 中的[缺口](../artifacts/README.zh-CN.md#缺口)。
