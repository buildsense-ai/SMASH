# 补充真模型盲评与公开基准运行手册（ICML §5.5 实证闭环）

> 本手册给出仓库内三臂真模型盲评的复跑步骤，以及公开基准的对照建议。表中的数值须来自实际派发和独立评分。

---

## 一、实验 1：`actualrag20-gold-strict` 同预算真模型盲评（仓库内置）

### 1.1 生成 PG 实际检索的三臂清单（本地，无付费派发）

在仓库根目录执行，`CATSLOG_PG_TEST_DSN` 指向允许创建临时 schema 的本地 UTF-8 测试库，URL 需显式指定 `sslmode`。每次运行使用独立目录，保留脚本输出的产物索引。

```bash
set -eu
: "${CATSLOG_PG_TEST_DSN:?set local test PostgreSQL URL with explicit sslmode}"
run_dir=$(mktemp -d "${TMPDIR:-/tmp}/catslog-live-eval.XXXXXX")
node scripts/knowledge-memory-quality-e2e.mjs > "$run_dir/e2e.json"
artifact=$(jq -er 'select(.status == "completed") | .artifact' "$run_dir/e2e.json")
cp "$(dirname "$artifact")/prompts.json" "$run_dir/prompts.json"
jq -e 'length == 60 and (group_by(.case_id) | length == 20 and all(.[]; map(.arm) | sort == ["graph_memory","no_memory","text_memory"]))' "$run_dir/prompts.json"
```

本地脚本用真实 PG 执行三种检索条件，用 fixture provider 验证交付。`artifact.json` 记录模型出处和检索预算，本脚本固定为 8,192 B。`knowledge-eval-run` 单独从 `-gold` 生成的是另一份清单。以下步骤在同一 shell 使用上面的 `run_dir`。

### 1.2 真模型受控派发（建议至少跑 2 个独立模型家族）

API Key 仅通过环境变量 `CATSLOG_EVAL_PROVIDER_KEY` 传入，绝不出现在命令行参数中：

```bash
: "${CATSLOG_EVAL_PROVIDER_KEY:?set provider key in environment}"
: "${CATSLOG_EVAL_PROVIDER_BASE:?set provider base URL}"
: "${CATSLOG_EVAL_PROVIDER_MODEL:?set model ID}"

go run ./cmd/knowledge-eval-run \
  -live -gold testdata/knowledge-eval/actualrag20-gold-strict.json \
  -prompts-in "$run_dir/prompts.json" \
  -provider-base "$CATSLOG_EVAL_PROVIDER_BASE" \
  -provider-model "$CATSLOG_EVAL_PROVIDER_MODEL" \
  -context-bytes 8192 -max-tokens 1024 -timeout 90s \
  -out "$run_dir/captures-m1.json"
```

更换模型时保留相同提示清单和预算，分别保存 captures、盲评包与解盲映射。

### 1.3 生成盲评包与独立解盲映射

```bash
go run ./cmd/knowledge-eval-blind \
  -gold testdata/knowledge-eval/actualrag20-gold-strict.json \
  -captures "$run_dir/captures-m1.json" \
  -packet-out "$run_dir/blind-packet-m1.json" \
  -key-out "$run_dir/unblind-key-m1.json"
jq -e 'length == 60' "$run_dir/unblind-key-m1.json"
```

盲评阶段向评审人（或独立第三模型族裁判）**仅提供** `blind-packet-m1.json`，完成全部 20 例 × 3 臂（共 60 条）逐条 rubric 评分后，再使用 `unblind-key-m1.json` 解盲，分别汇报：
- `mechanism_score`（合法引用、去重原始见证、结构化弃权）
- `semantic_score`（条件保留率、跨日修正采纳率、否定保持率、弃权准确率）
- 实际输入/输出 Token 与延迟（未知价格保持 `null`）

---

## 二、实验 2：公开长程记忆基准对照（推荐 LongMemEval Knowledge-Update 子集）

建议在相同模型与相同上下文字节上限（如 16,000 B / 32,768 B）下对照：
1. `No Memory`
2. `Flat Vector RAG`（Top-$k$ 截断）
3. `Entity GraphRAG / Zep / Mem0`（现有图/结构化记忆基线）
4. `Epistemic-Graph Memory`（原子必要闭包 $\mathsf{Cl}(S)$ + 快照回证）

重点汇报四个最能体现本文核心贡献的指标：
- **Qualifier Preservation Rate（条件/例外保留率）**
- **Cross-Day Correction Accuracy（跨日修正采纳率）**
- **False Unconditional Action Rate（截断前提导致的误动作率 $\downarrow$）**
- **Abstention Precision / Recall（缺口、漂移与撤权场景下的诚实弃权 F1）**

---

## 三、论文 §5.5 LaTeX 结果表回填模板

跑完真实盲评后，直接将实测数字填入下表并插入 [`icml2027_epistemic_graph_memory.tex`](icml2027_epistemic_graph_memory.tex) §5.5（`sec:eval_protocol`）：

```latex
\begin{table}[t]
\centering
\caption{\textbf{Blinded Matched-Budget Evaluation on \texttt{actualrag20-gold-strict}.}
All arms share identical models, output caps (1,024 tokens), and input byte budgets (8,192 bytes for the retrieved-context run above).}
\label{tab:live_semantic}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Condition} & \textbf{Mech.\ Score} & \textbf{Sem.\ Score} & \textbf{Qual.\ Pres.} & \textbf{Abst.\ F1} \\
\midrule
\texttt{no\_memory}    & -- & -- & -- & -- \\
\texttt{text\_memory}  & -- & -- & -- & -- \\
\texttt{graph\_memory} & -- & -- & -- & -- \\
\bottomrule
\end{tabular}%
}
\end{table}
```
