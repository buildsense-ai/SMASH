# E0 & E2 Follow-up: Protocol-Matched LoCoMo Judge & Lossless M-Layer Hybrid Retrieval

This directory archives the post-manuscript follow-up experiments (**E0** and **E2**) investigating why our archived conversational QA scores trailed 2025–2026 leaderboards and testing whether **lossless, fine-grained M-layer hybrid retrieval** (with Layer D completely untouched) closes the gap at **$0 LLM write-time cost**.

> All frozen paper evidence under `artifacts/` and `PROVENANCE.json` remains untouched.

## Summary of Results

All E2 runs below use the same answer model family (`catsco/deepseek-flash`, DeepSeek V4.1 Flash 1017, `reasoning_effort=low`), `openrouter/qwen/qwen3-embedding-8b` embeddings, and OpenRouter Qwen cross-family judges via the local gateway.

### 1. LoCoMo (Cat 1–4, $n = 1{,}540$, 8 kB budget, standard J-protocol LLM-Judge: `openrouter/qwen/qwen3.8-max`)

| System (8 kB cap) | Original Token F1 | **J-Acc (`n=1,540`)** | 95% Wilson CI | Cat1 Multi-hop | Cat2 Temporal | Cat3 Open | Cat4 Single-hop | Paired McNemar vs E2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `diary_only` (E0 rescore) | 0.3760 | **59.35%** (914/1540) | `[56.9%, 61.8%]` | 46.1% | 67.9% | 29.2% | 64.0% | `+453 / -45` ($p = 6.93 \times 10^{-86}$) |
| `dual` v3 (E0 rescore) | 0.3895 | **61.75%** (951/1540) | `[59.3%, 64.2%]` | 48.2% | 64.5% | 30.2% | 68.9% | `+409 / -38` ($p = 1.18 \times 10^{-79}$) |
| `flat_rag_8k` (E0 rescore) | 0.5242 | **80.26%** (1236/1540) | `[78.2%, 82.2%]` | 73.4% | 78.5% | 42.7% | 87.5% | `+140 / -54` ($p = 5.47 \times 10^{-10}$) |
| **E2 M-Layer Hybrid (8 kB)** | 0.5179 | **85.84%** (1322/1540) | `[84.0%, 87.5%]` | 74.1% | 86.9% | 51.0% | **93.3%** | — |
| **T1-A M-Layer Hybrid+ (16 kB)** | **0.5307** | **87.08%** (1341/1540) | `[85.3%, 88.7%]` | **80.1%** | **87.9%** | **59.4%** | 92.3% | `+62 / -43` vs E2 ($p = 0.0785$) |

* Reports: [`e0_locomo_judge_report.json`](reports/e0_locomo_judge_report.json), [`e2_locomo_catsco_b8192_report.json`](reports/e2_locomo_catsco_b8192_report.json), [`e2_locomo_catsco_mcnemar_vs_e0.json`](reports/e2_locomo_catsco_mcnemar_vs_e0.json), [`t1_locomo_catsco_b16384_report.json`](reports/t1_locomo_catsco_b16384_report.json).
* Offline full-evidence delivery (`all_ev`): `flat_rag_8k` **81.1%** → E2 @ 8 kB **85.5%** (Cat4 98.9%) → E2 @ 16 kB **90.2%** (Cat4 99.6%).

### 2. LongMemEval-S (`heldout100`, $n = 100$, 16 kB budget, 3-pass majority `openrouter/qwen/qwen4-max`)

| System (16 kB cap) | Overall | 95% Wilson CI | KU (30) | TR (30) | MS (22) | Abstention (18) | Write LLM Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `diary_only` (archived) | 53.0% | — | 63.3% | 36.7% | 27.3% | 94.4% | High ($0.244/q) |
| `flat_rag` (archived) | 74.0% | — | 90.0% | 63.3% | 54.5% | 88.9% | $0 |
| `topic_wiki` (archived) | 82.0% | — | **93.3%** | 66.7% | 77.3% | 94.4% | Medium ($0.044/q) |
| `branch_only` (archived) | 82.0% | — | 83.3% | **83.3%** | 72.7% | 88.9% | $0 (query branch) |
| **E2 M-Layer Hybrid (16 kB)** | **83.0%** | `[74.5%, 89.1%]` | **93.3%** | 76.7% | 72.7% | 88.9% | **$0 (no branch)** |
| `dual` (archived) | **84.0%** | — | 90.0% | 76.7% | **81.8%** | 88.9% | High ($0.245/q) |

* Report: [`e2_longmemeval_heldout100_catsco_report.json`](reports/e2_longmemeval_heldout100_catsco_report.json).

### 3. LoCoMo-Plus (`heldout-80`, $n = 80$, 8 kB budget, upstream Cognitive prompt, `openrouter/qwen/qwen4-max`)

| System (8 kB cap, `reasoning_effort=low`) | Overall | 95% Wilson CI | Causal (20) | State (20) | Goal (20) | Value (20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `plain` (archived) | 28.75% | — | 20.0% | 45.0% | 20.0% | 30.0% |
| `diary_only` (archived) | 43.75% | — | 50.0% | 45.0% | 30.0% | 50.0% |
| **E2 M-Layer Hybrid + Query Expansion** | **61.25%** (49/80) | `[50.3%, 71.2%]` | **80.0%** | 70.0% | 50.0% | 45.0% |
| `branch_only` (archived) | 71.25% (57/80) | — | 75.0% | **85.0%** | 60.0% | **65.0%** |
| `dual` (archived) | **72.50%** (58/80) | — | **85.0%** | 80.0% | **65.0%** | 60.0% |

* Report: [`e2_locomo_plus_catsco_report.json`](reports/e2_locomo_plus_catsco_report.json).

## Takeaways

1. **Metric & retrieval engineering explain the LoCoMo gap**: Switching from Token F1 to the standard LLM-Judge lifts `flat_rag_8k` from 0.524 to **80.26%**; replacing coarse 2,000-char dense chunks with **turn-level lossless M-layer units (`blip_caption` + session timestamp) + BM25/Dense/date-probe RRF + ±1 neighbor chronological packing** lifts full-set LoCoMo to **85.84%** at 8 kB (+5.58 pp over `flat_rag_8k`, $p = 5.47 \times 10^{-10}$) and **87.08%** at 16 kB with rule-based relative-time hints (T1-A: Cat1 multi-hop +6.0 pp to 80.1%, Cat3 open-domain +8.3 pp to 59.4%, matching the ~87.5% Full-Context ceiling) at $0 LLM write cost.
2. **LongMemEval-S matches structured/branch baselines without LLM indexing**: E2 reaches **83.0%** on `heldout100` (+9 pp over `flat_rag`, matching `topic_wiki`/`branch_only` 82% and within 1 question of `dual` 84%) with zero Diary synthesis and zero Branch calls. Blind one-shot query decomposition (T1-B, [`t1_longmemeval_heldout100_catsco_report.json`](reports/t1_longmemeval_heldout100_catsco_report.json)) drops to **81.0%** (KU 93.3% → 86.7%) by diluting exact-match precision.
3. **Where agentic Branch still wins**: On LoCoMo-Plus (implicit cue–trigger cognitive disconnect), static M-Hybrid + one-shot query expansion reaches **61.25%**, and adding a single-shot LLM selector (T1-C, [`t1_locomo_plus_catsco_report.json`](reports/t1_locomo_plus_catsco_report.json)) drops to **50.0%** via premature pruning—confirming that iterative `branch_only` (71.25%) and `dual` (72.50%) provide a genuine ~10 pp advantage on implicit cognitive recall.
4. **Architectural implication**: Keep **Layer M** as the lossless hybrid retrieval substrate for conversational QA, invoke **iterative Branch** selectively on implicit/multi-session gaps, and reserve **Layer D** as a sparse provenance-enforced revision/dependency overlay (`requires` / `corrects` / fail-closed gate) for operational safety.
