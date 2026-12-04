# Pre-Registration: SMASH $\mathcal{M}_0$ Single-Agent Active Recall on BEAM-100K

**Status:** Pre-registered before touching held-out `conversation_id` `11..20`.

## Research Question
Can SMASH's **$0 write-time lossless $\mathcal{M}_0$ session store** — paired with **single-agent controlled active recall** (`search_memory`, `scan_timeline`, `read_turns`) and an **evidence-first response contract** (explicitly separating chronological state updates from logical contradictions, with strict abstention on thin evidence) — overcome the truncation, global-aggregation (`summarization`, `event_ordering`), state-update (`knowledge_update`), and abstention-guardrail bottlenecks observed in static 16 KB one-shot packing (`A0` / `rdpack`)?

## Strict Constraints & Red Lines
1. **$0 Write-Time LLM Cost ($\mathbf{C}_{\text{index}} = \$0$):** No write-time LLM summarization, projection, or pairwise comparison. Only lossless $\mathcal{M}_0$ turn storage, deterministic batch manifest, BM25 (`all` + `user` views), and standard turn embeddings (`openai/text-embedding-3-small`).
2. **Single-Agent Control:** No hidden background dual-agent injection; the answering agent itself decides when to invoke `search_memory`, `scan_timeline`, or `read_turns` within a hard cap of `MAX_ROUNDS = 3` tool calls.
3. **Zero GPT LLM Calls:** Primary answering agent and primary judge use `catsco/deepseek-flash` (`temperature=0`, `seed=0`, `reasoning_effort=low`, `reader_max_tokens=4096`, `judge_max_tokens=2048`); 20% cross-family re-judge uses `zai/glm-5.4`.
4. **Identical Judge Prompt:** Uses the exact verbatim `JUDGE_SYSTEM` (`sha256: 7f3f6a05ecea2b3ef21429ca5525b40d7aabfd027d369deb6c4d3ceac006663f`) from `experiments/cleaning-ablation/`.
5. **Clean Held-Out Split:** `conversation_id` `1..10` (200 probes) is the development set; `conversation_id` `11..20` (200 probes) is the untouched held-out confirmation set, executed **at most once** and **only if all four pre-registered dev gates pass**.

## Pre-Registered Dev → Confirm Gates (`conv 1..10`)
Proceed to one-pass confirmation on `conv 11..20` **if and only if ALL four conditions hold**:
1. **Overall paired gain:** `SMASH - A0` net $\ge +35$ passed probes on `conv 1..10`, two-sided exact McNemar $p < 10^{-5}$ (`catsco/deepseek-flash` judge).
2. **Cross-family re-judge agreement:** `zai/glm-5.4` 20% re-judge (`conv 1..2`) shows `SMASH - A0` paired net $> 0$.
3. **Abstention guardrail (resolving `rdpack`'s `-3` stop):** `abstention` category `SMASH - A0` $\ge -2$ probes.
4. **Per-category non-regression:** Every one of the 10 BEAM categories satisfies `SMASH - A0` $\ge -2$ probes.
