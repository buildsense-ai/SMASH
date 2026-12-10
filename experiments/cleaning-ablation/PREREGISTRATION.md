# Cleaning-Layer Ablation Pilot (BEAM-100K, `SourceMemoryProjection` E → M)

**Status:** Pre-registered pilot (frozen before any paid model call).

## Research Question
Does the internal service's `SourceMemoryProjection` (`memory_projection_v1`: Author + independent Verifier + `server_turn_omission_v1` + optional Result-Synthesis Delta `delta_relations`) improve downstream performance over lossless raw-turn `M`-layer hybrid retrieval on an external, third-party long-conversation benchmark (`Mohammadta/BEAM`, `100K` split)?

## Models & Budget (Strict Constraints)
- **LLM models (NO GPT models):**
  - Primary (Author, Verifier, Reader, Primary Judge): `catsco/deepseek-flash` (`temperature=0`, `seed=0`, `reasoning_effort=low`).
  - Cross-family re-judge (20% stratified sample): `zai/glm-5.4` (`temperature=0`, `seed=0`, `reasoning_effort=low`).
- **Dense embedding lane:** `openai/text-embedding-3-small` (identical across all arms).
- **Budget:** Hard cap **`$3.00`** (Stage 1 cap **`$2.10`**, starting with a **`$0.10`** 1-conversation price probe on conv `1`).

## Dataset & Frozen Split
- Source: Hugging Face `Mohammadta/BEAM`, `100K` split (20 conversations × 20 probes = 400 probes).
- **Pilot set (10 conversations, 200 probes):** `conversation_id` `1..10` (5 lowest odd + 5 lowest even).
- **Held-out confirm set (10 conversations, 200 probes):** `conversation_id` `11..20` (untouched during pilot).
- **Category groupings:**
  - **Target set T (n=60):** `contradiction_resolution`, `knowledge_update`, `abstention`.
  - **Harm-control set H (n=80):** `information_extraction`, `temporal_reasoning`, `event_ordering`, `multi_session_reasoning`.
  - **Secondary set S (n=60, reported only):** `instruction_following`, `preference_following`, `summarization`.

## Arms (All 16,384 UTF-8 Byte Pack, Chronological Turn Order)
- **A0 (Raw Baseline):** Lossless raw-turn BM25 + `text-embedding-3-small` RRF (`k=40`), ±1 neighbour expansion, chronological pack.
- **A1 (Projection):** Accepted `memory_projection_v1` nodes (8 turn-pairs per cut, `turn_context`, `server_turn_omission_v1`, pinned internal service `d08346d7`) as BM25+dense index + 1-line label `[note from chats ...; conditions: ...]`, expanded to **verbatim mapped source turns** via `source_ref`s; remaining bytes filled by A0 ranking.
- **A3 (`$0` Write, Selection-only Control):** Exact turns selected by A1 delivered as raw turns only (labels stripped, freed bytes filled by A0 ranking). Separates routing gain from cleaned-text gain.
- **A2 (Gated Stage 2, Projection + Delta):** A1 + Result-Synthesis Delta (`delta_relations`: `contradicts`/`qualifies` partner expansion, **annotated only, not resolved**).

## Frozen Query-Agnostic Goal (Zero Leakage)
`"Retain durable facts the user states about themselves, their project, plans, dates, preferences, constraints, decisions and later changes to any of them."`

## Pre-Registered Gates
1. **Price probe (conv `1`):** If Stage-1 write cost exceeds `$0.12`/conv, cut pilot to 8 convs (`1..8`) before reading outputs.
2. **Write-health (`$0`, before reader):**
   - W-a: Verifier accept rate ≥ 70% of cuts.
   - W-b: Gold-chat node coverage ≥ 80% on T∪H (KILL if < 60%).
3. **Stage-1 → Stage-2 gate:** Proceed to A2 only if A1 vs A0 is ≥ −2/80 net on H AND ≥ 0/60 net on T. If A1 loses ≥ 5/80 net on H → KILL.
4. **Final GO / KILL:**
   - **GO:** best of {A1, A2} vs A0 is ≥ +5/60 net on T (≥ 2:1 discordant ratio), ≥ −2/80 net on H, `$0` window-recall agrees on T, and 20% `zai/glm-5.4` re-judge agrees in sign.
   - **KILL:** both ≤ +2/60 on T, or ≥ 5 net loss on H, or W-a/W-b fails.
