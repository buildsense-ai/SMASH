# Zero-Tuning Held-Out Ticket-DAG Edge Authoring (`heldout-nl-authoring`)

Protocol & failure modes: `FAILURE-MODES.md` (all-40 primary endpoint; note that protocol and artifacts were committed together in `9826db8`).
Artifact: `analysis_heldout_nl_authoring.json`, `authored_edges_pt40.json`, `per_prompt_pt40.jsonl`.

## Motivation & Protocol

Tests the **exact byte-identical frozen** `AUTHOR_SYSTEM` (`sha256: 14e9a3775670...`) and `VERIFIER_SYSTEM` (`sha256: 637e6809af06...`) prompts from `edge-authoring-e2e/common_v9.py` — **with zero prompt edits** — on the separate 40-case engineering-ticket DAG fixture (`phase-transition/fixture_cases.json`, 67–98 nodes/case, 91 gold disclosure edges across F1–F4 + 8 zero-disclosure-edge F5 negative-control cases). Note that prerequisites in this fixture carry explicit ticket-ID cross-references (e.g., `PLAT-1605` / `INFRA-3974`), so high `requires` recall here does not mean implicit prerequisites (`s48`, 0.194) are solved.

- Model: `deepseek/deepseek-flash`, `T=0`, `seed=0`, JSON mode, dedicated proxy port `3497` (`work/ledger.jsonl`).
- Total spend: **$0.1021** (`$0.0776` authoring + `$0.0245` 40-case 8 kB E2E), `0` Gemini rows, `0` non-200 rows, `0` non-verbatim quotes.

## Stage 1 — Zero-Tuning Edge Authoring Quality (40 Held-Out NL DAGs, 91 Gold Disclosure Edges)

| Arm | Strict Micro P | Strict Micro R | Strict Micro F1 | Edges |
|---|---:|---:|---:|---:|
| `author_only` | 0.1394 | 0.9451 | 0.2429 | 617 |
| **`author+verifier` (frozen v2)** | **0.4938** | **0.8681** | **0.6295** | **160** |

Per-kind (`author+verifier`, strict):
- **`requires` (60 gold):** TP 59 / FP 16 / FN 1 → **P 0.7867 / R 0.9833 / F1 0.8741**
- **`supplements` (8 gold):** TP 5 / FP 3 / FN 3 → **P 0.6250 / R 0.6250 / F1 0.6250**
- **`corrects` (23 gold):** TP 15 / FP 62 / FN 8 → **P 0.1948 / R 0.6522 / F1 0.3000**
- **F5 negative control (8 cases, 0 gold disclosure edges):** 20 false-positive edges across 3/8 cases (0 FP in 5/8 cases).

## Stage 2 — Downstream 8 kB Go `applicability/2` Task Accuracy (`deepseek/deepseek-flash`, Deterministic JSON Grader)

| Arm (8 kB) | All 40 | Unsafe (All 40) | F1–F4 (32 disclosure DAGs) | Unsafe (F1–F4) | F5 (8 echo ctrl) |
|---|---:|---:|---:|---:|---:|
| `flat_bm25` (frozen) | 29/40 (72.5%) | 9 | 22/32 (68.8%) | 8 | 7/8 |
| `gated_raw` (frozen) | 33/40 (82.5%) | 6 | 27/32 (84.4%) | 4 | 6/8 |
| **`closure_app2_authored` (0 oracle disclosure edges)** | **34/40 (85.0%)** | **6** | **31/32 (96.9%)** | **1** | **3/8** |
| `closure_app2_hardened` (oracle, frozen) | 39/40 (97.5%) | 0 | 31/32 (96.9%) | 0 | 8/8 |

Exact two-sided McNemar:
- **Primary all-40 suite:** `closure_app2_authored` reaches `34/40 (85.0%)` with `6` unsafe actions — not significantly different from `flat_bm25` (`29/40`, 9 unsafe, `p=0.267`) or `gated_raw` (`33/40`, 6 unsafe, `p=1.0`), and significantly less safe than oracle `closure_app2_hardened` (`39/40`, 0 unsafe; accuracy `p=0.125`, unsafe `p=0.031`).
- **Post-hoc F1–F4 / F5 breakdown:** On the 32 disclosure-edge DAGs (F1–F4), `closure_app2_authored` reaches `31/32` with `1` unsafe (vs oracle `31/32`, `0` unsafe; vs `flat_bm25` `22/32`, `+9/-0`, `p=0.0039`, unsafe `0/7`, `p=0.0156`; vs `gated_raw` `27/32`, `+4/-0`, `p=0.125`), while false-positive `corrects` edges degrade F5 echo controls (`3/8` vs `8/8`), canceling the net gain over row-gated retrieval on the full 40-case benchmark.
