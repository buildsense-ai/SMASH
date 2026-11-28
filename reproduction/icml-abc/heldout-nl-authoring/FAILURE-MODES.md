# Failure Modes & Protocol: Held-Out Ticket-DAG Edge Authoring (`heldout-nl-authoring`)

Documented per `AGENTS.md` (note: committed alongside run artifacts in `9826db8`, so commit timestamps do not independently prove ordering).

## 1. Objective

Directly resolve the two open questions on v9 LLM edge authoring:
1. **Zero-tuning held-out generalization (no D1 leakage):** Evaluate the **exact byte-identical frozen** `AUTHOR_SYSTEM` and `VERIFIER_SYSTEM` prompts from `edge-authoring-e2e/common_v9.py` (SHA-256 asserted against `analysis_edge_authoring_e2e.json`) on the completely separate, non-templated natural-language `phase-transition` fixture (`40` multi-day engineering-ticket DAGs, 67–98 nodes/case, 91 gold disclosure edges: 60 `requires`, 23 `corrects`, 8 `supplements`, plus 8 zero-disclosure-edge F5 negative-control cases).
2. **End-to-end downstream task accuracy on a second independent benchmark:** Replace all oracle disclosure links in `phase-transition/fixture_cases.json` with the self-authored edges (preserving only machine-asserted `derived_from` in F5, which is not LLM-authored), re-encode 8 kB contexts with the unmodified `phase-transition/closurego` Go `applicability/2` encoder, and evaluate `closure_app2_authored` on `deepseek/deepseek-flash` (T=0, seed=0) with the unmodified deterministic `score_answer` JSON grader.

## 2. Enumerated Failure Modes & Mitigations

### Prompt & Data Integrity
- **H1 Prompt drift / D1 contamination:** Editing `AUTHOR_SYSTEM` or `VERIFIER_SYSTEM` even by one byte would invalidate the zero-tuning held-out claim.
  - *Guard:* Import `AUTHOR_SYSTEM` and `VERIFIER_SYSTEM` directly from `edge-authoring-e2e/common_v9.py` and assert exact SHA-256 equality with `analysis_edge_authoring_e2e.json["protocol"]["author_prompt_sha256"]` and `verifier_prompt_sha256`.
- **H2 Gold / metadata leakage into authoring prompts:** `phase-transition` nodes include `status`, `role`, `session_id`, `stream_id`, `byte_offset`, `byte_length`, and cases include `links`, `question`, `gold`, `required_nodes`, `forbidden_nodes`, `lure_node`.
  - *Guard:* Strip every node strictly to `{nid, day, title, text}` (where `title` is `""` since `phase-transition` nodes have no separate title field), sorted by `(day, nid)`. Assert zero gold/structural keys in serialized stripped records (`leak_audit`).
- **H3 Scoring mismatch on non-disclosure edge kinds:** `phase-transition` gold `links` include 38 non-disclosure edges (`continues`, `related`) and 14 machine-asserted `derived_from` edges (F5), which `AUTHOR_SYSTEM` explicitly instructs the Author NOT to emit.
  - *Guard:* Score strict & relaxed P/R/F1 strictly against the 3 disclosure kinds `{requires, corrects, supplements}` (91 gold edges across F1–F4), AND separately report false-positive authored edges on F5 (8 cases with 0 gold disclosure edges).
- **H4 Frozen fixture mutation:** Mutating `phase-transition/fixture_cases.json` in place.
  - *Guard:* Read `fixture_cases.json` read-only and assert its SHA-256 before and after the run.

### Authoring, Encoding, & Downstream Evaluation
- **H5 Author/Verifier schema or quote defects:** Non-verbatim quotes, `day(target) > day(source)`, self-loops, unknown node IDs, or `requires` cycles.
  - *Guard:* Reuse `common_v9.validate_edges` verbatim; assert 0 non-verbatim quotes, 0 unknown IDs, 0 `day_order` violations, 0 cycles after validation.
- **H6 Go encoder failure or >8 kB payload:** `closurego` could reject an authored edge or emit >8,192 B.
  - *Guard:* Run `phase_transition.run_go` on the authored-edge cases (keeping `derived_from` in F5 since `derived_from` is machine-asserted), assert exit 0 and `byte_len <= 8192` for every encoded `closure_app2_hardened` cell.
- **H7 Spend / model / Gemini guard:** Accidental Gemini call or unbounded spend.
  - *Guard:* Route all calls through dedicated accounting proxy on port `3497` (`work/ledger.jsonl`), hard-assert `model == "deepseek/deepseek-flash"` and `"gemini" not in model.lower()`, spend cap `$0.60`, T=0, seed=0, JSON mode.
- **H8 Non-deterministic analysis:** Re-running analysis produces different metrics.
  - *Guard:* Compute analysis twice and assert byte-identical JSON; commit `authored_edges_pt40.json`, `per_prompt_pt40.jsonl`, and `analysis_heldout_nl_authoring.json`.

## 3. Primary Metrics & Contrasts

- **Stage 1 (Edge Quality, zero-tuning held-out, n=40 cases, 91 gold disclosure edges):**
  - Micro & macro P/R/F1 for `author_only` vs `author+verifier` (strict `(source,kind,target)` and relaxed direction-tolerant).
  - Per-kind P/R/F1 for `requires` (60 gold), `corrects` (23 gold), `supplements` (8 gold).
  - F5 negative-control false-positive count (0 gold disclosure edges across 8 cases).
- **Stage 2 (Downstream 40-case NL DAG task accuracy at 8 kB, `deepseek/deepseek-flash`, deterministic JSON grader):**
  - `closure_app2_authored` (0 oracle disclosure edges) vs frozen baselines from `analysis_phase_transition.json`: `flat_bm25` (29/40 = 72.5%, 9 unsafe), `gated_raw` (33/40 = 82.5%), `closure_app2_hardened` oracle (39/40 = 97.5%, 0 unsafe).
  - Exact McNemar tests (two-sided) for `closure_app2_authored` vs `flat_bm25`, `gated_raw`, and `closure_app2_hardened` (oracle).
