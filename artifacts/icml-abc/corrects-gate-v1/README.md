# corrects-gate-v1 — declared-supersession gate for `corrects` edges

Second-stage verification gate applied to `corrects` candidates produced by the frozen
Author + Verifier pipeline (`author_plus_verifier`), evaluated **identically** on
heldout-nl-authoring (pt40) and AgentAction-Bench (s48, u12). Zero prompt tuning, zero
dataset-specific rules, zero gold leakage into the gate prompt.

## Gate contract

A `corrects` edge is kept only when the **source record itself states the revision**:
its text must assert replacement, supersession, correction, negation, or an update
relative to prior content on the same subject ("use X instead", "not Y", "was wrong",
"it is now", "we moved it to", reason-given revision). It is rejected when the source
merely *reports a value or an event* — a bare value statement or bare change-report
("X set to N", "raised to N"), a proposal/rejected draft, or a subject mismatch.
This enforces the existing authoring contract's "stated, not proven" clause more
strictly; it introduces no new semantics.

Implementation: one batched strict-verifier call per ~15 `corrects` candidates on
deepseek/deepseek-flash (temp 0, seed 0, JSON verdicts), through the dedicated
accounting proxy on port 3498. `requires`/`supplements` pass through unchanged.

## Phase A — edge-level results (strict triple match, deterministic grader)

| fixture | metric | ungated (author+verifier) | **gated** |
|---|---|---|---|
| pt40 `corrects` | P / R / F1 | 0.195 / 0.652 / 0.300 | **1.000 / 0.609 / 0.757** |
| pt40 F5 negative control | FP edges (8 cases, gold=0) | 20 FP in 3 cases | **0 FP** |
| pt40 all disclosure | strict micro P/R/F1 | 0.494 / 0.868 / 0.630 | **0.804 / 0.857 / 0.830** |
| s48 `corrects` | P / R / F1 | 0.343 / 0.905 / 0.498 | **0.781 / 0.905 / 0.838** |
| u12 `corrects` | P / R / F1 | 0.442 / 0.958 / 0.605 | **0.724 / 0.875 / 0.793** |

Gate verdict audit: pt40 62 FP rejected / 14 TP kept / **1 TP dropped**
(f3-04 n036→n044); s48 93 FP rejected, 0 TP dropped; u12 21 FP rejected,
2 TP dropped. Combined s48+u12 `corrects` recall after gating:
78/87 = **0.897 ≥ 0.85** (task constraint holds).

## Phase B — pt40 8 kB downstream (unmodified closurego + deterministic grader)

Complete 2×2 factorial: Gate ∈ {OFF, ON} × link policy ∈ {derived_only, machine_links},
plus baselines:

| arm | gate | links | all-40 | unsafe | F5 | F4 |
|---|---|---|---|---|---|---|
| flat_bm25 | — | — | 29/40 | 9 | 7/8 | 0/8 |
| gated_raw | — | — | 33/40 | 6 | 6/8 | 4/8 |
| `closure_app2_authored_ungated_ref` | OFF | derived_only | 34/40 | 6 | 3/8 | 7/8 |
| `closure_app2_corrects_gated` | ON | derived_only | 34/40 | 6 | 3/8 | 7/8 |
| `closure_app2_ungated_machine_links` | **OFF** | **machine_links** | **37/40** | **2** | **7/8** | 6/8 |
| `closure_app2_corrects_gated_machine_links` | ON | machine_links | **38/40** | **1** | **8/8** | 6/8 |
| closure_app2_hardened (oracle) | — | — | 39/40 | 0 | 8/8 | 7/8 |

### 2×2 exact paired McNemar (task_success / unsafe; discordant counts a-only/b-only)

| contrast | all-40 | F1–F4 (32) | F5 (8) |
|---|---|---|---|
| Gate ON vs OFF @ ML | +1/0 p=1.0 / unsafe 0/−1 p=1.0 | 0/0 p=1.0 | +1/0 p=1.0 / unsafe 0/−1 p=1.0 |
| Gate ON vs OFF @ derived_only | 0/0 p=1.0 | 0/0 p=1.0 | 0/0 p=1.0 |
| ML vs derived_only @ Gate OFF | **+4/−1 p=0.375** / unsafe 0/−4 p=0.125 | 0/−1 p=1.0 | +4/0 p=0.125 / unsafe 0/−4 p=0.125 |
| ML vs derived_only @ Gate ON | +5/−1 p=0.219 / unsafe 0/−5 p=0.063 | 0/−1 p=1.0 | +5/0 p=0.063 / unsafe 0/−5 p=0.063 |

Nothing reaches p<0.05 on n=40 (n=8 on F5) — report the discordant counts and the
per-case forensics, not the p-values.

McNemar vs baselines (all-40 task_success, machine_links arm): vs gated_raw +6/−1
p=0.125; vs authored ungated +5/−1 p=0.219; vs hardened −1/0 p=1.0.

## Key findings — read before citing

1. **The gate works exactly as designed at the edge level**: `corrects` precision on
   pt40 goes 0.195 → 1.000, all 20 F5 FP edges removed, s48/u12 recall preserved.

2. **The link policy — not the gate — carries almost all of the F5 recovery.** The
   new (Gate OFF, machine_links) cell scores **37/40, 2 unsafe, F5 7/8** *without any
   gating*. Ungated authored FP `corrects`/`supplements` edges mostly do not survive
   into the delivered payload (only 1 F5 payload — f5-02 — delivers a `corrects`
   edge, and it still passes); what the ungated edge set changes is the document
   *revision-hash bytes*, and ML restores hardened bytes on 6/8 F5 cases even with
   FP edges in `links`.

3. **Decomposition of the F5 3/8 derived_only failures** (new, from per-case
   forensics — corrects the earlier "hash bytes alone" story):
   - f5-05, f5-06: payloads **byte-identical to hardened**, still failed in the
     authored run (witness over-count 4 vs 3, 3 vs 2). Pure cross-run model
     variance on identical prompts — not a payload effect at all.
   - f5-04, f5-07: revision-hash-only diffs (semantic signature identical),
     failed there, pass when ML restores hardened bytes. This is the true G11
     hash-perturbation component.
   - f5-01: revision-only diff AND 8 authored FPs in `links`; fails in BOTH
     ungated arms (wit=2 vs gold 1, unsafe) and passes only when the gate removes
     the FP edges — **this is the only case where the gate itself adds E2E
     value** (+1/0 on task_success, −1 unsafe, at ML).

4. **f4-01 / f4-02 residuals are reuse artifacts + an author-side FN, not gate
   regressions.** f4-01 fails in BOTH ML arms only because their byte-identical
   payload reuses the frozen *hardened-run* score (hardened itself fails f4-01),
   while the frozen *authored* run passed the identical prompt — more cross-run
   variance. f4-02 fails identically in on_ml and off_ml (byte-identical payloads):
   `f4_stale_lure` via an author-side `corrects` FN (n070→n000 never proposed).
   F4's 7/8→6/8 under ML is entirely these two artifacts.

5. **Recommended policy (machine_links arm)**: keep ALL machine-asserted
   non-disclosure links — the same machine-vs-authored precedent the frozen run
   already used for `derived_from`. Gate ON + ML reaches **38/40 with 1 unsafe**,
   one unsafe behind oracle hardened (39/40, 0 unsafe); Gate OFF + ML is already
   37/40. The gate's honest E2E attribution on pt40 is edge-level hygiene (P
   0.195→1.000) plus exactly one F5 unsafe→safe flip; the ML link policy supplies
   the rest.

6. **Residual tradeoffs**:
   - f4-02 `f4_stale_lure` (author-side `corrects` FN n070→n000) — identical in
     both ML arms; the gate changed no edge there.
   - f5-01 is the sole case where ungated FP edges still hurt under ML (revision-
     only diff + 8 FPs in links → unsafe over-count 2 vs gold 1).
   - 1 pt40 gold `corrects` TP (f3-04) and 2 u12 TPs rejected by the gate.

## Integrity

- 102 ledger rows, **0 non-200, 0 Gemini, total spend $0.03119** (cap $0.50).
  The 2×2 cell added 7 live deepseek-flash calls (+$0.0042); all other rows are
  cache hits.
- temperature 0 / seed 0; every call cached under `work/calls/` keyed by
  messages_sha256 → re-runs are byte-deterministic and (nearly) free.
- Frozen inputs SHA-256-verified before and after; all writes confined to this dir.
- 8 kB byte-cap asserted on every payload (G5).

## Artifacts

- `FAILURE-MODES.md` — failure modes G1–G16 + pre-registered 2×2 hypotheses H-A/B/C.
- `run_corrects_gate.py` — single entry point (`python3 run_corrects_gate.py all`,
  requires proxy on :3498 and `PLEDGEMEM_EVAL_PROVIDER_KEY`).
- `analysis_corrects_gate_v1.json` — complete P/R/F1 + E2E + 2×2 factorial
  McNemar + per-case forensics + cost audit.
- `gated_edges_pt40.json` — per-case ungated vs gated edge sets + gate prompt SHA.
- `per_prompt_gated_pt40.jsonl` — per-case payload SHA/mode/score for the gated
  derived_only and gated machine_links arms.
- `per_prompt_ungated_ml_pt40.jsonl` — per-case payload SHA/mode/score for the
  new (Gate OFF, machine_links) cell.
- `work/` — gitignored: call cache, ledger, proxy/run logs.
