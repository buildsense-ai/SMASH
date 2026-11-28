# Blinded 60-item answer audit (ICML P1-2b)

Pre-registered in `FAILURE-MODES-ICML-P0P1.md` (Package 4). `build_audit.py` (seed 20261123) froze
40 held-out LongMemEval items (Dual / topic_wiki / Branch-only / Diary-only × KU / TR / MS / Abs) and
20 actualrag20-gold-strict items (5 per 2×2 cell, m1). No human labels ship with this directory.

## For a human rater

Do **not** open `unblind-key.json` or `analysis_judge_calibration_60.json` before you finish.

1. Open `grade.html` in any browser. It works offline from `file://`, and work autosaves in the browser.
   Keys: `Y`/`N` correct/incorrect, `J`/`K` next/previous.
   (Terminal alternative: `python3 score_human.py grade --rater NAME`.)
2. Enter your name, score all 60 items, and click **Export human-scores.json**.
3. Compute agreement with the qwen4-max reference:
   `python3 score_human.py kappa human-scores.json --out human-agreement.json`

## Second LLM judge (done)

`judge_calibration.py run|analyze` → `analysis_judge_calibration_60.json`:
`claude/claude-sonnet-5-5` (the pre-registered model, 3 passes, majority) vs qwen4-max. The judges
use the same prompts: upstream `get_anscheck_prompt` and the unmodified `llm-judge.mjs`. Raw outputs
are in `work/judge2/` and calls are in `work/ledger.jsonl`. Its kappa path was checked through
`score_human.py`, labelled `rater_kind: llm (NOT HUMAN)`.
