#!/bin/sh
# Task 1 (substituted stack): predict 80 Branch-only (<=5 cases; retry only main-session failures), then qwen4-max-grade 4 arms.
cd "$(dirname "$0")"
for round in 1 2 3; do
  ./run.sh pledgemem_branch_only heldout-ids.json 5
  python3 -c "
import json,pathlib
for i in json.load(open('heldout-ids.json')):
    p=pathlib.Path(f'predictions/plus-{i}-pledgemem_branch_only.json')
    if p.exists() and json.loads(p.read_text())['status']!='answered': print('retry',p.name,flush=True); p.rename(p.with_name(p.name+'.attempt$round'))"
done
export PATH="$HOME/.local/share/mise/installs/node/latest/bin:$PATH"
for round in 1 2 3; do python3 -u lab/locomo_ds_grade.py . --extra-predictions frozen-predictions --judge-model openrouter/qwen/qwen4-max --output grades-qwen4max; done
echo TASK1-PREDICT-GRADE-DONE
