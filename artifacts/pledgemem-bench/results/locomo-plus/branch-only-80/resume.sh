#!/bin/sh
# Task 1: wait for the exact answer model + judge, predict all 80 (retrying only main-session runtime errors), grade, analyse.
cd "$(dirname "$0")"
until python3 quota_gate.py opencode-go/deepseek-v4.1-flash codex/gpt-6-luna; do sleep 1200; done
for round in 1 2 3; do
  ./run.sh pledgemem_branch_only heldout-ids.json 5
  python3 -c "
import json,pathlib
for i in json.load(open('heldout-ids.json')):
    p=pathlib.Path(f'predictions/plus-{i}-pledgemem_branch_only.json')
    if p.exists() and json.loads(p.read_text())['status']!='answered': print('retry',p.name); p.rename(p.with_suffix(f'.attempt$round'))"
done
export PATH="$HOME/.local/share/mise/installs/node/latest/bin:$PATH"
for round in 1 2 3; do python3 -u lab/locomo_ds_grade.py . --extra-predictions plain-predictions --judge-model codex/gpt-6-luna --output grades; done
python3 analyze_branch_only.py
echo TASK1-DONE
