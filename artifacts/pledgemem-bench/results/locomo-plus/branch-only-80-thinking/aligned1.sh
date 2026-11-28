#!/bin/sh
# Aligned Task 1: Branch-only, deepseek/deepseek-flash at reasoning_effort low (= frozen runs), 8 cases; uniform retry; qwen4-max.
cd "$(dirname "$0")"
for round in 1 2 3; do
  ./run.sh pledgemem_branch_only heldout-ids.json 8
  ROUND=$round python3 -c "
import json,os,pathlib
for i in json.load(open('heldout-ids.json')):
    p=pathlib.Path(f'predictions/plus-{i}-pledgemem_branch_only.json')
    if p.exists() and json.loads(p.read_text())['status']!='answered': print('retry',p.name,flush=True); p.rename(p.with_name(p.name+'.attempt'+os.environ['ROUND']))"
done
export PATH="$HOME/.local/share/mise/installs/node/latest/bin:$PATH" LAB_JUDGE_WORKERS=4
for round in $(seq 1 10); do
  python3 -u lab/locomo_ds_grade.py . --judge-model openrouter/qwen/qwen4-max --output grades-qwen4max > grade-round.log 2>&1
  n=$(python3 -c "import json,glob;print(sum('verdict' in json.load(open(f)) for f in glob.glob('grades-qwen4max/plus-*.json')))")
  echo "grade round $round graded=$n"; [ "$n" -ge 80 ] && break; sleep 30
done
echo ALIGNED1-DONE
