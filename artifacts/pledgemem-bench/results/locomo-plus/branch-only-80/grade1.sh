#!/bin/sh
# Resume qwen4-max grading gently; back off on the shared OpenRouter in-flight cap (HTTP 402).
cd "$(dirname "$0")"
export PATH="$HOME/.local/share/mise/installs/node/latest/bin:$PATH" LAB_JUDGE_WORKERS=3
for round in $(seq 1 20); do
  python3 -u lab/locomo_ds_grade.py . --extra-predictions frozen-predictions --judge-model openrouter/qwen/qwen4-max --output grades-qwen4max > grade-round.log 2>&1
  n=$(python3 -c "import json,glob;print(sum('verdict' in json.load(open(f)) for f in glob.glob('grades-qwen4max/plus-*.json')))")
  echo "round $round graded=$n errors=$(rg -c 'Error' grade-round.log || echo 0)"
  [ "$n" -ge 320 ] && break
  sleep 60
done
echo GRADE1-DONE
