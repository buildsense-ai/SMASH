#!/bin/sh
# Task 2: wait for the exact answer model, answer all 1,986 (<=5 workers, 3 attempts each), F1-grade, analyse.
cd "$(dirname "$0")"
until python3 quota_gate.py opencode-go/deepseek-v4.1-flash; do sleep 1200; done
./run.sh answer --workers 5
./run.sh grade
python3 analyze_flat_rag.py
echo TASK2-DONE
