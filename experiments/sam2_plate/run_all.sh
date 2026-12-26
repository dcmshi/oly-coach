#!/bin/sh
# Runs every clip/model combination used in the README, one at a time (modest GPU use).
PY=../.venv-sam2/Scripts/python.exe
for job in "snatch3_135 tiny" "tempo_cj1 tiny" "jerk_011804 tiny" "snatch2 base_plus" "snatch3_135 base_plus" "tempo_cj1 base_plus" "jerk_011804 base_plus" "snatch2 small"; do
  set -- $job
  $PY run_sam.py $1 $2 2>/dev/null | tail -1 > out/$1/perf_$2.json
  $PY evaluate.py $1 $2 > out/$1/eval_$2.log 2>&1
  echo "done $job"
done
