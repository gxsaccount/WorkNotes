#!/bin/bash
# Week 1 benchmarks. Usage on the GPU box: bash scripts/run_week1.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week1
for cfg in "fp32:" "tf32:--tf32" "accum2:--tf32 --grad_accum 2" "accum4:--tf32 --grad_accum 4" "accum8:--tf32 --grad_accum 8"; do
  name=${cfg%%:*}
  .venv/bin/python scripts/benchmark.py ${cfg#*:} --out "out/week1/$name.json" > "out/week1/$name.log" 2>&1
  rc=$?
  echo "$(date +%T) $name exit $rc" >> out/week1/progress.log
done
