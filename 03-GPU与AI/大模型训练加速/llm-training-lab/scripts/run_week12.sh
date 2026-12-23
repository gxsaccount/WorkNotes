#!/bin/bash
# Week 12 tensor and pipeline parallel. Runs on the CPU: bash scripts/run_week12.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week12
.venv/bin/python scripts/parallel_bench.py --out out/week12/parallel.json > out/week12/parallel.md 2> out/week12/parallel.err
rc=$?
echo "$(date +%T) parallel_bench exit $rc" >> out/week12/progress.log
exit $rc
