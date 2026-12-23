#!/bin/bash
# Week 13 context parallelism and newer pipeline schedules. Runs on the CPU: bash scripts/run_week13.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week13
.venv/bin/python scripts/context_bench.py --out out/week13/context.json > out/week13/context.md 2> out/week13/context.err
rc=$?
echo "$(date +%T) context_bench exit $rc" >> out/week13/progress.log
exit $rc
