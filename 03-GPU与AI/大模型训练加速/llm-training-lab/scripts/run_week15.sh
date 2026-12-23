#!/bin/bash
# Week 15 overlapping communication with computation. Runs on the A100: bash scripts/run_week15.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week15
.venv/bin/python scripts/overlap_bench.py --out out/week15/overlap.json > out/week15/overlap.md 2> out/week15/overlap.err
rc=$?
echo "$(date +%T) overlap_bench exit $rc" >> out/week15/progress.log
exit $rc
