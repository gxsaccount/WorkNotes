#!/bin/bash
# Week 14 mixture of experts and expert parallel. Runs on the A100: bash scripts/run_week14.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week14
.venv/bin/python scripts/moe_bench.py --out out/week14/moe.json > out/week14/moe.md 2> out/week14/moe.err
rc=$?
echo "$(date +%T) moe_bench exit $rc" >> out/week14/progress.log
exit $rc
