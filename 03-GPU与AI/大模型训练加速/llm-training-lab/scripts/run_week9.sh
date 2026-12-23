#!/bin/bash
# Week 9 collectives and communication model. Runs on the CPU: bash scripts/run_week9.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week9
.venv/bin/python scripts/collectives_bench.py --out out/week9/collectives.json > out/week9/collectives.md 2> out/week9/collectives.err
rc=$?
echo "$(date +%T) collectives_bench exit $rc" >> out/week9/progress.log
exit $rc
