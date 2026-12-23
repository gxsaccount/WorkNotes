#!/bin/bash
# Week 16 scaling, MFU and HFU, checkpoints and failures. Runs on the CPU: bash scripts/run_week16.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week16
.venv/bin/python scripts/scaling_bench.py --out out/week16/scaling.json > out/week16/scaling.md 2> out/week16/scaling.err
rc=$?
echo "$(date +%T) scaling_bench exit $rc" >> out/week16/progress.log
exit $rc
