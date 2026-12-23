#!/bin/bash
# Week 11 ZeRO and FSDP. Runs on the CPU: bash scripts/run_week11.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week11
.venv/bin/python scripts/zero_bench.py --out out/week11/zero.json > out/week11/zero.md 2> out/week11/zero.err
rc=$?
echo "$(date +%T) zero_bench exit $rc" >> out/week11/progress.log
exit $rc
