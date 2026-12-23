#!/bin/bash
# Week 10 DDP and gradient buckets. Runs on the CPU: bash scripts/run_week10.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week10
.venv/bin/python scripts/ddp_bench.py --out out/week10/ddp.json > out/week10/ddp.md 2> out/week10/ddp.err
rc=$?
echo "$(date +%T) ddp_bench exit $rc" >> out/week10/progress.log
exit $rc
