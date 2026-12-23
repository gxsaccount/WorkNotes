#!/bin/bash
# Week 7 low-precision training and float8 emulation. Usage on the GPU box: bash scripts/run_week7.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week7
.venv/bin/python scripts/precision_bench.py --out out/week7/precision.json > out/week7/precision.md 2> out/week7/precision.err
rc=$?
echo "$(date +%T) precision_bench exit $rc" >> out/week7/progress.log
exit $rc
