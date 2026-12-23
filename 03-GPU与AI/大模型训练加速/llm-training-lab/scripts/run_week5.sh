#!/bin/bash
# Week 5 activation memory and recomputation. Usage on the GPU box: bash scripts/run_week5.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week5
.venv/bin/python scripts/activation_bench.py --out out/week5/activation.json > out/week5/activation.md 2> out/week5/activation.err
rc=$?
echo "$(date +%T) activation_bench exit $rc" >> out/week5/progress.log
exit $rc
