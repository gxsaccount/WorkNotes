#!/bin/bash
# Week 3 attention comparison. Usage on the GPU box: bash scripts/run_week3.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week3
.venv/bin/python scripts/attention_bench.py --out out/week3/attention.json > out/week3/attention.md 2> out/week3/attention.err
rc=$?
echo "$(date +%T) attention_bench exit $rc" >> out/week3/progress.log
exit $rc
