#!/bin/bash
# Week 8 CUDA Graph. Usage on the GPU box: bash scripts/run_week8.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week8
.venv/bin/python scripts/graph_bench.py --out out/week8/graph.json > out/week8/graph.md 2> out/week8/graph.err
rc=$?
echo "$(date +%T) graph_bench exit $rc" >> out/week8/progress.log
exit $rc
