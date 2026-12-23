#!/bin/bash
# Week 17 final project: baseline against each optimisation and all of them together. Usage on the GPU box: bash scripts/run_week17.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week17
.venv/bin/python scripts/project_bench.py --out out/week17/project.json > out/week17/project.md 2> out/week17/project.err
rc=$?
echo "$(date +%T) project_bench exit $rc" >> out/week17/progress.log
exit $rc
