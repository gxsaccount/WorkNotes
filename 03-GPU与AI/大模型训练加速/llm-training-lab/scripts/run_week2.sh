#!/bin/bash
# Week 2 roofline. Usage on the GPU box: bash scripts/run_week2.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week2
.venv/bin/python scripts/roofline.py --out out/week2/roofline.json > out/week2/roofline.md 2> out/week2/roofline.err
rc=$?
echo "$(date +%T) roofline exit $rc" >> out/week2/progress.log
exit $rc
