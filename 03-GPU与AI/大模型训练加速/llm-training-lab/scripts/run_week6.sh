#!/bin/bash
# Week 6 fused AdamW, fused RMSNorm and torch.compile. Usage on the GPU box: bash scripts/run_week6.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week6
.venv/bin/python scripts/fusion_bench.py --out out/week6/fusion.json > out/week6/fusion.md 2> out/week6/fusion.err
rc=$?
echo "$(date +%T) fusion_bench exit $rc" >> out/week6/progress.log
exit $rc
