#!/bin/bash
# Week 4 diagnosis. Usage on the GPU box: bash scripts/run_week4.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p out/week4
.venv/bin/python scripts/diagnose.py --out out/week4/diagnosis.json > out/week4/diagnosis.md 2> out/week4/diagnosis.err
rc=$?
echo "$(date +%T) diagnose exit $rc" >> out/week4/progress.log
[ "$rc" -ne 0 ] && exit "$rc"

# Independent timeline from Nsight Systems. Runs longer than about 20 steps end with
# "Can't find UUID for CUDA device" and an empty trace, so the recording is short.
rm -f out/week4/trace.sqlite out/week4/trace_cuda_gpu_trace.csv
# Memory usage tracking needs a device UUID, which does not exist for a MIG slice; without this option the trace is empty.
nsys profile -t cuda --cuda-memory-usage=false --cuda-graph-trace=node -o out/week4/trace --force-overwrite true \
  .venv/bin/python scripts/diagnose.py --run-steps-only 12 > out/week4/nsys.log 2>&1
rc=$?
echo "$(date +%T) nsys profile exit $rc" >> out/week4/progress.log
[ "$rc" -ne 0 ] && exit "$rc"
nsys stats --report cuda_gpu_trace --format csv --output out/week4/trace out/week4/trace.nsys-rep > out/week4/nsys_stats.log 2>&1
rc=$?
echo "$(date +%T) nsys stats exit $rc" >> out/week4/progress.log
[ "$rc" -ne 0 ] && exit "$rc"
.venv/bin/python scripts/diagnose.py --nsys-csv out/week4/trace_cuda_gpu_trace.csv > out/week4/nsys_busy.json 2> out/week4/nsys_busy.err
rc=$?
echo "$(date +%T) nsys busy share exit $rc" >> out/week4/progress.log
exit "$rc"
