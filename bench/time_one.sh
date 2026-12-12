#!/bin/sh
# One wall-clock/CPU cell of an arm: total time of the full bench run
# (both corpora, pack + score + train) under /usr/bin/time -l. The caller
# captures the whole output; the time line ("  N.NN real  N.NN user  N.NN sys")
# is the row — bench/run.sh's wall mode greps it into the results csv.
# argv[1] = arm name: pytorch | rust_neon | rust_accelerate
set -eu
cd "$(dirname "$0")/.."
arm="$1"
if [ "$arm" = "pytorch" ]; then
  exec /usr/bin/time -l env PYTHONPATH="$PWD/.raw/PixelOmni" \
    .raw/bench-venv/bin/python .raw/PixelOmni/benchmarks/throughput.py \
    --rounds 11 --threads 2 --output .raw/head2head/wall_py.json 2>&1
else
  gemm=""
  [ "$arm" = "rust_accelerate" ] && gemm="PIXEL_GEMM=accelerate"
  exec /usr/bin/time -l env $gemm THREADS=2 BENCH_ROUNDS=11 \
    target/release/pixel-omni bench 2>&1
fi
