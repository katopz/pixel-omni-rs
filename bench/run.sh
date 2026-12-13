#!/bin/sh
# Head-to-head wall-clock on ONE box: this port (Rust) vs upstream PixelOmni
# (PyTorch CPU), upstream benchmarks/throughput.py run UNMODIFIED. The port's
# src/bench.rs already ports its methodology (paired alternating rounds,
# medians, 2 threads, identical corpora — the python corpus is the same
# byte-identical tests/test_omni.py; the ja_en generator matches too).
#
# Lanes compared (same semantics):
#   pack        source packing only            (py "pack")
#   score       forward+loss, prepacked tensors (py "cached_score")
#   train       one AdamW update               (py "train" — includes the
#               conversion step on the PyTorch side, so Py is slightly
#               conservative there)
#
# Arms: rust portable (hand-written NEON kernels), rust accelerate
# (PIXEL_GEMM=accelerate, macOS — Accelerate cblas_sgemm), pytorch cpu.
#
# Usage: bench/run.sh [RUNS] [ROUNDS]   (defaults: 3 runs per arm, 11 rounds)
# Everything lands under .raw/ (gitignored); the final table on stdout.
set -eu
cd "$(dirname "$0")/.."

PIN=1225dbc46c7eac3d90ff350068cb09e8925e528c
RUNS="${1:-3}"
ROUNDS="${2:-11}"
OUT=.raw/head2head
mkdir -p "$OUT"

# upstream at the pinned commit
if [ ! -d .raw/PixelOmni ]; then
  git clone --quiet https://github.com/Summer110622/PixelOmni .raw/PixelOmni
fi
git -C .raw/PixelOmni checkout --quiet "$PIN"

# python env (torch + the upstream bench's imports)
if [ ! -x .raw/bench-venv/bin/python ]; then
  uv venv .raw/bench-venv --python 3.12
fi
uv pip install -q --python .raw/bench-venv/bin/python torch numpy safetensors transformers tokenizers pillow

cargo build --release

if [ "${WALL:-0}" = "1" ]; then
  # wall-clock mode: whole-run seconds per arm (bench/time_one.sh), the
  # pixel-rs methodology (total time for the full run incl. every lane).
  csv="${WALL_CSV:-bench/results.csv}"
  echo "arm,round,real,user,sys" > "$csv"
  i=1
  while [ "$i" -le "$RUNS" ]; do
    for arm in pytorch rust_neon rust_accelerate; do
      row=$(bench/time_one.sh "$arm" 2>/dev/null | grep ' real ' | \
            awk -v arm="$arm" -v r="$i" \
            '{printf "%s,%s,%.2f,%.2f,%.2f\n", arm, r, $1, $3, $5}')
      echo "$row" >> "$csv"
    done
    echo "round $i/$RUNS done"
    i=$((i + 1))
  done
  python3 bench/chart.py "$csv" bench/ \
    "Apple M3 Max, macOS 27.2.1, AC, 2 threads, medians of $RUNS interleaved rounds"
  echo "csv: $csv"
  exit 0
fi

i=1
while [ "$i" -le "$RUNS" ]; do
  # rotate pytorch / portable / accelerate so box-state drift hits all arms equally
  PYTHONPATH="$PWD/.raw/PixelOmni" .raw/bench-venv/bin/python \
    .raw/PixelOmni/benchmarks/throughput.py --rounds "$ROUNDS" --threads 2 \
    --output "$OUT/py_$i.json" > "$OUT/py_$i.log" 2>&1
  THREADS=2 BENCH_ROUNDS="$ROUNDS" target/release/pixel-omni bench \
    > "$OUT/port_$i.log" 2>&1
  if [ "$(uname -s)" = "Darwin" ]; then
    PIXEL_GEMM=accelerate THREADS=2 BENCH_ROUNDS="$ROUNDS" target/release/pixel-omni bench \
      > "$OUT/accel_$i.log" 2>&1
  fi
  echo "run $i/$RUNS done"
  i=$((i + 1))
done

python3 bench/summarize.py "$OUT"
