#!/bin/sh
# One round of the DEMO head-to-head: the 400-step demo training run of each
# arm (pure model work — the upstream benchmark of record, the number their
# committed omni2text.json reports as training_seconds). Rotates
# pytorch / rust NEON / rust accelerate and appends csv rows
# "arm,round,real,user,sys" (py rows carry the script's own
# training_seconds — the training loop only, excluding imports and evals).
# Usage: bench/demo_time.sh <round> [csv]
set -eu
cd "$(dirname "$0")/.."
round="$1"
csv="${2:-bench/demo_results.csv}"

# pytorch: upstream examples/omni_demo.py UNMODIFIED, seed 42, cpu, 2 threads
# (the script itself pins torch.set_num_threads(2))
PYTHONPATH="$PWD/.raw/PixelOmni" .raw/bench-venv/bin/python \
  .raw/PixelOmni/examples/omni_demo.py --output .raw/od-py --seed 42 \
  > /dev/null 2>&1
secs=$(python3 -c "import json;print(json.load(open('.raw/od-py/demo.json'))['training_seconds'])")
printf 'pytorch_demo,%s,%.2f,0.00,0.00\n' "$round" "$secs" >> "$csv"

# rust NEON (default kernels)
/usr/bin/time -l env THREADS=2 ./target/release/pixel-omni demo \
  --output .raw/od-rs > /dev/null 2> .raw/t1 || true
grep ' real ' .raw/t1 | awk -v r="$round" \
  '{printf "rust_demo,%s,%.2f,%.2f,%.2f\n", r, $1, $3, $5}' >> "$csv"

# rust accelerate (macOS)
if [ "$(uname -s)" = "Darwin" ]; then
  /usr/bin/time -l env PIXEL_GEMM=accelerate THREADS=2 ./target/release/pixel-omni demo \
    --output .raw/od-ra > /dev/null 2> .raw/t2 || true
  grep ' real ' .raw/t2 | awk -v r="$round" \
    '{printf "rust_accel_demo,%s,%.2f,%.2f,%.2f\n", r, $1, $3, $5}' >> "$csv"
fi
rm -rf .raw/od-py .raw/od-rs .raw/od-ra .raw/t1 .raw/t2
