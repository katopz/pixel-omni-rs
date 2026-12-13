#!/bin/sh
# The optimization-pass A/B record (commit 282fb13): HEAD vs base, native vs
# Accelerate, three interleaved reps — the second-box (bmo) replication of the
# m3 cell recorded in the commit message.
#
# Arms carry their own binary: POM_BASE_BIN (pre-pass, e075ea7) and
# POM_NEW_BIN (post-pass, 282fb13). Everything else is identical: THREADS=2
# (the upstream benchmark posture), default demo seed 42, BENCH_ROUNDS=1 per
# rep (medians come across reps, like the demo lane).
#
# Two CSVs land beside the log:
#   opt_ab_bench.csv  arm,backend,rep,corpus,lane,pixel_bps,bpe_bps,speedup
#   opt_ab_demo.csv   arm,backend,rep,real_s,user_s,sys_s,loop_s,holdout,same_as_r1
#
# `same_as_r1` is the determinism check: the held-out COUNTS line must be
# byte-identical across reps of one arm (same seed, same binary, same
# backend). Stdout is deliberately NOT compared whole — it carries
# training_seconds timing digits, which differ every rep by construction.
#
# Usage: bench/opt_ab.sh <out-dir>   (binaries via env; default = the
# script's own directory, so a shipped copy finds its bins beside it)
set -eu
script_dir=$(cd "$(dirname "$0")" && pwd)
out="${1:-.}"
mkdir -p "$out"
bench_csv="$out/opt_ab_bench.csv"
demo_csv="$out/opt_ab_demo.csv"
log="$out/opt_ab.log"

base_bin="${POM_BASE_BIN:-$script_dir/pixel-omni-base}"
new_bin="${POM_NEW_BIN:-$script_dir/pixel-omni-new}"
[ -x "$base_bin" ] || { echo "missing base bin: $base_bin" >&2; exit 2; }
[ -x "$new_bin" ] || { echo "missing new bin: $new_bin" >&2; exit 2; }

echo "# pixel-omni-rs opt-pass A/B — base $(shasum -a 256 "$base_bin" | cut -c1-12), new $(shasum -a 256 "$new_bin" | cut -c1-12)" | tee "$log"
if [ -x "$HOME/git/riir-reflex/scripts/bench_preflight.sh" ]; then
  sh "$HOME/git/riir-reflex/scripts/bench_preflight.sh" 2>&1 | grep -E "PROVENANCE|REFUSE" | tee -a "$log" || true
else
  echo "PROVENANCE: bench_preflight unavailable on this box" | tee -a "$log"
fi
echo "THREADS=2, BENCH_ROUNDS=1, reps=3, seed 42 (demo default)" | tee -a "$log"

printf 'arm,backend,rep,corpus,lane,pixel_bps,bpe_bps,speedup\n' > "$bench_csv"
printf 'arm,backend,rep,real_s,user_s,sys_s,loop_s,holdout,same_as_r1\n' > "$demo_csv"

run_arm() {
  arm="$1" backend="$2" rep="$3"
  bin="$base_bin"; [ "$arm" = "new" ] && bin="$new_bin"
  env_prefix=""
  backend_env=""
  [ "$backend" = "accelerate" ] && backend_env="PIXEL_GEMM=accelerate"

  # bench: one BENCH_ROUNDS=1 invocation; two corpora x three lanes each
  # (first block = python, second = ja_en, per bench.rs's corpora order).
  # Row shape: `pack <pixel> <N> B/s <bpe> <M> B/s speedup <K>x pixel wins n/n`
  #          $1      $2    $3        $4   $5    $6     $7   $8       $9
  env THREADS=2 $backend_env BENCH_ROUNDS=1 "$bin" bench | awk '
    /^pack / { block++ }
    /^(pack|score|train) / {
      co = (block <= 1) ? "python" : "ja_en"
      speedup = $9; sub(/x$/, "", speedup)
      printf "%s,%s,%s,%s,%s,%s,%s,%s\n", arm, be, rep, co, $1, $3, $6, speedup
    }
  ' arm="$arm" be="$backend" rep="$rep" >> "$bench_csv"

  # bench: rows carry the corpus; verify six rows landed for this arm-rep
  # (two corpora x three lanes) — a short parse is a loud failure, not a
  # silent partial record.
  rows=$(tail -n 6 "$bench_csv" | grep -c "^$arm,$backend,$rep,")
  [ "$rows" = "6" ] || { echo "bench parse short: $rows/6 rows for $arm/$backend/$rep" >&2; exit 3; }

  # demo: whole-process real/user/sys + the stdout loop seconds + held-out line
  stdout_file="$out/.stdout-$arm-$backend-$rep"
  t_file="$out/.time-$arm-$backend-$rep"
  env THREADS=2 $backend_env /usr/bin/time -l "$bin" demo --output "$out/.ckpt-$arm-$backend-$rep" \
    > "$stdout_file" 2> "$t_file"
  loop_s=$(sed -n 's/^training_seconds //p' "$stdout_file")
  # the held-out line is a dict with commas — flatten to `k a/b; ...` so the
  # CSV row keeps its column count
  holdout=$(sed -n 's/^held out //p' "$stdout_file" | sed -E "s/[{}']//g; s/: \[([0-9]+), ([0-9]+)\]/ \1\/\2/g; s/, /; /g")
  rm -rf "$out/.ckpt-$arm-$backend-$rep" "$stdout_file"
  # /usr/bin/time -l writes ONE summary line to stderr:
  #   `1.01 real 0.00 user 0.00 sys` — fields $1/$3/$5.
  real_s=$(awk '/ real / {print $1; exit}' "$t_file")
  user_s=$(awk '/ real / {print $3; exit}' "$t_file")
  sys_s=$(awk '/ real / {print $5; exit}' "$t_file")
  rm -f "$t_file"

  if [ -z "$loop_s" ] || [ -z "$holdout" ] || [ -z "$real_s" ]; then
    echo "demo parse short for $arm/$backend/$rep (loop/holdout/real missing)" >&2; exit 3
  fi

  # determinism check: the held-out line vs rep 1 of the same arm
  r1_file="$out/.holdout-$arm-$backend-r1"
  if [ "$rep" = "1" ]; then
    printf '%s' "$holdout" > "$r1_file"
    same="r1"
  else
    if [ "$(cat "$r1_file")" = "$holdout" ]; then same="SAME"; else same="DIFFERS"; fi
  fi
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$arm" "$backend" "$rep" "$real_s" "$user_s" "$sys_s" "$loop_s" "$holdout" "$same" >> "$demo_csv"
  printf '%s %s %s: real %s loop %s held-out same_as_r1=%s\n' "$arm" "$backend" "$rep" "$real_s" "$loop_s" "$same" | tee -a "$log"
}

for rep in 1 2 3; do
  for arm in base new; do
    for backend in native accelerate; do
      run_arm "$arm" "$backend" "$rep"
    done
  done
done

rm -f "$out"/.holdout-*
echo "DONE" | tee -a "$log"
