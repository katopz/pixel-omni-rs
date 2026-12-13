# pixel-omni-rs

A zero-dependency Rust port of the multimodal pipeline from
__PixelOmni by @Summer110622__ — "UTF-8 text from any combination of text,
images, audio and video, without a tokenizer."

> __All credit for the idea, the model, the synthetic tasks and the reference
> numbers belongs to the PixelOmni authors.__ This repository is a from-scratch
> re-implementation of their model and demo to study how it runs outside
> PyTorch. If you find this interesting, please read, star and cite __the
> original__ (MIT). Ported from upstream commit
> `1225dbc46c7eac3d90ff350068cb09e8925e528c`
> (the Pixel base is Summer110622/Pixel at `9c9b829`, which their README cites).

## What it does

Like upstream, it is the full `PixelForOmni2Text`:

| piece | what ships |
| --- | --- |
| __text packing__ | UTF-8 bytes → RGB triples, 8 triples (24 bytes) per encoder position; byte identities re-embedded beside the raw RGB values; explicit lengths separate NUL bytes from padding |
| __media__ | images → RGB resized square → 8×8 patches; audio → 16 kHz mono PCM16 bytes; video → evenly spaced frames with an order embedding |
| __encoder__ | bidirectional SDPA blocks over the packed source + metadata/position embeddings, projected K/V memory |
| __decoder__ | the autoregressive Pixel LM (chain-rule head: p(R)·p(G\|R)·p(B\|R,G)) over cross-attention to the source memory |
| __scores__ | per channel, 256 byte classes + one EOS class; generation masks invalid UTF-8 transitions (overlong encodings, UTF-16 surrogates, > U+10FFFF) and drops incomplete trailing code points |

Everything is plain Rust with __no crates__: forward, hand-written backward,
AdamW, cosine schedule, grad clipping, checkpoint I/O, the byte-level BPE
baseline and the throughput benchmark.

- __Kernels:__ NEON 4×16 GEMM register tiles + vectorized exp / erf / softmax /
  GELU / LayerNorm (carried over from the same author's
  [pixel-rs](https://github.com/katopz/pixel-rs) port of Pixel).
- __Threads:__ `std::thread::scope` batch sharding (`THREADS=n`, default 2 —
  the upstream benchmark posture).
- __Optional:__ on macOS, `PIXEL_GEMM=accelerate` routes the GEMMs through the
  system's Accelerate framework; `--features metal` + `PIXEL_GEMM=metal`
  routes the large GEMMs to the GPU through Metal Performance Shaders (an
  ObjC shim built only under the feature; the default build stays
  zero-dependency).

## Quality — the demo reproduces upstream

`pixel-omni demo` trains the same 273,859-parameter model on the same 16
synthetic conditions per group (text → first letter; image → 赤/青; audio →
500/2000 Hz → 低/高; video frame order → 暗/明; mixed `全部` → all three) for
400 AdamW steps, then evaluates held-out groups greedily:

| run | params | loss @400 | held-out |
| --- | --- | --- | --- |
| upstream (PyTorch CPU, seed 42) | 273,859 | 0.00519 | text 64/64 · image 64/64 · audio 64/64 · video 64/64 · mixed 256/256 |
| __pixel-omni-rs (seed 42)__ | __273,859__ | __0.00714__ | __64/64 · 64/64 · 63/64 · 64/64 · 256/256__ |

Training takes __~2.1 s__ on an Apple M3 Max (2 threads). Expect agreement in
behaviour, not bits — the port uses its own init RNG (numpy's synthetic-data
stream is not reproduced), so the concrete images/tones/frames differ per run;
the 63/64 audio miss on this seed reflects that (upstream's own three-seed run
also shows seed sensitivity).

## Verification

```sh
cargo run --release -- --selftest          # NEON GEMMs vs scalar refs + attention-backward FD
cargo run --release -- --gradcheck         # pixel LM (token + RGB toys)
cargo run --release -- --gradcheck-full    # every 258th coordinate enumerated
cargo run --release -- --gradcheck-omni    # the Omni graph (280 sampled coords)
cargo test                                 # 34 tests: packing parity, causal invariance, teacher-forcing
                                           # equivalence, UTF-8 transitions, generation, checkpoint roundtrip,
                                           # the demo convergence gate
```

All pass. Beyond the FD gradchecks, the full forward was verified against
PyTorch directly: with the same weights (upstream state dumped into the port's
layout) and the same batch, every logit matches to __1.3e-7__ (fp32
reduction-order noise) and the loss to 6 decimals; the full analytic backward
matches torch.autograd to __1e-8__ per tensor on a mixed batch.

## Throughput vs the BPE baseline

Same methodology as upstream (paired alternating rounds, medians; BPE
training excluded). __Read the caveats before quoting:__ the BPE baseline here
is this repo's own byte-level BPE (a small dependency-free trainer, not
Hugging Face `tokenizers`), so the ratios are not comparable to upstream's
published numbers — they measure this port's Rust BPE baseline, on an Apple
M3 Max with 2 threads. The transferable claim is the ordering (packing wins
every paired round on every lane).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/bpe-dark.svg">
  <img alt="Throughput per lane and corpus for pixel-omni-rs and the repo's byte-level BPE baseline on a log scale; pixel packing is 22-331x faster" src="bench/bpe-light.svg">
</picture>

Chart data: [`bench/bpe_results.csv`](bench/bpe_results.csv) (the table below);
re-render with `python3 bench/bpe_chart.py bench/bpe_results.csv bench "<your machine>"`.

| corpus | lane | pixel-omni-rs | BPE baseline | speedup |
| --- | --- | --- | --- | --- |
| Python code | pack | 10.9 GB/s | 33 MB/s | __331×__ |
| Python code | score | 1.19 MB/s | 42 KB/s | __28×__ |
| Python code | train | 374 KB/s | 17 KB/s | __22×__ |
| Japanese+English | pack | 11.6 GB/s | 36 MB/s | __325×__ |
| Japanese+English | score | 1.19 MB/s | 20 KB/s | __61×__ |
| Japanese+English | train | 375 KB/s | 11 KB/s | __35×__ |

(`pixel wins 11/11` on every lane — every paired round.)
Measured at `e075ea7`, before the optimization pass in `282fb13` (batch
sharding + NEON masked softmax), which raises the pixel score and train lanes;
the pack lane does no model math and is unaffected — see the A/B record below.

## Optimization pass `282fb13` — A/B record

Base `e075ea7` vs new `282fb13`, the same two release binaries run in
interleaved arms on an Apple M3 Max (`bench/opt_ab.sh`, THREADS=2,
BENCH_ROUNDS=1 per rep, demo seed 42). Box state at launch:
`PROVENANCE: power=AC Power load=3.22 swap=5312.50M canary=skipped powermode=2(high) ane=ok`.
Reps 1–2 ran quiet; rep 3 is __excluded__ — another lane's `rustc` build
started mid-rep (load 3.2 → 13.8; base native demo 2.2 s → 6.5 s). Raw rows,
all three reps: [`bench/opt_ab/m3-20261213/`](bench/opt_ab/m3-20261213/).

| backend | lane (both corpora) | base `e075ea7` | new `282fb13` | new / base |
| --- | --- | --- | --- | --- |
| NEON (default) | score | 1.20–1.22 MB/s | 1.84–1.95 MB/s | __1.57×__ |
| NEON (default) | train | 375–393 KB/s | 534–568 KB/s | __1.40–1.49×__ |
| NEON (default) | pack | ~11 GB/s | ~11 GB/s | 0.97–0.98× (no model math; noise) |
| Accelerate | score | 2.69–2.80 MB/s | 4.69–5.05 MB/s | __1.76–1.80×__ |
| Accelerate | train | 879–895 KB/s | 1.16–1.21 MB/s | __1.34–1.35×__ |

| demo (400 steps, whole process) | base | new | new / base |
| --- | --- | --- | --- |
| NEON real / training loop | 2.22–2.28 s / 1.98–2.03 s | 1.11–1.14 s / 0.87–0.90 s | __2.0× / 2.3×__ |
| Accelerate real / training loop | 0.89–0.91 s / 0.77–0.79 s | 0.63–0.64 s / 0.52–0.53 s | __1.4× / 1.5×__ |

The held-out counts line is byte-identical across all reps of every arm
(determinism). Base and new agree on NEON and on base Accelerate
(audio 63/64, all else full); new Accelerate scores audio 64/64 — batch
sharding changes the gradient summation order, so the 400-step trajectory
drifts in the last bits (gradcheck and the sharding parity test bound this:
loss 1e-6, grads 1e-5 relative). One box, two quiet reps: read the ratios, not
the absolute figures.

## Per-lane throughput vs upstream PyTorch CPU

Reproduce with `bench/run.sh` (clones upstream at the pinned commit, builds a
uv venv, rotates three arms — PyTorch / Rust portable / Rust
`PIXEL_GEMM=accelerate` — and prints the per-lane table from medians across
runs). The PyTorch side is upstream's own `benchmarks/throughput.py` run
__unmodified__; same box, same corpora (the Python-corpus file is
byte-identical on both sides), same lanes, same 2-thread posture, fp32.

| corpus | lane | rust portable | rust + accelerate | PyTorch CPU | accel / py |
| --- | --- | --- | --- | --- | --- |
| Python code | pack | 10.92 GB/s | 10.94 GB/s | 546.70 MB/s | __20.0×__ |
| Python code | score | 1.19 MB/s | 2.76 MB/s | 2.84 MB/s | 0.97× |
| Python code | train | 375 KB/s | 904 KB/s | 704 KB/s | __1.28×__ |
| Japanese+English | pack | 11.34 GB/s | 11.22 GB/s | 515.47 MB/s | __21.8×__ |
| Japanese+English | score | 1.19 MB/s | 2.81 MB/s | 2.90 MB/s | 0.97× |
| Japanese+English | train | 372 KB/s | 919 KB/s | 701 KB/s | __1.31×__ |

__Why there is no whole-bench wall-clock chart:__ the bench's timed lanes
include each side's TOKENIZER-BASELINE arm, and those are different
tokenizers — Hugging Face `tokenizers` (native, fast) on the PyTorch side,
this repo's dependency-free byte-level BPE on the Rust side. A whole-run
total therefore mostly measures the baselines against each other (on this
box ~23 of the Rust run's 29 s were its own BPE baseline lanes), not the
pixel model. The like-for-like units are the per-lane table above and the
demo run below — never the bench totals. Raw rows of that mixed measurement
(labeled, not a head-to-head): [`bench/results.csv`](bench/results.csv).

The honest reading (per-lane):

- __Packing is where the format wins__ — 20–22× over PyTorch CPU. The Rust
  pack lane is pure input conversion (no model math), and byte-parallel
  packing is exactly what this format exists for.
- __Model math needs the system BLAS.__ The hand-written NEON kernels win the
  packing lane but lose the forward/backward to PyTorch's BLAS-backed CPU
  kernels (portable score is 0.41–0.42×, train 0.53× of PyTorch). Flipping
  `PIXEL_GEMM=accelerate` (Accelerate `cblas_sgemm` — the same BLAS PyTorch's
  macOS wheels call) puts score at parity (0.97×) and train ahead
  (1.28–1.31×, where PyTorch additionally pays its conversion step inside the
  train lane). Both arms are shipped; pick per deployment: the portable path
  for zero dependencies, `PIXEL_GEMM=accelerate` on macOS when model-math
  throughput matters.
- __Small print:__ medians across 3 process-level runs per arm (each run is
  the upstream 11-paired-round methodology; arms rotated per run so box-state
  drift hits all arms equally); separate processes share the box, not the
  allocator; `score` compares the port's prepacked forward+loss against
  upstream's `cached_score` lane (same semantics); PyTorch 2.15.0, Python
  3.12.11, Apple M3 Max, threads 2. Box state during the window: AC power,
  High Power Mode, load 3.2–4.5, ANE idle. For reference, upstream's own
  committed demo record (`benchmarks/results/omni2text.json`, Windows/Intel,
  torch 2.14 CPU) reports 8.66 s for the same 400-step demo — different
  silicon, so indicative only (see the demo head-to-head below).

## Demo head-to-head — the 400-step training run

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Median demo-training wall-clock and CPU seconds for PyTorch and the two pixel-omni-rs arms on an Apple M3 Max" src="bench/chart-light.svg">
</picture>

The model itself, whole-program: upstream's own `examples/omni_demo.py` run
__unmodified__ (seed 42, cpu, the script's own `torch.set_num_threads(2)`;
the py bar is the script's `training_seconds` — the training loop only,
excluding interpreter start and evals) against this port's `demo` (same 400
steps, same task structure, timed whole under `/usr/bin/time`; 3 interleaved
rounds, medians, Apple M3 Max). Reproduce: `bench/demo_time.sh <round>`.

| arm | demo training (median) | vs PyTorch |
| --- | --- | --- |
| PyTorch 2.15.0 CPU (upstream script, unmodified) | 3.74 s | — |
| pixel-omni-rs, NEON (default) | 2.38 s | __1.57×__ |
| pixel-omni-rs, `PIXEL_GEMM=accelerate` | 0.94 s | __3.98×__ |

(The same run on upstream's own committed Windows/Intel record is 8.66 s —
different silicon, indicative only. Raw rows:
[`bench/demo_results.csv`](bench/demo_results.csv).)

## Run it

```sh
cargo run --release -- demo                       # the 400-step demo → omni-demo/
cargo run --release -- ask --model omni-demo --text "A42"   # → prints "A"
cargo run --release -- train --data train.jsonl --output ckpt   # JSONL lane (text parts)
cargo run --release -- bench
sh bench/run.sh          # per-lane head-to-head vs upstream PyTorch (needs git + uv)
sh bench/demo_time.sh 1  # one round of the demo-training head-to-head (see section below)
```

The JSONL train lane accepts `{"inputs":[{"text":"..."}], "target":"..."}` rows
(text parts only in this zero-dependency port; the library API takes
in-memory images/audio/video through `Part`).

Requires Rust 1.88+ (edition 2024). aarch64 uses the NEON kernels; other
targets build the portable fallbacks (build with
`RUSTFLAGS="-C target-cpu=native"` for auto-vectorized AVX codegen).

## Device arms

- __accelerate__ (macOS): `PIXEL_GEMM=accelerate` — cblas_sgemm.
- __metal__ (macOS + `--features metal`): `PIXEL_GEMM=metal` — MPS GEMMs ≥
  2²⁰ MACs via the ObjC shim.
- __ANE (measured, not in this repo):__ `PIXEL_GEMM=ane` refuses with a
  pointer to this bullet — the bridge behind it is private-API Apple tooling
  (dlopen'd `AppleNeuralEngine.framework`, fp16 dyn-matmul programs, the
  pixel-rs lineage) and cannot be redistributed; only the numbers are. At
  THIS model's bench shapes (h=128, B·T = 256/132 rows) it measured
  __score ≈ 0.27 MB/s, train ≈ 0.086 MB/s__ — 10-12× behind the portable
  CPU kernels (1.19 MB/s / 0.37 MB/s) and ~10× behind PyTorch CPU. The
  mechanism is the same one pixel-rs recorded (its ANE arm was 8.4× slower
  end-to-end at the pixel LM shapes): ~0.9-2.8 ms per GEMM call of fp16
  pack/unpack + dispatch vs ~20-60 µs of CPU math per call, times ~30-50
  dense GEMM calls per training step. Zero-padded-to-32 shapes + per-tensor
  power-of-two operand scaling make it TRAIN (gradients survive fp16;
  without the scaling they underflow and diverge), and a determinism probe
  over the largest bench shape shows bit-identical outputs across repeated
  evals — the residual vs the CPU is fp16 arithmetic, not nondeterminism.
  The engine only pays at shapes far larger than anything a 274K-param
  model presents per call; for that reason the omni port ships no ANE arm
  and this stays a measurement note.

## Deviations from upstream (recorded, not silent)

1. __No Hugging Face round-trip.__ Checkpoints use a small custom format
   (`model.pomni`: magic + config + flat f32 blobs) instead of
   `save_pretrained`. The legacy MultiheadAttention checkpoint loader is not
   ported (its value is loading pre-port Pixel checkpoints).
2. __File decoders are out of scope__ (PIL/cv2/soundfile). Media enters
   through typed arrays (`RgbImage`, `AudioInput`, frame lists) — the demo,
   tests and benchmark all run on in-memory arrays. The JSONL lane accepts
   text parts and refuses media file paths loudly.
3. __Audio resampling__ is linear interpolation when the input rate ≠ the
   model rate (upstream: scipy `resample_poly`). The synthetic lanes all run
   at 16 kHz, so this never engages there.
4. __Image resize__ is bilinear sampling, not PIL's triangle filter — only
   exercised when the input is not already the target size (the demo/tests
   pre-size their images).
5. __BPE baseline__ is this repo's dependency-free byte-level BPE
   (pixel-rs lineage), not Hugging Face `tokenizers` — disclosed above; on
   these corpora the trainer exhausts frequent pairs before 2048 vocab
   (590/323 here), so the BPE model is smaller than upstream's 1.46M-param
   baseline.
6. __RNG__ — the synthetic demo data uses this repo's SplitMix64 stream, not
   numpy's PCG64. Same task structure, different concrete data.

## License

MIT, same as upstream. PixelOmni and Pixel are © their authors; see their
repositories for the original code, paper and data.
