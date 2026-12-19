# pixel-omni-rs

A zero-dependency Rust port of [__PixelOmni__](https://github.com/Summer110622/PixelOmni)
by [@Summer110622](https://github.com/Summer110622): "UTF-8 text from any
combination of text, images, audio and video, without a tokenizer."

> __All credit for the idea, the model, the synthetic tasks and the reference
> numbers belongs to the PixelOmni author.__ This repository is a from-scratch
> re-implementation of their model and demo, written to study how it runs
> outside PyTorch. If you find it interesting, read and star
> [the original](https://github.com/Summer110622/PixelOmni) (MIT).
>
> __Reference port — frozen at
> [842a650](https://github.com/katopz/pixel-omni-rs/tree/842a65065a3a42810bbbd4465024ba31d4a0a4ed)
> (2026-12-13).__ The maintained engine lives elsewhere (the byte-patch engine
> extraction, riir-ai Proposal 067 Part C). Measurement-only work (bench
> scripts, results, charts) may still land; model code and training semantics
> are frozen.
>
> - Ported from upstream commit
>   [`1225dbc`](https://github.com/Summer110622/PixelOmni/tree/1225dbc46c7eac3d90ff350068cb09e8925e528c)
>   (2026-12-12).
> - Its decoder is
>   [Pixel](https://github.com/Summer110622/Pixel) at
>   [`9c9b829`](https://github.com/Summer110622/Pixel/tree/9c9b829eb6038a87214d5cbe49c6b611c8af6744),
>   the commit PixelOmni's README links.

## Upstream tracking

The port is FROZEN (banner above): upstream moves do not auto-propagate. The
housekeeping lane compares the pin against the live upstream HEAD
(`git ls-remote <upstream-url> HEAD`); on drift, verify the delta through the
engine extraction lane (riir-ai Proposal 067 Part C; runtime twin
`riir-infer-bytepatch`) — never edit this port to chase upstream.

- upstream-url: https://github.com/Summer110622/PixelOmni
- upstream-pin: `1225dbc46c7eac3d90ff350068cb09e8925e528c` — the upstream commit
  the port reproduces (its decoder is Pixel @
  `9c9b829eb6038a87214d5cbe49c6b611c8af6744`)
- upstream-checked: `1225dbc46c7eac3d90ff350068cb09e8925e528c` on 2026-12-19 —
  no drift (pin == live HEAD)
- port-freeze: `842a650` (banner `9c5a786`) — model code + training semantics
  frozen; bench/measurement commits may still land
- derived consumers: `riir-infer` → `riir-infer-bytepatch` (bit-parity goldens
  recorded at this freeze) · `riir-train` → the byte-patch trainer (via the
  runtime crate) · katgpt-rs bench 1008 + Research 710 (the omni rows)

## At a glance

| | |
| --- | --- |
| __What we ported__ | The whole of upstream's `PixelForOmni2Text`: text packing, the media paths, the encoder, the Pixel decoder, UTF-8-safe generation, training, and the 400-step demo ([details](#what-is-ported)). |
| __What we added__ | No crates at all, a hand-written backward pass, NEON kernels, batch sharding, optional Accelerate/Metal backends, and verification plus benchmark harnesses ([details](#what-we-added)). |
| __Quality__ | Same model (273,859 parameters), same demo. Upstream's three seeds score 1,536/1,536 held-out answers in both implementations; the one exception is NEON at seed 42, which gets 1,535 ([details](#quality--the-demo-reproduces-upstream)). |
| __Speed vs PyTorch__ | The 400-step demo training loop runs __2.2×__ faster (NEON) and __3.4×__ faster (Accelerate) than upstream's unmodified PyTorch script on the same machine ([details](#demo-head-to-head--the-400-step-training-run)). |
| __Where the format wins__ | Input prep needs no tokenizer. Packing runs at 14 GB/s, __790–1,440×__ Hugging Face `tokenizers`, and the same text takes __3.6–8.5× fewer__ sequence positions ([details](#input-preparation--packing-vs-a-tokenizer)). |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/card-dark.png">
  <img alt="Same model, 3.4x faster than PyTorch: 400-step demo training loop, PyTorch 1.66 s, pixel-omni-rs NEON 0.74 s, Accelerate 0.48 s (Apple M5 Ultra, 2 threads)" src="bench/card-light.png">
</picture>

## What is ported

Like upstream, it is the full `PixelForOmni2Text`:

| piece | what ships |
| --- | --- |
| __text packing__ | UTF-8 bytes → RGB triples, 8 triples (24 bytes) per encoder position; byte identities re-embedded beside the raw RGB values; explicit lengths separate NUL bytes from padding |
| __media__ | images → RGB resized square → 8×8 patches; audio → 16 kHz mono PCM16 bytes; video → evenly spaced frames with an order embedding |
| __encoder__ | bidirectional SDPA blocks over the packed source + metadata/position embeddings, projected K/V memory |
| __decoder__ | the autoregressive Pixel LM (chain-rule head: p(R)·p(G\|R)·p(B\|R,G)) over cross-attention to the source memory |
| __scores__ | per channel, 256 byte classes + one EOS class; generation masks invalid UTF-8 transitions (overlong encodings, UTF-16 surrogates, > U+10FFFF) and drops incomplete trailing code points |
| __training + demo__ | AdamW, cosine schedule, grad clipping; upstream's [`examples/omni_demo.py`](https://github.com/Summer110622/PixelOmni/blob/1225dbc46c7eac3d90ff350068cb09e8925e528c/examples/omni_demo.py) task structure (16 conditions per group: text → first letter; image → 赤/青; audio 500/2000 Hz → 低/高; video frame order → 暗/明; mixed `全部` → all three) |

What it deliberately does not port is listed under [Deviations](#deviations-from-upstream-recorded-not-silent).

## What we added

| addition | why it matters |
| --- | --- |
| __Zero dependencies__ | Plain Rust with no crates: forward, a __hand-written backward__ (no autograd), optimizer, checkpoint I/O, a byte-level BPE baseline and the benchmark harness. One static binary, no Python and no libtorch. |
| __NEON kernels__ | 4×16 GEMM register tiles plus vectorized exp / erf / softmax / masked softmax / GELU / LayerNorm, carried over from the sibling port [pixel-rs](https://github.com/katopz/pixel-rs). Other targets build portable fallbacks. |
| __Batch sharding__ | `THREADS=n` (default 2, upstream's benchmark setting) splits each batch across threads with `std::thread::scope`. Gradients are summed in a fixed order, so results are deterministic for a given thread count. This is the main win of the optimization pass (`282fb13`; [record](#optimization-pass-282fb13--ab-record)). |
| __Optional system backends__ | On macOS, `PIXEL_GEMM=accelerate` uses Accelerate `cblas_sgemm`, the same BLAS PyTorch's macOS wheels report (`BLAS_INFO=accelerate`). `--features metal` + `PIXEL_GEMM=metal` sends large GEMMs to the GPU via MPS. The default build stays dependency-free ([device arms](#device-arms)). |
| __Verification__ | Finite-difference gradchecks over the whole graph, a NEON-vs-scalar self-test, and 37 tests ([verification](#verification)). |
| __Benchmark harnesses__ | Same-machine head-to-heads that run upstream's own scripts unmodified ([`bench/run.sh`](bench/run.sh), [`bench/demo_time.sh`](bench/demo_time.sh)) and an A/B record script ([`bench/opt_ab.sh`](bench/opt_ab.sh)). |

## Quality — the demo reproduces upstream

`pixel-omni demo --seed S` trains the same 273,859-parameter model for 400
AdamW steps, then evaluates 32 held-out groups greedily (up to 13 bytes per
answer). The metrics are upstream's own: exact-match counts, and the held-out
mean NLL including EOS (the same definition, printed as
`held_out_mean_nll_including_eos`). Upstream's figures come from its committed
record,
[`benchmarks/results/omni2text.json`](https://github.com/Summer110622/PixelOmni/blob/1225dbc46c7eac3d90ff350068cb09e8925e528c/benchmarks/results/omni2text.json).

| seed | upstream (PyTorch) NLL · correct | pixel-omni-rs NEON NLL · correct | pixel-omni-rs Accelerate NLL · correct |
| --- | --- | --- | --- |
| 7 | 0.00518 · 512/512 | 0.00577 · 512/512 | 0.00577 · 512/512 |
| 17 | 0.00566 · 512/512 | 0.00698 · 512/512 | 0.00697 · 512/512 |
| 42 | 0.00514 · 512/512 | 0.00856 · 511/512 (audio 63/64) | 0.00756 · 512/512 |

Each seed's 512 answers are text 64, image 64, audio 64, video 64 and mixed 256.

Expect agreement in behaviour, not bits:

- __Different synthetic data.__ The port draws its demo data from its own SplitMix64 stream, not numpy's PCG64. The images, tones and frames differ per seed, so the NLLs are the same order of magnitude but not equal.
- __NEON and Accelerate differ slightly.__ They sum floating-point results in different orders, which moves the 400-step trajectory in the last bits; that is why seed 42 differs by one audio answer.

## Verification

```sh
cargo run --release -- --selftest          # NEON GEMMs vs scalar refs + attention-backward FD
cargo run --release -- --gradcheck         # pixel LM (token + RGB toys)
cargo run --release -- --gradcheck-full    # every 258th coordinate enumerated
cargo run --release -- --gradcheck-omni    # the Omni graph (280 sampled coords)
cargo test                                 # 37 tests: packing parity, causal invariance, teacher-forcing
                                           # equivalence, UTF-8 transitions, generation, checkpoint roundtrip,
                                           # batch-sharding parity, the demo convergence gate
```

All pass. At port time (commit `e1429b9`) the forward pass was also checked
directly against PyTorch with a one-off script that is not in this repo.
With upstream's weights dumped into the port's layout and the same batch:

- every logit matched to __1.3e-7__ (fp32 reduction-order noise);
- the loss matched to 6 decimals;
- the analytic backward matched `torch.autograd` to __1e-8__ per tensor on a mixed batch.

## Performance

All numbers in this section come from one machine, an Apple M5 Ultra
(`bmo`), with 2 threads, fp32 and the post-optimization binaries. Raw logs
and upstream's JSON output are in
[`bench/h2h/bmo-20261213/`](bench/h2h/bmo-20261213/). The box was checked
before and after the run (AC power, load 1.3–1.9); the check lines are in
`provenance.txt` there.

### Demo head-to-head — the 400-step training run

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Median 400-step demo training-loop seconds on an Apple M5 Ultra: PyTorch 1.66 s, pixel-omni-rs NEON 0.74 s (2.2x), Accelerate 0.48 s (3.4x)" src="bench/chart-light.svg">
</picture>

Upstream's own `examples/omni_demo.py` is run __unmodified__ (seed 42, CPU,
the script's own `torch.set_num_threads(2)`, PyTorch 2.15.0). It is compared
against this port's `demo` with the same 400 steps and task structure: 3
interleaved rounds, medians. Reproduce with `bench/demo_time.sh <round>`.

The like-for-like column is the __training loop__. Upstream reports only its
own `training_seconds` (the loop, excluding interpreter start-up and evals),
and the port prints the same line. The port's whole-process time (start-up
and evals included, under `/usr/bin/time`) is shown too. It is strictly
larger, so it is the conservative read.

| arm | training loop (median) | vs PyTorch | whole process | vs PyTorch loop |
| --- | --- | --- | --- | --- |
| PyTorch 2.15.0 CPU (upstream script, unmodified) | 1.66 s | — | n/a | — |
| pixel-omni-rs, NEON (default) | 0.74 s | __2.2×__ | 0.93 s | 1.78× |
| pixel-omni-rs, `PIXEL_GEMM=accelerate` | 0.48 s | __3.4×__ | 0.58 s | 2.86× |

- Raw rows: [`bench/h2h/bmo-20261213/demo_loop.csv`](bench/h2h/bmo-20261213/demo_loop.csv), with the per-round logs beside it.
- Upstream's committed demo record is 6.7–8.7 s across seeds 7/17/42 (PyTorch 2.14.1 CPU). Its benchmark machine is listed as an Intel Core 5 120U running Windows. That is different silicon, so it is indicative only.
- The earlier Apple M3 Max record (whole process, pre-optimization) is [`bench/demo_results.csv`](bench/demo_results.csv).

### Per-lane throughput vs upstream PyTorch CPU

Upstream's own
[`benchmarks/throughput.py`](https://github.com/Summer110622/PixelOmni/blob/1225dbc46c7eac3d90ff350068cb09e8925e528c/benchmarks/throughput.py)
is run __unmodified__ against this port's `bench`:

- same corpora (the Python-code file is byte-identical on both sides);
- same lanes;
- upstream's methodology of 11 paired alternating rounds, with 3 process-level runs per arm, rotated, and medians taken.

`score` compares the port's prepacked forward+loss with upstream's
`cached_score` lane, which has the same semantics. Reproduce with
[`bench/run.sh`](bench/run.sh).

| corpus | lane | rust portable | rust + Accelerate | PyTorch CPU | Accelerate / py | portable / py |
| --- | --- | --- | --- | --- | --- | --- |
| Python code | pack | 14.37 GB/s | 14.29 GB/s | 921.60 MB/s | __15.5×__ | __15.6×__ |
| Python code | score | 2.23 MB/s | 5.63 MB/s | 3.66 MB/s | __1.54×__ | 0.61× |
| Python code | train | 675 KB/s | 1.38 MB/s | 892 KB/s | __1.55×__ | 0.76× |
| Japanese+English | pack | 14.48 GB/s | 14.53 GB/s | 906.20 MB/s | __16.0×__ | __16.0×__ |
| Japanese+English | score | 2.23 MB/s | 5.57 MB/s | 3.68 MB/s | __1.51×__ | 0.61× |
| Japanese+English | train | 672 KB/s | 1.36 MB/s | 913 KB/s | __1.49×__ | 0.74× |

How to read it:

- __Packing__ is pure input conversion with no model math. The Rust port runs it 15–16× faster than upstream's Python.
- __Model math: portable trails, Accelerate leads.__
  - The hand-written NEON kernels still trail PyTorch's BLAS-backed kernels on the large GEMMs: 0.61× on score and 0.74–0.76× on train.
  - The 400-step demo above is a smaller configuration (hidden 64 vs the benchmark's 128), and there the NEON path is ahead of PyTorch (2.2×). The per-lane gap is specific to the benchmark's larger shapes.
  - `PIXEL_GEMM=accelerate` uses the same BLAS as PyTorch and puts both lanes ahead (about 1.5×).
  - Both arms are shipped: the portable one for zero dependencies, Accelerate on macOS when model throughput matters.
- __Why there is no whole-bench chart.__ Each side's bench also times its own tokenizer baseline, and the two baselines are different tokenizers (next section). A whole-run total would mostly compare the baselines, not the pixel model.

### Input preparation — packing vs a tokenizer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/prep-dark.svg">
  <img alt="Input preparation throughput on a log scale: pixel-omni-rs packing 14.4 GB/s, upstream Python packing 0.9 GB/s, this repo's Rust BPE about 50 MB/s, Hugging Face tokenizers via Python 10-18 MB/s" src="bench/prep-light.svg">
</picture>

This is the `pack` lane of the same run, with all four input-prep arms on one
axis. The Hugging Face `tokenizers` 0.23.3 numbers are upstream's own BPE
baseline: a 2,048-token vocabulary trained on the corpus and called from
Python.

| corpus | pixel-omni-rs packing (Rust) | PixelOmni packing (upstream, Python) | byte-level BPE (this repo, Rust) | HF `tokenizers` (via Python) | sequence positions, pixel / BPE |
| --- | --- | --- | --- | --- | --- |
| Python code | 14.4 GB/s (__1,437×__) | 922 MB/s (92×) | 47.6 MB/s (4.8×) | 10.0 MB/s | 64 / 545 (__8.5× fewer__) |
| Japanese+English | 14.5 GB/s (__787×__) | 906 MB/s (49×) | 50.9 MB/s (2.8×) | 18.4 MB/s | 64 / 230 (__3.6× fewer__) |

× = arm throughput ÷ Hugging Face `tokenizers`.

Read the caveats before quoting this table:

- __Not like-for-like work.__ Packing is a fixed byte→RGB transform; a tokenizer does learned merges. This is the point of the format (it needs no tokenizer), not a claim that one encoder is "better".
- __Python overhead is included.__ The HF arm is called from Python on 6 KB batches, so binding overhead is part of its number. The Python-vs-Python comparison, upstream's own packing against HF, is still 49–92×.
- __Our Rust BPE baseline is not a strawman__ at this lane: it encodes 2.8–4.8× faster than HF-from-Python.
- Rendered by [`bench/prep_card.py`](bench/prep_card.py) from the raw logs; medians are written to `prep.csv` in the run folder.

__How the shorter sequences pay off in the model.__ This is upstream's thesis,
reproduced here in upstream's own PyTorch run (pixel model vs BPE model, same
width and depth, about 1.46M parameters each):

| corpus | scoring precomputed tensors | one AdamW update (incl. preprocessing) |
| --- | --- | --- |
| Python code | __5.2×__ | __4.2×__ |
| Japanese+English | 1.7× | 1.7× |

These match upstream's
[published table](https://github.com/Summer110622/PixelOmni/tree/1225dbc46c7eac3d90ff350068cb09e8925e528c#readme)
(4.24× / 1.53× train, 5.62× / 1.99× scoring, on an Intel CPU). The gap is
smaller on bilingual text because BPE needs fewer positions there.

This port's own BPE *model* path is not optimized and uses a smaller learned
vocabulary (590 / 323 tokens, not 2,048). Its score/train lanes are therefore
not reported as speedups, because they would flatter the pixel model.

### Optimization pass `282fb13` — A/B record

The same two release binaries, base `e075ea7` and new `282fb13`, were run in
interleaved arms on an Apple M3 Max ([`bench/opt_ab.sh`](bench/opt_ab.sh):
THREADS=2, BENCH_ROUNDS=1 per rep, demo seed 42). The pass added batch
sharding and a NEON masked softmax.

- Box state at launch: `PROVENANCE: power=AC Power load=3.22 swap=5312.50M canary=skipped powermode=2(high) ane=ok`.
- Reps 1–2 ran quiet. Rep 3 is __excluded__: another `rustc` build started mid-rep (load 3.2 → 13.8).
- Raw rows for all three reps: [`bench/opt_ab/m3-20261213/`](bench/opt_ab/m3-20261213/).

| backend | lane (both corpora) | base `e075ea7` | new `282fb13` | new / base |
| --- | --- | --- | --- | --- |
| NEON (default) | score | 1.20–1.22 MB/s | 1.84–1.95 MB/s | __1.57×__ |
| NEON (default) | train | 375–393 KB/s | 534–568 KB/s | __1.40–1.49×__ |
| NEON (default) | pack | ~11 GB/s | ~11 GB/s | 0.97–0.98× (no model math; noise) |
| Accelerate | score | 2.69–2.80 MB/s | 4.69–5.05 MB/s | __1.76–1.80×__ |
| Accelerate | train | 879–895 KB/s | 1.16–1.21 MB/s | __1.34–1.35×__ |

| demo (400 steps) | base | new | new / base |
| --- | --- | --- | --- |
| NEON whole process / training loop | 2.22–2.28 s / 1.98–2.03 s | 1.11–1.14 s / 0.87–0.90 s | __2.0× / 2.3×__ |
| Accelerate whole process / training loop | 0.89–0.91 s / 0.77–0.79 s | 0.63–0.64 s / 0.52–0.53 s | __1.4× / 1.5×__ |

The held-out counts are byte-identical across all reps of every arm, so the
binaries are deterministic.

Sharding changes the order in which gradients are summed, so the new
Accelerate build drifts in the last bits over 400 steps (seed 42 audio
becomes 64/64). The sharding parity test bounds the drift: loss within 1e-6,
gradients within 1e-5 relative. This is one machine with two quiet reps, so
read the ratios, not the absolute figures.

## Run it

```sh
cargo run --release -- demo                       # the 400-step demo → omni-demo/ (--seed S, --steps N)
cargo run --release -- ask --model omni-demo --text "A42"   # → prints "A"
cargo run --release -- train --data train.jsonl --output ckpt   # JSONL lane (text parts)
cargo run --release -- bench
sh bench/run.sh          # per-lane head-to-head vs upstream PyTorch (needs git + uv)
sh bench/demo_time.sh 1  # one round of the demo-training head-to-head
```

The JSONL train lane accepts rows of the form
`{"inputs":[{"text":"..."}], "target":"..."}`. Only text parts are accepted
there in this zero-dependency port; the library API takes in-memory
images/audio/video through `Part`.

Requires Rust 1.88+ (edition 2024). aarch64 uses the NEON kernels. Other
targets build the portable fallbacks; build them with
`RUSTFLAGS="-C target-cpu=native"` for auto-vectorized AVX codegen.

## Device arms

- __accelerate__ (macOS): `PIXEL_GEMM=accelerate` — cblas_sgemm.
- __metal__ (macOS + `--features metal`): `PIXEL_GEMM=metal` — MPS GEMMs ≥
  2²⁰ MACs via the ObjC shim.
- __ANE (measured, not in this repo):__ `PIXEL_GEMM=ane` refuses with a
  pointer to this bullet — the bridge behind it is private-API Apple tooling
  (dlopen'd `AppleNeuralEngine.framework`, fp16 dyn-matmul programs, the
  pixel-rs lineage) and cannot be redistributed; only the numbers are. At
  THIS model's bench shapes (h=128, B·T = 256/132 rows) it measured
  __score ≈ 0.27 MB/s, train ≈ 0.086 MB/s__ on an Apple M3 Max — 4-5× behind
  the portable CPU kernels of that time (1.19 MB/s / 0.37 MB/s, before the
  `282fb13` pass) and ~8–10× behind PyTorch CPU. The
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
   (pixel-rs lineage), not Hugging Face `tokenizers` — see
   [input preparation](#input-preparation--packing-vs-a-tokenizer); on
   these corpora the trainer exhausts frequent pairs before 2048 vocab
   (590/323 here), so the BPE model is smaller than upstream's 1.46M-param
   baseline.
6. __RNG__ — the synthetic demo data uses this repo's SplitMix64 stream, not
   numpy's PCG64. Same task structure, different concrete data.

## License

MIT, same as upstream. [PixelOmni](https://github.com/Summer110622/PixelOmni)
and [Pixel](https://github.com/Summer110622/Pixel) are © 2026 Summer110622
(MIT); see those repositories for the original code and data.
