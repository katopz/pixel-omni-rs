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

| corpus | lane | pixel-omni-rs | BPE baseline | speedup |
| --- | --- | --- | --- | --- |
| Python code | pack | 10.9 GB/s | 33 MB/s | __331×__ |
| Python code | score | 1.19 MB/s | 42 KB/s | __28×__ |
| Python code | train | 374 KB/s | 17 KB/s | __22×__ |
| Japanese+English | pack | 11.6 GB/s | 36 MB/s | __325×__ |
| Japanese+English | score | 1.19 MB/s | 20 KB/s | __61×__ |
| Japanese+English | train | 375 KB/s | 11 KB/s | __35×__ |

(`pixel wins 11/11` on every lane — every paired round.)

## Run it

```sh
cargo run --release -- demo                       # the 400-step demo → omni-demo/
cargo run --release -- ask --model omni-demo --text "A42"   # → prints "A"
cargo run --release -- train --data train.jsonl --output ckpt   # JSONL lane (text parts)
cargo run --release -- bench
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
- __ANE__: measured with a private-API bridge from the author's internal
  tooling; the bridge cannot be redistributed, so the arm is not part of this
  repo. At the demo's tiny shapes the per-call fp16 pack/unpack and dispatch
  dominate (the pixel-rs twin measured ANE 8.4× slower at comparable sizes) —
  not worth an arm here; numbers on larger configs are future work.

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
