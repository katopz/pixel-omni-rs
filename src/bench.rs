//! Paired CPU throughput on identical UTF-8 source/target strings — the port
//! of upstream `benchmarks/throughput.py`'s methodology (paired alternating
//! rounds, medians; tokenizer TRAINING time excluded, as upstream).

use crate::data::{bilingual, fit_bpe_to, python_corpus, Bpe};
use crate::model::adamw_step;
use crate::omni::{Omni, OmniConfig};
use crate::processor::{OmniProcessor, Part};
use crate::train::Trainer;
use std::time::Instant;

const BATCH: usize = 4;
const SOURCE_BYTES: usize = 1536;
const TARGET_BYTES: usize = 96;

/// Take consecutive, disjoint spans. Never cut a UTF-8 code point.
fn corpus_pairs(text: &str) -> (Vec<String>, Vec<String>) {
    let mut remaining = text.as_bytes().to_vec();
    let take = |remaining: &mut Vec<u8>, n: usize| -> String {
        assert!(remaining.len() >= n, "Need at least 6528 UTF-8 bytes of corpus text");
        let span = remaining[..n].to_vec();
        // trim to valid UTF-8 (upstream: decode with errors="ignore")
        let mut cut = n;
        while cut > 0 {
            if let Ok(s) = std::str::from_utf8(&span[..cut]) {
                let consumed = s.len();
                remaining.drain(..consumed);
                return s.to_string();
            }
            cut -= 1;
        }
        unreachable!();
    };
    let mut source = Vec::new();
    let mut target = Vec::new();
    for _ in 0..BATCH {
        source.push(take(&mut remaining, SOURCE_BYTES));
        target.push(take(&mut remaining, TARGET_BYTES));
    }
    (source, target)
}

struct BpeIds {
    rows: Vec<Vec<u32>>,
    width: usize,
}

fn bpe_ids(tok: &Bpe, texts: &[&str], pad: u32, eos: Option<u32>) -> BpeIds {
    let mut rows: Vec<Vec<u32>> = texts
        .iter()
        .map(|t| tok.encode(t.as_bytes()))
        .collect();
    if let Some(e) = eos {
        for r in rows.iter_mut() {
            r.push(e);
        }
    }
    let width = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    for r in rows.iter_mut() {
        r.resize(width, pad);
    }
    BpeIds { rows, width }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Timing {
    pixel_ms: Vec<f64>,
    bpe_ms: Vec<f64>,
}

impl Timing {
    fn summary(&self, nbytes: usize, label: &str) {
        let mut p = self.pixel_ms.clone();
        let mut b = self.bpe_ms.clone();
        let (pm, bm) = (median(&mut p), median(&mut b));
        let wins = self
            .pixel_ms
            .iter()
            .zip(self.bpe_ms.iter())
            .filter(|(a, b)| a < b)
            .count();
        println!(
            "{label:14} pixel {:>10.0} B/s   bpe {:>10.0} B/s   speedup {:>5.2}x   pixel wins {}/{}",
            nbytes as f64 * 1000.0 / pm,
            nbytes as f64 * 1000.0 / bm,
            bm / pm,
            wins,
            self.pixel_ms.len()
        );
    }
}

fn measure(rounds: usize, pixel: &mut dyn FnMut(), bpe: &mut dyn FnMut(), repeat: usize) -> Timing {
    // warmups
    for _ in 0..3 {
        pixel();
        bpe();
    }
    let mut t = Timing {
        pixel_ms: Vec::new(),
        bpe_ms: Vec::new(),
    };
    for i in 0..rounds {
        let (first, second) = if i % 2 == 0 {
            ("pixel", "bpe")
        } else {
            ("bpe", "pixel")
        };
        for name in [first, second] {
            let start = Instant::now();
            for _ in 0..repeat {
                if name == "pixel" {
                    pixel();
                } else {
                    bpe();
                }
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / repeat as f64;
            if name == "pixel" {
                t.pixel_ms.push(ms);
            } else {
                t.bpe_ms.push(ms);
            }
        }
    }
    t
}

    #[allow(clippy::needless_range_loop)] // deliberate: needless_range_loop flagged here
pub fn run() -> Result<(), String> {
    let rounds: usize = std::env::var("BENCH_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    println!("threads {} (THREADS), rounds {rounds}", crate::threads());
    println!("upstream methodology: paired alternating rounds, medians; BPE training excluded\n");

    let corpora: Vec<(&str, String)> = vec![("python", python_corpus().to_string()), ("ja_en", bilingual())];
    for (name, text) in corpora {
        let (source, target) = corpus_pairs(&text);
        let source_size: usize = source.iter().map(|s| s.len()).sum();
        let target_size: usize = target.iter().map(|s| s.len()).sum();
        let size = source_size + target_size;

        // BPE trained to 2048 on the timed inputs (upstream: in-domain merges;
        // training time excluded from the measurements)
        let train_texts: Vec<Vec<u8>> = source
            .iter()
            .chain(target.iter())
            .map(|s| s.as_bytes().to_vec())
            .collect();
        let t0 = Instant::now();
        let tok = fit_bpe_to(&train_texts, 2048);
        let fit_s = t0.elapsed().as_secs_f64();
        let vocab = tok.vocab.len();
        let (pad, bos, eos) = (vocab as u32, (vocab + 1) as u32, (vocab + 2) as u32);

        let cfg = OmniConfig {
            hidden_size: 128,
            num_attention_heads: 4,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_encoder_layers: 2,
            max_source_patches: SOURCE_BYTES,
            max_position_embeddings: TARGET_BYTES + 1,
            text_patch_pixels: 8,
            layer_norm_eps: 1e-5,
            ..Default::default()
        };
        let mut rng = crate::data::Rng::new(42);
        let pixel = Omni::new(cfg.clone(), &mut rng);
        let proc = OmniProcessor::new(cfg);
        let bpe = crate::bpe_seq::BpeSeq2Seq::new(
            crate::bpe_seq::BpeCtxLayout::new(
                128, 4, 512, 2, 2, vocab, TARGET_BYTES + 1, SOURCE_BYTES,
            ),
            &mut rng,
        );

        let src_refs: Vec<&str> = source.iter().map(|s| s.as_str()).collect();
        let tgt_refs: Vec<&str> = target.iter().map(|s| s.as_str()).collect();

        // roundtrip sanity (upstream asserts these)
        let px_batch = proc
            .batch(
                &source.iter().map(|s| vec![Part::Text(s.clone())]).collect::<Vec<_>>(),
                Some(&tgt_refs),
            )
            .map_err(|e| e.to_string())?;
        for i in 0..BATCH {
            let n: i32 = (0..px_batch.positions)
                .map(|p| px_batch.source_metadata[(i * px_batch.positions + p) * 4 + 1])
                .sum();
            assert_eq!(n as usize, source[i].len(), "pixel packing lost bytes");
            let flat = &px_batch.labels.as_ref().unwrap()[i * px_batch.label_cols..(i + 1) * px_batch.label_cols];
            let end = flat.iter().position(|&v| v == crate::utf8::EOS).unwrap();
            let flat_bytes: Vec<u8> = flat[..end].iter().map(|&v| v as u8).collect();
            assert_eq!(&flat_bytes, target[i].as_bytes(), "pixel labels lost bytes");
        }
        let src_pack = bpe_ids(&tok, &src_refs, pad, None);
        for i in 0..BATCH {
            let row = &src_pack.rows[i];
            // trailing pads only (no EOS on the source rows)
            let end = row.iter().rposition(|&v| v != pad).map_or(0, |k| k + 1);
            let bytes = tok.decode(&row[..end]);
            assert_eq!(bytes, source[i].as_bytes(), "BPE packing lost bytes");
        }

        println!("── {name} (source {} B, target {} B, vocab {}) ──", source_size, target_size, vocab);
        println!("   (BPE tokenizer fit excluded from timings: {fit_s:.2}s)");

        // ── pack: input conversion only ──
        let mut pack_px = || {
            let _ = proc.pack_text(&src_refs);
        };
        let mut pack_bpe = || {
            let _ = bpe_ids(&tok, &src_refs, pad, None);
        };
        measure(rounds, &mut pack_px, &mut pack_bpe, 50).summary(source_size, "pack");

        // ── cached_score: forward loss on precomputed tensors ──
        let px_labels = px_batch.labels.clone().unwrap();
        let dec_ids: Vec<Vec<u32>> = (0..BATCH)
            .map(|i| {
                let mut ids = vec![bos];
                for &v in &tgt_pack(&tok, &target[i]) {
                    ids.push(v);
                }
                ids
            })
            .collect();
        let dec_width = dec_ids.iter().map(|r| r.len()).max().unwrap();
        let mut dec_rows: Vec<Vec<u32>> = dec_ids
            .iter()
            .map(|r| {
                let mut r = r.clone();
                r.resize(dec_width, pad);
                r
            })
            .collect();
        let mut tgt_rows: Vec<Vec<u32>> = (0..BATCH)
            .map(|i| {
                let mut r = tgt_pack(&tok, &target[i]);
                r.push(eos);
                r
            })
            .collect();
        let _ = &mut dec_rows;
        for r in tgt_rows.iter_mut() {
            r.resize(dec_width, pad);
        }
        let flat_dec: Vec<u32> = dec_rows.concat();
        let flat_tgt: Vec<u32> = tgt_rows.concat();
        let lens_dec: Vec<usize> = vec![dec_width; BATCH];
        let _mem_src = bpe.encode_source(&src_pack.rows.concat(), &{
            let mut lens = Vec::new();
            for _i in 0..BATCH {
                lens.push(src_pack.width);
            }
            lens
        }, BATCH, src_pack.width);
        let mem_dec = bpe.encode_source(&flat_dec, &lens_dec, BATCH, dec_width);
        // NOTE: upstream scores through ONE shared context over the source
        // (keys from the source); the decoder attends to the source memory.
        let mut bpe_score = || {
            let memory = bpe.encode_source(&src_pack.rows.concat(), &{
                let mut lens = Vec::new();
                for _ in 0..BATCH {
                    lens.push(src_pack.width);
                }
                lens
            }, BATCH, src_pack.width);
            let src_flat: Vec<u32> = src_pack.rows.concat();
            let (logits, _fwd) = bpe.forward(&flat_dec, &src_flat, BATCH, dec_width, &memory);
            let (loss, _dlg) = bpe.loss(&logits, &flat_tgt, pad);
            assert!(loss.is_finite());
        };
        let mut pixel_score = || {
            let fwd = pixel.forward(&px_batch.source_values, &px_batch.source_metadata, px_batch.batch, px_batch.positions, Some(&px_labels));
            let (loss, _dlg) = pixel.loss(&fwd, &px_labels, px_batch.batch, false);
            assert!(loss.is_finite());
        };
        let _ = &mem_dec;
        measure(rounds, &mut pixel_score, &mut bpe_score, 2).summary(size, "score");

        // ── train: conversion + forward + backward + AdamW step ──
        let mut pixel_t = Trainer::new(pixel, 3e-4, 3e-4, u64::MAX, 0.01);
        let mut bpe_params = bpe.ctx.clone();
        let mut bpe_dec = bpe.dec.clone();
        let (mut bpe_m, mut bpe_v) = (vec![0.0f32; bpe.ctx.len()], vec![0.0f32; bpe.ctx.len()]);
        let (mut bpe_md, mut bpe_vd) = (vec![0.0f32; bpe.dec.len()], vec![0.0f32; bpe.dec.len()]);
        let mut bpe_step: u64 = 0;
        let mut bpe_train = || {
            let memory = bpe.encode_source(&src_pack.rows.concat(), &{
                let mut lens = Vec::new();
                for _ in 0..BATCH {
                    lens.push(src_pack.width);
                }
                lens
            }, BATCH, src_pack.width);
            let src_flat: Vec<u32> = src_pack.rows.concat();
            let (logits, fwd) = bpe.forward(&flat_dec, &src_flat, BATCH, dec_width, &memory);
            let (_loss, dlg) = bpe.loss(&logits, &flat_tgt, pad);
            let (g_dec, g_ctx) = bpe.backward(&fwd, &dlg, 2);
            bpe_step += 1;
            adamw_step(&mut bpe_params, &g_ctx, &mut bpe_m, &mut bpe_v, bpe_step, 3e-4);
            adamw_step(&mut bpe_dec, &g_dec, &mut bpe_md, &mut bpe_vd, bpe_step, 3e-4);
        };
        let mut pixel_train = || {
            let _ = pixel_t.train_batch(&px_batch.source_values, &px_batch.source_metadata, &px_labels, px_batch.batch, px_batch.positions);
        };
        measure(rounds, &mut pixel_train, &mut bpe_train, 1).summary(size, "train");
        println!();
    }
    Ok(())
}

fn tgt_pack(tok: &Bpe, text: &str) -> Vec<u32> {
    tok.encode(text.as_bytes())
}
