//! Integration tests ported from upstream's `tests/` (test_model.py,
//! test_packed.py, test_omni.py, test_conditional_objective.py) over the
//! Rust API. File-media lanes (PIL/cv2/soundfile) are out of scope for the
//! zero-dependency port and are covered by array-input equivalents.

use pixel_omni_rs::data::Rng;
use pixel_omni_rs::media::{AudioInput, RgbImage};
use pixel_omni_rs::model::{GenOptions, Kind, Layout, PixelModel};
use pixel_omni_rs::omni::{Omni, OmniConfig};
use pixel_omni_rs::processor::{OmniProcessor, Part};
use pixel_omni_rs::utf8::{Transitions, EOS, IGNORE};

fn tiny_pixel() -> PixelModel {
    let mut rng = Rng::new(1);
    let l = Layout::full(Kind::Rgb, 0, 96, 12, 2, 4, 48);
    PixelModel::new(l, &mut rng)
}

fn arange_img() -> RgbImage {
    let mut data = Vec::new();
    for v in 0..16 * 16 * 3usize {
        data.push((v % 256) as u8);
    }
    RgbImage::new(16, 16, data).unwrap()
}

fn mixed() -> Vec<Part> {
    vec![
        Part::Text("色?".into()),
        Part::Image(arange_img()),
        Part::Audio(AudioInput::I16((0..200i16).collect()), 16000),
        Part::Video(vec![arange_img(), {
            let mut data = Vec::new();
            for v in 0..16 * 16 * 3usize {
                data.push(255u8.saturating_sub((v % 256) as u8));
            }
            RgbImage::new(16, 16, data).unwrap()
        }]),
    ]
}

// ───────── pixel LM (test_model.py + test_conditional_objective.py) ─────────

#[test]
fn pixel_forward_loss_and_shape() {
    let m = tiny_pixel();
    let t = m.layout.max_pos();
    let mut rng = Rng::new(2);
    let x3: Vec<f32> = (0..2 * t * 3).map(|_| (rng.below(256) as f32) / 127.5 - 1.0).collect();
    let fw = pixel_omni_rs::model::forward(&m.layout, &m.params, &x3, &[], 2, t, 2, true);
    assert_eq!(fw.lg3[0].len(), 2 * t * 256);
    // causal prefix invariance: changing pixels after position k leaves the
    // first k logits untouched
    let mut changed = x3.clone();
    for (i, v) in changed.iter_mut().enumerate().skip(5 * 3) {
        *v = ((i * 37 % 256) as f32) / 127.5 - 1.0;
    }
    let fw2 = pixel_omni_rs::model::forward(&m.layout, &m.params, &changed, &[], 2, t, 2, true);
    let k = 5; // positions 0..k of row 0 must match (prefix before the change)
    for pos in 0..k {
        for c in 0..3 {
            for j in 0..256 {
                let a = fw.lg3[c][pos * 256 + j];
                let b = fw2.lg3[c][pos * 256 + j];
                assert!((a - b).abs() < 1e-5, "prefix logit changed at {pos}/{c}/{j}");
            }
        }
    }
}

#[test]
fn pixel_generation_greedy_and_dtype() {
    let m = tiny_pixel();
    let mut rng = Rng::new(3);
    let prompt: Vec<u8> = (0..9usize).map(|_| rng.below(256) as u8).collect();
    let opts = GenOptions::new(2, 1.0, 0, false);
    let out = m.generate_pixels(&prompt, &opts, &mut rng);
    assert_eq!(out.len(), prompt.len() + 6);
    assert_eq!(&out[..prompt.len()], &prompt[..]);
}

#[test]
fn pixel_generate_text_completes_partial_triplet() {
    let mut m = tiny_pixel();
    // force "A"/"B"/"C" through the channel biases (upstream's trick)
    let head_base = 5 + m.layout.layers * 12;
    for (c, ch) in (*b"ABC").iter().enumerate() {
        let (hwi, hbi) = (m.layout.off(head_base + c * 2), m.layout.off(head_base + c * 2 + 1));
        for v in m.params[hwi..hwi + 256 * m.layout.h].iter_mut() {
            *v = 0.0;
        }
        for v in m.params[hbi..hbi + 256].iter_mut() {
            *v = 0.0;
        }
        m.params[hbi + *ch as usize] = 100.0;
    }
    let opts = GenOptions::new(1, 1.0, 0, false);
    let mut rng = Rng::new(4);
    for (prompt, expected) in [("abc", "ABC"), ("abcx", "BCA"), ("abcxy", "CAB"), ("x", "BCA"), ("é", "CAB")] {
        assert_eq!(m.generate_text(prompt, &opts, &mut rng, false), format!("{prompt}{expected}"), "prompt {prompt}");
    }
    // budget 0 returns the prompt unchanged (trim_padding drops trailing NULs)
    let opts0 = GenOptions::new(0, 1.0, 0, false);
    assert_eq!(m.generate_text("", &opts0, &mut rng, true), "");
    // upstream returns the prompt UNTRIMMED at budget 0 (`if not steps: return prompt`)
    assert_eq!(m.generate_text("a\0", &opts0, &mut rng, true), "a\0");
}

#[test]
fn pixel_save_load_roundtrip() {
    let m = tiny_pixel();
    let bytes = pixel_omni_rs::checkpoint::save_pixel(&m);
    let restored = pixel_omni_rs::checkpoint::load_pixel(&bytes).unwrap();
    assert_eq!(m.params, restored.params);
}

// ───────── omni (test_packed.py + test_omni.py) ─────────

#[test]
fn fast_and_general_paths_agree() {
    let cfg = OmniConfig {
        hidden_size: 32,
        num_attention_heads: 2,
        num_hidden_layers: 1,
        num_encoder_layers: 1,
        intermediate_size: 64,
        max_source_patches: 64,
        max_position_embeddings: 16,
        text_patch_pixels: 8,
        layer_norm_eps: 1e-5,
        ..Default::default()
    };
    let mut rng = Rng::new(11);
    let model = Omni::new(cfg.clone(), &mut rng);
    let proc = OmniProcessor::new(cfg);
    let texts = ["あ🍉", &("a".repeat(22) + "日"), "\0abc\0", &"Z".repeat(103)];
    let parts: Vec<Vec<Part>> = texts.iter().map(|t| vec![Part::Text((*t).into())]).collect();
    let compact = proc.batch(&parts, None).unwrap();
    assert_eq!(compact.width, 24);
    // byte roundtrip through the packed source
    for (i, t) in texts.iter().enumerate() {
        let n: i32 = (0..compact.positions).map(|p| compact.source_metadata[(i * compact.positions + p) * 4 + 1]).sum();
        assert_eq!(n as usize, t.len());
        assert_eq!(&compact.source_values[i * compact.positions * 24..i * compact.positions * 24 + t.len()], t.as_bytes());
    }
    let mut gen_rows = parts.clone();
    gen_rows.push(vec![Part::Audio(AudioInput::F32(vec![0.1, -0.1]), 16000)]);
    let padded = proc.batch(&gen_rows, None).unwrap();
    let f1 = model.forward(&compact.source_values, &compact.source_metadata, compact.batch, compact.positions, None);
    let f2 = model.forward(&padded.source_values, &padded.source_metadata, padded.batch, padded.positions, None);
    for r in 0..4 {
        for c in 0..3 {
            for k in 0..257 {
                let a = f1.scores[c][r * 257 + k];
                let b = f2.scores[c][r * 257 + k];
                assert!((a - b).abs() < 2e-6, "fast/general mismatch at {r}/{c}/{k}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn last_patch_byte_is_visible_but_padding_is_not() {
    let cfg = OmniConfig {
        hidden_size: 32,
        num_attention_heads: 2,
        num_hidden_layers: 1,
        num_encoder_layers: 1,
        intermediate_size: 64,
        max_source_patches: 64,
        max_position_embeddings: 16,
        text_patch_pixels: 8,
        layer_norm_eps: 1e-5,
        ..Default::default()
    };
    let mut rng = Rng::new(12);
    let model = Omni::new(cfg.clone(), &mut rng);
    let proc = OmniProcessor::new(cfg);
    let texts = ["a".repeat(24), "a".repeat(23) + "b", "a".repeat(23), "a".repeat(23)];
    let parts: Vec<Vec<Part>> = texts.iter().map(|t| vec![Part::Text(t.clone())]).collect();
    let mut batch = proc.batch(&parts, None).unwrap();
    // poison the padding of the last row
    let last = 3 * batch.positions * batch.width;
    batch.source_values[last - 1] = 255;
    let f = model.forward(&batch.source_values, &batch.source_metadata, batch.batch, batch.positions, None);
    // rows 0 and 1 differ (the 24th byte b vs a is visible)
    assert_ne!(f.scores[0][0..257], f.scores[0][257..514]);
    // rows 2 and 3 agree (their payloads are identical; padding is masked)
    for c in 0..3 {
        for k in 0..257 {
            let a = f.scores[c][2 * 257 + k];
            let b = f.scores[c][3 * 257 + k];
            assert!((a - b).abs() < 1e-6, "padding influenced row 2 vs 3 at {c}/{k}");
        }
    }
}

#[test]
fn padding_cannot_influence_predictions() {
    let cfg = OmniConfig {
        hidden_size: 32,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        num_encoder_layers: 1,
        intermediate_size: 64,
        max_source_patches: 32,
        max_position_embeddings: 8,
        image_size: 16,
        patch_size: 8,
        max_frames: 2,
        text_patch_pixels: 1,
        layer_norm_eps: 1e-5,
        sample_rate: 16000,
    };
    let mut rng = Rng::new(13);
    let model = Omni::new(cfg.clone(), &mut rng);
    let proc = OmniProcessor::new(cfg);
    let short = vec![vec![Part::Text("x".into())]];
    let a = proc.batch(&short, Some(&["日本語"])).unwrap();
    let mut rows = short.clone();
    rows.push(mixed());
    let mut b = proc.batch(&rows, Some(&["日本語", "longer sample"])).unwrap();
    // poison row 0's padding bytes
    for i in 1..b.positions * b.width {
        b.source_values[i] = 222;
    }
    let fa = model.forward(&a.source_values, &a.source_metadata, a.batch, a.positions, a.labels.as_deref());
    let fb = model.forward(&b.source_values, &b.source_metadata, b.batch, b.positions, b.labels.as_deref());
    for c in 0..3 {
        for k in 0..257 {
            let x = fa.scores[c][k];
            let y = fb.scores[c][k];
            assert!((x - y).abs() < 2e-6, "padding influenced predictions {c}/{k}: {x} vs {y}");
        }
    }
}

#[test]
fn every_channel_is_causal_and_loss_is_aligned() {
    let cfg = OmniConfig {
        hidden_size: 32,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        num_encoder_layers: 1,
        intermediate_size: 64,
        max_source_patches: 32,
        max_position_embeddings: 8,
        image_size: 16,
        patch_size: 8,
        max_frames: 2,
        text_patch_pixels: 1,
        layer_norm_eps: 1e-5,
        sample_rate: 16000,
    };
    let mut rng = Rng::new(14);
    let model = Omni::new(cfg.clone(), &mut rng);
    let proc = OmniProcessor::new(cfg);
    let rows = vec![mixed(), vec![Part::Text("a".into())]];
    let batch = proc.batch(&rows, Some(&["abcdefgh", "ab"])).unwrap();
    let fwd = model.forward(&batch.source_values, &batch.source_metadata, batch.batch, batch.positions, batch.labels.as_deref());
    let labels = batch.labels.as_deref().unwrap();
    let (loss, _dlg) = model.loss(&fwd, labels, batch.batch, false);
    // loss == mean NLL over valid slots (compute independently)
    let mut nats = 0.0f64;
    let mut count = 0usize;
    for r in 0..labels.len() / 3 {
        for c in 0..3 {
            let target = labels[r * 3 + c];
            if target == IGNORE {
                continue;
            }
            let row = &fwd.scores[c][r * 257..(r + 1) * 257];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f64;
            let mut logp = 0.0f64;
            for (i, &v) in row.iter().enumerate() {
                let e = (v - max) as f64;
                sum += e.exp();
                if i == target as usize {
                    logp = e;
                }
            }
            nats -= logp - sum.ln();
            count += 1;
        }
    }
    assert!((loss - nats / count as f64).abs() < 1e-5, "loss {loss} vs manual {}", nats / count as f64);
}

#[test]
fn teacher_forcing_matches_one_triple_at_a_time() {
    let cfg = OmniConfig {
        hidden_size: 32,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        num_encoder_layers: 1,
        intermediate_size: 64,
        max_source_patches: 32,
        max_position_embeddings: 8,
        image_size: 16,
        patch_size: 8,
        max_frames: 2,
        text_patch_pixels: 1,
        layer_norm_eps: 1e-5,
        sample_rate: 16000,
    };
    let mut rng = Rng::new(15);
    let model = Omni::new(cfg.clone(), &mut rng);
    let proc = OmniProcessor::new(cfg);
    let batch = proc.batch(&[mixed()], Some(&["文字とa"])).unwrap();
    let labels = batch.labels.as_deref().unwrap().to_vec();
    let fwd = model.forward(&batch.source_values, &batch.source_metadata, batch.batch, batch.positions, Some(&labels));
    let (memory, _src) = model.encode_source(&batch.source_values, &batch.source_metadata, batch.batch, batch.positions);
    let t = labels.len() / 3;
    for tt in 0..t {
        // incremental decode: previous = [zeros] + labels[..tt]
        let mut prev = vec![0u8; (tt + 1) * 3];
        for i in 0..tt {
            for c in 0..3 {
                prev[(i + 1) * 3 + c] = labels[i * 3 + c].clamp(0, 255) as u8;
            }
        }
        let (_blocks, _xf, cross) = model.decode(&prev, &memory, true);
        let hrow = &cross.h_out[..model.layout.h];
        let s_r = model.score_channel(0, hrow);
        for (k, &a) in s_r.iter().enumerate().take(257) {
            let b = fwd.scores[0][tt * 257 + k];
            assert!((a - b).abs() < 1e-6, "R score mismatch at {tt}/{k}");
        }
        let h1: Vec<f32> = {
            let mut hh = hrow.to_vec();
            let cond = model.layout.cond_r_off();
            let idx = labels[tt * 3].clamp(0, 255) as usize;
            let row = &model.dec_p[cond + idx * model.layout.h..][..model.layout.h];
            for (v, &d) in hh.iter_mut().zip(row) {
                *v += d;
            }
            hh
        };
        let s_g = model.score_channel(1, &h1);
        for (k, &a) in s_g.iter().enumerate().take(257) {
            let b = fwd.scores[1][tt * 257 + k];
            assert!((a - b).abs() < 1e-6, "G score mismatch at {tt}/{k}");
        }
    }
}

#[test]
fn generation_budget_and_utf8() {
    let mut rng = Rng::new(16);
    let model = Omni::new(tiny_omni_cfg(), &mut rng);
    let proc = OmniProcessor::new(model.cfg.clone());
    let batch = proc.batch(&[vec![Part::Text("x".into())]], None).unwrap();
    let answers = model.generate_text(&batch.source_values, &batch.source_metadata, 1, batch.positions, Some(10), false, 1.0, 0, &mut Rng::new(5));
    assert_eq!(answers.len(), 1);
    assert!(answers[0].len() <= 10);
    // budget 0 → empty
    let answers = model.generate_text(&batch.source_values, &batch.source_metadata, 1, batch.positions, Some(0), false, 1.0, 0, &mut Rng::new(5));
    assert_eq!(answers[0], "");
}

fn tiny_omni_cfg() -> OmniConfig {
    OmniConfig {
        hidden_size: 32,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        num_encoder_layers: 1,
        intermediate_size: 64,
        max_source_patches: 32,
        max_position_embeddings: 8,
        image_size: 16,
        patch_size: 8,
        max_frames: 2,
        text_patch_pixels: 1,
        layer_norm_eps: 1e-5,
        sample_rate: 16000,
    }
}

#[test]
fn invalid_labels_and_overflow_are_refused() {
    let mut rng = Rng::new(17);
    let model = Omni::new(tiny_omni_cfg(), &mut rng);
    let proc = OmniProcessor::new(model.cfg.clone());
    let batch = proc.batch(&[mixed()], Some(&["あ"])).unwrap();
    // target beyond the decoder context
    let long = match proc.batch(&[mixed()], Some(&[&"あ".repeat(8)])) { Err(e) => e, Ok(_) => panic!("expected refusal") };
    assert!(long.contains("decoder context"));
    // malformed label structure: IGNORE before EOS
    let mut labels = batch.labels.clone().unwrap();
    labels[1] = IGNORE; // あ's second byte
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.forward(&batch.source_values, &batch.source_metadata, batch.batch, batch.positions, Some(&labels));
    }));
    assert!(r.is_err(), "malformed labels must be refused");
}

#[test]
fn omni_backward_matches_perturbed_loss() {
    // small-scale sanity: analytic gradient ≈ finite difference (subset of
    // coordinates; the exhaustive sweep is the --gradcheck-omni lane)
    let mut rng = Rng::new(18);
    let model = Omni::new(tiny_omni_cfg(), &mut rng);
    let proc = OmniProcessor::new(model.cfg.clone());
    let batch = proc.batch(&[mixed()], Some(&["あ"])).unwrap();
    let labels = batch.labels.clone().unwrap();
    let b = batch.batch;
    let n = batch.positions;
    let fwd = model.forward(&batch.source_values, &batch.source_metadata, b, n, Some(&labels));
    let (loss, dlg) = model.loss(&fwd, &labels, b, true);
    let (g_dec, g_om) = pixel_omni_rs::omni_bwd::backward(&model, &fwd, &batch.source_metadata, dlg, 2);
    let loss_at = |m: &Omni| -> f64 {
        let f = m.forward(&batch.source_values, &batch.source_metadata, b, n, Some(&labels));
        let (l, _) = m.loss(&f, &labels, b, false);
        l
    };
    let eps = 1e-2f32;
    let mut crng = Rng::new(99);
    for _ in 0..40 {
        let ci = crng.below(model.dec_p.len());
        let mut pp = model.clone();
        pp.dec_p[ci] += eps;
        let mut pm = model.clone();
        pm.dec_p[ci] -= eps;
        let fd = (loss_at(&pp) - loss_at(&pm)) / (2.0 * eps as f64);
        let an = g_dec[ci] as f64;
        assert!((fd - an).abs() <= 3e-2 + 0.05 * an.abs(), "dec[{ci}] an={an:.6} fd={fd:.6}");
    }
    for _ in 0..40 {
        let ci = crng.below(model.om.len());
        let mut pp = model.clone();
        pp.om[ci] += eps;
        let mut pm = model.clone();
        pm.om[ci] -= eps;
        let fd = (loss_at(&pp) - loss_at(&pm)) / (2.0 * eps as f64);
        let an = g_om[ci] as f64;
        assert!((fd - an).abs() <= 3e-2 + 0.05 * an.abs(), "om[{ci}] an={an:.6} fd={fd:.6}");
    }
    let _ = loss;
}

#[test]
fn utf8_table_rejects_invalid_sequences() {
    let t = Transitions::new();
    assert_eq!(t.next(0, EOS as usize), 0);
    for state in 1..8 {
        assert!(t.next(state, EOS as usize) < 0);
    }
    let bad: Vec<&[u8]> = vec![
        &[0x80][..], &[0xC0, 0x80][..], &[0xED, 0xA0][..], &[0xE0, 0x9F][..],
        &[0xF0, 0x8F][..], &[0xF4, 0x90][..], &[0xF5][..],
    ];
    for raw in bad {
        let mut state = 0usize;
        for &byte in raw {
            let nx = t.next(state, byte as usize);
            if nx < 0 {
                state = usize::MAX;
                break;
            }
            state = nx as usize;
        }
        assert_eq!(state, usize::MAX, "raw {raw:?} must be rejected");
    }
}

#[test]
fn demo_converges_like_upstream() {
    // the upstream gate: 400 steps on the synthetic tasks, held-out exact
    // match. Upstream reports 100% on every lane; this port's RNG produces
    // different synthetic data, so the bar is held-out ≥ 99% total.
    let model = pixel_omni_rs::train::demo_run(400, 42, "/tmp/omni-demo-test");
    let (_nll, held) = pixel_omni_rs::train::evaluate(&model, 42 + 30000, 32);
    let total: usize = held.0.iter().map(|(_, c, _)| c).sum();
    let denom: usize = held.0.iter().map(|(_, _, t)| t).sum();
    println!("held out {} of {}", total, denom);
    assert!(total * 100 >= denom * 99, "held-out accuracy {total}/{denom} below the 99% bar");
}

#[test]
fn batch_sharding_matches_the_unsharded_step() {
    // 3 uneven rows (mixed media + text) so the 2-way split is 2|1 and every
    // row carries a different scored-slot count: the per-shard dlogits must be
    // scaled by the WHOLE batch's count for the shard gradients to sum to the
    // full-batch mean-reduction gradient.
    let cfg = tiny_omni_cfg();
    let mut rng = Rng::new(21);
    let model = Omni::new(cfg.clone(), &mut rng);
    let proc = OmniProcessor::new(cfg);
    let rows = vec![mixed(), vec![Part::Text("a".into())], vec![Part::Text("xyz".into())]];
    let batch = proc.batch(&rows, Some(&["abcdefg", "ab", "日本"])).unwrap();
    let labels = batch.labels.as_deref().unwrap();
    let (sv, meta, b, n) = (&batch.source_values, &batch.source_metadata, batch.batch, batch.positions);
    let (l1, d1, o1) = pixel_omni_rs::train::batch_grads(&model, sv, meta, labels, b, n, 1);
    for shards in [2usize, 3] {
        let (l2, d2, o2) = pixel_omni_rs::train::batch_grads(&model, sv, meta, labels, b, n, shards);
        assert!((l1 - l2).abs() < 1e-6, "loss {l1} vs {l2} ({shards} shards)");
        for (name, a, c) in [("dec", &d1, &d2), ("om", &o1, &o2)] {
            let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = a.iter().zip(c.iter()).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(worst / scale < 1e-5, "{name} grads diverge: {worst} vs scale {scale} ({shards} shards)");
        }
    }
    // the sharded score equals the unsharded forward + loss
    let fwd = model.forward(sv, meta, b, n, Some(labels));
    let (ref_loss, _) = model.loss(&fwd, labels, b, false);
    let s = model.score(sv, meta, b, n, labels);
    assert!((ref_loss - s).abs() < 1e-6, "score {s} vs {ref_loss}");
}
