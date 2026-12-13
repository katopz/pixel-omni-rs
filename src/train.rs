//! Training driver (AdamW + cosine schedule + global grad clipping), the
//! synthetic multimodal demo (upstream `examples/omni_demo.py`) and the CLI.

use crate::data::Rng;
use crate::media::{AudioInput, RgbImage};
use crate::model::adamw_step;
use crate::omni::Omni;
use crate::omni_bwd;
use crate::processor::{OmniProcessor, Part};
use std::path::PathBuf;

// ───────── trainer ─────────

pub struct Trainer {
    pub model: Omni,
    m_dec: Vec<f32>,
    v_dec: Vec<f32>,
    m_om: Vec<f32>,
    v_om: Vec<f32>,
    step: u64,
    pub base_lr: f32,
    pub min_lr: f32,
    pub total_steps: u64,
    /// torch.nn.utils.clip_grad_norm_ bound (1.0 everywhere in upstream).
    pub clip: f32,
}

impl Trainer {
    #[allow(clippy::too_many_arguments)] // explicit hyperparameters keep the demo call sites self-documenting
    pub fn new(model: Omni, base_lr: f32, min_lr: f32, total_steps: u64, weight_decay: f32) -> Self {
        assert!((weight_decay - 0.01).abs() < 1e-9, "adamw_step pins weight decay to 0.01 (upstream default)");
        let n = model.num_params();
        let _ = n;
        Trainer {
            m_dec: vec![0.0; model.dec_p.len()],
            v_dec: vec![0.0; model.dec_p.len()],
            m_om: vec![0.0; model.om.len()],
            v_om: vec![0.0; model.om.len()],
            model,
            step: 0,
            base_lr,
            min_lr,
            total_steps,
            clip: 1.0,
        }
    }

    /// CosineAnnealingLR(T_max=total_steps, eta_min=min_lr).
    pub fn lr(&self) -> f32 {
        let t = self.step.min(self.total_steps) as f64;
        let tm = self.total_steps as f64;
        let d = self.base_lr as f64 - self.min_lr as f64;
        (self.min_lr as f64 + d * (1.0 + (std::f64::consts::PI * t / tm).cos()) / 2.0) as f32
    }

    /// One update on a processed batch. Returns the loss.
    pub fn train_batch(&mut self, sv: &[u8], meta: &[i32], labels: &[i32], b: usize, n: usize) -> f64 {
        let (loss, mut g_dec, mut g_om) = batch_grads(&self.model, sv, meta, labels, b, n, crate::threads());
        assert!(loss.is_finite(), "non-finite loss");
        // global grad clipping over both vectors
        let mut sq = 0.0f64;
        for g in g_dec.iter().chain(g_om.iter()) {
            sq += (*g as f64) * (*g as f64);
        }
        let norm = sq.sqrt();
        if !norm.is_finite() {
            panic!("non-finite gradient norm");
        }
        if norm > self.clip as f64 {
            let s = self.clip / norm as f32;
            for g in g_dec.iter_mut().chain(g_om.iter_mut()) {
                *g *= s;
            }
        }
        self.step += 1;
        let lr = self.lr();
        adamw_step(&mut self.model.dec_p, &g_dec, &mut self.m_dec, &mut self.v_dec, self.step, lr);
        adamw_step(&mut self.model.om, &g_om, &mut self.m_om, &mut self.v_om, self.step, lr);
        loss
    }
}

/// Mean loss + full-batch gradients `(loss, g_dec, g_om)`, batch-sharded over
/// `threads` workers (see [`crate::shard`]): each shard runs forward, loss and
/// backward on its rows with dlogits scaled by the WHOLE batch's scored-slot
/// count, and the shard gradients are summed in shard order.
pub fn batch_grads(
    model: &Omni,
    sv: &[u8],
    meta: &[i32],
    labels: &[i32],
    b: usize,
    n: usize,
    threads: usize,
) -> (f64, Vec<f32>, Vec<f32>) {
    let n_valid = crate::omni::count_scored(labels);
    let inv = if n_valid == 0 { 0.0 } else { 1.0 / n_valid as f32 };
    let (w, t3) = (sv.len() / (b * n), labels.len() / b);
    let ranges = crate::shard::ranges(b, threads);
    let mut parts = crate::shard::run(&ranges, |lo, hi| {
        let sb = hi - lo;
        let (lab, mt) = (&labels[lo * t3..hi * t3], &meta[lo * n * 4..hi * n * 4]);
        let fwd = model.forward(&sv[lo * n * w..hi * n * w], mt, sb, n, Some(lab));
        let (nats, _, dlg) = model.loss_parts(&fwd, lab, sb, true, inv);
        let (g_dec, g_om) = omni_bwd::backward(model, &fwd, mt, dlg, crate::threads());
        (nats, g_dec, g_om)
    })
    .into_iter();
    let (mut nats, mut g_dec, mut g_om) = parts.next().expect("at least one shard");
    for (n2, gd, go) in parts {
        nats += n2;
        crate::kernels::vadd_slice(&mut g_dec, &gd);
        crate::kernels::vadd_slice(&mut g_om, &go);
    }
    let loss = if n_valid == 0 { 0.0 } else { nats / n_valid as f64 };
    (loss, g_dec, g_om)
}

// ───────── synthetic demo data (upstream `cases`) ─────────

/// 16 balanced conditions per group; within a group only one cue changes per
/// bit. The random streams differ from numpy's, so the concrete images /
/// tones / frames differ per run — the task structure is identical.
pub fn cases(seed: u64, test: bool) -> Vec<(&'static str, Vec<Part>, String)> {
    let mut rng = Rng::new(seed);
    let number = rng.below(50) + usize::from(test) * 50;
    let mut rows: Vec<(&'static str, Vec<Part>, String)> = Vec::new();
    for letter in ["A", "Z"] {
        rows.push(("text", vec![Part::Text(format!("{letter}{number:02}"))], letter.to_string()));
    }
    let mut colors: Vec<Part> = Vec::new();
    for c in [0usize, 2] {
        let mut data = Vec::with_capacity(16 * 16 * 3);
        for _ in 0..16 * 16 {
            for ch in 0..3 {
                data.push(if ch == c { (164 + rng.below(92)) as u8 } else { rng.below(45) as u8 });
            }
        }
        colors.push(Part::Image(RgbImage::new(16, 16, data).unwrap()));
    }
    let phase = {
        let u = (rng.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0);
        u * 2.0 * std::f64::consts::PI
    };
    let amplitude = 0.4 + (rng.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0) * 0.55;
    let mut signals: Vec<Part> = Vec::new();
    for frequency in [500.0f64, 2000.0] {
        let mut wave = Vec::with_capacity(384);
        for i in 0..384 {
            let t = i as f64 / 16000.0;
            wave.push((amplitude * (2.0 * std::f64::consts::PI * frequency * t + phase).sin()) as f32);
        }
        signals.push(Part::Audio(AudioInput::F32(wave), 16000));
    }
    let mut frame = |lo: usize, hi: usize| {
        let mut data = Vec::with_capacity(16 * 16 * 3);
        for _ in 0..16 * 16 {
            for _ in 0..3 {
                data.push((lo + rng.below(hi - lo)) as u8);
            }
        }
        RgbImage::new(16, 16, data).unwrap()
    };
    let dark = frame(0, 70);
    let light = frame(185, 256);
    let clips = [
        Part::Video(vec![light.clone(), dark.clone()]), // brightening → 明
        Part::Video(vec![dark, light]),                 // darkening → 暗
    ];
    for (parts, target) in [
        (vec![colors[0].clone()], "赤"),
        (vec![colors[1].clone()], "青"),
        (vec![signals[0].clone()], "低"),
        (vec![signals[1].clone()], "高"),
        (vec![clips[0].clone()], "暗"),
        (vec![clips[1].clone()], "明"),
    ] {
        let kind = match parts[0] {
            Part::Image(_) => "image",
            Part::Audio(..) => "audio",
            Part::Video(_) => "video",
            _ => unreachable!(),
        };
        rows.push((kind, parts, target.to_string()));
    }
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                rows.push((
                    "mixed",
                    vec![
                        Part::Text("全部".to_string()),
                        colors[i].clone(),
                        signals[j].clone(),
                        clips[k].clone(),
                    ],
                    ["赤", "青"][i].to_string() + ["低", "高"][j] + ["暗", "明"][k],
                ));
            }
        }
    }
    rows.shrink_to_fit();
    rows
}

// ───────── demo run (upstream `run`) ─────────

pub struct EvalCounts(pub Vec<(String, usize, usize)>); // kind, correct, total

impl EvalCounts {
    fn get(&mut self, kind: &str) -> &mut (String, usize, usize) {
        if let Some(i) = self.0.iter().position(|(k, _, _)| k == kind) {
            &mut self.0[i]
        } else {
            self.0.push((kind.to_string(), 0, 0));
            self.0.last_mut().unwrap()
        }
    }
    pub fn line(&self) -> String {
        let mut s = String::from("{");
        for (i, (k, c, t)) in self.0.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("'{k}': [{c}, {t}]"));
        }
        s.push('}');
        s
    }
}

pub fn evaluate(model: &Omni, seed: u64, groups: usize) -> (f64, EvalCounts) {
    let proc = OmniProcessor::new(model.cfg.clone());
    let mut counts = EvalCounts(Vec::new());
    let mut loss_sum = 0.0f64;
    let mut size = 0usize;
    for g in 0..groups {
        let rows = cases(seed + 10000 + g as u64, true);
        let parts: Vec<Vec<Part>> = rows.iter().map(|(_, p, _)| p.clone()).collect();
        let targets: Vec<&str> = rows.iter().map(|(_, _, t)| t.as_str()).collect();
        let batch = proc.batch(&parts, Some(&targets)).expect("demo batch");
        {
            let fwd = model.forward(&batch.source_values, &batch.source_metadata, batch.batch, batch.positions, batch.labels.as_deref());
            let (loss, _dlg) = model.loss(&fwd, batch.labels.as_deref().unwrap(), batch.batch, false);
            let n = batch.labels.as_ref().unwrap().iter().filter(|&&v| v != crate::utf8::IGNORE).count();
            loss_sum += loss * n as f64;
            size += n;
        }
        let answers = model.generate_text(
            &batch.source_values,
            &batch.source_metadata,
            batch.batch,
            batch.positions,
            Some(13),
            false,
            1.0,
            0,
            &mut Rng::new(0x0E0A1_u64),
        );
        for ((kind, _, target), answer) in rows.iter().zip(answers.iter()) {
            let e = counts.get(kind);
            e.1 += usize::from(answer == target);
            e.2 += 1;
        }
    }
    (loss_sum / size as f64, counts)
}

fn demo_cfg() -> crate::omni::OmniConfig {
    crate::omni::OmniConfig {
        hidden_size: 64,
        intermediate_size: 128,
        num_attention_heads: 4,
        num_hidden_layers: 1,
        num_encoder_layers: 2,
        max_source_patches: 128,
        max_position_embeddings: 32,
        image_size: 16,
        patch_size: 8,
        max_frames: 2,
        ..Default::default()
    }
}

/// The CPU demo: synthetic multimodal data, `steps` AdamW updates, eval
/// before/after + held-out groups. Prints progress; returns the model.
pub fn demo_run(steps: usize, seed: u64, output: &str) -> Omni {
    assert!((1..=10000).contains(&steps), "Use 1..10000 steps to keep the validation seeds separate");
    let cfg = demo_cfg();
    let mut rng = Rng::new(seed);
    let model = Omni::new(cfg, &mut rng);
    println!("{} parameters", model.num_params());
    let (_nll_before, before) = evaluate(&model, seed, 16);
    println!("before {}", before.line());
    let mut trainer = Trainer::new(model, 0.002, 0.0001, steps as u64, 0.01);
    let proc = OmniProcessor::new(trainer.model.cfg.clone());
    let start = std::time::Instant::now();
    for step in 0..steps {
        let rows = cases(seed + step as u64, false);
        let parts: Vec<Vec<Part>> = rows.iter().map(|(_, p, _)| p.clone()).collect();
        let targets: Vec<&str> = rows.iter().map(|(_, _, t)| t.as_str()).collect();
        let batch = proc.batch(&parts, Some(&targets)).expect("demo batch");
        let loss = trainer.train_batch(
            &batch.source_values,
            &batch.source_metadata,
            batch.labels.as_deref().unwrap(),
            batch.batch,
            batch.positions,
        );
        if step == 0 || (step + 1) % 50 == 0 || step + 1 == steps {
            println!("step {:4} | loss {:.5}", step + 1, loss);
        }
    }
    println!("training_seconds {:.3}", start.elapsed().as_secs_f64());
    let model = trainer.model;
    let (_nll, after) = evaluate(&model, seed, 16);
    println!("after {}", after.line());
    let (held_nll, held) = evaluate(&model, seed + 30000, 32);
    println!("held out {}", held.line());
    // upstream omni_demo.py's `held_out.mean_nll_including_eos` (same definition)
    println!("held_out_mean_nll_including_eos {held_nll:.6}");
    match crate::checkpoint::save_to_dir(&model, &PathBuf::from(output)) {
        Ok(p) => println!("saved {}", p.display()),
        Err(e) => println!("save failed: {e}"),
    }
    model
}

// ───────── CLI ─────────

fn usage() {
    println!(
        "pixel-omni — tokenizer-free UTF-8 text from text/images/audio/video\n\
         \x20 usage:\n\
         \x20   pixel-omni demo [--steps N] [--seed N] [--output DIR]\n\
         \x20   pixel-omni ask --model DIR --text \"...\"\n\
         \x20   pixel-omni train --data train.jsonl --output DIR [--steps N]\n\
         \x20   pixel-omni bench\n\
         \x20   pixel-omni --gradcheck | --gradcheck-full | --gradcheck-omni | --selftest\n\
         \x20 env: THREADS=n  PIXEL_GEMM=accelerate|metal  PIXEL_PHASES=1"
    );
}

fn arg_of(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// Train on a JSONL of `{"inputs":[{"text": "..."}...], "target": "..."}` rows
/// (media FILE parts are refused loud in this zero-dependency port; the
/// library API takes in-memory images/audio/frames).
fn cli_train(args: &[String]) -> Result<(), String> {
    let data = arg_of(args, "--data").ok_or("--data is required")?;
    let output = arg_of(args, "--output").ok_or("--output is required")?;
    let steps: usize = arg_of(args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(1000);
    let lr: f32 = arg_of(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(3e-4);
    let batch_size: usize = arg_of(args, "--batch-size").and_then(|v| v.parse().ok()).unwrap_or(4);
    let seed: u64 = arg_of(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
    let raw = std::fs::read_to_string(&data).map_err(|e| e.to_string())?;
    let mut rows: Vec<(Vec<Part>, String)> = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        // minimal JSON scan: "inputs" array of {"text": ...} parts + "target"
        let row = parse_jsonl_row(line)
            .map_err(|e| format!("{data} line {}: {e}", line_no + 1))?;
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(format!("{data} contains no samples"));
    }
    let cfg = crate::omni::OmniConfig {
        hidden_size: 256,
        num_hidden_layers: 4,
        num_attention_heads: 8,
        intermediate_size: 1024,
        num_encoder_layers: 3,
        max_position_embeddings: 128,
        max_source_patches: 1024,
        ..Default::default()
    };
    let mut rng = Rng::new(seed);
    let model = Omni::new(cfg, &mut rng);
    let mut trainer = Trainer::new(model, lr, lr, steps as u64, 0.01);
    let proc = OmniProcessor::new(trainer.model.cfg.clone());
    let mut rng2 = Rng::new(seed ^ 0x9E3779B97F4A7C15);
    for step in 0..steps {
        let mut parts = Vec::with_capacity(batch_size);
        let mut targets = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let (p, t) = &rows[rng2.below(rows.len())];
            parts.push(p.clone());
            targets.push(t.as_str());
        }
        let batch = proc.batch(&parts, Some(&targets))?;
        let loss = trainer.train_batch(&batch.source_values, &batch.source_metadata, batch.labels.as_deref().unwrap(), batch.batch, batch.positions);
        if step == 0 || (step + 1) % 25 == 0 || step + 1 == steps {
            println!("{}/{}  loss {loss:.5}", step + 1, steps);
        }
    }
    crate::checkpoint::save_to_dir(&trainer.model, &PathBuf::from(&output))?;
    println!("saved {}", output);
    Ok(())
}

/// Minimal JSONL row parser for the text-only training lane (no deps).
fn parse_jsonl_row(line: &str) -> Result<(Vec<Part>, String), String> {
    let has = |s: &str, needle: &str| s.contains(needle);
    if !has(line, "\"inputs\"") || !has(line, "\"target\"") {
        return Err("expected inputs and target".into());
    }
    // split on the parts' "text" keys
    let mut parts = Vec::new();
    let mut rest = line;
    while let Some(i) = rest.find("\"text\"") {
        let after = &rest[i + 6..];
        let colon = after.find(':').ok_or("bad text part")?;
        let after = &after[colon + 1..];
        let start = after.find('"').ok_or("bad text part")?;
        let after = &after[start + 1..];
        let end = after.find('"').ok_or("bad text part")?;
        parts.push(Part::Text(after[..end].replace("\\\"", "\"").replace("\\\\", "\\")));
        rest = &after[end + 1..];
    }
    if parts.is_empty() {
        return Err("expected nonempty inputs".into());
    }
    let ti = line.rfind("\"target\"").ok_or("expected target")?;
    let after = &line[ti..];
    let start = after.find(':').ok_or("bad target")?;
    let after = &after[start + 1..];
    let start = after.find('"').ok_or("bad target")?;
    let after = &after[start + 1..];
    let end = after.find('"').ok_or("bad target")?;
    Ok((parts, after[..end].to_string()))
}

fn cli_ask(args: &[String]) -> Result<(), String> {
    let model_dir = arg_of(args, "--model").ok_or("--model is required")?;
    let text = arg_of(args, "--text");
    let image = arg_of(args, "--image");
    let audio = arg_of(args, "--audio");
    let video = arg_of(args, "--video");
    if image.is_some() || audio.is_some() || video.is_some() {
        return Err("media FILE inputs are not supported by this zero-dependency port; use --text or the library API with in-memory media".into());
    }
    let text = text.ok_or("--text is required")?;
    let model = crate::checkpoint::load_from_dir(&PathBuf::from(&model_dir))?;
    let proc = OmniProcessor::new(model.cfg.clone());
    let batch = proc.batch(&[vec![Part::Text(text)]], None)?;
    let answers = model.generate_text(&batch.source_values, &batch.source_metadata, 1, batch.positions, None, false, 1.0, 0, &mut Rng::new(1));
    println!("{}", answers[0]);
    Ok(())
}

pub fn cli_main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--gradcheck") {
        crate::check::gradcheck(crate::threads());
        return;
    }
    if args.iter().any(|a| a == "--gradcheck-full") {
        crate::check::gradcheck_full(crate::model::Kind::Rgb, crate::threads());
        return;
    }
    if args.iter().any(|a| a == "--gradcheck-omni") {
        crate::check::gradcheck_omni(crate::threads());
        return;
    }
    if args.iter().any(|a| a == "--selftest") {
        crate::check::selftest(crate::threads());
        return;
    }
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let res = match mode {
        "demo" => {
            let steps: usize = arg_of(&args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(400);
            let seed: u64 = arg_of(&args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
            let output = arg_of(&args, "--output").unwrap_or_else(|| "omni-demo".into());
            demo_run(steps, seed, &output);
            Ok(())
        }
        "ask" => cli_ask(&args),
        "train" => cli_train(&args),
        "bench" => crate::bench::run(),
        "" | "--help" | "-h" => {
            usage();
            Ok(())
        }
        other => {
            usage();
            Err(format!("unknown mode: {other}"))
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}
