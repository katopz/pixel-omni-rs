//! The Omni model: a bidirectional source encoder + cross-attention over the
//! autoregressive Pixel decoder. Port of `pixel_omni/omni.py`.
//!
//! Text packing: up to `text_patch_pixels` RGB triples (24 bytes by default)
//! per encoder position, byte identities re-embedded beside the raw RGB
//! values. Media: 8×8 RGB patches, PCM16 audio bytes, sampled video frames.
//! Scores: per channel, 256 byte classes + one EOS class.
//!
//! Teacher forcing (upstream): the decoder input is `[zeros] + labels[:, :-1]`
//! (T positions for T label rows); G/B condition on the observed label bytes
//! (clamped), so an EOS or ignored slot conditions through its clamp — its
//! own scores there are never CE-scored when the target is IGNORE, and
//! `test_teacher_forcing_matches_one_triple_at_a_time` pins the behaviour.

use crate::data::Rng;
use crate::gemm::{gemm_nn, gemm_nt};
use crate::kernels::{
    argmax_row, bias_rows, gelu_inplace, layernorm_fwd, masked_softmax_scaled,
    softmax_row, vadd_slice,
};
use crate::model::{
    init_params as dec_init, BkCache, GenOptions, Layout,
};
use crate::utf8::{decode_stream, Transitions, EOS, IGNORE};

// ───────── config ─────────

#[derive(Clone, Debug)]
pub struct OmniConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_encoder_layers: usize,
    pub max_source_patches: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub max_frames: usize,
    pub sample_rate: u32,
    pub text_patch_pixels: usize,
    pub layer_norm_eps: f32,
}

impl Default for OmniConfig {
    fn default() -> Self {
        OmniConfig {
            hidden_size: 384,
            num_hidden_layers: 6,
            num_attention_heads: 6,
            intermediate_size: 1536,
            max_position_embeddings: 1024,
            num_encoder_layers: 2,
            max_source_patches: 1024,
            image_size: 32,
            patch_size: 8,
            max_frames: 4,
            sample_rate: 16000,
            text_patch_pixels: 8,
            layer_norm_eps: 1e-5,
        }
    }
}

impl OmniConfig {
    /// Upstream validation (`OmniPixelConfig.__init__`). The dropout rates
    /// are absent: this port supports the upstream default (0.0) only.
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("intermediate_size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("num_encoder_layers", self.num_encoder_layers),
            ("max_source_patches", self.max_source_patches),
            ("image_size", self.image_size),
            ("patch_size", self.patch_size),
            ("max_frames", self.max_frames),
            ("text_patch_pixels", self.text_patch_pixels),
        ] {
            if v == 0 {
                return Err(format!("{name} must be a positive integer"));
            }
        }
        if self.sample_rate == 0 {
            return Err("sample_rate must be a positive integer".into());
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err("hidden_size must be divisible by num_attention_heads".into());
        }
        if !self.image_size.is_multiple_of(self.patch_size) || !self.patch_size.is_multiple_of(2) {
            return Err("patch_size must be even and divide image_size".into());
        }
        if self.text_patch_pixels > self.patch_size * self.patch_size {
            return Err("A text patch must fit inside a media patch".into());
        }
        Ok(())
    }
}

/// Per-byte text-embedding width (upstream hard-codes `nn.Embedding(256, 8)`,
/// independent of text_patch_pixels).
pub const TEXT_EMB_DIM: usize = 8;

fn media_w_of(cfg: &OmniConfig) -> usize {
    3 * cfg.patch_size * cfg.patch_size
}

// ───────── layout ─────────

/// Named offsets into the flat Omni parameter vector (everything except the
/// decoder, which keeps its own pixel `Layout` + vector).
#[derive(Clone, Debug)]
pub struct OmniOffs {
    pub media_w: usize,
    pub media_b: usize,
    pub tc: usize, // text_channels [256, 8] (upstream hard-codes the dim)
    pub tp_w: usize,
    pub tp_b: usize,
    pub wf: usize, // waveform [media_w/2, h], no bias
    pub kind: usize,
    pub length: usize,
    pub start: usize,
    pub frame: usize,
    pub pos: usize, // encoder position [max_src, h]
    pub enc: usize, // first encoder layer base (pixel-block slot order)
    pub mn_w: usize,
    pub mn_b: usize,
    pub kv: usize, // [2h, h], no bias
    pub q: usize,  // [h, h], no bias
    pub o: usize,  // [h, h], no bias
    pub fln_w: usize,
    pub fln_b: usize,
    pub f1w: usize,
    pub f1b: usize,
    pub f2w: usize,
    pub f2b: usize,
    pub fin_w: usize,
    pub fin_b: usize,
    pub stop: [usize; 3],
    pub total: usize,
}

#[derive(Clone)]
pub struct OmniLayout {
    pub cfg: OmniConfig,
    pub dec: Layout,
    pub h: usize,
    pub heads: usize,
    pub dh: usize,
    pub ffn: usize,
    pub text_w: usize,
    pub media_w: usize,
    pub tp_in: usize, // 9 * text_w
    pub wf_in: usize, // media_w / 2
    pub offs: OmniOffs,
    /// per-encoder-layer byte stride of the 12 pixel-block slots
    enc_stride: usize,
}

impl OmniLayout {
    pub fn new(cfg: OmniConfig) -> Self {
        cfg.validate().expect("invalid OmniConfig");
        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let dec = Layout::with_layers(
            crate::model::Kind::Rgb,
            0,
            cfg.intermediate_size,
            cfg.max_position_embeddings,
            cfg.num_hidden_layers,
            h,
        );
        let text_w = 3 * cfg.text_patch_pixels;
        let media_w = media_w_of(&cfg);
        let tp_in = 9 * text_w;
        let wf_in = media_w / 2;
        let ffn = cfg.intermediate_size;
        let enc_stride = h + h + 3 * h * h + h * h + h + h + ffn * h + ffn + h * ffn + h;
        let mut cur = 0usize;
        macro_rules! push {
            ($len:expr) => {{
                let o = cur;
                cur += $len;
                o
            }};
        }
        let o_media_w = push!(h * media_w);
        let o_media_b = push!(h);
        let o_tc = push!(256 * TEXT_EMB_DIM);
        let o_tp_w = push!(tp_in * h);
        let o_tp_b = push!(h);
        let o_wf = push!(wf_in * h);
        let o_kind = push!(4 * h);
        let o_length = push!((media_w + 1) * h);
        let o_start = push!(2 * h);
        let o_frame = push!((cfg.max_frames + 1) * h);
        let o_pos = push!(cfg.max_source_patches * h);
        let o_enc = push!(0);
        cur += cfg.num_encoder_layers * enc_stride;
        let o_mn_w = push!(h);
        let o_mn_b = push!(h);
        let o_kv = push!(2 * h * h);
        let o_q = push!(h * h);
        let o_o = push!(h * h);
        let o_fln_w = push!(h);
        let o_fln_b = push!(h);
        let o_f1w = push!(ffn * h);
        let o_f1b = push!(ffn);
        let o_f2w = push!(h * ffn);
        let o_f2b = push!(h);
        let o_fin_w = push!(h);
        let o_fin_b = push!(h);
        let mut stop = [0usize; 3];
        for s in &mut stop {
            *s = push!(h + 1);
        }
        let offs = OmniOffs {
            media_w: o_media_w,
            media_b: o_media_b,
            tc: o_tc,
            tp_w: o_tp_w,
            tp_b: o_tp_b,
            wf: o_wf,
            kind: o_kind,
            length: o_length,
            start: o_start,
            frame: o_frame,
            pos: o_pos,
            enc: o_enc,
            mn_w: o_mn_w,
            mn_b: o_mn_b,
            kv: o_kv,
            q: o_q,
            o: o_o,
            fln_w: o_fln_w,
            fln_b: o_fln_b,
            f1w: o_f1w,
            f1b: o_f1b,
            f2w: o_f2w,
            f2b: o_f2b,
            fin_w: o_fin_w,
            fin_b: o_fin_b,
            stop,
            total: cur,
        };
        OmniLayout {
            cfg,
            dec,
            h,
            heads,
            dh: h / heads,
            ffn,
            text_w,
            media_w,
            tp_in,
            wf_in,
            offs,
            enc_stride,
        }
    }

    /// Slot offsets (start, len) of encoder layer `li`, pixel-block order:
    /// ln1w ln1b qkvw qkvb projw projb ln2w ln2b f1w f1b f2w f2b.
    pub fn enc_slots(&self, li: usize) -> [(usize, usize); 12] {
        let h = self.h;
        let ffn = self.ffn;
        let b = self.offs.enc + li * self.enc_stride;
        [
            (b, h),
            (b + h, h),
            (b + 2 * h, 3 * h * h),
            (0, 0),
            (b + 2 * h + 3 * h * h, h * h),
            (0, 0),
            (b + 2 * h + 3 * h * h + h * h, h),
            (b + 2 * h + 3 * h * h + h * h + h, h),
            (b + 2 * h + 3 * h * h + h * h + 2 * h, ffn * h),
            (b + 2 * h + 3 * h * h + h * h + 2 * h + ffn * h, ffn),
            (b + 2 * h + 3 * h * h + h * h + 2 * h + ffn * h + ffn, h * ffn),
            (b + 2 * h + 3 * h * h + h * h + 2 * h + ffn * h + ffn + h * ffn, h),
        ]
    }

    pub fn cond_r_off(&self) -> usize {
        let head_base = 5 + self.dec.layers * 12;
        self.dec.off(head_base + 6)
    }
    pub fn cond_g_off(&self) -> usize {
        let head_base = 5 + self.dec.layers * 12;
        self.dec.off(head_base + 7)
    }
}

// ───────── init ─────────

impl OmniLayout {
    fn fill(&self, om: &mut [f32], rng: &mut Rng, at: usize, len: usize, class: char) {
        match class {
            'w' => {
                let v = rng.normal_vec(len, 0.02);
                om[at..at + len].copy_from_slice(&v);
            }
            'o' => om[at..at + len].fill(1.0),
            _ => {}
        }
    }
}

/// Initialize the Omni parameters (decoder params separately via
/// `dec_init`). Upstream `_init_weights`: Linear/Embedding normal(0.02),
/// LayerNorm ones/zeros.
pub fn init_omni(l: &OmniLayout, rng: &mut Rng) -> Vec<f32> {
    let mut om = vec![0.0f32; l.offs.total];
    let h = l.h;
    let ffn = l.ffn;
    l.fill(&mut om, rng, l.offs.media_w, h * l.media_w, 'w');
    l.fill(&mut om, rng, l.offs.media_b, h, 'z');
    l.fill(&mut om, rng, l.offs.tc, 256 * l.text_w, 'w');
    l.fill(&mut om, rng, l.offs.tp_w, l.tp_in * h, 'w');
    l.fill(&mut om, rng, l.offs.tp_b, h, 'z');
    l.fill(&mut om, rng, l.offs.wf, l.wf_in * h, 'w');
    for (at, len) in [
        (l.offs.kind, 4 * h),
        (l.offs.length, (l.media_w + 1) * h),
        (l.offs.start, 2 * h),
        (l.offs.frame, (l.cfg.max_frames + 1) * h),
        (l.offs.pos, l.cfg.max_source_patches * h),
    ] {
        l.fill(&mut om, rng, at, len, 'w');
    }
    for li in 0..l.cfg.num_encoder_layers {
        let s = l.enc_slots(li);
        let classes = ['o', 'z', 'w', 'z', 'w', 'z', 'o', 'z', 'w', 'z', 'w', 'z'];
        for (i, &(at, len)) in s.iter().enumerate() {
            if len == 0 {
                continue;
            }
            l.fill(&mut om, rng, at, len, classes[i]);
        }
    }
    l.fill(&mut om, rng, l.offs.mn_w, h, 'o');
    l.fill(&mut om, rng, l.offs.mn_b, h, 'z');
    l.fill(&mut om, rng, l.offs.kv, 2 * h * h, 'w');
    l.fill(&mut om, rng, l.offs.q, h * h, 'w');
    l.fill(&mut om, rng, l.offs.o, h * h, 'w');
    l.fill(&mut om, rng, l.offs.fln_w, h, 'o');
    l.fill(&mut om, rng, l.offs.fln_b, h, 'z');
    l.fill(&mut om, rng, l.offs.f1w, ffn * h, 'w');
    l.fill(&mut om, rng, l.offs.f1b, ffn, 'z');
    l.fill(&mut om, rng, l.offs.f2w, h * ffn, 'w');
    l.fill(&mut om, rng, l.offs.f2b, h, 'z');
    l.fill(&mut om, rng, l.offs.fin_w, h, 'o');
    l.fill(&mut om, rng, l.offs.fin_b, h, 'z');
    for s in l.offs.stop {
        l.fill(&mut om, rng, s, h, 'w');
        l.fill(&mut om, rng, s + h, 1, 'z');
    }
    om
}

// ───────── caches ─────────

pub struct EncCache {
    pub x_in: Vec<f32>,
    pub n1: Vec<f32>,
    pub qkv: Vec<f32>,
    pub probs: Vec<f32>, // [b * heads * n * n] full-width (masked entries zero)
    pub attn: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub n2: Vec<f32>,
    pub f1: Vec<f32>,
    pub f1pre: Vec<f32>,
}

/// The encoded source: projected K/V rows + key mask + full encoder caches
/// for the backward pass.
pub struct Memory {
    pub b: usize,
    pub n: usize,
    pub h: usize,
    pub heads: usize,
    /// key rows [b * heads * n * dh]
    pub k: Vec<f32>,
    /// value rows [b * heads * n * dh]
    pub v: Vec<f32>,
    /// per-batch-row key validity [b * n]
    pub mask: Vec<bool>,
    pub enc: Vec<EncCache>,
    pub h_enc: Vec<f32>,
    pub mn: Vec<f32>,
}

pub struct CrossCache {
    pub tq: usize,
    pub q_in: Vec<f32>,
    pub probs: Vec<f32>, // [b * heads * tq * n]
    pub attn_out: Vec<f32>,
    pub resid: Vec<f32>,
    pub ff_in: Vec<f32>,
    pub ff_pre: Vec<f32>,
    pub ff_mid: Vec<f32>,
    pub ff_out: Vec<f32>,
    pub h_out: Vec<f32>,
}

/// Cached source-embedding intermediates the backward pass consumes.
pub struct SrcCache {
    pub width: usize,        // actual source row width (text_w on the fast path)
    pub values: Vec<f32>,    // scaled+masked source bytes [b*n][width]
    pub text_in: Vec<f32>,   // text-projection input rows [b*n][tp_in]
    pub ids: Vec<u8>,        // text byte ids [b*n][text_w]
    pub active: Vec<bool>,   // per-byte activity [b*n][width]
    pub audio_rows: Vec<usize>,
    pub pcm: Vec<f32>,       // [n_audio][wf_in]
    pub features: Vec<f32>,  // |waveform(pcm)| [n_audio][h]
}

pub struct OmniFwd {
    pub memory: Memory,
    pub src: SrcCache,
    pub t1: usize,
    pub prev: Vec<u8>, // [b * t1 * 3]
    pub dec_blocks: Vec<BkCache>,
    pub dec_xf: Vec<f32>,
    pub cross: CrossCache,
    /// hidden inputs to the score heads per channel: h (R), h1 (G), h2 (B)
    pub h0: Vec<f32>,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    /// conditioning choices per row (clamped byte indices)
    pub c_r: Vec<u8>,
    pub c_g: Vec<u8>,
    /// per-channel score tensors [b * t1 * 257]
    pub scores: [Vec<f32>; 3],
}

// ───────── model ─────────

#[derive(Clone)]
pub struct Omni {
    pub cfg: OmniConfig,
    pub layout: OmniLayout,
    pub dec_p: Vec<f32>,
    pub om: Vec<f32>,
}

impl Omni {
    pub fn new(cfg: OmniConfig, rng: &mut Rng) -> Self {
        let layout = OmniLayout::new(cfg.clone());
        let dec_p = dec_init(&layout.dec, rng);
        let om = init_omni(&layout, rng);
        Omni { cfg, layout, dec_p, om }
    }

    pub fn num_params(&self) -> usize {
        self.layout.dec.total + self.layout.offs.total
    }

    /// Channel c's 257 scores for hidden rows: [channel head (256) | stop (1)].
    pub fn score_channel(&self, c: usize, hidden: &[f32]) -> Vec<f32> {
        let l = &self.layout;
        let h = l.h;
        let m = hidden.len() / h;
        let head_base = 5 + l.dec.layers * 12;
        let hwi = l.dec.off(head_base + c * 2);
        let hbi = l.dec.off(head_base + c * 2 + 1);
        let mut lg = vec![0.0f32; m * 256];
        gemm_nt(hidden, &self.dec_p[hwi..hwi + 256 * h], m, h, 256, &mut lg, crate::threads());
        bias_rows(&mut lg, 256, &self.dec_p[hbi..hbi + 256]);
        let s = l.offs.stop[c];
        let mut st = vec![0.0f32; m];
        gemm_nt(hidden, &self.om[s..s + h], m, h, 1, &mut st, crate::threads());
        let bias = self.om[s + h];
        for v in st.iter_mut() {
            *v += bias;
        }
        let mut out = vec![0.0f32; m * 257];
        for r in 0..m {
            out[r * 257..r * 257 + 256].copy_from_slice(&lg[r * 256..(r + 1) * 256]);
            out[r * 257 + 256] = st[r];
        }
        out
    }

    /// Encode the source (upstream `encode`): embedded positions, masked
    /// bidirectional blocks, projected K/V + the key mask.
    #[allow(clippy::needless_range_loop)] // deliberate: needless_range_loop flagged here
    #[allow(clippy::needless_range_loop)] // deliberate: needless_range_loop flagged here
    pub fn encode_source(&self, sv: &[u8], meta: &[i32], b: usize, n: usize) -> (Memory, SrcCache) {
        let l = &self.layout;
        let h = l.h;
        // the source row width comes from the input: text_width on the fast
        // (all-text) path, media width on the general path (upstream accepts
        // both spellings)
        assert!(n > 0 && b > 0, "Empty batch or source length out of bounds");
        let width = sv.len() / (b * n);
        let text_w = l.text_w;
        assert!(
            width == text_w || width == l.media_w,
            "Expected packed uint8 source_values [B,N,patch_bytes]"
        );
        let general = width == l.media_w;
        assert_eq!(sv.len(), b * n * width, "source_values shape");
        assert_eq!(meta.len(), b * n * 4, "source_metadata shape");
        let mut mask = vec![false; b * n];
        let mut kinds = vec![0i32; b * n];
        for i in 0..b * n {
            let kind = meta[i * 4];
            let length = meta[i * 4 + 1];
            kinds[i] = kind;
            mask[i] = length > 0;
            let mut invalid = length < 0 || length > width as i32;
            if kind == crate::processor::TEXT {
                invalid |= length > text_w as i32;
            }
            if !general && kind != crate::processor::TEXT {
                invalid = true;
            }
            if invalid {
                panic!("Invalid metadata or all-padding source");
            }
        }
        for i in 0..b {
            if !mask[i * n..(i + 1) * n].iter().any(|&m| m) {
                panic!("Invalid metadata or all-padding source");
            }
        }
        // scaled+masked values, byte ids, activity mask
        let mut values = vec![0.0f32; b * n * width];
        let mut active = vec![false; b * n * width];
        for i in 0..b * n {
            let length = meta[i * 4 + 1] as usize;
            for j in 0..width {
                if j < length {
                    active[i * width + j] = true;
                    values[i * width + j] = sv[i * width + j] as f32 / 127.5 - 1.0;
                }
            }
        }
        let mut ids = vec![0u8; b * n * text_w];
        let mut text_in = vec![0.0f32; b * n * l.tp_in];
        for i in 0..b * n {
            let base = i * l.tp_in;
            for j in 0..text_w {
                ids[i * text_w + j] = sv[i * width + j];
                text_in[base + j] = values[i * width + j];
                if active[i * width + j] {
                    let src = l.offs.tc + ids[i * text_w + j] as usize * TEXT_EMB_DIM;
                    text_in[base + text_w + j * TEXT_EMB_DIM..base + text_w + (j + 1) * TEXT_EMB_DIM]
                        .copy_from_slice(&self.om[src..src + TEXT_EMB_DIM]);
                }
            }
        }
        let mut x = vec![0.0f32; b * n * h];
        gemm_nt(&text_in, &self.om[l.offs.tp_w..l.offs.tp_w + l.tp_in * h], b * n, l.tp_in, h, &mut x, crate::threads());
        bias_rows(&mut x, h, &self.om[l.offs.tp_b..l.offs.tp_b + h]);
        let mut pcm = Vec::new();
        let mut features = Vec::new();
        let mut audio_rows: Vec<usize> = Vec::new();
        if general {
            let mut media_out = vec![0.0f32; b * n * h];
            gemm_nt(&values, &self.om[l.offs.media_w..l.offs.media_w + width * h], b * n, width, h, &mut media_out, crate::threads());
            bias_rows(&mut media_out, h, &self.om[l.offs.media_b..l.offs.media_b + h]);
            for i in 0..b * n {
                if kinds[i] == crate::processor::AUDIO && mask[i] {
                    audio_rows.push(i);
                }
            }
            if !audio_rows.is_empty() {
                pcm = vec![0.0f32; audio_rows.len() * l.wf_in];
                features = vec![0.0f32; audio_rows.len() * h];
                for (r, &i) in audio_rows.iter().enumerate() {
                    let length = meta[i * 4 + 1] as usize;
                    for s in 0..l.wf_in {
                        let lo = if 2 * s < length { sv[i * width + 2 * s] as f32 } else { 0.0 };
                        let hi = if 2 * s + 1 < length { sv[i * width + 2 * s + 1] as f32 } else { 0.0 };
                        pcm[r * l.wf_in + s] =
                            (lo + 256.0 * hi - 65536.0 * f32::from(hi >= 128.0)) / 32768.0;
                    }
                }
                gemm_nt(&pcm, &self.om[l.offs.wf..l.offs.wf + l.wf_in * h], audio_rows.len(), l.wf_in, h, &mut features, crate::threads());
                for v in features.iter_mut() {
                    *v = v.abs();
                }
            }
            for i in 0..b * n {
                if kinds[i] != crate::processor::TEXT {
                    let row = &mut x[i * h..(i + 1) * h];
                    row.copy_from_slice(&media_out[i * h..(i + 1) * h]);
                    if kinds[i] == crate::processor::AUDIO && mask[i] {
                        let r = audio_rows.iter().position(|&a| a == i).unwrap();
                        for (j, f) in features[r * h..(r + 1) * h].iter().enumerate() {
                            row[j] += f;
                        }
                    }
                }
            }
        }
        // metadata + position embeddings
        for i in 0..b * n {
            let (kind, length, start, frame) = (
                meta[i * 4] as usize,
                meta[i * 4 + 1] as usize,
                meta[i * 4 + 2] as usize,
                meta[i * 4 + 3] as usize,
            );
            let row = &mut x[i * h..(i + 1) * h];
            for (at, idx) in [
                (l.offs.kind, kind),
                (l.offs.length, length.min(l.media_w)),
                (l.offs.start, start),
                (l.offs.frame, frame),
            ] {
                let e = at + idx * h;
                for j in 0..h {
                    row[j] += self.om[e + j];
                }
            }
            let n_i = i % n;
            let e = l.offs.pos + n_i * h;
            for j in 0..h {
                row[j] += self.om[e + j];
            }
        }
        // masked bidirectional encoder blocks
        let mut enc: Vec<EncCache> = Vec::with_capacity(l.cfg.num_encoder_layers);
        let mut he = x;
        for li in 0..l.cfg.num_encoder_layers {
            let (cache, out) = enc_block_fwd(l, &self.om, li, he, &mask, b, n);
            enc.push(cache);
            he = out;
        }
        let mut mn = he.clone();
        layernorm_fwd(&mut mn, &self.om[l.offs.mn_w..l.offs.mn_w + h], &self.om[l.offs.mn_b..l.offs.mn_b + h], h, l.cfg.layer_norm_eps);
        let mut kv_out = vec![0.0f32; b * n * 2 * h];
        gemm_nt(&mn, &self.om[l.offs.kv..l.offs.kv + 2 * h * h], b * n, h, 2 * h, &mut kv_out, crate::threads());
        let dh = l.dh;
        let mut k = vec![0.0f32; b * l.heads * n * dh];
        let mut v = vec![0.0f32; b * l.heads * n * dh];
        for bi in 0..b {
            for i in 0..n {
                let src = (bi * n + i) * 2 * h;
                for hd in 0..l.heads {
                    let off = hd * dh;
                    let dst = ((bi * l.heads + hd) * n + i) * dh;
                    k[dst..dst + dh].copy_from_slice(&kv_out[src + off..src + off + dh]);
                    v[dst..dst + dh].copy_from_slice(&kv_out[src + h + off..src + h + off + dh]);
                }
            }
        }
        let src = SrcCache {
            width,
            values,
            text_in,
            ids,
            active,
            audio_rows,
            pcm,
            features,
        };
        (
            Memory {
                b,
                n,
                h,
                heads: l.heads,
                k,
                v,
                mask,
                enc,
                h_enc: he,
                mn,
            },
            src,
        )
    }

    /// Decoder stack + cross-attention (upstream `_decode`). Returns the
    /// pre-LN stack output, the block caches, the stack output pre-final-LN
    /// and the cross-attention cache.
    pub fn decode(&self, previous: &[u8], memory: &Memory, last_only: bool) -> (Vec<BkCache>, Vec<f32>, CrossCache) {
        let l = &self.layout;
        let h = l.h;
        let b = memory.b;
        let t1 = previous.len() / 3 / b;
        let mut x3 = vec![0.0f32; b * t1 * 3];
        for (i, &by) in previous.iter().enumerate() {
            x3[i] = by as f32 / 127.5 - 1.0;
        }
        let (emb_w, emb_b) = l.dec.s(0);
        let (pos_i, _) = l.dec.s(2);
        let mut x0 = vec![0.0f32; b * t1 * h];
        gemm_nt(&x3, &self.dec_p[emb_w..emb_w + h * 3], b * t1, 3, h, &mut x0, crate::threads());
        bias_rows(&mut x0, h, &self.dec_p[emb_b..emb_b + h]);
        for r in 0..b * t1 {
            let pos = r % t1;
            bias_rows(
                &mut x0[r * h..(r + 1) * h],
                h,
                &self.dec_p[pos_i + pos * h..pos_i + (pos + 1) * h],
            );
        }
        let (xf, blocks) = crate::model::stack_forward(&l.dec, &self.dec_p, x0, b, t1, crate::threads());
        let lnfw = l.dec.off(3 + l.dec.layers * 12);
        let lnfb = l.dec.off(4 + l.dec.layers * 12);
        let mut xn = xf.clone();
        layernorm_fwd(&mut xn, &self.dec_p[lnfw..lnfw + h], &self.dec_p[lnfb..lnfb + h], h, l.cfg.layer_norm_eps);
        let tq = if last_only { 1 } else { t1 };
        let cross = cross_attn_fwd(l, &self.om, &xn, memory, tq, last_only);
        (blocks, xf, cross)
    }

    /// Teacher-forced forward + scores (upstream `forward`). `labels` is
    /// [b, t, 3] int (bytes, exactly one EOS, then IGNORE). Without labels
    /// the model predicts the first triple from a zero context.
    pub fn forward(&self, sv: &[u8], meta: &[i32], b: usize, n: usize, labels: Option<&[i32]>) -> OmniFwd {
        let l = &self.layout;
        let (memory, src) = self.encode_source(sv, meta, b, n);
        let (t1, prev) = match labels {
            None => (1usize, vec![0u8; b * 3]),
            Some(labels) => {
                let t = labels.len() / 3 / b;
                assert!(t > 0 && t <= l.cfg.max_position_embeddings, "Expected labels within the decoder context");
                validate_labels(labels, b, t);
                // previous = [zeros] + labels[:, :-1].clamp(0, 255)  → T rows
                let mut prev = vec![0u8; b * t * 3];
                for i in 0..b {
                    for tt in 1..t {
                        for c in 0..3 {
                            let v = labels[(i * t + tt - 1) * 3 + c].clamp(0, 255) as u8;
                            prev[(i * t + tt) * 3 + c] = v;
                        }
                    }
                }
                (t, prev)
            }
        };
        let (blocks, xf, cross) = self.decode(&prev, &memory, false);
        let rows = b * t1;
        let h = l.h;
        let h0 = cross.h_out.clone();
        let s_r = self.score_channel(0, &h0);
        let mut c_r = vec![0u8; rows];
        match labels {
            None => {
                for r in 0..rows {
                    c_r[r] = argmax_row(&s_r[r * 257..(r + 1) * 257]).min(255) as u8;
                }
            }
            Some(labels) => {
                for (r, ch) in c_r.iter_mut().enumerate() {
                    *ch = labels[r * 3].clamp(0, 255) as u8;
                }
            }
        }
        let mut h1 = h0.clone();
        let cond_r = l.cond_r_off();
        for r in 0..rows {
            let e = cond_r + c_r[r] as usize * h;
            for j in 0..h {
                h1[r * h + j] += self.dec_p[e + j];
            }
        }
        let s_g = self.score_channel(1, &h1);
        let mut c_g = vec![0u8; rows];
        match labels {
            None => {
                for r in 0..rows {
                    c_g[r] = argmax_row(&s_g[r * 257..(r + 1) * 257]).min(255) as u8;
                }
            }
            Some(labels) => {
                for (r, ch) in c_g.iter_mut().enumerate() {
                    *ch = labels[r * 3 + 1].clamp(0, 255) as u8;
                }
            }
        }
        let mut h2 = h1.clone();
        let cond_g = l.cond_g_off();
        for r in 0..rows {
            let e = cond_g + c_g[r] as usize * h;
            for j in 0..h {
                h2[r * h + j] += self.dec_p[e + j];
            }
        }
        let s_b = self.score_channel(2, &h2);
        OmniFwd {
            memory,
            src,
            t1,
            prev,
            dec_blocks: blocks,
            dec_xf: xf,
            cross,
            h0,
            h1,
            h2,
            c_r,
            c_g,
            scores: [s_r, s_g, s_b],
        }
    }

    /// Mean cross-entropy over non-IGNORE label slots + the dlogits
    /// (upstream: `F.cross_entropy(..., ignore_index=-100)`, mean reduction).
    /// Returns `(loss, [dscores_r, dscores_g, dscores_b])` — dscores are
    /// zero-filled when `want_grad` is false.
    pub fn loss(&self, fwd: &OmniFwd, labels: &[i32], b: usize, want_grad: bool) -> (f64, [Vec<f32>; 3]) {
        let n_valid = count_scored(labels);
        let inv = if n_valid == 0 { 0.0 } else { 1.0 / n_valid as f32 };
        let (nats, _, dlg) = self.loss_parts(fwd, labels, b, want_grad, inv);
        let loss = if n_valid == 0 { 0.0 } else { nats / n_valid as f64 };
        (loss, dlg)
    }

    /// The loss pieces for one batch (or batch shard): summed nats, scored-slot
    /// count, and — with `want_grad` — dlogits already scaled by `inv`, the
    /// reciprocal of the WHOLE batch's scored-slot count (so per-shard
    /// gradients sum to the full-batch mean-reduction gradient).
    pub fn loss_parts(
        &self,
        fwd: &OmniFwd,
        labels: &[i32],
        b: usize,
        want_grad: bool,
        inv: f32,
    ) -> (f64, usize, [Vec<f32>; 3]) {
        let rows = fwd.t1 * b;
        let mut nats = 0.0f64;
        let mut n_valid = 0usize;
        let mut dlg: [Vec<f32>; 3] = match want_grad {
            true => [
                vec![0.0f32; rows * 257],
                vec![0.0f32; rows * 257],
                vec![0.0f32; rows * 257],
            ],
            false => [Vec::new(), Vec::new(), Vec::new()],
        };
        let mut sm = vec![0.0f32; 257];
        for r in 0..rows {
            for c in 0..3 {
                let target = labels[r * 3 + c];
                if target == IGNORE {
                    continue;
                }
                n_valid += 1;
                let row = &fwd.scores[c][r * 257..(r + 1) * 257];
                sm.copy_from_slice(row);
                softmax_row(&mut sm);
                let cls = target as usize;
                nats -= (sm[cls] as f64).ln();
                if want_grad {
                    let d = &mut dlg[c][r * 257..(r + 1) * 257];
                    for (i, dv) in d.iter_mut().enumerate() {
                        *dv += sm[i];
                        if i == cls {
                            *dv -= 1.0;
                        }
                    }
                }
            }
        }
        // mean over the valid slots (F.cross_entropy default reduction)
        if want_grad && n_valid > 0 {
            for d in dlg.iter_mut() {
                for v in d.iter_mut() {
                    *v *= inv;
                }
            }
        }
        (nats, n_valid, dlg)
    }

    /// Mean cross-entropy of a labelled batch (the benchmark's `score` lane:
    /// forward + loss, no grad), batch-sharded across [`crate::threads`].
    pub fn score(&self, sv: &[u8], meta: &[i32], b: usize, n: usize, labels: &[i32]) -> f64 {
        let n_valid = count_scored(labels);
        if n_valid == 0 {
            return 0.0;
        }
        let (w, t3) = (sv.len() / (b * n), labels.len() / b);
        let parts = crate::shard::run(&crate::shard::ranges(b, crate::threads()), |lo, hi| {
            let sb = hi - lo;
            let lab = &labels[lo * t3..hi * t3];
            let fwd = self.forward(&sv[lo * n * w..hi * n * w], &meta[lo * n * 4..hi * n * 4], sb, n, Some(lab));
            self.loss_parts(&fwd, lab, sb, false, 0.0).0
        });
        parts.iter().sum::<f64>() / n_valid as f64
    }

    /// Generation (upstream `generate_text`): stop at EOS or the last
    /// complete character; budget defaults to min(3 * max_pos, 128).
    #[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
    pub fn generate_text(
        &self,
        sv: &[u8],
        meta: &[i32],
        b: usize,
        n: usize,
        max_new_bytes: Option<usize>,
        do_sample: bool,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Vec<String> {
        let l = &self.layout;
        let limit = 3 * l.cfg.max_position_embeddings;
        let budget = max_new_bytes.unwrap_or_else(|| limit.min(128));
        assert!(budget <= limit, "max_new_bytes must be between 0 and {limit}");
        let opts = GenOptions::new(budget, temperature, top_k.min(257), do_sample);
        if budget == 0 {
            return vec![String::new(); b];
        }
        let (memory, _src) = self.encode_source(sv, meta, b, n);
        let trans = Transitions::new();
        let mut states = vec![0usize; b];
        let mut finished = vec![false; b];
        let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
        let mut previous: Vec<u8> = vec![0u8; b * 3];
        let mut budget_left = budget;
        let dh = l.dh;
        'outer: loop {
            // decode only the last position
            let (_blocks, _xf, cross) = self.decode(&previous, &memory, true);
            let mut hrow: Vec<f32> = cross.h_out.clone(); // [b * h]
            for c in 0..3 {
                let scores = self.score_channel(c, &hrow); // [b * 257]
                let mut choice = vec![EOS; b];
                for i in 0..b {
                    let row = &scores[i * 257..(i + 1) * 257];
                    let mut masked: Vec<f32> = row.to_vec();
                    let trow = trans.row(states[i]);
                    for (cls, &m) in trow.iter().enumerate() {
                        if m < 0 {
                            masked[cls] = f32::NEG_INFINITY;
                        }
                    }
                    let picked = if opts.do_sample {
                        crate::model::sample_row(&masked, opts.temperature, opts.top_k, true, rng)
                    } else {
                        argmax_row(&masked)
                    };
                    let picked = if finished[i] { EOS as usize } else { picked };
                    choice[i] = picked as i32;
                    let next = trans.next(states[i], picked);
                    if next < 0 {
                        // impossible through the mask; keep the state
                        states[i] = 0;
                    } else {
                        states[i] = next as usize;
                    }
                    if picked == EOS as usize {
                        finished[i] = true;
                    }
                    outputs[i].push(picked as i32);
                }
                budget_left -= 1;
                if finished.iter().all(|&f| f) || budget_left == 0 {
                    break 'outer;
                }
                if c < 2 {
                    // condition the next channel on this choice
                    let cond = if c == 0 { l.cond_r_off() } else { l.cond_g_off() };
                    let h = l.h;
                    for i in 0..b {
                        let e = cond + choice[i].clamp(0, 255) as usize * h;
                        for j in 0..h {
                            hrow[i * h + j] += self.dec_p[e + j];
                        }
                    }
                }
            }
            // append the completed pixel to the decoder context: rebuild
            // row-major [b][t1+1][3] from the old [b][t1][3]
            let t1 = previous.len() / 3 / b;
            let mut np = vec![0u8; (t1 + 1) * 3 * b];
            for i in 0..b {
                np[i * (t1 + 1) * 3..i * (t1 + 1) * 3 + t1 * 3]
                    .copy_from_slice(&previous[i * t1 * 3..(i + 1) * t1 * 3]);
                for cch in 0..3 {
                    np[(i * (t1 + 1) + t1) * 3 + cch] =
                        outputs[i][outputs[i].len() - 3 + cch].clamp(0, 255) as u8;
                }
            }
            previous = np;
            let _ = dh;
        }
        // decode the byte streams (drop the incomplete tail via the table)
        outputs
            .iter()
            .map(|row| {
                let end = row.iter().position(|&v| v == EOS).unwrap_or(row.len());
                let bytes: Vec<u8> = row[..end].iter().map(|&v| v as u8).collect();
                decode_stream(&bytes)
            })
            .collect()
    }
}

/// Scored label slots (everything but `IGNORE`) — the mean-reduction count.
pub fn count_scored(labels: &[i32]) -> usize {
    labels.iter().filter(|&&v| v != IGNORE).count()
}

/// Upstream label validation: bytes, exactly one EOS, then only IGNORE.
    #[allow(clippy::if_same_then_else)] // deliberate: if_same_then_else flagged here
pub fn validate_labels(labels: &[i32], b: usize, t: usize) {
    for i in 0..b {
        let row = &labels[i * t * 3..(i + 1) * t * 3];
        let ends = row.iter().filter(|&&v| v == EOS).count();
        if ends != 1 {
            panic!("Labels must be bytes, one EOS, then only -100 padding");
        }
        let mut seen_eos = false;
        for &v in row {
            if v == EOS {
                if seen_eos {
                    panic!("Labels must be bytes, one EOS, then only -100 padding");
                }
                seen_eos = true;
            } else if v == IGNORE {
                if !seen_eos {
                    panic!("Labels must be bytes, one EOS, then only -100 padding");
                }
            } else if !(0..EOS).contains(&v) {
                panic!("Labels must be bytes, one EOS, then only -100 padding");
            } else if seen_eos {
                panic!("Labels must be bytes, one EOS, then only -100 padding");
            }
        }
    }
}

// ───────── masked encoder block (fwd) ─────────

    #[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
pub(crate) fn gather_head_t(v: &[f32], bi: usize, n: usize, stride: usize, seg_off: usize, off: usize, dh: usize, np: usize, out: &mut [f32]) {
    out[..dh * np].fill(0.0);
    for c in 0..n {
        let base = (bi * n + c) * stride + seg_off + off;
        for i in 0..dh {
            out[i * np + c] = v[base + i];
        }
    }
}

pub(crate) fn gather_head_rows(v: &[f32], bi: usize, n: usize, stride: usize, seg_off: usize, dh: usize, out: &mut [f32]) {
    for c in 0..n {
        let src = (bi * n + c) * stride + seg_off;
        out[c * dh..(c + 1) * dh].copy_from_slice(&v[src..src + dh]);
    }
}

/// Per-batch key-validity lanes for [`masked_softmax_scaled`]: `b` rows of
/// `np` u32 (all-ones = valid key, 0 = masked or padding).
pub(crate) fn valid_lanes(mask: &[bool], b: usize, n: usize, np: usize) -> Vec<u32> {
    let mut v = vec![0u32; b * np];
    for bi in 0..b {
        for (dst, &ok) in v[bi * np..bi * np + n].iter_mut().zip(&mask[bi * n..(bi + 1) * n]) {
            *dst = if ok { u32::MAX } else { 0 };
        }
    }
    v
}


fn enc_block_fwd(
    l: &OmniLayout,
    om: &[f32],
    li: usize,
    x_in: Vec<f32>,
    mask: &[bool],
    b: usize,
    n: usize,
) -> (EncCache, Vec<f32>) {
    let h = l.h;
    let heads = l.heads;
    let dh = l.dh;
    let ffn = l.ffn;
    let m = b * n;
    let s = l.enc_slots(li);
    let (ln1w, ln1b, qkvwi, projwi, ln2w, ln2b, f1wi, f1bi, f2wi, f2bi) =
        (s[0].0, s[1].0, s[2].0, s[4].0, s[6].0, s[7].0, s[8].0, s[9].0, s[10].0, s[11].0);
    let mut n1 = x_in.clone();
    layernorm_fwd(&mut n1, &om[ln1w..ln1w + h], &om[ln1b..ln1b + h], h, l.cfg.layer_norm_eps);
    let mut qkv = vec![0.0f32; m * 3 * h];
    gemm_nt(&n1, &om[qkvwi..qkvwi + 3 * h * h], m, h, 3 * h, &mut qkv, crate::threads());
    let np = n.div_ceil(4) * 4;
    let mut probs = vec![0.0f32; b * heads * n * n];
    let mut attn = vec![0.0f32; m * h];
    let valid = valid_lanes(mask, b, n, np);
    let inv_sq = 1.0 / (dh as f32).sqrt();
    let mut kt = vec![0.0f32; dh * np];
    let mut qb = vec![0.0f32; n * dh];
    let mut vb = vec![0.0f32; np * dh];
    let mut sb = vec![0.0f32; n * np];
    let mut ob = vec![0.0f32; n * dh];
    for bi in 0..b {
        let bvalid = &valid[bi * np..(bi + 1) * np];
        for hd in 0..heads {
            let off = hd * dh;
            sb.fill(0.0);
            ob.fill(0.0);
            gather_head_t(&qkv, bi, n, 3 * h, h, off, dh, np, &mut kt);
            gather_head_rows(&qkv, bi, n, 3 * h, off, dh, &mut qb);
            gather_head_rows(&qkv, bi, n, 3 * h, 2 * h + off, dh, &mut vb);
            gemm_nn(&qb, &kt, n, dh, np, &mut sb, 1);
            for pp in 0..n {
                let srow = &mut sb[pp * np..pp * np + np];
                masked_softmax_scaled(srow, bvalid, np, inv_sq);
                let pb = ((bi * heads + hd) * n + pp) * n;
                probs[pb..pb + n].copy_from_slice(&srow[..n]);
            }
            gemm_nn(&sb, &vb, n, np, dh, &mut ob, 1);
            for pp in 0..n {
                let o0 = (bi * n + pp) * h + off;
                attn[o0..o0 + dh].copy_from_slice(&ob[pp * dh..(pp + 1) * dh]);
            }
        }
    }
    let mut po = vec![0.0f32; m * h];
    gemm_nt(&attn, &om[projwi..projwi + h * h], m, h, h, &mut po, crate::threads());
    let mut x_mid = po;
    vadd_slice(&mut x_mid, &x_in);
    let mut n2 = x_mid.clone();
    layernorm_fwd(&mut n2, &om[ln2w..ln2w + h], &om[ln2b..ln2b + h], h, l.cfg.layer_norm_eps);
    let mut f1 = vec![0.0f32; m * ffn];
    gemm_nt(&n2, &om[f1wi..f1wi + ffn * h], m, h, ffn, &mut f1, crate::threads());
    bias_rows(&mut f1, ffn, &om[f1bi..f1bi + ffn]);
    let f1pre = f1.clone();
    let mut f1g = f1.clone();
    gelu_inplace(&mut f1g);
    let mut f2o = vec![0.0f32; m * h];
    gemm_nt(&f1g, &om[f2wi..f2wi + h * ffn], m, ffn, h, &mut f2o, crate::threads());
    bias_rows(&mut f2o, h, &om[f2bi..f2bi + h]);
    let mut x_out = x_mid.clone();
    vadd_slice(&mut x_out, &f2o);
    let cache = EncCache {
        x_in,
        n1,
        qkv,
        probs,
        attn,
        x_mid,
        n2,
        f1: f1g,
        f1pre,
    };
    (cache, x_out)
}

// ───────── cross-attention (fwd) ─────────

fn cross_attn_fwd(
    l: &OmniLayout,
    om: &[f32],
    xn: &[f32],
    memory: &Memory,
    tq: usize,
    last_only: bool,
) -> CrossCache {
    let h = l.h;
    let heads = l.heads;
    let dh = l.dh;
    let ffn = l.ffn;
    let b = memory.b;
    let n = memory.n;
    let t1 = xn.len() / h / b;
    let mut q_in = vec![0.0f32; b * tq * h];
    for bi in 0..b {
        for q in 0..tq {
            let src = if last_only { (bi * t1 + (t1 - 1)) * h } else { (bi * t1 + q) * h };
            let dst = (bi * tq + q) * h;
            q_in[dst..dst + h].copy_from_slice(&xn[src..src + h]);
        }
    }
    let mut q = vec![0.0f32; b * tq * h];
    gemm_nt(&q_in, &om[l.offs.q..l.offs.q + h * h], b * tq, h, h, &mut q, crate::threads());
    let np = n.div_ceil(4) * 4;
    let mut probs = vec![0.0f32; b * heads * tq * n];
    let mut attn_out = vec![0.0f32; b * tq * h];
    let valid = valid_lanes(&memory.mask, b, n, np);
    let inv_sq = 1.0 / (dh as f32).sqrt();
    let mut kt = vec![0.0f32; dh * np];
    let mut vb = vec![0.0f32; np * dh];
    let mut sb = vec![0.0f32; tq * np];
    let mut ob = vec![0.0f32; tq * dh];
    for bi in 0..b {
        let bvalid = &valid[bi * np..(bi + 1) * np];
        for hd in 0..heads {
            let off = hd * dh;
            sb.fill(0.0);
            ob.fill(0.0);
            for i in 0..n {
                let src = ((bi * heads + hd) * n + i) * dh;
                for d in 0..dh {
                    kt[d * np + i] = memory.k[src + d];
                    vb[i * dh + d] = memory.v[src + d];
                }
            }
            let mut qb = vec![0.0f32; tq * dh];
            for qq in 0..tq {
                let src = (bi * tq + qq) * h + off;
                qb[qq * dh..qq * dh + dh].copy_from_slice(&q[src..src + dh]);
            }
            gemm_nn(&qb, &kt, tq, dh, np, &mut sb, 1);
            for pp in 0..tq {
                let srow = &mut sb[pp * np..pp * np + np];
                masked_softmax_scaled(srow, bvalid, np, inv_sq);
                let pb = ((bi * heads + hd) * tq + pp) * n;
                probs[pb..pb + n].copy_from_slice(&srow[..n]);
            }
            gemm_nn(&sb, &vb, tq, np, dh, &mut ob, 1);
            for pp in 0..tq {
                let o0 = (bi * tq + pp) * h + off;
                attn_out[o0..o0 + dh].copy_from_slice(&ob[pp * dh..(pp + 1) * dh]);
            }
        }
    }
    let mut po = vec![0.0f32; b * tq * h];
    gemm_nt(&attn_out, &om[l.offs.o..l.offs.o + h * h], b * tq, h, h, &mut po, crate::threads());
    let mut resid = q_in.clone();
    vadd_slice(&mut resid, &po);
    let mut ff_in = resid.clone();
    layernorm_fwd(&mut ff_in, &om[l.offs.fln_w..l.offs.fln_w + h], &om[l.offs.fln_b..l.offs.fln_b + h], h, l.cfg.layer_norm_eps);
    let mut f1 = vec![0.0f32; b * tq * ffn];
    gemm_nt(&ff_in, &om[l.offs.f1w..l.offs.f1w + ffn * h], b * tq, h, ffn, &mut f1, crate::threads());
    bias_rows(&mut f1, ffn, &om[l.offs.f1b..l.offs.f1b + ffn]);
    let ff_pre = f1.clone();
    gelu_inplace(&mut f1);
    let ff_mid = f1;
    let mut ff_out = vec![0.0f32; b * tq * h];
    gemm_nt(&ff_mid, &om[l.offs.f2w..l.offs.f2w + h * ffn], b * tq, ffn, h, &mut ff_out, crate::threads());
    bias_rows(&mut ff_out, h, &om[l.offs.f2b..l.offs.f2b + h]);
    let mut hsum = resid.clone();
    vadd_slice(&mut hsum, &ff_out);
    let mut h_out = hsum;
    layernorm_fwd(&mut h_out, &om[l.offs.fin_w..l.offs.fin_w + h], &om[l.offs.fin_b..l.offs.fin_b + h], h, l.cfg.layer_norm_eps);
    CrossCache {
        tq,
        q_in,
        probs,
        attn_out,
        resid,
        ff_in,
        ff_pre,
        ff_mid,
        ff_out,
        h_out,
    }
}
