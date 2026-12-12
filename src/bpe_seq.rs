//! The BPE seq2seq baseline (upstream `benchmarks/throughput.py`'s
//! `BPESeq2Seq`): the same SDPA blocks, widths, context fusion and depths as
//! the Omni model, with a token-embedding input and a TIED output head.
//!
//! Two flat parameter vectors:
//! * `dec` — the causal decoder stack laid out exactly like the pixel
//!   `Layout` (block slots + final LayerNorm), so `stack_forward`/`stack_backward`
//!   run unchanged (its embedding/pos/heads slots stay zero and unused).
//! * `ctx` — token table (tied), decoder + context position tables, the
//!   masked bidirectional encoder blocks, and the cross-attention/ff/norms.

use crate::data::Rng;
use crate::gemm::{gemm_ata, gemm_nn, gemm_nt};
use crate::kernels::{
    bias_rows, colsum, gelu_grad, gelu_inplace, layernorm_bwd, layernorm_fwd,
    softmax_row, vadd_slice,
};
use crate::model::{stack_backward, stack_forward, BkCache, Layout};

#[derive(Clone)]
pub struct BpeCtxLayout {
    pub h: usize,
    pub heads: usize,
    pub dh: usize,
    pub ffn: usize,
    pub layers: usize,
    pub enc_layers: usize,
    pub vocab: usize, // rows in the tied table (data vocab + 3 specials)
    pub max_pos: usize,
    pub max_src: usize,
    pub tokens: usize,
    pub pos: usize,
    pub cpos: usize,
    pub enc: usize,
    pub mn_w: usize,
    pub mn_b: usize,
    pub kv: usize,
    pub q: usize,
    pub o: usize,
    pub fln_w: usize,
    pub fln_b: usize,
    pub f1w: usize,
    pub f1b: usize,
    pub f2w: usize,
    pub f2b: usize,
    pub fin_w: usize,
    pub fin_b: usize,
    pub total: usize,
    pub enc_stride: usize,
    pub eps: f32,
}

impl BpeCtxLayout {
    #[allow(clippy::too_many_arguments)] // explicit dims keep the two baselines comparable
    pub fn new(h: usize, heads: usize, ffn: usize, layers: usize, enc_layers: usize, vocab: usize, max_pos: usize, max_src: usize) -> Self {
        let enc_stride = h + h + 3 * h * h + h * h + h + h + ffn * h + ffn + h * ffn + h;
        let mut cur = 0usize;
        macro_rules! push {
            ($len:expr) => {{
                let o = cur;
                cur += $len;
                o
            }};
        }
        let tokens = push!((vocab + 3) * h);
        let pos = push!(max_pos * h);
        let cpos = push!(max_src * h);
        let enc = push!(0);
        cur += enc_layers * enc_stride;
        let mn_w = push!(h);
        let mn_b = push!(h);
        let kv = push!(2 * h * h);
        let q = push!(h * h);
        let o = push!(h * h);
        let fln_w = push!(h);
        let fln_b = push!(h);
        let f1w = push!(ffn * h);
        let f1b = push!(ffn);
        let f2w = push!(h * ffn);
        let f2b = push!(h);
        let fin_w = push!(h);
        let fin_b = push!(h);
        BpeCtxLayout {
            h,
            heads,
            dh: h / heads,
            ffn,
            layers,
            enc_layers,
            vocab: vocab + 3,
            max_pos,
            max_src,
            tokens,
            pos,
            cpos,
            enc,
            mn_w,
            mn_b,
            kv,
            q,
            o,
            fln_w,
            fln_b,
            f1w,
            f1b,
            f2w,
            f2b,
            fin_w,
            fin_b,
            total: cur,
            enc_stride,
            eps: 1e-5,
        }
    }

    /// (start, len) slots of encoder layer li, pixel-block order.
    pub fn enc_slots(&self, li: usize) -> [(usize, usize); 12] {
        let h = self.h;
        let ffn = self.ffn;
        let b = self.enc + li * self.enc_stride;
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

    pub fn used_params(&self) -> usize {
        // rows of the tied table above the real vocab are never hit
        self.total - 3 * self.h
    }
}

#[derive(Clone)]
pub struct EncCache {
    pub x_in: Vec<f32>,
    pub n1: Vec<f32>,
    pub qkv: Vec<f32>,
    pub probs: Vec<f32>,
    pub attn: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub n2: Vec<f32>,
    pub f1: Vec<f32>,
    pub f1pre: Vec<f32>,
}

#[derive(Clone)]
pub struct Memory {
    pub b: usize,
    pub n: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub mask: Vec<bool>,
    pub enc: Vec<EncCache>,
    pub h_enc: Vec<f32>,
    pub mn: Vec<f32>,
}

pub struct CrossCache {
    pub tq: usize,
    pub q_in: Vec<f32>,
    pub probs: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub resid: Vec<f32>,
    pub ff_in: Vec<f32>,
    pub ff_pre: Vec<f32>,
    pub ff_mid: Vec<f32>,
    pub h_out: Vec<f32>,
}

pub struct BpeFwd {
    /// the FULL memory (with k/v/enc caches for the backward)
    pub memory: Memory,
    pub t: usize,
    /// decoder input ids [b * t]
    pub ids: Vec<u32>,
    /// source ids [b * n]
    pub ids_src: Vec<u32>,
    pub dec_blocks: Vec<BkCache>,
    pub dec_xf: Vec<f32>,
    pub cross: CrossCache,
}

#[derive(Clone)]
pub struct BpeSeq2Seq {
    pub layout: BpeCtxLayout,
    pub dec: Vec<f32>,
    pub ctx: Vec<f32>,
}

    #[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
fn gather_head_t(v: &[f32], bi: usize, n: usize, stride: usize, seg_off: usize, off: usize, dh: usize, np: usize, out: &mut [f32]) {
    out[..dh * np].fill(0.0);
    for c in 0..n {
        let base = (bi * n + c) * stride + seg_off + off;
        for i in 0..dh {
            out[i * np + c] = v[base + i];
        }
    }
}

fn gather_head_rows(v: &[f32], bi: usize, n: usize, stride: usize, seg_off: usize, dh: usize, out: &mut [f32]) {
    for c in 0..n {
        let src = (bi * n + c) * stride + seg_off;
        out[c * dh..(c + 1) * dh].copy_from_slice(&v[src..src + dh]);
    }
}

    #[allow(clippy::needless_range_loop)] // deliberate: needless_range_loop flagged here
pub(crate) fn masked_softmax_row(srow: &mut [f32], mask: &[bool], n: usize, np: usize) {
    let mut max = f32::NEG_INFINITY;
    for j in 0..n {
        if mask[j] && srow[j] > max {
            max = srow[j];
        }
    }
    if !max.is_finite() {
        for v in srow.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let mut sum = 0.0f32;
    for j in 0..n {
        if mask[j] {
            let e = (srow[j] - max).exp();
            srow[j] = e;
            sum += e;
        } else {
            srow[j] = 0.0;
        }
    }
    for j in 0..n {
        srow[j] /= sum;
    }
    for v in srow[n..np].iter_mut() {
        *v = 0.0;
    }
}

impl BpeSeq2Seq {
    #[allow(clippy::too_many_arguments)] // explicit dims keep the two baselines comparable
    pub fn new(layout: BpeCtxLayout, rng: &mut Rng) -> Self {
        let h = layout.h;
        let ffn = layout.ffn;
        let mut ctx = vec![0.0f32; layout.total];
        let mut fill = |ctx: &mut Vec<f32>, at: usize, len: usize, class: char| match class {
            'w' => {
                let v = rng.normal_vec(len, 0.02);
                ctx[at..at + len].copy_from_slice(&v);
            }
            'o' => ctx[at..at + len].fill(1.0),
            _ => {}
        };
        fill(&mut ctx, layout.tokens, layout.vocab * h, 'w');
        fill(&mut ctx, layout.pos, layout.max_pos * h, 'w');
        fill(&mut ctx, layout.cpos, layout.max_src * h, 'w');
        for li in 0..layout.enc_layers {
            let s = layout.enc_slots(li);
            let classes = ['o', 'z', 'w', 'z', 'w', 'z', 'o', 'z', 'w', 'z', 'w', 'z'];
            for (i, &(at, len)) in s.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                fill(&mut ctx, at, len, classes[i]);
            }
        }
        fill(&mut ctx, layout.mn_w, h, 'o');
        fill(&mut ctx, layout.mn_b, h, 'z');
        fill(&mut ctx, layout.kv, 2 * h * h, 'w');
        fill(&mut ctx, layout.q, h * h, 'w');
        fill(&mut ctx, layout.o, h * h, 'w');
        fill(&mut ctx, layout.fln_w, h, 'o');
        fill(&mut ctx, layout.fln_b, h, 'z');
        fill(&mut ctx, layout.f1w, ffn * h, 'w');
        fill(&mut ctx, layout.f1b, ffn, 'z');
        fill(&mut ctx, layout.f2w, h * ffn, 'w');
        fill(&mut ctx, layout.f2b, h, 'z');
        fill(&mut ctx, layout.fin_w, h, 'o');
        fill(&mut ctx, layout.fin_b, h, 'z');
        // the decoder stack vec: block slots + final LN at the pixel Layout
        // offsets (embedding/pos/heads slots stay zero and unused)
        let dec_layout = Layout::full(crate::model::Kind::Rgb, 0, ffn, layout.max_pos, layout.layers, layout.heads, h);
        let mut dec = vec![0.0f32; dec_layout.total];
        for li in 0..layout.layers {
            let base = 3 + li * 12;
            let classes = ['o', 'z', 'w', 'z', 'w', 'z', 'o', 'z', 'w', 'z', 'w', 'z'];
            let lens = [h, h, 3 * h * h, 0, h * h, 0, h, h, ffn * h, ffn, h * ffn, h];
            for (i, &len) in lens.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let at = dec_layout.off(base + i);
                fill(&mut dec, at, len, classes[i]);
            }
        }
        let lnf = 3 + layout.layers * 12;
        fill(&mut dec, dec_layout.off(lnf), h, 'o');
        fill(&mut dec, dec_layout.off(lnf + 1), h, 'z');
        BpeSeq2Seq { layout, dec, ctx }
    }

    fn dec_layout(&self) -> Layout {
        Layout::full(
            crate::model::Kind::Rgb,
            0,
            self.layout.ffn,
            self.layout.max_pos,
            self.layout.layers,
            self.layout.heads,
            self.layout.h,
        )
    }

    /// Token rows through the masked bidirectional encoder + K/V projection.
    pub fn encode_source(&self, ids: &[u32], lens: &[usize], b: usize, n: usize) -> Memory {
        let l = &self.layout;
        let h = l.h;
        let p = &self.ctx;
        let m = b * n;
        let mut mask = vec![false; m];
        for (i, &len) in lens.iter().enumerate() {
            for j in 0..len {
                mask[i * n + j] = true;
            }
        }
        let mut x = vec![0.0f32; m * h];
        for i in 0..m {
            let id = ids[i] as usize;
            x[i * h..(i + 1) * h].copy_from_slice(&p[l.tokens + id * h..l.tokens + (id + 1) * h]);
        }
        for i in 0..m {
            let pos = i % n;
            let e = l.cpos + pos * h;
            for j in 0..h {
                x[i * h + j] += p[e + j];
            }
        }
        let mut enc: Vec<EncCache> = Vec::with_capacity(l.enc_layers);
        let mut he = x;
        for li in 0..l.enc_layers {
            let (cache, out) = enc_block_fwd(l, p, li, he, &mask, b, n);
            enc.push(cache);
            he = out;
        }
        let mut mn = he.clone();
        layernorm_fwd(&mut mn, &p[l.mn_w..l.mn_w + h], &p[l.mn_b..l.mn_b + h], h, l.eps);
        let mut kv_out = vec![0.0f32; m * 2 * h];
        gemm_nt(&mn, &p[l.kv..l.kv + 2 * h * h], m, h, 2 * h, &mut kv_out, crate::threads());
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
        Memory { b, n, k, v, mask, enc, h_enc: he, mn }
    }

    /// Decoder stack + cross-attention + tied head over BOS-shifted ids.
    /// `ids_src` (the [b * n] source ids) rides the fwd for the backward's
    /// token scatter.
    pub fn forward(&self, ids: &[u32], ids_src: &[u32], b: usize, t: usize, memory: &Memory) -> (Vec<f32>, BpeFwd) {
        let l = &self.layout;
        let h = l.h;
        let dl = self.dec_layout();
        let p = &self.ctx;
        let m = b * t;
        let mut x0 = vec![0.0f32; m * h];
        for i in 0..m {
            let id = ids[i] as usize;
            x0[i * h..(i + 1) * h].copy_from_slice(&p[l.tokens + id * h..l.tokens + (id + 1) * h]);
        }
        for i in 0..m {
            let pos = i % t;
            let e = l.pos + pos * h;
            for j in 0..h {
                x0[i * h + j] += p[e + j];
            }
        }
        let (xf, blocks) = stack_forward(&dl, &self.dec, x0, b, t, crate::threads());
        let lnfw = dl.off(3 + dl.layers * 12);
        let lnfb = dl.off(4 + dl.layers * 12);
        let mut xn = xf.clone();
        layernorm_fwd(&mut xn, &self.dec[lnfw..lnfw + h], &self.dec[lnfb..lnfb + h], h, l.eps);
        let cross = cross_attn_fwd(l, p, &xn, memory, t);
        let rows = b * t;
        let mut logits = vec![0.0f32; rows * l.vocab];
        gemm_nt(&cross.h_out, &p[l.tokens..l.tokens + l.vocab * h], rows, h, l.vocab, &mut logits, crate::threads());
        (
            logits,
            BpeFwd {
                memory: memory.clone(),
                t,
                ids: ids.to_vec(),
                ids_src: ids_src.to_vec(),
                dec_blocks: blocks,
                dec_xf: xf,
                cross,
            },
        )
    }

    /// Mean CE over non-pad targets + dlogits (pad = vocab + 2).
    pub fn loss(&self, logits: &[f32], targets: &[u32], pad: u32) -> (f64, Vec<f32>) {
        let rows = logits.len() / self.layout.vocab;
        let v = self.layout.vocab;
        let mut nats = 0.0f64;
        let mut n_valid = 0usize;
        let mut dlg = vec![0.0f32; logits.len()];
        let mut sm = vec![0.0f32; v];
        for r in 0..rows {
            if targets[r] == pad {
                continue;
            }
            n_valid += 1;
            sm.copy_from_slice(&logits[r * v..(r + 1) * v]);
            softmax_row(&mut sm);
            nats -= (sm[targets[r] as usize] as f64).ln();
            for (i, dv) in dlg[r * v..(r + 1) * v].iter_mut().enumerate() {
                *dv += sm[i];
                if i == targets[r] as usize {
                    *dv -= 1.0;
                }
            }
        }
        if n_valid > 0 {
            let inv = 1.0 / n_valid as f32;
            for dv in dlg.iter_mut() {
                *dv *= inv;
            }
        }
        let loss = if n_valid == 0 { 0.0 } else { nats / n_valid as f64 };
        (loss, dlg)
    }

    /// Backward: tied head + decoder stack + context paths. Returns
    /// (g_dec, g_ctx).
    pub fn backward(&self, fwd: &BpeFwd, dlg: &[f32], th: usize) -> (Vec<f32>, Vec<f32>) {
        let l = &self.layout;
        let h = l.h;
        let heads = l.heads;
        let _dh = l.dh;
        let ffn = l.ffn;
        let b = fwd.memory.b;
        let n = fwd.memory.n;
        let t = fwd.t;
        let rows = b * t;
        let bmn = b * n;
        let dl = self.dec_layout();
        let eps = l.eps;
        let mut g_dec = vec![0.0f32; self.dec.len()];
        let mut g_ctx = vec![0.0f32; self.ctx.len()];

        // tied head: logits = h_out · tokensᵀ
        gemm_ata(dlg, &fwd.cross.h_out, rows, l.vocab, h, &mut g_ctx[l.tokens..l.tokens + l.vocab * h], th);
        let mut dh_out = vec![0.0f32; rows * h];
        gemm_nn(dlg, &self.ctx[l.tokens..l.tokens + l.vocab * h], rows, l.vocab, h, &mut dh_out, th);

        // (the cross backward runs below — see dqi2/dmn)

        // decoder stack final LN + blocks
        let lnf = 3 + dl.layers * 12;
        let lnfwi = dl.off(lnf);
        let lnfbi = dl.off(lnf + 1);
        let mut dlnfw = vec![0.0f32; h];
        let mut dlnfb = vec![0.0f32; h];
        let dx_out = layernorm_bwd(&fwd.dec_xf, &self.dec[lnfwi..lnfwi + h], &dh_out, h, eps, &mut dlnfw, &mut dlnfb);
        g_dec[lnfwi..lnfwi + h].copy_from_slice(&dlnfw);
        g_dec[lnfbi..lnfbi + h].copy_from_slice(&dlnfb);
        let dx0 = stack_backward(&dl, &self.dec, &fwd.dec_blocks, dx_out, &mut g_dec, b, t, th);
        // decoder position table
        let mut dpos = vec![0.0f32; l.max_pos * h];
        for r in 0..rows {
            let pos = r % t;
            for j in 0..h {
                dpos[pos * h + j] += dx0[r * h + j];
            }
        }
        for (i, &v) in dpos.iter().enumerate() {
            g_ctx[l.pos + i] += v;
        }
        // token table (input side): scatter by id
        for r in 0..rows {
            let id = fwd.ids[r] as usize;
            let e = l.tokens + id * h;
            for j in 0..h {
                g_ctx[e + j] += dx0[r * h + j];
            }
        }

        // context backward: dmn → memory norm → encoder blocks → cpos + tokens
        let (dqi2, dmn) = cross_attn_bwd(l, &self.ctx, &fwd.cross, &fwd.memory, &dh_out, &mut g_ctx, th);
        let _ = dqi2;
        let mut dmn_w = vec![0.0f32; h];
        let mut dmn_b = vec![0.0f32; h];
        let dh_enc = layernorm_bwd(&fwd.memory.h_enc, &self.ctx[l.mn_w..l.mn_w + h], &dmn, h, eps, &mut dmn_w, &mut dmn_b);
        g_ctx[l.mn_w..l.mn_w + h].copy_from_slice(&dmn_w);
        g_ctx[l.mn_b..l.mn_b + h].copy_from_slice(&dmn_b);
        let mut dx = dh_enc;
        for li in (0..l.enc_layers).rev() {
            let s = l.enc_slots(li);
            let (ln1wi, ln1bi, qkvwi, projwi, ln2wi, ln2bi, f1wi, f1bi, f2wi, f2bi) =
                (s[0].0, s[1].0, s[2].0, s[4].0, s[6].0, s[7].0, s[8].0, s[9].0, s[10].0, s[11].0);
            let bc = &fwd.memory.enc[li];
            gemm_ata(&dx, &bc.f1, bmn, h, ffn, &mut g_ctx[f2wi..f2wi + h * ffn], th);
            let db = colsum(&dx, bmn, h);
            g_ctx[f2bi..f2bi + h].copy_from_slice(&db);
            let mut dg1 = vec![0.0f32; bmn * ffn];
            gemm_nn(&dx, &self.ctx[f2wi..f2wi + h * ffn], bmn, h, ffn, &mut dg1, th);
            gelu_grad(&bc.f1pre, &mut dg1);
            let mut dx_mid = dx.clone();
            gemm_ata(&dg1, &bc.n2, bmn, ffn, h, &mut g_ctx[f1wi..f1wi + ffn * h], th);
            let db1 = colsum(&dg1, bmn, ffn);
            g_ctx[f1bi..f1bi + ffn].copy_from_slice(&db1);
            let mut dn2 = vec![0.0f32; bmn * h];
            gemm_nn(&dg1, &self.ctx[f1wi..f1wi + ffn * h], bmn, ffn, h, &mut dn2, th);
            let mut dln2w = vec![0.0f32; h];
            let mut dln2b = vec![0.0f32; h];
            let dxm2 = layernorm_bwd(&bc.x_mid, &self.ctx[ln2wi..ln2wi + h], &dn2, h, eps, &mut dln2w, &mut dln2b);
            vadd_slice(&mut dx_mid, &dxm2);
            g_ctx[ln2wi..ln2wi + h].copy_from_slice(&dln2w);
            g_ctx[ln2bi..ln2bi + h].copy_from_slice(&dln2b);
            gemm_ata(&dx_mid, &bc.attn, bmn, h, h, &mut g_ctx[projwi..projwi + h * h], th);
            let mut dattn = vec![0.0f32; bmn * h];
            gemm_nn(&dx_mid, &self.ctx[projwi..projwi + h * h], bmn, h, h, &mut dattn, th);
            let dqkv = crate::omni_bwd::attn_bwd_masked(&dattn, &bc.qkv, &bc.probs, b, n, h, heads);
            gemm_ata(&dqkv, &bc.n1, bmn, 3 * h, h, &mut g_ctx[qkvwi..qkvwi + 3 * h * h], th);
            let mut dn1 = vec![0.0f32; bmn * h];
            gemm_nn(&dqkv, &self.ctx[qkvwi..qkvwi + 3 * h * h], bmn, 3 * h, h, &mut dn1, th);
            let mut dln1w = vec![0.0f32; h];
            let mut dln1b = vec![0.0f32; h];
            let mut dx_blk = layernorm_bwd(&bc.x_in, &self.ctx[ln1wi..ln1wi + h], &dn1, h, eps, &mut dln1w, &mut dln1b);
            vadd_slice(&mut dx_blk, &dx_mid);
            g_ctx[ln1wi..ln1wi + h].copy_from_slice(&dln1w);
            g_ctx[ln1bi..ln1bi + h].copy_from_slice(&dln1b);
            dx = dx_blk;
        }
        // cpos + token scatter
        for r in 0..bmn {
            let pos = r % n;
            for j in 0..h {
                g_ctx[l.cpos + pos * h + j] += dx[r * h + j];
            }
            let id = fwd.ids_src[r] as usize;
            let e = l.tokens + id * h;
            for j in 0..h {
                g_ctx[e + j] += dx[r * h + j];
            }
        }
        (g_dec, g_ctx)
    }
}

fn enc_block_fwd(
    l: &BpeCtxLayout,
    p: &[f32],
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
    layernorm_fwd(&mut n1, &p[ln1w..ln1w + h], &p[ln1b..ln1b + h], h, l.eps);
    let mut qkv = vec![0.0f32; m * 3 * h];
    gemm_nt(&n1, &p[qkvwi..qkvwi + 3 * h * h], m, h, 3 * h, &mut qkv, crate::threads());
    let np = n.div_ceil(4) * 4;
    let mut probs = vec![0.0f32; b * heads * n * n];
    let mut attn = vec![0.0f32; m * h];
    let sq = (dh as f32).sqrt();
    let mut kt = vec![0.0f32; dh * np];
    let mut qb = vec![0.0f32; n * dh];
    let mut vb = vec![0.0f32; np * dh];
    let mut sb = vec![0.0f32; n * np];
    let mut ob = vec![0.0f32; n * dh];
    for bi in 0..b {
        let bmask = &mask[bi * n..(bi + 1) * n];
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
                for v in srow.iter_mut() {
                    *v /= sq;
                }
                masked_softmax_row(srow, bmask, n, np);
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
    gemm_nt(&attn, &p[projwi..projwi + h * h], m, h, h, &mut po, crate::threads());
    let mut x_mid = po;
    vadd_slice(&mut x_mid, &x_in);
    let mut n2 = x_mid.clone();
    layernorm_fwd(&mut n2, &p[ln2w..ln2w + h], &p[ln2b..ln2b + h], h, l.eps);
    let mut f1 = vec![0.0f32; m * ffn];
    gemm_nt(&n2, &p[f1wi..f1wi + ffn * h], m, h, ffn, &mut f1, crate::threads());
    bias_rows(&mut f1, ffn, &p[f1bi..f1bi + ffn]);
    let f1pre = f1.clone();
    let mut f1g = f1;
    gelu_inplace(&mut f1g);
    let mut f2o = vec![0.0f32; m * h];
    gemm_nt(&f1g, &p[f2wi..f2wi + h * ffn], m, ffn, h, &mut f2o, crate::threads());
    bias_rows(&mut f2o, h, &p[f2bi..f2bi + h]);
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

fn cross_attn_fwd(l: &BpeCtxLayout, p: &[f32], xn: &[f32], memory: &Memory, tq: usize) -> CrossCache {
    let h = l.h;
    let heads = l.heads;
    let dh = l.dh;
    let ffn = l.ffn;
    let b = memory.b;
    let n = memory.n;
    let mut q_in = vec![0.0f32; b * tq * h];
    q_in.copy_from_slice(&xn[..b * tq * h]);
    let mut q = vec![0.0f32; b * tq * h];
    gemm_nt(&q_in, &p[l.q..l.q + h * h], b * tq, h, h, &mut q, crate::threads());
    let np = n.div_ceil(4) * 4;
    let mut probs = vec![0.0f32; b * heads * tq * n];
    let mut attn_out = vec![0.0f32; b * tq * h];
    let sq = (dh as f32).sqrt();
    let mut kt = vec![0.0f32; dh * np];
    let mut vb = vec![0.0f32; np * dh];
    let mut sb = vec![0.0f32; tq * np];
    let mut ob = vec![0.0f32; tq * dh];
    for bi in 0..b {
        let bmask = &memory.mask[bi * n..(bi + 1) * n];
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
                for v in srow.iter_mut() {
                    *v /= sq;
                }
                masked_softmax_row(srow, bmask, n, np);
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
    gemm_nt(&attn_out, &p[l.o..l.o + h * h], b * tq, h, h, &mut po, crate::threads());
    let mut resid = q_in.clone();
    vadd_slice(&mut resid, &po);
    let mut ff_in = resid.clone();
    layernorm_fwd(&mut ff_in, &p[l.fln_w..l.fln_w + h], &p[l.fln_b..l.fln_b + h], h, l.eps);
    let mut f1 = vec![0.0f32; b * tq * ffn];
    gemm_nt(&ff_in, &p[l.f1w..l.f1w + ffn * h], b * tq, h, ffn, &mut f1, crate::threads());
    bias_rows(&mut f1, ffn, &p[l.f1b..l.f1b + ffn]);
    let ff_pre = f1.clone();
    gelu_inplace(&mut f1);
    let ff_mid = f1;
    let mut ff_out = vec![0.0f32; b * tq * h];
    gemm_nt(&ff_mid, &p[l.f2w..l.f2w + h * ffn], b * tq, ffn, h, &mut ff_out, crate::threads());
    bias_rows(&mut ff_out, h, &p[l.f2b..l.f2b + h]);
    let mut h_out = resid.clone();
    vadd_slice(&mut h_out, &ff_out);
    let mut hn = h_out;
    layernorm_fwd(&mut hn, &p[l.fin_w..l.fin_w + h], &p[l.fin_b..l.fin_b + h], h, l.eps);
    CrossCache {
        tq,
        q_in,
        probs,
        attn_out,
        resid,
        ff_in,
        ff_pre,
        ff_mid,
        h_out: hn,
    }
}

#[allow(clippy::too_many_arguments)] // POC kernel/driver signature: flat args keep the ported PyTorch call shape readable
pub fn attn_bwd_masked(
    dpo: &[f32],
    qkv: &[f32],
    probs: &[f32],
    b: usize,
    t: usize,
    h: usize,
    heads: usize,
) -> Vec<f32> {
    let dh = h / heads;
    let invsq = 1.0 / (dh as f32).sqrt();
    let mut dqkv = vec![0.0f32; b * t * 3 * h];
    let np = t.div_ceil(4) * 4;
    let mut vt = vec![0.0f32; dh * np];
    let mut kb = vec![0.0f32; t * dh];
    let mut qb = vec![0.0f32; t * dh];
    let mut dob = vec![0.0f32; t * dh];
    let mut dp = vec![0.0f32; t * np];
    let mut ds = vec![0.0f32; t * t];
    let mut work = vec![0.0f32; t * dh];
    for bi in 0..b {
        for hd in 0..heads {
            let off = hd * dh;
            dp.fill(0.0);
            work.fill(0.0);
            gather_head_t(qkv, bi, t, 3 * h, 2 * h, off, dh, np, &mut vt);
            gather_head_rows(dpo, bi, t, h, off, dh, &mut dob);
            gather_head_rows(qkv, bi, t, 3 * h, off, dh, &mut qb);
            gather_head_rows(qkv, bi, t, 3 * h, h + off, dh, &mut kb);
            gemm_nn(&dob, &vt, t, dh, np, &mut dp, 1);
            let pbase = (bi * heads + hd) * t * t;
            for i in 0..t {
                let prow = &probs[pbase + i * t..pbase + (i + 1) * t];
                let drow = &dp[i * np..i * np + t];
                let mut dotsum = 0.0f32;
                for (d, &pr) in drow.iter().zip(prow) {
                    dotsum += d * pr;
                }
                let dsrow = &mut ds[i * t..(i + 1) * t];
                for (k, (d, &pr)) in drow.iter().zip(prow).enumerate() {
                    dsrow[k] = pr * (d - dotsum) * invsq;
                }
            }
            work.fill(0.0);
            gemm_ata(&probs[pbase..pbase + t * t], &dob, t, t, dh, &mut work, 1);
            for c in 0..t {
                let d0 = (bi * t + c) * 3 * h + 2 * h + off;
                dqkv[d0..d0 + dh].copy_from_slice(&work[c * dh..(c + 1) * dh]);
            }
            work.fill(0.0);
            gemm_nn(&ds, &kb, t, t, dh, &mut work, 1);
            for i in 0..t {
                let q0 = (bi * t + i) * 3 * h + off;
                dqkv[q0..q0 + dh].copy_from_slice(&work[i * dh..(i + 1) * dh]);
            }
            work.fill(0.0);
            gemm_ata(&ds, &qb, t, t, dh, &mut work, 1);
            for c in 0..t {
                let k0 = (bi * t + c) * 3 * h + h + off;
                dqkv[k0..k0 + dh].copy_from_slice(&work[c * dh..(c + 1) * dh]);
            }
        }
    }
    dqkv
}

/// Cross-attention backward for the BPE baseline: returns (dqi, dmn) and
/// accumulates the q/kv/o/ff/norm grads into `g_ctx`.
#[allow(clippy::too_many_arguments)] // POC kernel/driver signature: flat args keep the ported PyTorch call shape readable
fn cross_attn_bwd(
    l: &BpeCtxLayout,
    ctx: &[f32],
    cross: &CrossCache,
    memory: &Memory,
    dh_out: &[f32],
    g_ctx: &mut [f32],
    th: usize,
) -> (Vec<f32>, Vec<f32>) {
    let h = l.h;
    let heads = l.heads;
    let dh = l.dh;
    let ffn = l.ffn;
    let b = memory.b;
    let n = memory.n;
    let tq = cross.tq;
    let rows = b * tq;
    let eps = l.eps;
    // final norm over (resid + ff_out); ff_out is rebuilt from the cached mid
    let mut ff_out = vec![0.0f32; rows * h];
    gemm_nt(&cross.ff_mid, &ctx[l.f2w..l.f2w + h * ffn], rows, ffn, h, &mut ff_out, th);
    bias_rows(&mut ff_out, h, &ctx[l.f2b..l.f2b + h]);
    let mut dfin_w = vec![0.0f32; h];
    let mut dfin_b = vec![0.0f32; h];
    let mut sum_in = cross.resid.clone();
    vadd_slice(&mut sum_in, &ff_out);
    let dsum = layernorm_bwd(&sum_in, &ctx[l.fin_w..l.fin_w + h], dh_out, h, eps, &mut dfin_w, &mut dfin_b);
    g_ctx[l.fin_w..l.fin_w + h].copy_from_slice(&dfin_w);
    g_ctx[l.fin_b..l.fin_b + h].copy_from_slice(&dfin_b);
    let dff_out = dsum.clone();
    gemm_ata(&dff_out, &cross.ff_mid, rows, h, ffn, &mut g_ctx[l.f2w..l.f2w + h * ffn], th);
    let db2 = colsum(&dff_out, rows, h);
    g_ctx[l.f2b..l.f2b + h].copy_from_slice(&db2);
    let mut dff_mid = vec![0.0f32; rows * ffn];
    gemm_nn(&dff_out, &ctx[l.f2w..l.f2w + h * ffn], rows, h, ffn, &mut dff_mid, th);
    gelu_grad(&cross.ff_pre, &mut dff_mid);
    gemm_ata(&dff_mid, &cross.ff_in, rows, ffn, h, &mut g_ctx[l.f1w..l.f1w + ffn * h], th);
    let db1 = colsum(&dff_mid, rows, ffn);
    g_ctx[l.f1b..l.f1b + ffn].copy_from_slice(&db1);
    let mut dff_in = vec![0.0f32; rows * h];
    gemm_nn(&dff_mid, &ctx[l.f1w..l.f1w + ffn * h], rows, ffn, h, &mut dff_in, th);
    let mut dfln_w = vec![0.0f32; h];
    let mut dfln_b = vec![0.0f32; h];
    let dresid_ln = layernorm_bwd(&cross.resid, &ctx[l.fln_w..l.fln_w + h], &dff_in, h, eps, &mut dfln_w, &mut dfln_b);
    g_ctx[l.fln_w..l.fln_w + h].copy_from_slice(&dfln_w);
    g_ctx[l.fln_b..l.fln_b + h].copy_from_slice(&dfln_b);
    let mut dresid = dsum;
    vadd_slice(&mut dresid, &dresid_ln);
    let mut dqi = dresid.clone();
    gemm_ata(&dresid, &cross.attn_out, rows, h, h, &mut g_ctx[l.o..l.o + h * h], th);
    let mut dattn = vec![0.0f32; rows * h];
    gemm_nn(&dresid, &ctx[l.o..l.o + h * h], rows, h, h, &mut dattn, th);
    // attention backward per (b, head), tq x n
    let mut dq = vec![0.0f32; rows * h];
    let mut dk = vec![0.0f32; b * heads * n * dh];
    let mut dv = vec![0.0f32; b * heads * n * dh];
    let np = n.div_ceil(4) * 4;
    let mut vt = vec![0.0f32; dh * np];
    let mut kb = vec![0.0f32; n * dh];
    let mut dob = vec![0.0f32; tq * dh];
    let mut dp = vec![0.0f32; tq * np];
    let mut ds = vec![0.0f32; tq * n];
    let mut work_kv = vec![0.0f32; n * dh];
    let mut work_q = vec![0.0f32; tq * dh];
    let mut qb = vec![0.0f32; tq * dh];
    let invsq = 1.0 / (dh as f32).sqrt();
    let mut q_all = vec![0.0f32; rows * h];
    gemm_nt(&cross.q_in, &ctx[l.q..l.q + h * h], rows, h, h, &mut q_all, th);
    for bi in 0..b {
        for hd in 0..heads {
            let off = hd * dh;
            dp.fill(0.0);
            work_kv.fill(0.0);
            work_q.fill(0.0);
            for i in 0..n {
                let src = ((bi * heads + hd) * n + i) * dh;
                for d in 0..dh {
                    vt[d * np + i] = memory.v[src + d];
                    kb[i * dh + d] = memory.k[src + d];
                }
            }
            for qq in 0..tq {
                let src = (bi * tq + qq) * h + off;
                dob[qq * dh..qq * dh + dh].copy_from_slice(&dattn[src..src + dh]);
                qb[qq * dh..qq * dh + dh].copy_from_slice(&q_all[src..src + dh]);
            }
            gemm_nn(&dob, &vt, tq, dh, np, &mut dp, 1);
            let pbase = (bi * heads + hd) * tq * n;
            for i in 0..tq {
                let prow = &cross.probs[pbase + i * n..pbase + (i + 1) * n];
                let drow = &dp[i * np..i * np + n];
                let mut dotsum = 0.0f32;
                for (d, &pr) in drow.iter().zip(prow) {
                    dotsum += d * pr;
                }
                let dsrow = &mut ds[i * n..(i + 1) * n];
                for (k2, (d, &pr)) in drow.iter().zip(prow).enumerate() {
                    dsrow[k2] = pr * (d - dotsum) * invsq;
                }
            }
            gemm_ata(&cross.probs[pbase..pbase + tq * n], &dob, tq, n, dh, &mut work_kv, 1);
            for c2 in 0..n {
                let d0 = ((bi * heads + hd) * n + c2) * dh;
                dv[d0..d0 + dh].copy_from_slice(&work_kv[c2 * dh..(c2 + 1) * dh]);
            }
            gemm_nn(&ds, &kb, tq, n, dh, &mut work_q, 1);
            for i in 0..tq {
                let q0 = (bi * tq + i) * h + off;
                dq[q0..q0 + dh].copy_from_slice(&work_q[i * dh..(i + 1) * dh]);
            }
            gemm_ata(&ds, &qb, tq, n, dh, &mut work_kv, 1);
            for c2 in 0..n {
                let d0 = ((bi * heads + hd) * n + c2) * dh;
                dk[d0..d0 + dh].copy_from_slice(&work_kv[c2 * dh..(c2 + 1) * dh]);
            }
        }
    }
    gemm_ata(&dq, &cross.q_in, rows, h, h, &mut g_ctx[l.q..l.q + h * h], th);
    let mut dq_in = vec![0.0f32; rows * h];
    gemm_nn(&dq, &ctx[l.q..l.q + h * h], rows, h, h, &mut dq_in, th);
    vadd_slice(&mut dqi, &dq_in);
    let to_rows = |src: &[f32]| {
        let mut r = vec![0.0f32; b * n * h];
        for bi in 0..b {
            for i in 0..n {
                for hd in 0..heads {
                    let s2 = ((bi * heads + hd) * n + i) * dh;
                    let d2 = (bi * n + i) * h + hd * dh;
                    r[d2..d2 + dh].copy_from_slice(&src[s2..s2 + dh]);
                }
            }
        }
        r
    };
    let dk_rows = to_rows(&dk);
    let dv_rows = to_rows(&dv);
    let bmn = b * n;
    gemm_ata(&dk_rows, &memory.mn, bmn, h, h, &mut g_ctx[l.kv..l.kv + h * h], th);
    gemm_ata(&dv_rows, &memory.mn, bmn, h, h, &mut g_ctx[l.kv + h * h..l.kv + 2 * h * h], th);
    let mut dmn = vec![0.0f32; bmn * h];
    let mut tmp = vec![0.0f32; bmn * h];
    gemm_nn(&dk_rows, &ctx[l.kv..l.kv + h * h], bmn, h, h, &mut dmn, th);
    gemm_nn(&dv_rows, &ctx[l.kv + h * h..l.kv + 2 * h * h], bmn, h, h, &mut tmp, th);
    vadd_slice(&mut dmn, &tmp);
    (dqi, dmn)
}
