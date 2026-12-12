//! Hand-written backward for the Omni graph (see `omni.rs` for the forward).
//!
//! Chain (reverse): scores → channel heads + conditioning embeddings →
//! cross-attention (query path into the decoder, K/V path into the memory) →
//! decoder stack → memory norm → encoder blocks → source embeddings
//! (position/metadata scatters + the text/media/waveform paths).

use crate::gemm::{gemm_ata, gemm_nn, gemm_nt};
use crate::kernels::{colsum, gelu_grad, layernorm_bwd, vadd_slice};
use crate::omni::{gather_head_rows, gather_head_t, Omni, OmniFwd, OmniLayout};
use crate::processor::TEXT;

/// The 257-way score head backward: grads for channel head + stop head and
/// the gradient at the head input.
    #[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
fn score_bwd(
    l: &OmniLayout,
    m: &Omni,
    c: usize,
    dlogits: &[f32],
    hidden: &[f32],
    g_dec: &mut [f32],
    g_om: &mut [f32],
    th: usize,
) -> Vec<f32> {
    let h = l.h;
    let rows = hidden.len() / h;
    let head_base = 5 + l.dec.layers * 12;
    let hwi = l.dec.off(head_base + c * 2);
    let hbi = l.dec.off(head_base + c * 2 + 1);
    let mut dchan = vec![0.0f32; rows * 256];
    let mut dstop = vec![0.0f32; rows];
    for r in 0..rows {
        dchan[r * 256..(r + 1) * 256].copy_from_slice(&dlogits[r * 257..r * 257 + 256]);
        dstop[r] = dlogits[r * 257 + 256];
    }
    gemm_ata(&dchan, hidden, rows, 256, h, &mut g_dec[hwi..hwi + 256 * h], th);
    let db = colsum(&dchan, rows, 256);
    g_dec[hbi..hbi + 256].copy_from_slice(&db);
    let s = l.offs.stop[c];
    gemm_ata(&dstop, hidden, rows, 1, h, &mut g_om[s..s + h], th);
    let dbs = colsum(&dstop, rows, 1);
    g_om[s + h..s + h + 1].copy_from_slice(&dbs);
    let mut dh = vec![0.0f32; rows * h];
    gemm_nn(&dchan, &m.dec_p[hwi..hwi + 256 * h], rows, 256, h, &mut dh, th);
    let mut dh_stop = vec![0.0f32; rows * h];
    gemm_nn(&dstop, &m.om[s..s + h], rows, 1, h, &mut dh_stop, th);
    vadd_slice(&mut dh, &dh_stop);
    dh
}

/// Attention backward over full-width probabilities whose key mask is
/// already encoded as zero probabilities (the masked-softmax twin of the
/// pixel LM's causal `attn_bwd`).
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
            // dP[i][j] = dO[i]·V[j]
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
            // dV[j] = Σ_i P[i][j]·dO[i]
            work.fill(0.0);
            gemm_ata(&probs[pbase..pbase + t * t], &dob, t, t, dh, &mut work, 1);
            for c in 0..t {
                let d0 = (bi * t + c) * 3 * h + 2 * h + off;
                dqkv[d0..d0 + dh].copy_from_slice(&work[c * dh..(c + 1) * dh]);
            }
            // dQ[i] = Σ_j dS[i][j]·K[j]
            work.fill(0.0);
            gemm_nn(&ds, &kb, t, t, dh, &mut work, 1);
            for i in 0..t {
                let q0 = (bi * t + i) * 3 * h + off;
                dqkv[q0..q0 + dh].copy_from_slice(&work[i * dh..(i + 1) * dh]);
            }
            // dK[j] = Σ_i dS[i][j]·Q[i]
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

/// Cross-attention backward: returns (d_q_in, d_memory_norm_input) and
/// accumulates the query/kv/out/ff/norm parameter grads into `g_om`.
#[allow(clippy::too_many_arguments)] // POC kernel/driver signature: flat args keep the ported PyTorch call shape readable
fn cross_attn_bwd(
    l: &OmniLayout,
    m: &Omni,
    cross: &crate::omni::CrossCache,
    memory: &crate::omni::Memory,
    dh_out: &[f32],
    g_om: &mut [f32],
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
    let eps = l.cfg.layer_norm_eps;
    // final norm: h_out = norm(resid + ff_out)
    let mut dfin_w = vec![0.0f32; h];
    let mut dfin_b = vec![0.0f32; h];
    let mut sum_in = cross.resid.clone();
    vadd_slice(&mut sum_in, &cross.ff_out);
    let dsum = layernorm_bwd(
        &sum_in,
        &m.om[l.offs.fin_w..l.offs.fin_w + h],
        dh_out,
        h,
        eps,
        &mut dfin_w,
        &mut dfin_b,
    );
    g_om[l.offs.fin_w..l.offs.fin_w + h].copy_from_slice(&dfin_w);
    g_om[l.offs.fin_b..l.offs.fin_b + h].copy_from_slice(&dfin_b);
    // ff: ff_out = fc2(gelu(fc1(ln_ff(resid))))
    let dff_out = dsum.clone();
    gemm_ata(&dff_out, &cross.ff_mid, rows, h, ffn, &mut g_om[l.offs.f2w..l.offs.f2w + h * ffn], th);
    let db2 = colsum(&dff_out, rows, h);
    g_om[l.offs.f2b..l.offs.f2b + h].copy_from_slice(&db2);
    let mut dff_mid = vec![0.0f32; rows * ffn];
    gemm_nn(&dff_out, &m.om[l.offs.f2w..l.offs.f2w + h * ffn], rows, h, ffn, &mut dff_mid, th);
    gelu_grad(&cross.ff_pre, &mut dff_mid);
    gemm_ata(&dff_mid, &cross.ff_in, rows, ffn, h, &mut g_om[l.offs.f1w..l.offs.f1w + ffn * h], th);
    let db1 = colsum(&dff_mid, rows, ffn);
    g_om[l.offs.f1b..l.offs.f1b + ffn].copy_from_slice(&db1);
    let mut dff_in = vec![0.0f32; rows * h];
    gemm_nn(&dff_mid, &m.om[l.offs.f1w..l.offs.f1w + ffn * h], rows, ffn, h, &mut dff_in, th);
    let mut dfln_w = vec![0.0f32; h];
    let mut dfln_b = vec![0.0f32; h];
    let dresid_ln = layernorm_bwd(
        &cross.resid,
        &m.om[l.offs.fln_w..l.offs.fln_w + h],
        &dff_in,
        h,
        eps,
        &mut dfln_w,
        &mut dfln_b,
    );
    g_om[l.offs.fln_w..l.offs.fln_w + h].copy_from_slice(&dfln_w);
    g_om[l.offs.fln_b..l.offs.fln_b + h].copy_from_slice(&dfln_b);
    // resid = q_in + out(attended)
    let mut dresid = dsum;
    vadd_slice(&mut dresid, &dresid_ln);
    let mut dqi = dresid.clone(); // residual path to q_in
    gemm_ata(&dresid, &cross.attn_out, rows, h, h, &mut g_om[l.offs.o..l.offs.o + h * h], th);
    let mut dattn = vec![0.0f32; rows * h];
    gemm_nn(&dresid, &m.om[l.offs.o..l.offs.o + h * h], rows, h, h, &mut dattn, th);
    // attention backward per (b, head)
    let mut dq = vec![0.0f32; rows * h];
    let mut dk = vec![0.0f32; b * heads * n * dh];
    let mut dv = vec![0.0f32; b * heads * n * dh];
    let np = n.div_ceil(4) * 4;
    let mut vt = vec![0.0f32; dh * np];
    let mut kb = vec![0.0f32; n * dh];
    let mut dob = vec![0.0f32; tq * dh];
    let mut dp = vec![0.0f32; tq * np];
    let mut ds = vec![0.0f32; tq * n];
    // two scratch shapes: dV/dK land on [n][dh], dQ on [tq][dh]
    let mut work_kv = vec![0.0f32; n * dh];
    let mut work_q = vec![0.0f32; tq * dh];
    let mut qb = vec![0.0f32; tq * dh];
    let invsq = 1.0 / (dh as f32).sqrt();
    let probs = &cross.probs;
    // q = q_in · Wqᵀ (re-projected deterministically for the backward)
    let mut q_all = vec![0.0f32; rows * h];
    gemm_nt(&cross.q_in, &m.om[l.offs.q..l.offs.q + h * h], rows, h, h, &mut q_all, th);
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
                let prow = &probs[pbase + i * n..pbase + (i + 1) * n];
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
            // dV[j] = Σ_i P[i][j]·dO[i]
            gemm_ata(&probs[pbase..pbase + tq * n], &dob, tq, n, dh, &mut work_kv, 1);
            for c2 in 0..n {
                let d0 = ((bi * heads + hd) * n + c2) * dh;
                dv[d0..d0 + dh].copy_from_slice(&work_kv[c2 * dh..(c2 + 1) * dh]);
            }
            // dQ[i] = Σ_j dS[i][j]·K[j]
            gemm_nn(&ds, &kb, tq, n, dh, &mut work_q, 1);
            for i in 0..tq {
                let q0 = (bi * tq + i) * h + off;
                dq[q0..q0 + dh].copy_from_slice(&work_q[i * dh..(i + 1) * dh]);
            }
            // dK[j] = Σ_i dS[i][j]·Q[i]
            gemm_ata(&ds, &qb, tq, n, dh, &mut work_kv, 1);
            for c2 in 0..n {
                let d0 = ((bi * heads + hd) * n + c2) * dh;
                dk[d0..d0 + dh].copy_from_slice(&work_kv[c2 * dh..(c2 + 1) * dh]);
            }
        }
    }
    // query weight grads: q = q_in · Wqᵀ
    gemm_ata(&dq, &cross.q_in, rows, h, h, &mut g_om[l.offs.q..l.offs.q + h * h], th);
    let mut dq_in = vec![0.0f32; rows * h];
    gemm_nn(&dq, &m.om[l.offs.q..l.offs.q + h * h], rows, h, h, &mut dq_in, th);
    vadd_slice(&mut dqi, &dq_in);
    // K/V grads → head-concatenated [b*n][h] rows, then through the kv weight
    let to_rows = |src: &[f32]| {
        let mut r = vec![0.0f32; b * n * h];
        for bi in 0..b {
            for i in 0..n {
                for hd in 0..heads {
                    let s = ((bi * heads + hd) * n + i) * dh;
                    let d = (bi * n + i) * h + hd * dh;
                    r[d..d + dh].copy_from_slice(&src[s..s + dh]);
                }
            }
        }
        r
    };
    let dk_rows = to_rows(&dk);
    let dv_rows = to_rows(&dv);
    let bmn = b * n;
    gemm_ata(&dk_rows, &memory.mn, bmn, h, h, &mut g_om[l.offs.kv..l.offs.kv + h * h], th);
    gemm_ata(&dv_rows, &memory.mn, bmn, h, h, &mut g_om[l.offs.kv + h * h..l.offs.kv + 2 * h * h], th);
    let mut dmn = vec![0.0f32; bmn * h];
    let mut tmp = vec![0.0f32; bmn * h];
    gemm_nn(&dk_rows, &m.om[l.offs.kv..l.offs.kv + h * h], bmn, h, h, &mut dmn, th);
    gemm_nn(&dv_rows, &m.om[l.offs.kv + h * h..l.offs.kv + 2 * h * h], bmn, h, h, &mut tmp, th);
    vadd_slice(&mut dmn, &tmp);
    (dqi, dmn)
}

/// The full Omni backward. `meta` re-derives the metadata-embedding indices.
/// Returns (g_dec, g_om).
pub fn backward(
    m: &Omni,
    fwd: &OmniFwd,
    meta: &[i32],
    dlg: [Vec<f32>; 3],
    th: usize,
) -> (Vec<f32>, Vec<f32>) {
    let l = &m.layout;
    let h = l.h;
    let heads = l.heads;
    let ffn = l.ffn;
    let b = fwd.memory.b;
    let n = fwd.memory.n;
    let t1 = fwd.t1;
    let rows = b * t1;
    let bmn = b * n;
    let eps = l.cfg.layer_norm_eps;
    let mut g_dec = vec![0.0f32; l.dec.total];
    let mut g_om = vec![0.0f32; l.offs.total];

    // 1) score heads + conditioning chain (reverse: B → G → R)
    let dh2 = score_bwd(l, m, 2, &dlg[2], &fwd.h2, &mut g_dec, &mut g_om, th);
    let mut dh1 = dh2.clone();
    let cond_g = l.cond_g_off();
    for r in 0..rows {
        let e = cond_g + fwd.c_g[r] as usize * h;
        for j in 0..h {
            g_dec[e + j] += dh2[r * h + j];
        }
    }
    let dh1_g = score_bwd(l, m, 1, &dlg[1], &fwd.h1, &mut g_dec, &mut g_om, th);
    vadd_slice(&mut dh1, &dh1_g);
    let mut dh0 = dh1.clone();
    let cond_r = l.cond_r_off();
    for r in 0..rows {
        let e = cond_r + fwd.c_r[r] as usize * h;
        for j in 0..h {
            g_dec[e + j] += dh1[r * h + j];
        }
    }
    let dh0_r = score_bwd(l, m, 0, &dlg[0], &fwd.h0, &mut g_dec, &mut g_om, th);
    vadd_slice(&mut dh0, &dh0_r);

    // 2) cross-attention backward
    let (dqi, dmn) = cross_attn_bwd(l, m, &fwd.cross, &fwd.memory, &dh0, &mut g_om, th);

    // 3) decoder stack backward
    let mut dxn = vec![0.0f32; rows * h];
    if fwd.cross.tq == t1 {
        // full teacher-forced decode: q rows are [b * t1] in order
        dxn.copy_from_slice(&dqi);
    } else {
        // last_only (generation) — gradient flows to the last row only;
        // defined for completeness, never used for training
        for bi in 0..b {
            let dst = (bi * t1 + (t1 - 1)) * h;
            let src = bi * h;
            dxn[dst..dst + h].copy_from_slice(&dqi[src..src + h]);
        }
    }
    let lnf = 3 + l.dec.layers * 12;
    let lnfwi = l.dec.off(lnf);
    let lnfbi = l.dec.off(lnf + 1);
    let mut dlnfw = vec![0.0f32; h];
    let mut dlnfb = vec![0.0f32; h];
    let dx_out = layernorm_bwd(&fwd.dec_xf, &m.dec_p[lnfwi..lnfwi + h], &dxn, h, eps, &mut dlnfw, &mut dlnfb);
    g_dec[lnfwi..lnfwi + h].copy_from_slice(&dlnfw);
    g_dec[lnfbi..lnfbi + h].copy_from_slice(&dlnfb);
    let dx0 = crate::model::stack_backward(&l.dec, &m.dec_p, &fwd.dec_blocks, dx_out, &mut g_dec, b, t1, th);
    // decoder input projection + position grads
    let (emb_w, emb_b) = l.dec.s(0);
    let (pos_i, pos_len) = l.dec.s(2);
    let x3: Vec<f32> = fwd.prev.iter().map(|&by| by as f32 / 127.5 - 1.0).collect();
    gemm_ata(&dx0, &x3, rows, h, 3, &mut g_dec[emb_w..emb_w + h * 3], th);
    let db = colsum(&dx0, rows, h);
    g_dec[emb_b..emb_b + h].copy_from_slice(&db);
    let mut dpos = vec![0.0f32; pos_len];
    for r in 0..rows {
        let pos = r % t1;
        for j in 0..h {
            dpos[pos * h + j] += dx0[r * h + j];
        }
    }
    for (i, &v) in dpos.iter().enumerate() {
        g_dec[pos_i + i] += v;
    }

    // 4) memory norm backward
    let mut dmn_w = vec![0.0f32; h];
    let mut dmn_b = vec![0.0f32; h];
    let dh_enc = layernorm_bwd(
        &fwd.memory.h_enc,
        &m.om[l.offs.mn_w..l.offs.mn_w + h],
        &dmn,
        h,
        eps,
        &mut dmn_w,
        &mut dmn_b,
    );
    g_om[l.offs.mn_w..l.offs.mn_w + h].copy_from_slice(&dmn_w);
    g_om[l.offs.mn_b..l.offs.mn_b + h].copy_from_slice(&dmn_b);

    // 5) encoder blocks in reverse (masked)
    let mut dx = dh_enc;
    for li in (0..l.cfg.num_encoder_layers).rev() {
        let s = l.enc_slots(li);
        let (ln1wi, ln1bi, qkvwi, projwi, ln2wi, ln2bi, f1wi, f1bi, f2wi, f2bi) =
            (s[0].0, s[1].0, s[2].0, s[4].0, s[6].0, s[7].0, s[8].0, s[9].0, s[10].0, s[11].0);
        let bc = &fwd.memory.enc[li];
        gemm_ata(&dx, &bc.f1, bmn, h, ffn, &mut g_om[f2wi..f2wi + h * ffn], th);
        let db = colsum(&dx, bmn, h);
        g_om[f2bi..f2bi + h].copy_from_slice(&db);
        let mut dg1 = vec![0.0f32; bmn * ffn];
        gemm_nn(&dx, &m.om[f2wi..f2wi + h * ffn], bmn, h, ffn, &mut dg1, th);
        gelu_grad(&bc.f1pre, &mut dg1);
        let mut dx_mid = dx.clone();
        gemm_ata(&dg1, &bc.n2, bmn, ffn, h, &mut g_om[f1wi..f1wi + ffn * h], th);
        let db1 = colsum(&dg1, bmn, ffn);
        g_om[f1bi..f1bi + ffn].copy_from_slice(&db1);
        let mut dn2 = vec![0.0f32; bmn * h];
        gemm_nn(&dg1, &m.om[f1wi..f1wi + ffn * h], bmn, ffn, h, &mut dn2, th);
        let mut dln2w = vec![0.0f32; h];
        let mut dln2b = vec![0.0f32; h];
        let dxm2 = layernorm_bwd(&bc.x_mid, &m.om[ln2wi..ln2wi + h], &dn2, h, eps, &mut dln2w, &mut dln2b);
        vadd_slice(&mut dx_mid, &dxm2);
        g_om[ln2wi..ln2wi + h].copy_from_slice(&dln2w);
        g_om[ln2bi..ln2bi + h].copy_from_slice(&dln2b);
        gemm_ata(&dx_mid, &bc.attn, bmn, h, h, &mut g_om[projwi..projwi + h * h], th);
        let mut dattn = vec![0.0f32; bmn * h];
        gemm_nn(&dx_mid, &m.om[projwi..projwi + h * h], bmn, h, h, &mut dattn, th);
        let dqkv = attn_bwd_masked(&dattn, &bc.qkv, &bc.probs, b, n, h, heads);
        gemm_ata(&dqkv, &bc.n1, bmn, 3 * h, h, &mut g_om[qkvwi..qkvwi + 3 * h * h], th);
        let mut dn1 = vec![0.0f32; bmn * h];
        gemm_nn(&dqkv, &m.om[qkvwi..qkvwi + 3 * h * h], bmn, 3 * h, h, &mut dn1, th);
        let mut dln1w = vec![0.0f32; h];
        let mut dln1b = vec![0.0f32; h];
        let mut dx_blk = layernorm_bwd(&bc.x_in, &m.om[ln1wi..ln1wi + h], &dn1, h, eps, &mut dln1w, &mut dln1b);
        vadd_slice(&mut dx_blk, &dx_mid);
        g_om[ln1wi..ln1wi + h].copy_from_slice(&dln1w);
        g_om[ln1bi..ln1bi + h].copy_from_slice(&dln1b);
        dx = dx_blk;
    }

    // 6) source embedding backward
    // position scatter (row i sits at position i % n)
    let mut dpos_src = vec![0.0f32; n * h];
    for r in 0..bmn {
        let pos = r % n;
        for j in 0..h {
            dpos_src[pos * h + j] += dx[r * h + j];
        }
    }
    for (i, &v) in dpos_src.iter().enumerate() {
        g_om[l.offs.pos + i] += v;
    }
    // metadata scatters (dx flows through all four additive embeddings)
    for r in 0..bmn {
        let (kind, length, start, frame) = (
            meta[r * 4] as usize,
            meta[r * 4 + 1].clamp(0, l.media_w as i32) as usize,
            meta[r * 4 + 2] as usize,
            meta[r * 4 + 3] as usize,
        );
        for (at, idx) in [
            (l.offs.kind, kind),
            (l.offs.length, length),
            (l.offs.start, start),
            (l.offs.frame, frame),
        ] {
            let e = at + idx * h;
            for j in 0..h {
                g_om[e + j] += dx[r * h + j];
            }
        }
    }
    // where-select + text/media paths: keyed on the ACTUAL source width the
    // forward saw (the fast all-text path delivers text_w-wide rows even when
    // the layout supports media widths)
    let general = fwd.src.width == l.media_w;
    if general {
        // non-text rows feed the media weight (+ the audio feature path);
        // text rows feed the text projection
        let mut dmedia_rows = vec![0.0f32; bmn * h];
        for r in 0..bmn {
            if meta[r * 4] != TEXT {
                dmedia_rows[r * h..(r + 1) * h].copy_from_slice(&dx[r * h..(r + 1) * h]);
            }
        }
        // dW[out=h][in=media_w] = Σ_rows dmediaᵀ·values (width == media_w here)
        gemm_ata(&dmedia_rows, &fwd.src.values, bmn, h, fwd.src.width, &mut g_om[l.offs.media_w..l.offs.media_w + h * l.media_w], th);
        let dbm = colsum(&dmedia_rows, bmn, h);
        g_om[l.offs.media_b..l.offs.media_b + h].copy_from_slice(&dbm);
        // audio feature path: dlin = sign(features)·dfeatures; dW = dlinᵀ·pcm
        if !fwd.src.audio_rows.is_empty() {
            let na = fwd.src.audio_rows.len();
            let mut dlin = vec![0.0f32; na * h];
            for (r, &row) in fwd.src.audio_rows.iter().enumerate() {
                for j in 0..h {
                    let f = fwd.src.features[r * h + j];
                    let sgn = if f == 0.0 { 0.0 } else { f.signum() };
                    dlin[r * h + j] = sgn * dx[row * h + j];
                }
            }
            gemm_ata(&dlin, &fwd.src.pcm, na, h, l.wf_in, &mut g_om[l.offs.wf..l.offs.wf + h * l.wf_in], th);
        }
        let mut dxtp = vec![0.0f32; bmn * h];
        for r in 0..bmn {
            if meta[r * 4] == TEXT {
                dxtp[r * h..(r + 1) * h].copy_from_slice(&dx[r * h..(r + 1) * h]);
            }
        }
        let mut dtp_rows = vec![0.0f32; bmn * l.tp_in];
        gemm_nn(&dxtp, &m.om[l.offs.tp_w..l.offs.tp_w + l.tp_in * h], bmn, h, l.tp_in, &mut dtp_rows, th);
        gemm_ata(&dxtp, &fwd.src.text_in, bmn, h, l.tp_in, &mut g_om[l.offs.tp_w..l.offs.tp_w + l.tp_in * h], th);
        let dbt = colsum(&dxtp, bmn, h);
        g_om[l.offs.tp_b..l.offs.tp_b + h].copy_from_slice(&dbt);
        // text_channels scatter: the demb part of dtext_in, masked by activity
        let tw_d = crate::omni::TEXT_EMB_DIM;
        let sw = fwd.src.width;
        for r in 0..bmn {
            for j in 0..l.text_w {
                if fwd.src.active[r * sw + j] {
                    let id = fwd.src.ids[r * l.text_w + j] as usize;
                    let e = l.offs.tc + id * tw_d;
                    for d in 0..tw_d {
                        g_om[e + d] += dtp_rows[r * l.tp_in + l.text_w + j * tw_d + d];
                    }
                }
            }
        }
    } else {
        // fast path: every row goes through text_proj
        let mut dtp_rows = vec![0.0f32; bmn * l.tp_in];
        gemm_nn(&dx, &m.om[l.offs.tp_w..l.offs.tp_w + l.tp_in * h], bmn, h, l.tp_in, &mut dtp_rows, th);
        gemm_ata(&dx, &fwd.src.text_in, bmn, h, l.tp_in, &mut g_om[l.offs.tp_w..l.offs.tp_w + l.tp_in * h], th);
        let dbt = colsum(&dx, bmn, h);
        g_om[l.offs.tp_b..l.offs.tp_b + h].copy_from_slice(&dbt);
        let tw_d = crate::omni::TEXT_EMB_DIM;
        let sw = fwd.src.width;
        for r in 0..bmn {
            for j in 0..l.text_w {
                if fwd.src.active[r * sw + j] {
                    let id = fwd.src.ids[r * l.text_w + j] as usize;
                    let e = l.offs.tc + id * tw_d;
                    for d in 0..tw_d {
                        g_om[e + d] += dtp_rows[r * l.tp_in + l.text_w + j * tw_d + d];
                    }
                }
            }
        }
    }
    (g_dec, g_om)
}
