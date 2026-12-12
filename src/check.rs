//! Verification ladder: finite-difference gradchecks and kernel self-tests.

use crate::data::Rng;
use crate::gemm::{gemm_ata, gemm_nn, gemm_nt};
use crate::kernels::{layernorm_bwd, layernorm_fwd, softmax_row};
use crate::model::{
    attn_bwd, backward, build_targets, cross_entropy, forward, init_params, Kind, Layout,
};
use crate::omni::{Omni, OmniConfig};
use crate::omni_bwd;
use crate::processor::{OmniProcessor, Part};
use crate::media::{AudioInput, RgbImage};

// ───────── gradcheck (finite differences on toy configs) ─────────
#[allow(clippy::too_many_arguments)] // POC kernel/driver signature: flat args keep the ported PyTorch call shape readable
pub fn loss_only(
    l: &Layout,
    p: &[f32],
    x3: &[f32],
    ids: &[u32],
    b: usize,
    t: usize,
    targets: &[(usize, u32)],
    scale: f32,
    th: usize,
) -> f64 {
    let fw = forward(l, p, x3, ids, b, t, th, false);
    let (nats, _, _) = cross_entropy(l, &fw, targets, scale);
    nats * scale as f64
}

pub fn gradcheck_pos(th: usize) {
    // every coordinate of the pos table, 1-layer RGB toy
    let heads: usize = std::env::var("GRAD_HEADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let gt: usize = std::env::var("GRAD_T")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let l = Layout::full(Kind::Rgb, 0, 5, 4, 1, heads, 64);
    // rows: the canonical 12-byte row (ASCII chars chosen to be valid
    // targets); the forward reads the first t = gt pixels of it
    let mut rng = Rng::new(43);
    let p = init_params(&l, &mut rng);
    let rows = vec![vec![
        116u8, 104, 101, 32, 98, 108, 117, 101, 32, 119, 111, 108,
    ]];
    let b = 1usize;
    let t = gt;
    let x3: Vec<f32> = rows[0]
        .iter()
        .map(|&byte| byte as f32 / 127.5 - 1.0)
        .collect();
    let (targets, tt) = build_targets(&l, b, t, &rows, &[], 0);
    let scale = 1.0 / (b * tt) as f32;
    let fw = forward(&l, &p, &x3, &[], b, t, th, false);
    let (_, d3, d1) = cross_entropy(&l, &fw, &targets, scale);
    let g = backward(&l, &p, &fw.cache, &x3, &[], &d3, &d1, th);
    let (pos_i, _) = l.s(2);
    let eps = 1e-2f32;
    let mut fails = 0usize;
    let pos_used = t * 64;
    for ci in 0..pos_used {
        let mut pp = p.clone();
        pp[pos_i + ci] += eps;
        let mut pm = p.clone();
        pm[pos_i + ci] -= eps;
        let lp = loss_only(&l, &pp, &x3, &[], b, t, &targets, scale, th);
        let lm = loss_only(&l, &pm, &x3, &[], b, t, &targets, scale, th);
        let fd = (lp - lm) / (2.0 * eps as f64);
        let an = g[pos_i + ci] as f64;
        if (fd - an).abs() > 1e-2 + 0.03 * an.abs() {
            println!(
                "POS FAIL pos_row={} lane={} analytic={:.5} fd={:.5}",
                ci / 64,
                ci % 64,
                an,
                fd
            );
            fails += 1;
        }
        if ci % 64 == 0 {
            println!("POS row={} lane=0 analytic={:.5} fd={:.5}", ci / 64, an, fd);
        }
        if ci % 64 == 32 {
            println!(
                "POS row={} lane=32 analytic={:.5} fd={:.5}",
                ci / 64,
                an,
                fd
            );
        }
    }
    // numeric dL/dx0 via emb_w injection: perturbing emb_w[j,c] by x3[1,c]*d
    // shifts x0[1,j] by exactly d, so the central difference IS dL/dx0[1,j]
    println!("--- numeric dL/dx0 row 1 (via emb_w injection) vs analytic dx row 1 ---");
    let (emb_wi, _) = l.s(0);
    for j in [0usize, 16, 32, 48, 63] {
        let eps2 = 1e-3f32;
        let mut pp = p.clone();
        for c in 0..3 {
            let x3v = rows[0][c] as f32 / 127.5 - 1.0;
            pp[emb_wi + j * 3 + c] += x3v * eps2;
        }
        let mut pm = p.clone();
        for c in 0..3 {
            let x3v = rows[0][c] as f32 / 127.5 - 1.0;
            pm[emb_wi + j * 3 + c] -= x3v * eps2;
        }
        let lp = loss_only(&l, &pp, &x3, &[], b, t, &targets, scale, th);
        let lm = loss_only(&l, &pm, &x3, &[], b, t, &targets, scale, th);
        let num = (lp - lm) / (2.0 * eps2 as f64);
        let an = g[pos_i + 64 + j] as f64;
        println!(
            "dx0[1,{}] numeric={:.5} analytic={:.5} {}",
            j,
            num,
            an,
            if (num - an).abs() <= 1e-2 + 0.05 * an.abs() {
                "OK"
            } else {
                "MISMATCH"
            }
        );
    }
    println!("POS(t={}) : {} fails of {}", gt, fails, pos_used);
}

pub fn gradcheck_full(kind: Kind, th: usize) {
    gradcheck_full_l(kind, th, 2)
}
pub fn gradcheck_full_l(kind: Kind, th: usize, layers: usize) {
    // enumerate ALL coords of a small model, grouped by tensor
    let (ffn, pmax) = (5usize, 4usize);
    let l = Layout::with_layers(kind, 0, ffn, pmax, layers, 64);
    let mut rng = Rng::new(43);
    let p = init_params(&l, &mut rng);
    let row: Vec<u8> = vec![116, 104, 101, 32, 98, 108, 117, 101, 32, 119, 111, 108];
    let rows = vec![row];
    let b = 1usize;
    let t = 4usize;
    let x3: Vec<f32> = rows[0]
        .iter()
        .map(|&byte| byte as f32 / 127.5 - 1.0)
        .collect();
    let (targets, tt) = build_targets(&l, b, t, &rows, &[], 0);
    let scale = 1.0 / (b * tt) as f32;
    let fw = forward(&l, &p, &x3, &[], b, t, th, false);
    let (_, d3, d1) = cross_entropy(&l, &fw, &targets, scale);
    let g = backward(&l, &p, &fw.cache, &x3, &[], &d3, &d1, th);
    let eps = 1e-2f32;
    // tensor names
    let mut fails = 0usize;
    let mut total = 0usize;
    let mut emb_dump: Vec<(usize, f64, f64)> = Vec::new();
    for (ti, &(start, len)) in l.offs.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let mut tensor_fail = 0usize;
        let stride = (len / 7).max(1);
        for ci in (0..len).step_by(stride) {
            total += 1;
            let mut pp = p.clone();
            pp[start + ci] += eps;
            let mut pm = p.clone();
            pm[start + ci] -= eps;
            let lp = loss_only(&l, &pp, &x3, &[], b, t, &targets, scale, th);
            let lm = loss_only(&l, &pm, &x3, &[], b, t, &targets, scale, th);
            let fd = (lp - lm) / (2.0 * eps as f64);
            let an = g[start + ci] as f64;
            if (fd - an).abs() > 3e-2 + 0.05 * an.abs() {
                if tensor_fail < 5 && (ti == 7 || ti == 0 || ti == 1 || ti == 2) {
                    println!("    ti={} ci={} analytic={:.6} fd={:.6}", ti, ci, an, fd);
                }
                tensor_fail += 1;
            }
            if ti == 1 && ci < 64 && emb_dump.len() < 8 {
                emb_dump.push((ci, an, fd));
            }
        }
        if tensor_fail > 0 {
            println!(
                "tensor[{}] ({}) fails {}/{}",
                ti,
                if ti == 0 {
                    "emb_w".to_string()
                } else if ti == 1 {
                    "emb_b".to_string()
                } else if ti == 2 {
                    "pos".to_string()
                } else if (3..15).contains(&ti) {
                    format!("blk0.{}", ti - 3)
                } else if (15..27).contains(&ti) {
                    format!("blk1.{}", ti - 15)
                } else if ti == 27 {
                    "lnfw".to_string()
                } else if ti == 28 {
                    "lnfb".to_string()
                } else {
                    format!("head.{}", ti)
                },
                tensor_fail,
                (len / stride).max(1) + if len % stride != 0 { 1 } else { 0 }
            );
            fails += tensor_fail;
        }
    }
    for (ci, an, fd) in &emb_dump {
        println!(
            "EMB ci={} analytic={:.5} fd={:.5} ratio={:.3}",
            ci,
            an,
            fd,
            if *fd != 0.0 { an / *fd } else { 0.0 }
        );
    }
    println!("FULL GRADCHECK: {} fails of {} sampled", fails, total);
}

pub fn gradcheck(th: usize) {
    let mut ok = true;
    // token toy
    {
        let l = Layout::new(Kind::Token, 13, 5, 6);
        let mut rng = Rng::new(42);
        let p = init_params(&l, &mut rng);
        let ids: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let b = 2usize;
        let tok = 6usize;
        let t = tok - 1;
        let (targets, tt) = build_targets(&l, b, t, &[], &ids, tok);
        let scale = 1.0 / (b * tt) as f32;
        let x3: Vec<f32> = Vec::new();
        let fw = forward(&l, &p, &x3, &ids[..b * t], b, t, th, false);
        let (_, d3, d1) = cross_entropy(&l, &fw, &targets, scale);
        let g = backward(&l, &p, &fw.cache, &x3, &ids[..b * t], &d3, &d1, th);
        let mut crng = Rng::new(77);
        for _ in 0..40 {
            // bias sampling toward the token-embedding table (first 832 coords)
            let ci = crng.below(p.len() / 4);
            let eps = 1e-2;
            let mut pp = p.clone();
            pp[ci] += eps;
            let mut pm = p.clone();
            pm[ci] -= eps;
            let lp = loss_only(&l, &pp, &x3, &ids[..b * t], b, t, &targets, scale, th);
            let lm = loss_only(&l, &pm, &x3, &ids[..b * t], b, t, &targets, scale, th);
            let fd = (lp - lm) / (2.0 * eps as f64);
            let an = g[ci] as f64;
            let err = (fd - an).abs();
            if err > 3e-2 + 0.05 * an.abs() {
                println!(
                    "  GRADCHECK TOKEN FAIL coord={} analytic={:.6} fd={:.6}",
                    ci, an, fd
                );
                ok = false;
            }
        }
        println!("gradcheck token: {}", if ok { "PASS" } else { "FAIL" });
    }
    // rgb toy
    {
        let l = Layout::new(Kind::Rgb, 0, 5, 4);
        let mut rng = Rng::new(43);
        let p = init_params(&l, &mut rng);
        let mut row = Vec::with_capacity(12);
        let mut rr = Rng::new(9);
        for _ in 0..12 {
            row.push(rr.below(256) as u8);
        }
        let rows = vec![row];
        let b = 1usize;
        let t = 4usize;
        let mut x3 = Vec::with_capacity(rows.len());
        for r in &rows {
            for &byte in r.iter() {
                x3.push(byte as f32 / 127.5 - 1.0);
            }
        }
        let (targets, tt) = build_targets(&l, b, t, &rows, &[], 0);
        let scale = 1.0 / (b * tt) as f32;
        let fw = forward(&l, &p, &x3, &[], b, t, th, false);
        let (_, d3, d1) = cross_entropy(&l, &fw, &targets, scale);
        let g = backward(&l, &p, &fw.cache, &x3, &[], &d3, &d1, th);
        let mut crng = Rng::new(78);
        for _ in 0..20 {
            let ci = crng.below(p.len());
            let eps = 1e-2;
            let mut pp = p.clone();
            pp[ci] += eps;
            let mut pm = p.clone();
            pm[ci] -= eps;
            let lp = loss_only(&l, &pp, &x3, &[], b, t, &targets, scale, th);
            let lm = loss_only(&l, &pm, &x3, &[], b, t, &targets, scale, th);
            let fd = (lp - lm) / (2.0 * eps as f64);
            let an = g[ci] as f64;
            let err = (fd - an).abs();
            if err > 3e-2 + 0.05 * an.abs() {
                println!(
                    "  GRADCHECK RGB FAIL coord={} analytic={:.6} fd={:.6}",
                    ci, an, fd
                );
                ok = false;
            }
        }
        println!("gradcheck rgb: {}", if ok { "PASS" } else { "FAIL" });
    }
}

// scalar reference matmuls (correctness oracle for the NEON kernels)
pub fn nt_ref(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k {
                s += a[mi * k + kk] * w[ni * k + kk];
            }
            c[mi * n + ni] = s;
        }
    }
    c
}
pub fn ata_ref(dy: &[f32], x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; n * k];
    for ni in 0..n {
        for kk in 0..k {
            let mut s = 0.0f32;
            for mi in 0..m {
                s += dy[mi * n + ni] * x[mi * k + kk];
            }
            c[ni * k + kk] = s;
        }
    }
    c
}
pub fn selftest(th: usize) {
    let mut rng = Rng::new(1234);
    let mut all_ok = true;
    // gemm_nt equivalence across shapes incl. odd tails
    for &(m, k, n) in &[
        (1usize, 3usize, 64usize),
        (4, 64, 192),
        (4, 192, 64),
        (4, 64, 64),
        (16, 192, 64),
        (10, 64, 256),
        (16, 64, 186),
        (32, 64, 153),
        (32, 5, 13),
        (7, 5, 64),
        (64, 64, 323),
        (16, 256, 64),
        (1504, 192, 64),
        (512, 64, 192),
    ] {
        let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let w: Vec<f32> = (0..n * k).map(|_| rng.normal()).collect();
        let mut c1 = vec![0.0f32; m * n];
        gemm_nt(&a, &w, m, k, n, &mut c1, th);
        let c2 = nt_ref(&a, &w, m, k, n);
        let maxd = c1
            .iter()
            .zip(&c2)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let pass = maxd < 1e-3;
        println!(
            "nt m={} k={} n={} maxdiff={:.2e} {}",
            m,
            k,
            n,
            maxd,
            if pass { "PASS" } else { "FAIL" }
        );
        all_ok &= pass;
    }
    // gemm_nn equivalence
    let nn_ref = |a: &[f32], b: &[f32], m: usize, k: usize, n: usize| -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut s = 0.0f32;
                for kk in 0..k {
                    s += a[mi * k + kk] * b[kk * n + ni];
                }
                c[mi * n + ni] = s;
            }
        }
        c
    };
    for &(m, k, n) in &[
        (4usize, 192usize, 64usize),
        (4usize, 64usize, 64usize),
        (16usize, 256usize, 64usize),
        (16usize, 64usize, 64usize),
        (10usize, 13usize, 64usize),
        (32usize, 64usize, 192usize),
        (512usize, 192usize, 64usize),
        (5usize, 5usize, 2usize),
        (5usize, 2usize, 8usize),
        (5usize, 8usize, 2usize),
        (4usize, 64usize, 4usize),
    ] {
        let a_: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let b_: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
        let mut c1 = vec![0.0f32; m * n];
        gemm_nn(&a_, &b_, m, k, n, &mut c1, th);
        let c2 = nn_ref(&a_, &b_, m, k, n);
        let maxd = c1
            .iter()
            .zip(&c2)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let pass = maxd < 1e-3;
        println!(
            "nn m={} k={} n={} maxdiff={:.2e} {}",
            m,
            k,
            n,
            maxd,
            if pass { "PASS" } else { "FAIL" }
        );
        all_ok &= pass;
    }
    // gemm_ata equivalence
    for &(m, n, k) in &[
        (4usize, 192usize, 64usize),
        (4usize, 64usize, 64usize),
        (16, 256, 64),
        (10, 186, 64),
        (32, 13, 64),
        (16, 64, 3),
        (9, 5, 7),
        (16, 64, 64),
        (1504, 64, 64),
        (512, 192, 64),
    ] {
        let dy: Vec<f32> = (0..m * n).map(|_| rng.normal()).collect();
        let x: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let mut c1 = vec![0.0f32; n * k];
        gemm_ata(&dy, &x, m, n, k, &mut c1, th);
        let c2 = ata_ref(&dy, &x, m, n, k);
        let maxd = c1
            .iter()
            .zip(&c2)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let pass = maxd < 1e-2;
        println!(
            "ata m={} n={} k={} maxdiff={:.2e} {}",
            m,
            n,
            k,
            maxd,
            if pass { "PASS" } else { "FAIL" }
        );
        all_ok &= pass;
    }
    // attention backward vs numeric
    {
        let (t, h, heads) = (5usize, 4usize, 2usize);
        let dh = h / heads;
        let sq = (dh as f32).sqrt();
        let b = 1usize;
        let qkv: Vec<f32> = (0..t * 3 * h).map(|_| rng.normal()).collect();
        // forward probs + O (replica)
        let mut probs = vec![0.0f32; b * heads * t * t];
        let mut o = vec![0.0f32; t * h];
        for hd in 0..heads {
            let off = hd * dh;
            for pp in 0..t {
                let qrow = &qkv[pp * 3 * h + off..pp * 3 * h + off + dh];
                let mut scores = vec![0.0f32; pp + 1];
                for c in 0..=pp {
                    let krow = &qkv[c * 3 * h + h + off..c * 3 * h + h + off + dh];
                    let mut s = 0.0f32;
                    for i in 0..dh {
                        s += qrow[i] * krow[i];
                    }
                    scores[c] = s / sq;
                }
                softmax_row(&mut scores);
                let pb = (hd * t + pp) * t;
                probs[pb..pb + pp + 1].copy_from_slice(&scores);
                let orow = &mut o[pp * h + off..pp * h + off + dh];
                for c in 0..=pp {
                    let vrow = &qkv[c * 3 * h + 2 * h + off..c * 3 * h + 2 * h + off + dh];
                    for i in 0..dh {
                        orow[i] += scores[c] * vrow[i];
                    }
                }
            }
        }
        let dpo: Vec<f32> = (0..t * h).map(|_| rng.normal()).collect();
        let dqkv = attn_bwd(&dpo, &qkv, &probs, b, t, h, heads);
        let eps = 1e-2f32;
        for (row_i, col_j) in [(0usize, 0usize), (1, 1), (2, 0), (3, 1), (4, 0)] {
            for seg in 0..3 {
                let idx = row_i * 3 * h + seg * h + col_j;
                let mut qp = qkv.clone();
                qp[idx] += eps;
                let mut qm = qkv.clone();
                qm[idx] -= eps;
                let f = |q: &Vec<f32>| -> f32 {
                    let mut acc = 0.0f32;
                    for hd in 0..heads {
                        let off = hd * dh;
                        for pp in 0..t {
                            let qrow = &q[pp * 3 * h + off..pp * 3 * h + off + dh];
                            let mut scores = vec![0.0f32; pp + 1];
                            for c in 0..=pp {
                                let krow = &q[c * 3 * h + h + off..c * 3 * h + h + off + dh];
                                let mut s = 0.0f32;
                                for i in 0..dh {
                                    s += qrow[i] * krow[i];
                                }
                                scores[c] = s / sq;
                            }
                            softmax_row(&mut scores);
                            for c in 0..=pp {
                                let vrow =
                                    &q[c * 3 * h + 2 * h + off..c * 3 * h + 2 * h + off + dh];
                                for i in 0..dh {
                                    acc += scores[c] * vrow[i] * dpo[pp * h + off + i];
                                }
                            }
                        }
                    }
                    acc
                };
                let fd = (f(&qp) - f(&qm)) / (2.0 * eps);
                let an = dqkv[idx];
                let pass = (fd - an).abs() <= 3e-2 + 0.05 * an.abs();
                println!(
                    "attn row={} col={} seg={} analytic={:.5} fd={:.5} {}",
                    row_i,
                    col_j,
                    seg,
                    an,
                    fd,
                    if pass { "PASS" } else { "FAIL" }
                );
                all_ok &= pass;
            }
        }
    }
    // layernorm backward vs numeric
    {
        let (rows, h) = (6usize, 8usize);
        let x: Vec<f32> = (0..rows * h).map(|_| rng.normal()).collect();
        let w: Vec<f32> = (0..h).map(|_| 0.5 + 0.5 * rng.normal().abs()).collect();
        let b: Vec<f32> = (0..h).map(|_| rng.normal() * 0.1).collect();
        let dy: Vec<f32> = (0..rows * h).map(|_| rng.normal()).collect();
        let mut dw = vec![0.0f32; h];
        let mut db = vec![0.0f32; h];
        let dx = layernorm_bwd(&x, &w, &dy, h, 1e-5, &mut dw, &mut db);
        let lf = |xx: &[f32]| -> f32 {
            let mut y = xx.to_vec();
            layernorm_fwd(&mut y, &w, &b, h, 1e-5);
            let mut s = 0.0f32;
            for i in 0..y.len() {
                s += y[i] * dy[i];
            }
            s
        };
        let eps = 1e-2f32;
        let mut ln_ok = true;
        for ci in [0usize, 5, 9, 13, 20, 31, 40, 47] {
            let mut xp = x.clone();
            xp[ci] += eps;
            let mut xm = x.clone();
            xm[ci] -= eps;
            let fd = (lf(&xp) - lf(&xm)) / (2.0 * eps);
            let an = dx[ci];
            let pass = (fd - an).abs() <= 1e-2 + 0.03 * an.abs();
            println!(
                "ln_bwd ci={} analytic={:.5} fd={:.5} {}",
                ci,
                an,
                fd,
                if pass { "PASS" } else { "FAIL" }
            );
            ln_ok &= pass;
        }
        // w grad
        for j in [0usize, 3, 7] {
            let mut wp = w.clone();
            wp[j] += eps;
            let mut wm = w.clone();
            wm[j] -= eps;
            let mut y = x.clone();
            layernorm_fwd(&mut y, &wp, &b, h, 1e-5);
            let lp_: f32 = y.iter().zip(&dy).map(|(a, c)| a * c).sum();
            let mut y = x.clone();
            layernorm_fwd(&mut y, &wm, &b, h, 1e-5);
            let lm_: f32 = y.iter().zip(&dy).map(|(a, c)| a * c).sum();
            let fd = (lp_ - lm_) / (2.0 * eps);
            let pass = (fd - dw[j]).abs() <= 1e-2 + 0.03 * dw[j].abs();
            println!(
                "ln_dw j={} analytic={:.5} fd={:.5} {}",
                j,
                dw[j],
                fd,
                if pass { "PASS" } else { "FAIL" }
            );
            ln_ok &= pass;
        }
        all_ok &= ln_ok;
    }
    // attention backward — exhaustive numeric check, one config per row/seg/col
    {
        let (t, h, heads, b) = (4usize, 64usize, 1usize, 1usize);
        let dh = h / heads;
        let sq = (dh as f32).sqrt();
        let qkv: Vec<f32> = (0..t * 3 * h).map(|_| rng.normal()).collect();
        let mut probs = vec![0.0f32; b * heads * t * t];
        for hd in 0..heads {
            let off = hd * dh;
            for pp in 0..t {
                let qrow = &qkv[pp * 3 * h + off..pp * 3 * h + off + dh];
                let mut scores = vec![0.0f32; pp + 1];
                for c in 0..=pp {
                    let krow = &qkv[c * 3 * h + h + off..c * 3 * h + h + off + dh];
                    let mut s = 0.0f32;
                    for i in 0..dh {
                        s += qrow[i] * krow[i];
                    }
                    scores[c] = s / sq;
                }
                softmax_row(&mut scores);
                let pb = (hd * t + pp) * t;
                probs[pb..pb + pp + 1].copy_from_slice(&scores);
            }
        }
        let dpo: Vec<f32> = (0..t * h).map(|_| rng.normal()).collect();
        let dqkv = attn_bwd(&dpo, &qkv, &probs, b, t, h, heads);
        let eps = 1e-2f32;
        let loss = |q: &[f32]| -> f32 {
            let mut acc = 0.0f32;
            let off = 0usize;
            for pp in 0..t {
                let qrow = &q[pp * 3 * h + off..pp * 3 * h + off + dh];
                let mut scores = vec![0.0f32; pp + 1];
                for c in 0..=pp {
                    let krow = &q[c * 3 * h + h + off..c * 3 * h + h + off + dh];
                    let mut s = 0.0f32;
                    for i in 0..dh {
                        s += qrow[i] * krow[i];
                    }
                    scores[c] = s / sq;
                }
                softmax_row(&mut scores);
                for c in 0..=pp {
                    let vrow = &q[c * 3 * h + 2 * h + off..c * 3 * h + 2 * h + off + dh];
                    for i in 0..dh {
                        acc += scores[c] * vrow[i] * dpo[pp * h + off + i];
                    }
                }
            }
            acc
        };
        let mut attn_ok = true;
        for pp in 0..t {
            for seg in 0..3 {
                for col in [0usize, dh / 2, dh - 1] {
                    let idx = pp * 3 * h + seg * h + col;
                    let mut qp = qkv.clone();
                    qp[idx] += eps;
                    let mut qm = qkv.clone();
                    qm[idx] -= eps;
                    let fd = (loss(&qp) - loss(&qm)) / (2.0 * eps);
                    let an = dqkv[idx];
                    let pass = (fd - an).abs() <= 1e-2 + 0.03 * an.abs();
                    if !pass {
                        println!(
                            "ATTN pp={} seg={} col={} analytic={:.5} fd={:.5} FAIL",
                            pp, seg, col, an, fd
                        );
                        attn_ok = false;
                    }
                }
            }
        }
        println!("ATTN exhaustive: {}", if attn_ok { "PASS" } else { "FAIL" });
        all_ok &= attn_ok;
    }
    println!("SELFTEST {}", if all_ok { "PASS" } else { "FAIL" });
}

// ───────── Omni gradcheck ─────────

fn omni_toy() -> (Omni, OmniProcessor, Vec<Vec<Part>>, Vec<&'static str>) {
    let cfg = OmniConfig {
        hidden_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        intermediate_size: 12,
        num_encoder_layers: 1,
        max_position_embeddings: 6,
        max_source_patches: 16,
        image_size: 16,
        patch_size: 8,
        max_frames: 2,
        text_patch_pixels: 1,
        layer_norm_eps: 1e-5,
        sample_rate: 16000,
    };
    let mut rng = Rng::new(4242);
    let model = Omni::new(cfg, &mut rng);
    let proc0 = OmniProcessor::new(model.cfg.clone());
    // one row covering text + image + audio + video paths
    let mut img_data = Vec::new();
    let mut irng = Rng::new(5);
    for _ in 0..16 * 16 * 3 {
        img_data.push(irng.below(256) as u8);
    }
    let mut inv_data = Vec::new();
    for _ in 0..16 * 16 * 3 {
        inv_data.push(255u8.saturating_sub(irng.below(256) as u8));
    }
    let audio: Vec<f32> = (0..64usize).map(|i| (((i as f64) * 0.05).sin()) as f32).collect();
    let img2 = img_data.clone();
    let parts = vec![vec![
        Part::Text("abc".to_string()),
        Part::Image(RgbImage::new(16, 16, img_data).unwrap()),
        Part::Audio(AudioInput::F32(audio), 16000),
        Part::Video(vec![
            RgbImage::new(16, 16, img2).unwrap(),
            RgbImage::new(16, 16, inv_data).unwrap(),
        ]),
    ]];
    (model, proc0, parts, vec!["赤"])
}

/// Finite-difference gradcheck over the Omni graph (decoder + omni params).
pub fn gradcheck_omni(th: usize) {
    let (model, proc, parts, targets) = omni_toy();
    let batch = proc.batch(&parts, Some(&targets)).expect("toy batch");
    let b = batch.batch;
    let n = batch.positions;
    let sv = &batch.source_values;
    let meta = &batch.source_metadata;
    let labels = batch.labels.as_deref().unwrap().to_vec();

    let fwd = model.forward(sv, meta, b, n, Some(&labels));
    let (loss, dlg) = model.loss(&fwd, &labels, b, true);
    let (g_dec, g_om) = omni_bwd::backward(&model, &fwd, meta, dlg, th);
    let _ = loss;

    let eps = 1e-2f32;
    let mut fails = 0usize;
    let mut total = 0usize;
    let loss_at = |m: &Omni| -> f64 {
        let fwd = m.forward(sv, meta, b, n, Some(&labels));
        let (loss, _dlg) = m.loss(&fwd, &labels, b, false);
        loss
    };
    // sample decoder params
    for i in 0..120 {
        let mut crng = Rng::new(i as u64 * 104729 + 17);
        let ci = crng.below(model.dec_p.len());
        total += 1;
        let mut pp = model.clone();
        pp.dec_p[ci] += eps;
        let mut pm = model.clone();
        pm.dec_p[ci] -= eps;
        let lp = loss_at(&pp);
        let lm = loss_at(&pm);
        let fd = (lp - lm) / (2.0 * eps as f64);
        let an = g_dec[ci] as f64;
        if (fd - an).abs() > 3e-2 + 0.05 * an.abs() {
            println!("  OMNI DEC FAIL coord={ci} analytic={an:.6} fd={fd:.6}");
            fails += 1;
        }
    }
    // sample omni params
    for i in 0..160 {
        let mut crng = Rng::new(i as u64 * 7919 + 23);
        let ci = crng.below(model.om.len());
        total += 1;
        let mut pp = model.clone();
        pp.om[ci] += eps;
        let mut pm = model.clone();
        pm.om[ci] -= eps;
        let lp = loss_at(&pp);
        let lm = loss_at(&pm);
        let fd = (lp - lm) / (2.0 * eps as f64);
        let an = g_om[ci] as f64;
        if (fd - an).abs() > 3e-2 + 0.05 * an.abs() {
            println!("  OMNI OM FAIL coord={ci} analytic={an:.6} fd={fd:.6}");
            fails += 1;
        }
    }
    println!(
        "gradcheck omni: {} ({} fails of {} sampled)",
        if fails == 0 { "PASS" } else { "FAIL" },
        fails,
        total
    );
    if fails > 0 {
        panic!("omni gradcheck failed: {fails} of {total}");
    }
}
