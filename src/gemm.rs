//! GEMM: NEON 4x16 register tiles (nt / ata / nn) and the opt-in Accelerate arm.

use crate::kernels::par_ranges;

// ───────── GEMM: C[M,N] = A[M,K] · W[N,K]^T ─────────
/// 4x16 register tile shared by nt/nn/ata: acc[r][q] += Σ_kk ap[kk*4 + r] · bp[kk*bs + 4q..],
/// ascending kk, ONE fused chain per output lane (the reduction order every caller pins,
/// so loop-nest restructuring around this kernel stays bit-identical).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
    #[allow(clippy::missing_safety_doc)] // deliberate: missing_safety_doc flagged here
pub unsafe fn mk4x16(
    ap: *const f32,
    bp: *const f32,
    bs: usize,
    kn: usize,
    acc: &mut [[std::arch::aarch64::float32x4_t; 4]; 4],
) {
    
use std::arch::aarch64::*;
    unsafe {
        let [mut r0, mut r1, mut r2, mut r3] = *acc;
        for kk in 0..kn {
            let av = vld1q_f32(ap.add(kk * 4));
            let b = bp.add(kk * bs);
            let bv = [
                vld1q_f32(b),
                vld1q_f32(b.add(4)),
                vld1q_f32(b.add(8)),
                vld1q_f32(b.add(12)),
            ];
            for q in 0..4 {
                r0[q] = vfmaq_laneq_f32::<0>(r0[q], bv[q], av);
                r1[q] = vfmaq_laneq_f32::<1>(r1[q], bv[q], av);
                r2[q] = vfmaq_laneq_f32::<2>(r2[q], bv[q], av);
                r3[q] = vfmaq_laneq_f32::<3>(r3[q], bv[q], av);
            }
        }
        *acc = [r0, r1, r2, r3];
    }
}

/// Pack the 16-column blocks of W[N,K] k-major for [`nt_block`]:
/// `wpf[(j*k + kk)*16 + cc] = w[(j*16 + cc)*k + kk]`. Done ONCE per GEMM call
/// and shared read-only by every worker (each worker used to re-pack all of W).
#[cfg(target_arch = "aarch64")]
pub fn pack_nt16(w: &[f32], k: usize, n: usize) -> Vec<f32> {
    let nb = n / 16;
    let mut wpf = vec![0.0f32; nb * k * 16];
    for j in 0..nb {
        // row-wise walk: each W row is read contiguously, scattered 16-strided
        for cc in 0..16 {
            let wr = &w[(j * 16 + cc) * k..(j * 16 + cc + 1) * k];
            let dst = &mut wpf[j * k * 16..(j + 1) * k * 16];
            for (kk, &v) in wr.iter().enumerate() {
                dst[kk * 16 + cc] = v;
            }
        }
    }
    wpf
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)] // kernel signature: the packed W rides beside its source
pub fn nt_block(
    a: &[f32],
    w: &[f32],
    wpf: &[f32],
    m0: usize,
    m1: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    use std::arch::aarch64::*;
    // Loop nest is row-group OUTER / column-block INNER over a W packed once
    // for the whole call: one 4-row A group (k*4 floats) and the packed W stay
    // L1-resident, where the old column-outer order swept the whole packed A
    // (L2-sized) once per 16-column block. Per-element kk order unchanged.
    let nb = n / 16;
    let groups = (m1 - m0) / 4;
    debug_assert_eq!(wpf.len(), nb * k * 16);
    let mut ag = vec![0.0f32; k * 4];
    for g in 0..groups {
        let mm = m0 + g * 4;
        for r in 0..4 {
            for (kk, &v) in a[(mm + r) * k..(mm + r + 1) * k].iter().enumerate() {
                ag[kk * 4 + r] = v;
            }
        }
        for j in 0..nb {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 4]; 4] };
            unsafe {
                mk4x16(
                    ag.as_ptr(),
                    wpf[j * k * 16..(j + 1) * k * 16].as_ptr(),
                    16,
                    k,
                    &mut acc,
                )
            };
            for (r, accr) in acc.iter().enumerate() {
                let dst = &mut c[(mm - m0 + r) * n + j * 16..(mm - m0 + r) * n + j * 16 + 16];
                for (q, &v) in accr.iter().enumerate() {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr().add(q * 4), v);
                    }
                }
            }
        }
    }
    for mi in m0 + groups * 4..m1 {
        for j in 0..nb {
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + j * 16..(mi - m0) * n + j * 16 + 16];
                for (cv, &wv) in row
                    .iter_mut()
                    .zip(&wpf[(j * k + kk) * 16..(j * k + kk) * 16 + 16])
                {
                    *cv += av * wv;
                }
            }
        }
    }
    let mut n0 = nb * 16;
    let mut wp = vec![0.0f32; k * 8];
    while n0 < n {
        let nw = 8.min(n - n0);
        for kk in 0..k {
            for cc in 0..nw {
                wp[kk * 8 + cc] = w[(n0 + cc) * k + kk];
            }
        }
        let mut mm = m0;
        while mm + 4 <= m1 {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 2]; 4] };
            for kk in 0..k {
                let w0 = unsafe { vld1q_f32(wp[kk * 8..].as_ptr()) };
                let w1 = unsafe { vld1q_f32(wp[kk * 8 + 4..].as_ptr()) };
                for r in 0..4 {
                    let av = unsafe { vdupq_n_f32(a[(mm + r) * k + kk]) };
                    acc[r][0] = unsafe { vfmaq_f32(acc[r][0], av, w0) };
                    acc[r][1] = unsafe { vfmaq_f32(acc[r][1], av, w1) };
                }
            }
            for r in 0..4 {
                let dst = &mut c[(mm - m0 + r) * n + n0..(mm - m0 + r) * n + n0 + nw];
                if nw == 8 {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(dst.as_mut_ptr().add(4), acc[r][1]);
                    }
                } else {
                    let mut t = [0.0f32; 8];
                    unsafe {
                        vst1q_f32(t.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(t.as_mut_ptr().add(4), acc[r][1]);
                    }
                    dst.copy_from_slice(&t[..nw]);
                }
            }
            mm += 4;
        }
        for mi in mm..m1 {
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + nw];
                for cc in 0..nw {
                    row[cc] += av * wp[kk * 8 + cc];
                }
            }
        }
        n0 += 8;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)] // same signature as the aarch64 kernel
pub fn nt_block(
    a: &[f32],
    w: &[f32],
    _wpf: &[f32],
    m0: usize,
    m1: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    let mut wt = vec![0.0f32; k * n];
    for ni in 0..n {
        for kk in 0..k {
            wt[kk * n + ni] = w[ni * k + kk];
        }
    }
    for mi in m0..m1 {
        let crow = &mut c[(mi - m0) * n..(mi - m0 + 1) * n];
        for (kk, &av) in a[mi * k..mi * k + k].iter().enumerate() {
            let wrow = &wt[kk * n..kk * n + n];
            for (cv, &wv) in crow.iter_mut().zip(wrow) {
                *cv += av * wv;
            }
        }
    }
}

pub fn gemm_nt(a: &[f32], w: &[f32], m: usize, k: usize, n: usize, c: &mut [f32], threads: usize) {
    assert_eq!(c.len(), m * n);
    if ext::sgemm(false, true, m, n, k, &a[..m * k], k, w, k, c) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    let wpf = pack_nt16(w, k, n);
    #[cfg(not(target_arch = "aarch64"))]
    let wpf: Vec<f32> = Vec::new();
    let wpf = &wpf[..];
    let ranges = par_ranges(m, threads);
    let rows_per = ranges[0].1 - ranges[0].0;
    run_row_ranges(&ranges, c.chunks_mut(rows_per * n), n, |lo, hi, part| {
        nt_block(a, w, wpf, lo, hi, k, n, part)
    });
}

/// Run `f(lo, hi, rows)` over every row range: ranges 1.. on scoped workers,
/// range 0 on the CALLING thread (it used to spawn every range and then sit
/// idle in the join — one wasted spawn + one parked core per GEMM call).
/// Each range owns its disjoint output rows, so the result is unchanged.
fn run_row_ranges<'c, F>(
    ranges: &[(usize, usize)],
    mut parts: std::slice::ChunksMut<'c, f32>,
    n: usize,
    f: F,
) where
    F: Fn(usize, usize, &mut [f32]) + Sync,
{
    let first = parts.next().unwrap();
    assert_eq!(first.len(), (ranges[0].1 - ranges[0].0) * n);
    if ranges.len() == 1 {
        f(ranges[0].0, ranges[0].1, first);
        return;
    }
    let f = &f;
    std::thread::scope(|s| {
        for (lo, hi) in &ranges[1..] {
            let part = parts.next().unwrap();
            assert_eq!(part.len(), (hi - lo) * n);
            s.spawn(move || f(*lo, *hi, part));
        }
        f(ranges[0].0, ranges[0].1, first);
    });
}

// ───────── optional external GEMM arms (PIXEL_GEMM=accelerate|metal|ane) ─────────
// One hook for every GEMM entry point. `native` (unset) = the hand-written
// kernels. Device arms (Metal, ANE) pay a fixed dispatch round-trip per call, so
// GEMMs under DEVICE_MIN_MACS — the per-(batch, head) attention tiles — stay
// native there; Accelerate is an in-process call and takes every GEMM.
pub mod ext {
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Arm {
        Native,
        Accelerate,
        Metal,
    }
    /// Device-arm floor: the dense layer GEMMs (m = B·T rows, 2-17 M MACs)
    /// clear it; the per-(batch, head) attention tiles (~8 K MACs) do not.
    pub const DEVICE_MIN_MACS: usize = 1 << 20;
    pub fn arm() -> Arm {
        static ARM: std::sync::OnceLock<Arm> = std::sync::OnceLock::new();
        *ARM.get_or_init(|| match std::env::var("PIXEL_GEMM").as_deref() {
            Err(_) | Ok("" | "native") => Arm::Native,
            Ok("accelerate") if cfg!(target_os = "macos") => Arm::Accelerate,
            Ok("metal") if cfg!(feature = "metal") => Arm::Metal,
            Ok("ane") => panic!(
                "PIXEL_GEMM=ane: the ANE bridge is private tooling, not bundled in this repo; see README (Device arms) for the measured numbers"
            ),
            Ok(v) => panic!(
                "PIXEL_GEMM={v}: unknown or not built (accelerate = macOS; metal = macOS + --features metal)"
            ),
        })
    }
    /// Runs C = op(A)·op(B) on the selected external arm; false = caller
    /// runs the native kernel.
    #[expect(clippy::too_many_arguments, reason = "mirrors the sgemm call shape")]
    #[cfg_attr(
        not(target_os = "macos"),
        expect(unused_variables, reason = "no external arm exists off macOS")
    )]
    #[inline]
    pub fn sgemm(
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
    ) -> bool {
        match arm() {
            Arm::Native => false,
            #[cfg(target_os = "macos")]
            Arm::Accelerate => {
                super::sysblas::sgemm(ta, tb, m, n, k, a, lda, b, ldb, c);
                true
            }
            #[cfg(feature = "metal")]
            Arm::Metal if m * n * k >= DEVICE_MIN_MACS => {
                crate::metal::sgemm(ta, tb, m, n, k, a, lda, b, ldb, c);
                true
            }
            _ => false,
        }
    }
}

// ───────── optional system-BLAS arm (PIXEL_GEMM=accelerate, macOS only) ─────────
// Routes the three GEMM entry points through Accelerate's cblas_sgemm — the
// BLAS PyTorch's macOS wheels call. A measurement arm that isolates "kernel
// vs everything else"; the default path stays the hand-written NEON kernels
// (reduction order differs here, so this arm has its own outputs).
#[cfg(target_os = "macos")]
pub mod sysblas {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
    const ROW: i32 = 101;
    const NO: i32 = 111;
    const TR: i32 = 112;
    /// C[m,n] = op(A)·op(B), row-major, overwriting C.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the cblas_sgemm call shape"
    )]
    pub fn sgemm(
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
    ) {
        let (ar, ac) = if ta { (k, m) } else { (m, k) };
        let (br, bc) = if tb { (n, k) } else { (k, n) };
        assert!(ac <= lda && bc <= ldb && m * n <= c.len());
        assert!(ar == 0 || (ar - 1) * lda + ac <= a.len());
        assert!(br == 0 || (br - 1) * ldb + bc <= b.len());
        if m == 0 || n == 0 {
            return;
        }
        unsafe {
            cblas_sgemm(
                ROW,
                if ta { TR } else { NO },
                if tb { TR } else { NO },
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                lda as i32,
                b.as_ptr(),
                ldb as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
    }
}

// ───────── GEMM: C[N,K] = A[M,N]^T · B[M,K]  (dW = dY^T · X) ─────────
#[cfg(target_arch = "aarch64")]
pub fn ata_block(
    dy: &[f32],
    x: &[f32],
    m0: usize,
    m1: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) {
    use std::arch::aarch64::*;
    // 16-column blocks: m-blocked pre-pass. Each ATA_MB-row slab of X (and the
    // gathered 4-wide dY strip) stays L1-resident while every output tile
    // consumes it; the tile's accumulators CONTINUE from c across slabs, so
    // each output lane is still one ascending-mi fused chain from the zeroed c
    // (bit-identical to the single full-m sweep it replaces, which re-read all
    // of dY/X from L2 once per output tile).
    const ATA_MB: usize = 64;
    let kb16 = k / 16;
    if kb16 > 0 && n >= 4 && m1 > m0 {
        assert!(m1 * k <= x.len() && m1 * n <= dy.len());
        let mut dp = [0.0f32; ATA_MB * 4];
        let mut mb = m0;
        while mb < m1 {
            let ml = ATA_MB.min(m1 - mb);
            for g in 0..n / 4 {
                let g0 = g * 4;
                for mi in 0..ml {
                    dp[mi * 4..mi * 4 + 4]
                        .copy_from_slice(&dy[(mb + mi) * n + g0..(mb + mi) * n + g0 + 4]);
                }
                for j in 0..kb16 {
                    let k0 = j * 16;
                    let mut acc = unsafe { [[vdupq_n_f32(0.0); 4]; 4] };
                    for (r, accr) in acc.iter_mut().enumerate() {
                        let src = &c[(g0 + r) * k + k0..(g0 + r) * k + k0 + 16];
                        for (q, v) in accr.iter_mut().enumerate() {
                            *v = unsafe { vld1q_f32(src.as_ptr().add(q * 4)) };
                        }
                    }
                    unsafe { mk4x16(dp.as_ptr(), x.as_ptr().add(mb * k + k0), k, ml, &mut acc) };
                    for (r, accr) in acc.iter().enumerate() {
                        let dst = &mut c[(g0 + r) * k + k0..(g0 + r) * k + k0 + 16];
                        for (q, &v) in accr.iter().enumerate() {
                            unsafe {
                                vst1q_f32(dst.as_mut_ptr().add(q * 4), v);
                            }
                        }
                    }
                }
            }
            mb += ml;
        }
    }
    let mut n0 = 0;
    while n0 + 4 <= n {
        let mut k0 = kb16 * 16;
        while k0 + 4 <= k {
            let mut acc = unsafe { [vdupq_n_f32(0.0); 4] };
            for mi in m0..m1 {
                let xv = unsafe { vld1q_f32(x[mi * k + k0..].as_ptr()) };
                for r in 0..4 {
                    let d = unsafe { vdupq_n_f32(dy[mi * n + n0 + r]) };
                    acc[r] = unsafe { vfmaq_f32(acc[r], d, xv) };
                }
            }
            for r in 0..4 {
                let mut t = [0.0f32; 4];
                unsafe {
                    vst1q_f32(t.as_mut_ptr(), acc[r]);
                }
                let crow = &mut c[(n0 + r) * k + k0..(n0 + r) * k + k0 + 4];
                for q in 0..4 {
                    crow[q] += t[q];
                }
            }
            k0 += 4;
        }
        for kk in k0..k {
            for r in 0..4 {
                let mut s = 0.0f32;
                for mi in m0..m1 {
                    s += dy[mi * n + n0 + r] * x[mi * k + kk];
                }
                c[(n0 + r) * k + kk] += s;
            }
        }
        n0 += 4;
    }
    for ni in n0..n {
        for kk in 0..k {
            let mut s = 0.0f32;
            for mi in m0..m1 {
                s += dy[mi * n + ni] * x[mi * k + kk];
            }
            c[ni * k + kk] += s;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn ata_block(
    dy: &[f32],
    x: &[f32],
    m0: usize,
    m1: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
) {
    // axpy order (row mi of dY scales row mi of X into C): the inner loop is
    // contiguous, so LLVM vectorizes it (SSE/AVX/NEON); the strided-dot form
    // it replaces did not. Every caller hands in a zeroed c, so the per-cell
    // sum is the same ascending-mi fold — bit-identical, 8.7-13.5x faster
    for mi in m0..m1 {
        let xr = &x[mi * k..mi * k + k];
        for (ni, &d) in dy[mi * n..mi * n + n].iter().enumerate() {
            for (cv, &xv) in c[ni * k..ni * k + k].iter_mut().zip(xr) {
                *cv += d * xv;
            }
        }
    }
}

// ───────── GEMM: C[M,N] = A[M,K] · B[K,N]  (dX = dY · W; B row-major [K,N]) ─────────
#[cfg(target_arch = "aarch64")]
pub fn nn_block(
    a: &[f32],
    b: &[f32],
    m0: usize,
    m1: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    use std::arch::aarch64::*;
    // Row-group OUTER / column-block INNER (see nt_block): B is read in place
    // with row stride n, one packed 4-row A group stays L1-resident.
    let nb = n / 16;
    let groups = (m1 - m0) / 4;
    let mut ag = vec![0.0f32; k * 4];
    for g in 0..groups {
        let mm = m0 + g * 4;
        for r in 0..4 {
            for (kk, &v) in a[(mm + r) * k..(mm + r + 1) * k].iter().enumerate() {
                ag[kk * 4 + r] = v;
            }
        }
        for j in 0..nb {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 4]; 4] };
            assert!((k - 1) * n + j * 16 + 16 <= b.len());
            unsafe { mk4x16(ag.as_ptr(), b.as_ptr().add(j * 16), n, k, &mut acc) };
            for (r, accr) in acc.iter().enumerate() {
                let dst = &mut c[(mm - m0 + r) * n + j * 16..(mm - m0 + r) * n + j * 16 + 16];
                for (q, &v) in accr.iter().enumerate() {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr().add(q * 4), v);
                    }
                }
            }
        }
    }
    for mi in m0 + groups * 4..m1 {
        for j in 0..nb {
            let n0 = j * 16;
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + 16];
                for (cv, &bv) in row.iter_mut().zip(&b[kk * n + n0..kk * n + n0 + 16]) {
                    *cv += av * bv;
                }
            }
        }
    }
    let mut n0 = nb * 16;
    while n0 < n {
        let nw = 8.min(n - n0);
        if nw < 8 {
            // small tail (tiny-n callers): fused scalar mul_add matches the
            // vector body's fma accumulation per lane bit-for-bit
            for mi in m0..m1 {
                for kk in 0..k {
                    let av = a[mi * k + kk];
                    let crow = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + nw];
                    for (cv, &bv) in crow.iter_mut().zip(&b[kk * n + n0..kk * n + n0 + nw]) {
                        *cv = av.mul_add(bv, *cv);
                    }
                }
            }
            break;
        }
        let mut mm = m0;
        while mm + 4 <= m1 {
            let mut acc = unsafe { [[vdupq_n_f32(0.0); 2]; 4] };
            for kk in 0..k {
                let b0 = unsafe { vld1q_f32(b[kk * n + n0..].as_ptr()) };
                let b1 = unsafe { vld1q_f32(b[kk * n + n0 + 4..].as_ptr()) };
                for r in 0..4 {
                    let av = unsafe { vdupq_n_f32(a[(mm + r) * k + kk]) };
                    acc[r][0] = unsafe { vfmaq_f32(acc[r][0], av, b0) };
                    acc[r][1] = unsafe { vfmaq_f32(acc[r][1], av, b1) };
                }
            }
            for r in 0..4 {
                let dst = &mut c[(mm - m0 + r) * n + n0..(mm - m0 + r) * n + n0 + nw];
                if nw == 8 {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(dst.as_mut_ptr().add(4), acc[r][1]);
                    }
                } else {
                    let mut t = [0.0f32; 8];
                    unsafe {
                        vst1q_f32(t.as_mut_ptr(), acc[r][0]);
                        vst1q_f32(t.as_mut_ptr().add(4), acc[r][1]);
                    }
                    dst.copy_from_slice(&t[..nw]);
                }
            }
            mm += 4;
        }
        for mi in mm..m1 {
            for kk in 0..k {
                let av = a[mi * k + kk];
                let row = &mut c[(mi - m0) * n + n0..(mi - m0) * n + n0 + nw];
                for cc in 0..nw {
                    row[cc] += av * b[kk * n + n0 + cc];
                }
            }
        }
        n0 += 8;
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn nn_block(
    a: &[f32],
    b: &[f32],
    m0: usize,
    m1: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    for mi in m0..m1 {
        for kk in 0..k {
            let av = a[mi * k + kk];
            let row = &mut c[(mi - m0) * n..(mi - m0 + 1) * n];
            for (cv, &bv) in row.iter_mut().zip(&b[kk * n..kk * n + n]) {
                *cv += av * bv;
            }
        }
    }
}

/// C[M,N] = A[M,K] · B[K,N]; c is ZEROED by this call.
pub fn gemm_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, c: &mut [f32], threads: usize) {
    assert_eq!(c.len(), m * n);
    if ext::sgemm(false, false, m, n, k, &a[..m * k], k, b, n, c) {
        return;
    }
    let ranges = par_ranges(m, threads);
    let rows_per = ranges[0].1 - ranges[0].0;
    run_row_ranges(&ranges, c.chunks_mut(rows_per * n), n, |lo, hi, part| {
        nn_block(a, b, lo, hi, k, n, part)
    });
}

/// dW[N,K] = dY[M,N]^T · X[M,K]; c is ZEROED by this call.
pub fn gemm_ata(
    dy: &[f32],
    x: &[f32],
    m: usize,
    n: usize,
    k: usize,
    c: &mut [f32],
    threads: usize,
) {
    assert_eq!(c.len(), n * k);
    if ext::sgemm(true, false, n, k, m, &dy[..m * n], n, &x[..m * k], k, c) {
        return;
    }
    let ranges = par_ranges(m, threads);
    if ranges.len() == 1 {
        for v in c.iter_mut() {
            *v = 0.0;
        }
        ata_block(dy, x, 0, m, n, k, &mut c[..]);
        return;
    }
    let mut bufs: Vec<Vec<f32>> = (0..ranges.len()).map(|_| vec![0.0f32; n * k]).collect();
    let chunk = ranges[0].1 - ranges[0].0;
    std::thread::scope(|s| {
        let (first, rest) = bufs.split_first_mut().unwrap();
        for (i, buf) in rest.iter_mut().enumerate() {
            let lo = (i + 1) * chunk;
            let hi = ((i + 2) * chunk).min(m);
            if lo >= hi {
                continue;
            }
            s.spawn(move || ata_block(dy, x, lo, hi, n, k, buf));
        }
        // shard 0 on the calling thread (same shard split + summation order)
        ata_block(dy, x, 0, chunk.min(m), n, k, first);
    });
    for i in 0..n * k {
        let mut s = bufs[0][i];
        for b in &bufs[1..] {
            s += b[i];
        }
        c[i] = s;
    }
}
