//! PIXEL_GEMM=metal arm (`--features pixel_metal`): GEMMs through
//! MPSMatrixMultiplication via the ObjC shim in `riir-poc/objc/pixel_metal_gemm.m`.

unsafe extern "C" {
    fn pxm_sgemm(
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        c: *mut f32,
    ) -> i32;
}

/// C[m,n] = op(A)·op(B), row-major, overwriting C. Panics when the box has
/// no Metal device (the arm was requested explicitly, so a silent CPU
/// fallback would mislabel the measurement).
#[expect(clippy::too_many_arguments, reason = "mirrors the sgemm call shape")]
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
    assert!((ar - 1) * lda + ac <= a.len() && (br - 1) * ldb + bc <= b.len());
    let ok = unsafe {
        pxm_sgemm(
            ta as i32,
            tb as i32,
            m as i32,
            n as i32,
            k as i32,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            c.as_mut_ptr(),
        )
    };
    assert_eq!(ok, 1, "PIXEL_GEMM=metal: no Metal/MPS device on this box");
}
