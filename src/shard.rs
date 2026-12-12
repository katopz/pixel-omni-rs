//! Batch sharding: each worker runs the WHOLE forward (and backward) of a
//! contiguous slice of batch rows, with single-threaded GEMMs inside.
//!
//! Splitting every GEMM across threads (the `par_ranges` path) parallelizes
//! only the matrix multiplies and pays a thread spawn per GEMM call; the
//! attention, softmax, layernorm and gather work between them stays serial.
//! Sharding the batch once per step keeps every core busy for all of it and
//! spawns once. Rows never interact inside the model (per-row layernorm,
//! per-row attention), so a shard's activations equal the unsharded ones up
//! to GEMM row-blocking; the cross-shard parts (the loss normalizer and the
//! gradient sum) are folded in shard order — deterministic for a given
//! THREADS, the same contract the GEMM sharding already had.

use std::cell::Cell;

thread_local! {
    static IN_SHARD: Cell<bool> = const { Cell::new(false) };
}

/// True on a batch-shard worker: [`crate::threads`] then reports 1 so the
/// nested GEMMs do not spawn threads of their own.
pub fn in_shard() -> bool {
    IN_SHARD.with(Cell::get)
}

/// Contiguous batch-row ranges, one per worker (at most `threads`, at most `b`).
pub fn ranges(b: usize, threads: usize) -> Vec<(usize, usize)> {
    let parts = threads.clamp(1, b.max(1));
    let base = b / parts;
    let extra = b % parts;
    let mut out = Vec::with_capacity(parts);
    let mut lo = 0;
    for i in 0..parts {
        let hi = lo + base + usize::from(i < extra);
        out.push((lo, hi));
        lo = hi;
    }
    out
}

/// Run `f(lo, hi)` for every range: ranges 1.. on scoped workers, range 0 on
/// the calling thread; results come back in range order.
pub fn run<T, F>(ranges: &[(usize, usize)], f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize, usize) -> T + Sync,
{
    let guarded = |lo: usize, hi: usize| {
        let prev = IN_SHARD.with(|c| c.replace(true));
        let out = f(lo, hi);
        IN_SHARD.with(|c| c.set(prev));
        out
    };
    if ranges.len() == 1 {
        return vec![f(ranges[0].0, ranges[0].1)];
    }
    let guarded = &guarded;
    std::thread::scope(|s| {
        let handles: Vec<_> = ranges[1..]
            .iter()
            .map(|&(lo, hi)| s.spawn(move || guarded(lo, hi)))
            .collect();
        let mut out = Vec::with_capacity(ranges.len());
        out.push(guarded(ranges[0].0, ranges[0].1));
        for h in handles {
            out.push(h.join().expect("batch shard panicked"));
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_cover_batch_contiguously() {
        assert_eq!(ranges(4, 2), vec![(0, 2), (2, 4)]);
        assert_eq!(ranges(5, 2), vec![(0, 3), (3, 5)]);
        assert_eq!(ranges(1, 4), vec![(0, 1)]);
        assert_eq!(ranges(3, 8), vec![(0, 1), (1, 2), (2, 3)]);
        assert_eq!(ranges(4, 1), vec![(0, 4)]);
    }

    #[test]
    fn run_keeps_order_and_marks_workers() {
        let r = ranges(6, 3);
        let out = run(&r, |lo, hi| (lo, hi, in_shard()));
        assert_eq!(out, vec![(0, 2, true), (2, 4, true), (4, 6, true)]);
        assert!(!in_shard());
    }
}
