//! pixel-omni-rs: zero-dependency Rust port of Summer110622/PixelOmni
//! (MIT, pin 1225dbc46c7eac3d90ff350068cb09e8925e528c) — UTF-8 text generated
//! from any combination of text, images, audio and video without a tokenizer.
//!
//! The base kernels, GEMMs, RNG and AdamW are carried over from the same
//! author's `pixel-rs` port of Summer110622/Pixel (pin 9c9b829, also MIT);
//! the Omni layers (bidirectional source encoder, cross-attention, text
//! patch packing, media paths, 257-way channel+EOS scores, UTF-8-transition
//! masked decoding) are new, following `pixel_omni/omni.py` faithfully.
//!
//! Quality gate: reproduce upstream's task behaviour (the synthetic eval:
//! exact string matches per modality), NOT bit parity — the port uses its
//! own init RNG and reduction order, same as pixel-rs.

pub mod bench;
pub mod check;
pub mod bpe_seq;
pub mod checkpoint;
pub mod data;
pub mod encoding;
pub mod gemm;
pub mod kernels;
pub mod media;
pub mod model;
pub mod omni;
pub mod omni_bwd;
pub mod processor;
pub mod shard;
pub mod train;
pub mod utf8;

#[cfg(feature = "metal")]
pub mod metal;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// phase timers (report-only, PIXEL_PHASES=1 prints the split at the TOTAL line)
pub static PH_FWD: AtomicU64 = AtomicU64::new(0);
pub static PH_CE: AtomicU64 = AtomicU64::new(0);
pub static PH_BWD: AtomicU64 = AtomicU64::new(0);
pub static PH_ADAMW: AtomicU64 = AtomicU64::new(0);
pub fn ph_add(a: &AtomicU64, t0: Instant) {
    a.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Worker threads for the GEMM batch sharding (THREADS env, default 2 —
/// the upstream benchmark posture).
pub fn threads() -> usize {
    // a batch-shard worker already owns its core: nested GEMMs stay serial
    if shard::in_shard() {
        return 1;
    }
    // read once: this sits on every GEMM call, and env::var allocates + locks
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&t| t >= 1)
            .unwrap_or(2)
    })
}
