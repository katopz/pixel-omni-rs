//! CLI — see `cargo run -- --help`. The library holds the port; this binary
//! drives the demo, training, generation, the throughput benchmark and the
//! verification lanes (gradcheck / selftest).

fn main() {
    pixel_omni_rs::train::cli_main();
}
