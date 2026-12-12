//! Builds the opt-in Metal GEMM shim (`--features metal`, macOS only).
//! Without the feature this is a no-op and the crate stays zero-dependency.

fn main() {
    println!("cargo:rerun-if-changed=objc/metal_gemm.m");
    if std::env::var_os("CARGO_FEATURE_METAL").is_none() {
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        panic!("feature `metal` is macOS-only");
    }
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let obj = format!("{out}/metal_gemm.o");
    let lib = format!("{out}/libpixel_metal.a");
    let run = |args: &[&str]| {
        let st = std::process::Command::new("xcrun")
            .args(args)
            .status()
            .expect("xcrun");
        assert!(st.success(), "xcrun {args:?} failed ({st})");
    };
    run(&[
        "clang",
        "-c",
        "-O2",
        "-fobjc-arc",
        "objc/metal_gemm.m",
        "-o",
        &obj,
    ]);
    run(&["ar", "rcs", &lib, &obj]);
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=pixel_metal");
    for fw in ["Foundation", "Metal", "MetalPerformanceShaders"] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
