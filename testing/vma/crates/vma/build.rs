fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS")
        .is_ok_and(|v| v.split(",").any(|v| v == "linux")) {
        println!("cargo:rustc-link-arg-bins=-Wl,-z,nostart-stop-gc");
    }
}
