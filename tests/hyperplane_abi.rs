//! Runs tests/c/hyperplane_abi.c, the lambda integration of the C ABI, with
//! an rgflux library.

#![cfg(feature = "capi")]

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/rgflux.rs"
));

#[test]
fn hyperplane_c_abi() {
    run_with_rgflux("hyperplane_abi", "RGSADDLE_HYPERPLANE_ABI_OK");
}
