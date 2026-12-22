//! Runs tests/c/pafi_ohtst_abi.c, the PAFI and OH-TST sessions of the C ABI,
//! with an rgflux library.

#![cfg(feature = "capi")]

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/rgflux.rs"
));

#[test]
fn pafi_and_ohtst_c_abi() {
    run_with_rgflux("pafi_ohtst_abi", "RGSADDLE_PAFI_OHTST_ABI_OK");
}
