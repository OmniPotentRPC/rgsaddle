//! `rgsaddle_energy_weighted_spring_ks` returns the constants of
//! `spring::energy_weighted_constants_from` and refuses bad arguments.
#![cfg(feature = "capi")]

use rgsaddle::capi::rgsaddle_energy_weighted_spring_ks;
use rgsaddle::capi::rgsaddle_energy_weighted_spring_ks_ends;
use rgsaddle::capi::{
    RGSADDLE_INVALID_PARAMETER, RGSADDLE_NON_FINITE, RGSADDLE_OK, RGSADDLE_SHAPE,
};
use rgsaddle::spring::{
    EnergyEnds, EnergyReference, energy_weighted_constants_from,
    energy_weighted_constants_from_ends,
};

#[test]
fn the_c_entry_matches_the_rust_rule_for_both_references() {
    let e = [0.0, 1.0, 3.0, 2.0];
    for (code, reference) in [
        (0, EnergyReference::HigherEndpoint),
        (1, EnergyReference::LowerEndpoint),
    ] {
        let mut ks = [0.0; 3];
        let rc = unsafe {
            rgsaddle_energy_weighted_spring_ks(e.as_ptr(), 4, 1.0, 10.0, code, ks.as_mut_ptr())
        };
        assert_eq!(rc, RGSADDLE_OK);
        let want =
            energy_weighted_constants_from(ndarray::ArrayView1::from(&e[..]), 1.0, 10.0, reference);
        assert_eq!(ks.to_vec(), want);
    }
}

#[test]
fn the_c_entry_refuses_bad_arguments() {
    let e = [0.0, 1.0, 0.0];
    let mut ks = [0.0; 2];
    let call = |n, kmin, kmax, r, ks: &mut [f64]| unsafe {
        rgsaddle_energy_weighted_spring_ks(e.as_ptr(), n, kmin, kmax, r, ks.as_mut_ptr())
    };
    assert_eq!(call(1, 1.0, 2.0, 0, &mut ks), RGSADDLE_SHAPE);
    assert_eq!(call(3, 2.0, 1.0, 0, &mut ks), RGSADDLE_INVALID_PARAMETER);
    assert_eq!(call(3, 0.0, 1.0, 0, &mut ks), RGSADDLE_INVALID_PARAMETER);
    assert_eq!(call(3, 1.0, 2.0, 2, &mut ks), RGSADDLE_INVALID_PARAMETER);
}

#[test]
fn the_c_ends_entry_uses_the_path_pair() {
    let e = [3.0, 5.0, 2.5, 4.0];
    for (code, reference) in [
        (0, EnergyReference::HigherEndpoint),
        (1, EnergyReference::LowerEndpoint),
    ] {
        let mut ks = [0.0; 3];
        let rc = unsafe {
            rgsaddle_energy_weighted_spring_ks_ends(
                e.as_ptr(),
                4,
                0.5,
                8.0,
                code,
                0.0,
                0.5,
                ks.as_mut_ptr(),
            )
        };
        assert_eq!(rc, RGSADDLE_OK);
        let want = energy_weighted_constants_from_ends(
            ndarray::ArrayView1::from(&e[..]),
            0.5,
            8.0,
            reference,
            EnergyEnds::at_path(0.0, 0.5),
        );
        let window =
            energy_weighted_constants_from(ndarray::ArrayView1::from(&e[..]), 0.5, 8.0, reference);
        assert_eq!(ks.to_vec(), want);
        assert_ne!(ks.to_vec(), window);
    }
    let mut ks = [0.0; 3];
    let bad = unsafe {
        rgsaddle_energy_weighted_spring_ks_ends(
            e.as_ptr(),
            4,
            0.5,
            8.0,
            0,
            f64::NAN,
            0.5,
            ks.as_mut_ptr(),
        )
    };
    assert_eq!(bad, RGSADDLE_NON_FINITE);
    let nan_product = unsafe {
        rgsaddle_energy_weighted_spring_ks_ends(
            e.as_ptr(),
            4,
            0.5,
            8.0,
            0,
            0.0,
            f64::NAN,
            ks.as_mut_ptr(),
        )
    };
    assert_eq!(nan_product, RGSADDLE_NON_FINITE);
    let interior = [0.0, f64::NAN, 0.0];
    let mut soft = [1.0; 2];
    let nan_interior = unsafe {
        rgsaddle_energy_weighted_spring_ks_ends(
            interior.as_ptr(),
            3,
            0.5,
            8.0,
            0,
            0.0,
            1.0,
            soft.as_mut_ptr(),
        )
    };
    assert_eq!(nan_interior, RGSADDLE_OK);
    assert_eq!(soft, [0.5, 0.5]);
}
