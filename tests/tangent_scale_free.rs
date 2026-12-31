//! The scale-free improved tangent against rescaled inputs and against
//! `unit_tangent`.

use ndarray::{Array1, array};
use rgsaddle::SaddleError;
use rgsaddle::stencil::{
    TangentFallback, TangentRule, unit_tangent, unit_tangent_scale_free,
    unit_tangent_scale_free_with,
};

/// Energies of the previous, the centre and the next image.
const CASES: [[f64; 3]; 7] = [
    [-1.0, 0.25, 1.5],  // rising
    [1.5, 0.25, -1.0],  // falling
    [-1.0, 0.5, 0.125], // maximum
    [0.125, 0.5, -1.0], // maximum, other side higher
    [1.0, -0.5, 0.75],  // minimum
    [0.5, 0.5, 1.25],   // one neighbour level with the centre
    [0.25, 1.0, 0.25],  // level neighbours
];

fn segments() -> (Array1<f64>, Array1<f64>) {
    (
        array![0.75, -0.3, 0.1, 1.2, 0.0, -0.45],
        array![0.6, 0.2, -0.35, 0.9, 0.15, -0.1],
    )
}

fn tangent(next: &Array1<f64>, prev: &Array1<f64>, e: [f64; 3]) -> Array1<f64> {
    unit_tangent_scale_free(next.view(), prev.view(), e[1], e[0], e[2]).unwrap()
}

fn gap(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn rescaling_lengths_and_energies_keeps_the_tangent() {
    let (next, prev) = segments();
    let exponents = [-200, -120, -37, 0, 41, 130, 200];
    for e in CASES {
        let base = tangent(&next, &prev, e);
        assert!((base.dot(&base) - 1.0).abs() < 1e-14);
        for l in exponents {
            let sl = rgsafemath_core::ldexp_f64(1.0, l);
            for k in exponents {
                let sk = rgsafemath_core::ldexp_f64(1.0, k);
                let t = tangent(&(&next * sl), &(&prev * sl), e.map(|x| x * sk));
                assert!(gap(&t, &base) <= 1e-15, "{e:?} at 2^{l}, 2^{k}");
            }
        }
    }
}

#[test]
fn ordinary_inputs_agree_with_unit_tangent() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    for i in 0..2000 {
        let dim = 2 + i % 30;
        let next = Array1::from_shape_fn(dim, |_| draw());
        let prev = Array1::from_shape_fn(dim, |_| draw());
        let e = [draw(), draw(), draw()];
        let old = unit_tangent(
            TangentRule::Improved,
            next.view(),
            prev.view(),
            e[1],
            e[0],
            e[2],
        )
        .unwrap();
        assert!(gap(&tangent(&next, &prev, e), &old) <= 1e-14);
    }
}

#[test]
fn small_energy_gaps_keep_the_weighted_direction() {
    let next = array![1.0, 0.0];
    let prev = array![0.0, 1.0];
    let t = tangent(&next, &prev, [-2e-11, 0.0, -1e-11]);
    let expected = array![2.0, 1.0] / 5.0_f64.sqrt();
    assert!(gap(&t, &expected) <= 1e-15);
}

#[test]
fn the_ends_of_the_normal_range_give_a_direction() {
    let next = array![1.0, 0.0];
    let prev = array![0.0, 1.0];
    let base = tangent(&next, &prev, [-1.0, 0.0, -0.5]);
    let big = rgsafemath_core::ldexp_f64(1.0, 1022);
    let tiny = rgsafemath_core::ldexp_f64(1.0, -1000);
    for s in [big, tiny] {
        let t = tangent(&(&next * s), &(&prev * s), [-s, 0.0, -0.5 * s]);
        assert!(gap(&t, &base) <= 1e-15);
    }
    // `energy_prev - energy` overflows to `-inf`.
    // `energy_next - energy` stays at `-f64::MAX`.
    let t = tangent(&next, &prev, [-f64::MAX, f64::MAX, 0.0]);
    let expected = array![2.0, 1.0] / 5.0_f64.sqrt();
    assert!(gap(&t, &expected) <= 1e-15);
}

#[test]
fn cancellation_and_a_plateau_take_the_forward_segment() {
    let next = array![1.0, 0.0];
    let prev = array![-0.5, 0.0];
    for s in [1e-60, 1.0, 1e60] {
        let t = tangent(&(&next * s), &(&prev * s), [-s, 0.0, -2.0 * s]);
        assert_eq!(t, next);
    }
    let side = array![0.0, 2.0];
    assert_eq!(tangent(&next, &side, [0.7, 0.7, 0.7]), next);
    let zero = array![0.0, 0.0];
    assert_eq!(tangent(&zero, &side, [0.0, 1.0, 2.0]), array![0.0, 1.0]);
}

#[test]
fn a_residual_above_rounding_is_kept() {
    let next = array![1.0, 0.0];
    let prev = array![-0.5, 1e-12];
    let t = tangent(&next, &prev, [-1.0, 0.0, -2.0]);
    assert_eq!(t, array![0.0, 1.0]);
}

#[test]
fn zero_segments_and_bad_inputs_are_errors() {
    let zero = array![0.0, 0.0];
    let one = array![1.0];
    let bad = array![f64::NAN, 0.0];
    for e in CASES.iter().chain(&[[1.0, 1.0, 1.0]]) {
        let err = unit_tangent_scale_free(zero.view(), zero.view(), e[1], e[0], e[2]).unwrap_err();
        assert!(matches!(err, SaddleError::Invalid(_)), "{err}");
    }
    let err = unit_tangent_scale_free(zero.view(), one.view(), 0.0, 1.0, 2.0).unwrap_err();
    assert!(matches!(err, SaddleError::Shape(_)), "{err}");
    let err = unit_tangent_scale_free(zero.view(), bad.view(), 0.0, 1.0, 2.0).unwrap_err();
    assert!(matches!(err, SaddleError::NonFinite(_)), "{err}");
    let err = unit_tangent_scale_free(one.view(), one.view(), f64::INFINITY, 1.0, 2.0).unwrap_err();
    assert!(matches!(err, SaddleError::NonFinite(_)), "{err}");
}

#[test]
fn a_lone_segment_keeps_its_own_scale() {
    let tiny = array![1e-300, 0.0];
    let huge = array![0.0, 1e200];
    let forward = array![1.0, 0.0];
    // Rising. The forward segment is the small one.
    let rising = unit_tangent_scale_free(tiny.view(), huge.view(), 0.0, -1.0, 1.0).unwrap();
    assert!(gap(&rising, &forward) <= 1e-15);
    // Falling. The backward segment is the small one.
    let falling = unit_tangent_scale_free(huge.view(), tiny.view(), 0.0, 1.0, -1.0).unwrap();
    assert!(gap(&falling, &forward) <= 1e-15);
    // Three equal energies take that same forward segment.
    let flat = unit_tangent_scale_free(tiny.view(), huge.view(), 1.0, 1.0, 1.0).unwrap();
    assert!(gap(&flat, &forward) <= 1e-15);
}

#[test]
fn a_zero_weight_does_not_flush_the_other_segment() {
    let tiny = array![1e-300, 0.0];
    let huge = array![0.0, 1e200];
    let along_tiny = array![1.0, 0.0];
    // The previous energy equals the centre and the next energy is lower,
    // so the forward weight is zero. The forward segment is the huge one.
    let backward = unit_tangent_scale_free(huge.view(), tiny.view(), 0.0, 0.0, -1.0).unwrap();
    assert!(gap(&backward, &along_tiny) <= 1e-15, "{backward}");
    // The next energy equals the centre and the previous energy is lower,
    // so the backward weight is zero. The backward segment is the huge one.
    let forward = unit_tangent_scale_free(tiny.view(), huge.view(), 0.0, -1.0, 0.0).unwrap();
    assert!(gap(&forward, &along_tiny) <= 1e-15, "{forward}");
}

#[test]
fn the_secant_replaces_a_plateau_and_reports_a_vanished_direction() {
    let next = array![3.0, 0.0];
    let prev = array![0.0, 4.0];
    let secant = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        next.view(),
        prev.view(),
        1.0,
        1.0,
        1.0,
    )
    .unwrap();
    assert!(gap(&secant, &(array![3.0, 4.0] / 5.0)) <= 1e-15);

    let kept = unit_tangent_scale_free(next.view(), prev.view(), 1.0, 1.0, 1.0).unwrap();
    assert_eq!(kept, array![1.0, 0.0]);

    let tiny = array![1e-300, 0.0];
    let huge = array![0.0, 1e200];
    let flat = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        tiny.view(),
        huge.view(),
        1.0,
        1.0,
        1.0,
    )
    .unwrap();
    assert!(gap(&flat, &array![0.0, 1.0]) <= 1e-15);

    let cancelled = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        next.view(),
        array![-3.0, 1e-18].view(),
        2.0,
        2.0,
        2.0,
    )
    .unwrap_err();
    assert!(matches!(cancelled, SaddleError::Invalid(_)), "{cancelled}");
    let above = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        next.view(),
        array![-3.0, 1e-12].view(),
        2.0,
        2.0,
        2.0,
    )
    .unwrap();
    assert!(gap(&above, &array![0.0, 1.0]) <= 1e-12);

    let extremum = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        array![1.0, 0.0].view(),
        array![-0.5, 0.0].view(),
        0.0,
        -1.0,
        -2.0,
    )
    .unwrap_err();
    assert!(matches!(extremum, SaddleError::Invalid(_)), "{extremum}");
    let residual = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        array![1.0, 0.0].view(),
        array![-0.5, 1e-12].view(),
        0.0,
        -1.0,
        -2.0,
    )
    .unwrap();
    assert_eq!(residual, array![0.0, 1.0]);

    let slope = unit_tangent_scale_free_with(
        TangentFallback::Secant,
        array![0.0, 0.0].view(),
        array![0.0, 2.0].view(),
        1.0,
        0.0,
        2.0,
    )
    .unwrap_err();
    assert!(matches!(slope, SaddleError::Invalid(_)), "{slope}");
}

#[test]
fn a_subnormal_blend_is_still_a_unit_vector() {
    let short = rgsafemath_core::ldexp_f64(1.0, -50);
    let long = rgsafemath_core::ldexp_f64(1.0, 1023);
    let next = array![short, 0.0];
    let prev = array![0.0, long];
    let t = tangent(&next, &prev, [-long, 0.0, -short]);
    let ideal = array![1.0, 1.0] / 2.0_f64.sqrt();
    assert!(gap(&t, &ideal) <= 1e-15, "{t}");
    assert!((t.dot(&t) - 1.0).abs() < 1e-14, "{}", t.dot(&t));
}

#[test]
fn the_cancellation_floor_is_near_gamma_of_four() {
    let next = array![1.0, 0.0];
    // `gamma(4)` is about 4.4e-16, so 1e-16 falls back and 2e-15 stays.
    let below = array![-0.5, 1e-16];
    assert_eq!(tangent(&next, &below, [-1.0, 0.0, -2.0]), next);
    let above = array![-0.5, 2e-15];
    assert_eq!(tangent(&next, &above, [-1.0, 0.0, -2.0]), array![0.0, 1.0]);
}

#[test]
fn a_wide_positive_blend_keeps_the_small_term() {
    let next = array![1.0, 0.0];
    let mut prev = Array1::zeros(2);
    prev[1] = rgsafemath_core::ldexp_f64(1.0, -400);
    let t = tangent(&next, &prev, [-1.0, 0.0, -1.0]);
    let ratio = t[1] / t[0];
    let expect = rgsafemath_core::ldexp_f64(1.0, -400);
    assert!((ratio / expect - 1.0).abs() < 1e-9, "ratio {ratio:e}");
}
