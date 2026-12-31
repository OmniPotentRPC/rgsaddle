//! Eigenvalues of `exact_eigh` against known ones, on both sides of the
//! dimension (128) where it passes to faer.

use std::f64::consts::PI;

use ndarray::Array2;
use rgsaddle::exact_eigh;

const SIZES: [usize; 8] = [2, 6, 12, 33, 64, 108, 128, 129];

/// `min(i, j)` with `i` and `j` counted from one. Its entries are integers and
/// its eigenvalues are `1 / (4 sin^2((2k - 1) pi / (4n + 2)))`.
fn min_matrix(n: usize) -> (Array2<f64>, Vec<f64>) {
    let a = Array2::from_shape_fn((n, n), |(i, j)| (i.min(j) + 1) as f64);
    let exact = (1..=n)
        .rev()
        .map(|k| {
            let s = ((2 * k - 1) as f64 * PI / (4 * n + 2) as f64).sin();
            0.25 / (s * s)
        })
        .collect();
    (a, exact)
}

/// Every eigenvalue, residual and overlap within `n eps` of the norm, the
/// backward error of a stable dense solver.
fn check(a: &Array2<f64>, exact: &[f64]) {
    let n = a.nrows();
    let norm = exact.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let unit = n as f64 * f64::EPSILON;
    let (values, vectors) = exact_eigh(a.view()).unwrap();
    for (k, (got, want)) in values.iter().zip(exact).enumerate() {
        let error = (got - want).abs();
        assert!(error <= unit * norm, "n={n} k={k}: {got} against {want}");
    }
    let residual = a.dot(&vectors) - &vectors * &values;
    let overlap = vectors.t().dot(&vectors) - Array2::<f64>::eye(n);
    for (r, o) in residual.iter().zip(&overlap) {
        assert!(r.abs() <= unit * norm, "n={n}: residual {r:e}");
        assert!(o.abs() <= unit, "n={n}: overlap off by {o:e}");
    }
}

#[test]
fn known_spectrum_at_small_sizes() {
    for n in SIZES {
        let (a, exact) = min_matrix(n);
        check(&a, &exact);
    }
}

/// `1 + 2^-47 min(i, j)` has exact entries, and most of its eigenvalues are
/// closer to a neighbour than one rounding error.
#[test]
fn near_equal_eigenvalues() {
    let delta = 2.0_f64.powi(-47);
    for n in SIZES {
        let (a, exact) = min_matrix(n);
        let a = a * delta + Array2::<f64>::eye(n);
        let exact: Vec<f64> = exact.iter().map(|x| 1.0 + delta * x).collect();
        check(&a, &exact);
    }
}

/// A ring of springs: every eigenvalue but one or two comes as an equal pair.
#[test]
fn equal_pairs() {
    for n in SIZES.into_iter().filter(|&n| n > 2) {
        let a = Array2::from_shape_fn((n, n), |(i, j)| match (i + n - j) % n {
            0 => 2.0,
            d if d == 1 || d == n - 1 => -1.0,
            _ => 0.0,
        });
        let mut exact: Vec<f64> = (0..n)
            .map(|k| 4.0 * (PI * k as f64 / n as f64).sin().powi(2))
            .collect();
        exact.sort_by(f64::total_cmp);
        check(&a, &exact);
    }
}

/// Eigenvalues of `16^-(i + j) (1 + 4 delta_ij)`, `i` and `j` from 0 to 7, from
/// mpmath with 60 digits.
const GRADED: [f64; 8] = [
    6.055564934045903e-17,
    1.5631830995873223e-14,
    4.0421612030713896e-12,
    1.0477243193153438e-09,
    2.724732262463034e-07,
    7.120560899058307e-05,
    0.01874910613778622,
    5.000787257865469,
];

/// The small eigenvalues of a graded matrix keep their relative accuracy,
/// with the large entries first, last, or in between. Scaled to a unit
/// diagonal the matrix has condition number 3, which multiplies the rounding
/// error of `n eps`.
#[test]
fn graded_eigenvalues_keep_relative_accuracy() {
    let n = GRADED.len();
    let orders: [[usize; 8]; 3] = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [3, 7, 0, 5, 1, 6, 4, 2],
    ];
    for order in orders {
        let a = Array2::from_shape_fn((n, n), |(i, j)| {
            let weight = if i == j { 5.0 } else { 1.0 };
            weight * 16.0_f64.powi(-((order[i] + order[j]) as i32))
        });
        let (values, _) = exact_eigh(a.view()).unwrap();
        for (got, want) in values.iter().zip(GRADED) {
            let error = (got / want - 1.0).abs();
            assert!(
                error <= 3.0 * n as f64 * f64::EPSILON,
                "{order:?}: {got:e} against {want:e}"
            );
        }
    }
}

/// Two parts that do not couple, with interleaved rows and the same spectrum:
/// each eigenvector is exactly zero on one of them.
#[test]
fn uncoupled_parts_stay_apart() {
    let (half, exact) = min_matrix(20);
    let a = Array2::from_shape_fn((40, 40), |(i, j)| {
        if i % 2 == j % 2 {
            half[(i / 2, j / 2)]
        } else {
            0.0
        }
    });
    let twice: Vec<f64> = exact.iter().flat_map(|&x| [x, x]).collect();
    check(&a, &twice);
    let (_, vectors) = exact_eigh(a.view()).unwrap();
    for vector in vectors.columns() {
        let on = |part: usize| vector.iter().skip(part).step_by(2).any(|x| *x != 0.0);
        assert!(on(0) != on(1), "{vector}");
    }
}

/// FNV-1a over the bits of the eigenvalues and eigenvectors.
fn digest(n: usize) -> u64 {
    let (values, vectors) = exact_eigh(min_matrix(n).0.view()).unwrap();
    values
        .iter()
        .chain(&vectors)
        .flat_map(|x| x.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, byte| {
            (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// Through 128 rows the digits do not depend on the processor. A change of the
/// solver, here or in rgmin, needs a new recording.
#[test]
fn same_digits_on_every_processor() {
    assert_eq!(digest(12), 0x5cd3_3e97_2af5_ec8b);
    assert_eq!(digest(128), 0xdda4_73ae_48ce_62dd);
}
