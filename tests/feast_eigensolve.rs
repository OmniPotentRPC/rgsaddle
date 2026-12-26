//! FEAST contour eigensolver on pencils with an exactly known spectrum.
//!
//! `Q = H / sqrt(n)` for the `n x n` Sylvester-Hadamard `H`, `n` 16 or 64, is
//! orthogonal with dyadic entries. With dyadic eigenvalues every entry of
//! `Q D Q` and of `L (Q D Q) L^T` for a unit bidiagonal `L` with subdiagonal
//! `1/2` is exact in binary64. The stored matrices therefore have exactly the
//! spectrum `D`.

use ndarray::{Array2, ArrayView2};
use rgsaddle::SaddleError;
use rgsaddle::eigensolve::{FeastSpectrum, exact_eigvalsh, feast_symmetric};

const CLUSTER_GAP: f64 = 1.0 / 1_048_576.0;

fn spectrum() -> Vec<f64> {
    vec![
        -3.0,
        -1.0,
        0.25,
        0.5,
        1.0 - CLUSTER_GAP,
        1.0,
        1.0 + CLUSTER_GAP,
        1.75,
        2.0,
        3.0,
        4.0,
        6.0,
        8.0,
        10.0,
        12.0,
        16.0,
    ]
}

fn hadamard_conjugate(d: &[f64]) -> Array2<f64> {
    let n = d.len();
    let scale = (n as f64).sqrt().recip();
    let q = |i: usize, j: usize| {
        if (i & j).count_ones().is_multiple_of(2) {
            scale
        } else {
            -scale
        }
    };
    Array2::from_shape_fn((n, n), |(i, j)| {
        (0..n).map(|k| q(i, k) * d[k] * q(j, k)).sum::<f64>()
    })
}

fn bidiagonal(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| match i.checked_sub(j) {
        Some(0) => 1.0,
        Some(1) => 0.5,
        _ => 0.0,
    })
}

fn inside(emin: f64, emax: f64) -> Vec<f64> {
    spectrum()
        .into_iter()
        .filter(|&l| emin <= l && l <= emax)
        .collect()
}

fn assert_certified(
    label: &str,
    a: ArrayView2<f64>,
    b: ArrayView2<f64>,
    found: &FeastSpectrum,
    expected: &[f64],
) {
    assert_eq!(
        found.values.len(),
        expected.len(),
        "{label}: expected {} eigenvalues, found {:?}",
        expected.len(),
        found.values
    );
    assert!(
        found.converged,
        "{label}: did not converge in {} loops",
        found.loops
    );
    assert!(
        found.loops <= 4,
        "{label}: took {} loops, an 8 node contour filter needs at most 4",
        found.loops
    );
    let frobenius = |m: ArrayView2<f64>| m.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (norm_a, norm_b) = (frobenius(a), frobenius(b));
    for (k, &exact) in expected.iter().enumerate() {
        let value = found.values[k];
        let interval = found.enclosures[k];
        let norm_x = found.vectors.column(k).dot(&found.vectors.column(k)).sqrt();
        assert!(
            (value - exact).abs() <= 1e-12 * exact.abs().max(1.0),
            "{label}: value {k} is {value:e}, exact {exact:e}"
        );
        assert!(
            interval.lo <= exact && exact <= interval.hi,
            "{label}: enclosure [{:e}, {:e}] of value {k} misses exact {exact:e}",
            interval.lo,
            interval.hi
        );
        assert!(
            found.residuals[k] <= 1e-12 * (norm_a + value.abs() * norm_b) * norm_x,
            "{label}: residual {k} is {:e}",
            found.residuals[k]
        );
        assert!(
            found.radii[k] < 0.5 * CLUSTER_GAP,
            "{label}: radius {k} is {:e}, wider than the cluster gap",
            found.radii[k]
        );
    }
    let x = &found.vectors;
    let gram = x.t().dot(&b.dot(x));
    for i in 0..gram.nrows() {
        for j in 0..gram.ncols() {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!(
                (gram[(i, j)] - target).abs() <= 1e-10,
                "{label}: X^T B X [{i}, {j}] is {:e}",
                gram[(i, j)]
            );
        }
    }
}

#[test]
fn feast_returns_the_cluster_inside_and_nothing_outside() {
    let a = hadamard_conjugate(&spectrum());
    let identity = Array2::eye(a.nrows());
    let (emin, emax) = (0.625, 1.5);
    let expected = inside(emin, emax);
    assert_eq!(expected.len(), 3);
    let dense: Vec<f64> = exact_eigvalsh(a.view())
        .unwrap()
        .into_iter()
        .filter(|&l| emin <= l && l <= emax)
        .collect();
    assert_eq!(dense.len(), expected.len());
    let found = feast_symmetric(a.view(), None, (emin, emax)).unwrap();
    assert_certified(
        "standard cluster",
        a.view(),
        identity.view(),
        &found,
        &expected,
    );
}

#[test]
fn feast_pencil_with_spd_b_matches_the_known_spectrum() {
    let c = hadamard_conjugate(&spectrum());
    let l = bidiagonal(c.nrows());
    let a = l.dot(&c).dot(&l.t());
    let b = l.dot(&l.t());
    for (emin, emax) in [(0.625, 1.5), (1.6, 6.5)] {
        let expected = inside(emin, emax);
        let found = feast_symmetric(a.view(), Some(b.view()), (emin, emax)).unwrap();
        let label = format!("pencil [{emin}, {emax}]");
        assert_certified(&label, a.view(), b.view(), &found, &expected);
    }
}

#[test]
fn feast_grows_the_subspace_for_a_full_interval() {
    let mut d: Vec<f64> = (0..20).map(|j| 1.0 + f64::from(j) / 32.0).collect();
    d.extend([0.75, 0.875, 1.75, 2.0]);
    d.extend((0..18).map(|j| -10.0 + f64::from(j) / 2.0));
    d.extend((0..22).map(|j| 3.0 + f64::from(j)));
    let a = hadamard_conjugate(&d);
    let identity = Array2::eye(a.nrows());
    let (emin, emax) = (0.9, 1.7);
    let mut expected: Vec<f64> = d
        .iter()
        .copied()
        .filter(|&l| emin <= l && l <= emax)
        .collect();
    expected.sort_by(f64::total_cmp);
    assert_eq!(expected.len(), 20);
    let found = feast_symmetric(a.view(), None, (emin, emax)).unwrap();
    assert_certified(
        "20 in a 64 spectrum",
        a.view(),
        identity.view(),
        &found,
        &expected,
    );
}

#[test]
fn feast_interval_without_eigenvalues_is_empty() {
    let a = hadamard_conjugate(&spectrum());
    let found = feast_symmetric(a.view(), None, (4.5, 5.5)).unwrap();
    assert!(
        found.values.is_empty() && found.vectors.ncols() == 0 && found.converged,
        "gap [4.5, 5.5]: expected no pairs, found {:?}",
        found.values
    );
}

#[test]
fn feast_refuses_invalid_input() {
    let a = hadamard_conjugate(&spectrum());
    assert!(matches!(
        feast_symmetric(a.view(), None, (1.0, 1.0)),
        Err(SaddleError::Invalid(_))
    ));
    assert!(matches!(
        feast_symmetric(a.view(), None, (f64::NAN, 1.0)),
        Err(SaddleError::Invalid(_))
    ));
    let indefinite = hadamard_conjugate(&spectrum());
    let err = feast_symmetric(a.view(), Some(indefinite.view()), (0.0, 1.0))
        .expect_err("an indefinite overlap must be refused");
    assert!(
        matches!(err, SaddleError::Invalid(ref message) if message.contains("not proved positive definite")),
        "an indefinite overlap was accepted: {err}"
    );
    let small = Array2::<f64>::eye(15);
    assert!(matches!(
        feast_symmetric(a.view(), Some(small.view()), (0.0, 1.0)),
        Err(SaddleError::Shape(_))
    ));
    let wide = Array2::<f64>::zeros((16, 15));
    assert!(matches!(
        feast_symmetric(wide.view(), None, (0.0, 1.0)),
        Err(SaddleError::Shape(_))
    ));
    let mut infinite = a.clone();
    infinite[(0, 0)] = f64::INFINITY;
    assert!(matches!(
        feast_symmetric(infinite.view(), None, (0.0, 1.0)),
        Err(SaddleError::NonFinite(_))
    ));
}

#[test]
fn an_off_band_remainder_is_kept_in_the_residual() {
    let n = 6usize;
    let mut a = Array2::zeros((n, n));
    for i in 0..n {
        a[(i, i)] = (i + 1) as f64;
    }
    let corner = 1.0e-12;
    a[(0, n - 1)] = corner;
    a[(n - 1, 0)] = corner;
    let found = feast_symmetric(a.view(), None, (0.5, 1.5)).expect("feast");
    assert_eq!(found.values.len(), 1, "values {:?}", found.values);
    let x = found.vectors.column(0).to_owned();
    let mut residual_vec = a.dot(&x);
    residual_vec.scaled_add(-found.values[0], &x);
    let raw = residual_vec.dot(&residual_vec).sqrt();
    let off = (2.0 * corner * corner).sqrt();
    let residual = found.residuals[0];
    assert!(
        residual <= raw + 0.5 * off,
        "the full-pencil residual was widened by the off-band remainder, got {residual:e}"
    );
}

#[test]
fn a_narrow_band_keeps_the_known_spectrum() {
    let n = 40usize;
    let mut a = Array2::zeros((n, n));
    for i in 0..n {
        a[(i, i)] = 2.0;
        if i + 1 < n {
            a[(i, i + 1)] = -1.0;
            a[(i + 1, i)] = -1.0;
        }
    }
    let found = feast_symmetric(a.view(), None, (0.0, 0.5)).expect("feast");
    let dense: Vec<f64> = exact_eigvalsh(a.view())
        .expect("eigenvalues")
        .into_iter()
        .filter(|value| (0.0..=0.5).contains(value))
        .collect();
    assert_eq!(found.values.len(), dense.len());
    for (got, exact) in found.values.iter().zip(&dense) {
        assert!(
            (got - exact).abs() <= 1e-8,
            "banded FEAST value {got:e} differs from {exact:e}"
        );
    }
}

/// A banded contour that inverts only the band leaves the Weyl radius of a
/// soft mode as a large fraction of that mode. Two off-band corrections
/// bring the radius back under a quarter of the mode.
#[test]
fn a_banded_contour_radius_does_not_inflate_the_resolution() {
    let n = 72usize;
    let mut a = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        a[(i, i)] = if i == 0 {
            4.0e-12
        } else {
            1.0 + 0.01 * i as f64
        };
        if i > 0 && i + 1 < n {
            a[(i, i + 1)] = 0.05;
            a[(i + 1, i)] = 0.05;
        }
    }
    // Just under the scaled 1e-12 cut, so the corner stays off the band.
    a[(0, n - 1)] = 1.5e-12;
    a[(n - 1, 0)] = 1.5e-12;
    let found = feast_symmetric(a.view(), None, (1.0e-15, 1.0e-8)).expect("feast");
    assert_eq!(
        found.values.len(),
        1,
        "the banded contour radius inflated the Hill resolution: values {:?}",
        found.values
    );
    let radius = found.radii.iter().copied().fold(0.0_f64, f64::max);
    let mode = found.values[0].abs();
    assert!(
        radius < 0.25 * mode,
        "the banded contour radius inflated the Hill resolution: {radius:e}"
    );
}
