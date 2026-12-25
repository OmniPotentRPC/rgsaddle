//! `index_at` on quadratic surfaces of known index: a soft negative mode
//! next to a stiff spectrum is found, and a count that the action budget
//! leaves open is reported as unresolved and trusted by no caller.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1};
use rgsaddle::{
    IndexCheck, IndexReport, MinModeConfig, MinModeStatus, PointSurface, SaddleError, SolidDimer,
    SolidDimerConfig, SolidDimerReport, VineyardIndexError, certify_vineyard_pair, index_at,
};

/// `x . H x / 2`. The first `fixed` coordinates report no gradient.
struct Quadratic {
    hessian: Array2<f64>,
    fixed: usize,
}

impl Quadratic {
    /// `values` on the sine vectors, spread over them so that their order
    /// is not that of the frequencies. The number of values has no factor
    /// 37.
    fn new(values: &[f64]) -> Self {
        let n = values.len();
        let scale = (2.0 / (n as f64 + 1.0)).sqrt();
        let vectors = Array2::from_shape_fn((n, n), |(i, j)| {
            scale * (PI * ((i + 1) * (j + 1)) as f64 / (n as f64 + 1.0)).sin()
        });
        let spread = Array2::from_diag(&Array1::from_shape_fn(n, |j| values[(j * 37 + 11) % n]));
        Self {
            hessian: vectors.dot(&spread).dot(&vectors.t()),
            fixed: 0,
        }
    }

    fn at_origin(&self, check: IndexCheck) -> IndexReport {
        let origin = Array1::zeros(self.hessian.nrows());
        index_at(self, origin.view(), check).unwrap()
    }
}

impl PointSurface for Quadratic {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let mut gradient = self.hessian.dot(&x);
        let energy = 0.5 * x.dot(&gradient);
        gradient.iter_mut().take(self.fixed).for_each(|g| *g = 0.0);
        Ok((energy, gradient))
    }
}

/// `negative`, then positive values up to `n` from `low` to 60 in
/// geometric steps.
fn spectrum(negative: &[f64], low: f64, n: usize) -> Vec<f64> {
    let rest = n - negative.len();
    let step = (60.0 / low).powf(1.0 / (rest - 1) as f64);
    let positive = (0..rest).map(|k| low * step.powi(k as i32));
    negative.iter().copied().chain(positive).collect()
}

#[test]
fn a_soft_negative_mode_is_counted_in_a_large_system() {
    for n in [60, 240, 480] {
        for soft in [-0.05, -0.02, -0.005] {
            let surface = Quadratic::new(&spectrum(&[-3.0, soft], 0.1, n));
            let report = surface.at_origin(IndexCheck::first_order());
            assert_eq!(
                (report.negative, report.unresolved),
                (2, 0),
                "n {n}, soft {soft}: {:?} +- {:?}",
                report.values,
                report.residuals
            );
            assert!(!report.is_first_order());
        }
    }
}

#[test]
fn a_repeated_negative_mode_is_counted_every_time() {
    for n in [60, 240] {
        let surface = Quadratic::new(&spectrum(&[-1.0; 3], 1.0, n));
        let report = surface.at_origin(IndexCheck::first_order());
        assert_eq!((report.negative, report.unresolved), (3, 0), "n {n}");
    }
}

#[test]
fn a_clear_saddle_needs_few_actions() {
    let surface = Quadratic::new(&spectrum(&[-1.0], 0.5, 480));
    let report = surface.at_origin(IndexCheck::first_order());
    assert!(report.is_first_order());
    assert!(report.evaluations <= 2 * 80 + 1, "{}", report.evaluations);
}

#[test]
fn an_eigenvalue_at_the_cutoff_is_unresolved() {
    let check = IndexCheck::first_order();
    let surface = Quadratic::new(&spectrum(&[-3.0, check.negative], 0.5, 24));
    let report = surface.at_origin(check);
    assert_eq!((report.negative, report.unresolved), (1, 1));
    assert!(!report.is_first_order());
}

#[test]
fn the_action_budget_leaves_the_count_open() {
    let surface = Quadratic::new(&spectrum(&[-3.0, -0.005], 0.1, 240));
    for budget in [1, 2, 20, 64] {
        let report = surface.at_origin(IndexCheck::first_order().with_max_actions(budget));
        assert!(report.unresolved > 0, "budget {budget}");
        assert!(report.negative <= 2, "budget {budget}");
        assert!(!report.is_first_order());
        assert_eq!(report.evaluations, 2 * budget + 1);
        assert_eq!(report.values.len(), report.residuals.len());
        assert_eq!(report.values.len(), report.vectors.ncols());
    }
    let origin = Array1::zeros(240);
    let refused = index_at(
        &surface,
        origin.view(),
        IndexCheck::first_order().with_max_actions(0),
    );
    assert!(matches!(refused, Err(SaddleError::Invalid(_))));
}

#[test]
#[allow(clippy::result_large_err)]
fn a_vineyard_pair_refuses_an_unresolved_index() {
    let origin = Array1::zeros(240);
    let minimum = Quadratic::new(&spectrum(&[], 0.5, 240));
    let saddle = Quadratic::new(&spectrum(&[-1.0], 0.5, 240));
    let pair = |budget: usize, first: &Quadratic, second: &Quadratic| {
        let check = IndexCheck::first_order().with_max_actions(budget);
        certify_vineyard_pair(first, origin.view(), second, origin.view(), check, 1e-6)
    };
    assert!(pair(400, &minimum, &saddle).is_ok());
    match pair(10, &minimum, &saddle) {
        Err(VineyardIndexError::MinimumUnresolved { unresolved, report }) => {
            assert!(unresolved > 0);
            assert_eq!(unresolved, report.unresolved);
        }
        other => panic!("{other:?}"),
    }
    // Three coordinates are all measured within ten actions.
    let small = Quadratic::new(&[1.0, 2.0, 3.0]);
    let short = IndexCheck::first_order().with_max_actions(10);
    let error = certify_vineyard_pair(
        &small,
        Array1::zeros(3).view(),
        &saddle,
        origin.view(),
        short,
        1e-6,
    )
    .unwrap_err();
    assert!(
        matches!(error, VineyardIndexError::SaddleUnresolved { unresolved, .. } if unresolved > 0),
        "{error:?}"
    );
}

/// One converged step from the origin with the lowest mode as the guess.
fn step_at_origin(surface: &Quadratic, check: IndexCheck) -> SolidDimerReport {
    let n = surface.hessian.nrows();
    let mode = surface
        .at_origin(IndexCheck::first_order())
        .vectors
        .column(0)
        .to_owned();
    let config = SolidDimerConfig::frozen(MinModeConfig::default()).with_index_check(check);
    let cell = [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    let mut dimer = SolidDimer::new(config, Array1::zeros(n), cell, mode).unwrap();
    let report = dimer.step(surface).unwrap();
    assert_eq!(report.status, MinModeStatus::Converged);
    assert!(dimer.positions().iter().all(|x| *x == 0.0));
    report
}

#[test]
fn the_dimer_rejects_an_unresolved_index() {
    let surface = Quadratic::new(&spectrum(&[-1.0], 0.5, 240));
    let settled = step_at_origin(&surface, IndexCheck::first_order());
    assert!(!settled.rejected);
    assert_eq!(settled.negative_modes, Some(1));
    assert_eq!(settled.unresolved_modes, Some(0));

    let open = step_at_origin(&surface, IndexCheck::first_order().with_max_actions(10));
    assert!(open.rejected);
    assert!(open.unresolved_modes.is_some_and(|modes| modes > 0));
}

#[test]
fn fixed_coordinates_without_a_gradient_add_no_negative_mode() {
    let whole = spectrum(&[-3.0, -1.0], 0.5, 60);
    let mut surface = Quadratic::new(&whole);
    surface.fixed = 12;
    let free = Quadratic {
        hessian: surface.hessian.slice(ndarray::s![12.., 12..]).to_owned(),
        fixed: 0,
    };
    let near = Array1::from_elem(60, 1e-7);
    let report = index_at(&surface, near.view(), IndexCheck::first_order()).unwrap();
    let expected = free.at_origin(IndexCheck::first_order());
    assert_eq!(
        (report.negative, report.unresolved),
        (expected.negative, 0),
        "{:?} for {:?}",
        report.values,
        expected.values
    );
    for vector in report.vectors.columns() {
        assert!(vector.iter().take(12).all(|c| c.abs() < 1e-12));
    }
}
