//! The saddle index of quadratic surfaces with a known spectrum, where a
//! soft unstable mode or a repeated one is easy to miss.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1};
use rgsaddle::{PointSurface, SaddleError, SaddleIndex, SaddleIndexCheck, saddle_index};

/// `x . H x / 2` with the given eigenvalues on the discrete sine vectors.
struct Quadratic {
    hessian: Array2<f64>,
    lowest: Array1<f64>,
    actions: bool,
    calls: AtomicUsize,
}

impl Quadratic {
    /// The Hessian acts through `PointSurface::hessian_vector`.
    fn new(eigenvalues: &[f64]) -> Self {
        let n = eigenvalues.len();
        let width = n as f64 + 1.0;
        let scale = (2.0 / width).sqrt();
        let vectors = Array2::from_shape_fn((n, n), |(i, j)| {
            scale * (std::f64::consts::PI * ((i + 1) * (j + 1)) as f64 / width).sin()
        });
        let scaled = &vectors * &Array1::from(eigenvalues.to_vec());
        Self {
            hessian: scaled.dot(&vectors.t()),
            lowest: vectors.column(0).to_owned(),
            actions: true,
            calls: AtomicUsize::new(0),
        }
    }

    /// The same surface without its own Hessian action.
    fn from_gradients(eigenvalues: &[f64]) -> Self {
        Self {
            actions: false,
            ..Self::new(eigenvalues)
        }
    }

    /// The certificate at the origin and the calls it took.
    fn index(
        &self,
        check: &SaddleIndexCheck,
        mode: Option<ArrayView1<f64>>,
    ) -> (SaddleIndex, usize) {
        self.calls.store(0, Ordering::Relaxed);
        let origin = Array1::zeros(self.lowest.len());
        let found =
            saddle_index(check, self, origin.view(), Some(origin.view()), mode, &[]).unwrap();
        (found, self.calls.load(Ordering::Relaxed))
    }
}

impl PointSurface for Quadratic {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let gradient = self.hessian.dot(&x);
        Ok((0.5 * x.dot(&gradient), gradient))
    }

    fn hessian_vector(
        &self,
        _x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        Ok(self.actions.then(|| {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.hessian.dot(&v)
        }))
    }
}

/// `n` values from `low` to `high` in equal ratios.
fn spread(low: f64, high: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| low * (high / low).powf(i as f64 / (n - 1) as f64))
        .collect()
}

/// `n` values from `low` to `high` in equal steps.
fn ladder(low: f64, high: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| low + (high - low) * i as f64 / (n - 1) as f64)
        .collect()
}

/// -3, a soft negative mode, six zeros, and 28 values from 0.1 to 60.
fn soft_saddle(soft: f64) -> Vec<f64> {
    [vec![-3.0, soft], vec![0.0; 6], spread(0.1, 60.0, 28)].concat()
}

#[test]
fn a_soft_negative_mode_beside_zero_modes_is_counted() {
    for soft in [-0.05, -0.005, -0.002] {
        for surface in [
            Quadratic::new(&soft_saddle(soft)),
            Quadratic::from_gradients(&soft_saddle(soft)),
        ] {
            for seed in 0..100 {
                let check = SaddleIndexCheck::default().with_seed(seed);
                for mode in [None, Some(surface.lowest.view())] {
                    let (found, _) = surface.index(&check, mode);
                    let case = format!("{soft} {seed} {found:?}");
                    assert_eq!(found.index, 2, "{case}");
                    assert!(found.converged, "{case}");
                }
            }
        }
    }
}

#[test]
fn a_soft_negative_mode_among_twenty_soft_ones_is_counted() {
    let eigenvalues = [
        vec![-3.0, -0.002],
        spread(1e-3, 0.05, 19),
        spread(0.1, 60.0, 15),
    ]
    .concat();
    let surface = Quadratic::new(&eigenvalues);
    for seed in 0..100 {
        let check = SaddleIndexCheck::default().with_seed(seed);
        let (found, _) = surface.index(&check, None);
        let case = format!("{seed} {found:?}");
        assert_eq!(found.index, 2, "{case}");
        assert!(found.converged, "{case}");
    }
}

#[test]
fn a_repeated_negative_mode_is_counted_every_time() {
    for copies in 1..=4 {
        let eigenvalues = [vec![-1.0; copies], ladder(1.0, 20.0, 111 - copies)].concat();
        let surface = Quadratic::new(&eigenvalues);
        for seed in 0..10 {
            let check = SaddleIndexCheck::default()
                .with_seed(seed)
                .with_max_actions(111);
            let (found, _) = surface.index(&check, None);
            let case = format!("{copies} {seed} {found:?}");
            assert_eq!(found.index, copies, "{case}");
            assert!(found.converged, "{case}");
        }
    }
}

#[test]
fn a_budget_too_small_to_tell_leaves_the_index_in_doubt() {
    let surface = Quadratic::new(&soft_saddle(-0.005));
    for actions in [8, 16, 24] {
        for seed in 0..100 {
            let check = SaddleIndexCheck::default()
                .with_seed(seed)
                .with_max_actions(actions);
            let (found, calls) = surface.index(&check, None);
            let case = format!("{actions} {seed} {found:?}");
            assert_eq!(calls, actions, "{case}");
            assert!(!found.converged, "{case}");
        }
    }
}

#[test]
fn a_clear_first_order_saddle_takes_few_actions() {
    let surface = Quadratic::new(&[vec![-1.0], ladder(1.0, 20.0, 110)].concat());
    for seed in 0..20 {
        let check = SaddleIndexCheck::default().with_seed(seed);
        let (found, calls) = surface.index(&check, None);
        let case = format!("{seed} {found:?}");
        assert_eq!(found.index, 1, "{case}");
        assert!(found.converged, "{case}");
        assert!(calls <= 74, "{calls} {case}");
    }
}
