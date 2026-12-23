// Copyright (c) rgsaddle developers

//! Unevenly spaced bands under the trust-region stepper. The trust radius
//! shortens the increment of a step, but not the redistribution at equal
//! arc length. A band has to get on where the redistribution runs against
//! the perpendicular force, and where it is all there is left to do.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView2, array, s};
use rgsaddle::rtr::{BandRtr, RtrConfig};
use rgsaddle::{BandConfig, BandSession, BandSurface, SaddleError, SpringKind};

const SPRING: f64 = 5.0;
const STIFFNESS: f64 = 40.0;
const FORCE_TOL: f64 = 1e-6;

/// `V = slope x + STIFFNESS / 2 ((y - height)^2 + z^2)`.
struct Trough {
    slope: f64,
    height: f64,
}

impl BandSurface for Trough {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.outer_iter().enumerate() {
            let away = row[1] - self.height;
            energies[i] = self.slope * row[0] + 0.5 * STIFFNESS * (away * away + row[2] * row[2]);
            gradients[(i, 0)] = self.slope;
            gradients[(i, 1)] = STIFFNESS * away;
            gradients[(i, 2)] = STIFFNESS * row[2];
        }
        Ok(())
    }
}

fn config() -> BandConfig {
    BandConfig::default()
        .with_spring(SpringKind::Uniform { k: SPRING })
        .with_climbing(None)
        .with_min_mode(None)
        .with_saddle_check(None)
        .with_force_tol(FORCE_TOL)
}

/// The end points have one energy, so the tangent at the only interior
/// image is the x axis. At `(-0.5, 0.5)` the perpendicular force is 20
/// along y. The middle of the chain lies along `(3, -1) / sqrt(10)` from
/// the image, against that force by 6.3, and with the spring force by 4.1:
/// at no radius does the model predict a decrease along the complete
/// displacement. The increment alone lowers it by
/// `STIFFNESS (a s - s^2 / 2)` over a length `s`, `a` below the trough.
#[test]
fn a_band_moves_where_its_redistribution_runs_against_the_force() {
    let surface = Trough {
        slope: 0.0,
        height: 1.0,
    };
    let settings = RtrConfig::default().with_radius_max(0.08);
    let mut rtr = BandRtr::new(settings, false);
    let mut band = array![[-1.0, 0.0, 0.0], [-0.5, 0.5, 0.0], [1.0, 0.0, 0.0]];
    let mut short_steps = 0;
    let mut max_force = f64::INFINITY;
    for _ in 0..100 {
        let radius = rtr.radius.radius;
        let below = 1.0 - band[(1, 1)];
        let report = rtr.step(&config(), &surface, &mut band).unwrap();
        max_force = report.max_force;
        if report.accepted && radius <= settings.fd_step {
            // The products difference a linear force, so only rounding
            // separates the model from the closed form: a unit roundoff
            // of the force over the difference step.
            let length = below.min(radius);
            let increment = STIFFNESS * (below * length - 0.5 * length * length);
            assert!(
                report.model_decrease >= increment * (1.0 - 1e-10),
                "{} under {increment}",
                report.model_decrease
            );
            short_steps += 1;
        }
        if max_force <= FORCE_TOL {
            break;
        }
    }
    assert!(
        short_steps > 0,
        "no step was accepted at a radius under the difference step"
    );
    assert!(max_force <= FORCE_TOL, "stopped at {max_force:e} on {band}");
    // Half way in arc length on top of the trough: the spring force is
    // `SPRING sqrt(2) x` there, the perpendicular one `STIFFNESS (1 - y)`.
    let image = band.row(1);
    assert!(image[0].abs() <= FORCE_TOL / SPRING, "{image}");
    assert!((image[1] - 1.0).abs() <= FORCE_TOL / STIFFNESS, "{image}");
    assert_eq!(image[2], 0.0);
}

/// On the floor of a straight trough there is no perpendicular force and
/// the increment is zero. The spring forces are left, and the
/// redistribution takes them away.
///
/// The spring forces are `SPRING` times the second differences of the
/// positions, whose least eigenvalue over three interior images is
/// `2 - 2 cos(pi / 4)`. Three forces under the tolerance leave the images
/// within `sqrt(3) FORCE_TOL` over `SPRING` times that eigenvalue.
#[test]
fn a_straight_band_without_a_perpendicular_force_spreads_its_images() {
    let surface = Trough {
        slope: 0.1,
        height: 0.0,
    };
    let mut rtr = BandRtr::new(RtrConfig::default(), false);
    let mut band = Array2::zeros((5, 3));
    band.column_mut(0)
        .assign(&array![-1.0, -0.6, 0.1, 0.6, 1.0]);
    let mut max_force = f64::INFINITY;
    for _ in 0..20 {
        max_force = rtr.step(&config(), &surface, &mut band).unwrap().max_force;
        if max_force <= FORCE_TOL {
            break;
        }
    }
    assert!(max_force <= FORCE_TOL, "stopped at {max_force:e} on {band}");
    let least = 2.0 - 2.0 * std::f64::consts::FRAC_PI_4.cos();
    let bound = 3.0_f64.sqrt() * FORCE_TOL / (SPRING * least);
    for (i, row) in band.outer_iter().enumerate() {
        let even = -1.0 + 0.5 * i as f64;
        assert!((row[0] - even).abs() <= bound, "image {i} at {row}");
        assert_eq!([row[1], row[2]], [0.0, 0.0]);
    }
    // A band within the tolerance has nothing left to do.
    let rested = band.clone();
    let report = rtr.step(&config(), &surface, &mut band).unwrap();
    assert!(!report.accepted);
    assert_eq!(band, rested);
}

/// A unit force across the first band it is handed, and three times its
/// opposite across every other one. The products of a constant force
/// vanish, so the model predicts the decrease `f` of a trial, and the mean
/// of the two forces gives `-f`: no trial is ever accepted.
struct Contrary {
    first: Array2<f64>,
    calls: AtomicUsize,
}

impl BandSurface for Contrary {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        // The session hands over the interior images alone after the
        // first call.
        let n = self.first.nrows();
        let ends = usize::from(positions.nrows() < n);
        let held = positions == self.first.slice(s![ends..n - ends, ..]);
        energies.fill(0.0);
        gradients.fill(0.0);
        gradients.column_mut(1).fill(if held { 1.0 } else { -3.0 });
        Ok(())
    }
}

/// Every rejection divides the radius by four, so after some thirty of
/// them it is under the spacing of the coordinates. The step says so
/// instead of reporting a running band for ever, leaves the band where it
/// was, and needs no surface call to say it again.
#[test]
fn a_radius_under_the_spacing_of_the_coordinates_is_a_stall() {
    let first = array![
        [-1.5, 1.0, 0.0],
        [-0.5, 1.0, 0.0],
        [0.5, 1.0, 0.0],
        [1.5, 1.0, 0.0]
    ];
    let surface = Contrary {
        first: first.clone(),
        calls: AtomicUsize::new(0),
    };
    let mut session = BandSession::new(config(), first.clone()).unwrap();
    session.set_rtr(Some(RtrConfig::default())).unwrap();
    let mut rejected = 0;
    let stall = loop {
        match session.step(&surface) {
            Ok(_) => rejected += 1,
            Err(error) => break error,
        }
        assert_eq!(session.positions(), first);
        assert!(rejected < 100, "a band that never moves is still running");
    };
    assert!(matches!(stall, SaddleError::Stalled(_)), "{stall}");
    assert!(rejected > 20, "stalled after {rejected} rejections");
    assert_eq!(session.positions(), first);
    let calls = surface.calls.load(Ordering::Relaxed);
    assert!(matches!(
        session.step(&surface),
        Err(SaddleError::Stalled(_))
    ));
    assert_eq!(surface.calls.load(Ordering::Relaxed), calls);
}
