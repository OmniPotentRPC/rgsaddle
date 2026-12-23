// Copyright (c) rgsaddle developers

//! The dimer rotation and the Lanczos iteration reuse their buffers:
//! apart from the arrays the surface returns, a longer rotation or a
//! larger Krylov space allocates nothing more. A search in buffers that
//! another search has filled repeats the bits of a search in new ones,
//! and every search ends at the saddle that Newton's method finds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use ndarray::{Array1, ArrayView1};
use rgsaddle::{
    FiniteDifference, MinModeConfig, MinModeKind, MinModeReport, MinModeSession, MinModeStatus,
    PointSurface, SaddleError,
};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static SURFACE: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocations() -> usize {
    ALLOCATIONS.with(Cell::get)
}

/// Allocations made outside the surface's own calls.
fn library_allocations() -> usize {
    allocations() - SURFACE.with(Cell::get)
}

const DOF: usize = 9;

/// Largest force component of a converged search.
const FORCE_TOL: f64 = 1e-8;

/// Mixed second derivative of [`Saddle`] in neighbouring coordinates.
const COUPLING: f64 = 0.2;

/// A saddle of coupled anharmonic coordinates: a double well along
/// the first, quartic wells along the rest. Its allocations, the
/// returned gradient included, are booked to the surface.
struct Saddle;

impl PointSurface for Saddle {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let before = allocations();
        let mut g = Array1::zeros(x.len());
        let w = x[0] * x[0] - 1.0;
        let mut e = -w * w;
        g[0] = -4.0 * x[0] * w;
        for j in 1..x.len() {
            let k = 1.0 + 0.5 * j as f64;
            e += k * x[j] * x[j] + 0.1 * x[j].powi(4) + COUPLING * x[j] * x[j - 1];
            g[j] += 2.0 * k * x[j] + 0.4 * x[j].powi(3) + COUPLING * x[j - 1];
            g[j - 1] += COUPLING * x[j];
        }
        SURFACE.with(|n| n.set(n.get() + allocations() - before));
        Ok((e, g))
    }
}

fn start() -> (Array1<f64>, Array1<f64>) {
    let x = Array1::from_shape_fn(DOF, |j| 0.3 / (1.0 + j as f64) - 0.05 * j as f64);
    let mode = Array1::from_shape_fn(DOF, |j| 1.0 / (1.0 + j as f64));
    (x, mode)
}

/// Library allocations of one warm estimate, and its rotations.
fn estimate_allocations(config: MinModeConfig) -> (usize, usize) {
    let (x, mode) = start();
    let mut session = MinModeSession::new(config, x, mode).unwrap();
    session.set_torque_window(Some(false));
    // Two estimates leave the buffers a third one reuses.
    session.estimate_mode(&Saddle).unwrap();
    session.estimate_mode(&Saddle).unwrap();
    let before = library_allocations();
    let estimate = session.estimate_mode(&Saddle).unwrap();
    (library_allocations() - before, estimate.rotations)
}

#[test]
fn a_longer_dimer_rotation_allocates_nothing_more() {
    for difference in [FiniteDifference::Forward, FiniteDifference::Central] {
        let config = |max_rotations| {
            MinModeConfig::default()
                .with_kind(MinModeKind::Dimer)
                .with_difference(difference)
                .with_rotation_tol(0.0)
                .with_rotation_angle_tol(0.0)
                .with_max_rotations(max_rotations)
        };
        let (short, short_rotations) = estimate_allocations(config(2));
        let (long, long_rotations) = estimate_allocations(config(8));
        assert!(long_rotations > short_rotations, "{difference:?}");
        assert_eq!(
            short, long,
            "{difference:?}: {short_rotations} against {long_rotations} rotations"
        );
    }
}

#[test]
fn a_larger_krylov_space_allocates_nothing_more() {
    for difference in [FiniteDifference::Forward, FiniteDifference::Central] {
        let config = |krylov_dim| {
            MinModeConfig::default()
                .with_kind(MinModeKind::Lanczos)
                .with_difference(difference)
                .with_rotation_tol(0.0)
                .with_krylov_dim(krylov_dim)
        };
        let (small, small_actions) = estimate_allocations(config(2));
        let (large, large_actions) = estimate_allocations(config(8));
        assert!(large_actions > small_actions, "{difference:?}");
        assert_eq!(
            small, large,
            "{difference:?}: {small_actions} against {large_actions} products"
        );
    }
}

/// The five searches: a dimer or Lanczos mode, forward or central
/// differences, FIRE or L-BFGS steps.
fn searches() -> [(&'static str, MinModeConfig); 5] {
    use FiniteDifference::{Central, Forward};
    use MinModeKind::{Dimer, Lanczos};
    let config = |kind, difference| {
        MinModeConfig::default()
            .with_kind(kind)
            .with_difference(difference)
            .with_max_move(0.1)
            .with_force_tol(FORCE_TOL)
    };
    let lbfgs = || rgmin::Method::lbfgs_with_memory(5);
    [
        ("dimer-forward-fire", config(Dimer, Forward)),
        ("dimer-central-fire", config(Dimer, Central)),
        (
            "dimer-forward-lbfgs",
            config(Dimer, Forward).with_method(lbfgs()),
        ),
        ("lanczos-forward-fire", config(Lanczos, Forward)),
        (
            "lanczos-central-lbfgs",
            config(Lanczos, Central).with_method(lbfgs()),
        ),
    ]
}

fn session(config: &MinModeConfig, x: Array1<f64>, mode: Array1<f64>) -> MinModeSession {
    let mut session = MinModeSession::new(config.clone(), x, mode).unwrap();
    // Every Lanczos estimate runs to its residual.
    if config.kind == MinModeKind::Lanczos {
        session.set_torque_window(Some(false));
    }
    session
}

/// Search until the session stops running. Returns the last report, and for
/// each step the bits of its force, curvature, position, mode and Krylov block.
fn search(session: &mut MinModeSession) -> (MinModeReport, Vec<Vec<u64>>) {
    let mut trajectory = Vec::new();
    loop {
        let report = session.step(&Saddle).unwrap();
        let mut numbers = vec![report.max_force, report.curvature];
        numbers.extend(session.position());
        numbers.extend(session.mode());
        for (q, hq) in session.krylov_block() {
            numbers.extend(q.iter().chain(hq));
        }
        trajectory.push(numbers.into_iter().map(f64::to_bits).collect());
        if report.status != MinModeStatus::Running {
            return (report, trajectory);
        }
        assert!(trajectory.len() < 1000, "the search does not end");
    }
}

#[test]
fn a_search_in_used_buffers_repeats_the_bits_of_a_fresh_one() {
    for (label, config) in searches() {
        let (x, mode) = start();
        let (_, fresh) = search(&mut session(&config, x.clone(), mode.clone()));

        let elsewhere = Array1::from_shape_fn(DOF, |j| -0.4 + 0.07 * j as f64);
        let zigzag = Array1::from_shape_fn(DOF, |j| if j % 2 == 0 { 1.0 } else { -0.5 });
        let mut used = session(&config, elsewhere, zigzag);
        search(&mut used);
        used.set_position(x, None).unwrap();
        used.set_mode(mode).unwrap();
        used.reset();
        let (_, again) = search(&mut used);

        let differs = fresh.iter().zip(&again).position(|(a, b)| a != b);
        assert_eq!(differs, None, "{label}: the first step that differs");
        assert_eq!(again.len(), fresh.len(), "{label}: steps");
    }
}

/// Diagonal of the Hessian of [`Saddle`]. [`COUPLING`] stands beside it.
fn hessian_diagonal(x: &Array1<f64>) -> Array1<f64> {
    Array1::from_shape_fn(DOF, |j| match j {
        0 => 4.0 - 12.0 * x[0] * x[0],
        _ => 2.0 + j as f64 + 1.2 * x[j] * x[j],
    })
}

/// The stationary point near `x`, by Newton's method.
fn newton(mut x: Array1<f64>) -> Array1<f64> {
    for _ in 0..20 {
        let mut pivot = hessian_diagonal(&x);
        let mut step = Saddle.eval(x.view()).unwrap().1;
        // No pivoting: the diagonal dominates.
        for j in 1..DOF {
            let ratio = COUPLING / pivot[j - 1];
            pivot[j] -= ratio * COUPLING;
            step[j] -= ratio * step[j - 1];
        }
        step[DOF - 1] /= pivot[DOF - 1];
        for j in (0..DOF - 1).rev() {
            step[j] = (step[j] - COUPLING * step[j + 1]) / pivot[j];
        }
        x -= &step;
    }
    x
}

#[test]
fn every_search_ends_at_the_saddle_of_newtons_method() {
    let mut uncoupled = Array1::zeros(DOF);
    uncoupled[0] = 1.0;
    let saddle = newton(uncoupled);
    let (height, _) = Saddle.eval(saddle.view()).unwrap();
    // Gershgorin: the eigenvalues of the Hessian near the saddle lie within
    // 0.4 of its diagonal, -8 and 3 to 10, so none is under 2.6 in magnitude.
    // The nine force components are under the tolerance, their norm under
    // three times that.
    let distance = 3.0 * FORCE_TOL / 2.6;
    // Half the largest eigenvalue times the distance squared, and the rounding
    // of energies whose terms are under 0.02.
    let rise = 5.2 * distance * distance + 1e-17;
    for (label, config) in searches() {
        let (x, mode) = start();
        let mut session = session(&config, x, mode);
        let (report, _) = search(&mut session);
        assert_eq!(report.status, MinModeStatus::Converged, "{label}");

        let x = session.position().to_owned();
        let miss = &x - &saddle;
        let miss = miss.dot(&miss).sqrt();
        assert!(miss <= distance, "{label}: {miss} from the saddle");
        let energy = Saddle.eval(x.view()).unwrap().0;
        assert!(
            (energy - height).abs() <= rise,
            "{label}: energy {energy} at a saddle of {height}"
        );

        // Along a unit vector the third derivative is at most 24 x0 and the
        // fourth at most 24. A difference over `dr` is off by `dr / 2` times
        // the third, unless it is central, and by `dr^2 / 6` times the fourth.
        // A Ritz value collects the errors of orthogonal Krylov vectors, at
        // most twice that of one.
        let n = session.mode();
        let diagonal = hessian_diagonal(&x);
        let along: f64 = (0..DOF).map(|j| diagonal[j] * n[j] * n[j]).sum();
        let beside: f64 = (1..DOF).map(|j| 2.0 * COUPLING * n[j] * n[j - 1]).sum();
        let exact = along + beside;
        let third = match config.difference {
            FiniteDifference::Forward => 12.0 * x[0] * config.dr,
            FiniteDifference::Central => 0.0,
        };
        let error = 2.0 * (third + 4.0 * config.dr * config.dr);
        assert!(
            exact < 0.0 && (report.curvature - exact).abs() <= error,
            "{label}: curvature {} along a mode of {exact}",
            report.curvature
        );
    }
}
