//! Two-atom double well: saddle at the origin, minima at x = ±1.
//! Rolling forward and reverse must leave the saddle in opposite ways.
//!
//! Each accepted point of a sphere kind sits on a mass-weighted sphere:
//! radius `dx` about the previous accepted point for the Sella step, and
//! radius `dx / 2` about the Gonzalez and Schlegel pivot for GS2. Both sets
//! are rgmin `IrcTrust`, not `ManifoldKind::Sphere`.

use ndarray::{Array1, ArrayView1};
use rgmin::IrcTrust;
use rgsaddle::{IrcConfig, IrcDirection, IrcKind, IrcSession, PointSurface, SaddleError};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct DoubleWell;

impl PointSurface for DoubleWell {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        // Atom 0 moves in x; the rest are dummy coordinates.
        let t = x[0];
        let energy = (t * t - 1.0) * (t * t - 1.0);
        let mut g = Array1::zeros(x.len());
        g[0] = 4.0 * t * (t * t - 1.0);
        Ok((energy, g))
    }
}

#[test]
fn forward_and_reverse_leave_the_saddle_opposite_ways() {
    let saddle = Array1::zeros(6);
    let masses = Array1::from(vec![1.0, 1.0]);
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    let cfg = IrcConfig::default().with_dx(0.2).with_force_tol(1e-3);
    let mut session = IrcSession::new(
        cfg.clone(),
        saddle.clone(),
        masses.clone(),
        mode.clone(),
        IrcDirection::Forward,
    )
    .unwrap();
    let fwd = session.step(&DoubleWell).unwrap();
    let x_fwd = session.position()[0];
    assert!(x_fwd.abs() > 1e-8, "kick must leave the saddle");
    assert!(fwd.arc > 0.0);

    session.set_direction(IrcDirection::Reverse);
    let _rev = session.step(&DoubleWell).unwrap();
    let x_rev = session.position()[0];
    assert!(
        x_fwd * x_rev < 0.0,
        "forward {x_fwd} and reverse {x_rev} must have opposite signs"
    );
}

#[test]
fn kick_mode_comes_from_matrix_free_lanczos_not_a_full_heev() {
    let saddle = Array1::zeros(6);
    let masses = Array1::from(vec![1.0, 1.0]);
    let seed = Array1::from(vec![1.0, 0.1, 0.0, 0.0, 0.0, 0.0]);
    let mut session = IrcSession::from_surface(
        IrcConfig::default(),
        saddle,
        masses,
        seed,
        IrcDirection::Forward,
        &DoubleWell,
    )
    .unwrap();
    let _ = session.step(&DoubleWell).unwrap();
    let x0 = session.position()[0];
    assert!(x0.abs() > 1e-8, "Lanczos kick must leave the saddle");
}

/// `E = x^T H x / 2` on two atoms. `COUPLED` couples x of atom 0 with x of
/// atom 1, and every other coordinate has curvature `UNCOUPLED`.
struct CoupledSaddle;

const COUPLED: [[f64; 2]; 2] = [[-1.0, 2.0], [2.0, 3.0]];
const UNCOUPLED: f64 = 5.0;

impl PointSurface for CoupledSaddle {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let mut g = &x * UNCOUPLED;
        g[0] = COUPLED[0][0] * x[0] + COUPLED[0][1] * x[3];
        g[3] = COUPLED[1][0] * x[0] + COUPLED[1][1] * x[3];
        Ok((0.5 * x.dot(&g), g))
    }
}

#[test]
fn mass_metric_path_matches_the_previous_coupled_saddle_path() {
    let expected = [
        [0.07515226507563504, -0.006856279302587751],
        [0.15030341438670297, -0.01371332293133903],
        [0.22545462674250832, -0.020570323375468415],
        [0.3006058567284258, -0.027427311743201975],
        [0.3757571011532456, -0.03428429022045871],
        [0.450903770246394, -0.04114440193695457],
        [0.5260515577931305, -0.04800374787347869],
        [0.6012000608426212, -0.054862603870566885],
    ];
    let mut session = IrcSession::new(
        IrcConfig::default().with_dx(0.08).with_force_tol(0.001),
        Array1::zeros(6),
        Array1::from(vec![1.0, 16.0]),
        Array1::from(vec![1.0, 0.0, 0.0, 0.3, 0.0, 0.0]),
        IrcDirection::Forward,
    )
    .unwrap();

    let mut got_all = Vec::new();
    for _ in 0..expected.len() {
        session.step(&CoupledSaddle).unwrap();
        got_all.push([session.position()[0], session.position()[3]]);
    }
    assert_eq!(got_all, expected);
}

/// The IRC leaves the saddle along the lowest eigenvector `u` of
/// `M^{-1/2} H M^{-1/2}`, so the kick is `dx M^{-1/2} u`. With masses 1
/// and 16 the lowest Cartesian eigenvector of `H` is a different direction.
/// rgmin's Lanczos stops once its residual is at most `1e-8 (1 + |theta|)`
/// (`EigenParams::tol` unset), and by Davis and Kahan the sine of the angle
/// to `u` is at most that residual over the gap to the next eigenvalue.
#[test]
fn from_surface_launches_along_the_mass_weighted_mode() {
    let masses = Array1::from(vec![1.0, 16.0]);
    let a = COUPLED[0][0] / masses[0];
    let b = COUPLED[0][1] / (masses[0] * masses[1]).sqrt();
    let d = COUPLED[1][1] / masses[1];
    let half_split = (0.25 * (a - d).powi(2) + b * b).sqrt();
    let lowest = 0.5 * (a + d) - half_split;
    let next = (0.5 * (a + d) + half_split)
        .min(UNCOUPLED / masses[0])
        .min(UNCOUPLED / masses[1]);
    let bound = 1e-8 * (1.0 + lowest.abs()) / (next - lowest);
    let mut u = Array1::zeros(6);
    u[0] = b;
    u[3] = lowest - a;
    u /= u.dot(&u).sqrt();

    let dx = 0.1;
    let seed = Array1::from(vec![1.0, 0.2, -0.1, 0.3, 0.05, 0.1]);
    let mut session = IrcSession::from_surface(
        IrcConfig::default().with_dx(dx).with_max_inner(0),
        Array1::zeros(6),
        masses.clone(),
        seed,
        IrcDirection::Forward,
        &CoupledSaddle,
    )
    .unwrap();
    let _ = session.step(&CoupledSaddle).unwrap();
    let kick = session.position().to_owned();
    let mut q = Array1::from_iter((0..6).map(|i| kick[i] * masses[i / 3].sqrt()));
    q /= q.dot(&q).sqrt();
    let rejection = &q - &u * q.dot(&u);
    let across = rejection.dot(&rejection).sqrt();
    assert!(
        across <= bound,
        "kick {kick:?} is {} degrees from the mass-weighted mode {u:?}, bound {bound:e}",
        across.asin().to_degrees()
    );
}

#[test]
fn morokuma_forward_and_reverse_leave_opposite_ways() {
    let saddle = Array1::zeros(6);
    let masses = Array1::from(vec![1.0, 1.0]);
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    let cfg = IrcConfig::default()
        .with_dx(0.2)
        .with_force_tol(1e-3)
        .with_kind(IrcKind::Morokuma);
    let mut session = IrcSession::new(cfg, saddle, masses, mode, IrcDirection::Forward).unwrap();
    let _ = session.step(&DoubleWell).unwrap();
    let x_fwd = session.position()[0];
    session.set_direction(IrcDirection::Reverse);
    let _ = session.step(&DoubleWell).unwrap();
    let x_rev = session.position()[0];
    assert!(
        x_fwd * x_rev < 0.0,
        "Morokuma forward {x_fwd} and reverse {x_rev} must have opposite signs"
    );
}

#[test]
fn morokuma_run_reaches_a_well() {
    let saddle = Array1::zeros(6);
    let masses = Array1::from(vec![1.0, 1.0]);
    let seed = Array1::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let mut session = IrcSession::from_surface(
        IrcConfig::default()
            .with_dx(0.15)
            .with_force_tol(0.05)
            .with_kind(IrcKind::Morokuma),
        saddle,
        masses,
        seed,
        IrcDirection::Forward,
        &DoubleWell,
    )
    .unwrap();
    let report = session.run(&DoubleWell, 40).unwrap();
    assert!(
        report.at_minimum,
        "force {} arc {}",
        report.max_force, report.arc
    );
    assert!(
        (session.position()[0].abs() - 1.0).abs() < 0.25,
        "x={}",
        session.position()[0]
    );
    assert!(report.energy < 0.1, "energy {}", report.energy);
}

#[test]
fn run_reaches_a_well() {
    for kind in [IrcKind::SellaSphere, IrcKind::Gs2] {
        let saddle = Array1::zeros(6);
        let masses = Array1::from(vec![1.0, 1.0]);
        let seed = Array1::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let mut session = IrcSession::from_surface(
            IrcConfig::default()
                .with_dx(0.15)
                .with_force_tol(0.05)
                .with_kind(kind),
            saddle,
            masses,
            seed,
            IrcDirection::Forward,
            &DoubleWell,
        )
        .unwrap();
        let report = session.run(&DoubleWell, 40).unwrap();
        assert!(
            report.at_minimum,
            "{kind:?} force {} arc {}",
            report.max_force, report.arc
        );
        assert!(
            (session.position()[0].abs() - 1.0).abs() < 0.25,
            "{kind:?} x={}",
            session.position()[0]
        );
        assert!(report.energy < 0.1, "{kind:?} energy {}", report.energy);
    }
}

/// Müller–Brown embedded in 6-D: the 2-D PES on (x, y) of atom 0,
/// plus a harmonic well on the dummy coordinates so the 6-D Hessian
/// is positive definite at each minimum.
struct MullerBrown;

const MB_A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
const MB_A_COEF: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
const MB_B: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
const MB_C: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
const MB_X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
const MB_Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];
const MB_K: f64 = 2.0;

impl PointSurface for MullerBrown {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (px, py) = (x[0], x[1]);
        let mut energy = 0.0;
        let mut gx = 0.0;
        let mut gy = 0.0;
        for i in 0..4 {
            let dx = px - MB_X0[i];
            let dy = py - MB_Y0[i];
            let e =
                MB_A[i] * (MB_A_COEF[i] * dx * dx + MB_B[i] * dx * dy + MB_C[i] * dy * dy).exp();
            energy += e;
            gx += e * (2.0 * MB_A_COEF[i] * dx + MB_B[i] * dy);
            gy += e * (MB_B[i] * dx + 2.0 * MB_C[i] * dy);
        }
        let mut g = Array1::zeros(x.len());
        g[0] = gx;
        g[1] = gy;
        for i in 2..x.len() {
            energy += 0.5 * MB_K * x[i] * x[i];
            g[i] = MB_K * x[i];
        }
        Ok((energy, g))
    }
}

fn fd_lowest_curvature(surface: &MullerBrown, x: ArrayView1<f64>, dr: f64) -> f64 {
    let (_, g0) = surface.eval(x).unwrap();
    let n = x.len();
    let mut h = ndarray::Array2::<f64>::zeros((n, n));
    for i in 0..n {
        let mut xp = x.to_owned();
        xp[i] += dr;
        let (_, gp) = surface.eval(xp.view()).unwrap();
        for j in 0..n {
            h[(j, i)] = (gp[j] - g0[j]) / dr;
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let s = 0.5 * (h[(i, j)] + h[(j, i)]);
            h[(i, j)] = s;
            h[(j, i)] = s;
        }
    }
    struct Dense(ndarray::Array2<f64>);
    impl rgmin::ApplyHessian for Dense {
        fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
            self.0.dot(&v)
        }
    }
    let seed = Array1::from(vec![1.0, 0.3, 0.1, 0.0, 0.0, 0.0]);
    rgmin::lowest_eigenpair(&Dense(h), x, seed.view(), 6)
        .expect("Lanczos on a non-empty seed")
        .value
}

fn roll_branch(kind: IrcKind, direction: IrcDirection) -> (Array1<f64>, f64, f64, f64, bool) {
    let mut saddle = Array1::zeros(6);
    saddle[0] = -0.822;
    saddle[1] = 0.624;
    let masses = Array1::from(vec![1.0, 1.0]);
    let seed = Array1::from(vec![1.0, 0.2, 0.0, 0.0, 0.0, 0.0]);
    let mut session = IrcSession::from_surface(
        IrcConfig::default()
            .with_dx(0.1)
            .with_force_tol(0.05)
            .with_max_inner(10)
            .with_kind(kind),
        saddle,
        masses,
        seed,
        direction,
        &MullerBrown,
    )
    .unwrap();
    let report = session.run(&MullerBrown, 80).unwrap();
    let x = session.position().to_owned();
    let curv = fd_lowest_curvature(&MullerBrown, x.view(), 1e-4);
    (x, report.energy, curv, report.arc, report.at_minimum)
}

#[test]
fn muller_brown_both_ways_ends_at_minima_with_positive_curvature() {
    for kind in [IrcKind::SellaSphere, IrcKind::Gs2] {
        muller_brown_both_ways(kind);
    }
}

fn muller_brown_both_ways(kind: IrcKind) {
    let (xf, ef, cf, af, minf) = roll_branch(kind, IrcDirection::Forward);
    let (xr, er, cr, ar, minr) = roll_branch(kind, IrcDirection::Reverse);
    let sep = ((xf[0] - xr[0]) * (xf[0] - xr[0]) + (xf[1] - xr[1]) * (xf[1] - xr[1])).sqrt();
    assert!(
        sep > 0.5,
        "{kind:?} forward ({}, {}) E={ef} arc={af} min={minf} and reverse ({}, {}) E={er} arc={ar} min={minr} must be distinct wells (sep={sep})",
        xf[0],
        xf[1],
        xr[0],
        xr[1]
    );
    for (label, x, energy, curv, arc) in [("forward", xf, ef, cf, af), ("reverse", xr, er, cr, ar)]
    {
        assert!(
            curv > 0.0,
            "{kind:?} {label} ended at ({}, {}) E={energy} arc={arc} lambda_min={curv}",
            x[0],
            x[1]
        );
        assert!(
            energy < -70.0,
            "{kind:?} {label} energy {energy} at ({}, {}) arc={arc} is not a Muller-Brown well",
            x[0],
            x[1]
        );
    }
}

fn mw_step_on_sphere(masses: &Array1<f64>, dx: f64, from: &Array1<f64>, to: &Array1<f64>) -> bool {
    let s = to - from;
    let tr = IrcTrust::from_atom_masses(Array1::zeros(s.len()), masses.as_slice().unwrap(), dx);
    tr.on_bound(&s, 1e-8)
}

/// The Sella set: `||sqrt(m) (x_k - x_{k-1})|| = dx`.
/// The mode lives on both atoms so unequal masses make the Euclidean
/// sphere of radius `dx` a different set.
#[test]
fn accepted_points_sit_on_the_mw_sphere() {
    let saddle = Array1::zeros(6);
    let masses = Array1::from(vec![1.0, 16.0]);
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    mode[3] = 1.0;
    let dx = 0.2;
    let cfg = IrcConfig::default()
        .with_dx(dx)
        .with_force_tol(1e-3)
        .with_kind(IrcKind::SellaSphere);
    let mut session = IrcSession::new(
        cfg,
        saddle.clone(),
        masses.clone(),
        mode,
        IrcDirection::Forward,
    )
    .unwrap();

    let x0 = session.position().to_owned();
    let _ = session.step(&DoubleWell).unwrap();
    let x1 = session.position().to_owned();
    assert!(
        mw_step_on_sphere(&masses, dx, &x0, &x1),
        "kick left the MW-sphere: from={x0:?} to={x1:?}"
    );

    let _ = session.step(&DoubleWell).unwrap();
    let x2 = session.position().to_owned();
    assert!(
        mw_step_on_sphere(&masses, dx, &x1, &x2),
        "inner step left the MW-sphere about the last accepted point: from={x1:?} to={x2:?}"
    );
}

/// The Gonzalez and Schlegel set, J. Chem. Phys. 90, 2154 (1989), Eq. 3:
/// with `q = sqrt(m) x`, the pivot `q_k - (dx / 2) g_q / |g_q|` and
/// `||q_{k+1} - pivot|| = dx / 2`, where `g_q = g / sqrt(m)`. The first pivot
/// is `dx / 2` from the saddle along the mass-weighted mode `u`, so the
/// first point is the minimum on the sphere through the saddle and the
/// kick `dx u`. That point leaves the radius-`dx` sphere about the saddle,
/// the Sella set. The tolerance is the session's own on-sphere test.
#[test]
fn gs2_points_sit_on_the_mw_sphere_about_the_pivot() {
    let saddle = Array1::zeros(6);
    let masses: Array1<f64> = Array1::from(vec![1.0, 16.0]);
    let sqrtm = Array1::from_iter((0..6).map(|i| masses[i / 3].sqrt()));
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    mode[3] = 1.0;
    let dx = 0.2;
    let mut session = IrcSession::new(
        IrcConfig::default()
            .with_dx(dx)
            .with_force_tol(1e-3)
            .with_kind(IrcKind::Gs2),
        saddle.clone(),
        masses.clone(),
        mode.clone(),
        IrcDirection::Forward,
    )
    .unwrap();
    let mw_norm = |v: &Array1<f64>| (v * &sqrtm).dot(&(v * &sqrtm)).sqrt();

    let u = &mode * &sqrtm / mw_norm(&mode);
    let first_pivot = &saddle + &(&u * (0.5 * dx) / &sqrtm);
    let _ = session.step(&DoubleWell).unwrap();
    let x1 = session.position().to_owned();
    let r1 = mw_norm(&(&x1 - &first_pivot));
    assert!(
        (r1 - 0.5 * dx).abs() <= 1e-8,
        "first point {x1:?} is {r1} from the first pivot {first_pivot:?}"
    );
    assert!(
        !mw_step_on_sphere(&masses, dx, &saddle, &x1),
        "first point {x1:?} sits on the radius-dx sphere about the saddle"
    );

    let (_, g1) = DoubleWell.eval(x1.view()).unwrap();
    let g_q = &g1 / &sqrtm;
    let pivot = &x1 - &(&g_q * (0.5 * dx / g_q.dot(&g_q).sqrt()) / &sqrtm);
    let _ = session.step(&DoubleWell).unwrap();
    let x2 = session.position().to_owned();
    let r2 = mw_norm(&(&x2 - &pivot));
    assert!(
        (r2 - 0.5 * dx).abs() <= 1e-8,
        "second point {x2:?} is {r2} from the pivot {pivot:?}"
    );
}

/// `E = x^T H x / 2` with `H` a chain of equal springs, shifted so that only
/// its lowest eigenvalue `2 - 2 cos(pi / 61) - 0.006` is negative.
struct LongChain {
    calls: AtomicUsize,
    last: usize,
}

const LONG: usize = 60;

impl PointSurface for LongChain {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        if self.calls.fetch_add(1, Relaxed) >= self.last {
            return Err(SaddleError::Surface("stopped".into()));
        }
        let at = |i: usize| x.get(i).copied().unwrap_or(0.0);
        let g = Array1::from_shape_fn(x.len(), |i| {
            (2.0 - 0.006) * x[i] - at(i.wrapping_sub(1)) - at(i + 1)
        });
        Ok((0.5 * x.dot(&g), g))
    }
}

fn launch_on_the_long_chain(surface: &LongChain) -> Result<IrcSession, SaddleError> {
    IrcSession::from_surface(
        IrcConfig::default().with_dx(0.1).with_max_inner(0),
        Array1::zeros(LONG),
        Array1::ones(LONG / 3),
        Array1::from_shape_fn(LONG, |i| 1.0 + ((i * 31) % 17) as f64),
        IrcDirection::Forward,
        surface,
    )
}

#[test]
fn a_kick_mode_that_needs_more_vectors_gets_them() {
    let surface = LongChain {
        calls: AtomicUsize::new(0),
        last: usize::MAX,
    };
    let mut session = launch_on_the_long_chain(&surface).unwrap();
    session.step(&surface).unwrap();
    let kick = session.position().to_owned();
    let mode = Array1::from_shape_fn(LONG, |i| {
        rgsafemath_core::sin_certified(std::f64::consts::PI * (i + 1) as f64 / (LONG + 1) as f64)
    });
    let along = kick.dot(&mode).abs() / (kick.dot(&kick) * mode.dot(&mode)).sqrt();
    assert!(along > 0.9999, "the kick has overlap {along} with the mode");
}

#[test]
fn a_surface_that_fails_ends_the_search_for_the_kick_mode() {
    let surface = LongChain {
        calls: AtomicUsize::new(0),
        last: 5,
    };
    let outcome = launch_on_the_long_chain(&surface).map(|_| ());
    assert!(
        matches!(outcome, Err(SaddleError::Surface(_))),
        "{outcome:?}"
    );
    assert!(
        surface.calls.load(Relaxed) <= 13,
        "{} calls",
        surface.calls.load(Relaxed)
    );
}
