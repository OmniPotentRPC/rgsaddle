//! Nichols displacement against i-PI `mintools.nichols`, and index-1
//! searches on a quadratic saddle and on Muller-Brown.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, array};
use rgsaddle::nichols::sym_eigh;
use rgsaddle::{
    HessianUpdate, Index1Config, Index1Session, Index1Status, NicholsMode, PointSurface,
    SaddleError, bofill_update, cap_max_abs, nichols_displacement, nichols_step, powell_update,
};

fn close(got: &[f64], expect: &[f64], tol: f64) {
    assert_eq!(got.len(), expect.len());
    for (i, (a, b)) in got.iter().zip(expect).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "component {i}: {a} differs from {b} by {}",
            (a - b).abs()
        );
    }
}

/// V = -x^2 + y^2. Saddle at the origin, Hessian diag(-2, 2).
struct Quadratic;

impl PointSurface for Quadratic {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let energy = -x[0] * x[0] + x[1] * x[1];
        Ok((energy, array![-2.0 * x[0], 2.0 * x[1]]))
    }
}

fn quadratic_hessian() -> Array2<f64> {
    array![[-2.0, 0.0], [0.0, 2.0]]
}

#[test]
fn nichols_matches_ipi_on_the_same_hessian_and_gradient() {
    // i-PI `nichols(-g, eigh(H), ones, big_step, mode=1)` at e1460fef.
    let h = array![[1.5, 0.3], [0.3, -0.4]];
    let g = array![0.2, -0.5];
    let dx = nichols_displacement(h.view(), g.view(), None, 0.4, NicholsMode::Index1).unwrap();
    close(
        dx.as_slice().unwrap(),
        &[0.016359918200408982, -0.7334696659850035],
        1e-12,
    );

    let positive = array![[0.2, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 4.0]];
    let gp = array![0.1, -0.2, 0.05];
    let dx =
        nichols_displacement(positive.view(), gp.view(), None, 0.3, NicholsMode::Index1).unwrap();
    close(
        dx.as_slice().unwrap(),
        &[
            0.3636363636363637,
            0.19512195121951223,
            -0.014184397163120569,
        ],
        1e-12,
    );

    let two_neg = array![[-3.0, 0.0, 0.0], [0.0, -0.4, 0.0], [0.0, 0.0, 2.0]];
    let gn = array![0.3, -0.1, 0.2];
    let dx =
        nichols_displacement(two_neg.view(), gn.view(), None, 0.5, NicholsMode::Index1).unwrap();
    close(
        dx.as_slice().unwrap(),
        &[
            0.14634146341463417,
            0.18181818181818185,
            -0.06779661016949153,
        ],
        1e-12,
    );
}

#[test]
fn the_spectrum_of_a_hessian_does_not_depend_on_its_unit() {
    // Eigenvalues scale and 3 scale, along (1, -1) and (1, 1).
    for scale in [1e-20, 1.0, 1e20] {
        let h = array![[2.0 * scale, scale], [scale, 2.0 * scale]];
        let (values, vectors) = sym_eigh(h.view()).unwrap();
        close(&[values[0] / scale, values[1] / scale], &[1.0, 3.0], 1e-14);
        assert!((vectors[(0, 0)] + vectors[(1, 0)]).abs() < 1e-14);
        assert!((vectors[(0, 1)] - vectors[(1, 1)]).abs() < 1e-14);
    }
}

#[test]
fn nichols_on_a_supplied_spectrum_matches_ipi() {
    // Same mixed Hessian, with the spectrum i-PI's eigh produced, so
    // the comparison does not depend on the solver of this crate.
    let evals = array![-0.44624294225856376, 1.5462429422585637];
    let evecs = array![
        [0.15234391170286127, -0.9883275431591851],
        [-0.9883275431591851, -0.15234391170286127]
    ];
    let g = array![0.2, -0.5];
    let dx = nichols_step(
        g.view(),
        evals.view(),
        evecs.view(),
        None,
        0.4,
        NicholsMode::Index1,
    )
    .unwrap();
    close(
        dx.as_slice().unwrap(),
        &[0.016359918200408982, -0.7334696659850035],
        1e-12,
    );
}

#[test]
fn minimize_nichols_uses_the_trust_radius() {
    let h = quadratic_hessian();
    let g = array![-0.8, -0.6];
    let dx = nichols_displacement(h.view(), g.view(), None, 0.2, NicholsMode::Minimize).unwrap();
    close(dx.as_slice().unwrap(), &[0.2, 0.075], 1e-12);
}

#[test]
fn mass_weighted_nichols_matches_ipi() {
    let h = quadratic_hessian();
    let g = array![-0.8, -0.6];
    let masses = array![2.0, 8.0];
    let dx = nichols_displacement(
        h.view(),
        g.view(),
        Some(masses.view()),
        1.0,
        NicholsMode::Index1,
    )
    .unwrap();
    close(
        dx.as_slice().unwrap(),
        &[-0.4923076923076925, 0.17142857142857146],
        1e-12,
    );
}

#[test]
fn an_overflowing_update_is_refused_and_leaves_the_hessian_alone() {
    let step = array![1.0, 1.0];
    let dg = array![1.5e308, 1.5e308];
    let seed = array![[1.0, 0.0], [0.0, 1.0]];

    let mut powell = seed.clone();
    assert!(matches!(
        powell_update(&mut powell, step.view(), dg.view()),
        Err(SaddleError::NonFinite(_))
    ));
    assert_eq!(powell, seed);

    let mut bofill = seed.clone();
    assert!(matches!(
        bofill_update(&mut bofill, step.view(), dg.view()),
        Err(SaddleError::NonFinite(_))
    ));
    assert_eq!(bofill, seed);
}

#[test]
fn an_overflowing_step_norm_is_refused_and_leaves_the_hessian_alone() {
    let step = array![1e155, 0.0];
    let dg = array![0.0, 1e153];
    let seed = Array2::<f64>::zeros((2, 2));

    let mut powell = seed.clone();
    assert!(matches!(
        powell_update(&mut powell, step.view(), dg.view()),
        Err(SaddleError::NonFinite(_))
    ));
    assert_eq!(powell, seed);

    let mut bofill = seed.clone();
    assert!(matches!(
        bofill_update(&mut bofill, step.view(), dg.view()),
        Err(SaddleError::NonFinite(_))
    ));
    assert_eq!(bofill, seed);
}

#[test]
fn an_overflowing_bofill_residual_norm_is_refused() {
    let step = array![1.0, 0.0];
    let dg = array![1e150, 1e155];
    let seed = Array2::<f64>::eye(2);
    let mut h = seed.clone();

    assert!(matches!(
        bofill_update(&mut h, step.view(), dg.view()),
        Err(SaddleError::NonFinite(_))
    ));
    assert_eq!(h, seed);
}

#[test]
fn an_overflowing_bofill_denominator_is_refused() {
    let step = array![1e5, 0.0];
    let dg = array![1e148, 1e150];
    let seed = Array2::<f64>::eye(2);
    let mut h = seed.clone();

    assert!(matches!(
        bofill_update(&mut h, step.view(), dg.view()),
        Err(SaddleError::NonFinite(_))
    ));
    assert_eq!(h, seed);
}

#[test]
fn powell_and_bofill_match_the_reference_update() {
    let step = array![0.2, -0.1];
    let dg = array![-0.05, 0.4];
    let mut powell = array![[2.0, 0.1], [0.1, 3.0]];
    powell_update(&mut powell, step.view(), dg.view()).unwrap();
    close(
        powell.as_slice().unwrap(),
        &[0.9760000000000002, 2.452, 2.452, 0.9040000000000004],
        1e-12,
    );

    let mut bofill = array![[2.0, 0.1], [0.1, 3.0]];
    bofill_update(&mut bofill, step.view(), dg.view()).unwrap();
    close(
        bofill.as_slice().unwrap(),
        &[
            0.81497756097561,
            2.129955121951219,
            2.129955121951219,
            0.25991024390243966,
        ],
        1e-12,
    );
}

#[test]
fn trust_cap_limits_the_quadratic_step() {
    let config = Index1Config::default()
        .with_update(HessianUpdate::Bofill)
        .with_trust_radius(0.2)
        .with_force_tol(1e-10);
    let mut session =
        Index1Session::new(config, array![0.4, -0.3], Some(quadratic_hessian()), None).unwrap();
    let report = session.step(&Quadratic).unwrap();
    assert!(
        (report.max_step - 0.2).abs() < 1e-8,
        "step norm {}",
        report.max_step
    );
    close(
        session.position().as_slice().unwrap(),
        &[0.25344335044460476, -0.16390757379230437],
        1e-8,
    );
}

fn quadratic_converges(update: HessianUpdate, hessian: Option<Array2<f64>>) {
    let config = Index1Config::default()
        .with_update(update)
        .with_trust_radius(0.2)
        .with_force_tol(1e-8)
        .with_fd_dr(1e-5)
        .with_mode(NicholsMode::Index1);
    let mut session = Index1Session::new(config, array![0.4, -0.3], hessian, None).unwrap();
    let report = session.run(&Quadratic, 20).unwrap();
    assert_eq!(report.status, Index1Status::Converged, "{update:?}");
    close(session.position().as_slice().unwrap(), &[0.0, 0.0], 1e-6);
    assert!(report.curvature < -1.0, "curvature {}", report.curvature);
}

#[test]
fn quadratic_saddle_with_bofill_and_powell() {
    quadratic_converges(HessianUpdate::Bofill, Some(quadratic_hessian()));
    quadratic_converges(HessianUpdate::Powell, Some(quadratic_hessian()));
    quadratic_converges(HessianUpdate::Bofill, None);
}

const MB_A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
const MB_AA: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
const MB_B: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
const MB_C: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
const MB_X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
const MB_Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];

fn muller_brown(x: f64, y: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let mut energy = 0.0;
    let mut gx = 0.0;
    let mut gy = 0.0;
    let mut hxx = 0.0;
    let mut hyy = 0.0;
    let mut hxy = 0.0;
    for i in 0..4 {
        let dx = x - MB_X0[i];
        let dy = y - MB_Y0[i];
        let exponent = MB_AA[i] * dx * dx + MB_B[i] * dx * dy + MB_C[i] * dy * dy;
        let weight = MB_A[i] * exponent.exp();
        let px = 2.0 * MB_AA[i] * dx + MB_B[i] * dy;
        let py = MB_B[i] * dx + 2.0 * MB_C[i] * dy;
        energy += weight;
        gx += weight * px;
        gy += weight * py;
        hxx += weight * (px * px + 2.0 * MB_AA[i]);
        hyy += weight * (py * py + 2.0 * MB_C[i]);
        hxy += weight * (px * py + MB_B[i]);
    }
    (energy, [gx, gy], [[hxx, hxy], [hxy, hyy]])
}

struct MullerBrown;

impl PointSurface for MullerBrown {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (energy, g, _) = muller_brown(x[0], x[1]);
        Ok((energy, array![g[0], g[1]]))
    }
}

fn mb_hessian(x: f64, y: f64) -> Array2<f64> {
    let (_, _, h) = muller_brown(x, y);
    array![[h[0][0], h[0][1]], [h[1][0], h[1][1]]]
}

fn mb_index(x: f64, y: f64) -> i32 {
    let h = mb_hessian(x, y);
    let tr = h[(0, 0)] + h[(1, 1)];
    let det = h[(0, 0)] * h[(1, 1)] - h[(0, 1)] * h[(1, 0)];
    let disc = (tr * tr - 4.0 * det).sqrt();
    let low = 0.5 * (tr - disc);
    let high = 0.5 * (tr + disc);
    i32::from(low < 0.0) + i32::from(high < 0.0)
}

#[test]
fn muller_brown_gradient_matches_a_central_difference() {
    let (_, g, h) = muller_brown(-0.7, 0.5);
    let dr = 1e-6;
    let (ep, _, _) = muller_brown(-0.7 + dr, 0.5);
    let (em, _, _) = muller_brown(-0.7 - dr, 0.5);
    assert!(((ep - em) / (2.0 * dr) - g[0]).abs() < 1e-4);
    let (_, gp, _) = muller_brown(-0.7 + dr, 0.5);
    let (_, gm, _) = muller_brown(-0.7 - dr, 0.5);
    assert!(((gp[1] - gm[1]) / (2.0 * dr) - h[1][0]).abs() < 1e-3);
}

struct Counted<S> {
    inner: S,
    calls: AtomicUsize,
}

impl<S: PointSurface> PointSurface for Counted<S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.eval(x)
    }
}

/// The previous session: i-PI Nichols shift, max-abs cap, Bofill.
fn nichols_bofill_calls(start: [f64; 2], trust: f64, force_tol: f64) -> (usize, [f64; 2]) {
    let surface = Counted {
        inner: MullerBrown,
        calls: AtomicUsize::new(0),
    };
    let mut x = array![start[0], start[1]];
    let mut hessian = mb_hessian(start[0], start[1]);
    let mut gradient = {
        let (_, g) = surface.eval(x.view()).unwrap();
        g
    };
    for _ in 0..40 {
        let max_force = gradient.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_force <= force_tol {
            break;
        }
        let mut dx = nichols_displacement(
            hessian.view(),
            gradient.view(),
            None,
            trust,
            NicholsMode::Index1,
        )
        .unwrap();
        cap_max_abs(&mut dx, trust).unwrap();
        let x_new = &x + &dx;
        let (_, g_new) = surface.eval(x_new.view()).unwrap();
        let dg = &g_new - &gradient;
        bofill_update(&mut hessian, dx.view(), dg.view()).unwrap();
        x = x_new;
        gradient = g_new;
    }
    (surface.calls.load(Ordering::Relaxed), [x[0], x[1]])
}

fn prfo_bofill_calls(start: [f64; 2], trust: f64, force_tol: f64) -> (usize, [f64; 2]) {
    let surface = Counted {
        inner: MullerBrown,
        calls: AtomicUsize::new(0),
    };
    let config = Index1Config::default()
        .with_update(HessianUpdate::Bofill)
        .with_trust_radius(trust)
        .with_force_tol(force_tol)
        .with_fd_dr(1e-4)
        .with_mode(NicholsMode::Index1);
    let h0 = mb_hessian(start[0], start[1]);
    let mut session =
        Index1Session::new(config, array![start[0], start[1]], Some(h0), None).unwrap();
    let report = session.run(&surface, 40).unwrap();
    assert_eq!(report.status, Index1Status::Converged);
    let x = session.position();
    (surface.calls.load(Ordering::Relaxed), [x[0], x[1]])
}

#[test]
fn partitioned_rfo_does_not_add_oracle_calls() {
    // Same starts, trust radius, and tolerance as the saddle search.
    // The restricted-step partition has to keep the saddle and must
    // not spend more surface evaluations than the Nichols shift.
    for start in [[-0.7, 0.5], [0.3, 0.4]] {
        let (nichols_calls, nichols_x) = nichols_bofill_calls(start, 0.15, 1e-6);
        let (prfo_calls, prfo_x) = prfo_bofill_calls(start, 0.15, 1e-6);
        assert_eq!(mb_index(nichols_x[0], nichols_x[1]), 1, "nichols {start:?}");
        assert_eq!(mb_index(prfo_x[0], prfo_x[1]), 1, "prfo {start:?}");
        assert!(
            prfo_calls <= nichols_calls,
            "{start:?}: partitioned RFO used {prfo_calls} calls, Nichols used {nichols_calls}"
        );
    }
}

fn find_muller_saddle(update: HessianUpdate, start: [f64; 2], target: [f64; 2]) {
    let config = Index1Config::default()
        .with_update(update)
        .with_trust_radius(0.15)
        .with_force_tol(1e-6)
        .with_fd_dr(1e-4)
        .with_mode(NicholsMode::Index1);
    let h0 = mb_hessian(start[0], start[1]);
    let mut session =
        Index1Session::new(config, array![start[0], start[1]], Some(h0), None).unwrap();
    let report = session.run(&MullerBrown, 40).unwrap();
    assert_eq!(
        report.status,
        Index1Status::Converged,
        "{update:?} from {start:?} force {}",
        report.max_force
    );
    let x = session.position();
    assert!(
        (x[0] - target[0]).abs() < 1e-4 && (x[1] - target[1]).abs() < 1e-4,
        "{update:?} landed at {x:?}, target {target:?}"
    );
    assert_eq!(mb_index(x[0], x[1]), 1, "{update:?} index at {x:?}");
    assert!(report.curvature < 0.0, "curvature {}", report.curvature);
}

#[test]
fn muller_brown_saddles() {
    // Literature saddles. The starts are displaced; the session has
    // to walk there. TS1 separates the left and middle basins, TS2
    // the middle and right.
    let ts1 = [-0.82200156, 0.62431280];
    let ts2 = [0.21248658, 0.29298833];
    for update in [HessianUpdate::Bofill, HessianUpdate::Powell] {
        find_muller_saddle(update, [-0.7, 0.5], ts1);
        find_muller_saddle(update, [0.3, 0.4], ts2);
    }
}
