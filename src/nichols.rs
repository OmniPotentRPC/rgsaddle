//! Index-1 Newton: the Nichols displacement and the Hessian updates
//! that go with a saddle search.
//!
//! The displacement and the Powell update follow i-PI
//! `ipi/utils/mintools.py` (`nichols`, `Powell`) under the MIT option
//! of i-PI's dual MIT/GPL license.
//!
//! Copyright (C) 2013, Joshua More and Michele Ceriotti
//! Algorithms implemented by Michele Ceriotti and Benjamin Helfrecht, 2015
//!
//! The level shift is Nichols, Taylor, Schmidt, and Simons, *J. Chem.
//! Phys.* 92 (1990) 340-346, <https://doi.org/10.1063/1.458435>, with
//! the local quadratic strategies of Simons and Nichols, *Int. J.
//! Quantum Chem.* 38 (S24) (1990) 263-276,
//! <https://doi.org/10.1002/qua.560382427>.
//! Powell's symmetric update is Fletcher, *Practical Methods of
//! Optimization*, 2nd ed. (1987).
//! Bofill's mix of that update with the symmetric rank-one term is
//! Bofill, *J. Comput. Chem.* 15 (1994) 1-11,
//! <https://doi.org/10.1002/jcc.540150102>.
//!
//! rgmin's Banerjee RFO minimizes a scalar and accepts a step only
//! when the value falls. An index-1 step climbs the lowest mode, so
//! the displacement here is the Nichols shift on the supplied
//! spectrum rather than that minimizer.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

pub use rgmin::RigidMode;

use crate::climbed_mode::ClimbedMode;
use crate::edge::Metered;
use crate::eigensolve::faer_eigh;
use crate::error::SaddleError;
use crate::linalg::finite_difference_hessian;
use crate::minmode::{FiniteDifference, PointSurface};
use crate::search_end::{EndCheck, Ground, Motions, Place, Rigid, SearchEnd, settle_end};
use crate::sparse_hessian::{SparseHessianOpts, SparsityPattern, prefactor_hessian};

/// Which stationary point the Nichols shift is aimed at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NicholsMode {
    /// Level shift for a minimum. `trust_radius` bounds the step in
    /// the eigenbasis, as i-PI `nichols(..., mode=0)`.
    Minimize,
    /// Index-1 saddle: climb the lowest mode, descend the rest.
    /// i-PI `nichols(..., mode=1)`. The trust radius does not enter
    /// this shift; [`Index1Session`] caps the Cartesian step.
    Index1,
}

/// How [`Index1Session`] advances the Cartesian energy Hessian.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HessianUpdate {
    /// Powell symmetric Broyden (i-PI `Powell`).
    Powell,
    /// Bofill mix of Powell and the symmetric rank-one update.
    #[default]
    Bofill,
}

/// Stepping controls for [`Index1Session`].
///
/// The struct is non-exhaustive. Set [`Self::sparse_pattern`] with
/// [`Self::with_sparse_pattern`]. The seed stays dense unless that
/// builder is used.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Index1Config {
    /// Quasi-Newton formula used to update the Cartesian Hessian after each step.
    pub update: HessianUpdate,
    /// Stationary-point target (`Index1` saddle or `Minimize`).
    pub mode: NicholsMode,
    /// Euclidean bound on the Cartesian step.
    pub trust_radius: f64,
    /// Stop when every |gradient| component is at or under this.
    pub force_tol: f64,
    /// Central-difference step used when no Hessian was supplied.
    pub fd_dr: f64,
    /// Atom sparsity for the seed Hessian.
    ///
    /// `None` keeps the dense central-difference seed. A pattern is
    /// used only when no Hessian was supplied. The width is `fd_dr`.
    pub sparse_pattern: Option<SparsityPattern>,
    /// Motions of the whole system that an index-1 step does not climb.
    ///
    /// A turn of a free cluster has a curvature with the size of the force
    /// and can be the lowest mode. A search that climbs it ends at a minimum
    /// or not at all. `None` reads those motions from the forces: the turns
    /// and shifts when the forces have no part along them, else the shifts
    /// when they have none along those, else no motion. Set a mode when the
    /// forces are too noisy for that. A mode other than [`RigidMode::Off`]
    /// needs three coordinates and one mass per atom.
    pub rigid: Option<RigidMode>,
    /// One byte per coordinate, nonzero for one that stays where it is. The
    /// session drops the force on it, and only the rigid motions that leave
    /// it in place count as such. `None` moves every coordinate.
    pub frozen: Option<Vec<u8>>,
    /// Look at the surface where the force is gone, and do not call a minimum
    /// converged. `None` stops at the force alone. A search with
    /// [`NicholsMode::Minimize`] has no such check.
    pub end_check: Option<EndCheck>,
}

with_setters!(Index1Config {
    with_update => update: val HessianUpdate,
    with_mode => mode: val NicholsMode,
    with_trust_radius => trust_radius: val f64,
    with_force_tol => force_tol: val f64,
    with_fd_dr => fd_dr: val f64,
    with_sparse_pattern => sparse_pattern: opt SparsityPattern,
    with_rigid => rigid: opt RigidMode,
    with_frozen => frozen: opt Vec<u8>,
    with_end_check => end_check: opt EndCheck,
});

impl Default for Index1Config {
    fn default() -> Self {
        Self {
            update: HessianUpdate::Bofill,
            mode: NicholsMode::Index1,
            trust_radius: 0.2,
            force_tol: 1e-5,
            fd_dr: 1e-4,
            sparse_pattern: None,
            rigid: None,
            frozen: None,
            end_check: Some(EndCheck::default()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Outcome of one [`Index1Session`] step.
pub enum Index1Status {
    /// Largest absolute gradient component still exceeds `force_tol`, or the
    /// search has ended at a minimum. In the second case no further step
    /// moves it: see [`Index1Session::end`], which tells the two apart.
    Running,
    /// Every absolute gradient component is at or below `force_tol`, and the
    /// point is not known to be a minimum: see [`Index1Session::end`].
    Converged,
}

#[derive(Clone, Debug)]
/// Diagnostics returned by [`Index1Session::step`] and [`Index1Session::run`].
pub struct Index1Report {
    /// Whether this step is still running or has converged. A loop on it
    /// needs a limit or [`Index1Session::end`], since a search that ends at a
    /// minimum does not converge.
    pub status: Index1Status,
    /// Largest absolute force component, in the host's force units.
    pub max_force: f64,
    /// Lowest eigenvalue of the Hessian that produced this step.
    pub curvature: f64,
    /// Number of steps taken.
    pub iteration: usize,
    /// Euclidean length of the Cartesian step just taken. Zero when
    /// the gradient was already under `force_tol`.
    pub max_step: f64,
}

/// Eigenvalues of the symmetric part of a Hessian in ascending order, and the
/// eigenvectors as columns.
///
/// This is [`faer_eigh`] for a Hessian with at least one coordinate.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `hessian` is empty or not square, and the errors
/// of [`faer_eigh`].
pub fn sym_eigh(hessian: ArrayView2<f64>) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    if hessian.is_empty() || !hessian.is_square() {
        return Err(SaddleError::Shape(
            "Hessian must be square and nonempty".into(),
        ));
    }
    faer_eigh(&hessian.to_owned())
}

fn sort_spectrum(
    evals: Array1<f64>,
    evecs: Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), SaddleError> {
    let nmode = evals.len();
    let mut order: Vec<usize> = (0..nmode).collect();
    order.sort_by(|&i, &j| {
        evals[i]
            .partial_cmp(&evals[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let sorted_evals = Array1::from_iter(order.iter().map(|&k| evals[k]));
    let mut sorted = Array2::<f64>::zeros((evecs.nrows(), nmode));
    for (col, &k) in order.iter().enumerate() {
        sorted.column_mut(col).assign(&evecs.column(k));
    }
    Ok((sorted_evals, sorted))
}

pub(crate) fn masses_or_ones(
    n: usize,
    masses: Option<ArrayView1<f64>>,
) -> Result<Array1<f64>, SaddleError> {
    match masses {
        None => Ok(Array1::ones(n)),
        Some(m) => {
            if m.len() != n {
                return Err(SaddleError::Shape(
                    "masses must match the gradient length".into(),
                ));
            }
            if m.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(SaddleError::Invalid(
                    "masses must be positive and finite".into(),
                ));
            }
            Ok(m.to_owned())
        }
    }
}

/// Nichols displacement from a spectrum.
///
/// `gradient` is the Cartesian energy gradient. i-PI passes forces,
/// the negation of this vector. `evecs` is row-major with eigenvectors
/// in the columns; it may be rectangular when the host has dropped
/// external modes (`n` by `n - m` in i-PI). `evals` and the columns
/// are the eigenpairs of the mass-weighted Hessian. `masses` is the
/// per-coordinate mass; pass `None` for unit masses.
///
/// For [`NicholsMode::Index1`] the returned step is i-PI `nichols`
/// with `mode=1`: `trust_radius` is ignored. For
/// [`NicholsMode::Minimize`] `trust_radius` is i-PI `big_step`.
pub fn nichols_step(
    gradient: ArrayView1<f64>,
    evals: ArrayView1<f64>,
    evecs: ArrayView2<f64>,
    masses: Option<ArrayView1<f64>>,
    trust_radius: f64,
    mode: NicholsMode,
) -> Result<Array1<f64>, SaddleError> {
    let n = gradient.len();
    let nmode = evals.len();
    if n == 0 || evecs.nrows() != n || evecs.ncols() != nmode || nmode == 0 {
        return Err(SaddleError::Shape(
            "gradient, eigenvalues, and eigenvector columns must agree".into(),
        ));
    }
    if gradient.iter().any(|v| !v.is_finite()) || evals.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Nichols spectrum"));
    }
    if mode == NicholsMode::Index1 && nmode < 2 {
        return Err(SaddleError::Shape(
            "an index-1 Nichols step needs two or more modes".into(),
        ));
    }
    if mode == NicholsMode::Minimize && !(trust_radius.is_finite() && trust_radius > 0.0) {
        return Err(SaddleError::Invalid(
            "minimize Nichols step needs a positive finite trust radius".into(),
        ));
    }
    let mass = masses_or_ones(n, masses)?;
    let (evals, evecs) = sort_spectrum(evals.to_owned(), evecs.to_owned())?;

    // f_mw = F / sqrt(m), F = -gradient. g_E = -W^T f_mw.
    let mut g_e = Array1::<f64>::zeros(nmode);
    for k in 0..nmode {
        let mut acc = 0.0;
        for i in 0..n {
            let f_mw = -gradient[i] / mass[i].sqrt();
            acc += f_mw * evecs[(i, k)];
        }
        g_e[k] = -acc;
    }

    let (alpha, lamb) = match mode {
        NicholsMode::Minimize => {
            let mut dx_e = eigen_step(1.0, 0.0, &g_e, &evals)?;
            let norm2 = dx_e.dot(&dx_e);
            if evals[0] < 0.0 || norm2 > trust_radius * trust_radius {
                let lamb = evals[0] - (g_e[0] / trust_radius).abs();
                dx_e = eigen_step(1.0, lamb, &g_e, &evals)?;
            }
            return cartesian_step(&evecs, &dx_e, &mass);
        }
        NicholsMode::Index1 => index1_shift(evals[0], evals[1]),
    };
    let dx_e = eigen_step(alpha, lamb, &g_e, &evals)?;
    cartesian_step(&evecs, &dx_e, &mass)
}

fn index1_shift(d0: f64, d1: f64) -> (f64, f64) {
    if d0 > 0.0 {
        if d1 / 2.0 > d0 {
            (1.0, (2.0 * d0 + d1) / 4.0)
        } else {
            ((d1 - d0) / d1, (3.0 * d0 + d1) / 4.0)
        }
    } else if d1 < 0.0 {
        if d1 >= d0 / 2.0 {
            (1.0, (d0 + 2.0 * d1) / 4.0)
        } else {
            ((d0 - d1) / d1, (d0 + 3.0 * d1) / 4.0)
        }
    } else {
        (1.0, (d0 + d1) / 4.0)
    }
}

fn eigen_step(
    alpha: f64,
    lamb: f64,
    g_e: &Array1<f64>,
    evals: &Array1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    let mut dx_e = Array1::<f64>::zeros(g_e.len());
    for k in 0..g_e.len() {
        dx_e[k] = alpha * g_e[k] / (lamb - evals[k]);
    }
    if dx_e.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Nichols eigenstep"));
    }
    Ok(dx_e)
}

fn cartesian_step(
    evecs: &Array2<f64>,
    dx_e: &Array1<f64>,
    mass: &Array1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    let n = evecs.nrows();
    let mut dx = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut acc = 0.0;
        for k in 0..dx_e.len() {
            acc += evecs[(i, k)] * dx_e[k];
        }
        dx[i] = acc / mass[i].sqrt();
    }
    if dx.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Nichols step"));
    }
    Ok(dx)
}

/// Nichols displacement from a Cartesian energy Hessian and gradient.
///
/// The Hessian is mass-weighted, diagonalized, and passed to
/// [`nichols_step`]. Unit masses leave the matrix unchanged. The
/// result matches i-PI `nichols` on that spectrum.
pub fn nichols_displacement(
    hessian: ArrayView2<f64>,
    gradient: ArrayView1<f64>,
    masses: Option<ArrayView1<f64>>,
    trust_radius: f64,
    mode: NicholsMode,
) -> Result<Array1<f64>, SaddleError> {
    let n = gradient.len();
    if hessian.nrows() != n || hessian.ncols() != n {
        return Err(SaddleError::Shape(
            "Hessian must be square and match the gradient".into(),
        ));
    }
    let mass = masses_or_ones(n, masses)?;
    let weighted = mass_weight(hessian, &mass)?;
    let (evals, evecs) = sym_eigh(weighted.view())?;
    nichols_step(
        gradient,
        evals.view(),
        evecs.view(),
        Some(mass.view()),
        trust_radius,
        mode,
    )
}

pub(crate) fn mass_weight(
    hessian: ArrayView2<f64>,
    mass: &Array1<f64>,
) -> Result<Array2<f64>, SaddleError> {
    let n = mass.len();
    let mut weighted = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (hessian[(i, j)] + hessian[(j, i)]);
            if !v.is_finite() {
                return Err(SaddleError::NonFinite("Hessian"));
            }
            weighted[(i, j)] = v / (mass[i].sqrt() * mass[j].sqrt());
        }
    }
    Ok(weighted)
}

/// Scale `step` so its largest absolute component is `trust_radius`.
///
/// This is the cap `NicholsOptimizer` applies after `nichols`. A step
/// already inside the cap is unchanged.
pub fn cap_max_abs(step: &mut Array1<f64>, trust_radius: f64) -> Result<(), SaddleError> {
    if !(trust_radius.is_finite() && trust_radius > 0.0) {
        return Err(SaddleError::Invalid(
            "trust radius must be positive and finite".into(),
        ));
    }
    let mut peak = 0.0_f64;
    for v in step.iter() {
        if !v.is_finite() {
            return Err(SaddleError::NonFinite("step"));
        }
        peak = peak.max(v.abs());
    }
    if peak > trust_radius {
        let scale = trust_radius / peak;
        step.mapv_inplace(|v| v * scale);
    }
    Ok(())
}

fn prepare_update(
    h: &Array2<f64>,
    step: ArrayView1<f64>,
    dg: ArrayView1<f64>,
) -> Result<Option<(Array1<f64>, f64)>, SaddleError> {
    let n = step.len();
    if h.nrows() != n || h.ncols() != n || dg.len() != n || n == 0 {
        return Err(SaddleError::Shape(
            "Hessian update vectors must match the Hessian".into(),
        ));
    }
    if step.iter().any(|v| !v.is_finite())
        || dg.iter().any(|v| !v.is_finite())
        || h.iter().any(|v| !v.is_finite())
    {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    let ss = step.dot(&step);
    if !ss.is_finite() {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    // A zero step has no secant pair. i-PI divides by d·d; skipping
    // leaves H unchanged, which is the pair's only finite value.
    if ss < 1e-30 {
        return Ok(None);
    }
    let mut xi = dg.to_owned();
    xi -= &h.dot(&step);
    if xi.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    Ok(Some((xi, ss)))
}

/// Powell symmetric Broyden update of a Cartesian energy Hessian.
///
/// `step` is the Cartesian displacement. `dg` is the change in the
/// energy gradient. i-PI passes the change in the force with the
/// opposite subtraction order, which is this same vector.
///
/// Finite inputs can still overflow. The result is checked, and on
/// [`SaddleError::NonFinite`] `h` keeps its previous value.
pub fn powell_update(
    h: &mut Array2<f64>,
    step: ArrayView1<f64>,
    dg: ArrayView1<f64>,
) -> Result<(), SaddleError> {
    let Some((xi, ss)) = prepare_update(h, step, dg)? else {
        return Ok(());
    };
    let ddi = 1.0 / ss;
    let xix = xi.dot(&step);
    if !xix.is_finite() {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    let n = step.len();
    let mut next = h.clone();
    for i in 0..n {
        for j in 0..n {
            next[(i, j)] +=
                ddi * (xi[i] * step[j] + step[i] * xi[j] - xix * step[i] * step[j] * ddi);
        }
    }
    commit_update(h, next)
}

/// Bofill Hessian update: `(1 - phi)` Powell plus `phi` times the
/// symmetric rank-one term.
///
/// `phi = (s^T xi)^2 / ((s^T s)(xi^T xi))` with `xi = dg - H s`.
///
/// Overflow anywhere in the update returns [`SaddleError::NonFinite`]
/// and leaves `h` unchanged.
pub fn bofill_update(
    h: &mut Array2<f64>,
    step: ArrayView1<f64>,
    dg: ArrayView1<f64>,
) -> Result<(), SaddleError> {
    let Some((xi, ss)) = prepare_update(h, step, dg)? else {
        return Ok(());
    };
    let xixi = xi.dot(&xi);
    if !xixi.is_finite() {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    if xixi < 1e-30 {
        return Ok(());
    }
    let xix = xi.dot(&step);
    let denom = ss * xixi;
    if !denom.is_finite() {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    let phi = (xix * xix) / denom;
    if !phi.is_finite() {
        return Err(SaddleError::NonFinite("Hessian update"));
    }
    let ddi = 1.0 / ss;
    let powell_scale = (1.0 - phi) * ddi;
    let rank_ss = (1.0 - phi) * xix * ddi * ddi;
    let ms = xix / denom;
    let n = step.len();
    let mut next = h.clone();
    for i in 0..n {
        for j in 0..n {
            next[(i, j)] += powell_scale * (xi[i] * step[j] + step[i] * xi[j])
                - rank_ss * step[i] * step[j]
                + ms * xi[i] * xi[j];
        }
    }
    commit_update(h, next)
}

/// Replace `h` with the updated matrix only when every entry is finite. The
/// inputs were finite, so a non-finite entry is an overflow in the update.
fn commit_update(h: &mut Array2<f64>, next: Array2<f64>) -> Result<(), SaddleError> {
    if next.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("Hessian update result"));
    }
    *h = next;
    Ok(())
}

fn check_config(config: &Index1Config, n: usize) -> Result<(), SaddleError> {
    if !(config.trust_radius.is_finite() && config.trust_radius > 0.0) {
        return Err(SaddleError::Invalid(
            "trust radius must be positive and finite".into(),
        ));
    }
    if !(config.force_tol.is_finite() && config.force_tol >= 0.0) {
        return Err(SaddleError::Invalid(
            "force tolerance must be finite and non-negative".into(),
        ));
    }
    if !(config.fd_dr.is_finite() && config.fd_dr > 0.0) {
        return Err(SaddleError::Invalid(
            "finite-difference step must be positive and finite".into(),
        ));
    }
    if let Some(check) = &config.end_check {
        check.validate()?;
    }
    if config.mode == NicholsMode::Index1 && n < 2 {
        return Err(SaddleError::Shape(
            "an index-1 search needs two or more coordinates".into(),
        ));
    }
    Ok(())
}

/// Index-1 (or minimizing) search on one geometry.
///
/// The host owns the loop, as with the band and the minimum-mode
/// session. Each [`Index1Session::step`] diagonalizes the current
/// Cartesian Hessian, takes a restricted-step partitioned RFO
/// displacement, and updates the Hessian with Powell or Bofill.
/// The first step climbs the lowest mode. A later one stays on the mode
/// that the last step climbed while its curvature is negative. A turn or a
/// shift of the whole system is not climbed, see [`Index1Config::rigid`].
/// The trust radius shrinks when the energy changes by less than a
/// quarter of what the rational-function model predicts, and grows when
/// the step sat on the sphere and it changes by at least three quarters
/// of it. For an index-1 step more than four times the prediction shrinks
/// it too, and it grows only up to four thirds of the prediction.
///
/// Where the force is gone an index-1 search looks at the surface once more,
/// for a direction of negative curvature: see [`Index1Config::end_check`].
/// [`Index1Session::end`] has what it found. That takes one or two forces at
/// a saddle as a rule. A search that has ended stays where it is.
///
/// # Examples
///
/// The saddle between minima B and C of the Müller-Brown surface, from
/// a start off the saddle. No Hessian is given, so the first step builds
/// one by central differences.
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgsaddle::{HessianUpdate, Index1Config, Index1Session, Index1Status, PointSurface};
/// use rgsaddle::{SaddleError, SearchEnd};
///
/// # const A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
/// # const XX: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
/// # const XY: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
/// # const YY: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
/// # const X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
/// # const Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];
/// # fn muller_brown(x: f64, y: f64) -> (f64, f64, f64) {
/// #     let (mut e, mut gx, mut gy) = (0.0, 0.0, 0.0);
/// #     for i in 0..4 {
/// #         let (dx, dy) = (x - X0[i], y - Y0[i]);
/// #         let t = A[i] * (XX[i] * dx * dx + XY[i] * dx * dy + YY[i] * dy * dy).exp();
/// #         e += t;
/// #         gx += t * (2.0 * XX[i] * dx + XY[i] * dy);
/// #         gy += t * (XY[i] * dx + 2.0 * YY[i] * dy);
/// #     }
/// #     (e, gx, gy)
/// # }
/// struct MullerBrown;
///
/// impl PointSurface for MullerBrown {
///     fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         let (e, gx, gy) = muller_brown(r[0], r[1]);
///         Ok((e, array![gx, gy]))
///     }
/// }
///
/// let config = Index1Config::default()
///     .with_update(HessianUpdate::Bofill)
///     .with_trust_radius(0.05)
///     .with_force_tol(1e-6);
/// let mut session = Index1Session::new(config, array![0.25, 0.25], None, None)?;
/// let report = session.run(&MullerBrown, 100)?;
///
/// assert_eq!(report.status, Index1Status::Converged);
/// assert_eq!(session.end(), SearchEnd::Saddle);
/// let saddle = session.position();
/// assert!((saddle[0] - 0.21249).abs() < 1e-4 && (saddle[1] - 0.29299).abs() < 1e-4);
/// # Ok::<(), SaddleError>(())
/// ```
pub struct Index1Session {
    config: Index1Config,
    x: Array1<f64>,
    energy: f64,
    gradient: Array1<f64>,
    gradient_valid: bool,
    hessian: Array2<f64>,
    have_hessian: bool,
    masses: Array1<f64>,
    climbed: ClimbedMode,
    trust: f64,
    trust_max: f64,
    iteration: usize,
    /// The last place that still had a force.
    before: Option<Place>,
    end: SearchEnd,
    evaluations: usize,
}

/// The coordinates of an [`Index1Session`] on `surface`.
struct Index1Ground<'a, S> {
    session: &'a Index1Session,
    surface: &'a Metered<'a, S>,
}

impl<S: PointSurface> Ground for Index1Ground<'_, S> {
    fn open(&self, place: &Place) -> Result<Array2<f64>, SaddleError> {
        let n = place.x.len();
        let moves: Vec<usize> = match &self.session.config.frozen {
            Some(frozen) => (0..n).filter(|&k| frozen[k] == 0).collect(),
            None => (0..n).collect(),
        };
        let mut open = Array2::zeros((n, moves.len()));
        for (column, &row) in moves.iter().enumerate() {
            open[(row, column)] = 1.0;
        }
        Ok(open)
    }

    fn go(&self, displacement: Array1<f64>) -> Result<Place, SaddleError> {
        let x = &self.session.x + &displacement;
        let (energy, mut gradient) = self.surface.eval(x.view())?;
        if gradient.len() == x.len() {
            self.session.hold(&mut gradient);
        }
        Ok(Place {
            energy,
            x,
            cell: None,
            gradient,
        })
    }

    fn action(&self, direction: ArrayView1<f64>) -> Result<Option<Array1<f64>>, SaddleError> {
        self.surface
            .hessian_vector(self.session.x.view(), direction)
    }

    fn spent(&self) -> usize {
        self.surface.calls()
    }
}

impl Index1Session {
    /// `hessian` is the Cartesian energy Hessian, or `None` to build
    /// one by central differences on the first step. `masses` is per
    /// coordinate; `None` is unit mass.
    pub fn new(
        config: Index1Config,
        x: Array1<f64>,
        hessian: Option<Array2<f64>>,
        masses: Option<Array1<f64>>,
    ) -> Result<Self, SaddleError> {
        if x.is_empty() {
            return Err(SaddleError::Shape("position must be nonempty".into()));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("position"));
        }
        check_config(&config, x.len())?;
        let masses = masses_or_ones(x.len(), masses.as_ref().map(|m| m.view()))?;
        ClimbedMode::check(&config, masses.view())?;
        let (hessian, have_hessian) = match hessian {
            None => (Array2::<f64>::zeros((x.len(), x.len())), false),
            Some(h) => {
                if h.nrows() != x.len() || h.ncols() != x.len() {
                    return Err(SaddleError::Shape("Hessian must match the position".into()));
                }
                if h.iter().any(|v| !v.is_finite()) {
                    return Err(SaddleError::NonFinite("Hessian"));
                }
                (h, true)
            }
        };
        let trust = config.trust_radius;
        Ok(Self {
            config,
            energy: 0.0,
            gradient: Array1::zeros(x.len()),
            gradient_valid: false,
            hessian,
            have_hessian,
            masses,
            climbed: ClimbedMode::default(),
            trust,
            trust_max: (trust * 4.0).max(trust),
            iteration: 0,
            before: None,
            end: SearchEnd::default(),
            evaluations: 0,
            x,
        })
    }

    /// Cartesian coordinates, length 3N, in the host's length unit.
    pub fn position(&self) -> ArrayView1<'_, f64> {
        self.x.view()
    }

    /// Current Cartesian energy Hessian, or `None` before one is supplied or seeded.
    pub fn hessian(&self) -> Option<ArrayView2<'_, f64>> {
        if self.have_hessian {
            Some(self.hessian.view())
        } else {
            None
        }
    }

    /// Install a square, finite Cartesian energy Hessian matching the position dimension.
    pub fn set_hessian(&mut self, hessian: Array2<f64>) -> Result<(), SaddleError> {
        if hessian.nrows() != self.x.len() || hessian.ncols() != self.x.len() {
            return Err(SaddleError::Shape("Hessian must match the position".into()));
        }
        if hessian.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("Hessian"));
        }
        self.hessian = hessian;
        self.have_hessian = true;
        self.end = SearchEnd::Searching;
        Ok(())
    }

    /// Move the session to `x` and invalidate the cached gradient while keeping the Hessian.
    pub fn set_position(&mut self, x: Array1<f64>) -> Result<(), SaddleError> {
        if x.len() != self.x.len() {
            return Err(SaddleError::Shape("position length must stay fixed".into()));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("position"));
        }
        self.x = x;
        self.gradient_valid = false;
        self.end = SearchEnd::Searching;
        Ok(())
    }

    /// Drop the Hessian, the gradient cache, the climbed mode, and the
    /// grown trust radius at a surface-epoch boundary.
    pub fn reset(&mut self) {
        self.have_hessian = false;
        self.gradient_valid = false;
        self.hessian.fill(0.0);
        self.gradient.fill(0.0);
        self.trust = self.config.trust_radius;
        self.climbed.forget();
        self.before = None;
        self.end = SearchEnd::Searching;
    }

    /// Change or turn off the check at the end: see
    /// [`Index1Config::end_check`]. What is known of an end is forgotten, so the
    /// next step without a force looks again.
    pub fn set_end_check(&mut self, check: impl Into<Option<EndCheck>>) -> Result<(), SaddleError> {
        let check = check.into();
        if let Some(check) = &check {
            check.validate()?;
        }
        self.config.end_check = check;
        self.end = SearchEnd::Searching;
        Ok(())
    }

    /// What is known of the point where the search stands.
    ///
    /// The answer stays until [`Self::reset`], [`Self::set_position`],
    /// [`Self::set_hessian`] or [`Self::set_end_check`]. Until then a further
    /// step neither moves the search nor evaluates the surface.
    #[must_use]
    pub fn end(&self) -> SearchEnd {
        self.end
    }

    /// Evaluations of the surface so far, with those for the Hessian and for
    /// the check at the end.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Status of a step that has left the force `max_force`, with at most
    /// `limit` evaluations to look at the end.
    fn status<S: PointSurface>(
        &mut self,
        surface: &Metered<'_, S>,
        max_force: f64,
        limit: usize,
    ) -> Result<Index1Status, SaddleError> {
        let over = max_force <= self.config.force_tol;
        if over && !self.end.has_ended() {
            self.end = match &self.config.end_check {
                Some(check) if self.config.mode == NicholsMode::Index1 => {
                    self.look_around(surface, check, limit)?
                }
                _ => SearchEnd::Unchecked,
            };
        }
        Ok(if over && self.end != SearchEnd::NoSaddle {
            Index1Status::Converged
        } else {
            Index1Status::Running
        })
    }

    fn look_around<S: PointSurface>(
        &self,
        surface: &Metered<'_, S>,
        check: &EndCheck,
        limit: usize,
    ) -> Result<SearchEnd, SaddleError> {
        let here = Place {
            energy: self.energy,
            x: self.x.clone(),
            cell: None,
            gradient: self.gradient.clone(),
        };
        let rigid = match self.config.rigid {
            None => Rigid::Seen,
            Some(RigidMode::Off) => Rigid::Told(None),
            Some(RigidMode::Translation) => Rigid::Told(Some(Motions::Shifts)),
            Some(_) => Rigid::Told(Some(Motions::ShiftsAndTurns)),
        };
        settle_end(
            check,
            limit,
            (surface.calls(), 1),
            &Index1Ground {
                session: self,
                surface,
            },
            rigid,
            &here,
            self.before.as_ref(),
            self.have_hessian.then_some(&self.hessian),
        )
    }

    /// Take the coordinates that stay where they are out of `gradient`.
    fn hold(&self, gradient: &mut Array1<f64>) {
        if let Some(frozen) = &self.config.frozen {
            for (value, &flag) in gradient.iter_mut().zip(frozen) {
                if flag != 0 {
                    *value = 0.0;
                }
            }
        }
    }

    /// Uncouple the coordinates that stay where they are in the Hessian.
    fn hold_hessian(&mut self) {
        if let Some(frozen) = &self.config.frozen {
            for ((i, j), value) in self.hessian.indexed_iter_mut() {
                if frozen[i] != 0 || frozen[j] != 0 {
                    *value = 0.0;
                }
            }
        }
    }

    fn ensure_gradient<S: PointSurface>(&mut self, surface: &S) -> Result<(), SaddleError> {
        if self.gradient_valid {
            return Ok(());
        }
        let (energy, mut g) = surface.eval(self.x.view())?;
        self.energy = energy;
        if g.len() != self.x.len() {
            return Err(SaddleError::Shape("surface gradient length changed".into()));
        }
        if g.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("gradient"));
        }
        self.hold(&mut g);
        self.gradient = g;
        self.gradient_valid = true;
        Ok(())
    }

    fn seed_hessian<S: PointSurface>(&self, surface: &S) -> Result<Array2<f64>, SaddleError> {
        if let Some(pattern) = &self.config.sparse_pattern {
            if pattern.n_atoms().saturating_mul(3) != self.x.len() {
                return Err(SaddleError::Shape(
                    "sparse pattern atom count must match the position".into(),
                ));
            }
            let recovered = prefactor_hessian(
                surface,
                self.x.view(),
                pattern,
                SparseHessianOpts::default()
                    .with_difference(FiniteDifference::Central)
                    .with_step(self.config.fd_dr),
            )?;
            return Ok(recovered.to_dense());
        }
        finite_difference_hessian(surface, self.x.view(), self.config.fd_dr)
    }

    fn curvature(&self) -> Result<f64, SaddleError> {
        if !self.have_hessian {
            return Ok(0.0);
        }
        let weighted = mass_weight(self.hessian.view(), &self.masses)?;
        let (evals, _) = sym_eigh(weighted.view())?;
        Ok(evals[0])
    }

    fn adjust_trust(&mut self, actual: f64, predicted: f64, step_norm: f64) {
        if predicted.abs() <= 1e-12 {
            return;
        }
        let rho = actual / predicted;
        if !(rho.is_finite()) {
            return;
        }
        // A minimization may fall further than the model predicts. A saddle
        // step goes up and down at once, so more is a poor model too.
        let (poor, good) = match self.config.mode {
            NicholsMode::Index1 => (4.0, 4.0 / 3.0),
            NicholsMode::Minimize => (f64::INFINITY, f64::INFINITY),
        };
        if !(0.25..=poor).contains(&rho) {
            let shrunk = self.trust * 0.5;
            self.trust = if shrunk >= 1e-4 || self.trust < 1e-4 {
                shrunk
            } else {
                1e-4
            };
        } else if (0.75..=good).contains(&rho) && step_norm >= 0.9 * self.trust {
            self.trust = (self.trust * 2.0).min(self.trust_max);
        }
    }

    /// One restricted-step partitioned RFO displacement and one Hessian update.
    ///
    /// Where the force is gone it is the check of the end instead, and after
    /// that nothing: see [`Self::end`].
    pub fn step<S: PointSurface>(&mut self, surface: &S) -> Result<Index1Report, SaddleError> {
        self.advance(surface, usize::MAX)
    }

    /// One step, with at most `limit` evaluations to look at the end.
    fn advance<S: PointSurface>(
        &mut self,
        surface: &S,
        limit: usize,
    ) -> Result<Index1Report, SaddleError> {
        let metered = Metered::new(surface, Vec::new());
        let report = self.metered_step(&metered, limit);
        self.evaluations += metered.calls();
        report
    }

    fn metered_step<S: PointSurface>(
        &mut self,
        surface: &Metered<'_, S>,
        limit: usize,
    ) -> Result<Index1Report, SaddleError> {
        self.ensure_gradient(surface)?;
        let max_force = self.gradient.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if max_force <= self.config.force_tol {
            return Ok(Index1Report {
                status: self.status(surface, max_force, limit)?,
                max_force,
                curvature: self.curvature()?,
                iteration: self.iteration,
                max_step: 0.0,
            });
        }
        if !self.have_hessian {
            self.hessian = self.seed_hessian(surface)?;
            self.have_hessian = true;
        }
        self.hold_hessian();
        let kind = match self.config.mode {
            NicholsMode::Index1 => crate::prfo::PrfoKind::Index1,
            NicholsMode::Minimize => crate::prfo::PrfoKind::Minimize,
        };
        let (dx, curvature) = crate::prfo::restricted_prfo_with_lowest(
            self.hessian.view(),
            self.gradient.view(),
            Some(self.masses.view()),
            self.trust,
            kind,
            |values, modes| {
                self.climbed.choose(
                    &self.config,
                    self.x.view(),
                    self.gradient.view(),
                    self.masses.view(),
                    values,
                    modes,
                )
            },
        )?;
        let max_step = dx.dot(&dx).sqrt();
        let hdx = self.hessian.dot(&dx);
        let quadratic = self.gradient.dot(&dx) + 0.5 * dx.dot(&hdx);
        let predicted = quadratic / (1.0 + dx.dot(&dx));
        let energy_old = self.energy;
        let x_new = &self.x + &dx;
        let (energy_new, mut g_new) = surface.eval(x_new.view())?;
        if g_new.len() != self.x.len() {
            return Err(SaddleError::Shape("surface gradient length changed".into()));
        }
        if g_new.iter().any(|v| !v.is_finite()) || !energy_new.is_finite() {
            return Err(SaddleError::NonFinite("gradient"));
        }
        self.hold(&mut g_new);
        self.adjust_trust(energy_new - energy_old, predicted, max_step);
        let dg = &g_new - &self.gradient;
        match self.config.update {
            HessianUpdate::Powell => powell_update(&mut self.hessian, dx.view(), dg.view())?,
            HessianUpdate::Bofill => bofill_update(&mut self.hessian, dx.view(), dg.view())?,
        }
        self.before = Some(Place {
            energy: energy_old,
            x: std::mem::replace(&mut self.x, x_new),
            cell: None,
            gradient: std::mem::replace(&mut self.gradient, g_new),
        });
        self.energy = energy_new;
        self.gradient_valid = true;
        self.iteration += 1;
        let max_force = self.gradient.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        Ok(Index1Report {
            status: self.status(surface, max_force, limit.saturating_sub(1))?,
            max_force,
            curvature,
            iteration: self.iteration,
            max_step,
        })
    }

    /// Convenience loop over [`Index1Session::step`] until the search has
    /// ended or `max_steps` steps are taken in all.
    ///
    /// An evaluation of the check at the end counts as a step here. Where
    /// they run out, the end is [`SearchEnd::Unfinished`].
    pub fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<Index1Report, SaddleError> {
        loop {
            let report = self.advance(surface, max_steps.saturating_sub(self.iteration))?;
            if self.end.has_ended() || self.iteration >= max_steps {
                return Ok(report);
            }
        }
    }
}
