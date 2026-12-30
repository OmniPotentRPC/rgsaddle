//! Intrinsic reaction coordinate session: roll from a first-order
//! saddle to a minimum, one branch at a time.
//!
//! The two sphere kinds keep each inner step on an rgmin `IrcTrust`
//! sphere in the selected coordinate metric: [`IrcKind::SellaSphere`]
//! about the last accepted point (Sella IRCTrustRegion), and
//! [`IrcKind::Gs2`] about the Gonzalez and Schlegel pivot half a step
//! ahead. [`IrcSession::new`] weights atomistic Cartesian coordinates by
//! the atom masses through [`crate::MassMetric`]; [`IrcSession::new_euclidean`] selects unit weights
//! for a generic-dimensional surface. Each sphere increment is Sella's
//! QuasiNewtonIRC step, rgmin `qn_irc_get_s` at the level shift that
//! puts it on the sphere.
//! [`IrcKind::Morokuma`] is the
//! Ishida--Morokuma--Komornicki predictor-corrector from
//! `gpr_optim` `IRCDriver`. Ambient algebra goes through
//! `rgmin::vecops`. The host owns the loop. `run` is a convenience
//! over `step`.
//!
//! Units and shapes: positions are flat `3N` Cartesian vectors in Angstrom
//! (atom-major), energies are in eV and the surface gradient is in
//! eV/Angstrom, masses are in amu (length `N`, one per atom). The path
//! metric is mass-weighted, so a sphere radius `dx` and the arc length are in
//! sqrt(amu) Angstrom for [`IrcSession::new`]; for
//! [`IrcSession::new_euclidean`] they are in the native units of the
//! surface. Errors are [`SaddleError::Shape`] for inconsistent lengths,
//! [`SaddleError::NonFinite`] for a non-finite gradient, and whatever the
//! surface returns. The follow-up of a saddle search is a minimum: a
//! first-order saddle and its imaginary mode come from [`crate::minmode`] or
//! [`mod@crate::saddle_index`].

pub mod endpoints;
mod launch;
pub use launch::launch_shift;

use ndarray::{Array1, Array2, ArrayView1};
use rgmin::vecops::{axpy, dot, nrm2, nrminf};
use rgmin::{ApplyHessian, BfgsModel, EigenParams, EigensolverKind, IrcTrust, qn_irc_get_s};

use crate::mass_metric::MassMetric;

use std::cell::RefCell;

use crate::eigensolve::{DENSE_JACOBI_LIMIT, faer_eigh};
use crate::error::SaddleError;
use crate::kappa::Complement;
use crate::minmode::PointSurface;

/// rgmin `BfgsModel::update` keeps a pair only when `y.s` and `|s.B s|`
/// exceed this. [`IrcSession::update_model`] passes each pair at unit
/// length, so the floor is on the curvature along the step.
const BFGS_CURVATURE: f64 = 1e-12;

/// Which side of the imaginary mode to follow.
///
/// The mode is first signed so that its first nonzero component is positive;
/// [`IrcDirection::Forward`] launches along it and [`IrcDirection::Reverse`] against it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrcDirection {
    /// Launch along the signed mode.
    Forward,
    /// Launch against the signed mode.
    Reverse,
}

/// How an outer IRC increment is formed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrcKind {
    /// Gonzalez and Schlegel, J. Chem. Phys. 90, 2154 (1989),
    /// doi:10.1063/1.456010. The next point is the energy minimum on the
    /// sphere of radius `dx / 2` about the pivot `x_k - (dx / 2) g / |g|`,
    /// with the gradient and the step in the session metric. The first
    /// pivot is `dx / 2` from the saddle along the launch mode. The arc of
    /// a circle tangent to the gradient at both ends joins the two points,
    /// so the path error is second order in `dx`.
    Gs2,
    /// Ishida--Morokuma--Komornicki predictor-corrector
    /// (`gpr_optim` `IRCDriver` Morokuma).
    Morokuma,
    /// Sella `IRCTrustRegion` (Hermes, Sargsyan, Najm, and Zador, J. Chem.
    /// Theory Comput. 18, 6974 (2022), doi:10.1021/acs.jctc.2c00395). The
    /// next point is the energy minimum on the sphere of radius `dx` about
    /// the last accepted point, the first about the saddle. The path error
    /// is first order in `dx`. Default.
    #[default]
    SellaSphere,
}

impl IrcKind {
    /// C `rgsaddle_irc_kind_t`.
    ///
    /// 0 for [`IrcKind::Gs2`], 1 for [`IrcKind::Morokuma`] and 2 for
    /// [`IrcKind::SellaSphere`].
    pub const fn to_abi(self) -> i32 {
        match self {
            Self::Gs2 => 0,
            Self::Morokuma => 1,
            Self::SellaSphere => 2,
        }
    }
}

/// Outer IRC controls.
///
/// Non-exhaustive: start from [`IrcConfig::default`] and chain the
/// `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IrcConfig {
    /// Sphere radius in the session metric (Sella `dx`) and Morokuma `h`: the
    /// mass-weighted step length, in sqrt(amu) Angstrom for [`IrcSession::new`].
    /// [`IrcKind::Gs2`] uses `dx / 2` for its sphere. A rejected trial halves it down
    /// to the smaller of `dx` and `1e-4`. A stalled [`IrcKind::Gs2`] branch can
    /// retry on the requested sphere along a downhill launch mode. Default 0.1.
    pub dx: f64,
    /// The search stops when [`Self::force_gate`] applied to the gradient falls to
    /// this value or below, in eV/Angstrom. Default 0.05.
    pub force_tol: f64,
    /// Which norm of the gradient is compared with [`Self::force_tol`] and reported
    /// as [`IrcReport::max_force`]; eOn / gpr_optim `ConvergenceForceNorm`. Default
    /// [`crate::ForceGate::MaxForceOnAtom`].
    pub force_gate: crate::ForceGate,
    /// How many inner trials one sphere step may take. Default 10.
    pub max_inner: usize,
    /// Finite-difference Hessian action length for the matrix-free kick of
    /// [`IrcSession::from_surface`], in Angstrom. Default `1e-3`.
    pub dr: f64,
    /// Krylov dimension for the lowest-mode kick of [`IrcSession::from_surface`].
    /// Default 12.
    pub krylov_dim: usize,
    /// Closed lowest-mode backend for [`IrcSession::from_surface`]. Unlinked kinds
    /// fail closed. Default [`EigensolverKind::Lanczos`].
    pub eigen_kind: EigensolverKind,
    /// How an outer increment is formed; [`IrcKind::SellaSphere`] is the default.
    pub kind: IrcKind,
    /// Mass-weighted kick length. `<= 0` means [`Self::dx`]. The corrector
    /// length stays [`Self::dx`], so the launch step and `h` can differ.
    pub kick: f64,
    /// Upper bound for an adaptive Morokuma length. `<= 0` means [`Self::dx`].
    pub max_step: f64,
    /// Lower bound for an adaptive Morokuma length. `<= 0` means [`Self::dx`].
    pub min_step: f64,
    /// After a Morokuma corrector, grow `dx` by 1.2 when the quadratic model
    /// overestimates the drop by less than a quarter (`ratio > 0.75`), and
    /// halve it when the model is worse than `ratio < 0.25`. The next
    /// corrector uses the updated length. The kick and [`Self::dx`]'s
    /// requested value (`dx_target`) stay put.
    pub adaptive: bool,
}

with_setters!(IrcConfig {
    with_dx => dx: val f64,
    with_force_tol => force_tol: val f64,
    with_force_gate => force_gate: val crate::ForceGate,
    with_max_inner => max_inner: val usize,
    with_dr => dr: val f64,
    with_krylov_dim => krylov_dim: val usize,
    with_eigen_kind => eigen_kind: val EigensolverKind,
    with_kind => kind: val IrcKind,
    with_kick => kick: val f64,
    with_max_step => max_step: val f64,
    with_min_step => min_step: val f64,
    with_adaptive => adaptive: val bool,
});

impl Default for IrcConfig {
    fn default() -> Self {
        Self {
            dx: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom,
            max_inner: 10,
            dr: 1e-3,
            krylov_dim: 12,
            eigen_kind: EigensolverKind::Lanczos,
            kind: IrcKind::SellaSphere,
            kick: 0.0,
            max_step: 0.0,
            min_step: 0.0,
            adaptive: false,
        }
    }
}

/// One accepted IRC point, returned by [`IrcSession::step`] and [`IrcSession::run`].
#[derive(Clone, Debug)]
pub struct IrcReport {
    /// Potential energy at the point, in eV.
    pub energy: f64,
    /// The [`IrcConfig::force_gate`] norm of the gradient at the point, in eV/Angstrom
    /// (by default the largest per-atom force magnitude).
    pub max_force: f64,
    /// Arc length of the path so far in the session metric, in sqrt(amu) Angstrom for
    /// [`IrcSession::new`]. A step adds the metric length of the displacement that it
    /// keeps. That is `dx` for a step of [`IrcKind::SellaSphere`] that ends on its
    /// sphere, less for one that ends inside it, and nothing for a step whose trials
    /// were all refused. A [`IrcKind::Morokuma`] step adds its corrector without the
    /// kick, and one that returns to the point before takes that length off again.
    pub arc: f64,
    /// Number of inner trials this move used: up to [`IrcConfig::max_inner`] for a
    /// sphere kind; 0, 1 or 2 for [`IrcKind::Morokuma`], which stops early at a
    /// minimum.
    pub inner_steps: usize,
    /// True when the branch has reached a minimum. On a sphere step: past the kick,
    /// the force at or below `force_tol`, and positive curvature along the launch mode
    /// at this point; the sphere radius does not enter. On a Morokuma step: past the
    /// kick with the force at or below `force_tol`, or the path has reversed.
    pub at_minimum: bool,
}

/// Spectrum of the quasi-Newton model between two pair updates.
struct ModelSpectrum {
    evals: Array1<f64>,
    evecs: Array2<f64>,
    /// rgmin `BfgsModel::is_posdef` on these eigenvalues.
    posdef: bool,
}

/// What [`sphere_increment`] makes of a model minimum inside the sphere.
#[derive(Clone, Copy)]
enum Inside {
    /// The minimum itself.
    Keep,
    /// Its radial projection from the centre, as Sella.
    Radial,
    /// The point where the line of the step leaves the sphere.
    Chord,
}

/// Forward or reverse roll-down from a first-order saddle.
///
/// Build one with [`IrcSession::new`], [`IrcSession::new_euclidean`] or
/// [`IrcSession::from_surface`], then call [`IrcSession::step`] until
/// [`IrcReport::at_minimum`] or use [`IrcSession::run`].
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgsaddle::SaddleError;
/// use rgsaddle::irc::{IrcConfig, IrcDirection, IrcSession};
/// use rgsaddle::minmode::PointSurface;
///
/// // E = (x^2 - 1)^2 + 2 y^2 in eV: minima at (+-1, 0), saddle at the origin.
/// struct DoubleWell;
///
/// impl PointSurface for DoubleWell {
///     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         let energy = (x[0] * x[0] - 1.0).powi(2) + 2.0 * x[1] * x[1];
///         let gradient = array![4.0 * x[0] * (x[0] * x[0] - 1.0), 4.0 * x[1]];
///         Ok((energy, gradient))
///     }
/// }
///
/// // The imaginary mode at the saddle is along x.
/// let mut session = IrcSession::new_euclidean(
///     IrcConfig::default(),
///     array![0.0, 0.0],
///     array![1.0, 0.0],
///     IrcDirection::Forward,
/// )?;
/// let report = session.run(&DoubleWell, 200)?;
/// assert!(report.at_minimum);
/// assert!((session.position()[0] - 1.0).abs() < 0.05);
/// # Ok::<(), SaddleError>(())
/// ```
pub struct IrcSession {
    config: IrcConfig,
    x: Array1<f64>,
    x_saddle: Array1<f64>,
    metric: MassMetric,
    /// Square-root masses handed to rgmin's trust region. The session maps
    /// go through [`MassMetric`]; this copy is the vector that region stores.
    sqrtm: Array1<f64>,
    d1: Array1<f64>,
    mode: Array1<f64>,
    hess: BfgsModel,
    /// Pairs that `hess` kept since its last reset.
    hess_pairs: usize,
    /// The requested sphere radius. A rejected trial halves
    /// `config.dx`; each later outer step without one doubles it back
    /// up to this value.
    dx_target: f64,
    /// Kick length in the session metric. Independent of [`IrcConfig::dx`].
    kick: f64,
    max_step: f64,
    min_step: f64,
    adaptive: bool,
    direction: IrcDirection,
    first: bool,
    arc: f64,
    last_outer: Option<Array1<f64>>,
}

impl IrcSession {
    /// Atomistic session with mass-weighted Cartesian coordinates.
    ///
    /// `config` holds the controls, `saddle` is the `3N` first-order saddle in Angstrom,
    /// `masses` the `N` atomic masses in amu, and `mode` the `3N` Cartesian
    /// imaginary-mode direction (not yet scaled; only its direction matters).
    /// `direction` picks the branch.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `saddle` is empty or not a multiple of 3, or when
    /// `masses` (`N`) or `mode` (`3N`) do not match it.
    /// [`SaddleError::NonFinite`] when a mass is not finite, and
    /// [`SaddleError::Invalid`] when a mass is not positive.
    pub fn new(
        config: IrcConfig,
        saddle: Array1<f64>,
        masses: Array1<f64>,
        mode: Array1<f64>,
        direction: IrcDirection,
    ) -> Result<Self, SaddleError> {
        let n3 = saddle.len();
        if n3 == 0 || !n3.is_multiple_of(3) {
            return Err(SaddleError::Shape(
                "saddle must be a nonzero 3N Cartesian".into(),
            ));
        }
        if masses.len() * 3 != n3 || mode.len() != n3 {
            return Err(SaddleError::Shape(
                "masses (N) and mode (3N) must match the saddle".into(),
            ));
        }
        let metric = MassMetric::atoms(masses.view(), n3)?;
        Self::with_coordinate_metric(config, saddle, metric, mode, direction)
    }

    /// Build an IRC over an arbitrary-dimensional Euclidean surface.
    ///
    /// The native coordinates are the path metric, so every coordinate has
    /// unit mass weight. Use [`Self::new`] for atomistic Cartesian positions,
    /// where atomic masses define the metric.
    ///
    /// `saddle` and `mode` have the same nonzero length, in the native units of the
    /// surface.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `saddle` is empty or `mode` differs in length.
    pub fn new_euclidean(
        config: IrcConfig,
        saddle: Array1<f64>,
        mode: Array1<f64>,
        direction: IrcDirection,
    ) -> Result<Self, SaddleError> {
        let dimension = saddle.len();
        if dimension == 0 {
            return Err(SaddleError::Shape(
                "saddle must have a nonzero dimension".into(),
            ));
        }
        if mode.len() != dimension {
            return Err(SaddleError::Shape(
                "mode must match the saddle dimension".into(),
            ));
        }
        let metric = MassMetric::unit(dimension)?;
        Self::with_coordinate_metric(config, saddle, metric, mode, direction)
    }

    fn with_coordinate_metric(
        config: IrcConfig,
        saddle: Array1<f64>,
        metric: MassMetric,
        mode: Array1<f64>,
        direction: IrcDirection,
    ) -> Result<Self, SaddleError> {
        let dimension = saddle.len();
        if !saddle.iter().all(|v| v.is_finite()) || !mode.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("irc mode"));
        }
        if !config.dx.is_finite() || config.dx <= 0.0 {
            return Err(SaddleError::Shape(
                "irc dx must be positive and finite".into(),
            ));
        }
        if !config.force_tol.is_finite() || config.force_tol < 0.0 {
            return Err(SaddleError::Shape(
                "irc force_tol must be finite and non-negative".into(),
            ));
        }
        if metric.len() != dimension || mode.len() != dimension {
            return Err(SaddleError::Shape(
                "coordinate weights and mode must match the saddle".into(),
            ));
        }
        let sqrtm = metric.sqrt_vector();
        let kick = if config.kick > 0.0 {
            config.kick
        } else {
            config.dx
        };
        let max_step = if config.max_step > 0.0 {
            config.max_step
        } else {
            config.dx
        };
        let min_step = if config.min_step > 0.0 {
            config.min_step
        } else {
            config.dx
        };
        let adaptive = config.adaptive;
        let mut session = Self {
            dx_target: config.dx,
            config,
            x: saddle.clone(),
            x_saddle: saddle,
            metric,
            sqrtm,
            d1: Array1::zeros(dimension),
            mode,
            hess: BfgsModel::identity(dimension),
            hess_pairs: 0,
            kick,
            max_step,
            min_step,
            adaptive,
            direction,
            first: true,
            arc: 0.0,
            last_outer: None,
        };
        session.seed_ts_mode()?;
        session.set_direction(direction);
        Ok(session)
    }

    fn seed_ts_mode(&mut self) -> Result<(), SaddleError> {
        let weighted = self.metric.multiply_sqrt(self.mode.view())?;
        self.hess.seed_mode(&weighted, -1.0);
        Ok(())
    }

    /// Launch along the lowest eigenvector of the mass-weighted Hessian
    /// `M^{-1/2} H M^{-1/2}`, the direction in which Fukui's IRC leaves the
    /// saddle, from matrix-free Lanczos on finite-difference Hessian
    /// actions. `seed` and the surface's excluded modes are Cartesian.
    ///
    /// `saddle` is the `3N` saddle in Angstrom, `masses` the `N` atomic masses in amu and
    /// `seed` the `3N` starting direction for Lanczos. `config.eigen_kind`,
    /// `config.krylov_dim` and `config.dr` control the eigensolve, which costs a
    /// number of gradient evaluations of `surface`.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the lengths disagree, when the excluded modes of
    /// `surface` are malformed or leave no free direction; [`SaddleError::NonFinite`]
    /// for a non-finite eigenpair; [`SaddleError::Solver`] when the eigensolver
    /// fails; and the errors of `surface`.
    pub fn from_surface<S: crate::minmode::PointSurface>(
        config: IrcConfig,
        saddle: Array1<f64>,
        masses: Array1<f64>,
        seed: Array1<f64>,
        direction: IrcDirection,
        surface: &S,
    ) -> Result<Self, SaddleError> {
        let n3 = saddle.len();
        if n3 == 0 || masses.len() * 3 != n3 || seed.len() != n3 {
            return Err(SaddleError::Shape(
                "masses (N) and seed (3N) must match a nonzero saddle".into(),
            ));
        }
        if !saddle.iter().all(|v| v.is_finite()) || !seed.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("irc mode"));
        }
        if !config.dr.is_finite() || config.dr == 0.0 {
            return Err(SaddleError::NonFinite("irc hessian step"));
        }
        let metric = MassMetric::atoms(masses.view(), n3)?;
        let (energy0, g0) = surface.eval(saddle.view())?;
        require_finite(energy0, &g0, n3)?;
        let params = EigenParams::default()
            .with_kind(config.eigen_kind)
            .with_krylov(config.krylov_dim);
        let (mode, _curv, _actions) = lowest_via_fd(
            surface,
            saddle.view(),
            g0.view(),
            &metric,
            seed,
            config.dr,
            params,
        )?;
        Self::with_coordinate_metric(config, saddle, metric, mode, direction)
    }

    /// Current Cartesian coordinates, length `3N` (the session dimension for
    /// [`IrcSession::new_euclidean`]), in Angstrom. The saddle itself before the first
    /// step.
    pub fn position(&self) -> ArrayView1<'_, f64> {
        self.x.view()
    }

    /// Forget the quasi-Newton model and re-seed it with the saddle mode. The position
    /// and the arc length are kept; use [`IrcSession::set_direction`] to return to the
    /// saddle.
    pub fn reset(&mut self) {
        self.hess.forget();
        self.hess_pairs = 0;
        if let Err(err) = self.seed_ts_mode() {
            debug_assert!(false, "saddle mode matches the mass metric: {err}");
        }
    }

    /// Restore the saddle, the requested `dx` and an empty model, and set the kick for
    /// `direction`. The arc length restarts at zero.
    pub fn set_direction(&mut self, direction: IrcDirection) {
        self.direction = direction;
        self.config.dx = self.dx_target;
        self.x = self.x_saddle.clone();
        match self.kick_vector(direction) {
            Ok(d1) => self.d1 = d1,
            Err(err) => debug_assert!(false, "saddle mode matches the mass metric: {err}"),
        }
        self.first = true;
        self.arc = 0.0;
        self.last_outer = None;
        self.hess.forget();
        self.hess_pairs = 0;
        if let Err(err) = self.seed_ts_mode() {
            debug_assert!(false, "saddle mode matches the mass metric: {err}");
        }
    }

    fn kick_vector(&self, direction: IrcDirection) -> Result<Array1<f64>, SaddleError> {
        let mw = self.metric.multiply_sqrt(self.mode.view())?;
        let n = nrm2(mw.view());
        if n <= 1e-16 {
            return Ok(Array1::zeros(self.mode.len()));
        }
        let scaled = mw.mapv(|component| self.kick * (component / n));
        let mut v0ts = self.metric.divide_sqrt(scaled.view())?;
        // Sella: first nonzero of v0ts is positive, then reverse is -v0ts.
        if let Some(&v) = v0ts.iter().find(|v| v.abs() > 1e-16)
            && v < 0.0
        {
            v0ts.mapv_inplace(|c| -c);
        }
        Ok(match direction {
            IrcDirection::Forward => v0ts,
            IrcDirection::Reverse => v0ts.mapv(|c| -c),
        })
    }

    /// The gate scalar. [`crate::ForceGate::MassWeightedL2`] uses this session's
    /// square-root masses; the other gates do not.
    fn force_scalar(&self, g: ArrayView1<f64>) -> f64 {
        self.config
            .force_gate
            .value_with_sqrt_masses(g, self.sqrtm.view())
    }

    /// Grow or shrink the next Morokuma length. `h` is the length this
    /// corrector already used. `pred_reduction = |g_mw| * h` and
    /// `actual = e_k - e_pred` are the gpr_optim Extended ratio.
    fn adapt_morokuma_length(&mut self, h: f64, g_norm: f64, e_k: f64, e_pred: f64) {
        if !self.adaptive {
            return;
        }
        let pred_reduction = g_norm * h;
        if !pred_reduction.is_finite() || pred_reduction <= 0.0 {
            return;
        }
        let ratio = (e_k - e_pred) / pred_reduction;
        if !ratio.is_finite() || self.min_step > self.max_step {
            return;
        }
        if ratio > 0.75 {
            self.config.dx = (1.2 * h).min(self.max_step).max(self.min_step);
        } else if ratio < 0.25 {
            self.config.dx = (0.5 * h).max(self.min_step).min(self.max_step);
        }
    }

    /// Set the kick and the adaptive Morokuma bounds without moving the geometry.
    ///
    /// A non-positive length means the requested `dx`. On the first step the
    /// kick vector is rebuilt, so a caller can correct the launch length
    /// before any surface evaluation.
    pub fn set_lengths(&mut self, kick: f64, max_step: f64, min_step: f64, adaptive: bool) {
        self.kick = if kick > 0.0 { kick } else { self.dx_target };
        self.max_step = if max_step > 0.0 {
            max_step
        } else {
            self.dx_target
        };
        self.min_step = if min_step > 0.0 {
            min_step
        } else {
            self.dx_target
        };
        self.adaptive = adaptive;
        if self.first {
            match self.kick_vector(self.direction) {
                Ok(d1) => self.d1 = d1,
                Err(err) => debug_assert!(false, "saddle mode matches the mass metric: {err}"),
            }
        }
    }

    /// Radius of the inner sphere, `dx / 2` about the [`IrcKind::Gs2`] pivot.
    fn radius(&self) -> f64 {
        match self.config.kind {
            IrcKind::Gs2 => 0.5 * self.config.dx,
            _ => self.config.dx,
        }
    }

    fn trust(&self) -> IrcTrust {
        IrcTrust::new(self.d1.clone(), self.sqrtm.clone(), self.radius())
    }

    /// Add the metric length of the displacement from `start` to the arc.
    ///
    /// The sphere of [`IrcKind::SellaSphere`] about `start` is held to 1e-8.
    /// A step that ends on it adds its `radius`, so equal steps add up to a
    /// multiple of it.
    fn extend_arc(&mut self, start: &Array1<f64>, radius: f64) -> Result<(), SaddleError> {
        let length = nrm2(self.metric.multiply_sqrt((&self.x - start).view())?.view());
        let on_sphere = self.config.kind == IrcKind::SellaSphere && (length - radius).abs() <= 1e-8;
        self.arc += if on_sphere { radius } else { length };
        Ok(())
    }

    /// `x_k` less the [`IrcKind::Gs2`] pivot, `(dx / 2) g / |g|` in the
    /// session metric, as a coordinate displacement.
    fn pivot_offset(&self, g: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
        let g_mw = self.metric.divide_sqrt(g.view())?;
        let norm = nrm2(g_mw.view());
        if norm <= 1e-16 {
            return Ok(Array1::zeros(g.len()));
        }
        let scaled = g_mw.mapv(|component| component * (self.radius() / norm));
        self.metric.divide_sqrt(scaled.view())
    }

    /// Sella: project `g` orthogonal to the path in the MW metric.
    fn path_force(&self, g: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
        path_projected_force(g, &self.d1, &self.metric)
    }

    /// One eigendecomposition of the mass-weighted quasi-Newton model,
    /// shared by every test of an inner trial. Above `DENSE_JACOBI_LIMIT`
    /// it is faer's, as for [`crate::eigensolve::exact_eigh`], since
    /// cyclic Jacobi there costs far more than a surface call. A build
    /// without the `faer` feature keeps rgmin's Jacobi at every size, so a
    /// large session runs slowly there instead of panicking.
    fn model_spectrum(&self) -> Result<ModelSpectrum, SaddleError> {
        let b = self.hess.hessian();
        let (evals, evecs) = if cfg!(feature = "faer") && b.nrows() > DENSE_JACOBI_LIMIT {
            faer_eigh(b)?
        } else {
            self.hess.eigh()
        };
        if !evals.iter().all(|e| e.is_finite()) || !evecs.iter().all(|e| e.is_finite()) {
            return Err(SaddleError::NonFinite("irc spectrum"));
        }
        let posdef = self.hess_pairs > 0 && evals.iter().all(|&e| e > 1e-8);
        Ok(ModelSpectrum {
            evals,
            evecs,
            posdef,
        })
    }

    /// The BFGS update is unchanged when `s` and `y` scale together, while
    /// `y.s` and `s.B s` fall as the square of the trial length. The pair
    /// goes to rgmin at unit length, so its floors bound a curvature.
    fn update_model(&mut self, s_mw: &Array1<f64>, y_mw: &Array1<f64>) {
        let len = nrm2(s_mw.view());
        if !len.is_finite() || len == 0.0 {
            return;
        }
        let s = s_mw / len;
        let y = y_mw / len;
        if !s.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
            return;
        }
        if dot(y.view(), s.view()) > BFGS_CURVATURE {
            self.hess_pairs += 1;
        }
        self.hess.update(&s, &y);
    }

    /// Sella `QuasiNewtonIRC` plus `IRCTrustRegion` on the current
    /// MW sphere. The BFGS model is identity until the first accepted
    /// inner pair; the sphere is `IrcTrust`.
    /// A [`IrcKind::Gs2`] point starts on its sphere uphill of the pivot,
    /// where the radial projection of a model minimum between the two is
    /// that point itself, so an interior Gs2 step runs on along its line.
    fn restricted_increment(
        &self,
        g: &Array1<f64>,
        spectrum: &ModelSpectrum,
    ) -> Result<Array1<f64>, SaddleError> {
        let inside = if spectrum.posdef && self.arc > 8.0 * self.config.dx {
            Inside::Keep
        } else if self.config.kind == IrcKind::Gs2 {
            Inside::Chord
        } else {
            Inside::Radial
        };
        sphere_increment(&self.trust(), &self.metric, spectrum, g, inside)
    }

    /// A minimum on a sphere branch: past the kick, the force at or below
    /// `force_tol`, and positive curvature along the saddle mode on the
    /// surface itself.
    /// Beside the saddle that curvature is still the negative eigenvalue,
    /// even where the force is small and the quasi-Newton model is positive
    /// definite, and a rejected trial halves `dx` there. The curvature
    /// costs one surface call, made only once the force is at or below
    /// `force_tol`.
    fn sphere_minimum<S: PointSurface>(
        &self,
        surface: &S,
        kicked: bool,
        max_force: f64,
        g: &Array1<f64>,
    ) -> Result<bool, SaddleError> {
        if kicked || max_force > self.config.force_tol {
            return Ok(false);
        }
        Ok(self.mode_curvature(surface, g)? > 0.0)
    }

    fn mode_curvature<S: PointSurface>(
        &self,
        surface: &S,
        g: &Array1<f64>,
    ) -> Result<f64, SaddleError> {
        let hv = hessian_action(
            surface,
            self.x.view(),
            g.view(),
            self.mode.view(),
            self.config.dr,
        )?;
        let curv = dot(self.mode.view(), hv.view());
        if !curv.is_finite() {
            return Err(SaddleError::NonFinite("irc curvature"));
        }
        Ok(curv)
    }

    /// On the smallest GS2 sphere an uphill first trial leaves the point,
    /// gradient and model identical for the next move. If the launch mode
    /// still has negative curvature and points downhill on this branch,
    /// try its chord on the requested sphere. The usual force and curvature
    /// tests still apply at the accepted point.
    fn downhill_chord<S: PointSurface>(
        &mut self,
        surface: &S,
        g: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let launch = self.kick_vector(self.direction)?;
        if dot(g.view(), launch.view()) >= 0.0 || self.mode_curvature(surface, g)? >= 0.0 {
            return Ok(None);
        }
        self.config.dx = self.dx_target;
        self.d1 = self.pivot_offset(g)?;
        let offset = self.metric.multiply_sqrt(self.d1.view())?;
        let chord = chord_exit(&offset, &launch, &self.trust(), &self.metric)?;
        Ok(Some(chord))
    }

    /// One outer IRC move. [`IrcKind::SellaSphere`] and [`IrcKind::Gs2`]
    /// minimize on a sphere; [`IrcKind::Morokuma`] is the IRCDriver
    /// predictor-corrector.
    ///
    /// The first call performs the kick from the saddle. `surface` supplies the
    /// gradient in eV/Angstrom; the returned [`IrcReport`] describes the new point.
    ///
    /// # Errors
    ///
    /// [`SaddleError::NonFinite`] when the gradient is not finite,
    /// [`SaddleError::Shape`] when a gradient length differs from the masses,
    /// and the errors of `surface`. On error, the position, arc length, step
    /// size and curvature model stay at the last accepted outer point. A
    /// retry repeats the surface calls, including the kick on the first move.
    pub fn step<S: PointSurface>(&mut self, surface: &S) -> Result<IrcReport, SaddleError> {
        self.advance(surface, &mut None)
    }

    fn advance<S: PointSurface>(
        &mut self,
        surface: &S,
        accepted: &mut Option<(f64, Array1<f64>)>,
    ) -> Result<IrcReport, SaddleError> {
        if !self.x.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("irc position"));
        }
        if !self.config.dx.is_finite() || self.config.dx <= 0.0 {
            return Err(SaddleError::Shape(
                "irc dx must be positive and finite".into(),
            ));
        }
        if !self.config.force_tol.is_finite() || self.config.force_tol < 0.0 {
            return Err(SaddleError::Shape(
                "irc force_tol must be finite and non-negative".into(),
            ));
        }
        let start = self.x.clone();
        let offset = self.d1.clone();
        let (first, arc, dx) = (self.first, self.arc, self.config.dx);
        // Morokuma and rejected sphere trials leave the model untouched.
        // Save the dense matrix only at the first accepted secant update.
        let mut model = None;
        let result = if self.config.kind == IrcKind::Morokuma {
            self.step_morokuma(surface)
        } else {
            self.step_sphere(surface, &start, &mut model, accepted)
        };
        if result.is_err() {
            self.x = start;
            self.d1 = offset;
            self.first = first;
            self.arc = arc;
            self.config.dx = dx;
            if let Some((hess, pairs)) = model {
                self.hess = hess;
                self.hess_pairs = pairs;
            }
        }
        result
    }

    fn step_sphere<S: PointSurface>(
        &mut self,
        surface: &S,
        x_from: &Array1<f64>,
        model: &mut Option<(BfgsModel, usize)>,
        accepted: &mut Option<(f64, Array1<f64>)>,
    ) -> Result<IrcReport, SaddleError> {
        let kicked = self.first;
        let radius = self.config.dx;
        if self.first {
            axpy(1.0, self.d1.view(), &mut self.x);
            if self.config.kind == IrcKind::Gs2 {
                self.d1.mapv_inplace(|c| 0.5 * c);
            }
            self.first = false;
        }
        let x_start = kicked.then(|| self.x.clone());

        let (energy0, g0) = match accepted.take() {
            Some(point) => point,
            None => surface.eval(self.x.view())?,
        };
        require_finite(energy0, &g0, self.metric.len())?;
        if !kicked && self.config.kind == IrcKind::Gs2 {
            self.d1 = self.pivot_offset(&g0)?;
        }
        let max_force0 = self.force_scalar(g0.view());
        let fmax_inner = self.config.force_tol.min(0.01);
        let mut inner_steps = 0;
        let mut energy = energy0;
        let mut g = g0;
        let mut max_force = max_force0;
        let mut rejected = false;
        let floor = self.dx_target.min(1.0e-4);
        let mut chord = None;
        let mut last_step: Option<Array1<f64>> = None;
        for _ in 0..self.config.max_inner {
            inner_steps += 1;
            let spectrum = self.model_spectrum()?;
            let retry = chord.is_some();
            let s = match chord.take() {
                Some(step) => step,
                None => self.restricted_increment(&g, &spectrum)?,
            };
            if !s.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("irc step"));
            }
            let interior = spectrum.posdef
                && self.arc > 8.0 * self.config.dx
                && self.trust().cons(&s) + 1e-8 < self.radius();
            if inner_steps == 1
                && let Some(prev) = &self.last_outer
            {
                // Reversal after a PD model and a long enough arc
                // is a well overshoot only when the force is already
                // under the host tolerance. A stale BFGS pair can
                // reverse on a molecular surface far from a basin.
                if spectrum.posdef
                    && self.arc > 8.0 * self.config.dx
                    && dot(prev.view(), s.view()) < 0.0
                    && self.sphere_minimum(surface, kicked, max_force, &g)?
                {
                    self.d1.fill(0.0);
                    return Ok(IrcReport {
                        energy,
                        max_force,
                        arc: self.arc,
                        inner_steps,
                        at_minimum: true,
                    });
                }
            }
            if let Some(prev) = &last_step
                && spectrum.posdef
                && self.arc > 8.0 * self.config.dx
                && dot(prev.view(), s.view()) < 0.0
                && self.sphere_minimum(surface, kicked, max_force, &g)?
            {
                self.d1.fill(0.0);
                self.extend_arc(x_from, radius)?;
                return Ok(IrcReport {
                    energy,
                    max_force,
                    arc: self.arc,
                    inner_steps,
                    at_minimum: true,
                });
            }
            // A rejected displacement must leave the accepted coordinates
            // bitwise intact. Subtracting the step can round differently.
            let mut trial = self.x.clone();
            axpy(1.0, s.view(), &mut trial);
            let ev = surface.eval(trial.view())?;
            require_finite(ev.0, &ev.1, self.metric.len())?;
            if ev.0 > energy + 1.0e-8 || (retry && ev.0 >= energy) {
                if self.config.kind == IrcKind::Gs2
                    && !kicked
                    && inner_steps == 1
                    && inner_steps < self.config.max_inner
                    && radius <= floor
                    && max_force <= self.config.force_tol
                {
                    chord = self.downhill_chord(surface, &g)?;
                    if chord.is_some() {
                        continue;
                    }
                }
                self.config.dx = (radius * 0.5).max(floor);
                rejected = true;
                break;
            }
            self.x = trial;
            axpy(1.0, s.view(), &mut self.d1);
            energy = ev.0;
            let y = &ev.1 - &g;
            let s_mw = self.metric.multiply_sqrt(s.view())?;
            let y_mw = self.metric.divide_sqrt(y.view())?;
            model.get_or_insert_with(|| (self.hess.clone(), self.hess_pairs));
            self.update_model(&s_mw, &y_mw);
            g = ev.1;
            max_force = self.force_scalar(g.view());
            if retry {
                break;
            }
            let g_path = self.path_force(&g)?;
            let fmax_path = nrminf(g_path.view());
            let bound = self.trust().on_bound(&Array1::zeros(s.len()), 1e-8);
            if (bound && fmax_path <= fmax_inner)
                || (max_force <= self.config.force_tol && interior)
            {
                break;
            }
            last_step = Some(s);
        }
        let mut outer = self.x.clone();
        axpy(-1.0, x_start.as_ref().unwrap_or(x_from).view(), &mut outer);
        self.d1.fill(0.0);
        self.extend_arc(x_from, radius)?;
        if !rejected {
            self.config.dx = (2.0 * self.config.dx).min(self.dx_target);
        }
        // Sella skips the test while the session still sits on the saddle.
        // This also refuses the kick step itself, even where |F| is already
        // at or below fmax beside the saddle. A step whose last trial was
        // rejected still ends on an accepted point with this force.
        let at_minimum = self.sphere_minimum(surface, kicked, max_force, &g)?;
        self.last_outer = Some(outer);
        // A rejected trial leaves x, energy and g at the same accepted point.
        *accepted = Some((energy, g));
        Ok(IrcReport {
            energy,
            max_force,
            arc: self.arc,
            inner_steps,
            at_minimum,
        })
    }

    /// Ishida--Morokuma--Komornicki PC in mass-weighted Cartesians.
    /// Matches `gpr_optim` `IRCDriver` `IRCMethod::Morokuma`:
    /// `x_pred = x - h g/|g|`, then `x += -h g_avg/|g_avg|`.
    fn step_morokuma<S: PointSurface>(&mut self, surface: &S) -> Result<IrcReport, SaddleError> {
        let kicked = self.first;
        if self.first {
            axpy(1.0, self.d1.view(), &mut self.x);
            self.first = false;
        }

        let (energy0, g0) = surface.eval(self.x.view())?;
        require_finite(energy0, &g0, self.metric.len())?;
        let max_force0 = self.force_scalar(g0.view());
        if !kicked && max_force0 <= self.config.force_tol {
            return Ok(IrcReport {
                energy: energy0,
                max_force: max_force0,
                arc: self.arc,
                inner_steps: 0,
                at_minimum: true,
            });
        }
        // A flip against the last accepted step, past the 8-dx window, is
        // an overshoot onto the far wall: keep the last downhill geometry.
        // With adaptive lengths a flip whose restored force is still above
        // the tolerance is the length shrinking back toward the basin, so
        // the predictor-corrector continues instead.
        if !kicked
            && self.arc > 8.0 * self.config.dx
            && let Some(prev) = &self.last_outer
        {
            let mut force = g0.clone();
            force.mapv_inplace(|v| -v);
            if dot(prev.view(), force.view()) < 0.0 {
                let mut reverted = self.x.clone();
                axpy(-1.0, prev.view(), &mut reverted);
                let (energy, g) = surface.eval(reverted.view())?;
                require_finite(energy, &g, self.metric.len())?;
                let max_force = self.force_scalar(g.view());
                if !self.adaptive || max_force <= self.config.force_tol {
                    self.arc -= nrm2(self.metric.multiply_sqrt(prev.view())?.view());
                    self.x = reverted;
                    return Ok(IrcReport {
                        energy,
                        max_force,
                        arc: self.arc,
                        inner_steps: 0,
                        at_minimum: true,
                    });
                }
            }
        }

        let g_mw = self.metric.divide_sqrt(g0.view())?;
        let gn = nrm2(g_mw.view());
        if gn <= 1e-16 {
            return Ok(IrcReport {
                energy: energy0,
                max_force: max_force0,
                arc: self.arc,
                inner_steps: 0,
                at_minimum: !kicked,
            });
        }

        let h = self.config.dx;
        let predictor = g_mw.mapv(|component| -h * component / gn);
        let mut x_pred = self.x.clone();
        let predictor_step = self.metric.divide_sqrt(predictor.view())?;
        for (coordinate, step) in x_pred.iter_mut().zip(predictor_step.iter()) {
            *coordinate += step;
        }
        let ev_pred = surface.eval(x_pred.view())?;
        require_finite(ev_pred.0, &ev_pred.1, self.metric.len())?;
        let g_pred_mw = self.metric.divide_sqrt(ev_pred.1.view())?;
        let mut g_avg = g_mw;
        axpy(1.0, g_pred_mw.view(), &mut g_avg);
        g_avg.mapv_inplace(|v| 0.5 * v);
        let ga = nrm2(g_avg.view());
        if ga <= 1e-8 * gn {
            // Endpoint gradients cancel: the predictor crossed a root.
            let step_mw = predictor.mapv(|c| 0.5 * c);
            let step = self.metric.divide_sqrt(step_mw.view())?;
            if !step.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("irc step"));
            }
            axpy(1.0, step.view(), &mut self.x);
            let ev = surface.eval(self.x.view())?;
            require_finite(ev.0, &ev.1, self.metric.len())?;
            if self.adaptive {
                self.config.dx = (0.5 * h).max(self.min_step);
                if self.min_step <= self.max_step {
                    self.config.dx = self.config.dx.min(self.max_step);
                }
            }
            self.last_outer = Some(step);
            self.d1.fill(0.0);
            self.arc += nrm2(step_mw.view());
            let max_force = self.force_scalar(ev.1.view());
            return Ok(IrcReport {
                energy: ev.0,
                max_force,
                arc: self.arc,
                inner_steps: 2,
                at_minimum: !kicked && max_force <= self.config.force_tol,
            });
        }

        let mut dx_mw_n2 = 0.0;
        let mut weighted_step = Array1::zeros(g_avg.len());
        for (slot, &component) in weighted_step.iter_mut().zip(g_avg.iter()) {
            let dmw = -h * component / ga;
            dx_mw_n2 += dmw * dmw;
            *slot = dmw;
        }
        let s = self.metric.divide_sqrt(weighted_step.view())?;
        if !s.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("irc step"));
        }
        // A backward corrector stays while the force is above the
        // tolerance. Declaring that point a minimum stops the path short
        // of the basin the length update is still walking toward.
        axpy(1.0, s.view(), &mut self.x);
        let ev = surface.eval(self.x.view())?;
        require_finite(ev.0, &ev.1, self.metric.len())?;
        let max_force = self.force_scalar(ev.1.view());
        self.last_outer = Some(s);
        self.d1.fill(0.0);
        self.arc += dx_mw_n2.sqrt();
        self.adapt_morokuma_length(h, gn, energy0, ev_pred.0);
        Ok(IrcReport {
            energy: ev.0,
            max_force,
            arc: self.arc,
            inner_steps: 2,
            at_minimum: !kicked && max_force <= self.config.force_tol,
        })
    }

    /// Visit each accepted outer point on a fixed surface.
    ///
    /// The visitor borrows the Cartesian coordinates and the report for the
    /// same point. Sphere steps carry the accepted energy and gradient into
    /// the next step. The pair lives only for this call. An independent
    /// [`Self::step`] or [`Self::trace`] evaluates its own starting point.
    /// The step limit and stopping criterion are those of [`Self::run`].
    ///
    /// # Errors
    ///
    /// A surface error rolls back the failed step as in [`Self::step`].
    /// A visitor error stops the trace at the point passed to the visitor.
    pub fn trace<S, F>(
        &mut self,
        surface: &S,
        max_steps: usize,
        mut visit: F,
    ) -> Result<IrcReport, SaddleError>
    where
        S: PointSurface,
        F: FnMut(ArrayView1<'_, f64>, &IrcReport) -> Result<(), SaddleError>,
    {
        let mut accepted = None;
        let mut remaining = max_steps.max(1);
        loop {
            let report = self.advance(surface, &mut accepted)?;
            visit(self.position(), &report)?;
            remaining -= 1;
            if report.at_minimum || remaining == 0 {
                return Ok(report);
            }
        }
    }

    /// Follow one branch on a fixed surface, keeping the last report.
    ///
    /// Calls `step` at least once and at most `max_steps` times (`0` still takes one
    /// step), stopping at the first report with [`IrcReport::at_minimum`] set. Returns
    /// the last report.
    ///
    /// # Errors
    ///
    /// The errors of [`IrcSession::step`].
    pub fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<IrcReport, SaddleError> {
        self.trace(surface, max_steps, |_, _| Ok(()))
    }
}

fn require_finite(energy: f64, g: &Array1<f64>, n: usize) -> Result<(), SaddleError> {
    if g.len() != n {
        return Err(SaddleError::Shape(
            "irc gradient length differs from the masses".into(),
        ));
    }
    if !energy.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("irc gradient"));
    }
    Ok(())
}

/// rgmin `qn_irc_restricted` with the level shift found by bisection.
///
/// In MW coordinates `s(alpha) + d1 = V w / (|L| + alpha)` with
/// `w = |L| V^T d1 - V^T g`, so its norm falls monotonically in `alpha` and
/// the root lies in `[|w| / dx - max |L|, |w| / dx]`. rgmin's Newton search
/// starts at `alpha = 0`, a pole where a model eigenvalue is zero to
/// round-off (its denominator floor is 1e-16). Each of its 64 iterations at
/// most doubles `alpha + 1e-16`, so its last trial lies below `2^63 1e-16`,
/// about 922: a larger root (a small `dx`) is out of reach, and the radial
/// projection of that step is not the minimum of the model on the sphere.
fn sphere_increment(
    trust: &IrcTrust,
    metric: &MassMetric,
    spectrum: &ModelSpectrum,
    g: &Array1<f64>,
    inside: Inside,
) -> Result<Array1<f64>, SaddleError> {
    let g_mw = metric.divide_sqrt(g.view())?;
    let d1_mw = metric.multiply_sqrt(trust.d1.view())?;
    let step_at = |alpha: f64| -> Result<Array1<f64>, SaddleError> {
        let (s_mw, _) = qn_irc_get_s(&spectrum.evals, &spectrum.evecs, &g_mw, &d1_mw, alpha);
        metric.divide_sqrt(s_mw.view())
    };
    if !trust.dx.is_finite() {
        return Err(SaddleError::NonFinite("irc radius"));
    }
    if trust.dx <= 0.0 {
        return Err(SaddleError::Shape("irc radius must be positive".into()));
    }
    let s0 = step_at(0.0)?;
    if !s0.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("irc step"));
    }
    if trust.cons(&s0) <= trust.dx + 1e-14 {
        let s = match inside {
            Inside::Keep => s0,
            Inside::Radial => trust.project(&s0),
            Inside::Chord => chord_exit(&d1_mw, &s0, trust, metric)?,
        };
        if !s.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("irc step"));
        }
        return Ok(s);
    }
    let curvature = spectrum.evals.mapv(f64::abs);
    let w = &curvature * &spectrum.evecs.t().dot(&d1_mw) - spectrum.evecs.t().dot(&g_mw);
    if !curvature.iter().all(|v| v.is_finite()) || !w.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("irc level shift"));
    }
    let radius = |alpha: f64| {
        w.iter()
            .zip(&curvature)
            .map(|(wi, li)| (wi / (li + alpha)).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut hi = nrm2(w.view()) / trust.dx;
    if !hi.is_finite() {
        return Err(SaddleError::NonFinite("irc level shift"));
    }
    let mut lo = (hi - curvature.fold(0.0, |a: f64, &b| a.max(b))).max(0.0);
    let mut spins = 0usize;
    loop {
        spins += 1;
        if spins > 4096 {
            return Err(SaddleError::Solver(
                "IRC level shift did not converge".into(),
            ));
        }
        let mid = 0.5 * (lo + hi);
        if !mid.is_finite() || mid <= lo || mid >= hi {
            break;
        }
        let rho = radius(mid);
        if !rho.is_finite() {
            return Err(SaddleError::NonFinite("irc level shift"));
        }
        if rho > trust.dx {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = step_at(hi)?;
    if !s.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("irc step"));
    }
    Ok(s)
}

/// `s` scaled to `tau s / |s|` in MW coordinates, the root `tau >= 0` of
/// `|d1 + tau s / |s|| = dx`: past a model minimum inside the sphere to the
/// far side.
fn chord_exit(
    d1_mw: &Array1<f64>,
    s: &Array1<f64>,
    trust: &IrcTrust,
    metric: &MassMetric,
) -> Result<Array1<f64>, SaddleError> {
    let s_mw = metric.multiply_sqrt(s.view())?;
    let len = nrm2(s_mw.view());
    if len <= 1e-16 {
        return Ok(trust.project(s));
    }
    let b = dot(d1_mw.view(), s_mw.view()) / len;
    let c = dot(d1_mw.view(), d1_mw.view()) - trust.dx * trust.dx;
    let tau = -b + (b * b - c).max(0.0).sqrt();
    if !tau.is_finite() {
        return Err(SaddleError::NonFinite("irc step"));
    }
    Ok(s.mapv(|v| v * tau / len))
}

/// Mass-weighted path-orthogonal force. Algebra is `rgmin::vecops`.
fn path_projected_force(
    g: &Array1<f64>,
    d1: &Array1<f64>,
    metric: &MassMetric,
) -> Result<Array1<f64>, SaddleError> {
    let d1m = metric.multiply_sqrt(d1.view())?;
    let mut gm = metric.divide_sqrt(g.view())?;
    let dn = nrm2(d1m.view());
    if dn > 1e-16 {
        let proj = dot(d1m.view(), gm.view()) / dn;
        axpy(-proj / dn, d1m.view(), &mut gm);
    }
    let n = g.len().min(d1.len()).min(metric.len()).min(gm.len());
    let mut force = Array1::zeros(g.len());
    for i in 0..n {
        force[i] = -gm[i] * metric.sqrt_at(i);
    }
    Ok(force)
}

/// Finite-difference Hessian action `H v` at `x` with the forward
/// difference of gradients: one surface call per action.
fn hessian_action<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    g0: ArrayView1<f64>,
    v: ArrayView1<f64>,
    dr: f64,
) -> Result<Array1<f64>, SaddleError> {
    if let Some(hv) = surface.hessian_vector(x, v)? {
        return Ok(hv);
    }
    let magnitude = v.dot(&v).sqrt();
    if !magnitude.is_finite() {
        return Err(SaddleError::NonFinite("irc curvature"));
    }
    if magnitude == 0.0 {
        return Ok(Array1::zeros(v.len()));
    }
    if !dr.is_finite() || dr == 0.0 {
        return Err(SaddleError::NonFinite("irc hessian step"));
    }
    let unit = &v / magnitude;
    let shifted = &x + &(&unit * dr);
    let (_, g1) = surface.eval(shifted.view())?;
    if g1.len() != g0.len() {
        return Err(SaddleError::Shape(
            "irc gradient length differs from the masses".into(),
        ));
    }
    if !g1.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("irc gradient"));
    }
    let hv = (&g1 - &g0) * (magnitude / dr);
    if !hv.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("irc curvature"));
    }
    Ok(hv)
}

/// `M^{-1/2} H M^{-1/2}` on the complement of the excluded directions.
struct FdHvp<'a, S: PointSurface> {
    surface: &'a S,
    g0: Array1<f64>,
    metric: &'a MassMetric,
    dr: f64,
    fail: RefCell<Option<SaddleError>>,
    space: Complement,
}

impl<S: PointSurface> ApplyHessian for FdHvp<'_, S> {
    fn apply_hessian(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        let lifted = self.space.lift(v);
        let cartesian = match self.metric.divide_sqrt(lifted.view()) {
            Ok(cartesian) => cartesian,
            Err(error) => {
                self.fail.replace(Some(error));
                return Array1::zeros(v.len());
            }
        };
        match hessian_action(self.surface, x, self.g0.view(), cartesian.view(), self.dr) {
            Ok(hv) => match self.metric.divide_sqrt(hv.view()) {
                Ok(weighted) => self.space.reduce(weighted.view()),
                Err(error) => {
                    self.fail.replace(Some(error));
                    Array1::zeros(v.len())
                }
            },
            Err(error) => {
                self.fail.replace(Some(error));
                Array1::zeros(v.len())
            }
        }
    }
}

/// Lowest eigenpair of the mass-weighted Hessian at `x`, with the mode
/// returned as a Cartesian displacement `M^{-1/2} u`. A Cartesian excluded
/// direction `e` is the mass-weighted direction `M^{1/2} e`.
fn lowest_via_fd<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    g0: ArrayView1<f64>,
    metric: &MassMetric,
    seed: Array1<f64>,
    dr: f64,
    params: EigenParams,
) -> Result<(Array1<f64>, f64, usize), SaddleError> {
    let excluded = surface.excluded_modes(x)?;
    if excluded.ncols() != x.len() || !excluded.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::Shape(
            "minimum-mode excluded directions".into(),
        ));
    }
    let mut space = Complement::new(x.len());
    for direction in excluded.rows() {
        space.exclude(metric.multiply_sqrt(direction)?.view());
    }
    if space.dimension() == 0 {
        return Err(SaddleError::Shape("minimum-mode space is empty".into()));
    }
    let mut reduced_seed = space.reduce(metric.multiply_sqrt(seed.view())?.view());
    if reduced_seed.dot(&reduced_seed).sqrt() <= 64.0 * f64::EPSILON {
        reduced_seed = Array1::from_iter(
            (0..space.dimension()).map(|i| ((i + 1) as f64 * 1.618033988749895).sin()),
        );
    }
    let h = FdHvp {
        surface,
        g0: g0.to_owned(),
        metric,
        dr,
        fail: RefCell::new(None),
        space,
    };
    let out = match rgmin::lowest_mode(&h, x, reduced_seed.view(), &params) {
        Ok(o) => o,
        Err(e) => {
            if let Some(surf) = h.fail.into_inner() {
                return Err(surf);
            }
            return Err(SaddleError::Solver(format!("IRC lowest mode: {e}")));
        }
    };
    if let Some(surf) = h.fail.into_inner() {
        return Err(surf);
    }
    if !out.vector.iter().all(|v| v.is_finite()) || !out.value.is_finite() {
        return Err(SaddleError::NonFinite("lowest-mode eigenpair"));
    }
    let lifted = h.space.lift(out.vector.view());
    let mode = metric.divide_sqrt(lifted.view())?;
    Ok((mode, out.value, out.actions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MassMetric;

    struct Well;

    impl PointSurface for Well {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let t = x[0];
            let mut g = Array1::zeros(x.len());
            g[0] = 4.0 * t * (t * t - 1.0);
            Ok(((t * t - 1.0).powi(2), g))
        }
    }

    fn session(dx: f64, masses: Array1<f64>, saddle: Array1<f64>) -> IrcSession {
        let mut mode = Array1::zeros(saddle.len());
        mode[0] = 1.0;
        IrcSession::new(
            IrcConfig::default().with_dx(dx).with_force_tol(1e-3),
            saddle,
            masses,
            mode,
            IrcDirection::Forward,
        )
        .unwrap()
    }

    fn mw_radius(x: &Array1<f64>, center: &Array1<f64>, masses: &Array1<f64>) -> f64 {
        let s = x - center;
        IrcTrust::from_atom_masses(Array1::zeros(x.len()), masses.as_slice().unwrap(), 0.0).cons(&s)
    }

    #[test]
    fn stalled_gs2_step_uses_the_downhill_chord_of_the_requested_sphere() {
        // Near the saddle, a stiff transverse spring makes the local model
        // overshoot even at the smallest radius.
        struct Valley;
        impl PointSurface for Valley {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                let (e, mut g) = Well.eval(x)?;
                g[1] = 200.0 * x[1];
                Ok((e + 100.0 * x[1] * x[1], g))
            }
        }

        for sign in [1.0, -1.0] {
            let mut walk = session(0.01, Array1::ones(2), Array1::zeros(6));
            walk.config.kind = IrcKind::Gs2;
            walk.config.force_tol = 0.05;
            if sign < 0.0 {
                walk.set_direction(IrcDirection::Reverse);
            }
            walk.first = false;
            walk.config.dx = 1.0e-4;
            walk.arc = 1.0e-4;
            walk.x[0] = sign * 1.0e-4;
            walk.x[1] = 5.0e-6;
            let start = walk.x.clone();
            let (initial, g) = Valley.eval(start.view()).unwrap();
            let radius = 0.5 * walk.dx_target;
            let pivot = &start - &(&g * (radius / nrm2(g.view())));
            let report = walk.step(&Valley).unwrap();
            assert!(!report.at_minimum);
            assert!(report.energy < initial);
            assert_eq!(
                report.energy.to_bits(),
                Valley.eval(walk.x.view()).unwrap().0.to_bits()
            );
            assert_eq!(report.inner_steps, 2);
            assert!(sign * (walk.x[0] - start[0]) > 0.0);
            assert_eq!(walk.x[1].to_bits(), start[1].to_bits());
            assert!((nrm2((&walk.x - &pivot).view()) - radius).abs() < 1.0e-14);
            assert!((report.arc - 1.0e-4 - nrm2((&walk.x - start).view())).abs() < 1.0e-14);
        }
    }

    #[test]
    fn gs2_run_carries_the_accepted_gradient() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Default)]
        struct CountedWell(AtomicUsize);

        impl PointSurface for CountedWell {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Well.eval(x)
            }
        }

        let branch = || {
            let mut mode = Array1::zeros(6);
            mode[0] = 1.0;
            IrcSession::new(
                IrcConfig::default().with_kind(IrcKind::Gs2),
                Array1::zeros(6),
                Array1::ones(2),
                mode,
                IrcDirection::Forward,
            )
            .unwrap()
        };
        let separate = CountedWell::default();
        let mut reference = branch();
        let mut steps = 0;
        let expected = loop {
            let point = reference.step(&separate).unwrap();
            steps += 1;
            if point.at_minimum || steps == 12 {
                break point;
            }
        };
        assert!(steps > 1);
        let continuous = CountedWell::default();
        let mut walk = branch();
        let actual = walk.run(&continuous, 12).unwrap();
        assert_eq!(actual.energy.to_bits(), expected.energy.to_bits());
        assert_eq!(actual.max_force.to_bits(), expected.max_force.to_bits());
        assert_eq!(actual.arc.to_bits(), expected.arc.to_bits());
        assert_eq!(actual.at_minimum, expected.at_minimum);
        assert_eq!(
            walk.position().mapv(f64::to_bits),
            reference.position().mapv(f64::to_bits)
        );
        assert_eq!(
            continuous.0.load(Ordering::Relaxed) + steps - 1,
            separate.0.load(Ordering::Relaxed)
        );

        let mut visited = branch();
        let mut independent = branch();
        let mut seen = 0;
        visited
            .trace(&Well, 12, |x, report| {
                let point = independent.step(&Well)?;
                seen += 1;
                assert_eq!(
                    x.mapv(f64::to_bits),
                    independent.position().mapv(f64::to_bits)
                );
                assert_eq!(point.energy.to_bits(), report.energy.to_bits());
                assert_eq!(point.max_force.to_bits(), report.max_force.to_bits());
                assert_eq!(point.arc.to_bits(), report.arc.to_bits());
                assert_eq!(point.inner_steps, report.inner_steps);
                assert_eq!(point.at_minimum, report.at_minimum);
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, steps);
    }

    #[test]
    fn a_trace_stops_at_the_visited_point_and_drops_its_sample() {
        let mut walk = session(0.1, Array1::ones(2), Array1::zeros(6));
        let mut saved = Array1::zeros(6);
        let result = walk.trace(&Well, 5, |x, report| {
            saved.assign(&x);
            assert_eq!(Well.eval(x)?.0.to_bits(), report.energy.to_bits());
            Err(SaddleError::Surface("stop".into()))
        });
        assert!(matches!(result, Err(SaddleError::Surface(_))));
        assert_eq!(walk.position(), saved.view());

        struct Changed(Array1<f64>);
        impl PointSurface for Changed {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                assert_eq!(x, self.0.view());
                Err(SaddleError::Surface("new surface".into()))
            }
        }
        let result = walk.run(&Changed(saved.clone()), 1);
        assert!(matches!(result, Err(SaddleError::Surface(ref s)) if s == "new surface"));
        assert_eq!(walk.position(), saved.view());
    }

    #[test]
    fn failed_outer_step_retries_from_the_same_point_and_model() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Bend {
            calls: AtomicUsize,
            fail: usize,
            nonfinite: bool,
        }

        impl PointSurface for Bend {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                let (mut energy, mut gradient) = Well.eval(x)?;
                let bend = x[1] - 3.0 * x[0] * x[0];
                energy += 2.0 * bend * bend;
                gradient[0] -= 24.0 * x[0] * bend;
                gradient[1] = 4.0 * bend;
                if call == self.fail {
                    if !self.nonfinite {
                        return Err(SaddleError::NonFinite("surface error"));
                    }
                    gradient[0] = f64::NAN;
                }
                Ok((energy, gradient))
            }
        }

        let surface = |fail, nonfinite| Bend {
            calls: AtomicUsize::new(0),
            fail,
            nonfinite,
        };
        for kind in [IrcKind::Gs2, IrcKind::SellaSphere, IrcKind::Morokuma] {
            let start = || {
                IrcSession::new(
                    IrcConfig::default().with_kind(kind).with_force_tol(1e-6),
                    Array1::from(vec![0.0, -0.0, 0.0]),
                    Array1::ones(1),
                    Array1::from(vec![1.0, 0.0, 0.0]),
                    IrcDirection::Forward,
                )
                .unwrap()
            };
            let mut clean = start();
            for step in 0..2 {
                let reference = surface(0, false);
                let expected = clean.step(&reference).unwrap();
                let calls = reference.calls.load(Ordering::Relaxed);
                assert!(calls >= 2, "{kind:?} did not evaluate a trial");
                for fail in 1..=calls {
                    for nonfinite in [false, true] {
                        let mut retry = start();
                        for _ in 0..step {
                            retry.step(&surface(0, false)).unwrap();
                        }
                        let position = retry.x.mapv(f64::to_bits);
                        let offset = retry.d1.mapv(f64::to_bits);
                        let arc = retry.arc.to_bits();
                        let model = retry.hess.hessian().mapv(f64::to_bits);
                        assert!(retry.step(&surface(fail, nonfinite)).is_err());
                        assert_eq!(retry.x.mapv(f64::to_bits), position, "{kind:?} call {fail}");
                        assert_eq!(retry.d1.mapv(f64::to_bits), offset);
                        assert_eq!(retry.arc.to_bits(), arc);
                        assert_eq!(retry.hess.hessian().mapv(f64::to_bits), model);
                        let again = surface(0, false);
                        let report = retry.step(&again).unwrap();
                        assert_eq!(again.calls.load(Ordering::Relaxed), calls);
                        assert_eq!(report.energy.to_bits(), expected.energy.to_bits());
                        assert_eq!(report.max_force.to_bits(), expected.max_force.to_bits());
                        assert_eq!(report.arc.to_bits(), expected.arc.to_bits());
                        assert_eq!(report.at_minimum, expected.at_minimum);
                        assert_eq!(report.inner_steps, expected.inner_steps);
                        assert_eq!(retry.x.mapv(f64::to_bits), clean.x.mapv(f64::to_bits));
                        assert_eq!(retry.hess_pairs, clean.hess_pairs);
                        assert_eq!(retry.hess.hessian(), clean.hess.hessian());
                    }
                }
            }
        }
    }

    #[test]
    fn default_kind_is_the_sella_sphere() {
        assert_eq!(IrcConfig::default().kind, IrcKind::SellaSphere);
    }

    #[test]
    fn euclidean_session_kicks_an_arbitrary_dimension_by_dx() {
        let dx = 0.15;
        let saddle = Array1::zeros(5);
        let mode: Array1<f64> = Array1::from(vec![1.0, 2.0, -1.0, 0.5, 0.25]);
        let unit_mode = &mode / mode.dot(&mode).sqrt();
        let mut irc = IrcSession::new_euclidean(
            IrcConfig::default()
                .with_dx(dx)
                .with_force_tol(1e-12)
                .with_max_inner(1),
            saddle.clone(),
            mode,
            IrcDirection::Forward,
        )
        .unwrap();

        let _ = irc.step(&Flat).unwrap();
        let displacement = irc.position().to_owned() - &saddle;

        assert!((displacement.dot(&displacement).sqrt() - dx).abs() < 1e-12);
        assert!((displacement.dot(&unit_mode) - dx).abs() < 1e-12);
    }

    #[test]
    fn euclidean_morokuma_corrector_has_length_dx_in_five_dimensions() {
        let dx = 0.15;
        let saddle = Array1::zeros(5);
        let mut mode = Array1::zeros(5);
        mode[0] = 1.0;
        let mut irc = IrcSession::new_euclidean(
            IrcConfig::default()
                .with_dx(dx)
                .with_force_tol(1e-12)
                .with_kind(IrcKind::Morokuma),
            saddle,
            mode,
            IrcDirection::Forward,
        )
        .unwrap();

        let _ = irc.step(&Well).unwrap();
        let kicked = irc.position().to_owned();
        let _ = irc.step(&Well).unwrap();
        let displacement = irc.position().to_owned() - &kicked;

        assert!((displacement.dot(&displacement).sqrt() - dx).abs() < 1e-8);
    }

    #[test]
    fn morokuma_corrector_has_mw_length_dx() {
        let dx = 0.15;
        let masses = Array1::from(vec![1.0, 1.0]);
        let saddle = Array1::zeros(6);
        let mut irc = IrcSession::new(
            IrcConfig::default()
                .with_dx(dx)
                .with_force_tol(1e-12)
                .with_kind(IrcKind::Morokuma),
            saddle.clone(),
            masses.clone(),
            {
                let mut mode = Array1::zeros(6);
                mode[0] = 1.0;
                mode
            },
            IrcDirection::Forward,
        )
        .unwrap();
        let x0 = irc.position().to_owned();
        let _ = irc.step(&Well).unwrap();
        let kicked = irc.position().to_owned();
        let _ = irc.step(&Well).unwrap();
        let x2 = irc.position().to_owned();
        let r = mw_radius(&x2, &kicked, &masses);
        assert!(
            (r - dx).abs() < 1e-8,
            "Morokuma ||dx||_M={r} h={dx} from {kicked:?} to {x2:?} kick-from {x0:?}"
        );
    }

    /// E = -0.5 x^2 along the first coordinate. Records every evaluated x0.
    struct Concave {
        seen: std::sync::Mutex<Vec<f64>>,
    }

    impl PointSurface for Concave {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.seen.lock().expect("concave log").push(x[0]);
            let mut g = Array1::zeros(x.len());
            g[0] = -x[0];
            for i in 1..x.len() {
                g[i] = x[i];
            }
            let mut energy = -0.5 * x[0] * x[0];
            for i in 1..x.len() {
                energy += 0.5 * x[i] * x[i];
            }
            Ok((energy, g))
        }
    }

    fn morokuma_session(dx: f64, kick: f64, adaptive: bool, masses: Array1<f64>) -> IrcSession {
        let mut mode = Array1::zeros(3 * masses.len());
        mode[0] = 1.0;
        IrcSession::new(
            IrcConfig::default()
                .with_dx(dx)
                .with_kick(kick)
                .with_max_step(0.3)
                .with_min_step(0.01)
                .with_adaptive(adaptive)
                .with_force_tol(1e-12)
                .with_force_gate(crate::ForceGate::MassWeightedL2)
                .with_kind(IrcKind::Morokuma),
            Array1::zeros(mode.len()),
            masses,
            mode,
            IrcDirection::Forward,
        )
        .unwrap()
    }

    #[test]
    fn morokuma_kick_is_independent_of_the_corrector_length() {
        let mut irc = morokuma_session(0.1, 0.04, false, Array1::from(vec![1.0, 1.0]));
        let surface = Concave {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        irc.step(&surface).unwrap();
        let seen = surface.seen.lock().expect("kick log");
        assert!(
            (seen[0] - 0.04).abs() < 1e-12,
            "first sample is the kick, got {seen:?}"
        );
        assert!((irc.position()[0] - 0.14).abs() < 1e-8);
    }

    #[test]
    fn morokuma_adaptive_grows_on_a_concave_coordinate() {
        let mut irc = morokuma_session(0.1, 0.1, true, Array1::ones(2));
        let surface = Concave {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        for _ in 0..6 {
            irc.step(&surface).unwrap();
        }
        let firsts: Vec<f64> = {
            let seen = surface.seen.lock().expect("adaptive log");
            seen.iter().step_by(3).copied().collect()
        };
        let expect = [0.1, 0.2, 0.32, 0.464, 0.6368, 0.84416];
        assert_eq!(firsts.len(), expect.len(), "{firsts:?}");
        for (got, want) in firsts.iter().zip(expect) {
            assert!((got - want).abs() < 1e-12, "samples {firsts:?}");
        }
        irc.set_direction(IrcDirection::Forward);
        irc.step(&surface).unwrap();
        let seen = surface.seen.lock().expect("reset log");
        let restarted = seen[seen.len() - 3];
        assert!(
            (restarted - 0.1).abs() < 1e-12,
            "set_direction keeps the kick, got {restarted}"
        );
        assert!(
            (irc.position()[0] - 0.2).abs() < 1e-8,
            "set_direction restores the requested corrector length, got {}",
            irc.position()[0]
        );
    }

    /// E = -0.5 x^2 + 0.5 x^4. Minima at ±1/sqrt(2). A reversal that
    /// stops above the force tolerance never reaches them.
    struct QuarticWell;

    impl PointSurface for QuarticWell {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let x0 = x[0];
            let mut g = Array1::zeros(x.len());
            g[0] = -x0 + 2.0 * x0 * x0 * x0;
            let mut energy = -0.5 * x0 * x0 + 0.5 * x0 * x0 * x0 * x0;
            for i in 1..x.len() {
                g[i] = x[i];
                energy += 0.5 * x[i] * x[i];
            }
            Ok((energy, g))
        }
    }

    fn quartic_session(adaptive: bool) -> IrcSession {
        let mut mode = Array1::zeros(3);
        mode[0] = 1.0;
        IrcSession::new(
            IrcConfig::default()
                .with_dx(0.1)
                .with_kick(0.1)
                .with_max_step(0.2)
                .with_min_step(0.01)
                .with_adaptive(adaptive)
                .with_force_tol(0.05)
                .with_force_gate(crate::ForceGate::MassWeightedL2)
                .with_kind(IrcKind::Morokuma),
            Array1::zeros(3),
            Array1::ones(1),
            mode,
            IrcDirection::Forward,
        )
        .unwrap()
    }

    #[test]
    fn morokuma_reaches_the_quartic_double_well() {
        for adaptive in [false, true] {
            let mut irc = quartic_session(adaptive);
            let mut report = irc.step(&QuarticWell).unwrap();
            for _ in 0..40 {
                if report.at_minimum {
                    break;
                }
                report = irc.step(&QuarticWell).unwrap();
            }
            let x = irc.position()[0];
            assert!(report.at_minimum, "adaptive={adaptive} x={x}");
            assert!(
                report.max_force <= 0.05,
                "adaptive={adaptive} force {} at {x}",
                report.max_force
            );
            let expect = if adaptive { 0.7192 } else { 0.7 };
            assert!(
                (x - expect).abs() < 1e-8,
                "adaptive={adaptive} x={x} expect={expect}"
            );
        }
    }

    #[test]
    fn morokuma_mass_weighted_gate_stops_when_cartesian_l2_does_not() {
        let masses = Array1::from(vec![100.0, 1.0]);
        let mut mode = Array1::zeros(6);
        mode[0] = 1.0;
        let config = IrcConfig::default()
            .with_dx(0.1)
            .with_kick(0.1)
            .with_force_tol(0.005)
            .with_kind(IrcKind::Morokuma);
        let mut weighted = IrcSession::new(
            config
                .clone()
                .with_force_gate(crate::ForceGate::MassWeightedL2),
            Array1::zeros(6),
            masses.clone(),
            mode.clone(),
            IrcDirection::Forward,
        )
        .unwrap();
        let mut cartesian = IrcSession::new(
            config.with_force_gate(crate::ForceGate::L2Norm),
            Array1::zeros(6),
            masses,
            mode,
            IrcDirection::Forward,
        )
        .unwrap();
        let surface = Concave {
            seen: std::sync::Mutex::new(Vec::new()),
        };
        assert!(!weighted.step(&surface).unwrap().at_minimum);
        assert!(weighted.step(&surface).unwrap().at_minimum);
        assert!(!cartesian.step(&surface).unwrap().at_minimum);
        assert!(!cartesian.step(&surface).unwrap().at_minimum);
    }

    #[test]
    fn kick_lands_on_the_mw_sphere() {
        let dx = 0.15;
        let masses = Array1::from(vec![1.0, 4.0]);
        let saddle = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut irc = session(dx, masses.clone(), saddle.clone());
        let _ = irc.step(&Well).unwrap();
        let r = mw_radius(&irc.position().to_owned(), &saddle, &masses);
        assert!((r - dx).abs() < 1e-10, "cons={r} dx={dx}");
    }

    struct Flat;

    impl PointSurface for Flat {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.0, Array1::zeros(x.len())))
        }
    }

    #[test]
    fn unequal_mass_kick_is_not_the_euclidean_sphere() {
        let dx = 0.2;
        let masses = Array1::from(vec![1.0, 16.0]);
        let saddle = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut mode = Array1::zeros(6);
        mode[0] = 1.0;
        mode[3] = 1.0;
        let mut irc = IrcSession::new(
            IrcConfig::default()
                .with_dx(dx)
                .with_force_tol(1e-12)
                .with_max_inner(1),
            saddle.clone(),
            masses.clone(),
            mode,
            IrcDirection::Forward,
        )
        .unwrap();
        let _ = irc.step(&Flat).unwrap();
        let x = irc.position().to_owned();
        let r = mw_radius(&x, &saddle, &masses);
        assert!((r - dx).abs() < 1e-10, "cons={r} dx={dx}");
        let eucl = (&x - &saddle).iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (eucl - dx).abs() > 1e-6,
            "unequal-mass kick must not sit on the Euclidean sphere (eucl={eucl})"
        );
    }

    #[test]
    fn inner_sella_step_stays_on_the_mw_sphere() {
        let dx = 0.15;
        let masses = Array1::from(vec![1.0, 4.0]);
        let saddle = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut irc = session(dx, masses.clone(), saddle.clone());
        let _ = irc.step(&Well).unwrap();
        let kicked = irc.position().to_owned();
        let _report = irc.step(&Well).unwrap();
        let r = mw_radius(&irc.position().to_owned(), &kicked, &masses);
        assert!(
            (r - dx).abs() < 1e-8,
            "inner step left the MW sphere: cons={r} dx={dx}"
        );
    }

    #[test]
    fn gs2_arc_adds_the_mw_chord_of_each_step() {
        let masses = Array1::from(vec![1.0, 4.0]);
        let metric = MassMetric::atoms(masses.view(), 6).unwrap();
        let saddle = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut mode = Array1::zeros(6);
        mode[0] = 1.0;
        mode[3] = 1.0;
        let mut irc = IrcSession::new(
            IrcConfig::default()
                .with_dx(0.15)
                .with_force_tol(1e-3)
                .with_kind(IrcKind::Gs2),
            saddle.clone(),
            masses,
            mode,
            IrcDirection::Forward,
        )
        .unwrap();
        let mut last = saddle;
        let mut arc = 0.0;
        for _ in 0..4 {
            let report = irc.step(&Well).unwrap();
            let x = irc.position().to_owned();
            arc += nrm2(metric.multiply_sqrt((&x - &last).view()).unwrap().view());
            assert_eq!(report.arc, arc);
            last = x;
        }
    }

    /// From the saddle of the double well at 0 to its minimum at 1. An atom
    /// of mass 4 makes every length of the metric twice that of `x`.
    #[test]
    fn the_arc_is_the_length_of_the_path_that_is_kept() {
        let mut mode = Array1::zeros(3);
        mode[0] = 1.0;
        for kind in [IrcKind::SellaSphere, IrcKind::Gs2, IrcKind::Morokuma] {
            let (mut refused, mut returned) = (0, 0);
            for hundredths in 5..60 {
                let dx = 0.02 * f64::from(hundredths);
                let mut irc = IrcSession::new(
                    IrcConfig::default()
                        .with_dx(dx)
                        .with_force_tol(1e-3)
                        .with_kind(kind),
                    Array1::zeros(3),
                    Array1::from(vec![4.0]),
                    mode.clone(),
                    IrcDirection::Forward,
                )
                .unwrap();
                // The kick, which the arc of a Morokuma branch leaves out.
                let start = if kind == IrcKind::Morokuma { dx } else { 0.0 };
                let (mut last, mut arc) = (start, 0.0);
                for step in 1..=100 {
                    let radius = irc.config.dx;
                    let report = irc.step(&Well).unwrap();
                    let here = 2.0 * irc.position()[0];
                    let moved = (here - last).abs();
                    // Without a trial only the return to the point before moves.
                    let back = report.inner_steps == 0 && moved > 0.0;
                    refused += usize::from(irc.config.dx < radius);
                    returned += usize::from(back);
                    let grown = report.arc - arc;
                    let expected = if back { -moved } else { moved };
                    assert!(
                        (grown - expected).abs() <= 1e-8,
                        "{kind:?} dx {dx} step {step}: arc {grown} for {expected}"
                    );
                    (last, arc) = (here, report.arc);
                    if report.at_minimum {
                        break;
                    }
                }
            }
            if kind == IrcKind::Morokuma {
                assert!(returned > 0, "no step went back");
            } else {
                assert!(refused > 0, "{kind:?}: no trial was refused");
            }
        }
    }

    #[test]
    fn interior_gs2_step_runs_on_where_the_radial_one_stays() {
        let dx = 0.2;
        let metric = MassMetric::atoms(Array1::from(vec![1.0, 4.0]).view(), 6).unwrap();
        let sqrtm = metric.sqrt_vector();
        let mut d1_mw = Array1::zeros(6);
        d1_mw[3] = dx;
        let trust = IrcTrust::new(metric.divide_sqrt(d1_mw.view()).unwrap(), sqrtm.clone(), dx);
        let toward_centre = metric.divide_sqrt((&d1_mw * -0.3).view()).unwrap();
        let radial = metric
            .multiply_sqrt(trust.project(&toward_centre).view())
            .unwrap();
        assert!(nrm2(radial.view()) < 1e-12, "{radial}");
        let chord = metric
            .multiply_sqrt(
                chord_exit(&d1_mw, &toward_centre, &trust, &metric)
                    .unwrap()
                    .view(),
            )
            .unwrap();
        assert!(nrm2((&chord + &d1_mw * 2.0).view()) < 1e-12, "{chord}");

        let mut oblique_mw = &d1_mw * -0.3;
        oblique_mw[0] = 0.05;
        let s = chord_exit(
            &d1_mw,
            &metric.divide_sqrt(oblique_mw.view()).unwrap(),
            &trust,
            &metric,
        )
        .unwrap();
        assert!((trust.cons(&s) - dx).abs() < 1e-12);
        let s_mw = metric.multiply_sqrt(s.view()).unwrap();
        let cos =
            dot(s_mw.view(), oblique_mw.view()) / (nrm2(s_mw.view()) * nrm2(oblique_mw.view()));
        assert!((cos - 1.0).abs() < 1e-12, "cos {cos}");
    }

    fn sorted(v: &Array1<f64>) -> Vec<f64> {
        let mut out = v.to_vec();
        out.sort_by(f64::total_cmp);
        out
    }

    fn assert_spectrum_matches_rgmin(irc: &IrcSession) {
        let spectrum = irc.model_spectrum().unwrap();
        assert_eq!(spectrum.posdef, irc.hess.is_posdef());
        let ours = sorted(&spectrum.evals);
        let rgmin = sorted(&irc.hess.eigh().0);
        for (a, b) in ours.iter().zip(&rgmin) {
            assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{a} against {b}");
        }
    }

    #[test]
    fn model_spectrum_above_the_jacobi_limit_matches_rgmin() {
        let n = DENSE_JACOBI_LIMIT + 22;
        let mut mode = Array1::zeros(n);
        mode[0] = 1.0;
        let mut irc = IrcSession::new_euclidean(
            IrcConfig::default(),
            Array1::zeros(n),
            mode.clone(),
            IrcDirection::Forward,
        )
        .unwrap();
        assert_spectrum_matches_rgmin(&irc);
        assert!(!irc.model_spectrum().unwrap().posdef);

        let flat = Array1::from_iter((0..n).map(|i| ((i + 1) as f64 * 0.37).sin()));
        irc.update_model(&flat, &(-&flat));
        assert_eq!(irc.hess_pairs, 0);
        assert_spectrum_matches_rgmin(&irc);

        irc.update_model(&mode, &(&mode * 2.0));
        assert_eq!(irc.hess_pairs, 1);
        assert_spectrum_matches_rgmin(&irc);
        assert!(irc.model_spectrum().unwrap().posdef);

        let s = Array1::from_iter((0..n).map(|i| ((i + 1) as f64 * 1.3).cos()));
        let y = Array1::from_iter((0..n).map(|i| s[i] * (1.0 + 0.01 * i as f64)));
        irc.update_model(&s, &y);
        assert_eq!(irc.hess_pairs, 2);
        assert_spectrum_matches_rgmin(&irc);
    }

    #[test]
    fn a_pair_updates_the_model_alike_at_any_length() {
        let session = || {
            IrcSession::new_euclidean(
                IrcConfig::default(),
                Array1::zeros(2),
                Array1::from(vec![1.0, 0.0]),
                IrcDirection::Forward,
            )
            .unwrap()
        };
        let s = Array1::from(vec![0.6, 0.8]);
        let y = Array1::from(vec![0.6 * 1282.0, 0.8 * 3.0]);
        let mut unit = session();
        unit.update_model(&s, &y);
        assert_eq!(unit.hess_pairs, 1);
        // A power of two scales the pair without rounding.
        let short = 2f64.powi(-27);
        let mut scaled = session();
        scaled.update_model(&(&s * short), &(&y * short));
        assert_eq!(scaled.hess_pairs, 1);
        assert_eq!(scaled.hess.hessian(), unit.hess.hessian());
    }

    #[test]
    fn dx_doubles_back_to_the_requested_radius() {
        let dx = 0.15;
        let masses = Array1::from(vec![1.0, 1.0]);
        let mut irc = session(dx, masses, Array1::zeros(6));
        let _ = irc.step(&Well).unwrap();
        irc.config.dx = dx / 8.0;
        for expected in [dx / 4.0, dx / 2.0, dx, dx] {
            let report = irc.step(&Well).unwrap();
            assert!(!report.at_minimum);
            assert_eq!(irc.config.dx, expected);
        }
    }

    #[test]
    fn a_refused_trial_leaves_the_point_that_has_the_energy() {
        let mut refused = 0;
        for hundredths in 5..60 {
            let dx = f64::from(hundredths) * 0.01;
            let mut irc = session(dx, Array1::ones(1), Array1::zeros(3));
            for _ in 0..100 {
                let radius = irc.config.dx;
                let report = irc.step(&Well).unwrap();
                let (energy, _) = Well.eval(irc.position()).unwrap();
                assert_eq!(report.energy.to_bits(), energy.to_bits(), "radius {dx}");
                refused += usize::from(irc.config.dx < radius);
                if report.at_minimum {
                    break;
                }
            }
        }
        assert!(refused > 0, "no trial was refused");
    }

    #[test]
    fn mass_weighted_well_path_matches_the_previous_metric() {
        let dx = 0.15;
        let masses = Array1::from(vec![1.0, 4.0]);
        let saddle = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut irc = session(dx, masses, saddle);
        let expected_arc = [
            0x3fc3_3333_3333_3333,
            0x3fd3_3333_3333_3333,
            0x3fdc_cccc_cccc_cccc,
            0x3fe3_3333_3333_3333,
        ];
        let expected_pos = [
            [0x3fc3_3333_3333_3333, 0, 0, 0x3ff0_0000_0000_0000, 0, 0],
            [0x3fd3_3333_3333_3333, 0, 0, 0x3ff0_0000_0000_0000, 0, 0],
            [0x3fdc_cccc_cccc_cccc, 0, 0, 0x3ff0_0000_0000_0000, 0, 0],
            [0x3fe3_3333_3333_3332, 0, 0, 0x3ff0_0000_0000_0000, 0, 0],
        ];
        for (step, (arc_bits, pos_bits)) in expected_arc.into_iter().zip(expected_pos).enumerate() {
            let report = irc.step(&Well).unwrap();
            assert_eq!(report.arc.to_bits(), arc_bits, "arc at step {step}");
            for (coordinate, bit) in irc.position().iter().zip(pos_bits) {
                assert_eq!(coordinate.to_bits(), bit, "position at step {step}");
            }
        }
    }

    #[test]
    fn unequal_mass_kick_matches_the_previous_metric() {
        let dx = 0.2;
        let masses = Array1::from(vec![1.0, 16.0]);
        let saddle = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut mode = Array1::zeros(6);
        mode[0] = 1.0;
        mode[3] = 1.0;
        let mut irc = IrcSession::new(
            IrcConfig::default()
                .with_dx(dx)
                .with_force_tol(1e-12)
                .with_max_inner(1),
            saddle,
            masses,
            mode,
            IrcDirection::Forward,
        )
        .unwrap();
        let report = irc.step(&Flat).unwrap();
        assert_eq!(report.arc.to_bits(), 0x3fc9_9999_9999_999a);
        let expected = [0x3fa8_d5ed_070e_f27d, 0, 0, 0x3ff0_c6af_6838_7794, 0, 0];
        for (coordinate, bit) in irc.position().iter().zip(expected) {
            assert_eq!(coordinate.to_bits(), bit);
        }
    }

    #[test]
    fn each_branch_starts_at_the_requested_radius() {
        let dx = 0.15;
        let masses = Array1::from(vec![1.0, 1.0]);
        let saddle = Array1::zeros(6);
        let mut irc = session(dx, masses.clone(), saddle.clone());
        irc.config.dx = dx / 16.0;
        irc.set_direction(IrcDirection::Reverse);
        assert_eq!(irc.config.dx, dx);
        let _ = irc.step(&Well).unwrap();
        let r = mw_radius(&irc.position().to_owned(), &saddle, &masses);
        assert!((r - dx).abs() < 1e-10, "cons={r} dx={dx}");
    }
}
