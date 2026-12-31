//! Solid-state minimum-mode search on atoms plus cell strain.
//!
//! The translation is the dimer or Lanczos step already in
//! [`crate::minmode`]: the lowest mode of the generalized Hessian, the
//! force inverted along it, and one rgmin step on that vector.
//! Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
//! doi:10.3389/fchem.2026.1807063, Equation 3, is that reflected force.
//! The same search in eOn is the dimer of Goswami, Masterov, Kamath,
//! Peña-Torres, and Jónsson, J. Chem. Theory Comput. 21, 7935 (2025),
//! doi:10.1021/acs.jctc.5c00866. Force calls below are counted as in
//! Goswami, AIP Advances 15, 085210 (2025), doi:10.1063/5.0283639.
//!
//! The coordinate those steppers see is the solid-state dimer of Xiao,
//! Sheppard, Rogal, and Henkelman, J. Chem. Phys. 140, 174104 (2014),
//! doi:10.1063/1.4873437. Strain sits next to the atomic displacement
//! with the Jacobian of Sheppard, Xiao, Chemelewski, Johnson, and
//! Henkelman, J. Chem. Phys. 136, 074103 (2012), doi:10.1063/1.3684549,
//!
//! `J = V^{1/3} N^{1/6}`,
//!
//! fixed from the cell at the start of the search. The generalized
//! cell force is `-(V/J) σ` at that reference, with `σ` the Cauchy
//! stress, and the chain rule carries the same pairing out to a finite
//! right strain. A frozen cell drops the strain block and calls
//! [`PointSurface::eval`], so the step is the fixed-cell dimer.
//!
//! `σ` is [`PointSurface::cauchy_stress`], positive in tension. A
//! pressure tensor in its place turns every free strain uphill: the
//! cell runs away while the same atoms converge in a frozen cell. Held
//! diagonals with free shears read only the shear entries and move the
//! cell at a fixed diagonal and volume, so an energy that misses those
//! tilts runs the cell away under that mask alone. [`StressCheck`]
//! compares each entry of the tensor with finite differences of the
//! energy before the first step.
//!
//! [`IndexCheck`] is optional. When it is set, a point that meets the
//! force tolerance is accepted only if the projected Hessian has one
//! negative eigenvalue and none whose sign is in doubt. The directions
//! [`PointSurface::excluded_modes`] names are removed before that
//! count. The default names none, so a surface whose rigid translations
//! are soft returns them there. A higher index is left along its
//! softest negative mode, or the step is marked
//! [`SolidDimerReport::rejected`] once the escape budget is spent. A
//! minimum of the enthalpy is not reported as a barrier.

use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView1, s};
use thiserror::Error;

use crate::cell_log::{
    M3, m3_add as add, m3_det, m3_from_row9, m3_inv, m3_mul, m3_scale as scale, m3_to_row9,
};
use crate::error::SaddleError;
use crate::minmode::{
    FiniteDifference, MinModeConfig, MinModeReport, MinModeSession, MinModeStatus, PointSurface,
};
use crate::saddle_index::{Probe, SaddleIndex, SaddleIndexCheck, settle};
use crate::solid_state::{not_above, orient_lower_triangular, solid_state_jacobian, zero_upper};
use crate::vec3::{cross3, dot3, norm3};

/// Voigt order of the lower triangle: xx, yy, zz, yz, xz, xy.
pub const STRAIN_VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (2, 1), (2, 0), (1, 0)];

/// Which of the six lower-triangular strains are free.
///
/// The order is [`STRAIN_VOIGT`]. A frozen mask is the fixed-cell dimer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellMask {
    free: [bool; 6],
}

impl CellMask {
    /// Every lower-triangular strain is free.
    pub const fn all() -> Self {
        Self { free: [true; 6] }
    }

    /// No strain is free. The search is the fixed-cell dimer.
    pub const fn frozen() -> Self {
        Self { free: [false; 6] }
    }

    /// `free` is xx, yy, zz, yz, xz, xy.
    pub const fn voigt(free: [bool; 6]) -> Self {
        Self { free }
    }

    /// The six flags in [`STRAIN_VOIGT`] order.
    pub const fn flags(self) -> [bool; 6] {
        self.free
    }

    /// True when every strain is held.
    pub const fn is_frozen(self) -> bool {
        let mut i = 0;
        while i < 6 {
            if self.free[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Default for CellMask {
    fn default() -> Self {
        Self::all()
    }
}

/// Settings of one solid-state dimer.
///
/// Non-exhaustive: build it with [`SolidDimerConfig::new`] and the
/// `with_*` setters. The defaults free every strain, apply no external
/// stress, and use the 2012 Jacobian.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SolidDimerConfig {
    /// Dimer or Lanczos search and its rgmin translator.
    pub search: MinModeConfig,
    /// Strains that enter the generalized vector.
    pub mask: CellMask,
    /// External load, added to the cell force with the sign of a
    /// pressure: a positive diagonal entry pushes the cell inward, as
    /// [`crate::SolidState::pressure`] does. It is the negative of an
    /// applied Cauchy stress, not the tension-positive tensor of
    /// [`PointSurface::cauchy_stress`]. The upper triangle is folded
    /// onto the lower one.
    pub external_stress: M3,
    /// Positive scale on the Jacobian. 1 is the 2012 value.
    pub weight: f64,
    /// Projected Hessian at a converged point. `None` accepts the
    /// minimum-mode test alone: negative curvature and a small force.
    pub index: Option<IndexCheck>,
    /// A negative curvature `λ` is converged only when the largest
    /// force component is at most `flat * |λ|`, and still at most the
    /// search tolerance. Zero leaves that tolerance unchanged. The
    /// harmonic residual along the mode is then about `flat` when the
    /// force sits on the mode.
    pub flat: f64,
    /// Compare [`PointSurface::cauchy_stress`] with the energy before
    /// the first step of a free cell. `None` trusts the surface.
    pub stress_check: Option<StressCheck>,
}

impl SolidDimerConfig {
    /// `search` with every strain free, no external stress, weight 1.
    pub fn new(search: MinModeConfig) -> Self {
        Self {
            search,
            mask: CellMask::all(),
            external_stress: [[0.0; 3]; 3],
            weight: 1.0,
            index: None,
            flat: 0.0,
            stress_check: None,
        }
    }

    /// The fixed-cell dimer. `step` calls [`PointSurface::eval`].
    pub fn frozen(search: MinModeConfig) -> Self {
        Self::new(search).with_mask(CellMask::frozen())
    }

    /// Fixed-cell dimer that certifies a projected first-order saddle.
    ///
    /// This is the appropriate configuration for harmonic transition-state
    /// calculations. Extra unstable modes trigger the bounded escape policy
    /// in [`IndexCheck::first_order`]. A point that is still not index one
    /// once the escapes are spent comes back with
    /// [`MinModeStatus::Converged`] and [`SolidDimerReport::rejected`] set,
    /// so a caller must read that flag before treating it as a transition
    /// state.
    pub fn frozen_first_order(search: MinModeConfig) -> Self {
        Self::frozen(search).with_index_check(IndexCheck::first_order())
    }

    /// Hydrostatic pressure. A positive value pushes the cell inward.
    #[must_use]
    pub fn with_pressure(mut self, pressure: f64) -> Self {
        for (i, row) in self.external_stress.iter_mut().enumerate() {
            row[i] = pressure;
        }
        self
    }

    /// Require one negative projected eigenvalue at convergence.
    #[must_use]
    pub fn with_index_check(mut self, index: IndexCheck) -> Self {
        self.index = Some(index);
        self
    }
}

with_setters!(SolidDimerConfig {
    with_search => search: val MinModeConfig,
    with_mask => mask: val CellMask,
    with_external_stress => external_stress: val M3,
    with_weight => weight: val f64,
    with_index => index: opt IndexCheck,
    with_flat => flat: val f64,
    with_stress_check => stress_check: opt StressCheck,
});

/// How a converged solid-state dimer checks that it is index 1.
///
/// The lowest eigenvalues are a block Lanczos decomposition of central
/// Hessian actions, which goes on until the count is settled or
/// [`IndexCheck::max_actions`] is spent; see [`index_at`]. Directions
/// from [`PointSurface::excluded_modes`] are projected out of every
/// action, so a rigid translation the surface names there is not a
/// negative mode.
///
/// Non-exhaustive: build it with [`IndexCheck::first_order`], which is
/// also the default, and the `with_*` setters.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct IndexCheck {
    /// How many lowest eigenvalues to report. The count does not stop
    /// there: a report has one more than the negative eigenvalues when
    /// that is larger.
    pub lowest: usize,
    /// An eigenvalue below this is negative.
    pub negative: f64,
    /// Central-difference step of one Hessian action.
    pub step: f64,
    /// Hessian actions one check may spend, two gradients each. A count
    /// that is still open then is reported in [`IndexReport::unresolved`].
    pub max_actions: usize,
    /// How many times a higher-index point may be left.
    pub escapes: usize,
    /// Generalized step along the softest extra negative mode.
    pub escape: f64,
}

impl IndexCheck {
    /// One negative eigenvalue below -1e-4, eight lowest modes,
    /// central step 1e-4, at most 400 Hessian actions, six escapes of
    /// length 0.02.
    pub const fn first_order() -> Self {
        Self {
            lowest: 8,
            negative: -1.0e-4,
            step: 1.0e-4,
            max_actions: 400,
            escapes: 6,
            escape: 0.02,
        }
    }

    /// How many lowest eigenvalues to resolve. Zero is refused by
    /// [`SolidDimer::new`] and [`index_at`], and [`certify_vineyard_pair`]
    /// refuses anything below two.
    #[must_use]
    pub const fn with_lowest(mut self, lowest: usize) -> Self {
        self.lowest = lowest;
        self
    }

    /// An eigenvalue below `negative` is a negative mode.
    #[must_use]
    pub const fn with_negative(mut self, negative: f64) -> Self {
        self.negative = negative;
        self
    }

    /// Central-difference step.
    #[must_use]
    pub const fn with_step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    /// Hessian actions one check may spend. Zero is refused.
    #[must_use]
    pub const fn with_max_actions(mut self, max_actions: usize) -> Self {
        self.max_actions = max_actions;
        self
    }

    /// How many higher-index points may be left. Zero rejects at once.
    #[must_use]
    pub const fn with_escapes(mut self, escapes: usize) -> Self {
        self.escapes = escapes;
        self
    }

    /// Displacement along the softest extra negative mode.
    #[must_use]
    pub const fn with_escape(mut self, escape: f64) -> Self {
        self.escape = escape;
        self
    }
}

impl Default for IndexCheck {
    fn default() -> Self {
        Self::first_order()
    }
}

/// Projected spectrum at one geometry.
///
/// Eigenvalues ascend. Eigenvectors are columns of `vectors`.
/// Non-exhaustive. Read the fields.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct IndexReport {
    /// Eigenvalues below [`IndexCheck::negative`] by more than their
    /// residual.
    pub negative: usize,
    /// Modes that can lie on either side of [`IndexCheck::negative`]: those
    /// whose residual interval contains it, and at least one when the
    /// search ran out of actions before it could exclude a further mode
    /// below it. Zero means that `negative` is the index.
    pub unresolved: usize,
    /// Lowest projected eigenvalues, ascending. Empty when every direction
    /// is excluded.
    pub values: Vec<f64>,
    /// Norm of `H v - theta v` for each entry of `values`.
    pub residuals: Vec<f64>,
    /// Eigenvectors, one column per entry of `values`.
    pub vectors: Array2<f64>,
    /// Generalized surface evaluations spent: the gradient at the point
    /// and those of the Hessian actions.
    pub evaluations: usize,
}

impl IndexReport {
    /// Exactly one projected eigenvalue is below the cutoff, and none is
    /// unresolved.
    pub fn is_first_order(&self) -> bool {
        self.negative == 1 && self.unresolved == 0
    }
}

/// Projected stationary-point indices used by a Vineyard calculation.
///
/// Non-exhaustive: read the fields.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct VineyardIndexReport {
    /// Stable reactant minimum.
    pub minimum: IndexReport,
    /// First-order transition state.
    pub saddle: IndexReport,
}

/// Structured reason that a stationary-point pair is not Vineyard-ready.
///
/// Non-exhaustive: match it with a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VineyardIndexError {
    /// A Hessian action, gradient or excluded-mode query failed, or an
    /// argument was invalid.
    #[error(transparent)]
    Evaluation(#[from] SaddleError),
    /// The reactant is not stationary, so its projected index says nothing.
    #[error("Vineyard minimum has projected force {max_force:e} above {tolerance:e}")]
    MinimumForce {
        /// Largest absolute component of the projected gradient.
        max_force: f64,
        /// Registered force tolerance.
        tolerance: f64,
    },
    /// The transition state is not stationary.
    #[error("Vineyard saddle has projected force {max_force:e} above {tolerance:e}")]
    SaddleForce {
        /// Largest absolute component of the projected gradient.
        max_force: f64,
        /// Registered force tolerance.
        tolerance: f64,
    },
    /// The reactant is not a projected local minimum.
    #[error("Vineyard minimum has {negative} projected negative modes")]
    Minimum {
        /// Number of projected modes below the registered cutoff.
        negative: usize,
        /// Full lowest-spectrum diagnostic.
        report: IndexReport,
    },
    /// The transition state is not projected index one.
    #[error("Vineyard saddle has {negative} projected negative modes")]
    Saddle {
        /// Number of projected modes below the registered cutoff.
        negative: usize,
        /// Full lowest-spectrum diagnostic.
        report: IndexReport,
    },
    /// The reactant has too few resolved modes to call it a minimum.
    #[error("Vineyard minimum has {unresolved} projected modes of unresolved sign")]
    MinimumUnresolved {
        /// Number of projected modes on neither side of the cutoff.
        unresolved: usize,
        /// Full lowest-spectrum diagnostic.
        report: IndexReport,
    },
    /// The transition state has too few resolved modes to call it index one.
    #[error("Vineyard saddle has {unresolved} projected modes of unresolved sign")]
    SaddleUnresolved {
        /// Number of projected modes on neither side of the cutoff.
        unresolved: usize,
        /// Full lowest-spectrum diagnostic.
        report: IndexReport,
    },
}

/// Largest absolute component of the gradient with the excluded
/// directions removed.
fn projected_max_force<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
) -> Result<f64, SaddleError> {
    let modes = orthonormal_excluded(surface, x)?;
    let (_, gradient) = surface.eval(x)?;
    if gradient.len() != x.len() {
        return Err(SaddleError::Shape(
            "Vineyard force check gradient length changed".into(),
        ));
    }
    if !gradient.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("Vineyard force check gradient"));
    }
    let projected = remove_directions(&gradient, &modes);
    Ok(projected
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs())))
}

/// Certify a stable minimum and a first-order saddle before Vineyard rates.
///
/// Each point must first be stationary: the largest absolute component
/// of its projected gradient is at most `force_tol`, because a Hessian
/// index away from a stationary point does not classify it. The minimum
/// must then have no projected eigenvalue below
/// [`IndexCheck::negative`] and the saddle exactly one. Neither may
/// have an unresolved eigenvalue ([`IndexReport::unresolved`]). Exactly
/// one needs the second eigenvalue as well as the first, so
/// `check.lowest` must be at least two: with a single resolved
/// eigenvalue every index-two point, and every maximum, would read as
/// index one. A smaller value is refused, as is a non-finite or empty
/// coordinate or an unusable `check`, before any surface is evaluated.
///
/// Each surface supplies its own constrained or rigid directions through
/// [`PointSurface::excluded_modes`]. This keeps full- and active-coordinate
/// calculations on the same projected-space convention. Nothing else is
/// projected: a surface with soft rigid translations or rotations of an open
/// cluster must name them there. An eigenvalue between
/// [`IndexCheck::negative`] and zero is not counted, so the cutoff is the
/// resolution of the certificate.
// Boxing the reports would change the published variants of the error.
#[allow(clippy::result_large_err)]
pub fn certify_vineyard_pair<M: PointSurface, S: PointSurface>(
    minimum_surface: &M,
    minimum: ArrayView1<f64>,
    saddle_surface: &S,
    saddle: ArrayView1<f64>,
    check: IndexCheck,
    force_tol: f64,
) -> Result<VineyardIndexReport, VineyardIndexError> {
    if !(force_tol.is_finite() && force_tol > 0.0) {
        return Err(SaddleError::Invalid(
            "Vineyard force tolerance must be positive and finite".into(),
        )
        .into());
    }
    validate_index_check(check)?;
    if check.lowest < 2 {
        return Err(SaddleError::Invalid(
            "Vineyard certification needs IndexCheck::lowest of at least two to resolve the \
             second eigenvalue of the saddle"
                .into(),
        )
        .into());
    }
    validate_index_point(minimum)?;
    validate_index_point(saddle)?;
    let max_force = projected_max_force(minimum_surface, minimum)?;
    if max_force > force_tol {
        return Err(VineyardIndexError::MinimumForce {
            max_force,
            tolerance: force_tol,
        });
    }
    let max_force = projected_max_force(saddle_surface, saddle)?;
    if max_force > force_tol {
        return Err(VineyardIndexError::SaddleForce {
            max_force,
            tolerance: force_tol,
        });
    }
    let minimum = index_at(minimum_surface, minimum, check)?;
    if minimum.unresolved != 0 {
        return Err(VineyardIndexError::MinimumUnresolved {
            unresolved: minimum.unresolved,
            report: minimum,
        });
    }
    if minimum.negative != 0 {
        return Err(VineyardIndexError::Minimum {
            negative: minimum.negative,
            report: minimum,
        });
    }
    let saddle = index_at(saddle_surface, saddle, check)?;
    if saddle.unresolved != 0 {
        return Err(VineyardIndexError::SaddleUnresolved {
            unresolved: saddle.unresolved,
            report: saddle,
        });
    }
    if saddle.negative != 1 {
        return Err(VineyardIndexError::Saddle {
            negative: saddle.negative,
            report: saddle,
        });
    }
    Ok(VineyardIndexReport { minimum, saddle })
}

/// Refuse an empty or non-finite coordinate before anything is evaluated.
fn validate_index_point(x: ArrayView1<f64>) -> Result<(), SaddleError> {
    if x.is_empty() || !x.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::Invalid(
            "index check needs a finite coordinate".into(),
        ));
    }
    Ok(())
}

/// Refuse an index check the Lanczos solver cannot run.
fn validate_index_check(check: IndexCheck) -> Result<(), SaddleError> {
    if check.lowest == 0 || !(check.step.is_finite() && check.step > 0.0) {
        return Err(SaddleError::Invalid(
            "index check needs a positive difference step and at least one eigenvalue".into(),
        ));
    }
    if check.max_actions == 0 {
        return Err(SaddleError::Invalid(
            "index check needs at least one Hessian action".into(),
        ));
    }
    if !(check.negative.is_finite() && check.escape.is_finite() && check.escape >= 0.0) {
        return Err(SaddleError::Invalid(
            "index check cutoff and escape step must be finite".into(),
        ));
    }
    Ok(())
}

/// Start vectors of an index check, and actions it adds at a time.
const INDEX_BLOCK: usize = 2;
/// Residual at which an eigenvalue of an index check is resolved. Its
/// error is about the square of this over the gap to the next one.
const INDEX_RESIDUAL: f64 = 3.0e-3;
/// Actions after which an index check settles the count alone.
const INDEX_PATIENCE: usize = 64;

/// Lowest projected eigenvalues of `surface` at `x`.
///
/// `x` is the coordinate [`PointSurface::eval`] reads: Cartesian for a
/// frozen cell, the generalized vector for a joint chart. The count
/// ignores directions [`PointSurface::excluded_modes`] returns, and
/// coordinates whose gradient is zero here and stays zero when they move,
/// as that of a fixed atom does, unless the whole gradient is zero.
///
/// Block Lanczos goes on until every eigenvalue that decides the count is
/// farther from [`IndexCheck::negative`] than its residual, and the chance
/// that the start vectors hide one more mode below it is at most 1 %. A
/// soft mode next to a stiff spectrum takes the most Hessian actions, and
/// more of them in a larger system. Past 64 actions the search refines the
/// eigenvalues that decide the count alone. When it reaches
/// [`IndexCheck::max_actions`] first, [`IndexReport::unresolved`] is
/// positive and [`IndexReport::negative`] is a lower bound.
pub fn index_at<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    check: IndexCheck,
) -> Result<IndexReport, SaddleError> {
    validate_index_point(x)?;
    validate_index_check(check)?;
    let search = SaddleIndexCheck::default()
        .with_block(INDEX_BLOCK)
        .with_lowest(check.lowest)
        .with_negative_tol(-check.negative)
        .with_residual_tol(INDEX_RESIDUAL)
        .with_max_actions(check.max_actions)
        .with_difference(FiniteDifference::Central)
        .with_dr(check.step);
    let (_, gradient) = surface.eval(x)?;
    if !gradient.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("index-check gradient"));
    }
    let found = settle(
        &search,
        &Differenced(surface),
        Probe {
            x,
            gradient: gradient.view(),
            held: Vec::new(),
            excluded: orthonormal_excluded(surface, x)?,
            hints: Vec::new(),
        },
        INDEX_PATIENCE,
    )?;
    let SaddleIndex {
        index,
        curvatures: values,
        residuals,
        converged,
        evaluations,
    } = found.index;
    let mut vectors = Array2::zeros((x.len(), values.len()));
    for (mut column, vector) in vectors.columns_mut().into_iter().zip(&found.vectors) {
        column.assign(vector);
    }
    // A search that settles the count has excluded further modes below the
    // cutoff, whatever the residuals past the first value above it.
    let decide = if converged {
        values.len().min(index + 1)
    } else {
        values.len()
    };
    let sides = || values.iter().zip(&residuals).take(decide);
    let negative = sides().filter(|&(v, r)| v + r < check.negative).count();
    let above = sides().filter(|&(v, r)| v - r >= check.negative).count();
    let open = decide - negative - above;
    Ok(IndexReport {
        negative,
        unresolved: if converged { open } else { open.max(1) },
        values,
        residuals,
        vectors,
        evaluations: evaluations + 1,
    })
}

impl Default for SolidDimerConfig {
    fn default() -> Self {
        Self::new(MinModeConfig::default())
    }
}

/// One solid-state dimer step.
///
/// Non-exhaustive. Read the fields. A later diagnostic of the step can
/// be added without breaking a host.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SolidDimerReport {
    /// Whether the search is still running or has converged.
    pub status: MinModeStatus,
    /// Largest absolute component of the generalized force.
    pub max_force: f64,
    /// Curvature along the mode in the generalized coordinate.
    pub curvature: f64,
    /// Rotation iterations (dimer) or Hessian actions (Lanczos).
    pub rotations: usize,
    /// Number of steps taken.
    pub iteration: usize,
    /// Evaluations of the generalized surface, centre included.
    /// A frozen step counts [`PointSurface::eval`] calls.
    pub evaluations: usize,
    /// Cauchy stress at the accepted point when the joint surface
    /// recorded it. Frozen steps leave this empty; call
    /// [`SolidDimer::measure_stress`].
    pub stress: Option<M3>,
    /// Cell volume at the accepted point.
    pub volume: f64,
    /// Negative projected eigenvalues when this step tested the index.
    /// Empty when the check is off, or when a higher-index point was
    /// left and the search is still running.
    pub negative_modes: Option<usize>,
    /// Modes whose sign the index check left open
    /// ([`IndexReport::unresolved`]). Set together with
    /// [`Self::negative_modes`].
    pub unresolved_modes: Option<usize>,
    /// The force tolerance was met and the projected Hessian is not
    /// index 1, or its index is unresolved. [`Self::status`] stays
    /// [`MinModeStatus::Converged`] because the force test passed; this
    /// flag is the rejection.
    pub rejected: bool,
    /// Generalized evaluations spent on index checks so far, this step
    /// included.
    pub index_evaluations: usize,
    /// Projected eigenvalues at a point the index check accepted or
    /// rejected. Empty while the search is still leaving a higher-index point.
    pub eigenvalues: Vec<f64>,
}

/// Right-strain chart `h = h0 (I + ε)`, `r = r0 (I + ε)`.
///
/// `r0` is the atomic block of the generalized vector. The free
/// strains, in [`STRAIN_VOIGT`] order, are stored as `J ε`. `J` is
/// fixed from `h0`. The enthalpy is `E + V0 σ_ext : ε` with the upper
/// triangle of `ε` held at zero, so only the lower triangle of
/// `σ_ext` does work.
#[derive(Clone, Debug)]
pub struct JointChart {
    reference: M3,
    jacobian: f64,
    v0: f64,
    n_cart: usize,
    free: Vec<(usize, usize)>,
    external: M3,
}

impl JointChart {
    /// `cell` is the reference `h0`, lower triangular. `n_atoms` fixes
    /// the Jacobian together with `weight`.
    pub fn new(
        cell: M3,
        n_atoms: usize,
        mask: CellMask,
        external_stress: M3,
        weight: f64,
    ) -> Result<Self, SaddleError> {
        if n_atoms < 1 {
            return Err(SaddleError::Invalid(
                "solid-state dimer needs at least one atom".into(),
            ));
        }
        if !lower_triangular(&cell) {
            return Err(SaddleError::Invalid(
                "solid-state dimer reference cell must be lower triangular".into(),
            ));
        }
        let v0 = m3_det(cell).abs();
        let jacobian = solid_state_jacobian(v0, n_atoms, weight)?;
        let mut external = fold_lower(external_stress);
        zero_upper(&mut external);
        if !external.iter().flatten().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("solid-state external stress"));
        }
        let free = STRAIN_VOIGT
            .into_iter()
            .zip(mask.flags())
            .filter_map(|(ij, on)| on.then_some(ij))
            .collect::<Vec<_>>();
        Ok(Self {
            reference: cell,
            jacobian,
            v0,
            n_cart: n_atoms * 3,
            free,
            external,
        })
    }

    /// Jacobian `J`, fixed for the chart.
    pub fn jacobian(&self) -> f64 {
        self.jacobian
    }

    /// Reference cell `h0`.
    pub fn reference(&self) -> M3 {
        self.reference
    }

    /// Volume of the reference cell.
    pub fn reference_volume(&self) -> f64 {
        self.v0
    }

    /// Length of the generalized vector: `3N` plus the free strains.
    pub fn dimension(&self) -> usize {
        self.n_cart + self.free.len()
    }

    /// Number of free strains.
    pub fn n_strain(&self) -> usize {
        self.free.len()
    }

    /// Lower-triangular right strain stored in `q`.
    pub fn strain(&self, q: ArrayView1<f64>) -> Result<M3, SaddleError> {
        self.check_q(q)?;
        let mut eps = [[0.0; 3]; 3];
        for (k, &(i, j)) in self.free.iter().enumerate() {
            eps[i][j] = q[self.n_cart + k] / self.jacobian;
        }
        Ok(eps)
    }

    /// Cartesian positions and cell of a generalized vector.
    pub fn geometry(&self, q: ArrayView1<f64>) -> Result<(Array1<f64>, M3), SaddleError> {
        let eps = self.strain(q)?;
        let deform = deform(eps);
        let h = m3_mul(self.reference, deform);
        if not_above(m3_det(h).abs(), 1e-18) {
            return Err(SaddleError::Invalid(
                "solid-state dimer strain collapsed the cell".into(),
            ));
        }
        let r0 = q.slice(s![..self.n_cart]);
        let mut r = Array1::zeros(self.n_cart);
        for atom in 0..self.n_cart / 3 {
            let row = [r0[3 * atom], r0[3 * atom + 1], r0[3 * atom + 2]];
            let out = row_mul(row, deform);
            for c in 0..3 {
                r[3 * atom + c] = out[c];
            }
        }
        Ok((r, h))
    }

    /// `E + V0 σ_ext : ε(q)`.
    pub fn enthalpy(&self, energy: f64, q: ArrayView1<f64>) -> Result<f64, SaddleError> {
        if !energy.is_finite() {
            return Err(SaddleError::NonFinite("solid-state enthalpy"));
        }
        let eps = self.strain(q)?;
        let work: f64 = self
            .external
            .iter()
            .flatten()
            .zip(eps.iter().flatten())
            .map(|(s, e)| s * e)
            .sum();
        Ok(energy + self.v0 * work)
    }

    /// Gradient of the enthalpy with respect to `q`.
    ///
    /// `g_cart` is `∂E/∂r` at fixed cell. `sigma` is the Cauchy stress
    /// of the current cell, `σ_ij = (1/V) ∂E/∂ε_ij` for an
    /// infinitesimal right strain at fixed fractional coordinates.
    /// At zero strain and zero external stress the cell block is
    /// `(V/J) σ`.
    pub fn gradient(
        &self,
        q: ArrayView1<f64>,
        g_cart: ArrayView1<f64>,
        sigma: M3,
    ) -> Result<Array1<f64>, SaddleError> {
        self.check_q(q)?;
        if g_cart.len() != self.n_cart || !g_cart.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::Shape("solid-state Cartesian gradient".into()));
        }
        if !sigma.iter().flatten().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("solid-state stress"));
        }
        let eps = self.strain(q)?;
        let deform = deform(eps);
        let h = m3_mul(self.reference, deform);
        let volume = m3_det(h).abs();
        if not_above(volume, 1e-18) {
            return Err(SaddleError::Invalid(
                "solid-state dimer strain collapsed the cell".into(),
            ));
        }
        let mut out = Array1::zeros(self.dimension());
        for atom in 0..self.n_cart / 3 {
            let g = [g_cart[3 * atom], g_cart[3 * atom + 1], g_cart[3 * atom + 2]];
            // ∂E/∂r0_a = sum_c M_ac g_c, from r = r0 M.
            for a in 0..3 {
                out[3 * atom + a] = deform[a].iter().zip(g).map(|(m, g)| m * g).sum();
            }
        }
        // ∂E/∂ε = M^{-T} (V σ), then the external term V0 σ_ext.
        let pulled = m3_mul(transpose(m3_inv(deform)?), scale(volume, sigma));
        let d_eps = add(pulled, scale(self.v0, self.external));
        for (k, &(i, j)) in self.free.iter().enumerate() {
            out[self.n_cart + k] = d_eps[i][j] / self.jacobian;
        }
        Ok(out)
    }

    fn check_q(&self, q: ArrayView1<f64>) -> Result<(), SaddleError> {
        if q.len() != self.dimension() || !q.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::Shape(
                "solid-state generalized coordinate".into(),
            ));
        }
        Ok(())
    }
}

/// Settings for one isotropic Berendsen barostat step.
///
/// The step is [`berendsen_isotropic_scale`]. [`Default`] sets no cap on
/// the volume factor. [`Self::with_max_strain_per_step`] sets one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct BerendsenIsotropic {
    /// Largest absolute change of the volume factor accepted in one step.
    ///
    /// `None` leaves the factor uncapped. Zero holds the volume. The
    /// value must be finite, at least zero, and strictly below one, so
    /// the lower end of the cap stays a positive volume factor.
    pub max_strain_per_step: Option<f64>,
}

impl BerendsenIsotropic {
    /// Cap the absolute change of the volume factor at `max_strain_per_step`.
    #[must_use]
    pub const fn with_max_strain_per_step(mut self, max_strain_per_step: f64) -> Self {
        self.max_strain_per_step = Some(max_strain_per_step);
        self
    }

    /// Linear scale for these settings.
    ///
    /// See [`berendsen_isotropic_scale`] for the sign, the modulus, and
    /// the tension the caller supplies.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when an argument is non-finite, the
    /// modulus or a time is not positive, `max_strain_per_step` is set
    /// and is not a finite value in the half open interval from zero
    /// to one, or the volume factor is not positive.
    pub fn scale(
        self,
        hydrostatic_tension: f64,
        modulus: f64,
        dt: f64,
        tau: f64,
    ) -> Result<f64, SaddleError> {
        berendsen_isotropic_scale_with(self, hydrostatic_tension, modulus, dt, tau)
    }
}

/// Isotropic linear scale of one Berendsen barostat step.
///
/// The scale does not depend on a cubic cell. Multiply every cell
/// vector and every Cartesian position by it. On a triclinic cell that
/// scales the entries off the diagonal as well as the edges, and the
/// fractional coordinates stay fixed.
///
/// `hydrostatic_tension` is the hydrostatic tension the caller supplies.
/// It uses the sign of [`finite_difference_cauchy_stress`]: positive in
/// tension, the mean of the diagonal of that stress. This function does
/// not add the kinetic pressure. The copper `npt_lattice` loop supplies
/// the potential Cauchy tension and leaves the kinetic term out. A
/// caller who wants the ideal gas pressure subtracts it from the tension
/// before the call, because that pressure is a negative contribution to
/// the tension.
///
/// `modulus` is the bulk modulus in energy per volume, the reciprocal
/// of the isothermal compressibility in Berendsen, Postma, van
/// Gunsteren, DiNola, and Haak, J. Chem. Phys. 81, 3684 (1984),
/// doi:10.1063/1.448118. It sets how fast the cell moves, not the
/// volume at which the tension vanishes. `dt` and `tau` are the
/// barostat step and the piston time, in the same unit. A negative
/// tension is compression and the scale is greater than one.
///
/// [`BerendsenIsotropic::with_max_strain_per_step`] caps the absolute
/// change of the volume factor in one step. This function is the scale
/// from [`BerendsenIsotropic::default`], which sets no cap.
///
/// # Errors
///
/// [`SaddleError::Invalid`] when an argument is non-finite, the modulus
/// or a time is not positive, or the volume factor is not positive.
///
/// # Examples
///
/// ```
/// use rgsaddle::berendsen_isotropic_scale;
///
/// let compressed = berendsen_isotropic_scale(-0.1, 1.0, 1.0, 1.0)?;
/// assert!(compressed > 1.0);
/// let scale = berendsen_isotropic_scale(0.1, 1.0, 1.0, 1.0)?;
/// assert!(scale < 1.0);
/// let mut cell = [[2.0, 0.1, -0.2], [0.0, 1.5, 0.3], [0.0, 0.0, 1.2]];
/// let mut position = [0.4, -0.2, 0.5];
/// for row in &mut cell {
///     for entry in row.iter_mut() {
///         *entry *= scale;
///     }
/// }
/// for coordinate in &mut position {
///     *coordinate *= scale;
/// }
/// assert!(cell[0][1] < 0.1);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn berendsen_isotropic_scale(
    hydrostatic_tension: f64,
    modulus: f64,
    dt: f64,
    tau: f64,
) -> Result<f64, SaddleError> {
    BerendsenIsotropic::default().scale(hydrostatic_tension, modulus, dt, tau)
}

fn berendsen_isotropic_scale_with(
    config: BerendsenIsotropic,
    hydrostatic_tension: f64,
    modulus: f64,
    dt: f64,
    tau: f64,
) -> Result<f64, SaddleError> {
    if !(hydrostatic_tension.is_finite()
        && modulus.is_finite()
        && modulus > 0.0
        && dt.is_finite()
        && dt > 0.0
        && tau.is_finite()
        && tau > 0.0)
    {
        return Err(SaddleError::Invalid(
            "Berendsen scale needs finite tension, a positive modulus, and positive dt and tau"
                .into(),
        ));
    }
    if let Some(max_strain) = config.max_strain_per_step
        && !(max_strain.is_finite() && (0.0..1.0).contains(&max_strain))
    {
        return Err(SaddleError::Invalid(
            "Berendsen max strain per step must be finite, at least zero, and below one".into(),
        ));
    }
    // Compressibility first, then `beta * dt / tau * tension`, so a
    // caller that stored `beta = 1/modulus` keeps that product order.
    let compressibility = 1.0 / modulus;
    let mut volume_factor = 1.0 - compressibility * dt / tau * hydrostatic_tension;
    if let Some(max_strain) = config.max_strain_per_step {
        let low = 1.0 - max_strain;
        let high = 1.0 + max_strain;
        if volume_factor < low {
            volume_factor = low;
        } else if volume_factor > high {
            volume_factor = high;
        }
    }
    if !(volume_factor.is_finite() && volume_factor > 0.0) {
        return Err(SaddleError::Invalid(
            "Berendsen volume factor is not positive".into(),
        ));
    }
    Ok(rgsafemath_core::cbrt_certified(volume_factor))
}

/// Central-difference Cauchy stress of [`PointSurface::eval_in_cell`].
///
/// Each of the nine right-strain entries is perturbed with the atoms
/// held at fixed fractional coordinates. `step` is the strain
/// increment. The result is `(1/V) ∂E/∂ε_ij` with the other entries
/// held fixed, so a potential that is not rotationally invariant can
/// return an unsymmetric tensor. The virial is `V` times this tensor.
pub fn finite_difference_cauchy_stress<S: PointSurface>(
    surface: &S,
    positions: ArrayView1<f64>,
    cell: M3,
    step: f64,
) -> Result<M3, SaddleError> {
    if !(step.is_finite() && step > 0.0) {
        return Err(SaddleError::Invalid(
            "stress finite difference needs a positive step".into(),
        ));
    }
    if !positions.len().is_multiple_of(3) || positions.is_empty() {
        return Err(SaddleError::Shape(
            "stress finite difference positions".into(),
        ));
    }
    let volume = m3_det(cell).abs();
    if not_above(volume, 1e-18) || !cell.iter().flatten().all(|v| v.is_finite()) {
        return Err(SaddleError::Invalid(
            "stress finite difference needs a cell with positive volume".into(),
        ));
    }
    let mut sigma = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut plus = [[0.0; 3]; 3];
            let mut minus = [[0.0; 3]; 3];
            plus[i][j] = step;
            minus[i][j] = -step;
            let e_plus = strained_energy(surface, positions, cell, plus)?;
            let e_minus = strained_energy(surface, positions, cell, minus)?;
            sigma[i][j] = (e_plus - e_minus) / (2.0 * step * volume);
        }
    }
    if !sigma.iter().flatten().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("finite-difference stress"));
    }
    Ok(sigma)
}

/// Virial `V σ` of a Cauchy stress.
pub fn virial(volume: f64, stress: M3) -> M3 {
    scale(volume, stress)
}

/// How [`check_cauchy_stress`] compares a supplied stress with the
/// energy it belongs to.
///
/// Entry `ij` passes when it is within `absolute + relative s_ij` of
/// [`finite_difference_cauchy_stress`], with `s_ij` the larger
/// magnitude of that entry in the two tensors. Each entry is judged on
/// its own scale because the tension of a hot cell would otherwise
/// hide a wrong shear stress, and the shears are all that a search
/// with held diagonals reads. A stress error `δσ` moves the
/// generalized cell force by `(V/J) δσ`. An energy with noise `δE`
/// needs `absolute` above `δE / (step V)`. Build with
/// [`StressCheck::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct StressCheck {
    /// Strain increment of the finite difference.
    pub step: f64,
    /// Accepted difference as a fraction of the entry.
    pub relative: f64,
    /// Accepted difference in energy per volume, so an entry near zero
    /// is not judged on finite-difference noise.
    pub absolute: f64,
}

impl StressCheck {
    /// Strain step 1e-5, one percent of each entry plus 1e-6.
    pub const fn new() -> Self {
        Self {
            step: 1.0e-5,
            relative: 1.0e-2,
            absolute: 1.0e-6,
        }
    }

    /// Strain increment of the finite difference.
    #[must_use]
    pub const fn with_step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    /// Accepted difference as a fraction of the entry.
    #[must_use]
    pub const fn with_relative(mut self, relative: f64) -> Self {
        self.relative = relative;
        self
    }

    /// Accepted difference in energy per volume.
    #[must_use]
    pub const fn with_absolute(mut self, absolute: f64) -> Self {
        self.absolute = absolute;
        self
    }

    /// Accepted difference per entry: `relative` of the entry plus
    /// `absolute`.
    #[must_use]
    pub const fn with_tolerance(mut self, relative: f64, absolute: f64) -> Self {
        self.relative = relative;
        self.absolute = absolute;
        self
    }

    fn validate(self) -> Result<Self, SaddleError> {
        let finite = |value: f64| value.is_finite() && value >= 0.0;
        if !(self.step.is_finite() && self.step > 0.0) {
            return Err(SaddleError::Invalid(
                "stress check needs a positive strain step".into(),
            ));
        }
        if !(finite(self.relative) && finite(self.absolute)) {
            return Err(SaddleError::Invalid(
                "stress check tolerances must be finite and non-negative".into(),
            ));
        }
        Ok(self)
    }
}

impl Default for StressCheck {
    fn default() -> Self {
        Self::new()
    }
}

/// Compare [`PointSurface::cauchy_stress`] with the strain derivative
/// of [`PointSurface::eval_in_cell`] at one geometry.
///
/// The derivative is [`finite_difference_cauchy_stress`], eighteen
/// energies. A surface that returns no stress passes without them,
/// since the solid-state searches difference its energy already. A
/// disagreement is [`SaddleError::Surface`] naming the worst entry and,
/// when one exists, the factor `c` with `σ = c σ_fd`. `c = -1` is a
/// pressure tensor in place of the stress. `c ≈ 1.602e6` is a stress
/// in bar against energies in eV and lengths in Å, and `c ≈ -1.602e6`
/// is a LAMMPS `metal` pressure passed through unchanged. Without such
/// a factor the components are permuted or in another frame. When
/// every diagonal entry agrees, the message says so: the shear entries
/// are in another order or sign, or the energy misses a change of tilt
/// that keeps the diagonal of the cell and its volume.
pub fn check_cauchy_stress<S: PointSurface>(
    surface: &S,
    positions: ArrayView1<f64>,
    cell: M3,
    check: StressCheck,
) -> Result<(), SaddleError> {
    let check = check.validate()?;
    let Some(packed) = surface.cauchy_stress(positions, &m3_to_row9(cell))? else {
        return Ok(());
    };
    if !packed.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("solid-state stress"));
    }
    let reported = m3_from_row9(packed);
    let derived = finite_difference_cauchy_stress(surface, positions, cell, check.step)?;
    // Positive where entry ij of the reported stress and `factor σ_fd`
    // disagree. The finite-difference noise scales with the factor.
    let excess = |factor: f64, (i, j): (usize, usize)| {
        let model = factor * derived[i][j];
        let size = reported[i][j].abs().max(model.abs());
        (reported[i][j] - model).abs() - factor.abs() * check.absolute - check.relative * size
    };
    let entries = || (0..3).flat_map(|i| (0..3).map(move |j| (i, j)));
    if entries().all(|entry| excess(1.0, entry) <= 0.0) {
        return Ok(());
    }
    const AXES: [char; 3] = ['x', 'y', 'z'];
    let (i, j) = entries()
        .max_by(|&a, &b| excess(1.0, a).total_cmp(&excess(1.0, b)))
        .unwrap_or_default();
    let mut message = format!(
        "cauchy_stress {}{} is {:.6e} where the strain derivative of the energy is {:.6e}",
        AXES[i], AXES[j], reported[i][j], derived[i][j]
    );
    let norm: f64 = derived.iter().flatten().map(|v| v * v).sum();
    let overlap: f64 = reported
        .iter()
        .flatten()
        .zip(derived.iter().flatten())
        .map(|(a, b)| a * b)
        .sum();
    let factor = (norm > 0.0)
        .then_some(overlap / norm)
        .filter(|&factor| entries().all(|entry| excess(factor, entry) <= 0.0));
    if let Some(factor) = factor {
        let shown = if (1.0e-3..1.0e4).contains(&factor.abs()) {
            format!("{factor:.4}")
        } else {
            format!("{factor:.4e}")
        };
        message.push_str(&format!(
            ", and the whole tensor is {shown} times the derivative"
        ));
    } else if (0..3).all(|k| excess(1.0, (k, k)) <= 0.0) {
        message.push_str(
            ", and every diagonal entry agrees: the shear entries are in another order or sign, or the energy misses a tilt that keeps the diagonal of the cell and its volume, as a box refreshed only when lx, ly, lz or V change does. Held diagonals with free shears move the cell by such tilts alone",
        );
    } else {
        message.push_str(
            ", and no single factor relates the two: the components are permuted or in another frame",
        );
    }
    message.push_str(
        ". The stress is (1/V) dE/deps: positive in tension, minus a pressure tensor, in energy per volume",
    );
    Err(SaddleError::Surface(message))
}

/// Solid-state dimer.
///
/// A frozen mask runs [`MinModeSession`] on the atomic coordinates and
/// [`PointSurface::eval`]. Any free strain runs the same session on the
/// generalized vector of [`JointChart`]. The elastic dipole at a
/// recorded saddle is [`SolidDimer::elastic_dipole`], `P = V σ`.
///
/// # Examples
///
/// One atom in a double well `(x² − 1)² + 2y² + 2z²` inside a cell held
/// near a cube of side 4 by a quadratic penalty on every lattice entry.
/// Every strain is free. The surface returns no stress, so the search
/// finite-differences [`PointSurface::eval_in_cell`].
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgsaddle::{
///     IndexCheck, MinModeConfig, MinModeStatus, PointSurface, SaddleError, SolidDimer,
///     SolidDimerConfig,
/// };
///
/// const CUBE: [f64; 9] = [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0];
///
/// struct WellInCell;
///
/// impl PointSurface for WellInCell {
///     fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         self.eval_in_cell(r, &CUBE)
///     }
///
///     fn eval_in_cell(
///         &self,
///         r: ArrayView1<f64>,
///         cell: &[f64; 9],
///     ) -> Result<(f64, Array1<f64>), SaddleError> {
///         let (x, y, z) = (r[0], r[1], r[2]);
///         let elastic: f64 = cell.iter().zip(CUBE).map(|(h, h0)| (h - h0).powi(2)).sum();
///         let energy = (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z + elastic;
///         Ok((energy, array![4.0 * x * (x * x - 1.0), 4.0 * y, 4.0 * z]))
///     }
/// }
///
/// let cube = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// let search = MinModeConfig::default().with_force_tol(1e-4).with_max_move(0.1);
/// let config = SolidDimerConfig::new(search).with_index_check(IndexCheck::default());
/// let mut dimer = SolidDimer::new(config, array![0.3, 0.1, 0.0], cube, array![1.0, 0.5, 0.0])?;
/// let report = dimer.run(&WellInCell, 500)?;
///
/// assert_eq!(report.status, MinModeStatus::Converged);
/// assert_eq!(report.negative_modes, Some(1));
/// assert!(!report.rejected);
/// assert!(dimer.positions().iter().all(|c| c.abs() < 1e-3));
/// assert!((dimer.volume() - 64.0).abs() < 1e-3);
/// # Ok::<(), SaddleError>(())
/// ```
pub struct SolidDimer {
    inner: MinModeSession,
    chart: Option<JointChart>,
    snapshot: Mutex<Snapshot>,
    positions: Array1<f64>,
    cell: M3,
    stress: Option<M3>,
    volume: f64,
    energy: Option<f64>,
    index: Option<IndexCheck>,
    flat: f64,
    escapes_left: usize,
    escape_step: f64,
    rejected_at: Vec<Array1<f64>>,
    index_calls: usize,
    stress_check: Option<StressCheck>,
}

#[derive(Clone, Debug)]
struct Snapshot {
    q: Array1<f64>,
    stress: M3,
    energy: f64,
    valid: bool,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            q: Array1::zeros(0),
            stress: [[0.0; 3]; 3],
            energy: 0.0,
            valid: false,
        }
    }
}

impl SolidDimer {
    /// `positions` is 3N Cartesian. `cell` has lattice vectors as rows.
    /// `mode` is either the atomic direction (length 3N) or the full
    /// generalized direction. A frozen cell accepts only the atomic
    /// length and does not rotate the frame. A free cell is turned
    /// lower triangular, and the atomic part of the mode rotates with
    /// the positions.
    pub fn new(
        config: SolidDimerConfig,
        mut positions: Array1<f64>,
        mut cell: M3,
        mut mode: Array1<f64>,
    ) -> Result<Self, SaddleError> {
        if positions.is_empty() || !positions.len().is_multiple_of(3) {
            return Err(SaddleError::Shape(
                "solid-state dimer positions must be 3N".into(),
            ));
        }
        if !positions.iter().all(|v| v.is_finite()) || !cell.iter().flatten().all(|v| v.is_finite())
        {
            return Err(SaddleError::NonFinite("solid-state dimer geometry"));
        }
        if let Some(index) = config.index {
            if index.lowest == 0 || !(index.step.is_finite() && index.step > 0.0) {
                return Err(SaddleError::Invalid(
                    "index check needs a positive difference step and at least one eigenvalue"
                        .into(),
                ));
            }
            if !(index.escape.is_finite() && index.escape >= 0.0 && index.negative.is_finite()) {
                return Err(SaddleError::Invalid(
                    "index check cutoff and escape step must be finite".into(),
                ));
            }
        }
        if !(config.flat.is_finite() && config.flat >= 0.0) {
            return Err(SaddleError::Invalid(
                "flat-saddle length must be finite and non-negative".into(),
            ));
        }
        let stress_check = config.stress_check.map(StressCheck::validate).transpose()?;
        let index = config.index;
        let flat = config.flat;
        let escapes_left = index.map(|check| check.escapes).unwrap_or(0);
        let escape_step = index.map(|check| check.escape).unwrap_or(0.0);
        let volume = m3_det(cell).abs();
        if not_above(volume, 1e-18) {
            return Err(SaddleError::Invalid(
                "solid-state dimer needs a cell with positive volume".into(),
            ));
        }
        let n = positions.len();
        let frozen = config.mask.is_frozen();
        if frozen {
            if mode.len() != n {
                return Err(SaddleError::Shape(
                    "frozen-cell dimer mode must be the atomic mode".into(),
                ));
            }
            let inner = MinModeSession::new(
                config.search.with_saddle_check(None),
                positions.clone(),
                mode,
            )?;
            return Ok(Self {
                inner,
                chart: None,
                snapshot: Mutex::new(Snapshot::default()),
                positions,
                cell,
                stress: None,
                volume,
                energy: None,
                index,
                flat,
                escapes_left,
                escape_step,
                rejected_at: Vec::new(),
                index_calls: 0,
                stress_check: None,
            });
        }
        let mode_slice = mode
            .as_slice_mut()
            .ok_or_else(|| SaddleError::Shape("mode buffer is not contiguous".into()))?;
        orient_frame(&mut cell, &mut positions, mode_slice)?;
        let chart = JointChart::new(
            cell,
            n / 3,
            config.mask,
            config.external_stress,
            config.weight,
        )?;
        let mode_q = match mode.len() {
            len if len == n => {
                let mut full = Array1::zeros(chart.dimension());
                full.slice_mut(s![..n]).assign(&mode);
                full
            }
            len if len == chart.dimension() => mode,
            _ => {
                return Err(SaddleError::Shape(
                    "solid-state dimer mode must be 3N or the generalized length".into(),
                ));
            }
        };
        let mut q = Array1::zeros(chart.dimension());
        q.slice_mut(s![..n]).assign(&positions);
        let inner = MinModeSession::new(config.search.with_saddle_check(None), q, mode_q)?;
        Ok(Self {
            inner,
            chart: Some(chart),
            snapshot: Mutex::new(Snapshot::default()),
            positions,
            cell,
            stress: None,
            volume,
            energy: None,
            index,
            flat,
            escapes_left,
            escape_step,
            rejected_at: Vec::new(),
            index_calls: 0,
            stress_check,
        })
    }

    /// True when the cell block is absent and the step is the fixed-cell dimer.
    pub fn is_frozen(&self) -> bool {
        self.chart.is_none()
    }

    /// Jacobian. `None` on a frozen cell.
    pub fn jacobian(&self) -> Option<f64> {
        self.chart.as_ref().map(JointChart::jacobian)
    }

    /// Chart. `None` on a frozen cell.
    pub fn chart(&self) -> Option<&JointChart> {
        self.chart.as_ref()
    }

    /// Generalized coordinate the stepper holds. On a frozen cell this
    /// is the Cartesian position.
    pub fn generalized(&self) -> ArrayView1<'_, f64> {
        self.inner.position()
    }

    /// Cartesian positions.
    pub fn positions(&self) -> ArrayView1<'_, f64> {
        self.positions.view()
    }

    /// Current cell, lattice vectors as rows.
    pub fn cell(&self) -> M3 {
        self.cell
    }

    /// Generalized mode, unit length in the joint space.
    pub fn mode(&self) -> ArrayView1<'_, f64> {
        self.inner.mode()
    }

    /// Curvature along [`Self::mode`].
    pub fn curvature(&self) -> f64 {
        self.inner.curvature()
    }

    /// Enthalpy of the last joint evaluation at the accepted point.
    pub fn energy(&self) -> Option<f64> {
        self.energy
    }

    /// Cell volume.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Cauchy stress last recorded at the accepted point.
    pub fn stress(&self) -> Option<M3> {
        self.stress
    }

    /// Elastic dipole `P = V σ` at the recorded stress.
    pub fn elastic_dipole(&self) -> Option<M3> {
        self.stress.map(|sigma| virial(self.volume, sigma))
    }

    /// One minimum-mode step.
    pub fn step<S: PointSurface>(&mut self, surface: &S) -> Result<SolidDimerReport, SaddleError> {
        let Some(chart) = self.chart.clone() else {
            let report = self.inner.step(surface)?;
            self.positions = self.inner.position().to_owned();
            self.stress = None;
            self.energy = None;
            return self.adjudicate(surface, report);
        };
        if let Some(check) = self.stress_check {
            let (r, h) = chart.geometry(self.inner.position())?;
            check_cauchy_stress(surface, r.view(), h, check)?;
            self.stress_check = None;
        }
        let snapshot = std::mem::take(&mut self.snapshot);
        let result = {
            let adapter = JointSurface {
                surface,
                chart: &chart,
                snapshot: &snapshot,
            };
            self.inner.step(&adapter)
        };
        let snap = snapshot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        self.snapshot = snapshot;
        let q = self.inner.position().to_owned();
        let (r, h) = chart.geometry(q.view())?;
        self.positions = r;
        self.cell = h;
        self.volume = m3_det(h).abs();
        let recorded = snap.valid && snap.q == q;
        if recorded {
            self.stress = Some(snap.stress);
            self.energy = Some(snap.energy);
        } else if result.is_ok() {
            // The mode estimate's last probe is not the accepted point.
            // Read the stress there without counting it as a translation.
            let sigma = load_stress(surface, self.positions.view(), self.cell)?;
            let flat = m3_to_row9(self.cell);
            let (energy, _) = surface.eval_in_cell(self.positions.view(), &flat)?;
            self.stress = Some(sigma);
            self.energy = Some(chart.enthalpy(energy, q.view())?);
        }
        let report = result?;
        self.adjudicate_joint(surface, report)
    }

    /// Projected index at the current generalized coordinate.
    ///
    /// Uses the same chart and the same excluded directions as
    /// [`Self::step`]. The search is not moved.
    pub fn index<S: PointSurface>(&self, surface: &S) -> Result<IndexReport, SaddleError> {
        let check = self.index.unwrap_or_else(IndexCheck::first_order);
        let q = self.inner.position().to_owned();
        if let Some(chart) = &self.chart {
            let snapshot = Mutex::new(Snapshot::default());
            let adapter = JointSurface {
                surface,
                chart,
                snapshot: &snapshot,
            };
            index_at(&adapter, q.view(), check)
        } else {
            index_at(surface, q.view(), check)
        }
    }

    /// Loop [`Self::step`] until convergence or `max_steps`.
    pub fn run<S: PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<SolidDimerReport, SaddleError> {
        let mut report = self.step(surface)?;
        let mut calls = 1usize;
        while report.status == MinModeStatus::Running
            && report.iteration < max_steps
            && calls < max_steps
        {
            report = self.step(surface)?;
            calls += 1;
        }
        Ok(report)
    }

    /// Move to a generalized coordinate on the chart this search was
    /// built with.
    ///
    /// A frozen cell takes Cartesian positions. A free cell takes the
    /// joint vector of [`JointChart`]: non-affine positions, then the
    /// free strains as `J ε`, the same length as [`Self::generalized`].
    /// The reference cell, the external stress and `J` stay as they
    /// were at construction, so a later [`Self::step`] is still the
    /// enthalpy of that chart. Passing the current cell back into
    /// [`Self::new`] would start a different chart.
    pub fn set_generalized(&mut self, q: Array1<f64>) -> Result<(), SaddleError> {
        if let Some(chart) = &self.chart {
            let (r, h) = chart.geometry(q.view())?;
            self.inner.set_position(q, None)?;
            self.positions = r;
            self.cell = h;
            self.volume = m3_det(h).abs();
        } else {
            self.inner.set_position(q.clone(), None)?;
            self.positions = q;
        }
        self.stress = None;
        self.energy = None;
        *self
            .snapshot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Snapshot::default();
        Ok(())
    }

    /// Replace the mode seed. The length is the generalized coordinate,
    /// and the direction is normalised.
    pub fn set_mode(&mut self, mode: Array1<f64>) -> Result<(), SaddleError> {
        self.inner.set_mode(mode)
    }

    /// Cauchy stress at the current geometry.
    ///
    /// Uses [`PointSurface::cauchy_stress`] when the surface supplies
    /// one, otherwise [`finite_difference_cauchy_stress`]. This is an
    /// extra evaluation, not part of [`Self::step`], so a frozen step
    /// stays identical to [`MinModeSession::step`].
    pub fn measure_stress<S: PointSurface>(&mut self, surface: &S) -> Result<M3, SaddleError> {
        let (positions, cell) = if let Some(chart) = &self.chart {
            chart.geometry(self.inner.position())?
        } else {
            (self.positions.clone(), self.cell)
        };
        let sigma = load_stress(surface, positions.view(), cell)?;
        self.positions = positions;
        self.cell = cell;
        self.volume = m3_det(cell).abs();
        self.stress = Some(sigma);
        Ok(sigma)
    }
}

fn map_report(
    report: MinModeReport,
    stress: Option<M3>,
    volume: f64,
    verdict: Option<IndexReport>,
    index_evaluations: usize,
) -> SolidDimerReport {
    SolidDimerReport {
        status: report.status,
        max_force: report.max_force,
        curvature: report.curvature,
        rotations: report.rotations,
        iteration: report.iteration,
        evaluations: report.evaluations,
        stress,
        volume,
        negative_modes: verdict.as_ref().map(|v| v.negative),
        unresolved_modes: verdict.as_ref().map(|v| v.unresolved),
        rejected: verdict.as_ref().is_some_and(|v| !v.is_first_order()),
        index_evaluations,
        eigenvalues: verdict.map(|v| v.values).unwrap_or_default(),
    }
}

impl SolidDimer {
    fn adjudicate_joint<S: PointSurface>(
        &mut self,
        surface: &S,
        report: MinModeReport,
    ) -> Result<SolidDimerReport, SaddleError> {
        let Some(chart) = self.chart.clone() else {
            return Err(SaddleError::Invalid(
                "solid-state joint chart missing".into(),
            ));
        };
        let snapshot = Mutex::new(Snapshot::default());
        let adapter = JointSurface {
            surface,
            chart: &chart,
            snapshot: &snapshot,
        };
        self.adjudicate(&adapter, report)
    }

    /// A converged force is not a saddle until the projected index is 1.
    /// An unresolved index is rejected where it stands: the modes that an
    /// escape would follow are the ones in doubt.
    /// A flat mode stays running until the harmonic residual fits in
    /// [`SolidDimerConfig::flat`].
    fn adjudicate<S: PointSurface>(
        &mut self,
        surface: &S,
        mut report: MinModeReport,
    ) -> Result<SolidDimerReport, SaddleError> {
        let mut verdict = None;
        if report.status == MinModeStatus::Converged && self.flat > 0.0 && report.curvature < -1e-3
        {
            let limit = (self.flat * report.curvature.abs()).max(1e-5);
            if report.max_force > limit && self.inner.force_tol() > limit * (1.0 + 1e-9) {
                self.inner.set_force_tol(limit)?;
                report.status = MinModeStatus::Running;
            }
        }
        if report.status == MinModeStatus::Converged
            && let Some(check) = self.index
        {
            let found = index_at(surface, self.inner.position(), check)?;
            report.evaluations += found.evaluations;
            self.index_calls += found.evaluations;
            if found.negative > 1
                && found.unresolved == 0
                && self.escapes_left > 0
                && self.leave(surface, &found)?
            {
                self.escapes_left -= 1;
                report.status = MinModeStatus::Running;
            } else {
                verdict = Some(found);
            }
        }
        Ok(map_report(
            report,
            self.stress,
            self.volume,
            verdict,
            self.index_calls,
        ))
    }

    /// Step off a higher-index point along its softest negative mode.
    ///
    /// The lowest mode stays the seed, so the next translation still
    /// climbs that direction and minimises the rest. Returns false when
    /// neither sign lowers the enthalpy.
    fn leave<S: PointSurface>(
        &mut self,
        surface: &S,
        verdict: &IndexReport,
    ) -> Result<bool, SaddleError> {
        let q = self.inner.position().to_owned();
        self.rejected_at.push(q.clone());
        let soft = verdict.vectors.column(verdict.negative - 1).to_owned();
        let hard = verdict.vectors.column(0).to_owned();
        let (reference, _) = surface.eval(q.view())?;
        let mut sign = 0.0;
        let mut lowest = reference;
        for candidate in [1.0, -1.0] {
            let trial = &q + &(&soft * (candidate * 0.05));
            if !trial.iter().all(|value| value.is_finite()) {
                continue;
            }
            let (energy, _) = surface.eval(trial.view())?;
            if energy < lowest {
                lowest = energy;
                sign = candidate;
            }
        }
        if sign == 0.0 {
            return Ok(false);
        }
        let relaxed =
            walk_soft_positive(surface, &q, &soft, &hard, sign, self.escape_step.max(0.01))?;
        if rms_to_nearest(&relaxed, &self.rejected_at) <= 1e-4 {
            return Ok(false);
        }
        self.inner.reset();
        self.inner.set_position(relaxed, None)?;
        self.inner.set_mode(hard)?;
        self.pull_geometry()?;
        Ok(true)
    }

    fn pull_geometry(&mut self) -> Result<(), SaddleError> {
        if let Some(chart) = &self.chart {
            let q = self.inner.position().to_owned();
            let (positions, cell) = chart.geometry(q.view())?;
            self.positions = positions;
            self.cell = cell;
            self.volume = m3_det(cell).abs();
        } else {
            self.positions = self.inner.position().to_owned();
        }
        self.stress = None;
        self.energy = None;
        *self
            .snapshot
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Snapshot::default();
        Ok(())
    }
}

fn rms_to_nearest(point: &Array1<f64>, previous: &[Array1<f64>]) -> f64 {
    let mut nearest = f64::MAX;
    for earlier in previous {
        let mut sum = 0.0;
        for (left, right) in point.iter().zip(earlier.iter()) {
            let delta = left - right;
            sum += delta * delta;
        }
        let rms = (sum / point.len() as f64).sqrt();
        nearest = nearest.min(rms);
    }
    nearest
}

/// Step along `soft` until its Rayleigh quotient is no longer negative.
///
/// The probe that chose `sign` is the downhill side. The hard mode is
/// held fixed so the walk stays on that ridge. A 0.02 Å step is past
/// the cubic scale of the copper soft mode, where one side of a 0.05 Å
/// probe rises.
fn walk_soft_positive<S: PointSurface>(
    surface: &S,
    start: &Array1<f64>,
    soft: &Array1<f64>,
    hard: &Array1<f64>,
    sign: f64,
    step: f64,
) -> Result<Array1<f64>, SaddleError> {
    let mut q = start.clone();
    for _ in 0..12 {
        q = &q + &(soft * (sign * step));
        let drift = (&q - start).dot(hard);
        q = &q - &(hard * drift);
        if rayleigh(surface, &q, soft)? >= -1e-4 {
            break;
        }
    }
    Ok(q)
}

fn rayleigh<S: PointSurface>(
    surface: &S,
    q: &Array1<f64>,
    direction: &Array1<f64>,
) -> Result<f64, SaddleError> {
    let step = 1e-4;
    let plus = q + &(direction * step);
    let minus = q - &(direction * step);
    let (_, g_plus) = surface.eval(plus.view())?;
    let (_, g_minus) = surface.eval(minus.view())?;
    if g_plus.len() != q.len() || g_minus.len() != q.len() {
        return Err(SaddleError::Shape(
            "index-check Rayleigh gradient length changed".into(),
        ));
    }
    let mut slope = 0.0;
    for i in 0..q.len() {
        slope += direction[i] * (g_plus[i] - g_minus[i]);
    }
    Ok(slope / (2.0 * step))
}

fn orthonormal_excluded<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
) -> Result<Vec<Array1<f64>>, SaddleError> {
    let modes = surface.excluded_modes(x)?;
    if modes.ncols() != x.len() || !modes.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::Shape("index-check excluded directions".into()));
    }
    let mut basis = Vec::new();
    for row in modes.rows() {
        let mut direction = row.to_owned();
        for earlier in &basis {
            let scale = direction.dot(earlier);
            direction = direction - earlier * scale;
        }
        let norm = direction.dot(&direction).sqrt();
        if norm > 1e-10 {
            direction /= norm;
            basis.push(direction);
        }
    }
    Ok(basis)
}

fn remove_directions(vector: &Array1<f64>, modes: &[Array1<f64>]) -> Array1<f64> {
    let mut out = vector.clone();
    for _ in 0..2 {
        for mode in modes {
            let scale = out.dot(mode);
            out = out - mode * scale;
        }
    }
    out
}

/// A surface whose Hessian actions are differences of its gradients.
struct Differenced<'a, S>(&'a S);

impl<S: PointSurface> PointSurface for Differenced<'_, S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.0.eval(x)
    }
}

struct JointSurface<'a, S> {
    surface: &'a S,
    chart: &'a JointChart,
    snapshot: &'a Mutex<Snapshot>,
}

impl<S: PointSurface> PointSurface for JointSurface<'_, S> {
    fn eval(&self, q: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (r, h) = self.chart.geometry(q)?;
        let flat = m3_to_row9(h);
        let (energy, g_cart) = self.surface.eval_in_cell(r.view(), &flat)?;
        if g_cart.len() != r.len() {
            return Err(SaddleError::Shape(
                "solid-state surface gradient length".into(),
            ));
        }
        let sigma = load_stress(self.surface, r.view(), h)?;
        let enthalpy = self.chart.enthalpy(energy, q)?;
        let gradient = self.chart.gradient(q, g_cart.view(), sigma)?;
        if let Ok(mut slot) = self.snapshot.lock() {
            *slot = Snapshot {
                q: q.to_owned(),
                stress: sigma,
                energy: enthalpy,
                valid: true,
            };
        }
        Ok((enthalpy, gradient))
    }

    fn excluded_modes(&self, q: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        let (r, _) = self.chart.geometry(q)?;
        let cart = self.surface.excluded_modes(r.view())?;
        if cart.nrows() == 0 {
            return Ok(Array2::zeros((0, q.len())));
        }
        if cart.ncols() != r.len() || !cart.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::Shape("solid-state excluded directions".into()));
        }
        // r = r0 (I + ε), so a Cartesian displacement dr is dr0 = dr (I + ε)^{-1}.
        let eps = self.chart.strain(q)?;
        let minv = m3_inv(deform(eps))?;
        let mut out = Array2::zeros((cart.nrows(), q.len()));
        let atoms = r.len() / 3;
        for row in 0..cart.nrows() {
            for atom in 0..atoms {
                let dr = [
                    cart[(row, 3 * atom)],
                    cart[(row, 3 * atom + 1)],
                    cart[(row, 3 * atom + 2)],
                ];
                for a in 0..3 {
                    let mut acc = 0.0;
                    for b in 0..3 {
                        acc += dr[b] * minv[b][a];
                    }
                    out[(row, 3 * atom + a)] = acc;
                }
            }
        }
        Ok(out)
    }
}

fn load_stress<S: PointSurface>(
    surface: &S,
    positions: ArrayView1<f64>,
    cell: M3,
) -> Result<M3, SaddleError> {
    let flat = m3_to_row9(cell);
    match surface.cauchy_stress(positions, &flat)? {
        Some(packed) => {
            if !packed.iter().all(|v| v.is_finite()) {
                return Err(SaddleError::NonFinite("solid-state stress"));
            }
            Ok(m3_from_row9(packed))
        }
        None => finite_difference_cauchy_stress(surface, positions, cell, 1e-5),
    }
}

fn strained_energy<S: PointSurface>(
    surface: &S,
    positions: ArrayView1<f64>,
    cell: M3,
    eps: M3,
) -> Result<f64, SaddleError> {
    let deform = deform(eps);
    let h = m3_mul(cell, deform);
    let mut r = Array1::zeros(positions.len());
    for atom in 0..positions.len() / 3 {
        let row = [
            positions[3 * atom],
            positions[3 * atom + 1],
            positions[3 * atom + 2],
        ];
        let out = row_mul(row, deform);
        for c in 0..3 {
            r[3 * atom + c] = out[c];
        }
    }
    let (energy, _) = surface.eval_in_cell(r.view(), &m3_to_row9(h))?;
    if !energy.is_finite() {
        return Err(SaddleError::NonFinite("strained energy"));
    }
    Ok(energy)
}

fn deform(eps: M3) -> M3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = eps[i][j];
        }
        m[i][i] += 1.0;
    }
    m
}

fn lower_triangular(cell: &M3) -> bool {
    cell[0][1].abs() <= 1e-8 && cell[0][2].abs() <= 1e-8 && cell[1][2].abs() <= 1e-8
}

fn fold_lower(mut stress: M3) -> M3 {
    let upper = [
        (0, 1, stress[0][1]),
        (0, 2, stress[0][2]),
        (1, 2, stress[1][2]),
    ];
    for (i, j, value) in upper {
        if stress[j][i] == 0.0 {
            stress[j][i] = value;
        }
        stress[i][j] = 0.0;
    }
    stress
}

fn row_mul(row: [f64; 3], m: M3) -> [f64; 3] {
    [
        row[0] * m[0][0] + row[1] * m[1][0] + row[2] * m[2][0],
        row[0] * m[0][1] + row[1] * m[1][1] + row[2] * m[2][1],
        row[0] * m[0][2] + row[1] * m[1][2] + row[2] * m[2][2],
    ]
}

fn transpose(a: M3) -> M3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Same frame as [`orient_lower_triangular`], applied to the atomic mode too.
fn orient_frame(
    cell: &mut M3,
    positions: &mut Array1<f64>,
    mode: &mut [f64],
) -> Result<(), SaddleError> {
    let mut check_cell = *cell;
    let mut check_pos = positions.clone();
    orient_lower_triangular(&mut check_cell, &mut check_pos)?;
    let a = cell[0];
    let b = cell[1];
    let na = norm3(a);
    let e1 = [a[0] / na, a[1] / na, a[2] / na];
    let along = dot3(b, e1);
    let b_perp = [
        b[0] - along * e1[0],
        b[1] - along * e1[1],
        b[2] - along * e1[2],
    ];
    let nb = norm3(b_perp);
    let e2 = [b_perp[0] / nb, b_perp[1] / nb, b_perp[2] / nb];
    let e3 = cross3(e1, e2);
    let rotation = [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ];
    let n = positions.len();
    apply_rotation(positions, rotation);
    if mode.len() >= n {
        apply_rotation_prefix(mode, n, rotation);
    }
    *cell = check_cell;
    if positions
        .iter()
        .zip(check_pos.iter())
        .any(|(left, right)| (left - right).abs() > 1e-8)
    {
        return Err(SaddleError::Invalid(
            "solid-state orientation disagreed with the band frame".into(),
        ));
    }
    Ok(())
}

fn apply_rotation(positions: &mut Array1<f64>, rotation: M3) {
    for atom in 0..positions.len() / 3 {
        let row = [
            positions[3 * atom],
            positions[3 * atom + 1],
            positions[3 * atom + 2],
        ];
        let out = row_mul(row, rotation);
        for c in 0..3 {
            positions[3 * atom + c] = out[c];
        }
    }
}

fn apply_rotation_prefix(mode: &mut [f64], n: usize, rotation: M3) {
    for atom in 0..(n / 3) {
        let row = [mode[3 * atom], mode[3 * atom + 1], mode[3 * atom + 2]];
        let out = row_mul(row, rotation);
        for c in 0..3 {
            mode[3 * atom + c] = out[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{ArrayView1, array};
    use rgmin::Method;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn npt_berendsen_step_matches_the_inline_volume_factor() {
        let modulus = 0.87;
        let beta = 1.0 / modulus;
        let omega = crate::angular_scale_rad_s();
        let dt = 2.0e-15 * omega;
        let tau = 0.5e-12 * omega;
        let max_strain = 0.005;
        let low = 1.0 - max_strain;
        let high = 1.0 + max_strain;
        let samples = [-10.0, -2.0, -0.5, -0.01, 0.0, 0.01, 0.5, 1.09, 2.0, 10.0];
        for hydro in samples {
            let mu = (1.0 - beta * dt / tau * hydro).clamp(low, high);
            let inline = mu.cbrt();
            let shared = BerendsenIsotropic::default()
                .with_max_strain_per_step(max_strain)
                .scale(hydro, modulus, dt, tau)
                .expect("berendsen scale");
            assert_eq!(
                shared.to_bits(),
                inline.to_bits(),
                "hydro {hydro} shared {shared} inline {inline}"
            );
        }
    }

    #[test]
    fn berendsen_scale_expands_a_compressed_cell() {
        let compressed = berendsen_isotropic_scale(-0.1, 1.0, 1.0, 1.0).expect("scale");
        let stretched = berendsen_isotropic_scale(0.1, 1.0, 1.0, 1.0).expect("scale");
        assert!(compressed > 1.0);
        assert!(stretched < 1.0);
        let idle = berendsen_isotropic_scale(0.0, 1.0, 1.0, 1.0).expect("scale");
        assert!((idle - 1.0).abs() < 1.0e-15);
        assert!(berendsen_isotropic_scale(0.1, 0.0, 1.0, 1.0).is_err());
    }

    /// Strain step for the pair-spring Cauchy stress.
    const PAIR_STRESS_STEP: f64 = 1.0e-6;
    /// Lattice constant agreement for the relaxed pair crystal.
    const PAIR_LATTICE_TOLERANCE: f64 = 1.0e-8;
    /// Hydrostatic tension left at that lattice constant.
    const PAIR_TENSION_TOLERANCE: f64 = 1.0e-6;

    /// Nearest image springs along the three cell edges.
    struct EdgeSprings {
        k: f64,
        r0: f64,
    }

    impl PointSurface for EdgeSprings {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.eval_in_cell(r, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut energy = 0.0;
            for edge in 0..3 {
                let base = 3 * edge;
                let length = (cell[base] * cell[base]
                    + cell[base + 1] * cell[base + 1]
                    + cell[base + 2] * cell[base + 2])
                    .sqrt();
                let delta = length - self.r0;
                energy += 0.5 * self.k * delta * delta;
            }
            Ok((energy, Array1::zeros(r.len())))
        }
    }

    fn hydrostatic_tension(stress: M3) -> f64 {
        (stress[0][0] + stress[1][1] + stress[2][2]) / 3.0
    }

    fn pair_tension(length: f64) -> f64 {
        let springs = EdgeSprings { k: 1.0, r0: 1.0 };
        let origin = array![0.0, 0.0, 0.0];
        let stress = finite_difference_cauchy_stress(
            &springs,
            origin.view(),
            diagonal(length, length, length),
            PAIR_STRESS_STEP,
        )
        .expect("pair stress");
        hydrostatic_tension(stress)
    }

    #[test]
    fn berendsen_scale_is_identity_at_zero_tension() {
        let cases = [(1.0, 1.0, 1.0), (0.87, 0.002, 0.5), (4.0, 0.1, 10.0)];
        for (modulus, dt, tau) in cases {
            let scale = berendsen_isotropic_scale(0.0, modulus, dt, tau).expect("scale");
            assert_eq!(scale.to_bits(), 1.0_f64.to_bits());
            let capped = BerendsenIsotropic::default()
                .with_max_strain_per_step(0.005)
                .scale(0.0, modulus, dt, tau)
                .expect("capped");
            assert_eq!(capped.to_bits(), 1.0_f64.to_bits());
        }
    }

    #[test]
    fn berendsen_scale_shrinks_a_stretched_cell() {
        let stretched = pair_tension(1.05);
        assert!(
            stretched > 0.0,
            "a stretched pair cell is under tension, got {stretched}"
        );
        let shrink = berendsen_isotropic_scale(stretched, 1.0, 0.2, 1.0).expect("scale");
        assert!(
            shrink < 1.0,
            "tension {stretched} must shrink the cell, scale {shrink}"
        );
        let compressed = pair_tension(0.95);
        assert!(
            compressed < 0.0,
            "a compressed pair cell is under compression, got {compressed}"
        );
        let grow = berendsen_isotropic_scale(compressed, 1.0, 0.2, 1.0).expect("scale");
        assert!(
            grow > 1.0,
            "tension {compressed} must expand the cell, scale {grow}"
        );
    }

    #[test]
    fn berendsen_scale_rejects_bad_arguments() {
        let bad = [
            (f64::NAN, 1.0, 1.0, 1.0),
            (f64::INFINITY, 1.0, 1.0, 1.0),
            (f64::NEG_INFINITY, 1.0, 1.0, 1.0),
            (0.1, f64::NAN, 1.0, 1.0),
            (0.1, f64::INFINITY, 1.0, 1.0),
            (0.1, 0.0, 1.0, 1.0),
            (0.1, -1.0, 1.0, 1.0),
            (0.1, 1.0, f64::NAN, 1.0),
            (0.1, 1.0, 0.0, 1.0),
            (0.1, 1.0, -0.5, 1.0),
            (0.1, 1.0, 1.0, f64::NAN),
            (0.1, 1.0, 1.0, 0.0),
            (0.1, 1.0, 1.0, -1.0),
        ];
        for (tension, modulus, dt, tau) in bad {
            assert!(
                berendsen_isotropic_scale(tension, modulus, dt, tau).is_err(),
                "tension {tension} modulus {modulus} dt {dt} tau {tau}"
            );
        }
        assert!(berendsen_isotropic_scale(2.0, 1.0, 1.0, 1.0).is_err());
        let bad_caps = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.0, 1.5];
        for cap in bad_caps {
            assert!(
                BerendsenIsotropic::default()
                    .with_max_strain_per_step(cap)
                    .scale(0.1, 1.0, 1.0, 1.0)
                    .is_err(),
                "cap {cap}"
            );
        }
        let capped = BerendsenIsotropic::default()
            .with_max_strain_per_step(0.005)
            .scale(2.0, 1.0, 1.0, 1.0)
            .expect("capped");
        assert_eq!(capped.to_bits(), (1.0 - 0.005_f64).cbrt().to_bits());
    }

    #[test]
    fn berendsen_scale_relaxes_a_pair_crystal_to_zero_stress() {
        let rest = 1.0;
        let mut length = 1.08;
        let mut scale = 0.0;
        for _ in 0..400 {
            let tension = pair_tension(length);
            scale = berendsen_isotropic_scale(tension, 1.0, 0.25, 1.0).expect("scale");
            length *= scale;
        }
        assert!(
            (length - rest).abs() < PAIR_LATTICE_TOLERANCE,
            "lattice {length} last scale {scale}"
        );
        let tension = pair_tension(length);
        assert!(
            tension.abs() < PAIR_TENSION_TOLERANCE,
            "tension {tension} at lattice {length}"
        );
    }

    fn diagonal(x: f64, y: f64, z: f64) -> M3 {
        [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]
    }

    struct Well;

    impl PointSurface for Well {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y, z) = (r[0], r[1], r[2]);
            let energy = (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z;
            Ok((energy, array![4.0 * x * (x * x - 1.0), 4.0 * y, 4.0 * z]))
        }
    }

    struct Split {
        evals: AtomicUsize,
        cells: AtomicUsize,
    }

    impl PointSurface for Split {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            Well.eval(r)
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let _ = cell;
            self.cells.fetch_add(1, Ordering::Relaxed);
            self.eval(r)
        }
    }

    #[test]
    fn frozen_first_order_enables_projected_index_certification() {
        let config = SolidDimerConfig::frozen_first_order(MinModeConfig::default());
        let check = config
            .index
            .expect("Vineyard searches must certify one projected negative mode");
        assert_eq!(check.lowest, IndexCheck::first_order().lowest);
        assert_eq!(check.negative, IndexCheck::first_order().negative);
        assert!(check.escapes > 0);
    }

    #[test]
    fn frozen_cell_matches_the_fixed_cell_dimer() {
        let start = array![0.4, 0.15, -0.05];
        let mode = array![0.2, 1.0, -0.4];
        let cell = diagonal(6.0, 5.0, 7.0);
        for method in [
            Method::fire(rgmin::FireKind::V2),
            Method::lbfgs_with_memory(7),
        ] {
            let search = MinModeConfig::default()
                .with_method(method.clone())
                .with_force_tol(1e-12)
                .with_max_move(0.08)
                .with_max_rotations(8);
            let mut plain =
                MinModeSession::new(search.clone(), start.clone(), mode.clone()).unwrap();
            let mut solid = SolidDimer::new(
                SolidDimerConfig::frozen(search),
                start.clone(),
                cell,
                mode.clone(),
            )
            .unwrap();
            assert!(solid.is_frozen());
            assert!(solid.jacobian().is_none());
            let surface = Split {
                evals: AtomicUsize::new(0),
                cells: AtomicUsize::new(0),
            };
            for _ in 0..4 {
                let left = plain.step(&Well).unwrap();
                let right = solid.step(&surface).unwrap();
                assert_eq!(left.evaluations, right.evaluations);
                assert_eq!(left.curvature.to_bits(), right.curvature.to_bits());
                assert_eq!(left.max_force.to_bits(), right.max_force.to_bits());
                assert_eq!(left.status, right.status);
                for (a, b) in plain.position().iter().zip(solid.positions().iter()) {
                    assert_eq!(a, b);
                }
                for (a, b) in plain.mode().iter().zip(solid.mode().iter()) {
                    assert_eq!(a, b);
                }
            }
            assert_eq!(surface.cells.load(Ordering::Relaxed), 0);
            assert!(surface.evals.load(Ordering::Relaxed) > 0);
        }
    }

    /// E = (r_x - 0.2)^2 + (h_00 - 7)^2. The stress is the right-strain derivative.
    struct Shifted;

    impl PointSurface for Shifted {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.eval_in_cell(r, &[7.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 4.0])
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let dx = r[0] - 0.2;
            let dh = cell[0] - 7.0;
            let mut g = Array1::zeros(r.len());
            g[0] = 2.0 * dx;
            Ok((dx * dx + dh * dh, g))
        }
    }

    fn analytic_shift_stress(r: ArrayView1<f64>, cell: M3) -> M3 {
        let g0 = 2.0 * (r[0] - 0.2);
        let dh = 2.0 * (cell[0][0] - 7.0);
        let volume = m3_det(cell).abs();
        let mut sigma = [[0.0; 3]; 3];
        for (p, row) in sigma.iter_mut().enumerate() {
            for (q, entry) in row.iter_mut().enumerate() {
                let mut deriv = if q == 0 { g0 * r[p] } else { 0.0 };
                if q == 0 {
                    deriv += dh * cell[0][p];
                }
                *entry = deriv / volume;
            }
        }
        sigma
    }

    #[test]
    fn finite_difference_stress_matches_the_right_strain_derivative() {
        let cell = [[5.5, 0.0, 0.0], [0.4, 4.2, 0.0], [0.1, -0.2, 6.0]];
        let positions = array![0.7, -0.3, 0.2];
        let fd = finite_difference_cauchy_stress(&Shifted, positions.view(), cell, 1e-6).unwrap();
        let analytic = analytic_shift_stress(positions.view(), cell);
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(fd[i][j], analytic[i][j], epsilon = 1e-8);
            }
        }
        let dipole = virial(m3_det(cell).abs(), fd);
        assert_abs_diff_eq!(
            dipole[0][0],
            m3_det(cell).abs() * analytic[0][0],
            epsilon = 1e-8
        );
    }

    #[test]
    fn generalized_gradient_matches_a_finite_difference_of_the_enthalpy() {
        let cell = diagonal(4.0, 5.0, 6.0);
        let mut external = [[0.0; 3]; 3];
        external[0][0] = 0.15;
        external[1][0] = -0.04;
        let chart = JointChart::new(cell, 1, CellMask::all(), external, 1.0).unwrap();
        assert_abs_diff_eq!(
            chart.jacobian(),
            (4.0 * 5.0 * 6.0_f64).cbrt(),
            epsilon = 1e-12
        );
        let mut q = Array1::zeros(chart.dimension());
        q[0] = 0.55;
        q[1] = -0.2;
        q[2] = 0.15;
        // Finite right strain, so the chain rule is not the identity.
        q[3] = 0.12 * chart.jacobian();
        q[7] = -0.05 * chart.jacobian();
        let (r, h) = chart.geometry(q.view()).unwrap();
        let (energy, g_cart) = Shifted.eval_in_cell(r.view(), &m3_to_row9(h)).unwrap();
        let sigma = finite_difference_cauchy_stress(&Shifted, r.view(), h, 1e-6).unwrap();
        let gradient = chart.gradient(q.view(), g_cart.view(), sigma).unwrap();
        let enthalpy = chart.enthalpy(energy, q.view()).unwrap();
        let step = 1e-6;
        for k in 0..q.len() {
            let mut plus = q.clone();
            let mut minus = q.clone();
            plus[k] += step;
            minus[k] -= step;
            let e_plus = enthalpy_of(&chart, plus.view());
            let e_minus = enthalpy_of(&chart, minus.view());
            let fd = (e_plus - e_minus) / (2.0 * step);
            assert_abs_diff_eq!(gradient[k], fd, epsilon = 1e-6);
        }
        let _ = enthalpy;
    }

    fn enthalpy_of(chart: &JointChart, q: ArrayView1<f64>) -> f64 {
        let (r, h) = chart.geometry(q).unwrap();
        let (energy, _) = Shifted.eval_in_cell(r.view(), &m3_to_row9(h)).unwrap();
        chart.enthalpy(energy, q).unwrap()
    }

    /// Two atoms tied to fractional sites of a cell with a metric
    /// spring: `E = k/2 |h hᵀ - G0|² + Σ w/2 |d|² + c (d·u)³` with
    /// `d = r - s h`. Every cell entry moves the energy, the cubic term
    /// leaves the stress unsymmetric, and the stress is analytic.
    struct Tethered;

    const SITES: [[f64; 3]; 2] = [[0.1, 0.2, 0.3], [0.6, 0.5, 0.75]];
    const TILT: [f64; 3] = [0.48, 0.6, 0.64];

    impl Tethered {
        fn evaluate(r: ArrayView1<f64>, h: M3) -> (f64, Array1<f64>, M3) {
            let reference = [[4.0, 0.0, 0.0], [0.2, 4.4, 0.0], [-0.1, 0.3, 4.8]];
            let (k, w, c) = (0.02, 1.3, 0.4);
            let metric = m3_mul(h, transpose(h));
            let metric0 = m3_mul(reference, transpose(reference));
            let strain = add(metric, scale(-1.0, metric0));
            let mut energy = 0.5 * k * strain.iter().flatten().map(|v| v * v).sum::<f64>();
            let mut d_cell = scale(2.0 * k, m3_mul(strain, h));
            let mut gradient = Array1::zeros(6);
            for (atom, site) in SITES.iter().enumerate() {
                let anchor = row_mul(*site, h);
                let d: [f64; 3] = std::array::from_fn(|a| r[3 * atom + a] - anchor[a]);
                let along = dot3(d, TILT);
                energy += 0.5 * w * dot3(d, d) + c * along.powi(3);
                for a in 0..3 {
                    let g = w * d[a] + 3.0 * c * along * along * TILT[a];
                    gradient[3 * atom + a] = g;
                    for (row, &s) in d_cell.iter_mut().zip(site) {
                        row[a] -= s * g;
                    }
                }
            }
            let volume = m3_det(h).abs();
            let sigma: M3 = std::array::from_fn(|p| {
                std::array::from_fn(|q| {
                    let atoms: f64 = (0..2).map(|i| r[3 * i + p] * gradient[3 * i + q]).sum();
                    let cell: f64 = (0..3).map(|row| h[row][p] * d_cell[row][q]).sum();
                    (atoms + cell) / volume
                })
            });
            (energy, gradient, sigma)
        }
    }

    impl PointSurface for Tethered {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (energy, gradient, _) =
                Self::evaluate(r, [[4.0, 0.0, 0.0], [0.2, 4.4, 0.0], [-0.1, 0.3, 4.8]]);
            Ok((energy, gradient))
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let (energy, gradient, _) = Self::evaluate(r, m3_from_row9(*cell));
            Ok((energy, gradient))
        }

        fn cauchy_stress(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<Option<[f64; 9]>, SaddleError> {
            Ok(Some(m3_to_row9(Self::evaluate(r, m3_from_row9(*cell)).2)))
        }
    }

    #[test]
    fn analytic_cell_force_matches_finite_differences_for_every_mask() {
        let cell = [[4.3, 0.0, 0.0], [0.35, 4.6, 0.0], [-0.25, 0.4, 5.0]];
        let external = [[0.07, 0.0, 0.0], [-0.02, 0.05, 0.0], [0.03, 0.01, -0.04]];
        let atoms = array![0.6, 1.1, 1.4, 2.9, 2.6, 4.0];
        for bits in 1..64_u32 {
            let mask = CellMask::voigt(std::array::from_fn(|k| bits & (1 << k) != 0));
            let chart = JointChart::new(cell, 2, mask, external, 1.7).unwrap();
            assert_eq!(chart.n_strain(), bits.count_ones() as usize);
            let mut q = Array1::zeros(chart.dimension());
            q.slice_mut(s![..6]).assign(&atoms);
            for k in 0..chart.n_strain() {
                q[6 + k] = (0.04 - 0.017 * k as f64) * chart.jacobian();
            }
            let (r, h) = chart.geometry(q.view()).unwrap();
            let (_, g_cart, sigma) = Tethered::evaluate(r.view(), h);
            let gradient = chart.gradient(q.view(), g_cart.view(), sigma).unwrap();
            let enthalpy = |q: &Array1<f64>| {
                let (r, h) = chart.geometry(q.view()).unwrap();
                chart
                    .enthalpy(Tethered::evaluate(r.view(), h).0, q.view())
                    .unwrap()
            };
            let step = 1e-6;
            for k in 0..q.len() {
                let mut plus = q.clone();
                let mut minus = q.clone();
                plus[k] += step;
                minus[k] -= step;
                let fd = (enthalpy(&plus) - enthalpy(&minus)) / (2.0 * step);
                assert!(
                    (gradient[k] - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                    "mask {:?} component {k}: analytic {} finite difference {fd}",
                    mask.flags(),
                    gradient[k]
                );
            }
        }
    }

    /// [`Tethered`] with `offset` added to the diagonal of its stress.
    struct DiagonalOffset(f64);

    impl PointSurface for DiagonalOffset {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Tethered.eval(r)
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            Tethered.eval_in_cell(r, cell)
        }

        fn cauchy_stress(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<Option<[f64; 9]>, SaddleError> {
            let mut sigma = Tethered.cauchy_stress(r, cell)?.expect("analytic stress");
            for k in [0, 4, 8] {
                sigma[k] += self.0;
            }
            Ok(Some(sigma))
        }
    }

    #[test]
    fn held_diagonals_never_read_the_diagonal_stress() {
        let search = MinModeConfig::default().with_max_move(0.05);
        let cell = [[4.3, 0.0, 0.0], [0.35, 4.6, 0.0], [-0.25, 0.4, 5.0]];
        let atoms = array![0.6, 1.1, 1.4, 2.9, 2.6, 4.0];
        let mode = array![1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        let shears = CellMask::voigt([false, false, false, true, true, true]);
        let config = SolidDimerConfig::new(search).with_mask(shears);
        let mut exact = SolidDimer::new(config.clone(), atoms.clone(), cell, mode.clone()).unwrap();
        let mut offset = SolidDimer::new(config, atoms, cell, mode).unwrap();
        for _ in 0..12 {
            exact.step(&DiagonalOffset(0.0)).unwrap();
            offset.step(&DiagonalOffset(0.37)).unwrap();
            assert_eq!(exact.generalized(), offset.generalized());
            assert_eq!(exact.mode(), offset.mode());
        }
        let moved = exact.cell();
        for axis in 0..3 {
            assert_eq!(moved[axis][axis], cell[axis][axis]);
        }
        assert!((moved[1][0] - cell[1][0]).abs() > 1e-4, "{moved:?}");
    }

    /// [`Tethered`] with its stress passed through a boundary mistake.
    struct Misreported {
        factor: f64,
        swap: bool,
        turn: bool,
        calls: AtomicUsize,
    }

    impl Misreported {
        fn new(factor: f64, swap: bool) -> Self {
            Self {
                factor,
                swap,
                turn: false,
                calls: AtomicUsize::new(0),
            }
        }

        /// Report the stress with the x and y axes turned a quarter.
        fn rotated(mut self) -> Self {
            self.turn = true;
            self
        }
    }

    impl PointSurface for Misreported {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Tethered.eval(r)
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Tethered.eval_in_cell(r, cell)
        }

        fn cauchy_stress(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<Option<[f64; 9]>, SaddleError> {
            let mut sigma = Tethered.cauchy_stress(r, cell)?.expect("analytic stress");
            if self.swap {
                sigma.swap(1, 5);
                sigma.swap(3, 7);
            }
            if self.turn {
                let turn = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
                let turned = m3_mul(m3_mul(turn, m3_from_row9(sigma)), transpose(turn));
                sigma = m3_to_row9(turned);
            }
            Ok(Some(sigma.map(|v| self.factor * v)))
        }
    }

    fn check_message(surface: &Misreported) -> Option<String> {
        let cell = [[4.3, 0.0, 0.0], [0.35, 4.6, 0.0], [-0.25, 0.4, 5.0]];
        let atoms = array![0.6, 1.1, 1.4, 2.9, 2.6, 4.0];
        match check_cauchy_stress(surface, atoms.view(), cell, StressCheck::new()) {
            Ok(()) => None,
            Err(SaddleError::Surface(message)) => Some(message),
            Err(other) => panic!("unexpected {other}"),
        }
    }

    #[test]
    fn stress_check_names_a_flipped_sign_a_unit_and_a_permutation() {
        assert_eq!(check_message(&Misreported::new(1.0, false)), None);
        let flipped = check_message(&Misreported::new(-1.0, false)).expect("sign");
        assert!(
            flipped.contains("is -1.0000 times the derivative"),
            "{flipped}"
        );
        assert!(flipped.contains("positive in tension"), "{flipped}");
        let bar = check_message(&Misreported::new(1.6021765e6, false)).expect("bar");
        assert!(bar.contains("is 1.6022e6 times"), "{bar}");
        let lammps = check_message(&Misreported::new(-1.6021765e6, false)).expect("pressure");
        assert!(lammps.contains("is -1.6022e6 times"), "{lammps}");
        let order = check_message(&Misreported::new(1.0, true)).expect("order");
        assert!(order.contains("every diagonal entry agrees"), "{order}");
        let frame = check_message(&Misreported::new(1.0, false).rotated()).expect("frame");
        assert!(frame.contains("no single factor"), "{frame}");

        struct EnergyOnly(AtomicUsize);
        impl PointSurface for EnergyOnly {
            fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Tethered.eval(r)
            }
        }
        let quiet = EnergyOnly(AtomicUsize::new(0));
        let atoms = array![0.6, 1.1, 1.4, 2.9, 2.6, 4.0];
        check_cauchy_stress(
            &quiet,
            atoms.view(),
            diagonal(4.0, 4.0, 4.0),
            StressCheck::new(),
        )
        .unwrap();
        assert_eq!(quiet.0.load(Ordering::Relaxed), 0);
        assert!(matches!(
            check_cauchy_stress(
                &quiet,
                atoms.view(),
                diagonal(4.0, 4.0, 4.0),
                StressCheck::new().with_tolerance(-1.0, 0.0)
            ),
            Err(SaddleError::Invalid(_))
        ));
    }

    /// [`Tethered`] under a tension `p V`, with its box refreshed only
    /// when a diagonal entry of the cell changes, as a driver keyed on
    /// lx, ly and lz would.
    struct Extents {
        tension: f64,
        keyed: bool,
        held: Mutex<Option<[f64; 9]>>,
    }

    impl Extents {
        fn new(tension: f64, keyed: bool) -> Self {
            Self {
                tension,
                keyed,
                held: Mutex::new(None),
            }
        }

        fn evaluate(&self, r: ArrayView1<f64>, cell: &[f64; 9]) -> (f64, Array1<f64>, M3) {
            let mut held = self.held.lock().unwrap();
            let refresh =
                !self.keyed || held.is_none_or(|old| [0, 4, 8].iter().any(|&k| old[k] != cell[k]));
            if refresh {
                *held = Some(*cell);
            }
            let h = m3_from_row9(held.expect("refreshed"));
            let (energy, gradient, sigma) = Tethered::evaluate(r, h);
            let p = self.tension;
            (
                energy + p * m3_det(h).abs(),
                gradient,
                add(sigma, diagonal(p, p, p)),
            )
        }
    }

    impl PointSurface for Extents {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Tethered.eval(r)
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let (energy, gradient, _) = self.evaluate(r, cell);
            Ok((energy, gradient))
        }

        fn cauchy_stress(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<Option<[f64; 9]>, SaddleError> {
            Ok(Some(m3_to_row9(self.evaluate(r, cell).2)))
        }
    }

    #[test]
    fn stress_check_finds_a_box_that_misses_tilt_under_tension() {
        let cell = diagonal(4.3, 4.6, 5.0);
        let atoms = array![0.6, 1.1, 1.4, 2.9, 2.6, 4.0];
        let tension = 5.0;
        check_cauchy_stress(
            &Extents::new(tension, false),
            atoms.view(),
            cell,
            StressCheck::new(),
        )
        .unwrap();
        let keyed = Extents::new(tension, true);
        let message = match check_cauchy_stress(&keyed, atoms.view(), cell, StressCheck::new()) {
            Err(SaddleError::Surface(message)) => message,
            other => panic!("a box keyed on its extents passed: {other:?}"),
        };
        assert!(message.contains("every diagonal entry agrees"), "{message}");
        for axis in ["xx", "yy", "zz"] {
            assert!(
                !message.starts_with(&format!("cauchy_stress {axis}")),
                "{message}"
            );
        }

        // Each shear error is under one percent of the tension, so a
        // tolerance scaled by the largest entry would pass this box.
        let honest = Extents::new(tension, false)
            .cauchy_stress(atoms.view(), &m3_to_row9(cell))
            .unwrap()
            .unwrap();
        let derived =
            finite_difference_cauchy_stress(&Extents::new(tension, true), atoms.view(), cell, 1e-5)
                .unwrap();
        let worst = largest(&add(m3_from_row9(honest), scale(-1.0, derived)));
        assert!(worst > 1e-5 && worst < 0.01 * tension, "{worst}");
    }

    fn largest(a: &M3) -> f64 {
        a.iter().flatten().fold(0.0, |acc: f64, v| acc.max(v.abs()))
    }

    #[test]
    fn stress_check_stops_a_free_cell_before_its_first_step() {
        let search = MinModeConfig::default().with_max_move(0.05);
        let cell = [[4.3, 0.0, 0.0], [0.35, 4.6, 0.0], [-0.25, 0.4, 5.0]];
        let atoms = array![0.6, 1.1, 1.4, 2.9, 2.6, 4.0];
        let mode = array![1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        let held = CellMask::voigt([false, false, false, true, true, true]);
        let plain_config = SolidDimerConfig::new(search).with_mask(held);
        let config = plain_config.clone().with_stress_check(StressCheck::new());
        let flipped = Misreported::new(-1.0, false);
        let mut dimer = SolidDimer::new(config.clone(), atoms.clone(), cell, mode.clone()).unwrap();
        let start = dimer.generalized().to_owned();
        for _ in 0..2 {
            let refused = dimer.step(&flipped);
            assert!(
                matches!(refused, Err(SaddleError::Surface(_))),
                "{refused:?}"
            );
            assert_eq!(dimer.generalized(), start.view());
        }

        let honest = Misreported::new(1.0, false);
        let mut checked = SolidDimer::new(config, atoms.clone(), cell, mode.clone()).unwrap();
        let mut plain = SolidDimer::new(plain_config, atoms.clone(), cell, mode.clone()).unwrap();
        checked.step(&honest).unwrap();
        let first = honest.calls.swap(0, Ordering::Relaxed);
        let reference = Misreported::new(1.0, false);
        plain.step(&reference).unwrap();
        assert_eq!(first, reference.calls.swap(0, Ordering::Relaxed) + 18);
        checked.step(&honest).unwrap();
        plain.step(&reference).unwrap();
        assert_eq!(
            honest.calls.load(Ordering::Relaxed),
            reference.calls.load(Ordering::Relaxed)
        );
        assert_eq!(checked.generalized(), plain.generalized());

        let mut frozen = SolidDimer::new(
            SolidDimerConfig::frozen(MinModeConfig::default())
                .with_stress_check(StressCheck::new()),
            atoms,
            cell,
            mode,
        )
        .unwrap();
        frozen.step(&flipped).unwrap();
    }

    /// Quadratic saddle in x, wells in y and z, and a cell term on h_00.
    struct QuadraticCell;

    impl PointSurface for QuadraticCell {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.eval_in_cell(r, &[4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0])
        }

        fn eval_in_cell(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<(f64, Array1<f64>), SaddleError> {
            let energy = -0.5 * r[0] * r[0]
                + 2.0 * r[1] * r[1]
                + 2.0 * r[2] * r[2]
                + 0.5 * (cell[0] - 4.0) * (cell[0] - 4.0);
            Ok((energy, array![-r[0], 4.0 * r[1], 4.0 * r[2]]))
        }

        fn cauchy_stress(
            &self,
            r: ArrayView1<f64>,
            cell: &[f64; 9],
        ) -> Result<Option<[f64; 9]>, SaddleError> {
            let h = m3_from_row9(*cell);
            let volume = m3_det(h).abs();
            let g = [-r[0], 4.0 * r[1], 4.0 * r[2]];
            let dh = h[0][0] - 4.0;
            let mut sigma = [0.0; 9];
            for (p, &rp) in r.iter().take(3).enumerate() {
                for (q, &gq) in g.iter().enumerate() {
                    let mut deriv = gq * rp;
                    if q == 0 {
                        deriv += dh * h[0][p];
                    }
                    sigma[3 * p + q] = deriv / volume;
                }
            }
            Ok(Some(sigma))
        }
    }

    #[test]
    fn joint_curvature_matches_the_second_difference() {
        let search = MinModeConfig::default()
            .with_method(Method::lbfgs_with_memory(8))
            .with_force_tol(1e-9)
            .with_max_move(0.2)
            .with_dr(1e-5)
            .with_rotation_tol(1e-8)
            .with_max_rotations(12);
        let mut dimer = SolidDimer::new(
            SolidDimerConfig::new(search),
            array![0.25, 0.04, -0.03],
            diagonal(4.0, 4.0, 4.0),
            array![1.0, 0.2, 0.0],
        )
        .unwrap();
        let report = dimer.run(&QuadraticCell, 40).unwrap();
        assert_eq!(report.status, MinModeStatus::Converged);
        assert!(report.curvature < 0.0);
        for value in dimer.positions().iter() {
            assert!(value.abs() < 1e-6, "position {value}");
        }
        let q = dimer.generalized().to_owned();
        let mode = dimer.mode().to_owned();
        let step = 1e-5;
        let plus = &q + &(&mode * step);
        let minus = &q - &(&mode * step);
        let second = (enthalpy_quadratic(plus.view()) + enthalpy_quadratic(minus.view())
            - 2.0 * enthalpy_quadratic(q.view()))
            / (step * step);
        assert_abs_diff_eq!(dimer.curvature(), second, epsilon = 1e-4);
        assert_abs_diff_eq!(dimer.curvature(), -1.0, epsilon = 1e-3);
        let stress = dimer.stress().expect("stress at the saddle");
        let dipole = dimer.elastic_dipole().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(dipole[i][j], dimer.volume() * stress[i][j], epsilon = 1e-12);
            }
        }
    }

    fn enthalpy_quadratic(q: ArrayView1<f64>) -> f64 {
        let chart = JointChart::new(
            diagonal(4.0, 4.0, 4.0),
            1,
            CellMask::all(),
            [[0.0; 3]; 3],
            1.0,
        )
        .unwrap();
        let (r, h) = chart.geometry(q).unwrap();
        let (energy, _) = QuadraticCell
            .eval_in_cell(r.view(), &m3_to_row9(h))
            .unwrap();
        energy
    }

    #[test]
    fn orientation_matches_the_band_frame_and_rotates_the_mode() {
        let mut cell = [[3.0, 0.4, 0.2], [1.5, 4.0, -0.3], [0.2, 0.5, 5.0]];
        let mut positions = array![0.4, -0.2, 0.7, 1.0, 0.3, -0.1];
        let mut mode = array![0.2, 0.5, -0.1, -0.4, 0.3, 0.8];
        let mut band_cell = cell;
        let mut band_pos = positions.clone();
        orient_lower_triangular(&mut band_cell, &mut band_pos).unwrap();
        orient_frame(
            &mut cell,
            &mut positions,
            mode.as_slice_mut().expect("mode buffer"),
        )
        .unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(cell[i][j], band_cell[i][j], epsilon = 1e-12);
            }
        }
        for (left, right) in positions.iter().zip(band_pos.iter()) {
            assert_abs_diff_eq!(left, right, epsilon = 1e-12);
        }
        assert!(cell[0][1].abs() < 1e-12);
        let before = array![0.2, 0.5, -0.1, -0.4, 0.3, 0.8];
        assert_abs_diff_eq!(mode.dot(&mode), before.dot(&before), epsilon = 1e-12);
    }

    /// `E = -x² - y² + z²` is index 2 at the origin. `E = -x² + y² + z²` is index 1.
    struct IndexSurface {
        double: bool,
    }

    impl PointSurface for IndexSurface {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let (x, y, z) = (r[0], r[1], r[2]);
            let y_sign = if self.double { -1.0 } else { 1.0 };
            let energy = -x * x + y_sign * y * y + z * z;
            Ok((energy, array![-2.0 * x, 2.0 * y_sign * y, 2.0 * z]))
        }
    }

    fn placed(escapes: usize) -> SolidDimer {
        let search = MinModeConfig::default()
            .with_force_tol(1e-8)
            .with_dr(1e-4)
            .with_rotation_tol(1e-8)
            .with_max_rotations(8)
            .with_max_move(0.05);
        SolidDimer::new(
            SolidDimerConfig::frozen(search).with_index_check(
                IndexCheck::first_order()
                    .with_escapes(escapes)
                    .with_escape(0.05),
            ),
            array![0.0, 0.0, 0.0],
            diagonal(5.0, 5.0, 5.0),
            array![1.0, 0.2, 0.0],
        )
        .unwrap()
    }

    #[test]
    fn index_check_rejects_a_double_index_point_and_accepts_a_saddle() {
        let double = IndexSurface { double: true };
        let saddle = IndexSurface { double: false };
        let origin = array![0.0, 0.0, 0.0];
        let rejected = index_at(&double, origin.view(), IndexCheck::first_order()).unwrap();
        let accepted = index_at(&saddle, origin.view(), IndexCheck::first_order()).unwrap();
        assert_eq!(rejected.negative, 2, "{:?}", rejected.values);
        assert!(!rejected.is_first_order());
        assert_eq!(accepted.negative, 1, "{:?}", accepted.values);
        assert!(accepted.is_first_order());
        assert!(rejected.values[0] < -1.5 && rejected.values[1] < -1.5);
        assert!(accepted.values[0] < -1.5 && accepted.values[1] > 1.5);

        let mut stayed = placed(0);
        let report = stayed.step(&double).unwrap();
        assert_eq!(report.status, MinModeStatus::Converged);
        assert!(report.rejected);
        assert_eq!(report.negative_modes, Some(2));
        assert!(stayed.positions().iter().all(|value| value.abs() < 1e-8));

        let mut moved = placed(4);
        let left = moved.step(&double).unwrap();
        assert_eq!(left.status, MinModeStatus::Running);
        assert!(!left.rejected);
        assert!(moved.positions().dot(&moved.positions()) > 1e-6);

        let mut kept = placed(0);
        let ok = kept.run(&saddle, 4).unwrap();
        assert_eq!(ok.status, MinModeStatus::Converged);
        assert!(!ok.rejected);
        assert_eq!(ok.negative_modes, Some(1));
    }

    const VINEYARD_FORCE: f64 = 1.0e-6;

    #[test]
    fn vineyard_pair_reports_the_invalid_stationary_point() {
        let check = IndexCheck::first_order();
        let double = IndexSurface { double: true };
        let minimum = array![1.0, 0.0, 0.0];
        let saddle = array![0.0, 0.0, 0.0];
        let error = certify_vineyard_pair(
            &Well,
            minimum.view(),
            &double,
            saddle.view(),
            check,
            VINEYARD_FORCE,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            VineyardIndexError::Saddle { negative: 2, .. }
        ));
    }

    #[test]
    fn vineyard_pair_accepts_a_minimum_and_a_first_order_saddle() {
        let single = IndexSurface { double: false };
        let minimum = array![1.0, 0.0, 0.0];
        let saddle = array![0.0, 0.0, 0.0];
        let report = certify_vineyard_pair(
            &Well,
            minimum.view(),
            &single,
            saddle.view(),
            IndexCheck::first_order(),
            VINEYARD_FORCE,
        )
        .unwrap();
        assert_eq!(report.minimum.negative, 0);
        assert!(
            report.minimum.values[0] > 3.9,
            "{:?}",
            report.minimum.values
        );
        assert_eq!(report.saddle.negative, 1);
        assert!(report.saddle.values[0] < -1.9 && report.saddle.values[1] > 1.9);
    }

    #[test]
    fn vineyard_pair_refuses_a_minimum_offered_as_the_saddle_and_the_reverse() {
        let single = IndexSurface { double: false };
        let basin = array![1.0, 0.0, 0.0];
        let top = array![0.0, 0.0, 0.0];
        let check = IndexCheck::first_order();
        let as_saddle = certify_vineyard_pair(
            &Well,
            basin.view(),
            &Well,
            basin.view(),
            check,
            VINEYARD_FORCE,
        )
        .unwrap_err();
        assert!(matches!(
            as_saddle,
            VineyardIndexError::Saddle { negative: 0, .. }
        ));
        let as_minimum = certify_vineyard_pair(
            &single,
            top.view(),
            &single,
            top.view(),
            check,
            VINEYARD_FORCE,
        )
        .unwrap_err();
        assert!(matches!(
            as_minimum,
            VineyardIndexError::Minimum { negative: 1, .. }
        ));
    }

    #[test]
    fn vineyard_pair_refuses_points_that_are_not_stationary() {
        let single = IndexSurface { double: false };
        let check = IndexCheck::first_order();
        let basin = array![1.0, 0.0, 0.0];
        let top = array![0.0, 0.0, 0.0];

        // On the slope of the well the curvature is positive, so the index
        // alone would call this a minimum.
        let slope = array![1.2, 0.0, 0.0];
        let report = index_at(&Well, slope.view(), check).unwrap();
        assert_eq!(report.negative, 0);
        let error = certify_vineyard_pair(
            &Well,
            slope.view(),
            &single,
            top.view(),
            check,
            VINEYARD_FORCE,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            VineyardIndexError::MinimumForce { max_force, .. } if max_force > 2.0
        ));

        // Off the ridge the surface still has one negative mode.
        let off = array![0.3, 0.0, 0.0];
        assert_eq!(index_at(&single, off.view(), check).unwrap().negative, 1);
        let error = certify_vineyard_pair(
            &Well,
            basin.view(),
            &single,
            off.view(),
            check,
            VINEYARD_FORCE,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            VineyardIndexError::SaddleForce { max_force, .. } if (max_force - 0.6).abs() < 1e-12
        ));
    }

    /// `E = sum(c_i x_i^2) / 2` with the given curvatures, counting calls.
    struct Quadratic {
        curvature: [f64; 3],
        evals: AtomicUsize,
    }

    impl Quadratic {
        fn new(curvature: [f64; 3]) -> Self {
            Self {
                curvature,
                evals: AtomicUsize::new(0),
            }
        }
    }

    impl PointSurface for Quadratic {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            let gradient = Array1::from_iter((0..3).map(|i| self.curvature[i] * r[i]));
            Ok((0.5 * r.dot(&gradient), gradient))
        }
    }

    #[test]
    fn vineyard_pair_refuses_index_two_points_and_maxima() {
        let minimum = Quadratic::new([1.0, 2.0, 3.0]);
        let origin = array![0.0, 0.0, 0.0];
        let check = IndexCheck::first_order().with_lowest(2);
        let index_one = Quadratic::new([-3.0, 1.5, 4.0]);
        let report = certify_vineyard_pair(
            &minimum,
            origin.view(),
            &index_one,
            origin.view(),
            check,
            VINEYARD_FORCE,
        )
        .unwrap();
        assert_eq!(report.saddle.negative, 1);
        assert_eq!(report.saddle.values.len(), 2);
        assert!(report.saddle.values[1] > 1.0, "{:?}", report.saddle.values);

        let index_two = Quadratic::new([-3.0, -1.5, 4.0]);
        let maximum = Quadratic::new([-3.0, -1.5, -1.0]);
        for (name, surface) in [("index two", &index_two), ("maximum", &maximum)] {
            for lowest in [2, 3, 8] {
                let error = certify_vineyard_pair(
                    &minimum,
                    origin.view(),
                    surface,
                    origin.view(),
                    check.with_lowest(lowest),
                    VINEYARD_FORCE,
                )
                .unwrap_err();
                assert!(
                    matches!(error, VineyardIndexError::Saddle { negative, .. } if negative >= 2),
                    "{name} with {lowest} eigenvalues: {error:?}"
                );
            }
        }
    }

    #[test]
    fn vineyard_pair_refuses_a_single_resolved_eigenvalue() {
        // One resolved eigenvalue cannot tell index one from index two, so
        // the call is refused whatever the points are, and before any
        // surface is evaluated.
        let minimum = Quadratic::new([1.0, 2.0, 3.0]);
        let index_two = Quadratic::new([-3.0, -1.5, 4.0]);
        let origin = array![0.0, 0.0, 0.0];
        for lowest in [0, 1] {
            let error = certify_vineyard_pair(
                &minimum,
                origin.view(),
                &index_two,
                origin.view(),
                IndexCheck::first_order().with_lowest(lowest),
                VINEYARD_FORCE,
            )
            .unwrap_err();
            assert!(
                matches!(
                    error,
                    VineyardIndexError::Evaluation(SaddleError::Invalid(_))
                ),
                "{lowest}: {error:?}"
            );
        }
        assert_eq!(minimum.evals.load(Ordering::Relaxed), 0);
        assert_eq!(index_two.evals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn vineyard_pair_validates_points_and_check_before_evaluating() {
        let minimum = Quadratic::new([1.0, 2.0, 3.0]);
        let saddle = Quadratic::new([-3.0, 1.5, 4.0]);
        let origin = array![0.0, 0.0, 0.0];
        let check = IndexCheck::first_order();
        let mut bad_points = vec![Array1::zeros(0)];
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            bad_points.push(array![0.0, value, 0.0]);
        }
        for bad in &bad_points {
            for (first, second) in [(bad, &origin), (&origin, bad)] {
                let error = certify_vineyard_pair(
                    &minimum,
                    first.view(),
                    &saddle,
                    second.view(),
                    check,
                    VINEYARD_FORCE,
                )
                .unwrap_err();
                assert!(
                    matches!(
                        error,
                        VineyardIndexError::Evaluation(SaddleError::Invalid(_))
                    ),
                    "{bad:?}: {error:?}"
                );
            }
        }
        let bad_checks = [
            check.with_step(0.0),
            check.with_step(f64::NAN),
            check.with_negative(f64::NAN),
            check.with_negative(f64::NEG_INFINITY),
            check.with_escape(f64::NAN),
            check.with_escape(-1.0),
        ];
        for bad in bad_checks {
            let error = certify_vineyard_pair(
                &minimum,
                origin.view(),
                &saddle,
                origin.view(),
                bad,
                VINEYARD_FORCE,
            )
            .unwrap_err();
            assert!(
                matches!(
                    error,
                    VineyardIndexError::Evaluation(SaddleError::Invalid(_))
                ),
                "{bad:?}: {error:?}"
            );
        }
        assert_eq!(minimum.evals.load(Ordering::Relaxed), 0);
        assert_eq!(saddle.evals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn vineyard_pair_needs_a_positive_force_tolerance() {
        let single = IndexSurface { double: false };
        let basin = array![1.0, 0.0, 0.0];
        let top = array![0.0, 0.0, 0.0];
        for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = certify_vineyard_pair(
                &Well,
                basin.view(),
                &single,
                top.view(),
                IndexCheck::first_order(),
                tolerance,
            )
            .unwrap_err();
            assert!(matches!(
                error,
                VineyardIndexError::Evaluation(SaddleError::Invalid(_))
            ));
        }
    }

    #[test]
    fn vineyard_force_ignores_the_excluded_translation() {
        // A uniform force on both atoms is a rigid translation. It is not
        // a residual force on the projected surface.
        struct Pushed;
        impl PointSurface for Pushed {
            fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                let (energy, mut gradient) = Translated {
                    negative_relative: false,
                }
                .eval(r)?;
                for atom in 0..2 {
                    gradient[3 * atom] += 0.5;
                }
                Ok((energy, gradient))
            }

            fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
                Translated {
                    negative_relative: false,
                }
                .excluded_modes(x)
            }
        }
        let origin = Array1::zeros(6);
        assert!(projected_max_force(&Pushed, origin.view()).unwrap() < 1e-12);
    }

    #[test]
    fn frozen_first_order_leaves_a_double_index_point() {
        let search = MinModeConfig::default()
            .with_force_tol(1e-8)
            .with_dr(1e-4)
            .with_rotation_tol(1e-8)
            .with_max_rotations(8)
            .with_max_move(0.05);
        let mut dimer = SolidDimer::new(
            SolidDimerConfig::frozen_first_order(search),
            array![0.0, 0.0, 0.0],
            diagonal(5.0, 5.0, 5.0),
            array![1.0, 0.2, 0.0],
        )
        .unwrap();
        let report = dimer.step(&IndexSurface { double: true }).unwrap();
        assert_eq!(report.status, MinModeStatus::Running);
        assert!(!report.rejected);
        assert!(dimer.positions().dot(&dimer.positions()) > 1e-6);
    }

    /// A negative eigenvalue along a rigid translation is not an index.
    struct Translated {
        negative_relative: bool,
    }

    impl PointSurface for Translated {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let s2 = std::f64::consts::SQRT_2;
            let cx = (r[0] + r[3]) / s2;
            let ux = (r[0] - r[3]) / s2;
            let uy = (r[1] - r[4]) / s2;
            let sign = if self.negative_relative { -1.0 } else { 1.0 };
            let energy = sign * 0.5 * ux * ux - 0.5 * cx * cx + 0.5 * uy * uy;
            let d_cx = -cx;
            let d_ux = sign * ux;
            let d_uy = uy;
            let mut g = Array1::zeros(6);
            g[0] = (d_cx + d_ux) / s2;
            g[3] = (d_cx - d_ux) / s2;
            g[1] = d_uy / s2;
            g[4] = -d_uy / s2;
            Ok((energy, g))
        }

        fn excluded_modes(&self, x: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
            let mut modes = Array2::zeros((3, x.len()));
            for atom in 0..2 {
                for axis in 0..3 {
                    modes[(axis, 3 * atom + axis)] = 1.0;
                }
            }
            Ok(modes)
        }
    }

    #[test]
    fn index_check_does_not_count_a_rigid_translation() {
        let origin = Array1::zeros(6);
        let raw = Translated {
            negative_relative: false,
        };
        let projected = index_at(&raw, origin.view(), IndexCheck::first_order()).unwrap();
        assert_eq!(
            projected.negative, 0,
            "translation removed: {:?}",
            projected.values
        );
        struct Unprojected;
        impl PointSurface for Unprojected {
            fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                Translated {
                    negative_relative: false,
                }
                .eval(r)
            }
        }
        let bare = index_at(&Unprojected, origin.view(), IndexCheck::first_order()).unwrap();
        assert_eq!(bare.negative, 1, "raw translation: {:?}", bare.values);

        let saddle = Translated {
            negative_relative: true,
        };
        let one = index_at(&saddle, origin.view(), IndexCheck::first_order()).unwrap();
        assert_eq!(one.negative, 1, "{:?}", one.values);
        assert!(one.is_first_order());
    }

    #[test]
    fn index_check_accepts_the_quadratic_cell_saddle() {
        let search = MinModeConfig::default()
            .with_method(Method::lbfgs_with_memory(8))
            .with_force_tol(1e-9)
            .with_max_move(0.2)
            .with_dr(1e-5)
            .with_rotation_tol(1e-8)
            .with_max_rotations(12);
        let mut dimer = SolidDimer::new(
            SolidDimerConfig::new(search).with_index_check(IndexCheck::first_order()),
            array![0.25, 0.04, -0.03],
            diagonal(4.0, 4.0, 4.0),
            array![1.0, 0.2, 0.0],
        )
        .unwrap();
        let report = dimer.run(&QuadraticCell, 40).unwrap();
        assert_eq!(report.status, MinModeStatus::Converged);
        assert!(!report.rejected, "{:?}", report.negative_modes);
        assert_eq!(report.negative_modes, Some(1));
        assert!(report.curvature < 0.0);
        for value in dimer.positions().iter() {
            assert!(value.abs() < 1e-6, "position {value}");
        }
    }
}
