//! C entry points for IRC, Sella, constraints and potential-energy charts.

use super::stencil::{clear_last_error, fail};
use super::*;
use crate::constraints::Constraints;
use crate::irc::{IrcConfig, IrcDirection, IrcKind, IrcSession};
use crate::mic::Cell;
use crate::pes::CartesianPes;
use crate::pes_internal::InternalPes;
use crate::samd::{SamdConfig, SamdSession};
use crate::sella_min::{SellaMinConfig, SellaMinSession};
use crate::sella_saddle::{SellaSaddleConfig, SellaSaddleSession};
use rgmin::Manifold;

fn force_gate_of(v: i32) -> Option<crate::ForceGate> {
    crate::ForceGate::try_from_abi(v)
}

/// The C value when it is positive, else the Rust default.
fn positive_or(value: f64, default: f64) -> f64 {
    if value > 0.0 { value } else { default }
}

fn atom_index(value: i64) -> Option<usize> {
    usize::try_from(value).ok()
}

fn sella_min_config(cfg: &RgsaddleSellaMinConfig, force_gate: crate::ForceGate) -> SellaMinConfig {
    let defaults = SellaMinConfig::default();
    SellaMinConfig::default()
        .with_delta(positive_or(cfg.delta, defaults.delta))
        .with_force_tol(positive_or(cfg.force_tol, defaults.force_tol))
        .with_force_gate(force_gate)
}

fn sella_saddle_config(
    cfg: &RgsaddleSellaSaddleConfig,
    force_gate: crate::ForceGate,
) -> SellaSaddleConfig {
    let defaults = SellaSaddleConfig::default();
    let order = if cfg.order > 0 {
        cfg.order as usize
    } else {
        defaults.order
    };
    SellaSaddleConfig::default()
        .with_delta(positive_or(cfg.delta, defaults.delta))
        .with_force_tol(positive_or(cfg.force_tol, defaults.force_tol))
        .with_order(order)
        .with_force_gate(force_gate)
}

#[repr(C)]
/// The RgsaddleIrcConfig.
pub struct RgsaddleIrcConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// The dx.
    pub dx: f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// Which norm of the force is compared with the tolerance.
    pub force_gate: i32,
    /// Largest per-atom displacement, in the host's length unit.
    pub max_move: f64,
    /// The max inner.
    pub max_inner: i64,
    /// Which estimator produces the lowest mode.
    pub kind: i32,
    /// The direction.
    pub direction: i32,
    /// Mass-weighted kick length. Read when `version.minor >= 74`. `<= 0` means `dx`.
    pub kick: f64,
    /// Adaptive Morokuma upper bound. Read when `version.minor >= 74`. `<= 0` means `dx`.
    pub max_step: f64,
    /// Adaptive Morokuma lower bound. Read when `version.minor >= 74`. `<= 0` means `dx`.
    pub min_step: f64,
    /// Lanczos finite-difference step for `rgsaddle_irc_create_from_surface`.
    /// Read when `version.minor >= 74`. `<= 0` keeps the default `1e-3`.
    pub dr: f64,
    /// Lanczos Krylov dimension for `rgsaddle_irc_create_from_surface`.
    /// Read when `version.minor >= 74`. `<= 0` keeps the default 12.
    pub krylov_dim: i64,
    /// `EigensolverKind` ordinal for `rgsaddle_irc_create_from_surface`.
    /// Read when `version.minor >= 74`. `0` is Lanczos. An unknown ordinal
    /// makes create return NULL.
    pub eigen_kind: i32,
}

/// IRC lengths, the mass-weighted gate and the Lanczos controls arrived
/// together. A caller that stamps an older minor keeps the prefix layout.
const IRC_CONTROLS_MINOR: u32 = 74;

fn irc_config_from(
    cfg: &RgsaddleIrcConfig,
    force_gate: crate::ForceGate,
    kind: IrcKind,
) -> Option<IrcConfig> {
    let mut irc = IrcConfig::default()
        .with_dx(cfg.dx)
        .with_force_tol(cfg.force_tol)
        .with_force_gate(force_gate)
        .with_max_inner(cfg.max_inner.max(1) as usize)
        .with_kind(kind);
    if cfg.version.minor < IRC_CONTROLS_MINOR {
        return Some(irc);
    }
    irc = irc
        .with_kick(cfg.kick)
        .with_max_step(cfg.max_step)
        .with_min_step(cfg.min_step)
        .with_adaptive(cfg.flags & super::RGSADDLE_IRC_ADAPTIVE != 0);
    if cfg.dr > 0.0 {
        irc = irc.with_dr(cfg.dr);
    }
    if cfg.krylov_dim > 0 {
        irc = irc.with_krylov_dim(usize::try_from(cfg.krylov_dim).ok()?);
    }
    let ordinal = u8::try_from(cfg.eigen_kind).ok()?;
    let eigen = rgmin::EigensolverKind::from_ordinal(ordinal)?;
    Some(irc.with_eigen_kind(eigen))
}

#[repr(C)]
/// The RgsaddleSellaMinConfig.
pub struct RgsaddleSellaMinConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// Trust radius, in the host's length unit.
    pub delta: f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// Which norm of the force is compared with the tolerance.
    pub force_gate: i32,
}

#[repr(C)]
/// The RgsaddleSellaSaddleConfig.
pub struct RgsaddleSellaSaddleConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// Trust radius, in the host's length unit.
    pub delta: f64,
    /// The search stops when the largest absolute force component falls under this value, in the host's force units.
    pub force_tol: f64,
    /// Which norm of the force is compared with the tolerance.
    pub force_gate: i32,
    /// Number of modes the step maximizes. One is a first-order saddle.
    pub order: i64,
}

#[repr(C)]
/// The RgsaddleConstraintsConfig.
pub struct RgsaddleConstraintsConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
}

/// The RgsaddleIrc.
pub struct RgsaddleIrc {
    session: IrcSession,
    n_atoms: i64,
}

/// The RgsaddleSellaMin.
pub struct RgsaddleSellaMin {
    session: SellaMinSession,
    n_atoms: i64,
}

/// The RgsaddleSellaSaddle.
pub struct RgsaddleSellaSaddle {
    pub(super) session: SellaSaddleSession,
    pub(super) n_atoms: i64,
    pub(super) hvp: Option<StoredHvp<RgsaddleMinmodeHvpFn>>,
}

#[repr(C)]
/// Configuration for automatic redundant internal coordinates (ABI minor 86).
pub struct RgsaddleTopologyConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. Must be zero in ABI minor 86.
    pub flags: u64,
    /// Covalent-radius bond cutoff multiplier (`sigma`).
    pub bond_scale: f64,
    /// Multiplier applied to `bond_scale` on each fragment-welding round.
    pub weld_growth: f64,
    /// Near-linear bend angle tolerance in radians.
    pub linear_tol: f64,
    /// Near-planar three-neighbour umbrella tolerance in radians.
    pub planar_tol: f64,
    /// Distance of a dummy atom from its vertex in the host's length unit.
    pub dummy_distance: f64,
    /// Wilson singular-value cutoff.
    pub sv_tol: f64,
    /// Back-transformation Cartesian convergence threshold.
    pub back_transform_tol: f64,
    /// Maximum fragment-welding rounds.
    pub max_weld_rounds: i64,
    /// Maximum Newton iterations per back-transformation.
    pub back_transform_iterations: i64,
    /// Nonzero (1) requires full rigid-quotient rank; 0 allows incomplete charts.
    pub require_complete: i32,
    /// Reserved padding; must be zero.
    pub reserved: i32,
}

/// The RgsaddleConstraints.
pub struct RgsaddleConstraints {
    cons: Constraints,
    n_atoms: i64,
}

/// The RgsaddleInternalPes.
pub struct RgsaddleInternalPes {
    pes: InternalPes,
    n_atoms: i64,
}

/// The RgsaddlePes.
pub struct RgsaddlePes {
    pes: CartesianPes,
    n_atoms: i64,
}

#[repr(C)]
/// The RgsaddleSamdConfig.
pub struct RgsaddleSamdConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. The header names each bit.
    pub flags: u64,
    /// The dt.
    pub dt: f64,
    /// The tau.
    pub tau: f64,
    /// The t0.
    pub t0: f64,
    /// The tf.
    pub tf: f64,
    /// The ngen.
    pub ngen: i64,
    /// The exponential.
    pub exponential: i32,
}

/// The RgsaddleSamd.
pub struct RgsaddleSamd {
    session: SamdSession,
    n_atoms: i64,
}

/// C type is `rgsaddle_force_gate_t`. Unknown discriminants return NULL.
#[unsafe(no_mangle)]
pub extern "C" fn rgsaddle_force_gate_name(gate: i32) -> *const c_char {
    match crate::ForceGate::try_from_abi(gate) {
        Some(g) => match g {
            crate::ForceGate::L2Norm => c"L2".as_ptr(),
            crate::ForceGate::LinfNorm => c"LINF".as_ptr(),
            crate::ForceGate::MaxForceOnAtom => c"MAX_ATOM".as_ptr(),
            crate::ForceGate::MassWeightedL2 => c"MW_L2".as_ptr(),
        },
        None => std::ptr::null(),
    }
}

/// Energy-weighted spring constants for a band with `n_images` images,
/// endpoints included, written to `out_ks` (`n_images - 1` values) for
/// `rgsaddle_band_config_t.spring_ks`. `reference` is 0 for the higher
/// endpoint energy as `E_ref` and 1 for the lower one.
///
/// # Safety
/// `energies` holds `n_images` doubles and `out_ks` has room for
/// `n_images - 1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_energy_weighted_spring_ks(
    energies: *const f64,
    n_images: i64,
    k_min: f64,
    k_max: f64,
    reference: i32,
    out_ks: *mut f64,
) -> i32 {
    if energies.is_null() || out_ks.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Ok(n) = usize::try_from(n_images) else {
        return RGSADDLE_SHAPE;
    };
    if n < 2 {
        return RGSADDLE_SHAPE;
    }
    if !(k_min.is_finite() && k_max.is_finite() && 0.0 < k_min && k_min <= k_max) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let reference = match reference {
        0 => crate::spring::EnergyReference::HigherEndpoint,
        1 => crate::spring::EnergyReference::LowerEndpoint,
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    let e = unsafe { std::slice::from_raw_parts(energies, n) };
    let ks = crate::spring::energy_weighted_constants_from(
        ndarray::ArrayView1::from(e),
        k_min,
        k_max,
        reference,
    );
    unsafe { std::slice::from_raw_parts_mut(out_ks, n - 1) }.copy_from_slice(&ks);
    RGSADDLE_OK
}

/// Energy-weighted spring constants with `E_ref` taken from `reactant`
/// and `product`. The highest image and each segment's higher image
/// still come from `energies`, the end images included. A non-finite
/// reactant or product is [`RGSADDLE_NON_FINITE`]. The other failures
/// match [`rgsaddle_energy_weighted_spring_ks`].
///
/// # Safety
/// `energies` holds `n_images` doubles and `out_ks` has room for
/// `n_images - 1`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_energy_weighted_spring_ks_ends(
    energies: *const f64,
    n_images: i64,
    k_min: f64,
    k_max: f64,
    reference: i32,
    reactant: f64,
    product: f64,
    out_ks: *mut f64,
) -> i32 {
    if energies.is_null() || out_ks.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Ok(n) = usize::try_from(n_images) else {
        return RGSADDLE_SHAPE;
    };
    if n < 2 {
        return RGSADDLE_SHAPE;
    }
    if !(k_min.is_finite() && k_max.is_finite() && 0.0 < k_min && k_min <= k_max) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let reference = match reference {
        0 => crate::spring::EnergyReference::HigherEndpoint,
        1 => crate::spring::EnergyReference::LowerEndpoint,
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    if !(reactant.is_finite() && product.is_finite()) {
        return RGSADDLE_NON_FINITE;
    }
    let e = unsafe { std::slice::from_raw_parts(energies, n) };
    let ks = crate::spring::energy_weighted_constants_from_ends(
        ndarray::ArrayView1::from(e),
        k_min,
        k_max,
        reference,
        crate::spring::EnergyEnds::at_path(reactant, product),
    );
    unsafe { std::slice::from_raw_parts_mut(out_ks, n - 1) }.copy_from_slice(&ks);
    RGSADDLE_OK
}

/// # Safety
/// Session is live; a null configuration disables the basin constraint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_kappa(
    session: *mut RgsaddleMinMode,
    config: *const crate::capi_kappa::RgsaddleKappaConfig,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let cfg = if config.is_null() {
        None
    } else {
        let c = unsafe { &*config };
        if c.version.major != RGSADDLE_ABI_MAJOR {
            return RGSADDLE_ABI_MISMATCH;
        }
        if c.max_iterations < 0 || c.krylov_dimension < 0 || !(0..=255).contains(&c.eigen_kind) {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let Some(kind) = rgmin::EigensolverKind::from_ordinal(c.eigen_kind as u8) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        Some(
            crate::kappa::KappaDimerConfig::default()
                .with_beta(c.beta)
                .with_eigen(
                    rgmin::EigenParams::default()
                        .with_kind(kind)
                        .with_nev(1)
                        .with_krylov(c.krylov_dimension as usize)
                        .with_max_iter(c.max_iterations as usize)
                        .with_tol(c.tolerance),
                ),
        )
    };
    match unsafe { &mut *session }.session.set_kappa(cfg) {
        Ok(()) => RGSADDLE_OK,
        Err(_) => RGSADDLE_INVALID_PARAMETER,
    }
}

/// `rgsaddle_irc_kind_t`. Before ABI minor 35 every kind but Morokuma ran
/// the sphere about the last point, now `RGSADDLE_IRC_SELLA_SPHERE`.
/// Minor 34 is the curvature probe and does not change this.
fn irc_kind_of(cfg: &RgsaddleIrcConfig) -> Option<IrcKind> {
    match (cfg.kind, cfg.version.minor >= 35) {
        (1, _) => Some(IrcKind::Morokuma),
        (_, false) | (2, true) => Some(IrcKind::SellaSphere),
        (0, true) => Some(IrcKind::Gs2),
        _ => None,
    }
}

struct IrcInputs {
    config: IrcConfig,
    saddle: Array1<f64>,
    masses: Array1<f64>,
    launch: Array1<f64>,
    direction: IrcDirection,
}

/// # Safety
/// `saddle` and `launch` are 3N or NULL, `masses` is N or NULL.
unsafe fn irc_inputs(
    config: *const RgsaddleIrcConfig,
    n_atoms: i64,
    saddle: *const f64,
    masses: *const f64,
    launch: *const f64,
) -> Result<IrcInputs, SaddleError> {
    if config.is_null() || saddle.is_null() || masses.is_null() || launch.is_null() {
        return Err(SaddleError::Invalid("an IRC argument is NULL".into()));
    }
    // Before the config is read: a bad count refuses the call by itself.
    if n_atoms < 1 {
        return Err(SaddleError::Shape("an IRC needs an atom".into()));
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return Err(SaddleError::Invalid(format!(
            "the IRC config has ABI major {}, not {RGSADDLE_ABI_MAJOR}",
            cfg.version.major
        )));
    }
    let (Some(dof), Some(n_mass)) = (f64_len(&[3, n_atoms]), f64_len(&[n_atoms])) else {
        return Err(SaddleError::Shape(format!("{n_atoms} atoms")));
    };
    let force_gate = force_gate_of(cfg.force_gate)
        .ok_or_else(|| SaddleError::Invalid(format!("unknown force gate {}", cfg.force_gate)))?;
    let kind = irc_kind_of(cfg)
        .ok_or_else(|| SaddleError::Invalid(format!("unknown IRC kind {}", cfg.kind)))?;
    let config = irc_config_from(cfg, force_gate, kind).ok_or_else(|| {
        SaddleError::Invalid(format!("unknown IRC eigensolver {}", cfg.eigen_kind))
    })?;
    let row = |data, len| Array1::from(unsafe { slice::from_raw_parts(data, len) }.to_vec());
    Ok(IrcInputs {
        config,
        saddle: row(saddle, dof),
        masses: row(masses, n_mass),
        launch: row(launch, dof),
        direction: if cfg.direction == 1 {
            IrcDirection::Reverse
        } else {
            IrcDirection::Forward
        },
    })
}

fn irc_handle(built: Result<IrcSession, SaddleError>, n_atoms: i64) -> *mut RgsaddleIrc {
    match built {
        Ok(session) => Box::into_raw(Box::new(RgsaddleIrc { session, n_atoms })),
        Err(err) => {
            fail(&err);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `saddle` and `mode` are 3N, `masses` is N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_create(
    config: *const RgsaddleIrcConfig,
    n_atoms: i64,
    saddle: *const f64,
    masses: *const f64,
    mode: *const f64,
) -> *mut RgsaddleIrc {
    clear_last_error();
    let built = unsafe { irc_inputs(config, n_atoms, saddle, masses, mode) }
        .and_then(|i| IrcSession::new(i.config, i.saddle, i.masses, i.launch, i.direction));
    irc_handle(built, n_atoms)
}

/// # Safety
/// `seed` is 3N. `surface` is called during the Lanczos kick.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_create_from_surface(
    config: *const RgsaddleIrcConfig,
    n_atoms: i64,
    saddle: *const f64,
    masses: *const f64,
    seed: *const f64,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
) -> *mut RgsaddleIrc {
    clear_last_error();
    let built = unsafe { irc_inputs(config, n_atoms, saddle, masses, seed) }.and_then(|i| {
        let f = surface.ok_or_else(|| SaddleError::Invalid("the IRC surface is NULL".into()))?;
        let cs = CSurface::point(f, user, n_atoms);
        IrcSession::from_surface(i.config, i.saddle, i.masses, i.launch, i.direction, &cs)
    });
    irc_handle(built, n_atoms)
}

fn irc_report(report: &crate::irc::IrcReport, evaluations: i32) -> RgsaddleReport {
    RgsaddleReport {
        version: RgsaddleVersion {
            major: RGSADDLE_ABI_MAJOR,
            minor: RGSADDLE_ABI_MINOR,
        },
        flags: 0,
        status: i32::from(report.at_minimum),
        evaluations,
        max_force: report.max_force,
        ci_index: -1,
        iteration: report.inner_steps as i64,
        curvature: report.arc,
        rotations: 0,
    }
}

/// One synchronous visit to a committed IRC geometry and its energy.
pub type RgsaddleIrcSampleFn =
    extern "C" fn(*mut c_void, i64, *const f64, f64, *const RgsaddleReport) -> i32;

/// Trace at most `max_steps` outer steps with one fixed surface.
///
/// # Safety
/// The session must be live and exclusively borrowed. The callbacks may only
/// borrow their buffers during the call and must not reenter the session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_trace(
    session: *mut RgsaddleIrc,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    max_steps: i64,
    visit: Option<RgsaddleIrcSampleFn>,
    visit_user: *mut c_void,
) -> i32 {
    clear_last_error();
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let (Some(sample), Ok(limit)) = (visit, usize::try_from(max_steps)) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if limit == 0 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &mut *session };
    let n_atoms = session.n_atoms;
    let cs = CSurface::point(f, user, n_atoms);
    let mut previous = 0;
    match session.session.trace(&cs, limit, |x, report| {
        let total = cs.evaluation_rows_checked().ok_or_else(|| {
            SaddleError::Shape("IRC surface count exceeds the report range".into())
        })?;
        let out = irc_report(report, total - previous);
        previous = total;
        let row = x.as_standard_layout();
        callback_status(
            sample(visit_user, n_atoms, row.as_ptr(), report.energy, &out),
            "IRC sample",
        )
    }) {
        Ok(_) => RGSADDLE_OK,
        Err(e) => fail(&e),
    }
}

/// Start the quasi-Newton model of every branch from a Cartesian Hessian
/// (ABI minor 89).
///
/// # Safety
/// Live session or NULL. `hessian` holds `3N * 3N` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_set_hessian(
    session: *mut RgsaddleIrc,
    hessian: *const f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if hessian.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &mut *session };
    let (Some(n), Some(_)) = (
        f64_len(&[3, session.n_atoms]),
        f64_len(&[9, session.n_atoms, session.n_atoms]),
    ) else {
        return RGSADDLE_SHAPE;
    };
    let view = unsafe { ArrayView2::from_shape_ptr((n, n), hessian) };
    match session.session.set_hessian(view) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// State before one inner IRC trial and the host's answer (ABI minor 89).
#[repr(C)]
pub struct RgsaddleIrcProposal {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit 0: the trial may end inside the sphere.
    pub flags: u64,
    /// Number of atoms.
    pub n_atoms: i64,
    /// Index of the trial within the outer step.
    pub inner: i64,
    /// Measured energy.
    pub energy: f64,
    /// Sphere radius in the mass-weighted metric.
    pub radius: f64,
    /// Current Cartesian point.
    pub position: *const f64,
    /// Measured Cartesian gradient.
    pub gradient: *const f64,
    /// Cartesian offset from the sphere centre.
    pub offset: *const f64,
    /// Square-root masses per coordinate.
    pub sqrt_masses: *const f64,
    /// Cartesian increment, in and out.
    pub step: *mut f64,
    /// Mass-weighted model gradient, in and out.
    pub model_gradient: *mut f64,
    /// Mass-weighted model Hessian, in and out.
    pub model_hessian: *mut f64,
    /// 0 keeps the step, 1 uses the model, 2 uses `step`.
    pub choice: i32,
    /// Zero.
    pub reserved: i32,
}

/// Host proposal for one inner IRC trial (ABI minor 89).
pub type RgsaddleIrcProposeFn = extern "C" fn(*mut c_void, *mut RgsaddleIrcProposal) -> i32;

struct CProposer {
    f: RgsaddleIrcProposeFn,
    user: *mut c_void,
    n_atoms: i64,
}

impl crate::irc::IrcProposer for CProposer {
    fn propose(
        &mut self,
        trial: &crate::irc::IrcTrial<'_>,
    ) -> Result<crate::irc::IrcProposal, SaddleError> {
        use crate::irc::IrcProposal;
        let n = trial.position.len();
        let position = trial.position.to_vec();
        let gradient = trial.gradient.to_vec();
        let offset = trial.offset.to_vec();
        let sqrtm = trial.sqrt_masses.to_vec();
        let mut step = trial.step.to_vec();
        let mut model_gradient: Vec<f64> =
            gradient.iter().zip(&sqrtm).map(|(g, m)| g / m).collect();
        let mut model_hessian: Vec<f64> = trial.model.iter().copied().collect();
        let mut request = RgsaddleIrcProposal {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: u64::from(trial.interior),
            n_atoms: self.n_atoms,
            inner: trial.inner as i64,
            energy: trial.energy,
            radius: trial.radius,
            position: position.as_ptr(),
            gradient: gradient.as_ptr(),
            offset: offset.as_ptr(),
            sqrt_masses: sqrtm.as_ptr(),
            step: step.as_mut_ptr(),
            model_gradient: model_gradient.as_mut_ptr(),
            model_hessian: model_hessian.as_mut_ptr(),
            choice: 0,
            reserved: 0,
        };
        callback_status((self.f)(self.user, &mut request), "IRC proposal")?;
        match request.choice {
            0 => Ok(IrcProposal::Keep),
            1 => Ok(IrcProposal::Model {
                gradient: Array1::from(model_gradient),
                hessian: Array2::from_shape_vec((n, n), model_hessian)
                    .map_err(|e| SaddleError::Shape(e.to_string()))?,
            }),
            2 => Ok(IrcProposal::Step(Array1::from(step))),
            _ => Err(SaddleError::Invalid("unknown IRC proposal choice".into())),
        }
    }
}

/// [`rgsaddle_irc_trace`] with a host proposal before each inner trial of
/// a sphere step (ABI minor 89).
///
/// # Safety
/// The session must be live and exclusively borrowed. The callbacks may only
/// borrow their buffers during the call and must not reenter the session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_trace_proposed(
    session: *mut RgsaddleIrc,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    max_steps: i64,
    visit: Option<RgsaddleIrcSampleFn>,
    visit_user: *mut c_void,
    propose: Option<RgsaddleIrcProposeFn>,
    propose_user: *mut c_void,
) -> i32 {
    let Some(propose) = propose else {
        return unsafe { rgsaddle_irc_trace(session, surface, user, max_steps, visit, visit_user) };
    };
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let (Some(sample), Ok(limit)) = (visit, usize::try_from(max_steps)) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if limit == 0 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &mut *session };
    let n_atoms = session.n_atoms;
    let cs = CSurface::point(f, user, n_atoms);
    let mut proposer = CProposer {
        f: propose,
        user: propose_user,
        n_atoms,
    };
    let mut previous = 0;
    match session
        .session
        .trace_with(&cs, limit, &mut proposer, |x, report| {
            let total = cs.evaluation_rows_checked().ok_or_else(|| {
                SaddleError::Shape("IRC surface count exceeds the report range".into())
            })?;
            let out = irc_report(report, total - previous);
            previous = total;
            let row = x.as_standard_layout();
            callback_status(
                sample(visit_user, n_atoms, row.as_ptr(), report.energy, &out),
                "IRC sample",
            )
        }) {
        Ok(_) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `session` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_step(
    session: *mut RgsaddleIrc,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    clear_last_error();
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let cs = CSurface::point(f, user, session.n_atoms);
    match session.session.step(&cs) {
        Ok(report) => {
            unsafe { out.write(irc_report(&report, cs.evaluation_rows())) };
            RGSADDLE_OK
        }
        Err(e) => fail(&e),
    }
}

/// # Safety
/// `out` holds 3N doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_position(session: *const RgsaddleIrc, out: *mut f64) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// Live session or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_set_direction(
    session: *mut RgsaddleIrc,
    direction: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let dir = if direction == 1 {
        IrcDirection::Reverse
    } else {
        IrcDirection::Forward
    };
    unsafe { (*session).session.set_direction(dir) };
    RGSADDLE_OK
}

/// # Safety
/// Live session or NULL. Does not move the geometry. A non-positive length
/// means the requested `dx`. On the first step the kick is rebuilt.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_set_lengths(
    session: *mut RgsaddleIrc,
    kick: f64,
    max_step: f64,
    min_step: f64,
    adaptive: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    unsafe {
        (*session)
            .session
            .set_lengths(kick, max_step, min_step, adaptive != 0)
    };
    RGSADDLE_OK
}

/// # Safety
/// Live session or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_reset(session: *mut RgsaddleIrc) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    unsafe { (*session).session.reset() };
    RGSADDLE_OK
}

/// # Safety
/// Pointer from [`rgsaddle_irc_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_free(session: *mut RgsaddleIrc) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

#[cfg(test)]
mod irc_abi_tests {
    use super::*;
    use ndarray::Array1;

    struct Well;
    impl PointSurface for Well {
        fn eval(&self, x: ndarray::ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let t = x[0];
            let mut g = Array1::zeros(x.len());
            g[0] = 4.0 * t * (t * t - 1.0);
            Ok(((t * t - 1.0).powi(2), g))
        }
    }

    extern "C" fn well_cb(_user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        unsafe {
            let req = &mut *req;
            let Some(n) = f64_len(&[3, req.n_atoms]) else {
                return RGSADDLE_SHAPE;
            };
            let pos = slice::from_raw_parts(req.positions, n);
            let x = Array1::from(pos.to_vec());
            let (e, g) = Well.eval(x.view()).unwrap();
            *req.energies = e;
            write_doubles(req.gradients, n, g.iter().copied());
        }
        RGSADDLE_OK
    }

    #[test]
    fn irc_abi_morokuma_leaves_the_saddle() {
        let n_atoms = 2i64;
        let saddle = [0.0; 6];
        let masses = [1.0, 1.0];
        let mut mode = [0.0; 6];
        mode[0] = 1.0;
        let cfg = RgsaddleIrcConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            dx: 0.15,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            max_move: 0.2,
            max_inner: 10,
            kind: 1,
            direction: 0,
            kick: 0.0,
            max_step: 0.0,
            min_step: 0.0,
            dr: 0.0,
            krylov_dim: 0,
            eigen_kind: 0,
        };
        let sess = unsafe {
            rgsaddle_irc_create(
                &cfg,
                n_atoms,
                saddle.as_ptr(),
                masses.as_ptr(),
                mode.as_ptr(),
            )
        };
        assert!(!sess.is_null());
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        let rc =
            unsafe { rgsaddle_irc_step(sess, Some(well_cb), std::ptr::null_mut(), &mut report) };
        assert_eq!(rc, RGSADDLE_OK);
        let mut out = [0.0; 6];
        assert_eq!(
            unsafe { rgsaddle_irc_position(sess, out.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(out[0].abs() > 1e-8, "kick must leave the saddle");
        unsafe { rgsaddle_irc_free(sess) };
    }

    fn gs2_session(max_move: f64) -> *mut RgsaddleIrc {
        let saddle = [0.0; 6];
        let masses = [1.0, 1.0];
        let mut mode = [0.0; 6];
        mode[0] = 1.0;
        let cfg = RgsaddleIrcConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            dx: 0.15,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            max_move,
            max_inner: 10,
            kind: 0,
            direction: 0,
            kick: 0.0,
            max_step: 0.0,
            min_step: 0.0,
            dr: 0.0,
            krylov_dim: 0,
            eigen_kind: 0,
        };
        let sess = unsafe {
            rgsaddle_irc_create(&cfg, 2, saddle.as_ptr(), masses.as_ptr(), mode.as_ptr())
        };
        assert!(!sess.is_null());
        sess
    }

    fn irc_abi_points(max_move: f64) -> Vec<[f64; 6]> {
        let sess = gs2_session(max_move);
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        let mut points = Vec::new();
        for _ in 0..5 {
            let rc = unsafe {
                rgsaddle_irc_step(sess, Some(well_cb), std::ptr::null_mut(), &mut report)
            };
            assert_eq!(rc, RGSADDLE_OK);
            let mut out = [0.0; 6];
            assert_eq!(
                unsafe { rgsaddle_irc_position(sess, out.as_mut_ptr()) },
                RGSADDLE_OK
            );
            points.push(out);
        }
        unsafe { rgsaddle_irc_free(sess) };
        points
    }

    /// A clamp of 1e-3 per atom would shorten the first step of radius 0.15.
    #[test]
    fn irc_abi_does_not_read_max_move() {
        let clamped = irc_abi_points(1e-3);
        assert!(clamped[0][0].abs() > 1e-3, "{clamped:?}");
        assert_eq!(clamped, irc_abi_points(10.0));
    }

    #[derive(Default)]
    struct Branch {
        positions: Vec<[f64; 6]>,
        samples: Vec<(i64, f64, i32, u32, u32)>,
        rows: i32,
        stop: bool,
    }

    extern "C" fn count_well(user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        unsafe { (*user.cast::<Branch>()).rows += 1 };
        well_cb(user, req)
    }

    extern "C" fn collect(
        user: *mut c_void,
        n: i64,
        positions: *const f64,
        energy: f64,
        report: *const RgsaddleReport,
    ) -> i32 {
        let branch = unsafe { &mut *user.cast::<Branch>() };
        if n != 2 || positions.is_null() || report.is_null() {
            return RGSADDLE_SHAPE;
        }
        let step = unsafe { &*report };
        branch
            .positions
            .push(unsafe { positions.cast::<[f64; 6]>().read() });
        branch.samples.push((
            n,
            energy,
            step.evaluations,
            step.version.major,
            step.version.minor,
        ));
        if branch.stop {
            RGSADDLE_SURFACE_FAILED
        } else {
            RGSADDLE_OK
        }
    }

    #[test]
    fn irc_trace_reports_each_accepted_point_and_only_the_rows_spent() {
        let sess = gs2_session(0.0);
        let mut branch = Branch::default();
        let data = std::ptr::from_mut(&mut branch).cast::<c_void>();
        let trace = |session, surface, max_steps, visitor| unsafe {
            rgsaddle_irc_trace(session, surface, data, max_steps, visitor, data)
        };
        let cb = Some(count_well as RgsaddleSurfaceFn);
        let visit = Some(collect as RgsaddleIrcSampleFn);
        assert_eq!(
            trace(std::ptr::null_mut(), cb, 5, visit),
            RGSADDLE_NULL_SESSION
        );
        assert_eq!(trace(sess, None, 5, visit), RGSADDLE_NULL_SURFACE);
        assert_eq!(trace(sess, cb, 5, None), RGSADDLE_INVALID_PARAMETER);
        for limit in [-1, 0] {
            assert_eq!(trace(sess, cb, limit, visit), RGSADDLE_INVALID_PARAMETER);
        }
        assert_eq!(branch.rows, 0);
        assert!(branch.positions.is_empty());
        assert_eq!(trace(sess, cb, 5, visit), RGSADDLE_OK);
        assert_eq!(branch.positions, irc_abi_points(0.0));
        assert_eq!(branch.samples.len(), 5);
        let mut charged = 0;
        for (x, &(n, energy, rows, major, minor)) in branch.positions.iter().zip(&branch.samples) {
            assert_eq!(n, 2);
            assert_eq!((major, minor), (RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR));
            assert_eq!(energy.to_bits(), (x[0] * x[0] - 1.0).powi(2).to_bits());
            assert!(rows > 0);
            charged += rows;
        }
        assert_eq!(charged, branch.rows);
        branch.stop = true;
        assert_eq!(trace(sess, cb, 5, visit), RGSADDLE_SURFACE_FAILED);
        assert_eq!(branch.positions.len(), 6);
        let mut last = [0.0; 6];
        assert_eq!(
            unsafe { rgsaddle_irc_position(sess, last.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert_eq!(last, branch.positions[5]);
        unsafe { rgsaddle_irc_free(sess) };
    }

    const SPLIT_MASSES: [f64; 2] = [1.0, 16.0];
    const SPLIT_MODE: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    fn irc_abi_first_point(minor: u32, kind: i32) -> Option<[f64; 6]> {
        let cfg = RgsaddleIrcConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor,
            },
            flags: 0,
            dx: 0.15,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            max_move: 0.0,
            max_inner: 10,
            kind,
            direction: 0,
            kick: 0.0,
            max_step: 0.0,
            min_step: 0.0,
            dr: 0.0,
            krylov_dim: 0,
            eigen_kind: 0,
        };
        let saddle = [0.0; 6];
        let sess = unsafe {
            rgsaddle_irc_create(
                &cfg,
                2,
                saddle.as_ptr(),
                SPLIT_MASSES.as_ptr(),
                SPLIT_MODE.as_ptr(),
            )
        };
        if sess.is_null() {
            return None;
        }
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        let rc =
            unsafe { rgsaddle_irc_step(sess, Some(well_cb), std::ptr::null_mut(), &mut report) };
        assert_eq!(rc, RGSADDLE_OK);
        let mut out = [0.0; 6];
        assert_eq!(
            unsafe { rgsaddle_irc_position(sess, out.as_mut_ptr()) },
            RGSADDLE_OK
        );
        unsafe { rgsaddle_irc_free(sess) };
        Some(out)
    }

    fn rust_first_point(kind: IrcKind) -> [f64; 6] {
        let mut session = IrcSession::new(
            IrcConfig::default()
                .with_dx(0.15)
                .with_force_tol(0.05)
                .with_force_gate(crate::ForceGate::MaxForceOnAtom)
                .with_max_inner(10)
                .with_kind(kind),
            Array1::zeros(6),
            Array1::from(SPLIT_MASSES.to_vec()),
            Array1::from(SPLIT_MODE.to_vec()),
            IrcDirection::Forward,
        )
        .unwrap();
        session.step(&Well).unwrap();
        let mut out = [0.0; 6];
        for (o, x) in out.iter_mut().zip(session.position()) {
            *o = *x;
        }
        out
    }

    /// Masses 1 and 16 with the mode on both atoms put the first points of
    /// the two spheres apart. Through minor 34 every kind but Morokuma is
    /// the sphere about the last point. Minor 34 is the curvature probe.
    /// From minor 35 kind 0 is the Gonzalez and Schlegel pivot and an
    /// unknown kind is refused.
    #[test]
    fn irc_abi_kind_follows_the_config_minor() {
        let sella = rust_first_point(IrcKind::SellaSphere);
        let gs2 = rust_first_point(IrcKind::Gs2);
        assert_ne!(sella, gs2);
        for minor in [33u32, 34] {
            for kind in [0, 2, 7] {
                assert_eq!(
                    irc_abi_first_point(minor, kind),
                    Some(sella),
                    "minor {minor} kind {kind}"
                );
            }
        }
        assert_eq!(irc_abi_first_point(35, 0), Some(gs2));
        assert_eq!(irc_abi_first_point(35, 2), Some(sella));
        assert_eq!(irc_abi_first_point(35, 7), None);
    }

    #[test]
    fn irc_abi_from_surface_refuses_an_unknown_kind() {
        let create = |minor: u32| {
            let cfg = RgsaddleIrcConfig {
                version: RgsaddleVersion {
                    major: RGSADDLE_ABI_MAJOR,
                    minor,
                },
                flags: 0,
                dx: 0.15,
                force_tol: 0.05,
                force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
                max_move: 0.0,
                max_inner: 10,
                kind: 7,
                direction: 0,
                kick: 0.0,
                max_step: 0.0,
                min_step: 0.0,
                dr: 0.0,
                krylov_dim: 0,
                eigen_kind: 0,
            };
            let saddle = [0.0; 6];
            unsafe {
                rgsaddle_irc_create_from_surface(
                    &cfg,
                    2,
                    saddle.as_ptr(),
                    SPLIT_MASSES.as_ptr(),
                    SPLIT_MODE.as_ptr(),
                    Some(well_cb),
                    std::ptr::null_mut(),
                )
            }
        };
        assert!(create(35).is_null());
        assert!(last_error().contains("unknown IRC kind 7"));
        for minor in [33u32, 34] {
            let old = create(minor);
            assert!(!old.is_null(), "minor {minor}");
            assert_eq!(last_error(), "");
            unsafe { rgsaddle_irc_free(old) };
        }
    }

    fn last_error() -> String {
        let text = unsafe { std::ffi::CStr::from_ptr(rgsaddle_last_error()) };
        text.to_str().unwrap().to_owned()
    }

    extern "C" fn nan_cb(user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        let status = well_cb(user, req);
        unsafe { *(*req).energies = f64::NAN };
        status
    }

    extern "C" fn accept(
        _user: *mut c_void,
        _n_atoms: i64,
        _positions: *const f64,
        _energy: f64,
        _report: *const RgsaddleReport,
    ) -> i32 {
        RGSADDLE_OK
    }

    #[test]
    fn irc_abi_keeps_the_reason_of_a_failed_step_until_the_next_call() {
        let session = gs2_session(0.0);
        let null = std::ptr::null_mut();
        let mut report = unsafe { std::mem::zeroed::<RgsaddleReport>() };
        for traced in [false, true] {
            let mut call = |surface: RgsaddleSurfaceFn| unsafe {
                if traced {
                    rgsaddle_irc_trace(session, Some(surface), null, 1, Some(accept), null)
                } else {
                    rgsaddle_irc_step(session, Some(surface), null, &mut report)
                }
            };
            assert_eq!(call(nan_cb), RGSADDLE_NON_FINITE);
            assert_eq!(last_error(), "non-finite value in irc energy");
            assert_eq!(call(well_cb), RGSADDLE_OK);
            assert_eq!(last_error(), "");
        }
        unsafe { rgsaddle_irc_free(session) };
    }

    #[test]
    fn sella_min_abi_steps_a_well() {
        let n_atoms = 2i64;
        let mut x = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let cfg = RgsaddleSellaMinConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.2,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
        };
        let sess = unsafe { rgsaddle_sella_min_create(&cfg, n_atoms, x.as_ptr(), masses.as_ptr()) };
        assert!(!sess.is_null());
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        let rc = unsafe {
            rgsaddle_sella_min_step(sess, Some(well_cb), std::ptr::null_mut(), &mut report)
        };
        assert_eq!(rc, RGSADDLE_OK);
        assert!(report.max_force.is_finite());
        assert_eq!(
            unsafe { rgsaddle_sella_min_position(sess, x.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(x.iter().all(|v| v.is_finite()));
        let bad = RgsaddleSellaMinConfig {
            force_gate: 99,
            ..cfg
        };
        let refused =
            unsafe { rgsaddle_sella_min_create(&bad, n_atoms, x.as_ptr(), masses.as_ptr()) };
        assert!(refused.is_null());
        assert_eq!(
            unsafe { rgsaddle_sella_min_set_hess_update(sess, crate::HessUpdate::TsBfgs.to_abi()) },
            RGSADDLE_OK
        );
        assert_eq!(
            unsafe { rgsaddle_sella_min_set_hess_update(sess, 99) },
            RGSADDLE_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe {
                rgsaddle_sella_min_set_restricted(
                    sess,
                    crate::RestrictedKind::MaxInternalStep.to_abi(),
                )
            },
            RGSADDLE_OK
        );
        assert_eq!(
            unsafe {
                rgsaddle_sella_min_set_restricted(
                    sess,
                    crate::RestrictedKind::RestrictedAtomicStep.to_abi(),
                )
            },
            RGSADDLE_OK
        );
        assert_eq!(
            unsafe { rgsaddle_sella_min_set_restricted(sess, 99) },
            RGSADDLE_INVALID_PARAMETER
        );
        unsafe { rgsaddle_sella_min_free(sess) };
    }

    #[test]
    fn sella_min_report_counts_physical_surface_callbacks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        extern "C" fn counted_well(user: *mut c_void, request: *mut RgsaddleSurfaceRequest) -> i32 {
            let calls = unsafe { &*user.cast::<AtomicUsize>() };
            calls.fetch_add(1, Ordering::Relaxed);
            well_cb(std::ptr::null_mut(), request)
        }
        let x = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let config = RgsaddleSellaMinConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.2,
            force_tol: 1e-8,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
        };
        let session = unsafe { rgsaddle_sella_min_create(&config, 2, x.as_ptr(), masses.as_ptr()) };
        assert!(!session.is_null());
        let mut calls = AtomicUsize::new(0);
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        for _ in 0..3 {
            let before = calls.load(Ordering::Relaxed);
            let status = unsafe {
                rgsaddle_sella_min_step(
                    session,
                    Some(counted_well),
                    (&mut calls as *mut AtomicUsize).cast(),
                    &mut report,
                )
            };
            assert_eq!(status, RGSADDLE_OK);
            assert_eq!(
                report.evaluations as usize,
                calls.load(Ordering::Relaxed) - before
            );
        }
        assert!(calls.load(Ordering::Relaxed) > 0);
        unsafe { rgsaddle_sella_min_free(session) };
    }

    #[test]
    fn sella_saddle_abi_steps() {
        let n_atoms = 2i64;
        let mut x = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let cfg = RgsaddleSellaSaddleConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            order: 1,
        };
        let sess =
            unsafe { rgsaddle_sella_saddle_create(&cfg, n_atoms, x.as_ptr(), masses.as_ptr()) };
        assert!(!sess.is_null());
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        let rc = unsafe {
            rgsaddle_sella_saddle_step(sess, Some(well_cb), std::ptr::null_mut(), &mut report)
        };
        assert_eq!(rc, RGSADDLE_OK);
        assert!(report.max_force.is_finite());
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_position(sess, x.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(x.iter().all(|v| v.is_finite()));
        let bad = RgsaddleSellaSaddleConfig {
            force_gate: 99,
            ..cfg
        };
        let refused =
            unsafe { rgsaddle_sella_saddle_create(&bad, n_atoms, x.as_ptr(), masses.as_ptr()) };
        assert!(refused.is_null());
        unsafe { rgsaddle_sella_saddle_free(sess) };
    }
    #[test]
    fn sella_saddle_symmetrized_ritz_abi_takes_zero_or_one() {
        let cfg = RgsaddleSellaSaddleConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            order: 1,
        };
        let x = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let sess = unsafe { rgsaddle_sella_saddle_create(&cfg, 2, x.as_ptr(), masses.as_ptr()) };
        assert!(!sess.is_null());
        let set = |v| unsafe { rgsaddle_sella_saddle_set_symmetrized_ritz(sess, v) };
        assert_eq!(set(1), RGSADDLE_OK);
        assert_eq!(set(0), RGSADDLE_OK);
        assert_eq!(set(2), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(set(-1), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_set_symmetrized_ritz(std::ptr::null_mut(), 1) },
            RGSADDLE_NULL_SESSION
        );
        unsafe { rgsaddle_sella_saddle_free(sess) };
    }
    #[test]
    fn sella_saddle_small_system_atom_ceiling_abi_takes_zero_or_one() {
        let cfg = RgsaddleSellaSaddleConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            order: 1,
        };
        let x = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let sess = unsafe { rgsaddle_sella_saddle_create(&cfg, 2, x.as_ptr(), masses.as_ptr()) };
        assert!(!sess.is_null());
        let set = |v| unsafe { rgsaddle_sella_saddle_set_small_system_atom_ceiling(sess, v) };
        assert_eq!(set(1), RGSADDLE_OK);
        assert_eq!(set(0), RGSADDLE_OK);
        assert_eq!(set(2), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(set(-1), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_set_small_system_atom_ceiling(std::ptr::null_mut(), 1) },
            RGSADDLE_NULL_SESSION
        );
        unsafe { rgsaddle_sella_saddle_free(sess) };
    }
    #[test]
    fn sella_saddle_seed_abi_refuses_invalid_modes() {
        let cfg = RgsaddleSellaSaddleConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            order: 1,
        };
        let x = [0.2, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let session = unsafe { rgsaddle_sella_saddle_create(&cfg, 2, x.as_ptr(), masses.as_ptr()) };
        assert!(!session.is_null());
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_seed_mode(std::ptr::null_mut(), x.as_ptr(), -1.0) },
            RGSADDLE_NULL_SESSION
        );
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_seed_mode(session, std::ptr::null(), -1.0) },
            RGSADDLE_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_seed_mode(session, [0.0; 6].as_ptr(), -1.0) },
            RGSADDLE_SHAPE
        );
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_seed_mode(session, x.as_ptr(), f64::NAN) },
            RGSADDLE_NON_FINITE
        );
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_seed_mode(session, [f64::NAN; 6].as_ptr(), -1.0) },
            RGSADDLE_NON_FINITE
        );
        unsafe { rgsaddle_sella_saddle_free(session) };
    }

    #[test]
    fn sella_saddle_seed_abi_contracts_the_measured_unstable_mode() {
        extern "C" fn rotated_saddle(_: *mut c_void, request: *mut RgsaddleSurfaceRequest) -> i32 {
            let request = unsafe { &mut *request };
            let x = unsafe { slice::from_raw_parts(request.positions, 6) };
            let gradient = unsafe { slice::from_raw_parts_mut(request.gradients, 6) };
            let unstable = (x[0] + x[1]) / 2.0_f64.sqrt();
            let stable = (x[0] - x[1]) / 2.0_f64.sqrt();
            let mut energy = 0.5 * (stable * stable - unstable * unstable);
            gradient[0] = (-unstable + stable) / 2.0_f64.sqrt();
            gradient[1] = (-unstable - stable) / 2.0_f64.sqrt();
            for i in 2..6 {
                energy += 0.5 * x[i] * x[i];
                gradient[i] = x[i];
            }
            unsafe { *request.energies = energy };
            RGSADDLE_OK
        }

        let inverse_sqrt_two = 2.0_f64.sqrt().recip();
        let mode = [inverse_sqrt_two, inverse_sqrt_two, 0.0, 0.0, 0.0, 0.0];
        let mut x = [
            0.3 * inverse_sqrt_two,
            0.1 * inverse_sqrt_two,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let masses = [1.0, 1.0];
        let cfg = RgsaddleSellaSaddleConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 1e-6,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
            order: 1,
        };
        let session = unsafe { rgsaddle_sella_saddle_create(&cfg, 2, x.as_ptr(), masses.as_ptr()) };
        assert!(!session.is_null());
        // The saddle is about 0.22 (sqrt 0.05) from the start, past the 0.1
        // atom ceiling, and one step has to reach it.
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_set_small_system_atom_ceiling(session, 0) },
            RGSADDLE_OK
        );
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_seed_mode(session, mode.as_ptr(), -1.0) },
            RGSADDLE_OK
        );
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        assert_eq!(
            unsafe {
                rgsaddle_sella_saddle_step(
                    session,
                    Some(rotated_saddle),
                    std::ptr::null_mut(),
                    &mut report,
                )
            },
            RGSADDLE_OK
        );
        assert_eq!(
            unsafe { rgsaddle_sella_saddle_position(session, x.as_mut_ptr()) },
            RGSADDLE_OK
        );
        let unstable = (x[0] + x[1]) * inverse_sqrt_two;
        let stable = (x[0] - x[1]) * inverse_sqrt_two;
        assert!(unstable.abs() < 0.02, "unstable coordinate {unstable}");
        assert!(stable.abs() < 0.02, "stable coordinate {stable}");
        unsafe { rgsaddle_sella_saddle_free(session) };
    }
}

/// # Safety
/// `position` is 3N, `masses` is N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
) -> *mut RgsaddleSellaMin {
    if config.is_null() || position.is_null() || masses.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::new(sella, x, m) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied; the caller still owns it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_on(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
) -> *mut RgsaddleSellaMin {
    if config.is_null() || position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::with_chart(sella, x, m, chart.cons.clone()) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied; the caller still owns it. QN runs in internals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_internal(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
) -> *mut RgsaddleSellaMin {
    if config.is_null() || position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::on_internal(sella, x, m, chart.cons.clone()) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

unsafe fn parse_optional_fixed(fixed: *const u8, n_atoms: usize) -> Option<Vec<bool>> {
    if fixed.is_null() {
        return Some(Vec::new());
    }
    let bytes = unsafe { slice::from_raw_parts(fixed, n_atoms) };
    if bytes.iter().any(|&b| b > 1) {
        return None;
    }
    Some(bytes.iter().map(|&b| b != 0).collect())
}

/// # Safety
/// `cons` is copied; the caller still owns it. `fixed` is NULL or `n_atoms`
/// bytes in `{0, 1}`. QN runs in internals with frozen atoms held fixed
/// (ABI minor 88).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_internal_frozen(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
    fixed: *const u8,
) -> *mut RgsaddleSellaMin {
    if config.is_null() || position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(frozen) = (unsafe { parse_optional_fixed(fixed, n_mass) }) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::on_internal_frozen(sella, x, m, chart.cons.clone(), &frozen) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

unsafe fn parse_topology_config(
    topology: *const RgsaddleTopologyConfig,
) -> Option<crate::TopologyConfig> {
    if topology.is_null() {
        return Some(crate::TopologyConfig::default());
    }
    let cfg = unsafe { &*topology };
    if cfg.version.major != RGSADDLE_ABI_MAJOR || cfg.flags != 0 || cfg.reserved != 0 {
        return None;
    }
    if cfg.require_complete != 0 && cfg.require_complete != 1 {
        return None;
    }
    let max_weld_rounds = usize::try_from(cfg.max_weld_rounds).ok()?;
    let back_transform_iterations = usize::try_from(cfg.back_transform_iterations).ok()?;
    Some(
        crate::TopologyConfig::default()
            .with_bond_scale(cfg.bond_scale)
            .with_weld_growth(cfg.weld_growth)
            .with_max_weld_rounds(max_weld_rounds)
            .with_linear_tol(cfg.linear_tol)
            .with_planar_tol(cfg.planar_tol)
            .with_dummy_distance(cfg.dummy_distance)
            .with_sv_tol(cfg.sv_tol)
            .with_require_complete(cfg.require_complete == 1)
            .with_back_transform_iterations(back_transform_iterations)
            .with_back_transform_tol(cfg.back_transform_tol),
    )
}

unsafe fn parse_optional_cell(cell: *const f64) -> Option<Option<Cell>> {
    if cell.is_null() {
        return Some(None);
    }
    let c = unsafe { slice::from_raw_parts(cell, 9) };
    Cell::from_vectors(
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        [0.0, 0.0, 0.0],
    )
    .ok()
    .map(Some)
}

/// Fill `out` with the published automatic-topology defaults (ABI minor 86).
///
/// # Safety
/// `out` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_topology_config_default(out: *mut RgsaddleTopologyConfig) -> i32 {
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let d = crate::TopologyConfig::default();
    unsafe {
        out.write(RgsaddleTopologyConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            bond_scale: d.bond_scale,
            weld_growth: d.weld_growth,
            linear_tol: d.linear_tol,
            planar_tol: d.planar_tol,
            dummy_distance: d.dummy_distance,
            sv_tol: d.sv_tol,
            back_transform_tol: d.back_transform_tol,
            max_weld_rounds: d.max_weld_rounds as i64,
            back_transform_iterations: d.back_transform_iterations as i64,
            require_complete: i32::from(d.require_complete),
            reserved: 0,
        });
    }
    RGSADDLE_OK
}

/// # Safety
/// `elements` holds `n_atoms` atomic numbers; `cell` is 9 doubles or NULL;
/// `topology` is a live config or NULL for defaults. QN runs in automatic
/// redundant internals (ABI minor 86).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_auto_internal(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    elements: *const u8,
    cell: *const f64,
    topology: *const RgsaddleTopologyConfig,
) -> *mut RgsaddleSellaMin {
    if config.is_null()
        || position.is_null()
        || masses.is_null()
        || elements.is_null()
        || n_atoms < 1
    {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(topo) = (unsafe { parse_topology_config(topology) }) else {
        return std::ptr::null_mut();
    };
    let Some(lc) = (unsafe { parse_optional_cell(cell) }) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let z = unsafe { slice::from_raw_parts(elements, n_mass) };
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::on_auto_internal(sella, x, m, z, lc.as_ref(), &topo) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `elements` holds `n_atoms` atomic numbers; `cell` is 9 doubles or NULL;
/// `fixed` is NULL or `n_atoms` bytes in `{0, 1}`; `topology` is a live config
/// or NULL for defaults. QN runs in automatic active-region internals
/// (ABI minor 88).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_auto_internal_frozen(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    elements: *const u8,
    cell: *const f64,
    fixed: *const u8,
    topology: *const RgsaddleTopologyConfig,
) -> *mut RgsaddleSellaMin {
    if config.is_null()
        || position.is_null()
        || masses.is_null()
        || elements.is_null()
        || n_atoms < 1
    {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(topo) = (unsafe { parse_topology_config(topology) }) else {
        return std::ptr::null_mut();
    };
    let Some(lc) = (unsafe { parse_optional_cell(cell) }) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(frozen) = (unsafe { parse_optional_fixed(fixed, n_mass) }) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let z = unsafe { slice::from_raw_parts(elements, n_mass) };
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::on_auto_internal_frozen(sella, x, m, z, lc.as_ref(), &frozen, &topo) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cell` is 9 doubles. `mask` is 9 ints or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_cell(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cell: *const f64,
    mask: *const i32,
) -> *mut RgsaddleSellaMin {
    if config.is_null() || position.is_null() || masses.is_null() || cell.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let c = unsafe { slice::from_raw_parts(cell, 9) };
    let Ok(lc) = Cell::from_vectors(
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        [0.0, 0.0, 0.0],
    ) else {
        return std::ptr::null_mut();
    };
    let mut bits = [true; 9];
    if !mask.is_null() {
        let mv = unsafe { slice::from_raw_parts(mask, 9) };
        for i in 0..9 {
            bits[i] = mv[i] != 0;
        }
    }
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::on_cell(sella, x, m, lc, bits) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied. `cell` is 9 doubles. `mask` is 9 ints or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_create_cell_internal(
    config: *const RgsaddleSellaMinConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
    cell: *const f64,
    mask: *const i32,
) -> *mut RgsaddleSellaMin {
    if config.is_null()
        || position.is_null()
        || masses.is_null()
        || cons.is_null()
        || cell.is_null()
        || n_atoms < 1
    {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let c = unsafe { slice::from_raw_parts(cell, 9) };
    let Ok(lc) = Cell::from_vectors(
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        [0.0, 0.0, 0.0],
    ) else {
        return std::ptr::null_mut();
    };
    let mut bits = [true; 9];
    if !mask.is_null() {
        let mv = unsafe { slice::from_raw_parts(mask, 9) };
        for i in 0..9 {
            bits[i] = mv[i] != 0;
        }
    }
    let sella = sella_min_config(cfg, force_gate);
    match SellaMinSession::on_cell_internal(sella, x, m, chart.cons.clone(), lc, bits) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaMin { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `session` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_step(
    session: *mut RgsaddleSellaMin,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let cs = CSurface::point(f, user, session.n_atoms);
    match session.session.step(&cs) {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = if report.at_minimum { 1 } else { 0 };
            out.evaluations = cs.evaluation_rows();
            out.max_force = report.max_force;
            out.ci_index = -1;
            out.iteration = 0;
            out.curvature = report.rho;
            out.rotations = 0;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `out` must hold `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_position(
    session: *const RgsaddleSellaMin,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `session` must be a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_reset(session: *mut RgsaddleSellaMin) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    unsafe { (*session).session.reset() };
    RGSADDLE_OK
}

/// # Safety
/// `session` must be a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_set_hess_update(
    session: *mut RgsaddleSellaMin,
    update: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::HessUpdate::try_from_abi(update) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_update(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `restricted` is RestrictedKind. Unknown refuses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_set_restricted(
    session: *mut RgsaddleSellaMin,
    restricted: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::RestrictedKind::try_from_abi(restricted) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_restricted(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `chart` is CellChart. Unknown refuses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_set_cell_chart(
    session: *mut RgsaddleSellaMin,
    chart: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::CellChart::try_from_abi(chart) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_cell_chart(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `applied` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_maybe_niggli(
    session: *mut RgsaddleSellaMin,
    angle_threshold: f64,
    applied: *mut i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    match unsafe { (*session).session.maybe_niggli_reduce(angle_threshold) } {
        Ok(did) => {
            if !applied.is_null() {
                unsafe { *applied = if did { 1 } else { 0 } };
            }
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `session` must come from [`rgsaddle_sella_min_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_min_free(session: *mut RgsaddleSellaMin) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

/// # Safety
/// `position` is 3N, `masses` is N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null() || position.is_null() || masses.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::new(sella, x, m) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied; the caller still owns it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_on(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null() || position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::with_chart(sella, x, m, chart.cons.clone()) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied; the caller still owns it. P-RFO runs in internals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_internal(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null() || position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::on_internal(sella, x, m, chart.cons.clone()) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied; the caller still owns it. `fixed` is NULL or `n_atoms`
/// bytes in `{0, 1}`. P-RFO runs in internals with frozen atoms held fixed
/// (ABI minor 88).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_internal_frozen(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
    fixed: *const u8,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null() || position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(frozen) = (unsafe { parse_optional_fixed(fixed, n_mass) }) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::on_internal_frozen(sella, x, m, chart.cons.clone(), &frozen) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `elements` holds `n_atoms` atomic numbers; `cell` is 9 doubles or NULL;
/// `topology` is a live config or NULL for defaults. P-RFO runs in automatic
/// redundant internals (ABI minor 86).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_auto_internal(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    elements: *const u8,
    cell: *const f64,
    topology: *const RgsaddleTopologyConfig,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null()
        || position.is_null()
        || masses.is_null()
        || elements.is_null()
        || n_atoms < 1
    {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(topo) = (unsafe { parse_topology_config(topology) }) else {
        return std::ptr::null_mut();
    };
    let Some(lc) = (unsafe { parse_optional_cell(cell) }) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let z = unsafe { slice::from_raw_parts(elements, n_mass) };
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::on_auto_internal(sella, x, m, z, lc.as_ref(), &topo) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `elements` holds `n_atoms` atomic numbers; `cell` is 9 doubles or NULL;
/// `fixed` is NULL or `n_atoms` bytes in `{0, 1}`; `topology` is a live config
/// or NULL for defaults. P-RFO runs in automatic active-region internals
/// (ABI minor 88).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_auto_internal_frozen(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    elements: *const u8,
    cell: *const f64,
    fixed: *const u8,
    topology: *const RgsaddleTopologyConfig,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null()
        || position.is_null()
        || masses.is_null()
        || elements.is_null()
        || n_atoms < 1
    {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(topo) = (unsafe { parse_topology_config(topology) }) else {
        return std::ptr::null_mut();
    };
    let Some(lc) = (unsafe { parse_optional_cell(cell) }) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(frozen) = (unsafe { parse_optional_fixed(fixed, n_mass) }) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let z = unsafe { slice::from_raw_parts(elements, n_mass) };
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::on_auto_internal_frozen(sella, x, m, z, lc.as_ref(), &frozen, &topo) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cell` is 9 doubles. `mask` is 9 ints or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_cell(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cell: *const f64,
    mask: *const i32,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null() || position.is_null() || masses.is_null() || cell.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let c = unsafe { slice::from_raw_parts(cell, 9) };
    let Ok(lc) = Cell::from_vectors(
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        [0.0, 0.0, 0.0],
    ) else {
        return std::ptr::null_mut();
    };
    let mut bits = [true; 9];
    if !mask.is_null() {
        let mv = unsafe { slice::from_raw_parts(mask, 9) };
        for i in 0..9 {
            bits[i] = mv[i] != 0;
        }
    }
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::on_cell(sella, x, m, lc, bits) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cons` is copied. `cell` is 9 doubles. `mask` is 9 ints or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_create_cell_internal(
    config: *const RgsaddleSellaSaddleConfig,
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
    cell: *const f64,
    mask: *const i32,
) -> *mut RgsaddleSellaSaddle {
    if config.is_null()
        || position.is_null()
        || masses.is_null()
        || cons.is_null()
        || cell.is_null()
        || n_atoms < 1
    {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(force_gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let c = unsafe { slice::from_raw_parts(cell, 9) };
    let Ok(lc) = Cell::from_vectors(
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        [0.0, 0.0, 0.0],
    ) else {
        return std::ptr::null_mut();
    };
    let mut bits = [true; 9];
    if !mask.is_null() {
        let mv = unsafe { slice::from_raw_parts(mask, 9) };
        for i in 0..9 {
            bits[i] = mv[i] != 0;
        }
    }
    let sella = sella_saddle_config(cfg, force_gate);
    match SellaSaddleSession::on_cell_internal(sella, x, m, chart.cons.clone(), lc, bits) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSellaSaddle {
            session,
            n_atoms,
            hvp: None,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Register an optional analytic Cartesian Hessian-vector product on a Sella
/// saddle session (ABI minor 86).
///
/// `n_dof` is `3 * n_atoms`. Passing `None` clears the callback and restores
/// finite differences.
///
/// # Safety
/// `session` must be a live pointer or NULL. `user` must outlive all steps
/// taken while `hvp` stays registered.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_hvp(
    session: *mut RgsaddleSellaSaddle,
    hvp: Option<RgsaddleMinmodeHvpFn>,
    user: *mut c_void,
    n_dof: i64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &mut *session };
    store_hvp(&mut session.hvp, hvp, user, n_dof, session.n_atoms)
}

/// # Safety
/// `session` and `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_step(
    session: *mut RgsaddleSellaSaddle,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let cs = CSurface::point(f, user, session.n_atoms);
    let step = match &session.hvp {
        Some(hvp) => {
            let wrapped = PointHvp {
                inner: &cs,
                hvp: hvp.hvp,
                user: hvp.user,
            };
            session.session.step(&wrapped)
        }
        None => session.session.step(&cs),
    };
    match step {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = super::saddle_status(session.session.end(), report.at_saddle);
            out.evaluations = cs.evaluation_rows();
            out.max_force = report.max_force;
            out.ci_index = -1;
            out.iteration = 0;
            out.curvature = report.rho;
            out.rotations = 0;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `out` must hold `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_position(
    session: *const RgsaddleSellaSaddle,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `session` must be a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_reset(session: *mut RgsaddleSellaSaddle) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    unsafe { (*session).session.reset() };
    RGSADDLE_OK
}

/// Seed the Cartesian or internals quasi-Newton model with a measured Cartesian
/// mode and curvature.
///
/// # Safety
/// `session` must be a live pointer or NULL. `mode` must hold `3 * n_atoms`
/// doubles or be NULL. Cartesian sessions project onto their live tangent;
/// internals sessions map through the real-atom Wilson Jacobian.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_seed_mode(
    session: *mut RgsaddleSellaSaddle,
    mode: *const f64,
    curvature: f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if mode.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &mut *session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let mode = ndarray::ArrayView1::from(unsafe { slice::from_raw_parts(mode, dof) });
    match session.session.seed_mode(mode, curvature) {
        Ok(()) => RGSADDLE_OK,
        Err(error) => status_of(&error),
    }
}

/// # Safety
/// `session` must be a live pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_hess_update(
    session: *mut RgsaddleSellaSaddle,
    update: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::HessUpdate::try_from_abi(update) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_update(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `expand` is ExpandKind. Unknown refuses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_expand(
    session: *mut RgsaddleSellaSaddle,
    expand: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::ExpandKind::try_from_abi(expand) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_expand(kind) };
    RGSADDLE_OK
}

/// What is known of the point where the session stands (ABI minor 90).
///
/// # Safety
/// `session` is a live session or null. `out` holds one `int32_t` or is null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_end(
    session: *const RgsaddleSellaSaddle,
    out: *mut i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { *out = super::end_code((*session).session.end()) };
    RGSADDLE_OK
}

/// Change or turn off the check at the end of a Sella saddle search (ABI
/// minor 90).
///
/// # Safety
/// `session` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_end_check(
    session: *mut RgsaddleSellaSaddle,
    max_calls: i64,
    dr: f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let check = match super::end_check(max_calls, dr) {
        Ok(check) => check,
        Err(code) => return code,
    };
    match unsafe { (*session).session.set_end_check(check) } {
        Ok(()) => RGSADDLE_OK,
        Err(_) => RGSADDLE_INVALID_PARAMETER,
    }
}

/// # Safety
/// `session` is a live session or null. `enabled` is 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_symmetrized_ritz(
    session: *mut RgsaddleSellaSaddle,
    enabled: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if enabled != 0 && enabled != 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { (*session).session.set_symmetrized_ritz(enabled == 1) };
    RGSADDLE_OK
}

/// # Safety
/// `session` is a live session or null. `enabled` is 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_small_system_atom_ceiling(
    session: *mut RgsaddleSellaSaddle,
    enabled: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if enabled != 0 && enabled != 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe {
        (*session)
            .session
            .set_small_system_atom_ceiling(enabled == 1)
    };
    RGSADDLE_OK
}

/// # Safety
/// `restricted` is RestrictedKind. Unknown refuses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_set_restricted(
    session: *mut RgsaddleSellaSaddle,
    restricted: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::RestrictedKind::try_from_abi(restricted) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_restricted(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `applied` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_maybe_niggli(
    session: *mut RgsaddleSellaSaddle,
    angle_threshold: f64,
    applied: *mut i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    match unsafe { (*session).session.maybe_niggli_reduce(angle_threshold) } {
        Ok(did) => {
            if !applied.is_null() {
                unsafe { *applied = if did { 1 } else { 0 } };
            }
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `session` must come from [`rgsaddle_sella_saddle_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_sella_saddle_free(session: *mut RgsaddleSellaSaddle) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

/// # Safety
/// `config` must be a valid pointer or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_create(
    config: *const RgsaddleConstraintsConfig,
    n_atoms: i64,
) -> *mut RgsaddleConstraints {
    if config.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(n) = usize::try_from(n_atoms)
        .ok()
        .filter(|_| f64_len(&[3, n_atoms]).is_some())
    else {
        return std::ptr::null_mut();
    };
    match Constraints::new(n) {
        Ok(cons) => Box::into_raw(Box::new(RgsaddleConstraints { cons, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `x` is 3N. `cons` is a live chart or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_fix_com(
    cons: *mut RgsaddleConstraints,
    x: *const f64,
) -> i32 {
    if cons.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if x.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cons = unsafe { &mut *cons };
    let Some(dof) = f64_len(&[3, cons.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    match cons.cons.fix_com(x.view()) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `x` is 3N. `target` is one double or NULL (current length).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_fix_bond(
    cons: *mut RgsaddleConstraints,
    i: i64,
    j: i64,
    x: *const f64,
    target: *const f64,
) -> i32 {
    if cons.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if x.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cons = unsafe { &mut *cons };
    if i < 0 || j < 0 || i >= cons.n_atoms || j >= cons.n_atoms {
        return RGSADDLE_SHAPE;
    }
    let Some(dof) = f64_len(&[3, cons.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    let target = if target.is_null() {
        None
    } else {
        Some(unsafe { *target })
    };
    match cons
        .cons
        .fix_bond([i as usize, j as usize], x.view(), target)
    {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `x` is 3N. `out` is one double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_residual_norm(
    cons: *const RgsaddleConstraints,
    x: *const f64,
    out: *mut f64,
) -> i32 {
    if cons.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if x.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cons = unsafe { &*cons };
    let Some(dof) = f64_len(&[3, cons.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    match cons.cons.residual_norm(x.view()) {
        Ok(n) => {
            unsafe { *out = n };
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `x`, `v`, and `out` are 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_project(
    cons: *const RgsaddleConstraints,
    x: *const f64,
    v: *const f64,
    out: *mut f64,
) -> i32 {
    if cons.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if x.is_null() || v.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cons = unsafe { &*cons };
    let Some(dof) = f64_len(&[3, cons.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    let v = Array1::from(unsafe { slice::from_raw_parts(v, dof) }.to_vec());
    let p = cons.cons.project(&x, &v);
    unsafe { write_doubles(out, dof, p.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `x`, `v`, and `out` are 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_retract(
    cons: *const RgsaddleConstraints,
    x: *const f64,
    v: *const f64,
    out: *mut f64,
) -> i32 {
    if cons.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if x.is_null() || v.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let cons = unsafe { &*cons };
    let Some(dof) = f64_len(&[3, cons.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    let v = Array1::from(unsafe { slice::from_raw_parts(v, dof) }.to_vec());
    let y = cons.cons.retract(&x, &v);
    unsafe { write_doubles(out, dof, y.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `cons` must come from [`rgsaddle_constraints_create`] and be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_constraints_free(cons: *mut RgsaddleConstraints) {
    if !cons.is_null() {
        drop(unsafe { Box::from_raw(cons) });
    }
}

/// # Safety
/// `x` and `v0` are 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_samd_create(
    config: *const RgsaddleSamdConfig,
    n_atoms: i64,
    x: *const f64,
    v0: *const f64,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
) -> *mut RgsaddleSamd {
    if config.is_null() || x.is_null() || v0.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR {
        return std::ptr::null_mut();
    }
    let Some(f) = surface else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let pos = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    let vel = Array1::from(unsafe { slice::from_raw_parts(v0, dof) }.to_vec());
    let defaults = SamdConfig::default();
    let ngen = if cfg.ngen > 0 {
        cfg.ngen as usize
    } else {
        defaults.ngen
    };
    let samd = SamdConfig::default()
        .with_dt(positive_or(cfg.dt, defaults.dt))
        .with_tau(positive_or(cfg.tau, defaults.tau))
        .with_t0(positive_or(cfg.t0, defaults.t0))
        .with_tf(positive_or(cfg.tf, defaults.tf))
        .with_ngen(ngen)
        .with_exponential(cfg.exponential != 0);
    let cs = CSurface::point(f, user, n_atoms);
    match SamdSession::new(samd, pos, vel, &cs) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleSamd { session, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `r` is 3N. `out` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_samd_step(
    session: *mut RgsaddleSamd,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    r: *const f64,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    if r.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let draw = Array1::from(unsafe { slice::from_raw_parts(r, dof) }.to_vec());
    let cs = CSurface::point(f, user, session.n_atoms);
    match session.session.step(&cs, draw.view()) {
        Ok(report) => {
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = 0;
            out.evaluations = cs.evaluation_rows();
            out.max_force = report.kinetic;
            out.ci_index = -1;
            out.iteration = 0;
            out.curvature = report.temperature;
            out.rotations = 0;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `out` must hold `3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_samd_position(
    session: *const RgsaddleSamd,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let Some(dof) = f64_len(&[3, session.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, session.session.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `session` must come from [`rgsaddle_samd_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_samd_free(session: *mut RgsaddleSamd) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

/// # Safety
/// `position` is 3N, `masses` is N. Nonzero `proj_trans` / `proj_rot`
/// hang fix_translation / fix_rotation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_create(
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    proj_trans: i32,
    proj_rot: i32,
) -> *mut RgsaddlePes {
    if position.is_null() || masses.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    match CartesianPes::with_proj(x, m, proj_trans != 0, proj_rot != 0) {
        Ok(pes) => Box::into_raw(Box::new(RgsaddlePes { pes, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `out` is 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_position(pes: *const RgsaddlePes, out: *mut f64) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, pes.pes.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `d` is 3N. Surface is one image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_kick(
    pes: *mut RgsaddlePes,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    d: *const f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    if d.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &mut *pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let dx = Array1::from(unsafe { slice::from_raw_parts(d, dof) }.to_vec());
    let cs = CSurface::point(f, user, pes.n_atoms);
    match pes.pes.kick(&cs, dx.view()) {
        Ok(_) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `update` is 0 = BFGS, 1 = TS-BFGS.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_set_hess_update(pes: *mut RgsaddlePes, update: i32) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::HessUpdate::try_from_abi(update) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*pes).pes.set_update(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `v` and `out` are 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_project(
    pes: *const RgsaddlePes,
    v: *const f64,
    out: *mut f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if v.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let v = Array1::from(unsafe { slice::from_raw_parts(v, dof) }.to_vec());
    let p = pes.pes.project(&v);
    unsafe { write_doubles(out, dof, p.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `v` and `out` are 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_retract(
    pes: *const RgsaddlePes,
    v: *const f64,
    out: *mut f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if v.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let v = Array1::from(unsafe { slice::from_raw_parts(v, dof) }.to_vec());
    let y = pes.pes.retract(&v);
    unsafe { write_doubles(out, dof, y.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `x_to`, `v`, and `out` are 3N.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_transport(
    pes: *const RgsaddlePes,
    x_to: *const f64,
    v: *const f64,
    out: *mut f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if x_to.is_null() || v.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let x_from = pes.pes.position().to_owned();
    let x_to = Array1::from(unsafe { slice::from_raw_parts(x_to, dof) }.to_vec());
    let v = Array1::from(unsafe { slice::from_raw_parts(v, dof) }.to_vec());
    let t = pes.pes.transport(&x_from, &x_to, &v);
    unsafe { write_doubles(out, dof, t.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `pes` must come from [`rgsaddle_pes_create`], freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pes_free(pes: *mut RgsaddlePes) {
    if !pes.is_null() {
        drop(unsafe { Box::from_raw(pes) });
    }
}

/// # Safety
/// `position` is 3N, `masses` is N. `cons` is copied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_create(
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
) -> *mut RgsaddleInternalPes {
    if position.is_null() || masses.is_null() || cons.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let chart = unsafe { &*cons };
    if chart.n_atoms != n_atoms {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    match InternalPes::new(x, m, chart.cons.clone()) {
        Ok(pes) => Box::into_raw(Box::new(RgsaddleInternalPes { pes, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `dummies` is 3 * n_dummy. `cons` covers n_atoms + n_dummy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_create_dummies(
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    cons: *const RgsaddleConstraints,
    n_dummy: i64,
    dummies: *const f64,
) -> *mut RgsaddleInternalPes {
    if position.is_null()
        || masses.is_null()
        || cons.is_null()
        || dummies.is_null()
        || n_atoms < 1
        || n_dummy < 1
    {
        return std::ptr::null_mut();
    }
    let chart = unsafe { &*cons };
    let Some(n_total) = n_atoms.checked_add(n_dummy) else {
        return std::ptr::null_mut();
    };
    if chart.n_atoms != n_total {
        return std::ptr::null_mut();
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_mass) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n_mass) }.to_vec());
    let Some(dummy_dof) = f64_len(&[3, n_dummy]) else {
        return std::ptr::null_mut();
    };
    let d = Array1::from(unsafe { slice::from_raw_parts(dummies, dummy_dof) }.to_vec());
    match InternalPes::with_dummies(x, m, chart.cons.clone(), d) {
        Ok(pes) => Box::into_raw(Box::new(RgsaddleInternalPes { pes, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `position` is 3N, `masses` is N. `bonds` is 2 * n_bonds when
/// n_bonds > 0, else NULL. Same for angles (3) and dihedrals (4).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_create_from_find(
    n_atoms: i64,
    position: *const f64,
    masses: *const f64,
    n_bonds: i64,
    bonds: *const i64,
    n_angles: i64,
    angles: *const i64,
    n_dihedrals: i64,
    dihedrals: *const i64,
) -> *mut RgsaddleInternalPes {
    if position.is_null() || masses.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    if n_bonds < 0 || n_angles < 0 || n_dihedrals < 0 {
        return std::ptr::null_mut();
    }
    if n_bonds > 0 && bonds.is_null() {
        return std::ptr::null_mut();
    }
    if n_angles > 0 && angles.is_null() {
        return std::ptr::null_mut();
    }
    if n_dihedrals > 0 && dihedrals.is_null() {
        return std::ptr::null_mut();
    }
    let Some(n) = f64_len(&[n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return std::ptr::null_mut();
    };
    let Some(n_bond) = f64_len(&[n_bonds]) else {
        return std::ptr::null_mut();
    };
    let Some(bond_len) = f64_len(&[2, n_bonds]) else {
        return std::ptr::null_mut();
    };
    let Some(n_angle) = f64_len(&[n_angles]) else {
        return std::ptr::null_mut();
    };
    let Some(angle_len) = f64_len(&[3, n_angles]) else {
        return std::ptr::null_mut();
    };
    let Some(n_dihedral) = f64_len(&[n_dihedrals]) else {
        return std::ptr::null_mut();
    };
    let Some(dihedral_len) = f64_len(&[4, n_dihedrals]) else {
        return std::ptr::null_mut();
    };
    let mut bond_v = Vec::with_capacity(n_bond);
    if n_bonds > 0 {
        let raw = unsafe { slice::from_raw_parts(bonds, bond_len) };
        for chunk in raw.as_chunks::<2>().0 {
            let (Some(a), Some(b)) = (atom_index(chunk[0]), atom_index(chunk[1])) else {
                return std::ptr::null_mut();
            };
            bond_v.push([a, b]);
        }
    }
    let mut angle_v = Vec::with_capacity(n_angle);
    if n_angles > 0 {
        let raw = unsafe { slice::from_raw_parts(angles, angle_len) };
        for chunk in raw.as_chunks::<3>().0 {
            let (Some(a), Some(b), Some(c)) = (
                atom_index(chunk[0]),
                atom_index(chunk[1]),
                atom_index(chunk[2]),
            ) else {
                return std::ptr::null_mut();
            };
            angle_v.push([a, b, c]);
        }
    }
    let mut dih_v = Vec::with_capacity(n_dihedral);
    if n_dihedrals > 0 {
        let raw = unsafe { slice::from_raw_parts(dihedrals, dihedral_len) };
        for chunk in raw.as_chunks::<4>().0 {
            let (Some(a), Some(b), Some(c), Some(d)) = (
                atom_index(chunk[0]),
                atom_index(chunk[1]),
                atom_index(chunk[2]),
                atom_index(chunk[3]),
            ) else {
                return std::ptr::null_mut();
            };
            dih_v.push([a, b, c, d]);
        }
    }
    let found = crate::vocn::Found::from_parts(bond_v, angle_v, dih_v);
    let x = Array1::from(unsafe { slice::from_raw_parts(position, dof) }.to_vec());
    let m = Array1::from(unsafe { slice::from_raw_parts(masses, n) }.to_vec());
    match InternalPes::from_find(x, m, &found) {
        Ok(pes) => Box::into_raw(Box::new(RgsaddleInternalPes { pes, n_atoms })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `x` is 3N, `out` is 3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_place_perp_dummy(
    n_atoms: i64,
    x: *const f64,
    i: i64,
    j: i64,
    out: *mut f64,
) -> i32 {
    if x.is_null() || out.is_null() || n_atoms < 2 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(dof) = f64_len(&[3, n_atoms]) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let pos = Array1::from(unsafe { slice::from_raw_parts(x, dof) }.to_vec());
    match crate::place_perp_dummy(pos.view(), i as usize, j as usize) {
        Ok(r) => {
            let dst = unsafe { slice::from_raw_parts_mut(out, 3) };
            dst[0] = r[0];
            dst[1] = r[1];
            dst[2] = r[2];
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `out` is one i64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_n_int(
    pes: *const RgsaddleInternalPes,
    out: *mut i64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { *out = (*pes).pes.n_int() as i64 };
    RGSADDLE_OK
}

/// # Safety
/// `out` holds n_int doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_internals(
    pes: *const RgsaddleInternalPes,
    out: *mut f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let q = match pes.pes.internals() {
        Ok(q) => q,
        Err(e) => return status_of(&e),
    };
    unsafe { write_doubles(out, q.len(), q.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `out` holds 3N doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_position(
    pes: *const RgsaddleInternalPes,
    out: *mut f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    unsafe { write_doubles(out, dof, pes.pes.position().iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// `dq` is n_int. Surface is one image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_kick(
    pes: *mut RgsaddleInternalPes,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    dq: *const f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    if dq.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &mut *pes };
    let nint = pes.pes.n_int();
    let q = Array1::from(unsafe { slice::from_raw_parts(dq, nint) }.to_vec());
    let cs = CSurface::point(f, user, pes.n_atoms);
    match pes.pes.kick(&cs, q.view()) {
        Ok(_) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// # Safety
/// `update` is 0 = BFGS, 1 = TS-BFGS.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_set_hess_update(
    pes: *mut RgsaddleInternalPes,
    update: i32,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(kind) = crate::HessUpdate::try_from_abi(update) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*pes).pes.set_update(kind) };
    RGSADDLE_OK
}

/// # Safety
/// `g_cart` is 3N, `out` is n_int.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_grad(
    pes: *const RgsaddleInternalPes,
    g_cart: *const f64,
    out: *mut f64,
) -> i32 {
    if pes.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if g_cart.is_null() || out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pes = unsafe { &*pes };
    let Some(dof) = f64_len(&[3, pes.n_atoms]) else {
        return RGSADDLE_SHAPE;
    };
    let g = Array1::from(unsafe { slice::from_raw_parts(g_cart, dof) }.to_vec());
    let gint = match pes.pes.internals_grad(g.view()) {
        Ok(q) => q,
        Err(e) => return status_of(&e),
    };
    unsafe { write_doubles(out, gint.len(), gint.iter().copied()) };
    RGSADDLE_OK
}

/// # Safety
/// Freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_internal_pes_free(pes: *mut RgsaddleInternalPes) {
    if !pes.is_null() {
        drop(unsafe { Box::from_raw(pes) });
    }
}

/// # Safety
/// `cell` is 9 doubles, row-major. `applied` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_niggli_reduce(
    cell: *mut f64,
    angle_threshold: f64,
    applied: *mut i32,
) -> i32 {
    if cell.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let sl = unsafe { slice::from_raw_parts_mut(cell, 9) };
    let mut arr = [0.0; 9];
    arr.copy_from_slice(sl);
    match crate::niggli_reduce_cell(&mut arr, angle_threshold) {
        Ok(did) => {
            sl.copy_from_slice(&arr);
            if !applied.is_null() {
                unsafe { *applied = if did { 1 } else { 0 } };
            }
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

#[cfg(test)]
mod constraints_abi_tests {
    use super::*;
    use rgmin::vecops::nrm2;

    fn water() -> [f64; 9] {
        [0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0]
    }

    fn stamped_cfg() -> RgsaddleConstraintsConfig {
        RgsaddleConstraintsConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
        }
    }

    #[test]
    fn constraints_abi_com_kills_a_translation() {
        let x = water();
        let cfg = stamped_cfg();
        let cons = unsafe { rgsaddle_constraints_create(&cfg, 3) };
        assert!(!cons.is_null());
        assert_eq!(
            unsafe { rgsaddle_constraints_fix_com(cons, x.as_ptr()) },
            RGSADDLE_OK
        );
        let mut r = f64::NAN;
        assert_eq!(
            unsafe { rgsaddle_constraints_residual_norm(cons, x.as_ptr(), &mut r) },
            RGSADDLE_OK
        );
        assert!(r < 1e-14, "r={r}");

        let shift = [0.1; 9];
        let mut out = [0.0; 9];
        assert_eq!(
            unsafe {
                rgsaddle_constraints_project(cons, x.as_ptr(), shift.as_ptr(), out.as_mut_ptr())
            },
            RGSADDLE_OK
        );
        let n = nrm2(Array1::from(out.to_vec()).view());
        assert!(n < 1e-12, "projected translation {n}");
        unsafe { rgsaddle_constraints_free(cons) };
    }

    extern "C" fn well_cb(_user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        unsafe {
            let req = &mut *req;
            let Some(n) = f64_len(&[3, req.n_atoms]) else {
                return RGSADDLE_SHAPE;
            };
            let pos = slice::from_raw_parts(req.positions, n);
            let e = req.energies;
            let g = slice::from_raw_parts_mut(req.gradients, n);
            let t = pos[0];
            *e = (t * t - 1.0).powi(2);
            for gi in g.iter_mut() {
                *gi = 0.0;
            }
            g[0] = 4.0 * t * (t * t - 1.0);
        }
        0
    }

    #[test]
    fn sella_min_create_on_keeps_a_fixed_com() {
        let x = water();
        let masses = [1.0, 1.0, 1.0];
        let cfg_c = stamped_cfg();
        let cons = unsafe { rgsaddle_constraints_create(&cfg_c, 3) };
        assert!(!cons.is_null());
        assert_eq!(
            unsafe { rgsaddle_constraints_fix_com(cons, x.as_ptr()) },
            RGSADDLE_OK
        );
        let cfg = RgsaddleSellaMinConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
        };
        let sess =
            unsafe { rgsaddle_sella_min_create_on(&cfg, 3, x.as_ptr(), masses.as_ptr(), cons) };
        assert!(!sess.is_null());
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        assert_eq!(
            unsafe {
                rgsaddle_sella_min_step(sess, Some(well_cb), std::ptr::null_mut(), &mut report)
            },
            RGSADDLE_OK
        );
        let mut y = [0.0; 9];
        assert_eq!(
            unsafe { rgsaddle_sella_min_position(sess, y.as_mut_ptr()) },
            RGSADDLE_OK
        );
        let c0 = [
            (x[0] + x[3] + x[6]) / 3.0,
            (x[1] + x[4] + x[7]) / 3.0,
            (x[2] + x[5] + x[8]) / 3.0,
        ];
        let c1 = [
            (y[0] + y[3] + y[6]) / 3.0,
            (y[1] + y[4] + y[7]) / 3.0,
            (y[2] + y[5] + y[8]) / 3.0,
        ];
        assert!(
            (c0[0] - c1[0]).abs() < 1e-8
                && (c0[1] - c1[1]).abs() < 1e-8
                && (c0[2] - c1[2]).abs() < 1e-8,
            "COM drifted {c0:?} -> {c1:?}"
        );
        unsafe {
            rgsaddle_sella_min_free(sess);
            rgsaddle_constraints_free(cons);
        }
    }

    #[test]
    fn internal_pes_abi_from_find_h2o_n_int_matches() {
        let x = water();
        let masses = [16.0, 1.0, 1.0];
        let bonds = [0i64, 1, 0, 2];
        let angles = [1i64, 0, 2];
        let pes = unsafe {
            rgsaddle_internal_pes_create_from_find(
                3,
                x.as_ptr(),
                masses.as_ptr(),
                2,
                bonds.as_ptr(),
                1,
                angles.as_ptr(),
                0,
                std::ptr::null(),
            )
        };
        assert!(!pes.is_null());
        let mut nint = 0i64;
        assert_eq!(
            unsafe { rgsaddle_internal_pes_n_int(pes, &mut nint) },
            RGSADDLE_OK
        );
        assert_eq!(nint, 3);
        let mut q = [0.0; 3];
        assert_eq!(
            unsafe { rgsaddle_internal_pes_internals(pes, q.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(q.iter().all(|v| v.is_finite()));
        unsafe { rgsaddle_internal_pes_free(pes) };
        let empty = unsafe {
            rgsaddle_internal_pes_create_from_find(
                3,
                x.as_ptr(),
                masses.as_ptr(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            )
        };
        assert!(empty.is_null());
    }

    #[test]
    fn internal_pes_abi_kick_moves_the_com() {
        let x = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let masses = [1.0, 1.0];
        let cfg = stamped_cfg();
        let cons = unsafe { rgsaddle_constraints_create(&cfg, 2) };
        assert!(!cons.is_null());
        assert_eq!(
            unsafe { rgsaddle_constraints_fix_com(cons, x.as_ptr()) },
            RGSADDLE_OK
        );
        let pes = unsafe { rgsaddle_internal_pes_create(2, x.as_ptr(), masses.as_ptr(), cons) };
        assert!(!pes.is_null());
        let mut nint = 0i64;
        assert_eq!(
            unsafe { rgsaddle_internal_pes_n_int(pes, &mut nint) },
            RGSADDLE_OK
        );
        assert_eq!(nint, 3);
        let dq = [0.2, 0.0, 0.0];
        assert_eq!(
            unsafe {
                rgsaddle_internal_pes_kick(pes, Some(well_cb), std::ptr::null_mut(), dq.as_ptr())
            },
            RGSADDLE_OK
        );
        let mut y = [0.0; 6];
        assert_eq!(
            unsafe { rgsaddle_internal_pes_position(pes, y.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!((y[0] - 0.2).abs() < 1e-10, "{y:?}");
        assert!((y[3] - 0.2).abs() < 1e-10, "{y:?}");
        assert_eq!(
            unsafe { rgsaddle_internal_pes_set_hess_update(pes, 0) },
            RGSADDLE_OK
        );
        assert_eq!(
            unsafe { rgsaddle_internal_pes_set_hess_update(pes, 99) },
            RGSADDLE_INVALID_PARAMETER
        );
        let g_cart = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut gint = [0.0; 3];
        assert_eq!(
            unsafe { rgsaddle_internal_pes_grad(pes, g_cart.as_ptr(), gint.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(gint.iter().all(|v| v.is_finite()));
        let min_cfg = RgsaddleSellaMinConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            delta: 0.1,
            force_tol: 0.05,
            force_gate: crate::ForceGate::MaxForceOnAtom.to_abi(),
        };
        let sess = unsafe {
            rgsaddle_sella_min_create_internal(&min_cfg, 2, x.as_ptr(), masses.as_ptr(), cons)
        };
        assert!(!sess.is_null());
        let cell = [3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0];
        let mask = [1, 0, 0, 0, 0, 0, 0, 0, 0];
        let cell_sess = unsafe {
            rgsaddle_sella_min_create_cell(
                &min_cfg,
                2,
                x.as_ptr(),
                masses.as_ptr(),
                cell.as_ptr(),
                mask.as_ptr(),
            )
        };
        assert!(!cell_sess.is_null());
        let cint = unsafe {
            rgsaddle_sella_min_create_cell_internal(
                &min_cfg,
                2,
                x.as_ptr(),
                masses.as_ptr(),
                cons,
                cell.as_ptr(),
                mask.as_ptr(),
            )
        };
        assert!(!cint.is_null());
        unsafe {
            rgsaddle_sella_min_free(sess);
            rgsaddle_sella_min_free(cell_sess);
            rgsaddle_sella_min_free(cint);
            rgsaddle_internal_pes_free(pes);
            rgsaddle_constraints_free(cons);
        }
        assert!(
            unsafe {
                rgsaddle_internal_pes_create(2, x.as_ptr(), masses.as_ptr(), std::ptr::null())
            }
            .is_null()
        );
        assert!(
            unsafe {
                rgsaddle_sella_min_create_cell(
                    &min_cfg,
                    2,
                    x.as_ptr(),
                    masses.as_ptr(),
                    std::ptr::null(),
                    mask.as_ptr(),
                )
            }
            .is_null()
        );
    }

    #[test]
    fn perp_dummy_abi_is_off_the_bond() {
        let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut d = [0.0; 3];
        assert_eq!(
            unsafe { rgsaddle_place_perp_dummy(2, x.as_ptr(), 0, 1, d.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!((d[1].abs() + d[2].abs()) > 0.5);
        assert_eq!(
            unsafe { rgsaddle_place_perp_dummy(2, x.as_ptr(), 0, 0, d.as_mut_ptr()) },
            RGSADDLE_SHAPE
        );
    }

    #[test]
    fn niggli_abi_rewrites_a_skewed_cell() {
        let mut cell = [1.0, 0.0, 0.0, 0.9, 0.15, 0.0, 0.4, 0.5, 1.0];
        let mut applied = 0i32;
        assert_eq!(
            unsafe { rgsaddle_niggli_reduce(cell.as_mut_ptr(), 20.0, &mut applied) },
            RGSADDLE_OK
        );
        assert_eq!(applied, 1);
        assert_eq!(
            unsafe { rgsaddle_niggli_reduce(std::ptr::null_mut(), 20.0, &mut applied) },
            RGSADDLE_INVALID_PARAMETER
        );
    }

    #[test]
    fn constraints_abi_unknown_or_null_refuses_create() {
        let cfg = stamped_cfg();
        assert!(unsafe { rgsaddle_constraints_create(std::ptr::null(), 3) }.is_null());
        assert!(unsafe { rgsaddle_constraints_create(&cfg, 0) }.is_null());
        let bad = RgsaddleConstraintsConfig {
            version: RgsaddleVersion {
                major: 99,
                minor: 0,
            },
            flags: 0,
        };
        assert!(unsafe { rgsaddle_constraints_create(&bad, 3) }.is_null());
    }

    #[test]
    fn pes_abi_proj_trans_kills_a_translation() {
        let x = [0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0];
        let masses = [16.0, 1.0, 1.0];
        let pes = unsafe { rgsaddle_pes_create(3, x.as_ptr(), masses.as_ptr(), 1, 1) };
        assert!(!pes.is_null());
        let v = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut p = [0.0; 9];
        assert_eq!(
            unsafe { rgsaddle_pes_project(pes, v.as_ptr(), p.as_mut_ptr()) },
            RGSADDLE_OK
        );
        let n = p.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(n < 1e-10, "translation survived: {p:?}");
        let mut step = [0.0; 9];
        step[0] = 0.2;
        step[4] = -0.15;
        step[8] = 0.05;
        let mut y = [0.0; 9];
        assert_eq!(
            unsafe { rgsaddle_pes_retract(pes, step.as_ptr(), y.as_mut_ptr()) },
            RGSADDLE_OK
        );
        let c0 = [
            (x[0] + x[3] + x[6]) / 3.0,
            (x[1] + x[4] + x[7]) / 3.0,
            (x[2] + x[5] + x[8]) / 3.0,
        ];
        let c1 = [
            (y[0] + y[3] + y[6]) / 3.0,
            (y[1] + y[4] + y[7]) / 3.0,
            (y[2] + y[5] + y[8]) / 3.0,
        ];
        assert!((c0[0] - c1[0]).abs() < 1e-10);
        assert!((c0[1] - c1[1]).abs() < 1e-10);
        assert!((c0[2] - c1[2]).abs() < 1e-10);
        let mut t = [0.0; 9];
        assert_eq!(
            unsafe { rgsaddle_pes_transport(pes, y.as_ptr(), p.as_ptr(), t.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(t.iter().all(|v| v.is_finite()));
        let mut d = [0.0; 9];
        d[0] = 0.05;
        assert_eq!(
            unsafe { rgsaddle_pes_kick(pes, Some(well_cb), std::ptr::null_mut(), d.as_ptr()) },
            RGSADDLE_OK
        );
        let mut pos = [0.0; 9];
        assert_eq!(
            unsafe { rgsaddle_pes_position(pes, pos.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!((pos[0] - 0.05).abs() < 1e-12);
        assert_eq!(unsafe { rgsaddle_pes_set_hess_update(pes, 0) }, RGSADDLE_OK);
        assert_eq!(
            unsafe { rgsaddle_pes_set_hess_update(pes, 99) },
            RGSADDLE_INVALID_PARAMETER
        );
        unsafe { rgsaddle_pes_free(pes) };
        assert!(unsafe { rgsaddle_pes_create(3, x.as_ptr(), std::ptr::null(), 1, 0) }.is_null());
        assert!(unsafe { rgsaddle_pes_create(0, x.as_ptr(), masses.as_ptr(), 1, 1) }.is_null());
    }
}

#[cfg(test)]
mod samd_abi_tests {
    use super::*;

    extern "C" fn well_cb(_user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        unsafe {
            let req = &mut *req;
            let Some(n) = f64_len(&[3, req.n_atoms]) else {
                return RGSADDLE_SHAPE;
            };
            let pos = slice::from_raw_parts(req.positions, n);
            let e = req.energies;
            let g = slice::from_raw_parts_mut(req.gradients, n);
            *e = pos[0] * pos[0];
            for gi in g.iter_mut() {
                *gi = 0.0;
            }
            g[0] = 2.0 * pos[0];
        }
        0
    }

    #[test]
    fn samd_abi_step_is_finite() {
        let n_atoms = 2i64;
        let x = [0.4, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v0 = [0.3, 0.0, 0.0, 0.0, 0.0, 0.0];
        let r = [0.2, 0.1, 0.0, 0.0, 0.0, 0.0];
        let cfg = RgsaddleSamdConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            dt: 0.1,
            tau: 1.0,
            t0: 1.0,
            tf: 0.1,
            ngen: 8,
            exponential: 0,
        };
        let sess = unsafe {
            rgsaddle_samd_create(
                &cfg,
                n_atoms,
                x.as_ptr(),
                v0.as_ptr(),
                Some(well_cb),
                std::ptr::null_mut(),
            )
        };
        assert!(!sess.is_null());
        let mut report = RgsaddleReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            flags: 0,
            status: 0,
            evaluations: 0,
            max_force: 0.0,
            ci_index: 0,
            iteration: 0,
            curvature: 0.0,
            rotations: 0,
        };
        assert_eq!(
            unsafe {
                rgsaddle_samd_step(
                    sess,
                    Some(well_cb),
                    std::ptr::null_mut(),
                    r.as_ptr(),
                    &mut report,
                )
            },
            RGSADDLE_OK
        );
        assert!(report.max_force.is_finite());
        let mut y = [0.0; 6];
        assert_eq!(
            unsafe { rgsaddle_samd_position(sess, y.as_mut_ptr()) },
            RGSADDLE_OK
        );
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(
            unsafe {
                rgsaddle_samd_create(
                    std::ptr::null(),
                    n_atoms,
                    x.as_ptr(),
                    v0.as_ptr(),
                    Some(well_cb),
                    std::ptr::null_mut(),
                )
            }
            .is_null()
        );
        unsafe { rgsaddle_samd_free(sess) };
    }
}

/// # Safety
/// `session` is a live minimum-mode session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_force_gate(
    session: *mut RgsaddleMinMode,
    gate: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Some(gate) = force_gate_of(gate) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*session).session.set_force_gate(gate) };
    RGSADDLE_OK
}

/// # Safety
/// `band` is a live band session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_force_gate(band: *mut RgsaddleBand, gate: i32) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let Some(gate) = force_gate_of(gate) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe { (*band).session.set_force_gate(gate) };
    RGSADDLE_OK
}

/// # Safety
/// `band` is a live session or null. `enabled` is 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_highs(band: *mut RgsaddleBand, enabled: i32) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    if enabled != 0 && enabled != 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { (*band).session.set_highs(enabled == 1) };
    RGSADDLE_OK
}

/// Install the per-image exponential metric on the band solver
/// (Packwood 2016; ODE12r-Exp of Makri 2019 with method 4). `mu <= 0`
/// asks rgmin to estimate the energy scale on the first step. `a`,
/// `c_stab` and `r_cut_factor` at or below zero take the defaults 3,
/// 0.1 and 2. Refused on a solid-state band and on single-atom images.
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_exp_precon(
    band: *mut RgsaddleBand,
    a: f64,
    c_stab: f64,
    mu: f64,
    r_cut_factor: f64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let defaults = crate::ExpBandPrecon::default();
    let pick = |v: f64, d: f64| if v > 0.0 && v.is_finite() { v } else { d };
    let precon = crate::ExpBandPrecon::default()
        .with_a(pick(a, defaults.a))
        .with_c_stab(pick(c_stab, defaults.c_stab))
        .with_mu(if mu > 0.0 && mu.is_finite() {
            Some(mu)
        } else {
            None
        })
        .with_r_cut_factor(pick(r_cut_factor, defaults.r_cut_factor));
    match unsafe { (*band).session.set_exp_precon(precon) } {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Per-atom fixed mask of a band (ABI minor 39): `n_atoms` bytes, 1
/// for a fixed atom and 0 for a free one. See
/// [`crate::BandSession::set_fixed_atoms`].
///
/// # Safety
/// `band` is a live session or null. `mask` is null or addresses
/// `n_atoms` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_fixed_atoms(
    band: *mut RgsaddleBand,
    mask: *const u8,
    n_atoms: i64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let band = unsafe { &mut *band };
    if mask.is_null() || n_atoms != band.n_atoms {
        return RGSADDLE_SHAPE;
    }
    let Some(fixed) = (unsafe { fixed_mask(mask, n_atoms) }) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    match band.session.set_fixed_atoms(fixed) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Zoom-NEB on the band (ABI minor 31); `enabled` 0 clears it.
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_zoom(
    band: *mut RgsaddleBand,
    enabled: i32,
    alpha: f64,
    offset: i64,
    after: f64,
    stability: i64,
    cubic: i32,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let (offset, stability) = (usize::try_from(offset), usize::try_from(stability));
    let zoom = match (enabled, cubic, offset, stability) {
        (0, ..) => None,
        (1, 0 | 1, Ok(offset), Ok(stability)) => Some(
            crate::ZoomConfig::default()
                .with_alpha(alpha)
                .with_offset(offset)
                .with_after(after)
                .with_stability(stability)
                .with_cubic(cubic == 1),
        ),
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    let band = unsafe { &mut *band };
    // The header promises a refusal for a non-uniform spring, so the
    // live springs the Rust zoom accepts stay refused here.
    if zoom.is_some() && !matches!(band.session.spring(), SpringKind::Uniform { .. }) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    match band.session.set_zoom(zoom) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Zoom-NEB that also accepts a live Onsager-Machlup spring.
///
/// The arguments match [`rgsaddle_band_set_zoom`]. A uniform spring
/// and [`SpringKind::OnsagerMachlupLive`] are accepted. A weighted
/// list and every other non-uniform spring return
/// [`RGSADDLE_INVALID_PARAMETER`]. [`rgsaddle_band_set_zoom`] still
/// refuses every non-uniform spring. `enabled` 0 clears the zoom.
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_zoom_live(
    band: *mut RgsaddleBand,
    enabled: i32,
    alpha: f64,
    offset: i64,
    after: f64,
    stability: i64,
    cubic: i32,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let (offset, stability) = (usize::try_from(offset), usize::try_from(stability));
    let zoom = match (enabled, cubic, offset, stability) {
        (0, ..) => None,
        (1, 0 | 1, Ok(offset), Ok(stability)) => Some(
            crate::ZoomConfig::default()
                .with_alpha(alpha)
                .with_offset(offset)
                .with_after(after)
                .with_stability(stability)
                .with_cubic(cubic == 1),
        ),
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    let band = unsafe { &mut *band };
    if zoom.is_some()
        && !matches!(
            band.session.spring(),
            SpringKind::Uniform { .. } | SpringKind::OnsagerMachlupLive { .. }
        )
    {
        return RGSADDLE_INVALID_PARAMETER;
    }
    match band.session.set_zoom(zoom) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Simplified string method on the band (ABI minor 44); `enabled` 0
/// clears it and `scheme` is an `rgsaddle_reparametrization_t`.
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_string(
    band: *mut RgsaddleBand,
    enabled: i32,
    scheme: i32,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let string = match enabled {
        0 => None,
        1 => match crate::Reparametrization::from_abi(scheme) {
            Some(reparam) => Some(crate::StringConfig::default().with_reparametrization(reparam)),
            None => return RGSADDLE_INVALID_PARAMETER,
        },
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    match unsafe { (*band).session.set_string(string) } {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Phase discriminant for growing string in the growing phase (ABI minor 44).
pub const RGSADDLE_GROWING_STRING_GROWING: i32 = 0;
/// Phase discriminant for growing string once joined (ABI minor 44).
pub const RGSADDLE_GROWING_STRING_JOINED: i32 = 1;

#[repr(C)]
/// Wire configuration for [`rgsaddle_growing_string_create`] (ABI minor 44).
pub struct RgsaddleGrowingStringConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags.
    pub flags: u64,
    /// Underlying band configuration.
    pub band: RgsaddleBandConfig,
    /// Target total image count (`>= 4`).
    pub n_images: i64,
    /// Frontier perpendicular force tolerance for adding a node (finite
    /// and positive).
    pub frontier_tol: f64,
    /// Minimum steps at the current fragment size before adding a node
    /// (`>= 1`).
    pub min_steps_per_node: i64,
    /// Optional cap on steps at the current fragment size (`0` for none,
    /// negative is rejected).
    pub max_steps_per_node: i64,
    /// Optional gap distance threshold for early join (`-1.0` for none,
    /// other negative and non-finite values are rejected).
    pub join_tol: f64,
    /// Equal arc-length reparametrization (`rgsaddle_reparametrization_t`).
    pub reparametrization: i32,
    /// Force norm gate (`rgsaddle_force_gate_t`).
    pub force_gate: i32,
}

/// Opaque handle to a [` crate::GrowingStringSession `] (ABI minor 44).
pub struct RgsaddleGrowingString {
    session: crate::GrowingStringSession,
    n_atoms: i64,
    per_image: bool,
    climbing_request: bool,
    nodes_added: i64,
}

/// Fill `out` with the default [`RgsaddleGrowingStringConfig`] (ABI minor 44).
///
/// # Safety
/// `out` must be a valid pointer or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_config_default(
    out: *mut RgsaddleGrowingStringConfig,
) -> i32 {
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let defaults = crate::GrowingStringConfig::default();
    let band_defaults = crate::BandConfig::default();
    let cfg = RgsaddleGrowingStringConfig {
        version: RgsaddleVersion {
            major: RGSADDLE_ABI_MAJOR,
            minor: RGSADDLE_ABI_MINOR,
        },
        flags: 0,
        band: RgsaddleBandConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: RGSADDLE_BAND_CI_AFTER
                | RGSADDLE_BAND_NO_MIN_MODE
                | RGSADDLE_BAND_SPLINE_REPARAM
                | RGSADDLE_BAND_STRING,
            tangent: 1,
            spring: 0,
            projection: 1,
            method: 0,
            spring_k: 5.0,
            spring_ks: std::ptr::null(),
            ci_trigger_factor: 0.0,
            ci_trigger_force: 0.5,
            cell: std::ptr::null(),
            force_tol: band_defaults.force_tol,
            max_move: band_defaults.max_move,
            memory: 20,
        },
        n_images: defaults.n_images as i64,
        frontier_tol: defaults.frontier_tol,
        min_steps_per_node: defaults.min_steps_per_node as i64,
        max_steps_per_node: 0,
        join_tol: -1.0,
        reparametrization: crate::Reparametrization::NotAKnot.to_abi(),
        force_gate: defaults.force_gate.to_abi(),
    };
    unsafe { *out = cfg };
    RGSADDLE_OK
}

/// `len` when a slice of that many doubles stays within the `isize::MAX`
/// bytes that [`slice::from_raw_parts`] allows.
fn f64_slice_len(len: usize) -> Option<usize> {
    len.checked_mul(std::mem::size_of::<f64>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .map(|_| len)
}

/// Open a [`RgsaddleGrowingString`] between `reactant` and `product` (ABI minor 44).
///
/// Returns NULL when `3 * n_atoms` doubles, or `n_images * 3 * n_atoms`
/// doubles for the whole string, do not fit in an `isize::MAX` byte
/// allocation.
///
/// # Safety
/// `config`, `reactant`, and `product` must be valid for `3 * n_atoms`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_create(
    config: *const RgsaddleGrowingStringConfig,
    n_atoms: i64,
    reactant: *const f64,
    product: *const f64,
) -> *mut RgsaddleGrowingString {
    if config.is_null() || reactant.is_null() || product.is_null() || n_atoms < 1 {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { &*config };
    if cfg.version.major != RGSADDLE_ABI_MAJOR || cfg.n_images < 4 {
        return std::ptr::null_mut();
    }
    let Some(dof) = usize::try_from(n_atoms)
        .ok()
        .and_then(|atoms| atoms.checked_mul(3))
        .and_then(f64_slice_len)
    else {
        return std::ptr::null_mut();
    };
    if usize::try_from(cfg.n_images)
        .ok()
        .and_then(|images| images.checked_mul(dof))
        .and_then(f64_slice_len)
        .is_none()
    {
        return std::ptr::null_mut();
    }
    let Some(parsed) = (unsafe { parse_band_config(&cfg.band, cfg.n_images, dof, None) }) else {
        return std::ptr::null_mut();
    };
    if parsed.method == 2 {
        return std::ptr::null_mut();
    }
    let Some(reparam) = crate::Reparametrization::from_abi(cfg.reparametrization) else {
        return std::ptr::null_mut();
    };
    let Some(gate) = force_gate_of(cfg.force_gate) else {
        return std::ptr::null_mut();
    };
    if !(cfg.frontier_tol.is_finite() && cfg.frontier_tol > 0.0) || cfg.min_steps_per_node < 1 {
        return std::ptr::null_mut();
    }
    let max_steps = match cfg.max_steps_per_node {
        0 => None,
        steps if steps > 0 => Some(steps as usize),
        _ => return std::ptr::null_mut(),
    };
    let join_tol = if cfg.join_tol == -1.0 {
        None
    } else if cfg.join_tol.is_finite() && cfg.join_tol >= 0.0 {
        Some(cfg.join_tol)
    } else {
        return std::ptr::null_mut();
    };
    let band_cfg = parsed
        .config
        .with_string(crate::StringConfig::default().with_reparametrization(reparam));
    let gsm_cfg = crate::GrowingStringConfig::default()
        .with_band(band_cfg)
        .with_n_images(cfg.n_images as usize)
        .with_frontier_tol(cfg.frontier_tol)
        .with_min_steps_per_node(cfg.min_steps_per_node as usize)
        .with_max_steps_per_node(max_steps)
        .with_join_tol(join_tol)
        .with_force_gate(gate);

    let r_slice = unsafe { slice::from_raw_parts(reactant, dof) };
    let p_slice = unsafe { slice::from_raw_parts(product, dof) };
    let r_arr = Array1::from(r_slice.to_vec());
    let p_arr = Array1::from(p_slice.to_vec());
    match crate::GrowingStringSession::new(gsm_cfg, r_arr, p_arr) {
        Ok(session) => Box::into_raw(Box::new(RgsaddleGrowingString {
            session,
            n_atoms,
            per_image: parsed.per_image,
            climbing_request: cfg.band.version.minor >= 23,
            nodes_added: 0,
        })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Advance a [`RgsaddleGrowingString`] by one step (ABI minor 44).
///
/// # Safety
/// `session` and `out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_step(
    session: *mut RgsaddleGrowingString,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    out: *mut RgsaddleReport,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let Some(f) = surface else {
        return RGSADDLE_NULL_SURFACE;
    };
    let session = unsafe { &mut *session };
    let current_n = session.session.positions().nrows() as i64;
    let cs = CSurface {
        f,
        user,
        n_atoms: session.n_atoms,
        n_images: current_n,
        per_image: session.per_image,
        climbing_request: session.climbing_request,
        rows: Default::default(),
    };
    session.nodes_added = 0;
    match session.session.step(&cs) {
        Ok(report) => {
            let Some(evaluations) = cs.evaluation_rows_checked() else {
                return RGSADDLE_SHAPE;
            };
            let out = unsafe { &mut *out };
            stamp_report(out);
            out.status = match report.status {
                BandStatus::Running => 0,
                BandStatus::Converged => 1,
            };
            out.evaluations = evaluations;
            out.max_force = report.max_force;
            out.ci_index = match report.ci_index {
                Some(i) => i as i64,
                None => -1,
            };
            out.iteration = report.iteration as i64;
            out.curvature = 0.0;
            out.rotations = 0;
            session.nodes_added = report.nodes_added as i64;
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// Nodes the last [`rgsaddle_growing_string_step`] grew on the reactant
/// and product fragments (`0`, `1`, or `2`), or 0 for NULL and before the
/// first step (ABI minor 44).
///
/// # Safety
/// `session` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_nodes_added(
    session: *const RgsaddleGrowingString,
) -> i64 {
    if session.is_null() {
        return 0;
    }
    unsafe { (*session).nodes_added }
}

/// Active image count of a [`RgsaddleGrowingString`] (ABI minor 44).
///
/// # Safety
/// `session` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_n_images(
    session: *const RgsaddleGrowingString,
) -> i64 {
    if session.is_null() {
        return 0;
    }
    let session = unsafe { &*session };
    session.session.positions().nrows() as i64
}

/// Phase of a [`RgsaddleGrowingString`] (ABI minor 44).
///
/// # Safety
/// `session` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_phase(
    session: *const RgsaddleGrowingString,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &*session };
    match session.session.phase() {
        crate::GrowingStringPhase::Growing => RGSADDLE_GROWING_STRING_GROWING,
        crate::GrowingStringPhase::Joined => RGSADDLE_GROWING_STRING_JOINED,
    }
}

/// Copy current positions of a [`RgsaddleGrowingString`] into `out` (ABI minor 44).
///
/// # Safety
/// `out` must hold `n_images * 3 * n_atoms` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_positions(
    session: *const RgsaddleGrowingString,
    out: *mut f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let pos = session.session.positions();
    let dst = unsafe { slice::from_raw_parts_mut(out, pos.len()) };
    for (i, v) in pos.iter().enumerate() {
        dst[i] = *v;
    }
    RGSADDLE_OK
}

/// Copy current image IDs of a [`RgsaddleGrowingString`] into `out` (ABI minor 44).
///
/// # Safety
/// `out` must hold `n_images` `u64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_ids(
    session: *const RgsaddleGrowingString,
    out: *mut u64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let session = unsafe { &*session };
    let ids = session.session.ids();
    let dst = unsafe { slice::from_raw_parts_mut(out, ids.len()) };
    dst.copy_from_slice(&ids);
    RGSADDLE_OK
}

/// Set the per-atom fixed mask on a [`RgsaddleGrowingString`] (ABI minor 44).
///
/// # Safety
/// `fixed` holds `n_atoms` bytes or is null when `n_atoms == 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_set_fixed_atoms(
    session: *mut RgsaddleGrowingString,
    fixed: *const u8,
    n_atoms: i64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let session = unsafe { &mut *session };
    let mask = if n_atoms == 0 && fixed.is_null() {
        Vec::new()
    } else if n_atoms == session.n_atoms && !fixed.is_null() {
        let Some(len) = f64_len(&[n_atoms]) else {
            return RGSADDLE_SHAPE;
        };
        let raw = unsafe { slice::from_raw_parts(fixed, len) };
        if raw.iter().any(|&b| b > 1) {
            return RGSADDLE_INVALID_PARAMETER;
        }
        raw.iter().map(|&b| b != 0).collect()
    } else {
        return RGSADDLE_SHAPE;
    };
    match session.session.set_fixed_atoms(mask) {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Dynamic NEB on the band (ABI minor 65). `enabled` 0 clears it and
/// ignores `fmax` and `scale_fmax`. A non-finite threshold returns
/// `RGSADDLE_NON_FINITE`. A solid-state band, the trust-region stepper,
/// the simplified string method and free-end adaptive NEB are refused
/// and left unchanged.
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_dynamic(
    band: *mut RgsaddleBand,
    enabled: i32,
    fmax: f64,
    scale_fmax: f64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let dynamic = match enabled {
        0 => None,
        1 => Some(
            crate::DynamicNeb::default()
                .with_fmax(fmax)
                .with_scale_fmax(scale_fmax),
        ),
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    match unsafe { (*band).session.set_dynamic(dynamic) } {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Read the saddle-index certificate of a [`RgsaddleGrowingString`] (ABI minor 44).
///
/// # Safety
/// `out` must be valid, and `curvatures` must hold `capacity` doubles when `capacity > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_saddle_index(
    session: *const RgsaddleGrowingString,
    out: *mut RgsaddleSaddleIndex,
    curvatures: *mut f64,
    capacity: i64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    if capacity < 0 || (capacity > 0 && curvatures.is_null()) {
        return RGSADDLE_SHAPE;
    }
    let session = unsafe { &*session };
    let out = unsafe { &mut *out };
    out.version = RgsaddleVersion {
        major: RGSADDLE_ABI_MAJOR,
        minor: RGSADDLE_ABI_MINOR,
    };
    out.flags = 0;
    match session.session.saddle_index() {
        Some(cert) => {
            out.certified = 1;
            out.index = cert.index as i32;
            out.converged = i32::from(cert.converged);
            out.n_curvatures = cert.curvatures.len() as i32;
            out.evaluations = cert.evaluations as i64;
            out.total_evaluations = cert.evaluations as i64;
            out.escapes = 0;
            let count = cert.curvatures.len().min(capacity as usize);
            if count > 0 {
                let dst = unsafe { slice::from_raw_parts_mut(curvatures, count) };
                for (i, v) in cert.curvatures.iter().take(count).enumerate() {
                    dst[i] = *v;
                }
            }
        }
        None => {
            out.certified = 0;
            out.index = 0;
            out.converged = 0;
            out.n_curvatures = 0;
            out.evaluations = 0;
            out.total_evaluations = 0;
            out.escapes = 0;
        }
    }
    RGSADDLE_OK
}

/// Free a [`RgsaddleGrowingString`] (ABI minor 44).
///
/// # Safety
/// Pointer came from [`rgsaddle_growing_string_create`] and is freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_growing_string_free(session: *mut RgsaddleGrowingString) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

/// Enable, replace, or clear free-end adaptive NEB on a live band (ABI minor 45).
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_free_end(
    band: *mut RgsaddleBand,
    enabled: i32,
    side: i32,
    has_target_energy: i32,
    target_energy: f64,
    max_cuts: i64,
    cut_force: f64,
    energy_tol: f64,
    stability: i64,
    window_offset: i64,
    cubic: i32,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let free_end = match enabled {
        0 => None,
        1 => {
            let Some(side_enum) = crate::FreeEndSide::from_abi(side) else {
                return RGSADDLE_INVALID_PARAMETER;
            };
            if (has_target_energy != 0 && has_target_energy != 1)
                || (cubic != 0 && cubic != 1)
                || max_cuts < 0
                || stability < 1
                || window_offset < 1
            {
                return RGSADDLE_INVALID_PARAMETER;
            }
            let target = if has_target_energy == 1 {
                Some(target_energy)
            } else {
                None
            };
            Some(
                crate::FreeEndConfig::default()
                    .with_side(side_enum)
                    .with_target_energy(target)
                    .with_max_cuts(max_cuts as usize)
                    .with_cut_force(cut_force)
                    .with_energy_tol(energy_tol)
                    .with_stability(stability as usize)
                    .with_window_offset(window_offset as usize)
                    .with_cubic(cubic == 1),
            )
        }
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    match unsafe { (*band).session.set_free_end(free_end) } {
        Ok(()) => RGSADDLE_OK,
        Err(e) => status_of(&e),
    }
}

/// Read the signed target-energy residual `E(x_end) - E_target` from a
/// free-end band into `out` (ABI minor 45).
///
/// # Safety
/// `band` and `out` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_free_end_residual(
    band: *const RgsaddleBand,
    out: *mut f64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    if out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let band = unsafe { &*band };
    match band.session.target_energy_residual() {
        Some(res) => {
            unsafe { *out = res };
            RGSADDLE_OK
        }
        None => RGSADDLE_NO_EVALUATION,
    }
}

/// Install, replace, or clear the per-step refine stepper (ABI minor 60).
///
/// `method` 0 clears it. `method` 1 is L-BFGS with `memory` pairs, or
/// 20 when `memory` is less than or equal to 0. A `threshold` of 0 is
/// the default 0.5. A negative or non-finite threshold is refused when
/// a method is set.
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_refine(
    band: *mut RgsaddleBand,
    method: i32,
    threshold: f64,
    memory: i64,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let refine = match method {
        0 => None,
        1 => {
            let threshold = if threshold == 0.0 { 0.5 } else { threshold };
            if !threshold.is_finite() || threshold <= 0.0 {
                return RGSADDLE_INVALID_PARAMETER;
            }
            let pairs = if memory > 0 { memory as usize } else { 20 };
            Some(
                crate::StepRefine::default()
                    .with_method(rgmin::Method::lbfgs_with_memory(pairs))
                    .with_threshold(threshold),
            )
        }
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    match unsafe { (*band).session.set_refine(refine) } {
        Ok(()) => RGSADDLE_OK,
        Err(err) => status_of(&err),
    }
}

/// 1 when the last first-order step used the refine stepper (ABI minor 60).
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_is_refining(band: *const RgsaddleBand) -> i32 {
    if band.is_null() {
        return 0;
    }
    i32::from(unsafe { (*band).session.is_refining() })
}

/// Number of adaptive cut-and-remesh refinements performed so far on a
/// free-end band (ABI minor 45).
///
/// # Safety
/// `band` is a live session or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_free_end_cuts(band: *const RgsaddleBand) -> i64 {
    if band.is_null() {
        return 0;
    }
    let band = unsafe { &*band };
    band.session.free_end_cuts() as i64
}

/// # Safety
/// `session` is a live session or null. `enabled` is 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_highs(
    session: *mut RgsaddleMinMode,
    enabled: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if enabled != 0 && enabled != 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    unsafe { (*session).session.set_highs(enabled == 1) };
    RGSADDLE_OK
}

/// # Safety
/// `session` is a live session or null. `window` is -1, 0 or 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_torque_window(
    session: *mut RgsaddleMinMode,
    window: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let window = match window {
        -1 => None,
        0 => Some(false),
        1 => Some(true),
        _ => return RGSADDLE_INVALID_PARAMETER,
    };
    unsafe { (*session).session.set_torque_window(window) };
    RGSADDLE_OK
}

/// # Safety
/// `session` is a live session or null. `length` is finite and not negative.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_rotation_stop_length(
    session: *mut RgsaddleMinMode,
    length: f64,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    match unsafe { (*session).session.set_rotation_stop_length(length) } {
        Ok(()) => RGSADDLE_OK,
        Err(_) => RGSADDLE_INVALID_PARAMETER,
    }
}

/// Write the published ART nouveau defaults.
///
/// # Safety
/// `config` points to one writable configuration.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_artn_config_default(config: *mut RgsaddleArtNConfig) -> i32 {
    if config.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let default = ArtNConfig::default();
    unsafe {
        *config = RgsaddleArtNConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            lanczos_start: default.lanczos_start as i64,
            eigenvalue_threshold: default.eigenvalue_threshold,
            basin_push: default.basin_push,
            basin_relaxations: default.basin_relaxations as i64,
            activation_relaxations: default.activation_relaxations as i64,
            relaxation_step: default.relaxation_step,
            lanczos_actions: default.lanczos_actions as i64,
            curvature_floor: default.curvature_floor,
        };
    }
    RGSADDLE_OK
}

/// Enable ART nouveau controls, or disable them with a null config.
///
/// # Safety
/// `session` is a live session or null. A non-null `config` points to
/// one initialized [`RgsaddleArtNConfig`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_artn(
    session: *mut RgsaddleMinMode,
    config: *const RgsaddleArtNConfig,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let config = if config.is_null() {
        None
    } else {
        let config = unsafe { &*config };
        if config.version.major != RGSADDLE_ABI_MAJOR {
            return RGSADDLE_ABI_MISMATCH;
        }
        if config.flags != 0 {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let (Ok(lanczos_start), Ok(basin_relaxations), Ok(activation_relaxations), Ok(actions)) = (
            usize::try_from(config.lanczos_start),
            usize::try_from(config.basin_relaxations),
            usize::try_from(config.activation_relaxations),
            usize::try_from(config.lanczos_actions),
        ) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        Some(
            ArtNConfig::default()
                .with_lanczos_start(lanczos_start)
                .with_eigenvalue_threshold(config.eigenvalue_threshold)
                .with_basin_push(config.basin_push)
                .with_basin_relaxations(basin_relaxations)
                .with_activation_relaxations(activation_relaxations)
                .with_relaxation_step(config.relaxation_step)
                .with_lanczos_actions(actions)
                .with_curvature_floor(config.curvature_floor),
        )
    };
    match unsafe { (*session).session.set_artn(config) } {
        Ok(()) => RGSADDLE_OK,
        Err(_) => RGSADDLE_INVALID_PARAMETER,
    }
}

#[cfg(test)]
mod torque_window_abi_tests {
    use super::*;

    const CURVATURES: [f64; 6] = [-2.0, 1.0, 4.0, 8.0, 2.0, 3.0];

    extern "C" fn quadratic_cb(_user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        unsafe {
            let req = &mut *req;
            let Some(n) = f64_len(&[3, req.n_atoms]) else {
                return RGSADDLE_SHAPE;
            };
            let pos = slice::from_raw_parts(req.positions, n);
            let gout = slice::from_raw_parts_mut(req.gradients, n);
            let mut energy = 0.0;
            for ((g, &x), &c) in gout.iter_mut().zip(pos).zip(CURVATURES.iter()) {
                energy += 0.5 * c * x * x;
                *g = c * x;
            }
            *req.energies = energy;
        }
        RGSADDLE_OK
    }

    fn session(rotation_tol: f64) -> *mut RgsaddleMinMode {
        session_of_with_rotation_angle(0, RGSADDLE_ABI_MINOR, rotation_tol, 0, 0.0)
    }

    fn session_of(kind: i32, rotation_tol: f64) -> *mut RgsaddleMinMode {
        session_of_with_rotation_angle(kind, RGSADDLE_ABI_MINOR, rotation_tol, 0, 0.0)
    }

    fn session_of_with_rotation_angle(
        kind: i32,
        minor: u32,
        rotation_tol: f64,
        flags: u64,
        rotation_angle_tol: f64,
    ) -> *mut RgsaddleMinMode {
        let cfg = RgsaddleMinModeConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor,
            },
            flags,
            kind,
            method: 0,
            dr: 1e-3,
            rotation_tol,
            max_rotations: 20,
            krylov_dim: 12,
            force_tol: 1e-3,
            max_move: 0.2,
            rotation_angle_tol,
            difference: 0,
            reserved: 0,
        };
        let x = [0.3, 0.2, 0.1, 0.4, 0.1, 0.2];
        let mode = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0];
        let sess = unsafe { rgsaddle_minmode_create(&cfg, 2, x.as_ptr(), mode.as_ptr()) };
        assert!(!sess.is_null());
        sess
    }

    fn rotations_with_flags(rotation_tol: f64, flags: u64, window: Option<i32>) -> i64 {
        let sess = session_of_with_rotation_angle(0, RGSADDLE_ABI_MINOR, rotation_tol, flags, 0.0);
        if let Some(window) = window {
            assert_eq!(
                unsafe { rgsaddle_minmode_set_torque_window(sess, window) },
                RGSADDLE_OK
            );
        }
        let mut report = std::mem::MaybeUninit::<RgsaddleReport>::zeroed();
        let status = unsafe {
            rgsaddle_minmode_estimate(
                sess,
                Some(quadratic_cb),
                std::ptr::null_mut(),
                report.as_mut_ptr(),
            )
        };
        assert_eq!(status, RGSADDLE_OK);
        unsafe { rgsaddle_minmode_free(sess) };
        unsafe { report.assume_init() }.rotations
    }

    fn rotations(rotation_tol: f64, window: Option<i32>) -> i64 {
        rotations_with_flags(
            rotation_tol,
            RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL,
            window,
        )
    }

    #[test]
    fn artn_abi_defaults_and_opt_in_are_pinned() {
        let mut config = std::mem::MaybeUninit::<RgsaddleArtNConfig>::uninit();
        assert_eq!(
            unsafe { rgsaddle_artn_config_default(config.as_mut_ptr()) },
            RGSADDLE_OK
        );
        let config = unsafe { config.assume_init() };
        assert_eq!(config.version.major, RGSADDLE_ABI_MAJOR);
        assert_eq!(config.version.minor, RGSADDLE_ABI_MINOR);
        assert_eq!(config.flags, 0);
        assert_eq!(config.lanczos_start, 3);
        assert_eq!(config.basin_relaxations, 6);
        assert_eq!(config.activation_relaxations, 5);
        assert_eq!(config.lanczos_actions, 16);
        assert_eq!(config.eigenvalue_threshold.to_bits(), (-0.01_f64).to_bits());
        assert_eq!(config.basin_push.to_bits(), 0.2_f64.to_bits());
        assert_eq!(config.curvature_floor.to_bits(), 0.5_f64.to_bits());

        let lanczos = session_of(1, 1e-4);
        assert_eq!(
            unsafe { rgsaddle_minmode_set_artn(lanczos, &config) },
            RGSADDLE_OK
        );
        let mut report = std::mem::MaybeUninit::<RgsaddleReport>::zeroed();
        assert_eq!(
            unsafe {
                rgsaddle_minmode_step(
                    lanczos,
                    Some(quadratic_cb),
                    std::ptr::null_mut(),
                    report.as_mut_ptr(),
                )
            },
            RGSADDLE_OK
        );
        assert_eq!(unsafe { report.assume_init() }.rotations, 0);
        assert_eq!(
            unsafe { rgsaddle_minmode_set_artn(lanczos, std::ptr::null()) },
            RGSADDLE_OK
        );
        unsafe { rgsaddle_minmode_free(lanczos) };

        let dimer = session_of(0, 1e-4);
        assert_eq!(
            unsafe { rgsaddle_minmode_set_artn(dimer, &config) },
            RGSADDLE_INVALID_PARAMETER
        );
        unsafe { rgsaddle_minmode_free(dimer) };
    }

    #[test]
    fn minmode_torque_window_abi_takes_minus_one_zero_or_one() {
        let sess = session(0.1);
        let set = |v| unsafe { rgsaddle_minmode_set_torque_window(sess, v) };
        assert_eq!(set(-1), RGSADDLE_OK);
        assert_eq!(set(0), RGSADDLE_OK);
        assert_eq!(set(1), RGSADDLE_OK);
        assert_eq!(set(2), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(set(-2), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(
            unsafe { rgsaddle_minmode_set_torque_window(std::ptr::null_mut(), 0) },
            RGSADDLE_NULL_SESSION
        );
        unsafe { rgsaddle_minmode_free(sess) };
    }

    #[test]
    fn unset_minmode_torque_window_abi_infers_from_rotation_tol() {
        assert_eq!(rotations(0.1, None), rotations(0.1, Some(-1)));
        assert_eq!(rotations(0.1, None), rotations(0.1, Some(1)));
        assert_eq!(rotations(1e-6, None), rotations(1e-6, Some(-1)));
        assert_eq!(rotations(1e-6, None), rotations(1e-6, Some(0)));

        let defaulted = |window| rotations_with_flags(0.1, 0, window);
        assert_eq!(defaulted(None), defaulted(Some(0)));
    }

    #[test]
    fn set_minmode_torque_window_abi_overrides_rotation_tol() {
        assert!(rotations(0.1, Some(0)) > rotations(0.1, None));
        assert!(rotations(1e-6, Some(1)) < rotations(1e-6, None));
        assert_eq!(rotations(1e-6, Some(1)), rotations(0.1, None));
    }

    #[test]
    fn minmode_rotation_angle_tolerance_is_minor_gated() {
        let estimate = |session: *mut RgsaddleMinMode| -> i64 {
            let mut report = std::mem::MaybeUninit::<RgsaddleReport>::zeroed();
            let status = unsafe {
                rgsaddle_minmode_estimate(
                    session,
                    Some(quadratic_cb),
                    std::ptr::null_mut(),
                    report.as_mut_ptr(),
                )
            };
            assert_eq!(status, RGSADDLE_OK);
            unsafe { report.assume_init() }.rotations
        };

        // `MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR - 1` is the last minor
        // that reads a zero rotation_angle_tol as stop off. From
        // `MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR` a zero value keeps the
        // Rust default angle stop unless the explicit flag is set.
        let legacy = session_of_with_rotation_angle(
            0,
            MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR - 1,
            1e-8,
            0,
            0.0,
        );
        let introduced = session_of_with_rotation_angle(
            0,
            MINMODE_EXPLICIT_ROTATION_ANGLE_TOL_MINOR,
            1e-8,
            0,
            0.0,
        );
        // The current minor with 0.0 and no flag keeps the Rust default angle stop.
        let defaulted = session_of_with_rotation_angle(0, RGSADDLE_ABI_MINOR, 1e-8, 0, 0.0);
        // The current minor with the explicit flag and 0.0 keeps the stop off.
        let explicit_zero = session_of_with_rotation_angle(
            0,
            RGSADDLE_ABI_MINOR,
            1e-8,
            RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL,
            0.0,
        );
        // Any minor with a nonzero explicit value keeps the stop on.
        let explicit_nonzero = session_of_with_rotation_angle(0, RGSADDLE_ABI_MINOR, 1e-8, 0, 1e-2);

        let legacy_rotations = estimate(legacy);
        let introduced_rotations = estimate(introduced);
        let defaulted_rotations = estimate(defaulted);
        let explicit_zero_rotations = estimate(explicit_zero);
        let explicit_nonzero_rotations = estimate(explicit_nonzero);

        assert!(legacy_rotations > introduced_rotations);
        assert_eq!(introduced_rotations, defaulted_rotations);
        assert!(legacy_rotations > defaulted_rotations);
        assert_eq!(legacy_rotations, explicit_zero_rotations);
        assert!(explicit_nonzero_rotations <= legacy_rotations);
        assert!(explicit_nonzero_rotations > 0);

        unsafe {
            rgsaddle_minmode_free(legacy);
            rgsaddle_minmode_free(introduced);
            rgsaddle_minmode_free(defaulted);
            rgsaddle_minmode_free(explicit_zero);
            rgsaddle_minmode_free(explicit_nonzero);
        }
    }

    fn stopped_rotations(length: f64) -> i64 {
        let sess = session_of_with_rotation_angle(
            0,
            RGSADDLE_ABI_MINOR,
            1e-6,
            RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL,
            0.0,
        );
        assert_eq!(
            unsafe { rgsaddle_minmode_set_rotation_stop_length(sess, length) },
            RGSADDLE_OK
        );
        let mut report = std::mem::MaybeUninit::<RgsaddleReport>::zeroed();
        let status = unsafe {
            rgsaddle_minmode_estimate(
                sess,
                Some(quadratic_cb),
                std::ptr::null_mut(),
                report.as_mut_ptr(),
            )
        };
        assert_eq!(status, RGSADDLE_OK);
        unsafe { rgsaddle_minmode_free(sess) };
        unsafe { report.assume_init() }.rotations
    }

    #[test]
    fn minmode_rotation_stop_length_abi_checks_its_value() {
        let sess = session(0.1);
        let set = |v| unsafe { rgsaddle_minmode_set_rotation_stop_length(sess, v) };
        assert_eq!(set(0.0), RGSADDLE_OK);
        assert_eq!(set(0.2), RGSADDLE_OK);
        assert_eq!(set(-1.0), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(set(f64::NAN), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(set(f64::INFINITY), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(
            unsafe { rgsaddle_minmode_set_rotation_stop_length(std::ptr::null_mut(), 0.0) },
            RGSADDLE_NULL_SESSION
        );
        unsafe { rgsaddle_minmode_free(sess) };
    }

    #[test]
    fn minmode_rotation_stop_length_abi_cuts_rotations() {
        assert_eq!(stopped_rotations(0.0), rotations(1e-6, None));
        assert!(stopped_rotations(1e-3) < stopped_rotations(0.0));
    }

    fn lanczos_step_actions(window: Option<i32>) -> i64 {
        let sess = session_of(1, 1e-4);
        if let Some(window) = window {
            assert_eq!(
                unsafe { rgsaddle_minmode_set_torque_window(sess, window) },
                RGSADDLE_OK
            );
        }
        let mut report = std::mem::MaybeUninit::<RgsaddleReport>::zeroed();
        let status = unsafe {
            rgsaddle_minmode_step(
                sess,
                Some(quadratic_cb),
                std::ptr::null_mut(),
                report.as_mut_ptr(),
            )
        };
        assert_eq!(status, RGSADDLE_OK);
        unsafe { rgsaddle_minmode_free(sess) };
        unsafe { report.assume_init() }.rotations
    }

    /// The seed spans four modes, so four products are exact. The
    /// three-vector Ritz residual, 0.94, is inside the window.
    #[test]
    fn lanczos_session_reads_the_minmode_torque_window_abi() {
        assert_eq!(lanczos_step_actions(None), 3);
        assert_eq!(lanczos_step_actions(Some(-1)), 3);
        assert_eq!(lanczos_step_actions(Some(1)), 3);
        assert_eq!(lanczos_step_actions(Some(0)), 4);
    }
}

#[cfg(test)]
mod growing_string_abi_tests {
    use super::*;

    fn default_config() -> RgsaddleGrowingStringConfig {
        let mut cfg = std::mem::MaybeUninit::<RgsaddleGrowingStringConfig>::zeroed();
        let status = unsafe { rgsaddle_growing_string_config_default(cfg.as_mut_ptr()) };
        assert_eq!(status, RGSADDLE_OK);
        unsafe { cfg.assume_init() }
    }

    fn create(cfg: &RgsaddleGrowingStringConfig, n_atoms: i64) -> *mut RgsaddleGrowingString {
        let reactant = [-1.0_f64, 0.0, 0.0];
        let product = [1.0_f64, 0.0, 0.0];
        unsafe { rgsaddle_growing_string_create(cfg, n_atoms, reactant.as_ptr(), product.as_ptr()) }
    }

    #[test]
    fn create_accepts_a_small_string() {
        let cfg = default_config();
        let handle = create(&cfg, 1);
        assert!(!handle.is_null());
        unsafe { rgsaddle_growing_string_free(handle) };
    }

    #[test]
    fn create_refuses_an_atom_count_whose_dof_overflows() {
        let cfg = default_config();
        assert!(create(&cfg, i64::MAX).is_null());
        assert!(create(&cfg, i64::MAX / 3 + 1).is_null());
    }

    #[test]
    fn create_refuses_an_atom_count_past_the_slice_byte_limit() {
        let cfg = default_config();
        let doubles_limit = isize::MAX as i64 / 8;
        assert!(create(&cfg, doubles_limit / 3 + 1).is_null());
    }

    #[test]
    fn create_refuses_an_image_count_past_the_slice_byte_limit() {
        let mut cfg = default_config();
        cfg.n_images = i64::MAX;
        assert!(create(&cfg, 1).is_null());
        cfg.n_images = isize::MAX as i64 / 8 / 3 + 1;
        assert!(create(&cfg, 1).is_null());
    }
}
