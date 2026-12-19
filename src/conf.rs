//! Presence-aware `rgconf` Cap'n Proto patches for band and saddle search.
//!
//! Scalar fields in a resolved `rgconf` struct carry schema literals when the
//! wire left them unset. Those literals are not the rgsaddle defaults (`force_tol`
//! is `1e-3`, not `0.01`; IDPP stops at 5000 iterations, not 300). Each apply
//! function starts from the caller's config and writes a field only when the
//! patch union is `value`. An empty patch is a no-op.
//!
//! A failed apply restores the caller struct. A set number must be finite and
//! inside the range the destination config accepts. `+inf` remains valid for a
//! climbing-image trigger and for `MinModeRefine.trigger_factor`.

use capnp::message::ReaderOptions;
use capnp::serialize::{self, OwnedSegments};
use rgmin::{FireKind, Method};

use crate::band::{BandConfig, CiConfig, MinModeRefine, StepRefine};
#[cfg(feature = "descriptor-core")]
use crate::descriptor_band::DescriptorMetricConfig;
use crate::geodesic::GeodesicConfig;
use crate::idpp::IdppConfig;
use crate::minmode::{FiniteDifference, MinModeConfig, MinModeKind};
use crate::ocineb::OcinebConfig;
use crate::saddle_index::{SaddleEscape, SaddleIndexCheck};
use crate::spring::{EnergyEnds, EnergyReference, SpringKind};
use crate::tangent::TangentKind;

/// Cap'n Proto modules compiled from the `rgconf` schemas.
pub use rgconf::{
    band_capnp, common_capnp, convergence_capnp, minmode_capnp, optimizer_capnp, refine_capnp,
};

const TRAVERSAL_LIMIT_IN_WORDS: usize = 8 * 1024 * 1024;
const NESTING_LIMIT: i32 = 64;
const LBFGS_MEMORY: usize = 20;
const LBFGS_MEMORY_MAX: u32 = 500;
const MAX_SEGMENT_WEIGHTS: u32 = 1000;
const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

macro_rules! opt_which {
    ($has:expr, $read:expr, $($module:ident)::+) => {{
        let out: Result<Option<_>, ConfError> = if !$has {
            Ok(None)
        } else {
            match $read?.which()? {
                $($module)::+::Which::Unset(()) => Ok(None),
                $($module)::+::Which::Value(value) => Ok(Some(value)),
            }
        };
        out
    }};
}

/// Enum union arms store `Result<Enum, NotInSchema>`, not the enum.
macro_rules! opt_enum {
    ($has:expr, $read:expr, $($module:ident)::+) => {{
        let out: Result<Option<_>, ConfError> = if !$has {
            Ok(None)
        } else {
            match $read?.which()? {
                $($module)::+::Which::Unset(()) => Ok(None),
                $($module)::+::Which::Value(value) => Ok(Some(value?)),
            }
        };
        out
    }};
}

macro_rules! reject_set {
    ($has:expr, $read:expr, $($module:ident)::+, $name:literal) => {
        if opt_which!($has, $read, $($module)::+)? .is_some() {
            return Err(ConfError::unused($name));
        }
    };
}

macro_rules! reject_group {
    ($has:expr, $name:literal) => {
        if $has {
            return Err(ConfError::unused($name));
        }
    };
}

/// Failure while reading or applying an `rgconf` patch.
#[derive(Debug, thiserror::Error)]
pub enum ConfError {
    /// The Cap'n Proto message could not be read.
    #[error("capnp decode error: {0}")]
    Capnp(#[from] capnp::Error),
    /// An enum discriminant is not in the compiled schema.
    #[error("unknown capnp enum discriminant: {0}")]
    NotInSchema(#[from] capnp::NotInSchema),
    /// A set field is not a control this crate can store, or two set fields disagree.
    #[error("invalid rgsaddle parameter: {0}")]
    Validation(String),
}

impl ConfError {
    fn unused(field: &str) -> Self {
        Self::Validation(format!(
            "rgconf field `{field}` is set and rgsaddle has no matching control"
        ))
    }

    fn conflict(detail: &str) -> Self {
        Self::Validation(detail.to_string())
    }
}

/// Read one framed Cap'n Proto message with an explicit traversal budget.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] for an empty buffer and [`ConfError::Capnp`]
/// when the frame does not decode under the word and nesting limits.
pub(crate) fn read_framed(
    bytes: &[u8],
) -> Result<capnp::message::Reader<OwnedSegments>, ConfError> {
    if bytes.is_empty() {
        return Err(ConfError::Validation("empty Cap'n Proto buffer".into()));
    }
    let mut options = ReaderOptions::new();
    options
        .traversal_limit_in_words(Some(TRAVERSAL_LIMIT_IN_WORDS))
        .nesting_limit(NESTING_LIMIT);
    let mut bytes = bytes;
    Ok(serialize::read_message(&mut bytes, options)?)
}

/// Whether `BandPatch.optimizer.method` is the `value` arm.
///
/// # Errors
///
/// Returns [`ConfError`] when the optimizer group does not decode.
#[cfg(feature = "capi")]
pub(crate) fn band_patch_method_is_set(
    patch: band_capnp::band_patch::Reader<'_>,
) -> Result<bool, ConfError> {
    if !patch.has_optimizer() {
        return Ok(false);
    }
    optimizer_method_is_set(patch.get_optimizer()?)
}

/// Whether `SaddleSearchPatch.translationOptimizer.method` is the `value` arm.
///
/// # Errors
///
/// Returns [`ConfError`] when the optimizer group does not decode.
#[cfg(feature = "capi")]
pub(crate) fn saddle_patch_method_is_set(
    patch: minmode_capnp::saddle_search_patch::Reader<'_>,
) -> Result<bool, ConfError> {
    if !patch.has_translation_optimizer() {
        return Ok(false);
    }
    optimizer_method_is_set(patch.get_translation_optimizer()?)
}

#[cfg(feature = "capi")]
fn optimizer_method_is_set(
    patch: optimizer_capnp::optimizer_patch::Reader<'_>,
) -> Result<bool, ConfError> {
    Ok(opt_which!(
        patch.has_method(),
        patch.get_method(),
        optimizer_capnp::opt_optimizer_method
    )?
    .is_some())
}

fn commit_or_restore<T: Clone>(
    cfg: &mut T,
    body: impl FnOnce(&mut T) -> Result<(), ConfError>,
) -> Result<(), ConfError> {
    let saved = cfg.clone();
    match body(cfg) {
        Ok(()) => Ok(()),
        Err(err) => {
            *cfg = saved;
            Err(err)
        }
    }
}

fn bad_number(field: &str, detail: &str) -> ConfError {
    ConfError::Validation(format!("rgconf field `{field}` {detail}"))
}

fn check_f64(value: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    if let Some(value) = value
        && !value.is_finite()
    {
        return Err(bad_number(field, "must be finite"));
    }
    Ok(value)
}

fn check_nonnegative(value: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    if let Some(value) = value
        && !(value.is_finite() && value >= 0.0)
    {
        return Err(bad_number(field, "must be finite and >= 0"));
    }
    Ok(value)
}

fn check_positive(value: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    if let Some(value) = value
        && !(value.is_finite() && value > 0.0)
    {
        return Err(bad_number(field, "must be finite and > 0"));
    }
    Ok(value)
}

/// `+inf` is the climbing-image and min-mode "arm immediately" sentinel.
fn check_pos_inf_ok(value: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    if let Some(value) = value
        && !((value.is_finite() && value >= 0.0) || value == f64::INFINITY)
    {
        return Err(bad_number(field, "must be >= 0 or +inf"));
    }
    Ok(value)
}

fn check_lower_ratio(value: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    if let Some(value) = value
        && !(value.is_finite() && value > 0.0 && value <= 1.0)
    {
        return Err(bad_number(field, "must be finite and in (0, 1]"));
    }
    Ok(value)
}

fn check_upper_ratio(value: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    if let Some(value) = value
        && !(value.is_finite() && value >= 1.0)
    {
        return Err(bad_number(field, "must be finite and >= 1"));
    }
    Ok(value)
}

fn merge_f64(left: Option<f64>, right: Option<f64>, field: &str) -> Result<Option<f64>, ConfError> {
    match (left, right) {
        (None, None) => Ok(None),
        (Some(value), None) | (None, Some(value)) => Ok(Some(value)),
        (Some(left), Some(right)) => {
            if left.to_bits() == right.to_bits() {
                Ok(Some(left))
            } else {
                Err(ConfError::conflict(&format!(
                    "rgconf field `{field}` is set twice to different values"
                )))
            }
        }
    }
}

fn merge_u32(left: Option<u32>, right: Option<u32>, field: &str) -> Result<Option<u32>, ConfError> {
    match (left, right) {
        (None, None) => Ok(None),
        (Some(value), None) | (None, Some(value)) => Ok(Some(value)),
        (Some(left), Some(right)) => {
            if left == right {
                Ok(Some(left))
            } else {
                Err(ConfError::conflict(&format!(
                    "rgconf field `{field}` is set twice to different values"
                )))
            }
        }
    }
}

fn as_usize(value: u32, field: &str) -> Result<usize, ConfError> {
    usize::try_from(value)
        .map_err(|_| ConfError::Validation(format!("rgconf field `{field}` does not fit usize")))
}

fn as_count(value: u32, min: u32, field: &str) -> Result<usize, ConfError> {
    as_count_max(value, min, None, field)
}

fn as_count_max(value: u32, min: u32, max: Option<u32>, field: &str) -> Result<usize, ConfError> {
    if value < min {
        return Err(bad_number(field, &format!("must be at least {min}")));
    }
    if let Some(max) = max
        && value > max
    {
        return Err(bad_number(field, &format!("must be at most {max}")));
    }
    as_usize(value, field)
}

fn as_even_count(value: u32, min: u32, field: &str) -> Result<usize, ConfError> {
    let count = as_count(value, min, field)?;
    if count % 2 != 0 {
        return Err(bad_number(field, "must be even"));
    }
    Ok(count)
}

fn require_linf(norm: convergence_capnp::ForceNorm) -> Result<(), ConfError> {
    match norm {
        convergence_capnp::ForceNorm::MaxComponentLinf => Ok(()),
        convergence_capnp::ForceNorm::MaxAtomL2
        | convergence_capnp::ForceNorm::L2Euclidean
        | convergence_capnp::ForceNorm::RmsComponent
        | convergence_capnp::ForceNorm::RmsAtom => Err(ConfError::unused("convergence.norm")),
    }
}

/// Overlay a `BandPatch` onto `cfg`.
///
/// Unset patch arms keep the caller's tangent, projection, spring, climbing
/// image, force tolerance, optimizer, translation-rotation flag, and refine block.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] when a set field has no rgsaddle control,
/// when two set fields disagree, or when a set number is non-finite or out of range. Returns [`ConfError::Capnp`]
/// or [`ConfError::NotInSchema`] when the reader is not a `BandPatch`.
pub fn apply_band_patch(
    cfg: &mut BandConfig,
    patch: band_capnp::band_patch::Reader<'_>,
) -> Result<(), ConfError> {
    commit_or_restore(cfg, |cfg| apply_band_patch_in_place(cfg, patch))
}

fn apply_band_patch_in_place(
    cfg: &mut BandConfig,
    patch: band_capnp::band_patch::Reader<'_>,
) -> Result<(), ConfError> {
    reject_set!(
        patch.has_method_kind(),
        patch.get_method_kind(),
        band_capnp::opt_band_method_kind,
        "band.methodKind"
    );
    reject_set!(
        patch.has_image_count(),
        patch.get_image_count(),
        common_capnp::opt_u_int32,
        "band.imageCount"
    );
    reject_group!(patch.has_path_init(), "band.pathInit");
    reject_group!(patch.has_zoom(), "band.zoom");
    reject_group!(patch.has_auto_neb(), "band.autoNeb");
    reject_group!(patch.has_solid_state(), "band.solidState");
    reject_group!(patch.has_metric(), "band.metric");
    reject_set!(
        patch.has_minimize_endpoints(),
        patch.get_minimize_endpoints(),
        common_capnp::opt_bool,
        "band.minimizeEndpoints"
    );
    reject_set!(
        patch.has_growing_string_frontier_tol(),
        patch.get_growing_string_frontier_tol(),
        common_capnp::opt_float64,
        "band.growingStringFrontierTol"
    );

    if patch.has_tangent()
        && let Some(kind) = opt_enum!(true, patch.get_tangent(), band_capnp::opt_tangent_kind)?
    {
        cfg.tangent = map_tangent(kind)?;
    }
    if patch.has_projection()
        && let Some(kind) = opt_enum!(
            true,
            patch.get_projection(),
            band_capnp::opt_projection_kind
        )?
    {
        cfg.projection = map_projection(kind)?;
    }
    if patch.has_spring() {
        apply_spring(&mut cfg.spring, patch.get_spring()?)?;
    }
    if patch.has_climbing_image() {
        apply_climbing(&mut cfg.climbing, patch.get_climbing_image()?)?;
    }

    let mut force_tol = None;
    if patch.has_convergence() {
        force_tol = read_convergence(patch.get_convergence()?)?;
    }
    if patch.has_optimizer() {
        let effect = read_optimizer(&cfg.method, patch.get_optimizer()?)?;
        force_tol = merge_f64(force_tol, effect.force_tol, "convergence.forceTolerance")?;
        if let Some(method) = effect.method {
            cfg.method = method;
            cfg.quickmin = matches!(cfg.method, Method::QuickMin);
        }
        if let Some(time_step) = effect.time_step {
            cfg.time_step = time_step;
        }
        if let Some(max_move) = effect.max_move {
            cfg.max_move = max_move;
        }
        if let Some(options) = effect.quickmin_options {
            cfg.quickmin_options = options;
        }
    }
    if let Some(force_tol) = force_tol {
        cfg.force_tol = force_tol;
    }

    if let Some(remove) = opt_which!(
        patch.has_remove_translation_rotation(),
        patch.get_remove_translation_rotation(),
        common_capnp::opt_bool
    )? {
        cfg.remove_rotation_and_translation = remove;
    }

    if patch.has_refine() {
        apply_band_refine(cfg, patch.get_refine()?)?;
    }
    Ok(())
}

/// Overlay one framed `BandPatch` message onto `cfg`.
///
/// # Errors
///
/// Returns framing decode errors or the errors of [`apply_band_patch`].
pub fn apply_band_patch_bytes(cfg: &mut BandConfig, bytes: &[u8]) -> Result<(), ConfError> {
    let message = read_framed(bytes)?;
    let root = message.get_root::<band_capnp::band_patch::Reader<'_>>()?;
    apply_band_patch(cfg, root)
}

/// Overlay a `SaddleSearchPatch` onto `cfg`.
///
/// The dimer, Lanczos, finite-difference, convergence, and translation
/// optimizer groups are applied. Other groups are refused when present.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] when a set field has no matching control
/// or two controls disagree, and the Cap'n Proto errors of the reader.
pub fn apply_minmode_patch(
    cfg: &mut MinModeConfig,
    patch: minmode_capnp::saddle_search_patch::Reader<'_>,
) -> Result<(), ConfError> {
    commit_or_restore(cfg, |cfg| apply_minmode_patch_in_place(cfg, patch))
}

fn apply_minmode_patch_in_place(
    cfg: &mut MinModeConfig,
    patch: minmode_capnp::saddle_search_patch::Reader<'_>,
) -> Result<(), ConfError> {
    reject_saddle_extras(patch)?;

    if let Some(kind) = opt_enum!(
        patch.has_estimator(),
        patch.get_estimator(),
        minmode_capnp::opt_min_mode_estimator_kind
    )? {
        cfg.kind = map_estimator(kind)?;
    }

    let mut step = None;
    let mut scheme = None;
    let mut rotations = None;
    if patch.has_dimer() {
        let dimer = read_dimer(patch.get_dimer()?)?;
        step = dimer.step;
        scheme = dimer.scheme;
        rotations = dimer.rotations_max;
        if let Some(degrees) = dimer.converged_angle_deg {
            cfg.rotation_angle_tol = degrees * DEG_TO_RAD;
            cfg.rotation_angle_tol_set = true;
        }
    }
    if patch.has_lanczos() {
        let lanczos = read_lanczos(patch.get_lanczos()?)?;
        step = merge_f64(step, lanczos.step, "finiteDifference.stepAngstrom")?;
        scheme = merge_scheme(scheme, lanczos.scheme)?;
        rotations = merge_u32(rotations, lanczos.max_iterations, "dimer.rotationsMax")?;
        if let Some(tolerance) = lanczos.tolerance {
            cfg.rotation_tol = tolerance;
        }
    }
    if let Some(step) = step {
        cfg.dr = step;
    }
    if let Some(scheme) = scheme {
        cfg.difference = scheme;
    }
    if let Some(rotations) = rotations {
        cfg.max_rotations = as_count(rotations, 1, "max_rotations")?;
    }

    let mut force_tol = None;
    if patch.has_convergence() {
        force_tol = read_convergence(patch.get_convergence()?)?;
    }
    if patch.has_translation_optimizer() {
        let effect = read_optimizer(&cfg.method, patch.get_translation_optimizer()?)?;
        if effect.quickmin_options.is_some() {
            return Err(ConfError::unused("optimizer.quickMin.variant"));
        }
        force_tol = merge_f64(force_tol, effect.force_tol, "convergence.forceTolerance")?;
        if let Some(method) = effect.method {
            cfg.method = method;
        }
        if let Some(time_step) = effect.time_step {
            cfg.time_step = time_step;
        }
        if let Some(max_move) = effect.max_move {
            cfg.max_move = max_move;
        }
    }
    if let Some(force_tol) = force_tol {
        cfg.force_tol = force_tol;
    }
    Ok(())
}

/// Overlay one framed `SaddleSearchPatch` message onto `cfg`.
///
/// # Errors
///
/// Returns framing decode errors or the errors of [`apply_minmode_patch`].
pub fn apply_minmode_patch_bytes(cfg: &mut MinModeConfig, bytes: &[u8]) -> Result<(), ConfError> {
    let message = read_framed(bytes)?;
    let root = message.get_root::<minmode_capnp::saddle_search_patch::Reader<'_>>()?;
    apply_minmode_patch(cfg, root)
}

/// Overlay an `OciNebRefinePatch` onto `cfg`.
///
/// `mode = disabled` is refused: [`OcinebConfig`] is already that hand-off.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] when a set field has no matching control
/// or `mode` is `disabled`, and the Cap'n Proto errors of the reader.
pub fn apply_ocineb_patch(
    cfg: &mut OcinebConfig,
    patch: refine_capnp::oci_neb_refine_patch::Reader<'_>,
) -> Result<(), ConfError> {
    commit_or_restore(cfg, |cfg| apply_ocineb_patch_in_place(cfg, patch))
}

fn apply_ocineb_patch_in_place(
    cfg: &mut OcinebConfig,
    patch: refine_capnp::oci_neb_refine_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let fields = read_oci(patch)?;
    reject_unsupported_oci_mode(fields.mode)?;
    if let Some(mode) = fields.mode
        && matches!(mode, refine_capnp::OciNebMode::Disabled)
    {
        return Err(ConfError::unused("ociNeb.mode.disabled"));
    }
    require_ocineb_ranges(&fields)?;
    if let Some(force) = fields.trigger_force {
        cfg.trigger_force = force;
    }
    if let Some(factor) = fields.trigger_factor {
        cfg.trigger_factor = factor;
    }
    if let Some(angle) = fields.angle {
        cfg.angle_tol = angle;
    }
    if let Some(steps) = fields.max_steps {
        cfg.max_mmf_steps = as_count(steps, 1, "ociNeb.maxSteps")?;
    }
    if let Some(kind) = fields.estimator {
        cfg.minmode.kind = kind;
    }
    if let Some(tolerance) = fields.lanczos_rel {
        cfg.minmode.rotation_tol = tolerance;
    }
    if let Some(rotations) = fields.rotations {
        cfg.minmode.max_rotations = as_count(rotations, 1, "ociNeb.maxRotationIterations")?;
    }
    if let Some(step) = fields.perturbation {
        cfg.minmode.dr = step;
    }
    if let Some(keep) = fields.keep_improving {
        cfg.restore_unhelpful = !keep;
    }
    Ok(())
}

/// Overlay the IDPP arms of a `PathInitPatch` onto `cfg`.
///
/// SIDPP and geodesic arms are refused. `memory` has no wire field and is left alone.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] when a non-IDPP arm is set, the optimizer
/// is not L-BFGS, or a set number is non-finite or out of range.
pub fn apply_idpp_patch(
    cfg: &mut IdppConfig,
    patch: band_capnp::path_init_patch::Reader<'_>,
) -> Result<(), ConfError> {
    commit_or_restore(cfg, |cfg| apply_idpp_patch_in_place(cfg, patch))
}

fn apply_idpp_patch_in_place(
    cfg: &mut IdppConfig,
    patch: band_capnp::path_init_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let fields = read_path(patch)?;
    if let Some(method) = fields.method
        && !matches!(method, band_capnp::PathInitMethod::Idpp)
    {
        return Err(ConfError::unused("pathInit.method"));
    }
    if let Some(method) = fields.idpp_optimizer
        && !matches!(method, optimizer_capnp::OptimizerMethod::Lbfgs)
    {
        return Err(ConfError::unused("pathInit.idppOptimizer"));
    }
    reject_path_unless_idpp(&fields)?;
    if let Some(iterations) = fields.idpp_max_iterations {
        cfg.max_iterations = as_count(iterations, 1, "pathInit.idppMaxIterations")?;
    }
    if let Some(tolerance) = fields.idpp_force_tolerance {
        cfg.grad_tol = tolerance;
    }
    if let Some(max_move) = fields.idpp_max_move {
        cfg.max_move = max_move;
    }
    Ok(())
}

/// Overlay the geodesic arms of a `PathInitPatch` onto `cfg`.
///
/// IDPP and SIDPP arms are refused.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] when a non-geodesic arm is set or a set number is non-finite or out of range.
pub fn apply_geodesic_patch(
    cfg: &mut GeodesicConfig,
    patch: band_capnp::path_init_patch::Reader<'_>,
) -> Result<(), ConfError> {
    commit_or_restore(cfg, |cfg| apply_geodesic_patch_in_place(cfg, patch))
}

fn apply_geodesic_patch_in_place(
    cfg: &mut GeodesicConfig,
    patch: band_capnp::path_init_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let fields = read_path(patch)?;
    if let Some(method) = fields.method
        && !matches!(method, band_capnp::PathInitMethod::Geodesic)
    {
        return Err(ConfError::unused("pathInit.method"));
    }
    reject_path_unless_geodesic(&fields)?;
    if let Some(value) = fields.geodesic_step {
        cfg.step_tol = value;
    }
    if let Some(value) = fields.geodesic_grad {
        cfg.grad_tol = value;
    }
    if let Some(value) = fields.geodesic_move {
        cfg.max_move = value;
    }
    if let Some(value) = fields.geodesic_lower {
        cfg.lower_ratio = value;
    }
    if let Some(value) = fields.geodesic_upper {
        cfg.upper_ratio = value;
    }
    if let Some(value) = fields.geodesic_sweeps {
        cfg.max_sweeps = as_count(value, 1, "pathInit.geodesicMaxSweeps")?;
    }
    if let Some(value) = fields.geodesic_iterations {
        cfg.max_iterations = as_count(value, 1, "pathInit.geodesicMaxIterations")?;
    }
    if let Some(value) = fields.geodesic_memory {
        cfg.memory = as_count(value, 1, "pathInit.geodesicLbfgsMemory")?;
    }
    if let Some(value) = fields.geodesic_samples {
        cfg.bound_samples = as_even_count(value, 2, "pathInit.geodesicBoundSamples")?;
    }
    if let Some(value) = fields.geodesic_images {
        cfg.max_images = as_count(value, 2, "pathInit.geodesicMaxImages")?;
    }
    if let Some(value) = fields.geodesic_seed {
        cfg.seed = value;
    }
    Ok(())
}

/// Overlay a `BandMetricPatch` onto descriptor-space NEB controls.
///
/// Unset arms keep the caller's damping (`1e-3`, not the schema `0.01`),
/// manifold projection, and Cartesian max move. `descriptorRiemannian` is the
/// metric this config already is. Other kinds and `geodesicDescriptorInit`
/// have no stored control.
///
/// # Errors
///
/// Returns [`ConfError::Validation`] when a set field has no matching control
/// or a set number is non-finite or out of range, and the Cap'n Proto errors
/// of the reader. On error, `cfg` is unchanged.
#[cfg(feature = "descriptor-core")]
pub fn apply_descriptor_metric_patch(
    cfg: &mut DescriptorMetricConfig,
    patch: band_capnp::band_metric_patch::Reader<'_>,
) -> Result<(), ConfError> {
    commit_or_restore(cfg, |cfg| apply_descriptor_metric_in_place(cfg, patch))
}

#[cfg(feature = "descriptor-core")]
fn apply_descriptor_metric_in_place(
    cfg: &mut DescriptorMetricConfig,
    patch: band_capnp::band_metric_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if let Some(kind) = opt_enum!(
        patch.has_kind(),
        patch.get_kind(),
        band_capnp::opt_band_metric_kind
    )? {
        match kind {
            band_capnp::BandMetricKind::DescriptorRiemannian => {}
            band_capnp::BandMetricKind::Euclidean
            | band_capnp::BandMetricKind::MassWeighted
            | band_capnp::BandMetricKind::DescriptorSpaceOptimizer => {
                return Err(ConfError::unused("band.metric.kind"));
            }
        }
    }
    reject_set!(
        patch.has_geodesic_descriptor_init(),
        patch.get_geodesic_descriptor_init(),
        common_capnp::opt_bool,
        "band.metric.geodesicDescriptorInit"
    );
    if let Some(damping) = check_nonnegative(
        opt_which!(
            patch.has_tikhonov_damping(),
            patch.get_tikhonov_damping(),
            common_capnp::opt_float64
        )?,
        "band.metric.tikhonovDamping",
    )? {
        cfg.damping = damping;
    }
    if let Some(project) = opt_which!(
        patch.has_project_tangent_to_manifold(),
        patch.get_project_tangent_to_manifold(),
        common_capnp::opt_bool
    )? {
        cfg.manifold_tangent_projection = project;
    }
    if let Some(max_move) = check_positive(
        opt_which!(
            patch.has_max_cart_move_angstrom(),
            patch.get_max_cart_move_angstrom(),
            common_capnp::opt_float64
        )?,
        "band.metric.maxCartMoveAngstrom",
    )? {
        cfg.max_move = max_move;
    }
    Ok(())
}

fn map_tangent(kind: band_capnp::TangentKind) -> Result<TangentKind, ConfError> {
    match kind {
        band_capnp::TangentKind::SimpleFiniteDifference => Ok(TangentKind::Simple),
        band_capnp::TangentKind::UpwindEnergyWeighted => Ok(TangentKind::Improved),
        band_capnp::TangentKind::HigherOrder => Ok(TangentKind::Spline),
    }
}

fn map_projection(
    kind: band_capnp::ProjectionKind,
) -> Result<crate::projection::ProjectionKind, ConfError> {
    match kind {
        band_capnp::ProjectionKind::Nudged => Ok(crate::projection::ProjectionKind::Neb),
        band_capnp::ProjectionKind::PlainElastic => {
            Ok(crate::projection::ProjectionKind::PlainElasticBand)
        }
        band_capnp::ProjectionKind::DoublyNudged => {
            Ok(crate::projection::ProjectionKind::DoublyNudged)
        }
        band_capnp::ProjectionKind::DoublyNudgedSwitching => {
            Err(ConfError::unused("band.projection.doublyNudgedSwitching"))
        }
    }
}

fn map_estimator(kind: minmode_capnp::MinModeEstimatorKind) -> Result<MinModeKind, ConfError> {
    match kind {
        minmode_capnp::MinModeEstimatorKind::Dimer
        | minmode_capnp::MinModeEstimatorKind::ImprovedDimer => Ok(MinModeKind::Dimer),
        minmode_capnp::MinModeEstimatorKind::Lanczos => Ok(MinModeKind::Lanczos),
        minmode_capnp::MinModeEstimatorKind::Davidson
        | minmode_capnp::MinModeEstimatorKind::Artn
        | minmode_capnp::MinModeEstimatorKind::Sella
        | minmode_capnp::MinModeEstimatorKind::GprDimer
        | minmode_capnp::MinModeEstimatorKind::ExactHessian => {
            Err(ConfError::unused("saddleSearch.estimator"))
        }
    }
}

fn map_oci_estimator(kind: refine_capnp::OciMinModeKind) -> Result<MinModeKind, ConfError> {
    match kind {
        refine_capnp::OciMinModeKind::Dimer | refine_capnp::OciMinModeKind::ImprovedDimer => {
            Ok(MinModeKind::Dimer)
        }
        refine_capnp::OciMinModeKind::Lanczos => Ok(MinModeKind::Lanczos),
        refine_capnp::OciMinModeKind::Davidson => Err(ConfError::unused("ociNeb.estimator")),
    }
}

fn map_scheme(kind: common_capnp::FiniteDifferenceScheme) -> Result<FiniteDifference, ConfError> {
    match kind {
        common_capnp::FiniteDifferenceScheme::ForwardOneSided => Ok(FiniteDifference::Forward),
        common_capnp::FiniteDifferenceScheme::CentralTwoPoint => Ok(FiniteDifference::Central),
        common_capnp::FiniteDifferenceScheme::CentralFourPoint => Err(ConfError::unused(
            "finiteDifference.scheme.centralFourPoint",
        )),
    }
}

fn merge_scheme(
    left: Option<FiniteDifference>,
    right: Option<FiniteDifference>,
) -> Result<Option<FiniteDifference>, ConfError> {
    match (left, right) {
        (None, None) => Ok(None),
        (Some(value), None) | (None, Some(value)) => Ok(Some(value)),
        (Some(left), Some(right)) => {
            if left == right {
                Ok(Some(left))
            } else {
                Err(ConfError::conflict(
                    "finite-difference scheme is set twice to different values",
                ))
            }
        }
    }
}

fn method_for_kind(
    kind: optimizer_capnp::OptimizerMethod,
    current: &Method,
    memory: Option<u32>,
) -> Result<Method, ConfError> {
    match kind {
        optimizer_capnp::OptimizerMethod::Lbfgs => {
            // Schema LbfgsConfig.memory is 1..=500. rgmin clamps 0 to 1, so a
            // stored 0 would not be the history the solver runs.
            let memory = match memory {
                Some(memory) => {
                    as_count_max(memory, 1, Some(LBFGS_MEMORY_MAX), "optimizer.lbfgs.memory")?
                }
                None => match current {
                    Method::Lbfgs { memory, .. } => *memory,
                    _ => LBFGS_MEMORY,
                },
            };
            Ok(Method::lbfgs_with_memory(memory))
        }
        optimizer_capnp::OptimizerMethod::Fire => Ok(Method::fire(FireKind::V1)),
        optimizer_capnp::OptimizerMethod::Fire2 => Ok(Method::fire(FireKind::V2)),
        optimizer_capnp::OptimizerMethod::QuickMin => Ok(Method::QuickMin),
        optimizer_capnp::OptimizerMethod::Ode12r => Ok(Method::Ode12r),
        optimizer_capnp::OptimizerMethod::Cg
        | optimizer_capnp::OptimizerMethod::SteepestDescent
        | optimizer_capnp::OptimizerMethod::Rtr
        | optimizer_capnp::OptimizerMethod::Samm
        | optimizer_capnp::OptimizerMethod::LbfgsLineSearch
        | optimizer_capnp::OptimizerMethod::SpectralCg
        | optimizer_capnp::OptimizerMethod::BoxLbfgsB
        | optimizer_capnp::OptimizerMethod::ProjectedGradient
        | optimizer_capnp::OptimizerMethod::HighsLpQp
        | optimizer_capnp::OptimizerMethod::Prfo => Err(ConfError::unused("optimizer.method")),
    }
}

fn optimizer_methods_agree(left: &Method, right: &Method) -> bool {
    match (left, right) {
        (Method::Lbfgs { .. }, Method::Lbfgs { .. }) => true,
        (Method::Fire { kind: left, .. }, Method::Fire { kind: right, .. }) => left == right,
        (Method::QuickMin, Method::QuickMin)
        | (Method::Ode12r, Method::Ode12r)
        | (Method::Bb, Method::Bb) => true,
        _ => false,
    }
}

fn fire_kind(variant: optimizer_capnp::FireVariant) -> Result<FireKind, ConfError> {
    match variant {
        optimizer_capnp::FireVariant::BitzekStandard => Ok(FireKind::V1),
        optimizer_capnp::FireVariant::GuenoleFire2 => Ok(FireKind::V2),
        optimizer_capnp::FireVariant::VariableMetric => {
            Err(ConfError::unused("optimizer.fire.variant"))
        }
    }
}

struct OptimizerEffect {
    method: Option<Method>,
    time_step: Option<f64>,
    max_move: Option<f64>,
    force_tol: Option<f64>,
    quickmin_options: Option<rgmin::QuickMinOptions>,
}

fn read_optimizer(
    current: &Method,
    patch: optimizer_capnp::optimizer_patch::Reader<'_>,
) -> Result<OptimizerEffect, ConfError> {
    reject_group!(patch.has_precon(), "optimizer.precon");
    reject_group!(patch.has_manifold(), "optimizer.manifold");
    reject_group!(patch.has_constraints(), "optimizer.constraints");
    reject_group!(patch.has_cg(), "optimizer.cg");
    reject_group!(patch.has_sd(), "optimizer.sd");
    reject_group!(patch.has_ode12r(), "optimizer.ode12r");
    reject_group!(patch.has_rtr(), "optimizer.rtr");
    reject_group!(patch.has_samm(), "optimizer.samm");
    reject_group!(patch.has_scg(), "optimizer.scg");
    reject_set!(
        patch.has_backend(),
        patch.get_backend(),
        optimizer_capnp::opt_optimizer_backend,
        "optimizer.backend"
    );
    reject_set!(
        patch.has_max_euclidean_move_angstrom(),
        patch.get_max_euclidean_move_angstrom(),
        common_capnp::opt_float64,
        "optimizer.maxEuclideanMoveAngstrom"
    );
    reject_set!(
        patch.has_accept_policy(),
        patch.get_accept_policy(),
        optimizer_capnp::opt_step_accept_policy,
        "optimizer.acceptPolicy"
    );
    reject_set!(
        patch.has_nonmonotone_window(),
        patch.get_nonmonotone_window(),
        common_capnp::opt_u_int32,
        "optimizer.nonmonotoneWindow"
    );
    reject_set!(
        patch.has_precon_kind(),
        patch.get_precon_kind(),
        optimizer_capnp::opt_precon_kind,
        "optimizer.preconKind"
    );

    let kind = opt_enum!(
        patch.has_method(),
        patch.get_method(),
        optimizer_capnp::opt_optimizer_method
    )?;
    let memory = if patch.has_lbfgs() {
        read_lbfgs_memory(patch.get_lbfgs()?)?
    } else {
        None
    };
    let (fire_time, variant) = if patch.has_fire() {
        read_fire(patch.get_fire()?)?
    } else {
        (None, None)
    };
    let (quick_time, quickmin_options) = if patch.has_quick_min() {
        read_quick_min(patch.get_quick_min()?)?
    } else {
        (None, None)
    };
    let time_step = merge_f64(fire_time, quick_time, "optimizer.timeStepFs")?;
    let max_move = check_f64(
        opt_which!(
            patch.has_max_atom_move_angstrom(),
            patch.get_max_atom_move_angstrom(),
            common_capnp::opt_float64
        )?,
        "optimizer.maxAtomMoveAngstrom",
    )?;
    let force_tol = if patch.has_convergence() {
        read_convergence(patch.get_convergence()?)?
    } else {
        None
    };

    let mut method = current.clone();
    let mut changed = false;
    if let Some(kind) = kind {
        method = method_for_kind(kind, current, memory)?;
        changed = true;
    }
    if let Some(memory) = memory {
        match &method {
            Method::Lbfgs { .. } => {
                method = Method::lbfgs_with_memory(as_count_max(
                    memory,
                    1,
                    Some(LBFGS_MEMORY_MAX),
                    "optimizer.lbfgs.memory",
                )?);
                changed = true;
            }
            _ => return Err(ConfError::unused("optimizer.lbfgs.memory")),
        }
    }
    if let Some(variant) = variant {
        let want = fire_kind(variant)?;
        let from_method = kind.and_then(|selected| match selected {
            optimizer_capnp::OptimizerMethod::Fire => Some(FireKind::V1),
            optimizer_capnp::OptimizerMethod::Fire2 => Some(FireKind::V2),
            _ => None,
        });
        if from_method.is_some() && from_method != Some(want) {
            return Err(ConfError::conflict(
                "optimizer.method and optimizer.fire.variant disagree",
            ));
        }
        if !matches!(method, Method::Fire { .. }) {
            return Err(ConfError::unused("optimizer.fire.variant"));
        }
        method = Method::fire(want);
        changed = true;
    }
    if quickmin_options.is_some()
        && kind.is_some()
        && !matches!(kind, Some(optimizer_capnp::OptimizerMethod::QuickMin))
    {
        return Err(ConfError::conflict(
            "optimizer.method and optimizer.quickMin.variant disagree",
        ));
    }

    Ok(OptimizerEffect {
        method: changed.then_some(method),
        time_step,
        max_move,
        force_tol,
        quickmin_options,
    })
}

fn read_lbfgs_memory(
    patch: optimizer_capnp::lbfgs_patch::Reader<'_>,
) -> Result<Option<u32>, ConfError> {
    reject_set!(
        patch.has_inverse_curvature(),
        patch.get_inverse_curvature(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.inverseCurvature"
    );
    reject_set!(
        patch.has_max_inverse_curvature(),
        patch.get_max_inverse_curvature(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.maxInverseCurvature"
    );
    reject_set!(
        patch.has_auto_scale(),
        patch.get_auto_scale(),
        common_capnp::opt_bool,
        "optimizer.lbfgs.autoScale"
    );
    reject_set!(
        patch.has_angle_reset(),
        patch.get_angle_reset(),
        common_capnp::opt_bool,
        "optimizer.lbfgs.angleReset"
    );
    reject_set!(
        patch.has_distance_reset(),
        patch.get_distance_reset(),
        common_capnp::opt_bool,
        "optimizer.lbfgs.distanceReset"
    );
    reject_set!(
        patch.has_curvature_policy(),
        patch.get_curvature_policy(),
        optimizer_capnp::opt_lbfgs_curvature_policy,
        "optimizer.lbfgs.curvaturePolicy"
    );
    reject_set!(
        patch.has_h0_scaling(),
        patch.get_h0_scaling(),
        optimizer_capnp::opt_lbfgs_h0_scaling,
        "optimizer.lbfgs.h0Scaling"
    );
    reject_set!(
        patch.has_secant_kind(),
        patch.get_secant_kind(),
        optimizer_capnp::opt_lbfgs_secant_kind,
        "optimizer.lbfgs.secantKind"
    );
    reject_set!(
        patch.has_project_rigid_modes(),
        patch.get_project_rigid_modes(),
        common_capnp::opt_bool,
        "optimizer.lbfgs.projectRigidModes"
    );
    reject_set!(
        patch.has_cautious_epsilon(),
        patch.get_cautious_epsilon(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.cautiousEpsilon"
    );
    reject_set!(
        patch.has_cautious_alpha(),
        patch.get_cautious_alpha(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.cautiousAlpha"
    );
    reject_set!(
        patch.has_powell_damping_theta(),
        patch.get_powell_damping_theta(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.powellDampingTheta"
    );
    reject_set!(
        patch.has_finite_difference_step(),
        patch.get_finite_difference_step(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.finiteDifferenceStep"
    );
    reject_set!(
        patch.has_sketch_history(),
        patch.get_sketch_history(),
        common_capnp::opt_u_int32,
        "optimizer.lbfgs.sketchHistory"
    );
    reject_set!(
        patch.has_sketch_seed(),
        patch.get_sketch_seed(),
        common_capnp::opt_u_int64,
        "optimizer.lbfgs.sketchSeed"
    );
    reject_set!(
        patch.has_sketch_h0_rank(),
        patch.get_sketch_h0_rank(),
        common_capnp::opt_u_int32,
        "optimizer.lbfgs.sketchH0Rank"
    );
    reject_set!(
        patch.has_sketch_h0_epsilon(),
        patch.get_sketch_h0_epsilon(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.sketchH0Epsilon"
    );
    reject_set!(
        patch.has_newton_agreement(),
        patch.get_newton_agreement(),
        common_capnp::opt_float64,
        "optimizer.lbfgs.newtonAgreement"
    );
    reject_set!(
        patch.has_extra_updates(),
        patch.get_extra_updates(),
        common_capnp::opt_u_int32,
        "optimizer.lbfgs.extraUpdates"
    );
    reject_set!(
        patch.has_step_kind(),
        patch.get_step_kind(),
        common_capnp::opt_text,
        "optimizer.lbfgs.stepKind"
    );
    opt_which!(
        patch.has_memory(),
        patch.get_memory(),
        common_capnp::opt_u_int32
    )
}

fn read_fire(
    patch: optimizer_capnp::fire_patch::Reader<'_>,
) -> Result<(Option<f64>, Option<optimizer_capnp::FireVariant>), ConfError> {
    reject_set!(
        patch.has_max_time_step_fs(),
        patch.get_max_time_step_fs(),
        common_capnp::opt_float64,
        "optimizer.fire.maxTimeStepFs"
    );
    reject_set!(
        patch.has_min_time_step_fs(),
        patch.get_min_time_step_fs(),
        common_capnp::opt_float64,
        "optimizer.fire.minTimeStepFs"
    );
    reject_set!(
        patch.has_eon_time_unit_scale_fs(),
        patch.get_eon_time_unit_scale_fs(),
        common_capnp::opt_float64,
        "optimizer.fire.eonTimeUnitScaleFs"
    );
    reject_set!(
        patch.has_integrator(),
        patch.get_integrator(),
        optimizer_capnp::opt_fire_integrator,
        "optimizer.fire.integrator"
    );
    reject_set!(
        patch.has_alpha_start(),
        patch.get_alpha_start(),
        common_capnp::opt_float64,
        "optimizer.fire.alphaStart"
    );
    reject_set!(
        patch.has_f_alpha(),
        patch.get_f_alpha(),
        common_capnp::opt_float64,
        "optimizer.fire.fAlpha"
    );
    reject_set!(
        patch.has_f_inc(),
        patch.get_f_inc(),
        common_capnp::opt_float64,
        "optimizer.fire.fInc"
    );
    reject_set!(
        patch.has_f_dec(),
        patch.get_f_dec(),
        common_capnp::opt_float64,
        "optimizer.fire.fDec"
    );
    reject_set!(
        patch.has_n_min(),
        patch.get_n_min(),
        common_capnp::opt_u_int32,
        "optimizer.fire.nMin"
    );
    reject_set!(
        patch.has_max_backtracks(),
        patch.get_max_backtracks(),
        common_capnp::opt_u_int32,
        "optimizer.fire.maxBacktracks"
    );
    reject_set!(
        patch.has_abc_fire(),
        patch.get_abc_fire(),
        common_capnp::opt_bool,
        "optimizer.fire.abcFire"
    );
    reject_set!(
        patch.has_cap_two_step_overshoot(),
        patch.get_cap_two_step_overshoot(),
        common_capnp::opt_bool,
        "optimizer.fire.capTwoStepOvershoot"
    );
    let time_step = check_positive(
        opt_which!(
            patch.has_time_step_fs(),
            patch.get_time_step_fs(),
            common_capnp::opt_float64
        )?,
        "optimizer.fire.timeStepFs",
    )?;
    let variant = opt_enum!(
        patch.has_variant(),
        patch.get_variant(),
        optimizer_capnp::opt_fire_variant
    )?;
    Ok((time_step, variant))
}

fn map_quickmin_variant(
    variant: optimizer_capnp::QuickMinVariant,
) -> Result<rgmin::QuickMinOptions, ConfError> {
    match variant {
        optimizer_capnp::QuickMinVariant::EonFixedStep => Ok(rgmin::QuickMinOptions::eon()),
        optimizer_capnp::QuickMinVariant::RgminAdaptiveStep => Ok(rgmin::QuickMinOptions::rgmin()),
    }
}

fn read_quick_min(
    patch: optimizer_capnp::quick_min_patch::Reader<'_>,
) -> Result<(Option<f64>, Option<rgmin::QuickMinOptions>), ConfError> {
    reject_set!(
        patch.has_steepest_descent_fallback(),
        patch.get_steepest_descent_fallback(),
        common_capnp::opt_bool,
        "optimizer.quickMin.steepestDescentFallback"
    );
    reject_set!(
        patch.has_max_time_step_fs(),
        patch.get_max_time_step_fs(),
        common_capnp::opt_float64,
        "optimizer.quickMin.maxTimeStepFs"
    );
    let time_step = check_positive(
        opt_which!(
            patch.has_time_step_fs(),
            patch.get_time_step_fs(),
            common_capnp::opt_float64
        )?,
        "optimizer.quickMin.timeStepFs",
    )?;
    let options = opt_enum!(
        patch.has_variant(),
        patch.get_variant(),
        optimizer_capnp::opt_quick_min_variant
    )?
    .map(map_quickmin_variant)
    .transpose()?;
    Ok((time_step, options))
}

fn read_convergence(
    patch: convergence_capnp::convergence_patch::Reader<'_>,
) -> Result<Option<f64>, ConfError> {
    if let Some(norm) = opt_enum!(
        patch.has_norm(),
        patch.get_norm(),
        convergence_capnp::opt_force_norm
    )? {
        require_linf(norm)?;
    }
    reject_set!(
        patch.has_energy_tolerance_ev(),
        patch.get_energy_tolerance_ev(),
        common_capnp::opt_float64,
        "convergence.energyToleranceEv"
    );
    reject_set!(
        patch.has_step_tolerance_angstrom(),
        patch.get_step_tolerance_angstrom(),
        common_capnp::opt_float64,
        "convergence.stepToleranceAngstrom"
    );
    reject_set!(
        patch.has_gradient_noise_floor_ev_per_angstrom(),
        patch.get_gradient_noise_floor_ev_per_angstrom(),
        common_capnp::opt_float64,
        "convergence.gradientNoiseFloorEvPerAngstrom"
    );
    reject_set!(
        patch.has_require_positive_curvature(),
        patch.get_require_positive_curvature(),
        common_capnp::opt_bool,
        "convergence.requirePositiveCurvature"
    );
    reject_set!(
        patch.has_max_iterations(),
        patch.get_max_iterations(),
        common_capnp::opt_u_int32,
        "convergence.maxIterations"
    );
    reject_set!(
        patch.has_max_force_calls(),
        patch.get_max_force_calls(),
        common_capnp::opt_u_int32,
        "convergence.maxForceCalls"
    );
    check_nonnegative(
        opt_which!(
            patch.has_force_tolerance_ev_per_angstrom(),
            patch.get_force_tolerance_ev_per_angstrom(),
            common_capnp::opt_float64
        )?,
        "convergence.forceToleranceEvPerAngstrom",
    )
}

fn apply_spring(
    spring: &mut SpringKind,
    patch: band_capnp::spring_patch::Reader<'_>,
) -> Result<(), ConfError> {
    reject_set!(
        patch.has_om_action_scale(),
        patch.get_om_action_scale(),
        common_capnp::opt_float64,
        "spring.omActionScale"
    );
    reject_set!(
        patch.has_om_optimize_k(),
        patch.get_om_optimize_k(),
        common_capnp::opt_bool,
        "spring.omOptimizeK"
    );
    reject_set!(
        patch.has_om_k_min(),
        patch.get_om_k_min(),
        common_capnp::opt_float64,
        "spring.omKMin"
    );
    reject_set!(
        patch.has_om_k_max(),
        patch.get_om_k_max(),
        common_capnp::opt_float64,
        "spring.omKMax"
    );
    reject_set!(
        patch.has_elastic_band_scale(),
        patch.get_elastic_band_scale(),
        common_capnp::opt_float64,
        "spring.elasticBandScale"
    );
    reject_set!(
        patch.has_restore_perpendicular_spring_when_no_ci(),
        patch.get_restore_perpendicular_spring_when_no_ci(),
        common_capnp::opt_bool,
        "spring.restorePerpendicularSpringWhenNoCi"
    );
    reject_set!(
        patch.has_ew_trigger_force_ev_per_angstrom(),
        patch.get_ew_trigger_force_ev_per_angstrom(),
        common_capnp::opt_float64,
        "spring.ewTriggerForceEvPerAngstrom"
    );

    let kind = opt_enum!(
        patch.has_kind(),
        patch.get_kind(),
        band_capnp::opt_spring_kind
    )?;
    let constant = check_f64(
        opt_which!(
            patch.has_constant_ev_per_angstrom2(),
            patch.get_constant_ev_per_angstrom2(),
            common_capnp::opt_float64
        )?,
        "spring.constantEvPerAngstrom2",
    )?;
    let weights = read_f64_list(patch.has_segment_weights(), || patch.get_segment_weights())?;
    let k_min = check_f64(
        opt_which!(
            patch.has_ew_k_min_ev_per_angstrom2(),
            patch.get_ew_k_min_ev_per_angstrom2(),
            common_capnp::opt_float64
        )?,
        "spring.ewKMinEvPerAngstrom2",
    )?;
    let k_max = check_f64(
        opt_which!(
            patch.has_ew_k_max_ev_per_angstrom2(),
            patch.get_ew_k_max_ev_per_angstrom2(),
            common_capnp::opt_float64
        )?,
        "spring.ewKMaxEvPerAngstrom2",
    )?;
    let reference = opt_enum!(
        patch.has_ew_energy_reference(),
        patch.get_ew_energy_reference(),
        band_capnp::opt_energy_reference
    )?;

    if let Some(kind) = kind {
        *spring = spring_from_kind(kind, spring, constant, weights, k_min, k_max, reference)?;
    } else {
        overlay_spring(spring, constant, weights, k_min, k_max, reference)?;
    }
    Ok(())
}

fn read_f64_list<'a>(
    has: bool,
    read: impl FnOnce() -> capnp::Result<common_capnp::opt_float64_list::Reader<'a>>,
) -> Result<Option<Vec<f64>>, ConfError> {
    if !has {
        return Ok(None);
    }
    match read()?.which()? {
        common_capnp::opt_float64_list::Which::Unset(()) => Ok(None),
        common_capnp::opt_float64_list::Which::Value(list) => {
            let list = list?;
            let len = list.len();
            if len == 0 || len > MAX_SEGMENT_WEIGHTS {
                return Err(bad_number(
                    "spring.segmentWeights",
                    "must contain 1 to 1000 finite values",
                ));
            }
            let mut out = Vec::with_capacity(as_usize(len, "spring.segmentWeights")?);
            for value in list.iter() {
                if !value.is_finite() {
                    return Err(bad_number("spring.segmentWeights", "must be finite"));
                }
                out.push(value);
            }
            Ok(Some(out))
        }
    }
}

fn single_k(spring: &SpringKind) -> Option<f64> {
    match spring {
        SpringKind::Uniform { k }
        | SpringKind::OnsagerMachlupLive { k }
        | SpringKind::OnsagerMachlup { k, .. } => Some(*k),
        SpringKind::Weighted { .. } | SpringKind::EnergyWeighted { .. } => None,
    }
}

fn spring_from_kind(
    kind: band_capnp::SpringKind,
    current: &SpringKind,
    constant: Option<f64>,
    weights: Option<Vec<f64>>,
    k_min: Option<f64>,
    k_max: Option<f64>,
    reference: Option<band_capnp::EnergyReference>,
) -> Result<SpringKind, ConfError> {
    match kind {
        band_capnp::SpringKind::Uniform => {
            reject_weighted_or_ew(weights, k_min, k_max, reference)?;
            Ok(SpringKind::Uniform {
                k: constant.or_else(|| single_k(current)).unwrap_or(5.0),
            })
        }
        band_capnp::SpringKind::OnsagerMachlup => {
            reject_weighted_or_ew(weights, k_min, k_max, reference)?;
            Ok(SpringKind::OnsagerMachlupLive {
                k: constant.or_else(|| single_k(current)).unwrap_or(5.0),
            })
        }
        band_capnp::SpringKind::WeightedSegment => {
            if constant.is_some() || k_min.is_some() || k_max.is_some() || reference.is_some() {
                return Err(ConfError::conflict(
                    "weighted springs do not take a single constant or energy-weighted bounds",
                ));
            }
            let ks = match weights {
                Some(ks) => ks,
                None => match current {
                    SpringKind::Weighted { ks } => ks.clone(),
                    _ => {
                        return Err(ConfError::Validation(
                            "weighted springs need segmentWeights".into(),
                        ));
                    }
                },
            };
            Ok(SpringKind::Weighted { ks })
        }
        band_capnp::SpringKind::EnergyWeighted => {
            if constant.is_some() || weights.is_some() {
                return Err(ConfError::conflict(
                    "energy-weighted springs do not take a single constant or segment weights",
                ));
            }
            let (cur_min, cur_max, cur_ref, ends) = match current {
                SpringKind::EnergyWeighted {
                    k_min,
                    k_max,
                    reference,
                    ends,
                } => (Some(*k_min), Some(*k_max), Some(*reference), *ends),
                _ => (None, None, None, EnergyEnds::default()),
            };
            let k_min = k_min.or(cur_min).ok_or_else(|| {
                ConfError::Validation("energy-weighted springs need ewKMin".into())
            })?;
            let k_max = k_max.or(cur_max).ok_or_else(|| {
                ConfError::Validation("energy-weighted springs need ewKMax".into())
            })?;
            let reference = match reference {
                Some(band_capnp::EnergyReference::HigherEndpoint) => {
                    EnergyReference::HigherEndpoint
                }
                Some(band_capnp::EnergyReference::LowerEndpoint) => EnergyReference::LowerEndpoint,
                None => cur_ref.unwrap_or(EnergyReference::HigherEndpoint),
            };
            require_ew_bounds(k_min, k_max)?;
            Ok(SpringKind::EnergyWeighted {
                k_min,
                k_max,
                reference,
                ends,
            })
        }
        band_capnp::SpringKind::ElasticBand | band_capnp::SpringKind::Geometric => {
            Err(ConfError::unused("spring.kind"))
        }
    }
}

fn require_ew_bounds(k_min: f64, k_max: f64) -> Result<(), ConfError> {
    if k_min.is_finite() && k_max.is_finite() && k_min > 0.0 && k_min <= k_max {
        Ok(())
    } else {
        Err(ConfError::Validation(
            "energy-weighted springs need 0 < ewKMin <= ewKMax".into(),
        ))
    }
}

fn reject_weighted_or_ew(
    weights: Option<Vec<f64>>,
    k_min: Option<f64>,
    k_max: Option<f64>,
    reference: Option<band_capnp::EnergyReference>,
) -> Result<(), ConfError> {
    if weights.is_some() || k_min.is_some() || k_max.is_some() || reference.is_some() {
        Err(ConfError::conflict(
            "this spring kind does not take segment weights or energy-weighted bounds",
        ))
    } else {
        Ok(())
    }
}

fn overlay_spring(
    spring: &mut SpringKind,
    constant: Option<f64>,
    weights: Option<Vec<f64>>,
    k_min: Option<f64>,
    k_max: Option<f64>,
    reference: Option<band_capnp::EnergyReference>,
) -> Result<(), ConfError> {
    if constant.is_some() && weights.is_some() {
        return Err(ConfError::conflict(
            "spring constant and segment weights are both set",
        ));
    }
    if let Some(k) = constant {
        match spring {
            SpringKind::Uniform { k: slot }
            | SpringKind::OnsagerMachlupLive { k: slot }
            | SpringKind::OnsagerMachlup { k: slot, .. } => *slot = k,
            SpringKind::Weighted { .. } | SpringKind::EnergyWeighted { .. } => {
                return Err(ConfError::unused("spring.constantEvPerAngstrom2"));
            }
        }
    }
    if let Some(ks) = weights {
        match spring {
            SpringKind::Weighted { ks: slot } => *slot = ks,
            _ => *spring = SpringKind::Weighted { ks },
        }
    }
    if k_min.is_some() || k_max.is_some() || reference.is_some() {
        match spring {
            SpringKind::EnergyWeighted {
                k_min: slot_min,
                k_max: slot_max,
                reference: slot_ref,
                ..
            } => {
                if let Some(value) = k_min {
                    *slot_min = value;
                }
                if let Some(value) = k_max {
                    *slot_max = value;
                }
                if let Some(value) = reference {
                    *slot_ref = match value {
                        band_capnp::EnergyReference::HigherEndpoint => {
                            EnergyReference::HigherEndpoint
                        }
                        band_capnp::EnergyReference::LowerEndpoint => {
                            EnergyReference::LowerEndpoint
                        }
                    };
                }
                require_ew_bounds(*slot_min, *slot_max)?;
            }
            _ => return Err(ConfError::unused("spring.ewKMinEvPerAngstrom2")),
        }
    }
    Ok(())
}

fn apply_climbing(
    climbing: &mut Option<CiConfig>,
    patch: band_capnp::climbing_image_patch::Reader<'_>,
) -> Result<(), ConfError> {
    reject_set!(
        patch.has_arm_when_either_trigger_holds(),
        patch.get_arm_when_either_trigger_holds(),
        common_capnp::opt_bool,
        "climbingImage.armWhenEitherTriggerHolds"
    );
    reject_set!(
        patch.has_accelerated_steepest_step(),
        patch.get_accelerated_steepest_step(),
        common_capnp::opt_bool,
        "climbingImage.acceleratedSteepestStep"
    );
    reject_set!(
        patch.has_step_scale(),
        patch.get_step_scale(),
        common_capnp::opt_float64,
        "climbingImage.stepScale"
    );
    reject_set!(
        patch.has_allow_endpoint_climbing(),
        patch.get_allow_endpoint_climbing(),
        common_capnp::opt_bool,
        "climbingImage.allowEndpointClimbing"
    );
    reject_set!(
        patch.has_peak_policy(),
        patch.get_peak_policy(),
        band_capnp::opt_peak_selection_policy,
        "climbingImage.peakPolicy"
    );
    reject_set!(
        patch.has_max_climbing_peaks(),
        patch.get_max_climbing_peaks(),
        common_capnp::opt_u_int16,
        "climbingImage.maxClimbingPeaks"
    );
    reject_set!(
        patch.has_converged_only_on_climbing_image(),
        patch.get_converged_only_on_climbing_image(),
        common_capnp::opt_bool,
        "climbingImage.convergedOnlyOnClimbingImage"
    );

    let enabled = opt_which!(
        patch.has_enabled(),
        patch.get_enabled(),
        common_capnp::opt_bool
    )?;
    let force = check_pos_inf_ok(
        opt_which!(
            patch.has_trigger_force_ev_per_angstrom(),
            patch.get_trigger_force_ev_per_angstrom(),
            common_capnp::opt_float64
        )?,
        "climbingImage.triggerForceEvPerAngstrom",
    )?;
    let factor = check_pos_inf_ok(
        opt_which!(
            patch.has_trigger_relative_factor(),
            patch.get_trigger_relative_factor(),
            common_capnp::opt_float64
        )?,
        "climbingImage.triggerRelativeFactor",
    )?;
    if enabled == Some(false) {
        if force.is_some() || factor.is_some() {
            return Err(ConfError::conflict(
                "climbing triggers are set while climbingImage.enabled is false",
            ));
        }
        *climbing = None;
        return Ok(());
    }
    if enabled == Some(true) || force.is_some() || factor.is_some() {
        let ci = climbing.get_or_insert_with(CiConfig::default);
        if let Some(force) = force {
            ci.trigger_force = force;
        }
        if let Some(factor) = factor {
            ci.trigger_factor = factor;
        }
    }
    Ok(())
}

fn apply_band_refine(
    cfg: &mut BandConfig,
    patch: refine_capnp::band_refine_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if patch.has_handoff() {
        apply_handoff(&mut cfg.refine, patch.get_handoff()?)?;
    }
    if patch.has_oci_neb() {
        apply_oci_to_min_mode(&mut cfg.min_mode, patch.get_oci_neb()?)?;
    }
    if patch.has_saddle_check() {
        apply_saddle_check(&mut cfg.saddle_check, patch.get_saddle_check()?)?;
    }
    Ok(())
}

fn apply_handoff(
    slot: &mut Option<StepRefine>,
    patch: optimizer_capnp::optimizer_handoff_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if let Some(norm) = opt_enum!(
        patch.has_threshold_norm(),
        patch.get_threshold_norm(),
        convergence_capnp::opt_force_norm
    )? {
        require_linf(norm)?;
    }
    reject_set!(
        patch.has_reset_history_on_switch(),
        patch.get_reset_history_on_switch(),
        common_capnp::opt_bool,
        "refine.handoff.resetHistoryOnSwitch"
    );
    reject_set!(
        patch.has_allow_revert_above_hysteresis_factor(),
        patch.get_allow_revert_above_hysteresis_factor(),
        common_capnp::opt_float64,
        "refine.handoff.allowRevertAboveHysteresisFactor"
    );

    let enabled = opt_which!(
        patch.has_enabled(),
        patch.get_enabled(),
        common_capnp::opt_bool
    )?;
    let secondary = opt_enum!(
        patch.has_secondary_method(),
        patch.get_secondary_method(),
        optimizer_capnp::opt_optimizer_method
    )?;
    let threshold = check_positive(
        opt_which!(
            patch.has_force_threshold_ev_per_angstrom(),
            patch.get_force_threshold_ev_per_angstrom(),
            common_capnp::opt_float64
        )?,
        "refine.handoff.forceThresholdEvPerAngstrom",
    )?;
    let nested = if patch.has_secondary_optimizer_patch() {
        let current = slot
            .as_ref()
            .map(|step| step.method.clone())
            .unwrap_or_else(|| Method::lbfgs_with_memory(LBFGS_MEMORY));
        Some(read_optimizer(
            &current,
            patch.get_secondary_optimizer_patch()?,
        )?)
    } else {
        None
    };
    if let Some(effect) = &nested
        && (effect.time_step.is_some()
            || effect.max_move.is_some()
            || effect.force_tol.is_some()
            || effect.quickmin_options.is_some())
    {
        return Err(ConfError::unused("refine.handoff.secondaryOptimizerPatch"));
    }
    if enabled == Some(false) {
        if secondary.is_some()
            || threshold.is_some()
            || nested.as_ref().and_then(|e| e.method.clone()).is_some()
        {
            return Err(ConfError::conflict(
                "handoff fields are set while refine.handoff.enabled is false",
            ));
        }
        *slot = None;
        return Ok(());
    }
    let current_method = slot
        .as_ref()
        .map(|step| step.method.clone())
        .unwrap_or_else(|| Method::lbfgs_with_memory(LBFGS_MEMORY));
    let secondary_method = secondary
        .map(|kind| method_for_kind(kind, &current_method, None))
        .transpose()?;
    let nested_method = nested.as_ref().and_then(|effect| effect.method.clone());
    if let (Some(left), Some(right)) = (&secondary_method, &nested_method)
        && !optimizer_methods_agree(left, right)
    {
        return Err(ConfError::conflict(
            "refine.handoff.secondaryMethod and refine.handoff.secondaryOptimizerPatch disagree",
        ));
    }
    let touches = secondary.is_some()
        || threshold.is_some()
        || enabled == Some(true)
        || nested_method.is_some();
    if !touches {
        return Ok(());
    }
    let step = slot.get_or_insert_with(StepRefine::default);
    // Nested LBFGS memory wins when both sides are the same method family.
    if let Some(method) = nested_method.or(secondary_method) {
        step.method = method;
    }
    if let Some(threshold) = threshold {
        step.threshold = threshold;
    }
    Ok(())
}

struct OciFields {
    mode: Option<refine_capnp::OciNebMode>,
    trigger_force: Option<f64>,
    trigger_factor: Option<f64>,
    max_steps: Option<u32>,
    angle: Option<f64>,
    estimator: Option<MinModeKind>,
    lanczos_rel: Option<f64>,
    rotations: Option<u32>,
    perturbation: Option<f64>,
    keep_improving: Option<bool>,
}

fn read_oci(patch: refine_capnp::oci_neb_refine_patch::Reader<'_>) -> Result<OciFields, ConfError> {
    reject_set!(
        patch.has_diverged_force_factor(),
        patch.get_diverged_force_factor(),
        common_capnp::opt_float64,
        "ociNeb.divergedForceFactor"
    );
    reject_set!(
        patch.has_fallback_to_standard_ci_on_mode_loss(),
        patch.get_fallback_to_standard_ci_on_mode_loss(),
        common_capnp::opt_bool,
        "ociNeb.fallbackToStandardCiOnModeLoss"
    );
    reject_set!(
        patch.has_evaluate_image1(),
        patch.get_evaluate_image1(),
        common_capnp::opt_bool,
        "ociNeb.evaluateImage1"
    );
    reject_set!(
        patch.has_imspe_soft_threshold(),
        patch.get_imspe_soft_threshold(),
        common_capnp::opt_float64,
        "ociNeb.imspeSoftThreshold"
    );
    if patch.get_has_max_phases() || patch.get_has_max_inner_iterations() {
        return Err(ConfError::unused("ociNeb.maxPhases"));
    }

    let mode = opt_enum!(
        patch.has_mode(),
        patch.get_mode(),
        refine_capnp::opt_oci_neb_mode
    )?;
    let trigger_force = check_nonnegative(
        opt_which!(
            patch.has_trigger_force_ev_per_angstrom(),
            patch.get_trigger_force_ev_per_angstrom(),
            common_capnp::opt_float64
        )?,
        "ociNeb.triggerForceEvPerAngstrom",
    )?;
    let trigger_factor = check_pos_inf_ok(
        opt_which!(
            patch.has_trigger_relative_factor(),
            patch.get_trigger_relative_factor(),
            common_capnp::opt_float64
        )?,
        "ociNeb.triggerRelativeFactor",
    )?;
    let max_steps = if patch.get_has_max_steps() {
        Some(read_count_limit(
            patch.has_max_steps(),
            || patch.get_max_steps(),
            "ociNeb.maxSteps",
        )?)
    } else {
        None
    };
    let angle = check_f64(
        opt_which!(
            patch.has_angle_tolerance_cos(),
            patch.get_angle_tolerance_cos(),
            common_capnp::opt_float64
        )?,
        "ociNeb.angleToleranceCos",
    )?;
    let estimator = opt_enum!(
        patch.has_estimator(),
        patch.get_estimator(),
        refine_capnp::opt_oci_min_mode_kind
    )?
    .map(map_oci_estimator)
    .transpose()?;
    let lanczos_rel = check_nonnegative(
        opt_which!(
            patch.has_lanczos_rel_tol(),
            patch.get_lanczos_rel_tol(),
            common_capnp::opt_float64
        )?,
        "ociNeb.lanczosRelTol",
    )?;
    let lanczos_steps = opt_which!(
        patch.has_lanczos_max_steps(),
        patch.get_lanczos_max_steps(),
        common_capnp::opt_u_int32
    )?;
    let max_rotations = opt_which!(
        patch.has_max_rotation_iterations(),
        patch.get_max_rotation_iterations(),
        common_capnp::opt_u_int32
    )?;
    let rotations = merge_u32(lanczos_steps, max_rotations, "ociNeb.maxRotationIterations")?;
    let perturbation = check_positive(
        opt_which!(
            patch.has_perturbation_angstrom(),
            patch.get_perturbation_angstrom(),
            common_capnp::opt_float64
        )?,
        "ociNeb.perturbationAngstrom",
    )?;
    let keep_improving = opt_which!(
        patch.has_keep_improving(),
        patch.get_keep_improving(),
        common_capnp::opt_bool
    )?;
    Ok(OciFields {
        mode,
        trigger_force,
        trigger_factor,
        max_steps,
        angle,
        estimator,
        lanczos_rel,
        rotations,
        perturbation,
        keep_improving,
    })
}

fn read_count_limit<'a>(
    has: bool,
    read: impl FnOnce() -> capnp::Result<common_capnp::count_limit::Reader<'a>>,
    field: &str,
) -> Result<u32, ConfError> {
    if !has {
        return Err(ConfError::Validation(format!(
            "rgconf field `{field}` is marked set but the union is missing"
        )));
    }
    match read()?.which()? {
        common_capnp::count_limit::Which::ConditionDriven(()) => Err(ConfError::unused(field)),
        common_capnp::count_limit::Which::Limited(count) => Ok(count),
    }
}

fn reject_unsupported_oci_mode(mode: Option<refine_capnp::OciNebMode>) -> Result<(), ConfError> {
    match mode {
        None
        | Some(refine_capnp::OciNebMode::Disabled | refine_capnp::OciNebMode::InlinePeakImage) => {
            Ok(())
        }
        Some(
            refine_capnp::OciNebMode::PostBandRefinement
            | refine_capnp::OciNebMode::HybridInlineAndPost,
        ) => Err(ConfError::unused("ociNeb.mode")),
    }
}

fn require_ocineb_ranges(fields: &OciFields) -> Result<(), ConfError> {
    if let Some(factor) = fields.trigger_factor
        && !factor.is_finite()
    {
        return Err(bad_number(
            "ociNeb.triggerRelativeFactor",
            "must be finite and >= 0",
        ));
    }
    if let Some(angle) = fields.angle
        && !(angle <= 1.0 && angle + 1e-4 >= std::f64::consts::FRAC_1_SQRT_2)
    {
        return Err(bad_number(
            "ociNeb.angleToleranceCos",
            "must be between 1/sqrt(2) and 1",
        ));
    }
    Ok(())
}

fn require_refine_ranges(fields: &OciFields) -> Result<(), ConfError> {
    if let Some(angle) = fields.angle
        && !(0.0..=1.0).contains(&angle)
    {
        return Err(bad_number(
            "ociNeb.angleToleranceCos",
            "must be in [0, 1] for min-mode refinement",
        ));
    }
    if let Some(tolerance) = fields.lanczos_rel
        && !(tolerance.is_finite() && tolerance > 0.0)
    {
        return Err(bad_number("ociNeb.lanczosRelTol", "must be finite and > 0"));
    }
    Ok(())
}

fn oci_touches(fields: &OciFields) -> bool {
    fields.trigger_force.is_some()
        || fields.trigger_factor.is_some()
        || fields.max_steps.is_some()
        || fields.angle.is_some()
        || fields.estimator.is_some()
        || fields.lanczos_rel.is_some()
        || fields.rotations.is_some()
        || fields.perturbation.is_some()
        || fields.keep_improving.is_some()
}

fn apply_oci_to_min_mode(
    slot: &mut Option<MinModeRefine>,
    patch: refine_capnp::oci_neb_refine_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let fields = read_oci(patch)?;
    reject_unsupported_oci_mode(fields.mode)?;
    let disables = matches!(fields.mode, Some(refine_capnp::OciNebMode::Disabled));
    if disables {
        if oci_touches(&fields) {
            return Err(ConfError::conflict(
                "OCI-NEB fields are set while ociNeb.mode is disabled",
            ));
        }
        *slot = None;
        return Ok(());
    }
    if fields.mode.is_none() && !oci_touches(&fields) {
        return Ok(());
    }
    require_refine_ranges(&fields)?;
    let refine = slot.get_or_insert_with(MinModeRefine::default);
    if let Some(force) = fields.trigger_force {
        refine.trigger_force = force;
    }
    if let Some(factor) = fields.trigger_factor {
        refine.trigger_factor = factor;
    }
    if let Some(steps) = fields.max_steps {
        refine.max_steps = as_count(steps, 1, "ociNeb.maxSteps")?;
    }
    if let Some(angle) = fields.angle {
        refine.alignment_tol = angle;
    }
    if let Some(kind) = fields.estimator {
        refine.kind = kind;
    }
    if let Some(tolerance) = fields.lanczos_rel {
        refine.lanczos_rel_tol = tolerance;
    }
    if let Some(rotations) = fields.rotations {
        refine.max_rotations = as_count(rotations, 1, "ociNeb.maxRotationIterations")?;
    }
    if let Some(step) = fields.perturbation {
        refine.dr = step;
    }
    if let Some(keep) = fields.keep_improving {
        refine.restore_unhelpful = !keep;
    }
    Ok(())
}

fn apply_saddle_check(
    slot: &mut Option<SaddleIndexCheck>,
    patch: refine_capnp::saddle_index_check_patch::Reader<'_>,
) -> Result<(), ConfError> {
    reject_set!(
        patch.has_expected_index(),
        patch.get_expected_index(),
        common_capnp::opt_u_int16,
        "saddleCheck.expectedIndex"
    );
    reject_set!(
        patch.has_zero_eigenvalue_cutoff(),
        patch.get_zero_eigenvalue_cutoff(),
        common_capnp::opt_float64,
        "saddleCheck.zeroEigenvalueCutoff"
    );
    reject_set!(
        patch.has_max_recovery_cycles(),
        patch.get_max_recovery_cycles(),
        common_capnp::opt_u_int32,
        "saddleCheck.maxRecoveryCycles"
    );
    reject_set!(
        patch.has_abort_on_mismatch(),
        patch.get_abort_on_mismatch(),
        common_capnp::opt_bool,
        "saddleCheck.abortOnMismatch"
    );

    let enabled = opt_which!(
        patch.has_enabled(),
        patch.get_enabled(),
        common_capnp::opt_bool
    )?;
    let modes = opt_which!(
        patch.has_num_modes_to_compute(),
        patch.get_num_modes_to_compute(),
        common_capnp::opt_u_int16
    )?;
    let residual = check_positive(
        opt_which!(
            patch.has_krylov_tolerance(),
            patch.get_krylov_tolerance(),
            common_capnp::opt_float64
        )?,
        "saddleCheck.krylovTolerance",
    )?;
    let actions = opt_which!(
        patch.has_max_krylov_iterations(),
        patch.get_max_krylov_iterations(),
        common_capnp::opt_u_int32
    )?;
    let push = check_positive(
        opt_which!(
            patch.has_push_step_angstrom(),
            patch.get_push_step_angstrom(),
            common_capnp::opt_float64
        )?,
        "saddleCheck.pushStepAngstrom",
    )?;
    let (step, scheme) = if patch.has_finite_difference() {
        read_finite_difference(patch.get_finite_difference()?)?
    } else {
        (None, None)
    };
    let touches = modes.is_some()
        || residual.is_some()
        || actions.is_some()
        || push.is_some()
        || step.is_some()
        || scheme.is_some();
    if enabled == Some(false) {
        if touches {
            return Err(ConfError::conflict(
                "saddle-check fields are set while saddleCheck.enabled is false",
            ));
        }
        *slot = None;
        return Ok(());
    }
    if enabled != Some(true) && !touches {
        return Ok(());
    }
    let check = slot.get_or_insert_with(SaddleIndexCheck::default);
    if let Some(modes) = modes {
        check.lowest = as_count(u32::from(modes), 1, "saddleCheck.numModesToCompute")?;
    }
    if let Some(residual) = residual {
        check.residual_tol = residual;
    }
    if let Some(actions) = actions {
        check.max_actions = as_count(actions, 1, "saddleCheck.maxKrylovIterations")?;
    }
    if let Some(step) = step {
        check.dr = step;
    }
    if let Some(scheme) = scheme {
        check.difference = scheme;
    }
    if let Some(push) = push {
        let escape = check.escape.get_or_insert_with(SaddleEscape::default);
        escape.push = push;
    }
    Ok(())
}

struct DimerBits {
    step: Option<f64>,
    scheme: Option<FiniteDifference>,
    rotations_max: Option<u32>,
    converged_angle_deg: Option<f64>,
}

fn read_dimer(patch: minmode_capnp::dimer_patch::Reader<'_>) -> Result<DimerBits, ConfError> {
    reject_set!(
        patch.has_rotation_backend(),
        patch.get_rotation_backend(),
        minmode_capnp::opt_dimer_rotation_backend,
        "dimer.rotationBackend"
    );
    reject_set!(
        patch.has_rotation_optimizer(),
        patch.get_rotation_optimizer(),
        optimizer_capnp::opt_optimizer_method,
        "dimer.rotationOptimizer"
    );
    reject_set!(
        patch.has_finite_angle_rad(),
        patch.get_finite_angle_rad(),
        common_capnp::opt_float64,
        "dimer.finiteAngleRad"
    );
    reject_set!(
        patch.has_torque_min_ev_per_angstrom(),
        patch.get_torque_min_ev_per_angstrom(),
        common_capnp::opt_float64,
        "dimer.torqueMinEvPerAngstrom"
    );
    reject_set!(
        patch.has_torque_max_ev_per_angstrom(),
        patch.get_torque_max_ev_per_angstrom(),
        common_capnp::opt_float64,
        "dimer.torqueMaxEvPerAngstrom"
    );
    reject_set!(
        patch.has_rotations_min(),
        patch.get_rotations_min(),
        common_capnp::opt_u_int32,
        "dimer.rotationsMin"
    );
    reject_set!(
        patch.has_remove_rotation(),
        patch.get_remove_rotation(),
        common_capnp::opt_bool,
        "dimer.removeRotation"
    );
    reject_set!(
        patch.has_lor_residual_tol(),
        patch.get_lor_residual_tol(),
        common_capnp::opt_float64,
        "dimer.lorResidualTol"
    );
    reject_set!(
        patch.has_mode_loss_cosine_tol(),
        patch.get_mode_loss_cosine_tol(),
        common_capnp::opt_float64,
        "dimer.modeLossCosineTol"
    );
    reject_set!(
        patch.has_reseed_rotation_history_on_pullback(),
        patch.get_reseed_rotation_history_on_pullback(),
        common_capnp::opt_bool,
        "dimer.reseedRotationHistoryOnPullback"
    );
    if let Some(improved) = opt_which!(
        patch.has_improved(),
        patch.get_improved(),
        common_capnp::opt_bool
    )? && !improved
    {
        return Err(ConfError::unused("dimer.improved"));
    }
    let (step, scheme) = if patch.has_finite_difference() {
        read_finite_difference(patch.get_finite_difference()?)?
    } else {
        (None, None)
    };
    let rotations_max = opt_which!(
        patch.has_rotations_max(),
        patch.get_rotations_max(),
        common_capnp::opt_u_int32
    )?;
    let converged_angle_deg = check_nonnegative(
        opt_which!(
            patch.has_converged_angle_deg(),
            patch.get_converged_angle_deg(),
            common_capnp::opt_float64
        )?,
        "dimer.convergedAngleDeg",
    )?;
    Ok(DimerBits {
        step,
        scheme,
        rotations_max,
        converged_angle_deg,
    })
}

struct LanczosBits {
    tolerance: Option<f64>,
    max_iterations: Option<u32>,
    step: Option<f64>,
    scheme: Option<FiniteDifference>,
}

fn read_lanczos(patch: minmode_capnp::lanczos_patch::Reader<'_>) -> Result<LanczosBits, ConfError> {
    reject_set!(
        patch.has_quit_early(),
        patch.get_quit_early(),
        common_capnp::opt_bool,
        "lanczos.quitEarly"
    );
    reject_set!(
        patch.has_phva_mobile_atoms(),
        patch.get_phva_mobile_atoms(),
        common_capnp::opt_u_int32_list,
        "lanczos.phvaMobileAtoms"
    );
    reject_set!(
        patch.has_min_cosine_keep_history(),
        patch.get_min_cosine_keep_history(),
        common_capnp::opt_float64,
        "lanczos.minCosineKeepHistory"
    );
    let tolerance = check_nonnegative(
        opt_which!(
            patch.has_tolerance(),
            patch.get_tolerance(),
            common_capnp::opt_float64
        )?,
        "lanczos.tolerance",
    )?;
    let max_iterations = opt_which!(
        patch.has_max_iterations(),
        patch.get_max_iterations(),
        common_capnp::opt_u_int32
    )?;
    let (step, scheme) = if patch.has_finite_difference() {
        read_finite_difference(patch.get_finite_difference()?)?
    } else {
        (None, None)
    };
    Ok(LanczosBits {
        tolerance,
        max_iterations,
        step,
        scheme,
    })
}

fn read_finite_difference(
    patch: common_capnp::finite_difference_patch::Reader<'_>,
) -> Result<(Option<f64>, Option<FiniteDifference>), ConfError> {
    reject_set!(
        patch.has_extrapolation_order(),
        patch.get_extrapolation_order(),
        common_capnp::opt_u_int8,
        "finiteDifference.extrapolationOrder"
    );
    let step = check_positive(
        opt_which!(
            patch.has_step_angstrom(),
            patch.get_step_angstrom(),
            common_capnp::opt_float64
        )?,
        "finiteDifference.stepAngstrom",
    )?;
    let scheme = opt_enum!(
        patch.has_scheme(),
        patch.get_scheme(),
        common_capnp::opt_finite_difference_scheme
    )?
    .map(map_scheme)
    .transpose()?;
    Ok((step, scheme))
}

fn reject_saddle_extras(
    patch: minmode_capnp::saddle_search_patch::Reader<'_>,
) -> Result<(), ConfError> {
    reject_group!(patch.has_refine(), "saddleSearch.refine");
    reject_group!(patch.has_displacement(), "saddleSearch.displacement");
    reject_group!(patch.has_davidson(), "saddleSearch.davidson");
    reject_group!(patch.has_artn(), "saddleSearch.artn");
    reject_group!(patch.has_sella(), "saddleSearch.sella");
    reject_group!(patch.has_gpr_dimer(), "saddleSearch.gprDimer");
    reject_group!(patch.has_index_k(), "saddleSearch.indexK");
    reject_group!(patch.has_irc(), "saddleSearch.irc");
    reject_set!(
        patch.has_max_energy_ev(),
        patch.get_max_energy_ev(),
        common_capnp::opt_float64,
        "saddleSearch.maxEnergyEv"
    );
    reject_set!(
        patch.has_max_single_displace_angstrom(),
        patch.get_max_single_displace_angstrom(),
        common_capnp::opt_float64,
        "saddleSearch.maxSingleDisplaceAngstrom"
    );
    reject_set!(
        patch.has_min_mode_iterations(),
        patch.get_min_mode_iterations(),
        common_capnp::opt_u_int32,
        "saddleSearch.minModeIterations"
    );
    reject_set!(
        patch.has_use_positive_step_scale(),
        patch.get_use_positive_step_scale(),
        common_capnp::opt_bool,
        "saddleSearch.usePositiveStepScale"
    );
    reject_set!(
        patch.has_positive_step_scale(),
        patch.get_positive_step_scale(),
        common_capnp::opt_float64,
        "saddleSearch.positiveStepScale"
    );
    reject_set!(
        patch.has_max_positive_step_angstrom(),
        patch.get_max_positive_step_angstrom(),
        common_capnp::opt_float64,
        "saddleSearch.maxPositiveStepAngstrom"
    );
    reject_set!(
        patch.has_zero_mode_abort_curvature(),
        patch.get_zero_mode_abort_curvature(),
        common_capnp::opt_float64,
        "saddleSearch.zeroModeAbortCurvature"
    );
    reject_set!(
        patch.has_confine_positive(),
        patch.get_confine_positive(),
        common_capnp::opt_bool,
        "saddleSearch.confinePositive"
    );
    reject_set!(
        patch.has_confine_positive_min_force(),
        patch.get_confine_positive_min_force(),
        common_capnp::opt_float64,
        "saddleSearch.confinePositiveMinForce"
    );
    reject_set!(
        patch.has_confine_positive_scale_ratio(),
        patch.get_confine_positive_scale_ratio(),
        common_capnp::opt_float64,
        "saddleSearch.confinePositiveScaleRatio"
    );
    reject_set!(
        patch.has_confine_positive_boost(),
        patch.get_confine_positive_boost(),
        common_capnp::opt_float64,
        "saddleSearch.confinePositiveBoost"
    );
    reject_set!(
        patch.has_confine_positive_min_active(),
        patch.get_confine_positive_min_active(),
        common_capnp::opt_u_int32,
        "saddleSearch.confinePositiveMinActive"
    );
    reject_set!(
        patch.has_bowl_breakout(),
        patch.get_bowl_breakout(),
        common_capnp::opt_bool,
        "saddleSearch.bowlBreakout"
    );
    reject_set!(
        patch.has_bowl_active_atoms(),
        patch.get_bowl_active_atoms(),
        common_capnp::opt_u_int32,
        "saddleSearch.bowlActiveAtoms"
    );
    reject_set!(
        patch.has_nonlocal_count_abort(),
        patch.get_nonlocal_count_abort(),
        common_capnp::opt_u_int32,
        "saddleSearch.nonlocalCountAbort"
    );
    reject_set!(
        patch.has_nonlocal_distance_abort_angstrom(),
        patch.get_nonlocal_distance_abort_angstrom(),
        common_capnp::opt_float64,
        "saddleSearch.nonlocalDistanceAbortAngstrom"
    );
    reject_set!(
        patch.has_remove_rotation(),
        patch.get_remove_rotation(),
        common_capnp::opt_bool,
        "saddleSearch.removeRotation"
    );
    reject_set!(
        patch.has_dynamics_linear_interpolation(),
        patch.get_dynamics_linear_interpolation(),
        common_capnp::opt_bool,
        "saddleSearch.dynamicsLinearInterpolation"
    );
    reject_set!(
        patch.has_dynamics_state_output(),
        patch.get_dynamics_state_output(),
        common_capnp::opt_bool,
        "saddleSearch.dynamicsStateOutput"
    );
    reject_set!(
        patch.has_dynamics_temperature_k(),
        patch.get_dynamics_temperature_k(),
        common_capnp::opt_float64,
        "saddleSearch.dynamicsTemperatureK"
    );
    Ok(())
}

struct PathFields {
    method: Option<band_capnp::PathInitMethod>,
    idpp_max_iterations: Option<u32>,
    idpp_force_tolerance: Option<f64>,
    idpp_max_move: Option<f64>,
    idpp_spring: Option<f64>,
    idpp_optimizer: Option<optimizer_capnp::OptimizerMethod>,
    sidpp_alpha: Option<f64>,
    sidpp_refine: Option<bool>,
    sidpp_spring: Option<f64>,
    sidpp_geodesic: Option<bool>,
    geodesic_image_prior: Option<bool>,
    initial_path: bool,
    use_internal: Option<bool>,
    sidpp_growth: bool,
    sidpp_frontier: Option<f64>,
    sidpp_reparam: Option<bool>,
    geodesic_step: Option<f64>,
    geodesic_grad: Option<f64>,
    geodesic_move: Option<f64>,
    geodesic_lower: Option<f64>,
    geodesic_upper: Option<f64>,
    geodesic_sweeps: Option<u32>,
    geodesic_iterations: Option<u32>,
    geodesic_memory: Option<u32>,
    geodesic_samples: Option<u32>,
    geodesic_images: Option<u32>,
    geodesic_seed: Option<u64>,
}

fn read_path(patch: band_capnp::path_init_patch::Reader<'_>) -> Result<PathFields, ConfError> {
    let method = opt_enum!(
        patch.has_method(),
        patch.get_method(),
        band_capnp::opt_path_init_method
    )?;
    let idpp_max_iterations = opt_which!(
        patch.has_idpp_max_iterations(),
        patch.get_idpp_max_iterations(),
        common_capnp::opt_u_int32
    )?;
    let idpp_force_tolerance = check_positive(
        opt_which!(
            patch.has_idpp_force_tolerance(),
            patch.get_idpp_force_tolerance(),
            common_capnp::opt_float64
        )?,
        "pathInit.idppForceTolerance",
    )?;
    let idpp_max_move = check_positive(
        opt_which!(
            patch.has_idpp_max_move_angstrom(),
            patch.get_idpp_max_move_angstrom(),
            common_capnp::opt_float64
        )?,
        "pathInit.idppMaxMoveAngstrom",
    )?;
    let idpp_spring = check_f64(
        opt_which!(
            patch.has_idpp_spring_constant(),
            patch.get_idpp_spring_constant(),
            common_capnp::opt_float64
        )?,
        "pathInit.idppSpringConstant",
    )?;
    let idpp_optimizer = opt_enum!(
        patch.has_idpp_optimizer(),
        patch.get_idpp_optimizer(),
        optimizer_capnp::opt_optimizer_method
    )?;
    let sidpp_alpha = check_f64(
        opt_which!(
            patch.has_sidpp_alpha_grow(),
            patch.get_sidpp_alpha_grow(),
            common_capnp::opt_float64
        )?,
        "pathInit.sidppAlphaGrow",
    )?;
    let sidpp_refine = opt_which!(
        patch.has_sidpp_refine_frames(),
        patch.get_sidpp_refine_frames(),
        common_capnp::opt_bool
    )?;
    let sidpp_spring = check_f64(
        opt_which!(
            patch.has_sidpp_spring_constant(),
            patch.get_sidpp_spring_constant(),
            common_capnp::opt_float64
        )?,
        "pathInit.sidppSpringConstant",
    )?;
    let sidpp_geodesic = opt_which!(
        patch.has_sidpp_geodesic(),
        patch.get_sidpp_geodesic(),
        common_capnp::opt_bool
    )?;
    let geodesic_image_prior = opt_which!(
        patch.has_geodesic_image_prior(),
        patch.get_geodesic_image_prior(),
        common_capnp::opt_bool
    )?;
    let initial_path = text_is_set(patch.has_initial_path_input(), || {
        patch.get_initial_path_input()
    })?;
    let use_internal = opt_which!(
        patch.has_use_internal_coords(),
        patch.get_use_internal_coords(),
        common_capnp::opt_bool
    )?;
    let sidpp_growth = opt_which!(
        patch.has_sidpp_growth(),
        patch.get_sidpp_growth(),
        band_capnp::opt_sidpp_growth
    )?
    .is_some();
    let sidpp_frontier = check_f64(
        opt_which!(
            patch.has_sidpp_frontier_tolerance(),
            patch.get_sidpp_frontier_tolerance(),
            common_capnp::opt_float64
        )?,
        "pathInit.sidppFrontierTolerance",
    )?;
    let sidpp_reparam = opt_which!(
        patch.has_sidpp_reparameterize(),
        patch.get_sidpp_reparameterize(),
        common_capnp::opt_bool
    )?;
    let geodesic_step = check_positive(
        opt_which!(
            patch.has_geodesic_step_tolerance(),
            patch.get_geodesic_step_tolerance(),
            common_capnp::opt_float64
        )?,
        "pathInit.geodesicStepTolerance",
    )?;
    let geodesic_grad = check_positive(
        opt_which!(
            patch.has_geodesic_grad_tolerance(),
            patch.get_geodesic_grad_tolerance(),
            common_capnp::opt_float64
        )?,
        "pathInit.geodesicGradTolerance",
    )?;
    let geodesic_move = check_positive(
        opt_which!(
            patch.has_geodesic_max_move_angstrom(),
            patch.get_geodesic_max_move_angstrom(),
            common_capnp::opt_float64
        )?,
        "pathInit.geodesicMaxMoveAngstrom",
    )?;
    let geodesic_lower = check_lower_ratio(
        opt_which!(
            patch.has_geodesic_lower_ratio(),
            patch.get_geodesic_lower_ratio(),
            common_capnp::opt_float64
        )?,
        "pathInit.geodesicLowerRatio",
    )?;
    let geodesic_upper = check_upper_ratio(
        opt_which!(
            patch.has_geodesic_upper_ratio(),
            patch.get_geodesic_upper_ratio(),
            common_capnp::opt_float64
        )?,
        "pathInit.geodesicUpperRatio",
    )?;
    let geodesic_sweeps = opt_which!(
        patch.has_geodesic_max_sweeps(),
        patch.get_geodesic_max_sweeps(),
        common_capnp::opt_u_int32
    )?;
    let geodesic_iterations = opt_which!(
        patch.has_geodesic_max_iterations(),
        patch.get_geodesic_max_iterations(),
        common_capnp::opt_u_int32
    )?;
    let geodesic_memory = opt_which!(
        patch.has_geodesic_lbfgs_memory(),
        patch.get_geodesic_lbfgs_memory(),
        common_capnp::opt_u_int32
    )?;
    let geodesic_samples = opt_which!(
        patch.has_geodesic_bound_samples(),
        patch.get_geodesic_bound_samples(),
        common_capnp::opt_u_int32
    )?;
    let geodesic_images = opt_which!(
        patch.has_geodesic_max_images(),
        patch.get_geodesic_max_images(),
        common_capnp::opt_u_int32
    )?;
    let geodesic_seed = opt_which!(
        patch.has_geodesic_seed(),
        patch.get_geodesic_seed(),
        common_capnp::opt_u_int64
    )?;
    Ok(PathFields {
        method,
        idpp_max_iterations,
        idpp_force_tolerance,
        idpp_max_move,
        idpp_spring,
        idpp_optimizer,
        sidpp_alpha,
        sidpp_refine,
        sidpp_spring,
        sidpp_geodesic,
        geodesic_image_prior,
        initial_path,
        use_internal,
        sidpp_growth,
        sidpp_frontier,
        sidpp_reparam,
        geodesic_step,
        geodesic_grad,
        geodesic_move,
        geodesic_lower,
        geodesic_upper,
        geodesic_sweeps,
        geodesic_iterations,
        geodesic_memory,
        geodesic_samples,
        geodesic_images,
        geodesic_seed,
    })
}

fn text_is_set<'a>(
    has: bool,
    read: impl FnOnce() -> capnp::Result<common_capnp::opt_text::Reader<'a>>,
) -> Result<bool, ConfError> {
    if !has {
        return Ok(false);
    }
    match read()?.which()? {
        common_capnp::opt_text::Which::Unset(()) => Ok(false),
        common_capnp::opt_text::Which::Value(_) => Ok(true),
    }
}

fn reject_path_unless_idpp(fields: &PathFields) -> Result<(), ConfError> {
    if fields.idpp_spring.is_some() {
        return Err(ConfError::unused("pathInit.idppSpringConstant"));
    }
    if fields.sidpp_alpha.is_some()
        || fields.sidpp_refine.is_some()
        || fields.sidpp_spring.is_some()
        || fields.sidpp_geodesic.is_some()
        || fields.geodesic_image_prior.is_some()
        || fields.initial_path
        || fields.use_internal.is_some()
        || fields.sidpp_growth
        || fields.sidpp_frontier.is_some()
        || fields.sidpp_reparam.is_some()
        || fields.geodesic_step.is_some()
        || fields.geodesic_grad.is_some()
        || fields.geodesic_move.is_some()
        || fields.geodesic_lower.is_some()
        || fields.geodesic_upper.is_some()
        || fields.geodesic_sweeps.is_some()
        || fields.geodesic_iterations.is_some()
        || fields.geodesic_memory.is_some()
        || fields.geodesic_samples.is_some()
        || fields.geodesic_images.is_some()
        || fields.geodesic_seed.is_some()
    {
        return Err(ConfError::unused("pathInit"));
    }
    Ok(())
}

fn reject_path_unless_geodesic(fields: &PathFields) -> Result<(), ConfError> {
    if fields.idpp_max_iterations.is_some()
        || fields.idpp_force_tolerance.is_some()
        || fields.idpp_max_move.is_some()
        || fields.idpp_spring.is_some()
        || fields.idpp_optimizer.is_some()
        || fields.sidpp_alpha.is_some()
        || fields.sidpp_refine.is_some()
        || fields.sidpp_spring.is_some()
        || fields.sidpp_geodesic.is_some()
        || fields.geodesic_image_prior.is_some()
        || fields.initial_path
        || fields.use_internal.is_some()
        || fields.sidpp_growth
        || fields.sidpp_frontier.is_some()
        || fields.sidpp_reparam.is_some()
    {
        return Err(ConfError::unused("pathInit"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use capnp::message::Builder;

    use super::*;
    use crate::projection::ProjectionKind;
    use rgmin::QuickMinOptions;

    fn write_message(message: &Builder<capnp::message::HeapAllocator>) -> Vec<u8> {
        let mut bytes = Vec::new();
        serialize::write_message(&mut bytes, message).expect("encode");
        bytes
    }

    fn empty_root(init: impl FnOnce(&mut Builder<capnp::message::HeapAllocator>)) -> Vec<u8> {
        let mut message = Builder::new_default();
        init(&mut message);
        write_message(&message)
    }

    fn bits(value: f64) -> u64 {
        value.to_bits()
    }

    #[test]
    fn empty_band_patch_keeps_rust_defaults() {
        let mut cfg = BandConfig::default();
        apply_band_patch_bytes(
            &mut cfg,
            &empty_root(|message| {
                let _root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            }),
        )
        .expect("apply");
        assert_eq!(bits(cfg.force_tol), bits(1e-3));
        assert!(matches!(
            cfg.method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        ));
        let climbing = cfg.climbing.expect("climbing");
        assert_eq!(bits(climbing.trigger_force), bits(0.5));
        assert_eq!(bits(climbing.trigger_factor), bits(0.0));
        assert!(cfg.min_mode.is_some());
        assert!(matches!(cfg.spring, SpringKind::Uniform { k } if bits(k) == bits(5.0)));
        assert_eq!(cfg.tangent, TangentKind::Improved);
        assert!(!cfg.remove_rotation_and_translation);
    }

    #[test]
    fn empty_saddle_patch_keeps_rust_defaults() {
        let mut cfg = MinModeConfig::default();
        apply_minmode_patch_bytes(
            &mut cfg,
            &empty_root(|message| {
                let _root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            }),
        )
        .expect("apply");
        assert_eq!(bits(cfg.dr), bits(1e-3));
        assert_eq!(cfg.max_rotations, 20);
        assert_eq!(bits(cfg.force_tol), bits(1e-3));
        assert_eq!(cfg.kind, MinModeKind::Dimer);
        assert_eq!(cfg.difference, FiniteDifference::Forward);
    }

    #[test]
    fn empty_path_patch_keeps_idpp_defaults() {
        let mut cfg = IdppConfig::default();
        let bytes = empty_root(|message| {
            let _root = message.init_root::<band_capnp::path_init_patch::Builder<'_>>();
        });
        apply_idpp_patch(
            &mut cfg,
            read_framed(&bytes)
                .expect("read")
                .get_root::<band_capnp::path_init_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("apply");
        assert_eq!(cfg.max_iterations, 5000);
        assert_eq!(cfg.memory, 20);
        assert_eq!(bits(cfg.grad_tol), bits(1e-3));
        assert_eq!(bits(cfg.max_move), bits(0.1));
    }

    #[test]
    fn empty_ocineb_and_geodesic_patches_keep_rust_defaults() {
        let mut oci = OcinebConfig::default();
        let bytes = empty_root(|message| {
            let _root = message.init_root::<refine_capnp::oci_neb_refine_patch::Builder<'_>>();
        });
        apply_ocineb_patch(
            &mut oci,
            read_framed(&bytes)
                .expect("read")
                .get_root::<refine_capnp::oci_neb_refine_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("oci");
        assert_eq!(bits(oci.trigger_factor), bits(0.31));
        assert_eq!(bits(oci.trigger_force), bits(0.0));
        assert_eq!(bits(oci.angle_tol), bits(0.85));
        assert_eq!(oci.max_mmf_steps, 1000);

        let mut geodesic = GeodesicConfig::default();
        let before = geodesic.clone();
        let bytes = empty_root(|message| {
            let _root = message.init_root::<band_capnp::path_init_patch::Builder<'_>>();
        });
        apply_geodesic_patch(
            &mut geodesic,
            read_framed(&bytes)
                .expect("read")
                .get_root::<band_capnp::path_init_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("geodesic");
        assert_eq!(bits(geodesic.step_tol), bits(before.step_tol));
        assert_eq!(geodesic.max_sweeps, before.max_sweeps);
        assert_eq!(geodesic.memory, before.memory);
        assert_eq!(geodesic.max_images, before.max_images);
        assert_eq!(geodesic.seed, before.seed);
    }

    #[test]
    fn populated_patches_override_each_group() {
        let mut band = BandConfig::default();
        let mut message = Builder::new_default();
        {
            let mut root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.reborrow()
                .init_tangent()
                .set_value(band_capnp::TangentKind::SimpleFiniteDifference);
            root.reborrow()
                .init_projection()
                .set_value(band_capnp::ProjectionKind::PlainElastic);
            root.reborrow()
                .init_spring()
                .init_constant_ev_per_angstrom2()
                .set_value(8.0);
            {
                let mut climb = root.reborrow().init_climbing_image();
                climb
                    .reborrow()
                    .init_trigger_force_ev_per_angstrom()
                    .set_value(0.25);
                climb
                    .reborrow()
                    .init_trigger_relative_factor()
                    .set_value(0.1);
            }
            root.reborrow()
                .init_convergence()
                .init_force_tolerance_ev_per_angstrom()
                .set_value(2.0e-4);
            {
                let mut optimizer = root.reborrow().init_optimizer();
                optimizer
                    .reborrow()
                    .init_method()
                    .set_value(optimizer_capnp::OptimizerMethod::Lbfgs);
                optimizer
                    .reborrow()
                    .init_max_atom_move_angstrom()
                    .set_value(0.15);
                optimizer
                    .reborrow()
                    .init_lbfgs()
                    .init_memory()
                    .set_value(12u32);
            }
            root.reborrow()
                .init_remove_translation_rotation()
                .set_value(true);
            {
                let mut oci = root.reborrow().init_refine().init_oci_neb();
                oci.reborrow().init_trigger_relative_factor().set_value(0.4);
                oci.reborrow().init_angle_tolerance_cos().set_value(0.91);
                oci.reborrow()
                    .init_estimator()
                    .set_value(refine_capnp::OciMinModeKind::Lanczos);
            }
        }
        apply_band_patch_bytes(&mut band, &write_message(&message)).expect("band");
        assert_eq!(band.tangent, TangentKind::Simple);
        assert_eq!(band.projection, ProjectionKind::PlainElasticBand);
        assert!(matches!(band.spring, SpringKind::Uniform { k } if bits(k) == bits(8.0)));
        let climbing = band.climbing.expect("climbing");
        assert_eq!(bits(climbing.trigger_force), bits(0.25));
        assert_eq!(bits(climbing.trigger_factor), bits(0.1));
        assert_eq!(bits(band.force_tol), bits(2.0e-4));
        assert!(matches!(band.method, Method::Lbfgs { memory: 12, .. }));
        assert_eq!(bits(band.max_move), bits(0.15));
        assert!(band.remove_rotation_and_translation);
        let min_mode = band.min_mode.expect("min mode");
        assert_eq!(bits(min_mode.trigger_factor), bits(0.4));
        assert_eq!(bits(min_mode.alignment_tol), bits(0.91));
        assert_eq!(min_mode.kind, MinModeKind::Lanczos);

        let mut minmode = MinModeConfig::default();
        let mut message = Builder::new_default();
        {
            let mut root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            {
                let mut dimer = root.reborrow().init_dimer();
                dimer.reborrow().init_rotations_max().set_value(7u32);
                dimer.reborrow().init_converged_angle_deg().set_value(10.0);
                {
                    let mut difference = dimer.reborrow().init_finite_difference();
                    difference.reborrow().init_step_angstrom().set_value(2.0e-3);
                    difference
                        .reborrow()
                        .init_scheme()
                        .set_value(common_capnp::FiniteDifferenceScheme::CentralTwoPoint);
                }
            }
            root.reborrow()
                .init_convergence()
                .init_force_tolerance_ev_per_angstrom()
                .set_value(4.0e-4);
            {
                let mut optimizer = root.reborrow().init_translation_optimizer();
                optimizer
                    .reborrow()
                    .init_max_atom_move_angstrom()
                    .set_value(0.05);
                optimizer
                    .reborrow()
                    .init_fire()
                    .init_time_step_fs()
                    .set_value(0.4);
            }
        }
        apply_minmode_patch_bytes(&mut minmode, &write_message(&message)).expect("minmode");
        assert_eq!(minmode.max_rotations, 7);
        assert_eq!(bits(minmode.dr), bits(2.0e-3));
        assert_eq!(minmode.difference, FiniteDifference::Central);
        assert_eq!(
            bits(minmode.rotation_angle_tol),
            bits(10.0 * std::f64::consts::PI / 180.0)
        );
        assert!(minmode.rotation_angle_tol_set);
        assert_eq!(bits(minmode.force_tol), bits(4.0e-4));
        assert_eq!(bits(minmode.max_move), bits(0.05));
        assert_eq!(bits(minmode.time_step), bits(0.4));
        assert!(matches!(
            minmode.method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        ));

        let mut idpp = IdppConfig::default();
        let mut message = Builder::new_default();
        {
            let mut root = message.init_root::<band_capnp::path_init_patch::Builder<'_>>();
            root.reborrow().init_idpp_max_iterations().set_value(80u32);
            root.reborrow().init_idpp_force_tolerance().set_value(0.02);
            root.reborrow()
                .init_idpp_max_move_angstrom()
                .set_value(0.04);
        }
        apply_idpp_patch(
            &mut idpp,
            read_framed(&write_message(&message))
                .expect("read")
                .get_root::<band_capnp::path_init_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("idpp");
        assert_eq!(idpp.max_iterations, 80);
        assert_eq!(bits(idpp.grad_tol), bits(0.02));
        assert_eq!(bits(idpp.max_move), bits(0.04));
        assert_eq!(idpp.memory, 20);

        let mut geodesic = GeodesicConfig::default();
        let mut message = Builder::new_default();
        {
            let mut root = message.init_root::<band_capnp::path_init_patch::Builder<'_>>();
            root.reborrow()
                .init_geodesic_step_tolerance()
                .set_value(1.0e-5);
            root.reborrow()
                .init_geodesic_grad_tolerance()
                .set_value(2.0e-5);
            root.reborrow()
                .init_geodesic_max_move_angstrom()
                .set_value(0.2);
            root.reborrow().init_geodesic_lower_ratio().set_value(0.9);
            root.reborrow().init_geodesic_upper_ratio().set_value(1.2);
            root.reborrow().init_geodesic_max_sweeps().set_value(7u32);
            root.reborrow()
                .init_geodesic_max_iterations()
                .set_value(9u32);
            root.reborrow().init_geodesic_lbfgs_memory().set_value(5u32);
            root.reborrow()
                .init_geodesic_bound_samples()
                .set_value(4u32);
            root.reborrow().init_geodesic_max_images().set_value(12u32);
            root.reborrow().init_geodesic_seed().set_value(42u64);
        }
        apply_geodesic_patch(
            &mut geodesic,
            read_framed(&write_message(&message))
                .expect("read")
                .get_root::<band_capnp::path_init_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("geodesic");
        assert_eq!(bits(geodesic.step_tol), bits(1.0e-5));
        assert_eq!(bits(geodesic.grad_tol), bits(2.0e-5));
        assert_eq!(bits(geodesic.max_move), bits(0.2));
        assert_eq!(bits(geodesic.lower_ratio), bits(0.9));
        assert_eq!(bits(geodesic.upper_ratio), bits(1.2));
        assert_eq!(geodesic.max_sweeps, 7);
        assert_eq!(geodesic.max_iterations, 9);
        assert_eq!(geodesic.memory, 5);
        assert_eq!(geodesic.bound_samples, 4);
        assert_eq!(geodesic.max_images, 12);
        assert_eq!(geodesic.seed, 42);

        let mut oci = OcinebConfig::default();
        let mut message = Builder::new_default();
        {
            let mut root = message.init_root::<refine_capnp::oci_neb_refine_patch::Builder<'_>>();
            root.reborrow()
                .init_trigger_relative_factor()
                .set_value(0.22);
            root.reborrow()
                .init_trigger_force_ev_per_angstrom()
                .set_value(0.04);
            root.reborrow().init_angle_tolerance_cos().set_value(0.9);
            root.reborrow().set_has_max_steps(true);
            root.reborrow().init_max_steps().set_limited(40u32);
            root.reborrow()
                .init_estimator()
                .set_value(refine_capnp::OciMinModeKind::Dimer);
            root.reborrow()
                .init_perturbation_angstrom()
                .set_value(2.0e-3);
        }
        apply_ocineb_patch(
            &mut oci,
            read_framed(&write_message(&message))
                .expect("read")
                .get_root::<refine_capnp::oci_neb_refine_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("oci");
        assert_eq!(bits(oci.trigger_factor), bits(0.22));
        assert_eq!(bits(oci.trigger_force), bits(0.04));
        assert_eq!(bits(oci.angle_tol), bits(0.9));
        assert_eq!(oci.max_mmf_steps, 40);
        assert_eq!(oci.minmode.kind, MinModeKind::Dimer);
        assert_eq!(bits(oci.minmode.dr), bits(2.0e-3));
    }

    #[test]
    fn energy_weighted_patches_keep_the_endpoint_pair() {
        let ends = EnergyEnds::at_path(0.1, 0.2);
        let mut cfg = BandConfig::default().with_spring(SpringKind::EnergyWeighted {
            k_min: 0.5,
            k_max: 8.0,
            reference: EnergyReference::HigherEndpoint,
            ends,
        });
        apply_band_patch_bytes(
            &mut cfg,
            &empty_root(|message| {
                let mut spring = message
                    .init_root::<band_capnp::band_patch::Builder<'_>>()
                    .init_spring();
                spring
                    .reborrow()
                    .init_kind()
                    .set_value(band_capnp::SpringKind::EnergyWeighted);
                spring
                    .reborrow()
                    .init_ew_k_min_ev_per_angstrom2()
                    .set_value(1.0);
            }),
        )
        .expect("kind");
        assert!(matches!(
            cfg.spring,
            SpringKind::EnergyWeighted { k_min, ends: kept, .. }
                if bits(k_min) == bits(1.0) && kept == ends
        ));
        apply_band_patch_bytes(
            &mut cfg,
            &empty_root(|message| {
                message
                    .init_root::<band_capnp::band_patch::Builder<'_>>()
                    .init_spring()
                    .init_ew_k_max_ev_per_angstrom2()
                    .set_value(9.0);
            }),
        )
        .expect("overlay");
        assert!(matches!(
            cfg.spring,
            SpringKind::EnergyWeighted { k_max, ends: kept, .. }
                if bits(k_max) == bits(9.0) && kept == ends
        ));
        let mut uniform = BandConfig::default();
        apply_band_patch_bytes(
            &mut uniform,
            &empty_root(|message| {
                let mut spring = message
                    .init_root::<band_capnp::band_patch::Builder<'_>>()
                    .init_spring();
                spring
                    .reborrow()
                    .init_kind()
                    .set_value(band_capnp::SpringKind::EnergyWeighted);
                spring
                    .reborrow()
                    .init_ew_k_min_ev_per_angstrom2()
                    .set_value(0.5);
                spring
                    .reborrow()
                    .init_ew_k_max_ev_per_angstrom2()
                    .set_value(8.0);
            }),
        )
        .expect("from uniform");
        assert!(matches!(
            uniform.spring,
            SpringKind::EnergyWeighted {
                ends: EnergyEnds::Window,
                ..
            }
        ));
    }

    fn apply_geo(cfg: &mut GeodesicConfig, bytes: &[u8]) -> Result<(), ConfError> {
        let message = read_framed(bytes).expect("read");
        apply_geodesic_patch(
            cfg,
            message
                .get_root::<band_capnp::path_init_patch::Reader<'_>>()
                .expect("root"),
        )
    }

    #[test]
    fn empty_patch_keeps_nondefault_caller_values() {
        let mut band = BandConfig {
            force_tol: 0.123,
            max_move: -0.4,
            time_step: 1.7,
            remove_rotation_and_translation: true,
            ..Default::default()
        };
        apply_band_patch_bytes(
            &mut band,
            &empty_root(|message| {
                let _root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            }),
        )
        .expect("band");
        assert_eq!(bits(band.force_tol), bits(0.123));
        assert_eq!(bits(band.max_move), bits(-0.4));
        assert_eq!(bits(band.time_step), bits(1.7));
        assert!(band.remove_rotation_and_translation);
        assert!(matches!(
            band.method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        ));
        assert!(!band.quickmin);
        assert_eq!(band.quickmin_options, QuickMinOptions::rgmin());

        let mut minmode = MinModeConfig {
            force_tol: 0.2,
            dr: 0.04,
            max_rotations: 9,
            rotation_tol: 0.25,
            ..Default::default()
        };
        apply_minmode_patch_bytes(
            &mut minmode,
            &empty_root(|message| {
                let _root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            }),
        )
        .expect("minmode");
        assert_eq!(bits(minmode.force_tol), bits(0.2));
        assert_eq!(bits(minmode.dr), bits(0.04));
        assert_eq!(minmode.max_rotations, 9);
        assert_eq!(bits(minmode.rotation_tol), bits(0.25));
        assert_eq!(minmode.kind, MinModeKind::Dimer);
    }

    #[test]
    fn lanczos_overlay_writes_only_set_fields() {
        let mut cfg = MinModeConfig {
            force_tol: 0.2,
            ..Default::default()
        };
        let bytes = empty_root(|message| {
            let mut root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            let mut lanczos = root.reborrow().init_lanczos();
            lanczos.reborrow().init_tolerance().set_value(1.0e-4);
            lanczos.reborrow().init_max_iterations().set_value(15u32);
            lanczos
                .reborrow()
                .init_finite_difference()
                .init_step_angstrom()
                .set_value(4.0e-3);
        });
        apply_minmode_patch_bytes(&mut cfg, &bytes).expect("lanczos");
        assert_eq!(bits(cfg.rotation_tol), bits(1.0e-4));
        assert_eq!(cfg.max_rotations, 15);
        assert_eq!(bits(cfg.dr), bits(4.0e-3));
        assert_eq!(bits(cfg.force_tol), bits(0.2));
        assert_eq!(cfg.kind, MinModeKind::Dimer);
        assert_eq!(cfg.difference, FiniteDifference::Forward);
    }

    #[test]
    fn failed_apply_restores_the_caller() {
        let mut minmode = MinModeConfig {
            dr: 0.5,
            rotation_angle_tol: 0.2,
            rotation_angle_tol_set: false,
            ..Default::default()
        };
        let bytes = empty_root(|message| {
            let mut root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            {
                let mut dimer = root.reborrow().init_dimer();
                dimer
                    .reborrow()
                    .init_finite_difference()
                    .init_step_angstrom()
                    .set_value(1.0e-3);
                dimer.reborrow().init_converged_angle_deg().set_value(5.0);
            }
            root.reborrow()
                .init_lanczos()
                .init_finite_difference()
                .init_step_angstrom()
                .set_value(2.0e-3);
        });
        assert!(apply_minmode_patch_bytes(&mut minmode, &bytes).is_err());
        assert_eq!(bits(minmode.dr), bits(0.5));
        assert_eq!(bits(minmode.rotation_angle_tol), bits(0.2));
        assert!(!minmode.rotation_angle_tol_set);

        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let mut root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.reborrow()
                .init_tangent()
                .set_value(band_capnp::TangentKind::SimpleFiniteDifference);
            root.reborrow()
                .init_convergence()
                .init_force_tolerance_ev_per_angstrom()
                .set_value(f64::NAN);
        });
        assert!(apply_band_patch_bytes(&mut band, &bytes).is_err());
        assert_eq!(band.tangent, TangentKind::Improved);

        let bytes = empty_root(|message| {
            let mut root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.reborrow()
                .init_tangent()
                .set_value(band_capnp::TangentKind::SimpleFiniteDifference);
            let mut handoff = root.reborrow().init_refine().init_handoff();
            handoff
                .reborrow()
                .init_secondary_method()
                .set_value(optimizer_capnp::OptimizerMethod::Fire);
            handoff
                .reborrow()
                .init_secondary_optimizer_patch()
                .init_method()
                .set_value(optimizer_capnp::OptimizerMethod::Lbfgs);
        });
        assert!(apply_band_patch_bytes(&mut band, &bytes).is_err());
        assert_eq!(band.tangent, TangentKind::Improved);
        assert!(band.refine.is_none());
    }

    #[test]
    fn handoff_nested_lbfgs_memory_wins_when_the_family_agrees() {
        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            let mut handoff = root.init_refine().init_handoff();
            handoff
                .reborrow()
                .init_secondary_method()
                .set_value(optimizer_capnp::OptimizerMethod::Lbfgs);
            let mut optimizer = handoff.reborrow().init_secondary_optimizer_patch();
            optimizer
                .reborrow()
                .init_method()
                .set_value(optimizer_capnp::OptimizerMethod::Lbfgs);
            optimizer
                .reborrow()
                .init_lbfgs()
                .init_memory()
                .set_value(12u32);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("handoff");
        let refine = band.refine.expect("refine");
        assert!(matches!(refine.method, Method::Lbfgs { memory: 12, .. }));
    }

    #[test]
    fn quickmin_variant_maps_onto_band_options() {
        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            let mut optimizer = root.init_optimizer();
            optimizer
                .reborrow()
                .init_method()
                .set_value(optimizer_capnp::OptimizerMethod::QuickMin);
            let mut quick = optimizer.reborrow().init_quick_min();
            quick
                .reborrow()
                .init_variant()
                .set_value(optimizer_capnp::QuickMinVariant::EonFixedStep);
            quick.reborrow().init_time_step_fs().set_value(0.2);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("quickmin");
        assert!(band.quickmin);
        assert!(matches!(band.method, Method::QuickMin));
        assert_eq!(band.quickmin_options, QuickMinOptions::eon());
        assert_eq!(bits(band.time_step), bits(0.2));

        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_optimizer()
                .init_method()
                .set_value(optimizer_capnp::OptimizerMethod::QuickMin);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("method only");
        assert!(band.quickmin);
        assert_eq!(band.quickmin_options, QuickMinOptions::rgmin());

        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_optimizer()
                .init_quick_min()
                .init_variant()
                .set_value(optimizer_capnp::QuickMinVariant::EonFixedStep);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("variant only");
        assert!(!band.quickmin);
        assert!(matches!(
            band.method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        ));
        assert_eq!(band.quickmin_options, QuickMinOptions::eon());

        let mut minmode = MinModeConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            root.init_translation_optimizer()
                .init_quick_min()
                .init_variant()
                .set_value(optimizer_capnp::QuickMinVariant::EonFixedStep);
        });
        assert!(apply_minmode_patch_bytes(&mut minmode, &bytes).is_err());
        assert!(matches!(
            minmode.method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        ));
    }

    #[cfg(feature = "descriptor-core")]
    #[test]
    fn descriptor_metric_overlay_preserves_unset_fields() {
        let mut cfg = DescriptorMetricConfig::default();
        let before = cfg.clone();
        let bytes = empty_root(|message| {
            let _root = message.init_root::<band_capnp::band_metric_patch::Builder<'_>>();
        });
        let message = read_framed(&bytes).expect("read");
        apply_descriptor_metric_patch(
            &mut cfg,
            message
                .get_root::<band_capnp::band_metric_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("empty");
        assert_eq!(bits(cfg.damping), bits(before.damping));
        assert_eq!(bits(cfg.damping), bits(0.0));
        assert_eq!(
            cfg.manifold_tangent_projection,
            before.manifold_tangent_projection
        );
        assert_eq!(bits(cfg.max_move), bits(before.max_move));
        assert_eq!(bits(cfg.ci_trigger_force), bits(f64::INFINITY));
        assert_eq!(bits(cfg.spring_k), bits(before.spring_k));

        let bytes = empty_root(|message| {
            let mut root = message.init_root::<band_capnp::band_metric_patch::Builder<'_>>();
            root.reborrow()
                .init_kind()
                .set_value(band_capnp::BandMetricKind::DescriptorRiemannian);
            root.reborrow().init_tikhonov_damping().set_value(2.0e-2);
            root.reborrow()
                .init_project_tangent_to_manifold()
                .set_value(false);
            root.reborrow()
                .init_max_cart_move_angstrom()
                .set_value(0.07);
        });
        let message = read_framed(&bytes).expect("read");
        apply_descriptor_metric_patch(
            &mut cfg,
            message
                .get_root::<band_capnp::band_metric_patch::Reader<'_>>()
                .expect("root"),
        )
        .expect("set");
        assert_eq!(bits(cfg.damping), bits(2.0e-2));
        assert!(!cfg.manifold_tangent_projection);
        assert_eq!(bits(cfg.max_move), bits(0.07));
        assert_eq!(bits(cfg.ci_trigger_force), bits(f64::INFINITY));

        let bytes = empty_root(|message| {
            let mut root = message.init_root::<band_capnp::band_metric_patch::Builder<'_>>();
            root.reborrow()
                .init_kind()
                .set_value(band_capnp::BandMetricKind::Euclidean);
            root.reborrow().init_tikhonov_damping().set_value(0.5);
        });
        let message = read_framed(&bytes).expect("read");
        assert!(
            apply_descriptor_metric_patch(
                &mut cfg,
                message
                    .get_root::<band_capnp::band_metric_patch::Reader<'_>>()
                    .expect("root"),
            )
            .is_err()
        );
        assert_eq!(bits(cfg.damping), bits(2.0e-2));
    }

    #[test]
    fn number_bounds_match_crate_validators() {
        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_convergence()
                .init_force_tolerance_ev_per_angstrom()
                .set_value(0.0);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("zero force");
        assert_eq!(bits(band.force_tol), bits(0.0));

        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_optimizer()
                .init_max_atom_move_angstrom()
                .set_value(0.0);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("zero move");
        assert_eq!(bits(band.max_move), bits(0.0));

        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_spring()
                .init_constant_ev_per_angstrom2()
                .set_value(-1.0);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("negative k");
        assert!(matches!(band.spring, SpringKind::Uniform { k } if bits(k) == bits(-1.0)));

        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_climbing_image()
                .init_trigger_force_ev_per_angstrom()
                .set_value(f64::INFINITY);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("inf climb");
        let climbing = band.climbing.expect("climbing");
        assert_eq!(bits(climbing.trigger_force), bits(f64::INFINITY));

        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_optimizer()
                .init_max_atom_move_angstrom()
                .set_value(f64::INFINITY);
        });
        assert!(apply_band_patch_bytes(&mut band, &bytes).is_err());
        assert_eq!(bits(band.max_move), bits(0.0));

        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            let mut optimizer = root.init_optimizer();
            optimizer
                .reborrow()
                .init_method()
                .set_value(optimizer_capnp::OptimizerMethod::Lbfgs);
            optimizer
                .reborrow()
                .init_lbfgs()
                .init_memory()
                .set_value(0u32);
        });
        assert!(apply_band_patch_bytes(&mut band, &bytes).is_err());
        assert!(matches!(
            band.method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        ));

        let mut band = BandConfig {
            spring: SpringKind::EnergyWeighted {
                k_min: 1.0,
                k_max: 2.0,
                reference: EnergyReference::HigherEndpoint,
                ends: EnergyEnds::Window,
            },
            ..Default::default()
        };
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_spring()
                .init_ew_k_min_ev_per_angstrom2()
                .set_value(3.0);
        });
        assert!(apply_band_patch_bytes(&mut band, &bytes).is_err());
        assert!(matches!(
            band.spring,
            SpringKind::EnergyWeighted { k_min, k_max, .. }
                if bits(k_min) == bits(1.0) && bits(k_max) == bits(2.0)
        ));

        let mut band = BandConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            let mut weights = root.init_spring().init_segment_weights().init_value(1);
            weights.set(0, f64::INFINITY);
        });
        assert!(apply_band_patch_bytes(&mut band, &bytes).is_err());
        assert!(matches!(band.spring, SpringKind::Uniform { .. }));

        let mut minmode = MinModeConfig::default();
        let bytes = empty_root(|message| {
            let root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            root.init_dimer().init_rotations_max().set_value(0u32);
        });
        assert!(apply_minmode_patch_bytes(&mut minmode, &bytes).is_err());
        assert_eq!(minmode.max_rotations, 20);

        let bytes = empty_root(|message| {
            let root = message.init_root::<minmode_capnp::saddle_search_patch::Builder<'_>>();
            root.init_dimer().init_converged_angle_deg().set_value(0.0);
        });
        apply_minmode_patch_bytes(&mut minmode, &bytes).expect("zero angle");
        assert_eq!(bits(minmode.rotation_angle_tol), bits(0.0));
        assert!(minmode.rotation_angle_tol_set);

        let mut geodesic = GeodesicConfig::default();
        let sweeps = geodesic.max_sweeps;
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::path_init_patch::Builder<'_>>();
            root.init_geodesic_bound_samples().set_value(3u32);
        });
        assert!(apply_geo(&mut geodesic, &bytes).is_err());
        assert_eq!(geodesic.max_sweeps, sweeps);

        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::path_init_patch::Builder<'_>>();
            root.init_geodesic_lower_ratio().set_value(1.5);
        });
        assert!(apply_geo(&mut geodesic, &bytes).is_err());
        assert_eq!(
            bits(geodesic.lower_ratio),
            bits(GeodesicConfig::default().lower_ratio)
        );

        let mut oci = OcinebConfig::default();
        let factor = oci.trigger_factor;
        let bytes = empty_root(|message| {
            let mut root = message.init_root::<refine_capnp::oci_neb_refine_patch::Builder<'_>>();
            root.reborrow()
                .init_mode()
                .set_value(refine_capnp::OciNebMode::PostBandRefinement);
            root.init_trigger_relative_factor().set_value(0.2);
        });
        let message = read_framed(&bytes).expect("read");
        assert!(
            apply_ocineb_patch(
                &mut oci,
                message
                    .get_root::<refine_capnp::oci_neb_refine_patch::Reader<'_>>()
                    .expect("root"),
            )
            .is_err()
        );
        assert_eq!(bits(oci.trigger_factor), bits(factor));

        let mut band = BandConfig {
            min_mode: None,
            ..Default::default()
        };
        let bytes = empty_root(|message| {
            let root = message.init_root::<band_capnp::band_patch::Builder<'_>>();
            root.init_refine()
                .init_oci_neb()
                .init_trigger_relative_factor()
                .set_value(f64::INFINITY);
        });
        apply_band_patch_bytes(&mut band, &bytes).expect("inf factor");
        let refine = band.min_mode.expect("refine");
        assert_eq!(bits(refine.trigger_factor), bits(f64::INFINITY));
    }
}
