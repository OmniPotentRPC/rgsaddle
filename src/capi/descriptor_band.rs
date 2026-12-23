//! C ABI for Riemannian descriptor-space NEB (ABI minor 76).

use std::ffi::c_void;
use std::mem::size_of;
use std::panic::AssertUnwindSafe;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{Array1, Array2, ArrayView2};

use super::{
    RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MISMATCH, RGSADDLE_INVALID_PARAMETER, RGSADDLE_NON_FINITE,
    RGSADDLE_OK, RGSADDLE_SOLVER, RGSADDLE_SURFACE_FAILED, RgsaddleVersion, status_of,
};

/// Minimum ABI minor supporting `RgsaddleDescriptorBandConfig`.
const DESCRIPTOR_BAND_MIN_MINOR: u32 = 76;

/// C ABI status code alias matching `rgsaddle_status_t` (`int32_t`).
pub type RgsaddleStatus = i32;
use crate::band::{BandSurface, Cell};
use crate::descriptor_band::{
    DescriptorBandSession, DescriptorMetricConfig, DescriptorSpaceOptimizer,
};
use crate::error::SaddleError;
use rgdesc_core::{AceConfig, Aggregation, InverseDistanceConfig, MorsePairConfig, SoapConfig};

/// Descriptor family discriminant for [`RgsaddleDescriptorSpec`].
pub const RGSADDLE_DESC_SOAP: i32 = 0;
/// ACE descriptor family discriminant for [`RgsaddleDescriptorSpec`].
pub const RGSADDLE_DESC_ACE: i32 = 1;
/// Morse-pair descriptor family discriminant for [`RgsaddleDescriptorSpec`].
pub const RGSADDLE_DESC_MORSE_PAIR: i32 = 2;
/// Inverse-distance descriptor family discriminant for [`RgsaddleDescriptorSpec`].
pub const RGSADDLE_DESC_INV_DIST: i32 = 3;

/// Typed descriptor specification for [`rgsaddle_descriptor_band_create`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleDescriptorSpec {
    /// Descriptor family (`RGSADDLE_DESC_SOAP`, `RGSADDLE_DESC_ACE`,
    /// `RGSADDLE_DESC_MORSE_PAIR`, or `RGSADDLE_DESC_INV_DIST`).
    pub kind: i32,
    /// Number of radial basis functions (`SOAP` / `ACE`).
    pub max_radial: u32,
    /// Maximum angular momentum `l_max` (`SOAP` / `ACE`).
    pub max_angular: u32,
    /// L-BFGS history depth (`0` selects FIRE 2.0; default `10`).
    pub lbfgs_history: u32,
    /// Radial cutoff in angstrom (`SOAP` / `ACE`).
    pub cutoff: f64,
    /// Gaussian atomic density width in angstrom (`SOAP` / `ACE`).
    pub gaussian_width: f64,
    /// Morse exponential range parameter in inverse angstrom (`MORSE_PAIR`).
    pub morse_alpha: f64,
    /// Non-zero to enable scale-normalized Tikhonov damping (`1` recommended).
    pub scale_normalized_damping: u8,
    /// Non-zero to aggregate SOAP/ACE by per-atom mean instead of per-atom concatenation.
    pub mean_aggregation: u8,
    /// Explicit padding bytes (must be zero).
    pub _pad0: [u8; 6],
}

/// Wire configuration for [`rgsaddle_descriptor_band_create`] (and
/// `rgsaddle_descriptor_band_create_from_capnp` under the `descriptor` feature).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleDescriptorBandConfig {
    /// ABI version header (`major == RGSADDLE_ABI_MAJOR`, `minor >= 76`).
    pub version: RgsaddleVersion,
    /// Bitmask flags (`0` in ABI minor 76).
    pub flags: u64,
    /// Tikhonov damping \(\lambda\) in \(G_\lambda = J^T J + \lambda I\).
    pub damping: f64,
    /// Descriptor-space spring constant (uniform mode).
    pub spring_k: f64,
    /// Minimum energy-weighted descriptor spring constant.
    pub k_min: f64,
    /// Maximum energy-weighted descriptor spring constant.
    pub k_max: f64,
    /// Climbing-image trigger force (`INFINITY` arms immediately).
    pub ci_trigger_force: f64,
    /// Riemannian pullback trust radius.
    pub trust_radius: f64,
    /// Maximum Cartesian step norm per image.
    pub max_move: f64,
    /// Convergence force tolerance.
    pub force_tol: f64,
    /// FIRE integration step size.
    pub step_size: f64,
    /// Non-zero to project descriptor tangents onto \(\operatorname{col}(J_i)\).
    pub manifold_tangent_projection: u8,
    /// Non-zero to enable energy-weighted descriptor springs.
    pub energy_weighted_springs: u8,
    /// Non-zero to enable climbing-image saddle lock.
    pub climbing_image: u8,
    /// Non-zero to remove global 3D translation from interior steps.
    pub remove_translation: u8,
    /// Explicit padding bytes (must be zero).
    pub _pad0: [u8; 4],
}

/// Step report written by [`rgsaddle_descriptor_band_step`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleDescriptorBandReport {
    /// ABI version stamp.
    pub version: RgsaddleVersion,
    /// Total optimization steps taken.
    pub steps: i64,
    /// Largest absolute projected force component across interior images.
    pub max_force: f64,
    /// Active climbing image index, or `-1` when not armed.
    pub climbing_index: i64,
    /// Non-zero when converged (`max_force <= force_tol`).
    pub converged: u8,
    /// Explicit padding bytes.
    pub _pad0: [u8; 7],
}

/// Surface callback invoked once per step for all `n_images` band images.
///
/// `positions` is `[n_images * 3 * n_atoms]` row-major; the callback must fill
/// `energies_out[0..n_images]` and `gradients_out[0..n_images * 3 * n_atoms]`
/// and return `0` on success.
pub type RgsaddleDescriptorSurfaceFn =
    Option<extern "C" fn(*mut c_void, i64, i64, *const f64, *mut f64, *mut f64) -> i32>;

/// Opaque Riemannian descriptor-space NEB handle.
pub struct RgsaddleDescriptorBand {
    inner: DescriptorBandSession,
    stepping: AtomicBool,
}

struct StepGuard<'a>(&'a AtomicBool);

impl Drop for StepGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn guard_status(body: impl FnOnce() -> RgsaddleStatus) -> RgsaddleStatus {
    std::panic::catch_unwind(AssertUnwindSafe(body)).unwrap_or(RGSADDLE_SOLVER)
}

fn checked_band_shape(
    n_images: i64,
    n_atoms: i64,
) -> Result<(usize, usize, usize, usize), RgsaddleStatus> {
    if n_images < 3 || n_atoms < 1 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    let n_img = usize::try_from(n_images).map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    let n_at = usize::try_from(n_atoms).map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    let n_dof = n_at.checked_mul(3).ok_or(RGSADDLE_INVALID_PARAMETER)?;
    let n_elem = n_img.checked_mul(n_dof).ok_or(RGSADDLE_INVALID_PARAMETER)?;
    let pos_bytes = n_elem
        .checked_mul(size_of::<f64>())
        .ok_or(RGSADDLE_INVALID_PARAMETER)?;
    let z_bytes = n_at
        .checked_mul(size_of::<u32>())
        .ok_or(RGSADDLE_INVALID_PARAMETER)?;
    if pos_bytes > isize::MAX as usize || z_bytes > isize::MAX as usize {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    Ok((n_img, n_at, n_dof, n_elem))
}

fn validate_band_config(c: &RgsaddleDescriptorBandConfig) -> Result<(), RgsaddleStatus> {
    if c.version.major != RGSADDLE_ABI_MAJOR || c.version.minor < DESCRIPTOR_BAND_MIN_MINOR {
        return Err(RGSADDLE_ABI_MISMATCH);
    }
    if c.flags != 0 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    Ok(())
}

unsafe fn parse_cell(cell: *const f64) -> Result<Option<Cell>, RgsaddleStatus> {
    if cell.is_null() {
        return Ok(None);
    }
    let cs = unsafe { slice::from_raw_parts(cell, 9) };
    if cs.iter().any(|v| !v.is_finite()) {
        return Err(RGSADDLE_NON_FINITE);
    }
    Ok(Some(Cell([
        [cs[0], cs[1], cs[2]],
        [cs[3], cs[4], cs[5]],
        [cs[6], cs[7], cs[8]],
    ])))
}

struct CCallbackSurface {
    fun: extern "C" fn(*mut c_void, i64, i64, *const f64, *mut f64, *mut f64) -> i32,
    user: *mut c_void,
}

// SAFETY: `DescriptorBandSession::step` calls `BandSurface::eval` synchronously on the
// caller's thread; the C API contract specifies that `user` is valid for the duration of
// `rgsaddle_descriptor_band_step`.
unsafe impl Send for CCallbackSurface {}
unsafe impl Sync for CCallbackSurface {}

impl BandSurface for CCallbackSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let (n_img, n_dof) = positions.dim();
        if n_dof % 3 != 0
            || energies.len() != n_img
            || gradients.nrows() != n_img
            || gradients.ncols() != n_dof
        {
            return Err(SaddleError::Shape(
                "descriptor band surface buffer shape mismatch".into(),
            ));
        }
        let n_atoms = n_dof / 3;
        let Ok(n_img_i64) = i64::try_from(n_img) else {
            return Err(SaddleError::Shape(
                "descriptor band image count exceeds i64".into(),
            ));
        };
        let Ok(n_atoms_i64) = i64::try_from(n_atoms) else {
            return Err(SaddleError::Shape(
                "descriptor band atom count exceeds i64".into(),
            ));
        };
        let Some(g_len) = n_img.checked_mul(n_dof) else {
            return Err(SaddleError::Shape(
                "descriptor band gradient length overflow".into(),
            ));
        };
        let flat: Vec<f64> = positions.iter().copied().collect();
        let mut e_buf = vec![0.0; n_img];
        let mut g_buf = vec![0.0; g_len];
        let rc = (self.fun)(
            self.user,
            n_img_i64,
            n_atoms_i64,
            flat.as_ptr(),
            e_buf.as_mut_ptr(),
            g_buf.as_mut_ptr(),
        );
        if rc != 0 {
            return Err(SaddleError::Surface(format!(
                "descriptor band surface callback returned {rc}"
            )));
        }
        if e_buf.iter().any(|x| !x.is_finite()) || g_buf.iter().any(|x| !x.is_finite()) {
            return Err(SaddleError::NonFinite("descriptor band surface callback"));
        }
        for i in 0..n_img {
            energies[i] = e_buf[i];
            for c in 0..n_dof {
                gradients[[i, c]] = g_buf[i * n_dof + c];
            }
        }
        Ok(())
    }
}

fn metric_from_c(c: &RgsaddleDescriptorBandConfig) -> DescriptorMetricConfig {
    DescriptorMetricConfig {
        damping: c.damping,
        manifold_tangent_projection: c.manifold_tangent_projection != 0,
        energy_weighted_springs: c.energy_weighted_springs != 0,
        spring_k: c.spring_k,
        k_min: c.k_min,
        k_max: c.k_max,
        climbing_image: c.climbing_image != 0,
        ci_trigger_force: c.ci_trigger_force,
        trust_radius: c.trust_radius,
        max_move: c.max_move,
        force_tol: c.force_tol,
        remove_translation: c.remove_translation != 0,
        step_size: c.step_size,
        ..DescriptorMetricConfig::default()
    }
}

/// Create a Riemannian descriptor-space NEB session from a typed descriptor specification
/// (`SOAP`, `ACE`, `MorsePair`, or `InvDist`) without requiring Cap'n Proto at build time.
///
/// # Safety
///
/// `cfg`, `spec`, `positions`, and `out_band` must be valid non-null pointers.
/// `atomic_numbers` (if non-null) must have length `n_atoms`, `cell` (if non-null)
/// must have length 9, and `fixed_atoms` (if non-null) must have length `n_atoms`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_create(
    cfg: *const RgsaddleDescriptorBandConfig,
    spec: *const RgsaddleDescriptorSpec,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atomic_numbers: *const u32,
    cell: *const f64,
    fixed_atoms: *const u8,
    out_band: *mut *mut RgsaddleDescriptorBand,
) -> RgsaddleStatus {
    guard_status(|| {
        if out_band.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        unsafe {
            *out_band = ptr::null_mut();
        }
        if cfg.is_null() || spec.is_null() || positions.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let c = unsafe { &*cfg };
        if let Err(code) = validate_band_config(c) {
            return code;
        }
        let (n_img, n_at, n_dof, n_elem) = match checked_band_shape(n_images, n_atoms) {
            Ok(shape) => shape,
            Err(code) => return code,
        };
        let sp = unsafe { &*spec };
        let metric = metric_from_c(c);
        let pos_slice = unsafe { slice::from_raw_parts(positions, n_elem) };
        if pos_slice.iter().any(|v| !v.is_finite()) {
            return RGSADDLE_NON_FINITE;
        }
        let Ok(pos_arr) = Array2::from_shape_vec((n_img, n_dof), pos_slice.to_vec()) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        let z = if atomic_numbers.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(atomic_numbers, n_at) }.to_vec())
        };
        let mut vocab = z.clone().unwrap_or_else(|| vec![1]);
        vocab.sort_unstable();
        vocab.dedup();
        let agg = if sp.mean_aggregation != 0 {
            Aggregation::SystemMean
        } else {
            Aggregation::PerAtom
        };
        let cell_opt = match unsafe { parse_cell(cell) } {
            Ok(c_opt) => c_opt,
            Err(code) => return code,
        };
        let opt = match sp.kind {
            RGSADDLE_DESC_SOAP => DescriptorSpaceOptimizer::from_soap(
                SoapConfig {
                    cutoff: sp.cutoff,
                    max_radial: sp.max_radial as usize,
                    max_angular: sp.max_angular as usize,
                    gaussian_width: sp.gaussian_width,
                    species_vocab: vocab,
                    aggregation: agg,
                    ..Default::default()
                },
                metric,
            ),
            RGSADDLE_DESC_ACE => DescriptorSpaceOptimizer::from_ace(
                AceConfig {
                    cutoff: sp.cutoff,
                    max_radial: sp.max_radial as usize,
                    max_angular: sp.max_angular as usize,
                    gaussian_width: sp.gaussian_width,
                    species_vocab: vocab,
                    aggregation: agg,
                    ..Default::default()
                },
                metric,
            ),
            RGSADDLE_DESC_MORSE_PAIR => DescriptorSpaceOptimizer::from_morse_pair(
                MorsePairConfig {
                    alpha: sp.morse_alpha,
                    ..Default::default()
                },
                metric,
            ),
            RGSADDLE_DESC_INV_DIST => {
                DescriptorSpaceOptimizer::from_inv_dist(InverseDistanceConfig::default(), metric)
            }
            _ => return RGSADDLE_INVALID_PARAMETER,
        };
        let opt = match opt {
            Ok(o) => o,
            Err(e) => return status_of(&e),
        };
        let mut sess = match opt.build_band(pos_arr, z, cell_opt) {
            Ok(s) => s
                .with_lbfgs_history(sp.lbfgs_history as usize)
                .with_scale_normalized_damping(sp.scale_normalized_damping != 0),
            Err(e) => return status_of(&e),
        };
        if !fixed_atoms.is_null() {
            let mask_u8 = unsafe { slice::from_raw_parts(fixed_atoms, n_at) };
            let mask_bool: Vec<bool> = mask_u8.iter().map(|&v| v != 0).collect();
            sess = match sess.with_frozen_atoms(&mask_bool) {
                Ok(s) => s,
                Err(e) => return status_of(&e),
            };
        }
        unsafe {
            *out_band = Box::into_raw(Box::new(RgsaddleDescriptorBand {
                inner: sess,
                stepping: AtomicBool::new(false),
            }));
        }
        RGSADDLE_OK
    })
}

/// Create a Riemannian descriptor-space NEB session from a framed binary Cap'n Proto
/// `RgDescConfig` message (`descriptor.capnp` of rgconf).
///
/// # Safety
///
/// `cfg`, `capnp_bytes`, and `positions` must be valid non-null pointers. `atomic_numbers`
/// (if non-null) must have length `n_atoms`, and `cell` (if non-null) must have length 9.
#[cfg(feature = "descriptor")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_create_from_capnp(
    cfg: *const RgsaddleDescriptorBandConfig,
    capnp_bytes: *const u8,
    capnp_len: usize,
    n_images: i64,
    n_atoms: i64,
    positions: *const f64,
    atomic_numbers: *const u32,
    cell: *const f64,
    out_band: *mut *mut RgsaddleDescriptorBand,
) -> RgsaddleStatus {
    guard_status(|| {
        if out_band.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        unsafe {
            *out_band = ptr::null_mut();
        }
        if cfg.is_null()
            || capnp_bytes.is_null()
            || capnp_len == 0
            || capnp_len > isize::MAX as usize
            || positions.is_null()
        {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let c = unsafe { &*cfg };
        if let Err(code) = validate_band_config(c) {
            return code;
        }
        let (n_img, n_at, n_dof, n_elem) = match checked_band_shape(n_images, n_atoms) {
            Ok(shape) => shape,
            Err(code) => return code,
        };
        let wire = unsafe { slice::from_raw_parts(capnp_bytes, capnp_len) };
        let metric = metric_from_c(c);
        let pos_slice = unsafe { slice::from_raw_parts(positions, n_elem) };
        if pos_slice.iter().any(|v| !v.is_finite()) {
            return RGSADDLE_NON_FINITE;
        }
        let Ok(pos_arr) = Array2::from_shape_vec((n_img, n_dof), pos_slice.to_vec()) else {
            return RGSADDLE_INVALID_PARAMETER;
        };
        let z = if atomic_numbers.is_null() {
            None
        } else {
            Some(unsafe { slice::from_raw_parts(atomic_numbers, n_at) }.to_vec())
        };
        let cell_opt = match unsafe { parse_cell(cell) } {
            Ok(c_opt) => c_opt,
            Err(code) => return code,
        };
        let opt = match DescriptorSpaceOptimizer::from_capnp_bytes(wire, metric) {
            Ok(o) => o,
            Err(e) => return status_of(&e),
        };
        match opt.build_band(pos_arr, z, cell_opt) {
            Ok(sess) => {
                unsafe {
                    *out_band = Box::into_raw(Box::new(RgsaddleDescriptorBand {
                        inner: sess,
                        stepping: AtomicBool::new(false),
                    }));
                }
                RGSADDLE_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// Take one Riemannian descriptor-space NEB step on `band`.
///
/// # Safety
///
/// `band` must be a live handle returned by [`rgsaddle_descriptor_band_create`]
/// (or `rgsaddle_descriptor_band_create_from_capnp` under the `descriptor` feature).
/// The surface callback must not destroy `band` or re-enter this function on the same handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_step(
    band: *mut RgsaddleDescriptorBand,
    surface: RgsaddleDescriptorSurfaceFn,
    user: *mut c_void,
    out_report: *mut RgsaddleDescriptorBandReport,
) -> RgsaddleStatus {
    guard_status(|| {
        if band.is_null() || out_report.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let Some(fun) = surface else {
            return RGSADDLE_SURFACE_FAILED;
        };
        let stepping = unsafe { &*ptr::addr_of!((*band).stepping) };
        if stepping.swap(true, Ordering::AcqRel) {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let _reentry = StepGuard(stepping);
        let sess = unsafe { &mut *ptr::addr_of_mut!((*band).inner) };
        let surf = CCallbackSurface { fun, user };
        match sess.step(&surf) {
            Ok(rep) => {
                unsafe {
                    *out_report = RgsaddleDescriptorBandReport {
                        version: RgsaddleVersion {
                            major: RGSADDLE_ABI_MAJOR,
                            minor: super::RGSADDLE_ABI_MINOR,
                        },
                        steps: rep.steps as i64,
                        max_force: rep.max_force,
                        climbing_index: rep.climbing_index.map_or(-1, |idx| idx as i64),
                        converged: u8::from(rep.converged),
                        _pad0: [0; 7],
                    };
                }
                RGSADDLE_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// Copy current band positions (`n_images * 3 * n_atoms`) into `out_positions`.
///
/// # Safety
///
/// `band` must be live and `out_positions` must point to at least `len` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_positions(
    band: *const RgsaddleDescriptorBand,
    out_positions: *mut f64,
    len: usize,
) -> RgsaddleStatus {
    guard_status(|| {
        if band.is_null() || out_positions.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        if unsafe { (&*ptr::addr_of!((*band).stepping)).load(Ordering::Acquire) } {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let pos = unsafe { (&*ptr::addr_of!((*band).inner)).positions() };
        if len != pos.len() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let dst = unsafe { slice::from_raw_parts_mut(out_positions, len) };
        for (d, s) in dst.iter_mut().zip(pos.iter()) {
            *d = *s;
        }
        RGSADDLE_OK
    })
}

/// Copy most recent band energies (`n_images`) into `out_energies`.
///
/// # Safety
///
/// `band` must be live and `out_energies` must point to at least `len` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_energies(
    band: *const RgsaddleDescriptorBand,
    out_energies: *mut f64,
    len: usize,
) -> RgsaddleStatus {
    guard_status(|| {
        if band.is_null() || out_energies.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        if unsafe { (&*ptr::addr_of!((*band).stepping)).load(Ordering::Acquire) } {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let ene = unsafe { (&*ptr::addr_of!((*band).inner)).energies() };
        if len != ene.len() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let dst = unsafe { slice::from_raw_parts_mut(out_energies, len) };
        dst.copy_from_slice(ene);
        RGSADDLE_OK
    })
}

/// Destroy a descriptor-space NEB handle (`NULL` is a no-op).
///
/// # Safety
///
/// `band` must be `NULL` or a live handle from [`rgsaddle_descriptor_band_create`]
/// (or `rgsaddle_descriptor_band_create_from_capnp` under the `descriptor` feature).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_free(band: *mut RgsaddleDescriptorBand) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !band.is_null() {
            drop(unsafe { Box::from_raw(band) });
        }
    }));
}
