//! C ABI for Riemannian descriptor-space NEB (ABI minor 76).

use std::ffi::c_void;
use std::slice;

use ndarray::{Array1, Array2, ArrayView2};

use super::{
    RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MISMATCH, RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK,
    RGSADDLE_SURFACE_FAILED, RgsaddleVersion, status_of,
};

/// C ABI status code alias matching `rgsaddle_status_t` (`int32_t`).
pub type RgsaddleStatus = i32;
use crate::band::{BandSurface, Cell};
use crate::descriptor_band::{
    DescriptorBandSession, DescriptorMetricConfig, DescriptorSpaceOptimizer,
};
use crate::error::SaddleError;

/// Wire configuration for [`rgsaddle_descriptor_band_create_from_ini`].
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
        let n_atoms = n_dof / 3;
        let flat: Vec<f64> = positions.iter().copied().collect();
        let mut e_buf = vec![0.0; n_img];
        let mut g_buf = vec![0.0; n_img * n_dof];
        let rc = (self.fun)(
            self.user,
            n_img as i64,
            n_atoms as i64,
            flat.as_ptr(),
            e_buf.as_mut_ptr(),
            g_buf.as_mut_ptr(),
        );
        if rc != 0 {
            return Err(SaddleError::Surface(format!(
                "descriptor band surface callback returned {rc}"
            )));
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

/// Create a Riemannian descriptor-space NEB session from a framed binary Cap'n Proto
/// `DescriptorPlanConfig` message (`rgdesc.capnp`).
///
/// # Safety
///
/// `cfg`, `capnp_bytes`, and `positions` must be valid non-null pointers. `atomic_numbers`
/// (if non-null) must have length `n_atoms`, and `cell` (if non-null) must have length 9.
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
    if cfg.is_null()
        || capnp_bytes.is_null()
        || capnp_len == 0
        || positions.is_null()
        || out_band.is_null()
    {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if n_images < 3 || n_atoms < 1 {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let c = unsafe { &*cfg };
    if c.version.major != RGSADDLE_ABI_MAJOR {
        return RGSADDLE_ABI_MISMATCH;
    }
    let wire = unsafe { slice::from_raw_parts(capnp_bytes, capnp_len) };
    let metric = DescriptorMetricConfig {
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
    };
    let n_img = n_images as usize;
    let n_at = n_atoms as usize;
    let n_dof = 3 * n_at;
    let pos_slice = unsafe { slice::from_raw_parts(positions, n_img * n_dof) };
    let Ok(pos_arr) = Array2::from_shape_vec((n_img, n_dof), pos_slice.to_vec()) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let z = if atomic_numbers.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(atomic_numbers, n_at) }.to_vec())
    };
    let cell_opt = if cell.is_null() {
        None
    } else {
        let cs = unsafe { slice::from_raw_parts(cell, 9) };
        Some(Cell([
            [cs[0], cs[1], cs[2]],
            [cs[3], cs[4], cs[5]],
            [cs[6], cs[7], cs[8]],
        ]))
    };
    let opt = match DescriptorSpaceOptimizer::from_capnp_bytes(wire, metric) {
        Ok(o) => o,
        Err(e) => return status_of(&e),
    };
    match opt.build_band(pos_arr, z, cell_opt) {
        Ok(sess) => {
            unsafe {
                *out_band = Box::into_raw(Box::new(RgsaddleDescriptorBand { inner: sess }));
            }
            RGSADDLE_OK
        }
        Err(e) => status_of(&e),
    }
}

/// Take one Riemannian descriptor-space NEB step on `band`.
///
/// # Safety
///
/// `band` must be a live handle returned by [`rgsaddle_descriptor_band_create_from_ini`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_step(
    band: *mut RgsaddleDescriptorBand,
    surface: RgsaddleDescriptorSurfaceFn,
    user: *mut c_void,
    out_report: *mut RgsaddleDescriptorBandReport,
) -> RgsaddleStatus {
    if band.is_null() || out_report.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let Some(fun) = surface else {
        return RGSADDLE_SURFACE_FAILED;
    };
    let sess = unsafe { &mut (*band).inner };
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
    if band.is_null() || out_positions.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pos = unsafe { (*band).inner.positions() };
    if len != pos.len() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let dst = unsafe { slice::from_raw_parts_mut(out_positions, len) };
    for (d, s) in dst.iter_mut().zip(pos.iter()) {
        *d = *s;
    }
    RGSADDLE_OK
}

/// Destroy a descriptor-space NEB handle (`NULL` is a no-op).
///
/// # Safety
///
/// `band` must be `NULL` or a live handle from [`rgsaddle_descriptor_band_create_from_ini`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_descriptor_band_free(band: *mut RgsaddleDescriptorBand) {
    if !band.is_null() {
        drop(unsafe { Box::from_raw(band) });
    }
}
