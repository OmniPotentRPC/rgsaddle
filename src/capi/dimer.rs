//! Dimer primitives (ABI minor 75).
//!
//! Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999),
//! doi:10.1063/1.480097. Heyden, Bell, and Keil, J. Chem. Phys. 123,
//! 224101 (2005), doi:10.1063/1.2104507. Kästner and Sherwood, J. Chem.
//! Phys. 128, 014106 (2008), doi:10.1063/1.2815812.

use std::os::raw::c_void;
use std::slice;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ShapeBuilder};

use super::{
    RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, RGSADDLE_SHAPE, RGSADDLE_SURFACE_FAILED, f64_len,
    status_of,
};
use crate::dimer::{
    DimerLbfgsPair, dimer_modified_newton_step, dimer_rotational_force, dimer_trial_angle,
};
use crate::error::SaddleError;

#[repr(C)]
#[derive(Clone, Copy)]
/// One caller-owned L-BFGS pair (`rgsaddle_dimer_lbfgs_pair_t`).
pub struct DimerLbfgsPairC {
    /// Displacement `orient_new - orient`.
    pub s: *const f64,
    /// Force change, already signed as `-(F_new - F_old)`.
    pub y: *const f64,
}

/// Host energy and gradient at one dimer image (`rgsaddle_dimer_image_fn`).
pub type ImageFn = unsafe extern "C" fn(*mut c_void, *const f64, *mut f64, *mut f64) -> i32;

fn dimension(n: i64) -> Result<usize, i32> {
    if n < 1 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    f64_len(&[n]).ok_or(RGSADDLE_INVALID_PARAMETER)
}

fn view<'a>(ptr: *const f64, n: usize) -> ArrayView1<'a, f64> {
    ArrayView1::from(unsafe { slice::from_raw_parts(ptr, n) })
}

fn load_basis(ptr: *const f64, n: usize, cols: i64) -> Result<Option<Array2<f64>>, i32> {
    if ptr.is_null() {
        return Ok(None);
    }
    if cols < 0 {
        return Err(RGSADDLE_INVALID_PARAMETER);
    }
    let cols_us = usize::try_from(cols).map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    if cols_us == 0 {
        return Ok(Some(Array2::zeros((n, 0))));
    }
    let n_i64 = i64::try_from(n).map_err(|_| RGSADDLE_INVALID_PARAMETER)?;
    let len = f64_len(&[n_i64, cols]).ok_or(RGSADDLE_INVALID_PARAMETER)?;
    let raw = unsafe { slice::from_raw_parts(ptr, len) };
    let owned = ArrayView2::from_shape((n, cols_us).f(), raw)
        .map_err(|_| RGSADDLE_INVALID_PARAMETER)?
        .to_owned();
    Ok(Some(owned))
}

/// # Safety
/// `gradient_mid`, `gradient_image`, and `orient` each point at `n`
/// doubles. `variance` is null or `n` doubles. `basis` is null, or
/// `n * basis_cols` doubles in column-major order when `basis_cols` is
/// positive. `force_out` points at `n` doubles. A null required pointer
/// or a non-positive `n` is rejected before any read.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsaddle_dimer_rotational_force(
    n: i64,
    gradient_mid: *const f64,
    gradient_image: *const f64,
    orient: *const f64,
    separation: f64,
    variance: *const f64,
    basis: *const f64,
    basis_cols: i64,
    force_out: *mut f64,
) -> i32 {
    let Ok(n_us) = dimension(n) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if gradient_mid.is_null() || gradient_image.is_null() || orient.is_null() || force_out.is_null()
    {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if !(separation.is_finite() && separation > 0.0) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let basis = match load_basis(basis, n_us, basis_cols) {
        Ok(basis) => basis,
        Err(status) => return status,
    };
    let variance = if variance.is_null() {
        None
    } else {
        Some(view(variance, n_us))
    };
    match dimer_rotational_force(
        view(gradient_mid, n_us),
        view(gradient_image, n_us),
        view(orient, n_us),
        separation,
        variance,
        basis.as_ref().map(|columns| columns.view()),
    ) {
        Ok(force) => {
            let Some(src) = force.as_slice() else {
                return RGSADDLE_SHAPE;
            };
            unsafe {
                slice::from_raw_parts_mut(force_out, n_us).copy_from_slice(src);
            }
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// Trial angle `0.5 * atan2(0.5 * norm, |C|)`.
///
/// A zero norm writes zero for every finite curvature, including a
/// zero curvature. A non-finite input is rejected and `angle_out` is
/// left untouched.
///
/// # Safety
/// `angle_out` is a live double or null. A null pointer is rejected
/// before a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_dimer_trial_angle(
    rotational_force_norm: f64,
    curvature: f64,
    angle_out: *mut f64,
) -> i32 {
    if angle_out.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    match dimer_trial_angle(rotational_force_norm, curvature) {
        Ok(angle) => {
            unsafe { *angle_out = angle };
            RGSADDLE_OK
        }
        Err(err) => status_of(&err),
    }
}

/// An exactly zero in-plane force has trial angle zero for every finite
/// curvature. A tolerance above zero writes the unit axis and curvature
/// 0 and does not call the image. A tolerance of zero or a finite
/// negative tolerance returns non-finite and leaves the outputs
/// untouched. NaN and negative infinity are invalid.
///
/// # Safety
/// The geometry pointers each address `n` doubles. `pairs` is null only
/// when `pair_count` is zero; otherwise it addresses that many pairs,
/// and each `s` and `y` addresses `n` doubles. `image` may be null when
/// the angle test converges. The output pointers are live. Image output
/// pointers may be null when no evaluation is required. On failure the
/// outputs follow the C contract: a surface failure restores the input
/// axis, and every other failure leaves the outputs untouched.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsaddle_dimer_modified_newton_step(
    n: i64,
    midpoint: *const f64,
    orient: *const f64,
    gradient_mid: *const f64,
    gradient_image: *const f64,
    separation: f64,
    angle_tol: f64,
    estimate_curvature: i32,
    variance: *const f64,
    basis: *const f64,
    basis_cols: i64,
    pairs: *const DimerLbfgsPairC,
    pair_count: usize,
    image: Option<ImageFn>,
    image_user: *mut c_void,
    orient_out: *mut f64,
    curvature_out: *mut f64,
    image_position_out: *mut f64,
    image_energy_out: *mut f64,
    image_gradient_out: *mut f64,
    converged: *mut i32,
    evaluated: *mut i32,
) -> i32 {
    let Ok(n_us) = dimension(n) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    if midpoint.is_null()
        || orient.is_null()
        || gradient_mid.is_null()
        || gradient_image.is_null()
        || orient_out.is_null()
        || curvature_out.is_null()
        || converged.is_null()
        || evaluated.is_null()
    {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if !(separation.is_finite() && separation > 0.0) {
        return RGSADDLE_INVALID_PARAMETER;
    }
    if pair_count > 0 && pairs.is_null() {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let pairs_fit = pair_count
        .checked_mul(std::mem::size_of::<DimerLbfgsPairC>())
        .is_some_and(|bytes| bytes <= isize::MAX as usize);
    if !pairs_fit {
        return RGSADDLE_INVALID_PARAMETER;
    }
    let basis = match load_basis(basis, n_us, basis_cols) {
        Ok(basis) => basis,
        Err(status) => return status,
    };
    let raw_pairs = if pair_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pairs, pair_count) }
    };
    let mut s_storage = Vec::with_capacity(pair_count);
    let mut y_storage = Vec::with_capacity(pair_count);
    for pair in raw_pairs {
        if pair.s.is_null() || pair.y.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        s_storage.push(unsafe { slice::from_raw_parts(pair.s, n_us) });
        y_storage.push(unsafe { slice::from_raw_parts(pair.y, n_us) });
    }
    let rust_pairs: Vec<DimerLbfgsPair<'_>> = s_storage
        .iter()
        .zip(y_storage.iter())
        .map(|(s, y)| DimerLbfgsPair {
            s: ArrayView1::from(*s),
            y: ArrayView1::from(*y),
        })
        .collect();
    let variance = if variance.is_null() {
        None
    } else {
        Some(view(variance, n_us))
    };
    let basis_view = basis.as_ref().map(|columns| columns.view());
    let step = dimer_modified_newton_step(
        view(midpoint, n_us),
        view(orient, n_us),
        view(gradient_mid, n_us),
        view(gradient_image, n_us),
        separation,
        angle_tol,
        estimate_curvature != 0,
        variance,
        basis_view,
        &rust_pairs,
        |position| {
            let Some(image) = image else {
                return Err(SaddleError::Invalid("dimer image callback".into()));
            };
            if image_position_out.is_null()
                || image_energy_out.is_null()
                || image_gradient_out.is_null()
            {
                return Err(SaddleError::Invalid("dimer image output".into()));
            }
            let mut energy = 0.0;
            let mut gradient = vec![0.0; n_us];
            let rc = unsafe {
                image(
                    image_user,
                    position.as_ptr(),
                    &mut energy,
                    gradient.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(SaddleError::Surface("dimer image evaluation failed".into()));
            }
            Ok((energy, Array1::from_vec(gradient)))
        },
    );
    match step {
        Ok(step) => {
            let Some(orient_slice) = step.orient.as_slice() else {
                return RGSADDLE_SHAPE;
            };
            if step.evaluated {
                let (Some(pos), Some(energy), Some(grad)) = (
                    step.image_position.as_ref(),
                    step.image_energy,
                    step.image_gradient.as_ref(),
                ) else {
                    return RGSADDLE_SHAPE;
                };
                let (Some(pos_slice), Some(grad_slice)) = (pos.as_slice(), grad.as_slice()) else {
                    return RGSADDLE_SHAPE;
                };
                unsafe {
                    slice::from_raw_parts_mut(orient_out, n_us).copy_from_slice(orient_slice);
                    *curvature_out = step.curvature;
                    *converged = i32::from(step.converged);
                    *evaluated = i32::from(step.evaluated);
                    slice::from_raw_parts_mut(image_position_out, n_us).copy_from_slice(pos_slice);
                    *image_energy_out = energy;
                    slice::from_raw_parts_mut(image_gradient_out, n_us).copy_from_slice(grad_slice);
                }
            } else {
                unsafe {
                    slice::from_raw_parts_mut(orient_out, n_us).copy_from_slice(orient_slice);
                    *curvature_out = step.curvature;
                    *converged = i32::from(step.converged);
                    *evaluated = i32::from(step.evaluated);
                }
            }
            RGSADDLE_OK
        }
        Err(SaddleError::Surface(_)) => unsafe {
            std::ptr::copy(orient, orient_out, n_us);
            *curvature_out = 0.0;
            *converged = 0;
            *evaluated = 0;
            RGSADDLE_SURFACE_FAILED
        },
        Err(err) => status_of(&err),
    }
}
