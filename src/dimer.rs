//! Single-step dimer primitives.
//!
//! Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999),
//! doi:10.1063/1.480097, define the dimer. Heyden, Bell, and Keil,
//! J. Chem. Phys. 123, 224101 (2005), doi:10.1063/1.2104507, extrapolate
//! the far image from one gradient and expand the rotational force as a
//! Fourier series in the rotation angle. Kästner and Sherwood, J. Chem.
//! Phys. 128, 014106 (2008), doi:10.1063/1.2815812, keep that rotation
//! in an L-BFGS plane.
//!
//! [`dimer_trial_angle`] is `0.5 * atan2(0.5 * ||F||, |C|)`. A zero
//! norm returns zero for every finite curvature. An exactly zero part
//! of the rotational force in that plane has trial angle zero for every
//! finite curvature and is stationary when the angle tolerance is above
//! zero.
//!
//! [`crate::minmode::MinModeSession`] is a different loop. Its trial
//! angle is `0.5 * (|b1| / (|C| + 1e-300)).atan()`, and its Fourier
//! series is in the curvature. [`crate::rotation_force_error`] is
//! `atan2(|F|, |C|) / 2`. The session does not call these functions.

use ndarray::{Array1, ArrayView1, ArrayView2};
use rgsafemath_core::atan2_certified;

use crate::error::SaddleError;
use crate::vec3::{dot_slice, norm_slice};

/// Initial inverse-Hessian scale of an empty dimer rotation memory.
const DIMER_LBFGS_SCALE: f64 = 0.01;

/// One caller-owned L-BFGS pair, oldest first when several are passed.
///
/// `s` is `orient_new - orient` from an earlier rotation. `y` is
/// `-(F_new - F_old)` for the rotational force of that step. This crate
/// does not negate `y` again and does not store the pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DimerLbfgsPair<'a> {
    /// Displacement of the axis, `orient_new - orient`.
    pub s: ArrayView1<'a, f64>,
    /// Rotational-force change, already signed as `-(F_new - F_old)`.
    pub y: ArrayView1<'a, f64>,
}

/// Axis, curvature, and image left by one modified Newton rotation.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DimerNewtonStep {
    /// Rotated axis. A converged step writes the unit axis.
    pub orient: Array1<f64>,
    /// Fourier curvature when requested, otherwise zero. A converged
    /// step, including a zero in-plane force under a positive
    /// tolerance, writes 0 and does not evaluate the image.
    pub curvature: f64,
    /// True when the trial angle was strictly below the tolerance.
    /// An exactly zero in-plane force has trial angle zero for every
    /// finite curvature, so any tolerance above zero sets this flag.
    pub converged: bool,
    /// True when the image callback ran and returned a finite gradient.
    pub evaluated: bool,
    /// Point passed to the image callback.
    pub image_position: Option<Array1<f64>>,
    /// Energy the callback returned.
    pub image_energy: Option<f64>,
    /// Gradient the callback returned.
    pub image_gradient: Option<Array1<f64>>,
}

/// Rotational force from the midpoint gradient `G0` and the image gradient `G1`.
///
/// `F1 = -G1` and `F2 = -2 G0 + G1`. Henkelman and Jónsson, J. Chem.
/// Phys. 111, 7010 (1999), doi:10.1063/1.480097. The second force is the
/// one-image extrapolation of Heyden, Bell, and Keil, J. Chem. Phys.
/// 123, 224101 (2005), doi:10.1063/1.2104507.
///
/// With `variance` omitted, each force loses its raw dot with `orient`.
/// The product is not divided by `orient · orient`. With a variance of
/// the same length and at least one positive entry, non-positive entries
/// are replaced by the mean of the positive ones, `w_i = orient_i / v_i`,
/// and the removed term is `orient * (w · F) / (orient · w)`. No positive
/// entry, a denominator that is not finite and positive, or a non-finite
/// weighted vector uses `F - orient (orient · F) / (orient · orient)`.
/// The returned force is `(F1_perp - F2_perp) / separation`.
///
/// `basis`, when set, replaces that force by `Q Q^T` times it. Columns
/// of `Q` are summed as `q (q · f)`. The columns are not assumed
/// orthonormal. Zero columns produce a zero force.
///
/// `separation` must be finite and positive. A length mismatch is
/// [`SaddleError::Shape`]. An empty vector, a non-finite input, or a
/// separation outside that domain is [`SaddleError::Invalid`]. A computed
/// non-finite force is [`SaddleError::NonFinite`].
///
/// ```
/// use ndarray::array;
/// use rgsaddle::dimer_rotational_force;
///
/// let force = dimer_rotational_force(
///     array![1.0, 0.0].view(),
///     array![0.0, 2.0].view(),
///     array![1.0, 0.0].view(),
///     2.0,
///     None,
///     None,
/// )
/// .unwrap();
/// assert_eq!(force, array![0.0, -2.0]);
/// ```
pub fn dimer_rotational_force(
    gradient_mid: ArrayView1<f64>,
    gradient_image: ArrayView1<f64>,
    orient: ArrayView1<f64>,
    separation: f64,
    variance: Option<ArrayView1<f64>>,
    basis: Option<ArrayView2<f64>>,
) -> Result<Array1<f64>, SaddleError> {
    let g0 = owned(gradient_mid);
    let g1 = owned(gradient_image);
    let axis = owned(orient);
    let n = g0.len();
    if n == 0 {
        return Err(SaddleError::Invalid("dimer dimension".into()));
    }
    if g1.len() != n || axis.len() != n {
        return Err(SaddleError::Shape("dimer gradients".into()));
    }
    if !all_finite(&g0) || !all_finite(&g1) {
        return Err(SaddleError::Invalid("non-finite dimer gradient".into()));
    }
    if !all_finite(&axis) {
        return Err(SaddleError::Invalid("non-finite dimer axis".into()));
    }
    if !(separation.is_finite() && separation > 0.0) {
        return Err(SaddleError::Invalid("dimer separation".into()));
    }
    let variance = match variance {
        None => None,
        Some(values) => {
            if values.len() != n {
                return Err(SaddleError::Shape("dimer variance".into()));
            }
            let stored = owned(values);
            if !all_finite(&stored) {
                return Err(SaddleError::Invalid("non-finite dimer variance".into()));
            }
            Some(stored)
        }
    };
    if let Some(columns) = basis {
        if columns.nrows() != n {
            return Err(SaddleError::Shape("dimer basis".into()));
        }
        if columns.iter().any(|value| !value.is_finite()) {
            return Err(SaddleError::Invalid("non-finite dimer basis".into()));
        }
    }
    let (f1, f2) = endpoint_forces(&g0, &g1)?;
    let f1p = project(&f1, &axis, variance.as_deref())?;
    let f2p = project(&f2, &axis, variance.as_deref())?;
    let mut force = Vec::with_capacity(n);
    for (left, right) in f1p.iter().zip(&f2p) {
        let value = separated_difference(*left, *right, separation);
        if !value.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotational force"));
        }
        force.push(value);
    }
    if let Some(columns) = basis {
        force = apply_basis(&force, columns)?;
    }
    Ok(Array1::from_vec(force))
}

/// Trial angle `0.5 * atan2(0.5 * ||F||, |C|)`.
///
/// The arguments are `0.5 * rotational_force_norm` and `|curvature|`,
/// then half of `atan2`. A zero norm returns zero for every finite
/// curvature, including a zero curvature. The sign of that zero follows
/// the force norm. A negative norm returns a negative angle. Every
/// finite input returns a finite angle. A non-finite input is
/// [`SaddleError::Invalid`].
///
/// Compared with `0.5 * atan` of the quotient `(0.5 * norm) / |C|`, a
/// zero norm with a zero curvature returns zero. A force norm of least
/// subnormal magnitude with a zero curvature also returns zero, because
/// `0.5 * norm` underflows to zero. On both inputs the quotient is not
/// finite, and `atan` of it is not finite. Every other finite pair
/// matches `0.5 * atan` of that quotient or differs by one unit in the
/// last place. A zero curvature with a norm of any larger finite
/// magnitude returns `π/4`, an eighth of a turn, with the sign of the
/// norm.
///
/// This is the Kästner and Sherwood guess from a harmonic model,
/// J. Chem. Phys. 128, 014106 (2008), doi:10.1063/1.2815812.
/// [`crate::rotation_force_error`] uses `atan2(|F|, |C|) / 2` and
/// is a different angle.
///
/// ```
/// use rgsaddle::dimer_trial_angle;
///
/// let angle = dimer_trial_angle(2.0, -3.0).unwrap();
/// assert_eq!(angle, 0.5 * (0.5 * 2.0_f64).atan2(3.0));
/// ```
pub fn dimer_trial_angle(rotational_force_norm: f64, curvature: f64) -> Result<f64, SaddleError> {
    if !rotational_force_norm.is_finite() || !curvature.is_finite() {
        return Err(SaddleError::Invalid("dimer trial angle".into()));
    }
    Ok(0.5 * atan2_certified(0.5 * rotational_force_norm, curvature.abs()))
}

/// One force-Fourier rotation in the caller's L-BFGS plane.
///
/// Heyden, Bell, and Keil, J. Chem. Phys. 123, 224101 (2005),
/// doi:10.1063/1.2104507. The plane is the L-BFGS direction of Kästner
/// and Sherwood, J. Chem. Phys. 128, 014106 (2008),
/// doi:10.1063/1.2815812, applied to the rotational force.
///
/// Pairs are oldest first. A pair is kept when `s · y` is finite and
/// positive. `H0` starts at 0.01. Each kept pair replaces it with
/// `(s · y) / (y · y)` when that quotient is finite and positive, and
/// with 0.01 otherwise. The replacement does not keep the previous
/// scale. `rho` is `1 / (s · y)`. The plane vector is `-H F`, with `F`
/// the rotational force. There is no memory cap. A pair that would fail
/// a stricter curvature gate is still kept when `s · y` is positive.
///
/// The oriented force is the part of `F` along the unit perpendicular
/// of that plane vector. The angle is applied along the unit oriented
/// force, `F_oriented / ||F_oriented||`. A plane vector that points
/// against the force therefore still rotates with the force.
///
/// `orient` is normalized once at entry, so any nonzero finite axis is
/// accepted and every later use, including the returned axis, is that
/// unit vector. A zero axis, or an axis whose length is not finite, is
/// [`SaddleError::Invalid`].
///
/// `angle_tol` must be finite, or `+∞`. NaN and `-∞` are
/// [`SaddleError::Invalid`]. A finite negative tolerance is compared as
/// a finite number, the same as zero. `+∞` accepts every finite trial
/// angle. The comparison is strict: an angle equal to the tolerance is
/// not converged. A zero rotational force is a stationary orientation
/// (Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999), eq. 13,
/// doi:10.1063/1.480097). An angle tolerance above zero, including
/// `+∞`, converges: the step writes the unit axis, writes curvature
/// zero, and does not call `image`. An angle tolerance at or below zero
/// is [`SaddleError::NonFinite`] and returns no step. A nonzero force
/// whose part in the L-BFGS plane is exactly zero has trial angle zero
/// for every finite curvature. A tolerance above zero, including `+∞`,
/// then converges the same way: the unit axis, curvature zero, and no
/// image call. A tolerance of zero or a finite negative tolerance does
/// not. The comparison is strict, so a zero angle is not below that
/// tolerance, and the missing plane cannot host a rotation. The refusal
/// matches a zero full rotational force at tolerance zero, which also
/// returns no step.
///
/// The in-plane length is the ordinary Euclidean norm when that sum of
/// squares is finite. When the squares overflow, the length is scaled
/// by the largest absolute component, the same rearrangement as
/// `hypot`, so a finite force still rotates when the length fits in
/// `f64`. Only an exactly zero in-plane force takes the zero-angle
/// path. A length that is still not finite is
/// [`SaddleError::NonFinite`] and returns no step.
///
/// A finite gradient pair can still overflow the curvature. Midpoint
/// gradient `(8e307, 0.25)`, image gradient `(0, 0)`, unit axis
/// `(1, 0)`, and separation `0.2` return [`SaddleError::NonFinite`]
/// for the curvature and do not call `image`.
///
/// Any other converged step also writes the unit axis, writes curvature
/// zero, and does not call `image`. Otherwise the image is evaluated at
/// `midpoint + orient_est * separation`. An error
/// returned by `image` is propagated unchanged and the image is not
/// returned. A callback that returns a non-finite energy or gradient,
/// or a gradient of the wrong length, is [`SaddleError::Surface`].
///
/// `estimate_curvature` selects the Fourier curvature. The history of
/// pairs stays with the caller. [`crate::minmode::MinModeSession`] does
/// not call this function.
#[allow(clippy::too_many_arguments)]
pub fn dimer_modified_newton_step<F>(
    midpoint: ArrayView1<f64>,
    orient: ArrayView1<f64>,
    gradient_mid: ArrayView1<f64>,
    gradient_image: ArrayView1<f64>,
    separation: f64,
    angle_tol: f64,
    estimate_curvature: bool,
    variance: Option<ArrayView1<f64>>,
    basis: Option<ArrayView2<f64>>,
    pairs: &[DimerLbfgsPair<'_>],
    mut image: F,
) -> Result<DimerNewtonStep, SaddleError>
where
    F: FnMut(ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError>,
{
    if angle_tol.is_nan() || angle_tol == f64::NEG_INFINITY {
        return Err(SaddleError::Invalid("dimer angle tolerance".into()));
    }
    let mid = owned(midpoint);
    let axis = owned(orient);
    let g0 = owned(gradient_mid);
    let g1 = owned(gradient_image);
    let n = axis.len();
    if n == 0 || mid.is_empty() {
        return Err(SaddleError::Invalid("dimer dimension".into()));
    }
    if mid.len() != n || g0.len() != n || g1.len() != n {
        return Err(SaddleError::Shape("dimer gradients".into()));
    }
    if !all_finite(&mid) {
        return Err(SaddleError::Invalid("non-finite dimer midpoint".into()));
    }
    let axis = unit_axis(&axis)?;
    let f_rot = dimer_rotational_force(
        ArrayView1::from(g0.as_slice()),
        ArrayView1::from(g1.as_slice()),
        ArrayView1::from(axis.as_slice()),
        separation,
        variance,
        basis,
    )?;
    // Exact zeros only. Squares of normal values below ~1e-162 flush to 0.
    if f_rot.iter().all(|component| *component == 0.0) {
        if angle_tol > 0.0 {
            return Ok(DimerNewtonStep {
                orient: Array1::from_vec(axis),
                curvature: 0.0,
                converged: true,
                evaluated: false,
                image_position: None,
                image_energy: None,
                image_gradient: None,
            });
        }
        return Err(SaddleError::NonFinite("dimer rotation plane"));
    }
    let f_rot_slice = f_rot
        .as_slice()
        .ok_or_else(|| SaddleError::Shape("dimer rotational force is not contiguous".into()))?;
    let direction = plane_direction(f_rot_slice, pairs)?;
    let (oriented, plane) = oriented_force(f_rot_slice, &direction, &axis)?;
    // `oriented_force` substitutes a zero only for an exactly zero
    // projection. A scaled length that is still not finite is rejected
    // here, before a trial angle of zero could be reported.
    let f0 = euclidean_norm(&oriented);
    if !f0.is_finite() {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    let c0 = axis_curvature(&g0, &g1, &axis, separation);
    if !c0.is_finite() {
        return Err(SaddleError::NonFinite("dimer curvature"));
    }
    let omega_est =
        dimer_trial_angle(f0, c0).map_err(|_| SaddleError::NonFinite("dimer trial angle"))?;
    if omega_est < angle_tol {
        return Ok(DimerNewtonStep {
            orient: Array1::from_vec(axis),
            curvature: 0.0,
            converged: true,
            evaluated: false,
            image_position: None,
            image_energy: None,
            image_gradient: None,
        });
    }
    // An exactly zero in-plane force has trial angle 0. A tolerance
    // above zero already returned. Reaching here means that angle is
    // not strictly below the tolerance, so the missing plane is refused
    // and no step is written. A non-finite length already returned.
    let Some(plane) = plane else {
        return Err(SaddleError::NonFinite("dimer rotation plane"));
    };
    if omega_est == 0.0 {
        return Ok(DimerNewtonStep {
            orient: Array1::from_vec(axis),
            curvature: if estimate_curvature { c0 } else { 0.0 },
            converged: true,
            evaluated: false,
            image_position: None,
            image_energy: None,
            image_gradient: None,
        });
    }
    let orient_est = combine_axis(&axis, &plane, omega_est, true)?;
    let theta_est = combine_axis(&axis, &plane, omega_est, false)?;
    let mut position = Vec::with_capacity(n);
    let mut recovered = Vec::with_capacity(n);
    let mut step_err = Vec::with_capacity(n);
    for (origin, axis) in mid.iter().zip(&orient_est) {
        let delta = axis * separation;
        let value = origin + delta;
        let rec = value - origin;
        if !value.is_finite() || !rec.is_finite() {
            return Err(SaddleError::NonFinite("dimer image position"));
        }
        position.push(value);
        recovered.push(rec);
        step_err.push(rec - delta);
    }
    let rec_norm = euclidean_norm(&recovered);
    let err_norm = euclidean_norm(&step_err);
    if !rec_norm.is_finite()
        || !err_norm.is_finite()
        || rec_norm <= 0.0
        || rec_norm < 0.5 * separation
        || err_norm > 0.5 * separation
    {
        return Err(SaddleError::NonFinite("dimer image position"));
    }
    let (energy, gradient) = image(ArrayView1::from(position.as_slice()))?;
    if !energy.is_finite() || gradient.len() != n || !gradient.iter().all(|value| value.is_finite())
    {
        return Err(SaddleError::Surface("dimer image evaluation failed".into()));
    }
    let f_est = dimer_rotational_force(
        ArrayView1::from(g0.as_slice()),
        gradient.view(),
        ArrayView1::from(orient_est.as_slice()),
        separation,
        variance,
        basis,
    )?;
    let f_est_slice = f_est
        .as_slice()
        .ok_or_else(|| SaddleError::Shape("dimer trial force is not contiguous".into()))?;
    let f_omega = dot_slice(f_est_slice, &theta_est);
    let two_est = 2.0 * omega_est;
    let (sin_2est, cos_2est) = rgsafemath_core::sincos_certified(two_est);
    let a1 = (f_omega - f0 * cos_2est) / (2.0 * sin_2est);
    let b1 = -0.5 * f0;
    if !a1.is_finite() || !b1.is_finite() || !f_omega.is_finite() {
        return Err(SaddleError::NonFinite("dimer Fourier coefficient"));
    }
    // b1 = -0.5 * f0 <= 0; atan2(-b1, -a1) avoids b1/a1 division and signed-zero
    // underflow leaving the dimer at a curvature maximum when a1 > 0.
    let omega = 0.5 * atan2_certified(-b1, -a1);
    if !omega.is_finite() {
        return Err(SaddleError::NonFinite("dimer rotation angle"));
    }
    let orient_out = combine_axis(&axis, &plane, omega, true)?;
    let curvature = if estimate_curvature {
        let (sin_two, cos_two) = rgsafemath_core::sincos_certified(2.0 * omega);
        let value = c0 + a1 * (cos_two - 1.0) + b1 * sin_two;
        if !value.is_finite() {
            return Err(SaddleError::NonFinite("dimer curvature"));
        }
        value
    } else {
        0.0
    };
    Ok(DimerNewtonStep {
        orient: Array1::from_vec(orient_out),
        curvature,
        converged: false,
        evaluated: true,
        image_position: Some(Array1::from_vec(position)),
        image_energy: Some(energy),
        image_gradient: Some(gradient),
    })
}

fn owned(values: ArrayView1<f64>) -> Vec<f64> {
    values.iter().copied().collect()
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn separated_difference(left: f64, right: f64, separation: f64) -> f64 {
    let delta = left - right;
    let value = if delta.is_finite() {
        delta / separation
    } else {
        (left / separation) - (right / separation)
    };
    if value == 0.0 { 0.0 } else { value }
}

fn endpoint_forces(g0: &[f64], g1: &[f64]) -> Result<(Vec<f64>, Vec<f64>), SaddleError> {
    let mut f1 = Vec::with_capacity(g0.len());
    let mut f2 = Vec::with_capacity(g0.len());
    for (&mid, &image) in g0.iter().zip(g1) {
        let first = -image;
        let product = (-2.0) * mid;
        let summed = product + image;
        let second = if product.is_finite() && summed.is_finite() {
            summed
        } else {
            (-2.0_f64).mul_add(mid, image)
        };
        if !first.is_finite() || !second.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotational force"));
        }
        f1.push(first);
        f2.push(second);
    }
    Ok((f1, f2))
}

fn project(
    force: &[f64],
    orient: &[f64],
    variance: Option<&[f64]>,
) -> Result<Vec<f64>, SaddleError> {
    let projected = if let Some(variance) = variance {
        perpendicular_diagonal(force, orient, variance)
            .ok_or(SaddleError::NonFinite("dimer rotational force"))?
    } else {
        perpendicular_classical(force, orient)
    };
    if !all_finite(&projected) {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    Ok(projected)
}

fn perpendicular_classical(force: &[f64], orient: &[f64]) -> Vec<f64> {
    let along = dot_slice(force, orient);
    force
        .iter()
        .zip(orient)
        .map(|(component, axis)| component - axis * along)
        .collect()
}

fn perpendicular_isotropic(force: &[f64], orient: &[f64]) -> Option<Vec<f64>> {
    let denominator = dot_slice(orient, orient);
    if !(denominator.is_finite() && denominator > 0.0) {
        return None;
    }
    let scale = dot_slice(orient, force) / denominator;
    if !scale.is_finite() {
        return None;
    }
    let mut out = Vec::with_capacity(force.len());
    for (&component, &axis) in force.iter().zip(orient) {
        let value = component - axis * scale;
        if !value.is_finite() {
            return None;
        }
        out.push(value);
    }
    Some(out)
}

fn perpendicular_diagonal(force: &[f64], orient: &[f64], variance: &[f64]) -> Option<Vec<f64>> {
    let mut count = 0usize;
    let mut sum = 0.0;
    for &value in variance {
        if value > 0.0 {
            count += 1;
            sum += value;
        }
    }
    if count == 0 {
        return perpendicular_isotropic(force, orient);
    }
    let mean = sum / count as f64;
    if !(mean.is_finite() && mean > 0.0) {
        return perpendicular_isotropic(force, orient);
    }
    let mut weight = Vec::with_capacity(variance.len());
    for (&axis, &value) in orient.iter().zip(variance) {
        let filled = if value > 0.0 { value } else { mean };
        let component = axis / filled;
        if !component.is_finite() {
            return perpendicular_isotropic(force, orient);
        }
        weight.push(component);
    }
    let denominator = dot_slice(orient, &weight);
    if !(denominator.is_finite() && denominator > 0.0) {
        return perpendicular_isotropic(force, orient);
    }
    let scale = dot_slice(&weight, force) / denominator;
    if !scale.is_finite() {
        return perpendicular_isotropic(force, orient);
    }
    let mut out = Vec::with_capacity(force.len());
    for (&component, &axis) in force.iter().zip(orient) {
        let value = component - axis * scale;
        if !value.is_finite() {
            return perpendicular_isotropic(force, orient);
        }
        out.push(value);
    }
    Some(out)
}

fn apply_basis(force: &[f64], basis: ArrayView2<f64>) -> Result<Vec<f64>, SaddleError> {
    if basis.ncols() == 0 {
        return Ok(vec![0.0; force.len()]);
    }
    let mut out = vec![0.0; force.len()];
    for column in basis.columns() {
        let column: Vec<f64> = column.iter().copied().collect();
        let component = dot_slice(&column, force);
        if !component.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotational force"));
        }
        for (row, value) in column.iter().enumerate() {
            out[row] += value * component;
        }
    }
    if !all_finite(&out) {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    Ok(out)
}

fn plane_direction(force: &[f64], pairs: &[DimerLbfgsPair<'_>]) -> Result<Vec<f64>, SaddleError> {
    let n = force.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    // The scalar H0 stays the plain quotient of the newest kept pair: the
    // dimer tests pass that same quotient to `lbfgs_direction`. The
    // recursion itself is `LbfgsPairs`, including a positive product below
    // rgmin's relative-curvature gate, so the direction cannot drift from
    // the library two-loop by a local copy of the dots.
    let mut scale = DIMER_LBFGS_SCALE;
    let mut memory = rgmin::LbfgsPairs::new(n, pairs.len().max(1))
        .map_err(|err| SaddleError::Solver(err.to_string()))?;
    for pair in pairs {
        if pair.s.len() != n || pair.y.len() != n {
            return Err(SaddleError::Shape("dimer L-BFGS pair".into()));
        }
        let sy = rgmin::vecops::dot(pair.s, pair.y);
        if !sy.is_finite() || sy <= 0.0 {
            continue;
        }
        let yy = rgmin::vecops::dot(pair.y, pair.y);
        let quotient = if yy.is_finite() && yy > 0.0 {
            sy / yy
        } else {
            f64::NAN
        };
        scale = if quotient.is_finite() && quotient > 0.0 {
            quotient
        } else {
            DIMER_LBFGS_SCALE
        };
        memory
            .push_positive(pair.s, pair.y)
            .map_err(|err| SaddleError::Solver(err.to_string()))?;
    }
    let gradient = Array1::from_vec(force.to_vec());
    let direction = memory
        .direction(gradient.view(), rgmin::LbfgsH0::Scale(scale))
        .map_err(|err| SaddleError::Solver(err.to_string()))?;
    if direction.iter().any(|value| !value.is_finite()) {
        return Err(SaddleError::NonFinite("dimer L-BFGS direction"));
    }
    Ok(direction.to_vec())
}

fn unit_axis(orient: &[f64]) -> Result<Vec<f64>, SaddleError> {
    if !all_finite(orient) {
        return Err(SaddleError::Invalid("non-finite dimer axis".into()));
    }
    let norm = euclidean_norm(orient);
    if norm == 0.0 {
        return Err(SaddleError::Invalid("dimer axis".into()));
    }
    if !norm.is_finite() {
        return Err(SaddleError::Invalid("non-finite dimer axis".into()));
    }
    let mut out = Vec::with_capacity(orient.len());
    for &value in orient {
        let component = value / norm;
        if !component.is_finite() {
            return Err(SaddleError::Invalid("non-finite dimer axis".into()));
        }
        out.push(component);
    }
    Ok(out)
}

/// Euclidean length with the overflow range of `hypot`.
///
/// A positive finite [`norm_slice`] is returned unchanged, so ordinary
/// vectors keep those bits. When that sum of squares overflows, or it
/// underflows to zero on a nonzero vector, components are divided by
/// the largest absolute entry and the scale is restored. An all-zero
/// vector returns 0. A non-finite component, or a length that still
/// does not fit, is non-finite.
fn euclidean_norm(values: &[f64]) -> f64 {
    let naive = norm_slice(values);
    if naive.is_finite() && naive != 0.0 {
        return naive;
    }
    let mut scale = 0.0;
    for &value in values {
        if !value.is_finite() {
            return value.abs();
        }
        let abs = value.abs();
        if abs > scale {
            scale = abs;
        }
    }
    if scale == 0.0 {
        return naive;
    }
    let mut sum = 0.0;
    for &value in values {
        let reduced = value / scale;
        sum += reduced * reduced;
    }
    scale * sum.sqrt()
}

fn oriented_force(
    force: &[f64],
    direction: &[f64],
    orient: &[f64],
) -> Result<(Vec<f64>, Option<Vec<f64>>), SaddleError> {
    let dir_norm = euclidean_norm(direction);
    if !dir_norm.is_finite() {
        return Err(SaddleError::NonFinite("dimer rotation plane"));
    }
    if dir_norm == 0.0 {
        return Ok((vec![0.0; force.len()], None));
    }
    let along = dot_slice(orient, direction);
    let mut theta_raw: Vec<f64> = direction
        .iter()
        .zip(orient)
        .map(|(component, axis)| component - along * axis)
        .collect();
    // Second Gram-Schmidt pass removes parallel rounding dust when direction || orient.
    let along2 = dot_slice(orient, &theta_raw);
    for (component, &axis) in theta_raw.iter_mut().zip(orient) {
        *component -= along2 * axis;
    }
    let theta_norm = euclidean_norm(&theta_raw);
    if !theta_norm.is_finite() {
        return Err(SaddleError::NonFinite("dimer rotation plane"));
    }
    if theta_norm <= 64.0 * f64::EPSILON * dir_norm {
        return Ok((vec![0.0; force.len()], None));
    }
    let mut theta = Vec::with_capacity(force.len());
    for value in &theta_raw {
        let component = value / theta_norm;
        if !component.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotation plane"));
        }
        theta.push(component);
    }
    let component = dot_slice(force, &theta);
    if !component.is_finite() {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    let oriented: Vec<f64> = theta.iter().map(|axis| axis * component).collect();
    if !all_finite(&oriented) {
        return Err(SaddleError::NonFinite("dimer rotational force"));
    }
    let norm = euclidean_norm(&oriented);
    if norm == 0.0 {
        return Ok((vec![0.0; force.len()], None));
    }
    // A length that does not fit is not a zero projection. Leave the
    // vector in place so the caller rejects it instead of reporting a
    // stationary angle.
    if !norm.is_finite() {
        return Ok((oriented, None));
    }
    let mut plane = Vec::with_capacity(oriented.len());
    for value in &oriented {
        let component = value / norm;
        if !component.is_finite() {
            return Err(SaddleError::NonFinite("dimer rotation plane"));
        }
        plane.push(component);
    }
    Ok((oriented, Some(plane)))
}

fn axis_curvature(g0: &[f64], g1: &[f64], orient: &[f64], separation: f64) -> f64 {
    let mut sum = 0.0;
    let mut finite = true;
    for ((&image, &mid), &axis) in g1.iter().zip(g0).zip(orient) {
        let delta = image - mid;
        let term = if delta.is_finite() {
            delta * axis
        } else {
            delta
        };
        if !term.is_finite() {
            finite = false;
            break;
        }
        sum += term;
        if !sum.is_finite() {
            finite = false;
            break;
        }
    }
    if finite {
        return sum / separation;
    }
    let mut terms = Vec::with_capacity(g0.len());
    for ((&image, &mid), &axis) in g1.iter().zip(g0).zip(orient) {
        let delta = image - mid;
        if !delta.is_finite() {
            return delta;
        }
        let term = delta * axis;
        if !term.is_finite() {
            return term;
        }
        terms.push(term);
    }
    terms.sort_by(|left, right| left.abs().total_cmp(&right.abs()));
    let mut ordered = 0.0;
    for term in terms {
        ordered += term;
    }
    ordered / separation
}

fn combine_axis(
    orient: &[f64],
    plane: &[f64],
    omega: f64,
    axis_not_plane: bool,
) -> Result<Vec<f64>, SaddleError> {
    let (sine, cosine) = rgsafemath_core::sincos_certified(omega);
    let raw: Vec<f64> = orient
        .iter()
        .zip(plane)
        .map(|(axis, turn)| {
            if axis_not_plane {
                cosine * axis + sine * turn
            } else {
                cosine * turn - sine * axis
            }
        })
        .collect();
    let norm = norm_slice(&raw);
    if !(norm.is_finite() && norm > 0.0) {
        return Err(SaddleError::NonFinite("dimer orientation"));
    }
    let mut out = Vec::with_capacity(raw.len());
    for value in raw {
        let component = value / norm;
        if !component.is_finite() {
            return Err(SaddleError::NonFinite("dimer orientation"));
        }
        out.push(component);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, array};

    use super::*;

    fn classical(g0: [f64; 2], g1: [f64; 2], orient: [f64; 2], separation: f64) -> Array1<f64> {
        dimer_rotational_force(
            array![g0[0], g0[1]].view(),
            array![g1[0], g1[1]].view(),
            array![orient[0], orient[1]].view(),
            separation,
            None,
            None,
        )
        .unwrap()
    }

    #[test]
    fn classical_force_matches_the_two_gradient_hand_value() {
        let force = classical([1.0, 0.0], [0.0, 2.0], [1.0, 0.0], 2.0);
        assert_eq!(force[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(force[1].to_bits(), (-2.0_f64).to_bits());
    }

    #[test]
    fn raw_axis_is_not_divided_by_its_square() {
        let force = classical([1.0, 0.0], [0.0, 2.0], [2.0, 0.0], 2.0);
        assert_eq!(force, array![-3.0, -2.0]);
    }

    #[test]
    fn zero_axis_leaves_the_classical_difference() {
        let force = classical([-1.5, -2.0], [-3.0, -4.0], [0.0, 0.0], 1.0);
        assert_eq!(force, array![3.0, 4.0]);
    }

    #[test]
    fn zero_axis_with_variance_is_non_finite() {
        let variance = array![1.0, 1.0];
        let err = dimer_rotational_force(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            Some(variance.view()),
            None,
        );
        assert!(matches!(err, Err(SaddleError::NonFinite(_))));
    }

    #[test]
    fn diagonal_variance_uses_the_positive_weights() {
        let variance = array![1.0, 2.0];
        let force = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        assert_eq!(force, array![-1.0, 2.0]);
        let isotropic = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            None,
            None,
        )
        .unwrap();
        assert_ne!(force, isotropic);
    }

    #[test]
    fn non_positive_variance_is_filled_from_the_positive_mean() {
        let variance = array![1.0, -4.0];
        let force = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        assert_eq!(force, array![-1.5, 1.5]);
    }

    #[test]
    fn all_non_positive_variance_uses_the_isotropic_projection() {
        let variance = array![-1.0, 0.0];
        let weighted = dimer_rotational_force(
            array![-1.5, -3.0].view(),
            array![-3.0, -6.0].view(),
            array![1.0, 1.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        let isotropic = perpendicular_isotropic(&[3.0, 6.0], &[1.0, 1.0]).unwrap();
        assert_eq!(weighted, Array1::from_vec(isotropic));
    }

    #[test]
    fn overflowing_weight_falls_back_to_the_isotropic_projection() {
        let variance = array![1e-320, 1.0];
        let force = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![1.0, 0.0].view(),
            1.0,
            Some(variance.view()),
            None,
        )
        .unwrap();
        assert_eq!(force, array![0.0, 4.0]);
    }

    #[test]
    fn basis_repeats_add_and_zero_columns_clear_the_force() {
        let basis = array![[0.0, 1.0], [0.0, 1.0]];
        let force = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            None,
            Some(basis.t()),
        )
        .unwrap();
        assert_eq!(force, array![0.0, 8.0]);
        let repeated = array![[1.0, 0.0], [1.0, 0.0]];
        let doubled = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            None,
            Some(repeated.t()),
        )
        .unwrap();
        assert_eq!(doubled, array![6.0, 0.0]);
        let empty = Array2::<f64>::zeros((2, 0));
        let cleared = dimer_rotational_force(
            array![-1.5, -2.0].view(),
            array![-3.0, -4.0].view(),
            array![0.0, 0.0].view(),
            1.0,
            None,
            Some(empty.view()),
        )
        .unwrap();
        assert_eq!(cleared, array![0.0, 0.0]);
    }

    #[test]
    fn bad_separation_non_finite_input_and_shape_are_refused() {
        let g0 = array![1.0, 0.0];
        let g1 = array![0.0, 2.0];
        let axis = array![1.0, 0.0];
        for separation in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err =
                dimer_rotational_force(g0.view(), g1.view(), axis.view(), separation, None, None);
            assert!(matches!(err, Err(SaddleError::Invalid(_))), "{separation}");
        }
        let nan = array![f64::NAN, 0.0];
        let inf = array![f64::INFINITY, 0.0];
        assert!(matches!(
            dimer_rotational_force(nan.view(), g1.view(), axis.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            dimer_rotational_force(g0.view(), inf.view(), axis.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            dimer_rotational_force(g0.view(), g1.view(), nan.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        let short = array![1.0];
        assert!(matches!(
            dimer_rotational_force(g0.view(), short.view(), axis.view(), 1.0, None, None),
            Err(SaddleError::Shape(_))
        ));
        let one = dimer_rotational_force(short.view(), short.view(), short.view(), 1.0, None, None)
            .unwrap();
        assert_eq!(one, array![0.0]);
        let empty = Array1::<f64>::zeros(0);
        assert!(matches!(
            dimer_rotational_force(empty.view(), empty.view(), empty.view(), 1.0, None, None),
            Err(SaddleError::Invalid(_))
        ));
        let variance = array![1.0];
        assert!(matches!(
            dimer_rotational_force(
                g0.view(),
                g1.view(),
                axis.view(),
                1.0,
                Some(variance.view()),
                None
            ),
            Err(SaddleError::Shape(_))
        ));
        let bad_variance = array![1.0, f64::NAN];
        assert!(matches!(
            dimer_rotational_force(
                g0.view(),
                g1.view(),
                axis.view(),
                1.0,
                Some(bad_variance.view()),
                None
            ),
            Err(SaddleError::Invalid(_))
        ));
        let basis = array![[1.0, 0.0], [f64::INFINITY, 0.0]];
        assert!(matches!(
            dimer_rotational_force(
                g0.view(),
                g1.view(),
                axis.view(),
                1.0,
                None,
                Some(basis.view())
            ),
            Err(SaddleError::Invalid(_))
        ));
    }

    #[test]
    fn computed_overflow_leaves_no_force() {
        let err = dimer_rotational_force(
            array![0.0, 0.0].view(),
            array![f64::MAX, 0.0].view(),
            array![0.0, 1.0].view(),
            f64::MIN_POSITIVE,
            None,
            None,
        );
        assert!(matches!(
            err,
            Err(SaddleError::NonFinite("dimer rotational force"))
        ));
    }

    #[test]
    fn trial_angle_follows_half_the_arctangent() {
        let angle = dimer_trial_angle(2.0, -3.0).unwrap();
        let reference = |norm: f64, curvature: f64| 0.5 * (0.5 * norm).atan2(curvature.abs());
        assert_eq!(angle.to_bits(), reference(2.0, -3.0).to_bits());
        assert_eq!(angle, dimer_trial_angle(2.0, 3.0).unwrap());
        assert_eq!(
            dimer_trial_angle(-2.0, 3.0).unwrap().to_bits(),
            reference(-2.0, 3.0).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(0.0, 1.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            dimer_trial_angle(1.0, 0.0).unwrap().to_bits(),
            reference(1.0, 0.0).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(-1.0, 0.0).unwrap().to_bits(),
            reference(-1.0, 0.0).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(0.0, 0.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            dimer_trial_angle(-0.0, 0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(0.0, -0.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        let least = f64::from_bits(1);
        assert_eq!(
            dimer_trial_angle(least, 0.0).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            dimer_trial_angle(-least, 0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            dimer_trial_angle(1e308, 1e-308).unwrap().to_bits(),
            reference(1e308, 1e-308).to_bits()
        );
        let shifted_norm = f64::from_bits(0x5725c47ec12d175d);
        let shifted_curvature = f64::from_bits(0x58dcfda488a53e5a);
        let shifted = dimer_trial_angle(shifted_norm, shifted_curvature).unwrap();
        assert_eq!(
            shifted.to_bits(),
            reference(shifted_norm, shifted_curvature).to_bits()
        );
        let quotient = 0.5 * (0.5 * shifted_norm / shifted_curvature.abs()).atan();
        assert_eq!(shifted.to_bits().abs_diff(quotient.to_bits()), 1);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                dimer_trial_angle(value, 1.0),
                Err(SaddleError::Invalid(_))
            ));
            assert!(matches!(
                dimer_trial_angle(1.0, value),
                Err(SaddleError::Invalid(_))
            ));
        }
    }

    #[test]
    fn session_trial_angle_is_a_different_expression() {
        let force = 2.0;
        let curvature = -3.0;
        let here = dimer_trial_angle(force, curvature).unwrap();
        let session = 0.5 * force.abs().atan2(curvature.abs());
        assert_ne!(here.to_bits(), session.to_bits());
    }

    fn hand_step(angle_tol: f64, estimate: bool) -> Result<DimerNewtonStep, SaddleError> {
        dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            array![0.0, 2.0].view(),
            1.0,
            angle_tol,
            estimate,
            None,
            None,
            &[],
            |_| Ok((0.0, array![0.0, 0.0])),
        )
    }

    #[test]
    fn hand_fourier_rotates_along_the_oriented_force() {
        let step = hand_step(0.0, true).unwrap();
        assert!(!step.converged);
        assert!(step.evaluated);
        assert!(step.orient[0] > 0.0);
        assert!(step.orient[1] < 0.0, "orient {:?}", step.orient);
        let root = std::f64::consts::FRAC_1_SQRT_2;
        assert!((step.orient[0] - root).abs() < 1e-12);
        assert!((step.orient[1] + root).abs() < 1e-12);
        assert!((step.curvature + 2.0).abs() < 1e-12, "{}", step.curvature);
        let position = step.image_position.unwrap();
        assert!((position[0] - step.orient[0]).abs() < 1e-12);
        assert!((position[1] - step.orient[1]).abs() < 1e-12);
        let without = hand_step(0.0, false).unwrap();
        assert_eq!(without.curvature.to_bits(), 0.0_f64.to_bits());
        assert!((without.orient[1] + root).abs() < 1e-12);
    }

    #[test]
    fn quadratic_lowest_mode_is_one_modified_newton_step() {
        let lam0 = -2.0;
        let lam1 = 4.0;
        let sep = 0.1;
        let angle = 30.0_f64.to_radians();
        let orient = array![angle.cos(), angle.sin()];
        let mid = array![0.0, 0.0];
        let g0 = array![0.0, 0.0];
        let image0 = array![orient[0] * sep, orient[1] * sep];
        let g1 = array![lam0 * image0[0], lam1 * image0[1]];
        let mut calls = 0;
        let step = dimer_modified_newton_step(
            mid.view(),
            orient.view(),
            g0.view(),
            g1.view(),
            sep,
            1e-8,
            true,
            None,
            None,
            &[],
            |pos| {
                calls += 1;
                let energy = 0.5 * (lam0 * pos[0] * pos[0] + lam1 * pos[1] * pos[1]);
                Ok((energy, array![lam0 * pos[0], lam1 * pos[1]]))
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert!(!step.converged);
        assert!(
            step.orient[0] > 0.999 && step.orient[1].abs() < 1e-8,
            "orient {:?} curvature {}",
            step.orient,
            step.curvature
        );
        assert!(
            (step.curvature + 2.0).abs() < 1e-8,
            "curvature {}",
            step.curvature
        );
    }

    #[test]
    fn a_scaled_axis_matches_the_unit_axis() {
        let lam0 = -2.0;
        let lam1 = 4.0;
        let sep = 0.1;
        let angle = 30.0_f64.to_radians();
        let orient = array![angle.cos(), angle.sin()];
        let scaled = &orient * 2.0;
        let mid = array![0.0, 0.0];
        let g0 = array![0.0, 0.0];
        let image0 = &orient * sep;
        let g1 = array![lam0 * image0[0], lam1 * image0[1]];
        let run = |axis: &Array1<f64>| {
            dimer_modified_newton_step(
                mid.view(),
                axis.view(),
                g0.view(),
                g1.view(),
                sep,
                1e-8,
                true,
                None,
                None,
                &[],
                |pos| {
                    let energy = 0.5 * (lam0 * pos[0] * pos[0] + lam1 * pos[1] * pos[1]);
                    Ok((energy, array![lam0 * pos[0], lam1 * pos[1]]))
                },
            )
            .unwrap()
        };
        let unit = run(&orient);
        let long = run(&scaled);
        assert_eq!(unit.converged, long.converged);
        assert!(!unit.converged);
        assert!((unit.curvature - long.curvature).abs() < 1e-12);
        assert!((unit.curvature + 2.0).abs() < 1e-8);
        for (left, right) in unit.orient.iter().zip(long.orient.iter()) {
            assert!((left - right).abs() < 1e-12);
        }

        let along = array![1.0, 0.0];
        let along_long = array![2.0, 0.0];
        let g_along = array![lam0 * sep, 0.0];
        let run_along = |axis: &Array1<f64>| {
            dimer_modified_newton_step(
                mid.view(),
                axis.view(),
                g0.view(),
                g_along.view(),
                sep,
                1e-8,
                true,
                None,
                None,
                &[],
                |pos| {
                    let energy = 0.5 * (lam0 * pos[0] * pos[0] + lam1 * pos[1] * pos[1]);
                    Ok((energy, array![lam0 * pos[0], lam1 * pos[1]]))
                },
            )
            .unwrap()
        };
        let aligned = run_along(&along);
        let aligned_long = run_along(&along_long);
        assert_eq!(aligned.converged, aligned_long.converged);
        assert!(aligned.converged);
        assert_eq!(aligned.orient, aligned_long.orient);
        assert_eq!(aligned.orient, array![1.0, 0.0]);
        assert_eq!(
            aligned.curvature.to_bits(),
            aligned_long.curvature.to_bits()
        );

        let stayed = |axis: &Array1<f64>| {
            dimer_modified_newton_step(
                mid.view(),
                axis.view(),
                g0.view(),
                array![0.0, 2.0].view(),
                1.0,
                1.0,
                true,
                None,
                None,
                &[],
                |_| Ok((0.0, array![0.0, 0.0])),
            )
            .unwrap()
        };
        let stayed_unit = stayed(&along);
        let stayed_long = stayed(&along_long);
        assert!(stayed_unit.converged && stayed_long.converged);
        assert_eq!(stayed_unit.orient, stayed_long.orient);
        assert_eq!(stayed_unit.orient, array![1.0, 0.0]);
        assert_eq!(
            stayed_unit.curvature.to_bits(),
            stayed_long.curvature.to_bits()
        );

        let reject = |axis: Array1<f64>| {
            dimer_modified_newton_step(
                mid.view(),
                axis.view(),
                g0.view(),
                g_along.view(),
                sep,
                1e-8,
                true,
                None,
                None,
                &[],
                |_| Ok((0.0, array![0.0, 0.0])),
            )
        };
        assert!(matches!(
            reject(array![0.0, 0.0]),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            reject(array![f64::NAN, 0.0]),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            reject(array![f64::INFINITY, 0.0]),
            Err(SaddleError::Invalid(_))
        ));
    }

    #[test]
    fn tolerance_boundaries_decide_whether_the_image_is_called() {
        let mut calls = 0;
        let converged = dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            array![0.0, 2.0].view(),
            1.0,
            1.0,
            true,
            None,
            None,
            &[],
            |_| {
                calls += 1;
                Ok((0.0, array![0.0, 0.0]))
            },
        )
        .unwrap();
        assert_eq!(calls, 0);
        assert!(converged.converged);
        assert!(!converged.evaluated);
        assert_eq!(converged.orient, array![1.0, 0.0]);
        assert_eq!(converged.curvature.to_bits(), 0.0_f64.to_bits());
        assert!(converged.image_position.is_none());
        let omega = dimer_trial_angle(4.0, 0.0).unwrap();
        let equal = hand_step(omega, true).unwrap();
        assert!(!equal.converged);
        assert!(equal.evaluated);
        let above = hand_step(f64::INFINITY, true).unwrap();
        assert!(above.converged);
        assert!(!above.evaluated);
        assert!(matches!(
            hand_step(f64::NAN, true),
            Err(SaddleError::Invalid(_))
        ));
        assert!(matches!(
            hand_step(f64::NEG_INFINITY, true),
            Err(SaddleError::Invalid(_))
        ));
        let negative = hand_step(-1.0, true).unwrap();
        assert!(!negative.converged);
        assert!(negative.evaluated);
    }

    #[test]
    fn a_zero_angle_converges_only_above_zero() {
        let mut calls = 0;
        let step = |tol: f64, calls: &mut usize| {
            dimer_modified_newton_step(
                array![0.0, 0.0].view(),
                array![1.0, 0.0].view(),
                array![0.0, 0.0].view(),
                array![1.0, 0.0].view(),
                1.0,
                tol,
                true,
                None,
                None,
                &[],
                |_| {
                    *calls += 1;
                    Ok((0.0, array![0.0, 0.0]))
                },
            )
        };
        let stayed = step(1e-15, &mut calls).unwrap();
        assert!(stayed.converged);
        assert_eq!(calls, 0);
        assert!(matches!(
            step(0.0, &mut calls),
            Err(SaddleError::NonFinite(_))
        ));
        assert_eq!(calls, 0);
        assert!(matches!(
            step(-1.0, &mut calls),
            Err(SaddleError::NonFinite(_))
        ));
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_zero_rotational_force_is_stationary_for_a_positive_tolerance() {
        let gradients = [
            (array![0.0, 0.0], array![0.0, 0.0]),
            (array![0.3, -1.7], array![0.3, -1.7]),
        ];
        for (g0, g1) in gradients {
            for tol in [1e-8, f64::INFINITY] {
                let mut calls = 0;
                let step = dimer_modified_newton_step(
                    array![0.0, 0.0].view(),
                    array![2.0, 0.0].view(),
                    g0.view(),
                    g1.view(),
                    0.1,
                    tol,
                    true,
                    None,
                    None,
                    &[],
                    |_| {
                        calls += 1;
                        Ok((0.0, array![0.0, 0.0]))
                    },
                )
                .unwrap();
                assert_eq!(calls, 0);
                assert!(step.converged);
                assert!(!step.evaluated);
                assert_eq!(step.orient, array![1.0, 0.0]);
                assert_eq!(step.curvature.to_bits(), 0.0_f64.to_bits());
                assert!(step.image_position.is_none());
            }
            for tol in [0.0, -1.0] {
                let mut calls = 0;
                let err = dimer_modified_newton_step(
                    array![0.0, 0.0].view(),
                    array![1.0, 0.0].view(),
                    g0.view(),
                    g1.view(),
                    0.1,
                    tol,
                    true,
                    None,
                    None,
                    &[],
                    |_| {
                        calls += 1;
                        Ok((0.0, array![0.0, 0.0]))
                    },
                );
                assert!(matches!(err, Err(SaddleError::NonFinite(_))));
                assert_eq!(calls, 0);
            }
        }
    }

    #[test]
    fn a_collapsed_lbfgs_plane_is_stationary_above_zero_tolerance() {
        let basis = array![[1.0], [1.0]];
        let s = array![1.0, 0.0];
        let y = array![1.0, 1.0];
        let pair = DimerLbfgsPair {
            s: s.view(),
            y: y.view(),
        };
        let force = dimer_rotational_force(
            array![0.0, 0.25].view(),
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            1.0,
            None,
            Some(basis.view()),
        )
        .unwrap();
        assert_eq!(force, array![0.5, 0.5]);
        let images = [array![0.0, 0.0], array![1.0, 0.0]];
        for g1 in &images {
            for tol in [1e-8, f64::INFINITY] {
                let mut calls = 0;
                let step = dimer_modified_newton_step(
                    array![0.0, 0.0].view(),
                    array![1.0, 0.0].view(),
                    array![0.0, 0.25].view(),
                    g1.view(),
                    1.0,
                    tol,
                    true,
                    None,
                    Some(basis.view()),
                    &[pair],
                    |_| {
                        calls += 1;
                        Ok((0.0, array![0.0, 0.0]))
                    },
                )
                .unwrap();
                assert_eq!(calls, 0);
                assert!(step.converged);
                assert!(!step.evaluated);
                assert_eq!(step.orient, array![1.0, 0.0]);
                assert_eq!(step.curvature.to_bits(), 0.0_f64.to_bits());
                assert!(step.image_position.is_none());
                assert!(step.image_energy.is_none());
                assert!(step.image_gradient.is_none());
            }
            let mut calls = 0;
            let err = dimer_modified_newton_step(
                array![0.0, 0.0].view(),
                array![1.0, 0.0].view(),
                array![0.0, 0.25].view(),
                g1.view(),
                1.0,
                0.0,
                true,
                None,
                Some(basis.view()),
                &[pair],
                |_| {
                    calls += 1;
                    Ok((0.0, array![0.0, 0.0]))
                },
            );
            assert!(matches!(
                err,
                Err(SaddleError::NonFinite("dimer rotation plane"))
            ));
            assert_eq!(calls, 0);
        }
    }

    #[test]
    fn scaled_length_keeps_a_finite_vector_whose_squares_overflow() {
        assert_eq!(euclidean_norm(&[0.0, 0.0]), 0.0);
        assert_eq!(euclidean_norm(&[0.0, -0.0]), 0.0);
        assert_eq!(euclidean_norm(&[0.0, 1e200]), 1e200);
        assert!(!norm_slice(&[0.0, 1e200]).is_finite());
        assert!(!euclidean_norm(&[f64::MAX, f64::MAX]).is_finite());
        assert!(euclidean_norm(&[f64::NAN, 1.0]).is_nan());
        let overflow = oriented_force(
            &[1.0, 0.0],
            &[f64::MAX, f64::MAX],
            &[
                std::f64::consts::FRAC_1_SQRT_2,
                std::f64::consts::FRAC_1_SQRT_2,
            ],
        );
        assert!(matches!(
            overflow,
            Err(SaddleError::NonFinite("dimer rotation plane"))
        ));
    }

    fn overflow_rotation(
        g1y_or_full: [f64; 2],
        tol: f64,
    ) -> (usize, Result<DimerNewtonStep, SaddleError>) {
        let mut calls = 0;
        let g1 = array![g1y_or_full[0], g1y_or_full[1]];
        let step = dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            g1.view(),
            0.1,
            tol,
            true,
            None,
            None,
            &[],
            |_| {
                calls += 1;
                Ok((0.0, array![0.0, 0.0]))
            },
        );
        (calls, step)
    }

    #[test]
    fn an_overflowing_in_plane_norm_rotates_instead_of_reporting_zero() {
        // Direction length overflows a raw sum of squares at 5e156.
        // Oriented length overflows at 5e154. Both forces are finite.
        // G1.x = 1e10 has finite-difference curvature 1e11 and must not
        // be reported as a converged curvature of 0.
        let images = [[0.0, -5e156], [0.0, -5e154], [1e10, -5e154]];
        let root = std::f64::consts::FRAC_1_SQRT_2;
        for image in images {
            for tol in [1e-8, 0.0] {
                let (calls, step) = overflow_rotation(image, tol);
                let step = step.unwrap();
                assert_eq!(calls, 1, "image {image:?} tol {tol}");
                assert!(!step.converged);
                assert!(step.evaluated);
                assert!((step.orient[0] - root).abs() < 1e-6, "{:?}", step.orient);
                assert!((step.orient[1] - root).abs() < 1e-6, "{:?}", step.orient);
                assert!(
                    step.curvature.is_finite() && step.curvature < -1e150,
                    "curvature {}",
                    step.curvature
                );
            }
            let (calls, step) = overflow_rotation(image, f64::INFINITY);
            let step = step.unwrap();
            assert_eq!(calls, 0);
            assert!(step.converged);
            assert!(!step.evaluated);
            assert_eq!(step.curvature.to_bits(), 0.0_f64.to_bits());
            assert_eq!(step.orient, array![1.0, 0.0]);
        }
    }

    #[test]
    fn a_finite_force_with_overflowing_curvature_is_non_finite() {
        let mut calls = 0;
        let err = dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![8e307, 0.25].view(),
            array![0.0, 0.0].view(),
            0.2,
            1e-8,
            true,
            None,
            None,
            &[],
            |_| {
                calls += 1;
                Ok((0.0, array![0.0, 0.0]))
            },
        );
        assert!(matches!(
            err,
            Err(SaddleError::NonFinite("dimer curvature"))
        ));
        assert_eq!(calls, 0);
    }

    #[test]
    fn a_failed_or_non_finite_image_is_a_surface_error() {
        let err = hand_replace(|_| Err(SaddleError::Surface("stopped".into())));
        assert!(matches!(err, Err(SaddleError::Surface(_))));
        let err = hand_replace(|_| Ok((f64::NAN, array![0.0, 0.0])));
        assert!(matches!(err, Err(SaddleError::Surface(_))));
        let err = hand_replace(|_| Ok((0.0, array![f64::INFINITY, 0.0])));
        assert!(matches!(err, Err(SaddleError::Surface(_))));
        let err = hand_replace(|_| Ok((0.0, array![0.0])));
        assert!(matches!(err, Err(SaddleError::Surface(_))));
        let mut calls = 0;
        let err = dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            array![0.0, 2.0].view(),
            1.0,
            0.0,
            true,
            None,
            None,
            &[DimerLbfgsPair {
                s: array![1.0].view(),
                y: array![1.0, 0.0].view(),
            }],
            |_| {
                calls += 1;
                Ok((0.0, array![0.0, 0.0]))
            },
        );
        assert!(matches!(err, Err(SaddleError::Shape(_))));
        assert_eq!(calls, 0);
    }

    fn hand_replace<F>(image: F) -> Result<DimerNewtonStep, SaddleError>
    where
        F: FnMut(ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError>,
    {
        dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            array![0.0, 2.0].view(),
            1.0,
            0.0,
            true,
            None,
            None,
            &[],
            image,
        )
    }

    #[test]
    fn kept_pairs_match_rgmin_and_a_tiny_positive_product_is_kept() {
        let g = array![1.0, -2.0, 0.5];
        let empty = plane_direction(g.as_slice().unwrap(), &[]).unwrap();
        let rg =
            rgmin::lbfgs_direction(g.view(), &[], &[], rgmin::LbfgsH0::Scale(DIMER_LBFGS_SCALE))
                .unwrap();
        assert_eq!(empty, rg.as_slice().unwrap());

        let s = array![0.2, -0.1, 0.05];
        let y = array![0.4, 0.3, 0.2];
        let sy = rgmin::vecops::dot(s.view(), y.view());
        let yy = rgmin::vecops::dot(y.view(), y.view());
        let h0 = sy / yy;
        let pair = DimerLbfgsPair {
            s: s.view(),
            y: y.view(),
        };
        let ours = plane_direction(g.as_slice().unwrap(), &[pair]).unwrap();
        let rg = rgmin::lbfgs_direction(
            g.view(),
            &[s.view()],
            &[y.view()],
            rgmin::LbfgsH0::Scale(h0),
        )
        .unwrap();
        assert_eq!(ours, rg.as_slice().unwrap());

        let tiny_s = array![1.0, 0.0];
        let tiny_y = array![1e-10, 1.0];
        assert!(
            rgmin::lbfgs_direction(
                array![1.0, -2.0].view(),
                &[tiny_s.view()],
                &[tiny_y.view()],
                rgmin::LbfgsH0::Scale(DIMER_LBFGS_SCALE)
            )
            .is_err()
        );
        let kept = plane_direction(
            array![1.0, -2.0].as_slice().unwrap(),
            &[DimerLbfgsPair {
                s: tiny_s.view(),
                y: tiny_y.view(),
            }],
        )
        .unwrap();
        let steep = plane_direction(array![1.0, -2.0].as_slice().unwrap(), &[]).unwrap();
        assert_ne!(kept, steep);
        assert!(kept.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn non_positive_pairs_are_skipped_and_the_last_kept_pair_sets_the_scale() {
        let g = array![1.0, 1.0, 1.0];
        let s_first = array![1.0, 0.0, 0.0];
        let y_first = array![1.0, 0.0, 0.0];
        let s_skip = array![1.0, 0.0, 0.0];
        let y_skip = array![-1.0, 0.0, 0.0];
        let s_last = array![0.0, 1.0, 0.0];
        let y_last = array![0.0, 2.0, 0.0];
        let first = DimerLbfgsPair {
            s: s_first.view(),
            y: y_first.view(),
        };
        let skipped = DimerLbfgsPair {
            s: s_skip.view(),
            y: y_skip.view(),
        };
        let last = DimerLbfgsPair {
            s: s_last.view(),
            y: y_last.view(),
        };
        let with_skip = plane_direction(g.as_slice().unwrap(), &[first, skipped, last]).unwrap();
        let s1 = array![1.0, 0.0, 0.0];
        let y1 = array![1.0, 0.0, 0.0];
        let s2 = array![0.0, 1.0, 0.0];
        let y2 = array![0.0, 2.0, 0.0];
        let rg = rgmin::lbfgs_direction(
            g.view(),
            &[s1.view(), s2.view()],
            &[y1.view(), y2.view()],
            rgmin::LbfgsH0::Scale(0.5),
        )
        .unwrap();
        assert_eq!(with_skip, rg.as_slice().unwrap());
        let other = rgmin::lbfgs_direction(
            g.view(),
            &[s1.view(), s2.view()],
            &[y1.view(), y2.view()],
            rgmin::LbfgsH0::Scale(1.0),
        )
        .unwrap();
        assert_ne!(with_skip, other.as_slice().unwrap());
        let only_negative = plane_direction(g.as_slice().unwrap(), &[skipped]).unwrap();
        let empty = plane_direction(g.as_slice().unwrap(), &[]).unwrap();
        assert_eq!(only_negative, empty);
        let nan_y = array![f64::NAN, 1.0, 0.0];
        let nan_s = array![1.0, 0.0, 0.0];
        let skipped_nan = plane_direction(
            g.as_slice().unwrap(),
            &[DimerLbfgsPair {
                s: nan_s.view(),
                y: nan_y.view(),
            }],
        )
        .unwrap();
        assert_eq!(skipped_nan, empty);
    }

    #[test]
    fn an_overflowing_bb2_scale_falls_back_to_the_constant() {
        let g = array![1e-10, 0.0];
        let s = array![1e150, 0.0];
        let y = array![1e-159, 0.0];
        let sy: f64 = s[0] * y[0];
        assert!(sy.is_finite() && sy > 0.0);
        assert!(!(sy / (y[0] * y[0])).is_finite());
        let ours = plane_direction(
            g.as_slice().unwrap(),
            &[DimerLbfgsPair {
                s: s.view(),
                y: y.view(),
            }],
        )
        .unwrap();
        let rg = rgmin::lbfgs_direction(
            g.view(),
            &[s.view()],
            &[y.view()],
            rgmin::LbfgsH0::Scale(DIMER_LBFGS_SCALE),
        )
        .unwrap();
        assert_eq!(ours, rg.as_slice().unwrap());
    }

    #[test]
    fn normal_numbers_whose_squares_flush_are_not_zero() {
        let tiny = 1e-200;
        assert_eq!(euclidean_norm(&[tiny, 0.0]), tiny);
        let root = std::f64::consts::FRAC_1_SQRT_2;
        let small = unit_axis(&[tiny, -tiny]).unwrap();
        assert!((small[0] - root).abs() < 1e-12);
        assert!((small[1] + root).abs() < 1e-12);
        assert_eq!(unit_axis(&[1e200, 0.0]).unwrap(), vec![1.0, 0.0]);

        let mut calls = 0;
        let step = dimer_modified_newton_step(
            array![0.0, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            array![0.0, -tiny].view(),
            1.0,
            1e-8,
            true,
            None,
            None,
            &[],
            |_| {
                calls += 1;
                Ok((0.0, array![0.0, 0.0]))
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert!(!step.converged);
        assert!(step.evaluated);
    }

    #[test]
    fn fused_endpoint_and_visible_image_step() {
        let force = dimer_rotational_force(
            array![-1e308, 0.0].view(),
            array![-1e308, 0.0].view(),
            array![0.0, 1.0].view(),
            1.0,
            None,
            None,
        )
        .unwrap();
        assert_eq!(force[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(force[1].to_bits(), 0.0_f64.to_bits());

        let err = dimer_modified_newton_step(
            array![1e20, 0.0].view(),
            array![1.0, 0.0].view(),
            array![0.0, 0.0].view(),
            array![0.0, 2.0].view(),
            1.0,
            0.0,
            true,
            None,
            None,
            &[],
            |_| Ok((0.0, array![0.0, 0.0])),
        );
        assert!(matches!(
            err,
            Err(SaddleError::NonFinite("dimer image position"))
        ));
    }

    #[test]
    fn prefix_overflow_keeps_a_finite_curvature() {
        let axis = unit_axis(&[0.6, 0.6, -0.5]).unwrap();
        let big = 1.6e308;
        let curvature = axis_curvature(&[0.0, 0.0, 0.0], &[big, big, big], &axis, 1.0);
        assert!(curvature.is_finite() && curvature > 0.0, "{curvature}");
    }
}
