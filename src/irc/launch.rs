//! Launch a pair of IRC branches from a measured first-order saddle.

use ndarray::{Array1, ArrayView1, ArrayView2};
use rgsafemath_core::outward::div_down;
use rgsafemath_core::{blue_norm2, repro_dot};

use crate::error::SaddleError;
use crate::mass_metric::{MassMetric, MetricCovector, MetricTangent};

/// Suggest one Cartesian shift when the harmonic model predicts an uphill kick.
///
/// The rows of `modes` are orthonormal vibrations in mass-weighted coordinates.
/// The first curvature is negative and every other curvature is positive.
/// `forces` contains three Cartesian force components per atom. The caller
/// supplies a measured spectrum with no rigid or unresolved modes.
///
/// In the unstable coordinate, the greater of the two predicted kick energies
/// relative to the origin is `|f| dx + lambda dx^2 / 2`. It is positive exactly
/// when `|f / lambda| > dx / 2`. Consider a correction only if the unstable
/// displacement fits inside one kick. Limit the full vibrational Newton step
/// to that radius and require both predicted kicks to descend. The caller
/// must measure the new geometry and recheck its force and index before launch.
///
/// # Errors
///
/// Reject inconsistent dimensions, nonfinite data, invalid masses or kick,
/// an invalid curvature signature and a nonorthonormal correction basis.
pub fn launch_shift(
    masses: ArrayView1<'_, f64>,
    forces: ArrayView1<'_, f64>,
    curvatures: ArrayView1<'_, f64>,
    modes: ArrayView2<'_, f64>,
    dx: f64,
) -> Result<Option<Array1<f64>>, SaddleError> {
    let metric = MassMetric::atoms(masses, forces.len())?;
    let n = curvatures.len();
    if n == 0 || n > forces.len() || modes.dim() != (n, forces.len()) {
        return Err(SaddleError::Shape("IRC vibrational spectrum".into()));
    }
    if !(dx.is_finite() && dx > 0.0) {
        return Err(SaddleError::Invalid("IRC kick length".into()));
    }
    if !forces
        .iter()
        .chain(&curvatures)
        .chain(&modes)
        .all(|x| x.is_finite())
    {
        return Err(SaddleError::NonFinite("IRC launch data"));
    }
    if curvatures[0] >= 0.0 || curvatures.iter().skip(1).any(|&k| k <= 0.0) {
        return Err(SaddleError::Invalid(
            "IRC needs one negative mode first".into(),
        ));
    }

    let weighted = metric
        .weight_covector(MetricCovector::new(forces))?
        .to_vec();
    let modes = modes.as_standard_layout();
    let rows = modes
        .as_slice()
        .ok_or_else(|| SaddleError::Shape("IRC mode rows".into()))?;
    let cols = forces.len();
    let mode = |i: usize| &rows[i * cols..(i + 1) * cols];
    let first = repro_dot(mode(0), &weighted) / curvatures[0];
    if !first.is_finite() {
        return Err(SaddleError::NonFinite("IRC unstable projection"));
    }
    if first.abs() <= 0.5 * dx || first.abs() > dx {
        return Ok(None);
    }

    // Check the supplied basis before treating modal length as a physical arc.
    let bound = 64.0 * cols as f64 * f64::EPSILON;
    let mut q = vec![first];
    for i in 0..n {
        for j in 0..=i {
            let gram = repro_dot(mode(i), mode(j));
            let target = if i == j { 1.0 } else { 0.0 };
            if !gram.is_finite() || (gram - target).abs() > bound {
                return Err(SaddleError::Invalid("IRC modes must be orthonormal".into()));
            }
        }
        if i != 0 {
            q.push(repro_dot(mode(i), &weighted) / curvatures[i]);
        }
    }
    if !q.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("IRC launch correction"));
    }
    let length = blue_norm2(&q);
    if length > dx {
        // Preserve the Newton direction. At the shifted point the unstable
        // force divided by its curvature is first - q[0]. Both harmonic
        // kicks descend strictly only below half a kick in magnitude.
        let scale = div_down(dx, length.next_up());
        for v in &mut q {
            *v *= scale;
        }
        if (first - q[0]).abs() >= 0.5 * dx || blue_norm2(&q) > dx {
            return Ok(None);
        }
    }
    let mut column = vec![0.0; n];
    let delta = Array1::from_shape_fn(cols, |j| {
        for (i, component) in column.iter_mut().enumerate() {
            *component = mode(i)[j];
        }
        repro_dot(&column, &q)
    });
    let shift = metric.unweight_tangent(MetricTangent::new(delta.view()))?;
    if !shift.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("IRC Cartesian correction"));
    }
    Ok(Some(shift))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, s};

    #[test]
    fn full_step_scales_force_and_displacement_in_the_mass_metric() {
        let mass = array![4.0];
        let forces = array![-3.0, 2.0, 100.0];
        let k = array![-2.0, 4.0];
        let modes = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let apply = |v: ArrayView2<'_, f64>| {
            launch_shift(mass.view(), forces.view(), k.view(), v, 1.0).unwrap()
        };
        assert_eq!(apply(modes.t()).unwrap(), array![0.375, 0.125, 0.0]);
        assert_eq!(apply((-&modes).t()), apply(modes.t()));
    }

    #[test]
    fn projections_survive_cancellation_and_keep_mode_sign() {
        let got = launch_shift(
            array![1., 1.].view(),
            array![1e16, 1., -1e16, 2., 0., 0.].view(),
            array![-2.].view(),
            array![[0.5, 0.5, 0.5, 0.5, 0., 0.]].view(),
            1.0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(got, array![-0.375, -0.375, -0.375, -0.375, 0., 0.]);
    }

    #[test]
    fn both_thresholds_apply_to_the_measured_spectrum() {
        let apply = |x, y| {
            launch_shift(
                array![1.].view(),
                array![x, y, 0.].view(),
                array![-1., 1.].view(),
                array![[1., 0., 0.], [0., 1., 0.]].view(),
                1.0,
            )
            .unwrap()
        };
        assert_eq!(apply(0.5, 0.0), None);
        // Scaling (-0.75, 1) to one kick leaves a residual of 0.15.
        // Reversing the unstable force must reflect the same correction.
        let shifted = apply(0.75, 1.0).unwrap();
        let reflected = apply(-0.75, 1.0).unwrap();
        let length = blue_norm2(shifted.as_slice().unwrap());
        assert!(length <= 1.0 && length >= 1.0 - 4.0 * f64::EPSILON);
        assert!((shifted[0] + 0.6).abs() <= 2.0 * f64::EPSILON);
        assert!((shifted[1] - 0.8).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(reflected, array![-shifted[0], shifted[1], 0.0]);
        for direction in [-1.0, 1.0] {
            let residual = 0.75 + shifted[0];
            assert!(-direction * residual - 0.5 < 0.0);
        }
        // A larger transverse component leaves one uphill branch.
        assert_eq!(apply(0.75, 3.0), None);
        assert_eq!(apply(-1.1, 0.0), None);
        assert_eq!(apply(1.0, 0.0).unwrap(), array![-1., 0., 0.]);
    }

    #[test]
    fn invalid_corrections_never_produce_a_launch() {
        let modes = array![[1., 0., 0.], [1., 0., 0.]];
        let apply = |v: ArrayView2<'_, f64>, k, dx| {
            launch_shift(
                array![1.].view(),
                array![0.75, 0., 0.].view(),
                array![-1., k].view(),
                v,
                dx,
            )
        };
        assert!(apply(modes.slice(s![..1, ..]), 1.0, 1.0).is_err());
        assert!(apply(modes.view(), 1.0, 1.0).is_err());
        assert!(apply(modes.view(), f64::NAN, 1.0).is_err());
        assert!(apply(modes.view(), 0.0, 1.0).is_err());
        assert!(apply(modes.view(), -1.0, 1.0).is_err());
        assert!(apply(modes.view(), 1.0, f64::INFINITY).is_err());
    }
}
