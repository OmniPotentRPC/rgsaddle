//! Restricted-step partitioned rational function optimization.
//!
//! Baker, *J. Comput. Chem.* 7 (1986) 385,
//! <https://doi.org/10.1002/jcc.540070402>, splits an index-1 step
//! into two rational-function problems: a 2 by 2 problem that
//! maximizes along one mode, and one problem that minimizes
//! on the complement. The complement takes the size of each of its
//! curvatures, so that a second negative one does not draw the step
//! along a mode without force. Besalu and Bofill, *Theor. Chem. Acc.* 100
//! (1998) 265, <https://doi.org/10.1007/s002140050387>, scale that
//! augmented Hessian by `alpha` and solve `alpha` so the step lies
//! inside the trust sphere. `alpha = 1` is the pure partition. A
//! step already inside the sphere is kept. The sphere is the
//! Euclidean norm of the Cartesian displacement.
//!
//! The i-PI Nichols shift is a different displacement and stays in
//! [`crate::nichols`].
//!
//! The rational-function form is that of Banerjee, Adams, Simons, and
//! Shepard, J. Phys. Chem. 89, 52 (1985), doi:10.1021/j100247a015.
//!
//! Units: the Cartesian Hessian is in eV/Angstrom^2, the gradient in
//! eV/Angstrom, masses in amu and the trust radius and the returned
//! displacement in Angstrom. The eigenbasis entry points work in
//! mass-weighted coordinates: eigenvalues in eV/(Angstrom^2 amu), gradient
//! components in eV/(Angstrom sqrt(amu)) and steps in Angstrom sqrt(amu).
//! `alpha` is dimensionless.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::SaddleError;
use crate::linalg::l2;
use crate::nichols::{mass_weight, masses_or_ones, sym_eigh};

/// Which stationary structure the partition is aimed at.
///
/// There is no default; pass the kind explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrfoKind {
    /// Maximize along the first mode and minimize along the rest.
    Index1,
    /// Minimize along every mode. One restricted-step RFO.
    Minimize,
}

fn secular_minimize(evals: &[f64], gradient: &[f64], alpha: f64) -> Result<f64, SaddleError> {
    let e0 = evals.iter().copied().fold(f64::INFINITY, f64::min);
    let mut g2 = 0.0;
    for g in gradient {
        g2 += g * g;
    }
    let mut mu = 0.5 * (e0 - (e0 * e0 + 4.0 * alpha * g2).sqrt());
    for _ in 0..50 {
        let mut f = -mu / alpha;
        let mut fp = -1.0 / alpha;
        for (&ei, &gi) in evals.iter().zip(gradient.iter()) {
            let d = mu - ei;
            f += gi * gi / d;
            fp += -(gi * gi) / (d * d);
        }
        if !f.is_finite() || !fp.is_finite() {
            return Err(SaddleError::NonFinite("RFO secular equation"));
        }
        if f.abs() < 1e-14 * (1.0 + mu.abs()) {
            break;
        }
        let mut mu_new = mu - f / fp;
        if !mu_new.is_finite() || mu_new >= e0 {
            mu_new = 0.5 * (mu + e0) - 1e-12;
        }
        mu = mu_new;
    }
    if !mu.is_finite() || mu >= e0 {
        return Err(SaddleError::NonFinite("RFO level shift"));
    }
    Ok(mu)
}

fn maximize_root(curvature: f64, gradient: f64, alpha: f64) -> f64 {
    let disc = (curvature * curvature + 4.0 * alpha * gradient * gradient).sqrt();
    0.5 * (curvature + disc)
}

/// Partitioned RFO step in the eigenbasis at a fixed scaling `alpha`.
///
/// `gradient` is the energy gradient in the basis of `evals`.
/// [`PrfoKind::Index1`] maximizes along mode 0, with the sign of its
/// curvature, and minimizes along the others. [`PrfoKind::Minimize`]
/// minimizes along every mode. A minimization takes the size of each
/// curvature, so the order of those modes does not matter.
///
/// `evals` and `gradient` have the same length `n`, in the units of the
/// module docs. `alpha` is positive and finite; `1.0` is the pure partition
/// and a larger value shortens the step. The result has length `n`, one
/// step component per mode.
///
/// # Errors
///
/// - [`SaddleError::Shape`] when `n == 0`, `gradient.len() != n`, or
///   `kind` is [`PrfoKind::Index1`] with `n < 2`.
/// - [`SaddleError::Invalid`] when `alpha` is not positive and finite.
/// - [`SaddleError::NonFinite`] when the secular equation or the step is not
///   finite.
pub fn partitioned_rfo_eigen(
    evals: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    alpha: f64,
    kind: PrfoKind,
) -> Result<Array1<f64>, SaddleError> {
    let n = evals.len();
    if n == 0 || gradient.len() != n {
        return Err(SaddleError::Shape(
            "eigenvalues and the eigenbasis gradient must agree".into(),
        ));
    }
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(SaddleError::Invalid(
            "RFO scaling must be positive and finite".into(),
        ));
    }
    if kind == PrfoKind::Index1 && n < 2 {
        return Err(SaddleError::Shape(
            "an index-1 partition needs two or more modes".into(),
        ));
    }
    let mut step = Array1::<f64>::zeros(n);
    let min_from = if kind == PrfoKind::Index1 {
        let mu = maximize_root(evals[0], gradient[0], alpha);
        let denom = mu - evals[0];
        step[0] = if gradient[0].abs() < 1e-16 || denom.abs() < 1e-18 {
            0.0
        } else {
            gradient[0] / denom
        };
        1
    } else {
        0
    };
    if min_from < n {
        let eps: Vec<f64> = evals.iter().skip(min_from).map(|e| e.abs()).collect();
        let g: Vec<f64> = gradient.iter().skip(min_from).copied().collect();
        if g.iter().any(|&value| value != 0.0) {
            let mu = secular_minimize(&eps, &g, alpha)?;
            for (k, (&size, &force)) in eps.iter().zip(&g).enumerate() {
                step[min_from + k] = force / (mu - size);
            }
        }
    }
    if step.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("partitioned RFO step"));
    }
    Ok(step)
}

fn cartesian_of(
    evecs: ArrayView2<f64>,
    step_eig: &Array1<f64>,
    mass: ArrayView1<f64>,
) -> Array1<f64> {
    let n = mass.len();
    let mut step = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut acc = 0.0;
        for k in 0..step_eig.len() {
            acc += evecs[(i, k)] * step_eig[k];
        }
        step[i] = acc / mass[i].sqrt();
    }
    step
}

/// Baker restricted-step partition.
///
/// `evals` and `gradient` are in the orthonormal eigenbasis. `evecs`
/// has those eigenvectors as columns. `mass` is the per-coordinate
/// mass that takes the mass-weighted step back to Cartesian
/// coordinates. The trust radius bounds the Cartesian Euclidean norm.
///
/// `evecs` is `n x n`, `mass` has length `n` in amu and `trust_radius` is in
/// Angstrom. The result is the Cartesian displacement, length `n`, in
/// Angstrom, with norm at most `trust_radius`. The scaling `alpha` is
/// bracketed by doubling (up to 40 times) and then bisected (70 times).
///
/// # Errors
///
/// - [`SaddleError::Invalid`] when `trust_radius` is not positive and
///   finite, or no scaling reached by the doubling puts the step inside it.
/// - Every error of [`partitioned_rfo_eigen`].
/// - [`SaddleError::NonFinite`] when the Cartesian step is not finite.
pub fn restricted_partitioned_rfo(
    evals: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    evecs: ArrayView2<f64>,
    mass: ArrayView1<f64>,
    trust_radius: f64,
    kind: PrfoKind,
) -> Result<Array1<f64>, SaddleError> {
    if !(trust_radius.is_finite() && trust_radius > 0.0) {
        return Err(SaddleError::Invalid(
            "trust radius must be positive and finite".into(),
        ));
    }
    let at = |alpha: f64| -> Result<Array1<f64>, SaddleError> {
        let step_eig = partitioned_rfo_eigen(evals, gradient, alpha, kind)?;
        let step = cartesian_of(evecs, &step_eig, mass);
        if step.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("restricted P-RFO step"));
        }
        Ok(step)
    };
    let within = |v: ArrayView1<f64>| {
        if l2(v) > trust_radius {
            return false;
        }
        let naive = v.dot(&v).sqrt();
        !naive.is_finite() || naive <= trust_radius
    };
    let pure = at(1.0)?;
    if within(pure.view()) {
        return Ok(pure);
    }
    let mut lo = 1.0;
    let mut hi = 2.0;
    let mut bracketed = false;
    for _ in 0..40 {
        let trial = at(hi)?;
        if within(trial.view()) {
            bracketed = true;
            break;
        }
        hi *= 2.0;
    }
    if !bracketed {
        return Err(SaddleError::Invalid(
            "no RFO scaling puts the step inside the trust radius".into(),
        ));
    }
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        let trial = at(mid)?;
        if within(trial.view()) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    at(hi)
}

/// Restricted-step partition from a Cartesian energy Hessian and gradient.
///
/// `hessian` is `n x n` in eV/Angstrom^2 and need only be symmetric to what
/// the eigensolver accepts. `gradient` has length `n` in eV/Angstrom.
/// `masses` is one amu value per coordinate (`None` is unit mass) and
/// `trust_radius` is in Angstrom. Returns the displacement, length `n`, in
/// Angstrom, with norm at most `trust_radius`. It diagonalizes the
/// mass-weighted Hessian, so cost is that of a dense symmetric eigensolve.
///
/// # Errors
///
/// - [`SaddleError::Shape`] when `hessian` is not `n x n`.
/// - [`SaddleError::NonFinite`] when `gradient` has a NaN or infinite entry.
/// - The errors of the mass weighting, the eigensolve and
///   [`restricted_partitioned_rfo`].
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::prfo::{PrfoKind, restricted_prfo_displacement};
///
/// // Mode 0 has negative curvature (-1 eV/Angstrom^2), mode 1 positive (2).
/// let hessian = array![[-1.0, 0.0], [0.0, 2.0]];
/// let gradient = array![1.0, 1.0];
/// let dx = restricted_prfo_displacement(
///     hessian.view(),
///     gradient.view(),
///     None,
///     0.5,
///     PrfoKind::Index1,
/// )?;
/// // Uphill along the negative mode, downhill along the other, inside 0.5 Angstrom.
/// assert!(dx[0] > 0.0 && dx[1] < 0.0);
/// assert!(dx.dot(&dx).sqrt() <= 0.5);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn restricted_prfo_displacement(
    hessian: ArrayView2<f64>,
    gradient: ArrayView1<f64>,
    masses: Option<ArrayView1<f64>>,
    trust_radius: f64,
    kind: PrfoKind,
) -> Result<Array1<f64>, SaddleError> {
    restricted_prfo_with_lowest(hessian, gradient, masses, trust_radius, kind, |_, _| Ok(0))
        .map(|(dx, _)| dx)
}

/// [`restricted_prfo_displacement`] and the lowest eigenvalue of the
/// mass-weighted Hessian it diagonalized, so a caller that reports the
/// curvature does not diagonalize the same matrix twice.
///
/// `climb` gets the ascending eigenvalues and the eigenvectors, one in each
/// column, and returns the mode that [`PrfoKind::Index1`] maximizes along.
pub(crate) fn restricted_prfo_with_lowest(
    hessian: ArrayView2<f64>,
    gradient: ArrayView1<f64>,
    masses: Option<ArrayView1<f64>>,
    trust_radius: f64,
    kind: PrfoKind,
    climb: impl FnOnce(&Array1<f64>, &Array2<f64>) -> Result<usize, SaddleError>,
) -> Result<(Array1<f64>, f64), SaddleError> {
    let n = gradient.len();
    if hessian.nrows() != n || hessian.ncols() != n {
        return Err(SaddleError::Shape(
            "Hessian must be square and match the gradient".into(),
        ));
    }
    if gradient.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("gradient"));
    }
    let mass = masses_or_ones(n, masses)?;
    let weighted = mass_weight(hessian, &mass)?;
    let (mut evals, mut evecs) = sym_eigh(weighted.view())?;
    let lowest = evals[0];
    if kind == PrfoKind::Index1 {
        let first = climb(&evals, &evecs)?;
        crate::climbed_mode::to_front(&mut evals, &mut evecs, &[first]);
    }
    let mut gradient_eig = Array1::<f64>::zeros(n);
    for k in 0..n {
        let mut acc = 0.0;
        for i in 0..n {
            acc += evecs[(i, k)] * gradient[i] / mass[i].sqrt();
        }
        gradient_eig[k] = acc;
    }
    let dx = restricted_partitioned_rfo(
        evals.view(),
        gradient_eig.view(),
        evecs.view(),
        mass.view(),
        trust_radius,
        kind,
    )?;
    Ok((dx, lowest))
}

mod sella;
pub(crate) use sella::prfo_step_and_derivative;
pub use sella::{
    PartitionedRationalFunctionOptimization, SYNONYMS, prfo_get_s, prfo_stepper, prfo_trust_region,
};
