//! Borrowed three-point view and the operations on it.
//!
//! `reflect`, `perp`, and `ascend` are the climbing rules.
//! Goswami, Gunde, and Jónsson, Front. Chem. (2026),
//! doi:10.3389/fchem.2026.1807063, Eq. 3, Eq. 5, and Eq. 9.
//! Curvature is the rigid-pair coupling, Eq. 2, with the forward
//! difference using the half-separation δ = ΔR/2.

use ndarray::{Array1, ArrayView1, ArrayViewMut1, Zip};

use crate::projector::{TangentProjector, UnitNormal};

use crate::error::SaddleError;

/// Inner product used by a stencil. The Euclidean product is
/// `ndarray`'s dot, the same product the band and the dimer already use.
pub trait Metric {
    /// Inner product of two vectors in the stencil coordinate space.
    fn inner(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64;
}

/// Flat Cartesian product.
#[derive(Clone, Copy, Debug, Default)]
pub struct Euclidean;

impl Metric for Euclidean {
    fn inner(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
        left.dot(&right)
    }
}

/// One geometry on the stencil. The view borrows the caller's storage.
#[derive(Clone, Copy)]
pub struct Point<'a> {
    /// Cartesian or generalized coordinates.
    pub x: ArrayView1<'a, f64>,
    /// Potential energy at `x`.
    pub e: f64,
    /// Energy gradient at `x`, with the same length and order as `x`.
    pub g: ArrayView1<'a, f64>,
}

/// How far a rigid or extrapolated side sits from the centre.
///
/// `Fixed` is δ = ΔR/2. `FromNoise` records the gradient noise used
/// to pick that width; the session still stores the chosen δ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Delta {
    /// A fixed positive half-separation in the coordinate length unit.
    Fixed(f64),
    /// A step chosen from the gradient noise.
    FromNoise {
        /// Gradient noise. None asks the caller to supply it later.
        eps_g: Option<f64>,
    },
}

/// Where the two side points come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sides {
    /// No side points.
    None,
    /// Use the adjacent points already present in a chain.
    Neighbours,
    /// Side points from a rigid displacement.
    Rigid {
        /// Half-separation of the two side points.
        half: Delta,
    },
    /// Side points extrapolated from the neighbours.
    Extrapolated {
        /// Half-separation of the two side points.
        half: Delta,
    },
}

/// Centre and its two neighbours. The metric is a value, not a trait object.
#[derive(Clone, Copy)]
pub struct Triad<'a, M: Metric = Euclidean> {
    /// Point on the backward side, when available.
    pub prev: Option<Point<'a>>,
    /// Point where the stencil operation is evaluated.
    pub centre: Point<'a>,
    /// Point on the forward side, when available.
    pub next: Option<Point<'a>>,
    /// Inner product used for projections and curvature.
    pub metric: M,
}

impl<'a, M: Metric> Triad<'a, M> {
    /// Build a centre-only triad; assign `prev` and `next` as needed.
    pub fn new(centre: Point<'a>, metric: M) -> Self {
        Self {
            prev: None,
            centre,
            next: None,
            metric,
        }
    }

    /// Curvature along a unit axis.
    ///
    /// With both side gradients, `(g+ - g-) · axis / (2 δ)`.
    /// With only the forward side, `(g+ - g0) · axis / δ`, which is
    /// the forward difference against the centre at half-separation δ.
    /// Goswami, Gunde, and Jónsson, Front. Chem. (2026),
    /// doi:10.3389/fchem.2026.1807063, Eq. 2.
    pub fn curvature(&self, axis: ArrayView1<f64>, half: f64) -> Result<f64, SaddleError> {
        if !(half.is_finite() && half > 0.0) {
            return Err(SaddleError::Invalid(
                "stencil half-separation must be positive and finite".into(),
            ));
        }
        let Some(next) = self.next else {
            return Err(SaddleError::Invalid(
                "stencil curvature needs the forward side".into(),
            ));
        };
        let action = if let Some(prev) = self.prev {
            (&next.g.to_owned() - &prev.g.to_owned()) / (2.0 * half)
        } else {
            (&next.g.to_owned() - &self.centre.g.to_owned()) / half
        };
        Ok(self.metric.inner(action.view(), axis))
    }
}

/// Householder reflection `f - 2 (f · v) v`.
///
/// The subtraction is the band climbing-image expression, so a caller
/// that already used that spelling keeps its bits.
pub fn reflect(force: ArrayView1<f64>, axis: ArrayView1<f64>) -> Array1<f64> {
    let mut out = Array1::zeros(force.len());
    reflect_into(force, axis, out.view_mut());
    out
}

/// [`reflect`] written into `out`, element for element the same bits.
pub fn reflect_into(force: ArrayView1<f64>, axis: ArrayView1<f64>, out: ArrayViewMut1<f64>) {
    let twice = 2.0 * force.dot(&axis);
    Zip::from(out)
        .and(force)
        .and(axis)
        .for_each(|o, &f, &a| *o = f - a * twice);
}

/// Perpendicular part `f - (f · v) v`.
pub fn perp(force: ArrayView1<f64>, axis: ArrayView1<f64>) -> Array1<f64> {
    UnitNormal::new(axis).project(force)
}

/// [`perp`] written into `out`.
pub fn perp_into(force: ArrayView1<f64>, axis: ArrayView1<f64>, out: ArrayViewMut1<f64>) {
    let parallel = force.dot(&axis);
    Zip::from(out)
        .and(force)
        .and(axis)
        .for_each(|o, &f, &a| *o = f - a * parallel);
}

/// Climb along the axis while the curvature is not negative: `-(f · v) v`.
pub fn ascend(force: ArrayView1<f64>, axis: ArrayView1<f64>) -> Array1<f64> {
    let parallel = force.dot(&axis);
    axis.to_owned() * (-parallel)
}

/// Curvature of a finite-difference action, `action · axis`.
pub fn curvature_along(action: ArrayView1<f64>, axis: ArrayView1<f64>) -> f64 {
    action.dot(&axis)
}

/// Tangent rule. The same two branches as [`crate::tangent::TangentKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TangentRule {
    /// Forward-difference tangent of Mills, Jónsson, and Schenter,
    /// *Surface Science* 324, 305 (1995).
    Simple,
    /// Energy-weighted tangent of Henkelman and Jónsson,
    /// *J. Chem. Phys.* 113, 9978 (2000), doi:10.1063/1.1323224.
    Improved,
}

/// Scale `v` to unit length when its norm is above `1e-10` and finite.
fn unit_in_place(mut v: ArrayViewMut1<f64>) -> bool {
    let norm = v.dot(&v).sqrt();
    if norm > 1e-10 && norm.is_finite() {
        v /= norm;
        return true;
    }
    false
}

/// Unit tangent from the two minimum-imaged segments and the three energies.
pub fn unit_tangent(
    kind: TangentRule,
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
    energy: f64,
    energy_prev: f64,
    energy_next: f64,
) -> Result<Array1<f64>, SaddleError> {
    let mut out = Array1::zeros(pos_diff_next.len());
    unit_tangent_into(
        kind,
        pos_diff_next,
        pos_diff_prev,
        energy,
        energy_prev,
        energy_next,
        out.view_mut(),
    )?;
    Ok(out)
}

/// [`unit_tangent`] written into `out`. When the weighted tangent
/// vanishes, the forward and then the backward segment take its place.
pub fn unit_tangent_into(
    kind: TangentRule,
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
    energy: f64,
    energy_prev: f64,
    energy_next: f64,
    mut out: ArrayViewMut1<f64>,
) -> Result<(), SaddleError> {
    let chosen = Pick::of(kind, energy, energy_prev, energy_next);
    chosen.fill(pos_diff_next, pos_diff_prev, out.view_mut());
    settle(out, pos_diff_next, pos_diff_prev, |v, _| unit_in_place(v))
}

/// Segment, or blend of both segments, that a tangent rule selects.
#[derive(Clone, Copy)]
enum Pick {
    Next,
    Prev,
    Mix { next: f64, prev: f64 },
}

impl Pick {
    fn of(kind: TangentRule, energy: f64, energy_prev: f64, energy_next: f64) -> Self {
        match kind {
            TangentRule::Simple => Pick::Next,
            TangentRule::Improved => {
                if energy_next > energy && energy > energy_prev {
                    Pick::Next
                } else if energy > energy_next && energy_prev > energy {
                    Pick::Prev
                } else {
                    let energy_diff_prev = energy_prev - energy;
                    let energy_diff_next = energy_next - energy;
                    let min_diff = energy_diff_prev.abs().min(energy_diff_next.abs());
                    let max_diff = energy_diff_prev.abs().max(energy_diff_next.abs());
                    if energy_diff_prev > energy_diff_next {
                        Pick::Mix {
                            next: min_diff,
                            prev: max_diff,
                        }
                    } else {
                        Pick::Mix {
                            next: max_diff,
                            prev: min_diff,
                        }
                    }
                }
            }
        }
    }

    fn fill(
        self,
        pos_diff_next: ArrayView1<f64>,
        pos_diff_prev: ArrayView1<f64>,
        mut out: ArrayViewMut1<f64>,
    ) {
        match self {
            Pick::Next => out.assign(&pos_diff_next),
            Pick::Prev => out.assign(&pos_diff_prev),
            Pick::Mix { next, prev } => Zip::from(out.view_mut())
                .and(pos_diff_next)
                .and(pos_diff_prev)
                .for_each(|t, &n, &p| *t = n * next + p * prev),
        }
    }
}

/// Normalize the candidate in `out`, or else the forward and then the
/// backward segment. `unit` gets each vector and whether it is the candidate.
fn settle(
    mut out: ArrayViewMut1<f64>,
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
    unit: impl Fn(ArrayViewMut1<f64>, bool) -> bool,
) -> Result<(), SaddleError> {
    if unit(out.view_mut(), true) {
        return Ok(());
    }
    for side in [pos_diff_next, pos_diff_prev] {
        out.assign(&side);
        if unit(out.view_mut(), false) {
            return Ok(());
        }
    }
    Err(SaddleError::Invalid(
        "band image coincides with both neighbours; no tangent".into(),
    ))
}

/// Euclidean norm without overflow or underflow of the squares.
fn safe_norm(v: ArrayView1<f64>) -> f64 {
    match v.as_slice() {
        Some(s) => rgsafemath_core::blue_norm2(s),
        None => rgsafemath_core::blue_norm2(&v.to_vec()),
    }
}

/// Power of two for the largest absolute component.
///
/// A positive normal value below `2^1023` lands in `[1, 2)`.
/// The top binade lands in `[2, 4)`.
fn length_scale(next: ArrayView1<f64>, prev: ArrayView1<f64>) -> f64 {
    let largest = next
        .iter()
        .chain(prev.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    rgsafemath_core::equilibrate_pow2(largest)
}

/// Unit vector of one segment, scaled from that segment alone.
fn unit_segment(v: ArrayView1<f64>) -> Option<Array1<f64>> {
    let scale = rgsafemath_core::equilibrate_pow2(v.iter().fold(0.0, |m, x| m.max(x.abs())));
    let mut out = v.mapv(|x| x * scale);
    if unit_above(out.view_mut(), 0.0) {
        Some(out)
    } else {
        None
    }
}

/// Weighted sum of both segments, or `None` when that sum cancels.
///
/// Both weights are positive. They are divided by the larger one, and both
/// segments share one power of two.
fn positive_blend(
    next: ArrayView1<f64>,
    prev: ArrayView1<f64>,
    w_next: f64,
    w_prev: f64,
) -> Option<Array1<f64>> {
    let scale = length_scale(next, prev);
    let scaled_next = next.mapv(|x| x * scale);
    let scaled_prev = prev.mapv(|x| x * scale);
    let large = w_next.max(w_prev);
    let w_next = w_next / large;
    let w_prev = w_prev / large;
    let mut out = Array1::zeros(scaled_next.len());
    Pick::Mix {
        next: w_next,
        prev: w_prev,
    }
    .fill(scaled_next.view(), scaled_prev.view(), out.view_mut());
    let terms = w_next * safe_norm(scaled_next.view()) + w_prev * safe_norm(scaled_prev.view());
    let floor = rgsafemath_core::gamma(4) * terms;
    if unit_above(out.view_mut(), floor) {
        Some(out)
    } else {
        None
    }
}

/// Forward segment, then the backward segment, each on its own scale.
fn fallback_segments(
    next: ArrayView1<f64>,
    prev: ArrayView1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    if let Some(unit) = unit_segment(next) {
        return Ok(unit);
    }
    if let Some(unit) = unit_segment(prev) {
        return Ok(unit);
    }
    Err(SaddleError::Invalid(
        "band image coincides with both neighbours; no tangent".into(),
    ))
}

fn vanished_direction() -> SaddleError {
    SaddleError::Invalid("the chosen tangent direction vanished".into())
}

/// Segment choice after one halving of an overflowing energy gap.
fn finite_pick(energy: f64, energy_prev: f64, energy_next: f64) -> Pick {
    let chosen = Pick::of(TangentRule::Improved, energy, energy_prev, energy_next);
    if let Pick::Mix {
        next: w_next,
        prev: w_prev,
    } = chosen
        && !(w_next.is_finite() && w_prev.is_finite())
    {
        return Pick::of(
            TangentRule::Improved,
            0.5 * energy,
            0.5 * energy_prev,
            0.5 * energy_next,
        );
    }
    chosen
}

/// Scale `v` to unit length when its norm exceeds `floor`.
///
/// A subnormal sum is lifted before the division.
fn unit_above(mut v: ArrayViewMut1<f64>, floor: f64) -> bool {
    let norm = safe_norm(v.view());
    if norm > floor && norm.is_finite() {
        if norm.is_subnormal() {
            let largest = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            v *= rgsafemath_core::equilibrate_pow2(largest);
            v /= safe_norm(v.view());
        } else {
            v /= norm;
        }
        return true;
    }
    false
}

/// Plateau and a vanished direction for [`unit_tangent_scale_free_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum TangentFallback {
    /// Forward segment, then the backward segment.
    #[default]
    Forward,
    /// Secant `next + prev` when the three energies are equal.
    /// A vanished direction is an error.
    Secant,
}

/// Improved tangent of [`unit_tangent`] with [`TangentRule::Improved`].
///
/// [`unit_tangent`] treats every norm of `1e-10` or less as zero.
/// At an extremum that norm is an energy difference times a length.
/// This function has no such floor.
/// It is [`unit_tangent_scale_free_with`] with [`TangentFallback::Forward`].
///
/// `pos_diff_next` and `pos_diff_prev` are the forward and backward
/// segments. `energy`, `energy_prev` and `energy_next` are the energies
/// of the centre, the previous and the next image. The result is a unit
/// vector.
///
/// A strict rise uses the forward segment and a strict fall uses the
/// backward segment. That segment is scaled on its own.
/// Every other pattern weights both segments by the absolute energy gaps.
/// The segment toward the higher neighbour gets the larger gap, and both
/// weights are divided by that gap.
/// A weight of zero leaves the other segment on its own scale.
///
/// A blend of two positive weights scales both segments by one power of two.
/// When the ratio of the two segment lengths or of the two energy gaps
/// exceeds about `2^1000`, a term can lose precision or vanish.
/// A difference of two finite energies can overflow.
/// The blend is then chosen again from the three energies each halved once.
///
/// The weighted sum counts as cancelled when its norm is at most
/// [`rgsafemath_core::gamma`]`(4)` (about `4.4e-16`) times the sum of the
/// norms of the two weighted segments.
/// Three equal energies give zero weights.
/// The forward segment, then the backward segment, replaces a cancelled sum,
/// a zero plateau, or a zero segment on a slope.
/// Each of those segments is scaled on its own.
///
/// # Errors
///
/// [`SaddleError::Shape`] when the segments differ in length.
/// [`SaddleError::NonFinite`] when an energy or a component is NaN or
/// infinite. [`SaddleError::Invalid`] when both segments are zero.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::stencil::unit_tangent_scale_free;
///
/// // A maximum with energy gaps of 1e-20 and 2e-20.
/// let next = array![1e-12, 0.0];
/// let prev = array![0.0, 1e-12];
/// let t = unit_tangent_scale_free(next.view(), prev.view(), 0.0, -2e-20, -1e-20)?;
/// assert!((t[0] / t[1] - 2.0).abs() < 1e-12);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn unit_tangent_scale_free(
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
    energy: f64,
    energy_prev: f64,
    energy_next: f64,
) -> Result<Array1<f64>, SaddleError> {
    unit_tangent_scale_free_with(
        TangentFallback::Forward,
        pos_diff_next,
        pos_diff_prev,
        energy,
        energy_prev,
        energy_next,
    )
}

/// [`unit_tangent_scale_free`] with an explicit [`TangentFallback`].
///
/// [`TangentFallback::Secant`] uses `next + prev` when the three energies
/// are equal, and applies the same cancellation test as the blend.
/// A vanished direction is [`SaddleError::Invalid`] instead of a fallback.
///
/// # Errors
///
/// The same [`SaddleError::Shape`] and [`SaddleError::NonFinite`] cases as
/// [`unit_tangent_scale_free`]. [`TangentFallback::Forward`] returns
/// [`SaddleError::Invalid`] when both segments vanish.
/// [`TangentFallback::Secant`] also returns it when the chosen direction does.
pub fn unit_tangent_scale_free_with(
    fallback: TangentFallback,
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
    energy: f64,
    energy_prev: f64,
    energy_next: f64,
) -> Result<Array1<f64>, SaddleError> {
    if pos_diff_next.len() != pos_diff_prev.len() {
        return Err(SaddleError::Shape(format!(
            "tangent segments have lengths {} and {}",
            pos_diff_next.len(),
            pos_diff_prev.len()
        )));
    }
    if ![energy, energy_prev, energy_next]
        .iter()
        .all(|e| e.is_finite())
    {
        return Err(SaddleError::NonFinite("tangent energies"));
    }
    if !pos_diff_next
        .iter()
        .chain(pos_diff_prev.iter())
        .all(|x| x.is_finite())
    {
        return Err(SaddleError::NonFinite("tangent segments"));
    }
    match finite_pick(energy, energy_prev, energy_next) {
        Pick::Next => one_segment(fallback, pos_diff_next, pos_diff_next, pos_diff_prev),
        Pick::Prev => one_segment(fallback, pos_diff_prev, pos_diff_next, pos_diff_prev),
        Pick::Mix {
            next: w_next,
            prev: w_prev,
        } => {
            if !w_next.is_finite() || !w_prev.is_finite() {
                return when_vanished(fallback, pos_diff_next, pos_diff_prev);
            }
            if w_next == 0.0 && w_prev == 0.0 {
                return plateau(fallback, pos_diff_next, pos_diff_prev);
            }
            if w_next == 0.0 {
                return one_segment(fallback, pos_diff_prev, pos_diff_next, pos_diff_prev);
            }
            if w_prev == 0.0 {
                return one_segment(fallback, pos_diff_next, pos_diff_next, pos_diff_prev);
            }
            match positive_blend(pos_diff_next, pos_diff_prev, w_next, w_prev) {
                Some(tangent) => Ok(tangent),
                None => when_vanished(fallback, pos_diff_next, pos_diff_prev),
            }
        }
    }
}

/// One chosen segment on its own scale, or the vanished-direction rule.
fn one_segment(
    fallback: TangentFallback,
    segment: ArrayView1<f64>,
    next: ArrayView1<f64>,
    prev: ArrayView1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    if let Some(unit) = unit_segment(segment) {
        Ok(unit)
    } else {
        when_vanished(fallback, next, prev)
    }
}

/// Three equal energies: the forward segment, or the secant.
fn plateau(
    fallback: TangentFallback,
    next: ArrayView1<f64>,
    prev: ArrayView1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    match fallback {
        TangentFallback::Forward => fallback_segments(next, prev),
        TangentFallback::Secant => match positive_blend(next, prev, 1.0, 1.0) {
            Some(tangent) => Ok(tangent),
            None => Err(vanished_direction()),
        },
    }
}

fn when_vanished(
    fallback: TangentFallback,
    next: ArrayView1<f64>,
    prev: ArrayView1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    match fallback {
        TangentFallback::Forward => fallback_segments(next, prev),
        TangentFallback::Secant => Err(vanished_direction()),
    }
}

/// Parallel and full spring, the two pieces a projection consumes.
pub struct CouplingForces {
    /// Spring force projected along the unit tangent.
    pub parallel: Array1<f64>,
    /// Unprojected spring force.
    pub full: Array1<f64>,
}

/// Coupling along the tangent. `Rigid` contributes no spring force.
pub enum Coupling<'a> {
    /// Uniform elastic-band spring.
    Uniform {
        /// Spring constant, energy per length squared.
        k: f64,
    },
    /// Different spring constants on the forward and backward segments.
    Weighted {
        /// Spring constant of the forward segment.
        k_next: f64,
        /// Spring constant of the backward segment.
        k_prev: f64,
    },
    /// Onsager-Machlup spring with force-derived displacements.
    Onsager {
        /// Spring constant, energy per length squared.
        k: f64,
        /// Onsager-Machlup displacement at the next image.
        l_next: ArrayView1<'a, f64>,
        /// Onsager-Machlup displacement at the centre image.
        l_here: ArrayView1<'a, f64>,
    },
    /// No spring coupling.
    Rigid,
}

/// Spring forces at one interior image. The arithmetic is the eOn
/// `NEBSpringForce` spelling.
pub fn coupling_forces(
    coupling: &Coupling<'_>,
    tangent: ArrayView1<f64>,
    dist_next: f64,
    dist_prev: f64,
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
) -> CouplingForces {
    let mut parallel = Array1::zeros(tangent.len());
    let mut full = Array1::zeros(tangent.len());
    coupling_forces_into(
        coupling,
        tangent,
        dist_next,
        dist_prev,
        pos_diff_next,
        pos_diff_prev,
        parallel.view_mut(),
        full.view_mut(),
    );
    CouplingForces { parallel, full }
}

/// [`coupling_forces`] written into `parallel` and `full`. The
/// Onsager-Machlup arm uses `full` as scratch before zeroing it.
#[allow(clippy::too_many_arguments)]
pub fn coupling_forces_into(
    coupling: &Coupling<'_>,
    tangent: ArrayView1<f64>,
    dist_next: f64,
    dist_prev: f64,
    pos_diff_next: ArrayView1<f64>,
    pos_diff_prev: ArrayView1<f64>,
    mut parallel: ArrayViewMut1<f64>,
    mut full: ArrayViewMut1<f64>,
) {
    match coupling {
        Coupling::Uniform { k } => {
            let along = k * (dist_next - dist_prev);
            Zip::from(parallel)
                .and(tangent)
                .for_each(|s, &t| *s = t * along);
            Zip::from(full)
                .and(pos_diff_next)
                .and(pos_diff_prev)
                .for_each(|s, &n, &p| *s = (n - p) * *k);
        }
        Coupling::Weighted { k_next, k_prev } => {
            let along = k_next * dist_next - k_prev * dist_prev;
            Zip::from(parallel)
                .and(tangent)
                .for_each(|s, &t| *s = t * along);
            Zip::from(full)
                .and(pos_diff_next)
                .and(pos_diff_prev)
                .for_each(|s, &n, &p| *s = n * *k_next - p * *k_prev);
        }
        Coupling::Onsager { k, l_next, l_here } => {
            Zip::from(full.view_mut())
                .and(pos_diff_next)
                .and(pos_diff_prev)
                .and(l_next)
                .and(l_here)
                .for_each(|s, &n, &p, &ln, &lh| *s = (n - p + ln - lh) * *k);
            let par = full.dot(&tangent);
            Zip::from(parallel)
                .and(tangent)
                .for_each(|s, &t| *s = t * par);
            full.fill(0.0);
        }
        Coupling::Rigid => {
            parallel.fill(0.0);
            full.fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn le(values: &Array1<f64>) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn reflect_perp_and_ascend_match_the_historical_spelling() {
        let force = array![1.0, -4.0, 0.5, -0.0, 1e-20];
        let axis = array![1.0, 0.0, 0.0, 0.0, 0.0];
        let parallel = force.dot(&axis);
        let historical_reflect = &force - &(axis.to_owned() * (2.0 * parallel));
        let historical_perp = &force - (axis.to_owned() * parallel);
        let historical_ascend = axis.to_owned() * (-parallel);
        assert_eq!(
            le(&reflect(force.view(), axis.view())),
            le(&historical_reflect)
        );
        assert_eq!(le(&perp(force.view(), axis.view())), le(&historical_perp));
        assert_eq!(
            le(&ascend(force.view(), axis.view())),
            le(&historical_ascend)
        );
    }

    #[test]
    fn forward_curvature_is_the_half_separation_difference() {
        let x = array![0.0, 0.0];
        let g0 = array![1.0, -2.0];
        let gp = array![3.0, 0.0];
        let centre = Point {
            x: x.view(),
            e: 0.5,
            g: g0.view(),
        };
        let next_x = array![0.1, 0.0];
        let next = Point {
            x: next_x.view(),
            e: 0.6,
            g: gp.view(),
        };
        let triad = Triad {
            prev: None,
            centre,
            next: Some(next),
            metric: Euclidean,
        };
        let axis = array![1.0, 0.0];
        let half = 1e-3;
        let got = triad.curvature(axis.view(), half).unwrap();
        let action = (&gp - &g0) / half;
        assert_eq!(got.to_le_bytes(), action.dot(&axis).to_le_bytes());
    }
}
