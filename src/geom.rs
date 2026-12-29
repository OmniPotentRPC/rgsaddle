//! Geometry a Sella session retracts on.
//!
//! Default is [`ManifoldKind::RigidQuotient`] (Sella Cartesian
//! `fix_translation` + `fix_rotation`). A host that already built a
//! [`Constraints`] chart passes that instead; the session then
//! projects / retracts / transports on `ker(J)`.

use ndarray::{Array1, Array2};
use rgmin::{Manifold, ManifoldKind};

use crate::constraints::Constraints;

/// Either a named rgmin packing or a live equality chart.
#[derive(Clone, Debug)]
pub enum SellaGeom {
    /// The Kind.
    Kind(ManifoldKind),
    /// The Chart.
    Chart(Constraints),
}

impl SellaGeom {
    /// Rigid quotient when the frame has at least three atoms.
    pub fn cartesian(n: usize) -> Self {
        if n >= 9 {
            Self::Kind(ManifoldKind::RigidQuotient)
        } else {
            Self::Kind(ManifoldKind::Euclidean)
        }
    }

    /// Independent coordinates for the Sella `delta0 * n_free` trust.
    pub fn n_free(&self, n: usize) -> usize {
        match self {
            Self::Kind(ManifoldKind::RigidQuotient) if n >= 9 => n.saturating_sub(6).max(1),
            Self::Kind(_) => n.max(1),
            Self::Chart(c) => n.saturating_sub(c.equalities().len()).max(1),
        }
    }

    /// Chart.
    pub fn chart(&self) -> Option<&Constraints> {
        match self {
            Self::Chart(c) => Some(c),
            Self::Kind(_) => None,
        }
    }

    /// Sella `Ufree`: orthonormal columns spanning the tangent.
    ///
    /// QN / P-RFO run in this chart (`U^T H U`, `U^T g`) and the
    /// increment maps back as `U s_free`.
    ///
    /// Each column starts from the Cartesian axis with the longest part
    /// outside the columns before it. With `r` directions left, the
    /// squares of those lengths add up to `r`, so the longest square is at
    /// least `r / n`. One below `1 / (2n)` therefore means that none is
    /// left, and no column is made of rounding.
    pub fn ufree(&self, x: &Array1<f64>) -> Array2<f64> {
        let n = x.len();
        let mut axes = Array2::zeros((n, n));
        for (i, mut row) in axes.rows_mut().into_iter().enumerate() {
            let mut e = Array1::zeros(n);
            e[i] = 1.0;
            row.assign(&self.project(x, &e));
        }
        let mut squares: Vec<f64> = axes.rows().into_iter().map(|v| v.dot(&v)).collect();
        let mut cols = Array2::zeros((n, n));
        let mut k = 0;
        while k < n {
            let mut longest = 0;
            for (i, square) in squares.iter().enumerate() {
                if *square > squares[longest] {
                    longest = i;
                }
            }
            if squares[longest] * 2.0 * (n as f64) < 1.0 {
                break;
            }
            let mut v = axes.row(longest).to_owned();
            for _ in 0..2 {
                for b in cols.rows().into_iter().take(k) {
                    let c = b.dot(&v);
                    v.scaled_add(-c, &b);
                }
            }
            v /= v.dot(&v).sqrt();
            for (square, part) in squares.iter_mut().zip(axes.dot(&v)) {
                *square -= part * part;
            }
            cols.row_mut(k).assign(&v);
            k += 1;
        }
        Array2::from_shape_fn((n, k), |(i, j)| cols[(j, i)])
    }
}

/// `y = U^T v`.
pub fn u_t_vec(u: &Array2<f64>, v: &Array1<f64>) -> Array1<f64> {
    let mut y = Array1::zeros(u.ncols());
    for j in 0..u.ncols() {
        let mut acc = 0.0;
        for i in 0..u.nrows() {
            acc += u[(i, j)] * v[i];
        }
        y[j] = acc;
    }
    y
}

/// `y = U x`.
pub fn u_vec(u: &Array2<f64>, x: &Array1<f64>) -> Array1<f64> {
    let mut y = Array1::zeros(u.nrows());
    for i in 0..u.nrows() {
        let mut acc = 0.0;
        for j in 0..u.ncols() {
            acc += u[(i, j)] * x[j];
        }
        y[i] = acc;
    }
    y
}

/// `U^T H U`.
pub fn u_t_h_u(u: &Array2<f64>, h: &ndarray::Array2<f64>) -> Array2<f64> {
    let n = u.nrows();
    let k = u.ncols();
    let mut hu = Array2::<f64>::zeros((n, k));
    for i in 0..n {
        for j in 0..k {
            let mut acc = 0.0;
            for t in 0..n {
                acc += h[(i, t)] * u[(t, j)];
            }
            hu[(i, j)] = acc;
        }
    }
    let mut out = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for t in 0..n {
                acc += u[(t, i)] * hu[(t, j)];
            }
            out[(i, j)] = acc;
        }
    }
    out
}

impl Manifold for SellaGeom {
    fn required_dim(&self, n: usize) -> Result<(), usize> {
        match self {
            Self::Kind(k) => k.required_dim(n),
            Self::Chart(c) => c.required_dim(n),
        }
    }

    fn project(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Kind(k) => k.project(x, v),
            Self::Chart(c) => c.project(x, v),
        }
    }

    fn egrad2rgrad(&self, x: &Array1<f64>, egrad: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Kind(k) => k.egrad2rgrad(x, egrad),
            Self::Chart(c) => c.egrad2rgrad(x, egrad),
        }
    }

    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Kind(k) => k.retract(x, v),
            Self::Chart(c) => c.retract(x, v),
        }
    }

    fn transport(&self, x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Kind(k) => k.transport(x_from, x_to, v),
            Self::Chart(c) => c.transport(x_from, x_to, v),
        }
    }
}

/// Sella `optimize.py` trust numbers (`delta0` lives on the session).
///
/// Non-exhaustive: start from [`TrustSchedule::minimum`] (also the
/// default) or [`TrustSchedule::saddle`] and chain the `with_*`
/// setters.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct TrustSchedule {
    /// Factor by which a good step grows the trust radius.
    pub sigma_inc: f64,
    /// Factor by which a poor step shrinks the trust radius.
    pub sigma_dec: f64,
    /// A ratio above this grows the trust radius.
    pub rho_inc: f64,
    /// A ratio below this shrinks the trust radius.
    pub rho_dec: f64,
    /// Smallest trust radius the schedule will use.
    pub delta_min: f64,
}

with_setters!(TrustSchedule {
    with_sigma_inc => sigma_inc: val f64,
    with_sigma_dec => sigma_dec: val f64,
    with_rho_inc => rho_inc: val f64,
    with_rho_dec => rho_dec: val f64,
    with_delta_min => delta_min: val f64,
});

impl Default for TrustSchedule {
    /// [`TrustSchedule::minimum`].
    fn default() -> Self {
        Self::minimum()
    }
}

impl TrustSchedule {
    /// `_default_kwargs['minimum']`.
    pub fn minimum() -> Self {
        Self {
            sigma_inc: 1.15,
            sigma_dec: 0.90,
            rho_inc: 1.035,
            rho_dec: 100.0,
            delta_min: 1e-4,
        }
    }

    /// `_default_kwargs['saddle']`.
    pub fn saddle() -> Self {
        Self {
            sigma_inc: 1.15,
            sigma_dec: 0.65,
            rho_inc: 1.035,
            rho_dec: 5.0,
            delta_min: 1e-4,
        }
    }
}

/// Sella `optimize.py` trust update.
pub fn update_trust(delta: f64, rho: f64, smag: f64, sch: &TrustSchedule) -> f64 {
    if rho < 1.0 / sch.rho_dec || rho > sch.rho_dec {
        (smag * sch.sigma_dec).max(sch.delta_min)
    } else if rho > 1.0 / sch.rho_inc && rho < sch.rho_inc {
        (sch.sigma_inc * smag).max(delta)
    } else {
        delta
    }
}

/// Trust radius after a predicted energy change and the change that occurred.
///
/// `predicted` and `actual` are energy changes in the host's energy unit.
/// `actual` is the trial energy minus the energy before the step.
/// `step_norm` is the length the schedule compares with the radius, in the
/// same length unit as `radius`. A prediction whose absolute value is below
/// `1e-14` leaves `radius` as it was: that is the branch the Sella sessions
/// take. Otherwise the ratio `actual / predicted` is [`update_trust`].
///
/// Nothing here evaluates a surface.
///
/// ```
/// use rgsaddle::{TrustSchedule, trust_update, update_trust};
/// let sch = TrustSchedule::minimum();
/// let radius = trust_update(0.2, -1.0, 0.0, 0.2, &sch);
/// assert_eq!(
///     radius.to_bits(),
///     update_trust(0.2, 0.0, 0.2, &sch).to_bits()
/// );
/// assert_eq!(
///     trust_update(0.2, 1e-16, 1.0, 0.2, &sch).to_bits(),
///     0.2_f64.to_bits()
/// );
/// ```
pub fn trust_update(
    radius: f64,
    predicted: f64,
    actual: f64,
    step_norm: f64,
    sch: &TrustSchedule,
) -> f64 {
    if predicted.abs() >= 1e-14 {
        update_trust(radius, actual / predicted, step_norm, sch)
    } else {
        radius
    }
}

/// Ratio and radius the Sella sessions store after one trial.
///
/// A finite prediction whose absolute value is below `1e-14` reports
/// ratio 1 and leaves `radius` unchanged. Otherwise the ratio is
/// `actual / predicted` and the radius is [`trust_update`] of the same
/// pair. A non-finite prediction reports ratio 0 and leaves `radius`
/// unchanged because the finiteness check returns before the ratio is
/// formed. The Sella steps refuse a non-finite prediction before they
/// call this function.
pub(crate) fn accepted_trust(
    radius: f64,
    predicted: f64,
    actual: f64,
    step_norm: f64,
    sch: &TrustSchedule,
) -> (f64, f64) {
    if !predicted.is_finite() {
        return (0.0, radius);
    }
    if predicted.abs() >= 1e-14 {
        (
            actual / predicted,
            trust_update(radius, predicted, actual, step_norm, sch),
        )
    } else {
        (1.0, radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Constraints;
    use crate::internal::pack_cart;
    use ndarray::Array1;
    use rgmin::vecops::nrm2;

    #[test]
    fn cartesian_picks_the_quotient_at_three_atoms() {
        match SellaGeom::cartesian(9) {
            SellaGeom::Kind(ManifoldKind::RigidQuotient) => {}
            other => panic!("expected RigidQuotient, got {other:?}"),
        }
        match SellaGeom::cartesian(6) {
            SellaGeom::Kind(ManifoldKind::Euclidean) => {}
            other => panic!("expected Euclidean, got {other:?}"),
        }
        assert_eq!(SellaGeom::cartesian(9).n_free(9), 3);
        assert_eq!(SellaGeom::cartesian(6).n_free(6), 6);
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let u = SellaGeom::cartesian(9).ufree(&x);
        assert_eq!(u.ncols(), 3, "RigidQuotient Ufree is 3N-6");
    }

    #[test]
    fn chart_n_free_drops_the_equalities() {
        let x = pack_cart(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]);
        let mut cons = Constraints::new(3).unwrap();
        cons.fix_com(x.view()).unwrap();
        let geom = SellaGeom::Chart(cons);
        assert_eq!(geom.n_free(9), 6);
        let shift = Array1::from_elem(9, 0.1);
        let v = geom.project(&x, &shift);
        assert!(nrm2(v.view()) < 1e-12, "COM chart must kill a translation");
        let u = geom.ufree(&x);
        assert_eq!(u.ncols(), 6);
        // A translation is orthogonal to every free column.
        let t = Array1::from_elem(9, 1.0);
        let t = geom.project(&x, &t);
        assert!(nrm2(t.view()) < 1e-12);
    }

    #[test]
    fn update_trust_matches_sella_schedule() {
        let sch = TrustSchedule::minimum();
        let shrunk = update_trust(0.2, 0.0, 0.2, &sch);
        assert!((shrunk - 0.2 * sch.sigma_dec).abs() < 1e-14);
        let grown = update_trust(0.2, 1.0, 0.2, &sch);
        assert!((grown - sch.sigma_inc * 0.2).abs() < 1e-14);
    }

    #[test]
    fn trust_update_matches_the_ratio_the_sessions_use() {
        let sch = TrustSchedule::saddle();
        let predicted = -0.4;
        let actual = -0.05;
        let rho = actual / predicted;
        let via_ratio = update_trust(0.2, rho, 0.2, &sch);
        let via_change = trust_update(0.2, predicted, actual, 0.2, &sch);
        assert_eq!(via_change.to_bits(), via_ratio.to_bits());
        assert_eq!(
            trust_update(0.2, 1e-15, 3.0, 0.2, &sch).to_bits(),
            0.2_f64.to_bits()
        );
    }

    #[test]
    fn accepted_trust_keeps_a_non_finite_prediction_off_ratio_one() {
        let sch = TrustSchedule::saddle();
        for predicted in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (rho, radius) = accepted_trust(0.4, predicted, 1.0, 0.2, &sch);
            assert_eq!(rho.to_bits(), 0.0_f64.to_bits());
            assert_eq!(radius.to_bits(), 0.4_f64.to_bits());
        }
    }

    /// `atoms` turned by `angle` about an axis off every coordinate axis.
    fn turned(atoms: &[[f64; 3]], angle: f64) -> Array1<f64> {
        let u = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
        let (sin, cos) = angle.sin_cos();
        atoms
            .iter()
            .flat_map(|p| {
                let along = u[0] * p[0] + u[1] * p[1] + u[2] * p[2];
                std::array::from_fn::<f64, 3, _>(|k| {
                    let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                    p[k] * cos + (u[a] * p[b] - u[b] * p[a]) * sin + u[k] * along * (1.0 - cos)
                })
            })
            .collect()
    }

    /// Shifts along the axes and turns about them, each of unit length.
    /// A turn that moves no atom is left out.
    fn shifts_and_turns(x: &Array1<f64>) -> Vec<Array1<f64>> {
        let atoms = x.len() / 3;
        let mut out = Vec::new();
        for axis in 0..3 {
            let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut shift = Array1::zeros(x.len());
            let mut turn = Array1::zeros(x.len());
            for i in 0..atoms {
                shift[3 * i + axis] = 1.0;
                turn[3 * i + b] = x[3 * i + a];
                turn[3 * i + a] = -x[3 * i + b];
            }
            for motion in [shift, turn] {
                let length = nrm2(motion.view());
                if length > 1e-3 {
                    out.push(motion / length);
                }
            }
        }
        out
    }

    #[test]
    fn ufree_of_a_slightly_turned_molecule_has_no_shift_or_turn() {
        let s = 1.3 / 3.0_f64.sqrt();
        let straight = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.3]];
        let tetrahedron = vec![[0.0; 3], [s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]];
        let octahedron = vec![
            [0.0; 3],
            [1.4, 0.0, 0.0],
            [-1.4, 0.0, 0.0],
            [0.0, 1.4, 0.0],
            [0.0, -1.4, 0.0],
            [0.0, 0.0, 1.4],
            [0.0, 0.0, -1.4],
        ];
        for (atoms, rigid) in [(straight, 5), (tetrahedron, 6), (octahedron, 6)] {
            let n = 3 * atoms.len();
            let angles = (0..=56).map(|i| 10.0_f64.powf(-16.0 + 0.25 * f64::from(i)));
            for angle in std::iter::once(0.0).chain(angles) {
                let x = turned(&atoms, angle);
                let u = SellaGeom::cartesian(n).ufree(&x);
                assert_eq!(u.ncols(), n - rigid, "{n} coordinates, turn {angle:e}");
                let gram = u.t().dot(&u) - Array2::<f64>::eye(u.ncols());
                assert!(gram.iter().all(|v| v.abs() < 1e-13), "turn {angle:e}");
                for motion in shifts_and_turns(&x) {
                    let overlap = nrm2(u.t().dot(&motion).view());
                    assert!(overlap < 1e-12, "turn {angle:e}: overlap {overlap:e}");
                }
            }
        }
    }
}
