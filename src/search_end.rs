//! Whether the point where a saddle search stopped is a saddle.
//!
//! A search stops where the force is gone, and that is true at a minimum
//! too. Its own Hessian does not tell the two apart: a quasi-Newton model
//! can keep a negative curvature at a minimum and lose the one at a saddle.
//! The check here asks the surface. It measures the curvature along the
//! lowest mode of the model, and grows a Krylov space from there until a
//! negative curvature is larger than its own error, or until none is left
//! to find. At a saddle that is one or two forces as a rule.
//!
//! One negative curvature is enough to end the check, so [`SearchEnd::Saddle`]
//! stands for at least one of them and not for exactly one.
//! [`crate::saddle_index()`] counts them.
//!
//! The space, the turn that points it along a curvature in doubt, and the
//! bound on a mode that the space has missed are those of
//! [`mod@crate::saddle_index`].

use ndarray::{Array1, Array2, ArrayView1, s};

use crate::cell_log::CellState;
use crate::climbed_mode::FREE_MOTION;
use crate::eigensolve::faer_eigh;
use crate::error::SaddleError;
use crate::pes_internal::CELL_STEP;
use crate::saddle_index::{Krylov, MISSED_MODE, orthonormalize};
use crate::stats::Rng;

/// What is known of the point where a saddle search stands.
///
/// The list can grow, so a `match` needs a fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SearchEnd {
    /// The force is not gone yet.
    #[default]
    Searching,
    /// The force is gone, and the curvature along at least one direction is
    /// negative by more than its error. There may be more than one.
    Saddle,
    /// The force is gone and no curvature is negative: a minimum. The search
    /// does not count this as converged.
    NoSaddle,
    /// The force is gone, and the lowest curvature is no larger than the
    /// error of the force differences. The search counts this as converged.
    Unsettled,
    /// The force is gone, and the allowed force calls were used up before
    /// the curvature was known. The search counts this as converged.
    Unfinished,
    /// The force is gone and the check is off, or the search is for a
    /// minimum. The search counts this as converged.
    Unchecked,
}

impl SearchEnd {
    /// Whether the search has stopped, at a saddle or not.
    #[must_use]
    pub fn has_ended(self) -> bool {
        self != Self::Searching
    }
}

/// Controls of the check at the end of a saddle search.
///
/// Non-exhaustive: start from [`EndCheck::default`] and chain the `with_*`
/// setters.
///
/// ```
/// use rgsaddle::{EndCheck, Index1Config};
///
/// let short = Index1Config::default().with_end_check(EndCheck::default().with_max_calls(10));
/// assert_eq!(short.end_check.map(|check| check.max_calls), Some(10));
/// assert!(Index1Config::default().with_end_check(None).end_check.is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EndCheck {
    /// Most force calls that one check may take. At a saddle it takes one or
    /// two as a rule. At a minimum it takes more, since it has to rule out
    /// every direction.
    pub max_calls: usize,
    /// Displacement of the force differences, in the host's length unit.
    pub dr: f64,
}

with_setters!(EndCheck {
    with_max_calls => max_calls: val usize,
    with_dr => dr: val f64,
});

impl Default for EndCheck {
    fn default() -> Self {
        Self {
            max_calls: 100,
            dr: 1e-3,
        }
    }
}

impl EndCheck {
    pub(crate) fn validate(&self) -> Result<(), SaddleError> {
        if self.dr.is_finite() && self.dr > 0.0 {
            return Ok(());
        }
        Err(SaddleError::Invalid(
            "the displacement of the end check must be positive and finite".into(),
        ))
    }
}

/// A place on the way of a search.
#[derive(Clone)]
pub(crate) struct Place {
    pub(crate) energy: f64,
    pub(crate) x: Array1<f64>,
    pub(crate) cell: Option<CellState>,
    /// Gradient of the atoms, then of the free cell parameters.
    pub(crate) gradient: Array1<f64>,
}

/// The coordinates and the surface of a search that has stopped.
///
/// A displacement has one entry for each coordinate of the atoms and then
/// one for each free cell parameter.
pub(crate) trait Ground {
    /// Orthonormal columns: the displacements that the search can take from
    /// `place`.
    fn open(&self, place: &Place) -> Result<Array2<f64>, SaddleError>;

    /// Energy and gradient after `displacement` from the end point.
    fn go(&self, displacement: Array1<f64>) -> Result<Place, SaddleError>;

    /// The Hessian's image of `direction`, when the surface has one.
    fn action(&self, direction: ArrayView1<f64>) -> Result<Option<Array1<f64>>, SaddleError>;

    /// Evaluations of the surface so far.
    fn spent(&self) -> usize;
}

/// Motions of the whole system that are no direction to look along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Motions {
    Shifts,
    ShiftsAndTurns,
}

impl Place {
    /// Centre of the atoms.
    fn centre(&self) -> [f64; 3] {
        let atoms = self.x.len() as f64 / 3.0;
        std::array::from_fn(|axis| self.x.iter().skip(axis).step_by(3).sum::<f64>() / atoms)
    }

    /// How much the force that is left changes a curvature. Along a path that
    /// bends, such as a turn of some atoms, the second derivative of the
    /// energy has the force over the radius as a part. The largest radius that
    /// the atoms have in all is that about their centre.
    fn bend(&self) -> f64 {
        let n = self.x.len();
        if !n.is_multiple_of(3) {
            return 0.0;
        }
        let centre = self.centre();
        let square = |v: f64| v * v;
        let radius = self.x.iter().enumerate();
        let radius = radius.map(|(k, v)| square(v - centre[k % 3])).sum::<f64>();
        let force = self
            .gradient
            .iter()
            .take(n)
            .map(|&g| square(g))
            .sum::<f64>();
        if radius > 0.0 {
            (force / radius).sqrt()
        } else {
            0.0
        }
    }
}

impl Motions {
    fn count(self) -> usize {
        match self {
            Self::Shifts => 3,
            Self::ShiftsAndTurns => 6,
        }
    }

    /// Generators at `place`, orthonormal and one per row: first the entries
    /// of a displacement, then the change of the held cell entries.
    fn at(self, place: &Place) -> Result<Array2<f64>, SaddleError> {
        let (n, atoms) = (place.x.len(), place.x.len() / 3);
        let free = place.gradient.len();
        if !n.is_multiple_of(3) || atoms == 0 {
            return Ok(Array2::zeros((0, free)));
        }
        let held = if place.cell.is_some() { 9 } else { 0 };
        let centre = place.centre();
        let mut rows: Vec<Array1<f64>> = Vec::new();
        let mut longest = 0.0_f64;
        for k in 0..self.count() {
            let mut row = Array1::zeros(free + held);
            let axis = k % 3;
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            for atom in 0..atoms {
                if k < 3 {
                    row[3 * atom + axis] = 1.0;
                } else {
                    row[3 * atom + b] = centre[c] - place.x[3 * atom + c];
                    row[3 * atom + c] = place.x[3 * atom + b] - centre[b];
                }
            }
            if k >= 3
                && let Some(cell) = &place.cell
            {
                let (params, kept) = cell.turning(axis)?;
                row.slice_mut(s![n..free]).assign(&params);
                row.slice_mut(s![free..])
                    .assign(&Array1::from(kept.to_vec()));
            }
            // About the axis of a linear molecule nothing turns.
            let length = row.dot(&row).sqrt();
            longest = longest.max(length);
            if length > LINEAR * longest && orthonormalize(&mut row, &rows) {
                rows.push(row);
            }
        }
        Ok(Array2::from_shape_fn(
            (rows.len(), free + held),
            |(i, j)| rows[i][j],
        ))
    }

    /// Orthonormal columns, in the coordinates of the columns of `open`:
    /// what these motions have in that space. Held coordinates leave some of
    /// them out.
    fn within(self, place: &Place, open: &Array2<f64>) -> Result<Array2<f64>, SaddleError> {
        let all = self.at(place)?;
        if all.nrows() == 0 || open.ncols() == 0 {
            return Ok(Array2::zeros((open.ncols(), 0)));
        }
        let inside = all.slice(s![.., ..open.nrows()]).dot(open);
        let (parts, turns) = faer_eigh(&inside.dot(&inside.t()))?;
        let whole: Vec<usize> = (0..parts.len())
            .filter(|&k| parts[k] > 1.0 - 1e-10)
            .collect();
        let columns = inside.t().dot(&turns);
        Ok(Array2::from_shape_fn(
            (open.ncols(), whole.len()),
            |(i, j)| columns[(i, whole[j])],
        ))
    }

    /// Whether the energy does not change along these motions at `place`.
    fn are_free(self, place: &Place, open: &Array2<f64>) -> Result<bool, SaddleError> {
        let force = open.t().dot(&place.gradient);
        let along = self.within(place, open)?.t().dot(&force);
        Ok(along.dot(&along).sqrt() <= FREE_MOTION * force.dot(&force).sqrt())
    }
}

/// How a search tells the motions of the whole system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rigid {
    /// From the forces.
    Seen,
    /// As the host says.
    Told(Option<Motions>),
}

/// Spread about an axis, over the largest about any, below which the atoms
/// lie on it.
const LINEAR: f64 = 1e-4;

/// A residual this far below its Ritz value leaves no doubt that the value
/// belongs to a curvature of that sign.
const RESIDUAL: f64 = 0.1;

/// Seed of the vectors that look for a mode outside the grown space.
const SEED: u64 = 0x5add_1e00_0000_0002;

/// One direction measured on the surface.
struct Measured {
    image: Array1<f64>,
    /// Bound on the error of the curvature along the direction itself.
    error: f64,
    /// False while the error is of first order in the displacement.
    second_order: bool,
    /// The gradient ahead, for a central difference that follows.
    ahead: Option<Array1<f64>>,
}

/// Force differences about the end point.
struct Gauge<'a, G> {
    ground: &'a G,
    end: &'a Place,
    /// Orthonormal columns: every direction that counts.
    own: &'a Array2<f64>,
    dr: f64,
    /// Error of a difference of two rounded gradients, and what the force
    /// that is left adds.
    floor: f64,
}

impl<G: Ground> Gauge<'_, G> {
    fn checked(&self, gradient: Array1<f64>) -> Result<Array1<f64>, SaddleError> {
        if gradient.len() != self.end.gradient.len() {
            return Err(SaddleError::Shape(
                "the surface changed the number of coordinates".into(),
            ));
        }
        if !gradient.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("end check gradient"));
        }
        Ok(gradient)
    }

    /// A forward difference along `v`.
    ///
    /// It is off by `dr / 2` times the third derivative. The cubic through
    /// both energies and both slopes has no such error, so the distance
    /// between the two curvatures is that error, with the noise of the
    /// energies and the forces on top. Twice the distance is the bound.
    fn forward(&self, v: &Array1<f64>) -> Result<Measured, SaddleError> {
        let direction = self.own.dot(v);
        if let Some(image) = self.ground.action(direction.view())? {
            return Ok(Measured {
                image: self.own.t().dot(&self.checked(image)?),
                error: self.floor,
                second_order: true,
                ahead: None,
            });
        }
        let place = self.ground.go(&direction * self.dr)?;
        let ahead = self.checked(place.gradient)?;
        let (here, there) = (self.end.gradient.dot(&direction), ahead.dot(&direction));
        let plain = (there - here) / self.dr;
        let cubic =
            (6.0 * (place.energy - self.end.energy) / self.dr - 4.0 * here - 2.0 * there) / self.dr;
        let apart = (plain - cubic).abs();
        Ok(Measured {
            image: self.own.t().dot(&(&ahead - &self.end.gradient)) / self.dr,
            error: self.floor
                + if apart.is_finite() {
                    2.0 * apart
                } else {
                    f64::INFINITY
                },
            second_order: false,
            ahead: Some(ahead),
        })
    }

    /// A central difference along `v`. The bound is the distance between its
    /// two halves. It takes no energy, whose noise can be too large for it.
    fn central(
        &self,
        v: &Array1<f64>,
        ahead: Option<Array1<f64>>,
    ) -> Result<Measured, SaddleError> {
        let direction = self.own.dot(v);
        let side = |by: f64| self.checked(self.ground.go(&direction * by)?.gradient);
        let ahead = match ahead {
            Some(ahead) => ahead,
            None => side(self.dr)?,
        };
        let behind = side(-self.dr)?;
        let bend = &ahead + &behind - 2.0 * &self.end.gradient;
        Ok(Measured {
            image: self.own.t().dot(&(&ahead - &behind)) / (2.0 * self.dr),
            error: self.floor + (bend.dot(&direction) / self.dr).abs(),
            second_order: true,
            ahead: None,
        })
    }
}

/// Bound on the error of the Ritz value with the components `y`: that of each
/// direction, and half of what the measured operator lacks in symmetry.
fn ritz_error(space: &Krylov, errors: &[f64], y: ArrayView1<f64>) -> f64 {
    let mut bound = 0.0;
    for (i, error) in errors.iter().enumerate() {
        if y[i] != 0.0 {
            bound += y[i] * y[i] * error;
        }
        for j in 0..i {
            if space.second_order[i] == space.second_order[j] {
                let of_j = space.basis[i].dot(&space.images[j]);
                let of_i = space.basis[j].dot(&space.images[i]);
                bound += (y[i] * y[j] * (of_i - of_j)).abs();
            }
        }
    }
    bound
}

/// Look for a negative curvature at `end`.
///
/// `before` is a place where the search still had a force, `model` its
/// Hessian there. `spent` is what the surface has evaluated before the check,
/// and `cost` what one displacement takes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle_end<G: Ground>(
    check: &EndCheck,
    max_calls: usize,
    (spent, cost): (usize, usize),
    ground: &G,
    rigid: Rigid,
    end: &Place,
    before: Option<&Place>,
    model: Option<&Array2<f64>>,
) -> Result<SearchEnd, SaddleError> {
    let allowed = |calls: usize| ground.spent() - spent + calls <= max_calls.min(check.max_calls);
    let mut rng = Rng::new(SEED);
    let mut random =
        |size: usize| -> Array1<f64> { (0..size).map(|_| 2.0 * rng.uniform() - 1.0).collect() };

    let open = ground.open(end)?;
    let motions = match rigid {
        Rigid::Told(motions) => motions,
        Rigid::Seen => {
            let mut free = None;
            let mut seen = before.cloned();
            for motions in [Motions::ShiftsAndTurns, Motions::Shifts] {
                if motions.within(end, &open)?.ncols() == 0 {
                    continue;
                }
                // A search that starts where there is no force has to make
                // one to tell them.
                let place = match seen.take() {
                    Some(place) => place,
                    None => {
                        if !allowed(cost) {
                            return Ok(SearchEnd::Unfinished);
                        }
                        let mut v = random(open.ncols());
                        orthonormalize(&mut v, &[]);
                        ground.go(open.dot(&v) * check.dr)?
                    }
                };
                if motions.are_free(&place, &ground.open(&place)?)? {
                    free = Some(motions);
                    break;
                }
                seen = Some(place);
            }
            free
        }
    };
    let own = match motions {
        Some(motions) => {
            let out = motions.within(end, &open)?;
            let (_, rest) = faer_eigh(&(Array2::eye(open.ncols()) - out.dot(&out.t())))?;
            open.dot(&rest.slice(s![.., out.ncols()..]))
        }
        None => open,
    };
    let size = own.ncols();
    if size == 0 {
        return Ok(SearchEnd::NoSaddle);
    }
    let model = model.map_or_else(|| Array2::eye(size), |h| own.t().dot(h).dot(&own));
    let (values, modes) = faer_eigh(&model)?;
    let stiffest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let extent = end.x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // A cell gradient that takes more evaluations is a difference of energies.
    let of_cell = if cost > 1 {
        end.energy.abs() / CELL_STEP
    } else {
        0.0
    };
    let gauge = Gauge {
        ground,
        end,
        own: &own,
        dr: check.dr,
        floor: 4.0 * f64::EPSILON * (stiffest * (extent + check.dr) + of_cell) / check.dr
            + end.bend(),
    };
    let mut space = Krylov::default();
    let mut errors: Vec<f64> = Vec::new();
    let mut ahead = None;
    let mut starts: Vec<Array1<f64>> = Vec::new();
    let mut next = modes.column(0).to_owned();
    loop {
        // A direction inside the space gives way to one that is not.
        let mut found = orthonormalize(&mut next, &space.basis);
        for _ in 0..8 {
            if found || space.basis.len() >= size {
                break;
            }
            next = random(size);
            starts.push(next.clone());
            found = orthonormalize(&mut next, &space.basis);
        }
        if found {
            if !allowed(cost) {
                return Ok(SearchEnd::Unfinished);
            }
            let measured = gauge.forward(&next)?;
            space.push(next, (measured.image, measured.second_order));
            errors.push(measured.error);
            ahead = measured.ahead;
        }
        let full = !found || space.basis.len() >= size;
        next = loop {
            let (theta, y) = faer_eigh(&space.projected())?;
            let lowest = theta[0];
            let components = y.column(0);
            let error = ritz_error(&space, &errors, components);
            if lowest < -error {
                return Ok(SearchEnd::Saddle);
            }
            let mut vector = Array1::zeros(size);
            let mut residual = Array1::zeros(size);
            for (k, &part) in components.iter().enumerate() {
                vector.scaled_add(part, &space.basis[k]);
                residual.scaled_add(part, &space.images[k]);
            }
            residual.scaled_add(-lowest, &vector);
            let left = residual.dot(&residual).sqrt();
            let close = full || left <= RESIDUAL * lowest.abs() || left <= error;
            let open = lowest <= error;
            if open && (close || lowest < 0.0) && space.rough_weight(components) > f64::EPSILON {
                let single = space.basis.len() == 1;
                let known = ahead.take().filter(|_| single);
                if !allowed(if known.is_some() { cost } else { 2 * cost }) {
                    return Ok(SearchEnd::Unfinished);
                }
                let place = if single {
                    0
                } else {
                    let rough: Vec<usize> = space.rough().collect();
                    let whole = rough.iter().map(|&k| errors[k] * errors[k]).sum::<f64>();
                    for k in rough {
                        errors[k] = whole.sqrt();
                    }
                    space.turn(components)
                };
                let along = space.basis[place].clone();
                let measured = gauge.central(&along, known)?;
                (space.images[place], space.second_order[place]) = (measured.image, true);
                errors[place] = measured.error;
                continue;
            }
            let verdict = if open {
                SearchEnd::Unsettled
            } else {
                SearchEnd::NoSaddle
            };
            if full {
                return Ok(verdict);
            }
            if close {
                if starts.is_empty() {
                    let start = random(size);
                    starts.push(start.clone());
                    break start;
                }
                // A curvature below this one cannot be told from none.
                let (chance, unseen) =
                    space.chance_of_a_miss(&starts, (&theta, &y), -2.0 * error, &[]);
                if chance <= MISSED_MODE {
                    return Ok(verdict);
                }
                if let Some(direction) = unseen.into_iter().next() {
                    break direction;
                }
            }
            // The model Hessian turns the residual towards the lowest mode.
            let least = 1e-2 * stiffest;
            let mut parts = modes.t().dot(&residual);
            for (part, &value) in parts.iter_mut().zip(&values) {
                let gap = (value.abs() - lowest).abs().max(least);
                *part /= if gap > 0.0 { gap } else { 1.0 };
            }
            break modes.dot(&parts);
        };
    }
}
