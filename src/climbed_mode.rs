//! Which modes of the Hessian a saddle search climbs.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgmin::{RigidMode, RigidRequest, RigidWorkspace};

use crate::error::SaddleError;
use crate::nichols::Index1Config;

/// Largest part of a gradient along the motions of the whole system, over
/// the gradient, for which the energy does not change along them.
pub(crate) const FREE_MOTION: f64 = 1e-3;

/// The modes that the last step climbed.
///
/// Two modes with negative curvatures of about the same size take turns as
/// the lowest one. A search that always climbs the lowest then climbs each of
/// them in turn and goes back along the other.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClimbedModes {
    last: Option<Array2<f64>>,
}

impl ClimbedModes {
    pub(crate) fn forget(&mut self) {
        self.last = None;
    }

    /// The `order` columns of `modes` to climb, ascending.
    ///
    /// `values` ascend, and `own` holds the ascending columns that may be
    /// climbed. The first choice is the lowest of them. A later one is the
    /// modes with the largest part in the last choice, among the lowest
    /// `order` and all others with a negative curvature.
    pub(crate) fn choose(
        &mut self,
        values: &Array1<f64>,
        modes: ArrayView2<'_, f64>,
        own: &[usize],
        order: usize,
    ) -> Vec<usize> {
        let order = order.min(own.len());
        let mut chosen: Vec<usize> = match &self.last {
            Some(last) if last.nrows() == modes.nrows() => {
                let mut near: Vec<(f64, usize)> = own
                    .iter()
                    .enumerate()
                    .filter(|&(rank, &mode)| rank < order || values[mode] < 0.0)
                    .map(|(_, &mode)| {
                        let part = last.t().dot(&modes.column(mode));
                        (part.dot(&part), mode)
                    })
                    .collect();
                near.sort_by(|a, b| b.0.total_cmp(&a.0));
                near.iter().take(order).map(|&(_, mode)| mode).collect()
            }
            _ => own[..order].to_vec(),
        };
        chosen.sort_unstable();
        self.last = Some(Array2::from_shape_fn((modes.nrows(), order), |(row, k)| {
            modes[(row, chosen[k])]
        }));
        chosen
    }

    /// Put the `order` modes to climb into the first columns.
    ///
    /// The columns of `basis` span the space of `modes`. They turn with the
    /// geometry, so the modes are compared in the coordinates of its rows.
    pub(crate) fn lead(
        &mut self,
        values: &mut Array1<f64>,
        modes: &mut Array2<f64>,
        basis: Option<&Array2<f64>>,
        order: usize,
    ) {
        let own: Vec<usize> = (0..values.len().min(modes.ncols())).collect();
        let chosen = match basis {
            Some(basis) => self.choose(values, basis.dot(modes).view(), &own, order),
            None => self.choose(values, modes.view(), &own, order),
        };
        to_front(values, modes, &chosen);
    }
}

/// Swap the ascending columns `chosen` to the front.
pub(crate) fn to_front(values: &mut Array1<f64>, modes: &mut Array2<f64>, chosen: &[usize]) {
    for (front, &mode) in chosen.iter().enumerate() {
        values.swap(front, mode);
        for mut row in modes.rows_mut() {
            row.swap(front, mode);
        }
    }
}

/// The mode an index-1 search climbs, and the motions that it does not.
///
/// A turn of a free cluster has a curvature with the size of the force away
/// from a stationary point, and it can be the lowest one. The gradient has no
/// part along it, so a step that climbs it goes to a minimum along all else.
#[derive(Debug, Default)]
pub(crate) struct ClimbedMode {
    modes: ClimbedModes,
    rigid: RigidWorkspace,
}

impl ClimbedMode {
    /// Refuse settings that do not describe `masses.len() / 3` atoms.
    pub(crate) fn check(
        config: &Index1Config,
        masses: ArrayView1<'_, f64>,
    ) -> Result<(), SaddleError> {
        if config
            .frozen
            .as_ref()
            .is_some_and(|flags| flags.len() != masses.len())
        {
            return Err(SaddleError::Shape(
                "frozen needs one flag per coordinate".into(),
            ));
        }
        if config.rigid.is_some_and(|mode| mode != RigidMode::Off) && !are_atoms(masses) {
            return Err(SaddleError::Invalid(
                "rigid motions need three coordinates and one mass per atom".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn forget(&mut self) {
        self.modes.forget();
    }

    /// The column of `modes` to climb at `x`.
    ///
    /// `values` ascend, and the two are the eigenpairs of the mass-weighted
    /// Hessian. Of the modes, as many as there are rigid motions and frozen
    /// coordinates are set aside, those with the largest part in them.
    pub(crate) fn choose(
        &mut self,
        config: &Index1Config,
        x: ArrayView1<'_, f64>,
        gradient: ArrayView1<'_, f64>,
        masses: ArrayView1<'_, f64>,
        values: &Array1<f64>,
        modes: &Array2<f64>,
    ) -> Result<usize, SaddleError> {
        let dim = x.len();
        let rank = self.rigid_rank(config, x, gradient, masses)?;
        let basis = ArrayView2::from_shape((rank, dim), &self.rigid.basis()[..rank * dim])
            .map_err(|error| SaddleError::Shape(error.to_string()))?;
        let held: Vec<usize> = config.frozen.as_ref().map_or_else(Vec::new, |flags| {
            (0..dim).filter(|&k| flags[k] != 0).collect()
        });

        let mut own: Vec<usize> = (0..dim).collect();
        if rank + held.len() > 0 {
            let part = Array1::from_shape_fn(dim, |mode| {
                let mode = modes.column(mode);
                let rigid = basis.dot(&mode);
                rigid.dot(&rigid) + held.iter().map(|&k| mode[k] * mode[k]).sum::<f64>()
            });
            own.sort_by(|&a, &b| part[b].total_cmp(&part[a]));
            own.drain(..(rank + held.len()).min(dim));
            own.sort_unstable();
        }
        self.modes
            .choose(values, modes.view(), &own, 1)
            .first()
            .copied()
            .ok_or_else(|| {
                SaddleError::Invalid(
                    "no mode is left to climb beside the rigid motions and frozen coordinates"
                        .into(),
                )
            })
    }

    /// How many rows of the rigid basis are motions that are not climbed.
    fn rigid_rank(
        &mut self,
        config: &Index1Config,
        x: ArrayView1<'_, f64>,
        gradient: ArrayView1<'_, f64>,
        masses: ArrayView1<'_, f64>,
    ) -> Result<usize, SaddleError> {
        let candidates: &[RigidMode] = match &config.rigid {
            Some(RigidMode::Off) => &[],
            Some(mode) => std::slice::from_ref(mode),
            None if are_atoms(masses) => &[RigidMode::TranslationRotation, RigidMode::Translation],
            None => &[],
        };
        let held = config
            .frozen
            .as_ref()
            .map_or(0, |flags| flags.iter().filter(|&&flag| flag != 0).count());
        let root = masses.mapv(f64::sqrt);
        let weighted = (&x * &root).to_vec();
        let atoms = masses.slice(s![..;3]).to_vec();
        let force = &gradient / &root;
        let size = force.dot(&force).sqrt();
        for &mode in candidates {
            let request = RigidRequest {
                masses: Some(&atoms),
                mass_weighted_coords: true,
                frozen: config.frozen.as_deref(),
                ..RigidRequest::cartesian(&weighted, mode)
            };
            let mut rest = force.to_vec();
            self.rigid
                .project(&mut rest, &request)
                .map_err(|error| SaddleError::Invalid(format!("rigid motions: {error}")))?;
            let rank = self.rigid.rank();
            let along = &force - &Array1::from(rest);
            let free = along.dot(&along).sqrt() <= FREE_MOTION * size;
            if config.rigid.is_some() || (free && rank + held < x.len()) {
                return Ok(rank);
            }
        }
        Ok(0)
    }
}

fn are_atoms(masses: ArrayView1<'_, f64>) -> bool {
    masses.len().is_multiple_of(3)
        && masses
            .exact_chunks(3)
            .into_iter()
            .all(|m| m[0] == m[1] && m[0] == m[2])
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    /// Modes 0 and 1 have changed places since the last step.
    #[test]
    fn the_climbed_mode_stays_the_same_when_another_becomes_the_lowest() {
        let own = [0, 1, 2];
        let mut climbed = ClimbedModes::default();
        let modes = Array2::<f64>::eye(3);
        let first = climbed.choose(&array![-1.1, -1.0, 2.0], modes.view(), &own, 1);
        assert_eq!(first, [0]);

        let turned = array![[0.1, 0.99, 0.0], [0.99, -0.1, 0.0], [0.0, 0.0, 1.0]];
        let values = array![-1.1, -1.0, 2.0];
        assert_eq!(climbed.choose(&values, turned.view(), &own, 1), [1]);

        climbed.forget();
        assert_eq!(climbed.choose(&values, turned.view(), &own, 1), [0]);
    }

    #[test]
    fn a_mode_whose_curvature_turned_positive_gives_way_to_the_lowest() {
        let own = [0, 1];
        let mut climbed = ClimbedModes::default();
        let modes = Array2::<f64>::eye(2);
        climbed.choose(&array![-1.0, 1.0], modes.view(), &own, 1);
        let swapped = array![[0.0, 1.0], [1.0, 0.0]];
        let chosen = climbed.choose(&array![-1.0, 0.5], swapped.view(), &own, 1);
        assert_eq!(chosen, [0]);
    }

    #[test]
    fn a_higher_order_keeps_that_many_modes_and_skips_those_set_aside() {
        let own = [1, 2, 3];
        let mut climbed = ClimbedModes::default();
        let modes = Array2::<f64>::eye(4);
        let values = array![-4.0, -3.0, -2.0, -1.0];
        assert_eq!(climbed.choose(&values, modes.view(), &own, 2), [1, 2]);

        let mut turned = Array2::<f64>::zeros((4, 4));
        for (row, column) in [(0, 0), (1, 3), (2, 2), (3, 1)] {
            turned[(row, column)] = 1.0;
        }
        assert_eq!(climbed.choose(&values, turned.view(), &own, 2), [2, 3]);
    }

    #[test]
    fn chosen_modes_move_to_the_front_with_their_curvatures() {
        let mut values = array![-3.0, -2.0, -1.0, 4.0];
        let mut modes = Array2::<f64>::eye(4);
        to_front(&mut values, &mut modes, &[1, 2]);
        assert_eq!(values.slice(s![..2]), array![-2.0, -1.0]);
        for (column, row) in [(0, 1), (1, 2)] {
            assert_eq!(modes[(row, column)], 1.0);
        }
        for column in 0..4 {
            let row = modes.column(column).iter().position(|&v| v == 1.0).unwrap();
            assert_eq!(values[column], [-3.0, -2.0, -1.0, 4.0][row]);
        }
    }
}
