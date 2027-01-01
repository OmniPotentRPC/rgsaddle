//! What a saddle search says about the point where its force is gone.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, array};
use rgsaddle::mic::Cell;
use rgsaddle::{
    CellChart, Constraints, EndCheck, Index1Config, Index1Session, Index1Status, NicholsMode,
    PointSurface, SaddleError, SearchEnd, SellaGeom, SellaSaddleConfig, SellaSaddleSession,
};

/// A surface given by its energy and gradient, with its evaluations counted.
struct Counted<F> {
    at: F,
    calls: AtomicUsize,
}

impl<F: Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Sync> Counted<F> {
    fn new(at: F) -> Self {
        Self {
            at,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl<F: Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Sync> PointSurface for Counted<F> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok((self.at)(x))
    }
}

/// Wells at `x = -1` and `x = 1` with a saddle between them.
fn wells(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let bump = x[0] * x[0] - 1.0;
    (
        bump * bump + x[1] * x[1],
        array![4.0 * x[0] * bump, 2.0 * x[1]],
    )
}

/// Three atoms in a row of two bonds of length one, whose angle is held
/// straight by `stiffness`, or bent by it when it is negative.
fn bent(stiffness: f64) -> impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Sync {
    move |x| {
        let bond = |i: usize| -> [f64; 3] { std::array::from_fn(|k| x[3 * i + k] - x[3 + k]) };
        let (a, b) = (bond(0), bond(2));
        let dot = |u: [f64; 3], v: [f64; 3]| (0..3).map(|k| u[k] * v[k]).sum::<f64>();
        let (la, lb) = (dot(a, a).sqrt(), dot(b, b).sqrt());
        let cos = dot(a, b) / (la * lb);
        let energy = 5.0 * ((la - 1.0).powi(2) + (lb - 1.0).powi(2)) + stiffness * (1.0 + cos);
        let mut gradient = Array1::zeros(9);
        for k in 0..3 {
            let first = 10.0 * (la - 1.0) * a[k] / la
                + stiffness * (b[k] / (la * lb) - cos * a[k] / (la * la));
            let last = 10.0 * (lb - 1.0) * b[k] / lb
                + stiffness * (a[k] / (la * lb) - cos * b[k] / (lb * lb));
            gradient[k] = first;
            gradient[6 + k] = last;
            gradient[3 + k] = -first - last;
        }
        (energy, gradient)
    }
}

/// Three atoms in a row along a direction that is no axis.
fn row() -> Array1<f64> {
    let axis = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
    Array1::from_shape_fn(9, |k| 0.3 + (k / 3) as f64 * axis[k % 3])
}

fn triangle() -> Array1<f64> {
    let height = 0.75_f64.sqrt();
    array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, height, 0.0]
}

/// Three bonds of length one.
fn bonds(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let (mut energy, mut gradient) = (0.0, Array1::zeros(9));
    for (i, j) in [(0, 1), (1, 2), (0, 2)] {
        let d: [f64; 3] = std::array::from_fn(|k| x[3 * i + k] - x[3 * j + k]);
        let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        energy += 2.0 * (r - 1.0).powi(2);
        for k in 0..3 {
            gradient[3 * i + k] += 4.0 * (r - 1.0) * d[k] / r;
            gradient[3 * j + k] -= 4.0 * (r - 1.0) * d[k] / r;
        }
    }
    (energy, gradient)
}

/// A search that stands where `hessian` has led it.
fn index1(config: Index1Config, x: Array1<f64>, diagonal: &[f64]) -> Index1Session {
    let hessian = Array2::from_diag(&Array1::from(diagonal.to_vec()));
    Index1Session::new(config, x, Some(hessian), None).unwrap()
}

#[test]
fn an_index1_search_does_not_converge_at_a_minimum_and_stays_there() {
    let surface = Counted::new(wells);
    // The model climbs along `y`, which goes up to nothing, so the search
    // ends in the well that it starts in.
    let mut session = index1(Index1Config::default(), array![1.05, 0.0], &[8.0, -1.0]);
    let report = session.run(&surface, 200).unwrap();
    assert!(report.max_force <= 1e-5);
    assert_eq!(report.status, Index1Status::Running);
    assert_eq!(session.end(), SearchEnd::NoSaddle);
    assert_eq!(session.evaluations(), surface.calls());

    let (stands, calls) = (session.position().to_owned(), surface.calls());
    assert!((stands[0] - 1.0).abs() < 1e-5);
    for _ in 0..3 {
        let again = session.step(&surface).unwrap();
        assert_eq!(again.status, Index1Status::Running);
        assert_eq!(again.iteration, report.iteration);
        assert_eq!(session.end(), SearchEnd::NoSaddle);
    }
    assert_eq!(session.position(), stands);
    assert_eq!(surface.calls(), calls);

    session.set_position(array![0.1, 0.1]).unwrap();
    assert_eq!(session.end(), SearchEnd::Searching);
    session
        .set_hessian(array![[-4.0, 0.0], [0.0, 2.0]])
        .unwrap();
    let report = session.run(&surface, 400).unwrap();
    assert_eq!(report.status, Index1Status::Converged);
    assert_eq!(session.end(), SearchEnd::Saddle);
    assert!(session.position()[0].abs() < 1e-5);
}

#[test]
fn a_saddle_costs_one_force_more_than_without_the_check() {
    let run = |config: Index1Config| {
        let surface = Counted::new(wells);
        let mut session = index1(config, array![0.2, 0.3], &[-4.0, 2.0]);
        let report = session.run(&surface, 200).unwrap();
        assert_eq!(report.status, Index1Status::Converged);
        (
            session.end(),
            surface.calls(),
            session.position().to_owned(),
        )
    };
    let (on, off) = (
        run(Index1Config::default()),
        run(Index1Config::default().with_end_check(None)),
    );
    assert_eq!((on.0, off.0), (SearchEnd::Saddle, SearchEnd::Unchecked));
    assert_eq!(on.1, off.1 + 1);
    assert_eq!(on.2, off.2);

    let surface = Counted::new(wells);
    let config = Index1Config::default().with_mode(NicholsMode::Minimize);
    let mut session = index1(config, array![1.1, 0.1], &[8.0, 2.0]);
    let report = session.run(&surface, 200).unwrap();
    assert_eq!(report.status, Index1Status::Converged);
    assert_eq!(session.end(), SearchEnd::Unchecked);
}

#[test]
fn a_check_that_runs_out_of_forces_says_so() {
    let surface = Counted::new(wells);
    let mut session = index1(Index1Config::default(), array![1.05, 0.0], &[8.0, -1.0]);
    let steps = session.run(&surface, 200).unwrap().iteration;

    for (limit, end) in [
        (steps, SearchEnd::Unfinished),
        (steps + 1, SearchEnd::Unfinished),
        (steps + 20, SearchEnd::NoSaddle),
    ] {
        let surface = Counted::new(wells);
        let mut session = index1(Index1Config::default(), array![1.05, 0.0], &[8.0, -1.0]);
        let report = session.run(&surface, limit).unwrap();
        assert_eq!(session.end(), end, "{limit} steps");
        assert!(surface.calls() <= limit + 1);
        let converged = report.status == Index1Status::Converged;
        assert_eq!(converged, end == SearchEnd::Unfinished);
    }

    let short = Index1Config::default().with_end_check(EndCheck::default().with_max_calls(1));
    let mut session = index1(short, array![1.05, 0.0], &[8.0, -1.0]);
    session.run(&surface, 200).unwrap();
    assert_eq!(session.end(), SearchEnd::Unfinished);
}

#[test]
fn a_curvature_within_its_error_stays_open() {
    // `x^3` has no curvature at zero, and the force differences are off by
    // six times the displacement.
    let surface = Counted::new(|x: ArrayView1<f64>| {
        (
            x[0].powi(3) + x[1] * x[1],
            array![3.0 * x[0] * x[0], 2.0 * x[1]],
        )
    });
    let mut session = index1(Index1Config::default(), array![0.0, 0.0], &[-1.0, 2.0]);
    let report = session.step(&surface).unwrap();
    assert_eq!(session.end(), SearchEnd::Unsettled);
    assert_eq!(report.status, Index1Status::Converged);
}

/// The model points along `y`, and the negative curvature is along `x`, to
/// which nothing on the way of the search couples.
#[test]
fn a_negative_curvature_hidden_by_symmetry_is_found() {
    let surface = Counted::new(wells);
    let mut session = index1(Index1Config::default(), array![0.0, 0.0], &[3.0, 1.0]);
    session.step(&surface).unwrap();
    assert_eq!(session.end(), SearchEnd::Saddle);
    assert!(surface.calls() <= 4);
}

#[test]
fn turns_and_shifts_are_no_directions_to_look_along() {
    // A linear molecule has five of them, and a bent one six.
    for (name, x, straight, end) in [
        ("straight minimum", row(), 1.0, SearchEnd::NoSaddle),
        ("straight saddle", row(), -1.0, SearchEnd::Saddle),
    ] {
        let surface = Counted::new(bent(straight));
        let mut session =
            Index1Session::new(Index1Config::default(), x.clone(), None, None).unwrap();
        session.step(&surface).unwrap();
        assert_eq!(session.end(), end, "{name}");
        assert!(surface.calls() <= 2 + 2 * 4, "{name}: {}", surface.calls());

        let mut session =
            SellaSaddleSession::new(SellaSaddleConfig::default(), x, Array1::ones(3)).unwrap();
        let report = session.step(&Counted::new(bent(straight))).unwrap();
        assert_eq!(session.end(), end, "{name}");
        assert_eq!(report.at_saddle, end == SearchEnd::Saddle, "{name}");
    }

    let config = Index1Config::default();
    let mut session = Index1Session::new(config, triangle(), None, None).unwrap();
    session.step(&Counted::new(bonds)).unwrap();
    assert_eq!(session.end(), SearchEnd::NoSaddle);
}

#[test]
fn held_atoms_are_no_directions_to_look_along() {
    // With one atom held the cluster still turns about it. With two it turns
    // about their axis.
    for held in 1..=3 {
        let frozen: Vec<u8> = (0..9).map(|k| u8::from(k < 3 * held)).collect();
        let config = Index1Config::default().with_frozen(frozen);
        let mut session = Index1Session::new(config, triangle(), None, None).unwrap();
        session.step(&Counted::new(bonds)).unwrap();
        assert_eq!(session.end(), SearchEnd::NoSaddle, "{held} held");

        let frozen: Vec<u8> = (0..9).map(|k| u8::from(k < 3 * held)).collect();
        let config = Index1Config::default().with_frozen(frozen);
        let mut session = Index1Session::new(config, row(), None, None).unwrap();
        session.step(&Counted::new(bent(-1.0))).unwrap();
        let end = if held < 3 {
            SearchEnd::Saddle
        } else {
            SearchEnd::NoSaddle
        };
        assert_eq!(session.end(), end, "{held} held");
    }
}

/// An atom that is bound to a place has no shift without a force.
#[test]
fn a_shift_against_an_outer_field_is_looked_at() {
    let field = |x: ArrayView1<f64>| {
        let (mut energy, mut gradient) = bonds(x);
        for atom in 0..3 {
            energy -= 0.05 * x[3 * atom + 2].powi(2);
            gradient[3 * atom + 2] -= 0.1 * x[3 * atom + 2];
        }
        (energy, gradient)
    };
    let mut session = Index1Session::new(Index1Config::default(), triangle(), None, None).unwrap();
    session.step(&Counted::new(field)).unwrap();
    assert_eq!(session.end(), SearchEnd::Saddle);
}

fn sella(
    pes: impl FnOnce(SellaSaddleConfig) -> Result<SellaSaddleSession, SaddleError>,
) -> SellaSaddleSession {
    pes(SellaSaddleConfig::default().with_force_tol(1e-4)).unwrap()
}

#[test]
fn a_sella_search_stays_where_it_has_ended() {
    let surface = Counted::new(bonds);
    let mut session = sella(|config| SellaSaddleSession::new(config, triangle(), Array1::ones(3)));
    let report = session.run(&surface, 200).unwrap();
    assert_eq!(session.end(), SearchEnd::NoSaddle);
    assert!(!report.at_saddle && report.max_force <= 1e-4);
    assert_eq!(session.evaluations(), surface.calls());

    let (stands, calls) = (session.position().to_owned(), surface.calls());
    let again = session.run(&surface, 200).unwrap();
    assert!(!again.at_saddle);
    assert_eq!(again.energy, report.energy);
    assert_eq!(session.position(), stands);
    assert_eq!(surface.calls(), calls);

    session.reset();
    assert_eq!(session.end(), SearchEnd::Searching);
    let mut session = sella(|config| {
        SellaSaddleSession::new(config.with_end_check(None), triangle(), Array1::ones(3))
    });
    assert!(session.step(&surface).unwrap().at_saddle);
    assert_eq!(session.end(), SearchEnd::Unchecked);
}

#[test]
fn a_held_bond_takes_its_direction_out() {
    // Without the third bond the angle is free, and the pull between the
    // ends of it bends the two bonds that stay.
    let mut chart = Constraints::new(3).unwrap();
    chart.fix_bond([0, 1], row().view(), None).unwrap();
    for (stiffness, end) in [(1.0, SearchEnd::NoSaddle), (-1.0, SearchEnd::Saddle)] {
        let chart = chart.clone();
        let mut session =
            sella(|config| SellaSaddleSession::with_chart(config, row(), Array1::ones(3), chart));
        session.step(&Counted::new(bent(stiffness))).unwrap();
        assert_eq!(session.end(), end);
    }
}

#[test]
fn internals_leave_turns_and_shifts_out() {
    let mut chart = Constraints::new(3).unwrap();
    for (i, j) in [(0, 1), (1, 2), (0, 2)] {
        chart.fix_bond([i, j], triangle().view(), None).unwrap();
    }
    let mut session = sella(|config| {
        SellaSaddleSession::on_internal(config, triangle(), Array1::ones(3), chart.clone())
    });
    let surface = Counted::new(bonds);
    assert!(!session.step(&surface).unwrap().at_saddle);
    assert_eq!(session.end(), SearchEnd::NoSaddle);
    assert!(surface.calls() <= 1 + 2 * 3);

    // The same triangle with two bonds that push from its shape.
    let pushed = |x: ArrayView1<f64>| {
        let (energy, gradient) = bonds(x);
        (-energy, -gradient)
    };
    let mut session =
        sella(|config| SellaSaddleSession::on_internal(config, triangle(), Array1::ones(3), chart));
    assert!(session.step(&Counted::new(pushed)).unwrap().at_saddle);
    assert_eq!(session.end(), SearchEnd::Saddle);
}

/// One atom per cell and its images, as a crystal of a Morse metal.
struct Crystal;

impl Crystal {
    fn energy(cell: &[f64; 9]) -> f64 {
        let mut energy = 0.0;
        for i in -3..=3_i32 {
            for j in -3..=3_i32 {
                for k in -3..=3_i32 {
                    if (i, j, k) == (0, 0, 0) {
                        continue;
                    }
                    let r = (0..3)
                        .map(|c| {
                            f64::from(i) * cell[c]
                                + f64::from(j) * cell[3 + c]
                                + f64::from(k) * cell[6 + c]
                        })
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt();
                    let y = (-4.0 * (r - 1.0)).exp();
                    energy += 0.5 * (y * y - 2.0 * y);
                }
            }
        }
        energy
    }

    /// `shape` at the size of its lowest energy.
    fn relaxed(shape: [f64; 9]) -> [f64; 9] {
        let at = |size: f64| Self::energy(&shape.map(|v| v * size));
        let (mut low, mut high) = (0.7, 1.4);
        for _ in 0..200 {
            let (a, b) = (low + (high - low) / 3.0, high - (high - low) / 3.0);
            if at(a) < at(b) {
                high = b;
            } else {
                low = a;
            }
        }
        shape.map(|v| v * low)
    }
}

impl PointSurface for Crystal {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((0.0, Array1::zeros(x.len())))
    }

    fn eval_in_cell(
        &self,
        x: ArrayView1<f64>,
        cell: &[f64; 9],
    ) -> Result<(f64, Array1<f64>), SaddleError> {
        Ok((Self::energy(cell), Array1::zeros(x.len())))
    }
}

#[test]
fn a_cell_turns_with_its_atoms() {
    let h = 0.5_f64.sqrt();
    let close_packed = [0.0, h, h, h, 0.0, h, h, h, 0.0];
    let simple = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for (shape, end) in [
        (close_packed, SearchEnd::NoSaddle),
        (simple, SearchEnd::Saddle),
    ] {
        let c = Crystal::relaxed(shape);
        let cell = || {
            let row = |i: usize| [c[i], c[i + 1], c[i + 2]];
            Cell::from_vectors(row(0), row(3), row(6), [0.0; 3]).unwrap()
        };
        // Every entry free, and a cell that keeps its first vector on `x`
        // and its second in the plane.
        let lower = [true, false, false, true, true, false, true, true, true];
        for mask in [[true; 9], lower] {
            let mut session = sella(|config| {
                SellaSaddleSession::on_cell(
                    config,
                    array![0.1, 0.2, 0.3],
                    array![1.0],
                    cell(),
                    mask,
                )
            });
            let report = session.step(&Crystal).unwrap();
            assert_eq!(session.end(), end, "{shape:?} {mask:?}");
            assert_eq!(report.at_saddle, end == SearchEnd::Saddle);
        }

        let mut chart = Constraints::new(1).unwrap();
        chart.set_lattice([[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]]);
        chart
            .fix_bond_image(
                [0, 0],
                [[0; 3], [1, 0, 0]],
                array![0.1, 0.2, 0.3].view(),
                None,
            )
            .unwrap();
        for kind in [CellChart::Entries, CellChart::LogDeform] {
            let (x, m) = (array![0.1, 0.2, 0.3], array![1.0]);
            let mut session = sella(|config| match kind {
                CellChart::LogDeform => SellaSaddleSession::on_cell_internal_log(
                    config,
                    x,
                    m,
                    chart.clone(),
                    cell(),
                    [true; 9],
                ),
                _ => SellaSaddleSession::on_cell_internal(
                    config,
                    x,
                    m,
                    chart.clone(),
                    cell(),
                    [true; 9],
                ),
            });
            session.step(&Crystal).unwrap();
            assert_eq!(session.end(), end, "{kind:?}");
        }
    }
}

#[test]
fn an_analytic_hessian_takes_no_force() {
    struct Wells(AtomicUsize);
    impl PointSurface for Wells {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(wells(x))
        }

        fn hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            Ok(Some(array![(12.0 * x[0] * x[0] - 4.0) * v[0], 2.0 * v[1]]))
        }
    }
    for (x, end) in [(0.0, SearchEnd::Saddle), (1.0, SearchEnd::NoSaddle)] {
        let surface = Wells(AtomicUsize::new(0));
        let mut session = index1(Index1Config::default(), array![x, 0.0], &[-1.0, 1.0]);
        session.step(&surface).unwrap();
        assert_eq!(session.end(), end);
        assert_eq!(session.evaluations(), 1);

        let geom = SellaGeom::cartesian(2);
        let (start, mass) = (array![x, 0.0, 0.0], array![1.0]);
        let flat = Counted::new(|x: ArrayView1<f64>| {
            let (energy, gradient) = wells(x);
            (
                energy + x[2] * x[2],
                array![gradient[0], gradient[1], 2.0 * x[2]],
            )
        });
        let mut session = sella(|config| SellaSaddleSession::on(config, start, mass, geom));
        session.step(&flat).unwrap();
        assert_eq!(session.end(), end);
    }
}

#[test]
fn a_check_without_a_displacement_is_refused() {
    for dr in [0.0, -1.0, f64::NAN] {
        let config = Index1Config::default().with_end_check(EndCheck::default().with_dr(dr));
        assert!(Index1Session::new(config, array![0.0, 0.0], None, None).is_err());
    }
}

#[test]
fn a_changed_check_looks_again() {
    let surface = Counted::new(wells);
    let mut session = index1(Index1Config::default(), array![1.0, 0.0], &[8.0, 2.0]);
    assert!(
        session
            .set_end_check(EndCheck::default().with_dr(0.0))
            .is_err()
    );
    for (check, end) in [
        (None, SearchEnd::Unchecked),
        (
            Some(EndCheck::default().with_max_calls(1)),
            SearchEnd::Unfinished,
        ),
        (Some(EndCheck::default()), SearchEnd::NoSaddle),
    ] {
        session.set_end_check(check).unwrap();
        assert_eq!(session.end(), SearchEnd::Searching);
        session.step(&surface).unwrap();
        assert_eq!(session.end(), end);
    }
}
