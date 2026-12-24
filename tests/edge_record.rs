//! The record of one edge: a saddle, the minima that its reaction path
//! reaches, the barriers, and the evaluations of each stage.
//!
//! The references are closed forms or stationary points that Newton's
//! method finds in this file. An energy is compared within `energy_error`,
//! which follows from the gradient and the smallest curvature at the point.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, array, s};
use rgmin::{
    Control, LowestCurvature, Method, NegativeSpectrum, PathSettings, SolverIdentity,
    StationaryPoint, StopReason,
};
use rgsaddle::{
    ChargedEvaluations, ConnectConfig, EDGE_FORMAT, EdgeFailure, EdgeRecord, EdgeRequest,
    EdgeStage, EdgeStatus, EndRole, FiniteDifference, IrcConfig, IrcDirection, KnownMinimum,
    PointSurface, ReactionCoordinate, SaddleError, SaddleIndexCheck, default_same_minimum, edge,
    edge_with_quench, exact_eigh, structure_distance,
};

const ROOT2: f64 = std::f64::consts::SQRT_2;

/// Energy and gradient of a model.
type Model = fn(ArrayView1<f64>) -> (f64, Array1<f64>);

/// A model that counts its evaluations and fails those whose number is in
/// `failing`.
struct Surface {
    model: Model,
    calls: AtomicUsize,
    failing: Range<usize>,
}

impl Surface {
    fn new(model: Model) -> Self {
        Self::failing(model, 0..0)
    }

    fn failing(model: Model, failing: Range<usize>) -> Self {
        Self {
            model,
            calls: AtomicUsize::new(0),
            failing,
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl PointSurface for Surface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if self.failing.contains(&call) {
            return Err(SaddleError::Surface(format!("no density in call {call}")));
        }
        Ok((self.model)(x))
    }
}

/// Two atoms whose first coordinates have the scaled sum `u` and the scaled
/// difference `v`: `(u^2 - 1)^2 + (v^2 - 1/4)^2`, and the squares of the
/// other four coordinates.
///
/// Four minima of energy 0 lie at `u = ±1`, `v = ±1/2`. The saddles at
/// `u = 0`, `v = ±1/2` have energy 1, and `u = v = 0` is a maximum along
/// both.
fn coupled(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let (u, v) = ((x[0] + x[3]) / ROOT2, (x[0] - x[3]) / ROOT2);
    let (du, dv) = (4.0 * u * (u * u - 1.0), 4.0 * v * (v * v - 0.25));
    let mut energy = (u * u - 1.0).powi(2) + (v * v - 0.25).powi(2);
    let mut gradient = &x * 2.0;
    for k in [1, 2, 4, 5] {
        energy += x[k] * x[k];
    }
    gradient[0] = (du + dv) / ROOT2;
    gradient[3] = (du - dv) / ROOT2;
    (energy, gradient)
}

fn coupled_at(u: f64, v: f64) -> StationaryPoint {
    at(
        coupled,
        array![(u + v) / ROOT2, 0.0, 0.0, (u - v) / ROOT2, 0.0, 0.0],
    )
}

/// `(a^3 - 4 a)^2 + a / 2 + 2 b^2 + 2 c^2`: three wells along `a`, near -2, 0
/// and 2, each 1 above the one on its left.
fn three_wells(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let (a, b, c) = (x[0], x[1], x[2]);
    let w = a * a * a - 4.0 * a;
    (
        w * w + 0.5 * a + 2.0 * b * b + 2.0 * c * c,
        array![2.0 * w * (3.0 * a * a - 4.0) + 0.5, 4.0 * b, 4.0 * c],
    )
}

fn well(near: f64) -> StationaryPoint {
    at(
        three_wells,
        polished(three_wells, array![near, 0.0, 0.0], &[0, 1, 2]),
    )
}

/// A search between the two outer wells.
fn outer_wells() -> EdgeRequest {
    EdgeRequest::minima(well(-2.0), well(2.0), identity())
        .with_connect(ConnectConfig::optbench(2_000))
        .with_known(
            [-2.0, 0.0, 2.0]
                .into_iter()
                .zip([10, 20, 30])
                .map(|(near, index)| KnownMinimum::new(index, well(near)))
                .collect(),
        )
}

/// The descent from the saddle between the middle and the right well.
fn right_saddle() -> EdgeRequest {
    EdgeRequest::saddle(well(1.15))
}

/// Lennard-Jones atoms in units of the well depth and of the distance where
/// the pair energy is zero.
fn lennard_jones(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let mut energy = 0.0;
    let mut gradient = Array1::zeros(x.len());
    for i in (0..x.len()).step_by(3) {
        for j in (i + 3..x.len()).step_by(3) {
            let d = [0, 1, 2].map(|k| x[i + k] - x[j + k]);
            let r2: f64 = d.iter().map(|component| component * component).sum();
            let s6 = r2.powi(-3);
            energy += 4.0 * s6 * (s6 - 1.0);
            let slope = -24.0 * s6 * (2.0 * s6 - 1.0) / r2;
            for k in 0..3 {
                gradient[i + k] += slope * d[k];
                gradient[j + k] -= slope * d[k];
            }
        }
    }
    (energy, gradient)
}

#[allow(dead_code)]
mod slab {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/common/morse_slab.rs"
    ));

    pub fn energy(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        slab_energy(x)
    }

    pub fn over_hollow(column: usize) -> Array1<f64> {
        slab_unrelaxed(column)
    }
}

fn identity() -> SolverIdentity {
    SolverIdentity::new(
        Method::lbfgs(),
        PathSettings::from_control(Control::default()),
    )
}

fn at(model: Model, x: Array1<f64>) -> StationaryPoint {
    let (energy, gradient) = model(x.view());
    StationaryPoint::new(energy, x, gradient, StopReason::Converged, 1, identity()).unwrap()
}

/// Eigenvalues and eigenvectors of the central-difference Hessian over the
/// coordinates `free`.
fn spectrum(model: Model, x: &Array1<f64>, free: &[usize]) -> (Array1<f64>, Array2<f64>) {
    let h = 1e-5;
    let mut hessian = Array2::zeros((free.len(), free.len()));
    for (column, &k) in free.iter().enumerate() {
        let gradient = |shift: f64| {
            let mut moved = x.clone();
            moved[k] += shift;
            model(moved.view()).1
        };
        let (up, down) = (gradient(h), gradient(-h));
        for (row, &j) in free.iter().enumerate() {
            hessian[(row, column)] = (up[j] - down[j]) / (2.0 * h);
        }
    }
    exact_eigh(hessian.view()).unwrap()
}

/// Below this fraction of the largest curvature a direction has none: the
/// rigid motions of a free cluster.
const FLAT: f64 = 1e-6;

fn largest(values: &Array1<f64>) -> f64 {
    values
        .iter()
        .fold(0.0, |most: f64, value| most.max(value.abs()))
}

/// The stationary point next to `x`, by Newton's method until a step no
/// longer shrinks or is below the round-off of the point.
fn polished(model: Model, mut x: Array1<f64>, free: &[usize]) -> Array1<f64> {
    let mut last = f64::INFINITY;
    for _ in 0..100 {
        let gradient = model(x.view()).1;
        let (values, vectors) = spectrum(model, &x, free);
        let flat = FLAT * largest(&values);
        let mut step = Array1::<f64>::zeros(x.len());
        for (value, vector) in values.iter().zip(vectors.columns()) {
            if value.abs() > flat {
                let along: f64 = free.iter().zip(vector).map(|(&k, v)| gradient[k] * v).sum();
                for (&k, v) in free.iter().zip(vector) {
                    step[k] -= along / value * v;
                }
            }
        }
        let size = step.dot(&step).sqrt();
        if size >= last || size <= f64::EPSILON * x.dot(&x).sqrt() {
            return x;
        }
        x += &step;
        last = size;
    }
    panic!("Newton's method did not settle");
}

/// Largest error of the energy at `point` next to a stationary point.
///
/// At the distance `g / k` along an axis of curvature `k` the gradient is
/// `g` and the energy is off by `g^2 / (2 k)`. This is twice that for the
/// smallest curvature, since the curvature changes over the distance, and
/// 1e-12 of the energy for round-off.
fn energy_error(model: Model, point: &StationaryPoint, free: &[usize]) -> f64 {
    let (_, gradient) = model(point.point.view());
    let square: f64 = free.iter().map(|&k| gradient[k] * gradient[k]).sum();
    let (values, _) = spectrum(model, &point.point, free);
    let flat = FLAT * largest(&values);
    let softest = values
        .iter()
        .map(|value| value.abs())
        .filter(|value| *value > flat)
        .fold(f64::INFINITY, f64::min);
    square / softest + 1e-12 * point.value.abs().max(1.0)
}

/// Compare the saddle, both ends and both barriers of `record` with
/// references that are stationary to round-off.
fn check_energies(
    model: Model,
    record: &EdgeRecord,
    saddle: &StationaryPoint,
    ends: [&StationaryPoint; 2],
    free: &[usize],
) {
    let found = record.saddle.as_ref().unwrap();
    let top = energy_error(model, found, free);
    assert!(
        (found.value - saddle.value).abs() <= top,
        "saddle {found:?}"
    );
    for ((end, barrier), reference) in record.minima.iter().zip(record.barriers).zip(ends) {
        let end = end.as_ref().unwrap();
        let bottom = energy_error(model, end, free);
        assert!((end.value - reference.value).abs() <= bottom, "{end:?}");
        let barrier = barrier.unwrap();
        let height = saddle.value - reference.value;
        assert!(
            (barrier - height).abs() <= top + bottom,
            "barrier {barrier} for {height} within {top} + {bottom}"
        );
    }
}

/// The path runs from the reverse end through the saddle to the forward
/// end. Each energy is that of its point, and the arc length grows by the
/// length of the piece between two points in the metric of `masses`.
fn check_path(model: Model, record: &EdgeRecord, masses: Option<&Array1<f64>>) {
    let path = record.path.as_ref().unwrap();
    let saddle = record.saddle.as_ref().unwrap();
    let start = path.arc.iter().position(|&arc| arc == 0.0).unwrap();
    assert_eq!(path.points[start], saddle.point);
    for (k, (point, &energy)) in path.points.iter().zip(&path.energy).enumerate() {
        if k != start {
            assert_eq!(energy, model(point.view()).0, "point {k}");
        }
    }
    // A step takes at most `max_inner` trials, and each may raise the energy
    // by 1e-8.
    let rise = 1e-8 * IrcConfig::default().max_inner as f64;
    let falls = |upper: f64, lower: f64| lower <= upper + rise;
    assert!(path.energy[..=start].is_sorted_by(|left, right| falls(*right, *left)));
    assert!(path.energy[start..].is_sorted_by(|left, right| falls(*left, *right)));
    let longest = path
        .arc
        .iter()
        .fold(0.0, |most: f64, arc| most.max(arc.abs()));
    for k in 1..path.points.len() {
        let square: f64 = (&path.points[k] - &path.points[k - 1])
            .iter()
            .enumerate()
            .map(|(k, step)| masses.map_or(1.0, |masses| masses[k / 3]) * step * step)
            .sum();
        let (piece, grown) = (square.sqrt(), path.arc[k] - path.arc[k - 1]);
        assert!(piece > 0.0, "point {k} stands twice");
        assert!((grown - piece).abs() <= 1e-14 * longest, "{grown} {piece}");
    }
}

fn near(left: &StationaryPoint, right: &StationaryPoint) -> bool {
    left.point
        .iter()
        .zip(&right.point)
        .all(|(a, b)| (a - b).abs() < 0.1)
}

/// The path without masses leaves the saddle along `u` and stays at
/// `v = 1/2`. With a heavy first atom `x1` hardly moves, and along `x2`
/// alone, `u = w` and `v = 1/2 - w`, the energy
/// `(w^2 - 1)^2 + w^2 (w - 1)^2` has the slope `2 w (w - 1) (4 w + 1)`: it
/// falls from the saddle at `w = 0` to the minimum at `w = 1`, which is
/// `u = 1`, `v = -1/2`. On the other side it has a floor at `w = -1/4`, from
/// where the first atom rolls down to `u = -1`, `v = 1/2`. A heavy second
/// atom gives the image under `v -> -v` and `u -> -u`.
#[test]
fn the_masses_decide_which_minima_the_path_joins() {
    let minima = [(-1.0, -0.5), (-1.0, 0.5), (1.0, -0.5), (1.0, 0.5)];
    let saddle = coupled_at(0.0, 0.5);
    let known: Vec<_> = minima
        .iter()
        .enumerate()
        .map(|(index, &(u, v))| KnownMinimum::new(index, coupled_at(u, v)))
        .collect();
    let plain = EdgeRequest::saddle(saddle.clone()).with_known(known.clone());
    let heavy = |one, two| plain.clone().with_masses(array![one, two]);
    for (request, ends) in [
        (plain.clone(), [1, 3]),
        (heavy(12.0, 12.0), [1, 3]),
        (heavy(100.0, 1.0), [1, 2]),
        (heavy(1.0, 100.0), [0, 3]),
    ] {
        let surface = Surface::new(coupled);
        let record = edge(&surface, &request, near).unwrap();
        assert_eq!(record.status, EdgeStatus::Joined, "{:?}", request.masses);
        assert_eq!(record.ends, ends.map(|index| EndRole::Known { index }));
        assert_eq!(record.at_minimum, [true, true]);
        assert_eq!(record.evals.total(), surface.calls());
        let reference = ends.map(|index| &known[index].point);
        check_energies(coupled, &record, &saddle, reference, &[0, 1, 2, 3, 4, 5]);
        check_path(coupled, &record, request.masses.as_ref());
    }
}

#[test]
fn a_search_between_two_minima_ends_beside_its_saddle() {
    let surface = Surface::new(three_wells);
    let record = edge(&surface, &outer_wells(), default_same_minimum).unwrap();
    assert_eq!(record.format, EDGE_FORMAT);
    assert_eq!(record.status, EdgeStatus::Joined);
    let saddle = record.saddle.as_ref().unwrap();
    assert!(matches!(
        saddle.negative,
        NegativeSpectrum::Computed { count: 1, .. }
    ));
    assert!(matches!(
        saddle.lowest,
        LowestCurvature::Computed { eigenvalue, .. } if eigenvalue < 0.0
    ));
    // The search joins the middle well to one of the outer ones. The end
    // with the smaller `a` is the reverse one.
    let (top, wells, ends) = if saddle.point[0] > 0.0 {
        (1.15, [0.0, 2.0], [20, 30])
    } else {
        (-1.15, [-2.0, 0.0], [10, 20])
    };
    assert_eq!(record.ends, ends.map(|index| EndRole::Known { index }));
    let [left, right] = wells.map(well);
    check_energies(
        three_wells,
        &record,
        &well(top),
        [&left, &right],
        &[0, 1, 2],
    );
    check_path(three_wells, &record, None);
    let ChargedEvaluations {
        search,
        path,
        quench,
        ..
    } = record.evals;
    assert!(
        search > 0 && path > 0 && quench > 0,
        "{search} {path} {quench}"
    );
    assert_eq!(search + path + quench, surface.calls());
    assert!(record.failure.is_none());
}

#[test]
fn one_minimum_twice_is_a_duplicate_and_costs_nothing() {
    let surface = Surface::new(three_wells);
    let request = EdgeRequest::minima(well(0.0), well(0.0), identity());
    let record = edge(&surface, &request, default_same_minimum).unwrap();
    assert_eq!(record.status, EdgeStatus::Duplicate);
    assert_eq!(record.ends, [EndRole::SameBasin; 2]);
    assert!(record.saddle.is_none() && record.path.is_none());
    assert_eq!(record.barriers, [None, None]);

    let known = request.with_known(vec![KnownMinimum::new(7, well(0.0))]);
    let record = edge(&surface, &known, default_same_minimum).unwrap();
    assert_eq!(record.status, EdgeStatus::Duplicate);
    assert_eq!(record.ends, [EndRole::Known { index: 7 }; 2]);
    assert_eq!(record.evals, ChargedEvaluations::default());
    assert_eq!(surface.calls(), 0);
}

/// Four Lennard-Jones atoms cross the planar rhombus from a regular
/// tetrahedron to its mirror image.
#[test]
fn a_rhombus_joins_a_tetrahedron_and_its_mirror_image() {
    let free: Vec<usize> = (0..12).collect();
    let flat = array![
        0.56, 0.0, 0.0, -0.56, 0.0, 0.0, 0.0, 0.97, 0.0, 0.0, -0.97, 0.0
    ];
    let rhombus = at(lennard_jones, polished(lennard_jones, flat, &free));
    // The largest curvatures are near 500 in these units, a hundred times
    // those the default step of the Hessian action is made for.
    let check = SaddleIndexCheck::default()
        .with_difference(FiniteDifference::Central)
        .with_dr(1e-4);
    let request = EdgeRequest::saddle(rhombus.clone()).with_saddle_check(check);
    let record = edge(&Surface::new(lennard_jones), &request, default_same_minimum).unwrap();
    assert_eq!(record.status, EdgeStatus::Joined, "{:?}", record.failure);
    assert_eq!(record.ends, [EndRole::New; 2]);
    // Six pairs at the minimum of the pair energy.
    let side = 2.0_f64.powf(1.0 / 6.0);
    let tetrahedron = at(
        lennard_jones,
        array![
            0.5 * side,
            0.0,
            0.0,
            -0.5 * side,
            0.0,
            0.0,
            0.0,
            0.5 * side,
            side / ROOT2,
            0.0,
            -0.5 * side,
            side / ROOT2
        ],
    );
    assert!((tetrahedron.value + 6.0).abs() < 1e-14);
    check_energies(lennard_jones, &record, &rhombus, [&tetrahedron; 2], &free);
    check_path(lennard_jones, &record, None);

    // Back from the two minima of that record.
    let [Some(left), Some(right)] = record.minima.clone() else {
        panic!("a joined edge has two minima");
    };
    let surface = Surface::new(lennard_jones);
    let request = EdgeRequest::minima(left.clone(), right.clone(), identity())
        .with_connect(ConnectConfig::optbench(2_000))
        .with_saddle_check(check)
        .with_known(vec![
            KnownMinimum::new(0, left),
            KnownMinimum::new(1, right),
        ]);
    let back = edge(&surface, &request, default_same_minimum).unwrap();
    assert_eq!(back.status, EdgeStatus::Joined, "{:?}", back.failure);
    assert!(
        matches!(
            back.ends,
            [EndRole::Known { index: 0 }, EndRole::Known { index: 1 }]
                | [EndRole::Known { index: 1 }, EndRole::Known { index: 0 }]
        ),
        "{:?}",
        back.ends
    );
    assert_eq!(back.evals.total(), surface.calls());
    check_energies(lennard_jones, &back, &rhombus, [&tetrahedron; 2], &free);

    // To a caller for whom the four atoms are identical, both are one
    // minimum.
    let request = EdgeRequest::saddle(rhombus).with_saddle_check(check);
    let identical = |left: &StationaryPoint, right: &StationaryPoint| {
        structure_distance(left.point.view(), right.point.view(), true).unwrap() < 1e-3
    };
    let record = edge(&Surface::new(lennard_jones), &request, identical).unwrap();
    assert_eq!(record.status, EdgeStatus::Duplicate);
    assert_eq!(record.ends, [EndRole::SameBasin; 2]);
    assert!(record.path.is_some() && record.barriers[0].is_some());
}

/// An adatom hops between two hollow sites of a rigid periodic slab.
#[test]
fn an_adatom_crosses_the_bridge_of_a_rigid_slab() {
    let hollows = [1, 2].map(slab::over_hollow);
    let adatom = hollows[0].len() - 3;
    let free = [adatom, adatom + 1, adatom + 2];
    let between = 0.5 * (&hollows[0] + &hollows[1]);
    let [left, right, bridge] = [hollows[0].clone(), hollows[1].clone(), between]
        .map(|start| at(slab::energy, polished(slab::energy, start, &free)));
    let frozen: Vec<u8> = (0..adatom + 3).map(|k| u8::from(k < adatom)).collect();
    let request = EdgeRequest::saddle(bridge.clone())
        .with_frozen(frozen.clone())
        .with_pbc([true, true, false])
        .with_known(vec![
            KnownMinimum::new(0, left.clone()),
            KnownMinimum::new(1, right.clone()),
        ]);
    let one_site = |left: &StationaryPoint, right: &StationaryPoint| {
        free.iter()
            .all(|&k| (left.point[k] - right.point[k]).abs() < 0.1)
    };
    let surface = Surface::new(slab::energy);
    let record = edge(&surface, &request, one_site).unwrap();
    assert_eq!(record.status, EdgeStatus::Joined);
    assert_eq!(
        record.ends,
        [EndRole::Known { index: 0 }, EndRole::Known { index: 1 }]
    );
    assert_eq!(record.evals.total(), surface.calls());
    check_energies(slab::energy, &record, &bridge, [&left, &right], &free);
    check_path(slab::energy, &record, None);
    let held = bridge.point.slice(s![..adatom]);
    for point in &record.path.as_ref().unwrap().points {
        assert_eq!(point.slice(s![..adatom]), held);
    }
    for end in record.minima.iter().flatten() {
        assert_eq!(end.point.slice(s![..adatom]), held);
        assert_eq!(end.solver.path.frozen.as_ref(), Some(&frozen));
        assert_eq!(end.solver.path.pbc, [true, true, false]);
    }
}

#[test]
fn a_failed_stage_keeps_its_error_its_place_and_its_evaluations() {
    let request = outer_wells();
    let clean = edge(&Surface::new(three_wells), &request, default_same_minimum).unwrap();
    let searched = clean.evals.search;
    let followed = searched + clean.evals.path;
    let first_end = clean.minima[0].as_ref().unwrap().evals;
    // `last` is the number of the evaluation whose error the record keeps.
    let fail = |failing: Range<usize>, last: Option<usize>| {
        let surface = Surface::failing(three_wells, failing);
        let record = edge(&surface, &request, default_same_minimum).unwrap();
        assert_eq!(record.status, EdgeStatus::Failed);
        assert_eq!(record.evals.total(), surface.calls());
        let failure = record.failure.clone().unwrap();
        let call = last.unwrap_or(surface.calls());
        assert!(
            matches!(&failure.error, SaddleError::Surface(text)
                if *text == format!("no density in call {call}")),
            "{failure}"
        );
        (record, failure)
    };

    let (record, failure) = fail(5..6, Some(5));
    assert_eq!(failure.stage, EdgeStage::Search);
    assert_eq!((failure.direction, failure.step), (None, None));
    assert_eq!(record.evals, ChargedEvaluations::new(5, 0, 0));
    assert!(record.saddle.is_none() && record.path.is_none());
    assert_eq!(
        record.ends,
        [EndRole::Known { index: 10 }, EndRole::Known { index: 30 }]
    );

    let (record, failure) = fail(searched + 1..searched + 2, Some(searched + 1));
    assert_eq!(failure.stage, EdgeStage::Path);
    assert_eq!(
        (failure.direction, failure.step),
        (Some(IrcDirection::Reverse), Some(1))
    );
    assert_eq!(record.evals, ChargedEvaluations::new(searched, 1, 0));
    assert_eq!(record.saddle, clean.saddle);
    assert_eq!(record.path.unwrap().points.len(), 1);
    assert_eq!(record.ends, [EndRole::NotConverged; 2]);

    let (record, failure) = fail(followed..followed + 1, Some(followed));
    assert_eq!(failure.stage, EdgeStage::Path);
    assert_eq!(failure.direction, Some(IrcDirection::Forward));
    let path = record.path.unwrap();
    // A step that stayed where it was has no point.
    let moved = path.arc.iter().filter(|arc| **arc > 0.0).count();
    assert!(failure.step.is_some_and(|step| step > moved));
    assert_eq!(record.at_minimum, [true, false]);
    let whole = clean.path.as_ref().unwrap();
    assert_eq!(path.points[..], whole.points[..path.points.len()]);

    let (record, failure) = fail(followed + 1..usize::MAX, None);
    assert_eq!(failure.stage, EdgeStage::Quench);
    assert_eq!(
        (failure.direction, failure.step),
        (Some(IrcDirection::Reverse), None)
    );
    assert_eq!(record.path, clean.path);
    assert_eq!(record.at_minimum, [true, true]);
    assert_eq!(record.minima, [None, None]);

    let (record, failure) = fail(followed + first_end + 1..usize::MAX, None);
    assert_eq!(failure.stage, EdgeStage::Quench);
    assert_eq!(failure.direction, Some(IrcDirection::Forward));
    assert_eq!(record.minima[0], clean.minima[0]);
    assert_eq!(record.barriers, [clean.barriers[0], None]);
    assert_eq!(record.ends, [clean.ends[0], EndRole::NotConverged]);
}

/// One evaluation of a relaxation fails. The solver goes on with another
/// step, or it stops and the record keeps the error of the surface.
#[test]
fn a_relaxation_survives_a_failed_evaluation_or_reports_it() {
    // A short path leaves both ends far from their minima.
    let request = right_saddle().with_path_steps(2);
    let clean = edge(&Surface::new(three_wells), &request, default_same_minimum).unwrap();
    let all = clean.evals.total();
    let mut went_on = 0;
    for call in all - clean.evals.quench + 1..=all {
        let surface = Surface::failing(three_wells, call..call + 1);
        let record = edge(&surface, &request, default_same_minimum).unwrap();
        assert_eq!(record.evals.total(), surface.calls());
        let Some(failure) = record.failure else {
            assert_eq!(record.status, EdgeStatus::Joined);
            went_on += 1;
            continue;
        };
        assert_eq!(record.status, EdgeStatus::Failed);
        assert_eq!(failure.stage, EdgeStage::Quench);
        assert_eq!(
            failure.error.to_string(),
            format!("surface evaluation failed: no density in call {call}")
        );
    }
    assert!(
        went_on > 0,
        "no relaxation went on after a failed evaluation"
    );
}

#[test]
fn an_unresolved_spectrum_fails_the_search() {
    let check = SaddleIndexCheck::default()
        .with_residual_tol(1e-13)
        .with_max_actions(2);
    let request = EdgeRequest::saddle(coupled_at(0.0, 0.5)).with_saddle_check(check);
    let surface = Surface::new(coupled);
    let record = edge(&surface, &request, near).unwrap();
    assert_eq!(record.status, EdgeStatus::Failed);
    let failure = record.failure.unwrap();
    assert_eq!(failure.stage, EdgeStage::Search);
    assert!(matches!(failure.error, SaddleError::Solver(_)), "{failure}");
    assert!(record.saddle.is_some() && record.path.is_none());
    assert_eq!(record.evals.total(), surface.calls());
}

#[test]
fn a_point_that_is_no_saddle_of_first_order_has_no_path() {
    let every = |u, v| {
        edge(
            &Surface::new(coupled),
            &EdgeRequest::saddle(coupled_at(u, v)),
            near,
        )
    };
    for (u, v, expected) in [(0.0, 0.0, 2), (1.0, 0.5, 0)] {
        let record = every(u, v).unwrap();
        assert_eq!(record.status, EdgeStatus::Disconnected);
        assert!(matches!(
            record.saddle.unwrap().negative,
            NegativeSpectrum::Computed { count, .. } if count == expected
        ));
        assert!(record.path.is_none());
        assert_eq!(record.barriers, [None, None]);
        assert_eq!((record.evals.path, record.evals.quench), (0, 0));
    }

    // A search that stopped at its cap found no saddle.
    let mut stopped = coupled_at(0.0, 0.5);
    stopped.stop = StopReason::MaxIter;
    let surface = Surface::new(coupled);
    let record = edge(&surface, &EdgeRequest::saddle(stopped), near).unwrap();
    assert_eq!(record.status, EdgeStatus::Disconnected);
    assert_eq!(surface.calls(), 0);
}

/// `(x^3 / 3 - x y^2) + (x^2 + y^2)^2 / 4 + z^2 / 2`: at the origin the
/// gradient and the Hessian of the plane vanish, and three minima of energy
/// -1/12 lie at the distance 1 around it.
fn monkey(r: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let (x, y, z) = (r[0], r[1], r[2]);
    let plane = x * x + y * y;
    (
        x * x * x / 3.0 - x * y * y + plane * plane / 4.0 + z * z / 2.0,
        array![x * x - y * y + plane * x, (plane - 2.0 * x) * y, z],
    )
}

/// The cubic terms make the forward difference along a flat direction
/// negative. The point has no negative curvature, so no path leaves it.
#[test]
fn a_flat_point_with_cubic_terms_joins_nothing() {
    for seed in 0..16 {
        let request = EdgeRequest::saddle(at(monkey, Array1::zeros(3)))
            .with_saddle_check(SaddleIndexCheck::default().with_seed(seed));
        let surface = Surface::new(monkey);
        let record = edge(&surface, &request, near).unwrap();
        assert_eq!(record.status, EdgeStatus::Disconnected, "seed {seed}");
        assert!(matches!(
            record.saddle.unwrap().negative,
            NegativeSpectrum::Computed { count: 0, .. }
        ));
        assert!(record.path.is_none());
        assert_eq!(record.barriers, [None, None]);
        assert_eq!(record.evals.total(), surface.calls());
    }
}

/// A saddle that carries its mode and its count is not checked again.
#[test]
fn a_known_spectrum_is_used_as_it_is() {
    let mode = array![1.0, 0.0, 0.0, 1.0, 0.0, 0.0] / ROOT2;
    let saddle = coupled_at(0.0, 0.5)
        .with_lowest(-4.0, mode)
        .and_then(|saddle| saddle.with_negative_count(1, 1e-3))
        .unwrap();
    let surface = Surface::new(coupled);
    let record = edge(&surface, &EdgeRequest::saddle(saddle.clone()), near).unwrap();
    assert_eq!(record.status, EdgeStatus::Joined);
    assert_eq!(record.evals.search, 0);
    assert_eq!(record.saddle, Some(saddle));
}

#[test]
fn a_path_cut_short_says_so_and_the_relaxation_finishes() {
    let surface = Surface::new(three_wells);
    let request = right_saddle().with_path_steps(2);
    let record = edge(&surface, &request, default_same_minimum).unwrap();
    assert_eq!(record.at_minimum, [false, false]);
    assert_eq!(record.path.as_ref().unwrap().points.len(), 5);
    assert_eq!(record.status, EdgeStatus::Joined);
    let [left, right] = [0.0, 2.0].map(well);
    check_energies(
        three_wells,
        &record,
        &well(1.15),
        [&left, &right],
        &[0, 1, 2],
    );
}

#[test]
fn the_caller_decides_how_the_ends_relax() {
    // Steepest descent with the inverse of the largest curvature, 128 in
    // the outer wells, as the step.
    let method = SolverIdentity::new(
        Method::Steepest,
        PathSettings::from_control(Control::default().with_gtol(1e-9)),
    );
    let descend = |surface: &Surface, start: ArrayView1<f64>, cap: usize| {
        let mut x = start.to_owned();
        for call in 1..=cap {
            let (energy, gradient) = surface.eval(x.view())?;
            let done = gradient.dot(&gradient).sqrt() < 1e-9;
            if done || call == cap {
                let stop = if done {
                    StopReason::Converged
                } else {
                    StopReason::MaxIter
                };
                return StationaryPoint::new(energy, x, gradient, stop, call, method.clone())
                    .map_err(|error| SaddleError::Solver(error.to_string()));
            }
            x.scaled_add(-1.0 / 128.0, &gradient);
        }
        Err(SaddleError::Invalid("the cap needs one evaluation".into()))
    };

    let surface = Surface::new(three_wells);
    let mut starts = Vec::new();
    let record = edge_with_quench(
        &surface,
        &right_saddle(),
        default_same_minimum,
        |surface, start| {
            starts.push(start.to_owned());
            descend(surface, start, 500)
        },
    )
    .unwrap();
    assert_eq!(record.status, EdgeStatus::Joined);
    let points = &record.path.as_ref().unwrap().points;
    assert_eq!(
        starts,
        [points[0].clone(), points[points.len() - 1].clone()]
    );
    let charged: usize = record.minima.iter().flatten().map(|end| end.evals).sum();
    assert_eq!(record.evals.quench, charged);
    assert_eq!(record.evals.total(), surface.calls());
    for end in record.minima.iter().flatten() {
        assert_eq!(end.solver, method);
    }
    let [left, right] = [0.0, 2.0].map(well);
    check_energies(
        three_wells,
        &record,
        &well(1.15),
        [&left, &right],
        &[0, 1, 2],
    );

    let capped = edge_with_quench(
        &surface,
        &right_saddle(),
        default_same_minimum,
        |surface, start| descend(surface, start, 1),
    )
    .unwrap();
    assert_eq!(capped.status, EdgeStatus::Disconnected);
    assert_eq!(capped.ends, [EndRole::NotConverged; 2]);
    assert_eq!(capped.evals.quench, 2);
    assert!(capped.minima[0].is_some() && capped.barriers == [None, None]);

    let refused = edge_with_quench(
        &surface,
        &right_saddle(),
        default_same_minimum,
        |surface, start| descend(surface, start, 0),
    )
    .unwrap();
    let failure = refused.failure.unwrap();
    assert_eq!(
        (failure.stage, failure.direction),
        (EdgeStage::Quench, Some(IrcDirection::Reverse))
    );
    assert_eq!(
        failure.to_string(),
        "reverse relaxation: invalid parameter: the cap needs one evaluation"
    );
    assert_eq!(refused.evals.quench, 0);
}

#[test]
fn the_same_request_gives_the_same_record() {
    for (model, request) in [
        (three_wells as Model, outer_wells()),
        (
            coupled as Model,
            EdgeRequest::saddle(coupled_at(0.0, 0.5)).with_masses(array![100.0, 1.0]),
        ),
    ] {
        // The text of a number is the shortest one that reads back to it.
        let [first, second] = [(), ()].map(|()| {
            let record = edge(&Surface::new(model), &request, near).unwrap();
            format!("{record:?}")
        });
        assert_eq!(first, second);
    }
}

#[test]
fn a_request_that_does_not_fit_is_refused_before_the_first_evaluation() {
    let surface = Surface::new(coupled);
    let saddle = coupled_at(0.0, 0.5);
    let one = EdgeRequest::saddle(saddle.clone());
    let two = EdgeRequest::minima(coupled_at(-1.0, 0.5), coupled_at(1.0, 0.5), identity());
    for request in [
        one.clone().with_frozen(vec![0; 5]),
        one.clone().with_masses(array![1.0]),
        one.clone().with_irc(IrcConfig::default().with_dx(0.0)),
        one.clone()
            .with_known(vec![KnownMinimum::new(0, well(0.0))]),
        EdgeRequest::minima(well(0.0), saddle.clone(), identity()),
    ] {
        let error = edge(&surface, &request, near).unwrap_err();
        assert!(matches!(error, SaddleError::Shape(_)), "{error}");
    }
    let still = saddle.with_lowest(-4.0, array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    for request in [
        one.clone().with_masses(array![1.0, -1.0]),
        one.with_saddle_check(SaddleIndexCheck::default().with_block(0)),
        EdgeRequest::saddle(still.unwrap()).with_frozen(vec![1, 0, 0, 0, 0, 0]),
        two.clone().with_frozen(vec![1, 0, 0, 0, 0, 0]),
        two.clone().with_pbc([true, false, false]),
        two.with_connect(ConnectConfig::default().with_forcetol(0.0)),
    ] {
        let error = edge(&surface, &request, near).unwrap_err();
        assert!(matches!(error, SaddleError::Invalid(_)), "{error}");
    }
    assert_eq!(surface.calls(), 0);
}

#[test]
fn a_record_of_stages_the_caller_ran_forms_its_barriers_and_status() {
    let point = |value: f64, stop| {
        let (at, zero) = (array![value, 0.0, 0.0], Array1::zeros(3));
        StationaryPoint::new(value, at, zero, stop, 1, identity()).unwrap()
    };
    let saddle = |count| {
        point(1.5, StopReason::Converged)
            .with_negative_count(count, 1e-3)
            .unwrap()
    };
    let ends = [
        Some(point(0.25, StopReason::Converged)),
        Some(point(-1.0, StopReason::StepTolerance)),
    ];
    let half = [ends[0].clone(), None];
    let known = |index| EndRole::Known { index };
    let new = |saddle, minima: &[Option<StationaryPoint>; 2], roles| {
        EdgeRecord::new(
            saddle,
            minima.clone(),
            roles,
            ChargedEvaluations::new(3, 4, 5),
        )
    };
    let both = [Some(1.25), Some(2.5)];
    let mut stopped = saddle(1);
    stopped.stop = StopReason::MaxIter;
    for (top, minima, roles, status, barriers) in [
        (
            Some(saddle(1)),
            &ends,
            [known(3), EndRole::New],
            EdgeStatus::Joined,
            both,
        ),
        (
            Some(saddle(1)),
            &ends,
            [known(3), known(4)],
            EdgeStatus::Joined,
            both,
        ),
        (
            Some(saddle(1)),
            &ends,
            [known(3), known(3)],
            EdgeStatus::Duplicate,
            both,
        ),
        (
            Some(saddle(1)),
            &ends,
            [EndRole::SameBasin; 2],
            EdgeStatus::Duplicate,
            both,
        ),
        (
            Some(saddle(2)),
            &ends,
            [EndRole::New; 2],
            EdgeStatus::Disconnected,
            [None; 2],
        ),
        (
            Some(stopped),
            &ends,
            [EndRole::New; 2],
            EdgeStatus::Disconnected,
            [None; 2],
        ),
        (
            None,
            &ends,
            [EndRole::New; 2],
            EdgeStatus::Disconnected,
            [None; 2],
        ),
        (
            Some(saddle(1)),
            &half,
            [EndRole::New, EndRole::NotConverged],
            EdgeStatus::Disconnected,
            [Some(1.25), None],
        ),
    ] {
        let record = new(top, minima, roles).unwrap();
        assert_eq!((record.format, record.evals.total()), (EDGE_FORMAT, 12));
        assert_eq!(
            (record.status, record.barriers),
            (status, barriers),
            "{roles:?}"
        );
        assert!(record.path.is_none() && record.failure.is_none());
    }

    let capped = [ends[0].clone(), Some(point(-1.0, StopReason::MaxIter))];
    for (minima, roles) in [
        (&half, [EndRole::New; 2]),
        (&capped, [EndRole::New; 2]),
        (&ends, [EndRole::SameBasin, EndRole::New]),
    ] {
        let error = new(Some(saddle(1)), minima, roles).unwrap_err();
        assert!(matches!(error, SaddleError::Invalid(_)), "{error}");
    }
    let error = new(Some(coupled_at(0.0, 0.5)), &ends, [EndRole::New; 2]).unwrap_err();
    assert!(matches!(error, SaddleError::Shape(_)), "{error}");
    let deep = [Some(point(-1e308, StopReason::Converged)), None];
    let high = point(1e308, StopReason::Converged).with_negative_count(1, 1e-3);
    let error = new(
        Some(high.unwrap()),
        &deep,
        [EndRole::New, EndRole::NotConverged],
    )
    .unwrap_err();
    assert!(matches!(error, SaddleError::NonFinite(_)), "{error}");

    assert!(ReactionCoordinate::new(vec![Array1::zeros(3)], vec![1.5], vec![]).is_err());
    let path = ReactionCoordinate::new(vec![Array1::zeros(3)], vec![1.5], vec![0.0]).unwrap();
    let error = SaddleError::Surface("no density".into());
    let record = new(
        Some(saddle(1)),
        &half,
        [EndRole::New, EndRole::NotConverged],
    )
    .unwrap()
    .with_path(path.clone(), [true, false])
    .with_failure(EdgeFailure::path(IrcDirection::Forward, 3, error));
    assert_eq!(record.status, EdgeStatus::Failed);
    assert_eq!(
        (record.path, record.at_minimum),
        (Some(path), [true, false])
    );
    assert_eq!(
        record.failure.unwrap().to_string(),
        "forward path, step 3: surface evaluation failed: no density"
    );
}
