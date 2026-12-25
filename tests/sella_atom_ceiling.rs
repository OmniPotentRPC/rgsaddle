//! `SellaSaddleConfig::small_system_atom_ceiling` on a Cartesian saddle
//! whose unstable coordinate starts far from the saddle, so the first
//! partitioned rational function optimization step wants to move one
//! atom a long way.

use ndarray::{Array1, ArrayView1};
use rgsaddle::{
    Constraints, PointSurface, SaddleError, SellaMinConfig, SellaMinSession, SellaSaddleConfig,
    SellaSaddleSession,
};

/// `E = -x_0^2 / 2 + sum_{i > 0} x_i^2 / 2`, one unstable coordinate.
struct Spread;

impl PointSurface for Spread {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let mut energy = -0.5 * x[0] * x[0];
        let mut gradient = x.to_owned();
        gradient[0] = -x[0];
        for i in 1..x.len() {
            energy += 0.5 * x[i] * x[i];
        }
        Ok((energy, gradient))
    }
}

/// Atoms on a line along y, the first pushed 1.5 along x.
fn start(n_atoms: usize) -> Array1<f64> {
    let mut x = Array1::zeros(3 * n_atoms);
    for atom in 0..n_atoms {
        x[3 * atom + 1] = atom as f64;
    }
    x[0] = 1.5;
    x
}

fn largest_atom_move(before: &Array1<f64>, after: ArrayView1<f64>) -> f64 {
    let step = &after.to_owned() - before;
    step.exact_chunks(3)
        .into_iter()
        .map(|d| d.dot(&d).sqrt())
        .fold(0.0, f64::max)
}

struct Walk {
    moves: Vec<f64>,
    ceilings: Vec<f64>,
    at_saddle: bool,
    bits: Vec<u64>,
}

fn walk(config: SellaSaddleConfig, n_atoms: usize, ceiling: Option<bool>, steps: usize) -> Walk {
    let mut session =
        SellaSaddleSession::new(config, start(n_atoms), Array1::ones(n_atoms)).unwrap();
    if let Some(on) = ceiling {
        session.set_small_system_atom_ceiling(on);
    }
    let mut moves = Vec::new();
    let mut ceilings = Vec::new();
    let mut at_saddle = false;
    for _ in 0..steps {
        let before = session.position().to_owned();
        let report = session.step(&Spread).unwrap();
        moves.push(largest_atom_move(&before, session.position()));
        ceilings.push(report.delta);
        at_saddle = report.at_saddle;
        if at_saddle {
            break;
        }
    }
    let bits = session.position().iter().map(|v| v.to_bits()).collect();
    Walk {
        moves,
        ceilings,
        at_saddle,
        bits,
    }
}

const TOL: f64 = 1e-6;

#[test]
fn small_search_keeps_every_atom_move_under_the_ceiling_from_the_first_step() {
    // Four atoms leave six free coordinates, a Euclidean radius of 0.6.
    let off = walk(SellaSaddleConfig::default(), 4, Some(false), 1);
    assert!(
        off.moves[0] > 0.2,
        "without the ceiling the first step moved one atom {}",
        off.moves[0]
    );
    let on = walk(SellaSaddleConfig::default(), 4, Some(true), 8);
    assert!(
        on.moves[0] <= 0.1 * (1.0 + TOL),
        "the first step moved one atom {}",
        on.moves[0]
    );
    for k in 1..on.moves.len() {
        assert!(
            on.moves[k] <= on.ceilings[k - 1] * (1.0 + TOL),
            "step {k} moved one atom {} past the ceiling {}",
            on.moves[k],
            on.ceilings[k - 1]
        );
    }
}

#[test]
fn ceiling_is_never_looser_than_the_starting_euclidean_radius() {
    // delta 0.01 on six free coordinates is a radius of 0.06, under 0.1.
    let config = SellaSaddleConfig::default().with_delta(0.01);
    let on = walk(config, 4, Some(true), 8);
    for (k, largest) in on.moves.iter().enumerate() {
        assert!(
            *largest <= 0.06 * (1.0 + TOL),
            "step {k} moved one atom {largest}, past the starting radius 0.06"
        );
    }
}

#[test]
fn small_search_with_the_ceiling_reaches_the_saddle() {
    let on = walk(SellaSaddleConfig::default(), 4, Some(true), 200);
    assert!(
        on.at_saddle,
        "no saddle after {} steps, last ceiling {}",
        on.moves.len(),
        on.ceilings.last().unwrap()
    );
}

#[test]
fn larger_search_is_the_same_with_the_ceiling_on_or_off() {
    // Six atoms leave twelve free coordinates, a radius of 1.2, which
    // carries the atom ceiling already.
    let off = walk(SellaSaddleConfig::default(), 6, Some(false), 6);
    let on = walk(SellaSaddleConfig::default(), 6, Some(true), 6);
    assert_eq!(on.bits, off.bits);
    assert_eq!(on.moves.len(), off.moves.len());
}

#[test]
fn without_iterative_diagonalization_the_ceiling_changes_nothing() {
    let config = || SellaSaddleConfig::default().with_eig(false);
    let off = walk(config(), 4, Some(false), 6);
    let on = walk(config(), 4, Some(true), 6);
    assert_eq!(on.bits, off.bits);
}

/// Contract test. Host radius below the default atom ceiling (0.1). One
/// strongly negative mode carries a force above the tolerance and a step
/// whose predicted change is below 1e-14. The failing gate must report
/// ratio 1 and leave the stored atom radius at that ceiling.
#[test]
fn tiny_prediction_does_not_store_the_alone_ceiling() {
    struct Push;

    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut gradient = Array1::zeros(x.len());
            gradient[0] = 2.0e-3;
            Ok((0.0, gradient))
        }
    }

    // One atom has three free coordinates, so the Euclidean radius is
    // `0.02 * 3 = 0.06`, under the stored atom ceiling of 0.1. Gamma 0
    // skips the Hessian product and leaves the seeded curvature in place.
    // The negative mode is the only one with a gradient, so the downhill
    // modes (still the identity curvature) take a zero step.
    let host_delta = 0.02;
    let mut session = SellaSaddleSession::new(
        SellaSaddleConfig::default()
            .with_delta(host_delta)
            .with_gamma(0.0),
        Array1::zeros(3),
        Array1::ones(1),
    )
    .unwrap();
    let mut mode = Array1::zeros(3);
    mode[0] = 1.0;
    session.seed_mode(mode.view(), -1.0e12).unwrap();
    let report = session.step(&Push).unwrap();
    assert!(
        (report.rho - 1.0).abs() < 1e-12,
        "rho {} delta {} moved {:?}",
        report.rho,
        report.delta,
        session.position()
    );
    assert!(
        (report.delta - 0.1).abs() < 1e-12,
        "stored radius {} shrank below the atom ceiling",
        report.delta
    );
}

fn bits(x: ArrayView1<f64>) -> Vec<u64> {
    x.iter().map(|value| value.to_bits()).collect()
}

/// A non-finite model prediction returns before the kick, so the next
/// step matches a session that never saw the failure.
#[test]
fn non_finite_prediction_keeps_the_session() {
    use rgmin::ManifoldKind;
    use rgsaddle::SellaGeom;

    struct Push {
        slope: Array1<f64>,
    }

    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            assert_eq!(x.len(), self.slope.len());
            Ok((0.0, self.slope.clone()))
        }
    }

    let config = || {
        SellaSaddleConfig::default()
            .with_order(2)
            .with_delta(10.0)
            .with_gamma(0.0)
            .with_eig(false)
    };

    // Two uphill steps stay near unit length, so one finite product
    // cannot overflow. Two gradients at the finite extreme add past it,
    // and the quadratic term stays finite: the prediction is +inf.
    let positive_infinity =
        || SellaSaddleSession::new(config(), start(1), Array1::ones(1)).unwrap();
    let mut infinite_slope = Array1::zeros(3);
    infinite_slope[0] = f64::MAX;
    infinite_slope[1] = f64::MAX;

    // On the Euclidean chart the seeded axes stay the free coordinates.
    // The curvatures vanish next to a gradient at the finite extreme, so
    // each of the three downhill steps has a length of 1 / sqrt(3). Their
    // products with the gradient add past the extreme: the prediction is
    // -inf and the step itself stays finite.
    let negative_infinity = || {
        let mut session = SellaSaddleSession::on(
            config(),
            start(6),
            Array1::ones(6),
            SellaGeom::Kind(ManifoldKind::Euclidean),
        )
        .unwrap();
        for axis in 0..18 {
            let curvature = if axis < 2 { -1.0 } else { 1.0 } * (2.0 + axis as f64);
            let mut mode = Array1::zeros(18);
            mode[axis] = 1.0;
            session.seed_mode(mode.view(), curvature).unwrap();
        }
        session
    };
    let mut downhill_slope = Array1::zeros(18);
    for axis in [4, 8, 12] {
        downhill_slope[axis] = f64::MAX;
    }

    for (mut used, mut fresh, slope) in [
        (positive_infinity(), positive_infinity(), infinite_slope),
        (negative_infinity(), negative_infinity(), downhill_slope),
    ] {
        let before = bits(used.position());
        match used.step(&Push { slope }) {
            Err(SaddleError::NonFinite("sella prediction")) => {}
            Err(err) => panic!("{err}"),
            Ok(report) => panic!(
                "accepted a non-finite trial, rho {} delta {}",
                report.rho, report.delta
            ),
        }
        assert_eq!(bits(used.position()), before);
        let left = used.step(&Spread).unwrap();
        let right = fresh.step(&Spread).unwrap();
        assert_eq!(left.energy.to_bits(), right.energy.to_bits());
        assert_eq!(left.max_force.to_bits(), right.max_force.to_bits());
        assert_eq!(left.rho.to_bits(), right.rho.to_bits());
        assert_eq!(left.delta.to_bits(), right.delta.to_bits());
        assert_eq!(left.at_saddle, right.at_saddle);
        assert_eq!(bits(used.position()), bits(fresh.position()));
    }
}

/// Default `eig` and `gamma` still run the first Hessian product. A
/// constant `f64::MAX` gradient and trust radius 10 on two atoms make
/// the transported step non-finite after that product. The product must
/// not stick: the following step matches a session that never tried it.
#[test]
fn default_eig_non_finite_prediction_matches_a_fresh_session() {
    struct Push;

    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.0, Array1::from_elem(x.len(), f64::MAX)))
        }
    }

    let sample = SellaSaddleConfig::default().with_delta(10.0);
    assert!(sample.eig);
    assert_eq!(
        sample.gamma.to_bits(),
        SellaSaddleConfig::default().gamma.to_bits()
    );
    // One atom keeps a finite prediction after the product. Two atoms
    // make the transported step non-finite, which is the return that
    // used to keep the product.
    let open = || {
        SellaSaddleSession::new(
            SellaSaddleConfig::default().with_delta(10.0),
            start(2),
            Array1::ones(2),
        )
        .unwrap()
    };
    let mut used = open();
    let mut fresh = open();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction" | "sella transport")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "accepted a non-finite trial, rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.max_force.to_bits(), right.max_force.to_bits());
    assert_eq!(left.rho.to_bits(), right.rho.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(left.at_saddle, right.at_saddle);
    assert_eq!(bits(used.position()), bits(fresh.position()));
}

/// The internal saddle step returns before its kick on a non-finite
/// prediction, so the geometry matches a session that never tried it.
#[test]
fn internal_non_finite_prediction_keeps_the_session() {
    struct Push;

    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.0, Array1::from_elem(x.len(), f64::MAX)))
        }
    }

    let geometry = || {
        let mut x = Array1::zeros(9);
        x[3] = 1.2;
        x[6] = 1.2;
        x[7] = 1.0;
        let mut chart = Constraints::new(3).unwrap();
        chart.fix_bond([0, 1], x.view(), None).unwrap();
        chart.fix_bond([1, 2], x.view(), None).unwrap();
        chart.fix_angle([0, 1, 2], x.view(), None).unwrap();
        let config = SellaSaddleConfig::default()
            .with_order(1)
            .with_delta(10.0)
            .with_gamma(0.0)
            .with_eig(false);
        SellaSaddleSession::on_internal(config, x, Array1::ones(3), chart).unwrap()
    };

    let mut used = geometry();
    let mut fresh = geometry();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "accepted a non-finite internal trial, rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.max_force.to_bits(), right.max_force.to_bits());
    assert_eq!(left.rho.to_bits(), right.rho.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(left.at_saddle, right.at_saddle);
    assert_eq!(bits(used.position()), bits(fresh.position()));
}

/// The internal minimizer returns before its kick on a non-finite
/// prediction, so the geometry matches a session that never tried it.
#[test]
fn internal_minimizer_non_finite_prediction_keeps_the_session() {
    struct Push;

    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.0, Array1::from_elem(x.len(), f64::MAX)))
        }
    }

    let geometry = || {
        let mut x = Array1::zeros(9);
        x[3] = 1.2;
        x[6] = 1.2;
        x[7] = 1.0;
        let mut chart = Constraints::new(3).unwrap();
        chart.fix_bond([0, 1], x.view(), None).unwrap();
        chart.fix_bond([1, 2], x.view(), None).unwrap();
        chart.fix_angle([0, 1, 2], x.view(), None).unwrap();
        SellaMinSession::on_internal(
            SellaMinConfig::default().with_delta(10.0),
            x,
            Array1::ones(3),
            chart,
        )
        .unwrap()
    };
    let mut used = geometry();
    let mut fresh = geometry();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "accepted a non-finite minimizer trial, rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.max_force.to_bits(), right.max_force.to_bits());
    assert_eq!(left.rho.to_bits(), right.rho.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(left.at_minimum, right.at_minimum);
    assert_eq!(bits(used.position()), bits(fresh.position()));
}

/// Cell saddle and minimizer steps return before the kick on a non-finite
/// prediction. The point stays, and the following step matches a fresh
/// session.
#[test]
fn cell_non_finite_prediction_keeps_the_session() {
    struct Push;
    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.0, Array1::from_elem(x.len(), f64::MAX)))
        }
    }

    fn saddle_pair() -> (SellaSaddleSession, SellaSaddleSession) {
        let open = || {
            let cell = rgsaddle::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
            let mut mask = [false; 9];
            mask[0] = true;
            SellaSaddleSession::on_cell(
                SellaSaddleConfig::default().with_delta(10.0),
                start(2),
                Array1::ones(2),
                cell,
                mask,
            )
            .unwrap()
        };
        (open(), open())
    }
    fn minimizer_pair() -> (SellaMinSession, SellaMinSession) {
        let open = || {
            let cell = rgsaddle::mic::Cell::ortho(3.0, 3.0, 3.0).unwrap();
            let mut mask = [false; 9];
            mask[0] = true;
            SellaMinSession::on_cell(
                SellaMinConfig::default().with_delta(10.0),
                start(2),
                Array1::ones(2),
                cell,
                mask,
            )
            .unwrap()
        };
        (open(), open())
    }
    fn internal_chart() -> (Array1<f64>, Constraints) {
        let mut x = Array1::zeros(9);
        x[3] = 1.2;
        x[6] = 1.2;
        x[7] = 1.0;
        let mut chart = Constraints::new(3).unwrap();
        chart.fix_bond([0, 1], x.view(), None).unwrap();
        chart.fix_bond([1, 2], x.view(), None).unwrap();
        chart.fix_angle([0, 1, 2], x.view(), None).unwrap();
        (x, chart)
    }
    fn saddle_internal_pair() -> (SellaSaddleSession, SellaSaddleSession) {
        let open = || {
            let (x, chart) = internal_chart();
            let cell = rgsaddle::mic::Cell::ortho(4.0, 4.0, 4.0).unwrap();
            let mut mask = [false; 9];
            mask[0] = true;
            SellaSaddleSession::on_cell_internal(
                SellaSaddleConfig::default().with_delta(10.0),
                x,
                Array1::ones(3),
                chart,
                cell,
                mask,
            )
            .unwrap()
        };
        (open(), open())
    }
    fn minimizer_internal_pair() -> (SellaMinSession, SellaMinSession) {
        let open = || {
            let (x, chart) = internal_chart();
            let cell = rgsaddle::mic::Cell::ortho(4.0, 4.0, 4.0).unwrap();
            let mut mask = [false; 9];
            mask[0] = true;
            SellaMinSession::on_cell_internal(
                SellaMinConfig::default().with_delta(10.0),
                x,
                Array1::ones(3),
                chart,
                cell,
                mask,
            )
            .unwrap()
        };
        (open(), open())
    }

    let (mut used, mut fresh) = saddle_pair();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "cell saddle accepted rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(bits(used.position()), bits(fresh.position()));

    let (mut used, mut fresh) = minimizer_pair();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "cell minimizer accepted rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(bits(used.position()), bits(fresh.position()));

    let (mut used, mut fresh) = saddle_internal_pair();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "cell-internal saddle accepted rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(bits(used.position()), bits(fresh.position()));

    let (mut used, mut fresh) = minimizer_internal_pair();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "cell-internal minimizer accepted rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(bits(used.position()), bits(fresh.position()));
}

/// The Cartesian minimizer returns before its kick on a non-finite
/// prediction, so the geometry matches a session that never tried it.
#[test]
fn minimizer_non_finite_prediction_keeps_the_session() {
    struct Push;

    impl PointSurface for Push {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            Ok((0.0, Array1::from_elem(x.len(), f64::MAX)))
        }
    }

    let open = || {
        SellaMinSession::new(
            SellaMinConfig::default().with_delta(10.0),
            start(1),
            Array1::ones(1),
        )
        .unwrap()
    };
    let mut used = open();
    let mut fresh = open();
    let before = bits(used.position());
    match used.step(&Push) {
        Err(SaddleError::NonFinite("sella prediction")) => {}
        Err(err) => panic!("{err}"),
        Ok(report) => panic!(
            "accepted a non-finite minimizer trial, rho {} delta {}",
            report.rho, report.delta
        ),
    }
    assert_eq!(bits(used.position()), before);
    let left = used.step(&Spread).unwrap();
    let right = fresh.step(&Spread).unwrap();
    assert_eq!(left.energy.to_bits(), right.energy.to_bits());
    assert_eq!(left.max_force.to_bits(), right.max_force.to_bits());
    assert_eq!(left.rho.to_bits(), right.rho.to_bits());
    assert_eq!(left.delta.to_bits(), right.delta.to_bits());
    assert_eq!(left.at_minimum, right.at_minimum);
    assert_eq!(bits(used.position()), bits(fresh.position()));
}

#[test]
fn default_small_search_takes_the_ceiling() {
    assert!(SellaSaddleConfig::default().small_system_atom_ceiling);
    let default = walk(SellaSaddleConfig::default(), 4, None, 8);
    let on = walk(SellaSaddleConfig::default(), 4, Some(true), 8);
    let off = walk(SellaSaddleConfig::default(), 4, Some(false), 8);
    assert_eq!(default.bits, on.bits);
    assert_ne!(default.bits, off.bits);
}
