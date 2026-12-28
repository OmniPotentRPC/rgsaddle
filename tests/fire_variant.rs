//! FIRE schedule choice on the band and the minimum-mode search.
//!
//! The default is [`rgmin::FireVariant::Rgmin`]. Naming it explicitly
//! follows the same positions as leaving the field unset. Guénolé et
//! al. 2020 is a different schedule and needs FIRE 2.0.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rgmin::{FireKind, FireVariant, Method};
use rgsaddle::{
    BandConfig, BandSession, BandStatus, BandSurface, CellMask, CiConfig, GrowingStringConfig,
    GrowingStringSession, IndexKConfig, IndexKSession, MinModeConfig, MinModeSession,
    MinModeStatus, PointSurface, SaddleError, SaddleIndexCheck, SolidNeb, StepRefine,
};
use sha2::{Digest, Sha256};

const MB_A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
const MB_AA: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
const MB_B: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
const MB_C: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
const MB_X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
const MB_Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];

fn well(x: f64, y: f64, z: f64) -> (f64, [f64; 3]) {
    let energy = (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z;
    (energy, [4.0 * x * (x * x - 1.0), 4.0 * y, 4.0 * z])
}

fn muller(x: f64, y: f64, z: f64) -> (f64, [f64; 3]) {
    let mut energy = 2.0 * z * z;
    let (mut gx, mut gy) = (0.0, 0.0);
    for i in 0..4 {
        let dx = x - MB_X0[i];
        let dy = y - MB_Y0[i];
        let term = MB_A[i] * (MB_AA[i] * dx * dx + MB_B[i] * dx * dy + MB_C[i] * dy * dy).exp();
        energy += term;
        gx += term * (2.0 * MB_AA[i] * dx + MB_B[i] * dy);
        gy += term * (MB_B[i] * dx + 2.0 * MB_C[i] * dy);
    }
    (energy, [gx, gy, 4.0 * z])
}

struct Analytic {
    kind: Kind,
    rows: AtomicUsize,
    points: AtomicUsize,
}

#[derive(Clone, Copy)]
enum Kind {
    Well,
    Muller,
}

impl Analytic {
    fn well() -> Self {
        Self {
            kind: Kind::Well,
            rows: AtomicUsize::new(0),
            points: AtomicUsize::new(0),
        }
    }

    fn muller() -> Self {
        Self {
            kind: Kind::Muller,
            rows: AtomicUsize::new(0),
            points: AtomicUsize::new(0),
        }
    }

    fn at(&self, x: f64, y: f64, z: f64) -> (f64, [f64; 3]) {
        match self.kind {
            Kind::Well => well(x, y, z),
            Kind::Muller => muller(x, y, z),
        }
    }
}

impl BandSurface for Analytic {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        self.rows.fetch_add(positions.nrows(), Ordering::Relaxed);
        for (i, row) in positions.outer_iter().enumerate() {
            let (energy, gradient) = self.at(row[0], row[1], row[2]);
            energies[i] = energy;
            gradients
                .row_mut(i)
                .assign(&Array1::from_vec(gradient.to_vec()));
        }
        Ok(())
    }
}

impl PointSurface for Analytic {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.points.fetch_add(1, Ordering::Relaxed);
        let (energy, gradient) = self.at(x[0], x[1], x[2]);
        Ok((energy, Array1::from_vec(gradient.to_vec())))
    }
}

fn bowed(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 3), |(i, k)| {
        let t = i as f64 / (n - 1) as f64;
        [-1.0 + 2.0 * t, 0.3 * (std::f64::consts::PI * t).sin(), 0.0][k]
    })
}

fn lerp(start: [f64; 3], end: [f64; 3], n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 3), |(i, k)| {
        let t = i as f64 / (n - 1) as f64;
        (1.0 - t) * start[k] + t * end[k]
    })
}

fn bits(positions: ArrayView2<f64>) -> Vec<u64> {
    positions.iter().map(|v| v.to_bits()).collect()
}

struct BandRun {
    steps: usize,
    rows: usize,
    positions: Array2<f64>,
    error: Option<String>,
}

fn run_band(config: BandConfig, positions: Array2<f64>, limit: usize) -> BandRun {
    let surface = Analytic::well();
    let mut session = BandSession::new(config, positions).unwrap();
    let mut steps = 0;
    let mut error = None;
    for _ in 0..limit {
        match session.step(&surface) {
            Ok(report) => {
                steps += 1;
                if report.status == BandStatus::Converged {
                    break;
                }
            }
            Err(err) => {
                error = Some(err.to_string());
                break;
            }
        }
    }
    BandRun {
        steps,
        rows: surface.rows.load(Ordering::Relaxed),
        positions: session.positions().to_owned(),
        error,
    }
}

fn plain_band(variant: Option<FireVariant>) -> BandConfig {
    let config = BandConfig::default()
        .with_min_mode(None)
        .with_climbing(Some(CiConfig::always()))
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_saddle_check(None);
    match variant {
        Some(variant) => config.with_fire_variant(variant),
        None => config,
    }
}

#[test]
fn the_default_schedule_matches_an_explicit_rgmin_band() {
    let start = bowed(9);
    let untouched = run_band(plain_band(None), start.clone(), 40);
    let named = run_band(plain_band(Some(FireVariant::Rgmin)), start, 40);
    assert!(untouched.error.is_none(), "{:?}", untouched.error);
    assert!(named.error.is_none(), "{:?}", named.error);
    assert_eq!(untouched.steps, named.steps);
    assert_eq!(untouched.rows, named.rows);
    assert_eq!(
        bits(untouched.positions.view()),
        bits(named.positions.view())
    );
    assert!(untouched.steps > 0);
}

#[test]
fn guenole2020_changes_a_plain_fire_band_and_still_moves() {
    let start = bowed(9);
    let untouched = run_band(plain_band(None), start.clone(), 80);
    let published = run_band(plain_band(Some(FireVariant::Guenole2020)), start, 80);
    assert!(untouched.error.is_none(), "{:?}", untouched.error);
    assert!(published.error.is_none(), "{:?}", published.error);
    assert_eq!(untouched.steps, 43);
    assert_eq!(untouched.rows, 352);
    assert_eq!(published.steps, 32);
    assert_eq!(published.rows, 380);
    assert_ne!(
        bits(untouched.positions.view()),
        bits(published.positions.view())
    );
    eprintln!(
        "MEASURE plain-fire-band images=9 force_tol=1e-3 max_move=0.1 min_mode=off climbing=always rgmin_steps={} rgmin_rows={} guenole_steps={} guenole_rows={} guenole_error={:?}",
        untouched.steps, untouched.rows, published.steps, published.rows, published.error
    );
}

#[test]
fn naming_rgmin_again_does_not_drop_band_history() {
    let start = bowed(7);
    let surface = Analytic::well();
    let mut left = BandSession::new(plain_band(None), start.clone()).unwrap();
    let mut right = BandSession::new(plain_band(None), start).unwrap();
    left.step(&surface).unwrap();
    right.step(&surface).unwrap();
    right.set_fire_variant(FireVariant::Rgmin).unwrap();
    left.step(&surface).unwrap();
    right.step(&surface).unwrap();
    assert_eq!(bits(left.positions()), bits(right.positions()));
}

#[test]
fn a_schedule_other_than_rgmin_needs_fire_2() {
    let start = bowed(5);
    let refused = [
        Method::lbfgs_with_memory(7),
        Method::fire(FireKind::V1),
        Method::QuickMin,
    ];
    for method in refused {
        let config = BandConfig::default()
            .with_min_mode(None)
            .with_method(method.clone())
            .with_fire_variant(FireVariant::Guenole2020);
        match BandSession::new(config, start.clone()) {
            Err(SaddleError::Invalid(message)) => {
                assert!(message.contains("FIRE 2.0"), "{method:?} -> {message}");
            }
            Ok(_) => panic!("{method:?} was accepted"),
            Err(err) => panic!("{method:?} -> {err}"),
        }
    }
    assert!(
        BandSession::new(
            BandConfig::default()
                .with_min_mode(None)
                .with_fire_variant(FireVariant::Guenole2020),
            start,
        )
        .is_ok()
    );
}

#[test]
fn the_default_dimer_matches_an_explicit_rgmin_schedule() {
    let start = array![0.15, 0.25, 0.0];
    let mode = array![1.0, -0.5, 0.0];
    let config = |variant: Option<FireVariant>| {
        let config = MinModeConfig::default()
            .with_force_tol(1e-3)
            .with_max_move(0.2)
            .with_saddle_check(None::<SaddleIndexCheck>);
        match variant {
            Some(variant) => config.with_fire_variant(variant),
            None => config,
        }
    };
    let drive = |variant: Option<FireVariant>| {
        let surface = Analytic::muller();
        let mut session =
            MinModeSession::new(config(variant), start.clone(), mode.clone()).unwrap();
        let mut steps = 0;
        let mut error = None;
        let mut positions = Vec::new();
        for _ in 0..400 {
            steps += 1;
            match session.step(&surface) {
                Ok(report) => {
                    positions.push(bits_1(session.position()));
                    if report.status == MinModeStatus::Converged {
                        break;
                    }
                }
                Err(err) => {
                    error = Some(err.to_string());
                    break;
                }
            }
        }
        (
            steps,
            surface.points.load(Ordering::Relaxed),
            positions,
            error,
        )
    };
    let (rgmin_steps, rgmin_calls, rgmin_path, rgmin_err) = drive(None);
    let (named_steps, named_calls, named_path, named_err) = drive(Some(FireVariant::Rgmin));
    let (guenole_steps, guenole_calls, guenole_path, guenole_err) =
        drive(Some(FireVariant::Guenole2020));
    assert!(rgmin_err.is_none(), "{rgmin_err:?}");
    assert!(named_err.is_none(), "{named_err:?}");
    assert!(guenole_err.is_none(), "{guenole_err:?}");
    assert_eq!(rgmin_path, named_path);
    assert_eq!(rgmin_steps, named_steps);
    assert_eq!(rgmin_calls, named_calls);
    assert_eq!(rgmin_steps, 47);
    assert_eq!(rgmin_calls, 123);
    assert_eq!(guenole_steps, 35);
    assert_eq!(guenole_calls, 127);
    assert_ne!(rgmin_path, guenole_path);
    eprintln!(
        "MEASURE muller-dimer force_tol=1e-3 max_move=0.2 saddle_check=off start=(0.15,0.25,0) mode=(1,-0.5,0) rgmin_steps={rgmin_steps} rgmin_calls={rgmin_calls} guenole_steps={guenole_steps} guenole_calls={guenole_calls} guenole_error={guenole_err:?}"
    );
}

fn bits_1(position: ArrayView1<f64>) -> Vec<u64> {
    position.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn switching_a_dimer_back_to_rgmin_matches_a_fresh_one() {
    let surface = Analytic::well();
    let start = array![0.70, 0.05, -0.04];
    let mode = array![0.3, 0.8, 0.2];
    let mut session = MinModeSession::new(
        MinModeConfig::default()
            .with_saddle_check(None::<SaddleIndexCheck>)
            .with_fire_variant(FireVariant::Guenole2020),
        start,
        mode,
    )
    .unwrap();
    for _ in 0..3 {
        session.step(&surface).unwrap();
    }
    let position = session.position().to_owned();
    let direction = session.mode().to_owned();
    session.set_fire_variant(FireVariant::Rgmin).unwrap();
    let mut fresh = MinModeSession::new(
        MinModeConfig::default().with_saddle_check(None::<SaddleIndexCheck>),
        position.clone(),
        direction,
    )
    .unwrap();
    session.step(&surface).unwrap();
    fresh.step(&surface).unwrap();
    assert_eq!(bits_1(session.position()), bits_1(fresh.position()));
}

#[test]
fn growing_string_index_k_and_joint_neb_read_the_schedule() {
    let reactant = array![-1.0, 0.0, 0.0];
    let product = array![1.0, 0.0, 0.0];
    let grown = GrowingStringConfig::default()
        .with_n_images(4)
        .with_min_mode(None)
        .with_fire_variant(FireVariant::Guenole2020);
    GrowingStringSession::new(grown, reactant.clone(), product.clone())
        .expect("growing string accepts Guenole2020 on FIRE 2.0");
    let refused = GrowingStringConfig::default().with_band(
        BandConfig::default()
            .with_min_mode(None)
            .with_method(Method::lbfgs_with_memory(7))
            .with_fire_variant(FireVariant::Guenole2020),
    );
    match GrowingStringSession::new(refused, reactant, product) {
        Err(SaddleError::Invalid(message)) => assert!(message.contains("FIRE 2.0"), "{message}"),
        Ok(_) => panic!("growing string accepted Guenole2020 on L-BFGS"),
        Err(err) => panic!("{err}"),
    }

    let search = MinModeConfig::default()
        .with_saddle_check(None::<SaddleIndexCheck>)
        .with_fire_variant(FireVariant::Guenole2020);
    IndexKSession::new(IndexKConfig::new(2, search), array![0.7, 0.05, -0.04], None).unwrap();
    let blocked = MinModeConfig::default()
        .with_method(Method::lbfgs_with_memory(7))
        .with_fire_variant(FireVariant::Guenole2020);
    match IndexKSession::new(
        IndexKConfig::new(2, blocked),
        array![0.7, 0.05, -0.04],
        None,
    ) {
        Err(SaddleError::Invalid(message)) => assert!(message.contains("FIRE 2.0"), "{message}"),
        Ok(_) => panic!("index-k accepted Guenole2020 on L-BFGS"),
        Err(err) => panic!("{err}"),
    }

    let positions = Array2::zeros((3, 3));
    let cells = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; 3];
    match SolidNeb::joint(
        BandConfig::default()
            .with_min_mode(None)
            .with_method(Method::lbfgs_with_memory(7))
            .with_fire_variant(FireVariant::Guenole2020),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        positions.clone(),
        &cells,
        CellMask::all(),
        [[0.0; 3]; 3],
        1.0,
    ) {
        Err(SaddleError::Invalid(message)) => assert!(message.contains("FIRE 2.0"), "{message}"),
        Ok(_) => panic!("joint NEB accepted Guenole2020 on L-BFGS"),
        Err(err) => panic!("{err}"),
    }
    SolidNeb::joint(
        BandConfig::default()
            .with_min_mode(None)
            .with_fire_variant(FireVariant::Guenole2020),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        positions,
        &cells,
        CellMask::all(),
        [[0.0; 3]; 3],
        1.0,
    )
    .expect("a FIRE joint band accepts Guenole2020");
}

#[test]
fn measured_calls_on_the_double_well_and_muller_brown() {
    let start = bowed(9);
    let with_mode = |variant: Option<FireVariant>| {
        let config = BandConfig::default()
            .with_force_tol(1e-3)
            .with_max_move(0.1)
            .with_saddle_check(None);
        match variant {
            Some(variant) => config.with_fire_variant(variant),
            None => config,
        }
    };
    let plain = run_band(with_mode(None), start.clone(), 40);
    let plain_named = run_band(with_mode(Some(FireVariant::Rgmin)), start.clone(), 40);
    let plain_published = run_band(with_mode(Some(FireVariant::Guenole2020)), start, 40);
    assert!(plain.error.is_none(), "{:?}", plain.error);
    assert!(
        plain_published.error.is_none(),
        "{:?}",
        plain_published.error
    );
    assert_eq!(plain.steps, 8);
    assert_eq!(plain.rows, 34);
    assert_eq!(plain_published.steps, 8);
    assert_eq!(plain_published.rows, 34);
    assert_eq!(
        bits(plain.positions.view()),
        bits(plain_named.positions.view())
    );
    assert_ne!(
        bits(plain.positions.view()),
        bits(plain_published.positions.view())
    );
    eprintln!(
        "MEASURE double-well-band images=9 force_tol=1e-3 max_move=0.1 min_mode=default climbing=after(0.5) rgmin_steps={} rgmin_rows={} guenole_steps={} guenole_rows={} guenole_error={:?} same_positions={}",
        plain.steps,
        plain.rows,
        plain_published.steps,
        plain_published.rows,
        plain_published.error,
        bits(plain.positions.view()) == bits(plain_published.positions.view())
    );

    let images = lerp(
        [-0.558223634633, 1.441725841805, 0.0],
        [0.623499404931, 0.028037758529, 0.0],
        11,
    );
    let cineb = |variant: Option<FireVariant>| {
        let config = BandConfig::default()
            .with_min_mode(None)
            .with_climbing(Some(CiConfig::always()))
            .with_force_tol(1e-3)
            .with_max_move(0.05)
            .with_saddle_check(None);
        match variant {
            Some(variant) => config.with_fire_variant(variant),
            None => config,
        }
    };
    let surface = Analytic::muller();
    let drive = |config: BandConfig| {
        surface.rows.store(0, Ordering::Relaxed);
        let mut session = BandSession::new(config, images.clone()).unwrap();
        let mut steps = 0;
        let mut error = None;
        for _ in 0..5000 {
            match session.step(&surface) {
                Ok(report) => {
                    steps += 1;
                    if report.status == BandStatus::Converged {
                        break;
                    }
                }
                Err(err) => {
                    error = Some(err.to_string());
                    break;
                }
            }
        }
        (
            steps,
            surface.rows.load(Ordering::Relaxed),
            session.positions().to_owned(),
            error,
        )
    };
    let (rgmin_steps, rgmin_rows, rgmin_pos, rgmin_err) = drive(cineb(None));
    let (named_steps, named_rows, named_pos, _) = drive(cineb(Some(FireVariant::Rgmin)));
    let (guenole_steps, guenole_rows, guenole_pos, guenole_err) =
        drive(cineb(Some(FireVariant::Guenole2020)));
    assert_eq!(bits(rgmin_pos.view()), bits(named_pos.view()));
    assert_eq!(rgmin_steps, named_steps);
    assert_eq!(rgmin_rows, named_rows);
    assert!(rgmin_err.is_none(), "{rgmin_err:?}");
    assert!(guenole_err.is_none(), "{guenole_err:?}");
    assert_eq!(rgmin_steps, 1732);
    assert_eq!(rgmin_rows, 17084);
    assert_eq!(guenole_steps, 4265);
    assert_eq!(guenole_rows, 53480);
    assert_ne!(bits(rgmin_pos.view()), bits(guenole_pos.view()));
    let mut max_abs = 0.0_f64;
    for (a, b) in rgmin_pos.iter().zip(guenole_pos.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    eprintln!(
        "MEASURE muller-cineb images=11 force_tol=1e-3 max_move=0.05 min_mode=off climbing=always cap=5000 rgmin_steps={rgmin_steps} rgmin_rows={rgmin_rows} guenole_steps={guenole_steps} guenole_rows={guenole_rows} guenole_error={guenole_err:?} max_abs={max_abs:.6e}"
    );
}

#[test]
fn climbing_always_with_default_min_mode_on_the_double_well() {
    let start = bowed(9);
    let config = |variant: Option<FireVariant>| {
        let config = BandConfig::default()
            .with_climbing(Some(CiConfig::always()))
            .with_force_tol(1e-3)
            .with_max_move(0.1)
            .with_saddle_check(None);
        match variant {
            Some(variant) => config.with_fire_variant(variant),
            None => config,
        }
    };
    let plain = run_band(config(None), start.clone(), 40);
    let named = run_band(config(Some(FireVariant::Rgmin)), start.clone(), 40);
    let published = run_band(config(Some(FireVariant::Guenole2020)), start, 40);
    assert!(plain.error.is_none(), "{:?}", plain.error);
    assert!(published.error.is_none(), "{:?}", published.error);
    assert_eq!(plain.steps, 5);
    assert_eq!(plain.rows, 25);
    assert_eq!(published.steps, 5);
    assert_eq!(published.rows, 25);
    assert_eq!(bits(plain.positions.view()), bits(named.positions.view()));
    assert_ne!(
        bits(plain.positions.view()),
        bits(published.positions.view())
    );
    eprintln!(
        "MEASURE double-well-band images=9 force_tol=1e-3 max_move=0.1 min_mode=default climbing=always rgmin_steps={} rgmin_rows={} guenole_steps={} guenole_rows={} guenole_error={:?} same_positions={}",
        plain.steps,
        plain.rows,
        published.steps,
        published.rows,
        published.error,
        bits(plain.positions.view()) == bits(published.positions.view())
    );
}

#[test]
fn the_trust_region_stepper_refuses_another_schedule_either_way() {
    let start = bowed(5);
    let mut region = BandSession::new(plain_band(None), start.clone()).unwrap();
    region
        .set_rtr(Some(rgsaddle::rtr::RtrConfig::default()))
        .unwrap();
    match region.set_fire_variant(FireVariant::Guenole2020) {
        Err(SaddleError::Invalid(message)) => {
            assert!(message.contains("trust-region"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(region.fire_variant(), FireVariant::Rgmin);
    region.set_rtr(None).unwrap();

    let mut published =
        BandSession::new(plain_band(Some(FireVariant::Guenole2020)), start).unwrap();
    match published.set_rtr(Some(rgsaddle::rtr::RtrConfig::default())) {
        Err(SaddleError::Invalid(message)) => {
            assert!(message.contains("trust-region"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    published
        .set_fire_variant(FireVariant::Guenole2020)
        .expect("the refused trust-region call left the band unchanged");
    published.set_rtr(None).unwrap();
}

#[test]
fn a_non_default_schedule_needs_a_fire_refine_stepper() {
    let start = bowed(5);
    let lbfgs = StepRefine::default();
    let config = plain_band(Some(FireVariant::Guenole2020)).with_refine(Some(lbfgs.clone()));
    match BandSession::new(config, start.clone()) {
        Err(SaddleError::Invalid(message)) => {
            assert!(message.contains("FIRE 2.0"), "{message}");
        }
        Ok(_) => panic!("a Guenole band accepted an L-BFGS refine stepper"),
        Err(err) => panic!("{err}"),
    }
    let mut published =
        BandSession::new(plain_band(Some(FireVariant::Guenole2020)), start.clone()).unwrap();
    match published.set_refine(Some(lbfgs.clone())) {
        Err(SaddleError::Invalid(message)) => {
            assert!(message.contains("FIRE 2.0"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    published
        .set_refine(Some(
            StepRefine::default().with_method(Method::fire(FireKind::V2)),
        ))
        .unwrap();

    let mut held = BandSession::new(plain_band(None).with_refine(Some(lbfgs)), start).unwrap();
    match held.set_fire_variant(FireVariant::Guenole2020) {
        Err(SaddleError::Invalid(message)) => {
            assert!(message.contains("FIRE 2.0"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(held.fire_variant(), FireVariant::Rgmin);
}

struct Hill;

impl PointSurface for Hill {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let energy = -x[0] * x[0] - x[1] * x[1] + x[2] * x[2];
        Ok((energy, array![-2.0 * x[0], -2.0 * x[1], 2.0 * x[2]]))
    }
}

fn index_k_search(variant: FireVariant, time_step: f64) -> MinModeConfig {
    MinModeConfig::default()
        .with_saddle_check(None::<SaddleIndexCheck>)
        .with_time_step(time_step)
        .with_fire_variant(variant)
}

fn index_k_at(variant: FireVariant, time_step: f64) -> Vec<u64> {
    let mut session = IndexKSession::new(
        IndexKConfig::new(2, index_k_search(variant, time_step)),
        array![0.4, 0.3, 0.0],
        None,
    )
    .unwrap();
    session.step(&Hill).unwrap();
    bits_1(session.position())
}

fn index_k_after_move(variant: FireVariant, time_step: f64) -> Vec<u64> {
    let mut session = IndexKSession::new(
        IndexKConfig::new(2, index_k_search(variant, time_step)),
        array![0.2, 0.2, 0.0],
        None,
    )
    .unwrap();
    session.set_position(array![0.4, 0.3, 0.0], None).unwrap();
    session.step(&Hill).unwrap();
    bits_1(session.position())
}

fn hex_sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn push_bits(out: &mut Vec<u8>, values: impl IntoIterator<Item = f64>) {
    for value in values {
        out.extend_from_slice(&value.to_bits().to_le_bytes());
    }
}

#[test]
fn the_default_schedule_matches_the_recorded_base_trajectories() {
    let surface = Analytic::well();
    let mut session = BandSession::new(plain_band(None), bowed(9)).unwrap();
    let mut band = Vec::new();
    let mut band_steps = 0usize;
    for _ in 0..80 {
        let report = session.step(&surface).unwrap();
        band_steps += 1;
        push_bits(&mut band, session.positions().iter().copied());
        if report.status == BandStatus::Converged {
            break;
        }
    }
    assert_eq!(band_steps, 43);
    assert_eq!(surface.rows.load(Ordering::Relaxed), 352);
    // Both trajectories pin the FIRE schedule with the arithmetic in
    // Cargo.lock. Check every position on independent math libraries
    // before recording a change in the kernels with an unchanged schedule.
    assert_eq!(
        hex_sha256(&band),
        "ca7081e359bf68ed6b4ca5339f42de8619e41bd96868ceb6b024b8f172016222"
    );

    let dimer_surface = Analytic::muller();
    let mut dimer = MinModeSession::new(
        MinModeConfig::default()
            .with_force_tol(1e-3)
            .with_max_move(0.2)
            .with_saddle_check(None::<SaddleIndexCheck>),
        array![0.15, 0.25, 0.0],
        array![1.0, -0.5, 0.0],
    )
    .unwrap();
    let mut dimer_bytes = Vec::new();
    let mut dimer_steps = 0usize;
    for _ in 0..400 {
        dimer_steps += 1;
        let report = dimer.step(&dimer_surface).unwrap();
        push_bits(&mut dimer_bytes, dimer.position().iter().copied());
        if report.status == MinModeStatus::Converged {
            break;
        }
    }
    assert_eq!(dimer_steps, 47);
    assert_eq!(dimer_surface.points.load(Ordering::Relaxed), 123);
    assert_eq!(
        hex_sha256(&dimer_bytes),
        "2562bfbad6ef2c411b0eb1906412c7727469f4108367af03dce106cf28ef39f2"
    );
}

#[test]
fn index_k_keeps_the_rgmin_opening_step_and_passes_another() {
    let historical = index_k_at(FireVariant::Rgmin, 1.0);
    let shifted = index_k_at(FireVariant::Rgmin, 0.25);
    assert_eq!(historical, shifted);
    let published = index_k_at(FireVariant::Guenole2020, 1.0);
    let opened = index_k_at(FireVariant::Guenole2020, 0.25);
    assert_ne!(published, opened);
}

#[test]
fn index_k_rebuilds_a_moved_block_with_the_same_opening_step() {
    let historical = index_k_after_move(FireVariant::Rgmin, 1.0);
    let shifted = index_k_after_move(FireVariant::Rgmin, 0.25);
    assert_eq!(historical, shifted);
    assert_eq!(historical, index_k_at(FireVariant::Rgmin, 0.25));

    let published = index_k_after_move(FireVariant::Guenole2020, 1.0);
    let opened = index_k_after_move(FireVariant::Guenole2020, 0.25);
    assert_ne!(published, opened);
    assert_eq!(published, index_k_at(FireVariant::Guenole2020, 1.0));
    assert_eq!(opened, index_k_at(FireVariant::Guenole2020, 0.25));
}

#[test]
fn index_k_refuses_a_non_rgmin_step_that_is_not_positive_and_finite() {
    for step in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match IndexKSession::new(
            IndexKConfig::new(2, index_k_search(FireVariant::Guenole2020, step)),
            array![0.4, 0.3, 0.0],
            None,
        ) {
            Err(SaddleError::Invalid(message)) => {
                assert_eq!(message, "FIRE time step must be finite and positive");
            }
            Err(err) => panic!("expected Invalid at {step}, got {err}"),
            Ok(_) => panic!("expected a refusal at {step}"),
        }
    }
}

#[test]
fn index_k_rgmin_keeps_opening_one_for_a_step_that_is_not_positive() {
    let fresh = index_k_at(FireVariant::Rgmin, 1.0);
    for step in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(index_k_at(FireVariant::Rgmin, step), fresh, "{step}");
        assert_eq!(
            index_k_after_move(FireVariant::Rgmin, step),
            fresh,
            "{step}"
        );
    }
}

#[test]
fn index_k_one_mode_still_refuses_a_bad_time_step() {
    for variant in [FireVariant::Rgmin, FireVariant::Guenole2020] {
        for step in [0.0, f64::NAN, f64::INFINITY] {
            match IndexKSession::new(
                IndexKConfig::new(1, index_k_search(variant, step)),
                array![0.4, 0.3, 0.0],
                None,
            ) {
                Err(SaddleError::Invalid(message)) => {
                    assert_eq!(message, "FIRE time step must be finite and positive");
                }
                Err(err) => panic!("expected the one-mode refusal, got {err}"),
                Ok(_) => panic!("expected the one-mode refusal"),
            }
        }
    }
}

#[test]
fn index_k_keeps_a_positive_step_below_the_rgmin_fallback() {
    let fallback = index_k_at(FireVariant::Guenole2020, 0.1);
    let historical = index_k_at(FireVariant::Guenole2020, 1.0);
    let opened = index_k_at(FireVariant::Guenole2020, 0.05);
    assert_ne!(opened, fallback);
    assert_ne!(opened, historical);
    assert_ne!(fallback, historical);
    assert_eq!(index_k_after_move(FireVariant::Guenole2020, 0.05), opened);
    assert_eq!(
        index_k_at(FireVariant::Rgmin, 0.05),
        index_k_at(FireVariant::Rgmin, 1.0)
    );
    assert!(f64::from_bits(1).is_subnormal());
    for step in [f64::MIN_POSITIVE, f64::from_bits(1)] {
        let mut session = IndexKSession::new(
            IndexKConfig::new(2, index_k_search(FireVariant::Guenole2020, step)),
            array![0.4, 0.3, 0.0],
            None,
        )
        .unwrap_or_else(|err| panic!("a finite positive step {step:e} was refused: {err}"));
        session.step(&Hill).unwrap();
        assert_ne!(bits_1(session.position()), fallback, "{step:e}");
    }
    IndexKSession::new(
        IndexKConfig::new(2, index_k_search(FireVariant::Guenole2020, f64::MAX)),
        array![0.4, 0.3, 0.0],
        None,
    )
    .unwrap_or_else(|err| panic!("a finite positive step was refused: {err}"));
}

#[test]
fn index_k_reports_the_stepper_before_a_bad_time_step() {
    let methods = [
        Method::lbfgs_with_memory(7),
        Method::fire(FireKind::V1),
        Method::QuickMin,
    ];
    let steps = [0.0, -1.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    for method in methods {
        for step in steps {
            let search = index_k_search(FireVariant::Guenole2020, step).with_method(method.clone());
            match IndexKSession::new(IndexKConfig::new(2, search), array![0.4, 0.3, 0.0], None) {
                Err(SaddleError::Invalid(message)) => {
                    assert!(
                        message.contains("FIRE 2.0"),
                        "{method:?} at {step} -> {message}"
                    );
                    assert_ne!(
                        message, "FIRE time step must be finite and positive",
                        "{method:?} at {step}"
                    );
                }
                Err(err) => panic!("{method:?} at {step} -> {err}"),
                Ok(_) => panic!("{method:?} at {step} was accepted"),
            }
        }
    }
}

#[test]
fn index_k_refuses_negative_zero_and_a_block_wider_than_two() {
    for k in [2_usize, 3] {
        match IndexKSession::new(
            IndexKConfig::new(k, index_k_search(FireVariant::Guenole2020, -0.0)),
            array![0.4, 0.3, 0.0],
            None,
        ) {
            Err(SaddleError::Invalid(message)) => {
                assert_eq!(message, "FIRE time step must be finite and positive");
            }
            Err(err) => panic!("k = {k} refused -0.0 with {err}"),
            Ok(_) => panic!("k = {k} accepted -0.0"),
        }
    }
    for step in [0.0, f64::NAN, f64::INFINITY] {
        match IndexKSession::new(
            IndexKConfig::new(3, index_k_search(FireVariant::Guenole2020, step)),
            array![0.4, 0.3, 0.0],
            None,
        ) {
            Err(SaddleError::Invalid(message)) => {
                assert_eq!(message, "FIRE time step must be finite and positive");
            }
            Err(err) => panic!("k = 3 refused {step} with {err}"),
            Ok(_) => panic!("k = 3 accepted {step}"),
        }
        let mut kept = IndexKSession::new(
            IndexKConfig::new(3, index_k_search(FireVariant::Rgmin, step)),
            array![0.4, 0.3, 0.0],
            None,
        )
        .unwrap_or_else(|err| panic!("Rgmin k = 3 refused {step}: {err}"));
        kept.set_position(array![0.2, 0.2, 0.1], None)
            .unwrap_or_else(|err| panic!("Rgmin k = 3 move refused {step}: {err}"));
    }
}
