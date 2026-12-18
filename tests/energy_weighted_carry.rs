//! Energy-weighted springs on AutoNEB and on Zoom-NEB.
//!
//! The constants are the energy-weighted rule of Henkelman, Uberuaga
//! and Jonsson, J. Chem. Phys. 113, 9901 (2000), doi:10.1063/1.1329672,
//! with `E_ref` the higher-energy endpoint, `max(E_0, E_n)`.
//! Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
//! doi:10.3389/fchem.2026.1807063, use that spring, and so do
//! Ásgeirsson et al., J. Chem. Theory Comput. 17, 4929 (2021),
//! doi:10.1021/acs.jctc.1c00462.
//! Each assertion below recomputes that rule on its own, then checks
//! the band force against it.

use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgsaddle::rtr::band_forces;
use rgsaddle::spring::{EnergyEnds, EnergyReference, energy_weighted_constants_from_ends};
use rgsaddle::{
    AutoNeb, AutoNebTuning, BandConfig, BandSession, BandStatus, BandSurface,
    EnergyWeightedDensity, SaddleError, SpringKind, ZoomConfig,
};

const K_MIN: f64 = 0.5;
const K_MAX: f64 = 8.0;

fn well(x: f64, y: f64, z: f64) -> (f64, [f64; 3]) {
    (
        (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z,
        [4.0 * x * (x * x - 1.0), 4.0 * y, 4.0 * z],
    )
}

struct Pot;

impl BandSurface for Pot {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.outer_iter().enumerate() {
            let (e, g) = well(row[0], row[1], row[2]);
            energies[i] = e;
            gradients[(i, 0)] = g[0];
            gradients[(i, 1)] = g[1];
            gradients[(i, 2)] = g[2];
        }
        Ok(())
    }
}

/// The energy-weighted segment rule, written out beside the library.
fn independent_constants(
    energies: ArrayView1<f64>,
    reference: EnergyReference,
    k_min: f64,
    k_max: f64,
    ends: EnergyEnds,
) -> Vec<f64> {
    let n = energies.len();
    let mut ks = vec![k_min; n.saturating_sub(1)];
    if n < 3 {
        return ks;
    }
    let (left, right) = match ends {
        EnergyEnds::Path {
            reactant: Some(reactant),
            product: Some(product),
        } if !reactant.is_finite() || !product.is_finite() => return ks,
        EnergyEnds::Path {
            reactant: Some(reactant),
            product: Some(product),
        } => (reactant, product),
        _ => (energies[0], energies[n - 1]),
    };
    let reference = match reference {
        EnergyReference::HigherEndpoint => left.max(right),
        EnergyReference::LowerEndpoint => left.min(right),
    };
    let highest = energies
        .slice(s![1..n - 1])
        .fold(f64::NEG_INFINITY, |m, &e| m.max(e));
    let span = highest - reference;
    if span.is_nan() || span < 1e-10 {
        return ks;
    }
    for (i, k) in ks.iter_mut().enumerate() {
        let e = energies[i].max(energies[i + 1]);
        if e > reference {
            let alpha = ((highest - e) / span).clamp(0.0, 1.0);
            *k = (1.0 - alpha) * k_max + alpha * k_min;
        }
    }
    ks
}

fn energies_of(positions: ArrayView2<f64>) -> Array1<f64> {
    let mut energies = Array1::zeros(positions.nrows());
    let mut gradients = Array2::zeros(positions.raw_dim());
    Pot.eval(positions, &mut energies, &mut gradients).unwrap();
    energies
}

fn spring(reference: EnergyReference) -> SpringKind {
    spring_at(reference, EnergyEnds::Window)
}

fn spring_at(reference: EnergyReference, ends: EnergyEnds) -> SpringKind {
    SpringKind::EnergyWeighted {
        k_min: K_MIN,
        k_max: K_MAX,
        reference,
        ends,
    }
}

fn bits_eq(left: &Array1<f64>, right: &Array1<f64>) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn assert_forces_follow_the_rule(
    positions: ArrayView2<f64>,
    reference: EnergyReference,
    k_min: f64,
    k_max: f64,
    ends: EnergyEnds,
) {
    let energies = energies_of(positions);
    let ks = independent_constants(energies.view(), reference, k_min, k_max, ends);
    assert_eq!(
        ks,
        energy_weighted_constants_from_ends(energies.view(), k_min, k_max, reference, ends)
    );
    let spread = ks.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - ks.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(spread > 1e-6, "constants did not vary: {ks:?}");
    let live = band_forces(
        &BandConfig::default().with_spring(SpringKind::EnergyWeighted {
            k_min,
            k_max,
            reference,
            ends,
        }),
        &Pot,
        positions,
        None,
    )
    .unwrap();
    let frozen = band_forces(
        &BandConfig::default().with_spring(SpringKind::Weighted { ks }),
        &Pot,
        positions,
        None,
    )
    .unwrap();
    assert!(
        bits_eq(&live.force, &frozen.force),
        "live {:?} frozen {:?}",
        live.force,
        frozen.force
    );
}

#[test]
fn autoneb_energy_weighted_springs_reach_the_double_well_saddle() {
    let reference = EnergyReference::HigherEndpoint;
    let tuning = AutoNebTuning::default()
        .with_n_simul(3)
        .with_n_max(6)
        .with_local_force_tol(0.05)
        .with_local_max_steps(40)
        .with_climb_max_steps(300)
        .with_full_band(true);
    let config = BandConfig::default()
        .with_spring(spring(reference))
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_method(rgmin::Method::lbfgs_with_memory(10))
        .with_autoneb(tuning);
    let ends = Array2::from_shape_vec((2, 3), vec![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    let mut search = AutoNeb::new(config, ends).unwrap();
    let report = search.run(&Pot).unwrap();
    assert_eq!(report.status, BandStatus::Converged, "{}", report.max_force);
    assert_eq!(report.n_images, 6);
    let ci = report.ci_index.expect("climbing image");
    let positions = search.positions().to_owned();
    let top = positions.row(ci);
    assert!(
        top[0].abs() < 1e-2 && top[1].abs() < 1e-2 && top[2].abs() < 1e-2,
        "saddle at {top:?}"
    );
    assert_forces_follow_the_rule(
        positions.view(),
        reference,
        K_MIN,
        K_MAX,
        EnergyEnds::Window,
    );
    let straight = Array2::from_shape_fn((6, 3), |(i, c)| {
        if c == 0 {
            -1.0 + 2.0 * i as f64 / 5.0
        } else {
            0.0
        }
    });
    let stale = independent_constants(
        energies_of(straight.view()).view(),
        reference,
        K_MIN,
        K_MAX,
        EnergyEnds::Window,
    );
    let here = independent_constants(
        energies_of(positions.view()).view(),
        reference,
        K_MIN,
        K_MAX,
        EnergyEnds::Window,
    );
    assert_ne!(stale, here);
}

fn reach_double_well(reference: EnergyReference, ends: EnergyEnds) {
    reach_double_well_with(reference, ends, EnergyWeightedDensity::Fixed);
}

fn reach_double_well_with(
    reference: EnergyReference,
    ends: EnergyEnds,
    density: EnergyWeightedDensity,
) {
    let tuning = AutoNebTuning::default()
        .with_n_simul(3)
        .with_n_max(6)
        .with_local_force_tol(0.05)
        .with_local_max_steps(40)
        .with_climb_max_steps(300)
        .with_full_band(true)
        .with_energy_weighted_density(density);
    let config = BandConfig::default()
        .with_spring(spring_at(reference, ends))
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_method(rgmin::Method::lbfgs_with_memory(10))
        .with_autoneb(tuning);
    let band = Array2::from_shape_vec((2, 3), vec![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    let mut search = AutoNeb::new(config, band).unwrap();
    let report = search.run(&Pot).unwrap();
    assert_eq!(
        report.status,
        BandStatus::Converged,
        "{reference:?} {ends:?} {}",
        report.max_force
    );
    let positions = search.positions().to_owned();
    let top = positions.row(report.ci_index.expect("climbing image"));
    assert!(
        top[0].abs() < 1e-2 && top[1].abs() < 1e-2 && top[2].abs() < 1e-2,
        "{reference:?} {ends:?} saddle at {top:?}"
    );
    assert_eq!(report.n_images, 6);
    // The full path is the open window. Two images give n_0 = 1, so
    // SegmentCount multiplies by the final segment count. The chain
    // endpoints stay fixed, and Path carries those energies.
    let segments = report.n_images - 1;
    let (k_min, k_max) = match density {
        EnergyWeightedDensity::SegmentCount => {
            let factor = segments as f64;
            assert!(segments > 1, "segment count did not grow");
            (K_MIN * factor, K_MAX * factor)
        }
        EnergyWeightedDensity::Fixed => (K_MIN, K_MAX),
        _ => panic!("density {density:?}"),
    };
    let energies = energies_of(positions.view());
    let carried = match ends {
        EnergyEnds::Path { .. } => EnergyEnds::at_path(energies[0], energies[energies.len() - 1]),
        _ => EnergyEnds::Window,
    };
    assert_forces_follow_the_rule(positions.view(), reference, k_min, k_max, carried);
}

#[test]
fn double_well_saddle_for_each_end_choice() {
    for reference in [
        EnergyReference::HigherEndpoint,
        EnergyReference::LowerEndpoint,
    ] {
        for ends in [EnergyEnds::Window, EnergyEnds::path()] {
            if reference == EnergyReference::HigherEndpoint && ends == EnergyEnds::Window {
                continue;
            }
            reach_double_well(reference, ends);
        }
    }
}

#[test]
fn double_well_saddle_for_segment_count_density() {
    for (reference, ends) in [
        (EnergyReference::HigherEndpoint, EnergyEnds::Window),
        (EnergyReference::HigherEndpoint, EnergyEnds::path()),
        (EnergyReference::LowerEndpoint, EnergyEnds::path()),
        (EnergyReference::LowerEndpoint, EnergyEnds::Window),
    ] {
        reach_double_well_with(reference, ends, EnergyWeightedDensity::SegmentCount);
    }
}

struct Remembered(Mutex<Option<Array2<f64>>>);

impl BandSurface for Remembered {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        Pot.eval(positions, energies, gradients)?;
        *self.0.lock().unwrap() = Some(positions.to_owned());
        Ok(())
    }
}

fn line_band() -> Array2<f64> {
    Array2::from_shape_fn((9, 3), |(i, c)| {
        let t = i as f64 / 8.0;
        [-1.0 + 2.0 * t, 0.3 * (std::f64::consts::PI * t).sin(), 0.0][c]
    })
}

#[test]
fn zoom_energy_weighted_springs_follow_the_rebuilt_images() {
    let reference = EnergyReference::LowerEndpoint;
    let zoom = ZoomConfig::default()
        .with_after(10.0)
        .with_stability(2)
        .with_cubic(true);
    let config = BandConfig::default()
        .with_spring(spring(reference))
        .with_max_move(0.1)
        .with_min_mode(None)
        .with_zoom(Some(zoom));
    let surface = Remembered(Mutex::new(None));
    let mut session = BandSession::new(config, line_band()).unwrap();
    let mut steps = 0;
    while session.zoom_window().is_none() {
        session.step(&surface).unwrap();
        steps += 1;
        assert!(steps < 500, "zoom did not run");
    }
    let seen = surface.0.lock().unwrap().clone().unwrap();
    let before = if seen.nrows() == 9 {
        seen
    } else {
        assert_eq!(seen.nrows(), 7, "last evaluation rows {}", seen.nrows());
        let mut old = line_band();
        old.slice_mut(s![1..8, ..]).assign(&seen);
        old
    };
    let after = session.positions().to_owned();
    let (lo, hi) = session.zoom_window().unwrap();
    assert!(lo < hi);
    assert_eq!(after.row(0), before.row(lo));
    assert_eq!(after.row(8), before.row(hi));
    let before_ks = independent_constants(
        energies_of(before.view()).view(),
        reference,
        K_MIN,
        K_MAX,
        EnergyEnds::Window,
    );
    let after_ks = independent_constants(
        energies_of(after.view()).view(),
        reference,
        K_MIN,
        K_MAX,
        EnergyEnds::Window,
    );
    assert_ne!(
        before_ks, after_ks,
        "rebuilt images kept the previous constants"
    );
    assert_forces_follow_the_rule(after.view(), reference, K_MIN, K_MAX, EnergyEnds::Window);
    let stale = band_forces(
        &BandConfig::default().with_spring(SpringKind::Weighted { ks: before_ks }),
        &Pot,
        after.view(),
        None,
    )
    .unwrap();
    let live = band_forces(
        &BandConfig::default().with_spring(spring(reference)),
        &Pot,
        after.view(),
        None,
    )
    .unwrap();
    let moved = (&live.force - &stale.force).mapv(f64::abs).sum();
    assert!(
        moved > 1e-4,
        "stale constants still match the rebuilt band: {moved}"
    );
    let report = session.run(&surface, 2000).unwrap();
    assert_eq!(report.status, BandStatus::Converged, "{}", report.max_force);
    let climbed = session.positions().to_owned();
    let top = climbed.row(report.ci_index.unwrap());
    assert!(
        top[0].abs() < 1e-2 && top[1].abs() < 1e-2,
        "saddle at {top:?}"
    );
}
