// Copyright (c) rgsaddle developers

//! A band the session already evaluated is not handed to the surface
//! again: the trust-region stepper reads the products a rejected step
//! took around the same base, the base itself comes back from the
//! cache after the rejection, and a stepper that returns to the point
//! before its trial finds it in the cache. The surfaces count the bands
//! by the bits of their coordinates. After every step the energies and
//! gradients the session holds are those of the band it holds.

use std::collections::HashMap;
use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView2};
use rgsaddle::rtr::{RtrConfig, band_forces};
use rgsaddle::{
    BandConfig, BandSession, BandStatus, BandSurface, CiConfig, SaddleError, solve_dense_matrix,
};

/// Energy of one image; fills its gradient.
type Potential = fn(&[f64], &mut [f64]) -> f64;

/// Counts the bands it is handed.
struct Counted {
    potential: Potential,
    bands: Mutex<HashMap<Vec<u64>, usize>>,
}

impl Counted {
    fn new(potential: Potential) -> Self {
        Self {
            potential,
            bands: Mutex::default(),
        }
    }

    fn calls(&self) -> usize {
        self.bands.lock().unwrap().values().sum()
    }

    fn repeated_calls(&self) -> usize {
        self.calls() - self.bands.lock().unwrap().len()
    }
}

impl BandSurface for Counted {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let key = positions.iter().map(|v| v.to_bits()).collect();
        *self.bands.lock().unwrap().entry(key).or_insert(0) += 1;
        for (r, row) in positions.outer_iter().enumerate() {
            let x = row.as_slice().expect("contiguous rows");
            let g = gradients.row_mut(r).into_slice().expect("contiguous rows");
            energies[r] = (self.potential)(x, g);
        }
        Ok(())
    }
}

const DOF: usize = 6;

/// Coupled double wells.
fn wells(x: &[f64], gradient: &mut [f64]) -> f64 {
    let mut energy = 0.0;
    for j in 0..DOF {
        let w = x[j] * x[j] - 1.0;
        energy += w * w;
        gradient[j] = 4.0 * x[j] * w;
    }
    for j in 1..DOF {
        energy += 0.3 * x[j] * x[j - 1];
        gradient[j] += 0.3 * x[j - 1];
        gradient[j - 1] += 0.3 * x[j];
    }
    energy
}

fn wells_band(n_images: usize) -> Array2<f64> {
    let start: [f64; DOF] = [-1.0, -0.9, -1.1, -1.0, -0.95, -1.05];
    let end: [f64; DOF] = [1.0, 1.1, 0.9, 1.05, 1.0, 0.95];
    Array2::from_shape_fn((n_images, DOF), |(i, c)| {
        let t = i as f64 / (n_images - 1) as f64;
        let bow = 0.2 * (std::f64::consts::PI * t).sin() * if c % 2 == 0 { 1.0 } else { -1.0 };
        (1.0 - t) * start[c] + t * end[c] + bow
    })
}

/// The wells are fixed in space, so the mean force stays in.
fn config() -> BandConfig {
    BandConfig::default()
        .with_climbing(CiConfig::after(0.5))
        .with_min_mode(None)
        .with_saddle_check(None)
        .with_remove_translation(false)
        .with_force_tol(1e-6)
}

struct Run {
    session: BandSession,
    surface: Counted,
    status: Result<BandStatus, SaddleError>,
    /// Surface rows, summed over the reports.
    rows: usize,
    /// Steps that ended where they began.
    unmoved: usize,
}

/// Steps until the band converges or a step fails, at most `steps` times.
fn run(
    config: BandConfig,
    rtr: Option<RtrConfig>,
    potential: Potential,
    band: Array2<f64>,
    steps: usize,
) -> Run {
    let mut run = Run {
        session: BandSession::new(config, band).unwrap(),
        surface: Counted::new(potential),
        status: Ok(BandStatus::Running),
        rows: 0,
        unmoved: 0,
    };
    run.session.set_rtr(rtr).unwrap();
    for _ in 0..steps {
        let before = run.session.positions().to_owned();
        match run.session.step(&run.surface) {
            Ok(report) => {
                run.rows += report.surface_rows;
                run.unmoved += usize::from(run.session.positions() == before);
                let held = run.session.evaluation().unwrap();
                let mut gradient = vec![0.0; before.ncols()];
                for (i, image) in run.session.positions().outer_iter().enumerate() {
                    let energy = potential(image.as_slice().unwrap(), &mut gradient);
                    assert_eq!(held.energies[i], energy);
                    assert_eq!(held.gradients.row(i).as_slice().unwrap(), gradient);
                }
                run.status = Ok(report.status);
                if report.status != BandStatus::Running {
                    break;
                }
            }
            Err(error) => {
                assert_eq!(run.session.positions(), before);
                run.status = Err(error);
                break;
            }
        }
    }
    run
}

/// Newton's method on the band equations of the wells, from `start` and
/// with the climbing image held: the root, and the row-sum norm of the
/// inverse Jacobian there.
fn newton(start: ArrayView2<f64>, ci: Option<usize>) -> (Array2<f64>, f64) {
    let surface = Counted::new(wells);
    let force = |x: &Array2<f64>| band_forces(&config(), &surface, x.view(), ci).unwrap();
    let size = (start.nrows() - 2) * DOF;
    let entry = |k: usize| (1 + k / DOF, k % DOF);
    let step = 1e-5;
    let mut root = start.to_owned();
    let mut norm = f64::INFINITY;
    for _ in 0..10 {
        let here = force(&root);
        if here.max_force <= 1e-13 {
            return (root, norm);
        }
        let mut jacobian = Array2::zeros((size, size));
        for k in 0..size {
            let mut ahead = root.clone();
            ahead[entry(k)] += step;
            let mut behind = root.clone();
            behind[entry(k)] -= step;
            jacobian
                .column_mut(k)
                .assign(&((force(&ahead).force - force(&behind).force) / (2.0 * step)));
        }
        let inverse = solve_dense_matrix(jacobian.view(), Array2::eye(size).view()).unwrap();
        norm = inverse
            .outer_iter()
            .map(|row| row.iter().map(|v| v.abs()).sum())
            .fold(0.0, f64::max);
        for (k, move_by) in inverse.dot(&here.force).into_iter().enumerate() {
            root[entry(k)] -= move_by;
        }
    }
    panic!("Newton's method did not converge");
}

/// The band converges to the root of its equations. A force under the
/// tolerance leaves a coordinate within the row-sum norm of the inverse
/// Jacobian times the tolerance of the root, and by the trapezoidal rule
/// an energy within that distance times the mean absolute sum of the two
/// gradients.
///
/// The number of rows does not hang on the last bits: starts moved by
/// relative 1e-15 to 1e-9 need the same number.
#[test]
fn the_trust_region_stepper_evaluates_each_band_once() {
    let n_images = 13;
    let end = run(
        config(),
        Some(RtrConfig::default()),
        wells,
        wells_band(n_images),
        200,
    );
    assert!(matches!(end.status, Ok(BandStatus::Converged)));
    assert!(end.unmoved > 0, "no step was rejected");
    assert_eq!(end.surface.repeated_calls(), 0);
    let calls = end.surface.calls();
    assert_eq!(end.rows, n_images + (n_images - 2) * (calls - 1));
    assert_eq!(end.rows, 11365);

    let ci = end.session.climbing_image();
    let (root, norm) = newton(end.session.positions(), ci);
    let within = norm * config().force_tol;
    for (i, (image, there)) in end
        .session
        .positions()
        .outer_iter()
        .zip(root.outer_iter())
        .enumerate()
    {
        let mut gradients = [[0.0; DOF]; 2];
        let energy = wells(image.as_slice().unwrap(), &mut gradients[0]);
        let reference = wells(there.as_slice().unwrap(), &mut gradients[1]);
        for (value, exact) in image.iter().zip(there) {
            assert!((value - exact).abs() <= within, "image {i} at {image}");
        }
        let steepness: f64 = gradients.iter().flatten().map(|g| g.abs()).sum();
        assert!(
            (energy - reference).abs() <= steepness * within,
            "image {i}: {energy} against {reference}"
        );
        // The climbing image ends on a stationary point of the surface.
        if ci == Some(i) {
            assert!(gradients[1].iter().all(|g| g.abs() <= 1e-12), "{there}");
        }
    }
}

/// A double well along x, harmonic across it.
fn double_well(x: &[f64], gradient: &mut [f64]) -> f64 {
    let w = x[0] * x[0] - 1.0;
    gradient[0] = 4.0 * x[0] * w;
    gradient[1] = 4.0 * x[1];
    gradient[2] = 4.0 * x[2];
    w * w + 2.0 * (x[1] * x[1] + x[2] * x[2])
}

/// The increment of a rejected step often lies inside the smaller sphere
/// too. The next step then takes the same products and tries the same
/// band again.
#[test]
fn an_increment_inside_the_smaller_sphere_repeats_no_band() {
    let n_images = 5;
    for tenths in 1..=8 {
        let band = Array2::from_shape_fn((n_images, 3), |(i, c)| {
            let t = i as f64 / (n_images - 1) as f64;
            match c {
                0 => 2.0 * t - 1.0,
                1 => 0.1 * f64::from(tenths) * (std::f64::consts::PI * t).sin(),
                _ => 0.0,
            }
        });
        let end = run(config(), Some(RtrConfig::default()), double_well, band, 200);
        assert!(matches!(end.status, Ok(BandStatus::Converged)));
        assert!(end.unmoved > 0, "no step was rejected at {tenths}");
        assert_eq!(end.surface.repeated_calls(), 0, "at {tenths}");
    }
}

/// LJ38 with cutoff 40, the kernel of `connect_driver.rs`.
fn lj38(x: &[f64], gradient: &mut [f64]) -> f64 {
    let n = x.len() / 3;
    let rc = 40.0;
    let mut energy = 0.0;
    gradient.fill(0.0);
    for i in 0..n {
        for j in i + 1..n {
            let dx = x[3 * i] - x[3 * j];
            let dy = x[3 * i + 1] - x[3 * j + 1];
            let dz = x[3 * i + 2] - x[3 * j + 2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 >= rc * rc || r2 < 1e-24 {
                continue;
            }
            let inv_r2 = 1.0 / r2;
            let sr6 = inv_r2 * inv_r2 * inv_r2;
            let sr12 = sr6 * sr6;
            energy += 4.0 * (sr12 - sr6);
            let inv_r = inv_r2.sqrt();
            let dedr = 24.0 * inv_r * (sr6 - 2.0 * sr12);
            let scale = dedr * inv_r;
            gradient[3 * i] += scale * dx;
            gradient[3 * i + 1] += scale * dy;
            gradient[3 * i + 2] += scale * dz;
            gradient[3 * j] -= scale * dx;
            gradient[3 * j + 1] -= scale * dy;
            gradient[3 * j + 2] -= scale * dz;
        }
    }
    energy
}

fn read_xyz(path: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut coords = Vec::new();
    for line in text.lines().skip(2) {
        let mut parts = line.split_whitespace().skip(1);
        for _ in 0..3 {
            coords.push(parts.next().unwrap().parse().unwrap());
        }
    }
    coords
}

/// ODE12r on the LJ38 pair 0 band ends rejecting trial after trial
/// from one point until it reports the stall; each rejection returns
/// to that point. How many steps lead there depends on the last bits
/// (starts moved by relative 2e-16 to 1e-10 take 350 to 386), the
/// rejections before the stall and the cost of a call do not.
#[test]
fn ode12r_evaluates_each_band_once() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/lj38");
    let a = read_xyz(&format!("{root}/start_0.xyz"));
    let b = read_xyz(&format!("{root}/end_0.xyz"));
    let n_images = 9;
    let band = Array2::from_shape_fn((n_images, a.len()), |(i, c)| {
        let t = i as f64 / (n_images - 1) as f64;
        (1.0 - t) * a[c] + t * b[c]
    });
    let config = BandConfig::default()
        .with_method(rgmin::Method::Ode12r)
        .with_climbing(CiConfig::after(0.5))
        .with_min_mode(None)
        .with_max_move(0.1)
        .with_force_tol(1e-3);
    let end = run(config, None, lj38, band, 3000);
    assert!(
        matches!(end.status, Err(SaddleError::Stalled(_))),
        "the fixture ends in the stall"
    );
    assert!(end.unmoved >= 64, "{} rejections", end.unmoved);
    assert_eq!(end.surface.repeated_calls(), 0);
    let calls = end.surface.calls();
    assert_eq!(end.rows, n_images + (n_images - 2) * (calls - 1));
}
