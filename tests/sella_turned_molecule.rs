//! A Sella search does not depend on how the molecule lies in space.

use ndarray::{Array1, ArrayView1};
use rgsaddle::minmode::PointSurface;
use rgsaddle::{SaddleError, SellaMinConfig, SellaMinSession};

/// A centre with Morse bonds to its neighbours, which repel each other.
struct Centre;

impl PointSurface for Centre {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let atoms = x.len() / 3;
        let mut energy = 0.0;
        let mut gradient = Array1::zeros(x.len());
        for i in 1..atoms {
            for j in 0..i {
                let d: [f64; 3] = std::array::from_fn(|k| x[3 * i + k] - x[3 * j + k]);
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let (e, slope) = if j == 0 {
                    let y = (-1.5 * (r - 1.1)).exp();
                    (4.5 * (y * y - 2.0 * y), 13.5 * (y - y * y))
                } else {
                    let y = 8.0 * (-2.0 * r).exp();
                    (y, -2.0 * y)
                };
                energy += e;
                for k in 0..3 {
                    gradient[3 * i + k] += slope * d[k] / r;
                    gradient[3 * j + k] -= slope * d[k] / r;
                }
            }
        }
        Ok((energy, gradient))
    }
}

/// A stretched octahedron turned by `angle` about the axis (2, 3, 6) / 7.
fn octahedron(angle: f64) -> Array1<f64> {
    let u = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
    let (sin, cos) = angle.sin_cos();
    let mut x = vec![0.0; 3];
    for axis in 0..3 {
        for side in [1.4, -1.4] {
            let mut p = [0.0; 3];
            p[axis] = side;
            let along = u[axis] * side;
            for k in 0..3 {
                let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                let cross = u[a] * p[b] - u[b] * p[a];
                x.push(p[k] * cos + cross * sin + u[k] * along * (1.0 - cos));
            }
        }
    }
    x.into()
}

/// Steps to the minimum, its energy, and the turn of the molecule on the way.
fn search(start: Array1<f64>) -> (usize, f64, f64) {
    let config = SellaMinConfig::default().with_force_tol(1e-5);
    let masses = Array1::ones(start.len() / 3);
    let mut session = SellaMinSession::new(config, start.clone(), masses).unwrap();
    for steps in 1..=200 {
        let report = session.step(&Centre).unwrap();
        if report.at_minimum {
            let end = session.position();
            let mut moment = [0.0; 3];
            for i in 1..start.len() / 3 {
                for (k, slot) in moment.iter_mut().enumerate() {
                    let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                    *slot += (start[3 * i + a] - start[a]) * (end[3 * i + b] - end[b])
                        - (start[3 * i + b] - start[b]) * (end[3 * i + a] - end[a]);
                }
            }
            let turn = moment.iter().map(|m| m * m).sum::<f64>().sqrt() / start.dot(&start);
            return (steps, report.energy, turn);
        }
    }
    panic!("no minimum in 200 steps");
}

#[test]
fn a_slight_turn_of_the_molecule_leaves_the_minimum_search_alone() {
    // Rounding decides how long a search of this symmetric molecule takes: 10
    // to 26 steps, at any angle. The slowest of ten stands for that scatter.
    let far: Vec<_> = (1..=10)
        .map(|k| search(octahedron(0.1 * f64::from(k))))
        .collect();
    let far_steps = far.iter().map(|run| run.0).max().unwrap();
    let far_energy = far[6].1;
    for i in 0..=28 {
        let angle = 10.0_f64.powf(-16.0 + 0.5 * f64::from(i));
        let (steps, energy, turn) = search(octahedron(angle));
        assert!(
            steps <= 2 * far_steps,
            "turn {angle:e}: {steps} steps, at most {far_steps} far from the axes"
        );
        assert!(
            (energy - far_energy).abs() < 1e-8,
            "turn {angle:e}: {energy}"
        );
        assert!(turn < 1e-6, "turn {angle:e}: the search turned by {turn:e}");
    }
}
