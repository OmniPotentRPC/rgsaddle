//! From four Pt atoms near a square to a first-order saddle.
//!
//! The cluster is free, so its turns and shifts cost no energy. Near the
//! square it has two or more negative curvatures beside them. Both sessions
//! climb one and go down the others. Neither gets a Hessian: each builds its own from
//! forces.
//!
//! ```text
//! cargo run --example cluster_saddle
//! ```

use ndarray::{Array1, ArrayView1, array};
use rgmin::{RigidMode, RigidRequest, RigidWorkspace, symmetric_eigh};
use rgsaddle::{
    Index1Config, Index1Session, Index1Status, PointSurface, SaddleError, SellaSaddleConfig,
    SellaSaddleSession,
};

/// Morse parameters for Pt: eV, 1/Å, Å.
const D0: f64 = 0.7102;
const ALPHA: f64 = 1.6047;
const R0: f64 = 2.897;

const STEPS: usize = 300;

struct Cluster;

impl PointSurface for Cluster {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let atoms = x.len() / 3;
        let mut energy = 0.0;
        let mut gradient = Array1::zeros(x.len());
        for i in 0..atoms {
            for j in i + 1..atoms {
                let apart = [0, 1, 2].map(|a| x[3 * i + a] - x[3 * j + a]);
                let r = apart.iter().map(|d| d * d).sum::<f64>().sqrt();
                let decay = (-ALPHA * (r - R0)).exp();
                energy += D0 * (decay * decay - 2.0 * decay);
                let slope = 2.0 * D0 * ALPHA * decay * (1.0 - decay);
                for a in 0..3 {
                    gradient[3 * i + a] += slope * apart[a] / r;
                    gradient[3 * j + a] -= slope * apart[a] / r;
                }
            }
        }
        Ok((energy, gradient))
    }
}

/// Negative curvatures of the cluster apart from its turns and shifts.
fn negative_curvatures(x: ArrayView1<f64>) -> Result<usize, SaddleError> {
    let n = x.len();
    let mut inner = Vec::with_capacity(n * n);
    for k in 0..n {
        let mut ahead = x.to_owned();
        let mut behind = x.to_owned();
        ahead[k] += 1e-4;
        behind[k] -= 1e-4;
        let change = Cluster.eval(ahead.view())?.1 - Cluster.eval(behind.view())?.1;
        inner.extend(change.iter().map(|value| value / 2e-4));
    }
    let point = x.to_vec();
    RigidWorkspace::new()
        .project_hessian(
            &mut inner,
            &RigidRequest::cartesian(&point, RigidMode::Auto),
        )
        .map_err(|error| SaddleError::Solver(error.to_string()))?;
    let values = symmetric_eigh(&inner, n)
        .map_err(|error| SaddleError::Solver(error.to_string()))?
        .values;
    Ok(values.iter().filter(|&&value| value < -1e-6).count())
}

/// Print where a search ended, and whether that is a first-order saddle.
fn report(name: &str, end: Option<usize>, x: ArrayView1<f64>) -> Result<bool, SaddleError> {
    let (energy, _) = Cluster.eval(x)?;
    let Some(steps) = end else {
        println!("{name}: used up {STEPS} steps at {energy:.6} eV");
        return Ok(false);
    };
    let negative = negative_curvatures(x)?;
    println!("{name}: no force after {steps} steps at {energy:.6} eV");
    println!("{name}: {negative} negative curvature(s) apart from turns and shifts");
    Ok(negative == 1)
}

fn main() -> Result<(), SaddleError> {
    let start = array![
        0.0, -0.1, -0.2, 3.1, -0.2, 0.2, 0.1, 3.2, 0.3, 3.0, 2.8, 0.3
    ];
    let mut index1 = Index1Session::new(Index1Config::default(), start, None, None)?;
    let mut end = None;
    for step in 1..=STEPS {
        let now = index1.step(&Cluster)?;
        if step % 10 == 0 {
            println!(
                "Index1Session step {step:3}  force {:.6} eV/Å",
                now.max_force
            );
        }
        if now.status == Index1Status::Converged {
            end = Some(step);
            break;
        }
    }
    let first = report("Index1Session", end, index1.position())?;

    let start = array![
        -0.4, -0.3, -0.5, 2.8, 0.0, 0.3, -0.5, 2.7, 0.3, 3.4, 2.4, -0.4
    ];
    let masses = Array1::from_elem(start.len() / 3, 195.084);
    let config = SellaSaddleConfig::default().with_force_tol(1e-4);
    let mut sella = SellaSaddleSession::new(config, start, masses)?;
    let mut end = None;
    for step in 1..=STEPS {
        let now = sella.step(&Cluster)?;
        if step % 10 == 0 {
            println!(
                "SellaSaddleSession step {step:3}  force {:.6} eV/Å",
                now.max_force
            );
        }
        if now.at_saddle {
            end = Some(step);
            break;
        }
    }
    let second = report("SellaSaddleSession", end, sella.position())?;
    assert!(first && second);
    Ok(())
}
