//! Searches of free clusters, whose turns and shifts cost no energy and
//! which have more than one other negative curvature at the start.

use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{RigidRequest, RigidWorkspace, symmetric_eigh};
use rgsaddle::nichols::RigidMode;
use rgsaddle::{
    Index1Config, Index1Session, Index1Status, PointSurface, SaddleError, SellaSaddleConfig,
    SellaSaddleSession,
};

const STEPS: usize = 300;

/// Four atoms with the Morse pair of Pt, in eV and Å.
struct Cluster;

impl PointSurface for Cluster {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (d0, alpha, r0) = (0.7102, 1.6047, 2.897);
        let mut energy = 0.0;
        let mut gradient = Array1::zeros(x.len());
        for i in 0..x.len() / 3 {
            for j in i + 1..x.len() / 3 {
                let apart = [0, 1, 2].map(|a| x[3 * i + a] - x[3 * j + a]);
                let r = apart.iter().map(|d| d * d).sum::<f64>().sqrt();
                let decay = (-alpha * (r - r0)).exp();
                energy += d0 * (decay * decay - 2.0 * decay);
                let slope = 2.0 * d0 * alpha * decay * (1.0 - decay);
                for a in 0..3 {
                    gradient[3 * i + a] += slope * apart[a] / r;
                    gradient[3 * j + a] -= slope * apart[a] / r;
                }
            }
        }
        Ok((energy, gradient))
    }
}

/// Negative curvatures apart from the turns and shifts of the cluster.
fn negative_curvatures(x: ArrayView1<f64>) -> usize {
    let n = x.len();
    let mut hessian = Vec::with_capacity(n * n);
    for k in 0..n {
        let [ahead, behind] = [1e-4, -1e-4].map(|by| {
            let mut moved = x.to_owned();
            moved[k] += by;
            Cluster.eval(moved.view()).unwrap().1
        });
        hessian.extend((ahead - behind).iter().map(|value| value / 2e-4));
    }
    RigidWorkspace::new()
        .project_hessian(
            &mut hessian,
            &RigidRequest::cartesian(&x.to_vec(), RigidMode::Auto),
        )
        .unwrap();
    let values = symmetric_eigh(&hessian, n).unwrap().values;
    values.iter().filter(|&&value| value < -1e-6).count()
}

fn near_a_square() -> Array1<f64> {
    array![
        0.0, -0.1, -0.2, 3.1, -0.2, 0.2, 0.1, 3.2, 0.3, 3.0, 2.8, 0.3
    ]
}

fn search(config: Index1Config, start: Array1<f64>) -> Index1Session {
    let mut session = Index1Session::new(config, start, None, None).unwrap();
    for _ in 0..STEPS {
        if session.step(&Cluster).unwrap().status == Index1Status::Converged {
            return session;
        }
    }
    panic!("no end in {STEPS} steps");
}

#[test]
fn index1_session_finds_a_saddle_of_a_free_cluster() {
    assert!(negative_curvatures(near_a_square().view()) > 1);
    let read = search(Index1Config::default(), near_a_square());
    assert_eq!(negative_curvatures(read.position()), 1);

    let named = search(
        Index1Config::default().with_rigid(RigidMode::TranslationRotation),
        near_a_square(),
    );
    assert_eq!(read.position(), named.position());
}

#[test]
fn a_frozen_atom_stays_in_place_and_leaves_its_turns_free() {
    let start = array![
        0.0, 0.1, -0.2, 3.2, 0.2, -0.3, -0.4, 3.1, -0.1, 2.5, 2.7, -0.2
    ];
    let mut frozen = vec![0_u8; 12];
    frozen[..3].fill(1);
    let force = Cluster.eval(start.view()).unwrap().1;
    assert!(force[0].abs() > 0.1, "the frozen atom feels {}", force[0]);

    let session = search(Index1Config::default().with_frozen(frozen), start.clone());
    let end = session.position();
    assert_eq!(
        end.iter().take(3).collect::<Vec<_>>(),
        start.iter().take(3).collect::<Vec<_>>()
    );
    assert_eq!(negative_curvatures(end), 1);
}

#[test]
fn settings_that_do_not_fit_the_atoms_are_refused() {
    let refused = |config: Index1Config, x: Array1<f64>, masses: Option<Array1<f64>>| {
        Index1Session::new(config, x, None, masses).err()
    };
    let x = near_a_square();
    let config = Index1Config::default();
    assert!(matches!(
        refused(config.clone().with_frozen(vec![1, 0, 0]), x.clone(), None),
        Some(SaddleError::Shape(_))
    ));
    let turns = config.with_rigid(RigidMode::TranslationRotation);
    assert!(matches!(
        refused(turns.clone(), Array1::zeros(2), None),
        Some(SaddleError::Invalid(_))
    ));
    let masses = Array1::from_shape_fn(12, |i| 1.0 + i as f64);
    assert!(matches!(
        refused(turns, x, Some(masses)),
        Some(SaddleError::Invalid(_))
    ));
}

/// One atom in an outer field has no motion that costs nothing, also where
/// the force on it is zero.
#[test]
fn a_single_atom_keeps_its_modes() {
    struct Saddle;
    impl PointSurface for Saddle {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let gradient = &Array1::from(vec![-1.0, 2.0, 3.0]) * &x;
            Ok((0.5 * x.dot(&gradient), gradient))
        }
    }
    let hessian = Array2::from_diag(&array![-1.0, 2.0, 3.0]);
    for start in [array![0.3, 0.2, -0.1], Array1::zeros(3)] {
        let config = Index1Config::default().with_force_tol(1e-8);
        let mut session = Index1Session::new(config, start, Some(hessian.clone()), None).unwrap();
        let end = (0..50).any(|_| session.step(&Saddle).unwrap().status == Index1Status::Converged);
        assert!(end);
        assert!(session.position().iter().all(|value| value.abs() < 1e-7));
    }
}

#[test]
fn sella_session_finds_a_saddle_of_a_free_cluster() {
    let start = array![
        -0.4, -0.3, -0.5, 2.8, 0.0, 0.3, -0.5, 2.7, 0.3, 3.4, 2.4, -0.4
    ];
    assert!(negative_curvatures(start.view()) > 1);
    let config = SellaSaddleConfig::default().with_force_tol(1e-4);
    let masses = Array1::from_elem(4, 195.084);
    let mut session = SellaSaddleSession::new(config, start, masses).unwrap();
    assert!((0..STEPS).any(|_| session.step(&Cluster).unwrap().at_saddle));
    assert_eq!(negative_curvatures(session.position()), 1);
}
