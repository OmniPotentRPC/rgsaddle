//! Restricted-step partitioned RFO against the augmented-Hessian
//! eigenvalue problem, and the saddle searches that use it.

use ndarray::{Array1, Array2, array};
use rgsaddle::prfo::{PartitionedRationalFunctionOptimization, prfo_trust_region};
use rgsaddle::{PrfoKind, partitioned_rfo_eigen, restricted_prfo_displacement};

fn close(got: &[f64], expect: &[f64], tol: f64) {
    assert_eq!(got.len(), expect.len());
    for (i, (a, b)) in got.iter().zip(expect).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "component {i}: {a} differs from {b} by {}",
            (a - b).abs()
        );
    }
}

#[test]
fn partition_matches_the_augmented_hessian_roots() {
    // Diagonal Hessian, so the eigenbasis is the coordinate basis.
    // The numbers are the larger root of the 2 by 2 on the lowest
    // mode and the lowest root of the complement, which takes the
    // size of each curvature: 0.4 for the -0.4 below.
    let h = array![[-2.0, 0.0], [0.0, 2.0]];
    let g = array![-0.8, -0.6];
    let dx =
        restricted_prfo_displacement(h.view(), g.view(), None, 10.0, PrfoKind::Index1).unwrap();
    close(
        dx.as_slice().unwrap(),
        &[-0.3507810593582122, 0.27698396494843347],
        1e-12,
    );

    let h3 = array![[-3.0, 0.0, 0.0], [0.0, -0.4, 0.0], [0.0, 0.0, 2.0]];
    let g3 = array![0.3, -0.1, 0.2];
    let dx =
        restricted_prfo_displacement(h3.view(), g3.view(), None, 10.0, PrfoKind::Index1).unwrap();
    close(
        dx.as_slice().unwrap(),
        &[
            0.09901951359278482,
            0.22614157270832544,
            -0.09793355933902634,
        ],
        1e-12,
    );
}

/// A mode that is not climbed is minimized, also when its curvature is
/// negative. Its part of the step goes down and has the size of its force.
#[test]
fn a_second_negative_curvature_does_not_take_the_step() {
    for n in [3, 50] {
        let evals = Array1::from_shape_fn(n, |i| match i {
            0 => -3.0,
            1 => -0.4,
            _ => 1.0 + 0.1 * i as f64,
        });
        let mut force = Array1::from_elem(n, 1e-4);
        force[0] = 0.3;
        let modes = Array2::<f64>::eye(n);
        let steps = [
            partitioned_rfo_eigen(evals.view(), force.view(), 1.0, PrfoKind::Index1).unwrap(),
            PartitionedRationalFunctionOptimization::new(1).get_s(&evals, &modes, &force, 1.0),
            prfo_trust_region(&evals, &modes, &force, 1, 0.5),
            restricted_prfo_displacement(
                Array2::from_diag(&evals).view(),
                force.view(),
                None,
                0.5,
                PrfoKind::Index1,
            )
            .unwrap(),
        ];
        for (which, step) in steps.iter().enumerate() {
            assert!(step[0] > 0.09, "{n}, {which}: climbs by {}", step[0]);
            assert!(
                (step[1] + 1e-4 / 0.4).abs() < 1e-8,
                "{n}, {which}: {} along the second mode",
                step[1]
            );
        }
    }
}

#[test]
fn trust_sphere_changes_the_mode_ratio() {
    let evals = array![-2.0, 2.0];
    let g = array![-0.8, -0.6];
    let pure = partitioned_rfo_eigen(evals.view(), g.view(), 1.0, PrfoKind::Index1).unwrap();
    let h = array![[-2.0, 0.0], [0.0, 2.0]];
    let restricted =
        restricted_prfo_displacement(h.view(), g.view(), None, 0.2, PrfoKind::Index1).unwrap();
    let norm = restricted.dot(&restricted).sqrt();
    assert!((norm - 0.2).abs() < 1e-8, "norm {norm}");
    let pure_ratio = pure[0] / pure[1];
    let restricted_ratio = restricted[0] / restricted[1];
    assert!(
        (pure_ratio - restricted_ratio).abs() > 1e-2,
        "pure {pure_ratio}, restricted {restricted_ratio}"
    );
    close(
        restricted.as_slice().unwrap(),
        &[-0.14655664955539524, 0.13609242620769563],
        1e-8,
    );
}
