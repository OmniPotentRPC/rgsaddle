//! Dipole finite differences, symmetry images, trust, and JSON.

use std::path::PathBuf;

use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{Control, FireKind, Method, Oracle, Solver};
use rgsaddle::minmode::PointSurface;
use rgsaddle::{
    CurvatureBound, ElasticDipole, LINEAR_FOLD_EV, SaddleError, SaddleSeed, SearchReason, Strain,
    StrainResponse, Trust, TrustPolicy, activation_volume, compliance_from_stiffness,
    cubic_rotations, rotation_x, split_translational_modes, vineyard_prefactor,
    vineyard_prefactor_weighted,
};

fn det(h: [[f64; 3]; 3]) -> f64 {
    h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1])
        - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0])
        + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0])
}

#[allow(clippy::needless_range_loop)]
fn apply(
    positions: &Array1<f64>,
    cell: [[f64; 3]; 3],
    eps: [[f64; 3]; 3],
) -> (Array1<f64>, [[f64; 3]; 3]) {
    let mut deform = eps;
    for i in 0..3 {
        deform[i][i] += 1.0;
    }
    let mut h = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            h[i][j] =
                cell[i][0] * deform[0][j] + cell[i][1] * deform[1][j] + cell[i][2] * deform[2][j];
        }
    }
    let mut out = Array1::zeros(positions.len());
    for atom in 0..positions.len() / 3 {
        let row = [
            positions[3 * atom],
            positions[3 * atom + 1],
            positions[3 * atom + 2],
        ];
        for c in 0..3 {
            out[3 * atom + c] =
                row[0] * deform[0][c] + row[1] * deform[1][c] + row[2] * deform[2][c];
        }
    }
    (out, h)
}

fn lj_smooth(r: f64) -> (f64, f64) {
    let rc = 2.5;
    if r >= rc || r < 1e-12 {
        return (0.0, 0.0);
    }
    let inv = 1.0 / r;
    let inv2 = inv * inv;
    let inv6 = inv2 * inv2 * inv2;
    let inv12 = inv6 * inv6;
    let value = 4.0 * (inv12 - inv6);
    let slope = 4.0 * (-12.0 * inv12 + 6.0 * inv6) * inv;
    let (rc_v, rc_s) = {
        let inv = 1.0 / rc;
        let inv2 = inv * inv;
        let inv6 = inv2 * inv2 * inv2;
        let inv12 = inv6 * inv6;
        (
            4.0 * (inv12 - inv6),
            4.0 * (-12.0 * inv12 + 6.0 * inv6) * inv,
        )
    };
    (value - rc_v - rc_s * (r - rc), slope - rc_s)
}

fn mic(d: [f64; 3], cell: [[f64; 3]; 3]) -> [f64; 3] {
    let volume = det(cell);
    let mut inv = [[0.0; 3]; 3];
    inv[0][0] = (cell[1][1] * cell[2][2] - cell[1][2] * cell[2][1]) / volume;
    inv[0][1] = (cell[0][2] * cell[2][1] - cell[0][1] * cell[2][2]) / volume;
    inv[0][2] = (cell[0][1] * cell[1][2] - cell[0][2] * cell[1][1]) / volume;
    inv[1][0] = (cell[1][2] * cell[2][0] - cell[1][0] * cell[2][2]) / volume;
    inv[1][1] = (cell[0][0] * cell[2][2] - cell[0][2] * cell[2][0]) / volume;
    inv[1][2] = (cell[0][2] * cell[1][0] - cell[0][0] * cell[1][2]) / volume;
    inv[2][0] = (cell[1][0] * cell[2][1] - cell[1][1] * cell[2][0]) / volume;
    inv[2][1] = (cell[0][1] * cell[2][0] - cell[0][0] * cell[2][1]) / volume;
    inv[2][2] = (cell[0][0] * cell[1][1] - cell[0][1] * cell[1][0]) / volume;
    let s = [
        d[0] * inv[0][0] + d[1] * inv[1][0] + d[2] * inv[2][0],
        d[0] * inv[0][1] + d[1] * inv[1][1] + d[2] * inv[2][1],
        d[0] * inv[0][2] + d[1] * inv[1][2] + d[2] * inv[2][2],
    ];
    let w = [
        s[0] - s[0].round(),
        s[1] - s[1].round(),
        s[2] - s[2].round(),
    ];
    [
        w[0] * cell[0][0] + w[1] * cell[1][0] + w[2] * cell[2][0],
        w[0] * cell[0][1] + w[1] * cell[1][1] + w[2] * cell[2][1],
        w[0] * cell[0][2] + w[1] * cell[1][2] + w[2] * cell[2][2],
    ]
}

fn lj_cell(positions: &Array1<f64>, cell: [[f64; 3]; 3]) -> (f64, Array1<f64>, [[f64; 3]; 3]) {
    let n = positions.len() / 3;
    let mut energy = 0.0;
    let mut gradient = Array1::zeros(positions.len());
    let mut virial = [[0.0; 3]; 3];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = mic(
                [
                    positions[3 * j] - positions[3 * i],
                    positions[3 * j + 1] - positions[3 * i + 1],
                    positions[3 * j + 2] - positions[3 * i + 2],
                ],
                cell,
            );
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let (value, slope) = lj_smooth(r);
            if r >= 2.5 {
                continue;
            }
            energy += value;
            let inv_r = 1.0 / r;
            for c in 0..3 {
                let force = slope * d[c] * inv_r;
                gradient[3 * i + c] -= force;
                gradient[3 * j + c] += force;
            }
            for a in 0..3 {
                for b in 0..3 {
                    virial[a][b] += slope * d[a] * d[b] * inv_r;
                }
            }
        }
    }
    let volume = det(cell).abs();
    let mut stress = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = virial[a][b] / volume;
        }
    }
    (energy, gradient, stress)
}

fn descend(
    positions: &Array1<f64>,
    cell: [[f64; 3]; 3],
    steps: usize,
) -> (Array1<f64>, f64, [[f64; 3]; 3]) {
    let mut x = positions.clone();
    for _ in 0..steps {
        let (_, gradient, _) = lj_cell(&x, cell);
        let mut max_g = 0.0_f64;
        for g in gradient.iter() {
            max_g = max_g.max(g.abs());
        }
        if max_g < 1e-10 {
            break;
        }
        let step = 0.002_f64.min(0.02 / max_g.max(1e-8));
        for (coord, g) in x.iter_mut().zip(gradient.iter()) {
            *coord -= step * g;
        }
    }
    let (energy, _, stress) = lj_cell(&x, cell);
    (x, energy, stress)
}

fn relax_lj(positions: &Array1<f64>, cell: [[f64; 3]; 3]) -> (Array1<f64>, f64, [[f64; 3]; 3]) {
    let mut x = positions.clone();
    let mut solver = Solver::new(
        Method::fire(FireKind::V2),
        Control::default().with_maxiter(usize::MAX).with_gtol(0.0),
        x.len(),
    );
    solver.set_atom_maxmove(0.05);
    for _ in 0..400 {
        let oracle = Oracle::unbounded(x.len(), |q: ArrayView1<f64>| {
            let (energy, gradient, _) = lj_cell(&q.to_owned(), cell);
            (energy, gradient)
        });
        solver.step(&oracle, &mut x).expect("relax");
        let (_, gradient, _) = lj_cell(&x, cell);
        if gradient.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-8 {
            break;
        }
    }
    let (energy, gradient, stress) = lj_cell(&x, cell);
    assert!(
        gradient.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1e-6,
        "lj relax leftover force"
    );
    (x, energy, stress)
}

fn fcc_lj() -> (Array1<f64>, [[f64; 3]; 3]) {
    let a = 2.0_f64.powf(1.0 / 6.0) * std::f64::consts::SQRT_2;
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let n = 2;
    let mut values = Vec::new();
    for ix in 0..n {
        for iy in 0..n {
            for iz in 0..n {
                for site in basis {
                    values.push((ix as f64 + site[0]) * a);
                    values.push((iy as f64 + site[1]) * a);
                    values.push((iz as f64 + site[2]) * a);
                }
            }
        }
    }
    let length = n as f64 * a;
    (
        Array1::from(values),
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
    )
}

#[test]
fn dipole_matches_the_strain_derivative_and_is_symmetric() {
    let (perfect, cell) = fcc_lj();
    let (bulk_pos, _, bulk_stress) = relax_lj(&perfect, cell);
    let vacancy = perfect.slice(ndarray::s![3..]).to_owned();
    let (defect_pos, _, defect_stress) = relax_lj(&vacancy, cell);
    let volume = det(cell).abs();
    let dipole = ElasticDipole::from_stress(volume, defect_stress, bulk_stress).unwrap();
    let tensor = dipole.tensor();
    // Both indices address the tensor and its transpose.
    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (tensor[i][j] - tensor[j][i]).abs() < 1e-12,
                "P not symmetric at {i}{j}"
            );
        }
    }
    let step = 1e-5;
    let probes = [
        [[step, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, step]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, step], [0.0, step, 0.0]],
        [[0.0, 0.0, step], [0.0, 0.0, 0.0], [step, 0.0, 0.0]],
        [[0.0, step, 0.0], [step, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ];
    for eps in probes {
        let frozen = |positions: &Array1<f64>, sign: f64| {
            let (moved, strained) = apply(positions, cell, scale_eps(eps, sign));
            lj_cell(&moved, strained).0
        };
        let deriv = ((frozen(&defect_pos, 1.0) - frozen(&bulk_pos, 1.0))
            - (frozen(&defect_pos, -1.0) - frozen(&bulk_pos, -1.0)))
            / 2.0;
        let predicted = -dipole.contract(Strain::from_tensor(eps).unwrap());
        assert!(
            (deriv - predicted).abs() < 1e-6,
            "frozen excess derivative {deriv} vs -P:eps {predicted}"
        );
        let relaxed = |positions: &Array1<f64>, sign: f64| {
            let (moved, strained) = apply(positions, cell, scale_eps(eps, sign));
            descend(&moved, strained, 40).1
        };
        let deriv_relaxed = ((relaxed(&defect_pos, 1.0) - relaxed(&bulk_pos, 1.0))
            - (relaxed(&defect_pos, -1.0) - relaxed(&bulk_pos, -1.0)))
            / 2.0;
        assert!(
            (deriv_relaxed - predicted).abs() < 1e-5,
            "relaxed excess derivative {deriv_relaxed} vs -P:eps {predicted}"
        );
    }
}

fn scale_eps(eps: [[f64; 3]; 3], scale: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = scale * eps[i][j];
        }
    }
    out
}

fn well(u: f64, gamma: f64) -> f64 {
    let gap = u * u - 1.0;
    gap * gap + 6.0 * (gamma - 0.2 * u).powi(2)
}

fn well_force(u: f64, gamma: f64) -> (f64, f64) {
    let du = 4.0 * u * (u * u - 1.0) - 2.4 * (gamma - 0.2 * u);
    let dg = 12.0 * (gamma - 0.2 * u);
    (du, dg)
}

fn newton_u(gamma: f64, start: f64) -> f64 {
    let mut u = start;
    for _ in 0..40 {
        let (du, _) = well_force(u, gamma);
        let (du_plus, _) = well_force(u + 1e-6, gamma);
        let slope = (du_plus - du) / 1e-6;
        if slope.abs() < 1e-12 {
            break;
        }
        u -= du / slope;
    }
    u
}

#[test]
fn linear_model_matches_the_explicit_barrier_at_small_strain() {
    let u_min = newton_u(0.0, 1.0);
    let u_sad = newton_u(0.0, 0.0);
    let (_, g_min) = well_force(u_min, 0.0);
    let (_, g_sad) = well_force(u_sad, 0.0);
    let stress_of = |g: f64| [[0.0, g, 0.0], [g, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let minimum = ElasticDipole::from_stress(1.0, stress_of(g_min), [[0.0; 3]; 3]).unwrap();
    let saddle = ElasticDipole::from_stress(1.0, stress_of(g_sad), [[0.0; 3]; 3]).unwrap();
    let barrier0 = well(u_sad, 0.0) - well(u_min, 0.0);
    let response = StrainResponse::new(barrier0, minimum, saddle).unwrap();
    let gamma = 1.0e-5;
    let explicit = well(newton_u(gamma, u_sad), gamma) - well(newton_u(gamma, u_min), gamma);
    let estimate = response.barrier(&Strain::shear_yx(gamma));
    assert!(matches!(estimate.trust, Trust::Linear));
    assert!(
        (estimate.barrier - explicit).abs() < 1e-8,
        "linear {} explicit {explicit}",
        estimate.barrier
    );
}

#[test]
fn rotated_variant_matches_the_symmetry_related_shear() {
    let mut saddle = [[0.0; 3]; 3];
    saddle[0][1] = 12.85;
    saddle[1][0] = 12.85;
    let response = StrainResponse::new(
        0.5,
        ElasticDipole::from_tensor([[0.0; 3]; 3]).unwrap(),
        ElasticDipole::from_tensor(saddle).unwrap(),
    )
    .unwrap()
    .with_point_group(&[rotation_x(0), rotation_x(1), rotation_x(2), rotation_x(3)])
    .unwrap();
    let yx = response.barrier(&Strain::shear_yx(0.02));
    let xz = response.barrier(&Strain::shear_xz(0.02));
    assert!((yx.barrier - xz.barrier).abs() < 1e-12);
    assert_ne!(yx.variant, xz.variant);
    assert!(cubic_rotations().len() == 24);
}

#[test]
fn copper_fixture_needs_a_search_past_the_fold() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benchmarks/strain_response_cu.json");
    let text = std::fs::read_to_string(path).unwrap();
    let response = StrainResponse::from_json(&text)
        .unwrap()
        .with_point_group(&cubic_rotations())
        .unwrap();
    let small = response.barrier(&Strain::shear_yx(0.005));
    assert!(matches!(small.trust, Trust::Linear), "{:?}", small.trust);
    let folded = response.barrier(&Strain::shear_yx(0.02));
    match folded.trust {
        Trust::NeedsSearch(SearchReason::Quadratic {
            estimated_error,
            tolerance,
        }) => {
            assert!((tolerance - LINEAR_FOLD_EV).abs() < 1e-15);
            assert!(estimated_error > LINEAR_FOLD_EV);
        }
        other => panic!("expected the quadratic fold, got {other:?}"),
    }
    let xz = response.barrier(&Strain::shear_xz(0.02));
    assert!((folded.barrier - xz.barrier).abs() < 1e-9);
    assert!(
        (folded.barrier - 0.21690853542407557).abs() < 1e-9,
        "{}",
        folded.barrier
    );
}

#[test]
fn a_strain_or_a_barrier_that_is_not_finite_needs_a_search() {
    let mut saddle = [[0.0; 3]; 3];
    saddle[0][1] = 12.85;
    saddle[1][0] = 12.85;
    let response = StrainResponse::new(
        0.5,
        ElasticDipole::from_tensor([[0.0; 3]; 3]).unwrap(),
        ElasticDipole::from_tensor(saddle).unwrap(),
    )
    .unwrap();
    for gamma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match response.barrier(&Strain::shear_yx(gamma)).trust {
            Trust::NeedsSearch(reason @ SearchReason::Radius { norm, radius }) => {
                assert!(!norm.is_finite(), "norm {norm} at {gamma}");
                assert_eq!(radius, f64::INFINITY);
                assert_eq!(
                    reason.to_string(),
                    format!("strain norm {norm} is not finite")
                );
            }
            other => panic!("strain {gamma}: {other:?}"),
        }
    }
    let falling = response.barrier(&Strain::shear_yx(f64::MAX));
    assert_eq!(falling.barrier, f64::NEG_INFINITY);
    assert!(
        matches!(
            falling.trust,
            Trust::NeedsSearch(SearchReason::BelowFloor { .. })
        ),
        "{:?}",
        falling.trust
    );
    let rising = response.barrier(&Strain::shear_yx(-f64::MAX));
    assert_eq!(rising.barrier, f64::INFINITY);
    match rising.trust {
        Trust::NeedsSearch(SearchReason::Quadratic {
            estimated_error,
            tolerance,
        }) => {
            assert_eq!(estimated_error, f64::INFINITY);
            assert_eq!(tolerance, LINEAR_FOLD_EV);
        }
        other => panic!("rising line: {other:?}"),
    }
}

#[test]
fn json_round_trip_keeps_the_hop_and_the_bound() {
    let response = StrainResponse::new(
        0.4,
        ElasticDipole::from_tensor([[1.0, 0.2, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]).unwrap(),
        ElasticDipole::from_tensor([[1.5, 0.4, 0.0], [0.4, 0.1, 0.0], [0.0, 0.0, 0.0]]).unwrap(),
    )
    .unwrap()
    .with_prefactor(1.0e12, None)
    .unwrap()
    .with_policy(
        TrustPolicy::default()
            .with_radius(0.03)
            .with_quadratic(None)
            .with_error_tolerance(LINEAR_FOLD_EV)
            .with_curvature(CurvatureBound::new(
                -0.2,
                [[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                0.5,
            ))
            .with_floor(0.0),
    )
    .unwrap();
    let again = StrainResponse::from_json(&response.to_json()).unwrap();
    let strain = Strain::shear_yx(0.04);
    let left = response.barrier(&strain);
    let right = again.barrier(&strain);
    assert!((left.barrier - right.barrier).abs() < 1e-12);
    assert_eq!(left.prefactor_hz, right.prefactor_hz);
    assert!(matches!(right.trust, Trust::NeedsSearch(_)));
}

struct Well;

impl PointSurface for Well {
    fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (x, y, z) = (r[0], r[1], r[2]);
        let energy = (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z;
        Ok((energy, array![4.0 * x * (x * x - 1.0), 4.0 * y, 4.0 * z]))
    }
}

#[test]
fn refine_caches_an_index_one_saddle() {
    let response = StrainResponse::new(
        1.0,
        ElasticDipole::from_tensor([[0.0; 3]; 3]).unwrap(),
        ElasticDipole::from_tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).unwrap(),
    )
    .unwrap()
    .with_policy(TrustPolicy::default().with_radius(0.01))
    .unwrap();
    let strain = Strain::shear_yx(0.05);
    assert!(matches!(
        response.barrier(&strain).trust,
        Trust::NeedsSearch(_)
    ));
    let mut response = response;
    let estimate = response
        .refine(
            &strain,
            &Well,
            &SaddleSeed {
                positions: array![0.4, 0.1, -0.05],
                cell: [[6.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 7.0]],
                mode: array![1.0, 0.2, -0.1],
                minimum_energy: 0.0,
            },
            80,
        )
        .unwrap();
    assert!(matches!(estimate.trust, Trust::Explicit));
    assert!(
        (estimate.barrier - 1.0).abs() < 1e-6,
        "{}",
        estimate.barrier
    );
    assert!(matches!(response.barrier(&strain).trust, Trust::Explicit));
}

#[test]
#[allow(clippy::needless_range_loop)]
fn activation_volume_is_the_stress_derivative() {
    let minimum = [[1.0, 0.2, 0.0], [0.2, -0.5, 0.1], [0.0, 0.1, 0.3]];
    let saddle = [[1.4, -0.1, 0.2], [-0.1, 0.2, 0.0], [0.2, 0.0, -0.4]];
    let mut identity = [[0.0; 6]; 6];
    for i in 0..6 {
        identity[i][i] = 1.0;
    }
    let omega = activation_volume(minimum, saddle, &identity).unwrap();
    let response = StrainResponse::new(
        0.4,
        ElasticDipole::from_tensor(minimum).unwrap(),
        ElasticDipole::from_tensor(saddle).unwrap(),
    )
    .unwrap();
    let step = 1e-6;
    let finite = (response.barrier(&Strain::uniaxial_x(step)).barrier - response.barrier0()) / step;
    assert!((finite - omega[0][0]).abs() < 1e-8);
    let mut stiffness = identity;
    stiffness[0][0] = 2.0;
    let compliance = compliance_from_stiffness(&stiffness).unwrap();
    assert!((compliance[0][0] - 0.5).abs() < 1e-12);
    let omega = activation_volume(minimum, saddle, &compliance).unwrap();
    let finite = (response
        .barrier(&Strain::uniaxial_x(compliance[0][0] * step))
        .barrier
        - response.barrier0())
        / step;
    assert!((finite - omega[0][0]).abs() < 1e-8);
}

#[test]
fn vineyard_prefactor_has_one_factor_of_frequency() {
    let mass = 4.0;
    let scale = rgsaddle::angular_scale_rad_s();
    let expected = scale * (1.0_f64 / mass).sqrt() / (2.0 * std::f64::consts::PI);
    let got = vineyard_prefactor(&[1.0], &[], mass).unwrap();
    assert_eq!(got.to_bits(), 0x429c_6fd3_177d_e063);
    assert!((got - expected).abs() / expected < 1e-12);
}

#[test]
fn vineyard_rejects_more_than_one_missing_saddle_mode() {
    let error = vineyard_prefactor(&[1.0, 2.0], &[], 1.0).unwrap_err();
    assert!(error.to_string().contains("exactly one"));
}

#[test]
fn weighted_vineyard_needs_exactly_one_missing_saddle_mode() {
    let too_many = vineyard_prefactor_weighted(&[1.0, 2.0], &[]).unwrap_err();
    assert!(too_many.to_string().contains("exactly one"));
    let equal = vineyard_prefactor_weighted(&[1.0], &[2.0]).unwrap_err();
    assert!(equal.to_string().contains("exactly one"));
    let longer_saddle = vineyard_prefactor_weighted(&[1.0], &[2.0, 3.0]).unwrap_err();
    assert!(longer_saddle.to_string().contains("exactly one"));
    let scale = rgsaddle::angular_scale_rad_s();
    let got = vineyard_prefactor_weighted(&[4.0, 9.0], &[9.0]).unwrap();
    let expected = scale * 2.0 / (2.0 * std::f64::consts::PI);
    assert!((got - expected).abs() / expected < 1e-12);
}

#[test]
fn vineyard_log_mass_cancellation_handles_large_values() {
    let got = vineyard_prefactor(&[1.0e300], &[], 1.0e300).unwrap();
    let expected = rgsaddle::angular_scale_rad_s() / (2.0 * std::f64::consts::PI);
    assert!(got.is_finite());
    assert!((got - expected).abs() / expected < 1.0e-13);
}

#[test]
fn translations_are_left_out_of_the_prefactor() {
    let n = 6;
    let mut vectors = Array2::zeros((n, n));
    for i in 0..n {
        vectors[(i, i)] = 1.0;
    }
    let mut translations = Array2::zeros((1, n));
    translations[(0, 0)] = 1.0;
    let values = [1e-12, -0.2, 0.5, 1.5, 2.0, 3.0];
    let split = split_translational_modes(&values, vectors.view(), translations.view()).unwrap();
    assert_eq!(split.translations, 1);
    assert_eq!(split.negative, vec![-0.2]);
    assert_eq!(split.positive, vec![0.5, 1.5, 2.0, 3.0]);
}

#[test]
fn force_dipole_matches_the_first_moment() {
    let positions = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let forces = [
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    let dipole = ElasticDipole::from_forces(&positions, &forces).unwrap();
    let tensor = dipole.tensor();
    assert!((tensor[0][1] - 2.0).abs() < 1e-12);
    assert!((tensor[1][0] - 2.0).abs() < 1e-12);
}

#[test]
fn weighted_dense_lanczos_and_slq_vineyard_prefactors_agree() {
    use ndarray::{Array1, ArrayView1};
    use rgsaddle::{
        FdHessianAction, FiniteDifference, PointSurface, SaddleError, VineyardConfig,
        mass_weight_atom_hessian, vineyard_prefactor, vineyard_prefactor_dense,
        vineyard_prefactor_dense_matrices, vineyard_prefactor_lanczos, vineyard_prefactor_slq,
        vineyard_prefactor_weighted,
    };

    struct QuadraticSurface {
        stiffness: Vec<f64>,
    }

    impl PointSurface for QuadraticSurface {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let mut e = 0.0;
            let mut g = Array1::zeros(x.len());
            for (i, (&xi, &ki)) in x.iter().zip(&self.stiffness).enumerate() {
                e += 0.5 * ki * xi * xi;
                g[i] = ki * xi;
            }
            Ok((e, g))
        }
    }

    let k_min = vec![2.0, 3.5, 5.0, 7.0, 9.0, 11.0];
    let k_sad = vec![-1.5, 3.5, 5.0, 7.0, 9.0, 11.0];
    let atom_masses = [63.546, 26.9815385];
    let dof_masses = [
        atom_masses[0],
        atom_masses[0],
        atom_masses[0],
        atom_masses[1],
        atom_masses[1],
        atom_masses[1],
    ];

    let mut h_min = Array2::zeros((6, 6));
    let mut h_sad = Array2::zeros((6, 6));
    for i in 0..6 {
        h_min[(i, i)] = k_min[i];
        h_sad[(i, i)] = k_sad[i];
    }

    let d_min = mass_weight_atom_hessian(h_min.view(), &atom_masses).unwrap();
    let d_sad = mass_weight_atom_hessian(h_sad.view(), &atom_masses).unwrap();
    assert!((d_min[(0, 0)] - 2.0 / 63.546).abs() < 1e-12);
    assert!((d_sad[(3, 3)] - 7.0 / 26.9815385).abs() < 1e-12);

    let cfg = VineyardConfig::default();
    let r_mat =
        vineyard_prefactor_dense_matrices(h_min.view(), h_sad.view(), &dof_masses, &cfg).unwrap();

    let min_surf = QuadraticSurface {
        stiffness: k_min.clone(),
    };
    let sad_surf = QuadraticSurface {
        stiffness: k_sad.clone(),
    };
    let x0 = Array1::zeros(6);
    let r_dense = vineyard_prefactor_dense(
        &min_surf,
        x0.view(),
        &sad_surf,
        x0.view(),
        &dof_masses,
        &cfg,
    )
    .unwrap();
    assert!((r_dense.prefactor_hz - r_mat.prefactor_hz).abs() / r_mat.prefactor_hz < 1e-8);
    assert_eq!(r_dense.evaluations, 2 * 12);

    let mut min_op =
        rgsaddle::fd_hessian_from_surface(&min_surf, x0.clone(), 1.0e-3, FiniteDifference::Central)
            .unwrap()
            .with_masses_amu(&dof_masses)
            .unwrap();
    let mut sad_op =
        rgsaddle::fd_hessian_from_surface(&sad_surf, x0.clone(), 1.0e-3, FiniteDifference::Central)
            .unwrap()
            .with_masses_amu(&dof_masses)
            .unwrap();
    let r_lanczos =
        vineyard_prefactor_lanczos(&mut min_op, &mut sad_op, 1.0e-8, 1.0e-4, 1.0e-10, 17).unwrap();
    assert!((r_lanczos.prefactor_hz - r_mat.prefactor_hz).abs() / r_mat.prefactor_hz < 1e-8);

    let mut min_op_slq = FdHessianAction::new(
        x0.clone(),
        |x| Ok(&Array1::from_vec(k_min.clone()) * &x),
        1.0e-3,
        FiniteDifference::Central,
    )
    .unwrap()
    .with_masses_amu(&dof_masses)
    .unwrap();
    let sad_op_slq = FdHessianAction::new(
        x0,
        |x| Ok(&Array1::from_vec(k_sad.clone()) * &x),
        1.0e-3,
        FiniteDifference::Central,
    )
    .unwrap()
    .with_masses_amu(&dof_masses)
    .unwrap();
    let r_slq =
        vineyard_prefactor_slq(&mut min_op_slq, sad_op_slq, 8, 6, 9, 12, 1.0e-8, 1.0e-4).unwrap();
    assert!((r_slq.prefactor_hz - r_mat.prefactor_hz).abs() / r_mat.prefactor_hz < 1e-5);

    // Uniform mass matches legacy scalar-mass helper.
    let uniform = [63.546; 6];
    let r_uni =
        vineyard_prefactor_dense_matrices(h_min.view(), h_sad.view(), &uniform, &cfg).unwrap();
    let legacy = vineyard_prefactor(&k_min, &k_sad[1..], 63.546).unwrap();
    assert!((r_uni.prefactor_hz - legacy).abs() / legacy < 1e-12);
    let weighted = vineyard_prefactor_weighted(
        &k_min.iter().map(|v| v / 63.546).collect::<Vec<_>>(),
        &k_sad[1..].iter().map(|v| v / 63.546).collect::<Vec<_>>(),
    )
    .unwrap();
    assert!((weighted - legacy).abs() / legacy < 1e-12);
}

#[test]
fn finite_difference_and_block_lanczos_agree_on_rotated_hessians() {
    use rgsaddle::{
        FiniteDifference, VineyardConfig, dense_hessian, fd_hessian_from_surface,
        vineyard_prefactor_dense_matrices, vineyard_prefactor_lanczos,
    };

    #[derive(Clone)]
    struct MatrixSurface {
        hessian: Array2<f64>,
    }

    impl PointSurface for MatrixSurface {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let gradient = self.hessian.dot(&x);
            Ok((0.5 * x.dot(&gradient), gradient))
        }
    }

    fn random_orthogonal(n: usize) -> Array2<f64> {
        let mut state = 0xA076_1D64_78BD_642F_u64;
        let mut q = Array2::<f64>::zeros((n, n));
        for col in 0..n {
            let mut v = Array1::<f64>::zeros(n);
            for value in &mut v {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                *value = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) as f64 / u64::MAX as f64) - 0.5;
            }
            for prior in 0..col {
                let projection = v.dot(&q.column(prior));
                v.scaled_add(-projection, &q.column(prior));
            }
            let norm = v.dot(&v).sqrt();
            v /= norm;
            q.column_mut(col).assign(&v);
        }
        q
    }

    fn rotated(q: &Array2<f64>, eigenvalues: &[f64]) -> Array2<f64> {
        let diagonal = Array2::from_diag(&Array1::from_vec(eigenvalues.to_vec()));
        q.dot(&diagonal).dot(&q.t())
    }

    let n = 6;
    let q = random_orthogonal(n);
    let x = Array1::from_vec(vec![0.2, -0.4, 0.1, 0.3, -0.2, 0.5]);
    for eigenvalues in [
        vec![1.0, 2.0, 4.0, 7.0, 11.0, 16.0],
        vec![-3.0, 1.0, 2.0, 4.0, 7.0, 9.0],
        vec![-3.0, -1.0, 2.0, 4.0, 7.0, 9.0],
    ] {
        let hessian = rotated(&q, &eigenvalues);
        let surface = MatrixSurface {
            hessian: hessian.clone(),
        };
        let (finite, _) =
            dense_hessian(&surface, x.view(), 1.0e-4, FiniteDifference::Central).unwrap();
        assert!(
            finite
                .iter()
                .zip(hessian.iter())
                .all(|(left, right)| (left - right).abs() < 1.0e-10)
        );
        let mut action =
            fd_hessian_from_surface(&surface, x.clone(), 1.0e-4, FiniteDifference::Central)
                .unwrap();
        let spectrum = rgsaddle::lanczos_lowest_modes(&mut action, n, n, 1.0e-10, 23).unwrap();
        for (actual, expected) in spectrum.eigenvalues.iter().zip(&eigenvalues) {
            assert!((actual - expected).abs() < 1.0e-9);
        }
    }

    let min_hessian = rotated(&q, &[2.0, 3.0, 5.0, 7.0, 11.0, 13.0]);
    let saddle_hessian = rotated(&q, &[-1.5, 3.0, 5.0, 7.0, 11.0, 13.0]);
    let masses = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0];
    let config = VineyardConfig::default();
    let dense = vineyard_prefactor_dense_matrices(
        min_hessian.view(),
        saddle_hessian.view(),
        &masses,
        &config,
    )
    .unwrap();
    let min_surface = MatrixSurface {
        hessian: min_hessian,
    };
    let saddle_surface = MatrixSurface {
        hessian: saddle_hessian,
    };
    let mut min_action =
        fd_hessian_from_surface(&min_surface, x.clone(), 1.0e-4, FiniteDifference::Central)
            .unwrap()
            .with_masses_amu(&masses)
            .unwrap();
    let mut saddle_action =
        fd_hessian_from_surface(&saddle_surface, x, 1.0e-4, FiniteDifference::Central)
            .unwrap()
            .with_masses_amu(&masses)
            .unwrap();
    let lanczos = vineyard_prefactor_lanczos(
        &mut min_action,
        &mut saddle_action,
        config.positive_tol,
        config.negative_tol,
        1.0e-10,
        31,
    )
    .unwrap();
    assert!((lanczos.prefactor_hz - dense.prefactor_hz).abs() / dense.prefactor_hz < 1.0e-9);

    let degenerate = rotated(&q, &[-2.0, -2.0, 3.0, 5.0, 7.0, 11.0]);
    let dense_error = vineyard_prefactor_dense_matrices(
        rotated(&q, &[2.0, 3.0, 4.0, 5.0, 7.0, 11.0]).view(),
        degenerate.view(),
        &[1.0; 6],
        &config,
    )
    .unwrap_err();
    assert!(dense_error.to_string().contains("found 2 negative mode"));
    let minimum = MatrixSurface {
        hessian: rotated(&q, &[2.0, 3.0, 4.0, 5.0, 7.0, 11.0]),
    };
    let saddle = MatrixSurface {
        hessian: degenerate,
    };
    let mut min_action = fd_hessian_from_surface(
        &minimum,
        Array1::zeros(n),
        1.0e-4,
        FiniteDifference::Central,
    )
    .unwrap();
    let mut saddle_action =
        fd_hessian_from_surface(&saddle, Array1::zeros(n), 1.0e-4, FiniteDifference::Central)
            .unwrap();
    let lanczos_error = vineyard_prefactor_lanczos(
        &mut min_action,
        &mut saddle_action,
        config.positive_tol,
        config.negative_tol,
        1.0e-10,
        37,
    )
    .unwrap_err();
    assert!(lanczos_error.to_string().contains("found 2 negative mode"));
}

/// Six atoms on a ring with springs between them and to a surface. At the
/// saddle its breathing mode has a negative curvature.
fn breathing_ring() -> (Array2<f64>, Array2<f64>) {
    let angle = |i: usize| std::f64::consts::TAU * i as f64 / 6.0;
    let mut min = Array2::eye(18) * 0.05;
    for i in 0..6 {
        for j in 0..i {
            let spring = [1.0, 0.3, 0.1][(i - j).min(6 - (i - j)) - 1];
            let line = [
                angle(i).cos() - angle(j).cos(),
                angle(i).sin() - angle(j).sin(),
            ];
            let length2 = line[0] * line[0] + line[1] * line[1];
            for a in 0..2 {
                for b in 0..2 {
                    let v = spring * line[a] * line[b] / length2;
                    min[(3 * i + a, 3 * i + b)] += v;
                    min[(3 * j + a, 3 * j + b)] += v;
                    min[(3 * i + a, 3 * j + b)] -= v;
                    min[(3 * j + a, 3 * i + b)] -= v;
                }
            }
        }
    }
    let out = Array1::from_shape_fn(18, |c| {
        [angle(c / 3).cos(), angle(c / 3).sin(), 0.0][c % 3] / 6f64.sqrt()
    });
    let change = -0.2 - out.dot(&min.dot(&out));
    let sad = Array2::from_shape_fn((18, 18), |(i, j)| min[(i, j)] + change * out[i] * out[j]);
    (min, sad)
}

struct FullMatrix(Array2<f64>);

impl rgsaddle::HessianAction for FullMatrix {
    fn dim(&self) -> usize {
        self.0.nrows()
    }

    fn apply(&mut self, x: ArrayView1<f64>) -> Result<Array1<f64>, SaddleError> {
        Ok(self.0.dot(&x))
    }
}

#[test]
fn a_rate_needs_a_finished_search_for_the_unstable_mode() {
    use rgsaddle::strain_rate::vineyard_prefactor_slq;
    let (min, sad) = breathing_ring();
    for start in 0..60 {
        let rate = |limit| {
            vineyard_prefactor_slq(
                &mut FullMatrix(min.clone()),
                FullMatrix(sad.clone()),
                8,
                18,
                start,
                limit,
                1e-10,
                1e-6,
            )
        };
        let report = rate(18).unwrap();
        assert!((report.unstable_eigenvalue + 0.2).abs() < 1e-10);
        let error = rate(10).unwrap_err().to_string();
        for part in [
            "not certain",
            "after 10 Hessian products",
            "limit `saddle_mode_iters` 10",
            "error reached",
            "tolerance `saddle_mode_tol` 1.0e-10",
        ] {
            assert!(error.contains(part), "start {start}: {error}");
        }
    }
}
