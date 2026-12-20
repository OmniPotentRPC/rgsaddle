//! Integration tests for `rgdesc-core` v0.2.0 isometric-graph Levi-Civita
//! Riemannian geometry in `rgsaddle::descriptor_band` (`DescriptorChart` and
//! `DescriptorBandSession::with_geodesic_retraction`).

#![cfg(feature = "descriptor-core")]

use std::f64::consts::PI;
use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2};
use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, DescError, Descriptor, DescriptorSchema,
    MorsePairConfig, MorsePairDescriptor, SoapConfig, SoapDescriptor, SystemView,
};
use rgmin::{FireKind, Method};
use rgsaddle::band::{BandSurface, Cell};
use rgsaddle::descriptor_band::{
    DescriptorBandSession, DescriptorChart, DescriptorMetricConfig, DescriptorSpaceOptimizer,
};
use rgsaddle::error::SaddleError;
use rgsaddle::{PointSurface, RelaxConfig, relax_to_tolerance};
use rgsafemath_core::{dot2, unit_roundoff};

/// Exact pair-potential evaluation for an isolated reduced-unit Lennard-Jones
/// cluster (\(\varepsilon = \sigma = 1\)).
fn lj_eval_single(x: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
    let n = x.len() / 3;
    let mut energy = 0.0_f64;
    let mut grad = Array1::<f64>::zeros(x.len());
    for i in 0..n {
        for j in (i + 1)..n {
            let d = [
                x[3 * i] - x[3 * j],
                x[3 * i + 1] - x[3 * j + 1],
                x[3 * i + 2] - x[3 * j + 2],
            ];
            let s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if !(s.is_finite() && s > 0.0) {
                return Err(SaddleError::NonFinite("Lennard-Jones overlap"));
            }
            let inv = 1.0 / s;
            let inv3 = inv * inv * inv;
            let inv6 = inv3 * inv3;
            energy += 4.0 * (inv6 - inv3);
            let slope = 4.0 * (-6.0 * inv6 * inv + 3.0 * inv3 * inv);
            for ax in 0..3 {
                let comp = 2.0 * slope * d[ax];
                grad[3 * i + ax] += comp;
                grad[3 * j + ax] -= comp;
            }
        }
    }
    Ok((energy, grad))
}

/// Exact analytic Euclidean Hessian-vector product \((\nabla^2 E_{\mathrm{LJ}}(x)) v\).
fn lj_hvp(x: ArrayView1<'_, f64>, v: &[f64]) -> Vec<f64> {
    let n = x.len() / 3;
    let mut out = vec![0.0_f64; x.len()];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = [
                x[3 * i] - x[3 * j],
                x[3 * i + 1] - x[3 * j + 1],
                x[3 * i + 2] - x[3 * j + 2],
            ];
            let dv = [
                v[3 * i] - v[3 * j],
                v[3 * i + 1] - v[3 * j + 1],
                v[3 * i + 2] - v[3 * j + 2],
            ];
            let s = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let inv = 1.0 / s;
            let inv2 = inv * inv;
            let inv4 = inv2 * inv2;
            let inv5 = inv4 * inv;
            let inv7 = inv4 * inv2 * inv;
            let inv8 = inv4 * inv4;
            let vp = 4.0 * (-6.0 * inv7 + 3.0 * inv4);
            let vpp = 4.0 * (42.0 * inv8 - 12.0 * inv5);
            let d_dot_dv = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
            let c1 = 2.0 * vp;
            let c2 = 4.0 * vpp * d_dot_dv;
            for ax in 0..3 {
                let h_ax = c1 * dv[ax] + c2 * d[ax];
                out[3 * i + ax] += h_ax;
                out[3 * j + ax] -= h_ax;
            }
        }
    }
    out
}

struct LjClusterSurface;

impl PointSurface for LjClusterSurface {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        lj_eval_single(x)
    }
}

impl BandSurface for LjClusterSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for i in 0..positions.nrows() {
            let (e, g) = lj_eval_single(positions.row(i))?;
            energies[i] = e;
            gradients.row_mut(i).assign(&g);
        }
        Ok(())
    }
}

/// Center a flat `3 * n_atoms` configuration at its geometric centroid.
fn center_positions(x: ArrayView1<'_, f64>) -> Array1<f64> {
    let n = x.len() / 3;
    let mut com = [0.0_f64; 3];
    for a in 0..n {
        for ax in 0..3 {
            com[ax] += x[3 * a + ax];
        }
    }
    for c in &mut com {
        *c /= n as f64;
    }
    let mut out = Array1::<f64>::zeros(x.len());
    for a in 0..n {
        for ax in 0..3 {
            out[3 * a + ax] = x[3 * a + ax] - com[ax];
        }
    }
    out
}

/// Rotate every 3D atom triple by `angle_rad` around `axis` (Rodrigues formula).
fn rotate_3d(x: ArrayView1<'_, f64>, axis: [f64; 3], angle_rad: f64) -> Array1<f64> {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let k = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let (s, c) = angle_rad.sin_cos();
    let one_m_c = 1.0 - c;
    let n = x.len() / 3;
    let mut out = Array1::<f64>::zeros(x.len());
    for a in 0..n {
        let p = [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        let k_dot_p = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
        let cross = [
            k[1] * p[2] - k[2] * p[1],
            k[2] * p[0] - k[0] * p[2],
            k[0] * p[1] - k[1] * p[0],
        ];
        for ax in 0..3 {
            out[3 * a + ax] = p[ax] * c + cross[ax] * s + k[ax] * k_dot_p * one_m_c;
        }
    }
    out
}

/// Rigid E(3) transformation `R(axis, angle_rad) * x + shift`.
fn rigid_transform(
    x: ArrayView1<'_, f64>,
    axis: [f64; 3],
    angle_rad: f64,
    shift: [f64; 3],
) -> Array1<f64> {
    let mut out = rotate_3d(x, axis, angle_rad);
    let n = out.len() / 3;
    for a in 0..n {
        for ax in 0..3 {
            out[3 * a + ax] += shift[ax];
        }
    }
    out
}

fn min_pair_distance(x: ArrayView1<'_, f64>) -> f64 {
    let n = x.len() / 3;
    let mut dmin = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[3 * i] - x[3 * j];
            let dy = x[3 * i + 1] - x[3 * j + 1];
            let dz = x[3 * i + 2] - x[3 * j + 2];
            dmin = dmin.min((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    dmin
}

fn make_soap_descriptor() -> Arc<dyn Descriptor> {
    Arc::new(
        SoapDescriptor::new(SoapConfig {
            cutoff: 3.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![18],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .expect("valid SOAP config"),
    )
}

fn make_ace_descriptor() -> Arc<dyn Descriptor> {
    Arc::new(
        AceDescriptor::new(AceConfig {
            cutoff: 3.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![18],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .expect("valid ACE config"),
    )
}

fn make_morse_descriptor() -> Arc<dyn Descriptor> {
    Arc::new(
        MorsePairDescriptor::new(MorsePairConfig {
            r_eq: 2.0_f64.powf(1.0 / 6.0),
            ..Default::default()
        })
        .expect("valid Morse config"),
    )
}

fn descriptor_suite() -> [(&'static str, Arc<dyn Descriptor>); 3] {
    [
        ("SOAP", make_soap_descriptor()),
        ("ACE", make_ace_descriptor()),
        ("Morse", make_morse_descriptor()),
    ]
}

/// Asymmetric 4-atom Lennard-Jones configuration near the regular tetrahedron
/// (all 6 pair lengths distinct around \(r_{\mathrm{eq}} = 2^{1/6}\)).
fn distorted_lj4() -> Array1<f64> {
    center_positions(
        Array1::from_vec(vec![
            0.00, 0.00, 0.00, 1.15, 0.04, -0.02, 0.54, 1.01, 0.07, 0.59, 0.33, 0.96,
        ])
        .view(),
    )
}

/// Relaxed regular 4-atom LJ tetrahedron centered at the origin.
fn relaxed_lj4() -> Array1<f64> {
    let seed = distorted_lj4();
    let quench = RelaxConfig::default()
        .with_force_tol(1e-7)
        .with_max_steps(2_000)
        .with_max_atom_move(0.05)
        .with_initial_step(0.05);
    let cell = [[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]];
    let relaxed = relax_to_tolerance(&LjClusterSurface, seed, cell, &quench)
        .expect("LJ4 tetrahedron relaxes")
        .positions;
    center_positions(relaxed.view())
}

/// Relaxed LJ7 pentagonal bipyramid (\(D_{5h}\), global minimum \(E \approx -16.505384\)),
/// centered at the origin.
fn lj7_d5h_relaxed() -> Array1<f64> {
    let bond = 2.0_f64.powf(1.0 / 6.0);
    let radius = bond / (2.0 * (PI / 5.0).sin());
    let height = (bond * bond - radius * radius).sqrt();
    let mut x = Array1::<f64>::zeros(21);
    x[2] = height;
    x[5] = -height;
    for vertex in 0..5 {
        let angle = 2.0 * PI * (vertex as f64) / 5.0;
        let base = 6 + 3 * vertex;
        x[base] = radius * angle.cos();
        x[base + 1] = radius * angle.sin();
    }
    let quench = RelaxConfig::default()
        .with_force_tol(1e-7)
        .with_max_steps(4_000)
        .with_max_atom_move(0.05)
        .with_initial_step(0.05);
    let cell = [[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]];
    let relaxed = relax_to_tolerance(&LjClusterSurface, x, cell, &quench)
        .expect("LJ7 D5h relaxes")
        .positions;
    center_positions(relaxed.view())
}

/// Relaxed LJ7 capped octahedron (\(C_{3v}\), second minimum \(E \approx -15.935043\))
/// in exact diamond-square-diamond atom correspondence with [`lj7_d5h_relaxed`],
/// centered at the origin.
fn lj7_c3v_relaxed() -> Array1<f64> {
    let a = 2.0_f64.powf(1.0 / 6.0) / 2.0_f64.sqrt();
    let x = Array1::from_vec(vec![
        0.0, 0.0, a, // atom 0: +z octahedron apex
        0.0, 0.0, -a, // atom 1: -z octahedron apex
        a, 0.0, 0.0, // atom 2: +x octahedron vertex
        0.0, a, 0.0, // atom 3: +y octahedron vertex
        -a, a, a, // atom 4: cap on face (0, 3, 5)
        -a, 0.0, 0.0, // atom 5: -x octahedron vertex
        0.0, -a, 0.0, // atom 6: -y octahedron vertex
    ]);
    let quench = RelaxConfig::default()
        .with_force_tol(1e-7)
        .with_max_steps(4_000)
        .with_max_atom_move(0.05)
        .with_initial_step(0.05);
    let cell = [[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]];
    let relaxed = relax_to_tolerance(&LjClusterSurface, x, cell, &quench)
        .expect("LJ7 C3v relaxes")
        .positions;
    center_positions(relaxed.view())
}

#[test]
fn descriptor_chart_levi_civita_geometry_soap_ace_morse() {
    let pos = distorted_lj4();
    let species = Some(vec![18u32; 4]);
    let u = Array1::from_vec(vec![
        0.12, -0.08, 0.05, -0.09, 0.14, -0.04, 0.06, -0.11, 0.13, -0.09, 0.05, -0.14,
    ]);
    let v = Array1::from_vec(vec![
        -0.07, 0.11, -0.06, 0.13, -0.05, 0.09, -0.08, 0.04, -0.12, 0.02, -0.10, 0.09,
    ]);
    let eps = 2.0 * unit_roundoff();
    let tol = eps.powf(2.0 / 3.0);

    for (label, desc) in descriptor_suite() {
        let chart = DescriptorChart::new(Arc::clone(&desc), 4, species.clone(), None)
            .expect("isolated DescriptorChart");
        assert!(
            chart.supports_second_order(),
            "{label}: supports_second_order must be true"
        );

        // 1. PullbackMetric: isolated horizontal dimension 3N - 6 = 6, OAS shrinkage, unit-trace.
        let m_oas = chart
            .pullback_metric(pos.view(), 0.0, false)
            .expect("OAS metric");
        assert_eq!(m_oas.free_dim(), 6, "{label}: 4-atom isolated k = 3*4 - 6");
        assert!(
            m_oas.oas_rho().is_some(),
            "{label}: damping == 0 must select OAS"
        );

        let m_unit = chart
            .pullback_metric(pos.view(), 0.0, true)
            .expect("unit-trace OAS metric");
        let k = m_unit.free_dim();
        let g = m_unit.gram_lambda();
        let mean_diag: f64 = (0..k).map(|i| g[i * k + i]).sum::<f64>() / (k as f64);
        assert!(
            (mean_diag - 1.0).abs() < tol,
            "{label}: unit_trace mean diag mismatch: {mean_diag}"
        );

        // Periodic cell removes only 3 translations -> k = 3N - 3 = 9.
        let pbc_cell = Cell([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        let pbc_chart = DescriptorChart::new(Arc::clone(&desc), 4, species.clone(), Some(pbc_cell))
            .expect("periodic DescriptorChart");
        let m_pbc = pbc_chart
            .pullback_metric(pos.view(), 0.0, true)
            .expect("periodic pullback metric");
        assert_eq!(m_pbc.free_dim(), 9, "{label}: periodic k = 3*4 - 3");

        // Freezing atom 0 locks its 3 coordinates -> k = 3*(4 - 1) = 9.
        let frozen_chart = DescriptorChart::new(Arc::clone(&desc), 4, species.clone(), None)
            .expect("chart")
            .with_frozen_atoms(&[true, false, false, false])
            .expect("frozen atom mask");
        let m_frz = frozen_chart
            .pullback_metric(pos.view(), 0.0, true)
            .expect("frozen pullback metric");
        assert_eq!(m_frz.free_dim(), 9, "{label}: frozen atom k = 9");
        let frz_step = frozen_chart
            .curvature_adaptive_step(pos.view(), u.view(), 0.0, true)
            .expect("frozen curvature_adaptive_step");
        assert_eq!(
            &frz_step.retraction.displacement[0..3],
            [0.0_f64; 3].as_slice(),
            "{label}: frozen atom moved during geodesic retraction"
        );

        // 2. Curvature-adaptive geodesic retraction: large step clips cleanly; tiny step unclipped.
        //    Test both parameter-free OAS (`damping = 0.0, unit_trace = false`, matching
        //    `DescriptorBandSession::assemble_interior`) and explicit unit-trace damping
        //    (`damping = 1e-2, unit_trace = true`).
        let big_u = &u * 8.0;
        for (mode, damping, unit_trace) in [
            ("OAS", 0.0_f64, false),
            ("unit-trace lambda=1e-2", 1e-2_f64, true),
        ] {
            let big_ret = chart
                .curvature_adaptive_step(pos.view(), big_u.view(), damping, unit_trace)
                .expect("large curvature_adaptive_step");
            assert!(big_ret.step_scale > 0.0 && big_ret.step_scale <= 1.0);
            // Four free atoms give k = 3*4-6 = 6 and P = N(N-1)/2 = 6 OAS
            // samples. On this Morse chart the unclamped OAS coefficient is
            // about 4.07, so rho clamps to 1, W_eff is 0 and the immersion
            // sqrt(W_eff) Phi(x) is identically 0. The remaining immersion
            // is linear in x, normal curvature is 0 and
            // t_eff = min(1, 1/(kappa ||v||), 2/eta) stays 1. SOAP and ACE
            // keep a curved immersion, so the same step still clips.
            if label == "Morse" && mode == "OAS" {
                assert_eq!(
                    big_ret.step_scale.to_bits(),
                    1.0_f64.to_bits(),
                    "{label} ({mode}): saturated OAS scale {:e}",
                    big_ret.step_scale
                );
                assert!(
                    !big_ret.clipped_by_curvature,
                    "{label} ({mode}): saturated OAS must not clip"
                );
                assert_eq!(
                    big_ret.kappa_normal.to_bits(),
                    0.0_f64.to_bits(),
                    "{label} ({mode}): saturated OAS normal curvature {:e}",
                    big_ret.kappa_normal
                );
            } else {
                assert!(
                    big_ret.clipped_by_curvature && big_ret.step_scale < 1.0,
                    "{label} ({mode}): large step must clip by curvature (scale={})",
                    big_ret.step_scale
                );
            }
            assert!(
                big_ret.kappa_normal * big_ret.retraction.velocity_metric_norm <= 1.0 + tol,
                "{label} ({mode}): normal deflection exceeded 1"
            );
            assert!(
                big_ret.retraction.acceleration_ratio <= 2.0 + tol,
                "{label} ({mode}): geodesic acceleration ratio exceeded 2"
            );

            let tiny_u = &u * 1e-4;
            let tiny_ret = chart
                .curvature_adaptive_step(pos.view(), tiny_u.view(), damping, unit_trace)
                .expect("tiny curvature_adaptive_step");
            assert!(
                !tiny_ret.clipped_by_curvature && (tiny_ret.step_scale - 1.0).abs() <= eps,
                "{label} ({mode}): tiny step should not clip"
            );
        }

        // 3. Levi-Civita parallel transport: exact torsion-free symmetry Gamma[u, v] == Gamma[v, u].
        let pt_uv = chart
            .parallel_transport(pos.view(), u.view(), v.view(), 0.0)
            .expect("parallel_transport(u, v)");
        let pt_vu = chart
            .parallel_transport(pos.view(), v.view(), u.view(), 0.0)
            .expect("parallel_transport(v, u)");
        let u_h = m_oas
            .project_horizontal(u.as_slice().unwrap())
            .expect("u_h");
        let v_h = m_oas
            .project_horizontal(v.as_slice().unwrap())
            .expect("v_h");
        let gamma_uv: Vec<f64> = v_h
            .iter()
            .zip(pt_uv.iter())
            .map(|(&vh, &p)| vh - p)
            .collect();
        let gamma_vu: Vec<f64> = u_h
            .iter()
            .zip(pt_vu.iter())
            .map(|(&uh, &p)| uh - p)
            .collect();
        let max_torsion = gamma_uv
            .iter()
            .zip(gamma_vu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_torsion < 1e-11,
            "{label}: Levi-Civita torsion non-zero: {max_torsion:.3e}"
        );

        // 4. Normal curvature & tangent-projection orthogonality of II.
        let nc = chart
            .normal_curvature(pos.view(), u.view(), 0.0)
            .expect("normal_curvature");
        assert!(nc.kappa_normal.is_finite() && nc.kappa_normal >= 0.0);
        let ii_res = m_oas
            .tangent_projection_residual(&nc.second_fundamental_form)
            .expect("tangent_projection_residual");
        let max_ii_res = ii_res.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_ii_res < 1e-11,
            "{label}: J_tilde^T II_tilde residual = {max_ii_res:.3e}"
        );

        // 5. Intrinsic scalar curvature via Gauss equation.
        let sc = chart
            .scalar_curvature(pos.view(), 0.0)
            .expect("scalar_curvature");
        assert_eq!(sc.free_dim, 6);
        assert!(sc.scalar_curvature.is_finite());
        assert!(sc.mean_curvature_norm.is_finite() && sc.mean_curvature_norm >= 0.0);
        assert!(sc.frobenius_ii_sq.is_finite() && sc.frobenius_ii_sq >= 0.0);
        let expected_mean_k = sc.scalar_curvature / ((sc.free_dim * (sc.free_dim - 1)) as f64);
        assert!(
            (sc.mean_sectional_curvature - expected_mean_k).abs()
                <= tol * (1.0 + expected_mean_k.abs()),
            "{label}: mean sectional curvature identity mismatch"
        );
    }
}

#[test]
fn descriptor_chart_e3_rotational_invariance_15_and_45_deg() {
    let pos = distorted_lj4();
    let species = Some(vec![18u32; 4]);
    let disp = Array1::from_vec(vec![
        0.15, -0.10, 0.08, -0.12, 0.16, -0.06, 0.09, -0.14, 0.11, -0.12, 0.08, -0.13,
    ]);
    let vec = Array1::from_vec(vec![
        -0.06, 0.13, -0.05, 0.11, -0.07, 0.10, -0.09, 0.03, -0.11, 0.04, -0.09, 0.06,
    ]);
    let axis = [1.0_f64, 2.0, -1.0];
    let shift = [3.5_f64, -2.2, 4.7];

    for (label, desc) in descriptor_suite() {
        let chart = DescriptorChart::new(Arc::clone(&desc), 4, species.clone(), None)
            .expect("DescriptorChart");

        for damping in [0.0_f64, 1e-2] {
            let unit_trace = damping > 0.0;
            let ref_nc = chart
                .normal_curvature(pos.view(), disp.view(), damping)
                .expect("ref normal_curvature");
            let ref_sc = chart
                .scalar_curvature(pos.view(), damping)
                .expect("ref scalar_curvature");
            let ref_ret = chart
                .curvature_adaptive_step(pos.view(), disp.view(), damping, unit_trace)
                .expect("ref curvature_adaptive_step");
            let ref_pt = chart
                .parallel_transport(pos.view(), disp.view(), vec.view(), damping)
                .expect("ref parallel_transport");

            for deg in [15.0_f64, 45.0] {
                let rad = deg.to_radians();
                let pos_rot = rigid_transform(pos.view(), axis, rad, shift);
                let disp_rot = rotate_3d(disp.view(), axis, rad);
                let vec_rot = rotate_3d(vec.view(), axis, rad);

                let nc_rot = chart
                    .normal_curvature(pos_rot.view(), disp_rot.view(), damping)
                    .expect("rot normal_curvature");
                assert!(
                    (nc_rot.kappa_normal - ref_nc.kappa_normal).abs()
                        <= 1e-9 * (1.0 + ref_nc.kappa_normal.abs()),
                    "{label} (damping={damping}, {deg} deg): kappa_normal drift {} vs {}",
                    nc_rot.kappa_normal,
                    ref_nc.kappa_normal
                );
                assert!(
                    (nc_rot.geodesic_acceleration_ratio - ref_nc.geodesic_acceleration_ratio).abs()
                        <= 1e-9 * (1.0 + ref_nc.geodesic_acceleration_ratio.abs()),
                    "{label} (damping={damping}, {deg} deg): eta drift"
                );

                let sc_rot = chart
                    .scalar_curvature(pos_rot.view(), damping)
                    .expect("rot scalar_curvature");
                assert!(
                    (sc_rot.scalar_curvature - ref_sc.scalar_curvature).abs()
                        <= 1e-9 * (1.0 + ref_sc.scalar_curvature.abs()),
                    "{label} (damping={damping}, {deg} deg): scalar curvature drift {} vs {}",
                    sc_rot.scalar_curvature,
                    ref_sc.scalar_curvature
                );

                let ret_rot = chart
                    .curvature_adaptive_step(pos_rot.view(), disp_rot.view(), damping, unit_trace)
                    .expect("rot curvature_adaptive_step");
                assert!(
                    (ret_rot.step_scale - ref_ret.step_scale).abs() <= 1e-10,
                    "{label} (damping={damping}, {deg} deg): step_scale drift {} vs {}",
                    ret_rot.step_scale,
                    ref_ret.step_scale
                );
                let expected_disp = rotate_3d(
                    ArrayView1::from(ref_ret.retraction.displacement.as_slice()),
                    axis,
                    rad,
                );
                let max_disp_diff = ret_rot
                    .retraction
                    .displacement
                    .iter()
                    .zip(expected_disp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_disp_diff <= 1e-10,
                    "{label} (damping={damping}, {deg} deg): geodesic retraction not E(3)-equivariant: {max_disp_diff:.3e}"
                );

                let pt_rot = chart
                    .parallel_transport(pos_rot.view(), disp_rot.view(), vec_rot.view(), damping)
                    .expect("rot parallel_transport");
                let expected_pt = rotate_3d(ref_pt.view(), axis, rad);
                let max_pt_diff = pt_rot
                    .iter()
                    .zip(expected_pt.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_pt_diff <= 1e-10,
                    "{label} (damping={damping}, {deg} deg): parallel transport not E(3)-equivariant: {max_pt_diff:.3e}"
                );
            }
        }
    }
}

#[test]
fn descriptor_chart_riemannian_hvp_exact_metric_symmetry() {
    let pos = distorted_lj4();
    let species = Some(vec![18u32; 4]);
    let (_, grad) = lj_eval_single(pos.view()).expect("LJ4 eval");

    let raw_u = [
        0.18, -0.07, 0.05, -0.11, 0.15, -0.09, 0.04, -0.13, 0.12, -0.11, 0.05, -0.08,
    ];
    let raw_v = [
        -0.09, 0.14, -0.04, 0.16, -0.06, 0.11, -0.12, 0.05, -0.15, 0.05, -0.13, 0.08,
    ];

    for (label, desc) in descriptor_suite() {
        let chart = DescriptorChart::new(Arc::clone(&desc), 4, species.clone(), None)
            .expect("DescriptorChart");

        for (damping, unit_trace) in [(0.0, false), (0.0, true), (1e-2, false), (1e-2, true)] {
            let metric = chart
                .pullback_metric(pos.view(), damping, unit_trace)
                .expect("pullback_metric");
            let u_h = metric.project_horizontal(&raw_u).expect("u_h");
            let v_h = metric.project_horizontal(&raw_v).expect("v_h");
            let euclid_hu = Array1::from_vec(lj_hvp(pos.view(), &u_h));
            let euclid_hv = Array1::from_vec(lj_hvp(pos.view(), &v_h));

            let rhess_u = chart
                .riemannian_hvp(
                    pos.view(),
                    grad.view(),
                    euclid_hu.view(),
                    ArrayView1::from(u_h.as_slice()),
                    damping,
                    unit_trace,
                )
                .expect("riemannian_hvp(u)");
            let rhess_v = chart
                .riemannian_hvp(
                    pos.view(),
                    grad.view(),
                    euclid_hv.view(),
                    ArrayView1::from(v_h.as_slice()),
                    damping,
                    unit_trace,
                )
                .expect("riemannian_hvp(v)");

            let lhs = metric
                .metric_inner(&u_h, rhess_v.as_slice().unwrap())
                .expect("metric_inner(u, Hess[v])");
            let rhs = metric
                .metric_inner(&v_h, rhess_u.as_slice().unwrap())
                .expect("metric_inner(v, Hess[u])");
            let diff = (lhs - rhs).abs();
            assert!(
                diff < 1e-11,
                "{label} (damping={damping}, unit_trace={unit_trace}): Riemannian Hessian not symmetric: |{lhs} - {rhs}| = {diff:.3e}"
            );
        }
    }
}

#[test]
fn descriptor_chart_riemannian_newton_cg_convex_and_saddle_negative_curvature() {
    let eq = relaxed_lj4();
    let species = Some(vec![18u32; 4]);
    let eps = 2.0 * unit_roundoff();

    // Small displacement off the LJ4 minimum so the Hessian is strictly SPD on H.
    let perturb = Array1::from_vec(vec![
        0.015, -0.010, 0.008, -0.012, 0.014, -0.006, 0.009, -0.011, 0.010, -0.012, 0.007, -0.012,
    ]);
    let pos_min = &eq + &perturb;
    let (_, grad_min) = lj_eval_single(pos_min.view()).expect("LJ4 near minimum");

    for (label, desc) in descriptor_suite() {
        let chart = DescriptorChart::new(Arc::clone(&desc), 4, species.clone(), None)
            .expect("DescriptorChart");
        let metric = chart
            .pullback_metric(pos_min.view(), 0.0, true)
            .expect("pullback_metric");

        // 1. Positive-definite basin: parameter-free Krylov CG converges cleanly
        //    within max(k, 1) iterations with positive model reduction.
        let full = chart
            .riemannian_newton_cg(
                pos_min.view(),
                grad_min.view(),
                |p| lj_hvp(pos_min.view(), p),
                0.0,
                true,
            )
            .expect("riemannian_newton_cg full");
        assert!(
            full.converged && !full.hit_negative_curvature,
            "{label}: convex Newton-CG failed (conv={}, neg={})",
            full.converged,
            full.hit_negative_curvature
        );
        assert!(
            (1..=metric.free_dim().max(1)).contains(&full.iterations),
            "{label}: iterations {} out of [1, {}]",
            full.iterations,
            metric.free_dim().max(1)
        );
        assert!(full.residual_metric_norm <= full.forcing_tol);
        assert!(full.model_reduction > 0.0);
        let descent = metric
            .metric_inner(&full.direction, &full.riemannian_grad)
            .expect("descent inner");
        assert!(
            descent < 0.0,
            "{label}: Newton-CG direction is not descent ({descent})"
        );

        // Zero gradient terminates immediately with zero HVP iterations.
        let zero_grad = Array1::<f64>::zeros(pos_min.len());
        let zero_res = chart
            .riemannian_newton_cg(
                pos_min.view(),
                zero_grad.view(),
                |p| lj_hvp(pos_min.view(), p),
                0.0,
                true,
            )
            .expect("riemannian_newton_cg zero grad");
        assert!(
            zero_res.converged
                && !zero_res.hit_negative_curvature
                && zero_res.iterations == 0
                && zero_res.direction.iter().all(|&v| v == 0.0),
            "{label}: zero gradient did not exit cleanly (iters={})",
            zero_res.iterations
        );

        // 2. Index-1 saddle quadratic: H = -3 z_0 z_0^T + 5 (P_H - z_0 z_0^T) with
        //    g = 1e-4 * Z G_lambda e_0 so the exact Riemannian gradient is
        //    g_R = 1e-4 * z_0, guaranteeing negative Riemannian curvature on iter 0
        //    for every SPD metric G_lambda.
        let k = metric.free_dim();
        let gram = metric.gram_lambda();
        let g_col0: Vec<f64> = (0..k).map(|row| 1e-4 * gram[row * k]).collect();
        let saddle_grad = Array1::from_vec(
            metric
                .lift_horizontal(&g_col0)
                .expect("lift Z G_lambda e_0"),
        );
        let z0 = &metric.z_basis()[0];
        let saddle_hvp = |p: &[f64]| -> Vec<f64> {
            let p0 = dot2(z0, p);
            let mut out = vec![0.0_f64; p.len()];
            for col in metric.z_basis() {
                let pc = dot2(col, p);
                for (dst, &c) in out.iter_mut().zip(col.iter()) {
                    *dst += 5.0 * pc * c;
                }
            }
            for (dst, &c) in out.iter_mut().zip(z0.iter()) {
                *dst -= 8.0 * p0 * c;
            }
            out
        };

        let saddle_res = chart
            .riemannian_newton_cg(pos_min.view(), saddle_grad.view(), &saddle_hvp, 0.0, true)
            .expect("saddle riemannian_newton_cg");
        assert!(
            saddle_res.hit_negative_curvature,
            "{label}: failed to detect negative curvature at index-1 saddle"
        );
        let neg_dir = saddle_res
            .negative_curvature_direction
            .as_ref()
            .expect("negative_curvature_direction must be populated");
        let euclid_hp = Array1::from_vec(saddle_hvp(neg_dir));
        let rhess_p = chart
            .riemannian_hvp(
                pos_min.view(),
                saddle_grad.view(),
                euclid_hp.view(),
                ArrayView1::from(neg_dir.as_slice()),
                0.0,
                true,
            )
            .expect("riemannian_hvp on neg_dir");
        let rayleigh = metric
            .metric_inner(neg_dir, rhess_p.as_slice().unwrap())
            .expect("neg_dir Rayleigh");
        let p_norm_sq = metric.metric_norm_sq(neg_dir).expect("neg_dir norm_sq");
        assert!(
            rayleigh <= eps * p_norm_sq,
            "{label}: extracted negative-curvature direction has positive Rayleigh {rayleigh}"
        );
    }
}

#[test]
fn lj7_isomerization_rotated_15_and_45_deg_geodesic_retraction_ace_soap_morse() {
    let d5h = lj7_d5h_relaxed();
    let c3v = lj7_c3v_relaxed();
    let (e_d5h, _) = lj_eval_single(d5h.view()).expect("D5h eval");
    let (e_c3v, _) = lj_eval_single(c3v.view()).expect("C3v eval");
    assert!(
        (e_d5h + 16.505_384).abs() < 1e-2,
        "unexpected LJ7 D5h minimum energy: {e_d5h}"
    );
    assert!(
        (e_c3v + 15.935_043).abs() < 1e-2,
        "unexpected LJ7 C3v minimum energy: {e_c3v}"
    );

    let species = Some(vec![18u32; 7]);
    let n_images = 7usize;
    let metric = DescriptorMetricConfig {
        damping: 0.0,
        manifold_tangent_projection: true,
        energy_weighted_springs: true,
        climbing_image: true,
        ci_trigger_force: 1.0,
        force_tol: 1e-2,
        max_move: 0.08,
        step_size: 0.05,
        remove_translation: true,
        ..Default::default()
    };

    for (label, desc) in descriptor_suite() {
        let mut ref_peak_e: Option<f64> = None;
        for deg in [0.0_f64, 15.0, 45.0] {
            let c3v_rot = rotate_3d(c3v.view(), [0.0, 0.0, 1.0], deg.to_radians());
            let mut init = Array2::<f64>::zeros((n_images, 21));
            for img in 0..n_images {
                let t = (img as f64) / ((n_images - 1) as f64);
                for c in 0..21 {
                    init[[img, c]] = (1.0 - t) * d5h[c] + t * c3v_rot[c];
                }
                assert!(
                    min_pair_distance(init.row(img)) > 0.85,
                    "initial LJ7 image {img} at {deg} deg has close pair"
                );
            }

            let mut sess = DescriptorBandSession::new(
                Arc::clone(&desc),
                metric.clone(),
                init,
                species.clone(),
                None,
            )
            .expect("DescriptorBandSession::new")
            .with_geodesic_retraction(true);
            assert!(sess.geodesic_retraction_enabled());

            let rep = sess
                .run(&LjClusterSurface, 1_200)
                .unwrap_or_else(|e| panic!("{label} LJ7 ({deg} deg) error: {e}"));
            assert!(
                rep.converged,
                "{label} LJ7 ({deg} deg) failed to converge with geodesic retraction: max_force={:.3e}, steps={}, max_kappa={:.3e}, clipped_steps={}",
                rep.max_force,
                rep.steps,
                sess.max_normal_curvature(),
                sess.geodesic_clipped_steps()
            );
            let ci_idx = rep
                .climbing_index
                .expect("climbing image must be active at convergence");
            let kappa_max = sess.max_normal_curvature();
            if label == "Morse" {
                // Seven free atoms: k = 15 and P = 21. On the D5h and C3v
                // endpoints and on the linear images between them the
                // unclamped OAS coefficient stays near 2.5, so rho clamps
                // to 1. Every geodesic step of this run is on that flat
                // shrunk immersion and records curvature 0.
                assert!(
                    kappa_max.is_finite(),
                    "{label} ({deg} deg): max_normal_curvature must be finite"
                );
                assert_eq!(
                    kappa_max.to_bits(),
                    0.0_f64.to_bits(),
                    "{label} ({deg} deg): saturated OAS curvature {kappa_max:e}"
                );
            } else {
                assert!(
                    kappa_max.is_finite() && kappa_max > 0.0,
                    "{label} ({deg} deg): max_normal_curvature must be finite and positive"
                );
            }

            // Verify converged climbing image is a true stationary barrier on the LJ7 PES.
            let pos = sess.positions();
            let ci_pos = pos.row(ci_idx);
            let (peak_e, ci_grad) = lj_eval_single(ci_pos).expect("LJ7 eval at CI");
            let ci_max_grad = ci_grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            assert!(
                ci_max_grad <= 0.1,
                "{label} ({deg} deg): climbing image not stationary on LJ7 PES (max |grad| = {ci_max_grad:.3e})"
            );
            assert!(
                peak_e > e_c3v + 0.1 && peak_e < -14.5,
                "{label} ({deg} deg): unexpected LJ7 barrier energy {peak_e} (C3v={e_c3v})"
            );

            if let Some(e0) = ref_peak_e {
                assert!(
                    (peak_e - e0).abs() < 5e-2,
                    "{label} ({deg} deg): rotated saddle energy {peak_e} drifted from 0 deg reference {e0}"
                );
            } else {
                ref_peak_e = Some(peak_e);
            }
        }
    }
}

#[test]
fn geodesic_retraction_supports_fire_v2_frozen_atoms_and_scale_invariance() {
    struct HcnIsomerSurface;

    impl BandSurface for HcnIsomerSurface {
        fn eval(
            &self,
            positions: ArrayView2<'_, f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            gradients.fill(0.0);
            let c_eq = [0.0, 0.0, 0.0];
            let n_eq = [1.16, 0.0, 0.0];
            let mid = [0.58, 0.0, 0.0];
            let r0 = 1.65;
            for i in 0..positions.nrows() {
                let row = positions.row(i);
                let mut e = 0.0;
                for ax in 0..3 {
                    let dc = row[3 + ax] - c_eq[ax];
                    e += 20.0 * dc * dc;
                    gradients[[i, 3 + ax]] += 40.0 * dc;
                    let dn = row[6 + ax] - n_eq[ax];
                    e += 20.0 * dn * dn;
                    gradients[[i, 6 + ax]] += 40.0 * dn;
                }
                let hx = row[0] - mid[0];
                let hy = row[1] - mid[1];
                let hz = row[2] - mid[2];
                let r = (hx * hx + hy * hy + 1e-12).sqrt();
                let dr = r - r0;
                e += 8.0 * dr * dr + 1.5 * (-2.0 * hx * hx).exp() + 10.0 * hz * hz;
                let de_dr = 16.0 * dr;
                gradients[[i, 0]] += de_dr * (hx / r) + 1.5 * (-4.0 * hx) * (-2.0 * hx * hx).exp();
                gradients[[i, 1]] += de_dr * (hy / r);
                gradients[[i, 2]] += 20.0 * hz;
                energies[i] = e;
            }
            Ok(())
        }
    }

    struct ScaledSecondOrderMorse {
        inner: MorsePairDescriptor,
        alpha: f64,
    }

    impl Descriptor for ScaledSecondOrderMorse {
        fn schema(&self) -> &DescriptorSchema {
            self.inner.schema()
        }
        fn dim_for_system(&self, sys: &SystemView<'_>) -> Result<usize, DescError> {
            self.inner.dim_for_system(sys)
        }
        fn eval(&self, sys: &SystemView<'_>, out: &mut [f64]) -> Result<(), DescError> {
            self.inner.eval(sys, out)?;
            for v in out.iter_mut() {
                *v *= self.alpha;
            }
            Ok(())
        }
        fn eval_with_jacobian(
            &self,
            sys: &SystemView<'_>,
            val_out: &mut [f64],
            jac_out: &mut ArrayViewMut2<'_, f64>,
        ) -> Result<(), DescError> {
            self.inner.eval_with_jacobian(sys, val_out, jac_out)?;
            for v in val_out.iter_mut() {
                *v *= self.alpha;
            }
            *jac_out *= self.alpha;
            Ok(())
        }
        fn supports_second_order(&self) -> bool {
            true
        }
        fn directional_second_derivative(
            &self,
            sys: &SystemView<'_>,
            u: &[f64],
            v: &[f64],
            out: &mut [f64],
        ) -> Result<(), DescError> {
            self.inner.directional_second_derivative(sys, u, v, out)?;
            for x in out.iter_mut() {
                *x *= self.alpha;
            }
            Ok(())
        }
        fn weighted_hessian_vec(
            &self,
            sys: &SystemView<'_>,
            w: &[f64],
            v: &[f64],
            out: &mut [f64],
        ) -> Result<(), DescError> {
            self.inner.weighted_hessian_vec(sys, w, v, out)?;
            for x in out.iter_mut() {
                *x *= self.alpha;
            }
            Ok(())
        }
    }

    let n_img = 5usize;
    let mut init = Array2::<f64>::zeros((n_img, 9));
    for i in 0..n_img {
        let theta = PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        init[[i, 0]] = 0.58 + 1.65 * theta.cos();
        init[[i, 1]] = 1.65 * theta.sin() + 0.25 * theta.sin().powi(2);
        init[[i, 6]] = 1.16;
    }

    let metric = DescriptorMetricConfig {
        damping: 0.0,
        force_tol: 5e-3,
        max_move: 0.08,
        step_size: 0.02,
        remove_translation: false,
        ..Default::default()
    };
    let frozen = [false, true, true];
    let z = Some(vec![1u32, 6, 7]);

    let d1: Arc<dyn Descriptor> = Arc::new(ScaledSecondOrderMorse {
        inner: MorsePairDescriptor::new(MorsePairConfig::default()).unwrap(),
        alpha: 1.0,
    });
    let d100: Arc<dyn Descriptor> = Arc::new(ScaledSecondOrderMorse {
        inner: MorsePairDescriptor::new(MorsePairConfig::default()).unwrap(),
        alpha: 100.0,
    });

    let mut s1 = DescriptorBandSession::new(d1, metric.clone(), init.clone(), z.clone(), None)
        .unwrap()
        .with_frozen_atoms(&frozen)
        .unwrap()
        .with_geodesic_retraction(true);
    let mut s100 = DescriptorBandSession::new(d100, metric.clone(), init.clone(), z.clone(), None)
        .unwrap()
        .with_frozen_atoms(&frozen)
        .unwrap()
        .with_geodesic_retraction(true);

    let r1 = s1.run(&HcnIsomerSurface, 400).unwrap();
    let r100 = s100.run(&HcnIsomerSurface, 400).unwrap();
    assert!(
        r1.converged && r100.converged,
        "geodesic-retracted scaled bands must converge"
    );
    assert_eq!(
        r1.steps, r100.steps,
        "OAS geodesic retraction must be strictly scale-invariant"
    );
    for i in 0..n_img {
        for c in 3..9 {
            assert_eq!(s1.positions()[[i, c]], init[[i, c]], "frozen atom moved");
        }
        for c in 0..9 {
            assert!(
                (s1.positions()[[i, c]] - s100.positions()[[i, c]]).abs() < 1e-10,
                "100x scaling drifted geodesic trajectory at ({i}, {c})"
            );
        }
    }

    // Exercise the non-L-BFGS (FIRE 2.0) geodesic retraction branch with ACE via DescriptorSpaceOptimizer.
    let ace_opt = DescriptorSpaceOptimizer::from_ace(
        AceConfig {
            cutoff: 5.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        },
        metric,
    )
    .unwrap();
    let mut fire_sess = ace_opt
        .build_band(init, z, None)
        .unwrap()
        .with_frozen_atoms(&frozen)
        .unwrap()
        .with_method(Method::fire(FireKind::V2))
        .with_geodesic_retraction(true);
    let r_fire = fire_sess.run(&HcnIsomerSurface, 800).unwrap();
    assert!(
        r_fire.converged,
        "FIRE 2.0 + ACE geodesic retraction failed: max_force={}, steps={}",
        r_fire.max_force, r_fire.steps
    );
    let peak_e = r_fire
        .energies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (peak_e - 1.5).abs() < 2e-2,
        "FIRE 2.0 + ACE geodesic retraction missed saddle energy 1.5: got {peak_e}"
    );
}
