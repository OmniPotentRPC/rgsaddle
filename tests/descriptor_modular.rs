#![cfg(feature = "descriptor")]

use ndarray::{Array1, Array2, ArrayView2};
use rgdesc_core::{Aggregation, SoapConfig};
use rgsaddle::band::BandSurface;
use rgsaddle::descriptor_band::{DescriptorMetricConfig, DescriptorSpaceOptimizer};
use rgsaddle::error::SaddleError;
use rgsaddle::{EnergyReference, TangentKind};

struct HcnIsomerSurface;

impl BandSurface for HcnIsomerSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        e: &mut Array1<f64>,
        g: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n = positions.nrows();
        e.fill(0.0);
        g.fill(0.0);
        let k_cn = 40.0;
        let r0_cn = 1.16;
        let k_r = 12.0;
        let r0_h = 1.65;
        let v_bar = 1.5;
        let k_z = 10.0;

        for i in 0..n {
            let hx = positions[[i, 0]];
            let hy = positions[[i, 1]];
            let hz = positions[[i, 2]];
            let cx = positions[[i, 3]];
            let cy = positions[[i, 4]];
            let cz = positions[[i, 5]];
            let nx = positions[[i, 6]];
            let ny = positions[[i, 7]];
            let nz = positions[[i, 8]];

            let dcn_x = nx - cx;
            let dcn_y = ny - cy;
            let dcn_z = nz - cz;
            let r_cn = (dcn_x * dcn_x + dcn_y * dcn_y + dcn_z * dcn_z)
                .sqrt()
                .max(1e-8);
            let e_cn = 0.5 * k_cn * (r_cn - r0_cn).powi(2);
            let f_cn = k_cn * (r_cn - r0_cn) / r_cn;

            let mx = 0.5 * (cx + nx);
            let my = 0.5 * (cy + ny);
            let mz = 0.5 * (cz + nz);
            let dx = hx - mx;
            let dy = hy - my;
            let dz = hz - mz;
            let rho = (dx * dx + dy * dy).sqrt().max(1e-8);
            let e_rho = 0.5 * k_r * (rho - r0_h).powi(2);
            let f_rho = k_r * (rho - r0_h) / rho;

            let sin_t = dy / rho;
            let e_bar = v_bar * sin_t * sin_t;
            let de_dsin = 2.0 * v_bar * sin_t;
            let dsin_dx = -dx * dy / (rho * rho * rho);
            let dsin_dy = dx * dx / (rho * rho * rho);

            let e_z = 0.5 * k_z * dz * dz;

            e[i] = e_cn + e_rho + e_bar + e_z;

            let ghx = f_rho * dx + de_dsin * dsin_dx;
            let ghy = f_rho * dy + de_dsin * dsin_dy;
            let ghz = k_z * dz;

            g[[i, 0]] = ghx;
            g[[i, 1]] = ghy;
            g[[i, 2]] = ghz;
            g[[i, 3]] = -f_cn * dcn_x - 0.5 * ghx;
            g[[i, 4]] = -f_cn * dcn_y - 0.5 * ghy;
            g[[i, 5]] = -f_cn * dcn_z - 0.5 * ghz;
            g[[i, 6]] = f_cn * dcn_x - 0.5 * ghx;
            g[[i, 7]] = f_cn * dcn_y - 0.5 * ghy;
            g[[i, 8]] = f_cn * dcn_z - 0.5 * ghz;
        }
        Ok(())
    }
}

#[test]
fn descriptor_band_modular_tangents_springs_and_dneb() {
    let soap_cfg = SoapConfig {
        cutoff: 4.5,
        max_radial: 3,
        max_angular: 2,
        gaussian_width: 0.35,
        species_vocab: vec![1, 6, 7],
        aggregation: Aggregation::PerAtom,
        ..Default::default()
    };
    let z = Some(vec![1u32, 6, 7]);
    let n_img = 7usize;
    let mut init = Array2::<f64>::zeros((n_img, 9));
    for i in 0..n_img {
        let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        init[[i, 0]] = 0.58 + 1.65 * theta.cos();
        init[[i, 1]] = 1.65 * theta.sin() + 0.25 * (theta.sin()).powi(2);
        init[[i, 2]] = 0.0;
        init[[i, 3]] = 0.0;
        init[[i, 6]] = 1.16;
    }

    let variants = [
        (TangentKind::Simple, EnergyReference::HigherEndpoint, false),
        (
            TangentKind::Improved,
            EnergyReference::HigherEndpoint,
            false,
        ),
        (TangentKind::Spline, EnergyReference::HigherEndpoint, false),
        (TangentKind::Improved, EnergyReference::LowerEndpoint, false),
        (TangentKind::Improved, EnergyReference::HigherEndpoint, true),
    ];
    for (tangent, energy_reference, doubly_nudged) in variants {
        let metric = DescriptorMetricConfig {
            damping: 1e-3,
            tangent,
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            energy_reference,
            doubly_nudged,
            climbing_image: true,
            ci_trigger_force: 1.0,
            force_tol: 5e-3,
            max_move: 0.08,
            step_size: 0.02,
            remove_translation: false,
            ..Default::default()
        };
        let opt = DescriptorSpaceOptimizer::from_soap(soap_cfg.clone(), metric).unwrap();
        let mut sess = opt.build_band(init.clone(), z.clone(), None).unwrap();
        let rep = sess.run(&HcnIsomerSurface, 800).unwrap();
        assert!(
            rep.converged,
            "variant ({tangent:?}, {energy_reference:?}, dneb={doubly_nudged}) failed: max_f={}",
            rep.max_force
        );
        let peak_e = rep
            .energies
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (peak_e - 1.5).abs() < 3e-2,
            "variant ({tangent:?}, {energy_reference:?}, dneb={doubly_nudged}) saddle={peak_e}"
        );
    }
}
