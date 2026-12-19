//! Integration tests for Riemannian descriptor-space NEB and SOAP geodesic charts.

#![cfg(feature = "descriptor")]

use ndarray::{Array1, Array2, ArrayView2};
use rgsaddle::GeodesicChart;
use rgsaddle::band::{BandSurface, Cell};
use rgsaddle::descriptor_band::{DescriptorMetricConfig, DescriptorSpaceOptimizer};
use rgsaddle::error::SaddleError;
use rgsaddle::geodesic::{GeodesicConfig, geodesic_path};

struct HcnIsomerSurface;

impl BandSurface for HcnIsomerSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n_img = positions.nrows();
        gradients.fill(0.0);

        let c_eq = [0.0, 0.0, 0.0];
        let n_eq = [1.16, 0.0, 0.0];
        let mid = [0.58, 0.0, 0.0];
        let r0 = 1.65;

        for i in 0..n_img {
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

#[test]
fn descriptor_chart_geodesic_and_riemannian_band_converge_hcn_saddle() {
    let mut conf = rgdesc_conf::ResolvedDescriptorConf::default();
    conf.soap.cutoff = 5.0;
    conf.soap.max_radial = 3;
    conf.soap.max_angular = 2;
    conf.soap.gaussian_width = 0.35;
    let wire = rgdesc_conf::to_capnp_bytes(&conf).unwrap();
    let metric = DescriptorMetricConfig {
        damping: 1e-3,
        manifold_tangent_projection: true,
        energy_weighted_springs: true,
        climbing_image: true,
        ci_trigger_force: 1.0,
        force_tol: 5e-3,
        max_move: 0.08,
        step_size: 0.02,
        remove_translation: false,
        ..Default::default()
    };
    let opt = DescriptorSpaceOptimizer::from_capnp_bytes(&wire, metric).unwrap();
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

    // 1. SOAP geodesic interpolation via GeodesicChart
    let chart = opt.chart(3, z.clone(), None).unwrap();
    let geo_cfg = GeodesicConfig::default()
        .with_max_sweeps(4)
        .with_max_iterations(12)
        .with_max_images(9)
        .with_bound_samples(4);
    let (geo_path, geo_rep) = geodesic_path(init.view(), &chart, &geo_cfg).unwrap();
    assert!(geo_rep.length.is_finite() && geo_rep.length > 0.0);
    assert_eq!(geo_path.ncols(), 9);

    // 2. Riemannian descriptor-space CI-NEB on HCN isomerization
    let mut sess = opt.build_band(init, z, None).unwrap();
    let rep = sess.run(&HcnIsomerSurface, 800).unwrap();
    assert!(
        rep.converged,
        "DescriptorBandSession failed to converge: max_force={}, steps={}",
        rep.max_force, rep.steps
    );
    let peak_e = rep
        .energies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (peak_e - 1.5).abs() < 2e-2,
        "climbing image missed analytical saddle energy 1.5: got {peak_e}"
    );

    // 3. Verify periodic cell chart construction succeeds cleanly
    let cell = Cell([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
    let pbc_chart = opt.chart(3, Some(vec![1, 6, 7]), Some(cell)).unwrap();
    assert!(pbc_chart.cell().is_some());
}

#[test]
fn descriptor_band_respects_frozen_atoms_and_scale_invariance() {
    use rgdesc_core::{
        DescError, Descriptor, DescriptorSchema, MorsePairConfig, MorsePairDescriptor, SystemView,
    };
    use rgsaddle::descriptor_band::DescriptorBandSession;
    use std::sync::Arc;

    struct ScaledDescriptor {
        inner: MorsePairDescriptor,
        alpha: f64,
    }
    impl Descriptor for ScaledDescriptor {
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
            out: &mut [f64],
            jac: &mut ndarray::ArrayViewMut2<'_, f64>,
        ) -> Result<(), DescError> {
            self.inner.eval_with_jacobian(sys, out, jac)?;
            for v in out.iter_mut() {
                *v *= self.alpha;
            }
            *jac *= self.alpha;
            Ok(())
        }
    }

    let n_img = 5usize;
    let mut init = Array2::<f64>::zeros((n_img, 9));
    for i in 0..n_img {
        let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        init[[i, 0]] = 0.58 + 1.65 * theta.cos();
        init[[i, 1]] = 1.65 * theta.sin() + 0.25 * theta.sin().powi(2);
        init[[i, 6]] = 1.16;
    }
    let metric = DescriptorMetricConfig {
        damping: 1e-3,
        force_tol: 5e-3,
        remove_translation: false,
        ..Default::default()
    };
    let d1: Arc<dyn Descriptor> = Arc::new(ScaledDescriptor {
        inner: MorsePairDescriptor::new(MorsePairConfig::default()).unwrap(),
        alpha: 1.0,
    });
    let d100: Arc<dyn Descriptor> = Arc::new(ScaledDescriptor {
        inner: MorsePairDescriptor::new(MorsePairConfig::default()).unwrap(),
        alpha: 100.0,
    });

    // Freeze C (atom 1) and N (atom 2); only H (atom 0) moves.
    let frozen = [false, true, true];
    let mut s1 =
        DescriptorBandSession::new(d1, metric.clone(), init.clone(), Some(vec![1, 6, 7]), None)
            .unwrap()
            .with_frozen_atoms(&frozen)
            .unwrap();
    let mut s100 = DescriptorBandSession::new(
        d100,
        metric.clone(),
        init.clone(),
        Some(vec![1, 6, 7]),
        None,
    )
    .unwrap()
    .with_frozen_atoms(&frozen)
    .unwrap();

    let r1 = s1.run(&HcnIsomerSurface, 400).unwrap();
    let r100 = s100.run(&HcnIsomerSurface, 400).unwrap();
    assert!(
        r1.converged && r100.converged,
        "both scaled bands must converge"
    );
    assert_eq!(
        r1.steps, r100.steps,
        "scale-normalized Riemannian NEB must be strictly scale-invariant"
    );
    for i in 0..n_img {
        for c in 3..9 {
            assert_eq!(s1.positions()[[i, c]], init[[i, c]], "frozen atom moved!");
        }
        for c in 0..9 {
            assert!(
                (s1.positions()[[i, c]] - s100.positions()[[i, c]]).abs() < 1e-10,
                "100x descriptor rescaling altered trajectory at ({i}, {c})"
            );
        }
    }

    // Verify rgmin FIRE 2.0 also converges through DescriptorBandSession::with_method.
    let d_fire: Arc<dyn Descriptor> =
        Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
    let mut s_fire = DescriptorBandSession::new(d_fire, metric, init, Some(vec![1, 6, 7]), None)
        .unwrap()
        .with_frozen_atoms(&frozen)
        .unwrap()
        .with_method(rgmin::Method::fire(rgmin::FireKind::V2));
    let r_fire = s_fire.run(&HcnIsomerSurface, 600).unwrap();
    assert!(
        r_fire.converged,
        "rgmin FIRE 2.0 failed to converge: max_force={}, steps={}",
        r_fire.max_force, r_fire.steps
    );
}

#[cfg(feature = "capi")]
#[test]
fn capi_descriptor_band_round_trip() {
    use rgsaddle::capi::{
        RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR, RGSADDLE_OK, RgsaddleDescriptorBandConfig,
        RgsaddleDescriptorBandReport, RgsaddleVersion, rgsaddle_descriptor_band_create_from_capnp,
        rgsaddle_descriptor_band_free, rgsaddle_descriptor_band_positions,
        rgsaddle_descriptor_band_step,
    };
    use std::ffi::c_void;

    extern "C" fn hcn_cb(
        _user: *mut c_void,
        n_img: i64,
        n_atoms: i64,
        pos: *const f64,
        e_out: *mut f64,
        g_out: *mut f64,
    ) -> i32 {
        let ni = n_img as usize;
        let ndof = (3 * n_atoms) as usize;
        let p = unsafe { std::slice::from_raw_parts(pos, ni * ndof) };
        let arr = Array2::from_shape_vec((ni, ndof), p.to_vec()).unwrap();
        let mut e = Array1::zeros(ni);
        let mut g = Array2::zeros((ni, ndof));
        HcnIsomerSurface.eval(arr.view(), &mut e, &mut g).unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(e_out, ni).copy_from_slice(e.as_slice().unwrap());
            std::slice::from_raw_parts_mut(g_out, ni * ndof).copy_from_slice(g.as_slice().unwrap());
        }
        0
    }

    let cfg = RgsaddleDescriptorBandConfig {
        version: RgsaddleVersion {
            major: RGSADDLE_ABI_MAJOR,
            minor: RGSADDLE_ABI_MINOR,
        },
        flags: 0,
        damping: 1e-3,
        spring_k: 5.0,
        k_min: 1.0,
        k_max: 10.0,
        ci_trigger_force: 1.0,
        trust_radius: 0.25,
        max_move: 0.08,
        force_tol: 5e-3,
        step_size: 0.02,
        manifold_tangent_projection: 1,
        energy_weighted_springs: 1,
        climbing_image: 1,
        remove_translation: 0,
        _pad0: [0; 4],
    };
    let mut conf = rgdesc_conf::ResolvedDescriptorConf::default();
    conf.soap.cutoff = 5.0;
    conf.soap.max_radial = 3;
    conf.soap.max_angular = 2;
    conf.soap.gaussian_width = 0.35;
    let wire = rgdesc_conf::to_capnp_bytes(&conf).unwrap();
    let n_img = 5usize;
    let mut init = vec![0.0; n_img * 9];
    for i in 0..n_img {
        let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        init[i * 9] = 0.58 + 1.65 * theta.cos();
        init[i * 9 + 1] = 1.65 * theta.sin() + 0.15 * theta.sin().powi(2);
        init[i * 9 + 6] = 1.16;
    }
    let z = [1u32, 6, 7];
    let mut band = std::ptr::null_mut();
    let rc = unsafe {
        rgsaddle_descriptor_band_create_from_capnp(
            &cfg,
            wire.as_ptr(),
            wire.len(),
            n_img as i64,
            3,
            init.as_ptr(),
            z.as_ptr(),
            std::ptr::null(),
            &mut band,
        )
    };
    assert_eq!(rc, RGSADDLE_OK);
    assert!(!band.is_null());

    let mut rep = RgsaddleDescriptorBandReport {
        version: RgsaddleVersion { major: 0, minor: 0 },
        steps: 0,
        max_force: 0.0,
        climbing_index: -1,
        converged: 0,
        _pad0: [0; 7],
    };
    for _ in 0..10 {
        let s = unsafe {
            rgsaddle_descriptor_band_step(band, Some(hcn_cb), std::ptr::null_mut(), &mut rep)
        };
        assert_eq!(s, RGSADDLE_OK);
    }
    assert!(rep.max_force.is_finite());
    let mut out_pos = vec![0.0; n_img * 9];
    assert_eq!(
        unsafe { rgsaddle_descriptor_band_positions(band, out_pos.as_mut_ptr(), out_pos.len()) },
        RGSADDLE_OK
    );
    unsafe { rgsaddle_descriptor_band_free(band) };
}

#[cfg(feature = "capi")]
#[test]
fn capi_descriptor_band_rejects_overflow_abi_flags_and_non_finite_surface() {
    use rgsaddle::capi::{
        RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR, RGSADDLE_ABI_MISMATCH, RGSADDLE_DESC_MORSE_PAIR,
        RGSADDLE_INVALID_PARAMETER, RGSADDLE_NON_FINITE, RGSADDLE_OK, RgsaddleDescriptorBand,
        RgsaddleDescriptorBandConfig, RgsaddleDescriptorBandReport, RgsaddleDescriptorSpec,
        RgsaddleVersion, rgsaddle_descriptor_band_create,
        rgsaddle_descriptor_band_create_from_capnp, rgsaddle_descriptor_band_free,
        rgsaddle_descriptor_band_positions, rgsaddle_descriptor_band_step,
    };
    use std::ffi::c_void;

    let base_cfg = RgsaddleDescriptorBandConfig {
        version: RgsaddleVersion {
            major: RGSADDLE_ABI_MAJOR,
            minor: RGSADDLE_ABI_MINOR,
        },
        flags: 0,
        damping: 1e-3,
        spring_k: 5.0,
        k_min: 1.0,
        k_max: 10.0,
        ci_trigger_force: 1.0,
        trust_radius: 0.25,
        max_move: 0.08,
        force_tol: 5e-3,
        step_size: 0.02,
        manifold_tangent_projection: 1,
        energy_weighted_springs: 1,
        climbing_image: 1,
        remove_translation: 0,
        _pad0: [0; 4],
    };
    let spec = RgsaddleDescriptorSpec {
        kind: RGSADDLE_DESC_MORSE_PAIR,
        max_radial: 3,
        max_angular: 2,
        lbfgs_history: 10,
        cutoff: 5.0,
        gaussian_width: 0.35,
        morse_alpha: 1.5,
        scale_normalized_damping: 1,
        mean_aggregation: 0,
        _pad0: [0; 6],
    };
    let dummy_pos = [0.0_f64; 27];
    let dummy_wire = [0u8; 8];

    // 1. Overflow / > isize::MAX atom counts must fail cleanly without touching invalid memory.
    for bad_atoms in [128_102_389_400_760_776_i64, 6_148_914_691_236_517_206_i64] {
        let mut band = std::ptr::dangling_mut();
        let rc = unsafe {
            rgsaddle_descriptor_band_create(
                &base_cfg,
                &spec,
                3,
                bad_atoms,
                dummy_pos.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band,
            )
        };
        assert_eq!(rc, RGSADDLE_INVALID_PARAMETER);
        assert!(band.is_null(), "failed create must null out_band");

        let mut band_capnp = std::ptr::dangling_mut();
        let rc_capnp = unsafe {
            rgsaddle_descriptor_band_create_from_capnp(
                &base_cfg,
                dummy_wire.as_ptr(),
                dummy_wire.len(),
                3,
                bad_atoms,
                dummy_pos.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band_capnp,
            )
        };
        assert_eq!(rc_capnp, RGSADDLE_INVALID_PARAMETER);
        assert!(band_capnp.is_null());
    }

    // 2. capnp_len > isize::MAX must fail before slice::from_raw_parts.
    let mut band_big_wire = std::ptr::dangling_mut();
    assert_eq!(
        unsafe {
            rgsaddle_descriptor_band_create_from_capnp(
                &base_cfg,
                dummy_wire.as_ptr(),
                usize::MAX,
                3,
                3,
                dummy_pos.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band_big_wire,
            )
        },
        RGSADDLE_INVALID_PARAMETER
    );
    assert!(band_big_wire.is_null());

    // 3. Old ABI minor (< 76) and non-zero flags must be rejected.
    let mut old_minor_cfg = base_cfg;
    old_minor_cfg.version.minor = 75;
    let mut band_old = std::ptr::dangling_mut();
    assert_eq!(
        unsafe {
            rgsaddle_descriptor_band_create(
                &old_minor_cfg,
                &spec,
                3,
                3,
                dummy_pos.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band_old,
            )
        },
        RGSADDLE_ABI_MISMATCH
    );
    assert!(band_old.is_null());

    let mut bad_flags_cfg = base_cfg;
    bad_flags_cfg.flags = 1;
    let mut band_flags = std::ptr::dangling_mut();
    assert_eq!(
        unsafe {
            rgsaddle_descriptor_band_create(
                &bad_flags_cfg,
                &spec,
                3,
                3,
                dummy_pos.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band_flags,
            )
        },
        RGSADDLE_INVALID_PARAMETER
    );
    assert!(band_flags.is_null());

    // 4. Non-finite surface callback output must return RGSADDLE_NON_FINITE cleanly.
    extern "C" fn nan_cb(
        _user: *mut c_void,
        n_img: i64,
        n_atoms: i64,
        _pos: *const f64,
        e_out: *mut f64,
        g_out: *mut f64,
    ) -> i32 {
        let ni = n_img as usize;
        let ndof = (3 * n_atoms) as usize;
        unsafe {
            std::slice::from_raw_parts_mut(e_out, ni).fill(f64::NAN);
            std::slice::from_raw_parts_mut(g_out, ni * ndof).fill(0.0);
        }
        0
    }

    let n_img = 5usize;
    let mut init = vec![0.0; n_img * 9];
    for i in 0..n_img {
        let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
        init[i * 9] = 0.58 + 1.65 * theta.cos();
        init[i * 9 + 1] = 1.65 * theta.sin() + 0.15 * theta.sin().powi(2);
        init[i * 9 + 6] = 1.16;
    }
    let z = [1u32, 6, 7];
    let mut band = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            rgsaddle_descriptor_band_create(
                &base_cfg,
                &spec,
                n_img as i64,
                3,
                init.as_ptr(),
                z.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band,
            )
        },
        RGSADDLE_OK
    );
    let mut rep = RgsaddleDescriptorBandReport {
        version: RgsaddleVersion { major: 0, minor: 0 },
        steps: 0,
        max_force: 0.0,
        climbing_index: -1,
        converged: 0,
        _pad0: [0; 7],
    };
    let st = unsafe {
        rgsaddle_descriptor_band_step(band, Some(nan_cb), std::ptr::null_mut(), &mut rep)
    };
    assert_eq!(st, RGSADDLE_NON_FINITE);

    // 5. Non-finite initial positions must return RGSADDLE_NON_FINITE before creating a band.
    let mut nan_pos = init.clone();
    nan_pos[0] = f64::NAN;
    let mut band_nan = std::ptr::dangling_mut();
    assert_eq!(
        unsafe {
            rgsaddle_descriptor_band_create(
                &base_cfg,
                &spec,
                n_img as i64,
                3,
                nan_pos.as_ptr(),
                z.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut band_nan,
            )
        },
        RGSADDLE_NON_FINITE
    );
    assert!(band_nan.is_null());

    // 6. Re-entrant callback invoking step or positions on the active handle must fail cleanly.
    struct ReentryState {
        band: *mut RgsaddleDescriptorBand,
        step_rc: i32,
        pos_rc: i32,
    }
    extern "C" fn reentry_cb(
        user: *mut c_void,
        n_img: i64,
        n_atoms: i64,
        _pos: *const f64,
        e_out: *mut f64,
        g_out: *mut f64,
    ) -> i32 {
        let state = unsafe { &mut *(user as *mut ReentryState) };
        let mut nested_rep = RgsaddleDescriptorBandReport {
            version: RgsaddleVersion { major: 0, minor: 0 },
            steps: 0,
            max_force: 0.0,
            climbing_index: -1,
            converged: 0,
            _pad0: [0; 7],
        };
        state.step_rc = unsafe {
            rgsaddle_descriptor_band_step(
                state.band,
                Some(nan_cb),
                std::ptr::null_mut(),
                &mut nested_rep,
            )
        };
        let mut buf = vec![0.0; (n_img as usize) * (3 * n_atoms as usize)];
        state.pos_rc =
            unsafe { rgsaddle_descriptor_band_positions(state.band, buf.as_mut_ptr(), buf.len()) };
        unsafe {
            std::slice::from_raw_parts_mut(e_out, n_img as usize).fill(0.0);
            std::slice::from_raw_parts_mut(g_out, (n_img as usize) * (3 * n_atoms as usize))
                .fill(0.0);
        }
        0
    }
    let mut reentry = ReentryState {
        band,
        step_rc: 0,
        pos_rc: 0,
    };
    let st_re = unsafe {
        rgsaddle_descriptor_band_step(
            band,
            Some(reentry_cb),
            (&mut reentry as *mut ReentryState).cast::<c_void>(),
            &mut rep,
        )
    };
    assert_eq!(st_re, RGSADDLE_OK);
    assert_eq!(reentry.step_rc, RGSADDLE_INVALID_PARAMETER);
    assert_eq!(reentry.pos_rc, RGSADDLE_INVALID_PARAMETER);

    unsafe { rgsaddle_descriptor_band_free(band) };
}
