//! Onsager-Machlup displacements rebuilt from the band forces at every
//! evaluation, as eOn's `buildSpringStrategy` does on each
//! `updateForces`, on a seven-image band over a double well.

use ndarray::{Array1, Array2, ArrayView2};
use rgsaddle::rtr::band_forces;
use rgsaddle::spring::onsager_machlup_displacements;
use rgsaddle::{BandConfig, BandSession, BandSurface, SaddleError, SpringKind};

const N: usize = 7;
const K: f64 = 5.0;

fn double_well_at(x: &[f64]) -> (f64, [f64; 3]) {
    let (a, b, c) = (x[0], x[1], x[2]);
    let e = (a * a - 1.0).powi(2) + 2.0 * b * b + 2.0 * c * c;
    (e, [4.0 * a * (a * a - 1.0), 4.0 * b, 4.0 * c])
}

struct DoubleWell;

impl BandSurface for DoubleWell {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (i, row) in positions.outer_iter().enumerate() {
            let (e, g) = double_well_at(row.as_slice().unwrap());
            energies[i] = e;
            gradients.row_mut(i).assign(&Array1::from(g.to_vec()));
        }
        Ok(())
    }
}

fn bowed_band() -> Array2<f64> {
    Array2::from_shape_fn((N, 3), |(i, c)| {
        let t = i as f64 / (N - 1) as f64;
        [-1.0 + 2.0 * t, 0.3 * (std::f64::consts::PI * t).sin(), 0.0][c]
    })
}

fn config(spring: SpringKind) -> BandConfig {
    BandConfig::default()
        .with_spring(spring)
        .with_climbing(None)
        .with_force_tol(1e-5)
        .with_max_move(0.1)
        .with_method(rgmin::Method::lbfgs_with_memory(10))
        .with_min_mode(None)
}

fn displacements_at(positions: ArrayView2<f64>) -> Vec<Array1<f64>> {
    let mut energies = Array1::zeros(N);
    let mut gradients = Array2::zeros((N, 3));
    DoubleWell
        .eval(positions, &mut energies, &mut gradients)
        .unwrap();
    onsager_machlup_displacements(gradients.view(), K)
}

fn frozen(l_vecs: Vec<Array1<f64>>) -> SpringKind {
    SpringKind::OnsagerMachlup { k: K, l_vecs }
}

const LIVE: SpringKind = SpringKind::OnsagerMachlupLive { k: K };

#[test]
fn the_displacements_follow_the_forces_across_iterations() {
    let start = bowed_band();
    let l_start = displacements_at(start.view());
    assert!(
        l_start[1..N - 1]
            .iter()
            .all(|l| l.iter().any(|&v| v != 0.0))
    );
    let mut walker = BandSession::new(config(LIVE), start).unwrap();
    let mut previous = l_start.clone();
    for _ in 0..8 {
        walker.step(&DoubleWell).unwrap();
        let here = walker.positions().to_owned();
        let l_here = displacements_at(here.view());
        assert_ne!(l_here, previous, "the forces moved but L did not");
        let force = |s| band_forces(&config(s), &DoubleWell, here.view(), None).unwrap();
        assert_eq!(force(LIVE).force, force(frozen(l_here.clone())).force);
        assert_ne!(force(LIVE).force, force(frozen(l_start.clone())).force);
        let step = |s| {
            let mut session = BandSession::new(config(s), here.clone()).unwrap();
            session.step(&DoubleWell).unwrap();
            session.positions().to_owned()
        };
        assert_eq!(step(LIVE), step(frozen(l_here.clone())));
        assert_ne!(step(LIVE), step(frozen(l_start.clone())));
        previous = l_here;
    }
}

#[cfg(feature = "capi")]
mod capi {
    use super::*;
    use rgsaddle::capi::*;
    use std::ffi::c_void;

    extern "C" fn surface(_: *mut c_void, request: *mut RgsaddleSurfaceRequest) -> i32 {
        let r = unsafe { &mut *request };
        let n = r.n_images as usize;
        let x = unsafe { std::slice::from_raw_parts(r.positions, 3 * n) };
        let e = unsafe { std::slice::from_raw_parts_mut(r.energies, n) };
        let g = unsafe { std::slice::from_raw_parts_mut(r.gradients, 3 * n) };
        for i in 0..n {
            let (energy, gradient) = double_well_at(&x[3 * i..3 * i + 3]);
            e[i] = energy;
            g[3 * i..3 * i + 3].copy_from_slice(&gradient);
        }
        RGSADDLE_OK
    }

    fn create(spring_k: f64) -> *mut RgsaddleBand {
        let config = RgsaddleBandConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: RGSADDLE_BAND_NO_MIN_MODE,
            tangent: 1,
            spring: 2,
            projection: 1,
            method: 1,
            spring_k,
            spring_ks: std::ptr::null(),
            ci_trigger_factor: 0.0,
            ci_trigger_force: 0.0,
            cell: std::ptr::null(),
            force_tol: 1e-5,
            max_move: 0.1,
            memory: 10,
        };
        let x: Vec<f64> = bowed_band().into_iter().collect();
        unsafe { rgsaddle_band_create(&config, N as i64, 1, x.as_ptr()) }
    }

    #[test]
    fn ordinal_two_carries_the_displacements_of_the_forces() {
        assert!(create(f64::NAN).is_null());
        let band = create(K);
        assert!(!band.is_null());
        let mut live = BandSession::new(config(LIVE), bowed_band()).unwrap();
        let zero = frozen(vec![Array1::zeros(3); N]);
        let mut zero = BandSession::new(config(zero), bowed_band()).unwrap();
        let mut out: RgsaddleReport = unsafe { std::mem::zeroed() };
        let mut x = vec![0.0; 3 * N];
        let mut parted = false;
        for _ in 0..12 {
            let rc =
                unsafe { rgsaddle_band_step(band, Some(surface), std::ptr::null_mut(), &mut out) };
            assert_eq!(rc, RGSADDLE_OK);
            live.step(&DoubleWell).unwrap();
            zero.step(&DoubleWell).unwrap();
            assert_eq!(
                unsafe { rgsaddle_band_positions(band, x.as_mut_ptr()) },
                RGSADDLE_OK
            );
            let c_band = Array2::from_shape_vec((N, 3), x.clone()).unwrap();
            assert_eq!(c_band, live.positions());
            parted |= c_band != zero.positions();
        }
        assert!(parted, "ordinal 2 stepped like zero displacements");
        unsafe { rgsaddle_band_free(band) };
    }

    #[test]
    fn ordinal_two_keeps_the_zoom_refusal() {
        let band = create(K);
        assert!(!band.is_null());
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom(band, 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom(band, 0, 0.0, 0, 0.0, 0, 0) },
            RGSADDLE_OK
        );
        unsafe { rgsaddle_band_free(band) };
    }

    #[test]
    fn ordinal_two_zoom_is_opt_in_and_a_weighted_list_stays_refused() {
        let live = create(K);
        assert!(!live.is_null());
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom(live, 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom_live(live, 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_OK
        );
        unsafe { rgsaddle_band_free(live) };

        let ks = [K; N - 1];
        let config = RgsaddleBandConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: RGSADDLE_BAND_NO_MIN_MODE,
            tangent: 1,
            spring: 1,
            projection: 1,
            method: 1,
            spring_k: K,
            spring_ks: ks.as_ptr(),
            ci_trigger_factor: 0.0,
            ci_trigger_force: 0.0,
            cell: std::ptr::null(),
            force_tol: 1e-5,
            max_move: 0.1,
            memory: 10,
        };
        let x: Vec<f64> = bowed_band().into_iter().collect();
        let weighted = unsafe { rgsaddle_band_create(&config, N as i64, 1, x.as_ptr()) };
        assert!(!weighted.is_null());
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom_live(std::ptr::null_mut(), 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_NULL_BAND
        );
        let uniform_config = RgsaddleBandConfig {
            spring: 0,
            spring_ks: std::ptr::null(),
            ..config
        };
        let uniform = unsafe { rgsaddle_band_create(&uniform_config, N as i64, 1, x.as_ptr()) };
        assert!(!uniform.is_null());
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom_live(uniform, 1, 1.0, 1, 0.0, 5, 1) },
            RGSADDLE_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom_live(uniform, 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_OK
        );
        unsafe { rgsaddle_band_free(uniform) };
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom_live(weighted, 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_INVALID_PARAMETER
        );
        assert_eq!(
            unsafe { rgsaddle_band_set_zoom(weighted, 1, 0.5, 1, 0.0, 5, 1) },
            RGSADDLE_INVALID_PARAMETER
        );
        unsafe { rgsaddle_band_free(weighted) };
    }
}
