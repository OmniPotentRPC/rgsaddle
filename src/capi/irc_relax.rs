//! C entry point for polishing a deposited IRC geometry.

use std::ffi::c_void;

use ndarray::Array1;
use rgmin::Method;

use super::{
    CSurface, RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MISMATCH, RGSADDLE_INVALID_PARAMETER,
    RGSADDLE_NULL_SURFACE, RGSADDLE_OK, RGSADDLE_SHAPE, RgsaddleReport, RgsaddleSurfaceFn,
    RgsaddleVersion, f64_len, stamp_report, stencil, write_doubles,
};
use crate::relax::{RelaxConfig, relax_until_stop};

/// C layout of the endpoint controls, introduced in ABI 2.83.
#[repr(C)]
pub struct RgsaddleIrcRelaxConfig {
    /// Caller ABI.
    pub version: RgsaddleVersion,
    /// Reserved, must be zero.
    pub flags: u64,
    /// Strict largest atom force threshold. Zero selects the relaxation default.
    pub force_tol: f64,
    /// Positive initial step scale.
    pub initial_step: f64,
    /// Positive maximum displacement per atom.
    pub max_atom_move: f64,
    /// Iteration budget. Zero selects the relaxation default.
    pub max_steps: i64,
    /// Positive L-BFGS history length.
    pub memory: i64,
}

impl RgsaddleIrcRelaxConfig {
    fn controls(&self, dim: usize) -> Result<RelaxConfig, i32> {
        if self.version.major != RGSADDLE_ABI_MAJOR || self.version.minor < 83 {
            return Err(RGSADDLE_ABI_MISMATCH);
        }
        if self.flags != 0 || self.memory <= 0 || self.max_steps < 0 {
            return Err(RGSADDLE_INVALID_PARAMETER);
        }
        // A correction stores a pair of vectors in the geometry space.
        let memory = usize::try_from(self.memory).map_err(|_| RGSADDLE_SHAPE)?;
        if f64_len(&[dim as i64, self.memory, 2]).is_none() {
            return Err(RGSADDLE_SHAPE);
        }
        let mut config = RelaxConfig::default()
            .with_method(Method::lbfgs_with_memory(memory))
            .with_initial_step(self.initial_step)
            .with_max_atom_move(self.max_atom_move);
        if self.force_tol != 0.0 {
            config.force_tol = self.force_tol;
        }
        if self.max_steps != 0 {
            config.max_steps = usize::try_from(self.max_steps).map_err(|_| RGSADDLE_SHAPE)?;
        }
        Ok(config)
    }
}

/// Relax a single IRC endpoint with the capped L-BFGS geometry step.
///
/// # Safety
/// `positions` holds 3 * `n_atoms` writable doubles. The config, positions,
/// energy and report are disjoint and valid for the call. The surface writes
/// one energy and all gradient components and does not retain the buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_relax(
    config: *const RgsaddleIrcRelaxConfig,
    n_atoms: i64,
    positions: *mut f64,
    surface: Option<RgsaddleSurfaceFn>,
    user: *mut c_void,
    energy: *mut f64,
    out: *mut RgsaddleReport,
) -> i32 {
    stencil::guard(|| {
        let Some(surface) = surface else {
            return RGSADDLE_NULL_SURFACE;
        };
        let Some(dim) = f64_len(&[n_atoms, 3]).filter(|&n| n != 0) else {
            return RGSADDLE_SHAPE;
        };
        if config.is_null() || positions.is_null() || energy.is_null() || out.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let cfg = unsafe { &*config };
        let controls = match cfg.controls(dim) {
            Ok(value) => value,
            Err(code) => return code,
        };
        let point = CSurface::point(surface, user, n_atoms);
        let start = Array1::from(unsafe { std::slice::from_raw_parts(positions, dim) }.to_vec());
        // The host owns the cell. Each callback receives a Cartesian row.
        let relaxed = match relax_until_stop(&point, start, [[0.0; 3]; 3], &controls) {
            Ok((value, _)) => value,
            Err(error) => return stencil::fail(&error),
        };
        let Some(evaluations) = point.evaluation_rows_checked() else {
            return RGSADDLE_SHAPE;
        };
        let mut report = RgsaddleReport {
            version: cfg.version,
            flags: 0,
            status: i32::from(relaxed.max_force < controls.force_tol),
            evaluations,
            max_force: relaxed.max_force,
            ci_index: -1,
            iteration: relaxed.steps as i64,
            curvature: 0.0,
            rotations: 0,
        };
        stamp_report(&mut report);
        unsafe {
            write_doubles(positions, dim, relaxed.positions.iter().copied());
            energy.write(relaxed.energy);
            out.write(report);
        }
        RGSADDLE_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capi::{
        RGSADDLE_ABI_MINOR, RGSADDLE_NON_FINITE, RGSADDLE_SURFACE_FAILED, RgsaddleSurfaceRequest,
    };

    #[derive(Default)]
    struct Well {
        calls: i32,
        fail_at: i32,
        omit_force: bool,
    }

    extern "C" fn well(user: *mut c_void, req: *mut RgsaddleSurfaceRequest) -> i32 {
        let state = unsafe { &mut *user.cast::<Well>() };
        state.calls += 1;
        if state.calls == state.fail_at {
            return -1;
        }
        let req = unsafe { &mut *req };
        if req.n_images != 1 || req.n_atoms != 1 {
            return -2;
        }
        let x = unsafe { std::slice::from_raw_parts(req.positions, 3) };
        unsafe {
            req.energies
                .write(x.iter().map(|t| t * t).sum::<f64>() / 2.0);
            if !state.omit_force {
                req.gradients.copy_from_nonoverlapping(x.as_ptr(), 3);
            }
        }
        RGSADDLE_OK
    }

    fn controls() -> RgsaddleIrcRelaxConfig {
        RgsaddleIrcRelaxConfig {
            version: RgsaddleVersion {
                major: RGSADDLE_ABI_MAJOR,
                minor: RGSADDLE_ABI_MINOR,
            },
            flags: 0,
            force_tol: 0.0,
            initial_step: 1.0,
            max_atom_move: 0.2,
            max_steps: 0,
            memory: 5,
        }
    }

    fn relax(
        cfg: &RgsaddleIrcRelaxConfig,
        x: &mut [f64; 3],
        state: &mut Well,
        energy: &mut f64,
    ) -> Result<RgsaddleReport, i32> {
        let mut out = std::mem::MaybeUninit::uninit();
        let rc = unsafe {
            rgsaddle_irc_relax(
                cfg,
                1,
                x.as_mut_ptr(),
                Some(well),
                std::ptr::from_mut(state).cast(),
                energy,
                out.as_mut_ptr(),
            )
        };
        if rc != RGSADDLE_OK {
            return Err(rc);
        }
        Ok(unsafe { out.assume_init() })
    }

    #[test]
    fn accepted_step_and_force_are_for_the_same_point() {
        let mut x = [0.6, 0.8, 0.0];
        let mut energy = -1.0;
        let mut state = Well::default();
        let mut cfg = controls();
        cfg.max_steps = 1;
        let report = relax(&cfg, &mut x, &mut state, &mut energy).unwrap();
        assert_eq!((report.status, report.iteration), (0, 1));
        assert_eq!(report.evaluations, state.calls);
        assert!((x[0] - 0.48).abs() < 1e-14 && (x[1] - 0.64).abs() < 1e-14);
        assert!((report.max_force - 0.8).abs() < 1e-14);
        assert!((energy - 0.32).abs() < 1e-14);
        let report = relax(&controls(), &mut x, &mut state, &mut energy).unwrap();
        assert_eq!(report.status, 1);
        assert!(report.max_force < crate::relax::DEFAULT_FORCE_TOL);
        let report = relax(&controls(), &mut x, &mut state, &mut energy).unwrap();
        assert_eq!(
            (report.status, report.iteration, report.evaluations),
            (1, 0, 1)
        );
    }

    #[test]
    fn callback_errors_do_not_publish_partial_results() {
        let mut x = [1.0, 0.0, 0.0];
        let mut energy = -42.0;
        let mut state = Well {
            fail_at: 3,
            ..Well::default()
        };
        let cfg = controls();
        assert_eq!(
            relax(&cfg, &mut x, &mut state, &mut energy).err(),
            Some(RGSADDLE_SURFACE_FAILED)
        );
        assert_eq!(state.calls, 3);
        state.omit_force = true;
        assert_eq!(
            relax(&cfg, &mut x, &mut state, &mut energy).err(),
            Some(RGSADDLE_NON_FINITE)
        );
        assert_eq!(x, [1.0, 0.0, 0.0]);
        assert_eq!(energy, -42.0);
    }

    #[test]
    fn malformed_controls_never_call_the_surface() {
        let mut state = Well::default();
        let mut invalid =
            |cfg: RgsaddleIrcRelaxConfig| relax(&cfg, &mut [0.0; 3], &mut state, &mut 0.0).err();
        let mut cfg = controls();
        cfg.version.minor = 82;
        assert_eq!(invalid(cfg), Some(RGSADDLE_ABI_MISMATCH));
        for cfg in [
            RgsaddleIrcRelaxConfig {
                flags: 1,
                ..controls()
            },
            RgsaddleIrcRelaxConfig {
                max_steps: -1,
                ..controls()
            },
            RgsaddleIrcRelaxConfig {
                force_tol: f64::NAN,
                ..controls()
            },
            RgsaddleIrcRelaxConfig {
                memory: 0,
                ..controls()
            },
        ] {
            assert_eq!(invalid(cfg), Some(RGSADDLE_INVALID_PARAMETER));
        }
        assert_eq!(state.calls, 0);
    }
}
