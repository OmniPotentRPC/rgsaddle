//! PAFI and OH-TST sessions. rgflux owns the methods and the handles, and
//! each entry forwards to it through [`super::rgflux`].

use std::ffi::c_void;

use super::rgflux::{ForRgflux, OWN_VERSION, Opaque, forward, loaded};
use super::{RGSADDLE_OK, RgsaddleVersion};

/// The point-surface callback used by the PAFI and OH-TST C handles.
pub type RgsaddlePointSurfaceFn =
    extern "C" fn(*mut c_void, i64, *const f64, *mut f64, *mut f64) -> i32;

/// PAFI configuration over the C ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddlePafiConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. Reserved; write zero.
    pub flags: u64,
    /// Thermal energy `kT` in the surface's energy unit.
    pub thermal: f64,
    /// Overdamped mobility `mu`.
    pub mobility: f64,
    /// Overdamped integration time step.
    pub time_step: f64,
    /// Steps discarded per hyperplane before recording.
    pub thermalize: i64,
    /// Steps between recorded samples.
    pub stride: i64,
    /// Recorded samples per hyperplane.
    pub samples: i64,
    /// Contiguous blocks for block averaging.
    pub blocks: i64,
    /// Random seed for the Langevin noise.
    pub seed: u64,
    /// Nonzero removes center-of-mass drift for multi-atom paths.
    pub fix_com: i32,
    /// Number of configurations retained per hyperplane.
    pub retain: i64,
    /// Positive target barrier error enables adaptive rounds; non-positive runs one pass.
    pub target_error: f64,
    /// Maximum adaptive resampling rounds.
    pub max_rounds: i64,
}

/// PAFI barrier summary returned after `rgsaddle_pafi_run`.
#[repr(C)]
pub struct RgsaddlePafiResult {
    /// ABI version stamped by the library.
    pub version: RgsaddleVersion,
    /// Bit flags. Zeroed by the library.
    pub flags: u64,
    /// Free-energy barrier maximum relative to the reactant plane.
    pub barrier: f64,
    /// Propagated block standard error at the barrier.
    pub barrier_error: f64,
    /// Zero-based index of the dividing hyperplane in the profile.
    pub dividing: i64,
    /// Total recorded samples summed over hyperplanes and rounds.
    pub samples: i64,
    /// Total surface evaluations summed over hyperplanes and rounds.
    pub evaluations: i64,
}

/// Opaque PAFI session created by [`rgsaddle_pafi_create`].
#[repr(transparent)]
pub struct RgsaddlePafi(Opaque);

/// # Safety
/// `config` and `frames` are required. `frames` holds `n_frames * n_dof`
/// doubles row-major. `arcs`, when non-null and `n_arcs > 0`, holds
/// `n_arcs` increasing arc values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pafi_create(
    config: *const RgsaddlePafiConfig,
    n_frames: i64,
    n_dof: i64,
    frames: *const f64,
    arcs: *const f64,
    n_arcs: i64,
) -> *mut RgsaddlePafi {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe {
        let config = ForRgflux::new(config);
        (rgflux.pafi_create)(config.as_ptr(), n_frames, n_dof, frames, arcs, n_arcs)
    })
}

/// # Safety
/// `session` and `config` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pafi_set_config(
    session: *mut RgsaddlePafi,
    config: *const RgsaddlePafiConfig,
) -> i32 {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe {
        let config = ForRgflux::new(config);
        (rgflux.pafi_set_config)(session, config.as_ptr())
    })
}

/// # Safety
/// `session` must be valid; `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pafi_run(
    session: *mut RgsaddlePafi,
    surface: Option<RgsaddlePointSurfaceFn>,
    user: *mut c_void,
) -> i32 {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe { (rgflux.pafi_run)(session, surface, user) })
}

/// # Safety
/// `session` and `out` are valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pafi_result(
    session: *const RgsaddlePafi,
    out: *mut RgsaddlePafiResult,
) -> i32 {
    forward(|rgflux| {
        // SAFETY: rgflux asks of the pointers what this entry asks.
        let status = unsafe { (rgflux.pafi_result)(session, out) };
        if status == RGSADDLE_OK {
            // SAFETY: the call succeeded, so it wrote `out`.
            unsafe { (*out).version = OWN_VERSION };
        }
        status
    })
}

/// # Safety
/// Every non-null array pointer must hold at least `capacity` doubles.
/// `written` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pafi_profile(
    session: *const RgsaddlePafi,
    arcs: *mut f64,
    gradients: *mut f64,
    gradient_errors: *mut f64,
    free_energy: *mut f64,
    free_energy_errors: *mut f64,
    capacity: i64,
    written: *mut i64,
) -> i32 {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe {
        (rgflux.pafi_profile)(
            session,
            arcs,
            gradients,
            gradient_errors,
            free_energy,
            free_energy_errors,
            capacity,
            written,
        )
    })
}

/// # Safety
/// `session` must come from `rgsaddle_pafi_create` and be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_pafi_free(session: *mut RgsaddlePafi) {
    if let Some(rgflux) = loaded() {
        // SAFETY: the session came from this library, which accepts null.
        unsafe { (rgflux.pafi_free)(session) };
    }
}

/// OH-TST configuration over the C ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleOhtstConfig {
    /// ABI version this value was built against.
    pub version: RgsaddleVersion,
    /// Bit flags. Reserved; write zero.
    pub flags: u64,
    /// Thermal energy `kT` in the surface's energy unit.
    pub thermal: f64,
    /// Hyperplane sampler time step.
    pub sample_time_step: f64,
    /// Hyperplane sampler Langevin friction.
    pub sample_friction: f64,
    /// Hyperplane sampler burn-in steps.
    pub sample_burn_in: i64,
    /// Steps between hyperplane sampler records.
    pub sample_stride: i64,
    /// Hyperplane sampler records.
    pub sample_records: i64,
    /// Contiguous blocks for hyperplane sampler error estimation.
    pub sample_blocks: i64,
    /// Random seed for hyperplane sampling.
    pub sample_seed: u64,
    /// Number of plane configurations retained for shooting starts.
    pub sample_retain: i64,
    /// Hyperplane integrator: 0 BAOAB, 1 GHMC.
    pub sample_integrator: i32,
    /// Shooting trajectory Langevin friction (`>= 0`).
    pub shooting_friction: f64,
    /// Shooting trajectory integration time step.
    pub shooting_time_step: f64,
    /// Steps per forward and backward half-trajectory.
    pub shooting_steps: i64,
    /// Steps between transmission checkpoints.
    pub shooting_check_every: i64,
    /// Consecutive checkpoint commitment threshold, or 0 to run to the end.
    pub shooting_commit: i64,
    /// Total shooting trajectories.
    pub shooting_shots: i64,
    /// Contiguous blocks for shooting error estimation.
    pub shooting_blocks: i64,
    /// Random seed for shooting velocities and noise.
    pub shooting_seed: u64,
    /// Crossing counting rule: 0 final state, 1 first crossing.
    pub counting: i32,
}

/// OH-TST transmission summary returned after `rgsaddle_ohtst_run`.
#[repr(C)]
pub struct RgsaddleOhtstResult {
    /// ABI version stamped by the library.
    pub version: RgsaddleVersion,
    /// Bit flags. Zeroed by the library.
    pub flags: u64,
    /// Transmission coefficient `kappa` at the end of the halves.
    pub kappa: f64,
    /// Block standard error of `kappa`.
    pub error: f64,
    /// Shots whose halves both reached a state.
    pub shots: i64,
    /// Shots that ended unassigned.
    pub unassigned: i64,
    /// Shots counted as reactive.
    pub reactive: i64,
    /// Backward halves that recrossed the dividing plane.
    pub recrossed: i64,
    /// Surface evaluations spent during shooting.
    pub evaluations: i64,
}

/// Opaque OH-TST session created by [`rgsaddle_ohtst_create`].
#[repr(transparent)]
pub struct RgsaddleOhtst(Opaque);

/// # Safety
/// `config`, `point` and `normal` are required. `point` and `normal`
/// each hold `n_dof` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_ohtst_create(
    config: *const RgsaddleOhtstConfig,
    n_dof: i64,
    point: *const f64,
    normal: *const f64,
) -> *mut RgsaddleOhtst {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe {
        let config = ForRgflux::new(config);
        (rgflux.ohtst_create)(config.as_ptr(), n_dof, point, normal)
    })
}

/// # Safety
/// `session` and `config` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_ohtst_set_config(
    session: *mut RgsaddleOhtst,
    config: *const RgsaddleOhtstConfig,
) -> i32 {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe {
        let config = ForRgflux::new(config);
        (rgflux.ohtst_set_config)(session, config.as_ptr())
    })
}

/// # Safety
/// `session` must be valid; `surface` is called with `user`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_ohtst_run(
    session: *mut RgsaddleOhtst,
    surface: Option<RgsaddlePointSurfaceFn>,
    user: *mut c_void,
) -> i32 {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe { (rgflux.ohtst_run)(session, surface, user) })
}

/// # Safety
/// `session` and `out` are valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_ohtst_result(
    session: *const RgsaddleOhtst,
    out: *mut RgsaddleOhtstResult,
) -> i32 {
    forward(|rgflux| {
        // SAFETY: rgflux asks of the pointers what this entry asks.
        let status = unsafe { (rgflux.ohtst_result)(session, out) };
        if status == RGSADDLE_OK {
            // SAFETY: the call succeeded, so it wrote `out`.
            unsafe { (*out).version = OWN_VERSION };
        }
        status
    })
}

/// # Safety
/// `times` and `kappa_of_t`, when non-null, hold at least `capacity`
/// doubles. `written` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_ohtst_curve(
    session: *const RgsaddleOhtst,
    times: *mut f64,
    kappa_of_t: *mut f64,
    capacity: i64,
    written: *mut i64,
) -> i32 {
    // SAFETY: rgflux asks of the pointers what this entry asks.
    forward(|rgflux| unsafe { (rgflux.ohtst_curve)(session, times, kappa_of_t, capacity, written) })
}

/// # Safety
/// `session` must come from `rgsaddle_ohtst_create` and be freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_ohtst_free(session: *mut RgsaddleOhtst) {
    if let Some(rgflux) = loaded() {
        // SAFETY: the session came from this library, which accepts null.
        unsafe { (rgflux.ohtst_free)(session) };
    }
}
