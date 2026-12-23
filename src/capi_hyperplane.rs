//! Callback C ABI for engine-owned hyperplane sampling.
//!
//! The host samples one constrained ensemble per request, and rgflux
//! integrates over lambda. Both see their own ABI version: the callback of
//! the host runs behind one of this library.

use std::ffi::{CString, c_char, c_void};
use std::ptr;
use std::sync::OnceLock;

use crate::capi::rgflux::{ForRgflux, OWN_VERSION, Sampler, forward, loaded};
use crate::capi::{RGSADDLE_NULL_SURFACE, RgsaddleVersion};
use crate::projector::THERMODYNAMIC_DERIVATIVE;

/// One callback sampling request.
#[repr(C)]
pub struct RgsaddleHyperplaneBudget {
    /// ABI version.
    pub version: RgsaddleVersion,
    /// Reserved flags.
    pub flags: u64,
    /// Thermal energy.
    pub thermal: f64,
    /// Deterministic seed.
    pub seed: u64,
    /// Minimum warm-up steps.
    pub thermalize: i64,
    /// Steps between records.
    pub stride: i64,
    /// Requested records.
    pub samples: i64,
    /// Lambda, or NaN outside TI.
    pub lambda: f64,
    /// Whether positions are requested.
    pub positions: i32,
}

/// One borrowed callback observation.
#[repr(C)]
pub struct RgsaddleHyperplaneObservation {
    /// Constraint force along the positive unit normal.
    pub constraint_force: f64,
    /// Position of `dimension` entries, or null when not requested.
    pub position: *const f64,
    /// Projected force of `dimension` entries, or null when unavailable.
    pub projected_force: *const f64,
    /// `V_full - V_harmonic`, or NaN when not requested.
    pub thermodynamic_derivative: f64,
}

/// Emit one observation. Borrowed arrays need only live through this call.
pub type RgsaddleHyperplaneEmitFn =
    extern "C" fn(*mut c_void, *const RgsaddleHyperplaneObservation) -> i32;

/// Engine callback for one complete constrained ensemble.
pub type RgsaddleSampleHyperplaneFn = extern "C" fn(
    *mut c_void,
    *const f64,
    *const f64,
    usize,
    *const RgsaddleHyperplaneBudget,
    RgsaddleHyperplaneEmitFn,
    *mut c_void,
) -> i32;

/// Opaque callback sampler.
pub struct RgsaddleHyperplaneSampler {
    context: *mut c_void,
    sample: Option<RgsaddleSampleHyperplaneFn>,
    /// The rgflux sampler over [`relay`], whose context is this value.
    inner: *mut Sampler,
}

/// Fixed-plane TI settings.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RgsaddleHyperplaneTiConfig {
    /// ABI version.
    pub version: RgsaddleVersion,
    /// Reserved flags.
    pub flags: u64,
    /// Thermal energy.
    pub thermal: f64,
    /// Gauss--Legendre node count.
    pub nodes: i64,
    /// Minimum warm-up at every node.
    pub thermalize: i64,
    /// Steps between records.
    pub stride: i64,
    /// Records at every node.
    pub samples: i64,
    /// Blocks at every node.
    pub blocks: i64,
    /// First node seed.
    pub seed: u64,
}

/// Fixed-plane TI result.
#[repr(C)]
pub struct RgsaddleHyperplaneTiResult {
    /// `F_full - F_harmonic`.
    pub free_energy: f64,
    /// Propagated block standard error.
    pub error: f64,
    /// Engine evaluations when supplied; callback samplers report records.
    pub evaluations: i64,
}

/// The callback rgflux calls: the one of the host, with the version of this
/// library on the request.
extern "C" fn relay(
    sampler: *mut c_void,
    point: *const f64,
    normal: *const f64,
    dimension: usize,
    budget: *const RgsaddleHyperplaneBudget,
    emit: RgsaddleHyperplaneEmitFn,
    emit_context: *mut c_void,
) -> i32 {
    // SAFETY: rgflux passes back the context it was created with. That
    // sampler is live during the integration, and nothing borrows it
    // mutably.
    let sampler = unsafe { &*sampler.cast::<RgsaddleHyperplaneSampler>() };
    // SAFETY: the request is readable during the callback.
    let mut budget = unsafe { budget.read() };
    budget.version = OWN_VERSION;
    sampler.sample.map_or(RGSADDLE_NULL_SURFACE, |sample| {
        sample(
            sampler.context,
            point,
            normal,
            dimension,
            &budget,
            emit,
            emit_context,
        )
    })
}

/// Create an engine-owned callback sampler.
#[unsafe(no_mangle)]
pub extern "C" fn rgsaddle_hyperplane_sampler_create(
    context: *mut c_void,
    sample: Option<RgsaddleSampleHyperplaneFn>,
) -> *mut RgsaddleHyperplaneSampler {
    forward(|rgflux| {
        let sampler = Box::into_raw(Box::new(RgsaddleHyperplaneSampler {
            context,
            sample,
            inner: ptr::null_mut(),
        }));
        // rgflux refuses a null callback.
        let inner = (rgflux.hyperplane_sampler_create)(sampler.cast(), sample.and(Some(relay)));
        if inner.is_null() {
            // SAFETY: made above, and rgflux kept nothing.
            drop(unsafe { Box::from_raw(sampler) });
            return ptr::null_mut();
        }
        // SAFETY: made above, and no other reference to it exists.
        unsafe { (*sampler).inner = inner };
        sampler
    })
}

/// Stable observable name for `V_full - V_harmonic`.
#[unsafe(no_mangle)]
pub extern "C" fn rgsaddle_thermodynamic_derivative_observable() -> *const c_char {
    static POINTER: OnceLock<CString> = OnceLock::new();
    let name = POINTER.get_or_init(|| {
        CString::new(THERMODYNAMIC_DERIVATIVE).expect("thermodynamic derivative name")
    });
    name.as_ptr()
}

/// Free a callback sampler. Null is accepted.
///
/// # Safety
///
/// A non-null pointer must come from
/// [`rgsaddle_hyperplane_sampler_create`] and must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_hyperplane_sampler_free(sampler: *mut RgsaddleHyperplaneSampler) {
    if sampler.is_null() {
        return;
    }
    // SAFETY: ownership came from `rgsaddle_hyperplane_sampler_create`.
    let sampler = unsafe { Box::from_raw(sampler) };
    if let Some(rgflux) = loaded() {
        // SAFETY: the rgflux sampler belongs to this one alone.
        unsafe { (rgflux.hyperplane_sampler_free)(sampler.inner) };
    }
}

/// Run fixed-plane lambda TI through an engine callback.
///
/// # Safety
///
/// `sampler` must be a live sampler from the matching constructor. `point`
/// and `normal` must each address `dimension` doubles. `config` and
/// `result` must address initialized/readable and writable values,
/// respectively, for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_hyperplane_thermodynamic_integration(
    sampler: *mut RgsaddleHyperplaneSampler,
    point: *const f64,
    normal: *const f64,
    dimension: usize,
    config: *const RgsaddleHyperplaneTiConfig,
    result: *mut RgsaddleHyperplaneTiResult,
) -> i32 {
    forward(|rgflux| {
        let inner = if sampler.is_null() {
            ptr::null_mut()
        } else {
            // SAFETY: a sampler that is not null is live. `relay` borrows it
            // during the call, so this reads one field and holds nothing.
            unsafe { (*sampler).inner }
        };
        // SAFETY: rgflux asks of the other pointers what this entry asks.
        unsafe {
            let config = ForRgflux::new(config);
            (rgflux.hyperplane_thermodynamic_integration)(
                inner,
                point,
                normal,
                dimension,
                config.as_ptr(),
                result,
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermodynamic_derivative_observable_is_stable() {
        // SAFETY: returns a process-static NUL-terminated string.
        let name =
            unsafe { std::ffi::CStr::from_ptr(rgsaddle_thermodynamic_derivative_observable()) };
        assert_eq!(name.to_str().unwrap(), THERMODYNAMIC_DERIVATIVE);
    }
}
