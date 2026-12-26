//! C ABI for the FIRE schedule of a band and a minimum-mode search.

use rgmin::FireVariant;

use super::{
    RGSADDLE_INVALID_PARAMETER, RGSADDLE_NULL_BAND, RGSADDLE_NULL_REPORT, RGSADDLE_NULL_SESSION,
    RGSADDLE_OK, RgsaddleBand, RgsaddleMinMode, status_of,
};

/// Default FIRE schedule. Matches [`FireVariant::Rgmin`].
pub const RGSADDLE_FIRE_RGMIN: i32 = 0;
/// FIRE 2.0 as published by Guénolé et al. (2020). Matches
/// [`FireVariant::Guenole2020`].
pub const RGSADDLE_FIRE_GUENOLE2020: i32 = 1;

fn variant_of(code: i32) -> Result<FireVariant, i32> {
    match code {
        RGSADDLE_FIRE_RGMIN => Ok(FireVariant::Rgmin),
        RGSADDLE_FIRE_GUENOLE2020 => Ok(FireVariant::Guenole2020),
        _ => Err(RGSADDLE_INVALID_PARAMETER),
    }
}

fn code_of(variant: FireVariant) -> Result<i32, i32> {
    match variant {
        FireVariant::Rgmin => Ok(RGSADDLE_FIRE_RGMIN),
        FireVariant::Guenole2020 => Ok(RGSADDLE_FIRE_GUENOLE2020),
        _ => Err(RGSADDLE_INVALID_PARAMETER),
    }
}

/// # Safety
/// `band` must be a session from `rgsaddle_band_create` or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_set_fire_variant(band: *mut RgsaddleBand, code: i32) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    let Ok(variant) = variant_of(code) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let band = unsafe { &mut *band };
    match band.session.set_fire_variant(variant) {
        Ok(()) => RGSADDLE_OK,
        Err(err) => status_of(&err),
    }
}

/// # Safety
/// `band` must be a session from `rgsaddle_band_create` or null, and
/// `out` must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_band_fire_variant(
    band: *const RgsaddleBand,
    out: *mut i32,
) -> i32 {
    if band.is_null() {
        return RGSADDLE_NULL_BAND;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let band = unsafe { &*band };
    let Ok(code) = code_of(band.session.fire_variant()) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe {
        *out = code;
    }
    RGSADDLE_OK
}

/// # Safety
/// `session` must be a session from `rgsaddle_minmode_create` or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_set_fire_variant(
    session: *mut RgsaddleMinMode,
    code: i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    let Ok(variant) = variant_of(code) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    let session = unsafe { &mut *session };
    match session.session.set_fire_variant(variant) {
        Ok(()) => RGSADDLE_OK,
        Err(err) => status_of(&err),
    }
}

/// # Safety
/// `session` must be a session from `rgsaddle_minmode_create` or null,
/// and `out` must be writable or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_minmode_fire_variant(
    session: *const RgsaddleMinMode,
    out: *mut i32,
) -> i32 {
    if session.is_null() {
        return RGSADDLE_NULL_SESSION;
    }
    if out.is_null() {
        return RGSADDLE_NULL_REPORT;
    }
    let session = unsafe { &*session };
    let Ok(code) = code_of(session.session.fire_variant()) else {
        return RGSADDLE_INVALID_PARAMETER;
    };
    unsafe {
        *out = code;
    }
    RGSADDLE_OK
}
