//! C interface to the low-discrepancy design points of `eindir-core`.

use super::{RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, RGSADDLE_SHAPE, f64_len, stencil};

/// Write Halton point `index` of `eindir_core::halton_unit` in the unit
/// hypercube (ABI minor 89).
///
/// # Safety
/// `out` must be null or point to `dim` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_halton_point(index: u64, dim: i64, out: *mut f64) -> i32 {
    stencil::guard(|| {
        let Some(n) = f64_len(&[dim]).filter(|&n| n != 0) else {
            return RGSADDLE_SHAPE;
        };
        if out.is_null() {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let point = eindir_core::halton_unit(index, n);
        unsafe { std::ptr::copy_nonoverlapping(point.as_ptr(), out, n) };
        RGSADDLE_OK
    })
}
