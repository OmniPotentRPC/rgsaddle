//! Cartesian launch correction from measured mass-weighted vibrations.

use ndarray::{ArrayView1, ArrayView2};

use super::{
    RGSADDLE_INVALID_PARAMETER, RGSADDLE_OK, RGSADDLE_SHAPE, f64_len, stencil, write_doubles,
};

/// Compute a bounded shift for both IRC branches, or write a zero vector.
///
/// # Safety
///
/// The input arrays contain respectively n_atoms masses, 3*n_atoms forces,
/// n_modes curvatures and n_modes rows of 3*n_atoms components. The output
/// holds 3*n_atoms doubles, separate from those inputs. The buffers are
/// aligned, live during the call and untouched by other writers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsaddle_irc_launch_shift(
    n_atoms: i64,
    n_modes: i64,
    masses: *const f64,
    forces: *const f64,
    curvatures: *const f64,
    modes: *const f64,
    dx: f64,
    shift: *mut f64,
) -> i32 {
    stencil::guard(|| {
        let Some(dim) = f64_len(&[n_atoms, 3]) else {
            return RGSADDLE_SHAPE;
        };
        if n_modes <= 0 || n_modes > dim as i64 || f64_len(&[n_modes, n_atoms, 3]).is_none() {
            return RGSADDLE_SHAPE;
        }
        if masses.is_null()
            || forces.is_null()
            || curvatures.is_null()
            || modes.is_null()
            || shift.is_null()
        {
            return RGSADDLE_INVALID_PARAMETER;
        }
        let count = n_modes as usize;
        // All shape products fit in a Rust slice. No write precedes validation.
        let result = unsafe {
            crate::irc::launch_shift(
                ArrayView1::from_shape_ptr(n_atoms as usize, masses),
                ArrayView1::from_shape_ptr(dim, forces),
                ArrayView1::from_shape_ptr(count, curvatures),
                ArrayView2::from_shape_ptr((count, dim), modes),
                dx,
            )
        };
        match result {
            Ok(Some(delta)) => unsafe { write_doubles(shift, dim, delta.iter().copied()) },
            Ok(None) => unsafe { std::ptr::write_bytes(shift, 0, dim) },
            Err(error) => return stencil::fail(&error),
        }
        RGSADDLE_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_writes_a_complete_vector_only_on_success() {
        let mut output = [42.; 3];
        let run = |modes, dx, out: &mut [f64; 3]| unsafe {
            rgsaddle_irc_launch_shift(
                1,
                modes,
                [4.].as_ptr(),
                [-3., 2., 100.].as_ptr(),
                [-2., 4.].as_ptr(),
                [1., 0., 0., 0., 1., 0.].as_ptr(),
                dx,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(run(2, 1., &mut output), RGSADDLE_OK);
        assert_eq!(output, [0.375, 0.125, 0.]);
        assert_eq!(run(2, 0., &mut output), RGSADDLE_INVALID_PARAMETER);
        assert_eq!(run(i64::MAX, 1., &mut output), RGSADDLE_SHAPE);
        assert_eq!(output, [0.375, 0.125, 0.]);
        assert_eq!(run(2, 2., &mut output), RGSADDLE_OK);
        assert_eq!(output, [0.; 3]);
    }
}
