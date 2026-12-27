//! Certified inertia of a shifted symmetric pencil.
//!
//! [`pencil_inertia`] encloses `A - shift B` entrywise with
//! [`rgsafemath_core::Interval`] and reads the inertia from an `LBL^T`
//! factorization whose pivot enclosures exclude zero. A supplied `B` is
//! proved positive definite with [`rgsafemath_core::proves_positive_definite`]
//! on a matrix below the enclosure of the symmetrized `B`. An unproved `B`
//! is refused. A pivot enclosure that contains zero is refused, so a count
//! of both signs uses these enclosed pivots.

use ndarray::ArrayView2;

use super::SaddleError;
use rgsafemath_core::Interval;

/// Inertia of a shifted symmetric matrix.
///
/// `negative`, `zero` and `positive` count the eigenvalues below, at and
/// above the shift. A successful return has `zero == 0`: a pivot enclosure
/// that contains zero is [`SaddleError::Singular`] rather than a zero count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inertia {
    /// Eigenvalues below the shift.
    pub negative: usize,
    /// Eigenvalues at the shift. Always `0` on success.
    pub zero: usize,
    /// Eigenvalues above the shift.
    pub positive: usize,
}

/// Sylvester inertia of the symmetric matrix `A - shift B`.
///
/// `a` and `b` are symmetrised by the enclosure of `(m + m^T) / 2`.
/// `b = None` is the identity. Each entry of `A - shift B` is an
/// [`Interval`] enclosure of the exact product and subtraction. The inertia
/// is the sign pattern of the `LBL^T` pivots of that enclosure. A pivot whose
/// enclosure contains zero is refused, so the sign a nearest rounding would
/// report is not used as a count.
///
/// For a symmetric positive definite `B`, `negative` is the number of
/// eigenvalues of `A x = lambda B x` below `shift`.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `a` or `b` is not square of one order;
/// [`SaddleError::NonFinite`] for a non-finite entry or shift;
/// [`SaddleError::Singular`] when a pivot enclosure contains zero.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::eigensolve::pencil_inertia;
///
/// let a = array![[2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 5.0]];
/// let inertia = pencil_inertia(a.view(), None, 3.0)?;
/// assert_eq!((inertia.negative, inertia.zero, inertia.positive), (2, 0, 1));
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn pencil_inertia(
    a: ArrayView2<f64>,
    b: Option<ArrayView2<f64>>,
    shift: f64,
) -> Result<Inertia, SaddleError> {
    Ok(pencil_inertia_gap(a, b, shift)?.0)
}

/// [`pencil_inertia`] plus a lower bound on the distance from `shift` to
/// every eigenvalue. The bound is zero when only the enclosed elimination
/// ran, which still certifies the signs.
pub fn pencil_inertia_gap(
    a: ArrayView2<f64>,
    b: Option<ArrayView2<f64>>,
    shift: f64,
) -> Result<(Inertia, f64), SaddleError> {
    if !shift.is_finite() {
        return Err(SaddleError::NonFinite("pencil_inertia shift"));
    }
    let n = a.nrows();
    if a.ncols() != n {
        return Err(SaddleError::Shape("pencil_inertia needs a square A".into()));
    }
    if b.is_some_and(|b| b.dim() != (n, n)) {
        return Err(SaddleError::Shape(
            "pencil_inertia needs a B of the order of A".into(),
        ));
    }
    if n == 0 {
        return Ok((Inertia::default(), 0.0));
    }
    if let Some(b) = b {
        let lower = overlap_lower(b);
        if !lower.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("pencil_inertia matrix"));
        }
        let proved = rgsafemath_core::proves_positive_definite(
            lower,
            n,
            rgsafemath_core::StorageOrder::RowMajor,
            0.0,
        )
        .map_err(|err| SaddleError::Solver(format!("pencil_inertia B: {err}")))?;
        if !proved {
            return Err(SaddleError::Invalid(
                "pencil_inertia B is not proved positive definite".into(),
            ));
        }
    }
    if b.is_none()
        && let Some((negative, zero, positive, gap)) =
            super::contour_band::banded_certified_inertia(a, shift)
    {
        return Ok((
            Inertia {
                negative,
                zero,
                positive,
            },
            gap,
        ));
    }
    let enclosed = enclose_shifted(a, b, shift)?;
    #[cfg(feature = "faer")]
    if n >= FAST_ORDER
        && let Some(certified) = inertia_from_factors(&enclosed, n)?
    {
        return Ok(certified);
    }
    Ok((inertia_from_enclosures(&enclosed, n)?, 0.0))
}

/// Orders at which faer's `LBL^T` is certified from its residual.
/// Smaller orders run the enclosed elimination directly.
const FAST_ORDER: usize = 48;

fn enclose_shifted(
    a: ArrayView2<f64>,
    b: Option<ArrayView2<f64>>,
    shift: f64,
) -> Result<Vec<Interval>, SaddleError> {
    let n = a.nrows();
    let shift = Interval::point(shift);
    let mut out = vec![Interval::point(0.0); n * n];
    for i in 0..n {
        for j in 0..=i {
            let entry = shifted_entry(a, b, shift, i, j)?;
            out[i * n + j] = entry;
            out[j * n + i] = entry;
        }
    }
    Ok(out)
}

fn shifted_entry(
    a: ArrayView2<f64>,
    b: Option<ArrayView2<f64>>,
    shift: Interval,
    i: usize,
    j: usize,
) -> Result<Interval, SaddleError> {
    let left = term(a[(i, j)], b_entry(b, i, j), shift)?;
    let right = term(a[(j, i)], b_entry(b, j, i), shift)?;
    let average = left.add_interval(right).div_scalar(2.0);
    if !average.is_finite() {
        return Err(SaddleError::NonFinite("pencil_inertia matrix"));
    }
    Ok(average)
}

/// A matrix below every matrix in the enclosure of the symmetrized `B`.
///
/// Positive definiteness of this matrix proves the same for every matrix in
/// that enclosure, and so for the symmetrized `B`.
fn overlap_lower(b: ArrayView2<f64>) -> Vec<f64> {
    let n = b.nrows();
    let mut lower = vec![0.0; n * n];
    for i in 0..n {
        let mut radius = Interval::point(0.0);
        for j in 0..n {
            let enclosed = enclosed_sym(b, i, j);
            let mid = enclosed.midpoint();
            lower[i * n + j] = mid;
            let off = enclosed.sub_interval(Interval::point(mid));
            radius = radius.add_interval(Interval::point(off.lo.abs().max(off.hi.abs())));
        }
        let diagonal = enclosed_sym(b, i, i);
        lower[i * n + i] = Interval::point(diagonal.lo).sub_interval(radius).lo;
    }
    lower
}

fn enclosed_sym(b: ArrayView2<f64>, i: usize, j: usize) -> Interval {
    Interval::point(b[(i, j)])
        .add_interval(Interval::point(b[(j, i)]))
        .div_scalar(2.0)
}

fn b_entry(b: Option<ArrayView2<f64>>, i: usize, j: usize) -> f64 {
    match b {
        Some(b) => b[(i, j)],
        None if i == j => 1.0,
        None => 0.0,
    }
}

fn term(a_ij: f64, b_ij: f64, shift: Interval) -> Result<Interval, SaddleError> {
    if !a_ij.is_finite() || !b_ij.is_finite() {
        return Err(SaddleError::NonFinite("pencil_inertia matrix"));
    }
    Ok(Interval::point(a_ij).sub_interval(shift.mul_interval(Interval::point(b_ij))))
}

fn classify(pivot: Interval, index: usize, inertia: &mut Inertia) -> Result<(), SaddleError> {
    if !pivot.is_finite() {
        return Err(SaddleError::NonFinite("pencil_inertia pivot"));
    }
    if pivot.lo > 0.0 {
        inertia.positive += 1;
    } else if pivot.hi < 0.0 {
        inertia.negative += 1;
    } else {
        return Err(SaddleError::Singular(index));
    }
    Ok(())
}

fn recip(value: Interval) -> Result<Interval, ()> {
    if !value.is_finite() || (value.lo <= 0.0 && value.hi >= 0.0) {
        return Err(());
    }
    let left = Interval::point(1.0).div_scalar(value.hi);
    let right = Interval::point(1.0).div_scalar(value.lo);
    if !left.is_finite() || !right.is_finite() {
        return Err(());
    }
    Ok(left.join(right))
}

fn magnitude(value: Interval) -> f64 {
    value.lo.abs().max(value.hi.abs())
}

enum Pivot {
    One(usize),
    Two(usize),
}

fn select_pivot(matrix: &[Interval], n: usize, k: usize) -> Pivot {
    if k + 1 >= n {
        return Pivot::One(k);
    }
    let alpha = 0.125 * (1.0 + 17.0_f64.sqrt());
    let diagonal = magnitude(matrix[k * n + k]);
    let mut column = 0.0_f64;
    let mut row = k + 1;
    for i in (k + 1)..n {
        let value = magnitude(matrix[i * n + k]);
        if value > column {
            column = value;
            row = i;
        }
    }
    if diagonal >= alpha * column {
        return Pivot::One(k);
    }
    let mut across = 0.0_f64;
    for i in k..n {
        if i == row {
            continue;
        }
        across = across.max(magnitude(matrix[i * n + row]));
    }
    if diagonal * across >= alpha * column * column {
        Pivot::One(k)
    } else if magnitude(matrix[row * n + row]) >= alpha * across {
        Pivot::One(row)
    } else {
        Pivot::Two(row)
    }
}

fn swap_symmetric(matrix: &mut [Interval], n: usize, p: usize, q: usize) {
    if p == q {
        return;
    }
    for i in 0..n {
        matrix.swap(i * n + p, i * n + q);
    }
    for j in 0..n {
        matrix.swap(p * n + j, q * n + j);
    }
}

fn record_block(
    diagonal: Interval,
    other: Interval,
    off: Interval,
    index: usize,
    inertia: &mut Inertia,
) -> Result<(), SaddleError> {
    let det = diagonal.mul_interval(other).sub_interval(off.square());
    if !det.is_finite() {
        return Err(SaddleError::NonFinite("pencil_inertia pivot"));
    }
    if det.hi < 0.0 {
        inertia.negative += 1;
        inertia.positive += 1;
        Ok(())
    } else if det.lo > 0.0 {
        classify(diagonal, index, inertia)?;
        if diagonal.lo > 0.0 {
            inertia.positive += 1;
        } else if diagonal.hi < 0.0 {
            inertia.negative += 1;
        }
        Ok(())
    } else {
        Err(SaddleError::Singular(index))
    }
}

fn eliminate_one(
    matrix: &mut [Interval],
    n: usize,
    k: usize,
    inertia: &mut Inertia,
) -> Result<(), SaddleError> {
    let pivot = matrix[k * n + k];
    classify(pivot, k, inertia)?;
    if k + 1 == n {
        return Ok(());
    }
    let inverse = recip(pivot).map_err(|()| SaddleError::Singular(k))?;
    let mut column = vec![Interval::point(0.0); n - k - 1];
    for (slot, i) in ((k + 1)..n).enumerate() {
        column[slot] = matrix[i * n + k];
    }
    for (i_slot, i) in ((k + 1)..n).enumerate() {
        let factor = column[i_slot].mul_interval(inverse);
        for (j_slot, j) in ((k + 1)..=i).enumerate() {
            let updated = matrix[i * n + j].sub_interval(factor.mul_interval(column[j_slot]));
            matrix[i * n + j] = updated;
            matrix[j * n + i] = updated;
        }
    }
    Ok(())
}

fn eliminate_two(
    matrix: &mut [Interval],
    n: usize,
    k: usize,
    inertia: &mut Inertia,
) -> Result<(), SaddleError> {
    let diagonal = matrix[k * n + k];
    let other = matrix[(k + 1) * n + (k + 1)];
    let off = matrix[(k + 1) * n + k];
    record_block(diagonal, other, off, k, inertia)?;
    let det = diagonal.mul_interval(other).sub_interval(off.square());
    let inverse = recip(det).map_err(|()| SaddleError::Singular(k))?;
    let width = n - k - 2;
    let mut left = vec![Interval::point(0.0); width];
    let mut right = vec![Interval::point(0.0); width];
    for (slot, i) in ((k + 2)..n).enumerate() {
        left[slot] = matrix[i * n + k];
        right[slot] = matrix[i * n + k + 1];
    }
    for (i_slot, i) in ((k + 2)..n).enumerate() {
        for (j_slot, j) in ((k + 2)..=i).enumerate() {
            let form = |a: Interval, b: Interval, c: Interval, d: Interval| {
                a.mul_interval(b).mul_interval(c).mul_interval(d)
            };
            let correction = form(other, left[i_slot], left[j_slot], inverse)
                .sub_interval(form(off, left[i_slot], right[j_slot], inverse))
                .sub_interval(form(off, right[i_slot], left[j_slot], inverse))
                .add_interval(form(diagonal, right[i_slot], right[j_slot], inverse));
            let updated = matrix[i * n + j].sub_interval(correction);
            matrix[i * n + j] = updated;
            matrix[j * n + i] = updated;
        }
    }
    Ok(())
}

fn inertia_from_enclosures(enclosed: &[Interval], n: usize) -> Result<Inertia, SaddleError> {
    let mut matrix = enclosed.to_vec();
    let mut inertia = Inertia::default();
    let mut k = 0;
    while k < n {
        match select_pivot(&matrix, n, k) {
            Pivot::One(row) => {
                swap_symmetric(&mut matrix, n, k, row);
                eliminate_one(&mut matrix, n, k, &mut inertia)?;
                k += 1;
            }
            Pivot::Two(row) => {
                swap_symmetric(&mut matrix, n, k + 1, row);
                eliminate_two(&mut matrix, n, k, &mut inertia)?;
                k += 2;
            }
        }
    }
    Ok(inertia)
}

/// `Some` when the residual certificate proves every pivot sign.
/// `None` when the bound is too wide and the enclosed elimination must run.
#[cfg(feature = "faer")]
fn inertia_from_factors(
    enclosed: &[Interval],
    n: usize,
) -> Result<Option<(Inertia, f64)>, SaddleError> {
    let (mid, rad) = midpoint_radius(enclosed);
    let mut matrix = faer::Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            matrix[(i, j)] = mid[i * n + j];
        }
    }
    let previous = faer::get_global_parallelism();
    faer::set_global_parallelism(faer::Par::Seq);
    let factor = matrix.lblt(faer::Side::Lower);
    faer::set_global_parallelism(previous);
    let Some((gap, delta)) = certified_gap(&factor, &mid, &rad, n)? else {
        return Ok(None);
    };
    let inertia = match block_inertia(&factor, delta, n) {
        Ok(inertia) => inertia,
        Err(SaddleError::Singular(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    Ok(Some((inertia, gap)))
}

#[cfg(feature = "faer")]
fn midpoint_radius(enclosed: &[Interval]) -> (Vec<f64>, Vec<f64>) {
    let mut mid = vec![0.0; enclosed.len()];
    let mut rad = vec![0.0; enclosed.len()];
    for (slot, value) in enclosed.iter().copied().enumerate() {
        let center = value.midpoint();
        mid[slot] = center;
        let below = Interval::point(center).sub_interval(Interval::point(value.lo));
        let above = Interval::point(center).sub_interval(Interval::point(value.hi));
        rad[slot] = [below.lo, below.hi, above.lo, above.hi]
            .into_iter()
            .map(f64::abs)
            .fold(0.0, f64::max);
    }
    (mid, rad)
}

/// Lower bound on the distance from zero of the block-diagonal factor, after
/// the residual of `P (A - shift B) P^T - L B L^T` has been subtracted.
/// `None` when that bound does not exclude zero.
#[cfg(feature = "faer")]
fn certified_gap(
    factor: &faer::linalg::solvers::Lblt<f64>,
    mid: &[f64],
    rad: &[f64],
    n: usize,
) -> Result<Option<(f64, f64)>, SaddleError> {
    let l_norm = one_norm_of(factor.L(), n)?;
    let inverse_norm = inverse_one_norm(factor.L(), l_norm, n, true)?;
    let inverse_inf = inverse_one_norm(factor.L(), l_norm, n, false)?;
    let (Some(inverse_norm), Some(inverse_inf)) = (inverse_norm, inverse_inf) else {
        return Ok(None);
    };
    let inverse_two = super::contour_band::sqrt_up(
        Interval::point(inverse_norm)
            .mul_interval(Interval::point(inverse_inf))
            .hi,
    );
    let parts = residual_parts(factor, mid, n)?;
    let radius = frobenius_upper(rad);
    let l_frobenius = frobenius_upper(&parts.l);
    let y_radius = parts.y_radius;
    let gap = block_gap(factor, n)?;
    let decide = |residual: f64| -> Option<(f64, f64)> {
        let perturbation = Interval::point(residual)
            .add_interval(Interval::point(radius))
            .add_interval(Interval::point(l_frobenius).mul_interval(Interval::point(y_radius)))
            .hi;
        let delta = Interval::point(inverse_two)
            .mul_interval(Interval::point(inverse_two))
            .mul_interval(Interval::point(perturbation))
            .hi;
        if gap > delta {
            let cleared = Interval::point(gap).sub_interval(Interval::point(delta)).lo;
            Some((cleared, delta))
        } else {
            None
        }
    };
    if let Some(bound) = normwise_residual(&parts, n)
        && let Some(cleared) = decide(bound)
    {
        return Ok(Some(cleared));
    }
    let residual = exact_residual(&parts, n)?;
    Ok(decide(residual))
}

#[cfg(feature = "faer")]
fn block_inertia(
    factor: &faer::linalg::solvers::Lblt<f64>,
    delta: f64,
    n: usize,
) -> Result<Inertia, SaddleError> {
    let diag = factor.B_diag().column_vector();
    let sub = factor.B_subdiag().column_vector();
    let mut inertia = Inertia::default();
    let mut k = 0;
    while k < n {
        let off = sub[k];
        if k + 1 < n && off != 0.0 {
            let block = block_eigenvalues(diag[k], diag[k + 1], off);
            for value in block {
                classify(value.inflate(delta), k, &mut inertia)?;
            }
            k += 2;
        } else {
            classify(Interval::point(diag[k]).inflate(delta), k, &mut inertia)?;
            k += 1;
        }
    }
    Ok(inertia)
}

#[cfg(feature = "faer")]
fn block_gap(factor: &faer::linalg::solvers::Lblt<f64>, n: usize) -> Result<f64, SaddleError> {
    let diag = factor.B_diag().column_vector();
    let sub = factor.B_subdiag().column_vector();
    let mut gap = f64::INFINITY;
    let mut k = 0;
    while k < n {
        let off = sub[k];
        let values = if k + 1 < n && off != 0.0 {
            let pair = block_eigenvalues(diag[k], diag[k + 1], off);
            k += 2;
            pair
        } else {
            let value = Interval::point(diag[k]);
            k += 1;
            [value, value]
        };
        for value in values {
            if !value.is_finite() {
                return Err(SaddleError::NonFinite("pencil_inertia pivot"));
            }
            let distance = if value.hi < 0.0 {
                -value.hi
            } else if value.lo > 0.0 {
                value.lo
            } else {
                return Ok(0.0);
            };
            gap = gap.min(distance);
        }
        if off == 0.0 || k >= n {
            continue;
        }
    }
    Ok(gap)
}

#[cfg(feature = "faer")]
fn block_eigenvalues(diagonal: f64, other: f64, off: f64) -> [Interval; 2] {
    let p = Interval::point(diagonal);
    let q = Interval::point(other);
    let r = Interval::point(off);
    let trace = p.add_interval(q);
    let disc = p
        .sub_interval(q)
        .square()
        .add_interval(r.square().mul_interval(Interval::point(4.0)));
    let root = sqrt_interval(disc);
    let half = Interval::point(0.5);
    [
        trace.add_interval(root).mul_interval(half),
        trace.sub_interval(root).mul_interval(half),
    ]
}

/// Outward square root of an enclosure.
///
/// `rgsafemath-core` 0.12 publishes no square-root kernel. A rounded root is
/// kept when [`Interval::square`] proves that side. Otherwise the endpoint
/// moves one step outward.
#[cfg(feature = "faer")]
fn sqrt_interval(value: Interval) -> Interval {
    if value.hi < 0.0 || !value.is_finite() {
        return Interval::point(f64::NAN);
    }
    let lo = if value.lo <= 0.0 {
        0.0
    } else {
        super::contour_band::sqrt_down(value.lo)
    };
    let hi = if value.hi <= 0.0 {
        0.0
    } else {
        super::contour_band::sqrt_up(value.hi)
    };
    Interval::new(lo, hi)
}

#[cfg(feature = "faer")]
struct ResidualParts {
    l: Vec<f64>,
    y: Vec<f64>,
    permuted: Vec<f64>,
    y_radius: f64,
}

#[cfg(feature = "faer")]
fn residual_parts(
    factor: &faer::linalg::solvers::Lblt<f64>,
    mid: &[f64],
    n: usize,
) -> Result<ResidualParts, SaddleError> {
    let (forward, _) = factor.P().arrays();
    let mut permuted = vec![0.0; n * n];
    for i in 0..n {
        let pi = forward[i];
        for j in 0..n {
            let pj = forward[j];
            permuted[i * n + j] = mid[pi * n + pj];
        }
    }
    let (y, y_radius) = factor_product(factor, n)?;
    let mut l = vec![0.0; n * n];
    let lower = factor.L();
    for j in 0..n {
        for i in j..n {
            l[i * n + j] = lower[(i, j)];
        }
        l[j * n + j] = 1.0;
    }
    Ok(ResidualParts {
        l,
        y,
        permuted,
        y_radius,
    })
}

/// Upper bound on `||L Y - M||_F`.
///
/// [`rgsafemath_core::ozaki2_gemm`] in [`rgsafemath_core::OzakiMode::Certified`]
/// returns the product and an entrywise absolute forward-error bound. The
/// bound covers `L Y - M` after one subtraction, so it is a residual
/// certificate. The exact residual is used only when this bound does not
/// clear the pivot gap. The pivot enclosures themselves are unchanged.
#[cfg(feature = "faer")]
fn normwise_residual(parts: &ResidualParts, n: usize) -> Option<f64> {
    let product = rgsafemath_core::ozaki2_gemm(
        &parts.l,
        &parts.y,
        n,
        n,
        n,
        rgsafemath_core::OzakiMode::Certified,
    );
    let forward = product.abs_bound.as_ref()?;
    if forward.len() != n * n || product.value.len() != n * n {
        return None;
    }
    let mut upper = vec![0.0; n * n];
    for idx in 0..n * n {
        let (gap, gap_err) = rgsafemath_core::two_sum(product.value[idx], -parts.permuted[idx]);
        let width = Interval::point(gap.abs())
            .add_interval(Interval::point(gap_err.abs()))
            .add_interval(Interval::point(forward[idx].abs()))
            .hi;
        if !width.is_finite() {
            return None;
        }
        upper[idx] = width;
    }
    let bound = frobenius_upper(&upper);
    bound.is_finite().then_some(bound)
}

#[cfg(feature = "faer")]
fn exact_residual(parts: &ResidualParts, n: usize) -> Result<f64, SaddleError> {
    let mut residual = vec![0.0; n * n];
    rgsafemath_core::gemm_exact_residual(
        &parts.l,
        &parts.y,
        &parts.permuted,
        n,
        n,
        n,
        &mut residual,
    )
    .map_err(|_| SaddleError::NonFinite("pencil_inertia residual"))?;
    let rounded = frobenius_upper(&residual);
    // One rounding of the Frobenius value, enclosed by `Interval::widen`,
    // plus the absolute subnormal cover of the once-rounded entries.
    let cover = Interval::widen(rounded);
    let absolute = Interval::point(f64::from_bits(1)).mul_interval(Interval::point(n as f64));
    Ok(cover.add_interval(absolute).hi)
}

/// `B L^T` and an upper bound on the Frobenius norm of its rounding error.
#[cfg(feature = "faer")]
fn factor_product(
    factor: &faer::linalg::solvers::Lblt<f64>,
    n: usize,
) -> Result<(Vec<f64>, f64), SaddleError> {
    let lower = factor.L();
    let diag = factor.B_diag().column_vector();
    let sub = factor.B_subdiag().column_vector();
    let mut y = vec![0.0; n * n];
    let mut rad = vec![0.0; n * n];
    let mut k = 0;
    while k < n {
        let off = sub[k];
        if k + 1 < n && off != 0.0 {
            for j in 0..n {
                let (left, left_rad) = product(diag[k], lower[(j, k)]);
                let (cross, cross_rad) = product(off, lower[(j, k + 1)]);
                let (sum, sum_rad) = add_pair(left, cross);
                y[k * n + j] = sum;
                rad[k * n + j] = Interval::point(left_rad)
                    .add_interval(Interval::point(cross_rad))
                    .add_interval(Interval::point(sum_rad))
                    .hi;
                let (right, right_rad) = product(diag[k + 1], lower[(j, k + 1)]);
                let (back, back_rad) = product(off, lower[(j, k)]);
                let (sum, sum_rad) = add_pair(right, back);
                y[(k + 1) * n + j] = sum;
                rad[(k + 1) * n + j] = Interval::point(right_rad)
                    .add_interval(Interval::point(back_rad))
                    .add_interval(Interval::point(sum_rad))
                    .hi;
            }
            k += 2;
        } else {
            for j in 0..n {
                let (value, value_rad) = product(diag[k], lower[(j, k)]);
                y[k * n + j] = value;
                rad[k * n + j] = value_rad;
            }
            k += 1;
        }
    }
    Ok((y, frobenius_upper(&rad)))
}

#[cfg(feature = "faer")]
fn product(left: f64, right: f64) -> (f64, f64) {
    let (value, error) = rgsafemath_core::two_prod(left, right);
    (value, Interval::point(error.abs()).hi)
}

#[cfg(feature = "faer")]
fn add_pair(left: f64, right: f64) -> (f64, f64) {
    let (value, error) = rgsafemath_core::two_sum(left, right);
    (value, Interval::point(error.abs()).hi)
}

#[cfg(feature = "faer")]
fn inverse_one_norm(
    lower: faer::MatRef<'_, f64>,
    l_norm: f64,
    n: usize,
    lower_solve: bool,
) -> Result<Option<f64>, SaddleError> {
    let mut right = faer::Mat::<f64>::zeros(n, n);
    for i in 0..n {
        right[(i, i)] = 1.0;
    }
    if lower_solve {
        faer::linalg::triangular_solve::solve_unit_lower_triangular_in_place(
            lower,
            right.as_mut(),
            faer::Par::Seq,
        );
    } else {
        let mut upper = faer::Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in j..n {
                upper[(j, i)] = lower[(i, j)];
            }
        }
        faer::linalg::triangular_solve::solve_unit_upper_triangular_in_place(
            upper.as_ref(),
            right.as_mut(),
            faer::Par::Seq,
        );
    }
    let computed = one_norm_mat(&right, n);
    let gamma = rgsafemath_core::gamma(n);
    if !gamma.is_finite() {
        return Ok(None);
    }
    let product = Interval::point(gamma)
        .mul_interval(Interval::point(l_norm))
        .mul_interval(Interval::point(computed));
    let denom = Interval::point(1.0).sub_interval(product).lo;
    if denom.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Ok(None);
    }
    Ok(Some(Interval::point(computed).div_scalar(denom).hi))
}

#[cfg(feature = "faer")]
fn one_norm_of(lower: faer::MatRef<'_, f64>, n: usize) -> Result<f64, SaddleError> {
    let mut max = 0.0_f64;
    for j in 0..n {
        let mut sum = 0.0_f64;
        for i in j..n {
            sum = Interval::point(sum)
                .add_interval(Interval::point(lower[(i, j)].abs()))
                .hi;
        }
        max = max.max(sum);
    }
    Ok(max)
}

#[cfg(feature = "faer")]
fn one_norm_mat(matrix: &faer::Mat<f64>, n: usize) -> f64 {
    let mut max = 0.0_f64;
    for j in 0..n {
        let mut sum = 0.0_f64;
        for i in 0..n {
            sum = Interval::point(sum)
                .add_interval(Interval::point(matrix[(i, j)].abs()))
                .hi;
        }
        max = max.max(sum);
    }
    max
}

/// Half width that a numeric factorization says holds every negative
/// eigenvalue and more than `n_remove` eigenvalues of `A`.
///
/// The search starts at a positive `start` and grows by a factor of 16
/// until the count holds, or until `reach.max(cover)`. `cover` is a ceiling,
/// not a starting width. A start that is not positive is refused. Each step
/// is one pair of numeric factors. The returned probe count is that pair
/// count. Published inertia counts stay on [`pencil_inertia`].
///
/// # Errors
///
/// [`SaddleError::Shape`] when `a` is not square;
/// [`SaddleError::NonFinite`] for a non-finite entry or bound;
/// [`SaddleError::Invalid`] when `start` is not positive.
pub fn pencil_window_limit(
    a: ArrayView2<f64>,
    start: f64,
    cover: f64,
    reach: f64,
    n_remove: usize,
) -> Result<(f64, usize), SaddleError> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(SaddleError::Shape(
            "pencil_window_limit needs a square A".into(),
        ));
    }
    if !(start.is_finite() && cover.is_finite() && reach.is_finite()) {
        return Err(SaddleError::NonFinite("pencil_window_limit bound"));
    }
    for value in a.iter() {
        if !value.is_finite() {
            return Err(SaddleError::NonFinite("pencil_window_limit matrix"));
        }
    }
    let mut probes = 0_usize;
    let mut holds = |limit: f64| -> Result<bool, SaddleError> {
        probes += 1;
        let low = window_signs(a, -limit)?;
        let high = window_signs(a, limit)?;
        let inside = (high.0 + high.1).saturating_sub(low.0);
        Ok(low.0 == 0 && inside > n_remove)
    };
    let ceiling = reach.max(cover);
    if start <= 0.0 {
        return Err(SaddleError::Invalid(
            "pencil_window_limit start must be positive".into(),
        ));
    }
    let mut limit = start.min(ceiling);
    while !holds(limit)? {
        if limit.partial_cmp(&ceiling) != Some(std::cmp::Ordering::Less) {
            break;
        }
        let grown = limit * WINDOW_GROWTH;
        limit = if grown.is_finite() && grown > limit {
            grown.min(ceiling)
        } else {
            ceiling
        };
    }
    Ok((limit, probes))
}

/// Growth factor of [`pencil_window_limit`] from its small start.
const WINDOW_GROWTH: f64 = 16.0;

/// Numeric sign count of `A - shift I`. This chooses a window. It is not a
/// published inertia: [`pencil_inertia`] still refuses a pivot whose
/// enclosure contains zero.
fn window_signs(a: ArrayView2<f64>, shift: f64) -> Result<(usize, usize, usize), SaddleError> {
    let n = a.nrows();
    if n == 0 {
        return Ok((0, 0, 0));
    }
    #[cfg(feature = "faer")]
    {
        if let Some(signs) = super::contour_band::banded_window_signs(a, shift) {
            return Ok(signs);
        }
        let mut factored = faer::Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let mut value = 0.5 * (a[(i, j)] + a[(j, i)]);
                if i == j {
                    value -= shift;
                }
                if !value.is_finite() {
                    return Err(SaddleError::NonFinite("pencil_window_limit shift"));
                }
                factored[(i, j)] = value;
            }
        }
        let previous = faer::get_global_parallelism();
        faer::set_global_parallelism(faer::Par::Seq);
        let factor = factored.lblt(faer::Side::Lower);
        faer::set_global_parallelism(previous);
        let diag = factor.B_diag().column_vector();
        let sub = factor.B_subdiag().column_vector();
        let mut negative = 0_usize;
        let mut zero = 0_usize;
        let mut positive = 0_usize;
        let mut k = 0;
        while k < n {
            let off = sub[k];
            if k + 1 < n && off != 0.0 {
                let det = diag[k] * diag[k + 1] - off * off;
                let trace = diag[k] + diag[k + 1];
                if det > 0.0 {
                    if trace > 0.0 {
                        positive += 2;
                    } else if trace < 0.0 {
                        negative += 2;
                    } else {
                        zero += 2;
                    }
                } else if det < 0.0 {
                    positive += 1;
                    negative += 1;
                } else {
                    zero += 1;
                    if trace > 0.0 {
                        positive += 1;
                    } else if trace < 0.0 {
                        negative += 1;
                    } else {
                        zero += 1;
                    }
                }
                k += 2;
            } else {
                if diag[k] > 0.0 {
                    positive += 1;
                } else if diag[k] < 0.0 {
                    negative += 1;
                } else {
                    zero += 1;
                }
                k += 1;
            }
        }
        Ok((negative, zero, positive))
    }
    #[cfg(not(feature = "faer"))]
    {
        let _ = (a, shift);
        Err(SaddleError::Solver(
            "pencil_window_limit needs the faer feature".into(),
        ))
    }
}

/// Frobenius norm rounded upward.
///
/// The sum of squares is an [`Interval`]. [`sqrt_up`](super::contour_band::sqrt_up)
/// rounds the square root of its upper bound upward.
fn frobenius_upper(values: &[f64]) -> f64 {
    let mut sum = Interval::point(0.0);
    for value in values {
        sum = sum.add_interval(Interval::point(*value).square());
    }
    super::contour_band::sqrt_up(sum.hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    /// A diagonal pencil of order 96 takes the banded sign count when
    /// the window chooser probes a half width.
    #[test]
    fn the_window_chooser_counts_a_band_without_a_dense_factor() {
        let n = 96usize;
        let mut a = ndarray::Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = if i == 0 { 0.0 } else { 1.0 + 0.01 * i as f64 };
        }
        super::super::contour_band::BANDED_WINDOW_SIGNS.with(|count| count.set(0));
        let (limit, probes) =
            pencil_window_limit(a.view(), 1.0e-6, 4.0, 8.0, 0).expect("window limit");
        let banded = super::super::contour_band::BANDED_WINDOW_SIGNS.with(|count| count.get());
        assert!(
            banded >= 2 && banded == 2 * probes,
            "the window chooser used a dense factor on a band: banded {banded} probes {probes}"
        );
        assert_eq!(limit.to_bits(), 1.0e-6_f64.to_bits());
    }

    #[test]
    fn a_banded_identity_pencil_certifies_without_a_dense_factor() {
        let n = 96usize;
        let mut a = ndarray::Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = 4.0 + 0.01 * i as f64;
            if i + 1 < n {
                a[(i, i + 1)] = -0.2;
                a[(i + 1, i)] = -0.2;
            }
        }
        super::super::contour_band::BANDED_CERTIFIED.with(|count| count.set(0));
        let (inertia, gap) = pencil_inertia_gap(a.view(), None, 0.0).expect("banded inertia");
        let used = super::super::contour_band::BANDED_CERTIFIED.with(|count| count.get());
        assert!(used >= 1, "the banded inertia fell back to a dense factor");
        assert_eq!(
            (inertia.negative, inertia.zero, inertia.positive),
            (0, 0, n)
        );
        assert!(gap > 0.0, "the banded certificate cleared no gap");
    }

    #[test]
    fn a_diagonal_shift_counts_both_signs() {
        let a = array![[2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 5.0]];
        let inertia = pencil_inertia(a.view(), None, 3.0).expect("diagonal inertia");
        assert_eq!(
            (inertia.negative, inertia.zero, inertia.positive),
            (2, 0, 1)
        );
    }

    #[test]
    fn a_rounded_cancellation_is_refused() {
        let shift = 1.0_f64;
        let b = array![[0.1]];
        let a = array![[shift * b[[0, 0]]]];
        let err = pencil_inertia(a.view(), Some(b.view()), shift)
            .expect_err("a pivot enclosure that contains zero must be refused");
        assert!(
            matches!(err, SaddleError::Singular(0)),
            "a raw pivot sign was trusted: {err}"
        );
    }

    #[test]
    fn a_rounded_schur_complement_of_zero_is_refused() {
        let c = 1.0_f64.next_up();
        let b = c * c;
        let a = array![[1.0, c], [c, b]];
        let err = pencil_inertia(a.view(), None, 0.0)
            .expect_err("a pivot enclosure that contains zero must be refused");
        assert!(
            matches!(err, SaddleError::Singular(_)),
            "a raw pivot sign was trusted: {err}"
        );
    }

    #[test]
    fn inertia_matches_the_signed_eigenvalue_count() {
        let a = array![
            [4.0, 1.0, 0.0, 2.0],
            [1.0, 3.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 1.0],
            [2.0, 0.0, 1.0, 5.0],
        ];
        let shift = 0.5;
        let values = crate::eigensolve::exact_eigvalsh(a.view()).expect("eigenvalues");
        let inertia = pencil_inertia(a.view(), None, shift).expect("inertia");
        let negative = values.iter().filter(|value| **value < shift).count();
        let positive = values.iter().filter(|value| **value > shift).count();
        assert_eq!(inertia.negative, negative, "a raw pivot sign was trusted");
        assert_eq!(inertia.positive, positive);
        assert_eq!(inertia.zero, 0);
        assert!(values.iter().all(|value| *value != shift));
    }

    #[test]
    fn a_diagonal_overlap_shifts_the_count() {
        let a = array![[4.0, 0.0], [0.0, -2.0]];
        let b = array![[2.0, 0.0], [0.0, 2.0]];
        let inertia = pencil_inertia(a.view(), Some(b.view()), 1.0).expect("pencil");
        assert_eq!((inertia.negative, inertia.positive), (1, 1));
    }

    #[test]
    fn an_indefinite_overlap_is_refused() {
        let a = array![[1.0, 0.0], [0.0, 1.0]];
        let b = array![[1.0, 0.0], [0.0, -1.0]];
        let err = pencil_inertia(a.view(), Some(b.view()), 0.0)
            .expect_err("an indefinite B must be refused");
        assert!(
            matches!(err, SaddleError::Invalid(ref message) if message.contains("not proved positive definite")),
            "an indefinite B was accepted: {err}"
        );
    }

    #[test]
    fn an_empty_matrix_has_empty_inertia() {
        let a = Array2::<f64>::zeros((0, 0));
        let inertia = pencil_inertia(a.view(), None, 0.0).expect("empty");
        assert_eq!(inertia, Inertia::default());
    }

    #[cfg(feature = "faer")]
    #[test]
    fn a_tridiagonal_shift_is_certified_by_the_factor() {
        let n = FAST_ORDER + 4;
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = (i as f64) - 10.0;
            if i + 1 < n {
                a[(i, i + 1)] = 0.3;
                a[(i + 1, i)] = 0.3;
            }
        }
        let shift = 0.25;
        let enclosed = enclose_shifted(a.view(), None, shift).expect("enclosure");
        let (certified, _) = inertia_from_factors(&enclosed, n)
            .expect("factor")
            .expect("the factor certificate was inconclusive");
        let values = crate::eigensolve::exact_eigvalsh(a.view()).expect("eigenvalues");
        let negative = values.iter().filter(|value| **value < shift).count();
        let positive = values.iter().filter(|value| **value > shift).count();
        assert_eq!(certified.negative, negative, "a raw pivot sign was trusted");
        assert_eq!(certified.positive, positive);
        assert_eq!(certified.zero, 0);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn a_larger_diagonal_uses_the_certified_factor() {
        let n = FAST_ORDER + 8;
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = if i % 3 == 0 {
                -1.5 - i as f64
            } else {
                0.5 + i as f64
            };
        }
        let inertia = pencil_inertia(a.view(), None, 0.0).expect("factor inertia");
        let negative = (0..n).filter(|i| i % 3 == 0).count();
        assert_eq!(inertia.negative, negative);
        assert_eq!(inertia.positive, n - negative);
        assert_eq!(inertia.zero, 0);
    }

    #[cfg(feature = "faer")]
    #[test]
    fn the_once_rounded_residual_bounds_underflow() {
        let n = 3usize;
        let parts = ResidualParts {
            l: vec![0.0; n * n],
            y: vec![0.0; n * n],
            permuted: vec![0.0; n * n],
            y_radius: 0.0,
        };
        let bound = exact_residual(&parts, n).expect("residual");
        let least = (n as f64) * f64::from_bits(1);
        assert!(
            bound >= least,
            "underflow of the once-rounded residual was omitted, got {bound:e}"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn the_rounding_cover_is_an_interval() {
        let n = 4usize;
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            l[i * n + i] = 1.0;
        }
        let parts = ResidualParts {
            l,
            y: vec![0.0; n * n],
            permuted: vec![1.0; n * n],
            y_radius: 0.0,
        };
        let bound = exact_residual(&parts, n).expect("residual");
        let rounded = frobenius_upper(&vec![1.0; n * n]);
        let absolute = Interval::point(f64::from_bits(1)).mul_interval(Interval::point(n as f64));
        let by_widen = Interval::widen(rounded).add_interval(absolute).hi;
        assert!(
            bound >= by_widen,
            "the rounding cover was a raw epsilon product, got {bound:e}"
        );
    }

    #[cfg(feature = "faer")]
    #[test]
    fn a_pivot_sign_comes_from_the_inflated_enclosure() {
        let mut matrix = faer::Mat::<f64>::zeros(1, 1);
        matrix[(0, 0)] = 1.0;
        let factor = matrix.lblt(faer::Side::Lower);
        match block_inertia(&factor, 2.0, 1) {
            Err(SaddleError::Singular(0)) => {}
            other => panic!("a point pivot sign was trusted, got {other:?}"),
        }
    }

    #[cfg(feature = "faer")]
    #[test]
    fn a_dense_factor_does_not_add_the_off_band_twice() {
        let n = FAST_ORDER + 4;
        let mut clean = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            clean[(i, i)] = (i as f64) - 10.0;
        }
        let mut dirty = clean.clone();
        let corner = 1.0e-12;
        dirty[(0, n - 1)] = corner;
        dirty[(n - 1, 0)] = corner;
        let shift = 0.25;
        let gap_of = |matrix: &Array2<f64>| {
            let enclosed = enclose_shifted(matrix.view(), None, shift).expect("enclosure");
            inertia_from_factors(&enclosed, n)
                .expect("factor")
                .expect("the factor certificate was inconclusive")
                .1
        };
        let (clean_gap, dirty_gap) = (gap_of(&clean), gap_of(&dirty));
        let margin = 0.5 * (2.0 * corner * corner).sqrt();
        assert!(
            clean_gap - dirty_gap < margin,
            "the dense factor added the off-band remainder twice, clean {clean_gap:e} dirty {dirty_gap:e}"
        );
    }

    #[test]
    fn a_non_positive_start_does_not_begin_at_the_cover() {
        let a = array![[-2.0, 0.0], [0.0, 3.0]];
        for start in [0.0, -1.0] {
            let found = pencil_window_limit(a.view(), start, 4.0, 8.0, 0);
            assert!(
                matches!(
                    found,
                    Err(SaddleError::Invalid(ref message))
                        if message == "pencil_window_limit start must be positive"
                ),
                "a non-positive start began at the Gershgorin cover, got {found:?}"
            );
        }
    }

    #[test]
    fn a_window_grows_until_the_negative_eigenvalue_is_inside() {
        let a = array![[-2.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 5.0]];
        let (limit, probes) = pencil_window_limit(a.view(), 0.05, 1.0, 10.0, 0).expect("window");
        assert!(
            limit >= 2.0 && probes >= 2,
            "the window chooser stopped at {limit:e} after {probes} probes"
        );
        let below = pencil_inertia(a.view(), None, -limit).expect("published count");
        assert_eq!(below.negative, 0);
        let inside = pencil_inertia(a.view(), None, limit).expect("published count");
        assert!(inside.negative >= 1);
    }
}
