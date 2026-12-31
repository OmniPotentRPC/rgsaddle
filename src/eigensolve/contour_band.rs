//! Banded factorization of one FEAST contour shift.
//!
//! An entry farther than the band may sit in the remainder `E` when its
//! magnitude is at most `1e-12` times the matrix scale. The factored matrix
//! is the band. `E` is enclosed and is not dropped.

use ndarray::ArrayView2;

use crate::error::SaddleError;
use rgsafemath_core::Interval;

/// Relative height of an entry that may sit outside the factored band.
const BAND_RELATIVE: f64 = 1e-12;

/// Off-band pieces of `A` and `B`.
pub(super) struct BandSplit {
    /// Largest `|i - j|` of an entry above the relative cut.
    pub kd: usize,
    /// Upper bound on the Frobenius norm of the off-band part of `A`.
    pub a_norm: f64,
    /// Upper bound on the Frobenius norm of the off-band part of `B`.
    pub b_norm: f64,
}

/// Upper bound on `1e-12` times the largest absolute entry of `A` or `B`.
fn relative_cut(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Result<f64, SaddleError> {
    let n = a.nrows();
    let mut scale = Interval::point(0.0);
    for i in 0..n {
        for j in 0..n {
            let (av, bv) = (a[(i, j)], b[(i, j)]);
            if !av.is_finite() || !bv.is_finite() {
                return Err(SaddleError::NonFinite("FEAST complex shift"));
            }
            scale = scale.join(Interval::point(av.abs()));
            scale = scale.join(Interval::point(bv.abs()));
        }
    }
    Ok(Interval::point(BAND_RELATIVE).mul_interval(scale).hi)
}

pub(super) fn split_band(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Result<BandSplit, SaddleError> {
    let n = a.nrows();
    let cut = relative_cut(a, b)?;
    let mut kd = 0usize;
    for i in 0..n {
        for j in 0..n {
            let (av, bv) = (a[(i, j)], b[(i, j)]);
            let dist = i.abs_diff(j);
            if dist > kd && (av.abs() > cut || bv.abs() > cut) {
                kd = dist;
            }
        }
    }
    let mut a_sum = Interval::point(0.0);
    let mut b_sum = Interval::point(0.0);
    for i in 0..n {
        for j in 0..n {
            if i.abs_diff(j) <= kd {
                continue;
            }
            a_sum = a_sum.add_interval(Interval::point(a[(i, j)]).square());
            b_sum = b_sum.add_interval(Interval::point(b[(i, j)]).square());
        }
    }
    Ok(BandSplit {
        kd,
        a_norm: sqrt_up(a_sum.hi),
        b_norm: sqrt_up(b_sum.hi),
    })
}

/// Upper bound on a square root.
///
/// The rounded root is kept when [`Interval::square`] proves it is already
/// on the high side of `value`. Otherwise it moves one step outward.
pub(super) fn sqrt_up(value: f64) -> f64 {
    if value.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    let root = value.sqrt();
    if !root.is_finite() {
        return root;
    }
    if Interval::point(root).square().lo >= value {
        root
    } else {
        root.next_up()
    }
}

/// Lower bound on a positive square root.
///
/// The rounded root is kept when [`Interval::square`] proves it is already
/// on the low side of `value`. Otherwise it moves one step outward.
pub(super) fn sqrt_down(value: f64) -> f64 {
    if value.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    let root = value.sqrt();
    if !root.is_finite() {
        return root;
    }
    if Interval::point(root).square().hi <= value {
        root
    } else {
        root.next_down().max(0.0)
    }
}

/// A banded factorization is cheaper than a dense one at this width.
///
/// The dense factorization is cubic in the order and the band is cubic in
/// the width, so the band wins when `(n / kd)^2` is at least 32. A narrower
/// advantage leaves the contour on the dense factorization: the off-band
/// remainder is then small next to a wide band, and the dense factor does
/// not move a soft Hill eigenvalue across the certification line.
pub(super) fn band_is_cheaper(n: usize, kd: usize) -> bool {
    if n <= 1 || kd >= n.saturating_sub(1) {
        return false;
    }
    let kd = kd as u128;
    let n = n as u128;
    kd.saturating_mul(kd).saturating_mul(32) < n.saturating_mul(n)
}

/// Numeric signs of a real symmetric banded `A - shift I`.
///
/// The factorization is a banded `L D L^T` of the entries inside the
/// relative band. It only chooses a window. `None` means the band is not
/// cheaper or a pivot is too small, and the caller uses the dense factor.
pub(super) fn banded_window_signs(a: ArrayView2<f64>, shift: f64) -> Option<(usize, usize, usize)> {
    let n = a.nrows();
    if n < 64 {
        return None;
    }
    let mut scale = 0.0_f64;
    for value in a.iter() {
        scale = scale.max(value.abs());
    }
    let cut = BAND_RELATIVE * scale;
    let mut kd = 0usize;
    for i in 0..n {
        for j in 0..i {
            let dist = i - j;
            if dist > kd && a[(i, j)].abs() > cut {
                kd = dist;
            }
        }
    }
    if !band_is_cheaper(n, kd) {
        return None;
    }
    let w = kd + 1;
    // lower[i * w + (i - j)] is entry (i, j) for j <= i.
    let mut lower = vec![0.0_f64; n * w];
    for i in 0..n {
        for j in i.saturating_sub(kd)..=i {
            let mut value = 0.5 * (a[(i, j)] + a[(j, i)]);
            if i == j {
                value -= shift;
            }
            if !value.is_finite() {
                return None;
            }
            lower[i * w + (i - j)] = value;
        }
    }
    let mut diag = vec![0.0_f64; n];
    let tiny = f64::EPSILON * scale.max(shift.abs()).max(f64::MIN_POSITIVE);
    for j in 0..n {
        let start = j.saturating_sub(kd);
        let mut pivot = lower[j * w];
        for k in start..j {
            let ljk = lower[j * w + (j - k)];
            pivot -= ljk * ljk * diag[k];
        }
        if !pivot.is_finite() || pivot.abs() <= tiny {
            return None;
        }
        diag[j] = pivot;
        let end = (j + kd).min(n - 1);
        for i in (j + 1)..=end {
            let mut acc = lower[i * w + (i - j)];
            let from = i.saturating_sub(kd).max(start);
            for k in from..j {
                acc -= lower[i * w + (i - k)] * lower[j * w + (j - k)] * diag[k];
            }
            let l = acc / pivot;
            if !l.is_finite() {
                return None;
            }
            lower[i * w + (i - j)] = l;
        }
    }
    let mut negative = 0_usize;
    let mut positive = 0_usize;
    for value in &diag {
        if *value < 0.0 {
            negative += 1;
        } else {
            positive += 1;
        }
    }
    #[cfg(test)]
    BANDED_WINDOW_SIGNS.with(|count| count.set(count.get() + 1));
    Some((negative, 0, positive))
}

#[cfg(test)]
thread_local! {
    pub(super) static BANDED_WINDOW_SIGNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Certified inertia of `A - shift I` from a banded `L D L^T`, or `None`
/// when the band is not cheaper or every gap certificate refuses. The dense
/// factor is then the caller’s fallback.
///
/// The first certificate is a 2-norm bound on `L^{-1}`. A miss tries
/// enclosed banded elimination of the shifted band. If that refuses, a
/// pivot-weighted inverse supplies the gap.
pub(super) fn banded_certified_inertia(
    a: ArrayView2<f64>,
    shift: f64,
) -> Option<(usize, usize, usize, f64)> {
    let n = a.nrows();
    if n < 64 {
        return None;
    }
    let mut scale = 0.0_f64;
    for value in a.iter() {
        scale = scale.max(value.abs());
    }
    let cut = Interval::point(BAND_RELATIVE)
        .mul_interval(Interval::point(scale))
        .hi;
    let mut kd = 0usize;
    for i in 0..n {
        for j in 0..i {
            let dist = i - j;
            if dist > kd && a[(i, j)].abs() > cut {
                kd = dist;
            }
        }
    }
    if !band_is_cheaper(n, kd) {
        return None;
    }
    let w = kd + 1;
    let mut lower = vec![0.0_f64; n * w];
    let mut e_sq = Interval::point(0.0);
    for i in 0..n {
        for j in 0..n {
            let sym = 0.5 * (a[(i, j)] + a[(j, i)]);
            if i.abs_diff(j) > kd {
                // An exact zero is its own enclosure. Only a nonzero corner
                // needs the interval average.
                if a[(i, j)] != 0.0 || a[(j, i)] != 0.0 {
                    e_sq = e_sq.add_interval(enclosed_band(a, 0.0, i, j).square());
                }
                continue;
            }
            if j > i {
                continue;
            }
            let mut value = sym;
            if i == j {
                value -= shift;
            }
            if !value.is_finite() {
                return None;
            }
            lower[i * w + (i - j)] = value;
        }
    }
    let mut diag = vec![0.0_f64; n];
    // Absolute products and |stored - rounded product|, filled while L and D
    // are computed so the residual does not form L D L^T a second time.
    let mut term_abs = vec![0.0_f64; n * w];
    let mut diff_abs = vec![0.0_f64; n * w];
    for j in 0..n {
        let start = j.saturating_sub(kd);
        let stored = lower[j * w];
        let mut pivot = stored;
        let mut recon = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for k in start..j {
            let ljk = lower[j * w + (j - k)];
            let term = ljk * ljk * diag[k];
            pivot -= term;
            recon += term;
            abs_sum += term.abs();
        }
        if !pivot.is_finite() || pivot == 0.0 {
            return None;
        }
        recon += pivot;
        abs_sum += pivot.abs();
        diag[j] = pivot;
        term_abs[j * w] = abs_sum;
        diff_abs[j * w] = (stored - recon).abs();
        let end = (j + kd).min(n - 1);
        for i in (j + 1)..=end {
            let stored_ij = lower[i * w + (i - j)];
            let mut acc = stored_ij;
            let mut recon = 0.0_f64;
            let mut abs_sum = 0.0_f64;
            let from = i.saturating_sub(kd).max(start);
            for k in from..j {
                let term = lower[i * w + (i - k)] * lower[j * w + (j - k)] * diag[k];
                acc -= term;
                recon += term;
                abs_sum += term.abs();
            }
            let l = acc / pivot;
            if !l.is_finite() {
                return None;
            }
            lower[i * w + (i - j)] = l;
            let last = l * pivot;
            recon += last;
            abs_sum += last.abs();
            term_abs[i * w + (i - j)] = abs_sum;
            diff_abs[i * w + (i - j)] = (stored_ij - recon).abs();
        }
    }
    let mut negative = 0_usize;
    let mut positive = 0_usize;
    let mut min_abs = f64::INFINITY;
    for value in &diag {
        let cleared = value.abs();
        if cleared.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        min_abs = min_abs.min(cleared);
        if *value < 0.0 {
            negative += 1;
        } else {
            positive += 1;
        }
    }
    let e_norm = sqrt_up(e_sq.hi);
    #[cfg(test)]
    RECORDED_RESIDUAL.with(|slot| {
        *slot.borrow_mut() = Some((term_abs.clone(), diff_abs.clone(), kd, w));
    });
    let factor = band_factor_residual(a, shift, &term_abs, &diff_abs, n, kd, w)?;
    #[cfg(test)]
    BANDED_RESIDUALS.with(|count| count.set(count.get() + 1));
    let perturb = Interval::point(e_norm)
        .add_interval(Interval::point(factor))
        .hi;
    #[cfg(test)]
    USED_ENCLOSURE.with(|slot| slot.set(Some((e_norm, factor, perturb))));
    if !perturb.is_finite() {
        return None;
    }
    let inv = inverse_two_norm_bound(&lower, n, kd, w, min_abs, perturb);
    let gap = match certified_gap(min_abs, inv, perturb) {
        Some(gap) => gap,
        None => {
            if let Some(gap) = enclosed_band_gap(a, shift, n, kd, w, e_norm, min_abs, negative) {
                gap
            } else {
                weighted_inverse_gap(&lower, &diag, n, kd, w, perturb)?
            }
        }
    };
    #[cfg(test)]
    BANDED_CERTIFIED.with(|count| count.set(count.get() + 1));
    Some((negative, 0, positive, gap))
}

/// Reciprocal of an interval that excludes zero.
fn interval_recip(value: Interval) -> Option<Interval> {
    if !value.is_finite() || (value.lo <= 0.0 && value.hi >= 0.0) {
        return None;
    }
    let left = Interval::point(1.0).div_scalar(value.hi);
    let right = Interval::point(1.0).div_scalar(value.lo);
    if !left.is_finite() || !right.is_finite() {
        return None;
    }
    Some(left.join(right))
}

/// Signs of the enclosed banded `LDL^T` of `B_band - delta I`.
///
/// The elimination stays inside the band and does not pivot, so the
/// bandwidth is kept. `None` means some pivot interval contains zero.
fn enclosed_band_signs(
    a: ArrayView2<f64>,
    shift: f64,
    delta: f64,
    n: usize,
    kd: usize,
    w: usize,
) -> Option<(usize, usize)> {
    let mut band = vec![Interval::point(0.0); n * w];
    for i in 0..n {
        let k0 = i.saturating_sub(kd);
        for j in k0..=i {
            let mut entry = enclosed_band(a, shift, i, j);
            if i == j {
                entry = entry.sub_interval(Interval::point(delta));
            }
            if !entry.is_finite() {
                return None;
            }
            band[i * w + (i - j)] = entry;
        }
    }
    let mut negative = 0usize;
    let mut positive = 0usize;
    let mut column = vec![Interval::point(0.0); w];
    let mut factors = vec![Interval::point(0.0); w];
    for k in 0..n {
        let pivot = band[k * w];
        if pivot.lo > 0.0 {
            positive += 1;
        } else if pivot.hi < 0.0 {
            negative += 1;
        } else {
            return None;
        }
        let inverse = interval_recip(pivot)?;
        let span = (k + kd).min(n - 1) - k;
        for offset in 1..=span {
            column[offset] = band[(k + offset) * w + offset];
            factors[offset] = column[offset].mul_interval(inverse);
            if !factors[offset].is_finite() {
                return None;
            }
        }
        for (i_off, factor) in factors.iter().enumerate().take(span + 1).skip(1) {
            let i = k + i_off;
            for (j_off, column_j) in column.iter().enumerate().take(i_off + 1).skip(1) {
                let slot = i * w + (i_off - j_off);
                let updated = band[slot].sub_interval((*factor).mul_interval(*column_j));
                if !updated.is_finite() {
                    return None;
                }
                band[slot] = updated;
            }
        }
    }
    Some((negative, positive))
}

/// Band operations past which an interval elimination costs more than the
/// dense factor it replaces. The weighted bound then carries the certificate.
const ENCLOSED_BAND_OP_LIMIT: u128 = 8_000_000;

/// Gap from enclosed banded eliminations of `B_band - delta I` and
/// `B_band + delta I`.
///
/// `e_norm` bounds the off-band remainder in the 2-norm. When both shifted
/// bands have the same inertia as the numeric pivots, no eigenvalue of
/// `B_band` lies in `[-delta, delta]`, so the stored matrix has that inertia
/// and every eigenvalue is at least `delta - e_norm` from zero.
#[allow(clippy::too_many_arguments)]
fn enclosed_band_gap(
    a: ArrayView2<f64>,
    shift: f64,
    n: usize,
    kd: usize,
    w: usize,
    e_norm: f64,
    min_abs: f64,
    negative: usize,
) -> Option<f64> {
    if !e_norm.is_finite() || e_norm < 0.0 {
        return None;
    }
    let ops = (n as u128)
        .saturating_mul(kd as u128)
        .saturating_mul(kd as u128);
    if ops > ENCLOSED_BAND_OP_LIMIT {
        return None;
    }
    let agrees = |delta: f64| -> bool {
        let lower = enclosed_band_signs(a, shift, delta, n, kd, w);
        let upper = enclosed_band_signs(a, shift, -delta, n, kd, w);
        matches!((lower, upper), (Some((lo, _)), Some((hi, _))) if lo == negative && hi == negative)
    };
    let probe = Interval::point(min_abs)
        .mul_interval(Interval::point(0.25))
        .lo;
    if probe > 0.0 && probe.is_finite() {
        let delta = Interval::point(e_norm)
            .add_interval(Interval::point(probe))
            .hi;
        if agrees(delta) {
            return Some(probe);
        }
    }
    if agrees(e_norm) {
        return Some(0.0);
    }
    None
}

/// Distance from zero certified by an upper bound on `|| |D|^{-1/2} L^{-1} ||_2`.
///
/// `B = L D L^T` satisfies `||B^{-1}||_2 <= bound^2`. The stored matrix stays
/// that far from zero after `perturb` is removed, and it keeps the inertia of `D`.
fn gap_from_weighted_norm(bound: f64, perturb: f64) -> Option<f64> {
    if !bound.is_finite() || bound <= 0.0 || !perturb.is_finite() {
        return None;
    }
    let square = Interval::point(bound).square().hi;
    if !square.is_finite() || square <= 0.0 {
        return None;
    }
    let gap_band = Interval::point(1.0).div_scalar(square).lo;
    if gap_band.partial_cmp(&perturb) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let cleared = Interval::point(gap_band)
        .sub_interval(Interval::point(perturb))
        .lo;
    (cleared > 0.0).then_some(cleared)
}

/// Upward square roots of `|D|`, and upward reciprocals of the downward roots.
///
/// Each reciprocal divides by `sqrt_down`. The reciprocal of the upward
/// root is not an upper bound on `|D|^{-1/2}`.
fn weighted_pivot_scales(diag: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut root_up = Vec::with_capacity(diag.len());
    let mut scale_up = Vec::with_capacity(diag.len());
    for value in diag {
        let magnitude = value.abs();
        let root_down = sqrt_down(magnitude);
        if root_down.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let scale = Interval::point(1.0).div_scalar(root_down).hi;
        let root = sqrt_up(magnitude);
        if !scale.is_finite() || !root.is_finite() {
            return None;
        }
        root_up.push(root);
        scale_up.push(scale);
    }
    Some((root_up, scale_up))
}

/// Forward substitution for the comparison matrix of `L |D|^{1/2}`.
///
/// The returned vector dominates `G^{-1} rhs` because every coefficient is
/// replaced by an upward enclosure and the recurrence has positive terms.
fn comparison_forward(
    lower: &[f64],
    root_up: &[f64],
    scale_up: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    rhs: &[f64],
) -> Option<Vec<f64>> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut acc = rhs[i];
        let k0 = i.saturating_sub(kd);
        let row = i * w;
        for k in k0..i {
            let prod = Interval::point(lower[row + (i - k)].abs())
                .mul_interval(Interval::point(root_up[k]))
                .mul_interval(Interval::point(y[k]))
                .hi;
            acc = Interval::point(acc).add_interval(Interval::point(prod)).hi;
        }
        let value = Interval::point(scale_up[i])
            .mul_interval(Interval::point(acc))
            .hi;
        if !value.is_finite() {
            return None;
        }
        y[i] = value;
    }
    Some(y)
}

/// Back substitution for the transpose of that comparison matrix.
fn comparison_backward(
    lower: &[f64],
    scale_up: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    rhs: &[f64],
) -> Option<Vec<f64>> {
    let mut y = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut acc = Interval::point(scale_up[i])
            .mul_interval(Interval::point(rhs[i]))
            .hi;
        let end = (i + kd).min(n - 1);
        for k in (i + 1)..=end {
            let prod = Interval::point(lower[k * w + (k - i)].abs())
                .mul_interval(Interval::point(y[k]))
                .hi;
            acc = Interval::point(acc).add_interval(Interval::point(prod)).hi;
        }
        if !acc.is_finite() {
            return None;
        }
        y[i] = acc;
    }
    Some(y)
}

/// Collatz-Wielandt upper bound on `||G^{-1}||_2` for the comparison matrix `G`.
///
/// Any positive scaling `u`, `v` satisfies
/// `||G^{-1}||_2^2 <= max (G^{-1} u / v) * max ((G^{-1})^T v / u)`,
/// because that product dominates the Collatz value of `(G^{-1})^T G^{-1}`.
fn collatz_comparison_two_norm(
    lower: &[f64],
    root_up: &[f64],
    scale_up: &[f64],
    n: usize,
    kd: usize,
    w: usize,
) -> Option<f64> {
    let mut u = vec![1.0_f64; n];
    let mut v = vec![1.0_f64; n];
    let mut best: Option<f64> = None;
    for _ in 0..4 {
        let au = comparison_forward(lower, root_up, scale_up, n, kd, w, &u)?;
        let at = comparison_backward(lower, scale_up, n, kd, w, &v)?;
        let mut alpha = 0.0_f64;
        let mut beta = 0.0_f64;
        for i in 0..n {
            if !(u[i] > 0.0 && v[i] > 0.0) {
                return best;
            }
            alpha = alpha.max(Interval::point(au[i]).div_scalar(v[i]).hi);
            beta = beta.max(Interval::point(at[i]).div_scalar(u[i]).hi);
        }
        let bound = sqrt_up(
            Interval::point(alpha)
                .mul_interval(Interval::point(beta))
                .hi,
        );
        if bound.is_finite() && bound > 0.0 {
            best = Some(best.map_or(bound, |old: f64| old.min(bound)));
        }
        let u_max = at.iter().copied().fold(0.0_f64, f64::max);
        let v_max = au.iter().copied().fold(0.0_f64, f64::max);
        if !(u_max > 0.0 && v_max > 0.0 && u_max.is_finite() && v_max.is_finite()) {
            break;
        }
        for i in 0..n {
            u[i] = (at[i] / u_max).max(1.0e-8);
            v[i] = (au[i] / v_max).max(1.0e-8);
        }
    }
    best
}

/// Gap from the comparison matrix of `T = L |D|^{1/2}`.
///
/// `||T^{-1}||_2` is at most the square root of the comparison one-norm times
/// the comparison infinity norm, and at most the Collatz value above. Either
/// quantity is an upper bound on `|| |D|^{-1/2} L^{-1} ||_2`.
fn weighted_comparison_gap(
    lower: &[f64],
    diag: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    perturb: f64,
) -> Option<f64> {
    let (root_up, scale_up) = weighted_pivot_scales(diag)?;
    let ones = vec![1.0_f64; n];
    let rows = comparison_forward(lower, &root_up, &scale_up, n, kd, w, &ones)?;
    let cols = comparison_backward(lower, &scale_up, n, kd, w, &ones)?;
    let inf = rows.iter().copied().fold(0.0_f64, f64::max);
    let one = cols.iter().copied().fold(0.0_f64, f64::max);
    let mut bound = sqrt_up(Interval::point(one).mul_interval(Interval::point(inf)).hi);
    if let Some(gap) = gap_from_weighted_norm(bound, perturb) {
        return Some(gap);
    }
    if let Some(collatz) = collatz_comparison_two_norm(lower, &root_up, &scale_up, n, kd, w) {
        bound = bound.min(collatz);
    }
    gap_from_weighted_norm(bound, perturb)
}

/// Upward bound on `|| |D|^{-1/2} L^{-1} ||_2` and the gap it certifies.
///
/// The comparison matrix of `L |D|^{1/2}` is tried first. When that bound
/// does not clear `perturb`, a truncated signed inverse is scaled by the
/// pivot roots. Dense signed columns run only when both of those refuse.
/// Those columns keep the signs of `L` and enclose each residual entry.
/// A Collatz-Wielandt scaling bounds their 2-norm. The truncated panel
/// encloses its residual once per column and once per row instead. The
/// distance from zero is at least the reciprocal of the square of that
/// bound, less `perturb`.
fn weighted_inverse_gap(
    lower: &[f64],
    diag: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    perturb: f64,
) -> Option<f64> {
    if n == 0 || !perturb.is_finite() {
        return None;
    }
    let mut scale = vec![0.0_f64; n];
    for (slot, value) in scale.iter_mut().zip(diag) {
        let root = sqrt_down(value.abs());
        if root.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        *slot = Interval::point(1.0).div_scalar(root).hi;
    }
    if let Some(gap) = weighted_comparison_gap(lower, diag, n, kd, w, perturb) {
        return Some(gap);
    }
    if let Some(gap) = weighted_truncated_gap(lower, &scale, n, kd, w, perturb) {
        return Some(gap);
    }
    let gamma = rgsafemath_core::gamma(2 * (kd + 2));
    if !gamma.is_finite() {
        return None;
    }
    let tiny = Interval::point(f64::from_bits(1))
        .mul_interval(Interval::point((kd + 2) as f64))
        .hi;
    let inflate = Interval::point(1.0).add_interval(Interval::point(gamma)).hi;

    // Stored columns of |S X|, row-major by column index.
    let mut weighted = vec![0.0_f64; n * n];
    let mut x_one = 0.0_f64;
    let mut x_rows = vec![0.0_f64; n];
    let mut r_one = 0.0_f64;
    let mut r_rows = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    for j in 0..n {
        y.fill(0.0);
        y[j] = 1.0;
        for i in (j + 1)..n {
            let k0 = i.saturating_sub(kd).max(j);
            let mut acc = 0.0_f64;
            for k in k0..i {
                acc += lower[i * w + (i - k)] * y[k];
            }
            if !acc.is_finite() {
                return None;
            }
            y[i] = -acc;
        }
        let mut column = 0.0_f64;
        let mut residual_column = 0.0_f64;
        for i in j..n {
            let from = i.saturating_sub(kd).max(j);
            let mut sum = 0.0_f64;
            let mut abs_sum = 0.0_f64;
            for (k, yk) in y.iter().enumerate().take(i + 1).skip(from) {
                let prod = unit_lower_at(lower, w, i, k) * yk;
                sum += prod;
                abs_sum += prod.abs();
            }
            if !sum.is_finite() || !abs_sum.is_finite() {
                return None;
            }
            let abs_up = Interval::point(abs_sum)
                .mul_interval(Interval::point(inflate))
                .add_interval(Interval::point(tiny))
                .hi;
            let err = Interval::point(gamma)
                .mul_interval(Interval::point(abs_up))
                .add_interval(Interval::point(tiny))
                .hi;
            let residual = if i == j {
                Interval::point(1.0).sub_interval(Interval::point(sum))
            } else {
                Interval::point(-sum)
            };
            let magnitude = Interval::point(residual.lo.abs().max(residual.hi.abs()))
                .add_interval(Interval::point(err))
                .hi;
            residual_column = Interval::point(residual_column)
                .add_interval(Interval::point(magnitude))
                .hi;
            r_rows[i] = Interval::point(r_rows[i])
                .add_interval(Interval::point(magnitude))
                .hi;

            let entry = Interval::point(y[i].abs())
                .mul_interval(Interval::point(scale[i]))
                .hi;
            weighted[j * n + i] = entry;
            column = Interval::point(column)
                .add_interval(Interval::point(entry))
                .hi;
            x_rows[i] = Interval::point(x_rows[i])
                .add_interval(Interval::point(entry))
                .hi;
        }
        x_one = x_one.max(column);
        r_one = r_one.max(residual_column);
    }
    let x_inf = x_rows.iter().copied().fold(0.0_f64, f64::max);
    let r_inf = r_rows.iter().copied().fold(0.0_f64, f64::max);
    let residual_two = sqrt_up(
        Interval::point(r_one)
            .mul_interval(Interval::point(r_inf))
            .hi,
    );
    let denom = Interval::point(1.0)
        .sub_interval(Interval::point(residual_two))
        .lo;
    if denom.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let plain = sqrt_up(
        Interval::point(x_one)
            .mul_interval(Interval::point(x_inf))
            .hi,
    );
    let scaled = collatz_two_norm(&weighted, n).unwrap_or(plain);
    let bound = Interval::point(plain.min(scaled)).div_scalar(denom).hi;
    if !bound.is_finite() || bound <= 0.0 {
        return None;
    }
    let square = Interval::point(bound).square().hi;
    let gap_band = Interval::point(1.0).div_scalar(square).lo;
    if gap_band.partial_cmp(&perturb) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let cleared = Interval::point(gap_band)
        .sub_interval(Interval::point(perturb))
        .lo;
    Some(cleared.max(0.0))
}

/// Collatz-Wielandt upper bound on the 2-norm of a nonnegative matrix stored
/// by columns, `matrix[j * n + i]`.
fn collatz_two_norm(matrix: &[f64], n: usize) -> Option<f64> {
    let mut u = vec![1.0_f64; n];
    let mut v = vec![1.0_f64; n];
    for _ in 0..4 {
        let mut next_v = vec![0.0_f64; n];
        let mut next_u = vec![0.0_f64; n];
        for j in 0..n {
            let column = &matrix[j * n..(j + 1) * n];
            let mut down = 0.0_f64;
            for (i, entry) in column.iter().enumerate().skip(j) {
                next_v[i] += entry * u[j];
                down += entry * v[i];
            }
            next_u[j] = down;
        }
        let v_max = next_v.iter().copied().fold(0.0_f64, f64::max);
        let u_max = next_u.iter().copied().fold(0.0_f64, f64::max);
        if !(v_max > 0.0 && u_max > 0.0 && v_max.is_finite() && u_max.is_finite()) {
            return None;
        }
        for i in 0..n {
            v[i] = (next_v[i] / v_max).max(1.0e-8);
            u[i] = (next_u[i] / u_max).max(1.0e-8);
        }
    }
    let mut row = 0.0_f64;
    let mut col = 0.0_f64;
    let mut across = vec![0.0_f64; n];
    for j in 0..n {
        let column = &matrix[j * n..(j + 1) * n];
        let mut down = 0.0_f64;
        for (i, entry) in column.iter().enumerate().skip(j) {
            across[i] = Interval::point(across[i])
                .add_interval(Interval::point(*entry).mul_interval(Interval::point(u[j])))
                .hi;
            down = Interval::point(down)
                .add_interval(Interval::point(*entry).mul_interval(Interval::point(v[i])))
                .hi;
        }
        col = col.max(Interval::point(down).div_scalar(u[j]).hi);
    }
    for (value, weight) in across.iter().zip(&v) {
        row = row.max(Interval::point(*value).div_scalar(*weight).hi);
    }
    let bound = sqrt_up(Interval::point(row).mul_interval(Interval::point(col)).hi);
    bound.is_finite().then_some(bound)
}

/// Absolute products, rounded gaps, band distance, and row stride.
#[cfg(test)]
type RecordedResidual = (Vec<f64>, Vec<f64>, usize, usize);

#[cfg(test)]
thread_local! {
    pub(super) static BANDED_CERTIFIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static BANDED_RESIDUALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static OFF_DIAG_RESIDUAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static RECORDED_RESIDUAL: std::cell::RefCell<Option<RecordedResidual>> =
        const { std::cell::RefCell::new(None) };
}

/// Off-band norm, factor residual, and perturbation that entered the gap.
#[cfg(test)]
type UsedEnclosure = (f64, f64, f64);

#[cfg(test)]
thread_local! {
    static USED_ENCLOSURE: std::cell::Cell<Option<UsedEnclosure>> =
        const { std::cell::Cell::new(None) };
}

/// Enclosure of the symmetrized entry `(A_ij + A_ji) / 2 - shift δ_ij`.
fn enclosed_band(a: ArrayView2<f64>, shift: f64, i: usize, j: usize) -> Interval {
    let entry = Interval::point(a[(i, j)])
        .add_interval(Interval::point(a[(j, i)]))
        .div_scalar(2.0);
    if i == j {
        entry.sub_interval(Interval::point(shift))
    } else {
        entry
    }
}

/// The nearest-rounded band entry that the numeric factor starts from.
fn stored_band(a: ArrayView2<f64>, shift: f64, i: usize, j: usize) -> f64 {
    let mut value = 0.5 * (a[(i, j)] + a[(j, i)]);
    if i == j {
        value -= shift;
    }
    value
}

/// Upper bound on the Frobenius norm of `M - L D L^T` inside the band.
///
/// `M` is the enclosed symmetrized `A - shift I`. `term_abs` and `diff_abs`
/// are the absolute product and the rounded-product gap recorded while the
/// factor was computed. Each entry is that gap plus a
/// [`rgsafemath_core::gamma`] cover of the product and the sum, plus the
/// distance from the stored entry to `M`.
fn band_factor_residual(
    a: ArrayView2<f64>,
    shift: f64,
    term_abs: &[f64],
    diff_abs: &[f64],
    n: usize,
    kd: usize,
    w: usize,
) -> Option<f64> {
    let gamma = rgsafemath_core::gamma(4 * (kd + 2));
    if !gamma.is_finite() {
        return None;
    }
    let tiny = Interval::point(f64::from_bits(1))
        .mul_interval(Interval::point((kd + 2) as f64))
        .hi;
    let inflate = Interval::point(1.0).add_interval(Interval::point(gamma)).hi;
    let mut squares = Interval::point(0.0);
    for i in 0..n {
        let k0 = i.saturating_sub(kd);
        for j in k0..=i {
            let stored = stored_band(a, shift, i, j);
            let input = enclosed_band(a, shift, i, j).sub_interval(Interval::point(stored));
            let input_err = input.lo.abs().max(input.hi.abs());
            let slot = i * w + (i - j);
            let magnitude = Interval::point(term_abs[slot])
                .mul_interval(Interval::point(inflate))
                .add_interval(Interval::point(stored.abs()))
                .hi;
            let round = Interval::point(gamma)
                .mul_interval(Interval::point(magnitude))
                .add_interval(Interval::point(tiny))
                .hi;
            let bound = Interval::point(diff_abs[slot])
                .add_interval(Interval::point(round))
                .add_interval(Interval::point(input_err))
                .hi;
            if !bound.is_finite() {
                return None;
            }
            let square = Interval::point(bound).square();
            squares = squares.add_interval(square);
            if i != j {
                squares = squares.add_interval(square);
                #[cfg(test)]
                OFF_DIAG_RESIDUAL.with(|count| count.set(count.get() + 1));
            }
        }
    }
    let norm = sqrt_up(squares.hi);
    norm.is_finite().then_some(norm)
}

/// Spectral gap of `L D L^T` after removing `perturb`, when `inv` upper-bounds
/// `||L^{-1}||_2`.
fn certified_gap(min_abs: f64, inv: f64, perturb: f64) -> Option<f64> {
    if !inv.is_finite() || inv < 1.0 || !min_abs.is_finite() || !perturb.is_finite() {
        return None;
    }
    let inv2 = Interval::point(inv).square().hi;
    let gap_band = Interval::point(min_abs).div_scalar(inv2).lo;
    if gap_band.partial_cmp(&perturb) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let cleared = Interval::point(gap_band)
        .sub_interval(Interval::point(perturb))
        .lo;
    Some(cleared.max(0.0))
}

/// Upper bound on `||L^{-1}||_2` for the unit lower-triangular band `L`.
///
/// The first bound is the square root of the comparison-matrix one-norm
/// times the comparison-matrix infinity norm. When that clears the pivot
/// gap, it is returned. When `perturb` is positive and the bound exceeds
/// 32 times the square root of `min_abs / perturb`, it is returned without
/// a tighter try. The caller then tries enclosed elimination before a
/// weighted bound. A narrower miss tries a truncated inverse that keeps
/// the signs of `L`, then a computed one-norm. An infinity norm or a
/// one-norm alone is not a 2-norm bound.
fn inverse_two_norm_bound(
    lower: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    min_abs: f64,
    perturb: f64,
) -> f64 {
    let inverse_inf = unit_lower_inverse_inf_bound(lower, n, kd, w);
    let inverse_one = unit_lower_inverse_one_bound(lower, n, kd, w);
    let mut best = sqrt_up(
        Interval::point(inverse_one)
            .mul_interval(Interval::point(inverse_inf))
            .hi,
    );
    if certified_gap(min_abs, best, perturb).is_some() {
        return best;
    }
    // The computed one-norm tightens this comparison by less than a factor
    // of 32 on these bands. A wider miss leaves the weighted bound.
    if perturb > 0.0 {
        let ratio = Interval::point(min_abs).div_scalar(perturb).hi;
        let room = sqrt_up(ratio);
        if room.is_finite() && best > room * 32.0 {
            return best;
        }
    }
    if let Some(signed) = signed_inverse_two_norm(lower, n, kd, w) {
        best = best.min(signed);
        if certified_gap(min_abs, best, perturb).is_some() {
            return best;
        }
    }
    let tight_one = inverse_one_norm_upper(lower, n, kd, w);
    let tight = sqrt_up(
        Interval::point(tight_one)
            .mul_interval(Interval::point(inverse_inf))
            .hi,
    );
    best.min(tight)
}

/// Upward enclosure of `||L^{-1}||_1` from the absolute entries of `L`.
///
/// This is the infinity-norm recurrence of `L^{-T}`.
fn unit_lower_inverse_one_bound(lower: &[f64], n: usize, kd: usize, w: usize) -> f64 {
    let mut col_sum = vec![0.0_f64; n];
    let mut max_sum = 1.0_f64;
    for j in (0..n).rev() {
        let end = j.saturating_add(kd).min(n.saturating_sub(1));
        let mut acc = 1.0_f64;
        for i in (j + 1)..=end {
            let prod = Interval::point(lower[i * w + (i - j)].abs())
                .mul_interval(Interval::point(col_sum[i]))
                .hi;
            acc = Interval::point(acc).add_interval(Interval::point(prod)).hi;
        }
        if !acc.is_finite() {
            return f64::INFINITY;
        }
        col_sum[j] = acc;
        if acc > max_sum {
            max_sum = acc;
        }
    }
    max_sum
}

/// Entry `(row, col)` of a lower band stored by rows with stride `stride`.
fn band_at(band: &[f64], stride: usize, row: usize, col: usize) -> f64 {
    if col > row || row - col >= stride {
        0.0
    } else {
        band[row * stride + (row - col)]
    }
}

/// Entry of the unit lower-triangular factor. The diagonal slot of `lower`
/// still holds the stored matrix entry, so the unit diagonal is supplied here.
fn unit_lower_at(lower: &[f64], w: usize, row: usize, col: usize) -> f64 {
    if row == col {
        1.0
    } else {
        band_at(lower, w, row, col)
    }
}

/// Upper bound on `||L^{-1}||_2` from a truncated inverse `X` that keeps the
/// signs of `L`.
///
/// With `R = I - L X` and `||R|| < 1`, `||L^{-1}|| <= ||X|| / (1 - ||R||)`
/// in the one-norm and in the infinity norm. The 2-norm is at most the
/// square root of the product of those two bounds.
fn signed_inverse_two_norm(lower: &[f64], n: usize, kd: usize, w: usize) -> Option<f64> {
    if n == 0 || kd == 0 {
        return Some(1.0);
    }
    let mut widths = Vec::new();
    for width in [8usize, 16, 32] {
        let width = width.min(n - 1);
        if !widths.contains(&width) {
            widths.push(width);
        }
        if width == n - 1 {
            break;
        }
    }
    let wide = (2 * kd).min(n - 1);
    if wide <= 64 && !widths.contains(&wide) {
        widths.push(wide);
    }
    let mut best: Option<f64> = None;
    for width in widths {
        if let Some(bound) = truncated_inverse_two_norm(lower, n, kd, w, width, None) {
            match best {
                Some(old) if bound >= old => break,
                _ => best = Some(bound),
            }
        }
    }
    best
}

/// Upper bound on a nonnegative sum accumulated in nearest rounding.
///
/// `gamma` covers the roundings of that sum. `tiny` covers products and
/// sums that underflow.
fn upper_nearest_sum(value: f64, gamma: f64, tiny: f64) -> Option<f64> {
    if !value.is_finite() || value < 0.0 || !gamma.is_finite() || gamma < 0.0 {
        return None;
    }
    let denom = Interval::point(1.0).sub_interval(Interval::point(gamma)).lo;
    if denom.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let lifted = Interval::point(value)
        .add_interval(Interval::point(tiny))
        .hi;
    let upper = Interval::point(lifted).div_scalar(denom).hi;
    upper.is_finite().then_some(upper)
}

/// Columns solved together so one row of `L` feeds the whole panel.
const TRUNC_PANEL: usize = 8;

/// One panel of the truncated signed inverse, stored by rows.
///
/// Row `i` of column `j0 + c` lives at `(i - j0) * cols + c` while that
/// entry is inside the kept band. The tail arrays are column-major and
/// start at the first row past `j + v`.
struct TruncPanel {
    j0: usize,
    cols: usize,
    x: Vec<f64>,
    /// Absolute products of each kept row, without the unit diagonal.
    abs: Vec<f64>,
    tail_mag: Vec<f64>,
    tail_abs: Vec<f64>,
}

/// Nearest sums that the panel fold encloses once per column and per row.
struct TruncJob<'a> {
    n: usize,
    kd: usize,
    v: usize,
    scale: Option<&'a [f64]>,
    gamma_dot: f64,
    gamma_col: f64,
    tiny_col: f64,
    x_one: &'a mut f64,
    x_rows: &'a mut [f64],
    r_one: &'a mut f64,
    r_rows: &'a mut [f64],
    a_rows: &'a mut [f64],
}

/// Upper bound on `||S L^{-1}||_2` from a truncated signed inverse `X`.
///
/// `S` is the pivot scale when `scale` is given and the identity otherwise.
/// Several columns are filled together, so each row of `L` is applied to
/// the whole panel while it sits in register. Inside the kept band the
/// residual is rounding only, and its magnitudes are enclosed from the
/// absolute products. The truncation tail stays in the residual. Both are
/// summed in nearest rounding and enclosed once per column and once per row.
fn truncated_inverse_two_norm(
    lower: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    v: usize,
    scale: Option<&[f64]>,
) -> Option<f64> {
    let gamma_dot = rgsafemath_core::gamma(2 * (kd + 2));
    let gamma_col = rgsafemath_core::gamma(2 * (v + kd + 3));
    let gamma_row = rgsafemath_core::gamma(2 * (n + 2));
    if !gamma_dot.is_finite() || !gamma_col.is_finite() || !gamma_row.is_finite() {
        return None;
    }
    let unit = f64::from_bits(1);
    let tiny_dot = Interval::point(unit)
        .mul_interval(Interval::point((kd + 2) as f64))
        .hi;
    let tiny_col = Interval::point(tiny_dot)
        .mul_interval(Interval::point((v + kd + 3) as f64))
        .hi;
    let tiny_row = Interval::point(tiny_dot)
        .mul_interval(Interval::point((n + 2) as f64))
        .hi;

    let mut x_one = 0.0_f64;
    let mut x_rows = vec![0.0_f64; n];
    let mut r_one = 0.0_f64;
    let mut r_rows = vec![0.0_f64; n];
    let mut a_rows = vec![0.0_f64; n];
    let mut job = TruncJob {
        n,
        kd,
        v,
        scale,
        gamma_dot,
        gamma_col,
        tiny_col,
        x_one: &mut x_one,
        x_rows: &mut x_rows,
        r_one: &mut r_one,
        r_rows: &mut r_rows,
        a_rows: &mut a_rows,
    };
    let mut j0 = 0usize;
    while j0 < n {
        let cols = (n - j0).min(TRUNC_PANEL);
        let panel = fill_truncation_panel(lower, n, kd, w, v, j0, cols)?;
        fold_truncation_panel(&panel, &mut job)?;
        j0 += cols;
    }
    let mut x_inf = 0.0_f64;
    let mut r_inf = 0.0_f64;
    for ((xrow, rrow), arow) in job
        .x_rows
        .iter()
        .zip(job.r_rows.iter())
        .zip(job.a_rows.iter())
    {
        x_inf = x_inf.max(upper_nearest_sum(*xrow, gamma_row, tiny_row)?);
        r_inf = r_inf.max(residual_sum_upper(
            *rrow, *arow, gamma_dot, gamma_row, tiny_row,
        )?);
    }
    let one_gap = Interval::point(1.0)
        .sub_interval(Interval::point(*job.r_one))
        .lo;
    let inf_gap = Interval::point(1.0).sub_interval(Interval::point(r_inf)).lo;
    if one_gap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        || inf_gap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return None;
    }
    let one = Interval::point(*job.x_one).div_scalar(one_gap).hi;
    let inf = Interval::point(x_inf).div_scalar(inf_gap).hi;
    let bound = sqrt_up(Interval::point(one).mul_interval(Interval::point(inf)).hi);
    bound.is_finite().then_some(bound)
}

/// Panel of truncated columns starting at `j0`.
fn fill_truncation_panel(
    lower: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    v: usize,
    j0: usize,
    cols: usize,
) -> Option<TruncPanel> {
    let height = (cols + v).min(n - j0);
    let tail = kd.max(1);
    let mut panel = TruncPanel {
        j0,
        cols,
        x: vec![0.0_f64; height * cols],
        abs: vec![0.0_f64; height * cols],
        tail_mag: vec![0.0_f64; cols * tail],
        tail_abs: vec![0.0_f64; cols * tail],
    };
    #[cfg(target_arch = "x86_64")]
    let avx = trunc_panel_avx(cols, v) && !forced_scalar_panel();
    let last_keep = (j0 + cols - 1 + v).min(n - 1);
    let last_tail = (j0 + cols - 1 + v + kd).min(n - 1);
    for i in j0..=last_tail {
        if i <= last_keep {
            #[cfg(target_arch = "x86_64")]
            {
                if avx && i >= j0 + TRUNC_PANEL && i <= j0 + v {
                    // Safety: `trunc_panel_avx` promised AVX-512F, and the row kernel
                    // uses only those operations.
                    unsafe { trunc_panel_build_avx512(lower, &mut panel, i, kd, w) }
                } else {
                    trunc_panel_build_scalar(lower, &mut panel, i, kd, w, v)?;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            trunc_panel_build_scalar(lower, &mut panel, i, kd, w, v)?;
        }
        // Earlier columns of the panel finish their kept band while later
        // columns are still inside it, so the tail of this row is measured
        // after the kept entries have been stored.
        if kd > 0 && i > j0 + v {
            #[cfg(target_arch = "x86_64")]
            {
                if avx {
                    // Safety: `trunc_panel_avx` promised AVX-512F, and the row kernel
                    // uses only those operations.
                    unsafe { trunc_panel_tail_avx512(lower, &mut panel, i, n, kd, w, v) }
                } else {
                    trunc_panel_tail_scalar(lower, &mut panel, i, n, kd, w, v)?;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            trunc_panel_tail_scalar(lower, &mut panel, i, n, kd, w, v)?;
        }
    }
    Some(panel)
}

// Test switch that sends every panel through the scalar kernels.
// A doc comment here is unused: `thread_local!` does not pass it to rustdoc.
#[cfg(test)]
thread_local! {
    static FORCE_SCALAR_PANEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, target_arch = "x86_64"))]
fn forced_scalar_panel() -> bool {
    FORCE_SCALAR_PANEL.with(std::cell::Cell::get)
}

#[cfg(all(not(test), target_arch = "x86_64"))]
fn forced_scalar_panel() -> bool {
    false
}

/// True when this panel can take the AVX-512 row kernels.
#[cfg(target_arch = "x86_64")]
fn trunc_panel_avx(cols: usize, v: usize) -> bool {
    cols == TRUNC_PANEL && v >= TRUNC_PANEL && std::is_x86_feature_detected!("avx512f")
}

/// One kept row of a panel, one column at a time.
fn trunc_panel_build_scalar(
    lower: &[f64],
    panel: &mut TruncPanel,
    i: usize,
    kd: usize,
    w: usize,
    v: usize,
) -> Option<()> {
    let j0 = panel.j0;
    let cols = panel.cols;
    for c in 0..cols {
        let j = j0 + c;
        if i < j || i > j + v {
            continue;
        }
        let slot = (i - j0) * cols + c;
        if i == j {
            panel.x[slot] = 1.0;
            panel.abs[slot] = 0.0;
            continue;
        }
        let from = i.saturating_sub(kd).max(j);
        let mut sum = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for k in from..i {
            let prod = lower[i * w + (i - k)] * panel.x[(k - j0) * cols + c];
            sum += prod;
            abs_sum += prod.abs();
        }
        if !sum.is_finite() || !abs_sum.is_finite() {
            return None;
        }
        panel.x[slot] = -sum;
        panel.abs[slot] = abs_sum;
    }
    Some(())
}

/// One tail row of a panel, one column at a time.
fn trunc_panel_tail_scalar(
    lower: &[f64],
    panel: &mut TruncPanel,
    i: usize,
    n: usize,
    kd: usize,
    w: usize,
    v: usize,
) -> Option<()> {
    let j0 = panel.j0;
    for c in 0..panel.cols {
        let j = j0 + c;
        let end = (j + v + kd).min(n - 1);
        if i <= j + v || i > end {
            continue;
        }
        let from = i.saturating_sub(kd).max(j);
        let mut sum = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for k in from..=j + v {
            let prod = lower[i * w + (i - k)] * panel.x[(k - j0) * panel.cols + c];
            sum += prod;
            abs_sum += prod.abs();
        }
        if !sum.is_finite() || !abs_sum.is_finite() {
            return None;
        }
        let slot = c * kd + (i - (j + v) - 1);
        panel.tail_mag[slot] = sum.abs();
        panel.tail_abs[slot] = abs_sum;
    }
    Some(())
}

/// Kept row of an eight-column panel.
///
/// # Safety
///
/// The caller has detected AVX-512F, and `panel.cols` is 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn trunc_panel_build_avx512(
    lower: &[f64],
    panel: &mut TruncPanel,
    i: usize,
    kd: usize,
    w: usize,
) {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_fmadd_pd,
        _mm512_loadu_pd, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
        _mm512_sub_pd,
    };
    let cols = TRUNC_PANEL;
    let j0 = panel.j0;
    let mut acc = _mm512_setzero_pd();
    let mut aacc = _mm512_setzero_pd();
    let sign = _mm512_set1_epi64(0x7fff_ffff_ffff_ffffu64 as i64);
    let k0 = i.saturating_sub(kd).max(j0);
    for k in k0..i {
        let ell = lower[i * w + (i - k)];
        let coef = _mm512_set1_pd(ell);
        let abs_coef = _mm512_set1_pd(ell.abs());
        let xk = unsafe { _mm512_loadu_pd(panel.x.as_ptr().add((k - j0) * cols)) };
        let abs_x = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(xk), sign));
        acc = _mm512_fmadd_pd(coef, xk, acc);
        aacc = _mm512_fmadd_pd(abs_coef, abs_x, aacc);
    }
    let y = _mm512_sub_pd(_mm512_setzero_pd(), acc);
    let r = (i - j0) * cols;
    unsafe {
        _mm512_storeu_pd(panel.x.as_mut_ptr().add(r), y);
        _mm512_storeu_pd(panel.abs.as_mut_ptr().add(r), aacc);
    }
}

/// Tail row of an eight-column panel.
///
/// # Safety
///
/// The caller has detected AVX-512F, and `panel.cols` is 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn trunc_panel_tail_avx512(
    lower: &[f64],
    panel: &mut TruncPanel,
    i: usize,
    n: usize,
    kd: usize,
    w: usize,
    v: usize,
) {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_fmadd_pd,
        _mm512_loadu_pd, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };
    let cols = TRUNC_PANEL;
    let j0 = panel.j0;
    let mut acc = _mm512_setzero_pd();
    let mut aacc = _mm512_setzero_pd();
    let sign = _mm512_set1_epi64(0x7fff_ffff_ffff_ffffu64 as i64);
    let k0 = i.saturating_sub(kd).max(j0);
    let k1 = (j0 + cols - 1 + v).min(i - 1);
    if k0 <= k1 {
        for k in k0..=k1 {
            let ell = lower[i * w + (i - k)];
            let coef = _mm512_set1_pd(ell);
            let abs_coef = _mm512_set1_pd(ell.abs());
            let xk = unsafe { _mm512_loadu_pd(panel.x.as_ptr().add((k - j0) * cols)) };
            let abs_x = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(xk), sign));
            acc = _mm512_fmadd_pd(coef, xk, acc);
            aacc = _mm512_fmadd_pd(abs_coef, abs_x, aacc);
        }
    }
    let mut mag = [0.0_f64; TRUNC_PANEL];
    let mut absolute = [0.0_f64; TRUNC_PANEL];
    let acc_abs = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(acc), sign));
    unsafe {
        _mm512_storeu_pd(mag.as_mut_ptr(), acc_abs);
        _mm512_storeu_pd(absolute.as_mut_ptr(), aacc);
    }
    for c in 0..cols {
        let j = j0 + c;
        let end = (j + v + kd).min(n - 1);
        if i <= j + v || i > end {
            continue;
        }
        let slot = c * kd + (i - (j + v) - 1);
        panel.tail_mag[slot] = mag[c];
        panel.tail_abs[slot] = absolute[c];
    }
}

/// Column and row sums for one panel.
///
/// The kept band contributes only its absolute products. The rows past
/// `j + v` contribute the measured truncation tail.
fn fold_truncation_panel(panel: &TruncPanel, job: &mut TruncJob<'_>) -> Option<()> {
    let n = job.n;
    let kd = job.kd;
    let v = job.v;
    let j0 = panel.j0;
    for j in j0..j0 + panel.cols {
        let c = j - j0;
        let span = v.min(n - 1 - j);
        let mut c_x = 0.0_f64;
        for offset in 0..=span {
            let i = j + offset;
            let mut magnitude = panel.x[(i - j0) * panel.cols + c].abs();
            if let Some(scale) = job.scale {
                magnitude *= scale[i];
            }
            c_x += magnitude;
            job.x_rows[i] += magnitude;
        }
        let c_x = upper_nearest_sum(c_x, job.gamma_col, job.tiny_col)?;
        *job.x_one = job.x_one.max(c_x);

        let mut c_r = 0.0_f64;
        let mut c_a = 0.0_f64;
        let last = (j + v + kd).min(n - 1);
        for i in j..=last {
            let offset = i - j;
            let from = j.max(i.saturating_sub(kd));
            let (magnitude, absolute) = if offset <= v {
                let kept = (i - j0) * panel.cols + c;
                (0.0, panel.abs[kept])
            } else if from > j + v {
                (0.0, 0.0)
            } else {
                let slot = c * kd.max(1) + (offset - v - 1);
                (panel.tail_mag[slot], panel.tail_abs[slot])
            };
            c_r += magnitude;
            c_a += absolute;
            job.r_rows[i] += magnitude;
            job.a_rows[i] += absolute;
        }
        let resid = residual_sum_upper(c_r, c_a, job.gamma_dot, job.gamma_col, job.tiny_col)?;
        *job.r_one = job.r_one.max(resid);
    }
    Some(())
}

/// Upper bound on a sum of residual magnitudes from nearest sums.
///
/// `magnitude` sums the computed residual entries. `absolute` sums the
/// absolute dots behind them. The dot error is `gamma_dot` times those
/// absolute dots.
fn residual_sum_upper(
    magnitude: f64,
    absolute: f64,
    gamma_dot: f64,
    gamma_sum: f64,
    tiny: f64,
) -> Option<f64> {
    let r_up = upper_nearest_sum(magnitude, gamma_sum, tiny)?;
    let a_up = upper_nearest_sum(absolute, gamma_sum, tiny)?;
    let abs_exact = upper_nearest_sum(a_up, gamma_dot, tiny)?;
    let grown = Interval::point(1.0)
        .add_interval(Interval::point(gamma_dot))
        .hi;
    let resid = Interval::point(r_up)
        .mul_interval(Interval::point(grown))
        .add_interval(Interval::point(gamma_dot).mul_interval(Interval::point(abs_exact)))
        .add_interval(Interval::point(tiny))
        .hi;
    resid.is_finite().then_some(resid)
}

/// Gap from a truncated signed inverse of `L`, scaled by `|D|^{-1/2}`.
///
/// The widths stay far below the dense column count. The first width whose
/// residual is contractive and whose gap clears `perturb` is the certificate.
fn weighted_truncated_gap(
    lower: &[f64],
    scale: &[f64],
    n: usize,
    kd: usize,
    w: usize,
    perturb: f64,
) -> Option<f64> {
    if n <= 1 {
        return gap_from_weighted_norm(scale.first().copied().unwrap_or(0.0), perturb);
    }
    let mut widths = Vec::new();
    // Width 256 refuses one positive order-4098 edge, so the wider
    // window is tried first.
    let seeds: &[usize] = if n >= 1024 {
        &[512, 768, 256]
    } else {
        &[32, 64, 128, 256]
    };
    for width in seeds {
        let width = (*width).min(n - 1);
        if width == 0 || widths.contains(&width) {
            continue;
        }
        widths.push(width);
        if width == n - 1 {
            break;
        }
    }
    for width in widths {
        let Some(bound) = truncated_inverse_two_norm(lower, n, kd, w, width, Some(scale)) else {
            continue;
        };
        if let Some(gap) = gap_from_weighted_norm(bound, perturb) {
            return Some(gap);
        }
    }
    None
}

/// Upward enclosure of `||L^{-1}||_∞`.
///
/// `R_i ≤ 1 + Σ |L_ik| R_k` over the band below the unit diagonal. Each
/// product and sum is stepped outward, so the returned value is at least
/// the exact infinity norm. A unit lower-triangular inverse can still have
/// `||L^{-1}||_2 > ||L^{-1}||_∞`, so callers turn this into a 2-norm bound
/// before they divide a pivot gap by it.
fn unit_lower_inverse_inf_bound(lower: &[f64], n: usize, kd: usize, w: usize) -> f64 {
    let mut row_sum = vec![0.0_f64; n];
    let mut max_sum = 1.0_f64;
    for i in 0..n {
        let k0 = i.saturating_sub(kd);
        let mut acc = 1.0_f64;
        let row = i * w;
        for k in k0..i {
            let prod = Interval::point(lower[row + (i - k)].abs())
                .mul_interval(Interval::point(row_sum[k]))
                .hi;
            acc = Interval::point(acc).add_interval(Interval::point(prod)).hi;
        }
        if !acc.is_finite() {
            return f64::INFINITY;
        }
        row_sum[i] = acc;
        if acc > max_sum {
            max_sum = acc;
        }
    }
    max_sum
}

/// Upper bound on `||L^{-1}||_1` from a computed column norm plus the
/// componentwise residual of the substitution.
fn inverse_one_norm_upper(lower: &[f64], n: usize, kd: usize, w: usize) -> f64 {
    if kd == 0 || n == 0 {
        return 1.0;
    }
    let alpha = inverse_one_norm_computed(lower, n, kd, w);
    if !alpha.is_finite() {
        return f64::INFINITY;
    }
    let mut max_col = 1.0_f64;
    for j in 0..n {
        let mut col = 1.0_f64;
        let end = (j + kd).min(n - 1);
        for i in (j + 1)..=end {
            col = Interval::point(col)
                .add_interval(Interval::point(lower[i * w + (i - j)].abs()))
                .hi;
        }
        if col > max_col {
            max_col = col;
        }
    }
    // Substitution dots of length `kd` (FMA or separate mul/add) plus the
    // absolute-column sum. Four units of γ_kd cover that model.
    let gamma = rgsafemath_core::gamma(4 * (kd + 1));
    let summed = rgsafemath_core::gamma(2 * n);
    if !gamma.is_finite() || !summed.is_finite() {
        return f64::INFINITY;
    }
    let beta = Interval::point(gamma)
        .mul_interval(Interval::point(max_col))
        .hi;
    let alpha_up = Interval::point(alpha)
        .mul_interval(Interval::point(1.0).add_interval(Interval::point(summed)))
        .hi;
    let denom = Interval::point(1.0)
        .sub_interval(Interval::point(alpha_up).mul_interval(Interval::point(beta)))
        .lo;
    if denom.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return f64::INFINITY;
    }
    Interval::point(alpha_up).div_scalar(denom).hi
}

fn inverse_one_norm_computed(lower: &[f64], n: usize, kd: usize, w: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        // Safety: the detector promised AVX-512F, and the routine uses only those ops.
        return unsafe { inverse_one_norm_avx512(lower, n, kd, w) };
    }
    inverse_one_norm_scalar(lower, n, kd, w)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn inverse_one_norm_avx512(lower: &[f64], n: usize, kd: usize, w: usize) -> f64 {
    use std::arch::x86_64::{
        _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
        _mm512_sub_pd,
    };
    const PANEL: usize = 8;
    let mut max_sum = 0.0_f64;
    let mut win = vec![0.0_f64; kd * PANEL];
    let mut j0 = 0usize;
    while j0 < n {
        let cols = (n - j0).min(PANEL);
        win.fill(0.0);
        let mut sums = [0.0_f64; PANEL];
        for i in j0..n {
            let slot = (i % kd) * PANEL;
            let mut row_y = [0.0_f64; PANEL];
            if i >= j0 + cols {
                let k0 = i.saturating_sub(kd).max(j0);
                let mut acc = _mm512_setzero_pd();
                let row = i * w;
                for k in k0..i {
                    let coef = _mm512_set1_pd(lower[row + (i - k)]);
                    let yk = unsafe { _mm512_loadu_pd(win.as_ptr().add((k % kd) * PANEL)) };
                    acc = _mm512_fmadd_pd(coef, yk, acc);
                }
                let neg = _mm512_sub_pd(_mm512_setzero_pd(), acc);
                unsafe { _mm512_storeu_pd(row_y.as_mut_ptr(), neg) };
                row_y[cols..PANEL].fill(0.0);
            } else {
                for c in 0..cols {
                    let j = j0 + c;
                    row_y[c] = if i < j {
                        0.0
                    } else if i == j {
                        1.0
                    } else {
                        let k0 = i.saturating_sub(kd).max(j);
                        let mut acc = 0.0_f64;
                        let row = i * w;
                        for k in k0..i {
                            acc += lower[row + (i - k)] * win[(k % kd) * PANEL + c];
                        }
                        -acc
                    };
                }
            }
            for (sum, value) in sums.iter_mut().zip(row_y.iter()).take(cols) {
                *sum += value.abs();
            }
            win[slot..slot + cols].copy_from_slice(&row_y[..cols]);
        }
        for sum in sums.iter().take(cols) {
            if *sum > max_sum {
                max_sum = *sum;
            }
        }
        j0 += cols;
    }
    max_sum
}

fn inverse_one_norm_scalar(lower: &[f64], n: usize, kd: usize, w: usize) -> f64 {
    let mut max_sum = 0.0_f64;
    let mut y = vec![0.0_f64; n];
    for j in 0..n {
        y[j] = 1.0;
        let mut sum = 1.0_f64;
        for i in (j + 1)..n {
            let k0 = i.saturating_sub(kd).max(j);
            let mut acc = 0.0_f64;
            let row = i * w;
            for k in k0..i {
                acc += lower[row + (i - k)] * y[k];
            }
            let value = -acc;
            y[i] = value;
            sum += value.abs();
        }
        y[j..].fill(0.0);
        if sum > max_sum {
            max_sum = sum;
        }
    }
    max_sum
}

/// Partial-pivoting LU of a complex band.
pub(super) struct ComplexBandLu {
    kl: usize,
    /// Band row of the diagonal inside each column.
    kv: usize,
    ld: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    piv: Vec<usize>,
    /// Off-band pairs `(i, j, re, im)` of `z B - A`, with `i < j`.
    off: Vec<(usize, usize, f64, f64)>,
}

impl ComplexBandLu {
    pub(super) fn factor(
        a: ArrayView2<f64>,
        b: ArrayView2<f64>,
        shift: f64,
        height: f64,
        kd: usize,
        tol: f64,
    ) -> Result<Self, SaddleError> {
        let n = a.nrows();
        let (kl, ku) = (kd, kd);
        let kv = kl + ku;
        let ld = 2 * kl + ku + 1;
        let mut re = vec![0.0; ld * n];
        let mut im = vec![0.0; ld * n];
        for j in 0..n {
            let i0 = j.saturating_sub(ku);
            let i1 = (j + kl).min(n - 1);
            for i in i0..=i1 {
                let row = kv + i - j;
                let slot = row + j * ld;
                re[slot] = shift * b[(i, j)] - a[(i, j)];
                im[slot] = height * b[(i, j)];
                if !re[slot].is_finite() || !im[slot].is_finite() {
                    return Err(SaddleError::NonFinite("FEAST complex shift"));
                }
            }
        }
        let mut piv = vec![0; n];
        // `ju` is the 1-based index of the last column this stage touches.
        let mut ju = 1usize;
        for j1 in 1..=n {
            let j = j1 - 1;
            if j1 + kv <= n {
                let col = j1 + kv - 1;
                for row in 0..kl {
                    let slot = row + col * ld;
                    re[slot] = 0.0;
                    im[slot] = 0.0;
                }
            }
            let km = kl.min(n - j1);
            let mut jp = 0usize;
            let mut best = 0.0_f64;
            for t in 0..=km {
                let slot = kv + t + j * ld;
                let mag = rgsafemath_core::hypot_certified(re[slot], im[slot]);
                if mag > best {
                    best = mag;
                    jp = t;
                }
            }
            piv[j] = j + jp;
            if !best.is_finite() || best <= tol {
                return Err(SaddleError::Singular(j));
            }
            ju = ju.max((j1 + ku + jp).min(n));
            if jp != 0 {
                let len = ju - j1 + 1;
                for t in 0..len {
                    let col = j + t;
                    let down = kv + jp - t + col * ld;
                    let diag = kv - t + col * ld;
                    re.swap(down, diag);
                    im.swap(down, diag);
                }
            }
            if km > 0 {
                let diag = kv + j * ld;
                let (pr, pi) = (re[diag], im[diag]);
                for t in 1..=km {
                    let slot = kv + t + j * ld;
                    let (fr, fi) = cdiv(re[slot], im[slot], pr, pi);
                    re[slot] = fr;
                    im[slot] = fi;
                }
                if ju > j1 {
                    let cols = ju - j1;
                    for s in 0..cols {
                        let y = kv - 1 - s + (j + 1 + s) * ld;
                        let (yr, yi) = (re[y], im[y]);
                        for i in 0..km {
                            let x = kv + 1 + i + j * ld;
                            let (ur, ui) = cmul(re[x], im[x], yr, yi);
                            let dest = kv + i - s + (j + 1 + s) * ld;
                            re[dest] -= ur;
                            im[dest] -= ui;
                        }
                    }
                }
            }
        }
        let mut off = Vec::new();
        for i in 0..n {
            for j in (i + kd + 1)..n {
                let (av, bv) = (a[(i, j)], b[(i, j)]);
                if av == 0.0 && bv == 0.0 {
                    continue;
                }
                off.push((i, j, shift * bv - av, height * bv));
            }
        }
        Ok(Self {
            kl,
            kv,
            ld,
            re,
            im,
            piv,
            off,
        })
    }

    pub(super) fn solve(&self, by: ArrayView2<f64>) -> Result<Vec<(f64, f64)>, SaddleError> {
        let (n, m) = by.dim();
        let mut out = vec![(0.0_f64, 0.0_f64); n * m];
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        for k in 0..m {
            for i in 0..n {
                re[i] = by[(i, k)];
                im[i] = 0.0;
            }
            self.solve_into(&mut re, &mut im)?;
            for i in 0..n {
                out[k * n + i] = (re[i], im[i]);
            }
        }
        Ok(out)
    }

    /// Solves `(z B - A) x = by` by two corrections of the banded factor.
    ///
    /// Each correction is `x <- M_band^{-1} (by - E x)`, where `E` is the
    /// off-band part of `z B - A`. The off-band pairs stay in the product,
    /// so the contour solve sees the full pencil. The FEAST certificate is
    /// still the full-pencil residual.
    pub(super) fn solve_corrected(
        &self,
        by: ArrayView2<f64>,
    ) -> Result<Vec<(f64, f64)>, SaddleError> {
        let mut solved = self.solve(by)?;
        if self.off.is_empty() {
            return Ok(solved);
        }
        let (n, m) = by.dim();
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        for _ in 0..2 {
            for k in 0..m {
                for i in 0..n {
                    re[i] = by[(i, k)];
                    im[i] = 0.0;
                }
                for &(i, j, er, ei) in &self.off {
                    let (xr, xi) = solved[k * n + j];
                    let (ur, ui) = cmul(er, ei, xr, xi);
                    re[i] -= ur;
                    im[i] -= ui;
                    let (xr, xi) = solved[k * n + i];
                    let (ur, ui) = cmul(er, ei, xr, xi);
                    re[j] -= ur;
                    im[j] -= ui;
                }
                self.solve_into(&mut re, &mut im)?;
                for i in 0..n {
                    solved[k * n + i] = (re[i], im[i]);
                }
            }
        }
        Ok(solved)
    }

    fn solve_into(&self, re: &mut [f64], im: &mut [f64]) -> Result<(), SaddleError> {
        let n = re.len();
        if self.kl > 0 {
            for j in 0..n.saturating_sub(1) {
                let lm = self.kl.min(n - 1 - j);
                let pivot = self.piv[j];
                if pivot != j {
                    re.swap(j, pivot);
                    im.swap(j, pivot);
                }
                let (pr, pi) = (re[j], im[j]);
                for t in 0..lm {
                    let slot = self.kv + 1 + t + j * self.ld;
                    let (ur, ui) = cmul(self.re[slot], self.im[slot], pr, pi);
                    re[j + 1 + t] -= ur;
                    im[j + 1 + t] -= ui;
                }
            }
        }
        for j in (0..n).rev() {
            let mut acc_re = re[j];
            let mut acc_im = im[j];
            let j1 = (j + self.kv).min(n - 1);
            for col in (j + 1)..=j1 {
                let row = self.kv + j - col;
                let slot = row + col * self.ld;
                let (ur, ui) = cmul(self.re[slot], self.im[slot], re[col], im[col]);
                acc_re -= ur;
                acc_im -= ui;
            }
            let diag = self.kv + j * self.ld;
            let (xr, xi) = cdiv(acc_re, acc_im, self.re[diag], self.im[diag]);
            if !xr.is_finite() || !xi.is_finite() {
                return Err(SaddleError::NonFinite("FEAST complex solve"));
            }
            re[j] = xr;
            im[j] = xi;
        }
        Ok(())
    }
}

fn cmul(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

fn cdiv(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    let den = br * br + bi * bi;
    ((ar * br + ai * bi) / den, (ai * br - ar * bi) / den)
}

/// Lower triangle, diagonal included, of a symmetric band whose factor
/// satisfies `||L^{-1}||_∞ < ||L^{-1}||_2`.
#[cfg(test)]
const INFINITY_NORM_UNDERCUTS_TWO_NORM: &[(usize, usize, u64)] = &[
    (0, 0, 0x3ff0000000000000),
    (1, 0, 0xbfdc79bc48aa88fa),
    (1, 1, 0x3ff32adb136c79fb),
    (2, 0, 0xbfe7921f7275201d),
    (2, 1, 0x3fb4bb3e3743c970),
    (2, 2, 0x3ff9a7b636b1840c),
    (3, 0, 0xbfdc3425ffe7ce7d),
    (3, 1, 0xc000e7b03c2531e4),
    (3, 2, 0x3fdcb2eabcf32763),
    (3, 3, 0x401ae6eb4ebdbe53),
    (4, 1, 0xbfdbb6bd9a1528fb),
    (4, 2, 0xbf4ef17641a82f80),
    (4, 3, 0x3fe99d8b7a16ab2e),
    (4, 4, 0x3ff42aa3bc41deb7),
    (5, 2, 0xbfd19c055adf8be6),
    (5, 3, 0x3f9e1be2db4e901c),
    (5, 4, 0xbfe709bb8103cdeb),
    (5, 5, 0x3ffae74afeacb691),
    (6, 3, 0xbfeb84e98e94de8e),
    (6, 4, 0xbfc6140a6e3f7fc9),
    (6, 5, 0xbfbf4ec05d033178),
    (6, 6, 0x40011b6132dfc64a),
    (7, 4, 0xbfc3d5692e259b49),
    (7, 5, 0xbfe3ebeb5da5149a),
    (7, 6, 0x3fa888433f0c0fd8),
    (7, 7, 0x3ffb8c7e9a8e2e11),
    (8, 5, 0xbff0b554dd445169),
    (8, 6, 0xbfcd0aa752f17a38),
    (8, 7, 0xbfc4b9ce56fa1450),
    (8, 8, 0x40109a3e9a81eec7),
    (9, 6, 0xbfe8ee4fdd603a8a),
    (9, 7, 0xbff52d8ad5c2303e),
    (9, 8, 0x400159af2a5909ef),
    (9, 9, 0x401198881cefb593),
    (10, 7, 0xbfa9d02951ce9177),
    (10, 8, 0xbfd1dae41cf19681),
    (10, 9, 0x3fbe9e5686de9feb),
    (10, 10, 0x3ff20dccb4aabe54),
    (11, 8, 0xbfdde0b8e2bde816),
    (11, 9, 0xbfda39f56a447bf9),
    (11, 10, 0xbf979d55f6aea170),
    (11, 11, 0x3ffa1e094ee72e4a),
    (12, 9, 0xbff2fb6925d2baf0),
    (12, 10, 0xbfd16efda4507a5a),
    (12, 11, 0xbfd082d30e43b6d0),
    (12, 12, 0x400d769312a9a9a1),
    (13, 10, 0xbfdf898b321eb88d),
    (13, 11, 0xbff091cd47a016e5),
    (13, 12, 0x3ff29874479b033e),
    (13, 13, 0x40051df418fe53fe),
    (14, 11, 0xbfe8e3b55a23bdd3),
    (14, 12, 0x3fe5f8d81aef5ef1),
    (14, 13, 0x3fe92919c1005af1),
    (14, 14, 0x3ffa53bfdd8ee808),
    (15, 12, 0xbfec131104c70b4f),
    (15, 13, 0x3fc982200387fabb),
    (15, 14, 0xbfe05ba75bd63202),
    (15, 15, 0x40016494867978b4),
    (16, 13, 0xbfe1ce724028a0cd),
    (16, 14, 0x3fa041b80a255eef),
    (16, 15, 0x3f9fa3a9e5c73d58),
    (16, 16, 0x3ff4ff2f08ff8c69),
    (17, 14, 0xbfd5b5bfe098a971),
    (17, 15, 0x3fc3c37e280c0e0a),
    (17, 16, 0xbfc82b76f8366d64),
    (17, 17, 0x3ff295641e5dcc82),
    (18, 15, 0xbff389847c7a8d7f),
    (18, 16, 0xbfd2288b6f0b9f98),
    (18, 17, 0x3fa88aa67749a1f6),
    (18, 18, 0x4004b66d932ed032),
    (19, 16, 0xbfd1b45831b05d0f),
    (19, 17, 0xbfe2dee30b7fccdb),
    (19, 18, 0x3fb9339924855f92),
    (19, 19, 0x3ff7f27ed2494af4),
    (20, 17, 0xbfef30c8b8a67830),
    (20, 18, 0xbfd6f8a4d5e13685),
    (20, 19, 0x3fd9b8c3fa110ec4),
    (20, 20, 0x4001ad60f6706568),
    (21, 18, 0xbfff0ab08104115e),
    (21, 19, 0x3f89704edbfb8d18),
    (21, 20, 0x3feb9dad16b309fe),
    (21, 21, 0x4013139ba3aed1f2),
    (22, 19, 0xbf875fd1b85a3d8b),
    (22, 20, 0xbfa5e994f561ae45),
    (22, 21, 0xbfeba48b2307d8b5),
    (22, 22, 0x3ffc051277370e19),
    (23, 20, 0xbfe39bf95747cd37),
    (23, 21, 0xbfcc320463506ab0),
    (23, 22, 0x3fc1f2042db7f22d),
    (23, 23, 0x3ff6fd7d7c651682),
    (24, 21, 0xbfd3e4e1dc8e9780),
    (24, 22, 0xbfc44917a9dbabe2),
    (24, 23, 0xbfd613edda2991f5),
    (24, 24, 0x3ff7c6e96b3bbfe6),
    (25, 22, 0xbfe66f5998db8776),
    (25, 23, 0xbf8a214519dd10b8),
    (25, 24, 0x3fbe32b5c16ba9c2),
    (25, 25, 0x3ff8b290b6cf8712),
    (26, 23, 0xbfee2f10bdec3768),
    (26, 24, 0xbfd0a488eef6203f),
    (26, 25, 0xbfdd95400cdc12f6),
    (26, 26, 0x4006a00c93254901),
    (27, 24, 0xbfe73b5a22edf727),
    (27, 25, 0x3fb76de107ba3c8b),
    (27, 26, 0x3fc9f848611b7942),
    (27, 27, 0x3ffa5df0fe64f362),
    (28, 25, 0xbfe82a9625e994c7),
    (28, 26, 0xbfd6556fca7b0c8e),
    (28, 27, 0x3fbd4847a041182c),
    (28, 28, 0x4002f2747fac8a2e),
    (29, 26, 0xbfccd3626502be21),
    (29, 27, 0xbfa3d6897e2dba88),
    (29, 28, 0xbff0256edf1c0a3b),
    (29, 29, 0x40049e43f70bc611),
    (30, 27, 0xbfe26bd58cee3f0d),
    (30, 28, 0xbfd0cd1d7c90195c),
    (30, 29, 0x3fdae7f8677c3cb0),
    (30, 30, 0x3ff8126ec02ff6a2),
    (31, 28, 0xbfedc837eb5abfb3),
    (31, 29, 0x3fd3eff151df7e3e),
    (31, 30, 0x3fd7cd8cb5406e59),
    (31, 31, 0x400492d29f282355),
    (32, 29, 0xbf966e8ac393a61c),
    (32, 30, 0xbfdb88814d143196),
    (32, 31, 0xbfe6fa9deb593e56),
    (32, 32, 0x3ffcca4922b9ccaa),
    (33, 30, 0xbfb0fb4790dd492e),
    (33, 31, 0xbfe36fdc4eb6cf9e),
    (33, 32, 0x3fcb15a4e4ed7388),
    (33, 33, 0x3ff786a1e5a42924),
    (34, 31, 0xbfbab8932494ee9c),
    (34, 32, 0xbfe509974ba6e34e),
    (34, 33, 0xbfd881a30ed89b7f),
    (34, 34, 0x400003bd370ae380),
    (35, 32, 0xbfc73a9df1a1b98c),
    (35, 33, 0xbfe1484164bf094e),
    (35, 34, 0x3fd881ea41d068da),
    (35, 35, 0x3ff6855bda35b384),
    (36, 33, 0xbff4a43f2a6d5f13),
    (36, 34, 0xbfc6f9dba3af9114),
    (36, 35, 0x3fe6cf0499247d2b),
    (36, 36, 0x400e4ed26b2eb7d0),
    (37, 34, 0xbfda51c7e28c13d0),
    (37, 35, 0xbfe69ab92b403601),
    (37, 36, 0xbfea7a542d902a79),
    (37, 37, 0x400e0c65f36d0e2e),
    (38, 35, 0xbfbfdf7793a29a62),
    (38, 36, 0xbfe0af6e6abea85d),
    (38, 37, 0x3fd7b9c5ffa57ebe),
    (38, 38, 0x3ff9030475056662),
    (39, 36, 0xbfe99d7509b9b6a1),
    (39, 37, 0x3fe06eb117f8f052),
    (39, 38, 0x3fdddd96f2c3d885),
    (39, 39, 0x4000ceac7161af80),
    (40, 37, 0xbfdc662f0d62c56f),
    (40, 38, 0xbfd8636c674902b2),
    (40, 39, 0xbfe4e8779e736f07),
    (40, 40, 0x400615ac9e7d6999),
    (41, 38, 0xbfec3fa5b82db4b4),
    (41, 39, 0xbfe0a2d19db70917),
    (41, 40, 0x3fe2cc17f329b9e8),
    (41, 41, 0x4007dac8246c9f09),
    (42, 39, 0xbfea096ff7172cc2),
    (42, 40, 0x3fb904a89e32a260),
    (42, 41, 0x3ff240924fbed548),
    (42, 42, 0x40026db04ade1518),
    (43, 40, 0xbfce513b4f3b103a),
    (43, 41, 0xbfe1e9cc3e5e695a),
    (43, 42, 0xbfdf51e3635b8415),
    (43, 43, 0x4001781ccbc3fb94),
    (44, 41, 0xbfe55287115c3180),
    (44, 42, 0xbfdc2c0a3fbee413),
    (44, 43, 0x3fe9f57ad7480305),
    (44, 44, 0x3ffb5b1d74d0bb0c),
    (45, 42, 0xbfc257507be47bcc),
    (45, 43, 0xbfcc2fa8216d6b6e),
    (45, 44, 0xbfa82df07611873a),
    (45, 45, 0x3ff2630c71dd6de8),
    (46, 43, 0xbfec71591859ab23),
    (46, 44, 0xbfcbe2ec020d9c6b),
    (46, 45, 0x3fb2a9485750b0bc),
    (46, 46, 0x3ffefc9a009b593e),
    (47, 44, 0xbfd4e9a93cf8e50c),
    (47, 45, 0xbfc8a87bba26faa6),
    (47, 46, 0x3fbeb865d4f0482e),
    (47, 47, 0x3ff2a565581461c7),
    (48, 45, 0xbfdda8157c5070d8),
    (48, 46, 0xbfbc22b59fe08239),
    (48, 47, 0xbfb1a177108c9380),
    (48, 48, 0x3ff4d90dda749a04),
    (49, 46, 0xbfa29e23429ab87a),
    (49, 47, 0xbfeea265bbba69c0),
    (49, 48, 0xbfb7db587325e5cc),
    (49, 49, 0x3ffffdca6a3c8a94),
    (50, 47, 0xbfc51c14730754d5),
    (50, 48, 0xbfd030616e660bd4),
    (50, 49, 0x3fbe035f5752892e),
    (50, 50, 0x3ff1f55cb34708df),
    (51, 48, 0xbfdde726f533868f),
    (51, 49, 0x3fb5b1373f0cb27c),
    (51, 50, 0xbfd2ca0e3c95881e),
    (51, 51, 0x3ff68337fbff7aee),
    (52, 49, 0xbfe0f2537555583a),
    (52, 50, 0xbfe95514a470ad6c),
    (52, 51, 0xbfc236b6805e5344),
    (52, 52, 0x4002676657d6bcda),
    (53, 50, 0xbfdfbe87a2790c0c),
    (53, 51, 0x3fb19b35a0675410),
    (53, 52, 0xbfb63aa7da18cb90),
    (53, 53, 0x3ff9d4a26cdc149a),
    (54, 51, 0xbfc3840ee9399bef),
    (54, 52, 0xbfb52b808dbfd9fa),
    (54, 53, 0xbfd1459f5d7fc078),
    (54, 54, 0x3ff339dd087d87bf),
    (55, 52, 0xbf969ed4787dc9aa),
    (55, 53, 0xbfdfca76dd7346ef),
    (55, 54, 0xbfc1cdcd7c0f8dc7),
    (55, 55, 0x3ff606a7aa0f68d8),
    (56, 53, 0xbfd552ef6de24185),
    (56, 54, 0xbf99ea474f2d7338),
    (56, 55, 0x3fc440d31d6e7a84),
    (56, 56, 0x3ff23a052cdca094),
    (57, 54, 0xbfe9bb9c6005f172),
    (57, 55, 0xbfa4490c60bd3a00),
    (57, 56, 0xbff60d925565469d),
    (57, 57, 0x401042990394e598),
    (58, 55, 0xbfbb5f353c826ca0),
    (58, 56, 0xbfd695fb91c3a895),
    (58, 57, 0x3fe169cca2bfd220),
    (58, 58, 0x3ff246ca973db4b3),
    (59, 56, 0xbfcd7064b7ba0d8c),
    (59, 57, 0x3fc15fb3d44a82d1),
    (59, 58, 0x3fa53b82241d7b34),
    (59, 59, 0x3ff19f349e90e181),
    (60, 57, 0xbfdd34a3ae9a1bf8),
    (60, 58, 0xbfeb5976ee9df8c2),
    (60, 59, 0xbfd42b0f4e6e99ac),
    (60, 60, 0x400168b7d55971e2),
    (61, 58, 0xbfdb885ef5259049),
    (61, 59, 0xbfe99631be3dec6a),
    (61, 60, 0x3fd33e7508557b95),
    (61, 61, 0x40007afc5ea2b15a),
    (62, 59, 0xbfe016128532075a),
    (62, 60, 0xbfc7299a36fd5436),
    (62, 61, 0xbfc6d12d4a01b320),
    (62, 62, 0x40002be50a2d9058),
    (63, 60, 0xbfe12a84f8a5d14f),
    (63, 61, 0xbfbe067e61d11b1c),
    (63, 62, 0x3fde38e7ad7440b3),
    (63, 63, 0x3ff6aa2018d4b1ec),
];

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn dense_solve(
        re: &[f64],
        im: &[f64],
        n: usize,
        rhs_re: &[f64],
        rhs_im: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut re = re.to_vec();
        let mut im = im.to_vec();
        let mut xr = rhs_re.to_vec();
        let mut xi = rhs_im.to_vec();
        let mut piv = (0..n).collect::<Vec<_>>();
        for k in 0..n {
            let mut piv_row = k;
            let mut best = re[k * n + k].hypot(im[k * n + k]);
            for i in (k + 1)..n {
                let mag = re[i * n + k].hypot(im[i * n + k]);
                if mag > best {
                    best = mag;
                    piv_row = i;
                }
            }
            piv[k] = piv_row;
            if piv_row != k {
                for j in 0..n {
                    re.swap(k * n + j, piv_row * n + j);
                    im.swap(k * n + j, piv_row * n + j);
                }
            }
            xr.swap(k, piv[k]);
            xi.swap(k, piv[k]);
            let (pr, pi) = (re[k * n + k], im[k * n + k]);
            for i in (k + 1)..n {
                let (fr, fi) = cdiv(re[i * n + k], im[i * n + k], pr, pi);
                re[i * n + k] = fr;
                im[i * n + k] = fi;
                for j in (k + 1)..n {
                    let (ur, ui) = cmul(fr, fi, re[k * n + j], im[k * n + j]);
                    re[i * n + j] -= ur;
                    im[i * n + j] -= ui;
                }
                let (ur, ui) = cmul(fr, fi, xr[k], xi[k]);
                xr[i] -= ur;
                xi[i] -= ui;
            }
        }
        for i in (0..n).rev() {
            for j in (i + 1)..n {
                let (ur, ui) = cmul(re[i * n + j], im[i * n + j], xr[j], xi[j]);
                xr[i] -= ur;
                xi[i] -= ui;
            }
            let (next_re, next_im) = cdiv(xr[i], xi[i], re[i * n + i], im[i * n + i]);
            xr[i] = next_re;
            xi[i] = next_im;
        }
        (xr, xi)
    }

    #[test]
    fn a_banded_shift_matches_dense_elimination() {
        let n = 12usize;
        let kd = 2usize;
        let mut a = Array2::zeros((n, n));
        let b = Array2::eye(n);
        for i in 0..n {
            a[(i, i)] = (i as f64) - 4.0;
            if i + 1 < n {
                a[(i, i + 1)] = 0.3;
                a[(i + 1, i)] = 0.3;
            }
            if i + 2 < n {
                a[(i, i + 2)] = -0.1;
                a[(i + 2, i)] = -0.1;
            }
        }
        let (shift, height) = (0.2_f64, 0.5_f64);
        let lu = ComplexBandLu::factor(a.view(), b.view(), shift, height, kd, 1e-14)
            .expect("band factor");
        let mut rhs = Array2::zeros((n, 1));
        for i in 0..n {
            rhs[(i, 0)] = ((i * 3) % 5) as f64 - 2.0;
        }
        let got = lu.solve(rhs.view()).expect("band solve");
        let mut re = vec![0.0; n * n];
        let mut im = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                re[i * n + j] = shift * b[(i, j)] - a[(i, j)];
                im[i * n + j] = height * b[(i, j)];
            }
        }
        let rhs_re: Vec<f64> = (0..n).map(|i| rhs[(i, 0)]).collect();
        let rhs_im = vec![0.0; n];
        let (xr, xi) = dense_solve(&re, &im, n, &rhs_re, &rhs_im);
        for i in 0..n {
            let gap = (got[i].0 - xr[i]).hypot(got[i].1 - xi[i]);
            assert!(gap < 1e-10, "banded solve differs by {gap:e} at row {i}");
        }
    }

    #[test]
    fn a_pivoted_random_band_matches_dense_elimination() {
        let n = 24usize;
        let kd = 5usize;
        let mut state = 0x1234_5678_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = (state >> 33) as f64 / (1u64 << 31) as f64;
            2.0 * unit - 1.0
        };
        let mut a = Array2::zeros((n, n));
        let b = Array2::eye(n);
        for i in 0..n {
            for j in 0..n {
                if i.abs_diff(j) <= kd {
                    a[(i, j)] = next();
                }
            }
        }
        let (shift, height) = (-0.4_f64, 1.25_f64);
        let lu = ComplexBandLu::factor(a.view(), b.view(), shift, height, kd, 1e-14)
            .expect("band factor");
        let mut rhs = Array2::zeros((n, 2));
        for i in 0..n {
            rhs[(i, 0)] = next();
            rhs[(i, 1)] = next();
        }
        let got = lu.solve(rhs.view()).expect("band solve");
        let mut re = vec![0.0; n * n];
        let mut im = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                re[i * n + j] = shift * b[(i, j)] - a[(i, j)];
                im[i * n + j] = height * b[(i, j)];
            }
        }
        for col in 0..2 {
            let rhs_re: Vec<f64> = (0..n).map(|i| rhs[(i, col)]).collect();
            let rhs_im = vec![0.0; n];
            let (xr, xi) = dense_solve(&re, &im, n, &rhs_re, &rhs_im);
            for i in 0..n {
                let gap = (got[col * n + i].0 - xr[i]).hypot(got[col * n + i].1 - xi[i]);
                assert!(
                    gap < 1e-8,
                    "pivoted band differs by {gap:e} at column {col} row {i}"
                );
            }
        }
    }

    #[test]
    fn the_banded_inertia_encloses_the_factor_residual() {
        let n = 96usize;
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = 4.0 + 0.01 * i as f64;
            if i + 1 < n {
                a[(i, i + 1)] = -0.2;
                a[(i + 1, i)] = -0.2;
            }
        }
        a[(0, n - 1)] = 1.0e-13;
        a[(n - 1, 0)] = 1.0e-13;
        USED_ENCLOSURE.with(|slot| slot.set(None));
        RECORDED_RESIDUAL.with(|slot| *slot.borrow_mut() = None);
        let (negative, zero, positive, gap) =
            banded_certified_inertia(a.view(), 0.0).expect("banded inertia");
        let (term_abs, diff_abs, kd, w) = RECORDED_RESIDUAL
            .with(|slot| slot.borrow_mut().take())
            .expect("the banded inertia skipped the enclosed factor residual");
        let factor = band_factor_residual(a.view(), 0.0, &term_abs, &diff_abs, n, kd, w)
            .expect("the banded inertia skipped the enclosed factor residual");
        let (e_norm, used_factor, used_perturb) = USED_ENCLOSURE
            .with(|slot| slot.get())
            .expect("the banded inertia skipped the enclosed factor residual");
        let expected = Interval::point(e_norm)
            .add_interval(Interval::point(factor))
            .hi;
        assert!(
            used_factor.to_bits() == factor.to_bits()
                && used_perturb.to_bits() == expected.to_bits(),
            "the banded inertia skipped the enclosed factor residual"
        );
        assert_eq!((negative, zero, positive), (0, 0, n));
        assert!(gap > 0.0, "the enclosed band residual cleared no gap");
    }

    #[test]
    fn the_factor_residual_counts_off_diagonal_products() {
        let n = 96usize;
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            a[(i, i)] = 4.0 + 0.01 * i as f64;
            if i + 1 < n {
                a[(i, i + 1)] = -0.2;
                a[(i + 1, i)] = -0.2;
            }
        }
        OFF_DIAG_RESIDUAL.with(|count| count.set(0));
        RECORDED_RESIDUAL.with(|slot| *slot.borrow_mut() = None);
        let certified = banded_certified_inertia(a.view(), 0.0).expect("banded inertia");
        let off = OFF_DIAG_RESIDUAL.with(|count| count.get());
        assert!(
            off >= 1,
            "the banded factor residual ignored the off-diagonal products"
        );
        let (term_abs, diff_abs, kd, w) = RECORDED_RESIDUAL
            .with(|slot| slot.borrow_mut().take())
            .expect("the banded factor residual recorded no products");
        let mut recorded = 0usize;
        for i in 1..n {
            for j in i.saturating_sub(kd)..i {
                let slot = i * w + (i - j);
                if term_abs[slot] > 0.0 {
                    recorded += 1;
                }
                assert!(
                    diff_abs[slot].is_finite(),
                    "the banded factor residual recorded a non-finite off-diagonal gap"
                );
            }
        }
        assert!(
            recorded >= 1,
            "the banded factor residual ignored the off-diagonal products"
        );
        let zero = Array2::<f64>::zeros((n, n));
        let term_zero = vec![0.0_f64; n * w];
        let mut diff_one = vec![0.0_f64; n * w];
        diff_one[w + 1] = 1.0;
        let norm = band_factor_residual(zero.view(), 0.0, &term_zero, &diff_one, n, kd, w)
            .expect("factor residual");
        assert!(
            norm >= std::f64::consts::SQRT_2,
            "the banded factor residual ignored the off-diagonal products, norm {norm:e}"
        );
        let mut term_one = vec![0.0_f64; n * w];
        term_one[w + 1] = 1.0;
        let quiet = band_factor_residual(zero.view(), 0.0, &term_zero, &term_zero, n, kd, w)
            .expect("factor residual");
        let counted = band_factor_residual(zero.view(), 0.0, &term_one, &term_zero, n, kd, w)
            .expect("factor residual");
        assert!(
            counted > quiet,
            "the banded factor residual ignored the off-diagonal products, norm {counted:e}"
        );
        assert!(
            certified.3 > 0.0,
            "the off-diagonal residual cleared no gap"
        );
    }

    /// Equal-magnitude pivots of a negative product whose factor inverse has
    /// a 2-norm above its one-norm. The published gap must stay at or below
    /// the distance from zero to the spectrum.
    #[test]
    fn the_pivot_gap_stays_inside_the_spectral_norm() {
        let n = 64usize;
        let width = 3usize;
        let mut state = 34_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = (state >> 33) as f64 / (1u64 << 31) as f64;
            2.0 * unit - 1.0
        };
        let mut ell = vec![0.0_f64; n * n];
        for i in 0..n {
            ell[i * n + i] = 1.0;
            for lag in 1..=width {
                if i >= lag {
                    ell[i * n + (i - lag)] = 1.2 * next();
                }
            }
        }
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += ell[i * n + k] * ell[j * n + k];
                }
                a[(i, j)] = -0.35 * dot;
            }
        }
        let certified = banded_certified_inertia(a.view(), 0.0).expect("banded inertia");
        let values = super::super::exact_eigvalsh(a.view()).expect("eigenvalues");
        let spectrum = values
            .iter()
            .fold(f64::INFINITY, |gap, value| gap.min(value.abs()));
        assert!(
            certified.3 <= spectrum,
            "the banded pivot gap exceeded the spectral norm, gap {:e} spectrum {spectrum:e}",
            certified.3
        );
        assert_eq!(
            certified.0,
            values.iter().filter(|value| **value < 0.0).count(),
            "the banded pivot signs left the spectrum"
        );
    }

    /// Negative subdiagonal band of order 64 whose factored inverse has
    /// `||L^{-1}||_∞ < ||L^{-1}||_2`. Dividing the smallest pivot by the
    /// squared infinity norm publishes a gap above the true distance to zero.
    #[test]
    fn the_banded_pivot_gap_stays_below_the_eigenvalue_distance() {
        let n = 64usize;
        let mut a = Array2::<f64>::zeros((n, n));
        for (i, j, bits) in INFINITY_NORM_UNDERCUTS_TWO_NORM {
            let value = f64::from_bits(*bits);
            a[(*i, *j)] = value;
            a[(*j, *i)] = value;
        }
        let sigma = super::super::exact_eigvalsh(a.view())
            .expect("eigenvalues of the band")
            .iter()
            .copied()
            .map(f64::abs)
            .fold(f64::INFINITY, f64::min);
        let (_, _, _, gap) = banded_certified_inertia(a.view(), 0.0)
            .expect("the banded inertia refused the negative band");
        assert!(
            gap <= sigma * (1.0 + 1.0e-6),
            "the banded inertia certified a pivot gap {gap:e} above the eigenvalue distance {sigma:e}"
        );
    }

    #[test]
    fn a_panel_inverse_norm_matches_the_scalar_columns() {
        let n = 48usize;
        let kd = 6usize;
        let w = kd + 1;
        let mut lower = vec![0.0_f64; n * w];
        for i in 0..n {
            for t in 1..w.min(i + 1) {
                lower[i * w + t] = 0.02 * ((i + 3 * t) % 7) as f64 - 0.05;
            }
        }
        let scalar = super::inverse_one_norm_scalar(&lower, n, kd, w);
        let panel = super::inverse_one_norm_computed(&lower, n, kd, w);
        let gap = (panel - scalar).abs() / scalar;
        assert!(
            gap < 1e-9,
            "the panel inverse norm left the scalar columns, gap {gap:e}"
        );
        let upper = super::inverse_one_norm_upper(&lower, n, kd, w);
        assert!(
            upper + f64::EPSILON >= scalar,
            "the inverse-norm enclosure undercut the computed columns"
        );
    }

    #[test]
    fn a_proved_square_root_is_not_stepped() {
        let root = sqrt_up(4.0);
        assert_eq!(
            root.to_bits(),
            2.0_f64.to_bits(),
            "a proved square root was stepped outward, got {root:e}"
        );
    }

    #[test]
    fn an_unproved_square_root_steps_outward() {
        let mut value = 2.0_f64;
        let mut low = None;
        for _ in 0..10_000 {
            let rounded = value.sqrt();
            if rounded.is_finite() && Interval::point(rounded).square().lo < value {
                low = Some(value);
                break;
            }
            value = value.next_up();
        }
        let value = low.expect("a rounded root on the low side");
        let root = sqrt_up(value);
        assert_eq!(
            root.to_bits(),
            value.sqrt().next_up().to_bits(),
            "an unproved square root stayed on the low side, got {root:e}"
        );
    }

    /// The comparison bound on `L |D|^{1/2}` stays above the spectral norm of
    /// the explicit inverse.
    #[test]
    fn the_weighted_comparison_covers_the_factor_inverse() {
        let n = 12usize;
        let kd = 3usize;
        let w = kd + 1;
        let mut lower = vec![0.0_f64; n * w];
        let mut diag = vec![0.0_f64; n];
        for i in 0..n {
            diag[i] = if i == 3 {
                -2.0e-4
            } else {
                1.0 + 0.05 * i as f64
            };
            for lag in 1..=kd.min(i) {
                lower[i * w + lag] = 0.2 * ((i + 2 * lag) % 5) as f64 - 0.35;
            }
        }
        let root: Vec<f64> = diag.iter().map(|value| value.abs().sqrt()).collect();
        let mut inv = vec![0.0_f64; n * n];
        for j in 0..n {
            let mut y = vec![0.0_f64; n];
            for i in j..n {
                let mut acc = if i == j { 1.0 } else { 0.0 };
                for k in i.saturating_sub(kd).max(j)..i {
                    let ell = if i == k { 1.0 } else { lower[i * w + (i - k)] };
                    acc -= ell * root[k] * y[k];
                }
                y[i] = acc / root[i];
            }
            for (i, value) in y.iter().enumerate().skip(j) {
                inv[i * n + j] = *value;
            }
        }
        let mut gram = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += inv[k * n + i] * inv[k * n + j];
                }
                gram[(i, j)] = dot;
                gram[(j, i)] = dot;
            }
        }
        let values = super::super::exact_eigvalsh(gram.view()).expect("gram eigenvalues");
        let spectral = values.iter().copied().fold(0.0_f64, f64::max).sqrt();
        let (root_up, scale_up) = super::weighted_pivot_scales(&diag).expect("pivot scales");
        let ones = vec![1.0_f64; n];
        let rows = super::comparison_forward(&lower, &root_up, &scale_up, n, kd, w, &ones)
            .expect("comparison rows");
        let cols = super::comparison_backward(&lower, &scale_up, n, kd, w, &ones)
            .expect("comparison columns");
        let inf = rows.iter().copied().fold(0.0_f64, f64::max);
        let one = cols.iter().copied().fold(0.0_f64, f64::max);
        let mut bound = sqrt_up(Interval::point(one).mul_interval(Interval::point(inf)).hi);
        if let Some(collatz) =
            super::collatz_comparison_two_norm(&lower, &root_up, &scale_up, n, kd, w)
        {
            bound = bound.min(collatz);
        }
        assert!(
            bound + 1.0e-8 >= spectral,
            "the weighted comparison undercut the factor inverse, bound {bound:e} spectrum {spectral:e}"
        );
    }

    /// A truncated pivot-weighted inverse of a slowly decaying band stays
    /// above the spectral norm of the explicit weighted inverse.
    #[test]
    fn the_truncated_weighted_inverse_keeps_the_tail() {
        let n = 16usize;
        let kd = 2usize;
        let w = kd + 1;
        let mut lower = vec![0.0_f64; n * w];
        let mut scale = vec![0.0_f64; n];
        for i in 0..n {
            let pivot = if i == 4 {
                -3.0e-3
            } else {
                1.0 + 0.02 * i as f64
            };
            scale[i] = 1.0 / pivot.abs().sqrt();
            if i >= 1 {
                lower[i * w + 1] = -0.85;
            }
            if i >= 2 {
                lower[i * w + 2] = 0.05;
            }
        }
        let mut weighted = vec![0.0_f64; n * n];
        for j in 0..n {
            let mut y = vec![0.0_f64; n];
            y[j] = 1.0;
            for i in (j + 1)..n {
                let mut acc = 0.0_f64;
                for k in i.saturating_sub(kd).max(j)..i {
                    acc += lower[i * w + (i - k)] * y[k];
                }
                y[i] = -acc;
            }
            for (i, value) in y.iter().enumerate().skip(j) {
                weighted[i * n + j] = scale[i] * value;
            }
        }
        let mut gram = Array2::<f64>::zeros((n, n));
        for a in 0..n {
            for b in 0..=a {
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += weighted[k * n + a] * weighted[k * n + b];
                }
                gram[(a, b)] = dot;
                gram[(b, a)] = dot;
            }
        }
        let values = super::super::exact_eigvalsh(gram.view()).expect("gram eigenvalues");
        let spectral = values.iter().copied().fold(0.0_f64, f64::max).sqrt();
        let bound = super::truncated_inverse_two_norm(&lower, n, kd, w, 1, Some(&scale))
            .expect("the truncated pivot-weighted inverse refused a contractive band");
        assert!(
            bound + 1.0e-8 >= spectral,
            "the truncated pivot-weighted inverse dropped the truncation tail, bound {bound:e} spectrum {spectral:e}"
        );
        // A wider window crosses several eight-column panels, including the
        // blocked interior rows.
        let n = 40usize;
        let kd = 5usize;
        let w = kd + 1;
        let mut lower = vec![0.0_f64; n * w];
        let mut scale = vec![0.0_f64; n];
        for i in 0..n {
            scale[i] = 1.0 / (1.0 + 0.03 * i as f64).sqrt();
            for lag in 1..=kd.min(i) {
                lower[i * w + lag] = 0.15 * ((i + 2 * lag) % 5) as f64 - 0.28;
            }
        }
        let mut weighted = vec![0.0_f64; n * n];
        for j in 0..n {
            let mut y = vec![0.0_f64; n];
            y[j] = 1.0;
            for i in (j + 1)..n {
                let mut acc = 0.0_f64;
                for k in i.saturating_sub(kd).max(j)..i {
                    acc += lower[i * w + (i - k)] * y[k];
                }
                y[i] = -acc;
            }
            for (i, value) in y.iter().enumerate().skip(j) {
                weighted[i * n + j] = scale[i] * value;
            }
        }
        let mut gram = Array2::<f64>::zeros((n, n));
        for a in 0..n {
            for b in 0..=a {
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += weighted[k * n + a] * weighted[k * n + b];
                }
                gram[(a, b)] = dot;
                gram[(b, a)] = dot;
            }
        }
        let values = super::super::exact_eigvalsh(gram.view()).expect("gram eigenvalues");
        let spectral = values.iter().copied().fold(0.0_f64, f64::max).sqrt();
        let bound = super::truncated_inverse_two_norm(&lower, n, kd, w, 12, Some(&scale))
            .expect("the truncated pivot-weighted inverse refused a contractive band");
        assert!(
            bound + 1.0e-8 >= spectral,
            "the truncated pivot-weighted inverse dropped the truncation tail, bound {bound:e} spectrum {spectral:e}"
        );
        // Width 8 is one eight-column panel, so this call takes the panel
        // tail. The kept window of this bidiagonal lies below the spectrum,
        // and an empty panel tail fails the assertion.
        let n = 32usize;
        let kd = 1usize;
        let w = kd + 1;
        let mut lower = vec![0.0_f64; n * w];
        let scale = vec![1.0_f64; n];
        for i in 1..n {
            lower[i * w + 1] = -0.85;
        }
        let mut weighted = vec![0.0_f64; n * n];
        for j in 0..n {
            let mut y = vec![0.0_f64; n];
            y[j] = 1.0;
            for i in (j + 1)..n {
                let mut acc = 0.0_f64;
                for k in i.saturating_sub(kd).max(j)..i {
                    acc += lower[i * w + (i - k)] * y[k];
                }
                y[i] = -acc;
            }
            for (i, value) in y.iter().enumerate().skip(j) {
                weighted[i * n + j] = scale[i] * value;
            }
        }
        let mut gram = Array2::<f64>::zeros((n, n));
        for a in 0..n {
            for b in 0..=a {
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += weighted[k * n + a] * weighted[k * n + b];
                }
                gram[(a, b)] = dot;
                gram[(b, a)] = dot;
            }
        }
        let values = super::super::exact_eigvalsh(gram.view()).expect("gram eigenvalues");
        let spectral = values.iter().copied().fold(0.0_f64, f64::max).sqrt();
        let bound = super::truncated_inverse_two_norm(&lower, n, kd, w, 8, Some(&scale))
            .expect("the truncated pivot-weighted inverse refused a contractive band");
        assert!(
            bound + 1.0e-8 >= spectral,
            "the truncated pivot-weighted inverse dropped the truncation tail, bound {bound:e} spectrum {spectral:e}"
        );
        // The same width-8 panel through the scalar kernels, which an
        // AVX-512 machine otherwise skips.
        struct ScalarPanel;
        impl Drop for ScalarPanel {
            fn drop(&mut self) {
                super::FORCE_SCALAR_PANEL.with(|forced| forced.set(false));
            }
        }
        super::FORCE_SCALAR_PANEL.with(|forced| forced.set(true));
        let _scalar = ScalarPanel;
        let scalar = super::truncated_inverse_two_norm(&lower, n, kd, w, 8, Some(&scale))
            .expect("the truncated pivot-weighted inverse refused a contractive band");
        assert!(
            scalar + 1.0e-8 >= spectral,
            "the truncated pivot-weighted inverse dropped the truncation tail, bound {scalar:e} spectrum {spectral:e}"
        );
    }

    /// An isolated small pivot beside a long coupled chain of unit pivots.
    /// Charging the smallest pivot against the whole inverse of `L` refuses
    /// this band, although the spectrum stays away from zero.
    #[test]
    fn the_banded_inertia_keeps_an_isolated_small_pivot() {
        let n = 64usize;
        let mut ell = vec![0.0_f64; n * n];
        let mut diag = vec![1.0_f64; n];
        diag[0] = 1.0e-12;
        for i in 0..n {
            ell[i * n + i] = 1.0;
            if i >= 2 {
                ell[i * n + (i - 1)] = -1.0;
            }
        }
        let mut a = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0_f64;
                for k in 0..n {
                    dot += ell[i * n + k] * diag[k] * ell[j * n + k];
                }
                a[(i, j)] = dot;
            }
        }
        let certified = banded_certified_inertia(a.view(), 0.0)
            .expect("the banded inertia refused the isolated small pivot");
        let values = super::super::exact_eigvalsh(a.view()).expect("eigenvalues");
        let spectrum = values
            .iter()
            .fold(f64::INFINITY, |gap, value| gap.min(value.abs()));
        assert!(
            certified.3 <= spectrum,
            "the isolated-pivot gap exceeded the spectral norm, gap {:e} spectrum {spectrum:e}",
            certified.3
        );
        assert_eq!(
            certified.0, 0,
            "the isolated-pivot band changed its inertia"
        );
    }

    #[test]
    fn the_band_cut_follows_the_matrix_scale() {
        let n = 4usize;
        let mut a = Array2::zeros((n, n));
        let mut b = Array2::eye(n);
        b *= 1.0e-3;
        for i in 0..n {
            a[(i, i)] = 1.0e-3;
        }
        a[(0, n - 1)] = 1.0e-14;
        a[(n - 1, 0)] = 1.0e-14;
        let split = split_band(a.view(), b.view()).expect("split");
        assert_eq!(
            split.kd,
            n - 1,
            "the band cut ignored the matrix scale, kd {}",
            split.kd
        );
        assert!(split.a_norm.is_finite());
    }
}
