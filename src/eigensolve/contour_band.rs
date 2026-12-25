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
/// when the band is not cheaper or the off-band remainder does not clear
/// the pivot gap. The dense factor is then the caller’s fallback.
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
    if !perturb.is_finite() {
        return None;
    }
    let cheap = unit_lower_inverse_inf_bound(&lower, n, kd, w);
    let inv = if certified_gap(min_abs, cheap, perturb).is_some() {
        cheap
    } else {
        inverse_one_norm_upper(&lower, n, kd, w)
    };
    let gap = certified_gap(min_abs, inv, perturb)?;
    #[cfg(test)]
    BANDED_CERTIFIED.with(|count| count.set(count.get() + 1));
    Some((negative, 0, positive, gap))
}

/// Absolute products, rounded gaps, band distance, and row stride.
#[cfg(test)]
type RecordedResidual = (Vec<f64>, Vec<f64>, usize, usize);

thread_local! {
    pub(super) static BANDED_CERTIFIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static BANDED_RESIDUALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static OFF_DIAG_RESIDUAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(test)]
    pub(super) static RECORDED_RESIDUAL: std::cell::RefCell<Option<RecordedResidual>> =
        const { std::cell::RefCell::new(None) };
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

/// Upward enclosure of `||L^{-1}||_∞`.
///
/// `R_i ≤ 1 + Σ |L_ik| R_k` over the band below the unit diagonal. Each
/// product and sum is stepped outward, so the returned value is at least
/// the exact infinity norm and therefore at least `||L^{-1}||_2`.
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
                let mag = re[slot].hypot(im[slot]);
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
        BANDED_RESIDUALS.with(|count| count.set(0));
        let (negative, zero, positive, gap) =
            banded_certified_inertia(a.view(), 0.0).expect("banded inertia");
        let used = BANDED_RESIDUALS.with(|count| count.get());
        assert!(
            used >= 1,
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
        assert!(
            certified.3 > 0.0,
            "the off-diagonal residual cleared no gap"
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
