//! Banded factorization of one FEAST contour shift.
//!
//! Entries farther than the `1e-12` band stay in the remainder `E`.
//! The factored matrix is the band. `E` is enclosed and is not dropped.

use ndarray::ArrayView2;

use crate::error::SaddleError;
use rgsafemath_core::Interval;

/// Magnitudes at most this large may sit outside the factored band.
pub(super) const BAND_ENTRY: f64 = 1e-12;

/// Off-band pieces of `A` and `B`.
pub(super) struct BandSplit {
    /// Largest `|i - j|` of an entry above [`BAND_ENTRY`].
    pub kd: usize,
    /// Upper bound on the Frobenius norm of the off-band part of `A`.
    pub a_norm: f64,
    /// Upper bound on the Frobenius norm of the off-band part of `B`.
    pub b_norm: f64,
}

pub(super) fn split_band(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Result<BandSplit, SaddleError> {
    let n = a.nrows();
    let mut kd = 0usize;
    for i in 0..n {
        for j in 0..n {
            let (av, bv) = (a[(i, j)], b[(i, j)]);
            if !av.is_finite() || !bv.is_finite() {
                return Err(SaddleError::NonFinite("FEAST complex shift"));
            }
            let dist = i.abs_diff(j);
            if dist > kd && (av.abs() > BAND_ENTRY || bv.abs() > BAND_ENTRY) {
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
        a_norm: sqrt_hi(a_sum.hi),
        b_norm: sqrt_hi(b_sum.hi),
    })
}

/// Upper bound on `||E_A - value E_B||_F`.
pub(super) fn pencil_off_band(value: f64, split: &BandSplit) -> f64 {
    Interval::point(split.a_norm)
        .add_interval(Interval::point(value.abs()).mul_interval(Interval::point(split.b_norm)))
        .hi
}

/// Upper bound on the Frobenius norm of entries of a row-major matrix outside
/// its `1e-12` band. Those entries are the remainder `E`.
pub(super) fn flat_off_band(matrix: &[f64], n: usize) -> f64 {
    if n == 0 || matrix.len() != n * n {
        return 0.0;
    }
    let mut kd = 0usize;
    for i in 0..n {
        for j in 0..n {
            let dist = i.abs_diff(j);
            if dist > kd && matrix[i * n + j].abs() > BAND_ENTRY {
                kd = dist;
            }
        }
    }
    let mut sum = Interval::point(0.0);
    for i in 0..n {
        for j in 0..n {
            if i.abs_diff(j) <= kd {
                continue;
            }
            sum = sum.add_interval(Interval::point(matrix[i * n + j]).square());
        }
    }
    sqrt_hi(sum.hi)
}

/// Upper bound on `||(shift + i height) E_B - E_A||_F`.
pub(super) fn contour_remainder(shift: f64, height: f64, split: &BandSplit) -> f64 {
    let z2 = Interval::point(shift)
        .square()
        .add_interval(Interval::point(height).square());
    let z = sqrt_hi(z2.hi);
    Interval::point(z)
        .mul_interval(Interval::point(split.b_norm))
        .add_interval(Interval::point(split.a_norm))
        .hi
}

fn sqrt_hi(value: f64) -> f64 {
    if !(value > 0.0) {
        0.0
    } else {
        value.sqrt().next_up()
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

/// Partial-pivoting LU of a complex band.
pub(super) struct ComplexBandLu {
    kl: usize,
    /// Band row of the diagonal inside each column.
    kv: usize,
    ld: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    piv: Vec<usize>,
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
        Ok(Self {
            kl,
            kv,
            ld,
            re,
            im,
            piv,
        })
    }

    pub(super) fn solve(&self, by: ArrayView2<f64>) -> Result<Vec<(f64, f64)>, SaddleError> {
        let (n, m) = by.dim();
        let mut out = vec![(0.0_f64, 0.0_f64); n * m];
        for k in 0..m {
            let mut re = vec![0.0; n];
            let mut im = vec![0.0; n];
            for i in 0..n {
                re[i] = by[(i, k)];
            }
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
                out[k * n + j] = (xr, xi);
            }
        }
        Ok(out)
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
}
