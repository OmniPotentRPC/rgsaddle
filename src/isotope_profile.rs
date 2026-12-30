//! Certified classical Vineyard isotope-prefactor profiles via a rank-one SPD
//! lift, a single generalized negative mode Temple bound, and cached rank-3
//! Woodbury mass updates.
//!
//! For symmetric non-anchor principal minors `K_min` and `K_sad` and a common
//! full-column-rank anchored translation basis `L` (`H = L K L^T`), the
//! mass-weighted nonzero eigenvalues satisfy
//! `prod lambda'_i = det(K) det(L^T M^{-1} L)`. Because the translation Gram
//! factor `det(L^T M^{-1} L)` cancels between the minimum and the saddle at
//! identical atomic masses, the classical Vineyard prefactor squared
//! (normalized by `angular_scale_rad_s / (2 pi)`) satisfies
//!
//! `nu_norm^2 = mu * det(K_min) / |det(K_sad)|`,
//!
//! where `-mu < 0` is the sole negative generalized eigenvalue of
//! `H_sad x = lambda M x`. An isotope prefactor ratio `nu(M) / nu(M_0)` depends
//! only on `sqrt(mu(M) / mu(M_0))`, requiring no stable-mode eigensolve per
//! isotope substitution.
//!
//! Every acceptance decision rests on outward directed-rounding certificates
//! over the exact represented factor model `H = L K L^T` and represented
//! masses:
//!
//! 1. [`certify_lifted_logdet`] certifies `K_min` SPD (`alpha = 0`) and
//!    `K_sad` index-1 (`alpha > 0`) via a proposed Cholesky inverse `B` of
//!    `A = K + alpha u u^T`, outward congruence `C = B^T A B`, and the
//!    exact rank-one determinant lemma `det K = det A * (1 - alpha u^T A^{-1} u)`.
//! 2. [`anchored_action_bound`] and [`certify_negative_mode_from_action`]
//!    enclose `mu = -lambda_-` via Temple's inequality with separator `0`
//!    independently of how the trial vector `x` was proposed.
//! 3. [`CertifiedIsotopeProfile`] caches the certified determinants, baseline
//!    action `(H_sad x_0, err_0)`, and shifted inverse `(H_sad + t M_0)^{-1}`
//!    to evaluate single-atom mass substitutions with cached `O(n)` spectator
//!    screening, 3x3 Woodbury inverse iteration, and dense fallback certified
//!    by the same original-model enclosure.

use std::f64::consts::{LN_2, PI};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::eigensolve::exact_eigh;
use crate::error::SaddleError;
use crate::strain_rate::{angular_scale_rad_s, mass_weight_hessian};

/// Smallest positive IEEE 754 binary64 subnormal (`2^-1074`).
const MIN_SUBNORMAL: f64 = f64::from_bits(1);

/// Half unit roundoff (`2^-53`) for IEEE 754 binary64.
const HALF_EPS: f64 = 0.5 * f64::EPSILON;

/// Verify that IEEE gradual underflow is active (not FTZ/DAZ).
fn check_gradual_underflow() -> Result<(), SaddleError> {
    let half_min = std::hint::black_box(f64::MIN_POSITIVE) * 0.5;
    if half_min == 0.0 {
        return Err(SaddleError::Invalid(
            "IEEE gradual underflow is disabled (FTZ/DAZ active)".into(),
        ));
    }
    Ok(())
}

use rgsafemath_core::outward::{add_up, div_up, mul_up, sub_down};

/// Outward lower bound on `max(0, a - b)` for finite `a, b`.
#[inline]
fn sub_down_pos(a: f64, b: f64) -> f64 {
    if a <= b { 0.0 } else { sub_down(a, b).max(0.0) }
}

/// Higham outward `gamma_m = m u / (1 - m u)`.
fn gamma_up(m: usize) -> Result<f64, SaddleError> {
    let x = mul_up(m as f64, HALF_EPS);
    let den = sub_down_pos(1.0, x);
    if den.is_nan() || den <= 0.0 {
        return Err(SaddleError::Invalid(
            "matrix dimension exceeds binary64 gamma bound".into(),
        ));
    }
    let g = div_up(x, den);
    if !g.is_finite() || g >= 1.0 {
        return Err(SaddleError::Invalid(
            "matrix dimension exceeds binary64 gamma bound".into(),
        ));
    }
    Ok(g)
}

/// Exact IEEE 754 decomposition `x = f * 2^e` with `0.5 <= f < 1.0` for finite `x > 0`.
fn frexp_pos(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        let scaled = x * f64::from_bits((1023 + 54) << 52);
        let sbits = scaled.to_bits();
        let sexp = ((sbits >> 52) & 0x7ff) as i32 - 1022 - 54;
        let mant = f64::from_bits((sbits & 0x000f_ffff_ffff_ffff) | (1022_u64 << 52));
        (mant, sexp)
    } else {
        let exp = exp_bits - 1022;
        let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1022_u64 << 52));
        (mant, exp)
    }
}

/// Outward binary64 enclosure `[lo, hi]` of `ln(x)` for finite `x > 0`.
///
/// Decomposes `x = f * 2^e` with `f in [0.5, 1)` and evaluates
/// `-ln(f) = 2 atanh((1 - f) / (1 + f))` by a 24-term positive series plus a
/// geometric tail.
fn log_interval_pos(x: f64) -> Result<(f64, f64), SaddleError> {
    if !(x > 0.0 && x.is_finite()) {
        return Err(SaddleError::NonFinite("log_interval_pos"));
    }
    let (f, e) = frexp_pos(x);
    let t_lo = if f >= 1.0 {
        0.0
    } else {
        let num = (1.0 - f).next_down().max(0.0);
        let den = (1.0 + f).next_up();
        (num / den).next_down().max(0.0)
    };
    let t_hi = if f >= 1.0 {
        0.0
    } else {
        let num = (1.0 - f).next_up();
        let den = (1.0 + f).next_down();
        div_up(num, den)
    };

    let t2_lo = (t_lo * t_lo).next_down().max(0.0);
    let t2_hi = mul_up(t_hi, t_hi);
    let mut p_lo = t_lo;
    let mut p_hi = t_hi;
    let mut s_lo = 0.0_f64;
    let mut s_hi = 0.0_f64;
    let mut j = 1_u32;
    while j <= 47 {
        let jf = f64::from(j);
        let term_lo = if p_lo == 0.0 {
            0.0
        } else {
            (p_lo / jf).next_down().max(0.0)
        };
        s_lo = (s_lo + term_lo).next_down().max(0.0);
        s_hi = add_up(s_hi, div_up(p_hi, jf));
        p_lo = if p_lo == 0.0 || t2_lo == 0.0 {
            0.0
        } else {
            (p_lo * t2_lo).next_down().max(0.0)
        };
        p_hi = mul_up(p_hi, t2_hi);
        j += 2;
    }
    let tail_den = sub_down_pos(1.0, t2_hi);
    if tail_den.is_nan() || tail_den <= 0.0 {
        return Err(SaddleError::NonFinite("log_interval_pos tail"));
    }
    let tail_hi = div_up(div_up(p_hi, 49.0), tail_den);
    let neg_log_f_lo = (2.0 * s_lo).next_down().max(0.0);
    let neg_log_f_hi = mul_up(2.0, add_up(s_hi, tail_hi));

    let ln2_lo = LN_2.next_down();
    let ln2_hi = LN_2.next_up();
    let ef = f64::from(e);
    let (e_lo, e_hi) = if e == 0 {
        (0.0, 0.0)
    } else if e > 0 {
        ((ef * ln2_lo).next_down(), (ef * ln2_hi).next_up())
    } else {
        ((ef * ln2_hi).next_down(), (ef * ln2_lo).next_up())
    };
    let lo = (e_lo - neg_log_f_hi).next_down();
    let hi = (e_hi - neg_log_f_lo).next_up();
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(SaddleError::NonFinite("log_interval_pos result"));
    }
    Ok((lo, hi))
}

/// Outward binary64 enclosure `[lo, hi]` of `exp(x)` via `std::f64::exp` with a
/// conservative 4-ulp safety halo.
fn exp_interval(x_lo: f64, x_hi: f64) -> Result<(f64, f64), SaddleError> {
    let mut lo = x_lo.exp();
    let mut hi = x_hi.exp();
    for _ in 0..4 {
        lo = lo.next_down().max(0.0);
        hi = hi.next_up();
    }
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(SaddleError::NonFinite("exp_interval"));
    }
    Ok((lo, hi))
}

/// Dense row-major `n x n` matrix product `C = A * B`.
fn dense_matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    #[cfg(feature = "faer")]
    {
        let am = faer::Mat::from_fn(n, n, |i, j| a[i * n + j]);
        let bm = faer::Mat::from_fn(n, n, |i, j| b[i * n + j]);
        let mut cm = faer::Mat::<f64>::zeros(n, n);
        faer::linalg::matmul::matmul(&mut cm, faer::Accum::Replace, &am, &bm, 1.0, faer::Par::Seq);
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = cm[(i, j)];
            }
        }
        out
    }
    #[cfg(not(feature = "faer"))]
    {
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            let a_row = i * n;
            let c_row = i * n;
            for k in 0..n {
                let aik = a[a_row + k];
                if aik == 0.0 {
                    continue;
                }
                let b_row = k * n;
                for j in 0..n {
                    out[c_row + j] += aik * b[b_row + j];
                }
            }
        }
        out
    }
}

/// Transpose of a row-major `n x n` matrix.
fn transpose_square(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = a[i * n + j];
        }
    }
    out
}

/// Outward elementwise upper bound on the nonnegative product `A * B`.
fn upper_product(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, SaddleError> {
    let g = gamma_up(2 * n + 8)?;
    let under = mul_up((4 * n + 32) as f64, MIN_SUBNORMAL);
    let den = sub_down_pos(1.0, g);
    if den.is_nan() || den <= 0.0 {
        return Err(SaddleError::Invalid("upper_product denominator".into()));
    }
    let mut c = dense_matmul(a, b, n);
    for entry in &mut c {
        if !entry.is_finite() || *entry < 0.0 {
            return Err(SaddleError::NonFinite("upper_product"));
        }
        *entry = div_up(add_up(*entry, under), den);
    }
    Ok(c)
}

/// Propose the upper-triangular Cholesky inverse `B = R^{-1}` (`R^T R = A`).
///
/// The proposal itself is untrusted: [`certify_lifted_logdet`] independently
/// checks full rank and `||B^T A B - I||_inf < 1`.
fn propose_upper_cholesky_inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let l: Vec<f64> = {
        #[cfg(feature = "faer")]
        {
            let mat = faer::Mat::from_fn(n, n, |i, j| a[i * n + j]);
            let llt = mat.llt(faer::Side::Lower).ok()?;
            let lf = llt.L();
            let mut out = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..=i {
                    out[i * n + j] = lf[(i, j)];
                }
            }
            out
        }
        #[cfg(not(feature = "faer"))]
        {
            let mut out = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = a[i * n + j];
                    for k in 0..j {
                        sum -= out[i * n + k] * out[j * n + k];
                    }
                    if i == j {
                        if !(sum > 0.0 && sum.is_finite()) {
                            return None;
                        }
                        out[i * n + i] = sum.sqrt();
                    } else {
                        let d = out[j * n + j];
                        if !(d > 0.0 && d.is_finite()) {
                            return None;
                        }
                        out[i * n + j] = sum / d;
                    }
                }
            }
            out
        }
    };

    let mut b = vec![0.0_f64; n * n];
    for j in 0..n {
        let diag_j = l[j * n + j];
        if !(diag_j != 0.0 && diag_j.is_finite()) {
            return None;
        }
        b[j * n + j] = 1.0 / diag_j;
        for i in (0..j).rev() {
            let mut acc = 0.0_f64;
            for k in (i + 1)..=j {
                acc += l[k * n + i] * b[k * n + j];
            }
            let diag_i = l[i * n + i];
            let val = -acc / diag_i;
            if !val.is_finite() {
                return None;
            }
            b[i * n + j] = val;
        }
    }
    Some(b)
}

/// Propose the dense symmetric inverse of an SPD matrix `A` via `B B^T`.
fn propose_spd_inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let b = propose_upper_cholesky_inverse(a, n)?;
    let bt = transpose_square(&b, n);
    let mut inv = dense_matmul(&b, &bt, n);
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (inv[i * n + j] + inv[j * n + i]);
            inv[i * n + j] = avg;
            inv[j * n + i] = avg;
        }
    }
    if inv.iter().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

/// Solve a 3x3 symmetric positive-definite system `S x = rhs` by Cholesky.
fn cholesky_3x3_solve(s: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let mut l = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut sum = s[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(sum > 0.0 && sum.is_finite()) {
                    return None;
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut y = [0.0_f64; 3];
    for i in 0..3 {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut sum = y[i];
        for k in (i + 1)..3 {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Certify inertia and `log|det C|` for an exact symmetric matrix enclosed by `c +/- err`.
fn diagonal_ledger(c: &[f64], err: &[f64], n: usize) -> Result<(usize, f64, f64), SaddleError> {
    let mut negative = 0_usize;
    let mut log_lo = 0.0_f64;
    let mut log_hi = 0.0_f64;
    let mut q = 0.0_f64;
    let mut td = 0.0_f64;

    for i in 0..n {
        let c_ii = c[i * n + i];
        let diag = c_ii.abs();
        if !(diag > 0.0 && diag.is_finite()) {
            return Err(SaddleError::Solver(
                "diagonal_ledger: non-positive or non-finite diagonal".into(),
            ));
        }
        if c_ii < 0.0 {
            negative += 1;
        }
        let mut off = err[i * n + i];
        if !off.is_finite() || off < 0.0 {
            return Err(SaddleError::NonFinite("diagonal_ledger error bound"));
        }
        td = add_up(td, div_up(off, diag));
        for j in 0..n {
            if j == i {
                continue;
            }
            off = add_up(off, add_up(c[i * n + j].abs(), err[i * n + j]));
        }
        q = q.max(div_up(off, diag));
        let (a, b) = log_interval_pos(diag)?;
        log_lo = (log_lo + a).next_down();
        log_hi = (log_hi + b).next_up();
    }
    if q.is_nan() || q >= 1.0 {
        return Err(SaddleError::Solver(format!(
            "diagonal_ledger: off-diagonal ratio q={q:.6e} is not below 1"
        )));
    }
    let den = (2.0 * sub_down_pos(1.0, q)).next_down();
    if den.is_nan() || den <= 0.0 {
        return Err(SaddleError::Solver(
            "diagonal_ledger: 1 - q denominator underflowed".into(),
        ));
    }
    let rad = add_up(td, div_up(mul_up(n as f64, mul_up(q, q)), den));
    let lo = (log_lo - rad).next_down();
    let hi = (log_hi + rad).next_up();
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        return Err(SaddleError::NonFinite("diagonal_ledger logdet"));
    }
    Ok((negative, lo, hi))
}

/// Certified determinant and inertia enclosure returned by [`certify_lifted_logdet`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LiftedLogDetCert {
    /// Certified number of negative eigenvalues (`0` for SPD, `1` for an index-1 saddle).
    pub negative_eigenvalues: usize,
    /// Outward lower bound on `log|det(K)|`.
    pub log_abs_det_lo: f64,
    /// Outward upper bound on `log|det(K)|`.
    pub log_abs_det_hi: f64,
    /// Outward upper bound on `||B^T A B - I||_inf < 1` certifying `A` is SPD.
    pub q_close: f64,
    /// Outward lower bound on the rank-one downdate factor `1 - alpha u^T A^{-1} u`
    /// (`1.0` when `alpha == 0.0`).
    pub delta_lo: f64,
    /// Outward upper bound on the rank-one downdate factor `1 - alpha u^T A^{-1} u`
    /// (`< 0.0` proves `negative_eigenvalues == 1`; `1.0` when `alpha == 0.0`).
    pub delta_hi: f64,
}

/// Certified generalized negative eigenvalue enclosure returned by
/// [`certify_negative_mode`] and [`certify_negative_mode_from_action`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NegativeModeCert {
    /// Outward lower bound on `mu = -lambda_- > 0`.
    pub mu_lo: f64,
    /// Outward upper bound on `mu = -lambda_-`.
    pub mu_hi: f64,
    /// Center estimate `-rho` from the Rayleigh quotient of the trial mode.
    pub mu_center: f64,
}

impl NegativeModeCert {
    /// Outward upper bound on the relative interval width `(mu_hi - mu_lo) / mu_lo`.
    #[must_use]
    pub fn relative_width(&self) -> f64 {
        if self.mu_lo.is_nan() || self.mu_lo <= 0.0 {
            return f64::INFINITY;
        }
        div_up((self.mu_hi - self.mu_lo).next_up().max(0.0), self.mu_lo)
    }
}

/// Certified single-atom isotope substitution result produced by
/// [`CertifiedIsotopeProfile::evaluate_single_atom_substitution`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct IsotopeSubstitutionCert {
    /// Zero-based substituted atom index.
    pub atom: usize,
    /// Certified negative eigenvalue magnitude `mu = -lambda_-`.
    pub mode: NegativeModeCert,
    /// Outward lower bound on the isotope prefactor ratio `nu(M) / nu(M_0) = sqrt(mu / mu_0)`.
    pub ratio_lo: f64,
    /// Outward upper bound on the isotope prefactor ratio `nu(M) / nu(M_0) = sqrt(mu / mu_0)`.
    pub ratio_hi: f64,
    /// Center estimate `sqrt(mu_center / mu_0_center)`.
    pub ratio_center: f64,
    /// Outward lower bound on `log(nu_norm^2) = log det(K_min) - log|det(K_sad)| + log(mu)`.
    pub log_nu_sq_lo: f64,
    /// Outward upper bound on `log(nu_norm^2)`.
    pub log_nu_sq_hi: f64,
    /// Outward lower bound on the classical Vineyard prefactor in Hz.
    pub prefactor_hz_lo: f64,
    /// Outward upper bound on the classical Vineyard prefactor in Hz.
    pub prefactor_hz_hi: f64,
    /// Number of Woodbury inverse iterations executed (`0` when the cached
    /// baseline action certified directly).
    pub iterations: usize,
    /// Whether the dense eigensolver proposal fallback was invoked before
    /// final certification.
    pub used_fallback: bool,
}

/// Certify `K` SPD (`alpha == 0`) or index-1 (`alpha > 0`) and enclose
/// `log|det(K)|` via a positive rank-one lift `A = K + alpha u u^T`.
///
/// The Cholesky factor and triangular inverse `B` are proposals only. Full
/// rank of `B` follows from its non-zero finite diagonal, and `q_close < 1`
/// on the outward congruence error `C = B^T A B` rigorously proves `A` SPD.
/// When `alpha > 0`, enclosing `delta = 1 - alpha u^T A^{-1} u < 0` proves
/// `K` has exactly one negative eigenvalue and encloses `log|det K| = log det A + log|delta|`.
pub fn certify_lifted_logdet(
    k: ArrayView2<f64>,
    u: Option<ArrayView1<f64>>,
    alpha: f64,
) -> Result<LiftedLogDetCert, SaddleError> {
    check_gradual_underflow()?;
    let (n, ncols) = k.dim();
    if n == 0 || n != ncols {
        return Err(SaddleError::Shape(format!(
            "certify_lifted_logdet requires a non-empty square matrix, got ({n}, {ncols})"
        )));
    }
    if !(alpha >= 0.0 && alpha.is_finite()) {
        return Err(SaddleError::Invalid(
            "lift parameter alpha must be finite and non-negative".into(),
        ));
    }
    let mut k_flat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let val = k[(i, j)];
            if !val.is_finite() {
                return Err(SaddleError::NonFinite("K matrix entry"));
            }
            if val != k[(j, i)] {
                return Err(SaddleError::Invalid(
                    "certify_lifted_logdet requires an exact represented symmetric matrix".into(),
                ));
            }
            k_flat[i * n + j] = val;
        }
    }

    let u_vec: Vec<f64> = if alpha > 0.0 {
        let u_view = u.ok_or_else(|| {
            SaddleError::Invalid("rank-one lift vector u is required when alpha > 0".into())
        })?;
        if u_view.len() != n {
            return Err(SaddleError::Shape(format!(
                "lift vector length {} does not match matrix order {n}",
                u_view.len()
            )));
        }
        let mut out = Vec::with_capacity(n);
        for &val in u_view {
            if !val.is_finite() {
                return Err(SaddleError::NonFinite("lift vector u"));
            }
            out.push(val);
        }
        out
    } else {
        Vec::new()
    };

    let g = gamma_up(2 * n + 8)?;
    let g6 = gamma_up(6)?;
    let under = mul_up((4 * n + 32) as f64, MIN_SUBNORMAL);

    let mut a = k_flat;
    let mut ae = vec![0.0_f64; n * n];
    if alpha > 0.0 {
        for j in 0..n {
            for i in 0..=j {
                let kij = a[i * n + j];
                let val = kij + (alpha * u_vec[i]) * u_vec[j];
                a[i * n + j] = val;
                a[j * n + i] = val;
                let bo = mul_up(mul_up(alpha, u_vec[i].abs()), u_vec[j].abs());
                let err = add_up(mul_up(g6, add_up(kij.abs(), bo)), 16.0 * MIN_SUBNORMAL);
                ae[i * n + j] = err;
                ae[j * n + i] = err;
            }
        }
    }
    if a.iter().any(|v| !v.is_finite()) || ae.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("lifted matrix A"));
    }

    let b = propose_upper_cholesky_inverse(&a, n).ok_or_else(|| {
        SaddleError::Solver("Cholesky proposal for lifted matrix A failed".into())
    })?;
    for j in 0..n {
        if !(b[j * n + j] != 0.0 && b[j * n + j].is_finite()) {
            return Err(SaddleError::Singular(j));
        }
    }

    let bt = transpose_square(&b, n);
    let abs_a: Vec<f64> = a.iter().map(|v| v.abs()).collect();
    let abs_b: Vec<f64> = b.iter().map(|v| v.abs()).collect();
    let abs_bt = transpose_square(&abs_b, n);

    let t = dense_matmul(&a, &b, n);
    let p1 = upper_product(&abs_a, &abs_b, n)?;
    let p3 = if alpha > 0.0 {
        upper_product(&ae, &abs_b, n)?
    } else {
        vec![0.0_f64; n * n]
    };
    let mut e1 = vec![0.0_f64; n * n];
    for idx in 0..(n * n) {
        e1[idx] = add_up(add_up(mul_up(g, p1[idx]), under), p3[idx]);
    }

    let c = dense_matmul(&bt, &t, n);
    let abs_t: Vec<f64> = t.iter().map(|v| v.abs()).collect();
    let p1_c = upper_product(&abs_bt, &abs_t, n)?;
    let p2_c = upper_product(&abs_bt, &e1, n)?;
    let mut er = vec![0.0_f64; n * n];
    for idx in 0..(n * n) {
        er[idx] = add_up(add_up(mul_up(g, p1_c[idx]), under), p2_c[idx]);
    }
    if c.iter().any(|v| !v.is_finite()) || er.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("congruence C = B^T A B"));
    }

    let mut q_close = 0.0_f64;
    for i in 0..n {
        let mut off = 0.0_f64;
        for j in 0..n {
            if i == j {
                let d = (c[i * n + j] - 1.0).abs();
                let d_up = if d == 0.0 { 0.0 } else { d.next_up() };
                off = add_up(off, add_up(d_up, er[i * n + j]));
            } else {
                off = add_up(off, add_up(c[i * n + j].abs(), er[i * n + j]));
            }
        }
        q_close = q_close.max(off);
    }
    if q_close.is_nan() || q_close >= 1.0 {
        return Err(SaddleError::Solver(format!(
            "congruence residual q_close={q_close:.6e} is not below 1"
        )));
    }

    let (neg_c, l0, l1) = diagonal_ledger(&c, &er, n)?;
    if neg_c != 0 {
        return Err(SaddleError::Solver(
            "congruence matrix C is not certified positive definite".into(),
        ));
    }

    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    for i in 0..n {
        let (x0, x1) = log_interval_pos(b[i * n + i].abs())?;
        s0 = (s0 + x0).next_down();
        s1 = (s1 + x1).next_up();
    }
    let mut log_lo = (l0 - (2.0 * s1).next_up()).next_down();
    let mut log_hi = (l1 - (2.0 * s0).next_down()).next_up();

    let mut negative_eigenvalues = 0_usize;
    let mut delta_lo = 1.0_f64;
    let mut delta_hi = 1.0_f64;

    if alpha > 0.0 {
        let den_g = sub_down_pos(1.0, g);
        let mut norm_lo = 0.0_f64;
        let mut norm_hi = 0.0_f64;
        for i in 0..n {
            let mut yi = 0.0_f64;
            let mut yai = 0.0_f64;
            let row = i * n;
            for j in 0..n {
                yi += bt[row + j] * u_vec[j];
                yai += abs_bt[row + j] * u_vec[j].abs();
            }
            if !yi.is_finite() || !yai.is_finite() {
                return Err(SaddleError::NonFinite("B^T u"));
            }
            let ye = add_up(mul_up(g, div_up(add_up(yai, under), den_g)), under);
            let yl = sub_down_pos(yi.abs(), ye);
            let yh = add_up(yi.abs(), ye);
            let sq_lo = if yl == 0.0 {
                0.0
            } else {
                (yl * yl).next_down().max(0.0)
            };
            norm_lo = (norm_lo + sq_lo).next_down().max(0.0);
            norm_hi = add_up(norm_hi, mul_up(yh, yh));
        }
        let quad_lo = (norm_lo / (1.0 + q_close).next_up()).next_down().max(0.0);
        let quad_hi = div_up(norm_hi, sub_down_pos(1.0, q_close));
        delta_lo = (1.0 - mul_up(alpha, quad_hi)).next_down();
        delta_hi = (1.0 - (alpha * quad_lo).next_down().max(0.0)).next_up();
        if !(delta_hi < 0.0 && delta_lo.is_finite() && delta_lo <= delta_hi) {
            return Err(SaddleError::Solver(format!(
                "rank-one downdate failed to prove negative delta: [{delta_lo:.6e}, {delta_hi:.6e}]"
            )));
        }
        negative_eigenvalues = 1;
        let (x0, _) = log_interval_pos(-delta_hi)?;
        let (_, x1) = log_interval_pos(-delta_lo)?;
        log_lo = (log_lo + x0).next_down();
        log_hi = (log_hi + x1).next_up();
    }

    if !(log_lo.is_finite() && log_hi.is_finite() && log_lo <= log_hi) {
        return Err(SaddleError::NonFinite("lifted logdet interval"));
    }
    Ok(LiftedLogDetCert {
        negative_eigenvalues,
        log_abs_det_lo: log_lo,
        log_abs_det_hi: log_hi,
        q_close,
        delta_lo,
        delta_hi,
    })
}

/// Assemble the rounded full Cartesian Hessian `H = L K L^T` for proposals only,
/// where the last atom (`r..r+3`) is the common translation anchor.
pub fn anchored_model_hessian(k_principal: ArrayView2<f64>) -> Result<Array2<f64>, SaddleError> {
    let (r, ncols) = k_principal.dim();
    if r == 0 || r != ncols || r % 3 != 0 {
        return Err(SaddleError::Shape(format!(
            "anchored_model_hessian requires a non-empty square matrix with order divisible by 3, got ({r}, {ncols})"
        )));
    }
    let n = r + 3;
    let mut h = Array2::zeros((n, n));
    for i in 0..r {
        let a = r + (i % 3);
        for j in 0..r {
            let b = r + (j % 3);
            let kij = k_principal[(i, j)];
            if !kij.is_finite() {
                return Err(SaddleError::NonFinite("K principal entry"));
            }
            h[(i, j)] = kij;
            h[(i, b)] -= kij;
            h[(a, j)] -= kij;
            h[(a, b)] += kij;
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (h[(i, j)] + h[(j, i)]);
            h[(i, j)] = avg;
            h[(j, i)] = avg;
        }
    }
    Ok(h)
}

/// Compute `h = H x` and an outward componentwise error bound `he` for the
/// exact represented translation-anchored model `H = L K L^T`.
///
/// `k_abs` must hold entrywise `|k_principal|`. A stale or non-finite
/// magnitude matrix cannot certify the action.
pub fn anchored_action_bound(
    k_principal: ArrayView2<f64>,
    k_abs: ArrayView2<f64>,
    x: ArrayView1<f64>,
) -> Result<(Array1<f64>, Array1<f64>), SaddleError> {
    if k_abs.dim() != k_principal.dim() {
        return Err(SaddleError::Shape(format!(
            "k_abs shape {:?} does not match K shape {:?}",
            k_abs.dim(),
            k_principal.dim()
        )));
    }
    for (&entry, &magnitude) in k_principal.iter().zip(k_abs.iter()) {
        if !entry.is_finite() || !magnitude.is_finite() {
            return Err(SaddleError::NonFinite("anchored Hessian"));
        }
        if magnitude != entry.abs() {
            return Err(SaddleError::Invalid(
                "k_abs must equal the entrywise absolute value of K".into(),
            ));
        }
    }
    anchored_action(k_principal, x)
}

fn anchored_action(
    k_principal: ArrayView2<f64>,
    x: ArrayView1<f64>,
) -> Result<(Array1<f64>, Array1<f64>), SaddleError> {
    check_gradual_underflow()?;
    let (r, ncols) = k_principal.dim();
    if r == 0 || r != ncols || r % 3 != 0 {
        return Err(SaddleError::Shape(format!(
            "anchored_action_bound requires square K with order divisible by 3, got ({r}, {ncols})"
        )));
    }
    let n = r + 3;
    if x.len() != n {
        return Err(SaddleError::Shape(format!(
            "trial vector length {} does not match full dimension {n}",
            x.len()
        )));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("trial vector x"));
    }

    let g = gamma_up(2 * n + 8)?;
    let den = sub_down_pos(1.0, g);
    let under = mul_up((4 * n + 32) as f64, MIN_SUBNORMAL);

    let mut z = vec![0.0_f64; r];
    let mut az = vec![0.0_f64; r];
    let mut ez = vec![0.0_f64; r];
    for i in 0..r {
        let a = r + (i % 3);
        let diff = x[i] - x[a];
        z[i] = diff;
        az[i] = diff.abs();
        ez[i] = if x[i] == x[a] {
            0.0
        } else {
            az[i].next_up() - az[i]
        };
    }

    let mut h = Array1::zeros(n);
    let mut he = Array1::zeros(n);
    for i in 0..r {
        let mut s = 0.0_f64;
        let mut ap = 0.0_f64;
        let mut ep = 0.0_f64;
        for j in 0..r {
            let kij = k_principal[(i, j)];
            let kaij = kij.abs();
            s += kij * z[j];
            ap += kaij * az[j];
            ep += kaij * ez[j];
        }
        h[i] = s;
        he[i] = add_up(
            add_up(mul_up(g, div_up(add_up(ap, under), den)), under),
            div_up(add_up(ep, under), den),
        );
    }

    for axis in 0..3 {
        let a = r + axis;
        let mut ss = 0.0_f64;
        let mut sa = 0.0_f64;
        let mut se = 0.0_f64;
        let mut i = axis;
        while i < r {
            ss += h[i];
            sa = add_up(sa, h[i].abs());
            se = add_up(se, he[i]);
            i += 3;
        }
        h[a] = -ss;
        he[a] = add_up(se, add_up(mul_up(g, sa), under));
    }

    if h.iter().any(|v| !v.is_finite()) || he.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("anchored action H x"));
    }
    Ok((h, he))
}

/// Certify the sole negative generalized eigenvalue `-mu < 0` of `(H, M)` from
/// a precomputed outward action enclosure `(hx, hx_err)` for a trial vector `x`.
///
/// Assumes `H` has already been certified to have index 1 (all other
/// eigenvalues, including translations, are `>= 0`). Applies Temple's bound
/// with spectral separator `0` independently of how `x` was generated.
pub fn certify_negative_mode_from_action(
    dof_masses: &[f64],
    x: ArrayView1<f64>,
    hx: ArrayView1<f64>,
    hx_err: ArrayView1<f64>,
) -> Result<NegativeModeCert, SaddleError> {
    check_gradual_underflow()?;
    let n = x.len();
    if n == 0 || dof_masses.len() != n || hx.len() != n || hx_err.len() != n {
        return Err(SaddleError::Shape(format!(
            "certify_negative_mode_from_action dimension mismatch: x={n}, masses={}, hx={}, hx_err={}",
            dof_masses.len(),
            hx.len(),
            hx_err.len()
        )));
    }
    if dof_masses.iter().any(|&m| !(m > 0.0 && m.is_finite())) {
        return Err(SaddleError::Invalid(
            "all DOF masses must be finite and strictly positive".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite())
        || hx.iter().any(|v| !v.is_finite())
        || hx_err.iter().any(|&v| !(v >= 0.0 && v.is_finite()))
    {
        return Err(SaddleError::NonFinite("negative mode certificate inputs"));
    }

    let g = gamma_up(2 * n + 8)?;
    let g4 = gamma_up(4)?;
    let under = mul_up((4 * n + 32) as f64, MIN_SUBNORMAL);

    let mut ss = 0.0_f64;
    let mut sa = 0.0_f64;
    let mut se = 0.0_f64;
    let mut nl = 0.0_f64;
    let mut nh = 0.0_f64;
    let mut nc = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let hi = hx[i];
        let mi = dof_masses[i];
        ss += xi * hi;
        sa = add_up(sa, mul_up(xi.abs(), hi.abs()));
        se = add_up(se, mul_up(xi.abs(), hx_err[i]));
        let v = xi.abs();
        if v == 0.0 {
            continue;
        }
        let pl = (v * v).next_down().max(0.0);
        let ph = (v * v).next_up();
        nl = (nl + (mi * pl).next_down().max(0.0)).next_down().max(0.0);
        nh = add_up(nh, mul_up(mi, ph));
        nc += mi * (v * v);
    }
    se = add_up(se, add_up(mul_up(g, sa), under));
    if !(nl > 0.0 && nh.is_finite()) {
        return Err(SaddleError::Solver(
            "trial mode mass norm cannot be certified positive".into(),
        ));
    }
    let num_hi = (ss + se).next_up();
    if num_hi.is_nan() || num_hi >= 0.0 {
        return Err(SaddleError::Solver(
            "Rayleigh quotient cannot be certified negative".into(),
        ));
    }
    let rl = ((ss - se).next_down() / nl).next_down();
    let rh = (num_hi / nh).next_up();
    let rho = ss / nc;
    if !(rh < 0.0 && rho < 0.0 && rl.is_finite()) {
        return Err(SaddleError::Solver(
            "negative Rayleigh quotient enclosure failed".into(),
        ));
    }

    let mut r2 = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let mi = dof_masses[i];
        let p = rho * mi * xi;
        let tmp = mul_up(mul_up(rho.abs(), mi), xi.abs());
        let mut err = add_up(mul_up(g4, tmp), 16.0 * MIN_SUBNORMAL);
        let diff = hx[i] - p;
        let abs_diff = diff.abs();
        let sub_err = if hx[i] == p {
            0.0
        } else {
            abs_diff.next_up() - abs_diff
        };
        err = add_up(add_up(err, hx_err[i]), sub_err);
        let v = add_up(abs_diff, err);
        if v != 0.0 {
            r2 = add_up(r2, div_up(mul_up(v, v), mi));
        }
    }
    let den = (nl * (-rh)).next_down();
    if !(den > 0.0 && r2.is_finite()) {
        return Err(SaddleError::Solver(
            "Temple denominator underflowed or residual overflowed".into(),
        ));
    }
    let mu_lo = -rh;
    let mu_hi = (-rl + div_up(r2, den)).next_up();
    let mu_center = -rho;
    if !(mu_lo > 0.0 && mu_hi >= mu_lo && mu_hi.is_finite()) {
        return Err(SaddleError::Solver(
            "Temple negative-mode enclosure is invalid".into(),
        ));
    }
    Ok(NegativeModeCert {
        mu_lo,
        mu_hi,
        mu_center,
    })
}

/// Certify the sole negative generalized eigenvalue `-mu < 0` for the anchored
/// translation model `H = L K L^T` at trial vector `x` and diagonal masses `dof_masses`.
pub fn certify_negative_mode(
    k_principal: ArrayView2<f64>,
    dof_masses: &[f64],
    x: ArrayView1<f64>,
) -> Result<NegativeModeCert, SaddleError> {
    let (h, he) = anchored_action(k_principal, x)?;
    certify_negative_mode_from_action(dof_masses, x, h.view(), he.view())
}

/// Propose the lowest generalized eigenvector `x` (`max|x_i| = 1`) and eigenvalue
/// of `H x = lambda M x` using `rgsaddle`'s dense eigensolver.
fn propose_lowest_generalized_mode(
    h: ArrayView2<f64>,
    dof_masses: &[f64],
) -> Result<(Array1<f64>, f64), SaddleError> {
    let d = mass_weight_hessian(h, dof_masses)?;
    let (evals, evecs) = exact_eigh(d.view())?;
    let n = dof_masses.len();
    let mut x = Array1::zeros(n);
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        let v = evecs[(i, 0)] / dof_masses[i].sqrt();
        x[i] = v;
        max_abs = max_abs.max(v.abs());
    }
    if !(max_abs > 0.0 && max_abs.is_finite()) {
        return Err(SaddleError::Solver(
            "proposed lowest generalized eigenvector vanished".into(),
        ));
    }
    x /= max_abs;
    Ok((x, evals[0]))
}

/// Certified fixed-PES classical Vineyard isotope-prefactor profile with a
/// cached shifted inverse for repeated single-atom mass substitutions.
#[derive(Clone, Debug)]
pub struct CertifiedIsotopeProfile {
    k_sad: Array2<f64>,
    h_sad: Array2<f64>,
    base_masses: Vec<f64>,
    min_cert: LiftedLogDetCert,
    sad_cert: LiftedLogDetCert,
    base_mode: NegativeModeCert,
    x0: Array1<f64>,
    hx0: Array1<f64>,
    hx0_err: Array1<f64>,
    shift: f64,
    shifted_inv: Vec<f64>,
}

impl CertifiedIsotopeProfile {
    /// Prepare a certified isotope profile from the symmetric non-anchor
    /// principal minors `k_min` and `k_sad`, baseline per-DOF masses
    /// `base_dof_masses`, and an expected mass-ratio bound `mass_ratio_hint`
    /// (`new_mass / base_mass`, used only to pick the SPD shift `t`).
    ///
    /// Both `k_min` and `k_sad` must be `r x r` (`r = n - 3`, `r % 3 == 0`)
    /// with the last atom acting as the common translation anchor.
    pub fn new(
        k_min: ArrayView2<f64>,
        k_sad: ArrayView2<f64>,
        base_dof_masses: &[f64],
        mass_ratio_hint: f64,
    ) -> Result<Self, SaddleError> {
        check_gradual_underflow()?;
        let (r, ncols) = k_min.dim();
        if r == 0 || r != ncols || r % 3 != 0 || k_sad.dim() != (r, r) {
            return Err(SaddleError::Shape(format!(
                "k_min {:?} and k_sad {:?} must be identical non-empty square matrices of order divisible by 3",
                k_min.dim(),
                k_sad.dim()
            )));
        }
        let n = r + 3;
        if base_dof_masses.len() != n {
            return Err(SaddleError::Shape(format!(
                "base_dof_masses length {} does not match full dimension {n}",
                base_dof_masses.len()
            )));
        }
        if base_dof_masses.iter().any(|&m| !(m > 0.0 && m.is_finite())) {
            return Err(SaddleError::Invalid(
                "all baseline DOF masses must be finite and strictly positive".into(),
            ));
        }
        if !(mass_ratio_hint > 0.0 && mass_ratio_hint.is_finite()) {
            return Err(SaddleError::Invalid(
                "mass_ratio_hint must be finite and strictly positive".into(),
            ));
        }

        let h_sad = anchored_model_hessian(k_sad)?;
        let (x0, _lambda0) = propose_lowest_generalized_mode(h_sad.view(), base_dof_masses)?;

        let mut u = Array1::zeros(r);
        let mut norm2 = 0.0_f64;
        for i in 0..r {
            let val = x0[i] - x0[r + (i % 3)];
            u[i] = val;
            norm2 += val * val;
        }
        let unorm = norm2.sqrt();
        if !(unorm > 0.0 && unorm.is_finite()) {
            return Err(SaddleError::Solver(
                "projected baseline unstable direction vanished".into(),
            ));
        }
        u /= unorm;

        let mut uku = 0.0_f64;
        for i in 0..r {
            let mut row_dot = 0.0_f64;
            for j in 0..r {
                row_dot += k_sad[(i, j)] * u[j];
            }
            uku += u[i] * row_dot;
        }
        let mut alpha = -2.0 * uku;
        if !(alpha > 0.0 && alpha.is_finite()) {
            return Err(SaddleError::Solver(
                "saddle principal minor does not exhibit negative curvature along proposed mode"
                    .into(),
            ));
        }

        let min_cert = certify_lifted_logdet(k_min, None, 0.0)?;
        if min_cert.negative_eigenvalues != 0 {
            return Err(SaddleError::Solver(
                "minimum principal minor was not certified positive definite".into(),
            ));
        }

        let mut sad_cert_opt = None;
        for _ in 0..8 {
            if let Ok(cert) = certify_lifted_logdet(k_sad, Some(u.view()), alpha)
                && cert.negative_eigenvalues == 1
            {
                sad_cert_opt = Some(cert);
                break;
            }
            alpha *= 2.0;
        }
        let sad_cert = sad_cert_opt.ok_or_else(|| {
            SaddleError::Solver(
                "failed to certify index-1 saddle determinant via rank-one lift".into(),
            )
        })?;

        let k_sad_owned = k_sad.to_owned();
        let (hx0, hx0_err) = anchored_action(k_sad, x0.view())?;
        let base_mode = certify_negative_mode_from_action(
            base_dof_masses,
            x0.view(),
            hx0.view(),
            hx0_err.view(),
        )?;

        let rat = mass_ratio_hint;
        let shift =
            base_mode.mu_hi * (1.0 + (rat - 1.0).abs().max(1e-2) + (1.0 / rat - 1.0).max(0.0));
        let mut shifted = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                shifted[i * n + j] = h_sad[(i, j)];
            }
            shifted[i * n + i] += shift * base_dof_masses[i];
        }
        let shifted_inv = propose_spd_inverse(&shifted, n).ok_or_else(|| {
            SaddleError::Solver("failed to factor shifted saddle matrix H + t M_0".into())
        })?;

        Ok(Self {
            k_sad: k_sad_owned,
            h_sad,
            base_masses: base_dof_masses.to_vec(),
            min_cert,
            sad_cert,
            base_mode,
            x0,
            hx0,
            hx0_err,
            shift,
            shifted_inv,
        })
    }

    /// Number of atoms (`n / 3`) in the anchored Cartesian model.
    #[must_use]
    pub fn n_atoms(&self) -> usize {
        self.base_masses.len() / 3
    }

    /// Certified determinant and inertia enclosure of the minimum principal minor `K_min`.
    #[must_use]
    pub const fn min_logdet(&self) -> LiftedLogDetCert {
        self.min_cert
    }

    /// Certified determinant and inertia enclosure of the saddle principal minor `K_sad`.
    #[must_use]
    pub const fn sad_logdet(&self) -> LiftedLogDetCert {
        self.sad_cert
    }

    /// Certified negative generalized eigenvalue magnitude at the baseline masses.
    #[must_use]
    pub const fn base_mode(&self) -> NegativeModeCert {
        self.base_mode
    }

    /// Positive SPD shift `t` used for the cached inverse `(H_sad + t M_0)^{-1}`.
    #[must_use]
    pub const fn shift(&self) -> f64 {
        self.shift
    }

    /// Certify the isotope prefactor ratio and absolute Vineyard prefactor when
    /// substituting atom `atom` (0-based) to `new_mass` (in amu) to relative
    /// negative-eigenvalue width `rel_tol`.
    pub fn evaluate_single_atom_substitution(
        &self,
        atom: usize,
        new_mass: f64,
        rel_tol: f64,
    ) -> Result<IsotopeSubstitutionCert, SaddleError> {
        let n_atoms = self.n_atoms();
        if atom >= n_atoms {
            return Err(SaddleError::Invalid(format!(
                "atom index {atom} out of range for {n_atoms} atoms"
            )));
        }
        if !(new_mass > 0.0 && new_mass.is_finite()) {
            return Err(SaddleError::Invalid(
                "substituted mass must be finite and strictly positive".into(),
            ));
        }
        if !(rel_tol > 0.0 && rel_tol.is_finite()) {
            return Err(SaddleError::Invalid(
                "rel_tol must be finite and strictly positive".into(),
            ));
        }

        let n = self.base_masses.len();
        let a = 3 * atom;
        let mut masses = self.base_masses.clone();
        masses[a] = new_mass;
        masses[a + 1] = new_mass;
        masses[a + 2] = new_mass;

        if let Ok(cert) = certify_negative_mode_from_action(
            &masses,
            self.x0.view(),
            self.hx0.view(),
            self.hx0_err.view(),
        ) && (cert.mu_hi - cert.mu_lo).next_up() <= (rel_tol * cert.mu_lo).next_down()
        {
            return self.finish_substitution(atom, cert, 0, false);
        }

        let delta = new_mass - self.base_masses[a];
        let mut mode_cert: Option<NegativeModeCert> = None;
        let mut iterations = 0_usize;

        if delta != 0.0
            && (self.base_masses[a] == self.base_masses[a + 1]
                && self.base_masses[a] == self.base_masses[a + 2])
        {
            let mut s = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    s[i][j] = self.shifted_inv[(a + i) * n + (a + j)];
                }
                s[i][i] += 1.0 / (self.shift * delta);
            }
            if delta < 0.0 {
                for row in &mut s {
                    for entry in row.iter_mut() {
                        *entry = -*entry;
                    }
                }
            }

            let mut x = self.x0.clone();
            let mut rhs = vec![0.0_f64; n];
            let mut y = vec![0.0_f64; n];
            for it in 1..=20 {
                for ((dst, &m_i), &x_i) in rhs.iter_mut().zip(masses.iter()).zip(x.iter()) {
                    *dst = m_i * x_i;
                }
                for (i, yi) in y.iter_mut().enumerate() {
                    let row = i * n;
                    let mut acc = 0.0_f64;
                    for (j, &rhs_j) in rhs.iter().enumerate() {
                        acc += self.shifted_inv[row + j] * rhs_j;
                    }
                    *yi = acc;
                }
                let Some(mut c) = cholesky_3x3_solve(s, [y[a], y[a + 1], y[a + 2]]) else {
                    break;
                };
                if delta < 0.0 {
                    c = [-c[0], -c[1], -c[2]];
                }
                let mut max_abs = 0.0_f64;
                for i in 0..n {
                    let val = y[i]
                        - (self.shifted_inv[i * n + a] * c[0]
                            + self.shifted_inv[i * n + a + 1] * c[1]
                            + self.shifted_inv[i * n + a + 2] * c[2]);
                    x[i] = val;
                    max_abs = max_abs.max(val.abs());
                }
                if !(max_abs > 0.0 && max_abs.is_finite()) {
                    break;
                }
                x /= max_abs;
                iterations = it;
                if let Ok((h, he)) = anchored_action(self.k_sad.view(), x.view())
                    && let Ok(cert) =
                        certify_negative_mode_from_action(&masses, x.view(), h.view(), he.view())
                    && (cert.mu_hi - cert.mu_lo).next_up() <= (rel_tol * cert.mu_lo).next_down()
                {
                    mode_cert = Some(cert);
                    break;
                }
            }
        }

        if let Some(cert) = mode_cert {
            return self.finish_substitution(atom, cert, iterations, false);
        }

        let (x_fb, _) = propose_lowest_generalized_mode(self.h_sad.view(), &masses)?;
        let (h_fb, he_fb) = anchored_action(self.k_sad.view(), x_fb.view())?;
        let cert =
            certify_negative_mode_from_action(&masses, x_fb.view(), h_fb.view(), he_fb.view())?;
        if (cert.mu_hi - cert.mu_lo).next_up() > (rel_tol * cert.mu_lo).next_down() {
            return Err(SaddleError::Solver(format!(
                "atom {atom}: certified negative-mode width {:.3e} exceeded rel_tol {rel_tol:.3e}",
                cert.relative_width()
            )));
        }
        self.finish_substitution(atom, cert, iterations, true)
    }

    /// Evaluate single-atom substitutions of `new_mass` (in amu) across every
    /// atom in the system.
    pub fn evaluate_all_single_atom_substitutions(
        &self,
        new_mass: f64,
        rel_tol: f64,
    ) -> Result<Vec<IsotopeSubstitutionCert>, SaddleError> {
        let mut out = Vec::with_capacity(self.n_atoms());
        for atom in 0..self.n_atoms() {
            out.push(self.evaluate_single_atom_substitution(atom, new_mass, rel_tol)?);
        }
        Ok(out)
    }

    fn finish_substitution(
        &self,
        atom: usize,
        mode: NegativeModeCert,
        iterations: usize,
        used_fallback: bool,
    ) -> Result<IsotopeSubstitutionCert, SaddleError> {
        let ratio_sq_lo = (mode.mu_lo / self.base_mode.mu_hi).next_down().max(0.0);
        let ratio_sq_hi = div_up(mode.mu_hi, self.base_mode.mu_lo);
        let ratio_lo = ratio_sq_lo.sqrt().next_down().max(0.0);
        let ratio_hi = ratio_sq_hi.sqrt().next_up();
        let ratio_center = (mode.mu_center / self.base_mode.mu_center).sqrt();

        let (ml0, _) = log_interval_pos(mode.mu_lo)?;
        let (_, mh1) = log_interval_pos(mode.mu_hi)?;
        let log_nu_sq_lo =
            ((self.min_cert.log_abs_det_lo - self.sad_cert.log_abs_det_hi).next_down() + ml0)
                .next_down();
        let log_nu_sq_hi =
            ((self.min_cert.log_abs_det_hi - self.sad_cert.log_abs_det_lo).next_up() + mh1)
                .next_up();

        let (norm_lo, norm_hi) = exp_interval(
            (0.5 * log_nu_sq_lo).next_down(),
            (0.5 * log_nu_sq_hi).next_up(),
        )?;
        let conv = angular_scale_rad_s() / (2.0 * PI);
        let conv_lo = conv.next_down();
        let conv_hi = conv.next_up();
        let prefactor_hz_lo = (norm_lo * conv_lo).next_down().max(0.0);
        let prefactor_hz_hi = mul_up(norm_hi, conv_hi);

        Ok(IsotopeSubstitutionCert {
            atom,
            mode,
            ratio_lo,
            ratio_hi,
            ratio_center,
            log_nu_sq_lo,
            log_nu_sq_hi,
            prefactor_hz_lo,
            prefactor_hz_hi,
            iterations,
            used_fallback,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strain_rate::{VineyardConfig, vineyard_prefactor_dense_matrices};

    #[test]
    fn anchored_action_rejects_unrelated_magnitudes() {
        let k = Array2::from_diag(&Array1::from_vec(vec![-2.0, 3.0, 4.0]));
        let x = Array1::from_vec(vec![1.0, 2.0, -1.0, 0.5, 0.0, -1.0]);
        let mut magnitudes = k.mapv(f64::abs);
        let (h, error) = anchored_action_bound(k.view(), magnitudes.view(), x.view()).unwrap();
        assert_eq!(h.to_vec(), [-1.0, 6.0, 0.0, 1.0, -6.0, 0.0]);
        assert!(error.iter().all(|v| v.is_finite() && *v >= 0.0));
        for bad in [0.0, -2.0, 2.0_f64.next_down(), 3.0, f64::INFINITY, f64::NAN] {
            magnitudes[(0, 0)] = bad;
            assert!(anchored_action_bound(k.view(), magnitudes.view(), x.view()).is_err());
        }
    }

    #[test]
    fn exact_unit_determinant_and_mode_keep_zero_width() {
        let (negative, lo, hi) = diagonal_ledger(&[1.0, 0.0, 0.0, -1.0], &[0.0; 4], 2).unwrap();
        assert_eq!(negative, 1);
        assert_eq!((lo, hi), (0.0, 0.0));
        let mode = NegativeModeCert {
            mu_lo: 2.0,
            mu_hi: 2.0,
            mu_center: 2.0,
        };
        assert_eq!(mode.relative_width(), 0.0);
    }

    fn synthetic_min_and_sad() -> (Array2<f64>, Array2<f64>) {
        let mut k_min = Array2::zeros((6, 6));
        let mut k_sad = Array2::zeros((6, 6));
        for i in 0..6 {
            k_min[(i, i)] = 2.0 + 0.35 * (i as f64);
            k_sad[(i, i)] = if i == 0 {
                -1.85
            } else {
                2.2 + 0.3 * (i as f64)
            };
        }
        for &(i, j, v) in &[
            (0, 1, 0.25),
            (1, 2, -0.18),
            (2, 3, 0.22),
            (3, 4, -0.15),
            (4, 5, 0.2),
        ] {
            k_min[(i, j)] = v;
            k_min[(j, i)] = v;
            k_sad[(i, j)] = 0.8 * v;
            k_sad[(j, i)] = 0.8 * v;
        }
        (k_min, k_sad)
    }

    #[test]
    fn lifted_logdet_encloses_spd_and_index1_matrices() {
        let (k_min, k_sad) = synthetic_min_and_sad();
        let c_min = certify_lifted_logdet(k_min.view(), None, 0.0).expect("SPD lift");
        assert_eq!(c_min.negative_eigenvalues, 0);
        let (min_evals, _) = exact_eigh(k_min.view()).unwrap();
        let ref_min: f64 = min_evals.iter().map(|v| v.abs().ln()).sum();
        assert!(
            c_min.log_abs_det_lo <= ref_min && ref_min <= c_min.log_abs_det_hi,
            "ref_min={ref_min} not in [{}, {}]",
            c_min.log_abs_det_lo,
            c_min.log_abs_det_hi
        );

        let (sad_evals, sad_vecs) = exact_eigh(k_sad.view()).unwrap();
        let u = sad_vecs.column(0).to_owned();
        let alpha = -2.0 * sad_evals[0];
        let c_sad =
            certify_lifted_logdet(k_sad.view(), Some(u.view()), alpha).expect("index-1 lift");
        assert_eq!(c_sad.negative_eigenvalues, 1);
        assert!(c_sad.delta_hi < 0.0);
        let ref_sad: f64 = sad_evals.iter().map(|v| v.abs().ln()).sum();
        assert!(
            c_sad.log_abs_det_lo <= ref_sad && ref_sad <= c_sad.log_abs_det_hi,
            "ref_sad={ref_sad} not in [{}, {}]",
            c_sad.log_abs_det_lo,
            c_sad.log_abs_det_hi
        );
    }

    #[test]
    fn isotope_profile_encloses_dense_vineyard_prefactors_forward_and_reverse() {
        let (k_min, k_sad) = synthetic_min_and_sad();
        let h_min = anchored_model_hessian(k_min.view()).unwrap();
        let h_sad = anchored_model_hessian(k_sad.view()).unwrap();
        let cfg = VineyardConfig::default();

        for (m0, m1) in [(63.0, 65.0), (65.0, 63.0)] {
            let base_masses = vec![m0; 9];
            let profile =
                CertifiedIsotopeProfile::new(k_min.view(), k_sad.view(), &base_masses, m1 / m0)
                    .expect("profile");
            let base_rep =
                vineyard_prefactor_dense_matrices(h_min.view(), h_sad.view(), &base_masses, &cfg)
                    .unwrap();
            let subs = profile
                .evaluate_all_single_atom_substitutions(m1, 1e-10)
                .expect("all substitutions");
            assert_eq!(subs.len(), 3);
            for sub in subs {
                assert!(!sub.used_fallback);
                assert!(sub.mode.relative_width() <= 1e-10);
                let mut m = base_masses.clone();
                m[3 * sub.atom..3 * sub.atom + 3].fill(m1);
                let rep = vineyard_prefactor_dense_matrices(h_min.view(), h_sad.view(), &m, &cfg)
                    .unwrap();
                let ratio_ref = rep.prefactor_hz / base_rep.prefactor_hz;
                assert!(
                    sub.ratio_lo <= ratio_ref && ratio_ref <= sub.ratio_hi,
                    "atom {}: ratio_ref={ratio_ref} outside [{}, {}]",
                    sub.atom,
                    sub.ratio_lo,
                    sub.ratio_hi
                );
                assert!(
                    sub.prefactor_hz_lo <= rep.prefactor_hz
                        && rep.prefactor_hz <= sub.prefactor_hz_hi,
                    "atom {}: prefactor_hz={} outside [{}, {}]",
                    sub.atom,
                    rep.prefactor_hz,
                    sub.prefactor_hz_lo,
                    sub.prefactor_hz_hi
                );
            }
        }
    }

    #[test]
    fn lifted_logdet_refuses_indefinite_without_lift_and_invalid_inputs() {
        let (_, k_sad) = synthetic_min_and_sad();
        assert!(certify_lifted_logdet(k_sad.view(), None, 0.0).is_err());
        assert!(certify_lifted_logdet(k_sad.view(), None, -1.0).is_err());
    }
}
