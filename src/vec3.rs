//! Three-component and slice arithmetic shared across the crate.
//!
//! Each product is written out in index order, the same expression the
//! copies used, so a sum of three terms keeps its bits.

pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Singularity-free Kahan section 12 angle in radians between 3-vectors `u` and `v`:
/// `2 * atan2(||u_hat - v_hat||, ||u_hat + v_hat||)` (full 53-bit precision near `0` and `pi`).
pub(crate) fn angle_rad3(u: [f64; 3], v: [f64; 3]) -> f64 {
    let nu = norm3(u);
    let nv = norm3(v);
    if nu < 1e-18 || nv < 1e-18 {
        return 0.0;
    }
    let uh = scale3(u, 1.0 / nu);
    let vh = scale3(v, 1.0 / nv);
    let diff = [uh[0] - vh[0], uh[1] - vh[1], uh[2] - vh[2]];
    let sum = [uh[0] + vh[0], uh[1] + vh[1], uh[2] + vh[2]];
    2.0 * norm3(diff).atan2(norm3(sum))
}

/// Angle between `u` and `v` in degrees; zero when either is shorter than
/// `1e-18`.
pub(crate) fn angle_deg(u: [f64; 3], v: [f64; 3]) -> f64 {
    angle_rad3(u, v) * 180.0 / std::f64::consts::PI
}

/// Kahan section 12 singularity-free acute angle in `[0, pi/2]` between unsigned unit
/// directions `a` and `b` (`2 * atan2(min(||a-b||, ||a+b||), max(||a-b||, ||a+b||))`).
pub(crate) fn acute_unit_angle_slice(a: &[f64], b: &[f64]) -> f64 {
    let (mut d2, mut s2) = (0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        let s = x + y;
        d2 += d * d;
        s2 += s * s;
    }
    let nd = d2.sqrt();
    let ns = s2.sqrt();
    if nd <= ns {
        2.0 * nd.atan2(ns)
    } else {
        2.0 * ns.atan2(nd)
    }
}

/// Left-to-right product sum. Not [`rgmin::vecops::dot`]: that fold is an
/// eight-partial tree, and these callers were the iterator sum.
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn norm_slice(v: &[f64]) -> f64 {
    dot_slice(v, v).sqrt()
}
