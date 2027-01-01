//! Saddle index of a converged point, and the escape from a saddle of
//! higher index along its extra negative modes.
//!
//! The searches checked here are the OCI-NEB refinement of the climbing
//! image, Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
//! doi:10.3389/fchem.2026.1807063, and the min-mode search, the dimer
//! that Goswami, Masterov, Kamath, Peña-Torres, and Jónsson, J. Chem.
//! Theory Comput. 21, 7935 (2025), doi:10.1021/acs.jctc.5c00866,
//! accelerate with a Gaussian process in eOn. Both stop where the force
//! vanishes and the curvature they follow is negative. A start with a
//! symmetry the surface shares can stop them on a saddle of higher
//! index, since a mode the symmetry keeps out of the force never moves
//! the point. Zhang and Du, SIAM J. Numer. Anal. 50, 1899 (2012),
//! doi:10.1137/110843149, Theorem 3.2, show that any critical point
//! other than an index-1 saddle is a fixed point of the Euler scheme of
//! their shrinking dimer dynamics, though not a contractive one. A
//! first-order saddle has exactly one negative Hessian eigenvalue; eOn
//! drops a process whose saddle Hessian, built on the moved atoms for
//! the prefactor, has any other count, and the index-1 saddle of Gould,
//! Ortner, and Packwood, Math. Comp. 85, 2939 (2016),
//! doi:10.1090/mcom/3096, is positive definite off its one negative
//! mode.
//!
//! [`saddle_index`] estimates the lowest curvatures on the free
//! coordinates by block Lanczos on finite-difference Hessian actions:
//! Rayleigh-Ritz on a Krylov space grown by the residuals of the lowest
//! Ritz pairs and reorthogonalized in full. The space starts from the
//! search's own mode and from pseudo-random vectors, so a mode that a
//! symmetric search never sees still enters it. An action costs one
//! gradient (forward against the known centre) or two (central), as a
//! step of the Lanczos estimate of Olsen, Kroes, Henkelman, Arnaldsson,
//! and Jónsson, J. Chem. Phys. 121, 9776 (2004), doi:10.1063/1.1809574,
//! or a dimer rotation with the extrapolated gradient of Heyden, Bell,
//! and Keil, J. Chem. Phys. 123, 224101 (2005), doi:10.1063/1.2104507,
//! and Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008),
//! doi:10.1063/1.2815812. The Ritz values are those of the symmetrized
//! operator on the space, so by Cauchy interlacing the k-th bounds that
//! operator's k-th eigenvalue from above and the count of negative Ritz
//! values never exceeds its index.
//!
//! The count can fall short in two ways, and the search goes on until both
//! are excluded. A Ritz value lies within its residual of an eigenvalue, so
//! a curvature whose interval of that radius holds the threshold has no sure
//! sign. And a mode that hardly overlaps the start vectors shows up late,
//! after the residuals of the others are small. The residuals bound that
//! overlap: `x . u (mu - theta) = x . r` for an eigenvector `x` of curvature
//! `mu` and a Ritz pair `(theta, u)` of residual `r`. Of all start vectors
//! drawn from a cube, the share with so small an overlap has to be under
//! 1 in 100. This is the certificate by the start vector of van Dorsselaer,
//! Hochstenbach, and van der Vorst, SIAM J. Matrix Anal. Appl. 22, 837
//! (2001), doi:10.1137/S0895479800366859, with the residuals in place of the
//! Lanczos polynomial, so it holds for blocks and hints. It takes no action
//! of its own. A finite difference makes the residuals, and so the bound,
//! approximate.
//!
//! One start vector sees one direction of the eigenspace of a repeated
//! curvature. When as many equal negative curvatures turn up as the start
//! vectors can show, the space gets one more random vector.
//!
//! A forward difference of displacement `dr` along a unit vector `v` is
//! off by `dr / 2 T[v, v]`, with `T` the third derivative: a flat mode
//! can come out negative and a shallow negative one positive. The
//! curvatures that decide the count are every negative one and the first
//! that is not. Where that error could carry one of them across the
//! threshold, it is measured again with a central difference, which is
//! off by `dr^2 / 6` times the fourth derivative. This costs two
//! gradients per curvature, and two for each direction that the space
//! needs until the pairs meet their residuals again. A negative mode that
//! the error lifts above the first curvature that is not negative stays
//! unseen. Central differences throughout, or a surface with its own
//! action, have no error of first order.
//!
//! The escape is the downward search of Yin, Wang, Chen, Zhang, and
//! Zhang, Phys. Rev. Lett. 124, 090601 (2020),
//! doi:10.1103/PhysRevLett.124.090601, which leaves an index-k saddle
//! along unstable eigenvectors for saddles of lower index. The negative
//! mode that overlaps the reference most is the reaction mode and stays:
//! the band tangent, as the OCI-NEB alignment reads it, or the search's
//! own mode. The point moves along every other negative mode, each to
//! its lower-energy side, and the index-1 search starts again there
//! seeded with the reaction mode. It maximizes along that mode and
//! minimizes along the rest, the high-index saddle dynamics of Yin,
//! Zhang, and Zhang, SIAM J. Sci. Comput. 41, A3576 (2019),
//! doi:10.1137/19M1253356, at index one.
//!
//! The solid-state dimer carries its own check on the generalized
//! coordinate of atoms and cell, [`crate::IndexCheck`].

use ndarray::{Array1, Array2, ArrayView1};
use rgsafemath_core::Interval;

use crate::eigensolve::faer_eigh;
use crate::error::SaddleError;
use crate::minmode::{FiniteDifference, PointSurface};
use crate::stats::Rng;

/// A curvature strictly below the negation of this value, in energy per
/// length squared, counts as a negative mode.
///
/// [`SaddleIndexCheck::negative_tol`] defaults to this tolerance, and
/// [`crate::LandscapeConfig`] passes [`SaddleIndexCheck::negative_tol`]
/// to both its child [`crate::IndexKSession`] legs and certification so
/// they share one threshold.
pub const NEGATIVE_CURVATURE_TOL: f64 = 1.0e-3;

pub(crate) fn counts_as_negative(curvature: f64, negative_tol: f64) -> bool {
    curvature < -negative_tol
}

/// Largest error of a forward difference that a certification allows for,
/// in units of the larger of [`SaddleIndexCheck::negative_tol`] and
/// [`SaddleIndexCheck::dr`]: 1 eV/Angstrom^2 at the defaults.
///
/// The curvature along a unit vector `u` is off by `dr / 2 T[u, u, u]`, so
/// the displacement times this factor allows for a third derivative of 2000
/// eV/Angstrom^3. A triple bond of depth `D = 9.9` eV and Morse parameter
/// `a = 2.69` per Angstrom has the third derivative `-D a^3` where its
/// curvature passes zero, `2^{3/2} D a^3 = 545` eV/Angstrom^3 along the
/// normalized displacement of both atoms. The threshold takes the place of
/// the displacement in units where a curvature is a large number.
const FORWARD_DOUBT: f64 = 1000.0;

/// Largest chance, over the draw of the start vectors, that a negative mode
/// overlaps them too little to be seen.
pub(crate) const MISSED_MODE: f64 = 1.0e-2;

/// Bound on the chance that `count` start vectors, with components uniform on
/// `[-1, 1]`, have overlaps with one unit vector whose root sum of squares is
/// at most `overlap`.
///
/// The density of one overlap is at most `1 / sqrt(2)`, since no section of
/// the unit cube through its centre has a volume above `sqrt(2)`: Ball, Proc.
/// Amer. Math. Soc. 97, 465 (1986), doi:10.1090/S0002-9939-1986-0840631-0.
/// The volume of the ball of that radius in `count` dimensions does the rest.
fn chance_of_overlap(overlap: f64, count: usize) -> f64 {
    let mut ball = if count.is_multiple_of(2) { 1.0 } else { 2.0 };
    for k in (2 + count % 2..=count).step_by(2) {
        ball *= std::f64::consts::TAU / k as f64;
    }
    ball * (overlap * std::f64::consts::FRAC_1_SQRT_2).powi(count.min(1000) as i32)
}

/// Controls of the saddle-index certification.
///
/// The defaults resolve the four lowest curvatures, and the first
/// non-negative one past every negative curvature found, to a Ritz
/// residual of 1e-2 with blocks of two forward-difference actions of
/// displacement 1e-3, within 100 actions. A curvature under
/// [`NEGATIVE_CURVATURE_TOL`] counts as negative. One that decides the
/// count is measured again with a central difference where the error of the
/// forward one could change its side. Lengths are the host's.
///
/// Non-exhaustive: start from [`SaddleIndexCheck::default`] and chain
/// the `with_*` setters.
///
/// ```
/// use rgsaddle::{SaddleEscape, SaddleIndexCheck};
///
/// let check = SaddleIndexCheck::default()
///     .with_block(3)
///     .with_escape(SaddleEscape::default().with_push(0.05));
/// assert_eq!(check.block, 3);
/// assert_eq!(check.escape.map(|e| e.push), Some(0.05));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SaddleIndexCheck {
    /// Vectors that enter the Krylov space per expansion. The space starts
    /// from as many, one of them pseudo-random at least.
    pub block: usize,
    /// Lowest curvatures resolved. The first non-negative curvature
    /// past every negative one is resolved as well.
    pub lowest: usize,
    /// Residual norm `|H u - θ u|` each resolved Ritz pair meets, in
    /// energy per length squared. A curvature closer to `-negative_tol`
    /// than its residual is refined until its sign is sure.
    pub residual_tol: f64,
    /// A curvature under `-negative_tol`, in energy per length squared,
    /// counts as negative.
    pub negative_tol: f64,
    /// Hessian actions one certification may spend, those that measure a
    /// curvature again included.
    pub max_actions: usize,
    /// Finite-difference displacement of the actions.
    pub dr: f64,
    /// Forward differences cost one gradient per action with the centre
    /// known, central differences two.
    ///
    /// With forward differences, every negative curvature and the first
    /// that is not negative are measured again with a central difference
    /// when they lie within 1000 times the larger of `negative_tol` and
    /// `dr` of the threshold. Each takes two gradients.
    pub difference: FiniteDifference,
    /// Seed of the pseudo-random start vectors.
    pub seed: u64,
    /// Push off a saddle of index two or more and search again. `None`,
    /// the default, reports the index and stops there.
    pub escape: Option<SaddleEscape>,
}

with_setters!(SaddleIndexCheck {
    with_block => block: val usize,
    with_lowest => lowest: val usize,
    with_residual_tol => residual_tol: val f64,
    with_negative_tol => negative_tol: val f64,
    with_max_actions => max_actions: val usize,
    with_dr => dr: val f64,
    with_difference => difference: val FiniteDifference,
    with_seed => seed: val u64,
    with_escape => escape: opt SaddleEscape,
});

impl Default for SaddleIndexCheck {
    fn default() -> Self {
        Self {
            block: 2,
            lowest: 4,
            residual_tol: 1e-2,
            negative_tol: NEGATIVE_CURVATURE_TOL,
            max_actions: 100,
            dr: 1e-3,
            difference: FiniteDifference::Forward,
            seed: 0x5add_1e00_0000_0001,
            escape: None,
        }
    }
}

impl SaddleIndexCheck {
    pub(crate) fn validate(&self) -> Result<(), SaddleError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !(self.block > 0
            && self.lowest > 0
            && self.max_actions >= self.block
            && positive(self.dr)
            && positive(self.residual_tol)
            && self.negative_tol.is_finite()
            && self.negative_tol >= 0.0)
        {
            return Err(SaddleError::Invalid(
                "saddle-index check needs a positive block, count, step and residual \
                 tolerance, an action budget of at least one block, and a finite \
                 non-negative curvature threshold"
                    .into(),
            ));
        }
        if let Some(escape) = &self.escape {
            escape.validate()?;
        }
        Ok(())
    }
}

/// Escape from a saddle of index two or more.
///
/// The point moves `push` (largest per-atom displacement, in the host's
/// length unit) along the extra negative modes, each to its
/// lower-energy side, and the index-1 search starts again there. The
/// second attempt pushes twice as far, the third four times, and so
/// on. The defaults push 0.1 and allow two attempts.
///
/// Non-exhaustive: start from [`SaddleEscape::default`] and chain the
/// `with_*` setters.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SaddleEscape {
    /// Largest per-atom displacement of the first push.
    pub push: f64,
    /// Pushes before a saddle of higher index is reported as it is.
    pub max_attempts: usize,
}

with_setters!(SaddleEscape {
    with_push => push: val f64,
    with_max_attempts => max_attempts: val usize,
});

impl Default for SaddleEscape {
    fn default() -> Self {
        Self {
            push: 0.1,
            max_attempts: 2,
        }
    }
}

impl SaddleEscape {
    fn validate(&self) -> Result<(), SaddleError> {
        if !(self.push.is_finite() && self.push > 0.0 && self.max_attempts > 0) {
            return Err(SaddleError::Invalid(
                "saddle escape needs a positive finite push and at least one attempt".into(),
            ));
        }
        Ok(())
    }

    /// Push length of attempt `attempt`, counted from zero.
    pub(crate) fn push_at(&self, attempt: usize) -> f64 {
        self.push * 2f64.powi(attempt.min(1000) as i32)
    }
}

/// The certified lowest curvatures of a converged point.
#[derive(Clone, Debug, PartialEq)]
pub struct SaddleIndex {
    /// Curvatures under `-negative_tol`: the saddle index, 1 for a
    /// first-order saddle.
    pub index: usize,
    /// Lowest Ritz values in ascending order, energy per length
    /// squared: every negative one and the first non-negative one, at
    /// least [`SaddleIndexCheck::lowest`] when the free space holds them.
    pub curvatures: Vec<f64>,
    /// Residual norms `|H u - θ u|` of those Ritz pairs.
    pub residuals: Vec<f64>,
    /// The index is settled: every listed pair met the residual tolerance,
    /// no residual reaches from a curvature that decides the index to the
    /// threshold, and another negative mode would overlap the start vectors
    /// less than all but 1 in 100 draws of them. A Krylov space that filled
    /// the free space settles it as well. The error of a forward difference
    /// leaves no curvature that decides the index in doubt. False when the
    /// action budget ran out first; the index then still bounds that of the
    /// symmetrized finite-difference Hessian from below.
    pub converged: bool,
    /// Surface evaluations of this certification.
    pub evaluations: usize,
}

/// Where one certification runs.
pub(crate) struct Probe<'a> {
    pub(crate) x: ArrayView1<'a, f64>,
    pub(crate) gradient: ArrayView1<'a, f64>,
    /// One entry per coordinate, true where the host holds it; empty
    /// for none.
    pub(crate) held: Vec<bool>,
    /// Directions off the free space, of any length.
    pub(crate) excluded: Vec<Array1<f64>>,
    /// Start vectors ahead of the pseudo-random ones.
    pub(crate) hints: Vec<Array1<f64>>,
}

/// A certificate and the Ritz vectors of its curvatures.
#[derive(Clone, Debug)]
pub(crate) struct Certificate {
    pub(crate) index: SaddleIndex,
    pub(crate) vectors: Vec<Array1<f64>>,
}

/// The coordinates not held, orthogonal to the excluded directions.
struct FreeSpace {
    held: Vec<bool>,
    basis: Vec<Array1<f64>>,
}

impl FreeSpace {
    fn new(held: Vec<bool>, excluded: Vec<Array1<f64>>) -> Self {
        let mut space = Self {
            held,
            basis: Vec::with_capacity(excluded.len()),
        };
        for mut v in excluded {
            space.zero_held(&mut v);
            if orthonormalize(&mut v, &space.basis) {
                space.basis.push(v);
            }
        }
        space
    }

    fn zero_held(&self, v: &mut Array1<f64>) {
        for (c, &held) in v.iter_mut().zip(&self.held) {
            if held {
                *c = 0.0;
            }
        }
    }

    fn project(&self, v: &mut Array1<f64>) {
        self.zero_held(v);
        for _ in 0..2 {
            for q in &self.basis {
                let c = q.dot(v);
                v.scaled_add(-c, q);
            }
        }
    }

    fn projected(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut v = v.clone();
        self.project(&mut v);
        v
    }

    fn dimension(&self) -> usize {
        let free = self.held.iter().filter(|&&h| !h).count();
        free.saturating_sub(self.basis.len())
    }
}

/// Orthonormalize `v` against `basis` in two passes. False when what
/// is left is under 1e-8 of where it started.
pub(crate) fn orthonormalize(v: &mut Array1<f64>, basis: &[Array1<f64>]) -> bool {
    orthonormalize_two(v, basis, &[])
}

/// Orthonormalize `v` against `basis` followed by `extra` in two passes.
/// False when what is left is under 1e-8 of where it started.
fn orthonormalize_two(v: &mut Array1<f64>, basis: &[Array1<f64>], extra: &[Array1<f64>]) -> bool {
    let start = v.dot(v).sqrt();
    if !(start.is_finite() && start > 0.0) {
        return false;
    }
    for _ in 0..2 {
        for b in basis.iter().chain(extra.iter()) {
            let c = b.dot(v);
            v.scaled_add(-c, b);
        }
    }
    let left = v.dot(v).sqrt();
    if left <= 1e-8 * start {
        return false;
    }
    *v /= left;
    true
}

/// Largest norm over consecutive coordinate triples; a trailing pair
/// or single coordinate counts as one more group.
pub(crate) fn largest_atom(v: ArrayView1<f64>) -> f64 {
    let n = v.len();
    (0..n)
        .step_by(3)
        .map(|i| (i..n.min(i + 3)).map(|k| v[k] * v[k]).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

fn checked(
    gradient: Array1<f64>,
    n: usize,
    what: &'static str,
) -> Result<Array1<f64>, SaddleError> {
    if gradient.len() != n {
        return Err(SaddleError::Shape(format!(
            "{what} has {} entries for {n} coordinates",
            gradient.len()
        )));
    }
    if !gradient.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite(what));
    }
    Ok(gradient)
}

/// `H v_k` at `x` for every direction in `directions`: uses
/// [`PointSurface::hessian_vectors_batch`] when the surface supplies analytic
/// actions, else packs all finite-difference geometries into one
/// [`PointSurface::eval_batch`] call and adds every evaluated row to `calls`.
/// The flag is false for a forward difference, whose error is of first order
/// in `dr`.
fn actions_batch<S: PointSurface>(
    check: &SaddleIndexCheck,
    surface: &S,
    x: ArrayView1<f64>,
    gradient: ArrayView1<f64>,
    directions: &[Array1<f64>],
    calls: &mut usize,
) -> Result<Vec<(Array1<f64>, bool)>, SaddleError> {
    if directions.is_empty() {
        return Ok(Vec::new());
    }
    let n = x.len();
    let m = directions.len();
    let mut dir_mat = Array2::zeros((m, n));
    for (k, v) in directions.iter().enumerate() {
        dir_mat.row_mut(k).assign(v);
    }
    if let Some(hvs) = surface.hessian_vectors_batch(x, dir_mat.view())? {
        if hvs.nrows() != m || hvs.ncols() != n {
            return Err(SaddleError::Shape(format!(
                "surface Hessian action batch has shape ({}, {}) for ({m}, {n})",
                hvs.nrows(),
                hvs.ncols()
            )));
        }
        let mut out = Vec::with_capacity(m);
        for k in 0..m {
            let row = checked(hvs.row(k).to_owned(), n, "surface Hessian action")?;
            out.push((row, true));
        }
        return Ok(out);
    }
    let dr = check.dr;
    match check.difference {
        FiniteDifference::Forward => {
            let mut pts = Array2::zeros((m, n));
            for (k, v) in directions.iter().enumerate() {
                for c in 0..n {
                    pts[(k, c)] = x[c] + (v[c] * dr);
                }
            }
            *calls += m;
            let evals = surface.eval_batch(pts.view())?;
            if evals.len() != m {
                return Err(SaddleError::Shape(format!(
                    "surface eval_batch returned {} rows for {m} geometries",
                    evals.len()
                )));
            }
            let mut out = Vec::with_capacity(m);
            for (_, g_plus) in evals {
                let forward = checked(g_plus, n, "certification gradient")?;
                out.push(((forward - gradient) / dr, false));
            }
            Ok(out)
        }
        FiniteDifference::Central => {
            let mut pts = Array2::zeros((2 * m, n));
            for (k, v) in directions.iter().enumerate() {
                for c in 0..n {
                    pts[(2 * k, c)] = x[c] + (v[c] * dr);
                    pts[(2 * k + 1, c)] = x[c] - (v[c] * dr);
                }
            }
            *calls += 2 * m;
            let evals = surface.eval_batch(pts.view())?;
            if evals.len() != 2 * m {
                return Err(SaddleError::Shape(format!(
                    "surface eval_batch returned {} rows for {} geometries",
                    evals.len(),
                    2 * m
                )));
            }
            let mut iter = evals.into_iter();
            let mut out = Vec::with_capacity(m);
            for _ in 0..m {
                let (_, g_plus) = iter.next().ok_or_else(|| {
                    SaddleError::Shape("missing forward row in central-difference batch".into())
                })?;
                let (_, g_minus) = iter.next().ok_or_else(|| {
                    SaddleError::Shape("missing backward row in central-difference batch".into())
                })?;
                let forward = checked(g_plus, n, "certification gradient")?;
                let backward = checked(g_minus, n, "certification gradient")?;
                out.push(((forward - backward) / (2.0 * dr), true));
            }
            Ok(out)
        }
    }
}

/// Orthonormal directions of the free space, each with the Hessian's image
/// of it.
#[derive(Default)]
pub(crate) struct Krylov {
    pub(crate) basis: Vec<Array1<f64>>,
    pub(crate) images: Vec<Array1<f64>>,
    /// False for the image of a forward difference.
    pub(crate) second_order: Vec<bool>,
}

impl Krylov {
    pub(crate) fn push(
        &mut self,
        direction: Array1<f64>,
        (image, second_order): (Array1<f64>, bool),
    ) {
        self.basis.push(direction);
        self.images.push(image);
        self.second_order.push(second_order);
    }

    /// The symmetrized operator on the space. Two directions of which one
    /// has an image of second order take the element of that image, so the
    /// error of first order stays among the other directions.
    pub(crate) fn projected(&self) -> Array2<f64> {
        let m = self.basis.len();
        let mut t = Array2::zeros((m, m));
        for i in 0..m {
            for j in 0..=i {
                let of_j = self.basis[i].dot(&self.images[j]);
                let of_i = self.basis[j].dot(&self.images[i]);
                let value = match (self.second_order[i], self.second_order[j]) {
                    (true, false) => of_i,
                    (false, true) => of_j,
                    _ => 0.5 * (of_j + of_i),
                };
                t[(i, j)] = value;
                t[(j, i)] = value;
            }
        }
        t
    }

    /// The vector `w` with `x . v = x . w` for every eigenvector `x` of
    /// curvature `mu`, given the Ritz pairs `(theta, y)` of the space and a
    /// start vector `v` in it. The length of `w` is the largest overlap with
    /// `v` that such an `x` of unit length can have.
    ///
    /// An eigenvector `x` has `x . u_i = x . r_i / (mu - theta_i)` with every
    /// Ritz vector `u_i` of residual `r_i`, since the Hessian is symmetric.
    /// Hence `w = sum_i (u_i . v) r_i / (mu - theta_i)`, which is also the
    /// residual of the Galerkin solution of `(mu - H) z = v` in the space, so
    /// the space grows along it. The first `found` pairs are left out for an
    /// `x` that is orthogonal to them.
    fn unseen_part(
        &self,
        v: &Array1<f64>,
        (theta, y): (&Array1<f64>, &Array2<f64>),
        mu: f64,
        found: usize,
    ) -> Array1<f64> {
        let start: Array1<f64> = self.basis.iter().map(|q| q.dot(v)).collect();
        let mut weights = y.t().dot(&start);
        for (i, (weight, &value)) in weights.iter_mut().zip(theta).enumerate() {
            *weight = if i < found {
                0.0
            } else {
                *weight / (mu - value)
            };
        }
        let mut w = Array1::zeros(v.len());
        for (&weight, image) in y.dot(&weights).iter().zip(&self.images) {
            w.scaled_add(weight, image);
        }
        // The residuals of the symmetrized operator have no part in the
        // space. What finite differences leave there is their error.
        for q in &self.basis {
            let c = q.dot(&w);
            w.scaled_add(-c, q);
        }
        w
    }

    /// Bound on the chance, over the draw of `starts`, that an eigenvector
    /// with a curvature of `threshold` or less is missing from the found
    /// pairs, and the directions that lower it, best first. `copies` has how
    /// often each negative curvature is found.
    ///
    /// The overlap with a start vector that hides an eigenvector is largest
    /// near the threshold. Another copy of a curvature that is found already
    /// is orthogonal to the found pairs. Each copy found takes one of the
    /// start vectors, so past the second only the last one is left to show
    /// the next.
    pub(crate) fn chance_of_a_miss(
        &self,
        starts: &[Array1<f64>],
        pairs: (&Array1<f64>, &Array2<f64>),
        threshold: f64,
        copies: &[usize],
    ) -> (f64, Vec<Array1<f64>>) {
        let mut worst = (0.0, Vec::new());
        let negative = copies.len();
        let found = pairs.0.iter().zip(copies).map(|(&curvature, &copies)| {
            let left = if copies > 1 { 1 } else { starts.len() };
            (curvature, negative, left)
        });
        for (curvature, found, count) in found.chain([(threshold, 0, starts.len())]) {
            let mut parts: Vec<(f64, Array1<f64>)> = starts
                .iter()
                .map(|v| self.unseen_part(v, pairs, curvature, found))
                .map(|w| (w.dot(&w), w))
                .collect();
            let overlap = parts.iter().map(|(square, _)| square).sum::<f64>().sqrt();
            // A Ritz value on the curvature itself bounds nothing.
            let chance = if overlap.is_finite() {
                chance_of_overlap(overlap, count)
            } else {
                f64::INFINITY
            };
            if chance > worst.0 {
                parts.sort_by(|a, b| b.0.total_cmp(&a.0));
                worst = (chance, parts.into_iter().map(|(_, w)| w).collect());
            }
        }
        worst
    }

    /// The directions whose image has an error of first order.
    pub(crate) fn rough(&self) -> impl Iterator<Item = usize> {
        (0..self.basis.len()).filter(|&k| !self.second_order[k])
    }

    /// Weight of the rough directions in the unit vector with the
    /// components `y`. The curvature along it has that part of their error.
    pub(crate) fn rough_weight(&self, y: ArrayView1<f64>) -> f64 {
        self.rough().map(|k| y[k] * y[k]).sum()
    }

    /// Turn the rough directions among themselves, and their images with
    /// them, until one of them points along the part of `y` that they span.
    /// Returns its place. That part is not zero.
    ///
    /// This is the Householder reflection `1 - h h' / (1 + |f_p|)` with
    /// `h = f + sign(f_p) e_p`, where `f` is that part at unit length and
    /// `p` its largest component.
    pub(crate) fn turn(&mut self, y: ArrayView1<f64>) -> usize {
        let length = self.rough_weight(y).sqrt();
        let mut h: Vec<(usize, f64)> = self.rough().map(|k| (k, y[k] / length)).collect();
        let mut largest = 0;
        for (i, (_, component)) in h.iter().enumerate() {
            if component.abs() > h[largest].1.abs() {
                largest = i;
            }
        }
        let (place, component) = h[largest];
        h[largest].1 += component.signum();
        let scale = 1.0 / (1.0 + component.abs());
        for vectors in [&mut self.basis, &mut self.images] {
            let mut sum = Array1::zeros(vectors[place].len());
            for &(k, component) in &h {
                sum.scaled_add(component, &vectors[k]);
            }
            for &(k, component) in &h {
                vectors[k].scaled_add(-scale * component, &sum);
            }
        }
        place
    }
}

/// Block Lanczos on the free coordinates of `probe`.
pub(crate) fn certify<S: PointSurface>(
    check: &SaddleIndexCheck,
    surface: &S,
    probe: Probe<'_>,
) -> Result<Certificate, SaddleError> {
    settle(check, surface, probe, usize::MAX)
}

/// [`certify`], where the residuals have to meet the tolerance only within
/// the first `patience` actions. Past those the index alone has to be
/// settled.
pub(crate) fn settle<S: PointSurface>(
    check: &SaddleIndexCheck,
    surface: &S,
    probe: Probe<'_>,
    patience: usize,
) -> Result<Certificate, SaddleError> {
    let n = probe.x.len();
    if probe.gradient.len() != n
        || (!probe.held.is_empty() && probe.held.len() != n)
        || probe.excluded.iter().any(|v| v.len() != n)
        || probe.hints.iter().any(|v| v.len() != n)
    {
        return Err(SaddleError::Shape(
            "saddle-index probe vectors must match the position".into(),
        ));
    }
    let mut held = if probe.held.is_empty() {
        vec![false; n]
    } else {
        probe.held
    };
    let mut rng = Rng::new(check.seed);
    let mut calls = 0;
    // A host that zeroes the gradient of atoms it fixes, without saying
    // so, leaves those coordinates exactly zero in the gradient and in
    // every action, while the symmetrized projection would still couple
    // them to the free block. One forward difference along those
    // coordinates alone tells them from free ones that are zero here.
    let loaded = probe
        .gradient
        .iter()
        .zip(&held)
        .any(|(g, &h)| !h && *g != 0.0);
    if loaded {
        let candidates: Vec<usize> = (0..n)
            .filter(|&i| !held[i] && probe.gradient[i] == 0.0)
            .collect();
        if !candidates.is_empty() {
            let mut v = Array1::zeros(n);
            for &i in &candidates {
                v[i] = 2.0 * rng.uniform() - 1.0;
            }
            let forward = SaddleIndexCheck {
                difference: FiniteDifference::Forward,
                ..*check
            };
            let (a, _) =
                actions_batch(&forward, surface, probe.x, probe.gradient, &[v], &mut calls)?
                    .pop()
                    .ok_or_else(|| SaddleError::Solver("empty frozen-probe batch".into()))?;
            for &i in &candidates {
                held[i] = a[i] == 0.0;
            }
        }
    }
    let space = FreeSpace::new(held, probe.excluded);
    let doubt = FORWARD_DOUBT * check.negative_tol.max(check.dr);
    // From the first doubt on, the space grows by one central difference at
    // a time.
    let mut check = *check;
    let mut remeasured = false;
    let mut spent = 0;
    let mut krylov = Krylov::default();
    let mut fresh: Vec<Array1<f64>> = probe.hints.into_iter().take(check.block).collect();
    let hints: Vec<Array1<f64>> = fresh
        .iter()
        .map(|hint| {
            let hint = space.projected(hint);
            let length = hint.dot(&hint).sqrt();
            hint / length
        })
        .collect();
    let mut starts: Vec<Array1<f64>> = Vec::new();
    while fresh.len() < check.block || starts.is_empty() {
        fresh.push((0..n).map(|_| 2.0 * rng.uniform() - 1.0).collect());
        starts.push(space.projected(&fresh[fresh.len() - 1]));
    }
    loop {
        let before = krylov.basis.len();
        let mut batch_dirs: Vec<Array1<f64>> = Vec::new();
        for mut v in fresh.drain(..) {
            if spent + batch_dirs.len() >= check.max_actions {
                break;
            }
            space.project(&mut v);
            if !orthonormalize_two(&mut v, &krylov.basis, &batch_dirs) {
                continue;
            }
            batch_dirs.push(v);
        }
        if !batch_dirs.is_empty() {
            let images = actions_batch(
                &check,
                surface,
                probe.x,
                probe.gradient,
                &batch_dirs,
                &mut calls,
            )?;
            spent += batch_dirs.len();
            for (v, mut image) in batch_dirs.into_iter().zip(images) {
                space.project(&mut image.0);
                krylov.push(v, image);
            }
        }
        let m = krylov.basis.len();
        let stuck = m == before && !std::mem::take(&mut remeasured);
        if m == 0 {
            return Ok(Certificate {
                index: SaddleIndex {
                    index: 0,
                    curvatures: Vec::new(),
                    residuals: Vec::new(),
                    converged: true,
                    evaluations: calls,
                },
                vectors: Vec::new(),
            });
        }
        // The projected matrix is solved once per expansion and grows to
        // `max_actions`. Jacobi at that order costs more than the actions of a
        // cheap surface.
        let (theta, y) = faer_eigh(&krylov.projected())?;
        let negative = theta.iter().filter(|&&v| v < -check.negative_tol).count();
        let target = check.lowest.max(negative + 1);
        let want = m.min(target);
        let keep = m.min(want + check.block);
        let mut vectors = Vec::with_capacity(keep);
        let mut residuals = Vec::with_capacity(keep);
        let mut residual_vectors = Vec::with_capacity(keep);
        for c in 0..keep {
            let mut u = Array1::zeros(n);
            let mut au = Array1::zeros(n);
            for k in 0..m {
                u.scaled_add(y[(k, c)], &krylov.basis[k]);
                au.scaled_add(y[(k, c)], &krylov.images[k]);
            }
            let r = au - &(&u * theta[c]);
            residuals.push(r.dot(&r).sqrt());
            vectors.push(u);
            residual_vectors.push(r);
        }
        let tolerance = if spent < patience {
            check.residual_tol
        } else {
            f64::INFINITY
        };
        let met = m >= target && residuals[..want].iter().all(|r| *r <= tolerance);
        let full = m >= space.dimension();
        let settled = met || full;
        let undecided = |c: usize| {
            let eigenvalue = Interval::point(theta[c]).inflate(residuals[c]);
            eigenvalue.lo <= -check.negative_tol && -check.negative_tol <= eigenvalue.hi
        };
        // The first of the curvatures that decide the count which the error
        // of the forward differences could carry across the threshold.
        let doubtful = (0..want.min(negative + 1)).find(|&c| {
            let rough = krylov.rough_weight(y.column(c));
            rough > f64::EPSILON && (theta[c] + check.negative_tol).abs() < rough * doubt
        });
        if let Some(c) = doubtful
            && settled
            && spent < check.max_actions
        {
            check.difference = FiniteDifference::Central;
            check.block = 1;
            let k = krylov.turn(y.column(c));
            let v = krylov.basis[k].clone();
            let mut image =
                actions_batch(&check, surface, probe.x, probe.gradient, &[v], &mut calls)?
                    .pop()
                    .ok_or_else(|| SaddleError::Solver("empty central remeasure batch".into()))?;
            spent += 1;
            space.project(&mut image.0);
            (krylov.images[k], krylov.second_order[k]) = image;
            remeasured = true;
            continue;
        }
        let mut certain = full;
        let mut unseen = Vec::new();
        if met && !full && doubtful.is_none() {
            // A negative curvature repeated as often as there are start
            // vectors may have more copies than they can show. A hint shows
            // one of the curvature it belongs to.
            let mut saturated = false;
            let copies: Vec<usize> = (0..negative)
                .map(|i| {
                    let same: Vec<usize> = (0..negative)
                        .filter(|&j| (theta[i] - theta[j]).abs() <= residuals[i] + residuals[j])
                        .collect();
                    let hinted = hints
                        .iter()
                        .filter(|hint| {
                            same.iter()
                                .map(|&j| vectors[j].dot(*hint).powi(2))
                                .sum::<f64>()
                                > 0.5
                        })
                        .count();
                    saturated |= same.len() >= starts.len() + hinted;
                    same.len()
                })
                .collect();
            if saturated && spent < check.max_actions {
                fresh.push((0..n).map(|_| 2.0 * rng.uniform() - 1.0).collect());
                starts.push(space.projected(&fresh[0]));
                continue;
            }
            let (chance, directions) =
                krylov.chance_of_a_miss(&starts, (&theta, &y), -check.negative_tol, &copies);
            certain = !(0..want.min(negative + 1)).any(undecided) && chance <= MISSED_MODE;
            if chance > MISSED_MODE {
                unseen = directions;
            }
        }
        if certain || stuck || spent >= check.max_actions {
            vectors.truncate(want);
            residuals.truncate(want);
            return Ok(Certificate {
                index: SaddleIndex {
                    index: negative,
                    curvatures: theta.iter().take(want).copied().collect(),
                    residuals,
                    converged: certain && doubtful.is_none(),
                    evaluations: calls,
                },
                vectors,
            });
        }
        let (open, rest): (Vec<usize>, Vec<usize>) = (0..keep).partition(|&c| {
            c < want && (residuals[c] > tolerance || (c <= negative && undecided(c)))
        });
        let rest = rest.into_iter().filter(|&c| c >= want);
        fresh = open
            .into_iter()
            .map(|c| residual_vectors[c].clone())
            .chain(unseen)
            .chain(rest.map(|c| residual_vectors[c].clone()))
            .take(check.block)
            .collect();
        while fresh.len() < check.block {
            fresh.push((0..n).map(|_| 2.0 * rng.uniform() - 1.0).collect());
        }
    }
}

/// [`certify`] off the excluded modes of `surface`. `gradient` belongs to
/// `x`, `mode` joins the start vectors, and `held` has one entry per
/// coordinate or none.
pub(crate) fn certify_free<S: PointSurface>(
    check: &SaddleIndexCheck,
    surface: &S,
    x: ArrayView1<f64>,
    mut gradient: Array1<f64>,
    mode: Option<ArrayView1<f64>>,
    held: Vec<bool>,
) -> Result<Certificate, SaddleError> {
    for (g, &h) in gradient.iter_mut().zip(&held) {
        if h {
            *g = 0.0;
        }
    }
    let rows = surface.excluded_modes(x)?;
    if rows.nrows() > 0 && rows.ncols() != x.len() {
        return Err(SaddleError::Shape(
            "excluded modes must match the position".into(),
        ));
    }
    certify(
        check,
        surface,
        Probe {
            x,
            gradient: gradient.view(),
            held,
            excluded: rows.outer_iter().map(|r| r.to_owned()).collect(),
            hints: mode.map(|m| vec![m.to_owned()]).unwrap_or_default(),
        },
    )
}

/// Where the escape starts the index-1 search again.
pub(crate) struct Push {
    pub(crate) start: Array1<f64>,
    pub(crate) reaction: Array1<f64>,
    pub(crate) evaluations: usize,
}

/// Move `x` by `push` along the negative modes of `certificate` other
/// than the one closest to `reference`, each to its lower-energy side.
/// `None` below index two.
pub(crate) fn escape_push<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    certificate: &Certificate,
    reference: ArrayView1<f64>,
    push: f64,
) -> Result<Option<Push>, SaddleError> {
    let k = certificate.index.index.min(certificate.vectors.len());
    if k < 2 {
        return Ok(None);
    }
    let negative = &certificate.vectors[..k];
    let mut reaction = 0;
    let mut best = f64::NEG_INFINITY;
    for (j, u) in negative.iter().enumerate() {
        let overlap = u.dot(&reference).abs();
        if overlap > best {
            best = overlap;
            reaction = j;
        }
    }
    let mut direction = Array1::zeros(x.len());
    let mut evaluations = 0;
    for (j, u) in negative.iter().enumerate() {
        let scale = largest_atom(u.view());
        if j == reaction || scale.is_nan() || scale <= 0.0 {
            continue;
        }
        let step = u * (push / scale);
        let (up, _) = surface.eval((&x + &step).view())?;
        let (down, _) = surface.eval((&x - &step).view())?;
        evaluations += 2;
        if !(up.is_finite() && down.is_finite()) {
            return Err(SaddleError::NonFinite("escape probe energy"));
        }
        direction.scaled_add(if down < up { -1.0 } else { 1.0 }, u);
    }
    let length = largest_atom(direction.view());
    if length.is_nan() || length <= 0.0 {
        return Ok(None);
    }
    direction *= push / length;
    Ok(Some(Push {
        start: &x + &direction,
        reaction: negative[reaction].clone(),
        evaluations,
    }))
}

/// Run the saddle index certification and retain its Ritz mode vectors.
pub(crate) fn saddle_index_certificate<S: PointSurface>(
    check: &SaddleIndexCheck,
    surface: &S,
    x: ArrayView1<f64>,
    gradient: Option<ArrayView1<f64>>,
    mode: Option<ArrayView1<f64>>,
    fixed: &[bool],
) -> Result<Certificate, SaddleError> {
    check.validate()?;
    let n = x.len();
    if n == 0 || !x.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::Invalid(
            "saddle index needs a nonempty finite position".into(),
        ));
    }
    if !fixed.is_empty() && 3 * fixed.len() != n {
        return Err(SaddleError::Shape(format!(
            "fixed-atom mask has {} entries for {n} coordinates",
            fixed.len()
        )));
    }
    if mode.is_some_and(|m| m.len() != n) {
        return Err(SaddleError::Shape("mode must match the position".into()));
    }
    let held: Vec<bool> = if fixed.iter().any(|&f| f) {
        (0..n).map(|k| fixed[k / 3]).collect()
    } else {
        Vec::new()
    };
    let mut calls = 0;
    let gradient = match gradient {
        Some(g) => checked(g.to_owned(), n, "gradient")?,
        None => {
            calls += 1;
            checked(surface.eval(x)?.1, n, "gradient")?
        }
    };
    let mut certificate = certify_free(check, surface, x, gradient, mode, held)?;
    certificate.index.evaluations += calls;
    Ok(certificate)
}

/// Certify the saddle index of `x`: the count of curvatures under
/// `-check.negative_tol` on the free coordinates.
///
/// `gradient` is the energy gradient at `x` when the host has it; one
/// surface evaluation finds it otherwise. `mode`, the search's own mode
/// when there is one, joins the pseudo-random start vectors. `fixed`
/// holds one entry per atom (`x` is `3N` long), true for an atom that
/// does not move, or is empty. The directions of
/// [`PointSurface::excluded_modes`] are left out as well, and so is a
/// coordinate that is exactly zero in the gradient and in every action
/// of the first block, as a host that zeroes the force on its fixed
/// atoms leaves it. A surface with [`PointSurface::hessian_vector`]
/// supplies the actions itself. The escape of `check` is not read.
///
/// `x` is the flat `3N` position in Angstrom, `gradient` is in eV/Angstrom,
/// and the curvatures returned are in eV/Angstrom^2.
///
/// # Errors
///
/// [`SaddleError::Invalid`] when `check` fails its validation (a zero block or
/// count, a non-positive or non-finite step or residual tolerance, a budget
/// below one block, or a negative or non-finite curvature threshold) or `x` is
/// empty or not finite; [`SaddleError::Shape`] when `fixed` is not empty and
/// does not hold `x.len() / 3` entries, or `mode`, a supplied gradient or an
/// excluded mode differs in length from `x`; [`SaddleError::NonFinite`] for a
/// non-finite gradient or action; and the errors of `surface`.
///
/// ```
/// use ndarray::{Array1, ArrayView1, array};
/// use rgsaddle::{PointSurface, SaddleError, SaddleIndexCheck, saddle_index};
///
/// /// Two double wells and a harmonic z: a maximum in the x-y plane
/// /// at the origin, index 2.
/// struct Wells;
/// impl PointSurface for Wells {
///     fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
///         let (a, b, c) = (x[0], x[1], x[2]);
///         let e = (a.powi(4) - 2.0 * a * a) / 4.0 + (b.powi(4) - b * b) / 4.0 + c * c / 2.0;
///         Ok((e, array![a.powi(3) - a, b.powi(3) - 0.5 * b, c]))
///     }
/// }
///
/// let check = SaddleIndexCheck::default();
/// let top = saddle_index(&check, &Wells, array![0.0, 0.0, 0.0].view(), None, None, &[])?;
/// assert_eq!(top.index, 2);
/// assert!((top.curvatures[0] + 1.0).abs() < 1e-2);
/// assert!((top.curvatures[1] + 0.5).abs() < 1e-2);
/// let side = saddle_index(&check, &Wells, array![0.0, 0.5f64.sqrt(), 0.0].view(), None, None, &[])?;
/// assert_eq!(side.index, 1);
/// # Ok::<(), SaddleError>(())
/// ```
pub fn saddle_index<S: PointSurface>(
    check: &SaddleIndexCheck,
    surface: &S,
    x: ArrayView1<f64>,
    gradient: Option<ArrayView1<f64>>,
    mode: Option<ArrayView1<f64>>,
    fixed: &[bool],
) -> Result<SaddleIndex, SaddleError> {
    saddle_index_certificate(check, surface, x, gradient, mode, fixed).map(|c| c.index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{ArrayView2, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// `(a^4 - 2a^2)/4 + (b^4 - 2 c b^2)/4 + z^2/2`: index 2 at the
    /// origin, index 1 at `(0, ±sqrt c, 0)` and `(±1, 0, 0)`.
    struct Wells {
        c: f64,
        calls: AtomicUsize,
    }

    impl PointSurface for Wells {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let (a, b, z) = (x[0], x[1], x[2]);
            let c = self.c;
            let e =
                (a.powi(4) - 2.0 * a * a) / 4.0 + (b.powi(4) - 2.0 * c * b * b) / 4.0 + z * z / 2.0;
            Ok((e, array![a.powi(3) - a, b.powi(3) - c * b, z]))
        }
    }

    fn wells() -> Wells {
        Wells {
            c: 0.5,
            calls: AtomicUsize::new(0),
        }
    }

    #[test]
    fn the_double_well_top_is_index_two_and_its_sides_index_one() {
        let surface = wells();
        let check = SaddleIndexCheck::default();
        let cases = [
            (array![0.0, 0.0, 0.0], 2, vec![-1.0, -0.5, 1.0]),
            (array![0.0, 0.5f64.sqrt(), 0.0], 1, vec![-1.0, 1.0, 1.0]),
            (array![1.0, 0.0, 0.0], 1, vec![-0.5, 1.0, 2.0]),
            (array![1.0, 0.5f64.sqrt(), 0.0], 0, vec![1.0, 1.0, 2.0]),
        ];
        for (x, index, curvatures) in cases {
            surface.calls.store(0, Ordering::Relaxed);
            let found = saddle_index(&check, &surface, x.view(), None, None, &[]).unwrap();
            assert_eq!(found.index, index, "{x}: {found:?}");
            assert!(found.converged);
            assert_eq!(found.curvatures.len(), 3);
            for (got, want) in found.curvatures.iter().zip(&curvatures) {
                assert!((got - want).abs() < 5e-3, "{x}: {got} against {want}");
            }
            assert_eq!(found.evaluations, surface.calls.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn a_symmetric_mode_alone_still_finds_the_hidden_negative_mode() {
        let surface = wells();
        let check = SaddleIndexCheck::default().with_block(1);
        let mode = array![1.0, 0.0, 0.0];
        let found = saddle_index(
            &check,
            &surface,
            array![0.0, 0.0, 0.0].view(),
            None,
            Some(mode.view()),
            &[],
        )
        .unwrap();
        assert_eq!(found.index, 2, "{found:?}");
    }

    #[test]
    fn fixed_coordinates_and_host_zeroed_ones_are_left_out() {
        // Six coordinates: the wells on the first three and a second
        // copy of a, coupled to the first, that the host fixes.
        struct Coupled {
            zero_fixed: bool,
        }
        impl PointSurface for Coupled {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                let (a, b, z, p) = (x[0], x[1], x[2], x[3]);
                let e = (a.powi(4) - 2.0 * a * a) / 4.0
                    + (b.powi(4) - b * b) / 4.0
                    + z * z / 2.0
                    + 4.0 * (a - p).powi(2)
                    + 2.0 * (x[4] * x[4] + x[5] * x[5]);
                let mut g = array![
                    a.powi(3) - a + 8.0 * (a - p),
                    b.powi(3) - 0.5 * b,
                    z,
                    -8.0 * (a - p),
                    4.0 * x[4],
                    4.0 * x[5]
                ];
                if self.zero_fixed {
                    g[3] = 0.0;
                    g[4] = 0.0;
                    g[5] = 0.0;
                }
                Ok((e, g))
            }
        }
        let check = SaddleIndexCheck::default();
        let x = array![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // With the second atom held, a sees 3 a^2 - 1 + 8 = 7 at the
        // origin and only b is negative.
        let masked = saddle_index(
            &check,
            &Coupled { zero_fixed: false },
            x.view(),
            None,
            None,
            &[false, true],
        )
        .unwrap();
        assert_eq!(masked.index, 1, "{masked:?}");
        assert!((masked.curvatures[0] + 0.5).abs() < 5e-3);
        // Off the origin the gradient is loaded, so the host's zeros
        // read as held coordinates without a mask.
        let off = array![0.01, 0.02, 0.01, 0.0, 0.0, 0.0];
        let zeroed = saddle_index(
            &check,
            &Coupled { zero_fixed: true },
            off.view(),
            None,
            None,
            &[],
        )
        .unwrap();
        let masked_off = saddle_index(
            &check,
            &Coupled { zero_fixed: false },
            off.view(),
            None,
            None,
            &[false, true],
        )
        .unwrap();
        assert_eq!(zeroed.index, 1, "{zeroed:?}");
        assert_eq!(zeroed.index, masked_off.index);
        for (a, b) in zeroed.curvatures.iter().zip(&masked_off.curvatures) {
            assert!((a - b).abs() < 5e-3, "{a} against {b}");
        }
    }

    #[test]
    fn an_exhausted_budget_is_not_converged() {
        let surface = wells();
        let check = SaddleIndexCheck::default()
            .with_block(1)
            .with_max_actions(1)
            .with_residual_tol(1e-12);
        let found = saddle_index(
            &check,
            &surface,
            array![0.3, 0.1, 0.2].view(),
            None,
            None,
            &[],
        )
        .unwrap();
        assert!(!found.converged);
        assert_eq!(found.curvatures.len(), 1);
    }

    #[test]
    fn the_escape_push_keeps_the_mode_closest_to_the_reference() {
        let surface = wells();
        let check = SaddleIndexCheck::default();
        let x = array![0.0, 0.0, 0.0];
        let g = surface.eval(x.view()).unwrap().1;
        let certificate = certify(
            &check,
            &surface,
            Probe {
                x: x.view(),
                gradient: g.view(),
                held: Vec::new(),
                excluded: Vec::new(),
                hints: Vec::new(),
            },
        )
        .unwrap();
        assert_eq!(certificate.index.index, 2);
        let push = escape_push(
            &surface,
            x.view(),
            &certificate,
            array![1.0, 0.0, 0.0].view(),
            0.1,
        )
        .unwrap()
        .expect("index 2 pushes");
        assert!(push.reaction[0].abs() > 0.99, "{}", push.reaction);
        assert!((push.start[1].abs() - 0.1).abs() < 1e-4, "{}", push.start);
        assert!(push.start[0].abs() < 1e-4 && push.start[2].abs() < 1e-4);
        assert_eq!(push.evaluations, 2);
    }

    /// `c (x^3 / 3 - x y^2) + (x^2 + y^2)^2 / 4 - s (x^2 + y^2) / 2 + k z^2 / 2`.
    ///
    /// At the origin the Hessian is `diag(-s, -s, k)`, and a forward
    /// difference of displacement `dr` along a direction of the plane is off
    /// by the length `c dr`.
    struct Monkey {
        cubic: f64,
        shallow: f64,
        stiff: f64,
        own_action: bool,
        calls: AtomicUsize,
    }

    impl Monkey {
        fn new(cubic: f64, shallow: f64) -> Self {
            Self {
                cubic,
                shallow,
                stiff: 4.0,
                own_action: false,
                calls: AtomicUsize::new(0),
            }
        }

        /// The certificate at the origin and the gradients it took.
        fn index(&self, check: &SaddleIndexCheck, mode: Option<&Array1<f64>>) -> SaddleIndex {
            self.calls.store(0, Ordering::Relaxed);
            let origin = Array1::zeros(3);
            let mode = mode.map(|m| m.view());
            let found = saddle_index(check, self, origin.view(), None, mode, &[]).unwrap();
            assert_eq!(found.evaluations, self.calls.load(Ordering::Relaxed));
            found
        }
    }

    impl PointSurface for Monkey {
        fn eval(&self, r: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let (x, y, z) = (r[0], r[1], r[2]);
            let plane = x * x + y * y;
            let energy = self.cubic * (x * x * x / 3.0 - x * y * y) + plane * plane / 4.0
                - self.shallow * plane / 2.0
                + self.stiff * z * z / 2.0;
            let gradient = array![
                self.cubic * (x * x - y * y) + (plane - self.shallow) * x,
                -2.0 * self.cubic * x * y + (plane - self.shallow) * y,
                self.stiff * z
            ];
            Ok((energy, gradient))
        }

        fn hessian_vector(
            &self,
            r: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Option<Array1<f64>>, SaddleError> {
            assert!(r.iter().all(|c| *c == 0.0), "the origin is the only point");
            Ok(self.own_action.then(|| {
                array![
                    -self.shallow * v[0],
                    -self.shallow * v[1],
                    self.stiff * v[2]
                ]
            }))
        }
    }

    /// Start vectors in the plane of [`Monkey`], none first.
    fn plane_modes() -> Vec<Option<Array1<f64>>> {
        let turned = (0..8).map(|k| {
            let angle = f64::from(k) * std::f64::consts::FRAC_PI_4;
            Some(array![angle.cos(), angle.sin(), 0.0])
        });
        std::iter::once(None).chain(turned).collect()
    }

    #[test]
    fn cubic_terms_at_a_flat_point_make_no_negative_mode() {
        for cubic in [1.0, 100.0] {
            let surface = Monkey::new(cubic, 0.0);
            for seed in 0..8 {
                let check = SaddleIndexCheck::default().with_seed(seed);
                for mode in plane_modes() {
                    let found = surface.index(&check, mode.as_ref());
                    let case = format!("{cubic} {seed} {mode:?}: {found:?}");
                    assert_eq!(found.index, 0, "{case}");
                    assert!(found.converged, "{case}");
                    // What is left is the quartic term, dr^2.
                    assert!(found.curvatures[0].abs() < 2e-6, "{case}");
                }
            }
        }
    }

    #[test]
    fn cubic_terms_hide_no_shallow_pair_of_negative_modes() {
        // A forward difference is off by 0.1, twenty times the curvature.
        let surface = Monkey::new(100.0, 0.005);
        for seed in 0..8 {
            let check = SaddleIndexCheck::default().with_seed(seed);
            for mode in plane_modes() {
                let found = surface.index(&check, mode.as_ref());
                let case = format!("{seed} {mode:?}: {found:?}");
                assert_eq!(found.index, 2, "{case}");
                assert!(found.converged, "{case}");
                for curvature in &found.curvatures[..2] {
                    assert!((curvature + 0.005).abs() < 2e-6, "{case}");
                }
            }
        }
    }

    #[test]
    fn only_a_curvature_in_doubt_is_measured_again() {
        let check = SaddleIndexCheck::default();
        // The gradient and one forward difference for each of the three
        // coordinates.
        let forward = 4;
        // Both negative curvatures and the third one are far from zero.
        let steep = Monkey::new(1.0, 5.0).index(&check, None);
        assert_eq!((steep.index, steep.evaluations), (2, forward));
        // Each mode of the pair takes two gradients.
        let shallow = Monkey::new(1.0, 0.5).index(&check, None);
        assert_eq!((shallow.index, shallow.evaluations), (2, forward + 4));
        // So does the lowest curvature of a minimum.
        let bowl = Monkey::new(1.0, -0.5).index(&check, None);
        assert_eq!((bowl.index, bowl.evaluations), (0, forward + 2));
        let deep = Monkey::new(1.0, -5.0).index(&check, None);
        assert_eq!((deep.index, deep.evaluations), (0, forward));

        // An action of the surface and a central difference have no error of
        // first order.
        let mut own = Monkey::new(100.0, 0.005);
        own.own_action = true;
        let found = own.index(&check, None);
        assert_eq!((found.index, found.evaluations), (2, 1));
        let central = check.with_difference(FiniteDifference::Central);
        let found = Monkey::new(100.0, 0.005).index(&central, None);
        assert_eq!((found.index, found.evaluations), (2, 7));
    }

    #[test]
    fn a_count_that_is_not_confirmed_is_not_converged() {
        // Three actions fill the space, and none is left for the doubt.
        let check = SaddleIndexCheck::default().with_max_actions(3);
        let found = Monkey::new(100.0, 0.0).index(&check, None);
        assert!(!found.converged, "{found:?}");
        let steep = Monkey::new(1.0, 5.0).index(&check, None);
        assert!(steep.converged, "{steep:?}");
    }

    /// `-s q0^2 / 2 + sum_i k_i q_i^2 / 2 + c q0^2 sum_i q_i / 2` for
    /// `i = 1..n`, in coordinates `q = x - 2 w (w . x)` with the unit vector
    /// `w` of equal components.
    ///
    /// At the origin `q0` is a mode of curvature `-s`. A forward difference
    /// along it has the image `dr c / 2` along every other mode, which
    /// tilts the mode and pushes its curvature down.
    struct Tilted {
        shallow: f64,
        cubic: f64,
        stiff: Vec<f64>,
    }

    impl Tilted {
        fn reflect(v: ArrayView1<f64>) -> Array1<f64> {
            let shift = 2.0 * v.sum() / v.len() as f64;
            v.mapv(|c| c - shift)
        }
    }

    impl PointSurface for Tilted {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let q = Self::reflect(x);
            let soft = 0.5 * q[0] * q[0];
            let mut slope = Array1::zeros(q.len());
            slope[0] = -self.shallow * q[0];
            let mut energy = -self.shallow * soft;
            for (i, &k) in (1..).zip(&self.stiff) {
                energy += 0.5 * k * q[i] * q[i] + self.cubic * soft * q[i];
                slope[0] += self.cubic * q[0] * q[i];
                slope[i] = k * q[i] + self.cubic * soft;
            }
            Ok((energy, Self::reflect(slope.view())))
        }
    }

    #[test]
    fn a_mode_tilted_by_cubic_terms_is_measured_again() {
        let stiff: Vec<f64> = (0..29).map(|i| 0.5 * 1.18_f64.powi(i)).collect();
        let origin = Array1::zeros(30);
        let mut mode = Array1::zeros(30);
        mode[0] = 1.0;
        let mode = Tilted::reflect(mode.view());
        for (shallow, index) in [(0.0, 0), (0.02, 1)] {
            for cubic in [20.0, 400.0] {
                let surface = Tilted {
                    shallow,
                    cubic,
                    stiff: stiff.clone(),
                };
                for seed in 0..8 {
                    let check = SaddleIndexCheck::default().with_seed(seed);
                    for hint in [None, Some(mode.view())] {
                        let found =
                            saddle_index(&check, &surface, origin.view(), None, hint, &[]).unwrap();
                        let case = format!("{cubic} {seed} {found:?}");
                        assert_eq!(found.index, index, "{case}");
                        assert!(found.converged, "{case}");
                        assert!(
                            (found.curvatures[0] + shallow).abs() < check.negative_tol,
                            "{case}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_checks_are_refused() {
        let surface = wells();
        let x = array![0.0, 0.0, 0.0];
        for check in [
            SaddleIndexCheck::default().with_block(0),
            SaddleIndexCheck::default().with_lowest(0),
            SaddleIndexCheck::default().with_max_actions(1),
            SaddleIndexCheck::default().with_dr(0.0),
            SaddleIndexCheck::default().with_residual_tol(f64::NAN),
            SaddleIndexCheck::default().with_negative_tol(-1.0),
            SaddleIndexCheck::default().with_escape(SaddleEscape::default().with_push(0.0)),
            SaddleIndexCheck::default().with_escape(SaddleEscape::default().with_max_attempts(0)),
        ] {
            assert!(matches!(
                saddle_index(&check, &surface, x.view(), None, None, &[]),
                Err(SaddleError::Invalid(_))
            ));
        }
        assert!(matches!(
            saddle_index(
                &SaddleIndexCheck::default(),
                &surface,
                x.view(),
                None,
                None,
                &[true, false]
            ),
            Err(SaddleError::Shape(_))
        ));
    }

    #[test]
    fn block_lanczos_batches_surface_and_hvp_calls_with_exact_parity() {
        struct BatchedQuad {
            diag: Vec<f64>,
            analytic: bool,
            eval_calls: AtomicUsize,
            batch_calls: AtomicUsize,
            batch_rows: AtomicUsize,
            hvp_batch_calls: AtomicUsize,
            hvp_batch_dirs: AtomicUsize,
        }

        impl PointSurface for BatchedQuad {
            fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
                self.eval_calls.fetch_add(1, Ordering::Relaxed);
                let mut e = 0.0;
                let mut g = Array1::zeros(x.len());
                for (i, &d) in self.diag.iter().enumerate() {
                    e += 0.5 * d * x[i] * x[i];
                    g[i] = d * x[i];
                }
                Ok((e, g))
            }

            fn eval_batch(
                &self,
                points: ArrayView2<f64>,
            ) -> Result<Vec<(f64, Array1<f64>)>, SaddleError> {
                self.batch_calls.fetch_add(1, Ordering::Relaxed);
                self.batch_rows.fetch_add(points.nrows(), Ordering::Relaxed);
                points.rows().into_iter().map(|r| self.eval(r)).collect()
            }

            fn hessian_vector(
                &self,
                _x: ArrayView1<f64>,
                v: ArrayView1<f64>,
            ) -> Result<Option<Array1<f64>>, SaddleError> {
                if !self.analytic {
                    return Ok(None);
                }
                Ok(Some(
                    self.diag
                        .iter()
                        .zip(v.iter())
                        .map(|(&d, &vc)| d * vc)
                        .collect(),
                ))
            }

            fn hessian_vectors_batch(
                &self,
                _x: ArrayView1<f64>,
                directions: ArrayView2<f64>,
            ) -> Result<Option<Array2<f64>>, SaddleError> {
                if !self.analytic {
                    return Ok(None);
                }
                self.hvp_batch_calls.fetch_add(1, Ordering::Relaxed);
                self.hvp_batch_dirs
                    .fetch_add(directions.nrows(), Ordering::Relaxed);
                let mut out = Array2::zeros(directions.dim());
                for r in 0..directions.nrows() {
                    for c in 0..directions.ncols() {
                        out[(r, c)] = self.diag[c] * directions[(r, c)];
                    }
                }
                Ok(Some(out))
            }
        }

        let diag = vec![-2.5, -0.7, 0.4, 1.3, 2.1, 3.8, 5.2, 7.1, 9.4];
        let x = Array1::zeros(diag.len());
        let g = Array1::zeros(diag.len());
        let check = SaddleIndexCheck::default()
            .with_block(3)
            .with_lowest(3)
            .with_difference(FiniteDifference::Central)
            .with_max_actions(18);

        let fd_surf = BatchedQuad {
            diag: diag.clone(),
            analytic: false,
            eval_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
            batch_rows: AtomicUsize::new(0),
            hvp_batch_calls: AtomicUsize::new(0),
            hvp_batch_dirs: AtomicUsize::new(0),
        };
        let fd_cert =
            saddle_index_certificate(&check, &fd_surf, x.view(), Some(g.view()), None, &[])
                .unwrap();
        assert_eq!(fd_cert.index.index, 2);
        assert!(fd_cert.index.converged);
        let fd_batches = fd_surf.batch_calls.load(Ordering::Relaxed);
        let fd_rows = fd_surf.batch_rows.load(Ordering::Relaxed);
        assert_eq!(fd_rows, fd_cert.index.evaluations);
        assert!(
            fd_batches < fd_rows / 2,
            "expected central-difference block batches (2*block rows/call), got {fd_batches} batches for {fd_rows} rows"
        );

        let hvp_surf = BatchedQuad {
            diag,
            analytic: true,
            eval_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
            batch_rows: AtomicUsize::new(0),
            hvp_batch_calls: AtomicUsize::new(0),
            hvp_batch_dirs: AtomicUsize::new(0),
        };
        let hvp_cert =
            saddle_index_certificate(&check, &hvp_surf, x.view(), Some(g.view()), None, &[])
                .unwrap();
        assert_eq!(hvp_cert.index.index, 2);
        assert!(hvp_cert.index.converged);
        assert_eq!(hvp_cert.index.evaluations, 0);
        assert_eq!(hvp_surf.batch_calls.load(Ordering::Relaxed), 0);
        let hvp_calls = hvp_surf.hvp_batch_calls.load(Ordering::Relaxed);
        let hvp_dirs = hvp_surf.hvp_batch_dirs.load(Ordering::Relaxed);
        assert!(
            hvp_calls > 0 && hvp_calls < hvp_dirs,
            "expected batched HVP calls, got {hvp_calls} calls for {hvp_dirs} directions"
        );
        for (a, b) in fd_cert
            .index
            .curvatures
            .iter()
            .zip(hvp_cert.index.curvatures.iter())
        {
            assert!((a - b).abs() < 1e-8, "FD {a} vs HVP {b}");
        }
    }
}
