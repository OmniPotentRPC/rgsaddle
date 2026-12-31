//! Sella `force_match.pyx`: pair force-field seed Hessian, in Rust.
//!
//! Linear coefficients are least-squares against the Cartesian force, the
//! force matching of Ercolessi and Adams, Europhys. Lett. 26, 583 (1994),
//! doi:10.1209/0295-5075/26/8/005. Each value of the nonlinear parameters
//! has its own linear fit, so the search sees only the nonlinear ones
//! (Golub and Pereyra, SIAM J. Numer. Anal. 10, 413 (1973),
//! doi:10.1137/0710036).
//! Nonlinear `rho` / `r0` follow Sella: joint `brute` (`Ns=10` when
//! `nnonlin < 5`) then L-BFGS-B with `dFnonlin`, which is
//! [`rgmin::Lbfgs::minimize_box`] (Byrd, Lu, Nocedal and Zhu, SIAM J. Sci.
//! Comput. 16, 1190 (1995), doi:10.1137/0916069, with the subspace
//! projection of Morales and Nocedal, ACM Trans. Math. Softw. 38, 1
//! (2011), doi:10.1145/2049662.2049669). The hot path is the pair force /
//! Hessian kernels (`lj` / `buck` / `morse` / `bond`); there is no Python
//! optimizer. Reductions go through [`rgmin::vecops`] so `par` applies. A
//! host that needs the increment on a set calls [`force_match_on`]
//! (`project` / `retract` / `transport`).
//!
//! Units: positions and lattice translations in Angstrom, the gradient in
//! eV/Angstrom, the seed Hessian in eV/Angstrom^2. Frames are flat `3N`
//! vectors, atom-major `[x0, y0, z0, x1, ...]`, with one atomic number per
//! atom in `z`. The seed Hessian is `3N x 3N`; it is the identity when no
//! pair falls inside the cutoffs.
//!
//! The matcher is a port of Sella's `force_match.pyx` (Sella is described by
//! Hermes, Sargsyan, Najm, and Zádor, J. Chem. Theory Comput. 18, 6974
//! (2022), doi:10.1021/acs.jctc.2c00395). That paper does not describe the
//! force-matching seed; the references above are those of its parts.

use ndarray::{Array1, Array2, Array3, ArrayView1};
use rgmin::vecops::{axpy, dot, nrm2};
use rgmin::{GradNorm, Lbfgs, Manifold};

use crate::eigensolve::solve_dense;
use crate::error::SaddleError;
use crate::vec3::dot3;

/// Sella default Buckingham / Morse `rho`.
const DEFAULT_RHO: f64 = 2.5;

/// Pair term in `force_match.pyx` `types`.
///
/// Linear coefficients are fitted by least squares; the nonlinear one
/// (`rho` or `r0`, in Angstrom) by a bounded search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairKind {
    /// Lennard-Jones `C6` / `C12`: two linear coefficients per element pair,
    /// no nonlinear one.
    Lj,
    /// Buckingham `A`, `C6` (two linear coefficients per element pair) and
    /// `rho` (one nonlinear, in Angstrom, bounded to 0.1-10).
    Buckingham,
    /// Morse `A`, `B` (two linear coefficients per element pair) and `rho`
    /// (one nonlinear, in Angstrom, bounded to 1-10).
    Morse,
    /// Harmonic bond `K` in eV/Angstrom^2 (one linear coefficient per element
    /// pair) at `r0` (one nonlinear, in Angstrom, bounded to 0.5-2 times the
    /// sum of the covalent radii).
    Bond,
}

/// Options for the full Cython matcher.
///
/// The defaults are `kinds = [Buckingham, Bond]`, `bond_scale = 1.5`,
/// `rcut_factor = 3.0` and `tvecs = [[0, 0, 0]]`.
///
/// Non-exhaustive: start from [`ForceMatchOpts::default`] and chain the
/// `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ForceMatchOpts {
    /// Sella `types`. Default is `buck` then `bond`.
    pub kinds: Vec<PairKind>,
    /// Bond cutoff scale, dimensionless: a pair is a bond when
    /// `r <= bond_scale * (rcov_i + rcov_j)`. Sella uses 1.5.
    pub bond_scale: f64,
    /// vdW cutoff as a multiple of the shortest pair distance,
    /// dimensionless. Sella uses 3.
    pub rcut_factor: f64,
    /// Lattice translations `[x, y, z]` in Angstrom, each added to the
    /// separation of every atom pair. Empty or just the zero vector is the
    /// isolated molecule.
    pub tvecs: Vec<[f64; 3]>,
}

with_setters!(ForceMatchOpts {
    with_kinds => kinds: val Vec<PairKind>,
    with_bond_scale => bond_scale: val f64,
    with_rcut_factor => rcut_factor: val f64,
    with_tvecs => tvecs: val Vec<[f64; 3]>,
});

impl Default for ForceMatchOpts {
    fn default() -> Self {
        Self {
            kinds: vec![PairKind::Buckingham, PairKind::Bond],
            bond_scale: 1.5,
            rcut_factor: 3.0,
            tvecs: vec![[0.0, 0.0, 0.0]],
        }
    }
}

/// Fitted seed Hessian plus linear / nonlinear coefficients.
#[derive(Clone, Debug)]
pub struct ForceMatchReport {
    /// The seed Hessian, `3N x 3N`, in eV/Angstrom^2. It is the identity
    /// when no pair is inside the cutoffs.
    pub hessian: Array2<f64>,
    /// Fitted linear coefficients: two per Lennard-Jones, Buckingham and
    /// Morse element pair and one per bond element pair, grouped in that
    /// order of kinds. Empty when there is no pair.
    pub linpars: Array1<f64>,
    /// Nonlinear coefficients in Angstrom: one `rho` per Buckingham pair,
    /// then one per Morse pair, then one `r0` per bond element pair.
    pub nonlinpars: Array1<f64>,
}

/// ASE `covalent_radii` missing placeholder (Å).
const CORDERO_MISSING: f64 = 0.2;

/// ASE Cordero covalent radius (Å) by atomic number `z`. Missing entries
/// (`z` above 96) and `z = 0` are 0.2 Angstrom.
pub fn covalent_radius(z: u8) -> f64 {
    crate::covalent_radius(z).unwrap_or(CORDERO_MISSING)
}

/// Pairs with `r <= scale * (rcov_i + rcov_j)`.
///
/// `x` is the flat `3N` position vector in Angstrom, `z` the atomic numbers
/// (length `N`) and `scale` dimensionless (1.5 in Sella). Returns the atom
/// index pairs `[i, j]` with `i < j`, in row-major order. Coincident atoms
/// are skipped.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `x.len() != 3 * z.len()`.
pub fn covalent_pairs(
    x: ArrayView1<f64>,
    z: &[u8],
    scale: f64,
) -> Result<Vec<[usize; 2]>, SaddleError> {
    let radii: Vec<_> = z.iter().map(|&element| covalent_radius(element)).collect();
    pairs_by_radius(x, &radii, scale, PairUse::Spring)
}

#[derive(Clone, Copy)]
pub(crate) enum PairUse {
    Spring,
    Connectivity,
}

/// Labelled pairs in the caller's length unit.
pub(crate) fn pairs_by_radius(
    x: ArrayView1<f64>,
    radii: &[f64],
    scale: f64,
    use_for: PairUse,
) -> Result<Vec<[usize; 2]>, SaddleError> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(SaddleError::Shape(
            "force_match bond scale must be finite and non-negative".into(),
        ));
    }
    if !x.len().is_multiple_of(3) || x.len() / 3 != radii.len() {
        return Err(SaddleError::Shape(
            "a bond graph needs one Cartesian triple per radius".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match frame"));
    }
    let n = radii.len();
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            let r2 = dot3(dx, dx);
            // A spring needs a unit direction. A labelled contact only
            // needs the distance, including the zero end of the interval.
            if !r2.is_finite() {
                if matches!(use_for, PairUse::Connectivity) {
                    return Err(SaddleError::NonFinite("bond distance"));
                }
                continue;
            }
            if matches!(use_for, PairUse::Spring) && r2 <= f64::MIN_POSITIVE {
                continue;
            }
            let cut = scale * (radii[i] + radii[j]);
            if !cut.is_finite() {
                return Err(SaddleError::NonFinite("bond cutoff"));
            }
            if r2.sqrt() <= cut {
                pairs.push([i, j]);
            }
        }
    }
    Ok(pairs)
}

/// Fit pair spring constants so `F_ff ≈ -g`.
///
/// Pair `i-j` contributes `k (r - r0) u` on `i` and the opposite on
/// `j` (`V = 1/2 k (r-r0)^2`), with `r0 = rcov_i + rcov_j`.
///
/// `x` is the flat `3N` position vector in Angstrom, `g` the energy gradient
/// in eV/Angstrom (the target force is `-g`), `z` the atomic numbers and
/// `pairs` the bonds (see [`covalent_pairs`]). Returns one `k` per pair, in
/// eV/Angstrom^2, in the order of `pairs`.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `g.len() != x.len()`, plus the errors of the
/// pair geometry (coincident atoms, an index outside `x`).
pub fn fit_bond_ks(
    x: ArrayView1<f64>,
    g: ArrayView1<f64>,
    z: &[u8],
    pairs: &[[usize; 2]],
) -> Result<Array1<f64>, SaddleError> {
    if !x.len().is_multiple_of(3) || x.len() / 3 != z.len() {
        return Err(SaddleError::Shape(
            "force_match frame is not 3N with matching Z".into(),
        ));
    }
    if g.len() != x.len() {
        return Err(SaddleError::Shape(
            "force_match gradient must match the 3N frame".into(),
        ));
    }
    let nlin = pairs.len();
    let ndof = x.len();
    let mut jac = Array2::<f64>::zeros((ndof, nlin));
    for (p, pair) in pairs.iter().enumerate() {
        let (col, _) = pair_force_col(x, z, *pair)?;
        for i in 0..ndof {
            jac[(i, p)] = col[i];
        }
    }
    fit_linear(&jac, force_target(g))
}

/// Analytic pair-harmonic Hessian at the current geometry.
///
/// `ks` holds one constant per entry of `pairs`, in eV/Angstrom^2. Returns
/// the `3N x 3N` Hessian in eV/Angstrom^2.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `ks.len() != pairs.len()`, plus the errors
/// of the pair geometry.
pub fn bond_hessian(
    x: ArrayView1<f64>,
    z: &[u8],
    pairs: &[[usize; 2]],
    ks: ArrayView1<f64>,
) -> Result<Array2<f64>, SaddleError> {
    if !x.len().is_multiple_of(3) || x.len() / 3 != z.len() {
        return Err(SaddleError::Shape(
            "force_match frame is not 3N with matching Z".into(),
        ));
    }
    if ks.len() != pairs.len() {
        return Err(SaddleError::Shape(
            "force_match k vector must match the pair list".into(),
        ));
    }
    let mut h = Array2::<f64>::zeros((x.len(), x.len()));
    for (p, pair) in pairs.iter().enumerate() {
        let i = pair[0];
        let j = pair[1];
        let (r, dx) = pair_disp(x, i, j, [0.0, 0.0, 0.0])?;
        let r0 = covalent_radius(z[i]) + covalent_radius(z[j]);
        let stretch = (r - r0) / r;
        accumulate_pair(&mut h, i, j, dx, ks[p] * stretch, ks[p] * r0 / (r * r * r));
    }
    if h.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match"));
    }
    Ok(h)
}

/// Fit bond `k` and return the seed Hessian in one call: the `3N x 3N`
/// Hessian in eV/Angstrom^2, the fitted constants in eV/Angstrom^2 and the
/// bond pairs.
pub type ForceMatchedHessian = (Array2<f64>, Array1<f64>, Vec<[usize; 2]>);

/// Seed Hessian from harmonic bonds alone: [`covalent_pairs`] with `scale`,
/// [`fit_bond_ks`], then [`bond_hessian`].
///
/// `x` is in Angstrom, `g` the gradient in eV/Angstrom, `z` the atomic
/// numbers. With no bond the result is the identity, no constants and no
/// pairs.
///
/// # Errors
///
/// The errors of [`covalent_pairs`], [`fit_bond_ks`] and [`bond_hessian`].
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::force_match::force_match_hessian;
///
/// // A stretched H2 bond: 0.9 Angstrom against r0 = 0.62 Angstrom.
/// let x = array![0.0, 0.0, 0.0, 0.9, 0.0, 0.0];
/// let g = array![-0.5, 0.0, 0.0, 0.5, 0.0, 0.0];
/// let (hessian, ks, pairs) = force_match_hessian(x.view(), g.view(), &[1, 1], 1.5)?;
/// assert_eq!(pairs, vec![[0, 1]]);
/// assert_eq!(ks.len(), 1);
/// assert_eq!(hessian.dim(), (6, 6));
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn force_match_hessian(
    x: ArrayView1<f64>,
    g: ArrayView1<f64>,
    z: &[u8],
    scale: f64,
) -> Result<ForceMatchedHessian, SaddleError> {
    if g.len() != x.len() {
        return Err(SaddleError::Shape(
            "force_match gradient must match the 3N frame".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || g.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match frame"));
    }
    let pairs = covalent_pairs(x, z, scale)?;
    if pairs.is_empty() {
        return Ok((Array2::eye(x.len()), Array1::zeros(0), pairs));
    }
    let ks = fit_bond_ks(x, g, z, &pairs)?;
    let h = bond_hessian(x, z, &pairs, ks.view())?;
    if h.iter().any(|v| !v.is_finite()) || ks.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match"));
    }
    Ok((h, ks, pairs))
}

/// Full Sella matcher. Default `kinds` is Buckingham then bond.
///
/// `x` is the flat `3N` position vector in Angstrom, `g` the energy
/// gradient in eV/Angstrom and `z` the atomic numbers. The report holds the
/// `3N x 3N` seed Hessian in eV/Angstrom^2 and the fitted coefficients.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `x.len() != 3 * z.len()` or
/// `g.len() != x.len()`, and the numerical errors of the least-squares and
/// bounded nonlinear fits.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::force_match::{ForceMatchOpts, PairKind, force_match};
///
/// let x = array![0.0, 0.0, 0.0, 0.9, 0.0, 0.0];
/// let g = array![-0.5, 0.0, 0.0, 0.5, 0.0, 0.0];
/// let opts = ForceMatchOpts::default().with_kinds(vec![PairKind::Bond]);
/// let report = force_match(x.view(), g.view(), &[1, 1], &opts)?;
/// assert_eq!(report.hessian.dim(), (6, 6));
/// assert_eq!(report.linpars.len(), 1);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn force_match(
    x: ArrayView1<f64>,
    g: ArrayView1<f64>,
    z: &[u8],
    opts: &ForceMatchOpts,
) -> Result<ForceMatchReport, SaddleError> {
    if !x.len().is_multiple_of(3) || x.len() / 3 != z.len() || g.len() != x.len() {
        return Err(SaddleError::Shape(
            "force_match frame is not 3N with matching Z and gradient".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || g.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match frame"));
    }
    let set = collect_pairs(x, z, opts)?;
    let nlin = set.nlin();
    let nnonlin = set.nnonlin();
    if nlin == 0 {
        return Ok(ForceMatchReport {
            hessian: Array2::eye(x.len()),
            linpars: Array1::zeros(0),
            nonlinpars: Array1::zeros(0),
        });
    }
    let ftrue = force_target(g);
    let (guess, lo, hi) = nonlin_bounds(&set);
    let nonlin = if nnonlin == 0 {
        Array1::zeros(0)
    } else {
        refine_nonlin(&set, x.len(), &ftrue, guess, &lo, &hi)?
    };
    let (linpars, _, _) = jac_and_fit(&set, x.len(), nonlin.view(), &ftrue)?;
    let hessian = assemble_hess(&set, x.len(), linpars.view(), nonlin.view())?;
    if hessian.iter().any(|v| !v.is_finite())
        || linpars.iter().any(|v| !v.is_finite())
        || nonlin.iter().any(|v| !v.is_finite())
    {
        return Err(SaddleError::NonFinite("force_match"));
    }
    Ok(ForceMatchReport {
        hessian,
        linpars,
        nonlinpars: nonlin,
    })
}

/// Project a force-match direction onto `T_x`: `man.project(x, v)`.
///
/// `x` and `v` are flat vectors of the manifold's dimension.
pub fn project_force_match<M: Manifold>(man: &M, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
    man.project(x, v)
}

/// Retract a force-match increment onto the set.
///
/// `v` is scaled to length `eta` Angstrom, projected onto the tangent space
/// at `x`, then retracted. A `v` shorter than `1e-12` Angstrom returns `x`.
pub fn retract_force_match<M: Manifold>(
    man: &M,
    x: &Array1<f64>,
    v: &Array1<f64>,
    eta: f64,
) -> Array1<f64> {
    crate::linalg::retract_hvp(man, x, v, eta, 1.0)
}

/// Vector transport of a force-match increment from `x_from` to `x_to`:
/// `man.transport(x_from, x_to, v)`.
pub fn transport_force_match<M: Manifold>(
    man: &M,
    x_from: &Array1<f64>,
    x_to: &Array1<f64>,
    v: &Array1<f64>,
) -> Array1<f64> {
    man.transport(x_from, x_to, v)
}

/// Seed Hessian plus a retracted increment that stays on `man`.
///
/// Fits [`force_match`] at `x`, takes the regularized Newton step
/// `H s = -g`, projects it onto the tangent space and retracts a displacement
/// of 1e-4 Angstrom along it. Returns the retracted point (a flat `3N`
/// vector in Angstrom) and the report.
///
/// # Errors
///
/// The errors of [`force_match`], plus a non-finite Newton step or retract.
pub fn force_match_on<M: Manifold>(
    man: &M,
    x: ArrayView1<f64>,
    g: ArrayView1<f64>,
    z: &[u8],
    opts: &ForceMatchOpts,
) -> Result<(Array1<f64>, ForceMatchReport), SaddleError> {
    let report = force_match(x, g, z, opts)?;
    let x0 = x.to_owned();
    let force = force_target(g);
    let step = newton_increment(&report.hessian, &force);
    if step.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match Newton"));
    }
    let v = project_force_match(man, &x0, &step);
    let y = retract_force_match(man, &x0, &v, 1e-4);
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match retract"));
    }
    Ok((y, report))
}

/// Regularized Newton increment `H s ≈ F` for the seed Hessian.
fn newton_increment(h: &Array2<f64>, f: &Array1<f64>) -> Array1<f64> {
    let n = f.len();
    if h.nrows() != n || h.ncols() != n || n == 0 {
        return f.clone();
    }
    if h.iter().any(|v| !v.is_finite()) || f.iter().any(|v| !v.is_finite()) {
        return Array1::zeros(n);
    }
    let mut scale: f64 = 0.0;
    for v in h.iter() {
        scale = scale.max(v.abs());
    }
    if scale == 0.0 {
        return f.clone();
    }
    let fnrm = nrm2(f.view());
    let cap = 1.0e6 * (fnrm / scale).max(1.0);
    let mut eps = 1e-8;
    let mut last = f.clone();
    for _ in 0..6 {
        let mut a = h.clone();
        // Lift the translational null mode to `scale`. A flat 1e-8 ridge
        // makes that step ~F/1e-8 and swamps the internal direction.
        if n.is_multiple_of(3) {
            let nat = n / 3;
            let w = scale / (nat as f64);
            for c in 0..3 {
                for i in 0..nat {
                    for j in 0..nat {
                        a[(3 * i + c, 3 * j + c)] += w;
                    }
                }
            }
        }
        for i in 0..n {
            a[(i, i)] += eps;
        }
        if let Ok(s) = solve_dense(a.view(), f.view())
            && s.iter().all(|v| v.is_finite())
        {
            let sn = nrm2(s.view());
            if sn <= cap {
                return s;
            }
            last = s;
        }
        eps *= 100.0;
    }
    last
}

struct Pair {
    i: usize,
    j: usize,
    xij: [f64; 3],
}

struct Interaction {
    pairs: Vec<Pair>,
    r0: f64,
}

struct PairSet {
    lj: Vec<Interaction>,
    buck: Vec<Interaction>,
    morse: Vec<Interaction>,
    bond: Vec<Interaction>,
}

impl PairSet {
    fn nlin(&self) -> usize {
        2 * self.lj.len() + 2 * self.buck.len() + 2 * self.morse.len() + self.bond.len()
    }

    fn nnonlin(&self) -> usize {
        self.buck.len() + self.morse.len() + self.bond.len()
    }
}

fn collect_pairs(
    x: ArrayView1<f64>,
    z: &[u8],
    opts: &ForceMatchOpts,
) -> Result<PairSet, SaddleError> {
    let n = z.len();
    if !opts.bond_scale.is_finite()
        || opts.bond_scale < 0.0
        || !opts.rcut_factor.is_finite()
        || opts.rcut_factor < 0.0
    {
        return Err(SaddleError::Shape(
            "force_match cutoffs must be finite and non-negative".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match frame"));
    }
    for tv in &opts.tvecs {
        if tv.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("force_match frame"));
        }
    }
    let tvecs = if opts.tvecs.is_empty() {
        vec![[0.0, 0.0, 0.0]]
    } else {
        opts.tvecs.clone()
    };
    // Sella `get_all_distances` after masking the diagonal: i < j only.
    // Self-images are omitted: separation is constant, so the Cartesian
    // derivative cancels, and a short tvec overflows the kernels.
    let mut rmin = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            let rij = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            for &tv in &tvecs {
                let xij = [rij[0] + tv[0], rij[1] + tv[1], rij[2] + tv[2]];
                let r2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
                if r2.is_finite() && r2 > f64::MIN_POSITIVE {
                    rmin = rmin.min(r2.sqrt());
                }
            }
        }
    }
    if !rmin.is_finite() {
        return Ok(PairSet {
            lj: Vec::new(),
            buck: Vec::new(),
            morse: Vec::new(),
            bond: Vec::new(),
        });
    }
    let rcut2 = (opts.rcut_factor * rmin).powi(2);
    if !rcut2.is_finite() {
        return Err(SaddleError::NonFinite("force_match cutoff"));
    }
    let do_lj = opts.kinds.contains(&PairKind::Lj);
    let do_buck = opts.kinds.contains(&PairKind::Buckingham);
    let do_morse = opts.kinds.contains(&PairKind::Morse);
    let do_bond = opts.kinds.contains(&PairKind::Bond);

    let mut lj = Vec::<((u8, u8), Interaction)>::new();
    let mut buck = Vec::<((u8, u8), Interaction)>::new();
    let mut morse = Vec::<((u8, u8), Interaction)>::new();
    let mut bond = Vec::<((u8, u8), Interaction)>::new();

    for i in 0..n {
        for j in i..n {
            let rij = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            for &tv in &tvecs {
                if i == j {
                    continue;
                }
                let xij = [rij[0] + tv[0], rij[1] + tv[1], rij[2] + tv[2]];
                let r2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
                if !r2.is_finite() || r2 <= f64::MIN_POSITIVE || r2 > rcut2 {
                    continue;
                }
                let r = r2.sqrt();
                let key = elem_key(z[i], z[j]);
                let pair = Pair { i, j, xij };
                if do_lj {
                    push_pair(&mut lj, key, pair.i, pair.j, pair.xij, 0.0);
                }
                if do_buck {
                    push_pair(&mut buck, key, pair.i, pair.j, pair.xij, 0.0);
                }
                if do_morse {
                    push_pair(&mut morse, key, pair.i, pair.j, pair.xij, 0.0);
                }
                if do_bond {
                    let rcov = covalent_radius(key.0) + covalent_radius(key.1);
                    if r <= opts.bond_scale * rcov {
                        push_pair(&mut bond, key, pair.i, pair.j, pair.xij, rcov);
                    }
                }
            }
        }
    }
    Ok(PairSet {
        lj: take_inter(lj),
        buck: take_inter(buck),
        morse: take_inter(morse),
        bond: take_inter(bond),
    })
}

fn elem_key(zi: u8, zj: u8) -> (u8, u8) {
    if zi <= zj { (zi, zj) } else { (zj, zi) }
}

fn push_pair(
    buckets: &mut Vec<((u8, u8), Interaction)>,
    key: (u8, u8),
    i: usize,
    j: usize,
    xij: [f64; 3],
    r0: f64,
) {
    let pair = Pair { i, j, xij };
    match buckets.iter_mut().find(|(k, _)| *k == key) {
        Some((_, inter)) => inter.pairs.push(pair),
        None => buckets.push((
            key,
            Interaction {
                pairs: vec![pair],
                r0,
            },
        )),
    }
}

fn take_inter(buckets: Vec<((u8, u8), Interaction)>) -> Vec<Interaction> {
    buckets.into_iter().map(|(_, inter)| inter).collect()
}

fn nonlin_bounds(set: &PairSet) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let n = set.nnonlin();
    let mut x0 = Array1::zeros(n);
    let mut lo = Array1::zeros(n);
    let mut hi = Array1::zeros(n);
    let mut k = 0;
    for _ in &set.buck {
        x0[k] = DEFAULT_RHO;
        lo[k] = 0.1;
        hi[k] = 10.0;
        k += 1;
    }
    for _ in &set.morse {
        x0[k] = DEFAULT_RHO;
        // rho -> 0 collapses both Morse columns.
        lo[k] = 1.0;
        hi[k] = 10.0;
        k += 1;
    }
    for inter in &set.bond {
        x0[k] = inter.r0;
        lo[k] = 0.5 * inter.r0;
        hi[k] = 2.0 * inter.r0;
        k += 1;
    }
    (x0, lo, hi)
}

fn refine_nonlin(
    set: &PairSet,
    ndof: usize,
    ftrue: &Array1<f64>,
    guess: Array1<f64>,
    lo: &Array1<f64>,
    hi: &Array1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    let n = guess.len();
    if n == 0 {
        return Ok(guess);
    }
    let x0 = if n < 5 {
        brute_nonlin(set, ndof, ftrue, guess.view(), lo, hi)?
    } else {
        guess
    };
    // Sella's call: ten pairs, 1e-10 on the largest component of the
    // projected gradient, 1e-8 on the relative decrease of one step.
    let mut solver = Lbfgs::builder()
        .memory(10)
        .tolerance(1e-10)
        .norm(GradNorm::Infinity)
        .ftol(1e-8)
        .build();
    // An infinite value makes the search shorten the trial, so only the
    // start has to be finite.
    let mut refused = None;
    let fit = |pars: ArrayView1<f64>| {
        Some(
            objective_grad(set, ndof, ftrue, pars).unwrap_or_else(|error| {
                refused.get_or_insert(error);
                (f64::INFINITY, Array1::zeros(n))
            }),
        )
    };
    let (chi, x, _) = solver.minimize_box(x0.view(), lo.view(), hi.view(), 200, fit);
    if chi.is_finite() {
        Ok(x)
    } else {
        Err(refused.unwrap_or(SaddleError::NonFinite("force_match nonlinear fit")))
    }
}

fn brute_nonlin(
    set: &PairSet,
    ndof: usize,
    ftrue: &Array1<f64>,
    guess: ArrayView1<f64>,
    lo: &Array1<f64>,
    hi: &Array1<f64>,
) -> Result<Array1<f64>, SaddleError> {
    const NS: usize = 10;
    let n = lo.len();
    if n == 0 {
        return Ok(Array1::zeros(0));
    }
    if guess.len() != n {
        return Err(SaddleError::Shape(
            "force_match nonlinear guess has the wrong length".into(),
        ));
    }
    let mut best_x = guess.to_owned();
    clip_box(&mut best_x, lo, hi);
    let mut best = chisq(set, ndof, ftrue, best_x.view())?;
    if !best.is_finite() {
        return Err(SaddleError::NonFinite("force_match nonlinear fit"));
    }
    let mut idx = vec![0usize; n];
    loop {
        let mut x = Array1::zeros(n);
        for i in 0..n {
            let frac = idx[i] as f64 / (NS - 1) as f64;
            x[i] = lo[i] + frac * (hi[i] - lo[i]);
        }
        let chi = chisq(set, ndof, ftrue, x.view())?;
        // One distance leaves chi flat. Keep the seed unless chi drops.
        if chi.is_finite() && chi < best - 1e-8 * (1.0 + best.abs()) {
            best = chi;
            best_x = x;
        }
        let mut k = 0;
        while k < n {
            idx[k] += 1;
            if idx[k] < NS {
                break;
            }
            idx[k] = 0;
            k += 1;
        }
        if k == n {
            break;
        }
    }
    Ok(best_x)
}

fn clip_box(x: &mut Array1<f64>, lo: &Array1<f64>, hi: &Array1<f64>) {
    for i in 0..x.len() {
        if x[i] < lo[i] {
            x[i] = lo[i];
        } else if x[i] > hi[i] {
            x[i] = hi[i];
        }
    }
}

fn chisq(
    set: &PairSet,
    ndof: usize,
    ftrue: &Array1<f64>,
    pars: ArrayView1<f64>,
) -> Result<f64, SaddleError> {
    let (chi, _) = objective_grad(set, ndof, ftrue, pars)?;
    Ok(chi)
}

fn objective_grad(
    set: &PairSet,
    ndof: usize,
    ftrue: &Array1<f64>,
    pars: ArrayView1<f64>,
) -> Result<(f64, Array1<f64>), SaddleError> {
    let (lin, jac, dfn) = jac_and_fit(set, ndof, pars, ftrue)?;
    let mut pred = Array1::zeros(ndof);
    for p in 0..lin.len() {
        axpy(lin[p], jac.column(p), &mut pred);
    }
    let mut d = pred;
    axpy(-1.0, ftrue.view(), &mut d);
    let chi = dot(d.view(), d.view());
    if !chi.is_finite() {
        return Err(SaddleError::NonFinite("force_match residual"));
    }
    let nnonlin = pars.len();
    let nlin = lin.len();
    let mut dchi = Array1::zeros(nnonlin);
    for q in 0..nnonlin {
        let mut acc = 0.0;
        for l in 0..nlin {
            let mut col = Array1::zeros(ndof);
            for i in 0..ndof {
                col[i] = dfn[(i, q, l)];
            }
            acc += lin[l] * dot(d.view(), col.view());
        }
        dchi[q] = 2.0 * acc;
    }
    if dchi.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match residual"));
    }
    Ok((chi, dchi))
}

type LinearForceFit = (Array1<f64>, Array2<f64>, Array3<f64>);

fn jac_and_fit(
    set: &PairSet,
    ndof: usize,
    pars: ArrayView1<f64>,
    ftrue: &Array1<f64>,
) -> Result<LinearForceFit, SaddleError> {
    let nlin = set.nlin();
    let nnonlin = set.nnonlin();
    let mut jac = Array2::<f64>::zeros((ndof, nlin));
    let mut dfn = Array3::<f64>::zeros((ndof, nnonlin, nlin));
    let mut linstart = 0;
    let mut nonlinstart = 0;
    for inter in &set.lj {
        for p in &inter.pairs {
            lj_force(p, linstart, &mut jac);
        }
        linstart += 2;
    }
    for inter in &set.buck {
        let rho = pars[nonlinstart];
        for p in &inter.pairs {
            buck_force(p, linstart, nonlinstart, rho, &mut jac, &mut dfn);
        }
        linstart += 2;
        nonlinstart += 1;
    }
    for inter in &set.morse {
        let rho = pars[nonlinstart];
        for p in &inter.pairs {
            morse_force(p, linstart, nonlinstart, rho, &mut jac, &mut dfn);
        }
        linstart += 2;
        nonlinstart += 1;
    }
    for inter in &set.bond {
        let r0 = pars[nonlinstart];
        for p in &inter.pairs {
            bond_force(p, linstart, nonlinstart, r0, &mut jac, &mut dfn);
        }
        linstart += 1;
        nonlinstart += 1;
    }
    if jac.iter().any(|v| !v.is_finite()) || dfn.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match pair"));
    }
    Ok((fit_linear(&jac, ftrue.clone())?, jac, dfn))
}

fn assemble_hess(
    set: &PairSet,
    ndof: usize,
    lin: ArrayView1<f64>,
    nonlin: ArrayView1<f64>,
) -> Result<Array2<f64>, SaddleError> {
    let mut h = Array2::<f64>::zeros((ndof, ndof));
    let mut linstart = 0;
    let mut nonlinstart = 0;
    for inter in &set.lj {
        let c6 = lin[linstart];
        let c12 = lin[linstart + 1];
        for p in &inter.pairs {
            lj_hess(p, c6, c12, &mut h);
        }
        linstart += 2;
    }
    for inter in &set.buck {
        let a = lin[linstart];
        let c6 = lin[linstart + 1];
        let rho = nonlin[nonlinstart];
        for p in &inter.pairs {
            buck_hess(p, a, c6, rho, &mut h);
        }
        linstart += 2;
        nonlinstart += 1;
    }
    for inter in &set.morse {
        let a = lin[linstart];
        let b = lin[linstart + 1];
        let rho = nonlin[nonlinstart];
        for p in &inter.pairs {
            morse_hess(p, a, b, rho, &mut h);
        }
        linstart += 2;
        nonlinstart += 1;
    }
    for inter in &set.bond {
        let k = lin[linstart];
        let r0 = nonlin[nonlinstart];
        for p in &inter.pairs {
            sella_bond_hess(p, k, r0, &mut h);
        }
        linstart += 1;
        nonlinstart += 1;
    }
    if h.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match pair"));
    }
    Ok(h)
}

fn add_col(jac: &mut Array2<f64>, p: &Pair, scale: f64, col: usize) {
    if p.i == p.j {
        return;
    }
    for a in 0..3 {
        jac[(3 * p.i + a, col)] += scale * p.xij[a];
        jac[(3 * p.j + a, col)] -= scale * p.xij[a];
    }
}

fn add_dnonlin(dfn: &mut Array3<f64>, p: &Pair, scale: f64, q: usize, col: usize) {
    if p.i == p.j {
        return;
    }
    for a in 0..3 {
        dfn[(3 * p.i + a, q, col)] += scale * p.xij[a];
        dfn[(3 * p.j + a, q, col)] -= scale * p.xij[a];
    }
}

fn lj_force(p: &Pair, col: usize, jac: &mut Array2<f64>) {
    let r2 = dot3(p.xij, p.xij);
    let r8 = r2.powi(4);
    let r14 = r8 * r2 * r2 * r2;
    add_col(jac, p, 6.0 / r8, col);
    add_col(jac, p, -12.0 / r14, col + 1);
}

fn buck_force(
    p: &Pair,
    col: usize,
    q: usize,
    rho: f64,
    jac: &mut Array2<f64>,
    dfn: &mut Array3<f64>,
) {
    let r2 = dot3(p.xij, p.xij);
    let r = r2.sqrt();
    let r8 = r2.powi(4);
    let expterm = rgsafemath_core::exp_certified(-rho * r);
    add_col(jac, p, -rho * expterm / r, col);
    add_col(jac, p, 6.0 / r8, col + 1);
    add_dnonlin(dfn, p, rho * expterm - expterm / r, q, col);
}

fn morse_force(
    p: &Pair,
    col: usize,
    q: usize,
    rho: f64,
    jac: &mut Array2<f64>,
    dfn: &mut Array3<f64>,
) {
    let r = dot3(p.xij, p.xij).sqrt();
    let expterm = rgsafemath_core::exp_certified(-rho * r);
    let exp2 = expterm * expterm;
    add_col(jac, p, -2.0 * rho * exp2 / r, col);
    add_col(jac, p, rho * expterm / r, col + 1);
    add_dnonlin(dfn, p, 2.0 * exp2 * (2.0 * rho * r - 1.0) / r, q, col);
    add_dnonlin(dfn, p, expterm * (1.0 - rho * r) / r, q, col + 1);
}

fn bond_force(
    p: &Pair,
    col: usize,
    q: usize,
    r0: f64,
    jac: &mut Array2<f64>,
    dfn: &mut Array3<f64>,
) {
    let r = dot3(p.xij, p.xij).sqrt();
    add_col(jac, p, 2.0 * (r - r0) / r, col);
    add_dnonlin(dfn, p, -2.0 / r, q, col);
}

fn lj_hess(p: &Pair, c6: f64, c12: f64, h: &mut Array2<f64>) {
    let r2 = dot3(p.xij, p.xij);
    let r8 = r2.powi(4);
    let r10 = r8 * r2;
    let r14 = r10 * r2 * r2;
    let r16 = r8 * r8;
    let diag = -12.0 * c12 / r14 + 6.0 * c6 / r8;
    let rest = 168.0 * c12 / r16 - 48.0 * c6 / r10;
    accumulate_pair(h, p.i, p.j, p.xij, diag, rest);
}

fn buck_hess(p: &Pair, a: f64, c6: f64, b: f64, h: &mut Array2<f64>) {
    let r2 = dot3(p.xij, p.xij);
    let r = r2.sqrt();
    let r8 = r2.powi(4);
    let r10 = r8 * r2;
    let expterm = rgsafemath_core::exp_certified(-b * r);
    let diag = 6.0 * c6 / r8 - a * b * expterm / r;
    let rest = -48.0 * c6 / r10 + a * b * expterm / (r * r * r) + a * b * b * expterm / r2;
    accumulate_pair(h, p.i, p.j, p.xij, diag, rest);
}

fn morse_hess(p: &Pair, a: f64, b: f64, rho: f64, h: &mut Array2<f64>) {
    let r2 = dot3(p.xij, p.xij);
    let r = r2.sqrt();
    let expterm = rgsafemath_core::exp_certified(-rho * r);
    let exp2 = expterm * expterm;
    let diag = rho * (b * expterm - 2.0 * a * exp2) / r;
    let rest =
        rho * ((2.0 * a * exp2 - b * expterm) / r + rho * (4.0 * a * exp2 - b * expterm)) / r2;
    accumulate_pair(h, p.i, p.j, p.xij, diag, rest);
}

fn sella_bond_hess(p: &Pair, k: f64, r0: f64, h: &mut Array2<f64>) {
    let r2 = dot3(p.xij, p.xij);
    let r = r2.sqrt();
    let diag = 2.0 * k * (r - r0) / r;
    let rest = 2.0 * k * r0 / (r2 * r);
    accumulate_pair(h, p.i, p.j, p.xij, diag, rest);
}

fn accumulate_pair(h: &mut Array2<f64>, i: usize, j: usize, xij: [f64; 3], diag: f64, rest: f64) {
    if i == j {
        return;
    }
    for a in 0..3 {
        for b in 0..3 {
            let hab = if a == b { diag } else { 0.0 } + rest * xij[a] * xij[b];
            h[(3 * i + a, 3 * i + b)] += hab;
            h[(3 * j + a, 3 * j + b)] += hab;
            h[(3 * i + a, 3 * j + b)] -= hab;
            h[(3 * j + a, 3 * i + b)] -= hab;
        }
    }
}

fn pair_force_col(
    x: ArrayView1<f64>,
    z: &[u8],
    pair: [usize; 2],
) -> Result<(Array1<f64>, f64), SaddleError> {
    let i = pair[0];
    let j = pair[1];
    let (r, dx) = pair_disp(x, i, j, [0.0, 0.0, 0.0])?;
    let r0 = covalent_radius(z[i]) + covalent_radius(z[j]);
    let factor = r - r0;
    let mut col = Array1::zeros(x.len());
    for a in 0..3 {
        let u = dx[a] / r;
        col[3 * i + a] = factor * u;
        col[3 * j + a] = -factor * u;
    }
    Ok((col, r))
}

fn pair_disp(
    x: ArrayView1<f64>,
    i: usize,
    j: usize,
    tvec: [f64; 3],
) -> Result<(f64, [f64; 3]), SaddleError> {
    if !x.len().is_multiple_of(3) {
        return Err(SaddleError::Shape("force_match frame is not 3N".into()));
    }
    let n = x.len() / 3;
    if i >= n || j >= n {
        return Err(SaddleError::Shape(
            "force_match pair index is outside the frame".into(),
        ));
    }
    let dx = [
        x[3 * j] - x[3 * i] + tvec[0],
        x[3 * j + 1] - x[3 * i + 1] + tvec[1],
        x[3 * j + 2] - x[3 * i + 2] + tvec[2],
    ];
    if dx.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("force_match bond"));
    }
    let r2 = dot3(dx, dx);
    if !r2.is_finite() || r2 <= f64::MIN_POSITIVE {
        return Err(SaddleError::NonFinite("force_match bond"));
    }
    Ok((r2.sqrt(), dx))
}

fn force_target(g: ArrayView1<f64>) -> Array1<f64> {
    let mut target = g.to_owned();
    target.mapv_inplace(|v| -v);
    target
}

fn fit_linear(j: &Array2<f64>, target: Array1<f64>) -> Result<Array1<f64>, SaddleError> {
    let nlin = j.ncols();
    if target.len() != j.nrows() {
        return Err(SaddleError::Shape(
            "force_match least squares target does not match the Jacobian".into(),
        ));
    }
    let mut col_scale = vec![1.0; nlin];
    for (i, scale) in col_scale.iter_mut().enumerate() {
        let nrm = nrm2(j.column(i));
        if !nrm.is_finite() {
            return Err(SaddleError::NonFinite("force_match least squares"));
        }
        if nrm > 1e-30 {
            *scale = nrm;
        }
    }
    let mut a = Array2::<f64>::zeros((nlin, nlin));
    let mut rhs = Array1::zeros(nlin);
    for i in 0..nlin {
        let ji = j.column(i);
        for k in 0..nlin {
            let d = dot(ji, j.column(k));
            if !d.is_finite() {
                return Err(SaddleError::NonFinite("force_match least squares"));
            }
            a[(i, k)] = d / (col_scale[i] * col_scale[k]);
        }
        a[(i, i)] += 1e-12;
        let r = dot(ji, target.view());
        if !r.is_finite() {
            return Err(SaddleError::NonFinite("force_match least squares"));
        }
        rhs[i] = r / col_scale[i];
    }
    let mut x = solve_spd(&a, &rhs)?;
    for i in 0..nlin {
        x[i] /= col_scale[i];
        if !x[i].is_finite() {
            return Err(SaddleError::NonFinite("force_match least squares"));
        }
    }
    Ok(x)
}

fn solve_spd(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>, SaddleError> {
    let n = b.len();
    if a.nrows() != n || a.ncols() != n {
        return Err(SaddleError::Shape(
            "force_match normal matrix is not square".into(),
        ));
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut acc = a[(i, j)];
            for k in 0..j {
                acc -= l[(i, k)] * l[(j, k)];
            }
            if i == j {
                if !acc.is_finite() || acc < -1e-8 {
                    return Err(SaddleError::NonFinite("force_match least squares"));
                }
                if acc < 1e-12 {
                    acc = 1e-12;
                }
                l[(i, i)] = acc.sqrt();
            } else {
                let lij = acc / l[(j, j)];
                if !lij.is_finite() {
                    return Err(SaddleError::NonFinite("force_match least squares"));
                }
                l[(i, j)] = lij;
            }
        }
    }
    let mut y = Array1::zeros(n);
    for i in 0..n {
        let mut acc = b[i];
        for k in 0..i {
            acc -= l[(i, k)] * y[k];
        }
        y[i] = acc / l[(i, i)];
        if !y[i].is_finite() {
            return Err(SaddleError::NonFinite("force_match least squares"));
        }
    }
    let mut x = Array1::zeros(n);
    for i in (0..n).rev() {
        let mut acc = y[i];
        for k in (i + 1)..n {
            acc -= l[(k, i)] * x[k];
        }
        x[i] = acc / l[(i, i)];
        if !x[i].is_finite() {
            return Err(SaddleError::NonFinite("force_match least squares"));
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::Constraints;
    use crate::internal::pack_cart;
    use ndarray::{Array1, Array2};

    #[test]
    fn water_pairs_are_the_two_oh_bonds() {
        let x = pack_cart(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]);
        let z = [8u8, 1, 1];
        let pairs = covalent_pairs(x.view(), &z, 1.3).unwrap();
        assert_eq!(pairs.len(), 2);
        assert!(pairs.contains(&[0, 1]));
        assert!(pairs.contains(&[0, 2]));
    }

    #[test]
    fn fitted_hessian_is_symmetric_and_finite() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0]);
        let g = Array1::from(vec![-0.2, 0.0, 0.0, 0.2, 0.0, 0.0]);
        let z = [6u8, 6];
        let (h, ks, pairs) = force_match_hessian(x.view(), g.view(), &z, 1.5).unwrap();
        assert_eq!(pairs.len(), 1);
        assert!(ks[0].is_finite());
        for i in 0..6 {
            for j in 0..6 {
                assert!((h[(i, j)] - h[(j, i)]).abs() < 1e-12);
                assert!(h[(i, j)].is_finite());
            }
        }
        let (col, _) = pair_force_col(x.view(), &z, pairs[0]).unwrap();
        let mut pred = Array1::zeros(6);
        axpy(ks[0], col.view(), &mut pred);
        let target = force_target(g.view());
        let mut d = pred;
        axpy(-1.0, target.view(), &mut d);
        let err = nrm2(d.view());
        assert!(err < 1e-8, "LS residual {err}");
    }

    #[test]
    fn physical_spring_k_and_bond_curvature_are_positive() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0]);
        let z = [6u8, 6];
        let r0 = covalent_radius(6) + covalent_radius(6);
        let fi = 1.0 * (1.1 - r0);
        let g = Array1::from(vec![-fi, 0.0, 0.0, fi, 0.0, 0.0]);
        let (h, ks, pairs) = force_match_hessian(x.view(), g.view(), &z, 1.5).unwrap();
        assert_eq!(pairs.len(), 1);
        assert!((ks[0] - 1.0).abs() < 1e-8, "k={}", ks[0]);
        assert!(h[(0, 0)] > 0.0, "H_ii along the bond {}", h[(0, 0)]);
    }

    #[test]
    fn default_buck_bond_hessian_is_symmetric_and_finite() {
        let x = pack_cart(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]);
        let g = Array1::from(vec![0.1, 0.0, 0.0, -0.05, 0.02, 0.0, -0.05, -0.02, 0.0]);
        let z = [8u8, 1, 1];
        let report = force_match(x.view(), g.view(), &z, &ForceMatchOpts::default()).unwrap();
        assert_eq!(report.hessian.nrows(), 9);
        for i in 0..9 {
            for j in 0..9 {
                assert!((report.hessian[(i, j)] - report.hessian[(j, i)]).abs() < 1e-10);
                assert!(report.hessian[(i, j)].is_finite());
            }
        }
        assert!(report.linpars.iter().all(|v| v.is_finite()));
        assert!(report.nonlinpars.iter().all(|v| v.is_finite()));
        assert!(!report.nonlinpars.is_empty());
    }

    #[test]
    fn lj_only_is_linear_and_finite() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.2, 0.0, 0.0]);
        let g = Array1::from(vec![-0.1, 0.0, 0.0, 0.1, 0.0, 0.0]);
        let z = [10u8, 10];
        let opts = ForceMatchOpts::default().with_kinds(vec![PairKind::Lj]);
        let report = force_match(x.view(), g.view(), &z, &opts).unwrap();
        assert_eq!(report.nonlinpars.len(), 0);
        assert_eq!(report.linpars.len(), 2);
        assert!(report.linpars.iter().all(|v| v.is_finite()));
        assert!(report.hessian.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn morse_arm_hessian_is_finite() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let g = Array1::from(vec![-0.3, 0.0, 0.0, 0.3, 0.0, 0.0]);
        let z = [6u8, 8];
        let opts = ForceMatchOpts::default().with_kinds(vec![PairKind::Morse]);
        let report = force_match(x.view(), g.view(), &z, &opts).unwrap();
        assert_eq!(report.nonlinpars.len(), 1);
        assert!(report.nonlinpars[0] >= 1.0);
        assert!(report.hessian.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn lj_kernel_matches_sella_update_hess() {
        let mut h = Array2::<f64>::zeros((6, 6));
        let xij = [1.0_f64, 0.0, 0.0];
        let c6 = 1.0_f64;
        let c12 = 0.0_f64;
        let r2 = 1.0_f64;
        let r8 = r2.powi(4);
        let r10 = r8 * r2;
        let r14 = r10 * r2 * r2;
        let r16 = r8 * r8;
        let diag = -12.0 * c12 / r14 + 6.0 * c6 / r8;
        let rest = 168.0 * c12 / r16 - 48.0 * c6 / r10;
        accumulate_pair(&mut h, 0, 1, xij, diag, rest);
        assert!((diag - 6.0).abs() < 1e-14);
        assert!((rest + 48.0).abs() < 1e-14);
        assert!((h[(0, 0)] - (diag + rest)).abs() < 1e-12);
        assert!((h[(1, 1)] - diag).abs() < 1e-12);
        assert!((h[(0, 3)] + h[(0, 0)]).abs() < 1e-12);
    }

    #[test]
    fn force_match_on_com_stays_on_the_set() {
        let x = pack_cart(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]);
        let mut cons = Constraints::new(3).unwrap();
        cons.fix_com(x.view()).unwrap();
        assert!(cons.residual_norm(x.view()).unwrap() < 1e-14);
        let g = Array1::from(vec![0.1, 0.0, 0.0, -0.05, 0.02, 0.0, -0.05, -0.02, 0.0]);
        let z = [8u8, 1, 1];
        let (y, report) =
            force_match_on(&cons, x.view(), g.view(), &z, &ForceMatchOpts::default()).unwrap();
        let res = cons.residual_norm(y.view()).unwrap();
        assert!(res < 1e-10, "force_match retract left the COM set: {res}");
        let v = Array1::from_elem(9, 0.2);
        let pv = project_force_match(&cons, &x, &v);
        let y2 = retract_force_match(&cons, &x, &pv, 1e-4);
        assert!(cons.residual_norm(y2.view()).unwrap() < 1e-10);
        let tv = transport_force_match(&cons, &x, &y2, &pv);
        assert_eq!(tv.len(), 9);
        assert!(report.hessian.iter().all(|v| v.is_finite()));
        let force = force_target(g.view());
        let step = newton_increment(&report.hessian, &force);
        let mut hs = Array1::zeros(9);
        for i in 0..9 {
            for j in 0..9 {
                hs[i] += report.hessian[(i, j)] * step[j];
            }
        }
        let mut resid = hs;
        axpy(-1.0, force.view(), &mut resid);
        assert!(
            nrm2(resid.view()) < 1e-4,
            "Newton increment does not use the seed Hessian"
        );
    }

    #[test]
    fn covalent_radius_matches_ase_cordero() {
        assert!((covalent_radius(21) - 1.70).abs() < 1e-12);
        assert!((covalent_radius(27) - 1.26).abs() < 1e-12);
        assert!((covalent_radius(96) - 1.69).abs() < 1e-12);
        assert!((covalent_radius(97) - 0.20).abs() < 1e-12);
        assert!((covalent_radius(6) - 0.76).abs() < 1e-12);
    }

    #[test]
    fn cutoff_equality_is_a_bond() {
        let r0 = covalent_radius(6) + covalent_radius(6);
        let r = 1.5 * r0;
        let x = Array1::from(vec![0.0, 0.0, 0.0, r, 0.0, 0.0]);
        let z = [6u8, 6];
        let pairs = covalent_pairs(x.view(), &z, 1.5).unwrap();
        assert_eq!(pairs, vec![[0, 1]]);
        let opts = ForceMatchOpts::default()
            .with_kinds(vec![PairKind::Bond])
            .with_bond_scale(1.5)
            .with_rcut_factor(10.0)
            .with_tvecs(vec![[0.0, 0.0, 0.0]]);
        let set = collect_pairs(x.view(), &z, &opts).unwrap();
        assert_eq!(set.bond.len(), 1);
    }

    #[test]
    fn one_atom_force_match_is_identity() {
        let x = Array1::from(vec![0.0, 0.0, 0.0]);
        let g = Array1::from(vec![0.1, 0.0, 0.0]);
        let z = [6u8];
        let report = force_match(x.view(), g.view(), &z, &ForceMatchOpts::default()).unwrap();
        assert_eq!(report.linpars.len(), 0);
        assert_eq!(report.hessian, Array2::<f64>::eye(3));
        let extra = ForceMatchOpts::default().with_tvecs(vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]);
        let report = force_match(x.view(), g.view(), &z, &extra).unwrap();
        assert_eq!(report.linpars.len(), 0);
        assert_eq!(report.hessian, Array2::<f64>::eye(3));
    }

    #[test]
    fn rmin_ignores_self_image_tvecs() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0]);
        let z = [10u8, 10];
        let opts = ForceMatchOpts::default()
            .with_kinds(vec![PairKind::Lj])
            .with_tvecs(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            .with_rcut_factor(3.0);
        let set = collect_pairs(x.view(), &z, &opts).unwrap();
        let n_ij = set
            .lj
            .iter()
            .flat_map(|inter| inter.pairs.iter())
            .filter(|p| p.i != p.j)
            .count();
        assert!(
            n_ij >= 1,
            "self-image tvec must not shrink rcut below the i<j pair"
        );
    }

    #[test]
    fn rcut_uses_closest_tvec_image() {
        let x_far = Array1::from(vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0]);
        let x_near = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let g = Array1::from(vec![-0.1, 0.0, 0.0, 0.1, 0.0, 0.0]);
        let z = [10u8, 10];
        let far = ForceMatchOpts::default()
            .with_kinds(vec![PairKind::Lj])
            .with_tvecs(vec![[0.0, 0.0, 0.0], [-9.0, 0.0, 0.0]]);
        let near = ForceMatchOpts::default()
            .with_kinds(vec![PairKind::Lj])
            .with_tvecs(vec![[0.0, 0.0, 0.0]]);
        let h_far = force_match(x_far.view(), g.view(), &z, &far).unwrap();
        let h_near = force_match(x_near.view(), g.view(), &z, &near).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert!((h_far.hessian[(i, j)] - h_near.hessian[(i, j)]).abs() < 1e-10);
            }
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use ndarray::Array1;
    use rgmin::vecops::dot;

    #[test]
    fn water_pairs_are_the_two_oh_bonds() {
        let x = Array1::from(vec![
            0.0, 0.0, 0.0, // O
            0.96, 0.0, 0.0, // H
            -0.24, 0.93, 0.0, // H
        ]);
        let z = [8u8, 1, 1];
        let pairs = covalent_pairs(x.view(), &z, 1.3).unwrap();
        assert_eq!(pairs.len(), 2);
        assert!(pairs.contains(&[0, 1]));
        assert!(pairs.contains(&[0, 2]));
    }

    #[test]
    fn cutoff_equality_is_a_bond() {
        let rc = covalent_radius(6);
        let scale = 1.5;
        let r = scale * (rc + rc);
        let x = Array1::from(vec![0.0, 0.0, 0.0, r, 0.0, 0.0]);
        let z = [6u8, 6];
        let pairs = covalent_pairs(x.view(), &z, scale).unwrap();
        assert_eq!(pairs, vec![[0, 1]]);
    }

    #[test]
    fn fitted_hessian_is_symmetric_and_finite() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0]);
        let g = Array1::from(vec![-0.2, 0.0, 0.0, 0.2, 0.0, 0.0]);
        let z = [6u8, 6];
        let (h, ks, pairs) = force_match_hessian(x.view(), g.view(), &z, 1.5).unwrap();
        assert_eq!(pairs.len(), 1);
        assert!(ks[0].is_finite());
        for i in 0..6 {
            for j in 0..6 {
                assert!((h[(i, j)] - h[(j, i)]).abs() < 1e-12);
                assert!(h[(i, j)].is_finite());
            }
        }
        // Residual force along the bond should be smaller than |g|.
        let (col, _) = pair_force_col(x.view(), &z, pairs[0]).unwrap();
        let mut pred = Array1::zeros(6);
        for i in 0..6 {
            pred[i] = ks[0] * col[i];
        }
        let mut target = g.clone();
        target.mapv_inplace(|v| -v);
        let err = {
            let mut d = pred.clone();
            for i in 0..6 {
                d[i] -= target[i];
            }
            dot(d.view(), d.view()).sqrt()
        };
        assert!(err < 1e-8, "LS residual {err}");
    }
}

#[cfg(test)]
mod derivative_tests {
    use super::*;

    fn force(kind: PairKind, x: &Array1<f64>) -> Array1<f64> {
        let pair = Pair {
            i: 0,
            j: 1,
            xij: [x[3] - x[0], x[4] - x[1], x[5] - x[2]],
        };
        let mut jac = Array2::zeros((6, 2));
        let mut dfn = Array3::zeros((6, 1, 2));
        match kind {
            PairKind::Lj => lj_force(&pair, 0, &mut jac),
            PairKind::Buckingham => buck_force(&pair, 0, 0, 1.7, &mut jac, &mut dfn),
            PairKind::Morse => morse_force(&pair, 0, 0, 1.7, &mut jac, &mut dfn),
            PairKind::Bond => bond_force(&pair, 0, 0, 0.9, &mut jac, &mut dfn),
        }
        &jac.column(0) * 1.3 + &jac.column(1) * 0.8
    }

    #[test]
    fn every_pair_hessian_differentiates_its_physical_force() {
        let x = Array1::from(vec![0.1, -0.2, 0.3, 1.3, 0.5, 0.1]);
        let pair = Pair {
            i: 0,
            j: 1,
            xij: [1.2, 0.7, -0.2],
        };
        let step = 1e-6;
        for kind in [
            PairKind::Lj,
            PairKind::Buckingham,
            PairKind::Morse,
            PairKind::Bond,
        ] {
            let mut hessian = Array2::zeros((6, 6));
            match kind {
                PairKind::Lj => lj_hess(&pair, 1.3, 0.8, &mut hessian),
                PairKind::Buckingham => buck_hess(&pair, 1.3, 0.8, 1.7, &mut hessian),
                PairKind::Morse => morse_hess(&pair, 1.3, 0.8, 1.7, &mut hessian),
                PairKind::Bond => sella_bond_hess(&pair, 1.3, 0.9, &mut hessian),
            }
            for col in 0..6 {
                let mut plus = x.clone();
                plus[col] += step;
                let mut minus = x.clone();
                minus[col] -= step;
                let numerical = (force(kind, &minus) - force(kind, &plus)) / (2.0 * step);
                for row in 0..6 {
                    let exact = hessian[(row, col)];
                    assert!(
                        (exact - numerical[row]).abs() < 2e-7 * (1.0 + exact.abs()),
                        "{kind:?} Hessian ({row},{col}): analytic={exact}, force derivative={}",
                        numerical[row]
                    );
                }
            }
        }
    }

    /// L-BFGS-B of SciPy with Sella's settings, on an independent copy of
    /// the objective and from the same start, ends at the residuals given
    /// here. Both solvers stop once a step gains less than 1e-8 of the
    /// value; the bound leaves ten such steps.
    #[test]
    fn a_fit_ends_at_the_minimum_an_independent_solver_finds() {
        let cases = [
            (
                vec![PairKind::Bond],
                vec![8u8, 1, 6, 1, 7, 7, 1],
                vec![
                    0.0, 0.0, 0.0, 0.259, -0.053, 0.857, 0.414, -1.14, 0.269, -0.314, -1.378,
                    0.972, -0.215, -0.582, -1.016, 0.228, -2.617, -0.639, 0.688, -1.567, -0.53,
                ],
                vec![
                    0.926, -3.936, -2.383, 0.151, 4.785, 1.236, -0.285, 3.416, -2.375, -1.646,
                    -2.886, 4.02, -1.849, 7.268, 0.078, -0.155, -7.76, -2.477, 2.856, -1.02, 2.05,
                ],
                21.00980365,
            ),
            (
                vec![PairKind::Buckingham, PairKind::Bond],
                vec![1u8, 8, 8, 8, 8, 1, 8, 1],
                vec![
                    0.0, 0.0, 0.0, -0.504, 0.068, 0.829, -2.035, 0.489, 0.779, -0.028, 0.091,
                    -1.204, -0.762, -0.686, -0.641, 0.19, 1.075, -0.576, -2.928, 1.472, -0.165,
                    -1.756, -0.078, 1.601,
                ],
                vec![
                    2.227, -1.265, 3.824, 3.555, -0.148, 5.056, -3.711, 1.016, 2.449, -2.118,
                    -2.496, -3.853, 0.837, -3.584, -6.324, 2.036, 6.59, -1.695, -2.634, 3.063,
                    -1.715, -1.909, -0.656, 4.432,
                ],
                4.822899886,
            ),
        ];
        for (kinds, z, x, g, reference) in cases {
            let (x, g) = (Array1::from(x), Array1::from(g));
            let opts = ForceMatchOpts::default().with_kinds(kinds);
            let report = force_match(x.view(), g.view(), &z, &opts).unwrap();
            let set = collect_pairs(x.view(), &z, &opts).unwrap();
            let target = force_target(g.view());
            let (residual, _) =
                objective_grad(&set, x.len(), &target, report.nonlinpars.view()).unwrap();
            assert!(
                (residual / reference - 1.0).abs() < 1e-7,
                "{residual} against {reference}"
            );
        }
    }

    #[test]
    fn bond_only_keeps_covalent_r0_when_chi_is_flat() {
        let r0 = covalent_radius(6) + covalent_radius(6);
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.4, 0.0, 0.0]);
        let stretch = 1.4 - r0;
        let g = Array1::from(vec![-stretch, 0.0, 0.0, stretch, 0.0, 0.0]);
        let opts = ForceMatchOpts::default().with_kinds(vec![PairKind::Bond]);
        let report = force_match(x.view(), g.view(), &[6, 6], &opts).unwrap();
        assert!((report.nonlinpars[0] - r0).abs() < 1e-6);
        assert!(report.hessian.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn bad_pair_index_is_an_error_not_a_panic() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0]);
        let g = Array1::zeros(6);
        assert!(fit_bond_ks(x.view(), g.view(), &[6, 6], &[[0, 5]]).is_err());
    }

    #[test]
    fn short_self_image_does_not_poison_the_hessian() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
        let g = Array1::from(vec![-0.1, 0.0, 0.0, 0.1, 0.0, 0.0]);
        let opts = ForceMatchOpts::default()
            .with_kinds(vec![PairKind::Lj])
            .with_tvecs(vec![[0.0, 0.0, 0.0], [1e-8, 0.0, 0.0]])
            .with_rcut_factor(3.0);
        let report = force_match(x.view(), g.view(), &[10, 10], &opts).unwrap();
        assert!(report.hessian.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn newton_step_stays_bounded_with_a_net_force() {
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0]);
        let g = Array1::from(vec![-0.2, 0.0, 0.0, 0.2, 0.5, 0.0]);
        let (h, _, _) = force_match_hessian(x.view(), g.view(), &[6, 6], 1.5).unwrap();
        let force = force_target(g.view());
        let step = newton_increment(&h, &force);
        assert!(step.iter().all(|v| v.is_finite()));
        assert!(nrm2(step.view()) < 1.0e6 * nrm2(force.view()).max(1.0));
    }
}
