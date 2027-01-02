//! Sella cell log-deformation chart: `L = logm(F) * factor`,
//! `F = cell @ inv(orig)`.
//!
//! 3x3 `expm` / `logm` are scaling-and-squaring plus a Taylor series.
//! Dest packs either raw lattice entries or this `L` chart. Niggli
//! on the log chart transforms the cell Hessian by `T = J_old^{-1} J_new`.
//!
//! Units and shapes: the lattice is three row vectors in Angstrom, stored as
//! a [`M3`] (`a[i]` is lattice vector `i`) or as nine row-major numbers
//! `[a_x, a_y, a_z, b_x, ...]`. In the entries chart the packed parameters
//! are those lattice entries in Angstrom; in the log chart they are the
//! dimensionless entries of `L`. The cell block of a packed gradient is
//! `dE/dC` in eV/Angstrom (entries chart) or eV (log chart). A mask of nine
//! flags picks the free entries, and packed vectors hold the free ones in
//! row-major order. Failures are [`SaddleError::Shape`], for a singular
//! cell or a mismatched increment.

use ndarray::{Array1, Array2};

use crate::error::SaddleError;
use crate::mic::Cell;
use crate::vec3::angle_deg;

/// How the nine lattice numbers enter the packed PES.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CellChart {
    /// Masked row-major lattice entries.
    #[default]
    Entries,
    /// Sella `L = logm(F) * factor` with `F = cell @ inv(orig)`, dimensionless.
    /// Ordinal 1.
    LogDeform,
}

impl CellChart {
    /// C / Python ordinal: 0 for [`CellChart::Entries`], 1 for [`CellChart::LogDeform`].
    pub const fn to_abi(self) -> i32 {
        match self {
            Self::Entries => 0,
            Self::LogDeform => 1,
        }
    }

    /// Inverse of [`CellChart::to_abi`]; any other ordinal is `None`.
    pub const fn try_from_abi(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Entries),
            1 => Some(Self::LogDeform),
            _ => None,
        }
    }
}

/// A 3x3 matrix as three rows. As a lattice, row `i` is lattice vector `i`.
pub type M3 = [[f64; 3]; 3];

/// Rows `[c[0..3], c[3..6], c[6..9]]` of a nine-number row-major array.
pub fn m3_from_row9(c: [f64; 9]) -> M3 {
    [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]]
}

/// Inverse of [`m3_from_row9`]: the nine entries in row-major order.
pub fn m3_to_row9(a: M3) -> [f64; 9] {
    [
        a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2],
    ]
}

/// The 3x3 identity.
pub(crate) fn m3_eye() -> M3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Entrywise sum `a + b`.
pub(crate) fn m3_add(a: M3, b: M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] + b[i][j];
        }
    }
    c
}

/// Entrywise difference `a - b`.
pub(crate) fn m3_sub(a: M3, b: M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] - b[i][j];
        }
    }
    c
}

/// Product `s a`.
pub(crate) fn m3_scale(s: f64, a: M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = s * a[i][j];
        }
    }
    c
}

/// Matrix product `a b`.
pub fn m3_mul(a: M3, b: M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

fn frobenius(a: M3) -> f64 {
    let mut s = 0.0;
    for row in a {
        for value in row {
            s += value * value;
        }
    }
    s.sqrt()
}

/// Determinant of `a`.
pub fn m3_det(a: M3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Inverse of `a`.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `|det a|` is below `1e-18`, a singular cell.
pub fn m3_inv(a: M3) -> Result<M3, SaddleError> {
    let d = m3_det(a);
    if d.abs() < 1e-18 {
        return Err(SaddleError::Shape("singular 3x3 cell".into()));
    }
    let mut c = [[0.0; 3]; 3];
    c[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d;
    c[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d;
    c[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d;
    c[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d;
    c[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d;
    c[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d;
    c[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d;
    c[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d;
    c[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d;
    Ok(c)
}

fn sqrtm_db(a: M3) -> Result<M3, SaddleError> {
    let mut y = a;
    let mut z = m3_eye();
    for _ in 0..16 {
        let yi = m3_inv(y)?;
        let zi = m3_inv(z)?;
        let y1 = m3_scale(0.5, m3_add(y, zi));
        let z1 = m3_scale(0.5, m3_add(z, yi));
        if frobenius(m3_sub(y1, y)) < 1e-14 {
            return Ok(y1);
        }
        y = y1;
        z = z1;
    }
    Ok(y)
}

/// Scaling-and-squaring Taylor `expm` on a 3x3: `u` is halved while its Frobenius
/// norm exceeds 0.5 (at most 8 times) and a 13-term series follows, so it is
/// accurate for the small deformations of a cell, not for a matrix of norm
/// above about 100.
///
/// # Examples
///
/// ```
/// use rgsaddle::cell_log::{expm_3x3, logm_3x3};
///
/// let u = [[0.01, 0.02, 0.0], [0.0, -0.01, 0.0], [0.0, 0.0, 0.005]];
/// let back = logm_3x3(expm_3x3(u))?;
/// for i in 0..3 {
///     for j in 0..3 {
///         assert!((back[i][j] - u[i][j]).abs() < 0.001);
///     }
/// }
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
pub fn expm_3x3(u: M3) -> M3 {
    let mut a = u;
    let mut s = 0u32;
    while frobenius(a) > 0.5 && s < 8 {
        a = m3_scale(0.5, a);
        s += 1;
    }
    let mut term = m3_eye();
    let mut sum = m3_eye();
    for k in 1..14 {
        term = m3_mul(term, a);
        term = m3_scale(1.0 / k as f64, term);
        sum = m3_add(sum, term);
    }
    for _ in 0..s {
        sum = m3_mul(sum, sum);
    }
    sum
}

/// Inverse-scaling plus series `logm` on a 3x3 near GL+(3): `f` is replaced by its
/// square root until `|f - 1|` is at most 0.3 (at most 12 times) and an
/// 17-term series follows.
///
/// # Errors
///
/// [`SaddleError::Shape`] when a square root meets a singular matrix.
pub fn logm_3x3(f: M3) -> Result<M3, SaddleError> {
    let mut a = f;
    let mut s = 0u32;
    while frobenius(m3_sub(a, m3_eye())) > 0.3 && s < 12 {
        a = sqrtm_db(a)?;
        s += 1;
    }
    let x = m3_sub(a, m3_eye());
    let mut xk = x;
    let mut sum = x;
    for k in 2..18 {
        xk = m3_mul(xk, x);
        let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
        sum = m3_add(sum, m3_scale(sign / k as f64, xk));
    }
    Ok(m3_scale((1u32 << s) as f64, sum))
}

/// Finite-difference Frechet derivative `d expm(U)[E]`: a central difference of
/// [`expm_3x3`] with step `1e-7` times the larger of 1 and `|U|`.
pub fn expm_frechet(u: M3, e: M3) -> M3 {
    let n = frobenius(u).max(1.0);
    let eps = 1e-7 * n;
    let plus = expm_3x3(m3_add(u, m3_scale(eps, e)));
    let minus = expm_3x3(m3_sub(u, m3_scale(eps, e)));
    m3_scale(0.5 / eps, m3_sub(plus, minus))
}

/// Packed Hessian dest can rewrite (niggli `T`). Holds a square matrix over the
/// packed coordinates, atoms first and the free cell entries last.
pub struct PackedHess {
    b: Array2<f64>,
}

impl PackedHess {
    /// Identity Hessian of dimension `n`.
    pub fn identity(n: usize) -> Self {
        Self { b: Array2::eye(n) }
    }

    /// Wrap a square matrix `b`, in eV per squared packed unit.
    pub fn from_matrix(b: Array2<f64>) -> Self {
        Self { b }
    }

    /// The current Hessian.
    pub fn hessian(&self) -> &Array2<f64> {
        &self.b
    }

    /// Reset to the identity of the same dimension.
    pub fn forget(&mut self) {
        let n = self.b.nrows();
        self.b = Array2::eye(n);
    }

    /// BFGS secant update with step `s` and gradient difference `y`; see
    /// [`crate::qn::update_h`] (a pair with `||s|| < 1e-8` or a wrong length is skipped).
    pub fn update(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        crate::qn::update_h(&mut self.b, s, y, crate::qn::HessUpdate::Bfgs);
    }

    /// TS-BFGS secant update; see [`crate::qn::HessUpdate::TsBfgs`] and
    /// [`crate::qn::update_h`].
    pub fn update_ts(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        crate::qn::update_h(&mut self.b, s, y, crate::qn::HessUpdate::TsBfgs);
    }
}

/// Living cell chart: lattice, reference, mask, log vs entries.
///
/// # Examples
///
/// ```
/// use ndarray::array;
/// use rgsaddle::cell_log::{CellChart, CellState};
/// use rgsaddle::mic::Cell;
///
/// let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
/// let mut state = CellState::new(cell, 8);
/// state.set_kind(CellChart::LogDeform);
/// // Free entries: the three diagonal ones (indices 0, 4, 8).
/// state.set_mask([true, false, false, false, true, false, false, false, true]);
/// assert_eq!(state.n_cell_dof(), 3);
/// // Strain the x vector by exp(0.8 / 8) in the log chart (factor 8 = atom count).
/// state.kick_params(&array![0.8, 0.0, 0.0])?;
/// let stretched = 10.0 * (0.8f64 / 8.0).exp();
/// assert!((state.lattice()[0][0] - stretched).abs() < 0.001);
/// # Ok::<(), rgsaddle::SaddleError>(())
/// ```
#[derive(Clone, Debug)]
pub struct CellState {
    cell: Cell,
    orig: [f64; 9],
    mask: [bool; 9],
    factor: f64,
    kind: CellChart,
}

impl CellState {
    /// Entries chart with every entry free. `cell` is the reference cell (Angstrom) and
    /// the log factor is `max(n_atoms, 1)`, as Sella uses the atom count.
    pub fn new(cell: Cell, n_atoms: usize) -> Self {
        let orig = cell9_of(&cell);
        Self {
            cell,
            orig,
            mask: [true; 9],
            factor: (n_atoms as f64).max(1.0),
            kind: CellChart::Entries,
        }
    }

    /// Simulation cell. Row i is lattice vector a_i.
    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    /// Replace the cell (Angstrom).
    ///
    /// The new cell also becomes the reference of the log chart.
    pub fn set_cell(&mut self, cell: Cell) {
        self.orig = cell9_of(&cell);
        self.cell = cell;
    }

    /// Choose which of the nine row-major lattice entries are free. The mask is not
    /// validated; later increments must have one entry per free flag.
    pub fn set_mask(&mut self, mask: [bool; 9]) {
        self.mask = mask;
    }

    /// The nine free flags, row-major.
    pub fn mask(&self) -> [bool; 9] {
        self.mask
    }

    /// The active chart.
    pub fn kind(&self) -> CellChart {
        self.kind
    }

    /// Select the chart. Choosing [`CellChart::LogDeform`] makes the current cell the
    /// reference, so the log parameters start at zero.
    pub fn set_kind(&mut self, kind: CellChart) {
        self.kind = kind;
        if kind == CellChart::LogDeform {
            self.orig = cell9_of(&self.cell);
        }
    }

    /// Set the log-chart factor. A value that is not positive (NaN included) is
    /// ignored.
    pub fn set_factor(&mut self, factor: f64) {
        if factor > 0.0 {
            self.factor = factor;
        }
    }

    /// The log-chart factor.
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// Number of free lattice entries (set flags in the mask).
    pub fn n_cell_dof(&self) -> usize {
        self.mask.iter().filter(|b| **b).count()
    }

    /// The nine lattice entries in Angstrom, row-major.
    pub fn cell9(&self) -> [f64; 9] {
        cell9_of(&self.cell)
    }

    /// The lattice as three row vectors in Angstrom.
    pub fn lattice(&self) -> [[f64; 3]; 3] {
        lattice_of(&self.cell)
    }

    /// Changes of the free parameters and of the held entries per radian that
    /// the cell turns about a Cartesian axis.
    pub(crate) fn turning(&self, axis: usize) -> Result<(Array1<f64>, [f64; 9]), SaddleError> {
        const ANGLE: f64 = 1e-5;
        let turned = |angle: f64| -> Result<(Array1<f64>, [f64; 9]), SaddleError> {
            let (sin, cos) = rgsafemath_core::sincos_certified(angle);
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut cell = self.cell9();
            for row in cell.as_chunks_mut::<3>().0 {
                (row[b], row[c]) = (cos * row[b] - sin * row[c], sin * row[b] + cos * row[c]);
            }
            let mut state = self.clone();
            state.apply_cell9(cell)?;
            Ok((state.params()?, cell))
        };
        let ((ahead, cell_ahead), (behind, cell_behind)) = (turned(ANGLE)?, turned(-ANGLE)?);
        let held = std::array::from_fn(|i| {
            if self.mask[i] {
                0.0
            } else {
                (cell_ahead[i] - cell_behind[i]) / (2.0 * ANGLE)
            }
        });
        Ok(((ahead - behind) / (2.0 * ANGLE), held))
    }

    fn apply_cell9(&mut self, c: [f64; 9]) -> Result<(), SaddleError> {
        self.cell = cell_from_row9(c, self.cell.origin())?;
        Ok(())
    }

    /// The free cell parameters in the active chart, row-major over the mask: lattice
    /// entries in Angstrom, or entries of `L`.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the reference cell is singular (log chart).
    pub fn params(&self) -> Result<Array1<f64>, SaddleError> {
        let raw = match self.kind {
            CellChart::Entries => self.cell9(),
            CellChart::LogDeform => m3_to_row9(self.log_deform()?),
        };
        let mut p = Array1::zeros(self.n_cell_dof());
        let mut k = 0;
        for (i, value) in raw.iter().enumerate() {
            if self.mask[i] {
                p[k] = *value;
                k += 1;
            }
        }
        Ok(p)
    }

    fn log_deform(&self) -> Result<M3, SaddleError> {
        let f = m3_mul(m3_from_row9(self.cell9()), m3_inv(m3_from_row9(self.orig))?);
        Ok(m3_scale(self.factor, logm_3x3(f)?))
    }

    /// Add a masked increment in the active chart and write the cell.
    ///
    /// `d` has one entry per free lattice entry, in the units of [`Self::params`].
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `d` does not match [`Self::n_cell_dof`] or the
    /// resulting cell is singular.
    pub fn kick_params(&mut self, d: &Array1<f64>) -> Result<(), SaddleError> {
        if d.len() != self.n_cell_dof() {
            return Err(SaddleError::Shape(
                "cell increment must match the free cell DOF".into(),
            ));
        }
        match self.kind {
            CellChart::Entries => {
                let mut c = self.cell9();
                let mut k = 0;
                for (i, value) in c.iter_mut().enumerate() {
                    if self.mask[i] {
                        *value += d[k];
                        k += 1;
                    }
                }
                self.apply_cell9(c)
            }
            CellChart::LogDeform => {
                let mut l = m3_to_row9(self.log_deform()?);
                let mut k = 0;
                for (i, value) in l.iter_mut().enumerate() {
                    if self.mask[i] {
                        *value += d[k];
                        k += 1;
                    }
                }
                let u = m3_scale(1.0 / self.factor, m3_from_row9(l));
                let f = expm_3x3(u);
                let c = m3_mul(f, m3_from_row9(self.orig));
                self.apply_cell9(m3_to_row9(c))
            }
        }
    }

    /// Convert `dE/dC` (row-major 9, eV/Angstrom) into the active chart gradient: the
    /// same entries for [`CellChart::Entries`], or `J^T dE/dC` with
    /// `J[ab, ij] = dC_ab / dL_ij` for the log chart (eV). Only the free entries are
    /// returned.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the cell or its reference is singular.
    pub fn chart_grad(&self, g_c: [f64; 9]) -> Result<Array1<f64>, SaddleError> {
        let g_raw = match self.kind {
            CellChart::Entries => g_c,
            CellChart::LogDeform => {
                let j = self.jacobian_l_to_c()?;
                let mut g_l = [0.0; 9];
                for ij in 0..9 {
                    let mut acc = 0.0;
                    for ab in 0..9 {
                        acc += j[(ab, ij)] * g_c[ab];
                    }
                    g_l[ij] = acc;
                }
                g_l
            }
        };
        let mut out = Array1::zeros(self.n_cell_dof());
        let mut k = 0;
        for (i, value) in g_raw.iter().enumerate() {
            if self.mask[i] {
                out[k] = *value;
                k += 1;
            }
        }
        Ok(out)
    }

    /// `J[ab, ij] = d C_ab / d L_ij`.
    fn jacobian_l_to_c(&self) -> Result<Array2<f64>, SaddleError> {
        let orig = m3_from_row9(self.orig);
        let f = m3_mul(m3_from_row9(self.cell9()), m3_inv(orig)?);
        let u = logm_3x3(f)?;
        let mut j = Array2::<f64>::zeros((9, 9));
        for ij in 0..9 {
            let mut e = [[0.0; 3]; 3];
            e[ij / 3][ij % 3] = 1.0 / self.factor;
            let df = expm_frechet(u, e);
            let dc = m3_mul(df, orig);
            let row = m3_to_row9(dc);
            for ab in 0..9 {
                j[(ab, ij)] = row[ab];
            }
        }
        Ok(j)
    }

    /// Niggli-reduce when some cell angle is more than `angle_threshold` degrees from
    /// 90. `niggli_fn` maps the three lattice vectors to the reduced ones. Returns
    /// `(applied, T_masked)`: `T` is `ncell x ncell` on the log chart and `None` for
    /// the entries chart or when nothing was applied. The cell and the log reference
    /// are replaced when reduction applies.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when the cell, its reference or the reduced cell is
    /// singular.
    pub fn maybe_niggli(
        &mut self,
        angle_threshold: f64,
        niggli_fn: impl Fn([f64; 3], [f64; 3], [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]),
    ) -> Result<(bool, Option<Array2<f64>>), SaddleError> {
        let [a, b, c] = lattice_of(&self.cell);
        let angs = [angle_deg(b, c), angle_deg(a, c), angle_deg(a, b)];
        let max_dev = angs
            .iter()
            .map(|x| (x - 90.0).abs())
            .fold(0.0_f64, f64::max);
        if max_dev <= angle_threshold {
            return Ok((false, None));
        }
        let t = if self.kind == CellChart::LogDeform {
            Some(self.niggli_t(niggli_fn)?)
        } else {
            let (a2, b2, c2) = niggli_fn(a, b, c);
            self.cell = cell_from_vecs(a2, b2, c2, self.cell.origin())?;
            self.orig = cell9_of(&self.cell);
            None
        };
        Ok((true, t))
    }

    fn niggli_t(
        &mut self,
        niggli_fn: impl Fn([f64; 3], [f64; 3], [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]),
    ) -> Result<Array2<f64>, SaddleError> {
        let j_old = self.jacobian_l_to_c()?;
        let [a, b, c] = lattice_of(&self.cell);
        let (a2, b2, c2) = niggli_fn(a, b, c);
        self.cell = cell_from_vecs(a2, b2, c2, self.cell.origin())?;
        self.orig = cell9_of(&self.cell);
        let orig = m3_from_row9(self.orig);
        let t_full = solve_3n(&j_old, &j_new_l0(orig, self.factor))?;
        let idx: Vec<usize> = (0..9).filter(|&i| self.mask[i]).collect();
        let m = idx.len();
        let mut t = Array2::<f64>::zeros((m, m));
        for (p, &ia) in idx.iter().enumerate() {
            for (q, &ib) in idx.iter().enumerate() {
                t[(p, q)] = t_full[(ia, ib)];
            }
        }
        Ok(t)
    }
}

fn j_new_l0(orig: M3, factor: f64) -> Array2<f64> {
    let mut j = Array2::<f64>::zeros((9, 9));
    for i in 0..3 {
        for (jcol, row) in orig.iter().enumerate() {
            let ij = 3 * i + jcol;
            for (q, value) in row.iter().enumerate() {
                let ab = 3 * i + q;
                j[(ab, ij)] = value / factor;
            }
        }
    }
    j
}

fn solve_3n(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, SaddleError> {
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n {
        return Err(SaddleError::Shape("niggli T solve shape".into()));
    }
    let mut out = Array2::<f64>::zeros((n, b.ncols()));
    for col in 0..b.ncols() {
        let mut rhs = Array1::zeros(n);
        for i in 0..n {
            rhs[i] = b[(i, col)];
        }
        let x = crate::eigensolve::solve_dense(a.view(), rhs.view())?;
        for i in 0..n {
            out[(i, col)] = x[i];
        }
    }
    Ok(out)
}

/// Apply `H_new = T^T H_old T` on the cell block of a packed Hessian.
///
/// `h` is `n x n` with the `n_noncell` atomic coordinates first and `m` cell entries
/// last, `t` is `m x m`. The cell block becomes `T^T H_cc T` and the coupling `H_xc`
/// becomes `H_xc T` (with `H_cx` its transpose). `h` is left unchanged when the
/// shapes do not match.
pub fn transform_cell_block(h: &mut Array2<f64>, n_noncell: usize, t: &Array2<f64>) {
    let n = h.nrows();
    let m = t.nrows();
    if n != n_noncell + m || t.ncols() != m {
        return;
    }
    let mut h_cc = Array2::<f64>::zeros((m, m));
    for i in 0..m {
        for j in 0..m {
            h_cc[(i, j)] = h[(n_noncell + i, n_noncell + j)];
        }
    }
    let mut ht = Array2::<f64>::zeros((m, m));
    for i in 0..m {
        for j in 0..m {
            let mut acc = 0.0;
            for k in 0..m {
                acc += h_cc[(i, k)] * t[(k, j)];
            }
            ht[(i, j)] = acc;
        }
    }
    let mut ttht = Array2::<f64>::zeros((m, m));
    for i in 0..m {
        for j in 0..m {
            let mut acc = 0.0;
            for k in 0..m {
                acc += t[(k, i)] * ht[(k, j)];
            }
            ttht[(i, j)] = acc;
        }
    }
    for i in 0..m {
        for j in 0..m {
            h[(n_noncell + i, n_noncell + j)] = ttht[(i, j)];
        }
    }
    // coupling H_xc = H_xc @ T, H_cx = T^T @ H_cx
    let mut h_xc = Array2::<f64>::zeros((n_noncell, m));
    for i in 0..n_noncell {
        for j in 0..m {
            h_xc[(i, j)] = h[(i, n_noncell + j)];
        }
    }
    for i in 0..n_noncell {
        for j in 0..m {
            let mut acc = 0.0;
            for k in 0..m {
                acc += h_xc[(i, k)] * t[(k, j)];
            }
            h[(i, n_noncell + j)] = acc;
            h[(n_noncell + j, i)] = acc;
        }
    }
}

fn cell9_of(cell: &Cell) -> [f64; 9] {
    let [a, b, c] = lattice_of(cell);
    [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
}

pub(crate) fn lattice_of(cell: &Cell) -> [[f64; 3]; 3] {
    let o = cell.origin();
    let a = cell.cartesian([1.0, 0.0, 0.0]);
    let b = cell.cartesian([0.0, 1.0, 0.0]);
    let c = cell.cartesian([0.0, 0.0, 1.0]);
    [
        [a[0] - o[0], a[1] - o[1], a[2] - o[2]],
        [b[0] - o[0], b[1] - o[1], b[2] - o[2]],
        [c[0] - o[0], c[1] - o[1], c[2] - o[2]],
    ]
}

fn cell_from_row9(c: [f64; 9], origin: [f64; 3]) -> Result<Cell, SaddleError> {
    cell_from_vecs(
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        origin,
    )
}

fn cell_from_vecs(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    origin: [f64; 3],
) -> Result<Cell, SaddleError> {
    Cell::from_vectors(a, b, c, origin).map_err(|_| SaddleError::Shape("singular cell".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm_logm_roundtrip_near_identity() {
        let u = [[0.1, 0.02, 0.0], [0.0, -0.05, 0.01], [0.0, 0.0, 0.03]];
        let f = expm_3x3(u);
        let back = logm_3x3(f).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (back[i][j] - u[i][j]).abs() < 1e-8,
                    "logm(expm)[{i},{j}]={} vs {}",
                    back[i][j],
                    u[i][j]
                );
            }
        }
    }

    #[test]
    fn expm_of_zero_is_identity() {
        let f = expm_3x3([[0.0; 3]; 3]);
        assert!((f[0][0] - 1.0).abs() < 1e-14);
        assert!(f[0][1].abs() < 1e-14);
    }
}
