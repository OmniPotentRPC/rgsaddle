//! Geodesic interpolation on a caller supplied coordinate chart.
//!
//! Zhu, Thompson, and Martinez, J. Chem. Phys. 150, 164103 (2019),
//! doi:10.1063/1.5090303.
//!
//! The path length is the two point midpoint formula of their Eq. (17):
//! for each Cartesian segment, add the redundant coordinate distance from
//! each end to the image of the Cartesian midpoint. On a flat chart that
//! length is the polyline length, and the geodesic is the straight line
//! (Appendix A). The lower bound is the sum of the endpoint chords in
//! coordinate space (Eq. B5). The upper bound subdivides each Cartesian
//! segment into `bound_samples` equal pieces (Eq. B18, ten pieces in the
//! paper). `bound_samples` is even, so one of those pieces ends on the
//! Cartesian midpoint and the chord sum is at least the midpoint length.
//!
//! A path of `N` segments has `2N` half chords `h_k`, and Eq. (17) is
//! their sum `L`. The relaxation minimizes the path energy
//! `E = N sum h_k^2`, the discrete form of the integral of
//! `|dq/dt|^2 / 2` over `t` from 0 to 1. `L^2 <= 2E` by the
//! Cauchy-Schwarz inequality, with equality when all half chords are
//! equal, so the path of least energy is a shortest path with evenly
//! spaced images (Rumpf and Wirth, IMA J. Numer. Anal. 35, 1011 (2015),
//! doi:10.1093/imanum/dru027). `L` alone does not say where along the path
//! the images sit: its minimum is not isolated, images can run together,
//! and its gradient jumps where two of them meet.
//!
//! All interior images move together, by L-BFGS with a strong Wolfe line
//! search, so `E` falls from step to step. The search runs in the staging
//! variables `y` of a chain with fixed ends (Tuckerman, Berne, Martyna, and
//! Klein, J. Chem. Phys. 99, 2796 (1993), doi:10.1063/1.465188):
//!
//! `x_i = (x_0 + i x_{i+1}) / (i + 1) + sqrt(i / (N (i + 1))) y_i`.
//!
//! On a flat chart `E = |x_N - x_0|^2 / 2 + |y|^2 / 2`, so a step of
//! steepest descent from `y` ends at `y = 0`, the straight line, for any
//! number of images. [`GeodesicConfig::max_move`] caps a step at
//! `|dy| = 2 max_move`, which moves no image farther than `max_move`. One
//! step reaches the line when `|y|` is at most `2 max_move`, and a longer
//! way takes `|y| / (2 max_move)` steps, rounded up. In the Cartesian rows
//! the curvatures of the same energy spread by a factor near
//! `(2N / pi)^2`, and sweeps over one image at a time (Algorithm 2) shrink
//! its smoothest error by only `cos^2(pi / N)` per forward pass, 0.99 for
//! 32 images.
//!
//! The run ends with a pass that moves no image by more than `step_tol` and
//! leaves the norm of `dE/dy` under `grad_tol`. A path whose lower bound is
//! then under `lower_ratio` times the length, or whose upper bound is over
//! `upper_ratio` times the length, gets Cartesian midpoints on the loose
//! segments and starts again.
//!
//! [`geodesic_interpolate`] builds the first path from the two endpoints
//! by their Algorithm 3. The target is the average of the redundant
//! coordinates, `q_mid = (q(A) + q(B)) / 2`, not the coordinates of the
//! Cartesian average. Ten starts alternate between the reactant (odd
//! starts) and the product (even starts), each with Gaussian noise of
//! scale 0.1 from the seeded generator of [`GeodesicConfig::seed`]. Each
//! start minimizes `|q(x) - q_mid|^2`, the shortest three point path
//! `[A, x, B]` is relaxed with the middle image free, and the images are
//! copied onto thirds of the path before the final relaxation.
//!
//! The inverse-distance sequential path is
//! [`crate::idpp::sidpp_alternating_inverse_distance_path`]. The Morse chart's inverse
//! term is a coordinate weight, not that target blend.

use minimage::Cell;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, s};

use crate::error::SaddleError;
use crate::stats::Rng;

/// Morse exponent of Zhu, Thompson, and Martinez, Eq. (7).
pub const MORSE_ALPHA: f64 = 1.7;
/// Morse weight of the inverse distance term, Eq. (7).
pub const MORSE_BETA: f64 = 0.01;

/// Distances at or below this are not a Morse pair. The inverse term is undefined there.
const MORSE_DISTANCE_FLOOR: f64 = 1e-12;
/// Slack of one segment in the bound tests, so a segment of no length is tight.
const CHORD_FLOOR: f64 = 1e-14;
/// Weight of each endpoint in a Cartesian midpoint.
const MIDPOINT_WEIGHT: f64 = 0.5;
/// First L-BFGS trial step, in the coordinate unit of the path.
const INITIAL_STEP: f64 = 1.0;
/// Noisy starts of Algorithm 3: odd starts begin at the reactant, even starts at the product.
const START_COUNT: usize = 10;
/// Scale of the Gaussian noise added to a start, in the path's length unit (Algorithm 3).
const START_NOISE: f64 = 0.1;

const DEFAULT_STEP_TOL: f64 = 1e-6;
const DEFAULT_GRAD_TOL: f64 = 1e-6;
const DEFAULT_MAX_MOVE: f64 = 0.5;
const DEFAULT_LOWER_RATIO: f64 = 0.95;
const DEFAULT_UPPER_RATIO: f64 = 1.1;
const DEFAULT_MAX_SWEEPS: usize = 40;
const DEFAULT_MAX_ITERATIONS: usize = 40;
const DEFAULT_MEMORY: usize = 8;
const DEFAULT_BOUND_SAMPLES: usize = 10;
const DEFAULT_MAX_IMAGES: usize = 32;
const DEFAULT_SEED: u64 = 0;

/// Redundant coordinates `q(x)` and the Wilson B matrix `dq/dx`.
///
/// `eval` writes `q` with length [`n_coords`](Self::n_coords) and `b`
/// with that many rows and one column per component of `x`. Both are
/// finite on success. [`n_coords`](Self::n_coords) does not change
/// between calls. The optimizers call `eval` from the thread that
/// entered them, and the chart must be [`Sync`] because the stepper
/// stores the objective as a shared value.
pub trait GeodesicChart: Sync {
    /// Number of redundant coordinates.
    fn n_coords(&self) -> usize;

    /// Periodic cell of the Cartesian rows, or `None` in free space.
    ///
    /// With a cell, a row holds one 3-vector per atom. Every midpoint,
    /// sample, and inserted image of the path moves along the
    /// [`minimage::Cell::displacement`] of its two ends, so a segment
    /// that crosses the box takes the short way. The chart must apply the
    /// same convention to its own distances. The cell should be
    /// tilt-reduced, the engine convention of [`minimage`].
    fn cell(&self) -> Option<&Cell> {
        None
    }

    /// Write `q(x)` and `dq/dx` (`b` is row major, one row per coordinate).
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `q` or `b` does not match `x`, and
    /// [`SaddleError::Invalid`] or [`SaddleError::NonFinite`] when the
    /// chart is undefined at `x`.
    fn eval(
        &self,
        x: ArrayView1<f64>,
        q: &mut Array1<f64>,
        b: &mut Array2<f64>,
    ) -> Result<(), SaddleError>;
}

/// Pairwise Morse coordinates of Eq. (7).
///
/// For atoms `i < j`, with `r` the minimum image distance and
/// `r_e` the sum of their covalent radii,
///
/// `q = exp(-alpha (r - r_e) / r_e) + beta r_e / r`.
///
/// Pairs are stored in lexicographic order. `radii.len()` is the atom
/// count, and every path row has `3 * radii.len()` Cartesian components.
///
/// Non-exhaustive: start from [`MorsePairChart::new`] or [`Default`] and
/// chain the `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MorsePairChart {
    /// Covalent radius of each atom, in the path's length unit. Finite and positive.
    ///
    /// Private so a replacement goes through [`Self::with_radii`], which repeats
    /// the check in [`Self::new`].
    radii: Array1<f64>,
    /// Exponent weight. The paper uses [`MORSE_ALPHA`]. Finite.
    pub alpha: f64,
    /// Inverse distance weight. The paper uses [`MORSE_BETA`]. Finite.
    pub beta: f64,
    /// Periodic cell. `None` is free space.
    pub cell: Option<Cell>,
}

with_setters!(MorsePairChart {
    with_alpha => alpha: val f64,
    with_beta => beta: val f64,
    with_cell => cell: opt Cell,
});

impl Default for MorsePairChart {
    fn default() -> Self {
        Self {
            radii: Array1::zeros(0),
            alpha: MORSE_ALPHA,
            beta: MORSE_BETA,
            cell: None,
        }
    }
}

impl MorsePairChart {
    /// Chart with the paper's alpha and beta, in free space.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `radii` is empty, and
    /// [`SaddleError::Invalid`] when a radius is not finite and positive.
    pub fn new(radii: Array1<f64>) -> Result<Self, SaddleError> {
        check_morse_radii(&radii)?;
        Ok(Self {
            radii,
            alpha: MORSE_ALPHA,
            beta: MORSE_BETA,
            cell: None,
        })
    }

    /// Covalent radius of each atom.
    pub fn radii(&self) -> ndarray::ArrayView1<'_, f64> {
        self.radii.view()
    }

    /// Replace the covalent radii.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when `radii` is empty, and
    /// [`SaddleError::Invalid`] when a radius is not finite and positive.
    pub fn with_radii(mut self, radii: Array1<f64>) -> Result<Self, SaddleError> {
        check_morse_radii(&radii)?;
        self.radii = radii;
        Ok(self)
    }
}

fn check_morse_radii(radii: &Array1<f64>) -> Result<(), SaddleError> {
    if radii.is_empty() {
        return Err(SaddleError::Shape(
            "Morse chart needs a covalent radius per atom".into(),
        ));
    }
    if radii.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return Err(SaddleError::Invalid(
            "Morse covalent radii must be finite and positive".into(),
        ));
    }
    Ok(())
}

impl GeodesicChart for MorsePairChart {
    fn n_coords(&self) -> usize {
        let n = self.radii.len();
        n.saturating_mul(n.saturating_sub(1)) / 2
    }

    fn cell(&self) -> Option<&Cell> {
        self.cell.as_ref()
    }

    fn eval(
        &self,
        x: ArrayView1<f64>,
        q: &mut Array1<f64>,
        b: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let n = self.radii.len();
        let nq = self.n_coords();
        if n == 0 || x.len() != n.saturating_mul(3) || q.len() != nq || b.dim() != (nq, x.len()) {
            return Err(SaddleError::Shape(
                "Morse chart expects 3N Cartesians and one coordinate per pair".into(),
            ));
        }
        if !(self.alpha.is_finite() && self.beta.is_finite()) {
            return Err(SaddleError::Invalid(
                "Morse alpha and beta must be finite".into(),
            ));
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("geodesic path"));
        }
        q.fill(0.0);
        b.fill(0.0);
        let mut row = 0;
        for i in 0..n {
            let at_i = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
            for j in (i + 1)..n {
                let at_j = [x[3 * j], x[3 * j + 1], x[3 * j + 2]];
                let diff = match &self.cell {
                    Some(cell) => cell.displacement(at_j, at_i),
                    None => [at_i[0] - at_j[0], at_i[1] - at_j[1], at_i[2] - at_j[2]],
                };
                let r2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                if !r2.is_finite() {
                    return Err(SaddleError::NonFinite("geodesic pair distance"));
                }
                let r = r2.sqrt();
                let re = self.radii[i] + self.radii[j];
                if r <= MORSE_DISTANCE_FLOOR || re <= MORSE_DISTANCE_FLOOR {
                    return Err(SaddleError::Invalid(
                        "Morse pair distance is below the distance floor".into(),
                    ));
                }
                let exp_term = rgsafemath_core::exp_certified(-self.alpha * (r - re) / re);
                if !exp_term.is_finite() {
                    return Err(SaddleError::NonFinite("geodesic Morse coordinate"));
                }
                let q_val = exp_term + self.beta * re / r;
                let dq_dr = -(self.alpha / re) * exp_term - self.beta * re / (r * r);
                let scale = dq_dr / r;
                if !q_val.is_finite() || !dq_dr.is_finite() || !scale.is_finite() {
                    return Err(SaddleError::NonFinite("geodesic Morse coordinate"));
                }
                let mut columns = [0.0; 3];
                for c in 0..3 {
                    let d = scale * diff[c];
                    if !d.is_finite() {
                        return Err(SaddleError::NonFinite("geodesic Morse coordinate"));
                    }
                    columns[c] = d;
                }
                q[row] = q_val;
                for c in 0..3 {
                    b[(row, 3 * i + c)] = columns[c];
                    b[(row, 3 * j + c)] = -columns[c];
                }
                row += 1;
            }
        }
        Ok(())
    }
}

/// Stop, step, and image cap for [`geodesic_path`].
///
/// Lengths and the step cap are in the path's coordinate unit. The ratios
/// compare the Eq. (B5) and Eq. (B18) bounds with the Eq. (17) length.
///
/// Non-exhaustive: start from [`GeodesicConfig::default`] and chain the
/// `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GeodesicConfig {
    /// Largest image displacement of the pass that ends the run. Finite and positive.
    pub step_tol: f64,
    /// Norm under which the gradient of the path energy in the staging variables of the
    /// [module text](self) counts as zero. On a flat chart every image is then within half
    /// of it of its place. Finite and positive.
    pub grad_tol: f64,
    /// Farthest one L-BFGS step moves an image. Finite and positive.
    pub max_move: f64,
    /// Insert images when the lower bound is under this fraction of the length. In `(0, 1]`.
    pub lower_ratio: f64,
    /// Insert images when the upper bound exceeds this multiple of the length. At least 1.
    pub upper_ratio: f64,
    /// Passes over the interior images, counted anew after an insertion. At least 1.
    pub max_sweeps: usize,
    /// L-BFGS steps of one pass. Each step moves all interior images. At least 1.
    pub max_iterations: usize,
    /// L-BFGS vector pairs. At least 1.
    pub memory: usize,
    /// Cartesian pieces in the upper bound. Even and at least 2, so the equal
    /// partition includes the Cartesian midpoint. The paper uses 10.
    pub bound_samples: usize,
    /// Image cap, endpoints included, after midpoint insertion. At least 2.
    pub max_images: usize,
    /// Seed of the noisy starts of [`geodesic_interpolate`]. Any value; the same seed repeats the path.
    pub seed: u64,
}

with_setters!(GeodesicConfig {
    with_step_tol => step_tol: val f64,
    with_grad_tol => grad_tol: val f64,
    with_max_move => max_move: val f64,
    with_lower_ratio => lower_ratio: val f64,
    with_upper_ratio => upper_ratio: val f64,
    with_max_sweeps => max_sweeps: val usize,
    with_max_iterations => max_iterations: val usize,
    with_memory => memory: val usize,
    with_bound_samples => bound_samples: val usize,
    with_max_images => max_images: val usize,
    with_seed => seed: val u64,
});

impl Default for GeodesicConfig {
    fn default() -> Self {
        Self {
            step_tol: DEFAULT_STEP_TOL,
            grad_tol: DEFAULT_GRAD_TOL,
            max_move: DEFAULT_MAX_MOVE,
            lower_ratio: DEFAULT_LOWER_RATIO,
            upper_ratio: DEFAULT_UPPER_RATIO,
            max_sweeps: DEFAULT_MAX_SWEEPS,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            memory: DEFAULT_MEMORY,
            bound_samples: DEFAULT_BOUND_SAMPLES,
            max_images: DEFAULT_MAX_IMAGES,
            seed: DEFAULT_SEED,
        }
    }
}

impl GeodesicConfig {
    /// Reject a non-finite or non-positive stop, a ratio outside the paper's range, or a zero count.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Invalid`] when a field is outside the range documented on the struct.
    pub fn check(&self) -> Result<(), SaddleError> {
        let positive = [self.step_tol, self.grad_tol, self.max_move];
        if !positive.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(SaddleError::Invalid(
                "geodesic step, gradient, and move tolerances must be finite and positive".into(),
            ));
        }
        if !(self.lower_ratio.is_finite() && self.lower_ratio > 0.0 && self.lower_ratio <= 1.0) {
            return Err(SaddleError::Invalid(
                "geodesic lower ratio must be finite and in (0, 1]".into(),
            ));
        }
        if !(self.upper_ratio.is_finite() && self.upper_ratio >= 1.0) {
            return Err(SaddleError::Invalid(
                "geodesic upper ratio must be finite and at least 1".into(),
            ));
        }
        if self.max_sweeps == 0 || self.max_iterations == 0 || self.memory == 0 {
            return Err(SaddleError::Invalid(
                "geodesic sweeps, iterations, and memory must be at least 1".into(),
            ));
        }
        if !bound_samples_include_midpoint(self.bound_samples) {
            return Err(SaddleError::Invalid(
                "geodesic bound samples must be even and at least 2 so the equal partition includes the Cartesian midpoint".into(),
            ));
        }
        if self.max_images < 2 {
            return Err(SaddleError::Invalid(
                "geodesic image cap must be at least 2".into(),
            ));
        }
        Ok(())
    }
}

/// Eq. (17) length and the two bounds, for one path.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GeodesicLengths {
    /// Sum of the midpoint formula over segments.
    pub length: f64,
    /// Sum of the coordinate chords between segment ends.
    pub lower: f64,
    /// Sum of the subdivided Cartesian chords.
    pub upper: f64,
}

/// Result of [`geodesic_path`] or [`geodesic_interpolate`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GeodesicReport {
    /// Eq. (17) length of the returned path.
    pub length: f64,
    /// Eq. (B5) lower bound.
    pub lower: f64,
    /// Eq. (B18) upper bound.
    pub upper: f64,
    /// Images in the returned path, endpoints included.
    pub images: usize,
    /// Passes actually run.
    pub sweeps: usize,
    /// True when the last pass moved no image by more than `step_tol` and
    /// left the gradient norm under `grad_tol`. False when `max_sweeps`
    /// passes ended first, or when no step could improve a path whose
    /// gradient is still above `grad_tol`. The path is then the last
    /// iterate, not a stationary one. Loose bounds at the image cap do not
    /// clear this flag. Read `lower` and `upper` for those.
    pub converged: bool,
}

/// Length and bounds of `path` without moving it.
///
/// `path` has one image per row. `bound_samples` is the upper bound's
/// subdivision and must be at least 2.
///
/// # Errors
///
/// [`SaddleError::Shape`] when the path has fewer than two images or the
/// chart has no coordinates, [`SaddleError::Invalid`] when `bound_samples`
/// is odd or below 2, and the chart's own errors.
pub fn geodesic_lengths<C: GeodesicChart + ?Sized>(
    path: ArrayView2<f64>,
    chart: &C,
    bound_samples: usize,
) -> Result<GeodesicLengths, SaddleError> {
    Ok(measure(path, chart, bound_samples)?.total)
}

/// Minimize the geodesic length of `path`.
///
/// Row 0 and the last row stay at the input endpoints. The interior rows
/// move together to the path of least energy, a shortest path with evenly
/// spaced images (see the [module text](self)). The gradient is analytic,
/// and the report gives the Eq. (17) length.
///
/// One pass is at most [`GeodesicConfig::max_iterations`] L-BFGS steps. The
/// run ends with a pass that moves no image by more than `step_tol` and
/// leaves the gradient norm under `grad_tol`. A run that uses all of
/// [`GeodesicConfig::max_sweeps`] before that, or that cannot improve a path
/// whose gradient is still above `grad_tol`, ends with
/// [`GeodesicReport::converged`] false. The path returned is then the last
/// iterate. Callers that need a stationary path check that flag.
///
/// # Errors
///
/// [`SaddleError::Shape`] when the path has fewer than two rows or the
/// chart has no coordinates, [`SaddleError::Invalid`] from [`GeodesicConfig::check`],
/// [`SaddleError::NonFinite`] when an input is not finite, and the chart's
/// own errors on the starting path. A later trial the chart refuses is
/// discarded, and the line search goes on with a shorter step. A pass that
/// ends where the chart refuses a sample of Eq. (B18) is undone, and the
/// run ends with `converged` false.
///
/// # Examples
///
/// ```
/// use ndarray::Array2;
/// use rgsaddle::{GeodesicChart, GeodesicConfig, SaddleError, geodesic_path};
///
/// struct Flat;
/// impl GeodesicChart for Flat {
///     fn n_coords(&self) -> usize { 2 }
///     fn eval(
///         &self,
///         x: ndarray::ArrayView1<f64>,
///         q: &mut ndarray::Array1<f64>,
///         b: &mut ndarray::Array2<f64>,
///     ) -> Result<(), SaddleError> {
///         q.assign(&x);
///         b.fill(0.0);
///         b[(0, 0)] = 1.0;
///         b[(1, 1)] = 1.0;
///         Ok(())
///     }
/// }
///
/// let path = Array2::from_shape_vec((3, 2), vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0]).unwrap();
/// let (_out, report) = geodesic_path(path.view(), &Flat, &GeodesicConfig::default())?;
/// // Appendix A: the straight segment from (0, 0) to (3, 4) has length 5.
/// assert!((report.length - 5.0).abs() < 1.0e-4);
/// # Ok::<(), SaddleError>(())
/// ```
pub fn geodesic_path<C: GeodesicChart + ?Sized>(
    path: ArrayView2<f64>,
    chart: &C,
    config: &GeodesicConfig,
) -> Result<(Array2<f64>, GeodesicReport), SaddleError> {
    config.check()?;
    check_path(path, chart.cell())?;
    if chart.n_coords() == 0 {
        return Err(SaddleError::Shape(
            "geodesic chart has no coordinates".into(),
        ));
    }
    let mut path = path.to_owned();
    // The first measure rejects a chart that is already undefined.
    let mut measured = measure(path.view(), chart, config.bound_samples)?;
    let mut sweeps = 0usize;
    let converged = loop {
        let (passes, settled) = relax(&mut path, &mut measured, chart, config)?;
        sweeps += passes;
        if !settled || bounds_tight(&measured.total, measured.segments.len(), config) {
            break settled;
        }
        match accepted_growth(&path, &measured.segments, config, chart) {
            Some(grown) => (path, measured) = grown,
            None => break settled,
        }
    };
    let lengths = measured.total;
    let images = path.nrows();
    Ok((
        path,
        GeodesicReport {
            length: lengths.length,
            lower: lengths.lower,
            upper: lengths.upper,
            images,
            sweeps,
            converged,
        },
    ))
}

/// Geodesic path between two endpoints.
///
/// `n_images` counts the endpoints and must be at least 2. With three or
/// more images the interior rows start from the shortest seed of
/// Algorithm 3 and [`geodesic_path`] then minimizes the length.
///
/// # Errors
///
/// The errors of [`geodesic_path`], plus [`SaddleError::Shape`] when the
/// endpoints differ in length or `n_images` is below 2.
pub fn geodesic_interpolate<C: GeodesicChart + ?Sized>(
    reactant: ArrayView1<f64>,
    product: ArrayView1<f64>,
    n_images: usize,
    chart: &C,
    config: &GeodesicConfig,
) -> Result<(Array2<f64>, GeodesicReport), SaddleError> {
    config.check()?;
    let dof = reactant.len();
    if product.len() != dof || dof == 0 || n_images < 2 {
        return Err(SaddleError::Shape(
            "geodesic interpolation needs two matching endpoints and at least two images".into(),
        ));
    }
    if !reactant.iter().all(|v| v.is_finite()) || !product.iter().all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("geodesic path"));
    }
    if chart.cell().is_some() && !dof.is_multiple_of(3) {
        return Err(SaddleError::Shape(
            "a periodic geodesic path holds three Cartesians per atom".into(),
        ));
    }
    if n_images < 3 {
        let mut path = Array2::zeros((n_images, dof));
        path.row_mut(0).assign(&reactant);
        path.row_mut(n_images - 1).assign(&product);
        return geodesic_path(path.view(), chart, config);
    }
    let mid = interior_seed(reactant, product, chart, config)?;
    let third = n_images / 3;
    let two_thirds = (2 * n_images) / 3;
    let mut path = Array2::zeros((n_images, dof));
    for i in 0..n_images {
        let slot = i + 1;
        if slot <= third {
            path.row_mut(i).assign(&reactant);
        } else if slot <= two_thirds {
            path.row_mut(i).assign(&mid);
        } else {
            path.row_mut(i).assign(&product);
        }
    }
    path.row_mut(0).assign(&reactant);
    path.row_mut(n_images - 1).assign(&product);
    geodesic_path(path.view(), chart, config)
}

/// Average redundant coordinates `(q(A) + q(B)) / 2` of Algorithm 3.
fn internal_midpoint<C: GeodesicChart + ?Sized>(
    reactant: ArrayView1<f64>,
    product: ArrayView1<f64>,
    chart: &C,
) -> Result<Array1<f64>, SaddleError> {
    let q_reactant = sample(chart, reactant)?.q;
    let q_product = sample(chart, product)?.q;
    let mut mid = Array1::zeros(q_reactant.len());
    for i in 0..mid.len() {
        mid[i] = MIDPOINT_WEIGHT * (q_reactant[i] + q_product[i]);
    }
    Ok(mid)
}

/// Best of the ten noisy starts of Algorithm 3, before any path adjustment.
///
/// Starts alternate between reactant and product. Each is pulled to
/// `q_mid` and the one whose three point path `[A, x, B]` is shortest wins.
fn pulled_start<C: GeodesicChart + ?Sized>(
    reactant: ArrayView1<f64>,
    product: ArrayView1<f64>,
    chart: &C,
    config: &GeodesicConfig,
) -> Result<Array1<f64>, SaddleError> {
    let dof = reactant.len();
    let target = internal_midpoint(reactant, product, chart)?;
    let mut rng = Rng::new(config.seed);
    let mut best: Option<(f64, Array1<f64>)> = None;
    for start in 0..START_COUNT {
        let base = if start % 2 == 0 { reactant } else { product };
        let mut x0 = base.to_owned();
        for value in x0.iter_mut() {
            *value += START_NOISE * rng.normal();
        }
        if sample(chart, x0.view()).is_err() {
            continue;
        }
        let Ok(matched) = pull_to_target(x0.view(), target.view(), chart, config) else {
            continue;
        };
        let mut trial = Array2::zeros((3, dof));
        trial.row_mut(0).assign(&reactant);
        trial.row_mut(1).assign(&matched);
        trial.row_mut(2).assign(&product);
        let Ok(lengths) = geodesic_lengths(trial.view(), chart, config.bound_samples) else {
            continue;
        };
        if best
            .as_ref()
            .is_none_or(|(shortest, _)| lengths.length < *shortest)
        {
            best = Some((lengths.length, matched));
        }
    }
    best.map(|(_, matched)| matched)
        .ok_or_else(|| SaddleError::Surface("geodesic seed search failed on every start".into()))
}

/// Middle image of Algorithm 3: the best noisy start, then the geodesic
/// procedure adjusts that image alone on the path `[A, x_mid, B]`.
fn interior_seed<C: GeodesicChart + ?Sized>(
    reactant: ArrayView1<f64>,
    product: ArrayView1<f64>,
    chart: &C,
    config: &GeodesicConfig,
) -> Result<Array1<f64>, SaddleError> {
    let dof = reactant.len();
    let mid = pulled_start(reactant, product, chart, config)?;
    let mut trial = Array2::zeros((3, dof));
    trial.row_mut(0).assign(&reactant);
    trial.row_mut(1).assign(&mid);
    trial.row_mut(2).assign(&product);
    // Three images only: the procedure moves the middle image and inserts none.
    let fixed = config.clone().with_max_images(3);
    let (adjusted, _) = geodesic_path(trial.view(), chart, &fixed)?;
    Ok(adjusted.row(1).to_owned())
}

struct Sample {
    q: Array1<f64>,
    b: Array2<f64>,
}

#[derive(Clone)]
struct Segment {
    length: f64,
    lower: f64,
    upper: f64,
}

struct Measured {
    total: GeodesicLengths,
    segments: Vec<Segment>,
}

fn check_path(path: ArrayView2<f64>, cell: Option<&Cell>) -> Result<(), SaddleError> {
    if path.nrows() < 2 || path.ncols() == 0 {
        return Err(SaddleError::Shape(
            "geodesic path needs at least two images".into(),
        ));
    }
    if cell.is_some() && !path.ncols().is_multiple_of(3) {
        return Err(SaddleError::Shape(
            "a periodic geodesic path holds three Cartesians per atom".into(),
        ));
    }
    if path.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("geodesic path"));
    }
    Ok(())
}

fn sample<C: GeodesicChart + ?Sized>(chart: &C, x: ArrayView1<f64>) -> Result<Sample, SaddleError> {
    let nq = chart.n_coords();
    let dof = x.len();
    if nq == 0 || dof == 0 {
        return Err(SaddleError::Shape(
            "geodesic chart needs a coordinate and a degree of freedom".into(),
        ));
    }
    if nq
        .checked_mul(dof)
        .is_none_or(|cells| cells > isize::MAX as usize / size_of::<f64>())
    {
        return Err(SaddleError::Shape(
            "geodesic Wilson matrix is too large to allocate".into(),
        ));
    }
    let mut q = Array1::zeros(nq);
    let mut b = Array2::zeros((nq, dof));
    chart.eval(x, &mut q, &mut b)?;
    if q.len() != nq || b.dim() != (nq, dof) {
        return Err(SaddleError::Shape(
            "geodesic chart must keep q and the Wilson matrix at the declared shape".into(),
        ));
    }
    if q.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("geodesic chart"));
    }
    Ok(Sample { q, b })
}

/// `left + t (right - left)` for one row, the difference taken per atom
/// through [`Cell::displacement`] when the chart is periodic.
fn toward(
    cell: Option<&Cell>,
    left: ArrayView1<f64>,
    right: ArrayView1<f64>,
    t: f64,
) -> Array1<f64> {
    let mut out = Array1::zeros(left.len());
    match cell {
        None => {
            for k in 0..left.len() {
                out[k] = left[k] + t * (right[k] - left[k]);
            }
        }
        Some(cell) => {
            for atom in 0..left.len() / 3 {
                let at = 3 * atom;
                let from = [left[at], left[at + 1], left[at + 2]];
                let to = [right[at], right[at + 1], right[at + 2]];
                let step = cell.displacement(from, to);
                for c in 0..3 {
                    out[at + c] = from[c] + t * step[c];
                }
            }
        }
    }
    out
}

fn chord(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc.sqrt()
}

fn add_bt_u(grad: &mut ArrayViewMut1<f64>, b: &Array2<f64>, u: &Array1<f64>, scale: f64) {
    for i in 0..u.len() {
        let w = scale * u[i];
        if w == 0.0 {
            continue;
        }
        for j in 0..grad.len() {
            grad[j] += w * b[(i, j)];
        }
    }
}

fn measure<C: GeodesicChart + ?Sized>(
    path: ArrayView2<f64>,
    chart: &C,
    bound_samples: usize,
) -> Result<Measured, SaddleError> {
    check_path(path, chart.cell())?;
    if !bound_samples_include_midpoint(bound_samples) {
        return Err(SaddleError::Invalid(
            "geodesic bound samples must be even and at least 2 so the equal partition includes the Cartesian midpoint".into(),
        ));
    }
    let n = path.nrows();
    let mut images = Vec::with_capacity(n);
    for i in 0..n {
        images.push(sample(chart, path.row(i))?.q);
    }
    let mut segments = Vec::with_capacity(n - 1);
    let mut length = 0.0;
    let mut lower = 0.0;
    let mut upper = 0.0;
    for i in 0..n - 1 {
        let left = path.row(i);
        let right = path.row(i + 1);
        let mid_x = toward(chart.cell(), left, right, MIDPOINT_WEIGHT);
        let mid = sample(chart, mid_x.view())?.q;
        let seg_length = chord(&mid, &images[i]) + chord(&mid, &images[i + 1]);
        let seg_lower = chord(&images[i + 1], &images[i]);
        let seg_upper = upper_bound(
            chart,
            left,
            right,
            &images[i],
            &images[i + 1],
            bound_samples,
        )?;
        length += seg_length;
        lower += seg_lower;
        upper += seg_upper;
        segments.push(Segment {
            length: seg_length,
            lower: seg_lower,
            upper: seg_upper,
        });
    }
    if !length.is_finite() || !lower.is_finite() || !upper.is_finite() {
        return Err(SaddleError::NonFinite("geodesic length"));
    }
    Ok(Measured {
        total: GeodesicLengths {
            length,
            lower,
            upper,
        },
        segments,
    })
}

fn upper_bound<C: GeodesicChart + ?Sized>(
    chart: &C,
    left: ArrayView1<f64>,
    right: ArrayView1<f64>,
    q_left: &Array1<f64>,
    q_right: &Array1<f64>,
    samples: usize,
) -> Result<f64, SaddleError> {
    if !bound_samples_include_midpoint(samples) {
        return Err(SaddleError::Invalid(
            "geodesic bound samples must be even and at least 2 so the equal partition includes the Cartesian midpoint".into(),
        ));
    }
    let mut prev = q_left.clone();
    let mut total = 0.0;
    let denom = samples as f64;
    for k in 1..samples {
        // An even count has a node at 1/2. Write that node as 0.5 so it is
        // the Cartesian midpoint even when `k / samples` is not exact.
        let t = if k * 2 == samples {
            MIDPOINT_WEIGHT
        } else {
            (k as f64) / denom
        };
        let x = toward(chart.cell(), left, right, t);
        let next = sample(chart, x.view())?;
        total += chord(&next.q, &prev);
        prev = next.q;
    }
    total += chord(q_right, &prev);
    if !total.is_finite() {
        return Err(SaddleError::NonFinite("geodesic length"));
    }
    Ok(total)
}

fn bound_samples_include_midpoint(samples: usize) -> bool {
    samples >= 2 && samples.is_multiple_of(2)
}

fn bounds_tight(lengths: &GeodesicLengths, segments: usize, config: &GeodesicConfig) -> bool {
    // One floor per segment, so per-segment tightness implies a tight total.
    let slack = CHORD_FLOOR * (segments.max(1) as f64);
    lengths.lower + slack >= config.lower_ratio * lengths.length
        && lengths.upper <= config.upper_ratio * lengths.length + slack
}

fn segment_gap(seg: &Segment, config: &GeodesicConfig) -> f64 {
    let lower_gap = config.lower_ratio * seg.length - seg.lower;
    let upper_gap = seg.upper - config.upper_ratio * seg.length;
    if lower_gap > upper_gap {
        lower_gap
    } else {
        upper_gap
    }
}

fn segment_loose(seg: &Segment, config: &GeodesicConfig) -> bool {
    seg.lower + CHORD_FLOOR < config.lower_ratio * seg.length
        || seg.upper > config.upper_ratio * seg.length + CHORD_FLOOR
}

fn insert_midpoints(
    path: &Array2<f64>,
    segments: &[Segment],
    config: &GeodesicConfig,
    cell: Option<&Cell>,
) -> Array2<f64> {
    let n = path.nrows();
    if n < 2 || segments.len() != n - 1 || segments.is_empty() || path.nrows() >= config.max_images
    {
        return path.clone();
    }
    let mut loose: Vec<bool> = segments
        .iter()
        .map(|seg| segment_loose(seg, config))
        .collect();
    if !loose.iter().any(|flag| *flag) {
        let mut worst = 0usize;
        let mut worst_gap = segment_gap(&segments[0], config);
        for (i, seg) in segments.iter().enumerate().skip(1) {
            let gap = segment_gap(seg, config);
            if gap > worst_gap {
                worst = i;
                worst_gap = gap;
            }
        }
        loose[worst] = true;
    }
    let room = config.max_images - n;
    let marked = loose.iter().filter(|flag| **flag).count();
    if marked > room {
        let mut order: Vec<usize> = (0..segments.len()).filter(|&i| loose[i]).collect();
        order.sort_by(|&a, &b| {
            let ga = segment_gap(&segments[a], config);
            let gb = segment_gap(&segments[b], config);
            if ga < gb {
                std::cmp::Ordering::Less
            } else if ga > gb {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        loose.fill(false);
        let keep_from = order.len() - room;
        for index in order.iter().skip(keep_from) {
            loose[*index] = true;
        }
    }
    let mut rows: Vec<Array1<f64>> = Vec::with_capacity(n + room);
    let dof = path.ncols();
    for (i, &split) in loose.iter().enumerate().take(n - 1) {
        rows.push(path.row(i).to_owned());
        if split {
            rows.push(toward(cell, path.row(i), path.row(i + 1), MIDPOINT_WEIGHT));
        }
    }
    rows.push(path.row(n - 1).to_owned());
    let mut out = Array2::zeros((rows.len(), dof));
    for (i, row) in rows.iter().enumerate() {
        out.row_mut(i).assign(row);
    }
    out
}

fn poisoned(seg: &Segment) -> bool {
    seg.length == 0.0 && seg.upper < 0.0
}

fn poison_worst(segments: &mut [Segment], config: &GeodesicConfig) -> bool {
    let scan = |loose_only: bool| -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for (i, seg) in segments.iter().enumerate() {
            if poisoned(seg) {
                continue;
            }
            if loose_only && !segment_loose(seg, config) {
                continue;
            }
            let gap = segment_gap(seg, config);
            if best.map(|(_, old)| gap > old).unwrap_or(true) {
                best = Some((i, gap));
            }
        }
        best
    };
    let Some((index, _)) = scan(true).or_else(|| scan(false)) else {
        return false;
    };
    segments[index].length = 0.0;
    segments[index].lower = 1.0;
    segments[index].upper = -1.0;
    true
}

/// Keep the largest set of ranked splits whose refined path still measures.
/// A singular new sample drops the worst remaining segment and tries again.
fn accepted_growth<C: GeodesicChart + ?Sized>(
    path: &Array2<f64>,
    segments: &[Segment],
    config: &GeodesicConfig,
    chart: &C,
) -> Option<(Array2<f64>, Measured)> {
    let mut segs = segments.to_vec();
    for _ in 0..=segs.len() {
        let grown = insert_midpoints(path, &segs, config, chart.cell());
        if grown.nrows() == path.nrows() {
            return None;
        }
        if let Ok(measured) = measure(grown.view(), chart, config.bound_samples) {
            return Some((grown, measured));
        }
        if !poison_worst(&mut segs, config) {
            return None;
        }
    }
    None
}

/// Path energy `N sum h_k^2` over the half chords of Eq. (17), as a function
/// of the interior images of a path with `N` segments and fixed ends.
struct PathEnergy<'a, C: ?Sized> {
    chart: &'a C,
    ends: [Array1<f64>; 2],
    end_coordinates: [Array1<f64>; 2],
}

impl<'a, C: GeodesicChart + ?Sized> PathEnergy<'a, C> {
    fn new(path: ArrayView2<f64>, chart: &'a C) -> Result<Self, SaddleError> {
        let ends = [path.row(0), path.row(path.nrows() - 1)];
        let end_coordinates = [sample(chart, ends[0])?.q, sample(chart, ends[1])?.q];
        Ok(Self {
            chart,
            ends: ends.map(|end| end.to_owned()),
            end_coordinates,
        })
    }

    /// Energy and gradient at the interior images `x`, stored one after another.
    ///
    /// The Cartesian midpoint `m` of a segment moves by half of either end,
    /// so with `d = q(m) - q(x_i)` and `e = q(m) - q(x_{i+1})` the segment
    /// adds `N (|d|^2 + |e|^2)` to the energy and
    /// `2N (B(m)^T (d + e) / 2 - B(x_i)^T d)` to the gradient at image `i`.
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let dof = self.ends[0].len();
        let segments = x.len() / dof + 1;
        let row = |i: usize| match i {
            0 => self.ends[0].view(),
            i if i == segments => self.ends[1].view(),
            i => x.slice_move(s![(i - 1) * dof..i * dof]),
        };
        let mut squares = 0.0;
        let mut gradient = Array1::zeros(x.len());
        // The ends do not move. `None` stands for them.
        let mut left: Option<Sample> = None;
        for i in 0..segments {
            let right = if i + 1 < segments {
                Some(sample(self.chart, row(i + 1))?)
            } else {
                None
            };
            let q_left = left.as_ref().map_or(&self.end_coordinates[0], |at| &at.q);
            let q_right = right.as_ref().map_or(&self.end_coordinates[1], |at| &at.q);
            let middle = toward(self.chart.cell(), row(i), row(i + 1), MIDPOINT_WEIGHT);
            let middle = sample(self.chart, middle.view())?;
            let from_left = &middle.q - q_left;
            let from_right = &middle.q - q_right;
            squares += from_left.dot(&from_left) + from_right.dot(&from_right);
            let both = &from_left + &from_right;
            for (image, at, half_chord) in [(i, &left, &from_left), (i + 1, &right, &from_right)] {
                if let Some(at) = at {
                    let mut row = gradient.slice_mut(s![(image - 1) * dof..image * dof]);
                    add_bt_u(&mut row, &middle.b, &both, MIDPOINT_WEIGHT);
                    add_bt_u(&mut row, &at.b, half_chord, -1.0);
                }
            }
            left = right;
        }
        let segments = segments as f64;
        gradient *= 2.0 * segments;
        Ok((segments * squares, gradient))
    }
}

/// Rows of `path` between its ends, one after another.
fn interior_of(path: ArrayView2<f64>) -> Array1<f64> {
    path.slice(s![1..path.nrows() - 1, ..])
        .iter()
        .copied()
        .collect()
}

/// Linear part of the staging transform of the [module text](self), without
/// the constant that the fixed ends add: `x_i = c_i x_{i+1} + w_i y_i` with
/// `c_i = i / (i + 1)` and `w_i = sqrt(c_i / N)`.
///
/// Interior images and staging variables are stored one image after another.
struct Staging {
    segments: usize,
    dof: usize,
}

impl Staging {
    /// `c_i` and `w_i` for the image that holds component `at`.
    fn weights(&self, at: usize) -> (f64, f64) {
        let image = (at / self.dof + 1) as f64;
        let carry = image / (image + 1.0);
        (carry, (carry / self.segments as f64).sqrt())
    }

    fn images(&self, staging: ArrayView1<f64>) -> Array1<f64> {
        let mut x = staging.to_owned();
        for at in (0..x.len()).rev() {
            let (carry, width) = self.weights(at);
            let next = x.get(at + self.dof).map_or(0.0, |next| carry * next);
            x[at] = width * x[at] + next;
        }
        x
    }

    fn variables(&self, images: ArrayView1<f64>) -> Array1<f64> {
        Array1::from_shape_fn(images.len(), |at| {
            let (carry, width) = self.weights(at);
            let next = images.get(at + self.dof).map_or(0.0, |next| carry * next);
            (images[at] - next) / width
        })
    }

    /// `dE/dy` from the gradient at the images, the transpose of [`Self::images`].
    fn gradient(&self, mut gradient: Array1<f64>) -> Array1<f64> {
        for at in 0..gradient.len() {
            let (carry, width) = self.weights(at);
            let own = gradient[at];
            if let Some(next) = gradient.get_mut(at + self.dof) {
                *next += carry * own;
            }
            gradient[at] = width * own;
        }
        gradient
    }
}

/// Run passes over the interior images of `path` until one settles.
///
/// `path` and `measured` receive the result of each pass. Returns the count
/// of passes, and whether the last one met both tolerances.
fn relax<C: GeodesicChart + ?Sized>(
    path: &mut Array2<f64>,
    measured: &mut Measured,
    chart: &C,
    config: &GeodesicConfig,
) -> Result<(usize, bool), SaddleError> {
    if path.nrows() < 3 {
        return Ok((1, true));
    }
    let dof = path.ncols();
    let staging = Staging {
        segments: path.nrows() - 1,
        dof,
    };
    let energy = PathEnergy::new(path.view(), chart)?;
    let eval = |y: ArrayView1<f64>| match energy.eval(staging.images(y).view()) {
        Ok((value, gradient)) => (value, staging.gradient(gradient)),
        Err(_) => refused_oracle(y.len()),
    };
    let mut variables = staging.variables(interior_of(path.view()).view());
    // Displacements `u_i` of the images in one step obey
    // `|dy|^2 = N sum |u_{i+1} - u_i|^2 >= 4 max |u_i|^2`, because the ends are fixed.
    let mut solver = wolfe_session(variables.len(), 2.0 * config.max_move, config)?;
    for pass in 1..=config.max_sweeps {
        let before = variables.clone();
        let stationary = descend(&mut solver, &mut variables, config, &eval)?;
        let displacement = staging
            .images((&variables - &before).view())
            .exact_chunks(dof)
            .into_iter()
            .map(|step| step.dot(&step).sqrt())
            .fold(0.0, f64::max);
        if displacement == 0.0 {
            return Ok((pass, stationary));
        }
        let mut moved = path.clone();
        let images = staging.images(variables.view());
        for (i, image) in images.exact_chunks(dof).into_iter().enumerate() {
            moved.row_mut(i + 1).assign(&image);
        }
        // Eq. (B18) samples points that the energy does not.
        let Ok(lengths) = measure(moved.view(), chart, config.bound_samples) else {
            return Ok((pass, false));
        };
        *path = moved;
        *measured = lengths;
        if stationary && displacement <= config.step_tol {
            return Ok((pass, true));
        }
    }
    Ok((config.max_sweeps, false))
}

/// L-BFGS over `dim` coordinates with the strong Wolfe line search.
///
/// The solver's default L-BFGS step takes the first trial point without an
/// energy test.
fn wolfe_session(
    dim: usize,
    max_move: f64,
    config: &GeodesicConfig,
) -> Result<rgmin::Solver, SaddleError> {
    use rgmin::{Control, LbfgsStep, Method, Solver};

    let mut solver = Solver::new(
        Method::lbfgs_with_memory(config.memory),
        Control::default()
            .with_maxiter(config.max_iterations)
            .with_gtol(config.grad_tol)
            .with_istep(INITIAL_STEP)
            .with_maxmove(max_move),
        dim,
    );
    solver
        .set_lbfgs_step(LbfgsStep::Wolfe)
        .map_err(|err| SaddleError::Solver(err.to_string()))?;
    Ok(solver)
}

/// At most `max_iterations` steps from `x`. True when the gradient norm is
/// under `grad_tol` at the end.
fn descend(
    solver: &mut rgmin::Solver,
    x: &mut Array1<f64>,
    config: &GeodesicConfig,
    eval: &crate::DynOracleFn<'_>,
) -> Result<bool, SaddleError> {
    for _ in 0..config.max_iterations {
        let before = x.clone();
        let report = crate::solver_step_dyn(solver, before.len(), x, eval)
            .map_err(|err| SaddleError::Solver(err.to_string()))?;
        if report.grad_norm < config.grad_tol {
            return Ok(true);
        }
        // The line search found no better point. The next step would repeat it.
        if *x == before {
            return Ok(false);
        }
    }
    Ok(false)
}

/// Value and gradient of a geometry the chart refuses. They are not finite,
/// so the line search shortens the step. A zero gradient would tell the
/// solver that the trial had converged.
fn refused_oracle(dof: usize) -> (f64, Array1<f64>) {
    (f64::NAN, Array1::from_elem(dof, f64::NAN))
}

/// Minimize `|q(x) - target|^2 / 2` from `start`.
fn pull_to_target<C: GeodesicChart + ?Sized>(
    start: ArrayView1<f64>,
    target: ArrayView1<f64>,
    chart: &C,
    config: &GeodesicConfig,
) -> Result<Array1<f64>, SaddleError> {
    let mismatch = |x: ArrayView1<f64>| -> Result<(f64, Array1<f64>), SaddleError> {
        let at = sample(chart, x)?;
        let residual = &at.q - &target;
        let mut grad = Array1::zeros(x.len());
        add_bt_u(&mut grad.view_mut(), &at.b, &residual, 1.0);
        Ok((0.5 * residual.dot(&residual), grad))
    };
    let eval = |x: ArrayView1<f64>| mismatch(x).unwrap_or_else(|_| refused_oracle(x.len()));
    let mut x = start.to_owned();
    let mut solver = wolfe_session(x.len(), config.max_move, config)?;
    descend(&mut solver, &mut x, config, &eval)?;
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn morse_coordinate_matches_eq7_and_its_wilson_b() {
        let chart = MorsePairChart::new(array![1.0, 1.0]).unwrap();
        let x = array![0.0, 0.0, 0.0, 2.4, 0.2, -0.1];
        let mut q = Array1::zeros(1);
        let mut b = Array2::zeros((1, 6));
        chart.eval(x.view(), &mut q, &mut b).unwrap();
        let dx = x[3] - x[0];
        let dy = x[4] - x[1];
        let dz = x[5] - x[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let re = 2.0;
        let exp_term = (-MORSE_ALPHA * (r - re) / re).exp();
        let expect = exp_term + MORSE_BETA * re / r;
        assert!((q[0] - expect).abs() < 1e-12);
        let eps = 1e-6;
        for k in 0..6 {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[k] += eps;
            minus[k] -= eps;
            let mut qp = Array1::zeros(1);
            let mut qm = Array1::zeros(1);
            let mut scratch = Array2::zeros((1, 6));
            chart.eval(plus.view(), &mut qp, &mut scratch).unwrap();
            chart.eval(minus.view(), &mut qm, &mut scratch).unwrap();
            let finite = (qp[0] - qm[0]) / (2.0 * eps);
            assert!(
                (b[(0, k)] - finite).abs() < 1e-6,
                "column {k}: {} vs {finite}",
                b[(0, k)]
            );
        }
    }

    /// Compare every component of the analytic energy gradient with a central
    /// difference.
    ///
    /// The energy is of order one and carries a few units of rounding, and the
    /// difference divides them by 2e-6: about 1e-9. The truncation error is
    /// `eps^2 / 6` times a third derivative, about 1e-11.
    fn assert_gradient(chart: &MorsePairChart, path: &Array2<f64>) {
        let energy = PathEnergy::new(path.view(), chart).unwrap();
        let interior = interior_of(path.view());
        let (_, gradient) = energy.eval(interior.view()).unwrap();
        let eps = 1e-6;
        for k in 0..interior.len() {
            let mut plus = interior.clone();
            let mut minus = interior.clone();
            plus[k] += eps;
            minus[k] -= eps;
            let above = energy.eval(plus.view()).unwrap().0;
            let below = energy.eval(minus.view()).unwrap().0;
            let finite = (above - below) / (2.0 * eps);
            assert!(
                (gradient[k] - finite).abs() < 1e-7,
                "component {k}: {} vs {finite}",
                gradient[k],
            );
        }
    }

    #[test]
    fn the_gradient_matches_a_central_difference_in_every_component() {
        let pair = MorsePairChart::new(array![1.0, 1.0]).unwrap();
        let path = Array2::from_shape_vec(
            (4, 6),
            vec![
                0.0, 0.0, 0.0, 2.0, 0.0, 0.0, //
                0.1, -0.2, 0.0, 0.4, 2.2, 0.1, //
                0.0, 0.3, 0.1, 3.1, 1.2, -0.3, //
                0.0, 0.0, 0.0, 5.0, 0.3, -0.2,
            ],
        )
        .unwrap();
        assert_gradient(&pair, &path);

        let triple = MorsePairChart::new(array![1.0, 0.8, 1.2]).unwrap();
        let path = Array2::from_shape_vec(
            (4, 9),
            vec![
                0.0, 0.0, 0.0, 1.6, 0.1, 0.0, 3.4, -0.2, 0.3, //
                0.1, 0.2, -0.1, 1.9, 1.1, 0.2, 2.4, 1.8, 0.4, //
                0.0, 0.1, 0.1, 1.1, 1.6, 0.1, 2.5, 2.4, 0.2, //
                0.0, 0.0, 0.0, 0.3, 1.7, 0.0, 2.8, 2.9, -0.3,
            ],
        )
        .unwrap();
        assert_gradient(&triple, &path);
    }

    #[test]
    fn the_energy_is_smooth_where_images_coincide() {
        // Images 1 and 2 of 5 are the same point, and image 3 sits on the product.
        let chart = MorsePairChart::new(array![1.0, 1.0]).unwrap();
        let path = Array2::from_shape_vec(
            (5, 6),
            vec![
                0.0, 0.0, 0.0, 2.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 2.4, 1.0, 0.2, //
                0.0, 0.0, 0.0, 2.4, 1.0, 0.2, //
                0.0, 0.0, 0.0, 4.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 4.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        assert_gradient(&chart, &path);
    }

    #[test]
    fn twice_the_energy_is_the_squared_length_only_for_equal_half_chords() {
        let chart = MorsePairChart::new(array![1.0, 1.0]).unwrap();
        let line = |distances: &[f64]| {
            Array2::from_shape_fn((distances.len(), 6), |(i, k)| {
                if k == 3 { distances[i] } else { 0.0 }
            })
        };
        let path = line(&[2.0, 3.0, 6.0]);
        let energy = PathEnergy::new(path.view(), &chart).unwrap();
        let (value, _) = energy.eval(interior_of(path.view()).view()).unwrap();
        // The pair distances at the images and at the midpoints between them.
        let q = [2.0, 2.5, 3.0, 4.5, 6.0].map(pair_q);
        let half_chords: Vec<f64> = q.windows(2).map(|w| w[0] - w[1]).collect();
        let squares: f64 = half_chords.iter().map(|h| h * h).sum();
        assert!((value - 2.0 * squares).abs() < 1e-14, "{value}");
        let length = geodesic_lengths(path.view(), &chart, 2).unwrap().length;
        assert!((length - (q[0] - q[4])).abs() < 1e-14, "{length}");
        let unevenness: f64 = half_chords.iter().map(|h| (h - length / 4.0).powi(2)).sum();
        assert!(unevenness > 1e-2);
        assert!(
            (2.0 * value - length * length - 4.0 * unevenness).abs() < 1e-14,
            "2E {} against L^2 {}",
            2.0 * value,
            length * length
        );

        let at_rest = line(&[2.0; 4]);
        let energy = PathEnergy::new(at_rest.view(), &chart).unwrap();
        let (value, gradient) = energy.eval(interior_of(at_rest.view()).view()).unwrap();
        assert_eq!(value, 0.0);
        assert!(gradient.iter().all(|g| *g == 0.0), "{gradient}");
    }

    /// The coordinates of `x` themselves.
    struct Flat(usize);
    impl GeodesicChart for Flat {
        fn n_coords(&self) -> usize {
            self.0
        }
        fn eval(
            &self,
            x: ArrayView1<f64>,
            q: &mut Array1<f64>,
            b: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            q.assign(&x);
            b.fill(0.0);
            b.diag_mut().fill(1.0);
            Ok(())
        }
    }

    fn random(rng: &mut Rng, len: usize) -> Array1<f64> {
        Array1::from_shape_simple_fn(len, || rng.normal())
    }

    #[test]
    fn the_staging_transform_inverts_and_its_gradient_is_the_transpose() {
        let mut rng = Rng::new(3);
        for segments in [2usize, 3, 8, 31] {
            let staging = Staging { segments, dof: 2 };
            let y = random(&mut rng, 2 * (segments - 1));
            let g = random(&mut rng, y.len());
            let x = staging.images(y.view());
            for (back, y) in staging.variables(x.view()).iter().zip(&y) {
                assert!((back - y).abs() < 1e-13, "{segments} segments: {back}, {y}");
            }
            let (left, right) = (g.dot(&x), staging.gradient(g).dot(&y));
            assert!((left - right).abs() < 1e-13, "{left} against {right}");
        }
    }

    #[test]
    fn a_flat_path_has_unit_curvature_in_the_staging_variables() {
        let mut rng = Rng::new(5);
        for segments in [2usize, 5, 31] {
            let staging = Staging { segments, dof: 3 };
            let (a, b) = (random(&mut rng, 3), random(&mut rng, 3));
            let mut path = Array2::zeros((segments + 1, 3));
            for i in 0..=segments {
                let t = i as f64 / segments as f64;
                path.row_mut(i).assign(&(&a + &((&b - &a) * t)));
            }
            let energy = PathEnergy::new(path.view(), &Flat(3)).unwrap();
            let line = interior_of(path.view());
            let dy = random(&mut rng, line.len());
            let (value, gradient) = energy
                .eval((&line + &staging.images(dy.view())).view())
                .unwrap();
            let chord = &b - &a;
            let expect = 0.5 * (chord.dot(&chord) + dy.dot(&dy));
            assert!(
                (value - expect).abs() < 1e-13 * expect,
                "{segments} segments: {value} against {expect}"
            );
            for (g, d) in staging.gradient(gradient).iter().zip(&dy) {
                assert!((g - d).abs() < 1e-12, "{segments} segments: {g}, {d}");
            }
        }
    }

    #[test]
    fn no_image_moves_farther_than_half_the_step_in_the_staging_variables() {
        let mut rng = Rng::new(11);
        let largest = |x: &Array1<f64>| x.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for segments in [2usize, 5, 8, 31] {
            let staging = Staging { segments, dof: 1 };
            for _ in 0..50 {
                let dy = random(&mut rng, segments - 1);
                let moved = largest(&staging.images(dy.view()));
                assert!(moved <= 0.5 * dy.dot(&dy).sqrt() * (1.0 + 1e-14));
            }
        }
        // The tent over an even number of segments reaches the bound.
        let staging = Staging {
            segments: 8,
            dof: 1,
        };
        let tent = Array1::from_shape_fn(7, |k| 1.0 - (k as f64 - 3.0).abs() / 4.0);
        let dy = staging.variables(tent.view());
        assert!((dy.dot(&dy).sqrt() - 2.0).abs() < 1e-14);
    }

    #[test]
    fn a_flat_path_reaches_the_line_in_steps_of_twice_the_move_cap() {
        // The interior images of 0, 0, 0, 9 belong on 3 and 6. In the staging
        // variables that is `|y| = 9 sqrt(2) = 12.73` away, all of it in `y_2`.
        // Each unit of `y_2` moves image 2 by `sqrt(2) / 3` and image 1 by half
        // of that.
        let start = Array2::from_shape_vec((4, 1), vec![0.0, 0.0, 0.0, 9.0]).unwrap();
        let interior = |max_move: f64, steps: usize| {
            let config = GeodesicConfig::default()
                .with_max_move(max_move)
                .with_max_sweeps(1)
                .with_max_iterations(steps);
            let (path, _) = geodesic_path(start.view(), &Flat(1), &config).unwrap();
            [path[(1, 0)], path[(2, 0)]]
        };
        let assert_at = |max_move: f64, steps: usize, second: f64| {
            let got = interior(max_move, steps);
            assert!(
                (got[0] - 0.5 * second).abs() < 1e-12 && (got[1] - second).abs() < 1e-12,
                "{steps} steps with the cap {max_move}: {got:?}, image 2 belongs on {second}"
            );
        };
        // The default cap allows `|dy| = 1`: twelve full steps and the rest.
        let cap = GeodesicConfig::default().max_move;
        assert_eq!(cap, 0.5);
        for steps in [1, 2, 12] {
            assert_at(cap, steps, steps as f64 * 2.0_f64.sqrt() / 3.0);
        }
        assert_at(cap, 13, 6.0);
        // A cap of `|dy| = 13` covers the whole way.
        assert_at(6.5, 1, 6.0);
    }

    fn periodic_box() -> Cell {
        Cell::ortho(10.0, 10.0, 10.0).unwrap()
    }

    /// The pair coordinate of Eq. (7) for r_e = 2.
    fn pair_q(r: f64) -> f64 {
        (-MORSE_ALPHA * (r - 2.0) / 2.0).exp() + MORSE_BETA * 2.0 / r
    }

    /// Atom 1 sits 1.5 from atom 0 in the reactant and 2.5 in the product. The
    /// product places it at x = 9.5, so the naive difference is 8.0 along x.
    fn crossing_pair() -> Array2<f64> {
        Array2::from_shape_vec(
            (2, 6),
            vec![
                2.0, 5.0, 5.0, 0.5, 5.0, 5.0, //
                2.0, 5.0, 5.0, 9.5, 5.0, 5.0,
            ],
        )
        .unwrap()
    }

    fn periodic_pair() -> MorsePairChart {
        MorsePairChart::new(array![1.0, 1.0])
            .unwrap()
            .with_cell(periodic_box())
    }

    #[test]
    fn a_periodic_midpoint_takes_the_short_way_across_the_box() {
        let cell = periodic_box();
        let left = array![9.5, 5.0, 5.0];
        let right = array![0.5, 5.0, 5.0];
        let mid = toward(Some(&cell), left.view(), right.view(), 0.5);
        assert!((mid[0] - 10.0).abs() < 1e-12, "{}", mid[0]);
        let naive = toward(None, left.view(), right.view(), 0.5);
        assert!((naive[0] - 5.0).abs() < 1e-12);
        let quarter = toward(Some(&cell), left.view(), right.view(), 0.25);
        assert!((quarter[0] - 9.75).abs() < 1e-12, "{}", quarter[0]);
    }

    #[test]
    fn a_segment_across_the_box_has_the_chord_length_and_bounds() {
        let chart = periodic_pair();
        let path = crossing_pair();
        let measured = measure(path.view(), &chart, 10).unwrap();
        let expect = pair_q(1.5) - pair_q(2.5);
        // The pair distance runs 1.5, 2.0, 2.5 by the short way. Every sample lies
        // on that line, so the length and both bounds telescope to the chord.
        assert!(
            (measured.total.length - expect).abs() < 1e-12,
            "{}",
            measured.total.length
        );
        assert!(
            (measured.total.lower - expect).abs() < 1e-12,
            "{}",
            measured.total.lower
        );
        assert!(
            (measured.total.upper - expect).abs() < 1e-12,
            "{}",
            measured.total.upper
        );
    }

    #[test]
    fn an_inserted_image_crosses_the_box_with_the_segment() {
        let cell = periodic_box();
        let path = crossing_pair();
        let loose = Segment {
            length: 1.0,
            lower: 0.0,
            upper: 5.0,
        };
        let grown = insert_midpoints(&path, &[loose], &GeodesicConfig::default(), Some(&cell));
        assert_eq!(grown.nrows(), 3);
        assert!(grown[(1, 3)].abs() < 1e-12, "{}", grown[(1, 3)]);
        let free = insert_midpoints(
            &path,
            &[Segment {
                length: 1.0,
                lower: 0.0,
                upper: 5.0,
            }],
            &GeodesicConfig::default(),
            None,
        );
        assert!((free[(1, 3)] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn total_bound_slack_covers_one_floor_per_segment() {
        let config = GeodesicConfig::default();
        let lengths = GeodesicLengths {
            length: 1.0,
            lower: config.lower_ratio - 1.5 * CHORD_FLOOR,
            upper: 0.0,
        };
        assert!(bounds_tight(&lengths, 2, &config));
        assert!(!bounds_tight(&lengths, 1, &config));
    }

    #[test]
    fn a_singular_refinement_does_not_drop_the_other_segment() {
        struct RefuseQuarter;
        impl GeodesicChart for RefuseQuarter {
            fn n_coords(&self) -> usize {
                1
            }
            fn eval(
                &self,
                x: ndarray::ArrayView1<f64>,
                q: &mut Array1<f64>,
                b: &mut Array2<f64>,
            ) -> Result<(), SaddleError> {
                if x.iter().any(|v| (*v - 0.25).abs() < 1e-9) {
                    return Err(SaddleError::Invalid("quarter".into()));
                }
                q[0] = x[0];
                b.fill(0.0);
                b[(0, 0)] = 1.0;
                Ok(())
            }
        }
        let path = Array2::from_shape_vec((3, 1), vec![0.0, 1.0, 3.0]).unwrap();
        let loose = [
            Segment {
                length: 1.0,
                lower: 0.0,
                upper: 5.0,
            },
            Segment {
                length: 1.0,
                lower: 0.0,
                upper: 5.0,
            },
        ];
        let (grown, measured) =
            accepted_growth(&path, &loose, &GeodesicConfig::default(), &RefuseQuarter).unwrap();
        assert_eq!(grown.nrows(), 4);
        assert_eq!(measured.segments.len(), 3);
        assert!((grown[(2, 0)] - 2.0).abs() < 1e-12, "{}", grown[(2, 0)]);
        assert!(grown.iter().all(|v| (*v - 0.5).abs() > 1e-8));
    }

    #[test]
    fn a_wrapped_cluster_matches_the_same_cluster_unwrapped_in_free_space() {
        let radii = array![1.0, 0.8, 1.2];
        let periodic = MorsePairChart::new(radii.clone())
            .unwrap()
            .with_cell(periodic_box());
        let free = MorsePairChart::new(radii).unwrap();
        // The cluster straddles the x = 0 face. Atoms 0 and 2 are wrapped to
        // x near 10 in the wrapped rows and left at negative x in the free rows.
        let unwrapped = Array2::from_shape_vec(
            (3, 9),
            vec![
                0.3, 5.0, 5.0, 1.5, 5.5, 5.0, 0.8, 4.0, 5.2, //
                0.1, 5.1, 5.0, 1.2, 5.4, 5.1, 0.3, 3.9, 5.2, //
                -0.4, 5.0, 5.0, 0.9, 5.4, 5.0, -0.2, 3.9, 5.1,
            ],
        )
        .unwrap();
        let mut wrapped = unwrapped.clone();
        for row in 0..3 {
            for atom in 0..3 {
                if wrapped[(row, 3 * atom)] < 0.0 {
                    wrapped[(row, 3 * atom)] += 10.0;
                }
            }
        }
        assert!(wrapped[(2, 0)] > 9.0);
        let on_free = measure(unwrapped.view(), &free, 10).unwrap();
        let on_wrapped = measure(wrapped.view(), &periodic, 10).unwrap();
        assert!((on_free.total.length - on_wrapped.total.length).abs() < 1e-10);
        assert!((on_free.total.lower - on_wrapped.total.lower).abs() < 1e-10);
        assert!((on_free.total.upper - on_wrapped.total.upper).abs() < 1e-10);
        let (energy_free, gradient_free) = PathEnergy::new(unwrapped.view(), &free)
            .unwrap()
            .eval(interior_of(unwrapped.view()).view())
            .unwrap();
        let (energy_wrapped, gradient_wrapped) = PathEnergy::new(wrapped.view(), &periodic)
            .unwrap()
            .eval(interior_of(wrapped.view()).view())
            .unwrap();
        assert!((energy_free - energy_wrapped).abs() < 1e-10);
        for (u, v) in gradient_free.iter().zip(gradient_wrapped.iter()) {
            assert!((u - v).abs() < 1e-9, "{u} vs {v}");
        }
        let naive = measure(wrapped.view(), &free, 10).unwrap();
        assert!(
            (naive.total.length - on_wrapped.total.length).abs() > 0.05,
            "the box crossing must matter: {} vs {}",
            naive.total.length,
            on_wrapped.total.length
        );
    }

    #[test]
    fn the_periodic_gradient_matches_a_central_difference_across_the_box() {
        let chart = periodic_pair();
        let path = Array2::from_shape_vec(
            (3, 6),
            vec![
                2.0, 5.0, 5.0, 0.5, 5.2, 5.0, //
                2.0, 5.0, 5.0, 0.1, 5.3, 4.9, //
                2.0, 5.0, 5.0, 9.4, 5.1, 5.1,
            ],
        )
        .unwrap();
        assert_gradient(&chart, &path);
    }

    fn dissociation_ends() -> (Array1<f64>, Array1<f64>) {
        (
            array![0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            array![0.0, 0.0, 0.0, 6.0, 0.0, 0.0],
        )
    }

    fn morse_q(chart: &MorsePairChart, x: &Array1<f64>) -> f64 {
        sample(chart, x.view()).unwrap().q[0]
    }

    #[test]
    fn the_target_is_the_average_of_the_coordinates() {
        let chart = MorsePairChart::new(array![1.0, 1.0]).unwrap();
        let (a, b) = dissociation_ends();
        let target = internal_midpoint(a.view(), b.view(), &chart).unwrap();
        let expect = 0.5 * (morse_q(&chart, &a) + morse_q(&chart, &b));
        assert!(
            (target[0] - expect).abs() < 1e-15,
            "{} vs {expect}",
            target[0]
        );
        let cartesian_average = (&a + &b) * 0.5;
        let wrong = morse_q(&chart, &cartesian_average);
        assert!(
            (wrong - expect).abs() > 0.3,
            "q(avg) {wrong}, avg(q) {expect}"
        );
    }

    #[test]
    fn the_pulled_start_reaches_the_average_coordinate() {
        let chart = MorsePairChart::new(array![1.0, 1.0]).unwrap();
        let (a, b) = dissociation_ends();
        let expect = 0.5 * (morse_q(&chart, &a) + morse_q(&chart, &b));
        let config = GeodesicConfig::default();
        let start = pulled_start(a.view(), b.view(), &chart, &config).unwrap();
        let reached = morse_q(&chart, &start);
        // q(x) lands on (q(A) + q(B)) / 2. The Cartesian average would land on q((A + B) / 2).
        assert!(
            (reached - expect).abs() < 1e-5,
            "q(x) {reached}, target {expect}"
        );
    }

    #[test]
    fn the_same_seed_repeats_the_noisy_starts_and_another_seed_changes_them() {
        let chart = MorsePairChart::new(array![1.0, 1.0, 1.0]).unwrap();
        let a = array![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 3.5, 0.0, 0.0];
        let b = array![0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 3.0, 0.5];
        let base = GeodesicConfig::default();
        let first = pulled_start(a.view(), b.view(), &chart, &base).unwrap();
        let again = pulled_start(a.view(), b.view(), &chart, &base).unwrap();
        assert_eq!(first, again);
        let other = pulled_start(a.view(), b.view(), &chart, &base.clone().with_seed(7)).unwrap();
        assert!(first.iter().zip(other.iter()).any(|(u, v)| u != v));
    }
}
