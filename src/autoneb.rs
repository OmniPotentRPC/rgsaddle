//! AutoNEB grows a band by inserting images, then climbs.
//!
//! The climbing image and the dimer are one Householder reflection:
//! Goswami, Gunde, and Jónsson, Front. Chem. (2026),
//! doi:10.3389/fchem.2026.1807063.
//! The band and this climb stage follow that step, then Chill et al.,
//! Modelling Simul. Mater. Sci. Eng. 22, 055002 (2014),
//! doi:10.1088/0965-0393/22/5/055002, with eOn v2.9.0.1,
//! doi:10.5281/zenodo.18529496, then Kolsbjerg, Groves, and Hammer,
//! J. Chem. Phys. 145, 094107 (2016), doi:10.1063/1.4961868.
//!
//! The caller supplies the endpoints and any intermediate guesses.
//! Construction fills the band until it holds `n_simul + 2` images, or
//! `n_max` if that is smaller, by cutting the longest segment.
//! [`AutoNeb::run`] relaxes a local window, inserts one image where the
//! resolution is worst, and repeats until `n_max` images. Climbing
//! then runs on the window around the highest-energy image, as ASE's
//! `which_images_to_run_on` does. With [`AutoNebTuning::full_band`]
//! the full band is relaxed afterwards; the default stops after the
//! climbing window. An unchanged window keeps one [`BandSession`], so
//! its L-BFGS pairs survive a climb that starts on the same images.
//! A new index set starts with empty memory.
//!
//! `ImageInterpolation` places every new image. The initial fill
//! inserts one midpoint of the longest segment at a time. ASE's
//! AutoNEB, given only the two endpoints, places `n_simul` images in
//! one equal-spaced interpolate. Those two fills meet on a unit
//! segment when `n_simul` is 1 or 3, and they differ for 2.
//! `LinearInterpolation` is the straight minimum-image segment and the
//! default. [`AutoNebInterpolant::Idpp`] relaxes that midpoint on the
//! image-dependent pair potential of Smidstrup, Pedersen, Stokbro, and
//! Jonsson, J. Chem. Phys. 140, 214106 (2014), doi:10.1063/1.4878664,
//! toward the mean pair distances of the two segment ends, as ASE's
//! AutoNEB interpolates its three-image segment.
//! Buildup leaves climbing off. A uniform host spring keeps a private
//! per-segment list: the fill from two endpoints sets every segment to
//! `k * (n_simul + 1)`, and each later insertion replaces the cut
//! segment with two segments of twice that constant.
//! [`SpringKind::EnergyWeighted`] is carried into each window and
//! resolved there at every evaluation, the energy-weighted rule of
//! Henkelman, Uberuaga and Jonsson, J. Chem. Phys. 113, 9901 (2000),
//! doi:10.1063/1.1329672, with `E_ref` the higher-energy endpoint,
//! `max(E_0, E_n)`. Goswami, Gunde, and Jónsson, Front. Chem. 14,
//! 1807063 (2026), doi:10.3389/fchem.2026.1807063, use that
//! energy-weighted spring, and so do Ásgeirsson et al.,
//! J. Chem. Theory Comput. 17, 4929 (2021),
//! doi:10.1021/acs.jctc.1c00462, so the chain stiffens near the saddle.
//! [`crate::spring::EnergyEnds::Window`], the default, takes `E_ref`
//! from the window's own ends. [`crate::spring::EnergyEnds::Path`]
//! carries that reactant and product pair when a window no longer has
//! those images at its ends, and those two energies are copied onto
//! the window. The highest image and each segment's higher image stay
//! images of the window, its ends included.
//! [`crate::spring::EnergyReference`] still chooses the higher or the
//! lower of that pair.
//! [`EnergyWeightedDensity::Fixed`], the default, keeps `k_min` and
//! `k_max`. [`EnergyWeightedDensity::SegmentCount`] multiplies both
//! by `n / n_0` when a window is built. `n_0` is the segment count of
//! the path passed to [`AutoNeb::new`], before the initial fill, and
//! `n` is the segment count of the full path at that window.
//! Goswami, Gunde, and Jónsson use one interval `[k_min, k_max]`.
//! Henkelman and Jónsson write the parallel spring as `k` times the
//! difference of the neighbouring segment lengths, so on a path of
//! fixed length the same fractional spacing error is shorter by
//! `n_0 / n` unless `k` grows as `n / n_0`. Scaling both ends keeps
//! the dimensionless weight and applies that factor to every segment.
//! An inserted image does not inherit the cut segment's constant. [`SpringKind::OnsagerMachlupLive`] is carried the same
//! way, and each evaluation rebuilds its displacements from the
//! forces. A host-supplied [`SpringKind::Weighted`] list or stored
//! [`SpringKind::OnsagerMachlup`] displacements are refused with
//! [`SaddleError::Invalid`]: an inserted image has no entry in that
//! list, and copying one would keep a stale value. The solid-state
//! block is not part of this loop.
//!
//! `surface_rows` counts force evaluations: one row of
//! [`BandSurface::eval`] is one force call. A surface error discards
//! the window that was in progress and leaves the previous window in
//! place. [`AutoNeb::run`] starts once.
//!
//! [`AutoNebTuning::threads`] splits each evaluation into that many
//! contiguous image blocks. Block `r` of `n` is `image_block`. Each
//! block is evaluated on its own thread, and the energy and gradient
//! are stored at the image index after every block has finished.
//! [`worst_segment`] then reads that array from low index to high, so
//! the inserted image does not depend on which block finished first.
//! One thread evaluates the batch as a single call. The surface sees
//! one block per call. A host that tells a whole-band evaluation from
//! an interior evaluation by the row count should leave `threads` at 1.

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::band::{BandConfig, BandSession, BandStatus, BandSurface, Cell, CiConfig};
use crate::error::SaddleError;
use crate::idpp::{IdppConfig, PathInitializer, TricsStartConfig, initialize_path};
use crate::spring::{EnergyEnds, SpringKind};
use crate::stats::first_max;

/// Where one new image is placed.
///
/// `insert` returns the coordinates of the image that goes after
/// chain row `after`. `energies` is one entry per chain row; a linear
/// insert ignores it. An IDPP insert minimizes the image-dependent
/// pair potential on that segment.
pub(crate) trait ImageInterpolation: Sync {
    fn insert(
        &self,
        chain: ArrayView2<f64>,
        energies: &[Option<f64>],
        after: usize,
    ) -> Result<Array1<f64>, SaddleError>;
}

/// Straight minimum-image midpoint of the chosen segment.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LinearInterpolation {
    cell: Option<Cell>,
}

impl LinearInterpolation {
    fn new(cell: Option<Cell>) -> Self {
        Self { cell }
    }
}

impl ImageInterpolation for LinearInterpolation {
    fn insert(
        &self,
        chain: ArrayView2<f64>,
        energies: &[Option<f64>],
        after: usize,
    ) -> Result<Array1<f64>, SaddleError> {
        let _ = energies;
        let n = chain.nrows();
        let dof = chain.ncols();
        if n < 2 || after + 1 >= n || dof == 0 || !dof.is_multiple_of(3) {
            return Err(SaddleError::Shape(format!(
                "interpolation needs a segment inside a 3N chain; got {n} x {dof}, after {after}"
            )));
        }
        let left = chain.row(after);
        let right = chain.row(after + 1);
        if !left.iter().chain(right.iter()).all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        let mut step = &right - &left;
        if let Some(cell) = &self.cell {
            cell.minimum_image(&mut step);
        }
        if step.iter().any(|v| !v.is_finite()) || step.iter().all(|v| *v == 0.0) {
            return Err(if step.iter().any(|v| !v.is_finite()) {
                SaddleError::NonFinite("interpolation")
            } else {
                SaddleError::Invalid("interpolation segment has no finite length".into())
            });
        }
        let mid = &left + &step * 0.5;
        if mid.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        Ok(mid)
    }
}

/// Linear midpoint relaxed on the IDPP objective of its segment.
struct IdppInterpolation {
    cell: Option<crate::mic::ImageCell>,
    config: IdppConfig,
}

impl IdppInterpolation {
    fn new(cell: Option<Cell>, config: IdppConfig) -> Result<Self, SaddleError> {
        crate::idpp::check_config(&config)?;
        let pair_cell = match cell {
            Some(Cell(rows)) => Some(crate::mic::ImageCell::from_rows(rows).map_err(|err| {
                let reason = match err {
                    SaddleError::Invalid(reason) => reason,
                    other => other.to_string(),
                };
                SaddleError::Invalid(format!("AutoNEB IDPP insertion cell: {reason}"))
            })?),
            None => None,
        };
        Ok(Self {
            cell: pair_cell,
            config,
        })
    }
}

impl ImageInterpolation for IdppInterpolation {
    fn insert(
        &self,
        chain: ArrayView2<f64>,
        energies: &[Option<f64>],
        after: usize,
    ) -> Result<Array1<f64>, SaddleError> {
        let _ = energies;
        let n = chain.nrows();
        let dof = chain.ncols();
        if n < 2 || after + 1 >= n || dof == 0 || !dof.is_multiple_of(3) {
            return Err(SaddleError::Shape(format!(
                "interpolation needs a segment inside a 3N chain; got {n} x {dof}, after {after}"
            )));
        }
        let left = chain.row(after);
        let right = chain.row(after + 1);
        if !left.iter().chain(right.iter()).all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        let mut step = &right - &left;
        if let Some(cell) = &self.cell {
            crate::mic::wrap_difference_image(cell, &mut step);
        }
        if step.iter().any(|v| !v.is_finite()) || step.iter().all(|v| *v == 0.0) {
            return Err(if step.iter().any(|v| !v.is_finite()) {
                SaddleError::NonFinite("interpolation")
            } else {
                SaddleError::Invalid("interpolation segment has no finite length".into())
            });
        }
        let start = &left + &step * 0.5;
        if start.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        let image =
            crate::idpp::idpp_midpoint(left, right, start, self.cell.as_ref(), &self.config)?;
        if image.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        Ok(image)
    }
}

/// TRICS midpoint constructed from a seven-image segment.
struct TricsInterpolation {
    config: TricsStartConfig,
}

const TRICS_INSERTION_IMAGES: usize = 7;

impl TricsInterpolation {
    fn new(cell: Option<Cell>, config: TricsStartConfig) -> Result<Self, SaddleError> {
        if cell.is_some() {
            return Err(SaddleError::Invalid(
                "AutoNEB TRICS interpolation needs unwrapped free space coordinates".into(),
            ));
        }
        if let crate::idpp::TricsSeed::Idpp(idpp) = &config.seed {
            crate::idpp::check_config(idpp)?;
        }
        crate::trics::check_trics_config(&config.trics)?;
        Ok(Self { config })
    }
}

impl ImageInterpolation for TricsInterpolation {
    fn insert(
        &self,
        chain: ArrayView2<f64>,
        energies: &[Option<f64>],
        after: usize,
    ) -> Result<Array1<f64>, SaddleError> {
        let _ = energies;
        if after + 1 >= chain.nrows() {
            return Err(SaddleError::Shape(format!(
                "TRICS interpolation needs a segment after row {after}"
            )));
        }
        let dof = chain.ncols();
        if dof == 0 || !dof.is_multiple_of(3) {
            return Err(SaddleError::Shape(format!(
                "TRICS interpolation needs a 3N segment; got {dof} columns"
            )));
        }
        let left = chain.row(after);
        let right = chain.row(after + 1);
        if !left.iter().chain(right.iter()).all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        let step = &right - &left;
        if step.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        let path = initialize_path(
            chain.row(after),
            chain.row(after + 1),
            TRICS_INSERTION_IMAGES,
            None,
            &PathInitializer::Trics(self.config.clone()),
        )?;
        if path.nrows() <= TRICS_INSERTION_IMAGES / 2 {
            return Err(SaddleError::Shape(
                "TRICS interpolation returned no midpoint".into(),
            ));
        }
        let middle = path.row(TRICS_INSERTION_IMAGES / 2);
        if !middle.iter().all(|v| v.is_finite()) {
            return Err(SaddleError::NonFinite("TRICS interpolation"));
        }
        if middle == chain.row(after) || middle == chain.row(after + 1) {
            return Err(SaddleError::Solver(
                "TRICS interpolation produced a degenerate midpoint".into(),
            ));
        }
        Ok(middle.to_owned())
    }
}

/// Placement of each new image, the initial fill included.
#[derive(Clone, Debug, Default)]
pub enum AutoNebInterpolant {
    /// Minimum-image midpoint of the cut segment.
    #[default]
    Linear,
    /// That midpoint relaxed on the image-dependent pair potential,
    /// with target pair distances the mean of the segment ends. ASE's
    /// AutoNEB default. A zero row is an open axis, so a slab or a wire
    /// is accepted. Three nonzero rows must be linearly independent.
    /// One or two nonzero rows must be independent as well. An all-zero
    /// cell is refused; free space passes no cell.
    Idpp(IdppConfig),
}

/// Index of the segment where the next image goes.
///
/// `lengths[j]` is the distance from image `j` to image `j + 1`.
/// `energies` has one more entry than `lengths`. `span` is the
/// separation of the endpoints. `space_energy_ratio` is the threshold
/// used by ASE's AutoNEB (0.5 there).
///
/// The peak-weighted gap of segment `j` is the absolute value of
/// `(E[j+1] - E[j]) * (E[j+1] + E[j] - 2 E_min) / (2 (E_max - E_min))`.
/// `f_R` is the longest length divided by `span`. `g_R` is the largest
/// weight divided by `(E_max - E_min)`. The longest segment is cut when
/// `g_R` is not positive, `span` is not positive, or `f_R / g_R` exceeds
/// `space_energy_ratio`. Otherwise the largest weight is cut. Ties keep
/// the lower index. A ratio of 0 cuts the longest segment whenever both
/// resolutions are positive. A large ratio cuts the energy gap.
pub fn worst_segment(
    lengths: &[f64],
    energies: &[f64],
    span: f64,
    space_energy_ratio: f64,
) -> Result<usize, SaddleError> {
    if lengths.is_empty() || energies.len() != lengths.len() + 1 {
        return Err(SaddleError::Shape(format!(
            "worst segment needs one energy per image and one length per gap; got {} lengths and {} energies",
            lengths.len(),
            energies.len()
        )));
    }
    if !lengths.iter().chain(energies.iter()).all(|v| v.is_finite()) {
        return Err(SaddleError::NonFinite("worst segment"));
    }
    if !(space_energy_ratio >= 0.0 && space_energy_ratio.is_finite()) {
        return Err(SaddleError::Invalid(
            "space_energy_ratio must be finite and non-negative".into(),
        ));
    }
    let longest = first_max(lengths);
    if !(span > 0.0 && span.is_finite()) {
        return Ok(longest);
    }
    let emin = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let emax = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let enorm = emax - emin;
    if !enorm.is_finite() {
        return Err(SaddleError::NonFinite("worst segment"));
    }
    if enorm <= 0.0 {
        return Ok(longest);
    }
    let mut weights = Vec::with_capacity(lengths.len());
    for j in 0..lengths.len() {
        let gap = (energies[j + 1] - energies[j]) * (energies[j + 1] + energies[j] - 2.0 * emin)
            / (2.0 * enorm);
        if !gap.is_finite() {
            return Err(SaddleError::NonFinite("worst segment"));
        }
        weights.push(gap.abs());
    }
    let f_r = lengths.iter().copied().fold(0.0_f64, f64::max) / span;
    // The second division is the ASE ratio. Both factors have to stay,
    // or the threshold no longer matches that comparison.
    let g_r = weights.iter().copied().fold(0.0_f64, f64::max) / enorm;
    if g_r <= 0.0 || f_r / g_r > space_energy_ratio {
        Ok(longest)
    } else {
        Ok(first_max(&weights))
    }
}

/// Contiguous images owned by one rank.
///
/// Ranks `0..n_ranks` cover `0..n_images` without overlap. The first
/// `n_images % n_ranks` ranks own one extra image. A rank past
/// `n_ranks`, a zero rank count, or an empty band returns an empty
/// range.
pub(crate) fn image_block(n_images: usize, rank: usize, n_ranks: usize) -> std::ops::Range<usize> {
    if n_ranks == 0 || rank >= n_ranks || n_images == 0 {
        return 0..0;
    }
    let base = n_images / n_ranks;
    let extra = n_images % n_ranks;
    let start = rank * base + rank.min(extra);
    let len = base + usize::from(rank < extra);
    start..start + len
}

/// One rank's block and the arrays its surface call fills, kept from
/// one evaluation to the next.
#[derive(Default)]
struct RankBlock {
    rows: std::ops::Range<usize>,
    energies: Array1<f64>,
    gradients: Array2<f64>,
    result: Option<Result<(), SaddleError>>,
}

/// Worker threads kept for every image evaluation of one search.
///
/// [`eval_images`] builds a pool for a single call. [`AutoNeb`] and a
/// band session with image threads keep one pool for the whole run,
/// so a band step does not spawn operating system threads or allocate
/// block arrays. Each rank still owns [`image_block`], and the block
/// is stored at that image index after every rank has finished.
pub(crate) struct ImageEvalPool {
    threads: usize,
    pool: rayon::ThreadPool,
    blocks: Mutex<Vec<RankBlock>>,
}

impl ImageEvalPool {
    /// `threads` is the worker count. Zero is an error.
    pub(crate) fn new(threads: usize) -> Result<Self, SaddleError> {
        if threads == 0 {
            return Err(SaddleError::Invalid(
                "image evaluation needs at least one thread".into(),
            ));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|err| SaddleError::Invalid(format!("image evaluation pool: {err}")))?;
        Ok(Self {
            threads,
            pool,
            blocks: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Run deterministic per-image work on the pool kept by the session.
    pub(crate) fn install<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        self.pool.install(work)
    }

    /// Evaluate `positions` on this pool. See [`eval_images`].
    pub(crate) fn eval<S: BandSurface + ?Sized>(
        &self,
        surface: &S,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        eval_checked(surface, None, positions, energies, gradients, Some(self))
    }

    /// Evaluate `positions` tagged with `ids` on this pool.
    pub(crate) fn eval_with_ids<S: BandSurface + ?Sized>(
        &self,
        surface: &S,
        ids: &[crate::stencil::ImageId],
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        eval_checked(
            surface,
            Some(ids),
            positions,
            energies,
            gradients,
            Some(self),
        )
    }
}

/// Evaluate every image and store the answer at that image's index.
///
/// `threads` is the rank count. Rank `r` evaluates
/// [`image_block`] of `min(threads, n)` on the pool when that count is
/// greater than one. The block is written back only after every rank
/// has finished, in image order, so a slower rank cannot change which
/// slot receives which row. One thread, or a single image, calls
/// [`BandSurface::eval`] once on the whole batch. The stored values
/// match that call when the surface depends only on the row it is
/// given. `threads == 0` is an error. An empty batch is a no-op.
/// There is no SIMD path: each row is scalar `f64` arithmetic.
#[allow(dead_code)]
pub(crate) fn eval_images<S: BandSurface + ?Sized>(
    surface: &S,
    positions: ArrayView2<f64>,
    energies: &mut Array1<f64>,
    gradients: &mut Array2<f64>,
    threads: usize,
) -> Result<(), SaddleError> {
    if threads == 0 {
        return Err(SaddleError::Invalid(
            "image evaluation needs at least one thread".into(),
        ));
    }
    let n = positions.nrows();
    if n > 1 && threads > 1 {
        let pool = ImageEvalPool::new(threads)?;
        return pool.eval(surface, positions, energies, gradients);
    }
    eval_checked(surface, None, positions, energies, gradients, None)
}

fn eval_checked<S: BandSurface + ?Sized>(
    surface: &S,
    ids: Option<&[crate::stencil::ImageId]>,
    positions: ArrayView2<f64>,
    energies: &mut Array1<f64>,
    gradients: &mut Array2<f64>,
    pool: Option<&ImageEvalPool>,
) -> Result<(), SaddleError> {
    let n = positions.nrows();
    let dof = positions.ncols();
    if energies.len() != n || gradients.dim() != (n, dof) {
        return Err(SaddleError::Shape(format!(
            "image evaluation needs one energy and one gradient row per image; got {n} positions, {} energies, {} x {} gradients",
            energies.len(),
            gradients.nrows(),
            gradients.ncols()
        )));
    }
    if let Some(ids) = ids
        && ids.len() != n
    {
        return Err(SaddleError::Shape(format!(
            "image evaluation needs one id per image; got {n} positions and {} ids",
            ids.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let Some(pool) = pool else {
        return match ids {
            Some(ids) => surface.eval_with_ids(ids, positions, energies, gradients),
            None => surface.eval(positions, energies, gradients),
        };
    };
    let ranks = pool.threads.min(n);
    if ranks <= 1 {
        return match ids {
            Some(ids) => surface.eval_with_ids(ids, positions, energies, gradients),
            None => surface.eval(positions, energies, gradients),
        };
    }
    let mut held = match pool.blocks.lock() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    };
    held.resize_with(ranks, RankBlock::default);
    let blocks = &mut held[..ranks];
    for (rank, block) in blocks.iter_mut().enumerate() {
        block.rows = image_block(n, rank, ranks);
        let len = block.rows.len();
        if block.energies.len() != len {
            block.energies = Array1::zeros(len);
        }
        if block.gradients.dim() != (len, dof) {
            block.gradients = Array2::zeros((len, dof));
        }
        block.energies.fill(0.0);
        block.gradients.fill(0.0);
        block.result = None;
    }
    debug_assert!(blocks_cover(blocks, n));
    pool.pool.install(|| {
        use rayon::prelude::*;
        blocks.par_iter_mut().for_each(|block| {
            let view = positions.slice(ndarray::s![block.rows.clone(), ..]);
            block.result = Some(match ids {
                Some(ids) => surface.eval_with_ids(
                    &ids[block.rows.clone()],
                    view,
                    &mut block.energies,
                    &mut block.gradients,
                ),
                None => surface.eval(view, &mut block.energies, &mut block.gradients),
            });
        });
    });
    for block in blocks.iter_mut() {
        match block.result.take() {
            Some(Ok(())) => {}
            Some(Err(err)) => return Err(err),
            None => {
                return Err(SaddleError::Invalid(
                    "image evaluation rank did not finish".into(),
                ));
            }
        }
    }
    for block in blocks.iter() {
        energies
            .slice_mut(ndarray::s![block.rows.clone()])
            .assign(&block.energies);
        gradients
            .slice_mut(ndarray::s![block.rows.clone(), ..])
            .assign(&block.gradients);
    }
    Ok(())
}

fn blocks_cover(blocks: &[RankBlock], n: usize) -> bool {
    let mut next = 0;
    for block in blocks {
        if block.rows.start != next {
            return false;
        }
        next = block.rows.end;
    }
    next == n
}

/// Surface that evaluates images on a search's pool.
struct RankedEval<'a, S> {
    surface: &'a S,
    pool: Option<&'a ImageEvalPool>,
    trace: &'a Trace,
    window: &'a [usize],
}

impl<S: BandSurface> BandSurface for RankedEval<'_, S> {
    fn eval(
        &self,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        let images = batch_images(self.window, positions.nrows())?;
        if let Some(slot) = &self.trace.samples {
            let stage = AutoNebStage::from_byte(self.trace.stage.load(Ordering::Relaxed));
            let step = self.trace.step.load(Ordering::Relaxed);
            let mut samples = slot.lock().unwrap_or_else(|err| err.into_inner());
            for (image, position) in images.into_iter().zip(positions.outer_iter()) {
                samples.push(AutoNebSample {
                    stage,
                    step,
                    image,
                    position: position.iter().copied().collect(),
                });
            }
        }
        match self.pool {
            Some(pool) => pool.eval(self.surface, positions, energies, gradients),
            None => self.surface.eval(positions, energies, gradients),
        }
    }

    fn hessian_vector(
        &self,
        positions: ArrayView2<f64>,
        direction: ArrayView2<f64>,
    ) -> Result<Option<Array2<f64>>, SaddleError> {
        self.surface.hessian_vector(positions, direction)
    }
}

impl AutoNebStage {
    fn from_byte(byte: u8) -> Self {
        match byte {
            1 => Self::Insertion,
            2 => Self::Climb,
            3 => Self::FullBand,
            _ => Self::Initial,
        }
    }

    fn as_byte(self) -> u8 {
        match self {
            Self::Initial => 0,
            Self::Insertion => 1,
            Self::Climb => 2,
            Self::FullBand => 3,
        }
    }
}

/// How an energy-weighted interval follows the number of images.
///
/// [`EnergyWeightedDensity::Fixed`] leaves `k_min` and `k_max` as the
/// host set them. [`EnergyWeightedDensity::SegmentCount`] multiplies
/// both by `n / n_0` when a window is built. `n_0` is the number of
/// segments on the path passed to [`AutoNeb::new`], before the initial
/// fill. `n` is the number of segments on the full path at that
/// window, endpoints included in the image count. The weight between
/// the two bounds is unchanged.
///
/// Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
/// doi:10.3389/fchem.2026.1807063, use one interval for this spring.
/// Henkelman and Jónsson, J. Chem. Phys. 113, 9978 (2000),
/// doi:10.1063/1.1323224, write the parallel spring force as `k` times
/// the difference of the neighbouring segment lengths. On a path of
/// fixed length those lengths shrink as `1/n`, so the same fractional
/// spacing error is shorter by `n_0/n` unless `k` grows as `n/n_0`.
/// Ásgeirsson et al., J. Chem. Theory Comput. 17, 4929 (2021),
/// doi:10.1021/acs.jctc.1c00462, publish the same one interval.
/// Scaling both ends keeps that dimensionless weight. The rule has one
/// interval for the window, so the factor is shared by every segment.
///
/// A uniform spring and a live Onsager-Machlup spring ignore this
/// setting. A uniform spring that starts from two images already uses
/// the same ratio: the fill sets every segment to `k * (n_simul + 1)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EnergyWeightedDensity {
    /// Keep `k_min` and `k_max`.
    #[default]
    Fixed,
    /// Multiply `k_min` and `k_max` by `n / n_0`.
    SegmentCount,
}

/// AutoNEB controls stored on [`BandConfig::autoneb`].
///
/// Distances and forces are in the caller's units. Climbing uses the
/// parent band's [`BandConfig::climbing`] settings.
///
/// Non-exhaustive: start from [`AutoNebTuning::default`] and chain the
/// `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AutoNebTuning {
    /// Free images in a local window. The window pins one image on
    /// each side, so it holds `n_simul + 2` images when the band is
    /// at least that long.
    pub n_simul: usize,
    /// Images at the end, endpoints included.
    pub n_max: usize,
    /// Force stop for every window before the climb.
    pub local_force_tol: f64,
    /// Step cap for every window before the climb.
    pub local_max_steps: usize,
    /// Step cap for the climbing window.
    pub climb_max_steps: usize,
    /// See [`worst_segment`]. Default 0.5.
    pub space_energy_ratio: f64,
    /// Arm the climbing image after the last insertion.
    pub climb: bool,
    /// Also relax the full band after the climbing window.
    ///
    /// ASE and Kolsbjerg stop after the climbing window, so this is
    /// off by default.
    pub full_band: bool,
    /// Threads that evaluate images. `1` evaluates the batch on the
    /// calling thread. A larger value uses `image_block` and stores
    /// each result by image index. The surface sees one block per call.
    pub threads: usize,
    /// Store every evaluated row.
    ///
    /// Off by default, which stores nothing and takes no sample lock.
    /// On, each force call stores one `f64` per degree of freedom.
    pub record_samples: bool,
    /// Placement of each new image. Default
    /// [`AutoNebInterpolant::Linear`].
    pub interpolant: AutoNebInterpolant,
    /// TRICS placement of each new image, the initial fill included.
    ///
    /// `Some` builds a seven-image TRICS path on the cut segment and
    /// inserts its middle image. It needs unwrapped free space
    /// coordinates, so a periodic band refuses it. It is an alternative
    /// to [`AutoNebTuning::interpolant`], which must then stay at
    /// [`AutoNebInterpolant::Linear`]; setting both is refused. `None`,
    /// the default, leaves placement to `interpolant`.
    pub trics: Option<TricsStartConfig>,
    /// Density factor for an energy-weighted interval.
    /// [`EnergyWeightedDensity::Fixed`] is the default.
    pub energy_weighted_density: EnergyWeightedDensity,
}

with_setters!(AutoNebTuning {
    with_n_simul => n_simul: val usize,
    with_n_max => n_max: val usize,
    with_local_force_tol => local_force_tol: val f64,
    with_local_max_steps => local_max_steps: val usize,
    with_climb_max_steps => climb_max_steps: val usize,
    with_space_energy_ratio => space_energy_ratio: val f64,
    with_climb => climb: val bool,
    with_full_band => full_band: val bool,
    with_threads => threads: val usize,
    with_record_samples => record_samples: val bool,
    with_interpolant => interpolant: val AutoNebInterpolant,
    with_trics => trics: opt TricsStartConfig,
    with_energy_weighted_density => energy_weighted_density: val EnergyWeightedDensity,
});

impl Default for AutoNebTuning {
    fn default() -> Self {
        Self {
            n_simul: 3,
            n_max: 7,
            local_force_tol: 1e-1,
            local_max_steps: 100,
            climb_max_steps: 2000,
            space_energy_ratio: 0.5,
            climb: true,
            full_band: false,
            threads: 1,
            record_samples: false,
            interpolant: AutoNebInterpolant::Linear,
            trics: None,
            energy_weighted_density: EnergyWeightedDensity::Fixed,
        }
    }
}

impl AutoNebTuning {
    fn validate(&self, band: &BandConfig) -> Result<(), SaddleError> {
        if self.n_simul == 0 {
            return Err(SaddleError::Invalid(
                "AutoNEB n_simul must be at least 1".into(),
            ));
        }
        let Some(window) = self.n_simul.checked_add(2) else {
            return Err(SaddleError::Invalid("AutoNEB window does not fit".into()));
        };
        if self.n_max < window {
            return Err(SaddleError::Invalid(format!(
                "AutoNEB n_max ({}) must be at least n_simul + 2 ({window})",
                self.n_max
            )));
        }
        if self.local_max_steps == 0 || self.climb_max_steps == 0 {
            return Err(SaddleError::Invalid(
                "AutoNEB step caps must be at least 1".into(),
            ));
        }
        if self.threads == 0 {
            return Err(SaddleError::Invalid(
                "AutoNEB needs at least one image-evaluation thread".into(),
            ));
        }
        if !(self.local_force_tol > 0.0 && self.local_force_tol.is_finite()) {
            return Err(SaddleError::Invalid(
                "AutoNEB local force tolerance must be finite and positive".into(),
            ));
        }
        if !(band.force_tol > 0.0 && band.force_tol.is_finite()) {
            return Err(SaddleError::Invalid(
                "AutoNEB force tolerance must be finite and positive".into(),
            ));
        }
        if !(self.space_energy_ratio >= 0.0 && self.space_energy_ratio.is_finite()) {
            return Err(SaddleError::Invalid(
                "AutoNEB space_energy_ratio must be finite and non-negative".into(),
            ));
        }
        if band.solid.is_some() {
            return Err(SaddleError::Invalid(
                "AutoNEB does not carry the solid-state block".into(),
            ));
        }
        if band.string.is_some() {
            return Err(SaddleError::Invalid(
                "AutoNEB windows relax with rescaled springs; the simplified string method has no springs"
                    .into(),
            ));
        }
        carried_spring(&band.spring)?;
        let method = if band.quickmin {
            rgmin::Method::QuickMin
        } else {
            band.method.clone()
        };
        crate::band::check_force_driven(&method)
    }
}

/// Result of [`AutoNeb::run`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AutoNebReport {
    /// Whether this step is still running or has converged.
    pub status: BandStatus,
    /// Max absolute projected-force component on the last window.
    pub max_force: f64,
    /// Climbing image in the full band. `None` when climbing is off
    /// or the highest interior image of the window does not lie above
    /// both of that window's ends.
    pub ci_index: Option<usize>,
    /// Rows passed to [`BandSurface::eval`]. One row is one force call.
    pub surface_rows: usize,
    /// Number of images, endpoints included.
    pub n_images: usize,
    /// Steps the last stage took. A window kept from the stage before
    /// does not carry that stage's steps into this count.
    pub iteration: usize,
}

/// One stretch of [`AutoNeb::run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AutoNebStage {
    /// Fill plus the first local window.
    Initial,
    /// One insertion and the window that follows it.
    Insertion,
    /// Climbing window.
    Climb,
    /// Full band, only when [`AutoNebTuning::full_band`] is set.
    FullBand,
}

/// Positions of one evaluated image, keyed so block order does not matter.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AutoNebSample {
    /// Which AutoNEB stage produced this record.
    pub stage: AutoNebStage,
    /// Index of the step inside its stage.
    pub step: u32,
    /// Band image index. Endpoints are 0 and n_images - 1.
    pub image: usize,
    /// Cartesian coordinates, length 3N, in the host's length unit.
    pub position: Vec<f64>,
}

/// One optimizer step inside a stage.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AutoNebStep {
    /// Number of steps taken.
    pub iteration: usize,
    /// Index of the climbing image, or none when no image climbs.
    pub ci_index: Option<usize>,
    /// Largest absolute force component, in the host's force units.
    pub max_force: f64,
}

/// Calls and climbing image for one stage.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AutoNebStageLog {
    /// Which AutoNEB stage produced this record.
    pub stage: AutoNebStage,
    /// Surface evaluations charged to this record.
    pub calls: usize,
    /// Index of the climbing image, or none when no image climbs.
    pub ci_index: Option<usize>,
    /// A new [`BandSession`] was opened for this stage.
    pub opened_session: bool,
    /// Steps recorded for this stage.
    pub steps: Vec<AutoNebStep>,
}

struct Trace {
    samples: Option<Mutex<Vec<AutoNebSample>>>,
    stage: AtomicU8,
    step: AtomicU32,
}

/// One band session kept while its image indices do not change.
struct OpenWindow {
    indices: Vec<usize>,
    session: BandSession,
}

/// How AutoNEB carries [`BandConfig::spring`] across insertion.
///
/// A uniform constant is the ASE rescaling. A live kind is the band's
/// own rule, applied to the images of each window at every evaluation.
enum CarriedSpring {
    Uniform { base_k: f64 },
    Live(SpringKind),
}

fn carried_spring(spring: &SpringKind) -> Result<CarriedSpring, SaddleError> {
    match spring {
        SpringKind::Uniform { k } if k.is_finite() => Ok(CarriedSpring::Uniform { base_k: *k }),
        SpringKind::Uniform { .. } => Err(SaddleError::Invalid(
            "AutoNEB spring constant must be finite".into(),
        )),
        SpringKind::EnergyWeighted { k_min, k_max, .. }
            if k_min.is_finite() && k_max.is_finite() && *k_min > 0.0 && k_min <= k_max =>
        {
            Ok(CarriedSpring::Live(spring.clone()))
        }
        SpringKind::EnergyWeighted { k_min, k_max, .. } => Err(SaddleError::Invalid(format!(
            "energy-weighted springs need 0 < k_min <= k_max; got {k_min} and {k_max}"
        ))),
        SpringKind::OnsagerMachlupLive { k } if k.is_finite() => {
            Ok(CarriedSpring::Live(spring.clone()))
        }
        SpringKind::OnsagerMachlupLive { k } => Err(SaddleError::Invalid(format!(
            "Onsager-Machlup spring constant must be finite; got {k}"
        ))),
        SpringKind::Weighted { .. } => Err(SaddleError::Invalid(
            "AutoNEB has no rule for a host-supplied weighted spring: the constants belong \
             to the segments they were built for, and an inserted image has none to recompute. \
             Use energy-weighted springs so each evaluation sets them from the images"
                .into(),
        )),
        SpringKind::OnsagerMachlup { .. } => Err(SaddleError::Invalid(
            "AutoNEB has no rule for stored Onsager-Machlup displacements: they belong to the \
             images they were built for. Use live Onsager-Machlup springs so each evaluation \
             rebuilds them from the forces"
                .into(),
        )),
    }
}

fn wants_path_ends(carry: &CarriedSpring) -> bool {
    matches!(
        carry,
        CarriedSpring::Live(SpringKind::EnergyWeighted {
            ends: EnergyEnds::Path { .. },
            ..
        })
    )
}

/// Copy path ends onto an energy-weighted spring and apply its density.
///
/// A window spring and an Onsager-Machlup spring are returned as they
/// are. A path pair that is still empty stays empty, and the resolver
/// then reads the evaluated ends. [`EnergyWeightedDensity::SegmentCount`]
/// multiplies both bounds by `segments_now / segments_initial`, starting
/// from the host interval on every call.
fn spring_for_window(
    kind: &SpringKind,
    energies: &[Option<f64>],
    density: EnergyWeightedDensity,
    segments_now: usize,
    segments_initial: usize,
) -> SpringKind {
    let mut kind = kind.clone();
    if let SpringKind::EnergyWeighted {
        k_min, k_max, ends, ..
    } = &mut kind
    {
        if let EnergyEnds::Path { reactant, product } = ends {
            let last = energies.len() - 1;
            if let (Some(left), Some(right)) = (energies[0], energies[last]) {
                *reactant = Some(left);
                *product = Some(right);
            }
        }
        match density {
            EnergyWeightedDensity::Fixed => {}
            EnergyWeightedDensity::SegmentCount => {
                if segments_initial > 0 {
                    let factor = segments_now as f64 / segments_initial as f64;
                    *k_min *= factor;
                    *k_max *= factor;
                }
            }
        }
    }
    kind
}

/// Growing band.
///
/// [`AutoNebTuning::interpolant`] places each image.
///
/// # Examples
///
/// AutoNEB between minima B and C of the Müller-Brown surface, one atom
/// in the plane z = 0. The band starts from its two endpoints, grows to
/// seven images, and climbs to the saddle near (0.212, 0.293).
///
/// ```
/// use ndarray::{Array1, Array2, ArrayView2, array};
/// use rgsaddle::{AutoNeb, AutoNebTuning, BandConfig, BandStatus, BandSurface, SaddleError};
///
/// # const A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
/// # const XX: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
/// # const XY: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
/// # const YY: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
/// # const X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
/// # const Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];
/// # fn muller_brown(x: f64, y: f64) -> (f64, f64, f64) {
/// #     let (mut e, mut gx, mut gy) = (0.0, 0.0, 0.0);
/// #     for i in 0..4 {
/// #         let (dx, dy) = (x - X0[i], y - Y0[i]);
/// #         let t = A[i] * (XX[i] * dx * dx + XY[i] * dx * dy + YY[i] * dy * dy).exp();
/// #         e += t;
/// #         gx += t * (2.0 * XX[i] * dx + XY[i] * dy);
/// #         gy += t * (XY[i] * dx + 2.0 * YY[i] * dy);
/// #     }
/// #     (e, gx, gy)
/// # }
/// struct MullerBrown;
///
/// impl BandSurface for MullerBrown {
///     fn eval(
///         &self,
///         positions: ArrayView2<f64>,
///         energies: &mut Array1<f64>,
///         gradients: &mut Array2<f64>,
///     ) -> Result<(), SaddleError> {
///         for (i, r) in positions.outer_iter().enumerate() {
///             let (e, gx, gy) = muller_brown(r[0], r[1]);
///             energies[i] = e;
///             gradients.row_mut(i).assign(&array![gx, gy, 0.0]);
///         }
///         Ok(())
///     }
/// }
///
/// let endpoints = array![[-0.050011, 0.466694, 0.0], [0.623499, 0.028038, 0.0]];
/// let config = BandConfig::default()
///     .with_force_tol(1e-2)
///     .with_max_move(0.05)
///     .with_autoneb(AutoNebTuning::default().with_n_max(7));
/// let mut autoneb = AutoNeb::new(config, endpoints)?;
/// let report = autoneb.run(&MullerBrown)?;
///
/// assert_eq!(report.status, BandStatus::Converged);
/// assert_eq!(report.n_images, 7);
/// let saddle = autoneb.positions().row(report.ci_index.unwrap()).to_owned();
/// assert!((saddle[0] - 0.212).abs() < 0.01 && (saddle[1] - 0.293).abs() < 0.01);
/// # Ok::<(), SaddleError>(())
/// ```
pub struct AutoNeb {
    band: BandConfig,
    tuning: AutoNebTuning,
    interpolation: Box<dyn ImageInterpolation + Sync>,
    positions: Array2<f64>,
    energies: Vec<Option<f64>>,
    /// ASE per-segment constants of a uniform spring. `springs[j]`
    /// couples images `j` and `j + 1`. Empty when [`CarriedSpring::Live`]
    /// leaves the constants to the band.
    springs: Vec<f64>,
    /// Host spring, uniform and rescaled, or resolved by the band.
    carry: CarriedSpring,
    /// Segments on the path passed to [`AutoNeb::new`], before the fill.
    initial_segments: usize,
    /// Segment index of each insertion, including the initial fill.
    insertions: Vec<usize>,
    surface_rows: usize,
    ci_index: Option<usize>,
    started: bool,
    pool: Option<ImageEvalPool>,
    open: Option<OpenWindow>,
    /// Times [`BandSession::new`] ran. An unchanged window does not
    /// increment it.
    sessions_opened: usize,
    trace: Arc<Trace>,
    stages: Vec<AutoNebStageLog>,
    cuts: Vec<AutoNebCut>,
}

/// Energies and lengths at one insertion decision.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct AutoNebCut {
    /// The index.
    pub index: usize,
    /// The energies.
    pub energies: Vec<f64>,
    /// The lengths.
    pub lengths: Vec<f64>,
}

impl AutoNeb {
    /// Fill `initial` up to the first window with
    /// [`AutoNebTuning::interpolant`] or [`AutoNebTuning::trics`], which
    /// also place every later image. `initial` has at least the two endpoints.
    /// [`BandConfig::autoneb`] supplies the tuning; `None` uses
    /// [`AutoNebTuning::default`].
    pub fn new(config: BandConfig, initial: Array2<f64>) -> Result<Self, SaddleError> {
        let tuning = config.autoneb.clone().unwrap_or_default();
        if let Some(trics) = tuning.trics {
            if !matches!(tuning.interpolant, AutoNebInterpolant::Linear) {
                return Err(SaddleError::Invalid(
                    "AutoNEB takes either an interpolant or TRICS placement, not both".into(),
                ));
            }
            let interpolation = TricsInterpolation::new(config.cell, trics)?;
            return Self::with_interpolation(config, initial, interpolation);
        }
        match tuning.interpolant {
            AutoNebInterpolant::Linear => {
                let interpolation = LinearInterpolation::new(config.cell);
                Self::with_interpolation(config, initial, interpolation)
            }
            AutoNebInterpolant::Idpp(idpp) => {
                let interpolation = IdppInterpolation::new(config.cell, idpp)?;
                Self::with_interpolation(config, initial, interpolation)
            }
        }
    }

    /// Same as [`AutoNeb::new`] with a caller-supplied interpolant.
    pub(crate) fn with_interpolation(
        config: BandConfig,
        initial: Array2<f64>,
        interpolation: impl ImageInterpolation + 'static,
    ) -> Result<Self, SaddleError> {
        if let Some(cell) = &config.cell {
            cell.check()?;
        }
        let tuning = config.autoneb.clone().unwrap_or_default();
        tuning.validate(&config)?;
        check_initial(&initial, tuning.n_max)?;
        let mut initial = initial;
        crate::band::check_fixed(&config, initial.view())?;
        crate::band::pin_fixed_rows(&config.fixed_atoms, &mut initial);
        let pool = if tuning.threads > 1 {
            Some(ImageEvalPool::new(tuning.threads)?)
        } else {
            None
        };
        let n = initial.nrows();
        let carry = carried_spring(&config.spring)?;
        let springs = match &carry {
            CarriedSpring::Uniform { base_k } => vec![*base_k; n - 1],
            CarriedSpring::Live(_) => Vec::new(),
        };
        let record_samples = tuning.record_samples;
        let mut search = Self {
            band: config,
            tuning,
            interpolation: Box::new(interpolation),
            positions: initial,
            energies: vec![None; n],
            springs,
            carry,
            initial_segments: n - 1,
            insertions: Vec::new(),
            surface_rows: 0,
            ci_index: None,
            started: false,
            pool,
            open: None,
            sessions_opened: 0,
            trace: Arc::new(Trace {
                samples: record_samples.then(|| Mutex::new(Vec::new())),
                stage: AtomicU8::new(0),
                step: AtomicU32::new(0),
            }),
            stages: Vec::new(),
            cuts: Vec::new(),
        };
        search.fill_initial()?;
        Ok(search)
    }

    /// Cartesian coordinates. A band stores one row per image.
    pub fn positions(&self) -> ArrayView2<'_, f64> {
        self.positions.view()
    }

    /// Energy of each image after the last evaluation that wrote it.
    /// `None` until that image has been evaluated.
    pub fn energies(&self) -> &[Option<f64>] {
        &self.energies
    }

    /// Climbing image.
    pub fn climbing_image(&self) -> Option<usize> {
        self.ci_index
    }

    /// Image rows the surface evaluated during this step.
    pub fn surface_rows(&self) -> usize {
        self.surface_rows
    }

    /// Times a new band session was opened.
    pub fn sessions_opened(&self) -> usize {
        self.sessions_opened
    }

    /// Evaluated rows, stored by stage, step, and image index.
    ///
    /// Empty unless [`AutoNebTuning::record_samples`] was set.
    pub fn samples(&self) -> Vec<AutoNebSample> {
        let Some(samples) = &self.trace.samples else {
            return Vec::new();
        };
        samples
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clone()
    }

    /// Per-stage force calls, climbing image, and step log.
    pub fn stages(&self) -> &[AutoNebStageLog] {
        &self.stages
    }

    /// Insertion decisions after the initial fill, with the energies
    /// and segment lengths that selected them.
    pub fn cuts(&self) -> &[AutoNebCut] {
        &self.cuts
    }

    /// ASE per-segment springs of a uniform host spring.
    ///
    /// Empty when the host spring is resolved by the band.
    #[cfg(test)]
    pub(crate) fn springs(&self) -> &[f64] {
        &self.springs
    }

    /// Spring on the open window, if a window has been built.
    #[cfg(test)]
    pub(crate) fn window_spring(&self) -> Option<&SpringKind> {
        self.open.as_ref().map(|open| open.session.spring())
    }

    /// Segment index of each insertion, initial fill included.
    ///
    /// The index is the image after which the new images were placed,
    /// in the band as it stood before that insertion.
    pub fn insertions(&self) -> &[usize] {
        &self.insertions
    }

    /// Relax, insert, and climb. The full band follows only when
    /// [`AutoNebTuning::full_band`] is set.
    ///
    /// The local windows use [`AutoNebTuning::local_force_tol`]. The
    /// climbing window and the optional full band use
    /// [`BandConfig::force_tol`] and the band's climbing settings.
    /// An unchanged window keeps its [`BandSession`]. A different
    /// index set starts a new one, with empty L-BFGS memory.
    ///
    /// With [`BandConfig::remove_rotation_and_translation`] each window
    /// is fitted into the frame of its stored left image, the right
    /// image included, and that fitted window is what the search stores.
    /// The reactant stays. The product is the fitted image. The energies
    /// are the energies of those fitted images, so the returned path,
    /// its energies and both endpoints are the band the session
    /// optimized.
    pub fn run<S: BandSurface>(&mut self, surface: &S) -> Result<AutoNebReport, SaddleError> {
        if self.started {
            return Err(SaddleError::Invalid(
                "AutoNEB has already been started".into(),
            ));
        }
        self.started = true;
        let mut last = self.stage(
            surface,
            AutoNebStage::Initial,
            false,
            false,
            self.tuning.local_force_tol,
            self.tuning.local_max_steps,
        )?;
        while self.positions.nrows() < self.tuning.n_max {
            let gap = self.next_gap()?;
            self.cuts.push(self.cut_record(gap));
            self.insert_one(gap, self.rescales_uniform())?;
            last = self.stage(
                surface,
                AutoNebStage::Insertion,
                false,
                false,
                self.tuning.local_force_tol,
                self.tuning.local_max_steps,
            )?;
        }
        if self.tuning.climb {
            last = self.stage(
                surface,
                AutoNebStage::Climb,
                false,
                true,
                self.band.force_tol,
                self.tuning.climb_max_steps,
            )?;
        }
        if self.tuning.full_band {
            last = self.stage(
                surface,
                AutoNebStage::FullBand,
                true,
                self.tuning.climb,
                self.band.force_tol,
                self.tuning.climb_max_steps,
            )?;
        }
        Ok(AutoNebReport {
            status: last.status,
            max_force: last.max_force,
            ci_index: self.ci_index,
            surface_rows: self.surface_rows,
            n_images: self.positions.nrows(),
            iteration: last.iteration,
        })
    }

    fn stage<S: BandSurface>(
        &mut self,
        surface: &S,
        stage: AutoNebStage,
        full: bool,
        climb: bool,
        force_tol: f64,
        max_steps: usize,
    ) -> Result<crate::band::BandReport, SaddleError> {
        let before = self.surface_rows;
        let opened_before = self.sessions_opened;
        self.trace.stage.store(stage.as_byte(), Ordering::Relaxed);
        let (report, steps) = self.relax(surface, full, climb, force_tol, max_steps)?;
        self.ensure_energies(surface)?;
        self.stages.push(AutoNebStageLog {
            stage,
            calls: self.surface_rows - before,
            ci_index: self.ci_index,
            opened_session: self.sessions_opened > opened_before,
            steps,
        });
        Ok(report)
    }

    fn rescales_uniform(&self) -> bool {
        matches!(self.carry, CarriedSpring::Uniform { .. })
    }

    fn fill_initial(&mut self) -> Result<(), SaddleError> {
        let from_two = self.positions.nrows() == 2;
        let target = (self.tuning.n_simul + 2).min(self.tuning.n_max);
        let rescale = self.rescales_uniform();
        while self.positions.nrows() < target {
            let gap = self.longest_segment();
            self.insert_one(gap, rescale && !from_two)?;
        }
        if from_two && let CarriedSpring::Uniform { base_k } = self.carry {
            let scaled = base_k * (self.tuning.n_simul as f64 + 1.0);
            self.springs = vec![scaled; self.positions.nrows() - 1];
        }
        Ok(())
    }

    fn longest_segment(&self) -> usize {
        let n = self.positions.nrows();
        let mut best = 0;
        let mut best_len = -1.0_f64;
        for j in 0..n - 1 {
            let len = segment_length(
                self.positions.row(j),
                self.positions.row(j + 1),
                self.band.cell.as_ref(),
            );
            if len > best_len {
                best_len = len;
                best = j;
            }
        }
        best
    }

    fn next_gap(&self) -> Result<usize, SaddleError> {
        let n = self.positions.nrows();
        let mut lengths = Vec::with_capacity(n - 1);
        for j in 0..n - 1 {
            lengths.push(segment_length(
                self.positions.row(j),
                self.positions.row(j + 1),
                self.band.cell.as_ref(),
            ));
        }
        let mut energies = Vec::with_capacity(n);
        for energy in &self.energies {
            let Some(energy) = energy else {
                return Err(SaddleError::Invalid(
                    "AutoNEB image energy is missing".into(),
                ));
            };
            energies.push(*energy);
        }
        let span = segment_length(
            self.positions.row(0),
            self.positions.row(n - 1),
            self.band.cell.as_ref(),
        );
        worst_segment(&lengths, &energies, span, self.tuning.space_energy_ratio)
    }

    fn cut_record(&self, index: usize) -> AutoNebCut {
        let n = self.positions.nrows();
        let mut lengths = Vec::with_capacity(n - 1);
        for j in 0..n - 1 {
            lengths.push(segment_length(
                self.positions.row(j),
                self.positions.row(j + 1),
                self.band.cell.as_ref(),
            ));
        }
        AutoNebCut {
            index,
            energies: self
                .energies
                .iter()
                .map(|energy| energy.unwrap_or(f64::NAN))
                .collect(),
            lengths,
        }
    }

    fn insert_one(&mut self, after: usize, rescale: bool) -> Result<(), SaddleError> {
        let mut image = self
            .interpolation
            .insert(self.positions.view(), &self.energies, after)?;
        let dof = self.positions.ncols();
        if image.len() != dof {
            return Err(SaddleError::Shape(
                "interpolation image length does not match the band".into(),
            ));
        }
        for (atom, _) in self
            .band
            .fixed_atoms
            .iter()
            .enumerate()
            .filter(|(_, f)| **f)
        {
            for c in 3 * atom..3 * atom + 3 {
                image[c] = self.positions[(after, c)];
            }
        }
        if !image.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("interpolation"));
        }
        self.positions = splice_rows(&self.positions, after, &[image]);
        self.energies.insert(after + 1, None);
        if rescale {
            // ASE: the cut segment of constant k becomes two segments of 2k
            // when one image is inserted, or (n_between + 1) copies of
            // k * (n_between + 1) when several are inserted at once.
            let cut = self.springs[after];
            let scaled = cut * 2.0;
            let mut next = Vec::with_capacity(self.springs.len() + 1);
            next.extend_from_slice(&self.springs[..after]);
            next.push(scaled);
            next.push(scaled);
            next.extend_from_slice(&self.springs[after + 1..]);
            self.springs = next;
        }
        self.insertions.push(after);
        self.open = None;
        Ok(())
    }

    fn eval_rows<S: BandSurface>(
        &self,
        surface: &S,
        positions: ArrayView2<f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        match &self.pool {
            Some(pool) => pool.eval(surface, positions, energies, gradients),
            None => surface.eval(positions, energies, gradients),
        }
    }

    fn ensure_energies<S: BandSurface>(&mut self, surface: &S) -> Result<(), SaddleError> {
        let missing: Vec<usize> = self
            .energies
            .iter()
            .enumerate()
            .filter(|(_, energy)| energy.is_none())
            .map(|(index, _)| index)
            .collect();
        self.eval_missing(surface, &missing)
    }

    fn ensure_endpoint_energies<S: BandSurface>(&mut self, surface: &S) -> Result<(), SaddleError> {
        let last = self.energies.len() - 1;
        let mut missing = Vec::new();
        if self.energies[0].is_none() {
            missing.push(0);
        }
        if last > 0 && self.energies[last].is_none() {
            missing.push(last);
        }
        self.eval_missing(surface, &missing)
    }

    fn eval_missing<S: BandSurface>(
        &mut self,
        surface: &S,
        missing: &[usize],
    ) -> Result<(), SaddleError> {
        if missing.is_empty() {
            return Ok(());
        }
        let dof = self.positions.ncols();
        let mut positions = Array2::zeros((missing.len(), dof));
        for (row, &index) in missing.iter().enumerate() {
            positions.row_mut(row).assign(&self.positions.row(index));
        }
        let mut energies = Array1::zeros(missing.len());
        let mut gradients = Array2::zeros((missing.len(), dof));
        self.trace.step.store(0, Ordering::Relaxed);
        if let Some(slot) = &self.trace.samples {
            let stage = AutoNebStage::from_byte(self.trace.stage.load(Ordering::Relaxed));
            let mut samples = slot.lock().unwrap_or_else(|err| err.into_inner());
            for &index in missing {
                samples.push(AutoNebSample {
                    stage,
                    step: 0,
                    image: index,
                    position: self.positions.row(index).iter().copied().collect(),
                });
            }
        }
        self.eval_rows(surface, positions.view(), &mut energies, &mut gradients)?;
        self.surface_rows += missing.len();
        for (row, &index) in missing.iter().enumerate() {
            let energy = energies[row];
            if !energy.is_finite() {
                return Err(SaddleError::NonFinite("AutoNEB energy"));
            }
            self.energies[index] = Some(energy);
        }
        Ok(())
    }

    fn ci_settings(&self) -> CiConfig {
        self.band.climbing.unwrap_or(
            CiConfig::default()
                .with_trigger_factor(0.5)
                .with_trigger_force(0.0),
        )
    }

    fn relax<S: BandSurface>(
        &mut self,
        surface: &S,
        full: bool,
        climb: bool,
        force_tol: f64,
        max_steps: usize,
    ) -> Result<(crate::band::BandReport, Vec<AutoNebStep>), SaddleError> {
        let window = if full {
            (0..self.positions.nrows()).collect::<Vec<_>>()
        } else {
            local_window(self.positions.nrows(), self.tuning.n_simul, &self.energies)
        };
        if wants_path_ends(&self.carry) {
            self.ensure_endpoint_energies(surface)?;
        }
        let Some(&last) = window.last() else {
            return Err(SaddleError::Shape("AutoNEB window is empty".into()));
        };
        let climbing = climb.then_some(self.ci_settings());
        if let Some(open) = self.open.as_mut().filter(|open| open.indices == window) {
            open.session.set_force_tol(force_tol)?;
            open.session.set_climbing(climbing);
            if let CarriedSpring::Live(kind) = &self.carry
                && let SpringKind::EnergyWeighted { ends, .. } = spring_for_window(
                    kind,
                    &self.energies,
                    self.tuning.energy_weighted_density,
                    self.positions.nrows() - 1,
                    self.initial_segments,
                )
            {
                open.session.set_energy_ends(ends);
            }
        } else {
            let dof = self.positions.ncols();
            let mut sub = Array2::zeros((window.len(), dof));
            for (row, &index) in window.iter().enumerate() {
                sub.row_mut(row).assign(&self.positions.row(index));
            }
            let start = window[0];
            let spring = match &self.carry {
                CarriedSpring::Uniform { .. } => {
                    let ks = self.springs[start..start + window.len() - 1].to_vec();
                    SpringKind::Weighted { ks }
                }
                CarriedSpring::Live(kind) => spring_for_window(
                    kind,
                    &self.energies,
                    self.tuning.energy_weighted_density,
                    self.positions.nrows() - 1,
                    self.initial_segments,
                ),
            };
            let band = self
                .band
                .clone()
                .with_force_tol(force_tol)
                .with_climbing(climbing)
                .with_autoneb(None)
                .with_min_mode(None)
                .with_zoom(None)
                .with_saddle_check(None)
                .with_spring(spring);
            let mut session = BandSession::new(band, sub)?;
            // The fit runs inside `BandSession::new` and can move the
            // right endpoint. An energy stored for the unfitted image
            // does not belong to that fitted geometry, so it is not
            // seeded: the first evaluation then covers the whole window.
            let endpoint_energy_still_applies = !self.band.remove_rotation_and_translation || {
                let fitted = session.positions();
                let row = fitted.nrows() - 1;
                let tol = crate::band::rigid::fit_abs_tol(fitted);
                fitted
                    .row(row)
                    .iter()
                    .zip(self.positions.row(last).iter())
                    .all(|(fitted, stored)| (*fitted - *stored).abs() <= tol)
            };
            if endpoint_energy_still_applies
                && let (Some(left), Some(right)) = (self.energies[window[0]], self.energies[last])
            {
                session.seed_endpoint_energies([left, right])?;
            }
            self.sessions_opened += 1;
            self.open = Some(OpenWindow {
                indices: window.clone(),
                session,
            });
        }

        let pool = self.pool.as_ref();
        let trace = Arc::clone(&self.trace);
        let ranked = RankedEval {
            surface,
            pool,
            trace: &trace,
            window: &window,
        };
        let (report, rows, relaxed, evaluation, steps) = {
            let Some(open) = self.open.as_mut() else {
                return Err(SaddleError::Invalid("AutoNEB open window missing".into()));
            };
            let mut taken = 0usize;
            let mut steps = Vec::new();
            trace.step.store(1, Ordering::Relaxed);
            let mut report = open.session.step(&ranked)?;
            let mut rows = report.surface_rows;
            taken += 1;
            steps.push(AutoNebStep {
                iteration: report.iteration,
                ci_index: report.ci_index.map(|local| window[local]),
                max_force: report.max_force,
            });
            while report.status == BandStatus::Running && taken < max_steps {
                trace.step.store((taken as u32) + 1, Ordering::Relaxed);
                report = open.session.step(&ranked)?;
                rows += report.surface_rows;
                taken += 1;
                steps.push(AutoNebStep {
                    iteration: report.iteration,
                    ci_index: report.ci_index.map(|local| window[local]),
                    max_force: report.max_force,
                });
            }
            // A kept window's session counts the steps of every stage it
            // served. The stage reports only its own.
            report.iteration = taken;
            let relaxed = open.session.positions().to_owned();
            let evaluation = open.session.evaluation();
            (report, rows, relaxed, evaluation, steps)
        };
        self.surface_rows += rows;
        if !relaxed.iter().all(|value| value.is_finite()) {
            return Err(SaddleError::NonFinite("AutoNEB positions"));
        }
        // Image 0 is the frame anchor: the fit does not move it. Without
        // the rigid fit the right endpoint stays pinned. With the fit,
        // the session has placed that endpoint on its neighbour, and the
        // fitted window is the path that was optimized, so the right
        // endpoint is stored with the interiors.
        let store_fitted_end = self.band.remove_rotation_and_translation;
        for (row, &index) in window.iter().enumerate() {
            if row == 0 || (row + 1 == window.len() && !store_fitted_end) {
                continue;
            }
            self.positions.row_mut(index).assign(&relaxed.row(row));
        }
        if let Some(eval) = evaluation {
            for (row, &index) in window.iter().enumerate() {
                let energy = eval.energies[row];
                if !energy.is_finite() {
                    return Err(SaddleError::NonFinite("AutoNEB energy"));
                }
                self.energies[index] = Some(energy);
            }
        } else {
            // No evaluation of this window. Drop the free images so the
            // next pass does not repeat a known energy. A fitted right
            // endpoint may have moved, so its stored energy is dropped
            // as well and filled from the geometry that was written.
            for &index in window.iter().skip(1).take(window.len().saturating_sub(2)) {
                self.energies[index] = None;
            }
            if store_fitted_end {
                self.energies[last] = None;
            }
        }
        self.ci_index = climb
            .then_some(report.ci_index)
            .flatten()
            .map(|local| window[local]);
        Ok((report, steps))
    }
}

fn check_initial(initial: &Array2<f64>, n_max: usize) -> Result<(), SaddleError> {
    let (n, dof) = initial.dim();
    if n < 2 || dof == 0 || !dof.is_multiple_of(3) {
        return Err(SaddleError::Shape(format!(
            "AutoNEB needs at least 2 images of 3N dof; got {n} x {dof}"
        )));
    }
    if n > n_max {
        return Err(SaddleError::Invalid(format!(
            "AutoNEB initial band has {n} images and n_max is {n_max}"
        )));
    }
    if !initial.iter().all(|value| value.is_finite()) {
        return Err(SaddleError::NonFinite("AutoNEB positions"));
    }
    Ok(())
}

fn segment_length(left: ArrayView1<f64>, right: ArrayView1<f64>, cell: Option<&Cell>) -> f64 {
    let mut step = &right - &left;
    if let Some(cell) = cell {
        cell.minimum_image(&mut step);
    }
    step.dot(&step).sqrt()
}

fn splice_rows(positions: &Array2<f64>, after: usize, rows: &[Array1<f64>]) -> Array2<f64> {
    let n = positions.nrows();
    let dof = positions.ncols();
    let mut out = Array2::zeros((n + rows.len(), dof));
    for i in 0..=after {
        out.row_mut(i).assign(&positions.row(i));
    }
    for (k, row) in rows.iter().enumerate() {
        out.row_mut(after + 1 + k).assign(row);
    }
    for i in (after + 1)..n {
        out.row_mut(i + rows.len()).assign(&positions.row(i));
    }
    out
}

/// Image indices of one band evaluation.
///
/// A fresh window is the whole band. Once the endpoint energies are
/// known, the session sends the interior only. Any other row count is
/// a shape error: the indices are not inferred from a nearby window.
pub(crate) fn batch_images(window: &[usize], nrows: usize) -> Result<Vec<usize>, SaddleError> {
    if nrows == window.len() {
        return Ok(window.to_vec());
    }
    if window.len() >= 2 && nrows == window.len() - 2 {
        return Ok(window[1..window.len() - 1].to_vec());
    }
    Err(SaddleError::Shape(format!(
        "ranked evaluation expected {} or {} rows for a window of {} images; got {nrows}",
        window.len(),
        window.len().saturating_sub(2),
        window.len()
    )))
}

/// ASE `which_images_to_run_on`.
///
/// `nneb` starts at `h - 1 - n_simul / 2`, where `h` is the
/// highest-energy image, endpoints included. Ties keep the lower
/// index. The four clamps are `max(nneb, 0)`,
/// `min(nneb, n - n_simul - 2)`, `min(nneb, first_missing - 1)`, and
/// `max(nneb + n_simul, last_missing) - n_simul`. `first_missing` and
/// `last_missing` look only at interior images. The ends then walk
/// outward until both hold an energy.
pub(crate) fn local_window(
    n_images: usize,
    n_simul: usize,
    energies: &[Option<f64>],
) -> Vec<usize> {
    if n_images == 0 || n_simul == 0 {
        return Vec::new();
    }
    let mut highest = 0usize;
    let mut best = f64::NEG_INFINITY;
    let mut any = false;
    for (index, energy) in energies.iter().enumerate().take(n_images) {
        if let Some(energy) = energy
            && (!any || *energy > best)
        {
            best = *energy;
            highest = index;
            any = true;
        }
    }
    let mut first_missing = n_images;
    let mut last_missing = 0isize;
    if n_images >= 2 {
        for index in 1..n_images - 1 {
            if energies.get(index).and_then(|energy| *energy).is_none() {
                first_missing = first_missing.min(index);
                last_missing = last_missing.max(index as isize);
            }
        }
    }
    let mut nneb = highest as isize - 1 - (n_simul as isize) / 2;
    nneb = nneb.max(0);
    nneb = nneb.min(n_images as isize - n_simul as isize - 2);
    nneb = nneb.min(first_missing as isize - 1);
    nneb = (nneb + n_simul as isize).max(last_missing) - n_simul as isize;
    let width = n_simul as isize + 2;
    let mut start = nneb;
    let mut end = nneb + width - 1;
    let known = |index: isize| -> bool {
        index >= 0
            && (index as usize) < n_images
            && energies
                .get(index as usize)
                .and_then(|energy| *energy)
                .is_some()
    };
    while start > 0 && !known(start) {
        start -= 1;
    }
    while end + 1 < n_images as isize && !known(end) {
        end += 1;
    }
    if start < 0 {
        start = 0;
    }
    if end >= n_images as isize {
        end = n_images as isize - 1;
    }
    if end < start {
        return (0..n_images).collect();
    }
    (start as usize..=end as usize).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn linear_midpoint_uses_the_minimum_image() {
        let cell = Cell([[10.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]]);
        let chain = array![[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]];
        let image = LinearInterpolation::new(Some(cell))
            .insert(chain.view(), &[None, None], 0)
            .unwrap();
        assert_abs_diff_eq!(image[0], -0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(image[1], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn energy_gap_wins_when_the_ratio_says_so() {
        let lengths = [1.0, 1.0, 1.0, 1.0];
        let energies = [0.0, 0.0, 10.0, 0.0, 0.0];
        // f_R / g_R is 0.5, so a threshold of 0.5 takes the energy gap
        // and a threshold of 0 takes the first equal-length segment.
        assert_eq!(worst_segment(&lengths, &energies, 4.0, 0.5).unwrap(), 1);
        assert_eq!(worst_segment(&lengths, &energies, 4.0, 0.0).unwrap(), 0);
    }

    #[test]
    fn longest_segment_wins_when_geometry_is_worse() {
        let lengths = [1.0, 1.0, 1.0, 10.0];
        let energies = [0.0, 0.0, 10.0, 0.0, 0.0];
        assert_eq!(worst_segment(&lengths, &energies, 4.0, 0.5).unwrap(), 3);
    }

    #[test]
    fn flat_energies_fall_back_to_the_longest_segment() {
        let lengths = [1.0, 3.0, 2.0];
        let energies = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(worst_segment(&lengths, &energies, 4.0, 0.5).unwrap(), 1);
    }

    fn band_with(tuning: AutoNebTuning) -> BandConfig {
        BandConfig::default().with_autoneb(tuning)
    }

    #[test]
    fn construction_fills_the_first_window_on_the_longest_segment() {
        let config = band_with(AutoNebTuning::default().with_n_simul(1).with_n_max(4));
        let initial = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let search = AutoNeb::new(config, initial).unwrap();
        assert_eq!(search.positions().nrows(), 3);
        assert_abs_diff_eq!(search.positions()[(1, 0)], 1.0, epsilon = 1e-12);
        assert!(search.energies().iter().all(Option::is_none));
    }

    #[test]
    fn weighted_springs_and_a_short_budget_are_refused() {
        let config = BandConfig::default().with_spring(SpringKind::Weighted { ks: vec![1.0, 1.0] });
        let initial = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let Err(SaddleError::Invalid(message)) = AutoNeb::new(config, initial.clone()) else {
            panic!("weighted spring");
        };
        assert!(message.contains("host-supplied"), "{message}");
        let config = band_with(AutoNebTuning::default().with_n_simul(3).with_n_max(4));
        assert!(matches!(
            AutoNeb::new(config, initial.clone()),
            Err(SaddleError::Invalid(_))
        ));
        let stored = BandConfig::default().with_spring(SpringKind::OnsagerMachlup {
            k: 1.0,
            l_vecs: vec![array![0.0, 0.0, 0.0]; 2],
        });
        let Err(stored_error) = AutoNeb::new(stored, initial.clone()) else {
            panic!("stored Onsager-Machlup spring");
        };
        let message = stored_error.to_string();
        assert!(message.contains("displacements"), "{message}");
        let bad = BandConfig::default().with_spring(SpringKind::EnergyWeighted {
            k_min: 4.0,
            k_max: 1.0,
            reference: crate::spring::EnergyReference::HigherEndpoint,
            ends: EnergyEnds::Window,
        });
        let Err(bad_error) = AutoNeb::new(bad, initial) else {
            panic!("inverted energy-weighted bounds");
        };
        let message = bad_error.to_string();
        assert!(message.contains("k_min"), "{message}");
    }

    struct Well;

    impl BandSurface for Well {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            for (i, row) in positions.outer_iter().enumerate() {
                let (x, y, z) = (row[0], row[1], row[2]);
                energies[i] = (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z;
                gradients[(i, 0)] = 4.0 * x * (x * x - 1.0);
                gradients[(i, 1)] = 4.0 * y;
                gradients[(i, 2)] = 4.0 * z;
            }
            Ok(())
        }
    }

    fn one_step(spring: SpringKind, positions: Array2<f64>) -> Array2<f64> {
        let config = BandConfig::default()
            .with_spring(spring)
            .with_force_tol(0.1)
            .with_max_move(0.05)
            .with_climbing(None)
            .with_min_mode(None)
            .with_saddle_check(None);
        let mut session = crate::band::BandSession::new(config, positions).unwrap();
        session.step(&Well).unwrap();
        session.positions().to_owned()
    }

    #[test]
    fn the_first_energy_weighted_step_matches_the_band_rule() {
        use crate::spring::EnergyReference;
        let spring = SpringKind::EnergyWeighted {
            k_min: 0.5,
            k_max: 8.0,
            reference: EnergyReference::LowerEndpoint,
            ends: EnergyEnds::Window,
        };
        let ends = array![[-1.0, 0.0, 0.0], [0.2, 0.0, 0.0]];
        let mut search = {
            let tuning = AutoNebTuning::default()
                .with_n_simul(3)
                .with_n_max(5)
                .with_local_force_tol(0.1)
                .with_local_max_steps(1)
                .with_climb(false);
            let config = BandConfig::default()
                .with_spring(spring.clone())
                .with_max_move(0.05)
                .with_autoneb(tuning);
            AutoNeb::new(config, ends).unwrap()
        };
        assert!(search.springs().is_empty());
        let filled = search.positions().to_owned();
        assert_eq!(filled.nrows(), 5);
        search.run(&Well).unwrap();
        let band = one_step(spring, filled.clone());
        assert_eq!(search.positions(), band);
        let scaled = one_step(SpringKind::Uniform { k: 20.0 }, filled.clone());
        assert_ne!(search.positions(), scaled);
        let higher = one_step(
            SpringKind::EnergyWeighted {
                k_min: 0.5,
                k_max: 8.0,
                reference: EnergyReference::HigherEndpoint,
                ends: EnergyEnds::Window,
            },
            filled,
        );
        assert_ne!(search.positions(), higher);
    }

    #[test]
    fn an_insertion_keeps_the_energy_weighted_rule() {
        use crate::spring::EnergyReference;
        let spring = SpringKind::EnergyWeighted {
            k_min: 0.5,
            k_max: 8.0,
            reference: EnergyReference::HigherEndpoint,
            ends: EnergyEnds::Window,
        };
        let tuning = AutoNebTuning::default()
            .with_n_simul(1)
            .with_n_max(4)
            .with_local_max_steps(1)
            .with_climb(false);
        let config = BandConfig::default()
            .with_spring(spring)
            .with_max_move(0.05)
            .with_autoneb(tuning);
        let mut search = AutoNeb::new(config, array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        assert!(search.springs().is_empty());
        search.run(&Well).unwrap();
        assert_eq!(search.positions().nrows(), 4);
        assert!(search.insertions().len() > 1);
        assert!(search.springs().is_empty());
        match search.window_spring() {
            Some(SpringKind::EnergyWeighted {
                k_min,
                k_max,
                reference,
                ends,
            }) => {
                assert_eq!(*k_min, 0.5);
                assert_eq!(*k_max, 8.0);
                assert_eq!(*reference, EnergyReference::HigherEndpoint);
                assert_eq!(*ends, EnergyEnds::Window);
            }
            other => panic!("window spring {other:?}"),
        }
    }

    fn energy_weighted_bounds(density: EnergyWeightedDensity, n_max: usize) -> (f64, f64) {
        energy_weighted_from(density, n_max, array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    }

    fn energy_weighted_from(
        density: EnergyWeightedDensity,
        n_max: usize,
        initial: ndarray::Array2<f64>,
    ) -> (f64, f64) {
        use crate::spring::EnergyReference;
        let spring = SpringKind::EnergyWeighted {
            k_min: 0.5,
            k_max: 8.0,
            reference: EnergyReference::HigherEndpoint,
            ends: EnergyEnds::Window,
        };
        let tuning = AutoNebTuning::default()
            .with_n_simul(1)
            .with_n_max(n_max)
            .with_local_max_steps(1)
            .with_climb(false)
            .with_energy_weighted_density(density);
        let config = BandConfig::default()
            .with_spring(spring)
            .with_max_move(0.05)
            .with_autoneb(tuning);
        let mut search = AutoNeb::new(config, initial).unwrap();
        search.run(&Well).unwrap();
        match search.window_spring() {
            Some(SpringKind::EnergyWeighted { k_min, k_max, .. }) => (*k_min, *k_max),
            other => panic!("window spring {other:?}"),
        }
    }

    #[test]
    fn segment_count_density_changes_k_after_an_insertion() {
        let fixed_filled = energy_weighted_bounds(EnergyWeightedDensity::Fixed, 3);
        let fixed_grown = energy_weighted_bounds(EnergyWeightedDensity::Fixed, 4);
        assert_eq!(fixed_filled, (0.5, 8.0));
        assert_eq!(fixed_grown, fixed_filled);
        let scaled_filled = energy_weighted_bounds(EnergyWeightedDensity::SegmentCount, 3);
        let scaled_grown = energy_weighted_bounds(EnergyWeightedDensity::SegmentCount, 4);
        assert_eq!(scaled_filled, (1.0, 16.0));
        assert_eq!(scaled_grown, (1.5, 24.0));
        assert_ne!(scaled_filled, scaled_grown);
        // Four images are three segments, so n_0 is 3. Staying at four
        // images keeps the host interval. One more image is four segments.
        let four = ndarray::Array2::from_shape_fn((4, 3), |(i, c)| {
            if c == 0 {
                -1.0 + 2.0 * (i as f64) / 3.0
            } else {
                0.0
            }
        });
        assert_eq!(
            energy_weighted_from(EnergyWeightedDensity::SegmentCount, 4, four.clone()),
            (0.5, 8.0)
        );
        let grown_from_four = energy_weighted_from(EnergyWeightedDensity::SegmentCount, 5, four);
        assert_abs_diff_eq!(grown_from_four.0, 0.5 * 4.0 / 3.0, epsilon = 1e-12);
        assert_abs_diff_eq!(grown_from_four.1, 8.0 * 4.0 / 3.0, epsilon = 1e-12);
        let k = 5.0;
        let n_simul = 3usize;
        let tuning = AutoNebTuning::default()
            .with_n_simul(n_simul)
            .with_n_max(n_simul + 2)
            .with_local_max_steps(1)
            .with_climb(false)
            .with_energy_weighted_density(EnergyWeightedDensity::SegmentCount);
        let config = BandConfig::default()
            .with_spring(SpringKind::Uniform { k })
            .with_max_move(0.05)
            .with_autoneb(tuning);
        let mut uniform = AutoNeb::new(config, array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        uniform.run(&Well).unwrap();
        let expect = k * (n_simul as f64 + 1.0);
        assert!(
            uniform.springs().iter().all(|spring| *spring == expect),
            "{:?}",
            uniform.springs()
        );
    }

    #[test]
    fn segment_count_and_path_ends_stay_on_the_full_band() {
        use crate::spring::EnergyReference;
        let spring = SpringKind::EnergyWeighted {
            k_min: 0.5,
            k_max: 8.0,
            reference: EnergyReference::HigherEndpoint,
            ends: EnergyEnds::path(),
        };
        let tuning = AutoNebTuning::default()
            .with_n_simul(1)
            .with_n_max(4)
            .with_local_max_steps(1)
            .with_climb(false)
            .with_full_band(true)
            .with_energy_weighted_density(EnergyWeightedDensity::SegmentCount);
        let config = BandConfig::default()
            .with_spring(spring)
            .with_max_move(0.05)
            .with_autoneb(tuning);
        let mut search = AutoNeb::new(config, array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        search.run(&Well).unwrap();
        match search.window_spring() {
            Some(SpringKind::EnergyWeighted {
                k_min,
                k_max,
                ends:
                    EnergyEnds::Path {
                        reactant: Some(reactant),
                        product: Some(product),
                    },
                ..
            }) => {
                assert_abs_diff_eq!(*k_min, 1.5, epsilon = 1e-12);
                assert_abs_diff_eq!(*k_max, 24.0, epsilon = 1e-12);
                assert!(reactant.is_finite() && product.is_finite());
            }
            other => panic!("window spring {other:?}"),
        }
    }

    struct Tilt;

    impl BandSurface for Tilt {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            for (i, row) in positions.outer_iter().enumerate() {
                let (x, y, z) = (row[0], row[1], row[2]);
                energies[i] = (x * x - 1.0).powi(2) + 0.35 * x + 2.0 * y * y + 2.0 * z * z;
                gradients[(i, 0)] = 4.0 * x * (x * x - 1.0) + 0.35;
                gradients[(i, 1)] = 4.0 * y;
                gradients[(i, 2)] = 4.0 * z;
            }
            Ok(())
        }
    }

    #[test]
    fn path_ends_differ_from_the_window_on_an_asymmetric_chain() {
        use crate::spring::{EnergyReference, energy_weighted_constants_from_ends};
        let spring = SpringKind::EnergyWeighted {
            k_min: 0.5,
            k_max: 8.0,
            reference: EnergyReference::HigherEndpoint,
            ends: EnergyEnds::path(),
        };
        let tuning = AutoNebTuning::default()
            .with_n_simul(3)
            .with_n_max(7)
            .with_local_max_steps(1)
            .with_climb(false);
        let config = BandConfig::default()
            .with_spring(spring)
            .with_max_move(0.05)
            .with_autoneb(tuning);
        let mut search = AutoNeb::new(config, array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        search.run(&Tilt).unwrap();
        let chain: Vec<f64> = search
            .energies()
            .iter()
            .map(|energy| energy.unwrap())
            .collect();
        assert!(chain.len() > 3, "chain {chain:?}");
        let window = local_window(chain.len(), 3, search.energies());
        assert!(
            window.len() < chain.len(),
            "window {window:?} is the whole chain"
        );
        let SpringKind::EnergyWeighted {
            k_min,
            k_max,
            reference,
            ends:
                EnergyEnds::Path {
                    reactant: Some(reactant),
                    product: Some(product),
                },
        } = search.window_spring().cloned().expect("window spring")
        else {
            panic!("path ends were not copied onto the window");
        };
        assert_eq!(reactant, chain[0]);
        assert_eq!(product, chain[chain.len() - 1]);
        let window_energies = Array1::from_iter(window.iter().map(|&index| chain[index]));
        let local = energy_weighted_constants_from_ends(
            window_energies.view(),
            k_min,
            k_max,
            reference,
            EnergyEnds::Window,
        );
        let global = energy_weighted_constants_from_ends(
            window_energies.view(),
            k_min,
            k_max,
            reference,
            EnergyEnds::at_path(reactant, product),
        );
        assert_ne!(local, global);
    }

    #[test]
    fn live_onsager_machlup_matches_the_band_on_the_first_step() {
        let spring = SpringKind::OnsagerMachlupLive { k: 2.0 };
        let ends = array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let tuning = AutoNebTuning::default()
            .with_n_simul(3)
            .with_n_max(5)
            .with_local_force_tol(0.1)
            .with_local_max_steps(1)
            .with_climb(false);
        let config = BandConfig::default()
            .with_spring(spring.clone())
            .with_max_move(0.05)
            .with_autoneb(tuning);
        let mut search = AutoNeb::new(config, ends).unwrap();
        let filled = search.positions().to_owned();
        search.run(&Well).unwrap();
        assert_eq!(search.positions(), one_step(spring, filled));
        match search.window_spring() {
            Some(SpringKind::OnsagerMachlupLive { k }) => assert_eq!(*k, 2.0),
            other => panic!("window spring {other:?}"),
        }
    }

    #[test]
    fn the_window_keeps_the_peak_and_a_new_image_free() {
        let energies = vec![
            Some(0.0),
            Some(0.2),
            Some(0.4),
            Some(1.0),
            Some(0.5),
            Some(0.1),
            Some(0.0),
        ];
        let window = local_window(7, 3, &energies);
        assert_eq!(window, vec![1, 2, 3, 4, 5]);

        let mut missing = energies;
        missing[5] = None;
        assert_eq!(local_window(7, 3, &missing), vec![2, 3, 4, 5, 6]);
    }

    #[test]
    fn ties_keep_the_lower_index_including_signed_zero() {
        assert_eq!(
            worst_segment(&[1.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 0.0], 3.0, 0.0).unwrap(),
            0
        );
        assert_eq!(
            worst_segment(&[1.0, 1.0], &[0.0, 1.0, 0.0], 2.0, 2.0).unwrap(),
            0
        );
        assert_eq!(
            worst_segment(&[0.0, -0.0], &[1.0, 2.0, 1.0], 1.0, 0.0).unwrap(),
            0
        );
    }

    #[test]
    fn fill_scales_like_ase_and_an_insertion_doubles_the_cut() {
        let config = band_with(
            AutoNebTuning::default()
                .with_n_simul(3)
                .with_n_max(6)
                .with_local_max_steps(1)
                .with_climb_max_steps(1)
                .with_climb(false),
        );
        let mut search = AutoNeb::new(config, array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        assert_eq!(search.springs(), &[20.0, 20.0, 20.0, 20.0]);
        search.run(&Flat).unwrap();
        assert_eq!(search.springs(), &[40.0, 40.0, 20.0, 20.0, 20.0]);
    }

    struct Flat;

    impl BandSurface for Flat {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            let _ = positions;
            energies.fill(0.0);
            gradients.fill(0.0);
            Ok(())
        }
    }

    #[test]
    fn a_second_run_is_refused_and_the_ends_stay_put() {
        let config = band_with(
            AutoNebTuning::default()
                .with_n_simul(1)
                .with_n_max(4)
                .with_local_max_steps(5)
                .with_climb_max_steps(80),
        );
        let initial = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut search = AutoNeb::new(config, initial).unwrap();
        let report = search.run(&Flat).unwrap();
        assert_eq!(report.n_images, 4);
        assert_eq!(report.status, BandStatus::Converged);
        assert_eq!(search.positions()[(0, 0)], 0.0);
        assert_eq!(search.positions()[(3, 0)], 1.0);
        assert!(report.surface_rows > 0);
        assert!(search.samples().is_empty());
        assert!(matches!(search.run(&Flat), Err(SaddleError::Invalid(_))));
    }

    #[test]
    fn a_partial_batch_is_a_shape_error() {
        let trace = Trace {
            samples: None,
            stage: AtomicU8::new(0),
            step: AtomicU32::new(0),
        };
        let window = vec![0, 1, 2, 3, 4];
        let ranked = RankedEval {
            surface: &Flat,
            pool: None,
            trace: &trace,
            window: &window,
        };
        let positions = Array2::zeros((4, 3));
        let mut energies = Array1::zeros(4);
        let mut gradients = Array2::zeros((4, 3));
        let err = ranked
            .eval(positions.view(), &mut energies, &mut gradients)
            .unwrap_err();
        assert!(matches!(err, SaddleError::Shape(_)));
        assert_eq!(batch_images(&window, 5).unwrap(), vec![0, 1, 2, 3, 4]);
        assert_eq!(batch_images(&window, 3).unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn image_blocks_partition_the_band() {
        assert_eq!(image_block(7, 0, 2), 0..4);
        assert_eq!(image_block(7, 1, 2), 4..7);
        assert_eq!(image_block(7, 0, 4), 0..2);
        assert_eq!(image_block(7, 1, 4), 2..4);
        assert_eq!(image_block(7, 2, 4), 4..6);
        assert_eq!(image_block(7, 3, 4), 6..7);
        assert_eq!(image_block(7, 4, 4), 0..0);
        assert_eq!(image_block(0, 0, 2), 0..0);
        assert_eq!(image_block(4, 0, 0), 0..0);
        for n in 1..12 {
            for ranks in 1..=n {
                let mut hits = vec![0_u8; n];
                for rank in 0..ranks {
                    for index in image_block(n, rank, ranks) {
                        hits[index] += 1;
                    }
                }
                assert!(
                    hits.iter().all(|&hit| hit == 1),
                    "n={n} ranks={ranks} {hits:?}"
                );
            }
        }
    }

    struct Quadratic;

    impl BandSurface for Quadratic {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            for (i, row) in positions.outer_iter().enumerate() {
                let mut energy = 0.0;
                for (k, &x) in row.iter().enumerate() {
                    energy += x * x;
                    gradients[(i, k)] = 2.0 * x;
                }
                energies[i] = energy;
            }
            Ok(())
        }
    }

    fn same_bits(left: &Array1<f64>, right: &Array1<f64>) -> bool {
        left.iter()
            .zip(right.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[test]
    fn parallel_eval_matches_one_thread_bit_for_bit() {
        let positions = array![
            [-1.5, 0.25, 0.0],
            [0.5, -0.5, 1.0],
            [1.25, 0.0, -0.25],
            [-0.75, 0.5, 0.5],
            [0.0, 1.0, -1.0],
        ];
        let n = positions.nrows();
        let dof = positions.ncols();
        let mut serial_e = Array1::zeros(n);
        let mut serial_g = Array2::zeros((n, dof));
        eval_images(
            &Quadratic,
            positions.view(),
            &mut serial_e,
            &mut serial_g,
            1,
        )
        .unwrap();
        for threads in [2, 3, n] {
            let mut energies = Array1::from_elem(n, f64::NAN);
            let mut gradients = Array2::from_elem((n, dof), f64::NAN);
            eval_images(
                &Quadratic,
                positions.view(),
                &mut energies,
                &mut gradients,
                threads,
            )
            .unwrap();
            assert!(same_bits(&serial_e, &energies), "threads={threads}");
            assert!(
                serial_g
                    .iter()
                    .zip(gradients.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "threads={threads}"
            );
        }
        let err = eval_images(
            &Quadratic,
            positions.view(),
            &mut serial_e,
            &mut serial_g,
            0,
        );
        assert!(matches!(err, Err(SaddleError::Invalid(_))));
        let mut short = Array1::zeros(n - 1);
        let err = eval_images(&Quadratic, positions.view(), &mut short, &mut serial_g, 1);
        assert!(matches!(err, Err(SaddleError::Shape(_))));
        let empty = Array2::<f64>::zeros((0, 3));
        let mut empty_e = Array1::zeros(0);
        let mut empty_g = Array2::zeros((0, 3));
        eval_images(&Quadratic, empty.view(), &mut empty_e, &mut empty_g, 4).unwrap();
    }

    #[test]
    fn zero_image_threads_are_refused() {
        let config = band_with(AutoNebTuning::default().with_threads(0));
        let initial = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!(matches!(
            AutoNeb::new(config, initial),
            Err(SaddleError::Invalid(_))
        ));
    }

    #[test]
    fn three_midpoints_of_a_unit_segment_are_equally_spaced() {
        let config = band_with(AutoNebTuning::default().with_n_simul(3).with_n_max(5));
        let search = AutoNeb::new(config, array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        for (index, want) in [0.0, 0.25, 0.5, 0.75, 1.0].into_iter().enumerate() {
            assert_abs_diff_eq!(search.positions()[(index, 0)], want, epsilon = 1e-12);
        }
    }

    #[test]
    fn two_repeated_midpoints_are_not_equal_thirds() {
        let config = band_with(AutoNebTuning::default().with_n_simul(2).with_n_max(4));
        let search = AutoNeb::new(config, array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).unwrap();
        assert_abs_diff_eq!(search.positions()[(1, 0)], 0.25, epsilon = 1e-12);
        assert_abs_diff_eq!(search.positions()[(2, 0)], 0.5, epsilon = 1e-12);
    }

    #[test]
    fn an_unchanged_window_keeps_one_session() {
        let config = band_with(
            AutoNebTuning::default()
                .with_n_simul(1)
                .with_n_max(3)
                .with_local_max_steps(2)
                .with_climb_max_steps(40),
        );
        let initial = array![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut search = AutoNeb::new(config, initial).unwrap();
        let report = search.run(&Flat).unwrap();
        assert_eq!(report.status, BandStatus::Converged);
        assert_eq!(search.sessions_opened, 1);
    }

    #[test]
    fn a_kept_window_reports_the_steps_of_its_last_stage() {
        let config = band_with(
            AutoNebTuning::default()
                .with_n_simul(1)
                .with_n_max(3)
                .with_local_max_steps(2)
                .with_climb_max_steps(1),
        );
        let initial = array![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut search = AutoNeb::new(config, initial).unwrap();
        let report = search.run(&Flat).unwrap();
        assert_eq!(search.sessions_opened, 1);
        let stages = search.stages();
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[1].stage, AutoNebStage::Climb);
        assert!(!stages[1].opened_session);
        assert_eq!(stages[1].steps.len(), 1);
        assert_eq!(report.iteration, 1, "{report:?}");
    }

    struct DelayLeft {
        finished: std::sync::Mutex<Vec<f64>>,
    }

    impl BandSurface for DelayLeft {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            let tag = positions[(0, 0)];
            if tag < 0.0 {
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            for (i, row) in positions.outer_iter().enumerate() {
                let mut energy = 0.0;
                for (k, &x) in row.iter().enumerate() {
                    energy += x * x;
                    gradients[(i, k)] = 2.0 * x;
                }
                energies[i] = energy;
            }
            self.finished.lock().unwrap().push(tag);
            Ok(())
        }
    }

    #[test]
    fn a_late_block_does_not_change_the_insertion_index() {
        let positions = array![
            [-2.0, 0.0, 0.0],
            [-0.5, 0.1, 0.0],
            [0.4, -0.2, 0.0],
            [1.5, 0.3, 0.0],
        ];
        let n = positions.nrows();
        let dof = positions.ncols();
        let mut serial_e = Array1::zeros(n);
        let mut serial_g = Array2::zeros((n, dof));
        eval_images(
            &DelayLeft {
                finished: std::sync::Mutex::new(Vec::new()),
            },
            positions.view(),
            &mut serial_e,
            &mut serial_g,
            1,
        )
        .unwrap();
        let delayed = DelayLeft {
            finished: std::sync::Mutex::new(Vec::new()),
        };
        let mut parallel_e = Array1::from_elem(n, f64::NAN);
        let mut parallel_g = Array2::from_elem((n, dof), f64::NAN);
        eval_images(
            &delayed,
            positions.view(),
            &mut parallel_e,
            &mut parallel_g,
            2,
        )
        .unwrap();
        assert!(same_bits(&serial_e, &parallel_e));
        assert!(
            serial_g
                .iter()
                .zip(parallel_g.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let right = image_block(n, 1, 2);
        let left = image_block(n, 0, 2);
        assert_eq!(
            *delayed.finished.lock().unwrap(),
            vec![positions[(right.start, 0)], positions[(left.start, 0)]]
        );
        let mut lengths = Vec::with_capacity(n - 1);
        for j in 0..n - 1 {
            let step = &positions.row(j + 1) - &positions.row(j);
            lengths.push(step.dot(&step).sqrt());
        }
        let span_step = &positions.row(n - 1) - &positions.row(0);
        let span = span_step.dot(&span_step).sqrt();
        let serial: Vec<f64> = serial_e.iter().copied().collect();
        let parallel: Vec<f64> = parallel_e.iter().copied().collect();
        assert_eq!(
            worst_segment(&lengths, &serial, span, 0.5).unwrap(),
            worst_segment(&lengths, &parallel, span, 0.5).unwrap()
        );
    }

    struct HeavyPoly {
        passes: usize,
        blocks: std::sync::Mutex<Vec<std::time::Duration>>,
    }

    impl BandSurface for HeavyPoly {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            let started = std::time::Instant::now();
            for (i, row) in positions.outer_iter().enumerate() {
                let mut energy = 0.0;
                for (k, &x) in row.iter().enumerate() {
                    let mut acc = 0.0;
                    let mut deriv = 0.0;
                    for pass in 0..self.passes {
                        let z = x + (pass as f64) * 1e-4;
                        acc += z.sin();
                        deriv += z.cos();
                    }
                    energy += acc;
                    gradients[(i, k)] = deriv;
                }
                energies[i] = energy;
            }
            self.blocks.lock().unwrap().push(started.elapsed());
            Ok(())
        }
    }

    fn median_range(
        samples: &mut [std::time::Duration],
    ) -> (
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
    ) {
        assert!(samples.len() >= 5);
        samples.sort();
        let mid = samples.len() / 2;
        (samples[mid], samples[0], *samples.last().unwrap())
    }

    fn batch_histogram(batches: &[usize]) -> String {
        let mut counts = std::collections::BTreeMap::<usize, usize>::new();
        for rows in batches {
            *counts.entry(*rows).or_insert(0) += 1;
        }
        counts
            .iter()
            .map(|(rows, count)| format!("{rows}x{count}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[derive(Clone, Copy)]
    enum Pot {
        Well,
        Muller,
    }

    impl BandSurface for Pot {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            match self {
                Self::Well => {
                    for (i, row) in positions.outer_iter().enumerate() {
                        let (x, y, z) = (row[0], row[1], row[2]);
                        energies[i] = (x * x - 1.0).powi(2) + 2.0 * y * y + 2.0 * z * z;
                        gradients[(i, 0)] = 4.0 * x * (x * x - 1.0);
                        gradients[(i, 1)] = 4.0 * y;
                        gradients[(i, 2)] = 4.0 * z;
                    }
                }
                Self::Muller => {
                    const A: [f64; 4] = [-200.0, -100.0, -170.0, 15.0];
                    const AA: [f64; 4] = [-1.0, -1.0, -6.5, 0.7];
                    const B: [f64; 4] = [0.0, 0.0, 11.0, 0.6];
                    const C: [f64; 4] = [-10.0, -10.0, -6.5, 0.7];
                    const X0: [f64; 4] = [1.0, 0.0, -0.5, -1.0];
                    const Y0: [f64; 4] = [0.0, 0.5, 1.5, 1.0];
                    for (i, row) in positions.outer_iter().enumerate() {
                        let (x, y) = (row[0], row[1]);
                        let mut energy = 0.0;
                        let mut gx = 0.0;
                        let mut gy = 0.0;
                        for term in 0..4 {
                            let dx = x - X0[term];
                            let dy = y - Y0[term];
                            let exponent =
                                AA[term] * dx * dx + B[term] * dx * dy + C[term] * dy * dy;
                            let weight = A[term] * exponent.exp();
                            let px = 2.0 * AA[term] * dx + B[term] * dy;
                            let py = B[term] * dx + 2.0 * C[term] * dy;
                            energy += weight;
                            gx += weight * px;
                            gy += weight * py;
                        }
                        energies[i] = energy;
                        gradients[(i, 0)] = gx;
                        gradients[(i, 1)] = gy;
                        gradients[(i, 2)] = 0.0;
                    }
                }
            }
            Ok(())
        }
    }

    struct Spun {
        pot: Pot,
        spin: std::time::Duration,
        batches: std::sync::Mutex<Vec<usize>>,
    }

    impl BandSurface for Spun {
        fn eval(
            &self,
            positions: ArrayView2<f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            let rows = positions.nrows();
            for _ in 0..rows {
                let started = std::time::Instant::now();
                while started.elapsed() < self.spin {
                    std::hint::spin_loop();
                }
            }
            self.batches
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .push(rows);
            self.pot.eval(positions, energies, gradients)
        }
    }

    #[test]
    fn a_threaded_search_matches_the_serial_search_bit_for_bit() {
        let cases = [
            (
                "double_well",
                array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                Pot::Well,
            ),
            (
                "muller_bc",
                array![
                    [-0.050010822738, 0.466694104872, 0.0],
                    [0.623499404931, 0.028037758529, 0.0]
                ],
                Pot::Muller,
            ),
        ];
        for (name, initial, pot) in cases {
            let run = |threads: usize| {
                let config = BandConfig::default()
                    .with_method(rgmin::Method::lbfgs_with_memory(10))
                    .with_max_move(0.1)
                    .with_autoneb(
                        AutoNebTuning::default()
                            .with_n_simul(3)
                            .with_n_max(7)
                            .with_threads(threads),
                    );
                let mut search = AutoNeb::new(config, initial.clone()).unwrap();
                let report = search.run(&pot).unwrap();
                (search, report)
            };
            let (serial, serial_report) = run(1);
            assert_eq!(serial_report.status, BandStatus::Converged, "{name}");
            let serial_energies: Vec<Option<u64>> = serial
                .energies()
                .iter()
                .map(|e| e.map(f64::to_bits))
                .collect();
            for threads in [2, 3, 4] {
                let (search, report) = run(threads);
                assert_eq!(report.status, serial_report.status, "{name} {threads}");
                assert_eq!(report.ci_index, serial_report.ci_index, "{name} {threads}");
                assert_eq!(report.n_images, serial_report.n_images, "{name} {threads}");
                assert_eq!(
                    report.iteration, serial_report.iteration,
                    "{name} {threads}"
                );
                assert_eq!(
                    report.surface_rows, serial_report.surface_rows,
                    "{name} {threads}"
                );
                assert_eq!(
                    report.max_force.to_bits(),
                    serial_report.max_force.to_bits(),
                    "{name} {threads}"
                );
                assert_eq!(search.insertions(), serial.insertions(), "{name} {threads}");
                assert!(
                    search
                        .positions()
                        .iter()
                        .zip(serial.positions().iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name} {threads}"
                );
                let energies: Vec<Option<u64>> = search
                    .energies()
                    .iter()
                    .map(|e| e.map(f64::to_bits))
                    .collect();
                assert_eq!(energies, serial_energies, "{name} {threads}");
            }
        }
    }

    /// Converged AutoNEB at the default caps, then the pool microbenchmark.
    ///
    /// The pool limiter is the measured block time of the widest run.
    /// Ignored so it stays out of CI.
    #[test]
    #[ignore = "timing; run alone in release with --test-threads=1"]
    fn parallel_image_eval_strong_scaling() {
        use std::time::Duration;
        let n_images = 16;
        let dof = 32 * 3;
        let passes = 1600;
        let mut positions = Array2::zeros((n_images, dof));
        for i in 0..n_images {
            for k in 0..dof {
                positions[(i, k)] = (i + 1) as f64 * 1e-3 + k as f64 * 1e-4;
            }
        }
        let hardware = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let processors = std::fs::read_to_string("/proc/cpuinfo")
            .map(|text| {
                text.lines()
                    .filter(|line| line.starts_with("processor"))
                    .count()
            })
            .unwrap_or(0);
        let mut counts = vec![1_usize, 2, 4];
        if hardware > 1 && !counts.contains(&hardware) {
            counts.push(hardware);
        }
        let pools: Vec<ImageEvalPool> = counts
            .iter()
            .map(|&threads| ImageEvalPool::new(threads).unwrap())
            .collect();
        let surface = HeavyPoly {
            passes,
            blocks: std::sync::Mutex::new(Vec::new()),
        };
        let mut serial_e = Array1::zeros(n_images);
        let mut serial_g = Array2::zeros((n_images, dof));
        pools[0]
            .eval(&surface, positions.view(), &mut serial_e, &mut serial_g)
            .unwrap();
        for pool in pools.iter().skip(1) {
            let mut energies = Array1::from_elem(n_images, f64::NAN);
            let mut gradients = Array2::from_elem((n_images, dof), f64::NAN);
            pool.eval(&surface, positions.view(), &mut energies, &mut gradients)
                .unwrap();
            assert!(same_bits(&serial_e, &energies), "threads={}", pool.threads,);
        }

        let mut buffers: Vec<(Array1<f64>, Array2<f64>)> = counts
            .iter()
            .map(|_| (Array1::zeros(n_images), Array2::zeros((n_images, dof))))
            .collect();
        let mut samples = vec![Vec::with_capacity(5); counts.len()];
        let mut widest_runs: Vec<(Duration, Vec<Duration>)> = Vec::new();
        let widest = counts.len() - 1;
        for _rep in 0..5 {
            for (index, pool) in pools.iter().enumerate() {
                surface.blocks.lock().unwrap().clear();
                let (energies, gradients) = &mut buffers[index];
                let started = std::time::Instant::now();
                pool.eval(&surface, positions.view(), energies, gradients)
                    .unwrap();
                let elapsed = started.elapsed();
                std::hint::black_box((energies.as_slice(), gradients.as_slice()));
                samples[index].push(elapsed);
                if index == widest {
                    widest_runs.push((elapsed, surface.blocks.lock().unwrap().clone()));
                }
            }
        }

        let mut rows: Vec<(usize, f64, Duration, Duration, f64)> = Vec::new();
        for (index, &threads) in counts.iter().enumerate() {
            let (median, low, high) = median_range(&mut samples[index]);
            let efficiency = if threads == 1 {
                1.0
            } else {
                rows[0].1 / (threads as f64 * median.as_secs_f64())
            };
            rows.push((threads, median.as_secs_f64(), low, high, efficiency));
        }
        widest_runs.sort_by_key(|(wall, _)| *wall);
        let chosen = &widest_runs[widest_runs.len() / 2];
        let block_max = chosen.1.iter().copied().max().unwrap_or(Duration::ZERO);
        let block_min = chosen.1.iter().copied().min().unwrap_or(Duration::ZERO);
        let wall = chosen.0.as_secs_f64();

        struct ZeroCost;
        impl BandSurface for ZeroCost {
            fn eval(
                &self,
                positions: ArrayView2<f64>,
                energies: &mut Array1<f64>,
                gradients: &mut Array2<f64>,
            ) -> Result<(), SaddleError> {
                let _ = positions;
                energies.fill(0.0);
                gradients.fill(0.0);
                Ok(())
            }
        }
        let zero = ZeroCost;
        let join_pool = pools.last().unwrap();
        let mut join_samples = Vec::with_capacity(5);
        for _rep in 0..5 {
            let mut energies = Array1::zeros(n_images);
            let mut gradients = Array2::zeros((n_images, dof));
            let started = std::time::Instant::now();
            join_pool
                .eval(&zero, positions.view(), &mut energies, &mut gradients)
                .unwrap();
            std::hint::black_box(energies.as_slice());
            join_samples.push(started.elapsed());
        }
        let (join_median, _, _) = median_range(&mut join_samples);

        let thread_counts = [1_usize, 2, 3, 4, 8];
        let spin = std::time::Duration::from_micros(1_100);
        let cases = [
            (
                "double_well",
                3_usize,
                7_usize,
                array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                Pot::Well,
            ),
            (
                "double_well",
                8,
                12,
                array![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                Pot::Well,
            ),
            (
                "muller_bc",
                3,
                7,
                array![
                    [-0.050010822738, 0.466694104872, 0.0],
                    [0.623499404931, 0.028037758529, 0.0]
                ],
                Pot::Muller,
            ),
            (
                "muller_bc",
                8,
                12,
                array![
                    [-0.050010822738, 0.466694104872, 0.0],
                    [0.623499404931, 0.028037758529, 0.0]
                ],
                Pot::Muller,
            ),
        ];
        eprintln!("converged AutoNEB, LBFGS, default step caps, spin >= 1 ms per row, simd=none");
        for (name, n_simul, n_max, initial, pot) in cases {
            let mut buckets = vec![Vec::new(); thread_counts.len()];
            let mut row_counts = vec![Vec::new(); thread_counts.len()];
            let mut first_batches = vec![Vec::new(); thread_counts.len()];
            for rep in 0..5 {
                for (index, &threads) in thread_counts.iter().enumerate() {
                    let config = BandConfig::default()
                        .with_method(rgmin::Method::lbfgs_with_memory(10))
                        .with_max_move(0.1)
                        .with_autoneb(
                            AutoNebTuning::default()
                                .with_n_simul(n_simul)
                                .with_n_max(n_max)
                                .with_threads(threads),
                        );
                    let spun = Spun {
                        pot,
                        spin,
                        batches: std::sync::Mutex::new(Vec::new()),
                    };
                    let mut search = AutoNeb::new(config, initial.clone()).unwrap();
                    let started = std::time::Instant::now();
                    let report = search.run(&spun).unwrap();
                    let elapsed = started.elapsed();
                    std::hint::black_box(search.positions());
                    assert_eq!(
                        report.status,
                        BandStatus::Converged,
                        "{name} n_simul={n_simul} threads={threads} force={}",
                        report.max_force
                    );
                    assert_eq!(report.n_images, n_max);
                    assert_eq!(search.insertions().len(), n_max - 2);
                    assert!(report.surface_rows > n_max);
                    buckets[index].push(elapsed);
                    row_counts[index].push(report.surface_rows);
                    if rep == 0 {
                        first_batches[index] = spun.batches.lock().unwrap().clone();
                    }
                }
            }
            let rows = row_counts[0][0];
            for (index, &threads) in thread_counts.iter().enumerate() {
                assert!(
                    row_counts[index].iter().all(|count| *count == rows),
                    "{name} n_simul={n_simul} threads={threads} rows {:?} != {rows}",
                    row_counts[index]
                );
            }
            eprintln!(
                "{name} n_simul={n_simul} n_max={n_max} surface_rows={rows} ceiling={n_simul} free images"
            );
            eprintln!("threads  median_ms  min_ms  max_ms  efficiency");
            let mut medians = Vec::new();
            for (index, &threads) in thread_counts.iter().enumerate() {
                let (median, low, high) = median_range(&mut buckets[index]);
                medians.push(median.as_secs_f64());
                let efficiency = if threads == 1 {
                    1.0
                } else {
                    medians[0] / (threads as f64 * median.as_secs_f64())
                };
                eprintln!(
                    "{threads:<7}  {:>9.3}  {:>6.3}  {:>6.3}  {efficiency:.3}",
                    median.as_secs_f64() * 1e3,
                    low.as_secs_f64() * 1e3,
                    high.as_secs_f64() * 1e3,
                );
                eprintln!(
                    "rows_per_batch {name} n_simul={n_simul} threads={threads} {}",
                    batch_histogram(&first_batches[index])
                );
            }
        }
        eprintln!(
            "pool microbenchmark hardware_threads={hardware} processors={processors} simd=none images={n_images} dof={dof} passes={passes}"
        );
        eprintln!("threads  median_ms  min_ms  max_ms  efficiency");
        for (threads, median, low, high, efficiency) in &rows {
            eprintln!(
                "{threads:<7}  {:>9.3}  {:>6.3}  {:>6.3}  {efficiency:.3}",
                median * 1e3,
                low.as_secs_f64() * 1e3,
                high.as_secs_f64() * 1e3,
            );
        }
        eprintln!(
            "pool microbenchmark widest blocks: max_ms={:.3} min_ms={:.3} wall_ms={:.3}",
            block_max.as_secs_f64() * 1e3,
            block_min.as_secs_f64() * 1e3,
            wall * 1e3,
        );
        eprintln!(
            "pool microbenchmark spawn_and_join_ms={:.3} per call at {} threads",
            join_median.as_secs_f64() * 1e3,
            join_pool.threads,
        );
        assert!(rows[0].1 > 0.0);
        assert!(join_median > Duration::ZERO || join_pool.threads == 1);
    }

    #[test]
    fn trics_interpolation_does_not_silently_fall_back_to_linear() {
        let chain = array![
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.3, 0.95, 0.2]
        ];
        let impossible_config = crate::TricsStartConfig::default().with_trics(
            crate::TricsConfig::default().with_inversion(
                crate::TricInversionConfig::default()
                    .with_max_iterations(1)
                    .with_tolerance(1e-14)
                    .with_max_atom_move(1e-8),
            ),
        );
        let interpolant = TricsInterpolation::new(None, impossible_config).unwrap();
        assert!(matches!(
            interpolant.insert(chain.view(), &[None, None], 0),
            Err(SaddleError::Solver(_))
        ));

        let same_chain = array![
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ];
        let default_interpolant =
            TricsInterpolation::new(None, crate::TricsStartConfig::default()).unwrap();
        assert!(matches!(
            default_interpolant.insert(same_chain.view(), &[None, None], 0),
            Err(SaddleError::Solver(_))
        ));

        let bad_seed = crate::TricsStartConfig::default().with_seed(crate::TricsSeed::Idpp(
            crate::IdppConfig::default().with_max_iterations(0),
        ));
        assert!(matches!(
            TricsInterpolation::new(None, bad_seed),
            Err(SaddleError::Invalid(_))
        ));

        let bad_trics = crate::TricsStartConfig::default()
            .with_trics(crate::TricsConfig::default().with_max_splice_iterations(0));
        assert!(matches!(
            TricsInterpolation::new(None, bad_trics),
            Err(SaddleError::Invalid(_))
        ));
    }

    #[test]
    fn trics_placement_and_an_interpolant_are_mutually_exclusive() {
        let tuning = AutoNebTuning::default()
            .with_trics(crate::TricsStartConfig::default())
            .with_interpolant(AutoNebInterpolant::Idpp(crate::IdppConfig::default()));
        let config = BandConfig::default().with_autoneb(Some(tuning));
        let endpoints = array![
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.3, 0.95, 0.2]
        ];
        assert!(matches!(
            AutoNeb::new(config, endpoints),
            Err(SaddleError::Invalid(_))
        ));
        assert!(AutoNebTuning::default().trics.is_none());
    }
}
