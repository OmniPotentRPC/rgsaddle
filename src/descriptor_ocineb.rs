//! Off-path climbing image on a descriptor-metric band.
//!
//! The band phase is a [`DescriptorBandSession`]. When the climbing image is
//! stable and the band force is under the hand-off threshold, the climbing
//! image leaves the band and climbs by minimum-mode following in the same
//! metric. `rgdesc` supplies a \(G_\lambda\)-orthonormal basis \(\{e_a\}\) of
//! the constraint-free subspace at the climbing image, and the climb runs in
//! the coordinates \(y\) of \(x = x_0 + \sum_a y_a e_a\). A Euclidean length in
//! \(y\) is a \(G_\lambda\)-length in \(x\), the gradient is
//! \(E^{\top} \nabla E\) and the Hessian is \(E^{\top} H E\), which has the
//! inertia of the constraint-free Hessian (Sylvester). The climb therefore
//! reaches the same saddles with the same Morse indices as a Cartesian climb,
//! along steps measured in the metric of the band. The basis is scaled by the
//! root of the mean eigenvalue of the metric, so a length in \(y\) is an
//! Angstrom on average and the finite difference and step cap of
//! [`MinModeConfig`] keep their meaning.
//!
//! The thresholds are those of the Cartesian hand-off in [`crate::ocineb`].
//! Convergence is tested on the Cartesian force of the climbing image.

use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::Sum2;
use rgsafemath_core::ndarray_ext::gemv_dot2_nd;

use crate::band::{BandSurface, lock_guard};
use crate::descriptor_band::{DescriptorBandSession, DescriptorChart};
use crate::error::SaddleError;
use crate::minmode::{MinModeConfig, MinModeSession, PointSurface};
use crate::ocineb::{
    OcinebPhase, OcinebStatus, backoff_threshold, initial_threshold, mode_alignment,
    should_trigger, success_threshold,
};

/// Evaluations kept for the force lookup at the centre of a climb step.
const CACHE_ROWS: usize = 32;

/// Hand-off controls. The defaults are the published values of the
/// Cartesian hand-off.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DescriptorOcinebConfig {
    /// Mode estimate and climb. `force_tol` and `saddle_check` are not read:
    /// convergence is tested on the Cartesian force of the climbing image.
    pub minmode: MinModeConfig,
    /// Relative trigger on the band force, as a fraction of the force of the
    /// initial path. Default 0.31.
    pub trigger_factor: f64,
    /// Absolute trigger in eV/Angstrom, used when `trigger_factor` is 0.
    pub trigger_force: f64,
    /// Minimum `|mode . tangent|` in the metric, between `1/sqrt(2)` and 1.
    /// Default 0.85.
    pub angle_tol: f64,
    /// Stable climbing-image steps required before a hand-off. Default 5.
    pub stability_count: i64,
    /// Climb steps per hand-off. Default 1000.
    pub max_mmf_steps: usize,
    /// Largest absolute Cartesian force component at convergence, eV/Angstrom.
    pub force_tol: f64,
    /// Put the climbing image back when a climb did not lower its force.
    pub restore_unhelpful: bool,
}

impl Default for DescriptorOcinebConfig {
    fn default() -> Self {
        Self {
            minmode: MinModeConfig::default(),
            trigger_factor: 0.31,
            trigger_force: 0.0,
            angle_tol: 0.85,
            stability_count: 5,
            max_mmf_steps: 1000,
            force_tol: 0.03,
            restore_unhelpful: false,
        }
    }
}

impl DescriptorOcinebConfig {
    /// Set the mode estimate and climb controls.
    #[must_use]
    pub fn with_minmode(mut self, minmode: MinModeConfig) -> Self {
        self.minmode = minmode;
        self
    }

    /// Set the relative trigger.
    #[must_use]
    pub fn with_trigger_factor(mut self, trigger_factor: f64) -> Self {
        self.trigger_factor = trigger_factor;
        self
    }

    /// Set the alignment floor.
    #[must_use]
    pub fn with_angle_tol(mut self, angle_tol: f64) -> Self {
        self.angle_tol = angle_tol;
        self
    }

    /// Set the number of stable climbing-image steps before a hand-off.
    #[must_use]
    pub fn with_stability_count(mut self, stability_count: i64) -> Self {
        self.stability_count = stability_count;
        self
    }

    /// Set the climb steps per hand-off.
    #[must_use]
    pub fn with_max_mmf_steps(mut self, max_mmf_steps: usize) -> Self {
        self.max_mmf_steps = max_mmf_steps;
        self
    }

    /// Set the Cartesian force tolerance in eV/Angstrom.
    #[must_use]
    pub fn with_force_tol(mut self, force_tol: f64) -> Self {
        self.force_tol = force_tol;
        self
    }

    /// Restore the climbing image after a climb that did not lower its force.
    #[must_use]
    pub fn with_restore_unhelpful(mut self, restore_unhelpful: bool) -> Self {
        self.restore_unhelpful = restore_unhelpful;
        self
    }
}

/// One host step: what ran, and where the band stands.
#[derive(Clone, Debug)]
pub struct DescriptorOcinebReport {
    /// The solver this step ran.
    pub phase: OcinebPhase,
    /// Whether the climbing image meets the force tolerance.
    pub status: OcinebStatus,
    /// Band force after a band step; Cartesian force of the climbing image at
    /// the centre of a climb step. eV/Angstrom.
    pub max_force: f64,
    /// Index of the climbing image, or none before one is armed.
    pub ci_index: Option<usize>,
    /// Steps taken by the session so far.
    pub iteration: usize,
    /// Curvature along the mode in the metric; NaN on a band step.
    pub curvature: f64,
    /// `|mode . tangent|` in the metric; NaN on a band step.
    pub alignment: f64,
    /// The climb ended on a positive curvature or a mode that left the
    /// tangent cone, and the band has the next step.
    pub fell_back: bool,
    /// Current hand-off threshold in eV/Angstrom; NaN before the first step.
    pub threshold: f64,
}

/// One evaluation of the surface in Cartesian coordinates.
struct Row {
    y: Array1<f64>,
    force: f64,
}

/// The climb of one climbing image.
struct Walk {
    ci: usize,
    entry: Array1<f64>,
    entry_force: f64,
    /// `k x n`, rows span the constraint-free subspace.
    z: Array2<f64>,
    /// `k x n`, `x = x0 + lift^T y` and `grad_y = lift grad_x`.
    lift: Array2<f64>,
    tangent: Array1<f64>,
    session: Option<MinModeSession>,
    steps: usize,
    rows: Mutex<Vec<Row>>,
}

impl Walk {
    fn cartesian(&self, y: ArrayView1<'_, f64>) -> Array1<f64> {
        &self.entry + &gemv_dot2_nd(self.lift.t(), y)
    }

    /// Largest component of the Cartesian force inside the constraint-free
    /// subspace.
    fn horizontal_force(&self, gradient: ArrayView1<'_, f64>) -> f64 {
        let reduced = gemv_dot2_nd(self.z.view(), gradient);
        gemv_dot2_nd(self.z.t(), reduced.view())
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    fn lookup(&self, y: ArrayView1<'_, f64>) -> Option<f64> {
        lock_guard(&self.rows)
            .iter()
            .rev()
            .find(|row| row.y == y)
            .map(|row| row.force)
    }
}

/// The surface in the whitened coordinates of one [`Walk`].
struct Whitened<'a, S> {
    inner: &'a S,
    walk: &'a Walk,
}

impl<S: PointSurface> PointSurface for Whitened<'_, S> {
    fn eval(&self, y: ArrayView1<'_, f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let x = self.walk.cartesian(y);
        let (energy, gradient) = self.inner.eval(x.view())?;
        let force = self.walk.horizontal_force(gradient.view());
        let mut rows = lock_guard(&self.walk.rows);
        if rows.len() >= CACHE_ROWS {
            rows.remove(0);
        }
        rows.push(Row {
            y: y.to_owned(),
            force,
        });
        Ok((energy, gemv_dot2_nd(self.walk.lift.view(), gradient.view())))
    }

    fn hessian_vector(
        &self,
        y: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let x = self.walk.cartesian(y);
        let u = gemv_dot2_nd(self.walk.lift.t(), v);
        Ok(self
            .inner
            .hessian_vector(x.view(), u.view())?
            .map(|hu| gemv_dot2_nd(self.walk.lift.view(), hu.view())))
    }

    // Rigid motions are outside the constraint-free subspace, so no mode is
    // excluded in the whitened coordinates.
    fn excluded_modes(&self, y: ArrayView1<'_, f64>) -> Result<Array2<f64>, SaddleError> {
        Ok(Array2::zeros((0, y.len())))
    }
}

/// A descriptor-metric band with an off-path climbing image.
pub struct DescriptorOcinebSession {
    band: DescriptorBandSession,
    chart: DescriptorChart,
    config: DescriptorOcinebConfig,
    baseline: Option<f64>,
    threshold: Option<f64>,
    stability: i64,
    prev_ci: Option<usize>,
    iteration: usize,
    walk: Option<Walk>,
}

impl DescriptorOcinebSession {
    /// Wrap `band`, whose climbing image must be enabled, with the hand-off
    /// controls of `config`. `chart` supplies the pullback metric at the
    /// climbing image and must use the descriptor and frozen coordinates of
    /// the band.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] for a trigger, alignment floor or
    /// tolerance outside its domain.
    pub fn new(
        band: DescriptorBandSession,
        chart: DescriptorChart,
        config: DescriptorOcinebConfig,
    ) -> Result<Self, SaddleError> {
        let finite_nonneg = |v: f64| v.is_finite() && v >= 0.0;
        if !finite_nonneg(config.trigger_factor) || !finite_nonneg(config.trigger_force) {
            return Err(SaddleError::Invalid(
                "the hand-off trigger must be finite and non-negative".into(),
            ));
        }
        if !(config.angle_tol >= crate::ocineb::MIN_ALIGNMENT - 1e-4 && config.angle_tol <= 1.0) {
            return Err(SaddleError::Invalid(
                "angle_tol must lie between 1/sqrt(2) and 1".into(),
            ));
        }
        if !config.force_tol.is_finite() || config.force_tol <= 0.0 {
            return Err(SaddleError::Invalid(
                "force_tol must be finite and positive".into(),
            ));
        }
        if config.stability_count < 0 || config.max_mmf_steps == 0 {
            return Err(SaddleError::Invalid(
                "stability_count must be non-negative and max_mmf_steps positive".into(),
            ));
        }
        Ok(Self {
            band,
            chart,
            config,
            baseline: None,
            threshold: None,
            stability: 0,
            prev_ci: None,
            iteration: 0,
            walk: None,
        })
    }

    /// Positions of every image, `[n_images, 3 * n_atoms]`.
    pub fn positions(&self) -> ArrayView2<'_, f64> {
        self.band.positions()
    }

    /// Energies of every image from the last band step.
    pub fn energies(&self) -> &[f64] {
        self.band.energies()
    }

    /// The solver the next step runs.
    pub fn phase(&self) -> OcinebPhase {
        if self.walk.is_some() {
            OcinebPhase::MinMode
        } else {
            OcinebPhase::Band
        }
    }

    /// Current hand-off threshold in eV/Angstrom.
    pub fn threshold(&self) -> Option<f64> {
        self.threshold
    }

    /// One band step or one climb step.
    ///
    /// # Errors
    ///
    /// The errors of [`DescriptorBandSession::step`], of the minimum-mode
    /// step and of `surface`.
    pub fn step<S: BandSurface + PointSurface>(
        &mut self,
        surface: &S,
    ) -> Result<DescriptorOcinebReport, SaddleError> {
        self.iteration += 1;
        if let Some(walk) = self.walk.take() {
            return self.climb(surface, walk);
        }
        let report = self.band.step(surface)?;
        if self.baseline.is_none() && report.max_force.is_finite() {
            self.baseline = Some(report.max_force);
        }
        if report.climbing_index.is_some() && report.climbing_index == self.prev_ci {
            self.stability += 1;
        } else {
            self.prev_ci = report.climbing_index;
            self.stability = 0;
        }
        let baseline = self.baseline.unwrap_or(report.max_force);
        let threshold = *self.threshold.get_or_insert_with(|| {
            initial_threshold(
                baseline,
                self.config.trigger_factor,
                self.config.trigger_force,
                self.config.force_tol,
            )
        });
        let status = if report.converged {
            OcinebStatus::Converged
        } else {
            OcinebStatus::Running
        };
        if !report.converged
            && should_trigger(
                report.climbing_index.is_some(),
                report.climbing_index,
                self.band.n_images() - 2,
                self.stability,
                self.config.stability_count,
                report.max_force,
                threshold,
            )
            && let Some(ci) = report.climbing_index
        {
            self.walk = Some(self.enter(ci, report.max_force)?);
        }
        Ok(DescriptorOcinebReport {
            phase: OcinebPhase::Band,
            status,
            max_force: report.max_force,
            ci_index: report.climbing_index,
            iteration: self.iteration,
            curvature: f64::NAN,
            alignment: f64::NAN,
            fell_back: false,
            threshold,
        })
    }

    /// Loop [`Self::step`] until convergence or `max_steps` steps.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::step`].
    pub fn run<S: BandSurface + PointSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<DescriptorOcinebReport, SaddleError> {
        let mut report = self.step(surface)?;
        let mut n = 1;
        while report.status == OcinebStatus::Running && n < max_steps {
            report = self.step(surface)?;
            n += 1;
        }
        Ok(report)
    }

    /// Build the whitened coordinates at climbing image `ci`.
    fn enter(&self, ci: usize, entry_force: f64) -> Result<Walk, SaddleError> {
        let positions = self.band.positions();
        let entry = positions.row(ci).to_owned();
        let n = entry.len();
        let metric = self.chart.pullback_metric(entry.view(), 0.0, false)?;
        let desc_err = |e: rgdesc_core::DescError| SaddleError::Invalid(e.to_string());
        let k = metric.free_dim();
        if k == 0 {
            return Err(SaddleError::Invalid(
                "the climbing image has no free coordinate".into(),
            ));
        }
        let mut z = Array2::<f64>::zeros((k, n));
        let mut trace = Sum2::new();
        for (i, row) in metric.z_basis().iter().enumerate() {
            trace.add(metric.metric_norm_sq(row).map_err(desc_err)?);
            for (c, v) in row.iter().enumerate() {
                z[[i, c]] = *v;
            }
        }
        let mean = trace.value() / k as f64;
        if !mean.is_finite() || mean <= 0.0 {
            return Err(SaddleError::Invalid(
                "the pullback metric at the climbing image has no scale".into(),
            ));
        }
        // rgdesc supplies the metric-orthonormal horizontal basis; scaling it
        // by the root of the mean eigenvalue keeps whitened lengths in
        // Angstrom, so the minimum-mode step limits keep their meaning.
        let scale = mean.sqrt();
        let chord = (&positions.row(ci + 1) - &positions.row(ci - 1)).to_vec();
        let mut lift = Array2::<f64>::zeros((k, n));
        let mut tangent = Array1::<f64>::zeros(k);
        for (a, e) in metric
            .metric_orthonormal_basis()
            .map_err(desc_err)?
            .iter()
            .enumerate()
        {
            tangent[a] = metric.metric_inner(e, &chord).map_err(desc_err)? / scale;
            for (c, v) in e.iter().enumerate() {
                lift[[a, c]] = scale * v;
            }
        }
        let minmode = self
            .config
            .minmode
            .clone()
            .with_force_tol(f64::MIN_POSITIVE)
            .with_saddle_check(None);
        let session = MinModeSession::new(minmode, Array1::zeros(k), tangent.clone())?;
        Ok(Walk {
            ci,
            entry,
            entry_force,
            z,
            lift,
            tangent,
            session: Some(session),
            steps: 0,
            rows: Mutex::new(Vec::with_capacity(CACHE_ROWS)),
        })
    }

    /// One climb step, then the hand-back tests.
    fn climb<S: BandSurface + PointSurface>(
        &mut self,
        surface: &S,
        mut walk: Walk,
    ) -> Result<DescriptorOcinebReport, SaddleError> {
        // The session leaves the walk for the step, so that the whitened
        // surface can borrow the walk.
        let mut session = walk
            .session
            .take()
            .ok_or_else(|| SaddleError::Invalid("the climb has no minimum-mode session".into()))?;
        let centre = session.position().to_owned();
        let stepped = session.step(&Whitened {
            inner: surface,
            walk: &walk,
        });
        let mode = session.mode().to_owned();
        walk.session = Some(session);
        let report = stepped?;
        walk.steps += 1;
        let centre_x = walk.cartesian(centre.view());
        let force = match walk.lookup(centre.view()) {
            Some(force) => force,
            None => {
                let (_, gradient) = PointSurface::eval(surface, centre_x.view())?;
                walk.horizontal_force(gradient.view())
            }
        };
        let curvature = report.curvature;
        let alignment = mode_alignment(mode.view(), walk.tangent.view());
        let baseline = self.baseline.unwrap_or(walk.entry_force);
        let factor = self.config.trigger_factor;
        let tol = self.config.force_tol;
        let negative = curvature < 0.0;
        let ci = walk.ci;

        if negative && force <= tol {
            self.band.set_image(ci, centre_x.view())?;
            return Ok(DescriptorOcinebReport {
                phase: OcinebPhase::MinMode,
                status: OcinebStatus::Converged,
                max_force: force,
                ci_index: Some(ci),
                iteration: self.iteration,
                curvature,
                alignment,
                fell_back: false,
                threshold: self.threshold.unwrap_or(f64::NAN),
            });
        }

        let turned = !negative || alignment < self.config.angle_tol;
        if turned || walk.steps >= self.config.max_mmf_steps {
            let helped = negative && force < walk.entry_force;
            let threshold = if helped {
                self.band.set_image(ci, centre_x.view())?;
                success_threshold(walk.entry_force, force, baseline, factor, tol)
            } else {
                if negative && !self.config.restore_unhelpful {
                    self.band.set_image(ci, centre_x.view())?;
                }
                backoff_threshold(alignment, baseline, factor, tol)
            };
            self.threshold = Some(threshold);
            self.stability = 0;
            self.prev_ci = None;
            return Ok(DescriptorOcinebReport {
                phase: OcinebPhase::MinMode,
                status: OcinebStatus::Running,
                max_force: force,
                ci_index: Some(ci),
                iteration: self.iteration,
                curvature,
                alignment,
                fell_back: turned,
                threshold,
            });
        }

        let threshold = self.threshold.unwrap_or(f64::NAN);
        self.walk = Some(walk);
        Ok(DescriptorOcinebReport {
            phase: OcinebPhase::MinMode,
            status: OcinebStatus::Running,
            max_force: force,
            ci_index: Some(ci),
            iteration: self.iteration,
            curvature,
            alignment,
            fell_back: false,
            threshold,
        })
    }
}
