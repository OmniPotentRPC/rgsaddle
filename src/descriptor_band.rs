//! Descriptor-space geodesic interpolation and Riemannian NEB.
//!
//! Powered by `rgdesc-core` (pure Rust, zero `libtorch` or C++ runtime
//! dependencies). Provides:
//! - [`DescriptorChart`]: adapts any [`rgdesc_core::Descriptor`] to
//!   [`crate::geodesic::GeodesicChart`] for descriptor-space geodesic path
//!   initialization.
//! - [`DescriptorBandSession`]: Riemannian descriptor-space NEB with
//!   exact pullback metric \(G_\lambda = J^T J + \lambda I\), optional
//!   manifold-tangent projection onto \(\operatorname{col}(J_i)\),
//!   energy-weighted descriptor springs, and climbing-image saddle lock.
//! - [`DescriptorSpaceOptimizer`]: convenience builder from typed SOAP/ACE
//!   configs or framed binary Cap'n Proto (`rgdesc.capnp`) messages.

use std::sync::Arc;

use minimage::Cell as MinimageCell;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rgdesc_conf::{ResolvedDescriptorConf, build_descriptor, from_capnp_bytes};
use rgdesc_core::{
    AceConfig, AceDescriptor, CellSpec, Descriptor, PullbackConfig, PullbackConstraints,
    SoapConfig, SoapDescriptor, SystemView, regularized_pullback,
};

use crate::band::{BandSurface, Cell};
use crate::error::SaddleError;
use crate::geodesic::GeodesicChart;

/// Converts an `rgsaddle::Cell` into an `rgdesc_core::CellSpec`.
fn cell_to_spec(cell: Option<&Cell>) -> CellSpec {
    match cell {
        None => CellSpec::Free,
        Some(c) => {
            let periodic = [
                c.0[0].iter().any(|v| *v != 0.0),
                c.0[1].iter().any(|v| *v != 0.0),
                c.0[2].iter().any(|v| *v != 0.0),
            ];
            CellSpec::Triclinic {
                vectors: c.0,
                periodic,
            }
        }
    }
}

/// Adapts any [`rgdesc_core::Descriptor`] into a [`GeodesicChart`] for
/// descriptor-space geodesic path interpolation.
pub struct DescriptorChart {
    descriptor: Arc<dyn Descriptor>,
    atomic_numbers: Option<Vec<u32>>,
    cell: Option<MinimageCell>,
    cell_spec: CellSpec,
    n_coords: usize,
}

impl DescriptorChart {
    /// Create a geodesic chart backed by `descriptor` for a system with
    /// `n_atoms` atoms, optional `atomic_numbers`, and optional periodic `cell`.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if the descriptor rejects the template geometry.
    pub fn new(
        descriptor: Arc<dyn Descriptor>,
        n_atoms: usize,
        atomic_numbers: Option<Vec<u32>>,
        cell: Option<Cell>,
    ) -> Result<Self, SaddleError> {
        if n_atoms == 0 {
            return Err(SaddleError::Shape(
                "DescriptorChart needs at least one atom".into(),
            ));
        }
        if let Some(ref z) = atomic_numbers
            && z.len() != n_atoms
        {
            return Err(SaddleError::Shape(
                "atomic_numbers length must match n_atoms".into(),
            ));
        }
        let cell_spec = cell_to_spec(cell.as_ref());
        let min_cell = cell.as_ref().and_then(Cell::as_minimage);
        let dummy = vec![[0.0, 0.0, 0.0]; n_atoms];
        let sys = SystemView::new(&dummy, atomic_numbers.as_deref(), cell_spec, None)
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        let n_coords = descriptor
            .dim_for_system(&sys)
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        if n_coords == 0 {
            return Err(SaddleError::Invalid(
                "descriptor returned zero output dimension".into(),
            ));
        }
        Ok(Self {
            descriptor,
            atomic_numbers,
            cell: min_cell,
            cell_spec,
            n_coords,
        })
    }

    /// Borrow the underlying descriptor implementation.
    #[must_use]
    pub fn descriptor(&self) -> &Arc<dyn Descriptor> {
        &self.descriptor
    }
}

impl GeodesicChart for DescriptorChart {
    fn n_coords(&self) -> usize {
        self.n_coords
    }

    fn cell(&self) -> Option<&MinimageCell> {
        self.cell.as_ref()
    }

    fn eval(
        &self,
        x: ArrayView1<f64>,
        q: &mut Array1<f64>,
        b: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        if !x.len().is_multiple_of(3) {
            return Err(SaddleError::Shape(
                "Cartesian coordinates length must be a multiple of 3".into(),
            ));
        }
        let n_atoms = x.len() / 3;
        if q.len() != self.n_coords || b.dim() != (self.n_coords, x.len()) {
            return Err(SaddleError::Shape(
                "geodesic chart output buffers do not match descriptor dimensions".into(),
            ));
        }
        let pos: Vec<[f64; 3]> = (0..n_atoms)
            .map(|i| [x[3 * i], x[3 * i + 1], x[3 * i + 2]])
            .collect();
        let sys = SystemView::new(&pos, self.atomic_numbers.as_deref(), self.cell_spec, None)
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        let (vals, jac) = self
            .descriptor
            .compute_with_jacobian(&sys)
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        if vals.len() != self.n_coords || jac.dim() != (self.n_coords, x.len()) {
            return Err(SaddleError::Shape(
                "descriptor output dimension changed between evaluations".into(),
            ));
        }
        if vals.iter().any(|v| !v.is_finite()) || jac.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite(
                "descriptor returned non-finite value or Jacobian",
            ));
        }
        for (dst, src) in q.iter_mut().zip(vals.iter()) {
            *dst = *src;
        }
        b.assign(&jac);
        Ok(())
    }
}

/// Configuration for Riemannian descriptor-space NEB ([`DescriptorBandSession`]).
#[derive(Clone, Debug)]
pub struct DescriptorMetricConfig {
    /// Positive Tikhonov damping \(\lambda\) in \(G_\lambda = J^T J + \lambda I\).
    pub damping: f64,
    /// Project descriptor-space tangents onto the realizable manifold subspace \(\operatorname{col}(J_i)\).
    pub manifold_tangent_projection: bool,
    /// Use energy-weighted descriptor-space spring constants between `k_min` and `k_max`.
    pub energy_weighted_springs: bool,
    /// Uniform descriptor-space spring constant (used when `energy_weighted_springs` is `false`).
    pub spring_k: f64,
    /// Minimum spring constant for energy-weighted descriptor springs.
    pub k_min: f64,
    /// Maximum spring constant for energy-weighted descriptor springs.
    pub k_max: f64,
    /// Enable climbing-image saddle lock on the highest-energy interior image.
    pub climbing_image: bool,
    /// Arm climbing image once max force drops below this threshold (`f64::INFINITY` arms immediately).
    pub ci_trigger_force: f64,
    /// Trust radius for each descriptor-to-Cartesian Riemannian pullback.
    pub trust_radius: f64,
    /// Maximum Cartesian step norm per image per optimizer step.
    pub max_move: f64,
    /// Convergence tolerance on the maximum Cartesian NEB force component.
    pub force_tol: f64,
    /// Remove net 3D rigid translation from interior image steps.
    pub remove_translation: bool,
    /// Step size for damped-velocity (FIRE) integration.
    pub step_size: f64,
}

impl Default for DescriptorMetricConfig {
    fn default() -> Self {
        Self {
            damping: 1e-3,
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            spring_k: 5.0,
            k_min: 1.0,
            k_max: 10.0,
            climbing_image: true,
            ci_trigger_force: f64::INFINITY,
            trust_radius: 0.25,
            max_move: 0.15,
            force_tol: 1e-3,
            remove_translation: true,
            step_size: 0.05,
        }
    }
}

/// Summary report returned after stepping or running [`DescriptorBandSession`].
#[derive(Clone, Debug)]
pub struct DescriptorBandReport {
    /// Number of optimization steps taken so far.
    pub steps: usize,
    /// True when `max_force <= force_tol`.
    pub converged: bool,
    /// Largest absolute projected force component across interior images.
    pub max_force: f64,
    /// Total energies of every image along the band (endpoints included).
    pub energies: Vec<f64>,
    /// Euclidean descriptor-space segment lengths \(\|p_{i+1} - p_i\|_2\).
    pub descriptor_arc_lengths: Vec<f64>,
    /// Index of the active climbing image, or `None` when climbing has not armed.
    pub climbing_index: Option<usize>,
}

/// Riemannian descriptor-space NEB session.
///
/// Computes Henkelman–Jónsson tangents and energy-weighted springs in descriptor
/// space, projects tangents onto \(\operatorname{col}(J_i)\) to eliminate
/// off-manifold drift, pulls back spring and tangent vectors via
/// \(G_\lambda = J_i^T J_i + \lambda I\) (`rgdesc_core::regularized_pullback`),
/// and steps interior images with a trust-capped FIRE integrator.
pub struct DescriptorBandSession {
    descriptor: Arc<dyn Descriptor>,
    config: DescriptorMetricConfig,
    atomic_numbers: Option<Vec<u32>>,
    cell_spec: CellSpec,
    positions: Array2<f64>,
    velocities: Array2<f64>,
    energies: Vec<f64>,
    climbing_armed: bool,
    steps: usize,
    dt: f64,
    alpha: f64,
    n_pos: usize,
}

impl DescriptorBandSession {
    /// Create a descriptor-space NEB session from initial `positions` (`[n_images, 3*n_atoms]`).
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] if fewer than 3 images or non-3D columns are supplied,
    /// or [`SaddleError::Invalid`] if `config` parameters are non-positive or non-finite.
    pub fn new(
        descriptor: Arc<dyn Descriptor>,
        config: DescriptorMetricConfig,
        positions: Array2<f64>,
        atomic_numbers: Option<Vec<u32>>,
        cell: Option<Cell>,
    ) -> Result<Self, SaddleError> {
        let (n_images, n_dof) = positions.dim();
        if n_images < 3 || n_dof == 0 || !n_dof.is_multiple_of(3) {
            return Err(SaddleError::Shape(
                "DescriptorBandSession requires >= 3 images and 3*n_atoms columns".into(),
            ));
        }
        if let Some(ref z) = atomic_numbers
            && z.len() != n_dof / 3
        {
            return Err(SaddleError::Shape(
                "atomic_numbers length must match n_atoms".into(),
            ));
        }
        if !config.damping.is_finite()
            || config.damping <= 0.0
            || !config.max_move.is_finite()
            || config.max_move <= 0.0
            || !config.force_tol.is_finite()
            || config.force_tol <= 0.0
        {
            return Err(SaddleError::Invalid(
                "DescriptorMetricConfig damping, max_move, and force_tol must be finite and positive".into(),
            ));
        }
        let velocities = Array2::zeros((n_images, n_dof));
        let dt = config.step_size;
        Ok(Self {
            descriptor,
            config,
            atomic_numbers,
            cell_spec: cell_to_spec(cell.as_ref()),
            positions,
            velocities,
            energies: vec![0.0; n_images],
            climbing_armed: false,
            steps: 0,
            dt,
            alpha: 0.1,
            n_pos: 0,
        })
    }

    /// Borrow current band positions (`[n_images, 3*n_atoms]`).
    #[must_use]
    pub fn positions(&self) -> ArrayView2<'_, f64> {
        self.positions.view()
    }

    /// Number of images along the band (including fixed endpoints).
    #[must_use]
    pub fn n_images(&self) -> usize {
        self.positions.nrows()
    }

    /// Take one Riemannian descriptor-space NEB step on `surface`.
    ///
    /// # Errors
    ///
    /// Propagates surface evaluation errors or non-finite descriptor / pullback failures.
    pub fn step<S: BandSurface>(&mut self, surface: &S) -> Result<DescriptorBandReport, SaddleError> {
        let (n_images, n_dof) = self.positions.dim();
        let n_atoms = n_dof / 3;
        let mut energies = Array1::<f64>::zeros(n_images);
        let mut gradients = Array2::<f64>::zeros((n_images, n_dof));
        surface.eval(self.positions.view(), &mut energies, &mut gradients)?;
        self.energies = energies.to_vec();

        // 1. Evaluate descriptors p_i and analytic Jacobians J_i for every image.
        let mut descs: Vec<Array1<f64>> = Vec::with_capacity(n_images);
        let mut jacs: Vec<Option<Array2<f64>>> = Vec::with_capacity(n_images);
        for img in 0..n_images {
            let row = self.positions.row(img);
            let pos: Vec<[f64; 3]> = (0..n_atoms)
                .map(|a| [row[3 * a], row[3 * a + 1], row[3 * a + 2]])
                .collect();
            let sys = SystemView::new(&pos, self.atomic_numbers.as_deref(), self.cell_spec, None)
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            if img == 0 || img + 1 == n_images {
                let p = self
                    .descriptor
                    .compute(&sys)
                    .map_err(|e| SaddleError::Invalid(e.to_string()))?;
                descs.push(Array1::from_vec(p));
                jacs.push(None);
            } else {
                let (p, j) = self
                    .descriptor
                    .compute_with_jacobian(&sys)
                    .map_err(|e| SaddleError::Invalid(e.to_string()))?;
                descs.push(Array1::from_vec(p));
                jacs.push(Some(j));
            }
        }

        let d = descs[0].len();
        let unit_weights = Array1::<f64>::ones(d);
        let constraints = PullbackConstraints {
            frozen_coordinates: vec![false; n_dof],
            rigid_group_labels: Vec::new(),
            remove_translation: self.config.remove_translation,
        };
        let pb_cfg = PullbackConfig {
            damping: self.config.damping,
            trust_radius: self.config.trust_radius,
            length_scale: 1.0,
        };

        // 2. Descriptor-space arc lengths & energy-weighted spring constants.
        let mut arc_lengths = Vec::with_capacity(n_images - 1);
        for i in 0..(n_images - 1) {
            let diff = &descs[i + 1] - &descs[i];
            arc_lengths.push(diff.dot(&diff).sqrt());
        }
        let e_max = self
            .energies
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let e_ref = self.energies[0].max(self.energies[n_images - 1]);
        let mut spring_ks = vec![self.config.spring_k; n_images - 1];
        if self.config.energy_weighted_springs {
            let denom = (e_max - e_ref).max(1e-12);
            for i in 0..(n_images - 1) {
                let e_seg = self.energies[i].max(self.energies[i + 1]);
                let alpha = ((e_max - e_seg) / denom).clamp(0.0, 1.0);
                spring_ks[i] = self.config.k_max - (self.config.k_max - self.config.k_min) * alpha;
            }
        }

        // Highest-energy interior image for optional climbing-image lock.
        let mut peak_idx = 1usize;
        for i in 2..(n_images - 1) {
            if self.energies[i] > self.energies[peak_idx] {
                peak_idx = i;
            }
        }
        let ci_idx = if self.config.climbing_image && self.climbing_armed {
            Some(peak_idx)
        } else {
            None
        };

        // 3. Assemble Riemannian descriptor-space NEB forces on interior images.
        let mut forces = Array2::<f64>::zeros((n_images, n_dof));
        let mut max_force = 0.0f64;

        for i in 1..(n_images - 1) {
            let j_mat = jacs[i].as_ref().expect("interior image has Jacobian");
            let dp_plus = &descs[i + 1] - &descs[i];
            let dp_minus = &descs[i] - &descs[i - 1];
            let e_prev = self.energies[i - 1];
            let e_curr = self.energies[i];
            let e_next = self.energies[i + 1];

            // Henkelman-Jónsson improved tangent in descriptor space.
            let mut tau_p = if e_next > e_curr && e_curr > e_prev {
                dp_plus.clone()
            } else if e_prev > e_curr && e_curr > e_next {
                dp_minus.clone()
            } else {
                let de_max = (e_next - e_curr).abs().max((e_prev - e_curr).abs());
                let de_min = (e_next - e_curr).abs().min((e_prev - e_curr).abs());
                if e_next > e_prev {
                    &dp_plus * de_max + &dp_minus * de_min
                } else {
                    &dp_plus * de_min + &dp_minus * de_max
                }
            };
            let tau_p_norm = tau_p.dot(&tau_p).sqrt();
            if tau_p_norm > 1e-15 {
                tau_p /= tau_p_norm;
            }

            // Pull tangent into Cartesian space via G_lambda^{-1} J_i^T tau_p.
            let pb_tan = regularized_pullback(
                j_mat.view(),
                tau_p.view(),
                unit_weights.view(),
                None,
                &constraints,
                PullbackConfig {
                    damping: self.config.damping,
                    trust_radius: 1e6,
                    length_scale: 1.0,
                },
            )
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;

            // Optional manifold-tangent projection onto col(J_i): tau_p_proj = J_i * dx_tan
            if self.config.manifold_tangent_projection {
                let proj = j_mat.dot(&pb_tan.step);
                let proj_norm = proj.dot(&proj).sqrt();
                if proj_norm > 1e-15 {
                    tau_p = proj / proj_norm;
                }
            }

            let mut tau_r = pb_tan.step;
            let tau_r_norm = tau_r.dot(&tau_r).sqrt();
            if tau_r_norm > 1e-15 {
                tau_r /= tau_r_norm;
            } else {
                let dr = &self.positions.row(i + 1) - &self.positions.row(i - 1);
                let dr_n = dr.dot(&dr).sqrt();
                if dr_n > 1e-15 {
                    tau_r = dr / dr_n;
                }
            }

            // Physical force F_i = -grad E_i.
            let f_phys = -&gradients.row(i);
            let f_dot_tau = f_phys.dot(&tau_r);

            let f_total = if ci_idx == Some(i) {
                &f_phys - &(&tau_r * (2.0 * f_dot_tau))
            } else {
                let f_perp = &f_phys - &(&tau_r * f_dot_tau);
                let spring_mag =
                    spring_ks[i] * arc_lengths[i] - spring_ks[i - 1] * arc_lengths[i - 1];
                let desired_spring_p = &tau_p * spring_mag;
                let pb_spring = regularized_pullback(
                    j_mat.view(),
                    desired_spring_p.view(),
                    unit_weights.view(),
                    None,
                    &constraints,
                    pb_cfg,
                )
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
                let f_spring_par = &tau_r * pb_spring.step.dot(&tau_r);
                &f_perp + &f_spring_par
            };

            for c in 0..n_dof {
                let val = f_total[c];
                forces[[i, c]] = val;
                max_force = max_force.max(val.abs());
            }
        }

        if self.config.climbing_image && max_force <= self.config.ci_trigger_force {
            self.climbing_armed = true;
        }

        let converged = max_force <= self.config.force_tol;
        if !converged {
            // 4. Trust-capped FIRE step on interior images.
            let mut power = 0.0f64;
            let mut v_norm2 = 0.0f64;
            let mut f_norm2 = 0.0f64;
            for i in 1..(n_images - 1) {
                for c in 0..n_dof {
                    power += self.velocities[[i, c]] * forces[[i, c]];
                    v_norm2 += self.velocities[[i, c]] * self.velocities[[i, c]];
                    f_norm2 += forces[[i, c]] * forces[[i, c]];
                }
            }
            if power > 0.0 {
                self.n_pos += 1;
                if self.n_pos > 5 {
                    self.dt = (self.dt * 1.1).min(self.config.step_size * 5.0);
                    self.alpha *= 0.99;
                }
                let scale = if f_norm2 > 1e-30 {
                    (v_norm2 / f_norm2).sqrt()
                } else {
                    0.0
                };
                for i in 1..(n_images - 1) {
                    for c in 0..n_dof {
                        self.velocities[[i, c]] = (1.0 - self.alpha) * self.velocities[[i, c]]
                            + self.alpha * scale * forces[[i, c]];
                    }
                }
            } else {
                self.n_pos = 0;
                self.dt = (self.dt * 0.5).max(self.config.step_size * 0.05);
                self.alpha = 0.1;
                self.velocities
                    .slice_mut(s![1..(n_images - 1), ..])
                    .fill(0.0);
            }

            for i in 1..(n_images - 1) {
                let mut step_norm2 = 0.0;
                for c in 0..n_dof {
                    self.velocities[[i, c]] += self.dt * forces[[i, c]];
                    let dx = self.dt * self.velocities[[i, c]];
                    step_norm2 += dx * dx;
                }
                let step_norm = step_norm2.sqrt();
                let clip = if step_norm > self.config.max_move && step_norm > 0.0 {
                    self.config.max_move / step_norm
                } else {
                    1.0
                };
                for c in 0..n_dof {
                    self.positions[[i, c]] += clip * self.dt * self.velocities[[i, c]];
                }
            }
            self.steps += 1;
        }

        Ok(DescriptorBandReport {
            steps: self.steps,
            converged,
            max_force,
            energies: self.energies.clone(),
            descriptor_arc_lengths: arc_lengths,
            climbing_index: ci_idx,
        })
    }

    /// Run [`Self::step`] until converged or `max_steps` steps have elapsed.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`Self::step`].
    pub fn run<S: BandSurface>(
        &mut self,
        surface: &S,
        max_steps: usize,
    ) -> Result<DescriptorBandReport, SaddleError> {
        let mut last = self.step(surface)?;
        while !last.converged && self.steps < max_steps {
            last = self.step(surface)?;
        }
        Ok(last)
    }
}

/// Convenience builder for creating descriptor-space NEB sessions and geodesic charts
/// from SOAP, ACE, INI (`[SOAP NEB]`), or TOML (`[descriptor]`).
pub struct DescriptorSpaceOptimizer {
    descriptor: Arc<dyn Descriptor>,
    metric: DescriptorMetricConfig,
}

impl DescriptorSpaceOptimizer {
    /// Construct from an explicit [`SoapConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if the SOAP configuration is invalid.
    pub fn from_soap(cfg: SoapConfig, metric: DescriptorMetricConfig) -> Result<Self, SaddleError> {
        let desc = SoapDescriptor::new(cfg).map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Ok(Self {
            descriptor: Arc::new(desc),
            metric,
        })
    }

    /// Construct from an explicit [`AceConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if the ACE configuration is invalid.
    pub fn from_ace(cfg: AceConfig, metric: DescriptorMetricConfig) -> Result<Self, SaddleError> {
        let desc = AceDescriptor::new(cfg).map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Ok(Self {
            descriptor: Arc::new(desc),
            metric,
        })
    }

    /// Construct from a framed binary Cap'n Proto `DescriptorPlanConfig` (`rgdesc.capnp`).
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if Cap'n Proto decoding or descriptor construction fails.
    pub fn from_capnp_bytes(
        bytes: &[u8],
        metric: DescriptorMetricConfig,
    ) -> Result<Self, SaddleError> {
        let resolved =
            from_capnp_bytes(bytes).map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Self::from_resolved(resolved, metric)
    }

    /// Construct from a strongly typed [`ResolvedDescriptorConf`].
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if descriptor construction fails.
    pub fn from_resolved(
        resolved: ResolvedDescriptorConf,
        metric: DescriptorMetricConfig,
    ) -> Result<Self, SaddleError> {
        let descriptor: Arc<dyn Descriptor> = Arc::from(
            build_descriptor(&resolved).map_err(|e| SaddleError::Invalid(e.to_string()))?,
        );
        Ok(Self { descriptor, metric })
    }

    /// Build a [`DescriptorChart`] for geodesic path initialization.
    ///
    /// # Errors
    ///
    /// Propagates [`DescriptorChart::new`] validation errors.
    pub fn chart(
        &self,
        n_atoms: usize,
        atomic_numbers: Option<Vec<u32>>,
        cell: Option<Cell>,
    ) -> Result<DescriptorChart, SaddleError> {
        DescriptorChart::new(Arc::clone(&self.descriptor), n_atoms, atomic_numbers, cell)
    }

    /// Build a [`DescriptorBandSession`] ready to step or run.
    ///
    /// # Errors
    ///
    /// Propagates [`DescriptorBandSession::new`] validation errors.
    pub fn build_band(
        &self,
        positions: Array2<f64>,
        atomic_numbers: Option<Vec<u32>>,
        cell: Option<Cell>,
    ) -> Result<DescriptorBandSession, SaddleError> {
        DescriptorBandSession::new(
            Arc::clone(&self.descriptor),
            self.metric.clone(),
            positions,
            atomic_numbers,
            cell,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geodesic::{GeodesicConfig, geodesic_path};

    /// Smooth 3-atom HCN-like isomerization surface:
    /// C pinned softly near origin, N pinned softly near (1.16, 0, 0),
    /// H orbits around C-N midpoint at radius ~1.65 A with a barrier at x = 0.58 A.
    struct HcnIsomerSurface;

    impl BandSurface for HcnIsomerSurface {
        fn eval(
            &self,
            positions: ArrayView2<'_, f64>,
            energies: &mut Array1<f64>,
            gradients: &mut Array2<f64>,
        ) -> Result<(), SaddleError> {
            let n_img = positions.nrows();
            gradients.fill(0.0);

            let c_eq = [0.0, 0.0, 0.0];
            let n_eq = [1.16, 0.0, 0.0];
            let mid = [0.58, 0.0, 0.0];
            let r0 = 1.65;

            for i in 0..n_img {
                let row = positions.row(i);
                let mut e = 0.0;
                for ax in 0..3 {
                    let dc = row[3 + ax] - c_eq[ax];
                    e += 20.0 * dc * dc;
                    gradients[[i, 3 + ax]] += 40.0 * dc;

                    let dn = row[6 + ax] - n_eq[ax];
                    e += 20.0 * dn * dn;
                    gradients[[i, 6 + ax]] += 40.0 * dn;
                }
                let hx = row[0] - mid[0];
                let hy = row[1] - mid[1];
                let hz = row[2] - mid[2];
                let r = (hx * hx + hy * hy + 1e-12).sqrt();
                let dr = r - r0;
                e += 8.0 * dr * dr + 1.5 * (-2.0 * hx * hx).exp() + 10.0 * hz * hz;
                let de_dr = 16.0 * dr;
                gradients[[i, 0]] +=
                    de_dr * (hx / r) + 1.5 * (-4.0 * hx) * (-2.0 * hx * hx).exp();
                gradients[[i, 1]] += de_dr * (hy / r);
                gradients[[i, 2]] += 20.0 * hz;

                energies[i] = e;
            }
            Ok(())
        }
    }

    #[test]
    fn descriptor_chart_geodesic_and_riemannian_band_converge_hcn_saddle() {
        let mut conf = ResolvedDescriptorConf::default();
        conf.soap.cutoff = 5.0;
        conf.soap.max_radial = 3;
        conf.soap.max_angular = 2;
        conf.soap.gaussian_width = 0.35;
        let wire = rgdesc_conf::to_capnp_bytes(&conf).unwrap();
        let metric = DescriptorMetricConfig {
            damping: 1e-3,
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            climbing_image: true,
            ci_trigger_force: 1.0,
            force_tol: 5e-3,
            max_move: 0.08,
            step_size: 0.02,
            remove_translation: false,
            ..Default::default()
        };
        let opt = DescriptorSpaceOptimizer::from_capnp_bytes(&wire, metric).unwrap();
        let z = Some(vec![1u32, 6, 7]);

        let n_img = 7usize;
        let mut init = Array2::<f64>::zeros((n_img, 9));
        for i in 0..n_img {
            let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
            init[[i, 0]] = 0.58 + 1.65 * theta.cos();
            init[[i, 1]] = 1.65 * theta.sin() + 0.25 * (theta.sin()).powi(2);
            init[[i, 2]] = 0.0;
            init[[i, 3]] = 0.0;
            init[[i, 6]] = 1.16;
        }

        // 1. Verify DescriptorChart integrates with rgsaddle::geodesic::geodesic_path
        let chart = opt.chart(3, z.clone(), None).unwrap();
        let (geo_path, geo_rep) = geodesic_path(init.view(), &chart, &GeodesicConfig::default())
            .expect("SOAP geodesic_path should succeed");
        assert!(geo_rep.length.is_finite() && geo_rep.length > 0.0);
        assert_eq!(geo_path.ncols(), 9);

        // 2. Run Riemannian descriptor-space CI-NEB on HCN isomerization surface
        let mut sess = opt.build_band(init, z, None).unwrap();
        let rep = sess.run(&HcnIsomerSurface, 800).unwrap();
        assert!(
            rep.converged,
            "DescriptorBandSession failed to converge: max_force={}, steps={}",
            rep.max_force, rep.steps
        );
        let peak_e = rep
            .energies
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (peak_e - 1.5).abs() < 2e-2,
            "climbing image missed analytical saddle energy 1.5: got {peak_e}"
        );
    }
}
