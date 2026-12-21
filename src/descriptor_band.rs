//! Descriptor-space geodesic interpolation and Riemannian NEB.
//!
//! Powered by `rgdesc-core` (pure Rust, zero `libtorch` or C++ runtime
//! dependencies). Provides:
//! - [`DescriptorChart`]: adapts any [`rgdesc_core::Descriptor`] to
//!   [`crate::geodesic::GeodesicChart`] for descriptor-space geodesic path
//!   initialization, and exposes exact second-order isometric-graph
//!   Levi-Civita Riemannian geometry (`pullback_metric`,
//!   `curvature_adaptive_step`, `parallel_transport`, `riemannian_hvp`,
//!   `riemannian_newton_cg`, `normal_curvature`, and `scalar_curvature`).
//! - [`DescriptorBandSession`]: Riemannian descriptor-space NEB with
//!   exact pullback metric \(G_\lambda = J^T J + \lambda I\), optional
//!   manifold-tangent projection onto \(\operatorname{col}(J_i)\),
//!   energy-weighted descriptor springs, climbing-image saddle lock, and
//!   optional parameter-free curvature-adaptive second-order geodesic step
//!   retraction.
//! - [`DescriptorSpaceOptimizer`]: convenience builder from typed SOAP/ACE
//!   configs or framed binary Cap'n Proto (`rgdesc.capnp`) messages.

use std::sync::{Arc, Mutex};

use minimage::Cell as MinimageCell;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
#[cfg(feature = "descriptor")]
use rgdesc_conf::{ResolvedDescriptorConf, build_descriptor, from_capnp_bytes};
use rgdesc_core::{
    AceConfig, AceDescriptor, CellSpec, CurvatureAdaptiveRetraction, Descriptor, GramPrecision,
    InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor,
    NormalCurvatureReport, PullbackConfig, PullbackConstraints, PullbackMetric,
    RiemannianNewtonCgResult, ScalarCurvatureReport, SoapConfig, SoapDescriptor, SystemView,
    oas_sample_count, oas_shrinkage, regularized_pullback,
};
use rgmin::{Accept, Control, FireKind, Method, RigidMode, RigidRequest, RigidWorkspace, Solver};
use rgsafemath_core::{Sum2, blue_norm2, dot2, mgs2_reorthogonalize, unit_roundoff};

use crate::band::{BandSurface, Cell, lock_guard};
use crate::error::SaddleError;
use crate::geodesic::GeodesicChart;
use crate::kabsch::kabsch_rotation;
use crate::projection::dneb_component;
use crate::reparam::{Spline, SplineEnds};
use crate::spring::{EnergyReference, energy_weighted_constants_from};
use crate::tangent::TangentKind;

/// Derived binary64 machine epsilon \(2 u = \varepsilon_{\mathrm{mach}}\) from
/// `rgsafemath_core::unit_roundoff()`.
#[inline]
const fn mach_eps() -> f64 {
    2.0 * unit_roundoff()
}

/// Derived orthogonality threshold \(\sqrt{2 u} = \sqrt{\varepsilon_{\mathrm{mach}}}\)
/// (half the binary64 significand) for MGS2 horizontal-subspace construction.
#[inline]
fn constraint_eps() -> f64 {
    mach_eps().sqrt()
}

/// Derived norm floor \(8 u = 4 \varepsilon_{\mathrm{mach}}\)
/// (\(\approx 8.88 \times 10^{-16}\)) from `rgsafemath_core::unit_roundoff()`,
/// guarding descriptor-space spline arc-length normalization and cubic-spline
/// tangent fallback against near-zero denominators.
const TANGENT_NORM_FLOOR: f64 = 8.0 * unit_roundoff();

/// Compensated inner product via `rgsafemath_core` (SIMD `dot2` on contiguous
/// slices, `Sum2` FMA accumulation for strided views).
#[inline]
fn safe_dot(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    if let (Some(sa), Some(sb)) = (a.as_slice(), b.as_slice()) {
        dot2(sa, sb)
    } else {
        let mut acc = Sum2::new();
        for (&x, &y) in a.iter().zip(b.iter()) {
            acc.add_prod(x, y);
        }
        acc.value()
    }
}

/// Compensated Euclidean norm via [`safe_dot`].
#[inline]
fn safe_norm(a: ArrayView1<'_, f64>) -> f64 {
    safe_dot(a, a).max(0.0).sqrt()
}

/// Overflow-safe maximum per-atom 3D Euclidean norm over a flat `3 * n_atoms` vector.
fn max_atom_displacement_norm(v: ArrayView1<'_, f64>) -> f64 {
    let n_atoms = v.len() / 3;
    let mut max_n = 0.0_f64;
    for a in 0..n_atoms {
        let n = blue_norm2(&[v[3 * a], v[3 * a + 1], v[3 * a + 2]]);
        if n > max_n {
            max_n = n;
        }
    }
    max_n
}

/// Construct an orthonormal horizontal basis \(Z \in \mathbb{R}^{3N \times k}\)
/// (`k` vectors of length `3N`) via two-pass MGS2 + `mgs2_reorthogonalize` polish:
/// - When any coordinate is frozen or `remove_rigid` is `false`, spans all unfrozen
///   Cartesian coordinates with the exact canonical basis.
/// - When `remove_rigid` is `true` and no coordinates are frozen, removes the 3
///   rigid translations (periodic cells) or the 3 rigid translations plus the 2/3
///   infinitesimal rigid rotations around the centroid (isolated linear/nonlinear
///   molecules).
fn build_horizontal_basis(
    pos: ArrayView1<'_, f64>,
    cell_spec: CellSpec,
    frozen_coordinates: &[bool],
    remove_rigid: bool,
) -> Result<Vec<Vec<f64>>, SaddleError> {
    let n_dof = pos.len();
    if n_dof == 0 || !n_dof.is_multiple_of(3) {
        return Err(SaddleError::Shape(
            "Cartesian coordinates length must be a positive multiple of 3".into(),
        ));
    }
    if frozen_coordinates.len() != n_dof {
        return Err(SaddleError::Shape(format!(
            "frozen_coordinates length ({}) must match n_dof ({n_dof})",
            frozen_coordinates.len()
        )));
    }
    if pos.iter().any(|v| !v.is_finite()) {
        return Err(SaddleError::NonFinite("positions"));
    }

    let has_frozen = frozen_coordinates.iter().any(|&f| f);
    if !remove_rigid || has_frozen {
        let mut z_basis = Vec::with_capacity(n_dof);
        for (c, &frozen) in frozen_coordinates.iter().enumerate() {
            if !frozen {
                let mut e = vec![0.0_f64; n_dof];
                e[c] = 1.0;
                z_basis.push(e);
            }
        }
        return Ok(z_basis);
    }

    let n_atoms = n_dof / 3;
    let has_pbc = match cell_spec {
        CellSpec::Free => false,
        CellSpec::Orthorhombic { periodic, .. } | CellSpec::Triclinic { periodic, .. } => {
            periodic.iter().any(|&p| p)
        }
    };
    let eps = constraint_eps();

    let mut q_forb: Vec<Vec<f64>> = Vec::with_capacity(6);
    let inv_sqrt_n = 1.0 / (n_atoms as f64).sqrt();
    for ax in 0..3 {
        let mut t = vec![0.0_f64; n_dof];
        for a in 0..n_atoms {
            t[3 * a + ax] = inv_sqrt_n;
        }
        q_forb.push(t);
    }

    if !has_pbc && n_atoms >= 2 {
        let mut sx = Sum2::new();
        let mut sy = Sum2::new();
        let mut sz = Sum2::new();
        for a in 0..n_atoms {
            sx.add(pos[3 * a]);
            sy.add(pos[3 * a + 1]);
            sz.add(pos[3 * a + 2]);
        }
        let inv_n = 1.0 / (n_atoms as f64);
        let c = [sx.value() * inv_n, sy.value() * inv_n, sz.value() * inv_n];

        let mut rots = [
            vec![0.0_f64; n_dof],
            vec![0.0_f64; n_dof],
            vec![0.0_f64; n_dof],
        ];
        for a in 0..n_atoms {
            let dx = pos[3 * a] - c[0];
            let dy = pos[3 * a + 1] - c[1];
            let dz = pos[3 * a + 2] - c[2];
            rots[0][3 * a + 1] = -dz;
            rots[0][3 * a + 2] = dy;
            rots[1][3 * a] = dz;
            rots[1][3 * a + 2] = -dx;
            rots[2][3 * a] = -dy;
            rots[2][3 * a + 1] = dx;
        }
        let max_rot_norm = rots.iter().map(|r| blue_norm2(r)).fold(0.0_f64, f64::max);
        if max_rot_norm > 0.0 {
            let rot_thresh = eps * max_rot_norm;
            for mut v in rots {
                for _pass in 0..2 {
                    for q in &q_forb {
                        let dot = dot2(&v, q);
                        if dot != 0.0 {
                            for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                                *vi -= dot * qi;
                            }
                        }
                    }
                }
                let nrm = blue_norm2(&v);
                if nrm.is_finite() && nrm > rot_thresh {
                    let inv = 1.0 / nrm;
                    for vi in &mut v {
                        *vi *= inv;
                    }
                    q_forb.push(v);
                }
            }
        }
    }

    let mut z_basis: Vec<Vec<f64>> = Vec::with_capacity(n_dof.saturating_sub(q_forb.len()));
    for c in 0..n_dof {
        let mut e = vec![0.0_f64; n_dof];
        e[c] = 1.0;
        for _pass in 0..2 {
            for q in &q_forb {
                let dot = dot2(&e, q);
                if dot != 0.0 {
                    for (ei, &qi) in e.iter_mut().zip(q.iter()) {
                        *ei -= dot * qi;
                    }
                }
            }
            for z in &z_basis {
                let dot = dot2(&e, z);
                if dot != 0.0 {
                    for (ei, &zi) in e.iter_mut().zip(z.iter()) {
                        *ei -= dot * zi;
                    }
                }
            }
        }
        let nrm = blue_norm2(&e);
        if nrm.is_finite() && nrm > eps {
            let inv = 1.0 / nrm;
            for ei in &mut e {
                *ei *= inv;
            }
            z_basis.push(e);
        }
    }

    let n_forb = q_forb.len();
    let k = z_basis.len();
    if k > 0 {
        let total = n_forb + k;
        let mut col_major = Vec::with_capacity(n_dof * total);
        for q in &q_forb {
            col_major.extend_from_slice(q);
        }
        for z in &z_basis {
            col_major.extend_from_slice(z);
        }
        let rank = mgs2_reorthogonalize(&mut col_major, n_dof, total);
        if rank != total {
            return Err(SaddleError::Invalid(format!(
                "horizontal basis MGS2 polish rank drop: expected {total}, got {rank}"
            )));
        }
        for (j, col_dst) in z_basis.iter_mut().enumerate() {
            let col = &col_major[(n_forb + j) * n_dof..(n_forb + j + 1) * n_dof];
            col_dst.copy_from_slice(col);
        }
    }

    Ok(z_basis)
}

/// Center a flat `3*n_atoms` coordinate vector at its geometric centroid.
fn center_cloud(pos: ArrayView1<'_, f64>) -> Vec<f64> {
    let n_atoms = pos.len() / 3;
    let mut out = vec![0.0_f64; pos.len()];
    if n_atoms == 0 {
        return out;
    }
    let mut mean = [0.0_f64; 3];
    for a in 0..n_atoms {
        mean[0] += pos[3 * a];
        mean[1] += pos[3 * a + 1];
        mean[2] += pos[3 * a + 2];
    }
    let inv = 1.0 / (n_atoms as f64);
    for a in 0..n_atoms {
        out[3 * a] = pos[3 * a] - mean[0] * inv;
        out[3 * a + 1] = pos[3 * a + 1] - mean[1] * inv;
        out[3 * a + 2] = pos[3 * a + 2] - mean[2] * inv;
    }
    out
}

/// Atoms whose three Cartesian coordinates are frozen.
///
/// Distances among those atoms do not vary, so this is `F` in
/// [`oas_sample_count`].
fn frozen_atom_count(frozen_coordinates: &[bool]) -> usize {
    frozen_coordinates
        .chunks_exact(3)
        .filter(|chunk| chunk.iter().all(|&frozen| frozen))
        .count()
}

/// Exact horizontal dimension (free Cartesian DOFs minus rigid-body modes)
/// for a molecular or periodic configuration.
fn horizontal_dof_count(
    pos: ArrayView1<'_, f64>,
    has_cell: bool,
    has_frozen: bool,
    n_free: usize,
) -> usize {
    if has_frozen || n_free == 0 {
        return n_free.max(1);
    }
    if has_cell {
        return n_free.saturating_sub(3).max(1);
    }
    let n_atoms = pos.len() / 3;
    if n_atoms <= 1 {
        return n_free.saturating_sub(3).max(1);
    }
    let inv_n = 1.0 / (n_atoms as f64);
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    for a in 0..n_atoms {
        cx += pos[3 * a];
        cy += pos[3 * a + 1];
        cz += pos[3 * a + 2];
    }
    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;
    // 3x3 position covariance C = sum_a (r_a - c)(r_a - c)^T determines exact
    // rotational rank (rank 0: coincident, rank 1: linear molecule with 2
    // rotational modes, rank >= 2: 3 rotational modes).
    let mut c = [[0.0_f64; 3]; 3];
    for a in 0..n_atoms {
        let d = [pos[3 * a] - cx, pos[3 * a + 1] - cy, pos[3 * a + 2] - cz];
        for r in 0..3 {
            for col in 0..3 {
                c[r][col] += d[r] * d[col];
            }
        }
    }
    let tr = c[0][0] + c[1][1] + c[2][2];
    if tr <= mach_eps() {
        return n_free.saturating_sub(3).max(1);
    }
    // Sum of 2x2 principal minors equals lambda1*lambda2 + lambda2*lambda3 + lambda3*lambda1.
    // It vanishes if and only if rank(C) <= 1 (linear molecule, 5 rigid modes).
    let minor_sum = (c[0][0] * c[1][1] - c[0][1] * c[1][0])
        + (c[1][1] * c[2][2] - c[1][2] * c[2][1])
        + (c[2][2] * c[0][0] - c[2][0] * c[0][2]);
    let n_rigid = if minor_sum <= mach_eps() * tr * tr {
        5
    } else {
        6
    };
    n_free.saturating_sub(n_rigid).max(1)
}

/// E(3)-invariant Kabsch-aligned chord `R(neighbor -> curr) * neighbor_c - curr_c`
/// for isolated molecules (`Cell::None` with no frozen coordinates).
///
/// Guarantees that any rigid translation or proper rotation applied independently
/// to neighboring images leaves the configuration-space chord invariant.
fn kabsch_aligned_delta(curr: ArrayView1<'_, f64>, neighbor: ArrayView1<'_, f64>) -> Array1<f64> {
    let n_dof = curr.len();
    let n_atoms = n_dof / 3;
    if n_atoms < 2 {
        return &neighbor - &curr;
    }
    let curr_c = center_cloud(curr);
    let neigh_c = center_cloud(neighbor);
    let Ok(rot) = kabsch_rotation(&neigh_c, &curr_c, n_atoms) else {
        return &neighbor - &curr;
    };
    let mut delta = Array1::<f64>::zeros(n_dof);
    for a in 0..n_atoms {
        let p = [neigh_c[3 * a], neigh_c[3 * a + 1], neigh_c[3 * a + 2]];
        for r in 0..3 {
            let rotated = rot[r][0] * p[0] + rot[r][1] * p[1] + rot[r][2] * p[2];
            delta[3 * a + r] = rotated - curr_c[3 * a + r];
        }
    }
    delta
}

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
/// descriptor-space geodesic path interpolation and exposes exact
/// second-order isometric-graph Levi-Civita Riemannian geometry over the
/// pullback metric \(G_\lambda = J_Z^T J_Z + \lambda I_k\).
pub struct DescriptorChart {
    descriptor: Arc<dyn Descriptor>,
    atomic_numbers: Option<Vec<u32>>,
    cell: Option<MinimageCell>,
    cell_spec: CellSpec,
    n_coords: usize,
    frozen_coordinates: Vec<bool>,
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
            frozen_coordinates: vec![false; 3 * n_atoms],
        })
    }

    /// Borrow the underlying descriptor implementation.
    #[must_use]
    pub fn descriptor(&self) -> &Arc<dyn Descriptor> {
        &self.descriptor
    }

    /// Whether the underlying descriptor provides exact analytic second-order
    /// directional derivatives and weighted Hessian-vector products.
    #[must_use]
    pub fn supports_second_order(&self) -> bool {
        self.descriptor.supports_second_order()
    }

    /// Freeze specific atoms (`frozen_atoms[a] == true` locks all 3 Cartesian DOFs
    /// of atom `a` in pullback metric and Levi-Civita geometry queries).
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] if `frozen_atoms.len() != n_atoms`.
    pub fn with_frozen_atoms(mut self, frozen_atoms: &[bool]) -> Result<Self, SaddleError> {
        let n_dof = self.frozen_coordinates.len();
        let n_atoms = n_dof / 3;
        if frozen_atoms.len() != n_atoms {
            return Err(SaddleError::Shape(format!(
                "frozen_atoms length ({}) must match n_atoms ({n_atoms})",
                frozen_atoms.len()
            )));
        }
        let mut mask = vec![false; n_dof];
        for (a, &frozen) in frozen_atoms.iter().enumerate() {
            if frozen {
                mask[3 * a] = true;
                mask[3 * a + 1] = true;
                mask[3 * a + 2] = true;
            }
        }
        self.frozen_coordinates = mask;
        Ok(self)
    }

    /// Set a per-coordinate frozen mask (`frozen_coordinates.len() == 3 * n_atoms`).
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] if `frozen_coordinates.len() != 3 * n_atoms`.
    pub fn with_frozen_coordinates(
        mut self,
        frozen_coordinates: Vec<bool>,
    ) -> Result<Self, SaddleError> {
        let n_dof = self.frozen_coordinates.len();
        if frozen_coordinates.len() != n_dof {
            return Err(SaddleError::Shape(format!(
                "frozen_coordinates length ({}) must match n_dof ({n_dof})",
                frozen_coordinates.len()
            )));
        }
        self.frozen_coordinates = frozen_coordinates;
        Ok(self)
    }

    /// Borrow the per-coordinate frozen mask (`length == 3 * n_atoms`).
    #[must_use]
    pub fn frozen_coordinates(&self) -> &[bool] {
        &self.frozen_coordinates
    }

    fn validate_positions(&self, pos: ArrayView1<'_, f64>) -> Result<Vec<[f64; 3]>, SaddleError> {
        let expected_dof = self.frozen_coordinates.len();
        if pos.len() != expected_dof {
            return Err(SaddleError::Shape(format!(
                "position length ({}) must match chart DOF ({expected_dof})",
                pos.len()
            )));
        }
        if pos.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("positions"));
        }
        let n_atoms = expected_dof / 3;
        Ok((0..n_atoms)
            .map(|i| [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]])
            .collect())
    }

    fn validate_dof_vec(
        &self,
        v: ArrayView1<'_, f64>,
        label: &'static str,
    ) -> Result<Vec<f64>, SaddleError> {
        let expected_dof = self.frozen_coordinates.len();
        if v.len() != expected_dof {
            return Err(SaddleError::Shape(format!(
                "{label} length ({}) must match chart DOF ({expected_dof})",
                v.len()
            )));
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(SaddleError::NonFinite(label));
        }
        Ok(v.iter().copied().collect())
    }

    fn build_metric_at(
        &self,
        pos: ArrayView1<'_, f64>,
        pos_3d: &[[f64; 3]],
        damping: f64,
        unit_trace: bool,
    ) -> Result<PullbackMetric, SaddleError> {
        if !damping.is_finite() || damping < 0.0 {
            return Err(SaddleError::Invalid(
                "pullback metric damping must be finite and non-negative".into(),
            ));
        }
        let sys = SystemView::new(pos_3d, self.atomic_numbers.as_deref(), self.cell_spec, None)
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        let z_basis = build_horizontal_basis(pos, self.cell_spec, &self.frozen_coordinates, true)?;
        let unit_weights = Array1::<f64>::ones(self.n_coords);
        PullbackMetric::from_descriptor_with_basis(
            self.descriptor.as_ref(),
            &sys,
            unit_weights.view(),
            z_basis,
            self.frozen_coordinates.clone(),
            damping,
            unit_trace,
            GramPrecision::AdaptiveCompensated,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))
    }

    /// Construct the exact constrained Riemannian pullback metric
    /// \(G_\lambda = J_Z^T W J_Z + \lambda I_k\) at `pos`, removing rigid
    /// translations and infinitesimal rotations for isolated molecules or rigid
    /// translations for periodic cells when no atoms are frozen.
    ///
    /// Setting `damping == 0.0` selects closed-form parameter-free OAS shrinkage.
    /// Setting `unit_trace == true` normalizes the metric trace for invariance
    /// across descriptor rescalings.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`], [`SaddleError::NonFinite`], or
    /// [`SaddleError::Invalid`] if inputs are malformed or metric assembly fails.
    pub fn pullback_metric(
        &self,
        pos: ArrayView1<'_, f64>,
        damping: f64,
        unit_trace: bool,
    ) -> Result<PullbackMetric, SaddleError> {
        let pos_3d = self.validate_positions(pos)?;
        self.build_metric_at(pos, &pos_3d, damping, unit_trace)
    }

    /// Compute the exact single-pass curvature-adaptive second-order geodesic
    /// retraction
    /// \[
    ///   R_x^{(2)}(t_{\mathrm{eff}} v_H)
    ///   = x + t_{\mathrm{eff}} v_H - \tfrac{1}{2} t_{\mathrm{eff}}^2 \Gamma(x)\lbrack v_H, v_H\rbrack
    /// \]
    /// with parameter-free geometric step scale
    /// \(t_{\mathrm{eff}} = \min(1, 1 / (\kappa_N \|v_H\|_{G_\lambda}), 2 / \eta)\).
    ///
    /// # Errors
    ///
    /// Propagates validation errors or [`SaddleError::Invalid`] if the
    /// descriptor does not support exact second-order derivatives.
    pub fn curvature_adaptive_step(
        &self,
        pos: ArrayView1<'_, f64>,
        tangent_step: ArrayView1<'_, f64>,
        damping: f64,
        unit_trace: bool,
    ) -> Result<CurvatureAdaptiveRetraction, SaddleError> {
        let pos_3d = self.validate_positions(pos)?;
        let step_vec = self.validate_dof_vec(tangent_step, "tangent_step")?;
        let metric = self.build_metric_at(pos, &pos_3d, damping, unit_trace)?;
        let sys = SystemView::new(
            &pos_3d,
            self.atomic_numbers.as_deref(),
            self.cell_spec,
            None,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        metric
            .curvature_adaptive_geodesic_retraction(self.descriptor.as_ref(), &sys, &step_vec)
            .map_err(|e| SaddleError::Invalid(e.to_string()))
    }

    /// Exact first-order Levi-Civita parallel transport
    /// \(P_{x \to R_x(d)}(v) = v_H - \Gamma(x)\lbrack d_H, v_H\rbrack\) of `vector` along
    /// `displacement` at `pos`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors or [`SaddleError::Invalid`] if the
    /// descriptor does not support exact second-order derivatives.
    pub fn parallel_transport(
        &self,
        pos: ArrayView1<'_, f64>,
        displacement: ArrayView1<'_, f64>,
        vector: ArrayView1<'_, f64>,
        damping: f64,
    ) -> Result<Array1<f64>, SaddleError> {
        let pos_3d = self.validate_positions(pos)?;
        let disp_vec = self.validate_dof_vec(displacement, "displacement")?;
        let vec_vec = self.validate_dof_vec(vector, "vector")?;
        let metric = self.build_metric_at(pos, &pos_3d, damping, false)?;
        let sys = SystemView::new(
            &pos_3d,
            self.atomic_numbers.as_deref(),
            self.cell_spec,
            None,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        let transported = metric
            .parallel_transport(self.descriptor.as_ref(), &sys, &disp_vec, &vec_vec)
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Ok(Array1::from_vec(transported))
    }

    /// Exact matrix-free Levi-Civita Riemannian Hessian-vector product
    /// \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack v_H\rbrack\) for a scalar
    /// potential \(E(x)\) with Euclidean gradient `euclid_grad` and Euclidean
    /// Hessian-vector product `euclid_hvp` \(= (\nabla^2 E(x)) v_H\) evaluated
    /// along the horizontal projection \(v_H\) of `tangent`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors or [`SaddleError::Invalid`] if the
    /// descriptor does not support exact second-order derivatives.
    pub fn riemannian_hvp(
        &self,
        pos: ArrayView1<'_, f64>,
        euclid_grad: ArrayView1<'_, f64>,
        euclid_hvp: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
        damping: f64,
        unit_trace: bool,
    ) -> Result<Array1<f64>, SaddleError> {
        let pos_3d = self.validate_positions(pos)?;
        let grad_vec = self.validate_dof_vec(euclid_grad, "euclid_grad")?;
        let hvp_vec = self.validate_dof_vec(euclid_hvp, "euclid_hvp")?;
        let tan_vec = self.validate_dof_vec(tangent, "tangent")?;
        let metric = self.build_metric_at(pos, &pos_3d, damping, unit_trace)?;
        let sys = SystemView::new(
            &pos_3d,
            self.atomic_numbers.as_deref(),
            self.cell_spec,
            None,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        let out = metric
            .riemannian_hvp(
                self.descriptor.as_ref(),
                &sys,
                &grad_vec,
                &tan_vec,
                &hvp_vec,
            )
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Ok(Array1::from_vec(out))
    }

    /// Exact matrix-free Steihaug-Toint Riemannian truncated-Newton-CG solver
    /// solving \(\operatorname{Hess}_{G_\lambda} E(x)\lbrack s\rbrack = -g_R\)
    /// in \(\langle \cdot, \cdot \rangle_{G_\lambda}\) with negative-curvature
    /// direction extraction.
    ///
    /// Delegates directly to [`PullbackMetric::riemannian_newton_cg`], using
    /// the parameter-free horizontal Krylov dimension \(\max(k, 1)\) and the
    /// Eisenstat-Walker forcing tolerance defined by `rgdesc-core`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors or [`SaddleError::Invalid`] if the
    /// descriptor does not support exact second-order derivatives or `hvp_fn`
    /// produces a malformed / non-finite vector.
    pub fn riemannian_newton_cg<F>(
        &self,
        pos: ArrayView1<'_, f64>,
        euclid_grad: ArrayView1<'_, f64>,
        mut hvp_fn: F,
        damping: f64,
        unit_trace: bool,
    ) -> Result<RiemannianNewtonCgResult, SaddleError>
    where
        F: FnMut(&[f64]) -> Vec<f64>,
    {
        let pos_3d = self.validate_positions(pos)?;
        let grad_vec = self.validate_dof_vec(euclid_grad, "euclid_grad")?;
        let metric = self.build_metric_at(pos, &pos_3d, damping, unit_trace)?;
        let sys = SystemView::new(
            &pos_3d,
            self.atomic_numbers.as_deref(),
            self.cell_spec,
            None,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        metric
            .riemannian_newton_cg(self.descriptor.as_ref(), &sys, &grad_vec, |p| Ok(hvp_fn(p)))
            .map_err(|e| SaddleError::Invalid(e.to_string()))
    }

    /// Parameter-free directional normal / chart-fold curvature report along
    /// `tangent` at `pos`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors or [`SaddleError::Invalid`] if the
    /// descriptor does not support exact second-order derivatives.
    pub fn normal_curvature(
        &self,
        pos: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
        damping: f64,
    ) -> Result<NormalCurvatureReport, SaddleError> {
        let pos_3d = self.validate_positions(pos)?;
        let tan_vec = self.validate_dof_vec(tangent, "tangent")?;
        let metric = self.build_metric_at(pos, &pos_3d, damping, false)?;
        let sys = SystemView::new(
            &pos_3d,
            self.atomic_numbers.as_deref(),
            self.cell_spec,
            None,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        metric
            .normal_curvature(self.descriptor.as_ref(), &sys, &tan_vec)
            .map_err(|e| SaddleError::Invalid(e.to_string()))
    }

    /// Exact intrinsic Riemannian scalar curvature and extrinsic mean/Frobenius
    /// curvature report at `pos` via the Gauss equation.
    ///
    /// # Errors
    ///
    /// Propagates validation errors or [`SaddleError::Invalid`] if the
    /// descriptor does not support exact second-order derivatives.
    pub fn scalar_curvature(
        &self,
        pos: ArrayView1<'_, f64>,
        damping: f64,
    ) -> Result<ScalarCurvatureReport, SaddleError> {
        let pos_3d = self.validate_positions(pos)?;
        let metric = self.build_metric_at(pos, &pos_3d, damping, false)?;
        let sys = SystemView::new(
            &pos_3d,
            self.atomic_numbers.as_deref(),
            self.cell_spec,
            None,
        )
        .map_err(|e| SaddleError::Invalid(e.to_string()))?;
        metric
            .scalar_curvature(self.descriptor.as_ref(), &sys)
            .map_err(|e| SaddleError::Invalid(e.to_string()))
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

/// Default Tikhonov damping (`0.0`, dimensionless): selects closed-form
/// parameter-free Oracle Approximating Shrinkage (OAS; Chen-Wiesel-Eldar-Hero
/// 2010, Eq. 23).
const DEFAULT_DAMPING: f64 = 0.0;

/// Default uniform descriptor-space NEB spring constant (`5.0 eV/A^2`), used
/// when `energy_weighted_springs` is `false`.
const DEFAULT_SPRING_K: f64 = 5.0;

/// Default minimum spring constant (`1.0 eV/A^2`) for energy-weighted NEB
/// springs.
const DEFAULT_K_MIN: f64 = 1.0;

/// Default maximum spring constant (`10.0 eV/A^2`) for energy-weighted NEB
/// springs.
const DEFAULT_K_MAX: f64 = 10.0;

/// Default Cartesian trust radius (`0.25 A`) per descriptor-to-Cartesian
/// Riemannian pullback step.
const DEFAULT_TRUST_RADIUS: f64 = 0.25;

/// Default maximum per-atom Cartesian displacement norm (`0.15 A`) per
/// optimizer step (`Solver::set_atom_maxmove`).
const DEFAULT_MAX_MOVE: f64 = 0.15;

/// Default convergence tolerance (`1e-3 eV/A`) on the largest absolute
/// Cartesian NEB force component across interior images.
const DEFAULT_FORCE_TOL: f64 = 1e-3;

/// Default initial optimizer step (`0.05 A^2/eV` opening inverse-Hessian scale
/// for L-BFGS; `0.05` reduced time step for FIRE 2.0 integration).
const DEFAULT_STEP_SIZE: f64 = 0.05;

/// Configuration for Riemannian descriptor-space NEB ([`DescriptorBandSession`]).
#[derive(Clone, Debug)]
pub struct DescriptorMetricConfig {
    /// Tikhonov damping \(\lambda\) in \(G_\lambda = J^T J + \lambda I\).
    /// Setting `0.0` (default) selects closed-form parameter-free Oracle
    /// Approximating Shrinkage (OAS; Chen-Wiesel-Eldar-Hero 2010, Eq. 23).
    pub damping: f64,
    /// Descriptor-space tangent rule (`Simple`, `Improved`, or `Spline` not-a-knot cubic).
    pub tangent: TangentKind,
    /// Project descriptor-space tangents onto the realizable manifold subspace \(\operatorname{col}(J_i)\).
    pub manifold_tangent_projection: bool,
    /// Use energy-weighted descriptor-space spring constants between `k_min` and `k_max`.
    pub energy_weighted_springs: bool,
    /// Endpoint reference for energy-weighted descriptor springs (`HigherEndpoint` or `LowerEndpoint`).
    pub energy_reference: EnergyReference,
    /// Add Trygubenko-Wales (2004) doubly-nudged orthogonal descriptor spring force.
    pub doubly_nudged: bool,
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
            damping: DEFAULT_DAMPING,
            tangent: TangentKind::Improved,
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            energy_reference: EnergyReference::HigherEndpoint,
            doubly_nudged: false,
            spring_k: DEFAULT_SPRING_K,
            k_min: DEFAULT_K_MIN,
            k_max: DEFAULT_K_MAX,
            climbing_image: true,
            ci_trigger_force: f64::INFINITY,
            trust_radius: DEFAULT_TRUST_RADIUS,
            max_move: DEFAULT_MAX_MOVE,
            force_tol: DEFAULT_FORCE_TOL,
            remove_translation: true,
            step_size: DEFAULT_STEP_SIZE,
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

#[derive(Clone)]
struct EndpointCache {
    e_start: f64,
    e_end: f64,
    p_start: Array1<f64>,
    p_end: Array1<f64>,
}

#[derive(Clone)]
struct CachedEval {
    x: Array1<f64>,
    sum_energy: f64,
    forces: Array1<f64>,
    max_force: f64,
    energies: Vec<f64>,
    arc_lengths: Vec<f64>,
    ci_idx: Option<usize>,
    climbing_armed: bool,
    interior_jacs: Vec<Array2<f64>>,
}

fn build_descriptor_solver(
    config: &DescriptorMetricConfig,
    method: &Method,
    interior_dof: usize,
) -> Solver {
    let control = Control::default()
        .with_maxiter(usize::MAX)
        .with_gtol(0.0)
        .with_istep(config.step_size)
        .with_maxmove(None);
    let mut solver = Solver::new(method.clone(), control, interior_dof);
    solver.set_atom_maxmove(config.max_move);
    if matches!(method, Method::Lbfgs { .. }) {
        solver.set_accept(Accept::Step);
        solver.set_lbfgs_neb_guards(true);
    }
    solver
}

struct DescriptorBandState {
    descriptor: Arc<dyn Descriptor>,
    config: DescriptorMetricConfig,
    atomic_numbers: Option<Vec<u32>>,
    cell: Option<Cell>,
    cell_spec: CellSpec,
    frozen_coordinates: Vec<bool>,
    endpoints: Mutex<Option<EndpointCache>>,
    last_eval: Mutex<Option<CachedEval>>,
    rigid_ws: Mutex<RigidWorkspace>,
    scale_normalized_damping: bool,
}

impl DescriptorBandState {
    fn ensure_endpoints<S: BandSurface>(
        &self,
        surface: &S,
        positions: ArrayView2<'_, f64>,
    ) -> Result<EndpointCache, SaddleError> {
        if let Some(cached) = lock_guard(&self.endpoints).clone() {
            return Ok(cached);
        }
        let (n_images, n_dof) = positions.dim();
        let n_atoms = n_dof / 3;
        let mut ep_pos = Array2::<f64>::zeros((2, n_dof));
        ep_pos.row_mut(0).assign(&positions.row(0));
        ep_pos.row_mut(1).assign(&positions.row(n_images - 1));
        let mut ep_e = Array1::<f64>::zeros(2);
        let mut ep_g = Array2::<f64>::zeros((2, n_dof));
        surface.eval(ep_pos.view(), &mut ep_e, &mut ep_g)?;

        let eval_desc = |row: ArrayView1<'_, f64>| -> Result<Array1<f64>, SaddleError> {
            let pos: Vec<[f64; 3]> = (0..n_atoms)
                .map(|a| [row[3 * a], row[3 * a + 1], row[3 * a + 2]])
                .collect();
            let sys = SystemView::new(&pos, self.atomic_numbers.as_deref(), self.cell_spec, None)
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            let p = self
                .descriptor
                .compute(&sys)
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            Ok(Array1::from_vec(p))
        };

        let cache = EndpointCache {
            e_start: ep_e[0],
            e_end: ep_e[1],
            p_start: eval_desc(positions.row(0))?,
            p_end: eval_desc(positions.row(n_images - 1))?,
        };
        *lock_guard(&self.endpoints) = Some(cache.clone());
        Ok(cache)
    }

    fn assemble_interior<S: BandSurface>(
        &self,
        surface: &S,
        template_positions: ArrayView2<'_, f64>,
        x_interior: ArrayView1<'_, f64>,
        climbing_armed: bool,
    ) -> Result<CachedEval, SaddleError> {
        let (n_images, n_dof) = template_positions.dim();
        let n_int = n_images - 2;
        let n_atoms = n_dof / 3;
        let ep = self.ensure_endpoints(surface, template_positions)?;

        // Build full band view (endpoints fixed, interior from x_interior with frozen coords pinned).
        let mut band_pos = template_positions.to_owned();
        for idx in 0..n_int {
            let i = idx + 1;
            let base = idx * n_dof;
            for c in 0..n_dof {
                if !self.frozen_coordinates[c] {
                    band_pos[[i, c]] = x_interior[base + c];
                }
            }
        }

        // Evaluate surface ONLY on the n_int interior images (endpoints are cached).
        let mut int_e = Array1::<f64>::zeros(n_int);
        let mut int_g = Array2::<f64>::zeros((n_int, n_dof));
        surface.eval(
            band_pos.slice(s![1..(n_images - 1), ..]),
            &mut int_e,
            &mut int_g,
        )?;

        let mut energies = vec![0.0; n_images];
        energies[0] = ep.e_start;
        energies[n_images - 1] = ep.e_end;
        let mut sum_energy_acc = Sum2::new();
        for idx in 0..n_int {
            energies[idx + 1] = int_e[idx];
            sum_energy_acc.add(int_e[idx]);
        }
        let sum_energy = sum_energy_acc.value();

        // Evaluate descriptors p_i and analytic Jacobians J_i ONLY on interior images.
        let mut descs: Vec<Array1<f64>> = Vec::with_capacity(n_images);
        let mut interior_jacs: Vec<Array2<f64>> = Vec::with_capacity(n_int);
        descs.push(ep.p_start);
        for idx in 0..n_int {
            let row = band_pos.row(idx + 1);
            let pos: Vec<[f64; 3]> = (0..n_atoms)
                .map(|a| [row[3 * a], row[3 * a + 1], row[3 * a + 2]])
                .collect();
            let sys = SystemView::new(&pos, self.atomic_numbers.as_deref(), self.cell_spec, None)
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            let (p, j) = self
                .descriptor
                .compute_with_jacobian(&sys)
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            descs.push(Array1::from_vec(p));
            interior_jacs.push(j);
        }
        descs.push(ep.p_end);

        let d = descs[0].len();
        let unit_weights = Array1::<f64>::ones(d);
        let constraints = PullbackConstraints {
            frozen_coordinates: self.frozen_coordinates.clone(),
            rigid_group_labels: Vec::new(),
            remove_translation: self.config.remove_translation,
        };
        let n_free = self
            .frozen_coordinates
            .iter()
            .filter(|&&f| !f)
            .count()
            .max(1) as f64;
        let pbc = match self.cell_spec {
            CellSpec::Free => [false, false, false],
            CellSpec::Orthorhombic { periodic, .. } | CellSpec::Triclinic { periodic, .. } => {
                periodic
            }
        };
        let frozen_u8: Vec<u8> = self
            .frozen_coordinates
            .iter()
            .map(|&f| u8::from(f))
            .collect();
        let has_frozen = self.frozen_coordinates.iter().any(|&f| f);

        // Descriptor-space arc lengths & modular spring constants (Uniform or EnergyWeighted).
        let mut arc_lengths = Vec::with_capacity(n_images - 1);
        for i in 0..(n_images - 1) {
            let diff = &descs[i + 1] - &descs[i];
            arc_lengths.push(safe_norm(diff.view()));
        }
        let spring_ks = if self.config.energy_weighted_springs {
            let e_arr = Array1::from_vec(energies.clone());
            energy_weighted_constants_from(
                e_arr.view(),
                self.config.k_min,
                self.config.k_max,
                self.config.energy_reference,
            )
        } else {
            vec![self.config.spring_k; n_images - 1]
        };

        // Optional Makri-Ortner-Kermode (2019) not-a-knot cubic spline tangents in descriptor space.
        let desc_spline_tangents: Option<Vec<Array1<f64>>> =
            if self.config.tangent == TangentKind::Spline {
                let mut s_knots = vec![0.0_f64; n_images];
                let mut acc = 0.0_f64;
                for i in 1..n_images {
                    acc += arc_lengths[i - 1];
                    s_knots[i] = acc;
                }
                let mut strictly_inc = false;
                if acc.is_finite() && acc > TANGENT_NORM_FLOOR {
                    for v in &mut s_knots {
                        *v /= acc;
                    }
                    strictly_inc = s_knots.windows(2).all(|w| w[1] > w[0]);
                }
                if strictly_inc {
                    let mut p_mat = Array2::<f64>::zeros((n_images, d));
                    for (i, p) in descs.iter().enumerate() {
                        p_mat.row_mut(i).assign(p);
                    }
                    Spline::new(&s_knots, &p_mat, SplineEnds::NotAKnot)
                        .ok()
                        .map(|sp| {
                            s_knots
                                .iter()
                                .map(|&s| {
                                    sp.sample(s)
                                        .map(|smp| smp.first)
                                        .unwrap_or_else(|_| Array1::zeros(d))
                                })
                                .collect()
                        })
                } else {
                    None
                }
            } else {
                None
            };

        // Highest-energy interior image for optional climbing-image lock.
        let mut peak_idx = 1usize;
        for i in 2..(n_images - 1) {
            if energies[i] > energies[peak_idx] {
                peak_idx = i;
            }
        }
        let ci_idx = if self.config.climbing_image && climbing_armed {
            Some(peak_idx)
        } else {
            None
        };

        // Assemble Riemannian descriptor-space NEB forces on interior images.
        let mut forces = Array1::<f64>::zeros(n_int * n_dof);
        let mut max_force = 0.0f64;
        let mut rigid_ws = lock_guard(&self.rigid_ws);

        for (idx, j_mat) in interior_jacs.iter().enumerate().take(n_int) {
            let i = idx + 1;
            let dp_plus = &descs[i + 1] - &descs[i];
            let dp_minus = &descs[i] - &descs[i - 1];
            let e_prev = energies[i - 1];
            let e_curr = energies[i];
            let e_next = energies[i + 1];

            // Modular descriptor-space tangent: Simple, Improved (Henkelman-Jonsson), or Spline (Makri-Ortner-Kermode).
            let mut tau_p = match self.config.tangent {
                TangentKind::Simple => dp_plus.clone(),
                TangentKind::Spline => {
                    if let Some(ref sp_tans) = desc_spline_tangents {
                        let t = sp_tans[i].clone();
                        if safe_norm(t.view()) > TANGENT_NORM_FLOOR {
                            t
                        } else {
                            dp_plus.clone()
                        }
                    } else if e_next > e_curr && e_curr > e_prev {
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
                    }
                }
                TangentKind::Improved => {
                    if e_next > e_curr && e_curr > e_prev {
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
                    }
                }
            };
            let tau_p_norm = safe_norm(tau_p.view());
            if tau_p_norm > mach_eps() {
                tau_p /= tau_p_norm;
            }

            // Scale-normalized Tikhonov damping so G_lambda = J^T J + lambda_eff I has
            // descriptor-scale-invariant conditioning across SOAP, ACE, Morse, and InvDist.
            // `config.damping == 0.0` selects closed-form parameter-free OAS shrinkage
            // (Chen-Wiesel-Eldar-Hero 2010, Eq. 23) over the horizontal internal subspace.
            // The sample count is `oas_sample_count`: in a free cell,
            // `min(active rows, N(N-1)/2 - F(F-1)/2)`, with `F` the atoms whose
            // three coordinates are frozen. A periodic cell keeps the active-row count.
            let (eff_damping, oas_flat) = if self.config.damping == 0.0 {
                let free_cols: Vec<Vec<f64>> = (0..n_dof)
                    .filter(|&c| !self.frozen_coordinates[c])
                    .map(|c| j_mat.column(c).iter().copied().collect())
                    .collect();
                let k_col = free_cols.len();
                let k_horiz =
                    horizontal_dof_count(band_pos.row(i), self.cell.is_some(), has_frozen, k_col);
                let mut tr_a = 0.0_f64;
                let mut tr_a2 = 0.0_f64;
                for ci in 0..k_col {
                    let diag = dot2(&free_cols[ci], &free_cols[ci]).max(0.0);
                    tr_a += diag;
                    tr_a2 += diag * diag;
                    for cj in (ci + 1)..k_col {
                        let v = dot2(&free_cols[ci], &free_cols[cj]);
                        tr_a2 += 2.0 * v * v;
                    }
                }
                let mean_sv2 = (tr_a / (k_horiz as f64)).max(mach_eps());
                let row_thresh = mach_eps() * mean_sv2;
                let mut active_rows = 0usize;
                for r in 0..d {
                    let mut rn2 = 0.0_f64;
                    for c in 0..n_dof {
                        if !self.frozen_coordinates[c] {
                            let v = j_mat[[r, c]];
                            rn2 += v * v;
                        }
                    }
                    if rn2 > row_thresh {
                        active_rows += 1;
                    }
                }
                let n_samples = oas_sample_count(
                    active_rows,
                    n_atoms,
                    frozen_atom_count(&self.frozen_coordinates),
                    self.cell_spec.is_periodic(),
                );
                let rho = oas_shrinkage(tr_a, tr_a2, k_horiz, n_samples);
                // The divided ridge λ = (ρ/(1-ρ)) μ is the convex estimator
                // G = (1-ρ) A + ρ μ I written as (1-ρ)(A + λ I). That identity
                // holds only for ρ < 1. At the OAS clip ρ = 1 the same estimator
                // is G = μ I, which is the limit of the divided ridge, not
                // A + μ I. Images on a band with n_samples = k (three and four
                // atoms, where the free-cell distance count equals the internal
                // dimension) sit on both sides of the clip, so substituting
                // λ = μ makes the tangent, the spring and the fold weight jump.
                // The clip therefore takes the limit: descriptor spring and
                // descriptor-tangent weight vanish, and the fold guard keeps
                // the rigid-mode-free chord. Unclipped images keep λ = (ρ/(1-ρ)) μ.
                let flat = rho >= 1.0 - mach_eps();
                let ratio = if flat { 1.0 } else { rho / (1.0 - rho) };
                // Pullback damping stays finite. On the clip the fold weight
                // and the spring take the ρ → 1 limit below.
                (ratio * mean_sv2, flat)
            } else if self.scale_normalized_damping {
                let mut frob2 = Sum2::new();
                for c in 0..n_dof {
                    if !self.frozen_coordinates[c] {
                        for r in 0..d {
                            let v = j_mat[[r, c]];
                            frob2.add_prod(v, v);
                        }
                    }
                }
                (
                    self.config.damping * (frob2.value().max(0.0) / n_free).max(mach_eps()),
                    false,
                )
            } else {
                (self.config.damping, false)
            };
            let pb_cfg = PullbackConfig {
                damping: eff_damping,
                trust_radius: f64::MAX,
                length_scale: 1.0,
            };

            // Pull tangent into Cartesian space via G_lambda^{-1} J_i^T tau_p.
            let pb_tan = regularized_pullback(
                j_mat.view(),
                tau_p.view(),
                unit_weights.view(),
                None,
                &constraints,
                pb_cfg,
            )
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;

            // `dx = G^{-1} J^T tau_p` is already the Cartesian tangent.
            // `J dx` lies in col(J) and is not fed back into `tau_r`.
            let mut tau_r = pb_tan.step;
            let tau_r_norm = safe_norm(tau_r.view());
            if tau_r_norm > mach_eps() {
                tau_r /= tau_r_norm;
            }

            // Rigid-mode-free configuration-space Henkelman-Jónsson tangent `tau_int`
            // (E(3)-invariant Kabsch-aligned when `remove_translation` is enabled for
            // isolated molecules, `Cell::minimum_image` for periodic cells, or lab-frame
            // chords when rigid modes are not gauge symmetries) as a parameter-free
            // chart-fold safeguard.
            let (mut dr_plus, mut dr_minus) =
                if self.config.remove_translation && self.cell.is_none() && !has_frozen {
                    (
                        kabsch_aligned_delta(band_pos.row(i), band_pos.row(i + 1)),
                        -&kabsch_aligned_delta(band_pos.row(i), band_pos.row(i - 1)),
                    )
                } else {
                    let mut dp = &band_pos.row(i + 1) - &band_pos.row(i);
                    let mut dm = &band_pos.row(i) - &band_pos.row(i - 1);
                    if let Some(ref c) = self.cell {
                        c.minimum_image(&mut dp);
                        c.minimum_image(&mut dm);
                    }
                    (dp, dm)
                };
            for c in 0..n_dof {
                if self.frozen_coordinates[c] {
                    dr_plus[c] = 0.0;
                    dr_minus[c] = 0.0;
                }
            }
            let mut tau_int = if e_next > e_curr && e_curr > e_prev {
                dr_plus
            } else if e_prev > e_curr && e_curr > e_next {
                dr_minus
            } else {
                let de_max = (e_next - e_curr).abs().max((e_prev - e_curr).abs());
                let de_min = (e_next - e_curr).abs().min((e_prev - e_curr).abs());
                if e_next > e_prev {
                    &dr_plus * de_max + &dr_minus * de_min
                } else {
                    &dr_plus * de_min + &dr_minus * de_max
                }
            };
            if self.config.remove_translation {
                let pos_slice: Vec<f64> = band_pos.row(i).iter().copied().collect();
                let req = RigidRequest {
                    pos: &pos_slice,
                    masses: None,
                    mass_weighted_coords: false,
                    mass_metric: false,
                    mode: RigidMode::Auto,
                    pbc,
                    frozen: has_frozen.then_some(frozen_u8.as_slice()),
                    broken_translation: [false; 3],
                    broken_rotation: [false; 3],
                };
                if let Some(slice) = tau_int.as_slice_mut() {
                    rigid_ws.project(slice, &req);
                }
            }
            let tau_int_norm = safe_norm(tau_int.view());
            if tau_int_norm > mach_eps() {
                tau_int /= tau_int_norm;
            }

            if tau_r_norm <= mach_eps() {
                tau_r = tau_int;
            } else if tau_int_norm > mach_eps() {
                let dp_p_n = safe_norm(dp_plus.view());
                let dp_m_n = safe_norm(dp_minus.view());
                let cos_fold = if dp_p_n > mach_eps() && dp_m_n > mach_eps() {
                    safe_dot(dp_plus.view(), dp_minus.view()) / (dp_p_n * dp_m_n)
                } else {
                    -1.0
                };
                // Parameter-free chart-regularity weight combining three exact
                // geometric/spectral equipartition tests (zero tunable constants):
                //   1. Acute/obtuse descriptor chord fold guard: `fold_w = 1.0` for all
                //      smooth bends (`cos_fold >= 0`, angle <= pi/2), falling linearly
                //      as `1 + cos_fold` to `0.0` at a 180-deg hairpin symmetry fold.
                //   2. Tikhonov half-power crossover along `tau_r`:
                //      `phi = ||J_i tau_r||^2 / (||J_i tau_r||^2 + eff_damping)`.
                //      `reg_w = 1.0` whenever the descriptor Jacobian dominates
                //      regularization (`phi >= 1/2`), falling as `2 * phi` in the
                //      regularization-dominated chart nullspace.
                //   3. Rayleigh parallel-energy equipartition against the path chord:
                //      `psi = (tau_r . tau_int)^2 = cos^2(theta)`.
                //      `align_w = 1.0` whenever the parallel projection dominates the
                //      transverse projection (`psi >= 1/2`, i.e., `theta <= pi/4`),
                //      falling as `2 * psi` as `tau_r` rotates orthogonal to the band
                //      (preventing CI-NEB force reflection up a confining valley wall).
                // At all regular path points `w == 1.0` (100% pure Riemannian pullback).
                let fold_w = if cos_fold >= 0.0 {
                    1.0
                } else {
                    (1.0 + cos_fold).clamp(0.0, 1.0)
                };
                let j_tr = j_mat.dot(&tau_r);
                let j_tr_sq = safe_dot(j_tr.view(), j_tr.view()).max(0.0);
                // ρ → 1- sends φ → 0. The clip must take that limit, not the
                // φ of the λ = μ substitute.
                let phi_tik = if oas_flat {
                    0.0
                } else if j_tr_sq + eff_damping > 0.0 {
                    j_tr_sq / (j_tr_sq + eff_damping)
                } else {
                    0.0
                };
                let reg_w = (2.0 * phi_tik).clamp(0.0, 1.0);
                let dot_align = safe_dot(tau_r.view(), tau_int.view());
                let psi_align = dot_align * dot_align;
                let align_w = (2.0 * psi_align).clamp(0.0, 1.0);
                let w = fold_w * reg_w * align_w;
                if w < 1.0 {
                    let sign = if dot_align < 0.0 { -1.0 } else { 1.0 };
                    let blended = &tau_r * (sign * w) + &tau_int * (1.0 - w);
                    let b_norm = safe_norm(blended.view());
                    if b_norm > mach_eps() {
                        tau_r = blended / b_norm;
                    } else {
                        tau_r = tau_int;
                    }
                }
            }

            // Physical force F_i = -grad E_i (zeroed on frozen coordinates).
            let mut f_phys = -&int_g.row(idx);
            for c in 0..n_dof {
                if self.frozen_coordinates[c] {
                    f_phys[c] = 0.0;
                }
            }
            let f_dot_tau = safe_dot(f_phys.view(), tau_r.view());

            let f_total = if ci_idx == Some(i) {
                &f_phys - &(&tau_r * (2.0 * f_dot_tau))
            } else {
                let f_perp = &f_phys - &(&tau_r * f_dot_tau);
                let spring_mag =
                    spring_ks[i] * arc_lengths[i] - spring_ks[i - 1] * arc_lengths[i - 1];
                // Tangent-restricted metric-scaled parallel spring along tau_r:
                //   F_spring = [||J_i tau_r|| / (||J_i tau_r||^2 + lambda_eff)] * (k_+ d_+ - k_- d_-) * tau_r
                let j_tau = j_mat.dot(&tau_r);
                let j_tau_sq = safe_dot(j_tau.view(), j_tau.view()).max(0.0);
                let j_tau_norm = j_tau_sq.sqrt();
                // Divided-ridge spring. ρ → 1- sends it to 0; the λ = μ
                // substitute does not, so a clipped image jumps against a
                // neighbour whose ρ is only just below 1.
                let spring_cart = if oas_flat {
                    0.0
                } else {
                    spring_mag * j_tau_norm / (j_tau_sq + eff_damping)
                };
                let f_spring_par = &tau_r * spring_cart;
                if self.config.doubly_nudged {
                    // Trygubenko-Wales (2004) doubly-nudged orthogonal descriptor spring pulled back via G_lambda^{-1} J_i^T.
                    let f_spring_desc = &dp_plus * spring_ks[i] - &dp_minus * spring_ks[i - 1];
                    let dneb_pb = regularized_pullback(
                        j_mat.view(),
                        f_spring_desc.view(),
                        unit_weights.view(),
                        None,
                        &constraints,
                        pb_cfg,
                    )
                    .map_err(|e| SaddleError::Invalid(e.to_string()))?;
                    let f_dneb = dneb_component(dneb_pb.step.view(), tau_r.view(), f_perp.view());
                    &f_perp + &f_spring_par + &f_dneb
                } else {
                    &f_perp + &f_spring_par
                }
            };

            let base = idx * n_dof;
            for c in 0..n_dof {
                let val = if self.frozen_coordinates[c] {
                    0.0
                } else {
                    f_total[c]
                };
                forces[base + c] = val;
                max_force = max_force.max(val.abs());
            }
        }

        let eval = CachedEval {
            x: x_interior.to_owned(),
            sum_energy,
            forces,
            max_force,
            energies,
            arc_lengths,
            ci_idx,
            climbing_armed,
            interior_jacs,
        };
        *lock_guard(&self.last_eval) = Some(eval.clone());
        Ok(eval)
    }
}

/// Default L-BFGS curvature memory depth (`m = 10` secant pairs) for
/// [`DescriptorBandSession`], within the Nocedal-Wright standard memory window
/// \(m \in \lbrack 3, 20\rbrack\) (Nocedal and Wright, *Numerical
/// Optimization*, 2nd ed., Section 7.2).
const DEFAULT_BAND_LBFGS_MEMORY: usize = 10;

/// Riemannian descriptor-space NEB session.
///
/// Computes Henkelman–Jónsson tangents and energy-weighted springs in descriptor
/// space, projects tangents onto \(\operatorname{col}(J_i)\) to eliminate
/// off-manifold drift, pulls back spring and tangent vectors via
/// \(G_\lambda = J_i^T J_i + \lambda I\) (`rgdesc_core::regularized_pullback`),
/// removes rigid modes through [`rgmin::RigidWorkspace`], wraps periodic
/// chords via [`Cell::minimum_image`] (`minimage`), steps interior images
/// through [`rgmin::Solver`] (L-BFGS under `Accept::Step` by default, or any
/// [`rgmin::Method`] such as FIRE 2.0), and optionally retracts each interior
/// image displacement along the exact curvature-adaptive second-order
/// Levi-Civita geodesic ([`Self::with_geodesic_retraction`]).
pub struct DescriptorBandSession {
    state: DescriptorBandState,
    positions: Array2<f64>,
    energies: Vec<f64>,
    climbing_armed: bool,
    prev_ci_idx: Option<usize>,
    steps: usize,
    method: Method,
    solver: Solver,
    geodesic_retraction: bool,
    max_normal_curvature: f64,
    geodesic_clipped_steps: usize,
    last_lbfgs_h0: Option<f64>,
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
            || config.damping < 0.0
            || !config.max_move.is_finite()
            || config.max_move <= 0.0
            || !config.force_tol.is_finite()
            || config.force_tol <= 0.0
        {
            return Err(SaddleError::Invalid(
                "DescriptorMetricConfig damping must be finite and non-negative; max_move and force_tol must be finite and positive".into(),
            ));
        }
        let interior_dof = (n_images - 2) * n_dof;
        let method = Method::lbfgs_with_memory(DEFAULT_BAND_LBFGS_MEMORY);
        let solver = build_descriptor_solver(&config, &method, interior_dof);
        let state = DescriptorBandState {
            descriptor,
            config,
            atomic_numbers,
            cell_spec: cell_to_spec(cell.as_ref()),
            cell,
            frozen_coordinates: vec![false; n_dof],
            endpoints: Mutex::new(None),
            last_eval: Mutex::new(None),
            rigid_ws: Mutex::new(RigidWorkspace::new()),
            scale_normalized_damping: true,
        };
        Ok(Self {
            state,
            positions,
            energies: vec![0.0; n_images],
            climbing_armed: false,
            prev_ci_idx: None,
            steps: 0,
            method,
            solver,
            geodesic_retraction: false,
            max_normal_curvature: 0.0,
            geodesic_clipped_steps: 0,
            last_lbfgs_h0: None,
        })
    }

    /// Freeze specific atoms (`frozen_atoms[a] == true` locks all 3 Cartesian DOFs of atom `a`).
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] if `frozen_atoms.len() != n_atoms`.
    pub fn with_frozen_atoms(mut self, frozen_atoms: &[bool]) -> Result<Self, SaddleError> {
        let n_dof = self.positions.ncols();
        let n_atoms = n_dof / 3;
        if frozen_atoms.len() != n_atoms {
            return Err(SaddleError::Shape(format!(
                "frozen_atoms length ({}) must match n_atoms ({n_atoms})",
                frozen_atoms.len()
            )));
        }
        let mut mask = vec![false; n_dof];
        for (a, &f) in frozen_atoms.iter().enumerate() {
            if f {
                mask[3 * a] = true;
                mask[3 * a + 1] = true;
                mask[3 * a + 2] = true;
            }
        }
        self.state.frozen_coordinates = mask;
        *lock_guard(&self.state.last_eval) = None;
        Ok(self)
    }

    /// Set per-coordinate frozen mask (`frozen_coordinates.len() == 3 * n_atoms`).
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] if `frozen_coordinates.len() != 3 * n_atoms`.
    pub fn with_frozen_coordinates(
        mut self,
        frozen_coordinates: Vec<bool>,
    ) -> Result<Self, SaddleError> {
        let n_dof = self.positions.ncols();
        if frozen_coordinates.len() != n_dof {
            return Err(SaddleError::Shape(format!(
                "frozen_coordinates length ({}) must match n_dof ({n_dof})",
                frozen_coordinates.len()
            )));
        }
        self.state.frozen_coordinates = frozen_coordinates;
        *lock_guard(&self.state.last_eval) = None;
        Ok(self)
    }

    /// Select any [`rgmin::Method`] stepper (for example `Method::lbfgs_with_memory(10)`
    /// or `Method::fire(FireKind::V2)`).
    #[must_use]
    pub fn with_method(mut self, method: Method) -> Self {
        let (n_images, n_dof) = self.positions.dim();
        let interior_dof = (n_images - 2) * n_dof;
        self.solver = build_descriptor_solver(&self.state.config, &method, interior_dof);
        self.method = method;
        self.last_lbfgs_h0 = None;
        *lock_guard(&self.state.last_eval) = None;
        self
    }

    /// Configure L-BFGS history depth (`0` selects [`rgmin::FireKind::V2`]; default `10`).
    #[must_use]
    pub fn with_lbfgs_history(self, history: usize) -> Self {
        let method = if history > 0 {
            Method::lbfgs_with_memory(history)
        } else {
            Method::fire(FireKind::V2)
        };
        self.with_method(method)
    }

    /// Toggle scale-normalized Tikhonov damping `lambda_eff = lambda * tr(J^T J) / n_free`
    /// (enabled by default for uniform conditioning across SOAP, ACE, Morse, and InvDist).
    #[must_use]
    pub fn with_scale_normalized_damping(mut self, enabled: bool) -> Self {
        self.state.scale_normalized_damping = enabled;
        *lock_guard(&self.state.last_eval) = None;
        self
    }

    /// Enable or disable parameter-free curvature-adaptive second-order
    /// Levi-Civita geodesic step retraction on every interior image step
    /// (off by default to preserve byte-identical first-order trajectories).
    ///
    /// When enabled and the underlying descriptor provides exact second-order
    /// derivatives (`Descriptor::supports_second_order()`), each interior image
    /// displacement \(v\) is retracted via
    /// \[
    ///   R_x^{(2)}(t_{\mathrm{eff}} v_H)
    ///   = x + t_{\mathrm{eff}} v_H - \tfrac{1}{2} t_{\mathrm{eff}}^2 \Gamma(x)\lbrack v_H, v_H\rbrack,
    ///   \qquad
    ///   t_{\mathrm{eff}} = \min\!\big(1,\, 1/(\kappa_N \|v_H\|_{G_\lambda}),\, 2/\eta\big),
    /// \]
    /// keeping the band inside the smooth descriptor immersion curvature radius
    /// without tunable step caps.
    #[must_use]
    pub fn with_geodesic_retraction(mut self, enabled: bool) -> Self {
        self.geodesic_retraction = enabled;
        self
    }

    /// Whether curvature-adaptive geodesic step retraction is enabled on this session.
    #[must_use]
    pub fn geodesic_retraction_enabled(&self) -> bool {
        self.geodesic_retraction
    }

    /// Largest directional normal curvature \(\kappa_N\) observed across interior
    /// images during geodesic step retractions (`0.0` if no geodesic step has run).
    #[must_use]
    pub fn max_normal_curvature(&self) -> f64 {
        self.max_normal_curvature
    }

    /// Number of optimization steps on which at least one interior image had its
    /// step clipped by normal curvature, geodesic acceleration, or per-atom cap
    /// during geodesic retraction.
    #[must_use]
    pub fn geodesic_clipped_steps(&self) -> usize {
        self.geodesic_clipped_steps
    }

    /// Borrow current band positions (`[n_images, 3*n_atoms]`).
    #[must_use]
    pub fn positions(&self) -> ArrayView2<'_, f64> {
        self.positions.view()
    }

    /// Borrow most recent band energies (`[n_images]`, endpoints included).
    #[must_use]
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Number of images along the band (including fixed endpoints).
    #[must_use]
    pub fn n_images(&self) -> usize {
        self.positions.nrows()
    }

    /// Move interior image `image` to `position` (length `3 * n_atoms`).
    ///
    /// Frozen coordinates keep their values. The cached band evaluation and
    /// the optimizer history are dropped, since both refer to the geometry
    /// that was replaced.
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Shape`] for an endpoint, an index past the band
    /// or a position of the wrong length, and [`SaddleError::NonFinite`] for
    /// a NaN or infinite coordinate.
    pub fn set_image(
        &mut self,
        image: usize,
        position: ArrayView1<'_, f64>,
    ) -> Result<(), SaddleError> {
        let (n_images, n_dof) = self.positions.dim();
        if image == 0 || image + 1 >= n_images {
            return Err(SaddleError::Shape(
                "set_image moves interior images only".into(),
            ));
        }
        if position.len() != n_dof {
            return Err(SaddleError::Shape(format!(
                "set_image needs {n_dof} coordinates, got {}",
                position.len()
            )));
        }
        if position.iter().any(|v| !v.is_finite()) {
            return Err(SaddleError::NonFinite("set_image position"));
        }
        for c in 0..n_dof {
            if !self.state.frozen_coordinates[c] {
                self.positions[[image, c]] = position[c];
            }
        }
        *lock_guard(&self.state.last_eval) = None;
        self.solver =
            build_descriptor_solver(&self.state.config, &self.method, (n_images - 2) * n_dof);
        Ok(())
    }

    fn interior_flat(&self) -> Array1<f64> {
        let (n_images, n_dof) = self.positions.dim();
        let n_int = n_images - 2;
        let mut flat = Array1::zeros(n_int * n_dof);
        for idx in 0..n_int {
            flat.slice_mut(s![idx * n_dof..(idx + 1) * n_dof])
                .assign(&self.positions.row(idx + 1));
        }
        flat
    }

    fn scatter_interior(&mut self, x: ArrayView1<'_, f64>) {
        let (n_images, n_dof) = self.positions.dim();
        let n_int = n_images - 2;
        for idx in 0..n_int {
            let i = idx + 1;
            let base = idx * n_dof;
            for c in 0..n_dof {
                if !self.state.frozen_coordinates[c] {
                    self.positions[[i, c]] = x[base + c];
                }
            }
        }
    }

    fn zero_frozen_interior(&self, v: &mut Array1<f64>) {
        let (n_images, n_dof) = self.positions.dim();
        let n_int = n_images - 2;
        for idx in 0..n_int {
            let base = idx * n_dof;
            for (c, &frozen) in self.state.frozen_coordinates.iter().enumerate() {
                if frozen {
                    v[base + c] = 0.0;
                }
            }
        }
    }

    /// Retract a proposed interior tangent displacement `dx` rooted at base
    /// point `x_old` along the per-image curvature-adaptive second-order
    /// Levi-Civita geodesic \(R_{x_{\mathrm{old}}}^{(2)}(t_{\mathrm{eff}} v_H)\).
    ///
    /// # Base-point invariant
    ///
    /// Callers must pass `interior_jacs` evaluated at `x_old` (not at any
    /// trial endpoint) so that \(Z(x_{\mathrm{old}})\), \(J(x_{\mathrm{old}})\),
    /// \(G_\lambda(x_{\mathrm{old}})\), and \(D^2\Phi(x_{\mathrm{old}})\) all
    /// share the exact base point required for \(\operatorname{Exp}_{x_{\mathrm{old}}}(t_{\mathrm{eff}} v_H)\).
    fn retract_interior_displacement(
        &mut self,
        x_old: ArrayView1<'_, f64>,
        dx: ArrayView1<'_, f64>,
        interior_jacs: &[Array2<f64>],
    ) -> Result<Array1<f64>, SaddleError> {
        let (n_images, n_dof) = self.positions.dim();
        let n_int = n_images - 2;
        let n_atoms = n_dof / 3;
        if interior_jacs.len() != n_int {
            return Err(SaddleError::Shape(format!(
                "cached interior Jacobians ({}) do not match interior image count ({n_int})",
                interior_jacs.len()
            )));
        }
        if n_int == 0 {
            return Ok(x_old.to_owned());
        }

        let d = interior_jacs[0].nrows();
        let unit_weights = Array1::<f64>::ones(d);
        let damping = self.state.config.damping;
        // `damping == 0` builds the convex OAS metric
        // `(1-ρ) J_Z^T J_Z + ρ μ I`, which is `μ I` at the clip. Unit-trace
        // scaling applies only to an explicit positive damping.
        let use_unit_trace = damping > 0.0 && self.state.scale_normalized_damping;
        let remove_rigid = self.state.config.remove_translation;
        let max_move = self.state.config.max_move;

        let mut x_new = x_old.to_owned();
        let mut any_clipped = false;
        let mut step_max_kappa = 0.0_f64;

        for (idx, j_mat) in interior_jacs.iter().enumerate() {
            let base = idx * n_dof;
            let x_i = x_old.slice(s![base..base + n_dof]);
            let mut dx_i = vec![0.0_f64; n_dof];
            for (c, (&frozen, dst)) in self
                .state
                .frozen_coordinates
                .iter()
                .zip(dx_i.iter_mut())
                .enumerate()
            {
                if !frozen {
                    *dst = dx[base + c];
                }
            }
            if blue_norm2(&dx_i) == 0.0 {
                continue;
            }

            let pos_3d: Vec<[f64; 3]> = (0..n_atoms)
                .map(|a| [x_i[3 * a], x_i[3 * a + 1], x_i[3 * a + 2]])
                .collect();
            let sys = SystemView::new(
                &pos_3d,
                self.state.atomic_numbers.as_deref(),
                self.state.cell_spec,
                None,
            )
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            let z_basis = build_horizontal_basis(
                x_i,
                self.state.cell_spec,
                &self.state.frozen_coordinates,
                remove_rigid,
            )?;
            let metric = PullbackMetric::from_jacobian_with_basis(
                j_mat.view(),
                unit_weights.view(),
                z_basis,
                self.state.frozen_coordinates.clone(),
                damping,
                use_unit_trace,
                GramPrecision::AdaptiveCompensated,
                n_atoms,
                frozen_atom_count(&self.state.frozen_coordinates),
                self.state.cell_spec.is_periodic(),
            )
            .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            let retract = metric
                .curvature_adaptive_geodesic_retraction(self.state.descriptor.as_ref(), &sys, &dx_i)
                .map_err(|e| SaddleError::Invalid(e.to_string()))?;
            if retract.kappa_normal.is_finite() {
                step_max_kappa = step_max_kappa.max(retract.kappa_normal);
            }

            let mut clipped = retract.clipped_by_curvature;
            let mut disp = retract.retraction.displacement;

            // Exact quadratic-vertex safeguard: at the acceleration bound
            // t_eff * eta == 2, if the quadratic Christoffel correction cancels
            // or reverses the linear horizontal step (align_g <= 0), halve the
            // geodesic scale to the exact vertex s* = 1/2 of s - s^2:
            //   t' = (1/2) t_eff  =>  R_x^{(2)}(t' v_H) - x
            //     = (1/2)(t_eff v_H) - (1/2)(1/2)^2 (t_eff^2 Gamma[v_H, v_H])
            //     = 0.5 * sv - 0.125 * sg,
            // guaranteeing <R_x^{(2)}(t' v_H) - x, sv>_G >= (1/4) ||sv||_G^2 > 0
            // with zero extra derivative evaluations (0.5 = 2^-1 and 0.125 = 2^-3
            // are exact binary64 powers of two).
            if retract.retraction.velocity_metric_norm > 0.0 {
                let align_g = metric
                    .metric_inner(&disp, &retract.retraction.horizontal_velocity)
                    .map_err(|e| SaddleError::Invalid(e.to_string()))?;
                if !align_g.is_finite() || align_g <= 0.0 {
                    for ((dst, &frozen), (&sv, &sg)) in disp
                        .iter_mut()
                        .zip(self.state.frozen_coordinates.iter())
                        .zip(
                            retract
                                .retraction
                                .horizontal_velocity
                                .iter()
                                .zip(retract.retraction.christoffel_term.iter()),
                        )
                    {
                        *dst = if frozen { 0.0 } else { 0.5 * sv - 0.125 * sg };
                    }
                    clipped = true;
                }
            }

            let atom_max = max_atom_displacement_norm(ArrayView1::from(disp.as_slice()));
            if atom_max > max_move {
                let scale = max_move / atom_max;
                for v in &mut disp {
                    *v *= scale;
                }
                clipped = true;
            }
            if clipped {
                any_clipped = true;
            }

            for (c, (&frozen, &dv)) in self
                .state
                .frozen_coordinates
                .iter()
                .zip(disp.iter())
                .enumerate()
            {
                if !frozen {
                    x_new[base + c] = x_i[c] + dv;
                }
            }
        }

        self.max_normal_curvature = self.max_normal_curvature.max(step_max_kappa);
        if any_clipped {
            self.geodesic_clipped_steps += 1;
        }
        Ok(x_new)
    }

    /// Take one Riemannian descriptor-space NEB step on `surface` via [`rgmin::Solver`].
    ///
    /// # Errors
    ///
    /// Propagates surface evaluation errors or non-finite descriptor / pullback failures.
    pub fn step<S: BandSurface>(
        &mut self,
        surface: &S,
    ) -> Result<DescriptorBandReport, SaddleError> {
        let (n_images, n_dof) = self.positions.dim();
        let interior_dof = (n_images - 2) * n_dof;
        let x_old = self.interior_flat();

        // Ensure cached evaluation at current x with current climbing_armed state.
        let mut curr = {
            let cached = lock_guard(&self.state.last_eval).clone();
            match cached {
                Some(ev) if ev.x == x_old && ev.climbing_armed == self.climbing_armed => ev,
                _ => self.state.assemble_interior(
                    surface,
                    self.positions.view(),
                    x_old.view(),
                    self.climbing_armed,
                )?,
            }
        };

        // Arm climbing image when force gate is crossed; re-evaluate with CI active if newly armed.
        if self.state.config.climbing_image
            && !self.climbing_armed
            && curr.max_force <= self.state.config.ci_trigger_force
        {
            self.climbing_armed = true;
            curr =
                self.state
                    .assemble_interior(surface, self.positions.view(), x_old.view(), true)?;
        }

        self.energies.clone_from(&curr.energies);
        if curr.max_force <= self.state.config.force_tol {
            return Ok(DescriptorBandReport {
                steps: self.steps,
                converged: true,
                max_force: curr.max_force,
                energies: curr.energies,
                descriptor_arc_lengths: curr.arc_lengths,
                climbing_index: curr.ci_idx,
            });
        }

        // Reset rgmin solver history whenever climbing image arms or switches peak bead,
        // because climbing-image force reflection discontinuously changes the force field.
        if curr.ci_idx != self.prev_ci_idx {
            self.solver = build_descriptor_solver(&self.state.config, &self.method, interior_dof);
            self.last_lbfgs_h0 = None;
            self.prev_ci_idx = curr.ci_idx;
        }

        let use_geodesic =
            self.geodesic_retraction && self.state.descriptor.supports_second_order();

        let after = if use_geodesic && matches!(self.method, Method::Lbfgs { .. }) {
            // Propose L-BFGS tangent displacement with NEB guards, retract along
            // the curvature-adaptive second-order Levi-Civita geodesic before
            // evaluating the surface, and push the exact retracted secant pair.
            let grad_old = -&curr.forces;
            let mut dir = self
                .solver
                .search_direction(grad_old.view())
                .map_err(|e| SaddleError::Solver(e.to_string()))?;
            self.zero_frozen_interior(&mut dir);

            let slope = safe_dot(dir.view(), grad_old.view());
            let atom_max_dir = max_atom_displacement_norm(dir.view());
            let wrong_angle = !slope.is_finite() || slope >= 0.0 || !atom_max_dir.is_finite();
            let too_far =
                self.solver.pair_count() > 0 && atom_max_dir >= self.state.config.max_move;
            if wrong_angle || too_far {
                let reset_scale = self
                    .last_lbfgs_h0
                    .filter(|&h| h.is_finite() && h > 0.0)
                    .unwrap_or(self.state.config.step_size);
                self.solver.forget();
                self.last_lbfgs_h0 = None;
                dir = if wrong_angle {
                    self.solver
                        .search_direction(grad_old.view())
                        .map_err(|e| SaddleError::Solver(e.to_string()))?
                } else {
                    grad_old.mapv(|g| -reset_scale * g)
                };
                self.zero_frozen_interior(&mut dir);
            }

            let capped_atom = max_atom_displacement_norm(dir.view());
            if capped_atom > self.state.config.max_move {
                dir *= self.state.config.max_move / capped_atom;
            }

            let x_retracted =
                self.retract_interior_displacement(x_old.view(), dir.view(), &curr.interior_jacs)?;
            let after = self.state.assemble_interior(
                surface,
                self.positions.view(),
                x_retracted.view(),
                self.climbing_armed,
            )?;
            self.scatter_interior(x_retracted.view());
            self.steps += 1;

            let s = &x_retracted - &x_old;
            let grad_new = -&after.forces;
            let y = &grad_new - &grad_old;
            let sy = safe_dot(s.view(), y.view());
            let yy = safe_dot(y.view(), y.view());
            let sn = safe_norm(s.view());
            let yn = yy.max(0.0).sqrt();
            if sy.is_finite()
                && yy.is_finite()
                && sy > mach_eps() * sn * yn
                && yy > 0.0
                && self.solver.push_pair(s.view(), y.view())
            {
                self.last_lbfgs_h0 = Some(sy / yy);
            } else {
                self.solver.forget();
                self.last_lbfgs_h0 = None;
            }
            self.solver.forget_evaluation();
            after
        } else {
            let mut x = x_old.clone();
            let climbing_armed = self.climbing_armed;
            let err_slot: Mutex<Option<SaddleError>> = Mutex::new(None);
            let template_pos = self.positions.view();
            let state = &self.state;
            let stepped = {
                let eval = |query: ArrayView1<f64>| {
                    if let Some(ev) = lock_guard(&state.last_eval).as_ref()
                        && ev.x == query
                        && ev.climbing_armed == climbing_armed
                    {
                        return (ev.sum_energy, -&ev.forces);
                    }
                    match state.assemble_interior(surface, template_pos, query, climbing_armed) {
                        Ok(ev) => (ev.sum_energy, -&ev.forces),
                        Err(err) => {
                            let mut slot = lock_guard(&err_slot);
                            if slot.is_none() {
                                *slot = Some(err);
                            }
                            (f64::INFINITY, Array1::zeros(interior_dof))
                        }
                    }
                };
                crate::solver_step_dyn(&mut self.solver, interior_dof, &mut x, &eval)
            };
            if let Some(err) = lock_guard(&err_slot).take() {
                *lock_guard(&self.state.last_eval) = None;
                return Err(err);
            }
            stepped.map_err(|e| SaddleError::Solver(e.to_string()))?;

            if use_geodesic {
                // Base-point invariant: `dx = x - x_old` is a tangent vector at
                // `x_old`, so `Exp_{x_old}(dx)` requires the Jacobian `J(x_old)`
                // captured in owned `curr.interior_jacs` prior to `solver.step`
                // (even if the oracle overwrote `self.state.last_eval` at a
                // trial point during `solver.step`).
                let dx = &x - &x_old;
                let retracted = match self.retract_interior_displacement(
                    x_old.view(),
                    dx.view(),
                    &curr.interior_jacs,
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        *lock_guard(&self.state.last_eval) = None;
                        self.solver.forget_evaluation();
                        return Err(err);
                    }
                };
                if retracted != x {
                    x = retracted;
                    self.solver.forget_evaluation();
                }
            }

            // Enforce frozen coordinates and write updated interior positions.
            self.scatter_interior(x.view());
            self.steps += 1;

            let x_after = self.interior_flat();
            let cached = lock_guard(&self.state.last_eval).clone();
            match cached {
                Some(ev) if ev.x == x_after && ev.climbing_armed == self.climbing_armed => ev,
                // If the step was rejected or collapsed back onto `x_old`,
                // restore `curr` into `last_eval` so no rejected trial cache
                // lingers and no redundant surface/Jacobian eval is needed.
                _ if x_after == curr.x && curr.climbing_armed == self.climbing_armed => {
                    *lock_guard(&self.state.last_eval) = Some(curr.clone());
                    curr
                }
                _ => self.state.assemble_interior(
                    surface,
                    self.positions.view(),
                    x_after.view(),
                    self.climbing_armed,
                )?,
            }
        };

        if self.state.config.climbing_image
            && !self.climbing_armed
            && after.max_force <= self.state.config.ci_trigger_force
        {
            self.climbing_armed = true;
        }
        self.energies.clone_from(&after.energies);
        let converged = after.max_force <= self.state.config.force_tol
            && (!self.state.config.climbing_image || after.ci_idx.is_some());

        Ok(DescriptorBandReport {
            steps: self.steps,
            converged,
            max_force: after.max_force,
            energies: after.energies,
            descriptor_arc_lengths: after.arc_lengths,
            climbing_index: after.ci_idx,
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

    /// Construct from an explicit [`MorsePairConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if the Morse-pair configuration is invalid.
    pub fn from_morse_pair(
        cfg: MorsePairConfig,
        metric: DescriptorMetricConfig,
    ) -> Result<Self, SaddleError> {
        let desc =
            MorsePairDescriptor::new(cfg).map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Ok(Self {
            descriptor: Arc::new(desc),
            metric,
        })
    }

    /// Construct from an explicit [`InverseDistanceConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if the inverse-distance configuration is invalid.
    pub fn from_inv_dist(
        cfg: InverseDistanceConfig,
        metric: DescriptorMetricConfig,
    ) -> Result<Self, SaddleError> {
        let desc = InverseDistanceDescriptor::new(cfg);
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
    #[cfg(feature = "descriptor")]
    pub fn from_capnp_bytes(
        bytes: &[u8],
        metric: DescriptorMetricConfig,
    ) -> Result<Self, SaddleError> {
        let resolved = from_capnp_bytes(bytes).map_err(|e| SaddleError::Invalid(e.to_string()))?;
        Self::from_resolved(resolved, metric)
    }

    /// Construct from a strongly typed [`ResolvedDescriptorConf`].
    ///
    /// # Errors
    ///
    /// Returns [`SaddleError::Invalid`] if descriptor construction fails.
    #[cfg(feature = "descriptor")]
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

    /// Three atoms have `N(N-1)/2 = 3N-6`, so free-cell OAS clips ρ to 1.
    /// The divided ridge's limit (no descriptor spring, chord tangent) must
    /// still converge. An explicit positive damping never enters this branch.
    #[test]
    fn oas_clip_limit_converges_three_atom_soap_band() {
        let n_img = 7usize;
        let mut init = Array2::<f64>::zeros((n_img, 9));
        for i in 0..n_img {
            let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
            init[[i, 0]] = 0.58 + 1.65 * theta.cos();
            init[[i, 1]] = 1.65 * theta.sin();
            init[[i, 6]] = 1.16;
        }
        let desc: Arc<dyn Descriptor> = Arc::new(
            SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
                aggregation: rgdesc_core::Aggregation::PerAtom,
                ..Default::default()
            })
            .unwrap(),
        );
        let metric = DescriptorMetricConfig {
            damping: 0.0,
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            climbing_image: true,
            ci_trigger_force: 1.0,
            force_tol: 5e-2,
            max_move: 0.08,
            step_size: 0.03,
            remove_translation: true,
            ..Default::default()
        };
        let mut sess = DescriptorBandSession::new(desc, metric, init, Some(vec![1, 6, 7]), None)
            .unwrap()
            .with_lbfgs_history(10);
        let rep = sess.run(&HcnIsomerSurface, 400).unwrap();
        assert!(
            rep.converged,
            "OAS clip limit failed: steps={} max_force={}",
            rep.steps, rep.max_force
        );
    }

    use crate::geodesic::{GeodesicConfig, geodesic_path};

    #[test]
    fn frozen_atoms_shrink_the_band_sample_count_and_morse_stays_put() {
        let mut mask = vec![false; 18];
        assert_eq!(frozen_atom_count(&mask), 0);
        mask[0] = true;
        assert_eq!(
            frozen_atom_count(&mask),
            0,
            "one coordinate is not a frozen atom"
        );
        for slot in &mut mask[..6] {
            *slot = true;
        }
        assert_eq!(frozen_atom_count(&mask), 2);
        assert_eq!(oas_sample_count(10_000, 6, 0, false), 15);
        assert_eq!(oas_sample_count(10_000, 6, 2, false), 14);
        assert_eq!(oas_sample_count(15, 6, 0, false), 15);
        assert_eq!(oas_sample_count(14, 6, 2, false), 14);
        // A Morse chart has one row per pair. With no frozen atoms the cap is
        // that row count, so the stored rho matches the active-row formula.
        let pos = [
            [0.00, 0.00, 0.00],
            [1.10, 0.15, -0.05],
            [-0.40, 1.25, 0.20],
            [0.30, -0.55, 1.40],
        ];
        let n_atoms = pos.len();
        let flat: Vec<f64> = pos.iter().flat_map(|p| *p).collect();
        let opt = DescriptorSpaceOptimizer::from_morse_pair(
            MorsePairConfig::default(),
            DescriptorMetricConfig::default(),
        )
        .unwrap();
        let chart = opt.chart(n_atoms, None, None).unwrap();
        let metric = chart
            .pullback_metric(ArrayView1::from(&flat), 0.0, false)
            .unwrap();
        let jz = metric.reduced_jacobian();
        let (d, k) = jz.dim();
        assert_eq!(d, n_atoms * (n_atoms - 1) / 2);
        let mut cols = Vec::with_capacity(k);
        for c in 0..k {
            cols.push(jz.column(c).to_vec());
        }
        let mut tr = Sum2::new();
        let mut tr2 = Sum2::new();
        for i in 0..k {
            let diag = dot2(&cols[i], &cols[i]).max(0.0);
            tr.add(diag);
            tr2.add_prod(diag, diag);
            for j in (i + 1)..k {
                let v = dot2(&cols[i], &cols[j]);
                tr2.add_prod(2.0 * v, v);
            }
        }
        let tr = tr.value();
        let tr2 = tr2.value();
        let mean = tr / (k as f64);
        let thresh = mach_eps() * mean.max(0.0);
        let mut active = 0usize;
        for r in 0..d {
            let mut rn2 = 0.0_f64;
            for c in 0..k {
                let v = jz[[r, c]];
                rn2 += v * v;
            }
            if rn2 > thresh {
                active += 1;
            }
        }
        assert!(active <= d);
        let n_samples = oas_sample_count(active, n_atoms, 0, false);
        assert_eq!(n_samples, active, "Morse cap must not bind");
        let rho_cap = oas_shrinkage(tr, tr2, k, n_samples);
        let rho_rows = oas_shrinkage(tr, tr2, k, active);
        let got = metric.oas_rho().unwrap();
        assert!((got - rho_cap).abs() <= 1e-9, "{got} vs {rho_cap}");
        assert!((rho_cap - rho_rows).abs() <= 1e-12);
    }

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
                let r = (hx * hx + hy * hy + mach_eps()).sqrt();
                let dr = r - r0;
                e += 8.0 * dr * dr + 1.5 * (-2.0 * hx * hx).exp() + 10.0 * hz * hz;
                let de_dr = 16.0 * dr;
                gradients[[i, 0]] += de_dr * (hx / r) + 1.5 * (-4.0 * hx) * (-2.0 * hx * hx).exp();
                gradients[[i, 1]] += de_dr * (hy / r);
                gradients[[i, 2]] += 20.0 * hz;

                energies[i] = e;
            }
            Ok(())
        }
    }

    #[test]
    fn descriptor_chart_geodesic_and_riemannian_band_converge_hcn_saddle() {
        let soap_cfg = SoapConfig {
            cutoff: 5.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: rgdesc_core::Aggregation::PerAtom,
            ..Default::default()
        };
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
        let opt = DescriptorSpaceOptimizer::from_soap(soap_cfg, metric).unwrap();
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
        let gcfg = GeodesicConfig::default()
            .with_max_sweeps(3)
            .with_max_iterations(10)
            .with_max_images(n_img)
            .with_bound_samples(4);
        let (geo_path, geo_rep) =
            geodesic_path(init.view(), &chart, &gcfg).expect("SOAP geodesic_path should succeed");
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

    impl crate::minmode::PointSurface for HcnIsomerSurface {
        fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
            let row = x.to_owned().insert_axis(ndarray::Axis(0));
            let mut energy = Array1::<f64>::zeros(1);
            let mut gradient = Array2::<f64>::zeros((1, x.len()));
            BandSurface::eval(self, row.view(), &mut energy, &mut gradient)?;
            Ok((energy[0], gradient.row(0).to_owned()))
        }
    }

    fn hcn_soap_optimizer() -> (DescriptorSpaceOptimizer, Array2<f64>) {
        let soap_cfg = SoapConfig {
            cutoff: 5.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: rgdesc_core::Aggregation::PerAtom,
            ..Default::default()
        };
        let metric = DescriptorMetricConfig {
            damping: 0.0,
            energy_weighted_springs: true,
            climbing_image: true,
            ci_trigger_force: 1.0,
            force_tol: 5e-3,
            max_move: 0.08,
            step_size: 0.02,
            remove_translation: false,
            ..Default::default()
        };
        let n_img = 7usize;
        let mut init = Array2::<f64>::zeros((n_img, 9));
        for i in 0..n_img {
            let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
            init[[i, 0]] = 0.58 + 1.65 * theta.cos();
            init[[i, 1]] = 1.65 * theta.sin() + 0.25 * (theta.sin()).powi(2);
            init[[i, 6]] = 1.16;
        }
        (
            DescriptorSpaceOptimizer::from_soap(soap_cfg, metric).unwrap(),
            init,
        )
    }

    #[test]
    fn metric_ocineb_reaches_the_hcn_saddle() {
        use crate::descriptor_ocineb::{DescriptorOcinebConfig, DescriptorOcinebSession};
        use crate::ocineb::OcinebStatus;

        let (opt, init) = hcn_soap_optimizer();
        let z = Some(vec![1u32, 6, 7]);
        let band = opt.build_band(init, z.clone(), None).unwrap();
        let chart = opt.chart(3, z, None).unwrap();
        let config = DescriptorOcinebConfig::default().with_force_tol(5e-3);
        let mut session = DescriptorOcinebSession::new(band, chart, config).unwrap();
        let report = session.run(&HcnIsomerSurface, 800).unwrap();
        assert_eq!(
            report.status,
            OcinebStatus::Converged,
            "metric OCI-NEB did not converge: max_force={}, steps={}",
            report.max_force,
            report.iteration
        );
        let peak = session
            .energies()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (peak - 1.5).abs() < 2e-2,
            "the climbing image missed the saddle energy 1.5: got {peak}"
        );
    }

    #[test]
    fn descriptor_band_supports_modular_tangents_springs_and_dneb() {
        let soap_cfg = SoapConfig {
            cutoff: 4.5,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: rgdesc_core::Aggregation::PerAtom,
            ..Default::default()
        };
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

        let variants = [
            (TangentKind::Simple, EnergyReference::HigherEndpoint, false),
            (TangentKind::Spline, EnergyReference::HigherEndpoint, false),
            (TangentKind::Improved, EnergyReference::LowerEndpoint, false),
            (TangentKind::Improved, EnergyReference::HigherEndpoint, true),
        ];
        for (tangent, energy_reference, doubly_nudged) in variants {
            let metric = DescriptorMetricConfig {
                damping: 1e-3,
                tangent,
                manifold_tangent_projection: true,
                energy_weighted_springs: true,
                energy_reference,
                doubly_nudged,
                climbing_image: true,
                ci_trigger_force: 1.0,
                force_tol: 5e-3,
                max_move: 0.08,
                step_size: 0.02,
                remove_translation: false,
                ..Default::default()
            };
            let opt = DescriptorSpaceOptimizer::from_soap(soap_cfg.clone(), metric).unwrap();
            let mut sess = opt.build_band(init.clone(), z.clone(), None).unwrap();
            let rep = sess.run(&HcnIsomerSurface, 800).unwrap();
            assert!(
                rep.converged,
                "variant ({tangent:?}, {energy_reference:?}, dneb={doubly_nudged}) failed: max_f={}",
                rep.max_force
            );
            let peak_e = rep
                .energies
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                (peak_e - 1.5).abs() < 3e-2,
                "variant ({tangent:?}, {energy_reference:?}, dneb={doubly_nudged}) saddle={peak_e}"
            );
        }
    }

    #[test]
    fn descriptor_band_oas_and_rotation_invariance_0_to_180_deg() {
        let soap_cfg = SoapConfig {
            cutoff: 5.0,
            max_radial: 3,
            max_angular: 2,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: rgdesc_core::Aggregation::PerAtom,
            ..Default::default()
        };
        let metric = DescriptorMetricConfig {
            damping: 0.0, // Parameter-free OAS shrinkage
            manifold_tangent_projection: true,
            energy_weighted_springs: true,
            climbing_image: true,
            ci_trigger_force: 1.0,
            force_tol: 5e-3,
            max_move: 0.08,
            step_size: 0.02,
            remove_translation: true,
            ..Default::default()
        };
        let opt = DescriptorSpaceOptimizer::from_soap(soap_cfg, metric).unwrap();
        let z = Some(vec![1u32, 6, 7]);
        let n_img = 5usize;
        let mut base = Array2::<f64>::zeros((n_img, 9));
        for i in 0..n_img {
            let theta = std::f64::consts::PI * (1.0 - (i as f64) / ((n_img - 1) as f64));
            base[[i, 0]] = 0.58 + 1.65 * theta.cos();
            base[[i, 1]] = 1.65 * theta.sin() + 0.25 * (theta.sin()).powi(2);
            base[[i, 2]] = 0.1 * theta.sin();
            base[[i, 3]] = 0.0;
            base[[i, 6]] = 1.16;
        }

        // Assemble reference forces on unrotated band using an E(3)-invariant Morse pair surface.
        struct MorseSurface;
        impl BandSurface for MorseSurface {
            fn eval(
                &self,
                positions: ArrayView2<'_, f64>,
                energies: &mut Array1<f64>,
                gradients: &mut Array2<f64>,
            ) -> Result<(), SaddleError> {
                let r0 = [1.07, 2.23, 1.16];
                let pairs = [(0usize, 1usize, r0[0]), (0, 2, r0[1]), (1, 2, r0[2])];
                gradients.fill(0.0);
                for img in 0..positions.nrows() {
                    let mut e = 0.0;
                    for &(a, b, re) in &pairs {
                        let dx = positions[[img, 3 * a]] - positions[[img, 3 * b]];
                        let dy = positions[[img, 3 * a + 1]] - positions[[img, 3 * b + 1]];
                        let dz = positions[[img, 3 * a + 2]] - positions[[img, 3 * b + 2]];
                        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(constraint_eps());
                        let ex = (-1.6 * (r - re)).exp();
                        e += (1.0 - ex).powi(2);
                        let de_dr = 3.2 * (1.0 - ex) * ex;
                        for (k, d) in [dx, dy, dz].into_iter().enumerate() {
                            gradients[[img, 3 * a + k]] += de_dr * d / r;
                            gradients[[img, 3 * b + k]] -= de_dr * d / r;
                        }
                    }
                    energies[img] = e;
                }
                Ok(())
            }
        }

        let base_sess = opt.build_band(base.clone(), z.clone(), None).unwrap();
        let x_int = base_sess.interior_flat();
        let ref_eval = base_sess
            .state
            .assemble_interior(&MorseSurface, base.view(), x_int.view(), false)
            .unwrap();

        // Rotate endpoint B by 30, 60, 90, 120, 180 deg around z and translate by (3, -2, 5).
        for deg in [30.0_f64, 60.0, 90.0, 120.0, 180.0] {
            let rad = deg.to_radians();
            let (c, s) = (rad.cos(), rad.sin());
            let mut rot = base.clone();
            let last = n_img - 1;
            for a in 0..3 {
                let x = base[[last, 3 * a]];
                let y = base[[last, 3 * a + 1]];
                let zc = base[[last, 3 * a + 2]];
                rot[[last, 3 * a]] = c * x - s * y + 3.0;
                rot[[last, 3 * a + 1]] = s * x + c * y - 2.0;
                rot[[last, 3 * a + 2]] = zc + 5.0;
            }
            let rot_sess = opt.build_band(rot.clone(), z.clone(), None).unwrap();
            let rot_eval = rot_sess
                .state
                .assemble_interior(&MorseSurface, rot.view(), x_int.view(), false)
                .unwrap();
            let max_diff = ref_eval
                .forces
                .iter()
                .zip(rot_eval.forces.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-10,
                "rotation invariance broken at {deg} deg: max force diff = {max_diff:.3e}"
            );
        }
    }
}
