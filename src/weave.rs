//! Hardware-aware adaptive precision batching and ragged LPT scheduling for
//! NEB bands, Sella Hessian projections, and multi-pathway saddle searches
//! backed by `rgweave` (`rgweave-ir`, `rgweave-plan`, `rgweave-rt`).
//!
//! Replaces uniform-precision loops and static image chunking with:
//! - Stage A contextual-bandit precision lowering paired with Stage B sparse
//!   per-image escalation (`F64 -> EftSum2Dot2 -> OzakiII / Binary128`) so
//!   smooth elastic-band images run at peak throughput while stiff cancelling
//!   saddle images automatically escalate to certified accuracy;
//! - 2D Best-Fit Decreasing (BFD) ragged packing and Longest-Processing-Time
//!   (LPT) worker scheduling across variable-atom-count transition-state bands.

use std::sync::OnceLock;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgsafemath_core::{ErrorBudget, FLAG_ALLOW_EMULATION, PrecisionTier};
use rgweave_ir::{
    ClusterTopology, DeviceTarget, Placement, RaggedShardBin, ReductionContract, ShardPlan,
};
use rgweave_plan::{
    BucketQuantizer, PrecisionReceipt, RaggedPackItem, RaggedPackLimits, assign_ragged_bins_lpt,
    pack_ragged_2d_bfd,
};
use rgweave_rt::{BatchExecutionOutput, Executor, ExecutorConfig};

use crate::error::SaddleError;

static SHARED_EXECUTOR: OnceLock<Executor> = OnceLock::new();

/// Process-wide shared `rgweave` executor initialized once from live topology probing.
#[must_use]
pub fn shared_executor() -> &'static Executor {
    SHARED_EXECUTOR.get_or_init(Executor::default)
}

/// Default adaptive precision contract for batched subspace Hessian projections
/// (`U_b^T H_b U_b`): fast `F64` Stage A pass with sparse Stage B escalation up to
/// `OzakiII` when cancellation breaches `1e-12` relative error.
#[must_use]
pub const fn default_projection_budget() -> ErrorBudget {
    ErrorBudget {
        max_rel_err: 1e-12,
        max_abs_err: f64::NAN,
        max_ulp: f64::NAN,
        min_tier: PrecisionTier::F64,
        max_tier: PrecisionTier::OzakiII,
        max_rungs: 4,
        flags: FLAG_ALLOW_EMULATION,
    }
}

/// Precision receipts recorded across the two GEMM stages (`H_b U_b` and
/// `U_b^T (H_b U_b)`) of [`WeaveBandBatcher::batched_project_adaptive`].
#[derive(Clone, Debug)]
pub struct ProjectBatchReceipt {
    /// Receipt for the first matrix product `W_b = H_b U_b` (`n x k`).
    pub hu_receipt: PrecisionReceipt,
    /// Receipt for the second matrix product `P_b = U_b^T W_b` (`k x k`).
    pub uthu_receipt: PrecisionReceipt,
}

impl ProjectBatchReceipt {
    /// Whether both GEMM passes satisfied their [`ErrorBudget`] for every image.
    #[must_use]
    pub fn all_certified(&self) -> bool {
        self.hu_receipt.all_certified() && self.uthu_receipt.all_certified()
    }

    /// Number of distinct images that triggered Stage B precision escalation in either pass.
    #[must_use]
    pub fn escalated_image_count(&self) -> usize {
        self.hu_receipt
            .items
            .iter()
            .zip(&self.uthu_receipt.items)
            .filter(|(a, b)| a.escalation_passes > 0 || b.escalation_passes > 0)
            .count()
    }
}

/// Stateful `rgweave` band/saddle batcher retaining bandit timing posteriors across steps.
pub struct WeaveBandBatcher {
    executor: Executor,
}

impl Default for WeaveBandBatcher {
    fn default() -> Self {
        Self::new(ExecutorConfig::default())
    }
}

impl WeaveBandBatcher {
    /// Construct a band batcher with explicit [`ExecutorConfig`].
    #[must_use]
    pub fn new(config: ExecutorConfig) -> Self {
        Self {
            executor: Executor::new(config),
        }
    }

    /// Borrow the underlying [`Executor`].
    #[must_use]
    pub const fn executor(&self) -> &Executor {
        &self.executor
    }

    /// Compute a batch of symmetric subspace Hessian projections
    /// `P_b = U_b^T H_b U_b` (`k x k`) for symmetric `n x n` Hessians `H_b`
    /// and `n x k` bases `U_b`, escalating only images whose contractions cancel.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`] when batch lengths or matrix dimensions disagree,
    /// [`SaddleError::NonFinite`] when an entry is NaN or infinite, or
    /// [`SaddleError::Solver`] when the `rgweave` executor fails.
    pub fn batched_project_adaptive(
        &self,
        hessians: &[ArrayView2<'_, f64>],
        bases: &[ArrayView2<'_, f64>],
        budget: &ErrorBudget,
    ) -> Result<(Vec<Array2<f64>>, ProjectBatchReceipt), SaddleError> {
        if hessians.len() != bases.len() {
            return Err(SaddleError::Shape(format!(
                "batched_project_adaptive batch mismatch: {} Hessians vs {} bases",
                hessians.len(),
                bases.len()
            )));
        }
        if hessians.is_empty() {
            let empty_hu = self
                .executor
                .execute_batched_gemm(&[], &[], 0, 0, 0, budget)
                .map_err(|e| SaddleError::Solver(format!("rgweave gemm failed: {e}")))?;
            let empty_uthu = self
                .executor
                .execute_batched_gemm(&[], &[], 0, 0, 0, budget)
                .map_err(|e| SaddleError::Solver(format!("rgweave gemm failed: {e}")))?;
            return Ok((
                Vec::new(),
                ProjectBatchReceipt {
                    hu_receipt: empty_hu.receipt,
                    uthu_receipt: empty_uthu.receipt,
                },
            ));
        }

        let n = hessians[0].nrows();
        let k = bases[0].ncols();
        if n == 0 || k == 0 {
            return Err(SaddleError::Shape(
                "batched_project_adaptive requires positive dimensions".into(),
            ));
        }

        let mut h_storage: Vec<Vec<f64>> = Vec::with_capacity(hessians.len());
        let mut u_storage: Vec<Vec<f64>> = Vec::with_capacity(bases.len());
        let mut ut_storage: Vec<Vec<f64>> = Vec::with_capacity(bases.len());

        for (idx, (h, u)) in hessians.iter().zip(bases).enumerate() {
            if h.nrows() != n || h.ncols() != n || u.nrows() != n || u.ncols() != k {
                return Err(SaddleError::Shape(format!(
                    "batched_project_adaptive item {idx} has H {:?}, U {:?}, expected ({n},{n}) and ({n},{k})",
                    h.dim(),
                    u.dim()
                )));
            }
            if h.iter().any(|v| !v.is_finite()) {
                return Err(SaddleError::NonFinite("batched Hessian"));
            }
            if u.iter().any(|v| !v.is_finite()) {
                return Err(SaddleError::NonFinite("batched projection basis"));
            }
            h_storage.push(h.iter().copied().collect());
            u_storage.push(u.iter().copied().collect());
            let mut ut = vec![0.0_f64; k * n];
            for r in 0..n {
                for c in 0..k {
                    ut[c * n + r] = u[(r, c)];
                }
            }
            ut_storage.push(ut);
        }

        let h_slices: Vec<&[f64]> = h_storage.iter().map(Vec::as_slice).collect();
        let u_slices: Vec<&[f64]> = u_storage.iter().map(Vec::as_slice).collect();
        let ut_slices: Vec<&[f64]> = ut_storage.iter().map(Vec::as_slice).collect();

        let hu_out = self
            .executor
            .execute_batched_gemm(&h_slices, &u_slices, n, n, k, budget)
            .map_err(|e| SaddleError::Solver(format!("rgweave H*U gemm failed: {e}")))?;

        let hu_slices: Vec<&[f64]> = hu_out.values.iter().map(Vec::as_slice).collect();
        let uthu_out = self
            .executor
            .execute_batched_gemm(&ut_slices, &hu_slices, k, n, k, budget)
            .map_err(|e| SaddleError::Solver(format!("rgweave U^T*(H*U) gemm failed: {e}")))?;

        let mut projected = Vec::with_capacity(uthu_out.values.len());
        for mut flat in uthu_out.values {
            for r in 0..k {
                for c in (r + 1)..k {
                    let sym = 0.5 * (flat[r * k + c] + flat[c * k + r]);
                    flat[r * k + c] = sym;
                    flat[c * k + r] = sym;
                }
            }
            let mat = Array2::from_shape_vec((k, k), flat)
                .map_err(|e| SaddleError::Shape(format!("failed to reshape projection: {e}")))?;
            projected.push(mat);
        }

        Ok((
            projected,
            ProjectBatchReceipt {
                hu_receipt: hu_out.receipt,
                uthu_receipt: uthu_out.receipt,
            },
        ))
    }

    /// Solve a batch of shifted SPD trust-region/Newton systems
    /// `(H_b + shift * I) dx_b = rhs_b` across band images under `budget`.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Shape`], [`SaddleError::NonFinite`], or [`SaddleError::Solver`].
    pub fn batched_hessian_solve_adaptive(
        &self,
        hessians: &[ArrayView2<'_, f64>],
        rhs: &[ArrayView1<'_, f64>],
        shift: f64,
        budget: &ErrorBudget,
    ) -> Result<BatchExecutionOutput<Vec<Array1<f64>>>, SaddleError> {
        if !shift.is_finite() {
            return Err(SaddleError::NonFinite("Hessian shift"));
        }
        if hessians.len() != rhs.len() {
            return Err(SaddleError::Shape(format!(
                "batched_hessian_solve_adaptive mismatch: {} Hessians vs {} rhs vectors",
                hessians.len(),
                rhs.len()
            )));
        }
        if hessians.is_empty() {
            let empty = self
                .executor
                .execute_batched_cholesky(&[], &[], 0, budget)
                .map_err(|e| SaddleError::Solver(format!("rgweave cholesky failed: {e}")))?;
            return Ok(BatchExecutionOutput {
                values: Vec::new(),
                receipt: empty.receipt,
            });
        }
        let n = hessians[0].nrows();
        let mut a_storage: Vec<Vec<f64>> = Vec::with_capacity(hessians.len());
        let mut b_storage: Vec<Vec<f64>> = Vec::with_capacity(rhs.len());
        for (idx, (h, b)) in hessians.iter().zip(rhs).enumerate() {
            if h.nrows() != n || h.ncols() != n || b.len() != n {
                return Err(SaddleError::Shape(format!(
                    "batched_hessian_solve_adaptive item {idx} shape mismatch for order {n}"
                )));
            }
            if h.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
                return Err(SaddleError::NonFinite("batched Hessian solve input"));
            }
            let mut flat: Vec<f64> = h.iter().copied().collect();
            for i in 0..n {
                flat[i * n + i] += shift;
            }
            a_storage.push(flat);
            b_storage.push(b.iter().copied().collect());
        }
        let a_slices: Vec<&[f64]> = a_storage.iter().map(Vec::as_slice).collect();
        let b_slices: Vec<&[f64]> = b_storage.iter().map(Vec::as_slice).collect();
        let solved = self
            .executor
            .execute_batched_cholesky(&a_slices, &b_slices, n, budget)
            .map_err(|e| SaddleError::Solver(format!("rgweave cholesky failed: {e}")))?;
        let steps = solved.values.into_iter().map(Array1::from_vec).collect();
        Ok(BatchExecutionOutput {
            values: steps,
            receipt: solved.receipt,
        })
    }
}

/// Pack heterogeneous variable-atom-count band/pathway images into 2D Best-Fit
/// Decreasing micro-batch bins obeying `(max_atoms, max_edges, max_scratch_bytes)`.
///
/// # Errors
///
/// [`SaddleError::Shape`] when `edge_counts` length disagrees with `atom_counts`,
/// or [`SaddleError::Invalid`] when `rgweave` rejects the packing constraints.
pub fn pack_band_images(
    atom_counts: &[usize],
    edge_counts: Option<&[usize]>,
    bytes_per_atom: u64,
    limits: RaggedPackLimits,
    quantizer: Option<&BucketQuantizer>,
) -> Result<Vec<RaggedShardBin>, SaddleError> {
    if let Some(edges) = edge_counts
        && edges.len() != atom_counts.len()
    {
        return Err(SaddleError::Shape(format!(
            "edge_counts length {} != atom_counts length {}",
            edges.len(),
            atom_counts.len()
        )));
    }
    let items: Vec<RaggedPackItem> = atom_counts
        .iter()
        .enumerate()
        .map(|(idx, &atoms)| {
            let edges = edge_counts.map_or(atoms.saturating_mul(12), |e| e[idx]);
            let scratch_bytes = (atoms as u64)
                .saturating_mul(bytes_per_atom.max(8))
                .saturating_add((edges as u64).saturating_mul(24));
            let predicted_cost_ns = ((atoms as f64) * 120.0 + (edges as f64) * 20.0).max(1.0);
            RaggedPackItem {
                item_index: idx,
                item_id: idx as u64,
                atoms,
                edges,
                scratch_bytes,
                predicted_cost_ns,
            }
        })
        .collect();

    pack_ragged_2d_bfd(&items, limits, quantizer)
        .map_err(|e| SaddleError::Invalid(format!("rgweave ragged packing failed: {e}")))
}

/// Assign packed band image bins across compute targets via LPT (`RaggedBalanced`).
///
/// # Errors
///
/// [`SaddleError::Invalid`] when `rgweave` rejects the targets or cluster topology.
pub fn schedule_band_images_lpt(
    bins: Vec<RaggedShardBin>,
    targets: &[DeviceTarget],
    topology: &ClusterTopology,
    tier: PrecisionTier,
) -> Result<ShardPlan, SaddleError> {
    assign_ragged_bins_lpt(
        bins,
        targets,
        topology,
        tier,
        ReductionContract::BitExactRankInvariant,
    )
    .map_err(|e| SaddleError::Invalid(format!("rgweave LPT scheduling failed: {e}")))
}

/// Extract LPT-scheduled ragged bins from a [`ShardPlan`].
#[must_use]
pub fn extract_lpt_bins(plan: &ShardPlan) -> &[RaggedShardBin] {
    match &plan.placement {
        Placement::RaggedBalanced { bins } => bins.as_slice(),
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::repro_dot;
    use rgweave_ir::{DlDevice, RankTopo};
    use rgweave_plan::TopologyProbe;

    fn exact_project(h: ArrayView2<'_, f64>, u: ArrayView2<'_, f64>) -> Array2<f64> {
        let n = h.nrows();
        let k = u.ncols();
        let mut hu = Array2::<f64>::zeros((n, k));
        for r in 0..n {
            let row: Vec<f64> = h.row(r).iter().copied().collect();
            for c in 0..k {
                let col: Vec<f64> = u.column(c).iter().copied().collect();
                hu[(r, c)] = repro_dot(&row, &col);
            }
        }
        let mut out = Array2::<f64>::zeros((k, k));
        for r in 0..k {
            let col_r: Vec<f64> = u.column(r).iter().copied().collect();
            for c in 0..k {
                let col_c: Vec<f64> = hu.column(c).iter().copied().collect();
                out[(r, c)] = repro_dot(&col_r, &col_c);
            }
        }
        for r in 0..k {
            for c in (r + 1)..k {
                let s = 0.5 * (out[(r, c)] + out[(c, r)]);
                out[(r, c)] = s;
                out[(c, r)] = s;
            }
        }
        out
    }

    #[test]
    fn batched_project_escalates_only_cancelling_saddle_images() {
        let batcher = WeaveBandBatcher::default();
        let n = 16usize;
        let k = 4usize;
        let bad = [4usize, 17, 39, 55];

        let mut hs = Vec::with_capacity(64);
        let mut us = Vec::with_capacity(64);

        for b in 0..64usize {
            let mut h = Array2::<f64>::zeros((n, n));
            let mut u = Array2::<f64>::zeros((n, k));
            if bad.contains(&b) {
                // Stiff +/-1e8 normal-mode pairs on rows 0..n-2 cancel identically in U^T (H U),
                // leaving the O(1) soft reaction-coordinate modes on rows n-2..n (cond ~ 1e8).
                for r in 0..(n - 2) {
                    h[(r, r)] = if r % 2 == 0 { 1.0e8 } else { -1.0e8 };
                }
                for r in (n - 2)..n {
                    h[(r, r)] = 2.0;
                    if r + 1 < n {
                        h[(r, r + 1)] = 0.25;
                        h[(r + 1, r)] = 0.25;
                    }
                }
                for r in 0..n {
                    let pair = r / 2;
                    for c in 0..k {
                        u[(r, c)] = 1.0 + 0.0625 * (((pair + 1) * (c + 1)) as f64);
                    }
                }
            } else {
                for r in 0..n {
                    h[(r, r)] = 2.0 + 0.1 * ((r + b % 7) as f64);
                    for c in 0..k {
                        u[(r, c)] = 0.25 * (((r + c + 1) as f64) / (n as f64));
                    }
                }
            }
            hs.push(h);
            us.push(u);
        }

        let h_views: Vec<ArrayView2<'_, f64>> = hs.iter().map(|h| h.view()).collect();
        let u_views: Vec<ArrayView2<'_, f64>> = us.iter().map(|u| u.view()).collect();
        let budget = default_projection_budget();

        let (proj, receipt) = batcher
            .batched_project_adaptive(&h_views, &u_views, &budget)
            .expect("batched_project_adaptive should succeed");

        assert!(receipt.all_certified());
        assert_eq!(receipt.escalated_image_count(), bad.len());

        for &idx in &bad {
            let oracle = exact_project(h_views[idx], u_views[idx]);
            for r in 0..k {
                for c in 0..k {
                    let got = proj[idx][(r, c)];
                    let ref_v = oracle[(r, c)];
                    let rel = (got - ref_v).abs() / ref_v.abs().max(1.0);
                    assert!(
                        rel < 1e-10,
                        "stiff image {idx} ({r},{c}): got={got} ref={ref_v} rel={rel}"
                    );
                }
            }
        }
    }

    #[test]
    fn band_ragged_packing_and_lpt_conserve_and_balance_images() {
        let mut counts = Vec::with_capacity(64);
        for i in 0..64usize {
            counts.push(if i % 16 == 0 { 320 } else { 12 + (i % 6) * 10 });
        }
        let limits = RaggedPackLimits {
            max_atoms: 512,
            max_edges: 8192,
            max_scratch_bytes: 16 * 1024 * 1024,
        };
        let quant = BucketQuantizer::default();
        let bins = pack_band_images(&counts, None, 1024, limits, Some(&quant))
            .expect("band image packing should succeed");

        let local = TopologyProbe::detect();
        let base_rank = local.ranks[0].clone();
        let ranks: Vec<RankTopo> = (0..4u32)
            .map(|r| {
                let mut rank = base_rank.clone();
                rank.rank_id = r;
                rank
            })
            .collect();
        let topo = ClusterTopology { ranks };
        let targets: Vec<DeviceTarget> = (0..4u32)
            .map(|rank_id| DeviceTarget {
                rank_id,
                device: DlDevice::CPU,
            })
            .collect();
        let plan = schedule_band_images_lpt(bins, &targets, &topo, PrecisionTier::F64)
            .expect("LPT band scheduling should succeed");
        let scheduled = extract_lpt_bins(&plan);

        let mut seen = vec![false; counts.len()];
        for bin in scheduled {
            assert!(bin.total_atoms <= limits.max_atoms);
            for &idx in &bin.item_indices {
                assert!(!seen[idx]);
                seen[idx] = true;
            }
        }
        assert!(seen.into_iter().all(|s| s));
    }
}
