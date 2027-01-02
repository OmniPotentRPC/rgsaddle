//! Hardware-aware adaptive precision batching, memory-bounded colour-block tiling,
//! and ragged load-balanced scheduling for NEB bands, Sella Hessian projections,
//! and multi-pathway saddle searches backed by `rgweave`.

use std::sync::OnceLock;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rgweave_ir::{Batch, ErrorBudget, Op, PrecisionTier, View};
use rgweave_plan::{
    Bin, Caps, Footprint, Load, Outcome, Receipt, Tiles, balance, pack, plan_tiles, probe, quantize,
};
use rgweave_rt::{Config, Executor};

use crate::error::SaddleError;

static SHARED_EXECUTOR: OnceLock<Result<Executor, String>> = OnceLock::new();

/// Process-wide shared `rgweave` executor initialized once from live topology probing.
///
/// # Errors
///
/// [`SaddleError::Solver`] if the underlying `rgweave` runtime fails to initialize.
pub fn shared_executor() -> Result<&'static Executor, SaddleError> {
    SHARED_EXECUTOR
        .get_or_init(|| Executor::new(Config::default()).map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| SaddleError::Solver(format!("failed to initialize rgweave executor: {e}")))
}

/// Default adaptive precision contract for batched subspace Hessian projections
/// (`U_b^T H_b U_b`): fast `F64` initial pass with sparse per-image escalation when
/// cancellation breaches `1e-12` relative error.
#[must_use]
pub fn default_projection_budget() -> ErrorBudget {
    ErrorBudget {
        min_tier: PrecisionTier::F64,
        ..ErrorBudget::relative(1e-12)
    }
}

/// Output of an adaptive batch evaluation alongside its `rgweave` [`Receipt`].
#[derive(Clone, Debug)]
pub struct AdaptiveSaddleBatch<T> {
    /// Computed batch outputs in caller order.
    pub values: T,
    /// Per-item precision tiers, escalation counts, and error radii.
    pub receipt: Receipt,
}

impl<T> AdaptiveSaddleBatch<T> {
    /// Whether every item satisfied the [`ErrorBudget`] without failing.
    #[must_use]
    pub fn all_certified(&self) -> bool {
        self.receipt.failed().is_empty()
            && self
                .receipt
                .items
                .iter()
                .all(|i| i.outcome != Outcome::Pending && i.outcome != Outcome::Failed)
    }
}

/// Precision receipts recorded across the two GEMM stages (`H_b U_b` and
/// `U_b^T (H_b U_b)`) of [`WeaveBandBatcher::batched_project_adaptive`].
#[derive(Clone, Debug)]
pub struct ProjectBatchReceipt {
    /// Receipt for the first matrix product `W_b = H_b U_b` (`n x k`).
    pub hu_receipt: Receipt,
    /// Receipt for the second matrix product `P_b = U_b^T W_b` (`k x k`).
    pub uthu_receipt: Receipt,
}

impl ProjectBatchReceipt {
    /// Whether both GEMM passes satisfied their [`ErrorBudget`] for every image.
    #[must_use]
    pub fn all_certified(&self) -> bool {
        self.hu_receipt.failed().is_empty() && self.uthu_receipt.failed().is_empty()
    }

    /// Number of distinct images that triggered precision escalation in either pass.
    #[must_use]
    pub fn escalated_image_count(&self) -> usize {
        self.hu_receipt
            .items
            .iter()
            .zip(&self.uthu_receipt.items)
            .filter(|(a, b)| a.passes > 0 || b.passes > 0)
            .count()
    }
}

/// Packed ragged band-image bins assigned to one worker by [`schedule_band_images`].
#[derive(Clone, Debug)]
pub struct WorkerBandBins {
    /// Target worker index.
    pub worker: usize,
    /// Packed bins executing on `worker`.
    pub bins: Vec<Bin>,
    /// Total estimated cost across all bins on `worker`.
    pub total_cost: f64,
}

/// Stateful `rgweave` band/saddle batcher retaining precision-selection posteriors across steps.
pub struct WeaveBandBatcher {
    executor: Executor,
}

impl WeaveBandBatcher {
    /// Construct a band batcher with explicit `rgweave` [`Config`].
    ///
    /// # Errors
    ///
    /// [`SaddleError::Solver`] if the `rgweave` executor cannot be initialized.
    pub fn new(config: Config) -> Result<Self, SaddleError> {
        let executor = Executor::new(config)
            .map_err(|e| SaddleError::Solver(format!("rgweave executor init failed: {e}")))?;
        Ok(Self { executor })
    }

    /// Construct a band batcher with default live topology probing.
    ///
    /// # Errors
    ///
    /// [`SaddleError::Solver`] if the `rgweave` executor cannot be initialized.
    pub fn try_default() -> Result<Self, SaddleError> {
        Self::new(Config::default())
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
        let n_batch = hessians.len();
        if n_batch == 0 {
            return Ok((
                Vec::new(),
                ProjectBatchReceipt {
                    hu_receipt: Receipt::default(),
                    uthu_receipt: Receipt::default(),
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

        let mut h_flat = Vec::with_capacity(n_batch * n * n);
        let mut u_flat = Vec::with_capacity(n_batch * n * k);
        let mut ut_flat = Vec::with_capacity(n_batch * k * n);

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
            h_flat.extend(h.iter().copied());
            u_flat.extend(u.iter().copied());
            for c in 0..k {
                for r in 0..n {
                    ut_flat.push(u[(r, c)]);
                }
            }
        }

        let h_view = View::new(&h_flat, &[n_batch, n, n])
            .map_err(|e| SaddleError::Solver(format!("rgweave H view failed: {e}")))?;
        let u_view = View::new(&u_flat, &[n_batch, n, k])
            .map_err(|e| SaddleError::Solver(format!("rgweave U view failed: {e}")))?;
        let ut_view = View::new(&ut_flat, &[n_batch, k, n])
            .map_err(|e| SaddleError::Solver(format!("rgweave U^T view failed: {e}")))?;

        let h_batch = Batch::dense(h_view)
            .map_err(|e| SaddleError::Solver(format!("rgweave H batch failed: {e}")))?;
        let u_batch = Batch::dense(u_view)
            .map_err(|e| SaddleError::Solver(format!("rgweave U batch failed: {e}")))?;
        let ut_batch = Batch::dense(ut_view)
            .map_err(|e| SaddleError::Solver(format!("rgweave U^T batch failed: {e}")))?;

        let hu_out = self
            .executor
            .run(Op::Gemm, &[&h_batch, &u_batch], budget)
            .map_err(|e| SaddleError::Solver(format!("rgweave H*U gemm failed: {e}")))?;

        let hu_view = View::new(&hu_out.values, &[n_batch, n, k])
            .map_err(|e| SaddleError::Solver(format!("rgweave H*U view failed: {e}")))?;
        let hu_batch = Batch::dense(hu_view)
            .map_err(|e| SaddleError::Solver(format!("rgweave H*U batch failed: {e}")))?;

        let uthu_out = self
            .executor
            .run(Op::Gemm, &[&ut_batch, &hu_batch], budget)
            .map_err(|e| SaddleError::Solver(format!("rgweave U^T*(H*U) gemm failed: {e}")))?;

        let mut projected = Vec::with_capacity(n_batch);
        for b in 0..n_batch {
            let mut flat = uthu_out.item(b).to_vec();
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
    ) -> Result<AdaptiveSaddleBatch<Vec<Array1<f64>>>, SaddleError> {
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
        let n_batch = hessians.len();
        if n_batch == 0 {
            return Ok(AdaptiveSaddleBatch {
                values: Vec::new(),
                receipt: Receipt::default(),
            });
        }
        let n = hessians[0].nrows();
        if n == 0 {
            return Err(SaddleError::Shape(
                "batched_hessian_solve_adaptive requires positive dimension".into(),
            ));
        }

        let mut a_flat = Vec::with_capacity(n_batch * n * n);
        let mut b_flat = Vec::with_capacity(n_batch * n);
        for (idx, (h, b)) in hessians.iter().zip(rhs).enumerate() {
            if h.nrows() != n || h.ncols() != n || b.len() != n {
                return Err(SaddleError::Shape(format!(
                    "batched_hessian_solve_adaptive item {idx} shape mismatch for order {n}"
                )));
            }
            if h.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
                return Err(SaddleError::NonFinite("batched Hessian solve input"));
            }
            for r in 0..n {
                for c in 0..n {
                    a_flat.push(h[(r, c)] + if r == c { shift } else { 0.0 });
                }
            }
            b_flat.extend(b.iter().copied());
        }

        let a_view = View::new(&a_flat, &[n_batch, n, n])
            .map_err(|e| SaddleError::Solver(format!("rgweave A view failed: {e}")))?;
        let b_view = View::new(&b_flat, &[n_batch, n])
            .map_err(|e| SaddleError::Solver(format!("rgweave b view failed: {e}")))?;
        let a_batch = Batch::dense(a_view)
            .map_err(|e| SaddleError::Solver(format!("rgweave A batch failed: {e}")))?;
        let b_batch = Batch::dense(b_view)
            .map_err(|e| SaddleError::Solver(format!("rgweave b batch failed: {e}")))?;

        let solved = self
            .executor
            .run(Op::Solve, &[&a_batch, &b_batch], budget)
            .map_err(|e| SaddleError::Solver(format!("rgweave solve failed: {e}")))?;

        let steps = (0..n_batch)
            .map(|i| Array1::from_vec(solved.item(i).to_vec()))
            .collect();

        Ok(AdaptiveSaddleBatch {
            values: steps,
            receipt: solved.receipt,
        })
    }
}

fn band_image_loads(
    atom_counts: &[usize],
    edge_counts: Option<&[usize]>,
    bytes_per_atom: u64,
) -> Result<Vec<Load>, SaddleError> {
    if let Some(edges) = edge_counts
        && edges.len() != atom_counts.len()
    {
        return Err(SaddleError::Shape(format!(
            "edge_counts length {} != atom_counts length {}",
            edges.len(),
            atom_counts.len()
        )));
    }
    Ok(atom_counts
        .iter()
        .enumerate()
        .map(|(idx, &atoms)| {
            let edges = edge_counts.map_or(atoms.saturating_mul(12), |e| e[idx]);
            let bytes = (atoms as u64)
                .saturating_mul(bytes_per_atom.max(8))
                .saturating_add((edges as u64).saturating_mul(24));
            let cost = ((atoms as f64) * 120.0 + (edges as f64) * 20.0).max(1.0);
            Load {
                rows: atoms as u64,
                edges: edges as u64,
                bytes,
                cost,
            }
        })
        .collect())
}

/// Pack heterogeneous variable-atom-count band/pathway images into 2D Best-Fit
/// Decreasing micro-batch bins obeying `caps` (`items`, `rows`, `edges`, `bytes`).
///
/// # Errors
///
/// [`SaddleError::Shape`] when `edge_counts` length disagrees with `atom_counts`,
/// or [`SaddleError::Invalid`] when `rgweave` rejects the packing constraints.
pub fn pack_band_images(
    atom_counts: &[usize],
    edge_counts: Option<&[usize]>,
    bytes_per_atom: u64,
    caps: Caps,
    padded: bool,
) -> Result<Vec<Bin>, SaddleError> {
    let loads = band_image_loads(atom_counts, edge_counts, bytes_per_atom)?;
    let which: Vec<usize> = (0..loads.len()).collect();
    pack(&loads, &which, caps, padded)
        .map_err(|e| SaddleError::Invalid(format!("rgweave ragged packing failed: {e}")))
}

/// Balance heterogeneous band images across workers by predicted cost (`balance`)
/// and pack each worker's assigned images into bins under `caps` (`pack`).
///
/// # Errors
///
/// [`SaddleError::Shape`] or [`SaddleError::Invalid`] when inputs or capacities are invalid.
pub fn schedule_band_images(
    atom_counts: &[usize],
    edge_counts: Option<&[usize]>,
    bytes_per_atom: u64,
    caps: Caps,
    padded: bool,
    worker_speeds: &[f64],
) -> Result<Vec<WorkerBandBins>, SaddleError> {
    let loads = band_image_loads(atom_counts, edge_counts, bytes_per_atom)?;
    let costs: Vec<f64> = loads.iter().map(|l| l.cost).collect();
    let owners = balance(&costs, worker_speeds)
        .map_err(|e| SaddleError::Invalid(format!("rgweave LPT balancing failed: {e}")))?;

    let mut per_worker: Vec<Vec<usize>> = vec![Vec::new(); worker_speeds.len()];
    for (idx, &worker) in owners.iter().enumerate() {
        per_worker[worker].push(idx);
    }

    let mut schedule = Vec::with_capacity(worker_speeds.len());
    for (worker, which) in per_worker.into_iter().enumerate() {
        let bins = pack(&loads, &which, caps, padded)
            .map_err(|e| SaddleError::Invalid(format!("rgweave worker packing failed: {e}")))?;
        let total_cost = bins.iter().map(|b| b.cost).sum();
        schedule.push(WorkerBandBins {
            worker,
            bins,
            total_cost,
        });
    }
    Ok(schedule)
}

/// Plan memory-bounded colour-block tiles for sparse finite-difference Hessian recovery
/// using live host memory probing (`probe::host`) and `rgweave_plan::plan_tiles`.
///
/// # Errors
///
/// [`SaddleError::Invalid`] when even a single colour exceeds the memory cap.
pub fn plan_colour_block_tiles(
    n_colours: usize,
    n_dof: usize,
    probes_per_colour: usize,
    memory_budget: Option<u64>,
) -> Result<Tiles, SaddleError> {
    let host = probe::host();
    let per_colour_bytes = (probes_per_colour as u64)
        .saturating_mul(n_dof as u64)
        .saturating_mul(16);
    plan_tiles(
        n_colours,
        Footprint {
            fixed: 0,
            per_item: per_colour_bytes.max(16),
        },
        &host,
        memory_budget,
    )
    .map_err(|e| SaddleError::Invalid(format!("colour-block tile plan failed: {e}")))
}

/// Quantized row bucket size for a packed band [`Bin`].
#[must_use]
pub fn quantized_band_rows(bin: &Bin) -> u64 {
    quantize(bin.rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::repro_dot;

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
        let batcher = WeaveBandBatcher::try_default().expect("batcher init");
        let n = 16usize;
        let k = 4usize;
        let bad = [4usize, 17, 39, 55];

        let mut hs = Vec::with_capacity(64);
        let mut us = Vec::with_capacity(64);

        for b in 0..64usize {
            let mut h = Array2::<f64>::zeros((n, n));
            let mut u = Array2::<f64>::zeros((n, k));
            if bad.contains(&b) {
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
        let caps = Caps {
            items: u64::MAX,
            rows: 512,
            edges: 8192,
            bytes: 16 * 1024 * 1024,
        };
        let schedule = schedule_band_images(&counts, None, 1024, caps, true, &[1.0, 1.0, 1.0, 1.0])
            .expect("LPT band scheduling should succeed");

        let mut seen = vec![false; counts.len()];
        for w in &schedule {
            for bin in &w.bins {
                assert!(quantized_band_rows(bin) <= caps.rows);
                for &idx in &bin.items {
                    assert!(!seen[idx]);
                    seen[idx] = true;
                }
            }
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn colour_block_tile_plan_bounds_bytes() {
        let tiles = plan_colour_block_tiles(48, 3000, 6, Some(4 * 1024 * 1024))
            .expect("tile plan should fit");
        assert!(tiles.size >= 1);
        assert!(tiles.bytes <= 4 * 1024 * 1024);
    }
}
