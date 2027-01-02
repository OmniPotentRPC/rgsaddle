//! Paired A/B SOTA benchmark for `rgsaddle` backed by `rgweave`.
//!
//! Benchmark 1 (Adaptive Band Hessian Projection):
//!   64-image NEB/Sella projected Hessian `U_b^T H_b U_b` (`36 x 36` Hessian onto
//!   `36 x 8` internal subspace; 60 smooth pathway images + 4 stiff cancelling
//!   transition-state images). Compares always-`OzakiII` vs `WeaveBandBatcher`.
//!
//! Benchmark 2 (Multi-Pathway Heavy-Tail Band Packing & 4-Rank LPT):
//!   256 heterogeneous saddle-search images (12..384 atoms) comparing uniform dense
//!   padding / round-robin sharding vs `rgweave` 2D BFD + LPT load balancing.

use std::hint::black_box;
use std::time::Instant;

use ndarray::{Array2, ArrayView2};
use rgsaddle::{
    WeaveBandBatcher, default_projection_budget, extract_lpt_bins, pack_band_images,
    schedule_band_images_lpt,
};
use rgsafemath_core::{ErrorBudget, FLAG_ALLOW_EMULATION, PrecisionTier};
use rgweave_ir::{ClusterTopology, DeviceTarget, DlDevice, RankTopo};
use rgweave_plan::{BucketQuantizer, RaggedPackLimits, TopologyProbe};

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    println!("=== rgsaddle + rgweave Paired A/B Benchmark ===");

    // ---- Benchmark 1: 64-image NEB/Sella Hessian projection (36x36 onto 36x8) ----
    let n_images = 64usize;
    let n = 36usize;
    let k = 8usize;
    let bad = [5usize, 19, 37, 58];

    let mut hs = Vec::with_capacity(n_images);
    let mut us = Vec::with_capacity(n_images);

    for b in 0..n_images {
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
                h[(r, r)] = 2.0 + 0.05 * ((r + b % 11) as f64);
                if r + 1 < n {
                    let off = 0.02 * ((r + 1) as f64);
                    h[(r, r + 1)] = off;
                    h[(r + 1, r)] = off;
                }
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

    let batcher = WeaveBandBatcher::default();
    let budget_always_ozaki = ErrorBudget {
        max_rel_err: 1e-12,
        max_abs_err: f64::NAN,
        max_ulp: f64::NAN,
        min_tier: PrecisionTier::OzakiII,
        max_tier: PrecisionTier::OzakiII,
        max_rungs: 1,
        flags: FLAG_ALLOW_EMULATION,
    };
    let budget_adaptive = default_projection_budget();

    let mut ozaki_times = Vec::new();
    let mut oracle_proj = Vec::new();
    for iter in 0..7 {
        let t0 = Instant::now();
        let (proj, _receipt) = batcher
            .batched_project_adaptive(&h_views, &u_views, &budget_always_ozaki)
            .expect("oracle projection");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&proj);
        if iter >= 2 {
            ozaki_times.push(ms);
        }
        if iter == 0 {
            oracle_proj = proj;
        }
    }
    let ozaki_ms = median_ms(ozaki_times);

    let mut weave_times = Vec::new();
    let mut escalated = 0usize;
    let mut max_rel_err = 0.0_f64;
    for iter in 0..9 {
        let t0 = Instant::now();
        let (proj, receipt) = batcher
            .batched_project_adaptive(&h_views, &u_views, &budget_adaptive)
            .expect("adaptive projection");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&proj);
        if iter >= 2 {
            weave_times.push(ms);
        }
        if iter == 8 {
            escalated = receipt.escalated_image_count();
            for (got_mat, ref_mat) in proj.iter().zip(&oracle_proj) {
                for r in 0..k {
                    for c in 0..k {
                        let got = got_mat[(r, c)];
                        let ref_v = ref_mat[(r, c)];
                        let rel = (got - ref_v).abs() / ref_v.abs().max(1.0);
                        if rel > max_rel_err {
                            max_rel_err = rel;
                        }
                    }
                }
            }
        }
    }
    let weave_ms = median_ms(weave_times);

    println!(
        "[Bench 1: NEB/Sella Hessian Projection (B={n_images}, {n}x{n}->{k}x{k}, stiff={})] always-Ozaki={ozaki_ms:.3} ms | rgweave={weave_ms:.3} ms | speedup={:.2}x | escalated={escalated}/{n_images} | max_rel_err={max_rel_err:.2e}",
        bad.len(),
        ozaki_ms / weave_ms.max(1e-9),
    );

    // ---- Benchmark 2: 256 heavy-tail saddle images packing & 4-rank LPT ----
    let n_sys = 256usize;
    let mut atom_counts = Vec::with_capacity(n_sys);
    for i in 0..n_sys {
        atom_counts.push(if i % 32 == 0 {
            384
        } else if i % 8 == 0 {
            128
        } else {
            12 + (i % 5) * 6
        });
    }
    let total_atoms: usize = atom_counts.iter().sum();
    let max_n = atom_counts.iter().copied().max().unwrap_or(1);
    let uniform_padded = n_sys * max_n;
    let uniform_waste_pct =
        100.0 * ((uniform_padded - total_atoms) as f64) / (uniform_padded as f64);

    let limits = RaggedPackLimits {
        max_atoms: 512,
        max_edges: 8192,
        max_scratch_bytes: 16 * 1024 * 1024,
    };
    let quant = BucketQuantizer::default();
    let bins =
        pack_band_images(&atom_counts, None, 1024, limits, Some(&quant)).expect("band packing");
    let bucket_atoms: usize = bins.iter().map(|b| b.bucket_atoms).sum();
    let weave_waste_pct =
        100.0 * ((bucket_atoms.saturating_sub(total_atoms)) as f64) / (bucket_atoms.max(1) as f64);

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
        .expect("LPT band scheduling");
    let scheduled = extract_lpt_bins(&plan);

    let mut lpt_loads = [0.0_f64; 4];
    for bin in scheduled {
        lpt_loads[bin.target.rank_id as usize] += bin.predicted_cost_ns;
    }
    let lpt_max = lpt_loads.iter().copied().fold(0.0_f64, f64::max);
    let lpt_mean = lpt_loads.iter().sum::<f64>() / 4.0;

    let mut rr_loads = [0.0_f64; 4];
    for (i, &atoms) in atom_counts.iter().enumerate() {
        rr_loads[i % 4] += (atoms as f64) * (120.0 + 12.0 * 20.0);
    }
    let rr_max = rr_loads.iter().copied().fold(0.0_f64, f64::max);
    let rr_mean = rr_loads.iter().sum::<f64>() / 4.0;

    println!(
        "[Bench 2: Multi-Pathway Band Packing (B={n_sys}, atoms={total_atoms})] uniform_pad_waste={uniform_waste_pct:.1}% vs rgweave_bfd_waste={weave_waste_pct:.1}% | bins={} | 4-worker imbalance: round_robin={:.3}x vs rgweave_LPT={:.3}x",
        scheduled.len(),
        rr_max / rr_mean.max(1e-9),
        lpt_max / lpt_mean.max(1e-9),
    );
}
