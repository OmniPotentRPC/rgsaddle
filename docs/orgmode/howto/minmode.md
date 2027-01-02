# Follow a minimum mode

## Runnable example: dimer, Lanczos, soft-mode seeding, and surrogate Hessian actions (GP methods)

The dimer and Lanczos minimum-mode searches share one Householder reflection of the force: Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026), <doi:10.3389/fchem.2026.1807063>, Eq. 9, and Goswami, arXiv:2603.10992 (2026), <doi:10.48550/arXiv.2603.10992>, Eqs. 2.14-2.16. Gaussian process (GP) accelerated saddle searches and adaptive pruning of the GP training set follow Goswami, Masterov, Kamath, Peña-Torres, and Jónsson, J. Chem. Theory Comput. 21, 7935 (2025), <doi:10.1021/acs.jctc.5c00866>, and Goswami and Jónsson, ChemPhysChem 27, e202500730 (2026), <doi:10.1002/cphc.202500730>, with performance and force-call accounting from Goswami, AIP Advances 15, 085210 (2025), <doi:10.1063/5.0283639>. The dimer rotation follows Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999), <doi:10.1063/1.480097>, Heyden, Bell, and Keil, J. Chem. Phys. 123, 224101 (2005), <doi:10.1063/1.2104507>, and Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008), <doi:10.1063/1.2815812>; the Lanczos mode estimate follows Olsen, Kroes, Henkelman, Arnaldsson, and Jónsson, J. Chem. Phys. 121, 9776 (2004), <doi:10.1063/1.1809574>. `soft_mode_then_full_directions` (`SoftModeDirectionPlan`, `spectral_gap_rank`) recovers a sparse Hessian at a minimum, picks the soft-subspace rank from the largest spectral gap, and emits unit initial directions.

A Gaussian-process surrogate or analytic potential implements `PointSurface` and can supply exact directional Hessian actions through `PointSurface::hessian_vector` or batched actions through `PointSurface::hessian_vectors_batch` (or `WithHessian` in `indexk`) so Lanczos and block-Lanczos mode estimates run on the surrogate without finite-difference probes, while `MinModeSession::reset` drops optimizer history at each surrogate model-update boundary. Block-Lanczos certification batches every multi-vector step through `PointSurface::hessian_vectors_batch` (or `PointSurface::eval_batch` for finite differences), and C hosts can invoke the batched path directly with `rgsaddle_saddle_index_with_modes_batched` and `rgsaddle_minmode_hvp_batch_fn`.

``` rust
use ndarray::{Array1, ArrayView1, array};
use rgsaddle::{
    MinModeConfig, MinModeKind, MinModeSession, MinModeStatus, PointSurface, SaddleError,
};

struct SurrogateDoubleWell;

impl PointSurface for SurrogateDoubleWell {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let (px, py, pz) = (x[0], x[1], x[2]);
        let e = (px * px - 1.0).powi(2) + 2.0 * py * py + 2.0 * pz * pz;
        Ok((e, array![4.0 * px * (px * px - 1.0), 4.0 * py, 4.0 * pz]))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let hxx = 12.0 * x[0] * x[0] - 4.0;
        Ok(Some(array![hxx * v[0], 4.0 * v[1], 4.0 * v[2]]))
    }
}

fn main() -> Result<(), SaddleError> {
    let start = array![0.3, 0.2, 0.0];
    let seed = array![1.0, 0.0, 0.0];

    let mut dimer = MinModeSession::new(
        MinModeConfig::default().with_kind(MinModeKind::Dimer),
        start.clone(),
        seed.clone(),
    )?;
    let d_rep = dimer.run(&SurrogateDoubleWell, 200)?;
    assert_eq!(d_rep.status, MinModeStatus::Converged);

    let mut lanczos = MinModeSession::new(
        MinModeConfig::default().with_kind(MinModeKind::Lanczos),
        start,
        seed,
    )?;
    let l_rep = lanczos.run(&SurrogateDoubleWell, 200)?;
    assert_eq!(l_rep.status, MinModeStatus::Converged);
    Ok(())
}
```

`MinModeSession` estimates a low-curvature direction by dimer rotation or Lanczos, then advances on the min-mode force. L-BFGS takes `Accept::Step` and rgmin's NEB guards: the reflected force is not a potential gradient (Goswami, Gunde, and Jónsson, Front. Chem. (2026), <doi:10.3389/fchem.2026.1807063>, Eq. 9), an empty memory scales the step by 0.01, and a two-loop step that reaches the per-atom cap or faces away from the force drops its pairs. In Rust, a `MinModeConfig` with `rotation_tol < 1e-4` drops the default five-degree dimer angle stop unless `with_rotation_angle_tol` set it explicitly. Lanczos reads `rotation_tol` as a dimensionless tolerance on the lowest Ritz residual divided by the absolute Ritz value and, while `set_lanczos_rel_tol` is unset, as its relative Ritz-value tolerance. A Ritz value whose magnitude is at most 1e-14 of the curvature scale, the largest Hessian action norm the estimate has formed, divides the residual by that scale. Only in that unset case and with `rotation_tol >= 1e-4` does Lanczos infer the classic torque window, which stops once two vectors leave that ratio under 1, dividing by the same scale when the Ritz value is that small. A repeat visit whose Rayleigh quotient still agrees with the retained curvature returns after one product (Olsen, Kroes, Henkelman, Arnaldsson, and Jónsson, J. Chem. Phys. 121, 9776 (2004), <doi:10.1063/1.1809574>; eOn `quit_early`). While the curvature along that mode is not negative the step moves the largest atom by `max_move` along the mode, as eOn's FIRE and L-BFGS do, and the perpendicular force is dropped. Under `set_cg_translate` that step has Euclidean norm `max_move`, as in eOn's conjugate gradients. A parallel gradient within half that step of the minimum of the parabola along the mode keeps the mode's orientation. Once the curvature is negative the perpendicular force stays and the parallel part is reflected, and the L-BFGS pairs and the FIRE velocity survive a mode turn inside 45 degrees. A turn past that cone drops the memory and zeros the FIRE velocity. FIRE opens at timestep 1.0. On the default schedule the ceiling is 2.5 times that step. When the per-atom cap shortens a negative-curvature step and the arrival is no longer negative, the move is replaced from the last negative point by 0.01 times the reflected force, the empty-memory scale of the L-BFGS guard. A capped step that stays negative is kept. L-BFGS is unchanged, and no C field was added. Lanczos uses the same translation. `FiniteDifference` selects forward or central Hessian actions. A surface can supply analytic actions and excluded directions through `PointSurface`.

`MinModeConfig::fire_variant` chooses that schedule. `FireVariant::Rgmin`, the default, is the one a new solver already uses. The stepper is `FireKind::V2`: semi-implicit Euler, and a half-step reads the force at the corrected point. Bitzek, Koskinen, Gähler, Moseler, and Gumbsch, Phys. Rev. Lett. 97, 170201 (2006), <doi:10.1103/PhysRevLett.97.170201>, give `n_min` 5, `f_inc` 1.1, `f_dec` 0.5, `alpha` 0.1, and `f_alpha` 0.99. That paper leaves the ceiling adjustable and estimates it near 10 molecular-dynamics steps. This solver's ceiling is 2.5 times the opening step, the value a new solver installs, which is also the eOn session default. Leaving it unset and setting `FireVariant::Rgmin` follow the same positions, including after `reset` and after a retreat to a shorter step. `FireVariant::Guenole2020` is FIRE 2.0 as Guénolé, Nöhring, Vaid, Houllé, Xie, Prakash, and Bitzek, Comput. Mater. Sci. 175, 109584 (2020), <doi:10.1016/j.commatsci.2020.109584>, Algorithm 2 and Table 1, installed so the kick uses the force at the corrected point. On a non-positive power that step evaluates the force again. The velocity mix takes both `(1 - alpha)` and the norm from the kicked velocity. Algorithm 4 as printed in arXiv:1908.02038v4 writes both from the velocity before the kick. LAMMPS `src/min_fire.cpp` reads the norm before the kick and applies `(1 - alpha)` to the kicked velocity. That split is `Solver::set_fire_mix_pre_kick` in rgmin 2.2.1. This crate leaves that option off. Table 1 is measured from `MinModeConfig::time_step`, the opening step, so a retreat changes the current step and leaves the ceiling at 10 times the opening step and the floor at 0.02 times that opening step. Table 1 sets `N_delay` to 20. The paper's test `i < N_delay`, with `i` starting at 1, keeps the opening step for 19 steps. The rgmin 2.2.1 solver keeps it for the first 20 steps. Holding it for 19 would also move the delay before the step grows, so this solver keeps 20. A retreat starts the integrator from rest, so that delay runs again. The schedule needs `Method::Fire` with `FireKind::V2`. A search on another stepper returns `SaddleError::Invalid` and stays as it was. `set_fire_variant` of the current value changes nothing. A different value restarts the translation at the opening step and keeps the mode. An index-k search with `k = 1` is this session. For `k > 1` the block stepper reads the same field. `FireVariant::Rgmin` still opens that search at timestep 1, for any configured time step. Any other schedule opens it at `MinModeConfig::time_step`. That step has to be finite and positive. Otherwise `IndexKSession::new` returns `SaddleError::Invalid`. The message is `FIRE time step must be finite and positive`. No session is built. From C, `rgsaddle_minmode_set_fire_variant` and `rgsaddle_minmode_fire_variant` use the same codes as the band. A C index-k search stays on the default schedule. On the Müller-Brown dimer in `tests/fire_variant.rs` (start (0.15, 0.25, 0), mode (1, -0.5, 0), force tolerance 1e-3, maximum move 0.2, saddle check off), the default schedule converged in 47 steps and 123 force calls and `Guenole2020` in 35 steps and 127. `tests/fire_variant.rs` records those counts for that dimer on rgmin 2.2.1.

The reported force norm must satisfy the selected `ForceGate`, and the estimated curvature must be negative. If a translation reaches a stationary point, the session measures curvature at that accepted position before reporting convergence. This directional test does not certify the full Hessian index; the saddle check below does.

`set_kappa` selects the basin constraint. `set_highs` selects the optional feasible-step control. Call `reset` at a surface change and use `set_force_gate` to select the physical stopping norm.

### Certify the saddle index

`MinModeConfig::saddle_check` stores a `SaddleIndexCheck`, on by default. At the first converged step at a position the session estimates the lowest curvatures there by block Lanczos on forward-difference Hessian actions, one gradient each, seeded with its own mode and pseudo-random vectors, off the directions that `PointSurface::excluded_modes` names; `index` counts those under `-negative_tol` (1e-3). A curvature that decides the count is measured again with a central difference where the error of the forward one could change its side of that threshold. The controls and the method are those of the band's check in `howto/band`. A coordinate that is zero in the gradient and stays zero under one forward action along all such coordinates is left out as well, so a host that zeroes the force on its fixed atoms needs no exclusion for them. `MinModeReport::saddle_index` carries the result and its evaluations count in `MinModeReport::evaluations`; `MinModeSession::saddle_index` returns it while the session stays at that position, and `saddle_evaluations` and `saddle_escapes` sum the session's. The search takes the same steps with the check on or off, and `with_saddle_check(None)` or `set_saddle_check(None)` turns it off. A first-order saddle has one negative Hessian eigenvalue, the count eOn requires of the saddle Hessian assembled for a prefactor. A start that shares a symmetry with the surface can stop the search on a saddle of higher index, since a mode the symmetry keeps out of the force never moves the point; Zhang and Du, SIAM J. Numer. Anal. 50, 1899 (2012), <doi:10.1137/110843149>, Theorem 3.2, show that such a point is a fixed point of the Euler scheme of shrinking dimer dynamics, though not a contractive one.

With `SaddleIndexCheck::escape` set to a `SaddleEscape`, a converged point of index two or more keeps the negative Ritz vector closest to the session's mode as the reaction mode, moves by `push` (0.1, the largest per-atom displacement) along the other negative modes, each to the side of lower energy that two evaluations find, and searches again from there along the reaction mode. That is the downward search of Yin, Wang, Chen, Zhang, and Zhang, Phys. Rev. Lett. 124, 090601 (2020), <doi:10.1103/PhysRevLett.124.090601>, at index one. The step that pushes reports `Running` with the index it left; a later attempt pushes twice as far, and after `max_attempts` (2) the session reports the index it has. `set_position` to a new point, `reset` and `set_saddle_check` start the attempts again.

On the frozen-layer Morse slab of `tests/band_fixed_atoms.rs`, Lanczos started on the stationary point of index 3 that the symmetric band converges to, with the band tangent as its mode and `force_tol` 1e-4, certifies index 3, pushes once, and converges on the first-order saddle at -50.6761673033 with index 1, in 1429 evaluations, 158 of them for the two certificates and the push. At `force_tol` 1e-3 Lanczos stops after two pushes at index 2, at -50.6758187 with the curvatures -1.145 and -0.0078: the force falls under the tolerance on that soft second mode before the search leaves it. The dimer takes two pushes as well and stops at index 1, at -50.6760969. The band's escape, whose climb steps on a quasi-Newton model, reaches the first-order saddle at 1e-3 from the same band (`howto/band`).

### Sweep every Hessian mode of a minimum

`hessian_mode_sweep_directions` seeds a saddle search from the Hessian modes of a minimum, soft to stiff, where `soft_mode_then_full_directions` draws random vectors. It recovers the Hessian by central differences over an all-pairs sparsity pattern and diagonalizes it in full, so it costs `6 N` gradient evaluations, `O((3N)^3)` time and `O((3N)^2)` memory for `N` atoms. Above 128 degrees of freedom the diagonalization needs the `faer` feature, and without it the call returns `SaddleError::Solver`.

`rigid_modes` is the number of lowest eigenpairs left out, treating them as the rigid modes of a stable minimum. Each eigenvector takes the sign that makes its first largest-magnitude component positive, so the directions do not follow the sign the eigensolver chose. A direction is the mode plus `carrier` times itself, with the first copy optionally scaled atom by atom by one row of `localization_weights` (entries in `[0, 1]`, rows assigned to modes cyclically), then normalized. Its squared overlap with the mode is at least `(carrier / (1 + carrier))^2`, for every finite positive carrier: the combination is formed at a scale that cannot overflow or underflow, so a carrier of 1e160 or a carrier of 1e-13 on an all-zero weight row still gives the mode direction. A non-finite Hessian returns an error instead of falling back to a Cartesian basis vector. The Hessian is recovered with one colour per atom, which is the colouring of the all-pairs pattern, so the call skips the colouring search.

The call returns a `ModeSweepDirectionPlan`. `eigenvalues` is the whole spectrum, ascending. `mode_indices` and `directions` list one entry for every mode that was not skipped, and `minimum_squared_mode_weight` is the overlap bound above.

`mode_sweep_schedule(total_modes, draws)` picks which of those modes to try. The values it returns are positions inside the band `0..total_modes`, not eigenvector columns. A schedule shorter than the band takes the midpoint of each equal-width stratum, so the longest run of modes that nobody visits, ends included, is at most `ceil(total_modes / draws)`. A schedule at least as long as the band visits every mode once before it cycles. The arithmetic is integer, so the schedule is the same on every platform. Neither function draws random numbers, so a sweep is reproducible without a seed.

### Run the ART nouveau push, then relax protocol

`ArtNConfig` is an opt-in protocol around the Lanczos session. The `mode` passed to `MinModeSession::new` is the random basin-exit direction. Before activation, one outer step pushes along that fixed direction and takes a bounded number of steepest-descent steps with the gradient projected perpendicular to it. Lanczos starts only after `lanczos_start` pushes. When its lowest Ritz value is below `eigenvalue_threshold`, activation starts: each outer step warm-starts Lanczos from the previous mode, takes the bounded $` |F_\parallel|/\max(|\lambda|,\lambda_{\rm floor}) `$ displacement toward the saddle, and relaxes perpendicular to that mode. `MinModeConfig::default()` has `artn = None`, so dimer and ordinary Lanczos searches do not enter this code.

These are the primary-source protocol statements, quoted rather than inferred from the later efficiency comparisons.

- Malek and Mousseau write that the configuration is "first pushed along a random direction until a negative eigenvalue appears" and "at each step … relaxed in the hyperplane perpendicular to it"; after the lowest eigenvalue passes their threshold, it is pushed along that eigenvector while the other directions are minimized (Phys. Rev. E 62, 7723 (2000), <doi:10.1103/PhysRevE.62.7723>, Sec. II, p. 7724). The same paragraph on Lanczos says its iterative scheme "can use the direction of the previous step as a seed".
- Marinica, Willaime, and Mousseau use ARTn for the iron interstitial landscape and introduce efficiency modifications in that application (Phys. Rev. B 83, 094119 (2011), <doi:10.1103/PhysRevB.83.094119>). The implementation-level account by Cancès, Legoll, Marinica, Minoukadeh, and Willaime describes basin relaxation in the hyperplane orthogonal to the fixed random deformation and activation as alternating an eigenvector move with projected steepest descent. It reports 15 Lanczos iterations for each eigenpair calculation (J. Chem. Phys. 130, 114711 (2009), <doi:10.1063/1.3088532>, Sec. III, pp. 114711-6-8).
- Jay et al. describe the standard workflow as random increments followed by hyperplane relaxation, with Lanczos delayed for "a few iterations"; activation follows the lowest eigenvector and each push is again followed by perpendicular relaxation (J. Chem. Theory Comput. 16, 6726 (2020), <doi:10.1021/acs.jctc.0c00541>, "Previous ARTn workflow"). The "ARTn parameters" section reports "6 steps of perpendicular relaxations, after each push", the first eigenpair evaluation "after the third pushing step", an activation count "increased from 5 to 25", and 16 Lanczos iterations (Jay et al. 2020, "ARTn parameters"). Equation 2 gives the 0.5 eV/Angstrom squared denominator floor and says the push cap is "set to 0.2 Angstrom". These reported values set the unit-bearing defaults here. `eigenvalue_threshold` defaults to -0.01 eV/Angstrom squared, at the conservative end of the commonly used -0.01 to -0.05 range; it remains a setter because the papers use system- and unit-dependent thresholds (Malek and Mousseau use a magnitude of $`10^{-3}`$ in Lennard-Jones units, while Cancès et al. tabulate -2 for their iron tests). `relaxation_step` is likewise explicit because a steepest-descent scale is unit dependent.

``` rust
use rgsaddle::{ArtNConfig, MinModeConfig, MinModeKind, MinModeSession};

let config = MinModeConfig::default()
    .with_kind(MinModeKind::Lanczos)
    .with_artn(ArtNConfig::default());
let mut search = MinModeSession::new(config, displaced_minimum, random_direction)?;
```

The point builder selects the same path with `Stencil::point(x).preset(Preset::Art)`; adding `.artn(ArtNConfig::default().with_eigenvalue_threshold(...))` directly enables it with changed controls. A benchmarking checkout whose optbench template maps the `[ini.SaddleSearch.artn]` table to this builder can reproduce a bounded smoke campaign with:

``` bash
OPTBENCH_ROOT=/path/to/optbench RGSADDLE_LIB=target/release/librgsaddle.so RGSADDLE_SRC=$PWD \
  python3 validation/benchmark/pt_island/campaign.py rgsaddle/saddle-artn-lanczos artn-lanczos.json 50
```

The command keeps the campaign's repetition 1, seed 20261016 and displacement sequence. This repository does not record a result from that smoke run.

### Keep one session across a host search

A host that climbs with its own optimizer keeps one session for the whole search. At each new centre it calls `set_position` (`rgsaddle_minmode_set_position`) with the gradient it already has, so the session does not evaluate the centre, then `estimate_mode` (`rgsaddle_minmode_estimate`). The previous mode seeds the next rotation. Dimer rotations also retain their Polak–Ribiere force and direction across a translation; a repeated estimate at exactly one centre restarts that rotational history. A failed surface evaluation leaves the retained rotation history unchanged, so a recoverable callback error does not turn the next estimate into a fresh rotation without notice. `set_mode` (`rgsaddle_minmode_set_mode`) replaces the seed and clears both rotational history and the carried curvature. `reset` clears them at a surface-epoch boundary. All three need ABI minor 5 and do not extend the minimum-mode configuration layout.

Lanczos through `rgsaddle_minmode_estimate` advances one Hessian action and keeps the Krylov basis until `set_position`, `set_mode`, or `reset`. Repeat the call until the host's own test on the mode passes. The basis grows to the free dimension rather than stopping at `krylov_dim`. After k actions the returned mode lies in the k + 1 Lanczos vectors: the last is the residual direction the k-th action already produced. In the Lanczos basis an eigenvector's components are the Lanczos polynomials at its eigenvalue (Parlett, The Symmetric Eigenvalue Problem, SIAM (1998), <doi:10.1137/1.9781611971163>, Ch. 7), and only the known k rows of the tridiagonal enter. The session evaluates them at an estimate of the lowest eigenvalue: the next Ritz value predicted with the last Lanczos diagonal, extrapolated with the two previous Ritz values by Aitken's delta-squared (Aitken, Proc. R. Soc. Edinburgh 46, 289 (1927), <doi:10.1017/S0370164600022070>) when those fall with shrinking steps. At the Ritz value the same formula is the plain Ritz vector. No surface call is added, and the reported curvature is still the Ritz value of the k vectors, an upper bound on the lowest eigenvalue. Sella 0.1.1 (Hermes, Sargsyan, Najm, and Zádor, J. Chem. Theory Comput. 15, 6536 (2019), <doi:10.1021/acs.jctc.9b00869>) expands by the same residual at this stage, where it has no Hessian yet to precondition with, and tests the Ritz vector of the vectors it has applied the Hessian to. On `lowest-eigenvector/lj38` that iteration and the plain Ritz vector both take about 16.8 actions per start. `MinModeSession::estimate_mode` and `step` still finish their own stop, the residual test or the torque window, before a translation (Olsen, Kroes, Henkelman, Arnaldsson, and Jónsson, J. Chem. Phys. 121, 9776 (2004), <doi:10.1063/1.1809574>). A dimer estimate is the full rotation.

These `MinModeConfig` fields set the cost of an estimate and of the translation:

| Field | Effect | Default |
|----|----|----|
| `difference` | `Forward`: one gradient per Hessian action, error $`O(dr)`$. `Central`: two, error $`O(dr^2)`$ | `Forward` |
| `rotation_angle_tol` | The dimer stops rotating when an iteration's trial or fitted optimal angle falls under this many radians; 0 turns the test off | five degrees |
| `rotation_tol` | Dimer rotational force, in curvature units. At 1e-4 and any looser value a dimer with `rotation_angle_tol` set to 0 also stops after one rotation once that force is under 1. An improved dimer with positive `rotation_angle_tol` leaves the classic window off unless `set_torque_window(Some(true))` enables it. A tighter value drops the default angle stop unless `with_rotation_angle_tol` set it explicitly. Lanczos reads this value as a dimensionless residual, the lowest Ritz residual divided by the absolute Ritz value, and, with `set_lanczos_rel_tol` unset, as the relative change of the lowest Ritz value; a Ritz value whose magnitude is at most 1e-14 of the curvature scale, the largest Hessian action norm the estimate has formed, divides the residual by that scale. Only then and at 1e-4 or looser does it infer the window that stops once two vectors leave that ratio under 1, dividing by the same scale when the Ritz value is that small | 1e-4 |
| `max_rotations` | Rotation cap for one dimer estimate | 20 |
| `max_move` | Largest per-atom translation. A curvature that is not negative takes one step along the mode that moves the largest atom by this length, or one of this Euclidean norm under `set_cg_translate`. The L-BFGS pairs and the FIRE velocity are kept while the mode turns by at most 45 degrees, and dropped past that cone | 0.2 |
| `seed_curvature` | The first empty L-BFGS step uses $`H_0 = 1/\lvert\lambda\rvert`$, and the first FIRE displacement uses that scale, when the step fits in `max_move`. Later steps are the stepper's own. `set_seed_curvature` sets the same switch on a live session | off |

From C, `difference` and `rotation_angle_tol` sit in `rgsaddle_minmode_config_t` and are read only when the config's `version.minor` is 5 or more. For config minors 5 through 62, `rotation_angle_tol` is read as given and a zeroed C struct keeps the angle test off. From minor 63, `rotation_angle_tol` set to 0 keeps the default five-degree angle stop at every `rotation_tol` unless flag bit 0, `RGSADDLE_MINMODE_EXPLICIT_ROTATION_ANGLE_TOL`, is set. The C++ helper `minmode_config` leaves that flag clear and `rotation_angle_tol` at 0, so at minor 63 it resolves to the five-degree stop and at older minors it keeps the stop off. Its `rotation_tol` value of 1e-3 is a rotational force in curvature units for the dimer, with the resolved angle stop keeping the inferred dimer torque window off. If the caller changes the helper's kind to Lanczos and leaves `set_lanczos_rel_tol` unset, that value is also the dimensionless Ritz tolerance and infers the Lanczos torque window. The Python point stencil does not take `rotation_angle_tol`; its dimer builder explicitly keeps the default five-degree stop at every `rotation_tol`. `rotation_tol` on that stencil defaults to 1e-4.

`set_torque_window` sets the torque window apart from `rotation_tol`. From C ABI minor 32 `rgsaddle_minmode_set_torque_window` does the same. `Some(false)` keeps a loose residual without the window. eOn's improved dimer does that with its `torque_min` of 0.1. `Some(true)` adds the window to a tighter residual or to an improved dimer. `None`, the default, infers the window from `rotation_tol` for Lanczos and for a dimer whose angle stop is off. Lanczos reads the same window, from C ABI minor 41 as well. Its first two vectors span the plane of a steepest-descent dimer rotation, and their Ritz vector is that dimer turned to the lowest curvature in the plane (Zeng, Xiao, and Henkelman, J. Chem. Phys. 140, 044115 (2014), <doi:10.1063/1.4862410>), so the window ends both estimates on the same rotational force. `Some(false)` runs a Lanczos estimate to its residual, as before minor 41. Under a host relative tolerance (`set_lanczos_rel_tol`, which the climbing image of a band and the connection driver set), `None` leaves the window off and `Some(true)` adds it.

`examples/minmode_calls.rs` with `RGSADDLE_BENCH_LANCZOS_WINDOW=1` runs Lanczos from the twelve seeded starts of that benchmark with the window off and at the default, into `validation/minmode_lanczos_window.csv`. The window-off searches are those of the estimate before minor 41, call for call. Calls are the median and interquartile range over the starts that converge in both arms, and steps and Hessian actions are summed over the same starts.

| System | Translator | Converged off / on | Same saddle | Calls off -\> on | Steps off -\> on | Actions off -\> on |
|----|----|----|----|----|----|----|
| LJ13 | FIRE | 4 / 3 | 0 | 26726 -\> 15489 | 2149 -\> 1267 | 24513 -\> 14179 |
| LJ13 | L-BFGS | 12 / 12 | 3 | 454 \[411, 485\] -\> 422 \[358, 476\] | 850 -\> 938 | 5453 -\> 4597 |
| LJ38 | FIRE | 12 / 12 | 7 | 3316 \[2860, 3680\] -\> 3106 \[2614, 3380\] | 5196 -\> 6164 | 35313 -\> 32857 |
| LJ38 | L-BFGS | 12 / 12 | 10 | 628 \[607, 680\] -\> 534 \[506, 588\] | 967 -\> 1004 | 7157 -\> 5564 |
| vacancy, 255 atoms | FIRE | 12 / 12 | 5 | 992 \[892, 1137\] -\> 1190 \[871, 1464\] | 1631 -\> 2178 | 10894 -\> 17236 |
| vacancy, 255 atoms | L-BFGS | 12 / 12 | 3 | 238 \[129, 385\] -\> 340 \[150, 549\] | 522 -\> 679 | 3153 -\> 4529 |
| Müller-Brown | FIRE | 12 / 12 | 12 | 348 \[322, 381\] -\> 347 \[321, 380\] | 1584 -\> 1584 | 2349 -\> 2334 |
| Müller-Brown | L-BFGS | 12 / 12 | 12 | 42 \[39, 43\] -\> 41 \[38, 42\] | 151 -\> 151 | 329 -\> 314 |

One LJ13 FIRE start converges in both arms. Where both arms converge, the window takes fewer calls on the two clusters, though LJ13 FIRE converges from one start fewer, and about the same on Müller-Brown. On the vacancy it takes more, with more steps and more actions. The climbs follow a different mode, and most LJ13 and vacancy starts reach another saddle, against five of twelve on LJ38 with FIRE and two with L-BFGS. The window's constants are the dimer's, eOn's `dimer_torque_max` after one rotation; nothing is fitted to these systems or to the pt-island campaign below.

### Stop the rotation on the force error it leaves

`set_rotation_stop_length` turns on the curvature-aware stop of Kästner and Sherwood (J. Chem. Phys. 128, 014106 (2008), <doi:10.1063/1.2815812>). From the rotational force $`F`$ and the curvature $`C`$ the dimer estimates the rotation still to come as $`\omega = \tfrac12 \arctan(F / \lvert C\rvert)`$, the trial angle it already uses. A translation of length $`L`$ along a mode that is $`\omega`$ off leaves a force error of about $`\lvert C\rvert L \lvert\sin\omega\rvert`$, and the rotation stops once that is at most `force_tol`. The curvature magnitude taken is the larger of $`\lvert C\rvert`$ and the two-mode estimate after the rotation, $`C - F\tan\omega`$: halfway between a negative and a positive mode the dimer reads $`C \approx 0`$ with 45 degrees still to turn (`validation/rotation_force_stop.py`). The stop adds to `rotation_tol`, the angle test, the torque window and `max_rotations`; whichever fires first ends the rotation.

Lanczos stops on the same bound. After $`j`$ actions the residual of the lowest Ritz pair, $`\lVert H y - \theta y\rVert`$, is the rotational force of the Ritz vector $`y`$ and $`\theta`$ is its curvature, so a positive length also accepts a Ritz pair whose residual satisfies the bound, beside the dimensionless `rotation_tol` residual and the relative Ritz-value test.

The length is the host's translation scale; 0, the default, turns the stop off, and a negative or non-finite length is an error. From C ABI minor 38 `rgsaddle_minmode_set_rotation_stop_length` does the same, the C++ `MinMode` wrapper has `set_rotation_stop_length`, and Python's `MinMode` takes `rotation_stop_length`.

`examples/minmode_calls.rs` with `RGSADDLE_BENCH_ROTATION_STOP=max_move` runs every system and translator of that benchmark from 12 seeded starts with the stop off and on at $`L`$ equal to `max_move` (0.2) and `force_tol` 1e-3. The following sums cover the starts where both arms reach the same saddle (energy within 1e-6, aligned RMSD within 1e-3). Their Lanczos rows predate the torque window of minor 41.

| System | Estimator | Translator | Same saddle | Force calls off -\> on | Rotations off -\> on |
|----|----|----|----|----|----|
| Müller-Brown | dimer | FIRE | 12/12 | 10415 -\> 10182 | 3929 -\> 3828 |
| Müller-Brown | dimer | L-BFGS | 12/12 | 748 -\> 748 | 326 -\> 326 |
| Müller-Brown | Lanczos | FIRE | 12/12 | 4013 -\> 4001 | 2369 -\> 2357 |
| Müller-Brown | Lanczos | L-BFGS | 12/12 | 492 -\> 480 | 329 -\> 317 |
| LJ13 | dimer | FIRE | 10/12 | 4211 -\> 4056 | 1639 -\> 1514 |
| LJ13 | dimer | L-BFGS | 12/12 | 1143 -\> 1143 | 381 -\> 381 |
| LJ13 | Lanczos | FIRE | 12/12 | 9003 -\> 9003 | 7241 -\> 7241 |
| LJ13 | Lanczos | L-BFGS | 12/12 | 6315 -\> 6315 | 5453 -\> 5453 |
| LJ38 | dimer | FIRE | 9/12 | 19159 -\> 19399 | 7063 -\> 7035 |
| LJ38 | dimer | L-BFGS | 8/12 | 3335 -\> 3334 | 1731 -\> 1730 |
| LJ38 | Lanczos | FIRE | 12/12 | 12824 -\> 12824 | 10456 -\> 10456 |
| LJ38 | Lanczos | L-BFGS | 12/12 | 8136 -\> 8136 | 7157 -\> 7157 |
| vacancy, 255 atoms | dimer | FIRE | 6/12 | 12907 -\> 12771 | 5881 -\> 5745 |
| vacancy, 255 atoms | dimer | L-BFGS | 12/12 | 2685 -\> 2683 | 1395 -\> 1393 |
| vacancy, 255 atoms | Lanczos | L-BFGS | 12/12 | 3687 -\> 3687 | 3153 -\> 3153 |

The vacancy Lanczos FIRE row converges from no start in either arm. The starts that differ are dimer FIRE and LJ38 dimer L-BFGS runs where both arms converge, to different saddles, or where neither converges; the stop changes the trajectory, and FIRE amplifies the change. At $`L`$ equal to the finite-difference `dr` (1e-3, `RGSADDLE_BENCH_ROTATION_STOP=dr`) the stop fires far earlier. It cuts the calls on every matched row, but fewer starts reach the same saddle, and three LJ38 dimer L-BFGS starts and one LJ38 dimer FIRE start that converge with the stop off do not converge with it on.

| System | Estimator | Translator | Same saddle | Force calls off -\> on | Rotations off -\> on |
|----|----|----|----|----|----|
| Müller-Brown | dimer | FIRE | 12/12 | 10415 -\> 5206 | 3929 -\> 1158 |
| Müller-Brown | dimer | L-BFGS | 12/12 | 748 -\> 659 | 326 -\> 241 |
| Müller-Brown | Lanczos | FIRE | 12/12 | 4013 -\> 3639 | 2369 -\> 1957 |
| Müller-Brown | Lanczos | L-BFGS | 12/12 | 492 -\> 401 | 329 -\> 238 |
| LJ13 | dimer | FIRE | 11/12 | 4615 -\> 3389 | 1795 -\> 779 |
| LJ13 | dimer | L-BFGS | 12/12 | 1143 -\> 972 | 381 -\> 176 |
| LJ13 | Lanczos | FIRE | 10/12 | 7147 -\> 4153 | 5733 -\> 2676 |
| LJ13 | Lanczos | L-BFGS | 1/12 | 447 -\> 362 | 383 -\> 286 |
| LJ38 | dimer | FIRE | 3/12 | 4095 -\> 2797 | 1497 -\> 571 |
| LJ38 | dimer | L-BFGS | 8/12 | 3335 -\> 3096 | 1731 -\> 1462 |
| LJ38 | Lanczos | FIRE | 12/12 | 12824 -\> 8158 | 10456 -\> 5706 |
| LJ38 | Lanczos | L-BFGS | 8/12 | 4904 -\> 3592 | 4303 -\> 2913 |
| vacancy, 255 atoms | dimer | FIRE | 2/12 | 2246 -\> 602 | 868 -\> 74 |
| vacancy, 255 atoms | dimer | L-BFGS | 9/12 | 863 -\> 677 | 319 -\> 133 |
| vacancy, 255 atoms | Lanczos | L-BFGS | 4/12 | 505 -\> 396 | 389 -\> 279 |

Neither length is better on every row, so the stop stays off unless a host asks for it.

### Seed the first translation from the mode curvature

`MinModeConfig::seed_curvature` is off unless a host sets it, and `MinModeSession::set_seed_curvature` does the same on a session that already exists. The C configuration and the point stencil leave it off, so those searches step as before. While the curvature `λ` along the mode is negative, no basin constraint is set, and the displacement `F/|λ|` fits in `max_move`, one translation uses that scale. L-BFGS does it when its memory is still empty, and stores the secant of that step. FIRE does it on its first move. Every later step is the stepper's own update, still capped by `max_move`. A step that would only hit the cap is left to the stepper: that capped move does not depend on `|λ|`. `reset` arms the seed again.

eOn 3.6.0 is the source of the L-BFGS half. `MinModeObjectiveFunction::knownCurvature` returns `-λ` once the mode curvature is negative, and `LBFGS::getStep` sets `H0 = 1/known` on the optimizer's first iteration (<https://github.com/TheochemUI/eOn/blob/v3.6.0/client/MinModeSaddleSearch.cpp> and `client/LBFGS.cpp`). The record <doi:10.5281/zenodo.18529496> is TheochemUI/eOn v2.9.0.1. In that release, and at tag v2.17.0, the opening scale is still a finite difference along the force, so that record is not this seed. After the first step the scale is `s·y / y·y` (Liu and Nocedal, Math. Program. 45, 503 (1989), <doi:10.1007/BF01589116>). The reflected force those steps follow is Equation 3 of Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026), <doi:10.3389/fchem.2026.1807063>. FIRE's later steps are its own integrator (Bitzek, Koskinen, Gähler, Moseler, and Gumbsch, Phys. Rev. Lett. 97, 170201 (2006), <doi:10.1103/PhysRevLett.97.170201>).

The following comparison gives the median of seven serial release runs after one warmup. Force calls are the cost counted by Goswami, AIP Advances 15, 085210 (2025), <doi:10.1063/5.0283639>. `examples/minmode_trust.rs` is the run. Both columns use the dimer. Calls count every gradient, the centre and the rotations included. The step cap is 400 on the quadratic, 800 on the double well and the 12-dimensional diagonals, and 1500 on Müller-Brown. Every search converged.

| System             | Translator | Calls off | ms off | Calls on | ms on |
|--------------------|------------|-----------|--------|----------|-------|
| quadratic          | FIRE       | 35        | 0.023  | 35       | 0.023 |
| quadratic          | L-BFGS     | 11        | 0.006  | 11       | 0.006 |
| double well        | FIRE       | 42        | 0.027  | 42       | 0.028 |
| double well        | L-BFGS     | 18        | 0.010  | 18       | 0.010 |
| Müller-Brown       | FIRE       | 543       | 0.322  | 491      | 0.290 |
| Müller-Brown       | L-BFGS     | 46        | 0.032  | 84       | 0.058 |
| 12-D, curvature 2  | FIRE       | 27        | 0.017  | 27       | 0.018 |
| 12-D, curvature 2  | L-BFGS     | 9         | 0.005  | 9        | 0.006 |
| 12-D, curvature 40 | FIRE       | 131       | 0.082  | 131      | 0.088 |
| 12-D, curvature 40 | L-BFGS     | 11        | 0.007  | 11       | 0.007 |

Müller-Brown with FIRE is the row that improves. Müller-Brown with L-BFGS takes 84 calls instead of 46 since that single secant scales poorly across the rest of the surface. The curvature-40 searches take the same number of calls either way. The switch stays off.

### A stalled FIRE step on a stiff mode

FIRE 2.0 keeps its opening timestep through the initial delay (Guénolé, Nöhring, Vaid, Houllé, Xie, Prakash, and Bitzek, Comput. Mater. Sci. 175, 109584 (2020), <doi:10.1016/j.commatsci.2020.109584>). Minimum mode FIRE opens at 1.0 with a ceiling of 2.5, matching eOn. On a stiff mode the harmonic length `|F|/|λ|` can still be far under the atom cap. `set_fire_curvature`, on by default, waits until neither the force nor the energy has dropped for 2000 steps and `|λ|` is past 4, then takes one step of length `|F|/slope` along the reflected force of Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026), <doi:10.3389/fchem.2026.1807063>, at most 0.05, provided the energy does not rise by more than 1e-3. A shorter trial is tried when that step would. The probe then stays in place while the curvature remains that steep, so the integrator cannot rebuild the cycle. A search that is still descending is unchanged. `set_fire_curvature(false)` is the previous integrator. L-BFGS does not read the switch. No C field was added. `RGSADDLE_ABI_MINOR` is 34.

`set_cg_translate` replaces the translator with a Polak-Ribiere step perpendicular to the mode and a Newton step along it (Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008), <doi:10.1063/1.2815812>; Baker, J. Comput. Chem. 7, 385 (1986), <doi:10.1002/jcc.540070402>). `set_lbfgs_project` drops the component of each stored L-BFGS pair along the mode after a turn inside the 45 degree cone. Both are off.

`set_lbfgs_rotate` chooses the dimer rotation plane by L-BFGS in the tangent space of the dimer vector (Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008), <doi:10.1063/1.2815812>). The angle in that plane and the extrapolated trial gradient stay the modified Newton step, the memory restarts at each estimate, and the switch is off unless a host sets it. Lanczos does not read it.

The table is twelve seeds from base 20261111, release, cap 0.2, from `examples/minmode_calls.rs`. Force calls are counted as in Goswami, AIP Advances 15, 085210 (2025), <doi:10.1063/5.0283639>, without the energy read after the search. A pair is the same saddle when both searches converge, the energies agree to 1e-6, and the aligned root-mean-square distance is under 1e-3. The calls and the milliseconds are the median of the matched pairs, and the bracket is the interquartile range. `validation/minmode_translator.csv` is every seed. Its Lanczos rows predate the torque window of minor 41.

| System       | Kind    | Method | Matched | Calls off           | Calls on            |
|--------------|---------|--------|---------|---------------------|---------------------|
| LJ13         | dimer   | FIRE   | 12/12   | 409 \[365, 458\]    | 409 \[365, 458\]    |
| LJ13         | dimer   | L-BFGS | 12/12   | 94 \[93, 96\]       | 94 \[93, 96\]       |
| LJ13         | Lanczos | FIRE   | 12/12   | 726 \[677, 764\]    | 726 \[677, 764\]    |
| LJ13         | Lanczos | L-BFGS | 12/12   | 454 \[411, 485\]    | 454 \[411, 485\]    |
| LJ38         | dimer   | FIRE   | 12/12   | 2038 \[1746, 2449\] | 2038 \[1746, 2449\] |
| LJ38         | dimer   | L-BFGS | 12/12   | 408 \[374, 784\]    | 408 \[374, 784\]    |
| LJ38         | Lanczos | FIRE   | 12/12   | 1070 \[1062, 1086\] | 1070 \[1062, 1086\] |
| LJ38         | Lanczos | L-BFGS | 12/12   | 628 \[607, 680\]    | 628 \[607, 680\]    |
| vacancy-255  | dimer   | FIRE   | 11/12   | 3319 \[1536, 5447\] | 3319 \[1536, 5447\] |
| vacancy-255  | dimer   | L-BFGS | 12/12   | 98 \[94, 104\]      | 98 \[94, 104\]      |
| vacancy-255  | Lanczos | FIRE   | 0/12    | \-                  | \-                  |
| vacancy-255  | Lanczos | L-BFGS | 12/12   | 238 \[129, 385\]    | 238 \[129, 385\]    |
| Müller-Brown | dimer   | FIRE   | 12/12   | 860 \[662, 921\]    | 860 \[662, 921\]    |
| Müller-Brown | dimer   | L-BFGS | 12/12   | 59 \[49, 64\]       | 59 \[49, 64\]       |
| Müller-Brown | Lanczos | FIRE   | 12/12   | 342 \[315, 346\]    | 342 \[315, 346\]    |
| Müller-Brown | Lanczos | L-BFGS | 12/12   | 42 \[39, 43\]       | 42 \[39, 43\]       |

Vacancy Lanczos FIRE with the probe off converges on 0 of 12 seeds. With the probe on it converges on 12 of 12, so the matched column is empty. Those twelve searches take 25820 \[25310, 27241\] calls and 9396.760 \[8944.507, 9878.244\] ms. The unmatched vacancy dimer seed, 10372713005381289396, converges on neither side. LJ38 dimer L-BFGS uses 408 calls where FIRE uses 2038, but on LJ13 dimer only 4 of 12 L-BFGS searches land on the FIRE saddle. Conjugate gradients match 0/12 there, projected L-BFGS 4/12, Barzilai-Borwein 2/12, and quick-min 1/12. The default translator stays FIRE. The Gaussian-process surrogate in Goswami, Masterov, Kamath, Peña-Torres, and Jónsson, J. Chem. Theory Comput. 21, 7935 (2025), <doi:10.1021/acs.jctc.5c00866>, belongs to a separate surrogate-assisted workflow.

### Buffers

A dimer estimate keeps one set of buffers for all its rotations: the rotational force, its conjugate direction, and the trial and rotated dimers. Lanczos keeps its Krylov vectors, residual, coefficients and the tables of its Ritz solve in the session, and moves each Hessian action into the Krylov block it hands back. A finite-difference action shifts the point in a buffer of its call and forms the difference in the gradient the surface returned. Outside the surface, a longer rotation or a larger Krylov space allocates nothing more, and every estimate and step is bitwise what it was. The dimer is the reflection of Goswami, Gunde and Jonsson, Front. Chem. 14 (2026), <doi:10.3389/fchem.2026.1807063>, Eq. 9, and Goswami (2026), arXiv:2603.10992, Eqs. 2.14-2.16, on the rotation of Henkelman and Jonsson, J. Chem. Phys. 111, 7010 (1999), <doi:10.1063/1.480097>. The Lanczos estimate is that of Olsen, Kroes, Henkelman, Arnaldsson and Jonsson, J. Chem. Phys. 121, 9776 (2004), <doi:10.1063/1.1809574>.

`examples/band_scaling.rs` runs up to 300 steps of each search from the midpoint of its adatom hop, seeded with the hop direction, in the paired runs of `howto/band`. The time saved per surface call is fixed, so it shows only where the surface is cheap: Lanczos runs 1.11 (1.07-1.13) times as fast as the parent at 38 atoms, 1.04 (1.03-1.04) at 128 and 1.01 (1.00-1.02) at 256, and the dimer 1.03, 1.02 and 1.02, with 8 to 11 of 12 pairs won. At 256 atoms both searches converge at step 108, as they do on the parent. These runs predate the torque window of minor 41, which changes the Lanczos searches.

### Read a pt-island campaign miss

The optbench pt-island campaign displaces the Pt island from its minimum, climbs, pushes off the saddle 0.2 along the mode on either side and minimizes both, as eOn's client does (Chill, Welborn, Terrell, Zhang, Berthet, Pedersen, Jónsson, and Henkelman, Modelling Simul. Mater. Sci. Eng. 22, 055002 (2014), <doi:10.1088/0965-0393/22/5/055002>; Goswami, Gunde, and Jónsson, Front. Chem. 14 (2026), <doi:10.3389/fchem.2026.1807063>; Goswami, arXiv:2510.21368 (2025)). Its goal is 27 distinct saddles under 1.5 eV that connect to the reactant. The driver files every other converged index-1 saddle under `divergence`: one whose endpoints both leave the reactant (disconnected), one 1.5 eV or more up, and a repeat (duplicate). None of these is a climb that ran away. `validation/benchmark/pt_island/export.py` gives each search the first of disconnected, over 1.5 eV and duplicate that applies, and `wrong_stationary` for a converged point of another index.

A disconnected search is a saddle that does not border the reactant, not a bad push-off. `pushoff.py` replays the first 100 catalog searches of each method and compares the mode the driver pushes off along with the lowest eigenvector of its central-difference Hessian. On develop f5eb736 the mode is a unit vector within 0.971 of that eigenvector on all 400, and pushing off along the eigenvector instead gives the same verdict on all 400. On 8fa0eb15 the verdicts of FIRE and rotation-skip agree on 198 of 199 index-1 points, and the one that differs connects only along the session mode. For the dimer methods the largest atom displacement of a disconnected saddle from the reactant has median 2.6 to 3.6 A, against 1.8 to 1.9 A for a connected one.

What changed the disconnected count is the dimer rotation history that 116b92e keeps across translations (`explanation`, the dimer of Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999), <doi:10.1063/1.480097>). 0.2.2 (2db34b42) and 8fa0eb15 lack it; develop has it from ef1fd64, a merge that main fast-forwards to. Over the first 40 searches rotation-skip leaves 31 disconnected on 06c55c5, 16 with 116b92e on that base, 29 on 8fa0eb15 and 9 from ef1fd64 on (`validation/benchmark/pt_island/results/bisect.csv`). `pinned.py` replays dimer FIRE searches 1, 2, 5 and 18 and rotation-skip search 62. It fails on 2db34b42 and 8fa0eb15, where FIRE 1 reaches a 1.2 eV saddle between two other states and rotation-skip 62 an index-3 point 16 A out, and passes on develop, where FIRE 1 is the 0.60 eV hop, FIRE 2 repeats it and rotation-skip 62 is an index-1 saddle at 3.4 eV. FIRE 18 is disconnected on 8fa0eb15, on develop and in eOn.

The table is the first 200 catalog searches (seed 20261016) on 8fa0eb15 and then 2000 on develop f5eb736, from `results/main` and `results/develop` under `validation/benchmark/pt_island`, with eOn 3.5.0's classic dimer and L-BFGS (conda-forge build 7ec1840) on the same starts, judged on optbench's surface by `eon_catalog.py`. Connected counts the saddles toward the goal and unique the distinct connected saddles of any barrier. eOn's aborts are climbs past its 5 eV `max_energy`.

| Code | Method | Searches | Connected | Disconnected | Over 1.5 eV | Duplicate | Wrong stationary | eOn abort | Unique | Force calls per search |
|----|----|----|----|----|----|----|----|----|----|----|
| 8fa0eb15 | dimer FIRE | 200 | 15 | 84 | 36 | 65 | 0 |  | 33 | 1020 |
| 8fa0eb15 | dimer L-BFGS | 200 | 14 | 92 | 40 | 54 | 0 |  | 31 | 472 |
| 8fa0eb15 | rotation-skip | 200 | 11 | 134 | 30 | 23 | 2 |  | 29 | 548 |
| 8fa0eb15 | Lanczos L-BFGS | 200 | 10 | 8 | 19 | 163 | 0 |  | 23 | 637 |
| eOn | classic dimer | 200 | 13 | 65 | 29 | 59 | 0 | 34 | 26 | 482 |
| f5eb736 | dimer FIRE | 2000 | 20 | 618 | 316 | 1045 | 0 |  | 72 | 1049 |
| f5eb736 | dimer L-BFGS | 2000 | 22 | 729 | 359 | 888 | 2 |  | 86 | 460 |
| f5eb736 | rotation-skip | 2000 | 23 | 721 | 388 | 868 | 0 |  | 86 | 445 |
| f5eb736 | Lanczos L-BFGS | 2000 | 17 | 63 | 177 | 1743 | 0 |  | 56 | 620 |
| eOn | classic dimer | 2000 | 23 | 622 | 286 | 659 | 0 | 410 | 62 | 463 |

One FIRE search on f5eb736 stops short of an index-1 point. The first 200 of f5eb736 leave 56, 67, 65 and 8 disconnected for the four methods, against eOn's 65. eOn reaches the goal at search 5678, with 23 at search 1467 and 24 at

1.  

Force calls per search include both endpoint minimizations and not the Hessian of the index check. The wall seconds in `summary.csv` are the driver's whole search, Hessian included, on eight shared cores, and eOn's are its client alone.

The Lanczos estimate (Olsen, Kroes, Henkelman, Arnaldsson, and Jónsson, J. Chem. Phys. 121, 9776 (2004), <doi:10.1063/1.1809574>) follows the lowest mode out of the basin to the nearest saddles: 1729 of its 1743 duplicates are the 0.60, 0.62 and 0.99 eV hops, from epicentres spread 273 to 302 over the seven island atoms. The displacement is the host's and is eOn's: a random atom of the island and its neighbours within 3.3 A, each search drawing in turn from one generator seeded with the campaign seed. On the first 200 starts eOn's Lanczos repeats the 0.60 and 0.62 eV hops in 157 of its 171 connected repeats (`searches_eon_lanczos.csv`).

The repeats came from where the estimate stopped rather than from the mode it reached. `results/torque_window` runs the campaign again on 8bb8f88, before the torque window of minor 41, and on 3b67101, with it. `modes.py` replays the first 300 climbs of a method through `rgsaddle_minmode_step` and follows the session mode, here for stock Lanczos and the dimer on 8bb8f88 and for Lanczos in the window and a dimer without it on 3b67101. In all four every climb converges to a point of Hessian index 1, where the session mode overlaps the lowest eigenvector by 0.98 or more but for one saddle of the dimer without the window, at 0.92. After the first estimate the modes of stock Lanczos and of the dimer overlap the lowest eigenvector at the start by a median 0.60 and 0.59. Stock Lanczos then runs every estimate to its residual, a median 7.2 surface calls per translation against the dimer's 3.3. Converged afresh at each step, the mode leads its climbs to negative curvature sooner and lower: at a median step 3, 1.37 eV over the reactant with no atom more than 0.53 A from it, against step 4, 1.85 eV and 0.75 A for the dimer. They end on the nearest saddles, with a median barrier of 0.62 eV against 1.20 eV. The dimer with `rotation_tol` 1e-6 (`dimer-lbfgs-tight.toml`), which leaves the window off and rotates up to its `max_rotations` of 20 at almost every step, climbs as stock Lanczos does: 22 calls per translation, step 3, 1.30 eV, 0.52 A and a 0.60 eV barrier. From 196 of 300 starts it reaches the saddle stock Lanczos reaches, where the stock dimer does from 94 (`same_saddle.py`). Lanczos in the window climbs as the dimer does: 3.2 calls per translation, step 4, 1.94 eV, 0.76 A and a 1.48 eV barrier, and it reaches the dimer's saddle from 134 of 300 starts. The translator, the start, the frozen atoms and the judging are the same in all four, so the climbs part where the estimates stop.

| Code | Method | Searches | Connected | Disconnected | Over 1.5 eV | Duplicate | Wrong stationary | Unique | Force calls per search |
|----|----|----|----|----|----|----|----|----|----|
| 8bb8f88 | dimer L-BFGS | 300 | 16 | 106 | 50 | 128 | 0 | 42 | 461 |
| 3b67101 | dimer L-BFGS, `rotation_tol` 1e-6 | 300 | 15 | 8 | 18 | 259 | 0 | 30 | 1762 |
| 8bb8f88 | Lanczos L-BFGS | 300 | 11 | 12 | 22 | 255 | 0 | 25 | 621 |
| 3b67101 | Lanczos L-BFGS | 300 | 16 | 140 | 50 | 94 | 0 | 36 | 465 |
| both | dimer FIRE | 2000 | 21 | 615 | 326 | 1035 | 0 | 70 | 1018 |
| both | dimer L-BFGS | 2000 | 22 | 729 | 359 | 888 | 2 | 86 | 459 |
| both | rotation-skip | 2000 | 23 | 721 | 388 | 868 | 0 | 86 | 445 |
| 8bb8f88 | Lanczos L-BFGS | 2000 | 17 | 63 | 177 | 1743 | 0 | 56 | 620 |
| 3b67101 | Lanczos L-BFGS | 2000 | 21 | 944 | 364 | 671 | 0 | 74 | 463 |
| 3b67101 | Lanczos L-BFGS | 18171 | 27 | 8430 | 3663 | 6046 | 3 | 145 | 465 |

In the window Lanczos misses as the dimers do, on disconnected and over-barrier saddles, and in 2000 searches it finds 21 connected saddles where it found 17 and 74 distinct ones where it found 56, at 463 force calls a search instead of 620. Run on to the catalog's stop of 27 connected saddles or 20000 searches, it finds its 26th at search 3776 and the 27th, a sixth 1.49 eV saddle, at search 18171 (`saddles_lanczos_3b67101.csv`), in 8445282 force calls. The dimer rows are those of both commits: their searches agree one for one (`searches_sha256` in `summary.csv`). Three dimer FIRE searches and two of the long Lanczos run stop at the 1000-step cap short of an index-1 point. Wall seconds in `summary.csv` are on one core each of a shared eight-core machine and are not compared.

`validation/benchmark/pt_island/campaign.py` runs a method; `OPTBENCH_ROOT` names an optbench checkout (18fa13dca), `RGSADDLE_LIB` the library and `RGSADDLE_SRC` its source. For `results/torque_window`, `proxy.py` wrote `summary.csv` at 300 and 2000 searches and at the end of each run, and the saddles both Lanczos runs found, and `same_saddle.py` numbered the saddles of the four `modes.py` replays (`same_saddle.csv`).

## One force-Fourier dimer step

`dimer_rotational_force`, `dimer_trial_angle`, and `dimer_modified_newton_step` are single steps. `DimerLbfgsPair` is one caller-owned L-BFGS pair and `DimerNewtonStep` is the dimer direction, curvature, and image those steps return. The session dimer does not call them.

`dimer_rotational_force` builds `F1 = -G1` and `F2 = -2 G0 + G1` (Henkelman and Jónsson, J. Chem. Phys. 111, 7010 (1999), <doi:10.1063/1.480097>; Heyden, Bell, and Keil, J. Chem. Phys. 123, 224101 (2005), <doi:10.1063/1.2104507>). A missing variance removes the raw dot with the dimer vector and does not divide by its squared norm. A diagonal variance fills non-positive entries with the mean of the positive ones. No positive entry, a denominator that is not finite and positive, or a non-finite weighted vector uses the isotropic projection. An optional basis then replaces the force by `Q Q^T` times it, one column at a time, without requiring the columns to be orthonormal.

`dimer_trial_angle` is `0.5*atan2(0.5*norm, abs(C))`. A zero norm returns zero for every finite curvature, including a zero curvature. A negative norm returns a negative angle. `rotation_force_error` uses `atan2(|F|, |C|)/2` and is a different angle (Kästner and Sherwood, J. Chem. Phys. 128, 014106 (2008), <doi:10.1063/1.2815812>).

`dimer_modified_newton_step` takes one force-Fourier angle in that L-BFGS plane (Heyden, Bell, and Keil (2005), <doi:10.1063/1.2104507>; Kästner and Sherwood (2008), <doi:10.1063/1.2815812>). Pairs are oldest first. A pair is kept when `s·y` is finite and positive. `H0` starts at 0.01 and each kept pair replaces it. The angle follows the unit oriented force, so a plane vector that points against the force still rotates with the force. A trial angle strictly below the tolerance writes the unit dimer vector and does not evaluate the image. A zero in-plane force has trial angle zero for every finite curvature, so a tolerance above zero does the same. A tolerance of zero or a finite negative tolerance is non-finite and writes nothing since a zero angle is not strictly below that tolerance. NaN and negative infinity are invalid. The in-plane length is the ordinary Euclidean norm when the sum of squares is finite, and is scaled by its largest absolute component when those squares overflow, so a finite force still rotates when the length fits. Only an exactly zero in-plane force takes that zero-angle path. Midpoint gradient (8e307, 0.25), image gradient (0, 0), unit vector (1, 0), and separation 0.2 have a finite force and a non-finite curvature, which writes nothing. The caller keeps the pair history.

From C, `rgsaddle_minmode_set_hvp` (ABI minor 81) registers an analytic Hessian action for `rgsaddle_minmode_step` and `rgsaddle_minmode_estimate`, and `MinMode::set_hvp` wraps it. A null function restores gradient finite differences.
