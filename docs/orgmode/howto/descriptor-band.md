# Descriptor-space NEB

Enable the optional `descriptor` Cargo feature (`--features descriptor`, or `--features capi,descriptor` for the C ABI) to run nudged elastic bands in a differentiable structural descriptor metric backed by `rgdesc`.

## Riemannian metric and chart

`DescriptorChart` wraps any `rgdesc_core::Descriptor` (SOAP, ACE, inverse distance, Morse pair, Steinhardt) together with atomic numbers, an optional periodic cell, and a moving-atom mask. Given positions $`x \in \mathbb{R}^{3N}`$ and analytic Jacobian $`J(x) = \partial p / \partial x`$, the induced pullback metric on the $`k`$-dimensional horizontal subspace (free of global rigid translations and rotations for isolated systems, or free of global translations for periodic cells) is assembled with compensated `dot2` summation and regularized by closed-form Oracle Approximating Shrinkage (OAS; Chen et al., IEEE Trans. Signal Process. 2010):

``` math
G(x) = J(x)^\top J(x) + \lambda_{\mathrm{eff}} I,
\qquad
\lambda_{\mathrm{eff}} = \frac{\rho}{1 - \rho}\,\frac{\operatorname{tr}(J(x)^\top J(x))}{k},
```

which is the OAS shrinkage estimate $`(1 - \rho) J^\top J + \rho \, \operatorname{tr}(J^\top J)/k \, I`$ divided by $`1 - \rho`$. The coefficient $`\rho \in (0, 1]`$ comes in closed form from the trace and Frobenius norm of $`J(x)^\top J(x)`$. The sample count is `rgdesc_core::oas_sample_count`: $`\min(n_{\mathrm{active}}, N(N-1)/2 - F(F-1)/2)`$ in a free cell, where $`F`$ is the number of atoms whose three coordinates are frozen, and the active-row count when any cell direction is periodic. Leaving `DescriptorMetricConfig::damping` at its default `0.0` needs no hand-tuned damping constant. At the clip $`\rho = 1`$ the divided ridge $`\rho/(1-\rho)`$ diverges, and the band takes that limit: the descriptor spring and the descriptor-tangent weight vanish, and the fold guard keeps the rigid-mode-free chord. Substituting $`\lambda_{\mathrm{eff}} = \operatorname{tr}(J^\top J)/k`$ is a different metric and jumps against an image whose $`\rho`$ is only just below 1. An explicit positive `damping` $`\lambda`$ replaces OAS with the Tikhonov ridge $`\lambda_{\mathrm{eff}} = \lambda`$, or $`\lambda_{\mathrm{eff}} = \lambda \, \lVert J \rVert_F^2 / n_{\mathrm{free}}`$ over the $`n_{\mathrm{free}}`$ unfrozen coordinates with `with_scale_normalized_damping`.

`DescriptorChart` implements `rgsaddle::GeodesicChart`, so `geodesic_path` initializes bands directly along descriptor-space geodesics. For descriptors with exact second-order derivatives (`supports_second_order`), `DescriptorChart` also exposes exact isometric-graph Levi-Civita Riemannian geometry via `pullback_metric`, `curvature_adaptive_step`, `parallel_transport`, `riemannian_hvp`, `riemannian_newton_cg`, `normal_curvature`, and `scalar_curvature`.

## Descriptor-space CI-NEB optimizer

The `descriptor_band` module exports `DescriptorMetricConfig`, `DescriptorChart`, `DescriptorBandSession`, `DescriptorBandReport`, and `DescriptorSpaceOptimizer`. It computes descriptor-space tangents (with optional projection onto the image of $`J(x)`$), energy-weighted or uniform descriptor-space springs, and climbing-image force reflection under $`G(x)`$, then solves the constrained pullback to obtain bounded Cartesian image updates. For isolated systems without frozen atoms, neighbor chords in the chart-fold regularity safeguard are Kabsch-aligned onto each image before forming internal tangents, preserving exact $`E(3)`$ invariance across arbitrary rigid endpoint rotations. Activating the climbing image or switching the climbing image index resets the internal L-BFGS curvature history so stale pre-climbing pairs never distort saddle ascent. `DescriptorBandSession` supports frozen substrate constraints via `with_frozen_atoms` and `with_frozen_coordinates`, configurable L-BFGS curvature memory via `with_lbfgs_history`, explicit scale-normalized Frobenius Tikhonov damping via `with_scale_normalized_damping`, descriptor pullback-metric preconditioning via `with_metric_optimizer` (installing `rgmin::PreconSpec::DescriptorBand` on the band solver; bands with frozen coordinates are refused), and optional parameter-free curvature-adaptive second-order Levi-Civita geodesic step retraction via `with_geodesic_retraction` (queried with `geodesic_retraction_enabled`).

Configurations can be constructed directly from a boxed `Descriptor` or decoded from a single-source Cap'n Proto `RgDescConfig` wire message via `DescriptorSpaceOptimizer::from_capnp_bytes` (`rgdesc-conf` + `rgconf::descriptor_capnp`). The lighter `descriptor-core` Cargo feature enables the full descriptor-space engine without requiring Cap'n Proto.

## Off-path climbing image in descriptor space

The `descriptor-core` feature enables `descriptor_ocineb`. The `descriptor` feature includes `descriptor-core`. The module runs OCI-NEB on a descriptor-metric band. OCI-NEB is the off-path climbing image nudged elastic band. Goswami, Gunde, and Jónsson introduced OCI-NEB. The paper is Frontiers in Chemistry, volume 14, article 1807063 (2026). The DOI is <doi:10.3389/fchem.2026.1807063>. `OcinebSession` shares the defaults of `trigger_factor`, `trigger_force`, `angle_tol`, `stability_count`, `max_mmf_steps`, and `restore_unhelpful`. `initial_threshold` floors at twice the force tolerance. `DescriptorOcinebConfig` defaults `force_tol` to 0.03 eV/Angstrom, so its floor is 0.06 eV/Angstrom. `OcinebConfig` uses the band default `force_tol` of 1e-3 eV/Angstrom, so its floor is 0.002 eV/Angstrom.

`DescriptorOcinebSession::new` takes a band, a chart, and a config. The band is a `DescriptorBandSession`. Turn its climbing image on, or the session only takes band steps. The chart is a `DescriptorChart`. Give the chart the descriptor and frozen coordinates of that band. `new` does not inspect the band or the chart. The config is a `DescriptorOcinebConfig`. That struct is non-exhaustive. Build it from `Default` and the builders below. `trigger_force` is a public field and has no builder. Assign that field after `Default`.

`Default` sets `minmode` to `MinModeConfig::default`. `trigger_factor` defaults to 0.31. `trigger_force` defaults to 0, in eV/Angstrom. `angle_tol` defaults to 0.85. `stability_count` defaults to 5. `max_mmf_steps` defaults to 1000. `force_tol` defaults to 0.03, in eV/Angstrom. `restore_unhelpful` defaults to false.

`with_minmode` replaces `minmode`. The climb copies `minmode`. It then sets `force_tol` to `f64::MIN_POSITIVE`, the smallest positive normal `f64`. It sets `saddle_check` to none. Other controls on `minmode` are kept. `with_trigger_factor` sets the relative trigger. A value of 0 lets the first threshold use the absolute `trigger_force`. `with_angle_tol` sets the alignment floor. `with_stability_count` sets the stability latch. `with_max_mmf_steps` sets the climb budget per hand-off. `with_force_tol` sets the Cartesian tolerance, in eV/Angstrom. `with_restore_unhelpful` sets `restore_unhelpful`.

`new` returns `SaddleError::Invalid` when a control is outside its domain. `trigger_factor` and `trigger_force` must be finite and non-negative. `angle_tol` must lie from `MIN_ALIGNMENT` minus 1e-4 through 1. `MIN_ALIGNMENT` is $`1/\sqrt{2}`$. `force_tol` must be finite and positive. `stability_count` must be non-negative. `max_mmf_steps` must be positive.

`step` takes one band step, or one climb step when a climb is active. The first finite band force becomes the baseline. The first band step stores the hand-off threshold. `initial_threshold` reads that step's band force. One term is that force times `trigger_factor`. When `trigger_factor` is 0, one term is `trigger_force`. Otherwise that term is 0. One term is twice `force_tol`. The stored threshold is the largest of those three terms. Later band steps keep the stored threshold until a hand-back replaces it. The stability counter starts at 0. It increments when the climbing index matches the previous band step. A new index, or no climbing image, stores that index and sets the counter to 0. The counter is 0 on the first report of an index. A hand-off calls `should_trigger`, and the band step must not have converged. The counter must exceed `stability_count`. The climbing index must name an interior image. The band force must be strictly under the threshold. With the default 5, the counter first exceeds 5 on the seventh consecutive report with the same index. The step that arms the climb still reports `OcinebPhase::Band`. The climb starts on the next step.

The climb uses whitened coordinates of the pullback metric. `rgdesc` builds a basis of the constraint-free subspace. That basis is orthonormal in $`G_{\lambda}`$. The scale is the square root of the mean `metric_norm_sq` of the `z_basis` rows. The orthonormal basis is multiplied by that scale. The module notes call that scale the root of the mean metric eigenvalue. A length in the whitened coordinates is an Angstrom on average. The step limits in `MinModeConfig` keep their meaning. The position is $`x = x_0 + E y`$, with $`E`$ the scaled basis. The whitened gradient is $`E^{\top} \nabla E`$. The whitened Hessian is $`E^{\top} H E`$. Here $`\nabla E`$ is the Cartesian energy gradient. Sylvester's law keeps the inertia of the constraint-free Hessian. The climb therefore reaches the same saddles and the same Morse indices as a Cartesian climb. The steps are measured in the metric of the band. The tangent uses the metric inner product of the basis with one chord. That chord runs from the previous image to the next image. The product is then divided by the scale. The whitened climb excludes no mode. A frozen coordinate keeps the free Cartesian directions in the basis. With no frozen coordinate, that basis removes translations. A cell with a periodic lattice vector does not remove rotations. With no periodic lattice vector and at least two atoms, it also removes the rigid rotations about the centroid. A rotation that vanishes, as about the molecular line of a linear molecule, is dropped.

Each climb step reads the force at the centre, before that step moves. The force is the largest absolute Cartesian component in the free subspace. The tolerance test runs before the alignment test. Negative curvature at or under `force_tol` converges even if alignment is low. `set_image` writes that centre onto the climbing image. Frozen coordinates stay in place, and the band solver is rebuilt. The status is `OcinebStatus::Converged`, and `fell_back` is false. Convergence does not change the threshold.

Otherwise the climb returns to the band if any of three tests hit. One test is a curvature that is not negative. Another is an `alignment` below `angle_tol`. The last is a climb of `max_mmf_steps` steps. Climb threshold updates use the stored baseline, or the entry force when no baseline exists. A helpful exit has negative curvature and a lower force than the entry. It writes the centre and re-arms with `success_threshold`. The uncapped value is the new force times a factor. The factor is 1/2 plus 2/5 of the new force over the entry force. An entry force of 0 or less contributes 0 before the cap. The cap is `initial_threshold` with a zero absolute trigger. `fell_back` is true when curvature was not negative or alignment missed. A return caused only by the step cap leaves `fell_back` false. An unhelpful exit re-arms with `backoff_threshold`. Alpha is the measured alignment, clamped to the unit interval. The penalty is 1/2 plus 1/2 of alpha. The threshold is that baseline times `trigger_factor` times the penalty. It is at least twice `force_tol`. A curvature that is not negative still uses the measured alignment. An unhelpful exit can still have negative curvature. `restore_unhelpful` false writes the centre in that case. `restore_unhelpful` true keeps the entry image in that case. A curvature that is not negative keeps the entry image either way. Every hand-back sets the counter to 0 and clears the stored index. It also replaces the threshold. The next report with an index starts a new streak at 0.

`positions` is the band array, with shape `[n_images, 3 * n_atoms]`. `energies` come from the last band step. `phase` is the solver the next `step` runs. It is `OcinebPhase::MinMode` from the step that arms a climb until the climb ends. Otherwise `phase` is `OcinebPhase::Band`. This session does not report `OcinebPhase::Align`. `threshold` is the hand-off threshold in eV/Angstrom. It is absent before the first step.

`run` calls `step` at least once. Another call needs `OcinebStatus::Running`. It also needs the step count to stay below `max_steps`.

Each `step` returns a `DescriptorOcinebReport`. `phase` on the report is `OcinebPhase::Band` or `OcinebPhase::MinMode`. `status` is an `OcinebStatus`. `max_force` is the band force after a band step, in eV/Angstrom. On a climb step, `max_force` is the centre force above. `ci_index` is the climbing index, or none before one is armed. `iteration` counts steps taken by the session. `curvature` is the curvature along the mode, in the metric. `alignment` is the absolute cosine of the mode and the tangent. Both are `NaN` on a band step. `fell_back` records the hand-back above. `threshold` on the report is the current threshold. It is `NaN` before a threshold exists.

A hand-off with no free coordinate returns `SaddleError::Invalid`. A pullback metric with no positive finite scale does the same. `enter` returns the `pullback_metric` error unchanged. That error is `SaddleError::Shape`, `SaddleError::NonFinite`, or `SaddleError::Invalid`. `new` does not check the chart. An `rgdesc` `DescError` from `metric_norm_sq`, `metric_orthonormal_basis`, or `metric_inner` maps to `SaddleError::Invalid`. A rejected minimum-mode config returns that error as well. `step` also returns errors from the band, the minimum-mode step, and the surface. No climb starts when this construction fails.

## C, C++ and Fortran

The C functions are in the ABI from minor 76 on. `rgsaddle_descriptor_band_create` takes an `rgsaddle_descriptor_spec_t` whose `kind` is `RGSADDLE_DESC_SOAP`, `RGSADDLE_DESC_ACE`, `RGSADDLE_DESC_MORSE_PAIR` or `RGSADDLE_DESC_INV_DIST`. It is in a library built with `--features capi,descriptor-core`. `rgsaddle_descriptor_band_create_from_capnp` takes the bytes of a framed Cap'n Proto `RgDescConfig` message. It is in a library built with `--features capi,descriptor`, and that build runs the `capnp` program.

``` c
rgsaddle_descriptor_band_t *band = NULL;
rgsaddle_status_t st = rgsaddle_descriptor_band_create_from_capnp(
    &cfg, capnp_bytes, capnp_len,
    n_images, n_atoms, positions, atomic_numbers, cell_or_null, &band);
```

Advance the session with `rgsaddle_descriptor_band_step`, read back the current positions and energies with `rgsaddle_descriptor_band_positions` and `rgsaddle_descriptor_band_energies`, and release the handle with `rgsaddle_descriptor_band_free`.

The C++ class `rgsaddle::DescriptorBand` in `include/rgsaddle/session.hpp` owns the handle and turns a failing status into `std::runtime_error`. `descriptor_band_config()` returns the default settings, and `descriptor_spec()` a Morse pair specification:

``` cpp
auto config = rgsaddle::descriptor_band_config();
config.force_tol = 5e-3;
rgsaddle::DescriptorBand band(config, rgsaddle::descriptor_spec(), n_images, n_atoms,
                              positions, atomic_numbers);
for (int step = 0; step < 400; ++step) {
    if (band.step(surface, user).converged) {
        break;
    }
}
const std::vector<double> energies = band.energies();
```

The Fortran module `rgsaddle_descriptor` has the same calls on the type `descriptor_band_handle`. See .

## Python bindings and trajectory adapters

The Python extension exposes `rgsaddle.DescriptorBand` over NumPy arrays and the ASE drop-in class `rgsaddle.ase.DescriptorNEB` over `list[ase.Atoms]`. Lazy trajectory adapters in `rgsaddle.adapters` (`BandFrames`, `from_ase`, `from_readcon`, and `from_chemfiles`) convert between ASE `Atoms`, canonical `readcon` `.con` trajectories, and `chemfiles` formats while keeping `import rgsaddle` NumPy-only.

## Two reactions of the Baker set

`bench/descriptor-band/baker_gfn2.py` compares the descriptor band with the climbing-image band of `rgsaddle.Band` on two reactions of the set of Baker and Chan . HNC + H2 to H2CNH has five atoms, and the Claisen rearrangement of allyl vinyl ether has fourteen. The surface is GFN2-xTB through tblite 0.8.0.

Both ends are relaxed to a largest force of 0.01 eV/Å. Both bands start from the path of `idpp_path`, with 7 and with 15 images, and stop at a force of 0.05 eV/Å or after 500 steps. The descriptor is `morse_pair` with its default settings. A dimer search with a force tolerance of 0.01 eV/Å then starts at the climbing image, along the chord between its neighbours. At the last point of the search the script takes the Hessian by central differences, projects the translations and rotations out and counts the negative eigenvalues.

A row is one energy and gradient of one image. The energies of the climbing image and of the saddle are in eV above the reactant, and the lowest eigenvalue is in eV/Å<sup>2</sup>.

| reaction | band | images | band rows | climbing image | dimer rows | saddle | negative | lowest |
|----|----|----|----|----|----|----|----|----|
| HNC + H2 | descriptor | 7 | 702 | 1.072 | 36 | 1.072 | 1 | -11.56 |
| HNC + H2 | climbing image | 7 | 881 | 1.072 | 18 | 1.072 | 1 | -11.54 |
| HNC + H2 | descriptor | 15 | 4019 | 1.415 | 20 | 1.415 | 1 | -9.33 |
| HNC + H2 | climbing image | 15 | 3053 | 1.072 | 19 | 1.072 | 1 | -11.58 |
| Claisen | descriptor | 7 | 527 | 0.858 | 62 | 0.857 | 1 | -9.88 |
| Claisen | climbing image | 7 | 768 | 0.184 | 157 | 0.857 | 1 | -9.87 |
| Claisen | descriptor | 15 | 1744 | 0.857 | 50 | 0.857 | 1 | -9.88 |
| Claisen | climbing image | 15 | 7126 (500 steps) | 4.377 | 2095 | 10.609 | 10 | -0.04 |

On the Claisen rearrangement the descriptor band finds the barrier with both image counts. The climbing-image band with 7 images meets its force tolerance beside the barrier. Its climbing image lies at 0.184 eV, where every eigenvalue is positive, and the dimer search climbs from there to the same saddle. With 15 images it does not meet the tolerance in 500 steps, and the search from its climbing image ends at a point other than an index-one saddle. On HNC + H2 the descriptor band with 15 images ends at another saddle of index one, 0.343 eV higher.

A band that meets its force tolerance can therefore stop beside the barrier or on a higher one. The search from the climbing image and the eigenvalues at its end tell the cases apart. The command, from the repository root, is

``` bash
OMP_NUM_THREADS=1 uv run --script --with-editable . bench/descriptor-band/baker_gfn2.py
```
