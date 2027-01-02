# How-to

## Run the local CI checks

`howto/ci-gate` generates the committed workflow and plan, runs the pixi and EESSI legs, and writes the same report as GitHub Actions.

## Step a band from C

Enable `capi`. The header is `rgsaddle.h`. ABI major 2. Every wire struct opens with `rgsaddle_version_t`. The host:

1.  creates a session
2.  calls `step` until the report says converged, or until host policy stops
3.  reads `rgsaddle_band_evaluation` for the energies and forces at the new band instead of evaluating it again
4.  calls `rgsaddle_band_restart` to restart the optimizer on the same surface, `rgsaddle_band_reset` at a surface-epoch boundary
5.  frees

`rgsaddle_band_set_positions` with the band the host read back (even wrapped into its cell) costs no evaluation; only moved rows retire the cached values. `rgsaddle_report_t.evaluations` counts the image evaluations of each step.

No run-to-completion C entry point exists. Units are the caller's. Positions are unwrapped Cartesian, image-major, stride `3 * n_atoms`.

## Use the headers from meson

The top-level `meson.build` provides the headers as the dependency `rgsaddle-headers` (also `rgsaddle`), from a wrap or from an installed `rgsaddle-headers.pc`. It does not build the library. `howto/meson` has the wrap, the migration from a packagefiles overlay, and the run-time loading.

## Use the Fortran modules

Enable meson's optional `fortran` feature (`-Dfortran=enabled`) to build the Fortran 2008 modules `rgsaddle` and `rgsaddle_descriptor`, `librgsaddle_fortran`, `rgsaddle-fortran.pc`, and the `rgsaddleFortran` CMake package over ABI 2.79. See for the move-only handle lifecycle, column-major coordinate layout, thread-safe and re-entrant callbacks, and runnable band, min-mode, PAFI, OH-TST, and descriptor band programs.

## Grow the band with AutoNEB

`howto/autoneb` is the AutoNEB loop: insert where the resolution is worst, relax a local window, and climb. The tuning sits on `BandConfig::autoneb`. A uniform spring is rescaled inside the search. An energy-weighted spring is resolved again on each window. A host-supplied weighted list is refused: an inserted image has no constant of its own.

## Choose linear, IDPP, or TRICS initialization

`howto/path-initialization` compares the generic `PathInitializer` choices, shows how TRICS refines a linear or IDPP seed, and gives the C entry point.

## Pick tangents, springs, projections

| Kind | Variants |
|----|----|
| `TangentKind` | `Simple` (Mills-Jónsson-Schenter), `Improved` (Henkelman-Jónsson) |
| `SpringKind` | `Uniform { k }`, energy-weighted, Onsager-Machlup |
| `ProjectionKind` | plain elastic band, `Neb`, `Dneb` |

Defaults: improved tangent, uniform spring `k = 5`, NEB projection, and a climbing image that arms when the largest force component falls below the absolute threshold 0.5 in the host's force units. The relative trigger factor is 0. `BandConfig::remove_rotation_and_translation` (off unless set) fits each image of a free, non-periodic band onto the previous one before tangents and springs are built. See . `BandConfig::with_string(StringConfig::default())` opts out of springs and tangent projection for the simplified string method of E, Ren, and Vanden-Eijnden (2007), evolving interior images under the full potential force and reparametrizing to equal arc length on the not-a-knot cubic spline or the polyline; see .

## Interpolate a geodesic initial path

`howto/geodesic` minimizes the redundant coordinate length of Zhu, Thompson, and Martinez, J. Chem. Phys. 150, 164103 (2019), <doi:10.1063/1.5090303>. The chart is caller supplied. `MorsePairChart` is their Eq. (7). The endpoints stay fixed and the images end evenly spaced. Geodesic interpolation builds an initial path without evaluating a potential.

## Descriptor-space NEB

Enable the optional `descriptor` feature for `DescriptorChart` and `DescriptorSpaceOptimizer`, backed by `rgdesc` and configured over the C ABI (minor 76) from single-source `rgconf` Cap'n Proto `RgDescConfig` bytes via `rgsaddle_descriptor_band_create_from_capnp`. See .

## Leave a minimum with ART nouveau

`howto/art` is the phased search: a host seed and mask, perpendicular relaxation, Lanczos, a lowest-mode climb, an index-1 certificate, a push both ways off the saddle, and the two quenches. `ArtStatus::Reverted` is not a completed exit.

## Choose search directions from a minimum

`howto/direction-cover` is `DirectionCover`: a signed cover of unit vectors on every active atom's sphere, an optional Gaussian kick on its neighbours, and a picker that orders the arms by angular gap or by expected improvement of the barrier. Each arm is one `ArtSession`. The coverage readout has the covering radius per atom, a record per arm, and the distinct saddles against draws.

## Step one point with a stencil

`howto/stencil` builds `Stencil::point` for a minimiser, the dimer, Lanczos, ART, or eigen following. `Stencil::band` validates its array but band presets are not implemented. The C names are `rgsaddle_stencil_*` and `rgsaddle_last_error`. Python is `rgsaddle.Stencil.point` and `rgsaddle.ase.Point`.

## Solid-state dimer

`howto/solid-dimer` is the minimum-mode search on atoms plus cell strain, the dimer analogue of the generalized solid-state band. A frozen cell is the fixed-cell dimer. The saddle stress is `V σ`, the elastic dipole.

## Solid-state NEB on the dimer chart

`howto/ssneb` is the climbing-image band on that same chart. A frozen cell is the ordinary band. A free cell uses `E + V0 σ_ext : ε`.

## NPT lattice parameter

`howto/npt-lattice` is `npt_lattice`: Langevin dynamics with a Berendsen barostat that samples the zero-pressure lattice of a crystal. The report carries the mean lattice parameter and pressure with blocking standard errors, and `pressure_converged` is an indicative screen rather than an equilibrium guarantee. `NptConfig` is non-exhaustive and the seed expands through SplitMix64.

## Rates and free energies

Fixed-energy tunneling paths and harmonic quantum rates from 0.8 live in [rginstanton](https://rginstanton.rgoswami.me/guide.html). maps the retired `lineb` APIs.

PAFI, OH-TST, Bennett-Chandler shooting and the defect-pair rate catalogue live in rgflux, which drives the `PointSurface`, `Hyperplane` and `HyperplaneSampler` types of this crate. Their guides are in the rgflux documentation, <https://github.com/OmniPotentRPC/rgflux>. The C, Fortran and Python calls of this library for PAFI, OH-TST and lambda integration load rgflux at run time; says how the library is found.

The guides that moved there from this documentation:

- PAFI tutorial: a free-energy profile and a rate on an analytic surface: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/tutorials/pafi.org>
- OH-TST tutorial: plane optimisation to a rate: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/tutorials/oh-tst.org>
- Free-energy profile along a path (PAFI): <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/pafi.org>
- Optimal hyperplanar transition state theory: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/oh-tst.org>
- Defect-pair hop rates: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/defect-pair-rates.org>
- Use an rgpot potential: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/rgpot.org>
- Restart a PAFI or OH-TST run: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/pafi-ohtst-restarting.org>
- Parallel sampling for PAFI and OH-TST: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/pafi-ohtst-parallel-sampling.org>
- Check convergence of a PAFI or OH-TST run: <https://github.com/OmniPotentRPC/rgflux/blob/develop/docs/orgmode/howto/pafi-ohtst-checking-convergence.org>

## Sample hyperplanes with LAMMPS

`howto/lammps-hyperplane` configures `LammpsHyperplaneSampler` through rgpot's pinned `PotentialConfig` profile. lammpc keeps one in-process LAMMPS instance for the ensemble and applies the plane to position, velocity, and force on every BAOAB step. The `lammps` Cargo feature is opt-in.

## Strain response of a hop

`howto/strain-rate` is `StrainResponse`: the elastic dipoles of one minimum and one saddle, the symmetry images of that hop, and `barrier(ε)`. The line is trusted inside a radius, a quadratic error bound, or a curvature-softening bound. Past that bound `refine` runs a fixed-cell solid dimer and caches the explicit barrier. On the Mishin copper dumbbell that refine does not reproduce the explicit barrier, and the trusted line does not reproduce the rate. The measured calls are in the same page.

## Minimum-mode instead of a band

`MinModeSession` refreshes the lowest curvature mode (dimer rotation or Lanczos on finite-difference Hessian actions), inverts the force along it, and takes one solver step. Same host loop. `PointSurface` evals a single geometry.

A host that climbs with its own optimizer keeps one session for the whole search: `set_position` (`rgsaddle_minmode_set_position`) with the gradient it already has, then `estimate_mode` (`rgsaddle_minmode_estimate`). The previous mode seeds the next rotation, so a mode that still matches costs one evaluation. The dimer's Polak-Ribiere force and direction survive that move; `set_mode` and `reset` clear them, and a failed callback leaves them unchanged. Lanczos through the C estimate advances one Hessian action and keeps the Krylov basis until `set_position`, `set_mode`, or `reset`. The basis grows to the free dimension. After k actions the mode also takes its component on the residual direction, from the Lanczos polynomials at an extrapolated lowest eigenvalue, at no extra surface call; the reported curvature is the Ritz value of the k vectors. `MinModeSession::estimate_mode` and `step` still finish their own stop, the residual test or the torque window, before a translation. A dimer estimate is the full rotation.

## Index-k minimum mode

`indexk_step` and `IndexKSession` reflect the force in the k lowest modes and take one translator step. `k = 1` is the dimer or Lanczos step, bit for bit. The block solver is LOBPCG or block Lanczos. See `howto/indexk`. From C, ABI minor 37, the names are `rgsaddle_indexk_*` and `rgsaddle_reflect_force`.

## Solution landscape

`LandscapeSession` pushes a certified saddle along each unstable eigenvector and follows index-(k-1) minimum-mode dynamics down to minima. The result is a `PathwayMap`. See `howto/landscape`. From C, ABI minor 69, the names are `rgsaddle_landscape_*`. Python is `Landscape`.

## Index-1 Newton

`Index1Session` takes a restricted-step partitioned rational function optimization (RFO) step on a dense Hessian and updates it with Powell or Bofill. Pass an initial Hessian, or leave it empty and the first step builds one by central differences. `Index1Config` is non-exhaustive. `with_sparse_pattern` builds that seed from a distance-2 colouring instead. The flag stays off unless set. The trust radius is the Euclidean bound on the Cartesian step. See .

From C, `rgsaddle_index1_create` / `rgsaddle_index1_step` follow the same loop. The vector length is `3 * n_atoms`; a bead polymer passes `n_atoms * n_beads`. A host that supplies the Hessian calls `rgsaddle_prfo_step`. `rgsaddle_nichols_step` is the i-PI shift on a spectrum (`nmode` may be smaller than `n` when external modes were dropped). `rgsaddle_hessian_bofill` or `rgsaddle_hessian_powell` updates the Hessian. The gradient on the wire is dE/dx.

## Find the eigenpairs in an interval with FEAST

`feast_symmetric(a, b, interval)` returns the eigenpairs of `A x = lambda B x` whose eigenvalues lie in the closed interval `[interval.0, interval.1]`. `b = None` is the standard problem and `Some(b)` a symmetric positive definite `B`. It follows Polizzi's FEAST: Gauss-Legendre quadrature of the resolvent on the circle through the interval ends, one complex factor per node reused on every loop, and a Rayleigh-Ritz step on the filtered subspace. When the band at `1e-12` of the matrix scale is cheaper than a dense factor, that band is the factor and the entries outside it stay in the remainder. Otherwise the factor is a dense LU of the full shift. The published residual is the full pencil. Off-band entries are not dropped. The subspace starts at 16 columns and doubles while the interval fills it, so the caller does not size it. `FeastSpectrum` stores the values, the `B`-orthonormal vectors, the residual of each pair rounded once, a Weyl radius, and an outward-rounded enclosure of each eigenvalue from `rgsafemath-core`. An iteration that ends at the loop limit still returns its pairs, with `converged` false.

`pencil_inertia(a, b, shift)` is the inertia of `A - shift B`. Each entry of the shift is an `Interval` enclosure, and each pivot sign is read from an enclosure that excludes zero. A pivot enclosure that contains zero is refused. `pencil_inertia_gap(a, b, shift)` returns that inertia and a lower bound on the distance from `shift` to every eigenvalue. The bound is zero when only the enclosed elimination ran, which still certifies the signs. `pencil_window_limit` finds a half width that encloses every negative eigenvalue and more than `n_remove` eigenvalues of `A`.

## Drive an ASE band with NEBOptimizer

`howto/neb-optimizer` is `rgsaddle.ase.NEBOptimizer`. It takes the band of ASE images and the ASE keywords `method`, `alpha`, `rtol`, `C1`, `C2`, and `verbose`. `method='ODE'` is the adaptive ODE12r step. `method='static'` is the fixed step. `run(fmax, steps)` stops on `NEB.get_residual`.

## Do not keep solver history across a potential change

Call `reset` after any model update. That is the documented boundary. A host that skips it mixes two surfaces in one L-BFGS memory. `restart` is the optimizer-only reset for the same surface; it keeps the cached endpoint energies and the last evaluation.
