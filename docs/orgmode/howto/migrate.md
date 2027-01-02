# Move a search from ASE or eOn

The Rust sessions are the source of the mechanics. The Python classes in `rgsaddle.ase` follow the call shape of ASE's nudged elastic band, minimum-mode atoms, and Sella's `run(fmax, steps)`. Where the numbers differ, the difference is the one the tests lock in.

## From 3.9 to 4.0

A crate that hands types of a dependency to this one, or takes them from it, needs the same version of that dependency. The table lists the versions that moved. 3.9 keeps the dependency versions of 3.8.

| Crate                    | 3.9        | 4.0            |
|--------------------------|------------|----------------|
| rgmin                    | 2.2.1      | 2.3.4 or later |
| eindir-core              | 0.6        | 0.8.1          |
| linkcell                 | 0.8.9      | 0.10.0         |
| minimage                 | 0.3.6      | 0.4.0          |
| rgdesc-core, rgdesc-conf | 0.4        | 0.5.3          |
| rgconf                   | 0.6 to 0.8 | 0.10           |
| rgpot-core               | 3.8        | 4.1            |

`rgsaddle::mic::Cell` is the linkcell 0.10 cell. Calls that take or return a `minimage::Cell`, such as `MorsePairChart`, `CrystalSymmetryConfig` and `PeriodicSymmetryOperations`, use the type of minimage 0.4. In a strongly slanted cell minimage 0.3 could return an image other than the nearest, which 0.4 corrects. In a strongly slanted cell or a cell with a lattice vector shorter than the cutoff, a distance can differ in its last bits. A `match` on `linkcell::Error` or `minimage::Error` needs a wildcard arm. The features `descriptor-core`, `descriptor`, `lammps` and `pafi-repro` also build linkcell 0.9 and minimage 0.3, which rgdesc-core and rgpot-core use inside. No type of either copy is part of the interface. The `descriptor-core` feature exchanges rgdesc-core 0.5.3 types, and `descriptor` also exchanges rgdesc-conf 0.5.3 types. The `conf` feature exchanges rgconf 0.10 types. The C library exports the eindir-core 0.8 ABI, which reports objective layout 3. `cargo cinstall` installs the shared library as `librgsaddle.so.4`, so a program linked with `librgsaddle.so.3` has to be linked again. The crate needs Rust 1.91.1 or newer.

## From 2.1 to 3.0

For a free energy profile, start with the [PAFI example in rgflux](https://rgflux.rgoswami.me/tutorials/pafi). For a rate on an optimized dividing plane, follow the [OH-TST example](https://rgflux.rgoswami.me/tutorials/oh-tst). Rust callers can find the integration functions and their types in [the rgflux module reference](https://rgflux.rgoswami.me/rustdoc/rgflux/ohtst/). No `rgsaddle_*` symbol was added or removed (ABI major 2, minor 78), so a host that makes none of the calls below only links the new library. The library no longer exports the `minimage_*` names, which none of its headers declared; a host that used them links minimage itself. `cargo cinstall` installs the shared library as `librgsaddle.so.3`, because cargo-c names it after the major version of the crate. A program linked with `librgsaddle.so.2` only has to be linked again.

| Layer | 2.1 | 3.0 |
|----|----|----|
| Rust | `rgsaddle::hyperplane_ti` behind the feature `ohtst` | `rgflux::ohtst`, with the same type names, defaults and results |
| Rust | `THERMODYNAMIC_DERIVATIVE` and `spline::simpson_rule` behind `ohtst` | the same names without a feature |
| C, Fortran | `rgsaddle_pafi_*`, `rgsaddle_ohtst_*` and `rgsaddle_hyperplane_*`, `pafi_handle` and `ohtst_handle` | the same names, layouts and results; the first call loads `librgflux` |
| Python | `hyperplane_thermodynamic_integration` | the same call; it raises `RuntimeError` without `librgflux` |

says how `librgflux` is found and what the calls return without it.

A crate that hands types of a dependency to this one, or takes them from it, needs the same version of that dependency: rgmin 2, rgdesc-core and rgdesc-conf 0.4, readcon-core 0.27, readcon-db 0.4, rgconf 0.6 to 0.8, rgpot-core 3.8 and rgsafemath-core 0.12.

These settings keep their names and defaults, and now say what they bound:

- `GeodesicConfig` and `rgsaddle_geodesic_config_t`: `grad_tol` is the gradient of the path energy, `max_move` the displacement of one image in a step, and `max_iterations` counts steps that move all interior images.
- `DirectionCoverConfig::cover_sweeps` counts iterations of the Riemannian L-BFGS.

These results change:

- `geodesic_path` and `geodesic_interpolate` converge, and their images end evenly spaced.
- `sphere_cover` returns other directions for a seed, of the same quality.
- `force_match` can return other pair parameters, at a smaller residual.
- `connect` starts from a converged band of pair distances, and a single search can end at another index-1 saddle.
- The trust-region band (`RtrConfig`, `RGSADDLE_METHOD_RTR`) gets on where it used to stay at one point, and returns `SaddleError::Stalled` (`RGSADDLE_STALLED`) when its radius is under the spacing of the coordinates.
- An angle constraint within 1.5e-8 of a straight or a folded bend is refused.
- `connect` refuses step settings that cannot work with `SaddleError::Invalid` before its first surface call.

## From 0.8 to 0.9

In 0.8, fixed-energy tunneling paths, imaginary-time orbits and harmonic quantum rates lived in `rgsaddle` (`lineb`, `line_neb`, `lineb_solve`, `rgsaddle_lineb_*`). In 0.9 those symbols are removed from `rgsaddle` and live in [rginstanton](https://rginstanton.rgoswami.me/guide.html). Saddle searches and minimum-energy paths stay here. Rebuild C and Fortran callers against the 0.9 headers or module (ABI major 2).

Map the 0.8 names to the published `rginstanton` 0.1.0 entry points:

| Layer | `rgsaddle` 0.8 | `rginstanton` 0.1.0 |
|----|----|----|
| Rust | `rgsaddle::lineb`, `rgsaddle::line_neb` | `rginstanton::lineb`, `rginstanton::line_neb` |
| Rust | `LinebSession`, `LinebConfig::new` | same type names under `rginstanton`; implement `PointSurface::eval` |
| Python | `rgsaddle.lineb_solve`, `LinebResult` | `rginstanton.lineb_solve`, `rginstanton.LinebResult` |
| C | `rgsaddle_lineb_*` in `rgsaddle.h` | `rginstanton.h`, `rginstanton_lineb_solve` / `rginstanton_lineb_solve_counted`, `rginstanton_abi_version` |

Install with `cargo add rginstanton@=0.1.0`, `pip install rginstanton==0.1.0`, or the Pixi packages on the guide. For an atomistic fixed-energy path and rate with the eOn client, follow the versioned [eOn 3.7.1 LI-NEB tutorial](https://eondocs.org/versions/v3.7.1/user_guide/lineb.html).

## From 0.5.x to 0.6.0

A converged band, minimum-mode, or OCI-NEB session now certifies the saddle index by default. Those finite-difference evaluations count in the step report, so force-call totals can increase even when the search takes the same path. Use `with_saddle_check(None)` on `BandConfig` or `MinModeConfig` when reproducing 0.5.x counts.

`BandReport`, `MinModeReport`, and `OcinebReport` add `saddle_index`. Code that constructs or exhaustively matches one of those reports must accept the new field. The C ABI introduced the saddle-check structs and functions at minor 40; a config marked with an older minor keeps the check off. Python's `_core.MinMode` enables the check by default and returns it through `SessionReport.saddle_index` and `MinMode.saddle_index()`.

## From ASE's NEB

`rgsaddle.ase.NEB(images, k=0.1, climb=False)` takes the same list of `Atoms` with calculators. `k` is one spring or one constant per segment. `interpolate()` places the interior images on the straight line between the ends, and `interpolate(method='idpp')` then runs `idpp_path`. `mic` uses the minimum image for the straight line. `get_positions` and `get_forces` are the interior images only, and `ase.optimize` (`BFGS`, `FIRE`, `MDMin`) drives them through `__ase_optimizable__`. `get_potential_energy` is the highest interior energy. `NEB.get_residual` is the largest absolute component of the projected force on the interior images, stored by `get_forces` as an infinity norm per image. The climbing image is omitted only when one was chosen. A call before `get_forces` raises `RuntimeError`. One interior image that does climb leaves that list empty and the maximum raises `ValueError`. `NEBOptimizer` (`howto/neb-optimizer`) stops on that residual.

The spring constant defaults to 0.1, ASE's value. A `BandSession` still defaults to 5, eOn's value. Pass the number you mean.

`method='improvedtangent'` and `method='aseneb'` build the same force. The tangent is a unit vector, so ASE's extra division by the tangent norm in the `aseneb` climbing step is 1. `eb` keeps the full spring. `dneb` adds the doubly nudged correction. `spline` takes the unit tangent and the curvature spring from the not-a-knot cubic through the images in normalized chord length (Makri, Ortner, and Kermode, 2019). `string` uses that tangent with no spring, and `set_positions` places the interior images at equal steps of the same parameter. A `precon` raises `NotImplementedError`. The exponential metric stays `BandConfig.exp_precon` on the Rust session.

`climb=True` climbs on the call, with no arming delay. It does not climb when a higher endpoint slopes down into the band. ASE climbs the highest image anyway. That image then feels the reflected force and walks up a slope that has no saddle between it and the endpoint. `tests/python/test_ase_dropin.py` and `tests/api_input.rs` lock the refusal. A `BandSession` still waits until the band force drops before it arms the climb; the one-shot projection climbs immediately on the caller's request.

`remove_rotation_and_translation=True` on a free, non-periodic band moves each image onto the previous one with ASE's rigid fit before the force is built, and `interpolate` fits the product onto the reactant. A fixed atom is not rotated, and a periodic image is not rotated: the mean Cartesian force is removed instead, and a fixed atom keeps that mean. `parallel=True` on one rank evaluates on the calling thread. `world.size > 1` raises `NotImplementedError`. `BandConfig::remove_rotation_and_translation` is that neighbour fit for a Rust `BandSession` and for `band_forces`, and it is off unless set. A collinear cloud leaves rotation about its line undetermined, and the Rust fit keeps the residual minimizer closest to the identity. `rgsaddle.ase.NEB` does not read the flag; it keeps calling ASE's `minimize_rotation_and_translation`.

`FixAtoms` on the images is read into the band's fixed-atom mask, as `rgsaddle_band_set_fixed_atoms` takes it from C. The fixed atoms get zero force rows, keep the mean force even with `remove_rotation_and_translation=True`, and stay where the first image has them through `interpolate()`. Every image must fix the same atoms. Other constraints act through `get_forces()` as before.

`dynamic_relaxation`, `fmax`, and `scale_fmax` on `NEB` raise `NotImplementedError`. `DyNEB` takes them: an image under `fmax` is left in place, `scale_fmax` loosens that test with the distance from the highest-energy image, and the default band is unchanged. A variable cell in a periodic direction raises `NotImplementedError` as well.

`AutoNEB` reads `prefix000.traj` and `prefix001.traj` and grows the band with `autoneb_run`. The constructor arguments match `ase.mep.AutoNEB`. The stored images must agree on the atom count, the atomic numbers, `pbc`, and the periodic cell vectors, as ASE's `NEB` requires, and a mismatch raises the same error. The endpoints keep their own `Atoms` records, and a new interior image copies the start, as ASE copies the image left of the cut. `world=None` is `ase.parallel.world`. `parallel=True` on more than one rank raises `NotImplementedError`; with `parallel=False` every rank runs the same search and rank 0 alone writes the trajectories. `remove_rotation_and_translation=True` removes the mean force during the search and, for a free, non-periodic band without `FixAtoms`, fits each image onto the one before it by the Kabsch rotation before and after the search, which is the fit of `minimize_rotation_and_translation`. The steps are the band's FIRE solver. `maxstep` is read from the optimizer class signature when that parameter has a numeric default. A default of None uses the optimizer's documented `defaults['maxstep']`, which is the value ASE applies. `smooth_curve=True`, a non-FIRE optimizer, and `method` `spline` or `string` raise `NotImplementedError`. The final images are written back to `prefixNNN.traj`. Per-iteration trajectory files are not written. The initial fill matches ASE when `n_simul` is 1 or 3. ASE's `run()` returns nothing, and this one returns an `AutoNEBReport` (`status`, `max_force`, `ci_index`, `surface_rows`, `n_images`, `iteration`, `positions`, `images`). `status` is 1 when the last stage met its force stop and 0 when it ran out of steps. `max_force` is the largest force component of that stage and `iteration` is its step count. `positions` is the finished band, shaped `(n_images, 3N)`, and `images` is that band with its endpoints. A spent step budget is not an error, so a caller tests `status`. `all_images`, `status`, `max_force`, and `iteration` on the object hold the same values after the call. With a partially periodic first image, a slab or a wire, the minimum image wraps only the periodic directions, so the band is not folded across its vacuum.

## From ASE's dimer and from Sella

`rgsaddle.ase.MinModeAtoms(atoms, mode=...)` estimates a dimer or Lanczos mode and returns the effective force. Above the well the perpendicular force is dropped. Below it the force along the mode is reflected. An ASE optimizer can drive that object.

`MinModeAtoms(atoms, control)` with a `DimerControl` is ASE's dimer call. `displace()` with the default `displacement_method='gauss'` draws the same `RandomState` normals as ASE 3.29 when `random_seed` is set, one coordinate at a time. A mask, or a `displacement_center` with `radius` or `number_of_atoms`, limits that draw, and `mic` is the minimum image when the center is an atom index. `method='vector'` still applies a Cartesian displacement. `initial_eigenmode_method='gauss'` (the default) builds the mode from one further draw and restores the positions. `'displacement'` uses the move away from the original positions. `get_potential_energy` stores that guess without rotating it. `get_eigenmode`, `get_curvature`, and `get_barrier_energy` read the estimate, and `MinModeTranslate` takes the trial step and the conjugate-gradient direction from ASE while the rotated mode comes from this dimer. `order` other than 1, an `eigenmode_method` other than `dimer`, and a communicator with `size > 1` raise `NotImplementedError` naming the option. The mode's sign follows the guess. Convergence wants the force below `fmax` and a negative curvature.

`rgsaddle.ase.Sella(atoms, order=1)` is the saddle optimizer. `run(fmax, steps)` is ASE's loop. One step is the partitioned rational-function trust step rather than a dimer translation. Masses come from `atoms.get_masses`.

## From eOn

The band tangents, springs, projections, and the climbing-image arm follow eOn's branch structure. `CiConfig::after(0.5)` is eOn's `ci_after`. `after_rel` is `ci_after_rel`. `always` climbs from the first evaluation. The minimum-mode dimer is eOn's improved dimer: `rotation_angle_tol` defaults to five degrees (`converged_angle`), and a rotation stops when the trial or the fitted angle falls under it, on `rotation_tol`, or at `max_rotations`. It does not infer the classic torque window; `rotation_angle_tol` 0 restores that window at the stock residual, and `set_torque_window(Some(true))` adds it to the improved dimer. Lanczos stops on the window at two vectors. eOn's Lanczos stops on the relative change of its lowest Ritz value (`lanczos_tolerance`), which `set_lanczos_rel_tol` sets here without the window.

eOn's client reads a config file and a potential plugin. Here the host passes positions and a surface. The session takes no system name, species table, or potential key. A solid-state band takes one cell per image and the Cauchy stress through `BandSurface::eval_cells`.

Live Onsager-Machlup displacements are the atomic force over `2k`. A solid-state band has a cell block in the same vector, so that spring is refused at construction rather than applied as zeros.

## ASE 3.29 tests

`tests/python/ase_upstream` vendors ASE 3.29.0's NEB and dimer tests (LGPL-2.1-or-later) and substitutes `rgsaddle.ase.NEB`, `DyNEB`, `MinModeAtoms`, `DimerControl`, `MinModeTranslate`, `interpolate`, and `idpp_interpolate`. The Python CI job sets `RGSADDLE_REQUIRE_ASE=1`, so a missing ASE install fails collection. `ase/optimize/test/neb.py` is not vendored: it is a script with no pytest entry and no assertion.

| Result | Test | Why |
|----|----|----|
| passing | `test_neb` | Al(100)+Au, `FixAtoms`, BFGS, constrained and unconstrained forces |
| passing | `test_idpp` | ethane methyl permutation through `idpp_path` |
| passing | `test_interpolate_images` | linear placement, `mic`, constraints, cell and scaled coordinates |
| passing | `test_COCu111`, `test_COCu111_2` | IDPP start, BFGS, shared calculator, trajectory |
| passing | `test_neb_methods` `aseneb` and `improvedtangent`, precon `None` | Morse vacancy barrier |
| passing | `test_deprecations`, `test_neb_default`, `test_raising_parallel_errors`, `test_no_shared_calc`, `test_init_checks`, `test_freeze_method` | constructor, shared calculator, image checks, frozen results |
| passing | `test_dimer_method` | Pt hop with `DimerControl`, `displace`, and `MinModeTranslate` |
| skipped | `test_autoneb.py` | drives ASE AutoNEB image insertion rather than these drivers |
| skipped | `test_dimer.py` | tests `FixBondLength` on a two-atom cluster instead of the minimum-mode method |
| skipped | `test_get_neb_method` | asserts ASE's private NEB method classes rather than the public force |
| skipped | `test_neb_optimizers` | drives ASE `NEBOptimizer` on a spline band with an Exp preconditioner |
| skipped | `test_precon_initialisation`, `test_single_precon_initialisation`, `test_list_precon_initialisation`, `test_precon_assembly` | asserts ASE Exp preconditioner assembly rather than the band force |
| skipped | `test_spline_fit` | asserts ASE's cubic-spline fit object rather than the band force |
| skipped | `test_integrate_forces` | integrates forces on ASE's spline fit rather than the band force |
| skipped | `test_neb_methods` `spline` and `string`, and any precon | those rows drive NEBOptimizer or an Exp preconditioner; the identity spline and string forces are `tests/python/test_ase_spline_string.py` |
| skipped | `test_neb_tr` | FIRE step-count ratio follows ASE's partial BFGS IDPP path; the band force matches on one geometry and the barriers agree, but the aligned run is not faster by the factor 0.75 |
| passing | `test_dynamic_neb` | Pt(111)+O, EMT, BFGS; dynamic and scaled DyNEB use fewer force calls than the plain band, and the barriers agree |
| not supported | `precon` | preconditioned spline and string forces are not implemented; the name is in the `NotImplementedError` |
| not supported | `parallel` with `world.size > 1` | no MPI image distribution |
| not supported | `idpp` `mic` on a partially periodic cell | `idpp_path` wraps every lattice direction |
| not supported | `idpp_interpolate` `optimizer` other than `MDMin` or `BFGS`, and a custom `traj` or `log` | the path is `idpp_path` and it writes no trajectory |
| not supported | gauss displacement, `order` other than 1, `eigenmode_method` other than `dimer` | the estimator is the dimer or Lanczos mode of order 1 |
| not supported | variable cell in a periodic direction | the band cell is one lattice |
