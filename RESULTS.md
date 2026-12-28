# Solid-state saddle results

## Scope and base

This note records the solid-state saddle comparison. `SolidDimer`,
`SolidNeb`, the joint atom-strain Vineyard prefactor,
`tests/ssneb_validate_cu.rs`, and all ten rows of
`benchmarks/ssneb_validate_cu.csv` are already in the tree this note
is added to. Each of those rows is marked passed.

`AUDIT.md` records the implementation and repository audit of six component
revisions: `rgsaddle`, eOn, `rgpot`, `rgmin`, `readcon-core`, and Amsel.

## Cu benchmark failures

`benchmarks/ssneb_validate_cu.csv` marks all ten fixed- and variable-cell
rows of the 109-atom embedded Mishin-Cu validation passed:

- The zero-shear fixed-cell band ends in the basin connected to the
  first-order dimer saddle. Both signs of the unstable mode are escaped and
  quenched, and the band is seeded through the dimer saddle. The recorded
  geometry is that basin.
- For a frozen cell, including the 3% shear row, the force target is
  `harmonic_tol` when the dimer has no positive eigenvalue. Otherwise it
  is the minimum of `harmonic_tol` and the maximum of the tight force
  tolerance and 0.01 times the smallest positive eigenvalue. That 0.01 is
  the dimensionless `STABLE_MODE_FORCE_FRACTION`. The geometry check
  compares the climbing image with a separate 0.01 Å literal and does not
  set the force target.
- The 5% variable-cell band is first relaxed with FIRE until the
  max force reaches the geometric mean of the first measured max
  force and the force tolerance, then climbed with L-BFGS.
  `JointRun::step` clears the L-BFGS history when the climbing
  image changes or is armed. `BandSession::step_inner` and
  `BandSession::step_solid` leave that history in place. The clear
  keeps curvature history from a different objective from driving
  the free cell away.

Variable-cell potential energies are compared after mapping the climbing image
to the dimer cell; enthalpies remain compared in each state’s own cell. The CSV
retains both values explicitly.

The benchmark uses its existing embedded Mishin EAM implementation. It does not
claim a separate LAMMPS/`rgpot` reproduction.

## Strain-coupled Vineyard prefactor

`solid_prefactor` supplies a finite-difference Hessian in the joint coordinate
`(r, J eps)`, where `J = V^(1/3) N^(1/6)`, for the active atomic and strain
degrees of freedom. The gradient combines atomic forces and the
external-stress-coupled strain force. `joint_hessian` takes the coordinate
step, the stress step, and the stationarity tolerance on
`JointHessianConfig`. `joint_vineyard_prefactor` takes
`JointVineyardConfig`, which has the atomic mass and the mode tolerance.
Mode counts are exact checks, not a tolerance: the minimum has no unstable
mode, the saddle has exactly one, and the two zero-mode counts match.
Both spectra use that same atomic mass for the atomic coordinates and the
scaled strain coordinates.

No missing mode contributes a silent zero. Non-finite inputs and spectra are
errors. The API documentation states the generalized-mass convention so callers
can choose a physically appropriate mapping.

## Reproduction

The focused Cu benchmark is:

```text
cargo +1.89 test --release --test ssneb_validate_cu -- --ignored --nocapture
```

The test reads the ten rows from `benchmarks/solid_dimer_cu.csv` and checks
each fixed and variable cell. It writes `ssneb_validate_cu.csv` under Cargo's
test directory (`target/tmp` by default). The copy in `benchmarks/` records
the release comparison.
