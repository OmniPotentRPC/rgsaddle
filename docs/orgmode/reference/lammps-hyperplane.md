# LAMMPS hyperplane API

## Cargo feature

`lammps` is opt-in. It adds the pinned `rgpot-core` profile dependency. `liblammpc` and `liblammps` are runtime shared libraries and are not needed by default builds.

## Public types

| Type | Contract |
|----|----|
| `LammpsSystem` | Flat `PotentialConfig`, Cartesian positions, atomic numbers, masses, and optional cell |
| `LammpsSamplerConfig` | Shared library path, BAOAB time step in ps, Langevin friction in inverse ps, thermostat kind, the excluded-mode count used in $`3N - 1 - n_{\mathrm{excluded}}`$, and an optional Taylor reference for lambda mixing |
| `LammpsThermodynamicReference` | Reference geometry, energy, gradient, and dense Hessian in the sampler coordinates of the plane |
| `LammpsThermostatKind` | Thermostat enum stored in records; `BaoabLangevin` is the supported variant |
| `LammpsThermostatRecord` | Serializable thermostat metadata with `thermostat` and `effective_degrees_of_freedom` |
| `LammpsHyperplaneSampler` | Persistent lammpc session implementing `HyperplaneSampler` |

All configuration structs are `#[non_exhaustive]`, implement `Default`, and provide `with_*` builders. A default system is incomplete and validation returns `SaddleError::Invalid` or `SaddleError::Shape` before loading the engine.

## Units and coordinates

The rgpot `ForceInput` uses angstrom and eV. LAMMPS uses `metal` units. The sampler controls use:

| Quantity       | Unit            |
|----------------|-----------------|
| time step      | ps              |
| friction       | ps<sup>-1</sup> |
| thermal energy | eV              |
| mass           | amu             |

`HyperplaneCoordinates::MassWeighted` passes the plane in $`q=M^{1/2}x`$. Returned positions are $`q`$, forces are $`F_q=M^{-1/2}F_x`$, and velocities are $`\dot q=M^{1/2}\dot x`$.

`HyperplaneCoordinates::Cartesian` passes Cartesian point and normal. lammpc uses the diagonal mass metric when restoring positions and projecting velocity and force.

## Thermostat metadata and records

Each `HyperplaneObservation` from `LammpsHyperplaneSampler` carries two stable scalar observables:

| Observable | Meaning |
|----|----|
| `lammps.thermostat` | Numeric code of `LammpsThermostatKind` (1 for `BaoabLangevin`) |
| `lammps.effective_degrees_of_freedom` | $`3N - 1 - n_{\mathrm{excluded}}`$ |

`LammpsThermostatRecord::to_json` writes `rgsaddle.lammps_thermostat` documents, and `from_json` reads the same format.

## lammpc constrained MD extension

The adapter requires these additive C ABI functions:

``` c
int lammpc_session_md_initialize(...);
int lammpc_session_md_step(LammpcSession *, size_t);
int lammpc_session_md_state(...);
```

`md_initialize` receives one rgpot `ForceInput`, a point, a normal, and `LammpcMdConfig`. `md_step` advances exactly the requested number of BAOAB steps. `md_state` returns positions, projected forces, removed velocities, the scalar constraint force, the force-evaluation count, and the completed step count.

LAMMPS hard-region sampling also requires lammpc to advertise that `md_step` applies a registered hard-boundary callback, restores the complete accepted state on rejection, and refreshes projected forces after reflection. The callback registration symbols alone do not establish this behavior. Current lammpc main does not provide it, so the adapter fails closed for a sampling budget with a region.

The extension is generic. It does not contain an OH-TST, PAFI, pair-style, or material type. rgsaddle maps those arrays into `HyperplaneObservation`.

## Thermodynamic integration coupling

When `HyperplaneSampleBudget::lambda` is set, `LammpsHyperplaneSampler` requires `LammpsSamplerConfig::thermodynamic_reference`: a Taylor harmonic model stored as reference geometry, energy, gradient, and dense Hessian in the sampler coordinates of the plane. Those are the coordinates selected by `HyperplaneSampleBudget::coordinates` and passed to `md_initialize`.

A lambda of one adds no harmonic force, so the sampler does not require the mixing hook. It reads the unmixed potential from the live session, which is the thermo potential left by the last constrained evaluation. Any other lambda fails with a surface error until lammpc exposes the mixing hook. The additive ABI is:

``` c
typedef struct {
  double lambda;
  double reference_energy;
} lammpc_md_thermodynamic_coupling_t;

int lammpc_session_md_set_thermodynamic_coupling(
    LammpcSession *session,
    const lammpc_md_thermodynamic_coupling_t *coupling,
    const double *reference_point,
    const double *reference_gradient,
    const double *reference_hessian,
    size_t dimension);
```

`reference_point`, `reference_gradient`, and `reference_hessian` are in the sampler frame. The Hessian is passed already symmetrized. Each MD step adds `(1-lambda) F_harmonic` in that frame, with `F_harmonic = -(g_0 + H (x - x_0))`, and the engine converts that force to the Cartesian LAMMPS force with the same mass metric it uses for the constraint. The hook is not tied to a pair style or a material.

The observable also needs the unmixed full potential. When `lammpc_session_md_potential_energy` is present it is evaluated at the Cartesian geometry from `md_state`. When that symbol is absent and the requested geometry is still the live geometry, the sampler reads the session thermo potential instead. A different geometry, or a session with neither source, is a surface error:

``` c
int lammpc_session_md_potential_energy(
    LammpcSession *session,
    const double *position,
    size_t dimension,
    double *energy);
```

`position` is the Cartesian geometry returned by `md_state`. The scalar energy is frame invariant. rgsaddle evaluates `V_harm` itself at the sampler-frame image of that geometry, including the mass-weighted scaling `q = M^{1/2} x` when the budget asks for mass-weighted coordinates.

## Errors

Library lookup follows rgpot's `lammpc` profile candidates. An explicit path has priority, followed by `LAMMPC_LIBRARY`, `RGPOT_LAMMPC_ENGINE`, and platform library names. Missing symbols, an unavailable stub build, ABI mismatch, invalid geometry, and LAMMPS failures become `SaddleError::Surface` with lammpc's diagnostic.
