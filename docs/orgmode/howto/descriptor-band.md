Enable the optional `descriptor` Cargo feature (`--features descriptor`, or
`--features capi,descriptor` for the C ABI) to run nudged elastic bands in a
differentiable structural descriptor metric backed by `rgdesc`.


# Riemannian metric and chart

`DescriptorChart` wraps any `rgdesc_core::Descriptor` (SOAP, ACE, inverse
distance, Morse pair, Steinhardt) together with atomic numbers, an optional
periodic cell, and a moving-atom mask. Given positions $x \in \mathbb{R}^{3N}$
and analytic Jacobian $J(x) = \partial p / \partial x$, the induced pullback
metric on the $k$-dimensional horizontal subspace (free of global rigid
translations and rotations for isolated systems, or free of global translations
for periodic cells) is assembled with compensated `dot2` summation and
regularized by closed-form Oracle Approximating Shrinkage (OAS; Chen et al.,
IEEE Trans. Signal Process. 2010):

$$
G(x) = J(x)^\top J(x) + \lambda_{\mathrm{eff}} I,
\qquad
\lambda_{\mathrm{eff}} = \frac{\rho}{1 - \rho}\,\frac{\operatorname{tr}(J(x)^\top J(x))}{k},
$$

which is the OAS shrinkage estimate
$(1 - \rho) J^\top J + \rho \, \operatorname{tr}(J^\top J)/k \, I$ divided by $1 - \rho$.
The coefficient $\rho \in (0, 1]$ comes in closed form from the trace and
Frobenius norm of $J(x)^\top J(x)$ and the number of nonzero descriptor rows,
with no hand-tuned damping constant, when `DescriptorMetricConfig::damping` is
left at its default `0.0`; $\rho = 1$ falls back to $\lambda_{\mathrm{eff}} = \operatorname{tr}(J^\top J)/k$.
An explicit positive `damping` $\lambda$ replaces OAS with the Tikhonov ridge
$\lambda_{\mathrm{eff}} = \lambda$, or
$\lambda_{\mathrm{eff}} = \lambda \, \lVert J \rVert_F^2 / n_{\mathrm{free}}$
over the $n_{\mathrm{free}}$ unfrozen coordinates with `with_scale_normalized_damping`.

`DescriptorChart` implements `rgsaddle::geodesic::CoordinateChart`, so
`geodesic_path` initializes bands directly along descriptor-space geodesics.
For descriptors with exact second-order derivatives (`supports_second_order`),
`DescriptorChart` also exposes exact isometric-graph Levi-Civita Riemannian
geometry via `pullback_metric`, `curvature_adaptive_step`,
`parallel_transport`, `riemannian_hvp`, `riemannian_newton_cg`,
`normal_curvature`, and `scalar_curvature`.


# Descriptor-space CI-NEB optimizer

The `descriptor_band` module exports `DescriptorMetricConfig`,
`DescriptorChart`, `DescriptorBandSession`, `DescriptorBandReport`, and
`DescriptorSpaceOptimizer`. It computes descriptor-space tangents (with optional
projection onto the image of $J(x)$), energy-weighted or uniform descriptor-space
springs, and climbing-image force reflection under $G(x)$, then solves
the constrained pullback to obtain bounded Cartesian image updates.
For isolated systems without frozen atoms, neighbor chords in the chart-fold
regularity safeguard are Kabsch-aligned onto each image before forming
internal tangents, preserving exact $E(3)$ invariance across arbitrary rigid
endpoint rotations. Activating the climbing image or switching the climbing
image index resets the internal L-BFGS curvature history so stale pre-climbing
pairs never distort saddle ascent.
`DescriptorBandSession` supports frozen substrate constraints via
`with_frozen_atoms` and `with_frozen_coordinates`, configurable L-BFGS curvature
memory via `with_lbfgs_history`, explicit scale-normalized Frobenius
Tikhonov damping via `with_scale_normalized_damping`, and optional
parameter-free curvature-adaptive second-order Levi-Civita geodesic step
retraction via `with_geodesic_retraction` (queried with
`geodesic_retraction_enabled`).

Configurations can be constructed directly from a boxed `Descriptor` or decoded
from a single-source Cap'n Proto `RgDescConfig` wire message via
`DescriptorSpaceOptimizer::from_capnp_bytes` (`rgdesc-conf` + `rgconf::descriptor_capnp`).
The lighter `descriptor-core` Cargo feature enables the full descriptor-space
engine without requiring Cap'n Proto.


# C ABI (ABI minor 76)

From C or C++, either construct a band directly with the Cap'n-Proto-free
`rgsaddle_descriptor_band_create` (using `RgsaddleDescriptorSpec` with
`RGSADDLE_DESC_SOAP`, `RGSADDLE_DESC_ACE`, `RGSADDLE_DESC_MORSE_PAIR`, or
`RGSADDLE_DESC_INV_DIST`), or serialize `RgDescConfig` with Cap'n Proto and pass
the binary wire bytes to `rgsaddle_descriptor_band_create_from_capnp`:

```c
rgsaddle_descriptor_band_t *band = NULL;
rgsaddle_status_t st = rgsaddle_descriptor_band_create_from_capnp(
    &cfg, capnp_bytes, capnp_len,
    n_images, n_atoms, positions, atomic_numbers, cell_or_null, &band);
```

Advance the session with `rgsaddle_descriptor_band_step`, read back the current
positions and energies with `rgsaddle_descriptor_band_positions` and
`rgsaddle_descriptor_band_energies`, and release the handle with
`rgsaddle_descriptor_band_free`.


# Python bindings and trajectory adapters

The Python extension exposes `rgsaddle.DescriptorBand` over NumPy arrays and the
ASE drop-in class `rgsaddle.ase.DescriptorNEB` over `list[ase.Atoms]`. Lazy
trajectory adapters in `rgsaddle.adapters` (`BandFrames`, `from_ase`,
`from_readcon`, and `from_chemfiles`) convert between ASE `Atoms`, canonical
`readcon` `.con` trajectories, and `chemfiles` formats while keeping
`import rgsaddle` NumPy-only.
