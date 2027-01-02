# rgsaddle agent reference

Extended repository layout and optional test details complementing the root contributor guide.

## Repository layout

- `src/`: Rust library crate (`rgsaddle`).
  - `src/lib.rs`: crate root, module declarations, and top-level re-exports.
  - `src/config.rs`: `with_setters!` macro for chainable `with_*` builders.
  - `src/band.rs`, `src/band/`: NEB, climbing image, OCI-NEB refinement (`min_mode.rs`), simplified string (`string.rs`), growing string (`growing_string.rs`), free-end adaptive NEB (`free_end.rs`), and Zoom-NEB (`zoom.rs`).
  - `src/autoneb.rs`: AutoNEB window insertion and spring scaling.
  - `src/ocineb.rs`: standalone OCI-NEB session with published hand-off controls.
  - `src/minmode.rs`, `src/indexk.rs`, `src/kappa.rs`, `src/seed_direction.rs`: dimer, Lanczos, LOBPCG, block-Lanczos index-k searches, basin-constrained dimer, and soft-mode direction seeding.
  - `src/art.rs`: phased Activation-Relaxation Technique nouveau (`ArtSession`).
  - `src/nichols.rs`, `src/prfo.rs`, `src/prfo/sella.rs`, `src/prfo_restricted.rs`, `src/rfo.rs`, `src/qn.rs`: Index-1 Newton, Nichols shift, RFO, P-RFO, restricted-step P-RFO, and quasi-Newton updates.
  - `src/sella_min.rs`, `src/sella_saddle.rs`, `src/pes.rs`, `src/pes_internal.rs`, `src/constraints.rs`, `src/internal.rs`, `src/vocn.rs`, `src/cell_log.rs`, `src/restricted.rs`, `src/geom.rs`, `src/force_match.rs`, `src/samd.rs`: Sella order-0 and order-1 sessions, internal coordinates, equality constraints, cell log-deformation chart, restricted steps, force-matched Hessians, and SAMD thermostat.
  - `src/irc.rs`: intrinsic reaction coordinate (`SellaSphere`, `Gs2`, `Morokuma`).
  - `src/line_neb.rs`: fixed-energy line-integral NEB (LI-NEB), trapezoidal action and action force, and energy-sliced saddle seed.
  - `src/idpp.rs`, `src/afir.rs`, `src/connect.rs`, `src/reparam.rs`, `src/rtr.rs`: IDPP and S-IDPP path initialization, AFIR fragment pull, COMPASS and SQNM double-ended connect, equal-arc-length reparametrization, and projected band RTR.
  - `src/solid_dimer.rs`, `src/solid_prefactor.rs`, `src/solid_state.rs`, `src/ssneb.rs`, `src/strain_rate.rs`, `src/elastic.rs`, `src/field.rs`, `src/defect_pair.rs`, `src/pair_network.rs`, `src/occupancy.rs`, `src/relax.rs`: solid-state dimer, generalized solid-state NEB, elastic dipoles and multipoles, Kelvin and FMM fields, defect-pair hop rates, and crystal pair networks.
  - `src/projector.rs`, `src/region.rs`, `src/stats.rs`, `src/npt.rs`, `src/lammps.rs`: hyperplanes and `HyperplaneSampler`, symmetry-unique hard regions, correlated-series statistics, NPT lattice sampling, and opt-in LAMMPS sampler (`lammps` feature).
  - `src/sparse_hessian.rs`, `src/eigensolve.rs`, `src/linalg.rs`, `src/gpu.rs`: Curtis-Powell-Reid sparse Hessian recovery by distance-2 colouring, Rayleigh-Ritz and FEAST contour eigensolvers, certified pencil inertia, numerical Hessian-vector products, and DLPack device policy.
  - `src/stencil/`: unified point stencil (`Stencil`, `Chain`, `Mesh`, `Triad`).
  - `src/capi.rs`, `src/capi/`, `src/capi_hyperplane.rs`, `src/capi_kappa.rs`: C ABI entry points (`capi` feature). `src/capi/rgflux.rs` loads `rgflux` at runtime; `src/capi/pafi_ohtst.rs` and `src/capi_hyperplane.rs` forward to it.
  - `src/io.rs`: CON and molecular frame I/O (`readcon`, `readcon-db`, `chemfiles` features).
- `include/`: hand-written C header (`include/rgsaddle.h`) and C++ RAII wrappers (`include/rgsaddle/session.hpp`, `include/rgsaddle/stencil.hpp`).
- `third_party/rgflux/`: mirrored `rgflux` C header, license, and `PIN` commit.
- `bind/` and `python/rgsaddle/`: nanobind C++ extension (`bind/ext.cpp`), pure-Python package (`__init__.py`, `ase.py`), and generated stub (`_core.pyi`).
- `docs/`: Org sources (`docs/orgmode/`), Sphinx config (`docs/source/conf.py`, `docs/source/references.bib`) backed by `meerkat.sphinx_site`, C symbol renderer (`docs/render_c_symbols.py`), and hygiene checks (`docs/check_c_symbols.py`, `docs/check_paths.py`, `docs/check_dois.py`).
- `tests/`, `examples/`, `validation/`, `formal/`, `ci/`: Rust, C, C++, and Python tests, runnable examples, Sollya validations, Lean 4 formal proofs, and CI scripts.

## Optional test suites and rustdoc

PAFI, OH-TST, and lambda-integration C ABI calls run in `rgflux`. Tests needing a live library skip unless `RGFLUX_LIBRARY` is set (`RGSADDLE_REQUIRE_RGFLUX=1` turns skips into failures as in CI). `ci/build_rgflux.sh` builds at `third_party/rgflux/PIN`:

```sh
export RGFLUX_LIBRARY="$(ci/build_rgflux.sh)" RGSADDLE_REQUIRE_RGFLUX=1
cargo test --locked --features capi
```

Python bindings build against `nanobind==3.1.0` from `pyproject.toml`. Never hand-edit `python/rgsaddle/_core.pyi`; regenerate it with `python3 scripts/regen_stub.py`:

```sh
python3 -m pip install 'nanobind==3.1.0' 'scikit-build-core>=1.1'
python3 -m pip install --no-build-isolation -e .
python3 scripts/regen_stub.py --check
python3 -m pytest tests/python
```

Verify Rust API documentation across all CI feature sets with `-D warnings` and `-D missing_docs`:

```sh
cargo rustdoc --locked --features capi -- -D missing_docs
cargo rustdoc --locked --features readcon,readcon-db -- -D missing_docs
ci/check_rustdoc.sh
cargo test --locked --doc --features capi
```
