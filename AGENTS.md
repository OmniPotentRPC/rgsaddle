# Contributor instructions

Instructions for contributors working in `rgsaddle`. Extended module layout and optional feature test instructions live in `docs/maintainer/agent-reference.md`.

## Build and test

Build the C ABI library before running the test suite so the C and C++ smoke tests can link `target/debug/librgsaddle.so`:

```sh
cargo build --locked --features capi
cargo test --locked --features capi
cargo clippy --locked --all-targets --features capi -- -D warnings
cargo fmt --check
```

Check optional feature sets, dependency pins, and MSRV (`rust-version` in `Cargo.toml`, `1.91.1`):

```sh
cargo test --locked --features readcon,readcon-db
cargo clippy --locked --all-targets --features capi,verify -- -D warnings
python3 ci/check_dependency_pins.py
cargo check --manifest-path ci/consumer/Cargo.toml --target-dir target
```

`rgsaddle` never gains a cargo dependency on `rgflux` (`rgflux` depends on this crate). Every git dependency in `Cargo.toml` and `ci/consumer/Cargo.toml` must pin a full 40-character `rev` alongside an exact `version = "=x.y.z"` specifier. See `docs/maintainer/agent-reference.md` for `RGFLUX_LIBRARY`, Python nanobind (`nanobind==3.1.0`, `scripts/regen_stub.py`), and `cargo rustdoc` checks.

## Documentation build and checks

Narrative and reference pages live in `docs/orgmode/*.org`. Do not hand-edit exported `.rst` files under `docs/source/` or `docs/orgmode/reference/c-symbols.org`; regenerate them from the sources (`meerkat.sphinx_site` exports Org pages, `changelog.md`, `llms.txt`, and `llms-full.txt` during `docbld`):

```sh
python3 docs/render_c_symbols.py
python3 docs/check_c_symbols.py
python3 docs/check_paths.py
python3 docs/check_dois.py
pixi run --locked -e docs docbld
```

## C ABI minor version rule

`include/rgsaddle.h` defines `RGSADDLE_ABI_MAJOR` and `RGSADDLE_ABI_MINOR`. Every wire struct opens with `rgsaddle_version_t` and `uint64_t flags`. When adding new C ABI symbols, flags, or wire structs on a branch off `develop`, set `RGSADDLE_ABI_MINOR` to `develop`'s `RGSADDLE_ABI_MINOR` plus one (never skip or invent higher numbers, and never break existing struct layouts or symbol signatures within the same major version). Update `src/capi.rs` and any version assertions in `tests/` to match.

## Configuration struct convention

Every public configuration, tuning, or options struct must:

1. Carry `#[non_exhaustive]` so adding fields later is not a breaking change.
2. Implement `Default` (or provide a documented canonical constructor when required inputs have no sensible default) with published, unit-agnostic defaults.
3. Provide chainable `#[must_use]` `with_*` builder methods via the `with_setters!` macro in `src/config.rs` (`val` fields take `T`; `opt` fields take `impl Into<Option<T>>`).

## General and system-agnostic methods

Rates and free energies (PAFI, OH-TST, Bennett-Chandler, lambda integration on a plane) belong in `rgflux`. `solid_prefactor` stays in `rgsaddle` because its Vineyard prefactor on the atom strain coordinate is built only from this crate's strain chart, stress, and Hessian code. All optimization, saddle-search, and path methods in `rgsaddle` must remain general, unit-agnostic, and system-agnostic:

- Never hardcode chemical elements, pair styles, lattice constants, or material-specific parameters inside library modules.
- Surfaces communicate through general traits (`PointSurface`, `BandSurface`, `HyperplaneSampler`) in the caller's energy, length, mass, and time units.
- Specific potentials, materials, and benchmark systems belong only in `tests/`, `examples/`, `bench/`, or `validation/`.

## Commit message and prose rules

- Follow conventional commits (`feat`, `fix`, `chore`, `docs`, `refactor`, `test`, `bench`, `ci`, `style`).
- Keep the commit subject line at most 72 characters and wrap commit bodies at 72 characters.
- Put code identifiers, file paths, types, functions, and flags in backticks (`like_this`).
- Never use dashes (double hyphens, en-dash, or em-dash) as punctuation in commit messages or documentation prose; use colons, commas, parentheses, or separate sentences instead.
- Never include pull request numbers, commit hashes, or ticket IDs in commit messages or documentation.
- Never use `!` after the commit type or scope, never frame changes as breaking changes, and never add trailers of any kind.
- Write commit messages from a file using `git commit -F <file> --cleanup=whitespace`.
