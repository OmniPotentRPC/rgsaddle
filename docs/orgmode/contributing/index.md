# Contributing

## System prerequisites

- The current stable Rust with clippy and rustfmt; CI formats, lints and tests with it.
- rustup and jq, which the minimum supported Rust version checks below use to install the toolchain that `rust-version` in `Cargo.toml` names.
- A C compiler, and a C++ compiler with C++17 support and its standard library headers. The C and C++ smoke tests call `cc` and `c++`, or the compilers named by `CC` and `CXX`. The CMake builds below use the same compilers. If Clang cannot find `cstddef`, set `CXX=g++`. Or install the libstdc++ development package for the GNU Compiler Collection (GCC) version that Clang selects.
- GNU m4, which the GNU Multiple Precision Arithmetic Library (GMP) build behind the `verify` feature needs. On Debian and Ubuntu install the `m4` package.
- CMake, which the `chemfiles` and `highs` features use to build native libraries. CMake 4 needs `CMAKE_POLICY_VERSION_MINIMUM=3.5` for the chemfiles build. uses the same setting.

## Build and test

Build and test a pinned checkout with its Cargo lockfile. The C and C++ smoke tests require the C ABI library as well as the test executables.

``` bash
cargo build --locked --features capi
cargo test --locked --features capi
CMAKE_POLICY_VERSION_MINIMUM=3.5 cargo clippy --locked --all-targets --all-features -- -D warnings
cargo fmt --check
```

The PAFI, OH-TST and lambda integration calls run in rgflux, which this library loads at run time. The tests of the loading build a stand-in library with `cc` and need nothing else. The tests of the numbers need rgflux: they skip without `RGFLUX_LIBRARY`, and `RGSADDLE_REQUIRE_RGFLUX=1` makes that a failure, as in CI. `ci/build_rgflux.sh` builds the library at the commit that `third_party/rgflux/PIN` names and prints its path:

``` bash
export RGFLUX_LIBRARY="$(ci/build_rgflux.sh)" RGSADDLE_REQUIRE_RGFLUX=1
cargo test --locked --features capi
```

`third_party/rgflux/rgflux.h` is the header at that commit, and `src/capi/rgflux.rs` mirrors its table of functions. A new pin changes `PIN` and the header together, and the script refuses a header that differs from the pinned one.

Optional features are checked with their dependencies enabled. The `faer` feature is part of the default set. It is the dense self-adjoint spectrum used by connect. The Kani workflow's verification step builds with `--no-default-features --features capi` so that job does not compile `pulp`. The `kani-github-action` default command is a bare `cargo-kani`, which would enable `faer`. The workflow overrides that command and does not pass `--ignore-global-asm`. Build the Python package with scikit-build-core (`pip install .`) and run `tests/python` against the installed package. The algebra and interval checks live in `validation` and `tests/symbolic`; the Lean libraries live in `formal`. The verify workflow's symbolic-script step runs those checks and leaves `validation/benchmark/` out. Those files are the pt-island campaign drivers. They import optbench and take a checkout plus a long run, so they are not part of the minute-long symbolic check.

A git dependency names a full 40-character `rev`, never a `tag` or `branch`, with the exact version of the crate at that commit, such as `version = "=0.5.2"`. Cargo keys a git source by its reference, so a dependent that pins the same commit another way locks a second copy. `ci/consumer` is such a dependent: it takes this checkout by path and linkcell, minimage, rgmin, and rgpot-core from crates.io. Its requirements change together with those of `Cargo.toml`. The CI test job runs the check and compiles the consumer:

``` bash
python3 ci/check_dependency_pins.py
cargo check --manifest-path ci/consumer/Cargo.toml --target-dir target
```

## Minimum supported Rust version

The minimum supported Rust version (MSRV) is `1.91.1`, the `rust-version` in `Cargo.toml`. A change must not need a newer compiler, and must pass the MSRV checks below as well as the stable ones. Clippy adds and revises lints between releases, so code that stable's clippy accepts can fail the MSRV's, and the reverse. The `msrv` job of the CI workflow reads `rust-version` with `cargo metadata` and installs that toolchain. It runs the clippy steps of the test and readcon jobs and of the verify workflow's rust job on it, then builds and tests `--features capi`, all with `--locked`. A dependency in `Cargo.lock` that needs a newer compiler fails the job. Edition 2024's resolver avoids that when it can: `cargo update` prefers versions that support the MSRV. To raise the MSRV, edit `rust-version`; the job and the commands below read it from there. These commands reproduce the job:

``` bash
msrv=$(cargo metadata --no-deps --format-version 1 | jq -er '.packages[] | select(.name == "rgsaddle") | .rust_version')
rustup toolchain install "$msrv" --profile minimal --component clippy
cargo +"$msrv" clippy --locked --all-targets --features capi -- -D warnings
cargo +"$msrv" clippy --locked --all-targets --features readcon -- -D warnings
cargo +"$msrv" clippy --locked --all-targets --features readcon,readcon-db -- -D warnings
cargo +"$msrv" clippy --locked --all-targets --features capi,verify -- -D warnings
cargo +"$msrv" build --locked --features capi
cargo +"$msrv" test --locked --features capi
```

## Python stub

`python/rgsaddle/_core.pyi` is the output of nanobind's stubgen on the installed extension. Do not edit it by hand. The typing job of the Python binding workflow regenerates it with nanobind 3.1.0 and fails on any difference. The extension renders its own signatures, so `build-system.requires` in `pyproject.toml` pins the same nanobind. Give a binding that takes a callable or returns a tuple an `nb::sig`, as `connect` does; a bare `Callable` or `tuple` fails `mypy --strict`. After a change to `bind/ext.cpp`, rebuild against the pinned nanobind and regenerate the stub:

``` bash
python -m pip install 'nanobind==3.1.0' 'scikit-build-core>=1.1'
python -m pip install --no-build-isolation .
python scripts/regen_stub.py
```

`python scripts/regen_stub.py --check` prints the difference and exits nonzero, as the typing job does. The script reads the pin from `pyproject.toml` and refuses another nanobind.

## Documentation

Narrative pages are the Org sources under `docs/orgmode`. The `meerkat.sphinx_site` Sphinx extension exports them to reStructuredText under `docs/source` during the build and generates `changelog.md`, `llms.txt`, `llms-full.txt`, and `robots.txt`. Git ignores those generated files, so edit the Org sources and do not add generated files. Build the site as the docs workflow does:

``` bash
python3 docs/check_c_symbols.py
python3 docs/check_paths.py
python3 docs/check_dois.py
pixi run --locked -e docs docbld
pixi run --locked -e docs linkcheck
```

The API documentation builds with every rustdoc warning denied on each feature set CI tests, and once with private items. A public doc that links a private item, a broken or redundant intra-doc link, a bare URL or unclosed HTML fails the CI test job. Each entry point opens with an example on a small analytic surface, which `cargo test` runs.

``` bash
ci/check_rustdoc.sh
cargo test --locked --doc --features capi
```

Retain numerical assertions and record the source, dependency and library revisions with performance results.

## Changelog

Each change adds a fragment under `docs/newsfragments` and leaves `CHANGELOG.md` as it is. Name the fragment `+<slug>.<type>.md`, or `<issue>.<type>.md` for a change with an issue number. The types are the sections of `towncrier.toml`: `breaking`, `security`, `removed`, `deprecated`, `added`, `doc`, `dev`, `changed`, `fixed` and `misc`. Write Markdown with one sentence per line. A release collects the fragments into `CHANGELOG.md` under a new heading, and `--draft` prints that heading without writing it:

``` bash
uvx --from towncrier==26.9.0 towncrier build --draft --version <version>
```

## Release to crates.io

A pushed `v*` tag starts `publish.yml` on the tagged commit. The workflow fetches the tag, obtains a crates.io token through `rust-lang/crates-io-auth-action`, and runs `cargo publish --locked --no-verify -p rgsaddle`. `rgmin`, `linkcell`, `minimage` and the `rgpot-pair` dev-dependency all come from crates.io, so every dependency of the published manifest resolves from the registry. `--no-verify` is kept in the workflow; run `cargo publish --dry-run --locked` on a checkout before tagging to verify the package.

Before tagging, run the MSRV test line above, bump versions as below, and collect the changelog.

## Release to PyPI

A `v*` tag publishes the Python package to PyPI through `pypi.yml`; the crate upload is the crates.io workflow above. `pypi.yml` uses PyPI trusted publishing, so the repository stores no PyPI token. Before the first upload, the PyPI account that administers the project adds a pending publisher at <https://pypi.org/manage/account/publishing/> with these values:

- PyPI Project Name: `rgsaddle`
- Owner: `OmniPotentRPC`
- Repository name: `rgsaddle`
- Workflow name: `pypi.yml`
- Environment name: `pypi`

The first upload creates the project and turns the pending publisher into its trusted publisher. Only the `publish` job runs in the `pypi` environment with `id-token: write`, so required reviewers added to that environment in the repository settings pause every upload until one approves it.

To release a version:

1.  Merge `develop` into `main` and, on `main`, run `cog bump --auto`, or `cog bump --version <version>` to name the version. The pre-bump hook of `cog.toml` runs the shared `prepare.py` script from `stackhands/.github`, which updates `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `meson.build`, `CITATION.cff`, `codemeta.json`, `.zenodo.json`, `docs/source/conf.py`, and the files listed under `[version]` in `meerkat.toml`, then collects changelog fragments into `CHANGELOG.md` with towncrier. cocogitto commits the result as `chore(version): <version>` and tags it `v<version>`, and the post-bump hook verifies every version copy with `prepare.py --check`. `tests/package_version.rs` and the policy workflow run the same checks, so a copy edited by hand fails CI.
2.  Push `main` and the tag. The tag runs `publish.yml` and `pypi.yml` on GitHub-hosted runners; neither workflow needs a local publish.

The `versions` job stops the run unless the tag is `v` followed by the version in both `Cargo.toml` and `pyproject.toml`. The `wheels` job runs cibuildwheel with the `[tool.cibuildwheel]` table of `pyproject.toml` on Linux `x86_64` and `aarch64`, macOS `arm64` and `x86_64`, and Windows `x86_64`, and tests every wheel. The `smoke` job installs each platform's wheels into a fresh virtual environment under CPython 3.10, 3.14 and 3.14t, and the sdist under 3.12, and imports the package. `publish` uploads after every other job has passed. An install test of a wheel that GitHub finds no machine for does not hold the upload, since the wheel has passed the test suite in its build. "Re-run failed jobs" catches up on it, and does the same for a wheel whose build found no machine; the upload waits for that wheel.

A pushed tag runs the workflows of the tagged commit, so a tag cut before `pypi.yml` existed, such as `v0.5.0`, does not start it. Once `pypi.yml` is on the default branch, a manual run with the `tag` input builds and publishes such a tag:

``` bash
gh workflow run pypi.yml --ref main -f tag=v0.5.0
```

The sources come from the tag and the `[tool.cibuildwheel]` table from the branch given with `--ref`, so a repair of the wheel build on that branch reaches a tag cut before it. A deployment branch rule on the `pypi` environment must admit that branch. A manual run without the input builds and smoke-tests the selected branch and uploads nothing.

## Contact

Report bugs, ask questions and propose changes on the issue tracker at <https://github.com/OmniPotentRPC/rgsaddle/issues>. The maintainer is Rohit Goswami (rgoswami@ieee.org), the author listed in `Cargo.toml` and `pyproject.toml`.

## Acknowledgments

The nudged elastic band (NEB) force assembly is ported from eOn . The tangents, springs, projections and climbing-image force keep eOn's branch structure. They come from eOn's `NEBTangent`, `NEBSpringForce` and `NEBForceProjection`.

Other parts follow existing codes. AutoNEB follows the window and spring rescaling of the AutoNEB in the Atomic Simulation Environment (ASE). The Sella sessions follow the optimizer, constraints and eigensolvers of Sella. `nichols_step` and the Powell update follow i-PI under the MIT option of its licence.

The crate builds on rgmin for its steppers and on linkcell for cutoff neighbour walks. ndarray, faer and rayon supply arrays, dense linear algebra and threads. The optional features read structure files with readcon-core and chemfiles. readcon-db stores traces and restarts. The `verify` checks use rug, which binds GMP and the GNU Multiple Precision Floating-Point Reliable (MPFR) library. The Python package is built with nanobind, scikit-build-core and Corrosion. Its `rgsaddle.ase` module uses ASE.
