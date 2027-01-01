# Kani null and short-length guards

Every `extern "C"` function in `src/capi.rs` and `src/capi/sessions.rs`
whose signature has both a pointer and a length is covered. The harness
passes a null pointer with a length in `0..=4`, and a non-null dangling
pointer whose length fails the guard (`n <= 0`, `n_atoms < 1`,
`n_images < 3`, or `n_atoms < 2` for `rgsaddle_place_perp_dummy`).
Both calls return before `from_raw_parts`. The unwind bound on each
harness is 1.

Lengths are a `u8` or an `i8`. The same harnesses with an `i64`
nondeterministic length did not finish in 90 seconds, and a hosted
runner was stopped while `cap_max_abs` was still running. That was the
encoding of the length, not an unsupported construct. No harness is
deferred to a schedule. The session body is not reached. Three bodies are
replaced under `cfg(kani)`, described below, because leaving them in the
proof drops the build. Every other callee is the real function.
A shard that does not report success fails the workflow.

The prove step is the only `cargo kani` invocation. It passes
`--no-default-features --features capi`. The default `faer` feature
stays off, so `pulp` is not compiled. `pulp` contains global assembly,
which Kani 0.68 rejects. Its only path into this crate is faer
(`faer`, `faer-traits`, `gemm-common`, and `qd`; `cargo tree -i pulp`
on a default build). With the feature off every dense spectrum comes
from Jacobi rotations, at any order. The sella harnesses do not enable a
feature or a dependency the other shards lack.

`rgsaddle_indexk_step_at` is the first stub. Its null checks stay in
`step_with`, which the harness calls. The session step after those
checks is `step_with_body`. Under `cfg(kani)` that function returns
before the session, because the real body calls `catch_unwind` and
Kani 0.68 still requires that intrinsic to return `i32` (the toolchain
returns `bool`). Replacing only that body keeps the real checks in the
proof.

`rgsaddle_band_create` and `rgsaddle_band_create_solid` share the second
stub. Their checks stay in `band_from_parts`, and the session is built
in `open_band`. That session reaches thread locals with a destructor in
`minimage` 0.4 and `linkcell` 0.10, and the standard library reaches
`catch_unwind` for them. A thread local without a destructor compiles.
Under `cfg(kani)` `open_band` panics, so a proof that succeeds also
shows that no null or short input reaches it.

`rgsaddle_irc_create` and `rgsaddle_irc_create_from_surface` share the
third stub. They store the reason of a refusal for `rgsaddle_last_error`,
in a thread local with a destructor. Under `cfg(kani)` `set_last_error`
and `record` store nothing. The proofs check the returned pointer, and
the text is checked by the tests. A harness other than these four and
`indexk_step_at_null_and_short` calls the real function.

`model-checking/kani-github-action` defaults to `cargo-kani` with no
arguments. That command enables `faer` and compiles `pulp` before this
step, and it failed every shard. The workflow overrides that command
so the action only installs Kani. `--ignore-global-asm` is not used:
the proofs do not reach `pulp`, and hiding its assembly would not be
a proof of code this build does not contain.

Connect calls faer for a dense self-adjoint spectrum. These guards
return on a null pointer or a non-positive length before
`from_raw_parts`, so they do not enter a session or that spectrum.

`cap_max_abs` is two harnesses, null and short. The other 29 entry
points keep both obligations in one harness. That is 31 proofs of 30
functions.

Kani 0.68.0, CBMC 6.11.0, on this machine. The command was
`cargo kani --no-default-features --features capi --harness kani_proofs::abi_guards::<name> --output-format terse`.
The time column is CBMC's `Verification Time`.

| Harness | C function | Result | Time (s) |
|---|---|---|---|
| `band_create_null_and_short` | `rgsaddle_band_create` | success, 0 failed | 4.748 |
| `band_create_solid_null_and_short` | `rgsaddle_band_create_solid` | success, 0 failed | 5.550 |
| `minmode_create_null_and_short` | `rgsaddle_minmode_create` | success, 0 failed | 2.518 |
| `nichols_step_null_and_short` | `rgsaddle_nichols_step` | success, 0 failed | 2.297 |
| `prfo_step_null_and_short` | `rgsaddle_prfo_step` | success, 0 failed | 2.422 |
| `hessian_powell_null_and_short` | `rgsaddle_hessian_powell` | success, 0 failed | 1.726 |
| `hessian_bofill_null_and_short` | `rgsaddle_hessian_bofill` | success, 0 failed | 1.591 |
| `cap_max_abs_null` | `rgsaddle_cap_max_abs` | success, 0 of 1477 failed | 0.474 |
| `cap_max_abs_short` | `rgsaddle_cap_max_abs` | success, 0 of 1478 failed | 0.669 |
| `index1_create_null_and_short` | `rgsaddle_index1_create` | success, 0 failed | 0.901 |
| `irc_create_null_and_short` | `rgsaddle_irc_create` | success, 0 failed | 1.352 |
| `irc_create_from_surface_null_and_short` | `rgsaddle_irc_create_from_surface` | success, 0 failed | 2.363 |
| `sella_min_create_null_and_short` | `rgsaddle_sella_min_create` | success, 0 failed | 0.836 |
| `sella_min_create_on_null_and_short` | `rgsaddle_sella_min_create_on` | success, 0 failed | 0.868 |
| `sella_min_create_internal_null_and_short` | `rgsaddle_sella_min_create_internal` | success, 0 failed | 1.036 |
| `sella_min_create_cell_null_and_short` | `rgsaddle_sella_min_create_cell` | success, 0 failed | 0.929 |
| `sella_min_create_cell_internal_null_and_short` | `rgsaddle_sella_min_create_cell_internal` | success, 0 failed | 1.180 |
| `sella_saddle_create_null_and_short` | `rgsaddle_sella_saddle_create` | success, 0 failed | 0.848 |
| `sella_saddle_create_on_null_and_short` | `rgsaddle_sella_saddle_create_on` | success, 0 failed | 0.917 |
| `sella_saddle_create_internal_null_and_short` | `rgsaddle_sella_saddle_create_internal` | success, 0 failed | 0.998 |
| `sella_saddle_create_cell_null_and_short` | `rgsaddle_sella_saddle_create_cell` | success, 0 failed | 0.949 |
| `sella_saddle_create_cell_internal_null_and_short` | `rgsaddle_sella_saddle_create_cell_internal` | success, 0 failed | 1.110 |
| `constraints_create_null_and_short` | `rgsaddle_constraints_create` | success, 0 failed | 1.020 |
| `samd_create_null_and_short` | `rgsaddle_samd_create` | success, 0 failed | 0.634 |
| `pes_create_null_and_short` | `rgsaddle_pes_create` | success, 0 failed | 1.051 |
| `internal_pes_create_null_and_short` | `rgsaddle_internal_pes_create` | success, 0 failed | 0.918 |
| `internal_pes_create_dummies_null_and_short` | `rgsaddle_internal_pes_create_dummies` | success, 0 failed | 0.956 |
| `internal_pes_create_from_find_null_and_short` | `rgsaddle_internal_pes_create_from_find` | success, 0 failed | 1.749 |
| `place_perp_dummy_null_and_short` | `rgsaddle_place_perp_dummy` | success, 0 failed | 0.622 |
| `landscape_create_null_and_short` | `rgsaddle_landscape_create` | success, 0 failed | 2.010 |
| `indexk_step_at_null_and_short` | `rgsaddle_indexk_step_at` | success, 0 failed | 0.073 |

Not harnesses, because the signature has no length:

* Pointer-only entry points, including `rgsaddle_abi_stamp`,
  `rgsaddle_band_step`, and the `free` functions.
  `rgsaddle_indexk_step_at` is the exception: it has no length, and
  the harness checks a null session and a null report. Both return
  before the session is read.
* `rgsaddle_internal_pes_n_int`, which writes a count and does not take
  a length.
* A positive length with a live buffer. After the guard the body builds
  a session. That path is outside this contract.

Kani warns that `caller_location` and foreign functions are unsupported.
Those warnings are not a skipped harness. The proofs above finished
with no failed property, so those constructs were not reachable.
