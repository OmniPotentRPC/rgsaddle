# Choose a path initializer

Use `PathInitializer` when a driver needs the same choice as NEB or Gaussian process NEB. It accepts two endpoint geometries and returns an image-major Cartesian path.

## Choose the method

| Initializer | Choose it when | Important limit |
|----|----|----|
| `Linear` | The endpoint mapping is already good and no atom collision or large group rotation lies between the endpoints. | It does not preserve molecular geometry. |
| `Idpp` | Pair-distance interpolation is enough to remove collisions. | Each image is relaxed independently. |
| `Trics` | Bonds, bends, torsions, or fragment rotations should change in molecular internal coordinates, especially when one coordinate chart becomes singular. | Coordinates must be unwrapped and nonperiodic. |

`IdppConfig::weight` selects the distance whose inverse fourth power weighs a pair in the IDPP objective. `IdppWeight::Current`, the default, takes the distance in the image (Smidstrup, Pedersen, Stokbro, and Jónsson, J. Chem. Phys. 140, 214106 (2014), <doi:10.1063/1.4878664> ). That weight grows without bound as two atoms meet and keeps them apart. `IdppWeight::Interpolated` takes the interpolated distance. That weight stays constant while an image relaxes and finite where two atoms meet, and `connect` starts from it.

TRICS refines a seed path. `TricsSeed::Linear` is the default. `TricsSeed::Idpp` first creates an IDPP path and then applies the TRICS diagnostic, segmented interpolation, and splicing.

``` rust
use rgsaddle::{
    IdppConfig, PathInitializer, TricsSeed, TricsStartConfig,
    initialize_path,
};

let start = TricsStartConfig::default()
    .with_seed(TricsSeed::Idpp(IdppConfig::default()));
let path = initialize_path(
    reactant.view(),
    product.view(),
    9,
    None,
    &PathInitializer::Trics(start),
)?;
```

Pass `path` to `BandSession::new` or to a Gaussian process NEB host. The initializer has no potential energy callback and does not evaluate a surface. The direct `trics_path` function accepts an existing path from any source.

## AutoNEB

Select TRICS for every inserted AutoNEB image with `AutoNebTuning::default().with_trics(TricsStartConfig::default())`, leaving `interpolant` at its default. AutoNEB samples a seven-image TRICS segment and takes its midpoint. If iterative inversion of that local segment fails or produces a degenerate midpoint, insertion returns a solver error. Periodic AutoNEB rejects TRICS because rotations and the diagnostic require unwrapped free-space coordinates.

## C

ABI minor 66 adds `rgsaddle_trics_path`. The caller supplies an initial path from linear interpolation, `rgsaddle_idpp_path`, or another source. Input and output each hold `n_images * 3 * n_atoms` doubles in image-major order.

``` c
rgsaddle_status_t status = rgsaddle_trics_path(
    n_images, n_atoms, initial,
    50, 1.0e-8, 0.1,
    1, 0.0018, 1000,
    1.0, output);
```

The tolerances and the move cap are in angstrom. Pass the length of one angstrom in the caller's coordinates as the argument before `output`, here 1.0 for a path in angstrom and 0.1 for nanometres. In Rust the same value is `TricsConfig::length_per_angstrom`.

The C function uses geometry-only bond inference. Rust callers that know the topology can set `TricConfig::bonds` explicitly. Python does not expose an IDPP path initializer, so there is no separate Python TRICS wrapper.
