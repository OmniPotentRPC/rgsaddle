AutoNEB starts from the endpoints, inserts an image where the band is coarsest, relaxes that neighbourhood, and climbs at the end. The climbing image and the dimer are one Householder reflection: Goswami, Gunde, and Jónsson, Front. Chem. (2026), https://doi.org/10.3389/fchem.2026.1807063. The band and this climb stage follow that step, then Chill et al., Modelling Simul. Mater. Sci. Eng. 22, 055002 (2014), https://doi.org/10.1088/0965-0393/22/5/055002, with eOn v2.9.0.1, https://doi.org/10.5281/zenodo.18529496, then Kolsbjerg, Groves, and Hammer, J. Chem. Phys. 145, 094107 (2016), https://doi.org/10.1063/1.4961868.

On the double well, AutoNEB used more force calls than one fixed CI-NEB: 1.42 times as many, median 71 against 52, with a 95% BCa interval of 1.33 to 1.52 over 32 paired seeds. Prefer CI-NEB for that single barrier. Müller-Brown from B to C has mean ratio 0.46 (median 268 against 762, interval 0.35 to 0.79) over 31 paired seeds. The two-barrier path from A to B through the intermediate minimum has mean ratio 0.95, interval 0.81 to 1.23, medians 643 and 740, over 32 paired seeds. A pair with a censored side is dropped. Zoom-NEB (`BandConfig::zoom`, `ZoomConfig`) is an opt-in adaptive windowing refinement on `BandSession`, not a growth method.


# Minimal example

`BandConfig::autoneb` carries the tuning. `None` is a fixed band. `AutoNeb::new` reads that tuning, or the defaults when it is `None`.

```rust
let config = BandConfig::default()
    .with_autoneb(AutoNebTuning::default().with_n_simul(3).with_n_max(7));
let mut search = AutoNeb::new(config, endpoints)?;
let report = search.run(&surface)?;
```

`run` is one shot. A second call is refused. The reactant stays where the host placed it. With `BandConfig::remove_rotation_and_translation` off, the product stays as well. With the fit on, the session places every later image of the window, including the right image, in the frame of the stored left image, and the search writes that fitted window back. The stored path is the path the session optimized. The energies are the energies of those fitted images, so the path, the energies and both endpoints are one band.


# What the knobs do

The knobs are the fields of `BandConfig::autoneb`.

<table border="2" cellspacing="0" cellpadding="6" rules="groups" frame="hsides">


<colgroup>
<col  class="org-left" />

<col  class="org-right" />

<col  class="org-left" />

<col  class="org-left" />
</colgroup>
<thead>
<tr>
<th scope="col" class="org-left">Field</th>
<th scope="col" class="org-right">Default</th>
<th scope="col" class="org-left">ASE name</th>
<th scope="col" class="org-left">Role</th>
</tr>
</thead>
<tbody>
<tr>
<td class="org-left"><code>n_simul</code></td>
<td class="org-right">3</td>
<td class="org-left"><code>n_simul</code></td>
<td class="org-left">Free images in a local window. The window pins one image on each side.</td>
</tr>

<tr>
<td class="org-left"><code>n_max</code></td>
<td class="org-right">7</td>
<td class="org-left"><code>n_max</code></td>
<td class="org-left">Images at the end, endpoints included. At least <code>n_simul + 2</code>.</td>
</tr>

<tr>
<td class="org-left"><code>local_force_tol</code></td>
<td class="org-right">0.1</td>
<td class="org-left"><code>fmax[0]</code></td>
<td class="org-left">Force stop for every window before the climb.</td>
</tr>

<tr>
<td class="org-left"><code>local_max_steps</code></td>
<td class="org-right">100</td>
<td class="org-left"><code>maxsteps[0]</code></td>
<td class="org-left">Step cap for those windows.</td>
</tr>

<tr>
<td class="org-left"><code>climb_max_steps</code></td>
<td class="org-right">2000</td>
<td class="org-left"><code>maxsteps[1]</code></td>
<td class="org-left">Step cap for the climbing window.</td>
</tr>

<tr>
<td class="org-left"><code>space_energy_ratio</code></td>
<td class="org-right">0.5</td>
<td class="org-left"><code>space_energy_ratio</code></td>
<td class="org-left">Threshold between the longest segment and the peak-weighted energy gap.</td>
</tr>

<tr>
<td class="org-left"><code>climb</code></td>
<td class="org-right">on</td>
<td class="org-left"><code>climb</code></td>
<td class="org-left">Arm the climbing image after the last insertion.</td>
</tr>

<tr>
<td class="org-left"><code>full_band</code></td>
<td class="org-right">off</td>
<td class="org-left">&#xa0;</td>
<td class="org-left">Also relax the full band after the climbing window. ASE stops without this stage.</td>
</tr>

<tr>
<td class="org-left"><code>threads</code></td>
<td class="org-right">1</td>
<td class="org-left">&#xa0;</td>
<td class="org-left">Image-evaluation threads. ASE's world size is the nearest name, and it is not this knob.</td>
</tr>

<tr>
<td class="org-left"><code>record_samples</code></td>
<td class="org-right">off</td>
<td class="org-left">&#xa0;</td>
<td class="org-left">Store one <code>f64</code> per degree of freedom per force call. Off stores nothing and takes no lock.</td>
</tr>

<tr>
<td class="org-left"><code>interpolant</code></td>
<td class="org-right">linear</td>
<td class="org-left"><code>interpolate_method</code></td>
<td class="org-left">Placement of new images. <code>Idpp</code> uses pair distances and <code>Trics</code> uses internal coordinates.</td>
</tr>
</tbody>
</table>

Construction fills the band to `n_simul + 2` by cutting the longest segment, one image at a time. Each image is the minimum-image midpoint. ASE's AutoNEB, given only the two endpoints, places `n_simul` images in one equal-spaced interpolate. The two fills meet on a unit segment when `n_simul` is 1 or 3, and they differ for 2.

`run` then relaxes a local window, inserts one image, and repeats until `n_max`. The window is ASE's `which_images_to_run_on`. `nneb` starts at `h - 1 - n_simul / 2`, where `h` is the highest-energy image, endpoints included. Ties keep the lower index. The four clamps are `max(nneb, 0)`, `min(nneb, n - n_simul - 2)`, `min(nneb, first_missing - 1)`, and `max(nneb + n_simul, last_missing) - n_simul`. `first_missing` and `last_missing` look only at interior images. The ends then walk outward until both hold an energy.

The peak-weighted gap of a segment is the absolute value of `(E[j+1] - E[j]) * (E[j+1] + E[j] - 2 E_min) / (2 (E_max - E_min))`. `f_R` is the longest length over the endpoint separation. `g_R` is the largest weight over `(E_max - E_min)`. The longest segment is cut when `g_R` is not positive or `f_R / g_R` exceeds `space_energy_ratio`. Otherwise the largest weight is cut. Ties keep the lower index, including `+0.0` against `-0.0`.

Climbing uses `BandConfig::climbing`: `BandConfig::default()` sets `CiConfig::after(0.5)`, with trigger factor 0 and trigger force 0.5, and `None` falls back to trigger factor 0.5 and trigger force 0 when `climb` is on. The climbing window and, when `full_band` is set, the full band stop at `BandConfig::force_tol`. Buildup leaves climbing off. The default leaves `full_band` off and stops after the climbing window, as ASE and the paper do. The extra stage costs calls: on the same budget comparison its median was 30 on the double well, 315 from B to C, and 285 from A to B, and it raised the two-barrier call ratio to 1.70 over 31 paired seeds. A pair with a censored side is dropped.


# How it differs from ASE

The inserted image is the minimum-image midpoint. The fill from two endpoints cuts one midpoint at a time, while ASE places `n_simul` images in one interpolate. The Müller-Brown comparison uses FIRE 1.0, ASE's original FIRE, with this crate's step cap of 2.5 times the starting step. Both codes then insert at index 2 and then at index 1.

`AutoNebInterpolant::Linear`, the default, places that midpoint. ASE's AutoNEB defaults to `interpolate_method='idpp'` and interpolates the three images `[left, copy, right]` of the cut segment. `AutoNebInterpolant::Idpp` does the same for every new image, the fill included: the target pair distances are the mean of the two segment ends, as in Smidstrup, Pedersen, Stokbro, and Jonsson, J. Chem. Phys. 140, 214106 (2014), https://doi.org/10.1063/1.4878664. The relaxation is this crate's L-BFGS with `IdppConfig`, not ASE's MDMin, and pair distances use the minimum image when `BandConfig::cell` is set. A zero row is an open axis, so a slab or a wire is accepted. Three nonzero rows must be linearly independent. An all-zero cell is refused. With two endpoints and one free image the fill is the interior row of `idpp_path` with three images (or `idpp_path_fixed_image` on a slab or a wire). A single atom has no pairs, so both interpolants place the same image.

`AutoNebTuning::with_trics` constructs a seven-image TRICS path on the cut
segment and inserts its middle image.  It is an option of the tuning, not a
variant of `AutoNebInterpolant`, so `interpolant` must stay `Linear` while it
is set.  A local iterative-inversion failure or degenerate midpoint returns a
solver error.  It requires unwrapped nonperiodic coordinates.  See
`howto/path-initialization` for choosing the seed.


# One session per unchanged window

An unchanged window keeps its `BandSession`, so the L-BFGS pairs survive the moment climbing is armed on those same images. A new index set starts with empty memory. The optional full band is a new session when it is not the same index set as the local window.


# Force calls and threads

`AutoNebReport::surface_rows` counts force calls. One row of `BandSurface::eval` is one call. Known endpoint energies are seeded into a new window, so those two images are not evaluated again. A window that stops on its step cap clears only the free images.

`threads` changes speed only for a surface whose rows do not depend on the batch they arrive in. There is no SIMD path. Above 1, one thread pool lasts for the whole search. Each evaluation is split into contiguous blocks, one per rank, and the block is stored at its image index after every rank has finished. The inserted image does not depend on which block finished first. A warm step evaluates the free images of the window, so that step is capped by `n_simul`. A release timing runs AutoNEB to convergence with L-BFGS at the default step caps, on the double well and on Müller-Brown from B to C, with at least 1 ms of spin per row and the median of five interleaved repetitions. FIRE does not bring the `n_simul` 8 double well under the force tolerance inside the climb cap, so the timed runs use L-BFGS. The double well at `n_simul` 3 is 11 force calls and goes from 12.1 ms to 4.55 ms at 8 threads. At `n_simul` 8 it is 378 calls, with 46 batches of 8 free images, and goes from 416 ms to 56.7 ms (7.35 times, efficiency 0.92). Müller-Brown from B to C at `n_simul` 3 is 263 calls and goes from 291 ms to 108 ms. At `n_simul` 8 it is 1602 calls, with 199 batches of 8, and goes from 1765 ms to 231 ms (7.63 times, efficiency 0.95). A pool microbenchmark of 16 images is separate. Its spawn-and-join cost is 0.015 ms per call at 8 threads.

One thread evaluates the batch in a single call. The surface then sees one block per call when `threads` is above 1. A host that tells a whole-band evaluation from an interior evaluation by the row count should leave `threads` at 1.


# Springs

A uniform spring keeps a private per-segment list.
A fill from two endpoints sets every segment to `k * (n_simul + 1)`.
Each later insertion replaces the cut segment with two segments of
twice that constant.
A start that already holds more than two images doubles on every
fill insert.
An energy-weighted spring is not written into that list.
Each window receives the same energy-weighted kind, and the band
resolves the constants from the energies of the images in that
window, including its endpoints, on every evaluation.
`EnergyEnds::Window`, the default, takes `E_ref` from that window's
own ends.
`EnergyEnds::Path` carries the reactant and product of the full path
when a window no longer has those images at its ends, and AutoNEB
copies those two energies onto the window before the window is built.
`EnergyReference` still chooses the higher or the lower of that pair.
The highest interior image and each segment's higher image stay
images of the window.
An insertion therefore gets constants from the new images, not a
copy of the cut segment.
The energy-weighted rule is that of Henkelman, Uberuaga and Jonsson,
J. Chem. Phys. 113, 9901 (2000), https://doi.org/10.1063/1.1329672, with `E_ref`
the higher-energy endpoint, max(E<sub>0</sub>, E<sub>n</sub>).
Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026),
https://doi.org/10.3389/fchem.2026.1807063, use this energy-weighted spring, and
so do Ásgeirsson et al., J. Chem. Theory Comput. 17, 4929 (2021),
https://doi.org/10.1021/acs.jctc.1c00462, so the chain stiffens near the saddle.
A live Onsager-Machlup spring is carried the same way, and each
evaluation rebuilds its displacements from the forces, as eOn's
`buildSpringStrategy` does.
A host-supplied weighted list and stored Onsager-Machlup
displacements are refused: an inserted image has no entry, and
copying one would keep a stale value.
The solid-state block is not part of this loop.

`EnergyWeightedDensity::Fixed`, the default, keeps `k_min` and `k_max`. `EnergyWeightedDensity::SegmentCount` multiplies both by `n/n_0` when a window is built. `n_0` is the segment count of the path passed to `AutoNeb::new`, before the initial fill. `n` is the segment count of the full path at that window. Goswami, Gunde, and Jónsson, Front. Chem. 14, 1807063 (2026), https://doi.org/10.3389/fchem.2026.1807063, use one interval `[k_min, k_max]` for this spring. Henkelman and Jónsson, J. Chem. Phys. 113, 9978 (2000), https://doi.org/10.1063/1.1323224, write the parallel spring as `k` times the difference of the neighbouring segment lengths. On a path of fixed length those lengths shrink as `1/n`, so the same fractional spacing error is shorter by `n_0/n` unless `k` grows as `n/n_0`. Ásgeirsson et al., J. Chem. Theory Comput. 17, 4929 (2021), https://doi.org/10.1021/acs.jctc.1c00462, publish the same one interval. Scaling both ends keeps that dimensionless weight. The rule has one interval for the window, so the factor is shared by every segment. A uniform spring that starts from two images already uses this ratio: the fill sets every segment to `k * (n_simul + 1)`. A uniform spring and a live Onsager-Machlup spring ignore the setting.
