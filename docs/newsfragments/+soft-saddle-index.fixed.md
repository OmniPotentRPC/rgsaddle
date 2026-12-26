`saddle_index` and the saddle check of the bands and the minimum-mode sessions could set `converged` on an index that missed a soft or a repeated negative mode.
They now go on until the count is certain, up to a chance of 1 in 100.
A curvature that decides the count is refined until its residual cannot carry it across `-negative_tol`.
The search also bounds, from the residuals it has, how little a mode it has not seen can overlap the start vectors, and goes on until fewer than 1 in 100 draws of them would hide one.
A negative curvature found as often as the start vectors can show it gets one more start vector.
`converged` is false when `max_actions` runs out before that, and the index is then a lower bound.
Of 100 seeds on 111 coordinates with the eigenvalue -1 three times and no mode given, all gave index 2 with `converged` set, and 1 does now.
On a 36 by 36 Hessian with the eigenvalues -3 and -0.005, six zeros and 28 positive ones, 5 of 100 seeds gave index 1 with `converged` set, and none does now, for 32 products as before.
A clear first-order saddle takes as many products as before.
On the slab of `tests/band_fixed_atoms.rs`, which has soft modes, the check of the index-3 point takes 76 to 83 gradients in place of 62 to 71, and that of the index-1 saddle 72 to 80 in place of 71 to 76.
`edge` drops the small turns of a nearly straight structure from the count when a bend of it is a turn as well.
