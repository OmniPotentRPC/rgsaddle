`lanczos_lowest_modes` returns the lowest modes, and modes that are orthogonal to each other.
From 3.4.0 to 3.6.0 it could return a higher curvature as the lowest, or the same mode twice, without an error.
`vineyard_prefactor_slq` took the unstable mode from it, so its rates in those releases can be wrong without an error, also with a `saddle_mode_iters` as large as the number of coordinates.
It now returns an error when `saddle_mode_iters` is too small to be sure of the unstable mode, also for calls whose rate happened to be right.
A `saddle_mode_iters` of at least the number of coordinates is always enough up to 2048 coordinates.
`vineyard_prefactor_lanczos` asks for every mode, and its rates were right in every check.
