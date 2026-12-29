`SparseHessian::lowest_eigenpairs` returns the lowest eigenpairs for more than 32 atoms.
Since 0.3.0 it could return others there without an error, also for `k = 1`, so a saddle could look like a minimum.
It now checks its answer with a second search, and a search that is not certain is an error.
Every `k` up to the number of coordinates works, where 47 and more panicked, and a larger `k` is an error.
`soft_mode_then_full_directions` therefore works for more than 32 atoms.
