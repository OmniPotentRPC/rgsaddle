`Index1Session` and `SellaSaddleSession` no longer report a saddle at a
minimum.
Once the force is gone they look for a negative curvature, which takes one or
two force calls at a saddle as a rule and ten or more at a minimum.
The check proves at least one negative curvature and not exactly one.
A caller that reads only the old status sees a search at a minimum as still
running, in Rust `Index1Status::Running` or a false `at_saddle`.
Further steps neither move the atoms nor call the surface, so read `end()`.
`rgsaddle.ase.Sella.run` returns `False` at a minimum, and a second `run` with
a tighter `fmax` or moved atoms goes on instead of keeping the old threshold.
The `evaluations` of an `rgsaddle_index1_step` report count the surface calls.
They were always 0.
