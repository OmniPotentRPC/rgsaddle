`stencil::unit_tangent_scale_free` computes the improved tangent with no
absolute floor on the norm.
A single segment is scaled on its own, and a blend divides the energy
weights by the larger gap.
`unit_tangent_scale_free_with` takes a `TangentFallback`.
Only `TangentFallback::Secant` takes the secant when the three energies
are equal, and reports a vanished direction.
`stencil::unit_tangent` and `tangent::compute_tangent` are unchanged.
