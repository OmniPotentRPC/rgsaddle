`factor_cyclic_with` and `logdet_cyclic_with` take a `CyclicConfig`.
With `dense_fallback` off they never form the dense matrix of the ring. A
singular ring, or one without a usable block factor, is then
`SaddleError::CyclicRefused` with its `CyclicRefusal`. The default is on.
`apply_cyclic` is the product of the ring with a vector.
