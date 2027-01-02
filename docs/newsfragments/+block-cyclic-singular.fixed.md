`block_cyclic` checks every bead order against the whole ring. A singular
ring, such as that of a free particle, is `SaddleError::Singular` where it
could return the logarithm of a rounding error. A regular ring with a nearly
zero complement keeps its digits. A shift `tau` that lifts a zero eigenvalue
must be larger than the zero tolerance of the whole ring. A ring above
`DENSE_ROWS_MAX` rows without an accurate block factor is
`SaddleError::Solver`, and its dense matrix is no longer formed.
