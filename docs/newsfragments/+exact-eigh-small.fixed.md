`exact_eigh` no longer slows down for 128 rows or fewer.
It used Jacobi rotations there, and scanned the whole matrix before each one.
It now takes a Householder reduction and an implicit QL iteration.
At 128 rows that takes milliseconds in place of hundreds of milliseconds.
Its eigenvalues are closer to the exact ones, and the small eigenvalues of a
graded positive definite matrix keep their relative accuracy.
The digits are still the same on every processor, but the last ones differ
from those of earlier versions.
