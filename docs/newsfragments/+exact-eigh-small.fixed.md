`exact_eigh` no longer slows down for 128 rows or fewer.
It used Jacobi rotations there, and scanned the whole matrix before each one.
It now takes a Householder reduction and an implicit QL iteration.
At 128 rows that takes milliseconds in place of hundreds of milliseconds.
The error of an eigenvalue stays at the rounding of the largest one, and the
small eigenvalues of a smoothly graded matrix keep their relative accuracy.
They lose digits when the rows fall into groups of very different size, and
earlier than they did with the rotations.
The digits are still the same on every processor, but the last ones differ
from those of earlier versions.
