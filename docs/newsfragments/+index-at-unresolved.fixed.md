`index_at` stopped after at most 64 Hessian actions and could miss a soft negative mode of a large system without a word. It now goes on until the sign of every eigenvalue that decides the count is certain, with the engine of `saddle_index`.
On a quadratic surface of 480 coordinates with the eigenvalues -3 and -0.05 and the rest from 0.1 to 60, it gave index 1 and now gives 2.
`IndexCheck::max_actions` (`with_max_actions`, 400) limits the search. `IndexReport::unresolved` counts the modes that it leaves on neither side of the cutoff, `IndexReport::residuals` has the residual of each eigenvalue, and `is_first_order` needs `unresolved` to be zero.
`certify_vineyard_pair` refuses such a point with `VineyardIndexError::MinimumUnresolved` or `SaddleUnresolved`, and `SolidDimer` sets `rejected` and `SolidDimerReport::unresolved_modes`.
Coordinates of fixed atoms whose gradient a surface zeroes no longer add negative modes that do not exist. For that the check reads the gradient at the point, one more evaluation.
A clear saddle takes 64 to 76 actions in up to 480 coordinates, in place of 64.
