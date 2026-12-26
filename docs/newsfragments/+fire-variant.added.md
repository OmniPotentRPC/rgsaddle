Band and minimum-mode FIRE sessions take `FireVariant`.
`FireVariant::Rgmin` stays the default and keeps the positions of a session that leaves the field unset.
`FireVariant::Guenole2020` selects FIRE 2.0 of Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020), <doi:10.1016/j.commatsci.2020.109584>, and needs the FIRE 2.0 stepper.
It installs `FirePreset::Guenole2020` from rgmin 2.2.1.
That preset follows algorithm 2.
On a non-positive power that stepper moves half a step back and evaluates the force again at the corrected point before the Euler kick.
Each such step costs one more force evaluation.
The initial delay holds the time step for 20 steps, where algorithm 2 holds it for 19, because 19 would also move the delay before the step grows.
The default schedule keeps the ceiling of 2.5 times the opening step that rgmin 2.2.1 installs, which is not a value Bitzek, Koskinen, Gähler, Moseler, and Gumbsch publish.
A band on the trust-region stepper takes no schedule other than `FireVariant::Rgmin`.
An index-k search with `k > 1` reads `MinModeConfig::fire_variant`.
`FireVariant::Rgmin` still opens that search at timestep 1.
Any other schedule opens it at `MinModeConfig::time_step`.
That step has to be finite and positive.
Otherwise `IndexKSession::new` returns `SaddleError::Invalid`.
The message is `FIRE time step must be finite and positive`.
No session is built.
The C codes are `RGSADDLE_FIRE_RGMIN` and `RGSADDLE_FIRE_GUENOLE2020` (ABI minor 79).
Python `Band` and `MinMode` take `fire_variant` (`rgmin` or `guenole2020`).
`MinMode` also takes `method` (`lbfgs` by default, or `fire`).
Only `fire` applies `fire_variant`.
On the double-well band in `tests/fire_variant.rs` (9 images, force tolerance 1e-3, maximum move 0.1, climbing always on, saddle check off, refinement off) the default schedule took 43 steps and 352 image rows and `Guenole2020` took 32 steps and 380 rows.
The same band with the default min-mode refinement left on, the saddle check off, and climbing left at `CiConfig::after(0.5)` took 8 steps and 34 rows on both schedules, and the images still differed.
The same band with that min-mode refinement left on, the saddle check off, and climbing set to `CiConfig::always()`, took 5 steps and 25 rows on both schedules, and the images still differed.
On the 11-image Müller-Brown climbing band in that test (climbing `CiConfig::always()`, force tolerance 1e-3, maximum move 0.05, saddle check off, refinement off) the default schedule converged in 1732 steps and 17084 rows, and `Guenole2020` converged in 4265 steps and 53480 rows.
On one Müller-Brown dimer in that test the default schedule took 47 steps and 123 force calls and `Guenole2020` took 35 steps and 127.
`tests/fire_variant.rs` records those counts on rgmin 2.2.1.
