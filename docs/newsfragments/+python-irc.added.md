`rgsaddle.Irc` follows a reaction path from a saddle to a minimum in Python, on a surface that is a Python function.
`trace` returns the points with their energies as an `IrcPath`, and `from_surface` finds the direction of negative curvature.
When the path fails, the exception names the branch, the step and the cause, and `path()` keeps the points before it.
