"""Reaction paths on the surface of Mueller and Brown, Theor. Chim. Acta 53, 75 (1979).

The two coordinates are x and y of one atom of unit mass. z has a harmonic well.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import pytest

import rgsaddle

A = np.array([-200.0, -100.0, -170.0, 15.0])
AC = np.array([-1.0, -1.0, -6.5, 0.7])
B = np.array([0.0, 0.0, 11.0, 0.6])
C = np.array([-10.0, -10.0, -6.5, 0.7])
X0 = np.array([1.0, 0.0, -0.5, -1.0])
Y0 = np.array([0.0, 0.5, 1.5, 1.0])

SADDLE = np.array([-0.822001558733, 0.624312802815, 0.0])
MINIMA = {
    "forward": (np.array([-0.050010822998, 0.466694104872, 0.0]), -80.767818),
    "reverse": (np.array([-0.558223634633, 1.441725841805, 0.0]), -146.699517),
}
MASSES = np.ones(1)
MODE = np.array([0.7, -0.7, 0.0])

Surface = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def mueller_brown(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = x[0]
    dx, dy = a - X0, b - Y0
    terms = A * np.exp(AC * dx * dx + B * dx * dy + C * dy * dy)
    gradient = [terms @ (2.0 * AC * dx + B * dy), terms @ (B * dx + 2.0 * C * dy), 100.0 * c]
    return np.array([terms.sum() + 50.0 * c * c]), np.array([gradient])


def failing_after(calls: int, error: BaseException) -> Surface:
    seen = 0

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal seen
        seen += 1
        if seen > calls:
            raise error
        return mueller_brown(x)

    return surface


def session(**controls: object) -> rgsaddle.Irc:
    return rgsaddle.Irc(SADDLE, MASSES, MODE, **{"dx": 0.05, **controls})  # type: ignore[arg-type]


@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("kind", [rgsaddle.IrcKind.GS2, rgsaddle.IrcKind.SELLA_SPHERE])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_each_branch_ends_on_its_minimum(direction: str, kind: rgsaddle.IrcKind, sign: float) -> None:
    irc = rgsaddle.Irc(SADDLE, MASSES, sign * MODE, direction, kind=kind, dx=0.05)
    path = irc.trace(mueller_brown)
    point, energy = MINIMA[direction]
    assert path.at_minimum
    np.testing.assert_allclose(path.positions[-1], point, atol=1e-4)
    assert path.energies[-1] == pytest.approx(energy, abs=1e-5)
    assert path.max_forces[-1] <= 0.05
    assert path.positions.shape == (len(path), 3)
    assert np.all(np.diff(path.energies) < 1e-8)
    assert np.all(np.diff(path.arcs) >= 0.0)
    assert path.evaluations >= len(path)
    for x, value in zip(path.positions, path.energies, strict=True):
        assert mueller_brown(x[None])[0][0] == value


def test_a_morokuma_branch_runs_down() -> None:
    path = session(kind=rgsaddle.IrcKind.MOROKUMA, dx=0.02).trace(mueller_brown, max_steps=20)
    assert path.energies[-1] < path.energies[0]


def test_from_surface_finds_the_launch_mode() -> None:
    found = rgsaddle.Irc.from_surface(mueller_brown, SADDLE, MASSES, np.array([1.0, 0.2, 0.3]), dx=0.05)
    path = found.trace(mueller_brown)
    assert path.energies[-1] == pytest.approx(MINIMA["forward"][1], abs=1e-5)


def test_the_mass_scales_the_step() -> None:
    light = session()
    heavy = rgsaddle.Irc(SADDLE, np.array([4.0]), MODE, dx=0.05, kick=0.05)
    assert light.step(mueller_brown).arc <= heavy.step(mueller_brown).arc + 0.05
    step = np.linalg.norm(heavy.position() - SADDLE)
    assert step == pytest.approx(0.5 * np.linalg.norm(light.position() - SADDLE), rel=0.2)


def test_steps_walk_the_same_path_as_a_trace() -> None:
    stepped, traced = session(), session()
    np.testing.assert_array_equal(stepped.position(), SADDLE)
    reports = [stepped.step(mueller_brown) for _ in range(5)]
    path = traced.trace(mueller_brown, max_steps=5)
    assert not path.at_minimum
    np.testing.assert_array_equal(stepped.path().positions, path.positions)
    np.testing.assert_array_equal(stepped.position(), path.positions[-1])
    np.testing.assert_array_equal([report.energy for report in reports], path.energies)
    np.testing.assert_array_equal([report.arc for report in reports], path.arcs)
    np.testing.assert_array_equal([report.max_force for report in reports], path.max_forces)
    assert path.evaluations < sum(report.evaluations for report in reports)


def test_the_other_direction_starts_again_at_the_saddle() -> None:
    irc = session()
    irc.trace(mueller_brown)
    irc.set_direction("reverse")
    assert len(irc.path()) == 0
    assert irc.path().positions.shape == (0, 3)
    np.testing.assert_array_equal(irc.position(), SADDLE)
    path = irc.trace(mueller_brown)
    assert path.energies[-1] == pytest.approx(MINIMA["reverse"][1], abs=1e-5)


def test_a_failed_surface_keeps_the_path_and_the_session_goes_on() -> None:
    irc = session()
    error = ConnectionError("the energy server is gone")
    with pytest.raises(ConnectionError, match="server is gone") as caught:
        irc.trace(failing_after(12, error))
    assert caught.value is error
    kept = irc.path()
    assert len(kept) > 0
    np.testing.assert_array_equal(irc.position(), kept.positions[-1])
    if sys.version_info >= (3, 11):
        note = f"IRC forward branch, step {len(kept) + 1} from arc length {kept.arcs[-1]:.6g}"
        assert error.__notes__ == [note]
    path = irc.trace(mueller_brown)
    np.testing.assert_array_equal(path.positions[: len(kept)], kept.positions)
    assert path.energies[-1] == pytest.approx(MINIMA["forward"][1], abs=1e-5)


@pytest.mark.parametrize(
    ("answer", "kind", "text"),
    [
        (lambda e, g: [e, g], TypeError, r"must return the tuple \(energy, gradient\)"),
        (lambda e, g: (e, g, g), TypeError, r"must return the tuple \(energy, gradient\)"),
        (lambda e, g: (float(e[0]), g), TypeError, "energy: expected float64 C-contiguous"),
        (lambda e, g: (e, g.astype(np.float32)), TypeError, "gradient: expected float64"),
        (lambda e, g: (e, g[0]), ValueError, r"gradient: expected shape \(1, 3\), got \(3,\)"),
        (lambda e, g: (e * np.nan, g), rgsaddle.NumericalError, "non-finite value in irc energy"),
        (lambda e, g: (e, np.full_like(g, np.inf)), rgsaddle.NumericalError, "non-finite value in irc gradient"),
    ],
)
def test_a_wrong_answer_of_the_surface_is_named(
    answer: Callable[[np.ndarray, np.ndarray], object], kind: type[Exception], text: str
) -> None:
    irc = session(direction="reverse")
    irc.trace(mueller_brown, max_steps=2)
    arc = f"{irc.path().arcs[-1]:.6g}"
    with pytest.raises(kind, match=f"^IRC reverse branch, step 3 from arc length {arc}: .*{text}"):
        irc.step(lambda x: answer(*mueller_brown(x)))  # type: ignore[arg-type, return-value]
    assert len(irc.path()) == 2


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"saddle": np.zeros(6)}, r"saddle: expected shape \(3,\), got \(6,\)"),
        ({"mode": np.zeros(4)}, r"mode: expected shape \(3,\), got \(4,\)"),
        ({"masses": np.zeros(0)}, r"masses: expected shape \(N,\) with N > 0"),
        ({"masses": -MASSES}, "IRC session: .*mass"),
        ({"mode": np.zeros(3)}, "IRC session: .*mode"),
        ({"mode": np.full(3, np.nan)}, "IRC session: .*mode"),
        ({"dx": 0.0}, "IRC session: .*dx must be positive"),
        ({"force_tol": -1.0}, "IRC session: .*force_tol"),
        ({"kind": 9}, "IRC session: .*unknown IRC kind 9"),
        ({"force_gate": 9}, "IRC session: .*unknown force gate 9"),
        ({"direction": "up"}, "direction must be forward or reverse"),
        ({"max_inner": 0}, "max_inner must be at least 1"),
    ],
)
def test_a_wrong_argument_is_named(change: dict[str, object], text: str) -> None:
    arguments: dict[str, object] = {"saddle": SADDLE, "masses": MASSES, "mode": MODE, **change}
    with pytest.raises(ValueError, match=text):
        rgsaddle.Irc(**arguments)  # type: ignore[arg-type]


def test_a_failure_while_the_launch_mode_is_sought_is_the_surface_error() -> None:
    with pytest.raises(ZeroDivisionError):
        rgsaddle.Irc.from_surface(failing_after(2, ZeroDivisionError()), SADDLE, MASSES, MODE)
    with pytest.raises(ValueError, match="IRC launch mode at the saddle: .*irc energy"):
        rgsaddle.Irc.from_surface(
            lambda x: (np.array([np.nan]), np.zeros((1, 3))), SADDLE, MASSES, MODE
        )
    with pytest.raises(ValueError, match="dr and krylov_dim must be positive"):
        rgsaddle.Irc.from_surface(mueller_brown, SADDLE, MASSES, MODE, dr=0.0)


def test_the_surface_cannot_use_its_own_session() -> None:
    irc = session()

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        irc.position()
        return mueller_brown(x)

    with pytest.raises(RuntimeError, match="Irc is in use"):
        irc.step(surface)
    irc.step(mueller_brown)


@pytest.mark.parametrize("dx", [0.05, 1.0])
def test_forces_in_place_of_the_gradient_stop_the_trace(dx: float) -> None:
    def forces(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        energy, gradient = mueller_brown(x)
        return energy, -gradient

    irc = session(dx=dx, kick=0.05)
    with pytest.raises(RuntimeError, match="IRC forward branch, step .*minus the force"):
        irc.trace(forces)
    kept = irc.path()
    assert np.all(np.linalg.norm(np.diff(kept.positions, axis=0), axis=1) > 0.0)
    np.testing.assert_array_equal(irc.position(), kept.positions[-1])


def test_a_trace_needs_a_step() -> None:
    with pytest.raises(ValueError, match="max_steps must be at least 1"):
        session().trace(mueller_brown, max_steps=0)


def test_reset_and_lengths_keep_the_point() -> None:
    irc = session()
    irc.trace(mueller_brown, max_steps=3)
    before = irc.position()
    irc.reset()
    irc.set_lengths(kick=0.02)
    np.testing.assert_array_equal(irc.position(), before)
    assert len(irc.path()) == 3
    path = irc.trace(mueller_brown)
    assert path.energies[-1] == pytest.approx(MINIMA["forward"][1], abs=1e-5)
