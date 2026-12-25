"""ASE wrappers reject a non-default FIRE schedule on another stepper."""

from __future__ import annotations

import os

import numpy as np
import pytest

if os.environ.get("RGSADDLE_REQUIRE_ASE") != "1":
    pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.calculator import Calculator

from rgsaddle.ase import MinModeAtoms, SimplifiedString


class Bowl(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms, properties, system_changes):  # type: ignore[no-untyped-def]
        Calculator.calculate(self, atoms, properties, system_changes)
        r = atoms.positions
        x = float(r[0, 0])
        y = float(r[0, 1])
        z = float(r[0, 2])
        energy = (x * x - 1.0) ** 2 + 2.0 * y * y + 2.0 * z * z
        forces = np.zeros_like(r)
        forces[0, 0] = -4.0 * x * (x * x - 1.0)
        forces[0, 1] = -4.0 * y
        forces[0, 2] = -4.0 * z
        self.results = {"energy": float(energy), "forces": forces}


def _atom(x: float, y: float) -> Atoms:
    atoms = Atoms("H", positions=[[x, y, 0.0]])
    atoms.calc = Bowl()
    return atoms


def _images() -> list[Atoms]:
    images = []
    for index in range(5):
        t = index / 4.0
        images.append(_atom(-1.0 + 2.0 * t, 0.2 * np.sin(np.pi * t)))
    return images


def test_wrappers_reject_a_non_fire_stepper_at_construction() -> None:
    bare = Atoms("H", positions=[[0.2, 0.1, 0.0]])
    with pytest.raises(ValueError, match="translation='fire'"):
        MinModeAtoms(bare, translation="lbfgs", fire_variant="guenole2020")
    with pytest.raises(ValueError, match="rgmin or guenole2020"):
        MinModeAtoms(bare, translation="fire", fire_variant="fire2")
    held = MinModeAtoms(_atom(0.2, 0.1), translation="lbfgs")
    assert held.fire_variant == "rgmin"
    published = MinModeAtoms(_atom(0.2, 0.1), translation="fire", fire_variant="guenole2020")
    assert published.fire_variant == "guenole2020"

    images = [Atoms("H", positions=[[float(i), 0.0, 0.0]]) for i in range(3)]
    with pytest.raises(ValueError, match="method='fire'"):
        SimplifiedString(images, method="lbfgs", fire_variant="guenole2020")
    with pytest.raises(ValueError, match="rgmin or guenole2020"):
        SimplifiedString(images, fire_variant="fire2")
    plain = SimplifiedString(_images(), method="lbfgs", fire_variant="rgmin")
    assert plain.fire_variant == "rgmin"
    published_string = SimplifiedString(_images(), method="fire", fire_variant="guenole2020")
    assert published_string.fire_variant == "guenole2020"


def test_omitted_variant_matches_explicit_rgmin() -> None:
    left = MinModeAtoms(_atom(0.7, 0.05), mode=[0.3, 0.8, 0.2], translation="fire")
    right = MinModeAtoms(
        _atom(0.7, 0.05),
        mode=[0.3, 0.8, 0.2],
        translation="fire",
        fire_variant="rgmin",
    )
    left_session = left._ensure()
    right_session = right._ensure()
    for _ in range(4):
        left_session.step(left._surface)
        right_session.step(right._surface)
    assert np.array_equal(left_session.position(), right_session.position())

    plain = SimplifiedString(_images(), method="fire", max_move=0.1, min_mode=False)
    named = SimplifiedString(
        _images(),
        method="fire",
        max_move=0.1,
        min_mode=False,
        fire_variant="rgmin",
    )
    plain.run(fmax=1e-3, steps=3, logfile=None)
    named.run(fmax=1e-3, steps=3, logfile=None)
    assert np.array_equal(plain.get_positions(), named.get_positions())
