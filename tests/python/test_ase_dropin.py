"""ASE-shaped NEB, minimum-mode, and Sella drivers."""

from __future__ import annotations

import os

import numpy as np
import pytest

# RGSADDLE_REQUIRE_ASE=1 turns the skip into a collection error.
if os.environ.get("RGSADDLE_REQUIRE_ASE") != "1":
    pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.optimize import FIRE

from rgsaddle import SearchEnd
from rgsaddle.ase import MinModeAtoms, NEB, Sella


class Bowl(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms, properties, system_changes):  # type: ignore[no-untyped-def]
        Calculator.calculate(self, atoms, properties, system_changes)
        r = atoms.positions
        energy = 2.0 * r[0, 0] ** 2 + 5.0 * r[0, 1] ** 2
        forces = np.zeros_like(r)
        forces[0, 0] = -4.0 * r[0, 0]
        forces[0, 1] = -10.0 * r[0, 1]
        self.results = {"energy": float(energy), "forces": forces}


class Slope(Calculator):
    """Energy increases with x. The last image can slope into the band."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, into: bool, **kwargs):  # type: ignore[no-untyped-def]
        super().__init__(**kwargs)
        self.into = into

    def calculate(self, atoms, properties, system_changes):  # type: ignore[no-untyped-def]
        Calculator.calculate(self, atoms, properties, system_changes)
        x = float(atoms.positions[0, 0])
        forces = np.zeros_like(atoms.positions)
        if x > 1.5:
            forces[0, 0] = -1.0 if self.into else 1.0
        elif 0.5 < x < 1.5:
            forces[0, 0] = -1.0
        self.results = {"energy": x, "forces": forces}


class Wells(Calculator):
    """Minima at x = -1 and x = 1 with a saddle between them."""

    implemented_properties = ["energy", "forces"]

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=()):  # type: ignore[no-untyped-def]
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        x, y, z = self.atoms.get_positions()[0]
        bump = x * x - 1.0
        self.results["energy"] = float(bump * bump + y * y + z * z)
        self.results["forces"] = np.array([[-4.0 * x * bump, -2.0 * y, -2.0 * z]])


def _in_the_wells(x: float) -> Atoms:
    atoms = Atoms("H", positions=[[x, 0.0, 0.0]])
    atoms.calc = Wells()
    return atoms


def _chain(calc_factory, xs):  # type: ignore[no-untyped-def]
    images = []
    for x in xs:
        atoms = Atoms("H", positions=[[x, 0.0, 0.0]], cell=[8.0, 8.0, 8.0], pbc=False)
        atoms.calc = calc_factory()
        images.append(atoms)
    return images


def test_interpolate_places_the_interior_on_the_segment() -> None:
    images = _chain(Bowl, [-1.0, 0.0, 1.0])
    images[1].positions[0, 0] = 4.0
    neb = NEB(images, k=0.1, climb=False)
    neb.interpolate()
    assert images[1].positions[0, 0] == 0.0
    neb.interpolate(method="idpp")
    assert np.isfinite(images[1].positions).all()
    spline = NEB(images, method="spline")
    assert np.all(np.isfinite(spline.get_forces()))
    string = NEB(images, method="string")
    assert np.all(np.isfinite(string.get_forces()))
    with pytest.raises(NotImplementedError, match="no-such-method"):
        NEB(images, method="no-such-method")
    with pytest.raises(NotImplementedError, match="dynamic_relaxation"):
        NEB(images, dynamic_relaxation=True)
    listed = NEB(images, k=[0.2, 0.4], method="improvedtangent")
    assert np.all(np.isfinite(listed.get_forces()))
    with pytest.raises(ValueError, match="springs"):
        NEB(images, k=[0.2])


def test_neb_interpolate_follows_ase_constraint_modes() -> None:
    images = _chain(Bowl, [-1.0, 0.5, 1.0])
    images[1].set_constraint(FixAtoms([0]))
    neb = NEB(images, method="improvedtangent")
    with pytest.raises(RuntimeError, match="Constraints in image 1"):
        neb.interpolate()
    neb.interpolate(apply_constraint=True)
    assert images[1].positions[0, 0] == 0.5
    neb.interpolate(apply_constraint=False)
    assert images[1].positions[0, 0] == 0.0


def test_a_slope_into_the_band_does_not_climb() -> None:
    into = NEB(_chain(lambda: Slope(into=True), [0.0, 1.0, 2.0]), k=0.1, climb=True)
    away = NEB(_chain(lambda: Slope(into=False), [0.0, 1.0, 2.0]), k=0.1, climb=True)
    into_force = into.get_forces()
    away_force = away.get_forces()
    assert into.ci is None
    assert abs(float(into_force[0, 0])) < 1e-8
    assert away.ci == 1
    assert float(away_force[0, 0]) > 0.5


def test_neb_is_an_ase_optimizable() -> None:
    images = _chain(Bowl, [-0.4, 0.0, 0.4])
    neb = NEB(images, k=0.5, climb=False)
    neb.interpolate()
    opt = FIRE(neb, logfile=None)
    opt.run(fmax=0.2, steps=8)
    assert np.isfinite(neb.get_positions()).all()


def test_min_mode_drops_the_perpendicular_force_above_the_well() -> None:
    atoms = Atoms("H", positions=[[0.4, 0.3, 0.0]])
    atoms.calc = Bowl()
    search = MinModeAtoms(atoms, mode=[1.0, 0.0, 0.0], kind="dimer", max_rotations=6)
    forces = search.get_forces()
    assert abs(float(forces[0, 1])) < 1e-8
    assert abs(float(forces[0, 0])) > 0.5
    assert search.curvature > 0.0


def test_sella_step_stays_finite() -> None:
    atoms = Atoms("H3", positions=[[0.2, 0.0, 0.0], [1.2, 0.1, 0.0], [0.4, 1.1, 0.0]])
    atoms.calc = Bowl()
    opt = Sella(atoms, order=1, delta=0.05)
    opt.run(fmax=1.0, steps=2)
    assert np.isfinite(atoms.positions).all()


def test_sella_ends_at_a_saddle() -> None:
    atoms = _in_the_wells(0.2)
    opt = Sella(atoms, delta=0.05)
    assert opt.end == SearchEnd.SEARCHING
    assert opt.run(fmax=1e-3, steps=100)
    assert opt.end == SearchEnd.SADDLE
    assert abs(float(atoms.positions[0, 0])) < 1e-3


@pytest.mark.parametrize(
    ("x", "end_check", "done", "end"),
    [
        (0.0, True, True, SearchEnd.SADDLE),
        (1.0, True, False, SearchEnd.NO_SADDLE),
        (1.0, False, True, SearchEnd.UNCHECKED),
    ],
)
def test_sella_tells_a_minimum_from_a_saddle(
    x: float, end_check: bool, done: bool, end: SearchEnd
) -> None:
    atoms = _in_the_wells(x)
    opt = Sella(atoms, end_check=end_check)
    assert opt.run(fmax=1e-3, steps=50) is done
    assert opt.end == end
    assert atoms.positions.tolist() == [[x, 0.0, 0.0]]
    # The check at a minimum takes a few calls, and no step follows it.
    assert atoms.calc.calls < 15
    assert opt.run(fmax=1e-3, steps=50) is done
    assert opt.end == end


def test_sella_goes_on_with_a_tighter_force() -> None:
    atoms = _in_the_wells(0.2)
    opt = Sella(atoms, delta=0.05)
    assert opt.run(fmax=0.3, steps=100)
    rough = abs(float(atoms.positions[0, 0]))
    assert opt.run(fmax=1e-4, steps=100)
    assert abs(float(atoms.positions[0, 0])) < min(rough, 1e-4)
