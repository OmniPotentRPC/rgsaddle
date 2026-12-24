# MIT License
# Copyright 2026 Rohit Goswami
"""Descriptor band on a reaction of nine atoms with GFN2-xTB.

N2O adds to ethylene and closes the ring of 4,5-dihydro-1,2,3-oxadiazole. The
descriptor band and the climbing-image band start from the same path, and a
dimer search from each climbing image has to end at the same first-order saddle.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import rgsaddle

# RGSADDLE_REQUIRE_TBLITE=1 turns the skip into a collection error.
if os.environ.get("RGSADDLE_REQUIRE_TBLITE") != "1":
    pytest.importorskip("ase")
    pytest.importorskip("tblite")
from ase import Atoms
from ase.io import read
from ase.optimize import BFGS
from tblite.ase import TBLite

_ENDPOINTS = (
    Path(__file__).resolve().parent / "fixtures" / "ethylene_n2o" / "ethylene_n2o.xyz"
)
_IMAGES = 7
_ENDPOINT_FMAX = 0.01
_BAND_FORCE_TOL = 0.05
_BAND_STEPS = 100
_SADDLE_FORCE_TOL = 1e-3
_SADDLE_STEPS = 200
_DIFFERENCE = 1e-3


class _Surface:
    """Energies and gradients of whole bands, with a count of the images."""

    def __init__(self, atoms: Atoms) -> None:
        self.atoms = atoms.copy()
        self.atoms.calc = TBLite(method="GFN2-xTB", verbosity=0)
        self.rows = 0

    def __call__(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        energies = np.empty(len(positions))
        gradients = np.empty(np.shape(positions))
        for row, x in enumerate(positions):
            self.atoms.set_positions(np.reshape(x, (-1, 3)))
            energies[row] = self.atoms.get_potential_energy()
            gradients[row] = -self.atoms.get_forces().reshape(-1)
        self.rows += len(positions)
        return energies, gradients


def _relaxed(atoms: Atoms) -> np.ndarray:
    """Coordinates of the minimum below an endpoint."""
    atoms.calc = TBLite(method="GFN2-xTB", verbosity=0)
    assert BFGS(atoms, logfile=None).run(fmax=_ENDPOINT_FMAX, steps=500)
    return atoms.get_positions().reshape(-1)


def _saddle_from(surface: _Surface, positions: np.ndarray, climber: int) -> np.ndarray:
    """Dimer search from the climbing image along the chord of its neighbours."""
    chord = positions[climber + 1] - positions[climber - 1]
    search = rgsaddle._core.MinMode(
        np.ascontiguousarray(positions[climber]),
        chord / np.linalg.norm(chord),
        force_tol=_SADDLE_FORCE_TOL,
    )
    for _ in range(_SADDLE_STEPS):
        report = search.step(surface)
        if report.status == 1:
            return search.position()
    pytest.fail(f"the dimer search did not converge, max_force={report.max_force}")


def _internal_curvatures(surface: _Surface, x: np.ndarray) -> np.ndarray:
    """Hessian eigenvalues without the six rigid motions, lowest first."""
    hessian = np.empty((x.size, x.size))
    for column, step in enumerate(_DIFFERENCE * np.eye(x.size)):
        _, gradients = surface(np.array([x + step, x - step]))
        hessian[:, column] = (gradients[0] - gradients[1]) / (2.0 * _DIFFERENCE)
    arms = x.reshape(-1, 3) - x.reshape(-1, 3).mean(axis=0)
    axes = np.eye(3)
    rigid = [np.broadcast_to(axis, arms.shape).reshape(-1) for axis in axes]
    rigid += [np.cross(axis, arms).reshape(-1) for axis in axes]
    basis, _ = np.linalg.qr(np.array(rigid).T, mode="complete")
    internal = basis[:, 6:]
    return np.linalg.eigvalsh(internal.T @ (0.5 * (hessian + hessian.T)) @ internal)


def test_both_bands_lead_to_the_same_saddle() -> None:
    first, last = read(_ENDPOINTS, index=":")
    surface = _Surface(first)
    path = rgsaddle.idpp_path(_relaxed(first), _relaxed(last), _IMAGES)
    bands = {
        "descriptor": rgsaddle.DescriptorBand(
            path,
            descriptor="morse_pair",
            force_tol=_BAND_FORCE_TOL,
            atomic_numbers=first.get_atomic_numbers().tolist(),
        ),
        "climbing image": rgsaddle.Band(path, force_tol=_BAND_FORCE_TOL),
    }
    energies = []
    bound = 0.0
    for label, band in bands.items():
        surface.rows = 0
        report = band.run(surface, max_steps=_BAND_STEPS)
        assert report.status == 1, (
            f"{label}: max_force={report.max_force} after {surface.rows} rows"
        )
        saddle = _saddle_from(surface, band.positions(), report.ci_index)
        curvatures = _internal_curvatures(surface, saddle)
        assert np.count_nonzero(curvatures < 0.0) == 1, f"{label}: {curvatures[:3]}"
        energies.append(float(surface(saddle[None])[0][0]))
        # A point with the gradient g lies within |g|^2 / (2 k) of the saddle in
        # energy, with k the smallest curvature in magnitude, and |g|^2 is at
        # most 3N force_tol^2.
        bound += saddle.size * _SADDLE_FORCE_TOL**2 / (2.0 * np.min(np.abs(curvatures)))
    assert abs(energies[0] - energies[1]) <= bound
