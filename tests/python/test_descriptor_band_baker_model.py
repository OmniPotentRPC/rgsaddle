# MIT License
# Copyright 2026 Rohit Goswami
"""Descriptor band between the endpoints of two reactions of the Baker set.

The surface is a model with a known path: a parabolic barrier along the
straight line between the two frames and a harmonic wall around that line.
The band starts on an arc beside the line, with no image at the top.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import rgsaddle

_GEOMETRIES = Path(__file__).resolve().parents[2] / "bench" / "descriptor-band" / "geometries"
_ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8}
_BARRIER = 1.0
_WALL = 1.0
_FORCE_TOL = 5e-3


def _frames(name: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Reactant and product coordinates and the elements of a two-frame file."""
    lines = (_GEOMETRIES / name).read_text(encoding="utf-8").splitlines()
    n_atoms = int(lines[0])
    first, second = (
        [line.split() for line in lines[start : start + n_atoms]] for start in (2, n_atoms + 4)
    )
    assert [row[0] for row in first] == [row[0] for row in second]
    reactant = np.array([row[1:] for row in first], dtype=np.float64).reshape(-1)
    product = np.array([row[1:] for row in second], dtype=np.float64).reshape(-1)
    return reactant, product, [_ATOMIC_NUMBERS[row[0]] for row in first]


@pytest.mark.parametrize("name", ["23_hcn_h2.xyz", "17_claisen.xyz"])
def test_descriptor_band_climbs_the_model_barrier(name: str) -> None:
    reactant, product, atomic_numbers = _frames(name)
    length = float(np.linalg.norm(product - reactant))
    along = (product - reactant) / length

    def surface(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offset = positions - reactant
        progress = offset @ along / length
        beside = offset - np.outer(progress * length, along)
        energies = 4.0 * _BARRIER * progress * (1.0 - progress) + _WALL * np.sum(beside**2, axis=1)
        slope = 4.0 * _BARRIER * (1.0 - 2.0 * progress) / length
        return energies, np.outer(slope, along) + 2.0 * _WALL * beside

    fractions = np.linspace(0.0, 1.0, 8)
    bow = np.resize([1.0, -1.0], reactant.size)
    bow -= (bow @ along) * along
    bow *= 0.3 / np.linalg.norm(bow)
    start = (
        reactant
        + np.outer(fractions, product - reactant)
        + np.outer(np.sin(np.pi * fractions), bow)
    )
    band = rgsaddle.DescriptorBand(
        start,
        descriptor="morse_pair",
        cutoff=5.0,
        max_radial=3,
        max_angular=2,
        gaussian_width=0.35,
        damping=1e-3,
        climb=True,
        ci_trigger_force=1.0,
        force_tol=_FORCE_TOL,
        max_move=0.08,
        remove_translation=False,
        atomic_numbers=atomic_numbers,
    )
    report = band.run(surface, max_steps=400)
    assert report.status == 1, f"max_force={report.max_force}"

    # The force on the climbing image is its gradient g mirrored along the
    # tangent, so |g|^2 is at most 3N force_tol^2. On this quadratic surface
    # the energy of that image is then within |g|^2 / (2 k) of the barrier,
    # with k the smaller curvature: 3.5e-4 and 8.1e-3 here. A band without a
    # climb ends 4.6e-3 and 0.25 below the barrier.
    curvature = min(8.0 * _BARRIER / length**2, 2.0 * _WALL)
    bound = reactant.size * _FORCE_TOL**2 / (2.0 * curvature)
    assert abs(float(np.max(band.energies())) - _BARRIER) <= bound
