"""FIRE schedule keyword on Band and MinMode."""

from __future__ import annotations

import numpy as np
import pytest

from rgsaddle._core import Band, MinMode


def _well(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]
    energy = (x * x - 1.0) ** 2 + 2.0 * y * y + 2.0 * z * z
    gradient = np.column_stack([4.0 * x * (x * x - 1.0), 4.0 * y, 4.0 * z])
    return (
        np.ascontiguousarray(energy, dtype=np.float64),
        np.ascontiguousarray(gradient, dtype=np.float64),
    )


def _band() -> np.ndarray:
    images = np.zeros((5, 3), dtype=np.float64)
    for i in range(5):
        t = i / 4.0
        images[i, 0] = -1.0 + 2.0 * t
        images[i, 1] = 0.2 * np.sin(np.pi * t)
    return np.ascontiguousarray(images)


def test_default_band_matches_explicit_rgmin() -> None:
    positions = _band()
    left = Band(positions, min_mode=False, climb=True, force_tol=1e-3, max_move=0.1)
    right = Band(
        positions,
        min_mode=False,
        climb=True,
        force_tol=1e-3,
        max_move=0.1,
        fire_variant="rgmin",
    )
    for _ in range(3):
        left.step(_well)
        right.step(_well)
    assert np.array_equal(left.positions(), right.positions())


def test_guenole_needs_fire_and_changes_the_band() -> None:
    positions = _band()
    with pytest.raises(ValueError, match="fire"):
        Band(positions, method="lbfgs", fire_variant="guenole2020")
    with pytest.raises(ValueError, match="rgmin or guenole2020"):
        Band(positions, fire_variant="fire2")
    default = Band(positions, min_mode=False, climb=True, force_tol=1e-3, max_move=0.1)
    published = Band(
        positions,
        min_mode=False,
        climb=True,
        force_tol=1e-3,
        max_move=0.1,
        method="fire",
        fire_variant="guenole2020",
    )
    for _ in range(6):
        default.step(_well)
        published.step(_well)
    assert not np.array_equal(default.positions(), published.positions())


def test_minmode_method_defaults_to_lbfgs_and_fire_accepts_guenole() -> None:
    x = np.array([0.7, 0.05, -0.04], dtype=np.float64)
    mode = np.array([0.3, 0.8, 0.2], dtype=np.float64)
    held = MinMode(x, mode)
    held.step(_well)
    with pytest.raises(ValueError, match="method='fire'"):
        MinMode(x, mode, fire_variant="guenole2020")
    with pytest.raises(ValueError, match="lbfgs or fire"):
        MinMode(x, mode, method="quickmin")
    fire = MinMode(x, mode, method="fire", fire_variant="rgmin")
    omitted = MinMode(x, mode, method="fire")
    published = MinMode(x, mode, method="fire", fire_variant="guenole2020")
    for _ in range(4):
        fire.step(_well)
        omitted.step(_well)
        published.step(_well)
    assert np.array_equal(fire.position(), omitted.position())
    assert not np.array_equal(fire.position(), published.position())
