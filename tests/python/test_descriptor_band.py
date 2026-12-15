# MIT License
# Copyright 2026 Rohit Goswami
"""Tests for the Riemannian descriptor-space NEB Python bindings."""

from __future__ import annotations

import numpy as np
import pytest

import rgsaddle


def _hcn_surface(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 3-atom HCN-like isomerization surface with barrier E = 1.5 at x = 0.58."""
    rows = positions.shape[0]
    energies = np.zeros(rows, dtype=np.float64)
    gradients = np.zeros_like(positions, dtype=np.float64)
    c_eq = np.array([0.0, 0.0, 0.0])
    n_eq = np.array([1.16, 0.0, 0.0])
    mid = np.array([0.58, 0.0, 0.0])
    r0 = 1.65

    for i in range(rows):
        row = positions[i]
        dc = row[3:6] - c_eq
        dn = row[6:9] - n_eq
        e = 20.0 * float(np.dot(dc, dc) + np.dot(dn, dn))
        gradients[i, 3:6] = 40.0 * dc
        gradients[i, 6:9] = 40.0 * dn

        hx, hy, hz = row[0] - mid[0], row[1] - mid[1], row[2] - mid[2]
        r = float(np.sqrt(hx * hx + hy * hy + 1e-12))
        dr = r - r0
        exp_term = float(np.exp(-2.0 * hx * hx))
        e += 8.0 * dr * dr + 1.5 * exp_term + 10.0 * hz * hz
        de_dr = 16.0 * dr
        gradients[i, 0] = de_dr * (hx / r) + 1.5 * (-4.0 * hx) * exp_term
        gradients[i, 1] = de_dr * (hy / r)
        gradients[i, 2] = 20.0 * hz
        energies[i] = e
    return energies, gradients


def _hcn_initial_band(n_images: int = 7) -> np.ndarray:
    init = np.zeros((n_images, 9), dtype=np.float64)
    for i in range(n_images):
        theta = np.pi * (1.0 - i / (n_images - 1))
        init[i, 0] = 0.58 + 1.65 * np.cos(theta)
        init[i, 1] = 1.65 * np.sin(theta) + 0.25 * (np.sin(theta) ** 2)
        init[i, 6] = 1.16
    return np.ascontiguousarray(init, dtype=np.float64)


@pytest.mark.parametrize("descriptor", ["soap", "ace", "morse_pair"])
def test_descriptor_band_converges_hcn_saddle(descriptor: str) -> None:
    init = _hcn_initial_band(7)
    band = rgsaddle.DescriptorBand(
        init,
        descriptor=descriptor,
        cutoff=5.0,
        max_radial=3,
        max_angular=2,
        gaussian_width=0.35,
        damping=1e-3,
        climb=True,
        ci_trigger_force=1.0,
        force_tol=5e-3,
        max_move=0.08,
        remove_translation=False,
        atomic_numbers=[1, 6, 7],
    )
    report = band.run(_hcn_surface, max_steps=400)
    assert report.status == 1, f"{descriptor} failed to converge: max_force={report.max_force}"
    energies = band.energies()
    assert energies.shape == (7,)
    assert abs(float(np.max(energies)) - 1.5) < 2e-2
    pos = band.positions()
    assert pos.shape == (7, 9)


def test_ase_descriptor_neb_wrapper(tmp_path) -> None:
    ase = pytest.importorskip("ase")
    from ase.calculators.lj import LennardJones
    from rgsaddle.ase import DescriptorNEB

    # 7-atom LJ cluster: atom 6 hops over the outer rim (non-colliding arc)
    ring = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.12, 0.0, 0.0],
            [-1.12, 0.0, 0.0],
            [0.56, 0.97, 0.0],
            [-0.56, 0.97, 0.0],
            [0.56, -0.97, 0.0],
        ],
        dtype=np.float64,
    )
    images = []
    for theta in np.linspace(0.0, np.pi, 5):
        pos = np.vstack(
            [
                ring,
                [[1.2 * np.sin(theta), 0.0, 1.05 * np.cos(theta)]],
            ]
        )
        atoms = ase.Atoms("Ar7", positions=pos)
        atoms.calc = LennardJones(sigma=1.0, epsilon=1.0, rc=5.0)
        images.append(atoms)

    neb = DescriptorNEB(
        images,
        descriptor="morse_pair",
        climb=True,
        ci_trigger_force=1.0,
        max_move=0.05,
        allow_shared_calculator=False,
    )
    neb.run(fmax=5e-2, steps=15)
    assert neb.energies is not None
    assert neb.energies.shape == (5,)
    assert np.all(np.isfinite(neb.energies))

    # Exercise ASE <-> readcon and ASE <-> chemfiles convenience hooks
    if pytest.importorskip("readcon", reason="readcon optional"):
        con_out = neb.write_readcon(tmp_path / "lj7.con")
        neb2 = DescriptorNEB.from_readcon(
            con_out,
            calculator=lambda: LennardJones(sigma=1.0, epsilon=1.0, rc=5.0),
            descriptor="soap",
            max_radial=3,
            max_angular=2,
        )
        assert len(neb2.images) == 5

    if pytest.importorskip("chemfiles", reason="chemfiles optional"):
        xyz_out = neb.write_chemfiles(tmp_path / "lj7.xyz")
        neb3 = DescriptorNEB.from_chemfiles(
            xyz_out,
            calculator=lambda: LennardJones(sigma=1.0, epsilon=1.0, rc=5.0),
            descriptor="morse_pair",
        )
        assert len(neb3.images) == 5


def test_readcon_adapter_roundtrip(tmp_path) -> None:
    pytest.importorskip("readcon")
    from rgsaddle.adapters import BandFrames, from_readcon

    init = _hcn_initial_band(5)
    energies = np.array([0.0, 0.4, 1.5, 0.5, 0.1], dtype=np.float64)
    fixed = np.array([0, 1, 0], dtype=np.uint8)
    cell = np.diag([12.0, 12.0, 12.0])
    frames = BandFrames(
        positions=init,
        symbols=["H", "C", "N"],
        atomic_numbers=[1, 6, 7],
        masses=np.array([1.008, 12.011, 14.007], dtype=np.float64),
        cell=cell,
        fixed=fixed,
        energies=energies,
    )
    con_path = tmp_path / "hcn_band.con"
    frames.to_readcon(con_path)
    loaded = from_readcon(con_path)
    assert loaded.n_images == 5
    assert loaded.symbols == ["H", "C", "N"]
    assert loaded.fixed is not None
    np.testing.assert_array_equal(loaded.fixed, fixed)
    assert loaded.cell is not None
    np.testing.assert_allclose(loaded.cell, cell, atol=1e-9)
    assert loaded.energies is not None
    np.testing.assert_allclose(loaded.energies, energies, atol=1e-9)
    np.testing.assert_allclose(loaded.positions, init, atol=1e-9)
    band = loaded.to_descriptor_band(descriptor="soap", max_radial=3, max_angular=2, remove_translation=False)
    rep = band.run(_hcn_surface, max_steps=10)
    assert np.isfinite(rep.max_force)


def test_chemfiles_adapter_roundtrip(tmp_path) -> None:
    pytest.importorskip("chemfiles")
    from rgsaddle.adapters import BandFrames, from_chemfiles

    init = _hcn_initial_band(5)
    frames = BandFrames(
        positions=init,
        symbols=["H", "C", "N"],
        atomic_numbers=[1, 6, 7],
        masses=np.array([1.008, 12.011, 14.007], dtype=np.float64),
    )
    xyz_path = tmp_path / "hcn_band.xyz"
    frames.to_chemfiles(xyz_path)
    loaded = from_chemfiles(xyz_path)
    assert loaded.n_images == 5
    assert loaded.symbols == ["H", "C", "N"]
    np.testing.assert_allclose(loaded.positions, init, atol=1e-5)
    band = loaded.to_descriptor_band(descriptor="morse_pair", remove_translation=False)
    rep = band.run(_hcn_surface, max_steps=10)
    assert np.isfinite(rep.max_force)

