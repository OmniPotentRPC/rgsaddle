# MIT License
# Copyright 2026 Rohit Goswami
"""Adapters connecting ASE, ``readcon``, and ``chemfiles`` trajectories to ``rgsaddle``.

All three backends are imported lazily on first use so ``import rgsaddle`` stays
NumPy-only. Every adapter converts to and from :class:`BandFrames`, which can
instantiate :class:`rgsaddle.DescriptorBand` or :class:`rgsaddle.Band` directly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rgsaddle._core import Band, DescriptorBand

Float64 = NDArray[np.float64]
Uint8 = NDArray[np.uint8]

_SYMBOL_TO_Z: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
    "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Fe": 26, "Co": 27,
    "Ni": 28, "Cu": 29, "Zn": 30, "Pd": 46, "Ag": 47, "Pt": 78, "Au": 79,
}
_MASS_TABLE: tuple[tuple[str, int, float], ...] = (
    ("H", 1, 1.008), ("He", 2, 4.0026), ("Li", 3, 6.94), ("Be", 4, 9.0122),
    ("B", 5, 10.81), ("C", 6, 12.011), ("N", 7, 14.007), ("O", 8, 15.999),
    ("F", 9, 18.998), ("Ne", 10, 20.180), ("Na", 11, 22.990), ("Mg", 12, 24.305),
    ("Al", 13, 26.982), ("Si", 14, 28.085), ("P", 15, 30.974), ("S", 16, 32.06),
    ("Cl", 17, 35.45), ("Ar", 18, 39.948), ("K", 19, 39.098), ("Ca", 20, 40.078),
    ("Fe", 26, 55.845), ("Co", 27, 58.933), ("Ni", 28, 58.693), ("Cu", 29, 63.546),
    ("Zn", 30, 65.38), ("Pd", 46, 106.42), ("Ag", 47, 107.868), ("Pt", 78, 195.084),
    ("Au", 79, 196.967),
)
_SYMBOL_TO_MASS: dict[str, float] = {sym: mass for sym, _, mass in _MASS_TABLE}


def _symbol_to_z(symbol: str) -> int:
    sym = symbol.strip()
    if sym in _SYMBOL_TO_Z:
        return _SYMBOL_TO_Z[sym]
    try:
        from ase.data import atomic_numbers as ase_z
        return int(ase_z[sym])
    except Exception as exc:
        raise ValueError(f"unknown chemical symbol {symbol!r}") from exc


def _symbol_to_mass(symbol: str) -> float:
    sym = symbol.strip()
    if sym in _SYMBOL_TO_MASS:
        return _SYMBOL_TO_MASS[sym]
    try:
        from ase.data import atomic_masses, atomic_numbers as ase_z
        mass = float(atomic_masses[ase_z[sym]])
    except Exception as exc:
        raise ValueError(f"unknown chemical symbol {symbol!r}") from exc
    if not (np.isfinite(mass) and mass > 0.0):
        raise ValueError(f"non-positive mass for chemical symbol {symbol!r}")
    return mass


@dataclass
class BandFrames:
    """Backend-neutral representation of a multi-image reaction band."""

    positions: Float64
    symbols: list[str]
    atomic_numbers: list[int]
    masses: Float64
    cell: Float64 | None = None
    fixed: Uint8 | None = None
    energies: Float64 | None = None

    @property
    def n_images(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    def to_descriptor_band(self, **kwargs: Any) -> DescriptorBand:
        """Instantiate :class:`rgsaddle.DescriptorBand` directly from these frames."""
        return DescriptorBand(
            np.ascontiguousarray(self.positions, dtype=np.float64),
            atomic_numbers=self.atomic_numbers,
            cell=None if self.cell is None else np.ascontiguousarray(self.cell, dtype=np.float64),
            fixed=None if self.fixed is None else np.ascontiguousarray(self.fixed, dtype=np.uint8),
            **kwargs,
        )

    def to_band(self, **kwargs: Any) -> Band:
        """Instantiate Cartesian :class:`rgsaddle.Band` directly from these frames."""
        return Band(
            np.ascontiguousarray(self.positions, dtype=np.float64),
            cell=None if self.cell is None else np.ascontiguousarray(self.cell, dtype=np.float64),
            fixed=None if self.fixed is None else np.ascontiguousarray(self.fixed, dtype=np.uint8),
            **kwargs,
        )

    def to_ase(self, calculator: Any = None) -> list[Any]:
        """Convert frames into ``list[ase.Atoms]``, optionally attaching ``calculator``."""
        from ase import Atoms
        from ase.constraints import FixAtoms

        images: list[Any] = []
        pbc = self.cell is not None and bool(np.any(np.abs(self.cell) > 0.0))
        fixed_idx = (
            [int(i) for i, flag in enumerate(self.fixed.tolist()) if flag]
            if self.fixed is not None
            else []
        )
        for i in range(self.n_images):
            coords = self.positions[i].reshape(self.n_atoms, 3)
            atoms = Atoms(
                symbols=self.symbols,
                positions=coords,
                cell=self.cell if pbc else None,
                pbc=pbc,
            )
            if fixed_idx:
                atoms.set_constraint(FixAtoms(indices=fixed_idx))  # type: ignore[no-untyped-call]
            if calculator is not None:
                if callable(calculator) and not hasattr(calculator, "get_potential_energy"):
                    atoms.calc = calculator()
                elif self.n_images <= 1:
                    atoms.calc = calculator
                else:
                    try:
                        atoms.calc = copy.deepcopy(calculator)
                    except Exception as exc:
                        raise ValueError(
                            "calculator instance cannot be copied; pass a class or a "
                            "zero-argument factory so each image gets its own ASE calculator"
                        ) from exc
            images.append(atoms)
        return images

    def to_readcon(self, path: str | Path) -> Path:
        """Write frames as a multi-frame eOn/readcon ``.con`` trajectory."""
        out = Path(path)
        try:
            import readcon  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "readcon is required for BandFrames.to_readcon (pip install readcon)"
            ) from exc

        frames = []
        cell_mat = (
            np.zeros((3, 3), dtype=np.float64)
            if self.cell is None
            else np.asarray(self.cell, dtype=np.float64).reshape(3, 3)
        )
        lengths = np.linalg.norm(cell_mat, axis=1)
        if bool(np.all(lengths > 0.0)):
            a_v, b_v, c_v = cell_mat[0], cell_mat[1], cell_mat[2]
            cos_a = float(np.clip(np.dot(b_v, c_v) / (lengths[1] * lengths[2]), -1.0, 1.0))
            cos_b = float(np.clip(np.dot(a_v, c_v) / (lengths[0] * lengths[2]), -1.0, 1.0))
            cos_g = float(np.clip(np.dot(a_v, b_v) / (lengths[0] * lengths[1]), -1.0, 1.0))
            angles = np.degrees(np.arccos([cos_a, cos_b, cos_g]))
        else:
            angles = np.array([90.0, 90.0, 90.0], dtype=np.float64)
        fixed_bool = (
            [bool(v) for v in self.fixed.tolist()]
            if self.fixed is not None
            else [False] * self.n_atoms
        )
        for i in range(self.n_images):
            coords = self.positions[i].reshape(self.n_atoms, 3)
            atoms = [
                readcon.Atom(
                    self.symbols[a],
                    float(coords[a, 0]),
                    float(coords[a, 1]),
                    float(coords[a, 2]),
                    fixed=(fixed_bool[a], fixed_bool[a], fixed_bool[a]),
                    atom_id=a,
                    mass=float(self.masses[a]),
                )
                for a in range(self.n_atoms)
            ]
            frame = readcon.ConFrame(
                lengths.tolist(),
                angles.tolist(),
                atoms,
            )
            if self.energies is not None and i < len(self.energies):
                frame.set_energy(float(self.energies[i]))
            frames.append(frame)
        readcon.write_con(str(out), frames)
        return out

    def to_chemfiles(self, path: str | Path) -> Path:
        """Write frames through ``chemfiles.Trajectory`` (XYZ, EXTXYZ, PDB, CIF, CON, ...)."""
        out = Path(path)
        try:
            import chemfiles  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "chemfiles is required for BandFrames.to_chemfiles (pip install chemfiles)"
            ) from exc

        with chemfiles.Trajectory(str(out), "w") as traj:
            for i in range(self.n_images):
                frame = chemfiles.Frame()
                if self.cell is not None and bool(np.any(np.abs(self.cell) > 0.0)):
                    frame.cell = chemfiles.UnitCell(np.asarray(self.cell, dtype=np.float64))
                coords = self.positions[i].reshape(self.n_atoms, 3)
                for a in range(self.n_atoms):
                    atom = chemfiles.Atom(self.symbols[a])
                    atom.mass = float(self.masses[a])
                    frame.add_atom(atom, coords[a].tolist())
                if self.energies is not None and i < len(self.energies):
                    frame["energy"] = float(self.energies[i])
                traj.write(frame)
        return out


def from_ase(images: list[Any]) -> BandFrames:
    """Convert ``list[ase.Atoms]`` into :class:`BandFrames`."""
    if not images:
        raise ValueError("images must be non-empty")
    first = images[0]
    natoms = len(first)
    symbols = list(first.get_chemical_symbols())
    z = [int(n) for n in first.get_atomic_numbers()]
    masses = np.asarray(first.get_masses(), dtype=np.float64)
    pos = np.ascontiguousarray(
        np.stack([np.asarray(im.get_positions(), dtype=np.float64).reshape(-1) for im in images]),
        dtype=np.float64,
    )
    cell_raw = np.asarray(first.cell.array, dtype=np.float64)
    pbc = np.asarray(first.get_pbc(), dtype=bool)
    cell = np.ascontiguousarray(cell_raw, dtype=np.float64) if bool(np.any(pbc)) else None

    fixed_mask = np.zeros(natoms, dtype=np.uint8)
    for c in getattr(first, "constraints", ()):
        indices = getattr(c, "index", None)
        if indices is not None:
            for idx in indices:
                fixed_mask[int(idx)] = 1
    fixed = fixed_mask if bool(np.any(fixed_mask)) else None
    return BandFrames(
        positions=pos,
        symbols=symbols,
        atomic_numbers=z,
        masses=masses,
        cell=cell,
        fixed=fixed,
    )


def from_readcon(path: str | Path) -> BandFrames:
    """Read a single- or multi-frame ``.con`` trajectory via ``readcon``."""
    try:
        import readcon  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "readcon is required for from_readcon (pip install readcon)"
        ) from exc

    frames = list(readcon.read_con(str(path)))
    if not frames:
        raise ValueError(f"no frames found in {path}")
    first = frames[0]
    atoms0 = sorted(first.atoms, key=lambda a: a.atom_id)
    symbols = [str(a.symbol) for a in atoms0]
    z = [_symbol_to_z(s) for s in symbols]
    masses = np.array(
        [float(a.mass) if getattr(a, "mass", None) else _symbol_to_mass(a.symbol) for a in atoms0],
        dtype=np.float64,
    )
    fixed_arr = np.array(
        [
            1
            if (
                bool(getattr(a, "is_fixed", False))
                or (
                    isinstance(getattr(a, "fixed", None), (list, tuple))
                    and any(bool(v) for v in a.fixed)
                )
            )
            else 0
            for a in atoms0
        ],
        dtype=np.uint8,
    )
    fixed = fixed_arr if bool(np.any(fixed_arr)) else None

    cell: Float64 | None = None
    if hasattr(first, "cell_matrix"):
        raw_mat = first.cell_matrix() if callable(first.cell_matrix) else first.cell_matrix
        mat = np.asarray(raw_mat, dtype=np.float64).reshape(3, 3)
        if bool(np.any(np.abs(mat) > 0.0)):
            cell = np.ascontiguousarray(mat, dtype=np.float64)
    if cell is None:
        cell_lengths = np.asarray(first.cell, dtype=np.float64)
        if cell_lengths.shape == (3,) and bool(np.any(cell_lengths > 0.0)):
            cell = np.ascontiguousarray(np.diag(cell_lengths), dtype=np.float64)

    rows = []
    energies_list: list[float] = []
    has_all_energies = True
    for frame in frames:
        ordered = sorted(frame.atoms, key=lambda a: a.atom_id)
        rows.append(
            np.array([[float(a.x), float(a.y), float(a.z)] for a in ordered], dtype=np.float64).reshape(-1)
        )
        e_val = getattr(frame, "energy", None)
        if e_val is None:
            has_all_energies = False
        else:
            energies_list.append(float(e_val))
    return BandFrames(
        positions=np.ascontiguousarray(np.stack(rows), dtype=np.float64),
        symbols=symbols,
        atomic_numbers=z,
        masses=masses,
        cell=cell,
        fixed=fixed,
        energies=np.asarray(energies_list, dtype=np.float64) if has_all_energies else None,
    )


def from_chemfiles(path: str | Path) -> BandFrames:
    """Read any multi-frame trajectory supported by ``chemfiles``."""
    try:
        import chemfiles  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "chemfiles is required for from_chemfiles (pip install chemfiles)"
        ) from exc

    rows: list[Float64] = []
    symbols: list[str] = []
    masses_list: list[float] = []
    energies_list: list[float] = []
    has_all_energies = True
    cell: Float64 | None = None
    with chemfiles.Trajectory(str(path), "r") as traj:
        for idx in range(int(traj.nsteps)):
            frame = traj.read_step(idx)
            if idx == 0:
                symbols = [str(atom.type or atom.name) for atom in frame.atoms]
                masses_list = [
                    float(atom.mass) if atom.mass and atom.mass > 0.0 else _symbol_to_mass(sym)
                    for atom, sym in zip(frame.atoms, symbols)
                ]
                mat = np.array(frame.cell.matrix, dtype=np.float64, copy=True)
                if bool(np.any(np.abs(mat) > 0.0)):
                    cell = np.ascontiguousarray(mat, dtype=np.float64)
            rows.append(np.array(frame.positions, dtype=np.float64, copy=True).reshape(-1))
            if "energy" in frame.list_properties():
                energies_list.append(float(frame["energy"]))
            else:
                has_all_energies = False

    if not rows:
        raise ValueError(f"no frames found in {path}")
    z = [_symbol_to_z(s) for s in symbols]
    return BandFrames(
        positions=np.ascontiguousarray(np.stack(rows), dtype=np.float64),
        symbols=symbols,
        atomic_numbers=z,
        masses=np.asarray(masses_list, dtype=np.float64),
        cell=cell,
        fixed=None,
        energies=np.asarray(energies_list, dtype=np.float64) if has_all_energies else None,
    )
