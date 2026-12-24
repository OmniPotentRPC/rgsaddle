# /// script
# # tblite 0.8.0 has wheels up to Python 3.14. A newer interpreter would build
# # its Fortran sources.
# requires-python = ">=3.10,<3.15"
# dependencies = [
#   "ase==3.29.0",
#   "numpy>=1.24",
#   "tblite==0.8.0",
# ]
# ///
# MIT License
# Copyright 2026 Rohit Goswami
"""Descriptor band and climbing-image band on two reactions of the Baker set.

The surface is GFN2-xTB through tblite. The endpoints are relaxed on it. Both
bands start from the same path of the image dependent pair potential and stop at
the same force tolerance. A dimer search then starts at the climbing image of
each band. The Hessian of its last point counts the directions of negative
curvature, without the translations and rotations of the molecule.

The script prints one row of the table in docs/orgmode/howto/descriptor-band.org
for each band. Run it from the repository root:

    uv run --script --with-editable . bench/descriptor-band/baker_gfn2.py
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase.io import read
from ase.optimize import BFGS
from tblite.ase import TBLite

import rgsaddle

GEOMETRIES = Path(__file__).resolve().parents[2] / "tests/python/fixtures/baker"
CASES = ("23_hcn_h2", "17_claisen")
IMAGES = (7, 15)
ENDPOINT_FMAX = 0.01
BAND_FORCE_TOL = 0.05
BAND_STEPS = 500
SADDLE_FORCE_TOL = 0.01
SADDLE_STEPS = 1000
DIFFERENCE = 1e-3
# With the default mixing the self-consistent field does not converge on some
# images of the plain band with 15 images of the Claisen rearrangement.
CALCULATOR = {
    "method": "GFN2-xTB",
    "mixer_damping": 0.1,
    "max_iterations": 2000,
    "verbosity": 0,
}
HEADER = (
    "| reaction | band | images | band rows | climbing image | dimer rows"
    " | saddle | negative | lowest |"
)


class Surface:
    """GFN2-xTB energies and gradients of whole bands, with a count of rows."""

    def __init__(self, atoms):
        self.atoms = atoms.copy()
        self.atoms.calc = TBLite(**CALCULATOR)
        self.rows = 0

    def __call__(self, positions):
        energies = np.empty(len(positions))
        gradients = np.empty(np.shape(positions))
        for row, x in enumerate(positions):
            self.atoms.set_positions(np.reshape(x, (-1, 3)))
            energies[row] = self.atoms.get_potential_energy()
            gradients[row] = -self.atoms.get_forces().reshape(-1)
        self.rows += len(positions)
        return energies, gradients

    def take_rows(self):
        """Return the count and start it again."""
        rows, self.rows = self.rows, 0
        return rows


def relaxed(atoms):
    """Positions and energy of the minimum below an endpoint."""
    atoms.calc = TBLite(**CALCULATOR)
    if not BFGS(atoms, logfile=None).run(fmax=ENDPOINT_FMAX, steps=500):
        raise RuntimeError("an endpoint did not relax")
    return atoms.get_positions().reshape(-1), atoms.get_potential_energy()


def internal_eigenvalues(surface, x):
    """Hessian eigenvalues without the six rigid motions, lowest first."""
    hessian = np.empty((x.size, x.size))
    for column, step in enumerate(DIFFERENCE * np.eye(x.size)):
        _, gradients = surface(np.array([x + step, x - step]))
        hessian[:, column] = (gradients[0] - gradients[1]) / (2.0 * DIFFERENCE)
    centred = x.reshape(-1, 3) - x.reshape(-1, 3).mean(axis=0)
    axes = np.eye(3)
    rigid = [np.broadcast_to(axis, centred.shape).reshape(-1) for axis in axes]
    rigid += [np.cross(axis, centred).reshape(-1) for axis in axes]
    basis, _ = np.linalg.qr(np.array(rigid).T, mode="complete")
    internal = basis[:, 6:]
    return np.linalg.eigvalsh(internal.T @ (0.5 * (hessian + hessian.T)) @ internal)


def saddle_from(surface, positions, climber):
    """Dimer search from the climbing image along the chord of its neighbours."""
    chord = positions[climber + 1] - positions[climber - 1]
    search = rgsaddle._core.MinMode(
        np.ascontiguousarray(positions[climber]),
        chord / np.linalg.norm(chord),
        force_tol=SADDLE_FORCE_TOL,
    )
    for _ in range(SADDLE_STEPS):
        if search.step(surface).status == 1:
            return search.position()
    raise RuntimeError("the dimer search did not converge")


def compare(name):
    """Print one table row for each band of a reaction."""
    first, last = read(GEOMETRIES / f"{name}.xyz", index=":")
    surface = Surface(first)
    reactant, e_reactant = relaxed(first)
    product, e_product = relaxed(last)
    print(
        f"{name}: energies from the reactant, product {e_product - e_reactant:.3f} eV"
    )
    print(HEADER)
    for n_images in IMAGES:
        path = rgsaddle.idpp_path(reactant, product, n_images)
        bands = {
            "descriptor": rgsaddle.DescriptorBand(
                path,
                descriptor="morse_pair",
                force_tol=BAND_FORCE_TOL,
                atomic_numbers=first.get_atomic_numbers().tolist(),
            ),
            "climbing image": rgsaddle.Band(path, force_tol=BAND_FORCE_TOL),
        }
        for label, band in bands.items():
            surface.take_rows()
            report = band.run(surface, max_steps=BAND_STEPS)
            band_rows = surface.take_rows()
            positions = band.positions()
            top = report.ci_index
            climber = surface(positions[top][None])[0][0] - e_reactant
            surface.take_rows()
            saddle = saddle_from(surface, positions, top)
            dimer_rows = surface.take_rows()
            barrier = surface(saddle[None])[0][0] - e_reactant
            values = internal_eigenvalues(surface, saddle)
            stopped = "" if report.status == 1 else ", stopped"
            print(
                f"| {name} | {label} | {n_images} | {band_rows}{stopped} |"
                f" {climber:.3f} | {dimer_rows} | {barrier:.3f} |"
                f" {np.sum(values < 0.0)} | {values[0]:.2f} |",
                flush=True,
            )


def main():
    """Run every case."""
    names = ("tblite", "ase", "numpy", "rgsaddle")
    print(", ".join(f"{name} {version(name)}" for name in names))
    for name in CASES:
        compare(name)


if __name__ == "__main__":
    main()
