# MIT License
# Copyright 2026 Rohit Goswami
"""Status codes and enum controls for the ASE image surface.

The extension module is ``rgsaddle._core``. Importing this package does
not import ASE. Use ``rgsaddle.ase`` for the image adapter.
"""

from __future__ import annotations

from enum import IntEnum

from rgsaddle._core import (
    Band as Band,
    ConnectReport as ConnectReport,
    CriticalPoint as CriticalPoint,
    DescriptorBand as DescriptorBand,
    GrowingString as GrowingString,
    Irc as Irc,
    IrcPath as IrcPath,
    IrcReport as IrcReport,
    Landscape as Landscape,
    LandscapeEdge as LandscapeEdge,
    PathwayMap as PathwayMap,
    NumericalError as NumericalError,
    SaddleIndex as SaddleIndex,
    SessionReport as SessionReport,
    Stencil as Stencil,
    StencilReport as StencilReport,
    VineyardReport as VineyardReport,
    atomic_mass as atomic_mass,
    connect as connect,
    THERMODYNAMIC_DERIVATIVE as THERMODYNAMIC_DERIVATIVE,
    hyperplane_thermodynamic_integration as hyperplane_thermodynamic_integration,
    idpp_path as idpp_path,
    last_error as last_error,
    raise_status as raise_status,
    reparametrize as reparametrize,
    spline_resample as spline_resample,
    saddle_index as saddle_index,
    version as _version,
    vineyard_prefactor_fd as vineyard_prefactor_fd,
)

from rgsaddle.adapters import (
    BandFrames as BandFrames,
    from_ase as from_ase,
    from_chemfiles as from_chemfiles,
    from_readcon as from_readcon,
)

__version__ = _version()

# Names and values match the previous module.


class ForceGate(IntEnum):
    """eOn / gpr force norm. The wire values are the discriminants."""

    L2_NORM = 0
    LINF_NORM = 1
    MAX_FORCE_ON_ATOM = 2
    MASS_WEIGHTED_L2 = 3


class HessUpdate(IntEnum):
    """Sella Hessian update."""

    BFGS = 0
    TS_BFGS = 1


class IrcKind(IntEnum):
    """Outer IRC increment."""

    GS2 = 0
    MOROKUMA = 1
    SELLA_SPHERE = 2


class MinModeKind(IntEnum):
    """Python lowest-mode estimators; index-k LOBPCG is C++/C/Rust-only."""

    DIMER = 0
    LANCZOS = 1


class EigenDevice(IntEnum):
    """Dense eigen device. DLPK is the vecops waist."""

    HOST = 0
    DLPK = 1


class ExpandKind(IntEnum):
    """Sella subspace expansion."""

    LANCZOS = 0
    GD = 1
    JD0 = 2
    JD0_ALT = 3
    MJD0 = 4
    MJD0_ALT = 5


class CellChart(IntEnum):
    """How the nine lattice numbers enter the packed PES."""

    ENTRIES = 0
    LOG_DEFORM = 1


class RestrictedKind(IntEnum):
    """Sella restricted step."""

    TRUST_REGION = 0
    MAX_INTERNAL_STEP = 1
    RESTRICTED_ATOMIC_STEP = 2


class SearchEnd(IntEnum):
    """What is known of the point where a saddle search stands.

    ``SADDLE`` stands for at least one negative curvature and not for
    exactly one. ``UNSETTLED`` means that the lowest curvature is no larger
    than its error, ``UNFINISHED`` that the calls of the check ran out, and
    ``UNCHECKED`` that the check is off.
    """

    SEARCHING = 0
    SADDLE = 1
    NO_SADDLE = 2
    UNSETTLED = 3
    UNFINISHED = 4
    UNCHECKED = 5


__all__ = [
    "Band",
    "BandFrames",
    "CellChart",
    "ConnectReport",
    "CriticalPoint",
    "DescriptorBand",
    "EigenDevice",
    "ExpandKind",
    "ForceGate",
    "GrowingString",
    "Landscape",
    "LandscapeEdge",
    "HessUpdate",
    "Irc",
    "IrcKind",
    "IrcPath",
    "IrcReport",
    "MinModeKind",
    "NumericalError",
    "PathwayMap",
    "RestrictedKind",
    "SaddleIndex",
    "SearchEnd",
    "SessionReport",
    "Stencil",
    "StencilReport",
    "THERMODYNAMIC_DERIVATIVE",
    "VineyardReport",
    "__version__",
    "atomic_mass",
    "connect",
    "from_ase",
    "from_chemfiles",
    "from_readcon",
    "hyperplane_thermodynamic_integration",
    "idpp_path",
    "last_error",
    "raise_status",
    "reparametrize",
    "saddle_index",
    "spline_resample",
    "vineyard_prefactor_fd",
]
