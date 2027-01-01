"""Enum names and values match the previous module."""

from __future__ import annotations

import enum
import subprocess
import sys
from importlib.metadata import version

import rgsaddle
from rgsaddle import _core
from rgsaddle import (
    CellChart,
    EigenDevice,
    ExpandKind,
    ForceGate,
    HessUpdate,
    IrcKind,
    MinModeKind,
    RestrictedKind,
    SearchEnd,
)

# member name -> discriminant, in declaration order.
TABLE: dict[type[enum.IntEnum], list[tuple[str, int]]] = {
    ForceGate: [
        ("L2_NORM", 0),
        ("LINF_NORM", 1),
        ("MAX_FORCE_ON_ATOM", 2),
        ("MASS_WEIGHTED_L2", 3),
    ],
    HessUpdate: [("BFGS", 0), ("TS_BFGS", 1)],
    IrcKind: [("GS2", 0), ("MOROKUMA", 1), ("SELLA_SPHERE", 2)],
    MinModeKind: [("DIMER", 0), ("LANCZOS", 1)],
    EigenDevice: [("HOST", 0), ("DLPK", 1)],
    ExpandKind: [
        ("LANCZOS", 0),
        ("GD", 1),
        ("JD0", 2),
        ("JD0_ALT", 3),
        ("MJD0", 4),
        ("MJD0_ALT", 5),
    ],
    CellChart: [("ENTRIES", 0), ("LOG_DEFORM", 1)],
    RestrictedKind: [
        ("TRUST_REGION", 0),
        ("MAX_INTERNAL_STEP", 1),
        ("RESTRICTED_ATOMIC_STEP", 2),
    ],
    SearchEnd: [
        ("SEARCHING", 0),
        ("SADDLE", 1),
        ("NO_SADDLE", 2),
        ("UNSETTLED", 3),
        ("UNFINISHED", 4),
        ("UNCHECKED", 5),
    ],
}


def test_version() -> None:
    installed = version("rgsaddle")
    assert rgsaddle.__version__ == installed
    assert _core.version() == installed
    assert _core.__version__ == installed


def test_header_constants_match_the_int_enums() -> None:
    assert int(ForceGate.L2_NORM) == _core.RGSADDLE_FORCE_L2
    assert int(ForceGate.LINF_NORM) == _core.RGSADDLE_FORCE_LINF
    assert int(ForceGate.MAX_FORCE_ON_ATOM) == _core.RGSADDLE_FORCE_MAX_ATOM
    assert int(ForceGate.MASS_WEIGHTED_L2) == _core.RGSADDLE_FORCE_MW_L2
    assert int(MinModeKind.DIMER) == _core.RGSADDLE_MINMODE_DIMER
    assert int(MinModeKind.LANCZOS) == _core.RGSADDLE_MINMODE_LANCZOS
    assert int(IrcKind.GS2) == _core.RGSADDLE_IRC_GS2
    assert int(IrcKind.MOROKUMA) == _core.RGSADDLE_IRC_MOROKUMA
    assert int(IrcKind.SELLA_SPHERE) == _core.RGSADDLE_IRC_SELLA_SPHERE
    for end in SearchEnd:
        assert int(end) == getattr(_core, f"RGSADDLE_SEARCH_END_{end.name}")


def test_names_and_values() -> None:
    for cls, members in TABLE.items():
        assert issubclass(cls, enum.IntEnum)
        assert [(item.name, int(item)) for item in cls] == members
        for name, value in members:
            assert getattr(cls, name) == value
            assert cls(value) is getattr(cls, name)


def test_unknown_ordinal_is_refused() -> None:
    for cls in TABLE:
        try:
            cls(99)
        except ValueError:
            continue
        raise AssertionError(f"{cls.__name__}(99) must raise")


def test_import_does_not_pull_ase() -> None:
    script = "import sys\nimport rgsaddle\nraise SystemExit(0 if 'ase' not in sys.modules else 1)\n"
    run = subprocess.run([sys.executable, "-c", script], check=False)
    assert run.returncode == 0
