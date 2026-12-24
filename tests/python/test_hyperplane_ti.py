"""Fixed-plane thermodynamic integration through the callback binding."""

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rgsaddle
from rgsaddle import THERMODYNAMIC_DERIVATIVE, hyperplane_thermodynamic_integration
from rgsaddle._core import hyperplane_thermodynamic_integration as core_ti
from rgsaddle._core import THERMODYNAMIC_DERIVATIVE as CORE_DERIVATIVE

STUB = Path(rgsaddle.__file__).resolve().parent / "_core.pyi"
DOC = (
    "Fixed-plane lambda TI through a Python sampler. "
    "The callback receives point, normal, lambda, thermal, seed, thermalize, "
    "stride and samples, and returns float64 C-contiguous "
    "V_full - V_harmonic observations. The integration runs in the rgflux library "
    "that RGFLUX_LIBRARY names, and RuntimeError says why when none can be loaded."
)

# RGSADDLE_REQUIRE_RGFLUX=1 runs these tests without the variable as well,
# so a job that has to have the library fails when it is missing.
needs_rgflux = pytest.mark.skipif(
    not os.environ.get("RGFLUX_LIBRARY") and os.environ.get("RGSADDLE_REQUIRE_RGFLUX") != "1",
    reason="RGFLUX_LIBRARY names no library",
)


def test_thermodynamic_derivative_name_is_stable() -> None:
    assert THERMODYNAMIC_DERIVATIVE == CORE_DERIVATIVE == "potential.full_minus_harmonic"


@needs_rgflux
def test_constant_derivative_integrates_exactly() -> None:
    value = 1.75

    def sampler(
        point: np.ndarray,
        normal: np.ndarray,
        coupling: float,
        thermal: float,
        seed: int,
        thermalize: int,
        stride: int,
        samples: int,
    ) -> np.ndarray:
        assert point.shape == normal.shape == (2,)
        assert 0.0 < coupling < 1.0
        assert thermal > 0.0 and seed >= 0
        assert thermalize >= 0 and stride > 0
        return np.full(samples, value, dtype=np.float64)

    free_energy, error, evaluations = hyperplane_thermodynamic_integration(
        sampler,
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        nodes=4,
        samples=100,
        blocks=4,
    )
    assert abs(free_energy - value) < 2.0e-14
    assert error == 0.0
    assert evaluations == 400


@needs_rgflux
def test_a_refused_setting_says_why() -> None:
    axis = np.array([1.0, 0.0])
    with pytest.raises(
        ValueError, match="^INVALID_PARAMETER: .*finite positive temperature"
    ):
        hyperplane_thermodynamic_integration(
            lambda *_: np.zeros(2000), 0.0 * axis, axis, thermal=-1.0
        )


def test_a_missing_rgflux_library_is_named() -> None:
    # A process of its own: a library that was loaded stays loaded.
    script = (
        "import numpy as np\n"
        "from rgsaddle import hyperplane_thermodynamic_integration\n"
        "axis = np.array([1.0, 0.0])\n"
        "try:\n"
        "    hyperplane_thermodynamic_integration(lambda *_: axis, 0.0 * axis, axis)\n"
        "except RuntimeError as error:\n"
        "    print(error)\n"
    )
    missing = "/nonexistent/librgflux.so"
    run = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "RGFLUX_LIBRARY": missing},
        check=True,
        capture_output=True,
        text=True,
    )
    assert run.stdout.startswith(
        f"no rgflux library: {missing} (named by RGFLUX_LIBRARY): "
    )


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_binding_docstring_names_the_sampler_contract() -> None:
    for fn in (core_ti, hyperplane_thermodynamic_integration):
        text = _flat(fn.__doc__ or "")
        assert text.startswith("hyperplane_thermodynamic_integration(")
        assert "Callable[..., numpy.typing.NDArray[numpy.float64]]" in text
        assert "point: numpy.typing.NDArray[numpy.float64]" in text
        assert "normal: numpy.typing.NDArray[numpy.float64]" in text
        assert _flat(DOC) in text


_TOP_LEVEL_DEF = re.compile(r"^(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_TOP_LEVEL_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=")


def _top_level_names(text: str) -> list[str]:
    names: list[str] = []
    for line in text.splitlines():
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        defined = _TOP_LEVEL_DEF.match(line)
        if defined:
            names.append(defined.group(1))
            continue
        assigned = _TOP_LEVEL_ASSIGN.match(line)
        if assigned:
            names.append(assigned.group(1))
    return names


def _duplicate_names(text: str) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for name in _top_level_names(text):
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    return duplicates


def test_checked_in_stub_matches_stubgen_contract() -> None:
    text = STUB.read_text(encoding="utf-8")
    start = text.index("def hyperplane_thermodynamic_integration")
    assert start < text.index("class StencilReport")
    window = text[start : text.index("\nclass ", start)]
    assert "Callable[..., numpy.typing.NDArray[numpy.float64]]" in window
    assert "point: numpy.typing.NDArray[numpy.float64]" in window
    assert "normal: numpy.typing.NDArray[numpy.float64]" in window
    assert _flat(DOC) in _flat(window)
    assert "Fixed-plane lambda TI. sampler(" not in window
    assert _duplicate_names(text) == []


def test_duplicate_stub_symbols_are_rejected() -> None:
    repeated = (
        "def hyperplane_thermodynamic_integration():\n"
        "    pass\n"
        "\n"
        "def hyperplane_thermodynamic_integration():\n"
        "    pass\n"
    )
    assert _duplicate_names(repeated) == ["hyperplane_thermodynamic_integration"]
    constants = (
        "THERMODYNAMIC_DERIVATIVE: str = 'a'\nTHERMODYNAMIC_DERIVATIVE: str = 'b'\n"
    )
    assert _duplicate_names(constants) == ["THERMODYNAMIC_DERIVATIVE"]
