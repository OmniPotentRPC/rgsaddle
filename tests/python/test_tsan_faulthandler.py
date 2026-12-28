"""ThreadSanitizer runs do not use pytest's faulthandler dump."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.thread_unsafe, pytest.mark.iterations(1)]

_HERE = Path(__file__).resolve().parent


def _plugin_state(tmp_path: Path, tsan: bool) -> str:
    probe = tmp_path / "test_probe.py"
    probe.write_text(
        "def test_probe(pytestconfig):\n"
        "    plugin = pytestconfig.pluginmanager.get_plugin('faulthandler')\n"
        "    print('faulthandler', 'off' if plugin is None else 'on')\n",
        encoding="utf-8",
    )
    (tmp_path / "conftest.py").write_text(
        (_HERE / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    env = os.environ.copy()
    env.pop("TSAN_OPTIONS", None)
    if tsan:
        env["TSAN_OPTIONS"] = "halt_on_error=1"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", str(probe)],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    for line in done.stdout.splitlines():
        if line.startswith("faulthandler "):
            return line.split()[1]
    raise AssertionError(done.stdout + done.stderr)


def test_faulthandler_stays_on_without_thread_sanitizer(tmp_path: Path) -> None:
    maps = Path("/proc/self/maps")
    if maps.exists():
        text = maps.read_text(encoding="utf-8", errors="replace")
        if "libtsan" in text or "libclang_rt.tsan" in text:
            pytest.skip("this process is already under ThreadSanitizer")
    assert _plugin_state(tmp_path, tsan=False) == "on"


def test_faulthandler_is_off_under_thread_sanitizer(tmp_path: Path) -> None:
    assert _plugin_state(tmp_path, tsan=True) == "off"
