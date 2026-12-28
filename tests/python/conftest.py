"""Keep pytest's faulthandler dump out of ThreadSanitizer runs."""

from __future__ import annotations

import faulthandler
import os

import pytest


def under_thread_sanitizer() -> bool:
    """Return whether this process was started under ThreadSanitizer."""
    if os.environ.get("TSAN_OPTIONS"):
        return True
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            return any("libtsan" in line or "libclang_rt.tsan" in line for line in maps)
    except OSError:
        return False


def pytest_configure(config: pytest.Config) -> None:
    # The five-minute dump walks the interpreter's thread list while other
    # threads add thread states. ThreadSanitizer reports that walk as a race.
    if not under_thread_sanitizer():
        return
    plugin = config.pluginmanager.get_plugin("faulthandler")
    if plugin is not None:
        config.pluginmanager.unregister(plugin)
    faulthandler.disable()
