# Copyright (c) rgsaddle developers
"""The release version that cogapp copies into the metadata files.

`Cargo.toml` `[package] version` is the one source; the first pre-bump
hook (ci/version/set_cargo_version.py) writes it.
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
