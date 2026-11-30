#!/usr/bin/env python3
# Copyright (c) rgsaddle developers
"""Write the release version into codemeta.json, .zenodo.json and Cargo.lock.

These carry no cogapp markers: CodeMeta's JSON-LD and Zenodo refuse
unknown keys, JSON has no comments, and cargo rewrites Cargo.lock. The
version comes from rgsaddle_version.py, as for the cogapp copies. Each
file changes on one line only, so its layout stays as it is. `--check`
fails when any file differs.
"""

import json
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgsaddle_version as v  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# The top-level "version" key, indented by two spaces on its own line.
JSON_VERSION = re.compile(r'^(  "version": )"[^"]*"', re.MULTILINE)
# The [[package]] entry of this crate: no source line, as a path package.
LOCK_VERSION = re.compile(r'(\[\[package\]\]\nname = "rgsaddle"\nversion = )"[^"]*"\n(?!source)')


def json_text(text: str, name: str) -> str:
    updated, count = JSON_VERSION.subn(rf'\1"{v.VERSION}"', text)
    if count != 1:
        raise ValueError(f"{name} has {count} top-level version lines, not one")
    if json.loads(updated)["version"] != v.VERSION:
        raise ValueError(f"{name} did not take the version")
    return updated


def lock_text(text: str, name: str) -> str:
    updated, count = LOCK_VERSION.subn(rf'\1"{v.VERSION}"\n', text)
    if count != 1:
        raise ValueError(f"{name} has {count} local rgsaddle packages, not one")
    local = [
        p for p in tomllib.loads(updated)["package"] if p["name"] == "rgsaddle" and "source" not in p
    ]
    if [p["version"] for p in local] != [v.VERSION]:
        raise ValueError(f"{name} did not take the version")
    return updated


FILES = {
    "codemeta.json": json_text,
    ".zenodo.json": json_text,
    "Cargo.lock": lock_text,
}


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: sync_versions.py [--check]", file=sys.stderr)
        return 2
    stale = []
    for name, render in FILES.items():
        path = ROOT / name
        current = path.read_text(encoding="utf-8")
        text = render(current, name)
        if current != text:
            if argv:
                stale.append(name)
            else:
                path.write_text(text, encoding="utf-8")
                print(f"wrote {name}")
    if stale:
        print(f"the version differs from Cargo.toml ({v.VERSION}) in " + ", ".join(stale), file=sys.stderr)
        return 1
    if argv:
        print(f"codemeta.json, .zenodo.json and Cargo.lock carry {v.VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
