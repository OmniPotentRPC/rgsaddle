#!/usr/bin/env python3
"""Fail on a git dependency not pinned by full rev, or a second copy of our crates.

Cargo keys a git source by its reference, so ``tag = "v0.3.5"`` and
``rev = "<sha of v0.3.5>"`` are two packages, and so are a crates.io
release and the git commit it was cut from. A dependent that pins our
crates by rev then locks a second copy, and the types do not unify.

The checks cover every workspace member here and the dependent under
``ci/consumer``. Each git dependency names a 40-hex ``rev`` and no tag
or branch, asks for the exact version of the crate at that rev, and one
crate name has one git source. Every git source in a lockfile is that
rev. ``cargo tree -d`` over all features, targets and edge kinds lists
one copy of each crate in ``OWN`` and of each git crate, apart from the
older releases in ``BEHIND``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import parse_qsl

ROOT = Path(__file__).resolve().parents[1]
CONSUMER = ROOT / "ci" / "consumer"
OWN = frozenset(
    {
        "dlpk",
        "eindir-core",
        "linkcell",
        "minimage",
        "readcon-core",
        "readcon-db",
        "rgmin",
        "rgpot-core",
        "rgsaddle",
    }
)
# Older releases that may stand beside the current one. rgdesc-core 0.5.3
# needs linkcell 0.9 and minimage 0.3, and rgpot-core 5.0 needs linkcell 0.9.
# Both use them only inside, so no type of the older copy meets one of
# rgsaddle. readcon-core 0.27 needs dlpk 0.1. That copy has no C symbols,
# and rgsaddle hands no dlpk type to readcon-core. Two copies of the current release still fail. Remove an entry
# when neither crate needs it.
BEHIND = {"dlpk": "0.1.", "linkcell": "0.9.", "minimage": "0.3."}
SHA = re.compile(r"[0-9a-f]{40}")
LOCKED_GIT = re.compile(
    r"git\+(?P<url>[^?#]+)\?rev=(?P<rev>[0-9a-f]{40})#(?P<precise>[0-9a-f]{40})"
)
TREE_LINE = re.compile(r"(?P<name>\S+) v(?P<version>\S+)(?P<rest>.*)")
TREE_ARGS = [
    "tree",
    "-d",
    "--all-features",
    "--target",
    "all",
    "-e",
    "normal,build,dev",
]


def is_behind(name: str, version: str) -> bool:
    return name in BEHIND and version.startswith(BEHIND[name])


def cargo(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(["cargo", *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"cargo {' '.join(args)} failed in {cwd.relative_to(ROOT)}:\n{proc.stderr}"
        )
    return proc.stdout


def lock_packages(where: Path) -> list[dict]:
    with open(where / "Cargo.lock", "rb") as fh:
        return tomllib.load(fh).get("package", [])


def check_lock(where: Path, label: str) -> list[str]:
    errors = []
    by_name: dict[str, list[str]] = {}
    for pkg in lock_packages(where):
        name = pkg["name"]
        source = pkg.get("source", "")
        if name in OWN and not is_behind(name, pkg["version"]):
            by_name.setdefault(name, []).append(f"{pkg['version']} ({source or 'local'})")
        if not source.startswith("git+"):
            continue
        m = LOCKED_GIT.fullmatch(source)
        if m is None or m["rev"] != m["precise"]:
            errors.append(
                f"{label}/Cargo.lock: {name} {pkg['version']} is locked from "
                f"{source}, not a full rev"
            )
    for name, entries in sorted(by_name.items()):
        if len(entries) > 1:
            errors.append(
                f"{label}/Cargo.lock: locks more than one version of {name}: "
                + ", ".join(entries)
            )
    return errors


def check_manifests(where: Path, label: str) -> list[str]:
    """Git dependencies of every workspace member under ``where``."""
    errors = []
    meta = json.loads(cargo(["metadata", "--no-deps", "--format-version", "1"], where))
    locked = {
        (pkg["name"], pkg["source"].split("#", 1)[0]): pkg["version"]
        for pkg in lock_packages(where)
        if pkg.get("source", "").startswith("git+")
    }
    seen: dict[str, set[tuple[str, str]]] = {}
    for member in meta["packages"]:
        manifest = Path(member["manifest_path"]).relative_to(ROOT)
        for dep in member["dependencies"]:
            source = dep.get("source") or ""
            if not source.startswith("git+"):
                continue
            name = dep["name"]
            what = f"{manifest}: {name}"
            url, _, query = source.partition("?")
            reference = dict(parse_qsl(query))
            if set(reference) != {"rev"} or not SHA.fullmatch(reference["rev"]):
                shown = query or "the default branch"
                errors.append(f"{what} follows {shown}; pin rev to a full 40-hex commit")
            req = dep["req"]
            version = locked.get((name, source))
            if version is None:
                errors.append(f"{what} from {source} is not in {label}/Cargo.lock")
            elif req != f"={version}":
                errors.append(
                    f"{what} asks for {req!r}, but the crate at that rev is {version}; "
                    f"use '={version}'"
                )
            seen.setdefault(name, set()).add((url, reference.get("rev", "")))
    for name, sources in sorted(seen.items()):
        if len(sources) > 1:
            listed = ", ".join(f"{url}@{rev or '?'}" for url, rev in sorted(sources))
            errors.append(f"{label}: {name} is taken from more than one git source: {listed}")
    return errors


def tree_copies(where: Path, extra: list[str]) -> dict[str, set[tuple[str, str]]]:
    out = cargo([*TREE_ARGS, *extra, "--depth", "0", "--prefix", "none", "--format", "{p}"], where)
    copies: dict[str, set[tuple[str, str]]] = {}
    for line in out.splitlines():
        m = TREE_LINE.fullmatch(line.strip())
        if m is None or is_behind(m["name"], m["version"]):
            continue
        rest = m["rest"].replace("(*)", "").replace("(proc-macro)", "").strip()
        copies.setdefault(m["name"], set()).add((m["version"], rest.strip("()") or "crates.io"))
    return copies


def ours(name: str, sources: set[tuple[str, str]]) -> bool:
    return name in OWN or any("://" in source for _, source in sources)


def check_duplicates(where: Path, label: str, extra: list[str]) -> list[str]:
    copies = tree_copies(where, extra)
    bad = {name for name, sources in copies.items() if len(sources) > 1 and ours(name, sources)}
    if not bad:
        return []
    full = cargo([*TREE_ARGS, *extra, "--no-dedupe"], where)
    blocks = [b for b in full.split("\n\n") if b.split(" ", 1)[0] in bad]
    detail = "\n\n".join(blocks)
    return [
        f"{label}: cargo tree -d lists more than one copy of {', '.join(sorted(bad))}:\n{detail}"
    ]


def resolve_consumer() -> None:
    # Start from this crate's lockfile so the consumer sees the versions CI tests.
    shutil.copyfile(ROOT / "Cargo.lock", CONSUMER / "Cargo.lock")
    cargo(["metadata", "--format-version", "1"], CONSUMER)
    # Downstream dependency resolution can select a different corpus patch.
    # Its public frame types must still share the writer's readcon-core.
    cargo(["update", "-p", "readcon-db"], CONSUMER)


def main() -> int:
    errors: list[str] = []
    # The lockfile checks below read Cargo.lock, so it must match Cargo.toml.
    cargo(["metadata", "--locked", "--format-version", "1"], ROOT)
    errors += check_lock(ROOT, ".")
    errors += check_manifests(ROOT, ".")
    errors += check_duplicates(ROOT, ".", ["--locked"])

    resolve_consumer()
    label = CONSUMER.relative_to(ROOT).as_posix()
    errors += check_lock(CONSUMER, label)
    errors += check_manifests(CONSUMER, label)
    errors += check_duplicates(CONSUMER, label, [])

    if errors:
        print("dependency pins:\n" + "\n".join(errors), file=sys.stderr)
        return 1
    pins = []
    for pkg in sorted(lock_packages(ROOT), key=lambda p: p["name"]):
        source = pkg.get("source", "")
        if pkg["name"] not in OWN and not source.startswith("git+"):
            continue
        if not source:
            continue
        if source.startswith("git+"):
            rev = LOCKED_GIT.fullmatch(source)["rev"]
            pins.append(f"{pkg['name']} {pkg['version']} @ {rev}")
        else:
            pins.append(f"{pkg['name']} {pkg['version']}")
    print("dependency pins ok: " + "; ".join(pins))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
