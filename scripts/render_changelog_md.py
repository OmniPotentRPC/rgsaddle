#!/usr/bin/env python3
# Copyright (c) rgsaddle developers
"""Write CHANGELOG.md from docs/orgmode/changelog.org.

towncrier writes the org changelog from docs/newsfragments; this renders
the same releases as Keep a Changelog Markdown, so the two never drift.
Org verbatim, code and links go through the converter of
docs/render_llms.py. A list item's continuation lines join its first
line, \\( \\) maths becomes GitHub's $` `$ and a superscript ^{n} becomes
<sup>n</sup> and a bare doi: becomes an autolink, all outside code
spans. `--check` fails when CHANGELOG.md
differs from the render.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
from render_llms import clean_inline_org  # noqa: E402

ORG = ROOT / "docs" / "orgmode" / "changelog.org"
MD = ROOT / "CHANGELOG.md"
MARKER = "# towncrier release notes start"
HEADER = """# Changelog

All notable changes to rgsaddle since 0.3.2 are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
"""
MATH = re.compile(r"\\\((.+?)\\\)")
SUP = re.compile(r"\^\{([^{}`]+)\}")
DOI = re.compile(r"(?<![<\w/])(doi:10\.\S+?)(?=[.,;)]?(?:\s|$))")


def prose(text: str) -> str:
    """Rewrite maths and superscripts in the parts outside code spans."""
    parts = re.split(r"(`[^`]*`)", text)
    for i in range(0, len(parts), 2):
        part = MATH.sub(lambda m: "$`" + m.group(1) + "`$", parts[i])
        part = SUP.sub(r"<sup>\1</sup>", part)
        parts[i] = DOI.sub(r"<\1>", part)
    return "".join(parts)


def blocks(body: str) -> list[str]:
    """Org lines with each list item's indented continuation joined to it."""
    out: list[str] = []
    for line in body.strip("\n").splitlines():
        if out and out[-1].startswith("- ") and line.startswith("  ") and line.strip():
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
    return out


def render(org: str) -> str:
    if MARKER not in org:
        raise ValueError(f"{ORG.name} has no '{MARKER}' line")
    out = [HEADER]
    for line in blocks(org.split(MARKER, 1)[1]):
        release = re.match(r"^\* (\S+) \((\d{4}-\d{2}-\d{2})\)\s*$", line)
        section = re.match(r"^\*\* (.+?)\s*$", line)
        if release:
            out.append(f"## [{release.group(1)}] - {release.group(2)}")
        elif section:
            out.append(f"### {section.group(1)}")
        else:
            out.append(prose(clean_inline_org(line)))
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.rstrip("\n") + "\n"


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: render_changelog_md.py [--check]", file=sys.stderr)
        return 2
    rendered = render(ORG.read_text(encoding="utf-8"))
    if argv == ["--check"]:
        if MD.read_text(encoding="utf-8") != rendered:
            print("CHANGELOG.md differs from the render of docs/orgmode/changelog.org", file=sys.stderr)
            return 1
        print("CHANGELOG.md matches docs/orgmode/changelog.org")
        return 0
    MD.write_text(rendered, encoding="utf-8")
    print("wrote CHANGELOG.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
