"""Sphinx configuration for the rgsaddle project site."""

from __future__ import annotations

from pathlib import Path

project = "rgsaddle"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"
release = "3.2.0"
version = "3.2.0"

extensions = [
    "sphinxcontrib.bibtex",
    "meerkat.sphinx_site",
]

templates_path = ["_templates"]

html_logo = "_static/mark.svg"
html_title = "rgsaddle"

html_theme_options = {
    "accent_color": "gold",
    "color_mode": "dark",
    "dark_code": True,
}

meerkat_nav_links = [
    {"title": "Get started", "url": "getting-started"},
    {"title": "How-to", "url": "howto"},
    {"title": "Reference", "url": "reference"},
    {"title": "Explanation", "url": "explanation"},
    {"title": "API", "url": "https://docs.rs/rgsaddle", "external": True},
]

bibtex_bibfiles = ["references.bib"]

# DOI publishers and crates.io commonly reject automated linkcheck requests.
# check_dois.py verifies DOI handles directly against the DOI registry.
linkcheck_ignore = [
    r"https://doi\.org/.*",
    r"https://crates\.io/crates/rgsaddle$",
]
if (Path(__file__).resolve().parent / "_static" / "stats.json").is_file():
    linkcheck_ignore.append(r"https://rgsaddle\.rgoswami\.me/_static/stats.json$")
