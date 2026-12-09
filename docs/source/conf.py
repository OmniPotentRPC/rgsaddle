"""Sphinx configuration for the rgsaddle project site."""

from __future__ import annotations

project = "rgsaddle"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"
# [[[cog import rgsaddle_version as v; cog.outl(f'release = "{v.VERSION}"'); cog.outl(f'version = "{v.VERSION}"')]]]
release = "1.0.1"
version = "1.0.1"
# [[[end]]]

extensions = [
    "sphinx.ext.mathjax",
    "sphinxcontrib.bibtex",
    "sphinx_copybutton",
    "sphinx_design",
]
try:
    import sphinx_sitemap  # noqa: F401

    extensions.append("sphinx_sitemap")
except ImportError:
    pass

templates_path = ["_templates"]
exclude_patterns: list[str] = []

html_theme = "shibuya"
html_static_path = ["_static"]
html_baseurl = "https://omnipotentrpc.github.io/rgsaddle/"
sitemap_url_scheme = "{link}"
html_extra_path = ["robots.txt", "../../llms.txt", "../../llms-full.txt"]
html_favicon = "_static/favicon.svg"
html_logo = "_static/mark.svg"
html_title = "rgsaddle"
html_css_files = ["custom.css"]

html_context = {
    "source_type": "github",
    "source_user": "OmniPotentRPC",
    "source_repo": "rgsaddle",
    "source_version": "main",
    "source_docs_path": "/docs/source/",
}

html_theme_options = {
    "accent_color": "gold",
    "color_mode": "dark",
    "dark_code": True,
    "github_url": "https://github.com/OmniPotentRPC/rgsaddle",
    "nav_links": [
        {"title": "Get started", "url": "getting-started"},
        {"title": "How-to", "url": "howto"},
        {"title": "Reference", "url": "reference"},
        {"title": "Explanation", "url": "explanation"},
        {"title": "API", "url": "https://docs.rs/rgsaddle", "external": True},
        {"title": "Search", "url": "search"},
    ],
}

intersphinx_mapping: dict = {}

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

bibtex_bibfiles = ["references.bib"]

# DOI publishers commonly reject automated requests after doi.org resolves
# them. check_dois.py verifies those handles directly against the DOI registry.
linkcheck_ignore = [r"https://doi\.org/.*"]
