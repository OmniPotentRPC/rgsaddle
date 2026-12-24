"""Sphinx configuration for the rgsaddle project site."""

from __future__ import annotations

from pathlib import Path

project = "rgsaddle"
copyright = "2026, Rohit Goswami"
author = "Rohit Goswami"
# [[[cog import rgsaddle_version as v; cog.outl(f'release = "{v.VERSION}"'); cog.outl(f'version = "{v.VERSION}"')]]]
release = "2.1.0"
version = "2.1.0"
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
html_baseurl = "https://rgsaddle.rgoswami.me/"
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
    "source_docs_path": "/docs/orgmode/",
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
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "rgdesc",
                    "url": "https://rgdesc.rgoswami.me",
                    "summary": "Differentiable descriptors and Levi-Civita pullback metrics",
                },
                {
                    "title": "rgmin",
                    "url": "https://rgmin.rgoswami.me",
                    "summary": "Local Euclidean and Riemannian optimization sessions",
                },
                {
                    "title": "rgsafemath",
                    "url": "https://rgsafemath.rgoswami.me",
                    "summary": "Certified compensated reductions, dd64, and Ozaki GEMM",
                },
                {
                    "title": "rgconf",
                    "url": "https://rgconf.rgoswami.me",
                    "summary": "Canonical Cap'n Proto configuration schemas and resolver",
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me",
                    "summary": "Gaussian-process surrogate acceleration for saddle search",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                },
                {
                    "title": "cpmdc",
                    "url": "https://cpmdc.rgoswami.me",
                    "summary": "C ABI for embedding OpenCPMD with Cap'n Proto parameters",
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Long-timescale dynamics and saddle-point search",
                },
                {
                    "title": "scimap",
                    "url": "https://scimap.rgoswami.me",
                    "summary": "Live scientific software dependency cross-section",
                },
                {
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me",
                    "summary": "Publications, open-source software, and research notes",
                },
            ],
        },
        {"title": "Search", "url": "search"},
    ],
}

intersphinx_mapping: dict = {}

copybutton_prompt_text = r"\$ "
copybutton_prompt_is_regexp = True

bibtex_bibfiles = ["references.bib"]

# DOI publishers and crates.io commonly reject automated linkcheck requests.
# check_dois.py verifies DOI handles directly against the DOI registry.
linkcheck_ignore = [
    r"https://doi\.org/.*",
    r"https://crates\.io/crates/rgsaddle$",
]
if (Path(__file__).resolve().parent / "_static" / "stats.json").is_file():
    linkcheck_ignore.append(r"https://rgsaddle\.rgoswami\.me/_static/stats\.json$")


def _link_org_chapter(app, pagename, templatename, context, doctree):
    """Point the edit link at the chapter, omitting generated reference pages."""
    chapter = Path(app.srcdir).parent / "orgmode" / f"{pagename}.org"
    if context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org" if chapter.is_file() else None


def setup(app):
    app.connect("html-page-context", _link_org_chapter)
