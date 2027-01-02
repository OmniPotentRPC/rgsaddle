# Usage & Adoption Statistics

Public, aggregate adoption and distribution metrics for `rgsaddle` are refreshed automatically each week from public registry and scholarly APIs. Machine-readable snapshot (including longitudinal history): [stats.json](https://rgsaddle.rgoswami.me/_static/stats.json) / [stats.capnp.bin](https://rgsaddle.rgoswami.me/_static/stats.capnp.bin).

## Package Registries & Releases

| Channel | Package / Artifact | Latest | Total Downloads | Recent / Notes |
|----|----|----|----|----|
| [crates.io](https://crates.io/crates/rgsaddle) | `rgsaddle` | `3.6.0` | 15,517 | 15,517 (90d), 24 versions, 3 dependents |
| [PyPI](https://pypi.org/project/rgsaddle/) | `rgsaddle` | `3.6.0` | 10,406 | 10,406 (30d), 15 releases |
| [GitHub Releases](https://github.com/OmniPotentRPC/rgsaddle/releases) | `Release assets & installers` | `v3.6.0` | 59 | 7 tagged releases |

## Scholarly Impact & Reproducibility Archives

| Source | Identifier | Citations / Downloads | Views / Notes |
|----|----|----|----|
| rgsaddle | [<doi:10.5281/zenodo.23652319>](https://doi.org/10.5281/zenodo.23652319) | 0 (Crossref) / 1 (OpenAlex) | paper |
| Zenodo Concept Archive | [<doi:10.5281/zenodo.23652319>](https://doi.org/10.5281/zenodo.23652319) | 4 unique downloads | 31 unique views all versions |

## Codebase Composition (tokei)

Measured natively with `tokei`: **220,432** source lines of code across **647** files (9,027 comments, 17,523 blanks).

| Language       | Files | Code    | Comments | Blanks | Share |
|----------------|-------|---------|----------|--------|-------|
| Rust           | 302   | 162,414 | 1,920    | 10,388 | 73.7% |
| Python         | 104   | 14,955  | 429      | 2,521  | 6.8%  |
| GLSL           | 14    | 8,108   | 0        | 0      | 3.7%  |
| Org            | 56    | 7,690   | 1        | 1,599  | 3.5%  |
| C              | 26    | 7,628   | 222      | 521    | 3.5%  |
| C++            | 18    | 6,087   | 80       | 361    | 2.8%  |
| FORTRAN Modern | 17    | 4,387   | 13       | 374    | 2.0%  |
| C Header       | 3     | 2,505   | 1,851    | 445    | 1.1%  |
| C++ Header     | 7     | 2,162   | 413      | 318    | 1.0%  |
| JSON           | 17    | 1,797   | 0        | 0      | 0.8%  |

Repository health: **2,162** commits (2,151 in the last 90d, 2,162 in 365d), **3** authors, **30** tags (latest `v3.6.0`), **10** CI workflow(s), license `MIT`.

## CHAOSS Sustainability & Security

| Metric | Value | Source |
|----|----|----|
| CHAOSS Bus Factor (50% commit share) | 1 | Local git log |
| New Contributors (90d / 365d) | 2 / 3 | Local git log |
| Dependency Freshness (Libyears) | 4.91 libyears (16/23 outdated) | Cargo.lock + crates.io index |
| Software Heritage Archive | `swh:1:snp:21df0bf6c4bc5f16fe5288073d8b48410671d902` | archive.softwareheritage.org |

## FAIR4RS Readiness (8/8)

| Check | Status | Detail |
|----|----|----|
| FRSM-01 (Persistent Identifier (DOI / SWHID)) | PASS | DOI + Software Heritage SWHID present |
| FRSM-02 (Citation Metadata (CITATION.cff / citations.toml)) | PASS | Both CITATION.cff and citations.toml present |
| FRSM-03 (Software Metadata (codemeta.json / package manifest)) | PASS | codemeta.json present |
| FRSM-04 (Open-Source License (SPDX)) | PASS | Detected license: MIT |
| FRSM-05 (Documentation (README & docs/)) | PASS | README and docs/ directory present |
| FRSM-06 (Versioned Releases (Git tags)) | PASS | 30 version tag(s) detected |
| FRSM-07 (Automated Testing / CI) | PASS | 10 GitHub Actions workflow(s) |
| FRSM-08 (Reproducible Lockfile / SBOM Readiness) | PASS | Present: Cargo.lock, pixi.lock |

## Documentation Traffic

Documentation pages on `rgsaddle.rgoswami.me` use cookieless, privacy-respecting [Antics](https://antics.turtletech.us/) analytics. View the live read-only public dashboard: [Antics public dashboard](https://antics.turtletech.us/share/1e1687a4-78fc-4b90-9845-9ed91ef4b99f).

| Metric (30d snapshot) | Count |
|-----------------------|-------|
| Visitor-days          | 172   |
| Pageviews             | 438   |

| Top Documentation Pages    | Visitor-days | Pageviews |
|----------------------------|--------------|-----------|
| `Crawler`                  | 106          | 313       |
| `/`                        | 21           | 42        |
| `/howto.html`              | 8            | 17        |
| `/getting-started.html`    | 8            | 16        |
| `/contributing/index.html` | 6            | 13        |

## Updating These Statistics

This page and `docs/source/_static/stats.json` are regenerated automatically each week by `.github/workflows/update_stats.yml` using `TurtleTech-ehf/meerkat`. Last updated: **2026-12-28T16:00:43Z**.
