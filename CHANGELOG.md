# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-08-28

### Added

- Installed-package `self-check` based only on equation and API invariants.

### Changed

- Renamed the primary shooting-stage budget and status fields for a standalone
  solver API.
- Reframed documentation and tests around internal physics, determinism,
  backend consistency, bounded work, and analytic noise limits.

### Removed

- External output snapshots and comparison-only CLI/GUI workflows.
- Proprietary-workflow profile formats and associated configuration fields.
- Historical comparison reports from the distributed source tree.

## [0.3.0] - 2026-08-28

### Added

- Stable NumPy single-sample and CPU multiprocessing solvers.
- PyTorch batch execution on CPU and CUDA.
- Optional ASE, double Rayleigh scattering, and noise-figure calculations.
- Bounded shooting, continuation fallback, per-sample budgets, and failure isolation.
- Python API, command-line interface, Streamlit interface, and optional REST API.
- Stability and noise test suites.
- Explicit VPI parameter provenance and public-package metadata.

[Unreleased]: https://github.com/joke-gli/RamanSolver-CPE/commits/main
[0.4.0]: https://github.com/joke-gli/RamanSolver-CPE/tree/main
[0.3.0]: https://github.com/joke-gli/RamanSolver-CPE/tree/main
