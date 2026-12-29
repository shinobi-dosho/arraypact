# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Core schema authoring and matching for xarray Datasets and DataTree nodes, with
  symbolic axes, units, dtypes, related arrays and explicit coordinate checks.
- Inspectable conversion plans with JSON replay for dtype casts and unit scaling.
- A separate radio astronomy package with reusable definitions, selected
  visibility and gain profiles, and portable schema examples.
- Executable tutorials, API reference and CI for Python 3.12 through 3.14.

### Changed

- The core imports as `ArrayPact`. Versioned JSON retains the lowercase
  `arraypact/` tags and accepts supported legacy `xrroles/` documents.
