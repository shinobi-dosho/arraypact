# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## 0.1.0

First stable release of `arraypact` and `arraypact-radio`. Both support
Python 3.12 and newer. Installing `arraypact-radio` installs the matching
version of the core package.

### Added

- `@ap.table` and `ap.Column` match already-open pandas DataFrames and
  PyArrow Tables. `ap.Keyed` checks one-to-one coordinate alignment in a
  bundle using integer or text identifiers. Table schemas use
  `arraypact/table/v1` JSON and keyed bundles use `arraypact/bundle/v2`.
- `UnitVar` accepts a base unit and prefixes, with powered spellings derived
  from the declared roles. Use `allowed=` for explicit lists of spellings.
- Coordinate systems with one-dimensional axes, multidimensional grids and
  auxiliary coordinates. Readers can supply evidence about matching pixel
  centres with `check_grids()`.
- `ap.bundle` combines existing contracts and can require the same scalar
  metadata, axis lengths, coordinate values, grids, dtypes or units.
  `Aligned` specifies a pairwise tolerance.
- Radio declarations for frames, sky grids, directions, positions, UVW,
  receptor bases, correlations, Stokes products and normalized frequency cubes.
- Portable `arraypact/v7` schemas for coordinate systems and
  `arraypact/bundle/v1` documents for cross-node checks.
- `ValueVar` and `Key(bind=...)` for shared scalar metadata across dataset,
  coordinate and data variable attributes. `Bound.symbols` exposes the resolved
  values. Schemas with these bindings use `arraypact/v6`.
- Immutable refinements with typed size, dtype, unit and coordinate predicates,
  bounded length inference and directed schema compatibility checks.
- Portable `arraypact/v5` documents for refined schemas. Earlier schema
  formats remain readable.
- Core schema authoring and matching for xarray Datasets and DataTree nodes, with
  symbolic axes, units, dtypes, related arrays and explicit coordinate checks.
- Inspectable conversion plans with JSON replay for dtype casts and unit scaling.
- A separate radio astronomy package with reusable definitions, selected
  visibility and gain profiles, and portable schema examples.
- Executable tutorials, API reference and CI for Python 3.12 through 3.14.

### Migration from development versions

- Replace `import ArrayPact` with `import arraypact as ap`. The radio package
  imports as `arraypact_radio`. The core reads `xrroles/v1` through `xrroles/v4`
  schemas and `xrroles/plan/v1` conversion plans from earlier prototypes.
