# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `ValueVar` and `Key(bind=...)` for shared scalar metadata across dataset,
  coordinate and data variable attributes. `Bound.symbols` exposes the resolved
  values. Schemas with these bindings use `arraypact/v6`.
- Immutable refinements with typed size, dtype, unit and coordinate predicates,
  bounded length inference and directed schema compatibility checks.
- Portable `arraypact/v5` documents for refined schemas. Existing declarations
  retain their original formats.

- Core schema authoring and matching for xarray Datasets and DataTree nodes, with
  symbolic axes, units, dtypes, related arrays and explicit coordinate checks.
- Inspectable conversion plans with JSON replay for dtype casts and unit scaling.
- A separate radio astronomy package with reusable definitions, selected
  visibility and gain profiles, and portable schema examples.
- Executable tutorials, API reference and CI for Python 3.12 through 3.14.

### Changed

- The core now imports as `arraypact`. Examples use `import arraypact as ap`
  and `import arraypact_radio as apr`. Schema and conversion-plan JSON
  formats are unchanged.
