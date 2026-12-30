# ArrayPact design conventions

ArrayPact declares scientific array contracts for one xarray Dataset or
DataTree node. The distribution and repository are named `arraypact`.
In examples and tutorials, use `import arraypact as ap` for the core and
`import arraypact_radio as apr` for the separate `arraypact-radio` distribution.

Read the [organisation-wide agent conventions](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md)
before beginning work. Follow [CONTRIBUTING.md](CONTRIBUTING.md) for verification
and release workflows. Read [SECURITY.md](SECURITY.md) before changing metadata
interpretation, JSON loading or conversion-plan replay.

## Core rule

Schema declarations compile into immutable data. Shared axes denote the
same concrete dimension, including when candidate roles can bind in several
ways. Matching inspects structure and metadata. Coordinate reads belong in
`Report.check_coordinates()`. Changes to array representations require an
explicitly applied conversion plan.

## Scope

Matching covers one node per call. Conversion covers numeric dtype casts and
multiplicative unit changes. Keep producer-specific assumptions and scientific
operations such as calibration, reshaping, resampling and reference-frame
transforms at the consumer boundary.

## Architecture

- `declare.py` compiles Python declarations. `roles.py` and `matcher.py` resolve
  candidate roles. `dtypes.py`, `units.py`, `relations.py` and `values.py` define
  the rules used by authoring, matching and conversion.
- `codec.py` stores inert compiled declarations. Keep lowercase `arraypact/`
  wire tags and legacy `xrroles/` readers. Closed unit tables remain usable
  without Pint. Exported schemas require no radio import.
- `conversion.py` builds plans from current node metadata and validates replay by
  rebuilding against the supplied node. Preserve lazy Dask payloads and return
  a detached Dataset. Unchanged arrays can share their original storage.
- `radio/` supplies domain-specific factories and selected consumer profiles
  using the public core API. Keep the exact core version pin aligned with both
  distribution versions.

## Tests and docs

Test the bindings, diagnostics and scientific inputs a caller observes.
Exercise coordinate reads independently from payload reads. Keep the tutorial
scripts executable and regenerate tracked artifacts with
`uv run python -m examples.export` when their declarations change.
Use absolute GitHub links to root files in `CONTRIBUTING.md` and build Sphinx
with `-W --keep-going`.
