# ArrayPact design conventions

ArrayPact declares scientific contracts for xarray Datasets and DataTree nodes,
and for already-open pandas DataFrames and PyArrow Tables. The distribution
and repository are named `arraypact`.
In examples and tutorials, use `import arraypact as ap` for the core and
`import arraypact_radio as apr` for the separate `arraypact-radio` distribution.

Read the [organisation-wide agent conventions](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md)
before beginning work. Follow [CONTRIBUTING.md](CONTRIBUTING.md) for verification
and release workflows. Read [SECURITY.md](SECURITY.md) before changing metadata
interpretation, JSON loading or conversion-plan replay.

## Core rule

Schema declarations compile into immutable data. Shared axes denote the
same concrete dimension, including when candidate roles can bind in several
ways. Matching inspects structure and metadata, using a native table view
for table inputs. Key and coordinate reads belong in `check_coordinates()`.
Changes to dataset array representations require an explicitly applied
conversion plan.

## Scope

Each schema matches one node or table. Bundles compose these matches across
their inputs. Dataset conversion covers numeric dtype casts and multiplicative
unit changes. Keep producer-specific assumptions and scientific operations
such as calibration, reshaping, resampling and reference-frame transforms at
the consumer boundary.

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
