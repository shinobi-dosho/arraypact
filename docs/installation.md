# Installation

Use Python 3.12 or newer. The repository tests 3.12, 3.13 and 3.14.

| Install | Import | Dependencies |
| --- | --- | --- |
| `arraypact` | `arraypact` | NumPy and xarray |
| `arraypact[units]` | `arraypact` | Core and Pint for unit-aware authoring and open vocabularies |
| `arraypact[tables]` | `arraypact` | Core, pandas and PyArrow for native table matching |
| `arraypact-radio` | `arraypact_radio` | Core at the matching version and NumPy |

Use `import arraypact as ap` for the core. With the radio package installed,
use `import arraypact_radio as apr` for radio declarations.

Install the core with `python -m pip install arraypact`. For radio profiles,
install `arraypact-radio` in the same environment. To use native table inputs
and Pint-backed unit declarations together, install `"arraypact[tables,units]"`.

## Use a checkout

```bash
git clone https://github.com/shinobi-dosho/arraypact.git
cd arraypact
uv sync --locked --no-default-groups
uv run --locked --no-default-groups python examples/quickstart.py
uv run --locked --no-default-groups python examples/portable.py
```

For the full set of [tutorials](tutorials/index.md) and developer tools, run
`uv sync --locked`. The default development group installs both workspace
packages, the `units` and `tables` extras, Dask, tests, lint and documentation tools.

## Build and install local wheels

From the repository root, build both distributions and install the core wheel
in a fresh environment.

```bash
uv build --all-packages
wheel_env=$(mktemp -d)
uv venv --python 3.12 "$wheel_env"
uv pip install --python "$wheel_env/bin/python" dist/arraypact-*.whl
"$wheel_env/bin/python" -I examples/portable.py
```

Add the radio wheel to that environment with
`uv pip install --python "$wheel_env/bin/python" dist/arraypact_radio-*.whl`.
Use wheels built from the same checkout so the versions agree.

## Migrate from earlier prototypes

Replace imports of `ArrayPact` with `import arraypact as ap` and qualify core
names such as `ap.Dim()` and `@ap.dataset`. Existing schema and conversion-plan
JSON works with the lowercase package. The core accepts supported `xrroles/`
tags from older prototypes and saves those documents with lowercase
`arraypact/` tags, preserving the wire version, role names and metadata.
