# Installation

Use Python 3.12 or newer. The repository tests 3.12, 3.13 and 3.14.

| Install | Import | Dependencies |
| --- | --- | --- |
| `arraypact` | `ArrayPact` | NumPy and xarray |
| `arraypact[units]` | `ArrayPact` | Core and Pint for unit-aware authoring and open vocabularies |
| `arraypact-radio` | `arraypact_radio` | Core at the matching version and NumPy |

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
packages, the `units` extra, Dask, tests, lint and documentation tools.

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

Use `ArrayPact` in Python code and `arraypact_radio` for radio declarations.
The core accepts supported `xrroles/` schema and plan tags from older
prototypes. Saving these documents uses lowercase `arraypact/` tags and
preserves the wire version, role names and metadata.
