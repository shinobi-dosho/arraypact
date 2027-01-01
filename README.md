# ArrayPact

ArrayPact declares what scientific data must contain and matches those
requirements against xarray datasets, DataTree nodes, and native pandas
or PyArrow tables. Its dataset conversion plans make dtype and unit
changes inspectable before applying them.

| Distribution | Python import | Purpose |
| --- | --- | --- |
| `arraypact` | `import arraypact as ap` | Schemas, symbolic dimensions, dtype and unit constraints, and conversion plans |
| `arraypact-radio` | `import arraypact_radio as apr` | Radio astronomy declarations and visibility and gain profiles |

## Quickstart

Clone the repository with Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
This command installs the core package from the checkout and runs the example.

```bash
git clone https://github.com/shinobi-dosho/arraypact.git
cd arraypact
uv run --locked --no-default-groups python examples/quickstart.py
```

One `ap.Dim()` makes the signal and flags use the same xarray dimension.
Here the schema's `channel` binds to the dataset's `bin`.

```python
import arraypact as ap
import xarray as xr


@ap.dataset
class Samples:
    channel = ap.Dim()
    signal = ap.Array((channel,), "f", source="counts")
    flag = ap.Array((channel,), "b", source="mask")


ds = xr.Dataset({"counts": ("bin", [1.0, 2.0]), "mask": ("bin", [False, True])})
view = Samples.match(ds).bind()
assert view.dims["channel"] == "bin"

wrong = ds.assign(mask=("other_bin", [False, True]))
assert Samples.match(wrong).validation == "invalid"
```

## Tutorials

- [Bind symbolic axes](docs/tutorials/axes.md) and diagnose a same-sized axis mismatch ([script](examples/quickstart.py)).
- [Infer channel counts](docs/tutorials/refinement.md), refine a schema and check producer compatibility ([script](examples/tutorial_refinement.py)).
- [Declare related arrays](docs/tutorials/related.md) with per-sample flags and uncertainty shared across channels ([script](examples/tutorial_related.py)).
- [Plan and replay a conversion](docs/tutorials/conversion.md) with shared dtypes, unit scaling, and JSON ([script](examples/tutorial_conversion.py)).
- [Check signed velocities](docs/tutorials/velocity.md) on the frequency axis of a DataTree node ([script](examples/tutorial_velocity.py)).
- [Share a frame and channel centres](docs/tutorials/bundle.md) across a catalogue, image and visibility dataset ([script](examples/tutorial_bundle.py)).
- [Verify channel noise by identifier](docs/tutorials/tables.md) in a cube and a shuffled pandas or PyArrow table ([script](examples/tutorial_tables.py)).

See [installation](docs/installation.md) for development and local wheels.
The `arraypact[units]` extra uses Pint to author schemas with unit expressions.
Exported schemas with finite unit tables can run with the core package alone,
including schemas originally written with the radio factories.

## Scope

Each schema matches the structure and metadata of one node or already-open
table. `ap.bundle` combines existing schemas and verifies relationships
across selected inputs.
Explicit checks read coordinate values or ask a reader for grid evidence.
Conversion plans operate on existing numeric
arrays and support casts within a dtype kind and multiplicative unit scaling.
Radio profiles encode selected consumer requirements for visibility, gain and
spectral data.

## Attribution

Please acknowledge ArrayPact and its contributors when using the software in
research. See [CITATION.cff](CITATION.cff). The software is available under the
[Apache License 2.0](LICENSE).
