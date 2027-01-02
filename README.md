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

Install the core with `python -m pip install arraypact` on Python 3.12 or
newer. Install `arraypact-radio` for the radio astronomy profiles.

To run the example from a checkout, use [uv](https://docs.astral.sh/uv/).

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

- [Bind symbolic axes](https://arraypact.readthedocs.io/en/latest/tutorials/axes.html) and diagnose a same-sized axis mismatch ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/quickstart.py)).
- [Infer channel counts](https://arraypact.readthedocs.io/en/latest/tutorials/refinement.html), refine a schema and check producer compatibility ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/tutorial_refinement.py)).
- [Declare related arrays](https://arraypact.readthedocs.io/en/latest/tutorials/related.html) with per-sample flags and uncertainty shared across channels ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/tutorial_related.py)).
- [Plan and replay a conversion](https://arraypact.readthedocs.io/en/latest/tutorials/conversion.html) with shared dtypes, unit scaling, and JSON ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/tutorial_conversion.py)).
- [Check signed velocities](https://arraypact.readthedocs.io/en/latest/tutorials/velocity.html) on the frequency axis of a DataTree node ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/tutorial_velocity.py)).
- [Share a frame and channel centres](https://arraypact.readthedocs.io/en/latest/tutorials/bundle.html) across a catalogue, image and visibility dataset ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/tutorial_bundle.py)).
- [Verify channel noise by identifier](https://arraypact.readthedocs.io/en/latest/tutorials/tables.html) in a cube and a shuffled pandas or PyArrow table ([script](https://github.com/shinobi-dosho/arraypact/blob/main/examples/tutorial_tables.py)).

See [installation](https://arraypact.readthedocs.io/en/latest/installation.html) for development and local wheels.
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

When using ArrayPact 0.1.0 in research, cite the
[Zenodo software release](https://doi.org/10.5281/zenodo.25894669).
The [citation metadata](https://github.com/shinobi-dosho/arraypact/blob/main/CITATION.cff)
give the author, version and DOI. The software is available under the
[Apache License 2.0](https://github.com/shinobi-dosho/arraypact/blob/main/LICENSE).
