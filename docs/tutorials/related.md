# Declare related arrays

`ArrayOf` reuses a parent's ordered axes. In this dataset the flags cover
every sample. Each row stores a single RMS uncertainty shared across the
channel axis, so `shared_over=(channel,)` leaves only the row dimension on the
uncertainty. This describes the stored shape. The schema also checks that the
uncertainty uses the signal's dtype and a unit of the same physical dimension.

```bash
uv run --locked python examples/tutorial_related.py
```

```{literalinclude} ../../examples/tutorial_related.py
:language: python
```

The signal and flag bind to `("row", "chan")`, while the RMS array binds to
`("row",)`. Multiply the RMS values in V by 1000 to express them in mV.
`unit_factor()` reports that factor. The bound RMS keeps its stored unit.
Change the declaration from `U.dimension` to `U` to require the same scale
and see the mixed V and mV dataset fail.

## Use the radio helpers

These replacements for `flag` and `sigma` accept the same data as the generic
example.

```python
from ArrayPact import Array, Dim, UnitVar, dataset
from arraypact_radio import FlagsOf, UncertaintiesOf


@dataset
class Measurements:
    U = UnitVar("U", allowed=("mV", "V"))
    row, channel = Dim(), Dim()
    signal = Array((row, channel), "f", units=U, source="counts")
    flag = FlagsOf(signal, kinds="b", source="mask")
    sigma = UncertaintiesOf(
        signal, shared_over=(channel,), source="rms", units="compatible", dtype="same"
    )
```

For a format that also stores integer masks, use
`FlagsOf(signal, kinds="biu", source="mask")`. Each letter is one accepted
NumPy dtype kind. `b` is boolean, `i` is signed integer, and `u` is unsigned
integer. `FlagsOf` defaults to `"bu"`. The consumer chooses which flag values
mark bad samples.
