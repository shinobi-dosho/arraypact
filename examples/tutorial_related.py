"""Share a per-row uncertainty across all channels."""

import numpy as np
import xarray as xr

from ArrayPact import Array, ArrayOf, Dim, UnitVar, dataset


@dataset
class Measurements:
    U = UnitVar("U", allowed=("mV", "V"))
    row, channel = Dim(), Dim()
    signal = Array((row, channel), "f", units=U, source="counts")
    flag = ArrayOf(signal, kinds="b", source="mask")
    sigma = ArrayOf(signal, shared_over=(channel,), dtype="same", units=U.dimension, source="rms")


ds = xr.Dataset(
    {
        "counts": (("row", "chan"), np.ones((2, 3)), {"units": "mV"}),
        "mask": (("row", "chan"), np.zeros((2, 3), dtype=bool)),
        "rms": ("row", [0.001, 0.002], {"units": "V"}),
    }
)
view = Measurements.match(ds).bind()
assert view["flag"].dims == ("row", "chan")
assert view["sigma"].dims == ("row",)
assert view.unit_factor("sigma", "signal") == 1000.0
print("RMS axes", view["sigma"].dims, "V -> mV factor", view.unit_factor("sigma", "signal"))
