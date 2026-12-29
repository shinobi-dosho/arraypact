"""Plan a shared precision and unit conversion, then replay the JSON."""

import numpy as np
import xarray as xr

from ArrayPact import Array, ArrayOf, ConversionPlan, Dim, DTypeVar, UnitVar, dataset


@dataset
class Voltages:
    T = DTypeVar("T", kinds="c")
    U = UnitVar("U", allowed=("mV", "V"))
    channel = Dim()
    signal = Array((channel,), dtype=T, units=U, source="data")
    sigma = ArrayOf(signal, dtype=T.real, units=U, source="rms")


ds = xr.Dataset(
    {
        "data": ("chan", np.array([2 + 3j], dtype="complex64"), {"units": "mV"}),
        "rms": ("chan", np.array([0.4], dtype="float64"), {"units": "mV"}),
    }
)
original = ds.copy(deep=True)
assert Voltages.match(ds).validation == "invalid"

plan = Voltages.plan(ds, dtypes={"T": "complex128"}, units={"U": "V"})
print(plan.explain())
out = ConversionPlan.from_json(plan.to_json(), ds).apply(ds)
view = Voltages.match(out).bind()
assert view.dtypes["T"] == np.dtype("complex128")
assert view["sigma"].dtype == np.dtype("float64")
assert view.units["signal"].spelling == "V"
np.testing.assert_allclose(view["signal"], [0.002 + 0.003j])
xr.testing.assert_identical(ds, original)
