"""Use one symbolic dimension to connect two roles to the same axis."""

import xarray as xr

import arraypact as ap


@ap.dataset
class Samples:
    channel = ap.Dim()
    signal = ap.Array((channel,), "f", source="counts")
    flag = ap.Array((channel,), "b", source="mask")


ds = xr.Dataset({"counts": ("bin", [1.0, 2.0]), "mask": ("bin", [False, True])})
view = Samples.match(ds).bind()
assert view.dims["channel"] == "bin"
assert view["signal"].where(~view["flag"]).count().item() == 1
print("channel ->", view.dims["channel"])

wrong = ds.assign(mask=("other_bin", [False, True]))
rejected = Samples.match(wrong)
assert rejected.validation == "invalid"
print(rejected.explain())
