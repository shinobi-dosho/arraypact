"""Infer possible raw channel counts, then verify an actual spectral layout."""

import numpy as np
import xarray as xr

import arraypact as ap


@ap.dataset
class Spectra:
    raw = ap.Axis(source=("freq_a", "freq_b"), kinds="f")
    averaged = ap.Axis(source="centres", kinds="f")
    edge = ap.Dim()
    boundaries = ap.Array((edge,), source="edges")
    signal = ap.Array((averaged,), source="data")


r = ap.Refs(Spectra)
n, bins, edges = r.raw.size, r.averaged.size, r.edge.size
Grouped = Spectra.refine(ap.Eq(bins, ap.CeilDiv(n, 8)), ap.Eq(edges, bins + 1))
Aligned = Grouped.refine(ap.DivisibleBy(n, 4))
answer = Aligned.infer(n, given={edges: 5})
assert answer.status == "multiple"
print("Two possible lengths", answer.witnesses)

Full = Grouped.refine(ap.DivisibleBy(n, 8), ap.Eq(edges, 5))
assert Full.infer(n).witnesses == ((32,),)
fit = Spectra.refine(bins >= 4)
print("Count requirement", Full.feeds(fit).status)

node = xr.Dataset(
    {"data": ("bin", np.ones(4)), "edges": ("boundary", np.arange(5) * 8.0)},
    coords={
        "freq_a": ("a", np.arange(28) + 0.5),
        "freq_b": ("b", np.arange(32) + 0.5),
        "centres": ("bin", [4.0, 12.0, 20.0, 28.0]),
    },
)
assert Aligned.match(node).resolution == "ambiguous"
ascending = Full.refine(ap.Increasing(r.raw))
report = ap.Schema.from_json(ascending.to_json()).match(node)
assert report.pending_coordinates == ("raw",)
view = report.check_coordinates().bind()
print("Selected frequency", view["raw"].name)
assert view["raw"].name == "freq_b"
