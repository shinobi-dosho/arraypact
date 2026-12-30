"""Infer possible raw channel counts, then verify an actual spectral layout."""

import numpy as np
import xarray as xr

from ArrayPact import Array, Axis, CeilDiv, Dim, DivisibleBy, Eq, Increasing, Refs, Schema, dataset


@dataset
class Spectra:
    raw = Axis(source=("freq_a", "freq_b"), kinds="f")
    averaged = Axis(source="centres", kinds="f")
    edge = Dim()
    boundaries = Array((edge,), source="edges")
    signal = Array((averaged,), source="data")


r = Refs(Spectra)
n, bins, edges = r.raw.size, r.averaged.size, r.edge.size
Grouped = Spectra.refine(Eq(bins, CeilDiv(n, 8)), Eq(edges, bins + 1))
Aligned = Grouped.refine(DivisibleBy(n, 4))
answer = Aligned.infer(n, given={edges: 5})
assert answer.status == "multiple"
print("Two possible lengths", answer.witnesses)

Full = Grouped.refine(DivisibleBy(n, 8), Eq(edges, 5))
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
ascending = Full.refine(Increasing(r.raw))
report = Schema.from_json(ascending.to_json()).match(node)
assert report.pending_coordinates == ("raw",)
view = report.check_coordinates().bind()
print("Selected frequency", view["raw"].name)
assert view["raw"].name == "freq_b"
