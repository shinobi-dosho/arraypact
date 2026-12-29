"""Illustrate scientific roles. Run with `uv run python -m examples.previous`."""

import dask.array as da
import numpy as np
import xarray as xr

from ArrayPact.matcher import DimRef
from ArrayPact.roles import Attr, Bound, Coord, FromAttr, Schema, Var

T, B, F, P = (DimRef(s) for s in ("time", "baseline", "spectral", "polarization"))
VIS_DIMS = (T, B, F, P)

# All names are inferred. The frequency coordinate may be auxiliary.
Spectra = Schema(
    (
        Var("signal", VIS_DIMS, "c"),
        Var("flag", VIS_DIMS, "bu"),
        Coord("frequency", (F,), "f"),
        Attr("unit", ("units", "unit"), owner="frequency", allowed=("Hz",)),
    )
)


def visibility_group(group: str) -> Schema:
    """An MSv4-style group selector for a subset of the visibility schema."""

    def member(key):
        return FromAttr(("data_groups", group, key))

    return Schema(
        (
            Var("signal", VIS_DIMS, "c", member("correlated_data")),
            Var("flag", VIS_DIMS, "bu", member("flag")),
            Var("weight", VIS_DIMS, "f", member("weight")),
            Coord("frequency", (F,), "f", "frequency"),
            Attr("unit", "units", owner="frequency", allowed=("Hz",)),
        )
    )


A, D, C = (DimRef(s) for s in ("antenna", "direction", "correlation"))
CELL = (T, F, A, D)
GainSolutions = Schema(
    (
        Var("signal", (*CELL, C), "c", "gains"),
        Var("flag", CELL, "biu", "gain_flags"),
        Coord("frequency", (F,), "f", "gain_freq"),
        Attr("term", "NAME"),
        Attr("kind", "TYPE"),
    )
)


def unflagged_channel(view: Bound, index: int) -> xr.DataArray:
    """The examples both use zero for good samples. Flags may cover fewer axes."""
    select = {view.dims["spectral"]: index}
    data = view["signal"].isel(select)
    flags = view["flag"].isel(select)
    return data.where(flags == 0)


def visibility_block() -> xr.Dataset:
    dims = ("time", "baseline_id", "frequency", "polarization")
    shape = (2, 3, 4, 2)
    signal = da.ones(shape, chunks=(1, 3, 2, 2), dtype="c8")
    flags = np.zeros(shape, dtype="u1")
    flags[0, 1, 1, 0] = 2
    groups = {
        "base": {"correlated_data": "VISIBILITY", "flag": "FLAG", "weight": "WEIGHT"},
        "model": {"correlated_data": "VISIBILITY_MODEL", "flag": "MODEL_FLAG", "weight": "WEIGHT"},
    }
    return xr.Dataset(
        data_vars={
            "VISIBILITY": (dims, signal),
            "VISIBILITY_MODEL": (dims, signal * 3),
            "FLAG": (dims, da.from_array(flags, chunks=signal.chunks)),
            "MODEL_FLAG": (dims, da.zeros(shape, chunks=signal.chunks, dtype="bool")),
            "WEIGHT": (dims, da.ones(shape, chunks=signal.chunks, dtype="f4")),
        },
        coords={
            "time": ("time", np.arange(2.0), {"units": "s"}),
            "frequency": ("frequency", np.linspace(1e9, 1.1e9, 4), {"units": "Hz"}),
        },
        attrs={"data_groups": groups},
    )


def gain_block() -> xr.Dataset:
    cell = ("gain_time", "gain_freq", "antenna", "direction")
    flags = np.zeros((2, 4, 3, 1), dtype="i1")
    flags[0, 1, 1, 0] = 1
    return xr.Dataset(
        data_vars={
            "gains": ((*cell, "correlation"), da.ones((*flags.shape, 2), dtype="c8")),
            "gain_flags": (cell, da.from_array(flags)),
        },
        coords={"gain_freq": ("gain_freq", np.linspace(1e9, 1.1e9, 4))},
        attrs={"NAME": "G", "TYPE": "complex"},
    )


if __name__ == "__main__":
    vis = visibility_block()
    tree = xr.DataTree.from_dict({"/G/0": gain_block()})
    generic = Spectra.match(vis)
    print("Structural discovery")
    print(generic.explain())
    print("Only need the spectral axis and its unit")
    print(generic.project("frequency", "unit").explain())
    for profile, node in (
        (visibility_group("base"), vis),
        (visibility_group("model"), vis),
        (GainSolutions, tree["G/0"]),
    ):
        report = profile.match(node)
        print(report.explain())
        view = report.bind()
        print("  spectral axis =", view.dims["spectral"])
        print("  selected dimensions =", unflagged_channel(view, 1).dims)
