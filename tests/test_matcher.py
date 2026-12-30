"""Verify symbolic bindings, candidate resolution and DataTree node matching."""

from itertools import permutations

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from arraypact.matcher import DimRef, Field, PackRef, SizeRef, choose, match_node

S = PackRef("s0")
N = SizeRef("n0")
C = DimRef("d0", name="correlation", size=N)
GAIN = (
    Field("gains", (S, C), "c"),
    Field("gain_flags", (S,), "biu"),
    Field("correlation", (C,), coord=True),
)
CELL = ("gain_time", "gain_freq", "antenna", "direction")
SWAPPED = ("gain_freq", "gain_time", "antenna", "direction")


def block(ncorr=2, flags=CELL, gains=CELL):
    shape = (4, 4, 3, 1)
    return xr.Dataset(
        {
            "gains": ((*gains, "correlation"), da.ones((*shape, ncorr), dtype="c8")),
            "gain_flags": (flags, da.zeros(shape, dtype="i1")),
        },
        coords={"correlation": ["XX", "YY"] if ncorr == 2 else ["XX", "XY", "YX", "YY"]},
    )


def test_equal_lengths_different_names():
    ds = block(flags=SWAPPED)
    result = match_node(ds, GAIN)
    assert result.status == "invalid"
    assert S not in result.bindings
    assert "gain_flags.dims" in result.errors[0] and "gains.dims" in result.errors[0]
    for ordered in permutations(GAIN):
        assert match_node(ds, ordered) == result


def test_consistent_permutation_needs_named_anchor():
    ds = block(flags=SWAPPED, gains=SWAPPED)
    assert match_node(ds, GAIN).status == "valid"
    anchored = (Field("gains", (DimRef("d1", name="gain_time"), PackRef("s1"), C)),)
    assert match_node(ds, anchored).status == "invalid"


def test_scopes_and_lazy_arrays():
    tree = xr.DataTree.from_dict({"/G/0": block(2), "/G/1": block(4)})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        a, b = [match_node(tree[p], GAIN) for p in ("/G/0", "/G/1")]
    assert a.status == b.status == "valid"
    assert (a.path, b.path) == ("/G/0", "/G/1")
    assert (a.bindings[N], b.bindings[N]) == (2, 4)
    assert a.bindings[S] == b.bindings[S] == CELL
    assert a.bindings[C] == "correlation"
    assert tasks == []


@pytest.mark.parametrize("middle", [(), ("y",), ("y", "z")])
def test_pack_width(middle):
    dims = ("x", *middle, "w")
    ds = xr.Dataset({"v": (dims, np.zeros((1,) * len(dims)))})
    field = Field("v", (DimRef("d0", "x"), S, DimRef("d1", "w")))
    result = match_node(ds, (field,))
    assert result.status == "valid"
    assert result.bindings[S] == middle


def test_rank_and_pack_definition():
    ds = xr.Dataset({"scalar": 1, "vector": ("x", [1, 2])})
    with pytest.raises(ValueError, match="one variadic"):
        Field("x", (S, PackRef("s2")))
    for field in (Field("scalar", (S, C)), Field("vector", ())):
        assert match_node(ds, (field,)).status == "invalid"


@pytest.mark.parametrize("n, valid", [(2, True), (3, False)])
def test_square_axis_lengths(n, valid):
    a, b = DimRef("d0", size=N), DimRef("d1", size=N)
    ds = xr.Dataset({"J": (("out", "in"), np.ones((2, n), dtype="c8"))})
    result = match_node(ds, (Field("J", (a, b)),))
    assert result.bindings[a] == "out" and result.bindings[b] == "in"
    assert (result.status == "valid") == valid
    assert (N in result.bindings) == valid


def test_unknown_size_stays_pending():
    x = da.arange(6)
    ds = xr.Dataset({"data": ("row", x[x > 2])})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        result = match_node(ds, (Field("data", (DimRef("d1", size=3),)),))
    assert result.status == "incomplete"
    assert tasks == []


def test_collections_optional_and_dtype():
    ds = xr.Dataset({"signal": ("x", [0, 1])})
    x = DimRef("d0", size=4)
    fields = (
        Field("signal", (x,), "c"),
        Field("x", (x,), coord=True),
        Field("missing", (x,), optional=True),
    )
    result = match_node(ds, fields)
    assert len(result.errors) == 3
    assert all("missing data variable" not in e for e in result.errors)


def test_later_evidence_selects_permutation():
    t, f = DimRef("t"), DimRef("f")
    ds = xr.Dataset(
        {"vis": (("nu", "tick"), np.ones((3, 3)))}, coords={"exposure": ("tick", [1, 1, 1])}
    )
    alternatives = (Field("vis", (t, f)), Field("vis", (f, t)))
    cases = tuple((a,) for a in alternatives)
    initial = choose(ds, cases, (t, f))
    assert (initial.validation, initial.resolution) == ("valid", "ambiguous")
    assert initial.confirmed == {("nu", "tick"), ("tick", "nu")}
    # This independent coordinate makes only one interpretation possible.
    anchor = Field("exposure", (t,), coord=True)
    result = choose(ds, tuple((a, anchor) for a in alternatives), (t, f))
    assert result.resolution == "unique" and result.confirmed == {("tick", "nu")}


def test_only_public_differences_count():
    t, f = DimRef("t"), DimRef("f")
    ds = xr.Dataset({"data": (("x", "y"), np.zeros((1, 1)))})
    cases = ((Field("data", (t, f)),), (Field("data", (t, DimRef("private"))),))
    assert choose(ds, cases, (t,)).resolution == "unique"


def test_pending_branch_can_affect_matching_without_affecting_validity():
    x = da.arange(6)
    ds = xr.Dataset({"unknown": ("row", x[x > 2]), "known": ("col", np.zeros(3))})
    symbol = DimRef("d0", size=3)
    cases = ((Field("known", (symbol,)),), (Field("unknown", (symbol,)),))
    for order in permutations(cases):
        result = choose(ds, order, (symbol,))
        assert (result.validation, result.resolution) == ("valid", "incomplete")
        assert result.confirmed == {("col",)}


def test_inconsistent_compiled_slots():
    with pytest.raises(ValueError, match="conflicting definitions"):
        match_node(xr.Dataset(), (Field("v", (DimRef("d0"), C)),))
