"""Refinements follow real candidates across selection, projection and conversion."""

import json

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from arraypact_radio import Frequency
from dask.callbacks import Callback

from arraypact import (
    Array,
    Axis,
    CeilDiv,
    ConversionPlan,
    Decreasing,
    Dim,
    DivisibleBy,
    DTypeVar,
    Eq,
    ExactDiv,
    Increasing,
    Refs,
    Schema,
    SizeRef,
    UnitVar,
    dataset,
)


@dataset
class Layout:
    raw = Axis(kinds="f", source=("RAW_A", "RAW_B"))
    averaged = Axis(kinds="f", source="AVG")
    edges = Dim()
    data = Array((averaged,), source="DATA")
    endpoints = Array((edges,), source="EDGES")


r = Refs(Layout)
n, b, e = r.raw.size, r.averaged.size, r.edges.size
Grouped = Layout.refine(Eq(b, CeilDiv(n, 8)), Eq(e, b + 1))
Full = Grouped.refine(DivisibleBy(n, 8))


def node(reads, a, b, *, bad=()):
    def lazy(name, size):
        @dask.delayed
        def read():
            reads.append(name)
            if name in ("DATA", "EDGES"):
                raise AssertionError("unexpected payload read")
            values = np.arange(size or 32, dtype=float)
            if name in bad:
                values[-1] = values[-2]
            return values

        return da.from_delayed(read(), shape=(size if size is not None else np.nan,), dtype=float)

    return xr.Dataset(
        {"DATA": ("bin", lazy("DATA", 4)), "EDGES": ("bound", lazy("EDGES", 5))},
        coords={
            "RAW_A": ("a", lazy("RAW_A", a)),
            "RAW_B": ("b", lazy("RAW_B", b)),
            "AVG": ("bin", lazy("AVG", 4)),
        },
    )


def test_immutable_local_authoring():
    assert Grouped.refine(Eq(e, b + 1)) == Grouped
    assert Full == Layout.refine(Eq(b, CeilDiv(n, 8)) & Eq(e, b + 1), DivisibleBy(n, 8))
    assert n == r.raw.size and n != Refs(Layout).raw.size
    assert n != b and e == r.endpoints.size
    assert (n - 1).sort == "integer"
    with pytest.raises(TypeError, match="truth"):
        bool(n >= 2)
    with pytest.raises(TypeError, match="predicate"):
        Layout.refine(n == 32)
    with pytest.raises(ValueError, match="scope"):
        Eq(n, Refs(Layout).raw.size)
    with pytest.raises(ValueError, match="different schema"):
        Schema.from_json(Layout.to_json()).refine(n >= 32)
    for make in (
        lambda: n // True,
        lambda: CeilDiv(n, 0),
        lambda: ExactDiv(n, b),
        lambda: n / 2,
        lambda: n + r.data.dtype,
        lambda: r.data.unit,
        lambda: Increasing(r.data),
        lambda: Eq(r.averaged.dtype, n),
    ):
        with pytest.raises(TypeError):
            make()
    with pytest.raises(ValueError, match="dimension"):
        r.dim("missing")


@pytest.mark.parametrize(
    ("a", "b", "validation", "resolution", "data"),
    [
        (28, 32, "valid", "unique", "unique"),
        (32, 32, "valid", "ambiguous", "unique"),
        (32, None, "valid", "incomplete", "unique"),
        (None, None, "incomplete", "incomplete", "incomplete"),
        (28, 31, "invalid", "invalid", "invalid"),
    ],
)
def test_candidate_local_metadata(a, b, validation, resolution, data):
    reads = []
    ds = node(reads, a, b)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        original = Layout.match(ds)
        result = Full.match(ds)
        assert original.validation == "valid"
        assert (result.validation, result.resolution) == (validation, resolution)
        assert result.project("data").resolution == data
        if data == "unique":
            assert result.project("data").bind()["data"].data is ds.DATA.data
        if resolution == "unique":
            assert result.bind()["raw"].name == "RAW_B"
        else:
            with pytest.raises(ValueError):
                result.bind()
        if validation == "invalid":
            assert "RAW_B" in result.explain() and "31" in result.explain()
            assert "DivisibleBy(raw.size, 8)" in result.explain()
        if resolution == "incomplete":
            assert "unknown length" in result.explain()
    assert reads == tasks == []


def test_check_only_surviving_hidden_coordinate_in_a_tree():
    reads = []
    tree = xr.DataTree.from_dict({"/averaged": node(reads, 28, 32, bad=("RAW_B",))})
    schema = Full.refine(Increasing(r.raw))
    report = schema.match(tree["averaged"]).project("data")
    assert report.pending_coordinates == ("raw",) and not reads
    assert report.resolution == "incomplete"
    checked = report.check_coordinates()
    assert checked.path == "/averaged" and checked.validation == "invalid"
    assert "RAW_B" in checked.explain() and reads == ["RAW_B"]
    assert checked.check_coordinates() is checked
    assert report.pending_coordinates == ("raw",)


@pytest.mark.parametrize(("a", "b", "pending"), [(28, 32, "RAW_B"), (32, 28, "RAW_A")])
def test_deferred_alternative_only_blocks_bindings_it_can_change(a, b, pending):
    reads = []
    ds = node(reads, a, b)
    schema = Grouped.refine(Eq(n, 28) | Increasing(r.raw))
    report = schema.match(ds)
    assert (report.validation, report.resolution) == ("valid", "incomplete")
    with pytest.raises(ValueError, match="incomplete"):
        report.bind()

    projected = report.project("data")
    assert (projected.validation, projected.resolution) == ("valid", "unique")
    assert projected.pending_coordinates == ("raw",)
    assert projected.bind()["data"].data is ds.DATA.data
    with pytest.raises(ValueError, match="unique metadata match"):
        schema.plan(ds)
    assert reads == []

    checked = report.check_coordinates()
    assert reads == [pending]
    assert checked.resolution == "ambiguous"
    assert checked.project("data").bind()["data"].data is ds.DATA.data


def test_deferred_alternative_cannot_hide_an_existing_ambiguity():
    reads = []
    ds = node(reads, 28, 32)
    ds = ds.assign_coords(RAW_C=ds.RAW_A)
    schema = Grouped.refine(Eq(n, 28) | Increasing(r.raw))
    report = schema.with_sources(raw=("RAW_A", "RAW_B", "RAW_C")).match(ds)
    assert (report.validation, report.resolution) == ("valid", "ambiguous")
    assert report.project("raw").resolution == "ambiguous"
    assert report.project("data").bind()["data"].data is ds.DATA.data
    assert reads == []


def test_alternatives_do_not_mix_sources_or_read_decided_checks():
    reads = []
    ds = node(reads, 28, 32, bad=("RAW_B",))
    schema = Grouped.refine(Eq(n, 28) | Increasing(r.raw))
    assert schema.match(ds).check_coordinates().bind()["raw"].name == "RAW_A"
    assert reads == ["RAW_B"]
    reads.clear()
    either = Grouped.refine(Increasing(r.raw) | Decreasing(r.raw)).match(ds)
    projected = either.project("data")
    assert (projected.validation, projected.resolution) == ("incomplete", "incomplete")
    with pytest.raises(ValueError, match="unchecked coordinates"):
        projected.bind()
    assert reads == []
    assert either.check_coordinates().bind()["raw"].name == "RAW_A"
    assert sorted(reads) == ["RAW_A", "RAW_B"]
    # A winning alternative can discharge an otherwise pending metadata test.
    unknown = node([], None, 28)
    choice = Layout.with_sources(raw="RAW_A")
    q = Refs(choice)
    check = choice.refine((q.raw.size >= 4) | Increasing(q.averaged))
    assert check.match(unknown).check_coordinates().resolution == "unique"


def test_plans_require_lengths_that_coordinate_checks_cannot_discharge():
    @dataset
    class Samples:
        T = DTypeVar("T", kinds="f")
        raw = Dim()
        freq = Axis(kinds="f", source="freq")
        signal = Array((raw,), source="DATA", dtype=T)

    x = da.arange(6, chunks=3, dtype=np.float32)
    coords = {"freq": ("ch", np.arange(4.0))}
    ds = xr.Dataset({"DATA": ("x", x[x < 2])}, coords=coords)
    known = xr.Dataset({"DATA": ("x", x)}, coords=coords)
    q = Refs(Samples)
    enough, ordered = q.raw.size >= 4, Increasing(q.freq)
    required = Samples.refine((enough & ordered) | Eq(q.freq.size, 0))
    optional = Samples.refine(enough | ordered)
    targets = {"T": "float64"}
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        plan = required.plan(known, dtypes=targets)
        with pytest.raises(ValueError, match="unknown length"):
            required.plan(ds, dtypes=targets)
        with pytest.raises(ValueError, match="unknown length"):
            ConversionPlan.from_json(plan.to_json(), ds)
        with pytest.raises(ValueError, match="unknown length"):
            plan.apply(ds)
        allowed = optional.plan(ds, dtypes=targets)
        assert allowed.pending_coordinates == ("freq",)
        out = allowed.apply(ds)
    assert tasks == [] and out.DATA.dtype == np.float64
    assert required.match(ds).check_coordinates().validation == "incomplete"
    assert optional.match(out).check_coordinates().validation == "valid"
    reversed_ds = ds.isel(ch=slice(None, None, -1))
    assert required.match(reversed_ds).check_coordinates().validation == "invalid"
    assert optional.match(reversed_ds).check_coordinates().validation == "incomplete"


def test_unsupported_real_projection_only_fails_its_comparison(monkeypatch):
    @dataset
    class Pair:
        x = Dim()
        a = Array((x,), kinds="f", source="A")
        b = Array((x,), kinds="f", source="B")

    ds = xr.Dataset({"A": ("x", pd.array([1.0, 2.0], dtype="Float64")), "B": ("x", np.ones(2))})
    q = Refs(Pair)
    rule = Eq(q.a.dtype.real, q.b.dtype)
    assert Pair.match(ds).validation == "valid"
    assert Pair.refine(rule).match(ds).validation == "invalid"
    assert Pair.refine(rule | Eq(q.x.size, 2)).match(ds).validation == "valid"

    def unexpected(dtype):
        pytest.fail(f"unnecessary projection of {dtype}")

    monkeypatch.setattr("arraypact.predicates.real_dtype", unexpected)
    assert Pair.refine(Eq(q.x.size, 2) | rule).match(ds).validation == "valid"
    nested = (Eq(q.x.size, 3) & rule) | Eq(q.x.size, 2)
    assert Pair.refine(nested).match(ds).validation == "valid"


def test_exact_division_keeps_its_guard_local():
    ds = node([], 25, 32)
    guard = Eq(0 * ExactDiv(n, 8), 0)
    assert Layout.refine(guard).match(ds).bind()["raw"].name == "RAW_B"
    assert Layout.refine(guard | Eq(n, 25)).match(ds).resolution == "ambiguous"
    assert Layout.refine(Eq(n // 8, b)).match(ds).bind()["raw"].name == "RAW_B"


def test_shared_size_constraint_keeps_pending_observation():
    @dataset
    class Pair:
        raw = Axis(size=SizeRef("N"), source="RAW_A")
        other = Axis(size=SizeRef("N"), source="RAW_B")

    refs = Refs(Pair)
    only32 = Pair.refine(Eq(refs.raw.size, 32))
    assert only32.match(node([], 32, None)).project("raw").validation == "incomplete"
    assert only32.match(node([], None, 28)).validation == "invalid"
    assert only32.match(node([], 32, 32)).bind().dims == {"raw": "a", "other": "b"}


def test_inherited_radio_requirements_and_json_remain_portable():
    @dataset
    class Spectrum:
        freq = Frequency(source="AVG", units=("Hz",))

    ref = Refs(Spectrum)
    asc = Spectrum.refine(Increasing(ref.freq), ref.freq.size >= 4)
    exported = asc.to_json()
    assert "arraypact/v5" in exported and "arraypact_radio" not in exported
    restored = Schema.from_json(exported)
    assert restored == asc and hash(restored) == hash(asc)
    assert restored.to_json() == exported
    ds = xr.Dataset(coords={"nu": ("f", np.arange(4.0, 0.0, -1), {"units": "Hz"})})
    assert restored.with_sources(freq="nu").match(ds).check_coordinates().validation == "invalid"
    assert Spectrum.with_sources(freq="nu").match(ds).check_coordinates().validation == "valid"


@pytest.mark.parametrize(
    "tree",
    [
        ["call", "func"],
        ["size", "raw"],
        ["eq", ["size", "raw"], True],
        ["eq", ["size", "fake"], 1],
        ["ge", ["ceildiv", ["size", "raw"], 0], 2],
        ["eq", ["dtype", "raw"], 1],
        ["order", "data", "increasing"],
        ["eq", ["size", "raw"], 1, ["ignored"]],
        ["all", ["eq", 1, 1], None],
    ],
)
def test_recheck_inert_expression_trees(tree):
    doc = json.loads(Full.to_json())
    doc["constraints"] = [tree]
    with pytest.raises((TypeError, ValueError)):
        Schema.from_json(json.dumps(doc))


def test_typed_relations_use_planned_representation_and_preserve_byte_order():
    @dataset
    class Signal:
        x = Dim()
        T = DTypeVar("T", kinds="c")
        U = UnitVar("U", allowed=("V", "mV"))
        W = UnitVar("W", allowed=("V**-2", "mV**-2"))
        data = Array((x,), source="V", dtype=T, units=U)
        sigma = Array((x,), source="S", kinds="f")
        weight = Array((x,), source="W", units=W)

    q = Refs(Signal)
    typed = Signal.refine(Eq(q.sigma.dtype, q.data.dtype.real))
    physical = typed.refine(Eq(q.weight.unit.dimension, (q.data.unit**-2).dimension))
    strict = physical.refine(Eq(q.weight.unit, q.data.unit**-2))
    ds = xr.Dataset(
        {
            "V": ("x", np.ones(2, dtype=">c8"), {"units": "mV"}),
            "S": ("x", np.ones(2, dtype=">f4")),
            "W": ("x", np.ones(2), {"units": "V**-2"}),
        }
    )
    assert physical.match(ds).validation == "valid"
    assert strict.match(ds).validation == "invalid"
    with pytest.raises(ValueError, match="failed"):
        strict.plan(ds, units={"U": "V"}, dtypes={"T": "<c16"})
    plan = strict.plan(ds, units={"U": "V"})
    out = ConversionPlan.from_json(plan.to_json(), ds).apply(ds)
    assert strict.match(out).validation == "valid" and ds.V.attrs["units"] == "mV"
    ds["S"] = ("x", np.ones(2, dtype="<f4"))
    assert physical.match(ds).validation == "invalid"


def test_bound_sizes_are_projections_of_actual_observations():
    @dataset
    class Shared:
        ch = Dim(size=SizeRef("N"))
        sample = Array((ch,), source="RAW")
        other = Dim()
        collapsed = Array((other,), source="REDUCED")

    ds = xr.Dataset({"RAW": ("i", np.arange(8)), "REDUCED": ("j", np.arange(2))})
    report = Shared.match(ds)
    assert report.bind().sizes == {"ch": 8, "N": 8, "other": 2}
    assert report.project("collapsed").bind().sizes == {"other": 2}
    with pytest.raises(TypeError):
        report.bind().sizes["ch"] = 5
