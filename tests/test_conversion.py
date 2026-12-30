"""Explicit target selection, metadata checks and lazy application."""

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import xarray as xr
from arraypact_radio import frequency_hz, velocity_mps
from dask.callbacks import Callback

from arraypact import (
    Array,
    ArrayOf,
    Axis,
    ConversionPlan,
    Dim,
    DTypeVar,
    Schema,
    UnitVar,
    dataset,
)
from examples.conversion import Calibrated, Coordinates
from examples.portable import mixed_block

TARGET = {"dtypes": {"T": "complex128"}, "units": {"U": "V"}}


def test_conversion_is_separate_from_matching():
    ds = mixed_block()
    original = ds.copy(deep=True)
    assert Calibrated.match(ds).validation == "invalid"
    with pytest.raises(ValueError, match="T.real"):
        Calibrated.plan(ds, units={"U": "V"})
    plan = Calibrated.plan(ds, **TARGET)
    assert len(plan.steps) == 5
    with pytest.raises(FrozenInstanceError):
        plan.path = "elsewhere"
    factors = {s.source: s.factor for s in plan.steps}
    assert factors == dict.fromkeys(("DATA", "MODEL", "SIGMA"), 0.001) | {
        "VARIANCE": 1e-6,
        "IVAR": 1e6,
    }
    xr.testing.assert_identical(ds, original)
    out = plan.apply(ds)
    assert Calibrated.match(out).bind().dtypes == {"T": np.dtype("complex128")}
    assert out.DATA.dtype == out.MODEL.dtype == "complex128"
    assert out.IVAR.dtype == out.VARIANCE.dtype == out.SIGMA.dtype == "float64"
    np.testing.assert_allclose(out.DATA, 0.002 + 0.003j)
    np.testing.assert_allclose(out.IVAR, 6250000.0)
    np.testing.assert_allclose(out.VARIANCE, out.SIGMA**2)
    np.testing.assert_allclose(out.VARIANCE * out.IVAR, 1.0)
    xr.testing.assert_identical(ds, original)
    assert out.FLAG.data is ds.FLAG.data
    assert Calibrated.plan(out, **TARGET).steps == ()
    assert Calibrated.plan(out).steps == ()


def test_dask_no_computation_even_during_application_and_rebuild():
    ds = mixed_block().chunk({"row": 1, "frequency": 2})
    tree = xr.DataTree.from_dict({"/obs/7": ds})
    node = tree["obs/7"]
    calls = []
    with Callback(pretask=lambda *args: calls.append(args[0])):
        plan = Calibrated.plan(node, **TARGET)
        assert plan.path == "/obs/7"
        loaded = ConversionPlan.from_json(plan.to_json(), node)
        assert loaded == plan and hash(loaded) == hash(plan)
        out = loaded.apply(node)
        assert out.DATA.chunks == ds.DATA.chunks
        assert out.IVAR.chunks == ds.IVAR.chunks
        assert Calibrated.match(out).validation == "valid"
        assert out.FLAG.data is ds.FLAG.data
        assert node.DATA.dtype == "complex64"
        assert node.DATA.attrs["units"] == "mV"
    assert calls == []
    np.testing.assert_allclose(out.DATA.compute(), 0.002 + 0.003j)
    with pytest.raises(ValueError, match="stale plan"):
        plan.apply(ds)


def test_scale_per_observed_role_and_no_implicit_unit_changes():
    ds = mixed_block()
    ds.SIGMA.attrs["units"] = "V"
    with pytest.raises(ValueError, match="different unit scale"):
        Calibrated.plan(ds, dtypes=TARGET["dtypes"])
    plan = Calibrated.plan(ds, **TARGET)
    assert "SIGMA" not in {s.source for s in plan.steps}
    assert plan.apply(ds).SIGMA.data is ds.SIGMA.data
    ds.DATA.attrs["units"] = "mV**2"
    with pytest.raises(ValueError, match="incompatible"):
        Calibrated.plan(ds, **TARGET)
    del ds.DATA.attrs["units"]
    with pytest.raises(ValueError, match="explicit"):
        Calibrated.plan(ds, **TARGET)


def test_safe_default_narrowing_opt_in_and_same_kind_limit():
    ds = mixed_block()
    with pytest.raises(ValueError, match="fails safe"):
        Calibrated.plan(ds, dtypes={"T": "complex64"})
    plan = Calibrated.plan(ds, dtypes={"T": np.complex64}, casting="same_kind")
    assert {s.source for s in plan.steps if s.narrowing} == {"SIGMA", "VARIANCE"}
    assert "narrowing" in plan.explain()
    assert plan.apply(ds).SIGMA.dtype == "float32"
    with pytest.raises(ValueError, match="expects kind"):
        Calibrated.plan(ds, dtypes={"T": "float32"}, casting="same_kind")
    with pytest.raises(ValueError, match="casting"):
        Calibrated.plan(ds, casting="unsafe")


def test_stale_or_modified_plan_and_reuse_on_new_values():
    ds = mixed_block()
    plan = Calibrated.plan(ds, **TARGET)
    with pytest.raises(ValueError, match="stale"):
        plan.apply(ds.isel(row=slice(1)))
    ds["DATA"].data[:] = 5 + 8j
    np.testing.assert_allclose(plan.apply(ds).DATA, 0.005 + 0.008j)
    doc = json.loads(plan.to_json())
    doc["variables"][0]["factor"] = 42
    with pytest.raises(ValueError, match="rebuilt"):
        ConversionPlan.from_json(json.dumps(doc), ds)
    step = replace(plan.variables[0], factor=42)
    with pytest.raises(ValueError, match="stale"):
        replace(plan, variables=(step, *plan.variables[1:])).apply(ds)
    ds.MODEL.attrs["units"] = "V"
    with pytest.raises(ValueError, match="stale"):
        plan.apply(ds)


def test_coordinates_and_metadata_check_boundary():
    ds = mixed_block().chunk({"row": 1})
    opts = {"dtypes": {"F": "float64"}, "units": {"H": "Hz", "S": "m/s"}}
    calls = []
    with Callback(pretask=lambda *a: calls.append(a[0])):
        plan = Coordinates.plan(ds, **opts)
        assert plan.pending_coordinates == ("frequency", "velocity")
        out = plan.apply(ds)
        assert out.velocity.attrs["doppler_type"] == "radio"
        assert out.frequency.attrs["observer"] == "lsrk"
        assert out.velocity.dtype == "float64"
        assert out.DATA.data is ds.DATA.data
        np.testing.assert_allclose(out.frequency, [999900000, 1000000000, 1000100000])
        assert "frequency" in out.xindexes
        report = Coordinates.match(out)
        assert report.validation == "incomplete"
        assert Coordinates.plan(out, **opts).steps == ()
    assert calls == []
    view = report.check_coordinates().bind()
    np.testing.assert_allclose(velocity_mps(view), [29979.2458, 0, -29979.2458], rtol=1e-6)
    np.testing.assert_allclose(frequency_hz(view), ds.frequency.values * 1e6)
    assert ds.frequency.attrs["units"] == "MHz"
    assert ds.velocity.attrs["units"] == "km/s"


def test_no_implicit_check_of_coordinate_values():
    ds = mixed_block()
    ds["velocity"] = ds.velocity.copy(data=np.array([1, 1, 1], dtype="f4"))
    out = Coordinates.plan(ds, dtypes={"F": "f8"}, units={"S": "m/s"}).apply(ds)
    assert Coordinates.match(out).check_coordinates().validation == "invalid"


def test_wrong_axes_unresolved_sources_and_unknown_targets():
    ds = mixed_block()
    wrong = ds.assign(SIGMA=ds.SIGMA.rename(corr="other"))
    with pytest.raises(ValueError, match="conflict"):
        Calibrated.plan(wrong, **TARGET)
    ambiguous = Calibrated.with_sources(data=("DATA", "EXTRA"))
    with pytest.raises(ValueError, match="ambiguous"):
        ambiguous.plan(ds.assign(EXTRA=ds.DATA), **TARGET)
    with pytest.raises(ValueError, match="unknown dtype"):
        Calibrated.plan(ds, dtypes={"T.real": "float32"})
    with pytest.raises(ValueError, match="unknown unit"):
        Calibrated.plan(ds, units={"signal": "V"})


def test_distinct_bindings_for_same_physical_source_must_agree():
    @dataset
    class Roles:
        A = DTypeVar("A", "f")
        B = DTypeVar("B", "f")
        x = Dim()
        a = Array((x,), source="arr", dtype=A)
        b = Array((x,), source="arr", dtype=B)

    ds = xr.Dataset({"arr": ("x", np.ones(2, dtype="f4"))})
    with pytest.raises(ValueError, match="conflicting conversion"):
        Roles.plan(ds, dtypes={"A": "f8"})
    plan = Roles.plan(ds, dtypes={"A": "f8", "B": "f8"})
    assert len(plan.steps) == 1 and plan.steps[0].roles == ("a", "b")
    assert plan.apply(ds).arr.dtype == "f8"


def test_linked_dtype_propagates_transitively_and_in_reversed_order():
    @dataset
    class Derived:
        T = DTypeVar("T", "c")
        x = Dim()
        data = Array((x,), dtype=T, source="a")
        error = ArrayOf(data, dtype="real", source="b")
        variance = ArrayOf(error, dtype="same", source="c")

    ds = xr.Dataset(
        {k: ("x", np.ones(3, dtype=dt)) for k, dt in zip("abc", ("c8", "f4", "f4"), strict=True)}
    )
    out = Schema(Derived.roles[::-1]).plan(ds, dtypes={"T": "complex128"}).apply(ds)
    assert out.b.dtype == out.c.dtype == "float64"
    assert Derived.match(out).validation == "valid"


def test_no_complex_discard_and_no_integer_truncation():
    @dataset
    class Simple:
        T = DTypeVar("T")
        U = UnitVar("U")
        t = Dim()
        data = Array((t,), dtype=T, units=U, source="A")

    ds = xr.Dataset({"A": ("time", [2j], {"units": "mV"})})
    with pytest.raises(ValueError, match="kind change"):
        Simple.plan(ds, dtypes={"T": np.float64}, casting="same_kind")
    ints = xr.Dataset({"A": ("time", [1], {"units": "mV"})})
    with pytest.raises(ValueError, match="rescaling"):
        Simple.plan(ints, units={"U": "V"})


def test_rescale_working_precision_encoding_and_local_metadata():
    @dataset
    class Example:
        T = DTypeVar("T", "f")
        U = UnitVar("U")
        n = Dim()
        a = Array((n,), dtype=T, units=U, source="a")

    ds = xr.Dataset({"a": ("n", np.array([1e37], dtype="f4"), {"units": "km/s", "other": "kept"})})
    ds.a.encoding = {"dtype": "i2", "scale_factor": 0.2}
    out = Example.plan(ds, dtypes={"T": "f8"}, units={"U": "m/s"}).apply(ds)
    assert np.isfinite(out.a.values[0])
    np.testing.assert_allclose(out.a, 1e40, rtol=1e-6)
    assert out.a.attrs == {"units": "m/s", "other": "kept"}
    assert out.a.encoding == {}
    assert ds.a.encoding["dtype"] == "i2"


def test_open_compound_units_and_compatible_view():
    @dataset
    class Example:
        U = UnitVar("U")
        n = Dim()
        a = Array((n,), units=U, source="a")
        b = ArrayOf(a, units=U**2, source="b")
        s = ArrayOf(a, units=U.dimension, source="s")

    ds = xr.Dataset(
        {
            "a": ("n", [1.0], {"units": "km/s"}),
            "b": ("n", [1.0], {"units": "(km/s)**2"}),
            "s": ("n", [1.0], {"units": "m/s"}),
        }
    )
    out = Example.plan(ds, units={"U": "m/s"}).apply(ds)
    assert out.b.attrs["units"] == "(m/s)**2"
    np.testing.assert_allclose(out.b, [1e6])
    assert out.s.data is ds.s.data


def test_labeled_index_keeps_alignment():
    @dataset
    class Band:
        H = UnitVar("H", allowed=("Hz", "MHz"))
        x = Axis(units=H, source="frequency")

    ds = mixed_block()
    out = Band.plan(ds, units={"H": "Hz"}).apply(ds)
    np.testing.assert_array_equal(out.sel(frequency=1e9).DATA, ds.isel(frequency=1).DATA)
