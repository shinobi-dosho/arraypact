"""A symbolic dtype has one concrete binding per candidate, even across grids."""

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import xarray as xr

from ArrayPact import Array, ArrayOf, Axis, Dim, DTypeVar, Schema, dataset


def contract():
    @dataset
    class Samples:
        T = DTypeVar("T", kinds="c")
        t, a = Dim(), Dim()
        sigma = Array((t,), source="SIGMA", dtype=T.real)
        data = Array((t,), source="DATA", dtype=T)
        model = ArrayOf(data, source="MODEL", dtype=T)
        gains = Array((a,), source="GAINS", dtype=T)

    return Samples


def samples(dtype="c8"):
    return xr.Dataset(
        {
            "SIGMA": ("x", np.ones(3, np.empty(0, dtype).real.dtype)),
            "DATA": ("x", np.ones(3, dtype)),
            "MODEL": ("x", np.ones(3, dtype)),
            "GAINS": ("y", np.ones(2, dtype)),
        }
    )


def test_fresh_symbols_wire_equality_and_inert_references():
    T, other = DTypeVar("T", "c"), DTypeVar("T", "c")
    assert T != other
    assert T.real == T.real and T.real != other.real
    with pytest.raises(FrozenInstanceError):
        T.kinds = "i"
    spec = contract()
    doc = spec.to_json()
    assert json.loads(doc)["dtype_variables"] == {"T": {"kinds": "c"}}
    assert Schema.from_json(doc) == spec == contract()
    assert hash(spec) == hash(contract())
    with pytest.raises(ValueError, match="distinct dtype"):

        @dataset
        class Bad:
            t = Dim()
            x = Array((t,), dtype=T)
            y = Array((t,), dtype=other)


@pytest.mark.parametrize("dtype", ["c8", "c16", ">c8", ">c16"])
def test_repeated_direct_and_projected_bindings_in_either_order(dtype):
    schema = contract()
    ds = samples(dtype)
    for spec in schema, Schema(schema.roles[::-1]), Schema.from_json(schema.to_json()):
        report = spec.match(ds)
        view = report.bind()
        assert view.dtypes == {"T": np.dtype(dtype)}
        assert view["sigma"].dtype == np.empty(0, dtype).real.dtype
        assert report.project("data").bind().dtypes == view.dtypes
        assert report.project("sigma").bind().dtypes == {}
        with pytest.raises(TypeError):
            view.dtypes["T"] = np.dtype("c16")


def test_role_mismatches_never_promote_implicitly():
    spec = contract()
    for key, actual in [("MODEL", "c16"), ("GAINS", ">c16"), ("SIGMA", "f8"), ("DATA", "f4")]:
        ds = samples()
        ds[key] = (ds[key].dims, np.ones(ds[key].shape, actual))
        report = spec.match(ds)
        assert report.validation == "invalid"
        assert key in report.explain()
    assert spec.match(samples("c16")).bind().dtypes["T"] == np.dtype("c16")
    assert spec.match(samples("c8")).bind().dtypes["T"] == np.dtype("c8")


def test_real_is_not_inverted_even_when_referenced_first():
    T = DTypeVar("T", "fc")
    with pytest.raises(ValueError, match="direct dtype"):

        @dataset
        class Bad:
            t = Dim()
            x = Array((t,), dtype=T.real)

    with pytest.raises(ValueError, match="real projection"):
        _ = DTypeVar("I", kinds="i").real
    with pytest.raises(ValueError, match="incompatible dtype"):

        @dataset
        class Impossible:
            t = Dim()
            x = Array((t,), kinds="i", dtype=T)


def test_ambiguous_branches_and_projection_do_not_leak_an_anchor():
    @dataset
    class Choice:
        T = DTypeVar("T", "cf")
        t = Dim()
        sigma = Array((t,), source="S", dtype=T.real)
        x = Array((t,), source=("F", "C"), dtype=T)

    ds = xr.Dataset({k: ("t", np.ones(2, d)) for k, d in (("S", "f4"), ("F", "f4"), ("C", "c8"))})
    assert Choice.match(ds).resolution == "ambiguous"
    assert Choice.match(ds).project("sigma").bind().dtypes == {}
    ds["C"] = ds.C.astype("c16")
    assert Choice.match(ds).bind().dtypes == {"T": np.dtype("f4")}


def test_coordinate_and_array_use_one_unrelated_dtype_symbol():
    @dataset
    class Spectrum:
        F = DTypeVar("F", "f")
        channel = Axis(dtype=F, source="nu")
        scalar = Array((channel,), dtype=F, source="x")

    ds = xr.Dataset({"x": ("channel", [1.0])}, coords={"nu": ("channel", [1e9])})
    assert Schema.from_json(Spectrum.to_json()).match(ds).bind().dtypes["F"] == np.dtype("f8")
    assert Spectrum.match(ds.assign(x=ds.x.astype("f4"))).validation == "invalid"


@pytest.mark.parametrize("bad", ["projection", "definition", "link", "kind", "unknown", "unused"])
def test_bad_wire_types(bad):
    doc = json.loads(contract().to_json())
    if bad == "projection":
        doc["roles"][0]["dtype"]["part"] = "unsafe"
    if bad == "definition":
        del doc["dtype_variables"]["T"]
    if bad == "link":
        doc["roles"][2]["of"]["dtype"] = "same"
    if bad == "kind":
        doc["dtype_variables"]["T"]["kinds"] = "?"
    if bad == "unknown":
        doc["roles"][1]["dtype"]["symbol"] = "X"
    if bad == "unused":
        doc["dtype_variables"]["J"] = {"kinds": "c"}
    with pytest.raises(ValueError):
        Schema.from_json(json.dumps(doc))
