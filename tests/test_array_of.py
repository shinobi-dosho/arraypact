"""A linked array keeps a role relationship even after its axes are compiled."""

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import xarray as xr
from arraypact_radio import FlagsOf, UncertaintiesOf, WeightsOf
from dask.callbacks import Callback

from arraypact import Array, ArrayLink, ArrayOf, Dim, FromAttr, Schema, UnitVar, dataset
from examples.array_of import Measurements
from examples.portable import linked_block, load


def test_projection_is_ordered_and_defaults_are_independent():
    n, chan, corr = Dim(), Dim(), Dim()
    signal = Array((n, chan, corr), "c", source="DATA", units=UnitVar("U"))
    child = ArrayOf(signal, shared_over=(chan,))
    assert isinstance(child, Array)
    assert child.axes == (n, corr)
    assert child.source is None and child.units is None and child.kinds == ""
    assert ArrayOf(child, shared_over=(corr, n)).axes == ()
    assert signal.axes == (n, chan, corr)
    with pytest.raises(FrozenInstanceError):
        child.source = "alias"
    for missing in ((chan,), (Dim(),), (n, n), [n], ("corr",)):
        with pytest.raises(ValueError):
            ArrayOf(child, shared_over=missing)
    with pytest.raises(TypeError):
        ArrayOf(n)
    with pytest.raises(ValueError):
        ArrayOf(signal, dtype="cast")


def test_helpers_expand_to_generic_rules():
    n, c, U = Dim(), Dim(), UnitVar("U")
    data = Array((n, c), "c", units=U)
    assert FlagsOf(data) == ArrayOf(data, kinds="bu")
    assert WeightsOf(data, shared_over=(c,)) == ArrayOf(data, shared_over=(c,), kinds="f")
    assert UncertaintiesOf(data) == ArrayOf(data, kinds="f", units=U)
    assert UncertaintiesOf(data, units="compatible") == ArrayOf(data, kinds="f", units=U.dimension)


def test_parent_reference_is_by_identity_then_by_role_key():
    n = Dim()
    first, second = Array((n,), "c"), Array((n,), "c")
    assert first == second and first is not second

    @dataset
    class Pair:
        t = n
        a = first
        b = second
        extra = ArrayOf(second, dtype="same")

    assert Pair.roles[-1].of == ArrayLink("b", "same")
    with pytest.raises(ValueError, match="undeclared parent"):

        @dataset
        class Detached:
            t = n
            a = first
            extra = ArrayOf(second)

    with pytest.raises(ValueError, match="ambiguous parent"):

        @dataset
        class Duplicated:
            t = n
            a = b = first
            extra = ArrayOf(first)


def test_aliasing_even_if_role_filters_would_match_the_same_field():
    @dataset
    class FloatNoise:
        t = Dim()
        signal = Array((t,), "f", "A")
        noise = UncertaintiesOf(signal)

    ds = xr.Dataset({"A": ("i", [2.0])})
    result = FloatNoise.match(ds)
    assert result.validation == "invalid"
    assert "distinct variables" in result.explain()
    assert FloatNoise.with_sources(noise="A").match(ds).validation == "invalid"
    ds["B"] = ds.A
    # Different xarray keys are acceptable even if they share the same buffer.
    assert FloatNoise.match(ds).bind()["noise"].name == "B"


def test_siblings_cannot_reuse_a_variable_or_choose_by_accident():
    @dataset
    class Estimates:
        x = Dim()
        signal = Array((x,), "c", "A")
        weight = WeightsOf(signal)
        noise = UncertaintiesOf(signal)

    ds = xr.Dataset({"A": ("t", [1j]), "W": ("t", [1.0])})
    assert Estimates.match(ds).validation == "invalid"
    ds["S"] = ds.W
    report = Estimates.match(ds)
    assert report.validation == "valid" and report.resolution == "ambiguous"
    assert len(report.choice.confirmed) == 2
    assert report.project("signal").bind()["signal"].name == "A"
    with pytest.raises(ValueError, match="ambiguous"):
        report.bind()
    assert Estimates.with_sources(noise="S").match(ds).bind()["weight"].name == "W"


def test_distinctness_is_local_to_a_connected_family():
    @dataset
    class Independent:
        t = Dim()
        a = Array((t,), "c", "A")
        a_flags = ArrayOf(a, kinds="b", source="F")
        b = Array((t,), "c", "B")
        b_flags = ArrayOf(b, kinds="b", source="F")

    ds = xr.Dataset({"A": ("x", [1j]), "B": ("x", [2j]), "F": ("x", [False])})
    assert Independent.match(ds).resolution == "unique"


@pytest.mark.parametrize(
    ("relation", "parent", "child", "ok"),
    [
        ("same", "complex64", "complex64", True),
        ("same", "complex64", "complex128", False),
        ("real", "complex64", "float32", True),
        ("real", "complex64", "float64", False),
        ("real", "complex128", "float64", True),
        ("real", "float32", "float32", True),
        ("real", "int32", "float32", False),
        ("real", "complex64", "int32", False),
        ("real", ">c8", ">f4", True),
        ("real", ">c8", "<f4", False),
    ],
)
def test_observed_dtype_in_either_search_order(relation, parent, child, ok):
    @dataset
    class Linked:
        x = Dim()
        parent_role = Array((x,), source="P")
        child_role = ArrayOf(parent_role, source="Q", dtype=relation)

    ds = xr.Dataset({"P": ("x", np.ones(2, dtype=parent)), "Q": ("x", np.ones(2, dtype=child))})
    # 'child_role' sorts first for equal candidate counts. Two candidates
    # for the child force the search to bind its parent first instead.
    for spec in (Linked, Linked.with_sources(child_role=("Q", "missing"))):
        result = spec.match(ds)
        assert (result.validation == "valid") == ok
        if not ok:
            assert all(s in result.explain() for s in ("child_role", "parent_role", "P", "Q"))


def test_dtype_relation_filters_ambiguous_candidates_without_converting():
    @dataset
    class Linked:
        x = Dim()
        parent = Array((x,), "c", "A")
        child = ArrayOf(parent, dtype="real", source=("B", "C"))

    ds = xr.Dataset(
        {
            "A": ("x", np.ones(2, dtype="c8")),
            "B": ("x", np.ones(2, dtype="f4")),
            "C": ("x", np.ones(2, dtype="f8")),
        }
    )
    assert Linked.match(ds).bind()["child"].name == "B"
    ds["A"] = ds.A.astype("c16")
    assert Linked.match(ds).bind()["child"].name == "C"


def test_nested_projection_checks_units_and_precision_on_lazy_datatree():
    ds = linked_block().chunk({"row": 1})
    ds = ds.rename_vars({"DATA": "raw", "SIGMA": "rms"})
    ds.attrs["sources"] = {"input": "raw"}
    schema = load("measurements").with_sources(data=FromAttr(("sources", "input")), sigma="rms")
    tree = xr.DataTree.from_dict({"/obs": ds})
    calls = []
    with Callback(pretask=lambda *a: calls.append(a[0])):
        report = schema.match(tree["obs"])
        view = report.bind()
        assert view.path == "/obs" and view["variance"].dims == ("row", "corr")
        assert view["data"].data is ds.raw.data
        assert view["variance"].dtype == view["sigma"].dtype
        assert view.unit_factor("spectrum", "data") == 1000
        assert view.units["variance"].spelling == "mV**2"
        bad = ds.assign(VARIANCE=ds.VARIANCE.astype("float32"))
        assert schema.match(bad).project("data").validation == "invalid"
        bad = ds.copy(deep=False)
        bad.VARIANCE.attrs["units"] = "V**2"
        assert schema.match(bad).validation == "invalid"
        assert schema.with_sources(variance="raw").match(ds).validation == "invalid"
    assert calls == []


def test_linked_document_and_earlier_wire_formats():
    other = load("measurements")
    assert other == Measurements and hash(other) == hash(Measurements)
    assert other.to_json() == Measurements.to_json()
    assert Schema(other.roles[::-1]).match(linked_block()).resolution == "unique"
    roles = {s.role: s for s in other.roles}
    assert roles["sigma"].dims[1] is roles["data"].dims[2]
    assert roles["variance"].of.parent == "sigma"
    assert "arraypact_radio" not in other.to_json()
    for spec, version in [
        (Schema((replace(roles["data"], units=None),)), 1),
        (Schema((roles["data"],)), 2),
        (other, 3),
    ]:
        document = spec.to_json()
        assert json.loads(document)["format"] == f"arraypact/v{version}"
        assert Schema.from_json(document) == spec


@pytest.mark.parametrize(
    "invalid", ["cycle", "unknown", "self", "swapped", "new_axis", "dtype", "callback", "missing"]
)
def test_invalid_wire_relations(invalid):
    doc = json.loads(Measurements.to_json())
    roles = {r["role"]: r for r in doc["roles"]}
    sigma = roles["sigma"]
    if invalid == "cycle":
        sigma["of"]["parent"] = "variance"
    elif invalid == "unknown":
        sigma["of"]["parent"] = "phantom"
    elif invalid == "self":
        sigma["of"]["parent"] = "sigma"
    elif invalid == "swapped":
        sigma["dims"].reverse()
    elif invalid == "new_axis":
        roles["variance"]["dims"] = ["row", "chan", "corr"]
    elif invalid == "dtype":
        sigma["of"]["dtype"] = "anything"
    elif invalid == "callback":
        sigma["of"]["function"] = "arbitrary"
    elif invalid == "missing":
        del sigma["of"]["parent"]
    with pytest.raises(ValueError):
        Schema.from_json(json.dumps(doc))
