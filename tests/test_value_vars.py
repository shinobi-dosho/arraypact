"""Resolve shared metadata from the same candidate, with no array reads."""

import json
from dataclasses import FrozenInstanceError

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

import arraypact as ap


@ap.dataset
class Catalogue:
    frame = ap.ValueVar(kind="celestial_frame", allowed=("ICRS", "FK5"))
    system = ap.Key("RADESYS", bind=frame)
    source = ap.Dim()
    ra = ap.Axis(source="ra", attrs=(ap.Key("frame", bind=frame),)).on(source)
    dec = ap.Axis(source="dec", attrs=(ap.Key("frame", bind=frame),)).on(source)
    flux = ap.Array((source,), source="flux", attrs=(ap.Key("reference", bind=frame),))


def catalogue(frame="ICRS"):
    return xr.Dataset(
        {"flux": ("row", da.ones(2), {"reference": frame})},
        coords={
            "ra": ("row", da.arange(2), {"frame": frame}),
            "dec": ("row", da.arange(2), {"frame": frame}),
        },
        attrs={"RADESYS": frame},
    )


def test_shared_metadata_on_dataset_coordinates_and_payload_is_lazy_and_local():
    ds = catalogue()
    tree = xr.DataTree.from_dict({"/cat": ds})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        report = Catalogue.match(tree["cat"])
        assert report.validation == "valid" and not report.pending_coordinates
        view = report.bind()
        assert view.path == "/cat"
        assert view["system"] == view["ra.frame"] == view["flux.reference"] == "ICRS"
        assert view.symbols == {"frame": "ICRS"}
        assert view.sources["system"] == ("attrs", "RADESYS")
        assert view.sources["dec.frame"] == ("coords", "dec", "attrs", "frame")
        assert view.sources["flux.reference"] == ("data_vars", "flux", "attrs", "reference")
        assert report.project("dec.frame").bind().symbols == view.symbols
        assert report.project("flux").bind().symbols == {}
        assert Catalogue.match(catalogue("FK5")).bind().symbols == {"frame": "FK5"}
        with pytest.raises(TypeError):
            view.symbols["frame"] = "FK5"
        ds.attrs["RADESYS"] = da.ones(1)
        assert Catalogue.match(ds).validation == "invalid"
    assert not tasks


def test_conflict_reports_both_observations_and_preserves_snapshot():
    ds = catalogue()
    before = Catalogue.match(ds)
    ds.dec.attrs["frame"] = "FK5"
    assert before.bind().symbols == {"frame": "ICRS"}
    report = Catalogue.match(ds)
    assert report.validation == "invalid"
    for text in (
        "frame conflict",
        "attrs['RADESYS']",
        "coords['dec'].attrs['frame']",
        "FK5",
        "ICRS",
    ):
        assert text in report.explain()
    with pytest.raises(ValueError, match="conflict"):
        report.project("flux").bind()
    del ds.dec.attrs["frame"]
    assert "missing" in Catalogue.match(ds).explain()
    assert Catalogue.match(catalogue("GAL")).validation == "invalid"


def test_alias_and_candidate_search_backtracks_without_leaking_the_first_value():
    rule = ap.ValueRule("frame", "celestial_frame")
    schema = ap.Schema(
        (
            ap.Attr("system", ("first", "second"), bind=rule),
            ap.Var("pixels", (), source=("a", "b")),
            ap.Attr("reference", "ref", owner="pixels", bind=rule),
        )
    )
    ds = xr.Dataset(
        {"a": ((), 1, {"ref": "FK5"}), "b": ((), 2, {"ref": "ICRS"})},
        attrs={"first": "ICRS", "second": "FK5"},
    )
    assert schema.match(ds).resolution == "ambiguous"
    for spec in (schema, ap.Schema(schema.roles[::-1])):
        report = spec.with_sources(pixels="a").match(ds)
        assert report.bind().symbols == {"frame": "FK5"}
        assert report.bind().sources["system"] == ("attrs", "second")
    ds.attrs.update(first="FK5")
    report = schema.match(ds)
    assert report.resolution == "ambiguous"
    assert report.project("pixels").bind().symbols == {}


def test_deferred_checks_select_the_symbol_only_on_the_surviving_candidate():
    @ap.dataset
    class Spectrum:
        observer = ap.ValueVar(kind="observer")
        channel = ap.Axis(
            source=("a", "b"),
            attrs=(ap.Key("observer", bind=observer),),
            values=ap.Values(positive=True),
        )
        signal = ap.Array((channel,), source="data")

    ds = xr.Dataset(
        {"data": ("x", [1, 2])},
        coords={
            "a": ("x", [1, -2], {"observer": "TOPO"}),
            "b": ("x", [1, 2], {"observer": "LSRK"}),
        },
    )
    report = Spectrum.match(ds)
    assert report.validation == "incomplete"
    assert report.check_coordinates().bind().symbols == {"observer": "LSRK"}
    assert report.project("signal").check_coordinates().bind().symbols == {}


def test_local_and_shared_restrictions_are_conjunctive_and_fresh():
    @ap.dataset
    class Science:
        telescope = ap.ValueVar(kind="observatory", allowed=("VLA", "ALMA"))
        other = ap.ValueVar(kind="observatory", allowed=("VLA", "ALMA"))
        name = ap.Key("name", allowed=("ALMA", "SKA"), bind=telescope)
        reference = ap.Key("name2", bind=other)

    ds = xr.Dataset(attrs={"name": "ALMA", "name2": "VLA"})
    assert Science.match(ds).bind().symbols == {"telescope": "ALMA", "other": "VLA"}
    for bad in ("VLA", "SKA", None, ["ALMA"]):
        ds.attrs["name"] = bad
        assert Science.match(ds).validation == "invalid"


@pytest.mark.parametrize("value", [False, 0, 0.0, ""])
def test_falsy_values_are_evidence_and_keep_their_types(value):
    var = ap.ValueVar("v", allowed=(value,))

    @ap.dataset
    class Scalars:
        left = ap.Key("x", bind=var)
        right = ap.Key("y", bind=var)

    restored = ap.Schema.from_json(Scalars.to_json())
    assert restored == Scalars and hash(restored) == hash(Scalars)
    ds = xr.Dataset(attrs={"x": value, "y": value})
    bound = restored.match(ds).bind().symbols["v"]
    assert type(bound) is type(value) and bound == value
    for other in (False, 0, 0.0, "", float("inf"), float("nan")):
        if type(other) is not type(value) or other != value:
            ds.attrs.update(y=other)
            assert restored.match(ds).validation == "invalid"


def test_binding_uses_the_scalar_type_even_without_a_vocabulary():
    @ap.dataset
    class Shared:
        label = ap.ValueVar()
        x = ap.Key("x", bind=label)
        y = ap.Key("y", bind=label)

    fixed = ap.Schema((ap.Attr("x", "x", allowed=("ICRS",)), ap.Attr("y", "y", allowed=("ICRS",))))
    ds = xr.Dataset(attrs={"x": "ICRS", "y": np.str_("ICRS")})
    assert fixed.feeds(Shared).status == "guaranteed"
    assert fixed.match(ds).validation == Shared.match(ds).validation == "valid"
    for x, y in [(1, True), (1.0, 1), (float("inf"), float("inf"))]:
        assert Shared.match(xr.Dataset(attrs={"x": x, "y": y})).validation == "invalid"


def test_invalid_symbols_and_impossible_restrictions():
    x, y = ap.ValueVar("x"), ap.ValueVar("x")
    assert x != y
    with pytest.raises(FrozenInstanceError):
        x.name = "other"
    with pytest.raises(TypeError, match="ValueVar"):
        ap.Key("name", bind="x")
    with pytest.raises(ValueError, match="kind"):
        ap.ValueVar(kind="  ")
    with pytest.raises(ValueError, match="name"):
        ap.ValueVar("invalid symbol")
    with pytest.raises(TypeError, match="tuple"):
        ap.ValueVar(allowed=["x"])
    with pytest.raises(ValueError, match="finite"):
        ap.ValueVar(allowed=(float("nan"),))
    with pytest.raises(ValueError, match="unused"):

        @ap.dataset
        class Unused:
            frame = ap.ValueVar()

    with pytest.raises(ValueError, match="give it a name"):

        @ap.dataset
        class Anonymous:
            frame = ap.Key("name", bind=ap.ValueVar())

    with pytest.raises(ValueError, match="distinct"):

        @ap.dataset
        class Collision:
            left = ap.Key("a", bind=x)
            right = ap.Key("b", bind=y)

    with pytest.raises(ValueError, match="no allowed"):

        @ap.dataset
        class Impossible:
            left = ap.Key("a", ("A",), bind=x)
            right = ap.Key("b", ("B",), bind=x)

    with pytest.raises(ValueError, match="conflicting definitions"):
        ap.Schema(
            (
                ap.Attr("a", "a", bind=ap.ValueRule("x", "frame")),
                ap.Attr("b", "b", bind=ap.ValueRule("x", "basis")),
            )
        )


def test_shared_value_document_is_inert_and_stable_with_or_without_constraints():
    for schema in (Catalogue, Catalogue.refine(ap.Refs(Catalogue).source.size >= 2)):
        doc = json.loads(schema.to_json())
        assert doc["format"] == "arraypact/v6"
        assert doc["value_variables"] == {
            "frame": {"kind": "celestial_frame", "allowed": ["ICRS", "FK5"]}
        }
        restored = ap.Schema.from_json(schema.to_json())
        assert restored == schema and hash(restored) == hash(schema)
        assert restored.to_json() == schema.to_json()
        assert restored.match(catalogue()).bind().symbols["frame"] == "ICRS"
        assert restored.match(catalogue("wrong")).validation == "invalid"
    legacy = ap.Schema((ap.Attr("label", "name"),))
    doc = json.loads(legacy.to_json())
    assert doc["format"] == "arraypact/v1" and "bind" not in doc["roles"][0]
    doc["roles"][0]["bind"] = "frame"
    with pytest.raises(ValueError):
        ap.Schema.from_json(json.dumps(doc))


@pytest.mark.parametrize("bad", ["unknown", "unused", "empty", "type", "extra", "value", "array"])
def test_reject_invalid_wire_bindings(bad):
    doc = json.loads(Catalogue.to_json())
    values = doc["value_variables"]
    if bad == "unknown":
        doc["roles"][0]["bind"] = "missing"
    elif bad == "unused":
        values["other"] = values["frame"]
    elif bad == "empty":
        values.clear()
    elif bad == "type":
        values["frame"]["kind"] = 0
    elif bad == "extra":
        values["frame"]["callback"] = "something"
    elif bad == "value":
        values["frame"]["allowed"] = [{"value": "ICRS"}]
    else:
        doc["roles"][1]["bind"] = "frame"
    with pytest.raises((TypeError, ValueError)):
        ap.Schema.from_json(json.dumps(doc))


def test_compatibility_needs_equality_evidence_and_accounts_for_local_restrictions():
    a, b = ap.ValueRule("a", "frame"), ap.ValueRule("b", "frame")

    def schema(left, right, choices=()):
        return ap.Schema(
            (
                ap.Attr("x", "x", allowed=choices, bind=left),
                ap.Attr("y", "y", bind=right),
            )
        )

    common, independent = schema(a, a), schema(a, b)
    assert common.feeds(independent).status == "guaranteed"
    assert independent.feeds(common).status == "unknown"
    assert schema(b, b).feeds(common).status == "guaranteed"
    pinned = schema(a, a, ("ICRS",))
    required = ap.Schema((ap.Attr("y", "y", allowed=("ICRS",)),))
    assert pinned.feeds(required).status == "guaranteed"
    assert common.feeds(pinned).status == "unknown"
    assert schema(a, a, ("FK5",)).feeds(pinned).status == "disjoint"
    for value, expected in (("ICRS", "guaranteed"), ("FK5", "disjoint")):
        fixed = ap.Schema(
            (ap.Attr("x", "x", allowed=("ICRS",)), ap.Attr("y", "y", allowed=(value,)))
        )
        assert fixed.feeds(common).status == expected
    assert schema(ap.ValueRule("a", "basis"), b).feeds(independent).status == "unknown"


def test_conversion_rechecks_attribute_bindings_against_requested_unit_labels():
    @ap.dataset
    class Samples:
        unit = ap.ValueVar()
        U = ap.UnitVar("U", allowed=("V", "mV"))
        x = ap.Dim()
        data = ap.Array((x,), source="a", units=U, attrs=(ap.Key("units", bind=unit),))
        model = ap.ArrayOf(data, source="b", attrs=(ap.Key("units", bind=unit),))

    ds = xr.Dataset(
        {"a": ("x", np.ones(2), {"units": "mV"}), "b": ("x", np.ones(2), {"units": "V"})}
    )
    assert Samples.match(ds).validation == "invalid"
    plan = Samples.plan(ds, units={"U": "V"})
    replay = ap.ConversionPlan.from_json(plan.to_json(), ds)
    assert Samples.match(replay.apply(ds)).bind().symbols == {"unit": "V"}
    ds.b.attrs["units"] = "mV"
    with pytest.raises(ValueError, match="conflict"):
        plan.apply(ds)
