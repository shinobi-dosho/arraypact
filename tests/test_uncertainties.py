"""Check symbolic identities, scale, physical dimensions and MSv2-style roles."""

import json
from dataclasses import FrozenInstanceError

import pytest
import xarray as xr
from arraypact_radio import UncertaintiesOf, WeightsOf
from dask.callbacks import Callback

from arraypact import Array, Dim, Schema, UnitVar, dataset
from examples.portable import load, noise_block
from examples.uncertainties import noise_schema, portable_noise


def test_signal_and_two_shapes_on_a_tree_stay_lazy():
    ds = noise_block().chunk({"row": 1})
    tree = xr.DataTree.from_dict({"/obs/main": ds})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        view = noise_schema().match(tree["obs/main"]).bind()
        assert view.path == "/obs/main"
        assert view["sigma"].dims == ("row", "corr")
        assert view["sigma_spectrum"].dims == view["data"].dims == ("row", "chan", "corr")
        assert view["sigma"].data is ds.SIGMA.data
        assert view.units["sigma"].spelling == "mV"
        assert view.unit_factor("sigma_spectrum", "data") == 1
        with pytest.raises(TypeError):
            view.units["x"] = view.units["data"]
    assert not tasks


def test_spectral_column_optional_only_when_consumer_allows_it():
    ds = noise_block().drop_vars("SIGMA_SPECTRUM")
    assert noise_schema(spectrum=False).match(ds).validation == "valid"
    assert noise_schema().match(ds).validation == "invalid"
    ds["SIGMA_SPECTRUM"] = ds.SIGMA
    assert noise_schema().match(ds).validation == "invalid"


@pytest.mark.parametrize("wrong", ["different_axis", "transpose", "complex", "integer", "extra"])
def test_malformed_sigma(wrong):
    ds = noise_block()
    ds["SIGMA"] = {
        "different_axis": ds.SIGMA.rename({"corr": "unrelated"}),
        "transpose": ds.SIGMA.transpose(),
        "complex": ds.SIGMA.astype("c8"),
        "integer": ds.SIGMA.astype("i4"),
        "extra": ds.SIGMA_SPECTRUM,
    }[wrong]
    assert noise_schema().match(ds).validation == "invalid"


def test_strict_vs_compatible_and_no_rewriting():
    ds = noise_block()
    ds.SIGMA.attrs["units"] = "V"
    result = noise_schema().match(ds)
    assert result.validation == "invalid"
    assert all(s in result.explain() for s in ("scale", "SIGMA", "DATA", "'V'", "'mV'"))
    view = noise_schema(compatible=True).match(ds).bind()
    assert view.unit_factor("sigma", "data") == 1000
    assert view.unit_factor("data", "sigma") == 0.001
    assert view["sigma"].attrs["units"] == "V"
    assert view["sigma"].data is ds.SIGMA.data
    ds.SIGMA.attrs["units"] = "A"
    bad = noise_schema(compatible=True).match(ds).project("data")
    assert bad.validation == "invalid" and "physical dimension" in bad.explain()


def test_default_unit_and_compatibility_with_the_same_declaration():
    @dataset
    class Block:
        U = UnitVar("U")
        r, f, c = Dim(), Dim(), Dim()
        data = Array((r, f, c), "c", "DATA", units=U)
        sigma = UncertaintiesOf(data, shared_over=(f,), source="SIGMA")
        spectrum = UncertaintiesOf(data, units="compatible", source="SIGMA_SPECTRUM")

    ds = noise_block()
    ds.SIGMA_SPECTRUM.attrs["units"] = "V"
    assert Block.match(ds).bind().unit_factor("spectrum", "data") == 1000
    ds.SIGMA.attrs["units"] = "V"
    assert Block.match(ds).validation == "invalid"


@pytest.mark.parametrize("unit", [None, "", " ", 1, ["V"], "unknown_token", "mV-", "V//", "V**0.1"])
def test_explicit_binding_needs_known_metadata(unit):
    ds = noise_block()
    ds.SIGMA.attrs["units"] = unit
    assert noise_schema(compatible=True).match(ds).validation == "invalid"


def test_silent_unit_inference_is_avoided():
    ds = noise_block()
    del ds.SIGMA.attrs["units"]
    assert noise_schema(compatible=True).match(ds).validation == "invalid"
    row, chan, corr = Dim(), Dim(), Dim()
    signal = Array((row, chan, corr), "c", source="DATA")
    assert UncertaintiesOf(signal).units is None
    with pytest.raises(ValueError, match="signal unit"):
        UncertaintiesOf(signal, units="compatible")
    for make in (UncertaintiesOf, WeightsOf):
        assert make(signal, shared_over=(chan,)).axes == (row, corr)
        with pytest.raises(ValueError, match="distinct"):
            make(signal, shared_over=(chan, chan))
        with pytest.raises(ValueError, match="axes of their signal"):
            make(signal, shared_over=(Dim(),))


def test_one_symbol_many_relations_and_units_of_inverse_variance():
    U = UnitVar("U")

    @dataset
    class Example:
        n = Dim()
        noise = Array((n,), "f", "s", units=U.dimension)
        variance = Array((n,), "f", "var", units=U**2)
        inverse = Array((n,), "f", "ivar", units=U**-2)
        data = Array((n,), "c", "x", units=U)
        also = Array((n,), "f", "v", units=U)

    def sample(units):
        return ("n", [1.0], {"units": units})

    ds = xr.Dataset(
        {
            "s": sample("mV"),
            "var": sample("V**2"),
            "ivar": sample("V**-2"),
            "x": ("n", [1j], {"units": "W/A"}),
            "v": sample("V"),
        }
    )
    restored = Schema.from_json(Example.to_json())
    assert restored == Example
    for schema in (restored, Schema(Example.roles[::-1])):
        view = schema.match(ds).bind()
        assert view.unit_factor("noise", "data") == 0.001
        with pytest.raises(ValueError, match="incompatible"):
            view.unit_factor("noise", "variance")
    ds.ivar.attrs["units"] = "mV**-2"
    assert "scale" in Example.match(ds).explain()
    ds.ivar.attrs["units"] = "V**2"
    assert "physical dimension" in Example.match(ds).explain()


def test_aliases_angle_distinction_and_missing_anchor():
    U = UnitVar("U")

    @dataset
    class Same:
        x = Dim()
        first = Array((x,), "f", "a", units=U)
        other = UncertaintiesOf(first, source="b")

    ds = xr.Dataset({"a": ("x", [1.0], {"units": "Hz"}), "b": ("x", [1.0], {"units": "1/s"})})
    assert Same.match(ds).validation == "valid"
    ds.b.attrs["units"] = "rad/s"
    assert Same.match(ds).validation == "invalid"
    with pytest.raises(ValueError, match="missing concrete"):

        @dataset
        class Missing:
            x = Dim()
            data = Array((x,), "f", units=U.dimension)


def test_equal_names_do_not_silently_merge_symbols():
    first, other = UnitVar("U"), UnitVar("U")
    assert first != other
    with pytest.raises(FrozenInstanceError):
        first.name = "unknown"
    with pytest.raises(ValueError, match="distinct unit symbols"):

        @dataset
        class Bad:
            i = Dim()
            x = Array((i,), units=first)
            y = Array((i,), units=other)

    assert portable_noise() == portable_noise()


def test_unit_constraints_filter_candidates_before_resolution():
    ds = noise_block()
    ds["alternate"] = ds.SIGMA.copy()
    ds.alternate.attrs["units"] = "V"
    options = {"sigma": ("alternate", "SIGMA")}
    strict = noise_schema().with_sources(**options)
    assert strict.match(ds).bind()["sigma"].name == "SIGMA"
    relaxed = noise_schema(compatible=True).with_sources(**options)
    assert relaxed.match(ds).resolution == "ambiguous"
    assert relaxed.match(ds).project("data").bind().units["data"].spelling == "mV"
    ds.DATA.attrs["units"] = "V"
    ds.SIGMA_SPECTRUM.attrs["units"] = "V"
    assert strict.match(ds).bind()["sigma"].name == "alternate"


def test_portable_units_frozen_vocabulary_and_core_codec():
    restored = load("noise")
    assert restored == portable_noise() and hash(restored) == hash(portable_noise())
    assert restored == noise_schema(compatible=True, allowed=("uV", "V", "mV", "V"))
    assert restored.roles[0].units.table is restored.roles[1].units.table
    assert restored.to_json() == portable_noise().to_json()
    ds = noise_block()
    ds.SIGMA.attrs["units"] = "uV"
    assert restored.match(ds).bind().unit_factor("sigma", "data") == 0.001
    ds.SIGMA.attrs["units"] = "kV"
    assert restored.match(ds).validation == "invalid"
    assert noise_schema(compatible=True).match(ds).validation == "valid"


@pytest.mark.parametrize(
    "bad", ["mode", "symbol", "power", "scale", "table", "registry", "version"]
)
def test_malformed_wire_unit_rule(bad):
    doc = json.loads(portable_noise().to_json())
    rule = doc["roles"][0]["units"]
    if bad == "mode":
        rule["mode"] = "skip"
    elif bad == "symbol":
        rule["symbol"] = "other"
    elif bad == "power":
        rule["power"] = True
    elif bad == "scale":
        doc["unit_variables"]["U"]["units"]["V"]["scale"] = "NaN"
    elif bad == "table":
        doc["unit_variables"]["U"]["units"] = {}
    elif bad == "registry":
        doc["unit_variables"]["U"] = {"registry": "unknown"}
    elif bad == "version":
        doc["format"] = "arraypact/v1"
    with pytest.raises(ValueError):
        Schema.from_json(json.dumps(doc))


def test_compound_dimensional_identity():
    ds = noise_block()
    ds.DATA.attrs["units"] = "W/(m**2*Hz)"
    ds.SIGMA.attrs["units"] = "kg/s**2"
    ds.SIGMA_SPECTRUM.attrs["units"] = "W/m**2/Hz"
    view = noise_schema().match(ds).bind()
    assert view.unit_factor("sigma", "data") == 1.0
