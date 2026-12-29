"""Tests for resolving named roles, scientific evidence and lazy array access."""

from dataclasses import replace

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from ArrayPact.matcher import DimRef
from ArrayPact.roles import Attr, Coord, FromAttr, Schema, Var
from examples.previous import (
    GainSolutions,
    Spectra,
    gain_block,
    unflagged_channel,
    visibility_block,
    visibility_group,
)


def test_ambiguity_is_relative_to_requested_roles():
    report = Spectra.match(visibility_block())
    assert (report.validation, report.resolution) == ("valid", "ambiguous")
    assert len(report.choice.confirmed) == 4
    with pytest.raises(ValueError, match="VISIBILITY_MODEL"):
        report.bind()
    view = report.project("frequency", "unit").bind()
    assert view["unit"] == "Hz"
    assert view.dims == {"spectral": "frequency"}
    with pytest.raises(KeyError):
        view["signal"]
    with pytest.raises(TypeError):
        view.dims["spectral"] = "another-axis"


def test_group_is_a_coherent_choice_and_names_are_indirect():
    ds = visibility_block().rename({"VISIBILITY_MODEL": "predict", "MODEL_FLAG": "mask"})
    ds.attrs["data_groups"]["model"].update(correlated_data="predict", flag="mask")
    model = visibility_group("model").match(ds).bind()
    assert model["signal"].data is ds["predict"].data
    assert model["flag"].data is ds["mask"].data
    assert model.sources["weight"] == ("data_vars", "WEIGHT")


@pytest.mark.parametrize("bad", ["missing", "frequency", None, ["VISIBILITY"]])
def test_bad_reference_cannot_be_replaced_by_other_compatible_signal(bad):
    ds = visibility_block()
    ds.attrs["data_groups"]["base"]["correlated_data"] = bad
    report = visibility_group("base").match(ds)
    assert report.validation == "invalid"
    assert "attrs['data_groups']['base']['correlated_data']" in report.explain()
    with pytest.raises(ValueError):
        report.project("frequency").bind()


def test_malformed_group_and_wrong_referenced_dtype():
    ds = visibility_block()
    assert visibility_group("absent").match(ds).validation == "invalid"
    ds.attrs["data_groups"]["base"]["correlated_data"] = "WEIGHT"
    report = visibility_group("base").match(ds)
    assert report.validation == "invalid"
    assert "dtype" in report.explain()


def test_auxiliary_coordinate_has_its_own_name_and_attribute_alias():
    ds = visibility_block().drop_vars(["VISIBILITY_MODEL", "MODEL_FLAG"])
    ds = ds.rename_dims({"frequency": "chan"}).rename_vars({"frequency": "nu"})
    ds["nu"].attrs = {"unit": "Hz"}
    ds = ds.assign_coords(delta=("chan", np.arange(4.0), {"units": "s"}))
    ds.attrs["unit"] = "ms"
    report = Schema(Spectra.roles[::-1]).match(ds)
    view = report.bind()
    assert view["frequency"].name == "nu"
    assert view.dims["spectral"] == "chan"
    assert view.sources["unit"] == ("coords", "nu", "attrs", "unit")
    assert view["unit"] == "Hz"
    assert unflagged_channel(view, 1).sizes == {"time": 2, "baseline_id": 3, "polarization": 2}


def test_shared_dimensions_reject_unrelated_frequency_and_wrong_namespace():
    ds = visibility_block().assign_coords(extra=("unrelated", np.arange(4.0), {"units": "Hz"}))
    ds["FAKE"] = ("frequency", np.arange(4.0), {"units": "Hz"})
    assert Spectra.match(ds).project("frequency").bind()["frequency"].name == "frequency"
    ds = ds.drop_vars("frequency")
    assert Spectra.match(ds).validation == "invalid"


def test_equal_attribute_values_with_different_keys_have_distinct_sources():
    ds = visibility_block()
    ds["frequency"].attrs["unit"] = "Hz"
    report = Spectra.match(ds)
    assert report.project("unit").resolution == "ambiguous"
    assert report.project("frequency").resolution == "unique"


def test_uncomputed_attributes_are_never_coerced():
    ds = visibility_block()
    ds["frequency"].attrs["units"] = da.ones(2)
    calls = []
    with Callback(pretask=lambda *args: calls.append(args[0])):
        assert Spectra.match(ds).validation == "invalid"
    assert calls == []


def test_same_operation_preserves_lazy_buffers_and_broadcasts_gain_flags():
    vis = visibility_block()
    gains = gain_block()
    tree = xr.DataTree.from_dict({"/G/0": gains})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        base = visibility_group("base").match(vis).bind()
        model = visibility_group("model").match(vis).bind()
        term = GainSolutions.match(tree["G/0"]).bind()
        assert base["signal"].data is vis["VISIBILITY"].data
        assert term["signal"].data is gains["gains"].data
        assert term.path == "/G/0"
        assert (term["term"], term["kind"]) == ("G", "complex")
        a, b, c = [unflagged_channel(v, 1) for v in (base, model, term)]
    assert tasks == []
    # Deliberately compute small slices only after the no-computation check.
    expected = np.ones((2, 3, 2), dtype="c8")
    expected[0, 1, 0] = np.nan
    np.testing.assert_allclose(a.compute().values, expected)
    np.testing.assert_allclose(b.compute().values, 3.0)
    expected = np.ones((2, 3, 1, 2), dtype="c8")
    expected[0, 1, 0, :] = np.nan
    np.testing.assert_allclose(c.compute().values, expected)


def test_unknown_size_alternative_blocks_unique_binding():
    x = da.arange(6)
    ds = xr.Dataset({"known": ("x", np.arange(3)), "unknown": ("y", x[x > 2])})
    result = Schema((Var("signal", (DimRef("i", size=3),)),)).match(ds)
    assert result.validation == "valid"
    assert result.resolution == "incomplete"
    with pytest.raises(ValueError, match="incomplete"):
        result.bind()


def test_report_keeps_checked_metadata_if_dataset_is_reassigned():
    ds = visibility_block()
    result = visibility_group("base").match(ds)
    data = ds["VISIBILITY"].data
    ds["frequency"].attrs.update(units="MHz")
    ds["VISIBILITY"] = ds["WEIGHT"]
    view = result.bind()
    assert view["unit"] == "Hz"
    assert view["signal"].data is data


def test_dataset_attr_and_variable_attr_are_independent():
    ds = gain_block()
    ds["gains"].attrs["TYPE"] = "array"
    schema = Schema((*GainSolutions.roles, Attr("array_kind", "TYPE", owner="signal")))
    view = schema.match(ds).bind()
    assert view["array_kind"] == "array" and view["kind"] == "complex"


def test_compilation_rejects_malformed_roles():
    signal, flag, *_ = Spectra.roles
    with pytest.raises(ValueError, match="duplicate"):
        Schema((signal, signal))
    with pytest.raises(ValueError, match="owner"):
        Schema((flag, Attr("units", "units", owner="signal")))
    with pytest.raises(ValueError):
        Schema((replace(signal, source=FromAttr(())),))
    with pytest.raises(ValueError):
        Schema((Coord("x", (), source=()),))


def test_inherited_index_coordinate_is_visible_at_child():
    ds = gain_block()
    root = xr.Dataset(coords={"gain_freq": ds.coords["gain_freq"]})
    child = ds.drop_vars("gain_freq")
    assert GainSolutions.match(child).validation == "invalid"
    tree = xr.DataTree.from_dict({"/": root, "/term": child})
    view = GainSolutions.match(tree["term"]).bind()
    xr.testing.assert_identical(view["frequency"], root.coords["gain_freq"])


def test_array_aliases_are_alternatives_without_priority():
    ds = visibility_block()
    role = Spectra.roles[0]
    names = ("VISIBILITY", "VISIBILITY_MODEL")
    for aliases in (names, names[::-1]):
        signal = Schema((replace(role, source=aliases),))
        assert signal.match(ds).resolution == "ambiguous"
        assert signal.match(ds.drop_vars("VISIBILITY")).bind()["signal"].name == "VISIBILITY_MODEL"
