"""Exercise the authoring surface, value checks and selected consumer contracts."""

from dataclasses import FrozenInstanceError

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from arraypact_radio import (
    Baseline,
    FlagsOf,
    Frequency,
    JonesMatrix,
    Polarization,
    QuartiCalBlock,
    Time,
    Visibility,
    VisibilityArray,
    WeightsOf,
    frequency_hz,
    same_channel_centres,
    visibility_contract,
    visibility_group,
)
from dask.callbacks import Callback

from ArrayPact import Array, Axis, Dim, Schema, Values, dataset
from examples.science import ExplicitJones, solutions, unflagged_channel, visibilities


def test_authoring_reuses_identities_and_compiles_to_values():
    @dataset
    class GenericVis:
        time = Time()
        baseline = Baseline()
        frequency = Frequency()
        polarization = Polarization()
        signal = VisibilityArray(time, baseline, frequency, polarization)
        flag = FlagsOf(signal)
        weight = WeightsOf(signal)

    assert isinstance(GenericVis, Schema)
    assert GenericVis == Visibility
    assert hash(GenericVis) == hash(visibility_contract())
    assert GenericVis.with_sources(signal="custom") != GenericVis
    with pytest.raises(FrozenInstanceError):
        GenericVis.roles = ()
    with pytest.raises(ValueError, match="unknown array"):
        GenericVis.with_sources(typo="other")


def test_undeclared_fresh_axis_is_distinct_from_equal_declaration():
    with pytest.raises(ValueError, match="undeclared"):

        @dataset
        class Bad:
            frequency = Frequency()
            data = Array((Frequency(),), "c")

    axis = Polarization()
    signal = Array((axis,), "c")
    with pytest.raises(ValueError, match="axes of their signal"):
        FlagsOf(signal, shared_over=(Polarization(),))


def test_flags_cannot_silently_lose_an_axis():
    ds = visibilities()
    ds["FLAG"] = ds.FLAG.isel(polarization=0, drop=True)
    assert visibility_group().match(ds).validation == "invalid"
    gains = solutions()
    gains["gain_flags"] = xr.zeros_like(gains["gains"].real, dtype="i1")
    assert QuartiCalBlock.match(gains).validation == "invalid"


def test_shared_flag_changes_broadcasting_and_both_bind_original_arrays():
    vis, gs = visibilities(), solutions()
    tree = xr.DataTree.from_dict({"/K/0": gs})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        a = visibility_group().match(vis).check_coordinates().bind()
        b = QuartiCalBlock.match(tree["K/0"]).check_coordinates().bind()
        assert b.path == "/K/0"
        assert a["signal"].data is vis.VISIBILITY.data
        assert b["signal"].data is gs.gains.data
        assert a["flag"].dims == a["signal"].dims
        assert b["flag"].dims == b["signal"].dims[:-1]
        out, cal = unflagged_channel(a, 1), unflagged_channel(b, 1)
    assert tasks == []
    assert np.isnan(out.compute().values).sum() == 1
    assert np.isnan(cal.compute().values).sum() == 2


def test_only_coordinate_tasks_run_even_when_projection_hides_the_axis():
    calls = []

    @dask.delayed
    def centres():
        calls.append("frequency")
        return np.array([5.0, 3.0, 1.0])

    @dask.delayed
    def payload():
        raise AssertionError("unexpected payload read")

    @dataset
    class Spectrum:
        frequency = Frequency(source="nu")
        samples = Array((frequency,), "f", "x")

    data = da.from_delayed(payload(), (3,), dtype=float)
    nu = da.from_delayed(centres(), (3,), dtype=float)
    ds = xr.Dataset({"x": ("chan", data)}, coords={"nu": ("chan", nu, {"units": "MHz"})})
    report = Spectrum.match(ds).project("samples")
    assert calls == []
    assert report.pending_coordinates == ("frequency",)
    assert report.validation == "incomplete"
    with pytest.raises(ValueError, match="unchecked coordinates"):
        report.bind()
    checked = report.check_coordinates()
    assert checked.validation == "valid" and checked.resolution == "unique"
    assert checked.bind()["samples"].data is data
    assert checked.check_coordinates() is checked
    assert calls == ["frequency"]
    assert report.validation == "incomplete"


def test_generic_discovery_and_broken_reference():
    ds = visibilities()
    report = Visibility.match(ds).check_coordinates()
    assert report.validation == "valid" and report.resolution == "ambiguous"
    assert report.project("frequency").bind().dims["frequency"] == "frequency"
    ds.attrs["data_groups"]["base"]["flag"] = "BROKEN"
    assert visibility_group().match(ds).validation == "invalid"


def test_metadata_rejection_before_reading_coordinates():
    for attrs, expected in [
        ({"units": "m"}, "units"),
        ({"units": "MHz"}, "units"),
        ({"units": "Hz"}, "observer"),
        ({"units": "Hz", "observer": "lsrk"}, "observer"),
    ]:
        ds = visibilities()
        ds["frequency"].attrs = attrs
        result = visibility_group(observer="TOPO").match(ds)
        assert result.validation == "invalid"
        assert expected in result.explain()
        assert result.check_coordinates() is result


def test_no_unit_guess_for_unlabelled_gain_grid():
    ds = solutions()
    del ds.gain_freq.attrs["units"]
    assert QuartiCalBlock.match(ds).validation == "invalid"


def test_coordinate_evidence_can_resolve_ambiguous_candidates():
    @dataset
    class Band:
        spectral = Frequency()

    ds = xr.Dataset(
        coords={
            "nu1": ("ch", [10.0, 11.0, 12.0], {"units": "Hz"}),
            "nu2": ("ch", [10.0, 11.0, 11.0], {"units": "Hz"}),
        }
    )
    pending = Band.match(ds)
    assert len(pending.choice.confirmed) == 2
    view = pending.check_coordinates().bind()
    assert view["spectral"].name == "nu1" and view.dims["spectral"] == "ch"


@pytest.mark.parametrize("unit,expected", [("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9)])
def test_hertz_conversion_preserves_original(unit, expected):
    @dataset
    class Band:
        frequency = Frequency()

    ds = xr.Dataset(coords={"nu": ("channel", [1.0, 2.0], {"units": unit})})
    view = Band.match(ds).check_coordinates().bind()
    np.testing.assert_array_equal(frequency_hz(view), np.array([1.0, 2.0]) * expected)
    assert ds.nu.attrs["units"] == unit
    np.testing.assert_array_equal(ds.nu.to_numpy(), [1.0, 2.0])


@pytest.mark.parametrize(
    "values, expected",
    [
        ([4.0, 3.0, 2.0, 1.0], "valid"),
        ([4.0, 4.0, 2.0, 1.0], "indices 0, 1"),
        ([1.0, 2.0, 1.0, 3.0], "indices 1, 2"),
        ([0.0, 1.0, 2.0, 3.0], "positive"),
        ([1.0, 2.0, 3.0, np.inf], "finite"),
        ([1.0, 2.0, np.nan, 3.0], "finite"),
    ],
)
def test_frequency_value_rules(values, expected):
    ds = solutions().assign_coords(gain_freq=("gain_freq", values, {"units": "MHz"}))
    checked = QuartiCalBlock.match(ds).check_coordinates()
    if expected == "valid":
        assert checked.validation == "valid"
    else:
        assert checked.validation == "invalid"
        assert expected in checked.explain()


def test_physical_comparison_is_label_aware_and_does_not_align_or_permute():
    a = visibility_group().match(visibilities()).check_coordinates().bind()
    ds = solutions()
    b = QuartiCalBlock.match(ds).check_coordinates().bind()
    assert same_channel_centres(a, b)
    reverse = (
        QuartiCalBlock.match(ds.isel(gain_freq=slice(None, None, -1))).check_coordinates().bind()
    )
    assert not same_channel_centres(a, reverse)
    ds.gain_freq.attrs["observer"] = "lsrk"
    with pytest.raises(ValueError, match="observer mismatch"):
        same_channel_centres(a, QuartiCalBlock.match(ds).check_coordinates().bind())
    del ds.gain_freq.attrs["observer"]
    with pytest.raises(ValueError, match="explicit observer"):
        same_channel_centres(a, QuartiCalBlock.match(ds).check_coordinates().bind())


def test_jones_axes_have_independent_identities_and_exact_receptor_order():
    ds = xr.Dataset(
        {"J": (("chan", "out", "in"), np.ones((3, 2, 2), dtype="c8"))},
        coords={
            "nu": ("chan", [1.0, 2.0, 3.0], {"units": "GHz", "observer": "TOPO"}),
            "receptor_out": ("out", ["X", "Y"]),
            "receptor_in": ("in", ["X", "Y"]),
        },
    )
    view = ExplicitJones.match(ds).check_coordinates().bind()
    assert view.dims == {"frequency": "chan", "output": "out", "input_": "in"}
    assert ExplicitJones.match(ds.isel(out=[1, 0])).check_coordinates().validation == "invalid"
    with pytest.raises(ValueError, match="size 2"):
        JonesMatrix(output=Dim(size=3), input_=Dim(size=2))


def test_compiler_reusable_in_an_unrelated_domain():
    @dataset
    class Thermometer:
        depth = Axis(kinds="f", values=Values(order="decreasing"))
        temperature = Array((depth,), "f")

    ds = xr.Dataset({"reading": ("z", [20.0, 19.0])}, coords={"height": ("z", [2.0, 1.0])})
    assert Thermometer.match(ds).check_coordinates().bind()["temperature"].name == "reading"
