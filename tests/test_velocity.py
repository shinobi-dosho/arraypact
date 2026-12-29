"""Signed spectral coordinates, including two coordinates sharing one dimension."""

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from arraypact_radio import FlagsOf, Frequency, Velocity, velocity_mps

from ArrayPact import Array, Dim, Schema, dataset
from examples.portable import spectral_window
from examples.science import SpectralWindow


@pytest.mark.parametrize("units, factor", [("m/s", 1.0), ("km/s", 1000.0)])
@pytest.mark.parametrize("speed", [(-2.0, 0.0, 3.0), (3.0, 0.0, -2.0)])
def test_standalone_axis_and_conversion(units, factor, speed):
    @dataset
    class Spectrum:
        velocity = Velocity(observer="lsrk")
        intensity = Array((velocity,), "f")

    ds = xr.Dataset(
        {"flux": ("v", np.ones(3))},
        coords={"v": ("v", list(speed), {"units": units, "observer": "lsrk"})},
    )
    view = Spectrum.match(ds).check_coordinates().bind()
    assert view.dims["velocity"] == "v"
    np.testing.assert_allclose(velocity_mps(view), np.array(speed) * factor)
    np.testing.assert_array_equal(ds.v.to_numpy(), speed)
    assert ds.v.attrs["units"] == units


def test_auxiliary_coordinate_preserves_axis_identity_across_json():
    compiled = Schema.from_json(SpectralWindow.to_json())
    roles = {spec.role: spec for spec in compiled.roles}
    assert roles["frequency"].dims[0] is roles["velocity"].dims[0]
    report = compiled.match(spectral_window())
    assert report.validation == "incomplete"
    view = report.check_coordinates().bind()
    assert view.dims == {"frequency": "channel"}
    assert view["velocity"].dims == view["frequency"].dims == ("channel",)
    np.testing.assert_allclose(velocity_mps(view), [29979.2458, 0.0, -29979.2458])


def test_same_size_on_wrong_dimension_fails():
    ds = spectral_window()
    ds = ds.assign_coords(v=("another_channel", ds.v.to_numpy(), ds.v.attrs))
    report = SpectralWindow.match(ds)
    assert report.validation == "invalid"
    assert "another_channel" in report.explain()


@pytest.mark.parametrize(
    "metadata",
    [
        {"units": "Hz", "doppler_type": "radio"},
        {"units": "km/s", "doppler_type": "optical"},
        {"units": "km/s"},
        {"doppler_type": "radio"},
    ],
)
def test_velocity_metadata_checked_before_computing(metadata):
    ds = spectral_window()
    ds.v.attrs = metadata
    assert SpectralWindow.match(ds).validation == "invalid"


@pytest.mark.parametrize(
    "bad",
    [
        [1.0, 0.0, float("nan")],
        [1.0, 0.0, -np.inf],
        [1.0, 0.0, 0.0],
        [1.0, -1.0, 2.0],
    ],
)
def test_bad_velocity_rejected_even_after_projecting_to_frequency(bad):
    ds = spectral_window()
    ds = ds.assign_coords(v=("channel", bad, ds.v.attrs))
    report = SpectralWindow.match(ds).project("frequency")
    checked = report.check_coordinates()
    assert checked.validation == "invalid"
    assert "velocity" in checked.explain()


def test_deferred_velocity_checks_do_not_read_the_payload():
    calls = []

    @dask.delayed
    def speeds():
        calls.append("coord")
        return np.array([-1.0, 0.0, 1.0])

    @dask.delayed
    def data():
        raise AssertionError("unexpected payload read")

    @dataset
    class Cube:
        frequency = Frequency()
        velocity = Velocity(order="increasing").on(frequency)
        signal = Array((frequency,), "f")

    ds = xr.Dataset(
        {"image": ("ch", da.from_delayed(data(), (3,), dtype=float))},
        coords={
            "nu": ("ch", [101.0, 100.0, 99.0], {"units": "MHz"}),
            "speed": ("ch", da.from_delayed(speeds(), (3,), dtype=float), {"units": "m/s"}),
        },
    )
    report = Cube.match(ds)
    assert calls == []
    assert report.check_coordinates().bind()["signal"].dims == ("ch",)
    assert calls == ["coord"]


def test_invalid_declaration_and_undeclared_axis():
    with pytest.raises(ValueError, match="select units"):
        Velocity(units=("MHz",))
    with pytest.raises(ValueError, match="undeclared"):

        @dataset
        class Bad:
            velocity = Velocity().on(Dim())


@pytest.mark.parametrize(
    "dtype, valid", [("bool", True), ("int16", True), ("uint32", True), ("float32", False)]
)
def test_biu_is_a_set_of_numpy_dtype_kinds(dtype, valid):
    @dataset
    class Flagged:
        tick = Dim()
        signal = Array((tick,), "c")
        flag = FlagsOf(signal, kinds="biu")

    ds = xr.Dataset(
        {"data": ("t", np.ones(3, dtype="c8")), "flags": ("t", np.zeros(3, dtype=dtype))}
    )
    assert (Flagged.match(ds).validation == "valid") == valid
