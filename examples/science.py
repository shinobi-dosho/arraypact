"""Demonstrate radio profiles. Run with `uv run python -m examples.science`."""

import numpy as np
import xarray as xr
from arraypact_radio import (
    Frequency,
    JonesMatrix,
    Polarization,
    QuartiCalBlock,
    Velocity,
    frequency_hz,
    same_channel_centres,
    velocity_mps,
    visibility_group,
)

from ArrayPact import Bound, dataset

from .portable import spectral_window
from .previous import gain_block, visibility_block


@dataset
class SpectralWindow:
    """Frequency and signed radial velocity share one channel dimension."""

    frequency = Frequency()
    velocity = Velocity(doppler_type="radio").on(frequency)


@dataset
class ExplicitJones:
    """The two receptor axes have the same labels but different identities."""

    frequency = Frequency(observer="TOPO", source="nu")
    output = Polarization(labels=("X", "Y"), source="receptor_out")
    input_ = Polarization(labels=("X", "Y"), source="receptor_in")
    matrix = JonesMatrix(frequency, output=output, input_=input_, source="J")


def visibilities():
    ds = visibility_block()
    ds = ds.assign_coords(
        frequency=(
            "frequency",
            np.array([1000.0, 1010.0, 1020.0, 1030.0]) * 1e6,
            {"units": "Hz", "observer": "TOPO"},
        ),
        baseline_id=("baseline_id", [1, 2, 3]),
        polarization=("polarization", ["XX", "YY"]),
    )
    return ds


def solutions():
    """This synthetic producer supplies units and observer metadata explicitly."""
    return gain_block().assign_coords(
        gain_time=("gain_time", [0.0, 1.0]),
        gain_freq=(
            "gain_freq",
            [1000.0, 1010.0, 1020.0, 1030.0],
            {"units": "MHz", "observer": "TOPO"},
        ),
        antenna=("antenna", ["A1", "A2", "A3"]),
        direction=("direction", [0]),
        correlation=("correlation", ["XX", "YY"]),
    )


def unflagged_channel(view: Bound, index: int) -> xr.DataArray:
    """Both example products define zero as unflagged."""
    select = {view.dims["frequency"]: index}
    return view["signal"].isel(select).where(view["flag"].isel(select) == 0)


def main():
    window = SpectralWindow.match(spectral_window()).check_coordinates().bind()
    print("spectral coordinates", window["frequency"].dims, window["velocity"].dims)
    print("velocity in m/s", velocity_mps(window))
    tree = xr.DataTree.from_dict({"/G/0": solutions()})
    reports = [
        visibility_group(observer="TOPO").match(visibilities()),
        QuartiCalBlock.match(tree["G/0"]),
    ]
    for report in reports:
        print(report.path, report.validation, "pending", report.pending_coordinates)
    vis, gains = [report.check_coordinates().bind() for report in reports]
    for view in (vis, gains):
        print(view.path, "signal", view["signal"].dims, "flag", view["flag"].dims)
        print("channel centres in Hz", frequency_hz(view))
        print("lazy unflagged channel", unflagged_channel(view, 1).dims)
    print("equal labelled centres", same_channel_centres(vis, gains))
    invalid = solutions().assign_coords(
        gain_freq=(
            "gain_freq",
            [1000.0, 1010.0, 1010.0, 1030.0],
            {"units": "MHz", "observer": "TOPO"},
        )
    )
    print("duplicate channel example")
    print(QuartiCalBlock.match(invalid).check_coordinates().explain())


if __name__ == "__main__":
    main()
