"""Validate signed velocities on the frequency axis of a DataTree node."""

import numpy as np
import xarray as xr
from arraypact_radio import Frequency, Velocity, velocity_mps

from ArrayPact import dataset


@dataset
class SpectralWindow:
    frequency = Frequency(source="nu")
    velocity = Velocity(source="speed", doppler_type="radio").on(frequency)


ds = xr.Dataset(
    coords={
        "nu": ("ch", [999.9, 1000.0, 1000.1], {"units": "MHz"}),
        "speed": ("ch", [29.9792458, 0.0, -29.9792458], {"units": "km/s", "doppler_type": "radio"}),
    }
)
tree = xr.DataTree.from_dict({"/scan/0": ds})
report = SpectralWindow.match(tree["scan/0"])
assert report.path == "/scan/0"
assert report.validation == "incomplete"
print("Pending coordinates", report.pending_coordinates)

view = report.check_coordinates().bind()
assert view["velocity"].dims == view["frequency"].dims == ("ch",)
np.testing.assert_allclose(velocity_mps(view), [29979.2458, 0.0, -29979.2458])
print("Velocity in m/s", velocity_mps(view))

bad = ds.assign_coords(speed=("ch", [29.9792458, 0.0, 0.0], ds.speed.attrs))
rejected = SpectralWindow.match(bad).check_coordinates()
assert rejected.validation == "invalid"
print(rejected.explain())
