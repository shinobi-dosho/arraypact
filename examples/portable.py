"""Read the exported contracts with only ArrayPact, xarray and NumPy."""

from pathlib import Path

import numpy as np
import xarray as xr

from ArrayPact import ConversionPlan, Schema


def load(name):
    source = Path(__file__).resolve().parents[1] / "schemas" / f"{name}.json"
    return Schema.from_json(source.read_text(encoding="utf-8"))


def spectral_window():
    """Synthetic channels and supplied radio velocities for a 1 GHz rest frequency."""
    return xr.Dataset(
        coords={
            "nu": ("channel", [999.9, 1000.0, 1000.1], {"units": "MHz", "observer": "lsrk"}),
            "v": (
                "channel",
                [29.9792458, 0.0, -29.9792458],
                {"units": "km/s", "doppler_type": "radio"},
            ),
        }
    )


def noise_block():
    """Both RMS columns in a synthetic row-based xarray view."""
    dims = ("row", "chan", "corr")
    shape = (2, 3, 2)
    return xr.Dataset(
        {
            "DATA": (dims, np.ones(shape, dtype="c8"), {"units": "mV"}),
            "SIGMA": (("row", "corr"), np.full((2, 2), 0.4, dtype="f4"), {"units": "mV"}),
            "SIGMA_SPECTRUM": (dims, np.full(shape, 0.4, dtype="f4"), {"units": "mV"}),
        }
    )


def linked_block():
    """Mixed precision and two scales, with one variance per row and correlation."""
    ds = noise_block()
    ds["FLAG"] = xr.zeros_like(ds.DATA, dtype=bool).drop_attrs()
    ds["SIGMA"] = ds.SIGMA.astype("float64")
    ds["SIGMA_SPECTRUM"] = ds.SIGMA_SPECTRUM / np.float32(1000.0)
    ds.SIGMA_SPECTRUM.attrs["units"] = "V"
    ds["VARIANCE"] = ds.SIGMA**2
    ds.VARIANCE.attrs["units"] = "mV**2"
    return ds


def mixed_block():
    """Synthetic voltages with mixed precision and auxiliary velocities."""
    ds = linked_block().drop_vars("SIGMA_SPECTRUM")
    ds["DATA"] = ds.DATA.copy(data=np.full(ds.DATA.shape, 2 + 3j, dtype="c8"))
    ds["MODEL"] = (ds.DATA.dims, np.full(ds.DATA.shape, 1.0 + 0.5j, dtype="c8"), {"units": "mV"})
    ds["IVAR"] = (ds.DATA.dims, np.full(ds.DATA.shape, 6.25, dtype="f4"), {"units": "mV**-2"})
    return ds.rename({"chan": "frequency"}).assign_coords(
        frequency=("frequency", [999.9, 1000.0, 1000.1], {"units": "MHz", "observer": "lsrk"}),
        velocity=(
            "frequency",
            np.array([29.9792458, 0.0, -29.9792458], dtype="f4"),
            {"units": "km/s", "doppler_type": "radio"},
        ),
    )


def main():
    centres = [1e9, 1.01e9]
    vis_dims = ("time", "baseline_id", "frequency", "polarization")
    shape = (1, 1, 2, 2)
    vis = xr.Dataset(
        {
            "V": (vis_dims, np.ones(shape, dtype="c8")),
            "F": (vis_dims, np.zeros(shape, dtype="u1")),
            "W": (vis_dims, np.ones(shape, dtype="f4")),
        },
        coords={
            "time": ("time", [0.0], {"units": "s"}),
            "baseline_id": [0],
            "frequency": ("frequency", centres, {"units": "Hz", "observer": "TOPO"}),
            "polarization": ["XX", "YY"],
        },
        attrs={"data_groups": {"base": {"correlated_data": "V", "flag": "F", "weight": "W"}}},
    )
    cell = ("gain_time", "gain_freq", "antenna", "direction")
    gains = xr.Dataset(
        {
            "gains": ((*cell, "correlation"), np.ones((1, 2, 1, 1, 2), dtype="c8")),
            "gain_flags": (cell, np.zeros((1, 2, 1, 1), dtype="i1")),
        },
        coords={
            "gain_time": [0.0],
            "gain_freq": ("gain_freq", [1000.0, 1010.0], {"units": "MHz"}),
            "antenna": ["A"],
            "direction": [0],
            "correlation": ["XX", "YY"],
        },
        attrs={"NAME": "G", "TYPE": "complex"},
    )
    jones = xr.Dataset(
        {"J": (("chan", "out", "in"), np.ones((2, 2, 2), dtype="c8"))},
        coords={
            "nu": ("chan", centres, {"units": "Hz", "observer": "TOPO"}),
            "receptor_out": ("out", ["X", "Y"]),
            "receptor_in": ("in", ["X", "Y"]),
        },
    )
    for name, ds in (
        ("visibility", vis),
        ("gains", gains),
        ("jones", jones),
        ("spectral_window", spectral_window()),
    ):
        result = load(name).match(ds).check_coordinates()
        print(name, result.validation, dict(result.bind().dims))
    noise = noise_block()
    noise["SIGMA"] = noise.SIGMA / 1000.0
    noise.SIGMA.attrs["units"] = "V"
    view = load("noise").match(noise).bind()
    assert view.unit_factor("sigma", "data") == 1000.0
    print("noise", dict(view.dims), view.unit_factor("sigma", "data"))
    linked = load("measurements")
    ds = linked_block()
    view = linked.match(ds).bind()
    assert view.unit_factor("spectrum", "data") == 1000.0
    assert view["variance"].dims == ("row", "corr")
    wrong = ds.assign(VARIANCE=ds.VARIANCE.astype("float32"))
    assert linked.match(wrong).validation == "invalid"
    print("measurements", dict(view.dims), view["variance"].dtype)
    ds = mixed_block()
    path = Path(__file__).resolve().parents[1] / "schemas" / "convert.plan.json"
    plan = ConversionPlan.from_json(path.read_text(encoding="utf-8"), ds)
    assert plan.schema == load("calibrated")
    out = plan.apply(ds)
    print("conversion", len(plan.steps), dict(plan.schema.match(out).bind().dtypes))
    assert out.DATA.dtype == "complex128" and out.IVAR.attrs["units"] == "V**-2"
    np.testing.assert_allclose(out.IVAR, 6250000.0)
    axes = load("coordinates")
    coord_plan = axes.plan(out, dtypes={"F": "float64"}, units={"H": "Hz", "S": "m/s"})
    aligned = coord_plan.apply(out)
    assert axes.match(aligned).check_coordinates().bind()["velocity.units"] == "m/s"
    bad = gains.assign_coords(gain_freq=("gain_freq", [1000.0, 1000.0], {"units": "MHz"}))
    assert load("gains").match(bad).check_coordinates().validation == "invalid"


if __name__ == "__main__":
    main()
