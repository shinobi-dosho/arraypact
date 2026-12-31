"""One observation over three independent xarray datasets, with no implicit alignment."""

import arraypact_radio as apr
import numpy as np
import xarray as xr

import arraypact as ap


@ap.dataset
class Catalogue:
    source = ap.Dim()
    positions = apr.Direction((source,), frame=apr.CelestialFrame())


@ap.dataset
class Image:
    frequency = apr.Frequency(source="nu")
    sky = apr.CelestialGrid(frame_key="reference_frame")
    pixels = ap.Array((frequency, sky), source="restored", kinds="f")


@ap.dataset
class Visibility:
    phase_centre = apr.Direction((), ra="phase_ra", dec="phase_dec", units="rad")
    row = ap.Dim()
    frequency = apr.Frequency(source="channel_freq")
    correlation = apr.Correlation(source="products", basis=apr.Linear())
    signal = ap.Array((row, frequency, correlation), source="DATA", kinds="c")


inputs = ap.bundle(catalogue=Catalogue, image=Image, visibility=Visibility)
r = ap.Refs(inputs)
Observation = inputs.share(
    frame=(r.catalogue.positions.frame, r.image.sky.frame, r.visibility.phase_centre.frame),
    frequency=(r.image.frequency, r.visibility.frequency),
)
ICRSObservation = Observation.refine(ap.Eq(ap.Refs(Observation).frame, apr.ICRS()))


def datasets():
    sky = {"frame": "ICRS", "units": "deg"}
    centre = {"frame": "ICRS", "units": "rad"}
    catalogue = xr.Dataset(
        coords={
            "ra": ("source", [12.5, 14.2], sky),
            "dec": ("source", [-30.0, -31.2], sky),
        }
    )
    image = xr.Dataset(
        {"restored": (("channel", "y", "x"), np.zeros((2, 8, 8)))},
        coords={"nu": ("channel", [100.0, 101.0], {"units": "MHz", "observer": "LSRK"})},
        attrs={"reference_frame": "ICRS"},
    )
    visibility = xr.Dataset(
        {"DATA": (("row", "chan", "corr"), np.zeros((3, 2, 2), dtype="complex64"))},
        coords={
            "phase_ra": ((), 0.2, centre),
            "phase_dec": ((), -0.5, centre),
            "channel_freq": ("chan", [1e8, 1.01e8], {"units": "Hz", "observer": "LSRK"}),
            "products": ("corr", ["XX", "YY"], {"basis": "linear"}),
        },
    )
    return {"catalogue": catalogue, "image": image, "visibility": visibility}


def main():
    data = datasets()
    contract = ap.Bundle.from_json(ICRSObservation.to_json())
    report = contract.match(**data)
    print(report.explain())
    bound = report.check_coordinates().bind()
    print("Common frame", bound.frame)
    print("Native units", [v.attrs["units"] for v in bound.frequency])
    print("Source coordinates", tuple(bound.catalogue["positions"]))
    print("Image shape", bound.image["pixels"].shape)
    print("Visibility shape", bound.visibility["signal"].shape)
    data["image"].nu.data[1] += 0.01
    mismatch = contract.match(**data).check_coordinates()
    assert mismatch.validation == "invalid"
    print(mismatch.explain())


if __name__ == "__main__":
    main()
