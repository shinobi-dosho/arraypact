"""Author a portable contract in Python using only generic declarations."""

import arraypact as ap

from .portable import linked_block


@ap.dataset
class Measurements:
    U = ap.UnitVar("U", allowed=("mV", "V", "mV**2", "V**2"))
    row, chan, corr = ap.Dim(), ap.Dim(), ap.Dim()
    data = ap.Array((row, chan, corr), "c", units=U, source="DATA")
    flag = ap.ArrayOf(data, kinds="bu", source="FLAG")
    sigma = ap.ArrayOf(data, shared_over=(chan,), kinds="f", units=U, source="SIGMA")
    spectrum = ap.ArrayOf(data, dtype="real", units=U.dimension, source="SIGMA_SPECTRUM")
    variance = ap.ArrayOf(sigma, dtype="same", units=U**2, source="VARIANCE")


def main():
    ds = linked_block()
    result = Measurements.match(ds)
    print(result.explain())
    view = result.bind()
    for name in view.sources:
        print(name, view[name].dims, view[name].dtype, view[name].attrs.get("units"))
    print("Factor from spectrum to data", view.unit_factor("spectrum", "data"))
    assert view["variance"].dims == ("row", "corr")
    assert view["spectrum"].dtype == "float32"
    # Restrict the real precision of the spectrum, while allowing any float for SIGMA.
    wrong = ds.assign(SIGMA_SPECTRUM=ds.SIGMA_SPECTRUM.astype("float64"))
    rejected = Measurements.match(wrong)
    print(rejected.explain())
    assert rejected.validation == "invalid"


if __name__ == "__main__":
    main()
