"""Author a portable contract in Python using only generic declarations."""

from ArrayPact import Array, ArrayOf, Dim, UnitVar, dataset

from .portable import linked_block


@dataset
class Measurements:
    U = UnitVar("U", allowed=("mV", "V", "mV**2", "V**2"))
    row, chan, corr = Dim(), Dim(), Dim()
    data = Array((row, chan, corr), "c", units=U, source="DATA")
    flag = ArrayOf(data, kinds="bu", source="FLAG")
    sigma = ArrayOf(data, shared_over=(chan,), kinds="f", units=U, source="SIGMA")
    spectrum = ArrayOf(data, dtype="real", units=U.dimension, source="SIGMA_SPECTRUM")
    variance = ArrayOf(sigma, dtype="same", units=U**2, source="VARIANCE")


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
