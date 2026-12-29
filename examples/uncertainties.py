"""An MSv2-style consumer using the xarray order (row, channel, correlation)."""

from arraypact_radio import UncertaintiesOf

from ArrayPact import Array, Dim, UnitVar, dataset

from .portable import noise_block


def noise_schema(*, spectrum=True, compatible=False, allowed=()):
    """The consumer may additionally require the optional spectral column."""
    U = UnitVar("U", allowed=allowed)
    mode = "compatible" if compatible else "same"

    @dataset
    class Noise:
        row, chan, corr = Dim(name="row"), Dim(name="chan"), Dim(name="corr")
        data = Array((row, chan, corr), "c", source="DATA", units=U)
        sigma = UncertaintiesOf(data, shared_over=(chan,), source="SIGMA", units=mode)
        if spectrum:
            sigma_spectrum = UncertaintiesOf(data, source="SIGMA_SPECTRUM", units=mode)

    return Noise


def portable_noise():
    # Synthetic voltages only. Units in a real dataset depend on the producer.
    return noise_schema(compatible=True, allowed=("mV", "V", "uV"))


def main():
    ds = noise_block()
    view = noise_schema().match(ds).bind()
    for role in ("data", "sigma", "sigma_spectrum"):
        print(role, view[role].dims, view.units[role].spelling)
    ds["SIGMA"] = ds.SIGMA / 1000.0
    ds.SIGMA.attrs["units"] = "V"
    strict = noise_schema().match(ds)
    assert strict.validation == "invalid"
    print(strict.explain())
    view = portable_noise().match(ds).bind()
    print("Factor from SIGMA to DATA", view.unit_factor("sigma", "data"))
    assert view.unit_factor("sigma", "data") == 1000.0


if __name__ == "__main__":
    main()
