"""Two independent precision policies and a multiplicative unit plan."""

from arraypact_radio import FlagsOf, Frequency, UncertaintiesOf, Velocity, WeightsOf

from ArrayPact import Array, ArrayOf, Dim, DTypeVar, UnitVar, dataset

from .portable import mixed_block


@dataset
class Calibrated:
    T = DTypeVar("T", kinds="c")
    U = UnitVar("U", allowed=("mV", "V", "mV**2", "V**2", "mV**-2", "V**-2"))
    row, chan, corr = Dim(), Dim(), Dim()
    data = Array((row, chan, corr), dtype=T, units=U, source="DATA")
    model = ArrayOf(data, dtype=T, units=U, source="MODEL")
    sigma = UncertaintiesOf(data, shared_over=(chan,), dtype=T.real, source="SIGMA")
    variance = ArrayOf(sigma, dtype="same", units=U**2, source="VARIANCE")
    # This synthetic store explicitly declares inverse variances.
    weight = WeightsOf(data, dtype=T.real, units=U**-2, source="IVAR")
    flag = FlagsOf(data, source="FLAG")


@dataset
class Coordinates:
    F = DTypeVar("F", kinds="f")
    H = UnitVar("H", allowed=("Hz", "MHz"))
    S = UnitVar("S", allowed=("km/s", "m/s"))
    frequency = Frequency(dtype=F, units=H, source="frequency")
    velocity = Velocity(dtype=F, units=S, source="velocity", doppler_type="radio").on(frequency)


def main():
    ds = mixed_block()
    print(Calibrated.match(ds).explain())
    plan = Calibrated.plan(ds, dtypes={"T": "complex128"}, units={"U": "V"})
    print(plan.explain())
    out = plan.apply(ds)
    print("Output bindings", dict(Calibrated.match(out).bind().dtypes))
    plan = Coordinates.plan(out, dtypes={"F": "float64"}, units={"H": "Hz", "S": "m/s"})
    print(plan.explain())
    changed = plan.apply(out)
    print(Coordinates.match(changed).check_coordinates().explain())


if __name__ == "__main__":
    main()
