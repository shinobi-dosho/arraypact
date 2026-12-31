"""Two independent precision policies and a multiplicative unit plan."""

import arraypact_radio as apr

import arraypact as ap

from .portable import mixed_block


@ap.dataset
class Calibrated:
    T = ap.DTypeVar("T", kinds="c")
    U = ap.UnitVar("U", allowed=ap.unit_family("V", prefixes=("m", ""), powers=(1, 2, -2)))
    row, chan, corr = ap.Dim(), ap.Dim(), ap.Dim()
    data = ap.Array((row, chan, corr), dtype=T, units=U, source="DATA")
    model = ap.ArrayOf(data, dtype=T, units=U, source="MODEL")
    sigma = apr.UncertaintiesOf(data, shared_over=(chan,), dtype=T.real, source="SIGMA")
    variance = ap.ArrayOf(sigma, dtype="same", units=U**2, source="VARIANCE")
    # This synthetic store explicitly declares inverse variances.
    weight = apr.WeightsOf(data, dtype=T.real, units=U**-2, source="IVAR")
    flag = apr.FlagsOf(data, source="FLAG")


@ap.dataset
class Coordinates:
    F = ap.DTypeVar("F", kinds="f")
    H = ap.UnitVar("H", allowed=("Hz", "MHz"))
    S = ap.UnitVar("S", allowed=("km/s", "m/s"))
    frequency = apr.Frequency(dtype=F, units=H, source="frequency")
    velocity = apr.Velocity(dtype=F, units=S, source="velocity", doppler_type="radio").on(frequency)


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
