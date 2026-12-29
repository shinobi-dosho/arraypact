"""Selected consumer requirements for visibility and gain blocks, not full file specifications."""

from ArrayPact import Axis, FromAttr, Key, Schema, Values, dataset

from .types import (
    Baseline,
    FlagsOf,
    Frequency,
    GainArray,
    Polarization,
    Time,
    VisibilityArray,
    WeightsOf,
)


def visibility_contract(*, spectral_axis: Axis | None = None) -> Schema:
    """Inject an axis declaration while keeping every dependent array consistent."""

    @dataset
    class Visibility:
        time = Time()
        baseline = Baseline()
        frequency = spectral_axis if spectral_axis is not None else Frequency()
        polarization = Polarization()
        signal = VisibilityArray(time, baseline, frequency, polarization)
        flag = FlagsOf(signal)
        weight = WeightsOf(signal)

    return Visibility


Visibility = visibility_contract()


def visibility_group(group: str = "base", *, observer: str | None = None) -> Schema:
    """Bind an MSv4-style data group and require the frequency axis to use Hz."""

    def member(field: str) -> FromAttr:
        return FromAttr(("data_groups", group, field))

    spec = visibility_contract(spectral_axis=Frequency(units=("Hz",), observer=observer))
    return spec.with_sources(
        time="time",
        baseline="baseline_id",
        frequency="frequency",
        polarization="polarization",
        signal=member("correlated_data"),
        flag=member("flag"),
        weight=member("weight"),
    )


@dataset
class GainSolutions:
    """A labelled gain block. Frequency units must be supplied by the producer or adapter."""

    time = Axis(kinds="f", values=Values(finite=True, order="increasing"))
    frequency = Frequency()
    antenna = Axis(kinds="UT", values=Values(unique=True))
    direction = Axis(kinds="iu", values=Values(unique=True))
    correlation = Polarization()
    signal = GainArray(time, frequency, antenna, direction, correlation)
    flag = FlagsOf(signal, shared_over=(correlation,), kinds="biu")
    term = Key("NAME")
    kind = Key("TYPE")


QuartiCalBlock = GainSolutions.with_sources(
    time="gain_time",
    frequency="gain_freq",
    antenna="antenna",
    direction="direction",
    correlation="correlation",
    signal="gains",
    flag="gain_flags",
)
