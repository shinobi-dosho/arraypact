"""Selected consumer requirements for visibility and gain blocks, not full file specifications."""

from dataclasses import replace

from arraypact import Array, Axis, Dim, FromAttr, Key, Schema, Values, ValueVar, dataset

from .systems import CelestialGrid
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


def frequency_cube(*, bunit: str | None = None, frame: ValueVar | str | None = None) -> Schema:
    """A normalized floating image(chan, y, x) with frequency(chan) in Hz.

    Optionally require dataset attributes BUNIT and frame. The reader supplies
    the normalized view and retains responsibility for its sky mapping.
    """
    if bunit is not None and (not isinstance(bunit, str) or not bunit.strip()):
        raise ValueError("expected a nonempty BUNIT label")

    @dataset
    class Cube:
        frequency = replace(Frequency(source="frequency", units=("Hz",)), name="chan")
        y = Dim(name="y")
        x = Dim(name="x")
        if frame is not None:
            sky = CelestialGrid(dims=(y, x), frame=frame)
            image = Array((frequency, sky), source="image", kinds="f")
        else:
            image = Array((frequency, y, x), source="image", kinds="f")
        if bunit is not None:
            brightness = Key("BUNIT", (bunit,))

    return Cube


FrequencyCube = frequency_cube()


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
