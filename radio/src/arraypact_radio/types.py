"""Radio astronomy types. Constructors expand entirely to generic ArrayPact objects."""

from types import MappingProxyType
from typing import Literal

import numpy as np

from arraypact import (
    Array,
    ArrayOf,
    Axis,
    Bound,
    Dim,
    DTypeExpr,
    DTypeRelation,
    DTypeVar,
    Key,
    Order,
    Source,
    UnitExpr,
    UnitVar,
    Values,
    ValueVar,
)

from .systems import _SCALES, _SPECTRAL, _symbol

_TO_HZ = MappingProxyType({"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9})
_TO_MPS = MappingProxyType({"m/s": 1.0, "km/s": 1e3})


def _spectral_attrs(
    units: tuple[str, ...] | UnitVar, supported: tuple[str, ...], observer: str | None
) -> tuple[Key, ...]:
    if isinstance(units, UnitVar):
        units = units.spellings or supported
    if not isinstance(units, tuple) or not units or any(unit not in supported for unit in units):
        raise ValueError(f"select units from {supported}")
    attrs = (Key("units", units),)
    if observer is not None:
        if not isinstance(observer, str) or not observer.strip():
            raise ValueError("observer must be a nonempty label")
        attrs += (Key("observer", (observer,)),)
    return attrs


def Frequency(
    *,
    observer: str | None = None,
    frame: ValueVar | str | None = None,
    dtype: DTypeVar | DTypeExpr | None = None,
    units: tuple[str, ...] | UnitVar = tuple(_TO_HZ),
    order: Order | None = "either",
    source: Source = None,
) -> Axis:
    """Require positive, finite channel centres. Observer matching is literal when requested."""
    if frame is not None and observer is not None:
        raise ValueError("choose frame or observer")
    frame = None if frame is None else _symbol(frame, "spectral_frame", _SPECTRAL)
    attrs = _spectral_attrs(units, tuple(_TO_HZ), observer)
    return Axis(
        family="frequency",
        frame=frame,
        frame_key="observer" if frame else None,
        scales=tuple(_TO_HZ.items()),
        context=("observer",),
        kinds="f",
        source=source,
        dtype=dtype,
        units=units if isinstance(units, UnitVar) else None,
        attrs=attrs,
        values=Values(finite=True, positive=True, order=order),
    )


def Velocity(
    *,
    observer: str | None = None,
    frame: ValueVar | str | None = None,
    doppler_type: str | None = None,
    dtype: DTypeVar | DTypeExpr | None = None,
    units: tuple[str, ...] | UnitVar = tuple(_TO_MPS),
    order: Order | None = "either",
    source: Source = None,
) -> Axis:
    """A finite, signed spectral velocity vector in m/s or km/s.

    Import arraypact_radio as apr and use apr.Velocity(...).on(frequency)
    for a second coordinate on the frequency axis.
    Optional observer and Doppler labels constrain metadata literally. This verifies
    supplied velocities and does not derive them from channel frequencies.
    """
    if frame is not None and observer is not None:
        raise ValueError("choose frame or observer")
    frame = None if frame is None else _symbol(frame, "spectral_frame", _SPECTRAL)
    attrs = _spectral_attrs(units, tuple(_TO_MPS), observer)
    if doppler_type is not None:
        if not isinstance(doppler_type, str) or not doppler_type.strip():
            raise ValueError("doppler_type must be a nonempty label")
        attrs += (Key("doppler_type", (doppler_type,)),)
    return Axis(
        family="velocity",
        frame=frame,
        frame_key="observer" if frame else None,
        scales=tuple(_TO_MPS.items()),
        context=("observer", "doppler_type"),
        kinds="f",
        source=source,
        dtype=dtype,
        units=units if isinstance(units, UnitVar) else None,
        attrs=attrs,
        values=Values(finite=True, order=order),
    )


def Time(*, scale: ValueVar | str | None = None, source: Source = None) -> Axis:
    """A time coordinate expressed in seconds, optionally constrained to a scale."""
    attrs = (Key("units", ("s",)),)
    properties = ()
    if scale is not None:
        if isinstance(scale, str):
            if not scale.strip():
                raise ValueError("scale must be a nonempty label")
            scale = ValueVar(kind="time_scale", allowed=(scale,))
        attrs += (Key("scale", bind=_symbol(scale, "time_scale", _SCALES)),)
        properties = (("scale", "scale"),)
    return Axis(
        family="time",
        context=("scale",),
        properties=properties,
        kinds="f",
        source=source,
        attrs=attrs,
        values=Values(finite=True, order="increasing"),
    )


def Baseline(*, source: Source = None) -> Axis:
    """An integer baseline identifier per baseline."""
    return Axis(kinds="iu", source=source, values=Values(unique=True))


def Polarization(*, labels: tuple[str, ...] | None = None, source: Source = None) -> Axis:
    """Require unique string labels and optionally an exact correlation order."""
    return Axis(
        kinds="UT",
        source=source,
        size=None if labels is None else len(labels),
        values=Values(unique=True, labels=labels),
    )


def VisibilityArray(
    time: Dim,
    baseline: Dim,
    frequency: Dim,
    polarization: Dim,
    *,
    source: Source = None,
    units: UnitVar | None = None,
    dtype: DTypeVar | DTypeExpr | None = None,
) -> Array:
    """A complex visibility sample at each cell of this grid."""
    return Array((time, baseline, frequency, polarization), "c", source, units=units, dtype=dtype)


def GainArray(
    time: Dim,
    frequency: Dim,
    antenna: Dim,
    direction: Dim,
    correlation: Dim,
    *,
    source: Source = None,
    dtype: DTypeVar | DTypeExpr | None = None,
) -> Array:
    """A gain array with a single, flattened correlation axis."""
    return Array((time, frequency, antenna, direction, correlation), "c", source, dtype=dtype)


def JonesMatrix(
    *batch: Dim,
    output: Dim,
    input_: Dim,
    source: Source = None,
    dtype: DTypeVar | DTypeExpr | None = None,
) -> Array:
    """A complex 2 by 2 receptor matrix with explicit output and input axes."""
    if output.size != 2 or input_.size != 2:
        raise ValueError("JonesMatrix expects two receptor axes of size 2")
    return Array((*batch, output, input_), "c", source, dtype=dtype)


def FlagsOf(
    signal: Array, *, shared_over: tuple[Dim, ...] = (), source: Source = None, kinds: str = "bu"
) -> Array:
    """Derive flag axes, omitting only explicitly shared dimensions.

    Each character in kinds is one accepted NumPy dtype.kind. The default
    "bu" accepts booleans and unsigned integers. "biu" also accepts signed
    integers. The flags' numeric meaning is a separate consumer policy.
    """
    return ArrayOf(signal, shared_over=shared_over, kinds=kinds, source=source)


def UncertaintiesOf(
    signal: Array,
    *,
    shared_over: tuple[Dim, ...] = (),
    source: Source = None,
    units: Literal["same", "compatible"] | None = None,
    dtype: DTypeVar | DTypeExpr | DTypeRelation | None = None,
) -> Array:
    """Floating RMS uncertainties on the signal grid, optionally shared over selected axes.

    Inherit an explicit signal unit by default. With no signal unit declaration,
    only the structure and dtype are constrained. An explicit policy needs a
    concrete unit on the signal. A compatible unit can require rescaling.
    """
    if units not in (None, "same", "compatible"):
        raise ValueError("expected 'same' or 'compatible'")
    relation = signal.units
    if isinstance(relation, UnitExpr) and relation.mode != "same":
        raise ValueError("the signal must bind a concrete unit")
    if units is not None and relation is None:
        raise ValueError("an explicit uncertainty unit policy requires a signal unit")
    if units == "compatible":
        relation = relation.dimension
    return ArrayOf(
        signal, shared_over=shared_over, kinds="f", source=source, units=relation, dtype=dtype
    )


def WeightsOf(
    signal: Array,
    *,
    shared_over: tuple[Dim, ...] = (),
    source: Source = None,
    dtype: DTypeVar | DTypeExpr | DTypeRelation | None = None,
    units: UnitVar | UnitExpr | None = None,
) -> Array:
    """Floating weights with no implied normalization or statistical convention."""
    return ArrayOf(
        signal, shared_over=shared_over, kinds="f", source=source, dtype=dtype, units=units
    )


def frequency_hz(view: Bound, role: str = "frequency") -> np.ndarray:
    """Explicitly materialize the requested coordinate in Hz, leaving the input untouched."""
    unit = view[f"{role}.units"]
    if unit not in _TO_HZ:
        raise ValueError(f"unsupported frequency unit {unit!r}")
    return np.asarray(view[role].to_numpy(), dtype="float64") * _TO_HZ[unit]


def velocity_mps(view: Bound, role: str = "velocity") -> np.ndarray:
    """Read signed velocities in metres per second without changing the source."""
    unit = view[f"{role}.units"]
    if unit not in _TO_MPS:
        raise ValueError(f"unsupported velocity unit {unit!r}")
    return np.asarray(view[role].to_numpy(), dtype="float64") * _TO_MPS[unit]


def same_channel_centres(left: Bound, right: Bound, *, atol_hz: float = 0.0) -> bool:
    """Compare ordered numeric centres with the same declared observer label.

    No frame transformation, alignment, interpolation or time/position check is implied.
    """
    if not np.isfinite(atol_hz) or atol_hz < 0:
        raise ValueError("expected a finite non-negative tolerance in Hz")
    a, b = (v["frequency"].attrs.get("observer") for v in (left, right))
    if not all(isinstance(label, str) and label.strip() for label in (a, b)):
        raise ValueError("both frequency coordinates need an explicit observer label")
    if a != b:
        raise ValueError(f"observer mismatch: {a!r} and {b!r}")
    x, y = frequency_hz(left), frequency_hz(right)
    return x.shape == y.shape and bool(np.allclose(x, y, rtol=0.0, atol=atol_hz))
