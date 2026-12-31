"""Radio coordinate declarations compiled to portable core symbols and metadata."""

from itertools import product

import arraypact as ap
from arraypact import Auxiliary, Axis, Dim, Grid, Key, Values, ValueVar

_CELESTIAL = ("ICRS", "Galactic", "FK5", "FK5(J2000)")
_SPECTRAL = ("TOPO", "BARY", "LSRK")
_SCALES = ("UTC", "TAI")
_RECEPTORS = {"linear": ("X", "Y"), "circular": ("R", "L")}


def _symbol(value, kind, choices):
    if value is None:
        return ValueVar(kind=kind, allowed=choices)
    if isinstance(value, str):
        if value not in choices:
            raise ValueError(f"unsupported {kind}: {value!r}")
        return ValueVar(kind=kind, allowed=(value,))
    if not isinstance(value, ValueVar) or value.kind != kind:
        raise TypeError(f"expected a {kind} symbol or label")
    return value


def CelestialFrame(*, allowed: tuple[str, ...] = _CELESTIAL) -> ValueVar:
    """A shared celestial frame from the reader's normalized labels."""
    if not allowed or not all(isinstance(v, str) and v.strip() for v in allowed):
        raise ValueError("expected nonempty celestial frame labels")
    return _symbol(None, "celestial_frame", allowed)


def ICRS() -> ValueVar:
    """Require the ICRS label."""
    return _symbol("ICRS", "celestial_frame", _CELESTIAL)


def Galactic() -> ValueVar:
    """Require Galactic coordinates."""
    return _symbol("Galactic", "celestial_frame", _CELESTIAL)


def FK5(*, equinox: str | None = None) -> ValueVar:
    """Require FK5, optionally with a normalized equinox label such as FK5(J2000)."""
    if equinox is None:
        return _symbol("FK5", "celestial_frame", _CELESTIAL)
    if not isinstance(equinox, str) or not equinox.strip():
        raise ValueError("expected an equinox label")
    return ValueVar(kind="celestial_frame", allowed=(f"FK5({equinox})",))


def SpectralFrame() -> ValueVar:
    """An observer label shared by spectral coordinates."""
    return _symbol(None, "spectral_frame", _SPECTRAL)


def TOPO() -> ValueVar:
    """Require topocentric coordinates."""
    return _symbol("TOPO", "spectral_frame", _SPECTRAL)


def BARY() -> ValueVar:
    """Require barycentric coordinates."""
    return _symbol("BARY", "spectral_frame", _SPECTRAL)


def LSRK() -> ValueVar:
    """Require the kinematic local standard of rest."""
    return _symbol("LSRK", "spectral_frame", _SPECTRAL)


def TimeScale() -> ValueVar:
    """A shared time scale."""
    return _symbol(None, "time_scale", _SCALES)


def UTC() -> ValueVar:
    """Require UTC."""
    return _symbol("UTC", "time_scale", _SCALES)


def TAI() -> ValueVar:
    """Require TAI."""
    return _symbol("TAI", "time_scale", _SCALES)


def ITRF() -> ValueVar:
    """Require the ITRF label on terrestrial positions."""
    return ValueVar(kind="terrestrial_frame", allowed=("ITRF",))


def CelestialGrid(
    *,
    frame: ValueVar | str | None = None,
    dims: tuple[Dim, Dim] | None = None,
    frame_key: str | None = None,
) -> Grid:
    """Declare the ordered array domain (y, x) of a reader-owned sky mapping."""
    return Grid(
        dims=("y", "x") if dims is None else dims,
        labels=("y", "x"),
        components=("longitude", "latitude"),
        family="celestial",
        frame=_symbol(frame, "celestial_frame", _CELESTIAL),
        frame_key=frame_key,
    )


def _components(dims, family, components, sources, frame, units, frame_key):
    if not isinstance(units, str) or not units.strip():
        raise ValueError("expected a unit label")
    coords = tuple(
        Axis(source=s, kinds="f", frame=frame, frame_key=frame_key, attrs=(Key("units", (units,)),))
        for s in sources
    )
    return Auxiliary(dims, components, coords, family=family, frame=frame)


def Direction(
    dims: tuple[Dim, ...],
    *,
    frame: ValueVar | str | None = None,
    ra: str = "ra",
    dec: str = "dec",
    units: str = "deg",
    frame_key: str = "frame",
) -> Auxiliary:
    """A pair of angular coordinates over a scalar, vector or higher-rank domain."""
    return _components(
        dims,
        "direction",
        ("ra", "dec"),
        (ra, dec),
        _symbol(frame, "celestial_frame", _CELESTIAL),
        units,
        frame_key,
    )


def Position(
    dims: tuple[Dim, ...],
    *,
    frame: ValueVar | str = "ITRF",
    x: str = "x",
    y: str = "y",
    z: str = "z",
    units: str = "m",
    frame_key: str = "frame",
) -> Auxiliary:
    """Three terrestrial coordinate components on the same domain."""
    return _components(
        dims,
        "position",
        ("x", "y", "z"),
        (x, y, z),
        _symbol(frame, "terrestrial_frame", ("ITRF",)),
        units,
        frame_key,
    )


def UVW(
    dims: tuple[Dim, ...],
    *,
    frame: ValueVar | str | None = None,
    u: str = "u",
    v: str = "v",
    w: str = "w",
    units: str = "m",
    frame_key: str = "frame",
) -> Auxiliary:
    """Three supplied baseline components referred to a celestial frame."""
    return _components(
        dims,
        "uvw",
        ("u", "v", "w"),
        (u, v, w),
        _symbol(frame, "celestial_frame", _CELESTIAL),
        units,
        frame_key,
    )


def PolarizationBasis() -> ValueVar:
    """A basis symbol admitting linear or circular receptors."""
    return _symbol(None, "polarization_basis", tuple(_RECEPTORS))


def Linear() -> ValueVar:
    """A linear receptor basis."""
    return _symbol("linear", "polarization_basis", tuple(_RECEPTORS))


def Circular() -> ValueVar:
    """A circular receptor basis."""
    return _symbol("circular", "polarization_basis", tuple(_RECEPTORS))


def _categorical(family, labels, source, bases, vocabularies, size=None):
    keys = tuple(bases)
    rules = tuple(
        (case, vocabulary)
        for case, vocabulary in vocabularies
        if all(
            label in var.allowed or not var.allowed
            for label, var in zip(case, bases.values(), strict=True)
        )
    )
    if not rules:
        raise ValueError(f"no supported basis for {family}")
    if labels is not None:
        if not any(set(labels) <= set(v) for _, v in rules) or len(set(labels)) != len(labels):
            raise ValueError(f"incompatible {family} labels {labels!r}")
        if size is not None and len(labels) != size:
            raise ValueError(f"{family} needs {size} labels")
    return Axis(
        kinds="UT",
        source=source,
        size=len(labels) if labels is not None else size,
        family=family,
        attrs=tuple(Key(k, bind=v) for k, v in bases.items()),
        properties=tuple((k, k) for k in keys),
        context=keys,
        vocabularies=rules,
        values=Values(unique=True, labels=labels),
    )


def _basis(value):
    return _symbol(value, "polarization_basis", tuple(_RECEPTORS))


def Receptor(
    *,
    basis: ValueVar | str | None = None,
    labels: tuple[str, ...] | None = None,
    source: str | None = None,
) -> Axis:
    """Two distinct receptors, with an optional exact order."""
    return _categorical(
        "receptor",
        labels,
        source,
        {"basis": _basis(basis)},
        [((k,), v) for k, v in _RECEPTORS.items()],
        2,
    )


def Correlation(
    *,
    basis: ValueVar | str | tuple[ValueVar | str, ValueVar | str] | None = None,
    labels: tuple[str, ...] | None = None,
    source: str | None = None,
) -> Axis:
    """Ordered receptor products. A pair of basis symbols permits mixed feeds."""
    if isinstance(basis, tuple):
        if len(basis) != 2:
            raise ValueError("expected two receptor bases")
        bases = {"basis_left": _basis(basis[0]), "basis_right": _basis(basis[1])}
        cases = product(_RECEPTORS, repeat=2)
    else:
        bases = {"basis": _basis(basis)}
        cases = ((k,) for k in _RECEPTORS)
    return _categorical(
        "correlation",
        labels,
        source,
        bases,
        [
            (case, tuple(a + b for a, b in product(_RECEPTORS[case[0]], _RECEPTORS[case[-1]])))
            for case in cases
        ],
    )


def Stokes(*, labels: tuple[str, ...] | None = None, source: str | None = None) -> Axis:
    """An ordered subset of I, Q, U and V, independent of receptor basis."""
    return _categorical("stokes", labels, source, {}, [((), tuple("IQUV"))])


def Aligned(left, right, *, atol):
    """Check a pair in Hz, m/s or arcseconds, accepting a scalar or unit-bearing quantity."""
    unit = {"frequency": "Hz", "velocity": "m/s", "celestial": "arcsec"}.get(left.coordinate_family)
    if not unit:
        raise TypeError("expected spectral axes or celestial grids")
    if hasattr(atol, "to_value"):
        atol = float(atol.to_value(unit))
    return ap.Aligned(left, right, atol=atol)
