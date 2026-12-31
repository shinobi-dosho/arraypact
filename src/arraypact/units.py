"""Bind concrete units and physical dimensions without reading array values."""

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import cache, lru_cache
from math import isfinite
from pathlib import Path
from typing import Literal

Mode = Literal["same", "compatible"]
Dimension = tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Unit:
    """The original spelling, base dimensions and scale in the chosen registry."""

    spelling: str
    dimension: Dimension
    scale: Decimal

    def __post_init__(self):
        if not isinstance(self.spelling, str) or not self.spelling.strip():
            raise ValueError("expected a unit spelling")
        if (
            not self.scale.is_finite()
            or self.scale <= 0
            or not -9999 <= self.scale.adjusted() <= 9999
        ):
            raise ValueError("expected a positive finite scale within range")
        if (
            any(
                not isinstance(k, str) or not k or type(v) is not int or not v
                for k, v in self.dimension
            )
            or tuple(sorted(dict(self.dimension).items())) != self.dimension
        ):
            raise ValueError("invalid physical dimension")

    def factor_to(self, target: "Unit") -> float:
        if self.dimension != target.dimension:
            raise ValueError(f"incompatible units {self.spelling!r} and {target.spelling!r}")
        factor = float(self.scale / target.scale)
        if not isfinite(factor) or factor == 0.0:
            raise OverflowError("unit scale ratio is outside floating point range")
        return factor


@cache
def _registry():
    try:
        from pint import UnitRegistry
    except ImportError as exc:
        raise ImportError("Open unit vocabularies require arraypact[units]") from exc
    path = Path(__file__).with_name("spectral-si.txt")
    return UnitRegistry(str(path), non_int_type=Decimal)


@lru_cache(maxsize=512)
def parse_unit(text: str) -> Unit:
    """Small multiplicative SI profile with explicit operators and integer powers."""
    registry = _registry()
    from pint.errors import PintError

    # Keep the accepted metadata grammar deliberately small.
    atom = r"(?:1|[a-zA-Zµμ]+)(?:(?:\*\*|\^)-?[0-9]{1,2})?"
    group = rf"(?:{atom}|\({atom}(?:[*/]{atom})*\)(?:(?:\*\*|\^)-?[0-9]{{1,2}})?)"
    if len(text) > 128 or not re.fullmatch(rf"{group}(?:[*/]{group})*", text):
        raise ValueError(f"unsupported unit expression {text!r}")
    try:
        unit = registry.Unit(text)
        scale = Decimal(registry.Quantity(1, unit).to_base_units().magnitude)
        dim = tuple(sorted((k, int(v)) for k, v in unit.dimensionality.items() if v))
        return Unit(text, dim, scale)
    except (PintError, ArithmeticError, TypeError, ValueError) as e:
        raise ValueError(f"invalid unit {text!r}") from e


@dataclass(frozen=True, eq=False, slots=True)
class UnitVar:
    """Fresh symbol. Supplying allowed spellings compiles a portable lookup table."""

    name: str
    allowed: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("expected a unit variable name")
        if not isinstance(self.allowed, tuple) or any(
            not isinstance(v, str) or not v.strip() for v in self.allowed
        ):
            raise ValueError("allowed units must be a tuple of spellings")

    @property
    def dimension(self) -> "UnitExpr":
        return UnitExpr(self, "compatible")

    def __pow__(self, power: int) -> "UnitExpr":
        return UnitExpr(self, "same", power)


@dataclass(frozen=True, slots=True)
class UnitExpr:
    variable: UnitVar
    mode: Mode = "same"
    power: int = 1

    @property
    def dimension(self) -> "UnitExpr":
        return UnitExpr(self.variable, "compatible", self.power)

    def __pow__(self, power: int) -> "UnitExpr":
        if type(power) is not int:
            raise TypeError("expected an integer power")
        return UnitExpr(self.variable, self.mode, self.power * power)

    def __post_init__(self):
        if not isinstance(self.variable, UnitVar):
            raise TypeError("expected a unit variable")
        _check_relation(self.mode, self.power)


def _check_relation(mode, power):
    if mode not in ("same", "compatible"):
        raise ValueError("invalid unit comparison")
    _check_power(power)


def _check_power(power: int) -> None:
    if type(power) is not int or not 1 <= abs(power) <= 99:
        raise ValueError("expected a nonzero unit power between -99 and 99")


def _power_spelling(text: str, power: int) -> str:
    if power == 1:
        return text
    term = text if text.isalpha() else f"({text})"
    return f"{term}**{power}"


def unit_family(
    base: str, *, prefixes: tuple[str, ...] = ("",), powers: tuple[int, ...] = (1,)
) -> tuple[str, ...]:
    """Generate exact unit spellings for the ``allowed`` tuple of a ``UnitVar``.

    A family starts with one base spelling. At a fixed power, changing the
    prefix changes the scale by a constant factor. A shared scientific use
    or coordinate axis alone does not make two units part of one family.
    Frequency, redshift and velocity need separate declarations. Expressing
    a baseline in wavelengths also requires the observing wavelength.

    Args:
        base: Unit spelling such as ``"Hz"`` or ``"m/s"``.
        prefixes: Nonempty tuple of prefixes to prepend to the base.
            Include ``""`` to keep the unprefixed spelling. The default keeps
            only that spelling.
        powers: Nonempty tuple of nonzero integers from -99 to 99. The
            default ``(1,)`` leaves each spelling unchanged. Other powers
            apply to the entire prefixed expression.

    Returns:
        A tuple in power order, then prefix order. The helper generates
        strings without loading Pint. Schema compilation checks the spellings
        against the unit profile. Matching requires an exact table entry.

    Examples:
        >>> import arraypact as ap
        >>> ap.unit_family("Hz", prefixes=("", "k", "M", "G"))
        ('Hz', 'kHz', 'MHz', 'GHz')
        >>> ap.unit_family("m/s", prefixes=("", "k"), powers=(1, 2))
        ('m/s', 'km/s', '(m/s)**2', '(km/s)**2')

    See :ref:`unit-families` for binding and conversion examples.
    """
    if not isinstance(base, str) or not base.strip():
        raise ValueError("expected a nonempty base unit")
    if (
        not isinstance(prefixes, tuple)
        or not prefixes
        or any(not isinstance(p, str) or (p and not p.isalpha()) for p in prefixes)
    ):
        raise ValueError("prefixes must be a nonempty tuple of unit prefixes")
    if not isinstance(powers, tuple) or not powers:
        raise ValueError("powers must be a nonempty tuple of unit powers")
    for power in powers:
        _check_power(power)
    return tuple(_power_spelling(prefix + base, power) for power in powers for prefix in prefixes)


@dataclass(frozen=True, slots=True)
class UnitRule:
    """Compiled relation. A missing table selects the optional runtime parser."""

    symbol: str
    mode: Mode = "same"
    power: int = 1
    table: tuple[Unit, ...] = ()

    def __post_init__(self):
        if not isinstance(self.symbol, str) or not self.symbol.isidentifier():
            raise ValueError("invalid unit symbol")
        _check_relation(self.mode, self.power)
        if not isinstance(self.table, tuple) or not all(isinstance(u, Unit) for u in self.table):
            raise TypeError("expected an immutable unit table")
        names = tuple(u.spelling for u in self.table)
        if tuple(sorted(set(names))) != names:
            raise ValueError("expected unique sorted unit spellings")

    @property
    def binds(self):
        return self.mode == "same" and self.power == 1

    def read(self, text: object) -> Unit:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected explicit string metadata in attrs['units']")
        if not self.table:
            return parse_unit(text)
        for unit in self.table:
            if unit.spelling == text:
                return unit
        raise ValueError(f"unit {text!r} outside the vocabulary of {self.symbol}")

    def check(self, observed: Unit, reference: Unit):
        dimension = tuple((k, n * self.power) for k, n in reference.dimension)
        if observed.dimension != dimension:
            raise ValueError("incompatible physical dimension")
        if self.mode == "same" and observed.scale != reference.scale**self.power:
            raise ValueError("different unit scale")
