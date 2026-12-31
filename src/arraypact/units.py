"""Bind concrete units and physical dimensions without reading array values."""

import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cache, lru_cache
from math import isfinite
from pathlib import Path
from typing import Literal

Mode = Literal["same", "compatible"]
Dimension = tuple[tuple[str, int], ...]

# Case-sensitive prefix symbols in spectral-si.txt, plus the unprefixed spelling.
_PREFIXES = ("", "p", "n", "u", "µ", "m", "c", "k", "M", "G", "T")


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
    """Bind a unit to a fresh symbol shared by one or more roles.

    Use ``UnitVar("U", base="V", prefixes=("m", ""))`` for millivolts and
    volts. The compiler adds the powers used by roles such as ``U**2``.
    Prefixes change the scale of one quantity. Frequency, redshift and
    velocity need separate declarations even when they share an axis.
    Expressing a baseline in wavelengths requires the observing wavelength.

    Args:
        name: Symbol used for binding and conversion targets.
        allowed: Exact spellings for an irregular vocabulary, such as
            ``("V", "W/A")``. Include all required powered spellings.
            Mutually exclusive with ``base``.
        base: Unit spelling such as ``"Hz"`` or ``"m/s"``. Omit both
            ``base`` and ``allowed`` for an open vocabulary.
        prefixes: Nonempty tuple of case-sensitive prefix symbols. Requires
            ``base``. Include ``""`` for the unprefixed spelling. Omitting
            ``prefixes`` keeps only the base.

    Compiling a closed vocabulary requires Pint. Matching an exported
    closed table uses exact spellings and needs only the core package.
    See :ref:`unit-prefixes` for binding and conversion examples.
    """

    name: str
    allowed: tuple[str, ...] = ()
    base: str | None = field(default=None, kw_only=True)
    prefixes: tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("expected a unit variable name")
        if not isinstance(self.allowed, tuple) or any(
            not isinstance(v, str) or not v.strip() for v in self.allowed
        ):
            raise ValueError("allowed units must be a tuple of spellings")

        if self.base is None:
            if self.prefixes is not None:
                raise ValueError("unit prefixes require a base")
        elif not isinstance(self.base, str) or not self.base.strip():
            raise ValueError("expected a nonempty base unit")
        elif self.allowed:
            raise ValueError("choose either base or allowed units")
        if self.prefixes is not None and (
            not isinstance(self.prefixes, tuple)
            or not self.prefixes
            or any(not isinstance(p, str) or p not in _PREFIXES for p in self.prefixes)
        ):
            raise ValueError(f"expected a nonempty tuple of unit prefixes from {_PREFIXES!r}")

    @property
    def spellings(self) -> tuple[str, ...]:
        """Declared spellings before role powers, or an empty tuple for an open vocabulary."""
        if self.base is None:
            return self.allowed
        return tuple(prefix + self.base for prefix in self.prefixes or ("",))

    def _table(self, powers: set[int]) -> tuple[Unit, ...]:
        spellings = set(self.spellings)
        if self.base is not None:
            parse_unit(self.base)
            spellings.update(_power_spelling(s, power) for s in self.spellings for power in powers)
        return tuple(parse_unit(s) for s in sorted(spellings))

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
    if type(power) is not int or not 1 <= abs(power) <= 99:
        raise ValueError("expected a nonzero unit power between -99 and 99")


def _power_spelling(text: str, power: int) -> str:
    if power == 1:
        return text
    if not text.isalpha() and not re.fullmatch(r"\([^()]+\)", text):
        text = f"({text})"
    return f"{text}**{power}"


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
