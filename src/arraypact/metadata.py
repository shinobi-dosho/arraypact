"""Schema-local symbols for scalar attributes. Kinds are inert domain labels."""

from dataclasses import dataclass, field
from math import isfinite

Scalar = str | int | float | bool


def literal(value: object) -> tuple[type, Scalar]:
    """Preserve scalar types in comparisons, in particular True, 1 and 1.0."""
    # Include scalar subclasses that ordinary keys accept (e.g. NumPy strings).
    if isinstance(value, str):
        return str, value
    if isinstance(value, bool):
        return bool, value
    if isinstance(value, int):
        return int, value
    if isinstance(value, float) and isfinite(value):
        return float, value
    raise ValueError("expected a string, boolean, integer or finite float")


def _check_name(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("invalid value symbol name")


def _choices(kind, allowed):
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("expected a nonempty value kind")
    if not isinstance(allowed, tuple):
        raise TypeError("allowed values must be a tuple of scalar literals")
    return frozenset(map(literal, allowed))


@dataclass(frozen=True, eq=False, slots=True)
class ValueVar:
    """A fresh scalar metadata symbol shared by Key declarations.

    The class attribute supplies the name unless an explicit name is given.
    The kind labels a semantic domain. An empty allowed tuple leaves it open.
    """

    name: str | None = None
    kind: str = field(default="scalar", kw_only=True)
    allowed: tuple[Scalar, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if self.name is not None:
            _check_name(self.name)
        _choices(self.kind, self.allowed)


@dataclass(frozen=True, slots=True)
class ValueRule:
    """Portable definition of the value symbol referenced by a compiled Attr."""

    symbol: str
    kind: str = "scalar"
    allowed: tuple[Scalar, ...] = ()
    _choices: frozenset = field(init=False, repr=False)

    def __post_init__(self):
        _check_name(self.symbol)
        object.__setattr__(self, "_choices", _choices(self.kind, self.allowed))
