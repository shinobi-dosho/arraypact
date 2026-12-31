"""Scoped authoring and the closed, data-only language of compiled requirements."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .dtypes import real_dtype
from .matcher import DimRef

if TYPE_CHECKING:
    from .bundle import Bundle, _Fixed, _Reference
    from .metadata import Scalar, ValueVar
    from .roles import Schema, Var

# Integer literals are leaves. All other nodes are tagged tuples of immutable operands.
_NUMERIC = ("size", "integer")
_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "eq": operator.eq,
    "ge": operator.ge,
    "gt": operator.gt,
}


@dataclass(frozen=True, eq=False)
class Refs:
    """A scope for references to schema roles and axes, or to bundle members and shares.

    Use attribute access for ordinary names, role(name) for collisions and dim(name)
    for dimensions without a coordinate. Reuse one scope within each expression.
    """

    schema: Schema | Bundle

    def __getitem__(self, name: str) -> _Role | _Axis | _Reference:
        return self.__getattr__(name)

    def role(self, name: str) -> _Role:
        """Select an array or coordinate by logical role name."""
        from .roles import Var

        for spec in self.schema.roles:
            if isinstance(spec, Var) and spec.role == name:
                return _Role(self, spec)
        raise ValueError(f"unknown array role {name!r}")

    def dim(self, name: str) -> _Axis:
        """Select a fixed axis by its schema key, independent of its physical name."""
        from .roles import Var

        for spec in self.schema.roles:
            if isinstance(spec, Var):
                for dim in spec.dims:
                    if isinstance(dim, DimRef) and dim.key == name:
                        return _Axis(self, name)
        raise ValueError(f"unknown dimension {name!r}")

    def __getattr__(self, name: str) -> _Role | _Axis | _Reference:
        if name.startswith("_"):
            raise AttributeError(name)
        if hasattr(self.schema, "_reference"):
            return self.schema._reference(name)
        if any(s.role == name for s in self.schema.roles):
            return self.role(name)
        return self.dim(name)


@dataclass(frozen=True)
class _Axis:
    scope: Refs
    key: str

    @property
    def size(self) -> Expr:
        return Expr(self.scope, ("size", self.key))


@dataclass(frozen=True)
class _Role:
    scope: Refs
    spec: Var

    @property
    def size(self) -> Expr:
        if len(self.spec.dims) != 1 or not isinstance(self.spec.dims[0], DimRef):
            raise TypeError("size requires a single fixed axis. Use dim(name) for other arrays")
        return self.scope.dim(self.spec.dims[0].key).size

    @property
    def dtype(self) -> Expr:
        return Expr(self.scope, ("dtype", self.spec.role))

    @property
    def unit(self) -> Expr:
        return Expr(self.scope, ("unit", self.spec.role))


def sort(scope: Refs, term: tuple | int) -> str:
    """Check arity, scope, operand types and literal domains, including on JSON input."""
    from .roles import Coord

    if type(term) is int:
        return "size" if term >= 0 else "integer"
    if type(term) is not tuple or not term or type(term[0]) is not str:
        raise TypeError("expected a tagged expression or integer literal")
    op, *args = term
    if op == "size" and len(args) == 1 and type(args[0]) is str:
        scope.dim(args[0])
        return "size"
    if op in ("dtype", "unit", "order") and args and type(args[0]) is str:
        spec = scope.role(args[0]).spec
        if op == "order" and len(args) == 2 and args[1] in ("increasing", "decreasing"):
            if (
                not isinstance(spec, Coord)
                or len(spec.dims) != 1
                or not isinstance(spec.dims[0], DimRef)
            ):
                raise TypeError("ordering requires a one-dimensional coordinate")
            kinds = spec.field(spec.role).kinds
            if not kinds or not set(kinds) <= set("fiu"):
                raise TypeError("ordering requires a declared real numeric coordinate")
            return "predicate"
        if op in ("unit", "dtype") and len(args) == 1:
            if op == "unit" and spec.units is None:
                raise TypeError(f"{spec.role} requires a unit declaration")
            return op
    if op in ("real", "dimension") and len(args) == 1:
        t = sort(scope, args[0])
        if op == "dimension" and t == "unit":
            return "dimension"
        if op == "real" and t == "dtype":
            if args[0][0] == "dtype":
                spec = scope.role(args[0][1]).spec
                kinds = spec.field(spec.role).kinds
                if kinds and not set(kinds).intersection("fc"):
                    raise TypeError("real requires a floating or complex dtype")
            return "dtype"
    if len(args) == 2:
        left, right = args
        a = sort(scope, left)
        if op == "power":
            if (
                a != "unit"
                or left[0] != "unit"
                or type(right) is not int
                or not 1 <= abs(right) <= 99
            ):
                raise TypeError("expected a declared unit and a nonzero integer power in [-99, 99]")
            return "unit"
        if op in ("ceildiv", "floordiv", "exactdiv", "divisible"):
            if a not in _NUMERIC or type(right) is not int or right < 1:
                raise TypeError(
                    f"{op} requires an integer expression and a positive literal divisor"
                )
            return "predicate" if op == "divisible" else a
        b = sort(scope, right)
        if op in ("all", "any") and a == b == "predicate":
            return "predicate"
        if op == "eq" and a == b and a in ("dtype", "unit", "dimension"):
            return "predicate"
        if a in _NUMERIC and b in _NUMERIC:
            if op in ("eq", "ge", "gt"):
                return "predicate"
            if op in ("add", "sub", "mul"):
                return "size" if a == b == "size" and op != "sub" else "integer"
    raise TypeError(f"invalid operands or unknown operation {op!r}")


@dataclass(frozen=True)
class Expr:
    """Immutable, typed expression. Equality is structural. Use Eq for a requirement."""

    scope: Refs = field(repr=False)
    tree: tuple
    sort: str = field(init=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "sort", sort(self.scope, self.tree))

    def __bool__(self):
        raise TypeError("expressions have no truth value. Combine predicates with & or |")

    def _op(self, op, other, *, reverse=False):
        if isinstance(other, Expr):
            if other.scope is not self.scope:
                raise ValueError("cannot mix reference scopes")
            other = other.tree
        elif type(other) is not int:
            raise TypeError("expected an expression or integer literal")
        a, b = (other, self.tree) if reverse else (self.tree, other)
        return Expr(self.scope, (op, a, b))

    @property
    def real(self) -> Expr:
        """The real component dtype, preserving precision and byte order."""
        return Expr(self.scope, ("real", self.tree))

    @property
    def dimension(self) -> Expr:
        """Physical dimension of a declared unit, ignoring its scale."""
        return Expr(self.scope, ("dimension", self.tree))

    def __add__(self, other):
        return self._op("add", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._op("sub", other)

    def __rsub__(self, other):
        return self._op("sub", other, reverse=True)

    def __mul__(self, other):
        return self._op("mul", other)

    __rmul__ = __mul__

    def __floordiv__(self, other):
        return self._op("floordiv", other)

    def __pow__(self, other):
        return self._op("power", other)

    def __ge__(self, other):
        return self._op("ge", other)

    def __le__(self, other):
        return self._op("ge", other, reverse=True)

    def __gt__(self, other):
        return self._op("gt", other)

    def __lt__(self, other):
        return self._op("gt", other, reverse=True)

    def __and__(self, other):
        return self._op("all", other)

    def __or__(self, other):
        return self._op("any", other)


def Eq(left: Expr | _Reference, right: Expr | Scalar | ValueVar) -> Expr | _Fixed:
    """Require equal sizes, dtypes, units or dimensions, or fix a shared bundle value."""
    return left._op("eq", right)


def OneOf(size: Expr, values: tuple[int, ...]) -> Expr:
    """Allow a nonempty finite set of axis lengths, expressed as alternatives."""
    if not isinstance(size, Expr) or size.tree[0] != "size":
        raise TypeError("expected a dimension size")
    if (
        not isinstance(values, tuple)
        or not values
        or any(type(n) is not int or n < 0 for n in values)
    ):
        raise ValueError("expected a nonempty tuple of nonnegative sizes")
    # Keep the expression shallow even when the alternatives are sparse.
    options = [Eq(size, n) for n in sorted(set(values))]
    while len(options) > 1:
        options = [
            options[i] | options[i + 1] if i + 1 < len(options) else options[i]
            for i in range(0, len(options), 2)
        ]
    return options[0]


def CeilDiv(value: Expr, divisor: int) -> Expr:
    """Round the quotient upwards, retaining a partial final group."""
    return value._op("ceildiv", divisor)


def ExactDiv(value: Expr, divisor: int) -> Expr:
    """Require zero remainder wherever the quotient is used."""
    return value._op("exactdiv", divisor)


def DivisibleBy(value: Expr, divisor: int) -> Expr:
    """Require an integer multiple of a positive literal."""
    return value._op("divisible", divisor)


def Increasing(role: _Role) -> Expr:
    """Require strictly increasing coordinate values on the selected source."""
    return Expr(role.scope, ("order", role.spec.role, "increasing"))


def Decreasing(role: _Role) -> Expr:
    """Require strictly decreasing coordinate values on the selected source."""
    return Expr(role.scope, ("order", role.spec.role, "decreasing"))


def conjunction(terms):
    """Flatten conjunctions without distributing alternatives or losing correlations."""
    for term in terms:
        if term[0] == "all":
            yield from conjunction(term[1:])
        else:
            yield term


def leaves(term):
    """Visit reference leaves of a checked expression."""
    if isinstance(term, tuple):
        if term[0] in ("size", "order", "unit", "dtype"):
            yield term
        else:
            for child in term[1:]:
                yield from leaves(child)


def describe(term):
    """Render a checked expression using logical names, independent of a node."""
    if type(term) is int:
        return str(term)
    op, *args = term
    if op in ("size", "dtype", "unit"):
        return f"{args[0]}.{op}"
    if op == "order":
        return f"{args[0]} {args[1]}"
    if op in ("real", "dimension"):
        return f"{describe(args[0])}.{op}"
    a, b = map(describe, args)
    symbols = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "ge": ">=",
        "gt": ">",
        "eq": "=",
        "power": "**",
        "all": "and",
        "any": "or",
        "floordiv": "//",
    }
    if op in symbols:
        return f"({a} {symbols[op]} {b})"
    name = {"divisible": "DivisibleBy", "exactdiv": "ExactDiv", "ceildiv": "CeilDiv"}[op]
    return f"{name}({a}, {b})"


def combine(op, a, b):
    """Simplify decisive booleans while preserving pending checks in their own branch."""
    decisive = op == "any"
    if a is decisive or b is decisive:
        return decisive
    if a is (not decisive):
        return b
    if b is (not decisive):
        return a
    if a is None and b is None:
        return None
    return (op, a, b)


def needs_length(outcome):
    """Would a length still be missing if every remaining coordinate check passed?"""
    if not isinstance(outcome, tuple):
        return outcome is None
    op, left, right = outcome
    if op == "order":
        return False
    if op == "all":
        return needs_length(left) or needs_length(right)
    return needs_length(left) and needs_length(right)


def evaluate(term, sizes, dtypes=None, units=None):
    """Return a concrete value, None for missing metadata, or a residual coordinate tree."""
    if type(term) is int:
        return term
    op, *args = term
    if op == "size":
        return sizes.get(args[0])
    if op == "dtype":
        return dtypes[args[0]]
    if op == "unit":
        u = units[args[0]]
        return u.dimension, u.scale
    if op == "order":
        return term
    if op in ("all", "any"):
        left = evaluate(args[0], sizes, dtypes, units)
        if left is (op == "any"):
            return left
        return combine(op, left, evaluate(args[1], sizes, dtypes, units))
    # An undefined operation invalidates only the comparison that contains it.
    try:
        a = evaluate(args[0], sizes, dtypes, units)
        if op == "real":
            return real_dtype(a)
        if op == "dimension":
            return a[0]
        b = evaluate(args[1], sizes, dtypes, units)
        if a is None or b is None:
            return None
        if op in _BINARY:
            return _BINARY[op](a, b)
        if op == "power":
            dim, scale = a
            return tuple((k, v * b) for k, v in dim), scale**b
        q, r = divmod(a, b)
        if op == "divisible":
            return r == 0
        if op == "exactdiv" and r:
            raise ValueError("nonintegral quotient")
        return q + int(op == "ceildiv" and r != 0)
    except (ValueError, ArithmeticError):
        if op in ("eq", "ge", "gt", "divisible"):
            return False
        raise
