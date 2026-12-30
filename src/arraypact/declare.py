"""Compile ordinary immutable declarations into the existing role matcher."""

from dataclasses import dataclass, field

from .dtypes import DTypeExpr, DTypeRule, DTypeVar
from .matcher import DimRef, SizeRef
from .metadata import Scalar, ValueRule, ValueVar
from .relations import ArrayLink, DTypeRelation, check_dtype_mode
from .roles import Attr, Coord, FromAttr, Schema, Var
from .units import UnitExpr, UnitRule, UnitVar, parse_unit
from .values import Values

Source = str | tuple[str, ...] | FromAttr | None


@dataclass(frozen=True, slots=True)
class Key:
    """Require a scalar attribute, optionally binding it to a shared value symbol."""

    name: str
    allowed: tuple[Scalar, ...] = ()
    bind: ValueVar | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.bind is not None and not isinstance(self.bind, ValueVar):
            raise TypeError("Key.bind requires a ValueVar")


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class Dim:
    """A fresh dimension symbol. Reuse the object to express shared axes."""

    name: str | None = None
    size: int | SizeRef | None = None


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class Axis(Dim):
    """Dimension with a one-dimensional coordinate. Source names and axis names may differ."""

    kinds: str = ""
    source: Source = None
    attrs: tuple[Key, ...] = ()
    values: Values | None = None
    dtype: DTypeVar | DTypeExpr | None = None
    units: UnitVar | UnitExpr | None = None

    def on(self, dimension: Dim) -> "Auxiliary":
        """Attach this coordinate to an existing dimension without adding an axis."""
        if not isinstance(dimension, Dim):
            raise TypeError("a coordinate must refer to a dimension symbol")
        if self.name is not None and self.name != dimension.name:
            raise ValueError("declare the dimension name on the shared axis")
        if self.size is not None and self.size != dimension.size:
            raise ValueError("declare the dimension size on the shared axis")
        return Auxiliary(self, dimension)


@dataclass(frozen=True, slots=True)
class Auxiliary:
    """A one-dimensional coordinate bound to another declaration's symbol."""

    coordinate: Axis
    dimension: Dim


@dataclass(frozen=True, slots=True)
class Array:
    """One data variable over the given dimensions."""

    axes: tuple[Dim, ...]
    kinds: str = ""
    source: Source = None
    units: UnitVar | UnitExpr | None = None
    dtype: DTypeVar | DTypeExpr | DTypeRelation | None = field(default=None, kw_only=True)
    attrs: tuple[Key, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if not isinstance(self.axes, tuple) or not all(isinstance(d, Dim) for d in self.axes):
            raise TypeError("axes must be a tuple of dimension symbols")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("array repeats a dimension symbol")
        if self.units is not None and not isinstance(self.units, (UnitVar, UnitExpr)):
            raise TypeError("array units must be a UnitVar or unit expression")
        if self.dtype is not None and not isinstance(self.dtype, (DTypeVar, DTypeExpr)):
            if not isinstance(self, _RelatedArray):
                raise TypeError("Array dtype must be a DTypeVar or dtype expression")
            check_dtype_mode(self.dtype)


@dataclass(frozen=True, slots=True, kw_only=True)
class _RelatedArray(Array):
    parent: Array


def ArrayOf(
    parent: Array,
    *,
    shared_over: tuple[Dim, ...] = (),
    kinds: str = "",
    dtype: DTypeVar | DTypeExpr | DTypeRelation | None = None,
    units: UnitVar | UnitExpr | None = None,
    source: Source = None,
    attrs: tuple[Key, ...] = (),
) -> Array:
    """Declare a distinct variable on the ordered axes of a parent array.

    shared_over removes exact axis symbols. Each role chooses its own selector,
    dtype and unit rules. Use dtype='same' for the parent's observed dtype,
    dtype='real' for its real component dtype, or kinds='f' for any float.
    """
    if not isinstance(parent, Array):
        raise TypeError("ArrayOf requires an array declaration")
    if (
        not isinstance(shared_over, tuple)
        or not all(isinstance(d, Dim) for d in shared_over)
        or len(set(shared_over)) != len(shared_over)
    ):
        raise ValueError("shared_over must be a tuple of distinct dimensions")
    if not set(shared_over).issubset(parent.axes):
        raise ValueError("dependent arrays can only be shared over axes of their signal")
    if not isinstance(kinds, str):
        raise TypeError("expected dtype kind codes as a string")
    axes = tuple(d for d in parent.axes if d not in shared_over)
    return _RelatedArray(axes, kinds, source, units, parent=parent, dtype=dtype, attrs=attrs)


def dataset(cls: type) -> Schema:
    """Compile the class namespace immediately. The return value is a frozen Schema."""
    fields = {k: v for k, v in vars(cls).items() if not k.startswith("_")}
    symbols = {}
    value_names = {}
    # Array declarations compare structurally. Resolve references by object
    # identity so two equal-looking parent declarations remain distinct.
    array_roles = {}
    for name, declaration in fields.items():
        if isinstance(declaration, ValueVar):
            if declaration.name is not None and name != declaration.name:
                raise ValueError("a value variable declared on a class must use its own name")
            if declaration in value_names:
                raise ValueError(f"{name}: value symbol already declared")
            value_names[declaration] = name
        if isinstance(declaration, Array):
            array_roles.setdefault(id(declaration), []).append(name)
        if isinstance(declaration, Dim):
            if declaration in symbols:
                raise ValueError(f"{name}: symbol already declared as {symbols[declaration].key!r}")
            symbols[declaration] = DimRef(name, name=declaration.name, size=declaration.size)

    dtype_vars = {}
    used_types = set()

    def register_type(var):
        if dtype_vars.setdefault(var.name, var) is not var:
            raise ValueError(f"distinct dtype symbols have the same name {var.name!r}")

    def compile_dtype(dtype):
        if dtype is None:
            return None
        if not isinstance(dtype, (DTypeVar, DTypeExpr)):
            raise TypeError("expected a dtype symbol or expression")
        var = dtype if isinstance(dtype, DTypeVar) else dtype.variable
        register_type(var)
        used_types.add(var.name)
        part = "self" if isinstance(dtype, DTypeVar) else dtype.part
        return DTypeRule(var.name, var.kinds, part)

    unit_vars = {}
    tables = {}

    def compile_units(units):
        if units is None:
            return None
        expr = UnitExpr(units) if isinstance(units, UnitVar) else units
        var = expr.variable
        if unit_vars.setdefault(var.name, var) is not var:
            raise ValueError(f"distinct unit symbols have the same name {var.name!r}")
        if var not in tables:
            tables[var] = tuple(parse_unit(s) for s in sorted(set(var.allowed)))
        return UnitRule(var.name, expr.mode, expr.power, tables[var])

    roles = []
    value_vars = {}

    def compile_key(role, key, owner=None):
        rule = None
        if (var := key.bind) is not None:
            symbol = value_names.get(var, var.name)
            if symbol is None:
                raise ValueError(f"{role}: declare the ValueVar on the class or give it a name")
            if value_vars.setdefault(symbol, var) is not var:
                raise ValueError(f"distinct value symbols have the same name {symbol!r}")
            rule = ValueRule(symbol, var.kind, var.allowed)
        roles.append(Attr(role, key.name, owner, key.allowed, bind=rule))

    def compile_attrs(owner, attrs):
        for key in attrs:
            if not isinstance(key, Key):
                raise TypeError(f"{owner}: expected Key declarations")
            compile_key(f"{owner}.{key.name}", key, owner)

    used = set()
    for name, declaration in fields.items():
        if isinstance(declaration, (Axis, Auxiliary)):
            if isinstance(declaration, Auxiliary):
                coord, dim = declaration.coordinate, declaration.dimension
            else:
                coord, dim = declaration, declaration
            if dim not in symbols:
                raise ValueError(f"{name}: undeclared dimension symbol")
            used.add(dim)
            roles.append(
                Coord(
                    name,
                    (symbols[dim],),
                    coord.kinds,
                    coord.source,
                    coord.values,
                    dtype=compile_dtype(coord.dtype),
                    units=compile_units(coord.units),
                )
            )
            compile_attrs(name, coord.attrs)
        elif isinstance(declaration, Array):
            if any(d not in symbols for d in declaration.axes):
                raise ValueError(f"{name}: undeclared dimension symbol")
            used.update(declaration.axes)
            link = None
            dtype = declaration.dtype
            if isinstance(declaration, _RelatedArray):
                parents = array_roles.get(id(declaration.parent), [])
                if not parents:
                    raise ValueError(f"{name}: undeclared parent array")
                if len(parents) != 1:
                    raise ValueError(f"{name}: ambiguous parent array declared as {parents!r}")
                local = dtype if isinstance(dtype, str) else None
                link = ArrayLink(parents[0], local)
                if local is not None:
                    dtype = None
            roles.append(
                Var(
                    name,
                    tuple(symbols[d] for d in declaration.axes),
                    declaration.kinds,
                    declaration.source,
                    units=compile_units(declaration.units),
                    of=link,
                    dtype=compile_dtype(dtype),
                )
            )
            compile_attrs(name, declaration.attrs)
        elif isinstance(declaration, DTypeVar):
            if name != declaration.name:
                raise ValueError("a dtype variable declared on a class must use its own name")
            register_type(declaration)
        elif isinstance(declaration, UnitVar):
            if name != declaration.name:
                raise ValueError("a unit variable declared on a class must use its own name")
            if unit_vars.setdefault(name, declaration) is not declaration:
                raise ValueError(f"distinct unit symbols have the same name {name!r}")
        elif isinstance(declaration, Key):
            compile_key(name, declaration)
        elif not isinstance(declaration, (Dim, ValueVar)):
            raise TypeError(f"unrecognized declaration {name!r} on {cls.__name__}")
    for var, name in value_names.items():
        if value_vars.get(name) is not var:
            raise ValueError(f"unused value variable {name!r}")
    for symbol, ref in symbols.items():
        if not isinstance(symbol, Axis) and symbol not in used:
            raise ValueError(f"unused dimension {ref.key!r}")
    if unused := dtype_vars.keys() - used_types:
        raise ValueError(f"unused dtype variables {sorted(unused)}")
    for var in unit_vars.values():
        if var not in tables:
            raise ValueError(f"unused unit variable {var.name!r}")
    return Schema(tuple(roles))
