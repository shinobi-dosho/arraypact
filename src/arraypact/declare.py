"""Compile ordinary immutable declarations into the existing role matcher."""

from dataclasses import dataclass, field
from typing import ClassVar

from ._tables import ROW
from .dtypes import DTypeExpr, DTypeRule, DTypeVar
from .matcher import DimRef, SizeRef
from .metadata import Scalar, ValueRule, ValueVar
from .relations import ArrayLink, DTypeRelation, check_dtype_mode
from .roles import Attr, Coord, FromAttr, Schema, Var
from .systems import System, names
from .units import UnitExpr, UnitRule, UnitVar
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
class _GridDim(Dim):
    grid: "Grid" = field(repr=False)
    physical: Dim


def _physical(dim):
    return dim.physical if isinstance(dim, _GridDim) else dim


class CoordinateSystem:
    """Map an ordered index domain to one or more coordinate components."""

    __slots__ = ()
    dims: tuple[Dim, ...]
    components: tuple[str, ...]

    @property
    def ndim(self) -> int:
        """Number of input dimensions, independent of the component count."""
        return len(self.dims)


@dataclass(frozen=True, eq=False, kw_only=True)
class Grid(CoordinateSystem):
    """A reusable sampling domain. String dimensions introduce fresh symbols."""

    dims: tuple[Dim | str, ...]
    components: tuple[str, ...]
    family: str = "grid"
    frame: ValueVar | None = None
    frame_key: str | None = None
    labels: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.dims) is not tuple or not self.dims:
            raise TypeError("a grid needs an ordered tuple of dimensions")
        labels = self.labels or tuple(
            d if isinstance(d, str) else f"d{i}" for i, d in enumerate(self.dims)
        )
        names(labels, "grid axis")
        names(self.components, "component")
        dims = tuple(Dim() if isinstance(d, str) else _physical(d) for d in self.dims)
        if (
            len(labels) != len(dims)
            or not all(isinstance(d, Dim) for d in dims)
            or len(set(dims)) != len(dims)
        ):
            raise ValueError("expected distinct grid dimensions")
        if self.frame is not None and not isinstance(self.frame, ValueVar):
            raise TypeError("expected a value symbol for frame")
        if self.frame_key is not None and (
            not self.frame or not isinstance(self.frame_key, str) or not self.frame_key
        ):
            raise ValueError("frame_key requires a frame and a metadata name")
        object.__setattr__(
            self,
            "_axes",
            tuple(_GridDim(name=d.name, size=d.size, grid=self, physical=d) for d in dims),
        )
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "dims", dims)

    def __getattr__(self, name: str) -> Dim:
        labels = object.__getattribute__(self, "labels")
        if name in labels:
            return self._axes[labels.index(name)]
        raise AttributeError(name)


@dataclass(frozen=True, eq=False, kw_only=True)
class Axis(Dim, Grid):
    """A one-dimensional grid that is also its own dimension symbol."""

    # Override the Grid field with a property, keeping self out of dataclass copy state.
    dims: ClassVar[property] = property(lambda self: (self,))
    components: tuple[str, ...] = ("value",)
    family: str = "axis"
    properties: tuple[tuple[str, str], ...] = ()
    scales: tuple[tuple[str, float], ...] = ()
    context: tuple[str, ...] = ()
    vocabularies: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()

    def __post_init__(self):
        if len(self.components) != 1:
            raise ValueError("an axis has one coordinate component")
        if self.frame_key is not None and (
            self.frame is None or not isinstance(self.frame_key, str) or not self.frame_key
        ):
            raise ValueError("frame_key requires a frame and a metadata name")
        if self.frame is not None:
            name = self.frame_key or "frame"
            if ("frame", name) in self.properties:
                if not any(key.name == name and key.bind is self.frame for key in self.attrs):
                    raise ValueError("inconsistent axis frame")
                return
            object.__setattr__(self, "attrs", (*self.attrs, Key(name, bind=self.frame)))
            object.__setattr__(self, "properties", (*self.properties, ("frame", name)))

    kinds: str = ""
    source: Source = None
    attrs: tuple[Key, ...] = ()
    values: Values | None = None
    dtype: DTypeVar | DTypeExpr | None = None
    units: UnitVar | UnitExpr | None = None

    def __getattr__(self, name):
        for logical, attr in object.__getattribute__(self, "properties"):
            if name == logical:
                for key in self.attrs:
                    if key.name == attr:
                        return key.bind
        raise AttributeError(name)

    def on(self, dimension: Dim) -> "Auxiliary":
        """Attach this coordinate to an existing dimension without adding an axis."""
        if not isinstance(dimension, Dim):
            raise TypeError("a coordinate must refer to a dimension symbol")
        return Auxiliary(
            (dimension,), self.components, (self,), family=self.family, frame=self.frame
        )


@dataclass(frozen=True, slots=True)
class Auxiliary(CoordinateSystem):
    """Coordinate components over existing dimensions, including a scalar domain."""

    dims: tuple[Dim, ...]
    components: tuple[str, ...]
    coordinates: tuple[Axis, ...]
    family: str = "auxiliary"
    frame: ValueVar | None = None

    def __post_init__(self):
        names(self.components, "component")
        if type(self.dims) is tuple:
            object.__setattr__(self, "dims", tuple(map(_physical, self.dims)))
        if (
            type(self.dims) is not tuple
            or not all(isinstance(d, Dim) for d in self.dims)
            or len(set(self.dims)) != len(self.dims)
        ):
            raise TypeError("expected distinct auxiliary dimensions")
        if (
            type(self.coordinates) is not tuple
            or len(self.coordinates) != len(self.components)
            or not all(isinstance(c, Axis) for c in self.coordinates)
        ):
            raise TypeError("each component requires an Axis declaration")
        for coord in self.coordinates:
            if coord.name is not None and (self.ndim != 1 or coord.name != self.dimension.name):
                raise ValueError("declare the dimension name on the shared axis")
            if coord.size is not None and (self.ndim != 1 or coord.size != self.dimension.size):
                raise ValueError("declare the dimension size on the shared axis")

    @property
    def coordinate(self) -> Axis:
        """The sole coordinate of an axis attached with on()."""
        (coordinate,) = self.coordinates
        return coordinate

    @property
    def dimension(self) -> Dim:
        """The sole dimension of an axis attached with on()."""
        (dimension,) = self.dims
        return dimension


def _expand(axes):
    if type(axes) is not tuple or not all(isinstance(d, (Grid, Dim)) for d in axes):
        raise TypeError("axes must be a tuple of dimension symbols or grids")
    return tuple(_physical(d) for a in axes for d in (a.dims if isinstance(a, Grid) else (a,)))


@dataclass(frozen=True, slots=True)
class Array:
    """One data variable over the given dimensions."""

    axes: tuple[Dim | Grid, ...]
    kinds: str = ""
    source: Source = None
    units: UnitVar | UnitExpr | None = None
    dtype: DTypeVar | DTypeExpr | DTypeRelation | None = field(default=None, kw_only=True)
    attrs: tuple[Key, ...] = field(default=(), kw_only=True)

    # Retain the declared axes so dataclasses.replace can reconstruct grid membership.
    _dims: tuple[Dim, ...] = field(init=False, repr=False)
    _grids: tuple[Grid, ...] = field(init=False, repr=False)

    def __post_init__(self):
        dims = _expand(self.axes)
        if isinstance(self, _RelatedArray):
            grids = self.parent._grids
        else:
            grids = tuple(
                dict.fromkeys(
                    a.grid if isinstance(a, _GridDim) else a
                    for a in self.axes
                    if isinstance(a, _GridDim) or isinstance(a, Grid) and not isinstance(a, Axis)
                )
            )
            for grid in grids:
                if (
                    set(grid.dims) <= set(dims)
                    and grid not in self.axes
                    and not set(grid._axes) <= set(self.axes)
                ):
                    raise ValueError("use all named grid axes or the whole grid")
        object.__setattr__(self, "_grids", grids)
        object.__setattr__(self, "_dims", dims)
        if len(set(dims)) != len(dims):
            raise ValueError("array repeats a dimension symbol")
        if self.units is not None and not isinstance(self.units, (UnitVar, UnitExpr)):
            raise TypeError("array units must be a UnitVar or unit expression")
        if self.dtype is not None and not isinstance(self.dtype, (DTypeVar, DTypeExpr)):
            if not isinstance(self, _RelatedArray):
                raise TypeError("Array dtype must be a DTypeVar or dtype expression")
            check_dtype_mode(self.dtype)


@dataclass(frozen=True, slots=True, kw_only=True)
class Column:
    """Declare a table column. A key must contain unique, non-null integer or text IDs."""

    kinds: str = ""
    source: Source = None
    key: bool = False
    units: UnitVar | UnitExpr | None = None
    dtype: DTypeVar | DTypeExpr | None = None
    attrs: tuple[Key, ...] = ()

    def __post_init__(self):
        if not isinstance(self.kinds, str) or type(self.key) is not bool:
            raise TypeError("expected dtype kind codes and a boolean column key flag")
        if self.units is not None and not isinstance(self.units, (UnitVar, UnitExpr)):
            raise TypeError("column units must be a UnitVar or unit expression")


@dataclass(frozen=True, slots=True, kw_only=True)
class _RelatedArray(Array):
    parent: Array


def ArrayOf(
    parent: Array,
    *,
    shared_over: tuple[Dim | Grid, ...] = (),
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
    if isinstance(shared_over, tuple) and all(isinstance(d, (Grid, Dim)) for d in shared_over):
        shared_over = _expand(shared_over)
    if (
        not isinstance(shared_over, tuple)
        or not all(isinstance(d, Dim) for d in shared_over)
        or len(set(shared_over)) != len(shared_over)
    ):
        raise ValueError("shared_over must be a tuple of distinct dimensions")
    if not set(shared_over).issubset(parent._dims):
        raise ValueError("dependent arrays can only be shared over axes of their signal")
    if not isinstance(kinds, str):
        raise TypeError("expected dtype kind codes as a string")
    axes = tuple(d for d in parent._dims if d not in shared_over)
    return _RelatedArray(axes, kinds, source, units, parent=parent, dtype=dtype, attrs=attrs)


def dataset(cls: type) -> Schema:
    """Compile the class namespace immediately. The return value is a frozen Schema."""
    return _compile(cls)


def table(cls: type) -> Schema:
    """Compile column and axis declarations on a single implicit row dimension."""
    return _compile(cls, tabular=True)


def _compile(cls, *, tabular=False):
    fields = {k: v for k, v in vars(cls).items() if not k.startswith("_")}
    symbols = {}
    value_names = {}
    row_key = None
    if tabular:
        axis_sizes = set()
        seen = set()
        for name, declaration in fields.items():
            if isinstance(declaration, Column) and declaration.key:
                if row_key is not None:
                    raise ValueError("a table can declare only one key column")
                row_key = name
            if isinstance(declaration, Axis):
                if declaration in seen:
                    raise ValueError(f"{name}: axis already declared")
                seen.add(declaration)
                if declaration.name is not None:
                    raise ValueError("a table axis uses the implicit row dimension")
                if declaration.size is not None:
                    axis_sizes.add(declaration.size)
            elif not isinstance(declaration, (Column, Key, ValueVar, DTypeVar, UnitVar)):
                raise TypeError(f"unrecognized table declaration {name!r} on {cls.__name__}")
        if len(axis_sizes) > 1:
            raise ValueError("table axes specify conflicting row sizes")
        row = DimRef(ROW, size=next(iter(axis_sizes), None))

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
            symbols[declaration] = (
                row if tabular else DimRef(name, name=declaration.name, size=declaration.size)
            )

    systems = []
    grid_names = {}
    for name, declaration in fields.items():
        if isinstance(declaration, Grid) and not isinstance(declaration, Axis):
            if declaration in grid_names:
                raise ValueError(f"{name}: grid already declared")
            grid_names[declaration] = name
            for label, dim in zip(declaration.labels, declaration.dims, strict=True):
                if dim not in symbols:
                    if isinstance(dim, Axis):
                        raise ValueError(
                            "declare coordinate axes separately before using them in grids"
                        )
                    symbols[dim] = DimRef(f"{name}.{label}", name=dim.name, size=dim.size)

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

    # Every role sharing a symbol needs the same table, regardless of declaration order.
    powers = {}
    for declaration in fields.values():
        components = (
            declaration.coordinates if isinstance(declaration, Auxiliary) else (declaration,)
        )
        for component in components:
            if isinstance(component, (Axis, Array, Column)) and isinstance(
                component.units, UnitExpr
            ):
                expr = component.units
                powers.setdefault(expr.variable, set()).add(expr.power)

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
            tables[var] = var._table(powers.get(var, set()))
        return UnitRule(var.name, expr.mode, expr.power, tables[var])

    roles = []
    value_vars = {}

    def value_name(var, hint):
        if var.name is None and var not in value_names:
            value_names[var] = hint.replace(".", "_")
        return value_names.get(var, var.name)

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

    def compile_attrs(owner, attrs, properties=()):
        bindings = {}
        logical = {attr: prop for prop, attr in properties}
        for key in attrs:
            if not isinstance(key, Key):
                raise TypeError(f"{owner}: expected Key declarations")
            if key.name in logical:
                if key.bind is None:
                    raise ValueError(f"{owner}: property requires a symbol")
                bindings[logical[key.name]] = value_name(key.bind, f"{owner}.{logical[key.name]}")
            compile_key(f"{owner}.{key.name}", key, owner)
        if len(bindings) != len(properties):
            raise ValueError(f"{owner}: missing attribute for system property")
        return tuple(bindings.items())

    used = set()
    for name, declaration in fields.items():
        if isinstance(declaration, (Axis, Auxiliary)):
            dims = declaration.dims
            if any(d not in symbols for d in dims):
                raise ValueError(f"{name}: undeclared dimension symbol")
            used.update(dims)
            refs = tuple(symbols[d] for d in dims)
            coords = (
                declaration.coordinates if isinstance(declaration, Auxiliary) else (declaration,)
            )
            coordinate_names = []
            properties = None
            for component, coord in zip(declaration.components, coords, strict=True):
                role = name if len(coords) == 1 else f"{name}.{component}"
                coordinate_names.append(role)
                roles.append(
                    Coord(
                        role,
                        refs,
                        coord.kinds,
                        coord.source,
                        coord.values,
                        dtype=compile_dtype(coord.dtype),
                        units=compile_units(coord.units),
                    )
                )
                pairs = compile_attrs(role, coord.attrs, coord.properties)
                if properties is not None and pairs != properties:
                    raise ValueError(f"{name}: coordinate components must share properties")
                properties = pairs
            if isinstance(declaration, Auxiliary) and declaration.frame is not None:
                if dict(properties).get("frame") != value_name(declaration.frame, f"{name}.frame"):
                    raise ValueError(f"{name}: unbound auxiliary frame")
            if len(coords) > 1 and any(c.context or c.scales or c.vocabularies for c in coords):
                raise ValueError("comparison tables require one component")
            if (
                declaration.components != ("value",)
                or declaration.family != "axis"
                or len(dims) != 1
                or properties
                or coord.scales
                or coord.context
                or coord.vocabularies
            ):
                systems.append(
                    System(
                        name,
                        declaration.family,
                        tuple(d.key for d in refs),
                        declaration.components,
                        tuple(coordinate_names),
                        properties,
                        coord.scales,
                        coord.context,
                        coord.vocabularies,
                    )
                )
        elif isinstance(declaration, Grid):
            props = ()
            if declaration.frame is not None:
                var = declaration.frame
                symbol = value_name(var, f"{name}.frame")
                explicit = any(isinstance(k, Key) and k.bind is var for k in fields.values())
                if not explicit or declaration.frame_key is not None:
                    compile_key(f"{name}.frame", Key(declaration.frame_key or "frame", bind=var))
                props = (("frame", symbol),)
            members = tuple(
                role
                for role, a in fields.items()
                if isinstance(a, Array)
                and declaration in a._grids
                and set(declaration.dims) <= set(a._dims)
            )
            systems.append(
                System(
                    name,
                    declaration.family,
                    tuple(symbols[d].key for d in declaration.dims),
                    declaration.components,
                    properties=props,
                    members=members,
                )
            )
        elif isinstance(declaration, Column) and tabular:
            roles.append(
                Var(
                    name,
                    (row,),
                    declaration.kinds,
                    declaration.source,
                    units=compile_units(declaration.units),
                    dtype=compile_dtype(declaration.dtype),
                )
            )
            compile_attrs(name, declaration.attrs)
        elif isinstance(declaration, Array):
            if any(g not in grid_names for g in declaration._grids):
                raise ValueError(f"{name}: undeclared grid")
            if any(d not in symbols for d in declaration._dims):
                raise ValueError(f"{name}: undeclared dimension symbol")
            used.update(declaration._dims)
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
                    tuple(symbols[d] for d in declaration._dims),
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
    return Schema(
        tuple(roles),
        systems=tuple(systems),
        model="table" if tabular else "dataset",
        row_key=row_key,
    )
