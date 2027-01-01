"""A small metadata matcher for one xarray Dataset or DataTree node.

Input is the compiled form. Ref keys are schema-local IDs, not dimension names.
One call is one scope. Extra fields are allowed. Only ordered patterns, literal
dimension names, exact or symbolic sizes and NumPy dtype kinds are checked.
"""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import xarray as xr

from ._tables import TableView


@dataclass(frozen=True)
class SizeRef:
    key: str


@dataclass(frozen=True)
class DimRef:
    key: str
    name: str | None = None
    size: int | SizeRef | None = None

    def __post_init__(self):
        if self.size is None or isinstance(self.size, SizeRef):
            return
        if isinstance(self.size, bool) or not isinstance(self.size, Integral) or self.size < 0:
            raise ValueError("expected a nonnegative integer dimension size")
        object.__setattr__(self, "size", int(self.size))


@dataclass(frozen=True)
class PackRef:
    key: str


@dataclass(frozen=True)
class RoleRef:
    """An exported object, identified by its location within a node."""

    key: str


Symbol = DimRef | SizeRef | PackRef | RoleRef
Value = str | int | tuple[str, ...]
Pattern = tuple[DimRef | PackRef, ...]


@dataclass(frozen=True)
class Field:
    name: str
    dims: Pattern
    kinds: str = ""  # Allowed NumPy dtype.kind codes. Empty allows any dtype.
    coord: bool = False
    optional: bool = False

    def __post_init__(self):
        if sum(isinstance(p, PackRef) for p in self.dims) > 1:
            raise ValueError(f"{self.name}: at most one variadic symbol per pattern")


@dataclass(frozen=True)
class Match:
    path: str
    bindings: Mapping[Symbol, Value]
    errors: tuple[str, ...]
    pending: tuple[str, ...]
    deferred: tuple[tuple, ...] = ()
    grids: tuple = ()

    @property
    def status(self) -> str:
        """Metadata status, independent of deferred coordinate predicates."""
        return "invalid" if self.errors else "incomplete" if self.pending else "valid"

    @property
    def proven(self) -> bool:
        """Whether this candidate satisfies all its branch-specific requirements."""
        return self.status == "valid" and not self.deferred and not self.grids


def align(
    pattern: Pattern, actual: tuple[str, ...]
) -> Iterator[tuple[DimRef | PackRef, str | tuple[str, ...], str]]:
    """Emit observations in one pass. A single pack has a forced width."""
    variadic = any(isinstance(p, PackRef) for p in pattern)
    fixed = len(pattern) - int(variadic)
    width = len(actual) - fixed
    if width < 0 or (not variadic and width != 0):
        requirement = f"at least {fixed}" if variadic else str(fixed)
        raise ValueError(f"expected {requirement} axes, got {len(actual)} {actual}")

    i = 0
    for ref in pattern:
        if isinstance(ref, PackRef):
            yield ref, actual[i : i + width], f"[{i}:{i + width}]"
            i += width
        else:
            yield ref, actual[i], f"[{i}]"
            i += 1


def check_refs(fields: tuple[Field, ...]) -> None:
    """A compiled slot has one definition in a scope, even across fields."""
    seen: dict[str, Symbol] = {}
    for field in fields:
        for axis in field.dims:
            refs = (
                (axis, axis.size)
                if isinstance(axis, DimRef) and isinstance(axis.size, SizeRef)
                else (axis,)
            )
            for ref in refs:
                if seen.setdefault(ref.key, ref) != ref:
                    raise ValueError(f"conflicting definitions of slot {ref.key!r}")


def match_node(node: xr.Dataset | xr.DataTree | TableView, fields: tuple[Field, ...]) -> Match:
    """Match a compiled pattern using metadata and a fresh local binding table."""
    check_refs(fields)
    path, ds = (node.path, node.to_dataset()) if isinstance(node, xr.DataTree) else ("/", node)
    observations: dict[Symbol, dict[Value, list[str]]] = defaultdict(lambda: defaultdict(list))
    errors, pending = [], []
    for field in fields:
        site = f"{path.rstrip('/')}/{field.name}"
        tabular = isinstance(ds, TableView)
        collection = ds.variables if tabular else ds.coords if field.coord else ds.data_vars
        if field.name not in collection:
            if not field.optional:
                kind = "column" if tabular else "coordinate" if field.coord else "data variable"
                errors.append(f"{site}: missing {kind}")
            continue
        var = ds.variables[field.name]
        if tabular and var.dtype is None:
            errors.append(f"{site}: {var.error or 'unsupported column dtype'}")
            continue
        if field.kinds and var.dtype.kind not in field.kinds:
            errors.append(f"{site}: expected dtype kind in {field.kinds!r}, got {var.dtype}")
        try:
            aligned = tuple(align(field.dims, var.dims))
        except ValueError as exc:
            errors.append(f"{site}: {exc}")
            continue
        for ref, value, position in aligned:
            loc = f"{site}.dims{position}"
            observations[ref][value].append(loc)
            if isinstance(ref, PackRef):
                continue
            if ref.name is not None and value != ref.name:
                errors.append(f"{loc}: expected {ref.name!r}, got {value!r}")
            if ref.size is None:
                continue
            length = ds.sizes[value]
            if not isinstance(length, Integral):
                pending.append(f"{loc}: unknown length for {value!r}, check {ref.size!r}")
            elif isinstance(ref.size, SizeRef):
                observations[ref.size][int(length)].append(f"{loc}.size")
            elif length != ref.size:
                errors.append(f"{loc}: expected length {ref.size}, got {length}")

    # A conflict has no winner. Preserve all sources in its diagnostic.
    bindings = {}
    for ref, values in observations.items():
        if len(values) == 1:
            bindings[ref] = next(iter(values))
        else:
            facts = sorted(f"{loc} = {v!r}" for v, locations in values.items() for loc in locations)
            errors.append(f"{ref.key} conflict\n  " + "\n  ".join(facts))
    return Match(path, MappingProxyType(bindings), tuple(sorted(errors)), tuple(sorted(pending)))


@dataclass(frozen=True)
class Choice:
    validation: str
    resolution: str
    confirmed: frozenset[tuple[Value, ...]]
    branches: tuple[Match, ...]


def choose(
    node: xr.Dataset | xr.DataTree,
    alternatives: tuple[tuple[Field, ...], ...],
    exports: tuple[Symbol, ...],
) -> Choice:
    """A finite disjunction of complete patterns, each using the same exported refs.

    One successful proof establishes validity. To extract usable roles, compare
    only requested bindings, accounting for branches still missing evidence.
    """
    if not alternatives:
        raise ValueError("expected an alternative")
    results = tuple(match_node(node, fields) for fields in alternatives)
    return summarize(results, exports)


def summarize(
    results: tuple[Match, ...], exports: tuple[Symbol, ...], *, require_coordinates: bool = False
) -> Choice:
    """Compare bindings, counting deferred alternatives as possible when checks are required."""
    confirmed, possible = set(), set()
    unresolved = False
    validation = "invalid"
    for result in results:
        if result.status == "invalid":
            continue
        proven = result.proven if require_coordinates else result.status == "valid"
        if validation != "valid":
            validation = "valid" if proven else "incomplete"
        if any(key not in result.bindings for key in exports):
            unresolved = True
            continue
        values = tuple(result.bindings[key] for key in exports)
        (confirmed if proven else possible).add(values)

    if len(confirmed) > 1:
        resolution = "ambiguous"
    elif unresolved or possible - confirmed:
        resolution = "incomplete"
    elif confirmed:
        resolution = "unique"
    else:
        resolution = "invalid"
    return Choice(validation, resolution, frozenset(confirmed), results)
