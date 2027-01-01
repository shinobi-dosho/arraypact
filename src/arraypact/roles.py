"""Resolve roles using metadata and optional, explicitly requested coordinate reads.

A location is relative to the selected node, for example ("coords", "nu", "attrs", "units").
Name selectors search just one namespace. Missing explicit references never trigger inference.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
import xarray as xr

from ._tables import KEY_KINDS, ROW, TableView, table_view
from .dtypes import DTypeRule
from .inference import Conflict, Inference, infer, propagate, size_rules
from .matcher import (
    Choice,
    DimRef,
    Field,
    Match,
    Pattern,
    RoleRef,
    SizeRef,
    check_refs,
    match_node,
    summarize,
)
from .metadata import Scalar, ValueRule, literal
from .predicates import (
    Expr,
    Refs,
    combine,
    conjunction,
    describe,
    evaluate,
    leaves,
    needs_length,
    sort,
)
from .relations import ArrayLink, family_roots
from .systems import (
    GridPair,
    GridResult,
    System,
    check_pairs,
    describe_pair,
    internal_pairs,
    validate_systems,
)
from .units import Unit, UnitRule
from .values import Values, identifier_index

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

    from .compatibility import Compatibility
    from .conversion import ConversionPlan

Location = tuple[str, ...]


@dataclass(frozen=True)
class FromAttr:
    """Follow literal mapping keys in dataset metadata to obtain one array name."""

    path: tuple[str, ...]


@dataclass(frozen=True)
class Var:
    role: str
    dims: Pattern
    kinds: str = ""
    source: str | tuple[str, ...] | FromAttr | None = None

    units: UnitRule | None = field(default=None, kw_only=True)
    of: ArrayLink | None = field(default=None, kw_only=True)
    dtype: DTypeRule | None = field(default=None, kw_only=True)

    def field(self, name: str) -> Field:
        kinds = self.kinds
        if self.dtype is not None:
            required = self.dtype.kinds if self.dtype.binds else "f"
            if required and kinds:
                kinds = "".join(k for k in kinds if k in required)
                if not kinds:
                    raise ValueError(f"{self.role}: incompatible dtype kind restrictions")
            elif required:
                kinds = required
        return Field(name, self.dims, kinds, coord=isinstance(self, Coord))


@dataclass(frozen=True)
class Coord(Var):
    """A role restricted to the coordinate namespace."""

    values: Values | None = None


@dataclass(frozen=True)
class Attr:
    """A scalar attribute on the dataset or on the array bound to 'owner'."""

    role: str
    keys: str | tuple[str, ...]
    owner: str | None = None
    allowed: tuple[Scalar, ...] = ()
    bind: ValueRule | None = field(default=None, kw_only=True)
    _choices: frozenset = field(default=frozenset(), init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.allowed, tuple) or not all(
            isinstance(v, (str, int, float, bool)) for v in self.allowed
        ):
            raise ValueError("allowed values must be a tuple of scalar literals")
        if self.bind is not None:
            if not isinstance(self.bind, ValueRule):
                raise TypeError("Attr.bind requires a compiled ValueRule")
            object.__setattr__(self, "_choices", frozenset(map(literal, self.allowed)))

    def _observe(self, value, location, symbols):
        """Extend only the current candidate, retaining the first site for diagnostics."""
        site = f"{self.role} at {_describe(location)}"
        rule = self.bind
        if rule is None:
            if self.allowed and value not in self.allowed:
                raise ValueError(f"{site}: expected one of {self.allowed!r}, got {value!r}")
            return symbols
        try:
            observed = literal(value)
        except ValueError as exc:
            raise ValueError(f"{site}: {exc} for {rule.symbol}") from exc
        for choices, allowed in ((rule._choices, rule.allowed), (self._choices, self.allowed)):
            if choices and observed not in choices:
                raise ValueError(
                    f"{site}: {rule.symbol} expected one of {allowed!r}, got {value!r}"
                )
        if rule.symbol not in symbols:
            return {**symbols, rule.symbol: (site, observed)}
        origin, reference = symbols[rule.symbol]
        if observed != reference:
            raise ValueError(
                f"{rule.symbol} conflict: {origin} = {reference[1]!r}, {site} = {value!r}"
            )
        return symbols


def _value_domains(roles):
    """Intersect each symbol's vocabulary with every local key restriction."""
    rules, domains = {}, {}
    for spec in roles:
        if not isinstance(spec, Attr) or spec.bind is None:
            continue
        rule = spec.bind
        name = rule.symbol
        if rules.setdefault(name, rule) != rule:
            raise ValueError(f"conflicting definitions for value symbol {name!r}")
        domain = domains.setdefault(name, rule._choices)
        if spec._choices:
            domains[name] = domain & spec._choices if domain else spec._choices
            if not domains[name]:
                raise ValueError(f"{spec.role}: no allowed values for symbol {name!r}")
    return domains


def _keys(value: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, tuple) or not value or not all(isinstance(k, str) for k in value):
        raise ValueError("expected a literal key or nonempty tuple of keys")
    return tuple(sorted(set(value)))


def _fixed_source(spec: Var) -> str | FromAttr | None:
    """Return a literal name or attribute path that uniquely selects a source, if known."""
    source = spec.source
    if isinstance(source, tuple):
        names = _keys(source)
        return names[0] if len(names) == 1 else None
    return source


def _describe(loc: Location) -> str:
    return ".".join(f"{space}[{name!r}]" for space, name in zip(loc[::2], loc[1::2], strict=True))


def _names(ds: xr.Dataset | TableView, spec: Var) -> tuple[str, ...]:
    if isinstance(ds, TableView):
        available, kind = ds.variables, "column"
    elif isinstance(spec, Coord):
        available, kind = ds.coords, "coordinate"
    else:
        available, kind = ds.data_vars, "data variable"
    source = spec.source
    if isinstance(source, FromAttr):
        value = ds.attrs
        where = "attrs"
        for key in source.path:
            where += f"[{key!r}]"
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"{spec.role}: missing metadata at {where}")
            value = value[key]
        if not isinstance(value, str):
            raise TypeError(f"{spec.role}: {where} must hold a string name")
        if value not in available:
            raise ValueError(f"{spec.role}: {where} references missing {kind} {value!r}")
        return (value,)
    if source is not None:
        return _keys(source)
    return tuple(sorted(k for k in available if isinstance(k, str)))


@dataclass(frozen=True)
class Bound:
    """Read-only bindings to native arrays, columns and scalar metadata."""

    path: str
    sources: Mapping[str, Location]
    dims: Mapping[str, str | tuple[str, ...]]
    _values: Mapping[str, xr.DataArray | pd.Series | pa.ChunkedArray | Scalar] = field(repr=False)

    units: Mapping[str, Unit] = field(default_factory=lambda: MappingProxyType({}))

    dtypes: Mapping[str, np.dtype] = field(default_factory=lambda: MappingProxyType({}))
    sizes: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    symbols: Mapping[str, Scalar] = field(default_factory=lambda: MappingProxyType({}))

    def unit_factor(self, source: str, target: str) -> float:
        """Multiply a source value by this factor to express it in the target role's units."""
        return self.units[source].factor_to(self.units[target])

    def __getitem__(self, role: str) -> xr.DataArray | pd.Series | pa.ChunkedArray | Scalar:
        return self._values[role]


@dataclass(frozen=True)
class Report:
    path: str
    choice: Choice
    _ds: xr.Dataset | TableView | None = field(repr=False)
    _roles: tuple[Var | Attr, ...] = field(repr=False)

    # A None rule requires a non-null, unique identifier vector, including if empty.
    _checks: tuple[tuple[str, Values | None], ...] = ()
    _systems: tuple[System, ...] = ()
    grid_results: tuple[tuple[GridPair, GridResult], ...] = ()

    @property
    def pending_grids(self) -> tuple[GridPair, ...]:
        """View pairs requiring independent reader evidence, including hidden roles."""
        return tuple(dict.fromkeys(pair for b in self.choice.branches for pair in b.grids))

    def check_grids(self, compare) -> "Report":
        """Ask the reader about each pending pair. Unknown results remain pending."""
        if not self.pending_grids:
            return self
        survivors, errors, outcomes = check_pairs(self.choice.branches, self.pending_grids, compare)
        return replace(
            self._select(survivors, errors), grid_results=(*self.grid_results, *outcomes)
        )

    def _select(self, branches, errors=()):
        checks = self._checks
        if not branches:
            branches = (Match(self.path, MappingProxyType({}), tuple(sorted(errors)), ()),)
            checks = ()
        exports = tuple(RoleRef(s.role) for s in self._roles)
        return replace(self, choice=summarize(tuple(branches), exports), _checks=checks)

    @cached_property
    def _proofs(self) -> Choice:
        """Keep choice metadata-only for conversion. Each deferred predicate affects one branch."""
        if not any(branch.deferred or branch.grids for branch in self.choice.branches):
            return self.choice
        exports = tuple(RoleRef(spec.role) for spec in self._roles)
        return summarize(self.choice.branches, exports, require_coordinates=True)

    @property
    def pending_coordinates(self) -> tuple[str, ...]:
        """Coordinate roles awaiting a read, including obligations hidden by project()."""
        roles = dict.fromkeys(role for role, _ in self._checks)
        for branch in self.choice.branches:
            for term in branch.deferred:
                roles.update(dict.fromkeys(leaf[1] for leaf in leaves(term)))
        return tuple(roles)

    @property
    def validation(self) -> str:
        # Declared Values checks apply to every candidate.
        return "incomplete" if self._checks else self._proofs.validation

    @property
    def resolution(self) -> str:
        return "incomplete" if self._checks else self._proofs.resolution

    def check_coordinates(self) -> "Report":
        """Read just the requested vectors. A rejected candidate cannot supply bindings."""
        return self._check_coordinates({})

    def _check_coordinates(self, vectors):
        if not self.pending_coordinates:
            return self
        categories = {s.name: s for s in self._systems if s.vocabularies}
        survivors = []
        rejected = set()
        for branch in self.choice.branches:
            failures = []
            pending = list(branch.pending)

            def check(role, values):
                location = branch.bindings[RoleRef(role)]
                name = location[1]
                if name not in vectors:
                    vectors[name] = self._ds.variables[name].to_numpy()
                if values is None:
                    try:
                        identifier_index(vectors[name])
                    except ValueError as exc:
                        return [f"{role} at {_describe(location)}: {exc}"]
                    return []
                return [
                    f"{role} at {_describe(location)}: {msg}"
                    for msg in values.errors(vectors[name])
                ]

            def resolve(term, messages):
                if term is None:
                    return None
                op, a, b = term
                if op == "order":
                    problems = check(a, Values(order=b))
                    messages.extend(problems)
                    return not problems
                left = resolve(a, messages)
                if left is (op == "any"):
                    return left
                return combine(op, left, resolve(b, messages))

            for role, values in self._checks:
                failures.extend(check(role, values))
                if role in categories:
                    system = categories[role]
                    loc = branch.bindings[RoleRef(role)]
                    attrs = self._ds.variables[loc[1]].attrs
                    # Properties remain operative after projecting away the axis.
                    labels = tuple(attrs[k] for k in system.context)
                    vocabulary = dict(system.vocabularies).get(labels, ())
                    if not vocabulary or not np.isin(vectors[loc[1]], vocabulary).all():
                        failures.append(
                            f"{role} at {_describe(loc)}: expected labels "
                            f"from {vocabulary} for {labels}"
                        )
            for term in branch.deferred:
                messages = []
                result = resolve(term, messages)
                if result is False:
                    failures.extend(messages)
                elif result is None and not needs_length(term):
                    pending.append("unresolved size in coordinate alternative")
            if failures:
                rejected.update(failures)
            else:
                survivors.append(replace(branch, pending=tuple(pending), deferred=()))
        return replace(self._select(survivors, rejected), _checks=())

    def project(self, *roles: str) -> "Report":
        """Retain all requirements, asking for fewer public results."""
        groups = {s.name: s.coordinates for s in self._systems if len(s.coordinates) > 1}
        requested = {role for name in roles for role in groups.get(name, (name,))}
        if not roles or not requested <= {spec.role for spec in self._roles}:
            raise ValueError("select one or more declared roles")
        selected = tuple(spec for spec in self._roles if spec.role in requested)
        choice = summarize(self.choice.branches, tuple(RoleRef(s.role) for s in selected))
        return replace(self, choice=choice, _roles=selected)

    def explain(self) -> str:
        lines = [f"{self.path}  validation={self.validation}, resolution={self.resolution}"]
        if self.pending_coordinates:
            lines.append("  unchecked coordinates: " + ", ".join(self.pending_coordinates))
        for pair in self.pending_grids:
            lines.append("  " + describe_pair(pair))
        for pair, result in self.grid_results:
            lines.append("  " + describe_pair(pair, result))
        for i, spec in enumerate(self._roles):
            locs = sorted({_describe(row[i]) for row in self.choice.confirmed})
            if locs:
                evidence = ""
                if isinstance(spec, Var) and isinstance(spec.source, FromAttr):
                    evidence = " via attrs" + "".join(f"[{key!r}]" for key in spec.source.path)
                lines.append(f"  {spec.role} -> " + " or ".join(locs) + evidence)
        for branch in self.choice.branches:
            lines.extend(f"  {msg}" for msg in (*branch.errors, *branch.pending))
        return "\n".join(lines)

    def bind(self) -> Bound:
        """Only expose objects if all viable branches agree on the projection."""
        if self.resolution != "unique":
            raise ValueError(self.explain())
        (locations,) = self._proofs.confirmed
        sources, values, dims, units, dtypes, sizes = {}, {}, {}, {}, {}, {}
        symbols = {}
        # A concrete array and its fixed pattern determine all its dimension bindings.
        proof = next(b for b in self.choice.branches if b.proven)
        for spec, loc in zip(self._roles, locations, strict=True):
            sources[spec.role] = loc
            if isinstance(spec, Attr):
                owner = self._ds if len(loc) == 2 else self._ds.variables[loc[1]]
                values[spec.role] = owner.attrs[loc[-1]]
                if spec.bind is not None:
                    symbols[spec.bind.symbol] = values[spec.role]
            else:
                values[spec.role] = self._ds[loc[1]]
                metadata = self._ds.variables[loc[1]]
                if spec.dtype is not None and spec.dtype.binds:
                    dtypes[spec.dtype.symbol] = metadata.dtype
                if spec.units is not None:
                    units[spec.role] = spec.units.read(metadata.attrs.get("units"))
                dims.update({ref.key: proof.bindings[ref] for ref in spec.dims})
                for ref in spec.dims:
                    if isinstance(ref, DimRef):
                        length = self._ds.sizes[dims[ref.key]]
                        if isinstance(length, Integral):
                            sizes[ref.key] = int(length)
                            if isinstance(ref.size, SizeRef):
                                sizes[ref.size.key] = int(length)
        for system in self._systems:
            if len(system.coordinates) > 1 and set(system.coordinates) <= values.keys():
                values[system.name] = MappingProxyType(
                    {
                        c: values[r]
                        for c, r in zip(system.components, system.coordinates, strict=True)
                    }
                )
        return Bound(
            self.path,
            MappingProxyType(sources),
            MappingProxyType(dims),
            MappingProxyType(values),
            MappingProxyType(units),
            MappingProxyType(dtypes),
            MappingProxyType(sizes),
            MappingProxyType(symbols),
        )


@dataclass(frozen=True)
class Schema:
    """One immutable set of required roles. Unmentioned fields are allowed."""

    roles: tuple[Var | Attr, ...]
    constraints: tuple[tuple, ...] = ()
    systems: tuple[System, ...] = field(default=(), kw_only=True)
    model: Literal["dataset", "table"] = field(default="dataset", kw_only=True)
    row_key: str | None = field(default=None, kw_only=True)
    _scope: object = field(default_factory=object, compare=False, repr=False, kw_only=True)
    _families: tuple[tuple[str, str], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.roles, tuple) or not self.roles:
            raise ValueError("expected a nonempty tuple of roles")
        if len({s.role for s in self.roles}) != len(self.roles):
            raise ValueError("duplicate role")
        if self.model not in ("dataset", "table"):
            raise ValueError("unknown schema model")
        if self.model == "table":
            columns = {s.role: s for s in self.roles if isinstance(s, Var)}
            if not columns or any(
                s.of is not None
                or type(s.dims) is not tuple
                or len(s.dims) != 1
                or not isinstance(s.dims[0], DimRef)
                or s.dims[0].key != ROW
                or s.dims[0].name is not None
                for s in columns.values()
            ):
                raise ValueError("a table schema requires columns on one implicit row dimension")
            if any(s.external or len(s.coordinates) != 1 for s in self.systems):
                raise ValueError("table systems require a single coordinate column")
            if self.row_key is not None:
                if type(self.row_key) is not str or type(columns.get(self.row_key)) is not Var:
                    raise ValueError("expected a declared column as the table row key")
                kinds = columns[self.row_key].field(self.row_key).kinds
                if kinds and not set(kinds).intersection(KEY_KINDS):
                    raise ValueError("a table row key requires an integer or text dtype")
        elif self.row_key is not None:
            raise ValueError("only table schemas can declare a row key")
        arrays = {s.role for s in self.roles if isinstance(s, Var)}
        tables = {}
        anchors = set()
        types, type_anchors = {}, set()
        for spec in self.roles:
            if isinstance(spec, Attr):
                _keys(spec.keys)
                if spec.owner is not None and spec.owner not in arrays:
                    raise ValueError(f"unknown attribute owner {spec.owner!r}")
            else:
                if (dt := spec.dtype) is not None:
                    if not isinstance(dt, DTypeRule):
                        raise TypeError("expected a compiled dtype rule")
                    if (
                        spec.of is not None
                        and isinstance(spec.of, ArrayLink)
                        and spec.of.dtype is not None
                    ):
                        raise ValueError("choose either a local or a symbolic dtype rule")
                    if types.setdefault(dt.symbol, dt.kinds) != dt.kinds:
                        raise ValueError(f"conflicting dtype definitions for {dt.symbol!r}")
                    if dt.binds:
                        type_anchors.add(dt.symbol)
                if (rule := spec.units) is not None:
                    if not isinstance(rule, UnitRule):
                        raise TypeError("expected a compiled unit rule")
                    if tables.setdefault(rule.symbol, rule.table) != rule.table:
                        raise ValueError(f"conflicting unit tables for {rule.symbol!r}")
                    if rule.binds:
                        anchors.add(rule.symbol)
                if not isinstance(spec.dims, tuple):
                    raise TypeError("expected tuple of dimension references")
                if (
                    isinstance(spec, Coord)
                    and spec.values is not None
                    and (not isinstance(spec.values, Values) or len(spec.dims) != 1)
                ):
                    raise ValueError("coordinate checks require Values and one axis")
                if isinstance(spec.source, FromAttr):
                    if not isinstance(spec.source.path, tuple):
                        raise TypeError("expected tuple of literal attribute keys")
                    _keys(spec.source.path)
                elif spec.source is not None:
                    _keys(spec.source)
        _value_domains(self.roles)
        validate_systems(self.systems, self.roles)
        data = {s.role: s for s in self.roles if isinstance(s, Var) and not isinstance(s, Coord)}
        parents = {}
        for child in self.roles:
            if not isinstance(child, Var) or child.of is None:
                continue
            if not isinstance(child.of, ArrayLink) or isinstance(child, Coord):
                raise TypeError("array links require a data variable and an ArrayLink")
            parent = data.get(child.of.parent)
            if parent is None:
                raise ValueError(f"{child.role}: unknown parent array {child.of.parent!r}")
            # Each lookup consumes the parent prefix up to the matching axis.
            remaining = iter(parent.dims)
            if any(dim not in remaining for dim in child.dims):
                raise ValueError(f"{child.role}: expected an ordered subset of {parent.role} axes")
            parents[child.role] = parent.role
        object.__setattr__(self, "_families", tuple(sorted(family_roots(parents).items())))
        if missing := types.keys() - type_anchors:
            raise ValueError(f"missing direct dtype binding for {sorted(missing)}")
        if missing := tables.keys() - anchors:
            raise ValueError(f"missing concrete unit binding for {sorted(missing)}")
        check_refs(tuple(s.field(s.role) for s in self.roles if isinstance(s, Var)))
        if type(self.constraints) is not tuple:
            raise TypeError("expected an immutable tuple of predicates")
        if self.constraints:
            refs = Refs(self)
            if any(sort(refs, term) != "predicate" for term in self.constraints):
                raise TypeError("expected a predicate at the root of each constraint")
            terms = tuple(dict.fromkeys(conjunction(self.constraints)))
            object.__setattr__(self, "constraints", terms)
            propagate(*size_rules(self))

    def refine(self, *predicates: Expr) -> "Schema":
        """Add requirements on the same selected roles, preserving the original schema."""
        terms = list(self.constraints)
        for predicate in predicates:
            if not isinstance(predicate, Expr) or predicate.sort != "predicate":
                raise TypeError("refine expects predicates")
            if predicate.scope.schema._scope is not self._scope:
                raise ValueError("predicate belongs to a different schema")
            if predicate.tree not in terms:
                terms.append(predicate.tree)
        return replace(self, constraints=tuple(terms))

    def infer(
        self,
        *sizes: Expr,
        given: Mapping[Expr, int] | None = None,
        budget: int = 256,
    ) -> Inference:
        """Query the size constraints without opening data.

        Project onto the given axis lengths. The result concerns the integer
        fragment only. Metadata, source selection and coordinate checks still
        require a match. The budget counts search states.
        """
        return infer(self, sizes, {} if given is None else given, budget)

    def to_json(self) -> str:
        """Export inert core declarations with shared dimensions defined once."""
        from .codec import dumps

        return dumps(self)

    def feeds(
        self,
        consumer: "Schema",
        *,
        roles: Mapping[str, str] | None = None,
        budget: int = 256,
    ) -> "Compatibility":
        """Check directed acceptance with an optional consumer-to-producer role mapping.

        The result concerns the same selected locations. It neither binds a node
        nor guarantees that discovery will yield just one assignment.
        """
        from .compatibility import compare

        return compare(self, consumer, {} if roles is None else roles, budget)

    @staticmethod
    def from_json(document: str) -> "Schema":
        """Restore a compiled schema without importing its original authoring package."""
        from .codec import loads

        return loads(document)

    def with_sources(self, **sources) -> "Schema":
        """Specialize only physical selectors, retaining all shared constraints."""
        unknown = sources.keys() - {s.role for s in self.roles if isinstance(s, Var)}
        if unknown:
            raise ValueError(f"unknown array roles: {sorted(unknown)}")
        return replace(
            self,
            roles=tuple(
                replace(s, source=sources[s.role]) if s.role in sources else s for s in self.roles
            ),
        )

    def match(self, node: xr.Dataset | xr.DataTree | pd.DataFrame | pa.Table) -> Report:
        """Match the observed representation. A successful match never implies a cast."""
        return self._search(node)

    def plan(
        self,
        node: xr.Dataset | xr.DataTree,
        *,
        dtypes: Mapping[str, object] | None = None,
        units: Mapping[str, str] | None = None,
        casting: Literal["safe", "same_kind"] = "safe",
    ) -> "ConversionPlan":
        """Resolve explicit targets to one metadata-only plan, without reading array values."""
        from .conversion import make_plan

        return make_plan(self, node, dtypes=dtypes, units=units, casting=casting)

    def _search(self, node, targets=None, *, key_roles: Collection[str] = ()) -> Report:
        """Use the same candidate search for strict and requested representations."""
        arrays = [s for s in self.roles if isinstance(s, Var)]
        attrs = [s for s in self.roles if isinstance(s, Attr)]
        exports = tuple(RoleRef(s.role) for s in self.roles)
        path = "/"
        try:
            if self.model == "table":
                ds = table_view(node)
            elif isinstance(node, (xr.Dataset, xr.DataTree)):
                if isinstance(node, xr.DataTree):
                    path, node = node.path, node.to_dataset()
                # Freeze the variable map and attributes for subsequent projections.
                ds = node.copy(deep=False)
            else:
                raise TypeError("expected an xarray Dataset or DataTree for a dataset schema")
        except (ValueError, TypeError) as exc:
            branch = Match(path, MappingProxyType({}), (str(exc),), ())
            return Report(path, summarize((branch,), exports), None, self.roles)
        options, errors, survivors = {}, set(), []
        for s in arrays:
            try:
                options[s.role] = _names(ds, s)
                if not options[s.role]:
                    errors.add(f"{s.role}: no candidates")
            except (ValueError, TypeError) as exc:
                errors.add(str(exc))

        by_role = {s.role: s for s in arrays}
        families = dict(self._families)

        def check_related(spec, name, locations):
            # Check both directions because search order follows candidate counts.
            root = families.get(spec.role)
            if root is None:
                return True
            for role, loc in locations.items():
                if families.get(role) != root:
                    continue
                if loc[1] == name:
                    errors.add(
                        f"{spec.role} and {role} require distinct variables, both selected {name!r}"
                    )
                    return False
                other = by_role[role]
                if spec.of and spec.of.parent == role:
                    parent, child, a, b = other, spec, loc[1], name
                elif other.of and other.of.parent == spec.role:
                    parent, child, a, b = spec, other, name, loc[1]
                else:
                    continue
                msg = child.of.check_dtype(dtype_at(parent, a), dtype_at(child, b))
                if msg:
                    errors.add(f"{child.role} ({b!r}) linked to {parent.role} ({a!r}): {msg}")
                    return False
            return True

        def dtype_at(spec, name):
            if targets is not None and spec.role in targets.dtypes:
                return targets.dtypes[spec.role]
            return ds.variables[name].dtype

        def check_dtypes(locations):
            # Collect direct observations first. T.real never chooses T.
            anchors = {}
            uses = []
            for spec in arrays:
                rule = spec.dtype
                if rule is None:
                    continue
                loc = locations[spec.role]
                site = f"{spec.role} at {_describe(loc)}"
                observed = dtype_at(spec, loc[1])
                if rule.binds:
                    anchors.setdefault(rule.symbol, (site, observed))
                uses.append((site, rule, observed))
            for site, rule, observed in uses:
                origin, reference = anchors[rule.symbol]
                try:
                    expected = rule.resolve(reference)
                except ValueError as exc:
                    errors.add(f"{site}: {exc}")
                    return False
                if observed != expected:
                    errors.add(
                        f"{site}: expected {rule.label} = {expected}, got {observed}, "
                        f"with {rule.symbol} = {reference} at {origin}"
                    )
                    return False
            return True

        def check_units(locations):
            # Each candidate has its own environment. A dimensional use may be
            # visited before the array that binds the scale of a symbol.
            anchors, uses = {}, []
            observed_units = {}
            for spec in arrays:
                rule = spec.units
                if rule is None:
                    continue
                loc = locations[spec.role]
                where = f"{spec.role} at {_describe(loc)}"
                try:
                    observed = rule.read(ds.variables[loc[1]].attrs.get("units"))
                    if targets is not None:
                        observed = targets.units.get(spec.role, observed)
                except ValueError as exc:
                    errors.add(f"{where}: {exc}")
                    return False
                if rule.binds:
                    anchors.setdefault(rule.symbol, (where, observed))
                observed_units[spec.role] = observed
                uses.append((where, rule, observed))
            for where, rule, observed in uses:
                origin, reference = anchors[rule.symbol]
                try:
                    rule.check(observed, reference)
                except ValueError as exc:
                    power = "" if rule.power == 1 else f"**{rule.power}"
                    errors.add(
                        f"{where} ({observed.spelling!r}): {exc} for {rule.symbol}{power} "
                        f"bound by {origin} ({reference.spelling!r})"
                    )
                    return False
            return observed_units

        def constrain(bindings, locations, pending, units):
            sizes = {}
            dtypes = {}
            for spec in arrays:
                name = locations[spec.role][1]
                dtypes[spec.role] = dtype_at(spec, name)
                for dim in spec.dims:
                    if isinstance(dim, DimRef):
                        n = ds.sizes[bindings[dim]]
                        if isinstance(n, Integral):
                            sizes[dim.key] = int(n)
            deferred = []
            for term in self.constraints:
                outcome = evaluate(term, sizes, dtypes, units)
                if outcome is False:
                    details = []
                    for op, name, *_ in dict.fromkeys(leaves(term)):
                        if op == "size":
                            details.append(f"{name}.size={sizes.get(name, 'unknown')}")
                        elif op in ("dtype", "unit"):
                            actual = dtypes[name] if op == "dtype" else units[name].spelling
                            details.append(f"{_describe(locations[name])}.{op}={actual}")
                    sources = ", ".join(
                        f"{k}={v[1]!r}" for k, v in locations.items() if k in dtypes
                    )
                    errors.add(
                        f"{path} failed {describe(term)} for {sources} ({', '.join(details)})"
                    )
                    return None
                if needs_length(outcome):
                    pending = (*pending, f"{path} unknown length for {describe(term)}")
                if isinstance(outcome, tuple):
                    deferred.append(outcome)
            if pending:
                # An inferred length may rule out a branch. It cannot discharge a missing read.
                domains, rules = size_rules(self)
                facts = tuple(("eq", ("size", name), n) for name, n in sizes.items())
                try:
                    propagate(domains, rules + facts)
                except Conflict as exc:
                    errors.add(f"{locations!r}: {exc}")
                    return None
            return Match(path, MappingProxyType(bindings), (), pending, tuple(deferred))

        def visit(jobs, fields, locations, result, symbols):
            if not jobs:
                if not check_dtypes(locations) or (units := check_units(locations)) is False:
                    return
                if targets is not None:
                    try:
                        targets.describe(arrays, ds, locations)
                    except (ValueError, OverflowError) as exc:
                        errors.add(str(exc))
                        return
                bindings = {**result.bindings, **{RoleRef(k): v for k, v in locations.items()}}
                if self.constraints:
                    if candidate := constrain(bindings, locations, result.pending, units):
                        survivors.append(candidate)
                else:
                    survivors.append(Match(path, MappingProxyType(bindings), (), result.pending))
                return
            spec, *rest = jobs
            if isinstance(spec, Attr):
                parent = locations[spec.owner] if spec.owner is not None else ()
                owner = ds.variables[parent[1]] if parent else ds
                for key in _keys(spec.keys):
                    loc = (*parent, "attrs", key)
                    value = owner.attrs.get(key)
                    if not isinstance(value, (str, int, float, bool)):
                        errors.add(f"{spec.role}: missing or incompatible {_describe(loc)}")
                        continue
                    if targets is not None and key == "units" and spec.owner in targets.units:
                        value = targets.units[spec.owner].spelling
                    try:
                        branch = spec._observe(value, loc, symbols)
                    except ValueError as exc:
                        errors.add(str(exc))
                        continue
                    visit(rest, fields, {**locations, spec.role: loc}, result, branch)
                return

            space = (
                "columns"
                if isinstance(ds, TableView)
                else ("coords" if isinstance(spec, Coord) else "data_vars")
            )
            key_role = spec.role == self.row_key or spec.role in key_roles
            for name in options[spec.role]:
                if isinstance(ds, TableView):
                    column = ds.variables.get(name)
                    kind = (
                        column.dtype.kind
                        if column is not None and column.dtype is not None
                        else None
                    )
                    if key_role and kind is not None and kind not in KEY_KINDS:
                        errors.add(
                            f"{spec.role}: row key requires an integer or text column ({name!r})"
                        )
                        continue
                    if not key_role and kind == "O":
                        errors.add(f"{spec.role}: unsupported object column {name!r}")
                        continue
                trial = (*fields, spec.field(name))
                evidence = match_node(ds, trial)
                if evidence.errors:
                    errors.update(f"{spec.role}: {msg}" for msg in evidence.errors)
                    continue
                if check_related(spec, name, locations):
                    visit(rest, trial, {**locations, spec.role: (space, name)}, evidence, symbols)

        if not errors:
            jobs = [a for a in attrs if a.owner is None]
            for s in sorted(arrays, key=lambda s: (len(options[s.role]), s.role)):
                jobs.append(s)
                jobs.extend(a for a in attrs if a.owner == s.role)
            visit(jobs, (), {}, match_node(ds, ()), {})
        checks = ()
        if survivors:
            checks = tuple(
                (s.role, s.values) for s in arrays if isinstance(s, Coord) and s.values is not None
            )
            if self.row_key is not None:
                checks = ((self.row_key, None), *checks)
        if not survivors:
            survivors.append(Match(path, MappingProxyType({}), tuple(sorted(errors)), ()))
        elif any(s.external for s in self.systems):
            survivors = [replace(b, grids=internal_pairs(self.systems, ds, b)) for b in survivors]
        return Report(
            path, summarize(tuple(survivors), exports), ds, self.roles, checks, self.systems
        )
