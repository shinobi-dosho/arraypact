"""Compose independently compiled contracts, retaining joint candidate identities."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations, product
from numbers import Integral
from types import MappingProxyType

import numpy as np
from pandas import isna

from .matcher import DimRef, Match, RoleRef
from .metadata import Scalar, ValueRule, ValueVar, literal
from .roles import Attr, Bound, Coord, Report, Schema, Var, _value_domains
from .systems import GridPair, GridResult, System, check_pairs, describe_pair, names, views
from .units import Unit
from .values import IDENTIFIER_KINDS, identifier_index

Path = tuple[str, ...]


@dataclass(frozen=True)
class _Slot:
    member: str
    name: str
    kind: str
    rule: ValueRule | None = None
    system: System | None = None


def _resolve(member, schema, role, prop=None):
    by_name = {r.role: r for r in schema.roles}
    var = by_name.get(role)
    system = next((s for s in schema.systems if s.name == role), None)
    symbols = {r.bind.symbol: r.bind for r in schema.roles if isinstance(r, Attr) and r.bind}
    if prop == "size":
        dims = {
            d.key
            for r in schema.roles
            if isinstance(r, Var)
            for d in r.dims
            if isinstance(d, DimRef)
        }
        if isinstance(var, Var) and len(var.dims) == 1 and isinstance(var.dims[0], DimRef):
            role = var.dims[0].key
        elif role not in dims:
            raise ValueError(f"{member}.{role} needs one fixed axis for size")
        return _Slot(member, role, "size")
    if prop in ("dtype", "unit") and isinstance(var, Var):
        return _Slot(member, role, prop)
    if system is not None and prop is not None:
        symbol = dict(system.properties).get(prop)
        if symbol is not None:
            return _Slot(member, symbol, "value", symbols[symbol])
    if prop is None:
        if role in symbols:
            same_binding = isinstance(var, Attr) and var.bind == symbols[role]
            if system is not None or (var is not None and not same_binding):
                raise ValueError(
                    f"ambiguous reference {member}.{role}: a value symbol shares this name "
                    "with a role or coordinate system"
                )
            return _Slot(member, role, "value", symbols[role])
        if isinstance(var, Attr) and var.bind:
            return _Slot(member, var.bind.symbol, "value", var.bind)
        for parent in schema.systems:
            if len(parent.coordinates) > 1 and role in parent.coordinates:
                raise ValueError(
                    f"component {role} requires sharing the full {member}.{parent.name}"
                )
        if (
            system is None
            and (isinstance(var, Coord) or schema.model == "table" and isinstance(var, Var))
            and len(var.dims) == 1
            and isinstance(var.dims[0], DimRef)
        ):
            system = System(role, "axis", (var.dims[0].key,), ("value",), (role,))
        if system:
            return _Slot(member, role, "system", system=system)
    raise ValueError(f"unknown shared reference {member}.{role} {prop or ''}")


@dataclass(frozen=True)
class _Reference:
    _bundle: Bundle
    _path: Path

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Reference(self._bundle, (*self._path, name))

    def __getitem__(self, name):
        return _Reference(self._bundle, (*self._path, name))

    @property
    def coordinate_family(self) -> str:
        """Identify the unit convention for a domain-specific alignment predicate."""
        if len(self._path) != 2:
            raise ValueError("expected a coordinate system")
        member, role = self._path
        slot = _resolve(member, dict(self._bundle.members)[member], role)
        if slot.system is None:
            raise TypeError("expected a coordinate system")
        return slot.system.family

    def _op(self, op, other):
        if op != "eq" or len(self._path) != 1:
            raise TypeError("use Eq on a shared bundle value")
        kind = None
        if isinstance(other, ValueVar):
            if len(other.allowed) != 1:
                raise ValueError("expected a concrete value symbol")
            kind, other = other.kind, other.allowed[0]
        literal(other)
        return _Fixed(self._bundle._scope, self._path[0], kind, other)


@dataclass(frozen=True)
class _Fixed:
    scope: object
    name: str
    kind: str | None
    value: Scalar


@dataclass(frozen=True)
class _Group:
    name: str | None
    paths: tuple[Path, ...]
    atol: float | None = None
    fixed: Scalar | None = None
    by: tuple[Path, Path] | None = None
    _typed: tuple | None = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_typed", None if self.fixed is None else literal(self.fixed))


@dataclass(frozen=True)
class _Alignment:
    scope: object
    group: _Group


def Aligned(left: _Reference, right: _Reference, *, atol: float) -> _Alignment:
    """Require a pairwise tolerance in the system's common unit, without unifying symbols."""
    if (
        not isinstance(left, _Reference)
        or not isinstance(right, _Reference)
        or left._bundle._scope is not right._bundle._scope
    ):
        raise TypeError("expected coordinate references in one bundle")
    return _Alignment(left._bundle._scope, _Group(None, (left._path, right._path), atol))


def Keyed(left: _Reference, right: _Reference, *, by: tuple[_Reference, _Reference]) -> _Alignment:
    """Compare two coordinate vectors exactly by unique integer or text identifiers."""
    if (
        type(by) is not tuple
        or len(by) != 2
        or any(not isinstance(ref, _Reference) for ref in (left, right, *by))
    ):
        raise TypeError("expected two coordinate references and a pair of key references")
    if any(ref._bundle._scope is not left._bundle._scope for ref in (right, *by)):
        raise TypeError("expected coordinate and key references in one bundle")
    return _Alignment(
        left._bundle._scope,
        _Group(None, (left._path, right._path), by=(by[0]._path, by[1]._path)),
    )


def _check_keyed(slots, group, schemas):
    if (
        group.name is not None
        or group.atol is not None
        or group.fixed is not None
        or len(slots) != 2
        or slots[0].member == slots[1].member
        or type(group.by) is not tuple
        or len(group.by) != 2
    ):
        raise ValueError("keyed alignment requires two coordinate systems in distinct members")
    for slot, path in zip(slots, group.by, strict=True):
        if (
            slot.system is None
            or len(slot.system.dims) != 1
            or len(slot.system.coordinates) != 1
            or type(path) is not tuple
            or len(path) != 2
            or not all(type(k) is str and k for k in path)
            or path[0] != slot.member
            or path[1] == slot.system.coordinates[0]
        ):
            raise ValueError("each key must name a distinct local role on the coordinate axis")
        key = next((r for r in schemas[slot.member].roles if r.role == path[1]), None)
        if (
            not isinstance(key, Var)
            or len(key.dims) != 1
            or not isinstance(key.dims[0], DimRef)
            or key.dims[0].key != slot.system.dims[0]
        ):
            raise ValueError("each key must use the same local axis as its coordinate")
        kinds = key.field(key.role).kinds
        if kinds and not set(kinds).intersection(IDENTIFIER_KINDS):
            raise ValueError("keyed alignment requires integer or text identifiers")


def _check_slots(slots, group, schemas):
    first = slots[0]
    if any(s.kind != first.kind for s in slots):
        raise TypeError("cannot share different kinds of requirements")
    if group.by is not None:
        _check_keyed(slots, group, schemas)
    elif group.atol is not None:
        if (
            group.name is not None
            or len(slots) != 2
            or first.kind != "system"
            or type(group.atol) not in (int, float)
            or not 0 <= group.atol < float("inf")
        ):
            raise ValueError("alignment requires two systems and a finite nonnegative tolerance")
    elif group.name is None:
        raise ValueError("a share needs a name")
    if group.fixed is not None and first.kind not in ("value", "size"):
        raise TypeError("only shared scalar values and sizes accept a literal")
    if first.kind == "value":
        common = None if group.fixed is None else {literal(group.fixed)}
        for s in slots:
            if s.rule.kind != first.rule.kind:
                raise TypeError(f"incompatible value kinds for {group.name}")
            domain = _value_domains(schemas[s.member].roles)[s.name]
            if domain:
                common = domain if common is None else common & domain
        if common is not None and not common:
            raise ValueError(f"conflicting requirements for {group.name}")
    elif first.kind == "size":
        if group.fixed is not None and (type(group.fixed) is not int or group.fixed < 0):
            raise ValueError("expected a nonnegative size")
        sizes = {
            d.size
            for s in slots
            for v in schemas[s.member].roles
            if isinstance(v, Var)
            for d in v.dims
            if isinstance(d, DimRef) and d.key == s.name and type(d.size) is int
        }
        if group.fixed is not None:
            sizes.add(group.fixed)
        if len(sizes) > 1:
            raise ValueError(f"conflicting lengths for {group.name}")
    elif first.kind == "system":
        ref = first.system
        if group.atol is not None and not ref.external:
            for s in slots:
                roles = {v.role: v for v in schemas[s.member].roles}
                if len(s.system.coordinates) != 1:
                    raise TypeError("tolerance requires a numeric axis or an external grid")
                coord = roles[s.system.coordinates[0]]
                kinds = coord.field(coord.role).kinds
                if not kinds or set(kinds) - set("fiu"):
                    raise TypeError("tolerance requires an explicitly numeric axis")
        for s in slots[1:]:
            system = s.system
            if (
                system.family != ref.family
                or system.external != ref.external
                or len(system.dims) != len(ref.dims)
                or system.components != ref.components
                or system.context != ref.context
                or system.scales != ref.scales
            ):
                raise TypeError(f"incompatible coordinate systems for {group.name or 'alignment'}")

        for prop, _ in ref.properties:
            if all(prop in dict(slot.system.properties) for slot in slots):
                props = tuple(
                    _resolve(slot.member, schemas[slot.member], slot.name, prop) for slot in slots
                )
                _check_slots(props, _Group(group.name or prop, group.paths), schemas)


@dataclass(frozen=True)
class Bundle:
    """An immutable collection of local schemas and explicit cross-node obligations."""

    members: tuple[tuple[str, Schema], ...]
    _groups: tuple[_Group, ...] = ()
    _slots: tuple[tuple[_Slot, ...], ...] = field(init=False, repr=False, compare=False)
    _scope: object = field(default_factory=object, repr=False, compare=False)

    def __post_init__(self):
        if type(self._groups) is not tuple or not all(isinstance(g, _Group) for g in self._groups):
            raise TypeError("expected a tuple of sharing rules")
        if type(self.members) is not tuple or any(
            type(m) is not tuple or len(m) != 2 or not isinstance(m[1], Schema)
            for m in self.members
        ):
            raise TypeError("expected named schemas")
        schemas = dict(self.members)
        names(
            tuple(n for n, _ in self.members)
            + tuple(g.name for g in self._groups if g.name is not None),
            "bundle",
        )
        if not schemas:
            raise ValueError("empty bundle")
        slots = []
        for group in self._groups:
            if len(group.paths) < 2 or any(
                type(path) is not tuple
                or len(path) not in (2, 3)
                or not all(type(k) is str and k for k in path)
                or path[0] not in schemas
                for path in group.paths
            ):
                raise ValueError("expected at least two local references")
            if len(set(group.paths)) != len(group.paths):
                raise ValueError("duplicate reference in one share")
            row = tuple(_resolve(path[0], schemas[path[0]], *path[1:]) for path in group.paths)
            _check_slots(row, group, schemas)
            slots.append(row)
        object.__setattr__(self, "_slots", tuple(slots))

    def _reference(self, name):
        if name not in dict(self.members) and all(g.name != name for g in self._groups):
            raise ValueError(f"unknown bundle member or share {name!r}")
        return _Reference(self, (name,))

    def share(self, **groups: tuple[_Reference, ...]) -> Bundle:
        """Require one observed binding for each named group of references."""
        added = []
        for name, refs in groups.items():
            if type(refs) is not tuple or not all(
                isinstance(r, _Reference) and r._bundle._scope is self._scope for r in refs
            ):
                raise TypeError("expected references from this bundle")
            added.append(_Group(name, tuple(r._path for r in refs)))
        return replace(self, _groups=(*self._groups, *added))

    def refine(self, *requirements: _Fixed | _Alignment) -> Bundle:
        """Restrict a shared value or request an explicit pairwise comparison."""
        groups = list(self._groups)
        for req in requirements:
            if not isinstance(req, (_Fixed, _Alignment)) or req.scope is not self._scope:
                raise TypeError("expected a requirement from this bundle")
            if isinstance(req, _Alignment):
                groups.append(req.group)
                continue
            for i, g in enumerate(groups):
                if g.name == req.name:
                    slot = self._slots[i][0]
                    if req.kind and (slot.rule is None or req.kind != slot.rule.kind):
                        raise TypeError("incompatible value kinds")
                    if g.fixed is not None and literal(g.fixed) != literal(req.value):
                        raise ValueError(f"conflicting constraints on {req.name}")
                    groups[i] = replace(g, fixed=req.value)
                    break
            else:
                raise ValueError(f"unknown share {req.name!r}")
        return replace(self, _groups=tuple(groups))

    def match(self, **nodes) -> BundleReport:
        """Resolve local alternatives jointly without merging datasets or reading vectors."""
        if nodes.keys() != dict(self.members).keys():
            raise ValueError(f"expected bundle inputs {tuple(dict(self.members))}")
        keys = {}
        for group in self._groups:
            for member, role in group.by or ():
                keys.setdefault(member, set()).add(role)
        reports = {
            member: (
                schema._search(nodes[member], key_roles=keys[member])
                if schema.model == "table" and member in keys
                else schema.match(nodes[member])
            )
            for member, schema in self.members
        }
        failures = {f"{k}: {r.explain()}" for k, r in reports.items() if r.validation == "invalid"}
        rows = []
        if not failures:
            linked = {s.member for slots in self._slots for s in slots}
            choices = []
            # Fully proven, independent members cannot lose candidates later.
            # Two joint alternatives suffice to prove ambiguity across all of them.
            limit = 2
            for name, report in reports.items():
                options = report.choice.branches
                if (
                    name not in linked
                    and len(options) > 1
                    and not report._checks
                    and all(b.proven for b in options)
                ):
                    options = options[:limit]
                    limit = 1
                choices.append(options)
            for branches in product(*choices):
                try:
                    rows.append(_candidate(self, reports, branches))
                except ValueError as exc:
                    failures.add(str(exc))
        return BundleReport(
            MappingProxyType(reports), tuple(rows), () if rows else tuple(sorted(failures))
        )

    def to_json(self) -> str:
        """Serialize member schemas and typed, local sharing paths as data."""
        keyed = any(g.by is not None for g in self._groups)
        doc = {
            "format": "arraypact/bundle/v2" if keyed else "arraypact/bundle/v1",
            "members": [[key, json.loads(schema.to_json())] for key, schema in self.members],
            "groups": [
                {"kind": "keyed", "paths": g.paths, "by": g.by}
                if g.by is not None
                else {"name": g.name, "paths": g.paths, "atol": g.atol, "fixed": g.fixed}
                for g in self._groups
            ],
        }
        return json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n"

    @classmethod
    def from_json(cls, document: str) -> Bundle:
        """Load a bundle and recheck all cross-member paths and constraints."""
        from .codec import _members, _str, _tuple, _unexpected, _unique

        doc = json.loads(document, object_pairs_hook=_unique, parse_constant=_unexpected)
        _members(doc, ("format", "members", "groups"))
        keyed = doc["format"] == "arraypact/bundle/v2"
        if not keyed and doc["format"] != "arraypact/bundle/v1":
            raise ValueError("unsupported bundle format")
        members = []
        for pair in _tuple(doc["members"]):
            name, spec = _tuple(pair)
            members.append((_str(name), Schema.from_json(json.dumps(spec, allow_nan=False))))
        groups = []
        for record in _tuple(doc["groups"]):
            if keyed and isinstance(record, dict) and record.get("kind") == "keyed":
                _members(record, ("kind", "paths", "by"))
                paths = tuple(_tuple(path) for path in _tuple(record["paths"]))
                by = tuple(_tuple(path) for path in _tuple(record["by"]))
                groups.append(_Group(None, paths, by=by))
                continue
            _members(record, ("name", "paths", "atol", "fixed"))
            paths = tuple(_tuple(path) for path in _tuple(record["paths"]))
            groups.append(_Group(record["name"], paths, record["atol"], record["fixed"]))
        if keyed and not any(g.by is not None for g in groups):
            raise ValueError("expected a keyed alignment")
        return cls(tuple(members), tuple(groups))


def bundle(**members: Schema) -> Bundle:
    """Compose dataset and table contracts without modifying their local scopes."""
    return Bundle(tuple(members.items()))


@dataclass(frozen=True)
class _Coordinates:
    roles: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Vector:
    member: str
    role: str
    source: str
    factor: float | None

    def __str__(self):
        return f"{self.member}.{self.role} ({self.source!r})"


@dataclass(frozen=True)
class _Comparison:
    label: str
    coordinates: tuple[_Vector, ...]
    atol: float
    keys: tuple[_Vector, ...] = ()


@dataclass(frozen=True)
class _Row:
    branches: tuple[Match, ...]
    bindings: tuple[tuple[str, object], ...]
    comparisons: tuple[_Comparison, ...]
    grids: tuple[GridPair, ...]
    missing: tuple[str, ...]


def _same_coordinates(left, right, left_scale, right_scale, atol):
    """Compare stored numbers without first rounding their scaled representations."""
    kinds = {left.dtype.kind, right.dtype.kind}
    if "c" in kinds and kinds & set("iuf"):
        if left.imag.any() or right.imag.any():
            return False
        left, right = left.real, right.real
        kinds = {left.dtype.kind, right.dtype.kind}
    if not kinds <= set("iuf"):
        if len(kinds) > 1 and not kinds <= set("UTO"):
            return False
        try:
            if kinds & set("Mm") and left.dtype != right.dtype:
                # Converting to a finer unit can wrap on older NumPy versions.
                dtype = np.result_type(left, right)
                x, y = left.astype(dtype, copy=False), right.astype(dtype, copy=False)
                return (
                    np.array_equal(x, y)
                    and np.array_equal(x.astype(left.dtype, copy=False), left)
                    and np.array_equal(y.astype(right.dtype, copy=False), right)
                )
            return np.array_equal(left, right)
        except (OverflowError, TypeError, ValueError):
            return False
    # Direct equality is safe unless NumPy would promote integers to floating point.
    promote_int = kinds & set("iu") and np.result_type(left, right).kind == "f"
    if left_scale == right_scale and not atol and not promote_int:
        return np.array_equal(left, right)
    if "f" in kinds and not (np.isfinite(left).all() and np.isfinite(right).all()):
        return False

    def exact(x):
        return int(x) if isinstance(x, Integral) else Fraction(*x.as_integer_ratio())

    # Even a shared scale can merge adjacent floats before a tolerance comparison.
    x_scale, y_scale = Fraction(left_scale or 1), Fraction(right_scale or 1)
    limit = Fraction(atol)
    return all(
        abs(exact(x) * x_scale - exact(y) * y_scale) <= limit
        for x, y in zip(left.flat, right.flat, strict=True)
    )


def _missing_coordinates(values):
    # StringDType can use None as its missing sentinel. Inspect the Python
    # representation in that case without coercing other coordinate dtypes.
    observed = values.astype(object) if values.dtype.kind == "T" else values
    return np.ma.is_masked(observed) or isna(observed).any()


def _candidate(bundle, reports, branches):
    schemas = dict(bundle.members)
    selected = dict(zip(reports, branches, strict=True))
    grids = []
    for name, branch in selected.items():
        for pair in branch.grids:
            grids.append(
                GridPair(replace(pair.left, member=name), replace(pair.right, member=name))
            )
    comparisons, bindings, missing = [], [], []

    def location(member, role):
        return selected[member].bindings[RoleRef(role)]

    def array(member, role):
        return reports[member]._ds.variables[location(member, role)[1]]

    def symbol(member, name):
        for a in schemas[member].roles:
            if isinstance(a, Attr) and a.bind and a.bind.symbol == name:
                loc = location(member, a.role)
                ds = reports[member]._ds
                owner = ds if len(loc) == 2 else ds.variables[loc[1]]
                return owner.attrs[loc[-1]]
        raise ValueError(f"missing symbol {member}.{name}")

    def compared_in_context(slot, symbol):
        return any(
            isinstance(a, Attr)
            and a.owner in slot.system.coordinates
            and a.bind
            and a.bind.symbol == symbol
            and location(slot.member, a.role)[-1] in slot.system.context
            for a in schemas[slot.member].roles
        )

    def size(member, dim):
        b = selected[member]
        ref = next(k for k in b.bindings if isinstance(k, DimRef) and k.key == dim)
        value = reports[member]._ds.sizes[b.bindings[ref]]
        if not isinstance(value, Integral):
            missing.append(f"{member}.{dim}: unknown length")
            return None
        return int(value)

    def scalar(s):
        if s.kind == "value":
            return symbol(s.member, s.name)
        if s.kind == "size":
            return size(s.member, s.name)
        var = array(s.member, s.name)
        if s.kind == "dtype":
            return var.dtype
        spec = next(r for r in schemas[s.member].roles if r.role == s.name)
        text = var.attrs.get("units")
        if spec.units:
            return spec.units.read(text)
        if not isinstance(text, str) or not text:
            raise ValueError(f"{s.member}.{s.name}: missing units")
        return text

    for group, slots in zip(bundle._groups, bundle._slots, strict=True):
        label = group.name or ("keyed alignment" if group.by is not None else "alignment")
        where = tuple(".".join(p) for p in group.paths)
        atol = group.atol or 0.0
        first = slots[0]
        if first.kind != "system":
            values = [scalar(s) for s in slots]
            if first.kind == "unit":
                if all(isinstance(u, Unit) for u in values):
                    values = [(u.dimension, u.scale) for u in values]
                else:
                    # A raw spelling has no table from which to infer equivalent units.
                    values = [u.spelling if isinstance(u, Unit) else u for u in values]
            expected = (
                group.fixed
                if group.fixed is not None
                else next((v for v in values if v is not None), None)
            )
            for value in values:
                if expected is None or value is None:
                    continue
                if (
                    literal(value) != literal(expected)
                    if first.kind == "value"
                    else value != expected
                ):
                    raise ValueError(
                        f"{label}: conflicting bindings {dict(zip(where, values, strict=True))}, "
                        f"required {expected!r}"
                    )
            bindings.append((label, expected))
            continue
        shapes = [tuple(size(s.member, d) for d in s.system.dims) for s in slots]
        if any(
            len({n for n in lengths if n is not None}) > 1 for lengths in zip(*shapes, strict=True)
        ):
            raise ValueError(f"{label}: different domains {dict(zip(where, shapes, strict=True))}")
        properties = [
            {k: literal(symbol(s.member, v)) for k, v in s.system.properties} for s in slots
        ]
        common = set(properties[0]).intersection(*properties[1:])
        if any(
            k not in common and not compared_in_context(s, symbol)
            for s in slots
            for k, symbol in s.system.properties
        ) or any(a[k] != b[k] for a, b in combinations(properties, 2) for k in a.keys() & b.keys()):
            raise ValueError(f"{label}: conflicting coordinate properties {where}: {properties}")
        if first.system.external:
            groups = [
                tuple(views(s.system, reports[s.member]._ds, selected[s.member], s.member))
                for s in slots
            ]
            for a, b in combinations(groups, 2):
                grids.extend(GridPair(x, y, atol) for x, y in product(a, b))
            if group.name:
                bindings.append((label, tuple(view for g in groups for view in g)))
            continue
        for component in range(len(first.system.coordinates)):
            vectors = []
            contexts = []
            for s in slots:
                role = s.system.coordinates[component]
                var = array(s.member, role)
                attrs = var.attrs
                context = tuple(attrs.get(k) for k in s.system.context)
                if not all(isinstance(x, str) and x.strip() for x in context):
                    raise ValueError(f"{s.member}.{role}: expected explicit {s.system.context}")
                unit = attrs.get("units")
                factor = None
                if s.system.scales:
                    if (
                        not isinstance(unit, str)
                        or (factor := dict(s.system.scales).get(unit)) is None
                    ):
                        raise ValueError(f"{s.member}.{role}: unsupported coordinate units")
                else:
                    if unit is not None and not isinstance(unit, str):
                        raise ValueError(f"{s.member}.{role}: invalid coordinate units")
                    context = (*context, unit)
                contexts.append(context)
                vectors.append(_Vector(s.member, role, location(s.member, role)[1], factor))
            if any(c != contexts[0] for c in contexts):
                raise ValueError(f"{label}: incompatible coordinate metadata {where}: {contexts}")
            keys = []
            for (member, role), coord in zip(group.by or (), vectors, strict=group.by is not None):
                source = location(member, role)[1]
                if source == coord.source:
                    raise ValueError(f"{label}: {member}.{role} and {coord} share a column/array")
                if array(member, role).dtype.kind not in IDENTIFIER_KINDS:
                    raise ValueError(f"{label}: {member}.{role} needs an integer or text key")
                keys.append(_Vector(member, role, source, None))
            comparisons.append(_Comparison(label, tuple(vectors), atol, tuple(keys)))
        if group.name:
            bindings.append((label, _Coordinates(tuple((s.member, s.name) for s in slots))))
    return _Row(
        tuple(replace(b, grids=()) if b.grids else b for b in branches),
        tuple(bindings),
        tuple(comparisons),
        tuple(dict.fromkeys(grids)),
        tuple(missing),
    )


@dataclass(frozen=True)
class BundleBound:
    """Read-only member bindings and shared results, retaining every native representation."""

    members: Mapping[str, Bound]
    symbols: Mapping[str, object]

    def __getitem__(self, key):
        return self.members[key] if key in self.members else self.symbols[key]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


@dataclass(frozen=True)
class BundleReport:
    """A joint match. No member can be bound before all shared checks are satisfied."""

    _reports: Mapping[str, Report] = field(repr=False)
    _rows: tuple[_Row, ...] = field(repr=False)
    errors: tuple[str, ...]
    grid_results: tuple[tuple[GridPair, GridResult], ...] = ()

    @property
    def pending_grids(self) -> tuple[GridPair, ...]:
        return tuple(dict.fromkeys(p for row in self._rows for p in row.grids))

    @property
    def pending_coordinates(self) -> tuple[str, ...]:
        pending = {}
        for row in self._rows:
            for name, b in zip(self._reports, row.branches, strict=True):
                local = self._reports[name]._select((b,))
                for role in local.pending_coordinates:
                    pending[f"{name}.{role}"] = None
            for comparison in row.comparisons:
                for v in (*comparison.coordinates, *comparison.keys):
                    pending[f"{v.member}.{v.role}"] = None
        return tuple(pending)

    def _proven(self, row):
        return not (row.comparisons or row.grids or row.missing) and all(
            b.proven and not self._reports[key]._checks
            for key, b in zip(self._reports, row.branches, strict=True)
        )

    @property
    def validation(self) -> str:
        if not self._rows:
            return "invalid"
        return "valid" if any(map(self._proven, self._rows)) else "incomplete"

    @property
    def resolution(self) -> str:
        if not self._rows:
            return "invalid"
        proven = sum(map(self._proven, self._rows))
        if proven > 1:
            return "ambiguous"
        return "unique" if proven == len(self._rows) else "incomplete"

    def explain(self) -> str:
        lines = [f"bundle validation={self.validation}, resolution={self.resolution}", *self.errors]
        if self.pending_coordinates:
            lines.append("unchecked coordinates: " + ", ".join(self.pending_coordinates))
        for pair in self.pending_grids:
            lines.append(describe_pair(pair))
        for pair, result in self.grid_results:
            lines.append(describe_pair(pair, result))
        for row in self._rows:
            lines.extend(row.missing)
            for branch in row.branches:
                lines.extend(branch.pending)
        return "\n".join(dict.fromkeys(lines))

    def check_coordinates(self) -> BundleReport:
        """Evaluate local and cross-member checks, reading each selected vector once."""
        if not self.pending_coordinates:
            return self
        caches = {name: {} for name in self._reports}
        checked = {}
        survivors = []
        failures = set()

        def vector(v):
            cache = caches[v.member]
            if v.source not in cache:
                cache[v.source] = self._reports[v.member]._ds.variables[v.source].to_numpy()
            return cache[v.source]

        def compare(comparison):
            label, items, atol = comparison.label, comparison.coordinates, comparison.atol
            order = None
            if comparison.keys:
                indices = []
                for key in comparison.keys:
                    try:
                        indices.append(identifier_index(vector(key)))
                    except ValueError as exc:
                        return f"{label}: {key}: {exc}"
                left, right = indices
                if left.keys() != right.keys():
                    return f"{label}: identifier coverage differs for " + " and ".join(
                        map(str, comparison.keys)
                    )
                order = np.fromiter((right[key] for key in left), dtype=np.intp, count=len(left))
            first = vector(items[0])
            for item in items[1:]:
                other = vector(item)
                if first.shape != other.shape:
                    return f"{label}: coordinate shapes differ for {items[0]} and {item}"
                if order is not None:
                    for spec, values in ((items[0], first), (item, other)):
                        if _missing_coordinates(values):
                            return f"{label}: missing coordinate values in {spec}"
                if (item.factor is not None or atol) and not (
                    first.dtype.kind in "biufc"
                    and other.dtype.kind in "biufc"
                    and np.isfinite(other).all()
                    and np.isfinite(first).all()
                ):
                    return f"{label}: expected finite numeric coordinates in {items[0]} and {item}"
                if order is not None:
                    other = other[order]
                if not _same_coordinates(first, other, items[0].factor, item.factor, atol):
                    mode = "keyed" if order is not None else "ordered"
                    return f"{label}: {mode} coordinates differ for {items[0]} and {item}"
            return None

        for row in self._rows:
            branches = []
            for key, b in zip(self._reports, row.branches, strict=True):
                marker = (key, id(b))
                if marker not in checked:
                    checked[marker] = (
                        self._reports[key]._select((b,))._check_coordinates(caches[key])
                    )
                result = checked[marker]
                if result.validation == "invalid":
                    failures.add(f"{key}: {result.explain()}")
                    break
                branches.append(result.choice.branches[0])
            else:
                for comparison in row.comparisons:
                    if failure := compare(comparison):
                        failures.add(failure)
                        break
                else:
                    survivors.append(replace(row, branches=tuple(branches), comparisons=()))
        reports = MappingProxyType({k: replace(r, _checks=()) for k, r in self._reports.items()})
        return replace(
            self,
            _reports=reports,
            _rows=tuple(survivors),
            errors=() if survivors else tuple(sorted(failures)),
        )

    def check_grids(self, compare) -> BundleReport:
        """Compare every required pair. Inconclusive evidence keeps the obligation pending."""
        if not self.pending_grids:
            return self
        survivors, failures, outcomes = check_pairs(self._rows, self.pending_grids, compare)
        return replace(
            self,
            _rows=survivors,
            errors=() if survivors else failures,
            grid_results=(*self.grid_results, *outcomes),
        )

    def bind(self) -> BundleBound:
        """Return native objects from the single proven joint candidate."""
        if self.resolution != "unique":
            raise ValueError(self.explain())
        (row,) = self._rows
        members = {
            key: r._select((b,)).bind()
            for (key, r), b in zip(self._reports.items(), row.branches, strict=True)
        }
        symbols = {}
        for name, value in row.bindings:
            if isinstance(value, _Coordinates):
                value = tuple(members[k][role] for k, role in value.roles)
            symbols[name] = value
        return BundleBound(MappingProxyType(members), MappingProxyType(symbols))
