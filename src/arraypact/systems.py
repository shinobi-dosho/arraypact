"""Portable coordinate-system descriptions and reader-supplied geometric evidence."""

from dataclasses import dataclass, replace
from itertools import combinations
from math import isfinite, prod
from numbers import Integral

from .matcher import DimRef, RoleRef


def names(items, what, *, empty=False):
    if (
        type(items) is not tuple
        or (not empty and not items)
        or any(type(x) is not str or not x for x in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"expected distinct {what} names")


@dataclass(frozen=True, slots=True)
class System:
    """An ordered domain and its coordinate roles or external grid mapping.

    Properties map logical names to bound metadata symbols. Scales convert
    labelled vectors to a common unit for an explicit comparison.
    """

    name: str
    family: str
    dims: tuple[str, ...]
    components: tuple[str, ...]
    coordinates: tuple[str, ...] = ()
    properties: tuple[tuple[str, str], ...] = ()
    scales: tuple[tuple[str, float], ...] = ()
    context: tuple[str, ...] = ()
    vocabularies: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    members: tuple[str, ...] = ()

    def __post_init__(self):
        names((self.name,), "system")
        names((self.family,), "family")
        names(self.dims, "dimension", empty=bool(self.coordinates))
        names(self.components, "component")
        names(self.coordinates, "coordinate", empty=True)
        names(self.context, "context", empty=True)
        names(self.members, "member", empty=bool(self.coordinates))
        if self.coordinates and self.members:
            raise ValueError("only external grids have data members")
        if self.coordinates and len(self.coordinates) != len(self.components):
            raise ValueError("each component requires a coordinate")
        if len(self.coordinates) == 1 and self.coordinates != (self.name,):
            raise ValueError("a single coordinate uses the system name")
        for pairs in (self.properties, self.scales, self.vocabularies):
            if type(pairs) is not tuple or any(type(p) is not tuple or len(p) != 2 for p in pairs):
                raise TypeError("expected immutable pairs")
        names(tuple(k for k, _ in self.properties), "property", empty=True)
        for prop, symbol in self.properties:
            if prop in ("unit", "dtype", "size"):
                raise ValueError(f"reserved coordinate property {prop!r} on {self.name}")
            names((symbol,), "symbol")
        names(tuple(k for k, _ in self.scales), "unit", empty=True)
        for _, scale in self.scales:
            if type(scale) not in (int, float) or not 0 < scale < float("inf"):
                raise ValueError("expected a positive finite scale")
        if (self.scales or self.context or self.vocabularies) and len(self.coordinates) != 1:
            raise ValueError("axis comparison rules require one coordinate")
        if self.vocabularies and len(self.context) != len(self.properties):
            raise ValueError("each categorical property needs a metadata key")
        for labels, vocabulary in self.vocabularies:
            if (
                type(labels) is not tuple
                or len(labels) != len(self.properties)
                or any(type(v) is not str or not v for v in labels)
            ):
                raise ValueError("expected labels for each property")
            names(vocabulary, "category")
        if len(dict(self.vocabularies)) != len(self.vocabularies):
            raise ValueError("duplicate category vocabulary")

    @property
    def external(self) -> bool:
        """The reader supplies evidence for mappings without coordinate arrays."""
        return not self.coordinates


@dataclass(frozen=True, slots=True)
class GridView:
    """Identify one selected array view without opening its pixel data."""

    member: str
    path: str
    system: str
    role: str
    source: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GridPair:
    """An obligation for a reader. Zero tolerance means exact agreement."""

    left: GridView
    right: GridView
    atol: float = 0.0


@dataclass(frozen=True, slots=True)
class GridResult:
    """A reader's conclusion about all corresponding centres of one grid pair."""

    status: str
    reason: str = ""
    checked: int | None = None
    maximum: float | None = None
    worst: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.status not in ("aligned", "misaligned", "unknown"):
            raise ValueError("unknown grid comparison status")
        if self.checked is not None and (
            isinstance(self.checked, bool)
            or not isinstance(self.checked, Integral)
            or self.checked < 0
        ):
            raise ValueError("expected a nonnegative coverage count")
        if self.maximum is not None and (not isfinite(self.maximum) or self.maximum < 0):
            raise ValueError("expected a finite nonnegative maximum separation")


def compare_pair(pair, compare):
    if any(not isinstance(n, Integral) or n < 1 for n in (*pair.left.shape, *pair.right.shape)):
        return GridResult("unknown", "need a known nonempty domain")
    if pair.left.shape != pair.right.shape:
        return GridResult("misaligned", "different pixel domains")
    result = compare(pair)
    if not isinstance(result, GridResult):
        raise TypeError("grid comparator must return a GridResult")
    if result.maximum is not None and result.maximum > pair.atol:
        return GridResult(
            "misaligned",
            result.reason or "separation exceeds tolerance",
            result.checked,
            result.maximum,
            result.worst,
        )
    if (
        result.status == "aligned"
        and result.checked is not None
        and result.checked != prod(pair.left.shape)
    ):
        return GridResult(
            "unknown", "coverage incomplete", result.checked, result.maximum, result.worst
        )
    return result


def describe_pair(pair, result=None):
    def label(view):
        return f"{view.member}.{view.source}" if view.member else view.source

    line = f"{label(pair.left)} vs {label(pair.right)}"
    if result is None:
        return f"unchecked grid: {line}"
    details = [result.status]
    if result.reason:
        details.append(result.reason)
    if result.checked is not None:
        details.append(f"checked={result.checked}")
    if result.maximum is not None:
        details.extend((f"maximum={result.maximum}", f"atol={pair.atol}"))
    if result.worst is not None:
        details.append(f"worst={result.worst}")
    return f"{line}: " + " ".join(details)


def check_pairs(candidates, pairs, compare):
    """Resolve each distinct pair once and apply its evidence to the affected candidates."""
    outcomes = {p: compare_pair(p, compare) for p in pairs}
    survivors = []
    failures = set()
    for candidate in candidates:
        failed = [p for p in candidate.grids if outcomes[p].status == "misaligned"]
        if failed:
            failures.update(describe_pair(p, outcomes[p]) for p in failed)
        else:
            pending = tuple(p for p in candidate.grids if outcomes[p].status == "unknown")
            survivors.append(replace(candidate, grids=pending))
    return tuple(survivors), tuple(sorted(failures)), tuple(outcomes.items())


def validate_systems(systems, roles):
    from .roles import Attr, Coord, Var

    if type(systems) is not tuple or not all(isinstance(s, System) for s in systems):
        raise TypeError("expected a tuple of compiled systems")
    names(tuple(s.name for s in systems), "system", empty=True)
    variables = {r.role: r for r in roles if isinstance(r, Var)}
    symbols = {r.bind.symbol for r in roles if isinstance(r, Attr) and r.bind}
    for s in systems:
        if s.name in {r.role for r in roles} and s.coordinates != (s.name,):
            raise ValueError(f"system name conflicts with a role: {s.name}")
        for _, symbol in s.properties:
            if symbol not in symbols:
                raise ValueError(f"{s.name}: unknown value symbol {symbol}")
        for role in s.coordinates:
            coord = variables.get(role)
            if (
                not isinstance(coord, Coord)
                or any(not isinstance(d, DimRef) for d in coord.dims)
                or tuple(d.key for d in coord.dims) != s.dims
            ):
                raise ValueError(f"{s.name}: missing or incompatible coordinate {role}")
            for _, symbol in s.properties:
                if not any(
                    isinstance(a, Attr) and a.owner == role and a.bind and a.bind.symbol == symbol
                    for a in roles
                ):
                    raise ValueError(f"{s.name}: property missing on {role}")
            if s.vocabularies:
                if (
                    coord.values is None
                    or role != s.name
                    or not coord.kinds
                    or set(coord.kinds) - set("UT")
                ):
                    raise ValueError("categorical systems need an explicitly checked string axis")
                for key, (_, symbol) in zip(s.context, s.properties, strict=True):
                    if not any(
                        isinstance(a, Attr)
                        and a.owner == role
                        and a.keys == key
                        and a.bind
                        and a.bind.symbol == symbol
                        for a in roles
                    ):
                        raise ValueError("missing categorical metadata binding")
            if s.scales and (not coord.kinds or set(coord.kinds) - set("fiu")):
                raise ValueError("unit scaling requires a real numeric coordinate")
        if s.external:
            for _, symbol in s.properties:
                if not any(
                    isinstance(a, Attr) and a.owner is None and a.bind and a.bind.symbol == symbol
                    for a in roles
                ):
                    raise ValueError(f"{s.name}: missing grid metadata")
        for role in s.members:
            v = variables.get(role)
            if (
                not isinstance(v, Var)
                or isinstance(v, Coord)
                or not set(s.dims) <= {d.key for d in v.dims if isinstance(d, DimRef)}
            ):
                raise ValueError(f"{s.name}: invalid grid member {role!r}")


def views(system, ds, branch, member=""):
    refs = {d.key: d for d in branch.bindings if isinstance(d, DimRef)}
    dims = tuple(branch.bindings[refs[k]] for k in system.dims)
    shape = tuple(ds.sizes[d] for d in dims)
    seen = set()
    for role in system.members:
        source = branch.bindings[RoleRef(role)][1]
        if source not in seen:
            seen.add(source)
            yield GridView(member, branch.path, system.name, role, source, dims, shape)


def internal_pairs(systems, ds, branch):
    return tuple(
        GridPair(a, b)
        for system in systems
        if system.external
        for a, b in combinations(views(system, ds, branch), 2)
    )
