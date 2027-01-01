"""Directed implications between aligned contracts. Never select or transform a node."""

from dataclasses import dataclass
from typing import Literal

from ._domains import Choices, Sizes
from ._tables import COLUMN_KINDS, KEY_KINDS
from .inference import bounds, propagate, size_rules, solve
from .matcher import PackRef
from .predicates import evaluate, leaves
from .roles import Attr, Coord, FromAttr, Var, _fixed_source, _keys, _value_domains


@dataclass(frozen=True)
class Compatibility:
    """Static acceptance at mapped role locations, independent of binding uniqueness."""

    status: Literal["guaranteed", "disjoint", "conditional", "unknown"]
    reason: str


def _compare(have, need):
    """Compare finite restrictions. Empty declarations in the public API are wildcards."""
    if not need:
        return "guaranteed"
    if not have:
        return "unknown"
    a, b = Choices(frozenset(have)), Choices(frozenset(need))
    common = a.intersect(b)
    if common.is_empty:
        return "disjoint"
    return "guaranteed" if common == a else "unknown"


def _selectors(have, need):
    if need is None or have == need:
        return "guaranteed"
    if isinstance(have, FromAttr) or isinstance(need, FromAttr):
        return "unknown"
    return _compare(_keys(have) if have is not None else (), _keys(need))


def _dtype_kinds(producer, p, consumer, c):
    a, b = p.field(p.role).kinds, c.field(c.role).kinds
    if producer.model == "table":
        producer_kinds = KEY_KINDS if p.role == producer.row_key else COLUMN_KINDS
        consumer_kinds = KEY_KINDS if c.role == consumer.row_key else COLUMN_KINDS
        a = set(producer_kinds).intersection(a or producer_kinds)
        b = set(consumer_kinds).intersection(b or consumer_kinds)
        if not a:
            return "unknown"
        if not b:
            return "disjoint"
    return _compare(a, b)


def _attribute_values(pairs, producer, consumer):
    """Prove both the vocabulary and the equality of mapped attribute roles."""
    offered = _value_domains(producer.roles)
    required = _value_domains(consumer.roles)
    origins, common = {}, {}
    missing = []
    for p, c in pairs:
        if c.bind is None:
            values = p.allowed if p.bind is None else tuple(v for _, v in offered[p.bind.symbol])
            status = _compare(values, c.allowed)
        else:
            name = c.bind.symbol
            if p.bind is not None:
                if p.bind.kind != c.bind.kind:
                    missing.append(f"value kind for {c.role}")
                domain = offered[p.bind.symbol]
                origin = p.bind.symbol
            elif p.allowed and all(isinstance(v, str) for v in p.allowed):
                domain = frozenset((str, v) for v in p.allowed)
                origin = None
            else:
                # Plain Key uses Python membership, which can equate True, 1 and 1.0.
                missing.append(f"typed attribute value for {c.role}")
                continue
            status = _compare(domain, required[name])
            if domain:
                common[name] = common.get(name, domain) & domain
                if not common[name]:
                    return Compatibility("disjoint", f"conflicting values for {name}")
            # Two independent producers may have the same vocabulary but choose
            # different members. Only a shared symbol or a fixed value proves equality.
            if len(domain) == 1:
                origin = next(iter(domain))
            if name in origins and (origin is None or origins[name] != origin):
                missing.append(f"shared value {name}")
            origins[name] = origin
        if status == "disjoint":
            return Compatibility("disjoint", f"conflicting attribute value for {c.role}")
        if status == "unknown":
            missing.append(f"attribute value for {c.role}")
    if missing:
        return Compatibility("unknown", ", ".join(missing))
    return Compatibility("guaranteed", "all mapped attribute values agree")


def _translate(term, axes, roles):
    if type(term) is int:
        return term
    op, *args = term
    if op == "size":
        return op, axes[args[0]]
    if op in ("order", "dtype", "unit"):
        return (op, roles[args[0]], *args[1:])
    return (op, *(_translate(x, axes, roles) for x in args))


def _declared_equality(term, have):
    """Recognize the existing direct dtype and unit projections without choosing an anchor."""
    if term[0] != "eq":
        return False
    a, b = term[1:]
    for left, right in ((a, b), (b, a)):
        if type(left) is not tuple or type(right) is not tuple:
            continue
        if left[0] == "dtype" and right[0] == "real" and right[1][0] == "dtype":
            child, parent = have[left[1]], have[right[1][1]]
            if child.of and child.of.parent == parent.role and child.of.dtype == "real":
                return True
            if (
                child.dtype
                and child.dtype.part == "real"
                and parent.dtype
                and parent.dtype.binds
                and child.dtype.symbol == parent.dtype.symbol
            ):
                return True
        if left[0] == "unit" and right[0] == "power":
            child, parent = have[left[1]].units, have[right[1][1]].units
            if (
                child
                and parent
                and parent.binds
                and child.mode == "same"
                and child.symbol == parent.symbol
                and child.power == right[2]
            ):
                return True
    return False


def _implied(term, domains):
    """Prove common bounds, retaining exact division guards in all other cases."""
    if evaluate(term, {k: v.singleton() for k, v in domains.items()}) is True:
        return True
    op, a, b = term
    if op == "any":
        return _implied(a, domains) or _implied(b, domains)
    if op == "all":
        return _implied(a, domains) and _implied(b, domains)
    if op == "divisible" and isinstance(a, tuple) and a[0] == "size":
        d = domains[a[1]]
        return d.intersect(Sizes(multiple=b)) == d

    def partial(t):
        return isinstance(t, tuple) and (t[0] == "exactdiv" or any(map(partial, t[1:])))

    if op in ("ge", "gt") and not partial(term):
        low, _ = bounds(a, domains)
        _, high = bounds(b, domains)
        return low is not None and high is not None and low >= high + (op == "gt")
    return False


def _covers_system(offered, required, axes, names):
    """Check the constraints that cannot be inferred from individual roles."""
    if (
        offered.family != required.family
        or offered.components != required.components
        or offered.dims != tuple(axes[k] for k in required.dims)
        or offered.coordinates != tuple(names[k] for k in required.coordinates)
        or offered.context != required.context
        or offered.scales != required.scales
        or not {names[k] for k in required.members} <= set(offered.members)
    ):
        return False
    if required.vocabularies:
        accepted = dict(required.vocabularies)
        return bool(offered.vocabularies) and all(
            set(labels) <= set(accepted.get(case, ())) for case, labels in offered.vocabularies
        )
    return True


def compare(producer, consumer, mapping, budget):
    """Check a sufficient structural alignment, then search for integer witnesses."""
    have = {spec.role: spec for spec in producer.roles}
    need = {spec.role: spec for spec in consumer.roles}
    if mapping.keys() - need.keys() or set(mapping.values()) - have.keys():
        raise ValueError("expected a mapping from consumer roles to producer roles")
    names = {name: mapping.get(name, name) for name in need}
    if len(set(names.values())) != len(names):
        raise ValueError("each mapped role needs a distinct producer role")
    if producer.model != consumer.model:
        return Compatibility("disjoint", "different input models")

    selected = {}
    for role, root in producer._families:
        source = _fixed_source(have[role])
        if source is None:
            continue
        other = selected.setdefault((root, source), role)
        if other != role:
            return Compatibility(
                "unknown",
                f"producer roles {other} and {role} need distinct variables but share {source!r}",
            )

    domains, required = size_rules(producer)
    if not solve(domains, required, (), budget).witnesses:
        return Compatibility("unknown", "producer size feasibility was not established")
    domains = propagate(domains, required)
    axes = {}
    missing = []
    attributes = []
    for name, c in need.items():
        p = have.get(names[name])
        if p is None:
            return Compatibility("unknown", f"no producer guarantee for {name!r}")
        same_table_namespace = (
            producer.model == "table" and isinstance(p, Var) and isinstance(c, Var)
        )
        if type(p) is not type(c) and not same_table_namespace:
            return Compatibility("disjoint", f"{name} has a different role namespace")
        if isinstance(c, Attr):
            if p.owner != names.get(c.owner):
                return Compatibility("unknown", f"different attribute owner for {name}")
            comparisons = {"attribute key": _selectors(p.keys, c.keys)}
            attributes.append((p, c))
        else:
            if any(isinstance(d, PackRef) for d in (*p.dims, *c.dims)):
                return Compatibility("unknown", f"variadic axes on {name}")
            if len(p.dims) != len(c.dims):
                return Compatibility("disjoint", f"different rank for {name}")
            for x, y in zip(p.dims, c.dims, strict=True):
                if y.name is not None and x.name != y.name:
                    if x.name is not None:
                        return Compatibility("disjoint", f"conflicting dimension names for {name}")
                    missing.append(f"axis name {y.name}")
                if axes.setdefault(y.key, x.key) != x.key:
                    return Compatibility("unknown", f"shared axis {y.key} is not guaranteed")
            comparisons = {
                "source": _selectors(p.source, c.source),
                "dtype kind": _dtype_kinds(producer, p, consumer, c),
            }
            if c.of and (not p.of or p.of.parent != names[c.of.parent] or p.of.dtype != c.of.dtype):
                missing.append(f"related array {name}")
            if c.dtype and c.dtype != p.dtype:
                missing.append(f"dtype relation on {name}")
            if c.units and c.units != p.units:
                missing.append(f"unit relation on {name}")
            if name == consumer.row_key and p.role != producer.row_key:
                missing.append(f"row key on {name}")
            offered_values = p.values if isinstance(p, Coord) else None
            if isinstance(c, Coord) and c.values and offered_values != c.values:
                a, b = offered_values, c.values
                if (
                    not a
                    or (b.finite and not a.finite)
                    or (b.positive and not a.positive)
                    or (b.unique and not (a.unique or a.order))
                    or (b.labels is not None and b.labels != a.labels)
                    or (b.order and a.order != b.order and not (a.order and b.order == "either"))
                ):
                    missing.append(f"coordinate values on {name}")
        for what, status in comparisons.items():
            if status == "disjoint":
                return Compatibility(status, f"conflicting {what} for {name}")
            if status == "unknown":
                missing.append(f"{what} for {name}")

    for system in consumer.systems:
        if not any(_covers_system(s, system, axes, names) for s in producer.systems):
            missing.append(f"coordinate-system requirements for {system.name}")

    if attributes:
        values = _attribute_values(attributes, producer, consumer)
        if values.status == "disjoint":
            return values
        if values.status == "unknown":
            missing.append(values.reason)

    for raw in consumer.constraints:
        if all(x[0] == "size" for x in leaves(raw)):
            continue
        term = _translate(raw, axes, names)
        if term in producer.constraints or _declared_equality(term, have):
            continue
        if term[0] == "order":
            spec = have[term[1]]
            values = spec.values if isinstance(spec, Coord) else None
            if values and values.order == term[2]:
                continue
            size = domains[spec.dims[0].key]
            if size.singleton() == 1:
                continue
            opposite = "increasing" if term[2] == "decreasing" else "decreasing"
            if size.lo >= 2 and (
                (values and values.order == opposite)
                or ("order", spec.role, opposite) in producer.constraints
            ):
                return Compatibility("disjoint", f"opposite order on {spec.role}")
        missing.append(f"predicate {term!r}")

    _, terms = size_rules(consumer)
    tests = tuple(_translate(t, axes, names) for t in terms)
    facts = set(required)
    facts.update(("eq", b, a) for op, a, b in required if op == "eq")
    tests = tuple(t for t in tests if t not in facts and not _implied(t, domains))
    if tests:
        passing = solve(domains, (*required, *tests), (), budget)
        if passing.status == "impossible":
            return Compatibility("disjoint", f"incompatible size requirements {tests!r}")
        if not passing.witnesses:
            missing.append("unresolved joint size constraints")
    if missing:
        return Compatibility("unknown", "not established: " + ", ".join(missing))
    if not tests:
        return Compatibility("guaranteed", "all mapped requirements follow from the producer")
    failing = solve(domains, required, (), budget, reject=tests)
    if failing.status == "impossible":
        return Compatibility("guaranteed", "no producer length assignment violates the consumer")
    if failing.witnesses and not any(
        {leaf[0] for leaf in leaves(t)} - {"size"} for t in producer.constraints
    ):
        return Compatibility("conditional", f"passing and failing sizes exist for {tests!r}")
    return Compatibility("unknown", "size implication could not be established")
