"""Conservative size propagation and bounded projection. No node or array access."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from numbers import Integral
from typing import Literal

from ._domains import Choices, Sizes
from .matcher import DimRef, PackRef, SizeRef
from .predicates import Expr, describe, evaluate, leaves


@dataclass(frozen=True)
class Inference:
    """A proof about projected lengths. Witnesses follow the requested axis order.

    Two different tuples establish multiplicity. A budget limit may leave one
    witness without establishing uniqueness. No deduction supplies missing data.
    """

    status: Literal["impossible", "unique", "multiple", "unknown"]
    witnesses: tuple[tuple[int, ...], ...] = ()


def size_rules(schema):
    """Collect the numeric fragment, preserving shared lengths and coordinate cardinality."""
    from .roles import Coord, Var, _fixed_source

    axes = {}
    shared = {}
    terms = []
    directions = {}
    by_source = defaultdict(set)
    for spec in schema.roles:
        if not isinstance(spec, Var):
            continue
        source = _fixed_source(spec)
        fixed_axes = not any(isinstance(d, PackRef) for d in spec.dims)
        if isinstance(spec, Coord) and fixed_axes and len(spec.dims) == 1:
            # Only proven aliases share order requirements. Sharing a dimension is insufficient.
            directions[spec.role] = set() if source is None else by_source[source]
        for index, dim in enumerate(spec.dims):
            if not isinstance(dim, DimRef):
                continue
            x = ("size", dim.key)
            axes[dim.key] = Sizes()
            if isinstance(dim.size, int):
                terms.append(("eq", x, dim.size))
            anchors = [dim.name, dim.size if isinstance(dim.size, SizeRef) else None]
            if source is not None and fixed_axes:
                anchors.append((type(spec), source, index))
            for anchor in anchors:
                if anchor is not None:
                    other = shared.setdefault(anchor, x)
                    if other != x:
                        terms.append(("eq", x, other))
            if isinstance(spec, Coord) and spec.values is not None:
                terms.append(("ge", x, 1))
                if spec.values.labels is not None:
                    terms.append(("eq", x, len(spec.values.labels)))
                if spec.values.order:
                    directions[spec.role].add(spec.values.order)
    for term in schema.constraints:
        if term[0] == "order":
            directions[term[1]].add(term[2])
        elif all(x[0] == "size" for x in leaves(term)):
            terms.append(term)
    for spec in schema.roles:
        if orders := directions.get(spec.role):
            # A nonempty singleton satisfies either strict ordering.
            op = "eq" if {"increasing", "decreasing"} <= orders else "ge"
            terms.append((op, ("size", spec.dims[0].key), 1))
    return axes, tuple(dict.fromkeys(terms))


def bounds(term, domains):
    """Enclose a monotone integer expression. None stands for an open endpoint."""
    if type(term) is int:
        return term, term
    if term[0] == "size":
        d = domains[term[1]]
        return d.lo, d.hi
    op, a, k = term
    if op in ("add", "mul") and type(a) is int:
        a, k = k, a
    if type(k) is not int or (op == "mul" and k < 0):
        return None, None

    def apply(n):
        if n is None:
            return None
        if op == "add":
            return n + k
        if op == "sub":
            return n - k
        if op == "mul":
            return n * k
        return -(-n // k) if op == "ceildiv" else n // k

    lo, hi = bounds(a, domains)
    return apply(lo), apply(hi)


def restrict(term, lo, hi):
    """Pull inclusive output bounds back through operations with a constant operand."""
    if type(term) is int:
        return
    if term[0] == "size":
        yield term[1], Sizes(0 if lo is None else lo, hi)
        return
    op, a, k = term
    if op in ("add", "mul") and type(a) is int:
        a, k = k, a
    if type(k) is not int:
        return
    if op in ("sub", "add"):
        delta = k if op == "sub" else -k
        low = None if lo is None else lo + delta
        high = None if hi is None else hi + delta
    elif op == "mul":
        if k <= 0:
            return
        low = None if lo is None else -(-lo // k)
        high = None if hi is None else hi // k
    else:
        low = None if lo is None else lo * k - (k - 1 if op == "ceildiv" else 0)
        high = None if hi is None else hi * k + (k - 1 if op == "floordiv" else 0)
        if op == "exactdiv" and isinstance(a, tuple) and a[0] == "size":
            yield a[1], Sizes(multiple=k)
    yield from restrict(a, low, high)


def _alternatives(term):
    """Recognize disjunctions of literal sizes for a single axis only."""
    op, a, b = term
    if op == "eq" and type(b) is int and isinstance(a, tuple) and a[0] == "size":
        return a[1], frozenset({b})
    if op == "any":
        left, right = _alternatives(a), _alternatives(b)
        if left and right and left[0] == right[0]:
            return left[0], left[1] | right[1]
    return None


def narrow(term, domains, known):
    """Derive necessary restrictions. Retain the original predicate for exact checking."""
    op, a, b = term
    if op == "any" and (options := _alternatives(term)):
        name, values = options
        allowed = [v for v in values if v in domains[name]]
        if not allowed:
            raise Conflict(f"no size for {name!r} satisfies {describe(term)}")
        yield name, Sizes(min(allowed), max(allowed))
    elif op == "divisible":
        if isinstance(a, tuple) and a[0] == "size":
            yield a[1], Sizes(multiple=b)
    elif op in ("eq", "gt", "ge"):
        if op == "eq" and isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "size":
            yield a[1], domains[b[1]]
            yield b[1], domains[a[1]]
            return
        if op == "gt" and a == b:
            raise Conflict(f"unsatisfiable size rule {describe(term)}")
        if op == "eq":
            for lhs, rhs in ((a, b), (b, a)):
                if (
                    isinstance(rhs, tuple)
                    and rhs[0] in ("add", "sub")
                    and rhs[1] == lhs
                    and type(rhs[2]) is int
                    and rhs[2]
                ):
                    raise Conflict(f"unsatisfiable size rule {describe(term)}")
        # Ground products of independent lengths without assuming an inverse.
        x, y = evaluate(a, known), evaluate(b, known)
        lo, hi = bounds(a, domains) if x is None else (x, x)
        low, high = bounds(b, domains) if y is None else (y, y)
        if op == "eq":
            yield from restrict(a, low, high)
            yield from restrict(b, lo, hi)
        else:
            if low is not None:
                yield from restrict(a, low + (op == "gt"), None)
            if hi is not None:
                yield from restrict(b, None, hi - (op == "gt"))


class Conflict(ValueError):
    """A proven contradiction, local to one attempted assignment."""


def propagate(domains, terms):
    """Revisit dependent constraints when a size changes. Stop safely on long cycles."""
    result = domains.copy()
    known = {name: d.singleton() for name, d in result.items()}
    watch = defaultdict(list)
    for term in terms:
        for _, name in leaves(term):
            watch[name].append(term)
    queue = deque(terms)
    queued = set(terms)
    # Cycles such as N >= N + 1 could otherwise raise an unbounded lower limit forever.
    remaining = 8 * (len(terms) + 1)
    while queue and remaining:
        remaining -= 1
        term = queue.popleft()
        queued.discard(term)
        if evaluate(term, known) is False:
            raise Conflict(f"unsatisfiable size rule {describe(term)} with {known!r}")
        for name, restriction in narrow(term, result, known):
            d = result[name].intersect(restriction)
            if d.is_empty:
                raise Conflict(
                    f"no size for {name!r}: {result[name]} conflicts with {describe(term)}"
                )
            if d == result[name]:
                continue
            result[name] = d
            known[name] = d.singleton()
            for other in watch[name]:
                if other not in queued:
                    queued.add(other)
                    queue.append(other)
    return result


def solve(domains, terms, keys, budget, *, reject=()):
    """Seek at most two projected tuples, optionally requiring a failed consumer rule."""
    if type(budget) is not int or budget < 0:
        raise ValueError("expected a nonnegative integer search budget")
    answers = []
    choices = {}
    for term in terms:
        if term[0] == "any" and (options := _alternatives(term)):
            name, values = options
            d = Choices(values)
            choices[name] = d if name not in choices else choices[name].intersect(d)
    projected = set(keys)
    relevant = projected.copy()
    for term in (*terms, *reject):
        relevant.update(name for _, name in leaves(term))

    def covered(d):
        return answers and all(
            d[key].singleton() == value for key, value in zip(keys, answers[0], strict=True)
        )

    def children(d, free):
        def priority(key):
            domain = d[key]
            width = (
                (domain.hi - domain.lo) // domain.multiple
                if domain.hi is not None
                else float("inf")
            )
            return width, key not in projected, key

        slot = min(free, key=priority)
        space = d[slot]
        if slot in choices:
            candidates = (n for n in sorted(choices[slot].values) if n in space)
        else:
            # Only materialize a bound on the trials we can afford, never the axis.
            stop = space.lo + (budget + 1) * space.multiple
            if space.hi is not None:
                stop = min(stop, space.hi + 1)
            candidates = range(space.lo, stop, space.multiple)
        for value in candidates:
            yield {**d, slot: Sizes(value, value)}
            if covered(d):
                return

    # Keep unvisited siblings lazy. Only visiting a state consumes budget.
    stack = [iter((domains,))]
    while stack and len(answers) < 2:
        d = next(stack[-1], None)
        if d is None:
            stack.pop()
            continue
        if budget == 0:
            return Inference("unknown", tuple(answers))
        budget -= 1
        try:
            d = propagate(d, terms)
        except Conflict:
            continue
        if covered(d):
            continue
        known = {name: values.singleton() for name, values in d.items()}
        if reject and all(evaluate(t, known) is True for t in reject):
            continue
        free = [key for key in relevant if known[key] is None]
        if free:
            stack.append(children(d, free))
        elif all(evaluate(t, known) is True for t in terms):
            answers.append(tuple(known[key] for key in keys))
    return Inference(("impossible", "unique", "multiple")[len(answers)], tuple(answers))


def infer(schema, sizes, given, budget):
    def key(expr):
        if not isinstance(expr, Expr) or expr.tree[0] != "size":
            raise TypeError("query a dimension's size")
        if expr.scope.schema._scope is not schema._scope:
            raise ValueError("size belongs to a different schema")
        return expr.tree[1]

    domains, terms = size_rules(schema)
    keys = tuple(map(key, sizes))
    for expr, value in given.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError("expected a nonnegative integer length")
        terms += (("eq", ("size", key(expr)), int(value)),)
    return solve(domains, terms, keys, budget)
