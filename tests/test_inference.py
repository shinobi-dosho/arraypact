"""Compare symbolic deductions to finite integer models, preserving correlations."""

from itertools import combinations, permutations, product
from math import comb
from random import Random

import pytest

from ArrayPact import (
    Array,
    Axis,
    CeilDiv,
    Dim,
    DimRef,
    DivisibleBy,
    Eq,
    ExactDiv,
    FromAttr,
    OneOf,
    Refs,
    Schema,
    SizeRef,
    Var,
    dataset,
)
from ArrayPact._domains import Choices, Sizes


@dataset
class Block:
    x = Dim()
    y = Dim()
    z = Dim()
    samples = Array((x, y, z))


r = Refs(Block)
X, Y, Z = r.x.size, r.y.size, r.z.size


def test_domains_preserve_zero_holes_and_unbounded_intersections():
    a, b, c = Sizes(0, 100, 4), Sizes(1, None, 6), Sizes(20, 60, 2)
    assert a.intersect(b) == b.intersect(a) == Sizes(12, 96, 12)
    assert a.intersect(a) == a
    assert a.intersect(b).intersect(c) == a.intersect(b.intersect(c))
    assert Sizes(0, 4, 8).singleton() == 0 and True not in Sizes()
    assert Sizes(1, 7, 8).is_empty
    assert Sizes(10**40 + 1).intersect(Sizes(multiple=8)).lo == 10**40 + 8
    assert Sizes(25, 32, 4).intersect(Sizes(multiple=8)).singleton() == 32
    a, b = Choices(frozenset("fc")), Choices(frozenset("if"))
    assert a.intersect(b).singleton() == "f"
    assert not a.is_empty and "c" in a


def test_backwards_propagation_and_projection():
    rules = (Eq(Y, CeilDiv(X, 8)), Eq(Z, Y + 1), DivisibleBy(X, 4))
    for order in permutations(rules):
        layout = Block.refine(*order)
        assert layout.infer(X, given={Z: 5}).witnesses == ((28,), (32,))
        assert layout.infer(Y, Z, given={Z: 5}).witnesses == ((4, 5),)
        assert layout.infer(Y, Z, given={Z: 5}).status == "unique"
        assert layout.infer(Y, given={X: 29}).status == "impossible"
        assert layout.infer(X, given={Z: 5}, budget=2).status == "unknown"
        assert layout.refine(DivisibleBy(X, 8)).infer(X, given={Z: 5}).witnesses == ((32,),)
    assert Block.refine(Eq(ExactDiv(X, 8), 4)).infer(X).witnesses == ((32,),)
    assert Block.refine(Eq(X // 8, 4)).infer(X).witnesses == ((32,), (33,))
    assert Block.refine(Eq(CeilDiv(X, 8), 0)).infer(X).witnesses == ((0,),)
    assert Block.refine(Eq(4 * X + 1, 10**40 + 1)).infer(X).witnesses == ((10**40 // 4,),)
    with pytest.raises(ValueError, match="size"):
        Block.refine(X >= 4, X <= 3)
    with pytest.raises(ValueError, match="unsatisfiable"):
        Block.refine(Eq(X, X + 1))
    with pytest.raises(ValueError, match="size"):
        Block.refine(DivisibleBy(X, 8), X >= 25, X <= 31)


def test_hidden_factor_and_cyclic_contradiction():
    factor = Block.refine(
        Eq(Z, X * Y), Eq(Z, 18), Eq(X, 3) | Eq(X, 6), Eq(Y, 3) | Eq(Y, 6), X <= 6, Y <= 6
    )
    assert factor.infer(X, Y).witnesses == ((3, 6), (6, 3))
    assert factor.infer(Z).status == "unique"
    assert factor.infer(Y, given={X: 3}).witnesses == ((6,),)
    assert factor.infer(X, given={Y: 4}).status == "impossible"
    cycle = Block.refine(
        Eq(X + Y, 3), Eq(Y + Z, 3), Eq(X + Z, 3), X >= 1, Y >= 1, Z >= 1, X <= 2, Y <= 2, Z <= 2
    )
    assert cycle.infer(X).status == "impossible"
    assert cycle.infer().status == "impossible"
    assert cycle.infer(X, budget=0).status == "unknown"


def test_sparse_alternatives_and_grounded_products_do_not_scan_a_huge_interval():
    sparse = Block.refine(OneOf(X, (0, 10**20, 10**30)), OneOf(X, (10**20, 10**30)))
    assert sparse.infer(X, budget=3).witnesses == ((10**20,), (10**30,))
    assert Block.refine(Eq(Z, X * Y)).infer(Z, given={X: 2**63, Y: 3}, budget=1).witnesses == (
        (3 * 2**63,),
    )
    with pytest.raises(ValueError):
        OneOf(X, (1, False))
    with pytest.raises(ValueError):
        OneOf(X, ())


@pytest.mark.parametrize("source", ["DATA", FromAttr(("meta", "name"))])
def test_aliasing_a_physical_array_keeps_axis_lengths_correlated(source):
    @dataset
    class Aliases:
        a = Dim()
        b = Dim()
        x = Array((a,), source=source)
        y = Array((b,), source=source)

    q = Refs(Aliases)
    assert Aliases.infer(q.b.size, given={q.a.size: 1000}).witnesses == ((1000,),)
    assert Aliases.feeds(Aliases.refine(Eq(q.a.size, q.b.size))).status == "guaranteed"
    other = Aliases.with_sources(y=FromAttr(("meta", "other")))
    p = Refs(other)
    assert other.infer(p.b.size, given={p.a.size: 1000}).status == "multiple"


def test_wide_projection_uses_the_state_budget_independently_of_python_stack_depth():
    axes = tuple(DimRef(f"x{i}") for i in range(1200))
    schema = Schema(tuple(Var(f"a{i}", (axis,)) for i, axis in enumerate(axes)))
    refs = Refs(schema)
    query = tuple(refs.dim(axis.key).size for axis in axes)
    assert schema.infer(*query, budget=1).status == "unknown"
    result = schema.infer(*query, budget=1500)
    assert result.status == "multiple"
    assert len(set(result.witnesses)) == 2 and all(
        len(row) == len(axes) for row in result.witnesses
    )


def test_nonnegative_size_inputs_signed_arithmetic_and_exact_guards():
    assert Block.refine(Eq(X - 1, -1)).infer(X).witnesses == ((0,),)
    assert Block.refine(Eq(1 - X, -1), X <= 3).infer(X).witnesses == ((2,),)
    for a in range(12):
        pairs = ExactDiv(X * (X - 1), 2)
        assert Block.refine(Eq(pairs, comb(a, 2))).infer(X, given={X: a}).status == "unique"
    assert Block.refine(Eq(0 * ExactDiv(X, 8), 0)).infer(X, given={X: 25}).status == "impossible"
    with pytest.raises(ValueError, match="nonnegative"):
        Block.infer(X, given={Y: True})
    with pytest.raises(ValueError, match="different schema"):
        Block.infer(Refs(type(Block)(Block.roles[::-1])).x.size)
    with pytest.raises(TypeError):
        Block.infer(X + Y)


def test_propagate_shared_length_across_distinct_dimensions():
    @dataset
    class Layout:
        a = Axis(size=SizeRef("count"))
        b = Axis(size=SizeRef("count"))

    ref = Refs(Layout)
    assert Layout.refine(Eq(ref.a.size, 3)).infer(ref.b.size).witnesses == ((3,),)
    with pytest.raises(ValueError, match="size"):
        Layout.refine(Eq(ref.a.size, 3), Eq(ref.b.size, 4))


def test_finite_models_against_independent_enumeration():
    atoms = [
        (Eq(X + Y, 3), lambda x, y, z: x + y == 3),
        (Eq(Y + Z, 3), lambda x, y, z: y + z == 3),
        (Eq(X, Y), lambda x, y, z: x == y),
        (Eq(Z, X * Y), lambda x, y, z: z == x * y),
        (X > Y, lambda x, y, z: x > y),
        (Y <= 3 - X, lambda x, y, z: y <= 3 - x),
        (Eq(Z, CeilDiv(X - 2, 2)), lambda x, y, z: z == (x - 1) // 2),
        (Eq(X, ExactDiv(Y, 2)), lambda x, y, z: 2 * x == y),
        (DivisibleBy(Y, 2), lambda x, y, z: y % 2 == 0),
        (Eq(2 * Z + 1, Y), lambda x, y, z: 2 * z + 1 == y),
        (Eq(X, 0) | Eq(X, 2), lambda x, y, z: x in (0, 2)),
        (Eq(X - Y, Z - 1), lambda x, y, z: x - y == z - 1),
    ]
    rng = Random(17)
    axes = (X, Y, Z)
    for _ in range(80):
        chosen = rng.sample(atoms, rng.randrange(5))
        rows = [row for row in product(range(4), repeat=3) if all(fn(*row) for _, fn in chosen)]
        try:
            restricted = Block.refine(*(a <= 3 for a in axes), *(term for term, _ in chosen))
        except ValueError:
            assert not rows
            continue
        for k in range(4):
            for indices in combinations(range(3), k):
                expected = {tuple(row[i] for i in indices) for row in rows}
                answer = restricted.infer(*(axes[i] for i in indices))
                assert answer.status == (
                    "impossible" if not expected else "unique" if len(expected) == 1 else "multiple"
                )
                assert set(answer.witnesses) <= expected
                assert len(set(answer.witnesses)) == min(2, len(expected))
