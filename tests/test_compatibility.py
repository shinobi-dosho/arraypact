"""Directed compatibility on corresponding physical roles, before opening a node."""

from itertools import product

import numpy as np
import pytest
import xarray as xr

from ArrayPact import (
    Array,
    ArrayOf,
    Axis,
    CeilDiv,
    Coord,
    Decreasing,
    Dim,
    DimRef,
    DivisibleBy,
    Eq,
    ExactDiv,
    FromAttr,
    Increasing,
    Refs,
    Schema,
    Values,
    Var,
    dataset,
)


@dataset
class Spectrum:
    channel = Axis(kinds="f", source="CHAN_FREQ")
    signal = Array((channel,), source="DATA", kinds="c")


ref = Refs(Spectrum)
N = ref.channel.size


def test_directed_compatibility_and_disjoint_alternatives():
    continuum = Spectrum.refine(Eq(N, 1))
    fit = Spectrum.refine(N >= 4)
    wide = Spectrum.refine(N >= 64)
    either = Spectrum.refine(Eq(N, 1) | (N >= 64))
    assert wide.feeds(fit).status == "guaranteed"
    assert fit.feeds(wide).status == "conditional"
    assert continuum.feeds(fit).status == "disjoint"
    assert either.feeds(fit).status == "conditional"
    assert wide.feeds(either).status == "guaranteed"
    assert either.feeds(Spectrum.refine(N >= 2, N < 64)).status == "disjoint"
    assert wide.feeds(Spectrum.refine(CeilDiv(N, 8) >= 4)).status == "guaranteed"
    assert fit.feeds(wide, budget=0).status == "unknown"
    assert Spectrum.feeds(Spectrum.refine(Increasing(ref.channel))).status == "unknown"


@pytest.mark.parametrize("length", [np.int64(4), np.uint64(4)])
def test_integral_lengths_agree_across_matching_inference_and_compatibility(length):
    @dataset
    class Fixed:
        x = Dim(size=length)
        signal = Array((x,), source="DATA")

    free = Schema((Var("signal", (DimRef("x"),), source="DATA"),))
    short = free.refine(Eq(Refs(free).x.size, 2))
    node = xr.Dataset({"DATA": ("chan", [1.0, 2.0])})
    assert short.match(node).validation == "valid"
    assert Fixed.match(node).validation == "invalid"
    assert free.feeds(Fixed).status == "conditional"
    assert short.feeds(Fixed).status == "disjoint"
    assert Fixed.infer(Refs(Fixed).x.size).witnesses == ((4,),)
    assert Schema.from_json(Fixed.to_json()) == Fixed


@pytest.mark.parametrize("length", [True, np.bool_(False), 4.0, -1, np.int32(-2)])
def test_invalid_fixed_lengths_are_rejected(length):
    with pytest.raises(ValueError, match="nonnegative integer"):
        DimRef("x", size=length)


@pytest.mark.parametrize(
    ("parent", "child"),
    [("DATA", ("DATA", "DATA")), (FromAttr(("name",)), FromAttr(("name",)))],
)
def test_a_related_family_cannot_promise_colliding_sources(parent, child):
    @dataset
    class Related:
        x = Dim()
        data = Array((x,), source=parent)
        aux = ArrayOf(data, source=child)

    consumer = Schema((Var("data", (DimRef("x"),), source=parent),))
    ds = xr.Dataset({"DATA": ("x", [1.0, 2.0])}, attrs={"name": "DATA"})
    assert Related.match(ds).validation == "invalid"
    result = Related.feeds(consumer)
    assert result.status == "unknown" and "distinct" in result.reason
    assert Related.with_sources(aux=("DATA", "AUX")).feeds(consumer).status == "guaranteed"


def test_explicit_alignment_preserves_source_and_axis_identity():
    a = DimRef("spectral")
    consumer = Schema((Coord("freq", (a,), "f", "CHAN_FREQ"), Var("pixels", (a,), "c", "DATA")))
    c = Refs(consumer)
    consumer = consumer.refine(c.freq.size >= 2)
    roles = {"freq": "channel", "pixels": "signal"}
    assert Spectrum.feeds(consumer).status == "unknown"
    assert Spectrum.refine(N >= 3).feeds(consumer, roles=roles).status == "guaranteed"
    assert Spectrum.feeds(consumer.with_sources(pixels="MODEL"), roles=roles).status == "disjoint"
    with pytest.raises(ValueError, match="mapping"):
        Spectrum.feeds(consumer, roles={"bad": "signal"})
    # Two independent dimensions may have the same length but use different axis names.
    split = Schema(
        (
            Coord("channel", (DimRef("a", size=4),), "f", "CHAN_FREQ"),
            Var("signal", (DimRef("b", size=4),), "c", "DATA"),
        )
    )
    assert split.feeds(Spectrum).status == "unknown"


def test_different_kinds_and_order_checks():
    dim = DimRef("x", size=4)
    ordered = Schema((Coord("x", (dim,), "f", "x", Values(order="increasing")),))
    unique = Schema((Coord("x", (dim,), "fi", "x", Values(unique=True)),))
    assert ordered.feeds(unique).status == "guaranteed"
    assert unique.feeds(ordered).status == "unknown"
    assert ordered.feeds(Schema((Coord("x", (dim,), "i", "x"),))).status == "disjoint"
    assert ordered.feeds(ordered.refine(Increasing(Refs(ordered).x))).status == "guaranteed"


def test_bounded_compatibility_matches_real_nodes():
    base = Spectrum.refine(N <= 9)
    schemas = [
        base,
        *[
            base.refine(t)
            for t in (
                Eq(N, 0),
                N >= 4,
                N < 5,
                DivisibleBy(N, 3),
                Eq(N, 1) | (N >= 7),
                Eq(N, 1) | Eq(N, 8),
                Eq(0 * ExactDiv(N, 3), 0),
                CeilDiv(N, 4) >= 2,
                Eq(N // 3, 1),
                N * N >= 25,
            )
        ],
    ]
    nodes = [
        xr.Dataset(
            {"DATA": ("chan", np.ones(i, dtype=complex))},
            coords={"CHAN_FREQ": ("chan", np.arange(i, dtype=float))},
        )
        for i in range(10)
    ]
    supports = [
        {i for i, node in enumerate(nodes) if s.match(node).validation == "valid"} for s in schemas
    ]
    for i, j in product(range(len(schemas)), repeat=2):
        p, c = supports[i], supports[j]
        expected = "guaranteed" if p <= c else "conditional" if p & c else "disjoint"
        result = schemas[i].feeds(schemas[j])
        assert result.status == expected, (i, j, p, c, result)


def test_opposite_orders_intersect_at_one_element():
    up = Spectrum.refine(Increasing(ref.channel))
    down = Spectrum.refine(Decreasing(ref.channel))
    assert up.refine(Eq(N, 1)).feeds(down).status == "guaranteed"
    assert up.refine(N >= 2).feeds(down).status == "disjoint"
    both = up.refine(Decreasing(ref.channel))
    assert both.infer(N).witnesses == ((1,),)
    with pytest.raises(ValueError, match="size"):
        both.refine(N >= 2)


def test_opposite_orders_on_aliased_coordinates_require_one_element():
    @dataset
    class Aliases:
        up = Axis(source="nu", kinds="f", values=Values(order="increasing"))
        down = Axis(source=("nu",), kinds="f")

    q = Refs(Aliases)
    both = Aliases.refine(Decreasing(q.down))
    assert both.infer(q.up.size, q.down.size).witnesses == ((1, 1),)
    assert both.feeds(both.refine(Eq(q.up.size, 1))).status == "guaranteed"
    separate = both.with_sources(down="other")
    assert separate.infer(Refs(separate).up.size).status == "multiple"


def test_declared_projections_prove_typed_requirements():
    from ArrayPact import DTypeVar, UnitVar

    @dataset
    class Noise:
        T = DTypeVar("T", kinds="c")
        U = UnitVar("U", allowed=("V", "V**-2"))
        x = Dim()
        data = Array((x,), dtype=T, units=U)
        sigma = Array((x,), dtype=T.real)
        weight = Array((x,), units=U**-2)

    q = Refs(Noise)
    requirements = Noise.refine(
        Eq(q.sigma.dtype, q.data.dtype.real), Eq(q.weight.unit, q.data.unit**-2)
    )
    assert Noise.feeds(requirements).status == "guaranteed"
