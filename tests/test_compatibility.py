"""Directed compatibility on corresponding physical roles, before opening a node."""

from itertools import product

import numpy as np
import pytest
import xarray as xr

from ArrayPact import (
    Array,
    Axis,
    CeilDiv,
    Coord,
    DimRef,
    DivisibleBy,
    Eq,
    ExactDiv,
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
    from ArrayPact import Decreasing

    up = Spectrum.refine(Increasing(ref.channel))
    down = Spectrum.refine(Decreasing(ref.channel))
    assert up.refine(Eq(N, 1)).feeds(down).status == "guaranteed"
    assert up.refine(N >= 2).feeds(down).status == "disjoint"
    both = up.refine(Decreasing(ref.channel))
    assert both.infer(N).witnesses == ((1,),)
    with pytest.raises(ValueError, match="size"):
        both.refine(N >= 2)


def test_declared_projections_prove_typed_requirements():
    from ArrayPact import Dim, DTypeVar, UnitVar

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
