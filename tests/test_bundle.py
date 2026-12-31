"""Joint solutions across independent nodes without xarray alignment."""

import json

import arraypact_radio as apr
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

import arraypact as ap
from examples.tutorial_bundle import (
    Catalogue,
    ICRSObservation,
    Image,
    Observation,
    datasets,
    inputs,
)


def test_independent_contracts_shared_symbols_and_portable_refinement():
    ds = datasets()
    doc = ICRSObservation.to_json()
    assert "arraypact_radio" not in doc
    restored = ap.Bundle.from_json(doc)
    assert restored == ICRSObservation and restored.to_json() == doc
    report = restored.match(**ds)
    assert report.validation == "incomplete"
    with pytest.raises(ValueError, match="unchecked"):
        report.bind()
    view = report.check_coordinates().bind()
    assert view.frame == "ICRS"
    assert view.image["pixels"].data is ds["image"].restored.data
    assert tuple(view.catalogue["positions"]) == ("ra", "dec")
    assert tuple(a.name for a in view.frequency) == ("nu", "channel_freq")
    with pytest.raises(TypeError):
        view.symbols["frame"] = "FK5"
    ds["image"].attrs["reference_frame"] = "FK5"
    assert inputs.match(**ds).check_coordinates().resolution == "unique"
    assert Observation.match(**ds).validation == "invalid"
    for member, keys in (("catalogue", ("ra", "dec")), ("visibility", ("phase_ra", "phase_dec"))):
        for key in keys:
            ds[member][key].attrs["frame"] = "FK5"
    assert Observation.match(**ds).check_coordinates().bind().frame == "FK5"
    assert restored.match(**ds).validation == "invalid"


def test_domain_errors_and_foreign_references_rejected_early():
    r = ap.Refs(inputs)
    with pytest.raises(TypeError, match="kinds"):
        inputs.share(frame=(r.visibility.correlation.basis, r.image.sky.frame))
    with pytest.raises(TypeError):
        Observation.refine(ap.Eq(ap.Refs(Observation).frame, apr.Linear()))
    with pytest.raises(TypeError):
        inputs.share(frequency=(r.image.frequency, ap.Refs(ap.bundle(v=Image)).v.frequency))
    with pytest.raises(ValueError):
        Observation.match(image=datasets()["image"])
    with pytest.raises(ValueError):
        inputs.share(missing=(r.catalogue.positions.frame, r.image.missing))
    with pytest.raises(ValueError):
        ICRSObservation.refine(ap.Eq(ap.Refs(ICRSObservation).frame, "FK5"))

    @ap.dataset
    class A:
        sky = apr.CelestialGrid(frame=apr.ICRS())
        image = ap.Array((sky,))

    @ap.dataset
    class B:
        sky = apr.CelestialGrid(frame=apr.Galactic())
        image = ap.Array((sky,))

    b = ap.bundle(a=A, b=B)
    refs = ap.Refs(b)
    with pytest.raises(ValueError, match="conflicting"):
        b.share(frame=(refs.a.sky.frame, refs.b.sky.frame))


@ap.dataset
class Spectrum:
    freq = apr.Frequency(source="nu")
    pixels = ap.Array((freq,), source="data")


def spectrum(values, units="MHz", observer="LSRK", dim="c"):
    attrs = {"units": units}
    if observer is not None:
        attrs["observer"] = observer
    return xr.Dataset(
        {"data": (dim, da.zeros(len(values)))},
        coords={"nu": (dim, np.asarray(values, dtype=float), attrs)},
    )


def test_symbol_cannot_shadow_an_axis_in_a_bundle_or_document():
    @ap.dataset
    class Channels:
        freq = apr.Frequency(
            source="nu", frame=ap.ValueVar("freq", kind="spectral_frame", allowed=("LSRK",))
        )

    pair = ap.bundle(a=Channels, b=Channels)
    r = ap.Refs(pair)
    frames = pair.share(observer=(r.a.freq.frame, r.b.freq.frame))
    a, b = spectrum([100.0], "Hz"), spectrum([900.0], "Hz")
    assert frames.match(a=a, b=b).check_coordinates().bind().observer == "LSRK"
    with pytest.raises(ValueError, match=r"ambiguous.*a\.freq"):
        pair.share(channels=(r.a.freq, r.b.freq))
    doc = json.loads(frames.to_json())
    doc["groups"][0]["paths"] = [["a", "freq"], ["b", "freq"]]
    with pytest.raises(ValueError, match=r"ambiguous.*a\.freq"):
        ap.Bundle.from_json(json.dumps(doc))


def test_multicomponent_coordinates_cannot_be_shared_as_anonymous_axes():
    pair = ap.bundle(a=Catalogue, b=Catalogue)
    refs = ap.Refs(pair)
    shared = pair.share(sky=(refs.a.positions, refs.b.positions))
    a = datasets()["catalogue"]
    b = a.copy(deep=True)
    assert shared.match(a=a, b=b).check_coordinates().resolution == "unique"
    for name in ("ra", "dec"):
        b[name].attrs["frame"] = "Galactic"
    assert shared.match(a=a, b=b).validation == "invalid"
    with pytest.raises(ValueError, match="component.*positions"):
        pair.share(sky=(refs.a["positions.ra"], refs.b["positions.dec"]))
    with pytest.raises(ValueError, match="component.*positions"):
        pair.refine(ap.Aligned(refs.a["positions.ra"], refs.b["positions.ra"], atol=1))
    doc = json.loads(shared.to_json())
    doc["groups"][0]["paths"] = [["a", "positions.ra"], ["b", "positions.dec"]]
    with pytest.raises(ValueError, match="component.*positions"):
        ap.Bundle.from_json(json.dumps(doc))


@pytest.mark.parametrize("reverse", [False, True])
def test_only_context_checking_the_bound_attribute_can_stand_in_for_a_property(reverse):
    @ap.dataset
    class WithFrame:
        x = ap.Axis(source="x", frame=ap.ValueVar(), context=("observer",))

    @ap.dataset
    class WithoutFrame:
        x = ap.Axis(source="x", context=("observer",))

    @ap.dataset
    class WithObserver:
        freq = apr.Frequency(source="nu", frame=apr.SpectralFrame())

    a, b = (WithoutFrame, WithFrame) if reverse else (WithFrame, WithoutFrame)
    pair = ap.bundle(a=a, b=b)
    refs = ap.Refs(pair)
    shared = ap.Bundle.from_json(pair.share(v=(refs.a.x, refs.b.x)).to_json())

    def node(frame):
        return xr.Dataset(coords={"x": ("d", [1.0], {"observer": "same", "frame": frame})})

    report = shared.match(a=node("ICRS"), b=node("Galactic"))
    assert report.validation == "invalid" and "properties" in report.explain()

    a, b = (Spectrum, WithObserver) if reverse else (WithObserver, Spectrum)
    pair = ap.bundle(a=a, b=b)
    refs = ap.Refs(pair)
    shared = ap.Bundle.from_json(pair.share(v=(refs.a.freq, refs.b.freq)).to_json())
    ds = spectrum([1.0])
    assert shared.match(a=ds, b=ds).check_coordinates().resolution == "unique"
    assert shared.match(a=ds, b=spectrum([1.0], observer="BARY")).validation == "invalid"


@pytest.mark.parametrize("name", ["unit", "dtype", "size"])
def test_native_axis_properties_are_reserved_in_declarations_and_json(name):
    def contract(prop):
        @ap.dataset
        class Samples:
            x = ap.Axis(
                source="v",
                attrs=(ap.Key("label", bind=ap.ValueVar()),),
                properties=((prop, "label"),),
            )

        return Samples

    with pytest.raises(ValueError, match=f"reserved.*{name}"):
        contract(name)
    doc = json.loads(contract("instrument").to_json())
    doc["systems"][0]["properties"][0][0] = name
    with pytest.raises(ValueError, match=f"reserved.*{name}"):
        ap.Schema.from_json(json.dumps(doc))


def test_exact_frequency_shares_preserve_adjacent_values_and_tolerance_boundaries():
    pair = ap.bundle(a=Spectrum, b=Spectrum)
    r = ap.Refs(pair)
    exact = pair.share(f=(r.a.freq, r.b.freq))
    a = spectrum([91.32])
    b = spectrum([np.nextafter(91.32, np.inf)])
    assert exact.match(a=a, b=b).check_coordinates().validation == "invalid"
    gap_hz = float(np.spacing(91.32) * 1e6)
    for limit, expected in [(float(np.nextafter(gap_hz, 0)), "invalid"), (gap_hz, "valid")]:
        near = pair.refine(apr.Aligned(r.a.freq, r.b.freq, atol=limit))
        assert near.match(a=a, b=b).check_coordinates().validation == expected

    # The rounded Hz representation cannot identify which MHz value was supplied.
    hz = spectrum([91_320_000.0], "Hz")
    near = pair.refine(apr.Aligned(r.a.freq, r.b.freq, atol=gap_hz))
    for original in (a, b):
        assert exact.match(a=original, b=hz).check_coordinates().validation == "invalid"
        assert near.match(a=original, b=hz).check_coordinates().validation == "valid"


@pytest.mark.parametrize("unit, value", [("s", 2**53), ("min", 2**53), ("min", 2**53 + 1)])
def test_scaled_integer_comparison_preserves_each_tick(unit, value):
    @ap.dataset
    class Clock:
        t = ap.Axis(source="t", kinds="iu", scales=(("s", 1.0), ("min", 60.0)))

    def ticks(n, label):
        return xr.Dataset(coords={"t": ("i", [n], {"units": label})})

    pair = ap.bundle(a=Clock, b=Clock)
    r = ap.Refs(pair)
    exact = pair.share(time=(r.a.t, r.b.t))
    near = pair.refine(ap.Aligned(r.a.t, r.b.t, atol=1))
    a = ticks(value, unit)
    seconds = value * (60 if unit == "min" else 1)
    assert exact.match(a=a, b=ticks(seconds, "s")).check_coordinates().validation == "valid"
    b = ticks(seconds + 1, "s")
    assert exact.match(a=a, b=b).check_coordinates().validation == "invalid"
    assert near.match(a=a, b=b).check_coordinates().validation == "valid"
    assert near.match(a=a, b=ticks(seconds + 2, "s")).check_coordinates().validation == "invalid"


@pytest.mark.parametrize("auxiliary", [False, True])
def test_single_component_names_survive_compilation_and_loading(auxiliary):
    def contract(component):
        @ap.dataset
        class Samples:
            if auxiliary:
                d = ap.Dim()
                x = ap.Auxiliary((d,), (component,), (ap.Axis(source="v"),))
            else:
                x = ap.Axis(source="v", components=(component,))

        return ap.Schema.from_json(Samples.to_json())

    pair = ap.bundle(a=contract("distance"), b=contract("time"))
    r = ap.Refs(pair)
    with pytest.raises(TypeError, match="incompatible coordinate systems"):
        pair.share(common=(r.a.x, r.b.x))
    same = ap.bundle(a=contract("distance"), b=contract("distance"))
    r = ap.Refs(same)
    ds = xr.Dataset(coords={"v": ("x", [1.0, 2.0])})
    bound = same.share(common=(r.a.x, r.b.x)).match(a=ds, b=ds).check_coordinates().bind()
    assert tuple(x.name for x in bound.common) == ("v", "v")


def test_frequency_order_unit_conversion_size_and_pairwise_tolerance():
    b = ap.bundle(a=Spectrum, b=Spectrum)
    r = ap.Refs(b)
    count = b.share(n=(r.a.freq.size, r.b.freq.size))
    exact = b.share(freq=(r.a.freq, r.b.freq))
    near = b.refine(apr.Aligned(r.a.freq, r.b.freq, atol=1.0))
    near = ap.Bundle.from_json(near.to_json())
    a = spectrum([100, 101])
    other = spectrum([100e6, 101e6], "Hz", dim="chan")
    assert exact.match(a=a, b=other).check_coordinates().resolution == "unique"
    other.nu.data[1] += 0.5
    assert near.match(a=a, b=other).check_coordinates().validation == "valid"
    assert exact.match(a=a, b=other).check_coordinates().validation == "invalid"
    reversed_ = spectrum([101, 100])
    assert count.match(a=a, b=reversed_).check_coordinates().bind().n == 2
    assert exact.match(a=a, b=reversed_).check_coordinates().validation == "invalid"
    assert count.match(a=a, b=spectrum([100])).validation == "invalid"
    assert exact.match(a=a, b=spectrum([100])).validation == "invalid"
    for observer in ("BARY", None, ""):
        assert exact.match(a=a, b=spectrum([100, 101], observer=observer)).validation == "invalid"
    with pytest.raises(ValueError):
        b.refine(apr.Aligned(r.a.freq, r.b.freq, atol=-1.0))


def test_joint_resolution_rejects_one_of_two_frequency_candidates_without_reading_payload():
    b = ap.bundle(a=Spectrum, b=Spectrum.with_sources(freq=("f1", "f2")))
    r = ap.Refs(b)
    shared = b.share(freq=(r.a.freq, r.b.freq))
    a = spectrum([100, 101])
    attrs = {"units": "MHz", "observer": "LSRK"}
    other = xr.Dataset(
        {"data": ("x", da.ones(2, name="payload"))},
        coords={
            "f1": ("x", da.from_array([100.0, 102.0], name="first"), attrs),
            "f2": ("x", da.from_array([100.0, 101.0], name="second"), attrs),
        },
    )
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        report = shared.match(a=a, b=other)
        assert not tasks
        result = report.check_coordinates()
        assert result.bind().b["freq"].name == "f2"
    assert tasks and not any("payload" in str(t) for t in tasks)
    # Both candidates now satisfy the joint constraint. Bind neither.
    other["f1"] = other.f2
    report = shared.match(a=a, b=other).check_coordinates()
    assert report.resolution == "ambiguous"
    with pytest.raises(ValueError, match="ambiguous"):
        report.bind()


def test_joint_metadata_candidates_must_satisfy_all_shares_at_once():
    @ap.dataset
    class Pick:
        telescope = ap.ValueVar()
        field = ap.ValueVar()
        d = ap.Array((), attrs=(ap.Key("obs", bind=telescope), ap.Key("field", bind=field)))

    b = ap.bundle(a=Pick, b=Pick)
    r = ap.Refs(b)
    pair = b.share(telescope=(r.a.telescope, r.b.telescope), field=(r.a.field, r.b.field))

    def node(*items):
        return xr.Dataset(
            {f"v{i}": ((), 1, {"obs": o, "field": f}) for i, (o, f) in enumerate(items)}
        )

    a = node(("A", 1), ("B", 2))
    ds = node(("A", 2), ("B", 1))
    assert pair.match(a=a, b=ds).validation == "invalid"
    ds = node(("B", 2), ("A", 2))
    result = pair.match(a=a, b=ds).bind()
    assert result.a["d"].name == "v1" and result.b["d"].name == "v0"
    assert result.telescope == "B" and result.field == 2


def test_independent_proven_ambiguities_do_not_materialize_the_cartesian_product():
    @ap.dataset
    class Pick:
        value = ap.Array(())

    ds = xr.Dataset({f"x{i}": i for i in range(16)})
    pair = ap.bundle(a=Pick, b=Pick, c=Pick, d=Pick)
    report = pair.match(a=ds, b=ds, c=ds, d=ds)
    assert report.validation == "valid" and report.resolution == "ambiguous"
    assert len(report._rows) <= 2
    with pytest.raises(ValueError, match="ambiguous"):
        report.bind()

    mixed = ap.bundle(a=Pick, b=Pick, c=Spectrum)
    for value, expected in [(1, "ambiguous"), (-1, "invalid")]:
        pending = mixed.match(a=ds, b=ds, c=spectrum([value]))
        assert pending.resolution == "incomplete"
        assert pending.pending_coordinates == ("c.freq",)
        assert pending.check_coordinates().resolution == expected


def test_grid_shares_require_all_pairs_and_are_order_independent():
    b = ap.bundle(a=Image, b=Image, c=Image)
    r = ap.Refs(b)
    schema = b.share(grid=(r.a.sky, r.b.sky, r.c.sky), n=(r.a.frequency.size, r.b.frequency.size))
    ds = datasets()["image"]
    m = ap.Bundle.from_json(schema.to_json()).match(a=ds, b=ds, c=ds)
    assert len(m.pending_grids) == 3

    def check(pair):
        assert pair.left.source == pair.right.source == "restored"
        return ap.GridResult("misaligned" if pair.left.member == "b" else "aligned", checked=64)

    assert m.check_grids(check).validation == "invalid"
    assert m.check_coordinates().check_grids(check).validation == "invalid"
    pending = m.check_grids(lambda p: ap.GridResult("unknown", "no mapping")).check_coordinates()
    assert pending.validation == "incomplete" and "no mapping" in pending.explain()
    bound = pending.check_grids(lambda p: ap.GridResult("aligned", checked=64)).bind()
    assert len(bound.grid) == 3 and bound.n == 2
    assert schema.match(a=ds, b=ds, c=ds.isel(x=slice(1, None))).validation == "invalid"


def test_real_grid_alignment_is_a_predicate_not_a_shared_symbol():
    b = ap.bundle(a=Image, b=Image)
    r = ap.Refs(b)
    aligned = b.refine(apr.Aligned(r.a.sky, r.b.sky, atol=0.05))
    ds = datasets()["image"]
    report = aligned.match(a=ds, b=ds).check_coordinates()
    assert report.pending_grids[0].atol == 0.05

    def answer(offset):
        return report.check_grids(lambda p: ap.GridResult("aligned", checked=64, maximum=offset))

    assert answer(0.04).bind().symbols == {}
    assert answer(0.08).validation == "invalid"
    assert "a.restored vs b.restored" in answer(0.08).explain()
    assert "maximum=0.08 atol=0.05" in answer(0.08).explain()


def test_cross_axis_integer_coordinates_retain_single_steps_above_float_precision():
    @ap.dataset
    class Samples:
        tick = ap.Axis(source="tick", kinds="iuf")

    pair = ap.bundle(a=Samples, b=Samples)
    r = ap.Refs(pair)
    exact = pair.share(ticks=(r.a.tick, r.b.tick))
    near = pair.refine(ap.Aligned(r.a.tick, r.b.tick, atol=0.5))
    one = pair.refine(ap.Aligned(r.a.tick, r.b.tick, atol=1.0))
    a = xr.Dataset(coords={"tick": ("n", [2**53 + 1])})
    for dtype in ("f8", "i8", "u8"):
        b = xr.Dataset(coords={"tick": ("m", np.array([2**53], dtype=dtype))})
        assert exact.match(a=a, b=b).check_coordinates().validation == "invalid"
        assert near.match(a=a, b=b).check_coordinates().validation == "invalid"
        assert one.match(a=a, b=b).check_coordinates().resolution == "unique"
    for value in (np.inf, np.nan):
        b = xr.Dataset(coords={"tick": ("m", [value])})
        assert exact.match(a=a, b=b).check_coordinates().validation == "invalid"


def test_exact_shares_do_not_promote_integer_ticks_to_complex_or_temporal_values():
    @ap.dataset
    class Samples:
        tick = ap.Axis(source="tick")

    pair = ap.bundle(a=Samples, b=Samples)
    r = ap.Refs(pair)
    exact = pair.share(ticks=(r.a.tick, r.b.tick))

    def ticks(value):
        return xr.Dataset(coords={"tick": ("i", [value])})

    for left, right in [
        (2**53 + 1, complex(2**53)),
        (2, 2 + 1j),
        (2, np.timedelta64(2, "s")),
    ]:
        for a, b in [(left, right), (right, left)]:
            report = exact.match(a=ticks(a), b=ticks(b)).check_coordinates()
            assert report.validation == "invalid" and "ticks" in report.explain()
    assert exact.match(a=ticks(2), b=ticks(2 + 0j)).check_coordinates().resolution == "unique"


def test_temporal_overflow_rejects_only_the_incompatible_candidate():
    @ap.dataset
    class Times:
        t = ap.Axis(source="t")

    pair = ap.bundle(a=Times, b=Times.with_sources(t=("bad", "good")))
    r = ap.Refs(pair)
    shared = pair.share(time=(r.a.t, r.b.t))
    a = xr.Dataset(coords={"t": ("n", np.array(["2500"], dtype="datetime64[s]"))})
    # The first candidate is exactly the wrapped nanosecond representation.
    bad = np.array(["1915-06-14T00:25:26.290448384"], dtype="datetime64[ns]")
    good = np.array(["2500"], dtype="datetime64[ms]")
    b = xr.Dataset(coords={"bad": ("m", bad), "good": ("m", good)})
    assert shared.match(a=a, b=b).check_coordinates().bind().b["t"].name == "good"
    failed = shared.match(a=a, b=b.drop_vars("good")).check_coordinates()
    assert failed.validation == "invalid" and "bad" in failed.explain()


@pytest.mark.parametrize("scaled", [False, True])
def test_axis_dtype_symbol_supplies_the_numeric_kinds_for_alignment(scaled):
    @ap.dataset
    class Samples:
        t = ap.Axis(
            source="t",
            dtype=ap.DTypeVar("T", kinds="f"),
            scales=(("s", 1), ("ms", 0.001)) if scaled else (),
        )

    pair = ap.bundle(a=Samples, b=Samples)
    r = ap.Refs(pair)
    aligned = ap.Bundle.from_json(pair.refine(ap.Aligned(r.a.t, r.b.t, atol=0.1)).to_json())
    a = xr.Dataset(coords={"t": ("n", [1.0], {"units": "s"})})

    def seconds(value):
        units, factor = ("ms", 1000) if scaled else ("s", 1)
        return xr.Dataset(coords={"t": ("m", [value * factor], {"units": units})})

    assert aligned.match(a=a, b=seconds(1.05)).check_coordinates().resolution == "unique"
    assert aligned.match(a=a, b=seconds(1.2)).check_coordinates().validation == "invalid"


def test_time_scale_and_spectral_frame_are_independent_shared_properties():
    @ap.dataset
    class A:
        t = apr.Time(scale="UTC", source="t")
        f = apr.Frequency(frame=apr.SpectralFrame(), source="f")

    @ap.dataset
    class B:
        t = apr.Time(scale=apr.TimeScale(), source="time")
        f = apr.Frequency(frame=apr.TOPO(), source="nu")

    pair = ap.bundle(a=A, b=B)
    r = ap.Refs(pair)
    shared = pair.share(scale=(r.a.t.scale, r.b.t.scale), observer=(r.a.f.frame, r.b.f.frame))
    a = xr.Dataset(
        coords={
            "t": ("x", [0.0, 1.0], {"scale": "UTC", "units": "s"}),
            "f": ("y", [1.0, 2.0], {"observer": "TOPO", "units": "MHz"}),
        }
    )
    b = xr.Dataset(
        coords={
            "time": ("row", [5.0], {"scale": "UTC", "units": "s"}),
            "nu": ("chan", [3.0], {"observer": "TOPO", "units": "MHz"}),
        }
    )
    view = ap.Bundle.from_json(shared.to_json()).match(a=a, b=b).check_coordinates().bind()
    assert view.scale == "UTC" and view.observer == "TOPO"
    b.time.attrs["scale"] = "TAI"
    assert shared.match(a=a, b=b).validation == "invalid"
    with pytest.raises(TypeError):
        shared.refine(ap.Eq(ap.Refs(shared).observer, apr.TAI()))
    with pytest.raises(ValueError):
        shared.refine(ap.Eq(ap.Refs(shared).observer, apr.BARY()))


def test_cross_contract_basis_and_correlation_have_distinct_meanings():
    @ap.dataset
    class Correlated:
        corr = apr.Correlation(source="products")

    @ap.dataset
    class Jones:
        out = apr.Receptor(source="a")
        inp = apr.Receptor(source="b")

    base = ap.bundle(v=Correlated, g=Jones)
    r = ap.Refs(base)
    shared = base.share(basis=(r.v.corr.basis, r.g.out.basis, r.g.inp.basis))
    v = datasets()["visibility"]
    g = xr.Dataset(
        coords={
            "a": ("i", ["X", "Y"], {"basis": "linear"}),
            "b": ("j", ["X", "Y"], {"basis": "linear"}),
        }
    )
    assert shared.match(v=v, g=g).check_coordinates().bind().basis == "linear"
    g["b"] = ("j", ["R", "L"], {"basis": "circular"})
    assert shared.match(v=v, g=g).validation == "invalid"
    both = ap.bundle(v=Correlated, w=Correlated)
    refs = ap.Refs(both)
    with pytest.raises(TypeError, match="numeric"):
        both.refine(ap.Aligned(refs.v.corr, refs.w.corr, atol=1))
    flipped = v.isel(corr=slice(None, None, -1))
    assert (
        both.share(b=(refs.v.corr.basis, refs.w.corr.basis))
        .match(v=v, w=flipped)
        .check_coordinates()
        .validation
        == "valid"
    )
    assert (
        both.share(c=(refs.v.corr, refs.w.corr))
        .match(v=v, w=flipped)
        .check_coordinates()
        .validation
        == "invalid"
    )


def test_shared_velocity_requires_the_same_doppler_convention():
    @ap.dataset
    class Velocities:
        velocity = apr.Velocity(frame=apr.LSRK(), source="v")

    b = ap.bundle(a=Velocities, b=Velocities)
    r = ap.Refs(b)
    both = b.share(v=(r.a.velocity, r.b.velocity))

    def node(doppler, units, values):
        attrs = {"observer": "LSRK", "units": units, "doppler_type": doppler}
        return xr.Dataset(coords={"v": ("x", values, attrs)})

    a = node("radio", "m/s", [-1000.0, 0.0])
    other = node("optical", "km/s", [-1.0, 0.0])
    assert both.match(a=a, b=other).validation == "invalid"
    other.v.attrs["doppler_type"] = "radio"
    assert both.match(a=a, b=other).check_coordinates().resolution == "unique"


def test_shared_scalar_literals_keep_distinct_types_after_json_round_trip():
    @ap.dataset
    class Value:
        symbol = ap.ValueVar()
        key = ap.Key("value", bind=symbol)

    b = ap.bundle(role=Value, dim=Value)
    r = ap.Refs(b)
    b = b.share(value=(r["role"].symbol, r["dim"].symbol))
    ref = ap.Refs(b).value
    versions = [b.refine(ap.Eq(ref, x)) for x in (True, 1, 1.0)]
    assert len({ap.Bundle.from_json(spec.to_json()) for spec in versions}) == 3
    ds = xr.Dataset(attrs={"value": 1})
    assert [s.match(role=ds, dim=ds).validation for s in versions] == [
        "invalid",
        "valid",
        "invalid",
    ]


def test_sharing_native_representation_is_separate_from_sharing_channel_values():
    b = ap.bundle(a=Spectrum, b=Spectrum)
    r = ap.Refs(b)
    shared = b.share(unit=(r.a.freq.unit, r.b.freq.unit), dtype=(r.a.freq.dtype, r.b.freq.dtype))
    ds = spectrum([1, 2])
    assert shared.match(a=ds, b=spectrum([1e6, 2e6], "Hz")).validation == "invalid"
    other = spectrum([1, 2])
    other["nu"] = other.nu.astype("f4")
    assert shared.match(a=ds, b=other).validation == "invalid"
    view = shared.match(a=ds, b=ds).check_coordinates().bind()
    assert view.unit == "MHz" and view.dtype == np.dtype("f8")


@pytest.mark.parametrize("bad", ["field", "part", "slot", "unknown", "constant", "missing"])
def test_corrupt_bundle_rejected(bad):
    doc = json.loads(Observation.to_json())
    group = doc["groups"][0]
    if bad == "field":
        group["execute"] = True
    elif bad == "part":
        group["paths"][0][0] = "missing"
    elif bad == "slot":
        group["paths"][0][2] = "basis"
    elif bad == "unknown":
        doc["format"] = "something"
    elif bad == "constant":
        group["fixed"] = "unknown"
    else:
        del group["paths"]
    with pytest.raises((ValueError, TypeError)):
        ap.Bundle.from_json(json.dumps(doc))
