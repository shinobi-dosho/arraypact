"""Coordinate declarations preserve domain membership, frame evidence and laziness."""

import json
from copy import copy
from dataclasses import replace

import arraypact_radio as apr
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

import arraypact as ap


@ap.dataset
class Products:
    frame = apr.ICRS()
    radesys = ap.Key("RADESYS", bind=frame)
    sky = apr.CelestialGrid(frame=frame)
    chan = ap.Dim()
    restored = ap.Array((chan, sky), source="image")
    residual = ap.Array((chan, sky.y, sky.x), source="resid")
    mask = ap.ArrayOf(restored, shared_over=(chan,), source="mask", kinds="b")
    row = ap.ArrayOf(restored, shared_over=(chan, sky.x), source="row")


def products():
    data = da.zeros((2, 3, 5))
    return xr.Dataset(
        {
            "image": (("z", "j", "i"), data),
            "resid": (("z", "j", "i"), data),
            "mask": (("j", "i"), da.ones((3, 5), dtype=bool)),
            "row": ("j", da.zeros((3,))),
        },
        attrs={"RADESYS": "ICRS"},
    )


def test_full_sampling_requires_all_pairs_even_after_projection():
    s = ap.Schema.from_json(Products.to_json())
    assert s == Products and hash(s) == hash(Products)
    assert s.systems[0].members == ("restored", "residual", "mask")
    ds = products()
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        report = s.match(ds).project("restored", "radesys")
        assert report.validation == "incomplete"
        pairs = report.pending_grids
        assert len(pairs) == 3
        assert all(p.right.shape == (3, 5) and p.left.dims == ("j", "i") for p in pairs)
        with pytest.raises(ValueError, match="unchecked grid"):
            report.bind()
        sampled = report.check_grids(lambda pair: ap.GridResult("aligned", checked=5))
        assert sampled.validation == "incomplete"
        result = sampled.check_grids(lambda pair: ap.GridResult("aligned", checked=15, maximum=0.0))
        assert result.bind().symbols["frame"] == "ICRS"
        assert result.bind().dims == {"chan": "z", "sky.y": "j", "sky.x": "i"}
        assert result.bind()["restored"].data is ds.image.data
        bad = report.check_grids(
            lambda pair: (
                ap.GridResult("misaligned", "offset")
                if pair.left.role == "residual"
                else ap.GridResult("aligned")
            )
        )
        assert bad.validation == "invalid" and "offset" in bad.explain()
        assert report.check_grids(lambda p: ap.GridResult("unknown")).resolution == "incomplete"
        assert (
            report.check_grids(lambda p: ap.GridResult("aligned", maximum=0.1)).validation
            == "invalid"
        )
    assert not tasks


def test_grid_axes_are_distinct_from_grid_ownership():
    @ap.dataset
    class Views:
        y, x = ap.Dim(), ap.Dim()
        target = apr.CelestialGrid(dims=(y, x), frame="ICRS", frame_key="a_frame")
        other = apr.CelestialGrid(dims=(y, x), frame="Galactic", frame_key="b_frame")
        a = ap.Array((target,), source="a")
        b = ap.Array((other.y, other.x), source="b")
        c = ap.Array((y, x), source="c")

    ds = xr.Dataset(
        {key: (("y", "x"), np.ones((2, 3))) for key in "abc"},
        attrs={"a_frame": "ICRS", "b_frame": "Galactic"},
    )
    assert Views.match(ds).resolution == "unique"
    assert [s.members for s in Views.systems] == [("a",), ("b",)]
    sky = apr.CelestialGrid()
    assert sky.y is sky.y and sky.ndim == 2
    with pytest.raises(ValueError, match="all named"):
        ap.Array((sky.x, sky.dims[0]))
    with pytest.raises(ValueError, match="undeclared grid"):

        @ap.dataset
        class Bad:
            data = ap.Array((sky,))


@pytest.mark.parametrize("projected", [False, True])
def test_replacing_a_source_preserves_grid_membership(projected):
    @ap.dataset
    class Images:
        sky = apr.CelestialGrid(frame="ICRS")
        first = ap.Array((sky.y, sky.x) if projected else (sky,), source="a")
        second = replace(first, source="b")

    ds = xr.Dataset({k: (("y", "x"), np.ones((2, 3))) for k in "ab"}, attrs={"frame": "ICRS"})
    report = ap.Schema.from_json(Images.to_json()).match(ds)
    assert report.validation == "incomplete"
    (pair,) = report.pending_grids
    assert (pair.left.source, pair.right.source) == ("a", "b")
    assert report.check_grids(lambda p: ap.GridResult("misaligned")).validation == "invalid"
    assert (
        report.check_grids(lambda p: ap.GridResult("aligned", checked=6)).bind()["second"].name
        == "b"
    )


def test_direct_auxiliary_preserves_component_dimension_requirements():
    receptor = apr.Receptor(source="pol")
    with pytest.raises(ValueError, match="size"):
        ap.Auxiliary((ap.Dim(),), ("value",), (receptor,), family="receptor")
    with pytest.raises(ValueError, match="name"):
        ap.Auxiliary((ap.Dim(name="y"),), ("value",), (ap.Axis(name="x"),))
    for dims in [(), (ap.Dim(), ap.Dim())]:
        with pytest.raises(ValueError, match="size"):
            ap.Auxiliary(dims, ("value",), (receptor,))

    @ap.dataset
    class Receptors:
        d = ap.Dim(size=2)
        p = ap.Auxiliary((d,), ("value",), (receptor,), family="receptor")

    ds = xr.Dataset(coords={"pol": ("p", ["X", "Y"], {"basis": "linear"})})
    assert Receptors.match(ds).check_coordinates().resolution == "unique"
    assert Receptors.match(ds.isel(p=slice(1))).validation == "invalid"


def test_plan_replay_preserves_grid_obligations():
    ds = products()
    plan = Products.plan(ds)
    assert plan.pending_grids == ("sky",)
    assert "Reader evidence pending for sky" in plan.explain()
    loaded = ap.ConversionPlan.from_json(plan.to_json(), ds)
    assert loaded == plan
    report = Products.match(loaded.apply(ds))
    assert len(report.pending_grids) == 3 and report.resolution == "incomplete"
    ds.attrs["RADESYS"] = "FK5"
    with pytest.raises(ValueError):
        loaded.apply(ds)


def test_normalized_cube_requires_ordered_centres_and_explicit_optional_metadata():
    ds = xr.Dataset(
        {"image": (("chan", "y", "x"), da.zeros((3, 2, 4)))},
        coords={"frequency": ("chan", [3e8, 2e8, 1e8], {"units": "Hz"})},
    )
    assert apr.FrequencyCube.match(ds).check_coordinates().resolution == "unique"
    spec = apr.frequency_cube(bunit="Jy/beam", frame=apr.ICRS())
    assert spec.match(ds).validation == "invalid"
    ds.attrs.update(BUNIT="Jy/beam", frame="ICRS")
    bound = ap.Schema.from_json(spec.to_json()).match(ds).check_coordinates().bind()
    assert bound["image"].data is ds.image.data
    assert bound["brightness"] == "Jy/beam"
    assert spec.match(ds.transpose("chan", "x", "y")).validation == "invalid"
    assert spec.match(ds.rename(chan="channel")).validation == "invalid"
    for invalid in (0.0, np.nan, 3e8):
        ds.frequency.data[1] = invalid
        assert spec.match(ds).check_coordinates().validation == "invalid"
    ds.frequency.attrs["units"] = "MHz"
    assert spec.match(ds).validation == "invalid"


def test_wrong_dimension_or_reference_metadata_cannot_be_rescued_by_a_reader():
    ds = products()
    ds["resid"] = (("z", "j", "unrelated"), ds.resid.data)
    assert Products.match(ds).validation == "invalid"
    for label in ("Galactic", None):
        ds = products()
        ds.attrs["RADESYS"] = label
        report = Products.match(ds)
        assert report.validation == "invalid" and not report.pending_grids


def test_grid_evidence_eliminates_only_the_rejected_candidate():
    @ap.dataset
    class Model:
        sky = apr.CelestialGrid()
        image = ap.Array((sky,), source="a")
        model = ap.Array((sky,), source=("b", "c"))

    ds = xr.Dataset({k: (("i", "j"), np.ones((2, 3))) for k in "abc"}, attrs={"frame": "ICRS"})
    report = Model.match(ds)
    assert report.resolution == "incomplete"
    checked = report.check_grids(
        lambda p: ap.GridResult("aligned" if p.right.source == "c" else "misaligned")
    )
    assert checked.bind()["model"].name == "c"
    undecided = report.check_grids(
        lambda p: ap.GridResult("aligned" if p.right.source == "c" else "unknown")
    )
    assert undecided.resolution == "incomplete"
    assert undecided.project("image").bind()["image"].name == "a"


def test_auxiliary_shapes_and_scalar_components_bind_without_payload_reads():
    @ap.dataset
    class Field:
        frame = apr.ICRS()
        source = ap.Dim()
        positions = apr.Direction((source,), frame=frame)
        phase = apr.Direction((), frame=frame, ra="pra", dec="pdec", units="rad")
        antenna = ap.Dim()
        location = apr.Position((antenna,), frame=apr.ITRF())
        time = ap.Dim()
        baseline = ap.Dim()
        tracks = apr.UVW((time, baseline), frame=frame)

    coords = {}
    for labels, dims, sizes, units, frame in [
        (("ra", "dec"), ("src",), (2,), "deg", "ICRS"),
        (("pra", "pdec"), (), (), "rad", "ICRS"),
        (("x", "y", "z"), ("ant",), (3,), "m", "ITRF"),
        (("u", "v", "w"), ("t", "bl"), (4, 5), "m", "ICRS"),
    ]:
        coords.update(
            {name: (dims, da.zeros(sizes), {"units": units, "frame": frame}) for name in labels}
        )
    ds = xr.Dataset(coords=coords)
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        view = ap.Schema.from_json(Field.to_json()).match(ds).bind()
        selected = Field.match(ds).project("positions").bind()
        assert tuple(selected["positions"]) == ("ra", "dec")
        assert "phase.ra" not in selected.sources and not selected.symbols
        assert view["positions"]["ra"].shape == (2,)
        assert view["phase"]["dec"].dims == ()
        assert view["location"]["z"].shape == (3,)
        assert view["tracks"]["w"].shape == (4, 5)
        ds.pdec.attrs["frame"] = "FK5"
        assert Field.match(ds).validation == "invalid"
    assert not tasks


def test_axis_hierarchy_and_scientific_domains():
    basis = apr.Linear()
    f = apr.Frequency(frame=apr.LSRK())
    assert (
        isinstance(f, (ap.Grid,)) and isinstance(f, ap.Dim) and isinstance(f, ap.CoordinateSystem)
    )
    assert f.dims == (f,) and f.ndim == 1
    assert apr.Correlation(basis=basis).basis is basis
    with pytest.raises(TypeError):
        apr.CelestialGrid(frame=basis)
    with pytest.raises(TypeError):
        apr.Frequency(frame=apr.ICRS())
    with pytest.raises(TypeError):
        apr.Correlation(basis=apr.Galactic())
    with pytest.raises(ValueError):
        apr.Frequency(observer="TOPO", frame=apr.LSRK())
    with pytest.raises(ValueError):
        apr.Correlation(basis=basis, labels=("RR", "LL"))
    with pytest.raises(ValueError):
        apr.Stokes(labels=("XX",))
    with pytest.raises(ValueError):
        apr.Correlation(basis=ap.ValueVar(kind="polarization_basis", allowed=("unknown",)))


def test_copied_axis_is_an_independent_dimension_symbol():
    @ap.dataset
    class Plane:
        row = ap.Axis()
        column = copy(row)
        data = ap.Array((row, column), source="pixels")

    ds = xr.Dataset(
        {"pixels": (("y", "x"), np.zeros((2, 3)))},
        coords={"x": [1, 2, 3], "y": [4, 5]},
    )
    view = Plane.match(ds).bind()
    assert view.dims == {"row": "y", "column": "x"}
    assert (view["row"].name, view["column"].name) == ("y", "x")


def test_categorical_system_uses_effective_string_kinds():
    @ap.dataset
    class Feeds:
        feed = replace(apr.Receptor(source="p"), kinds="", dtype=ap.DTypeVar("T", kinds="U"))

    schema = ap.Schema.from_json(Feeds.to_json())

    def check(labels):
        ds = xr.Dataset(coords={"p": ("d", labels, {"basis": "linear"})})
        return schema.match(ds).check_coordinates()

    assert check(["X", "Y"]).resolution == "unique"
    assert check(["R", "L"]).validation == "invalid"


def test_compatibility_accounts_for_membership_and_parameterized_frames():
    general = apr.frequency_cube(frame=apr.CelestialFrame())
    concrete = apr.frequency_cube(frame=apr.FK5(equinox="J2000"))
    assert concrete.feeds(general).status == "guaranteed"
    assert general.feeds(concrete).status == "unknown"
    assert concrete.feeds(apr.frequency_cube(frame="ICRS")).status == "disjoint"
    assert ap.Schema(Products.roles).feeds(Products).status == "unknown"
    assert Products.feeds(Products).status == "guaranteed"


def test_auxiliary_components_on_grid_dimensions_reuse_the_domain():
    @ap.dataset
    class Image:
        frame = apr.ICRS()
        sky = apr.CelestialGrid(frame=frame)
        data = ap.Array((sky,), source="image")
        pointing = apr.Direction((sky.y, sky.x), frame=frame)

    attrs = {"frame": "ICRS", "units": "deg"}
    ds = xr.Dataset(
        {"image": (("j", "i"), np.ones((2, 3)))},
        coords={k: (("j", "i"), da.zeros((2, 3)), attrs) for k in ("ra", "dec")},
        attrs={"frame": "ICRS"},
    )
    assert Image.match(ds).bind()["pointing"]["ra"].dims == ("j", "i")
    ds["dec"] = (("j", "other"), da.zeros((2, 3)), attrs)
    assert Image.match(ds).validation == "invalid"


def test_polarization_checks_follow_projection_and_use_observed_basis():
    @ap.dataset
    class Jones:
        basis = apr.PolarizationBasis()
        out = apr.Receptor(source="out", basis=basis)
        inp = apr.Receptor(source="inp", basis=basis)
        products = apr.Correlation(source="products", basis=basis)
        matrix = apr.JonesMatrix(output=out, input_=inp, source="J")

    ds = xr.Dataset(
        {"J": (("i", "j"), np.eye(2, dtype=complex))},
        coords={
            "out": ("i", ["X", "Y"], {"basis": "linear"}),
            "inp": ("j", ["X", "Y"], {"basis": "linear"}),
            "products": ("p", ["XX", "XY", "YY"], {"basis": "linear"}),
        },
    )
    schema = ap.Schema.from_json(Jones.to_json())
    assert schema.match(ds).check_coordinates().bind().symbols["basis"] == "linear"
    ds.products.attrs["basis"] = "circular"
    assert schema.match(ds).validation == "invalid"
    ds["products"] = ("p", ["RR", "RL", "LL"], {"basis": "linear"})
    assert schema.match(ds).project("matrix").check_coordinates().validation == "invalid"


def test_mixed_feeds_and_stokes():
    @ap.dataset
    class Mixed:
        products = apr.Correlation(basis=(apr.Linear(), apr.Circular()), source="p")
        stokes = apr.Stokes(source="s")

    attrs = {"basis_left": "linear", "basis_right": "circular"}
    ds = xr.Dataset(coords={"p": ("c", ["XR", "XL", "YR", "YL"], attrs), "s": ("q", ["I", "Q"])})
    assert Mixed.match(ds).check_coordinates().validation == "valid"
    ds["s"] = ("q", ["I", "X"])
    assert Mixed.match(ds).check_coordinates().validation == "invalid"


@pytest.mark.parametrize(
    "key,value",
    [
        ("dims", ["sky.y", "nonsense"]),
        ("members", ["absent"]),
        ("properties", [["frame", "missing"]]),
        ("unknown", "object"),
        ("components", []),
    ],
)
def test_corrupted_systems_cannot_drop_grid_relationships(key, value):
    doc = json.loads(Products.to_json())
    doc["systems"][0][key] = value
    with pytest.raises((ValueError, TypeError)):
        ap.Schema.from_json(json.dumps(doc))
