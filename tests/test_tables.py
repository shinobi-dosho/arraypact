"""Native table contracts and row-identifier alignment with an xarray cube."""

import json
from collections import Counter

import arraypact_radio as apr
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr

import arraypact as ap
from arraypact._tables import TableView

IDS = (2**63 + 1, 2**63 + 2, 2**63 + 3)


@ap.dataset
class Cube:
    channel = ap.Axis(kinds="uUO", source="channel_id")
    frequency = apr.Frequency(source="nu", frame=apr.SpectralFrame()).on(channel)
    y = ap.Dim()
    x = ap.Dim()
    pixels = ap.Array((channel, y, x), "f", source="pixels")


@ap.table
class Noise:
    precision = ap.DTypeVar("precision", "f")
    voltage = ap.UnitVar("voltage", base="V", prefixes=("m", ""))
    product = ap.Key("product", ("noise",))
    channel = ap.Column(kinds="iuU", source=("channel", "channel_id"), key=True)
    frequency = apr.Frequency(source="centre", frame=apr.SpectralFrame(), order=None)
    rms = ap.Column(
        source=ap.FromAttr(("noise_field",)),
        dtype=precision,
        units=voltage,
        attrs=(ap.Key("method", ("MAD",)),),
    )


pair = ap.bundle(cube=Cube, noise=Noise)
refs = ap.Refs(pair)
keyed = pair.refine(
    ap.Keyed(refs.cube.frequency, refs.noise.frequency, by=(refs.cube.channel, refs.noise.channel))
)


def table_input(backend, ids, *, id_type="uint", centres=(3.0, 1.0, 2.0), frame="LSRK"):
    md = {"units": "MHz"}
    if frame is not None:
        md["observer"] = frame
    noise_md = {"units": "mV", "method": "MAD"}
    attrs = {"product": "noise", "noise_field": "observed_rms"}
    rms = [0.3, 0.1, 0.2][: len(ids)]
    if backend == "pandas":
        types = {"uint": "UInt64", "int": "Int64", "str": "string"}
        df = pd.DataFrame(
            {
                "channel_id": pd.array(ids, dtype=types[id_type]),
                "centre": pd.array(centres, dtype="Float64"),
                "observed_rms": pd.array(rms, dtype="Float32"),
                "ignored": [[1]] * len(ids),
            },
            index=[31, 9, 31][: len(ids)],
        )
        df.attrs.update(attrs, columns={"centre": md, "observed_rms": noise_md})
        return df

    types = {"uint": pa.uint64(), "int": pa.int64(), "str": pa.large_string()}
    schema = pa.schema(
        [
            pa.field("channel_id", types[id_type]),
            pa.field("centre", pa.float64(), metadata={**md, b"opaque": b"\xff"}),
            pa.field("observed_rms", pa.float32(), metadata=noise_md),
            pa.field("ignored", pa.list_(pa.int64())),
        ],
        metadata={**attrs, b"opaque": b"\xff"},
    )
    return pa.Table.from_arrays(
        [
            pa.chunked_array([ids[:1], ids[1:]], type=types[id_type]),
            pa.chunked_array([centres[:2], centres[2:]], type=pa.float64()),
            pa.chunked_array([rms[:1], rms[1:]], type=pa.float32()),
            [[1]] * len(ids),
        ],
        schema=schema,
    )


def cube_input(ids=IDS, *, calls=None):
    ids = np.asarray(ids, dtype=np.uint64 if isinstance(ids[0], int) else object)
    frequency = np.asarray([1e6, 2e6, 3e6])
    values = np.zeros((3, 2, 4))
    if calls is not None:

        @dask.delayed
        def read(name, vector):
            if name == "pixels":
                raise AssertionError("pixel payload was read")
            calls.append(name)
            return vector

        ids = da.from_delayed(read("id", ids), shape=ids.shape, dtype=ids.dtype)
        frequency = da.from_delayed(read("frequency", frequency), shape=(3,), dtype=float)
        values = da.from_delayed(read("pixels", values), shape=(3, 2, 4), dtype=float)
    return xr.Dataset(
        {"pixels": (("chn", "y", "x"), values)},
        coords={
            "channel_id": ("chn", ids),
            "nu": ("chn", frequency, {"units": "Hz", "observer": "LSRK"}),
        },
    )


def native_list(column):
    return column.to_list() if isinstance(column, pd.Series) else column.to_pylist()


@pytest.mark.parametrize("backend", ["pandas", "arrow"])
def test_table_uses_logical_types_metadata_aliases_and_native_columns(backend):
    data = table_input(backend, [IDS[2], IDS[0], IDS[1]])
    schema = Noise.refine(ap.Eq(ap.Refs(Noise).row.size, 3)).with_sources(
        channel="channel_id",
        frequency="centre",
    )
    document = schema.to_json()
    assert "arraypact_radio" not in document
    restored = ap.Schema.from_json(document)
    assert restored == schema
    assert restored.to_json() == document
    assert restored.model == "table"
    assert restored.row_key == "channel"
    report = restored.match(data)
    assert report.pending_coordinates == ("channel", "frequency")
    with pytest.raises(ValueError, match="unchecked"):
        report.bind()
    view = report.check_coordinates().bind()
    assert view.sources["channel"] == ("columns", "channel_id")
    assert view.sources["rms.method"] == ("columns", "observed_rms", "attrs", "method")
    assert view["rms.method"] == "MAD"
    assert view["product"] == "noise"
    assert view.dtypes["precision"] == np.dtype("float32")
    assert view.units["rms"].spelling == "mV"
    assert view.sizes == {"row": 3}
    assert view.dims == {"row": "row"}
    assert native_list(view["channel"]) == [IDS[2], IDS[0], IDS[1]]
    if backend == "pandas":
        pd.testing.assert_series_equal(view["rms"], data["observed_rms"])
        assert view["channel"].index.tolist() == [31, 9, 31]
    else:
        assert isinstance(view["rms"], pa.ChunkedArray)
        assert view["rms"].num_chunks == 2
        assert view["rms"].equals(data["observed_rms"])

    unsupported = Noise.with_sources(rms="ignored").match(data)
    assert unsupported.validation == "invalid"
    assert "unsupported" in unsupported.explain()
    if backend == "pandas":
        missing = data.drop(columns="channel_id").rename_axis("channel_id")
        duplicate = pd.concat([data, data[["channel_id"]]], axis=1)
    else:
        missing = data.drop_columns(["channel_id"])
        duplicate = data.append_column("channel_id", data["channel_id"])
    assert "channel_id" in Noise.match(missing).explain()
    assert "duplicate table column labels" in Noise.match(duplicate).explain()


def test_pandas_report_keeps_the_selected_columns_when_source_is_replaced():
    data = table_input("pandas", list(IDS))
    report = Noise.match(data)
    data["channel_id"] = pd.array([4, 4, 4], dtype="UInt64")
    data["observed_rms"] = pd.array([4.0, 5.0, 6.0], dtype="Float32")
    checked = report.check_coordinates()
    assert native_list(checked.bind()["channel"]) == list(IDS)
    assert native_list(checked.bind()["rms"]) == pytest.approx([0.3, 0.1, 0.2])


@ap.table
class KeyOnly:
    identifier = ap.Column(source="id", key=True)


@pytest.mark.parametrize("backend", ["pandas", "arrow"])
@pytest.mark.parametrize(
    "values, pdtype, atype, error",
    [
        ([], "UInt64", pa.uint64(), None),
        ([2**53, 2**53 + 1], "Int64", pa.int64(), None),
        ([2**64 - 2, 2**64 - 1], "UInt64", pa.uint64(), None),
        (["id", "id\0", ""], "string", pa.string(), None),
        ([2**63 + 1, None, 2**63 + 2], "UInt64", pa.uint64(), "non-null"),
        (["row", None], "string", pa.large_string(), "non-null"),
        (["row", "row"], "string", pa.string(), "duplicate identifier"),
        ([2**63 + 1, 2**63 + 1], "UInt64", pa.uint64(), "duplicate identifier"),
        ([True, False], "boolean", pa.bool_(), "integer or text"),
        ([1.0, 2.0], "Float64", pa.float64(), "integer or text"),
    ],
)
def test_row_key_checks_are_exact_and_survive_json(backend, values, pdtype, atype, error):
    if backend == "pandas":
        node = pd.DataFrame({"id": pd.array(values, dtype=pdtype)})
    else:
        node = pa.table({"id": pa.chunked_array([values[:1], values[1:]], type=atype)})
    schema = ap.Schema.from_json(KeyOnly.to_json())
    report = schema.match(node)
    checked = report.check_coordinates()
    if error:
        assert checked.validation == "invalid"
        assert error in checked.explain()
    else:
        assert report.validation == "incomplete"
        assert native_list(checked.bind()["identifier"]) == values


@pytest.mark.parametrize("backend", ["pandas", "arrow"])
def test_project_preserves_hidden_key_check(backend):
    data = table_input(backend, [IDS[0], IDS[0], IDS[2]])
    report = ap.Schema.from_json(Noise.to_json()).match(data).project("rms")
    assert "channel" in report.pending_coordinates
    assert report.check_coordinates().validation == "invalid"


@pytest.mark.parametrize("backend", ["pandas", "arrow"])
@pytest.mark.parametrize("id_type", ["uint", "str"])
def test_keyed_bundle_checks_once_and_preserves_native_row_order(backend, id_type, monkeypatch):
    ids = IDS if id_type == "uint" else ("A", "B", "C")
    order = [ids[2], ids[0], ids[1]]
    cube_calls, table_calls = [], []
    cube = cube_input(ids, calls=cube_calls)
    noise = table_input(backend, order, id_type=id_type)

    get_column = TableView.__getitem__

    def read_column(view, name):
        table_calls.append(name)
        return get_column(view, name)

    monkeypatch.setattr(TableView, "__getitem__", read_column)
    document = keyed.to_json()
    loaded = ap.Bundle.from_json(document)
    assert loaded.to_json() == document
    report = loaded.match(cube=cube, noise=noise)
    assert not cube_calls and not table_calls
    assert set(report.pending_coordinates) == {
        "cube.channel",
        "cube.frequency",
        "noise.channel",
        "noise.frequency",
    }
    with pytest.raises(ValueError, match="unchecked"):
        report.bind()
    checked = report.check_coordinates()
    assert Counter(cube_calls) == {"id": 1, "frequency": 1}
    assert Counter(table_calls) == {"channel_id": 1, "centre": 1}
    assert checked.check_coordinates() is checked
    assert checked.validation == "valid"
    view = checked.bind()
    assert native_list(view.noise["channel"]) == order
    assert native_list(view.noise["rms"]) == pytest.approx([0.3, 0.1, 0.2])
    assert view.cube["pixels"].data is cube["pixels"].data
    assert (
        pair.share(frequency=(refs.cube.frequency, refs.noise.frequency))
        .match(
            cube=cube,
            noise=noise,
        )
        .check_coordinates()
        .validation
        == "invalid"
    )


@pytest.mark.parametrize("backend", ["pandas", "arrow"])
@pytest.mark.parametrize(
    "problem, error, deferred",
    [
        ("cube duplicate", "duplicate identifier", True),
        ("noise duplicate", "duplicate identifier", True),
        ("different keys", "identifier coverage differs", True),
        ("shifted centre", "keyed coordinates differ", True),
        ("frame conflict", "conflicting coordinate properties", False),
        ("frame missing", "observer", False),
        ("domain length", "different domains", False),
    ],
)
def test_keyed_bundle_rejects_unproved_associations(backend, problem, error, deferred):
    cube_ids = (IDS[0], IDS[0], IDS[2]) if problem == "cube duplicate" else IDS
    ids = [IDS[2], IDS[0], IDS[1]]
    centres = [3.0, 1.0, 2.0]
    if problem == "noise duplicate":
        ids[-1] = IDS[0]
    if problem == "different keys":
        ids[-1] = IDS[2] + 1
    if problem == "shifted centre":
        centres[-1] = np.nextafter(2.0, np.inf)
    if problem == "domain length":
        ids.pop()
        centres.pop()
    frame = {"frame conflict": "BARY", "frame missing": None}.get(problem, "LSRK")
    report = keyed.match(
        cube=cube_input(cube_ids), noise=table_input(backend, ids, centres=centres, frame=frame)
    )
    assert report.validation == ("incomplete" if deferred else "invalid")
    checked = report.check_coordinates()
    assert checked.validation == "invalid"
    assert error in checked.explain()
    with pytest.raises(ValueError, match=error):
        checked.bind()


def test_keyed_has_no_radio_dependency_and_accepts_plain_columns():
    @ap.table
    class Measurements:
        identifier = ap.Column(source="id")
        sample = ap.Column(kinds="u", source="value")

    pair = ap.bundle(a=Measurements, b=Measurements)
    r = ap.Refs(pair)
    joined = pair.refine(ap.Keyed(r.a.sample, r.b.sample, by=(r.a.identifier, r.b.identifier)))
    data = [2**53, 2**53 + 1, 2**53 + 2]
    df = pd.DataFrame(
        {
            "id": pd.array(["c", "a", "b"], dtype="string"),
            "value": pd.array([data[2], data[0], data[1]], dtype="UInt64"),
        }
    )
    arrow = pa.table({"id": ["a", "b", "c"], "value": pa.array(data, type=pa.uint64())})
    assert joined.match(a=df, b=arrow).check_coordinates().validation == "valid"
    wrong = arrow.set_column(1, "value", pa.array([data[1], data[1], data[2]], type=pa.uint64()))
    assert joined.match(a=df, b=wrong).check_coordinates().validation == "invalid"


def test_models_and_key_preflight_use_the_actual_physical_domains():
    @ap.table
    class Plain:
        identifier = ap.Column(source="id")

    @ap.table
    class SameAxis:
        identifier = ap.Axis(source="id")

    @ap.table
    class CheckedAxis:
        identifier = ap.Axis(source="id", values=ap.Values(unique=True))

    @ap.dataset
    class Dataset:
        row = ap.Dim()
        identifier = ap.Array((row,), source="id")

    assert Plain.feeds(SameAxis).status == SameAxis.feeds(Plain).status == "guaranteed"
    assert Plain.feeds(CheckedAxis).status == "unknown"
    assert CheckedAxis.feeds(Plain).status == "guaranteed"
    assert Plain.feeds(KeyOnly).status == KeyOnly.feeds(Plain).status == "unknown"
    assert KeyOnly.feeds(ap.Schema.from_json(KeyOnly.to_json())).status == "guaranteed"
    assert Dataset.feeds(Plain).status == Plain.feeds(Dataset).status == "disjoint"
    assert "xarray Dataset or DataTree" in Dataset.match(pd.DataFrame({"id": [1]})).explain()
    ds = xr.Dataset({"id": ("row", [1])})
    assert "pandas.DataFrame or pyarrow.Table" in Plain.match(ds).explain()
    with pytest.raises(ValueError, match="conversion plans require a dataset schema"):
        Plain.plan(pd.DataFrame({"id": [1]}))

    df = pd.DataFrame({"id": pd.Series(["A", "B"], dtype=object)})
    assert Plain.match(df).validation == "invalid"
    assert KeyOnly.match(df).check_coordinates().validation == "valid"
    mixed = pd.DataFrame({"id": pd.Series([1, "1"], dtype=object)})
    checked = KeyOnly.match(mixed).check_coordinates()
    assert checked.validation == "invalid"
    assert "mixed integer and text" in checked.explain()
    with pytest.raises(ValueError, match="only one key"):

        @ap.table
        class Compound:
            a = ap.Column(key=True)
            b = ap.Column(key=True)


def test_codec_rejects_wrong_model_dimension_keys_and_foreign_paths():
    doc = json.loads(Noise.to_json())
    doc["row_key"] = "frequency"
    with pytest.raises(ValueError, match="declared column"):
        ap.Schema.from_json(json.dumps(doc))
    doc["row_key"] = "channel"
    doc["dimensions"]["row"] = {"pack": True}
    with pytest.raises(ValueError, match="implicit row"):
        ap.Schema.from_json(json.dumps(doc))
    doc = json.loads(Noise.to_json())
    doc["format"] = "arraypact/v7"
    with pytest.raises(ValueError, match="optional"):
        ap.Schema.from_json(json.dumps(doc))

    with pytest.raises(ValueError, match="coordinate axis"):
        pair.refine(
            ap.Keyed(
                refs.cube.frequency,
                refs.noise.frequency,
                by=(refs.cube.channel, refs.noise.frequency),
            )
        )
    with pytest.raises(ValueError, match="local axis"):
        pair.refine(
            ap.Keyed(
                refs.cube.frequency, refs.noise.frequency, by=(refs.cube.pixels, refs.noise.channel)
            )
        )
    foreign = ap.Refs(ap.bundle(cube=Cube, noise=Noise))
    with pytest.raises(TypeError, match="one bundle"):
        ap.Keyed(
            refs.cube.frequency, refs.noise.frequency, by=(foreign.cube.channel, refs.noise.channel)
        )
    doc = json.loads(keyed.to_json())
    doc["groups"][0]["by"][1] = ["cube", "channel"]
    with pytest.raises(ValueError, match="distinct local role"):
        ap.Bundle.from_json(json.dumps(doc))
    doc["format"] = "arraypact/bundle/v1"
    with pytest.raises(ValueError, match="optional"):
        ap.Bundle.from_json(json.dumps(doc))
