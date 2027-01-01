"""Compare shuffled noise rows to a cube's channels by identifier."""

import arraypact_radio as apr
import numpy as np
import pandas as pd
import pyarrow as pa
import xarray as xr

import arraypact as ap


@ap.dataset
class Cube:
    channel = ap.Axis(kinds="i", source="channel_id")
    frequency = apr.Frequency(source="frequency", frame=apr.SpectralFrame()).on(channel)
    y = ap.Dim()
    x = ap.Dim()
    pixels = ap.Array((channel, y, x), "f", source="image")


@ap.table
class ChannelNoise:
    channel = ap.Column(kinds="i", source="id", key=True)
    frequency = apr.Frequency(source="centre", frame=apr.SpectralFrame(), order=None)
    rms = ap.Column(kinds="f", source="rms")


contracts = ap.bundle(cube=Cube, noise=ChannelNoise)
refs = ap.Refs(contracts)
contracts = contracts.refine(
    ap.Keyed(refs.cube.frequency, refs.noise.frequency, by=(refs.cube.channel, refs.noise.channel))
)


def main():
    cube = xr.Dataset(
        {"image": (("chan", "y", "x"), np.zeros((3, 2, 2)))},
        coords={
            "channel_id": ("chan", [101, 102, 103]),
            "frequency": ("chan", [20e6, 21e6, 22e6], {"units": "Hz", "observer": "LSRK"}),
        },
    )
    columns = {"id": [103, 101, 102], "centre": [22.0, 20.0, 21.0], "rms": [0.3, 0.1, 0.2]}
    metadata = {"units": "MHz", "observer": "LSRK"}
    pandas_table = pd.DataFrame(columns, index=["c", "a", "b"])
    pandas_table.attrs["columns"] = {"centre": metadata}
    arrow_schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("centre", pa.float64(), metadata=metadata),
            pa.field("rms", pa.float64()),
        ]
    )
    arrow_table = pa.Table.from_batches(
        [
            pa.RecordBatch.from_pydict(
                {name: values[:1] for name, values in columns.items()}, schema=arrow_schema
            ),
            pa.RecordBatch.from_pydict(
                {name: values[1:] for name, values in columns.items()}, schema=arrow_schema
            ),
        ]
    )

    restored = ap.Bundle.from_json(contracts.to_json())
    for table in (pandas_table, arrow_table):
        report = restored.match(cube=cube, noise=table)
        print("Pending:", ", ".join(report.pending_coordinates))
        view = report.check_coordinates().bind()
        rms = view.noise["rms"]
        values = rms.to_list() if isinstance(rms, pd.Series) else rms.to_pylist()
        assert values == [0.3, 0.1, 0.2]
        print(type(rms).__name__, "in table order", values)


if __name__ == "__main__":
    main()
