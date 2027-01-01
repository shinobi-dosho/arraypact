"""Metadata and deferred vector access for already-open tables."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa


ROW = "row"
COLUMN_KINDS = "biufcMmU"
KEY_KINDS = "iuUO"


@dataclass(frozen=True)
class _Column:
    table: "TableView" = field(repr=False)
    name: str
    dtype: np.dtype | None
    attrs: Mapping
    error: str | None = None
    dims = (ROW,)

    def to_numpy(self):
        native = self.table[self.name]
        if self.dtype.kind in "Mm":
            return native.to_numpy() if self.table._arrow else native.to_numpy(dtype=self.dtype)
        if not self.table._arrow and isinstance(native.dtype, np.dtype):
            return native.to_numpy(copy=False)
        values = native.to_pylist() if self.table._arrow else native.to_list()
        if not self.table._arrow:
            from pandas import NA

            values = [None if value is NA else value for value in values]
        # Preserve missing values and large integers without a float intermediate.
        # Use Python strings so identifiers retain even trailing NUL characters.
        if self.dtype.kind == "U" or (
            self.dtype.kind in "biu" and any(value is None for value in values)
        ):
            return np.asarray(values, dtype=object)
        return np.asarray(values, dtype=self.dtype)


class TableView:
    """The metadata interface used by the role matcher, plus native column access."""

    def __init__(self, node: "pd.DataFrame | pa.Table", *, arrow: bool):
        self._arrow = arrow
        self.variables = {}
        if arrow:
            self._node = node
            self.attrs = self._arrow_attrs(node.schema.metadata)
            self.sizes = {ROW: node.num_rows}
            labels = node.schema.names
            if len(set(labels)) != len(labels):
                raise ValueError("duplicate table column labels")
            for field in node.schema:
                self.variables[field.name] = _Column(
                    self, field.name, _arrow_dtype(field.type), self._arrow_attrs(field.metadata)
                )
        else:
            from pandas import DataFrame

            if not node.columns.is_unique:
                raise ValueError("duplicate table column labels")
            # Keep the column map without running pandas' deep copy of attrs.
            self._node = DataFrame(node, copy=False)
            self.attrs = dict(node.attrs)
            self.sizes = {ROW: len(node.index)}
            column_attrs = self.attrs.get("columns", {})
            for name, dtype in self._node.dtypes.items():
                if isinstance(name, str):
                    attrs = column_attrs.get(name, {}) if isinstance(column_attrs, Mapping) else {}
                    self.variables[name] = _Column(
                        self,
                        name,
                        _pandas_dtype(dtype),
                        dict(attrs) if isinstance(attrs, Mapping) else {},
                        None if isinstance(attrs, Mapping) else "expected column metadata",
                    )

    @staticmethod
    def _arrow_attrs(metadata):
        attrs = {}
        for key, value in (metadata or {}).items():
            try:
                attrs[key.decode("utf-8")] = value.decode("utf-8")
            except UnicodeDecodeError:
                # Opaque metadata makes no scalar UTF-8 claim.
                continue
        return attrs

    def __getitem__(self, name):
        return self._node[name]


def _pandas_dtype(dtype):
    import pandas as pd

    if isinstance(dtype, pd.StringDtype):
        return np.dtype("U")
    if isinstance(dtype, pd.ArrowDtype):
        return _arrow_dtype(dtype.pyarrow_dtype)
    if isinstance(
        dtype,
        (
            pd.BooleanDtype,
            pd.Int8Dtype,
            pd.Int16Dtype,
            pd.Int32Dtype,
            pd.Int64Dtype,
            pd.UInt8Dtype,
            pd.UInt16Dtype,
            pd.UInt32Dtype,
            pd.UInt64Dtype,
            pd.Float32Dtype,
            pd.Float64Dtype,
        ),
    ):
        return dtype.numpy_dtype
    if isinstance(dtype, np.dtype) and dtype.kind in COLUMN_KINDS + "O":
        return dtype
    return None


def _arrow_dtype(dtype):
    import pyarrow.types as pat

    if pat.is_string(dtype) or pat.is_large_string(dtype) or pat.is_string_view(dtype):
        return np.dtype("U")
    if pat.is_boolean(dtype) or pat.is_integer(dtype) or pat.is_floating(dtype):
        return np.dtype(dtype.to_pandas_dtype())
    if pat.is_timestamp(dtype) and dtype.tz is None:
        return np.dtype(f"datetime64[{dtype.unit}]")
    if pat.is_duration(dtype):
        return np.dtype(f"timedelta64[{dtype.unit}]")
    return None


def table_view(node):
    import pandas as pd

    if isinstance(node, pd.DataFrame):
        return TableView(node, arrow=False)
    try:
        import pyarrow as pa
    except ImportError:
        pass
    else:
        if isinstance(node, pa.Table):
            return TableView(node, arrow=True)
    raise TypeError("expected a pandas.DataFrame or pyarrow.Table for a table schema")
