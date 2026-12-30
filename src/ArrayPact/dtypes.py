"""Schema-scoped dtype variables and projections on NumPy dtype metadata."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

Part = Literal["self", "real"]


def real_dtype(dtype: np.dtype) -> np.dtype:
    """The real component keeps its precision and byte order. No input values are read."""
    if dtype.kind not in ("c", "f"):
        raise ValueError(f"real component requires a floating or complex parent, got {dtype}")
    try:
        return np.empty(0, dtype=dtype).real.dtype
    except TypeError as exc:
        # Extension dtypes can advertise a floating kind without a NumPy representation.
        raise ValueError(f"unsupported real component dtype {dtype}") from exc


def _check(name, kinds):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("invalid dtype symbol")
    if not isinstance(kinds, str) or any(k not in "biufcmMOSUVT" for k in kinds):
        raise ValueError("expected NumPy dtype kind codes")


@dataclass(frozen=True, eq=False, slots=True)
class DTypeVar:
    """An identity-bearing symbol, scoped to one schema match."""

    name: str
    kinds: str = ""

    def __post_init__(self):
        _check(self.name, self.kinds)

    @property
    def real(self) -> "DTypeExpr":
        return DTypeExpr(self)


@dataclass(frozen=True, slots=True)
class DTypeExpr:
    variable: DTypeVar
    part: Part = "real"

    def __post_init__(self):
        if not isinstance(self.variable, DTypeVar):
            raise TypeError("expected a dtype variable")
        DTypeRule(self.variable.name, self.variable.kinds, self.part)


@dataclass(frozen=True, slots=True)
class DTypeRule:
    """A portable reference to a dtype, with a closed set of projections."""

    symbol: str
    kinds: str = ""
    part: Part = "self"

    def __post_init__(self):
        _check(self.symbol, self.kinds)
        if self.part not in ("self", "real"):
            raise ValueError("unsupported dtype projection")
        if self.part == "real" and self.kinds and not set(self.kinds).intersection("fc"):
            raise ValueError("real projection requires a floating or complex dtype")
        object.__setattr__(self, "kinds", "".join(sorted(set(self.kinds))))

    @property
    def binds(self):
        return self.part == "self"

    @property
    def label(self):
        return self.symbol if self.binds else f"{self.symbol}.real"

    def resolve(self, dtype: np.dtype) -> np.dtype:
        if self.kinds and dtype.kind not in self.kinds:
            raise ValueError(f"{self.symbol} expects kind in {self.kinds!r}, got {dtype}")
        return dtype if self.binds else real_dtype(dtype)
