"""Metadata relations between roles in one xarray node."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from .dtypes import real_dtype

DTypeRelation = Literal["same", "real"]


def check_dtype_mode(mode: DTypeRelation | None):
    if mode not in (None, "same", "real"):
        raise ValueError("dtype must be None, 'same' or 'real'")


@dataclass(frozen=True, slots=True)
class ArrayLink:
    """A compiled reference to a schema role, independent of its xarray selector."""

    parent: str
    dtype: DTypeRelation | None = None

    def __post_init__(self):
        if not isinstance(self.parent, str) or not self.parent:
            raise ValueError("expected a nonempty parent role")
        check_dtype_mode(self.dtype)

    def check_dtype(self, parent, child) -> str | None:
        """An optional predicate on the selected dtypes. No array values are accessed."""
        if self.dtype is None:
            return None
        expected = parent
        if self.dtype == "real":
            try:
                expected = real_dtype(parent)
            except ValueError as exc:
                return str(exc)
        if child != expected:
            return f"expected {expected} for dtype={self.dtype!r} on {parent}, got {child}"
        return None


def family_roots(parents: Mapping[str, str]) -> dict[str, str]:
    """Index the members of each linked family, rejecting circular definitions."""
    roots = {}
    for role in parents:
        path = set()
        current = role
        while current in parents and current not in roots:
            if current in path:
                raise ValueError(f"cycle in array relationships at {current!r}")
            path.add(current)
            current = parents[current]
        root = roots.get(current, current)
        roots[root] = root
        for member in path:
            roots[member] = root
    return roots
