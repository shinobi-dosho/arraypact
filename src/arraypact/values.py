"""Value checks for a single coordinate, separate from structural matching."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

Order = Literal["increasing", "decreasing", "either"]


@dataclass(frozen=True, slots=True)
class Values:
    """The specified checks are conjunctive. Ordering is strict in either direction."""

    finite: bool = False
    positive: bool = False
    unique: bool = False
    order: Order | None = None
    labels: tuple[str, ...] | None = None

    def __post_init__(self):
        if not all(isinstance(flag, bool) for flag in (self.finite, self.positive, self.unique)):
            raise ValueError("value checks must have boolean flags")
        if self.order not in (None, "increasing", "decreasing", "either"):
            raise ValueError(f"unknown order {self.order!r}")
        if self.labels is not None and (
            not isinstance(self.labels, tuple)
            or not self.labels
            or not all(isinstance(item, str) for item in self.labels)
        ):
            raise ValueError("labels must be a nonempty tuple of strings")

    def errors(self, values: np.ndarray) -> tuple[str, ...]:
        """Inspect one materialized vector. Never broadcast against other arrays."""
        if values.ndim != 1 or values.size == 0:
            return ("expected a nonempty vector",)
        if (self.finite or self.positive) and values.dtype.kind not in "fiu":
            return ("expected a real numeric vector",)
        if values.dtype.kind == "O" and not all(isinstance(v, str) for v in values):
            return ("only strings are supported in object vectors",)
        errors = []
        if self.finite and not np.isfinite(values).all():
            errors.append("expected finite values")
        if self.positive and not (values > 0).all():
            errors.append("expected positive values")
        if self.unique and np.unique(values).size != values.size:
            errors.append("expected unique values")
        if self.order:
            # Comparison avoids overflow when differencing unsigned coordinates.
            left, right = values[:-1], values[1:]
            up = self.order != "decreasing" and (right > left).all()
            down = self.order != "increasing" and (right < left).all()
            if not (up or down):
                direction = "increasing or decreasing" if self.order == "either" else self.order
                rising = self.order == "increasing" or (
                    self.order == "either" and right[0] > left[0]
                )
                bad = np.flatnonzero(~(right > left if rising else right < left))
                i = int(bad[0])
                errors.append(
                    f"expected strictly {direction} order, found {values[i]} then "
                    f"{values[i + 1]} at indices {i}, {i + 1}"
                )
        if self.labels is not None and not np.array_equal(values, self.labels):
            errors.append(f"expected labels in order {self.labels!r}")
        return tuple(errors)
