"""Candidate-local sets of possible values. Unknown evidence lives on the match."""

from dataclasses import dataclass
from math import lcm
from numbers import Integral
from typing import Protocol, Self


class Domain[T](Protocol):
    """All values are non-null. None means no single answer."""

    def intersect(self, other: Self) -> Self: ...
    def __contains__(self, value: T) -> bool: ...
    @property
    def is_empty(self) -> bool: ...
    def singleton(self) -> T | None: ...


@dataclass(frozen=True, slots=True)
class Choices[T]:
    """Explicit possibilities within a known universe, e.g. locations on one node."""

    values: frozenset[T]

    def __post_init__(self):
        if not isinstance(self.values, frozenset) or None in self.values:
            raise TypeError("Expected a frozenset of non-null choices")

    def intersect(self, other: Self) -> Self:
        return type(self)(self.values & other.values)

    def __contains__(self, value: T) -> bool:
        return value in self.values

    @property
    def is_empty(self) -> bool:
        return not self.values

    def singleton(self) -> T | None:
        return next(iter(self.values)) if len(self.values) == 1 else None


@dataclass(frozen=True, slots=True)
class Sizes:
    """Nonnegative multiples within inclusive bounds. None is an unbounded upper end."""

    lo: int = 0
    hi: int | None = None
    multiple: int = 1

    def __post_init__(self):
        lo, hi, k = self.lo, self.hi, self.multiple
        if type(lo) is not int or type(k) is not int or (hi is not None and type(hi) is not int):
            raise TypeError("Expected integer bounds and a positive integer multiple")
        if k < 1:
            raise ValueError("Expected a positive multiple")
        lo = (max(0, lo) + k - 1) // k * k
        if hi is not None:
            hi = hi // k * k
            if hi < lo:
                lo, hi, k = 1, 0, 1  # One representation for every empty result.
            elif hi == lo:
                k = 1  # The singleton itself represents all remaining information.
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "multiple", k)

    def intersect(self, other: Self) -> Self:
        upper = min((v for v in (self.hi, other.hi) if v is not None), default=None)
        return type(self)(max(self.lo, other.lo), upper, lcm(self.multiple, other.multiple))

    def __contains__(self, value: int) -> bool:
        if isinstance(value, bool) or not isinstance(value, Integral):
            return False
        n = int(value)
        return self.lo <= n and (self.hi is None or n <= self.hi) and n % self.multiple == 0

    @property
    def is_empty(self) -> bool:
        return self.hi is not None and self.hi < self.lo

    def singleton(self) -> int | None:
        return self.lo if self.lo == self.hi else None
