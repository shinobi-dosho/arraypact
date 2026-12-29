"""Reusable scientific declarations and selected radio astronomy profiles for ArrayPact."""

from .profiles import (
    GainSolutions,
    QuartiCalBlock,
    Visibility,
    visibility_contract,
    visibility_group,
)
from .types import (
    Baseline,
    FlagsOf,
    Frequency,
    GainArray,
    JonesMatrix,
    Polarization,
    Time,
    UncertaintiesOf,
    Velocity,
    VisibilityArray,
    WeightsOf,
    frequency_hz,
    same_channel_centres,
    velocity_mps,
)

__all__ = (
    "Baseline",
    "FlagsOf",
    "Frequency",
    "GainArray",
    "GainSolutions",
    "JonesMatrix",
    "Polarization",
    "QuartiCalBlock",
    "Time",
    "UncertaintiesOf",
    "Velocity",
    "Visibility",
    "VisibilityArray",
    "WeightsOf",
    "frequency_hz",
    "same_channel_centres",
    "velocity_mps",
    "visibility_contract",
    "visibility_group",
)
