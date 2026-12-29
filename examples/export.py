"""Generate neutral, versioned schema documents from Python declarations."""

from pathlib import Path

from arraypact_radio import QuartiCalBlock, visibility_group

from .array_of import Measurements
from .conversion import Calibrated, Coordinates
from .portable import mixed_block
from .science import ExplicitJones, SpectralWindow
from .uncertainties import portable_noise


def export(output: Path) -> None:
    """Write the eight schemas and the conversion plan to a directory."""
    output.mkdir(exist_ok=True)
    for name, schema in (
        ("visibility", visibility_group(observer="TOPO")),
        ("gains", QuartiCalBlock),
        ("jones", ExplicitJones),
        ("spectral_window", SpectralWindow),
        ("noise", portable_noise()),
        ("measurements", Measurements),
        ("calibrated", Calibrated),
        ("coordinates", Coordinates),
    ):
        (output / f"{name}.json").write_text(schema.to_json(), encoding="utf-8")
    plan = Calibrated.plan(mixed_block(), dtypes={"T": "complex128"}, units={"U": "V"})
    (output / "convert.plan.json").write_text(plan.to_json(), encoding="utf-8")


if __name__ == "__main__":
    export(Path(__file__).resolve().parents[1] / "schemas")
