"""Execute the tutorial scripts and check the committed portable artifacts."""

import subprocess
import sys
from pathlib import Path

import pytest

from examples.export import export

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script", "output"),
    [
        ("quickstart", ("channel -> bin", "other_bin")),
        (
            "tutorial_refinement",
            ("((28,), (32,))", "Count requirement guaranteed", "Selected frequency freq_b"),
        ),
        (
            "tutorial_bundle",
            ("Common frame ICRS", "Native units ['MHz', 'Hz']", "ordered coordinates differ"),
        ),
        ("tutorial_related", ("RMS axes ('row',)", "factor 1000.0")),
        ("tutorial_conversion", ("complex128", "mV", "0.001")),
        ("tutorial_velocity", ("Pending coordinates", "29979.2458", "strictly")),
        (
            "tutorial_tables",
            ("noise.channel", "Series in table order", "ChunkedArray in table order"),
        ),
    ],
)
def test_tutorial(script, output):
    result = subprocess.run(
        [sys.executable, "-I", "-W", "error", str(ROOT / "examples" / f"{script}.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    assert all(expected in result.stdout for expected in output), result.stdout


def test_committed_artifacts_match_exports(tmp_path):
    export(tmp_path)
    exported = {path.name: path.read_bytes() for path in tmp_path.glob("*.json")}
    committed = {path.name: path.read_bytes() for path in (ROOT / "schemas").glob("*.json")}
    assert len(exported) == 9
    assert exported == committed
