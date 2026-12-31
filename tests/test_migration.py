"""The project rename only changes format identifiers, never user-defined names."""

import json

import pytest

from arraypact import Array, ConversionPlan, Dim, Refs, Schema, UnitVar, dataset
from examples.conversion import Calibrated
from examples.portable import load, mixed_block


@dataset
class UnitOnly:
    U = UnitVar("U")
    n = Dim()
    data = Array((n,), source="xrroles/measurement", units=U)


@pytest.mark.parametrize(
    ("spec", "version"),
    [(Schema(load("jones").roles), 1), (UnitOnly, 2), (load("noise"), 3), (Calibrated, 4)],
)
def test_legacy_schema_version(spec, version):
    doc = json.loads(spec.to_json())
    assert doc["format"] == f"arraypact/v{version}"
    doc["format"] = f"xrroles/v{version}"
    restored = Schema.from_json(json.dumps(doc))
    assert restored == spec
    assert restored.to_json() == spec.to_json()


def test_predicates_without_systems_keep_v5():
    refined = UnitOnly.refine(Refs(UnitOnly).n.size >= 1)
    assert json.loads(refined.to_json())["format"] == "arraypact/v5"
    assert Schema.from_json(refined.to_json()) == refined


def test_legacy_plan_replay_and_revalidation():
    ds = mixed_block()
    plan = Calibrated.plan(ds, dtypes={"T": "complex128"}, units={"U": "V"})
    doc = json.loads(plan.to_json())
    assert doc["format"] == "arraypact/plan/v1"
    doc["format"] = "xrroles/plan/v1"
    doc["schema"]["format"] = "xrroles/v4"
    restored = ConversionPlan.from_json(json.dumps(doc), ds)
    assert restored == plan
    assert restored.to_json() == plan.to_json()
    doc["variables"][0]["factor"] = 42.0
    with pytest.raises(ValueError, match="differs"):
        ConversionPlan.from_json(json.dumps(doc), ds)


@pytest.mark.parametrize(
    "tag", ["xrroles/v5", "xrroles/v6", "xrroles/plan/v1", "xrroles/v7", "arraypact/v8", "other/v4"]
)
def test_unknown_formats_still_fail(tag):
    doc = json.loads(Calibrated.to_json())
    doc["format"] = tag
    with pytest.raises(ValueError, match="unsupported"):
        Schema.from_json(json.dumps(doc))
