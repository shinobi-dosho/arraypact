"""Contracts cross the package boundary as data."""

import json

import pytest
from arraypact_radio import QuartiCalBlock, Visibility, visibility_group

from ArrayPact import DimRef, PackRef, Schema, SizeRef, Var
from examples.portable import load, main
from examples.science import ExplicitJones, SpectralWindow, visibilities


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("visibility", visibility_group(observer="TOPO")),
        ("gains", QuartiCalBlock),
        ("jones", ExplicitJones),
        ("spectral_window", SpectralWindow),
    ],
)
def test_exported_matches_python(name, spec):
    restored = load(name)
    assert restored == spec and hash(restored) == hash(spec)
    assert restored.to_json() == spec.to_json()
    assert "arraypact_radio" not in restored.to_json()


def test_shared_references_are_reconstructed():
    restored = Schema.from_json(Visibility.to_json())
    locations = {s.role: s for s in restored.roles}
    assert locations["frequency"].dims[0] is locations["signal"].dims[2]
    assert locations["flag"].dims[2] is locations["signal"].dims[2]
    proof = load("visibility").match(visibilities()).check_coordinates()
    assert proof.bind()["signal"].name == "VISIBILITY"


def test_size_and_pack_references():
    n, batch = SizeRef("n"), PackRef("batch")
    spec = Schema((Var("J", (batch, DimRef("a", size=n), DimRef("b", size=n)), "c", ("J", "M")),))
    copy = Schema.from_json(spec.to_json())
    assert copy == spec
    a, b = copy.roles[0].dims[-2:]
    assert a is not b and a.size is b.size


def test_reject_unknown_kinds_keys_and_dimensions():
    for patch in (
        {"kind": "callback"},
        {"dims": ["unknown"]},
        {"source": {"import": "path"}},
        {"checks": {"unsupported": True}},
    ):
        doc = json.loads(QuartiCalBlock.to_json())
        doc["roles"][0].update(patch)
        with pytest.raises(ValueError):
            Schema.from_json(json.dumps(doc))
    with pytest.raises(ValueError, match="duplicate"):
        Schema.from_json('{"x":1,"x":2}')


def test_portable_demo():
    main()
