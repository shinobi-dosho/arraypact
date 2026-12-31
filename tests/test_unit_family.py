"""Unit families expand to explicit spellings for closed unit tables."""

import pytest

import arraypact as ap


def test_default_power_preserves_prefix_order_and_requires_explicit_base():
    assert ap.unit_family("V", prefixes=("u", "m", "", "k")) == ("uV", "mV", "V", "kV")
    assert ap.unit_family("Hz", prefixes=("M", "G")) == ("MHz", "GHz")


def test_each_power_applies_to_every_prefix():
    assert ap.unit_family("V", prefixes=("m", ""), powers=(1, 2, -2)) == (
        "mV",
        "V",
        "mV**2",
        "V**2",
        "mV**-2",
        "V**-2",
    )
    assert ap.unit_family("m/s", powers=(2,)) == ("(m/s)**2",)


@pytest.mark.parametrize("options", [{"prefixes": ()}, {"powers": ()}])
def test_empty_family_cannot_silently_open_the_vocabulary(options):
    with pytest.raises(ValueError, match="nonempty"):
        ap.unit_family("V", **options)


@pytest.mark.parametrize("power", [0, True, 1.5, 100, -100])
def test_family_rejects_invalid_unit_powers(power):
    with pytest.raises(ValueError, match="unit power"):
        ap.unit_family("V", powers=(power,))


def test_family_rejects_missing_base_and_accidental_string_prefixes():
    with pytest.raises(ValueError, match="base"):
        ap.unit_family("", prefixes=("m",))
    with pytest.raises(ValueError, match="prefixes"):
        ap.unit_family("V", prefixes="mk")
