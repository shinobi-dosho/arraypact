"""Prefix declarations compile to portable, exact unit spellings."""

import arraypact_radio as apr
import pytest
import xarray as xr

import arraypact as ap


def signal_schema(unit):
    @ap.dataset
    class Signal:
        data = ap.Array((), "f", source="signal", units=unit)

    return Signal


def test_prefixes_are_exact_and_case_sensitive():
    schema = signal_schema(ap.UnitVar("U", base="V", prefixes=("u", "m", "", "k", "M")))
    assert schema == signal_schema(ap.UnitVar("U", allowed=("uV", "mV", "V", "kV", "MV")))
    ds = xr.Dataset({"signal": ((), 1.0, {"units": "MV"})})
    out = schema.plan(ds, units={"U": "mV"}).apply(ds)
    assert out.signal.item() == 1e9
    assert ds.signal.item() == 1.0
    for spelling in ("µV", "W/A", "V**2"):
        ds.signal.attrs["units"] = spelling
        assert schema.match(ds).validation == "invalid"


def test_base_defaults_to_unprefixed_and_can_be_excluded():
    assert signal_schema(ap.UnitVar("U", base="V")) == signal_schema(
        ap.UnitVar("U", allowed=("V",))
    )
    scaled = signal_schema(ap.UnitVar("U", base="V", prefixes=("m", "k")))
    assert scaled == signal_schema(ap.UnitVar("U", allowed=("mV", "kV")))
    assert scaled.match(xr.Dataset({"signal": ((), 1.0, {"units": "V"})})).validation == "invalid"


def test_explicit_spellings_still_allow_aliases_without_expanding_them():
    schema = signal_schema(ap.UnitVar("U", allowed=("V", "W/A")))
    ds = xr.Dataset({"signal": ((), 1.0, {"units": "W/A"})})
    assert schema.match(ds).bind().units["data"].spelling == "W/A"
    ds.signal.attrs["units"] = "mV"
    assert schema.match(ds).validation == "invalid"


def test_powered_roles_do_not_expand_an_explicit_list():
    @ap.dataset
    class Signal:
        U = ap.UnitVar("U", allowed=("mV", "V", "V**2"))
        signal = ap.Array((), source="s", units=U)
        variance = ap.Array((), source="v", units=U**2)

    ds = xr.Dataset({"s": ((), 1.0, {"units": "mV"}), "v": ((), 1.0, {"units": "mV**2"})})
    assert "outside the vocabulary" in Signal.match(ds).explain()


def test_parenthesized_base_keeps_one_group_for_a_power():
    @ap.dataset
    class Speed:
        U = ap.UnitVar("U", base="(m/s)")
        speed = ap.Array((), source="s", units=U)
        variance = ap.Array((), source="v", units=U**2)

    ds = xr.Dataset({"s": ((), 1.0, {"units": "(m/s)"}), "v": ((), 1.0, {"units": "(m/s)**2"})})
    assert Speed.match(ds).validation == "valid"


def test_radio_coordinates_keep_their_supported_scales():
    with pytest.raises(ValueError, match="select units"):
        apr.Frequency(units=ap.UnitVar("F", base="Hz", prefixes=("m", "")))
    with pytest.raises(ValueError, match="select units"):
        apr.Velocity(units=ap.UnitVar("S", base="Hz"))


def test_powers_follow_roles_including_auxiliary_coordinates_and_round_trip():
    @ap.dataset
    class Speeds:
        U = ap.UnitVar("U", base="m/s", prefixes=("", "k"))
        channel = ap.Dim()
        variance = ap.Axis(units=U**2, source="variance").on(channel)
        speed = ap.Array((channel,), "f", source="speed", units=U)
        weight = ap.Array((channel,), "f", source="weight", units=U**-2)

    schema = ap.Schema.from_json(Speeds.to_json())
    ds = xr.Dataset(
        {
            "speed": ("x", [1.0], {"units": "km/s"}),
            "weight": ("x", [1.0], {"units": "(km/s)**-2"}),
        },
        coords={"variance": ("x", [1.0], {"units": "(km/s)**2"})},
    )
    out = schema.plan(ds, units={"U": "m/s"}).apply(ds)
    assert schema.match(out).bind().units["variance"].spelling == "(m/s)**2"
    assert out.speed.item() == 1000
    assert out.variance.item() == 1e6
    assert out.weight.item() == 1e-6


@pytest.mark.parametrize(
    "options",
    [
        {"prefixes": ("m",)},
        {"base": ""},
        {"base": "V", "allowed": ("V",)},
        {"base": "V", "prefixes": ()},
        {"base": "V", "prefixes": "mk"},
        {"base": "V", "prefixes": ("m", 1)},
        {"base": "m", "prefixes": ("", "gra")},
    ],
)
def test_invalid_prefix_declarations(options):
    with pytest.raises(ValueError):
        ap.UnitVar("U", **options)
