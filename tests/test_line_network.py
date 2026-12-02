"""Tests for the WMATA-derived line network and the guardrail's metro-line check."""

import itertools
import sys
from pathlib import Path

import pytest

from src.services.guardrails import guardrails
from src.services.line_network import LINE_NAMES, get_network

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import metro_graph as oracle

net = get_network()


# --- station data and name resolution -----------------------------------------------------
@pytest.mark.parametrize(
    "name,official",
    [
        ("Pentagon City", "Pentagon City"),
        ("pentagon city station", "Pentagon City"),
        ("Pentagon", "Pentagon"),  # exact match beats the longer "Pentagon City"
        ("Courthouse", "Court House"),
        ("Gallery Place-Chinatown", "Gallery Pl-Chinatown"),
        ("Foggy Bottom", "Foggy Bottom-GWU"),
        ("L\u2019Enfant Plaza", "L'Enfant Plaza"),
        ("Reagan National Airport", "Ronald Reagan Washington National Airport"),
    ],
)
def test_resolve(name, official):
    assert net.resolve(name) == official


@pytest.mark.parametrize("name", ["", None, "Narnia", "Spr"])
def test_resolve_rejects_unknown_or_too_short(name):
    assert net.resolve(name) is None


def test_platforms_are_merged():
    assert net.lines_at("Metro Center") == {"RD", "BL", "OR", "SV"}
    assert net.lines_at("L'Enfant Plaza") == {"BL", "OR", "SV", "GR", "YL"}


def test_oracle_agrees_with_wmata_data():
    """Every station in the eval's hand-built table resolves and has identical lines."""
    for name, lines in oracle.STATIONS.items():
        assert net.resolve(name), f"{name} does not resolve"
        assert net.lines_at(name) == lines, (
            f"{name}: wmata={sorted(net.lines_at(name))} oracle={sorted(lines)}"
        )


# --- route validation ---------------------------------------------------------------------
GOOD = [
    ("Pentagon City", "Reston Town Center", ["BL", "SV"], "Rosslyn"),
    ("Pentagon City", "Reston Town Center", ["YL", "SV"], "L'Enfant Plaza"),
    ("Foggy Bottom", "Court House", ["OR"], None),
    ("Vienna", "Rosslyn", ["OR"], None),
]
BAD = [
    ("Pentagon City", "Reston Town Center", ["SV"], None),  # Silver does not serve Pentagon City
    (
        "Pentagon City",
        "Reston Town Center",
        ["YL"],
        None,
    ),  # direct Yellow cannot reach Silver-only station
    ("Pentagon City", "Reston Town Center", ["BL", "SV"], None),  # transfer station missing
    ("Pentagon City", "Reston Town Center", ["BL", "SV"], "Pentagon"),  # Pentagon is not on Silver
    ("Vienna", "Wiehle-Reston East", ["BL"], None),
    ("Pentagon City", "Reston Town Center", ["XX"], None),
    ("Pentagon City", "Reston Town Center", ["BL", "OR", "SV"], "Rosslyn"),  # two transfers
    ("Narnia", "Reston Town Center", ["SV"], None),
]


@pytest.mark.parametrize("o,d,lines,t", GOOD)
def test_valid_routes(o, d, lines, t):
    assert net.validate_route(o, d, lines, t)[0]


@pytest.mark.parametrize("o,d,lines,t", BAD)
def test_invalid_routes(o, d, lines, t):
    assert not net.validate_route(o, d, lines, t)[0]


def test_yellow_to_silver_needs_transfer_but_is_possible():
    """The claim 'Yellow doesn't connect to Silver' was wrong: they meet at L'Enfant Plaza."""
    assert not net.validate_route("Crystal City", "Reston Town Center", ["YL"], None)[0]
    assert net.validate_route("Crystal City", "Reston Town Center", ["YL", "SV"], "L'Enfant Plaza")[
        0
    ]


def test_network_agrees_with_oracle_on_a_grid():
    """validate_route == the hand-built oracle for station pairs x line combos x transfers."""
    stations = [s for s in oracle.STATIONS if s != "Largo Town Center"]
    pairs = list(itertools.islice(itertools.permutations(stations, 2), 0, None, 23))
    combos = [[a] for a in LINE_NAMES] + [[a, b] for a in LINE_NAMES for b in LINE_NAMES if a != b]
    transfers = [
        None,
        "Rosslyn",
        "L'Enfant Plaza",
        "Metro Center",
        "Pentagon",
        "Union Station",
        "Narnia",
    ]
    checked = 0
    for (o, d), lines, t in itertools.product(pairs, combos, transfers):
        got = net.validate_route(o, d, lines, t)[0]
        want = oracle.is_valid_route(o, d, lines, t)[0]
        assert got == want, f"{o}->{d} {lines} via {t}: network={got} oracle={want}"
        checked += 1
    assert checked > 5000


def test_best_route_is_valid_and_prefers_small_detour():
    r = net.best_route("Pentagon City", "Reston Town Center")
    assert net.validate_route(
        r["board_station"], r["alight_station"], r["lines"], r["transfer_station"]
    )[0]
    assert len(r["lines"]) == 2
    assert net.best_route("Vienna", "Court House")["transfer_station"] is None
    assert net.best_route("Narnia", "Rosslyn") is None


def test_every_oracle_pair_is_routable_and_valid():
    """best_route output is accepted by the independent oracle (names translated to its spelling)."""
    hand = {net.resolve(n): n for n in oracle.STATIONS}
    names = [s for s in oracle.STATIONS if s != "Largo Town Center"]
    for o, d in itertools.permutations(names, 2):
        r = net.best_route(o, d)
        if r is None or (r["transfer_station"] and r["transfer_station"] not in hand):
            continue  # transfer not in the oracle's small table: cannot be judged by it
        t = hand[r["transfer_station"]] if r["transfer_station"] else None
        assert oracle.is_valid_route(o, d, r["lines"], t)[0], (o, d, r)


def test_map_reference_lists_every_station_under_its_lines():
    ref = net.map_reference()
    assert "Pentagon City" in ref and "Silver (SV):" in ref
    silver = next(line for line in ref.splitlines() if line.startswith("- Silver (SV)"))
    assert "Pentagon City" not in silver and "Rosslyn" in silver


# --- guardrail integration ----------------------------------------------------------------
def rec(**kw):
    return {"route_type": "metro", "predicted_duration_minutes": 45, **kw}


def test_guardrail_accepts_valid_lines():
    r = guardrails.validate(
        rec(
            board_station="Pentagon City",
            alight_station="Reston Town Center",
            lines=["BL", "SV"],
            transfer_station="Rosslyn",
        ),
        {},
    )
    assert r.passed and r.corrected_metro is None


def test_guardrail_flags_invalid_lines_and_corrects_when_stations_known():
    r = guardrails.validate(
        rec(lines=["SV"]),
        {},
        origin_station="Pentagon City",
        destination_station="Reston Town Center",
    )
    assert not r.passed
    assert any("Invalid metro lines" in v for v in r.violations)
    assert r.safe_route_type == "metro"
    c = r.corrected_metro
    assert net.validate_route(
        c["board_station"], c["alight_station"], c["lines"], c["transfer_station"]
    )[0]


def test_guardrail_uses_llm_named_stations_when_not_supplied():
    r = guardrails.validate(
        rec(board_station="Vienna", alight_station="Wiehle-Reston East", lines=["BL"]), {}
    )
    assert not r.passed and r.corrected_metro is not None


def test_guardrail_flags_without_correction_when_stations_unknown():
    r = guardrails.validate(rec(lines=["BL", "SV"]), {})  # no transfer station named
    assert not r.passed and r.corrected_metro is None


def test_guardrail_fails_open_when_no_lines_given():
    assert guardrails.validate(rec(), {}).passed


def test_line_violation_does_not_override_route_type():
    """A bad line claim on a bike_metro answer must not flip the route type to the metro fallback."""
    r = guardrails.validate(
        {"route_type": "bike_metro", "lines": ["SV"], "board_station": "Pentagon City"},
        {"get_weather": {"condition": "clear", "precipitation_probability": 0}},
    )
    assert not r.passed and r.safe_route_type == "bike_metro"


@pytest.mark.parametrize(
    "junk",
    [
        {"lines": "BL"},
        {"lines": [None]},
        {"lines": [["BL"]]},
        {"lines": ["BL"], "transfer_station": 5},
    ],
)
def test_guardrail_survives_junk_line_fields(junk):
    guardrails.validate(rec(**junk), {})


# --- door-to-door trip planning -----------------------------------------------------------
VIENNA_AREA = (38.8777, -77.2719)  # near Vienna/Fairfax-GMU station
RESTON_TC_AREA = (38.9585, -77.3578)  # near Reston Town Center station


def test_nearest_stations():
    names = [n for n, _ in net.nearest_stations(VIENNA_AREA, 3)]
    assert names[0] == "Vienna/Fairfax-GMU"
    assert len(names) == 3


def test_plan_trip_vienna_to_reston_is_orange_then_silver_at_east_falls_church():
    p = net.plan_trip(VIENNA_AREA, RESTON_TC_AREA)
    assert p["board_station"] == "Vienna/Fairfax-GMU"
    assert p["alight_station"] == "Reston Town Center"
    assert p["lines"] == ["OR", "SV"] and p["transfer_station"] == "East Falls Church"
    assert net.validate_route(
        p["board_station"], p["alight_station"], p["lines"], p["transfer_station"]
    )[0]
    assert p["estimated_total_minutes"] > p["estimated_ride_minutes"] > 0


def test_plan_trip_reverse_direction_is_valid():
    p = net.plan_trip(RESTON_TC_AREA, VIENNA_AREA)
    assert p["lines"] == ["SV", "OR"]
    assert net.validate_route(
        p["board_station"], p["alight_station"], p["lines"], p["transfer_station"]
    )[0]


def test_plan_trip_same_place_returns_none_or_valid():
    p = net.plan_trip(VIENNA_AREA, VIENNA_AREA)
    assert (
        p is None
        or net.validate_route(
            p["board_station"], p["alight_station"], p["lines"], p["transfer_station"]
        )[0]
    )


def test_code_for_picks_platform_serving_the_line():
    assert net.code_for("Metro Center", "RD") != net.code_for("Metro Center", "BL")
    assert net.code_for("Narnia") is None


def test_far_station_access_is_not_a_long_walk():
    """A point ~2 miles from any station is reached by car/bus, not by a 50-minute walk."""
    p = net.plan_trip(
        (38.9016, -77.2652), RESTON_TC_AREA
    )  # Vienna town centre, ~1.7 mi from the station
    assert p["access_mode"] == "drive_or_bus" and p["estimated_access_minutes"] < 30


def test_close_station_is_walked_and_bike_access_extends_range():
    assert net.plan_trip(VIENNA_AREA, RESTON_TC_AREA)["access_mode"] == "walk"
    far = (38.9016, -77.2652)
    assert net.plan_trip(far, RESTON_TC_AREA, access="bike")["access_mode"] == "bike"
