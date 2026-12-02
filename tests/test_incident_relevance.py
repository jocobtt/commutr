"""Incident relevance: an alert only matters if it touches the stations the trip uses."""

import pytest

from src.services.incident_relevance import (
    NOT_ON_ROUTE,
    ON_ROUTE,
    UNKNOWN,
    classify,
    mentioned_stations,
    parse_spans,
    trip_stations,
)
from src.services.line_network import get_network

NET = get_network()

PLAN = {
    "board_station": "Vienna/Fairfax-GMU",
    "alight_station": "Reston Town Center",
    "lines": ["OR", "SV"],
    "transfer_station": "East Falls Church",
}

# Stretches as WMATA's path endpoint would return them (order along the line)
PATHS = {
    ("Vienna/Fairfax-GMU", "East Falls Church", "OR"): [
        "Vienna/Fairfax-GMU",
        "Dunn Loring-Merrifield",
        "West Falls Church",
        "East Falls Church",
    ],
    ("East Falls Church", "Reston Town Center", "SV"): [
        "East Falls Church",
        "McLean",
        "Tysons",
        "Greensboro",
        "Spring Hill",
        "Wiehle-Reston East",
        "Reston Town Center",
    ],
    ("McPherson Square", "Smithsonian", "SV"): [
        "McPherson Square",
        "Metro Center",
        "Federal Triangle",
        "Smithsonian",
    ],
    ("Tysons", "Wiehle-Reston East", "SV"): [
        "Tysons",
        "Greensboro",
        "Spring Hill",
        "Wiehle-Reston East",
    ],
}


async def path_fn(a, b, line):
    try:
        return PATHS[(a, b, line)]
    except KeyError:
        raise ValueError("no path") from None


@pytest.fixture
async def on_trip():
    return await trip_stations(PLAN, NET, path_fn)


REAL_ALERT = (
    "This weekend, trains are single tracking between McPherson Square and Smithsonian due to "
    "planned work. Silver Line trains operating between Ashburn and Downtown Largo only; use "
    "Orange Line to continue trip."
)


def test_finds_stations_in_text():
    names = [n for _s, _e, n in mentioned_stations("Delays at Metro Center and Rosslyn", NET)]
    assert names == ["Metro Center", "Rosslyn"]


def test_longest_name_wins():
    names = [n for _s, _e, n in mentioned_stations("Closed: Reston Town Center", NET)]
    assert names == ["Reston Town Center"]


def test_parses_real_alert_into_stretch_and_only_stretch():
    spans, only, singles = parse_spans(REAL_ALERT, NET)
    assert spans == [("McPherson Square", "Smithsonian")]
    assert only == [("Ashburn", "Downtown Largo")]
    assert singles == []


@pytest.mark.asyncio
async def test_trip_stations_cover_both_legs(on_trip):
    assert {
        "Vienna/Fairfax-GMU",
        "East Falls Church",
        "Tysons",
        "Reston Town Center",
    } <= on_trip


@pytest.mark.asyncio
async def test_real_downtown_alert_is_not_on_this_trip(on_trip):
    r = await classify(REAL_ALERT, ["SV"], PLAN, on_trip, NET, path_fn)
    assert r.verdict == NOT_ON_ROUTE


@pytest.mark.asyncio
async def test_stretch_overlapping_the_trip_is_on_route(on_trip):
    text = "Delays between Tysons and Wiehle-Reston East due to a disabled train."
    r = await classify(text, ["SV"], PLAN, on_trip, NET, path_fn)
    assert r.verdict == ON_ROUTE


@pytest.mark.asyncio
async def test_single_station_on_trip_is_on_route(on_trip):
    r = await classify("Elevator outage at Spring Hill.", ["SV"], PLAN, on_trip, NET, path_fn)
    assert r.verdict == ON_ROUTE


@pytest.mark.asyncio
async def test_single_station_off_trip_is_not(on_trip):
    r = await classify("Escalator out at Rosslyn.", ["SV"], PLAN, on_trip, NET, path_fn)
    assert r.verdict == NOT_ON_ROUTE


@pytest.mark.asyncio
async def test_other_line_is_not_on_route(on_trip):
    r = await classify("Red Line delays near Fort Totten.", ["RD"], PLAN, on_trip, NET, path_fn)
    assert r.verdict == NOT_ON_ROUTE


@pytest.mark.asyncio
async def test_alert_without_stations_stays_possible(on_trip):
    r = await classify("Trains are running with delays.", ["SV"], PLAN, on_trip, NET, path_fn)
    assert r.verdict == UNKNOWN


@pytest.mark.asyncio
async def test_failed_path_lookup_stays_possible(on_trip):
    text = "Single tracking between Rosslyn and Ballston-MU."
    r = await classify(text, ["OR"], PLAN, on_trip, NET, path_fn)  # not in PATHS -> lookup fails
    assert r.verdict == UNKNOWN


@pytest.mark.asyncio
async def test_only_a_service_pattern_is_not_conclusive(on_trip):
    r = await classify(
        "Trains operating between Ashburn and Downtown Largo only.",
        ["SV"],
        PLAN,
        on_trip,
        NET,
        path_fn,
    )
    assert r.verdict == UNKNOWN
