"""Inputs that name a station use WMATA's coordinates; everything else goes to the geocoder,
with the address URL-encoded."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.line_network import get_network
from src.services.mapping import MappingClient

NET = get_network()


@pytest.mark.parametrize(
    "text,station",
    [
        ("Vienna/Fairfax-GMU Metro Station, Vienna, VA", "Vienna/Fairfax-GMU"),
        ("Vienna Metro Station", "Vienna/Fairfax-GMU"),
        ("Rosslyn Metro", "Rosslyn"),
        ("Reston Town Center Metro Station, Reston, VA", "Reston Town Center"),
        ("Metro Center station", "Metro Center"),
        ("rosslyn STATION", "Rosslyn"),
    ],
)
def test_explicit_station_names_use_snapshot_coordinates(text, station):
    assert NET.station_coords(text) == NET._pos[station]


@pytest.mark.parametrize(
    "text",
    [
        "Vienna, VA",  # the town, not the station
        "Reston Town Center, Reston, VA",  # the district; no 'metro/station' word
        "123 Example St, Vienna, VA",
        "Metro Station",  # says station but not which
        "Narnia Metro Station",
        "",
        None,
        5,
    ],
)
def test_other_inputs_are_left_to_the_geocoder(text):
    assert NET.station_coords(text) is None


def _client():
    c = MappingClient(api_key="k", provider="mapbox")
    c.client = MagicMock()
    return c


@pytest.mark.asyncio
async def test_geocode_skips_the_network_for_stations():
    c = _client()
    c.client.get = AsyncMock(side_effect=AssertionError("should not call the API"))
    coords = await c.geocode("Vienna/Fairfax-GMU Metro Station, Vienna, VA")
    assert coords == NET._pos["Vienna/Fairfax-GMU"]


@pytest.mark.asyncio
async def test_mapbox_address_is_url_encoded():
    c = _client()
    resp = MagicMock()
    resp.json.return_value = {"features": [{"center": [-77.2, 38.9]}]}
    resp.raise_for_status = MagicMock()
    c.client.get = AsyncMock(return_value=resp)
    await c.geocode("Dulles/Rt 28 & Sully; Chantilly, VA")
    url = c.client.get.await_args.args[0]
    assert url.endswith("/mapbox.places/Dulles%2FRt%2028%20%26%20Sully%3B%20Chantilly%2C%20VA.json")
