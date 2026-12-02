"""RouteOptimizer builds a real metro route (not the old hardcoded template) when it can."""

import pytest

from src.routing.optimizer import RouteOptimizer
from src.services import mapping, wmata

VIENNA_AREA = (38.8777, -77.2719)
RESTON_TC_AREA = (38.9585, -77.3578)


def _patch_geocode(monkeypatch, table):
    async def geocode(address):
        return table.get(address)

    monkeypatch.setattr(mapping.mapping_client, "geocode", geocode)


def _patch_wmata(monkeypatch, rail_time=None):
    async def s2s(a, b):
        if rail_time is None:
            raise RuntimeError("wmata down")
        return {"StationToStationInfos": [{"RailTime": rail_time, "RailFare": {"PeakTime": 4.45}}]}

    monkeypatch.setattr(wmata.wmata_client, "get_station_to_station_info", s2s)


@pytest.mark.asyncio
async def test_metro_route_is_computed_for_the_actual_trip(monkeypatch):
    _patch_geocode(monkeypatch, {"home": VIENNA_AREA, "work": RESTON_TC_AREA})
    _patch_wmata(monkeypatch, rail_time=38)
    r = await RouteOptimizer()._get_route_details("metro", "home", "work")
    assert r["is_template"] is False and r["rail_time_source"] == "wmata"
    assert r["metro_plan"] == {
        "board_station": "Vienna/Fairfax-GMU",
        "alight_station": "Reston Town Center",
        "lines": ["OR", "SV"],
        "transfer_station": "East Falls Church",
    }
    metro = [s for s in r["segments"] if s["mode"] == "metro"]
    assert [s["line_code"] for s in metro] == ["OR", "SV"]
    assert (metro[0]["from_station"], metro[0]["to_station"]) == (
        "Vienna/Fairfax-GMU",
        "East Falls Church",
    )
    assert (metro[1]["from_station"], metro[1]["to_station"]) == (
        "East Falls Church",
        "Reston Town Center",
    )
    assert r["transfer_station"] == "East Falls Church" and r["cost_usd"] == 4.45
    assert sum(s["duration_minutes"] for s in metro) == 38
    assert all(s["duration_minutes"] > 0 for s in metro)
    assert "Pentagon City" not in str(r)


@pytest.mark.asyncio
async def test_falls_back_to_estimate_when_wmata_is_down(monkeypatch):
    _patch_geocode(monkeypatch, {"home": VIENNA_AREA, "work": RESTON_TC_AREA})
    _patch_wmata(monkeypatch, rail_time=None)
    r = await RouteOptimizer()._get_route_details("metro", "home", "work")
    assert r["is_template"] is False and r["rail_time_source"] == "estimate" and r["cost_estimated"]
    assert r["duration_minutes"] > 0


@pytest.mark.asyncio
async def test_bike_metro_uses_bike_access(monkeypatch):
    _patch_geocode(monkeypatch, {"home": VIENNA_AREA, "work": RESTON_TC_AREA})
    _patch_wmata(monkeypatch)
    r = await RouteOptimizer()._get_route_details("bike_metro", "home", "work")
    assert r["segments"][0]["mode"] == "bike"
    assert r["weather_dependent"] and r["mode"] == "hybrid"


@pytest.mark.asyncio
@pytest.mark.parametrize("table", [{}, {"home": VIENNA_AREA}])
async def test_template_fallback_is_flagged_when_geocoding_fails(monkeypatch, table):
    _patch_geocode(monkeypatch, table)
    r = await RouteOptimizer()._get_route_details("metro", "home", "work")
    assert r["is_template"] is True


@pytest.mark.asyncio
async def test_geocoder_exception_falls_back(monkeypatch):
    async def boom(address):
        raise RuntimeError("no api key")

    monkeypatch.setattr(mapping.mapping_client, "geocode", boom)
    r = await RouteOptimizer()._get_route_details("metro", "home", "work")
    assert r["is_template"] is True
