"""calculate_complete_route takes its line plan from the validated WMATA network, not a heuristic."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.station_finder import StationFinder


def _station(code, name, lines, lat=38.9, lon=-77.2):
    return {"code": code, "name": name, "line_codes": lines, "lat": lat, "lon": lon}


def _finder(dest_stations):
    wmata = MagicMock()
    wmata.get_station_to_station_info = AsyncMock(
        return_value={
            "StationToStationInfos": [
                {
                    "RailTime": 40,
                    "CompositeMiles": 15.0,
                    "RailFare": {"PeakTime": 6.0, "OffPeakTime": 3.0},
                }
            ]
        }
    )
    f = StationFinder(wmata_client=wmata, mapping_client=MagicMock())
    f.find_nearby_stations = AsyncMock(return_value=dest_stations)
    f.calculate_station_access = AsyncMock(
        return_value={"recommended_time": 8, "recommended": "walk"}
    )
    return f


@pytest.mark.asyncio
async def test_orange_to_silver_names_valid_transfer():
    dest = _station("N03", "Reston Town Center", ["SV"])
    origin = _station("K08", "Vienna/Fairfax-GMU", ["OR"])
    origin["access"] = {"recommended_time": 12}
    routes = await _finder([dest]).calculate_complete_route((0, 0), (1, 1), [origin])
    r = routes[0]["route"]
    assert r["lines"][0] == "OR" and r["lines"][-1] == "SV"
    assert r["requires_transfer"] is True
    assert r["transfer_station"] in {
        "East Falls Church",
        "Rosslyn",
        "Metro Center",
        "L'Enfant Plaza",
    }


@pytest.mark.asyncio
async def test_direct_route_has_no_transfer():
    dest = _station("C05", "Rosslyn", ["BL", "OR", "SV"])
    origin = _station("K08", "Vienna/Fairfax-GMU", ["OR"])
    origin["access"] = {"recommended_time": 12}
    routes = await _finder([dest]).calculate_complete_route((0, 0), (1, 1), [origin])
    r = routes[0]["route"]
    assert (
        r["lines"] == ["OR"] and r["transfer_station"] is None and r["requires_transfer"] is False
    )


@pytest.mark.asyncio
async def test_unrecognised_station_falls_back_to_heuristic():
    dest = _station("Z99", "Narnia Central", ["SV"])
    origin = _station("K08", "Vienna/Fairfax-GMU", ["OR"])
    origin["access"] = {"recommended_time": 12}
    routes = await _finder([dest]).calculate_complete_route((0, 0), (1, 1), [origin])
    r = routes[0]["route"]
    assert r["lines"] == [] and r["primary_line"] == "OR" and r["requires_transfer"] is True
