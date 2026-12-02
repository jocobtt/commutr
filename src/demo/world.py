"""Swap the external clients for offline stand-ins (see ``src.demo``)."""

import logging
import math
from dataclasses import dataclass

from src.demo import fixtures
from src.services.mapping import TravelMode, mapping_client
from src.services.weather import weather_client
from src.services.wmata import wmata_client

logger = logging.getLogger(__name__)


@dataclass
class DemoState:
    """What the demo world looks like right now. Mutated by ``POST /api/v1/demo/scenario``."""

    weather: str = "clear"
    alerts: bool = False


state = DemoState()


def _miles(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in miles."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + (
        math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 3958.8 * 2 * math.asin(math.sqrt(h))


async def _geocode(address: str) -> tuple[float, float] | None:
    from src.services.line_network import get_network

    station = get_network().station_coords(address)
    if station:
        return station
    text = (address or "").lower()
    for name, coords in fixtures.LANDMARKS.items():
        if name in text:
            return coords
    return None


async def _get_directions(origin, destination, mode=TravelMode.WALKING, departure_time=None):
    a = origin if isinstance(origin, tuple) else await _geocode(origin)
    b = destination if isinstance(destination, tuple) else await _geocode(destination)
    if a is None or b is None:
        raise ValueError("demo mode: unknown place (use a Metro station or a known landmark)")

    key = mode.value if isinstance(mode, TravelMode) else str(mode)
    key = key if key in fixtures.SPEED_MPH else "driving"
    miles = _miles(a, b) * fixtures.DETOUR[key]
    minutes = miles / fixtures.SPEED_MPH[key] * 60
    return {
        "distance_miles": miles,
        "duration_minutes": minutes,
        # Rush-hour factor so driving shows a realistic gap between free-flow and in-traffic time.
        "duration_in_traffic_minutes": minutes * 1.35 if key == "driving" else None,
        "start_address": None,
        "end_address": None,
        "steps": [],
        "polyline": None,
        "alternatives": [],
        "traffic": None,
        "walking_speed_adjusted": False,
        "demo_estimate": True,
    }


async def _current_weather(lat: float, lon: float) -> dict:
    w = fixtures.WEATHER[state.weather]
    return {k: v for k, v in w.items() if k != "precip"} | {
        "precipitation_probability": w["precip"]
    }


async def _forecast(lat: float, lon: float, hours: int = 3) -> dict:
    precip = fixtures.WEATHER[state.weather]["precip"]
    return {"periods": [{"precipitation_probability": precip} for _ in range(max(1, hours))]}


def _stations_between(code_a: str, code_b: str) -> list[str]:
    """Stations on a shared line between two stations, ordered along the way.

    A stand-in for WMATA's jPath: the bundled snapshot has positions and line membership but not
    track order, so this projects each station on the line onto the segment A-B. Good enough for
    a demo (the lines are close to straight between nearby stations); production uses jPath.
    """
    from src.services.line_network import get_network

    net = get_network()
    by_code = {code: name for name, codes in net._codes.items() for code, _ in codes}
    a, b = by_code.get(code_a), by_code.get(code_b)
    shared = (net.lines_at(a) & net.lines_at(b)) if a and b else set()
    if not shared:
        return []
    (ax, ay), (bx, by) = net._pos[a], net._pos[b]
    vx, vy = bx - ax, by - ay
    length2 = (vx * vx + vy * vy) or 1e-12
    found = []
    for name in net.stations_serving(*shared):
        x, y = net._pos[name]
        t = ((x - ax) * vx + (y - ay) * vy) / length2
        off = math.hypot(x - (ax + t * vx), y - (ay + t * vy))
        if -1e-9 <= t <= 1 + 1e-9 and off < 0.02:  # about 1.4 miles off the straight line
            found.append((t, name))
    return [name for _, name in sorted(found)]


async def _wmata_request(endpoint: str, params: dict | None = None) -> dict:
    if endpoint.endswith("/Incidents"):
        return {"Incidents": [fixtures.ORANGE_LINE_DELAY] if state.alerts else []}
    if "StationToStation" in endpoint:
        # No fare/time table offline: the route builder falls back to its own estimate.
        return {"StationToStationInfos": []}
    if endpoint.endswith("/jPath"):
        p = params or {}
        names = _stations_between(p.get("FromStationCode", ""), p.get("ToStationCode", ""))
        return {"Path": [{"StationName": n} for n in names]}
    return {}


def install() -> None:
    """Replace the external clients' network calls. Idempotent; safe to call at startup."""
    mapping_client.geocode = _geocode
    mapping_client.get_directions = _get_directions
    weather_client.get_current_weather = _current_weather
    weather_client.get_forecast = _forecast
    wmata_client._request = _wmata_request
    logger.warning("DEMO MODE: WMATA, weather and Mapbox are simulated; no network calls are made")
