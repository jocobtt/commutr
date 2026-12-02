"""Demo mode: the real decision pipeline running on offline stand-ins, with no keys or network.

The conftest network guard makes any real HTTP call fail these tests, so a pass also proves the
demo path is fully offline.
"""

import pytest

from src.demo import fixtures
from src.demo import world as demo
from src.routing.optimizer import RouteOptimizer
from src.services.mapping import TravelMode, mapping_client
from src.services.weather import weather_client
from src.services.wmata import wmata_client

PATCHED = [
    (mapping_client, "geocode"),
    (mapping_client, "get_directions"),
    (weather_client, "get_current_weather"),
    (weather_client, "get_forecast"),
    (wmata_client, "_request"),
]


@pytest.fixture
def demo_world():
    """Install the stand-ins for one test, then put the real clients back."""
    demo.install()
    demo.state.weather, demo.state.alerts = "clear", False
    yield demo.state
    for obj, name in PATCHED:
        obj.__dict__.pop(name, None)  # drop the instance override; the class method is back
    demo.state.weather, demo.state.alerts = "clear", False


async def _decide(**kw):
    optimizer = RouteOptimizer(engine="scored")
    return await optimizer.get_optimal_route("Vienna Metro Station", "Reston Town Center", **kw)


async def test_geocodes_stations_and_landmarks_and_rejects_unknown_places(demo_world):
    assert await mapping_client.geocode("Vienna Metro Station") is not None
    assert (
        await mapping_client.geocode("Reston Town Center")
        == fixtures.LANDMARKS["reston town center"]
    )
    assert await mapping_client.geocode("9 Nowhere Lane") is None


async def test_directions_scale_with_distance_and_mode(demo_world):
    a, b = (38.90, -77.04), (38.96, -77.36)

    walk = await mapping_client.get_directions(a, b, TravelMode.WALKING)
    bike = await mapping_client.get_directions(a, b, TravelMode.BICYCLING)
    drive = await mapping_client.get_directions(a, b, TravelMode.DRIVING)

    assert walk["duration_minutes"] > bike["duration_minutes"] > drive["duration_minutes"]
    assert drive["duration_in_traffic_minutes"] > drive["duration_minutes"]
    assert walk["duration_in_traffic_minutes"] is None
    assert bike["demo_estimate"] is True


async def test_unknown_place_in_directions_is_a_clear_error(demo_world):
    with pytest.raises(ValueError, match="demo mode"):
        await mapping_client.get_directions("Nowhere", "Reston Town Center", TravelMode.BICYCLING)


async def test_wmata_incidents_follow_the_alert_switch(demo_world):
    assert (await wmata_client.get_rail_incidents())["Incidents"] == []

    demo_world.alerts = True
    incidents = (await wmata_client.get_rail_incidents())["Incidents"]

    assert [i["IncidentID"] for i in incidents] == ["demo-0001"]
    assert (await wmata_client.check_line_status("OR"))["status"] == "delays"


async def test_path_between_stations_is_ordered_and_on_the_line(demo_world):
    from src.services.line_network import get_network

    net = get_network()
    code_a, code_b = (
        net.code_for("Vienna/Fairfax-GMU", "OR"),
        net.code_for("East Falls Church", "OR"),
    )

    path = [
        p["StationName"]
        for p in (await wmata_client.get_path_between_stations(code_a, code_b))["Path"]
    ]

    assert path[0] == "Vienna/Fairfax-GMU"
    assert path[-1] == "East Falls Church"
    assert "West Falls Church-VT/UVA" in path or "Dunn Loring-Merrifield" in path


@pytest.mark.parametrize("weather", ["rain", "snow", "storm"])
async def test_wet_or_stormy_weather_rules_out_riding(demo_world, weather):
    demo_world.weather = weather

    result = await _decide()

    assert result["method"] == "scored"
    assert result["decision"]["chosen"] != "bike"
    assert "excluded" in result["reasoning"]


async def test_clear_weather_allows_riding(demo_world):
    result = await _decide()

    assert result["method"] == "scored"
    assert {o["mode"] for o in result["decision"]["ranked"]} >= {"bike", "metro"}


async def test_an_alert_on_the_trip_lowers_the_metro_probability(demo_world):
    def p_metro(result):
        return next(o["probability"] for o in result["decision"]["ranked"] if o["mode"] == "metro")

    calm = p_metro(await _decide())
    demo_world.alerts = True
    disrupted = p_metro(await _decide())

    assert disrupted < calm


def test_demo_router_changes_the_simulated_world(demo_world):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.demo import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    assert client.get("/api/v1/demo/scenario").json() == {"weather": "clear", "alerts": False}
    assert client.post("/api/v1/demo/scenario", json={"weather": "rain"}).json() == {
        "weather": "rain",
        "alerts": False,
    }
    assert client.post("/api/v1/demo/scenario", json={"alerts": True}).json() == {
        "weather": "rain",
        "alerts": True,
    }
    assert client.post("/api/v1/demo/scenario", json={"weather": "tornado"}).status_code == 422


def test_status_reports_simulated_services_in_demo_mode(monkeypatch):
    from fastapi.testclient import TestClient

    from src.config import settings
    from src.main import app

    monkeypatch.setattr(settings, "demo_mode", True)

    body = TestClient(app).get("/api/v1/status").json()

    assert body["status"] == "demo"
    assert {body["wmata_status"], body["weather_status"], body["maps_status"]} == {"simulated"}


async def test_demo_mode_rejects_unknown_places_without_calling_the_llm(demo_world, monkeypatch):
    from src.config import settings
    from src.routing.optimizer import UnknownPlaceError

    monkeypatch.setattr(settings, "demo_mode", True)
    optimizer = RouteOptimizer()

    async def no_llm(*args, **kwargs):
        raise AssertionError("demo mode must not reach the LLM")

    monkeypatch.setattr(optimizer, "_agentic_llm_route", no_llm)

    with pytest.raises(UnknownPlaceError, match="9 Nowhere Lane"):
        await optimizer.get_optimal_route("9 Nowhere Lane", "Reston Town Center")


def test_demo_mode_ignores_personal_settings():
    from src.config import DEMO_OVERRIDES, Settings

    personal = dict(
        home_address="1 Private Rd",
        work_address="2 Secret Ave",
        recipient_phone_number="+15550001111",
        twilio_auth_token="token",
        enable_sms_notifications=True,
        use_training_context=True,
        database_url="sqlite+aiosqlite:///./data/commutr.db",
    )

    demo_settings = Settings(demo_mode=True, **personal)
    assert {name: getattr(demo_settings, name) for name in DEMO_OVERRIDES} == DEMO_OVERRIDES

    live_settings = Settings(demo_mode=False, **personal)
    assert {name: getattr(live_settings, name) for name in personal} == personal
