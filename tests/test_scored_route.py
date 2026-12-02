"""The scored engine inside the optimizer: candidates, weather, alerts, logging and fallback."""

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

import src.services.mapping as mapping
from src.config import settings
from src.routing.optimizer import RouteOptimizer

NOW = datetime(2026, 11, 16, 8, 0)
PLAN = {
    "board_station": "Vienna/Fairfax-GMU",
    "alight_station": "Reston Town Center",
    "lines": ["OR", "SV"],
    "transfer_station": "East Falls Church",
}

ROUTES = {
    "metro": {
        "id": "metro_live",
        "duration_minutes": 62,
        "cost_usd": 6.75,
        "metro_plan": PLAN,
        "segments": [
            {"mode": "walk", "duration_minutes": 9},
            {"mode": "metro", "line_code": "OR", "duration_minutes": 20},
            {"mode": "metro", "line_code": "SV", "duration_minutes": 25},
            {"mode": "walk", "duration_minutes": 8},
        ],
        "is_template": False,
    },
    "drive": {
        "id": "drive_live",
        "duration_minutes": 32,
        "free_flow_minutes": 22,
        "cost_usd": 3.0,
        "segments": [{"mode": "drive", "duration_minutes": 32}],
    },
    "bike": {
        "id": "bike_live",
        "duration_minutes": 55,
        "cost_usd": 0.0,
        "segments": [{"mode": "bike", "duration_minutes": 55}],
    },
    "bike_metro": {
        "id": "bike_metro_live",
        "duration_minutes": 48,
        "cost_usd": 6.75,
        "metro_plan": PLAN,
        "segments": [
            {"mode": "bike", "duration_minutes": 10},
            {"mode": "metro", "line_code": "OR", "duration_minutes": 20},
            {"mode": "metro", "line_code": "SV", "duration_minutes": 25},
            {"mode": "walk", "duration_minutes": 6},
        ],
    },
}


def make(monkeypatch, tmp_path, *, weather=None, incidents=0, routes=None, prefs_settings=None):
    monkeypatch.setattr(settings, "choice_log_path", str(tmp_path / "log.jsonl"))
    monkeypatch.setattr(settings, "choice_weights_path", str(tmp_path / "none.json"))
    monkeypatch.setattr(settings, "has_personal_bike", True)
    monkeypatch.setattr(settings, "allow_driving", True)  # most tests exercise drive too
    monkeypatch.setattr(
        mapping, "mapping_client", MagicMock(geocode=AsyncMock(return_value=(38.9, -77.2)))
    )
    import src.services.trip_incidents as ti

    monkeypatch.setattr(
        ti,
        "trip_incidents",
        AsyncMock(return_value=([{"description": "x"}] * incidents, [])),
    )
    opt = RouteOptimizer(engine="scored")
    table = routes if routes is not None else ROUTES

    async def details(mode, origin, destination):
        r = table.get(mode)
        if isinstance(r, Exception):
            raise r
        return r or {"is_template": True, "duration_minutes": 45}

    opt._get_route_details = details
    opt._get_weather_data = AsyncMock(
        return_value=weather
        or {
            "condition": "clear",
            "precipitation_probability": 0,
            "temperature_f": 60,
            "wind_speed_mph": 5,
        }
    )
    return opt


def test_candidate_features_come_from_the_route():
    m = RouteOptimizer._candidate_from_route("metro", ROUTES["metro"], incidents_on_route=1)
    assert (m.minutes, m.cost_usd, m.transfers) == (62, 6.75, 1)
    assert m.outdoor_minutes == 17 and m.bike_minutes == 0 and m.incidents_on_route == 1
    b = RouteOptimizer._candidate_from_route("bike_metro", ROUTES["bike_metro"])
    assert b.bike_minutes == 10 and b.outdoor_minutes == 16
    d = RouteOptimizer._candidate_from_route("drive", ROUTES["drive"])
    assert d.free_flow_minutes == 22 and d.outdoor_minutes == 0


@pytest.mark.asyncio
async def test_scored_route_returns_a_decision_with_a_reason(monkeypatch, tmp_path):
    out = await make(monkeypatch, tmp_path)._scored_route("a", "b", NOW, None)
    assert out["method"] == "scored" and out["agentic"] is False
    d = out["decision"]
    assert d["chosen"] in ROUTES and out["recommended_route"]["id"].startswith(
        d["chosen"].split("_")[0]
    )
    assert len(d["ranked"]) == 4 and out["reasoning"] == d["explanation"]
    assert out["guardrails"]["passed"] is True


@pytest.mark.asyncio
async def test_storm_never_picks_an_exposed_mode(monkeypatch, tmp_path):
    storm = {
        "condition": "storm",
        "precipitation_probability": 90,
        "temperature_f": 55,
        "wind_speed_mph": 20,
    }
    opt = make(monkeypatch, tmp_path, weather=storm)
    opt_prefs = {"preferred_modes": ["bike", "bike_metro"]}
    out = await opt._scored_route("a", "b", NOW, opt_prefs)
    assert out["decision"]["chosen"] in ("metro", "drive")


@pytest.mark.asyncio
async def test_alert_on_the_trip_lowers_metro(monkeypatch, tmp_path):
    clear = await make(monkeypatch, tmp_path)._scored_route("a", "b", NOW, None)
    hit = await make(monkeypatch, tmp_path, incidents=1)._scored_route("a", "b", NOW, None)
    prob = lambda out, m: next(r for r in out["decision"]["ranked"] if r["mode"] == m)[
        "probability"
    ]
    assert hit["incidents_on_route"] == 1
    assert prob(hit, "metro") < prob(clear, "metro")


@pytest.mark.asyncio
async def test_template_and_failed_routes_are_not_scored(monkeypatch, tmp_path):
    routes = {
        "metro": {"is_template": True, "duration_minutes": 45},
        "drive": ROUTES["drive"],
        "bike": RuntimeError("api"),
        "bike_metro": None,
    }
    out = await make(monkeypatch, tmp_path, routes=routes)._scored_route("a", "b", NOW, None)
    assert [r["mode"] for r in out["decision"]["ranked"]] == ["drive"]


@pytest.mark.asyncio
async def test_nothing_computed_raises_so_the_next_level_runs(monkeypatch, tmp_path):
    routes = {m: {"is_template": True, "duration_minutes": 45} for m in ROUTES}
    with pytest.raises(ValueError, match="No computed route"):
        await make(monkeypatch, tmp_path, routes=routes)._scored_route("a", "b", NOW, None)


@pytest.mark.asyncio
async def test_no_personal_bike_means_no_bike_candidates(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "has_personal_bike", False)
    out = await opt._scored_route("a", "b", NOW, None)
    assert {r["mode"] for r in out["decision"]["ranked"]} == {"metro", "drive"}


@pytest.mark.asyncio
async def test_decision_is_logged_without_addresses(monkeypatch, tmp_path):
    out = await make(monkeypatch, tmp_path)._scored_route(
        "9 Secret Rd, Vienna", "1 Work Way, Reston", NOW, None
    )
    text = (tmp_path / "log.jsonl").read_text()
    entry = json.loads(text.splitlines()[0])
    assert entry["id"] == out["decision_id"] and entry["actual"] is None
    assert "Secret" not in text and "Work Way" not in text


@pytest.mark.asyncio
async def test_scored_failure_falls_through_to_the_llm_level(monkeypatch, tmp_path):
    routes = {m: {"is_template": True, "duration_minutes": 45} for m in ROUTES}
    opt = make(monkeypatch, tmp_path, routes=routes)
    opt._agentic_llm_route = AsyncMock(
        return_value={"method": "agentic_llm", "recommended_route": {}}
    )
    out = await opt.get_optimal_route("a", "b", NOW)
    assert out["method"] == "agentic_llm"


@pytest.mark.asyncio
async def test_llm_engine_does_not_run_the_scored_level(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    opt.engine = "llm"
    opt._scored_route = AsyncMock(side_effect=AssertionError("scored should not run"))
    opt._agentic_llm_route = AsyncMock(
        return_value={"method": "agentic_llm", "recommended_route": {}}
    )
    assert (await opt.get_optimal_route("a", "b", NOW))["method"] == "agentic_llm"


@pytest.mark.asyncio
async def test_user_preferences_and_training_bonus_flow_into_the_decision(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    base = await opt._scored_route("a", "b", NOW, None)
    boosted = await opt._scored_route(
        "a", "b", NOW, {"bike_metro_bonus": 0, "bike_bonus_minutes": 60}
    )
    cost = lambda out, m: next(r for r in out["decision"]["ranked"] if r["mode"] == m)["cost"]
    assert cost(boosted, "bike") < cost(base, "bike")
    assert cost(boosted, "metro") == cost(base, "metro")


@pytest.mark.asyncio
async def test_existing_api_preferences_are_honoured(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    out = await opt._scored_route("a", "b", NOW, {"avoid_metro": True})
    assert {r["mode"] for r in out["decision"]["ranked"]} == {"drive", "bike"}
    base = await opt._scored_route("a", "b", NOW, None)
    nudged = await opt._scored_route("a", "b", NOW, {"prefer_bike": True})
    cost = lambda o: next(r for r in o["decision"]["ranked"] if r["mode"] == "bike")["cost"]
    assert cost(nudged) < cost(base)


@pytest.mark.asyncio
async def test_driving_is_not_a_candidate_unless_allowed(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "allow_driving", False)
    out = await opt._scored_route("a", "b", NOW, None)
    modes = {r["mode"] for r in out["decision"]["ranked"]}
    assert "drive" not in modes and {"metro", "bike", "bike_metro"} <= modes
    assert out["decision"]["chosen"] != "drive"


@pytest.mark.asyncio
async def test_request_can_allow_driving_for_a_day(monkeypatch, tmp_path):
    opt = make(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "allow_driving", False)
    out = await opt._scored_route("a", "b", NOW, {"allow_driving": True})
    assert "drive" in {r["mode"] for r in out["decision"]["ranked"]}
