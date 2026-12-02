"""The agentic loop copes with how real models write tool calls and never fakes a decision."""

import json
from unittest.mock import AsyncMock

import pytest

from src.routing.optimizer import RouteOptimizer
from src.services.llm_agent import AgenticLLM, _tool_name


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("get_weather", "get_weather"),
        ('get_weather("Vienna/Fairfax-GMU")', "get_weather"),
        ("  get_silver_line_status() ", "get_silver_line_status"),
        ("get_traffic_data(origin='a', dest='b')", "get_traffic_data"),
    ],
)
def test_tool_name_strips_arguments(raw, expected):
    assert _tool_name(raw) == expected


@pytest.mark.asyncio
async def test_loop_runs_tools_written_with_arguments_then_decides():
    agent = AgenticLLM()
    calls = []

    async def weather():
        calls.append("weather")
        return {"condition": "clear"}

    agent.tools = {"get_weather": weather}
    replies = [
        json.dumps({"tools_to_use": ['get_weather("Vienna")']}),
        json.dumps({"tools_to_use": ['get_weather("Vienna")']}),  # repeats: must not re-run
        json.dumps({"tools_to_use": [], "recommendation": {"route_type": "metro"}}),
    ]
    agent._call_llm_with_tools = AsyncMock(side_effect=replies)
    out = await agent._agentic_loop(
        "sys", "user", enable_tracing=False, enable_reflection=False, enable_planning=False
    )
    assert calls == ["weather"]
    assert out["tool_results"] == {"get_weather": {"condition": "clear"}}
    assert out["recommendation"] == {"route_type": "metro"}


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_back_to_the_model():
    agent = AgenticLLM()
    agent.tools = {"get_weather": AsyncMock(return_value={})}
    agent._call_llm_with_tools = AsyncMock(
        side_effect=[
            json.dumps({"tools_to_use": ["teleport()"]}),
            json.dumps({"tools_to_use": [], "recommendation": {"route_type": "drive"}}),
        ]
    )
    out = await agent._agentic_loop(
        "sys", "user", enable_tracing=False, enable_reflection=False, enable_planning=False
    )
    assert "unknown tool" in out["tool_results"]["teleport()"]["error"]


@pytest.mark.asyncio
async def test_no_decision_is_not_passed_off_as_agentic():
    opt = RouteOptimizer()
    opt.llm = AsyncMock()
    opt.llm.optimize_route = AsyncMock(
        return_value={"recommendation": None, "tool_results": {}, "iterations_used": 5}
    )
    with pytest.raises(ValueError, match="did not produce a recommendation"):
        await opt._agentic_llm_route("a", "b", __import__("datetime").datetime.now())


def test_tools_use_the_requests_trip_not_settings():
    from src.services.llm_agent import _current_trip, _trip_endpoints

    token = _current_trip.set(("Vienna/Fairfax-GMU", "Reston Town Center"))
    try:
        assert _trip_endpoints() == ("Vienna/Fairfax-GMU", "Reston Town Center")
    finally:
        _current_trip.reset(token)
    assert _trip_endpoints() != ("Vienna/Fairfax-GMU", "Reston Town Center")


STRETCHES = {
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
    ("McPherson Square", "Smithsonian", "SV"): ["McPherson Square", "Metro Center", "Smithsonian"],
    ("Tysons", "Wiehle-Reston East", "SV"): [
        "Tysons",
        "Greensboro",
        "Spring Hill",
        "Wiehle-Reston East",
    ],
}


def _patch_trip(monkeypatch, plan, incidents=(), trains=()):
    from unittest.mock import MagicMock

    import src.services.mapping as mapping
    import src.services.wmata as wmata
    from src.services.line_network import get_network

    net = get_network()
    monkeypatch.setattr(
        mapping, "mapping_client", MagicMock(geocode=AsyncMock(return_value=(1.0, 2.0)))
    )
    monkeypatch.setattr(net, "plan_trip", lambda *a, **k: plan)
    by_code = {
        (net.code_for(a, line), net.code_for(b, line)): [{"StationName": n} for n in names]
        for (a, b, line), names in STRETCHES.items()
    }

    async def path(ca, cb):
        return {"Path": by_code[(ca, cb)]}

    client = MagicMock(
        check_line_status=AsyncMock(return_value={"incidents": list(incidents)}),
        get_next_trains_for_line=AsyncMock(return_value=list(trains)),
        get_path_between_stations=path,
    )
    monkeypatch.setattr(wmata, "wmata_client", client)
    return client


PLAN = {
    "board_station": "Vienna/Fairfax-GMU",
    "alight_station": "Reston Town Center",
    "lines": ["OR", "SV"],
    "transfer_station": "East Falls Church",
}


@pytest.mark.asyncio
async def test_metro_status_covers_the_trips_lines(monkeypatch):
    client = _patch_trip(monkeypatch, PLAN, trains=[{"DestinationName": "Largo", "Min": "4"}])
    out = await AgenticLLM().get_trip_metro_status()
    assert out["status"] == "normal"
    assert out["lines_on_trip"] == ["Orange", "Silver"]
    assert [c.args[0] for c in client.check_line_status.await_args_list] == ["OR", "SV"]
    assert out["next_trains"] == {"Vienna/Fairfax-GMU": [{"destination": "Largo", "minutes": "4"}]}


@pytest.mark.asyncio
async def test_empty_predictions_are_not_reported_as_a_delay(monkeypatch):
    _patch_trip(monkeypatch, PLAN)
    out = await AgenticLLM().get_trip_metro_status()
    assert out["status"] == "no_predictions"
    assert "NOT mean" in out["note"]


@pytest.mark.asyncio
async def test_incident_on_a_trip_line_is_a_delay(monkeypatch):
    _patch_trip(monkeypatch, PLAN, incidents=[{"description": "Single tracking"}])
    out = await AgenticLLM().get_trip_metro_status()
    # Names no stations, so it can't be ruled out
    assert out["status"] == "delays" and out["incidents"][0]["line"] == "Orange"
    assert out["incidents"][0]["relevance"] == "unknown"


@pytest.mark.asyncio
async def test_alert_on_another_stretch_is_not_a_delay(monkeypatch):
    alert = {"description": "Single tracking between McPherson Square and Smithsonian."}
    _patch_trip(monkeypatch, PLAN, incidents=[alert], trains=[{"DestinationName": "x", "Min": "5"}])
    out = await AgenticLLM().get_trip_metro_status()
    assert out["status"] == "normal" and out["has_delays"] is False
    assert out["incidents"] == []
    assert out["incidents_elsewhere"][0]["relevance"] == "not_on_your_route"


@pytest.mark.asyncio
async def test_alert_on_the_trips_stretch_is_a_delay(monkeypatch):
    alert = {"description": "Delays between Tysons and Wiehle-Reston East."}
    _patch_trip(monkeypatch, PLAN, incidents=[alert])
    out = await AgenticLLM().get_trip_metro_status()
    assert out["status"] == "delays" and out["incidents"][0]["relevance"] == "on_your_route"


def test_generic_delay_tools_are_trip_filtered_in_the_agent():
    agent = AgenticLLM()
    for name in ("check_metro_delays", "get_transit_delays", "get_metro_status"):
        assert agent.tools[name] == agent.get_trip_metro_status


@pytest.mark.asyncio
async def test_drive_route_falls_back_to_given_addresses_and_scales_cost(monkeypatch):
    from unittest.mock import MagicMock

    import src.services.mapping as mapping

    directions = {
        "duration_minutes": 20,
        "distance_miles": 8.0,
        "start_address": None,
        "end_address": None,
    }
    monkeypatch.setattr(
        mapping, "mapping_client", MagicMock(get_directions=AsyncMock(return_value=directions))
    )
    route = await RouteOptimizer()._get_route_details("drive", "Vienna", "Reston")
    assert "None" not in route["segments"][0]["description"]
    assert route["cost_usd"] == 2.8 and route["cost_estimated"] is True


def test_agent_metro_status_tool_is_trip_aware():
    agent = AgenticLLM()
    assert agent.tools["get_metro_status"] == agent.get_trip_metro_status


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('Thinking... {"a": 1} done', {"a": 1}),
        ('{"a": 1,, }', None),  # malformed even after extraction
        ("no json here", None),
        ("[1, 2]", None),  # valid JSON but not an object
        (None, None),
    ],
)
def test_parse_json_reply(text, expected):
    from src.services.llm_agent import _parse_json_reply

    assert _parse_json_reply(text) == expected


@pytest.mark.asyncio
async def test_malformed_reply_is_retried_not_fatal():
    agent = AgenticLLM()
    agent.tools = {}
    agent._call_llm_with_tools = AsyncMock(
        side_effect=[
            '{"tools_to_use": [], "recommendation": {"route_type": "metro",}}',  # broken
            json.dumps({"tools_to_use": [], "recommendation": {"route_type": "metro"}}),
        ]
    )
    out = await agent._agentic_loop(
        "sys", "user", enable_tracing=False, enable_reflection=False, enable_planning=False
    )
    assert out["recommendation"] == {"route_type": "metro"}
    assert agent._call_llm_with_tools.await_count == 2
